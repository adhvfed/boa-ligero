//! A direct `eval` in a sloppy function can declare variables in the function,
//! and a closure that the function made before the `eval` must find them.
//! `eval_scopes/cases.js` has one function for each situation. Each case
//! runs its closures many times before and after the `eval`, so that every
//! tier and every cache has seen them. `eval_scopes/expected.txt` holds the
//! results that Node gives for each case alone.
//!
//! `eval_scopes/calls.js` calls the same functions with different `eval`s. A
//! call must not see the variables that another call declared.
//! `eval_scopes/calls_expected.txt` holds the results that Node gives. The
//! `calls_annex_b` files do the same for function declarations in blocks, which
//! need the `annex-b` feature.
//!
//! `eval_scopes/positions.js` puts an `eval` in each kind of place that can hold
//! one, with the results that Node gives in `eval_scopes/positions_expected.txt`.
//! The compiler has to find each of them, because it keeps variables in
//! registers when no `eval` can use them.
//!
//! `eval_scopes/this.js` reads `this` in the code of direct and indirect `eval`s,
//! with the results that Node gives in `eval_scopes/this_expected.txt`.

use std::time::{Duration, Instant};

use crate::{Context, Source, js_string};

const CASES: &str = include_str!("eval_scopes/cases.js");
const EXPECTED: &str = include_str!("eval_scopes/expected.txt");

const CALLS: &str = include_str!("eval_scopes/calls.js");
const CALLS_EXPECTED: &str = include_str!("eval_scopes/calls_expected.txt");

const THIS: &str = include_str!("eval_scopes/this.js");
const THIS_EXPECTED: &str = include_str!("eval_scopes/this_expected.txt");
const POSITIONS: &str = include_str!("eval_scopes/positions.js");
const POSITIONS_EXPECTED: &str = include_str!("eval_scopes/positions_expected.txt");

#[cfg(feature = "annex-b")]
const CALLS_ANNEX_B: &str = include_str!("eval_scopes/calls_annex_b.js");
#[cfg(feature = "annex-b")]
const CALLS_ANNEX_B_EXPECTED: &str = include_str!("eval_scopes/calls_annex_b_expected.txt");

/// Scripts that run an `eval` at the top level, where the variable goes to the
/// global object. Node runs them with `vm.runInThisContext`.
const TOP_LEVEL: [(&str, &str); 6] = [
    (
        r#"function run(f) { var r; for (var i = 0; i < 400; i++) r = f(); return r; }
var inner; { let b = 1; inner = () => typeof topA + b; }
var pre = run(inner); eval("var topA = 'x'"); globalThis.RESULT = pre + '|' + inner() + '|' + run(inner);"#,
        "undefined1|string1|string1",
    ),
    (
        r#"function run(f) { var r; for (var i = 0; i < 400; i++) r = f(); return r; }
function make() { let b = 2; return function () { return typeof topB + b; }; }
var inner = make(); var pre = run(inner); eval("var topB = 1; function topF() { return 3; }"); globalThis.RESULT = pre + '|' + run(inner) + '|' + topF();"#,
        "undefined2|number2|3",
    ),
    (
        r#"function run(f) { var r; for (var i = 0; i < 400; i++) r = f(); return r; }
var inner; { let b = 3; inner = () => typeof topC + b; }
var pre = run(inner); (0, eval)("var topC = 1"); var mid = run(inner); eval("delete globalThis.topC"); globalThis.RESULT = pre + '|' + mid + '|' + run(inner);"#,
        "undefined3|number3|undefined3",
    ),
    (
        r#"function run(f) { var r; for (var i = 0; i < 400; i++) r = f(); return r; }
var outerLet = 'g'; var inner; { let outerLet2 = 1; inner = () => outerLet + outerLet2; }
var pre = run(inner); eval("var outerLet = 'e'"); globalThis.RESULT = pre + '|' + run(inner) + '|' + outerLet;"#,
        "g1|e1|e",
    ),
    (
        r#""use strict"; globalThis.RESULT = [this === globalThis, eval('this') === globalThis, (() => this)() === globalThis].join();"#,
        "true,true,true",
    ),
    (
        r#"var self = this; globalThis.RESULT = [self === globalThis, eval('this') === globalThis, (0, eval)('"use strict"; this') === globalThis].join();"#,
        "true,true,true",
    ),
];

/// The name, the program and the expected result of each case. A program holds
/// the case alone, so that a case cannot affect another through the global
/// object.
pub(crate) fn cases() -> Vec<(String, String, String)> {
    let lines: Vec<&str> = CASES.lines().collect();
    let first = lines
        .iter()
        .position(|line| line.starts_with("cases."))
        .expect("the file has cases");
    let last = lines
        .iter()
        .rposition(|line| line.starts_with("cases."))
        .expect("the file has cases");
    let head = lines[..first].join("\n");
    let tail = lines[last + 1..].join("\n");
    let expected: Vec<&str> = EXPECTED.lines().collect();
    let cases: Vec<&str> = lines[first..=last].to_vec();
    assert_eq!(cases.len(), expected.len());
    let top_level = TOP_LEVEL
        .iter()
        .enumerate()
        .map(|(index, (program, expected))| {
            (
                format!("top_level_{index}"),
                (*program).to_owned(),
                (*expected).to_owned(),
            )
        });
    cases
        .into_iter()
        .zip(expected)
        .map(|(case, expected)| {
            let name = case["cases.".len()..]
                .split(' ')
                .next()
                .expect("a case has a name");
            let program = format!("{head}\n{case}\n{tail}");
            assert!(expected.starts_with(&format!("{name}: ")));
            (name.to_owned(), program, expected.to_owned())
        })
        .chain(top_level)
        .chain(
            [
                ("calls", CALLS, CALLS_EXPECTED),
                ("positions", POSITIONS, POSITIONS_EXPECTED),
                ("this", THIS, THIS_EXPECTED),
                #[cfg(feature = "annex-b")]
                ("calls_annex_b", CALLS_ANNEX_B, CALLS_ANNEX_B_EXPECTED),
            ]
            .map(|(name, program, expected)| {
                (
                    name.to_owned(),
                    program.to_owned(),
                    expected.trim_end().to_owned(),
                )
            }),
        )
        .collect()
}

/// Runs a program of [`cases`], and returns what it reports.
pub(crate) fn run(context: &mut Context, program: &str) -> String {
    context
        .eval(Source::from_bytes(program))
        .expect("the program evaluates");
    context.run_jobs().expect("the jobs run");
    let result = context
        .global_object()
        .get(js_string!("RESULT"), context)
        .expect("the program reports a result");
    result
        .to_string(context)
        .expect("the result is text")
        .to_std_string_escaped()
}

fn assert_every_case(mut make: impl FnMut() -> Context, mode: &str) {
    for (name, program, expected) in cases() {
        let mut context = make();
        assert_eq!(run(&mut context, &program), expected, "{name} in {mode}");
    }
}

#[test]
fn closures_see_variables_that_an_eval_declares_in_the_interpreter() {
    assert_every_case(
        || {
            let mut context = Context::default();
            #[cfg(feature = "jit")]
            context.disable_jit();
            context
        },
        "the interpreter",
    );
}

#[test]
fn closures_see_variables_that_an_eval_declares_with_metering() {
    assert_every_case(
        || {
            let mut context = Context::default();
            #[cfg(feature = "jit")]
            context.disable_jit();
            context.set_instruction_budget(usize::MAX / 2);
            context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
            context
        },
        "metered mode",
    );
}
