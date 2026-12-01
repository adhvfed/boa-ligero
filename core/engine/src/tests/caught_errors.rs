//! A caught error must not leave values behind on the stack of the VM, and
//! catching it must not remove values that are still in use.
//!
//! `caught_errors/cases.js` has the cases, with the results that Node gives in
//! `caught_errors/expected.txt`. `caught_errors/top_level.js` catches errors in
//! the frame of a script.

use std::time::{Duration, Instant};

use crate::{Context, Source, js_string};

const CASES: &str = include_str!("caught_errors/cases.js");
const EXPECTED: &str = include_str!("caught_errors/expected.txt");
const TOP_LEVEL: &str = include_str!("caught_errors/top_level.js");

fn interpreter() -> Context {
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    context
}

fn assert_every_case(mut make: impl FnMut() -> Context) {
    let mut context = make();
    let result = run(&mut context, CASES);
    for (line, expected) in result.lines().zip(EXPECTED.lines()) {
        assert_eq!(line, expected);
    }
    assert_eq!(result.lines().count(), EXPECTED.lines().count());

    assert_eq!(run(&mut make(), TOP_LEVEL), "600001,2");
}

fn run(context: &mut Context, program: &str) -> String {
    context
        .eval(Source::from_bytes(program))
        .expect("the program evaluates");
    context.run_jobs().expect("the jobs run");
    context
        .global_object()
        .get(js_string!("RESULT"), context)
        .expect("the program reports a result")
        .to_string(context)
        .expect("the result is text")
        .to_std_string_escaped()
}

#[test]
fn caught_errors_clear_the_stack_in_the_interpreter() {
    assert_every_case(interpreter);
}

#[test]
fn caught_errors_clear_the_stack_with_metering() {
    assert_every_case(|| {
        let mut context = interpreter();
        context.set_instruction_budget(usize::MAX / 2);
        context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
        context
    });
}

#[cfg(feature = "jit")]
#[test]
fn caught_errors_clear_the_stack_in_the_jit() {
    use crate::jit::JitThresholds;

    for thresholds in [
        JitThresholds::default(),
        JitThresholds {
            function_entries: 1,
            loop_backedges: 1,
        },
    ] {
        assert_every_case(|| {
            let mut context = Context::builder().jit(true).build().expect("JIT context");
            context.set_jit_thresholds(thresholds);
            context
        });
    }
}
