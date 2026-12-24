//! Compiled code that another thread generated.

use super::{JitThresholds, background};
use crate::{Context, JsValue, Source};

/// A context whose functions get hot at once and compile in the background.
fn background_context() -> Context {
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    context
        .with_jit_backend_mut(|backend| {
            backend.background_isa = super::JitBackend::make_isa(cranelift_native::builder());
        })
        .expect("active backend");
    context
}

fn run(context: &mut Context, source: &str) -> JsValue {
    context
        .eval(Source::from_bytes(source))
        .expect("the script completes")
}

fn wait_for_compiler(context: &mut Context) -> usize {
    context
        .with_jit_backend_mut(|backend| {
            backend
                .compiling
                .values()
                .for_each(background::Pending::wait);
            backend.compiling.len()
        })
        .expect("active backend")
}

fn native_entries(context: &Context) -> u64 {
    context.jit_stats().expect("active JIT").native_entries
}

#[test]
fn a_function_runs_in_the_interpreter_until_its_code_is_ready() {
    let mut context = background_context();
    run(
        &mut context,
        "function area(box) {
            let sum = 0;
            for (let i = 0; i < 10; ++i) sum += box.width * box.height;
            return sum;
        }
        const box = { width: 3, height: 4 };",
    );
    assert_eq!(run(&mut context, "area(box)"), JsValue::from(120));
    assert!(wait_for_compiler(&mut context) > 0, "something compiles");

    let entries = native_entries(&context);
    assert_eq!(run(&mut context, "area(box)"), JsValue::from(120));
    assert_eq!(run(&mut context, "area(box)"), JsValue::from(120));
    assert!(native_entries(&context) > entries, "the code runs");
}

#[test]
fn a_running_loop_continues_in_the_code_once_it_is_ready() {
    let mut context = background_context();
    // The loop only ends when it has left the interpreter.
    context
        .register_global_callable(
            crate::js_string!("isCompiled"),
            0,
            crate::NativeFunction::from_fn_ptr(|_, _, context| {
                std::thread::yield_now();
                Ok(JsValue::from(
                    context
                        .vm
                        .frames
                        .iter()
                        .any(crate::vm::CallFrame::jit_osr_closed),
                ))
            }),
        )
        .expect("a new global");
    let turns = run(
        &mut context,
        "(function () {
            let turns = 0;
            while (!isCompiled()) ++turns;
            return turns;
        })()",
    );
    assert!(turns.as_number().expect("a count") > 0.0);
}

#[test]
fn collected_garbage_does_not_reach_code_that_still_compiles() {
    let mut context = background_context();
    let source = "(function (point) {
        let sum = 0;
        for (let i = 0; i < 50; ++i) sum += point.x + point.y;
        return sum;
    })({ x: 1, y: 2 })";
    for _ in 0..20 {
        assert_eq!(run(&mut context, source), JsValue::from(150));
        boa_gc::force_collect();
        wait_for_compiler(&mut context);
        boa_gc::force_collect();
    }
}

#[test]
fn a_context_can_go_while_its_functions_compile() {
    for _ in 0..20 {
        let mut context = background_context();
        run(
            &mut context,
            "function f(a) { return a.b + 1 } for (let i = 0; i < 100; ++i) f({ b: i })",
        );
    }
}
