use super::optimizing_context;
use crate::{
    Context, JsError, JsResult, JsString, JsValue, NativeFunction, Source,
    error::{EngineError, RuntimeLimitError},
    jit::OptimizingStats,
    js_string,
    object::builtins::JsFunction,
    vm::RuntimeLimits,
};

fn call_global(ctx: &mut Context, name: &str) -> JsResult<JsValue> {
    let obj = ctx
        .global_object()
        .get(JsString::from(name), ctx)
        .expect("global function")
        .as_object()
        .expect("function object");
    JsFunction::from_object(obj)
        .expect("JsFunction")
        .call(&JsValue::undefined(), &[], ctx)
}

fn global_i32(ctx: &mut Context, name: &str) -> i32 {
    ctx.global_object()
        .get(JsString::from(name), ctx)
        .expect("global")
        .as_i32()
        .expect("i32")
}

struct DualRunner {
    interp: Context,
    opt: Context,
}

impl DualRunner {
    fn new(source: &str, init: impl Fn(&mut Context)) -> Self {
        let mut interp = Context::builder().jit(false).build().expect("interpreter");
        let mut opt = optimizing_context();
        for ctx in [&mut interp, &mut opt] {
            init(ctx);
            ctx.eval(Source::from_bytes(source)).expect("setup");
        }
        Self { interp, opt }
    }

    fn eval_both(&mut self, source: &str) {
        self.interp
            .eval(Source::from_bytes(source))
            .expect("interp eval");
        self.opt.eval(Source::from_bytes(source)).expect("opt eval");
    }

    fn call_both_ok(&mut self, name: &str, label: &str) -> JsValue {
        let expected = call_global(&mut self.interp, name).expect("interp call");
        let actual = call_global(&mut self.opt, name).expect("opt call");
        assert_eq!(actual, expected, "{label}: result mismatch");
        actual
    }

    fn call_both_err(&mut self, name: &str) -> (JsError, JsError) {
        let expected = call_global(&mut self.interp, name).expect_err("interp error");
        let actual = call_global(&mut self.opt, name).expect_err("opt error");
        (expected, actual)
    }

    fn opt_stats(&self) -> OptimizingStats {
        self.opt.jit_stats().expect("stats").optimizing
    }

    fn set_limits(&mut self, update: impl Fn(&mut RuntimeLimits)) {
        update(self.interp.runtime_limits_mut());
        update(self.opt.runtime_limits_mut());
    }
}

fn arguments_loop_script(body_expr: &str, call_expr: &str) -> String {
    format!(
        r#"
        var prefixCalls = 0;
        var getterCalls = 0;
        var mode = 0;
        function make(cost, scale) {{
            prefixCalls++;
            if (mode === 1) {{
                Object.defineProperty(arguments, "0", {{
                    get() {{ getterCalls++; return 7; }},
                    configurable: true,
                }});
            }}
            return {{ f: n => {body_expr}, change: v => (cost = v), args: arguments }};
        }}
        function main() {{
            const cart = make(5, 11), f = cart.f;
            let temp = cart.args;
            let total = 0;
            for (let i = 0; i < 8000; i++) total = (total + {call_expr}) | 0;
            return total + (temp.length | 0);
        }}
        "#
    )
}

#[test]
fn prepared_materializing_entry_runs_captured_arguments_loops_without_repeating_prefix_on_deopt() {
    const CASES: [(&str, &str, &str); 3] = [
        ("direct-mul", "(arguments[0] * n) | 0", "f(i)"),
        ("imul-read", "Math.imul(arguments[0], n) | 0", "f(i)"),
        ("member-call", "(arguments[0] * n) | 0", "cart.f(i)"),
    ];

    for (label, body_expr, call_expr) in CASES {
        let source = arguments_loop_script(body_expr, call_expr);
        let mut runner = DualRunner::new(&source, |_| {});

        // Call 1 warms the loop into `hot_loops`.
        runner.call_both_ok("main", label);
        let before = runner.opt_stats();

        // Call 2 must take the prepared materializing optimizing path.
        runner.call_both_ok("main", label);
        let after_hot = runner.opt_stats();
        assert!(
            after_hot.prepared_entries > before.prepared_entries
                && after_hot.materialized_calls > before.materialized_calls,
            "{label}: expected prepared materializing entry: before={before:?} after={after_hot:?}"
        );
        assert_eq!(
            global_i32(&mut runner.opt, "prefixCalls"),
            2,
            "{label}: prefix call count after hot entry"
        );

        // Call 3 flips arguments[0] to an accessor inside `make()`, forcing a
        // mid-loop guard deopt AFTER the prefix call already committed.
        runner.eval_both("mode = 1;");
        runner.call_both_ok("main", label);

        let after_deopt = runner.opt_stats();
        assert!(
            after_deopt.prepared_entries > after_hot.prepared_entries
                && after_deopt.materialized_calls > after_hot.materialized_calls,
            "{label}: deopt call must enter prepared artifact: {after_hot:?} -> {after_deopt:?}"
        );
        assert!(
            after_deopt.exits > after_hot.exits,
            "{label}: expected mid-loop guard exit: {after_hot:?} -> {after_deopt:?}"
        );
        assert_eq!(
            global_i32(&mut runner.opt, "prefixCalls"),
            3,
            "{label}: prefix call must not repeat across deopt"
        );
        let opt_getters = global_i32(&mut runner.opt, "getterCalls");
        assert_eq!(
            opt_getters,
            global_i32(&mut runner.interp, "getterCalls"),
            "{label}: getter callback side effects must not repeat across deopt"
        );
        assert_eq!(opt_getters, 8000, "{label}: getter call count");
    }
}

#[test]
fn prepared_materializing_entry_preserves_throws_resume_preemption_borrows_and_limits() {
    const SOURCE: &str = r#"
        var prefixCalls = 0;
        var action = 0;
        var targetObj = { v: 1 };
        function make(cost, scale) {
            prefixCalls++;
            if (action === 1) {
                throw new Error("prefix-boom");
            }
            if (action === 2) {
                setLoopLimit();
            }
            if (action === 3) {
                triggerInterrupt();
            }
            return { f: n => (arguments[0] * n) | 0, args: arguments };
        }
        function main() {
            const cart = make(5, 11), f = cart.f;
            let total = 0;
            for (let i = 0; i < 6000; i++) total = (total + f(i)) | 0;
            return total;
        }
        function catchCaller() {
            try {
                return main();
            } catch (e) {
                return e.message + "|" + (String(e.stack).includes("make") && String(e.stack).includes("main"));
            }
        }
    "#;

    let mut runner = DualRunner::new(SOURCE, |ctx| {
        ctx.register_global_builtin_callable(
            js_string!("setLoopLimit"),
            0,
            NativeFunction::from_fn_ptr(|_, _, ctx| {
                ctx.runtime_limits_mut().set_loop_iteration_limit(64);
                Ok(JsValue::undefined())
            }),
        )
        .expect("register setLoopLimit");
        ctx.register_global_builtin_callable(
            js_string!("triggerInterrupt"),
            0,
            NativeFunction::from_fn_ptr(|_, _, ctx| {
                ctx.interrupt_handle().interrupt();
                ctx.preemption_countdown = 0;
                Ok(JsValue::undefined())
            }),
        )
        .expect("register triggerInterrupt");
    });

    // Warm up and verify prepared materializing entry runs.
    runner.call_both_ok("main", "warmup");
    runner.call_both_ok("main", "hot");
    let hot_stats = runner.opt_stats();
    assert!(
        hot_stats.prepared_entries > 0 && hot_stats.materialized_calls > 0,
        "expected prepared materializing call: {hot_stats:?}"
    );

    // 1. Active host borrow must decline prepared entry without panicking.
    let target_obj = runner
        .opt
        .global_object()
        .get(js_string!("targetObj"), &mut runner.opt)
        .expect("targetObj")
        .as_object()
        .expect("object");
    {
        let _shared = target_obj.borrow();
        assert!(boa_gc::jit::has_active_borrows());
        runner.call_both_ok("main", "active-borrow");
        assert_eq!(
            runner.opt_stats().prepared_entries,
            hot_stats.prepared_entries,
            "active host borrow must gate prepared materializing entry"
        );
    }
    assert!(!boa_gc::jit::has_active_borrows());

    // 2. Thrown error from prefix call via external `.call` (exit_early) and via JS try/catch.
    let before_throw = runner.opt_stats();
    runner.eval_both("action = 1;");
    let (interp_err, opt_err) = runner.call_both_err("main");
    assert_eq!(opt_err.to_string(), interp_err.to_string());
    assert!(
        runner.opt_stats().prepared_entries > before_throw.prepared_entries,
        "throwing prefix call must enter prepared artifact"
    );
    let caught = runner.call_both_ok("catchCaller", "caught");
    assert_eq!(
        caught.as_string().expect("string").to_std_string_escaped(),
        "prefix-boom|true"
    );

    // 3. Limit change inside prefix call triggers BoundaryStatus::Resume without repeating `make()`.
    let before_resume = runner.opt_stats();
    let prefix_before_resume = global_i32(&mut runner.opt, "prefixCalls");
    runner.eval_both("action = 2;");
    let (limit_err_interp, limit_err_opt) = runner.call_both_err("main");
    assert_eq!(
        limit_err_opt.as_engine(),
        Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
    );
    assert_eq!(limit_err_opt.as_engine(), limit_err_interp.as_engine());
    assert!(
        runner.opt_stats().prepared_entries > before_resume.prepared_entries,
        "limit-changing prefix call must enter prepared artifact"
    );
    assert_eq!(
        global_i32(&mut runner.opt, "prefixCalls"),
        prefix_before_resume + 1,
        "BoundaryStatus::Resume must not repeat prefix call"
    );
    runner.set_limits(|limits| limits.set_loop_iteration_limit(u64::MAX));

    // 4. Tight recursion and stack limits produce catchable RangeErrors matching interpreter.
    runner.eval_both("action = 0;");
    runner.set_limits(|limits| limits.set_recursion_limit(1));
    let (rec_err_interp, rec_err_opt) = runner.call_both_err("main");
    assert_eq!(rec_err_opt.to_string(), rec_err_interp.to_string());
    runner.set_limits(|limits| limits.set_recursion_limit(512));

    runner.set_limits(|limits| limits.set_stack_size_limit(8));
    let (stack_err_interp, stack_err_opt) = runner.call_both_err("main");
    assert_eq!(stack_err_opt.to_string(), stack_err_interp.to_string());
    runner.set_limits(|limits| limits.set_stack_size_limit(10_000));

    // 5. Preemption interrupt triggered during prefix call unwinds cleanly without repeating `make()`.
    let before_interrupt = runner.opt_stats();
    let prefix_before_interrupt = global_i32(&mut runner.opt, "prefixCalls");
    runner
        .opt
        .eval(Source::from_bytes("action = 3;"))
        .expect("action 3");
    let int_err = call_global(&mut runner.opt, "main").expect_err("interrupted");
    assert_eq!(int_err.as_engine(), Some(&EngineError::Interrupted));
    assert!(
        runner.opt_stats().prepared_entries > before_interrupt.prepared_entries,
        "interrupting prefix call must enter prepared artifact"
    );
    assert_eq!(
        global_i32(&mut runner.opt, "prefixCalls"),
        prefix_before_interrupt + 1,
        "preemption after prefix call must not repeat prefix call"
    );
}
