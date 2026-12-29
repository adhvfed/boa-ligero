use crate::jit::{JitDiagnosticExitKind, JitDiagnosticLimits, JitExitReason, JitThresholds};
use crate::{
    Context, JsValue, Module, NativeFunction, Source,
    error::{EngineError, RuntimeLimitError},
    js_string,
};

fn context(jit: bool, function_entries: u32, loop_backedges: u32) -> Context {
    let mut context = Context::builder().jit(jit).build().expect("context");
    if jit {
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        context.set_jit_thresholds(JitThresholds {
            function_entries,
            loop_backedges,
        });
    }
    context
}

fn assert_differential(source: &str, expected: &str, osr: bool) -> Context {
    let mut interpreter = context(false, 1, 1);
    let mut native = context(true, if osr { u32::MAX } else { 1 }, 1);
    let reference = interpreter
        .eval(Source::from_bytes(source))
        .expect("interpret");
    let compiled = native
        .eval(Source::from_bytes(source))
        .expect("compile and run");
    assert_eq!(compiled, reference);
    assert_eq!(
        compiled
            .as_string()
            .expect("fixture returns a string")
            .to_std_string_escaped(),
        expected,
    );
    let stats = native.jit_stats().expect("active JIT");
    assert!(stats.native_compilations > 0, "{stats:?}");
    assert!(stats.native_entries > 0, "{stats:?}");
    if osr {
        assert!(stats.osr.entries > 0, "{stats:?}");
        let diagnostics = native.jit_diagnostic_snapshot().expect("diagnostics");
        assert!(
            diagnostics
                .exit_records
                .iter()
                .any(|exit| exit.entry_pc != 0)
        );
    }
    native
}

#[cfg(all(
    target_pointer_width = "64",
    not(any(feature = "trace", feature = "jsvalue-enum"))
))]
fn unmetered_boxed_context() -> Context {
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    context
        .with_jit_backend_mut(|backend| backend.optimizing = None)
        .expect("baseline");
    context
}

#[cfg(all(
    target_pointer_width = "64",
    not(any(
        feature = "trace",
        feature = "jsvalue-enum",
        feature = "arith-instrument"
    ))
))]
#[test]
fn boxed_register_runs_resume_at_the_failing_load() {
    const SOURCE: &str = r#"
        function compute(a, b) {
            const sum = (a[0] + b[0]) * 2;
            a[0] = sum;
            return sum;
        }
        const a = [1.5], b = [2.5];
        const direct = compute(a, b);
        let reads = 0;
        Object.defineProperty(b, '0', {
            configurable: true,
            get() { ++reads; a[0] = 999; return 1; },
        });
        const guarded = compute(a, b);
        delete b[0];
        Object.setPrototypeOf(b, {
            get 0() { throw new Error('from prototype'); },
        });
        let error;
        try { compute(a, b); } catch (e) { error = e.message; }
        [direct, guarded, a[0], reads, error].join(',');
    "#;
    let expected = context(false, 1, 1)
        .eval(Source::from_bytes(SOURCE))
        .expect("interpreter");
    let mut native = unmetered_boxed_context();
    let result = native.eval(Source::from_bytes(SOURCE)).expect("baseline");
    assert_eq!(result, expected);
    assert_eq!(
        result,
        JsValue::from(js_string!("8,18,18,1,from prototype"))
    );
    assert!(native.vm.boxed_register_hits > 0);
    assert!(native.vm.boxed_register_misses > 0);
}

#[cfg(all(
    target_pointer_width = "64",
    not(any(feature = "trace", feature = "jsvalue-enum"))
))]
#[test]
fn boxed_round12_guards_preserve_fallbacks_and_call_exceptions() {
    const SOURCE: &str = r#"
        function target(a, b) {
            if (a < 0) throw new Error("negative");
            return a + b;
        }
        function relay() { return target.apply(this, arguments); }
        function C() {}
        function check(value, constructor) {
            const result = [value instanceof constructor];
            return result[0];
        }
        const first = new C();
        const observed = [];
        for (let i = 0; i < 4; i++) {
            observed.push(relay(i, 2), check(first, C));
        }
        let reads = 0;
        Object.defineProperty(target, "apply", {
            configurable: true,
            get() {
                reads++;
                return function (_, list) { return list[1]; };
            },
        });
        observed.push(relay(7, 9), reads);
        delete target.apply;
        try { relay(-1, 2); } catch (error) { observed.push(error.message); }
        C.prototype = {};
        observed.push(check(first, C));
        Object.defineProperty(C, Symbol.hasInstance, {
            value() { return true; },
        });
        observed.push(check(first, C));
        observed.join(",");
    "#;
    let mut reference = context(false, 1, 1);
    let mut native = unmetered_boxed_context();
    let expected = reference
        .eval(Source::from_bytes(SOURCE))
        .expect("interpret");
    let result = native
        .eval(Source::from_bytes(SOURCE))
        .expect("compile and run");
    assert_eq!(result, expected);
    assert_eq!(
        result,
        JsValue::from(js_string!(
            "2,true,3,true,4,true,5,true,9,1,negative,false,true"
        ))
    );
    assert!(native.vm.boxed_forwarded_apply_calls > 0);
    assert!(native.vm.boxed_instanceof_hits > 0);
}

#[cfg(all(
    target_pointer_width = "64",
    not(any(
        feature = "trace",
        feature = "jsvalue-enum",
        feature = "arith-instrument"
    ))
))]
#[test]
fn boxed_calls_reach_short_forwarders() {
    const SETUP: &str = r#"
        const receiver = {
            bias: 5,
            target(value) { return this.bias + value; },
        };
        const wrapper = {
            receiver,
            relay(value) { return this.receiver.target(value); },
        };
        function Product(total) {
            this.total = total;
            this.target = new.target;
        }
        const factory = {
            base: 4,
            make(value) { return new Product(this.base + value); },
        };
        function callMethod(value) {
            const result = [0];
            result[0] = wrapper.relay(value);
            return result[0];
        }
        function callFactory(value) {
            const result = [null];
            result[0] = factory.make(value);
            return result[0];
        }
        for (let i = 0; i < 4; ++i) {
            callMethod(i);
            callFactory(i);
        }
    "#;
    let mut interpreter = context(false, 1, 1);
    let mut native = unmetered_boxed_context();
    for context in [&mut interpreter, &mut native] {
        context
            .eval(Source::from_bytes(SETUP))
            .expect("warm short forwarders");
    }
    for source in [
        "callMethod(2) === 7",
        "{ const p = callFactory(3); p.total === 7 && p.target === Product }",
        r#"
            receiver.target = function throwsInside() { throw new Error("inside"); };
            try {
                callMethod(2);
                false;
            } catch (error) {
                error.message === "inside" && error.stack.includes("relay")
            }
        "#,
    ] {
        let hits = native.vm.boxed_prepared_forward_calls;
        let expected = interpreter.eval(Source::from_bytes(source)).unwrap();
        let actual = native.eval(Source::from_bytes(source)).unwrap();
        assert_eq!(actual, expected, "{source}");
        assert_eq!(actual, JsValue::new(true), "{source}");
        assert!(native.vm.boxed_prepared_forward_calls > hits, "{source}");
    }
}

#[cfg(all(
    target_pointer_width = "64",
    not(any(feature = "trace", feature = "jsvalue-enum"))
))]
#[test]
fn boxed_calls_borrow_captured_frames_across_reentry_and_unwinding() {
    let mut native = unmetered_boxed_context();
    native
        .register_global_callable(
            js_string!("reenter"),
            0,
            NativeFunction::from_copy_closure(|_, _, context| {
                let flags = context.vm.frame().flags;
                if !flags.contains(crate::vm::CallFrameFlags::BORROWED_ALL) {
                    return Ok(js_string!("unexpected owned frame").into());
                }
                boa_gc::force_collect();
                context.eval(Source::from_bytes("6 * 7"))
            }),
        )
        .expect("register reentrant callback");
    let result = native
        .eval(Source::from_bytes(
            r#"
            function make(base) {
                return (x, y) => {
                    if (x < 0) throw base;
                    if (x === 0) return reenter() + base;
                    return x + y + base;
                };
            }
            function run(fn, x) {
                try { return fn(x, 3, { extra: true }); }
                catch (error) { return 'caught ' + error; }
            }
            const a = make(10), b = make(20);
            for (let i = 1; i <= 24; ++i) run(i & 1 ? a : b, i);
            [run(a, 0), run(b, -1), run(b, 0), run(a, 1)].join();
        "#,
        ))
        .expect("execute boxed calls");
    assert_eq!(result, JsValue::from(js_string!("52,caught 20,62,14")));
    assert!(native.vm.direct_calls_reusing_arguments > 10);
}

#[cfg(all(
    target_pointer_width = "64",
    not(any(feature = "trace", feature = "jsvalue-enum"))
))]
#[test]
fn boxed_calls_enter_after_reusing_argument_slots() {
    const SOURCE: &str = r#"
        function callee(x, y) {
            const result = [0];
            result[0] = x + y;
            return result[0];
        }
        function caller(a) {
            const result = [0];
            result[0] = callee(a, 4, { ignored: a });
            return result[0];
        }
        [caller(5), caller(8), callee(7)].join(',');
    "#;
    let expected = context(false, 1, 1)
        .eval(Source::from_bytes(SOURCE))
        .expect("interpreter");
    let mut native = unmetered_boxed_context();
    let result = native.eval(Source::from_bytes(SOURCE)).expect("baseline");
    assert_eq!(result, expected);
    assert_eq!(result, JsValue::from(js_string!("9,12,NaN")));
    assert!(native.vm.boxed_reused_argument_frames > 0);
}

#[cfg(all(
    target_pointer_width = "64",
    not(any(feature = "trace", feature = "jsvalue-enum"))
))]
#[test]
fn boxed_fixed_operands_preserve_binding_misses_and_strict_equality() {
    const SOURCE: &str = r#"
        globalThis.input = 1;
        let captured = 1;
        function read(value) {
            const global = input;
            return [global === value, captured !== value, !global].join(':');
        }
        const first = read(1), second = read(1);
        let getters = 0;
        Object.defineProperty(globalThis, 'input', {
            get() { ++getters; return NaN; },
        });
        captured = '1';
        const third = read('1');
        function readBeforeInitialization() {
            try { return later; } catch (e) { return e.name; }
            let later = 0;
        }
        [first, second, third, getters, readBeforeInitialization()].join(',');
    "#;
    let expected = context(false, 1, 1)
        .eval(Source::from_bytes(SOURCE))
        .expect("interpreter");
    let mut native = unmetered_boxed_context();
    let actual = native.eval(Source::from_bytes(SOURCE)).expect("baseline");
    assert_eq!(actual, expected);
    assert_eq!(
        actual,
        JsValue::from(js_string!(
            "true:false:false,true:false:false,false:false:true,1,ReferenceError"
        ))
    );
    assert!(native.jit_stats().expect("JIT stats").native_entries > 0);
}

#[test]
fn boxed_with_calls_use_the_resolved_receiver_and_check_binding_presence() {
    assert_differential(
        r#"
        function run() {
            let checks = 0;
            let receiver;
            let proxy = new Proxy({ method() { receiver = this; } }, {
                has(target, key) {
                    if (key === "method") ++checks;
                    return Reflect.has(target, key);
                }
            });
            with (proxy) {
                method();
            }

            let vanished = {
                name: 42,
                get [Symbol.unscopables]() {
                    delete this.name;
                    return null;
                }
            };
            let strictRead;
            with (vanished) {
                try {
                    strictRead = (function () { "use strict"; return typeof name; })();
                } catch (error) {
                    strictRead = error.name;
                }
            }
            return [receiver === proxy, checks, strictRead].join(",");
        }
        run()
        "#,
        "true,2,ReferenceError",
        false,
    );
}

#[test]
fn boxed_finally_preserves_pending_return_across_an_inner_break() {
    assert_differential(
        r#"
        function run(override) {
            try {
                return 42;
            } finally {
                do {
                    try {
                        return 43;
                    } finally {
                        if (override) return 44;
                        break;
                    }
                } while (false);
            }
        }
        [run(false), run(true)].join(",")
        "#,
        "42,44",
        false,
    );
}

#[test]
fn boxed_loops_charge_only_when_entering_the_body() {
    let scenarios = [
        ("for (let i = 0; i < 2; ++i) ++hits;", 2, true),
        ("while (hits < 2) ++hits;", 2, true),
        ("do { ++hits; } while (hits < 2);", 2, true),
        ("for (const value of [1, 2]) ++hits;", 2, true),
        ("for (const key in { a: 1, b: 2 }) ++hits;", 2, true),
        ("while (false) ++hits;", 0, true),
        ("do { ++hits; } while (false);", 0, false),
        ("for (;;) ++hits;", 2, false),
    ];
    for (body, limit, completes) in scenarios {
        let source = format!("var hits = 0; function run() {{ {body} }} run();");
        for jit in [false, true] {
            let mut context = context(jit, 1, 1);
            context.runtime_limits_mut().set_loop_iteration_limit(limit);
            let result = context.eval(Source::from_bytes(&source));
            if completes {
                result.expect(body);
            } else {
                assert_eq!(
                    result.expect_err(body).as_engine(),
                    Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration)),
                    "{body}, jit={jit}",
                );
            }
            let hits = context.eval(Source::from_bytes("hits")).unwrap();
            assert_eq!(hits.as_number(), Some(limit as f64), "{body}, jit={jit}");
            if jit {
                assert!(context.jit_stats().unwrap().native_entries > 0, "{body}");
            }
        }
    }
}

#[test]
fn int32_coercions_preserve_wraparound_and_observable_conversion() {
    assert_differential(
        r#"
        function asOr(x) { return x | 0; }
        function asMask(x) { return x & 0xffffffff; }
        let calls = 0;
        let object = { valueOf() { ++calls; return 19.5; } };
        let bigIntError;
        try { asMask(1n); } catch (error) { bigIntError = error.name; }
        [
            asOr(2147483648), asMask(-4294967297), asOr(Infinity),
            asOr(object), asMask(object), calls, bigIntError,
        ].join(",")
        "#,
        "-2147483648,-1,0,19,19,2,TypeError",
        false,
    );
}

#[test]
fn boxed_osr_keeps_branches_closures_accessors_and_exception_state() {
    let native = assert_differential(
        r#"
        function run() {
            let trace = [];
            let captures = [];
            let data = {
                get x() { trace.push("get"); return 3; },
                set x(value) { trace.push("set" + value); if (value === 5) throw value; }
            };
            for (let i = 0; i < 4; i++) {
                try {
                    captures.push(() => i);
                    if (i === 0) continue;
                    data.x = data.x + i;
                } catch (error) {
                    trace.push("catch" + error);
                } finally {
                    trace.push("finally" + i);
                }
            }
            return trace.join(",") + "/" + captures.map(read => read()).join("");
        }
        run()
        "#,
        "finally0,get,set4,finally1,get,set5,catch5,finally2,get,set6,finally3/0123",
        true,
    );
    let diagnostics = native.jit_diagnostic_snapshot().expect("diagnostics");
    assert!(
        diagnostics
            .exit_records
            .iter()
            .any(|exit| { exit.entry_pc != 0 && exit.reason == JitExitReason::Exception })
    );
}

#[test]
fn boxed_calls_handle_arguments_constructors_eval_and_reentrant_apply() {
    let native = assert_differential(
        r#"
        function Ctor(a, b) {
            let mapped = arguments;
            mapped[0] = b;
            this.value = eval("a * 2");
        }
        function child(value) {
            if (value === 2) throw new Error("child");
            return value * 5;
        }
        function parent() {
            let result = [];
            for (let i = 0; i < 4; i++) {
                try {
                    let item = new Ctor(...[0, i]);
                    result.push(item.value + child.apply(null, [i]));
                } catch (error) {
                    result.push(error.message);
                } finally {
                    result.push(i);
                }
            }
            return result.join(",");
        }
        parent()
        "#,
        "0,0,7,1,child,2,21,3",
        false,
    );
    let diagnostics = native.jit_diagnostic_snapshot().expect("diagnostics");
    assert!(diagnostics.exit_records.iter().any(|exit| {
        exit.kind == JitDiagnosticExitKind::Call && exit.reason == JitExitReason::Exception
    }));
}

#[test]
fn boxed_named_property_access_preserves_super_receiver() {
    assert_differential(
        r#"
        class Parent {
            get value() { return this.slot; }
            set value(value) {
                this.slot = value;
                if (value === 13) throw new Error("setter");
            }
        }
        Parent.prototype.data = 2;
        class Child extends Parent {
            run() {
                let result = "";
                try {
                    super.value = 13;
                } catch (error) {
                    result += error.message;
                } finally {
                    result += "/" + super.value;
                }
                super.data = 8;
                return result + "/" + super.data + "/" + this.data;
            }
        }
        new Child().run()
        "#,
        "setter/13/2/8",
        false,
    );
}

#[test]
fn specialized_call_uses_the_generic_handler_and_continues_in_native_code() {
    let source = r#"
        function sum(callback, limit) {
            let total = 0;
            for (let i = 0; i < limit; i++) total = total + callback(i);
            return total;
        }
        function increment(value) { return (value + 1) | 0; }
        sum(increment.bind(null), 5)
    "#;
    let mut native = context(true, 1, 1);
    let mut interpreter = context(false, 1, 1);
    let script =
        crate::Script::parse(Source::from_bytes(source), None, &mut native).expect("parse");
    let code = script.codeblock(&mut native).expect("code block");
    let function = code.constant_function(code.global_fns[0].function_index as usize);
    assert_eq!(
        script.evaluate(&mut native).expect("native result"),
        interpreter
            .eval(Source::from_bytes(source))
            .expect("interpreted result"),
    );
    let backend_id = native
        .with_jit_backend(crate::jit::JitBackend::id)
        .expect("active JIT");
    assert_eq!(
        function.jit_admission(backend_id),
        crate::vm::JitAdmissionState::AllowedKernelLoop
    );
    let diagnostics = native.jit_diagnostic_snapshot().expect("diagnostics");
    let exits = diagnostics
        .exit_records
        .iter()
        .filter(|exit| exit.code_id == function.debug_id)
        .collect::<Vec<_>>();
    assert_eq!(exits.len(), 1, "{exits:?}");
    assert_eq!(exits[0].kind, JitDiagnosticExitKind::Return);
}

#[test]
fn boxed_primitives_replay_type_ownership_and_overflow_misses() {
    assert_differential(
        r#"
        function run() {
            try {
                let n = 2147483647, m = -2147483648;
                let big = 2n, string = "3";
                const converted = string++;
                const bigPrevious = big--;
                let keep = { value: 7 };
                const moved = keep;
                keep = null;
                let state = false;
                if (++n > 2147483647 && --m < -2147483648) state = true;
                let bits = (12 & 7) | (1 << 4);
                bits = (bits ^ 1) >> 1;
                let result = [state, keep, undefined, moved.value, converted, string,
                              bigPrevious, big, n, m, bits, -1 >>> 0,
                              Number.isNaN(0 / 0), Object.is(-0, 0)];
                return result.map(value => String(value)).join(",");
            } finally {}
        }
        run()
        "#,
        "true,null,undefined,7,3,4,2,1,2147483648,-2147483649,10,4294967295,true,false",
        false,
    );
}

#[test]
fn boxed_arithmetic_preserves_number_representation_and_coercion() {
    assert_differential(
        r#"
        function run(fraction, zero, negative, wide, huge) {
            try {
                return [
                    fraction + 2, 3 - fraction, fraction * 4, 3 / fraction,
                    wide + 1, negative * wide, 8 / 2, 1 / zero,
                    Object.is(zero * negative, -0),
                    Object.is(-zero / fraction, -0),
                    Number.isNaN(huge - huge), Number.isNaN(huge * zero),
                    ({ valueOf() { return "object"; } }) + fraction,
                    100n * 5n
                ].join(",");
            } finally {}
        }
        run(1.5, 0, -2, 2147483647, Infinity)
        "#,
        "3.5,1.5,6,2,2147483648,-4294967294,4,Infinity,true,true,true,true,object1.5,500",
        false,
    );
}

#[test]
fn boxed_module_enters_at_a_backedge_and_handles_switch_targets() {
    let source = r#"
        export let result = "";
        for (let i = 0; i < 5; i++) {
            switch (i) {
                case 0: result += "a"; continue;
                case 1: result += "b";
                case 2: result += "c"; break;
                case 3: result += "d"; break;
                default: result += "e";
            }
        }
    "#;
    let run = |enabled| {
        let mut context = context(enabled, u32::MAX, 1);
        let module = Module::parse(Source::from_bytes(source), None, &mut context).expect("module");
        let promise = module.load_link_evaluate(&mut context);
        context.run_jobs().expect("evaluate module");
        assert!(matches!(
            promise.state(),
            crate::builtins::promise::PromiseState::Fulfilled(_)
        ));
        if enabled {
            let stats = context.jit_stats().expect("active JIT");
            assert_eq!(stats.osr.entries, 1, "{stats:?}");
        }
        module
            .namespace(&mut context)
            .get(js_string!("result"), &mut context)
            .expect("result export")
    };
    assert_eq!(run(true), run(false));
    assert_eq!(run(true), JsValue::from(js_string!("abccde")));
}

#[test]
fn boxed_branches_use_js_truthiness_without_coercion() {
    assert_differential(
        r#"
        function run(values) {
            let result = "";
            for (let value of values) {
                if (value) result += "t";
                else result += "f";
                if (!value || value && value.valueOf === undefined) result += "!";
            }
            return result;
        }
        run([0, NaN, "", undefined, null, 0n, 1n, {}, -1, "x", true])
        "#,
        "f!f!f!f!f!f!ttttt",
        false,
    );
}

#[test]
fn boxed_baseline_observes_budget_activated_inside_a_host_callback() {
    let run = |enabled| {
        let mut context = context(enabled, 1, 1);
        context
            .register_global_callable(
                js_string!("startBudget"),
                0,
                NativeFunction::from_copy_closure(|_, _, context| {
                    context.set_instruction_budget(2);
                    Ok(JsValue::undefined())
                }),
            )
            .expect("register callback");
        let error = context
            .eval(Source::from_bytes(
                "try { startBudget(); let i = 1; i++; i++; } finally {}",
            ))
            .expect_err("the new budget must stop the native frame");
        if enabled {
            let stats = context.jit_stats().expect("active JIT");
            assert!(stats.native_entries > 0, "{stats:?}");
        }
        context.clear_instruction_budget();
        assert_eq!(
            context
                .eval(Source::from_bytes("5"))
                .expect("context recovered")
                .as_i32(),
            Some(5)
        );
        error.as_engine().cloned()
    };
    assert_eq!(run(true), run(false));
}

#[test]
fn boxed_native_call_depth_does_not_change_js_recursion() {
    assert_differential(
        r#"
        function recursive(n, total) {
            try {
                if (n === 0) return String(total);
                return recursive(n - 1, total + n);
            } finally {}
        }
        recursive(30, 0)
        "#,
        "465",
        false,
    );
}

#[test]
fn boxed_argument_pushes_keep_the_register_window_current() {
    let arguments = std::iter::repeat_n("value + 1", 180)
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!(
        r#"
        function descend(n, value, object) {{
            try {{
                if (n === 0) return String(arguments[arguments.length - 1] + object.x);
                return descend(n - 1, value, object, {arguments});
            }} finally {{}}
        }}
        descend(7, 41, {{ x: 99 }})
        "#
    );
    let native = assert_differential(&source, "141", false);
    let stats = native.jit_stats().expect("active JIT");
    assert!(stats.native_entries >= 8, "{stats:?}");
}

#[test]
fn boxed_baseline_charges_every_instruction_at_its_vm_boundary() {
    let source = r#"
        function child(i) { if (i === 2) throw i; return i + 10; }
        function run() {
            let result = "";
            for (let i = 0; i < 4; i++) {
                try { result += child(i) + ","; }
                catch (error) { result += "caught" + error + ","; }
                finally { result += "!"; }
            }
            return result;
        }
        run()
    "#;
    for budget in 0..120 {
        let run = |enabled| {
            let mut context = context(enabled, 1, 1);
            context.set_instruction_budget(budget);
            let result = context
                .eval(Source::from_bytes(source))
                .map_err(|error| error.as_engine().cloned());
            (result, context.instruction_budget_remaining())
        };
        assert_eq!(run(true), run(false), "budget {budget}");
    }
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn boxed_named_slot_hits_and_replays_property_misses() {
    let source = r#"
        function update(object, value) {
            "use strict";
            const previous = object.x;
            object.x = value;
            return previous;
        }

        const result = [], events = [];
        const object = { x: 1 };
        result.push(update(object, 2), update(object, 3));
        result.push(update(object, { tag: "kept" }));
        const saved = update(object, "text");
        collect();
        result.push(saved.tag, update(object, 4));

        const mixed = { x: -0 };
        result.push(Object.is(update(mixed, 1.5), -0));
        result.push(update(mixed, 2n) === 1.5, update(mixed, 1) === 2n);

        const otherShape = { before: 0, x: 10 };
        result.push(update(otherShape, 11), otherShape.x);
        result.push(update(dictionary, 21), dictionary.x);

        const accessor = {
            get x() { events.push("get"); collect(); return 30; },
            set x(value) { events.push(value); throw "setter"; }
        };
        try { update(accessor, 31); } catch (error) { events.push(error); }

        const proxy = new Proxy(object, {
            get(target, key) { events.push("proxy get"); return target[key]; },
            set(target, key, value) { events.push("proxy set"); target[key] = value; return true; }
        });
        result.push(update(proxy, 5), object.x);

        const inherited = Object.create({ x: 40 });
        result.push(update(inherited, 41), inherited.x);
        Object.defineProperty(object, "x", { writable: false });
        try { update(object, 9); } catch (error) { events.push(error.name); }
        result.join(",") + ";" + events.join(",")
    "#;
    let run = |enabled| {
        let mut context = context(enabled, 1, 1);
        // The counts below are those of the boxed baseline. A forced
        // optimizing tier runs `update` itself and serves the layouts.
        context.with_jit_backend_mut(|backend| {
            backend.optimizing = None;
        });
        context
            .register_global_callable(
                js_string!("collect"),
                0,
                NativeFunction::from_copy_closure(|_, _, _| {
                    boa_gc::force_collect();
                    Ok(JsValue::undefined())
                }),
            )
            .expect("register collector");
        let dictionary = crate::JsObject::with_null_proto();
        dictionary
            .set(js_string!("x"), 20, true, &mut context)
            .expect("dictionary value");
        assert!(dictionary.borrow().shape().is_unique());
        context
            .register_global_property(
                js_string!("dictionary"),
                dictionary,
                crate::property::Attribute::all(),
            )
            .expect("register dictionary");
        let script =
            crate::Script::parse(Source::from_bytes(source), None, &mut context).expect("parse");
        let code = script.codeblock(&mut context).expect("code block");
        let update = code.constant_function(code.global_fns[0].function_index as usize);
        let result = script.evaluate(&mut context).expect("execute");
        if enabled {
            let accesses = update
                .compiled_if_ready()
                .expect("compiled update")
                .ic
                .iter()
                .map(crate::vm::InlineCache::native_own_hits)
                .collect::<Vec<_>>();
            assert_eq!(accesses.len(), 2);
            assert!(accesses.iter().all(|hits| *hits >= 3), "{accesses:?}");
        }
        result
    };
    let compiled = run(true);
    assert_eq!(compiled, run(false));
    assert_eq!(
        compiled
            .as_string()
            .expect("fixture result")
            .to_std_string_escaped(),
        "1,2,3,kept,text,true,true,true,10,11,20,21,4,5,40,41;get,31,setter,proxy get,proxy set,TypeError",
    );
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn boxed_named_slots_release_foreign_realms_and_keep_live_layouts_hot() {
    let mut ctx = context(true, 1, 1);
    ctx.with_jit_backend_mut(|backend| backend.optimizing = None);
    let script = crate::Script::parse(
        Source::from_bytes(
            "function update(o, value) {
                'use strict';
                const previous = o.x;
                o.x = value;
                return previous;
            }
            const warm = { x: 1 };
            update(warm, 2);
            update(warm, 3);
            update(warm, 4);",
        ),
        None,
        &mut ctx,
    )
    .unwrap();
    let code = script.codeblock(&mut ctx).unwrap();
    let update = code.constant_function(code.global_fns[0].function_index as usize);
    script.evaluate(&mut ctx).unwrap();
    let hits = || {
        let ic = &update.compiled_if_ready().unwrap().ic;
        [ic[0].native_own_hits(), ic[1].native_own_hits()]
    };
    // Each call uses the same compiled code, with changing layouts and prototypes.
    for source in ["({ x: 3 })", "({ a: 1, x: 3 })", "({ a: 1, b: 2, x: 3 })"] {
        let foreign = ctx.create_realm().unwrap();
        let weak = foreign.global_object().downgrade();
        let parent = ctx.enter_realm(foreign);
        let object = ctx.eval(Source::from_bytes(source)).unwrap();
        ctx.enter_realm(parent);
        ctx.register_global_property(
            js_string!("item"),
            object,
            crate::property::Attribute::all(),
        )
        .unwrap();

        // First encounter the foreign layout on the normal miss path.
        ctx.eval(Source::from_bytes("update(item, 3)")).unwrap();
        for collect in [boa_gc::force_collect_young, boa_gc::force_collect] {
            collect();
            let before = hits();
            let valid = ctx
                .eval(Source::from_bytes(
                    "update(item, 4) === 3 && update(item, 5) === 4
                 && update(item, 3) === 5 && item.x === 3",
                ))
                .unwrap();
            assert_eq!(valid, JsValue::from(true));
            assert_eq!(
                hits(),
                [before[0] + 3, before[1] + 3],
                "live property reads and writes should hit immediately after collection"
            );
            assert!(weak.is_upgradable());
        }
        ctx.eval(Source::from_bytes("item = null;")).unwrap();
        boa_gc::force_collect();
        assert!(
            weak.upgrade().is_none(),
            "an IC outlived the last foreign object"
        );
    }
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn boxed_super_slot_keeps_the_receiver_and_respects_borrows() {
    let source = r#"
        const parent = { x: 10 };
        const holder = {
            __proto__: parent,
            value: 42,
            read() { try { return super.x; } finally {} }
        };
    "#;
    let run = |enabled| {
        let mut context = context(enabled, 1, 1);
        let script =
            crate::Script::parse(Source::from_bytes(source), None, &mut context).expect("parse");
        let code = script.codeblock(&mut context).expect("code block");
        let read = code
            .constants
            .iter()
            .find_map(|constant| match constant {
                crate::vm::Constant::Function(code) if code.name() == &js_string!("read") => {
                    Some(code)
                }
                _ => None,
            })
            .expect("read method");
        script.evaluate(&mut context).expect("evaluate");
        let mut eval = |expression: &str| {
            context
                .eval(Source::from_bytes(expression))
                .expect("execute")
        };
        let first = eval("holder.read()");
        let second = eval("holder.read()");
        let parent = eval("parent").as_object().expect("prototype");
        let read = read.compiled_if_ready().expect("compiled read");
        let hits = read.ic[0].native_own_hits();
        if enabled {
            assert!(hits > 0, "the cached super read must hit");
        }
        let borrowed = {
            let _borrow = parent.borrow();
            eval("holder.read()")
        };
        assert_eq!(read.ic[0].native_own_hits(), hits);
        let accessor = eval(
            "Object.defineProperty(parent, 'x', { get() { return this.value; } }); holder.read()",
        );
        [first, second, borrowed, accessor].map(|value| value.as_i32())
    };
    let compiled = run(true);
    assert_eq!(compiled, run(false));
    assert_eq!(compiled, [Some(10), Some(10), Some(10), Some(42)]);
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn boxed_direct_calls_preserve_arguments_reentry_and_unwinding() {
    let source = r#"
        const events = [];
        function target(n) {
            try {
                if (n === 3) throw n;
                if (n === 2) return reenter();
                return arguments[0] + arguments[1];
            } finally {
                events.push(n);
            }
        }
        function run(callable, n) {
            try { return callable(n, 10); }
            catch (error) { return 'caught ' + error; }
            finally { events.push('return'); }
        }
        [
            run(target, 0), run(target, 1), run(target, 2), run(target, 3),
            run(target.bind(null), 4), run(9, 5), events.join(',')
        ].join(';')
    "#;
    let run = |enabled| {
        let mut context = context(enabled, 1, 1);
        context.disable_jit_diagnostics();
        context
            .register_global_callable(
                js_string!("reenter"),
                0,
                NativeFunction::from_copy_closure(move |_, _, context| {
                    if enabled {
                        context.enable_jit();
                    }
                    context.eval(Source::from_bytes("6 * 7"))
                }),
            )
            .expect("register reentrant host callback");
        let result = context.eval(Source::from_bytes(source)).expect("execute");
        if enabled {
            context
                .with_jit_backend(|backend| {
                    assert!(backend.direct_boxed_calls >= 3);
                    assert_eq!(backend.native_call_depth, 0);
                })
                .expect("active backend");
        }
        result
            .as_string()
            .expect("fixture result")
            .to_std_string_escaped()
    };
    let compiled = run(true);
    assert_eq!(compiled, run(false));
    assert!(compiled.starts_with("10;11;42;caught 3;14;caught TypeError:"));
    assert!(compiled.ends_with(";0,return,1,return,2,return,3,return,4,return,return"));
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn boxed_direct_specialized_calls_resume_after_numeric_guards() {
    let source = r#"
        function add(a, b) { return a + b; }
        function invoke(callable, a, b) {
            try { return callable(a, b); }
            catch (error) { return error.name; }
            finally {}
        }
        [
            invoke(add, 1, 2), invoke(add, 2, 4), invoke(add, 2147483647, 1),
            invoke(add, "x", "y"), invoke(add, 1n, 2), invoke(add, 8, 1)
        ].join(",")
    "#;
    let run = |enabled| {
        let mut context = context(enabled, 1, 1);
        context.disable_jit_diagnostics();
        context.with_jit_backend_mut(|backend| {
            backend.admission_min_straight_line_instructions = 0;
            backend.optimizing = None;
        });
        let result = context.eval(Source::from_bytes(source)).expect("execute");
        if enabled {
            context
                .with_jit_backend(|backend| {
                    assert!(backend.direct_specialized_calls >= 4);
                    assert_eq!(backend.native_call_depth, 0);
                })
                .expect("active backend");
        }
        result
    };
    let compiled = run(true);
    assert_eq!(compiled, run(false));
    assert_eq!(
        compiled
            .as_string()
            .expect("fixture result")
            .to_std_string_escaped(),
        "3,6,2147483648,xy,TypeError,9",
    );
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn boxed_direct_recursion_preserves_returns_and_unwinds() {
    let source = r#"
        let visits = 0;
        function descend(n, fail) {
            try {
                if (n !== 0) return 1 + descend(n - 1, fail);
                if (fail) throw 'leaf';
                return 1;
            } finally {
                visits++;
            }
        }
        descend(0, false);
        let result = descend(40, false);
        let caught;
        try { descend(80, true); } catch (error) { caught = error; }
        [result, caught, visits].join(',')
    "#;
    let mut interpreted = context(false, 1, 1);
    let mut native = context(true, 1, 1);
    native.disable_jit_diagnostics();
    let expected = interpreted
        .eval(Source::from_bytes(source))
        .expect("interpret");
    let actual = native
        .eval(Source::from_bytes(source))
        .expect("compile and run");
    assert_eq!(actual, expected);
    assert_eq!(
        actual
            .as_string()
            .expect("result string")
            .to_std_string_escaped(),
        "41,leaf,123"
    );
    native
        .with_jit_backend(|backend| {
            if stacker::remaining_stack().is_some_and(|bytes| bytes >= 512 * 1024) {
                assert!(backend.direct_boxed_calls > 40);
            }
            assert_eq!(backend.native_call_depth, 0);
        })
        .expect("active backend");
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn boxed_integer_chains_publish_values_before_replaying_a_guard_failure() {
    let source = r#"
        let effects = 0;
        function compute(a, b) {
            let x = a;
            try {
                x = (x ^ 3) << 1;
                x = x + 1;
                x = x * b;
                return Object.is(x, -0) ? "-0" : String(x - 4);
            } catch (_) {
                return "caught " + x;
            }
        }
        [
            compute(7, 2), compute(7, 2147483647), compute(7, -0),
            compute(7, 2n),
            compute(7, { valueOf() { effects++; throw 1; } }),
            compute("7", 2.5), effects
        ].join(",")
    "#;
    let mut compiled = context(true, 1, 1);
    let script =
        crate::Script::parse(Source::from_bytes(source), None, &mut compiled).expect("parse");
    let code = script.codeblock(&mut compiled).expect("code block");
    let function = code.constant_function(code.global_fns[0].function_index as usize);
    let result = script.evaluate(&mut compiled).expect("native result");
    let Ok(plan) = super::Plan::new(function.compiled_if_ready().expect("compute bytecode")) else {
        panic!("compute must have a boxed plan");
    };
    assert!((0..plan.operations.len()).any(|index| {
        super::primitive::IntegerChain::collect(&plan.operations[index..]).is_some()
    }));
    let mut interpreted = context(false, 1, 1);
    assert_eq!(
        result,
        interpreted
            .eval(Source::from_bytes(source))
            .expect("interpreter result"),
    );
    assert_eq!(
        result
            .as_string()
            .expect("fixture result")
            .to_std_string_escaped(),
        "14,19327352819,-0,caught 9,caught 9,18.5,1",
    );
}

#[test]
fn boxed_first_receiver_load_preserves_coercion_and_lexical_this() {
    assert_differential(
        r#"
        function sloppy() {
            try { return typeof this + ':' + (this.value ?? ''); }
            finally {}
        }
        function strict() {
            'use strict';
            try { return typeof this; }
            finally {}
        }
        function capture() { return () => this.value; }
        [
            sloppy.call({ value: 19 }), sloppy.call(7), strict.call(7),
            capture.call({ value: 29 })()
        ].join(',')
        "#,
        "object:19,object:,number,29",
        false,
    );
}
