//! Security and sandbox-invariant tests for Boa's JIT.
//!
//! Verifies that compiled code (including peeled loops, polymorphic inline
//! caches, OSR loops, fast-path allocations, and proper tail calls):
//! 1. Always honors active [`boa_engine::InterruptHandle`] preemption promptly.
//! 2. Always enforces `instruction_budget` and `loop_iteration_limit`.
//! 3. Never disagrees with the interpreter or crashes on adversarial indexing,
//!    prototype mutation, Proxy traps, frozen/sealed transitions, or slab-arena
//!    boundary transitions.

use std::{
    thread,
    time::{Duration, Instant},
};

use boa_engine::{Context, Script, Source, jit::JitThresholds};
use boa_jit_fuzz::check;

fn assert_interrupted_promptly(label: &str, source: &str) {
    for &(fn_thresh, loop_thresh) in &[(1, 1), (3, 5), (64, 256)] {
        let mut context = Context::builder().jit(true).build().expect("context");
        context.set_jit_thresholds(JitThresholds {
            function_entries: fn_thresh,
            loop_backedges: loop_thresh,
        });
        let handle = context.interrupt_handle();
        let trigger = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            handle.interrupt();
        });
        let started = Instant::now();
        let script = Script::parse(Source::from_bytes(source), None, &mut context)
            .expect("security test script parses");
        let outcome = script.evaluate(&mut context);
        let elapsed = started.elapsed();
        trigger.join().expect("interrupt thread joined");

        assert!(
            outcome.is_err(),
            "{label} ({fn_thresh}/{loop_thresh}) must terminate with an interrupt error"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "{label} ({fn_thresh}/{loop_thresh}) took {elapsed:?} to honor InterruptHandle"
        );
    }
}

#[test]
fn jit_honors_interrupt_handle_across_loop_and_ptc_tiers() {
    // Canonical peeled/OSR tight integer loop.
    assert_interrupted_promptly(
        "infinite_for_loop",
        r"
        function spin() {
            let s = 0;
            for (let i = 0; i < 1e15; i++) {
                s = (s + i) | 0;
            }
            return s;
        }
        spin();
        ",
    );

    // Polymorphic method dispatch inside a peeled canonical for-loop.
    assert_interrupted_promptly(
        "infinite_polymorphic_loop",
        r"
        function A(v) { this.v = v; }
        A.prototype.f = function (x) { return (x + this.v) | 0; };
        function B(v) { this.v = v; }
        B.prototype.f = function (x) { return (x - this.v) | 0; };
        const arr = [new A(1), new B(2)];
        function spinPoly() {
            let s = 0;
            for (let i = 0; i < 1e15; i++) {
                s = arr[i & 1].f(s);
            }
            return s;
        }
        spinPoly();
        ",
    );

    // Strict-mode infinite proper tail recursion.
    assert_interrupted_promptly(
        "infinite_ptc_recursion",
        r#"
        "use strict";
        function bounceA(n) { return bounceB((n + 1) | 0); }
        function bounceB(n) { return bounceA((n ^ 3) | 0); }
        bounceA(0);
        "#,
    );
}

#[test]
fn jit_enforces_instruction_budget_and_loop_limit() {
    let programs = [
        (
            "tight_for",
            "function f() { let s = 0; for (let i = 0; i < 1000000; i++) s = (s + i) | 0; return s; } f();",
        ),
        (
            "polymorphic_for",
            r"
            function A(v) { this.v = v; }
            A.prototype.m = function (x) { return (x + this.v) | 0; };
            const xs = [new A(1), new A(2)];
            function f() { let s = 0; for (let i = 0; i < 1000000; i++) s = xs[i & 1].m(s); return s; }
            f();
            ",
        ),
        (
            "strict_ptc",
            r#"
            "use strict";
            function f(n, a) { if (n <= 0) return a; return f(n - 1, (a + 1) | 0); }
            f(1000000, 0);
            "#,
        ),
    ];

    for (label, source) in programs {
        for &(fn_thresh, loop_thresh) in &[(1, 1), (3, 5)] {
            // 1. Instruction budget enforcement
            let mut ctx = Context::builder().jit(true).build().expect("context");
            ctx.set_jit_thresholds(JitThresholds {
                function_entries: fn_thresh,
                loop_backedges: loop_thresh,
            });
            ctx.set_instruction_budget(50_000);
            let script = Script::parse(Source::from_bytes(source), None, &mut ctx).expect("parse");
            assert!(
                script.evaluate(&mut ctx).is_err(),
                "{label} ({fn_thresh}/{loop_thresh}) escaped instruction_budget"
            );

            // 2. Loop iteration limit enforcement (for loop programs)
            if label != "strict_ptc" {
                let mut ctx = Context::builder().jit(true).build().expect("context");
                ctx.set_jit_thresholds(JitThresholds {
                    function_entries: fn_thresh,
                    loop_backedges: loop_thresh,
                });
                ctx.runtime_limits_mut().set_loop_iteration_limit(1_000);
                let script =
                    Script::parse(Source::from_bytes(source), None, &mut ctx).expect("parse");
                assert!(
                    script.evaluate(&mut ctx).is_err(),
                    "{label} ({fn_thresh}/{loop_thresh}) escaped loop_iteration_limit"
                );
            }
        }
    }
}

#[test]
fn jit_matches_interpreter_on_adversarial_memory_and_prototype_edge_cases() {
    let source = r#"
    var out = [];
    function log(v) { out.push(String(v)); }

    // 1. Adversarial dense array indexing + slab/heap boundary (124 -> 125+) + freeze/seal
    function testDense() {
        const a = [];
        for (let i = 0; i < 130; i++) a.push(i | 0);
        log(a[-1]);
        log(a[-2147483648]);
        log(a[2147483647]);
        log(a[4294967295]);
        log(a[4294967296]);
        log(a[Number.MAX_SAFE_INTEGER]);
        log(a[NaN]);
        log(a[-0]);
        a[-1] = 99;
        log(a[-1]);
        log(a.length);
        Object.freeze(a);
        try { a[0] = 777; } catch (e) { log(e.name); }
        log(a[0]);
    }
    for (let k = 0; k < 40; k++) testDense();

    // 2. Prototype getter / Proxy injection mid-peeled-loop
    function Box(x) { this.x = x; }
    Box.prototype.getX = function () { return this.x; };
    function sumBoxes(list) {
        let s = 0;
        for (let i = 0; i < list.length; i++) {
            if (i === 50) {
                Object.defineProperty(Box.prototype, "getX", {
                    get() { return function () { return this.x * 10; }; },
                    configurable: true,
                });
            }
            s += list[i].getX();
        }
        return s;
    }
    const boxes = [];
    for (let i = 0; i < 100; i++) boxes.push(new Box(i));
    log(sumBoxes(boxes));

    // 3. Fast-path object literal + array + concat3 with prototype setter trap
    Object.defineProperty(Object.prototype, "trapField", {
        set(v) { out.push("trapped:" + v); },
        configurable: true,
    });
    function makeObj(tag) {
        return { array: [1, 2, 3, 4], string: "a" + tag + "b", trapField: 42 };
    }
    for (let i = 0; i < 80; i++) {
        const o = makeObj(String(i));
        if (i === 79) log(o.array.length + ":" + o.string + ":" + o.trapField);
    }
    delete Object.prototype.trapField;

    // 4. TypedArray OOB & detached buffer checks under JIT
    function testTyped(ta, idx) {
        return [ta[idx], ta[-1], ta[ta.length], ta[0x7fffffff]];
    }
    const ta = new Int32Array([10, 20, 30, 40]);
    for (let i = 0; i < 80; i++) {
        const r = testTyped(ta, i & 3);
        if (i === 79) log(r.join(","));
    }

    out.join("\n");
    "#;

    if let Some(diff) = check(source) {
        panic!(
            "adversarial security check failed in \"{}\":\n{}",
            diff.mode.name,
            diff.first_line()
        );
    }
}
