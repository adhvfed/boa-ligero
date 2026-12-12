use std::{
    thread,
    time::{Duration, Instant},
};

use crate::{
    Context, Source,
    context::InterruptHandle,
    error::EngineError,
    jit::{JitThresholds, baseline::OptimizingTier},
    vm::clock_probe,
};

fn build_jit_context(optimizing: Option<Box<OptimizingTier>>) -> Context {
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.with_jit_backend_mut(|backend| {
        backend.optimizing = optimizing;
    });
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    context
}

// Arm the watchdog before evaluation, but wait for the JIT loop itself.
// On timeout still request interruption so a missed notification fails the test.
fn interrupt_during_loop(handle: &InterruptHandle) -> thread::JoinHandle<()> {
    let ready = clock_probe::wait_for_jit_loop();
    let handle = handle.clone();
    thread::spawn(move || {
        let result = ready.recv_timeout(Duration::from_secs(2));
        handle.interrupt();
        result.expect("compiled loop must reach the JIT preemption check");
    })
}

#[test]
fn interrupt_handle_preserves_full_jit_tiers_enabled() {
    let mut context = build_jit_context(OptimizingTier::new(4, true));
    context.with_jit_backend_mut(|backend| {
        if let Some(tier) = backend.optimizing.as_mut() {
            tier.set_loop_threshold(4);
        }
    });
    let _handle = context.interrupt_handle();

    let result = context
        .eval(Source::from_bytes(
            r#"
            function add(a, b) { return (a + b) | 0; }
            function callHeavy(n) {
                let s = 0;
                for (let i = 0; i < n; ++i) {
                    s = add(s, i);
                }
                return s;
            }
            const arr = [];
            for (let i = 0; i < 64; ++i) arr[i] = i | 0;
            function loopHeavy(a, n) {
                let s = 0;
                for (let i = 0; i < n; ++i) {
                    s = (s + a[i & 63]) | 0;
                }
                return s;
            }
            let total = 0;
            for (let k = 0; k < 20; ++k) {
                total = (total + callHeavy(200) + loopHeavy(arr, 1000)) | 0;
            }
            total;
            "#,
        ))
        .expect("JIT script with InterruptHandle should succeed");
    assert!(result.as_i32().is_some());

    let stats = context.jit_stats().expect("JIT stats");
    assert!(
        stats.native_entries > 0,
        "expected baseline/native entries with InterruptHandle active: {stats:?}"
    );
    assert!(
        stats.optimizing.entries > 0,
        "expected optimizing tier entries with InterruptHandle active: {stats:?}"
    );
    assert!(
        stats.optimizing.loop_compiled > 0 && stats.optimizing.loop_entries > 0,
        "expected loop kernel compilation and entries with InterruptHandle active: {stats:?}"
    );
}

#[test]
fn interrupt_handle_preempts_baseline_infinite_loop() {
    let mut context = build_jit_context(None);
    let handle = context.interrupt_handle();

    context
        .eval(Source::from_bytes(
            r#"
            function spin(limit) {
                let x = 0;
                for (let i = 0; i < limit; ++i) {
                    x = (x + 1) | 0;
                }
                return x;
            }
            spin(100);
            spin(100);
            "#,
        ))
        .expect("warm baseline function");
    assert!(
        context.jit_stats().expect("stats").native_entries > 0,
        "function should be compiled to baseline/native JIT"
    );

    let trigger = interrupt_during_loop(&handle);

    let start = Instant::now();
    let err = context
        .eval(Source::from_bytes("spin(1e15);"))
        .expect_err("infinite loop should be interrupted");
    let elapsed = start.elapsed();
    trigger.join().expect("interrupt thread");

    assert_eq!(err.as_engine(), Some(&EngineError::Interrupted));
    assert!(
        elapsed < Duration::from_secs(2),
        "interrupt took too long: {elapsed:?}"
    );

    // Clearing the interrupt lets subsequent JIT calls succeed cleanly.
    handle.clear();
    let recovered = context
        .eval(Source::from_bytes("spin(50);"))
        .expect("execution should recover after clearing interrupt");
    assert_eq!(recovered.as_i32(), Some(50));
}

#[test]
fn interrupt_handle_preempts_optimizing_infinite_loop() {
    let mut context = build_jit_context(OptimizingTier::new(4, true));
    let handle = context.interrupt_handle();

    context
        .eval(Source::from_bytes(
            r#"
            const state = { step: 1, last: 0 };
            function spin(obj, limit) {
                let x = 0;
                for (let i = 0; i < limit; ++i) {
                    x = (x + obj.step) | 0;
                    obj.last = x;
                }
                return x;
            }
            function run(limit) {
                return spin(state, limit);
            }
            for (let k = 0; k < 16; ++k) run(10);
            "#,
        ))
        .expect("warm optimizing function");

    let before = context.jit_stats().expect("stats").optimizing;
    assert!(
        before.entries > 0,
        "expected optimizing tier to be active before interrupt: {before:?}"
    );

    let trigger = interrupt_during_loop(&handle);

    let err = context
        .eval(Source::from_bytes("run(1e15);"))
        .expect_err("optimizing infinite loop should be interrupted");
    trigger.join().expect("interrupt thread");
    assert_eq!(err.as_engine(), Some(&EngineError::Interrupted));

    let after_interrupt = context.jit_stats().expect("stats").optimizing;
    assert!(
        after_interrupt.entries > before.entries,
        "expected optimizing tier entry during interrupted call: before={before:?} after={after_interrupt:?}"
    );
    assert_eq!(
        after_interrupt.exits, before.exits,
        "preemption must not count as a guard exit or retire optimizing artifact"
    );

    // Recovery: clear interrupt and verify the optimizing artifact is still active.
    handle.clear();
    let recovered = context
        .eval(Source::from_bytes("run(25);"))
        .expect("optimizing function should recover after clearing interrupt");
    assert_eq!(recovered.as_i32(), Some(25));
    let after_recovery = context.jit_stats().expect("stats").optimizing;
    assert!(
        after_recovery.entries > after_interrupt.entries,
        "optimizing artifact should remain enabled after preemption: {after_recovery:?}"
    );
}

#[test]
fn interrupt_handle_preempts_numeric_loop_kernel() {
    let mut tier = OptimizingTier::new(u32::MAX, false).expect("optimizing tier");
    tier.set_loop_threshold(4);
    let mut context = build_jit_context(Some(tier));
    let handle = context.interrupt_handle();

    context
        .eval(Source::from_bytes(
            r#"
            const arr = [];
            for (let i = 0; i < 64; ++i) arr[i] = i | 0;
            function runLoop(a, limit) {
                let s = 0;
                for (let i = 0; i < limit; ++i) {
                    s = (s + a[i & 63]) | 0;
                }
                return s;
            }
            for (let k = 0; k < 6; ++k) runLoop(arr, 100);
            "#,
        ))
        .expect("warm loop kernel");

    let before = context.jit_stats().expect("stats").optimizing;
    assert!(
        before.loop_compiled > 0 && before.loop_entries > 0,
        "expected numeric loop kernel to be compiled and entered: {before:?}"
    );

    let trigger = interrupt_during_loop(&handle);

    let err = context
        .eval(Source::from_bytes("runLoop(arr, 2147483647);"))
        .expect_err("numeric loop kernel should be interrupted");
    trigger.join().expect("interrupt thread");
    assert_eq!(err.as_engine(), Some(&EngineError::Interrupted));

    let after_interrupt = context.jit_stats().expect("stats").optimizing;
    assert!(
        after_interrupt.loop_entries > before.loop_entries,
        "expected loop kernel entry during interrupted call: before={before:?} after={after_interrupt:?}"
    );
    assert_eq!(
        after_interrupt.loop_exits, before.loop_exits,
        "preemption must not penalize loop_exits: before={before:?} after={after_interrupt:?}"
    );

    // Recovery: clear interrupt and verify the loop kernel runs again immediately.
    handle.clear();
    let recovered = context
        .eval(Source::from_bytes("runLoop(arr, 1000);"))
        .expect("loop kernel should recover after clearing interrupt");
    assert!(recovered.as_i32().is_some());
    let after_recovery = context.jit_stats().expect("stats").optimizing;
    assert!(
        after_recovery.loop_entries > after_interrupt.loop_entries,
        "loop kernel should remain active after preemption: {after_recovery:?}"
    );
}

#[test]
fn interrupt_handle_preempts_mutual_recursion_without_loops() {
    for optimizing in [false, true] {
        let tier = optimizing.then(|| OptimizingTier::new(4, true).expect("optimizing tier"));
        let mut context = build_jit_context(tier);
        let handle = context.interrupt_handle();

        context
            .eval(Source::from_bytes(
                r#"
                function ping(n) {
                    if (n <= 0) return 0;
                    return pong(n - 1);
                }
                function pong(n) {
                    if (n <= 0) return 0;
                    return ping(n - 1);
                }
                ping(16);
                ping(16);
                ping(16);
                ping(16);
                "#,
            ))
            .expect("warm mutually recursive functions");

        let stats = context.jit_stats().expect("stats");
        assert!(
            stats.native_entries > 0,
            "optimizing={optimizing}: {stats:?}"
        );
        if optimizing {
            assert!(
                stats.optimizing.entries > 0,
                "expected optimizing tier entries for mutual recursion: {stats:?}"
            );
        }

        // Trigger interrupt and invoke the already-compiled loop-free recursion.
        handle.interrupt();
        context.preemption_countdown = 1;
        let err = context
            .eval(Source::from_bytes("ping(20);"))
            .expect_err("mutually recursive JIT call should be interrupted");
        assert_eq!(
            err.as_engine(),
            Some(&EngineError::Interrupted),
            "optimizing={optimizing}"
        );

        handle.clear();
        let recovered = context
            .eval(Source::from_bytes("ping(10);"))
            .expect("mutual recursion should recover after clearing interrupt");
        assert_eq!(recovered.as_i32(), Some(0));
    }
}

#[test]
fn interrupt_handle_attached_after_jit_compilation() {
    // Compile baseline, optimizing, and loop kernel code BEFORE attaching any
    // InterruptHandle or execution deadline.
    let mut context = build_jit_context(OptimizingTier::new(4, true));
    context.with_jit_backend_mut(|backend| {
        if let Some(tier) = backend.optimizing.as_mut() {
            tier.set_loop_threshold(4);
        }
    });

    context
        .eval(Source::from_bytes(
            r#"
            const state = { step: 1, last: 0 };
            const arr = [];
            for (let i = 0; i < 64; ++i) arr[i] = i | 0;
            function optSpin(obj, limit) {
                let x = 0;
                for (let i = 0; i < limit; ++i) {
                    x = (x + obj.step) | 0;
                    obj.last = x;
                }
                return x;
            }
            function runOptSpin(limit) {
                return optSpin(state, limit);
            }
            function loopSpin(a, limit) {
                let s = 0;
                for (let i = 0; i < limit; ++i) {
                    s = (s + a[i & 63]) | 0;
                }
                return s;
            }
            for (let k = 0; k < 16; ++k) {
                runOptSpin(10);
                loopSpin(arr, 100);
            }
            "#,
        ))
        .expect("compile all JIT tiers before attaching InterruptHandle");

    let stats = context.jit_stats().expect("stats");
    assert!(stats.optimizing.entries > 0, "{stats:?}");
    assert!(stats.optimizing.loop_compiled > 0, "{stats:?}");

    // NOW attach the InterruptHandle AFTER compilation.
    let handle = context.interrupt_handle();

    // 1. Preempt the already-compiled optimizing function.
    let before_opt = context.jit_stats().expect("stats").optimizing.entries;
    let t1 = interrupt_during_loop(&handle);
    let err1 = context
        .eval(Source::from_bytes("runOptSpin(1e15);"))
        .expect_err("already-compiled optimizing loop must be interrupted");
    t1.join().expect("thread 1");
    assert_eq!(err1.as_engine(), Some(&EngineError::Interrupted));
    assert!(
        context.jit_stats().expect("stats").optimizing.entries > before_opt,
        "expected already-compiled optimizing function to run during preemption"
    );

    // 2. Clear and preempt the already-compiled numeric loop kernel.
    handle.clear();
    let before_loop = context.jit_stats().expect("stats").optimizing.loop_entries;
    let t2 = interrupt_during_loop(&handle);
    let err2 = context
        .eval(Source::from_bytes("loopSpin(arr, 2147483647);"))
        .expect_err("already-compiled loop kernel must be interrupted");
    t2.join().expect("thread 2");
    assert_eq!(err2.as_engine(), Some(&EngineError::Interrupted));
    assert!(
        context.jit_stats().expect("stats").optimizing.loop_entries > before_loop,
        "expected already-compiled loop kernel to run during preemption"
    );
}

#[test]
fn execution_deadline_preempts_is_uncatchable_and_recovers_without_retiring() {
    let mut context = build_jit_context(OptimizingTier::new(4, true));
    context.with_jit_backend_mut(|backend| {
        if let Some(tier) = backend.optimizing.as_mut() {
            tier.set_loop_threshold(4);
        }
    });

    context
        .eval(Source::from_bytes(
            r#"
            let caught = false;
            const state = { step: 1, last: 0 };
            function guardedSpin(limit) {
                try {
                    let x = 0;
                    for (let i = 0; i < limit; ++i) {
                        x = (x + 1) | 0;
                    }
                    return x;
                } catch (e) {
                    caught = true;
                    return -1;
                }
            }
            function hotOpt(obj, limit) {
                let x = 0;
                for (let i = 0; i < limit; ++i) {
                    x = (x + obj.step) | 0;
                    obj.last = x;
                }
                return x;
            }
            function runHotOpt(limit) {
                return hotOpt(state, limit);
            }
            for (let k = 0; k < 16; ++k) {
                guardedSpin(20);
                runHotOpt(10);
            }
            "#,
        ))
        .expect("warm functions");

    let before = context.jit_stats().expect("stats").optimizing;
    assert!(before.entries > 0, "{before:?}");

    // Deadline expiry must be uncatchable even inside try/catch.
    context.replace_execution_deadline(Some(Instant::now() + Duration::from_millis(20)));
    let err = context
        .eval(Source::from_bytes("guardedSpin(1e15);"))
        .expect_err("deadline should abort try/catch loop");
    assert_eq!(
        err.as_engine(),
        Some(&EngineError::ExecutionDeadlineExceeded)
    );

    // Reset deadline and verify try/catch did NOT catch it.
    context.replace_execution_deadline(None);
    let caught = context
        .eval(Source::from_bytes("caught;"))
        .expect("read caught flag");
    assert_eq!(caught.as_boolean(), Some(false));

    // The first call exercises the real deadline. For the tier assertion,
    // expire the clock during the loop, independently of scheduler delays.
    let before = context.jit_stats().expect("stats").optimizing;
    let reached_loop = clock_probe::wait_for_jit_loop();
    clock_probe::start(Some(4));
    context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(2)));
    let err = context
        .eval(Source::from_bytes("runHotOpt(1e15);"))
        .expect_err("deadline should abort optimizing loop");
    clock_probe::finish();
    reached_loop
        .try_recv()
        .expect("the deadline must allow the compiled loop to start");
    assert_eq!(
        err.as_engine(),
        Some(&EngineError::ExecutionDeadlineExceeded)
    );

    context.replace_execution_deadline(None);
    let after_deadline = context.jit_stats().expect("stats").optimizing;
    assert!(
        after_deadline.entries > before.entries,
        "expected optimizing entry during deadline call: before={before:?} after={after_deadline:?}"
    );
    assert_eq!(
        after_deadline.exits, before.exits,
        "deadline preemption must not count as a guard exit"
    );

    let recovered = context
        .eval(Source::from_bytes("runHotOpt(42);"))
        .expect("hotOpt should succeed after clearing deadline");
    assert_eq!(recovered.as_i32(), Some(42));
    let after_recovery = context.jit_stats().expect("stats").optimizing;
    assert!(
        after_recovery.entries > after_deadline.entries,
        "optimizing artifact should stay active after deadline recovery: {after_recovery:?}"
    );
}

#[test]
fn exact_instruction_budget_and_loop_limit_remain_exact_with_interrupt_handle() {
    let source = r#"
        function sum(n) {
            let s = 0;
            for (let i = 0; i < n; ++i) {
                s = (s + i) | 0;
            }
            return s;
        }
        sum(30);
    "#;

    // Loop iteration limit must remain exact even when an InterruptHandle is attached.
    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let mut jit = build_jit_context(OptimizingTier::new(4, true));
    let _handle = jit.interrupt_handle();
    interpreter
        .runtime_limits_mut()
        .set_loop_iteration_limit(10);
    jit.runtime_limits_mut().set_loop_iteration_limit(10);

    let interp_err = interpreter
        .eval(Source::from_bytes(source))
        .expect_err("interpreter should hit loop iteration limit");
    let jit_err = jit
        .eval(Source::from_bytes(source))
        .expect_err("JIT should hit exact loop iteration limit");
    assert_eq!(interp_err.to_string(), jit_err.to_string());

    // Exact instruction budget must remain exact even when an InterruptHandle is attached.
    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let mut jit = build_jit_context(OptimizingTier::new(4, true));
    let _handle = jit.interrupt_handle();
    interpreter.set_instruction_budget(25);
    jit.set_instruction_budget(25);

    let interp_err = interpreter
        .eval(Source::from_bytes(source))
        .expect_err("interpreter should hit exact instruction budget");
    let jit_err = jit
        .eval(Source::from_bytes(source))
        .expect_err("JIT should hit exact instruction budget");
    assert_eq!(interp_err.as_engine(), jit_err.as_engine());
    assert_eq!(
        jit_err.as_engine(),
        Some(&EngineError::NoInstructionsRemain)
    );
}
