#![allow(unused_crate_dependencies)]

//! Tests for scripts that recurse through native code, run with the limits that the Ligero
//! browser sets, on threads with a known size of native stack.
//!
//! Without a check, such a script runs the native stack out and aborts the whole process. An
//! overflow here ends the test process with a message that names the thread.

use std::{process::Command, sync::Mutex, thread};

use boa_engine::{Context, Source};

/// The sizes of native stack, in `KiB`, that the scripts run on.
const STACKS_KIB: [usize; 3] = [2 * 1024, 4 * 1024, 8 * 1024];

/// The limits of the Ligero browser.
fn ligero_context() -> Context {
    let mut context = Context::default();
    let limits = context.runtime_limits_mut();
    limits.set_recursion_limit(12_288);
    limits.set_host_frame_cost(16);
    limits.set_stack_size_limit(65_536);
    context
}

/// Each case is a script that recurses through native code until a limit stops it.
/// It evaluates to `ok`, or to the name of the error that it catches.
const CASES: &[(&str, &str)] = &[
    (
        "yield*",
        "function* g(n) { if (n > 0) yield* g(n - 1); else yield 1; } [...g(100000)].length",
    ),
    (
        "direct eval",
        "function f(n) { return n >= 100000 ? 0 : eval('f(' + (n + 1) + ')'); } f(0)",
    ),
    (
        "indirect eval",
        "globalThis.f = function (n) { return n >= 100000 ? 0 : (0, eval)('f(' + (n + 1) + ')'); }; f(0)",
    ),
    (
        "Function parameters",
        "function f(n) { return n > 0 ? Function({ toString() { f(n - 1); return 'a'; } }, '') : 0; } f(100000)",
    ),
    (
        "new Function body",
        "function f(n) { return n > 0 ? new Function({ toString() { f(n - 1); return ''; } }) : 0; } f(100000)",
    ),
    (
        "generator Function",
        "var G = Object.getPrototypeOf(function* () {}).constructor; function f(n) { return n > 0 ? G({ toString() { f(n - 1); return ''; } }) : 0; } f(100000)",
    ),
    (
        "sort",
        "function f(n) { return [2, 1].sort(function (a, b) { if (n > 0) f(n - 1); return a - b; }); } f(100000)",
    ),
    (
        "replace",
        "function f(n) { return 'a'.replace('a', function () { return n > 0 ? f(n - 1) : 'b'; }); } f(100000)",
    ),
    (
        "toPrimitive",
        "function f(n) { return n > 0 ? ({ [Symbol.toPrimitive]() { return f(n - 1) + ''; } }) + '' : 'x'; } f(100000)",
    ),
    (
        "toLocaleString",
        "var a = []; for (var i = 0; i < 100000; i++) a = [a]; a.toLocaleString()",
    ),
    (
        "String of arrays",
        "var a = []; for (var i = 0; i < 100000; i++) a = [a]; String(a)",
    ),
    (
        "map",
        "function f(n) { return n > 0 ? [1].map(function () { return f(n - 1); }) : 0; } f(100000)",
    ),
    (
        "Reflect.apply",
        "function f(n) { return n > 0 ? Reflect.apply(f, null, [n - 1]) : 0; } f(100000)",
    ),
    (
        "getter",
        "var o = {}; for (var i = 0; i < 100000; i++) { var p = o; o = { get x() { return p.x; } }; } o.x",
    ),
    (
        "proxy apply",
        "var q = new Proxy(function () {}, { apply() { return q(); } }); q()",
    ),
    (
        "proxy chain",
        "var p = {x: 1}; for (var i = 0; i < 100000; i++) p = new Proxy(p, {}); p.x",
    ),
    (
        "bound instanceof",
        "var f = function () {}; for (var i = 0; i < 20000; i++) f = f.bind(null); ({}) instanceof f",
    ),
    (
        "JSON.stringify",
        "var a = []; for (var i = 0; i < 100000; i++) a = [a]; JSON.stringify(a)",
    ),
    (
        "JSON.parse reviver",
        "JSON.parse('['.repeat(100000) + ']'.repeat(100000), function (k, v) { return v; })",
    ),
    (
        "flat",
        "var a = []; for (var i = 0; i < 100000; i++) a = [a]; a.flat(Infinity)",
    ),
];

/// Runs `script` in a context with the Ligero limits, and gives what it evaluates to as text.
fn run_script(script: &str) -> String {
    let mut context = ligero_context();
    match context.eval(Source::from_bytes(script)) {
        Ok(value) => value.to_string(&mut context).map_or_else(
            |_| "unprintable".into(),
            |string| string.to_std_string_escaped(),
        ),
        Err(error) => format!("uncaught {error}"),
    }
}

/// Only one script runs at a time: they use a lot of memory.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The script that runs a case, and gives `ok`, or the name of the error that it catches.
fn catching(script: &str) -> String {
    format!("(function () {{ try {{ {script}; return 'ok'; }} catch (e) {{ return e.name; }} }})()")
}

fn run_on_stack(kib: usize, script: String) -> String {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    thread::Builder::new()
        .name(format!("script on {kib} KiB"))
        .stack_size(kib * 1024)
        .spawn(move || run_script(&script))
        .expect("the thread should start")
        .join()
        .expect("the thread should not panic")
}

/// The sizes of stack, in `KiB`, that the scripts are checked on. With the JIT, the frames that
/// a call through native code uses are larger, so 4 `MiB` is not enough for the limits that the
/// Ligero browser sets. `stack_margin_table` shows the sizes that each build needs.
const CHECKED_KIB: &[usize] = if cfg!(feature = "jit") {
    &[8 * 1024]
} else {
    &[4 * 1024, 8 * 1024]
};

#[test]
fn recursion_through_native_code_is_a_catchable_range_error() {
    for (name, script) in CASES {
        for &kib in CHECKED_KIB {
            let result = run_on_stack(kib, catching(script));
            assert_eq!(result, "RangeError", "{name} on {kib} KiB");
        }
    }
}

#[test]
fn a_generator_that_hits_the_limit_stays_suspended_and_usable() {
    let script = "
        var generators = [];
        function make(n) {
            var generator = (function* () { if (n > 0) yield* make(n - 1); else yield 'bottom'; })();
            generators.push(generator);
            return generator;
        }
        var r = [];
        try { make(100000).next(); r.push('no error'); } catch (e) { r.push(e.name); }
        // The generator that was refused is still suspended, so it can resume.
        var refused = generators[generators.length - 1];
        try { refused.next(); r.push('resumed'); } catch (e) { r.push(e.name); }
        // The generators that were running when the error came completed.
        r.push(generators[0].next().done);
        // A new generator works.
        function* small() { yield 1; yield 2; }
        r.push([...small()].join());
        r.join()
    ";
    let result = run_on_stack(8 * 1024, script.to_owned());
    assert_eq!(result, "RangeError,RangeError,true,1,2");
}

#[test]
fn the_limit_is_not_used_up_by_generators_eval_and_await() {
    let script = "
        function depth(kind) {
            var reached = 0;
            function* g(n) { reached = n; yield* g(n + 1); }
            function f(n) { reached = n; return eval('f(' + (n + 1) + ')'); }
            try { kind === 'yield' ? g(0).next() : f(0); } catch (e) {}
            return reached;
        }
        var before = [depth('yield'), depth('eval')];
        function* small() { yield 1; yield 2; }
        for (var i = 0; i < 30000; i++) { for (var x of small()) {} eval('1'); }
        (async function () { for (var i = 0; i < 3000; i++) await i; })();
        var after = [depth('yield'), depth('eval')];
        before.join() === after.join() ? 'same' : before.join() + ' / ' + after.join()
    ";
    assert_eq!(run_on_stack(8 * 1024, script.to_owned()), "same");
}

#[test]
fn deep_yield_star_and_eval_work_below_the_limit() {
    let script = "
        function* g(n) { if (n > 0) yield* g(n - 1); else yield 1; }
        function f(n) { return n >= 300 ? 0 : eval('f(' + (n + 1) + ')'); }
        [...g(300)].length + ',' + f(0)
    ";
    // With the JIT, each level uses more native stack: in a test build, 2 `MiB` fits about
    // 280 levels of `yield*` or 230 of `eval`.
    let kib = if cfg!(feature = "jit") { 4 } else { 2 } * 1024;
    assert_eq!(run_on_stack(kib, script.to_owned()), "1,0");
}

#[test]
fn an_error_from_a_proxy_that_calls_itself_is_caught_at_the_top_level() {
    let script = "
        var q = new Proxy(function () {}, { apply() { return q(); } });
        var r = [];
        try { q(); r.push('no error'); } catch (e) { r.push(e.name); }
        try { q(); r.push('no error'); } catch (e) { r.push(e.name); }
        r.join()
    ";
    for &kib in CHECKED_KIB {
        assert_eq!(
            run_on_stack(kib, script.to_owned()),
            "RangeError,RangeError",
            "{kib} KiB"
        );
    }
}

/// A child process that runs one case on one stack size. It does nothing in the test run.
#[test]
fn child() {
    let Ok(request) = std::env::var("NATIVE_RECURSION_CHILD") else {
        return;
    };
    let (index, kib) = request.split_once(',').expect("index,kib");
    let index: usize = index.parse().expect("index");
    let kib: usize = kib.parse().expect("kib");
    let script = CASES[index].1;
    println!("\nRESULT {}", run_on_stack(kib, catching(script)));
}

/// Prints, for each case and each stack size, what a child process gave: `ok`, the error that
/// the script caught, or `ABORT` if the stack ran out. Run it with `--ignored --nocapture`.
#[test]
#[ignore = "prints a table"]
fn stack_margin_table() {
    let executable = std::env::current_exe().expect("the test executable");
    println!("| case | 2 MiB | 4 MiB | 8 MiB |");
    println!("|---|---|---|---|");
    for (index, (name, _)) in CASES.iter().enumerate() {
        let mut cells = Vec::new();
        for kib in STACKS_KIB {
            let output = Command::new(&executable)
                .args(["child", "--exact", "--nocapture", "--test-threads=1"])
                .env("NATIVE_RECURSION_CHILD", format!("{index},{kib}"))
                .output()
                .expect("the child should start");
            let text = String::from_utf8_lossy(&output.stdout);
            let cell = text
                .lines()
                .find_map(|line| line.strip_prefix("RESULT "))
                .map_or_else(|| "ABORT".to_owned(), str::to_owned);
            cells.push(cell);
        }
        println!("| {name} | {} |", cells.join(" | "));
    }
}
