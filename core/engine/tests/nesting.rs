#![allow(unused_crate_dependencies)]

//! Tests for deeply nested source text, JSON and data.
//!
//! Without limits, code that follows the nesting runs the native stack out and
//! aborts the whole process. Each test runs its scripts on a thread with a small
//! native stack, so such a failure ends the test process with a message that
//! names the test.

use std::{sync::Mutex, thread};

use boa_engine::{Context, Source};
use boa_parser::{MAX_NESTING_DEPTH, MAX_TREE_HEIGHT};

/// The sizes of native stack that the scripts run on: the default of a Rust thread, and the
/// stack of the main thread on most systems.
const STACKS: [usize; 2] = [2 * 1024 * 1024, 8 * 1024 * 1024];

/// Source that nests deeply uses a lot of memory. The tests wait for each other, so
/// that only one of them runs a script at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Runs `script` on a thread with a native stack of `stack` bytes, and returns the string
/// that it evaluates to.
fn run_on(stack: usize, script: String) -> String {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    thread::Builder::new()
        .name(format!("script on {} KiB", stack / 1024))
        .stack_size(stack)
        .spawn(move || {
            let mut context = Context::default();
            let value = context
                .eval(Source::from_bytes(&script))
                .map_err(|error| error.to_string())
                .and_then(|value| {
                    value
                        .to_string(&mut context)
                        .map(|string| string.to_std_string_escaped())
                        .map_err(|error| error.to_string())
                });
            // The same context still works after the script.
            let again = context
                .eval(Source::from_bytes("1 + 1"))
                .expect("the context should work after the script");
            assert_eq!(again.as_number(), Some(2.0));
            value.unwrap_or_else(|error| format!("uncaught {error}"))
        })
        .expect("the thread should start")
        .join()
        .expect("the thread should not panic")
}

/// Runs `script` on every stack size, expects the same result on all of them, and returns it.
fn run(script: impl Into<String>) -> String {
    let script = script.into();
    let mut results = STACKS.iter().map(|&stack| run_on(stack, script.clone()));
    let first = results.next().expect("there is a stack size");
    for other in results {
        assert_eq!(first, other, "the stack sizes should give the same result");
    }
    first
}

/// A script that tries each of the sources that `kinds` builds, in one context, and gives the
/// kinds that did not behave. `kinds` is a JavaScript array of `[name, build, levels]`, where
/// `build(n)` makes the source that nests `n` times and each repeat adds `levels` levels.
/// `limit` is the number of levels that the parser allows.
fn limit_script(kinds: &str, limit: usize) -> String {
    format!(
        "
        var limit = {limit};
        var failures = [];
        function attempt(build, n) {{
            try {{ (0, eval)(build(n)); return 'ok'; }} catch (e) {{ return e.name; }}
        }}
        for (var [name, build, levels] of {kinds}) {{
            var under = Math.floor(limit / levels) - 10;
            var over = Math.floor(limit / levels) + 10;
            var result = attempt(build, under);
            // A pattern can fail when it runs.
            if (result !== 'ok' && result !== 'TypeError') failures.push(name + ' under: ' + result);
            for (var n of [over, 100000]) {{
                result = attempt(build, n);
                if (result !== 'RangeError') failures.push(name + ' ' + n + ': ' + result);
            }}
        }}
        failures.join('; ')
        "
    )
}

const NESTING_KINDS: &str = r"[
    ['array', n => '['.repeat(n) + ']'.repeat(n), 1],
    ['parentheses', n => '('.repeat(n) + '1' + ')'.repeat(n), 1],
    ['object', n => '({a:'.repeat(n) + '1' + '})'.repeat(n), 2],
    ['block', n => '{'.repeat(n) + '}'.repeat(n), 1],
    ['function expression', n => '(function(){'.repeat(n) + '})'.repeat(n), 4],
    ['function declaration', n => 'function f(){'.repeat(n) + '}'.repeat(n), 1],
    ['arrow function', n => '()=>'.repeat(n) + '1', 1],
    ['unary operator', n => '!'.repeat(n) + '1', 1],
    ['template', n => '`${'.repeat(n) + '1' + '}`'.repeat(n), 1],
    ['new', n => 'new '.repeat(n) + 'Object', 1],
    ['binding pattern', n => 'var ' + '['.repeat(n) + 'a' + ']'.repeat(n) + '=[]', 1],
    ['call argument', n => '(function(x){return x})('.repeat(n) + '1' + ')'.repeat(n), 1],
]";

/// A chain that the parser builds in a loop. Each repeat adds one to the height of the tree.
const CHAIN_KINDS: &str = r"[
    ['binary operator', n => '1' + '+1'.repeat(n), 1],
    ['comma', n => '1' + ',1'.repeat(n), 1],
    ['member access', n => 'var q={};q.q=q;q' + '.q'.repeat(n), 1],
    ['call', n => 'var f=function(){return f};f' + '()'.repeat(n), 1],
]";

/// Evaluates `build`, a JavaScript expression that makes source, and gives `ok`, or the name
/// of the error that a script can catch.
fn eval_source(build: &str) -> String {
    format!("var r; try {{ (0, eval)({build}); r = 'ok'; }} catch (e) {{ r = e.name; }} r")
}

#[test]
fn nesting_just_under_and_over_the_limit() {
    assert_eq!(
        run_on(
            STACKS[0],
            limit_script(NESTING_KINDS, MAX_NESTING_DEPTH as usize)
        ),
        ""
    );
}

#[test]
fn chains_just_under_and_over_the_limit() {
    assert_eq!(
        run_on(
            STACKS[0],
            limit_script(CHAIN_KINDS, MAX_TREE_HEIGHT as usize)
        ),
        ""
    );
}

/// The bytecode compiler has functions that call themselves for these forms. How much native
/// stack a level uses depends on how the build inlines them, so each form runs at many depths.
#[test]
fn forms_that_the_bytecode_compiler_recurses_over_do_not_overflow() {
    let script = r"
        var forms = {
            'class in a static block': n => 'class A{static{'.repeat(n) + '}}'.repeat(n),
            'class expression in a static block': n => '(class{static{'.repeat(n) + '}})'.repeat(n),
            'class in an extends clause': n => '(' + 'class extends '.repeat(n) + 'Object' + '{}'.repeat(n) + ')',
            'class in a field': n => '(class{static x='.repeat(n) + '1' + '})'.repeat(n),
            'class in a method key': n => '(class{['.repeat(n) + '1' + '](){}})'.repeat(n),
            'call chain': n => 'var f=function(){return f};f' + '()'.repeat(n),
            'discarded call chain': n => '(function(){var f=function(){return f};f' + '()'.repeat(n) + ';})()',
            'call argument': n => 'var g=function(x){return x};' + 'g('.repeat(n) + '1' + ')'.repeat(n),
            'new with arguments': n => 'new Object('.repeat(n) + ')'.repeat(n),
            'discarded parentheses': n => '(function(){' + '('.repeat(n) + 'Object()' + ')'.repeat(n) + ';})()',
            'parenthesized argument': n => 'Object(' + '('.repeat(n) + '1' + ')'.repeat(n) + ')',
            'optional chain': n => 'var a;' + '('.repeat(n) + 'a' + '?.b)'.repeat(n),
            'optional call': n => 'var a;' + '('.repeat(n) + 'a' + '?.b)'.repeat(n) + '()',
            'object pattern': n => 'var ' + '{a:'.repeat(n) + 'x' + '}'.repeat(n) + '={}',
            'assignment pattern': n => 'var x;' + '['.repeat(n) + 'x' + ']'.repeat(n) + '=[]',
            'parameter pattern': n => '(function(' + '['.repeat(n) + 'x' + ']'.repeat(n) + '){})([])',
            'catch pattern': n => 'try{throw []}catch(' + '['.repeat(n) + 'x' + ']'.repeat(n) + '){}',
        };
        // Each attempt has its own function, because the values of an error that passes through
        // many frames stay on the stack until the function that catches it returns.
        function attempt(build, n) {
            try { (0, eval)(build(n)); return 'ok'; } catch (e) { return e.name; }
        }
        var failures = [];
        for (var name in forms) {
            for (var n of [100, 1000, 2000, 3000, 4000, 4900, 7000, 9900, 20000]) {
                var result = attempt(forms[name], n);
                // Reading from a value that a form leaves undefined fails when it runs.
                var expected = n === 100 ? ['ok', 'TypeError'] : ['ok', 'TypeError', 'RangeError'];
                if (n === 20000) expected = ['RangeError'];
                if (!expected.includes(result)) failures.push(name + ' ' + n + ': ' + result);
            }
        }
        failures.join('; ')
    ";
    assert_eq!(run_on(STACKS[0], script.to_owned()), "");
}

#[test]
fn mixed_kinds_of_nesting_do_not_get_past_the_limit() {
    let mixed = [
        // Arrays that hold a chain: the nesting and the chain add up.
        "'['.repeat(4000) + '1' + '+1'.repeat(8000) + ']'.repeat(4000)",
        // Alternating kinds.
        "'[(function(){return {a:'.repeat(1500) + '1' + '}})()]'.repeat(1500)",
        "'(a=>[!'.repeat(2000) + '1' + '])'.repeat(2000)",
        // Chains inside chains.
        "'(1' + '+1'.repeat(6000) + ')' + '+1'.repeat(6000)",
        // A chain of calls whose arguments nest.
        "'var f=function(){return f};f' + '(['.repeat(3000) + ']'.repeat(3000) + ')()'.repeat(9000)",
    ];
    for build in mixed {
        assert_eq!(
            run_on(STACKS[0], eval_source(build)),
            "RangeError",
            "{build}"
        );
    }
}

#[test]
fn the_context_works_after_an_error_for_nesting() {
    let script = "
        var results = [];
        for (var i = 0; i < 3; i++) {
            try { (0, eval)('['.repeat(100000) + ']'.repeat(100000)); results.push('ok'); }
            catch (e) { results.push(e instanceof RangeError); }
        }
        results.push((0, eval)('[[1]]')[0][0]);
        results.push(new Function('a', 'return a + 1')(1));
        try { new Function('return ' + '('.repeat(100000) + '1' + ')'.repeat(100000)); }
        catch (e) { results.push(e.name); }
        results.join()
    ";
    assert_eq!(run(script), "true,true,true,1,2,RangeError");
}

#[test]
fn function_constructor_and_modules_reject_deep_nesting() {
    let script = "
        var r = [];
        try { new Function('return ' + '['.repeat(100000)); } catch (e) { r.push(e.name); }
        try { new Function('x'.repeat(5) , '{'.repeat(100000)); } catch (e) { r.push(e.name); }
        try { eval('!'.repeat(100000) + '1'); } catch (e) { r.push(e.name); }
        r.join()
    ";
    assert_eq!(run(script), "RangeError,RangeError,RangeError");
}

#[test]
fn long_recursive_chains_run_and_longer_ones_are_a_range_error() {
    let script = "
        var kinds = {
            'else if': n => 'var n = 0;' + 'if (n === -1) {} else '.repeat(n) + 'n = 7; n',
            'logical or': n => '0' + '||0'.repeat(n - 1) + '||7',
            'conditional': n => 'var n = 0;' + 'n === -1 ? 1 : '.repeat(n) + '7',
            'assignment': n => 'var x, y;' + 'x = '.repeat(n) + '7',
        };
        var r = [];
        for (var name in kinds) {
            var result = (0, eval)(kinds[name](9000));
            r.push(result);
            try { (0, eval)(kinds[name](100000)); r.push('no error'); } catch (e) { r.push(e.name); }
        }
        r.join()
    ";
    assert_eq!(
        run(script),
        "7,RangeError,7,RangeError,7,RangeError,7,RangeError"
    );
}

#[test]
fn many_parts_of_a_flat_expression_run() {
    // Generated code has concatenations and `else if` chains with thousands of parts.
    let script = "
        var parts = 3000;
        var a = (0, eval)('0' + '+1'.repeat(parts));
        var s = (0, eval)('\"\"' + '+\"x\"'.repeat(parts)).length;
        var c = (0, eval)('var n=0;' + 'if(n===-1){}else '.repeat(parts) + 'n=7;n');
        a + ',' + s + ',' + c
    ";
    assert_eq!(run(script), "3000,3000,7");
}

#[test]
fn json_parse_of_deep_text_gives_the_value() {
    let script = "
        function depth(v) { var d = 0; while (v !== null && typeof v === 'object') { v = Array.isArray(v) ? v[0] : v.a; d++; } return d; }
        var r = [];
        for (var n of [200, 3000, 100000]) {
            r.push(depth(JSON.parse('['.repeat(n) + '1' + ']'.repeat(n))));
            r.push(depth(JSON.parse('{\"a\":'.repeat(n) + 'null' + '}'.repeat(n))));
        }
        r.join()
    ";
    assert_eq!(run(script), "200,200,3000,3000,100000,100000");
}

#[test]
fn json_parse_keeps_its_meaning() {
    let script = r#"
        var r = [];
        // Duplicate keys: the last value, at the position of the first.
        var o = JSON.parse('{"a":1,"b":2,"a":3}');
        r.push(Object.keys(o).join('') + o.a);
        // `__proto__` is a normal property.
        var p = JSON.parse('{"__proto__":{"x":1}}');
        r.push(Object.hasOwn(p, '__proto__') + ',' + (p.x === undefined));
        // Lone surrogates.
        r.push(JSON.parse('"\\ud83d"').length + ',' + JSON.parse('"\\ud83d"').charCodeAt(0));
        r.push(JSON.parse('"\\ud83d\\ude00"') === '\u{1F600}');
        // Numbers.
        r.push(Object.is(JSON.parse('-0'), -0));
        r.push(JSON.parse('[1e3,-1.5,12345678901234567890,2147483648,-2147483648]').join(' '));
        // The order of the properties.
        r.push(Object.keys(JSON.parse('{"b":1,"2":2,"a":3,"1":4}')).join(''));
        // Errors.
        for (var bad of ['', '[1,]', '{"a":1,}', '01', '"a', '[', 'nul', '1 2']) {
            try { JSON.parse(bad); r.push('no error'); } catch (e) { r.push(e.name); }
        }
        // A reviver sees the source text, also after deep nesting.
        var sources = [];
        JSON.parse('[' .repeat(500) + '1.0' + ']'.repeat(500), function (k, v, c) { if (typeof v === 'number') sources.push(c.source); return v; });
        r.push(sources.join());
        r.join(';')
    "#;
    assert_eq!(
        run(script),
        "ab3;true,true;1,55357;true;true;1000 -1.5 12345678901234567000 2147483648 -2147483648;12ba;\
         SyntaxError;SyntaxError;SyntaxError;SyntaxError;SyntaxError;SyntaxError;SyntaxError;SyntaxError;1.0"
    );
}

#[test]
fn json_parse_with_a_reviver_walks_deep_values_or_throws_a_range_error() {
    let script = "
        var r = [];
        for (var n of [1000, 9000, 20000]) {
            try { JSON.parse('['.repeat(n) + ']'.repeat(n), function (k, v) { return v; }); r.push('ok'); }
            catch (e) { r.push(e.name); }
        }
        r.join()
    ";
    assert_eq!(run(script), "ok,ok,RangeError");
}

#[test]
fn json_stringify_of_deep_data_gives_the_text_or_a_range_error() {
    let script = "
        var r = [];
        for (var n of [1000, 9000, 20000]) {
            var a = []; for (var i = 0; i < n; i++) a = [a];
            var o = {}; for (var i = 0; i < n; i++) o = {o: o};
            try { r.push(JSON.stringify(a).length + '/' + JSON.stringify(o).length); }
            catch (e) { r.push(e.name); }
        }
        r.join()
    ";
    assert_eq!(run(script), "2002/6002,18002/54002,RangeError");
}

#[test]
fn natives_that_call_each_other_stop_with_a_range_error() {
    let script = "
        var r = [];
        function nest(n) { var a = []; for (var i = 0; i < n; i++) a = [a]; return a; }
        for (var f of [String, a => a.join(), a => a.toLocaleString(), a => a + '', a => Math.max(...a)]) {
            try { f(nest(100)); r.push('ok'); } catch (e) { r.push(e.name); }
            try { f(nest(100000)); r.push('ok'); } catch (e) { r.push(e.name); }
        }
        r.join()
    ";
    assert_eq!(run(script), ["ok,RangeError"; 5].join(","));
}

#[test]
fn flat_of_deep_arrays() {
    let script = "
        var r = [];
        for (var n of [1000, 9000, 20000]) {
            var a = [1]; for (var i = 0; i < n; i++) a = [a];
            try { r.push(a.flat(Infinity).length); } catch (e) { r.push(e.name); }
        }
        r.join()
    ";
    assert_eq!(run(script), "1,1,RangeError");
}

#[test]
fn long_chains_of_prototypes_work() {
    let script = "
        var o = {x: 1}; for (var i = 0; i < 100000; i++) o = Object.create(o);
        var r = [o.x, 'x' in o, 'y' in o];
        o.y = 2;
        r.push(o.y, Object.prototype.hasOwnProperty.call(o, 'y'));
        r.join()
    ";
    assert_eq!(run(script), "1,true,false,2,true");
}

#[test]
fn long_chains_of_proxies_stop_with_a_range_error_or_work() {
    let script = "
        var r = [];
        var p = {x: 1}; for (var i = 0; i < 100; i++) p = new Proxy(p, {});
        r.push(p.x, 'x' in p, Object.keys(p).join());
        var q = {x: 1}; for (var i = 0; i < 100000; i++) q = new Proxy(q, {});
        for (var f of [() => q.x, () => 'x' in q, () => Object.keys(q), () => JSON.stringify(q), () => Object.getPrototypeOf(q)]) {
            try { f(); r.push('ok'); } catch (e) { r.push(e.name); }
        }
        var arrayProxy = []; for (var i = 0; i < 100000; i++) arrayProxy = new Proxy(arrayProxy, {});
        r.push(Array.isArray(arrayProxy));
        r.join()
    ";
    assert_eq!(
        run(script),
        "1,true,x,RangeError,RangeError,RangeError,RangeError,RangeError,true"
    );
}

#[test]
fn bound_functions_in_a_chain_stop_with_a_range_error_or_work() {
    let script = "
        var r = [];
        var f = function () { return 1; };
        for (var i = 0; i < 2000; i++) f = f.bind(null);
        r.push(f());
        try { r.push(({}) instanceof f); } catch (e) { r.push(e.name); }
        r.join()
    ";
    assert_eq!(run(script), "1,RangeError");
}

#[test]
fn regular_expressions_with_deeply_nested_groups_are_a_syntax_error() {
    let script = "
        var r = [];
        for (var n of [10, 100, 400]) {
            try { new RegExp('('.repeat(n) + 'a' + ')'.repeat(n)); r.push('ok'); } catch (e) { r.push(e.name); }
        }
        for (var n of [2000, 100000]) {
            for (var open of ['(', '(?:', '(?=', '(?<!', '(?<a>', '(?:a|']) {
                try { new RegExp(open.repeat(n) + 'a' + ')'.repeat(n)); r.push('ok'); } catch (e) { r.push(e.name); }
            }
            try { new RegExp('[' + '[a'.repeat(n) + ']'.repeat(n) + ']', 'v'); r.push('ok'); } catch (e) { r.push(e.name); }
        }
        // The same in a regular expression literal.
        try { (0, eval)('/' + '('.repeat(100000) + ')'.repeat(100000) + '/'); r.push('ok'); } catch (e) { r.push(e.name); }
        r.join()
    ";
    let result = run(script);
    let parts: Vec<_> = result.split(',').collect();
    assert_eq!(&parts[..3], ["ok", "ok", "ok"], "{result}");
    assert!(
        parts[3..].iter().all(|part| *part == "SyntaxError"),
        "{result}"
    );
}

#[test]
fn deep_data_is_collected_and_dropped() {
    let script = "
        var a = []; for (var i = 0; i < 30000; i++) a = [a];
        var o = {}; for (var i = 0; i < 30000; i++) o = {o: o};
        var c = function () { return 0; }; for (var i = 0; i < 30000; i++) c = (function (g) { return function () { return g; }; })(c);
        'built'
    ";
    for stack in STACKS {
        let result = thread::Builder::new()
            .stack_size(stack)
            .spawn(move || {
                let _guard = ONE_AT_A_TIME
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut context = Context::default();
                let value = context
                    .eval(Source::from_bytes(script))
                    .expect("the script should run");
                // A collection while the values are alive, and one after they are not.
                boa_gc::force_collect();
                context
                    .eval(Source::from_bytes("a = null; o = null; c = null;"))
                    .expect("the script should run");
                boa_gc::force_collect();
                value.display().to_string()
            })
            .expect("the thread should start")
            .join()
            .expect("the thread should not panic");
        assert_eq!(result, "\"built\"");
    }
}
