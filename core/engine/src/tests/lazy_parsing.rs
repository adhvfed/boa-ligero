//! The parser skips the bodies of nested functions and parses each one on the
//! function's first call. These tests check that this is unobservable from
//! JavaScript: errors in skipped bodies still fail the parse, and a function
//! parsed late behaves, prints and reports positions as if parsed with the
//! script.

use crate::{
    Context, JsNativeErrorKind, JsValue, Source, builtins::function::OrdinaryFunction, js_string,
    module::Module, script::Script,
};

/// Puts `source` in a block, after its `'use strict'` directive if it has
/// one. The functions a script declares in its own statement list are parsed
/// with the script, and the ones declared in a block are skipped.
fn in_block(source: &str) -> String {
    let (directive, rest) = source
        .strip_prefix("'use strict';")
        .map_or(("", source), |rest| ("'use strict';", rest));
    format!("{directive}{{\n{rest}\n}}")
}

/// Evaluates `source` in a block in a new context, runs the job queue, and
/// returns the value of `result`, or of the script when `result` is not set.
fn evaluate(source: &str, lazy: bool) -> String {
    let context = &mut Context::default();
    context.set_lazy_functions(lazy);
    let value = match context.eval(Source::from_bytes(&in_block(source))) {
        Ok(value) => value,
        Err(error) => return format!("uncaught {error}"),
    };
    context.run_jobs().expect("jobs must run");
    let result = context
        .global_object()
        .get(js_string!("result"), context)
        .expect("reading `result` must not throw");
    let value = if result.is_undefined() { value } else { result };
    value.display().to_string()
}

/// Asserts that `source` gives `expected` with lazy parsing on and off.
#[track_caller]
fn assert_same(source: &str, expected: &str) {
    assert_eq!(evaluate(source, false), expected, "eager: {source}");
    assert_eq!(evaluate(source, true), expected, "lazy: {source}");
}

/// Asserts that `source` gives the same value with lazy parsing on and off.
#[track_caller]
fn assert_same_as_eager(source: &str) -> String {
    let eager = evaluate(source, false);
    assert_eq!(evaluate(source, true), eager, "{source}");
    eager
}

#[track_caller]
fn assert_parse_error(source: &str) {
    for (lazy, source) in [
        (false, source.to_owned()),
        (true, source.to_owned()),
        (true, in_block(source)),
    ] {
        let context = &mut Context::default();
        context.set_lazy_functions(lazy);
        let error = Script::parse(Source::from_bytes(&source), None, context)
            .err()
            .unwrap_or_else(|| panic!("lazy: {lazy}: the parse accepts {source:?}"));
        let error = error
            .try_native(context)
            .expect("a parse error is a native error");
        assert!(
            matches!(error.kind(), JsNativeErrorKind::Syntax),
            "lazy: {lazy}: {source:?} gives {error}"
        );
    }
}

#[test]
fn errors_in_skipped_bodies_fail_the_parse() {
    assert_parse_error("function f() { a b }");
    assert_parse_error("function f() { { let a; let a; } }");
    assert_parse_error("function f(a) { let a; }");
    assert_parse_error("function f() { return /(/; }");
    assert_parse_error("function f() { 'use strict'; with (a) {} }");
    assert_parse_error("function f() { 'use strict'; var eval; }");
    assert_parse_error("var o = { m() { super(); } };");
    assert_parse_error("function f() { super.x; }");
    assert_parse_error("class A { m() { this.#x; } }");
    assert_parse_error("var g = () => { new.target; };");
    assert_parse_error("function f() { function g() { break; } }");

    let context = &mut Context::default();
    assert!(
        Module::parse(
            Source::from_bytes("export function f() { await: 1; }"),
            None,
            context
        )
        .is_err()
    );
}

#[test]
fn a_runtime_error_reports_the_position_in_the_source() {
    let stack = assert_same_as_eager(
        "
var result;
function thrower() {
    var a = 1;
    null.x;
}
function caller() {
        return thrower();
}
try { caller(); } catch (e) { result = e.stack; }",
    );
    // The test source starts with the `{` of `in_block` on its own line.
    assert!(stack.contains("at thrower (unknown at :6:10)"), "{stack}");
    assert!(stack.contains("at caller (unknown at :9:23)"), "{stack}");
}

#[test]
fn to_string_of_functions_parsed_late() {
    assert_same(
        "function outer(a, b) { /* outer */ return function inner(c) { return c; }; }
         var inner = outer();
         [outer.toString(), inner.toString(), inner(5)].join('|')",
        "\"function outer(a, b) { /* outer */ return function inner(c) { return c; }; }|function inner(c) { return c; }|5\"",
    );
}

#[test]
fn closures_over_outer_bindings() {
    assert_same(
        "let x = 1;
         const k = 10;
         function make(a) {
             let b = 2;
             const c = 3;
             return function () { return a + b + c + x + k; };
         }
         var f = make(100);
         x = 5;
         f()",
        "120",
    );
    assert_same(
        "function counter() {
             let n = 0;
             return { inc() { n += 1; return n; }, get value() { return n; } };
         }
         var c = counter();
         c.inc(); c.inc();
         c.value",
        "2",
    );
}

#[test]
fn arguments_objects() {
    assert_same(
        "function f(a) { arguments[0] = 9; return [a, arguments.length].join(); } f(1, 2, 3)",
        "\"9,3\"",
    );
    assert_same(
        "function f() { var g = () => { return arguments[1]; }; return g(); } f(1, 2)",
        "2",
    );
    assert_same(
        "function f(a) { function g() { return arguments.length; } return g(a, a); } f(1)",
        "2",
    );
}

#[test]
fn this_in_arrows_and_methods() {
    assert_same(
        "var o = { v: 4, m() { var g = () => { return () => { return this.v; }; }; return g()(); } };
         o.m()",
        "4",
    );
    assert_same(
        "'use strict'; function f() { return this; } String(f())",
        "\"undefined\"",
    );
}

#[test]
fn direct_eval_inside_and_outside() {
    assert_same("function f() { var x = 1; return eval('x + 1'); } f()", "2");
    assert_same("var y = 3; function h() { return eval('y'); } h()", "3");
    assert_same(
        "function k() { let z = 5; return function () { return eval('z'); }; } k()()",
        "5",
    );
    assert_same(
        "var x = 10; function g() { return x; } eval('x = 20'); g()",
        "20",
    );
    assert_same(
        "function f() { eval('var w = 7'); return function () { return w; }; } f()()",
        "7",
    );
}

#[test]
fn super_in_methods() {
    assert_same(
        "class A { m() { return 1; } static s() { return 'a'; } }
         class B extends A { m() { return super.m() + 1; } static s() { return super.s() + 'b'; } }
         [new B().m(), B.s()].join()",
        "\"2,ab\"",
    );
    assert_same(
        "var o = { __proto__: { x: 1 }, m() { var g = () => { return super.x; }; return g(); } };
         o.m()",
        "1",
    );
}

#[test]
fn generators_and_async_functions() {
    assert_same(
        "function* g(n) { for (let i = 0; i < n; i++) { yield i; } } [...g(3)].join()",
        "\"0,1,2\"",
    );
    assert_same(
        "var result;
         async function a(v) { return await v; }
         async function b() { return (await a(2)) + (await a(3)); }
         b().then(v => { result = v; });",
        "5",
    );
    assert_same(
        "var result;
         async function* ag() { yield 1; yield await Promise.resolve(2); }
         (async () => { var out = []; for await (const v of ag()) { out.push(v); } result = out.join(); })();",
        "\"1,2\"",
    );
}

#[test]
fn nested_functions_are_parsed_on_their_own_first_call() {
    assert_same(
        "function outer() {
             function inner() { return 42; }
             var never = function () { return syntaxIsFine; };
             return inner();
         }
         outer()",
        "42",
    );
}

#[test]
fn new_target_annex_b_and_with() {
    assert_same(
        "var r; function F() { r = new.target === F; } new F(); r",
        "true",
    );
    // Without the `annex-b` feature, `g` is not visible outside the block.
    assert_same_as_eager("function f() { { function g() { return 1; } } return g(); } f()");
    assert_same(
        "var o = { x: 1 }; var f; with (o) { f = function () { return x; }; } o.x = 2; f()",
        "2",
    );
}

#[test]
fn tagged_templates_keep_their_identity() {
    assert_same(
        "function tag(s) { return s; }
         function f() { return tag`a`; }
         function g() { return tag`a`; }
         [f() === f(), f() === g()].join()",
        "\"true,false\"",
    );
}

#[test]
fn a_function_parsed_in_one_context_runs_in_another() {
    let parsing = &mut Context::default();
    parsing
        .eval(Source::from_bytes(
            "var greet = function (name) { var greeting = 'hello ' + name; return greeting + '!'; };",
        ))
        .expect("the script runs");
    let greet = parsing
        .global_object()
        .get(js_string!("greet"), parsing)
        .expect("greet is defined");
    let greet = greet.as_callable().expect("greet is a function").clone();

    let calling = &mut Context::default();
    let value = greet
        .call(
            &JsValue::undefined(),
            &[js_string!("world").into()],
            calling,
        )
        .expect("the call succeeds");
    assert_eq!(value.display().to_string(), "\"hello world!\"");
}

#[test]
fn a_skipped_function_compiles_once_on_its_first_call() {
    let context = &mut Context::default();
    context
        .eval(Source::from_bytes(
            "var f = function (a) { return a * 2; };",
        ))
        .expect("the script runs");
    let f = context
        .global_object()
        .get(js_string!("f"), context)
        .expect("f is defined");
    let f = f.as_object().expect("f is a function").clone();
    let code = f
        .downcast_ref::<OrdinaryFunction>()
        .expect("f is an ordinary function")
        .code
        .clone();
    assert!(code.is_lazy());
    assert!(code.lazy_compiled.get().is_none());

    let value = f
        .call(&JsValue::undefined(), &[21.into()], context)
        .expect("the call succeeds");
    assert_eq!(value.display().to_string(), "42");
    assert!(code.lazy_compiled.get().is_some());
}

#[test]
fn direct_eval_in_parameters() {
    assert_same(
        "var x = 'outside';
         var probe1, probe2;
         function f(
             _ = probe1 = function () { return x; },
             __ = (eval('var x = \\'inside\\';'), probe2 = function () { return x; })
         ) {}
         f();
         [probe1(), probe2()].join()",
        "\"inside,inside\"",
    );
}

#[test]
fn functions_in_a_switch_head_declare_nothing_in_the_switch() {
    assert_same(
        "let x = 'outside';
         var probe;
         switch ((function () { let x = 'function'; return 0; })(), probe = function () { return x; }, 0) {
             case 0: x;
         }
         probe()",
        "\"outside\"",
    );
}

#[test]
fn functions_in_a_case_declare_nothing_in_the_switch() {
    assert_same(
        "var probe;
         function f() {
             switch (0) {
                 case (probe = function () { var leaked = 1; return typeof leaked; }, 0):
             }
             return typeof leaked + ',' + probe();
         }
         f()",
        "\"undefined,number\"",
    );
}
