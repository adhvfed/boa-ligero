//! Functions nested in a script compile on their first call or construct.
//! These tests check that this is unobservable from JavaScript, and that the
//! compile happens once and only when a function is called.

use boa_gc::Gc;

use crate::{
    Context, JsObject, JsValue, Source, builtins::function::OrdinaryFunction, js_string,
    vm::CodeBlock,
};

/// Evaluates `source` in a new context, then runs the job queue, and returns
/// the value of `result` or of the script when `result` is not set.
fn evaluate(source: &str, lazy_functions: bool) -> String {
    let context = &mut Context::default();
    context.set_lazy_functions(lazy_functions);
    let value = match context.eval(Source::from_bytes(source)) {
        Ok(value) => value,
        Err(error) => return format!("uncaught {error}"),
    };
    context.run_jobs().expect("jobs must run");
    let global = context.global_object();
    let result = global
        .get(js_string!("result"), context)
        .expect("reading `result` must not throw");
    let value = if result.is_undefined() { value } else { result };
    value.display().to_string()
}

/// Asserts that `source` gives `expected` with lazy compiling on and off.
fn assert_same(source: &str, expected: &str) {
    assert_eq!(evaluate(source, false), expected, "eager: {source}");
    assert_eq!(evaluate(source, true), expected, "lazy: {source}");
}

fn ordinary_code(object: &JsObject) -> Gc<CodeBlock> {
    object
        .downcast_ref::<OrdinaryFunction>()
        .expect("must be an ordinary function")
        .code
        .clone()
}

fn global_function(name: &str, context: &mut Context) -> JsObject {
    context
        .global_object()
        .get(js_string!(name), context)
        .expect("global must be readable")
        .as_object()
        .expect("global must be a function")
        .clone()
}

#[test]
fn call_and_construct() {
    assert_same(
        "(function () {
            var Point = function (x, y) { this.x = x; this.y = y; };
            Point.prototype.sum = function () { return this.x + this.y; };
            var p = new Point(3, 4);
            var add = function (a, b) { return a + b; };
            return [p.sum(), add(1, 2), p instanceof Point, p.constructor === Point].join();
        })()",
        "\"7,3,true,true\"",
    );
}

#[test]
fn recursion_and_named_function_expressions() {
    assert_same(
        "(function () {
            function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
            var fact = function f(n) { return n <= 1 ? 1 : n * f(n - 1); };
            return [fib(15), fact(6)].join();
        })()",
        "\"610,720\"",
    );
}

#[test]
fn called_before_the_enclosing_code_finishes() {
    assert_same(
        "(function () {
            var early = hoisted();
            function hoisted() { return 'hoisted'; }
            var outer = function (depth) {
                var inner = function () { return depth === 0 ? 'done' : outer(depth - 1); };
                return inner();
            };
            return [early, outer(3)].join();
        })()",
        "\"hoisted,done\"",
    );
}

#[test]
fn generators_and_async_functions() {
    assert_same(
        "(function () {
            function* numbers() { yield 1; yield 2; return 3; }
            var log = [...numbers()];
            var asyncAdd = async function (a, b) { await null; return a + b; };
            var asyncGen = async function* () { yield 'a'; yield 'b'; };
            asyncAdd(1, 2).then(async function (sum) {
                var parts = [];
                for await (var part of asyncGen()) parts.push(part);
                globalThis.result = [log.join('-'), sum, parts.join('')].join();
            });
        })()",
        "\"1-2,3,ab\"",
    );
}

#[test]
fn to_string_before_and_after_the_first_call() {
    assert_same(
        "(function () {
            var f = function  foo ( a , b ) { return a ; } ;
            var arrow = ( x ) => x * 2;
            var object = { method ( ) { return 1; }, get value ( ) { return 2; } };
            var getter = Object.getOwnPropertyDescriptor(object, 'value').get;
            var before = [f, arrow, object.method, getter].map(String);
            f(1); arrow(1); object.method(); object.value;
            var after = [f, arrow, object.method, getter].map(String);
            return JSON.stringify(before) === JSON.stringify(after) && before.join('|');
        })()",
        "\"function  foo ( a , b ) { return a ; }|( x ) => x * 2|method ( ) { return 1; }|get value ( ) { return 2; }\"",
    );
}

#[test]
fn length_and_name_before_the_first_call() {
    assert_same(
        "(function () {
            var anonymous = function (a, b = 1, c) {};
            var rest = (a, ...b) => {};
            var pattern = function ({ a }, [b]) {};
            var named = function inner() {};
            var object = { method(a) {}, get value() { return 0; }, async am(a, b) {}, *gen(a) {} };
            var getter = Object.getOwnPropertyDescriptor(object, 'value').get;
            return [anonymous, rest, pattern, named, object.method, getter, object.am, object.gen]
                .map(function (f) { return f.name + '/' + f.length; })
                .join();
        })()",
        "\"anonymous/1,rest/1,pattern/2,inner/0,method/1,get value/0,am/2,gen/1\"",
    );
}

#[test]
fn kinds_of_function_before_the_first_call() {
    assert_same(
        "(function () {
            var plain = function () {};
            var arrow = () => {};
            var method = { m() {} }.m;
            var asyncFunction = async function () {};
            var generator = function* () {};
            var asyncGenerator = async function* () {};
            var all = [plain, arrow, method, asyncFunction, generator, asyncGenerator];
            var constructs = all.map(function (f) {
                try { Reflect.construct(String, [], f); return 'c'; } catch (e) { return 'n'; }
            });
            var prototypes = all.map(function (f) { return f.hasOwnProperty('prototype') ? 'p' : '-'; });
            var classes = all.map(function (f) {
                return Object.getPrototypeOf(f).constructor.name;
            });
            return [constructs.join(''), prototypes.join(''), classes.join(' ')].join();
        })()",
        "\"cnnnnn,p---pp,Function Function Function AsyncFunction GeneratorFunction AsyncGeneratorFunction\"",
    );
}

#[test]
fn this_mode_and_strictness() {
    assert_same(
        "(function () {
            var sloppy = function () { return this === globalThis; };
            var strict = function () { 'use strict'; return this; };
            var self = { name: 'self', arrow() { return (() => this.name)(); } };
            return [sloppy(), strict(), self.arrow()].join();
        })()",
        "\"true,,self\"",
    );
}

#[test]
fn classes_super_and_direct_eval() {
    assert_same(
        "(function () {
            class A { m() { return 1; } static s() { return 2; } get g() { return 3; } }
            class B extends A {
                field = (() => this.m())();
                m() { return super.m() + 10; }
            }
            var b = new B();
            var viaEval = function (x) { return eval('x + 1'); };
            var args = function (a) { arguments[0] = 5; return a; };
            return [b.m(), A.s(), b.g, b.field, viaEval(1), args(1)].join();
        })()",
        "\"11,2,3,11,2,5\"",
    );
}

#[test]
fn calling_a_class_constructor_without_new_throws() {
    assert_same(
        "(function () {
            class A {}
            try { A(); return 'no error'; } catch (e) { return e.constructor.name; }
        })()",
        "\"TypeError\"",
    );
}

#[test]
fn a_function_that_is_never_called_is_never_compiled() {
    let context = &mut Context::default();
    context
        .eval(Source::from_bytes(
            "var created = (function () { return function never() { return 1; }; })();",
        ))
        .expect("script must run");

    let created = global_function("created", context);
    let code = ordinary_code(&created);
    assert!(code.is_lazy());
    assert!(code.lazy_compiled.get().is_none());
    assert!(code.lazy_function.borrow().is_some());
}

#[test]
fn a_closure_created_many_times_compiles_once() {
    let context = &mut Context::default();
    context
        .eval(Source::from_bytes(
            "var closures = [];
            (function () {
                for (var i = 0; i < 10; i++) closures.push(function () { return i; });
            })();",
        ))
        .expect("script must run");

    let closures = context
        .global_object()
        .get(js_string!("closures"), context)
        .expect("closures must be readable");
    let closures = closures.as_object().expect("closures must be an array");
    let closures = (0..10)
        .map(|index| {
            closures
                .get(index, context)
                .expect("closure must be readable")
                .as_object()
                .expect("closure must be a function")
                .clone()
        })
        .collect::<Vec<_>>();

    let stub = ordinary_code(&closures[0]);
    assert!(stub.is_lazy());
    assert!(
        closures
            .iter()
            .all(|closure| Gc::ptr_eq(&ordinary_code(closure), &stub)),
        "every closure starts with the same lazy code block"
    );

    for closure in &closures {
        closure
            .call(&JsValue::undefined(), &[], context)
            .expect("closure must be callable");
    }

    let compiled = stub
        .lazy_compiled
        .get()
        .expect("the first call compiles the function")
        .clone();
    assert!(!compiled.is_lazy());
    assert!(
        closures
            .iter()
            .all(|closure| Gc::ptr_eq(&ordinary_code(closure), &compiled)),
        "every closure keeps the code compiled by the first call"
    );
}

#[test]
fn creating_a_function_object_does_not_compile() {
    let context = &mut Context::default();
    context
        .eval(Source::from_bytes(
            "var f = (function () { return function () { return 1; }; })();
            var name = f.name, length = f.length, text = String(f);",
        ))
        .expect("script must run");
    let f = global_function("f", context);
    assert!(ordinary_code(&f).lazy_compiled.get().is_none());

    f.call(&JsValue::undefined(), &[], context)
        .expect("f must be callable");
    let code = ordinary_code(&f);
    assert!(
        !code.is_lazy(),
        "the function object keeps the compiled code"
    );
}

#[test]
fn a_function_first_called_from_another_context_reads_its_own_names() {
    let owner = &mut Context::default();
    let function = owner
        .eval(Source::from_bytes(
            "var ownerOnly = 'owner';
            (function () { return function () { return ownerOnly + typeof otherOnly; }; })()",
        ))
        .expect("script must run");
    let function = function.as_object().expect("must be a function").clone();
    assert!(ordinary_code(&function).lazy_compiled.get().is_none());

    let other = &mut Context::default();
    other
        .eval(Source::from_bytes("var otherOnly = 1;"))
        .expect("script must run");
    let result = function
        .call(&JsValue::undefined(), &[], other)
        .expect("function must be callable from another context");
    assert_eq!(result.display().to_string(), "\"ownerundefined\"");
}

#[test]
fn eager_compiling_creates_no_lazy_code_blocks() {
    let context = &mut Context::default();
    context.set_lazy_functions(false);
    context
        .eval(Source::from_bytes(
            "var f = (function () { return function () { return 1; }; })();",
        ))
        .expect("script must run");
    let f = global_function("f", context);
    assert!(!ordinary_code(&f).is_lazy());
}
