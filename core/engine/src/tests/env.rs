use boa_macros::js_str;
use indoc::indoc;

use crate::{JsNativeErrorKind, TestAction, run_test_actions};

#[test]
// https://github.com/boa-dev/boa/issues/2317
fn fun_block_eval_2317() {
    run_test_actions([
        TestAction::assert_eq(
            indoc! {r#"
                (function(y){
                    {
                        eval("var x = 'inner';");
                    }
                    return y + x;
                })("arg");
            "#},
            js_str!("arginner"),
        ),
        TestAction::assert_eq(
            indoc! {r#"
                (function(y = "default"){
                    {
                        eval("var x = 'inner';");
                    }
                    return y + x;
                })();
            "#},
            js_str!("defaultinner"),
        ),
    ]);
}

#[test]
fn global_name_fast_path_preserves_dynamic_resolution() {
    run_test_actions([TestAction::assert(indoc! {r#"
        var value = 1;
        var ok = true;

        function read() {
            return value;
        }

        function write(next) {
            value = next;
            return value;
        }

        if (read() !== 1) {
            ok = false;
        }
        if (write(2) !== 2 || read() !== 2) {
            ok = false;
        }

        if ((function (object) {
            with (object) {
                return value;
            }
        })({ value: 3 }) !== 3) {
            ok = false;
        }

        function evalRead() {
            eval("var value = 4;");
            return value;
        }

        function evalWrite() {
            eval("var value = 5;");
            value = 6;
            return value;
        }

        ok && evalRead() === 4 && evalWrite() === 6 && value === 2;
    "#})]);
}

#[test]
fn with_proxy_environment_rechecks_property_for_get_and_set() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            var withLog = [];
            var withProxy = new Proxy({ value: 1 }, {
                has(target, key) {
                    withLog.push(`has:${String(key)}`);
                    return Reflect.has(target, key);
                },
                get(target, key, receiver) {
                    withLog.push(`get:${String(key)}`);
                    return Reflect.get(target, key, receiver);
                },
                set(target, key, value, receiver) {
                    withLog.push(`set:${String(key)}`);
                    return Reflect.set(target, key, value, receiver);
                },
                getOwnPropertyDescriptor(target, key) {
                    withLog.push(`getOwnPropertyDescriptor:${String(key)}`);
                    return Reflect.getOwnPropertyDescriptor(target, key);
                },
                defineProperty(target, key, descriptor) {
                    withLog.push(`defineProperty:${String(key)}`);
                    return Reflect.defineProperty(target, key, descriptor);
                }
            });
            with (withProxy) { value += 1; }
        "#}),
        TestAction::assert_eq(
            "withLog.join(',')",
            js_str!(
                "has:value,get:Symbol(Symbol.unscopables),has:value,get:value,has:value,\
                 set:value,getOwnPropertyDescriptor:value,defineProperty:value"
            ),
        ),
        TestAction::assert(indoc! {r#"
            (() => {
                var environment = {
                    binding: 1,
                    get [Symbol.unscopables]() {
                        delete this.binding;
                        return null;
                    }
                };
                with (environment) {
                    return (function () {
                        'use strict';
                        try { binding; } catch (error) { return error instanceof ReferenceError; }
                        return false;
                    })();
                }
            })()
        "#}),
        TestAction::assert(indoc! {r#"
            (() => {
                var calls = 0;
                var environment = {
                    binding: 1,
                    get [Symbol.unscopables]() {
                        calls++;
                        delete this.binding;
                        return null;
                    }
                };
                var result = 2;
                with (environment) { result = binding; }
                return calls === 1 && result === undefined;
            })()
        "#}),
    ]);
}

#[test]
// https://github.com/boa-dev/boa/issues/2719
fn with_env_not_panic() {
    run_test_actions([TestAction::assert_native_error(
        indoc! {r#"
            with({ p1:1,  }) {k[oa>>2]=d;}
            {
            let a12345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890 = 1,
                b = "";
            }
        "#},
        JsNativeErrorKind::Reference,
        "k is not defined",
    )]);
}

#[test]
// https://github.com/boa-dev/boa/issues/4350
fn indirect_eval_function_var_binding_4350() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            var t = [];

            var s1 = `
            function core() { t.push(1) }

            core.prototype.a = function () { t.push(2) }
            core.prototype.b = function () { t.push(3) }
            `;
            var s2 = `
            function core() { t.push(1) }

            core.prototype.a = function () { t.push(2) }
            core.prototype.b = function () { t.push(3) }
            var core = new core();
            `;
            var s3 = `
            function core() { t.push(1) }
            var core = new core();
            `;

            function run_ctx(s) {
                (1,eval)(s);
            }

            function test() {
                run_ctx(s1);
                var core1 = new core();

                run_ctx(s2);
                var core2 = core;

                run_ctx(s3);
                var core3 = core;
                return [core1, core2, core3].toString();
            }

            test();
        "#},
        js_str!("[object Object],[object Object],[object Object]"),
    )]);
}

#[test]
// https://github.com/boa-dev/boa/issues/5333
fn eval_created_bindings_can_be_deleted_5333() {
    run_test_actions([
        TestAction::assert_eq(
            indoc! {r#"
                (function() {
                    var initial = null;
                    var deleted = null;
                    var postDeletion;
                    eval('initial = x; deleted = delete x; postDeletion = function() { x; }; var x;');
                    try {
                        postDeletion();
                        return 'no throw';
                    } catch (e) {
                        return String(initial) + ':' + String(deleted) + ':' + e.name;
                    }
                }());
            "#},
            js_str!("undefined:true:ReferenceError"),
        ),
        TestAction::assert_eq(
            indoc! {r#"
                (function() {
                    var initial;
                    var deleted = null;
                    var postDeletion;
                    eval('initial = f; deleted = delete f; postDeletion = function() { f; }; function f() { return 33; }');
                    try {
                        postDeletion();
                        return 'no throw';
                    } catch (e) {
                        return typeof initial + ':' + String(initial()) + ':' + String(deleted) + ':' + e.name;
                    }
                }());
            "#},
            js_str!("function:33:true:ReferenceError"),
        ),
        TestAction::assert_eq(
            indoc! {r#"
                (function() {
                    delete globalThis.x;
                    eval('delete x; var x = 1;');
                    var result = typeof globalThis.x + ':' + String(globalThis.x);
                    delete globalThis.x;
                    return result;
                }());
            "#},
            js_str!("number:1"),
        ),
        TestAction::assert_eq(
            indoc! {r#"
                (function() {
                    delete globalThis.x;
                    var result = eval('var x = delete x; x;');
                    var global = globalThis.x;
                    delete globalThis.x;
                    return String(result) + ':' + String(global);
                }());
            "#},
            js_str!("true:true"),
        ),
        TestAction::assert_eq(
            indoc! {r#"
                (function() {
                    delete globalThis.x;
                    var x = 'outer';
                    var result = (function() {
                        return eval('var x = delete x; x;');
                    }());
                    var global = globalThis.x;
                    delete globalThis.x;
                    return String(result) + ':' + String(x) + ':' + String(global);
                }());
            "#},
            js_str!("true:true:undefined"),
        ),
        TestAction::assert_eq(
            indoc! {r#"
                (function() {
                    delete globalThis.x;
                    eval('var x; delete x;');
                    eval('var x = 2;');
                    var result = String(x) + ':' + String(globalThis.x);
                    delete globalThis.x;
                    return result;
                }());
            "#},
            js_str!("2:undefined"),
        ),
        TestAction::assert_eq(
            indoc! {r#"
                (function() {
                    delete globalThis.f;
                    eval('function f() {}; delete f;');
                    eval('function f() { return 2; }');
                    var result = String(f()) + ':' + String(globalThis.f);
                    delete globalThis.f;
                    return result;
                }());
            "#},
            js_str!("2:undefined"),
        ),
    ]);
}

/// A read or a write of a binding before its declaration throws V8's message, wherever the
/// binding lives: in a register, in an environment, in the script, behind `with`, as a class
/// name or a parameter.
#[test]
fn a_binding_before_its_declaration_throws_cannot_access() {
    let reference = |code: &'static str, message: &'static str| {
        TestAction::assert_native_error(code, JsNativeErrorKind::Reference, message)
    };
    run_test_actions([
        // Reads.
        reference(
            "(function () { x; let x; })()",
            "Cannot access 'x' before initialization",
        ),
        reference(
            "(function () { function g() { return y; } g(); let y; })()",
            "Cannot access 'y' before initialization",
        ),
        reference(
            "(function () { return typeof z; let z; })()",
            "Cannot access 'z' before initialization",
        ),
        reference(
            "(function () { with ({}) { w; } let w; })()",
            "Cannot access 'w' before initialization",
        ),
        reference(
            "(function () { class C extends C {} })()",
            "Cannot access 'C' before initialization",
        ),
        reference(
            "(function (a = b, b) {})()",
            "Cannot access 'b' before initialization",
        ),
        reference(
            "(function (a = () => b, b = a()) {})()",
            "Cannot access 'b' before initialization",
        ),
        reference(
            "(function () { u++; let u = 1; })()",
            "Cannot access 'u' before initialization",
        ),
        reference(
            "script1 + 1; let script1;",
            "Cannot access 'script1' before initialization",
        ),
        // Writes.
        reference(
            "(function () { r = 1; let r; })()",
            "Cannot access 'r' before initialization",
        ),
        reference(
            "(function () { function g() { s = 1; } g(); let s; })()",
            "Cannot access 's' before initialization",
        ),
        reference(
            "(function () { 'use strict'; for (t of [1]) {} let t; })()",
            "Cannot access 't' before initialization",
        ),
        reference(
            "script2 = 1; let script2;",
            "Cannot access 'script2' before initialization",
        ),
        // A name that does not exist is not defined.
        TestAction::assert_native_error(
            "(function () { return missing; })()",
            JsNativeErrorKind::Reference,
            "missing is not defined",
        ),
    ]);
}

/// A declaration initializes a binding in a register; only an assignment before it throws.
#[test]
fn a_declaration_initializes_a_binding_in_a_register() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            (function () {
                class C {}
                let [a] = [1];
                const { b } = { b: 2 };
                for (const c of [3]) { var d = c; }
                for (let e in { k: 1 }) { var f = e; }
                return [typeof C, a, b, d, f].join();
            })()
        "#},
        js_str!("function,1,2,3,k"),
    )]);
}

#[test]
fn eval_nested_function_keeps_register_locals_and_dynamic_scope_semantics() {
    run_test_actions([
        // Outer sloppy indirect eval `var` binding is visible inside nested arrow function.
        TestAction::assert_eq("(0, eval)('var x = 42; (() => x)()')", 42),
        // Outer sloppy direct eval `var` binding is visible inside nested arrow function.
        TestAction::assert_eq(
            indoc! {r#"
                (function outer() {
                    eval("var fromDirectEval = 42;");
                    return (() => {
                        let local = 0;
                        return local + fromDirectEval;
                    })();
                })()
            "#},
            42,
        ),
        // Direct eval inside a nested function inside eval still escapes that nested function's locals.
        TestAction::assert_eq(
            r#"(0, eval)("(() => { let a = 10; return eval('a + 32'); })()")"#,
            42,
        ),
        // Nested `with` inside a function defined in eval still resolves dynamically.
        TestAction::assert_eq(
            r#"(0, eval)("(() => { let a = 1; const o = { y: 41 }; with (o) { return a + y; } })()")"#,
            42,
        ),
        // Function defined inside `with` inside eval still resolves outer `with` bindings dynamically.
        TestAction::assert_eq(
            r#"(0, eval)("const o = { y: 40 }; with (o) { (() => { let a = 2; return a + y; })() }")"#,
            42,
        ),
        // Class field initializers inside eval work both without and with direct eval.
        TestAction::assert_eq(
            r#"(0, eval)("class C { x = (() => { let v = 42; return v; })(); } new C().x")"#,
            42,
        ),
        TestAction::assert_eq(
            r#"(0, eval)("const base = 40; class D { x = eval('base + 2'); } new D().x")"#,
            42,
        ),
    ]);

    // Verify at the JIT/register level that an IIFE defined inside `(0, eval)`
    // keeps its local variables in registers and executes JIT loop kernels cleanly.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    {
        let mut ctx = crate::Context::builder().jit(true).build().unwrap();
        crate::jit::configure_for_tests(&mut ctx, true);
        let value = ctx
            .eval(crate::Source::from_bytes(
                r#"
                (0, eval)(`(() => {
                    function hotSum(n) {
                        let s = 0;
                        for (let i = 0; i < n; i++) s += i;
                        return s;
                    }
                    return hotSum(100) + hotSum(100);
                })()`)
                "#,
            ))
            .expect("eval-defined IIFE with hot loop must succeed");
        assert_eq!(value, crate::JsValue::new(9900));
        let stats = ctx.jit_stats().expect("JIT stats");
        assert!(
            stats.native_entries > 0,
            "hot loop inside eval-defined IIFE must compile and enter JIT: {stats:?}"
        );
    }
}
