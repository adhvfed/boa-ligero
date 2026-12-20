//! A script from `Script::parse_shareable` runs in several realms. These
//! tests check that each realm gets its own objects from it.

use crate::{CompiledScript, Context, JsValue, Script, Source, js_string};

#[test]
fn each_realm_gets_its_own_functions_and_objects() {
    let context = &mut Context::default();
    let source = "(() => {
        globalThis.make = function make(a, b) { return [a, b]; };
        globalThis.proto = Object.getPrototypeOf(make);
    })()";
    let first_realm = context.realm().clone();
    let script = Script::parse_shareable(Source::from_bytes(source), context)
        .expect("an expression statement is shareable");
    let second_realm = context.create_realm().expect("create a second realm");

    script.evaluate(context).expect("run in the first realm");
    let first_make = context
        .global_object()
        .get(js_string!("make"), context)
        .expect("read make");
    // The first call compiles `make`, so the second realm runs compiled code.
    let first_array = first_make
        .as_callable()
        .expect("make is callable")
        .call(&JsValue::undefined(), &[], context)
        .expect("call make");

    context.enter_realm(second_realm.clone());
    script
        .with_realm(second_realm)
        .expect("a shareable script runs in another realm")
        .evaluate(context)
        .expect("run in the second realm");
    let global = context.global_object();
    global
        .set(js_string!("firstMake"), first_make, false, context)
        .expect("expose the first make");
    global
        .set(js_string!("firstArray"), first_array, false, context)
        .expect("expose the first array");
    let checks = context
        .eval(Source::from_bytes(
            "[make !== firstMake,
              proto === Function.prototype,
              Object.getPrototypeOf(firstMake) !== Function.prototype,
              Object.getPrototypeOf(make()) === Array.prototype,
              Object.getPrototypeOf(firstArray) !== Array.prototype,
              make.name, make.length, make.toString() === firstMake.toString()].join()",
        ))
        .expect("run the checks");
    context.enter_realm(first_realm);
    assert_eq!(
        checks.display().to_string(),
        "\"true,true,true,true,true,make,2,true\""
    );
}

#[test]
fn a_script_with_a_global_declaration_is_not_shareable() {
    let context = &mut Context::default();
    for source in [
        "let a = 1;",
        "const b = 1;",
        "class C {}",
        "var d = 1;",
        "function e() {}",
        "{ function f() {} }",
    ] {
        assert!(
            Script::parse_shareable(Source::from_bytes(source), context).is_err(),
            "{source}"
        );
    }
}

#[test]
fn only_a_shareable_script_runs_in_another_realm() {
    let context = &mut Context::default();
    let script = Script::parse(Source::from_bytes("1"), None, context).expect("parse");
    let realm = context.create_realm().expect("create a realm");
    assert!(script.with_realm(realm).is_err());
}

#[test]
fn compiled_script_runs_across_threads_and_contexts() {
    let source = r#"
        (function () {
            class Counter {
                #step;
                constructor(step) {
                    this.#step = step;
                }
                add(base) {
                    const big = 100000000000000000000n;
                    let total = base;
                    for (let i = 0; i < 40; i++) {
                        total += this.#step;
                    }
                    return String(total) + ':' + String(big + 1n) + ':café🚀';
                }
            }
            function makeAdder(x) {
                return function inner(y) { return x + y; };
            }
            const c = new Counter(3);
            const adder = makeAdder(10);
            let caught = '';
            try {
                throw new Error('boom');
            } catch (e) {
                caught = e.message;
            }
            globalThis.__result = {
                out: c.add(2),
                sum: adder(32),
                caught,
                fnSrc: makeAdder.toString(),
            };
            return globalThis.__result.out + '|' + globalThis.__result.sum + '|' + caught;
        })();
    "#;

    // Compile standalone without any Context.
    let compiled = CompiledScript::parse(Source::from_bytes(source)).expect("compile standalone");

    // Also compile via Context with full AST optimizer passes.
    let mut ctx0 = Context::default();
    let compiled_opt =
        CompiledScript::compile(Source::from_bytes(source), &mut ctx0).expect("compile with ctx");
    drop(ctx0);

    // Send both across OS threads and execute in independent Contexts & Realms.
    let handles: Vec<_> = (0..3)
        .map(|idx| {
            let cs = if idx == 0 {
                compiled.clone()
            } else {
                compiled_opt.clone()
            };
            std::thread::spawn(move || {
                let mut context = Context::default();
                let res = cs.evaluate(&mut context).expect("eval on worker thread");
                assert_eq!(
                    res.to_string(&mut context).unwrap().to_std_string_escaped(),
                    "122:100000000000000000001:café🚀|42|boom"
                );
                let fn_src = context
                    .eval(Source::from_bytes("globalThis.__result.fnSrc"))
                    .unwrap()
                    .to_string(&mut context)
                    .unwrap()
                    .to_std_string_escaped();
                assert!(
                    fn_src.contains("function makeAdder(x)"),
                    "Function.prototype.toString should preserve source text: {fn_src}"
                );

                // Also verify with_realm works on an instantiated Script.
                let realm2 = context.create_realm().unwrap();
                let script = cs.instantiate(&context);
                let prev = context.enter_realm(realm2.clone());
                let res2 = script
                    .with_realm(realm2)
                    .expect("instantiated script is shareable")
                    .evaluate(&mut context)
                    .expect("eval in second realm");
                assert_eq!(
                    res2.to_string(&mut context)
                        .unwrap()
                        .to_std_string_escaped(),
                    "122:100000000000000000001:café🚀|42|boom"
                );
                context.enter_realm(prev);
            })
        })
        .collect();

    for handle in handles {
        handle.join().expect("worker thread panicked");
    }
}

#[test]
fn compiled_script_rejects_global_declarations_and_preserves_strict_mode() {
    for source in [
        "let a = 1;",
        "const b = 1;",
        "class C {}",
        "var d = 1;",
        "function e() {}",
        "{ function f() {} }",
    ] {
        assert!(
            CompiledScript::parse(Source::from_bytes(source)).is_err(),
            "{source}"
        );
    }

    let strict = CompiledScript::parse_strict(Source::from_bytes(
        "(function () { return this === undefined; })()",
    ))
    .expect("strict compiled script");
    let mut ctx = Context::default();
    assert_eq!(strict.evaluate(&mut ctx).unwrap(), JsValue::new(true));
}
