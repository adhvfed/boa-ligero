//! A script from `Script::parse_shareable` runs in several realms. These
//! tests check that each realm gets its own objects from it.

use crate::{Context, JsValue, Script, Source, js_string};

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
