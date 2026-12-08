use crate::{JsNativeErrorKind, TestAction, error::RuntimeLimitError, run_test_actions};

#[test]
fn weakset_add_and_has() {
    run_test_actions([
        TestAction::run("var ws = new WeakSet(); var obj = {}; ws.add(obj);"),
        TestAction::assert("ws.has(obj)"),
    ]);
}

#[test]
fn constructor_respects_loop_iteration_limit() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(3);
        }),
        TestAction::assert_eq("new WeakSet([{}, {}, {}]) instanceof WeakSet", true),
        TestAction::assert_runtime_limit_error(
            "new WeakSet([{}, {}, {}, {}])",
            RuntimeLimitError::LoopIteration,
        ),
    ]);
}

#[test]
fn weakset_add_chaining() {
    run_test_actions([
        TestAction::run("var ws = new WeakSet(); var obj = {};"),
        TestAction::assert("ws.add(obj) === ws"),
    ]);
}

#[test]
fn weakset_delete_behavior() {
    run_test_actions([
        TestAction::run("var ws = new WeakSet(); var obj = {}; ws.add(obj);"),
        TestAction::assert("ws.delete(obj) === true"),
        TestAction::assert("ws.delete(obj) === false"),
        TestAction::assert("ws.has(obj) === false"),
    ]);
}

#[test]
fn weakset_add_primitive_rejection() {
    run_test_actions([
        TestAction::run("var ws = new WeakSet();"),
        TestAction::assert_native_error(
            "ws.add(1);",
            JsNativeErrorKind::Type,
            "WeakSet.add: expected target argument of type `object`, got target of type `number`",
        ),
        TestAction::assert_native_error(
            "ws.add('x');",
            JsNativeErrorKind::Type,
            "WeakSet.add: expected target argument of type `object`, got target of type `string`",
        ),
        TestAction::assert_native_error(
            "ws.add(true);",
            JsNativeErrorKind::Type,
            "WeakSet.add: expected target argument of type `object`, got target of type `boolean`",
        ),
        TestAction::assert_native_error(
            "ws.add(null);",
            JsNativeErrorKind::Type,
            "WeakSet.add: expected target argument of type `object`, got target of type `object`",
        ),
        TestAction::assert_native_error(
            "ws.add(undefined);",
            JsNativeErrorKind::Type,
            "WeakSet.add: expected target argument of type `object`, got target of type `undefined`",
        ),
        TestAction::assert_native_error(
            "ws.add(Symbol.for('id'));",
            JsNativeErrorKind::Type,
            "WeakSet.add: expected target argument of type `object`, got target of type `symbol`",
        ),
        TestAction::run("var sym = Symbol('id'); ws.add(sym);"),
        TestAction::assert("ws.has(sym) === true"),
        TestAction::assert("ws.delete(sym) === true"),
        TestAction::assert("ws.has(sym) === false"),
    ]);
}

#[test]
fn weakset_has_primitive_returns_false() {
    run_test_actions([
        TestAction::run("var ws = new WeakSet();"),
        TestAction::assert("ws.has(1) === false"),
        TestAction::assert("ws.has('x') === false"),
        TestAction::assert("ws.has(null) === false"),
    ]);
}

#[test]
fn weakset_delete_primitive_returns_false() {
    run_test_actions([
        TestAction::run("var ws = new WeakSet();"),
        TestAction::assert("ws.delete(1) === false"),
        TestAction::assert("ws.delete('x') === false"),
        TestAction::assert("ws.delete(null) === false"),
    ]);
}

#[test]
fn weakset_add_duplicate() {
    run_test_actions([
        TestAction::run("var ws = new WeakSet(); var obj = {}; ws.add(obj);"),
        TestAction::assert("ws.has(obj) === true"),
        TestAction::run("ws.add(obj);"),
        TestAction::assert("ws.has(obj) === true"),
    ]);
}
