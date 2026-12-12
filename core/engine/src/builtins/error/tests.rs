use crate::{TestAction, run_test_actions};
use boa_macros::js_str;
use indoc::indoc;

#[test]
fn error_to_string() {
    run_test_actions([
        TestAction::assert_eq("(new Error('1')).toString()", js_str!("Error: 1")),
        TestAction::assert_eq("(new RangeError('2')).toString()", js_str!("RangeError: 2")),
        TestAction::assert_eq(
            "(new ReferenceError('3')).toString()",
            js_str!("ReferenceError: 3"),
        ),
        TestAction::assert_eq(
            "(new SyntaxError('4')).toString()",
            js_str!("SyntaxError: 4"),
        ),
        TestAction::assert_eq("(new TypeError('5')).toString()", js_str!("TypeError: 5")),
        TestAction::assert_eq("(new EvalError('6')).toString()", js_str!("EvalError: 6")),
        TestAction::assert_eq("(new URIError('7')).toString()", js_str!("URIError: 7")),
        // no message
        TestAction::assert_eq("(new Error()).toString()", js_str!("Error")),
        TestAction::assert_eq("(new RangeError()).toString()", js_str!("RangeError")),
        TestAction::assert_eq(
            "(new ReferenceError()).toString()",
            js_str!("ReferenceError"),
        ),
        TestAction::assert_eq("(new SyntaxError()).toString()", js_str!("SyntaxError")),
        TestAction::assert_eq("(new TypeError()).toString()", js_str!("TypeError")),
        TestAction::assert_eq("(new EvalError()).toString()", js_str!("EvalError")),
        TestAction::assert_eq("(new URIError()).toString()", js_str!("URIError")),
        // no name
        TestAction::assert_eq(
            indoc! {r#"
                let message = new Error('message');
                message.name = '';
                message.toString()
            "#},
            js_str!("message"),
        ),
    ]);
}

#[test]
fn error_names() {
    run_test_actions([
        TestAction::assert_eq("Error.name", js_str!("Error")),
        TestAction::assert_eq("EvalError.name", js_str!("EvalError")),
        TestAction::assert_eq("RangeError.name", js_str!("RangeError")),
        TestAction::assert_eq("ReferenceError.name", js_str!("ReferenceError")),
        TestAction::assert_eq("SyntaxError.name", js_str!("SyntaxError")),
        TestAction::assert_eq("URIError.name", js_str!("URIError")),
        TestAction::assert_eq("TypeError.name", js_str!("TypeError")),
        TestAction::assert_eq("AggregateError.name", js_str!("AggregateError")),
        TestAction::assert_eq("SuppressedError.name", js_str!("SuppressedError")),
    ]);
}

#[test]
fn error_lengths() {
    run_test_actions([
        TestAction::assert_eq("Error.length", 1),
        TestAction::assert_eq("EvalError.length", 1),
        TestAction::assert_eq("RangeError.length", 1),
        TestAction::assert_eq("ReferenceError.length", 1),
        TestAction::assert_eq("SyntaxError.length", 1),
        TestAction::assert_eq("URIError.length", 1),
        TestAction::assert_eq("TypeError.length", 1),
        TestAction::assert_eq("AggregateError.length", 2),
        TestAction::assert_eq("SuppressedError.length", 3),
    ]);
}

#[test]
fn suppressed_error_properties() {
    run_test_actions([
        TestAction::assert("SuppressedError() instanceof SuppressedError"),
        TestAction::assert("SuppressedError.prototype instanceof Error"),
        TestAction::assert_eq(
            "new SuppressedError(1, 2, 3).toString()",
            js_str!("SuppressedError: 3"),
        ),
        TestAction::assert_eq(
            "Reflect.ownKeys(new SuppressedError(1, 2, 3)).join(',')",
            js_str!("message,error,suppressed"),
        ),
        TestAction::assert_eq("new SuppressedError(1, 2, 3).error", 1),
        TestAction::assert_eq("new SuppressedError(1, 2, 3).suppressed", 2),
    ]);
}

#[test]
fn stack_accessor_validates_before_traps_and_preserves_existing_descriptors() {
    run_test_actions([
        TestAction::run(
            r#"
            const {get, set} = Object.getOwnPropertyDescriptor(Error.prototype, "stack");
            const error = new Error();
            Object.defineProperty(error, "stack", { value: "initial", writable: true });
            const traps = [];
            const receiver = new Proxy(error, {
                getOwnPropertyDescriptor(target, key) {
                    traps.push("getOwn");
                    return Reflect.getOwnPropertyDescriptor(target, key);
                },
                set(target, key, value) {
                    traps.push("set");
                    return Reflect.set(target, key, value);
                }
            });
            function throwsTypeError(f) {
                try { f(); } catch (e) { return e instanceof TypeError; }
                return false;
            }
        "#,
        ),
        TestAction::assert("set.length === 1 && get.length === 0"),
        TestAction::assert("throwsTypeError(() => get.call(0))"),
        TestAction::assert("throwsTypeError(() => set.call(Error.prototype, 'bad'))"),
        TestAction::assert("throwsTypeError(() => set.call(receiver, new String('bad')))"),
        TestAction::assert("traps.length === 0"),
        TestAction::assert("set.call(receiver, 'ok') === undefined"),
        TestAction::assert("traps.join() === 'getOwn,set' && error.stack === 'ok'"),
        TestAction::assert("!Object.getOwnPropertyDescriptor(error, 'stack').enumerable"),
    ]);
}
