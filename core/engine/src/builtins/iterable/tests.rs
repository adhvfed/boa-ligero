//! Tests for the Iterator Helpers proposal implementation (#4444).

use crate::{JsNativeErrorKind, JsValue, TestAction, run_test_actions};
use boa_macros::js_str;
use indoc::indoc;

#[test]
fn iteration_reads_live_result_values_and_preserves_get_order() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const log = [];
            const result = ['initial'].values().next();
            result.value = 'updated';
            result.done = 0;

            const accessor = ['initial'].values().next();
            Object.defineProperty(accessor, 'done', {
                get() {
                    log.push('done getter');
                    Object.defineProperty(accessor, 'value', {
                        get() { log.push('value getter'); return 'changed'; },
                    });
                    return false;
                },
            });

            const proxy = new Proxy(['initial'].values().next(), {
                get(target, key) {
                    log.push('proxy ' + key);
                    return key === 'value' ? 'trapped' : Reflect.get(target, key);
                },
            });
            const done = {
                done: {},
                get value() { throw new Error('value read after done'); },
            };

            const results = [result, accessor, proxy, { done: null, value: 'plain' }, done];
            let index = 0;
            const iterable = {
                [Symbol.iterator]() { return { next() { return results[index++]; } }; },
            };
            return [...iterable].join(',') === 'updated,changed,trapped,plain' &&
                log.join(',') === 'done getter,value getter,proxy done,proxy value';
        })()
    "})]);
}

#[test]
fn reverse_order_iterator_result_observes_overwrites_and_accessors() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const result = { done: false, value: 'first' };
            let steps = 0;
            let getters = 0;
            const iterator = {
                [Symbol.iterator]() { return this; },
                next() {
                    switch (steps++) {
                        case 0:
                            return result;
                        case 1:
                            result.done = 0;
                            result.value = 'overwritten';
                            return result;
                        case 2:
                            Object.defineProperty(result, 'done', {
                                get() {
                                    getters++;
                                    result.value = 'changed by getter';
                                    return false;
                                },
                            });
                            return result;
                        default:
                            return { done: true };
                    }
                },
            };
            return [...iterator].join(',') === 'first,overwritten,changed by getter' &&
                getters === 1;
        })()
    "})]);
}

#[test]
fn iteration_reads_a_result_from_another_realm() {
    run_test_actions([TestAction::assert_context(|context| {
        let realm = context.create_realm().expect("create another realm");
        let previous = context.enter_realm(realm);
        let object = super::create_iter_result_object(JsValue::new(42), false, context);
        context.enter_realm(previous);

        let result = super::IteratorResult::from_value(object).expect("result is an object");
        result.complete(context).is_ok_and(|done| !done)
            && result
                .value(context)
                .is_ok_and(|value| value.as_i32() == Some(42))
    })]);
}

// ── Iterator Constructor ──────────────────────────────────────────────────────

#[test]
fn iterator_constructor_requires_new() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator()",
        JsNativeErrorKind::Type,
        "Iterator constructor requires 'new'",
    )]);
}

#[test]
fn iterator_constructor_abstract_class() {
    run_test_actions([TestAction::assert_native_error(
        "new Iterator()",
        JsNativeErrorKind::Type,
        "Abstract class Iterator not directly constructable",
    )]);
}

#[test]
fn iterator_subclass_can_be_constructed() {
    run_test_actions([TestAction::assert(
        "class MyIter extends Iterator {
           next() { return {value: 42, done: false}; }
         }
         new MyIter() instanceof Iterator",
    )]);
}

#[test]
fn iterator_to_string_tag() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.prototype[Symbol.toStringTag]",
        js_str!("Iterator"),
    )]);
}

// ── Iterator.from() ───────────────────────────────────────────────────────────

#[test]
fn iterator_from_array() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1, 2, 3]).toArray().join(',')",
        js_str!("1,2,3"),
    )]);
}

#[test]
fn iterator_from_string() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from('abc').toArray().join(',')",
        js_str!("a,b,c"),
    )]);
}

#[test]
fn iterator_from_returns_object() {
    run_test_actions([TestAction::assert_eq(
        "typeof Iterator.from([1, 2, 3])",
        js_str!("object"),
    )]);
}

// ── Lazy — map ────────────────────────────────────────────────────────────────

#[test]
fn iterator_map_basic() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1, 2, 3]).map(x => x * 2).toArray().join(',')",
        js_str!("2,4,6"),
    )]);
}

#[test]
fn iterator_map_counter() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from(['a','b','c']).map((v, i) => i).toArray().join(',')",
        js_str!("0,1,2"),
    )]);
}

#[test]
fn iterator_map_mapper_not_callable_throws() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator.from([1]).map(42)",
        JsNativeErrorKind::Type,
        "Iterator.prototype.map: mapper is not callable",
    )]);
}

// ── Lazy — filter ─────────────────────────────────────────────────────────────

#[test]
fn iterator_filter_basic() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3,4,5]).filter(x => x % 2 === 0).toArray().join(',')",
        js_str!("2,4"),
    )]);
}

#[test]
fn iterator_filter_none_match() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).filter(x => x > 99).toArray().length",
        0,
    )]);
}

// ── Lazy — take ───────────────────────────────────────────────────────────────

#[test]
fn iterator_take_basic() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3,4,5]).take(3).toArray().join(',')",
        js_str!("1,2,3"),
    )]);
}

#[test]
fn iterator_take_zero() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).take(0).toArray().length",
        0,
    )]);
}

#[test]
fn iterator_take_negative_throws() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator.from([1]).take(-1)",
        JsNativeErrorKind::Range,
        "Iterator.prototype.take: limit cannot be negative",
    )]);
}

#[test]
fn iterator_take_nan_throws() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator.from([1]).take(NaN)",
        JsNativeErrorKind::Range,
        "Iterator.prototype.take: limit cannot be NaN",
    )]);
}

#[test]
fn iterator_take_limit_above_max_safe_integer_throws() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator.from([1]).take(Number.MAX_SAFE_INTEGER + 1)",
        JsNativeErrorKind::Range,
        "Iterator.prototype.take: limit cannot be greater than 2^53 - 1",
    )]);
}

#[test]
fn iterator_take_limit_max_safe_integer_or_infinity() {
    run_test_actions([
        TestAction::assert_eq(
            "Iterator.from([1,2,3]).take(Number.MAX_SAFE_INTEGER).toArray().join(',')",
            js_str!("1,2,3"),
        ),
        TestAction::assert_eq(
            "Iterator.from([1,2,3]).take(Infinity).toArray().join(',')",
            js_str!("1,2,3"),
        ),
    ]);
}

#[test]
fn iterator_take_limit_above_max_safe_integer_closes_underlying() {
    run_test_actions([
        TestAction::run(
            "let closed = false;
             let it = {
               __proto__: Iterator.prototype,
               get next() { throw new Error('next should not be read'); },
               return() { closed = true; return {}; }
             };
             try { it.take(Number.MAX_SAFE_INTEGER + 1); } catch (e) { if (!(e instanceof RangeError)) throw e; }",
        ),
        TestAction::assert("closed"),
    ]);
}

#[test]
fn iterator_take_more_than_length() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).take(100).toArray().join(',')",
        js_str!("1,2,3"),
    )]);
}

// ── Lazy — drop ───────────────────────────────────────────────────────────────

#[test]
fn iterator_drop_basic() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3,4,5]).drop(2).toArray().join(',')",
        js_str!("3,4,5"),
    )]);
}

#[test]
fn iterator_drop_more_than_length() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).drop(10).toArray().length",
        0,
    )]);
}

#[test]
fn iterator_drop_limit_above_max_safe_integer_throws() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator.from([1]).drop(Number.MAX_SAFE_INTEGER + 1)",
        JsNativeErrorKind::Range,
        "Iterator.prototype.drop: limit cannot be greater than 2^53 - 1",
    )]);
}

#[test]
fn iterator_drop_limit_max_safe_integer_or_infinity() {
    run_test_actions([
        TestAction::assert_eq(
            "Iterator.from([1,2,3]).drop(Number.MAX_SAFE_INTEGER).toArray().length",
            0,
        ),
        TestAction::assert_eq("Iterator.from([1,2,3]).drop(Infinity).toArray().length", 0),
    ]);
}

#[test]
fn iterator_drop_limit_above_max_safe_integer_closes_underlying() {
    run_test_actions([
        TestAction::run(
            "let closed = false;
             let it = {
               __proto__: Iterator.prototype,
               get next() { throw new Error('next should not be read'); },
               return() { closed = true; return {}; }
             };
             try { it.drop(Number.MAX_SAFE_INTEGER + 1); } catch (e) { if (!(e instanceof RangeError)) throw e; }",
        ),
        TestAction::assert("closed"),
    ]);
}

#[test]
fn iterator_drop_zero() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).drop(0).toArray().join(',')",
        js_str!("1,2,3"),
    )]);
}

// ── Lazy — flatMap ────────────────────────────────────────────────────────────

#[test]
fn iterator_flat_map_basic() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).flatMap(x => [x, x*10]).toArray().join(',')",
        js_str!("1,10,2,20,3,30"),
    )]);
}

#[test]
fn iterator_flat_map_inner_empty() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).flatMap(x => []).toArray().length",
        0,
    )]);
}

#[test]
fn iterator_flat_map_not_callable_throws() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator.from([1]).flatMap(42)",
        JsNativeErrorKind::Type,
        "Iterator.prototype.flatMap: mapper is not callable",
    )]);
}

// ── Eager — reduce ────────────────────────────────────────────────────────────

#[test]
fn iterator_reduce_with_initial_value() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3,4]).reduce((acc, x) => acc + x, 0)",
        10,
    )]);
}

#[test]
fn iterator_reduce_no_initial_value() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).reduce((acc, x) => acc + x)",
        6,
    )]);
}

#[test]
fn iterator_reduce_empty_no_initial_throws() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator.from([]).reduce((acc, x) => acc + x)",
        JsNativeErrorKind::Type,
        "Iterator.prototype.reduce: cannot reduce empty iterator with no initial value",
    )]);
}

// ── Eager — toArray ───────────────────────────────────────────────────────────

#[test]
fn iterator_to_array_basic() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify(Iterator.from([1,2,3]).toArray())",
        js_str!("[1,2,3]"),
    )]);
}

#[test]
fn iterator_to_array_empty() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([]).toArray().length",
        0,
    )]);
}

// ── Eager — forEach ───────────────────────────────────────────────────────────

#[test]
fn iterator_for_each_basic() {
    run_test_actions([
        TestAction::run("let sum = 0; Iterator.from([1,2,3]).forEach(x => { sum += x; });"),
        TestAction::assert_eq("sum", 6),
    ]);
}

// ── Eager — some / every / find ───────────────────────────────────────────────

#[test]
fn iterator_some_true() {
    run_test_actions([TestAction::assert(
        "Iterator.from([1,2,3]).some(x => x === 2)",
    )]);
}

#[test]
fn iterator_some_false() {
    run_test_actions([TestAction::assert(
        "!Iterator.from([1,2,3]).some(x => x === 99)",
    )]);
}

#[test]
fn iterator_every_true() {
    run_test_actions([TestAction::assert(
        "Iterator.from([2,4,6]).every(x => x % 2 === 0)",
    )]);
}

#[test]
fn iterator_every_false() {
    run_test_actions([TestAction::assert(
        "!Iterator.from([2,4,5]).every(x => x % 2 === 0)",
    )]);
}

#[test]
fn iterator_find_found() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).find(x => x > 1)",
        2,
    )]);
}

#[test]
fn iterator_find_not_found() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3]).find(x => x > 99)",
        JsValue::undefined(),
    )]);
}

// ── IteratorHelper protocol ───────────────────────────────────────────────────

#[test]
fn iterator_helper_to_string_tag() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1]).map(x => x)[Symbol.toStringTag]",
        js_str!("Iterator Helper"),
    )]);
}

#[test]
fn iterator_helper_return_closes_underlying() {
    run_test_actions([
        TestAction::run(
            "let closed = false;
             const iter = {
               [Symbol.iterator]() { return this; },
               next() { return {value: 1, done: false}; },
               return() { closed = true; return {value: undefined, done: true}; }
             };
             const helper = Iterator.from(iter).map(x => x);
             helper.return();",
        ),
        TestAction::assert("closed"),
    ]);
}

// ── Chaining ─────────────────────────────────────────────────────────────────

#[test]
fn iterator_chaining() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.from([1,2,3,4,5,6,7,8,9,10])
           .filter(x => x % 2 === 0)
           .map(x => x * 3)
           .take(3)
           .toArray()
           .join(',')",
        js_str!("6,12,18"),
    )]);
}

#[test]
fn iterator_prototype_iterator_self() {
    run_test_actions([TestAction::assert(
        "Iterator.prototype[Symbol.iterator]() === Iterator.prototype",
    )]);
}

#[test]
fn iterator_prototype_dispose() {
    run_test_actions([
        TestAction::assert_eq("Iterator.prototype[Symbol.dispose].length", 0),
        TestAction::assert_eq(
            "Iterator.prototype[Symbol.dispose].name",
            js_str!("[Symbol.dispose]"),
        ),
        TestAction::assert_eq("Iterator.prototype[Symbol.dispose]()", JsValue::undefined()),
        TestAction::assert_eq(
            "(() => {
                let receiver;
                const iterator = Object.create(Iterator.prototype, {
                    return: { value() { receiver = this; return 42; } }
                });
                const result = iterator[Symbol.dispose]();
                return receiver === iterator && result === undefined;
            })()",
            true,
        ),
        TestAction::assert_native_error(
            "Iterator.prototype[Symbol.dispose].call({ return: 1 })",
            JsNativeErrorKind::Type,
            "value returned for property of object is not a function",
        ),
        TestAction::assert_eq(
            "(() => {
                const expected = {};
                try {
                    Iterator.prototype[Symbol.dispose].call({
                        get return() { throw expected; }
                    });
                } catch (error) {
                    return error === expected;
                }
                return false;
            })()",
            true,
        ),
        TestAction::assert_eq(
            "(() => {
                const expected = {};
                try {
                    Iterator.prototype[Symbol.dispose].call({
                        return() { throw expected; }
                    });
                } catch (error) {
                    return error === expected;
                }
                return false;
            })()",
            true,
        ),
    ]);
}

#[test]
fn async_iterator_prototype_dispose() {
    run_test_actions([
        TestAction::run(
            "async function* generator() {}
            const AsyncIteratorPrototype = Object.getPrototypeOf(
                Object.getPrototypeOf(generator.prototype)
            );
            const receiver = {
                return(value) {
                    this.returnArgument = value;
                    this.argumentCount = arguments.length;
                    return 42;
                }
            };
            var disposalResult = 1;
            var disposalRejected = false;
            const disposalPromise = AsyncIteratorPrototype[Symbol.asyncDispose].call(receiver);
            disposalPromise.then(
                value => { disposalResult = value; },
                () => { disposalRejected = true; }
            );",
        ),
        TestAction::assert("disposalPromise instanceof Promise"),
        TestAction::assert("receiver.hasOwnProperty('returnArgument')"),
        TestAction::assert_eq("receiver.returnArgument", JsValue::undefined()),
        TestAction::assert_eq("receiver.argumentCount", 0),
        TestAction::inspect_context(|context| context.run_jobs().unwrap()),
        TestAction::assert_eq("disposalResult", JsValue::undefined()),
        TestAction::assert("!disposalRejected"),
        TestAction::run(
            "const expectedDisposalError = {};
            var asyncDisposalThrew = false;
            var asyncDisposalRejectedWithExpected = false;
            let rejectedDisposal;
            try {
                rejectedDisposal = AsyncIteratorPrototype[Symbol.asyncDispose].call({
                    get return() { throw expectedDisposalError; }
                });
            } catch {
                asyncDisposalThrew = true;
            }
            rejectedDisposal.catch(error => {
                asyncDisposalRejectedWithExpected = error === expectedDisposalError;
            });",
        ),
        TestAction::assert("!asyncDisposalThrew"),
        TestAction::inspect_context(|context| context.run_jobs().unwrap()),
        TestAction::assert("asyncDisposalRejectedWithExpected"),
    ]);
}

#[test]
fn iterator_concat_basic() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.concat([1,2],[3,4]).toArray().join(',')",
        js_str!("1,2,3,4"),
    )]);
}

#[test]
fn iterator_concat_zero_arguments() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.concat().toArray().length",
        0,
    )]);
}

#[test]
fn iterator_concat_single_argument() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.concat([1,2]).toArray().join(',')",
        js_str!("1,2"),
    )]);
}

#[test]
fn iterator_concat_three_arguments() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.concat([1],[2],[3]).toArray().join(',')",
        js_str!("1,2,3"),
    )]);
}

#[test]
fn iterator_concat_lazy_next() {
    run_test_actions([TestAction::assert_eq(
        "Iterator.concat([1,2],[3,4]).next().value",
        1,
    )]);
}

#[test]
fn iterator_concat_non_object_throws() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator.concat(42)",
        JsNativeErrorKind::Type,
        "Iterator.concat requires iterable objects",
    )]);
}

#[test]
fn iterator_concat_missing_iterator_throws() {
    run_test_actions([TestAction::assert_native_error(
        "Iterator.concat({})",
        JsNativeErrorKind::Type,
        "Iterator.concat requires objects with @@iterator",
    )]);
}

#[test]
fn iterator_concat_return_closes_inner() {
    run_test_actions([
        TestAction::run(
            "let closed = false;
             const iter = {
                 [Symbol.iterator]() {
                     return {
                         next() { return { value: 1, done: false }; },
                         return() { closed = true; return { done: true }; }
                     };
                 }
             };
             const it = Iterator.concat(iter);
             it.next();
             it.return();",
        ),
        TestAction::assert("closed"),
    ]);
}

#[test]
fn iterator_concat_return_result_shape() {
    run_test_actions([TestAction::assert(
        "const it = Iterator.concat([1,2]); it.next();
         const r = it.return(); r.done === true && r.value === undefined",
    )]);
}

#[test]
#[cfg(feature = "experimental")]
fn iterator_includes_basic() {
    run_test_actions([
        TestAction::run("const gen = () => Iterator.from([1, 3]);"),
        TestAction::assert_eq("gen().includes(1)", true),
        TestAction::assert_eq("gen().includes(2)", false),
        TestAction::assert_eq("gen().includes(3)", true),
        TestAction::assert_eq("gen().drop(1).includes(1)", false),
        TestAction::assert_eq("gen().drop(1).includes(3)", true),
        TestAction::assert_eq("gen().drop(2).includes(3)", false),
        TestAction::assert_eq("gen().includes(1, 1)", false),
        TestAction::assert_eq("gen().includes(3, 1)", true),
        TestAction::assert_eq("gen().includes(3, 2)", false),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn iterator_includes_generator() {
    run_test_actions([
        TestAction::run("function* gen() { yield 1; yield 3; }"),
        TestAction::assert_eq("gen().includes(1)", true),
        TestAction::assert_eq("gen().includes(2)", false),
        TestAction::assert_eq("gen().includes(3)", true),
        TestAction::assert_eq("gen().drop(1).includes(1)", false),
        TestAction::assert_eq("gen().drop(1).includes(3)", true),
        TestAction::assert_eq("gen().drop(2).includes(3)", false),
        TestAction::assert_eq("gen().includes(1, 1)", false),
        TestAction::assert_eq("gen().includes(3, 1)", true),
        TestAction::assert_eq("gen().includes(3, 2)", false),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn iterator_includes_errors() {
    run_test_actions([
        TestAction::run("const gen = () => Iterator.from([1, 3]);"),
        TestAction::assert_native_error(
            "gen().includes(1, NaN)",
            JsNativeErrorKind::Type,
            "skippedElements must be an integer or infinity",
        ),
        TestAction::assert_native_error(
            "gen().includes(1, 'a string')",
            JsNativeErrorKind::Type,
            "skippedElements must be an integer or infinity",
        ),
        TestAction::assert_native_error(
            "gen().includes(1, -1)",
            JsNativeErrorKind::Range,
            "skippedElements must be a non-negative safe integer or positive infinity",
        ),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn iterator_includes_validates_before_reading_next() {
    run_test_actions([
        TestAction::run(
            r#"
            let effects = [];
            const source = {
                __proto__: Iterator.prototype,
                get next() { effects.push("next"); return () => ({ done: true }); },
                return() { effects.push("return"); throw Error("close"); }
            };
            function check(skip) {
                try { source.includes(0, skip); }
                catch (e) { return e.name; }
            }
        "#,
        ),
        TestAction::assert_eq("check(-0.1)", js_str!("TypeError")),
        TestAction::assert_eq("check(0.1)", js_str!("TypeError")),
        TestAction::assert_eq("check(2 ** 53)", js_str!("RangeError")),
        TestAction::assert_eq("check(-Infinity)", js_str!("RangeError")),
        TestAction::assert_eq("source.includes(0, Number.MAX_SAFE_INTEGER)", false),
        TestAction::assert_eq("source.includes(0, Infinity)", false),
        TestAction::assert_eq(
            "effects.join()",
            js_str!("return,return,return,return,next,next"),
        ),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn iterator_join_basic() {
    run_test_actions([
        TestAction::run("const gen = () => Iterator.from(['a', 'b', 'c']);"),
        TestAction::assert_eq("gen().join()", js_str!("a,b,c")),
        TestAction::assert_eq("gen().join('-')", js_str!("a-b-c")),
        TestAction::assert_eq("gen().join('')", js_str!("abc")),
        TestAction::assert_eq("gen().join('---')", js_str!("a---b---c")),
        TestAction::assert_eq("Iterator.from([]).join()", js_str!("")),
        TestAction::assert_eq("Iterator.from(['single']).join()", js_str!("single")),
        TestAction::assert_eq("Iterator.from(['single']).join('-')", js_str!("single")),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn iterator_join_generator() {
    run_test_actions([
        TestAction::run("function* gen() { yield 1; yield 2; yield 3; }"),
        TestAction::assert_eq("gen().join()", js_str!("1,2,3")),
        TestAction::assert_eq("gen().join(' + ')", js_str!("1 + 2 + 3")),
        TestAction::assert_eq("gen().take(2).join()", js_str!("1,2")),
        TestAction::assert_eq("gen().drop(1).join()", js_str!("2,3")),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn iterator_join_nullish_elements() {
    run_test_actions([
        TestAction::assert_eq(
            "Iterator.from(['one', null, 'two', undefined]).join()",
            js_str!("one,,two,"),
        ),
        TestAction::assert_eq(
            "Iterator.from(['one', null, 'two', undefined, 'three']).join('-')",
            js_str!("one--two--three"),
        ),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn iterator_join_errors() {
    run_test_actions([
        TestAction::assert_native_error(
            "Iterator.prototype.join.call(null)",
            JsNativeErrorKind::Type,
            "Iterator.prototype.join called on non-object",
        ),
        TestAction::assert_native_error(
            "Iterator.prototype.join.call(undefined)",
            JsNativeErrorKind::Type,
            "Iterator.prototype.join called on non-object",
        ),
        TestAction::assert_native_error(
            "Iterator.prototype.join.call(123)",
            JsNativeErrorKind::Type,
            "Iterator.prototype.join called on non-object",
        ),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn chunks_and_windows_grow_lazily_and_yield_independent_arrays() {
    run_test_actions([
        TestAction::run(
            r#"
            const values = [1, 2, 3, 4, 5];
            const chunks = values.values().chunks(2);
            const windows = values.values().windows(3, "allow-partial");
            const first = windows.next().value;
            first[1] = 99;
        "#,
        ),
        TestAction::assert_eq(
            "JSON.stringify(chunks.toArray())",
            js_str!("[[1,2],[3,4],[5]]"),
        ),
        TestAction::assert_eq(
            "JSON.stringify(windows.toArray())",
            js_str!("[[2,3,4],[3,4,5]]"),
        ),
        TestAction::assert("values.values().windows(2 ** 32 - 1).next().done"),
        TestAction::assert_eq("values.values().chunks(2 ** 32 - 1).next().value.length", 5),
        TestAction::assert_eq(
            "values.values().windows(2 ** 32 - 1, 'allow-partial').next().value.length",
            5,
        ),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn chunking_closes_only_active_sources() {
    run_test_actions([
        TestAction::run(
            r#"
            let closed = 0;
            function source() {
                let i = 0;
                return {
                    __proto__: Iterator.prototype,
                    next() { return { done: i === 2, value: i++ }; },
                    return() { ++closed; return {}; }
                };
            }
            let partial = source().windows(3, "allow-partial");
            partial.next();
            partial.return();
            let chunk = source().chunks(3);
            chunk.next();
            chunk.return();
        "#,
        ),
        TestAction::assert_eq("closed", 0),
        TestAction::run(
            "let full = source().windows(2); full.next(); full.return(); full.return();",
        ),
        TestAction::assert_eq("closed", 1),
        TestAction::run("source().chunks(2).return()"),
        TestAction::assert_eq("closed", 2),
    ]);
}

#[test]
#[cfg(feature = "experimental")]
fn chunking_charges_each_step_and_closes_on_loop_limit() {
    use crate::error::RuntimeLimitError;

    run_test_actions([
        TestAction::run(
            r#"
            let closed = 0;
            const source = {
                __proto__: Iterator.prototype,
                next() { return { done: false, value: 1 }; },
                return() { ++closed; return {}; }
            };
        "#,
        ),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(3);
        }),
        TestAction::assert_eq("source.windows(3).next().value.length", 3),
        TestAction::assert_runtime_limit_error(
            "source.chunks(4).next()",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "source.windows(4).next()",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq("closed", 2),
    ]);
}
