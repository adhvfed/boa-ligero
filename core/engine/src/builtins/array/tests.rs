use super::Array;
use crate::{
    Context, JsNativeErrorKind, JsValue, TestAction, builtins::Number, error::RuntimeLimitError,
    js_string, run_test_actions,
};
use boa_macros::js_str;
use indoc::indoc;

#[test]
fn is_array() {
    run_test_actions([
        TestAction::assert("Array.isArray([])"),
        TestAction::assert("Array.isArray(new Array())"),
        TestAction::assert("Array.isArray(['a', 'b', 'c'])"),
        TestAction::assert("Array.isArray([1, 2, 3])"),
        TestAction::assert("!Array.isArray({})"),
        TestAction::assert("Array.isArray(new Array)"),
        TestAction::assert("!Array.isArray()"),
        TestAction::assert("!Array.isArray({ constructor: Array })"),
        TestAction::assert(
            "!Array.isArray({ push: Array.prototype.push, concat: Array.prototype.concat })",
        ),
        TestAction::assert("!Array.isArray(17)"),
        TestAction::assert("!Array.isArray({ __proto__: Array.prototype })"),
        TestAction::assert("!Array.isArray({ length: 0 })"),
    ]);
}

#[test]
fn builtin_length_updates_remove_extra_elements_from_custom_constructors() {
    run_test_actions([
        TestAction::run(
            r#"
            function Longer() { return [1, 2, 3]; }
            const result = Array.of.call(Longer, 7);
            function Fixed() {
                return Object.defineProperty([1, 2, 3, 4], "2", { configurable: false });
            }
            let fixed;
            function Capture() { return fixed = new Fixed(); }
        "#,
        ),
        TestAction::assert(
            "result.length === 1 && result[0] === 7 && !(1 in result) && !(2 in result)",
        ),
        TestAction::assert(
            r#"
            (() => {
                try { Array.of.call(Capture, 7); }
                catch (e) { return e instanceof TypeError; }
                return false;
            })()
        "#,
        ),
        TestAction::assert(
            "fixed.length === 3 && fixed[0] === 7 && fixed[2] === 3 && !(3 in fixed)",
        ),
    ]);
}

#[test]
fn of() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert("arrayEquals(Array.of(1, 2, 3), [1, 2, 3])"),
        TestAction::assert(indoc! {r#"
            arrayEquals(
                Array.of(1, 'a', [], undefined, null),
                [1, 'a', [], undefined, null]
            )
            "#}),
        TestAction::assert("arrayEquals(Array.of(), [])"),
        TestAction::run("let a = Array.of.call(Date, 'a', undefined, 3);"),
        TestAction::assert("a instanceof Date"),
        TestAction::assert_eq("a[0]", js_str!("a")),
        TestAction::assert_eq("a[1]", JsValue::undefined()),
        TestAction::assert_eq("a[2]", 3),
        TestAction::assert_eq("a.length", 3),
    ]);
}

#[test]
fn concat() {
    run_test_actions([
        TestAction::run_harness(),
        // Empty ++ Empty
        TestAction::assert("arrayEquals([].concat([]), [])"),
        // Empty ++ NonEmpty
        TestAction::assert("arrayEquals([].concat([1]), [1])"),
        // NonEmpty ++ Empty
        TestAction::assert("arrayEquals([1].concat([]), [1])"),
        // NonEmpty ++ NonEmpty
        TestAction::assert("arrayEquals([1].concat([1]), [1, 1])"),
    ]);
}

#[test]
fn copy_within() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert("arrayEquals([1,2,3,4,5].copyWithin(-2), [1,2,3,1,2])"),
        TestAction::assert("arrayEquals([1,2,3,4,5].copyWithin(0, 3), [4,5,3,4,5])"),
        TestAction::assert("arrayEquals([1,2,3,4,5].copyWithin(0, 3, 4), [4,2,3,4,5])"),
        TestAction::assert("arrayEquals([1,2,3,4,5].copyWithin(-2, -3, -1), [1,2,3,3,4])"),
    ]);
}

#[test]
fn join() {
    run_test_actions([
        TestAction::assert_eq("[].join('.')", js_string!()),
        TestAction::assert_eq("['a'].join('.')", js_str!("a")),
        TestAction::assert_eq("['a', 'b', 'c'].join('.')", js_str!("a.b.c")),
        TestAction::assert_eq("let a=[];a[0]=a;a[1]=a;a[2]=a;a.join()", js_str!(",,")),
    ]);
}

#[test]
fn join_formats_dense_numbers_and_utf16_separators() {
    run_test_actions([
        TestAction::assert_eq(
            "[0, -1, 2147483647, -2147483648].join('/')",
            js_str!("0/-1/2147483647/-2147483648"),
        ),
        TestAction::assert_eq(
            "[-0, 0.1, 1e21, 5e-324, NaN, Infinity, -Infinity].join('/')",
            js_str!("0/0.1/1e+21/5e-324/NaN/Infinity/-Infinity"),
        ),
        TestAction::assert(r"[42, 5, 7].join('\uD800') === '42\uD8005\uD8007'"),
        TestAction::assert(r"['é', '\uDC00', null, undefined, 'x'].join('') === 'é\uDC00x'"),
    ]);
}

#[test]
fn join_observes_separator_and_element_mutations_in_order() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const calls = [];
            const values = [1, 2, 3, 4];
            const parent = Object.create(Array.prototype, {
                1: { get() { calls.push("inherited"); values[2] = "changed"; return "hit"; } },
            });
            const separator = {
                toString() {
                    calls.push("separator");
                    Object.setPrototypeOf(values, parent);
                    delete values[1];
                    values.length = 3;
                    return "/";
                },
            };
        "#}),
        TestAction::assert_eq("values.join(separator)", js_str!("1/hit/changed/")),
        TestAction::assert_eq("calls.join(',')", js_str!("separator,inherited")),
        TestAction::run(indoc! {r#"
            const reads = [];
            const target = {
                length: 3,
                0: { toString() { reads.push("value"); target[1] = "new"; return "first"; } },
                1: "old",
                2: null,
            };
            const receiver = new Proxy(target, {
                get(o, key) { reads.push(key); return Reflect.get(o, key); },
            });
            const result = Array.prototype.join.call(receiver, {
                toString() { reads.push("separator"); return ":"; },
            });
        "#}),
        TestAction::assert_eq("result", js_str!("first:new:")),
        TestAction::assert_eq("reads.join(',')", js_str!("length,separator,0,value,1,2")),
    ]);
}

#[test]
fn join_coercion_can_reenter_without_holding_a_borrow() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const calls = [];
            const values = [{ toString() {
                values[0] = "new";
                return values.join({ toString() { calls.push("inner separator"); return "/"; } });
            } }, "tail"];
        "#}),
        TestAction::assert_eq("values.join('|')", js_str!("|tail")),
        TestAction::assert_eq("calls.join()", js_str!("inner separator")),
        TestAction::assert_eq("values.join('|')", js_str!("new|tail")),
    ]);
}

#[test]
fn join_uses_element_coercion_and_suppresses_only_active_recursion() {
    run_test_actions([
        TestAction::assert_eq("Array.prototype.join.call('x')", js_str!("x")),
        TestAction::run(indoc! {r#"
            const a = [];
            const b = [a, "b"];
            a.push(b, "a");
            const custom = [];
            custom.push(custom);
            custom.toString = () => "self";
            const shared = [1, 2];
        "#}),
        TestAction::assert_eq("a.join('|')", js_str!(",b|a")),
        TestAction::assert_eq("custom.join()", js_str!("self")),
        TestAction::assert_eq("[shared, shared].join('|')", js_str!("1,2|1,2")),
    ]);
}

#[test]
fn join_coercion_respects_the_recursion_limit() {
    run_test_actions([
        TestAction::assert_context(|context| {
            context.runtime_limits_mut().set_recursion_limit(24);
            true
        }),
        TestAction::run("function descend() { return [{ toString: descend }, 'tail'].join(); }"),
        TestAction::assert_native_error(
            "descend()",
            JsNativeErrorKind::Range,
            "Maximum call stack size exceeded",
        ),
        TestAction::assert_eq("['still', 'running'].join()", js_str!("still,running")),
    ]);
}

#[test]
fn join_rejects_an_output_longer_than_a_string_can_hold() {
    run_test_actions([
        TestAction::run("const separator = 'x'.repeat(2 ** 20);"),
        TestAction::assert_native_error(
            "new Array(4097).join(separator)",
            JsNativeErrorKind::Range,
            "Invalid string length",
        ),
        TestAction::assert_native_error(
            "new Array(4097).fill(7).join(separator)",
            JsNativeErrorKind::Range,
            "Invalid string length",
        ),
    ]);
}

#[test]
fn to_string() {
    run_test_actions([
        TestAction::assert_eq("[].toString()", js_string!()),
        TestAction::assert_eq("['a'].toString()", js_str!("a")),
        TestAction::assert_eq("['a', 'b', 'c'].toString()", js_str!("a,b,c")),
    ]);
}

#[test]
fn every() {
    // taken from https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array/every
    run_test_actions([
        TestAction::run(indoc! {r#"
                function appendingCallback(elem,index,arr) {
                    arr.push('new');
                    return elem !== "new";
                }
                function deletingCallback(elem,index,arr) {
                    arr.pop()
                    return elem < 3;
                }
            "#}),
        TestAction::assert("[11, 23, 45].every(e => e > 10)"),
        TestAction::assert("[].every(e => e < 10)"),
        TestAction::assert("![11, 23, 45].every(e => e < 10)"),
        TestAction::assert("[1,2,3,4].every(appendingCallback)"),
        TestAction::assert("[1,2,3,4].every(deletingCallback)"),
    ]);
}

#[test]
fn find() {
    run_test_actions([TestAction::assert_eq(
        "['a', 'b', 'c'].find(e => e == 'a')",
        js_str!("a"),
    )]);
}

#[test]
fn find_index() {
    run_test_actions([
        TestAction::assert_eq("[1, 2, 3].findIndex(e => e == 2)", 1),
        TestAction::assert_eq("[].findIndex(e => e == 2)", -1),
        TestAction::assert_eq("[4, 5, 6].findIndex(e => e == 2)", -1),
    ]);
}

#[test]
fn flat() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert("arrayEquals( [[]].flat(), [] )"),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    ['a', ['b', 'c']].flat(),
                    ['a', 'b', 'c']
                )
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    ['a', ['b', ['c'], 'd']].flat(2),
                    ['a', 'b', 'c', 'd']
                )
            "#}),
        TestAction::assert("arrayEquals( [[[[[['a']]]]]].flat(Infinity), ['a'] )"),
    ]);
}

#[test]
fn flat_map() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    [1, 2, 3].flatMap(i => [i * 2]),
                    [2, 4, 6]
                )
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    ["it's Sunny", "in Cali"].flatMap(x => x.split(" ")),
                    ["it's", "Sunny", "in", "Cali"]
                )
            "#}),
    ]);
}

#[test]
fn flat_map_with_hole() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(indoc! {r#"
                var arr = [0, 1, 2];
                delete arr[1];
                arrayEquals(
                    arr.flatMap(i => [i * 2]),
                    [0, 4]
                )
            "#}),
    ]);
}

#[test]
fn flat_map_not_callable() {
    run_test_actions([TestAction::assert_native_error(
        indoc! {r#"
            var array = [1,2,3];
            array.flatMap("not a function");
        "#},
        JsNativeErrorKind::Type,
        "flatMap mapper function is not callable",
    )]);
}

#[test]
fn push() {
    run_test_actions([
        TestAction::run("var arr = [1, 2];"),
        TestAction::assert_eq("arr.push()", 2),
        TestAction::assert_eq("arr.push(3, 4)", 4),
        TestAction::assert_eq("arr[2]", 3),
        TestAction::assert_eq("arr[3]", 4),
    ]);
}

#[test]
fn pop() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                var one = [1];
                var many = [1, 2, 3, 4];
            "#}),
        TestAction::assert_eq("[].pop()", JsValue::undefined()),
        TestAction::assert_eq("one.pop()", 1),
        TestAction::assert("arrayEquals(one, [])"),
        TestAction::assert_eq("many.pop()", 4),
        TestAction::assert("arrayEquals(many, [1, 2, 3])"),
    ]);
}

#[test]
fn shift() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                var one = [1];
                var many = [1, 2, 3, 4];
            "#}),
        TestAction::assert_eq("[].shift()", JsValue::undefined()),
        TestAction::assert_eq("one.shift()", 1),
        TestAction::assert("arrayEquals(one, [])"),
        TestAction::assert_eq("many.shift()", 1),
        TestAction::assert("arrayEquals(many, [2, 3, 4])"),
    ]);
}

#[test]
fn unshift() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run("var arr = [3, 4];"),
        TestAction::assert_eq("arr.unshift()", 2),
        TestAction::assert_eq("arr.unshift(1, 2)", 4),
        TestAction::assert("arrayEquals(arr, [1, 2, 3, 4])"),
    ]);
}

#[test]
fn reverse() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run("var arr = [1, 2];"),
        TestAction::assert("arrayEquals(arr.reverse(), [2, 1])"),
        TestAction::assert("arrayEquals(arr, [2, 1])"),
    ]);
}

#[test]
fn index_of() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var one = ["a"];
                var many = ["a", "b", "c"];
                var duplicates = ["a", "b", "c", "a", "b"];
            "#}),
        // Empty
        TestAction::assert_eq("[].indexOf('a')", -1),
        // One
        TestAction::assert_eq("one.indexOf('a')", 0),
        // Missing from one
        TestAction::assert_eq("one.indexOf('b')", -1),
        // First in many
        TestAction::assert_eq("many.indexOf('a')", 0),
        // Second in many
        TestAction::assert_eq("many.indexOf('b')", 1),
        // First in duplicates
        TestAction::assert_eq("duplicates.indexOf('a')", 0),
        // Second in duplicates
        TestAction::assert_eq("duplicates.indexOf('b')", 1),
        // Positive fromIndex greater than array length
        TestAction::assert_eq("one.indexOf('a', 2)", -1),
        // Positive fromIndex missed match
        TestAction::assert_eq("many.indexOf('a', 1)", -1),
        // Positive fromIndex matched
        TestAction::assert_eq("many.indexOf('b', 1)", 1),
        // Positive fromIndex with duplicates
        TestAction::assert_eq("duplicates.indexOf('a', 1)", 3),
        // Negative fromIndex greater than array length
        TestAction::assert_eq("one.indexOf('a', -2)", 0),
        // Negative fromIndex missed match
        TestAction::assert_eq("many.indexOf('b', -1)", -1),
        // Negative fromIndex matched
        TestAction::assert_eq("many.indexOf('c', -1)", 2),
        // Negative fromIndex with duplicates
        TestAction::assert_eq("duplicates.indexOf('b', -2)", 4),
    ]);
}

#[test]
fn index_of_contiguous_own_data_fast_path_preserves_observable_fallbacks() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const readonly = { length: 3 };
            Object.defineProperties(readonly, {
                0: { value: "a", enumerable: true, configurable: true },
                1: { value: "b", enumerable: true, configurable: true },
                2: { value: "c", enumerable: true, configurable: true },
            });

            let accessorReads = 0;
            const accessor = {
                length: 3,
                0: "a",
                get 1() { accessorReads++; return "b"; },
                2: "c",
            };

            const inherited = Object.create({ 1: "b" });
            inherited.length = 3;
            inherited[0] = "a";
            inherited[2] = "c";

            let lengthReads = 0;
            const lengthAccessor = {
                get length() { lengthReads++; return 2; },
                0: "a",
                1: "b",
            };

            let proxyReads = 0;
            const proxy = new Proxy({ length: 2, 0: "a", 1: "b" }, {
                get(target, key, receiver) {
                    if (key === "1") proxyReads++;
                    return Reflect.get(target, key, receiver);
                }
            });
        "#}),
        TestAction::assert_eq("Array.prototype.indexOf.call(readonly, 'b')", 1),
        TestAction::assert_eq("Array.prototype.indexOf.call(readonly, 'x')", -1),
        TestAction::assert_eq("Array.prototype.indexOf.call(accessor, 'b')", 1),
        TestAction::assert_eq("accessorReads", 1),
        TestAction::assert_eq("Array.prototype.indexOf.call(inherited, 'b')", 1),
        TestAction::assert_eq("Array.prototype.indexOf.call(lengthAccessor, 'b')", 1),
        TestAction::assert_eq("lengthReads", 1),
        TestAction::assert_eq("Array.prototype.indexOf.call(proxy, 'b')", 1),
        TestAction::assert_eq("proxyReads", 1),
    ]);
}

#[test]
fn last_index_of() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var one = ["a"];
                var many = ["a", "b", "c"];
                var duplicates = ["a", "b", "c", "a", "b"];
            "#}),
        // Empty
        TestAction::assert_eq("[].lastIndexOf('a')", -1),
        // One
        TestAction::assert_eq("one.lastIndexOf('a')", 0),
        // Missing from one
        TestAction::assert_eq("one.lastIndexOf('b')", -1),
        // First in many
        TestAction::assert_eq("many.lastIndexOf('a')", 0),
        // Second in many
        TestAction::assert_eq("many.lastIndexOf('b')", 1),
        // 4th in duplicates
        TestAction::assert_eq("duplicates.lastIndexOf('a')", 3),
        // 5th in duplicates
        TestAction::assert_eq("duplicates.lastIndexOf('b')", 4),
        // Positive fromIndex greater than array length
        TestAction::assert_eq("one.lastIndexOf('a', 2)", 0),
        // Positive fromIndex missed match
        TestAction::assert_eq("many.lastIndexOf('c', 1)", -1),
        // Positive fromIndex matched
        TestAction::assert_eq("many.lastIndexOf('b', 1)", 1),
        // Positive fromIndex with duplicates
        TestAction::assert_eq("duplicates.lastIndexOf('a', 1)", 0),
        // Negative fromIndex greater than array length
        TestAction::assert_eq("one.lastIndexOf('a', -2)", -1),
        // Negative fromIndex missed match
        TestAction::assert_eq("many.lastIndexOf('c', -2)", -1),
        // Negative fromIndex matched
        TestAction::assert_eq("many.lastIndexOf('c', -1)", 2),
        // Negative fromIndex with duplicates
        TestAction::assert_eq("duplicates.lastIndexOf('b', -2)", 1),
    ]);
}

#[test]
fn fill_obj_ref() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let obj = {};
                let a = new Array(3).fill(obj);
                obj.hi = 'hi'
            "#}),
        TestAction::assert_eq("a[2].hi", js_str!("hi")),
    ]);
}

#[test]
fn fill() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run("var a = [1, 2, 3];"),
        TestAction::assert("arrayEquals(a.fill(4), [4, 4, 4])"),
        // make sure the array is modified
        TestAction::assert("arrayEquals(a, [4, 4, 4])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, '1'), [1, 4, 4])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, 1, 2), [1, 4, 3])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, 1, 1), [1, 2, 3])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, 3, 3), [1, 2, 3])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, -3, -2), [4, 2, 3])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, NaN, NaN), [1, 2, 3])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, 3, 5), [1, 2, 3])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, '1.2', '2.5'), [1, 4, 3])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, 'str'), [4, 4, 4])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, 'str', 'str'), [1, 2, 3])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, undefined, null), [1, 2, 3])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(4, undefined, undefined), [4, 4, 4])"),
        TestAction::assert("arrayEquals([1, 2, 3].fill(), [undefined, undefined, undefined])"),
    ]);
}

#[test]
fn includes_value() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var one = ["a"];
                var many = ["a", "b", "c"];
                var duplicates = ["a", "b", "c", "a", "b"];
            "#}),
        // Empty
        TestAction::assert("![].includes('a')"),
        // One
        TestAction::assert("one.includes('a')"),
        // Missing from one
        TestAction::assert("!one.includes('b')"),
        // In many
        TestAction::assert("many.includes('b')"),
        // Missing from many
        TestAction::assert("!many.includes('d')"),
        // In duplicates
        TestAction::assert("duplicates.includes('a')"),
        // Missing from duplicates
        TestAction::assert("!duplicates.includes('d')"),
    ]);
}

#[test]
fn includes_scans_own_data_and_observes_getters_and_holes() {
    run_test_actions([
        TestAction::assert("[1.5, NaN].includes(NaN)"),
        TestAction::assert("[1, 0].includes(-0)"),
        TestAction::assert("[1, , 3].includes(undefined)"),
        TestAction::run(indoc! {r#"
            const includes = Array.prototype.includes;
            const arrayLike = Object.create({ 1: "inherited" });
            arrayLike.length = 2;
            Object.defineProperty(arrayLike, "0", { value: "own" });

            let reads = 0;
            const accessor = {
                length: 3,
                0: "first",
                get 1() { reads++; this[2] = "updated"; return "second"; },
                2: "original",
            };
            const proxy = new Proxy([1, 2], {
                get(target, key, receiver) {
                    return key === "1" ? 3 : Reflect.get(target, key, receiver);
                },
                has() { throw new Error("includes must only use get"); },
            });
            const changedByFromIndex = [1, 2];
            const fromIndex = { valueOf() { changedByFromIndex[0] = 3; return 0; } };
        "#}),
        TestAction::assert("includes.call(arrayLike, 'own')"),
        TestAction::assert("includes.call(arrayLike, 'inherited')"),
        TestAction::assert("includes.call(accessor, 'first')"),
        TestAction::assert_eq("reads", 0),
        TestAction::assert("includes.call(accessor, 'updated')"),
        TestAction::assert_eq("reads", 1),
        TestAction::assert("includes.call(proxy, 3)"),
        TestAction::assert("changedByFromIndex.includes(3, fromIndex)"),
        TestAction::assert("Array(1024).fill(1).concat(2).includes(2)"),
    ]);
}

#[test]
fn search_methods_respect_loop_iteration_limit() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(3);
        }),
        TestAction::assert_eq("Array.prototype.indexOf.call({ length: 3 }, 'missing')", -1),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.indexOf.call({ length: 4 }, 'missing')",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq(
            "Array.prototype.lastIndexOf.call({ length: 3 }, 'missing')",
            -1,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.lastIndexOf.call({ length: 4 }, 'missing')",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq(
            "Array.prototype.includes.call({ length: 3 }, 'missing')",
            false,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.includes.call({ length: 4 }, 'missing')",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::run(indoc! {r#"
            const readonlySearchTarget = { length: 4 };
            Object.defineProperties(readonlySearchTarget, {
                0: { value: "a" },
                1: { value: "b" },
                2: { value: "c" },
                3: { value: "d" },
            });
        "#}),
        TestAction::assert_eq("Array.prototype.indexOf.call(readonlySearchTarget, 'c')", 2),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.indexOf.call(readonlySearchTarget, 'missing')",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq("[0, 1, 2, 3].lastIndexOf(1)", 1),
        TestAction::assert_runtime_limit_error(
            "[0, 1, 2, 3].lastIndexOf(0)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert("[0, 1, 2, 3].includes(2)"),
        TestAction::assert_runtime_limit_error(
            "[0, 1, 2, 3].includes(3)",
            RuntimeLimitError::LoopIteration,
        ),
    ]);
}

#[test]
fn bulk_traversals_reject_hostile_lengths_before_large_allocations() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(0);
        }),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.join.call({ length: Number.MAX_SAFE_INTEGER })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.toLocaleString.call({ length: Number.MAX_SAFE_INTEGER })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.sort.call({ length: Number.MAX_SAFE_INTEGER })",
            RuntimeLimitError::LoopIteration,
        ),
    ]);
}

#[test]
fn callback_traversals_respect_loop_iteration_limit() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(3);
        }),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.forEach.call({ length: 4 }, () => {})",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.every.call({ length: 4 }, () => true)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.some.call({ length: 4 }, () => false)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.map.call({ length: 4 }, value => value)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.filter.call({ length: 4 }, () => true)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.find.call({ length: 4 }, () => false)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.findLast.call({ length: 4 }, () => false)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.reduce.call({ length: 4 }, value => value, 0)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.reduceRight.call({ length: 4 }, value => value, 0)",
            RuntimeLimitError::LoopIteration,
        ),
    ]);
}

#[test]
fn mutation_and_copy_traversals_respect_loop_iteration_limit() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(3);
        }),
        TestAction::assert_eq(
            "(() => { const value = { 0: 'a', 5: 'b', length: 6 }; \
             Array.prototype.reverse.call(value); return value[0] + value[5]; })()",
            js_str!("ba"),
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.reverse.call({ length: 8 })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.shift.call({ length: 5 })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.unshift.call({ length: 4 }, 'value')",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.fill.call({ length: 4 }, 'value')",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.slice.call({ length: 4 })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "(function () { const a = []; a[10000] = 1; return a.slice(); })()",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.toReversed.call({ length: 4 })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.copyWithin.call({ length: 8 }, 4, 0)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.with.call({ length: 4 }, 0, 'value')",
            RuntimeLimitError::LoopIteration,
        ),
    ]);
}

#[test]
fn collection_and_recursive_traversals_respect_loop_iteration_limit() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(3);
        }),
        TestAction::assert_eq("Array.from({ length: 3 }).length", 3),
        TestAction::assert_eq("Array.from([1, 2, 3].values()).length", 3),
        TestAction::assert_runtime_limit_error(
            "Array.from({ length: 4 })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.concat.call({ [Symbol.isConcatSpreadable]: true, length: 4 })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.flat.call({ length: 4 })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.flatMap.call({ length: 4 }, value => [value])",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.splice.call({ length: 4 }, 0, 4)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Array.prototype.toSpliced.call({ length: 4 }, 0, 0)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::run(indoc! {r#"
            var arrayFromIteratorClosed = false;
            var endlessArrayFromIterable = {
                [Symbol.iterator]() {
                    return {
                        next() { return { value: 1, done: false }; },
                        return() {
                            arrayFromIteratorClosed = true;
                            return {};
                        }
                    };
                }
            };
        "#}),
        TestAction::assert_runtime_limit_error(
            "Array.from(endlessArrayFromIterable)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().disable_loop_iteration_limit();
        }),
        TestAction::assert("arrayFromIteratorClosed"),
    ]);
}

#[test]
fn map() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                var one = ["x"];
                var many = ["x", "y", "z"];
            "#}),
        // Empty
        TestAction::assert("arrayEquals([].map(v => v + '_'), [])"),
        // One
        TestAction::assert("arrayEquals(one.map(v => '_' + v), ['_x'])"),
        // Many
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    many.map(v => '_' + v + '_'),
                    ['_x_', '_y_', '_z_']
                )
            "#}),
        // assert the old arrays have not been modified
        TestAction::assert("arrayEquals(one, ['x'])"),
        TestAction::assert("arrayEquals(many, ['x', 'y', 'z'])"),
        // One but it uses `this` inside the callback
        TestAction::assert(indoc! {r#"
                var _this = { answer: 42 };

                function callback() {
                    return 'The answer to life is: ' + this.answer;
                }

                arrayEquals(
                    one.map(callback, _this),
                    ['The answer to life is: 42']
                )
            "#}),
    ]);
}

#[test]
fn slice() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert("arrayEquals([].slice(), [])"),
        TestAction::assert("arrayEquals(['a'].slice(), ['a'])"),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    ["a", "b", "c", "d"].slice(1),
                    ["b", "c", "d"]
                )
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    ["a", "b", "c", "d"].slice(2, 3),
                    ["c"]
                )
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    ["a", "b", "c", "d"].slice(7),
                    []
                )
            "#}),
    ]);
}

#[test]
fn slice_copies_dense_values_without_losing_observable_fallbacks() {
    run_test_actions([
        TestAction::assert(indoc! {r#"
            (function () {
                const object = {};
                const numbers = [0.5, -0, NaN, Infinity];
                const copied = numbers.slice(1, 4);
                const references = [0, object, 2];
                const copy = references.slice(1);
                const shallow = copy[0] === object;
                copy[0] = 99;
                numbers[1] = 1;
                return shallow && references[1] === object && Object.is(copied[0], -0)
                    && Number.isNaN(copied[1]) && copied[2] === Infinity;
            })()
        "#}),
        TestAction::assert(indoc! {r#"
            (function () {
                const input = [1, 2, 3, 4];
                const trace = [];
                const species = {
                    get [Symbol.species]() {
                        trace.push("species");
                        input[1] = 7;
                        return function (length) { this.observedLength = length; };
                    }
                };
                const result = input.slice({ valueOf() {
                    trace.push("start");
                    input.constructor = species;
                    return 1;
                } }, { valueOf() {
                    trace.push("end");
                    return 3;
                } });
                return trace.join() === "start,end,species" && !Array.isArray(result)
                    && result.observedLength === 2 && result.length === 2 && result[0] === 7;
            })()
        "#}),
        TestAction::assert(indoc! {r#"
            (function () {
                const input = [1, 2, 3, 4];
                let reads = 0;
                Object.defineProperty(Array.prototype, 2, {
                    configurable: true,
                    get() { reads++; return 9; }
                });
                try {
                    const full = input.slice(1, 3);
                    const shrink = input.slice(1, { valueOf() { input.length = 2; return 4; } });
                    return full[1] === 3 && shrink[0] === 2 && shrink[1] === 9
                        && !Object.hasOwn(shrink, 2) && reads === 1;
                } finally {
                    delete Array.prototype[2];
                }
            })()
        "#}),
    ]);
}

#[test]
fn slice_preserves_holes_across_bitmap_words_and_sparse_ends() {
    run_test_actions([
        TestAction::assert(indoc! {r#"
            (function () {
                const object = {};
                const a = Array.from({length: 260}, (_, i) => i);
                for (let i = 1; i < a.length; i += 3) delete a[i];
                a[64] = object;
                for (const [start, end] of [[0, 64], [1, 64], [63, 130], [64, 128],
                                             [65, 192], [127, 128], [129, 259], [190, 254]]) {
                    const part = a.slice(start, end);
                    if (part.length !== end - start) return false;
                    for (let i = 0; i < part.length; i++) {
                        if (Object.hasOwn(part, i) !== Object.hasOwn(a, start + i)
                            || part[i] !== a[start + i]) return false;
                    }
                }
                return a.slice(63, 66)[1] === object;
            })()
        "#}),
        TestAction::assert(indoc! {r#"
            (function () {
                const a = [];
                a[65536] = "first";
                a[4294967294] = "last";
                const narrow = a.slice(-4);
                const moderate = [];
                moderate[65536] = "first";
                moderate[262144] = "last";
                const broad = moderate.slice(3);
                const tail = new Array(501).slice(498);
                return narrow.length === 4 && Object.keys(narrow).join() === "3"
                    && narrow[3] === "last" && broad.length === 262142
                    && Object.keys(broad).join() === "65533,262141"
                    && broad[65533] === "first" && broad[262141] === "last"
                    && tail.length === 3 && Object.keys(tail).length === 0;
            })()
        "#}),
        TestAction::assert(indoc! {r#"
            (function () {
                const a = [1, 2, 3];
                delete a[1];
                let reads = 0;
                const copy = a.slice(0, {valueOf() {
                    Object.defineProperty(Object.prototype, "1", {
                        configurable: true,
                        get() { if (this === a) reads++; return 9; }
                    });
                    return 3;
                }});
                delete Object.prototype[1];
                const sparse = [];
                Object.defineProperty(sparse, 4096, { get() { reads++; return 8; } });
                const item = sparse.slice(4095);
                return copy[1] === 9 && Object.hasOwn(copy, 1) && item[1] === 8 && reads === 2;
            })()
        "#}),
    ]);
}

#[test]
fn a_compact_window_of_sparse_elements_regains_dense_storage() {
    use crate::{Context, Source, object::IndexedPropertiesRef};

    let mut context = Context::default();
    let packed = context
        .eval(Source::from_bytes(
            "var a = Array.from({ length: 128 }, (_, i) => i); a[10000] = 1; a.slice(8, 120)",
        ))
        .unwrap()
        .as_object()
        .unwrap();
    assert!(matches!(
        packed.borrow().properties().indexed_properties().as_ref(),
        IndexedPropertiesRef::DenseI32(values) if values.len() == 112
    ));

    let holey = context
        .eval(Source::from_bytes("delete a[63]; a.slice(8, 120)"))
        .unwrap()
        .as_object()
        .unwrap();
    assert!(matches!(
        holey.borrow().properties().indexed_properties().as_ref(),
        IndexedPropertiesRef::HoleyElement(_)
    ));
}

#[test]
fn for_each() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var sum = 0;
                var indexSum = 0;
                var listLengthSum = 0;
                function callingCallback(item, index, list) {
                    sum += item;
                    indexSum += index;
                    listLengthSum += list.length;
                }
                [2, 3, 4, 5].forEach(callingCallback);
            "#}),
        TestAction::assert_eq("sum", 14),
        TestAction::assert_eq("indexSum", 6),
        TestAction::assert_eq("listLengthSum", 16),
    ]);
}

#[test]
fn for_each_push_value() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                var a = [1, 2, 3, 4];
                a.forEach((item, index, list) => list.push(item * 2));
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    a,
                    [1, 2, 3, 4, 2, 4, 6, 8]
                )
            "#}),
    ]);
}

#[test]
fn filter() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run("var empty = [], one = ['1'], many = ['1', '0', '1'];"),
        // Empty
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    empty.filter(v => v === "1"),
                    []
                )
            "#}),
        // One filtered on "1"
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    one.filter(v => v === "1"),
                    ["1"]
                )
            "#}),
        //  One filtered on "0"
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    one.filter(v => v === "0"),
                    []
                )
            "#}),
        // Many filtered on "1"
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    many.filter(v => v === "1"),
                    ["1", "1"]
                )
            "#}),
        //  Many filtered on "0"
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    many.filter(v => v === "0"),
                    ["0"]
                )
            "#}),
        // assert the old arrays have not been modified
        TestAction::assert("arrayEquals(one, ['1'])"),
        TestAction::assert("arrayEquals(many, ['1', '0', '1'])"),
    ]);
}

#[test]
fn some() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run("var array = [11, 23, 45];"),
        TestAction::assert("!array.some(e => e < 10)"),
        TestAction::assert("![].some(e => e < 10)"),
        TestAction::assert("array.some(e => e > 10)"),
        TestAction::assert(indoc! {r#"
                // Cases where callback mutates the array.
                var appendArray = [1,2,3,4];
                function appendingCallback(elem, index, arr) {
                    arr.push('new');
                    return elem !== "new";
                }

                appendArray.some(appendingCallback)
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    appendArray,
                    [1, 2, 3, 4, "new"]
                )
            "#}),
        TestAction::assert(indoc! {r#"
                var delArray = [1,2,3,4];
                function deletingCallback(elem,index,arr) {
                    arr.pop()
                    return elem < 3;
                }

                delArray.some(deletingCallback)
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    delArray,
                    [1, 2, 3]
                )
            "#}),
    ]);
}

#[test]
fn reduce() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var arr = [1, 2, 3, 4];
                function add(acc, x) {
                    return acc + x;
                }

                function addIdx(acc, _, idx) {
                    return acc + idx;
                }

                function addLen(acc, _x, _idx, arr) {
                    return acc + arr.length;
                }

                function addResize(acc, x, idx, arr) {
                    if(idx == 0) {
                        arr.length = 3;
                    }
                    return acc + x;
                }
                var delArray = [1, 2, 3, 4, 5];
                delete delArray[0];
                delete delArray[1];
                delete delArray[3];

            "#}),
        // empty array
        TestAction::assert_eq("[].reduce(add, 0)", 0),
        // simple with initial value
        TestAction::assert_eq("arr.reduce(add, 0)", 10),
        // without initial value
        TestAction::assert_eq("arr.reduce(add)", 10),
        // with some items missing
        TestAction::assert_eq("delArray.reduce(add, 0)", 8),
        // with index
        TestAction::assert_eq("arr.reduce(addIdx, 0)", 6),
        // with array
        TestAction::assert_eq("arr.reduce(addLen, 0)", 16),
        // resizing the array as reduce progresses
        TestAction::assert_eq("arr.reduce(addResize, 0)", 6),
        // Empty array
        TestAction::assert_native_error(
            "[].reduce((acc, x) => acc + x);",
            JsNativeErrorKind::Type,
            "Array.prototype.reduce: called on an empty array and with no initial value",
        ),
        // Array with no defined elements
        TestAction::assert_native_error(
            indoc! {r#"
                var deleteArr = [0, 1];
                delete deleteArr[0];
                delete deleteArr[1];
                deleteArr.reduce((acc, x) => acc + x);
            "#},
            JsNativeErrorKind::Type,
            "Array.prototype.reduce: called on an empty array and with no initial value",
        ),
        // No callback
        TestAction::assert_native_error(
            indoc! {r#"
                var someArr = [0, 1];
                someArr.reduce('');
            "#},
            JsNativeErrorKind::Type,
            "Array.prototype.reduce: callback function is not callable",
        ),
    ]);
}

#[test]
fn reduce_right() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var arr = [1, 2, 3, 4];
                function sub(acc, x) {
                    return acc - x;
                }

                function subIdx(acc, _, idx) {
                    return acc - idx;
                }

                function subLen(acc, _x, _idx, arr) {
                    return acc - arr.length;
                }

                function subResize(acc, x, idx, arr) {
                    if(idx == arr.length - 1) {
                        arr.length = 1;
                    }
                    return acc - x;
                }
                function subResize0(acc, x, idx, arr) {
                    if(idx == arr.length - 2) {
                        arr.length = 0;
                    }
                    return acc - x;
                }
                var delArray = [1, 2, 3, 4, 5];
                delete delArray[0];
                delete delArray[1];
                delete delArray[3];
            "#}),
        // empty array
        TestAction::assert_eq("[].reduceRight(sub, 0)", 0),
        // simple with initial value
        TestAction::assert_eq("arr.reduceRight(sub, 0)", -10),
        // without initial value
        TestAction::assert_eq("arr.reduceRight(sub)", -2),
        // with some items missing
        TestAction::assert_eq("delArray.reduceRight(sub, 0)", -8),
        // with index
        TestAction::assert_eq("arr.reduceRight(subIdx)", 1),
        // with array
        TestAction::assert_eq("arr.reduceRight(subLen)", -8),
        // resizing the array as reduce progresses
        TestAction::assert_eq("arr.reduceRight(subResize, 0)", -5),
        // reset array
        TestAction::run("arr = [1, 2, 3, 4];"),
        // resizing the array to 0 as reduce progresses
        TestAction::assert_eq("arr.reduceRight(subResize0, 0)", -7),
        // Empty array
        TestAction::assert_native_error(
            "[].reduceRight((acc, x) => acc + x);",
            JsNativeErrorKind::Type,
            "Array.prototype.reduceRight: called on an empty array and with no initial value",
        ),
        // Array with no defined elements
        TestAction::assert_native_error(
            indoc! {r#"
                var deleteArr = [0, 1];
                delete deleteArr[0];
                delete deleteArr[1];
                deleteArr.reduceRight((acc, x) => acc + x);
            "#},
            JsNativeErrorKind::Type,
            "Array.prototype.reduceRight: called on an empty array and with no initial value",
        ),
        // No callback
        TestAction::assert_native_error(
            indoc! {r#"
                var otherArr = [0, 1];
                otherArr.reduceRight("");
            "#},
            JsNativeErrorKind::Type,
            "Array.prototype.reduceRight: callback function is not callable",
        ),
    ]);
}

#[test]
fn call_array_constructor_with_one_argument() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert("arrayEquals(new Array(0), [])"),
        TestAction::assert("arrayEquals(new Array(5), [,,,,,])"),
        TestAction::assert("arrayEquals(new Array('Hello, world!'), ['Hello, world!'])"),
        TestAction::assert("Object.is(new Array(-0).length, 0)"),
        TestAction::assert("Array(4294967295).length === 4294967295"),
        TestAction::assert("Reflect.construct(Array, [5], function F() {}).length === 5"),
        TestAction::assert("Reflect.construct(Array, ['x'], function F() {}).length === 1"),
        TestAction::assert(indoc! {r#"
            [-1, NaN, Infinity, 1.5, 4294967296].every(length => {
                try {
                    new Array(length);
                } catch (e) {
                    return e instanceof RangeError;
                }
                return false;
            })
        "#}),
    ]);
}

#[test]
fn array_values_simple() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    Array.from([1, 2, 3].values()),
                    [1, 2, 3]
                )
            "#}),
    ]);
}

#[test]
fn array_keys_simple() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    Array.from([1, 2, 3].keys()),
                    [0, 1, 2]
                )
            "#}),
    ]);
}

#[test]
fn array_entries_simple() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    Array.from([1, 2, 3].entries()),
                    [
                        [0, 1],
                        [1, 2],
                        [2, 3]
                    ]
                )
            "#}),
    ]);
}

#[test]
fn array_values_empty() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    Array.from([].values()),
                    []
                )
            "#}),
    ]);
}

#[test]
fn array_values_sparse() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(indoc! {r#"
                var array = Array();
                array[3] = 5;
                arrayEquals(
                    Array.from(array.values()),
                    [undefined, undefined, undefined, 5]
                )
            "#}),
    ]);
}

#[test]
fn array_symbol_iterator() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    Array.from([1, 2, 3][Symbol.iterator]()),
                    [1, 2, 3]
                )
            "#}),
    ]);
}

#[test]
fn array_values_symbol_iterator() {
    run_test_actions([TestAction::assert(indoc! {r#"
                var iterator = [1, 2, 3].values();
                iterator === iterator[Symbol.iterator]();
            "#})]);
}

#[test]
fn array_spread_arrays() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    [1, ...[2, 3]],
                    [1, 2, 3]
                )
            "#}),
    ]);
}

#[test]
fn array_spread_non_iterable() {
    run_test_actions([TestAction::assert_native_error(
        "const array2 = [...5];",
        JsNativeErrorKind::Type,
        "value with type `number` is not iterable",
    )]);
}

#[test]
fn get_relative_start() {
    #[track_caller]
    fn assert(context: &mut Context, arg: Option<&JsValue>, len: u64, expected: u64) {
        const UNDEFINED: &JsValue = &JsValue::undefined();
        let arg = arg.unwrap_or(UNDEFINED);
        assert_eq!(
            Array::get_relative_start(context, arg, len).unwrap(),
            expected
        );
    }
    run_test_actions([TestAction::inspect_context(|ctx| {
        assert(ctx, None, 10, 0);
        assert(ctx, Some(&JsValue::undefined()), 10, 0);
        assert(ctx, Some(&JsValue::new(f64::NEG_INFINITY)), 10, 0);
        assert(ctx, Some(&JsValue::new(f64::INFINITY)), 10, 10);
        assert(ctx, Some(&JsValue::new(-1)), 10, 9);
        assert(ctx, Some(&JsValue::new(1)), 10, 1);
        assert(ctx, Some(&JsValue::new(-11)), 10, 0);
        assert(ctx, Some(&JsValue::new(11)), 10, 10);
        assert(ctx, Some(&JsValue::new(f64::MIN)), 10, 0);
        assert(ctx, Some(&JsValue::new(Number::MIN_SAFE_INTEGER)), 10, 0);
        assert(ctx, Some(&JsValue::new(f64::MAX)), 10, 10);
        // This test is relevant only on 32-bit archs (where usize == u32 thus `len` is u32)
        assert(ctx, Some(&JsValue::new(Number::MAX_SAFE_INTEGER)), 10, 10);
    })]);
}

#[test]
fn get_relative_end() {
    #[track_caller]
    fn assert(context: &mut Context, arg: Option<&JsValue>, len: u64, expected: u64) {
        const UNDEFINED: &JsValue = &JsValue::undefined();
        let arg = arg.unwrap_or(UNDEFINED);
        assert_eq!(
            Array::get_relative_end(context, arg, len).unwrap(),
            expected
        );
    }
    run_test_actions([TestAction::inspect_context(|ctx| {
        assert(ctx, None, 10, 10);
        assert(ctx, Some(&JsValue::undefined()), 10, 10);
        assert(ctx, Some(&JsValue::new(f64::NEG_INFINITY)), 10, 0);
        assert(ctx, Some(&JsValue::new(f64::INFINITY)), 10, 10);
        assert(ctx, Some(&JsValue::new(-1)), 10, 9);
        assert(ctx, Some(&JsValue::new(1)), 10, 1);
        assert(ctx, Some(&JsValue::new(-11)), 10, 0);
        assert(ctx, Some(&JsValue::new(11)), 10, 10);
        assert(ctx, Some(&JsValue::new(f64::MIN)), 10, 0);
        assert(ctx, Some(&JsValue::new(Number::MIN_SAFE_INTEGER)), 10, 0);
        assert(ctx, Some(&JsValue::new(f64::MAX)), 10, 10);
        // This test is relevant only on 32-bit archs (where usize == u32 thus `len` is u32)
        assert(ctx, Some(&JsValue::new(Number::MAX_SAFE_INTEGER)), 10, 10);
    })]);
}

#[test]
fn array_length_truncation_stops_at_the_highest_fixed_index() {
    run_test_actions([
        TestAction::run(
            r#"
            const a = [0, 1, 2, 3, 4, 5];
            Object.defineProperty(a, 1, { configurable: false });
            Object.defineProperty(a, 3, { configurable: false });
            Object.defineProperty(a, 6, {
                configurable: true, get() { throw Error("unexpected read"); }
            });
            a[4294967294] = 7;
            a[4294967295] = 8;
            const changed = Reflect.defineProperty(a, "length", { value: 0, writable: false });
        "#,
        ),
        TestAction::assert("!changed && a.length === 4 && a[2] === 2 && a[3] === 3"),
        TestAction::assert("!(4 in a) && !(5 in a) && !(6 in a) && !(4294967294 in a)"),
        TestAction::assert("a[4294967295] === 8 && !Reflect.set(a, 'length', 5)"),
    ]);
}

#[test]
fn array_length_truncation_preserves_holes_and_named_properties() {
    run_test_actions([
        TestAction::run(
            r#"
            const item = {};
            const a = [item, , "tail", item];
            a.label = 42;
            a.length = 2;
            a.length = 4;
            const b = [0.5, 1.25, 2.75];
            Object.defineProperty(b, "length", { value: 1, writable: false });
        "#,
        ),
        TestAction::assert("a.length === 4 && a.label === 42 && a[0] === item"),
        TestAction::assert("!(1 in a) && !(2 in a) && !(3 in a)"),
        TestAction::assert("b.length === 1 && b[0] === 0.5 && !(1 in b)"),
        TestAction::assert("!Reflect.set(b, 'length', 2)"),
    ]);
}

#[test]
fn array_length_is_not_enumerable() {
    run_test_actions([TestAction::assert(
        "!Object.getOwnPropertyDescriptor([], 'length').enumerable",
    )]);
}

#[test]
fn array_sort_with_a_comparison_that_contradicts_itself_keeps_every_item() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function keepsEveryItem(list, comparison) {
                const sorted = list.sort(comparison);
                return sorted.length === 1000 && new Set(sorted).size === 1000;
            }
            function numbers() {
                return Array.from({ length: 1000 }, (_, index) => index);
            }
            let seed = 1;
            function changing() {
                seed = (seed * 1103515245 + 12345) % 2147483648;
                return (seed % 3) - 1;
            }
        "#}),
        TestAction::assert("keepsEveryItem(numbers(), changing)"),
        TestAction::assert("keepsEveryItem(numbers(), () => Math.random() - 0.5)"),
        TestAction::assert("keepsEveryItem(numbers(), () => -1)"),
        TestAction::assert("keepsEveryItem(numbers(), () => 1)"),
        TestAction::assert("keepsEveryItem(numbers(), () => NaN)"),
        TestAction::assert("keepsEveryItem(Int32Array.from(numbers()), changing)"),
        TestAction::assert("new Set(numbers().toSorted(changing)).size === 1000"),
    ]);
}

#[test]
fn array_sort_with_a_comparison_that_throws_gives_the_error_and_keeps_the_array() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const list = Array.from({ length: 1000 }, (_, index) => (index * 7919) % 1000);
            const before = list.join();
            let calls = 0;
            let thrown;
            try {
                list.sort((a, b) => {
                    calls += 1;
                    if (calls > 700) throw new Error("stop");
                    return a - b;
                });
            } catch (error) {
                thrown = error.message;
            }
        "#}),
        TestAction::assert_eq("thrown", js_str!("stop")),
        TestAction::assert_eq("calls", 701),
        TestAction::assert("list.join() === before"),
    ]);
}

#[test]
fn array_sort_checks_the_comparator_and_length_before_skipping_singletons() {
    run_test_actions([
        TestAction::run(
            r#"
            let reads = 0;
            const singleton = {
                get length() { ++reads; return 1; },
                get 0() { throw Error("unexpected read"); }
            };
        "#,
        ),
        TestAction::assert_native_error(
            "Array.prototype.sort.call(singleton, null)",
            JsNativeErrorKind::Type,
            "The comparison function must be either a function or undefined",
        ),
        TestAction::assert("reads === 0"),
        TestAction::assert("Array.prototype.sort.call(singleton) === singleton && reads === 1"),
        TestAction::assert("Object.freeze([1]).sort()[0] === 1"),
    ]);
}

#[test]
fn array_sort() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run("let arr = ['80', '9', '700', 40, 1, 5, 200];"),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    arr.sort(),
                    [1, 200, 40, 5, "700", "80", "9"]
                )
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    arr.sort((a, b) => a - b),
                    [1, 5, "9", 40, "80", 200, "700"]
                )
            "#}),
    ]);
}

#[test]
fn default_sort_uses_utf16_and_javascript_numeric_string_order() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const inputs = [
                [5, -31, 107, 10, 0, -3, -2147483648, 2147483647, 1],
                [-0, 0, -1e25, Infinity, -Infinity, NaN, 1e21, 1e20, 1e-7, 1e-6, 0.03, 0.3],
                ['z', 'å', '𐐀', '\udc00', '\ud800', '\u0000', '界', '¼', '¯', 'Ā', 'ÿ'],
                [true, 32, '300', 5, 3e16, '5', undefined, null, 5n],
            ];
            return inputs.every(input => {
                const keys = input.map((value, index) => ({ value, index, key: String(value) }));
                keys.sort((left, right) => {
                    const undefinedOrder = Number(left.value === undefined) - Number(right.value === undefined);
                    if (undefinedOrder !== 0) return undefinedOrder;
                    return left.key < right.key ? -1 : left.key > right.key ? 1 : left.index - right.index;
                });
                const copy = input.toSorted();
                const inPlace = input.slice().sort();
                return keys.every(({ value }, index) =>
                    Object.is(value, copy[index]) && Object.is(value, inPlace[index]));
            });
        })()
    "})]);
}

#[test]
fn default_sort_observes_the_first_coercion_before_the_second() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            for (const method of ['sort', 'toSorted']) {
                const events = [];
                const left = {
                    toString() {
                        events.push('left');
                        right.toString = () => { events.push('updated right'); return 'b'; };
                        return 'a';
                    },
                };
                const right = {
                    toString() {
                        events.push('right');
                        left.toString = () => { events.push('updated left'); return 'a'; };
                        return 'b';
                    },
                };
                const result = [right, left][method]();
                if (result[0] !== left || result[1] !== right) return false;
                const trace = events.join();
                if (trace !== 'left,updated right' && trace !== 'right,updated left') return false;

                const symbol = Symbol();
                if ([undefined, symbol][method]()[0] !== symbol) return false;
                try {
                    [symbol, 1][method]();
                    return false;
                } catch (error) {
                    if (!(error instanceof TypeError)) return false;
                }
            }
            return true;
        })()
    "})]);
}

#[test]
fn array_sort_writes_the_sorted_prefix_after_callback_mutation() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const array = [3, 2, 1];
            array.sort((left, right) => {
                if (array.length === 3) array.push(99);
                return left - right;
            });
            if (array.join() !== '1,2,3,99') return false;

            const live = [3, 2, 1];
            let setterCalls = 0;
            let installed = false;
            try {
                live.sort((left, right) => {
                    if (!installed) {
                        installed = true;
                        Object.defineProperty(live, '1', {
                            set(value) {
                                if (live[0] === 1 && value === 2) setterCalls++;
                                Object.defineProperty(live, '2', { value: 99, writable: false });
                            },
                        });
                    }
                    return left - right;
                });
                return false;
            } catch (error) {
                return error instanceof TypeError && setterCalls === 1 && live[0] === 1 && live[2] === 99;
            }
        })()
    "})]);
}

#[test]
fn array_sort_retains_snapshot_values_across_gc_and_receiver_changes() {
    run_test_actions([
        TestAction::assert_context(|context| {
            context
                .register_global_builtin_callable(
                    js_string!("collectDuringSort"),
                    0,
                    crate::NativeFunction::from_fn_ptr(|_, _, _| {
                        boa_gc::force_collect();
                        Ok(JsValue::undefined())
                    }),
                )
                .is_ok()
        }),
        TestAction::assert(indoc! {r"
            (() => {
                const source = [{ key: 2, id: 'a' }, { key: 1, id: 'b' }, { key: 2, id: 'c' }];
                const result = source.sort((left, right) => {
                    source.fill(0);
                    collectDuringSort();
                    return left.key - right.key;
                });
                collectDuringSort();
                return result === source && result.map(item => item.id).join() === 'b,a,c';
            })()
        "}),
    ]);
}

#[test]
fn array_sort_and_to_sorted_preserve_their_distinct_hole_behavior() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const source = [, undefined, 2, , 1];
            let reads = 0;
            Object.setPrototypeOf(source, Object.create(Array.prototype, {
                0: { get() { reads++; return 3; } },
            }));
            const copy = source.toSorted();
            const desc = Object.getOwnPropertyDescriptor(copy, 4);
            if (reads !== 1 || copy.join() !== '1,2,3,,' || !Object.hasOwn(copy, 3) ||
                desc.value !== undefined || !desc.writable || !desc.enumerable || !desc.configurable ||
                Object.hasOwn(source, 0) || Object.hasOwn(source, 3)) return false;

            const sorted = [, undefined, 'b', , 'a'].sort();
            return sorted.join() === 'a,b,,,' && Object.hasOwn(sorted, 2) &&
                !Object.hasOwn(sorted, 3) && !Object.hasOwn(sorted, 4);
        })()
    "})]);
}

#[test]
fn array_sort_reads_the_receiver_after_a_prototype_has_trap() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const array = [, 0, 1];
            const events = [];
            Object.setPrototypeOf(array, new Proxy(Array.prototype, {
                has(target, key) {
                    events.push('has ' + key);
                    if (key === '0') {
                        Object.defineProperty(array, key, {
                            value: 'created by has', writable: true, enumerable: true, configurable: true,
                        });
                        return true;
                    }
                    return Reflect.has(target, key);
                },
                get(target, key, receiver) {
                    events.push('get ' + key);
                    return key === '0' ? 'wrong receiver' : Reflect.get(target, key, receiver);
                },
            }));
            Array.prototype.sort.call(array);
            return array[0] === 0 && array[1] === 1 && array[2] === 'created by has' &&
                events.join() === 'has 0';
        })()
    "})]);
}

#[test]
fn array_sort_packed_reads_preserve_native_limit_error_order() {
    for sort in [Array::sort, Array::to_sorted] {
        let mut context = Context::default();
        let array = Array::create_array_from_list([3, 2, 1].map(JsValue::new), &context);
        context.runtime_limits_mut().set_loop_iteration_limit(1);
        context.set_instruction_budget(0);
        let error = sort(&array.into(), &[], &mut context)
            .expect_err("the instruction budget runs out before the loop limit");
        assert_eq!(
            error.as_engine(),
            Some(&crate::error::EngineError::NoInstructionsRemain)
        );
    }
}

#[test]
fn array_sort_and_to_sorted_keep_the_same_native_comparison_budget() {
    for sort in [Array::sort, Array::to_sorted] {
        let mut context = Context::default();
        let array = Array::create_array_from_list([3, 2, 1].map(JsValue::new), &context);
        let receiver = array.clone().into();

        context.set_instruction_budget(4);
        let error = sort(&receiver, &[], &mut context).expect_err("one comparison must still run");
        assert_eq!(
            error.as_engine(),
            Some(&crate::error::EngineError::NoInstructionsRemain)
        );
        assert_eq!(array.get(0, &mut context).unwrap(), JsValue::new(3));

        context.set_instruction_budget(5);
        let sorted = sort(&receiver, &[], &mut context).expect("three reads and two comparisons");
        assert_eq!(context.instruction_budget_remaining(), Some(0));
        assert_eq!(
            sorted.as_object().unwrap().get(0, &mut context).unwrap(),
            JsValue::new(1)
        );
    }
}

#[test]
fn array_of_neg_zero() {
    run_test_actions([
        TestAction::run("let arr = [-0, -0, -0, -0];"),
        // Assert the parity of all items of the list.
        TestAction::assert("arr.every(x => (1/x) === -Infinity)"),
    ]);
}

#[test]
fn array_prototype_find_edge_cases() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert("[].find(x => x === 1) === undefined"),
        TestAction::assert("[1, 2, 3].find(x => x === 99) === undefined"),
        TestAction::assert("[1, 2, 1].find(x => x === 1) === 1"),
        TestAction::assert(indoc! {r#"
            var obj = { name: "Alice" };
            [obj].find(x => x.name === "Alice") === obj
        "#}),
        TestAction::assert(indoc! {r#"
            var idx = -1;
            [10, 20, 30].find((v, i) => { idx = i; return v === 20; });
            idx === 1
        "#}),
        TestAction::assert(indoc! {r#"
            let arr = [1, , 3];
            arr.find(x => x === undefined) === undefined
        "#}),
    ]);
}

#[test]
fn elements_filled_from_the_end_keep_their_holes_until_filled() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
            function descending(length, stop, value) {
                const a = [];
                for (let i = length - 1; i >= stop; --i) a[i] = value(i);
                return a;
            }
            const holey = descending(6, 2, i => i);
            const full = descending(200, 0, i => i / 2);
            const mixed = descending(5, 1, i => i % 2 ? String(i) : i);
        "#}),
        TestAction::assert("holey.length === 6 && !(0 in holey) && 2 in holey"),
        TestAction::assert("Object.keys(holey).join() === '2,3,4,5'"),
        TestAction::assert("holey.join() === ',,2,3,4,5'"),
        TestAction::assert("holey.indexOf(undefined) === -1 && holey.includes(undefined)"),
        TestAction::assert("full.length === 200 && full.every((v, i) => v === i / 2)"),
        TestAction::assert("mixed.join() === ',1,2,3,4' && Object.keys(mixed).length === 4"),
        TestAction::assert("[...holey].length === 6 && [...holey][0] === undefined"),
    ]);
}

#[test]
fn holes_use_the_prototype_and_observable_property_definitions() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            let log = '';
            const a = [];
            a[4] = 4;
            a[2] = 2;
            Object.defineProperty(Array.prototype, 1, {
                get() { log += 'get,'; return 'inherited'; },
                set(value) { log += 'set ' + value; },
                configurable: true,
            });
            const inherited = a[1];
            a[1] = 'ignored';
            const own = Object.hasOwn(a, 1);
            delete Array.prototype[1];
            a[1] = 1;
            a.length = 3;
            const shortened = JSON.stringify(a) + a.length;
            a[4] = 4;
            Object.defineProperty(a, 2, { writable: false });
            a[2] = 'ignored';
            const readonly = a[2];

            const fixed = [];
            fixed[3] = 3;
            Object.preventExtensions(fixed);
            fixed[1] = 1;
            fixed[3] = 'replaced';

            const removed = [0, 1, 2, 3, 4];
            delete removed[1];
            delete removed[4];
            delete removed[3];
        "#}),
        TestAction::assert("inherited === 'inherited' && !own"),
        TestAction::assert("log === 'get,set ignored'"),
        TestAction::assert("shortened === '[null,1,2]3'"),
        TestAction::assert("readonly === 2 && a.length === 5 && !(0 in a) && !(3 in a)"),
        TestAction::assert("!(1 in fixed) && fixed[3] === 'replaced'"),
        TestAction::assert("removed.length === 5 && Object.keys(removed).join() === '0,2'"),
    ]);
}

#[test]
fn number_keys_match_their_string_keys() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const numbers = [
                0.5 + 0.5, -0, 1.5, -1, NaN, Infinity, 1e21,
                4294967294, 4294967295, 4294967296, 2147483648,
            ];
            function roundTrip(target, key) {
                target[key] = 'value';
                const found = target[String(key)] === 'value' && key in target;
                const index = Array.isArray(target) && target.length;
                delete target[String(key)];
                return found && !(key in target) && target[key] === undefined ? index : 'wrong';
            }
            const lengths = numbers.map(key => roundTrip([], key)).join();
            const objects = numbers.map(key => roundTrip({}, key)).join();
        "#}),
        TestAction::assert("lengths === '2,1,0,0,0,0,0,4294967295,0,0,2147483649'"),
        TestAction::assert("objects === numbers.map(() => false).join()"),
        TestAction::assert("[7, 8][0.5 + 0.5] === 8 && [7, 8][-0] === 7"),
        TestAction::assert("[7, 8][0.5] === undefined && 'ab'[0.5 + 0.5] === 'b'"),
    ]);
}

/// The `map` and `filter` methods build their result in one step when nothing can observe
/// it. Every case
/// reports what it saw. The expected text is what other engines print for the same script.
#[test]
fn callback_methods_keep_the_observable_steps_of_the_specification() {
    const SCRIPT: &str = r#"(function () {
  var out = [];
  function t(name, f) {
    try { out.push(name + ":" + JSON.stringify(f())); }
    catch (e) { out.push(name + ":throws " + e.name); }
  }
  t("map-basic", function () { return [1, 2, 3].map(function (x, i, a) { return x * 2 + i + a.length; }); });
  t("map-thisArg", function () { return [1, 2].map(function () { return this.k; }, { k: "t" }); });
  t("map-types", function () { return [1, 2.5, "s", null, undefined, -0, NaN, {}, [1]].map(function (x) { return x; }); });
  t("map-minus-zero", function () { return Object.is([0].map(function () { return -0; })[0], -0); });
  t("map-holes", function () { var r = [1, , 3].map(function (x) { return x + 1; }); return [r, r.length, 1 in r]; });
  t("map-trailing-holes", function () { var a = [1, 2]; a.length = 4; var r = a.map(function (x) { return x; }); return [r.length, 2 in r]; });
  t("map-hole-first", function () { var r = [, 2, 3].map(function (x) { return x; }); return [r.length, 0 in r, r[1], r[2]]; });
  t("map-empty", function () { var r = [].map(function () { return 1; }); return [r, r.length]; });
  t("map-shrinks", function () { var a = [1, 2, 3, 4]; var seen = []; var r = a.map(function (x, i) { if (i === 0) a.length = 2; seen.push(x); return x; }); return [seen, r.length, r]; });
  t("map-grows", function () { var a = [1, 2]; var r = a.map(function (x, i) { if (i === 0) a.push(9); return x; }); return [r, a.length]; });
  t("map-deletes", function () { var a = [1, 2, 3]; var r = a.map(function (x, i) { delete a[2]; return x; }); return [r.length, 2 in r]; });
  t("map-proto-element", function () { Array.prototype[1] = "p"; try { var a = [1, , 3]; return a.map(function (x) { return x; }); } finally { delete Array.prototype[1]; } });
  t("map-throws", function () { [1, 2].map(function (x) { if (x === 2) throw new RangeError("x"); return x; }); });
  t("map-not-callable", function () { [1].map(1); });
  t("map-subclass", function () { class A extends Array {} var a = new A(); a.push(1, 2); var r = a.map(function (x) { return x; }); return [r instanceof A, r.length]; });
  t("map-species-undefined", function () {
    class A extends Array { static get [Symbol.species]() { return undefined; } }
    var a = new A(); a.push(1); var r = a.map(function (x) { return x; }); return [r instanceof A, Array.isArray(r)];
  });
  t("map-constructor-replaced", function () {
    var a = [1, 2]; var calls = 0;
    a.constructor = function (n) { calls++; return { length: 0, tag: "custom" + n }; };
    a.constructor[Symbol.species] = a.constructor;
    var r = a.map(function (x) { return x; }); return [calls, r.tag, r[0], r[1]];
  });
  t("map-proto-constructor-replaced", function () {
    var saved = Array.prototype.constructor; var calls = 0;
    Array.prototype.constructor = { [Symbol.species]: function (n) { calls++; return ["species", n]; } };
    try { var r = [1, 2].map(function (x) { return x; }); return [calls, r]; } finally { Array.prototype.constructor = saved; }
  });
  t("map-species-getter-replaced", function () {
    var d = Object.getOwnPropertyDescriptor(Array, Symbol.species); var calls = 0;
    Object.defineProperty(Array, Symbol.species, { configurable: true, get: function () { calls++; return Array; } });
    try { var r = [1, 2].map(function (x) { return x; }); return [calls, r]; } finally { Object.defineProperty(Array, Symbol.species, d); }
  });
  t("map-species-deleted", function () {
    var d = Object.getOwnPropertyDescriptor(Array, Symbol.species);
    delete Array[Symbol.species];
    try { return [1, 2].map(function (x) { return x; }); } finally { Object.defineProperty(Array, Symbol.species, d); }
  });
  t("map-species-changed-by-callback", function () {
    var d = Object.getOwnPropertyDescriptor(Array, Symbol.species); var calls = 0;
    try { var r = [1, 2, 3].map(function (x) { Object.defineProperty(Array, Symbol.species, { configurable: true, get: function () { calls++; return Array; } }); return x; }); return [calls, r]; } finally { Object.defineProperty(Array, Symbol.species, d); }
  });
  t("map-array-like", function () { return Array.prototype.map.call({ length: 2, 0: "a", 1: "b" }, function (x) { return x + x; }); });
  t("map-string", function () { return Array.prototype.map.call("ab", function (x) { return x + x; }); });
  t("map-result-extensible", function () { var r = [1].map(function (x) { return x; }); r.push(2); r[5] = 1; return [r.length, Object.isExtensible(r), Object.getOwnPropertyDescriptor(r, "length").writable]; });
  t("map-nested", function () { return [[1, 2], [3]].map(function (r) { return r.map(function (x) { return x + 1; }); }); });
  t("map-reentrant-species", function () {
    var seen = [];
    var a = [1, 2];
    a.map(function (x, i) { seen.push([1, 2].map(function (y) { return y * x; })); return x; });
    return seen;
  });
  t("filter-basic", function () { return [1, 2, 3, 4].filter(function (x, i) { return x % 2 === 0 || i === 0; }); });
  t("filter-holes", function () { var r = [1, , 3, , 5].filter(function () { return true; }); return [r, r.length]; });
  t("filter-none", function () { var r = [1, 2].filter(function () { return false; }); return [r, r.length]; });
  t("filter-thisArg", function () { return [1, 2].filter(function () { return this.k; }, { k: true }); });
  t("filter-shrinks", function () { var a = [1, 2, 3, 4]; return a.filter(function (x, i) { if (i === 0) a.length = 2; return true; }); });
  t("filter-subclass", function () { class A extends Array {} var a = new A(); a.push(1, 2, 3); var r = a.filter(function (x) { return x > 1; }); return [r instanceof A, r.length]; });
  t("filter-species-calls", function () {
    var a = [1, 2]; var seen = []; a.constructor = function (n) { seen.push(n); return []; }; a.constructor[Symbol.species] = a.constructor;
    a.filter(function () { return true; }); return seen;
  });
  t("filter-throws", function () { [1].filter(function () { throw new TypeError("x"); }); });
  t("filter-values-identity", function () { var o = {}; var r = [o, 1].filter(function () { return true; }); return r[0] === o; });
  t("forEach-sum", function () { var s = 0; [1, 2, 3].forEach(function (x) { s += x; }); return s; });
  t("forEach-holes", function () { var n = 0; [1, , 3].forEach(function () { n++; }); return n; });
  t("forEach-mutating", function () { var a = [1, 2, 3]; var seen = []; a.forEach(function (x, i) { seen.push(x); if (i === 0) { a[1] = "m"; a.push(4); } }); return seen; });
  t("forEach-getter-element", function () { var a = [1, 2]; var c = 0; Object.defineProperty(a, 1, { get: function () { c++; return "g"; } }); var seen = []; a.forEach(function (x) { seen.push(x); }); return [seen, c]; });
  t("forEach-proxy", function () { var seen = []; var p = new Proxy([1, 2], { get: function (t, k, r) { seen.push(String(k)); return Reflect.get(t, k, r); } }); Array.prototype.forEach.call(p, function () {}); return seen; });
  t("reduce-basic", function () { return [1, 2, 3].reduce(function (a, b) { return a + b; }); });
  t("reduce-init-holes", function () { return [, 1, , 2].reduce(function (a, b) { return a + b; }, 10); });
  t("some-every-find", function () { var a = [1, 2, 3]; return [a.some(function (x) { return x > 2; }), a.every(function (x) { return x > 1; }), a.find(function (x) { return x > 1; }), a.findIndex(function (x) { return x > 5; })]; });
  return out.join("\n");
})()"#;
    const EXPECTED: &str = r#"map-basic:[5,8,11]
map-thisArg:["t","t"]
map-types:[1,2.5,"s",null,null,0,null,{},[1]]
map-minus-zero:true
map-holes:[[2,null,4],3,false]
map-trailing-holes:[4,false]
map-hole-first:[3,false,2,3]
map-empty:[[],0]
map-shrinks:[[1,2],4,[1,2,null,null]]
map-grows:[[1,2],3]
map-deletes:[3,false]
map-proto-element:[1,"p",3]
map-throws:throws RangeError
map-not-callable:throws TypeError
map-subclass:[true,2]
map-species-undefined:[false,true]
map-constructor-replaced:[1,"custom2",1,2]
map-proto-constructor-replaced:[1,[1,2]]
map-species-getter-replaced:[1,[1,2]]
map-species-deleted:[1,2]
map-species-changed-by-callback:[0,[1,2,3]]
map-array-like:["aa","bb"]
map-string:["aa","bb"]
map-result-extensible:[6,true,true]
map-nested:[[2,3],[4]]
map-reentrant-species:[[1,2],[2,4]]
filter-basic:[1,2,4]
filter-holes:[[1,3,5],3]
filter-none:[[],0]
filter-thisArg:[1,2]
filter-shrinks:[1,2]
filter-subclass:[true,2]
filter-species-calls:[0]
filter-throws:throws TypeError
filter-values-identity:true
forEach-sum:6
forEach-holes:2
forEach-mutating:[1,"m",3]
forEach-getter-element:[[1,"g"],1]
forEach-proxy:["length","0","1"]
reduce-basic:6
reduce-init-holes:13
some-every-find:[true,false,2,-1]"#;
    run_test_actions([TestAction::assert_eq(SCRIPT, js_string!(EXPECTED))]);
}

#[test]
fn a_plain_array_builds_the_result_of_map_and_filter_without_species_lookups() {
    run_test_actions([
        TestAction::run("var m = [1, 2, 3].map(x => x * 2); var f = [1, 2, 3].filter(x => x > 1);"),
        TestAction::assert_context(|context| context.vm.pristine_species_results.get() == 2),
        TestAction::run(
            "Object.defineProperty(Array, Symbol.species, { configurable: true, get() { return Array; } });
             [1].map(x => x); [1].filter(x => x);",
        ),
        TestAction::assert_context(|context| context.vm.pristine_species_results.get() == 2),
    ]);
}

#[test]
fn pristine_species_checks_the_current_constructor_and_getter() {
    run_test_actions([
        TestAction::run(indoc! {r"
            const constructorDescriptor = Object.getOwnPropertyDescriptor(Array.prototype, 'constructor');
            const speciesDescriptor = Object.getOwnPropertyDescriptor(Array, Symbol.species);
            let constructorReads = 0;
            Object.defineProperty(Array.prototype, 'constructor', {
                configurable: true,
                get() { constructorReads++; return Array; },
            });
            [1].map(value => value);
            [1].filter(() => true);
            Object.defineProperty(Array.prototype, 'constructor', constructorDescriptor);
        "}),
        TestAction::assert("constructorReads === 2"),
        TestAction::assert_context(|context| context.vm.pristine_species_results.get() == 0),
        TestAction::run(indoc! {r"
            delete Array[Symbol.species];
            function setSpecies() { throw new Error('species setter'); }
            Object.defineProperty(Array, Symbol.species, { configurable: true, set: setSpecies });
            [1].map(value => value);
            [1].filter(() => true);
        "}),
        TestAction::assert_context(|context| context.vm.pristine_species_results.get() == 0),
        TestAction::run(indoc! {r"
            Object.defineProperty(Array, Symbol.species, { get: speciesDescriptor.get });
            [1].map(value => value);
            [1].filter(() => true);
        "}),
        TestAction::assert_context(|context| context.vm.pristine_species_results.get() == 2),
    ]);
}

#[test]
fn map_keeps_its_prefix_and_reads_inherited_elements_after_a_late_hole() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const source = Array.from({ length: 1024 }, (_, index) => index);
            const prototypeLength = Array.prototype.length;
            let inheritedReads = 0;
            try {
                const result = source.map((value, index) => {
                    if (index === 0) {
                        delete source[1019];
                        delete source[1020];
                        Object.defineProperty(Array.prototype, '1020', {
                            configurable: true,
                            get() { inheritedReads++; return 7; },
                        });
                    }
                    return value * 2;
                });
                const inheritedResult = Object.getOwnPropertyDescriptor(result, '1020');
                return result.length === 1024 && result[1018] === 2036 &&
                    !Object.hasOwn(result, 1019) && inheritedReads === 1 &&
                    inheritedResult.value === 14 && inheritedResult.writable &&
                    inheritedResult.enumerable && inheritedResult.configurable && result[1023] === 2046;
            } finally {
                delete Array.prototype[1020];
                Array.prototype.length = prototypeLength;
            }
        })()
    "})]);
}

#[test]
fn map_transfers_mixed_values_and_preserves_trailing_holes() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const marker = Symbol();
            const object = {};
            const source = [0, 1, 2, 3, 4, 5, , ,];
            const values = [1, marker, object, 3n, undefined, null];
            const result = source.map(index => values[index]);
            return result.length === 8 && Object.hasOwn(result, 4) &&
                !Object.hasOwn(result, 6) && !Object.hasOwn(result, 7) &&
                values.every((value, index) => Object.is(value, result[index]));
        })()
    "})]);
}

#[test]
fn map_preserves_numeric_prefix_values_when_the_result_has_holes() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const source = [1, -0, NaN, 2 ** 32, , Infinity];
            const result = source.map(value => value);
            return result.length === 6 && result[0] === 1 && Object.is(result[1], -0) &&
                Number.isNaN(result[2]) && result[3] === 2 ** 32 &&
                !Object.hasOwn(result, 4) && result[5] === Infinity;
        })()
    "})]);
}

#[test]
fn array_iterator_observes_live_length_and_advances_before_element_getters() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const source = [11, , 33];
            const entries = source.entries();
            let nested;
            const parent = Object.create(Array.prototype);
            Object.defineProperty(parent, '1', {
                get() { nested = entries.next(); return 22; },
            });
            Object.setPrototypeOf(source, parent);
            if (entries.next().value.join() !== '0,11' || entries.next().value.join() !== '1,22' ||
                nested.done || nested.value.join() !== '2,33' || !entries.next().done) {
                return false;
            }

            const throwing = [1, 2];
            Object.defineProperty(throwing, '0', { get() { throw 42; } });
            const values = throwing.values();
            try {
                values.next();
                return false;
            } catch (error) {
                if (error !== 42 || values.next().value !== 2) return false;
            }

            const resizing = [0];
            const keys = resizing.keys();
            resizing.length = 2 ** 32 - 1;
            if (keys.next().value !== 0 || keys.next().value !== 1) return false;
            resizing.length = 0;
            if (!keys.next().done) return false;
            resizing.push('later');
            return keys.next().done;
        })()
    "})]);
}

#[test]
fn array_iterator_keeps_yielded_objects_live_across_gc_and_reentry() {
    run_test_actions([
        TestAction::assert_context(|context| {
            context
                .register_global_builtin_callable(
                    js_string!("collectForIteratorTest"),
                    0,
                    crate::NativeFunction::from_fn_ptr(|_, _, _| {
                        boa_gc::force_collect();
                        Ok(JsValue::undefined())
                    }),
                )
                .is_ok()
        }),
        TestAction::assert(indoc! {r"
            (() => {
                const source = [{ label: 'first' }, , { label: 'nested' }];
                const entries = source.entries();
                let nested;
                const parent = Object.create(Array.prototype);
                Object.defineProperty(parent, '1', {
                    get() {
                        collectForIteratorTest();
                        nested = entries.next();
                        source[2] = null;
                        collectForIteratorTest();
                        return { label: 'getter' };
                    },
                });
                Object.setPrototypeOf(source, parent);
                const first = entries.next();
                source[0] = null;
                const second = entries.next();
                collectForIteratorTest();
                return first.value[0] === 0 && first.value[1].label === 'first' &&
                    second.value[0] === 1 && second.value[1].label === 'getter' &&
                    nested.value[0] === 2 && nested.value[1].label === 'nested' &&
                    entries.next().done;
            })()
        "}),
    ]);
}

#[test]
fn array_iterator_getters_can_advance_the_same_iterator() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            let nestedKey, nestedEntry;
            const keys = Array.prototype.keys.call({
                get length() {
                    if (nestedKey === undefined) {
                        nestedKey = null;
                        nestedKey = keys.next().value;
                    }
                    return 2;
                }
            });
            const entries = Array.prototype.entries.call({
                length: 2,
                get 0() { nestedEntry = entries.next().value; return "first"; },
                1: "second"
            });
        "#}),
        TestAction::assert_eq("keys.next().value", 0),
        TestAction::assert_eq("nestedKey", 0),
        TestAction::assert_eq("keys.next().value", 1),
        TestAction::assert_eq("entries.next().value.join()", js_str!("0,first")),
        TestAction::assert_eq("nestedEntry.join()", js_str!("1,second")),
        TestAction::assert("entries.next().done"),
    ]);
}

#[test]
fn typed_array_iterator_checks_live_bounds_without_advancing_on_error() {
    run_test_actions([TestAction::assert(indoc! {r"
        (() => {
            const buffer = new ArrayBuffer(4, { maxByteLength: 8 });
            const view = new Uint8Array(buffer, 0, 4);
            const entries = view.entries();
            view.set([10, 20, 30, 40]);
            if (entries.next().value.join() !== '0,10') return false;

            buffer.resize(2);
            try {
                entries.next();
                return false;
            } catch (error) {
                if (!(error instanceof TypeError)) return false;
            }
            buffer.resize(4);
            if (entries.next().value.join() !== '1,20') return false;
            buffer.transfer();
            try {
                entries.next();
                return false;
            } catch (error) {
                if (!(error instanceof TypeError)) return false;
            }

            const trackingBuffer = new ArrayBuffer(1, { maxByteLength: 4 });
            const keys = new Uint8Array(trackingBuffer).keys();
            if (keys.next().value !== 0) return false;
            trackingBuffer.resize(3);
            if (keys.next().value !== 1) return false;
            trackingBuffer.resize(0);
            if (!keys.next().done) return false;
            trackingBuffer.resize(3);
            return keys.next().done;
        })()
    "})]);
}

#[test]
fn packed_search_compares_numbers_without_coercing_the_needle() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const ints = [0, 1, 2147483647, -2147483648];
            const floats = [1.5, -0, NaN, Infinity, NaN];
        "#}),
        TestAction::assert_eq("ints.indexOf(-0)", 0),
        TestAction::assert_eq("ints.lastIndexOf(-0)", 0),
        TestAction::assert("ints.includes(-0)"),
        TestAction::assert("!ints.includes(1.5) && !ints.includes('1') && !ints.includes(1n)"),
        TestAction::assert_eq("ints.indexOf(Infinity)", -1),
        TestAction::assert_eq("ints.lastIndexOf(-2147483649)", -1),
        TestAction::assert_eq("floats.indexOf(0)", 1),
        TestAction::assert_eq("floats.lastIndexOf(Infinity)", 3),
        TestAction::assert("floats.includes(NaN, 3)"),
        TestAction::assert_eq("floats.lastIndexOf(NaN)", -1),
        TestAction::assert_eq("floats.indexOf(NaN)", -1),
    ]);
}

#[test]
fn last_index_of_resumes_at_the_first_observable_lookup() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const last = Array.prototype.lastIndexOf;
            const events = [];
            const proxy = new Proxy([1, , 3], {
                has(target, key) { events.push("has " + key); return key in target; },
                get(target, key) { events.push("get " + key); return target[key]; }
            });
            const inherited = Object.create({ 2: "prototype" });
            Object.assign(inherited, { 0: "a", 1: "b", length: 3 });
            const getter = {
                length: 4, 0: 0, 1: 1, 3: 3,
                get 2() { this[1] = 42; return 2; }
            };
            const changed = [1, 2, 3];
            const from = { valueOf() { changed.pop(); return 2; } };
            const many = Array(2050).fill(0);
            many[1] = many[1025] = 1;
        "#}),
        TestAction::assert_eq("last.call(proxy, 1)", 0),
        TestAction::assert_eq(
            "events.join()",
            js_str!("get length,has 2,get 2,has 1,has 0,get 0"),
        ),
        TestAction::assert_eq("last.call(inherited, 'prototype')", 2),
        TestAction::assert_eq("last.call(getter, 42)", 1),
        TestAction::assert_eq("changed.lastIndexOf(3, from)", -1),
        TestAction::assert_eq("[1, , 3].lastIndexOf(undefined)", -1),
        TestAction::assert_eq("many.lastIndexOf(1)", 1025),
        TestAction::assert_eq("many.lastIndexOf(1, 1024)", 1),
        TestAction::assert_eq("many.lastIndexOf(2)", -1),
    ]);
}

#[test]
fn splice_and_unshift_move_the_tail_of_dense_arrays() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
            const edit = (array) => {
                const removed = [array.splice(1, 0, 7, 8, 9), array.splice(4, 2), array.splice(0, 1, 5)];
                array.unshift(1, 2);
                array.splice(-1, 0, 6);
                return { array, removed };
            };
            const integers = edit([10, 20, 30, 40]);
            const doubles = edit([10.5, 20.5, 30.5, 40.5]);
            const strings = edit(["a", "b", "c", "d"]);
        "#}),
        TestAction::assert("arrayEquals(integers.array, [1, 2, 5, 7, 8, 9, 6, 40])"),
        TestAction::assert("arrayEquals(doubles.array, [1, 2, 5, 7, 8, 9, 6, 40.5])"),
        TestAction::assert("arrayEquals(strings.array, [1, 2, 5, 7, 8, 9, 6, 'd'])"),
        TestAction::assert("arrayEquals(integers.removed[1], [20, 30])"),
        TestAction::assert("arrayEquals(strings.removed[2], ['a'])"),
        // An element of another type widens the storage after the move.
        TestAction::run("const wide = [1, 2, 3]; wide.splice(1, 0, 'x'); wide.unshift(0.5);"),
        TestAction::assert("arrayEquals(wide, [0.5, 1, 'x', 2, 3])"),
        // More new elements than elements that move.
        TestAction::run("const short = [1, 2]; short.splice(1, 0, 3, 4, 5, 6);"),
        TestAction::assert("arrayEquals(short, [1, 3, 4, 5, 6, 2])"),
        TestAction::run(
            "const objects = [{ id: 0 }, { id: 1 }, { id: 2 }]; for (let i = 0; i < 100; i++) objects.splice(1, 0, { id: 'n' + i });",
        ),
        TestAction::assert(
            "objects.length === 103 && objects[1].id === 'n99' && objects[100].id === 'n0' && objects[102].id === 2",
        ),
    ]);
}

#[test]
fn splice_and_unshift_respect_arrays_that_cannot_change() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const attempt = (array, change) => {
                try { change(array); return "changed"; } catch (error) { return error.name + ":" + array.join(); }
            };
            const insert = (array) => array.splice(1, 0, 9);
            const prepend = (array) => array.unshift(9);
            const frozen = [insert, prepend].map((f) => attempt(Object.freeze([1, 2]), f)).join("|");
            const fixed = [insert, prepend].map((f) => attempt(Object.preventExtensions([1, 2]), f)).join("|");
            const readonly = Object.defineProperty([1, 2], "length", { writable: false });
            const locked = attempt(readonly, insert);
        "#}),
        TestAction::assert_eq("frozen", js_str!("TypeError:1,2|TypeError:1,2")),
        TestAction::assert_eq("fixed", js_str!("TypeError:1,2|TypeError:1,2")),
        TestAction::assert_eq("locked", js_str!("TypeError:1,2")),
        // Holes stay holes.
        TestAction::run("const holey = [1, , 3]; holey.splice(0, 0, 0); holey.unshift(-1);"),
        TestAction::assert("holey.length === 5 && !(3 in holey) && holey[4] === 3"),
    ]);
}

#[test]
fn growing_dense_arrays_observe_inherited_indexed_properties() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            // A setter can stop an edit even if it consumes the value normally.
            const empty = [];
            let calls = 0;
            let error;
            Object.defineProperty(Array.prototype, "0", {
                configurable: true,
                set(value) {
                    if (this === empty && value === "new") ++calls;
                    Object.freeze(this);
                }
            });
            try { empty.unshift("new"); } catch (e) { error = e; }
            finally { delete Array.prototype[0]; }
        "#}),
        TestAction::assert("calls === 1 && error instanceof TypeError"),
        TestAction::assert("empty.length === 0 && !Object.hasOwn(empty, 0)"),
        TestAction::run(indoc! {r#"
            const array = [10, 20];
            let moved;
            Object.defineProperty(Object.prototype, "2", {
                configurable: true,
                set(value) { if (this === array) moved = value; }
            });
            try { array.splice(1, 0, 15); } finally { delete Object.prototype[2]; }
        "#}),
        TestAction::assert(
            "moved === 20 && array.length === 3 && array[1] === 15 && !(2 in array)",
        ),
        TestAction::run(indoc! {r#"
            const values = [1, 2, 3];
            let failed = false;
            Object.defineProperty(Array.prototype, "3", { configurable: true, value: 4 });
            try { values.unshift(8, 9); } catch (e) { failed = e instanceof TypeError; }
            finally { delete Array.prototype[3]; }
        "#}),
        // Writes proceed from right to left. Index 4 is set before index 3 throws.
        TestAction::assert("failed && values.length === 5 && values.join() === '1,2,3,,3'"),
    ]);
}

#[test]
fn dense_tail_moves_respect_native_limits_before_mutation() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(3);
        }),
        TestAction::assert_runtime_limit_error(
            "[1, 2, 3, 4].unshift(0)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "[1, 2, 3, 4].splice(0, 0, 0)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "[1, 2, 3, 4].splice(0, 1)",
            RuntimeLimitError::LoopIteration,
        ),
    ]);
    let mut context = Context::default();
    let array = Array::create_array_from_list((0..1024).map(JsValue::new), &context);
    context.set_instruction_budget(0);
    let error = Array::unshift(&array.clone().into(), &[JsValue::new(9)], &mut context)
        .expect_err("the move must charge the native work before changing the array");
    assert_eq!(
        error.as_engine(),
        Some(&crate::error::EngineError::NoInstructionsRemain)
    );
    assert_eq!(array.get(0, &mut context).unwrap(), JsValue::new(0));
    assert_eq!(array.length_of_array_like(&mut context).unwrap(), 1024);
}

#[test]
fn splice_copies_holes_and_observes_species_before_reading_or_moving() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const a = [1, , 3, 4];
            const removed = a.splice(0, 3);
            const src = [10, 20, 30];
            let log = "";
            Object.defineProperty(Array, Symbol.species, {
                configurable: true,
                get() {
                    log += "get ";
                    return function Result(n) {
                        log += "make(" + n + ") ";
                        src[1] = 42;
                        Object.defineProperty(Array.prototype, "3", {
                            set(value) { log += "set(" + value + ")"; },
                            configurable: true,
                        });
                    };
                },
            });
            let result;
            try { result = src.splice(1, 1, 8, 9); } finally { delete Array.prototype[3]; }
        "#}),
        TestAction::assert(
            "removed.length === 3 && removed[0] === 1 && !(1 in removed) && removed[2] === 3",
        ),
        TestAction::assert("a.length === 1 && a[0] === 4"),
        TestAction::assert("log === 'get make(1) set(30)'"),
        TestAction::assert("result[0] === 42 && result.length === 1 && !Array.isArray(result)"),
        TestAction::assert("src.join() === '10,8,9,'"),
        TestAction::run("const emptyResult = src.splice(0, 0); delete Array.prototype[3];"),
        TestAction::assert("log.endsWith('get make(0) ') && !Array.isArray(emptyResult)"),
    ]);
}
