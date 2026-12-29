use boa_macros::js_str;
use indoc::indoc;

use crate::{
    JsNativeErrorKind, JsValue, TestAction, error::RuntimeLimitError, js_string, run_test_actions,
};

#[test]
fn json_sanity() {
    run_test_actions([
        TestAction::assert_eq(r#"JSON.parse('{"aaa":"bbb"}').aaa"#, js_str!("bbb")),
        TestAction::assert_eq(
            r#"JSON.stringify({aaa: 'bbb'})"#,
            js_string!(r#"{"aaa":"bbb"}"#),
        ),
    ]);
}

#[test]
fn embedding_json_parser_ignores_author_globals() {
    let mut ctx = crate::Context::default();
    ctx.eval(crate::Source::from_bytes(
        "JSON.parse = () => { throw new Error('author parser'); }; globalThis.JSON = null;",
    ))
    .unwrap();
    let value = ctx
        .parse_json(r#"{"answer":42,"__proto__":{"safe":true}}"#)
        .unwrap();
    ctx.register_global_property(
        js_string!("parsed"),
        value,
        crate::property::Attribute::all(),
    )
    .unwrap();
    assert_eq!(
        ctx.eval(crate::Source::from_bytes(
            "parsed.answer === 42 && Object.hasOwn(parsed, '__proto__') && Object.getPrototypeOf(parsed) === Object.prototype",
        ))
        .unwrap(),
        JsValue::from(true),
    );
    assert!(
        ctx.parse_json("{invalid}")
            .unwrap_err()
            .as_native()
            .is_some_and(|error| { matches!(error.kind(), JsNativeErrorKind::Syntax) })
    );
}

#[test]
fn embedding_json_parser_enforces_execution_limits() {
    let mut ctx = crate::Context::default();
    ctx.set_instruction_budget(0);
    assert!(ctx.parse_json("{\"answer\":42}").is_err());
    ctx.clear_instruction_budget();
    assert!(ctx.parse_json("{\"answer\":42}").is_ok());
}

#[test]
fn json_stringify_remove_undefined_values_from_objects() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({ aaa: undefined, bbb: 'ccc' })"#,
        js_string!(r#"{"bbb":"ccc"}"#),
    )]);
}

#[test]
fn json_stringify_remove_function_values_from_objects() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({ aaa: () => {}, bbb: 'ccc' })"#,
        js_string!(r#"{"bbb":"ccc"}"#),
    )]);
}

#[test]
fn json_stringify_remove_symbols_from_objects() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({ aaa: Symbol(), bbb: 'ccc' })"#,
        js_string!(r#"{"bbb":"ccc"}"#),
    )]);
}

#[test]
fn json_stringify_replacer_array_strings() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({aaa: 'bbb', bbb: 'ccc', ccc: 'ddd'}, ['aaa', 'bbb'])"#,
        js_string!(r#"{"aaa":"bbb","bbb":"ccc"}"#),
    )]);
}

#[test]
fn json_stringify_replacer_array_numbers() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({ 0: 'aaa', 1: 'bbb', 2: 'ccc'}, [1, 2])"#,
        js_string!(r#"{"1":"bbb","2":"ccc"}"#),
    )]);
}

#[test]
fn json_stringify_replacer_function() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            JSON.stringify({ aaa: 1, bbb: 2}, (key, value) => {
                if (key === 'aaa') {
                    return undefined;
                }

                return value;
            })
        "#},
        js_string!(r#"{"bbb":2}"#),
    )]);
}

#[test]
fn json_stringify_arrays() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify(['a', 'b'])",
        js_string!(r#"["a","b"]"#),
    )]);
}

#[test]
fn json_stringify_rejects_hostile_sparse_length_before_large_allocation() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(0);
        }),
        TestAction::assert_runtime_limit_error(
            "const array = []; array.length = 0xffff_ffff; JSON.stringify(array)",
            RuntimeLimitError::LoopIteration,
        ),
    ]);
}

#[test]
fn json_stringify_object_array() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify([{a: 'b'}, {b: 'c'}])",
        js_string!(r#"[{"a":"b"},{"b":"c"}]"#),
    )]);
}

#[test]
fn json_stringify_streams_deep_nested_values() {
    run_test_actions([
        TestAction::run("let value = 'éĀ'; for (let i = 0; i < 1000; ++i) value = { x: [value] };"),
        TestAction::assert(
            r#"JSON.stringify(value) === '{"x":['.repeat(1000) + '"éĀ"' + ']}'.repeat(1000)"#,
        ),
    ]);
}

#[test]
fn json_stringify_escapes_unpaired_surrogates_and_preserves_pairs_at_chunk_edges() {
    let quote_boundary = crate::vm::NATIVE_WORK_CHUNK / 8;
    run_test_actions([
        TestAction::run(format!(
            r#"const prefix = 'Ā'.repeat({}); const text = prefix + '🍎\uD800x\uDC00';"#,
            quote_boundary - 1
        )),
        TestAction::assert(r#"JSON.stringify(text) === '"' + prefix + '🍎\\ud800x\\udc00"'"#),
        TestAction::assert(
            r#"JSON.stringify('\x00\x1f\b\t\n\f\r"\\é') === '"\\u0000\\u001f\\b\\t\\n\\f\\r\\"\\\\é"'"#,
        ),
    ]);
}

#[test]
fn json_stringify_repeats_the_first_ten_code_units_of_the_gap() {
    run_test_actions([
        TestAction::run(r#"const gap = '123456789\uD83D'; const value = {a: [1]};"#),
        TestAction::assert(
            r#"JSON.stringify(value, null, gap + '\uDE00')
                === '{\n' + gap + '"a": [\n' + gap.repeat(2) + '1\n' + gap + ']\n}'"#,
        ),
    ]);
}

#[test]
fn json_stringify_prepares_values_in_property_order_and_skips_omitted_members() {
    run_test_actions([
        TestAction::run(
            r#"
            const calls = [];
            const target = {
                get a() {
                    calls.push("get a");
                    this.b = "changed";
                    return [{ toJSON(key) { calls.push("toJSON " + key); return 4; } }];
                },
                b: "old",
                c: 3,
                d: 5,
            };
            const result = JSON.stringify(target, function(key, value) {
                calls.push("replacer " + key);
                if (key === "c") return undefined;
                return value;
            }, 2);
            "#,
        ),
        TestAction::assert(
            r#"result === '{\n  "a": [\n    4\n  ],\n  "b": "changed",\n  "d": 5\n}'"#,
        ),
        TestAction::assert_eq(
            "calls.join(',')",
            js_string!(
                "replacer ,get a,replacer a,toJSON 0,replacer 0,replacer b,replacer c,replacer d"
            ),
        ),
    ]);
}

#[test]
fn json_stringify_array_converts_undefined_to_null() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify([undefined])",
        js_str!("[null]"),
    )]);
}

#[test]
fn json_stringify_array_converts_function_to_null() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify([() => {}])",
        js_str!("[null]"),
    )]);
}

#[test]
fn json_stringify_array_converts_symbol_to_null() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify([Symbol()])",
        js_str!("[null]"),
    )]);
}
#[test]
fn json_stringify_function_replacer_propagate_error() {
    run_test_actions([TestAction::assert_opaque_error(
        "JSON.stringify({x: 1}, (key, value) => { throw 1 })",
        1,
    )]);
}

#[test]
fn json_stringify_function() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify(() => {})",
        JsValue::undefined(),
    )]);
}

#[test]
fn json_stringify_undefined() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify(undefined)",
        JsValue::undefined(),
    )]);
}

#[test]
fn json_stringify_symbol() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify(Symbol())",
        JsValue::undefined(),
    )]);
}

#[test]
fn json_stringify_no_args() {
    run_test_actions([TestAction::assert_eq(
        "JSON.stringify()",
        JsValue::undefined(),
    )]);
}

#[test]
fn json_stringify_fractional_numbers() {
    run_test_actions([TestAction::assert_eq("JSON.stringify(1.2)", js_str!("1.2"))]);
}

#[test]
fn json_stringify_pretty_print() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({a: "b", b: "c"}, undefined, 4)"#,
        js_string!(indoc! {r#"
            {
                "a": "b",
                "b": "c"
            }"#
        }),
    )]);
}

#[test]
fn json_stringify_pretty_print_four_spaces() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({a: "b", b: "c"}, undefined, 4.3)"#,
        js_string!(indoc! {r#"
            {
                "a": "b",
                "b": "c"
            }"#
        }),
    )]);
}

#[test]
fn json_stringify_pretty_print_twenty_spaces() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({a: "b", b: "c"}, undefined, 20)"#,
        js_string!(indoc! {r#"
            {
                      "a": "b",
                      "b": "c"
            }"#
        }),
    )]);
}

#[test]
fn json_stringify_pretty_print_with_number_object() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({a: "b", b: "c"}, undefined, new Number(10))"#,
        js_string!(indoc! {r#"
            {
                      "a": "b",
                      "b": "c"
            }"#
        }),
    )]);
}

#[test]
fn json_stringify_pretty_print_bad_space_argument() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({a: "b", b: "c"}, undefined, [])"#,
        js_string!(r#"{"a":"b","b":"c"}"#),
    )]);
}

#[test]
fn json_stringify_pretty_print_with_too_long_string() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({a: "b", b: "c"}, undefined, "abcdefghijklmn")"#,
        js_string!(indoc! {r#"
            {
            abcdefghij"a": "b",
            abcdefghij"b": "c"
            }"#
        }),
    )]);
}

#[test]
fn json_stringify_pretty_print_with_string_object() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify({a: "b", b: "c"}, undefined, new String("abcd"))"#,
        js_string!(indoc! {r#"
            {
            abcd"a": "b",
            abcd"b": "c"
            }"#
        }),
    )]);
}

#[test]
fn json_parse_array_with_reviver() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                function reviver(k, v){
                    if (typeof v == 'number') {
                        return v * 2;
                    } else {
                        return v;
                    }
                }
            "#}),
        TestAction::assert("arrayEquals(JSON.parse('[1,2,3,4]', reviver), [2,4,6,8])"),
    ]);
}

#[test]
fn json_parse_nested_arrays_preserve_reviver_source() {
    run_test_actions([TestAction::assert(indoc! {r#"
        const sources = [];
        const result = JSON.parse('[[-0,1e+2],true,"\\ud800",null]', function (key, value, context) {
            if (Object.hasOwn(context, 'source')) sources.push(context.source);
            return key === '1' && Object.is(this[0], -0) ? undefined : value;
        });
        Object.is(result[0][0], -0) && result[0].length === 2 &&
            !Object.hasOwn(result[0], 1) && result[1] === true &&
            result[2].charCodeAt(0) === 0xd800 && result[3] === null &&
            sources.join('|') === '-0|1e+2|true|"\\ud800"|null'
    "#})]);
}

#[test]
fn json_parse_preserves_keys_across_repeated_objects() {
    run_test_actions([TestAction::assert(indoc! {r#"
        ['é', '漢'].every(mark => {
            const unique = Array.from({ length: 96 }, (_, i) =>
                `{"unique${i}":"${'a'.repeat(48)}"}`);
            const objects = Array.from({ length: 96 }, (_, i) =>
                `{"x":-0,"01":2,"1":3,"__proto__":4,"${mark}":5,"\\u0078":7,"field${i}":${i}}`);
            const parsed = JSON.parse(`[${unique.concat(objects).join(',')}]`);
            return parsed.slice(0, unique.length).every((object, i) =>
                Object.keys(object).join(',') === 'unique' + i && object['unique' + i].length === 48) &&
                parsed.slice(unique.length).every((object, i) =>
                Object.getPrototypeOf(object) === Object.prototype &&
                Object.keys(object).join(',') === `1,x,01,__proto__,${mark},field${i}` &&
                object.x === 7 && object['01'] === 2 && object[1] === 3 &&
                object.__proto__ === 4 && object[mark] === 5 && object['field' + i] === i);
        })
    "#})]);
}

#[test]
fn json_parse_object_with_reviver() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var jsonString = JSON.stringify({
                    firstname: "boa",
                    lastname: "snake"
                });

                function dataReviver(key, value) {
                    if (key == 'lastname') {
                        return 'interpreter';
                    } else {
                        return value;
                    }
                }

                var jsonObj = JSON.parse(jsonString, dataReviver);
            "#}),
        TestAction::assert_eq("jsonObj.firstname", js_str!("boa")),
        TestAction::assert_eq("jsonObj.lastname", js_str!("interpreter")),
    ]);
}

#[test]
fn json_parse_sets_prototypes() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                const jsonString = "{\"ob\":{\"ject\":1},\"arr\": [0,1]}";
                const jsonObj = JSON.parse(jsonString);
            "#}),
        TestAction::assert("Object.getPrototypeOf(jsonObj.ob) === Object.prototype"),
        TestAction::assert("Object.getPrototypeOf(jsonObj.arr) === Array.prototype"),
    ]);
}

#[test]
fn json_fields_should_be_enumerable() {
    run_test_actions([
        TestAction::assert(indoc! {r#"
                var a = JSON.parse('{"x":0}');
                a.propertyIsEnumerable('x')
            "#}),
        TestAction::assert(indoc! {r#"
                var b = JSON.parse('[0, 1]');
                b.propertyIsEnumerable('0');
            "#}),
    ]);
}

#[test]
fn json_parse_with_no_args_throws_syntax_error() {
    run_test_actions([TestAction::assert_native_error(
        "JSON.parse();",
        JsNativeErrorKind::Syntax,
        "expected value at line 1 column 1",
    )]);
}

#[test]
fn json_parse_lone_surrogate_escapes() {
    run_test_actions([
        TestAction::assert_eq(r#"JSON.parse('"\\ud83d"').length"#, 1),
        TestAction::assert_eq(r#"JSON.parse('"\\ud83d"').charCodeAt(0)"#, 0xd83d),
        TestAction::assert_eq(r#"JSON.parse('"\\udc00x"').charCodeAt(0)"#, 0xdc00),
        TestAction::assert_eq(r#"JSON.parse('["a\\ud83d"]')[0].length"#, 2),
        TestAction::assert_eq(r#"JSON.parse('"\\ud83d\\ude00"') === "\u{1F600}""#, true),
    ]);
}

#[test]
fn json_parse_invalid_text_still_throws_syntax_error() {
    run_test_actions([TestAction::assert_native_error(
        r#"JSON.parse('"\\ud83"');"#,
        JsNativeErrorKind::Syntax,
        "invalid escape at line 1 column 7",
    )]);
}

#[test]
fn json_stringify_cyclic_object_throws_type_error() {
    run_test_actions([TestAction::assert_native_error(
        "var a = {}; a.a = a; JSON.stringify(a);",
        JsNativeErrorKind::Type,
        "cyclic object value",
    )]);
}

#[test]
fn json_stringify_cyclic_array_throws_type_error() {
    run_test_actions([TestAction::assert_native_error(
        "var a = []; a[0] = a; JSON.stringify(a);",
        JsNativeErrorKind::Type,
        "cyclic object value",
    )]);
}

#[test]
fn json_stringify_cyclic_nested_object_throws_type_error() {
    run_test_actions([TestAction::assert_native_error(
        "var a = {}; var b = { a }; a.b = b; JSON.stringify(a);",
        JsNativeErrorKind::Type,
        "cyclic object value",
    )]);
}

#[test]
fn parsed_objects_keep_data_properties_when_layouts_repeat_or_diverge() {
    run_test_actions([
        TestAction::run(
            r#"
            const input = '[{"k":1,"k":3,"__proto__":4,"01":8,"1":6},{"k":2,"__proto__":5},{"k":7,"other":9}]';
            let calls = 0;
            Object.defineProperty(Object.prototype, 'k', {set() { ++calls; }, configurable: true});
            const [a,b,c] = JSON.parse(input);
            delete Object.prototype.k;
        "#,
        ),
        TestAction::assert("calls === 0 && a.k === 3 && b.k === 2 && c.k === 7"),
        TestAction::assert("a.__proto__ === 4 && Object.getPrototypeOf(a) === Object.prototype"),
        TestAction::assert(
            "Object.keys(a).join() === '1,k,__proto__,01' && a['01'] === 8 && a[1] === 6",
        ),
        TestAction::assert("delete a.k && b.k === 2 && !Object.hasOwn(c, '__proto__')"),
        TestAction::assert(
            "Reflect.set(b,'__proto__',10) && b.__proto__ === 10 && a.__proto__ === 4",
        ),
    ]);
}

#[test]
fn reviver_sources_follow_original_values_and_containers() {
    run_test_actions([
        TestAction::run(
            r#"
            const seen = [];
            JSON.parse('{"a":1,"b":-0,"c":{"v":42},"d":[7],"k":3,"k":3.0,"1":2e0}', function (key, value, ctx) {
                if (key === "a") {
                    this.b = 0;
                    this.c = {v:42};
                    this.d = [7];
                }
                if (typeof value === "number") seen.push([key, ctx.source]);
                return value;
            });
        "#,
        ),
        TestAction::assert_eq(
            "JSON.stringify(seen)",
            js_str!(r#"[["1","2e0"],["a","1"],["b",null],["v",null],["0",null],["k","3.0"]]"#),
        ),
    ]);
}

#[test]
fn json_preserves_lone_surrogates_and_distinct_keys() {
    run_test_actions([
        TestAction::run(
            r#"
            const literal = '"\ud800"';
            const escaped = '"\\ud800"';
            const source = text => JSON.parse(text, (_, v, ctx) => ctx.source);
            const seen = [];
            JSON.parse('{"\\ud800":1.0,"\\\\uD800":1e0}', (key, value, ctx) => {
                if (key) seen.push(ctx.source);
                return value;
            });
        "#,
        ),
        TestAction::assert("source(literal) === literal && source(escaped) === escaped"),
        TestAction::assert("seen.join() === '1.0,1e0'"),
        TestAction::assert("JSON.stringify(JSON.rawJSON(literal)) === literal"),
        TestAction::assert("JSON.stringify(JSON.rawJSON(escaped)) === escaped"),
        TestAction::assert("JSON.stringify(JSON.rawJSON('1e500')) === '1e500'"),
    ]);
}

#[test]
fn raw_json_observes_the_execution_budget() {
    let mut context = crate::Context::default();
    context.set_instruction_budget(0);
    let result = super::Json::raw_json(
        &JsValue::undefined(),
        &[js_string!("42").into()],
        &mut context,
    );
    assert!(result.unwrap_err().as_engine().is_some());
}

#[test]
fn latin1_roundtrip_and_schema_mismatches() {
    for byte in 0..=u8::MAX {
        for offset in 0..16 {
            let mut input = [0xE9; 24];
            input[offset] = byte;
            assert_eq!(
                super::plain_prefix(&input),
                if byte < 32 || matches!(byte, b'"' | b'\\') {
                    offset
                } else {
                    24
                }
            );
        }
    }
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const text = '[{"x":1,"y":2},{"x":-0,"y":3.7e-2},{"x":4},{"x":5,"x":6,"2":7},{"__proto__":1},{"__proto__":2}]';
            const a = JSON.parse(text);
            const seen = [];
            const b = JSON.parse(text, (k,v,c) => { if (k==="x") seen.push(c.source); return v });
            const value = [a,b,[-1,2,0],[1.25,NaN,-Infinity],"ééééééééé\n\u0001\\\""];
            return JSON.stringify(value) === JSON.stringify(value, (_,v)=>v)
                && seen.join() === '1,-0,4,6' && Object.is(a[1].x,-0)
                && a[1].y === 0.037 && !('y' in a[2]) && a[3].x === 6
                && a[3][2] === 7 && a[5].__proto__ === 2 && Object.getPrototypeOf(a[5]) === Object.prototype;
        })()
    "#,
    )]);
}

#[test]
fn speculative_stringify_restarts_before_observable_access() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            let calls = 0;
            const row = { x: 1, get y() { calls++; return 'λ\ud800'; } };
            const proxy = new Proxy({z: 2}, {get(o,k) {calls++;return o[k]}});
            const arr = [row, proxy, {toJSON(k){calls++; return k}}];
            if (JSON.stringify(arr) !== '[{"x":1,"y":"λ\\ud800"},{"z":2},"2"]' || calls !== 4) return false;
            const cycle = {}; cycle.self = cycle;
            try { JSON.stringify(cycle); return false; } catch (e) { if (!(e instanceof TypeError)) return false; }
            Object.defineProperty(Object.prototype, 'toJSON', {get(){ calls++;return () => 3 }, configurable:true});
            if (JSON.stringify({}) !== '3' || calls !== 5) return false;
            delete Object.prototype.toJSON;
            Array.prototype.toJSON = () => 4;
            if (JSON.stringify([1]) !== '4') return false;
            delete Array.prototype.toJSON;
            Object.setPrototypeOf(Array.prototype, {toJSON(){return 5}});
            return JSON.stringify([1]) === '5';
        })()
    "#,
    )]);
}

#[test]
fn speculative_stringify_checks_own_to_json_before_scanning_properties() {
    let mut context = crate::Context::default();
    let value = context
        .eval(crate::Source::from_bytes(
            "({ big: 'a'.repeat(200_000), toJSON: Number })",
        ))
        .unwrap();
    let interrupt = context.interrupt_handle();
    interrupt.interrupt();
    // If speculative serialization scanned `big` before checking own `toJSON`,
    // charging native work on `big` would trigger the interrupt and fail.
    let result = super::Json::stringify(&JsValue::undefined(), &[value], &mut context)
        .expect("own toJSON must bypass speculative property scanning");
    assert_eq!(result, JsValue::from(js_string!("0")));

    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const nonCallable = { a: 1, toJSON: 123 };
            const nonEnum = { a: 1 };
            Object.defineProperty(nonEnum, 'toJSON', { value() { return 7; } });
            return JSON.stringify(nonCallable) === '{"a":1,"toJSON":123}'
                && JSON.stringify(nonEnum) === '7';
        })()
    "#,
    )]);
}

#[test]
fn repeated_keys_preserve_escapes_nested_layouts_and_getter_order() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const rows = Array.from({length: 50}, (_, i) => ({
                'a"b': i, 'c\nd': { inner: i + 1 }, more: 'x'.repeat(100)
            }));
            const reference = JSON.stringify(rows, (key, value) => value);
            if (JSON.stringify(rows) !== reference) return false;
            let calls = 0;
            Object.defineProperty(rows[30], 'more', {
                get() { ++calls; rows[31].more = 'changed'; return 7; }
            });
            const parsed = JSON.parse(JSON.stringify(rows));
            return calls === 1 && parsed[30].more === 7 && parsed[31].more === 'changed';
        })()
    "#,
    )]);
}

#[test]
fn repeated_keys_are_scoped_to_the_record_layout_and_depth() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const rows = [];
            for (let i = 0; i < 48; ++i) {
                const data = {};
                for (let j = 0; j < (i % 6 < 3 ? 16 : 17); ++j) {
                    data['slot"\n' + j] = i * 20 + j;
                }
                const child = i % 8 < 4 ? {a: data, b: i} : {b: i, a: data};
                rows.push({child, payload: 'x'.repeat(100 + i), copy: child});
            }
            function agrees() {
                return JSON.stringify(rows) === JSON.stringify(rows, (_, value) => value);
            }
            if (!agrees()) return false;
            rows[3].child.a = {['\\'.repeat(8192)]: 1};
            if (!agrees()) return false;
            Object.defineProperty(rows[30].child, 'a', {enumerable: false});
            return agrees();
        })()
    "#,
    )]);
}

#[test]
fn speculative_stringify_falls_back_on_exclusive_prototype_borrow() {
    use crate::object::builtins::JsFunction;

    let mut ctx = crate::Context::default();
    let stringify = JsFunction::from_object(
        ctx.eval(crate::Source::from_bytes("JSON.stringify"))
            .unwrap()
            .as_object()
            .unwrap(),
    )
    .unwrap();
    let obj = ctx.eval(crate::Source::from_bytes("({ a: 1 })")).unwrap();
    let object_proto = ctx.intrinsics().constructors().object().prototype();
    let array_proto = ctx.intrinsics().constructors().array().prototype();
    {
        let _exclusive = object_proto.borrow_mut();
        assert_eq!(
            stringify
                .call(&JsValue::undefined(), &[JsValue::from(42)], &mut ctx)
                .unwrap(),
            JsValue::from(js_string!("42"))
        );
    }
    {
        let _exclusive = array_proto.borrow_mut();
        assert_eq!(
            stringify
                .call(&JsValue::undefined(), &[obj], &mut ctx)
                .unwrap(),
            JsValue::from(js_string!(r#"{"a":1}"#))
        );
    }
}

#[test]
fn latin1_plain_prefix_finds_the_first_special_byte() {
    for first in 0..=255 {
        for next in 0..=255 {
            let bytes = [b'a', b'b', b'c', first, next, b' ', 0xff, b'z', b'"'];
            let expected = bytes
                .iter()
                .position(|&b| b < 32 || b == b'"' || b == b'\\')
                .unwrap();
            assert_eq!(super::plain_prefix(&bytes), expected);
        }
    }
}

#[test]
fn json_repeated_records_keep_nested_values_and_number_boundaries() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const records = JSON.parse('[{"a":0,"b":[{"x":1},{"x":2}]},{"a":-0,"b":[{"x":3},{"x":4}]},{"a":1,"a":2,"c":3}]');
            if (!Object.is(records[1].a, -0) || records[1].b[0].x !== 3 ||
                JSON.stringify(records[2]) !== '{"a":2,"c":3}') return false;
            const numbers = ['-2147483648', '2147483648', '999999999999999', '1000000000000001',
                '18446744073709551616', '-1.235e+20', '0.03', '9'.repeat(5000)];
            return numbers.every(text => Object.is(JSON.parse(text), Number(text)));
        })()
    "#,
    )]);
}

#[test]
fn json_parse_nested_predicted_objects_mismatches_duplicates_and_reviver() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            // Build >512-byte payload so nested shape prediction, raw key token matching,
            // and short string value caching all engage across repeated nested records.
            const rows = [];
            for (let i = 0; i < 32; i++) {
                rows.push(
                    `{"id":${i},"name":"User ${i}","email":"user${i}@example.com",` +
                    `"roles":["reader","${i % 3 === 0 ? 'editor' : 'viewer'}"],` +
                    `"meta":{"score":${i * 1.5},"active":${(i & 1) === 0},"tags":["a","b","c"]}}`
                );
            }
            // Mismatched nested shapes: extra key, fewer keys, reordered keys, duplicate key,
            // escaped key matching predicted slot, numeric key, and whitespace before `:`.
            rows.push(
                '{"id":32,"name":"Extra","email":"e@x.com","roles":["reader"],' +
                '"meta":{"score":1.5,"active":true,"tags":["a"],"extra":99}}'
            );
            rows.push(
                '{"id":33,"name":"Short","email":"s@x.com","roles":[],' +
                '"meta":{"score":2.5}}'
            );
            rows.push(
                '{"id":34,"name":"Reordered","email":"r@x.com","roles":["viewer"],' +
                '"meta":{"active":false,"score":3.5,"tags":["c","b"]}}'
            );
            rows.push(
                '{"id":35,"name":"Dup","email":"d@x.com","roles":["editor"],' +
                '"meta":{"score":4.5,"score":5.5,"active":true,"tags":["a"]}}'
            );
            rows.push(
                '{"id" : 36,"\\u006eame":"Escaped","email":"esc@x.com","roles":["reader"],' +
                '"meta":{"\\u0073core" : 6.5,"active":false,"1":7,"tags":["b"]}}'
            );
            const payload = `{"users":[${rows.join(',')}]}`;
            for (const text of [payload, `{"mark":"漢","wrap":${payload}}`]) {
                const raw = JSON.parse(text);
                const root = raw.wrap ?? raw;
                if (root.users.length !== 37) return false;
                for (let i = 0; i < 32; i++) {
                    const u = root.users[i];
                    if (u.id !== i || u.name !== `User ${i}` || u.email !== `user${i}@example.com`) return false;
                    if (u.roles[0] !== 'reader' || u.roles[1] !== (i % 3 === 0 ? 'editor' : 'viewer')) return false;
                    if (u.meta.score !== i * 1.5 || u.meta.active !== ((i & 1) === 0)) return false;
                    if (u.meta.tags.join(',') !== 'a,b,c') return false;
                }
                if (root.users[32].meta.extra !== 99) return false;
                if (Object.keys(root.users[33].meta).join(',') !== 'score') return false;
                if (Object.keys(root.users[34].meta).join(',') !== 'active,score,tags') return false;
                if (root.users[35].meta.score !== 5.5) return false;
                if (root.users[36].name !== 'Escaped' || root.users[36].meta.score !== 6.5 || root.users[36].meta[1] !== 7) return false;
                if (JSON.stringify(root) !== JSON.stringify(root, (_, v) => v)) return false;
            }

            // Reviver must receive exact raw sources on nested predicted objects (including duplicates).
            const scoreSources = [];
            JSON.parse(payload, (key, value, ctx) => {
                if (key === 'score') scoreSources.push(ctx.source);
                return value;
            });
            if (scoreSources.length !== 37) return false;
            if (scoreSources[0] !== '0' || scoreSources[1] !== '1.5' || scoreSources[35] !== '5.5' || scoreSources[36] !== '6.5') {
                return false;
            }

            // JSON map (object of repeated homogeneous objects) also preserves values and mismatches.
            const mapEntries = [];
            for (let i = 0; i < 20; i++) {
                mapEntries.push(`"k${i}":{"x":${i},"y":${i + 0.5}}`);
            }
            mapEntries.push('"k20":{"y":99,"z":1}');
            const mapObj = JSON.parse(`{${mapEntries.join(',')}}`);
            return mapObj.k0.x === 0 && mapObj.k19.y === 19.5 && mapObj.k20.y === 99 && mapObj.k20.z === 1 && !('x' in mapObj.k20);
        })()
    "#,
    )]);
}

#[test]
fn json_parse_number_edge_cases_and_negative_zero() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const numbers = [
                '0', '-0', '0.0', '-0.0', '-0.0000', '1', '-1',
                '1.5', '-1.5', '0.1', '0.2', '0.3', '748.5',
                '0.00000000000001', '0.000000000000001',
                '99999999999999.9', '-99999999999999.9',
                '2147483647', '-2147483648', '2147483648', '-2147483649',
                '9007199254740991', '9007199254740992', '9007199254740993',
                '1e500', '-1e500', '1e-500', '-1e-500',
                '5e-324', '1.7976931348623157e308', '-1.7976931348623157e308',
                '3.7e-2', '1e+0', '-0e0', '12345678901234567890.123456789',
            ];
            for (const text of numbers) {
                if (!Object.is(JSON.parse(text), Number(text))) return false;
                // UTF-16 code unit path
                const wide = JSON.parse(`["漢",${text}]`);
                if (!Object.is(wide[1], Number(text))) return false;
            }
            // Reject invalid number syntax
            for (const bad of ['00', '-01', '1.', '.5', '+1', '-', '1e', '1e+', 'NaN', 'Infinity']) {
                let threw = false;
                try { JSON.parse(bad); } catch (e) { threw = e instanceof SyntaxError; }
                if (!threw) return false;
            }
            return true;
        })()
    "#,
    )]);
}

#[test]
fn json_stringify_fast_path_respects_finite_loop_iteration_limit() {
    // 1. Primitives and empty containers succeed even under limit 0; non-empty containers reject.
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(0);
        }),
        TestAction::assert_eq("JSON.stringify(42)", js_string!("42")),
        TestAction::assert_eq("JSON.stringify('hello')", js_string!("\"hello\"")),
        TestAction::assert_eq("JSON.stringify([])", js_string!("[]")),
        TestAction::assert_eq("JSON.stringify({})", js_string!("{}")),
        TestAction::assert_runtime_limit_error(
            "JSON.stringify([1])",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "JSON.stringify({ a: 1 })",
            RuntimeLimitError::LoopIteration,
        ),
    ]);

    // 2. Exact iteration count enforcement across nested containers and multiple calls in one frame.
    let mut ctx = crate::Context::default();
    ctx.runtime_limits_mut().set_loop_iteration_limit(6);
    // 2 array elements + 2 props + 2 props = 6 iterations -> succeeds at limit 6.
    let ok = ctx
        .eval(crate::Source::from_bytes(
            "JSON.stringify([{ a: 1, b: 2 }, { a: 3, b: 4 }])",
        ))
        .expect("6 iterations fits in limit 6");
    assert_eq!(
        ok,
        JsValue::from(js_string!(r#"[{"a":1,"b":2},{"a":3,"b":4}]"#))
    );

    // 6 iterations fails at limit 5.
    ctx.runtime_limits_mut().set_loop_iteration_limit(5);
    let err = ctx
        .eval(crate::Source::from_bytes(
            "JSON.stringify([{ a: 1, b: 2 }, { a: 3, b: 4 }])",
        ))
        .expect_err("6 iterations must exceed limit 5");
    assert_eq!(
        err.as_engine(),
        Some(&crate::error::EngineError::RuntimeLimit(
            RuntimeLimitError::LoopIteration
        ))
    );

    // 3. Multiple calls in one frame accumulate loop_iteration_count accurately.
    ctx.runtime_limits_mut().set_loop_iteration_limit(4);
    let ok_two = ctx
        .eval(crate::Source::from_bytes(
            "(() => JSON.stringify([1, 2]) + JSON.stringify([3, 4]))()",
        ))
        .expect("2 + 2 = 4 iterations fits in limit 4");
    assert_eq!(ok_two, JsValue::from(js_string!("[1,2][3,4]")));
    let err_three = ctx
        .eval(crate::Source::from_bytes(
            "(() => JSON.stringify([1, 2]) + JSON.stringify([3, 4]) + JSON.stringify([5]))()",
        ))
        .expect_err("2 + 2 + 1 = 5 iterations must exceed limit 4");
    assert_eq!(
        err_three.as_engine(),
        Some(&crate::error::EngineError::RuntimeLimit(
            RuntimeLimitError::LoopIteration
        ))
    );

    // 4. Restarting from fast path into slow path (e.g. due to UTF-16 or getter) does not double-debit.
    ctx.runtime_limits_mut().set_loop_iteration_limit(4);
    let ok_restart = ctx
        .eval(crate::Source::from_bytes(
            "JSON.stringify([{ a: 1 }, { a: '漢' }])",
        ))
        .expect("2 array elems + 2 props = 4 must not double-debit on UTF-16 restart");
    assert_eq!(
        ok_restart,
        JsValue::from(js_string!(r#"[{"a":1},{"a":"漢"}]"#))
    );
}

#[test]
fn json_heavy_roundtrip_checksum_parity() {
    let source = r#"
        const data = {
          users: Array.from({ length: 500 }, (_, i) => ({
            id: i,
            name: 'User ' + i,
            email: 'user' + i + '@example.com',
            roles: ['reader', i % 3 === 0 ? 'editor' : 'viewer'],
            meta: { score: i * 1.5, active: (i & 1) === 0, tags: ['a', 'b', 'c'] },
          })),
        };
        const payload = JSON.stringify(data);
        function run() {
          let acc = 0;
          for (let i = 0; i < 30; i++) {
            const parsed = JSON.parse(payload);
            acc += parsed.users.length + parsed.users[i % 500].meta.score;
            const out = JSON.stringify(parsed);
            acc += out.length;
          }
          return Math.round(acc);
        }
        run();
    "#;

    for (loop_limit, with_interrupt) in
        [(u64::MAX, false), (100_000_000, false), (100_000_000, true)]
    {
        let mut ctx = crate::Context::builder().build().unwrap();
        ctx.runtime_limits_mut()
            .set_loop_iteration_limit(loop_limit);
        let _interrupt = with_interrupt.then(|| ctx.interrupt_handle());
        let result = ctx
            .eval(crate::Source::from_bytes(source))
            .expect("js-json-heavy must succeed");
        assert_eq!(
            result,
            JsValue::new(2_171_363),
            "checksum mismatch for loop_limit={loop_limit} with_interrupt={with_interrupt}"
        );
    }
}

#[test]
fn json_stringify_fast_path_large_object_aborts_on_interrupt_and_deadline() {
    use std::time::{Duration, Instant};

    let mut ctx = crate::Context::default();
    let obj = ctx
        .eval(crate::Source::from_bytes(
            r#"
            const big = {};
            for (let i = 0; i < 4000; i++) {
                big['k' + i] = i;
            }
            big;
            "#,
        ))
        .expect("build large object");

    // Verify the object uses the fast serializer when healthy.
    let fast_ok = super::stringify::fast::stringify(&obj, &mut ctx)
        .expect("healthy fast stringify must succeed");
    assert!(
        fast_ok.is_some(),
        "4000-key plain integer object must serialize on the fast path"
    );

    // Interrupt aborts inside the large-object named-slot loop.
    let handle = ctx.interrupt_handle();
    handle.interrupt();
    let interrupted = super::stringify::fast::stringify(&obj, &mut ctx)
        .expect_err("interrupted large object stringify must abort");
    assert_eq!(
        interrupted.as_engine(),
        Some(&crate::error::EngineError::Interrupted)
    );
    handle.clear();

    // Expired execution deadline aborts inside the large-object named-slot loop.
    ctx.replace_execution_deadline(Instant::now().checked_sub(Duration::from_secs(1)));
    let expired = super::stringify::fast::stringify(&obj, &mut ctx)
        .expect_err("expired deadline must abort large object stringify");
    assert_eq!(
        expired.as_engine(),
        Some(&crate::error::EngineError::ExecutionDeadlineExceeded)
    );
}
