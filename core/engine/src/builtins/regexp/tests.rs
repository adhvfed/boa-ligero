use crate::{
    JsNativeErrorKind, JsValue, TestAction, js_string, native_function::NativeFunctionObject,
    run_test_actions,
};
use boa_macros::js_str;
use indoc::indoc;

#[test]
fn string_split_observes_a_replaced_symbol_split() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const original = RegExp.prototype[Symbol.split];
            const regexp = /(a)/;
            let calls = 0;
            RegExp.prototype[Symbol.split] = function(input, limit) {
                ++calls;
                return this === regexp && input === "xay" && limit === 2;
            };
            return "xay".split(regexp, 2) === true
                && calls === 1
                && original.call(regexp, "xay", 2).join() === "x,a";
        })()
        "#,
    )]);
}

#[test]
fn split_observes_species_and_match_methods() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const input = "xay";
            const regexp = /([a])/g;
            regexp.lastIndex = 3;
            if (input.split(regexp).join() !== "x,a,y" || regexp.lastIndex !== 3) {
                return false;
            }

            const calls = [];
            const species = Object.getOwnPropertyDescriptor(RegExp, Symbol.species);
            class Splitter extends RegExp {
                constructor(source, flags) {
                    calls.push("construct " + flags);
                    super(source, flags);
                }
            }
            Object.defineProperty(RegExp, Symbol.species, {
                configurable: true,
                get() { calls.push("species"); return Splitter; },
            });
            const parts = input.split(regexp, {
                valueOf() { calls.push("limit"); return 3; },
            });
            if (parts.join() !== "x,a,y" || calls.join() !== "species,construct gy,limit") {
                return false;
            }

            Object.defineProperty(RegExp, Symbol.species, species);
            const match = RegExp.prototype[Symbol.match];
            Object.defineProperty(RegExp.prototype, Symbol.match, {
                configurable: true,
                get() { calls.push("match"); return match; },
            });
            return input.split(regexp).join() === "x,a,y" && calls.at(-1) === "match";
        })()
        "#,
    )]);
}

#[test]
fn constructors() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var constructed = new RegExp("[0-9]+(\\.[0-9]+)?");
                var literal = /[0-9]+(\.[0-9]+)?/;
                var ctor_literal = new RegExp(/[0-9]+(\.[0-9]+)?/);
            "#}),
        TestAction::assert("constructed.test('1.0')"),
        TestAction::assert("literal.test('1.0')"),
        TestAction::assert("ctor_literal.test('1.0')"),
    ]);
}

#[test]
fn unicode_sets_word_boundaries_ignore_case() {
    run_test_actions([
        TestAction::assert(r"/^(?:\D\b)$/iv.test('\u212a')"),
        TestAction::assert(r"/^(?:\D\b)$/iv.test('\u017f')"),
        TestAction::assert(r"/^(?:\D\b)$/iu.test('\u212a')"),
        TestAction::assert(r"!/^(?:\D\b)$/v.test('\u212a')"),
        TestAction::assert(r"!/^(?:\D\b)$/i.test('\u212a')"),
        TestAction::assert(r"/\w/iv.test('\u212a')"),
        TestAction::assert(r"!/\W/iv.test('\u212a')"),
        TestAction::assert(r"!/\W/iv.test('\u017f')"),
        TestAction::assert("!/a/v.unicode"),
        TestAction::assert("/a/v.unicodeSets"),
    ]);
}

#[test]
fn duplicate_named_backreferences_match_only_the_participating_capture() {
    run_test_actions([
        TestAction::assert(r"/(?:(?<x>a)|(?<x>b))\k<x>/.exec('bb')[0] === 'bb'"),
        TestAction::assert(r"!/(?:(?<x>a)|(?<x>b))\k<x>/.test('abab')"),
        TestAction::assert(r"/(?:(?:(?<x>a)|(?<x>b))\k<x>){2}/.exec('aabb').groups.x === 'b'"),
        TestAction::assert(r"/^(?:(?<x>a)|(?<x>b)|z)\k<x>$/.test('z')"),
    ]);
}

#[test]
fn species() {
    run_test_actions([
        TestAction::run(indoc! {r#"
        var descriptor = Object.getOwnPropertyDescriptor(RegExp, Symbol.species);
        var accessor = descriptor.get;
        var name = Object.getOwnPropertyDescriptor(accessor, "name");
        var length = Object.getOwnPropertyDescriptor(accessor, "length");
        var thisVal = {};
        "#}),
        // length
        TestAction::assert_eq("length.value", 0),
        TestAction::assert("!length.enumerable"),
        TestAction::assert("!length.writable"),
        TestAction::assert("length.configurable"),
        // return-value
        TestAction::assert("Object.is(accessor.call(thisVal), thisVal)"),
        // symbol-species-name
        TestAction::assert_eq("name.value", js_str!("get [Symbol.species]")),
        TestAction::assert("!name.enumerable"),
        TestAction::assert("!name.writable"),
        TestAction::assert("name.configurable"),
        // symbol-species
        TestAction::assert_eq("descriptor.set", JsValue::undefined()),
        TestAction::assert_with_op("accessor", |v, _| {
            v.as_object()
                .is_some_and(|o| o.is::<NativeFunctionObject>())
        }),
        TestAction::assert("!descriptor.enumerable"),
        TestAction::assert("descriptor.configurable"),
    ]);
}

#[test]
fn flags() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var re_gi = /test/gi;
                var re_sm = /test/sm;
                var re_u = /test/u;
            "#}),
        TestAction::assert("re_gi.global"),
        TestAction::assert("re_gi.ignoreCase"),
        TestAction::assert("!re_gi.multiline"),
        TestAction::assert("!re_gi.dotAll"),
        TestAction::assert("!re_gi.unicode"),
        TestAction::assert("!re_gi.sticky"),
        TestAction::assert_eq("re_gi.flags", js_str!("gi")),
        //
        TestAction::assert("!re_sm.global"),
        TestAction::assert("!re_sm.ignoreCase"),
        TestAction::assert("re_sm.multiline"),
        TestAction::assert("re_sm.dotAll"),
        TestAction::assert("!re_sm.unicode"),
        TestAction::assert("!re_sm.sticky"),
        TestAction::assert_eq("re_sm.flags", js_str!("ms")),
        //
        TestAction::assert("!re_u.global"),
        TestAction::assert("!re_u.ignoreCase"),
        TestAction::assert("!re_u.multiline"),
        TestAction::assert("!re_u.dotAll"),
        TestAction::assert("re_u.unicode"),
        TestAction::assert("!re_u.sticky"),
        TestAction::assert_eq("re_u.flags", js_str!("u")),
    ]);
}

#[test]
fn flags_respects_replaced_prototype_and_own_getters() {
    run_test_actions([
        TestAction::run("var regexp = new RegExp('', 'yvg'); var reads = 0;"),
        TestAction::assert_eq("regexp.flags", js_str!("gvy")),
        TestAction::run(indoc! {r#"
            Object.defineProperty(RegExp.prototype, 'global', {
                get() { ++reads; return false; },
                configurable: true
            });
        "#}),
        TestAction::assert_eq("regexp.flags", js_str!("vy")),
        TestAction::assert_eq("reads", 1),
        TestAction::run("Object.defineProperty(regexp, 'unicode', { value: true });"),
        TestAction::assert_eq("regexp.flags", js_str!("uvy")),
        TestAction::assert_eq("reads", 2),
    ]);
}

#[test]
fn flags_respects_prototype_slot_changes() {
    run_test_actions([
        TestAction::run("var regexp = /x/giy;"),
        TestAction::assert_eq("regexp.flags", js_str!("giy")),
        TestAction::run("delete RegExp.prototype.lastIndex;"),
        TestAction::assert_eq("regexp.flags", js_str!("giy")),
        TestAction::run("delete RegExp.prototype.ignoreCase;"),
        TestAction::assert_eq("regexp.flags", js_str!("gy")),
    ]);
}

#[test]
fn escape() {
    run_test_actions([
        TestAction::assert_eq(
            r"RegExp.escape('The Quick Brown Fox')",
            js_str!("\\x54he\\x20Quick\\x20Brown\\x20Fox"),
        ),
        TestAction::assert_eq(
            r"RegExp.escape('Buy it. use it. break it. fix it.')",
            js_str!("\\x42uy\\x20it\\.\\x20use\\x20it\\.\\x20break\\x20it\\.\\x20fix\\x20it\\."),
        ),
        TestAction::assert_eq(r"RegExp.escape('(*.*)')", js_str!("\\(\\*\\.\\*\\)")),
        TestAction::assert_eq(r"RegExp.escape('｡^･ｪ･^｡')", js_str!("｡\\^･ｪ･\\^｡")),
        TestAction::assert_eq(
            r"RegExp.escape('😊 *_* +_+ ... 👍')",
            js_str!("😊\\x20\\*_\\*\\x20\\+_\\+\\x20\\.\\.\\.\\x20👍"),
        ),
        TestAction::assert_eq(
            r"RegExp.escape('\\d \\D (?:)')",
            js_str!("\\\\d\\x20\\\\D\\x20\\(\\?\\x3a\\)"),
        ),
        TestAction::assert_native_error(
            "RegExp.escape(1)",
            JsNativeErrorKind::Type,
            "RegExp.escape requires a string argument",
        ),
    ]);
}

#[test]
fn last_index() {
    run_test_actions([
        TestAction::run(r"var regex = /[0-9]+(\.[0-9]+)?/g;"),
        TestAction::assert_eq("regex.lastIndex", 0),
        TestAction::assert("regex.test('1.0foo')"),
        TestAction::assert_eq("regex.lastIndex", 3),
        TestAction::assert("!regex.test('1.0foo')"),
        TestAction::assert_eq("regex.lastIndex", 0),
    ]);
}

#[test]
fn sticky_exec_uses_the_whole_input_at_one_position() {
    run_test_actions([
        TestAction::run(r"var re = /(?<=a)b/y;"),
        TestAction::assert("re.exec('ab') === null && re.lastIndex === 0"),
        TestAction::run("re.lastIndex = 1;"),
        TestAction::assert("re.exec('ab').index === 1 && re.lastIndex === 2"),
        TestAction::run(r"re = /(?<=😀)b/uy; re.lastIndex = 2;"),
        TestAction::assert("re.exec('😀b').index === 2 && re.lastIndex === 3"),
        TestAction::run(r"re = /^b/y; re.lastIndex = 1;"),
        TestAction::assert("re.exec('ab') === null && re.lastIndex === 0"),
    ]);
}

#[test]
fn split_preserves_captures_and_observable_exec_lookup() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::assert(r"arrayEquals('a,b;c'.split(/(,)|;/), ['a', ',', 'b', undefined, 'c'])"),
        TestAction::assert(r"arrayEquals('a,b;c'.split(/(,)|;/, 2), ['a', ','])"),
        TestAction::assert(r"arrayEquals('😀b'.split(/(?:)/v), ['😀', 'b'])"),
        TestAction::assert(r"arrayEquals('ab'.split(/(?<=a)/), ['a', 'b'])"),
        TestAction::run(indoc! {r#"
            var exec = RegExp.prototype.exec;
            var reads = 0;
            var split = 'a,b'.split(/,/, {
                valueOf() {
                    Object.defineProperty(RegExp.prototype, 'exec', {
                        get() { ++reads; return exec; },
                        configurable: true
                    });
                    return 3;
                }
            });
        "#}),
        TestAction::assert("arrayEquals(split, ['a', 'b'])"),
        TestAction::assert_eq("reads", 3),
    ]);
}

#[test]
fn latin1_input_preserves_case_folding_and_capture_offsets() {
    run_test_actions([
        TestAction::assert(r"/μ/ui.test('µ')"),
        TestAction::run(r"var result = /(?<=(à))\1/di.exec('Àà');"),
        TestAction::assert("result[0] === 'à' && result[1] === 'À'"),
        TestAction::assert("result.index === 1 && result.indices[1].join(',') === '0,1'"),
    ]);
}

#[test]
fn literal_replace_preserves_last_index_and_unicode_advancement() {
    run_test_actions([
        TestAction::run(r"var re = /(é)/gd; re.lastIndex = 100;"),
        TestAction::assert_eq("'éxé'.replace(re, '😀')", js_str!("😀x😀")),
        TestAction::assert_eq("re.lastIndex", 0),
        TestAction::assert_eq("'😀b'.replace(/(?:)/gv, '-')", js_str!("-😀-b-")),
        TestAction::assert_eq("'abc'.replace(/a/g, '$&$&')", js_str!("aabc")),
        TestAction::run(indoc! {r#"
            var calls = 0;
            var single = /a/;
            single.lastIndex = { valueOf() { ++calls; return 5; } };
        "#}),
        TestAction::assert_eq("'abc'.replace(single, 'x')", js_str!("xbc")),
        TestAction::assert_eq("calls", 1),
    ]);
}

#[test]
fn prefix_search_keeps_lookbehind_and_capture_semantics() {
    run_test_actions([
        TestAction::run(r"var result = /(?<=😀)([xy])/u.exec('x😀z😀y');"),
        TestAction::assert("result.index === 6 && result[0] === 'y' && result[1] === 'y'"),
        TestAction::run(r"var anchored = /^a/g; anchored.lastIndex = 1;"),
        TestAction::assert("anchored.exec('aa') === null && anchored.lastIndex === 0"),
    ]);
}

#[test]
fn exec_result_has_dense_elements_and_standard_properties() {
    run_test_actions([
        TestAction::run(r"var result = /(a)(b)?/.exec('za');"),
        TestAction::assert("Object.getPrototypeOf(result) === Array.prototype"),
        TestAction::assert("result.length === 3 && result[0] === 'a' && result[1] === 'a'"),
        TestAction::assert("result[2] === undefined && Object.hasOwn(result, 2)"),
        TestAction::assert(
            "result.index === 1 && result.input === 'za' && result.groups === undefined",
        ),
        TestAction::assert(
            "Reflect.ownKeys(result).join(',') === '0,1,2,length,index,input,groups'",
        ),
    ]);
}

#[test]
fn exec_coerces_last_index_and_respects_read_only_descriptors() {
    run_test_actions([
        TestAction::run("var re = /a/g; re.lastIndex = 1.5;"),
        TestAction::assert("re.exec('ba').index === 1 && re.lastIndex === 2"),
        TestAction::run("re.lastIndex = Infinity;"),
        TestAction::assert("re.exec('ba') === null && re.lastIndex === 0"),
        TestAction::run("re.lastIndex = NaN;"),
        TestAction::assert("re.exec('a').index === 0 && re.lastIndex === 1"),
        TestAction::run(indoc! {r#"
            var reads = 0;
            re.lastIndex = { valueOf() { ++reads; return 1; } };
        "#}),
        TestAction::assert("re.exec('ba').index === 1 && re.lastIndex === 2 && reads === 1"),
        TestAction::run("Object.defineProperty(re, 'lastIndex', { writable: false });"),
        TestAction::assert(indoc! {r#"
            (() => {
                try { re.exec('baa'); } catch (error) { return error instanceof TypeError; }
                return false;
            })()
        "#}),
    ]);
}

#[test]
fn string_replace_keeps_custom_regexp_hooks_observable() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            var regexp = /a/g;
            regexp.lastIndex = { valueOf() { throw new Error('lastIndex was coerced'); } };
        "#}),
        TestAction::assert_eq("'aba'.replace(regexp, 'x')", js_str!("xbx")),
        TestAction::assert_eq("regexp.lastIndex", 0),
        TestAction::run(indoc! {r#"
            var builtin = RegExp.prototype[Symbol.replace];
            var reads = 0;
            Object.defineProperty(RegExp.prototype, Symbol.replace, {
                get() { ++reads; return builtin; },
                configurable: true
            });
        "#}),
        TestAction::assert_eq("'aba'.replace(regexp, 'x')", js_str!("xbx")),
        TestAction::assert_eq("reads", 1),
    ]);
}

#[test]
fn exec() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r"
                var re = /quick\s(brown).+?(jumps)/ig;
                var result = re.exec('The Quick Brown Fox Jumps Over The Lazy Dog');
            "}),
        TestAction::assert(indoc! {r#"
            arrayEquals(
                result,
                ["Quick Brown Fox Jumps", "Brown", "Jumps"]
            )
        "#}),
        TestAction::assert_eq("result.index", 4),
        TestAction::assert_eq(
            "result.input",
            js_str!("The Quick Brown Fox Jumps Over The Lazy Dog"),
        ),
    ]);
}

#[test]
fn no_panic_on_parse_fail() {
    run_test_actions([
        TestAction::assert_native_error(
            r"var re = /]/u;",
            JsNativeErrorKind::Syntax,
            "Invalid regular expression literal: Invalid atom character at line 1, col 10",
        ),
        TestAction::assert_native_error(
            r"var re = /a{/u;",
            JsNativeErrorKind::Syntax,
            "Invalid regular expression literal: Invalid quantifier at line 1, col 10",
        ),
    ]);
}

#[test]
fn to_string() {
    run_test_actions([
        TestAction::assert_eq("(new RegExp('a+b+c')).toString()", js_str!("/a+b+c/")),
        TestAction::assert_eq("(new RegExp('bar', 'g')).toString()", js_str!("/bar/g")),
        TestAction::assert_eq(r"(new RegExp('\\n', 'g')).toString()", js_string!(r"/\n/g")),
        TestAction::assert_eq(r"/\n/g.toString()", js_string!(r"/\n/g")),
        TestAction::assert_eq(r"/,\;/.toString()", js_string!(r"/,\;/")),
    ]);
}
#[test]
fn search() {
    const ERROR: &str = "RegExp.prototype[Symbol.search] method called on incompatible value";
    run_test_actions([
        TestAction::run(indoc! {r#"
                var search = Object.getOwnPropertyDescriptor(RegExp.prototype, Symbol.search);
                var length = Object.getOwnPropertyDescriptor(search.value, 'length');
                var name = Object.getOwnPropertyDescriptor(search.value, 'name');
            "#}),
        // prop-desc
        TestAction::assert("!search.enumerable"),
        TestAction::assert("search.writable"),
        TestAction::assert("search.configurable"),
        // length
        TestAction::assert_eq("length.value", 1),
        TestAction::assert("!length.enumerable"),
        TestAction::assert("!length.writable"),
        TestAction::assert("length.configurable"),
        // name
        TestAction::assert_eq("name.value", js_str!("[Symbol.search]")),
        TestAction::assert("!name.enumerable"),
        TestAction::assert("!name.writable"),
        TestAction::assert("name.configurable"),
        // success-return-val
        TestAction::assert_eq("/a/[Symbol.search]('abc')", 0),
        TestAction::assert_eq("/b/[Symbol.search]('abc')", 1),
        TestAction::assert_eq("/c/[Symbol.search]('abc')", 2),
        // failure-return-val
        TestAction::assert_eq("/z/[Symbol.search]('a')", -1),
        // coerce-string
        TestAction::assert_eq(
            indoc! {r#"
                /ring/[Symbol.search]({
                    toString: function() {
                        return 'toString value';
                    }
                });
            "#},
            4,
        ),
        // this-val-non-obj
        TestAction::assert_native_error("search.value.call()", JsNativeErrorKind::Type, ERROR),
        TestAction::assert_native_error(
            "search.value.call(undefined)",
            JsNativeErrorKind::Type,
            ERROR,
        ),
        TestAction::assert_native_error("search.value.call(null)", JsNativeErrorKind::Type, ERROR),
        TestAction::assert_native_error("search.value.call(true)", JsNativeErrorKind::Type, ERROR),
        TestAction::assert_native_error(
            "search.value.call('string')",
            JsNativeErrorKind::Type,
            ERROR,
        ),
        TestAction::assert_native_error(
            "search.value.call(Symbol.search)",
            JsNativeErrorKind::Type,
            ERROR,
        ),
        TestAction::assert_native_error("search.value.call(86)", JsNativeErrorKind::Type, ERROR),
        // u-lastindex-advance
        TestAction::assert_eq(r"/\udf06/u[Symbol.search]('\ud834\udf06')", -1),
        TestAction::assert_eq("/a/[Symbol.search](\"a\")", 0),
        TestAction::assert_eq("/a/[Symbol.search](\"ba\")", 1),
        TestAction::assert_eq("/a/[Symbol.search](\"bb\")", -1),
        TestAction::assert_eq("/u/[Symbol.search](null)", 1),
        TestAction::assert_eq("/d/[Symbol.search](undefined)", 2),
    ]);
}

#[test]
fn regular_expression_construction_independent_of_global_reg_exp() {
    let regex = "/abc/";
    run_test_actions([
        TestAction::run(regex),
        TestAction::run("RegExp = null"),
        TestAction::run(regex),
    ]);
}

#[test]
fn regexp_no_panic_on_empty_class_quantifier() {
    // Regression test for https://github.com/boa-dev/boa/issues/2718
    // `/[]*1/u.exec()` previously caused a panic in the regress crate.
    // It should return null without panicking.
    run_test_actions([TestAction::assert_eq("/[]*1/u.exec()", JsValue::null())]);
}

#[test]
fn sharing_a_compiled_pattern_keeps_regexps_independent() {
    // The compiled program is memoized by (source, flags), but everything
    // observable about a `RegExp` — `lastIndex`, identity, own properties —
    // must stay per-object. A literal in particular evaluates to a *new*
    // object every time its expression runs.
    run_test_actions([
        TestAction::run(indoc! {r#"
                function make() { return /a/g; }
                var first = make();
                var second = make();
                first.lastIndex = 0;
                first.exec('aaa');
                var firstIndex = first.lastIndex;
                var secondIndex = second.lastIndex;
                first.own = 1;
            "#}),
        TestAction::assert("first !== second"),
        TestAction::assert_eq("firstIndex", 1),
        TestAction::assert_eq("secondIndex", 0),
        TestAction::assert("second.own === undefined"),
        // Same source, different flags: a distinct compiled program.
        TestAction::assert("/a/i.test('A')"),
        TestAction::assert("!/a/.test('A')"),
        // Same source and flags reached through the constructor.
        TestAction::assert("new RegExp('a', 'i').test('A')"),
        TestAction::assert("!new RegExp('a').test('A')"),
    ]);
}

#[test]
fn memoized_patterns_still_reject_invalid_sources() {
    run_test_actions([
        TestAction::assert_native_error(
            "new RegExp('(')",
            JsNativeErrorKind::Syntax,
            "failed to create matcher: Unbalanced parenthesis",
        ),
        // A valid pattern with the same prefix must still compile.
        TestAction::assert("new RegExp('(a)').test('a')"),
    ]);
}

#[test]
fn literal_replacement_preserves_mixed_width_parts() {
    run_test_actions([
        TestAction::assert("'abc'.replace(/b/g, 'Ω') === 'aΩc'"),
        TestAction::assert("'ΩΩabc'.replace(/Ω/g, 'é') === 'ééabc'"),
        TestAction::assert("'ΩΩ'.replace(/Ω/g, 'é') === 'éé'"),
        TestAction::assert(r"'Ωab'.replace(/Ω/g, '\ud800') === '\ud800ab'"),
    ]);
}

#[test]
fn discarded_exec_updates_last_index_and_preserves_coercions() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const regexp = /(?<first>a)/dy;
            regexp.exec("ab");
            if (regexp.lastIndex !== 1) return false;
            regexp.exec("ab");
            if (regexp.lastIndex !== 0) return false;

            const match = regexp.exec("ab");
            if (match.groups.first !== "a" || match.indices[0][1] !== 1) return false;

            let coerced = false;
            const ordinary = /a/;
            ordinary.lastIndex = { valueOf() { coerced = true; return 0; } };
            ordinary.exec("a");
            if (!coerced) return false;

            const locked = /a/g;
            Object.defineProperty(locked, "lastIndex", { writable: false });
            try {
                locked.exec("a");
                return false;
            } catch (error) {
                return error instanceof TypeError;
            }
        })()
        "#,
    )]);
}

/// The baseline JIT completes a call to the original `exec` or `replace` whose
/// result is popped, and skips the `Pop`. `lastIndex` must end as the
/// interpreter leaves it, and other callees must take the general path.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn discarded_exec_and_replace_under_the_jit_match_the_interpreter() {
    use crate::{Context, Source};

    let source = r#"
        function run() {
            var global = /a/g;
            var sticky = /a/y;
            var plain = /b/;
            var own = /a/g;
            var log = [];
            own.exec = function (input) { log.push("own:" + input); };
            for (var i = 0; i < 6; i++) {
                global.exec("aaa");
                log.push(global.lastIndex);
                sticky.exec("aab");
                log.push(sticky.lastIndex);
                plain.lastIndex = 7;
                plain.exec("abc");
                log.push(plain.lastIndex);
                global.lastIndex = 2;
                "xaax".replace(global, "");
                log.push(global.lastIndex);
                "NQ_VQ NQ_VQ".replace(/NQ_VQ/g, "");
                "d1d1".replace(/d1/g, "");
            }
            own.exec("x");
            return log.join();
        }
        run();
        run();
    "#;
    let expected = "1,1,7,0,1,2,7,0,1,0,7,0,1,1,7,0,1,2,7,0,1,0,7,0,own:x";

    let mut interpreter = Context::default();
    let reference = interpreter
        .eval(Source::from_bytes(source))
        .expect("interpret");
    assert_eq!(
        reference
            .as_string()
            .expect("the script returns a string")
            .to_std_string_escaped(),
        expected
    );

    let mut jit = Context::builder().jit(true).build().expect("JIT context");
    crate::jit::configure_for_tests(&mut jit, false);
    let compiled = jit
        .eval(Source::from_bytes(source))
        .expect("compile and run");
    assert_eq!(compiled, reference);
    let stats = jit.jit_stats().expect("active JIT");
    assert!(stats.native_compilations > 0, "{stats:?}");
}
