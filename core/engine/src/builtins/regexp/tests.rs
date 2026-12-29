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
fn unicode_18_case_folding_handles_bmp_and_supplementary_forms() {
    run_test_actions([
        TestAction::assert(r"/^\u{1DF95}$/iu.test('ß') && /^ß$/iv.test('\u{1DF95}')"),
        TestAction::assert(r"/^[ẞ]+$/iu.test('ßẞ\u{1DF95}')"),
        TestAction::assert(r"!/^[^ß]$/iv.test('\u{1DF95}') && /^[^ß]$/iv.test('s')"),
        TestAction::assert(r"/^(.)\1$/iu.test('ß\u{1DF95}') && /^(.)\1$/iv.test('\u{1DF95}ẞ')"),
        TestAction::assert(r"!/^ß$/i.test('\u{1DF95}') && !/^ß$/iu.test('ss')"),
        TestAction::assert(r"/^\u0277$/i.test('\uA7DD') && /^[\u0277]$/i.test('\uA7DD')"),
        TestAction::assert(r"!/^\u1F80$/i.test('\u1F88') && /^\u1F80$/iu.test('\u1F88')"),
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

#[test]
fn possessive_loops_and_infallible_alts_preserve_backtracking() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const urlRe = /(((\w+):\/\/)([^\/:]*)(:(\d+))?)?([^#?]*)(\?([^#]*))?(#(.*))?/;
            // Full URL with port, query, fragment
            const m1 = urlRe.exec("http://example.com:8080/a/b?k=v#top");
            if (!m1 || m1[3] !== "http" || m1[4] !== "example.com" || m1[6] !== "8080"
                || m1[7] !== "/a/b" || m1[9] !== "k=v" || m1[11] !== "top") {
                return false;
            }
            // Colon NOT followed by digits must backtrack out of (:(\d+))?
            const m2 = urlRe.exec("http://example.com:/path?q=1#h");
            if (!m2 || m2[3] !== "http" || m2[4] !== "example.com" || m2[6] !== undefined
                || m2[7] !== ":/path" || m2[9] !== "q=1" || m2[11] !== "h") {
                return false;
            }
            // Relative path (no scheme) must backtrack out of outer optional group
            const m3 = urlRe.exec("/rel/path?x=1");
            if (!m3 || m3[1] !== undefined || m3[7] !== "/rel/path" || m3[9] !== "x=1") {
                return false;
            }
            // Scheme-like word without :// must backtrack out of outer optional group
            const m4 = urlRe.exec("foo:bar");
            if (!m4 || m4[1] !== undefined || m4[7] !== "foo:bar") {
                return false;
            }
            // Disjoint greedy vs non-greedy and lookbehind
            if (/a+?b/.exec("aaab")[0] !== "aaab") return false;
            if (/(?<=a+)b/.exec("aaab")[0] !== "b") return false;
            if ("  hi  ".replace(/^\s*|\s*$/g, "") !== "hi") return false;
            if ("plain".replace(/^\s*|\s*$/g, "") !== "plain") return false;
            return true;
        })()
        "#,
    )]);
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn fused_regexp_loops_match_interpreter() {
    use crate::{Context, Source};

    let source = r#"
        var gUrlRe = /(((\w+):\/\/)([^\/:]*)(:(\d+))?)?([^#?]*)(\?([^#]*))?(#(.*))?/;
        var gTrimRe = /^\s*|\s*$/g;
        var gGlobalRe = /ab/g;
        var gStickyRe = /ab/y;
        var gData = [
            "http://example.com:80/x?a=1#b",
            "  ab ab  ",
            "abab",
            "Ωab😀ab",
            "  no-match  ",
            "ab",
        ];

        function runVarAndLet() {
            var out = [];
            gGlobalRe.lastIndex = 0;
            gStickyRe.lastIndex = 0;

            for (var i = 0; i < 6; i++) {
                gUrlRe.exec(gData[i]);
            }
            out.push(gUrlRe.lastIndex);

            for (var i = 0; i < 6; i++) {
                gGlobalRe.exec(gData[i]);
            }
            out.push(gGlobalRe.lastIndex);

            for (let i = 0; i < 6; i++) {
                gStickyRe.exec(gData[i]);
            }
            out.push(gStickyRe.lastIndex);

            // Literal /.../g must start at lastIndex 0 each iteration
            for (var i = 0; i < 6; i++) {
                /ab/g.exec(gData[i]);
            }

            // Inclusive <= bound and non-zero start
            gGlobalRe.lastIndex = 0;
            for (let i = 2; i <= 5; i++) {
                gGlobalRe.exec(gData[i]);
            }
            out.push(gGlobalRe.lastIndex);

            // Replace with global regex and literal regex, plus live local array
            var localArr = ["  a  ", "  b  ", "  c  ", "  d  "];
            gTrimRe.lastIndex = 5;
            for (var i = 0; i < 4; i++) {
                localArr[i].replace(gTrimRe, "");
            }
            out.push(gTrimRe.lastIndex, localArr.length, localArr[0]);

            for (let i = 0; i < 4; i++) {
                localArr[i].replace(/^\s*|\s*$/g, "x");
            }

            // Multi-op loop with aliased global regexes
            gGlobalRe.lastIndex = 0;
            var gAlias = gGlobalRe;
            var a2 = ["abab", "ab", "abab", "xx"];
            for (var i = 0; i < 4; i++) {
                gGlobalRe.exec(a2[i]);
                gAlias.exec(a2[i]);
                a2[i].replace(gTrimRe, "");
                /ab/g.exec(a2[i]);
            }
            out.push(gGlobalRe.lastIndex, gTrimRe.lastIndex);

            gGlobalRe.lastIndex = 4;
            for (var i = 0; i < 4; i++) {
                a2[i].split(gGlobalRe);
                a2[i].split(/(a)/gi);
            }
            out.push(gGlobalRe.lastIndex, RegExp.lastMatch, RegExp.$1);
            for (var i = 0; i < 4; i++) {
                a2[i].match(gGlobalRe);
                a2[i].match(/(b)/gi);
            }
            out.push(gGlobalRe.lastIndex, RegExp.lastMatch, RegExp.$1);

            // A previously guarded slot can be replaced without a shape change.
            const oldSplit = String.prototype.split;
            const oldMatch = String.prototype.match;
            let splitCalls = 0, matchCalls = 0;
            function discarded() {
                for (var j = 0; j < 4; j++) {
                    a2[j].match(gGlobalRe);
                    a2[j].split(gGlobalRe);
                }
            }
            discarded();
            String.prototype.split = function() { ++splitCalls; };
            String.prototype.match = function() { ++matchCalls; };
            discarded();
            String.prototype.split = oldSplit;
            String.prototype.match = oldMatch;
            out.push(splitCalls, matchCalls);

            // Empty loop must not touch lastIndex
            gGlobalRe.lastIndex = 9;
            for (var i = 4; i < 4; i++) {
                gGlobalRe.exec(a2[i]);
            }
            out.push(gGlobalRe.lastIndex);

            return out.join(",");
        }

        [runVarAndLet(), runVarAndLet(), runVarAndLet()].join("|");
    "#;

    let mut interpreter = Context::default();
    let reference = interpreter
        .eval(Source::from_bytes(source))
        .expect("interpret");

    let mut jit = Context::builder().jit(true).build().expect("JIT context");
    crate::jit::configure_for_tests(&mut jit, false);
    let compiled = jit
        .eval(Source::from_bytes(source))
        .expect("compile and run");
    assert_eq!(compiled, reference);
    let stats = jit.jit_stats().expect("active JIT");
    assert!(stats.native_compilations > 0, "{stats:?}");
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn fused_regexp_loop_deopt_and_edge_cases_match_interpreter() {
    use crate::{Context, Source};

    let source = r#"
        function runSingleExec(re, arr, n) {
            for (var i = 0; i < n; i++) {
                re.exec(arr[i]);
            }
            return re.lastIndex;
        }

        function runMultiOp(reA, reB, arrA, arrB, n) {
            for (var i = 0; i < n; i++) {
                reA.exec(arrA[i]);
                reB.exec(arrB[i]);
                arrA[i].replace(reA, "");
            }
            return reA.lastIndex + ":" + reB.lastIndex;
        }

        function runReplace(re, arr, n) {
            for (var i = 0; i < n; i++) {
                arr[i].replace(re, "$&");
            }
            return re.lastIndex;
        }

        var log = [];

        // Warm up JIT on dense string arrays
        var reG = /a/g;
        var reS = /a/y;
        var strs = ["aa", "aa", "aa", "aa"];
        for (var w = 0; w < 3; w++) {
            log.push(runSingleExec(reG, strs, 4));
            log.push(runMultiOp(reG, reS, strs, strs, 4));
            log.push(runReplace(reG, strs, 4));
        }

        // 1. Non-string element mid-array in single-op and multi-op loops
        var trickyReA = /a/g;
        var trickyReB = /a/g;
        var mixedA = ["aa", "aa", "aa"];
        var mixedB = [
            "aa",
            { toString() { log.push("toStr:" + trickyReA.lastIndex + ":" + trickyReB.lastIndex); return "aa"; } },
            "aa",
        ];
        log.push(runMultiOp(trickyReA, trickyReB, mixedA, mixedB, 3));

        // 2. OOB array (arr.length < limit) -> undefined coerced to "undefined"
        var reUndef = /und/g;
        log.push(runSingleExec(reUndef, ["und"], 3));

        // 3. Sparse array with getter
        var sparse = ["a", , "a"];
        Object.defineProperty(sparse, 1, {
            get() { log.push("getter"); return "a"; },
            configurable: true,
        });
        var reSparse = /a/g;
        log.push(runSingleExec(reSparse, sparse, 3));

        // 4. Custom lastIndex object with valueOf side effect
        var reObjLi = /a/;
        reObjLi.lastIndex = { valueOf() { log.push("li_val"); return 0; } };
        log.push(typeof runSingleExec(reObjLi, ["a", "a"], 2));

        // 5. Sticky replace
        var reStickyRep = /a/y;
        reStickyRep.lastIndex = 0;
        log.push(runReplace(reStickyRep, ["aa", "aa"], 2));

        // 6. Own shadowing exec
        var reOwn = /a/g;
        reOwn.exec = function(s) { log.push("own:" + s); return null; };
        runSingleExec(reOwn, ["x", "y"], 2);

        // 7. Monkey-patched RegExp.prototype.exec
        var origExec = RegExp.prototype.exec;
        RegExp.prototype.exec = function(s) { log.push("protoExec:" + s); return null; };
        runSingleExec(/a/g, ["p", "q"], 2);
        RegExp.prototype.exec = origExec;

        // 8. Monkey-patched String.prototype.replace
        var origReplace = String.prototype.replace;
        String.prototype.replace = function(r, v) { log.push("protoRep:" + this + ":" + v); return ""; };
        runReplace(/a/g, ["r"], 1);
        String.prototype.replace = origReplace;

        log.join(",");
    "#;

    let mut interpreter = Context::default();
    let reference = interpreter
        .eval(Source::from_bytes(source))
        .expect("interpret");

    let mut jit = Context::builder().jit(true).build().expect("JIT context");
    crate::jit::configure_for_tests(&mut jit, false);
    let compiled = jit
        .eval(Source::from_bytes(source))
        .expect("compile and run");
    assert_eq!(compiled, reference);
    let stats = jit.jit_stats().expect("active JIT");
    assert!(stats.native_compilations > 0, "{stats:?}");
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn fused_regexp_loop_respects_loop_iteration_limit() {
    use crate::{Context, Source};

    let source = r#"
        function run(re, arr, n) {
            for (var i = 0; i < n; i++) {
                re.exec(arr[i]);
            }
            return re.lastIndex;
        }
        var re = /a/g;
        var arr = [];
        for (var i = 0; i < 40; i++) arr.push("aa");
        run(re, arr, 2);
        run(re, arr, 2);
        run(re, arr, 40);
    "#;

    let mut interpreter = Context::default();
    interpreter
        .runtime_limits_mut()
        .set_loop_iteration_limit(10);
    let interp_err = interpreter
        .eval(Source::from_bytes(source))
        .expect_err("interpreter should abort at loop limit");

    let mut jit = Context::builder().jit(true).build().expect("JIT context");
    crate::jit::configure_for_tests(&mut jit, false);
    jit.runtime_limits_mut().set_loop_iteration_limit(10);
    let jit_err = jit
        .eval(Source::from_bytes(source))
        .expect_err("JIT should abort fused regexp loop at loop limit");
    assert_eq!(jit_err.to_string(), interp_err.to_string());
}

#[test]
fn legacy_regexp_static_properties() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            // Initial empty state
            if (RegExp.input !== "" || RegExp.$_ !== "" || RegExp.lastMatch !== "" || RegExp.$1 !== "") {
                throw new Error("unexpected initial state");
            }

            // Captures, aliases, left/right context, and lastParen
            const re = /(a)(b)(?:c)(d)?(e)/;
            re.exec("xxabceyy");
            if (RegExp.input !== "xxabceyy" || RegExp.$_ !== "xxabceyy") throw new Error("input mismatch");
            if (RegExp.lastMatch !== "abce" || RegExp["$&"] !== "abce") throw new Error("lastMatch mismatch");
            if (RegExp.lastParen !== "e" || RegExp["$+"] !== "e") throw new Error("lastParen mismatch");
            if (RegExp.leftContext !== "xx" || RegExp["$`"] !== "xx") throw new Error("leftContext mismatch");
            if (RegExp.rightContext !== "yy" || RegExp["$'"] !== "yy") throw new Error("rightContext mismatch");
            if (RegExp.$1 !== "a" || RegExp.$2 !== "b" || RegExp.$3 !== "" || RegExp.$4 !== "e" || RegExp.$5 !== "") {
                throw new Error("capture mismatch");
            }

            // Failed match must not clobber legacy statics
            /zzz/.test("nothing");
            if (RegExp.lastMatch !== "abce" || RegExp.$1 !== "a") throw new Error("failed match clobbered statics");

            // Subclass match must not update legacy statics
            class SubRegExp extends RegExp {}
            const sub = new SubRegExp("(q)");
            sub.exec("qqq");
            if (RegExp.lastMatch !== "abce" || RegExp.$1 !== "a") throw new Error("subclass updated statics");

            // Discarded replace updates statics lazily
            "foo123bar".replace(/(\d+)/, "X");
            if (RegExp.input !== "foo123bar" || RegExp.lastMatch !== "123" || RegExp.$1 !== "123" || RegExp.leftContext !== "foo" || RegExp.rightContext !== "bar") {
                throw new Error("replace statics mismatch");
            }

            // RegExp.input / RegExp.$_ setter overrides only input
            RegExp.input = 42;
            if (RegExp.input !== "42" || RegExp.$_ !== "42" || RegExp.lastMatch !== "123") {
                throw new Error("input setter mismatch");
            }

            // Strict receiver check: getter throws TypeError when called with non-RegExp receiver
            let threw = false;
            try {
                Object.getOwnPropertyDescriptor(RegExp, "$1").get.call({});
            } catch (e) {
                threw = e instanceof TypeError;
            }
            if (!threw) throw new Error("receiver check did not throw TypeError");
        "#}),
        TestAction::assert("true"),
    ]);
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn fused_regexp_loops_publish_the_last_successful_match() {
    use crate::{Context, Source};

    let source = r#"
        const data = ['xabb', 'yyy', 'zzz', 'yabbb', 'z', 'z'];
        const re = /(ab+)/g;
        function scan() {
            for (var i = 0; i < 6; i++) re.exec(data[i]);
        }
        function replace() {
            for (let i = 0; i < 6; i++) data[i].replace(/(b)/g, '');
        }
        function repeat() {
            for (let i = 0; i < 20; i++) {
                /(A)(Ω)/.exec('!AΩ!');
                /missing/.exec('ignored');
            }
        }
        function result() {
            return [RegExp.input, RegExp.lastMatch, RegExp.$1, RegExp.$2,
                    RegExp.leftContext, RegExp.rightContext, re.lastIndex].join('/');
        }
        /(bad)/.exec('bad');
        scan();
        const first = result();
        replace();
        const second = result();
        repeat();
        const third = result();
        let observed;
        data[3] = { toString() { observed = result(); return 'xa'; } };
        scan();
        [first, second, third, observed, result()].join('|');
    "#;
    let expected = "yabbb/abbb/abbb//y//0|yabbb/b/b//yabb//0|!AΩ!/AΩ/A/Ω/!/!/0|xabb/abb/abb//x//0|xabb/abb/abb//x//0";
    for jit in [false, true] {
        let mut context = Context::builder().jit(jit).build().unwrap();
        if jit {
            crate::jit::configure_for_tests(&mut context, false);
        }
        let output = context.eval(Source::from_bytes(source)).unwrap();
        assert_eq!(
            output.as_string().unwrap().to_std_string_lossy(),
            expected,
            "jit={jit}"
        );
    }
}

#[test]
fn literal_replace_rejects_oversized_results_before_allocation() {
    run_test_actions([
        TestAction::run(
            r#"
            const input = "a".repeat(100_000);
            const replacement = "b".repeat(100_000);
            const re = /(a)/g;
            re.lastIndex = 10;
            function discard() { input.replace(re, replacement); }
        "#,
        ),
        TestAction::assert_native_error(
            "input.replace(/a/g, replacement)",
            JsNativeErrorKind::Range,
            "Invalid string length",
        ),
        TestAction::assert_native_error(
            "discard()",
            JsNativeErrorKind::Range,
            "Invalid string length",
        ),
        TestAction::assert("re.lastIndex === 0 && RegExp.$1 === 'a' && RegExp.rightContext === ''"),
        TestAction::assert_native_error(
            r#""Ω".repeat(100_000).replace(/Ω/gu, replacement)"#,
            JsNativeErrorKind::Range,
            "Invalid string length",
        ),
        TestAction::assert_native_error(
            r#"input.replace(/(?:)/g, "Ω".repeat(100_000))"#,
            JsNativeErrorKind::Range,
            "Invalid string length",
        ),
        // The conservative bound also covers sparse matches and misses.
        TestAction::assert("input.replace(/a+/g, replacement) === replacement"),
        TestAction::assert("input.replace(/x/g, replacement) === input"),
    ]);
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn fused_discarded_replace_checks_each_input_before_advancing_the_loop() {
    use crate::{Context, Source};

    let source = format!(
        r#"
        const data = ["a", "b", "a", "a".repeat(100_000)];
        const re = /a/g;
        const stateful = /./g;
        function scan(n) {{
            for (let i = 0; i < n; ++i) {{
                stateful.exec("123456");
                data[i].replace(re, "{}");
            }}
        }}
        for (let i = 0; i < 8; ++i) scan(3);
        stateful.lastIndex = 0;
        let error;
        try {{ scan(4); }} catch (e) {{ error = e.name + ":" + e.message; }}
        [error, stateful.lastIndex, re.lastIndex].join();
    "#,
        "b".repeat(100_000)
    );
    let mut context = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut context, false);
    let result = context.eval(Source::from_bytes(&source)).unwrap();
    assert_eq!(
        result.as_string().unwrap().to_std_string_escaped(),
        "RangeError:Invalid string length,4,0"
    );
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn fused_discarded_split_uses_the_intrinsic_splitters_legacy_statics() {
    use crate::{Context, Source};

    let source = r#"
        function Fake() {}
        Fake.prototype = RegExp.prototype;
        const re = Reflect.construct(RegExp, ["(a)"], Fake);
        function scan() {
            for (let i = 0; i < 80; ++i) "a".split(re);
        }
        scan();
        /(old)/.exec("old");
        scan();
        [RegExp.lastMatch, RegExp.$1].join();
    "#;
    for jit in [false, true] {
        let mut context = Context::builder().jit(jit).build().unwrap();
        if jit {
            crate::jit::configure_for_tests(&mut context, false);
        }
        let result = context.eval(Source::from_bytes(source)).unwrap();
        assert_eq!(
            result.as_string().unwrap().to_std_string_escaped(),
            "a,a",
            "jit={jit}"
        );
    }
}

#[test]
fn discarded_global_replace_resolves_the_final_match_only_after_success() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const global = /(a+)(.)/gu;
            global.lastIndex = 8;
            "a1-aaΩ-a🚀!".replace(global, "");
            RegExp.input = "overridden";
            "miss".replace(global, "");
        "#}),
        TestAction::assert_eq(
            "[global.lastIndex, RegExp.input, RegExp.lastMatch, RegExp.$1, RegExp.$2, RegExp.leftContext, RegExp.rightContext].join('/')",
            js_str!("0/overridden/a🚀/a/🚀/a1-aaΩ-/!"),
        ),
        TestAction::run(r#""x🚀".replace(/(?:)/gu, "");"#),
        TestAction::assert_eq(
            "[RegExp.input, RegExp.lastMatch, RegExp.leftContext, RegExp.rightContext, RegExp.$1].join('/')",
            js_str!("x🚀//x🚀//"),
        ),
    ]);
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn fused_regexp_loops_preserve_state_across_repeated_inputs() {
    use crate::{Context, Source};

    let source = r#"
        function scan(re, input, n) {
            for (var i = 0; i < n; ++i) re.exec(input);
            return [i, re.lastIndex, RegExp.$1, RegExp.leftContext].join(':');
        }
        const re = /(a+)/g;
        const empty = /()/gy;
        const out = [scan(re, 'axaa', 9), scan(re, 'axaa', 10),
                     scan(re, 'axaa', 10), scan(empty, 'abc', 100)];
        re.lastIndex = 1e20;
        out.push(scan(re, 'axaa', 1));
        re.lastIndex = 2;
        out.push(scan(re, 'axaa', 18));
        out.join('|');
    "#;
    for jit in [false, true] {
        let mut context = Context::builder().jit(jit).build().unwrap();
        if jit {
            crate::jit::configure_for_tests(&mut context, false);
        }
        let output = context.eval(Source::from_bytes(source)).unwrap();
        assert_eq!(
            output.as_string().unwrap().to_std_string_lossy(),
            "9:0:aa:ax|10:1:a:|10:4:aa:ax|100:0::|1:0::|18:1:a:",
            "jit={jit}"
        );
    }
}

#[test]
fn unicode_last_index_selects_the_character_containing_the_code_unit() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const input = 'x😀y';
            for (const re of [/(😀)/uy, /(😀)/vg]) {
                re.lastIndex = 2;
                if (!re.test(input) || re.lastIndex !== 3 || RegExp.$1 !== '😀') return false;
                re.lastIndex = 2;
                re.exec(input);
                if (re.lastIndex !== 3 || RegExp.leftContext !== 'x') return false;
            }
            const unit = /./y;
            unit.lastIndex = 2;
            if (unit.exec(input)[0] !== '\uDE00') return false;
            const lone = /./uy;
            lone.lastIndex = 1;
            if (lone.exec('x\uDE00')[0] !== '\uDE00') return false;
            lone.lastIndex = input.length;
            return lone.exec(input) === null && lone.lastIndex === 0;
        })()
    "#,
    )]);
}

#[test]
fn global_ranges_preserve_captures_case_folding_and_observable_exec() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const re = /(?<letter>a)(b)?/gi;
            const input = "x".repeat(128) + "AB a";
            re.lastIndex = 50;
            if (input.match(re).join() !== "AB,a" || re.lastIndex !== 0 ||
                RegExp.$1 !== "a" || RegExp.$2 !== "") return false;
            re.lastIndex = 99;
            if (!input.replace(re,"!").endsWith("! !") || re.lastIndex !== 0 ||
                !input.replace(re,"$<letter>-$2-$$").endsWith("A-B-$ a--$")) return false;
            if ("\u212AſKS".match(/[ks]/giu).join() !== "\u212A,ſ,K,S" ||
                "\u212AſKS".match(/k|s/gi).join() !== "K,S" ||
                !/k.z/iu.test("=".repeat(100)+"\u212AAZ") ||
                !/s.z/iu.test("=".repeat(100)+"ſAZ") ||
                !/a.z/i.test("é".repeat(100)+"AxZ")) return false;
            let calls = 0;
            class Custom extends RegExp {
                get flags(){ ++calls; return "g"; }
                exec(s){ ++calls; return super.exec(s); }
            }
            const custom = new Custom("a","g");
            if ("aba".match(custom).join() !== "a,a" || calls !== 4) return false;
            if ("aba".replace(custom,"!a") !== "!ab!a" || calls !== 8) return false;
            let r = /a/g;
            Object.defineProperty(r,"lastIndex",{writable:false});
            try { "a".match(r); return false } catch(e) { if (!(e instanceof TypeError)) return false }
            return "a".split(r).join() === ",";
        })()
        "#,
    )]);
}

#[test]
fn global_matches_preserve_latin1_spelling_and_empty_matches() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const text = "ab CD ax ab aB ab ".repeat(100);
            const result = text.match(/[a-z]+/gi);
            return result.length === 600 && result.join(" ") + " " === text &&
                "aÉz".match(/./g).join() === "a,É,z" &&
                "xyz".match(/(?:)/g).join() === ",,,";
        })()
    "#,
    )]);
}

#[test]
fn short_global_match_reuse_checks_full_text_and_preserves_last_capture() {
    run_test_actions([TestAction::assert(
        r#"
        (() => {
            const words = ["aaa","aba","aaa","abca","aéa","aéa","a".repeat(33)];
            const re = /([^ ]+)/g;
            const input = words.join(" ");
            const matches = input.match(re);
            return re.lastIndex === 0 && RegExp.$1 === words[6] && matches.join(" ") === input &&
                input.replace(re, "x") === "x x x x x x x" && RegExp.$1 === words[6];
        })()
    "#,
    )]);
}

#[test]
fn try_replace_literal_respects_exclusive_host_borrow_under_checkpoints() {
    let mut ctx = crate::Context::default();
    ctx.runtime_limits_mut().set_loop_iteration_limit(100_000);
    let pattern = ctx
        .eval(crate::Source::from_bytes(
            "const r = /a/g; r.lastIndex = 2; r",
        ))
        .unwrap();
    let re_obj = pattern.as_object().unwrap().clone();
    let input = JsValue::from(js_string!("aba"));
    let replacement = JsValue::from(js_string!("x"));
    {
        let _exclusive = re_obj.borrow_mut();
        assert!(super::RegExp::try_replace_literal(&input, &pattern, &replacement, &ctx).is_none());
    }
    let replace = super::RegExp::try_replace_literal(&input, &pattern, &replacement, &ctx).unwrap();
    assert_eq!(replace.run(&mut ctx).unwrap(), js_string!("xbx"));
    assert_eq!(
        ctx.eval(crate::Source::from_bytes("r.lastIndex")).unwrap(),
        JsValue::from(0)
    );
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn exec_length_reduction_preserves_observable_state_and_guards() {
    use crate::{Context, Source};

    let source = r#"
        const tokens = /\b(function|const|let|var|return|if|else|for|while)\b|"(?:[^"\\]|\\.)*"|\b0x[0-9a-fA-F]+\b|\b\d+\b|\/\/[^\n]*/g;
        const code = 'function x 0x3a "ab\\"c" 77 // comment\nreturn ';
        function scan() {
            let total = 0, m;
            while ((m = tokens.exec(code)) !== null) total += m[0].length;
            return total;
        }
        function lengths(re, text, initial) {
            let m;
            while ((m = re.exec(text)) !== null) initial += m[0].length;
            return [initial, m === null, re.lastIndex].join('/');
        }
        for (let i = 0; i < 8; i++) scan();
        const out = [scan(), tokens.lastIndex, RegExp.$1, RegExp.lastMatch, RegExp.rightContext];
        tokens.lastIndex = 10;
        out.push(scan(), tokens.lastIndex, RegExp.$1);
        const astral = /(🦀)/gu;
        astral.lastIndex = 1;
        out.push(lengths(astral, "🦀!🦀", 3), RegExp.$1, RegExp.leftContext);
        out.push(lengths(/a+/gy, "aaa b", 0), lengths(/a/g, "aaa", 2147483646));
        out.push(lengths(/a/g, "aaa", "start"), lengths(/bad/g, "", 1));
        const original = RegExp.prototype.exec;
        let calls = 0;
        RegExp.prototype.exec = function(s) { calls++; return original.call(this, s); };
        out.push(scan(), calls);
        RegExp.prototype.exec = original;
        const fake = { n: 0, exec() { return this.n++ === 0 ? {get 0(){ calls++; return "own"; }} : null; } };
        out.push(lengths(fake, "a", 1), calls);
        Object.defineProperty(tokens, "lastIndex", { writable: false });
        try { scan(); } catch (e) { out.push(e.name); }
        out.join('|');
    "#;
    let mut reference = Context::builder().jit(false).build().unwrap();
    let expected = reference.eval(Source::from_bytes(source)).unwrap();
    let mut context = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut context, false);
    super::fused::LENGTH_REDUCTIONS.set(0);
    let result = context.eval(Source::from_bytes(source)).unwrap();
    assert_eq!(result, expected);
    assert!(super::fused::LENGTH_REDUCTIONS.get() >= 8);
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn exec_length_reduction_leaves_empty_matches_and_limits_to_bytecode() {
    use crate::{Context, Source};

    for pattern in ["a*", "a", "(?:)"] {
        let program = format!(
            r#"
            const text = "a".repeat(100);
            const re = /{pattern}/g;
            function scan() {{
                let m, total = 0;
                while ((m = re.exec(text)) !== null) total += m[0].length;
                return total;
            }}
            scan()
        "#
        );
        let run = |jit| {
            let mut context = Context::builder().jit(jit).build().unwrap();
            if jit {
                crate::jit::configure_for_tests(&mut context, false);
            }
            context.runtime_limits_mut().set_loop_iteration_limit(12);
            context
                .eval(Source::from_bytes(&program))
                .unwrap_err()
                .to_string()
        };
        assert_eq!(run(false), run(true));
    }
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn exec_length_reduction_polls_and_publishes_only_completed_matches() {
    use super::fused::FusedMatcher;
    use crate::{Context, Source, error::EngineError};
    let mut ctx = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut ctx, false);
    let handle = ctx.interrupt_handle();
    let re = ctx
        .eval(Source::from_bytes("const re = /(a)/g; re"))
        .unwrap()
        .into_object()
        .unwrap();
    let (matcher, start, _) = FusedMatcher::from_object(&re, ctx.intrinsics()).unwrap();
    let input = js_string!("aaabaaaa");
    ctx.preemption_countdown = 3;
    handle.interrupt();
    let result = matcher
        .sum_lengths(&re, &input, start, 0, &mut ctx)
        .unwrap();
    assert!(matches!(result, Err(EngineError::Interrupted)));
    handle.clear();
    assert_eq!(
        ctx.eval(Source::from_bytes(
            "[re.lastIndex,RegExp.$1,RegExp.leftContext,RegExp.rightContext].join('/')"
        ))
        .unwrap(),
        js_string!("3/a/aa/baaaa").into()
    );
    super::fused::LENGTH_REDUCTIONS.set(0);
    let result = ctx
        .eval(Source::from_bytes(
            r#"
        const text = 'ab'.repeat(10000);
        function scan() {
            let m, sum = 0;
            while ((m = re.exec(text)) !== null) sum += m[0].length;
            return sum;
        }
        re.lastIndex = 0;
        scan() + scan() + scan()
    "#,
        ))
        .unwrap();
    assert_eq!(result, JsValue::new(30000));
    assert!(super::fused::LENGTH_REDUCTIONS.get() > 0);
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn exec_length_reduction_interrupts_inside_a_dispatch_arm() {
    use super::fused::FusedMatcher;
    use crate::{Context, Source, error::EngineError};

    let mut ctx = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut ctx, false);
    let handle = ctx.interrupt_handle();
    let re = ctx.eval(Source::from_bytes(
        r#"const re = /\b(function|for|foo|if|in|else|while)\b|"(?:[^"\\]|\\.)*"|\b0x[0-9a-fA-F]+\b|\b\d+\b|\/\/[^\n]*/g; re"#,
    )).unwrap().into_object().unwrap();
    let (matcher, start, _) = FusedMatcher::from_object(&re, ctx.intrinsics()).unwrap();
    let input = crate::JsString::from(format!("if //{}", "x".repeat(20_000)));
    ctx.preemption_countdown = 100;
    handle.interrupt();
    let result = matcher
        .sum_lengths(&re, &input, start, 0, &mut ctx)
        .unwrap();
    assert!(matches!(result, Err(EngineError::Interrupted)));
    handle.clear();
    assert_eq!(
        ctx.eval(Source::from_bytes(
            "[re.lastIndex,RegExp.$1,RegExp.lastMatch,RegExp.rightContext.length].join('/')"
        ))
        .unwrap(),
        js_string!("2/if/if/20003").into()
    );
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[test]
fn counted_exec_batch_starts_at_condition_after_increment() {
    use crate::{Context, Source};
    let mut context = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut context, false);
    super::fused::COUNTED_BATCHES.set(0);
    let result = context
        .eval(Source::from_bytes(
            r#"
        const re = /a/g;
        const text = "aaaa";
        function scan(n) {
            for (let i = 0; i < n; i++) re.exec(text);
            return re.lastIndex;
        }
        scan(13); scan(13); scan(13)
    "#,
        ))
        .unwrap();
    assert_eq!(result, JsValue::new(4));
    assert!(super::fused::COUNTED_BATCHES.get() > 0);
}
