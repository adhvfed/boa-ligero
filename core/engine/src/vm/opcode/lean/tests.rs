//! The lean handlers must give the same results as the ordinary handlers.
//!
//! Each program runs twice in a fresh context, once with the lean handlers and once without.
//! The two runs must agree on the result, on the budget left, and on where a limit stops them.
//! The programs use the edge cases of each value type. The tests also count how often each lean
//! handler did the work and how often it passed the instruction on, so a test cannot pass
//! without reaching the fast path. A last test breaks each lean handler on purpose and checks
//! that the comparison notices.

use std::time::{Duration, Instant};

use cow_utils::CowUtils;
use std::cell::Cell;
use std::fmt::Write;

use boa_gc::{Finalize, Trace};

use super::testing;
use crate::{Context, JsData, JsObject, JsValue, Source, js_string};

/// Whether the collector runs at every allocation. Then each test does less, so that it
/// finishes in about a minute.
const STRESS: bool = cfg!(feature = "gc-stress");

#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    result: String,
    remaining: Option<usize>,
    countdown: u8,
}

#[derive(Clone, Copy, Debug)]
enum Limits {
    None,
    /// An instruction budget, and a deadline check that never fires.
    Metered(usize),
    /// A limit on the loop iterations of each frame.
    Loops(u64),
}

const PRELUDE: &str = r#"
function show(v) {
  if (typeof v === 'string') return JSON.stringify(v);
  if (Object.is(v, -0)) return '-0';
  if (typeof v === 'bigint') return v + 'n';
  if (typeof v === 'symbol') return 'symbol';
  if (typeof v === 'function') return 'function';
  if (v !== null && typeof v === 'object') return Array.isArray(v) ? '[' + v.map(show).join(',') + ']' : 'object';
  return String(v);
}
function attempt(f) {
  try { return show(f()); } catch (e) { return 'throws ' + (e && e.name); }
}
var out = [];
function emit(v) { out.push(v); }
"#;

fn run(program: &str, lean: bool, limits: Limits) -> Outcome {
    testing::set_enabled(lean);
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    // With `annex-b`, `dda` is an object with `[[IsHTMLDDA]]`. Without it, an ordinary object.
    #[cfg(feature = "annex-b")]
    let dda = JsObject::from_proto_and_data(None, crate::builtins::is_html_dda::IsHTMLDDA);
    #[cfg(not(feature = "annex-b"))]
    let dda = JsObject::with_null_proto();
    context
        .register_global_property(
            js_string!("dda"),
            JsValue::from(dda),
            crate::property::Attribute::all(),
        )
        .expect("global");
    if let Limits::Metered(budget) = limits {
        context.set_instruction_budget(budget);
        context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
    }
    if let Limits::Loops(limit) = limits {
        context.runtime_limits_mut().set_loop_iteration_limit(limit);
    }
    // With the collector running at every allocation, the programs get fewer values.
    let filtered;
    let program = if STRESS {
        filtered = program.cow_replace(
                "// Constants in an array literal",
                "values = values.filter(function (v, i) { return i % 3 == 0 || i == 24; });\n// Constants in an array literal",
            );
        filtered.cow_replace("ints.length", "Math.min(ints.length, 8)")
    } else {
        std::borrow::Cow::Borrowed(program)
    };
    let source = format!("{PRELUDE}\n{program}\n;out.join('\\n');");
    let result = match context.eval(Source::from_bytes(&source)) {
        Ok(value) => value.to_string(&mut context).map_or_else(
            |error| format!("string conversion failed: {error}"),
            |text| text.to_std_string_escaped(),
        ),
        Err(error) => format!("uncaught: {error}"),
    };
    let outcome = Outcome {
        result,
        remaining: context.instruction_budget_remaining(),
        countdown: context.execution_deadline_check_countdown,
    };
    testing::set_enabled(true);
    outcome
}

/// Runs a program with and without the lean handlers and compares everything that is visible.
fn assert_same(program: &str) {
    let all = [
        Limits::None,
        Limits::Metered(usize::MAX / 2),
        Limits::Loops(40),
    ];
    for limits in if STRESS { &all[1..2] } else { &all[..] } {
        let reference = run(program, false, *limits);
        let lean = run(program, true, *limits);
        assert_eq!(lean, reference, "limits {limits:?}\nprogram:\n{program}");
    }
}

/// Like `assert_same`, with budgets that run out in the middle of the program.
fn assert_same_when_stopped(program: &str, budgets: impl IntoIterator<Item = usize>) {
    for budget in budgets {
        let limits = Limits::Metered(budget);
        let reference = run(program, false, limits);
        let lean = run(program, true, limits);
        assert_eq!(lean, reference, "budget {budget}\nprogram:\n{program}");
    }
}

const EDGE_VALUES: &str = r#"
var values = [0, -0, 1, -1, 2, 31, 32, 33, 2147483647, -2147483648, 2147483648, 4294967295, 4294967296,
  0.5, -0.5, 1.5, 4503599627370496.5, 9007199254740992, 3.0000000000000004, 1e21, 1e-7,
  NaN, Infinity, -Infinity, '', '0', '1', 'a', '-0', ' 12 ', '1e3', true, false, null, undefined,
  {}, [], [1], [1, 2], { valueOf() { return 7; } }, { valueOf() { return -0; } },
  { toString() { return 'x'; } }, { valueOf() { throw new RangeError('boom'); } }, 10n, -1n, 0n,
  function () {}, new Number(3), new String('s'), dda];
// Constants in an array literal are numbers that may not be stored as 32-bit integers. These are.
var ints = [0, 1, -1, 2, 5, 31, 32, 33, 2147483647, -2147483648, 255, -256].map(function (x) { return x | 0; });
"#;

#[test]
fn binary_operators_on_edge_values() {
    testing::take_counts();
    for (name, operator) in [
        ("add", "+"),
        ("sub", "-"),
        ("mul", "*"),
        ("div", "/"),
        ("mod", "%"),
        ("and", "&"),
        ("or", "|"),
        ("xor", "^"),
        ("shl", "<<"),
        ("shr", ">>"),
        ("ushr", ">>>"),
        ("lt", "<"),
        ("le", "<="),
        ("gt", ">"),
        ("ge", ">="),
        ("seq", "==="),
        ("sne", "!=="),
        ("eq", "=="),
        ("ne", "!="),
        ("coalesce", "??"),
    ] {
        let program = format!(
            r#"{EDGE_VALUES}
            var f = function (a, b) {{ var r = a {operator} b; return r; }};
            var g = function (a, b) {{ var r; if (a {operator} b) r = 1; else r = 2; return r; }};
            for (var i = 0; i < values.length; i++)
              for (var j = 0; j < values.length; j++) {{
                emit('{name} ' + i + ' ' + j + ' ' + attempt(function () {{ return f(values[i], values[j]); }})
                  + ' ' + attempt(function () {{ return g(values[i], values[j]); }}));
              }}
            for (var i = 0; i < ints.length; i++)
              for (var j = 0; j < ints.length; j++) {{
                emit('{name} int ' + i + ' ' + j + ' ' + attempt(function () {{ return f(ints[i], ints[j]); }})
                  + ' ' + attempt(function () {{ return g(ints[i], ints[j]); }}));
              }}"#
        );
        assert_same(&program);
    }
}

fn increment_and_decrement_on_edge_values_program() -> String {
    format!(
        r#"{EDGE_VALUES}
        for (var i = 0; i < values.length; i++) {{
          emit(i + ' ' + attempt(function () {{ var x = values[i]; x++; return x; }})
            + ' ' + attempt(function () {{ var x = values[i]; x--; return x; }})
            + ' ' + attempt(function () {{ var x = values[i]; return [x++, x]; }})
            + ' ' + attempt(function () {{ var x = values[i]; return [--x, x]; }}));
        }}"#
    )
}

#[test]
fn increment_and_decrement_on_edge_values() {
    assert_same(&increment_and_decrement_on_edge_values_program());
}

fn truthiness_jumps_on_edge_values_program() -> String {
    format!(
        r#"{EDGE_VALUES}
        var h = function (a) {{ var r = ''; if (a) r += 't'; else r += 'f'; if (!a) r += 'n'; r += a ? 'y' : 'z';
          r += (a && 'and') + (a || 'or'); while (a) {{ r += 'w'; break; }} return r; }};
        for (var i = 0; i < values.length; i++) emit(i + ' ' + attempt(function () {{ return h(values[i]); }}));"#
    )
}

#[test]
fn truthiness_jumps_on_edge_values() {
    assert_same(&truthiness_jumps_on_edge_values_program());
}

fn this_in_every_kind_of_function_program() -> String {
    String::from(
        r#"
        var receivers = [undefined, null, 0, -0, 5, 'str', true, 10n, Symbol.iterator, {}, [], function () {}, dda];
        function sloppy() { return this; }
        function strict() { 'use strict'; return this; }
        function sloppyTwice() { var a = this; var b = this; return [a === b, typeof a]; }
        function strictTwice() { 'use strict'; var a = this; var b = this; return [a === b, typeof a]; }
        function withEval() { return eval('this'); }
        function withArrow() { return (() => this)(); }
        function withClosure() { var self = this; return function () { return self; }; }
        class C { m() { return this; } static s() { return this; } get g() { return this; } }
        var arrowAtTop = () => this;
        var fs = [sloppy, strict, sloppyTwice, strictTwice, withEval, withArrow, withClosure, function () { return C.prototype.m.call(this); }, C.s];
        for (var k = 0; k < fs.length; k++)
          for (var i = 0; i < receivers.length; i++)
            for (var n = 0; n < 3; n++)
              emit(k + ' ' + i + ' ' + n + ' ' + attempt(function () {
                var r = fs[k].call(receivers[i]);
                return typeof r === 'function' && k === 6 ? r() : r;
              }));
        emit(attempt(function () { return arrowAtTop() === globalThis; }));
        emit(attempt(function () { return new C().g === undefined; }));
        emit(attempt(function () { var o = new C(); return o.m() === o; }));
        emit(attempt(function () { var o = { f: sloppy }; return o.f() === o; }));
    "#,
    )
}

#[test]
fn this_in_every_kind_of_function() {
    assert_same(&this_in_every_kind_of_function_program());
}

fn arguments_present_missing_and_extra_program() -> String {
    format!(
        r#"{EDGE_VALUES}
        function two(a, b) {{ return [a, b]; }}
        function three(a, b, c) {{ 'use strict'; return [c, b, a]; }}
        function sloppyArgs(a, b) {{ a = 5; return [arguments[0], b]; }}
        for (var i = 0; i < values.length; i++) {{
          emit(i + ' ' + attempt(function () {{ return two(values[i]); }})
            + ' ' + attempt(function () {{ return two(); }})
            + ' ' + attempt(function () {{ return two(values[i], values[0], values[1]); }})
            + ' ' + attempt(function () {{ return three(values[i]); }})
            + ' ' + attempt(function () {{ return three(values[i], values[i], values[i]); }})
            + ' ' + attempt(function () {{ return sloppyArgs(values[i], 1); }}));
        }}"#
    )
}

#[test]
fn arguments_present_missing_and_extra() {
    assert_same(&arguments_present_missing_and_extra_program());
}

fn statements_that_use_the_other_jumps_program() -> String {
    format!(
        r#"{EDGE_VALUES}
        function* gen(n) {{ for (var i = 0; i < n; i++) {{ try {{ yield i; }} finally {{ emit('fin' + i); }} }} }}
        class A {{ constructor(x) {{ this.x = x; }} }}
        class B extends A {{ constructor(x) {{ super(x); this.y = this.x; }} }}
        for (var i = 0; i < values.length; i++) {{
          emit(i + ' ' + attempt(function () {{ var r = []; for (var v of [values[i], 1, 2]) r.push(show(v)); return r; }})
            + ' ' + attempt(function () {{ var r = []; for (var k in values[i]) r.push(k); return r; }})
            + ' ' + attempt(function () {{ var [a, b = 5] = [values[i]]; return [a, b]; }})
            + ' ' + attempt(function () {{ var {{ x, ...rest }} = values[i]; return [x, rest]; }})
            + ' ' + attempt(function () {{ try {{ throw values[i]; }} catch (e) {{ return show(e); }} finally {{ emit('f'); }} }})
            + ' ' + attempt(function () {{ var u; var w = void 0; var t = this; return [u, w, t === globalThis, typeof t]; }})
            + ' ' + attempt(function () {{ var x = {{}}; x = 1.1; x = {{}}; x = 2; x = 'a'; x = 0.5; return x; }})
            + ' ' + attempt(function () {{ return new B(values[i]).y; }})
            + ' ' + attempt(function () {{ return (function () {{ 'use strict'; var t = this; var s = typeof t; return [s, t === values[i]]; }}).call(values[i]); }})
            + ' ' + attempt(function () {{ return (function () {{ var t = this; var s = typeof t; return [s, t === values[i]]; }}).call(values[i]); }}));
        }}
        emit(attempt(function () {{ var r = []; for (var v of gen(4)) r.push(v); return r; }}));
        emit(attempt(function () {{ var r = []; for (var v of gen(4)) {{ r.push(v); if (v == 1) break; }} return r; }}));"#
    )
}

#[test]
fn statements_that_use_the_other_jumps() {
    assert_same(&statements_that_use_the_other_jumps_program());
}

fn constants_and_moves_program() -> String {
    String::from(
        r#"
        function f(n) {
          var a = 0, b = 1, c = -1, d = 127, e = -128, g = 128, h = 32767, i = -32768, j = 32768,
              k = 2147483647, l = -2147483648, m = 2147483648, o = 0.5, p = 0.1, q = 1.5e300,
              r = true, s = false, t = null, u = undefined, v = -0, w = NaN, x = Infinity, y = 'str', z = {};
          var moved = a; moved = b; moved = c; moved = z; moved = y; moved = z; moved = r; moved = u;
          var swap1 = z, swap2 = y; var tmp = swap1; swap1 = swap2; swap2 = tmp;
          return [a, b, c, d, e, g, h, i, j, k, l, m, o, p, q, r, s, t, u, v, w, x, y, typeof z, moved, swap1, swap2 === z, n];
        }
        for (var n = 0; n < 12; n++) emit(attempt(function () { return f(n); }));
    "#,
    )
}

/// A register that holds an object, a string, a symbol or a bigint gets overwritten by the
/// result of each instruction, which must release the old value.
fn overwriting_heap_references_program() -> String {
    let mut functions = Vec::new();
    for operator in [
        "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", ">>>", "<", "<=", ">", ">=", "===",
        "!==", "==", "!=", "??", "&&", "||",
    ] {
        functions.push(format!(
            "function (a, b) {{ var o = {{}}; var s = 'text'; var y = Symbol(); var n = 5n; o = a {operator} b; s = a {operator} b; y = a {operator} b; n = a {operator} b; return [typeof o, show(o), typeof s, typeof y, typeof n]; }}"
        ));
    }
    for body in [
        "o = a | 0",
        "o = a & 4294967295",
        "o = !a",
        "o = a",
        "o = undefined",
        "o = null",
        "o = true",
        "o = false",
        "o = 0",
        "o = 1",
        "o = 100",
        "o = 1000",
        "o = 100000",
        "o = 0.5",
        "o = 1.1",
        "o = a; o++",
        "o = a; o--",
        "o = arguments[0]",
        "o = this",
        "o = b",
        "if (a) o = 1; else o = 2",
        "o = a ? b : 0",
    ] {
        functions.push(format!(
            "function (a, b) {{ var o = {{}}; {body}; return [typeof o, show(o)]; }}"
        ));
        functions.push(format!(
            "function (a, b) {{ 'use strict'; var o = []; {body}; return [typeof o, show(o)]; }}"
        ));
    }
    format!(
        r#"{EDGE_VALUES}
        var fs = [{}];
        for (var k = 0; k < fs.length; k++)
          for (var i = 0; i < 14; i++)
            emit(k + ' ' + i + ' ' + attempt(function () {{ return fs[k].call({{ marker: 1 }}, values[i], ints[i % ints.length]); }})
              + attempt(function () {{ return fs[k].call({{ marker: 1 }}, ints[i % ints.length], ints[(i + 3) % ints.length]); }}));"#,
        functions.join(",\n")
    )
}

#[test]
fn overwriting_heap_references() {
    assert_same(&overwriting_heap_references_program());
}

#[test]
fn constants_and_moves() {
    assert_same(&constants_and_moves_program());
}

#[test]
fn loops_and_calls_in_metered_mode_stop_at_the_same_instruction() {
    let program = r#"
        function body(i, acc) { var x = i * 3 - 1; if (x > 10) acc = acc + x; else acc = acc - 1; return acc | 0; }
        var acc = 0;
        for (var i = 0; i < 60; i++) { acc = body(i, acc); if (acc < -5) acc += this ? 1 : 2; }
        emit(acc);
    "#;
    assert_same(program);
    assert_same_when_stopped(program, (0..400).step_by(7).chain([1000, 2000, 4000, 8000]));
}

#[test]
fn programs_of_the_engine_tests_agree() {
    if STRESS {
        // The engine runs these programs with the collector at every allocation in its own tests.
        return;
    }
    let sources = [
        include_str!("../../../tests/caught_errors/cases.js"),
        include_str!("../../../tests/property_flags/cases.js"),
        include_str!("../../../tests/eval_scopes/cases.js"),
    ];
    for source in sources {
        let program =
            format!("{source}\n;emit(typeof RESULT === 'undefined' ? 'none' : String(RESULT));");
        assert_same(&program);
    }
}

/// A small generator for programs of arithmetic, comparisons and branches over edge values.
struct Random(u64);

impl Random {
    fn next(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % bound as u64) as usize
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.next(items.len())]
    }
}

const LITERALS: &[&str] = &[
    "0",
    "-0",
    "1",
    "-1",
    "2",
    "7",
    "100",
    "127",
    "-128",
    "32767",
    "2147483647",
    "-2147483648",
    "2147483648",
    "0.5",
    "-1.5",
    "NaN",
    "Infinity",
    "'3'",
    "''",
    "'a'",
    "true",
    "false",
    "null",
    "undefined",
    "10n",
    "({})",
    "[]",
    "({valueOf(){return 4}})",
];
const OPERATORS: &[&str] = &[
    "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", ">>>", "<", "<=", ">", ">=", "===", "!==",
    "==", "!=", "&&", "||", "??",
];

fn random_expression(random: &mut Random, depth: usize) -> String {
    let variables = ["a", "b", "c", "d"];
    if depth == 0 || random.next(4) == 0 {
        return if random.next(2) == 0 {
            random.pick(&variables).to_owned()
        } else {
            random.pick(LITERALS).to_owned()
        };
    }
    match random.next(8) {
        0 => format!(
            "({}{})",
            random.pick(&["++", "--", "-", "+", "!", "~"]),
            random.pick(&variables)
        ),
        1 => format!(
            "({}{})",
            random.pick(&variables),
            random.pick(&["++", "--"])
        ),
        2 => format!(
            "({} ? {} : {})",
            random_expression(random, depth - 1),
            random_expression(random, depth - 1),
            random_expression(random, depth - 1)
        ),
        _ => format!(
            "({} {} {})",
            random_expression(random, depth - 1),
            random.pick(OPERATORS),
            random_expression(random, depth - 1)
        ),
    }
}

fn random_program(seed: u64) -> String {
    let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut statements = String::new();
    for _ in 0..(3 + random.next(6)) {
        let variable = random.pick(&["a", "b", "c", "d"]);
        match random.next(5) {
            0 => writeln!(
                statements,
                "{variable} = {};",
                random_expression(&mut random, 3)
            ),
            1 => {
                writeln!(
                    statements,
                    "if ({}) {{ {variable} = {}; }} else {{ {} }}",
                    random_expression(&mut random, 2),
                    random_expression(&mut random, 2),
                    format_args!(
                        "{} = {};",
                        random.pick(&["a", "b", "c", "d"]),
                        random_expression(&mut random, 2)
                    )
                )
            }
            2 => {
                writeln!(
                    statements,
                    "for (var i = 0; i < {}; i++) {{ {variable} = {}; if ({}) break; }}",
                    1 + random.next(12),
                    random_expression(&mut random, 2),
                    random_expression(&mut random, 1)
                )
            }
            3 => writeln!(statements, "r.push({});", random_expression(&mut random, 3)),
            _ => {
                writeln!(
                    statements,
                    "{variable} = {variable} {} {};",
                    random.pick(OPERATORS),
                    random.pick(LITERALS)
                )
            }
        }
        .expect("writing to a string cannot fail");
    }
    let mode = if random.next(2) == 0 {
        "'use strict';"
    } else {
        ""
    };
    format!(
        r#"function f(a, b, c, d) {{ {mode} var r = []; try {{
{statements} r.push(a, b, c, d); }} catch (e) {{ r.push('throws ' + e.name); }} return r; }}
var inputs = [{}, {}, {}];
for (var round = 0; round < 3; round++) {{
  for (var k = 0; k < inputs.length; k++) {{
    emit(round + ' ' + k + ' ' + attempt(function () {{ return f(inputs[k], {}, {}, {}); }}));
  }}
}}"#,
        random.pick(LITERALS),
        random.pick(LITERALS),
        random.pick(LITERALS),
        random.pick(LITERALS),
        random.pick(LITERALS),
        random.pick(LITERALS),
    )
}

#[test]
fn random_programs_agree() {
    let seeds = if STRESS { 30 } else { 400 };
    for seed in 1..=seeds {
        let program = random_program(seed);
        assert_same(&program);
        if seed % (seeds / 10) == 0 {
            assert_same_when_stopped(&program, [5, 17, 60, 250, 900]);
        }
    }
}

/// Every lean handler must have done the work on some program of these tests, and must have
/// passed an instruction on to the ordinary handler on another.
#[test]
fn every_lean_handler_is_reached() {
    testing::take_counts();
    binary_operators_on_edge_values();
    increment_and_decrement_on_edge_values();
    truthiness_jumps_on_edge_values();
    this_in_every_kind_of_function();
    arguments_present_missing_and_extra();
    constants_and_moves();
    overwriting_heap_references();
    statements_that_use_the_other_jumps();
    random_programs_agree();
    let (hits, misses) = testing::take_counts();
    let replaced = testing::take_replaced();
    let mut missing = Vec::new();
    for opcode in testing::lean_opcodes() {
        if hits[opcode.encode() as usize] == 0 {
            missing.push(format!("{} never did the work", opcode.as_str()));
        }
        if testing::can_replace(opcode) && replaced[opcode.encode() as usize] == 0 {
            missing.push(format!(
                "{} never overwrote a heap reference",
                opcode.as_str()
            ));
        }
        if testing::can_pass_on(opcode) && misses[opcode.encode() as usize] == 0 {
            missing.push(format!(
                "{} never passed an instruction on",
                opcode.as_str()
            ));
        }
    }
    assert!(missing.is_empty(), "{missing:#?}");
}

/// A program with a loop of 30 iterations. A limit of 40 loop iterations lets it finish, and
/// stops it if the loop counts more than once for each iteration.
const LOOP_PROGRAM: &str = "for (var i = 0; i < 30; i++) { emit(i); }";

/// A lean handler that gives a wrong result must make the comparison fail.
///
/// With `--nocapture`, the test prints the program that noticed each wrong result.
#[test]
fn a_broken_lean_handler_is_noticed() {
    if STRESS {
        // This test checks the comparisons, not the collector. It takes too long with the
        // collector at every allocation.
        return;
    }
    let mut programs = vec![
        ("this", this_in_every_kind_of_function_program()),
        ("statements", statements_that_use_the_other_jumps_program()),
        ("constants", constants_and_moves_program()),
        ("overwrite", overwriting_heap_references_program()),
        ("truthiness", truthiness_jumps_on_edge_values_program()),
        ("inc/dec", increment_and_decrement_on_edge_values_program()),
        ("arguments", arguments_present_missing_and_extra_program()),
    ];
    programs.extend((1..=if STRESS { 8 } else { 60 }).map(|seed| ("random", random_program(seed))));
    let mut survivors = Vec::new();
    for opcode in testing::lean_opcodes() {
        testing::set_mutant(Some(opcode));
        // A wrong result can also break an invariant of the engine and make it panic. That
        // counts as noticed too.
        let noticed = std::panic::catch_unwind(|| {
            let limits = Limits::Metered(50_000);
            if let Some((label, _)) = programs
                .iter()
                .find(|(_, program)| run(program, true, limits) != run(program, false, limits))
            {
                Some(*label)
            } else if run(LOOP_PROGRAM, true, Limits::Loops(40))
                != run(LOOP_PROGRAM, false, Limits::Loops(40))
            {
                Some("loop limit")
            } else if binary_operators_noticed() {
                Some("binary operators")
            } else {
                None
            }
        })
        .unwrap_or(Some("panic"));
        testing::set_mutant(None);
        eprintln!("NOTICED {} by {noticed:?}", opcode.as_str());
        if noticed.is_none() {
            survivors.push(opcode.as_str());
        }
    }
    assert!(
        survivors.is_empty(),
        "no test noticed a wrong result of {survivors:?}"
    );
}

/// One program of every binary operator on a few values.
fn binary_operators_noticed() -> bool {
    let functions: Vec<String> = [
        "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", ">>>", "<", "<=", ">", ">=", "===",
        "!==", "==", "!=", "??", "&&", "||",
    ]
    .iter()
    .flat_map(|operator| {
        [
            format!("function (a, b) {{ var r = a {operator} b; sink = r; return r; }}"),
            format!("function (a, b) {{ var r = 0; if (a {operator} b) r = 1; else r = 2; sink = r; return r; }}"),
        ]
    })
    .collect();
    let program = format!(
        r#"{EDGE_VALUES}
        var sink;
        var ops = [{}];
        for (var k = 0; k < ops.length; k++)
          for (var i = 0; i < 12; i++) for (var j = 0; j < 12; j++)
            emit(k + ' ' + attempt(function () {{ return ops[k](values[i], values[j]); }}) + attempt(function () {{ return ops[k](ints[i], ints[j]); }}));"#,
        functions.join(",\n")
    );
    let limits = Limits::Metered(500_000_000);
    let reference = run(&program, false, limits);
    assert!(
        !reference.result.starts_with("uncaught"),
        "{}",
        reference.result
    );
    run(&program, true, limits) != reference
}

thread_local! {
    /// How many probe objects the collector has freed.
    static FREED: Cell<usize> = const { Cell::new(0) };
}

/// Counts when it is dropped.
struct Counter;

impl Drop for Counter {
    fn drop(&mut self) {
        FREED.set(FREED.get() + 1);
    }
}

/// An object that counts when the collector frees it.
#[derive(Trace, Finalize, JsData)]
struct Probe {
    #[unsafe_ignore_trace]
    _counter: Counter,
}

/// A register that held the only reference to an object gets overwritten by the result of each
/// instruction. The collector must be able to free the object afterwards. A lean handler that
/// forgot the old value instead of dropping it would keep the object alive.
#[test]
fn an_object_that_a_register_held_is_freed_after_the_register_is_overwritten() {
    let expressions = [
        "a + b",
        "a - b",
        "a * b",
        "a / b",
        "a % b",
        "a & b",
        "a | b",
        "a ^ b",
        "a << b",
        "a >> b",
        "a >>> b",
        "a < b",
        "a <= b",
        "a > b",
        "a >= b",
        "a === b",
        "a !== b",
        "a == b",
        "a != b",
        "!a",
        "a | 0",
        "a & 4294967295",
        "++a",
        "--a",
        "a++",
        "a--",
        "1",
        "0",
        "true",
        "false",
        "null",
        "undefined",
        "100",
        "1000",
        "100000",
        "0.5",
        "1.1",
        "a",
        "arguments[0]",
        "arguments[5]",
        "this",
        "-1",
        "a ? b : a",
        "a && b",
        "a || b",
        "a ?? b",
        "b",
    ];
    for lean in [true, false] {
        for expression in expressions {
            testing::set_enabled(lean);
            FREED.set(0);
            let mut context = Context::default();
            #[cfg(feature = "jit")]
            context.disable_jit();
            let probe = JsObject::from_proto_and_data(None, Probe { _counter: Counter });
            context
                .register_global_property(
                    js_string!("thing"),
                    JsValue::from(probe),
                    crate::property::Attribute::all(),
                )
                .expect("global");
            let program = format!(
                "(function (a, b) {{ var o = thing; thing = undefined; o = {expression}; return 1; }}).call({{}}, 3, 4);"
            );
            context
                .eval(Source::from_bytes(&program))
                .expect("the program runs");
            boa_gc::force_collect();
            assert_eq!(
                FREED.get(),
                1,
                "the object was not freed after `o = {expression}` with lean={lean}"
            );
            drop(context);
            testing::set_enabled(true);
        }
    }
}
