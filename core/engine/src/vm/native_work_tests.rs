//! Tests that long built-in calls stop at the deadline and when the
//! instruction budget runs out, and that they charge the budget for their
//! work.

use std::time::{Duration, Instant};

use crate::{Context, JsValue, Source, error::EngineError, js_string};

use super::{clock_probe, native_work::WORK_UNITS_PER_INSTRUCTION};

/// How long a stopped call may take in a test. The calls in these tests take
/// seconds or longer when nothing stops them, also in a release build.
const STOPPED_WITHIN: Duration = Duration::from_secs(2);

fn eval(context: &mut Context, code: &str) -> JsValue {
    context
        .eval(Source::from_bytes(code))
        .unwrap_or_else(|error| panic!("`{code}` failed: {error}"))
}

/// Runs `call` inside `try`/`catch` and `try`/`finally` after `setup`, and
/// checks that the call ends with `expected`, that the page cannot catch it
/// and that the context runs code again afterwards.
fn assert_stops(context: &mut Context, call: &str, expected: &EngineError) {
    let start = Instant::now();
    let error = context
        .eval(Source::from_bytes(&format!(
            "try {{ try {{ {call}; }} finally {{ globalThis.finished = true; }} }} \
             catch {{ globalThis.caught = true; }}"
        )))
        .expect_err("the call must stop");
    let elapsed = start.elapsed();
    assert_eq!(error.as_engine(), Some(expected), "{call}: {error}");
    assert!(elapsed < STOPPED_WITHIN, "{call} ran for {elapsed:?}");
    context.clear_instruction_budget();
    context.replace_execution_deadline(None);
    assert_eq!(
        eval(context, "typeof caught + typeof finished"),
        JsValue::new(js_string!("undefinedundefined")),
        "{call}: the page must not catch the error"
    );
    assert_eq!(eval(context, "40 + 2"), JsValue::new(42));
}

/// Checks that `call` stops at a deadline that passes while it runs, and at
/// a budget of a few instructions.
///
/// The deadline uses the fake clock of [`clock_probe`]. The first read, by
/// the first instruction, finds it ahead. The second read finds it passed.
/// The call is the only code that runs long enough to read the clock a second
/// time, so the call itself has to read it.
fn assert_stops_at_limits(setup: &str, call: &str) {
    let mut context = Context::default();
    eval(&mut context, setup);
    context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
    clock_probe::start(Some(2));
    assert_stops(&mut context, call, &EngineError::ExecutionDeadlineExceeded);
    assert_eq!(clock_probe::finish().reads.len(), 2, "{call}");

    let mut context = Context::default();
    eval(&mut context, setup);
    context.set_instruction_budget(100);
    assert_stops(&mut context, call, &EngineError::NoInstructionsRemain);
    assert_eq!(context.instruction_budget_remaining(), None);
}

/// The instructions that `code` uses after `setup`, in a new context.
fn instructions_used(setup: &str, code: &str) -> usize {
    const BUDGET: usize = 1 << 40;
    let mut context = Context::default();
    eval(&mut context, setup);
    context.set_instruction_budget(BUDGET);
    eval(&mut context, code);
    BUDGET - context.instruction_budget_remaining().unwrap()
}

/// Checks that `work` charges `units` units of native work and `base`, which
/// has the same bytecode, charges `base_units`.
fn assert_charges(setup: &str, (base, base_units): (&str, u64), (work, units): (&str, u64)) {
    let charged = instructions_used(setup, work) - instructions_used(setup, base);
    assert_eq!(
        charged as u64,
        units / WORK_UNITS_PER_INSTRUCTION - base_units / WORK_UNITS_PER_INSTRUCTION,
        "{work} must charge {units} units, and {base} {base_units}"
    );
}

/// The steps that the regular expression engine reports to the check of a
/// match, which starts with a full interval like a new context.
fn regex_steps(pattern: &str, text: &str) -> u64 {
    let regex = regress::Regex::new(pattern).unwrap();
    let text: Vec<u8> = text.bytes().collect();
    let mut steps_left = regress::STEP_CHECK_INTERVAL as isize;
    let mut reported = 0;
    let mut check = |count| {
        reported += count;
        true
    };
    regex
        .find_from_latin1_checked(
            &text,
            0,
            regress::StepCheck {
                steps_left: &mut steps_left,
                check: &mut check,
            },
        )
        .next();
    reported
}

#[test]
fn a_regex_stops_at_a_deadline_on_the_real_clock() {
    let mut context = Context::default();
    eval(
        &mut context,
        "var re = /(a+)+$/; var s = 'a'.repeat(40) + 'b';",
    );
    context.replace_execution_deadline(Some(Instant::now() + Duration::from_millis(20)));
    assert_stops(
        &mut context,
        "re.test(s)",
        &EngineError::ExecutionDeadlineExceeded,
    );
}

#[test]
fn a_regex_that_backtracks_stops() {
    let setup = "var re = /(a+)+$/; var s = 'a'.repeat(40) + 'b';";
    assert_stops_at_limits(setup, "re.test(s)");
    // The fast paths for a discarded result, `replace` and `split`.
    assert_stops_at_limits(setup, "re.exec(s); 0");
    assert_stops_at_limits(setup, "s.replace(/(a+)+$/g, '')");
    assert_stops_at_limits(setup, "s.split(/(a+)+$/)");
    assert_stops_at_limits(setup, "[...s.matchAll(/(a+)+$/g)]");
    // A lookahead runs a match inside a match.
    assert_stops_at_limits(setup, "/(?=(a+)+$)/.test(s)");
}

#[test]
fn a_stopped_regex_leaves_last_index_unchanged() {
    let mut context = Context::default();
    eval(
        &mut context,
        "var re = /(a+)+$/g; re.lastIndex = 3; var s = 'a'.repeat(40) + 'b';",
    );
    context.set_instruction_budget(100);
    assert_stops(
        &mut context,
        "re.exec(s)",
        &EngineError::NoInstructionsRemain,
    );
    assert_eq!(eval(&mut context, "re.lastIndex"), JsValue::new(3));
}

#[test]
fn a_regex_charges_its_steps() {
    let text = format!("{}b", "a".repeat(14));
    let steps = regex_steps("(a+)+$", &text);
    let base = regex_steps("(c+)+$", &text);
    // Only the steps of whole intervals are reported and charged. The rest
    // waits for the next match.
    assert!(steps > 10_000 && base == 0, "{steps} and {base} steps");
    assert_charges(
        &format!("var s = '{text}';"),
        ("/(c+)+$/.test(s)", base),
        ("/(a+)+$/.test(s)", steps),
    );
}

#[test]
fn join_charges_the_elements_and_output_copies() {
    assert_stops_at_limits("var a = new Array(2 ** 26);", "a.join(',')");
    assert_stops_at_limits(
        "var a = [1, 2]; var sep = 'x'.repeat(2 ** 21);",
        "a.join(sep)",
    );
    let per_element = WORK_UNITS_PER_INSTRUCTION;
    assert_charges(
        "var a = new Array(1); var b = new Array(1000);",
        ("a.join(',')", per_element),
        ("b.join(',')", 1000 * per_element + 999),
    );
    assert_charges(
        "var a = [7]; var b = new Array(1000).fill(7);",
        ("a.join(',')", per_element),
        ("b.join(',')", 1000 * per_element + 1999),
    );
}

#[test]
fn json_stringify_charges_quoting_and_replacer_traversal() {
    assert_stops_at_limits("var text = 'x'.repeat(2 ** 22);", "JSON.stringify(text)");
    assert_stops_at_limits("var keys = new Array(2 ** 24);", "JSON.stringify({}, keys)");
    assert_charges(
        "var a = 'x'; var b = 'x'.repeat(1024);",
        ("JSON.stringify(a)", 4),
        ("JSON.stringify(b)", 2050),
    );
    assert_charges(
        r"var a = ''; var b = '\0'.repeat(1024);",
        ("JSON.stringify(a)", 2),
        ("JSON.stringify(b)", 8194),
    );
}

#[test]
fn json_parse_stops_in_a_long_string_and_charges_the_text() {
    assert_stops_at_limits(
        "var t = '\"' + 'x'.repeat(2 ** 22) + '\"';",
        "JSON.parse(t)",
    );
    assert_charges(
        "var t = '\"x\"'; var u = '\"' + 'x'.repeat(5000) + '\"';",
        ("JSON.parse(t)", 3),
        ("JSON.parse(u)", 5002),
    );
}

#[test]
fn json_parse_stops_while_building_a_dense_array() {
    assert_stops_at_limits(
        "var text = '[' + '1,'.repeat(2 ** 20) + '0]';",
        "JSON.parse(text)",
    );
}

#[test]
fn json_parse_stops_while_reusing_object_keys() {
    assert_stops_at_limits(
        r#"var text = '[' + '{"someKey":0},'.repeat(2 ** 18) + '{}]';"#,
        "JSON.parse(text)",
    );
}

#[test]
fn typed_array_loops_stop() {
    let setup = "var t = new Uint8Array(2 ** 26);";
    assert_stops_at_limits(setup, "t.fill(1)");
    assert_stops_at_limits(setup, "t.join(',')");
    assert_stops_at_limits(setup, "t.indexOf(1)");
    assert_stops_at_limits(setup, "t.map(Math.abs)");
}

#[test]
fn array_from_an_array_like_stops() {
    assert_stops_at_limits("var o = { length: 2 ** 30 };", "Array.from(o)");
}

#[test]
fn sort_stops_between_comparisons_and_leaves_the_array_unchanged() {
    let setup = "var a = []; for (var i = 0; i < 2 ** 17; i++) a.push((i * 7919) % 1000);";
    assert_stops_at_limits(setup, "a.sort()");

    // Collecting 1000 elements costs 1000 instructions. Sorting them takes
    // about 10,000 comparisons, which the budget does not cover.
    let mut context = Context::default();
    eval(
        &mut context,
        "var b = []; for (var i = 0; i < 1000; i++) b.push((i * 7919) % 1000);",
    );
    context.set_instruction_budget(1500);
    assert_stops(&mut context, "b.sort()", &EngineError::NoInstructionsRemain);
    assert_eq!(
        eval(&mut context, "b[1] === 919 && b[2] === 838"),
        JsValue::new(true)
    );
}
#[test]
fn fill_of_an_array_like_stops() {
    // Not an array: one `Set` for each element.
    assert_stops_at_limits(
        "var o = { length: 2 ** 30 };",
        "Array.prototype.fill.call(o, 0)",
    );
}

#[test]
fn last_index_of_stops() {
    assert_stops_at_limits("var s = 'x'.repeat(2 ** 22);", "s.lastIndexOf('yx')");
}

#[test]
fn reverse_string_search_finds_a_match_across_a_checkpoint_boundary() {
    let mut context = Context::default();
    let positions = super::NATIVE_WORK_CHUNK / 2;
    eval(
        &mut context,
        &format!(r"var s = 'x'.repeat(16) + '\uD800\uDC00' + 'x'.repeat({positions});"),
    );
    context.set_instruction_budget(super::NATIVE_WORK_CHUNK);
    for search in [
        r"s.lastIndexOf('\uD800\uDC00')",
        r"s.lastIndexOf('\uD800\uDC00', s.length - 3)",
        r"s.lastIndexOf('\uD800\uDC00', 16)",
    ] {
        assert_eq!(eval(&mut context, search), JsValue::new(16));
    }
    assert_eq!(
        eval(&mut context, r"s.lastIndexOf('\uD800\uDC00', 15)"),
        JsValue::new(-1)
    );
}

#[test]
fn a_string_search_stops_and_charges_the_code_units_it_scans() {
    let setup = "var s = 'x'.repeat(2 ** 22);";
    assert_stops_at_limits(setup, "s.indexOf('y')");
    assert_stops_at_limits(setup, "s.includes('y')");
    assert_stops_at_limits(setup, "s.split('y')");
    assert_stops_at_limits(setup, "s.replace('y', 'z')");
    assert_stops_at_limits(setup, "s.replaceAll('y', 'z')");
    assert_stops_at_limits(setup, "s.replaceAll('xy', 'z')");
    let setup = "var s = 'x'.repeat(5000);";
    // The search for `x` scans one code unit, and each search charges one more.
    assert_charges(setup, ("s.indexOf('x')", 2), ("s.indexOf('y')", 5001));
    assert_charges(setup, ("s.includes('x')", 2), ("s.includes('y')", 5001));
}

#[test]
fn string_split_charges_only_the_requested_code_units() {
    let setup = "var s = 'x'.repeat(2 ** 22);";
    assert_stops_at_limits(setup, "s.split('')");
    assert_stops_at_limits(setup, "s.split('x')");
    assert_stops_at_limits(setup, "s.split('xy')");

    let setup = "var s = 'x'.repeat(5000);";
    assert_charges(setup, ("s.split('', 1)", 1), ("s.split('', 1000)", 1000));
    assert_charges(setup, ("s.split('x', 1)", 2), ("s.split('x', 1000)", 2000));
    assert_charges(
        setup,
        ("s.split('xx', 1)", 3),
        ("s.split('xx', 1000)", 3000),
    );
}

#[test]
fn dense_slice_stops_and_charges_the_bytes_it_copies() {
    assert_stops_at_limits("var a = Array(2 ** 20).fill(1);", "a.slice()");
    assert_charges(
        "var a = [1]; var b = Array(4096).fill(1);",
        ("a.slice()", 4),
        ("b.slice()", 4096 * 4),
    );
}

#[test]
fn holey_slice_stops_during_a_large_bitmap_copy() {
    assert_stops_at_limits(
        "var a = Array(32768).fill(1); for (let i = 1; i < a.length; i += 3) delete a[i];",
        "a.slice(1)",
    );
}

#[test]
fn keyed_collection_compaction_stops_before_changing_the_collection() {
    for (constructor, insert) in [("Map", "set(i, i)"), ("Set", "add(i)")] {
        let mut context = Context::default();
        eval(
            &mut context,
            &format!(
                "var c = new {constructor}();\n\
                 for (let i = 0; i < 4096; i++) c.{insert};\n\
                 for (let i = 0; i < 2048; i++) c.delete(i);"
            ),
        );
        context.set_instruction_budget(100);
        let call = format!("var i = -1; c.{insert}");
        let error = context.eval(Source::from_bytes(&call)).unwrap_err();
        assert_eq!(error.as_engine(), Some(&EngineError::NoInstructionsRemain));
        context.clear_instruction_budget();
        assert_eq!(eval(&mut context, "c.has(-1)"), JsValue::new(false));
        assert_eq!(eval(&mut context, "c.size"), JsValue::new(2048));
        assert_eq!(
            eval(&mut context, "c.keys().next().value"),
            JsValue::new(2048)
        );
        eval(&mut context, &call);
        assert_eq!(eval(&mut context, "c.has(-1)"), JsValue::new(true));
    }
}

#[test]
fn stopped_collection_iterator_retains_its_cursor_and_lock() {
    let mut context = Context::default();
    eval(
        &mut context,
        "var m = new Map();\n\
         for (let i = 0; i <= 8192; i++) m.set(i, i);\n\
         var it = m.keys(); it.next();\n\
         for (let i = 1; i < 8192; i++) m.delete(i);",
    );
    context.set_instruction_budget(100);
    let error = context.eval(Source::from_bytes("it.next()")).unwrap_err();
    assert_eq!(error.as_engine(), Some(&EngineError::NoInstructionsRemain));
    context.clear_instruction_budget();
    eval(&mut context, "m.set(9000, 9000);");
    assert_eq!(eval(&mut context, "it.next().value"), JsValue::new(8192));
    assert_eq!(eval(&mut context, "it.next().value"), JsValue::new(9000));
    assert_eq!(eval(&mut context, "it.next().done"), JsValue::new(true));
}

#[test]
fn case_conversion_stops_and_charges_a_scan_even_for_unchanged_text() {
    assert_stops_at_limits("var s = 'x'.repeat(2 ** 22);", "s.toLowerCase()");
    assert_stops_at_limits("var s = 'Ā'.repeat(2 ** 20);", "s.toUpperCase()");
    assert_stops_at_limits("var s = 'ΣΑ'.repeat(2 ** 21);", "s.toLowerCase()");
    assert_charges(
        "var a = 'x'; var b = 'X'.repeat(1024);",
        ("a.toLowerCase()", 1),
        ("b.toLowerCase()", 2048),
    );
    assert_charges(
        "var a = 'Ā'; var b = 'Ā'.repeat(1024);",
        ("a.toLowerCase()", 2),
        ("b.toLowerCase()", 2048),
    );
    assert_charges(
        "var a = 'Σ'; var b = 'Σ'.repeat(1024);",
        ("a.toLowerCase()", 4),
        ("b.toLowerCase()", 4096),
    );
}

#[test]
fn metered_lowercasing_preserves_sigma_context_across_a_long_combining_sequence() {
    let mut context = Context::default();
    eval(
        &mut context,
        r"var marks = '\u0301'.repeat(2 ** 18); var s = 'AΣ' + marks + 'B';",
    );
    context.set_instruction_budget(1_000_000);
    assert_eq!(
        eval(&mut context, r"s.toLowerCase() === 'aσ' + marks + 'b'"),
        JsValue::new(true)
    );
}

#[test]
fn named_own_enumeration_charges_scan_and_entry_construction() {
    let setup = "var a = {}; var b = {}; for (let i = 0; i < 1024; i++) b['key' + i] = i;";
    assert_stops_at_limits(setup, "Object.keys(b)");
    assert_charges(setup, ("Object.keys(a)", 0), ("Object.keys(b)", 16 * 1024));
    assert_charges(
        setup,
        ("Object.values(a)", 0),
        ("Object.values(b)", 16 * 1024),
    );
    assert_charges(
        setup,
        ("Object.entries(a)", 0),
        ("Object.entries(b)", 80 * 1024),
    );
}

#[test]
fn replace_all_charges_literal_output() {
    assert_stops_at_limits(
        "var s = 'x'.repeat(16); var replacement = 'z'.repeat(512);",
        "s.replaceAll('x', replacement)",
    );
}

#[test]
fn string_add_charges_copies_and_reuses_existing_storage_within_budget() {
    assert_stops_at_limits("var input = 'x'.repeat(2 ** 22);", "input + 'y'");

    let mut context = Context::default();
    eval(
        &mut context,
        "var seed = 'x'.repeat(8192) + 'y'; var prefix = seed + 'w';",
    );
    context.set_instruction_budget(100);
    assert_eq!(
        eval(&mut context, "(prefix + 'z').length"),
        JsValue::new(8195)
    );
    assert_eq!(eval(&mut context, "prefix.length"), JsValue::new(8194));
}

#[test]
fn array_searches_stop_and_charge_the_elements_they_scan() {
    let setup = "var a = new Array(5000).fill(1);";
    for method in ["includes", "lastIndexOf"] {
        let miss = format!("a.{method}(2)");
        assert_stops_at_limits(setup, &miss);
        let hit = instructions_used(setup, &format!("a.{method}(1)"));
        assert_eq!(instructions_used(setup, &miss) - hit, 4999);
    }
}

#[test]
fn repeat_stops_and_charges_the_code_units_it_copies() {
    assert_stops_at_limits("", "'x'.repeat(2 ** 28)");
    assert_stops_at_limits("", "'\\u0100'.repeat(2 ** 27)");
    assert_charges("", ("'abcd'.repeat(1)", 4), ("'abcd'.repeat(1000)", 4000));
    assert_charges(
        "",
        ("'\\u0100b'.repeat(1)", 2),
        ("'\\u0100b'.repeat(1000)", 2000),
    );
}

#[test]
fn fill_stops_and_charges_the_elements_it_writes() {
    assert_stops_at_limits("var a = new Array(2 ** 26);", "a.fill(0)");
    assert_stops_at_limits("var a = new Array(2 ** 26);", "a.fill('a')");
    let setup = "var a = new Array(5000); var b = new Array(5000).fill(0);";
    assert_charges(setup, ("a.fill(0, 0, 1)", 1), ("a.fill(0, 0, 5000)", 5000));
    assert_charges(
        setup,
        ("b.fill(1.5, 0, 1)", 1),
        ("b.fill(1.5, 0, 5000)", 5000),
    );
}

#[test]
fn fill_of_a_range_keeps_the_other_elements() {
    let mut context = Context::default();
    assert_eq!(
        eval(
            &mut context,
            "[[1, 2, 3, 4].fill(0, 1, -1), [1.5, 2.5, 3.5].fill(7, 0, 1), \
             ['a', 'b', 'c'].fill(1, 1, 2), [1, 2, 3].fill(0.5, 1, 2), new Array(4).fill(1, 0, 2)]\
             .map(a => a.join()).join(' ')"
        ),
        JsValue::new(js_string!("1,0,0,4 7,2.5,3.5 a,1,c 1,0.5,3 1,1,,"))
    );
}

/// Runs `call` after `setup` and interrupts it from another thread after a
/// few milliseconds.
fn assert_interrupted(setup: &str, call: &str) {
    let mut context = Context::default();
    eval(&mut context, setup);
    let handle = context.interrupt_handle();
    let interrupter = std::thread::spawn({
        let handle = handle.clone();
        move || {
            std::thread::sleep(Duration::from_millis(20));
            handle.interrupt();
        }
    });
    let start = Instant::now();
    let error = context
        .eval(Source::from_bytes(&format!(
            "try {{ try {{ {call}; }} finally {{ globalThis.finished = true; }} }} \
             catch {{ globalThis.caught = true; }}"
        )))
        .expect_err("the call must stop");
    assert!(start.elapsed() < STOPPED_WITHIN, "{call}");
    assert_eq!(error.as_engine(), Some(&EngineError::Interrupted), "{call}");
    interrupter.join().unwrap();
    assert!(handle.is_interrupted());
    handle.clear();
    assert_eq!(
        eval(&mut context, "typeof caught + typeof finished"),
        JsValue::new(js_string!("undefinedundefined")),
        "{call}: the page must not catch the interrupt"
    );
}

#[test]
fn an_interrupt_stops_bytecode_and_built_ins() {
    assert_interrupted("", "for (;;) {}");
    assert_interrupted(
        "var re = /(a+)+$/; var s = 'a'.repeat(40) + 'b';",
        "re.test(s)",
    );
    assert_interrupted("var t = new Uint8Array(2 ** 26);", "for (;;) t.fill(1)");
}

#[test]
fn an_interrupt_stays_until_it_is_cleared() {
    let mut context = Context::default();
    let handle = context.interrupt_handle();
    assert!(!handle.is_interrupted());
    handle.interrupt();
    let error = context
        .eval(Source::from_bytes("try { 1 } catch { 2 }"))
        .expect_err("the interrupt must stop the next run");
    assert_eq!(error.as_engine(), Some(&EngineError::Interrupted));
    assert!(context.eval(Source::from_bytes("1")).is_err());
    handle.clear();
    assert_eq!(eval(&mut context, "40 + 2"), JsValue::new(42));
    // All handles share one flag.
    context.interrupt_handle().interrupt();
    assert!(handle.is_interrupted());
}

#[test]
fn an_interrupt_handle_keeps_the_requested_deadline() {
    let mut context = Context::default();
    let _handle = context.interrupt_handle();
    let deadline = Instant::now() + Duration::from_secs(60);
    assert_eq!(context.replace_execution_deadline(Some(deadline)), None);
    assert_eq!(context.replace_execution_deadline(None), Some(deadline));
    assert_eq!(context.replace_execution_deadline(None), None);
    // A deadline in the past still stops the run with the handle.
    context.replace_execution_deadline(Some(Instant::now()));
    let error = context.eval(Source::from_bytes("1")).unwrap_err();
    assert_eq!(
        error.as_engine(),
        Some(&EngineError::ExecutionDeadlineExceeded)
    );
}

#[test]
fn execution_deadline_reads_requested_deadline_without_resetting_countdowns() {
    let mut plain = Context::default();
    assert_eq!(plain.requested_execution_deadline(), None);
    assert!(!plain.has_execution_deadline());

    let outer = Instant::now() + Duration::from_secs(3600);
    assert_eq!(plain.replace_execution_deadline(Some(outer)), None);
    assert_eq!(plain.requested_execution_deadline(), Some(outer));
    assert_eq!(
        plain.eval(Source::from_bytes("1 + 1")).unwrap(),
        JsValue::new(2)
    );
    let countdown = plain.execution_deadline_check_countdown;
    assert!(countdown > 0);
    #[cfg(feature = "jit")]
    let jit_countdown = plain.preemption_countdown;
    assert_eq!(plain.requested_execution_deadline(), Some(outer));
    assert_eq!(plain.execution_deadline_check_countdown, countdown);
    #[cfg(feature = "jit")]
    assert_eq!(plain.preemption_countdown, jit_countdown);
    assert_eq!(plain.replace_execution_deadline(None), Some(outer));
    assert_eq!(plain.requested_execution_deadline(), None);
    assert!(!plain.has_execution_deadline());

    let mut context = Context::default();
    let handle = context.interrupt_handle();
    assert_eq!(context.requested_execution_deadline(), None);
    assert!(context.has_execution_deadline());
    assert_eq!(
        context.eval(Source::from_bytes("1 + 1")).unwrap(),
        JsValue::new(2)
    );
    let interrupt_countdown = context.execution_deadline_check_countdown;
    assert!(interrupt_countdown > 0);
    let synthetic_deadline = context.execution_deadline;
    assert!(synthetic_deadline.is_some());
    #[cfg(feature = "jit")]
    let interrupt_jit_countdown = context.preemption_countdown;
    assert_eq!(context.requested_execution_deadline(), None);
    assert_eq!(
        context.execution_deadline_check_countdown,
        interrupt_countdown
    );
    assert_eq!(context.execution_deadline, synthetic_deadline);
    #[cfg(feature = "jit")]
    assert_eq!(context.preemption_countdown, interrupt_jit_countdown);

    handle.interrupt();
    assert_eq!(context.requested_execution_deadline(), None);
    assert_eq!(
        context.execution_deadline_check_countdown,
        interrupt_countdown
    );
    // The preserved countdown defers the interrupt check past a short script,
    // then stops once the remaining countdown elapses.
    assert_eq!(
        context.eval(Source::from_bytes("1")).unwrap(),
        JsValue::new(1)
    );
    let err = context
        .eval(Source::from_bytes("for (let i = 0; i < 200; i++) {}"))
        .unwrap_err();
    assert_eq!(err.as_engine(), Some(&EngineError::Interrupted));
    handle.clear();

    assert_eq!(context.replace_execution_deadline(Some(outer)), None);
    assert_eq!(context.requested_execution_deadline(), Some(outer));
    assert_eq!(
        context.eval(Source::from_bytes("1 + 1")).unwrap(),
        JsValue::new(2)
    );
    let outer_countdown = context.execution_deadline_check_countdown;
    assert!(outer_countdown > 0);
    #[cfg(feature = "jit")]
    let outer_jit_countdown = context.preemption_countdown;
    assert_eq!(context.requested_execution_deadline(), Some(outer));
    assert_eq!(context.execution_deadline_check_countdown, outer_countdown);
    #[cfg(feature = "jit")]
    assert_eq!(context.preemption_countdown, outer_jit_countdown);

    let inner = outer.checked_sub(Duration::from_secs(60)).unwrap();
    assert_eq!(context.replace_execution_deadline(Some(inner)), Some(outer));
    assert_eq!(context.requested_execution_deadline(), Some(inner));
    assert_eq!(context.replace_execution_deadline(Some(outer)), Some(inner));
    assert_eq!(context.requested_execution_deadline(), Some(outer));
    assert_eq!(context.replace_execution_deadline(None), Some(outer));
    assert_eq!(context.requested_execution_deadline(), None);
    assert!(context.has_execution_deadline());

    let expired = Instant::now();
    assert_eq!(context.replace_execution_deadline(Some(expired)), None);
    assert_eq!(context.requested_execution_deadline(), Some(expired));
    let err = context.eval(Source::from_bytes("1")).unwrap_err();
    assert_eq!(
        err.as_engine(),
        Some(&EngineError::ExecutionDeadlineExceeded)
    );
    assert_eq!(context.requested_execution_deadline(), Some(expired));
}

#[test]
fn host_work_spends_the_budget_at_the_rate_of_built_ins() {
    let mut context = Context::default();
    assert_eq!(context.host_work_remaining(), None);
    assert_eq!(context.charge_host_work(u64::MAX), Ok(()));

    context.set_instruction_budget(1000);
    assert_eq!(
        context.host_work_remaining(),
        Some(1000 * WORK_UNITS_PER_INSTRUCTION)
    );
    assert_eq!(
        context.charge_host_work(10 * WORK_UNITS_PER_INSTRUCTION + 3),
        Ok(())
    );
    assert_eq!(context.instruction_budget_remaining(), Some(990));
    // The three units that are not worth an instruction count later.
    assert_eq!(
        context.host_work_remaining(),
        Some(990 * WORK_UNITS_PER_INSTRUCTION - 3)
    );

    let rest = context.host_work_remaining().unwrap();
    assert_eq!(context.charge_host_work(rest), Ok(()));
    assert_eq!(context.instruction_budget_remaining(), Some(0));
    assert_eq!(context.host_work_remaining(), Some(0));
    assert_eq!(
        context.charge_host_work(WORK_UNITS_PER_INSTRUCTION),
        Err(EngineError::NoInstructionsRemain)
    );
}

#[test]
fn host_work_stops_at_a_deadline_and_at_an_interrupt() {
    /// Work that is worth more instructions than lie between two reads of
    /// the clock.
    const LONG_WORK: u64 = 1000 * WORK_UNITS_PER_INSTRUCTION;

    let mut context = Context::default();
    context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
    assert_eq!(context.charge_host_work(LONG_WORK), Ok(()));
    context.replace_execution_deadline(Some(Instant::now()));
    assert_eq!(
        context.charge_host_work(LONG_WORK),
        Err(EngineError::ExecutionDeadlineExceeded)
    );

    let mut context = Context::default();
    let handle = context.interrupt_handle();
    assert_eq!(context.charge_host_work(LONG_WORK), Ok(()));
    handle.interrupt();
    assert_eq!(
        context.charge_host_work(LONG_WORK),
        Err(EngineError::Interrupted)
    );
    handle.clear();
    assert_eq!(context.charge_host_work(LONG_WORK), Ok(()));
}

#[test]
fn a_host_reads_the_clock_and_the_interrupt_flag_without_a_charge() {
    let mut context = Context::default();
    assert_eq!(context.check_deadline_and_interrupt(), Ok(()));

    context.set_instruction_budget(1000);
    context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
    for _ in 0..3 {
        assert_eq!(context.check_deadline_and_interrupt(), Ok(()));
    }
    assert_eq!(context.instruction_budget_remaining(), Some(1000));
    context.replace_execution_deadline(Some(Instant::now()));
    for _ in 0..3 {
        assert_eq!(
            context.check_deadline_and_interrupt(),
            Err(EngineError::ExecutionDeadlineExceeded)
        );
    }
    context.replace_execution_deadline(None);
    assert_eq!(context.check_deadline_and_interrupt(), Ok(()));

    let handle = context.interrupt_handle();
    handle.interrupt();
    for _ in 0..3 {
        assert_eq!(
            context.check_deadline_and_interrupt(),
            Err(EngineError::Interrupted)
        );
    }
    handle.clear();
    assert_eq!(context.check_deadline_and_interrupt(), Ok(()));
    assert_eq!(context.instruction_budget_remaining(), Some(1000));
}

const _: () = {
    const fn send_and_sync<T: Send + Sync>() {}
    send_and_sync::<crate::context::InterruptHandle>();
};
