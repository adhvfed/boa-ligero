//! Tests of the execution deadline with fused interpreter paths.
//!
//! A fused run may end after the point where the interpreter would read the
//! clock, and the next instruction then reads it. These tests use a fake clock
//! that counts the reads, so they do not depend on the speed of the machine.

use std::time::{Duration, Instant};

use super::metering_tests::{
    activity_of, assert_every_budget_matches, assert_fused_matches_canonical, clock_reads_of,
    eval_and_run_jobs, run_until_the_deadline_passes,
};
use crate::{Context, Source, vm::MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS};

const BLOCKS: &str = r#"
    globalThis.compute = function (value, factor) {
        let sum = 0;
        for (let left = 30; left > 0; --left) {
            const product = value * factor;
            const difference = product - left;
            const mixed = (difference << 1) ^ 5;
            sum += mixed;
        }
        return sum;
    };
"#;

const CALLS: &str = r#"
    const point = {
        x: 3,
        y: 4,
        norm() { return this.x + this.y; },
        scale(k) { return this.norm() * k; },
    };
    function Base(a, b) { this.a = a; this.b = b; }
    function Wrapper(a, b) { Base.apply(this, arguments); }
    globalThis.drive = function (n) {
        let total = 0;
        for (let i = 0; i < n; i++) {
            const made = new Wrapper(i, i + 1);
            total += point.scale(i) + point.norm() + made.a + made.b;
        }
        return total;
    };
"#;

/// A script of each kind: its name, its setup and the call that runs.
const PROGRAMS: [(&str, &str, &str); 7] = [
    (
        "tight loop",
        "globalThis.run = function (n) { let s = 0; for (let i = 0; i < n; i++) { s += i; } return s; };",
        "run(1500)",
    ),
    ("register blocks", BLOCKS, "compute(7, 3) + compute(2, 5)"),
    ("planned calls", CALLS, "drive(120)"),
    (
        "regular expressions",
        r#"globalThis.search = function (n) {
            let found = 0;
            const pattern = /a(b+)c/;
            for (let i = 0; i < n; i++) { if (pattern.test("xxabbbc" + i)) found++; }
            return found;
        };"#,
        "search(150)",
    ),
    (
        "recursion",
        "globalThis.fib = function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); };",
        "fib(13)",
    ),
    (
        "jobs",
        r#"globalThis.chain = function (n) {
            let p = Promise.resolve(0);
            for (let i = 0; i < n; i++) { p = p.then((v) => v + 1); }
            return n;
        };"#,
        "chain(120)",
    ),
    (
        "calls into built-ins",
        r#"globalThis.natives = function (n) {
            let total = 0;
            for (let i = 0; i < n; i++) {
                total += Math.max(i, 3) + "abc".charCodeAt(i % 3) + [1, 2, 3].indexOf(i % 4);
            }
            return total;
        };"#,
        "natives(200)",
    ),
];

#[test]
fn clock_reads_stay_close_for_each_kind_of_program() {
    let mut late_runs = 0;
    for (name, setup, call) in PROGRAMS {
        for warm in [false, true] {
            let sweep = clock_reads_of(setup, call, warm, 0);
            eprintln!(
                "{name} (warm {warm}): {} reads, longest distance {} instructions, {} late runs",
                sweep.reads, sweep.longest_distance, sweep.late_runs
            );
            assert!(sweep.reads > 2, "{name} reads the clock several times");
            assert!(sweep.longest_distance <= MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS);
            late_runs += sweep.late_runs;
        }
    }
    assert!(late_runs > 0, "some fused run ends after a due read");
}

#[test]
fn a_deadline_that_passes_stops_each_kind_of_program_at_the_next_read() {
    for (name, setup, call) in PROGRAMS {
        let reads = clock_reads_of(setup, call, true, 0).reads;
        for expires_at_read in [1, 2, 3, 7, reads] {
            let (instructions, stopped, seen) =
                run_until_the_deadline_passes(setup, call, expires_at_read, true);
            assert!(
                stopped,
                "{name}: the deadline stops the call at read {expires_at_read}"
            );
            assert_eq!(
                seen, expires_at_read,
                "{name}: no read after the deadline passes"
            );
            assert!(
                instructions <= expires_at_read * MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS,
                "{name}: {instructions} instructions before read {expires_at_read}"
            );
        }
    }
}

#[test]
fn a_deadline_that_has_passed_stops_at_the_first_instruction() {
    for (name, setup, call) in PROGRAMS {
        let mut outcomes = Vec::new();
        for canonical in [true, false] {
            crate::vm::clock_probe::set_canonical_dispatch(false);
            #[cfg_attr(not(feature = "jit"), allow(unused_mut))]
            let mut context = Context::default();
            #[cfg(feature = "jit")]
            context.disable_jit();
            context
                .eval(Source::from_bytes(setup))
                .expect("the setup runs");
            for _ in 0..3 {
                eval_and_run_jobs(&mut context, call).expect("the warm-up runs");
            }
            crate::vm::clock_probe::set_canonical_dispatch(canonical);
            context.set_instruction_budget(1_000_000);
            context.replace_execution_deadline(Some(
                Instant::now()
                    .checked_sub(Duration::from_secs(1))
                    .expect("the clock is a second old"),
            ));
            let result = eval_and_run_jobs(&mut context, call);
            outcomes.push((
                result.is_ok(),
                result
                    .as_ref()
                    .err()
                    .map(|error| format!("{:?}", error.as_engine())),
                context.instruction_budget_remaining(),
            ));
        }
        assert_eq!(outcomes[0], outcomes[1], "{name}");
        assert!(!outcomes[0].0, "{name} stops");
        assert_eq!(
            outcomes[0].2,
            Some(1_000_000),
            "{name} stops before it runs an instruction"
        );
    }
}

/// The sweeps below run a call with every instruction budget, so that a fused
/// run meets every limit. A hook in the script changes the deadline while the
/// call runs.
const HOOKED: &str = r#"
    const point = {
        x: 3,
        y: 4,
        norm() { return this.x + this.y; },
        scale(k) { return this.norm() * k; },
    };
    globalThis.hooked = function (hook) {
        let total = 0;
        for (let i = 0; i < 12; i++) {
            const a = i * 3;
            const b = a - 1;
            const c = (b << 1) ^ 5;
            total += point.scale(i) + c;
            if (i === 5) { hook(); }
        }
        return total;
    };
"#;

#[test]
fn a_deadline_changed_during_execution_keeps_the_budget_exact() {
    for hook in ["extendDeadline", "clearDeadline", "expireDeadline"] {
        let sweep = assert_every_budget_matches(HOOKED, &format!("hooked({hook})"));
        eprintln!("{hook}: {} late runs", sweep.late_runs);
    }
}

#[test]
fn fused_paths_match_canonical_dispatch_with_a_deadline_set() {
    let blocks = assert_fused_matches_canonical(BLOCKS, "compute(7, 3) + compute(2, 5)");
    assert!(blocks.late_runs > 0, "register blocks end after a due read");
    assert!(blocks.longest_distance <= MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS);
    let calls = assert_fused_matches_canonical(CALLS, "drive(12)");
    assert!(calls.late_runs > 0, "planned calls end after a due read");
    assert!(calls.longest_distance <= MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS);
}

/// A small random number generator, so that the programs do not change.
struct Random(u64);

impl Random {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.next(items.len() as u64) as usize]
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "a test builds its programs with `str::replace`"
)]
fn random_program(seed: u64) -> (String, String) {
    let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for _ in 0..4 {
        random.next(2);
    }
    let operators = ["+", "-", "*", "^", "&", "|"];
    let constant = |random: &mut Random| random.next(90) + 1;
    let (a, b) = (constant(&mut random), constant(&mut random));
    let (first, second, third) = (
        random.pick(&operators),
        random.pick(&operators),
        random.pick(&operators),
    );
    let setup = format!(
        r#"
        const o = {{
            a: {a},
            b: {b},
            f(x) {{ return this.a {first} x; }},
            g(x, y) {{ return this.f(x) {second} y + this.b; }},
        }};
        function W(x) {{ this.v = x; this.w = x {third} {a}; }}
        function V(x) {{ W.apply(this, arguments); }}
        globalThis.build = function (n) {{
            let acc = {b};
            for (let i = 0; i < n; i++) {{
                {body}
            }}
            return acc;
        }};
        "#,
        body = {
            let statements = [
                "acc = (acc OP i) | 0;",
                "acc += o.f(i);",
                "acc += o.g(i, CONST);",
                "acc += new W(i).w;",
                "acc += new V(i).w;",
                "{ const t = i * CONST - acc; acc ^= t << 1; }",
                "if (i % 2) { acc += CONST; } else { acc -= 1; }",
                "acc += [1, 2, 3][i % 3];",
                "acc += Math.max(i, CONST);",
                "acc += 'ab'.charCodeAt(i % 2);",
            ];
            let mut body = String::new();
            for _ in 0..(2 + random.next(3)) {
                let statement = random
                    .pick(&statements)
                    .replace("OP", random.pick(&operators))
                    .replace("CONST", &constant(&mut random).to_string());
                body.push_str(&statement);
                body.push('\n');
            }
            body
        }
    );
    (setup, format!("build({})", 3 + random.next(3)))
}

#[test]
fn random_programs_stop_at_the_same_instruction_for_every_limit() {
    let mut late_runs = 0;
    let mut refills = 0;
    for seed in 1..=8 {
        let (setup, call) = random_program(seed);
        let sweep = assert_every_budget_matches(&setup, &call);
        late_runs += sweep.late_runs;
        refills += sweep.refills;
    }
    assert!(late_runs > 0, "some fused run ends after a due read");
    assert!(
        refills > 0,
        "the interpreter loop pays for dispatches in advance"
    );
}

/// Calls of `slowStep()` that follow runs of fused instructions in each way: after
/// operand pushes, behind an apply wrapper, behind a method that forwards, and
/// after a short method.
const SLOW_STEPS: &str = r#"
    const holder = {
        v: 1,
        w: 2,
        m(x) { return this.v + x; },
        forward(a) { return slowStep(a, this.v); },
    };
    function forwarder() { return slowStep.apply(this, arguments); }
    function Make(a, b) { slowStep(a, b); this.a = a; }
    function MakeWrapper(a, b) { Make.apply(this, arguments); }
    globalThis.slow = function (n) {
        let total = 0;
        for (let i = 0; i < n; i++) {
            const k = i * 3;
            const q = k - 1;
            total += holder.m(i);
            slowStep(i, 0, null, holder.v, k, q, i + 1);
            slowStep(holder.w, holder.v, i, q);
            forwarder(i, k);
            holder.forward(q);
            total += new MakeWrapper(i, k).a;
            total += holder.m(q) + holder.m(k);
            slowStep(total);
        }
        return total;
    };
"#;

#[test]
fn no_slow_step_runs_between_a_late_fused_run_and_the_next_clock_read() {
    let mut late_runs = 0;
    for countdown in 0..=130u8 {
        for warm in [false, true] {
            late_runs += clock_reads_of(SLOW_STEPS, "slow(14)", warm, countdown).late_runs;
        }
    }
    assert!(late_runs > 0, "some fused run ends after a due read");
}

/// Calls whose operands end in a read that the operand run cannot do: a native
/// getter, which stands for a step that can take long. The run falls back to
/// the instruction of the read after it has appended the other operands, with
/// every number of prepaid instructions left.
const GETTER_OPERANDS: &str = r#"
    const holder = { v: 1 };
    Object.defineProperty(holder, "slow", { get: slowStep });
    function take() {}
    globalThis.reads = function (n) {
        const h = holder, t = take;
        let total = 0;
        for (let i = 0; i < n; i++) {
            const k = i * 3;
            t(i, k, h.slow);
            t(i, k, i, k, i, h.slow);
            t(i, k, i, k, i, k, i, k, h.slow);
            t(i, k, i, k, i, k, i, k, i, k, i, h.slow);
            total += k;
        }
        return total;
    };
"#;

#[test]
fn an_operand_run_that_falls_back_to_a_slow_read_reads_a_due_clock_first() {
    let mut late_runs = 0;
    for countdown in 0..=130u8 {
        for warm in [false, true] {
            late_runs += clock_reads_of(GETTER_OPERANDS, "reads(12)", warm, countdown).late_runs;
        }
    }
    assert!(late_runs > 0, "some operand run ends where a read is due");
    assert_fused_matches_canonical(GETTER_OPERANDS, "reads(6)");
}

#[test]
fn the_switch_for_single_dispatch_turns_fused_paths_and_payments_off() {
    // A comparison with single dispatch means nothing when the switch has no
    // effect, so this fails in that case, in builds with and without the jit
    // feature.
    let fused = activity_of(CALLS, "drive(12)", false);
    assert!(fused.fused_calls > 0, "fused calls run: {fused:?}");
    assert!(fused.refills > 0, "the loop pays in advance: {fused:?}");
    let single = activity_of(CALLS, "drive(12)", true);
    assert_eq!(single.fused_calls, 0, "no fused call runs: {single:?}");
    assert_eq!(single.refills, 0, "no payment in advance: {single:?}");
}
