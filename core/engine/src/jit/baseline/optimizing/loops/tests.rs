use std::fmt::Write as _;

use crate::{Context, Source, jit::JitThresholds, jit::OptimizingStats};

/// Run a program in the interpreter and with loop kernels, and compare.
fn differential(source: &str, expected: &str) -> OptimizingStats {
    differential_with(source, expected, |_| {})
}

fn differential_with(
    source: &str,
    expected: &str,
    setup: impl Fn(&mut Context),
) -> OptimizingStats {
    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let mut optimized = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = super::Tier::new(u32::MAX, false).expect("host optimizer");
    tier.loops.threshold = 4;
    optimized
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    optimized.set_jit_thresholds(JitThresholds {
        function_entries: 2,
        loop_backedges: 1,
    });
    let results = [&mut interpreter, &mut optimized].map(|context| {
        setup(context);
        context
            .eval(Source::from_bytes(source))
            .expect("program")
            .as_string()
            .expect("string result")
            .to_std_string_escaped()
    });
    assert_eq!(results[0], expected);
    assert_eq!(results[1], expected);
    optimized.jit_stats().expect("JIT counters").optimizing
}

/// Arrays in the two numeric representations.
const ARRAYS: &str = r#"
    function ints(n) { const a = []; for (let i = 0; i < n; ++i) a[i] = i | 0; return a; }
    function doubles(n) { const a = []; for (let i = 0; i < n; ++i) a[i] = i + 0.5; return a; }
"#;

fn program(body: &str) -> String {
    format!("{ARRAYS}\n{body}")
}

#[test]
fn strict_and_loose_nullish_comparisons_keep_their_distinct_results() {
    let stats = differential(
        r#"
        function count(a, b) {
            let score = 0;
            for (let i = 0; i < 1000; ++i) {
                if (a === b) score += 1;
                if (a !== b) score += 2;
                if (a == b) score += 4;
                if (a != b) score += 8;
            }
            return score;
        }
        [count(null, undefined), count(undefined, null), count(null, null),
         count(undefined, undefined), count(0, null), count(undefined, false)].join()
        "#,
        "6000,6000,5000,5000,10000,10000",
    );
    assert!(stats.loop_iterations >= 900, "{stats:?}");
}

#[test]
fn aliased_arrays_keep_the_order_of_loads_and_stores() {
    let stats = differential(
        &program(
            r#"
            function shift(to, from, n) {
                var last = 0;
                for (var i = 1; i < n; ++i) {
                    to[i] = from[i - 1] + from[i];
                    last = to[i] - from[i];
                }
                return last;
            }
            const a = doubles(64), b = ints(64);
            const results = [];
            for (let call = 0; call < 4; ++call) results.push(shift(a, a, 64), shift(b, b, 16));
            [results.join(), a[63], b[15]].join('|');
            "#,
        ),
        "0,0,0,0,0,0,0,0|10040888|11628",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 32,
        "{stats:?}"
    );
}

#[test]
fn short_circuit_branches_preserve_both_edges_in_loops_and_inlined_calls() {
    let stats = differential(
        r#"
        function classify(x) {
            if (x === 0 || x === 5) return 10;
            if (x !== 3 && x !== 7) return 20;
            return 30;
        }
        function scan() {
            let score = 0;
            for (let i = 0; i < 1024; ++i) {
                const x = i & 7;
                if (x !== 0 && x !== 6) ++score;
                if (x === 2 || x === 4) score += 2;
                score += classify(x);
            }
            return score;
        }
        String(scan())
        "#,
        "21760",
    );
    assert!(stats.loop_iterations >= 1000, "{stats:?}");
}

#[test]
fn branches_merge_integers_and_doubles() {
    let stats = differential(
        &program(
            r#"
            function clamp(a, low, high, n) {
                var sum = 0, seen = 0;
                for (var i = 0; i < n; ++i) {
                    var x = a[i] * 2;
                    if (x < low) x = low;
                    else if (x > high) x = high;
                    else { seen++; if (seen % 3 === 0) continue; }
                    sum += x;
                    if (sum > 5000) break;
                }
                return [sum, seen, i, x].join();
            }
            const a = doubles(100);
            const results = [];
            for (let call = 0; call < 3; ++call) {
                results.push(clamp(a, 10, 100, 100), clamp(a, 10.5, 99.5, 100), clamp(a, 0, 1e9, 100));
            }
            results.slice(6).join('|');
            "#,
        ),
        "5070,45,83,100|5055.5,45,83,99.5|5163,88,87,175",
    );
    assert!(
        stats.loop_compiled > 0 && stats.loop_iterations > 64,
        "{stats:?}"
    );
}

#[test]
fn a_kernel_can_enter_nested_loops_after_their_header() {
    let stats = differential(
        &program(
            r#"
            function multiply(a, b, c, n) {
                for (var i = 0; i < n; ++i)
                    for (var j = 0; j < n; ++j) {
                        var sum = 0;
                        for (var k = 0; k < n; ++k) sum += a[i * n + k] * b[k * n + j];
                        c[i * n + j] = sum;
                    }
                return [i, j, k, sum].join();
            }
            const n = 12, a = doubles(n * n), b = ints(n * n), c = doubles(n * n);
            const results = [];
            for (let call = 0; call < 3; ++call) results.push(multiply(a, b, c, n));
            [results[2], c[0], c[n * n - 1]].join('|');
            "#,
        ),
        "12,12,12,129228|6468|129228",
    );
    assert!(stats.loop_iterations > 1000, "{stats:?}");
}

#[test]
fn integer_results_that_need_doubles_resume_before_the_operation() {
    let stats = differential(
        &program(
            r#"
            function scale(a, factor, n) {
                for (var i = 0; i < n; ++i) a[i] = a[i] * factor;
            }
            function triangle(n, start) {
                var sum = start;
                for (var i = 0; i < n; ++i) sum += i * i * i;
                return sum;
            }
            function negate(a, n) {
                var zeros = 0;
                for (var i = 0; i < n; ++i) { var x = -a[i]; if (1 / x < 0) zeros++; a[i] = x; }
                return zeros;
            }
            function mixed(n) {
                var remainder = 0, shifted = 0;
                for (var i = -40; i < n; ++i) {
                    remainder += 1 / ((i % 7) + 0.5);
                    shifted += i >>> 1;
                }
                return Math.round(remainder * 1e6) + ',' + shifted;
            }
            const a = ints(64);
            scale(a, 2, 64);
            scale(a, -1, 64);
            const negativeZero = Object.is(a[0], -0);
            const b = ints(64);
            b[40] = 2147483647;
            scale(b, 2, 64);
            const sums = [];
            for (let call = 0; call < 4; ++call) sums.push(triangle(2000, 0), triangle(10, 0.5));
            const c = ints(50);
            c[20] = -2147483648;
            c[21] = 0;
            const zeros = [negate(c, 50), negate(ints(50), 50)].join();
            const mixedResults = [mixed(40), mixed(40), mixed(40)];
            [negativeZero, b[40], sums.slice(6).join(), zeros, c[20], Object.is(c[21], -0),
                mixedResults[0] === mixedResults[2], mixedResults[2]].join('|');
            "#,
        ),
        "true|4294967294|3996001000000,2025.5|49,50|2147483648|true|true|10769231,85899345880",
    );
    assert!(stats.loop_exits > 0, "{stats:?}");
}

#[test]
fn negative_zero_and_nan_keep_their_meaning() {
    let stats = differential(
        &program(
            r#"
            function scan(a, n) {
                var below = 0, notBelow = 0, truthy = 0, equal = 0, bits = 0;
                for (var i = 0; i < n; ++i) {
                    var x = a[i];
                    if (x < 1) below++; else notBelow++;
                    if (!(x >= 1)) below += 100;
                    if (x) truthy++;
                    if (x === x) equal++;
                    bits ^= x | 0;
                    bits += x >> 1;
                }
                return [below, notBelow, truthy, equal, bits].join();
            }
            const a = doubles(40);
            a[3] = NaN; a[7] = -0; a[9] = Infinity; a[11] = -Infinity;
            a[13] = 4294967298.5; a[15] = -2147483649; a[17] = 1e300; a[19] = -1e19;
            const results = [scan(a, 40), scan(a, 40), scan(a, 40)];
            [results[0] === results[2], results[2]].join('|');
            "#,
        ),
        "true|605,35,38,39,83099926",
    );
    assert!(stats.loop_entries > 0, "{stats:?}");
}

#[test]
fn holes_getters_and_proxies_use_the_boxed_code() {
    let stats = differential(
        &program(
            r#"
            function update(a, b, n) {
                var sum = 0;
                for (var i = 0; i < n; ++i) { a[i] = a[i] + 1; sum += b[i]; }
                return sum;
            }
            const log = { reads: 0, caught: '', finished: 0 };
            const a = ints(64);
            update(a, ints(64), 64);
            Object.defineProperty(Array.prototype, 30, {
                get() { log.reads++; throw new Error('missing'); }, configurable: true,
            });
            try { update(a, ints(30), 64); } catch (error) { log.caught = error.message; }
            finally { log.finished++; }
            delete Array.prototype[30];
            const afterThrow = [a[29], a[30], a[31]].join();

            const holes = ints(64);
            delete holes[20];
            const getter = ints(64);
            Object.defineProperty(getter, 20, { get() { log.reads++; return 1000; } });
            const proxy = new Proxy(ints(64), { get(target, key) { log.reads++; return target[key]; } });
            const texts = ints(64);
            texts[20] = 'x';
            const results = [holes, getter, proxy, texts]
                .map(values => String(update(ints(64), values, 24)));
            [afterThrow, log.reads, log.caught, log.finished, results.join()].join('|');
            "#,
        ),
        "31,32,32|26|missing|1|NaN,1256,276,190x212223",
    );
    assert!(stats.loop_entries > 0 && stats.loop_exits > 0, "{stats:?}");
}

#[test]
fn stores_outside_an_array_grow_it_in_the_boxed_code() {
    let stats = differential(
        &program(
            r#"
            function copy(to, from, offset, n) {
                for (var i = 0; i < n; ++i) to[i + offset] = from[i];
                return to.length;
            }
            function outside(a, n) {
                var missing = 0;
                for (var i = n; i >= -3; --i) if (a[i] === undefined) missing++;
                return missing;
            }
            const results = [];
            for (let call = 0; call < 3; ++call) {
                const grown = ints(8);
                results.push(copy(grown, doubles(40), call, 40), grown[7], grown.length);
                const negative = ints(40);
                results.push(copy(negative, ints(40), -2, 40), negative[-1], negative[-2]);
            }
            [results.slice(12).join(), outside(ints(40), 45), outside(ints(40), 45)].join('|');
            "#,
        ),
        "42,5.5,42,40,1,0|9|9",
    );
    assert!(stats.loop_entries > 0, "{stats:?}");
}

#[test]
fn storage_changes_between_entries_select_another_kernel() {
    let stats = differential(
        &program(
            r#"
            function total(a, n) {
                var sum = 0;
                for (var i = 0; i < n; ++i) sum += a[i];
                return sum;
            }
            function fill(a, value, n) {
                for (var i = 0; i < n; ++i) a[i] = value;
            }
            const results = [];
            for (let call = 0; call < 3; ++call) {
                const a = ints(40);
                results.push(total(a, 40));
                fill(a, 0.25, 40);
                results.push(total(a, 40));
                a.named = true;
                results.push(total(a, 40));
                const zero = ints(40);
                fill(zero, -0, 40);
                results.push(Object.is(zero[39], -0), Object.is(zero[0], -0));
                const frozen = Object.freeze(ints(40));
                fill(frozen, 7, 40);
                results.push(total(frozen, 40));
            }
            results.slice(12).join();
            "#,
        ),
        "780,10,10,true,true,780",
    );
    assert!(
        stats.loop_compiled >= 2 && stats.loop_iterations > 64,
        "{stats:?}"
    );
}

#[test]
fn a_register_written_on_some_paths_keeps_its_previous_value() {
    let stats = differential(
        &program(
            r#"
            function last(a, limit, n) {
                var found = 'none', count = 'zero', flag;
                for (var i = 0; i < n; ++i) {
                    if (a[i] > limit) { found = a[i]; flag = a[i] > 60; }
                    if (a[i] > 1e6) count = i;
                }
                return [found, count, flag].join();
            }
            const a = doubles(64);
            const results = [];
            for (const limit of [10, 100, 62.75, 30]) results.push(last(a, limit, 64));
            results.join('|');
            "#,
        ),
        "63.5,zero,true|none,zero,|63.5,zero,true|63.5,zero,true",
    );
    assert!(stats.loop_entries > 0, "{stats:?}");
}

#[test]
fn hoisted_values_are_read_again_at_each_entry() {
    let stats = differential(
        &program(
            r#"
            var scale = 1;
            function Vector(values) { this.values = values; this.size = values.length; }
            Vector.prototype.offset = 3;
            Vector.prototype.sum = function () {
                var sum = 0;
                for (var i = 0; i < this.size; ++i) sum += this.values[i] * scale + this.offset;
                return sum;
            };
            function make() {
                var width = 40;
                return {
                    grow(by) { width += by; },
                    sum(a) { var s = 0; for (var i = 0; i < width && i < a.length; i++) s += a[i]; return s; },
                };
            }
            const v = new Vector(ints(40)), closure = make(), a = ints(60), results = [];
            for (let call = 0; call < 3; ++call) {
                results.push(v.sum(), closure.sum(a));
                scale++;
                Vector.prototype.offset = 4 + call;
                v.size = 30 + call;
                closure.grow(5);
            }
            Object.defineProperty(v, 'size', { get() { results.push('get'); return 2; } });
            results.push(v.sum());
            results.join();
            "#,
        ),
        "900,780,990,990,1550,1225,get,get,get,16",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 64,
        "{stats:?}"
    );
}

#[test]
fn finite_loop_limits_keep_the_boxed_loop() {
    let source = program(
        r#"
        function sum(a, n) {
            var total = 0;
            for (var i = 0; i < n; ++i) total += a[i];
            return total;
        }
        const a = ints(64);
        String(sum(a, 64) + sum(a, 64));
        "#,
    );
    let stats = differential_with(&source, "4032", |context| {
        context.runtime_limits_mut().set_loop_iteration_limit(100);
    });
    assert_eq!(stats.loop_entries, 0, "{stats:?}");
}

#[test]
fn a_handler_sees_the_registers_at_an_exception() {
    let stats = differential(
        &program(
            r#"
            function guarded(a, n) {
                var total = 0, where = -1;
                try {
                    for (var i = 0; i < n; ++i) { where = i; total += a[i]; if (i === 50) null.x; }
                } catch (error) { return [total, where, i, error instanceof TypeError].join(); }
                return 'missed';
            }
            [guarded(ints(64), 64), guarded(ints(64), 64)].join('|');
            "#,
        ),
        "1275,50,50,true|1275,50,50,true",
    );
    assert!(stats.loop_compiled > 0, "{stats:?}");
}

#[test]
fn repeated_failed_entries_wait_for_the_boxed_loop() {
    let stats = differential(
        &program(
            r#"
            const a = ints(4000);
            [a.length, a[3999]].join();
            "#,
        ),
        "4000,3999",
    );
    // Every append fails its bounds check after one iteration.
    assert!(
        stats.loop_entries > 0 && stats.loop_entries < 100,
        "{stats:?}"
    );
}

#[test]
fn double_indices_and_remainders_match_the_interpreter() {
    let stats = differential(
        &program(
            r#"
            function half(a, n) {
                var sum = 0;
                for (var i = 0; i < n; i += 0.5) if (i % 1 === 0) sum += a[i] % 2.5;
                return sum;
            }
            function fraction(a, n) {
                var missing = 0;
                for (var i = 0.25; i < n; ++i) if (a[i] === undefined) missing++;
                return missing;
            }
            const a = doubles(40);
            [half(a, 40), half(a, 40), half(ints(40), 40), fraction(a, 40), fraction(a, 40)].join();
            "#,
        ),
        "40,40,40,40,40",
    );
    assert!(stats.loop_entries > 0, "{stats:?}");
}

#[test]
fn bare_global_calls_respect_later_lexical_shadowing() {
    let stats = differential_with(
        r#"
        const step = function(x) { return x + 2; };
        globalThis.step = previousStep;
        [sum(), sum(), sum()].join();
        "#,
        "8384,8384,8384",
        |context| {
            let before = context
                .eval(Source::from_bytes(
                    r#"
                "use strict";
                globalThis.step = function(x) { return x + 1; };
                function sum() {
                    let total = 0;
                    for (let i = 0; i < 128; ++i) total += step(i);
                    return total;
                }
                const previousStep = step;
                const warm = sum();
                delete globalThis.step;
                warm;
            "#,
                ))
                .expect("warm the loop before deleting its callee");
            assert_eq!(before, crate::JsValue::from(8256));
            context
                .eval(Source::from_bytes("const unrelated = 1;"))
                .expect("add a different lexical name");
            assert!(!context.realm().environment().poisoned());
        },
    );
    assert!(stats.loop_iterations >= 120, "{stats:?}");
}

#[test]
fn bare_global_calls_recheck_the_target_and_implicit_receiver() {
    let stats = differential(
        r#"
        function step(x) { return x + 1; }
        function sum() {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += step(i);
            return total;
        }
        const first = sum();
        step = function(x) { "use strict"; return this === undefined ? x + 2 : -1; };
        const strict = sum();
        globalThis.offset = 3;
        step = function(x) { return x + this.offset; };
        [first, strict, sum()].join();
        "#,
        "8256,8384,8512",
    );
    assert!(stats.loop_iterations >= 120, "{stats:?}");
}

#[test]
fn bare_parameter_calls_guard_closures_with_the_same_code() {
    let stats = differential(
        r#"
        function step(x) { return x + 1; }
        function make(n) { return function(x) { return x + n; }; }
        function sum(add) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += add(i);
            return total;
        }
        [sum(step), sum(make(2)), sum(make(3)), sum(step)].join();
        "#,
        "8256,8384,8512,8256",
    );
    assert!(stats.loop_iterations >= 120, "{stats:?}");
}

#[test]
fn inlined_closures_distinguish_environments_and_reload_captured_values() {
    let stats = differential(
        r#"
        function make(base) {
            return [function(x) { return x + base; }, function(v) { base = v; }];
        }
        const [left, setLeft] = make(7);
        const [right, setRight] = make(13);
        function sum(a, b) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += a(i) - b(i);
            return total;
        }
        const first = sum(left, right);
        setLeft(25);
        const changed = sum(left, right);
        setRight(0.5);
        [first, changed, sum(right, left), sum(left, left)].join();
        "#,
        "-768,1536,-3136,0",
    );
    assert!(stats.loop_iterations >= 240, "{stats:?}");
}

#[test]
fn inlined_closure_exits_restore_bindings_and_observe_initialization() {
    let stats = differential(
        r#"
        function sum(add) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += add(i) | 0;
            return total;
        }
        function make() {
            const add = function(x) { return (x + offset) - offset; };
            let tdz = false;
            try { sum(add); } catch (err) { tdz = err instanceof ReferenceError; }
            let offset = 2147483600;
            return [tdz, sum(add)].join();
        }
        make();
        "#,
        "true,8128",
    );
    assert!(
        stats.loop_iterations > 0 && stats.loop_exits > 0,
        "{stats:?}"
    );
}

#[test]
fn inlined_closures_recheck_captured_objects_before_reading_properties() {
    let stats = differential(
        r#"
        function make(box) {
            return function(i) { return box.n + i; };
        }
        function sum(read) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += read(i);
            return total;
        }
        const box = { n: 5 };
        const read = make(box);
        const first = sum(read);
        let reads = 0;
        Object.defineProperty(box, "n", { get() { return ++reads; } });
        [first, sum(read), reads].join();
        "#,
        "8768,16384,128",
    );
    assert!(stats.loop_iterations >= 120, "{stats:?}");
}

#[test]
fn inlined_closure_writes_are_visible_across_calls_and_exits() {
    let stats = differential(
        r#"
        function make() {
            let shift = 0;
            return [
                function(x) { shift = shift + 1; return x + shift; },
                function() { return shift; },
                function(v) { shift = v; }
            ];
        }
        function sum(add) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += add(i);
            return total;
        }
        const [add, read, set] = make();
        const first = sum(add);
        const second = sum(add);
        const value = read();
        set(0.5);
        [first, second, value, sum(add), read()].join();
        "#,
        "16384,32768,256,16448,128.5",
    );
    assert!(stats.loop_iterations >= 240, "{stats:?}");
}

#[test]
fn inlined_closure_writes_commit_once_before_a_callee_deopt() {
    let stats = differential(
        r#"
        function make() {
            let count = 0;
            return [
                function(x) {
                    count = count + 1;
                    return (x + 2147483600) - 2147483600;
                },
                function() { return count; }
            ];
        }
        function sum(add) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += add(i);
            return total;
        }
        const [add, read] = make();
        [sum(add), read()].join();
        "#,
        "8128,128",
    );
    assert!(
        stats.loop_iterations > 0 && stats.loop_exits > 0,
        "{stats:?}"
    );
}

#[test]
fn inlined_closure_writes_respect_shared_binding_aliases() {
    let stats = differential(
        r#"
        function make() {
            let value = 0;
            return [
                function() { value = value + 1; return value; },
                function() { return value; }
            ];
        }
        function sum(inc, read) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += inc() - read();
            return total;
        }
        const [inc, read] = make();
        const [other, peek] = make();
        [sum(inc, peek), sum(inc, read), read(), peek()].join();
        "#,
        "8256,0,256,0",
    );
    assert!(stats.loop_iterations >= 120, "{stats:?}");
}

#[test]
fn inlined_closure_writes_commit_with_properties_on_an_outer_exit() {
    let stats = differential(
        r#"
        function make() {
            let count = 0;
            return [
                function(box) {
                    count = count + 1;
                    box.total = box.total + count;
                    return count;
                },
                function() { return count; }
            ];
        }
        function run(add, box) {
            let sum = 0;
            for (let i = 0; i < 128; ++i) {
                sum += (add(box) + 2147483600) - 2147483600;
            }
            return sum;
        }
        const [add, read] = make();
        const box = { total: 1 };
        [run(add, box), read(), box.total].join();
        "#,
        "8256,128,8257",
    );
    assert!(
        stats.loop_iterations > 0 && stats.loop_exits > 0,
        "{stats:?}"
    );
}

#[test]
fn inlined_helper_reloads_global_lexical_slots() {
    let stats = differential(
        r#"
        let scale = 2;
        function helper(x) { return scale * x; }
        function sum() {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += helper(i);
            return total;
        }
        const first = sum();
        scale = 3;
        [first, sum()].join();
        "#,
        "16256,24384",
    );
    assert!(stats.loop_iterations >= 240, "{stats:?}");
}

#[test]
fn fresh_local_closures_reuse_loop_kernel_past_kernel_limit() {
    const SOURCE: &str = r"
        const input = new Int32Array(256);
        const output = new Float32Array(256);
        for (let i = 0; i < 256; ++i) input[i] = i * 100;

        function runArrow(day) {
            const convert = v => v / 100;
            let sum = 0;
            for (let i = 0; i < 256; ++i) {
                output[i] = convert(input[(i + day) & 255]);
                sum += output[i];
            }
            return sum;
        }

        function runCaptured(divisor, offset) {
            const scale = v => (v + offset) / divisor;
            let sum = 0;
            for (let i = 0; i < 256; ++i) sum += scale(input[i]);
            return sum;
        }

        function runLocalFn(day) {
            function convert(v) { return v / 100; }
            let sum = 0;
            for (let i = 0; i < 256; ++i) sum += convert(input[(i + day) & 255]);
            return sum;
        }

        function makeLazy(k) { return v => v + k; }
        function sumWith(fn) {
            let sum = 0;
            for (let i = 0; i < 128; ++i) sum += fn(i);
            return sum;
        }

        const pre = [];
        for (let k = 0; k < 8; ++k) pre.push(makeLazy(k));
        let a = 0, b = 0, c = 0, d = 0;
        for (let day = 0; day < 20; ++day) {
            a += runArrow(day);
            b += runCaptured(day % 2 === 0 ? 100 : 50, day * 100);
            c += runLocalFn(day);
        }
        for (let k = 0; k < 8; ++k) d += sumWith(pre[k]);
        for (let k = 8; k < 16; ++k) d += sumWith(makeLazy(k));
        [a, b, c, d].join();
    ";
    const EXPECTED: &str = "652800,1053440,652800,145408";

    let baseline = differential(SOURCE, EXPECTED);
    assert!(
        baseline.loop_iterations >= 15_000 && baseline.loop_compiled <= 6,
        "{baseline:?}"
    );
    // In the optimizing tier, `runLocalFn` tiers up to graph virtual-closure
    // inlining while `runArrow`, `runCaptured`, and `sumWith` reuse loop kernels.
    let opt = differential_opt(SOURCE, EXPECTED);
    assert!(
        opt.loop_iterations >= 12_000
            && opt.loop_iterations + opt.inlined >= 15_000
            && opt.loop_compiled <= 8
            && opt.loop_exits == 0,
        "{opt:?}"
    );
}

#[test]
fn fresh_closures_guard_changed_captures_deopt_eval_and_code() {
    let stats = differential(
        r#"
        function sumCapture(fn) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += fn(i);
            return total;
        }
        function sumMutable(fn) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += fn(i);
            return total;
        }
        function sumOverflow(fn) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += fn(i);
            return total;
        }
        function sumEval(fn) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += fn(i);
            return total;
        }

        function makeCapture(base) {
            return x => x + base;
        }
        function makeMutable(start) {
            let count = start;
            return [
                x => { count = count + 1; return x + count; },
                () => count,
            ];
        }
        function makeOverflow(addend, offset) {
            return x => ((x + addend) - addend) + offset;
        }
        let shadow = 5;
        function makeEval(poison) {
            let local = 1;
            if (poison) eval("var shadow = 1000;");
            return x => x + shadow + local;
        }

        let capTotal = 0;
        for (let k = 0; k < 10; ++k) capTotal += sumCapture(makeCapture(k));
        capTotal += sumCapture(makeCapture(0.5));

        let mutTotal = 0;
        let lastCount = 0;
        for (let k = 0; k < 10; ++k) {
            const [inc, read] = makeMutable(k);
            mutTotal += sumMutable(inc);
            lastCount = read();
        }

        let deoptTotal = 0;
        for (let k = 0; k < 9; ++k) deoptTotal += sumOverflow(makeOverflow(1, k));
        deoptTotal += sumOverflow(makeOverflow(2147483600, 9));

        let evalClean = 0;
        for (let k = 0; k < 10; ++k) evalClean += sumEval(makeEval(false));
        const evalPoisoned = sumEval(makeEval(true));

        const baseFn = makeCapture(3);
        let proxyHits = 0;
        const proxied = new Proxy(baseFn, {
            apply(target, thisArg, args) {
                ++proxyHits;
                return target(args[0]) + 10;
            },
        });
        const bound = (function(x) { return x + this.bias; }).bind({ bias: 4 });
        const regular = function(x) { return x + 2; };
        const diffCode = x => x * 3;
        const altResults = [
            sumCapture(diffCode),
            sumCapture(proxied),
            proxyHits,
            sumCapture(bound),
            sumCapture(regular),
        ];

        let floorFn = Math.floor;
        function sumFloor() {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += floorFn(i + 0.5);
            return total;
        }
        const floorNative = sumFloor();
        floorFn = x => (x | 0) + 1;
        const floorReplaced = sumFloor();

        [
            capTotal,
            mutTotal,
            lastCount,
            deoptTotal,
            evalClean,
            evalPoisoned,
            ...altResults,
            floorNative,
            floorReplaced,
        ].join();
        "#,
        "95232,169600,137,87040,88960,136256,24384,9792,128,8640,8384,8128,8256",
    );
    assert!(
        stats.loop_iterations >= 3_500 && stats.loop_exits > 0,
        "{stats:?}"
    );
}

#[test]
fn fresh_closures_with_global_reads_guard_empty_env_and_eval_poison() {
    let stats = differential(
        r#"
        var GLOBAL_DIV = 10;
        function runGlobal(fn) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += fn(i * 100);
            return total;
        }
        function makeGlobal() {
            return v => v / GLOBAL_DIV;
        }
        function makeWith() {
            with ({ GLOBAL_DIV: 100 }) {
                return v => v / GLOBAL_DIV;
            }
        }
        let clean = 0;
        for (let k = 0; k < 12; ++k) clean += runGlobal(makeGlobal());
        GLOBAL_DIV = 2;
        const mutated = runGlobal(makeGlobal());
        const viaWith = runGlobal(makeWith());
        (0, eval)("var GLOBAL_DIV = 5;");
        const afterEval = runGlobal(makeGlobal());
        [clean, mutated, viaWith, afterEval].join();
        "#,
        "975360,406400,8128,162560",
    );
    assert!(stats.loop_iterations >= 1_400, "{stats:?}");
}

#[test]
fn fresh_closure_guard_rejects_cross_realm_and_avoids_closure_roots() {
    use crate::{JsValue, js_string, property::Attribute};

    let mut context = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = super::Tier::new(u32::MAX, false).expect("host optimizer");
    tier.loops.threshold = 4;
    context
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 2,
        loop_backedges: 1,
    });
    context
        .eval(Source::from_bytes(
            r"
            function make(k) { return x => x + k; }
            function run(fn) {
                let total = 0;
                for (let i = 0; i < 128; ++i) total += fn(i);
                return total;
            }
            ",
        ))
        .expect("define helpers");

    // Even the closure that triggers kernel compilation must not become a root.
    let compiler_fn = context
        .eval(Source::from_bytes("make(0)"))
        .expect("compiling closure");
    let weak_compiler = compiler_fn.as_object().expect("closure object").downgrade();
    context
        .register_global_property(js_string!("compilerFn"), compiler_fn, Attribute::all())
        .expect("register compilerFn");
    let first_res = context
        .eval(Source::from_bytes(
            "{ const r = run(compilerFn); compilerFn = null; r }",
        ))
        .expect("run compilerFn");
    assert_eq!(first_res, JsValue::from(8_128));
    let compiled = context.jit_stats().expect("JIT counters").optimizing;
    assert!(
        compiled.loop_compiled == 1 && compiled.loop_iterations >= 120,
        "{compiled:?}"
    );
    boa_gc::force_collect();
    assert!(
        weak_compiler.upgrade().is_none(),
        "loop kernel retained a strong root to the compiling closure"
    );

    let warm = context
        .eval(Source::from_bytes(
            r"
            let sum = 0;
            for (let k = 0; k < 12; ++k) sum += run(make(k));
            sum;
            ",
        ))
        .expect("warmup");
    assert_eq!(warm, JsValue::from(105_984));
    let before = context.jit_stats().expect("JIT counters").optimizing;
    assert!(
        before.loop_iterations >= 1_500 && before.loop_compiled <= 2,
        "{before:?}"
    );

    // Fresh closures passed into the kernel must not become strong roots.
    let closure = context
        .eval(Source::from_bytes("make(5)"))
        .expect("fresh closure");
    let weak_closure = closure.as_object().expect("closure object").downgrade();
    context
        .register_global_property(js_string!("candidate"), closure, Attribute::all())
        .expect("register candidate");
    let host_res = context
        .eval(Source::from_bytes(
            "{ const r = run(candidate); candidate = null; r }",
        ))
        .expect("run candidate");
    assert_eq!(host_res, JsValue::from(8_768));
    boa_gc::force_collect();
    assert!(
        weak_closure.upgrade().is_none(),
        "loop kernel retained a strong root to a fresh closure"
    );

    // Cross-realm functions must miss the host kernel and not be retained.
    let before_foreign = context.jit_stats().expect("JIT counters").optimizing;
    let foreign = context.create_realm().expect("foreign realm");
    let weak_realm = foreign.global_object().downgrade();
    let parent = context.enter_realm(foreign);
    let foreign_fn = context
        .eval(Source::from_bytes(
            "var FACTOR = 7; (function(x) { return x + FACTOR; })",
        ))
        .expect("foreign function");
    let foreign_arrow = context
        .eval(Source::from_bytes("x => x + 500"))
        .expect("foreign arrow");
    context.enter_realm(parent);
    context
        .register_global_property(js_string!("foreignFn"), foreign_fn, Attribute::all())
        .expect("register foreignFn");
    context
        .register_global_property(js_string!("foreignArrow"), foreign_arrow, Attribute::all())
        .expect("register foreignArrow");
    let foreign_fn_res = context
        .eval(Source::from_bytes(
            "{ const r = run(foreignFn); foreignFn = null; r }",
        ))
        .expect("run foreignFn");
    assert_eq!(foreign_fn_res, JsValue::from(9_024));
    let foreign_arrow_res = context
        .eval(Source::from_bytes(
            "{ const r = run(foreignArrow); foreignArrow = null; r }",
        ))
        .expect("run foreignArrow");
    assert_eq!(foreign_arrow_res, JsValue::from(72_128));
    boa_gc::force_collect();
    assert!(
        weak_realm.upgrade().is_none(),
        "loop kernel retained a foreign realm"
    );

    let after_foreign = context.jit_stats().expect("JIT counters").optimizing;
    assert_eq!(
        after_foreign.loop_iterations, before_foreign.loop_iterations,
        "foreign closures must miss the host kernel: before={before_foreign:?} after={after_foreign:?}"
    );
    assert_eq!(
        after_foreign.loop_compiled, before_foreign.loop_compiled,
        "foreign closures must not compile a kernel: before={before_foreign:?} after={after_foreign:?}"
    );

    // Run enough host iterations to pass the guard-miss backoff window and
    // verify the existing host kernel resumes without recompiling.
    let host_after = context
        .eval(Source::from_bytes(
            "{ let total = 0; for (let k = 0; k < 5; ++k) total += run(make(k + 9)); total }",
        ))
        .expect("run after cross-realm");
    assert_eq!(host_after, JsValue::from(47_680));
    let after = context.jit_stats().expect("JIT counters").optimizing;
    assert!(
        after.loop_iterations >= after_foreign.loop_iterations + 240
            && after.loop_compiled == after_foreign.loop_compiled,
        "before={after_foreign:?} after={after:?}"
    );
}

#[test]
fn first_function_entry_can_inline_a_parameter_call_loop() {
    let stats = differential_with(
        r#"
        function step(i) { return 3 * i + 7; }
        function sum(add) {
            let total = 0;
            for (let i = 0; i < 256; ++i) total = (total + add(i)) | 0;
            return total;
        }
        String(sum(step));
        "#,
        "99712",
        |context| {
            if context.jit_enabled() {
                context.set_jit_thresholds(JitThresholds {
                    function_entries: 1,
                    loop_backedges: 1,
                });
            }
        },
    );
    assert_eq!(stats.loop_entries, 1, "{stats:?}");
    assert!(stats.loop_iterations >= 250, "{stats:?}");
}

#[test]
fn first_function_entry_can_specialize_indexed_reads_and_guard_later_getters() {
    let stats = differential_with(
        r#"
        function sum(values, n) {
            let total = 0;
            for (let i = 0; i < n; ++i) total += values[i];
            return total;
        }
        const first = sum(new Int32Array(256).fill(3), 256);
        const sparse = new Array(8).fill(2);
        let hits = 0;
        Object.defineProperty(sparse, 4, {
            get() { ++hits; sparse[5] = 7; return 3; }
        });
        [first, sum(sparse, 8), hits].join();
        "#,
        "768,22,1",
        |context| {
            if context.jit_enabled() {
                context.set_jit_thresholds(JitThresholds {
                    function_entries: 1,
                    loop_backedges: 1,
                });
            }
        },
    );
    assert!(stats.loop_iterations >= 250, "{stats:?}");
}

#[test]
fn lexical_call_kernels_recheck_mutable_bindings() {
    let stats = differential_with(
        r#"
        let limit = 128;
        let step = function(x) { return x + 1; };
        function sum() {
            let total = 0;
            for (let i = 0; i < limit; ++i) total += step(i);
            return total;
        }
        const first = sum();
        limit = 64;
        step = function(x) { return x + 2; };
        const second = sum();
        step = function(x) {
            if (x === 3) step = function(y) { return y + 4; };
            return x + 3;
        };
        const changed = sum();
        step = null;
        let threw = false;
        try { sum(); } catch (err) { threw = err instanceof TypeError; }
        [first, second, changed, threw].join();
        "#,
        "8256,2144,2268,true",
        |context| {
            // Exercise the same boxed loop entry across reassignments.
            if context.jit_enabled() {
                context.set_jit_thresholds(JitThresholds {
                    function_entries: u32::MAX,
                    loop_backedges: 1,
                });
            }
        },
    );
    assert!(stats.loop_iterations >= 180, "{stats:?}");
}

#[test]
fn lexical_call_kernels_leave_dynamic_scopes_to_the_vm() {
    let stats = differential(
        r#"
        const step = function(x) { return x + 1; };
        function run() {
            function sum() {
                let total = 0;
                for (let i = 0; i < 128; ++i) total += step(i);
                return total;
            }
            const first = sum();
            eval("var step = function(x) { return x + 2; };");
            return [first, sum()].join();
        }
        run();
        "#,
        "8256,8384",
    );
    // Direct eval forces the loop variables into a mutable environment.
    // Such reads cannot be hoisted as global lexical constants.
    assert_eq!(stats.loop_entries, 0, "{stats:?}");
}

#[test]
fn int32_truncation_after_inlined_calls() {
    let stats = differential(
        r#"
        "use strict";
        function helper(x) { return x * 3 + 7; }
        function calc() {
            let sum = 2147480000;
            for (let i = 0; i < 256; ++i) sum = (sum + helper(i ^ 7)) | 0;
            return sum;
        }
        String(calc());
        "#,
        "-2147387584",
    );
    assert!(stats.loop_iterations >= 250, "{stats:?}");
    assert_eq!(stats.loop_exits, 0, "{stats:?}");
}

#[test]
fn int32_truncation_follows_alternating_callee_phases() {
    let stats = differential(
        r#"
        function make(b) { return function(x) { return x + b; }; }
        function sum(a, b) {
            let total = 0;
            for (let i = 0; i < 256; ++i) {
                const add = (i & 1) ? a : b;
                total = (total + add(i)) | 0;
            }
            return total;
        }
        String(sum(make(123456789), make(150000001)));
        "#,
        "642763392",
    );
    assert!(stats.loop_iterations >= 250, "{stats:?}");
    assert_eq!(stats.loop_exits, 0, "{stats:?}");
}

#[test]
fn int32_truncation_keeps_exact_and_rounded_results_in_both_phases() {
    let stats = differential(
        r#"
        function make(b) { return function(x) { return x + b; }; }
        function run(a, b) {
            let product = 0, exact = 0, wrapped = 0;
            for (let i = 0; i < 64; ++i) {
                const add = (i & 1) ? a : b;
                const value = add(i >> 5) * (i >> 5);
                product = (value * 2147483647) | 0;
                exact = 2147483640 + value;
                wrapped = exact | 0;
            }
            return [product, exact, wrapped].join();
        }
        const a = make(4194306), b = make(0);
        [run(a, b), run(b, a)].join();
        "#,
        "2143289340,2151677947,-2143289349,2147483647,2147483641,2147483641",
    );
    assert!(stats.loop_iterations > 0, "{stats:?}");
}

#[test]
fn int32_truncation_inside_inlined_calls() {
    let stats = differential(
        r#"
        "use strict";
        function wrap(x) { return (2147483600 + x) | 0; }
        function calc() {
            let last = 0;
            for (let i = 0; i < 256; ++i) last = wrap(i);
            return last;
        }
        String(calc());
        "#,
        "-2147483441",
    );
    assert!(stats.loop_iterations >= 250, "{stats:?}");
    assert_eq!(stats.loop_exits, 0, "{stats:?}");
}

#[test]
fn int32_truncation_preserves_live_results_and_number_rounding() {
    let stats = differential(
        r#"
        "use strict";
        function identity(x) { return x; }
        function live() {
            let exact = 0, wrapped = 0;
            for (let i = 0; i < 64; ++i) {
                exact = identity(i) + 2147483600;
                wrapped = exact | 0;
            }
            return [exact, wrapped].join();
        }
        function product(x) { return (x * 2147483647) | 0; }
        function rounded() {
            let last = 0;
            for (let i = 0; i < 64; ++i) last = product((i >> 5) * 4194307);
            return last;
        }
        [live(), rounded()].join();
        "#,
        // JavaScript rounds 9007205692997629 down by one
        // before ToInt32. A wrapping multiply would yield 2143289341.
        "2147483663,-2147483633,2143289340",
    );
    assert!(stats.loop_entries >= 2, "{stats:?}");
}

#[test]
fn typed_array_length_tracks_the_view_and_rechecks_the_getter() {
    let stats = differential_with(
        r#"
        function sum(a) {
            let total = 0;
            for (let i = 0; i < a.length; ++i) total += a[i];
            return total;
        }
        const buffer = new ArrayBuffer(520, {maxByteLength: 2048});
        const view = new Int32Array(buffer, 8).fill(3);
        const results = [sum(view)];
        buffer.resize(1032);
        view.fill(2);
        results.push(sum(view));
        // Keep misses short so each restored getter re-enters the kernel before backoff.
        const proto = Object.getPrototypeOf(Int32Array.prototype);
        const original = Object.getOwnPropertyDescriptor(proto, "length");
        let reads = 0;
        Object.defineProperty(proto, "length", {get() { reads++; return 3; }});
        results.push(sum(view), reads);
        Object.defineProperty(proto, "length", original);
        results.push(sum(view));
        Object.defineProperty(view, "length", {value: 4, configurable: true});
        results.push(sum(view));
        delete view.length;
        results.push(sum(view));
        Object.setPrototypeOf(view, new Proxy(Int32Array.prototype, {
            get(target, key, receiver) { reads++; return 2; }
        }));
        results.push(sum(view), reads);
        Object.setPrototypeOf(view, Int32Array.prototype);
        results.push(sum(view));
        Object.defineProperty(proto, "length", {get() { reads++; return 17; }});
        results.push(sum(view), reads);
        Object.defineProperty(proto, "length", original);
        results.push(sum(view));
        buffer.transferToImmutable();
        results.push(sum(view));
        results.join();
        "#,
        "384,512,6,4,512,8,512,4,7,512,34,25,512,0",
        |context| {
            if context.jit_enabled() {
                context.set_jit_thresholds(JitThresholds {
                    function_entries: u32::MAX,
                    loop_backedges: 1,
                });
            }
        },
    );
    assert!(stats.loop_iterations >= 1100, "{stats:?}");
}

#[test]
fn typed_array_length_in_inlined_loops_preserves_own_accessor_effects() {
    let stats = differential(
        r#"
        function read(a, i) { return a[i]; }
        function sum(a) {
            let total = 0;
            for (let i = 0; i < a.length; ++i) total += read(a, i);
            return total;
        }
        const view = new Int32Array(256).fill(4);
        const first = sum(view);
        let reads = 0;
        Object.defineProperty(view, "length", {get() { return 12 - reads++; }});
        [first, sum(view), reads].join();
        "#,
        "1024,24,7",
    );
    assert!(stats.loop_iterations >= 240, "{stats:?}");
}

#[test]
fn typed_array_length_respects_the_getter_call_limit() {
    let mut context = Context::default();
    let view = context
        .eval(Source::from_bytes("new Int32Array(16)"))
        .unwrap()
        .as_object()
        .unwrap();
    assert_eq!(
        super::read_typed_array_length(&view, Some(&context)),
        Some(16.into())
    );
    context.runtime_limits_mut().set_recursion_limit(0);
    assert!(super::read_typed_array_length(&view, Some(&context)).is_none());
}

#[test]
fn narrow_typed_views_extend_at_the_source_width() {
    for (kind, value, expected) in [
        ("Int8", -128, -128),
        ("Uint8", -1, 255),
        ("Uint8Clamped", 300, 255),
        ("Int16", -32768, -32768),
        ("Uint16", -1, 65535),
    ] {
        let stats = differential(
            &format!(
                r#"
                const a = new {kind}Array(260).fill(1);
                const view = a.subarray(3, 259);
                view.fill({value});
                function sum() {{
                    let total = 0;
                    for (let i = 0; i < 256; ++i) total += view[i];
                    return total;
                }}
                String(sum());
            "#
            ),
            &(expected * 256).to_string(),
        );
        assert!(stats.loop_iterations >= 240, "{kind}: {stats:?}");
    }
}

#[test]
fn narrow_typed_views_guard_kind_after_inlining_and_resizing() {
    let stats = differential(
        r#"
        function read(a, i) { return a[i]; }
        function sum(a) {
            let total = 0;
            for (let i = 0; i < a.length; i++) total += read(a, i);
            return total;
        }
        const buffer = new ArrayBuffer(258, {maxByteLength: 520});
        const signed = new Int8Array(buffer, 2).fill(-1);
        const unsigned = new Uint8Array(buffer, 2);
        const wider = new Int16Array(buffer, 2);
        const out = [sum(signed), sum(signed), sum(unsigned), sum(wider)];
        buffer.resize(132);
        out.push(sum(signed), sum(unsigned), sum(wider));
        buffer.transferToImmutable();
        out.push(sum(signed));
        out.join();
        "#,
        "-256,-256,65280,-128,-130,33150,-65,0",
    );
    assert!(stats.loop_iterations >= 480, "{stats:?}");
}

#[test]
fn narrow_typed_views_convert_each_value_when_copying_to_dense_arrays() {
    let stats = differential(
        r#"
        function copy(input, output) {
            for (let i = 0; i < 256; ++i) output[i] = input[i];
        }
        const input = new Int16Array(257).subarray(1).fill(-2);
        input[0] = -32768;
        input[255] = 32767;
        const output = new Array(256).fill(0);
        copy(input, output);
        copy(input, output);
        [output[0], output[127], output[255]].join();
        "#,
        "-32768,-2,32767",
    );
    assert!(stats.loop_iterations >= 480, "{stats:?}");
}

#[test]
fn unsigned_word_views_keep_high_bits_until_explicit_truncation() {
    let stats = differential(
        r#"
        const a = new Uint32Array(263).subarray(7).fill(0xffffffff);
        a[127] = 0x80000000;
        function sum(a) {
            let total = 0;
            for (let i = 0; i < a.length; i++) total += a[i];
            return total;
        }
        function wrap(a) {
            let total = 0;
            for (let i = 0; i < 256; i++) total = (total + a[i]) | 0;
            return total;
        }
        const signed = new Int32Array(a.buffer, a.byteOffset);
        [sum(a), wrap(a), sum(signed), wrap(signed)].join();
        "#,
        "1097364143873,2147483393,-2147483903,2147483393",
    );
    assert!(stats.loop_iterations >= 480, "{stats:?}");
}

#[test]
fn float_views_preserve_special_values_in_dense_copies_and_exits() {
    for kind in ["Float32", "Float64"] {
        let stats = differential(
            &format!(
                r#"
            function copy(src, dst, n) {{
                let last = 0.5;
                for (let i = 0; i < n; ++i) {{
                    last = src[i];
                    dst[i] = last;
                }}
                return last;
            }}
            const a = new {kind}Array(260).subarray(4).fill(1.25);
            const out = new Array(256).fill(0.5);
            a[97] = -0;
            a[127] = Infinity;
            a[128] = -Infinity;
            // Set a NaN payload directly in the buffer, bypassing JS number conversion.
            new Uint8Array(a.buffer).fill(255, a.byteOffset + 255 * a.BYTES_PER_ELEMENT);
            const last = copy(a, out, 256);
            const result = [Number.isNaN(last), Number.isNaN(out[255]), out[254],
                            Object.is(out[97], -0), out[127], out[128]];
            a[255] = -0;
            result.push(Object.is(copy(a, out, 256), -0), Object.is(out[255], -0));
            result.join();
            "#
            ),
            "true,true,1.25,true,Infinity,-Infinity,true,true",
        );
        assert!(stats.loop_iterations >= 480, "{kind}: {stats:?}");
    }
}

#[test]
fn float_views_promote_fractional_values_and_recheck_the_width() {
    let stats = differential(
        r#"
        function read(a, i) { return a[i]; }
        function sum(a, n) {
            let total = 0;
            for (let i = 0; i < n; i++) total += read(a, i);
            return total;
        }
        const a = new Float32Array(258).subarray(2).fill(0.125);
        const b = new Float64Array(257).subarray(1).fill(-0.25);
        const result = [sum(a, 256), sum(a, 256), sum(b, 256), sum(b, 257)];
        a.buffer.transferToImmutable();
        result.push(sum(a, 256));
        result.join();
        "#,
        "32,32,-64,NaN,NaN",
    );
    assert!(stats.loop_iterations >= 480, "{stats:?}");
}

#[test]
fn int32_views_recheck_offsets_lengths_and_detachment_at_entry() {
    let stats = differential_with(
        r#"
        function sum(values, n) {
            let total = 0;
            for (let i = 0; i < n; ++i) total += values[i];
            return total;
        }
        const bytes = new ArrayBuffer(520, { maxByteLength: 2048 });
        const fixed = new Int32Array(bytes, 4, 128);
        const tracking = new Int32Array(bytes, 8);
        fixed.fill(-3);
        tracking[127] = 9;
        const first = [sum(fixed, 128), sum(tracking, 128), sum(fixed, 128)];
        bytes.resize(1032);
        tracking.fill(4);
        first.push(sum(fixed, 128), sum(tracking, 256), sum(fixed, 129));
        bytes.resize(264);
        first.push(sum(fixed, 128), sum(tracking, 64));
        bytes.resize(1032);
        tracking.fill(6);
        first.push(sum(fixed, 128), sum(tracking, 256));
        const sealed = bytes.transferToImmutable();
        first.push(sum(fixed, 128), sum(tracking, 128), sum(new Int32Array(sealed, 8), 256));
        first.join();
        "#,
        "-384,-372,-384,505,1024,NaN,NaN,256,759,1536,NaN,NaN,1536",
        |context| {
            if context.jit_enabled() {
                // Exercise loop entry across calls before whole-function compilation.
                context.set_jit_thresholds(JitThresholds {
                    function_entries: u32::MAX,
                    loop_backedges: 1,
                });
            }
        },
    );
    assert!(
        stats.loop_iterations >= 850 && stats.loop_exits > 0,
        "{stats:?}"
    );
}

#[test]
fn int32_views_track_lexical_inputs_in_standard_kernels() {
    let stats = differential(
        r#"
        const values = new Int32Array(512).fill(-7);
        values[0] = -2147483648;
        function scan() {
            let total = 0;
            for (let i = 0; i < 512; ++i) total = (total + values[i]) | 0;
            return total;
        }
        String(scan());
        "#,
        "2147480071",
    );
    assert!(stats.loop_iterations >= 500, "{stats:?}");
}

#[test]
fn inlined_int32_reads_recheck_the_view_and_use_its_actual_bounds() {
    let stats = differential(
        r#"
        function read(a, i) { return a[i]; }
        function sum(a, n) {
            let total = 0;
            for (let i = 0; i < n; ++i) total += read(a, i);
            return total;
        }
        const a = new Int32Array(130).fill(3);
        const view = a.subarray(1, 129);
        Object.defineProperty(view, "length", { value: 130 });
        const values = [sum(view, 128), sum(view, 129)];
        a.fill(-2);
        values.push(sum(view, 128), sum(new Float32Array(128).fill(0.5), 128));
        const shared = new Int32Array(new SharedArrayBuffer(512)).fill(7);
        values.push(sum(shared, 128), sum(new Array(128).fill(9), 128));
        values.join();
        "#,
        "384,NaN,-256,64,896,1152",
    );
    assert!(
        stats.loop_iterations >= 240 && stats.loop_exits > 0,
        "{stats:?}"
    );
}

#[test]
fn int32_views_keep_overlapping_writes_in_program_order() {
    let stats = differential(
        r#"
        function propagate(src, dst) {
            for (let i = 0; i < 128; ++i) dst[i] = src[i] + 1;
        }
        const a = new Int32Array(129);
        a[0] = 2147483647;
        propagate(a, a.subarray(1));
        [a[1], a[128]].join();
        "#,
        "-2147483648,-2147483521",
    );
    assert!(stats.loop_iterations >= 110, "{stats:?}");
}

#[test]
fn int32_kernels_keep_negative_zero_and_overflow() {
    // The operands are int32 values from `| 0`, in a plain array and in an
    // `Int32Array`. A negative literal can be a double instead.
    let stats = differential(
        &program(
            r#"
            function kdiv(a, b, o, n) { for (var i = 0; i < n; ++i) o[i] = a[i] / b[i]; }
            function kmul(a, b, o, n) { for (var i = 0; i < n; ++i) o[i] = a[i] * b[i]; }
            function krem(a, b, o, n) { for (var i = 0; i < n; ++i) o[i] = a[i] % b[i]; }
            function kneg(a, b, o, n) { for (var i = 0; i < n; ++i) o[i] = -a[i]; }
            function show(v) { return Object.is(v, -0) ? "-0" : String(v); }
            const MIN = ~2147483647;
            const left = [0, 0, 0, MIN, 6, -6, 5, 0, -5, MIN, 7].map(x => x | 0);
            const right = [-1, -5, 5, -1, 3, 3, 0, 0, 0, 2, -2].map(x => x | 0);
            const results = [];
            for (const typed of [false, true]) {
                const a = typed ? new Int32Array(left) : left.slice();
                const b = typed ? new Int32Array(right) : right.slice();
                for (const [name, kernel] of [["div", kdiv], ["mul", kmul], ["rem", krem], ["neg", kneg]]) {
                    const out = ints(left.length);
                    for (let round = 0; round < 8; ++round) kernel(a, b, out, left.length);
                    results.push(name + ":" + out.map(show).join(","));
                }
            }
            results.join("|");
            "#,
        ),
        "div:-0,-0,0,2147483648,2,-2,Infinity,NaN,-Infinity,-1073741824,-3.5|mul:-0,-0,0,2147483648,18,-18,0,0,-0,-4294967296,-14|rem:0,0,0,-0,0,-0,NaN,NaN,NaN,-0,1|neg:-0,-0,-0,2147483648,-6,6,-5,-0,5,2147483648,-7|div:-0,-0,0,2147483648,2,-2,Infinity,NaN,-Infinity,-1073741824,-3.5|mul:-0,-0,0,2147483648,18,-18,0,0,-0,-4294967296,-14|rem:0,0,0,-0,0,-0,NaN,NaN,NaN,-0,1|neg:-0,-0,-0,2147483648,-6,6,-5,-0,5,2147483648,-7",
    );
    assert!(stats.loop_entries > 0, "{stats:?}");
}

fn differential_opt(source: &str, expected: &str) -> OptimizingStats {
    differential_opt_with(source, expected, |_| {})
}

fn differential_opt_with(
    source: &str,
    expected: &str,
    setup: impl Fn(&mut Context),
) -> OptimizingStats {
    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let mut optimized = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = super::Tier::new(4, true).expect("host optimizer");
    tier.loops.threshold = 2;
    optimized
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    optimized.set_jit_thresholds(JitThresholds {
        function_entries: 2,
        loop_backedges: 1,
    });
    let results = [&mut interpreter, &mut optimized].map(|context| {
        setup(context);
        context
            .eval(Source::from_bytes(source))
            .expect("program")
            .as_string()
            .expect("string result")
            .to_std_string_escaped()
    });
    assert_eq!(results[0], expected);
    assert_eq!(results[1], expected);
    optimized.jit_stats().expect("JIT counters").optimizing
}

#[test]
fn fast_entry_inlined_loop_call_and_aliased_views() {
    let stats = differential_opt(
        &program(
            r#"
            var DM = 268435455;
            function Limb(arr) {
                this.d = arr;
                this.t = arr.length;
            }
            Limb.prototype.am = function(i, x, w, j, c, n) {
                var xl = x & 0x3fff, xh = x >> 14;
                while (--n >= 0) {
                    var l = this.d[i] & 0x3fff;
                    var h = this.d[i++] >> 14;
                    var m = xh * l + h * xl;
                    l = xl * l + ((m & 0x3fff) << 14) + w.d[j] + c;
                    c = (l >> 28) + (m >> 14) + xh * h;
                    w.d[j++] = l & DM;
                }
                return c;
            };
            function mulKernel(x, y, r) {
                var i = 0;
                while (i < y.t) {
                    r.d[i + x.t] = x.am(0, y.d[i], r, i, 0, x.t);
                    ++i;
                }
                return r.d[r.d.length - 1];
            }
            function doubleCallAndAlias(x, r) {
                var carry = 0;
                for (var i = 0; i < x.t; ++i) {
                    var c = x.am(0, x.d[i], r, i, 0, x.t);
                    carry += r.am(i, 3, r, i, c, x.t - i);
                }
                return carry;
            }
            function makeLimb(n, seed) {
                var a = [];
                for (var i = 0; i < n; ++i) a[i] = ((i * 131 + seed) & 0x7fff) | 0;
                return new Limb(a);
            }
            var x = makeLimb(12, 17);
            var y = makeLimb(12, 29);
            var out = [];
            for (var round = 0; round < 12; ++round) {
                var r = new Limb(ints(24));
                var last = mulKernel(x, y, r);
                var c2 = doubleCallAndAlias(x, r);
                if (round === 11) {
                    out.push(last, c2, r.d[0], r.d[11], r.d[23]);
                }
            }
            out.join(',');
            "#,
        ),
        "0,13,3128,23548268,0",
    );
    assert!(
        stats.loop_compiled > 0 && stats.loop_entries > 0 && stats.loop_iterations > 100,
        "{stats:?}"
    );
}

#[test]
fn fast_dense_append_updates_aliased_views_and_respects_guards() {
    let stats = differential_opt(
        &program(
            r#"
            function Box(a) { this.d = a; this.t = a.length; }
            Box.prototype.bump = function(i, v, w, j, n) {
                var s = 0;
                while (--n >= 0) {
                    var next = (this.d[i++] + v) | 0;
                    w.d[j] = (w.d[j] + next) | 0;
                    s = (s + w.d[j++]) | 0;
                }
                return s;
            };
            // Forces >64 dense appends on `r.d` while `r.d` is aliased in both outer & callee views.
            function growAliased(x, y, r) {
                var i = 0;
                while (i < y.t) {
                    r.d[i + x.t] = x.bump(0, y.d[i], r, i, x.t);
                    ++i;
                }
                return r.d.length + ':' + r.d[r.d.length - 1];
            }
            function appendDirect(a, n) {
                for (var i = 0; i < n; ++i) a[i] = (i * 3) | 0;
                return a.length;
            }
            function appendStrict(a, n) {
                'use strict';
                for (var i = 0; i < n; ++i) a[i] = i | 0;
                return a.length;
            }
            function appendReadingLength(a, n) {
                var sum = 0;
                for (var i = 0; i < n; ++i) {
                    sum += a.length;
                    a[i] = i | 0;
                }
                return sum + ':' + a.length;
            }

            var x = new Box(ints(8));
            var y = new Box(ints(80));
            var aliasedOut = '';
            for (var round = 0; round < 10; ++round) {
                var r = new Box(ints(8));
                aliasedOut = growAliased(x, y, r);
            }

            // Warm up appendDirect & appendStrict
            for (var round = 0; round < 10; ++round) {
                appendDirect(ints(4), 60);
                appendStrict(ints(4), 60);
            }

            // Non-extensible array: sloppy ignores append, strict throws TypeError
            var nonExtSloppy = Object.preventExtensions(ints(10));
            var sloppyLen = appendDirect(nonExtSloppy, 20);
            var nonExtStrict = Object.preventExtensions(ints(10));
            var strictNonExtCaught = '';
            try { appendStrict(nonExtStrict, 20); } catch (e) { strictNonExtCaught = e.name; }

            // Non-writable length: strict throws TypeError
            var frozenLen = ints(10);
            Object.defineProperty(frozenLen, 'length', { writable: false });
            var frozenLenCaught = '';
            try { appendStrict(frozenLen, 20); } catch (e) { frozenLenCaught = e.name; }

            // Prototype indexed setter at index 25 must fire when appending
            var protoHits = [];
            Object.defineProperty(Array.prototype, '25', {
                set(v) { protoHits.push(v); },
                configurable: true,
            });
            var protoArr = ints(10);
            var protoLen = appendDirect(protoArr, 30);
            delete Array.prototype['25'];

            // Reading arr.length inside an appending loop must see live growing length
            var lenResults = [];
            for (var round = 0; round < 10; ++round) {
                lenResults.push(appendReadingLength(ints(4), 20));
            }

            [
                aliasedOut,
                sloppyLen,
                nonExtSloppy.length,
                strictNonExtCaught,
                nonExtStrict.length,
                frozenLenCaught,
                frozenLen.length,
                protoLen,
                protoHits.join(),
                lenResults[9],
            ].join('|');
            "#,
        ),
        "88:-2141529602|10|10|TypeError|10|TypeError|10|30|75|200:20",
    );
    assert!(
        stats.loop_compiled > 0 && stats.loop_entries > 0,
        "{stats:?}"
    );
}

#[test]
fn mul_neg_zero_observability_preserves_negative_zero() {
    let stats = differential_opt(
        &program(
            r#"
            function fmt(v) { return Object.is(v, -0) ? '-0' : String(v); }
            function Callee() {}
            Callee.prototype.directMul = function(a, b, n) {
                var r = 1;
                for (var i = 0; i < n; ++i) r = a[i] * b[i];
                return r;
            };
            Callee.prototype.sumTwoNegZeros = function(a, b, n) {
                var r = 1;
                for (var i = 0; i < n; ++i) {
                    var p1 = a[i] * b[i];
                    var p2 = a[i] * b[i];
                    r = p1 + p2;
                }
                return r;
            };
            Callee.prototype.sumIntAndNegZero = function(a, b, n) {
                var r = 1;
                for (var i = 0; i < n; ++i) {
                    var shift = (a[i] >> 1);
                    var prod = a[i] * b[i];
                    r = shift + prod;
                }
                return r;
            };
            function runCallee(c, a, b, n) {
                var r1 = 0, r2 = 0, r3 = 0;
                for (var i = 0; i < 4; ++i) {
                    r1 = c.directMul(a, b, n);
                    r2 = c.sumTwoNegZeros(a, b, n);
                    r3 = c.sumIntAndNegZero(a, b, n);
                }
                return [fmt(r1), fmt(r2), fmt(r3)].join(',');
            }
            function storeMul(a, b, out, n) {
                for (var i = 0; i < n; ++i) out[i] = a[i] * b[i];
                return fmt(out[n - 1]);
            }
            function escapeOnDeopt(a, b, guardArr, n) {
                var last = 1;
                try {
                    for (var i = 0; i < n; ++i) {
                        last = a[i] * b[i];
                        var g = guardArr[i];
                        if (g < 0) break;
                    }
                } catch (e) {
                    return 'caught:' + fmt(last);
                }
                return 'ok:' + fmt(last);
            }

            var c = new Callee();
            var pos = ints(16);
            var neg = ints(16).map(x => (-x - 1) | 0);
            var zeros = ints(16).map(() => 0 | 0);
            var negOnes = ints(16).map(() => -1 | 0);

            // Warm up with non-(-0) inputs so int32 kernels compile first
            for (var round = 0; round < 10; ++round) {
                var p1 = ints(16).map(x => (x + 1) | 0);
                runCallee(c, p1, p1, 16);
                storeMul(p1, p1, ints(16), 16);
                escapeOnDeopt(p1, p1, p1, 16);
            }

            // Now feed inputs that produce -0 = (0 * -1)
            var rCallee = runCallee(c, zeros, negOnes, 16);
            var rStore = storeMul(zeros, negOnes, ints(16), 16);
            // Trigger OOB getter throw mid-loop while `last` holds -0
            Object.defineProperty(Array.prototype, '5', {
                get() { throw new Error('boom'); },
                configurable: true,
            });
            var shortGuard = ints(5);
            var rDeopt = escapeOnDeopt(zeros, negOnes, shortGuard, 16);
            delete Array.prototype['5'];

            [rCallee, rStore, rDeopt, fmt(pos[0] * neg[0])].join('|');
            "#,
        ),
        "-0,-0,0|-0|caught:-0|-0",
    );
    assert!(
        stats.loop_compiled > 0 && stats.loop_entries > 0,
        "{stats:?}"
    );
}

#[test]
fn inlined_loop_call_deopts_widening_identity_and_globals() {
    let stats = differential_opt(
        &program(
            r#"
            var MASK = 0x3fff;
            function Worker(a) { this.d = a; this.t = a.length; }
            Worker.prototype.step = function(i, x, out, n) {
                var acc = 0;
                while (--n >= 0) {
                    var v = (this.d[i++] * x) + acc;
                    acc = v & MASK;
                    out[n] = v;
                }
                return acc;
            };
            function altStep(i, x, out, n) {
                return (x + n) | 0;
            }
            function driver(w, xs, out, count) {
                var total = 0;
                for (var i = 0; i < count; ++i) {
                    total += w.step(0, xs[i], out, w.t);
                }
                return total;
            }

            var w = new Worker(ints(12));
            var xs = ints(12).map(k => (k + 1) | 0);
            var out = ints(12);
            for (var round = 0; round < 10; ++round) {
                driver(w, xs, out, 12);
            }
            var baseline = driver(w, xs, out, 12);

            // 1. Mid-callee integer overflow -> must widen & produce exact double sum
            var bigW = new Worker(ints(12).map(k => (k + 100000) | 0));
            var bigXs = ints(12).map(() => 50000 | 0);
            var bigOut = ints(12);
            var overflowed = driver(bigW, bigXs, bigOut, 4) + ':' + bigOut[0];

            // 2. Global mutation between entries
            MASK = 0xff;
            var afterGlobal = driver(w, xs, out, 12);
            MASK = 0x3fff;

            // 3. Mid-callee OOB getter throw
            Object.defineProperty(Array.prototype, '6', {
                get() { throw new Error('callee-oob'); },
                configurable: true,
            });
            var shortW = new Worker(ints(6));
            shortW.t = 12;
            var calleeCaught = '';
            try { driver(shortW, xs, out, 4); } catch (e) { calleeCaught = e.message; }

            // 4. Mid-argument OOB getter throw (`xs[i]` throws before calling `w.step`)
            var shortXs = ints(6);
            var argCaught = '';
            try { driver(w, shortXs, out, 12); } catch (e) { argCaught = e.message; }
            delete Array.prototype['6'];

            // 5. Callee identity replacement between entries
            w.step = altStep;
            var afterSwap = driver(w, xs, out, 12);

            [baseline, overflowed, afterGlobal, calleeCaught, argCaught, afterSwap].join('|');
            "#,
        ),
        "5148|51840:5000557216|1308|callee-oob|callee-oob|222",
    );
    assert!(
        stats.loop_compiled > 0 && stats.loop_entries > 0,
        "{stats:?}"
    );
}

#[test]
fn inlined_loop_call_preemption_unwinds_cleanly() {
    let mut optimized = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = super::Tier::new(4, true).expect("host optimizer");
    tier.loops.threshold = 2;
    optimized
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    optimized.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let interrupt = optimized.interrupt_handle();
    optimized
        .eval(Source::from_bytes(
            r#"
            function Box(a) { this.d = a; }
            Box.prototype.spin = function(n) {
                var s = 0;
                while (--n >= 0) {
                    s = (s + this.d[n & 7]) | 0;
                }
                return s;
            };
            function run(box, outer, inner) {
                var total = 0;
                for (var i = 0; i < outer; ++i) {
                    total = (total + box.spin(inner)) | 0;
                }
                return total;
            }
            var box = new Box([1, 2, 3, 4, 5, 6, 7, 8]);
            var warm = 0;
            for (var r = 0; r < 16; ++r) warm += run(box, 12, 16);
            warm;
            "#,
        ))
        .expect("warm");
    let before = optimized.jit_stats().expect("stats").optimizing;
    assert!(
        before.loop_compiled > 0 && before.loop_entries > 0,
        "{before:?}"
    );

    interrupt.interrupt();
    optimized.preemption_countdown = 16;
    let err = optimized
        .eval(Source::from_bytes("run(box, 1000, 1000)"))
        .expect_err("preempted inlined callee loop must fail");
    assert!(err.to_string().contains("Interrupt"), "{err}");
    let after = optimized.jit_stats().expect("stats").optimizing;
    assert!(
        after.loop_entries > before.loop_entries,
        "{before:?} -> {after:?}"
    );
}

#[test]
fn guarded_dense_loop_preserves_aliased_reads_and_short_array_fallback() {
    let stats = differential_opt(
        &program(
            r#"
            function stencil(dst, src, first, n) {
                for (let i = first; i < n; ++i) {
                    dst[i] = src[i - 1] + src[i + 1];
                }
            }
            const src = doubles(32), dst = doubles(32);
            for (let j = 0; j < 12; ++j) stencil(dst, src, 1, 31);
            const alias = [1, 2, 3, 4, 5];
            stencil(alias, alias, 1, 4);
            stencil(dst, src, 30, 32);
            [dst[2], dst[30], Number.isNaN(dst[31]), alias.join(',')].join('|');
            "#,
        ),
        "5|61|true|1,4,8,13,5",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 100,
        "{stats:?}"
    );
}

#[test]
fn guarded_countdown_loop_keeps_the_final_decrement_and_checked_overflow() {
    let stats = differential_opt(
        &program(
            r#"
            function copy(dst, src, n, bias) {
                while (--n >= 0) {
                    const at = n + bias;
                    dst[n] = src[at] + src[n];
                }
                return n;
            }
            const src = ints(32), dst = ints(32);
            for (let j = 0; j < 12; ++j) copy(dst, src, 32, 0);
            src[-2147483648] = 9;
            const overflow = copy(dst, src, 2, 2147483647);
            const empty = copy(dst, src, 0, 0);
            [overflow, empty, dst[1], Number.isNaN(dst[0]), dst[31]].join('|');
            "#,
        ),
        "-1|-1|NaN|true|62",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 100,
        "{stats:?}"
    );
}

#[test]
fn descending_fill_keeps_prototype_setters_and_read_only_length() {
    let stats = differential_opt(
        r#"
        function fill(array, n) {
            "use strict";
            while (--n >= 0) array[n] = 7;
        }
        const normal = [];
        for (let j = 0; j < 20; ++j) fill(normal, 24);
        const fresh = [];
        fill(fresh, 16);

        const observed = [];
        const prototype = Object.create(Array.prototype);
        Object.defineProperty(prototype, "5", {
            set(value) { observed.push(value, this[6], this[4], this.length); }
        });
        const intercepted = [];
        Object.setPrototypeOf(intercepted, prototype);
        fill(intercepted, 8);

        const locked = [0];
        Object.defineProperty(locked, "length", { writable: false });
        let thrown = false;
        try { fill(locked, 2); } catch (err) { thrown = err instanceof TypeError; }
        [fresh.length, fresh[0], fresh[15], observed.join(','), 5 in intercepted,
         intercepted[4], locked[0], thrown].join('|');
        "#,
        "16|7|7|7,7,,8|true|7|0|true",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 100,
        "{stats:?}"
    );
}

#[test]
fn early_return_is_an_exit_from_the_loop_kernel() {
    let stats = differential_opt(
        &program(
            r#"
            function mismatch(a, b, n) {
                while (--n >= 0) {
                    const difference = a[n] - b[n];
                    if (difference !== 0) return difference;
                }
                return 0;
            }
            const a = ints(48), b = ints(48);
            let equal;
            for (let j = 0; j < 12; ++j) equal = mismatch(a, b, 48);
            b[17] = 123;
            [equal, mismatch(a, b, 48)].join('|');
            "#,
        ),
        "0|-106",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 100,
        "{stats:?}"
    );
}

#[test]
fn wide_mac_and_peeled_carry_loop_match_interpreter() {
    let stats = differential_opt(
        r#"
        var BI_DB = 28, BI_DV = 1 << 28, BI_DM = BI_DV - 1;
        function am3(i, x, w, j, c, n) {
            var xl = x & 0x3fff, xh = x >> 14;
            var this_array = this.array;
            var w_array = w.array;
            while (--n >= 0) {
                var l = this_array[i] & 0x3fff;
                var h = this_array[i++] >> 14;
                var m = xh * l + h * xl;
                l = xl * l + ((m & 0x3fff) << 14) + w_array[j] + c;
                c = (l >> 28) + (m >> 14) + xh * h;
                w_array[j++] = l & 0xfffffff;
            }
            return c;
        }
        function Big(arr, t) { this.array = arr; this.t = t; }
        Big.prototype.am = am3;
        function reduce(m, x, mpl, mph, um) {
            var x_array = x.array;
            for (var i = 0; i < m.t; ++i) {
                var j = x_array[i] & 0x7fff;
                var u0 = (j * mpl + (((j * mph + (x_array[i] >> 15) * mpl) & um) << 15)) & BI_DM;
                j = i + m.t;
                x_array[j] += m.am(0, u0, x, i, 0, m.t);
                while (x_array[j] >= BI_DV) {
                    x_array[j] -= BI_DV;
                    x_array[++j]++;
                }
            }
            return x_array[m.t] + x_array[m.t + 1] + (m.t > 0 ? x_array[2 * m.t - 1] : 0);
        }
        var m = new Big([], 19);
        for (var k = 0; k < 19; ++k) m.array.push(((k * 1234567 + 98765) & BI_DM) | 1);
        var x = new Big([], 40);
        for (var k = 0; k < 42; ++k) x.array.push((k * 7654321 + 13579) & BI_DM);
        var out = 0;
        for (var r = 0; r < 12; ++r) {
            for (var k = 0; k < 38; ++k) x.array[k] = ((k + r) * 3333333 + 17) & BI_DM;
            x.array[38] = 0; x.array[39] = 0; x.array[40] = 0; x.array[41] = 0;
            out = (out + reduce(m, x, 0x1234, 0x567, 0x1fff)) | 0;
        }
        // Dirty limb fallback + carry propagation + OOB bailout path
        x.array[0] = BI_DV + 5;
        var dirty_out = reduce(m, x, 0x1234, 0x567, 0x1fff);
        // Zero-trip outer loop
        var empty_m = new Big([1], 0);
        var zero_out = reduce(empty_m, x, 1, 1, 1);
        [out, dirty_out, zero_out].join('|');
        "#,
        "863351555|578723584|380754603",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 1000,
        "{stats:?}"
    );
}

#[test]
fn square_to_single_and_wide_mac_match_interpreter() {
    let stats = differential_opt(
        r#"
        var BI_DV = 1 << 28, BI_DM = BI_DV - 1;
        function am3(i, x, w, j, c, n) {
            var xl = x & 0x3fff, xh = x >> 14;
            var this_array = this.array;
            var w_array = w.array;
            while (--n >= 0) {
                var l = this_array[i] & 0x3fff;
                var h = this_array[i++] >> 14;
                var m = xh * l + h * xl;
                l = xl * l + ((m & 0x3fff) << 14) + w_array[j] + c;
                c = (l >> 28) + (m >> 14) + xh * h;
                w_array[j++] = l & 0xfffffff;
            }
            return c;
        }
        function Big(arr, t) { this.array = arr; this.t = t; }
        Big.prototype.am = am3;
        function squareTo(x, r) {
            var x_array = x.array;
            var r_array = r.array;
            var i = r.t = 2 * x.t;
            while (--i >= 0) r_array[i] = 0;
            for (i = 0; i < x.t - 1; ++i) {
                var c = x.am(i, x_array[i], r, 2 * i, 0, 1);
                if ((r_array[i + x.t] += x.am(i + 1, 2 * x_array[i], r, 2 * i + 1, c, x.t - i - 1)) >= BI_DV) {
                    r_array[i + x.t] -= BI_DV;
                    r_array[i + x.t + 1] = 1;
                }
            }
            if (r.t > 0) r_array[r.t - 1] += x.am(i, x_array[i], r, 2 * i, 0, 1);
            var sum = 0;
            for (var k = 0; k < r.t; ++k) sum = (sum + r_array[k]) | 0;
            return sum;
        }
        var x = new Big([], 19);
        for (var k = 0; k < 19; ++k) x.array.push(((k * 14987653 + 77777) & BI_DM) | 1);
        var r = new Big([], 0);
        for (var k = 0; k < 38; ++k) r.array.push(0);
        var acc = 0;
        for (var iter = 0; iter < 15; ++iter) {
            x.array[iter % 19] = ((x.array[iter % 19] + 0x7654321) & BI_DM);
            acc = (acc + squareTo(x, r)) | 0;
        }
        // Dirty limb + short lengths (t = 1, t = 2)
        x.array[3] = BI_DV + 3;
        var dirty = squareTo(x, r);
        var x1 = new Big([0x0abcdef], 1);
        var r1 = new Big([0, 0], 0);
        var s1 = squareTo(x1, r1);
        var x2 = new Big([0x0fffffff, 0x0fffffff], 2);
        var r2 = new Big([0, 0, 0, 0], 0);
        var s2 = squareTo(x2, r2);
        [acc, dirty, s1, s2, r2.array.join(',')].join('|');
        "#,
        "329478897|618950643|49928685|536870910|1,0,268435454,268435455",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 1000,
        "{stats:?}"
    );
}

#[test]
fn copy_and_fill_vectorized_loops_match_interpreter() {
    let stats = differential_opt(
        r#"
        function drShift(src, dst, n, t) {
            for (var i = n; i < t; ++i) dst[i - n] = src[i];
            return dst[0] + dst[t - n - 1];
        }
        function zeroFill(arr, n) {
            var i = n;
            while (--i >= 0) arr[i] = 0;
            return arr[0] + arr[n - 1];
        }
        var lengths = [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 38];
        var acc = 0;
        for (var rep = 0; rep < 12; ++rep) {
            for (var li = 0; li < lengths.length; ++li) {
                var len = lengths[li];
                var a = [];
                var b = [];
                for (var k = 0; k < len + 4; ++k) {
                    a.push((k * 131 + rep + 1) & 0xfffffff);
                    b.push(999);
                }
                acc = (acc + zeroFill(b, len + 4)) | 0;
                acc = (acc + drShift(a, b, 2, len + 2)) | 0;
                // Overlapping in-place shift (src === dst, dst offset < src offset)
                acc = (acc + drShift(a, a, 2, len + 2)) | 0;
            }
        }
        String(acc);
        "#,
        "484464",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 500,
        "{stats:?}"
    );
}

#[test]
fn prologue_pregrow_appendable_dense_array_and_bailouts() {
    let stats = differential_opt(
        r#"
        "use strict";
        var BI_DV = 1 << 28, BI_DM = BI_DV - 1;
        function am3(i, x, w, j, c, n) {
            var xl = x & 0x3fff, xh = x >> 14;
            var this_array = this.array;
            var w_array = w.array;
            while (--n >= 0) {
                var l = this_array[i] & 0x3fff;
                var h = this_array[i++] >> 14;
                var m = xh * l + h * xl;
                l = xl * l + ((m & 0x3fff) << 14) + w_array[j] + c;
                c = (l >> 28) + (m >> 14) + xh * h;
                w_array[j++] = l & 0xfffffff;
            }
            return c;
        }
        function Big(arr, t) { this.array = arr; this.t = t; }
        Big.prototype.am = am3;
        function multiplyTo(x, y, r) {
            var r_array = r.array;
            var y_array = y.array;
            var i = x.t;
            r.t = i + y.t;
            while (--i >= 0) r_array[i] = 0;
            for (i = 0; i < y.t; ++i) {
                r_array[i + x.t] = x.am(0, y_array[i], r, i, 0, x.t);
            }
            return r_array.length;
        }
        function multiplyFresh(x, y, r) {
            var r_array = r.array;
            var y_array = y.array;
            for (var i = 0; i < y.t; ++i) {
                r_array[i + x.t] = x.am(0, y_array[i], r, i, 0, x.t);
            }
            return r_array.length;
        }
        var a = new Big([3, 5, 7, 11], 4);
        var b = new Big([2, 4, 6, 8], 4);
        var sum = 0;
        for (var rep = 0; rep < 12; ++rep) {
            var fresh = new Big([], 0);
            multiplyTo(a, b, fresh);
            for (var k = 0; k < fresh.t; ++k) sum = (sum + fresh.array[k]) | 0;
        }
        // Already-large buffer skips grow helper
        var big = new Big([9, 9, 9, 9, 9, 9, 9, 9, 9, 9], 0);
        var bigLen = multiplyTo(a, b, big);
        // Zero-trip loop leaves length untouched
        var emptyB = new Big([], 0);
        var zeroR = new Big([], 0);
        var zeroLen = multiplyTo(a, emptyB, zeroR);
        // Sparse-hole bailout (arr_len < start): pure offset append leaves index 0 a hole
        function appendOffset(dst, src, off, n) {
            for (var i = 0; i < n; ++i) dst[i + off] = src[i];
            return dst.length;
        }
        var srcVals = [10, 20, 30, 40];
        for (var rep = 0; rep < 12; ++rep) {
            var denseDst = [0, 0, 0, 0];
            appendOffset(denseDst, srcVals, 4, 4);
        }
        var holeTarget = [];
        var holeLen = appendOffset(holeTarget, srcVals, 4, 4);
        var holePresent = 0 in holeTarget;
        // Zero-trip and non-positive `am` invocation on `multiplyFresh`
        for (var rep = 0; rep < 8; ++rep) {
            var tmp = new Big([0, 0, 0, 0], 0);
            multiplyFresh(a, b, tmp);
        }
        var emptyFresh = new Big([0, 0, 0, 0], 0);
        var freshLen = multiplyFresh(a, b, emptyFresh);
        // Non-writable length bailout throws TypeError in strict mode
        var locked = new Big([0, 0, 0, 0], 0);
        Object.defineProperty(locked.array, "length", { writable: false });
        var lockedThrew = false;
        try { multiplyTo(a, b, locked); } catch (e) { lockedThrew = e instanceof TypeError; }
        // Aliased array bailout (r.array === b.array)
        var aliased = new Big([1, 2, 3, 4, 0, 0, 0, 0], 4);
        var aliasOut = new Big(aliased.array, 0);
        multiplyTo(a, aliased, aliasOut);
        // Dirty limb bailout (> BI_DM)
        var dirtyB = new Big([BI_DV + 3, 1, 0, 0], 4);
        var dirtyR = new Big([], 0);
        multiplyTo(a, dirtyB, dirtyR);
        [
            sum,
            bigLen,
            big.array[0],
            big.array[7],
            big.array[9],
            zeroLen,
            holeLen,
            holePresent,
            freshLen,
            lockedThrew,
            aliasOut.array.slice(0, 8).join(','),
            dirtyR.array.slice(0, 8).join(','),
        ].join('|');
        "#,
        "6240|10|6|0|9|4|8|false|8|true|0,0,0,0,0,0,0,0|9,21,31,47,22,0,0,0",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 200,
        "{stats:?}"
    );
}

#[test]
fn dead_callee_uniform_reg_kill_and_cold_deopt_restores_live_state() {
    let stats = differential_opt(
        r#"
        "use strict";
        function helper(arr, idx, scale, extra) {
            var deadInt = (idx * 3 + 7) | 0;
            var deadFloat = extra + 0.25;
            var liveKeep = (deadInt + scale) | 0;
            var v = arr[idx];
            // Overflow / non-int path triggers a cold deopt inside the inlined callee
            // while `deadInt` and `deadFloat` are dead and `liveKeep` is live.
            var prod = v * scale + liveKeep;
            return prod + (deadFloat > 0 ? 1 : 0);
        }
        function run(arr, n, scale, extra) {
            var total = 0;
            for (var i = 0; i < n; ++i) {
                total = total + helper(arr, i, scale, extra);
            }
            return total;
        }
        var data = [];
        for (var k = 0; k < 24; ++k) data.push(k + 1);
        var warm = 0;
        for (var r = 0; r < 12; ++r) {
            warm = run(data, 24, 5, 1.5);
        }
        // Trigger i32 overflow inside the inlined callee mid-loop
        var big = data.slice();
        big[10] = 0x40000000;
        var deoptOverflow = run(big, 24, 4, 1.5);
        // Trigger non-integer element deopt inside the inlined callee mid-loop
        var mixed = data.slice();
        mixed[7] = 2.5;
        var deoptFloat = run(mixed, 24, 3, -1.0);
        [warm, deoptOverflow, deoptFloat].join('|');
        "#,
        "2640|4294969568|1951.5",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 200,
        "{stats:?}"
    );
}

#[test]
fn baseline_fast_cache_shared_across_tier_up_and_guard_dedup() {
    let stats = differential_opt(
        r#"
        function acc(box, out, n) {
            var a = box.a;
            var b = box.b;
            var s = 0;
            for (var i = 0; i < n; ++i) {
                var v = a[i] + b[i] + box.bias + box.bias;
                out[i] = v;
                s = (s + v) | 0;
            }
            return s;
        }
        var box = { a: [], b: [], bias: 3 };
        var out = [];
        for (var k = 0; k < 32; ++k) {
            box.a.push(k);
            box.b.push(k * 2);
            out.push(0);
        }
        var r1 = 0;
        for (var iter = 0; iter < 16; ++iter) {
            r1 = acc(box, out, 32);
        }
        // Mutate property type to force guard miss after baseline->opt sharing
        box.bias = 0.5;
        var r2 = acc(box, out, 8);
        [r1, r2, out[0], out[7]].join('|');
        "#,
        "1680|92|1|22",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 300,
        "{stats:?}"
    );
    // Sharing the baseline fast kernel avoids duplicate recompilation on tier-up.
    assert!(stats.loop_compiled <= 4, "{stats:?}");
}

#[test]
fn nested_inlining_op_budget_and_callee_outer_loop_match_interpreter() {
    let stats = differential_opt(
        r#"
        "use strict";
        function leaf(arr, start, len, delta) {
            var s = 0;
            for (var i = start; i < start + len; ++i) {
                arr[i] = (arr[i] + delta) | 0;
                s = (s + arr[i]) | 0;
            }
            return s;
        }
        function mid(arr, count, delta) {
            var acc = 0;
            for (var j = 0; j < count; ++j) {
                acc = (acc + leaf(arr, j, 4, delta)) | 0;
            }
            return acc;
        }
        function outer(arr, rounds, count, delta) {
            var total = 0;
            for (var r = 0; r < rounds; ++r) {
                total = (total + mid(arr, count, delta)) | 0;
            }
            return total;
        }
        var arr = [];
        for (var k = 0; k < 16; ++k) arr.push(k);
        var res = 0;
        for (var rep = 0; rep < 10; ++rep) {
            res = outer(arr, 4, 8, 1);
        }
        // Zero-trip inner and mid loops
        var zeroRes = outer(arr, 4, 0, 1);
        [res, zeroRes, arr[0], arr[7], arr[10]].join('|');
        "#,
        "17120|0|40|167|50",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations > 100,
        "{stats:?}"
    );
}

#[test]
fn mutable_object_property_call_loop_is_not_claimed_by_loop_kernels() {
    let stats = differential_opt(
        r#"
        function Node(id, next) {
            this.id = id;
            this.next = next;
        }
        Node.prototype.isSkip = function () {
            return (this.id & 1) === 1;
        };
        Node.prototype.step = function () {
            return this.next;
        };
        function Runner(head) {
            this.head = head;
            this.cur = null;
            this.lastId = 0;
        }
        Runner.prototype.run = function () {
            this.cur = this.head;
            while (this.cur != null) {
                if (this.cur.isSkip()) {
                    this.cur = this.cur.next;
                } else {
                    this.lastId = this.cur.id;
                    this.cur = this.cur.step();
                }
            }
            return this.lastId;
        };
        var head = null;
        for (var i = 10; i >= 1; i--) {
            head = new Node(i, head);
        }
        var runner = new Runner(head);
        var sum = 0;
        for (var r = 0; r < 60; r++) {
            sum += runner.run();
        }
        function tailId(queue) {
            var peek, next = queue;
            while ((peek = next.next) != null) {
                next = peek;
            }
            return next.id;
        }
        var tailSum = 0;
        for (var r = 0; r < 60; r++) {
            tailSum += tailId(head);
        }
        sum + '|' + tailSum;
        "#,
        "600|600",
    );
    assert_eq!(stats.loop_compiled, 0, "{stats:?}");
}

thread_local! {
    pub(super) static SUMMED_LANES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[test]
fn wrapping_sum_preserves_offsets_overflow_and_live_loop_state() {
    for input in [
        "new Array(260).fill(0)",
        "new Int32Array(264).subarray(3, 263)",
    ] {
        let source = format!(
            r#"
            function sum(values, start, end, seed) {{
                let total = seed;
                let i = start;
                for (; i < end; ++i) total = (total + values[i]) | 0;
                return total + i;
            }}
            const values = {input};
            for (let i = 0; i < values.length; ++i) values[i] = i % 2 ? 2147483647 : -218;
            let calls = 0;
            for (let pass = 0; pass < 12; ++pass) {{
                for (const count of [0,1,15,16,17,33,256]) {{
                    const seed = 2147483647 - pass;
                    const start = pass % 5;
                    const end = start + count;
                    const check = values.slice(start, end).reduce((s,v) => (s + v) | 0, seed);
                    if (sum(values, start, end, seed) !== check + end) throw Error('bad sum');
                    ++calls;
                }}
                values[pass] = pass;
            }}
            if (Array.isArray(values)) {{
                let reads = 0;
                Object.defineProperty(values, '-1', {{ get() {{ ++reads; return 3; }} }});
                const check = values.reduce((s,v) => (s + v) | 0, 3);
                if (sum(values, -1, 260, 0) !== check + 260 || reads !== 1)
                    throw Error('negative key skipped');
            }}
            String(calls)
        "#
        );
        for run in [differential, differential_opt] {
            SUMMED_LANES.set(0);
            let stats = run(&source, "84");
            assert!(SUMMED_LANES.get() > 2048, "{input} {stats:?}");
            assert!(
                stats.loop_iterations >= SUMMED_LANES.get() as u64,
                "{stats:?}"
            );
        }
    }
}

#[test]
fn typed_integer_sums_use_the_guarded_width_and_signedness() {
    for (kind, value) in [
        ("Int8", -128_i64),
        ("Uint8", 255),
        ("Uint8Clamped", 255),
        ("Int16", -32768),
        ("Uint16", 65535),
        ("Uint32", 4_294_967_295),
    ] {
        for (assignment, expected) in [
            ("total += a[i]", value * 127 + 17),
            (
                "total = (total + a[i]) | 0",
                i64::from((value * 127 + 17) as i32),
            ),
        ] {
            let source = format!(
                r#"
                function sum(a, start, end, seed) {{
                    let total = seed;
                    for (let i = start; i < end; ++i) {assignment};
                    return total;
                }}
                const a = new {kind}Array(144).fill(19).subarray(3, 139);
                a.fill({value}, 5, 132);
                let result;
                for (let k = 0; k < 16; ++k) {{
                    result = sum(a, 5, 132, 17);
                    if (result !== {expected}) throw Error("wrong sum");
                }}
                String(result)
                "#,
            );
            for run in [differential, differential_opt] {
                SUMMED_LANES.set(0);
                let stats = run(&source, &expected.to_string());
                assert!(
                    SUMMED_LANES.get() >= 12 * 126,
                    "{kind} {assignment} {stats:?}"
                );
            }
        }
    }
}

#[test]
fn floating_point_views_keep_sequential_addition() {
    SUMMED_LANES.set(0);
    differential(
        r#"
        function sum(a, n) {
            let total = 0;
            for (let i = 0; i < n; ++i) total += a[i];
            return total;
        }
        const f = new Float32Array(128).fill(0.5);
        f[0] = 2**60;
        f[126] = -(2**60);
        [sum(f, 128), sum(new Float64Array(f), 128)].join()
        "#,
        "0.5,0.5",
    );
    assert_eq!(SUMMED_LANES.get(), 0);
}

#[test]
fn wrapping_sum_rechecks_ranges_and_storage() {
    SUMMED_LANES.set(0);
    let stats = differential_with(
        r#"
        function sum(a, n) {
            let total = 0;
            for (let i = 0; i < n; ++i) total = (total + a[i]) | 0;
            return total;
        }
        const a = new Array(128).fill(3);
        const out = [sum(a,128), sum(a,129)];
        let reads = 0;
        delete a[42];
        Object.setPrototypeOf(a, { get 42() { ++reads; a[43] = 5; return 7; } });
        out.push(sum(a,128), reads);
        const bytes = new ArrayBuffer(512, { maxByteLength: 1024 });
        const view = new Int32Array(bytes).fill(5);
        out.push(sum(view,128));
        bytes.resize(256);
        out.push(sum(view,128), sum(view,64));
        const moved = bytes.transferToImmutable();
        out.push(sum(view,64), sum(new Int32Array(moved),64));
        out.join()
        "#,
        "384,0,390,1,640,0,320,0,320",
        |context| {
            if context.jit_enabled() {
                // Keep exercising on-stack entry as the storage changes.
                context.set_jit_thresholds(JitThresholds {
                    function_entries: u32::MAX,
                    loop_backedges: 1,
                });
            }
        },
    );
    assert!(
        SUMMED_LANES.get() >= 300 && stats.loop_exits > 0,
        "{} {stats:?}",
        SUMMED_LANES.get()
    );
}

#[test]
fn integer_sum_rejects_other_masks_and_mutations() {
    SUMMED_LANES.set(0);
    differential(
        r#"
        const values = new Int32Array(128).fill(2147483647);
        function masked(a, n) {
            let total = 0;
            for (let i = 0; i < n; ++i) total = (total + a[i]) | 1;
            return total;
        }
        function change(a, n) {
            let total = 0;
            for (let i = 0; i < n; ++i) {
                total = (total + a[i]) | 0;
                a[i] = total;
            }
            return total;
        }
        [masked(values,128), change(values,128), values[63]].join()
        "#,
        "-1,-128,-64",
    );
    assert_eq!(SUMMED_LANES.get(), 0);
}

#[test]
fn wrapping_sum_nested_loop_reloads_lexical_inputs() {
    SUMMED_LANES.set(0);
    let stats = differential(
        r#"
        const size = 257;
        const values = new Int32Array(size).fill(2147483647);
        function grouped() {
            let total = 0;
            for (let r = 0; r < 10; r++) {
                let sum = 0;
                for (let i = 0; i < size; i++) sum = (sum + values[i]) | 0;
                total = (total + sum) | 0;
                values[r]--;
            }
            return total;
        }
        String(grouped())
        "#,
        "-2615",
    );
    assert!(SUMMED_LANES.get() >= 9 * 256, "{stats:?}");
}

#[test]
fn wrapping_sum_charges_iterations_and_honors_preemption() {
    use crate::{error::EngineError, vm::clock_probe};

    let mut context = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = super::Tier::new(4, true).expect("host optimizer");
    tier.loops.threshold = 2;
    context
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let interrupt = context.interrupt_handle();
    context
        .eval(Source::from_bytes(
            r#"
        function sum(a, n) {
            let total = 0;
            for (let i = 0; i < n; ++i) total = (total + a[i]) | 0;
            return total;
        }
        const values = new Int32Array(32768).fill(3);
        values[4095] = 11;
        values[16384] = -5;
        values[32767] = 13;
        for (let r = 0; r < 16; ++r) sum(values, 256);
    "#,
        ))
        .expect("warm");
    let run = |context: &mut Context| context.eval(Source::from_bytes("sum(values,256)"));
    SUMMED_LANES.set(0);
    let before = context.jit_stats().expect("stats").optimizing;
    assert_eq!(run(&mut context).expect("sum").as_number(), Some(768.0));
    let after = context.jit_stats().expect("stats").optimizing;
    assert_eq!(SUMMED_LANES.get(), 255, "{before:?} -> {after:?}");
    assert_eq!(after.loop_iterations - before.loop_iterations, 256);
    SUMMED_LANES.set(0);
    interrupt.interrupt();
    context.preemption_countdown = 16;
    let err = run(&mut context).expect_err("bulk sum must honor interrupts");
    assert!(err.to_string().contains("Interrupt"), "{err}");
    assert_eq!(SUMMED_LANES.get(), 0);
    interrupt.clear();
    assert_eq!(run(&mut context).expect("resume").as_number(), Some(768.0));

    // An interrupt handle forces several refills in one invocation. Each
    // prefix and the scalar tail must be charged exactly once.
    let long = |ctx: &mut Context| ctx.eval(Source::from_bytes("sum(values,32768)"));
    SUMMED_LANES.set(0);
    let before = context.jit_stats().expect("stats").optimizing;
    assert_eq!(long(&mut context), Ok(98_314.into()));
    let after = context.jit_stats().expect("stats").optimizing;
    assert_eq!(after.loop_iterations - before.loop_iterations, 32_768);
    assert!(SUMMED_LANES.get() >= 32_752, "{}", SUMMED_LANES.get());

    // Expire after at least one successful chunk and verify recovery.
    SUMMED_LANES.set(0);
    clock_probe::start(Some(4));
    let result = long(&mut context);
    clock_probe::finish();
    let err = result.expect_err("deadline inside a bulk sum");
    assert_eq!(
        err.as_engine(),
        Some(&EngineError::ExecutionDeadlineExceeded)
    );
    assert!(
        (1..32_752).contains(&SUMMED_LANES.get()),
        "{}",
        SUMMED_LANES.get()
    );
    assert_eq!(long(&mut context), Ok(98_314.into()));
}

#[test]
fn integer_sum_widens_after_a_completed_chunk() {
    SUMMED_LANES.set(0);
    let stats = differential_opt_with(
        r#"
        function sum(a, n) {
            let total = 3;
            for (let i = 0; i < n; ++i) total += a[i];
            return total;
        }
        const a = new Uint16Array(40000).fill(1);
        for (let k = 0; k < 12; ++k) sum(a, 128);
        a.fill(65535, 5000);
        [sum(a, 40000), sum(a, 40000), sum(a, 40001)].join()
        "#,
        "2293730003,2293730003,NaN",
        |context| {
            drop(context.interrupt_handle());
        },
    );
    assert!(SUMMED_LANES.get() >= 32_768, "{stats:?}");
}

#[test]
fn integer_sum_preserves_ordinary_addition_across_overflow_and_cancellation() {
    for assignment in ["total += a[i]", "total = total + a[i]"] {
        let source = format!(
            r#"
            function sum(a, n, seed) {{
                let total = seed;
                for (let i = 0; i < n; ++i) {assignment};
                return total;
            }}
            const a = new Int32Array(136).subarray(3, 131).fill(7);
            for (let k = 0; k < 16; ++k) {{
                if (sum(a, 128, k) !== 896 + k) throw Error("warm");
            }}
            // Intermediate values can leave int32 and then cancel exactly.
            a.fill(2147483647, 0, 64);
            a.fill(-2147483648, 64);
            const results = [sum(a, 128, 17), sum(a, 128, -2147483584)];
            a.fill(2147483647);
            results.push(sum(a, 128, 0));
            a.fill(-2147483648);
            results.push(sum(a, 128, 0));
            a.fill(1);
            results.push(sum(a, 128, 2147483520), sum(a, 128, 0.5),
                         sum(a, 128, 2**53), sum(a, 129, 0));
            results.join()
            "#
        );
        for run in [differential, differential_opt] {
            SUMMED_LANES.set(0);
            let stats = run(
                &source,
                "-47,-2147483648,274877906816,-274877906944,2147483648,128.5,9007199254740992,NaN",
            );
            assert!(SUMMED_LANES.get() >= 14 * 127, "{assignment} {stats:?}");
        }
    }
}

#[test]
fn integer_sum_carries_wide_totals_across_preemption_checks() {
    for (array, value) in [
        ("Uint32Array", i64::from(u32::MAX)),
        ("Int32Array", i64::from(i32::MIN)),
    ] {
        let source = format!(
            r#"
            function sum(a, n, seed) {{
                let total = seed;
                for (let i = 0; i < n; ++i) total += a[i];
                return total;
            }}
            const a = new {array}(32768).fill({value});
            for (let i = 0; i < 12; ++i) sum(a, 128, 0);
            [sum(a, 32768, 0), sum(a, 32768, -(2**39))].join()
            "#
        );
        let total = value * 32768;
        SUMMED_LANES.set(0);
        let stats = differential_opt_with(
            &source,
            &format!("{total},{}", total - (1_i64 << 39)),
            |context| drop(context.interrupt_handle()),
        );
        // The warmup accounts for at most 12 * 128 lanes. Both long
        // reductions must still use the helper after the first refill.
        assert!(
            SUMMED_LANES.get() >= 2 * 32_752,
            "{array} {} {stats:?}",
            SUMMED_LANES.get()
        );
    }
}

#[test]
fn widened_integer_sum_guards_inexact_seeds() {
    let source = r#"
        function sum(a, n, seed) {
            let total = seed;
            for (let i = 0; i < n; ++i) total += a[i];
            return total;
        }
        const a = new Int32Array(128).fill(2147483647);
        for (let i = 0; i < 16; ++i) {
            if (sum(a, 128, 0) !== 274877906816) throw Error('wide total');
        }
        a.fill(1);
        const results = [0.5, -0, Infinity, -Infinity, NaN, 2**53, -(2**54),
                         2147483648, -(2**63), 2**63].map(s => sum(a, 128, s));
        // A prefix can round even when the exact final sum equals the seed.
        a.fill(0);
        a[0] = 2;
        a[1] = -2;
        results.push(sum(a, 128, 2**53 - 1));
        a[0] = -2;
        a[1] = 2;
        results.push(sum(a, 128, 1 - 2**53));
        results.join()
    "#;
    for run in [differential, differential_opt] {
        SUMMED_LANES.set(0);
        let stats = run(
            source,
            concat!(
                "128.5,128,Infinity,-Infinity,NaN,9007199254740992,-18014398509481984,2147483776,",
                "-9223372036854776000,9223372036854776000,9007199254740990,-9007199254740990"
            ),
        );
        assert!(
            SUMMED_LANES.get() >= 12 * 127,
            "{} {stats:?}",
            SUMMED_LANES.get()
        );
    }
}

#[test]
fn integer_sum_helpers_agree_on_unaligned_vector_tails() {
    let data = [i32::MAX, -2, i32::MIN, -1, 3, i32::MAX, 17].repeat(20);
    for len in 1..=128 {
        let values = &data[1..=len];
        let exact = values.iter().map(|&v| i64::from(v)).sum::<i64>() + 42;
        let cases: [(super::SumRange, i64); 4] = [
            (super::sum_integer_range::<i32, false>, exact),
            (super::sum_range_helper::<i32, false>(), exact),
            (
                super::sum_integer_range::<i32, true>,
                i64::from(exact as i32),
            ),
            (
                super::sum_range_helper::<i32, true>(),
                i64::from(exact as i32),
            ),
        ];
        for (helper, expected) in cases {
            // SAFETY: The live slice is aligned for i32 and covers len elements.
            let result = unsafe { helper(values.as_ptr().cast(), len, 42) };
            assert_eq!(result, expected, "length {len}");
        }
    }
}

#[test]
fn inlined_global_lexical_writes_follow_environment_growth_and_type_changes() {
    let mut script = String::new();
    for i in 0..512 {
        write!(script, "let padding{i};").expect("write to string");
    }
    script.push_str(
        r#"
        let result = [counter, advance(128), counter];
        counter = 0.5;
        result.push(advance(128), counter);
        counter = "a";
        advance(3);
        result.push(counter);
        result.join()
    "#,
    );
    let warm = |context: &mut Context| {
        context
            .eval(Source::from_bytes(
                r#"
                let counter = 0;
                function bump() {
                    counter = counter + 1;
                    return counter;
                }
                function advance(n) {
                    let last;
                    for (let i = 0; i < n; ++i) last = bump();
                    return last;
                }
                for (let r = 0; r < 16; ++r) advance(128);
            "#,
            ))
            .expect("warm global binding");
    };
    let expected = "2048,2176,2176,128.5,128.5,a111";
    for stats in [
        differential_with(&script, expected, warm),
        differential_opt_with(&script, expected, warm),
    ] {
        assert!(stats.loop_iterations >= 1024, "{stats:?}");
    }
}

#[test]
fn inlined_global_lexical_writes_recheck_aliases_and_commit_before_deopt() {
    let source = r#"
        let count = 0;
        function add(x) {
            count = count + 1;
            return (x + 2147483600) - 2147483600;
        }
        function sum() {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += add(i);
            return total;
        }
        function increment() { count = count + 1; return count; }
        function read() { return count; }
        function aliased() {
            let total = 0;
            for (let i = 0; i < 128; ++i) {
                total += increment() - read();
                total += count;
            }
            return total;
        }
        [sum(), count, aliased(), count].join()
    "#;
    let stats = differential(source, "8128,128,24640,256");
    assert!(
        stats.loop_iterations > 0 && stats.loop_exits > 0,
        "{stats:?}"
    );
    differential_opt(source, "8128,128,24640,256");
}

#[test]
fn global_affine_guard_misses_keep_recording_loop_heat() {
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = super::Tier::new(256, true).expect("host optimizer");
    tier.loops.threshold = 4;
    context
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let source = r#"
        var count = 0;
        function run() {
            for (let i = 0; i < 8192; ++i) set();
            if (count !== 1) throw Error("store");
            return count;
        }
        function set() { count = 1; }
        run()
    "#;
    let script =
        crate::Script::parse(Source::from_bytes(source), None, &mut context).expect("parse");
    let code = script.codeblock(&mut context).expect("code block");
    let function = code.constant_function(code.global_fns[0].function_index as usize);
    assert_eq!(
        script.evaluate(&mut context).expect("store"),
        crate::JsValue::new(1)
    );
    assert!(!function.pure_range_loop_observed());
    assert!(
        context
            .with_jit_backend(|backend| backend
                .optimizing
                .as_ref()
                .expect("tier")
                .has_hot_loop(function.debug_id))
            .expect("baseline")
    );
}

#[test]
fn discarded_global_calls_guard_target_and_binding_writes() {
    let source = r#"
        let a = 0, b = 0;
        function bump() { a++; b = b + a; }
        function run(n) {
            for (let i = 0; i < n; ++i) bump();
        }
        run(128);
        const out = [a, b];
        bump = function() { a = a - 1; };
        run(128);
        out.push(a, b);
        let effects = 0;
        Object.defineProperty(globalThis, "hook", {get() { effects++; return 3; }});
        bump = function() { a = a + hook; };
        run(128);
        out.push(a, b, effects);
        out.join()
    "#;
    for run in [differential, differential_opt] {
        let stats = run(source, "128,8256,0,8256,384,8256,128");
        assert!(stats.loop_iterations >= 120, "{stats:?}");
    }
}

#[test]
fn global_lexical_writes_survive_a_throw_after_tier_up() {
    let stats = differential_opt(
        r#"
        let count = 0;
        function bump() { count++; return count; }
        function run(stop) {
            count = 0;
            for (let i = 0; i < 128; ++i) {
                if (bump() === stop) throw Error(i + ":" + count);
            }
            return count;
        }
        for (let r = 0; r < 16; ++r) {
            if (run(-1) !== 128) throw Error("lost update");
        }
        let caught;
        try { run(64); } catch (e) { caught = e.message; }
        [caught, count, run(-1)].join()
        "#,
        "63:64,64,128",
    );
    assert!(stats.loop_iterations >= 12 * 128, "{stats:?}");
}

#[test]
fn unit_multiplier_inner_loop_versioning_preserves_ieee754() {
    let source = r#"
        function stencilInt(x, x0, rows, width, a, invC) {
            var rowSize = width + 2;
            for (var j = 1; j <= rows; j++) {
                var lastRow = (j - 1) * rowSize;
                var currentRow = j * rowSize;
                var nextRow = (j + 1) * rowSize;
                var lastX = x[currentRow];
                ++currentRow;
                for (var i = 1; i <= width; i++) {
                    lastX = x[currentRow] =
                        (x0[currentRow] + a * (lastX + x[++currentRow] + x[++lastRow] + x[++nextRow])) * invC;
                }
            }
        }
        function scaleFloat(dst, src, rows, width, scale) {
            for (var j = 0; j < rows; j++) {
                var base = j * width;
                for (var i = 0; i < width; i++) {
                    dst[base + i] = src[base + i] * scale;
                }
            }
        }

        var w = 16, r = 4, sz = (w + 2) * (r + 2);
        var x = new Array(sz);
        var x0 = new Array(sz);
        for (var k = 0; k < sz; k++) {
            x[k] = (k % 7) * 0.25 - 0.5;
            x0[k] = (k % 5) * 0.125;
        }
        for (var iter = 0; iter < 8; iter++) {
            stencilInt(x, x0, r, w, 1, 0.25);
        }
        var sum1 = 0;
        for (var k = 0; k < sz; k++) sum1 += x[k];
        // Non-unit multipliers must take the regular guarded path with exact results.
        stencilInt(x, x0, r, w, 2, 0.125);
        stencilInt(x, x0, r, w, 0, 1.0);
        stencilInt(x, x0, r, w, -1, 0.5);
        var sum2 = 0;
        for (var k = 0; k < sz; k++) sum2 += x[k];

        // Verify exact IEEE-754 identity for -0.0, +0.0, NaN, +/-Infinity, subnormals under scale === 1.0.
        var specials = [-0.0, +0.0, 1.5, -2.25, Number.MIN_VALUE, -Number.MIN_VALUE, Infinity, -Infinity, NaN, 42.5];
        var dst = new Array(specials.length);
        for (var k = 0; k < dst.length; k++) dst[k] = 0.0;
        for (var iter = 0; iter < 12; iter++) {
            scaleFloat(dst, specials, 1, specials.length, 1.0);
        }
        var eq0 = Object.is(dst[0], -0.0);
        var eq1 = Object.is(dst[1], +0.0);
        var eq4 = Object.is(dst[4], Number.MIN_VALUE);
        var eq5 = Object.is(dst[5], -Number.MIN_VALUE);
        var eq6 = dst[6] === Infinity;
        var eq7 = dst[7] === -Infinity;
        var eq8 = Number.isNaN(dst[8]);
        // Now non-unit float scales including -1.0 and -0.0.
        scaleFloat(dst, specials, 1, specials.length, -1.0);
        var neg0 = Object.is(dst[0], +0.0) && Object.is(dst[1], -0.0);
        scaleFloat(dst, specials, 1, specials.length, 0.5);
        var half2 = dst[2];
        [sum1.toFixed(8), sum2.toFixed(8), eq0, eq1, eq4, eq5, eq6, eq7, eq8, neg0, half2].join(",")
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    for run in [differential, differential_opt] {
        let stats = run(source, &expected);
        assert!(stats.loop_iterations > 0, "{stats:?}");
    }
}

#[test]
fn typed_stores_convert_and_reload_the_physical_lane() {
    for kind in [
        "Int8",
        "Uint8",
        "Uint8Clamped",
        "Int16",
        "Uint16",
        "Int32",
        "Uint32",
        "Float32",
        "Float64",
    ] {
        let source = format!(
            r#"
            const pattern = [NaN, Infinity, -Infinity, -0, 0.5, 1.5, 2.5, 254.5,
                255.5, -129.75, 65535.9, 16777217, 4294967295, -4294967297.25,
                2 ** 63 + 2048, -(2 ** 64) - 4096];
            const input = Float64Array.from({{length: 512}}, (_, i) => pattern[i % 16]);
            const expected = new {kind}Array(input);
            const backing = new {kind}Array(514).fill(17);
            const view = backing.subarray(1, 513);
            const seen = new Float64Array(512);
            function copy(src, dst, out) {{
                for (let i = 0; i < 512; i++) {{
                    dst[i] = src[i];
                    out[i] = dst[i];
                }}
            }}
            copy(input, view, seen);
            [backing[0], backing[513], expected.every((x,i) =>
                Object.is(x, view[i]) && Object.is(x, seen[i]))].join();
        "#
        );
        let stats = differential(&source, "17,17,true");
        assert!(stats.loop_iterations >= 490, "{kind}: {stats:?}");
    }
}

#[test]
fn typed_stores_in_inlined_arrows_invalidate_overlapping_views() {
    let stats = differential_opt(
        r#"
        const store = (dst, i, x) => { dst[i] = x; };
        function run(src, dst) {
            let changes = 0;
            for (let i = 0; i < 512; i++) {
                const old = src[i];
                store(dst, i, old + 1);
                changes += src[i] - old;
            }
            return changes;
        }
        const buffer = new ArrayBuffer(2048);
        const a = new Int32Array(buffer), b = new Int32Array(buffer);
        const results = [];
        for (let i = 0; i < 12; ++i) results.push(run(a, b));
        [results.every(x => x === 512), a[511], run(a, a), a[0]].join();
        "#,
        "true,12,512,13",
    );
    assert!(stats.loop_iterations > 5000, "{stats:?}");
}

#[test]
fn typed_stores_never_append_and_check_the_actual_view_on_reentry() {
    let stats = differential(
        r#"
        function fill(a, n) {
            "use strict";
            for (let i = -2; i < n; i++) a[i] = i + 1;
        }
        const storage = new Uint8Array(260).fill(9);
        const view = storage.subarray(2, 258);
        Object.defineProperty(view, "length", {value: 1000});
        fill(view, 512);
        const result = [storage[1], storage[2], storage[256], storage[257], storage[258]];
        const moved = new Uint8Array(storage.buffer.transfer());
        fill(view, 512);
        const rab = new ArrayBuffer(32, {maxByteLength: 512});
        const dynamic = new Uint8Array(rab);
        fill(dynamic, 512);
        rab.resize(4);
        fill(dynamic, 512);
        result.concat([moved[258], dynamic.length, dynamic[3]]).join();
        "#,
        "9,1,255,0,9,9,4,4",
    );
    assert!(stats.loop_iterations > 240, "{stats:?}");
}

#[test]
fn typed_stores_invalidate_loads_through_different_widths_and_offsets() {
    let stats = differential_opt(
        r#"
        const write = (a, i) => { a[i] = 65535; };
        function overwrite(words, bytes) {
            let changes = 0;
            for (let i = 0; i < 512; ++i) {
                const old = bytes[2*i + 1];
                write(words, i);
                changes += bytes[2*i + 1] - old;
            }
            return changes;
        }
        const all = new Uint8Array(1028);
        const bytes = all.subarray(2);
        const words = new Uint16Array(all.buffer, 2, 512);
        let changes = 0;
        for (let i = 0; i < 16; ++i) {
            all.fill(1);
            changes += overwrite(words, bytes);
        }
        [changes, all[1], all[1025], all[1026]].join();
        "#,
        "2080768,1,255,1",
    );
    assert!(stats.loop_iterations > 6000, "{stats:?}");
}

#[test]
fn arrow_loop_reserves_nested_deopt_frames_near_recursion_limit() {
    let stats = differential_opt_with(
        r#"
        const g = (a, i) => a[i] + 1;
        const f = (a, i) => i < 0 ? 0 : g(a, i);
        function sum(a) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += f(a, i);
            return total;
        }
        const a = new Int32Array(128);
        function descend(n) { return n ? descend(n - 1) + 1 : sum(a); }
        for (let i = 0; i < 64; ++i) sum(a);
        // Script and 29 callers leave two frames for sum -> f -> g.
        // The i32 overflow in g would require restoring all three.
        a[64] = 2147483647;
        let error;
        try { descend(28); } catch (e) { error = e.name; }
        [error, descend(27)].join();
        "#,
        "RangeError,2147483802",
        |ctx| ctx.runtime_limits_mut().set_recursion_limit(32),
    );
    assert!(
        stats.entries > 32 && stats.loop_iterations > 4096,
        "{stats:?}"
    );
}

#[test]
fn recursive_arrow_with_calling_loop_checks_each_entry_depth() {
    let stats = differential_opt_with(
        r#"
        const inc = (a, i, n) => n === 0 ? a[i] + 1 : 1;
        const run = (n, a) => {
            let total = 0;
            for (let i = 0; i < 64; ++i) total += inc(a, i, n);
            return n ? total + run(n - 1, a) : total;
        };
        const a = new Int32Array(64);
        for (let i = 0; i < 64; ++i) run(3, a);
        // Only the innermost call sees the overflowing addition.
        a[32] = 2147483647;
        let error;
        try { run(30, a); } catch (e) { error = e.name; }
        [error, run(29, a)].join();
        "#,
        "RangeError,2147485567",
        |ctx| ctx.runtime_limits_mut().set_recursion_limit(32),
    );
    assert!(
        stats.entries > 32 && stats.loop_iterations > 8192,
        "{stats:?}"
    );
}

#[test]
fn arrow_loop_restores_all_five_inlined_callees() {
    let stats = differential_opt(
        r#"
        const g = (a, i) => a[i] + 1;
        const f = (a, i) => i < 0 ? 0 : g(a, i);
        const h = (a, i) => f(a, i);
        const j = (a, i) => h(a, i);
        const k = (a, i) => i < 0 ? 0 : j(a, i);
        function sum(a) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += k(a, i);
            return total;
        }
        const a = new Int32Array(128);
        for (let i = 0; i < 32; ++i) sum(a);
        a[64] = 2147483647;
        String(sum(a));
        "#,
        "2147483775",
    );
    assert!(
        stats.loop_iterations > 2048 && stats.loop_exits > 0,
        "{stats:?}"
    );
}

#[test]
fn typed_array_loop_clamps_unboxed_i32_stores() {
    let stats = differential(
        r#"
        function fill(a) {
            for (let i = 0; i < 512; ++i) a[i] = (i - 128) | 0;
        }
        const a = new Uint8ClampedArray(512);
        fill(a);
        String(a.every((v, i) => v === Math.max(0, Math.min(i - 128, 255))));
        "#,
        "true",
    );
    assert!(
        stats.loop_iterations > 490 && stats.loop_exits == 0,
        "{stats:?}"
    );
}

#[test]
fn baseline_calling_loop_charges_host_reentry() {
    let stats = differential_with(
        r#"
        const inc = x => x + 1;
        function sum() {
            let total = 0;
            for (let i = 0; i < 128; ++i) {
                if (i >= 8) total += inc(i);
            }
            return total;
        }
        for (let i = 0; i < 32; ++i) sum();
        // The eval frame and its host reentry leave room for sum but not inc.
        let error;
        try { eval("sum()"); } catch (e) { error = e.name; }
        [error, sum()].join();
        "#,
        "RangeError,8220",
        |ctx| {
            ctx.runtime_limits_mut().set_recursion_limit(32);
            ctx.runtime_limits_mut().set_host_frame_cost(29);
        },
    );
    assert!(stats.loop_iterations > 2048, "{stats:?}");
}

#[test]
fn fifth_inlined_loop_callee_does_not_inline_builtin_past_recursion_limit() {
    let stats = differential_with(
        r#"
        const g = (a, i) => Math.floor(a[i]);
        const f = (a, i) => i < 0 ? 0 : g(a, i);
        const h = (a, i) => f(a, i);
        const j = (a, i) => h(a, i);
        const k = (a, i) => i < 0 ? 0 : j(a, i);
        function sum(a) {
            let total = 0;
            for (let i = 0; i < 128; ++i) total += k(a, i);
            return total;
        }
        const a = new Int32Array(128);
        function descend(n) { return n ? descend(n - 1) + 1 : sum(a); }
        for (let i = 0; i < 64; ++i) sum(a);
        let error = "ok";
        try { descend(24); } catch (e) { error = e.name; }
        [error, sum(a)].join();
        "#,
        "RangeError,0",
        |ctx| {
            ctx.runtime_limits_mut().set_recursion_limit(32);
        },
    );
    assert!(stats.entries > 0, "{stats:?}");
}

fn build_preemption_opt_context() -> Context {
    let mut optimized = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = super::Tier::new(4, true).expect("host optimizer");
    tier.loops.threshold = 2;
    optimized
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    optimized.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    optimized
}

fn assert_inner_while_preemption_and_loop_limit_parity(
    setup_source: &str,
    short_on_long_array_call: &str,
    preempt_call: &str,
    within_limit_call: &str,
    within_limit_expected: &str,
) {
    use crate::error::{EngineError, RuntimeLimitError};

    // 1. A TypedArray store-only inner `while` must not qualify for hoisted
    // length-based preemption budgeting (`outer_preemption_budgeted`):
    // - On a length-20 TypedArray with 1 inner trip (6-7 total iters < 16),
    //   hoisted budgeting would demand `>= 27` iters and spuriously preempt.
    // - On a length-2 TypedArray with 500 inner trips, hoisted budgeting would
    //   demand only `9 < 16` iters and skip per-iteration preemption entirely.
    let mut optimized = build_preemption_opt_context();
    let interrupt = optimized.interrupt_handle();
    optimized
        .eval(Source::from_bytes(setup_source))
        .expect("warm");
    let before = optimized.jit_stats().expect("stats").optimizing;
    assert!(
        before.loop_compiled > 0 && before.loop_entries > 0,
        "{before:?}"
    );

    interrupt.interrupt();
    optimized.preemption_countdown = 16;
    optimized.execution_deadline_check_countdown = u8::MAX;
    let short = optimized
        .eval(Source::from_bytes(short_on_long_array_call))
        .expect("typed-array store inner while must not hoist length-based preemption budget");
    assert_eq!(short, crate::JsValue::from(20));
    let after_short = optimized.jit_stats().expect("stats").optimizing;
    assert!(
        after_short.loop_entries > before.loop_entries,
        "{before:?} -> {after_short:?}"
    );
    let short_iters = after_short
        .loop_iterations
        .saturating_sub(before.loop_iterations);
    assert!(
        (1..=10).contains(&short_iters),
        "unexpected short-call iter count {short_iters} ({before:?} -> {after_short:?})"
    );

    optimized.preemption_countdown = 16;
    optimized.execution_deadline_check_countdown = u8::MAX;
    let err = optimized
        .eval(Source::from_bytes(preempt_call))
        .expect_err("preempted inner while loop must fail");
    assert_eq!(err.as_engine(), Some(&EngineError::Interrupted), "{err}");
    let after = optimized.jit_stats().expect("stats").optimizing;
    assert!(
        after.loop_entries > after_short.loop_entries,
        "{after_short:?} -> {after:?}"
    );
    let preempt_iters = after
        .loop_iterations
        .saturating_sub(after_short.loop_iterations);
    assert!(
        (1..=32).contains(&preempt_iters),
        "expected preemption inside inner while loop, ran {preempt_iters} iters ({after_short:?} -> {after:?})"
    );
    interrupt.clear();

    // 2. Finite `loop_iteration_limit` enforcement and JIT-vs-interpreter parity
    // after warming up the optimizing tier.
    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let mut limited_jit = build_preemption_opt_context();
    for context in [&mut interpreter, &mut limited_jit] {
        context
            .eval(Source::from_bytes(setup_source))
            .expect("warm");
        context.runtime_limits_mut().set_loop_iteration_limit(200);
        let value = context
            .eval(Source::from_bytes(within_limit_call))
            .expect("within limit")
            .as_string()
            .expect("string result")
            .to_std_string_escaped();
        assert_eq!(value, within_limit_expected);

        context.runtime_limits_mut().set_loop_iteration_limit(32);
        let err = context
            .eval(Source::from_bytes(preempt_call))
            .expect_err("loop_iteration_limit must fail");
        assert_eq!(
            err.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
    }
}

#[test]
fn typed_array_store_inner_while_retains_preemption_and_loop_limit_direct() {
    assert_inner_while_preemption_and_loop_limit_parity(
        r#"
        function touch(a, n) {
            var s = 0;
            while (--n >= 0) {
                s = (s + a[n] + a[n]) | 0;
            }
            return s;
        }
        function run(src, dst, outer, inner) {
            var total = 0;
            var j = 0;
            for (var i = 0; i < outer; ++i) {
                total = (total + touch(src, 4)) | 0;
                j = 0;
                while (j < inner) {
                    dst[j] = (dst[0] + i) | 0;
                    ++j;
                }
            }
            return total;
        }
        const src = new Int32Array([1, 2, 3, 4]);
        const dst = new Int32Array(2);
        const dst20 = new Int32Array(20);
        for (var w = 0; w < 16; ++w) {
            dst[0] = 0;
            dst[1] = 0;
            run(src, dst, 4, 2);
        }
        "#,
        "run(src, dst20, 1, 1)",
        "run(src, dst, 1, 500)",
        "(function() { const out = new Int32Array(2); return [run(src, out, 2, 12), out[0], out[1]].join(','); })()",
        "40,1,2",
    );
}

#[test]
fn typed_array_store_inner_while_retains_preemption_and_loop_limit_inlined_callee() {
    assert_inner_while_preemption_and_loop_limit_parity(
        r#"
        function leaf(a, n) {
            var s = 0;
            while (--n >= 0) {
                s = (s + a[n] + a[n]) | 0;
            }
            return s;
        }
        function mid(src, dst, outer, inner) {
            var total = 0;
            var j = 0;
            for (var i = 0; i < outer; ++i) {
                total = (total + leaf(src, 4)) | 0;
                j = 0;
                while (j < inner) {
                    dst[j] = (dst[0] + i) | 0;
                    ++j;
                }
            }
            return total;
        }
        function driver(src, dst, reps, outer, inner) {
            var total = 0;
            for (var r = 0; r < reps; ++r) {
                total = (total + mid(src, dst, outer, inner)) | 0;
            }
            return total;
        }
        const src = new Int32Array([1, 2, 3, 4]);
        const dst = new Int32Array(2);
        const dst20 = new Int32Array(20);
        for (var w = 0; w < 16; ++w) {
            dst[0] = 0;
            dst[1] = 0;
            driver(src, dst, 4, 2, 2);
        }
        "#,
        "driver(src, dst20, 1, 1, 1)",
        "driver(src, dst, 1, 1, 500)",
        "(function() { const out = new Int32Array(2); return [driver(src, out, 2, 2, 12), out[0], out[1]].join(','); })()",
        "80,2,3",
    );
}

#[test]
fn typed_array_read_and_ordinary_array_inner_while_loops_preserve_jit_parity() {
    use crate::error::EngineError;

    let setup = r#"
        function leaf(a, n) {
            var s = 0;
            while (--n >= 0) {
                s = (s + a[n] + a[n]) | 0;
            }
            return s;
        }
        function runTypedRead(src, dst, outer) {
            var total = 0;
            var j = 0;
            for (var i = 0; i < outer; ++i) {
                total = (total + leaf(src, 4)) | 0;
                j = 0;
                while (src[j] > 0) {
                    dst[j] = (src[j] + i) | 0;
                    ++j;
                }
            }
            return (total + dst[0] + dst[1] + dst[2] + j) | 0;
        }
        function runOrdinaryStore(src, arr, outer, inner) {
            var total = 0;
            var j = 0;
            for (var i = 0; i < outer; ++i) {
                total = (total + leaf(src, 4)) | 0;
                j = 0;
                while (j < inner) {
                    arr[j] = (i + j) | 0;
                    ++j;
                }
            }
            return (total + arr[0] + arr[1] + arr[2] + arr[3]) | 0;
        }
        function driverTypedRead(src, dst, reps, outer) {
            var total = 0;
            for (var r = 0; r < reps; ++r) {
                total = (total + runTypedRead(src, dst, outer)) | 0;
            }
            return total;
        }
        function driverOrdinaryStore(src, arr, reps, outer, inner) {
            var total = 0;
            for (var r = 0; r < reps; ++r) {
                total = (total + runOrdinaryStore(src, arr, outer, inner)) | 0;
            }
            return total;
        }
        const src = new Int32Array([1, 2, 3, 0]);
        const srcAllPos = new Int32Array([1, 2, 3, 4]);
        const dst = new Int32Array(4);
        const arr = [0, 0, 0, 0];
        const src20 = new Int32Array(20);
        src20[0] = 1;
        const dst20 = new Int32Array(20);
        const arr20 = [];
        for (var k = 0; k < 20; ++k) arr20[k] = 0;
        var directRead = 0;
        var directOrd = 0;
        var calleeRead = 0;
        var calleeOrd = 0;
        for (var w = 0; w < 16; ++w) {
            directRead = runTypedRead(src, dst, 4);
            directOrd = runOrdinaryStore(src, arr, 4, 4);
            calleeRead = driverTypedRead(src, dst, 4, 4);
            calleeOrd = driverOrdinaryStore(src, arr, 4, 4, 4);
        }
    "#;
    let parity_source = format!(
        "{setup}\nconst oobRead = runTypedRead(srcAllPos, dst, 2);\n\
         [directRead, directOrd, calleeRead, calleeOrd, oobRead].join(',');"
    );
    let stats = differential_opt(&parity_source, "66,66,264,264,53");
    assert!(
        stats.loop_compiled > 0 && stats.loop_entries > 0 && stats.loop_iterations > 200,
        "{stats:?}"
    );

    // TypedArray reads and non-appendable ordinary-array stores still prove
    // bounded exits, so length-20 arrays with 1 inner trip budget `>= 27` iters:
    // they succeed with countdown 64 and preempt in the prologue/preheader at 16.
    let mut optimized = build_preemption_opt_context();
    let interrupt = optimized.interrupt_handle();
    optimized.eval(Source::from_bytes(setup)).expect("warm");
    for (call, expected) in [
        ("runTypedRead(src20, dst20, 1)", 4),
        ("runOrdinaryStore(src, arr20, 1, 1)", 12),
        ("driverTypedRead(src20, dst20, 1, 1)", 4),
        ("driverOrdinaryStore(src, arr20, 1, 1, 1)", 12),
    ] {
        let before = optimized.jit_stats().expect("stats").optimizing;
        interrupt.interrupt();
        optimized.preemption_countdown = 64;
        optimized.execution_deadline_check_countdown = u8::MAX;
        let ok = optimized
            .eval(Source::from_bytes(call))
            .expect("budgeted call fits within countdown 64");
        assert_eq!(ok, crate::JsValue::from(expected), "{call}");
        let after_ok = optimized.jit_stats().expect("stats").optimizing;
        assert!(
            after_ok.loop_entries > before.loop_entries,
            "{call}: {before:?} -> {after_ok:?}"
        );

        optimized.preemption_countdown = 16;
        optimized.execution_deadline_check_countdown = u8::MAX;
        let err = optimized
            .eval(Source::from_bytes(call))
            .expect_err("exiting inner while must still hoist length-based preemption budget");
        assert_eq!(
            err.as_engine(),
            Some(&EngineError::Interrupted),
            "{call}: {err}"
        );
        interrupt.clear();
    }
}

#[test]
fn indexed_add_replays_the_sum_on_overflow_or_missing_elements() {
    let stats = differential(
        r#"
        function gather(a, xs, ys) {
            let s = 0;
            for (let i = 0; i < xs.length; i++) s += a[xs[i] + ys[i]];
            return s;
        }
        const xs = new Int32Array(64).fill(2);
        const ys = new Int32Array(64).fill(-1);
        const a = [1, 2, 3];
        a[-4294967296] = 17;
        a[-1] = 11;
        for (let i = 0; i < 30; ++i) gather(a, xs, ys);
        const out = [gather(a, xs, ys)];
        xs[63] = 0;
        out.push(gather(a, xs, ys));
        xs[63] = ys[63] = -2147483648;
        out.push(gather(a, xs, ys));
        xs[63] = 2147483647;
        ys[63] = 1;
        out.push(gather(new Float64Array(a), xs, ys));
        out.join(",");
        "#,
        "128,137,143,NaN",
    );
    assert!(stats.loop_entries > 0, "{stats:?}");
}

#[test]
fn fast_baseline_osr_loop_initializes_object_roots_and_activation_under_gc() {
    #[inline(never)]
    #[allow(
        clippy::large_stack_arrays,
        reason = "intentionally dirties stack memory before enter_fast_baseline"
    )]
    fn dirty_stack() -> u8 {
        let mut buf = [0xAA_u8; 65536];
        std::hint::black_box(&mut buf);
        buf[0]
    }

    let _ = std::hint::black_box(dirty_stack());
    let stats = differential_with(
        r#"
        function bump(arr, idx, add) {
            return arr[idx] + add + 1;
        }
        // Single-entry outer function keeps the inner call-bearing loop on
        // `enter_fast_baseline` OSR without compiling `runOnce` in the optimizing tier.
        function runOnce(a) {
            let total = 0;
            for (let r = 0; r < 40; r++) {
                // Allocate garbage so GC runs while `enter_fast_baseline` holds
                // `with_roots(objects, ...)` active across deopt frame restoration.
                const junk = [];
                for (let j = 0; j < 512; j++) junk.push({ x: j, y: r });
                const extra = r >= 10 ? 2147483647 : 0;
                let sum = 0;
                for (let i = 0; i < 64; i++) {
                    sum += bump(a, i, i === 32 ? extra : 0);
                }
                total += sum;
                if (junk.length === 0) total += 1;
            }
            return total;
        }
        const a = [];
        for (let i = 0; i < 64; i++) a[i] = i;
        String(runOnce(a));
        "#,
        "64424592610",
        |_| {
            let _ = std::hint::black_box(dirty_stack());
        },
    );
    assert!(
        stats.loop_entries >= 10 && stats.loop_exits > 0 && stats.compiled == 0,
        "expected repeated fast baseline OSR loop execution with callee deopts: {stats:?}"
    );
}

#[test]
fn rotated_for_loop_lsr_handles_update_clause_array_writes_without_oob() {
    let stats = differential(
        r#"
        function writeBeforeStep(a, b) {
            for (let i = 0; i < b.length; b[i] = 123, i++) {
                a[i] = 456;
            }
        }
        function writeAfterStep(a, b) {
            for (let i = 0; i < b.length - 1; i++, b[i] = 123) {
                a[i] = 456;
            }
        }
        const a = [];
        const b = [];
        const c = [];
        const d = [];
        for (let i = 0; i < 256; i++) {
            a[i] = 0;
            b[i] = 7;
            c[i] = 0;
            d[i] = 7;
        }
        for (let r = 0; r < 32; r++) {
            writeBeforeStep(a, b);
            writeAfterStep(c, d);
        }
        let sumA = 0, sumB = 0, sumC = 0, sumD = 0;
        for (let i = 0; i < 256; i++) {
            sumA += a[i];
            sumB += b[i];
            sumC += c[i];
            sumD += d[i];
        }
        [b.length, b[0], b[255], sumA, sumB, d.length, d[0], d[1], d[255], sumC, sumD].join(",");
        "#,
        "256,123,123,116736,31488,256,7,123,123,116280,31372",
    );
    assert!(
        stats.loop_compiled > 0 && stats.loop_entries > 0,
        "{stats:?}"
    );
}

#[test]
fn clamp_diamond_collapse_does_not_cross_cfg_merge_point() {
    let stats = differential(
        r#"
        function testLo(flag) {
            let sum = 0;
            for (let i = 0; i < 1000; i++) {
                let lo = 20;
                let x = flag ? 1 : 0;
                if (flag) lo = 0;
                if (x < lo) x = 0;
                else if (x > 10) x = 10;
                sum += x;
            }
            return sum;
        }
        function testHi(flag) {
            let sum = 0;
            for (let i = 0; i < 1000; i++) {
                let hi = -5;
                let x = 5;
                if (flag) hi = 10;
                if (x < 0) x = 0;
                else if (x > hi) x = 10;
                sum += x;
            }
            return sum;
        }
        const out = [];
        for (let r = 0; r < 12; r++) {
            out.push(testLo(r % 2 === 0));
            out.push(testHi(r % 2 === 0));
        }
        [testLo(false), testLo(true), testHi(false), testHi(true), out[out.length - 2], out[out.length - 1]].join(",");
        "#,
        "0,1000,10000,5000,0,10000",
    );
    assert!(stats.loop_entries > 0, "{stats:?}");
}

#[test]
fn callee_hoisted_iters_nested_deopt_does_not_underflow() {
    let stats = differential_opt(
        r#"
        function leaf(a, idx, n) {
            let s = 0;
            for (let k = 0; k < n; k++) {
                s = (s + a[idx + k]) | 0;
            }
            return s;
        }
        function mid(a, rows, cols) {
            let total = 0;
            for (let r = 0; r < rows; r++) {
                total += leaf(a, r * cols, cols);
            }
            return total;
        }
        function driver(a, reps, rows, cols) {
            let acc = 0;
            for (let t = 0; t < reps; t++) {
                acc += mid(a, rows, cols);
            }
            return acc;
        }
        const a = [];
        for (let i = 0; i < 64; i++) a[i] = i + 1;
        let warm = 0;
        for (let w = 0; w < 24; w++) {
            warm = driver(a, 4, 8, 8);
        }
        // Trigger a nested callee deopt mid-loop via non-numeric element.
        a[35] = 0.5;
        const afterDeopt = driver(a, 4, 8, 8);
        warm + "," + afterDeopt;
        "#,
        "8320,8176",
    );
    assert!(
        stats.loop_entries > 0 && stats.loop_iterations < 1_000_000_000,
        "loop_iterations must not underflow on nested callee deopt: {stats:?}"
    );
}
