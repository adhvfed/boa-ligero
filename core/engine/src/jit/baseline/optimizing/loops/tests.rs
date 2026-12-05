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
