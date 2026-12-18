//! Element reads and writes of typed arrays, `typed[i]`, which the interpreter and the JIT serve
//! without the generic property lookup. Every script runs under each way a context can execute it.

use crate::{
    Context, JsValue, Source, js_string, object::builtins::JsArrayBuffer, property::Attribute,
};

/// A limit that no script here reaches, but that selects the metered code paths.
const LOOP_LIMIT: u64 = 100_000_000;

#[derive(Clone, Copy, Debug)]
enum Limits {
    None,
    Loops,
    LoopsAndInstructions,
}

fn contexts() -> impl Iterator<Item = (bool, Limits, Context)> {
    let tiers: &[bool] = if cfg!(feature = "jit") {
        &[false, true]
    } else {
        &[false]
    };
    tiers.iter().flat_map(|&jit| {
        [Limits::None, Limits::Loops, Limits::LoopsAndInstructions].map(|limits| {
            let builder = Context::builder();
            #[cfg(feature = "jit")]
            let builder = builder.jit(jit);
            let mut context = builder.build().expect("a context");
            if !matches!(limits, Limits::None) {
                context
                    .runtime_limits_mut()
                    .set_loop_iteration_limit(LOOP_LIMIT);
            }
            if matches!(limits, Limits::LoopsAndInstructions) {
                context.set_instruction_budget(usize::MAX / 2);
            }
            (jit, limits, context)
        })
    })
}

/// Runs a script that throws if anything it reads or writes is wrong.
fn check(source: &str) {
    const PRELUDE: &str = "
        function expect(actual, expected, what) {
            if (!Object.is(actual, expected)) {
                throw new Error(`${what}: expected ${String(expected)}, got ${String(actual)}`);
            }
        }
        const numberKinds = [Int8Array, Uint8Array, Uint8ClampedArray, Int16Array, Uint16Array,
            Int32Array, Uint32Array, Float32Array, Float64Array];
    ";
    for (jit, limits, mut context) in contexts() {
        context
            .eval(Source::from_bytes(PRELUDE))
            .expect("the prelude runs");
        if let Err(error) = context.eval(Source::from_bytes(source)) {
            panic!("jit: {jit}, limits: {limits:?}: {error}");
        }
    }
}

#[test]
fn reads_every_element_kind() {
    check(
        "
        const cases = [
            [Int8Array, [-128, -1, 127]],
            [Uint8Array, [0, 1, 255]],
            [Uint8ClampedArray, [0, 128, 255]],
            [Int16Array, [-32768, 0, 32767]],
            [Uint16Array, [0, 1, 65535]],
            [Int32Array, [-2147483648, -1, 2147483647]],
            [Uint32Array, [0, 2147483648, 4294967295]],
            [Float32Array, [-0, 1.5, NaN]],
            [Float64Array, [-0, 1e300, NaN]],
            [BigInt64Array, [-9223372036854775808n, 0n, 5n]],
            [BigUint64Array, [0n, 1n, 18446744073709551615n]],
        ].map(([Kind, values]) => [new Kind(values), values]);
        function read(a, i) { return a[i]; }
        for (let round = 0; round < 200; round++) {
            for (const [a, values] of cases) {
                for (let i = 0; i < values.length; i++) expect(read(a, i), values[i], a);
                expect(read(a, values.length), undefined, 'past the end');
                expect(read(a, -1), undefined, 'before the start');
            }
        }
        ",
    );
}

#[test]
fn canonical_numeric_keys_and_integer_reads_share_bounds() {
    check(
        "
        const a = new Int32Array([99, 7, 8]).subarray(1);
        expect(Reflect.get(a, -0), 7, 'numeric negative zero');
        for (const key of ['-0', '-1', '0.25', 'NaN', 'Infinity', '-Infinity',
                           '2', '4294967295', '18446744073709552000', '1e+100']) {
            expect(Reflect.get(a, key), undefined, key);
            expect(Reflect.has(a, key), false, key);
            expect(Object.getOwnPropertyDescriptor(a, key), undefined, key);
            expect(Reflect.set(a, key, -1), true, key);
        }
        a['01'] = 22;
        expect(a['01'], 22, 'noncanonical string');
        expect(a[0], 7, 'first element');
        expect(a[1], 8, 'last element');
        ",
    );
}

#[test]
fn shared_integer_loads_match_indexed_reads_and_copies() {
    check(
        "
        const cases = [
            [Int8Array, -128], [Uint8Array, 255], [Int16Array, -32768],
            [Uint16Array, 65535], [Int32Array, -2147483648], [Uint32Array, 4294967295],
            [BigInt64Array, -9223372036854775808n], [BigUint64Array, 18446744073709551615n],
        ];
        for (const [Kind, expected] of cases) {
            const size = Kind.BYTES_PER_ELEMENT;
            const view = new Kind(new SharedArrayBuffer(3 * size), size);
            Atomics.store(view, 1, expected);
            expect(Atomics.load(view, 1), expected, Kind.name);
            expect(view[1], expected, Kind.name);
            const Copy = typeof expected === 'bigint' ? Kind : Float64Array;
            expect(new Copy(view)[1], expected, Kind.name);
            const copy = new Copy(2);
            copy.set(view);
            expect(copy[1], expected, Kind.name);
        }
        ",
    );
}

#[cfg(feature = "float16")]
#[test]
fn float16_reads_preserve_signed_zero_and_nan() {
    check(
        "
        for (const Buffer of [ArrayBuffer, SharedArrayBuffer]) {
            const a = new Float16Array(new Buffer(8));
            a.set([-0, NaN, Infinity, 0.5]);
            const copy = new Float32Array(a);
            for (const [i, value] of [-0, NaN, Infinity, 0.5].entries()) {
                expect(a[i], value, 'float16 read');
                expect(copy[i], value, 'float16 copy');
            }
        }
        ",
    );
}

#[test]
fn writes_convert_like_set() {
    // `Reflect.set` takes the generic `[[Set]]`, so it says what each write must store.
    check(
        "
        const values = [0, -0, 1, -1, 0.5, 1.5, 2.5, -1.9, 1.9, 127, 128, 130, -129, 255, 256, 300,
            32768, 65536, 2147483647, 2147483648, -2147483649, 4294967295, 4294967303, 1e300,
            0.1, NaN, Infinity, -Infinity];
        function write(a, i, v) { a[i] = v; return a[i]; }
        for (let round = 0; round < 20; round++) {
            for (const Kind of numberKinds) {
                const fast = new Kind(1), generic = new Kind(1);
                for (const value of values) {
                    Reflect.set(generic, 0, value);
                    expect(write(fast, 0, value), generic[0], `${Kind.name} ${value}`);
                }
                expect(write(fast, 1, 7), undefined, 'past the end');
                expect(fast.length, 1, 'length');
            }
        }
        const big = new BigInt64Array(1);
        for (let i = 0; i < 100; i++) {
            write(big, 0, 3n);
            let thrown;
            try { write(big, 0, 3); } catch (error) { thrown = error.constructor; }
            expect(thrown, TypeError, 'a Number in a BigInt array');
            expect(big[0], 3n, 'unchanged');
        }
        ",
    );
}

#[test]
fn loops_over_typed_arrays_add_up() {
    check(
        "
        function sum(a, n) { let total = 0; for (let i = 0; i < n; i++) total = total + a[i]; return total; }
        function copy(from, to) { for (let i = 0; i < from.length; i++) to[i] = from[i] * 2; return to; }
        const ints = Int32Array.from({ length: 500 }, (_, i) => i - 100);
        const floats = Float64Array.from(ints, (x) => x + 0.25);
        for (let round = 0; round < 100; round++) {
            expect(sum(ints, 500), 74750, 'ints');
            expect(sum(floats, 500), 74875, 'floats');
            expect(sum(ints, 501), NaN, 'one past the end');
            expect(sum(copy(ints, new Int32Array(500)), 500), 149500, 'copy');
        }
        ",
    );
}

#[test]
fn integer_keys_do_not_reach_the_prototype_or_the_receiver() {
    check(
        "
        Int32Array.prototype[5] = 'prototype';
        const a = new Int32Array([1, 2, 3]);
        const child = { __proto__: a, at(i) { return super[i]; } };
        function read(a, i) { return a[i]; }
        for (let round = 0; round < 200; round++) {
            expect(read(a, 5), undefined, 'own lookup');
            expect(child.at(1), 2, 'super lookup');
            expect(child.at(5), undefined, 'super lookup past the end');
            expect(read(a, '1'), 2, 'string key');
            expect(read(a, -0), 1, 'negative zero key');
            expect(read(a, 1.5), undefined, 'fraction key');
        }
        delete Int32Array.prototype[5];
        ",
    );
}

#[test]
fn one_site_reads_arrays_typed_arrays_and_others() {
    check(
        "
        function read(a) { let x = a[0]; let y = a[1]; return x + y; }
        const receivers = [
            [[1, 2], 3], [new Int32Array([3, 4]), 7], ['ab', 'ab'], [new Float64Array([0.5, 1]), 1.5],
            [{ 0: 5, 1: 6 }, 11], [(function () { return arguments; })(7, 8), 15],
            [new Proxy(new Int32Array([9, 10]), { get: (t, k) => t[k] * 2 }), 38],
        ];
        for (let round = 0; round < 300; round++) {
            for (const [receiver, expected] of receivers) expect(read(receiver), expected, 'read');
        }
        ",
    );
}

#[test]
fn a_buffer_detached_during_a_loop() {
    check(
        "
        function run(a, n, detachAt) {
            let present = 0, absent = 0;
            for (let i = 0; i < n; i++) {
                if (i === detachAt) a.buffer.transferToImmutable();
                a[i] = 9;
                if (a[i] === undefined) absent++; else present++;
            }
            return present * 1000 + absent;
        }
        for (let round = 0; round < 100; round++) expect(run(new Int32Array(100), 100, -1), 100000, 'attached');
        for (let round = 0; round < 100; round++) expect(run(new Int32Array(100), 100, 60), 60040, 'detached');
        ",
    );
}

#[test]
fn a_value_conversion_that_detaches_the_buffer() {
    check(
        "
        function write(a, v) { a[0] = v; return a[0]; }
        for (let round = 0; round < 100; round++) {
            const a = new Int32Array(1);
            expect(write(a, 4), 4, 'number');
            expect(write(a, { valueOf() { a.buffer.transferToImmutable(); return 5; } }), undefined, 'detached');
        }
        ",
    );
}

#[test]
fn a_resizable_buffer_shrinks_and_grows() {
    check(
        "
        const buffer = new ArrayBuffer(16, { maxByteLength: 16 });
        const tracking = new Int32Array(buffer);
        const fixed = new Int32Array(buffer, 0, 4);
        function read(a, i) { return a[i]; }
        function write(a, i, v) { a[i] = v; }
        for (let round = 0; round < 200; round++) {
            buffer.resize(16);
            write(tracking, 3, 7);
            write(fixed, 0, 6);
            expect(read(tracking, 3), 7, 'full');
            buffer.resize(8);
            expect(read(tracking, 3), undefined, 'shrunk');
            write(tracking, 3, 8);
            expect(read(tracking, 0), 6, 'still in bounds');
            expect(read(fixed, 0), undefined, 'fixed view out of bounds');
            write(fixed, 0, 1);
            expect(read(tracking, 0), 6, 'out of bounds view writes nothing');
            buffer.resize(16);
            expect(read(tracking, 3), 0, 'regrown');
        }
        ",
    );
}

#[test]
fn views_that_share_bytes() {
    check(
        "
        function run(bytes, words, tail) {
            let total = 0;
            for (let i = 0; i < 100; i++) {
                bytes[4] = i;
                total += words[1];
                tail[0] = i + 1;
                total += bytes[4];
            }
            return total;
        }
        const buffer = new ArrayBuffer(16);
        const words = new Int32Array(buffer);
        for (let round = 0; round < 100; round++) {
            // Each turn reads `i` through `words`, then `i + 1` through `bytes`.
            expect(run(new Uint8Array(buffer), words, words.subarray(1)), 10000, 'shared bytes');
        }
        ",
    );
}

#[test]
fn immutable_and_shared_buffers() {
    check(
        "
        const frozen = new Int32Array(new Int32Array([3]).buffer.transferToImmutable());
        const shared = new Int32Array(new SharedArrayBuffer(8));
        function sloppy(a, v) { a[0] = v; return a[0]; }
        function strict(a, v) { 'use strict'; a[0] = v; return a[0]; }
        for (let round = 0; round < 200; round++) {
            expect(sloppy(frozen, 9), 3, 'ignored');
            let thrown;
            try { strict(frozen, 9); } catch (error) { thrown = error.constructor; }
            expect(thrown, TypeError, 'strict write');
            expect(strict(shared, round), round, 'shared');
        }
        ",
    );
}

#[test]
fn sorting_mixes_small_and_large_elements() {
    check(
        "
        const values = [4294967295, 1, 2147483648, 0, 2147483647, 7];
        const sorted = '0,1,7,2147483647,2147483648,4294967295';
        for (let round = 0; round < 50; round++) {
            expect(String(new Uint32Array(values).sort()), sorted, 'sort');
            expect(String(new Uint32Array(values).toSorted()), sorted, 'toSorted');
            for (const Kind of numberKinds) {
                expect(String(new Kind([3, 1, 2]).sort()), '1,2,3', Kind.name);
            }
        }
        ",
    );
}

#[test]
fn integer_elements_are_integers() {
    let mut context = Context::default();
    for source in [
        "new Int8Array([-1])[0]",
        "new Uint8Array([1])[0]",
        "new Int32Array([7])[0]",
        "new Uint32Array([7])[0]",
        "new Int32Array([7]).at(0)",
    ] {
        let value = context.eval(Source::from_bytes(source)).expect(source);
        assert!(value.as_integer32().is_some(), "{source}");
    }
}

#[test]
fn elements_of_external_bytes() {
    #[repr(C, align(64))]
    struct Bytes([i32; 16]);

    for (jit, limits, mut context) in contexts() {
        let memory = Box::into_raw(Box::new(Bytes([5; 16])));
        // SAFETY: the bytes are never freed, and are touched from here only between scripts.
        let buffer = unsafe {
            JsArrayBuffer::from_external(
                std::ptr::NonNull::new(memory.cast::<u8>()).expect("a pointer"),
                size_of::<Bytes>(),
                crate::JsObject::with_null_proto(),
                JsValue::undefined(),
                &mut context,
            )
        }
        .expect("a buffer");
        context
            .register_global_property(js_string!("external"), buffer.clone(), Attribute::all())
            .expect("a global");
        let run = "
            var view = new Int32Array(external);
            function run(a) {
                let total = 0;
                for (let i = 0; i < 16; i++) { total += a[i]; a[i] = a[i] + 1; }
                return total;
            }
            let total = 0;
            for (let round = 0; round < 100; round++) total = run(view);
            total
        ";
        let total = context.eval(Source::from_bytes(run)).expect("a total");
        assert_eq!(total.as_i32(), Some(16 * 104), "jit: {jit}, {limits:?}");
        // SAFETY: no script is running.
        assert_eq!(unsafe { (*memory).0 }, [105; 16]);

        buffer
            .detach_external(&JsValue::undefined())
            .expect("detaches");
        let after = context
            .eval(Source::from_bytes("run(view)"))
            .expect("runs detached");
        assert!(after.as_number().is_some_and(f64::is_nan), "{after:?}");
        // SAFETY: no script is running.
        assert_eq!(unsafe { (*memory).0 }, [105; 16]);
    }
}
