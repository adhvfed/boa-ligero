use crate::{JsNativeErrorKind, TestAction, error::RuntimeLimitError, run_test_actions};
use boa_macros::js_str;

mod element_access;

#[test]
fn uint8array_constructor_length() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(4);"),
        TestAction::assert_eq("a.length", 4),
        TestAction::assert_eq("a.byteLength", 4),
    ]);
}

#[test]
fn uint8array_constructor_from_array() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array([1, 2, 3]);"),
        TestAction::assert_eq("a.length", 3),
        TestAction::assert_eq("a[1]", 2),
    ]);
}

#[test]
fn uint8array_constructor_from_array_buffer() {
    run_test_actions([
        TestAction::run("let buffer = new ArrayBuffer(4); let a = new Uint8Array(buffer);"),
        TestAction::assert_eq("a.length", 4),
    ]);
}

#[test]
fn uint8array_read_write_semantics() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(2); a[0] = 42;"),
        TestAction::assert_eq("a[0]", 42),
    ]);
}

#[test]
fn uint8array_out_of_bounds_behavior() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(2);"),
        TestAction::assert("a[10] === undefined"),
        TestAction::run("a[10] = 5;"),
        TestAction::assert_eq("a.length", 2),
    ]);
}

#[test]
fn uint8array_numeric_coercion() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(1); a[0] = 256;"),
        TestAction::assert_eq("a[0]", 0),
        TestAction::run("a[0] = -1;"),
        TestAction::assert_eq("a[0]", 255),
    ]);
}

#[test]
fn float32array_storage() {
    run_test_actions([
        TestAction::run("let f = new Float32Array(1); f[0] = 1.5;"),
        TestAction::assert_eq("f[0]", 1.5),
    ]);
}

#[test]
fn float32array_nan_behavior() {
    run_test_actions([
        TestAction::run("let f = new Float32Array(1); f[0] = 'hello';"),
        TestAction::assert("Number.isNaN(f[0])"),
    ]);
}

#[test]
fn float32_precision_behavior() {
    run_test_actions([
        TestAction::run("let f = new Float32Array(1); f[0] = 1.337;"),
        TestAction::assert("Math.fround(1.337) === f[0]"),
    ]);
}

#[test]
fn typedarray_prototype_set() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(4); a.set([1, 2], 1);"),
        TestAction::assert_eq("a[1]", 1),
        TestAction::assert_eq("a[2]", 2),
    ]);
}

#[test]
fn typedarray_prototype_fill() {
    run_test_actions([
        TestAction::run("let a = new Uint8Array(3); a.fill(7);"),
        TestAction::assert_eq("a[2]", 7),
    ]);
}

#[test]
fn typedarray_prototype_subarray_shared_memory() {
    run_test_actions([
        TestAction::run(
            "
        let a = new Uint8Array([1, 2, 3, 4]);
        let b = a.subarray(1, 3);
        b[0] = 99;
        ",
        ),
        TestAction::assert_eq("a[1]", 99),
        TestAction::assert_eq("b[0]", 99),
    ]);
}

#[test]
fn typedarray_conversion_number() {
    run_test_actions([
        TestAction::run("let a = new Int8Array([1, -1, 127]);"),
        TestAction::run("let b = new Float64Array(a);"),
        TestAction::assert_eq("b.length", 3),
        TestAction::assert_eq("b[0]", 1),
        TestAction::assert_eq("b[1]", -1),
        TestAction::assert_eq("b[2]", 127),
    ]);
}

#[test]
fn typedarray_conversion_bigint() {
    run_test_actions([
        TestAction::run("let a = new BigInt64Array([1n, -1n]);"),
        TestAction::run("let b = new BigUint64Array(a);"),
        TestAction::assert_eq("b.length", 2),
        TestAction::assert("b[0] === 1n"),
        TestAction::assert("b[1] === 0xffffffffffffffffn"),
    ]);
}

#[test]
fn typedarray_conversion_clamped() {
    run_test_actions([
        TestAction::run("let a = new Float64Array([255.5, 256.1, -0.5]);"),
        TestAction::run("let b = new Uint8ClampedArray(a);"),
        TestAction::assert_eq("b[0]", 255),
        TestAction::assert_eq("b[1]", 255),
        TestAction::assert_eq("b[2]", 0),
    ]);
}

#[test]
fn typedarray_conversion_mismatch_throws() {
    run_test_actions([
        TestAction::run("let a = new Int8Array([1]);"),
        TestAction::assert_native_error(
            "new BigInt64Array(a)",
            JsNativeErrorKind::Type,
            "Cannot initialize typed array from different content type",
        ),
        TestAction::run("let b = new BigInt64Array([1n]);"),
        TestAction::assert_native_error(
            "new Int8Array(b)",
            JsNativeErrorKind::Type,
            "Cannot initialize typed array from different content type",
        ),
    ]);
}

#[test]
fn typedarray_exotic_prevent_extensions() {
    // ref: https://github.com/tc39/test262/blob/main/test/staging/built-ins/Object/preventExtensions/preventExtensions-variable-length-typed-arrays.js
    run_test_actions([
        TestAction::run("const gsab = new SharedArrayBuffer(4, { maxByteLength: 8 });"),
        TestAction::run("const fixedLength = new Uint8Array(gsab, 0, 4);"),
        TestAction::run("const fixedLengthWithOffset = new Uint8Array(gsab, 2, 2);"),
        TestAction::run("Object.preventExtensions(fixedLength);"),
        TestAction::run("Object.preventExtensions(fixedLengthWithOffset);"),
        TestAction::assert("!Object.isExtensible(fixedLength)"),
        TestAction::assert("!Object.isExtensible(fixedLengthWithOffset)"),
        TestAction::run("const rab = new ArrayBuffer(4);"),
        TestAction::run("const fixedLength1 = new Uint8Array(rab, 0, 4);"),
        TestAction::run("const fixedLengthWithOffset1 = new Uint8Array(rab, 2, 2);"),
        TestAction::run("Object.preventExtensions(fixedLength1);"),
        TestAction::run("Object.preventExtensions(fixedLengthWithOffset1);"),
        TestAction::assert("!Object.isExtensible(fixedLength1)"),
        TestAction::assert("!Object.isExtensible(fixedLengthWithOffset1)"),
    ]);
}

#[test]
fn typed_array_traversals_respect_loop_iteration_limit() {
    run_test_actions([
        TestAction::run(
            "var loopLimitedTyped3 = new Uint8Array([1, 2, 3]);\n\
             var loopLimitedTyped4 = new Uint8Array([1, 2, 3, 4]);\n\
             var loopLimitedTyped6 = new Uint8Array([1, 2, 3, 4, 5, 6]);\n\
             var loopLimitedTarget4 = new Uint8Array(4);",
        ),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(3);
        }),
        TestAction::assert("loopLimitedTyped3.every(() => true)"),
        TestAction::assert("loopLimitedTyped3.includes(99) === false"),
        TestAction::assert_eq("loopLimitedTyped6.reverse().length", 6),
        TestAction::assert_eq("Uint8Array.from({ length: 3 }).length", 3),
        TestAction::assert_runtime_limit_error(
            "new Uint8Array({ length: 4 })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "new Uint16Array(loopLimitedTyped4)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Uint8Array.from({ length: 4 })",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.fill(0)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.filter(() => true)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.forEach(() => {})",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.includes(99)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.join(',')",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.map(value => value)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTarget4.set(loopLimitedTyped4)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.slice()",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.some(() => false)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.sort()",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.toReversed()",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.toSorted()",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.toLocaleString()",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "loopLimitedTyped4.with(0, 9)",
            RuntimeLimitError::LoopIteration,
        ),
    ]);
}

#[test]
fn uint8array_from_base64_rejects_concatenated_padded_input() {
    run_test_actions([TestAction::assert_native_error(
        "Uint8Array.fromBase64('AQ==AQ==')",
        JsNativeErrorKind::Syntax,
        "Invalid base64 string",
    )]);
}

#[test]
fn uint8array_from_base64_allows_trailing_whitespace_after_padding() {
    run_test_actions([TestAction::assert_eq(
        "Uint8Array.fromBase64('AQ== ')[0]",
        1,
    )]);
}

#[test]
fn uint8array_from_base64_rejects_trailing_non_whitespace_after_padding() {
    run_test_actions([TestAction::assert_native_error(
        "Uint8Array.fromBase64('AQ== AQ==')",
        JsNativeErrorKind::Syntax,
        "Invalid base64 string",
    )]);
}

#[test]
fn base64_observes_the_target_after_option_getters() {
    run_test_actions([
        TestAction::run(
            r#"
            const buffer = new ArrayBuffer(5, { maxByteLength: 5 });
            const tracking = new Uint8Array(buffer, 1);
            const fixed = new Uint8Array(buffer, 1, 4);
            const resizeTo = length => ({
                get alphabet() { buffer.resize(length); return 'base64'; }
            });
            const result = tracking.setFromBase64('YWJj', resizeTo(4));
            "#,
        ),
        TestAction::assert("result.read === 4 && result.written === 3"),
        TestAction::assert("tracking.toHex() === '616263'"),
        TestAction::run("buffer.resize(5)"),
        TestAction::assert_native_error(
            "fixed.setFromBase64('YWJj', resizeTo(4))",
            JsNativeErrorKind::Type,
            "TypedArray is out of bounds",
        ),
        TestAction::assert("tracking.setFromBase64('YWJj', resizeTo(1)).written === 0"),
        TestAction::assert("tracking.setFromBase64('YWJj', resizeTo(5)).written === 3"),
        TestAction::assert("tracking.toBase64(resizeTo(4)) === 'YWJj'"),
    ]);
}

#[test]
fn missing_bigint_elements_throw_during_copy() {
    run_test_actions([
        TestAction::run(
            "const buf = new ArrayBuffer(24, { maxByteLength: 24 });
             const src = new BigInt64Array(buf);
             let calls = 0;",
        ),
        TestAction::assert_native_error(
            "src.filter(() => { calls++; buf.resize(8); return true; })",
            JsNativeErrorKind::Type,
            "cannot convert undefined to a BigInt",
        ),
        TestAction::assert("calls === 3"),
        TestAction::run("buf.resize(24)"),
        TestAction::assert_native_error(
            "src.with(0, { valueOf() { buf.resize(8); return 1n; } })",
            JsNativeErrorKind::Type,
            "cannot convert undefined to a BigInt",
        ),
    ]);
}

#[test]
fn shared_byte_encodings_preserve_view_boundaries() {
    run_test_actions([
        TestAction::run(
            "const bytes = new Uint8Array(new SharedArrayBuffer(5));
             bytes.fill(255);
             const view = bytes.subarray(1, 4);",
        ),
        TestAction::assert("view.setFromHex('61626364').written === 3"),
        TestAction::assert("view.toBase64() === 'YWJj'"),
        TestAction::assert("view.setFromBase64('REVG').written === 3"),
        TestAction::assert("view.toHex() === '444546'"),
        TestAction::assert("bytes.toHex() === 'ff444546ff'"),
    ]);
}

#[test]
fn constructor_from_typed_array_converts_modularly() {
    run_test_actions([
        TestAction::run("const bytes = new Uint8Array([127, 128, 255]);"),
        TestAction::assert_eq("String(new Int8Array(bytes))", js_str!("127,-128,-1")),
        TestAction::assert_eq(
            "String(new Uint8Array(new Int16Array([-1, 256, 257, -32768])))",
            js_str!("255,0,1,0"),
        ),
        TestAction::assert_eq(
            "String(new Int16Array(new Float64Array([NaN, -Infinity, 65535.9, -32769.5, 2 ** 64])))",
            js_str!("0,0,-1,32767,0"),
        ),
        TestAction::assert_eq(
            "String(new Uint32Array(new Float32Array([-1.5, 4294967296, -0])))",
            js_str!("4294967295,0,0"),
        ),
        TestAction::assert_eq(
            "String(new Int32Array(new Uint32Array([4294967295, 2147483648])))",
            js_str!("-1,-2147483648"),
        ),
        TestAction::assert_eq(
            "String(new Uint8ClampedArray(new Float64Array([-1, 0.5, 1.5, 2.5, 254.5, 300, NaN])))",
            js_str!("0,0,2,2,254,255,0"),
        ),
        TestAction::assert_eq(
            "String(new BigUint64Array(new BigInt64Array([-1n])))",
            js_str!("18446744073709551615"),
        ),
        TestAction::assert_eq(
            "String(new BigInt64Array(new BigUint64Array([2n ** 63n])))",
            js_str!("-9223372036854775808"),
        ),
    ]);
}

#[test]
fn element_writes_reduce_large_numbers_modularly() {
    run_test_actions([
        TestAction::run("const big = [1e20, -1e20, 2 ** 70 + 2 ** 20];"),
        TestAction::assert_eq("String(new Int8Array(big))", js_str!("0,0,0")),
        TestAction::assert_eq("String(new Uint8Array(big))", js_str!("0,0,0")),
        TestAction::assert_eq("String(new Int16Array(big))", js_str!("0,0,0")),
        TestAction::assert_eq("String(new Uint16Array(big))", js_str!("0,0,0")),
        TestAction::assert_eq(
            "String(new Int32Array(big))",
            js_str!("1661992960,-1661992960,1048576"),
        ),
    ]);
}
