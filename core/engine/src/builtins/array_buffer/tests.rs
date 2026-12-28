use crate::object::JsArrayBuffer;
use crate::{JsNativeErrorKind, TestAction, run_test_actions};

#[test]
fn create_byte_data_block() {
    run_test_actions([TestAction::inspect_context(|context| {
        // Sunny day
        assert!(super::create_byte_data_block(100, None, context).is_ok());

        // Rainy day
        assert!(super::create_byte_data_block(u64::MAX, None, context).is_err());
    })]);
}

#[test]
fn create_shared_byte_data_block() {
    run_test_actions([TestAction::inspect_context(|context| {
        // Sunny day
        assert!(super::shared::create_shared_byte_data_block(100, context).is_ok());

        // Rainy day
        assert!(super::shared::create_shared_byte_data_block(u64::MAX, context).is_err());
    })]);
}

#[test]
fn transfer_preserves_resizability_until_fixed_length_is_requested() {
    run_test_actions([
        TestAction::run(
            r"
                const source = new ArrayBuffer(3, { maxByteLength: 6 });
                const view = new Uint8Array(source);
                view.set([7, 8, 9]);
                const moved = source.transfer(5);
            ",
        ),
        TestAction::assert("source.detached && source.byteLength === 0 && view.length === 0"),
        TestAction::assert("!moved.detached && moved.resizable && moved.maxByteLength === 6"),
        TestAction::assert("new Uint8Array(moved).join() === '7,8,9,0,0'"),
        TestAction::run("const fixed = moved.transferToFixedLength(2);"),
        TestAction::assert("moved.detached && !fixed.detached && !fixed.resizable"),
        TestAction::assert("fixed.maxByteLength === 2 && new Uint8Array(fixed).join() === '7,8'"),
        TestAction::assert("!new ArrayBuffer(0).detached"),
    ]);
}

#[test]
fn resize() {
    run_test_actions([TestAction::inspect_context(|context| {
        let data_block = super::create_byte_data_block(100, None, context).unwrap();
        let js_arr = JsArrayBuffer::from_byte_block(data_block, context)
            .unwrap()
            .with_max_byte_length(100);
        let mut arr = js_arr.borrow_mut();

        // Sunny day
        assert_eq!(arr.data_mut().resize(50), Ok(()));

        // Rainy day
        assert!(arr.data_mut().resize(u64::MAX).is_err());
    })]);
}

#[test]
fn get_values() {
    run_test_actions([
        TestAction::run(
            r#"
            var buffer = new ArrayBuffer(12);
            var sample = new DataView(buffer, 0);

            sample.setUint8(0, 127);
            sample.setUint8(1, 255);
            sample.setUint8(2, 255);
            sample.setUint8(3, 255);
            sample.setUint8(4, 128);
            sample.setUint8(5, 0);
            sample.setUint8(6, 0);
            sample.setUint8(7, 0);
            sample.setUint8(8, 1);
            sample.setUint8(9, 0);
            sample.setUint8(10, 0);
            sample.setUint8(11, 0);
        "#,
        ),
        TestAction::assert("sample.getUint32(0, false) == 2147483647"),
        TestAction::assert("sample.getUint32(1, false) == 4294967168"),
        TestAction::assert("sample.getUint32(2, false) == 4294934528"),
        TestAction::assert("sample.getUint32(3, false) == 4286578688"),
        TestAction::assert("sample.getUint32(4, false) == 2147483648"),
        TestAction::assert("sample.getUint32(5, false) == 1"),
        TestAction::assert("sample.getUint32(6, false) == 256"),
        TestAction::assert("sample.getUint32(7, false) == 65536"),
        TestAction::assert("sample.getUint32(8, false) == 16777216"),
        TestAction::assert("sample.getUint32(0, true) == 4294967167"),
        TestAction::assert("sample.getUint32(1, true) == 2164260863"),
        TestAction::assert("sample.getUint32(2, true) == 8454143"),
        TestAction::assert("sample.getUint32(3, true) == 33023"),
        TestAction::assert("sample.getUint32(4, true) == 128"),
        TestAction::assert("sample.getUint32(5, true) == 16777216"),
        TestAction::assert("sample.getUint32(6, true) == 65536"),
        TestAction::assert("sample.getUint32(7, true) == 256"),
        TestAction::assert("sample.getUint32(8, true) == 1"),
    ]);
}

#[test]
fn sort() {
    run_test_actions([
        TestAction::run(
            r#"
            // This cmp function is needed as the harness does not support TypedArray comparison.
            function cmp(a, b) {
                return a.length === b.length && a.every((v, i) => v === b[i]);
            }

            var TypedArrayCtor = [
                Int8Array,
                Uint8Array,
                Int16Array,
                Uint16Array,
                Int32Array,
                Uint32Array,
                Float32Array,
                Float64Array,
            ];

            var descending = TypedArrayCtor.map((ctor) => new ctor([4, 3, 2, 1]).sort());
            var mixed = TypedArrayCtor.map((ctor) => new ctor([3, 4, 1, 2]).sort());
            var repeating = TypedArrayCtor.map((ctor) => new ctor([0, 1, 1, 2, 3, 3, 4]).sort());
        "#,
        ),
        // Descending
        TestAction::assert("cmp(descending[0], [1, 2, 3, 4])"),
        TestAction::assert("cmp(descending[1], [1, 2, 3, 4])"),
        TestAction::assert("cmp(descending[2], [1, 2, 3, 4])"),
        TestAction::assert("cmp(descending[3], [1, 2, 3, 4])"),
        TestAction::assert("cmp(descending[4], [1, 2, 3, 4])"),
        TestAction::assert("cmp(descending[5], [1, 2, 3, 4])"),
        TestAction::assert("cmp(descending[6], [1, 2, 3, 4])"),
        TestAction::assert("cmp(descending[7], [1, 2, 3, 4])"),
        // Mixed
        TestAction::assert("cmp(mixed[0], [1, 2, 3, 4])"),
        TestAction::assert("cmp(mixed[1], [1, 2, 3, 4])"),
        TestAction::assert("cmp(mixed[2], [1, 2, 3, 4])"),
        TestAction::assert("cmp(mixed[3], [1, 2, 3, 4])"),
        TestAction::assert("cmp(mixed[4], [1, 2, 3, 4])"),
        TestAction::assert("cmp(mixed[5], [1, 2, 3, 4])"),
        TestAction::assert("cmp(mixed[6], [1, 2, 3, 4])"),
        TestAction::assert("cmp(mixed[7], [1, 2, 3, 4])"),
        // Repeating
        TestAction::assert("cmp(repeating[0], [0, 1, 1, 2, 3, 3, 4])"),
        TestAction::assert("cmp(repeating[1], [0, 1, 1, 2, 3, 3, 4])"),
        TestAction::assert("cmp(repeating[2], [0, 1, 1, 2, 3, 3, 4])"),
        TestAction::assert("cmp(repeating[3], [0, 1, 1, 2, 3, 3, 4])"),
        TestAction::assert("cmp(repeating[4], [0, 1, 1, 2, 3, 3, 4])"),
        TestAction::assert("cmp(repeating[5], [0, 1, 1, 2, 3, 3, 4])"),
        TestAction::assert("cmp(repeating[6], [0, 1, 1, 2, 3, 3, 4])"),
        TestAction::assert("cmp(repeating[7], [0, 1, 1, 2, 3, 3, 4])"),
    ]);
}

#[test]
fn sort_negative_zero() {
    run_test_actions([
        TestAction::run(
            r#"
            // This cmp function is needed as the harness does not support TypedArray comparison.
            function cmp(a, b) {
                return a.length === b.length && a.every((v, i) => v === b[i]);
            }

            var TypedArrayCtor = [Float32Array, Float64Array];
            var negativeZero = TypedArrayCtor.map((ctor) => new ctor([1, 0, -0, 2]).sort());
            var infinities = TypedArrayCtor.map((ctor) => new ctor([3, 4, Infinity, -Infinity, 1, 2]).sort());
        "#,
        ),
        TestAction::assert("cmp(negativeZero[0], [-0, 0, 1, 2])"),
        TestAction::assert("cmp(negativeZero[1], [-0, 0, 1, 2])"),
        TestAction::assert("cmp(infinities[0], [-Infinity, 1, 2, 3, 4, Infinity])"),
        TestAction::assert("cmp(infinities[1], [-Infinity, 1, 2, 3, 4, Infinity])"),
    ]);
}

#[test]
fn empty_shared_buffers_have_distinct_data_blocks() {
    let shared = super::SharedArrayBuffer::empty();
    assert!(shared.shares_data_block(&shared.clone()));
    assert!(!shared.shares_data_block(&super::SharedArrayBuffer::empty()));

    run_test_actions([
        TestAction::run("const empty = new SharedArrayBuffer(0); const copy = empty.slice();"),
        TestAction::assert("copy !== empty && copy.byteLength === 0"),
        TestAction::assert("empty.slice(-1, 1).byteLength === 0"),
        TestAction::run("empty.constructor = { [Symbol.species]: function () { return empty; } };"),
        TestAction::assert_native_error(
            "empty.slice()",
            JsNativeErrorKind::Type,
            "cannot reuse the same SharedArrayBuffer for a slice operation",
        ),
    ]);
}

/// Tests `SharedArrayBuffer.prototype.slice` which triggers `copy_shared_to_shared`
/// (the `batched_atomic_copy_forward` path).
#[test]
fn shared_array_buffer_slice() {
    run_test_actions([
        TestAction::run(
            r#"
            var sab = new SharedArrayBuffer(16);
            var view = new Uint8Array(sab);
            for (var i = 0; i < 16; i++) view[i] = i + 1;
            var sliced = sab.slice(0);
            var result = new Uint8Array(sliced);
        "#,
        ),
        // Verify all 16 bytes copied correctly (exercises u64 batch + head/tail)
        TestAction::assert("result[0] === 1"),
        TestAction::assert("result[7] === 8"),
        TestAction::assert("result[15] === 16"),
        TestAction::assert("result.length === 16"),
    ]);
}

/// Tests `SharedArrayBuffer.prototype.slice` with a partial range and odd sizes
/// to exercise alignment edge cases in the batched copy.
#[test]
fn shared_array_buffer_slice_partial() {
    run_test_actions([
        TestAction::run(
            r#"
            var sab = new SharedArrayBuffer(20);
            var view = new Uint8Array(sab);
            for (var i = 0; i < 20; i++) view[i] = i * 3;

            // Slice with odd offset and size to hit unaligned head/tail
            var sliced = sab.slice(3, 14);
            var result = new Uint8Array(sliced);
        "#,
        ),
        TestAction::assert("result.length === 11"),
        TestAction::assert("result[0] === 9"),
        TestAction::assert("result[10] === 39"),
    ]);
}

/// Tests TypedArray.set from a SharedArrayBuffer-backed array to a regular
/// ArrayBuffer-backed array, triggering `batched_copy_atomic_to_bytes`.
#[test]
fn shared_to_regular_typed_array_set() {
    run_test_actions([
        TestAction::run(
            r#"
            var sab = new SharedArrayBuffer(16);
            var src = new Uint8Array(sab);
            for (var i = 0; i < 16; i++) src[i] = 100 + i;

            var ab = new ArrayBuffer(16);
            var dest = new Uint8Array(ab);
            dest.set(src);
        "#,
        ),
        TestAction::assert("dest[0] === 100"),
        TestAction::assert("dest[7] === 107"),
        TestAction::assert("dest[15] === 115"),
    ]);
}

/// Tests TypedArray.set from a regular ArrayBuffer-backed array to a
/// SharedArrayBuffer-backed array, triggering `batched_copy_bytes_to_atomic`.
#[test]
fn regular_to_shared_typed_array_set() {
    run_test_actions([
        TestAction::run(
            r#"
            var ab = new ArrayBuffer(16);
            var src = new Uint8Array(ab);
            for (var i = 0; i < 16; i++) src[i] = 200 + i;

            var sab = new SharedArrayBuffer(16);
            var dest = new Uint8Array(sab);
            dest.set(src);
        "#,
        ),
        TestAction::assert("dest[0] === 200"),
        TestAction::assert("dest[7] === 207"),
        TestAction::assert("dest[15] === 215"),
    ]);
}

/// Tests forward `copyWithin` on a SharedArrayBuffer-backed typed array,
/// triggering `copy_shared_to_shared` via `memmove`.
#[test]
fn shared_typed_array_copy_within() {
    run_test_actions([
        TestAction::run(
            r#"
            var sab = new SharedArrayBuffer(16);
            var arr = new Uint8Array(sab);
            for (var i = 0; i < 16; i++) arr[i] = i + 1;

            // Forward copy: copies bytes 4..12 to offset 0
            arr.copyWithin(0, 4, 12);
        "#,
        ),
        TestAction::assert("arr[0] === 5"),
        TestAction::assert("arr[7] === 12"),
        TestAction::assert("arr[8] === 9"),
    ]);
}

/// Tests backward `copyWithin` on a SharedArrayBuffer-backed typed array,
/// triggering `copy_shared_to_shared_backwards` when source and dest overlap.
#[test]
fn shared_typed_array_copy_within_backward() {
    run_test_actions([
        TestAction::run(
            r#"
            var sab = new SharedArrayBuffer(16);
            var arr = new Uint8Array(sab);
            for (var i = 0; i < 16; i++) arr[i] = i + 1;

            // Backward copy: copies bytes 0..8 to offset 4 (overlapping)
            arr.copyWithin(4, 0, 8);
        "#,
        ),
        TestAction::assert("arr[0] === 1"),
        TestAction::assert("arr[3] === 4"),
        TestAction::assert("arr[4] === 1"),
        TestAction::assert("arr[11] === 8"),
        TestAction::assert("arr[12] === 13"),
    ]);
}

/// Tests zero-length slice to exercise the `count == 0` early return.
#[test]
fn shared_array_buffer_slice_empty() {
    run_test_actions([
        TestAction::run(
            r#"
            var sab = new SharedArrayBuffer(16);
            var view = new Uint8Array(sab);
            for (var i = 0; i < 16; i++) view[i] = i + 1;
            var sliced = sab.slice(5, 5);
            var result = new Uint8Array(sliced);
        "#,
        ),
        TestAction::assert("result.length === 0"),
    ]);
}

#[test]
fn immutable_array_buffer() {
    run_test_actions([
        TestAction::run(
            r#"
            const ab = new ArrayBuffer(4);
            const u8 = new Uint8Array(ab);
            u8.set([10, 20, 30, 40]);

            const sliced = ab.sliceToImmutable(1, 3);
            const slicedView = new Uint8Array(sliced);

            const imm = ab.transferToImmutable();
            const immView = new Uint8Array(imm);
            const immDv = new DataView(imm);

            function throwsTypeError(fn) {
                try {
                    fn();
                    return false;
                } catch (e) {
                    return e instanceof TypeError;
                }
            }
        "#,
        ),
        TestAction::assert("ab.byteLength === 0"),
        TestAction::assert("ab.immutable === false"),
        TestAction::assert("sliced.immutable === true"),
        TestAction::assert("sliced.byteLength === 2"),
        TestAction::assert("slicedView[0] === 20 && slicedView[1] === 30"),
        TestAction::assert("imm.immutable === true"),
        TestAction::assert("imm.resizable === false"),
        TestAction::assert("imm.byteLength === 4"),
        TestAction::assert("immView[0] === 10 && immView[3] === 40"),
        TestAction::assert("immDv.getUint8(2) === 30"),
        TestAction::assert("throwsTypeError(() => imm.resize(2))"),
        TestAction::assert("throwsTypeError(() => imm.transferToImmutable())"),
        TestAction::run("immView[0] = 99;"),
        TestAction::assert("throwsTypeError(() => { 'use strict'; immView[0] = 99; })"),
        TestAction::assert("throwsTypeError(() => immView.set([1, 2]))"),
        TestAction::assert("throwsTypeError(() => immView.copyWithin(0, 1))"),
        TestAction::assert("throwsTypeError(() => immDv.setUint8(0, 99))"),
        TestAction::assert("throwsTypeError(() => Atomics.store(immView, 0, 1))"),
        TestAction::assert("Atomics.load(immView, 0) === 10"),
        TestAction::assert("immView.subarray(1)[0] === 20"),
        TestAction::run(
            r#"
            let calls = 0;
            const value = { valueOf() { calls++; return 0; } };
            const inherited = Object.create(immView);
            const descriptor = Object.getOwnPropertyDescriptor(immView, '0');
            function ImmutableResult() { return immView; }
            const src = new Uint8Array(1);
            src.constructor = { [Symbol.species]: ImmutableResult };
            "#,
        ),
        TestAction::assert(
            "!descriptor.writable && !descriptor.configurable && descriptor.enumerable",
        ),
        TestAction::assert("Reflect.defineProperty(immView, '0', descriptor)"),
        TestAction::assert("!Reflect.defineProperty(immView, '0', { value })"),
        TestAction::assert("!Reflect.set(immView, '0', value)"),
        TestAction::assert("!Reflect.set(inherited, '0', value) && !Object.hasOwn(inherited, '0')"),
        TestAction::assert("!Reflect.set(immView, '-0', value)"),
        TestAction::assert("Reflect.set(immView, '01', value) && immView['01'] === value"),
        TestAction::assert("throwsTypeError(() => immView.set([], value))"),
        TestAction::assert("throwsTypeError(() => immView.fill(value))"),
        TestAction::assert("throwsTypeError(() => Atomics.add(immView, value, value))"),
        TestAction::assert("throwsTypeError(() => Uint8Array.from.call(ImmutableResult, [value]))"),
        TestAction::assert("throwsTypeError(() => src.map(() => { calls++; return 1; }))"),
        TestAction::assert("calls === 0"),
        TestAction::assert("immView[0] === 10"),
    ]);
}

#[test]
fn immutable_slice_rechecks_original_bounds_after_coercion() {
    run_test_actions([
        TestAction::run(
            "const source = new ArrayBuffer(8, { maxByteLength: 8 });
             const shrink = { valueOf() { source.resize(2); return 6; } };",
        ),
        TestAction::assert("source.sliceToImmutable(shrink, 1).byteLength === 0"),
        TestAction::run("source.resize(8)"),
        TestAction::assert_native_error(
            "source.sliceToImmutable(0, shrink)",
            JsNativeErrorKind::Range,
            "ArrayBuffer shrank below the end of the requested slice",
        ),
        TestAction::assert_native_error(
            "source.sliceToImmutable(0, { valueOf() { source.transferToImmutable(); return 1; } })",
            JsNativeErrorKind::Type,
            "ArrayBuffer detached while ArrayBuffer.sliceToImmutable was running",
        ),
    ]);
}

mod external {
    use std::cell::Cell;
    use std::ptr::NonNull;
    use std::rc::Rc;

    use boa_gc::{Finalize, Trace};

    use super::super::AlignedVec;
    use crate::object::JsArrayBuffer;
    use crate::property::Attribute;
    use crate::symbol::JsSymbol;
    use crate::{
        Context, JsData, JsObject, JsValue, Source, TestAction, js_string, run_test_actions,
    };

    /// An owner that reports when the collector finalizes it.
    #[derive(Trace, JsData)]
    #[boa_gc(unsafe_no_drop)]
    struct Owner {
        #[unsafe_ignore_trace]
        finalized: Rc<Cell<bool>>,
    }

    impl Finalize for Owner {
        fn finalize(&self) {
            self.finalized.set(true);
        }
    }

    /// Bytes that live outside the engine. They are never freed in these tests.
    fn outside_bytes(len: usize) -> NonNull<u8> {
        let mut bytes = std::mem::ManuallyDrop::new(AlignedVec::<u8>::from_iter(0, 0..len as u8));
        NonNull::new(bytes.as_mut_ptr()).expect("a pointer")
    }

    fn external_buffer(
        ptr: NonNull<u8>,
        len: usize,
        owner: JsObject,
        key: &JsValue,
        context: &mut Context,
    ) -> JsArrayBuffer {
        // SAFETY: The bytes are never freed, and the tests touch them only
        // while no borrow of the buffer is alive.
        let buffer = unsafe { JsArrayBuffer::from_external(ptr, len, owner, key.clone(), context) }
            .expect("a buffer");
        context
            .register_global_property(js_string!("external"), buffer.clone(), Attribute::all())
            .expect("a global");
        buffer
    }

    fn key() -> JsValue {
        JsSymbol::new(Some(js_string!("key")))
            .expect("a symbol")
            .into()
    }

    fn eval(context: &mut Context, source: &str) -> JsValue {
        context
            .eval(Source::from_bytes(source))
            .expect("the script runs")
    }

    #[test]
    fn reads_and_writes_the_outside_bytes() {
        run_test_actions([TestAction::inspect_context(|context| {
            let ptr = outside_bytes(128);
            external_buffer(ptr, 128, JsObject::with_null_proto(), &key(), context);

            eval(
                context,
                "var view = new Uint8Array(external); view[3] = 99;",
            );
            // SAFETY: No borrow of the buffer is alive.
            assert_eq!(unsafe { ptr.add(3).read() }, 99);

            // SAFETY: No borrow of the buffer is alive.
            unsafe { ptr.add(5).write(11) };
            assert_eq!(eval(context, "view[5]").as_number(), Some(11.0));
            assert_eq!(
                eval(context, "external.byteLength").as_number(),
                Some(128.0)
            );

            let sum = eval(
                context,
                "new Float64Array(external, 8, 2)[1] = 1.5; new Float64Array(external, 16, 1)[0]",
            );
            assert_eq!(sum.as_number(), Some(1.5));
        })]);
    }

    #[test]
    fn cannot_be_transferred_or_resized_and_detaches_only_with_its_key() {
        run_test_actions([TestAction::inspect_context(|context| {
            let ptr = outside_bytes(64);
            let key = key();
            let buffer = external_buffer(ptr, 64, JsObject::with_null_proto(), &key, context);
            eval(context, "var view = new Uint8Array(external);");

            for (method, args) in [
                ("transfer", ""),
                ("transferToFixedLength", ""),
                ("transferToImmutable", ""),
                ("resize", "8"),
            ] {
                let method = format!("external.{method}");
                assert!(eval(context, &method).is_callable(), "{method}");
                let call = format!("{method}({args})");
                let name = eval(
                    context,
                    &format!("try {{ {call}; 'no error' }} catch (e) {{ e.name }}"),
                );
                assert_eq!(
                    name.to_string(context).unwrap().to_std_string_escaped(),
                    "TypeError",
                    "{call}"
                );
            }
            assert_eq!(eval(context, "external.byteLength").as_number(), Some(64.0));

            assert!(buffer.detach(&JsValue::undefined()).is_err());
            assert!(
                buffer.detach(&key).is_err(),
                "the engine has no vector to hand back"
            );
            assert!(buffer.detach_external(&JsValue::undefined()).is_err());
            assert!(!buffer.is_borrowed());
            assert!(buffer.is_external());

            buffer
                .detach_external(&key)
                .expect("the right key detaches");
            assert!(!buffer.is_external());
            assert_eq!(eval(context, "external.byteLength").as_number(), Some(0.0));
            assert_eq!(eval(context, "view.length").as_number(), Some(0.0));
            buffer
                .detach_external(&key)
                .expect("a detached buffer stays detached");
        })]);
    }

    #[test]
    fn reports_a_borrow_while_a_slice_of_the_bytes_is_alive() {
        run_test_actions([TestAction::inspect_context(|context| {
            let ptr = outside_bytes(16);
            let buffer = external_buffer(ptr, 16, JsObject::with_null_proto(), &key(), context);
            assert!(!buffer.is_borrowed());
            {
                let bytes = buffer.data().expect("attached");
                assert_eq!(bytes.len(), 16);
                assert!(buffer.is_borrowed());
            }
            assert!(!buffer.is_borrowed());
        })]);
    }

    #[test]
    fn keeps_its_owner_alive_until_it_is_detached() {
        run_test_actions([TestAction::inspect_context(|context| {
            let finalized = Rc::new(Cell::new(false));
            let key = key();
            let buffer = {
                let owner = JsObject::from_proto_and_data(
                    None,
                    Owner {
                        finalized: finalized.clone(),
                    },
                );
                external_buffer(outside_bytes(16), 16, owner.upcast(), &key, context)
            };
            boa_gc::force_collect();
            assert!(!finalized.get(), "the buffer holds its owner");
            buffer.detach_external(&key).expect("detaches");
            boa_gc::force_collect();
            assert!(finalized.get(), "a detached buffer lets go of its owner");
        })]);
    }

    #[test]
    #[should_panic(expected = "aligned to 64 bytes")]
    fn refuses_bytes_that_are_not_aligned_like_an_aligned_vec() {
        run_test_actions([TestAction::inspect_context(|context| {
            let ptr = outside_bytes(128);
            // SAFETY: The test only checks the alignment. The bytes are valid.
            let buffer = unsafe {
                JsArrayBuffer::from_external(
                    ptr.add(1),
                    64,
                    JsObject::with_null_proto(),
                    JsValue::undefined(),
                    context,
                )
            };
            drop(buffer);
        })]);
    }
}

#[test]
fn data_view_coercion_can_modify_the_view() {
    run_test_actions([
        TestAction::run(
            "const view = new DataView(new ArrayBuffer(1));
             view.setUint8(0, { valueOf() { view.written = true; return 42; } });",
        ),
        TestAction::assert("view.getUint8({ valueOf() { view.read = true; return 0; } }) === 42"),
        TestAction::assert("view.written && view.read"),
    ]);
}
