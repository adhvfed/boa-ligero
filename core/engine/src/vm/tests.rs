use crate::error::{EngineError, RuntimeLimitError};
use crate::vm::call_frame::CallFrameLocation;
use crate::vm::source_info::SourcePath;
use crate::vm::{CallFrame, Opcode};
use crate::{
    Context, JsNativeErrorKind, JsValue, NativeFunction, TestAction,
    builtins::function::OrdinaryFunction, js_string, property::Attribute, run_test_actions,
    run_test_actions_with,
};
use boa_ast::Position;
use boa_macros::js_str;
use boa_parser::Source;
use indoc::indoc;
use std::fmt::Write;

#[test]
fn every_opcode_byte_round_trips_including_reserved_handlers() {
    for byte in u8::MIN..=u8::MAX {
        assert_eq!(Opcode::decode(byte).encode(), byte);
    }
}

const EMOTION_HASH_SOURCE: &str = r#"function emotionHash(e){for(var t,r=0,n=0,i=e.length;i>=4;++n,i-=4)t=(65535&(t=255&e.charCodeAt(n)|(255&e.charCodeAt(++n))<<8|(255&e.charCodeAt(++n))<<16|(255&e.charCodeAt(++n))<<24))*1540483477+((t>>>16)*59797<<16),t^=t>>>24,r=(65535&t)*1540483477+((t>>>16)*59797<<16)^(65535&r)*1540483477+((r>>>16)*59797<<16);switch(i){case 3:r^=(255&e.charCodeAt(n+2))<<16;case 2:r^=(255&e.charCodeAt(n+1))<<8;case 1:r^=255&e.charCodeAt(n),r=(65535&r)*1540483477+((r>>>16)*59797<<16)}return r^=r>>>13,r=(65535&r)*1540483477+((r>>>16)*59797<<16),((r^r>>>15)>>>0).toString(36)}"#;

const EMOTION_HASH_PRODUCTION_SOURCE: &str = r#"function n(e){for(var t,r=0,n=0,i=e.length;i>=4;++n,i-=4)t=(65535&(t=255&e.charCodeAt(n)|(255&e.charCodeAt(++n))<<8|(255&e.charCodeAt(++n))<<16|(255&e.charCodeAt(++n))<<24))*0x5bd1e995+((t>>>16)*59797<<16),t^=t>>>24,r=(65535&t)*0x5bd1e995+((t>>>16)*59797<<16)^(65535&r)*0x5bd1e995+((r>>>16)*59797<<16);switch(i){case 3:r^=(255&e.charCodeAt(n+2))<<16;case 2:r^=(255&e.charCodeAt(n+1))<<8;case 1:r^=255&e.charCodeAt(n),r=(65535&r)*0x5bd1e995+((r>>>16)*59797<<16)}return r^=r>>>13,(((r=(65535&r)*0x5bd1e995+((r>>>16)*59797<<16))^r>>>15)>>>0).toString(36)};var emotionHash=n"#;

const EMOTION_HASH_BLOCK_SOURCE: &str = r#"function emotionHash(e) {
  for (var t, r = 0, n = 0, i = e.length; i >= 4; ++n, i -= 4) {
    t = (65535 & (t = 255 & e.charCodeAt(n) |
      (255 & e.charCodeAt(++n)) << 8 |
      (255 & e.charCodeAt(++n)) << 16 |
      (255 & e.charCodeAt(++n)) << 24)) * 0x5bd1e995 + ((t >>> 16) * 59797 << 16);
    t ^= t >>> 24;
    r = (65535 & t) * 0x5bd1e995 + ((t >>> 16) * 59797 << 16) ^
      (65535 & r) * 0x5bd1e995 + ((r >>> 16) * 59797 << 16);
  }
  switch (i) {
    case 3: r ^= (255 & e.charCodeAt(n + 2)) << 16;
    case 2: r ^= (255 & e.charCodeAt(n + 1)) << 8;
    case 1:
      r ^= 255 & e.charCodeAt(n);
      r = (65535 & r) * 0x5bd1e995 + ((r >>> 16) * 59797 << 16);
  }
  r ^= r >>> 13;
  r = (65535 & r) * 0x5bd1e995 + ((r >>> 16) * 59797 << 16);
  return ((r ^ r >>> 15) >>> 0).toString(36);
}"#;

#[test]
fn typeof_string() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            const a = "hello";
            typeof a;
        "#},
        js_str!("string"),
    )]);
}

#[test]
fn typeof_number() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let a = 1234;
            typeof a;
        "#},
        js_str!("number"),
    )]);
}

#[test]
fn basic_op() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            const a = 1;
            const b = 2;
            a + b
        "#},
        3,
    )]);
}

#[test]
fn binary_operands_preserve_values_across_right_hand_writes() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function arithmetic(a) {
                return [a + (a = 2), a * ++a, a << --a, a].join(",");
            }
            function destructuring(a) {
                return a + ({ value: a } = { value: 2 }, 0);
            }
            function closure(a) {
                const update = () => ++a;
                return a + update();
            }
            function evalWrite(a) {
                return a + eval("a = 2");
            }
            function mapped(a) {
                return a + (arguments[0] = 2);
            }
            function nestedWrite(a) {
                const identity = x => x;
                return a + identity(a = 2);
            }
            function computedClassKey(a) {
                return a + (class { [a = 2]() {} }, 0);
            }
            [
                arithmetic(1), destructuring(1), closure(1), evalWrite(1),
                mapped(1), nestedWrite(1), computedClassKey(1),
            ].join("|");
        "#},
        js_str!("3,6,12,2|1|3|3|3|3|1"),
    )]);
}

#[test]
fn comparisons_preserve_left_operand_across_right_hand_writes() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function branch(a) {
                if (a < (a = 2)) return a;
                return -1;
            }
            function relation(a) {
                return a !== ++a;
            }
            function membership(key, object) {
                return key in (key = "missing", object);
            }
            function beforeInitialization() {
                let count = 1;
                function iterate() {
                    while (++count < limit) {}
                }
                try {
                    iterate();
                } catch (error) {
                    if (!(error instanceof ReferenceError)) throw error;
                    return count;
                }
                const limit = 0;
            }
            let bodyCount = 0;
            function doWhileBeforeInitialization() {
                try {
                    do { ++bodyCount; } while (doWhileLimit < 0);
                } catch (error) {
                    if (!(error instanceof ReferenceError)) throw error;
                    return bodyCount;
                }
            }
            const evalLimit = 10;
            function evalChangesLoopBinding() {
                let index = 0;
                while (evalLimit > index) {
                    eval("var evalLimit = 2");
                    ++index;
                }
                return index;
            }
            const comparisons = [
                branch(1), relation(1), membership("present", { present: true }),
                beforeInitialization(), doWhileBeforeInitialization(), evalChangesLoopBinding(),
            ].join(",");
            const doWhileLimit = 0;
            comparisons;
        "#},
        js_str!("2,true,true,2,1,2"),
    )]);
}

#[test]
fn compound_assignments_capture_the_old_value_and_reference() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function local(a) {
                return [a += (a = 5), a, a *= (a = 2), a].join(",");
            }
            function property(object, replacement) {
                const original = object;
                const result = object.x += (object = replacement, 5);
                return [result, original.x, replacement.x].join(",");
            }
            [local(1), property({ x: 1 }, { x: 50 })].join("|");
        "#},
        js_str!("6,6,12,12|6,6,50"),
    )]);
}

#[test]
fn binary_initializers_leave_existing_locals_intact_on_error() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function results(start) {
                var value = start + 1;
                value = value + (value = 5);
                var value = value * 2;
                value = (value ^ 3);
                return value;
            }
            function failed() {
                var value = 7;
                let other = 5;
                try { value = Symbol() + 1; } catch {}
                try { var value = 1n + 2; } catch {}
                try { other = (other = 9) ^ Symbol(); } catch {}
                return [value, other].join(",");
            }
            function captured(start) {
                var value = start + 1;
                const read = () => value;
                return read();
            }
            [results(2), failed(), captured(2)].join("|");
        "#},
        js_str!("19|7,9|3"),
    )]);
}

#[test]
fn member_access_and_calls_capture_receivers_and_arguments_in_order() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function read(object, replacement) {
                return object[(object = replacement, "n")];
            }
            function method(object, replacement) {
                return object[(object = replacement, "m")](object.n, (object.n = 25));
            }
            function args(a) {
                const pack = (...values) => values.join(",");
                return [
                    pack(a, (a = 2), a),
                    pack(...[a], (a = 3), a),
                    pack?.(a, (a = 4), a),
                ].join("|");
            }
            const receiver = { n: 10, m(a, b) { return [this.n, a, b].join(","); } };
            [read({ n: 1 }, { n: 2 }), method(receiver, { n: 20 }), args(1)].join("|");
        "#},
        js_str!("1|10,20,25|1,2,2|2,3,3|3,4,4"),
    )]);
}

#[test]
fn prefix_loop_comparisons_preserve_update_order_and_fallbacks() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function descending(start) {
                var index = start;
                let sum = 0;
                while (--index >= 0) sum += index;
                return [sum, index].join(",");
            }
            function mirrored(start) {
                let index = start;
                let sum = 0;
                for (; 0 <= --index;) sum += index;
                return [sum, index].join(",");
            }
            function captured(start) {
                let index = start;
                const observe = () => index;
                while (--index >= 0) {}
                return observe();
            }
            function postfix(start) {
                let index = start;
                let count = 0;
                while (index-- > 0) ++count;
                return [count, index].join(",");
            }
            function failed() {
                var index = Symbol();
                try {
                    while (++index > 0) {}
                } catch (error) {
                    return error instanceof TypeError && typeof index === "symbol";
                }
            }
            function laterWrite(start) {
                var index = start;
                while (--index < (index = 8)) return index;
                return -1;
            }
            [
                descending(4), mirrored(4), captured(1), postfix(2),
                failed(), laterWrite(3),
            ].join("|");
        "#},
        js_str!("6,-1|6,-1|-1|2,-1|true|8"),
    )]);
}

#[test]
fn discarded_computed_assignments_capture_the_base_and_key() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function copy(base, value) {
                let key = 0;
                base[key++] = value;
                return [base[0], key].join(",");
            }
            function rebindBase(base, replacement) {
                const original = base;
                base[(base = replacement, 0)] = 5;
                return [original[0], base[0]].join(",");
            }
            function rebindKey(base) {
                let key = 0;
                base[key] = (key = 1, 6);
                return [base[0], base[1], key].join(",");
            }
            function rejected(base, key, value) {
                "use strict";
                try {
                    base[key] = value;
                } catch (error) {
                    return error instanceof TypeError;
                }
            }
            function observeStore(base, key, effects) {
                base[key] = (effects.push("rhs"), 7);
            }
            const effects = [];
            const proxy = new Proxy({}, {
                set(target, key, value) {
                    effects.push(key + "=" + value);
                    return Reflect.set(target, key, value);
                }
            });
            const key = {
                [Symbol.toPrimitive]() { effects.push("key"); return "slot"; },
            };
            observeStore(proxy, key, effects);
            [
                copy([0], 9), rebindBase([1], [2]), rebindKey([3, 4]),
                rejected(Object.freeze([0]), 0, 1), effects.join(","),
            ].join("|");
        "#},
        js_str!("9,1|5,2|6,4,1|true|rhs,key,slot=7"),
    )]);
}

#[test]
fn discarded_named_loads_into_locals_commit_only_on_success() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function advance(node) {
                node = (node.next);
                return node.value;
            }
            function fail(node) {
                try {
                    node = node.next;
                } catch (error) {
                    return node.value + error;
                }
            }
            function immutable() {
                let calls = 0;
                const node = { get next() { calls++; return 0; } };
                try {
                    node = node.next;
                } catch (error) {
                    return calls === 1 && error instanceof TypeError;
                }
            }
            function captured() {
                var node = { value: 4 };
                const replace = () => node = { value: 5 };
                const source = { get next() { replace(); return { value: 6 }; } };
                node = source.next;
                return node.value;
            }
            [
                advance({ next: { value: 2 } }),
                fail({ value: 3, get next() { throw 7; } }),
                immutable(), captured(),
            ].join(",");
        "#},
        js_str!("2,10,true,6"),
    )]);
}

#[test]
fn discarded_named_assignments_preserve_the_receiver_and_value() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function setCurrent(value) {
                this.current = value;
            }
            function rebind(owner, replacement) {
                const original = owner;
                owner.current = (owner = replacement, 5);
                return [original.current, owner.current].join(",");
            }
            function getter(owner, replacement) {
                const original = owner;
                const source = { get value() { owner = replacement; return 7; } };
                owner.current = source.value;
                return [original.current, owner.current].join(",");
            }
            function rejected(owner, value) {
                "use strict";
                try {
                    owner.current = value;
                } catch (error) {
                    return error instanceof TypeError;
                }
            }
            const receiver = {};
            const value = {};
            setCurrent.call(receiver, value);
            [
                receiver.current === value,
                rebind({ current: 1 }, { current: 2 }),
                getter({ current: 1 }, { current: 2 }),
                rejected(Object.freeze({ current: 0 }), value),
            ].join("|");
        "#},
        js_str!("true|5,2|7,2|true"),
    )]);
}

#[test]
fn interpreter_dispatch_preserves_completion_and_unwinds_errors() {
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();

    let error = context
        .eval(Source::from_bytes("function fail() { throw 17; } fail();"))
        .expect_err("the thrown value must reach the caller");
    assert_eq!(error.as_opaque(), Some(&JsValue::from(17)));

    let value = context
        .eval(Source::from_bytes(
            "function recover() { try { fail(); } catch (error) { return error + 1; } } recover();",
        ))
        .expect("evaluation after an uncaught throw must preserve the stack");
    assert_eq!(value, JsValue::from(18));
}

#[test]
fn updates_preserve_numeric_coercion_and_overflow() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function increment(x) { return ++x; }
            function decrement(x) { return --x; }
            let calls = 0;
            const coercible = { valueOf() { ++calls; return 2.5; } };
            [increment(2), decrement(2), increment(2147483647),
                decrement(-2147483648), increment(coercible), decrement("2.5"),
                increment(2n), decrement(2n), calls].join(",");
        "#},
        js_str!("3,1,2147483648,-2147483649,3.5,1.5,3,1,1"),
    )]);
}

#[test]
fn local_updates_preserve_the_numeric_result_and_abrupt_completion() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function postfix() {
                let value = "2";
                let big = { valueOf() { return 4n; } };
                return [value++ + (value = 5), value, typeof big--, big].join(",");
            }
            function failedPrefix() {
                let value = { valueOf() { throw 17; } };
                const original = value;
                try {
                    const next = ++value;
                } catch (error) {
                    return error === 17 && value === original;
                }
            }
            function failedDiscardedUpdate() {
                let value = Symbol();
                try {
                    value--;
                } catch (error) {
                    return error instanceof TypeError && typeof value === "symbol";
                }
            }
            [postfix(), failedPrefix(), failedDiscardedUpdate()].join("|");
        "#},
        js_str!("7,5,bigint,3|true|true"),
    )]);
}

#[test]
fn prefix_update_operands_survive_later_writes() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function calculate(start) {
                var index = start;
                const values = [10, 20, 30, 40];
                return [
                    values[++index],
                    values[--index],
                    ++index + (index = 4),
                    index,
                    --index < (index = 9),
                    index,
                ].join(",");
            }
            function captured(start) {
                var index = start;
                const observe = () => index;
                const value = [10, 20, 30][++index];
                return [value, observe()].join(",");
            }
            function updatesBase() {
                var value = { 1: "original", valueOf() { return 0; } };
                return [value[++value], value].join(",");
            }
            function laterWrite(start) {
                var value = start;
                if (++value < (value = 9)) return value;
                return -1;
            }
            function immutable() {
                const value = 2;
                try {
                    return [0][++value];
                } catch (error) {
                    return error instanceof TypeError;
                }
            }
            function failedIndex() {
                var value = Symbol();
                try {
                    return [0][++value];
                } catch (error) {
                    return error instanceof TypeError && typeof value === "symbol";
                }
            }
            [
                calculate(1), captured(1), updatesBase(), laterWrite(1),
                immutable(), failedIndex(),
            ].join("|");
        "#},
        js_str!("30,20,6,4,true,9|30,2|original,1|9|true|true"),
    )]);
}

#[test]
fn indexed_reads_capture_the_base_before_evaluating_the_key() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function read(base, replacement, key) {
                const first = base[key];
                const second = base[(base = replacement, key)];
                return [first, second, base[0]].join(",");
            }
            read([1], [2], 0);
        "#},
        js_str!("1,1,2"),
    )]);
}

#[test]
fn lazy_this_binding_preserves_normalized_and_coerced_receivers() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function twice() { return [this, this]; }
            const object = { twice };
            const [direct, same] = object.twice();
            const [boxed, stillBoxed] = twice.call(42);
            function strictReceiver() { "use strict"; return this; }
            function capturedReceiver() { return (() => this)(); }
            [
                direct === object && same === object,
                boxed === stillBoxed && boxed.valueOf() === 42,
                Object.is(strictReceiver.call(-0), -0),
                twice()[0] === globalThis,
                capturedReceiver.call(object) === object
            ].join(",");
        "#},
        js_str!("true,true,true,true,true"),
    )]);
}

#[test]
fn indexed_access_preserves_key_coercion() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function write(array, key, value) { array[key] = value; }
            function read(array, key) { return array[key]; }
            const array = [1, 2];
            write(array, 0, 3);
            const first = read(array, 0);
            const last = { toString() { return "1"; } };
            write(array, last, 4);
            write(array, -1, 5);
            [first, read(array, last), read(array, "-1"), array.length].join(",");
        "#},
        js_str!("3,4,5,2"),
    )]);
}

#[test]
fn dense_writes_respect_the_receiver_and_indexed_descriptors() {
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    run_test_actions_with(
        [TestAction::assert_eq(
            indoc! {r#"
            function write(array, index, value) {
                "use strict";
                array[index] = value;
            }
            const array = Object.preventExtensions([1]);
            write(array, 0, 2);

            let rejected = false;
            try { write(Object.freeze([3]), 0, 4); }
            catch (error) { rejected = error instanceof TypeError; }

            const base = [5];
            const receiver = { write(index, value) { super[index] = value; } };
            Object.setPrototypeOf(receiver, base);
            receiver.write(0, 6);

            const accessor = [7];
            write(accessor, 0, 8);
            let received;
            Object.defineProperty(accessor, 0, { set(value) { received = value; } });
            write(accessor, 0, 9);

            const marker = {};
            const numbers = [1, 2, 3];
            write(numbers, 0, Number.parseFloat("2"));
            const exact = numbers[0] === 2;
            write(numbers, 1, -0);
            write(numbers, 2, NaN);
            write(numbers, 0, marker);
            const integers = [4, 5];
            write(integers, 0, marker);
            [array[0], rejected, base[0], receiver[0], received, exact,
             numbers[0] === marker, Object.is(numbers[1], -0), Number.isNaN(numbers[2]),
             integers[0] === marker, integers[1]].join(",");
        "#},
            js_str!("2,true,5,6,9,true,true,true,true,true,5"),
        )],
        &mut context,
    );
}

#[test]
fn dense_reads_without_feedback_respect_holes_and_accessors() {
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    run_test_actions_with(
        [TestAction::assert_eq(
            indoc! {r#"
                function read(array, index) { return array[index]; }
                const array = [-0];
                const prototype = Object.create(Array.prototype);
                Object.defineProperty(prototype, 0, { get() { return this.label; } });
                array.label = "inherited";
                Object.setPrototypeOf(array, prototype);

                const direct = Object.is(read(array, 0), -0);
                delete array[0];
                const inherited = read(array, 0);
                Object.defineProperty(array, 0, { get() { return "own"; } });
                [direct, inherited, read(array, 0)].join(",");
            "#},
            js_str!("true,inherited,own"),
        )],
        &mut context,
    );
}

#[test]
fn primitive_char_code_at_and_imul_calls_use_guarded_native_fast_paths() {
    let mut context = Context::default();
    let result = context
        .eval(Source::from_bytes(
            r#"JSON.stringify(["AZ".charCodeAt(1), Math.imul(-7, 6)])"#,
        ))
        .expect("canonical primitive built-ins must evaluate");
    assert_eq!(result, js_string!("[90,-42]").into());
    assert_eq!(context.vm.native_builtin_fast_calls, 2);

    let patched = context
        .eval(Source::from_bytes(
            r#"
                String.prototype.charCodeAt = function () { return 77; };
                Math.imul = function () { return 81; };
                JSON.stringify(["AZ".charCodeAt(1), Math.imul(-7, 6)]);
            "#,
        ))
        .expect("monkey-patched built-ins must evaluate normally");
    assert_eq!(patched, js_string!("[77,81]").into());
    assert_eq!(
        context.vm.native_builtin_fast_calls, 2,
        "resolved replacements must bypass the pointer-identity fast paths"
    );
}

#[test]
fn native_builtin_fast_paths_fall_back_for_javascript_coercions() {
    let mut context = Context::default();
    let result = context
        .eval(Source::from_bytes(
            r#"JSON.stringify(["AZ".charCodeAt("1"), "AZ".charCodeAt(9), Math.imul("-7", 6)])"#,
        ))
        .expect("coercing built-in calls must evaluate through the generic path");
    assert_eq!(result, js_string!("[90,null,-42]").into());
    assert_eq!(context.vm.native_builtin_fast_calls, 0);
}

/// The summary knows the function by its bytecode, so a change in the bytecode
/// compiler makes the stored bytes stale. The failure shows the new ones for
/// `pure_reader.rs`. Check the charges in `try_emotion_hash` as well.
#[test]
fn emotion_hash_fingerprints_match_the_bytecode_compiler() {
    let strict_production = format!("\"use strict\";{EMOTION_HASH_PRODUCTION_SOURCE}");
    for (name, source) in [
        ("COMPACT", EMOTION_HASH_SOURCE),
        ("BLOCK", EMOTION_HASH_BLOCK_SOURCE),
        ("PRODUCTION", EMOTION_HASH_PRODUCTION_SOURCE),
        ("STRICT_PRODUCTION", strict_production.as_str()),
    ] {
        let mut context = Context::default();
        context
            .eval(Source::from_bytes(source))
            .expect("define hash");
        let function = context
            .global_object()
            .get(js_string!("emotionHash"), &mut context)
            .expect("read hash");
        let object = function.as_object().expect("hash must be a function");
        let code = OrdinaryFunction::compile(&object, &mut context);
        let mut hex = String::new();
        for byte in code.bytecode.canonical_bytes() {
            write!(hex, "{byte:02x}").expect("a String takes every write");
        }
        assert!(
            code.emotion_hash_instruction_base().is_some(),
            "EMOTION_HASH_BYTECODE_{name}_HEX should be {hex}"
        );
    }
}

#[test]
fn canonical_emotion_hash_uses_exact_guarded_call_summary() {
    let call = r#"JSON.stringify([emotionHash(""),emotionHash("a"),emotionHash("abcd"),emotionHash("abcdefg"),emotionHash("😀 style")])"#;

    let mut summarized = Context::default();
    summarized
        .eval(Source::from_bytes(EMOTION_HASH_SOURCE))
        .expect("define canonical hash");
    let summarized_result = summarized
        .eval(Source::from_bytes(call))
        .expect("summarize canonical hashes");
    assert_eq!(summarized.vm.emotion_hash_fast_calls, 5);

    let mut interpreted = Context::default();
    interpreted
        .eval(Source::from_bytes(EMOTION_HASH_SOURCE))
        .expect("define interpreted hash");
    interpreted
        .eval(Source::from_bytes(
            "const originalCharCodeAt = String.prototype.charCodeAt; \
             String.prototype.charCodeAt = function (index) { \
                 return originalCharCodeAt.call(this, index); \
             };",
        ))
        .expect("install equivalent wrapper");
    let interpreted_result = interpreted
        .eval(Source::from_bytes(call))
        .expect("interpret wrapped hashes");
    assert_eq!(interpreted.vm.emotion_hash_fast_calls, 0);
    assert_eq!(summarized_result, interpreted_result);
}

#[test]
fn emotion_hash_summary_honors_builtin_replacements_and_runtime_limits() {
    let mut patched = Context::default();
    patched
        .eval(Source::from_bytes(EMOTION_HASH_SOURCE))
        .expect("define canonical hash");
    let result = patched
        .eval(Source::from_bytes(
            "Number.prototype.toString = function () { return 'patched'; }; \
             emotionHash('abcd')",
        ))
        .expect("patched toString must execute");
    assert_eq!(result, js_string!("patched").into());
    assert_eq!(patched.vm.emotion_hash_fast_calls, 0);

    let mut limited = Context::default();
    limited
        .eval(Source::from_bytes(EMOTION_HASH_SOURCE))
        .expect("define canonical hash");
    limited.runtime_limits_mut().set_loop_iteration_limit(1);
    let error = limited
        .eval(Source::from_bytes("emotionHash('abcdefgh')"))
        .expect_err("the ordinary loop path must enforce its per-frame limit");
    assert_eq!(
        error.as_engine(),
        Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
    );
    assert_eq!(limited.vm.emotion_hash_fast_calls, 0);
}

#[test]
fn emotion_hash_summary_preserves_exact_instruction_accounting() {
    let strict_production = format!("\"use strict\";{EMOTION_HASH_PRODUCTION_SOURCE}");
    for source in [
        EMOTION_HASH_SOURCE,
        EMOTION_HASH_BLOCK_SOURCE,
        EMOTION_HASH_PRODUCTION_SOURCE,
        strict_production.as_str(),
    ] {
        let mut summarized = Context::default();
        summarized
            .eval(Source::from_bytes(source))
            .expect("define summarized hash");
        summarized.set_instruction_budget(100_000);
        let summarized_result = summarized
            .eval(Source::from_bytes("emotionHash('abcdefghijk')"))
            .expect("summarized hash must fit");
        let summarized_remaining = summarized.instruction_budget_remaining();
        assert_eq!(summarized.vm.emotion_hash_fast_calls, 1);

        let mut interpreted = Context::default();
        interpreted
            .eval(Source::from_bytes(source))
            .expect("define interpreted hash");
        let global = interpreted.global_object();
        let function = global
            .get(js_string!("emotionHash"), &mut interpreted)
            .expect("read interpreted hash");
        let object = function
            .as_object()
            .expect("hash must be a function object");
        assert!(object.is::<OrdinaryFunction>(), "hash must be ordinary");
        OrdinaryFunction::compile(&object, &mut interpreted)
            .pure_function_plan
            .set(None)
            .expect("proof cache must be cold before the first call");
        interpreted.set_instruction_budget(100_000);
        let interpreted_result = interpreted
            .eval(Source::from_bytes("emotionHash('abcdefghijk')"))
            .expect("interpreted hash must fit");

        assert_eq!(summarized_result, interpreted_result);
        assert_eq!(
            summarized_remaining,
            interpreted.instruction_budget_remaining()
        );
    }
}

#[test]
fn position() {
    let context = &mut Context::default();
    context
        .register_global_callable(
            js_string!("check_stack"),
            2,
            NativeFunction::from_copy_closure(|_, _, context| {
                let frame = context.stack_trace().collect::<Vec<&CallFrame>>();

                assert_eq!(frame.len(), 4);
                assert_eq!(
                    frame[0].position(),
                    CallFrameLocation {
                        function_name: js_string!("myOtherFunction"),
                        path: SourcePath::None,
                        position: Some(Position::new(2, 16))
                    }
                );
                assert_eq!(
                    frame[1].position(),
                    CallFrameLocation {
                        function_name: js_string!("<eval>"),
                        path: SourcePath::Eval,
                        position: Some(Position::new(1, 16))
                    }
                );
                assert_eq!(
                    frame[2].position(),
                    CallFrameLocation {
                        function_name: js_string!("myFunction"),
                        path: SourcePath::None,
                        position: Some(Position::new(5, 9))
                    }
                );
                assert_eq!(
                    frame[3].position(),
                    CallFrameLocation {
                        function_name: js_string!("<main>"),
                        path: SourcePath::None,
                        position: Some(Position::new(8, 11))
                    }
                );
                Ok(JsValue::undefined())
            }),
        )
        .expect("Could not register function");
    run_test_actions_with(
        [TestAction::run(indoc! {r#"
            const myOtherFunction = () => {
                check_stack();
            };
            function myFunction() {
                eval("myOtherFunction()");
            }

            myFunction();
        "#})],
        context,
    );
}

#[test]
fn try_catch_finally_from_init() {
    // the initialisation of the array here emits a PopOnReturnAdd op
    //
    // here we test that the stack is not popped more than intended due to multiple catches in the
    // same function, which could lead to VM stack corruption
    run_test_actions([TestAction::assert_opaque_error(
        indoc! {r#"
            try {
                [(() => {throw "h";})()];
            } catch (x) {
                throw "h";
            } finally {
            }
        "#},
        js_str!("h"),
    )]);
}

#[test]
fn multiple_catches() {
    // see explanation on `try_catch_finally_from_init`
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            try {
                try {
                    [(() => {throw "h";})()];
                } catch (x) {
                    throw "h";
                }
            } catch (y) {
            }
        "#},
        JsValue::undefined(),
    )]);
}

#[test]
fn use_last_expr_try_block() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            try {
                19;
                7.5;
                "Hello!";
            } catch (y) {
                14;
                "Bye!"
            }
        "#},
        js_str!("Hello!"),
    )]);
}

#[test]
fn use_last_expr_catch_block() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            try {
                throw Error("generic error");
                19;
                7.5;
            } catch (y) {
                14;
                "Hello!";
            }
        "#},
        js_str!("Hello!"),
    )]);
}

#[test]
fn no_use_last_expr_finally_block() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            try {
            } catch (y) {
            } finally {
                "Unused";
            }
        "#},
        JsValue::undefined(),
    )]);
}

#[test]
fn finally_block_binding_env() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let buf = "Hey hey";
            try {
            } catch (y) {
            } finally {
                let x = " people";
                buf += x;
            }
            buf
        "#},
        js_str!("Hey hey people"),
    )]);
}

#[test]
fn run_super_method_in_object() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let proto = {
                m() { return "super"; }
            };
            let obj = {
                v() { return super.m(); }
            };
            Object.setPrototypeOf(obj, proto);
            obj.v();
        "#},
        js_str!("super"),
    )]);
}

#[test]
fn get_reference_by_super() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            var fromA, fromB;
            var A = { fromA: 'a', fromB: 'a' };
            var B = { fromB: 'b' };
            Object.setPrototypeOf(B, A);
            var obj = {
                fromA: 'c',
                fromB: 'c',
                method() {
                    fromA = (() => { return super.fromA; })();
                    fromB = (() => { return super.fromB; })();
                }
            };
            Object.setPrototypeOf(obj, B);
            obj.method();
            fromA + fromB
        "#},
        js_str!("ab"),
    )]);
}

#[test]
fn super_call_constructor_null() {
    run_test_actions([TestAction::assert_native_error(
        indoc! {r#"
            class A extends Object {
                constructor() {
                    Object.setPrototypeOf(A, null);
                    super(A);
                }
            }
            new A();
        "#},
        JsNativeErrorKind::Type,
        "super constructor object must be constructor",
    )]);
}

#[test]
fn super_call_get_constructor_before_arguments_execution() {
    run_test_actions([TestAction::assert(indoc! {r#"
        class A extends Object {
            constructor() {
                super(Object.setPrototypeOf(A, null));
            }
        }
        new A() instanceof A;
    "#})]);
}

#[test]
fn order_of_execution_in_assignment() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let i = 0;
                let array = [[]];

                array[i++][i++] = i++;
            "#}),
        TestAction::assert_eq("i", 3),
        TestAction::assert_eq("array.length", 1),
        TestAction::assert_eq("array[0].length", 2),
    ]);
}

#[test]
fn order_of_execution_in_assignment_with_comma_expressions() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let result = "";
            function f(i) {
                result += i;
            }
            let a = [[]];
            (f(1), a)[(f(2), 0)][(f(3), 0)] = (f(4), 123);
            result
        "#},
        js_str!("1234"),
    )]);
}

#[test]
fn loop_runtime_limit() {
    run_test_actions([
        TestAction::assert_eq(
            indoc! {r#"
                for (let i = 0; i < 20; ++i) { }
            "#},
            JsValue::undefined(),
        ),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(10);
        }),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                for (let i = 0; i < 20; ++i) { }
            "#},
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq(
            indoc! {r#"
                for (let i = 0; i < 10; ++i) { }
            "#},
            JsValue::undefined(),
        ),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                for (let i = 0; i < 11; ++i) { }
            "#},
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(0);
        }),
        TestAction::assert_eq(
            indoc! {r#"
                for (let i = 0; i < 0; ++i) { }
            "#},
            JsValue::undefined(),
        ),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                for (let i = 0; i < 1; ++i) { }
            "#},
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(10);
        }),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                while (1) { }
            "#},
            RuntimeLimitError::LoopIteration,
        ),
    ]);
}

/// Test that the loop iteration limit allows exactly `limit` body executions
/// and that all loop kinds agree on the count.
///
/// See: <https://github.com/boa-dev/boa/issues/5461>
#[test]
fn loop_iteration_limit_counts_body_executions() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(10);
        }),
        // Loops that run exactly `limit` iterations must complete without error.
        TestAction::assert_eq("var a = 0; for (let i = 0; i < 10; ++i) { a++; } a", 10),
        TestAction::assert_eq("var b = 0; while (b < 10) { b++; } b", 10),
        TestAction::assert_eq("var c = 0; do { c++; } while (c < 10); c", 10),
        TestAction::assert_eq(
            "var d = 0; for (const x of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) { d++; } d",
            10,
        ),
        TestAction::assert_eq(
            indoc! {r#"
                var e = 0;
                var o = { k0: 0, k1: 0, k2: 0, k3: 0, k4: 0, k5: 0, k6: 0, k7: 0, k8: 0, k9: 0 };
                for (const k in o) { e++; }
                e
            "#},
            10,
        ),
        // Loops that would exceed the limit must error after exactly `limit`
        // body executions, and `for` and `while` loops must agree.
        TestAction::assert_runtime_limit_error(
            "var forCount = 0; for (let i = 0; i < 1000; ++i) { forCount++; }",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq("forCount", 10),
        TestAction::assert_runtime_limit_error(
            "var whileCount = 0; while (true) { whileCount++; }",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq("whileCount", 10),
        TestAction::assert_runtime_limit_error(
            "var doWhileCount = 0; do { doWhileCount++; } while (true);",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq("doWhileCount", 10),
        TestAction::assert_runtime_limit_error(
            indoc! {r#"
                var forOfCount = 0;
                var infinite = {
                    [Symbol.iterator]() {
                        return { next() { return { done: false, value: 1 }; } };
                    }
                };
                for (const x of infinite) { forOfCount++; }
            "#},
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_eq("forOfCount", 10),
    ]);
}

#[test]
fn native_loop_iteration_batches_enforce_the_exact_remaining_limit() {
    let mut context = Context::default();
    context.runtime_limits_mut().set_loop_iteration_limit(3);

    context
        .check_loop_iterations(3)
        .expect("checking an exact batch must not consume it");
    context
        .consume_loop_iterations(2)
        .expect("a batch within the remaining limit must succeed");
    context
        .consume_loop_iterations(1)
        .expect("a batch ending exactly at the limit must succeed");

    let error = context
        .consume_loop_iterations(1)
        .expect_err("the first iteration beyond the limit must fail");
    assert_eq!(
        error.as_engine(),
        Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
    );
}

#[test]
fn instruction_budget_stops_straight_line_execution() {
    let mut context = Context::builder()
        .instruction_budget(8)
        .build()
        .expect("context creation must succeed");

    let source = Source::from_bytes(indoc! {r#"
        let total = 0;
        total += 1;
        total += 2;
        total += 3;
        total += 4;
        total += 5;
        total += 6;
        total += 7;
        total += 8;
        total;
    "#})
    .with_path(std::path::Path::new("instruction-budget.js"));
    let error = context
        .eval(source)
        .expect_err("straight-line bytecode must consume the finite budget");

    assert_eq!(error.as_engine(), Some(&EngineError::NoInstructionsRemain));
    assert!(
        error
            .to_string()
            .contains("at <main> (instruction-budget.js:"),
        "instruction termination must retain its source frame: {error}"
    );
    assert_eq!(context.instruction_budget_remaining(), Some(0));
}

#[test]
fn instruction_budget_exhaustion_is_uncatchable() {
    let mut context = Context::builder()
        .instruction_budget(0)
        .build()
        .expect("context creation must succeed");

    let error = context
        .eval(Source::from_bytes(
            "try { globalThis.caught = false; } catch { globalThis.caught = true; }",
        ))
        .expect_err("engine errors must escape ECMAScript exception handlers");

    assert_eq!(error.as_engine(), Some(&EngineError::NoInstructionsRemain));
}

#[test]
fn instruction_budget_is_persistent_resettable_and_optional() {
    let mut context = Context::default();
    assert_eq!(context.instruction_budget_remaining(), None);

    context.set_instruction_budget(1_000);
    context
        .eval(Source::from_bytes("function nested() { return 40 + 2; }"))
        .expect("the definition must fit in the budget");
    let after_definition = context
        .instruction_budget_remaining()
        .expect("the budget must remain enabled");

    assert_eq!(
        context
            .eval(Source::from_bytes("nested()"))
            .expect("the nested call must fit in the shared budget"),
        JsValue::new(42)
    );
    assert!(
        context.instruction_budget_remaining().unwrap() < after_definition,
        "nested execution must consume the existing context-wide budget"
    );

    context.set_instruction_budget(0);
    let error = context
        .eval(Source::from_bytes("nested()"))
        .expect_err("resetting to zero must stop the next task");
    assert_eq!(error.as_engine(), Some(&EngineError::NoInstructionsRemain));

    context.clear_instruction_budget();
    assert_eq!(context.instruction_budget_remaining(), None);
    assert_eq!(
        context
            .eval(Source::from_bytes("nested()"))
            .expect("clearing the budget must restore unlimited execution"),
        JsValue::new(42)
    );
}

#[test]
fn clearing_an_instruction_budget_keeps_the_execution_deadline() {
    let mut context = Context::default();
    context.set_instruction_budget(100);
    context.replace_execution_deadline(Some(std::time::Instant::now()));
    context.clear_instruction_budget();

    let error = context
        .eval(Source::from_bytes("40 + 2"))
        .expect_err("the expired deadline must still stop execution");
    assert_eq!(
        error.as_engine(),
        Some(&EngineError::ExecutionDeadlineExceeded)
    );

    context.replace_execution_deadline(None);
    assert_eq!(
        context.eval(Source::from_bytes("40 + 2")).unwrap(),
        JsValue::new(42)
    );
}

#[test]
fn instruction_budget_exhaustion_unwinds_nested_frames() {
    let mut context = Context::default();
    context
        .eval(Source::from_bytes(
            "function burn() { let total = 0; total += 1; total += 2; total += 3; \
             total += 4; total += 5; total += 6; total += 7; total += 8; } \
             function outer() { return burn(); }",
        ))
        .expect("function definitions must succeed without a budget");
    let baseline_frame_depth = context.vm.frames.len();

    context.set_instruction_budget(12);
    let error = context
        .eval(Source::from_bytes("outer()"))
        .expect_err("the nested call must exhaust its budget");
    assert_eq!(error.as_engine(), Some(&EngineError::NoInstructionsRemain));
    assert_eq!(
        context.vm.frames.len(),
        baseline_frame_depth,
        "an uncatchable budget termination must unwind every nested frame"
    );

    context.set_instruction_budget(1_000);
    assert_eq!(
        context
            .eval(Source::from_bytes("40 + 2"))
            .expect("the context must remain usable after budget termination"),
        JsValue::new(42)
    );
}

#[test]
fn recursion_runtime_limit() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function factorial(n) {
                if (n == 0) {
                    return 1;
                }

                return n * factorial(n - 1);
            }
        "#}),
        TestAction::assert_eq("factorial(8)", JsValue::new(40_320)),
        TestAction::assert_eq("factorial(11)", JsValue::new(39_916_800)),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_recursion_limit(10);
        }),
        TestAction::assert_native_error(
            "factorial(11)",
            JsNativeErrorKind::Range,
            "Maximum call stack size exceeded",
        ),
        TestAction::assert_eq("factorial(8)", JsValue::new(40_320)),
        TestAction::assert_native_error(
            indoc! {r#"
                function x() {
                    x()
                }

                x()
            "#},
            JsNativeErrorKind::Range,
            "Maximum call stack size exceeded",
        ),
    ]);
}

#[test]
fn arguments_object_constructor_valid_index() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            let args;
            function F(a = 1) {
                args = arguments;
            }
            new F();
            typeof args
        "#},
        js_str!("object"),
    )]);
}

#[test]
fn empty_return_values() {
    run_test_actions([
        TestAction::run(indoc! {r#"do {{}} while (false);"#}),
        TestAction::run(indoc! {r#"do try {{}} catch {} while (false);"#}),
        TestAction::run(indoc! {r#"do {} while (false);"#}),
        TestAction::run(indoc! {r#"do try {{}{}} catch {} while (false);"#}),
        TestAction::run(indoc! {r#"do {{}{}} while (false);"#}),
        TestAction::run(indoc! {r#"do {;{}} while (false);"#}),
        TestAction::run(indoc! {r#"do {e: {}} while (false);"#}),
        TestAction::run(indoc! {r#"do {e: ;} while (false);"#}),
        TestAction::run(indoc! {r#"do { break } while (false);"#}),
        TestAction::run(indoc! {r#"while (true) a: break"#}),
        TestAction::run(indoc! {r#"while (true) a: {"a"; break};"#}),
        TestAction::run(indoc! {r#"do {"a";{}} while (false);"#}),
        TestAction::run(indoc! {r#"
            switch (false) {
                default: {}
            }
        "#}),
        TestAction::run(indoc! {r#"
            switch (false) {
                default: {}{}
            }
        "#}),
        TestAction::run(indoc! {r#"
            switch (false) {
                default: ;{}{}
            }
        "#}),
    ]);
}

#[test]
fn apply_copies_dense_arguments_and_preserves_observable_reads() {
    run_test_actions([TestAction::assert(indoc! {r#"
        function collect(...values) {
            return values.join(",");
        }
        function forward() {
            return collect.apply(null, arguments);
        }
        function forwardMapped(first) {
            Object.defineProperty(arguments, "length", {
                get() {
                    first = 7;
                    return 2;
                }
            });
            return Reflect.apply(collect, null, arguments);
        }
        function forwardAccessor() {
            const args = arguments;
            Object.setPrototypeOf(args, { 1: "inherited" });
            Object.defineProperty(args, "0", {
                get() {
                    delete args[1];
                    return "getter";
                }
            });
            return collect.apply(null, args);
        }
        const reads = [];
        const proxy = new Proxy(["first", "second"], {
            get(target, name) {
                reads.push(name);
                return Reflect.get(target, name);
            }
        });
        forward("left", "right") === "left,right"
            && forwardMapped(1, 2, 3) === "7,2"
            && forwardAccessor(1, 2) === "getter,inherited"
            && collect.apply(null, proxy) === "first,second"
            && reads.join(",") === "length,0,1";
    "#})]);
}

#[test]
fn returns_preserve_values_across_cleanup() {
    run_test_actions([TestAction::assert(indoc! {r#"
        const marker = {};
        let cleanups = 0;
        const iterable = {
            [Symbol.iterator]() {
                return {
                    next() { return { value: marker, done: false }; },
                    return() { cleanups++; return {}; }
                };
            }
        };
        function direct(value) {
            return value;
        }
        function throughIterator() {
            for (const value of iterable) {
                return value;
            }
        }
        function throughFinally() {
            try {
                return marker;
            } finally {
                cleanups++;
                direct({});
            }
        }
        function empty() {
            direct(marker);
            return;
        }
        direct(marker) === marker
            && throughIterator() === marker
            && throughFinally() === marker
            && empty() === undefined
            && cleanups === 2;
    "#})]);
}

#[test]
fn truncate_environments_on_non_caught_native_error() {
    let source = "with (new Proxy({}, {has: p => false})) {a}";
    run_test_actions([
        TestAction::assert_native_error(source, JsNativeErrorKind::Reference, "a is not defined"),
        TestAction::assert_native_error(source, JsNativeErrorKind::Reference, "a is not defined"),
    ]);
}

#[test]
fn super_construction_with_parameter_expression() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class Person {
                constructor(name) {
                    this.name = name;
                }
            }

            class Student extends Person {
                constructor(name = 'unknown') {
                    super(name);
                }
            }
        "#}),
        TestAction::assert_eq("new Student().name", js_str!("unknown")),
        TestAction::assert_eq("new Student('Jack').name", js_str!("Jack")),
    ]);
}

#[test]
fn native_call_arguments_survive_collection_and_reentry() {
    let mut context = Context::default();
    context
        .register_global_callable(
            js_string!("nativeArguments"),
            0,
            NativeFunction::from_copy_closure(|_, args, context| {
                boa_gc::force_collect();
                let mut result = args.len() as i32;
                for arg in args {
                    let object = arg.as_object().expect("object argument");
                    let value = object.get(js_string!("number"), context)?;
                    result = result * 10 + value.as_i32().expect("integer property");
                }
                Ok(result.into())
            }),
        )
        .expect("register native callable");

    let result = context
        .eval(Source::from_bytes(indoc! {r#"
            const make = digit => ({ get number() { return digit; } });
            [
                nativeArguments(),
                nativeArguments(make(1), make(2), make(3), make(4)),
                nativeArguments(make(1), make(2), make(3), make(4), make(5)),
            ].join(",")
        "#}))
        .expect("native calls return");
    assert_eq!(result, js_string!("0,41234,512345").into());
}

#[test]
fn ordinary_call_frames_preserve_this_and_return_to_the_caller() {
    run_test_actions([TestAction::assert_eq(
        indoc! {r#"
            function strictThis() { "use strict"; return this; }
            function sloppyThis() { return this; }
            function named(arg) {
                const outer = () => this.number;
                return (function recur(n) {
                    return n ? recur(n - 1) + 1 : outer();
                })(arg);
            }
            const object = { number: 5, named, strictThis };
            const proxy = new Proxy(named, {
                apply(target, receiver, values) {
                    return Reflect.apply(target, receiver, values) * 2;
                },
            });
            function callSpread(fn, argumentsList) { return fn(...argumentsList); }
            class Constructor {}
            let needsNew = false;
            try { Constructor(); } catch (error) { needsNew = error instanceof TypeError; }
            [
                strictThis() === undefined,
                object.strictThis() === object,
                strictThis.call(1) === 1,
                sloppyThis() === globalThis,
                sloppyThis.call(1) instanceof Number,
                object.named(3),
                proxy.call(object, 2),
                callSpread(named.bind(object), [4]),
                needsNew,
            ].join(",");
        "#},
        js_str!("true,true,true,true,true,8,14,9,true"),
    )]);
}

#[test]
#[cfg(not(feature = "trace"))]
fn interpreter_reuses_slots_for_unobservable_simple_arguments() {
    let context = &mut Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    context
        .register_global_callable(
            js_string!("usingArgumentSlots"),
            0,
            NativeFunction::from_copy_closure(|_, _, context| {
                Ok((context.vm.frame().this_offset != 0).into())
            }),
        )
        .expect("register frame probe");

    let result = context
        .eval(Source::from_bytes(indoc! {r#"
            const receiver = {
                marker: "receiver",
                inspect(first, second) {
                    return [usingArgumentSlots(), this.marker, first, second ?? "missing"].join(",");
                },
            };
            function mapped(first) {
                first = "changed";
                return [usingArgumentSlots(), arguments[0], arguments.length].join(",");
            }
            function defaults(first = "default") {
                return [usingArgumentSlots(), first].join(",");
            }
            function spread({ first }, ...rest) {
                return [usingArgumentSlots(), first, ...rest].join(",");
            }
            function captured(first) {
                const read = () => first;
                return [usingArgumentSlots(), read()].join(",");
            }
            function dynamic(first) {
                return [usingArgumentSlots(), eval("first")].join(",");
            }
            function duplicate(first, first) {
                return [usingArgumentSlots(), first].join(",");
            }
            function Construct(first) {
                this.result = [usingArgumentSlots(), first].join(",");
            }
            function raises(first) { throw first; }
            let caught;
            try { raises("throw"); } catch (error) { caught = error; }
            [
                receiver.inspect("left"),
                receiver.inspect(...["left", "right", "extra"]),
                mapped("initial", "extra"),
                defaults(),
                spread({ first: "object" }, "rest"),
                captured("capture"),
                dynamic("eval"),
                duplicate("old", "duplicate"),
                new Construct("construct").result,
                caught,
            ].join("|");
        "#}))
        .expect("evaluate simple and observable parameters");
    assert_eq!(
        result,
        JsValue::from(js_str!(
            "true,receiver,left,missing|true,receiver,left,right|false,changed,2|false,default|false,object,rest|false,capture|false,eval|false,duplicate|true,construct|throw"
        ))
    );

    context.set_instruction_budget(10_000);
    let metered = context
        .eval(Source::from_bytes(r#"receiver.inspect("metered")"#))
        .expect("evaluate with instruction accounting");
    assert_eq!(
        metered,
        JsValue::from(js_str!("false,receiver,metered,missing"))
    );
}

#[test]
fn cross_context_function_call() {
    let context1 = &mut Context::default();
    let result = context1.eval(Source::from_bytes(indoc! {r"
        var global = 100;

        (function x() {
            return global;
        })
    "}));

    assert!(result.is_ok());
    let result = result.unwrap();
    assert!(result.is_callable());

    let context2 = &mut Context::default();

    context2
        .register_global_property(js_string!("func"), result, Attribute::all())
        .unwrap();

    let result = context2.eval(Source::from_bytes("func()"));

    assert_eq!(result, Ok(JsValue::new(100)));
}

// See: https://github.com/boa-dev/boa/issues/1848
#[test]
fn long_object_chain_gc_trace_stack_overflow() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            let old = {};
            for (let i = 0; i < 100000; i++) {
                old = { old };
            }
        "#}),
        TestAction::inspect_context(|_| boa_gc::force_collect()),
    ]);
}

// See: https://github.com/boa-dev/boa/issues/4515
//
// The recursion limit must terminate the thenable `then`-getter recursion.
// Since call-depth overflow is a catchable `RangeError`, the async-generator
// machinery converts it into a promise rejection (matching real engines)
// instead of bubbling an engine error out of `evaluate`, so the assertion is
// that evaluation completes with a promise value rather than hanging or
// overflowing the native stack.
#[test]
fn recursion_in_async_gen_terminates_into_promise_rejection() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_recursion_limit(128);
        }),
        TestAction::assert_with_op(
            indoc! {r#"
                async function* f() {}
                f().return({
                  get then() {
                    this.then;
                  },
                });
            "#},
            |value, _context| value.is_object(),
        ),
    ]);
}

#[test]
fn recursion_in_setter_throws_catchable_range_error() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_recursion_limit(128);
        }),
        TestAction::assert_native_error(
            indoc! {r#"
                const obj = {
                  set x(value) {
                    this.x = value;
                  },
                };
                obj.x = 1;
            "#},
            JsNativeErrorKind::Range,
            "Maximum call stack size exceeded",
        ),
    ]);
}

/// Builds a context with an explicit recursion budget and host-frame weighting.
fn limited_context(recursion_limit: usize, host_frame_cost: usize) -> Context {
    let mut context = Context::default();
    context
        .runtime_limits_mut()
        .set_recursion_limit(recursion_limit);
    context
        .runtime_limits_mut()
        .set_host_frame_cost(host_frame_cost);
    context
}

/// Plain JS recursion must be charged 1:1 no matter how expensive host
/// re-entries are declared to be: the weighting exists to price the *native*
/// stack, and a plain call never nests a native frame chain.
#[test]
fn host_frame_cost_leaves_plain_js_recursion_unweighted() {
    for cost in [1_usize, 16] {
        let mut context = limited_context(200, cost);
        run_test_actions_with(
            [TestAction::assert_eq(
                indoc! {r#"
                    let depth = 0;
                    function go() { depth++; go(); }
                    try { go() } catch (e) {}
                    depth;
                "#},
                JsValue::from(199),
            )],
            &mut context,
        );
    }
}

/// A setter that assigns through itself recurses via a *host* re-entry, so
/// raising `host_frame_cost` must make it trip proportionally sooner while the
/// budget itself stays put.
#[test]
fn host_frame_cost_charges_host_reentry_proportionally() {
    // Each level costs the callee's own frame plus `host_frame_cost`, and the
    // level that exhausts the budget still runs its body before recursing.
    const BUDGET: usize = 200;
    for cost in [1_usize, 4, 16] {
        let expected = BUDGET.div_ceil(cost + 1);
        let mut context = limited_context(BUDGET, cost);
        run_test_actions_with(
            [TestAction::assert_eq(
                indoc! {r#"
                    let depth = 0;
                    const obj = { set x(value) { depth++; this.x = value; } };
                    try { obj.x = 1 } catch (e) {}
                    depth;
                "#},
                JsValue::from(i32::try_from(expected).unwrap()),
            )],
            &mut context,
        );
    }
}

#[test]
fn with_object_environment_call_single_lookup_and_this() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            let emptyHasCount = 0;
            const emptyProxy = new Proxy({}, {
                has(t, p) {
                    if (p === "Object") {
                        emptyHasCount++;
                    }
                    return Reflect.has(t, p);
                }
            });
            with (emptyProxy) {
                Object();
            }

            let hasCount = 0;
            let callThis = null;
            const target = {
                fn() {
                    callThis = this;
                }
            };
            const proxy = new Proxy(target, {
                has(t, p) {
                    if (p === "fn") {
                        hasCount++;
                    }
                    return Reflect.has(t, p);
                }
            });
            with (proxy) {
                fn();
            }
        "#}),
        TestAction::assert_eq("emptyHasCount", 1),
        TestAction::assert_eq("hasCount", 2),
        TestAction::assert("callThis === proxy"),
    ]);
}

#[test]
fn with_object_environment_binding_deleted_in_unscopables() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            let unscopablesCalled = 0;
            const env = {
                binding: 42,
                get [Symbol.unscopables]() {
                    unscopablesCalled++;
                    delete env.binding;
                    return null;
                }
            };
            let sloppyResult = null;
            with (env) {
                sloppyResult = binding;
            }

            let strictThrew = false;
            const envStrict = {
                binding: 42,
                get [Symbol.unscopables]() {
                    delete envStrict.binding;
                    return null;
                }
            };
            with (envStrict) {
                try {
                    (function() {
                        "use strict";
                        return binding;
                    })();
                } catch (e) {
                    if (e instanceof ReferenceError) {
                        strictThrew = true;
                    }
                }
            }
        "#}),
        TestAction::assert_eq("unscopablesCalled", 1),
        TestAction::assert("sloppyResult === undefined"),
        TestAction::assert("strictThrew === true"),
    ]);
}
