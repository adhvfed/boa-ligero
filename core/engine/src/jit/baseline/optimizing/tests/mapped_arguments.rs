use super::super::graph::read_mapped_arguments_index;
use super::{differential, differential_with_setup, install_collector, optimizing_context};
use crate::{JsValue, Source, js_string};

#[test]
fn mapped_arguments_indexed_reads_handle_live_updates_redefinitions_and_fallbacks() {
    // Hot mapped & unmapped own-data reads must stay on the optimizing path
    // through `read_indexed` rather than bailing out on every access.
    let hot_stats = differential(
        r#"
        function make(cost, scale) {
            const read = quantity => Math.imul(arguments[0], quantity) | 0;
            const straight = quantity => (arguments[0] * quantity) | 0;
            const second = () => arguments[1];
            const extra = () => arguments[2];
            return {
                args: arguments,
                read,
                straight,
                second,
                extra,
                change: v => (cost = v),
                change2: v => (scale = v),
            };
        }
        const cart = make(7, 10, 99);
        let total = 0;
        function check(price, rate, third) {
            for (let i = 0; i < 64; i++) {
                const expected = (i * price) | 0;
                if (
                    cart.read(i) !== Math.imul(i, price) ||
                    cart.straight(i) !== expected ||
                    cart.second() !== rate ||
                    cart.extra() !== third
                ) {
                    throw Error("unexpected");
                }
                total = (total + expected) | 0;
            }
        }
        check(7, 10, 99);
        cart.change(-9);
        cart.change2(6.75);
        check(-9, 6.75, 99);
        cart.args[0] = 5.25;
        check(5.25, 6.75, 99);
        const boxed = { code: 123 };
        cart.change2(boxed);
        check(5.25, boxed, 99);
        cart.change2(undefined);
        check(5.25, undefined, 99);
        Object.defineProperty(cart.args, "0", { enumerable: false });
        cart.change(11);
        check(11, undefined, 99);
        Object.defineProperty(cart.args, "1", { writable: false, value: 37 });
        cart.change2(40);
        check(11, 37, 99);
        [total, cart.second(), cart.extra()].join("|");
        "#,
        "72000|37|99",
    );
    assert!(
        hot_stats.entries >= 1000 && hot_stats.exits < 64,
        "{hot_stats:?}"
    );

    // Accessors, deletions, missing indices, inherited properties, duplicate
    // formal parameters, and distinct-receiver `super[i]` lookups must match
    // the interpreter exactly.
    let fallback_stats = differential(
        r#"
        function make(cost, scale) {
            const read = quantity => Math.imul(arguments[0], quantity) | 0;
            const straight = quantity => (arguments[0] * quantity) | 0;
            const second = () => arguments[1];
            const missing = () => arguments[4];
            return {
                args: arguments,
                read,
                straight,
                second,
                missing,
                change: v => (cost = v),
                change2: v => (scale = v),
            };
        }
        const cart = make(7, 10);
        for (let i = 0; i < 64; i++) {
            if (cart.read(i) !== Math.imul(i, 7) || cart.straight(i) !== ((i * 7) | 0)) {
                throw Error("warm");
            }
        }
        let reads = 0;
        Object.defineProperty(cart.args, "0", {
            get() {
                reads++;
                return 14;
            },
            configurable: true,
        });
        cart.change(999);
        let acc = 0;
        for (let i = 0; i < 32; i++) {
            acc += cart.read(i) + cart.straight(i);
        }
        delete cart.args[0];
        cart.change(300);
        const afterDelete = cart.straight(5);
        Object.setPrototypeOf(cart.args, { 0: 20, 4: 55 });
        const inherited0 = cart.straight(3);
        const inherited4 = cart.missing();
        cart.args[0] = 1;
        cart.change(777);
        const readded = cart.straight(5);
        Object.defineProperty(cart.args, "1", { writable: false, value: 37 });
        cart.change2(40);
        const frozen1 = cart.second();

        // Duplicate formal parameters: only the last binding is mapped.
        function dup(a, a) {
            return {
                args: arguments,
                first: () => arguments[0],
                second: () => arguments[1],
                setA: v => (a = v),
            };
        }
        const d = dup(3, 4);
        for (let i = 0; i < 32; i++) {
            if (d.first() !== 3 || d.second() !== 4) throw Error("dup warm");
        }
        d.setA(8);
        const dupAfter = d.first() * 10 + d.second();

        // `super[i]` reading through a `MappedArguments` prototype with distinct receiver.
        function makeBase(v) {
            return { args: arguments, setV: x => (v = x) };
        }
        const base = makeBase(12);
        const derived = {
            tag: 500,
            readMapped() { return super[0]; },
            readAccessor() { return super[1]; },
        };
        Object.setPrototypeOf(derived, base.args);
        Object.defineProperty(base.args, "1", {
            get() { return this.tag; },
            configurable: true,
        });
        let superSum = 0;
        for (let i = 0; i < 32; i++) {
            superSum += derived.readMapped();
        }
        base.setV(15);
        const superAfter = derived.readMapped();
        const superAcc = derived.readAccessor();

        [reads, acc, afterDelete, inherited0, inherited4, readded, frozen1, dupAfter, superSum, superAfter, superAcc].join("|");
        "#,
        "64|13888|0|60|55|5|37|38|384|15|500",
    );
    assert!(
        fallback_stats.entries >= 100 && fallback_stats.exits > 0,
        "{fallback_stats:?}"
    );
}

#[test]
fn mapped_arguments_indexed_reads_switch_shapes_and_callees() {
    let stats = differential(
        r#"
        function readAt(obj, idx) {
            return obj[idx];
        }
        function makeA(x, y) {
            return {
                args: arguments,
                read: () => arguments[0] + arguments[1],
                setX: v => (x = v),
            };
        }
        function makeB(x, y) {
            return {
                args: arguments,
                read: () => arguments[0] * 2 + arguments[1],
                setX: v => (x = v),
            };
        }
        function makeStrict(x, y) {
            "use strict";
            return {
                args: arguments,
                read: () => arguments[0] + arguments[1],
            };
        }

        // Seed `readAt` with a dense i32 array so its element IC specializes first.
        const dense = [10, 20, 30];
        let seedSum = 0;
        for (let i = 0; i < 64; i++) {
            seedSum += readAt(dense, i & 1);
        }

        // Switch the same site to `MappedArguments` from two distinct activations,
        // `UnmappedArguments`, `Int32Array`, a sparse ordinary object, and a `Proxy`.
        const a = makeA(1, 2);
        const b = makeB(100, 200);
        const u = makeStrict(5, 6);
        const typed = new Int32Array([7, 8]);
        const sparse = { 0: 9, 1: 11 };
        let mappedSum = 0;
        for (let i = 0; i < 64; i++) {
            mappedSum += readAt(a.args, 0) + readAt(b.args, 0);
        }
        a.setX(4);
        b.setX(150);
        for (let i = 0; i < 64; i++) {
            mappedSum += readAt(a.args, 0) + readAt(b.args, 0);
        }

        let mixedSum = 0;
        const shapes = [dense, a.args, b.args, u.args, typed, sparse];
        for (let i = 0; i < 48; i++) {
            const target = shapes[i % shapes.length];
            mixedSum += readAt(target, 0) + readAt(target, 1);
        }

        let proxyTraps = 0;
        const proxied = new Proxy(a.args, {
            get(target, prop, receiver) {
                proxyTraps++;
                return Reflect.get(target, prop, receiver) + 1000;
            },
        });
        const proxyVal = readAt(proxied, 0) + readAt(proxied, 1);

        // Switch callees sharing or differing in closure code blocks.
        function invoke(fn) {
            return fn();
        }
        const a2 = makeA(20, 30);
        const callees = [a.read, a2.read, b.read, u.read];
        let calleeSum = 0;
        for (let i = 0; i < 64; i++) {
            calleeSum += invoke(callees[i & 3]);
        }

        [seedSum, mappedSum, mixedSum, proxyTraps, proxyVal, calleeSum].join("|");
        "#,
        "960|16320|3456|2|2006|9072",
    );
    assert!(stats.entries >= 300 && stats.exits < 64, "{stats:?}");
}

#[test]
fn mapped_values_stay_rooted_during_collection() {
    // Pointer-tagged values returned from mapped arguments are rooted across GC
    // even after the underlying lexical parameter slots are overwritten.
    let gc_stats = differential_with_setup(
        r#"
        function makeBoxed(slot, label) {
            const readAndCollect = i => {
                const obj = arguments[0];
                const str = arguments[1];
                slot = { tag: -1 };
                label = "overwritten";
                if ((i & 7) === 7) {
                    collect();
                }
                return obj.tag + str.length;
            };
            return {
                readAndCollect,
                setSlot: v => (slot = v),
                setLabel: v => (label = v),
            };
        }
        const holder = makeBoxed({ tag: 0 }, "seed");
        let sum = 0;
        for (let i = 0; i < 64; i++) {
            holder.setSlot({ tag: i });
            holder.setLabel("item-" + i);
            sum += holder.readAndCollect(i);
        }
        String(sum);
        "#,
        "2454",
        install_collector,
    );
    assert!(
        gc_stats.entries >= 60 && gc_stats.exits < 32,
        "{gc_stats:?}"
    );
}

#[test]
fn foreign_arguments_use_their_own_environment_and_can_be_collected() {
    use crate::property::Attribute;
    let mut context = optimizing_context();

    let foreign = context.create_realm().expect("foreign realm");
    let weak_realm = foreign.global_object().downgrade();
    let parent = context.enter_realm(foreign);
    let foreign_args = context
        .eval(Source::from_bytes(
            r#"
            Object.prototype[0] = 404;
            Object.prototype[3] = 505;
            var foreignSetA;
            function makeForeign(a, b) {
                foreignSetA = v => (a = v);
                return arguments;
            }
            makeForeign(11, { tag: 22 });
            "#,
        ))
        .expect("foreign mapped arguments");
    let foreign_set_a = context
        .eval(Source::from_bytes("foreignSetA"))
        .expect("foreignSetA");
    context.enter_realm(parent);

    let weak_args = foreign_args
        .as_object()
        .expect("foreign mapped arguments object")
        .downgrade();
    context
        .register_global_property(js_string!("foreignArgs"), foreign_args, Attribute::all())
        .expect("register foreignArgs");
    context
        .register_global_property(js_string!("foreignSetA"), foreign_set_a, Attribute::all())
        .expect("register foreignSetA");
    assert!(
        weak_realm.upgrade().is_some() && weak_args.upgrade().is_some(),
        "foreign realm and mapped arguments must stay live while referenced"
    );

    let cross_realm_result = context
        .eval(Source::from_bytes(
            r#"
            function readIdx(o, i) {
                return o[i];
            }
            {
                Object.prototype[0] = 999;
                Object.prototype[3] = 888;
                let sum = 0;
                for (let i = 0; i < 64; i++) {
                    sum += readIdx(foreignArgs, 0);
                }
                foreignSetA(33);
                for (let i = 0; i < 64; i++) {
                    sum += readIdx(foreignArgs, 0);
                }
                const foreignTag = readIdx(foreignArgs, 1).tag;
                const inheritedMissing = readIdx(foreignArgs, 3);
                delete foreignArgs[0];
                const inheritedDeleted = readIdx(foreignArgs, 0);
                delete Object.prototype[0];
                delete Object.prototype[3];
                foreignArgs = null;
                foreignSetA = null;
                [sum, foreignTag, inheritedMissing, inheritedDeleted].join("|");
            }
            "#,
        ))
        .expect("cross-realm eval");
    assert_eq!(
        cross_realm_result
            .as_string()
            .expect("string")
            .to_std_string_escaped(),
        "2816|22|505|404"
    );
    let realm_stats = context.jit_stats().expect("JIT counters").optimizing;
    assert!(
        realm_stats.compiled > 0
            && realm_stats.entries >= 100
            && realm_stats.exits >= 2
            && realm_stats.exits < 16,
        "{realm_stats:?}"
    );
    boa_gc::force_collect();
    assert!(
        weak_realm.upgrade().is_none() && weak_args.upgrade().is_none(),
        "optimizing tier must not retain foreign mapped-arguments realm or object"
    );
}

#[test]
fn mapped_arguments_respect_host_borrows_and_resume_after_release() {
    use crate::object::builtins::JsFunction;
    let mut context = optimizing_context();
    context
        .eval(Source::from_bytes(
            r#"
            function mk(a, b) { return arguments; }
            var mappedArgs = mk(42, 99, 77);
            var ordinaryObj = { 0: 42 };
            function readArg(o, i) { return o[i]; }
            function callReadArg(o, i) { return readArg(o, i); }
            for (let i = 0; i < 16; i++) {
                if (readArg(mappedArgs, 0) !== 42 || readArg(mappedArgs, 2) !== 77) {
                    throw Error("borrow warmup");
                }
            }
            if (callReadArg(mappedArgs, 0) !== 42 || callReadArg(mappedArgs, 2) !== 77) {
                throw Error("borrow relay warmup");
            }
            "#,
        ))
        .expect("borrow warmup");
    let mapped_args = context
        .global_object()
        .get(js_string!("mappedArgs"), &mut context)
        .expect("mappedArgs")
        .as_object()
        .expect("mapped args object");
    let ordinary = context
        .global_object()
        .get(js_string!("ordinaryObj"), &mut context)
        .expect("ordinaryObj")
        .as_object()
        .expect("ordinary JsObject");
    let call_read = JsFunction::from_object(
        context
            .global_object()
            .get(js_string!("callReadArg"), &mut context)
            .expect("callReadArg")
            .as_object()
            .expect("callReadArg fn"),
    )
    .expect("JsFunction");

    let warm = context.jit_stats().expect("JIT counters");
    assert!(
        warm.optimizing.compiled > 0 && warm.optimizing.entries >= 16 && warm.optimizing.exits == 0,
        "{warm:?}"
    );
    assert_eq!(
        read_mapped_arguments_index(&mapped_args, 0),
        Some(JsValue::from(42))
    );
    assert_eq!(
        read_mapped_arguments_index(&mapped_args, 2),
        Some(JsValue::from(77))
    );
    assert_eq!(read_mapped_arguments_index(&mapped_args, 5), None);
    assert_eq!(read_mapped_arguments_index(&ordinary, 0), None);

    {
        let _shared_guard = mapped_args.borrow();
        assert!(boa_gc::jit::has_active_borrows());
        assert_eq!(
            read_mapped_arguments_index(&mapped_args, 0),
            Some(JsValue::from(42))
        );
        assert_eq!(
            read_mapped_arguments_index(&mapped_args, 2),
            Some(JsValue::from(77))
        );
        assert_eq!(
            call_read
                .call(
                    &JsValue::undefined(),
                    &[mapped_args.clone().into(), JsValue::from(0)],
                    &mut context,
                )
                .expect("shared borrow mapped read"),
            JsValue::from(42)
        );
        assert_eq!(
            call_read
                .call(
                    &JsValue::undefined(),
                    &[mapped_args.clone().into(), JsValue::from(2)],
                    &mut context,
                )
                .expect("shared borrow unmapped extra read"),
            JsValue::from(77)
        );
        let during = context.jit_stats().expect("JIT counters");
        assert_eq!(during.optimizing.entries, warm.optimizing.entries);
        assert_eq!(during.native_entries, warm.native_entries);
        assert_eq!(during.native_leaf_entries, warm.native_leaf_entries);
        assert_eq!(during.osr.entries, warm.osr.entries);
    }
    assert!(!boa_gc::jit::has_active_borrows());

    assert_eq!(
        call_read
            .call(
                &JsValue::undefined(),
                &[mapped_args.clone().into(), JsValue::from(0)],
                &mut context,
            )
            .expect("read after borrow drop"),
        JsValue::from(42)
    );
    assert!(
        context
            .jit_stats()
            .expect("JIT counters")
            .optimizing
            .entries
            > warm.optimizing.entries,
        "optimizing JIT must re-enter after shared borrow drops"
    );

    {
        let _mut_guard = mapped_args.borrow_mut();
        assert!(boa_gc::jit::has_active_borrows());
        assert_eq!(read_mapped_arguments_index(&mapped_args, 0), None);
        assert_eq!(read_mapped_arguments_index(&mapped_args, 2), None);
    }
    assert!(!boa_gc::jit::has_active_borrows());
}
