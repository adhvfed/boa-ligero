use crate::{Context, Source, jit::JitThresholds};

use super::{OptimizingStats, Tier};

fn differential(source: &str, expected: &str) -> OptimizingStats {
    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let mut optimized = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = Tier::new(8, true).expect("host optimizer");
    tier.collect = true;
    optimized.jit_backend.as_mut().expect("baseline").optimizing = Some(tier);
    optimized.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });

    let reference = interpreter
        .eval(Source::from_bytes(source))
        .expect("interpreted program");
    assert_eq!(
        reference
            .as_string()
            .expect("string result")
            .to_std_string_escaped(),
        expected
    );
    let result = optimized
        .eval(Source::from_bytes(source))
        .expect("optimized program");
    assert_eq!(result, reference);
    optimized.jit_stats().expect("JIT counters").optimizing
}

#[test]
fn exit_inside_an_inlined_method_keeps_a_committed_store() {
    let stats = differential(
        r#"
        function step() {
            this.count = this.count + 1;
            return this.payload.value;
        }
        const proto = { step };
        function outer(object) {
            if (object == null) return 0;
            return object.step() + 1;
        }
        function drive(object) {
            try { return outer(object); } catch (error) { return error.message; }
        }
        const object = { __proto__: proto, count: 0, payload: { value: 5 } };
        for (let index = 0; index < 80; ++index) drive(object);
        let getterCalls = 0;
        Object.defineProperty(object.payload, 'value', {
            get() {
                ++getterCalls;
                const objectAtBoundary = { message: 'guard exit' };
                throw new Error(objectAtBoundary.message);
            }
        });
        [drive(object), object.count, getterCalls].join(',');
        "#,
        "guard exit,81,1",
    );
    assert!(stats.inlined > 0 && stats.inline_exits > 0, "{stats:?}");
}

#[test]
fn native_roots_survive_a_store_and_collection_inside_an_optimized_call() {
    let stats = differential(
        r#"
        function leaf() { return this.number; }
        const prototype = { leaf };
        function keep(object) {
            if (object == null) return 0;
            const result = object.payload;
            object.payload = null;
            object.leaf();
            return result;
        }
        function drive(object) { try { return keep(object); } finally {} }
        const object = { __proto__: prototype, payload: null, number: 4 };
        let result, string, bigint, symbol;
        for (let index = 0; index < 80; ++index) {
            object.payload = { string: 'item-' + index, bigint: BigInt(index), symbol: Symbol(index) };
            result = drive(object);
            object.payload = 'plain-' + index;
            string = drive(object);
            object.payload = BigInt(index) << 80n;
            bigint = drive(object);
            object.payload = Symbol('plain-' + index);
            symbol = drive(object);
        }
        [result.string, result.bigint, result.symbol.description,
         string, bigint >> 80n, symbol.description, object.payload].join(',');
        "#,
        "item-79,79,79,plain-79,79,plain-79,",
    );
    assert!(stats.inlined > 0 && stats.borrowed_objects > 0, "{stats:?}");
}

#[test]
fn lean_callee_exit_rebuilds_its_optimized_caller_after_stores() {
    let body = "value = value + 1;".repeat(16);
    let source = format!(
        r#"
        function step() {{
            let value = this.number;
            {body}
            this.number = value;
            return this.payload.value;
        }}
        const prototype = {{ step }};
        const object = {{ __proto__: prototype, number: 0, payload: {{ value: 4 }} }};
        function preheat(o) {{ try {{ return o.step(); }} finally {{}} }}
        function parent(o) {{
            if (o == null) return 0;
            return o.step() + 1;
        }}
        function drive(o) {{ try {{ return parent(o); }} catch (error) {{ return error.message; }} }}
        for (let i = 0; i < 40; ++i) preheat(object);
        for (let i = 0; i < 60; ++i) drive(object);
        let getterCalls = 0;
        Object.defineProperty(object.payload, 'value', {{
            get() {{ ++getterCalls; throw new Error('lean exit'); }}
        }});
        [drive(object), object.number, getterCalls].join(',');
        "#,
    );
    let stats = differential(&source, "lean exit,1616,1");
    assert!(stats.direct > 0 && stats.exits > 0, "{stats:?}");
}

#[test]
fn exit_unwinds_inlined_and_native_callers_with_live_values() {
    let work = "extra = extra + 1;".repeat(16);
    let source = format!(
        r#"
        function step() {{
            this.count = this.count + 1;
            return this.payload.value;
        }}
        function middle() {{
            var extra = 1;
            {work}
            return this.step() + extra;
        }}
        function head(o) {{
            var bias = o.bias;
            return o.middle() + bias;
        }}
        function prepare(o) {{ try {{ return o.middle(); }} finally {{}} }}
        function drive(o) {{ try {{ return head(o); }} finally {{}} }}
        const object = {{ __proto__: {{ middle, step }}, count: 0, bias: 4, payload: {{ value: 2 }} }};
        for (let i = 0; i < 40; ++i) prepare(object);
        for (let i = 0; i < 80; ++i) drive(object);
        let reads = 0;
        Object.defineProperty(object.payload, 'value', {{
            get() {{ ++reads; return 11; }}
        }});
        [drive(object), object.count, reads].join(',');
        "#,
    );
    let stats = differential(&source, "32,121,1");
    assert!(stats.direct > 0 && stats.inline_exits > 0, "{stats:?}");
}

#[test]
fn inherited_slot_rechecks_the_holder_layout_and_receiver_shape() {
    let stats = differential(
        r#"
        const proto = { data: 17 };
        const object = { __proto__: proto };
        function read(o) { return o.data; }
        function drive(o) { try { return read(o); } finally {} }
        for (let i = 0; i < 80; ++i) drive(object);
        let calls = 0;
        Object.defineProperty(proto, 'data', {
            get() { return ++calls + 20; }
        });
        const getter = drive(object);
        Object.setPrototypeOf(object, { data: 45 });
        const changed = drive(object);
        object.data = 69;
        [getter, changed, drive(object), calls].join(',');
        "#,
        "21,45,69,1",
    );
    assert!(stats.inherited_loads > 0 && stats.exits > 0, "{stats:?}");
}

#[test]
fn fixed_slots_recheck_unique_prototypes_and_global_properties() {
    let stats = differential(
        r#"
        globalThis.optimizedGlobal = 7;
        const prototype = { value: 17 };
        for (let i = 0; i < 1040; ++i) prototype['slot' + i] = i;
        const object = { __proto__: prototype };
        function read(o) { return o.value + optimizedGlobal; }
        function drive(o) { try { return read(o); } finally {} }
        for (let i = 0; i < 80; ++i) drive(object);
        const initial = drive(object);
        prototype.extra = 1;
        globalThis.optimizedGlobal = 13;
        const written = drive(object);
        let calls = 0;
        Object.defineProperty(prototype, 'value', {
            get() { ++calls; return 29; }
        });
        Object.defineProperty(globalThis, 'optimizedGlobal', {
            get() { ++calls; return 3; }
        });
        [initial, written, drive(object), calls].join(',');
        "#,
        "24,30,32,2",
    );
    assert!(
        stats.inherited_loads > 0 && stats.global_loads > 0 && stats.exits > 0,
        "{stats:?}"
    );
}

#[test]
fn optimized_stores_preserve_references_and_recheck_descriptors() {
    let stats = differential(
        r#"
        'use strict';
        function replace(o, value) {
            const previous = o.field;
            o.field = value;
            return previous;
        }
        function drive(o, value) { try { return replace(o, value); } finally {} }
        const object = { field: 1 };
        for (let i = 0; i < 80; ++i) drive(object, i);
        drive(object, { id: 42 });
        const owned = drive(object, { id: 23 });
        let calls = 0;
        Object.defineProperty(object, 'field', {
            get() { return 5; },
            set(value) { calls += value; },
            configurable: true
        });
        const accessorValue = drive(object, 6);
        Object.defineProperty(object, 'field', {
            value: 7, writable: false, configurable: true
        });
        let error;
        try { drive(object, 8); } catch (e) { error = e.name; }
        [owned.id, accessorValue, calls, error, object.field].join(',');
        "#,
        "42,5,6,TypeError,7",
    );
    assert!(stats.own_writes > 0 && stats.exits > 0, "{stats:?}");
}

#[test]
fn calls_guard_four_inherited_methods_and_a_replacement() {
    let stats = differential(
        r#"
        const a = { step() { return this.value + 1; } };
        const b = { step() { return this.value + 2; } };
        const c = { step() { return this.value + 3; } };
        const d = { step() { return this.value + 4; } };
        const first = { __proto__: a, value: 7 };
        const second = { __proto__: b, value: 7 };
        const third = { __proto__: c, value: 7 };
        const fourth = { __proto__: d, value: 7 };
        function parent(o) { return o == null ? 0 : o.step(); }
        function drive(o) { try { return parent(o); } finally {} }
        for (let i = 0; i < 80; ++i) {
            drive(first); drive(second); drive(third); drive(fourth);
        }
        d.step = function () { return this.value * 2; };
        [drive(first), drive(second), drive(third), drive(fourth)].join(',');
        "#,
        "8,9,10,14",
    );
    assert!(
        stats.shape_dispatches > 0 && stats.polymorphic > 0 && stats.boundaries > 0,
        "{stats:?}"
    );
}

#[test]
fn loop_and_numeric_guards_resume_after_the_committed_stores() {
    let stats = differential(
        r#"
        const state = { writes: 0, input: 1.75 };
        function mask(o) {
            var result = 0;
            for (var i = 0; i < 3; ++i) {
                o.writes = o.writes + 1;
                result = o.input ^ 31;
            }
            return result;
        }
        function run(o) { try { return mask(o); } catch (error) { return error.name; } }
        for (let i = 0; i < 80; ++i) run(state);
        const initial = run(state);
        state.input = 2 ** 32 + 3.75;
        const truncated = run(state);
        state.input = -1.75;
        const negative = run(state);
        state.input = 2 ** 63;
        const wide = run(state);
        state.input = 7n;
        [initial, truncated, negative, wide, run(state), state.writes].join(',');
        "#,
        "30,28,-32,31,TypeError,253",
    );
    assert!(
        stats.entries > stats.exits + 30 && stats.exits > 0,
        "{stats:?}"
    );
}

#[test]
fn dense_hole_fills_respect_inherited_and_non_extensible_indices() {
    let stats = differential(
        r#"
        "use strict";
        function put(record, key, value) { record.array[key] = value; }
        function drive(o, value) {
            try {
                put({ array: o }, 0, value);
                return o[0];
            } catch (error) {
                return error.name;
            }
        }
        let first;
        for (let i = 0; i < 80; ++i) first = drive(new Array(2), i);
        let setter = 0;
        const proto = {};
        Object.defineProperty(proto, '0', {
            set(value) { setter = value; },
            get() { return setter + 1; }
        });
        const inherited = Object.setPrototypeOf(new Array(2), proto);
        const frozen = Object.preventExtensions(new Array(2));
        const length = Object.defineProperty(new Array(2), 'length', { writable: false });
        [first, drive(inherited, 41), setter, Object.hasOwn(inherited, '0'),
         drive(frozen, 6), drive(length, 13), length.length].join(',');
        "#,
        "79,42,41,false,TypeError,13,2",
    );
    assert!(
        stats.entries > stats.exits + 30 && stats.exits > 0,
        "{stats:?}"
    );
}

#[test]
fn optimized_call_exits_refresh_target_feedback() {
    let stats = differential(
        r#"
        function first(n) { return n + 1; }
        function second(n) { return n + 6; }
        function prepare(fn) { try { return fn(0); } finally {} }
        function parent(fn, value) { return fn(value) + 1; }
        function drive(fn, value) { try { return parent(fn, value); } finally {} }
        for (let i = 0; i < 40; ++i) prepare(second);
        let before, after;
        for (let i = 0; i < 80; ++i) before = drive(first, 18);
        for (let i = 0; i < 120; ++i) after = drive(second, 18);
        [before, after].join(',');
        "#,
        "20,25",
    );
    assert!(
        stats.boundaries > 0 && stats.boundaries < 8 && stats.polymorphic > 0,
        "{stats:?}"
    );
}
