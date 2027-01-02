use std::fmt::Write as _;

use crate::{Context, JsValue, NativeFunction, Source, jit::JitThresholds, js_string};

use super::{OptimizingStats, Tier};

mod host_borrows;
mod lexical_this;
mod mapped_arguments;
mod prepared_materializing;

fn optimizing_context() -> Context {
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    install_collecting_optimizer(&mut context);
    context
}

fn install_collecting_optimizer(context: &mut Context) {
    let mut tier = Tier::new(8, true).expect("host optimizer");
    tier.collect = true;
    context
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
}

fn differential(source: &str, expected: &str) -> OptimizingStats {
    differential_with_setup(source, expected, |_| {})
}

fn differential_with_setup(
    source: &str,
    expected: &str,
    setup: impl Fn(&mut Context),
) -> OptimizingStats {
    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let mut optimized = optimizing_context();
    setup(&mut interpreter);
    setup(&mut optimized);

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
fn boxed_call_probes_resume_after_the_site_changes_target() {
    const WARM: &str = r#"
        function plusOne(value) { return value + 1; }
        function relay(callee, value) {
            try {
                return callee(value);
            } catch (error) {
                throw error;
            }
        }
        for (let i = 0; i < 48; ++i) relay(Math.abs, -i);
    "#;
    const CHANGED: &str = r#"
        let sum = 0;
        for (let i = 0; i < 192; ++i) sum += relay(plusOne, i);
        sum;
    "#;

    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let mut optimized = Context::builder().jit(true).build().expect("JIT context");
    optimized
        .with_jit_backend_mut(|backend| backend.optimizing = Tier::new(8, true))
        .expect("baseline");
    optimized.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    for context in [&mut interpreter, &mut optimized] {
        context
            .eval(Source::from_bytes(WARM))
            .expect("warm the caller");
    }
    assert!(
        optimized
            .with_jit_backend(|backend| {
                backend
                    .boxed_call_sites
                    .iter()
                    .flat_map(|sites| sites.iter())
                    .any(|site| site.probe.get() > 8)
            })
            .expect("baseline")
    );
    let previous_entries = optimized.jit_stats().expect("stats").optimizing.entries;
    let expected = interpreter
        .eval(Source::from_bytes(CHANGED))
        .expect("interpret the new callee");
    let result = optimized
        .eval(Source::from_bytes(CHANGED))
        .expect("run the new callee");
    assert_eq!(result, expected);
    assert_eq!(result, JsValue::new(18_528));
    assert!(optimized.jit_stats().expect("stats").optimizing.entries > previous_entries);
}

#[test]
fn both_tiers_use_canonical_arguments_and_returns_after_marked_final_uses() {
    use crate::{
        builtins::function::OrdinaryFunction,
        vm::opcode::{InstructionIterator, Opcode},
    };

    const SOURCE: &str = r#"
        function sum(state, first, second) {
            ++state.calls;
            return first.value + second.value;
        }
        function forward(state) {
            return sum(state, state.first, state.second);
        }
        function drive(state) { try { return forward(state); } finally {} }
        const state = { calls: 0, first: { value: 4 }, second: { value: 6 } };
        let ready;
        for (let i = 0; i < 80; ++i) ready = drive(state);
        let reads = 0;
        Object.defineProperty(state.first, 'value', {
            get() { ++reads; return 5; }
        });
        [ready, drive(state), reads, state.calls].join(',');
    "#;

    for (jit, optimizing) in [(false, false), (true, false), (true, true)] {
        let mut context = Context::builder().jit(jit).build().expect("context");
        if context
            .with_jit_backend_mut(|backend| {
                backend.optimizing = optimizing.then(|| Tier::new(8, true).expect("optimizer"));
            })
            .is_some()
        {
            context.set_jit_thresholds(JitThresholds {
                function_entries: 1,
                loop_backedges: 1,
            });
        }
        assert_eq!(
            context.eval(Source::from_bytes(SOURCE)).expect("program"),
            JsValue::from(js_string!("10,11,1,81")),
        );
        let function = context
            .eval(Source::from_bytes("forward"))
            .expect("function lookup")
            .as_object()
            .expect("function object");
        let function = function
            .downcast_ref::<OrdinaryFunction>()
            .expect("ordinary");
        let bytecode = &function.codeblock().bytecode;
        let mut transfers = 0;
        let mut fused_return = false;
        for (pc, opcode, _) in InstructionIterator::new(bytecode) {
            match Opcode::decode(bytecode.interpreter_bytes()[pc]) {
                // A lone transfer, and one that starts a run of operands.
                Opcode::Reserved15 | Opcode::Reserved33 => {
                    assert_eq!(opcode, Opcode::PushFromRegister);
                    transfers += 1;
                }
                Opcode::Reserved17 => {
                    assert_eq!(opcode, Opcode::PopIntoRegister);
                    fused_return = true;
                }
                _ => {}
            }
        }
        assert!(transfers >= 2 && fused_return);
        if let Some(stats) = context.jit_stats() {
            assert!(stats.native_entries > 0, "{stats:?}");
            if optimizing {
                assert!(
                    stats.optimizing.entries > 0 && stats.optimizing.exits > 0,
                    "{:?}",
                    stats.optimizing
                );
            }
        }
    }
}

#[test]
fn hot_call_loop_uses_the_next_entry_and_respects_limits() {
    use crate::error::{EngineError, RuntimeLimitError};

    for function_entries in [256, u32::MAX] {
        let mut context = Context::builder().jit(true).build().expect("JIT context");
        context
            .with_jit_backend_mut(|backend| backend.optimizing = Tier::new(256, true))
            .expect("backend");
        context.set_jit_thresholds(JitThresholds {
            function_entries,
            loop_backedges: 8,
        });
        let setup = r#"
            function makeAdder(base) {
                let shift = 0;
                return function(x) {
                    shift = shift + 1;
                    return x + base + shift;
                };
            }
            let add = makeAdder(7);
            const n = 8192;
            function calc() {
                let acc = 0;
                for (let i = 0; i < n; i++) acc = (acc + add(i ^ 7)) | 0;
                return acc;
            }
            calc()
        "#;
        let prepared = |context: &Context| {
            context
                .jit_stats()
                .expect("stats")
                .optimizing
                .prepared_entries
        };
        let n = 8192;
        assert_eq!(
            context.eval(Source::from_bytes(setup)).expect("warmup"),
            JsValue::from(n * (n + 7))
        );
        assert_eq!(prepared(&context), 0);
        assert_eq!(
            context
                .eval(Source::from_bytes("calc()"))
                .expect("second call"),
            JsValue::from(n * (2 * n + 7))
        );
        assert_eq!(prepared(&context), u64::from(function_entries != u32::MAX));
        assert_eq!(
            context
                .eval(Source::from_bytes("add = makeAdder(11); calc()"))
                .expect("new closure"),
            JsValue::from(n * (n + 11))
        );
        let before = prepared(&context);
        context.runtime_limits_mut().set_loop_iteration_limit(3);
        let error = context
            .eval(Source::from_bytes("calc()"))
            .expect_err("limited");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        assert_eq!(prepared(&context), before);
    }
}

#[test]
fn a_prepared_loop_reclaims_roots_and_exits_after_a_committed_store() {
    let stats = differential_with_setup(
        r#"
        function run() {
            let sum = 0;
            for (let i = 0; i < 5000; ++i) {
                ++this.writes;
                sum += this.items[0].value;
            }
            return sum;
        }
        const state = { run, writes: 0, items: [{ value: 3 }] };
        const first = invoke(state, run), second = invoke(state, run);
        let reads = 0;
        Object.defineProperty(state.items[0], 'value', {
            get() { ++reads; return 7; }
        });
        [first, second, invoke(state, run), state.writes, reads].join(',');
        "#,
        "15000,15000,35000,15000,5000",
        |context| {
            context
                .register_global_builtin_callable(
                    js_string!("invoke"),
                    2,
                    NativeFunction::from_fn_ptr(|_, args, context| {
                        args[1]
                            .as_object()
                            .expect("callee")
                            .call(&args[0], &[], context)
                    }),
                )
                .expect("host entry");
        },
    );
    assert_eq!(stats.prepared_entries, 2, "{stats:?}");
    assert_eq!(stats.exits, 1, "{stats:?}");
}

#[test]
fn reused_boundary_frame_resumes_with_the_live_registers_when_limits_change() {
    let stats = differential_with_setup(
        r#"
        function Item(state, value) { try { ++state.count; this.value = value; } finally {} }
        function build(state, value) {
            const first = new Item(state, value);
            const kept = state.payload;
            state.payload = null;
            const root = Math.sqrt(9);
            if (state.stop) setLoopLimit();
            const second = new Item(state, value + 1);
            return first.value + second.value + root + kept.id;
        }
        function drive(state) { try { return build(state, 5); } finally {} }
        const state = { count: 0, payload: null, stop: false };
        let steady;
        for (let i = 0; i < 80; ++i) {
            state.payload = { id: 2 };
            steady = drive(state);
        }
        state.payload = { id: 7 };
        state.stop = true;
        [steady, drive(state), state.count, state.payload].join(',');
        "#,
        "16,21,162,",
        |context| {
            context
                .register_global_builtin_callable(
                    js_string!("setLoopLimit"),
                    0,
                    NativeFunction::from_fn_ptr(|_, _, context| {
                        context.runtime_limits_mut().set_loop_iteration_limit(256);
                        Ok(JsValue::undefined())
                    }),
                )
                .expect("register host function");
        },
    );
    assert!(
        stats.materialized_calls > 50 && stats.constructor_calls > 100,
        "{stats:?}"
    );
}

#[test]
fn native_call_unwinds_a_reused_boundary_frame_after_a_store() {
    let stats = differential(
        r#"
        function Item(state) { try { ++state.count; } finally {} }
        function build(state) {
            const item = new Item(state);
            return Math.sqrt(state.value);
        }
        function drive(state) {
            try { return build(state); }
            catch (error) { return error.message; }
        }
        const state = { count: 0, value: 16 };
        let ready, coerced = 0;
        for (let i = 0; i < 80; ++i) ready = drive(state);
        state.value = { valueOf() { ++coerced; throw new Error('coercion'); } };
        const threw = drive(state);
        state.value = 25;
        [ready, threw, drive(state), state.count, coerced].join(',');
        "#,
        "4,coercion,5,82,1",
    );
    assert!(
        stats.materialized_calls > 50 && stats.constructor_calls > 50,
        "{stats:?}"
    );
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
        const unstable = { value: 0 };
        unstable.extra = 1;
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
        const unstable = {{ value: 0 }};
        unstable.extra = 1;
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
fn dense_indices_preserve_negative_names_and_boundary_effects() {
    let stats = differential(
        r#"
        function read(a, i) { return a[i]; }
        function write(a, i, v) { a[i] = v; }
        function get(a, i) { try { return read(a, i); } finally {} }
        function set(a, i, v) { try { write(a, i, v); } finally {} }
        const arrays = [[0, 1], [0.5, 1.5], [{}, {}]];
        for (let n = 0; n < 80; ++n) {
            for (const a of arrays) set(a, n % 2, get(a, n % 2));
        }
        const a = arrays[0], log = [];
        Object.defineProperty(a, '-1', {
            get() { log.push('get'); return 7; },
            set(x) { log.push(x); }
        });
        set(a, -1, get(a, -1) + 1);
        set(a, -2147483648, 17);
        const missing = get(a, a.length);
        set(a, a.length, 23);
        set(a, -0, 42);
        [log.join('/'), get(a, -2147483648), missing === undefined,
         a.length, get(a, 0), get(a, 2), get(a, 2147483647) === undefined].join(',');
        "#,
        "get/8,17,true,3,42,23,true",
    );
    assert!(stats.entries > 100 && stats.exits > 0, "{stats:?}");
}

fn install_collector(context: &mut Context) {
    context
        .register_global_builtin_callable(
            js_string!("collect"),
            0,
            NativeFunction::from_fn_ptr(|_, _, _| {
                boa_gc::force_collect();
                Ok(JsValue::undefined())
            }),
        )
        .expect("install collector");
}

#[test]
fn typed_slot_overwrites_preserve_the_last_array_owner() {
    let stats = differential_with_setup(
        r#"
        function transfer(row, saved, i) {
            saved.push(row.child);
            row.child = i | 0;
            row.other = null;
            row.child = i | 0;
        }
        const rows = [], saved = [];
        for (let i = 0; i < 128; ++i) {
            const child = { index: i };
            rows.push({ child, other: child });
        }
        for (let i = 0; i < rows.length; ++i) transfer(rows[i], saved, i);
        collect();
        String(saved.length === 128 && saved.every((child, i) =>
            child.index === i && rows[i].child === i && rows[i].other === null));
        "#,
        "true",
        install_collector,
    );
    assert!(stats.own_writes > 128, "{stats:?}");
}

#[test]
fn boxed_writes_preserve_ownership_across_value_kinds() {
    let stats = differential(
        r#"
        function copy(dst, src) {
            const old = dst.value;
            dst.value = src.value;
            return old;
        }
        function drive(dst, src) { try { return copy(dst, src); } finally {} }
        const dst = { value: 0 }, src = { value: 1 };
        for (let i = 0; i < 80; ++i) { src.value = i; drive(dst, src); }
        const values = [-0, -1.25, -Infinity, NaN, 1, false, null, undefined,
                        {}, {}, 'a'.repeat(64), Symbol(), 12345678901234567890n];
        let checked = 0;
        for (const before of values) {
            for (const after of values) {
                dst.value = before;
                src.value = after;
                const old = drive(dst, src);
                if (Object.is(old, before) && Object.is(dst.value, after)) ++checked;
            }
        }
        String(checked);
        "#,
        "169",
    );
    assert!(stats.own_writes > 100, "{stats:?}");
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
fn constructor_boundary_preserves_inputs_effects_and_exceptions() {
    let stats = differential(
        r#"
        let constructed = 0;
        function Item(value) {
            ++constructed;
            this.value = value;
            if (value < 0) throw new Error('constructor');
            if (value === 0) return { value: 9, bonus: 6 };
            this.target = new.target;
            return 23;
        }
        function build(C, holder, value) {
            const saved = holder.payload;
            holder.payload = null;
            const item = new C(value);
            return saved.number + item.value + item.bonus;
        }
        function drive(C, holder, value) {
            try { return build(C, holder, value); }
            catch (error) { return error.message; }
        }
        Item.prototype.bonus = 2;
        const holder = { payload: null };
        let result;
        for (let i = 0; i < 80; ++i) {
            holder.payload = { number: 5 };
            result = drive(Item, holder, 3);
        }
        Item.prototype = { bonus: 8 };
        holder.payload = { number: 5 };
        const changed = drive(Item, holder, 3);
        holder.payload = { number: 5 };
        const replaced = drive(Item, holder, 0);
        holder.payload = { number: 5 };
        const thrown = drive(Item, holder, -1);
        const proxy = new Proxy(Item, {
            construct(C, args) { return { value: args[0], bonus: 50 }; }
        });
        holder.payload = { number: 5 };
        const exotic = drive(proxy, holder, 3);
        [result, changed, replaced, thrown, exotic, holder.payload, constructed].join(',');
        "#,
        "10,16,20,constructor,58,,83",
    );
    assert!(stats.constructor_calls > 50 && stats.exits > 0, "{stats:?}");
}

#[test]
fn exit_copies_owned_registers_and_pending_operands_before_getter_runs() {
    let stats = differential_with_setup(
        r#"
        function pack(text, big, token, item, zero, nan, last) {
            return [text, big, token, item, zero, nan, last];
        }
        function read(source, trigger) {
            const saved = source.item;
            const result = pack(source.text, source.big, source.token, source.item,
                                source.zero, source.nan, trigger.last);
            return result[3] === saved ? result : null;
        }
        const source = {
            text: "xy".repeat(64), big: 2n ** 80n, token: Symbol("token"),
            item: {id: 7}, zero: -0, nan: NaN
        };
        const trigger = {last: 0};
        for (let i = 0; i < 100; ++i) read(source, trigger);
        let calls = 0;
        Object.defineProperty(trigger, "last", {get() {
            ++calls;
            source.item = source.text = source.big = source.token = null;
            collect();
            return 42;
        }});
        const result = read(source, trigger);
        collect();
        [result[0].length, result[1], result[2].description, result[3].id,
         Object.is(result[4], -0), Number.isNaN(result[5]), result[6], calls].join("|");
        "#,
        "128|1208925819614629174706176|token|7|true|true|42|1",
        install_collector,
    );
    assert!(stats.entries > 32 && stats.exits > 0, "{stats:?}");
}

#[test]
fn exit_materializes_virtual_arguments_from_the_original_inputs() {
    let stats = differential_with_setup(
        r#"
        function read() {
            "use strict";
            const first = arguments[0].value;
            return first + arguments[1].value + arguments.length;
        }
        function caller(a, b) { return read(a, b); }
        const trigger = { value: 3 };
        let other = { value: 5 };
        let warm;
        for (let i = 0; i < 100; ++i) warm = caller(trigger, other);
        Object.defineProperty(trigger, "value", {get() {
            other = null;
            collect();
            return 11;
        }});
        [warm, caller(trigger, other)].join("|");
        "#,
        "10|18",
        install_collector,
    );
    assert!(
        stats.entries > 32 && stats.inlined > 0 && stats.exits > 0,
        "{stats:?}"
    );
}

#[test]
fn each_exit_of_a_runtime_call_creates_its_own_arguments_object() {
    // The `classnames` package, which most React pages use.
    let stats = differential(
        r#"
        const own = {}.hasOwnProperty;
        function classNames() {
            "use strict";
            var classes = [];
            for (var i = 0; i < arguments.length; i++) {
                var arg = arguments[i];
                if (!arg) continue;
                var type = typeof arg;
                if (type === "string" || type === "number") {
                    classes.push(arg);
                } else if (Array.isArray(arg)) {
                    if (arg.length) {
                        var inner = classNames.apply(null, arg);
                        if (inner) classes.push(inner);
                    }
                } else if (type === "object") {
                    if (arg.toString !== Object.prototype.toString) {
                        classes.push(arg.toString());
                        continue;
                    }
                    for (var key in arg) {
                        if (own.call(arg, key) && arg[key]) classes.push(key);
                    }
                }
            }
            return classes.join(" ");
        }
        function item(done) { return classNames("item", { done, editing: !done }, [1, "x"]); }
        for (let i = 0; i < 200; ++i) item(i % 2 === 0);
        [item(true), item(false)].join("|");
        "#,
        "item done 1 x|item editing 1 x",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn exit_site_preserves_pc_operand_count_and_constructor_mode() {
    for pc in [0, 1, u32::MAX] {
        for count in [0, 1, super::graph::MAX_OPERANDS] {
            for (construct, packed) in [(false, false), (false, true), (true, false), (true, true)]
            {
                let site = super::ExitSite::new(pc, count, construct, packed);
                assert_eq!(site.packed_inputs(), packed);
                assert_eq!(site.pc(), pc);
                assert_eq!(site.operands(), count);
                assert_eq!(site.is_construct(), construct);
            }
        }
    }
}

#[test]
fn constructor_exit_preserves_pending_operands_and_the_constructed_receiver() {
    let stats = differential(
        r#"
        function Item(state) {
            state.writes++;
            this.value = state.bias + state.input.value;
            return 17;
        }
        function make(state) { return 100 + new Item(state).value; }
        function drive(state) { try { return make(state); } finally {} }
        const state = { writes: 0, bias: 4, input: { value: 5 } };
        let warm;
        for (let i = 0; i < 96; ++i) warm = drive(state);
        let reads = 0;
        Object.defineProperty(state.input, "value", {
            get() { ++reads; state.bias = 80; return 11; }
        });
        [warm, drive(state), state.writes, reads, state.bias].join(",");
        "#,
        "109,115,97,1,80",
    );
    assert!(stats.constructor_calls > 64 && stats.exits > 0, "{stats:?}");
}

#[test]
fn later_constructor_exit_resumes_after_the_first_constructor() {
    let stats = differential(
        r#"
        let calls = 0;
        function Item(value) { ++calls; this.value = value; }
        function Fail() { ++calls; throw new Error('second'); }
        function pair(First, Second) {
            const first = new First(4);
            const second = new Second(5);
            return first.value + second.value;
        }
        function drive(First, Second) {
            try { return pair(First, Second); }
            catch (error) { return error.message; }
        }
        let warm;
        for (let i = 0; i < 80; ++i) warm = drive(Item, Item);
        const proxy = new Proxy(Item, {
            construct() { return { value: 13 }; }
        });
        const fallback = drive(Item, proxy);
        [warm, fallback, drive(Item, Fail), calls].join(',');
        "#,
        "9,17,second,163",
    );
    assert!(stats.constructor_calls > 80 && stats.exits > 0, "{stats:?}");
}

#[test]
fn optimized_additions_do_not_share_private_layouts_after_many_distinct_keys() {
    let stats = differential(
        r#"
        function add(record, value) {
            record.extra = value;
            return record.extra;
        }
        // Keep the transitions alive while filling the alternatives after "id".
        const rows = [];
        for (let i = 0; i < 300; ++i) {
            const row = { id: i };
            row["key" + i] = i;
            rows.push(row);
        }

        const fresh = [];
        let sum = 0;
        for (let i = 0; i < 128; ++i) {
            const row = { id: i };
            sum += add(row, i);
            fresh.push(row);
        }
        fresh[126].onlyHere = 1;
        [sum, fresh[127].extra, Object.hasOwn(fresh[127], "onlyHere"), rows[255].key255].join();
        "#,
        "8128,127,false,255",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn optimized_additions_recheck_the_prototype_and_extensibility() {
    let stats = differential(
        r#"
        'use strict';
        globalThis.recordPrototype = { value: 0 };
        function put(record, value) {
            record.value = value;
            return record.value;
        }
        function drive(record, value) {
            try { return put(record, value); }
            catch (error) { return error.name; }
        }
        let retained;
        for (let i = 0; i < 80; ++i) {
            retained = Object.create(recordPrototype);
            drive(retained, i);
        }
        const fixed = Object.preventExtensions(Object.create(recordPrototype));
        const rejected = drive(fixed, 3);
        let writes = 0;
        Object.defineProperty(recordPrototype, 'value', {
            get() { return 1; },
            set(value) { writes += value; }
        });
        const child = Object.create(recordPrototype);
        [retained.value, rejected, drive(child, 9), writes, Object.hasOwn(child, 'value')].join(',');
        "#,
        "79,TypeError,1,9,false",
    );
    assert!(
        stats.entries > stats.exits + 30 && stats.exits > 0,
        "{stats:?}"
    );
}

#[test]
fn optimized_property_copy_preserves_proxy_traps_and_order() {
    let stats = differential(
        r#"
        function copy(src, dst) {
            'use strict';
            dst.value = src.value;
            return dst.value;
        }
        function drive(src, dst) { try { return copy(src, dst); } finally {} }
        const source = { value: 42 }, target = { value: 0 };
        for (let i = 0; i < 80; ++i) drive(source, target);

        const log = [];
        const from = new Proxy(source, {
            get(t, key) { log.push('read'); return t[key] + 1; }
        });
        const to = new Proxy(target, {
            set(t, key, v) { log.push('write'); t[key] = v * 2; return true; },
            get(t, key) { log.push('result'); return t[key] - 1; }
        });
        const result = drive(from, to);
        let rejected = false;
        try { drive(source, Object.freeze(target)); }
        catch (error) { rejected = error instanceof TypeError; }
        [result, target.value, log.join('/'), rejected].join(',');
        "#,
        "85,86,read/write/result,true",
    );
    assert!(stats.entries > 60, "{stats:?}");
}

#[test]
fn optimized_array_length_stores_truncate_and_keep_live_elements_rooted() {
    let stats = differential(
        r#"
        function trim(a, len) {
            const saved = a[1];
            a.length = len;
            return saved;
        }
        function drive(a, len) { try { return trim(a, len); } finally {} }
        let last;
        for (let i = 0; i < 128; ++i) {
            let a = [0, { value: i }, 2];
            last = drive(a, 1);
            if (a.length !== 1 || 1 in a || last.value !== i) throw Error("truncation");
        }
        const a = [0, last];
        drive(a, 8);
        const grew = a.length === 8 && !(7 in a);
        let conversions = 0;
        drive(a, { valueOf() { ++conversions; return 1; } });
        [last.value, grew, a.length, 1 in a, conversions].join(",");
        "#,
        "127,true,1,false,2",
    );
    assert!(stats.entries > 80 && stats.exits < 8, "{stats:?}");
}

#[test]
fn optimized_length_observes_array_updates_strings_and_getters() {
    let stats = differential(
        r#"
        function length(value) { return value.length; }
        function drive(value) { try { return length(value); } finally {} }
        const array = [1, 2, 3];
        let initial;
        for (let i = 0; i < 80; ++i) initial = drive(array);
        array.length = 1;
        const resized = drive(array);
        let reads = 0;
        const object = { get length() { ++reads; return 7; } };
        const proxy = new Proxy(array, {
            get(target, key, receiver) { ++reads; return 8; }
        });
        [initial, resized, drive('a🦀'), drive(object), drive(proxy), reads].join(',');
        "#,
        "3,1,3,7,8,2",
    );
    assert!(
        stats.entries > stats.exits + 30 && stats.exits > 0,
        "{stats:?}"
    );
}

#[test]
fn native_predicates_keep_number_and_reference_semantics() {
    let stats = differential(
        r#"
        function score(a, b) { return (a ? 2 : 0) + (a === b ? 1 : 0); }
        function drive(a, b) { try { return score(a, b); } finally {} }
        let warm;
        for (let i = 0; i < 80; ++i) warm = drive(1, 1);
        const object = {};
        [warm, drive(0, false), drive(true, true), drive(undefined, null),
         drive(object, object), drive(object, {}), drive(NaN, NaN), drive(-0, 0),
         drive('', ''), drive(0n, 0n)].join(',');
        "#,
        "3,0,3,0,3,2,0,1,1,1",
    );
    assert!(stats.entries > 60, "{stats:?}");
}

#[test]
fn repeated_calls_keep_a_working_bulk_search_until_its_guards_fail() {
    use crate::vm::JitAdmissionState;
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    let backend_id = context
        .with_jit_backend_mut(|backend| {
            backend.optimizing = Tier::for_backend(backend.id(), 8, true);
            backend.id()
        })
        .expect("baseline");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 2,
        loop_backedges: 1,
    });
    let source = r#"
        function find(a, needle) {
            let found = -1;
            for (let i = 0; i < a.length; ++i) {
                if (a[i] === needle) { found = i; break; }
            }
            return found;
        }
        function repeat(a, needle) {
            let sum = 0;
            for (let k = 0; k < 10; ++k) sum += find(a, needle);
            return sum;
        }
        const values = new Array(1024).fill(0);
        values[1019] = 7;
        function drive() { return repeat(values, 7); }
        drive
    "#;
    let script =
        crate::Script::parse(Source::from_bytes(source), None, &mut context).expect("parse");
    let code = script.codeblock(&mut context).expect("code block");
    let find = code.constant_function(code.global_fns[0].function_index as usize);
    let drive = script
        .evaluate(&mut context)
        .expect("program")
        .as_object()
        .expect("driver");
    for _ in 0..80 {
        assert_eq!(
            drive.call(&JsValue::undefined(), &[], &mut context),
            Ok(JsValue::new(10_190))
        );
    }
    assert_eq!(
        find.jit_admission(backend_id),
        JitAdmissionState::ActiveIndexedScan
    );
    assert_eq!(
        find.jit_admission(backend_id + 1),
        JitAdmissionState::Unknown
    );
    // The caller can optimize, but neither its graph nor its loop kernel
    // should inline hundreds of thousands of scalar iterations.
    let stats = context.jit_stats().expect("stats").optimizing;
    assert!(
        stats.compiled > 0 && stats.loop_iterations < 10_000,
        "{stats:?}"
    );

    let change = r#"
        let reads = 0;
        Object.defineProperty(values, 9, { get() { ++reads; return 7; } });
        drive() + reads
    "#;
    assert_eq!(
        context.eval(Source::from_bytes(change)),
        Ok(JsValue::new(100))
    );
    assert_eq!(
        find.jit_admission(backend_id),
        JitAdmissionState::AllowedIndexedLoop
    );
}

#[test]
fn dynamic_strict_equality_compares_numbers_and_references_by_value() {
    let stats = differential(
        r#"
        const object = { valueOf() { throw Error("coercion"); } };
        const symbol = Symbol("x");
        const values = [
            null, undefined, true, false, NaN, -Infinity, Infinity, 0, -0,
            -1, 1, 1.5, -1.5, -2147483648, 2147483647, 2147483648,
            object, {}, object, symbol, Symbol("x"), symbol,
            "abc", "ab" + String.fromCharCode(99), "bc",
            123n, BigInt("123"), -123n
        ];
        function compare(a, b) {
            let score = (a === b ? 1 : 0) + (a !== b ? 2 : 0);
            switch (a) { case b: score += 4; }
            return score;
        }
        function drive(a, b) { try { return compare(a, b); } finally {} }
        let checked = 0;
        for (let i = 0; i < 80; ++i) drive(object, object);
        for (const a of values) {
            for (const b of values) {
                const same = (Object.is(a, b) && !Number.isNaN(a)) ||
                             (Object.is(a, 0) && Object.is(b, -0)) ||
                             (Object.is(a, -0) && Object.is(b, 0));
                if (drive(a, b) !== (same ? 5 : 2)) throw Error("comparison " + checked);
                ++checked;
            }
        }
        String(checked)
        "#,
        "784",
    );
    assert!(stats.entries >= 784, "{stats:?}");
}

#[test]
fn numbers_branch_on_their_truth_value() {
    let stats = differential(
        r#"
        function product(a, b) { return a * b ? "t" : "f"; }
        function either(value) { return value ? "t" : "f"; }
        function drive(value) {
            try { return product(value, 0.5) + either(value); } finally {}
        }
        for (let i = 0; i < 80; ++i) drive(i + 0.25);
        const inputs = [NaN, 0, -0, 1.5, -1.5, Infinity, -Infinity, 1e-300, 1, "", "x"];
        inputs.map(drive).join()
        "#,
        "ff,ff,ff,tt,tt,tt,tt,tt,tt,ff,ft",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn loose_integer_equality_distinguishes_nullish_values_and_coercions() {
    let stats = differential(
        r#"
        function compare(x) {
            return (x == 1 ? 1 : 0) + (0 == x ? 2 : 0) + (x != -1 ? 4 : 0);
        }
        function drive(x) { try { return compare(x); } finally {} }
        for (let i = 0; i < 80; ++i) drive(i % 3);
        const inputs = [null, undefined, -1, 0, 1, -0, 0.5, NaN, Infinity,
                        false, true, '1', 0n, Symbol()];
        const results = inputs.map(drive);
        let calls = 0;
        const coerced = drive({ valueOf() { ++calls; return -1; } });
        [results.join(','), coerced, calls].join('|');
        "#,
        "4,4,0,6,5,6,4,4,4,6,5,5,6,4|0|3",
    );
    assert!(stats.entries > 60, "{stats:?}");
}

#[test]
fn strict_integer_equality_handles_floats_and_non_numbers() {
    let stats = differential(
        r#"
        function compareConst(x) {
            return (x === 0 ? 1 : 0) + (3 === x ? 2 : 0) + (x !== -1 ? 4 : 0);
        }
        function compareDyn(n, x) {
            const k = n | 0;
            return (k === x ? 1 : 0) + (x === k ? 2 : 0) + (x !== k ? 4 : 0);
        }
        function driveConst(x) { try { return compareConst(x); } finally {} }
        function driveDyn(n, x) { try { return compareDyn(n, x); } finally {} }
        for (let i = 0; i < 80; ++i) {
            driveConst(i % 4 - 1);
            driveDyn(i % 4 - 1, i % 4 - 1);
        }
        const noCoerce = { valueOf() { throw Error("coercion"); } };
        const threeFloat = 1.5 + 1.5;
        const negOneFloat = -0.5 - 0.5;
        const inputs = [
            null, undefined, -1, negOneFloat, 0, -0, 3, threeFloat, 1.5,
            NaN, Infinity, -Infinity, false, true, '0', '3', 0n, Symbol(), noCoerce
        ];
        const constRes = inputs.map(driveConst);
        const dynZero = inputs.map((x) => driveDyn(0, x));
        const dynThree = inputs.map((x) => driveDyn(3, x));
        [constRes.join(','), dynZero.join(','), dynThree.join(',')].join('|');
        "#,
        "4,4,0,0,5,5,6,6,4,4,4,4,4,4,4,4,4,4,4|4,4,4,4,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4|4,4,4,4,4,4,3,3,4,4,4,4,4,4,4,4,4,4,4",
    );
    assert!(stats.entries > 120, "{stats:?}");
}

#[test]
fn ordinary_vtable_speculation_recovers_on_exotic_receivers_and_proxies() {
    let stats = differential(
        r#"
        function Box(v) { this.v = v; }
        Box.prototype.getV = function () { return this.v; };
        function readProp(o) { return o.v; }
        function callMethod(o) { return o.getV(); }
        function maskCheck(s) {
            let x = s | 0;
            return ((x & 4) != 0 ? 1 : 0) + ((x & 2) !== 0 ? 2 : 0);
        }
        function drive(o, s) {
            try { return readProp(o) + callMethod(o) + maskCheck(s); } finally {}
        }
        const b = new Box(10);
        let warm = 0;
        for (let i = 0; i < 80; ++i) warm = drive(b, i);
        // Now pass an exotic Array, a Function, and a Proxy through the same sites.
        const arr = [1, 2];
        arr.v = 20;
        arr.getV = function () { return this.v + this.length; };
        const fn = function () {};
        fn.v = 30;
        fn.getV = function () { return this.v + 1; };
        const proxy = new Proxy(b, {
            get(target, prop, recv) {
                if (prop === "v") return 40;
                if (prop === "getV") return () => 41;
                return Reflect.get(target, prop, recv);
            }
        });
        let arrSum = 0, fnSum = 0, proxySum = 0;
        for (let i = 0; i < 40; ++i) {
            arrSum += drive(arr, 4);
            fnSum += drive(fn, 2);
            proxySum += drive(proxy, 6);
        }
        [warm, arrSum, fnSum, proxySum].join("|");
        "#,
        "23|1720|2520|3360",
    );
    assert!(stats.entries > 80, "{stats:?}");
}

#[test]
fn ordinary_and_exotic_shapes_stay_disjoint_under_proven_by_shape_guards() {
    let stats = differential(
        r#"
        function mkArgs(a, b) { return arguments; }
        function readLen(o) { return o.length; }
        function writeLen(o, v) { o.length = v; return o.length; }
        function drive(o, v) {
            try { return readLen(o) + writeLen(o, v); } finally {}
        }
        // Ordinary object with Array.prototype and an own "length" property.
        const fakeArr = Object.create(Array.prototype);
        Object.defineProperty(fakeArr, "length", {
            value: 3, writable: true, enumerable: false, configurable: false,
        });
        let sum = 0;
        for (let i = 0; i < 80; ++i) {
            sum += drive(fakeArr, 3);
        }
        // Now pass a real Array (exotic length setter truncates elements!) and mapped arguments.
        const realArr = [10, 20, 30, 40];
        const r1 = drive(realArr, 2);
        const args = mkArgs(7, 8, 9);
        const r2 = drive(args, 5);
        // Also pass a Proxy whose prototype matches an ordinary constructor's prototype.
        function Cell(x) { this.x = x; }
        Cell.prototype.getX = function () { return this.x; };
        function getCellX(c) { return c.getX() + c.x; }
        const cell = new Cell(11);
        let cSum = 0;
        for (let i = 0; i < 80; ++i) cSum += getCellX(cell);
        const p = new Proxy(cell, {
            get(t, k, r) {
                if (k === "x") return 100;
                return Reflect.get(t, k, r);
            }
        });
        Object.setPrototypeOf(p, Cell.prototype);
        const pRes = getCellX(p);
        [sum, r1, realArr.length, String(realArr[2]), r2, args.length, cSum, pRes].join("|");
        "#,
        "480|6|2|undefined|8|5|1760|200",
    );
    assert!(stats.entries > 80, "{stats:?}");
}

#[test]
fn ordinary_named_reads_shapes_and_clean_env_gen_invalidation_match_interpreter() {
    let stats = differential(
        r#"
        function readThenTruncate(a, n) {
            const before = a.length;
            a.length = n;
            return before * 10 + a.length;
        }
        function callFnMethod(f) { return f.tag + f.length; }
        function f1(a, b) { return a + b; }
        function f2(a, b) { return a - b; }
        f1.tag = 10;
        f2.tag = 20;
        let acc = 0;
        for (let i = 0; i < 80; ++i) {
            const arr = [1, 2, 3];
            acc += readThenTruncate(arr, 1) + arr.length + (arr[2] === undefined ? 1 : 0);
            acc += callFnMethod(i & 1 ? f1 : f2);
        }
        const strObj = new String("abcd");
        const strRes = readThenTruncate(strObj, 1);

        var g = 5;
        function makeReader(k) {
            return function () { return g + k; };
        }
        let envSum = 0;
        for (let i = 0; i < 80; ++i) {
            const r = makeReader(i & 3);
            envSum += r();
        }
        let withRes = 0;
        with ({ g: 100 }) {
            const wr = function () { return g + 7; };
            withRes = wr();
        }
        function evalShadow(flag) {
            var local = 1;
            const read = () => g + local;
            let s = 0;
            for (let i = 0; i < 80; ++i) s += read();
            if (flag) eval("var g = 50;");
            return s + read();
        }
        const evRes = evalShadow(true);
        [acc, strRes, envSum, withRes, evRes].join("|");
        "#,
        "4000|44|520|107|531",
    );
    assert!(stats.entries > 80, "{stats:?}");
}

#[test]
fn fused_equality_branches_and_staged_primitive_constructors_match_interpreter() {
    let stats = differential(
        r#"
        function Vec3(x, y, z) {
            this.x = x;
            this.y = y;
            this.z = z;
        }
        function makeVec(a, b, c) {
            return new Vec3(a + 1, b * 2, c - 0.5);
        }
        function classify(v, target) {
            let acc = 0;
            if (v != null) acc += 1;
            if (v == null) acc += 100;
            if (v == 2) acc += 2;
            if (v != 2) acc += 4;
            if (v === 2) acc += 8;
            if (v !== 2) acc += 16;
            switch (v) {
                case 0: acc += 32; break;
                case 2: acc += 64; break;
                default: acc += 128; break;
            }
            if (v == target) acc += 256;
            return acc;
        }
        function run(x, y, z) {
            const v = makeVec(x, y, z);
            return v.x + v.y + v.z;
        }
        let sum = 0;
        for (let i = 0; i < 60; ++i) {
            sum += run(i, i + 0.25, i + 1);
        }
        const inputs = [0, -0, 2, 2.0, 2.5, NaN, null, undefined, "2", true, false, {}];
        const results = [];
        for (let iter = 0; iter < 50; ++iter) {
            let row = 0;
            for (let i = 0; i < inputs.length; ++i) {
                row += classify(inputs[i], 2);
            }
            if (iter === 49) results.push(row);
        }
        [Math.round(sum * 10), results[0]].join("|");
        "#,
        "72000|2412",
    );
    assert!(stats.entries > 40, "{stats:?}");
}

#[test]
fn loop_preguards_hoist_untouched_globals_and_methods_when_another_global_is_written() {
    let stats = differential(
        r#"
        var counter = 0;
        var SCALE = 3;
        function Item(v) { this.v = v; }
        Item.prototype.step = function (k) { return this.v * SCALE + k; };
        function runLoop(item, n) {
            let sum = 0;
            for (let i = 0; i < n; ++i) {
                counter = counter + 1;
                sum += item.step(counter);
            }
            return sum;
        }
        const item = new Item(5);
        let warm = 0;
        for (let i = 0; i < 60; ++i) {
            counter = 0;
            warm = runLoop(item, 10);
        }
        SCALE = 4;
        counter = 0;
        const afterGlobal = runLoop(item, 10);
        Item.prototype.step = function (k) { return this.v + k; };
        counter = 0;
        const afterMethod = runLoop(item, 10);
        [warm, afterGlobal, afterMethod, counter].join("|");
        "#,
        "205|255|105|10",
    );
    assert!(stats.entries > 50, "{stats:?}");
}

#[test]
fn loose_word_equality_leaves_coercions_to_the_interpreter() {
    let stats = differential(
        r#"
        function equal(a, b) { return a == b; }
        function drive(a, b) { try { return equal(a, b); } finally {} }
        let warm;
        for (let i = 0; i < 80; ++i) warm = drive(2, 2);
        let effects = 0;
        const object = { valueOf() { ++effects; return 1; } };
        [warm, drive(null, undefined), drive(object, object), drive(NaN, NaN),
         drive(true, 1), drive(object, 1), effects].join(',');
        "#,
        "true,true,true,false,true,true,1",
    );
    assert!(stats.entries > 60 && stats.exits > 0, "{stats:?}");
}

#[test]
fn unsupported_branch_resumes_with_the_pending_input_and_prior_store() {
    let stats = differential(
        r#"
        function choose(state, flag, value) {
            const pending = state.base + value;
            state.stores = state.stores + 1;
            if (flag) throw 'exit-' + pending;
            return pending;
        }
        function drive(state, flag, value) {
            try { return choose(state, flag, value); }
            catch (error) { return error; }
        }
        const state = { base: 3, stores: 0 };
        let result;
        for (let i = 0; i < 80; ++i) result = drive(state, false, 7);
        [result, drive(state, true, 9), state.stores].join(',');
        "#,
        "10,exit-12,81",
    );
    assert!(
        stats.entries > stats.exits + 30 && stats.exits > 0,
        "{stats:?}"
    );
}

#[test]
fn large_numeric_body_keeps_fractional_values_and_deopts_before_coercion() {
    let updates = "value = value + 0.25;".repeat(64);
    let source = format!(
        r#"
        function calculate(input, state) {{
            var value = 0.5;
            {updates}
            state.writes = state.writes + 1;
            if (input < value) return -((input * 2.5 - value) / 2.0);
            return input > value ? input : 0;
        }}
        function drive(input, state) {{ try {{ return calculate(input, state); }} finally {{}} }}
        const state = {{ writes: 0 }};
        for (let i = 0; i < 60; ++i) drive(1.5, state);
        const fraction = drive(1.25, state);
        const unordered = drive(NaN, state);
        let calls = 0;
        const coerced = drive({{ valueOf() {{ ++calls; return 2.5; }} }}, state);
        [fraction, unordered, coerced, calls, state.writes].join(',');
        "#,
    );
    let stats = differential(&source, "6.6875,0,5.125,2,63");
    assert!(
        stats.entries > stats.exits + 30 && stats.exits > 0,
        "{stats:?}"
    );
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
fn unproductive_optimized_entry_does_not_recompile() {
    let stats = differential(
        r#"
        function guarded(value) { return value ^ 5; }
        function run(value) { try { return guarded(value); } finally {} }
        let result = 0;
        for (let i = 0; i < 120; ++i) result += run("7");
        String(result);
        "#,
        "240",
    );
    assert_eq!(stats.compiled, 1, "{stats:?}");
    assert_eq!(stats.exits, 8, "{stats:?}");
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

#[test]
fn optimized_direct_callee_adapts_to_three_execution_phases() {
    let body = "value += 1;".repeat(12);
    let source = format!(
        r#"
        function first(value) {{ return value + 1; }}
        function second(value) {{ return value + 2; }}
        function third(value) {{ return value + 3; }}
        first(0); second(0); third(0);
        const fns = [first, second, third];
        function select(phase, value) {{
            {body}
            if (phase === 0) return fns[0](value);
            if (phase === 1) return fns[1](value);
            return fns[2](value);
        }}
        function warm(value) {{ try {{ return select(0, value); }} finally {{}} }}
        function parent(phase, value) {{ return select(phase, value) + 1; }}
        function drive(phase, value) {{ try {{ return parent(phase, value); }} finally {{}} }}
        for (let i = 0; i < 80; ++i) warm(i);
        let a, b, c;
        for (let i = 0; i < 80; ++i) a = drive(0, i);
        for (let i = 0; i < 80; ++i) b = drive(1, i);
        for (let i = 0; i < 80; ++i) c = drive(2, i);
        [a, b, c].join(',');
        "#,
    );
    let stats = differential(&source, "93,94,95");
    assert!(
        stats.direct > 180 && (2..8).contains(&stats.boundaries),
        "{stats:?}"
    );
}

/// Entries of the optimizing tier do not keep a Realm alive once nothing references it.
#[test]
fn optimized_code_does_not_keep_a_realm_alive() {
    use crate::tests::realm_free::{HOT_SCRIPT, REALMS, counted_realm, live_realms, run_in};

    REALMS.set((0, 0));
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    for _ in 0..3 {
        let realm = counted_realm(&mut context);
        let previous = context.enter_realm(realm.clone());
        context
            .with_jit_backend_mut(|backend| backend.optimizing = Tier::new(8, true))
            .expect("baseline");
        context.enter_realm(previous);
        run_in(&mut context, &realm, HOT_SCRIPT).expect("run the script");
    }
    let stats = context.jit_stats().expect("JIT counters").optimizing;
    assert!(stats.compiled > 0, "the optimizing tier compiled nothing");
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
}

#[test]
fn boxed_arithmetic_checks_each_operand_before_conversion() {
    let stats = differential(
        r#"
        function add(a, b) { return a + b; }
        function sub(a, b) { return a - b; }
        function mul(a, b) { return a * b; }
        function div(a, b) { return a / b; }
        function less(a, b) { return a < b; }
        // Keep the reference operations in the interpreter.
        function check(a, b) {
            try {
                if (!Object.is(add(a, b), a + b) || !Object.is(sub(a, b), a - b) ||
                    !Object.is(mul(a, b), a * b) || !Object.is(div(a, b), a / b) ||
                    less(a, b) !== (a < b)) throw Error("mismatch");
            } finally {}
        }
        for (let i = 0; i < 64; ++i) check(i, 2);
        const values = [0, -0, -1, 3, -1.5, 2.25, NaN, Infinity, -Infinity,
                        ~2147483647, 2147483647, 2147483648, Number.MIN_VALUE];
        for (const a of values) for (const b of values) check(a, b);
        for (const other of [false, true, null, undefined, "42", {valueOf() { return 9; }}]) {
            check(other, 2);
            check(-0.5, other);
        }
        "ok"
        "#,
        "ok",
    );
    assert!(stats.entries >= 5 * 13 * 13, "{stats:?}");
}

#[test]
fn integer_products_with_constants_preserve_signed_zero_and_overflow() {
    let stats = differential(
        r#"
        function right(x) { return x * 3; }
        function left(x) { return 3 * x; }
        function negative(x) { return x * (-3); }
        function zero(x) { return 0 * x; }
        function square(x) { return x * x; }
        function check(x) {
            try {
                if (!Object.is(right(x), x * 3) || !Object.is(left(x), 3 * x) ||
                    !Object.is(negative(x), x * (-3)) || !Object.is(zero(x), 0 * x) ||
                    !Object.is(square(x), x * x)) throw Error("product");
            } finally {}
        }
        for (let i = 0; i < 64; ++i) check(i);
        for (const x of [~2147483647, -9, -1, 0, 1, 9, 2147483647]) check(x | 0);
        check(-0);
        check(-1.5);
        check(Infinity);
        check(NaN);
        "ok"
        "#,
        "ok",
    );
    assert!(stats.compiled >= 5 && stats.entries >= 250, "{stats:?}");
}

#[test]
fn int32_arithmetic_keeps_negative_zero_and_overflow() {
    // Every operand goes through `| 0`, so the values are int32 and not the
    // doubles that a negative literal can produce.
    let stats = differential(
        r#"
        function div(a, b) { return a / b; }
        function rem(a, b) { return a % b; }
        function mul(a, b) { return a * b; }
        function neg(a, b) { return -a; }
        function drive(f, a, b) { try { return f(a | 0, b | 0); } finally {} }
        function show(v) { return Object.is(v, -0) ? "-0" : String(v); }
        const MIN = ~2147483647;
        let warm = 0;
        for (let i = 0; i < 80; ++i) {
            warm += drive(div, 12, 4) + drive(rem, 7, 4) + drive(mul, 3, 4) + drive(neg, 3, 0);
        }
        function sweep(f, pairs) { return pairs.map(([a, b]) => show(drive(f, a, b))).join(","); }
        const results = [warm];
        for (let round = 0; round < 2; ++round) {
            results.push(
                sweep(div, [[12, 4], [0, -1], [0, -5], [0, MIN], [0, 5], [MIN, -1], [MIN, 2],
                    [MIN, 1], [6, -3], [7, 2], [5, 0], [-5, 0], [0, 0], [1, 3], [-7, 2]]),
                sweep(rem, [[MIN, -1], [-6, 3], [6, 3], [5, 0], [-7, 2], [0, -3], [7, -2]]),
                sweep(mul, [[0, -5], [-5, 0], [3, 4], [MIN, -1], [65536, 65536], [0, 5]]),
                sweep(neg, [[0, 0], [MIN, 0], [5, 0], [-5, 0]]));
        }
        results.join("|");
        "#,
        "1200|3,-0,-0,-0,0,2147483648,-1073741824,-2147483648,-2,3.5,Infinity,-Infinity,NaN,0.3333333333333333,-3.5|-0,-0,0,NaN,-1,0,1|-0,-0,12,2147483648,4294967296,0|-0,2147483648,-5,5|3,-0,-0,-0,0,2147483648,-1073741824,-2147483648,-2,3.5,Infinity,-Infinity,NaN,0.3333333333333333,-3.5|-0,-0,0,NaN,-1,0,1|-0,-0,12,2147483648,4294967296,0|-0,2147483648,-5,5",
    );
    assert!(stats.entries > 60 && stats.compiled >= 3, "{stats:?}");
}

mod captured_bindings {
    use super::differential;

    #[test]
    fn optimized_code_reads_bindings_of_captured_scopes() {
        const SOURCE: &str = r#"
            const make = (seed) => {
                let state = { value: seed };
                let bias = 3;
                const label = 'ab';
                function read(step) { return state.value + bias + step + label.length; }
                function setBias(next) { bias = next; }
                function swap(next) { state = next; }
                return [read, setBias, swap];
            };
            const [read, setBias, swap] = make(10);
            let total = 0;
            for (let i = 0; i < 400; ++i) total += read(i);
            const first = total;
            setBias(100);
            for (let i = 0; i < 4; ++i) total += read(i);
            swap({ value: 1000 });
            total += read(0);
            swap({ get value() { return 7; } });
            total += read(0);
            const [other] = make(20);
            for (let i = 0; i < 400; ++i) total += other(i) - read(i);
            [first, total].join(';');
        "#;
        // The closure `read` reaches `state`, `bias` and `label` through the
        // environment that `make` created. Every call must see the current
        // value, including a getter that a later object brings in.
        let stats = differential(SOURCE, "85800;53865");
        // A version that left at the first captured read would retire after
        // eight exits, so the entries and captured loads show that the reads
        // stayed in the tier until the final loop alternates 50% getter exits
        // on the shared CodeBlock artifact.
        assert!(
            stats.entries >= 400 && stats.captured_loads >= 1000,
            "{stats:?}"
        );
    }

    #[test]
    fn each_closure_of_a_factory_reads_its_own_captured_binding() {
        const SOURCE: &str = r#"
            function factory(seed) {
                let value = seed;
                function read() { return value; }
                function write(next) { value = next; }
                return [read, write];
            }
            const pairs = [];
            for (let i = 0; i < 20; i++) pairs.push(factory(i * 10));
            let sum = 0;
            for (let round = 0; round < 60; ++round) {
                for (const [read, write] of pairs) { sum += read(); write(round); }
            }
            String(sum);
        "#;
        // Each closure has its own environment, so the address of the binding
        // that optimized code reads differs between the closures.
        let stats = differential(SOURCE, "36120");
        assert!(stats.entries >= 600, "{stats:?}");
        assert!(stats.captured_loads >= 600, "{stats:?}");
    }

    /// The optimizing tier compiles a closure only when no function around it
    /// can `eval`, because a scope with a direct `eval` gives every function in
    /// it a function scope of its own. So no program can resize the
    /// environment of such a closure. This test resizes it from Rust, as an
    /// `eval` in a function that the analysis missed would.
    #[test]
    fn a_resized_environment_does_not_leave_a_stale_address() {
        use super::{Context, JitThresholds, JsValue, Source, Tier};
        use crate::{builtins::function::OrdinaryFunction, js_string};

        let mut context = Context::builder().jit(true).build().expect("JIT context");
        context.set_jit_thresholds(JitThresholds {
            function_entries: 1,
            loop_backedges: 1,
        });
        context
            .with_jit_backend_mut(|backend| backend.optimizing = Tier::new(8, true))
            .expect("baseline");
        context
            .eval(Source::from_bytes(
                r#"
                function make(a) {
                    let reader;
                    { let b = 10; reader = function () { return a + b; }; }
                    return [reader, function (value) { a = value; }];
                }
                var pair = make(1);
                var read = pair[0], write = pair[1];
                function readAll(count) {
                    var sum = 0;
                    for (var i = 0; i < count; ++i) sum += read();
                    return sum;
                }
                // Warm direct reads before the loop kernel can hoist them.
                for (var i = 0; i < 32; ++i) read();
                readAll(400);
                "#,
            ))
            .expect("warm the closure");
        let before = context.jit_stats().expect("stats").optimizing;
        assert!(
            before.captured_loads > 0,
            "the reads must use a fixed address: {before:?}"
        );

        assert!(before.loop_entries > 0, "{before:?}");

        // Grow the environment that holds `a`, the way a sloppy `eval` does:
        // poison it, add bindings to its scope, and extend its bindings.
        let read = context
            .global_object()
            .get(js_string!("read"), &mut context)
            .expect("read")
            .as_object()
            .expect("a function");
        let (environment, scope) = read
            .downcast_ref::<OrdinaryFunction>()
            .expect("an ordinary function")
            .environments
            .outer_function_environment()
            .expect("the closure's function environment");
        environment.poison();
        for index in 0..4096 {
            drop(scope.create_mutable_binding(js_string!(format!("added{index}")), true));
        }
        environment.extend_from_compile();

        let result = context
            .eval(Source::from_bytes(
                "write(500); [read(), readAll(20)].join()",
            ))
            .expect("read after the resize");
        let after = context.jit_stats().expect("stats").optimizing;
        // Optimized code was entered after the resize, and the guard sent it
        // to the interpreter, which reads the current value of `a`.
        assert!(after.entries > before.entries, "{before:?} {after:?}");
        assert_eq!(result, JsValue::from(js_string!("510,10200")), "{after:?}");
    }

    #[test]
    fn optimized_code_leaves_for_uninitialized_and_poisoned_captured_bindings() {
        const SOURCE: &str = r#"
            function early() {
                function peek() { return later; }
                const seen = [];
                for (let i = 0; i < 300; ++i) {
                    try { seen.push(peek()); } catch (error) { seen.push(error.name); }
                }
                let later = 7;
                for (let i = 0; i < 300; ++i) seen.push(peek());
                return seen.filter((value, index) => index === 0 || value !== seen[index - 1]).join(',');
            }
            function poisoned() {
                let x = 1;
                function read() { return x; }
                let sum = 0;
                for (let i = 0; i < 300; ++i) sum += read();
                eval('var extra = 1');
                for (let i = 0; i < 300; ++i) sum += read();
                return sum;
            }
            [early(), poisoned()].join(';');
        "#;
        differential(SOURCE, "ReferenceError,7;600");
    }
}

#[test]
fn a_loop_longer_than_the_root_areas_stays_in_optimized_code() {
    const SOURCE: &str = r#"
        function build() {
            const box = { n: 1 };
            const other = { m: 2 };
            function spin(count) {
                let sum = 0;
                for (let i = 0; i < count; ++i) { sum += box.n + other.m; box.n = i & 7; }
                return sum;
            }
            return spin;
        }
        const spin = build();
        let total = 0;
        for (let round = 0; round < 40; ++round) total += spin(600);
        String(total);
    "#;
    // Each iteration borrows two objects. Without reclaiming at the loop
    // latch, the first call would fill the area and leave.
    let stats = differential(SOURCE, "131994");
    assert!(stats.entries >= 30, "{stats:?}");
    assert_eq!(stats.exits, 0, "{stats:?}");
}

#[test]
fn optimized_code_computes_typeof_and_loads_string_literals() {
    const SOURCE: &str = r#"
        function make() {
            const values = [1, 'a', null, {}, undefined, true, function () {}, 1n, Symbol('s'), -0, NaN, 'str', new Proxy(function () {}, {}), [], 2.5, 0n];
            function classify(i) {
                const v = values[i & 15];
                if (typeof v === 'object') return 1;
                if (typeof v === 'function') return 2;
                if (typeof v === 'string') return 3;
                if (typeof v === 'number') return 4;
                if (typeof v === 'bigint') return 5;
                if (typeof v === 'symbol') return 6;
                if (typeof v === 'boolean') return 7;
                return 8;
            }
            return classify;
        }
        const classify = make();
        let sum = 0;
        for (let i = 0; i < 3000; ++i) sum += classify(i) * (i % 7 + 1);
        function words(v) { return typeof v + '/' + typeof typeof v; }
        String(sum) + ';' + words(1) + ',' + words(null) + ',' + words(() => 1) + ',' + words(undefined);
    "#;
    // `typeof` and the string literals that it is compared with used to end
    // the optimized version at the first call.
    let stats = differential(
        SOURCE,
        "44952;number/string,object/string,function/string,undefined/string",
    );
    assert!(stats.entries >= 2_000, "{stats:?}");
}

#[test]
fn optimized_code_computes_int32_remainders_and_leaves_for_the_rest() {
    const SOURCE: &str = r#"
function make() {
    const lefts = [0, 1, -1, 7, -7, 2147483647, -2147483648, 10, -10, 5.5, NaN, Infinity, 100];
    const rights = [1, 2, 3, -1, -3, 0, 2147483647, -2147483648, 4, 0.5, Infinity, 7, 5];
    function mod(i) {
        const a = lefts[i % 13];
        const b = rights[(i >> 2) % 13];
        return a % b;
    }
    return mod;
}
const mod = make();
const seen = [];
for (let i = 0; i < 1500; ++i) {
    const r = mod(i);
    if (i < 169 * 3) seen.push(Object.is(r, -0) ? '-0' : String(r));
}
function plain(i) { return (i * 7 + 3) % 13; }
function negative(i) { return (-(i & 7) - 1) % 9; }
let plainTotal = 0;
for (let i = 0; i < 2000; ++i) plainTotal += plain(i) + negative(i) * 3;
plainTotal + '#' + seen.join(',').length + ':' + seen.slice(0, 40).join(',') + '|' + seen.slice(300, 340).join(',');
    "#;
    // Negative dividends, a zero divisor, `-0`, the smallest int32, doubles
    // and `NaN` give the same results as in the interpreter. The ones that
    // give `-0` or `NaN` leave optimized code, and the plain and the negative
    // remainder stay in it.
    let stats = differential(
        SOURCE,
        "-14999#1543:0,0,-0,0,-1,1,-0,0,-1,2.5,NaN,NaN,0,0,0,-0,1,-1,1,-2,NaN,NaN,NaN,NaN,NaN,100,0,1,-1,7,-7,2147483647,-0,2,-2,1.5,NaN,NaN,0,0|1,-1,7,-7,1,-2,3,-3,0.5,NaN,NaN,0,0,0,-0,0,-1,1,-0,0,-1,2.5,NaN,NaN,0,0,0,-0,1,-1,1,-2,NaN,NaN,NaN,NaN,NaN,100,0,1",
    );
    assert!(stats.entries >= 1_000, "{stats:?}");
}

#[test]
fn optimized_code_replaces_calls_of_small_math_functions() {
    const SOURCE: &str = r#"
const inputs = [0, -0, 1, -1, 0.5, -0.5, 2.5, -2.5, 1e10, -1e10, 2147483647, -2147483648, NaN, Infinity, -Infinity, 16];
let valueOfCalls = 0;
const odd = { valueOf() { ++valueOfCalls; return 9; } };
function show(value) { return Object.is(value, -0) ? '-0' : String(value); }
function compute(i, y) {
    const x = inputs[i & 15];
    return Math.sqrt(x) + '|' + Math.floor(x) + '|' + Math.ceil(x) + '|' + Math.trunc(x) + '|' + Math.abs(x)
        + '|' + Math.min(x, y) + '|' + Math.max(x, y);
}
function signs(i) {
    const x = inputs[i & 15];
    return show(Math.floor(x)) + show(Math.ceil(x)) + show(Math.trunc(x)) + show(Math.abs(x)) + show(Math.min(x, -0)) + show(Math.max(x, 0));
}
function index(i, table) { return table[Math.floor(i / 4) & 7]; }
const table = [10, 20, 30, 40, 50, 60, 70, 80];
const out = [];
let total = 0;
for (let i = 0; i < 600; ++i) {
    const y = inputs[(i >> 4) & 15];
    const text = compute(i, y);
    if (i < 64) out.push(text);
    out.push(signs(i).length);
    total += index(i, table);
}
out.push(compute(0, odd), valueOfCalls);
const saved = Math.sqrt;
Math.sqrt = Math.abs;
out.push(compute(3, 4));
Math.sqrt = function (x) { return 'mine' + x; };
out.push(compute(3, 4));
Math.sqrt = saved;
out.push(compute(2, 4), compute(3, '7'), compute(4, undefined), compute(5, null), total);
const text = out.join('\n');
let hash = 0;
for (let i = 0; i < text.length; ++i) hash = (Math.imul(hash, 31) + text.charCodeAt(i)) | 0;
String(hash) + ':' + out.length;
    "#;
    // Every input kind that the built-ins treat specially: `-0`, `NaN`, the
    // infinities, the edges of int32, strings, objects whose `valueOf` runs
    // once, and a replaced `Math.sqrt`. The guard on the function word sends
    // each of them to the interpreter before the call has an effect.
    let stats = differential(SOURCE, "1321590256:673");
    assert!(stats.entries >= 500, "{stats:?}");
}

#[test]
fn a_loop_that_constructs_objects_stays_in_baseline_code() {
    const SOURCE: &str = r#"
        function make() {
            function P(x) {
                try {
                    this.x = x;
                } catch (e) {}
            }
            function run(n) {
                let s = 0;
                for (let i = 0; i < n; ++i) s += new P(i).x;
                return s;
            }
            return run;
        }
        const run = make();
        let total = 0;
        for (let round = 0; round < 40; ++round) total += run(10);
        String(total);
    "#;
    // An unresolved/impure `new` in optimized code rebuilds the caller's frame,
    // which costs more than the baseline code does for the same construction.
    let stats = differential(SOURCE, "1800");
    assert_eq!(stats.compiled, 0, "{stats:?}");
}

#[test]
fn optimized_loads_serve_a_site_that_read_four_layouts() {
    const SOURCE: &str = r#"
function make() {
    const shapes = [{ x: 1 }, { a: 1, x: 2 }, { b: 1, c: 1, x: 3 }, { d: 1, e: 1, f: 1, x: 4 }];
    function read(i) { return shapes[i & 3].x; }
    return [read, shapes];
}
const [read, shapes] = make();
let total = 0;
for (let i = 0; i < 3000; ++i) total += read(i);
const log = [total];
delete shapes[1].x;
Object.setPrototypeOf(shapes[1], { x: 100 });
log.push(read(1));
Object.defineProperty(shapes[2], 'x', { get() { return 7; } });
log.push(read(2));
shapes[3] = { z: 1, x: 9, y: 1 };
log.push(read(3));
shapes[0] = { get x() { return 'getter'; } };
log.push(read(0));
shapes[1] = Object.create({ x: 'inherited' });
log.push(read(1));
shapes[2] = new Proxy({ x: 'proxy' }, {});
log.push(read(2));
shapes[3] = 'text';
log.push(read(3));
let later = 0;
for (let i = 0; i < 3000; ++i) later += typeof read(i) === 'string' ? 1 : 0;
log.push(later);
log.join(',');
    "#;
    // The site reads an own property from four layouts. Later the property
    // disappears, becomes a getter, moves to a prototype, or belongs to a
    // proxy or a string.
    let stats = differential(SOURCE, "7500,100,7,9,getter,inherited,proxy,,2250");
    assert!(stats.entries >= 2_000, "{stats:?}");
    assert!(stats.own_layout_loads >= 1_000, "{stats:?}");
}

mod eval_scopes {
    use super::{Context, JitThresholds, Tier};
    use crate::tests::eval_scopes::{cases, run};

    fn assert_every_case(optimizing: bool) {
        for (name, program, expected) in cases() {
            let mut context = Context::builder().jit(true).build().expect("JIT context");
            context.set_jit_thresholds(JitThresholds {
                function_entries: 1,
                loop_backedges: 1,
            });
            if optimizing {
                context
                    .with_jit_backend_mut(|backend| {
                        backend.optimizing = Tier::new(2, false);
                    })
                    .expect("baseline");
            }
            assert_eq!(run(&mut context, &program), expected, "{name}");
        }
    }

    #[test]
    fn closures_see_variables_that_an_eval_declares_in_the_baseline_tier() {
        assert_every_case(false);
    }

    #[test]
    fn closures_see_variables_that_an_eval_declares_in_the_optimizing_tier() {
        assert_every_case(true);
    }
}

#[test]
fn many_closures_of_one_codeblock_share_one_compiled_artifact() {
    const SOURCE: &str = r#"
        function makeAdder(bias) {
            let extra = bias * 2;
            return function add(x) { return x + bias + extra; };
        }
        function callIt(fn, x) { return fn(x) + 1; }
        function drive(fn, x) { try { return callIt(fn, x); } finally {} }
        const closures = [];
        for (let i = 0; i < 160; ++i) closures.push(makeAdder(i));
        let sum = 0;
        for (let round = 0; round < 3; ++round) {
            for (let i = 0; i < closures.length; ++i) {
                sum += drive(closures[i], i);
            }
        }
        String(sum);
    "#;
    let stats = differential(SOURCE, "153120");
    assert!(stats.compiled <= 4, "{stats:?}");
    assert!(stats.entries >= 400, "{stats:?}");
    assert!(stats.inlined > 300 || stats.direct > 300, "{stats:?}");
}

#[test]
fn deopt_and_boundary_preserve_live_callee_closure_identity() {
    const SOURCE: &str = r#"
        function make(tag, multiplier) {
            return function worker(x, trigger) {
                let base = x * multiplier;
                if (trigger) {
                    throw new Error(tag + ':' + base);
                }
                return base + multiplier;
            };
        }
        function relay(fn, x, trigger) { return fn(x, trigger); }
        function drive(fn, x, trigger) {
            try { return relay(fn, x, trigger); }
            catch (e) { return e.message; }
        }
        const a = make('alpha', 3);
        const b = make('beta', 7);
        let warm = 0;
        for (let i = 0; i < 80; ++i) warm += drive(a, 2, false);
        const fromB = drive(b, 5, false);
        const errA = drive(a, 4, true);
        const errB = drive(b, 4, true);
        [warm, fromB, errA, errB].join('|');
    "#;
    let stats = differential(SOURCE, "720|42|alpha:12|beta:28");
    assert!(stats.entries >= 60 && stats.exits >= 2, "{stats:?}");
}

#[test]
fn instance_of_fast_path_handles_ordinary_builtin_deep_chain_and_polymorphic_ctors() {
    const SOURCE: &str = r#"
        function Base() {}
        function Mid() {}
        Mid.prototype = Object.create(Base.prototype);
        function Leaf() {}
        Leaf.prototype = Object.create(Mid.prototype);
        function Other() {}

        function checkPair(x) { return x instanceof Base; }
        function checkVec(x) { return x instanceof Array; }
        function checkPoly(x, ctor) { return x instanceof ctor; }

        const b = new Base();
        const l = new Leaf();
        const o = new Other();
        const a = [1, 2, 3];

        let hits = 0;
        for (let i = 0; i < 60; ++i) {
            if (checkPair(b)) ++hits;
            if (checkPair(l)) ++hits;
            if (checkPair(o)) hits += 1000;
            if (checkPair(42)) hits += 1000;
            if (checkPair(null)) hits += 1000;
            if (checkVec(a)) ++hits;
            if (checkVec(o)) hits += 1000;
            if (checkVec('abc')) hits += 1000;
            if (checkPoly(i % 2 === 0 ? l : a, i % 2 === 0 ? Base : Array)) ++hits;
        }
        Base.prototype = {};
        const afterMut = checkPair(b) ? 1 : 0;
        const afterNew = checkPair(new Base()) ? 1 : 0;
        [hits, afterMut, afterNew].join('|');
    "#;
    let stats = differential(SOURCE, "240|0|1");
    // `Base.prototype = {}` invalidates the epoch-verified `ConstDep::InstanceOf` once.
    assert!(stats.entries >= 100 && stats.exits <= 1, "{stats:?}");
}

#[test]
fn epoch_instanceof_invalidation_and_recompilation() {
    const SOURCE: &str = r#"
        function Pair(a, b) {
            this.car = a;
            this.cdr = b;
        }
        function Sym(name) {
            this.name = name;
        }
        function SubPair(a, b) {
            this.car = a;
            this.cdr = b;
        }
        SubPair.prototype = Object.create(Pair.prototype);

        function inspect(x) {
            if (x instanceof Pair) {
                return x.car + x.cdr;
            }
            return -1;
        }

        const p = new Pair(3, 4);
        const sp = new SubPair(5, 6);
        const s = new Sym('x');
        let sum = 0;
        for (let i = 0; i < 60; ++i) {
            sum += inspect(p);
            sum += inspect(sp);
            sum += inspect(s);
            sum += inspect(null);
            sum += inspect(42);
        }

        // 1) Mutate `Sym.prototype`'s prototype chain to inherit from `Pair.prototype`:
        //    must invalidate `lhs_miss_chain_valid_ptr` inside `ConstDep::InstanceOf`.
        Object.setPrototypeOf(Sym.prototype, Pair.prototype);
        s.car = 10;
        s.cdr = 20;
        let afterChain = 0;
        for (let i = 0; i < 40; ++i) {
            afterChain += inspect(s);
        }

        // 2) Mutate `Pair.prototype` to a fresh object:
        //    must invalidate `expected_proto_bits` inside `ConstDep::InstanceOf`.
        const oldP = p;
        Pair.prototype = {};
        const newP = new Pair(100, 200);
        let afterProto = 0;
        for (let i = 0; i < 40; ++i) {
            afterProto += inspect(oldP) + inspect(newP);
        }

        // 3) Define custom `Symbol.hasInstance` on `Pair`:
        //    must invalidate `rhs_shape` inside `ConstDep::InstanceOf`.
        Object.defineProperty(Pair, Symbol.hasInstance, {
            value(v) { return v === 999; }
        });
        const customHit = inspect(999);
        const customMiss = inspect(newP);

        [sum, afterChain, afterProto, customHit, customMiss].join('|');
    "#;
    let stats = differential(SOURCE, "900|1200|11960|NaN|-1");
    assert!(stats.entries >= 100 && stats.exits >= 2, "{stats:?}");
}

#[test]
fn instance_of_edge_cases_deopt_and_preserve_spec_ordering() {
    const SOURCE: &str = r#"
        function Ctor() {}
        function check(lhs, rhs) {
            return lhs instanceof rhs;
        }
        function testCtor(lhs, rhs) {
            try {
                return String(check(lhs, rhs));
            } catch (e) {
                return e.name;
            }
        }
        const inst = new Ctor();
        let warm = 0;
        for (let i = 0; i < 40; ++i) {
            if (testCtor(inst, Ctor) === 'true') ++warm;
        }

        // Non-object LHS with non-object C.prototype must return false (not TypeError),
        // whereas object LHS must throw TypeError.
        function BadProto() {}
        BadProto.prototype = 123;
        const primBad = testCtor(1, BadProto);
        const objBad = testCtor({}, BadProto);

        // Custom Symbol.hasInstance intercepts even primitive LHS.
        const Custom = {
            [Symbol.hasInstance](x) { return x === 7; }
        };
        const customTrue = testCtor(7, Custom);
        const customFalse = testCtor(8, Custom);

        // Bound constructor.
        const Bound = Ctor.bind(null);
        const boundHit = testCtor(inst, Bound);
        const boundMiss = testCtor({}, Bound);

        // Proxy prototype chain.
        let proxyCalls = 0;
        const proxyProto = new Proxy(Object.create(Ctor.prototype), {
            getPrototypeOf(t) { ++proxyCalls; return Reflect.getPrototypeOf(t); }
        });
        const fromProxy = Object.create(proxyProto);
        const proxyHit = testCtor(fromProxy, Ctor);

        // Non-callable RHS throws TypeError.
        const nonCallable = testCtor({}, 123);

        [warm, primBad, objBad, customTrue, customFalse, boundHit, boundMiss, proxyHit, proxyCalls, nonCallable].join('|');
    "#;
    let stats = differential(
        SOURCE,
        "40|false|TypeError|true|false|true|false|true|1|TypeError",
    );
    assert!(stats.entries >= 35 && stats.exits >= 5, "{stats:?}");
}

#[test]
fn later_lexical_bindings_redirect_optimized_global_reads_and_writes() {
    let stats = differential_with_setup(
        r#"
        let counter = 20;
        globalThis.counter = 7;
        const first = read();
        write(40);
        increment();
        [first, read(), globalThis.counter].join();
        "#,
        "20,41,7",
        |context| {
            context
                .eval(Source::from_bytes(
                    r#"
                globalThis.counter = 7;
                function read() { return counter; }
                function write(x) { counter = x; }
                function increment() { counter += 1; }
                for (let i = 0; i < 48; ++i) {
                    write(i);
                    increment();
                    read();
                }
                delete globalThis.counter;
            "#,
                ))
                .expect("warm global property accesses and delete the property");
        },
    );
    assert!(
        stats.global_loads >= 40 && stats.entries >= 100,
        "{stats:?}"
    );
}

#[test]
fn global_locator_shadowed_before_native_compilation() {
    let mut context = Context::builder().jit(false).build().expect("context");
    context
        .eval(Source::from_bytes(
            r#"
        globalThis.value = 1;
        function read() { return value; }
        read();
        delete globalThis.value;
    "#,
        ))
        .expect("compile a global object lookup in the interpreter");
    context
        .eval(Source::from_bytes("let value = 42; globalThis.value = 1;"))
        .expect("shadow the deleted property");
    assert!(!context.realm().environment().poisoned());
    context.enable_jit();
    context
        .with_jit_backend_mut(|backend| backend.optimizing = Tier::new(2, true))
        .expect("backend");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let result = context
        .eval(Source::from_bytes(
            r#"
        let sum = 0;
        for (let i = 0; i < 128; ++i) sum += read();
        sum;
    "#,
        ))
        .expect("read the lexical binding after tiering up");
    assert_eq!(result, JsValue::from(128 * 42));
}

#[test]
fn global_lexical_reads_follow_growth_and_keep_old_values_alive() {
    let mut script = String::new();
    for index in 0..512 {
        write!(script, "let padding{index};").expect("write to string");
    }
    script.push_str(
        r"
        let warm = read().n;
        const before = replace({ n: 42 });
        collect();
        [warm, before.n, read().n, total()].join('|');
    ",
    );
    let stats = differential_with_setup(&script, "40|40|42|84", |context| {
        install_collector(context);
        context
            .eval(Source::from_bytes(
                r"
            let current = { n: 0 };
            const factor = 2;
            function read() { return current; }
            function total() {
                let sum = 0;
                for (let i = 0; i < factor; ++i) sum += current.n;
                return sum;
            }
            function replace(next) {
                const old = current;
                current = next;
                return old;
            }
            for (let i = 1; i <= 40; ++i) {
                replace({ n: i });
                read();
                total();
            }
        ",
            ))
            .expect("warm global lexical reads before growing the environment");
    });
    assert!(stats.global_loads >= 40, "{stats:?}");
}

#[test]
fn global_lexical_reads_respect_initialization_and_eval_shadowing() {
    let stats = differential(
        r#"
        function read(early) {
            let value = 0;
            for (let i = 0; i < 4; ++i) {
                if (early) value = x;
            }
            return value;
        }
        for (let i = 0; i < 100; ++i) read(false);
        let failures = 0;
        try { read(true); } catch (e) { if (e instanceof ReferenceError) ++failures; }
        let x = 12;
        for (let i = 0; i < 100; ++i) read(true);
        function warm(fn) {
            let sum = 0;
            for (let i = 0; i < 100; ++i) sum += fn();
            return sum;
        }
        function outer() {
            function nested() { return x; }
            const sum = warm(nested);
            eval('var x = 31');
            return sum + nested();
        }
        [failures, read(true), outer(), read(true)].join('|');
        "#,
        "1|12|1231|12",
    );
    assert!(stats.global_loads > 0 && stats.exits > 0, "{stats:?}");
}

#[test]
fn global_lexical_reads_in_loops_observe_compound_writes_in_callees() {
    let stats = differential(
        r"
        let value = 0;
        function advance() { ++value; }
        function sum() {
            let total = 0;
            for (let i = 0; i < 32; ++i) {
                total += value;
                advance();
                total += value;
            }
            return total;
        }
        for (let i = 0; i < 64; ++i) sum();
        value = 0;
        [sum(), value].join('|');
        ",
        "1024|32",
    );
    assert!(stats.global_loads >= 64 && stats.inlined > 0, "{stats:?}");
}

#[test]
fn global_writes_fast_path_handles_direct_compound_and_declarative_bindings() {
    const SOURCE: &str = r#"
        var counter = 0;
        var lastObj = null;
        let decl = 10;

        function bump(n, obj) {
            counter = counter + n;
            ++counter;
            lastObj = obj;
            decl += n;
            return counter + decl;
        }
        function helper(x) { return x * 2; }
        function assignFromCall(x) {
            counter = helper(x);
            return counter;
        }

        let acc = 0;
        const box = { v: 1 };
        for (let i = 0; i < 60; ++i) {
            acc += bump(2, box);
        }
        const afterCall = assignFromCall(21);
        [counter, decl, lastObj === box ? 1 : 0, acc, afterCall].join('|');
    "#;
    let stats = differential(SOURCE, "42|130|1|9750|42");
    assert!(stats.entries >= 40 && stats.exits == 0, "{stats:?}");
}

#[test]
fn global_writes_edge_cases_deopt_and_restore_binding_stack() {
    const SOURCE: &str = r#"
        globalThis.mutableG = 1;
        var accessorLog = 0;

        function writeStrict(v) {
            'use strict';
            mutableG = v;
            return mutableG;
        }
        function callWriteStrict(v) {
            try { return String(writeStrict(v)); } catch (e) { return e.name; }
        }
        function bumpWithRhs(fn, v) {
            mutableG = fn(v);
            return mutableG;
        }
        function id(x) { return x + 1; }

        let warm = 0;
        for (let i = 0; i < 40; ++i) {
            warm += Number(callWriteStrict(i));
            warm += bumpWithRhs(id, i);
        }

        // Deopt during RHS evaluation after GetLocatorGlobal must restore binding_stack
        // so SetNameByLocator still writes the captured binding.
        const afterDeopt = bumpWithRhs(function(x) {
            if (x > 10) return x * 10;
            return x;
        }, 12);

        // Non-writable global in strict mode throws TypeError.
        Object.defineProperty(globalThis, 'mutableG', { writable: false, configurable: true });
        const nonWritableErr = callWriteStrict(99);

        // Accessor global invokes setter.
        Object.defineProperty(globalThis, 'mutableG', {
            get() { return accessorLog; },
            set(v) { accessorLog = v * 3; },
            configurable: true
        });
        const accessorRes = callWriteStrict(7);

        // Deleted global in strict mode throws ReferenceError.
        delete globalThis.mutableG;
        const deletedErr = callWriteStrict(5);

        // Enclosing direct eval poisons the environment chain after warmup:
        // writeShadow must write the newly shadowed local binding,
        // leaving globalThis.shadowG at its pre-eval value (39).
        globalThis.shadowG = 1;
        function testEvalPoison() {
            function writeShadow(v) {
                shadowG = v;
                return shadowG;
            }
            for (let i = 0; i < 40; ++i) writeShadow(i);
            eval('var shadowG = 100');
            const localVal = writeShadow(55);
            return localVal + ':' + globalThis.shadowG;
        }
        const evalPoisonRes = testEvalPoison();

        [warm, afterDeopt, nonWritableErr, accessorRes, accessorLog, deletedErr, evalPoisonRes].join('|');
    "#;
    let stats = differential(SOURCE, "1600|120|TypeError|21|21|ReferenceError|55:39");
    assert!(stats.entries >= 68 && stats.exits >= 4, "{stats:?}");
}

#[test]
fn call_root_reclamation_keeps_only_the_returned_slot() {
    use std::{cell::UnsafeCell, mem::MaybeUninit};

    for result in [None, Some(0), Some(1), Some(2), Some(3)] {
        let roots = super::RootSlots {
            len: std::cell::Cell::new(0),
            slots: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
        };
        let values = ["caller", "first", "middle", "last"]
            .map(|label| JsValue::from(js_string!(label.repeat(20))));
        let owners = values.each_ref().map(|value| roots.push(value.clone()));
        let result_bits = result.map_or(JsValue::undefined().jit_bits(), |i| values[i].jit_bits());
        // SAFETY: All four roots are initialized. Root zero belongs to the
        // caller and only the returned value can survive in the suffix.
        let kept = unsafe { super::retain_returned_root_bits(&roots.slots[1..4], result_bits) };
        roots.truncate(1 + kept);
        assert_eq!(kept, usize::from(result.is_some_and(|i| i > 0)));
        if let Some(i) = result
            && i > 0
        {
            // SAFETY: The kept slot now lives at index 1.
            assert_eq!(unsafe { &*owners[1] }, &values[i]);
        }
        // SAFETY: Callee cleanup cannot touch a caller slot.
        assert_eq!(unsafe { &*owners[0] }, &values[0]);
    }
}

#[test]
fn direct_self_recursion_runs_natively_reclaims_roots_and_unwinds_deep_deopt() {
    const SOURCE: &str = r#"
        function fib(n) {
            if (n <= 1) return n;
            return fib(n - 1) + fib(n - 2);
        }
        function makeTree(depth, base) {
            if (depth === 0) return { val: base, left: null, right: null };
            return {
                val: base,
                left: makeTree(depth - 1, base + 1),
                right: makeTree(depth - 1, base + 2),
            };
        }
        function sumTree(node) {
            if (node === null) return 0;
            return node.val + sumTree(node.left) + sumTree(node.right);
        }
        function deepDeopt(n, trigger) {
            if (n === 0) return trigger ? Number('7') : 1;
            return 1 + deepDeopt(n - 1, trigger);
        }

        // Warm fib, sumTree, and deepDeopt.
        let fibSum = 0;
        for (let i = 0; i < 20; ++i) fibSum += fib(10);

        // A full tree of 4095 nodes exceeds the object root table.
        const tree = makeTree(11, 1);
        let treeSum = 0;
        for (let i = 0; i < 12; ++i) treeSum += sumTree(tree);

        let deepWarm = 0;
        for (let i = 0; i < 20; ++i) deepWarm += deepDeopt(20, false);
        const deepAfterDeopt = deepDeopt(24, true);

        [fibSum, treeSum, deepWarm, deepAfterDeopt].join('|');
    "#;
    let stats = differential(SOURCE, "1100|786456|420|31");
    assert!(stats.direct >= 10_000, "{stats:?}");
    // `makeTree` now compiles natively too and adds one cold call-site observation exit.
    assert!(stats.exits <= 5, "{stats:?}");
}

#[test]
fn native_input_records_survive_tail_rotation_and_reentry() {
    let stats = differential_with_setup(
        r#"
        "use strict";
        function rotate(n, a, b, c, obj) {
            if (n > 0) return rotate(n - 1, b, c, a, obj);
            return obj.value + c;
        }
        const obj = { value: "warm:" };
        let result;
        for (let i = 0; i < 80; ++i) result = rotate(8, "x", "y", "z", obj);
        let reads = 0;
        Object.defineProperty(obj, "value", {
            get() { ++reads; collect(); return "cold:"; }
        });
        const next = rotate(7, "first", "second", "third", obj);
        [result, next, reads].join("|");
        "#,
        "warm:y|cold:first|1",
        install_collector,
    );
    assert!(stats.entries > 32 && stats.exits > 0, "{stats:?}");
}

#[test]
fn successive_native_calls_keep_distinct_inputs_on_a_recursive_exit() {
    let stats = differential(
        r#"
        function narrow(n) {
            return n === 0 ? 1 : narrow(n - 1) + 1;
        }
        function wide(n, a, b, c, d, e, box) {
            if (n === 0) return box.value;
            return wide(n - 1, b, c, d, e, a, box) + a.id;
        }
        function run(box, a, b, c, d, e) {
            const first = narrow(3);
            const second = wide(6, a, b, c, d, e, box);
            return first + second + narrow(4) + e.id;
        }
        const box = { value: 1 };
        const args = [box, {id: 1}, {id: 2}, {id: 3}, {id: 4}, {id: 5}];
        let sum = 0;
        for (let i = 0; i < 100; ++i) sum += run(...args);
        let reads = 0;
        Object.defineProperty(box, "value", { get() { ++reads; return 7; } });
        [sum, run(...args), reads].join(",");
        "#,
        "3100,37,1",
    );
    assert!(stats.direct > 500 && stats.exits > 0, "{stats:?}");
}

#[test]
fn mutual_recursion_runs_natively_for_small_and_large_cycles() {
    const SOURCE: &str = r#"
        // Small mutual recursion (inlines one step into a self-recursive loop).
        function isEven(n) { return n === 0 ? 1 : isOdd(n - 1); }
        function isOdd(n) { return n === 0 ? 0 : isEven(n - 1); }

        // Large non-inlineable mutual recursion (> MAX_INLINE_BYTECODES each).
        function ping(n, acc) {
            let a = acc + 1;
            let b = a + 2;
            let c = b - 1;
            let d = c + 3;
            let e = d - 3;
            let f = e + (n & 1);
            let g = f - (n & 1);
            let h = g + 4;
            let k = h - 4;
            if (n <= 0) return k;
            return pong(n - 1, k);
        }
        function pong(n, acc) {
            let a = acc + 2;
            let b = a - 1;
            let c = b + 3;
            let d = c - 3;
            let e = d + (n & 1);
            let f = e - (n & 1);
            let g = f + 5;
            let h = g - 5;
            let k = h + 1;
            if (n <= 0) return k;
            return ping(n - 1, k);
        }

        let smallSum = 0;
        let largeSum = 0;
        for (let i = 0; i < 40; ++i) {
            smallSum += isEven(20);
            largeSum += ping(20, 0);
        }
        [smallSum, largeSum].join('|');
    "#;
    let stats = differential(SOURCE, "40|1680");
    assert!(stats.direct >= 500, "{stats:?}");
}

#[test]
fn recursive_stack_overflow_throws_range_error_under_recursion_and_stack_limits() {
    const SOURCE: &str = r#"
        function blow(n) {
            let a = n + 1;
            let b = a + 1;
            return blow(b);
        }
        function guarded() {
            try {
                return String(blow(0));
            } catch (e) {
                return e.name;
            }
        }
        let ok = 0;
        for (let i = 0; i < 12; ++i) {
            if (guarded() === 'RangeError') ++ok;
        }
        String(ok);
    "#;
    // Default runtime limits.
    differential(SOURCE, "12");
    // Tight recursion limit.
    differential_with_setup(SOURCE, "12", |ctx| {
        ctx.runtime_limits_mut().set_recursion_limit(32);
    });
    // Tight value-stack limit with generous recursion limit.
    differential_with_setup(SOURCE, "12", |ctx| {
        ctx.runtime_limits_mut().set_recursion_limit(512);
        ctx.runtime_limits_mut().set_stack_size_limit(200);
    });
}

#[test]
fn materializing_self_and_mutual_recursion_runs_natively_with_fast_constructors() {
    const SOURCE: &str = r#"
        var rewriteCount = 0;
        function Pair(car, cdr) {
            this.car = car;
            this.cdr = cdr;
        }
        function makeList(n) {
            let acc = null;
            for (let i = n; i > 0; --i) {
                acc = new Pair(i, acc);
            }
            return acc;
        }
        function rewriteTerm(term) {
            ++rewriteCount;
            if (!(term instanceof Pair)) {
                return term + 1;
            }
            let a = term.car;
            let b = term.cdr;
            let c = a;
            let d = b;
            let e = c;
            let f = d;
            let g = e;
            let h = f;
            let k = g;
            let m = h;
            return new Pair(rewriteTerm(k), rewriteArgs(m));
        }
        function rewriteArgs(lst) {
            if (lst === null) return null;
            let a = lst.car;
            let b = lst.cdr;
            let c = a;
            let d = b;
            let e = c;
            let f = d;
            let g = e;
            let h = f;
            let k = g;
            let m = h;
            return new Pair(rewriteTerm(k), rewriteArgs(m));
        }
        function sumPairs(x) {
            if (x === null) return 0;
            if (!(x instanceof Pair)) return x;
            return sumPairs(x.car) + sumPairs(x.cdr);
        }

        const tree = new Pair(makeList(4), makeList(4));
        let total = 0;
        for (let i = 0; i < 40; ++i) {
            const out = rewriteTerm(tree);
            total += sumPairs(out);
        }
        [total, rewriteCount].join('|');
    "#;
    let stats = differential(SOURCE, "1120|400");
    assert!(stats.direct >= 500, "{stats:?}");
    assert!(stats.constructor_calls >= 200, "{stats:?}");
    assert!(stats.materialized_calls <= 40, "{stats:?}");
}

#[test]
fn nested_materializing_boundary_preserves_exceptions_error_stack_and_limit_changes() {
    const SOURCE: &str = r#"
        function Box(v) {
            this.v = v;
        }
        function innerWork(n, mode) {
            const b = new Box(n);
            const live = n * 10 + b.v;
            if (n > 0) {
                return live + innerWork(n - 1, mode);
            }
            if (mode === 1) {
                throw new Error('boom-nested');
            }
            if (mode === 2) {
                setLoopLimit();
            }
            return live + 1;
        }
        function outerWork(n, mode) {
            // Two constructions make outerWork retain its boundary frame when
            // running on its own, then call materializing innerWork natively.
            const first = new Box(n);
            const second = new Box(n + 1);
            const sub = innerWork(n, mode);
            return first.v + second.v + sub;
        }

        let warm = 0;
        for (let i = 0; i < 40; ++i) {
            warm += outerWork(3, 0);
        }

        // Uncaught inside native chain, caught by caller: verify Error.stack frames.
        let stackResult = '';
        try {
            outerWork(3, 1);
        } catch (e) {
            const hasInner = e.stack.indexOf('innerWork') >= 0;
            const hasOuter = e.stack.indexOf('outerWork') >= 0;
            stackResult = e.message + ':' + hasInner + ':' + hasOuter;
        }

        // Runtime limit change deep inside nested native chain must resume cleanly
        // with every frame's live registers preserved.
        const resumed = outerWork(3, 2);

        [warm, stackResult, resumed].join('|');
    "#;
    let stats = differential_with_setup(SOURCE, "2960|boom-nested:true:true|74", |context| {
        context
            .register_global_builtin_callable(
                js_string!("setLoopLimit"),
                0,
                NativeFunction::from_fn_ptr(|_, _, context| {
                    context.runtime_limits_mut().set_loop_iteration_limit(256);
                    Ok(JsValue::undefined())
                }),
            )
            .expect("register host function");
    });
    assert!(stats.direct >= 100, "{stats:?}");
}

#[test]
fn fast_pure_constructor_handles_return_values_setters_and_prototype_changes() {
    const SOURCE: &str = r#"
        function Point(x, y) {
            this.x = x;
            this.y = y;
        }
        const sharedObj = { tag: 99 };
        function RetObj(x) {
            this.x = x;
            return sharedObj;
        }
        function RetPrim(x) {
            this.x = x;
            return 42;
        }
        function makePoint(a, b) {
            return new Point(a, b);
        }
        function makePointOneArg(a) {
            return new Point(a);
        }
        function makeRetObj(a) {
            return new RetObj(a);
        }
        function makeRetPrim(a) {
            return new RetPrim(a);
        }

        let warm = 0;
        for (let i = 0; i < 40; ++i) {
            const p = makePoint(i, i + 1);
            warm += p.x + p.y;
            const o = makeRetObj(i);
            warm += o.tag;
            const pr = makeRetPrim(i);
            warm += pr.x;
        }
        const oneArg = makePointOneArg(7);
        const oneArgRes = oneArg.x + ':' + String(oneArg.y);

        // Adding a setter on Point.prototype after warmup must deopt the pure
        // constructor cleanly and invoke the setter without double effects.
        let setterLog = 0;
        Object.defineProperty(Point.prototype, 'y', {
            set(v) { setterLog += v * 2; },
            get() { return -1; },
            configurable: true,
        });
        const withSetter = makePoint(3, 11);
        const setterRes = withSetter.x + ':' + withSetter.y + ':' + setterLog;
        delete Point.prototype.y;

        // Non-object prototype falls back to Object.prototype.
        const savedProto = Point.prototype;
        Point.prototype = 123;
        const nonObjProto = makePoint(4, 5);
        const nonObjProtoRes =
            (Object.getPrototypeOf(nonObjProto) === Object.prototype) + ':' + nonObjProto.x;

        // Replacing constructor.prototype with a new object or null after warmup
        // must immediately apply to subsequent constructions.
        function CustomCtor(v) { this.v = v; }
        function makeCustom(v) { return new CustomCtor(v); }
        for (let i = 0; i < 40; ++i) makeCustom(i);
        const customProto = { fromCustom: true };
        CustomCtor.prototype = customProto;
        const gotCustom = makeCustom(88);
        CustomCtor.prototype = null;
        const gotNullProto = makeCustom(12);
        const customRes =
            gotCustom.fromCustom +
            ':' +
            gotCustom.v +
            ':' +
            (Object.getPrototypeOf(gotNullProto) === Object.prototype) +
            ':' +
            gotNullProto.v;

        Point.prototype = savedProto;
        [warm, oneArgRes, setterRes, nonObjProtoRes, customRes].join('|');
    "#;
    let stats = differential(SOURCE, "6340|7:undefined|3:-1:22|true:4|true:88:true:12");
    assert!(stats.constructor_calls >= 100, "{stats:?}");
}

#[test]
fn array_push_and_pop_intrinsics_handle_dense_arrays_roots_and_edge_cases() {
    const SOURCE: &str = r#"
        function pushOne(a, v) {
            return a.push(v);
        }
        function popOne(a) {
            return a.pop();
        }
        function pushPopRoundTrip(a, seed) {
            let sum = 0;
            for (let i = 0; i < 6; ++i) {
                sum += pushOne(a, seed + i);
            }
            for (let i = 0; i < 7; ++i) {
                const v = popOne(a);
                if (v !== undefined) sum += v;
            }
            return sum + a.length;
        }
        function pushPopObjects(n) {
            const a = [];
            for (let i = 0; i < n; ++i) {
                pushOne(a, { v: i * 3, s: 'k' + i });
            }
            let acc = 0;
            for (let i = 0; i < n; ++i) {
                const item = popOne(a);
                acc += item.v + item.s.length;
            }
            const empty = popOne(a);
            return acc + ':' + String(empty) + ':' + a.length;
        }
        function runCase(fn) {
            try {
                return String(fn());
            } catch (e) {
                return 'throws:' + e.name;
            }
        }

        // Warm both intrinsics and multi-intrinsic callers.
        let warm = 0;
        for (let i = 0; i < 40; ++i) {
            warm += pushPopRoundTrip([], i);
        }
        let objRes = '';
        for (let i = 0; i < 20; ++i) {
            objRes = pushPopObjects(12);
        }

        // Mixed dense types: int -> float -> string -> object -> -0 -> self-push.
        const mixed = [1];
        const len1 = pushOne(mixed, 1.5);
        const len2 = pushOne(mixed, 'hi');
        const len3 = pushOne(mixed, -0);
        const len4 = pushOne(mixed, mixed);
        const poppedSelf = popOne(mixed) === mixed;
        const poppedNegZero = Object.is(popOne(mixed), -0);
        const poppedStr = popOne(mixed);
        const poppedFloat = popOne(mixed);
        const poppedInt = popOne(mixed);
        const poppedEmpty = popOne(mixed);
        const mixedRes = [
            len1,
            len2,
            len3,
            len4,
            poppedSelf,
            poppedNegZero,
            poppedStr,
            poppedFloat,
            poppedInt,
            String(poppedEmpty),
        ].join(',');

        // Holey array and length gap must deopt cleanly.
        const holey = [1, , 3];
        const holeyPushLen = pushOne(holey, 4);
        const holeyPop1 = popOne(holey);
        const holeyPop2 = popOne(holey);
        const holeyPop3 = popOne(holey);
        const holeyRes = [
            holeyPushLen,
            1 in holey,
            holeyPop1,
            holeyPop2,
            String(holeyPop3),
            holey.length,
        ].join(',');

        // Non-writable length must throw on both push and pop (including empty pop).
        const roPush = runCase(function () {
            const a = [1];
            Object.defineProperty(a, 'length', { writable: false });
            return pushOne(a, 2);
        });
        const roPop = runCase(function () {
            const a = [1];
            Object.defineProperty(a, 'length', { writable: false });
            return popOne(a);
        });
        const roEmptyPop = runCase(function () {
            const a = [];
            Object.defineProperty(a, 'length', { writable: false });
            return popOne(a);
        });

        // Frozen, sealed, and non-extensible arrays.
        const frozenPush = runCase(function () {
            return pushOne(Object.freeze([1]), 2);
        });
        const frozenPop = runCase(function () {
            return popOne(Object.freeze([1]));
        });
        const sealedPush = runCase(function () {
            return pushOne(Object.seal([1]), 2);
        });
        const sealedPop = runCase(function () {
            return popOne(Object.seal([1]));
        });
        const nonExtPush = runCase(function () {
            return pushOne(Object.preventExtensions([1]), 2);
        });
        const nonExtPop = runCase(function () {
            const a = Object.preventExtensions([10, 20]);
            return popOne(a) + ':' + a.length;
        });

        // Prototype setter on the pushed index must be invoked instead of bypassed.
        let setterSeen = 0;
        Object.defineProperty(Array.prototype, '2', {
            configurable: true,
            set(v) { setterSeen += v; },
        });
        const protoArr = [1, 2];
        const protoPushLen = pushOne(protoArr, 77);
        const protoIn = 2 in protoArr;
        delete Array.prototype[2];
        const protoRes = [protoPushLen, setterSeen, protoIn].join(',');

        // Non-array array-like receiver must deopt to generic Array.prototype.push/pop.
        const arrayLike = { length: 1, 0: 'a', push: Array.prototype.push, pop: Array.prototype.pop };
        const likeLen = pushOne(arrayLike, 'b');
        const likePop = popOne(arrayLike);
        const likeRes = [likeLen, likePop, arrayLike.length].join(',');

        // Monkey-patching Array.prototype.push after warmup must hit the callee guard.
        const savedPush = Array.prototype.push;
        Array.prototype.push = function (v) { return v * 100; };
        const patched = pushOne([1], 9);
        Array.prototype.push = savedPush;

        [
            warm,
            objRes,
            mixedRes,
            holeyRes,
            roPush,
            roPop,
            roEmptyPop,
            frozenPush,
            frozenPop,
            sealedPush,
            sealedPop,
            nonExtPush,
            nonExtPop,
            protoRes,
            likeRes,
            patched,
        ].join('|');
    "#;
    let stats = differential(
        SOURCE,
        "6120|224:undefined:0|2,3,4,5,true,true,hi,1.5,1,undefined|4,false,4,3,undefined,1|throws:TypeError|throws:TypeError|throws:TypeError|throws:TypeError|throws:TypeError|throws:TypeError|throws:TypeError|throws:TypeError|20:1|3,77,true|2,b,1|900",
    );
    assert!(stats.entries >= 60, "{stats:?}");
    assert!(stats.inlined >= 200, "{stats:?}");
}

#[test]
fn math_imul_wraps_numbers_and_resumes_before_observable_conversions() {
    let stats = differential(
        r#"
        function mul(a, b) { return Math.imul(a, b); }
        let sum = 0;
        for (let i = 0; i < 256; ++i) sum += mul(i, -3);
        let order = "";
        const x = {valueOf() { order += "x"; return -3; }};
        const y = {valueOf() { order += "y"; return 7; }};
        const result = [
            sum, mul(0xffffffff, 0xffffffff), mul(0x7fffffff, 2),
            mul(-2.9, 4294967299.75), Object.is(mul(-0, 1), 0),
            mul(NaN, -5), mul(0x20000000000002, 11), mul(2 ** 64, 7),
            mul(Infinity, 7), mul("9", 5), mul(x, y), order
        ];
        try { mul(1n, y); } catch (error) { result.push(error.name, order); }
        Math.imul = (a, b) => a - b;
        result.push(mul(7, 3));
        result.join("|");
        "#,
        "-97920|1|-2|-6|true|0|22|0|0|45|-21|xy|TypeError|xy|4",
    );
    assert!(stats.entries >= 240, "{stats:?}");
    assert!(stats.materialized_calls < 16, "{stats:?}");
}

#[test]
fn math_random_and_pow_intrinsics_match_ecmascript_semantics() {
    const POW_SOURCE: &str = r#"
        function pow2(a, b) {
            return Math.pow(a, b);
        }
        function powHalf(a) {
            return Math.pow(a, 0.5);
        }
        let warm = 0;
        for (let i = 0; i < 40; ++i) {
            warm += pow2(2, i % 10);
            powHalf(i);
        }
        const edges = [
            pow2(2, 10),
            pow2(-7, 2),
            pow2(4, 0.5),
            Object.is(pow2(1, NaN), NaN),
            Object.is(pow2(1, Infinity), NaN),
            Object.is(pow2(1, -Infinity), NaN),
            Object.is(pow2(-1, Infinity), NaN),
            Object.is(pow2(-1, -Infinity), NaN),
            pow2(NaN, 0),
            pow2(NaN, -0),
            pow2(Infinity, 0),
            Object.is(pow2(-0, -1), -Infinity),
            Object.is(pow2(-0, -2), Infinity),
            Object.is(pow2(-1, 0.5), NaN),
            pow2('2', '5'),
            powHalf(4),
            Object.is(powHalf(-0), 0),
            powHalf(-Infinity),
            Object.is(powHalf(-1), NaN),
            Object.is(powHalf(NaN), NaN),
            powHalf('9'),
        ];
        // Reassigning Math.pow must fail the callee guard and call the new function.
        const savedPow = Math.pow;
        Math.pow = function (a, b) { return a + b; };
        const patched = [pow2(10, 20), powHalf(10)];
        Math.pow = savedPow;
        warm + '|' + edges.join(',') + '|' + patched;
    "#;
    let pow_stats = differential(
        POW_SOURCE,
        "4092|1024,49,2,true,true,true,true,true,1,1,1,true,true,true,32,2,true,Infinity,true,true,3|30,10.5",
    );
    assert!(pow_stats.entries >= 30, "{pow_stats:?}");

    let random_source = r#"
        function sample() {
            return Math.random();
        }
        let valid = true;
        let seenDifferent = false;
        const first = sample();
        for (let i = 0; i < 64; ++i) {
            const v = sample();
            if (!(typeof v === 'number' && v >= 0 && v < 1)) {
                valid = false;
            }
            if (v !== first) {
                seenDifferent = true;
            }
        }
        const savedRandom = Math.random;
        Math.random = function () { return 0.25; };
        const patched = sample();
        Math.random = savedRandom;
        valid + ':' + seenDifferent + ':' + patched;
    "#;
    let mut optimized = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = Tier::new(8, true).expect("host optimizer");
    tier.collect = true;
    optimized
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    optimized.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let result = optimized
        .eval(Source::from_bytes(random_source))
        .expect("random program");
    assert_eq!(
        result
            .as_string()
            .expect("string result")
            .to_std_string_escaped(),
        "true:true:0.25"
    );
    let stats = optimized.jit_stats().expect("JIT counters").optimizing;
    assert!(stats.entries >= 40, "{stats:?}");
    // Only the initial discovery exit + the post-monkey-patch exit should occur.
    assert!(stats.exits <= 4, "{stats:?}");
}

#[test]
fn string_prototype_loads_and_char_intrinsics_handle_utf16_oob_and_mutations() {
    const SOURCE: &str = r#"
        const DIGITS = '0123456789abcdef';
        function codeAt(s, i) {
            return s.charCodeAt(i);
        }
        function charAtIndex(n) {
            return DIGITS.charAt(n);
        }
        function charAtAny(s, i) {
            return s.charAt(i);
        }
        function scanAscii(s) {
            let sum = 0;
            for (let i = 0; i < s.length; ++i) {
                sum += codeAt(s, i);
            }
            return sum;
        }
        function buildHex(n) {
            let acc = 0;
            for (let i = 0; i < n; ++i) {
                const ch = charAtIndex(i & 15);
                acc += codeAt(ch, 0);
            }
            return acc;
        }

        // Warm both charCodeAt and charAt in loops longer than MAX_ROOTS.
        let warm = 0;
        for (let i = 0; i < 40; ++i) {
            warm += scanAscii('deadbeef01234567');
        }
        const hexSum = buildHex(320);

        // Non-ASCII BMP and UTF-16 surrogate pairs.
        const utf16 = 'Aé中😀Z';
        const utf16Codes = [
            codeAt(utf16, 0),
            codeAt(utf16, 1),
            codeAt(utf16, 2),
            codeAt(utf16, 3),
            codeAt(utf16, 4),
            codeAt(utf16, 5),
        ];
        const utf16Chars = [
            charAtAny(utf16, 0),
            charAtAny(utf16, 1),
            charAtAny(utf16, 2),
            charAtAny(utf16, 3).charCodeAt(0),
            charAtAny(utf16, 4).charCodeAt(0),
            charAtAny(utf16, 5),
        ];

        // Out-of-bounds, negative, fractional, NaN, Infinity, undefined indices.
        const edgeCodes = [
            Object.is(codeAt('abc', -1), NaN),
            Object.is(codeAt('abc', 3), NaN),
            Object.is(codeAt('abc', Infinity), NaN),
            Object.is(codeAt('abc', -Infinity), NaN),
            codeAt('abc', NaN),
            codeAt('abc', undefined),
            codeAt('abc', 1.9),
            codeAt('abc', -0.5),
            codeAt('abc', '2'),
            codeAt('abc', { valueOf() { return 1; } }),
        ];
        const edgeChars = [
            charAtAny('abc', -1) === '',
            charAtAny('abc', 3) === '',
            charAtAny('abc', Infinity) === '',
            charAtAny('abc', -Infinity) === '',
            charAtAny('abc', NaN),
            charAtAny('abc', undefined),
            charAtAny('abc', 1.9),
            charAtAny('abc', -0.5),
            charAtAny('abc', '2'),
        ];

        // Boxed String object & custom object sharing the same load site.
        const boxedCode = codeAt(new String('xy'), 1);
        const boxedChar = charAtAny(new String('xy'), 0);
        const objWithCustom = {
            charCodeAt(i) { return 900 + i; },
        };
        const polyObj = codeAt(objWithCustom, 7);

        // Replacing String.prototype.charCodeAt and charAt with custom functions
        // and accessors must hit the callee/shape guards cleanly.
        const savedCodeAt = String.prototype.charCodeAt;
        const savedCharAt = String.prototype.charAt;
        String.prototype.charCodeAt = function (i) { return 700 + i; };
        const patchedCode = codeAt('abc', 5);
        String.prototype.charAt = function (i) { return 'P' + i; };
        const patchedChar = charAtIndex(4);

        let getterCalls = 0;
        Object.defineProperty(String.prototype, 'charCodeAt', {
            configurable: true,
            get() {
                getterCalls += 1;
                return function (i) { return 800 + i; };
            },
        });
        const getterCode = codeAt('abc', 6);

        Object.defineProperty(String.prototype, 'charCodeAt', {
            configurable: true,
            writable: true,
            value: savedCodeAt,
        });
        String.prototype.charAt = savedCharAt;
        const restoredCode = codeAt('abc', 0);

        [
            warm,
            hexSum,
            utf16Codes.join(','),
            utf16Chars.join(','),
            edgeCodes.join(','),
            edgeChars.join(','),
            boxedCode,
            boxedChar,
            polyObj,
            patchedCode,
            patchedChar,
            getterCode,
            getterCalls,
            restoredCode,
        ].join('|');
    "#;
    let stats = differential(
        SOURCE,
        "48480|22440|65,233,20013,55357,56832,90|A,é,中,55357,56832,Z|true,true,true,true,97,97,98,97,99,98|true,true,true,true,a,a,b,a,c|121|x|907|705|P4|806|1|97",
    );
    assert!(stats.entries >= 60, "{stats:?}");
    assert!(stats.inlined + stats.loop_iterations >= 300, "{stats:?}");
}

#[test]
fn loop_kernel_fixed_holder_shape_guard_does_not_bail_on_pointer_low_byte() {
    // Regression test for `emit_verified_fixed_holder`: loading an unmasked `I8`
    // from `PropertyMap::shape` compared `addr & 0xff` against `JIT_SHARED_TAG` (0)
    // or `JIT_UNIQUE_TAG` (1), causing fixed-holder loops (such as global reads and
    // `String.prototype` lookups in crypto) to bail out ~99.6% of the time.
    const SOURCE: &str = r#"
        var globalMask = 0x3fff;
        var globalShift = 14;
        function accumulate(arr, n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const v = arr[i];
                sum += (v & globalMask) + (v >> globalShift);
            }
            return sum;
        }
        const data = [];
        for (let i = 0; i < 64; i++) {
            data.push((i * 1021) + 7);
        }
        let total = 0;
        for (let r = 0; r < 80; r++) {
            total += accumulate(data, data.length);
        }
        String(total);
    "#;
    let stats = differential(SOURCE, "42813200");
    assert!(stats.loop_compiled >= 1, "{stats:?}");
    assert!(stats.loop_iterations >= 1000, "{stats:?}");
    assert_eq!(stats.loop_exits, 0, "{stats:?}");
}

#[test]
fn a_hot_loop_reads_updated_globals_and_invokes_a_replacement_getter() {
    // Warm the same loop before changing a value, then replace the other
    // property with a getter. Each iteration must observe its side effect.
    const SOURCE: &str = r#"
        var GLOBAL_MASK = 0x3fff;
        globalThis.GLOBAL_SHIFT = 14;
        function accumulate(arr, n) {
            var sum = 0;
            for (var i = 0; i < n; i++) {
                var v = arr[i];
                sum = ((sum + (v & GLOBAL_MASK)) + (v >> GLOBAL_SHIFT)) | 0;
            }
            return sum;
        }
        var data = new Array(2048);
        for (var i = 0; i < data.length; i++) {
            data[i] = (i * 37 + 13) | 0;
        }
        var r1 = 0;
        for (var k = 0; k < 20; k++) {
            r1 = (r1 + accumulate(data, data.length)) | 0;
        }
        GLOBAL_MASK = 0xff;
        var r2 = accumulate(data, 64);
        var getterCalls = 0;
        Object.defineProperty(globalThis, "GLOBAL_SHIFT", {
            get: function() {
                getterCalls++;
                return 3;
            },
            configurable: true
        });
        var r3 = accumulate(data, 16);
        String(r1) + ":" + String(r2) + ":" + String(r3) + ":" + String(getterCalls);
    "#;
    let stats = differential(SOURCE, "318682620:8096:2406:16");
    assert!(
        stats.loop_compiled > 0 && stats.loop_iterations >= 2_000,
        "{stats:?}"
    );
}

#[test]
fn inline_storage_bit_handles_inline_growth_and_mixed_inline_non_inline_receivers() {
    // Exercises:
    // 1. Hot 4-field and 6-field constructor objects staying inline (`INLINE_STORAGE_BIT == 1`).
    // 2. An object growing past MAX_INLINE_VALUES (8) onto heap storage (`INLINE_STORAGE_BIT == 0`)
    //    after hot sites were already compiled for inline-only access.
    // 3. A polymorphic method/property site mixing inline (3-field) and non-inline (10-field)
    //    receivers with repeated reads and writes.
    const SOURCE: &str = r#"
        function Small(a, b, c) {
            this.a = a;
            this.b = b;
            this.c = c;
        }
        Small.prototype.sum = function () {
            return this.a + this.b + this.c;
        };

        function Wide(a, b, c) {
            this.a = a;
            this.b = b;
            this.c = c;
            this.d = 1;
            this.e = 2;
            this.f = 3;
            this.g = 4;
            this.h = 5;
            this.i = 6;
            this.j = 7;
        }
        Wide.prototype.sum = function () {
            return this.a + this.b + this.c + this.j;
        };

        function Node(k, v) {
            this.key = k;
            this.value = v;
        }
        Node.prototype.left = null;
        Node.prototype.right = null;

        function readNode(n) {
            return n.key + n.value + (n.left ? n.left.key : 0) + (n.right ? n.right.key : 0);
        }

        function touchPoly(x, delta) {
            x.a = x.a + delta;
            return x.sum() + x.b;
        }

        const small = new Small(1, 2, 3);
        const wide = new Wide(10, 20, 30);
        let acc = 0;

        // Warm inline-only sites first.
        for (let i = 0; i < 60; i++) {
            const n = new Node(i, i + 1);
            if ((i & 1) === 0) n.left = new Node(1, 2);
            if ((i & 2) === 0) n.right = new Node(3, 4);
            acc += readNode(n);
            acc += touchPoly(small, 1);
        }

        // Spill `small` past MAX_INLINE_VALUES (8 -> 10 fields) so bit 1 clears,
        // then feed both spilled `small` and non-inline `wide` through the compiled site.
        small.p4 = 4;
        small.p5 = 5;
        small.p6 = 6;
        small.p7 = 7;
        small.p8 = 8;
        small.p9 = 9;
        small.p10 = 10;

        for (let i = 0; i < 40; i++) {
            acc += touchPoly(small, 1);
            acc += touchPoly(wide, 2);
        }
        String(acc);
    "#;
    let stats = differential(SOURCE, "14690");
    assert!(stats.compiled >= 1, "{stats:?}");
}

#[test]
fn optimized_callers_enter_loop_kernels_directly_with_aliasing_and_hoisted_inputs() {
    const SOURCE: &str = r#"
        let globalScale = 3;

        function mulAccum(src, i, x, dst, j, c, n) {
            // Sized large enough to stay a direct native call rather than inlining,
            // mirroring crypto's am3 pattern with a dense inner loop.
            const xl = x & 0x3fff;
            const xh = x >> 14;
            let guard0 = xl + xh;
            let guard1 = guard0 - xh;
            if (guard1 !== xl) return -1;
            while (--n >= 0) {
                let l = src[i] & 0x3fff;
                let h = src[i++] >> 14;
                let m = xh * l + h * xl;
                l = xl * l + ((m & 0x3fff) << 14) + dst[j] + c;
                c = (l >> 28) + (m >> 14) + xh * h;
                dst[j++] = l & 0xfffffff;
            }
            return c;
        }

        function scaleWithHoisted(arr, count) {
            let sum = 0;
            let k = 0;
            const len = arr.length;
            while (k < count && k < len) {
                sum += arr[k] * globalScale;
                k++;
            }
            return sum;
        }

        function driver(a, b, rounds) {
            let carrySum = 0;
            for (let r = 0; r < rounds; ++r) {
                carrySum += mulAccum(a, 0, (r & 0x7fff) + 17, b, 0, 0, 16);
                // Aliased source and destination share the same dense array.
                carrySum += mulAccum(b, 0, 5, b, 0, 1, 8);
            }
            let hoisted = 0;
            for (let r = 0; r < rounds; ++r) {
                hoisted += scaleWithHoisted(b, 16);
            }
            return carrySum + ':' + hoisted + ':' + b[0] + ',' + b[7] + ',' + b[15];
        }

        const src = new Array(16);
        const dst = new Array(16);
        for (let i = 0; i < 16; ++i) {
            src[i] = (i + 1) * 131;
            dst[i] = i * 7;
        }

        // Compile the inner kernel before driver can inline both loops.
        for (let t = 0; t < 16; ++t) scaleWithHoisted(src, 16);
        let warm = '';
        for (let t = 0; t < 24; ++t) {
            warm = driver(src, dst, 6);
        }
        warm;
    "#;
    let stats = differential(SOURCE, "13:15742373994:37470667,96964036,5885673");
    assert!(stats.entries >= 20, "{stats:?}");
    assert!(stats.direct >= 100, "{stats:?}");
    assert!(stats.loop_entries >= 100, "{stats:?}");
    assert!(stats.loop_iterations >= 1_000, "{stats:?}");
}

#[test]
fn optimized_loop_kernel_handles_overflow_storage_transition_oob_and_preemption() {
    const SOURCE: &str = r#"
        function sumAndScale(arr, n, factor) {
            let acc = 0;
            let i = 0;
            while (i < n) {
                acc = acc + arr[i] * factor;
                i++;
            }
            return acc;
        }

        function runAll(arr, n, factor) {
            return sumAndScale(arr, n, factor);
        }

        const ints = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let warm = 0;
        for (let t = 0; t < 64; ++t) {
            warm += runAll(ints, 12, 2);
        }

        // Trigger int32 overflow inside the optimized loop kernel so it widens to f64.
        const big = [1000000000, 1000000000, 1000000000, 1000000000];
        let overflowed = 0;
        for (let t = 0; t < 32; ++t) {
            overflowed = runAll(big, 4, 3);
        }

        // Transition storage from DenseI32 -> DenseF64.
        const floats = [1, 2, 3, 4, 5, 6];
        floats[2] = 2.5;
        let floatSum = 0;
        for (let t = 0; t < 32; ++t) {
            floatSum = runAll(floats, 6, 2);
        }

        // Out-of-bounds read produces undefined -> NaN arithmetic, exiting the kernel cleanly.
        const oob = runAll(ints, 14, 1);

        // Holey array exits the kernel and resumes in boxed execution.
        const holey = [1, 2, , 4];
        const holeResult = runAll(holey, 4, 1);

        [warm, overflowed, floatSum, Number.isNaN(oob), Number.isNaN(holeResult)].join('|');
    "#;
    let stats = differential(SOURCE, "9984|12000000000|41|true|true");
    assert!(stats.loop_entries >= 40, "{stats:?}");
    assert!(stats.loop_iterations >= 500, "{stats:?}");

    // Deterministic mid-kernel preemption via InterruptHandle from an optimizing caller.
    let mut optimized = Context::builder().jit(true).build().expect("JIT context");
    let mut tier = Tier::new(8, true).expect("host optimizer");
    tier.collect = true;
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
            function spin(limit) {
                let s = 0;
                for (let i = 0; i < limit; ++i) {
                    s += i & 7;
                }
                return s;
            }
            function callSpin(limit) {
                return spin(limit);
            }
            let warm = 0;
            for (let t = 0; t < 64; ++t) {
                warm += callSpin(32);
            }
            warm;
            "#,
        ))
        .expect("warm spin");
    let before = optimized.jit_stats().expect("stats").optimizing;
    assert!(before.loop_entries >= 10, "{before:?}");

    // Leave a small positive countdown so the optimizing caller enters the loop kernel
    // and hits Failure::Preempt mid-loop, then unwinds cleanly with an interrupt error.
    interrupt.interrupt();
    optimized.preemption_countdown = 16;
    let err = optimized
        .eval(Source::from_bytes("callSpin(100000)"))
        .expect_err("preempted spin must fail");
    assert!(err.to_string().contains("Interrupt"), "{err}");
    let after = optimized.jit_stats().expect("stats").optimizing;
    assert!(
        after.loop_entries > before.loop_entries,
        "{before:?} -> {after:?}"
    );
}

#[test]
fn indexed_reads_of_ordinary_objects_do_not_prove_array_layout() {
    let stats = differential(
        r#"
        function read(list, i) {
            const item = list[i];
            return item.id + list.length + list[1 - i].id;
        }
        function drive(list, i) { try { return read(list, i); } finally {} }
        const a = {id: 2}, b = {id: 3};
        const writable = { sentinel: 77, length: 2, 0: a, 1: b };
        const readonly = { sentinel: 88, length: 2 };
        for (const [key, value] of [[0, a], [1, b]]) {
            Object.defineProperty(readonly, key, {value, configurable: true, enumerable: true});
        }
        const lists = [writable, readonly, [a, b]];
        let sum = 0;
        for (let i = 0; i < 192; ++i) sum += drive(lists[i % 3], i & 1);
        String(sum);
        "#,
        "1344",
    );
    assert!(stats.entries > 128 && stats.exits < 8, "{stats:?}");
}

#[test]
fn indexed_read_does_not_authorize_a_write_to_a_read_only_element() {
    differential(
        r#"
        function update(list, i) {
            "use strict";
            const value = list[i];
            list[i] = value + 1;
        }
        function attempt(list) {
            try { update(list, 0); } catch (e) { return e.name; }
        }
        const writable = [0];
        for (let i = 0; i < 128; ++i) attempt(writable);
        const results = [writable[0]];
        for (const list of [[], {length: 1}]) {
            Object.defineProperty(list, 0, {value: 42, configurable: true, enumerable: true});
            results.push(attempt(list), list[0]);
        }
        results.join(",");
        "#,
        "128,TypeError,42,TypeError,42",
    );
}

#[test]
fn indexed_reads_recheck_getters_holes_and_exotic_receivers() {
    differential(
        r#"
        function get(list, i) { return list[i]; }
        function drive(o) { try { return get(o, 0); } finally {} }
        const list = { 0: 7, 1: 9 };
        for (let i = 0; i < 128; ++i) drive(list);
        const calls = [];
        const proxy = new Proxy(list, { get(o, k) { calls.push(k); return 11; } });
        const trapped = drive(proxy);
        Object.defineProperty(list, 0, {
            get() { calls.push("own"); return 13; }, configurable: true
        });
        const own = drive(list);
        delete list[0];
        Object.setPrototypeOf(list, { get 0() { calls.push("proto"); return 17; } });
        [trapped, own, drive(list), drive(new Uint8Array([19])), drive(Object("x")),
         calls.join()].join("|");
        "#,
        "11|13|17|19|x|0,own,proto",
    );
}

#[test]
fn indexed_writes_handle_append_reverse_fill_and_descriptor_guards() {
    const SOURCE: &str = r#"
        function fillForward(arr, n) {
            for (let i = 0; i < n; ++i) {
                arr[i] = i * 3 + 1;
            }
            return arr.length;
        }

        function fillReverse(arr, n) {
            let i = n;
            while (--i >= 0) {
                arr[i] = i + 10;
            }
            return arr[0] + arr[n - 1] + arr.length;
        }

        function writeAt(arr, idx, val) {
            arr[idx] = val;
            return arr[idx];
        }

        function strictWriteAt(arr, idx, val) {
            'use strict';
            arr[idx] = val;
            return arr[idx];
        }

        function readAt(arr, idx) {
            return arr[idx];
        }

        // Warm forward append, reverse hole-creating fill, and primitive/object indexed reads.
        let forwardLen = 0;
        let reverseSum = 0;
        let readSum = 0;
        const objs = [{ v: 1 }, { v: 2 }, { v: 3 }];
        const floats = [1.5, 2.5, 3.5];
        for (let t = 0; t < 48; ++t) {
            const a = [];
            forwardLen = fillForward(a, 12);
            readSum += readAt(a, 5);
            readSum += readAt(floats, 1);
            readSum += readAt(objs, 2).v;
            const b = [];
            reverseSum = fillReverse(b, 10);
        }

        // Non-writable length must reject growing writes (throwing in strict mode).
        const fixedLen = [1, 2];
        Object.defineProperty(fixedLen, 'length', { writable: false });
        let strictLenErr = false;
        try {
            strictWriteAt(fixedLen, 2, 99);
        } catch (e) {
            strictLenErr = e instanceof TypeError;
        }
        writeAt(fixedLen, 2, 99);
        const fixedLenAfter = fixedLen.length + ':' + (2 in fixedLen);

        // Non-extensible array must not grow.
        const sealed = [10, 20];
        Object.preventExtensions(sealed);
        writeAt(sealed, 2, 30);
        const sealedAfter = sealed.length + ':' + (2 in sealed);

        // Inherited setter on Array.prototype must run when filling a hole.
        let setterCalls = 0;
        let setterVal = 0;
        Object.defineProperty(Array.prototype, 3, {
            configurable: true,
            set(v) {
                setterCalls += 1;
                setterVal = v;
            },
        });
        const protoArr = [];
        writeAt(protoArr, 3, 777);
        delete Array.prototype[3];

        [
            forwardLen,
            reverseSum,
            readSum,
            strictLenErr,
            fixedLenAfter,
            sealedAfter,
            setterCalls,
            setterVal,
            3 in protoArr,
        ].join('|');
    "#;
    let stats = differential(SOURCE, "12|39|1032|true|2:false|2:false|1|777|false");
    assert!(stats.entries >= 60, "{stats:?}");
}

#[test]
fn wide_register_functions_and_looping_call_chains_reclaim_roots_cleanly() {
    const SOURCE: &str = r#"
        // Keep more than 32 locals live across a loop and a deopt.
        function wideLocals(x, triggerDeopt) {
            let a0 = x + 1, a1 = x + 2, a2 = x + 3, a3 = x + 4;
            let a4 = x + 5, a5 = x + 6, a6 = x + 7, a7 = x + 8;
            let b0 = a0 + a1, b1 = a2 + a3, b2 = a4 + a5, b3 = a6 + a7;
            let b4 = b0 + 1, b5 = b1 + 2, b6 = b2 + 3, b7 = b3 + 4;
            let c0 = b4 + b5, c1 = b6 + b7, c2 = a0 + b0, c3 = a1 + b1;
            let c4 = a2 + b2, c5 = a3 + b3, c6 = a4 + b4, c7 = a5 + b5;
            let d0 = a6 + b6, d1 = a7 + b7, d2 = c0 + c1, d3 = c2 + c3;
            let d4 = c4 + c5, d5 = c6 + c7, d6 = d0 + d1, d7 = d2 + d3;
            let sum = 0;
            for (let i = 0; i < 8; ++i) {
                sum += (a0 + a7 + b0 + b7 + c0 + c7 + d0 + d7) & 0xff;
            }
            if (triggerDeopt) {
                // Force an unoptimized path after the loop while all locals are still live.
                sum += Number('' + x);
            }
            return sum + a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
                + b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7
                + c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7
                + d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7;
        }

        // Chained looping native calls that borrow/root >256 objects per outer call,
        // exercising call-boundary root reclamation without overflowing MAX_ROOTS.
        function leafLoop(box, count) {
            let acc = 0;
            for (let i = 0; i < count; ++i) {
                acc += box.nested.value + box.items[i & 3].tag;
            }
            return acc;
        }

        function outerLoop(box, outerCount) {
            let total = 0;
            for (let j = 0; j < outerCount; ++j) {
                total += leafLoop(box, 6);
            }
            return total;
        }

        let wideWarm = 0;
        for (let t = 0; t < 48; ++t) {
            wideWarm += wideLocals(t, false);
        }
        const wideDeopt = wideLocals(11, true);

        const box = {
            nested: { value: 5 },
            items: [{ tag: 1 }, { tag: 2 }, { tag: 3 }, { tag: 4 }],
        };
        let chainSum = 0;
        for (let t = 0; t < 24; ++t) {
            // Each inner call repeatedly borrows nested objects.
            chainSum += outerLoop(box, 120);
        }

        [wideWarm, wideDeopt, chainSum].join('|');
    "#;
    let stats = differential(SOURCE, "188960|3342|123840");
    assert!(stats.entries >= 60, "{stats:?}");
    assert!(stats.direct >= 100, "{stats:?}");
}

#[test]
fn shape_transitioning_property_stores_and_ordinary_set_guards() {
    const SOURCE: &str = r#"
        function addTag(obj, v) {
            obj.tag = v;
            return obj.tag;
        }
        function addTagStrict(obj, v) {
            'use strict';
            obj.tag = v;
            return obj.tag;
        }

        // Warm up addTag with polymorphic source shapes so transitions stay hot
        // without retiring the compiled artifact.
        let sum = 0;
        for (let i = 0; i < 60; ++i) {
            const a = { a: i };
            const b = { b: i, c: i + 1 };
            const c = { d: i, e: i + 2, f: i + 3 };
            sum += addTag(a, i) + addTag(b, i + 1) + addTag(c, i + 2);
            // Overwrite already-added property on same shape.
            sum += addTag(a, 1);
            // Warm up strict variant too.
            const s = { k: i };
            sum += addTagStrict(s, 2);
        }

        // Cold transition: function warmed with already-having-prop objects,
        // then sees fresh objects without `cold` (cold IC transition).
        function setCold(obj, v) {
            obj.cold = v;
            return obj.cold;
        }
        const existing = { cold: 0 };
        for (let i = 0; i < 40; ++i) setCold(existing, i);
        let coldSum = 0;
        for (let i = 0; i < 20; ++i) {
            const fresh = { x: i };
            coldSum += setCold(fresh, i + 5);
        }

        // Writable prototype data property is shadowed with an own property.
        const writableProto = { tag: 99 };
        const child = Object.create(writableProto);
        addTag(child, 42);
        const shadowRes = Object.prototype.hasOwnProperty.call(child, 'tag') + ':' + child.tag + ':' + writableProto.tag;

        // Non-extensible object: sloppy ignores, strict throws TypeError.
        const sealed = Object.preventExtensions({ a: 1 });
        addTag(sealed, 7);
        let nonExtStrictThrew = false;
        try {
            addTagStrict(sealed, 7);
        } catch (e) {
            nonExtStrictThrew = e instanceof TypeError;
        }
        const nonExtRes = ('tag' in sealed) + ':' + nonExtStrictThrew;

        // Prototype setter must be invoked instead of adding an own property.
        let setterCalls = 0;
        let setterVal = 0;
        const setterProto = {};
        Object.defineProperty(setterProto, 'tag', {
            set(v) { setterCalls++; setterVal = v; },
            get() { return setterVal; },
        });
        const setterChild = Object.create(setterProto);
        addTag(setterChild, 123);
        const setterRes =
            Object.prototype.hasOwnProperty.call(setterChild, 'tag') + ':' + setterCalls + ':' + setterVal;

        // Read-only prototype data property: sloppy refuses to shadow, strict throws.
        const roProto = {};
        Object.defineProperty(roProto, 'tag', { value: 55, writable: false });
        const roChild = Object.create(roProto);
        addTag(roChild, 999);
        let roStrictThrew = false;
        try {
            addTagStrict(roChild, 999);
        } catch (e) {
            roStrictThrew = e instanceof TypeError;
        }
        const roRes =
            Object.prototype.hasOwnProperty.call(roChild, 'tag') + ':' + roChild.tag + ':' + roStrictThrew;

        // Getter-only prototype property: sloppy ignores, strict throws.
        const getOnlyProto = {};
        Object.defineProperty(getOnlyProto, 'tag', { get() { return 77; } });
        const getOnlyChild = Object.create(getOnlyProto);
        addTag(getOnlyChild, 888);
        let getOnlyStrictThrew = false;
        try {
            addTagStrict(getOnlyChild, 888);
        } catch (e) {
            getOnlyStrictThrew = e instanceof TypeError;
        }
        const getOnlyRes =
            Object.prototype.hasOwnProperty.call(getOnlyChild, 'tag') + ':' + getOnlyChild.tag + ':' + getOnlyStrictThrew;

        // Proxy in prototype chain must deopt to run its set trap.
        let proxyTrapped = false;
        const proxyProto = new Proxy({}, {
            set(target, prop, value) {
                proxyTrapped = (prop === 'tag' && value === 321);
                return true;
            },
        });
        const proxyChild = Object.create(proxyProto);
        addTag(proxyChild, 321);
        const proxyRes = Object.prototype.hasOwnProperty.call(proxyChild, 'tag') + ':' + proxyTrapped;

        [sum, coldSum, shadowRes, nonExtRes, setterRes, roRes, getOnlyRes, proxyRes].join('|');
    "#;
    let stats = differential(
        SOURCE,
        "5670|290|true:42:99|false:true|false:1:123|false:55:true|false:77:true|false:true",
    );
    assert!(stats.compiled >= 3, "{stats:?}");
    assert!(stats.entries >= 150, "{stats:?}");
    // Only the guarded edge cases (non-extensible, setter, read-only, getter-only, proxy proto) should exit.
    assert!(stats.exits <= 12, "{stats:?}");
}

#[test]
fn float_remainder_preserves_js_semantics_without_retiring() {
    const SOURCE: &str = r#"
        function rem(a, b) {
            return a % b;
        }
        function wrapUp(t) {
            t = t % 2.0;
            if (t < -1) t += 2.0;
            if (t >= 1) t -= 2.0;
            return t;
        }
        let acc = 0;
        for (let i = 0; i < 60; ++i) {
            acc += wrapUp(i * 0.37 - 5.0);
            acc += rem(i + 0.5, 2.0);
        }
        const edgeCases = [
            Object.is(rem(-4, 2), -0),
            Object.is(rem(-0, 2), -0),
            Object.is(rem(-4.0, -2.0), -0),
            Object.is(rem(4.0, -2.0), 0),
            Object.is(rem(-2147483648, -1), -0),
            rem(5, -2),
            rem(-5, 2),
            rem(5.5, 2.0),
            rem(-5.5, 2.0),
            Number.isNaN(rem(5, 0)),
            Number.isNaN(rem(5.5, -0)),
            Number.isNaN(rem(Infinity, 2)),
            Number.isNaN(rem(-Infinity, 2)),
            Number.isNaN(rem(NaN, 2)),
            Number.isNaN(rem(2, NaN)),
            rem(5.25, Infinity),
            Object.is(rem(-0, Infinity), -0),
            rem('5', 2),
        ].join(',');
        Math.round(acc * 1000) + '|' + edgeCases;
    "#;
    let stats = differential(
        SOURCE,
        "60900|true,true,true,true,true,1,-1,1.5,-1.5,true,true,true,true,true,true,5.25,true,1",
    );
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.entries >= 100, "{stats:?}");
    // Only the final non-number `'5' % 2` call should exit.
    assert!(stats.exits <= 2, "{stats:?}");
}

#[test]
fn object_and_array_literals_and_string_concat_run_natively_including_recursion() {
    const SOURCE: &str = r#"
        function generatePayloadTree(depth, tag) {
            if (depth == 0) {
                return {
                    array: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                    string: 'String for key ' + tag + ' in leaf node',
                };
            }
            return {
                left: generatePayloadTree(depth - 1, tag),
                right: generatePayloadTree(depth - 1, tag),
            };
        }

        function countLeaves(node, depth) {
            if (depth === 0) return node.array.length;
            return countLeaves(node.left, depth - 1) + countLeaves(node.right, depth - 1);
        }

        function makeObjWithDup(x, y) {
            return { a: x, b: y, a: x + y };
        }

        function concatMixed(a, b) {
            return a + b;
        }

        // Warm up recursive object/array literal construction + string concat.
        let total = 0;
        let sample = '';
        for (let i = 0; i < 20; ++i) {
            const tree = generatePayloadTree(3, String(i));
            total += countLeaves(tree, 3);
            if (i === 19) sample = tree.left.right.left.string;
        }

        // Depth 6 allocates >256 roots across 64 leaves, exercising root reclamation.
        const deep = generatePayloadTree(6, 'deep');
        const deepCount = countLeaves(deep, 6);

        // DefineOwnPropertyByName must NOT invoke a setter installed on Object.prototype.
        let protoSetterCalls = 0;
        Object.defineProperty(Object.prototype, 'protoTrapProp', {
            configurable: true,
            set() { protoSetterCalls++; },
            get() { return -1; },
        });
        function makeTrapObj(v) {
            return { protoTrapProp: v };
        }
        let trapSum = 0;
        for (let i = 0; i < 30; ++i) {
            trapSum += makeTrapObj(i).protoTrapProp;
        }
        delete Object.prototype.protoTrapProp;

        // Duplicate literal keys and string+int32 / int32+string / object coercion.
        let dupSum = 0;
        let concatOut = '';
        for (let i = 0; i < 30; ++i) {
            const o = makeObjWithDup(i, 10);
            dupSum += o.a + o.b;
            concatOut = concatMixed(concatMixed('k', i), concatMixed(i, 'v'));
        }
        const coerced = concatMixed('obj:', { toString() { return 'ok'; } });

        [total, sample, deepCount, protoSetterCalls, trapSum, dupSum, concatOut, coerced].join('|');
    "#;
    let stats = differential(
        SOURCE,
        "1600|String for key 19 in leaf node|640|0|435|1035|k2929v|obj:ok",
    );
    assert!(stats.compiled >= 4, "{stats:?}");
    assert!(stats.entries >= 80, "{stats:?}");
    assert!(stats.direct + stats.inlined >= 700, "{stats:?}");
    assert!(stats.inlined >= 300, "{stats:?}");
    // Only the final object-coercion `concatMixed('obj:', { toString() ... })` should exit.
    assert!(stats.exits <= 2, "{stats:?}");
}

#[test]
fn fast_apply_forward_class_create_construct_and_edge_cases() {
    const SOURCE: &str = r#"
        const Class = {
            create() {
                return function () {
                    this.initialize.apply(this, arguments);
                };
            },
            createReturning() {
                return function () {
                    return this.initialize.apply(this, arguments);
                };
            },
        };

        const Vector = Class.create();
        Vector.prototype = {
            x: 0,
            y: 0,
            z: 0,
            initialize(x, y, z) {
                this.x = x ? x : 0;
                this.y = y ? y : 0;
                this.z = z ? z : 0;
            },
        };

        const Color = Class.create();
        Color.prototype = {
            r: 0,
            g: 0,
            b: 0,
            initialize(r, g, b) {
                if (!r) r = 0;
                if (!g) g = 0;
                if (!b) b = 0;
                this.r = r;
                this.g = g;
                this.b = b;
            },
        };

        // Non-returning wrapper MUST ignore an object returned by initialize.
        const IgnoreReturn = Class.create();
        IgnoreReturn.prototype = {
            initialize(v, override) {
                this.v = v;
                return override;
            },
        };

        // Returning wrapper MUST return an object returned by initialize, or `this` for primitives.
        const ForwardReturn = Class.createReturning();
        ForwardReturn.prototype = {
            initialize(v, override) {
                this.v = v;
                return override;
            },
        };

        function makeVec(a, b, c) {
            return new Vector(a, b, c);
        }
        function makeCol(a, b, c) {
            return new Color(a, b, c);
        }
        function makeIgnored(v, o) {
            return new IgnoreReturn(v, o);
        }
        function makeForwarded(v, o) {
            return new ForwardReturn(v, o);
        }

        // Warm up Class.create() constructors (multiple classes sharing one wrapper CodeBlock).
        let warm = 0;
        for (let i = 0; i < 60; ++i) {
            const v = makeVec(i, i + 1, i + 2);
            const c = makeCol(i, 0, 2);
            warm += v.x + v.y + v.z + c.r + c.g + c.b;
        }

        // Verify return-value semantics of non-returning vs returning ApplyForward wrappers.
        const sentinel = { tag: 999 };
        let ignOk = true;
        let fwdObjOk = true;
        let fwdPrimOk = true;
        for (let i = 0; i < 30; ++i) {
            const a = makeIgnored(i, sentinel);
            if (a === sentinel || a.v !== i || !(a instanceof IgnoreReturn)) ignOk = false;
            const b = makeForwarded(i, sentinel);
            if (b !== sentinel) fwdObjOk = false;
            const c = makeForwarded(i, 42);
            if (c.v !== i || !(c instanceof ForwardReturn)) fwdPrimOk = false;
        }
        const returnRes = ignOk + ':' + fwdObjOk + ':' + fwdPrimOk;

        // Mutated prototype object and non-object prototype fallback.
        const savedProto = Vector.prototype;
        Vector.prototype = {
            initialize(x, y, z) {
                this.x = x * 10;
                this.y = y * 10;
                this.z = z * 10;
            },
        };
        const mutatedVec = makeVec(1, 2, 3);
        const mutatedRes = (mutatedVec instanceof Vector) + ':' + mutatedVec.x + ':' + mutatedVec.y;
        Vector.prototype = savedProto;

        // Getter on initialize must be invoked rather than bypassed.
        let getterHits = 0;
        const getterProto = {};
        Object.defineProperty(getterProto, 'initialize', {
            get() {
                getterHits++;
                return function (x) { this.x = x + 100; };
            },
        });
        Vector.prototype = getterProto;
        const getterVec = makeVec(5, 0, 0);
        const getterRes = getterHits + ':' + getterVec.x;
        Vector.prototype = savedProto;

        // Proxy prototype must trap property reads.
        let proxyGets = 0;
        Vector.prototype = new Proxy(savedProto, {
            get(target, prop, receiver) {
                if (prop === 'initialize') proxyGets++;
                return Reflect.get(target, prop, receiver);
            },
        });
        const proxyVec = makeVec(2, 3, 4);
        const proxyRes = proxyGets + ':' + proxyVec.x + ':' + proxyVec.z;
        Vector.prototype = savedProto;

        // Overridden Function.prototype.apply must be respected.
        const savedApply = Function.prototype.apply;
        let customApplyHits = 0;
        Function.prototype.apply = function (thisArg, args) {
            customApplyHits++;
            return savedApply.call(this, thisArg, [args[0] + 50, args[1], args[2]]);
        };
        const applyVec = makeVec(1, 2, 3);
        Function.prototype.apply = savedApply;
        const applyRes = customApplyHits + ':' + applyVec.x;

        // `new.target` inside `initialize` (called via `.apply`) must be undefined.
        const NewTargetClass = Class.create();
        NewTargetClass.prototype = {
            initialize(x) {
                this.x = x;
                this.nt = new.target === undefined;
            },
        };
        function makeNT(x) { return new NewTargetClass(x); }
        let ntOk = true;
        for (let i = 0; i < 20; ++i) {
            const inst = makeNT(i);
            if (!inst.nt || inst.x !== i) ntOk = false;
        }

        // Runtime exception inside pure initialize (null deref) must unwind cleanly.
        const ReadClass = Class.create();
        ReadClass.prototype = {
            initialize(obj) {
                this.val = obj.val;
            },
        };
        function makeRead(o) { return new ReadClass(o); }
        let readSum = 0;
        for (let i = 0; i < 20; ++i) readSum += makeRead({ val: i }).val;
        let threwTypeErr = false;
        try {
            makeRead(null);
        } catch (e) {
            threwTypeErr = e instanceof TypeError;
        }

        [warm, returnRes, mutatedRes, getterRes, proxyRes, applyRes, ntOk, readSum, threwTypeErr].join('|');
    "#;
    let stats = differential(
        SOURCE,
        "7380|true:true:true|true:10:20|1:105|1:2:4|1:51|true|190|true",
    );
    assert!(stats.constructor_calls >= 100, "{stats:?}");
}

#[test]
fn non_materializing_constructors_compile_in_loops_and_respect_invalidation() {
    const SOURCE: &str = r#"
        const Class = {
            create() {
                return function () {
                    this.initialize.apply(this, arguments);
                };
            },
        };

        // Direct final-shape constructor with forward branches (like Color/Vector).
        function Pair(a, b) {
            if (!a) a = 1;
            this.a = a;
            this.b = b ? b : 2;
        }

        // ApplyForward final-shape constructor with nested construction.
        const Vec = Class.create();
        Vec.prototype = {
            x: 0,
            y: 0,
            z: 0,
            initialize(x, y, z) {
                this.x = x ? x : 0;
                this.y = y ? y : 0;
                this.z = z ? z : 0;
            },
        };
        const Box = Class.create();
        Box.prototype = {
            initialize(n) {
                this.vec = new Vec(n, n + 1, n + 2);
                this.tag = n;
            },
        };

        function runDirect(n) {
            let sum = 0;
            for (let i = 0; i < n; ++i) {
                const p = new Pair(i, i * 2);
                sum += p.a + p.b;
            }
            return sum;
        }

        function runClassAndArray(n) {
            let sum = 0;
            for (let i = 0; i < n; ++i) {
                const b = new Box(i);
                const a0 = new Array();
                const a1 = new Array(3);
                const a2 = new Array("k");
                sum += b.vec.x + b.vec.y + b.vec.z + a0.length + a1.length + a2.length;
            }
            return sum;
        }

        let directSum = 0;
        let classSum = 0;
        for (let r = 0; r < 24; ++r) {
            directSum += runDirect(12);
            classSum += runClassAndArray(12);
        }

        // Installing a setter on Pair.prototype must invalidate ChainCell.
        let setterCalls = 0;
        Object.defineProperty(Pair.prototype, "a", {
            set(v) {
                setterCalls += v;
            },
            configurable: true,
        });
        const afterSetter = runDirect(4);
        delete Pair.prototype.a;

        // Installing a non-writable property on Pair.prototype must block own write.
        Object.defineProperty(Pair.prototype, "b", {
            value: 99,
            writable: false,
            configurable: true,
        });
        const afterReadOnly = runDirect(4);
        delete Pair.prototype.b;

        // Overriding Vec.prototype.initialize must invalidate ApplyForward ChainCell.
        const savedInit = Vec.prototype.initialize;
        Vec.prototype.initialize = function (x, y, z) {
            this.x = x + 100;
            this.y = y;
            this.z = z;
        };
        const afterMutatedInit = runClassAndArray(2);
        Vec.prototype.initialize = savedInit;

        // Overriding Function.prototype.apply must invalidate fn_proto_chain ChainCell.
        const savedApply = Function.prototype.apply;
        let applyIntercepts = 0;
        Function.prototype.apply = function (thisArg, args) {
            applyIntercepts++;
            return savedApply.call(this, thisArg, args);
        };
        const afterApply = runClassAndArray(2);
        Function.prototype.apply = savedApply;

        [
            directSum,
            classSum,
            setterCalls,
            Number.isNaN(afterSetter),
            afterReadOnly,
            afterMutatedInit,
            applyIntercepts,
            afterApply,
        ].join("|");
    "#;
    let stats = differential(SOURCE, "4824|6768|7|true|403|217|4|17");
    assert!(stats.constructor_calls >= 300, "{stats:?}");
    assert_eq!(stats.materialized_calls, 0, "{stats:?}");
}

#[test]
fn shared_literal_reads_stay_in_optimized_loops() {
    let stats = differential(
        r#"
        function make() { return [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; }
        function sum(a) {
            let s = 0;
            for (let i = 0; i < 100; i++) s += a[i % 10];
            return s;
        }
        function drive(a) { try { return sum(a); } finally {} }
        let total = 0;
        for (let i = 0; i < 128; i++) total += drive(make());
        String(total);
        "#,
        "70400",
    );
    assert!(stats.loop_iterations > 8000, "{stats:?}");
}

#[test]
fn shared_literal_mutations_are_isolated_across_aliases_and_nested_arrays() {
    let stats = differential(
        r#"
        function make() { return [1, 2, 3, 4]; }
        function field(n) { return { values: [1, 2, 3, 4], extra: n }; }
        function leaf(s) { return { values: [1, 2, 3, 4], label: "[" + s + "]" }; }
        function put(b, v) { b[0] = v; }
        function change(a, b) { put(b, a[0] + 1); }
        function inc(a, b) {
            for (let i = 0; i < 128; ++i) b[0] = a[0] + 1;
        }
        function drive(a, b) { try { inc(a, b); } finally {} }
        const arrays = [], fields = [], leaves = [];
        for (let i = 0; i < 128; ++i) {
            arrays.push(make());
            fields.push(field(i).values);
            leaves.push(leaf("x").values);
            const warm = [1];
            drive(warm, warm);
            change(warm, warm);
        }
        for (const group of [arrays, fields, leaves]) {
            const a = group[100], b = group[101];
            if (a === b) throw Error("literal identity");
            drive(a, a);
            drive(a, b);
            if (a[0] !== 129 || b[0] !== 130) throw Error("aliased write");
            change(group[112], group[112]);
            if (group[112][0] !== 2) throw Error("inlined write");
            group[102].push(5);
            group[103].pop();
            group[104][1] = 1.5;
            group[105][2] = { value: 1 };
            delete group[106][1];
            group[107].length = 1;
            group[108].reverse();
            Object.defineProperty(group[109], 1, { value: 0, writable: false });
            Object.freeze(group[110]);
            if (group[102][4] !== 5 || group[103].length !== 3 || group[104][1] !== 1.5 ||
                group[105][2].value !== 1 || 1 in group[106] || 2 in group[107] ||
                group[108][0] !== 4 || group[109][1] !== 0 ||
                Reflect.set(group[110], 1, 0) || group[111].join() !== "1,2,3,4")
                throw Error("shared elements");
        }
        [make(), field(1).values, leaf("x").values].join(";");
        "#,
        "1,2,3,4;1,2,3,4;1,2,3,4",
    );
    assert!(
        stats.entries > 100 && stats.loop_iterations > 100 && stats.inlined > 0,
        "{stats:?}"
    );
}

#[test]
fn fused_i32_array_literals_intrinsics_and_holey_writes_under_gc() {
    const SOURCE: &str = r#"
        function generateTree(depth, tag) {
            if (depth === 0) {
                return {
                    array: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                    string: "leaf-" + String(tag) + "-ok",
                };
            }
            return {
                left: generateTree(depth - 1, tag),
                right: generateTree(depth - 1, tag),
            };
        }

        function exerciseIntrinsics(n) {
            const arr = [10, 20, 30];
            const holey = new Array(4);
            holey[2] = n;
            arr.push(n);
            const pow = Math.pow(2, 3);
            const flt = arr[1.0] + (arr[1.5] === undefined ? 1 : 0);
            const s = String(n) + ":" + String(-0) + ":" + String(null);
            return arr.length + arr[3] + holey[2] + pow + flt + s.length;
        }

        let intrinsicSum = 0;
        for (let i = 0; i < 32; ++i) {
            intrinsicSum += exerciseIntrinsics(i);
        }

        let leafSum = 0;
        let lastStr = "";
        for (let i = 0; i < 16; ++i) {
            const tree = generateTree(4, i);
            let cur = tree;
            while (cur.left) cur = cur.left;
            leafSum += cur.array.length + cur.array[0] + cur.array[9];
            lastStr = cur.string;
        }
        [intrinsicSum, leafSum, lastStr].join("|");
    "#;
    let stats = differential(SOURCE, "2326|304|leaf-15-ok");
    assert!(stats.entries >= 20, "{stats:?}");
    assert_eq!(stats.materialized_calls, 0, "{stats:?}");
}

#[test]
fn captured_closure_writes_equality_and_multi_site_feedback_convergence() {
    const SOURCE: &str = r#"
        function makeCounter() {
            let count = 0;
            const fixed = 5;
            return function step(delta, mode) {
                count = count + delta;
                const eqChecks =
                    (NaN === NaN ? 1 : 0) +
                    (-0 === 0 ? 2 : 0) +
                    (null == undefined ? 4 : 0) +
                    ("abc" === "ab" + "c" ? 8 : 0) +
                    (mode !== "skip" ? 16 : 0);
                return count + fixed + eqChecks;
            };
        }

        function f1(x) { return x + 1; }
        function f2(x) { return x + 2; }
        function f3(x) { return x + 3; }
        function f4(x) { return x + 4; }
        function f5(x) { return x + 5; }
        function f6(x) { return x + 6; }

        // Six sequential cold call sites behind progressive gates, like Sphere.intersect.
        function multiGate(k, x) {
            let acc = x;
            if (k >= 1) acc = f1(acc);
            if (k >= 2) acc = f2(acc);
            if (k >= 3) acc = f3(acc);
            if (k >= 4) acc = f4(acc);
            if (k >= 5) acc = f5(acc);
            if (k >= 6) acc = f6(acc);
            return acc;
        }

        const step = makeCounter();
        let counterSum = 0;
        for (let i = 0; i < 40; ++i) {
            counterSum += step(1, i % 5 === 0 ? "skip" : "run");
        }

        // Warm multiGate with k=0 first, then progressively unlock all 6 cold sites.
        let gateSum = 0;
        for (let k = 0; k <= 6; ++k) {
            for (let i = 0; i < 20; ++i) {
                gateSum += multiGate(k, 1);
            }
        }
        // After convergence, run many more calls to verify multiGate stays active.
        for (let i = 0; i < 80; ++i) {
            gateSum += multiGate(6, 1);
        }

        [counterSum, gateSum].join("|");
    "#;
    let stats = differential(SOURCE, "2092|3020");
    assert!(stats.entries >= 100, "{stats:?}");
    assert!(stats.direct + stats.inlined >= 200, "{stats:?}");
}

#[test]
fn global_value_cse_and_invalidation_across_writes_and_calls() {
    const SOURCE: &str = r#"
        var G_BASE = 10;
        let G_STEP = 3;

        function bumpGlobals(delta) {
            G_BASE = G_BASE + delta;
            G_STEP = G_STEP + 1;
            return G_BASE;
        }

        function useGlobals(n, mutate) {
            let sum = 0;
            let i = 0;
            while (i < n) {
                sum += G_BASE + G_BASE + G_STEP + G_STEP;
                i += 1;
            }
            const beforeWrite = G_BASE + G_STEP;
            if (mutate === 1) {
                G_BASE = G_BASE + 5;
            } else if (mutate === 2) {
                bumpGlobals(2);
            }
            const afterWrite = G_BASE + G_STEP;
            return sum + beforeWrite + afterWrite;
        }

        let acc = 0;
        for (let i = 0; i < 40; ++i) {
            acc += useGlobals(4, i % 10 === 0 ? 1 : (i % 10 === 5 ? 2 : 0));
        }
        [acc, G_BASE, G_STEP].join("|");
    "#;
    let stats = differential(SOURCE, "12312|38|7");
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn unboxed_ssa_arithmetic_overflow_neg_zero_nan_and_loop_phis() {
    const SOURCE: &str = r#"
        function compute(n, seed, deoptFlag) {
            let iv = seed | 0;
            let fv = 0.5;
            let flag = (seed & 1) === 0;
            let i = 0;
            while (i < n) {
                iv = (iv + i) | 0;
                fv = fv + 1.25;
                flag = !flag;
                i += 1;
            }
            // Exercise i32 overflow -> f64, -0, NaN, and cold deopt out of unboxed regs.
            const zero = seed - seed;
            const big = 2147483647 + (seed & 3);
            const negZero = -1 * zero;
            const nanVal = zero / zero;
            let extra = 0;
            if (deoptFlag) {
                // Force cold deopt while unboxed registers iv, fv, flag are live.
                extra = Object.is(negZero, -0) ? 100 : 0;
            }
            const flags =
                (flag ? 1 : 0) +
                (1 / negZero < 0 ? 2 : 0) +
                (nanVal === nanVal ? 4 : 0);
            return iv + fv + (big - 2147483647) * 1000 + flags * 10000 + extra;
        }

        let acc = 0;
        let last = 0;
        for (let i = 0; i < 60; ++i) {
            last = compute(8, i, i === 59);
            acc += last;
        }
        acc + "|" + last;
    "#;
    let stats = differential(SOURCE, "1594180|23197.5");
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 30, "{stats:?}");
}

#[test]
fn function_prototype_call_fast_dispatch_and_general_direct_construct_deopt() {
    const SOURCE: &str = r#"
        function Base(a, b) {
            this.a = a;
            this.b = b;
            this.tag = "base";
        }

        function AltBase(a, b) {
            this.a = a * 2;
            this.b = b * 2;
            this.tag = "alt";
        }

        function Sub(a, b, mode) {
            if (mode === 0) {
                Base.call(this, a, b);
            } else {
                AltBase.call(this, a, b);
            }
            this.sum = this.a + this.b;
            if (mode === 2) {
                // Cold deopt inside general Direct constructor returning primitive:
                // CONSTRUCT semantics must still return `this`.
                return Object.keys(this).length;
            }
            if (mode === 3) {
                // Returning an object from a constructor must override `this`.
                return { a: 99, b: 1, sum: 100, tag: "override" };
            }
        }

        function make(a, b, mode) {
            return new Sub(a, b, mode);
        }

        let total = 0;
        for (let i = 0; i < 60; ++i) {
            const mode = i < 40 ? 0 : (i < 55 ? 1 : 0);
            const obj = make(i, 3, mode);
            total += obj.sum;
        }
        const deoptPrim = make(4, 5, 2);
        const deoptObj = make(4, 5, 3);
        [
            total,
            deoptPrim instanceof Sub,
            deoptPrim.sum,
            deoptPrim.tag,
            deoptObj instanceof Sub,
            deoptObj.sum,
            deoptObj.tag,
        ].join("|");
    "#;
    let stats = differential(SOURCE, "2700|true|18|alt|false|100|override");
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.entries >= 30, "{stats:?}");
}

#[test]
fn scalar_replacement_virtual_objects_methods_returns_aliasing_and_cold_deopt_identity() {
    const SOURCE: &str = r#"
        // Direct FinalShapeInit constructor
        function Vec(x, y, z) {
            this.x = x;
            this.y = y;
            this.z = z;
        }
        Vec.prototype.dot = function (other) {
            return this.x * other.x + this.y * other.y + this.z * other.z;
        };
        Vec.prototype.add = function (other) {
            return new Vec(this.x + other.x, this.y + other.y, this.z + other.z);
        };
        Vec.prototype.scale = function (k) {
            return new Vec(this.x * k, this.y * k, this.z * k);
        };

        // ApplyForward (Class.create-style) FinalShapeInit constructor
        const Class = {
            create() {
                return function () {
                    this.initialize.apply(this, arguments);
                };
            },
        };
        const Color = Class.create();
        Color.prototype = {
            initialize(r, g, b) {
                this.r = r;
                this.g = g;
                this.b = b;
            },
            luma() {
                return this.r * 2 + this.g * 3 + this.b;
            },
        };

        function checkAliasedAndColdDeopt(v, other, triggerDeopt) {
            // `v` and `other` alias the same virtual object in caller;
            // on cold deopt, materialized identity must satisfy `v === other`.
            if (triggerDeopt) {
                const same = (v === other);
                const keys = Object.keys(v).join(",");
                return (same ? 1000 : 0) + (keys === "x,y,z" ? 100 : 0) + v.x + v.y + v.z;
            }
            return v.dot(other);
        }

        function computeRay(i, triggerDeopt) {
            const a = new Vec(i, i + 1, i + 2);
            const b = new Vec(2, 3, 4);
            // Mutate virtual field in place, check truthiness/nullish folding,
            // chain virtual-returning methods, and pass aliased virtual args.
            a.x = a.x + 1;
            const guard = (a && a != null && !a === false) ? 1 : 0;
            const c = a.add(b).scale(2);
            const selfDot = checkAliasedAndColdDeopt(c, c, triggerDeopt);
            const col = new Color(i, i + 1, i + 2);
            return guard + selfDot + col.luma();
        }

        let warm = 0;
        for (let i = 0; i < 60; ++i) {
            warm += computeRay(i, false);
        }
        const deoptResult = computeRay(5, true);
        [warm, deoptResult].join("|");
    "#;
    let stats = differential(SOURCE, "1052220|1192");
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 30, "{stats:?}");
}

#[test]
fn inline_typeof_and_canonical_typename_equality() {
    const SOURCE: &str = r#"
        function classify(v) {
            if (typeof v === "undefined") return 1;
            if (typeof v === "boolean") return 2;
            if (typeof v === "number") return 3;
            if (typeof v === "string") return 4;
            if (typeof v === "object") return 5;
            if (typeof v === "function") return 6;
            if (typeof v === "symbol") return 7;
            if (typeof v === "bigint") return 8;
            return 99;
        }
        function negCheck(v) {
            let score = 0;
            if ("string" !== typeof v) score += 1;
            if (typeof v == "number") score += 2;
            if (typeof v != "boolean") score += 4;
            if (typeof v === "not-a-type") score += 8;
            return score;
        }
        const inputs = [undefined, true, 42, 3.5, "hi", null, {}, function() {}, Symbol("s"), 10n];
        let a = 0, b = 0;
        for (let r = 0; r < 40; ++r) {
            for (let i = 0; i < inputs.length; ++i) {
                a += classify(inputs[i]);
                b += negCheck(inputs[i]);
            }
        }
        a + ":" + b;
    "#;
    let stats = differential(SOURCE, "1760:1960");
    assert!(stats.compiled >= 2, "{stats:?}");
}

#[test]
fn closure_scope_mutual_recursion_and_interleaved_binding_batch() {
    const SOURCE: &str = r#"
        function Node(car, cdr) {
            this.car = car;
            this.cdr = cdr;
        }
        function walk(depth, seed, extra, scale, deoptFlag) {
            var k = seed + 1;
            var tag = extra;
            if (depth <= 0) {
                if (deoptFlag) {
                    return new Node(k + scale, tag);
                }
                return new Node(k, null);
            }
            var inner = function(step, acc) {
                var helper = function(n, cur) {
                    if (n <= 0) return cur;
                    var sub = walk(depth - 1, seed + n, tag, scale, deoptFlag);
                    return helper(n - 1, new Node(sub.car + cur.car, cur));
                };
                if (step <= 0) return acc;
                return inner(step - 1, helper(2, acc));
            };
            return inner(2, new Node(scale, null));
        }
        let sum = 0;
        for (let i = 0; i < 40; ++i) {
            const r = walk(3, i & 3, "x", 2, i === 39);
            sum += r.car;
        }
        String(sum);
    "#;
    let stats = differential(SOURCE, "19728");
    assert!(stats.compiled >= 3, "{stats:?}");
    assert!(stats.direct >= 100, "{stats:?}");
}

#[test]
fn loop_root_compaction_preserves_returned_global_and_indexed_objects_under_gc() {
    const SOURCE: &str = r#"
        var globalBox = { val: 1 };
        function Pair(a, b) {
            this.a = a;
            this.b = b;
        }
        function spinAndReturn(arr, n) {
            let cur = globalBox;
            let picked = arr[0];
            for (let i = 0; i < n; ++i) {
                const tmp = new Pair(i, cur.val);
                if ((i & 7) === 0) {
                    globalBox = { val: tmp.a + 1 };
                    cur = globalBox;
                    picked = arr[i & 3];
                }
            }
            return cur.val + picked.v;
        }
        const table = [{ v: 10 }, { v: 20 }, { v: 30 }, { v: 40 }];
        let total = 0;
        for (let iter = 0; iter < 50; ++iter) {
            total += spinAndReturn(table, 64);
        }
        String(total);
    "#;
    let stats = differential(SOURCE, "3350");
    assert!(stats.compiled >= 1, "{stats:?}");
}

#[test]
fn depth_capped_cold_promotion_and_fast_refresh() {
    const SOURCE: &str = r#"
        function leaf(n, acc) {
            if (n <= 0) return acc;
            var next = function(k, sum) {
                if (k <= 0) return sum;
                return leaf(n - 1, sum + k);
            };
            return next(2, acc + n);
        }
        function d8(x) { return leaf(4, x); }
        function d7(x) { return d8(x + 1); }
        function d6(x) { return d7(x + 1); }
        function d5(x) { return d6(x + 1); }
        function d4(x) { return d5(x + 1); }
        function d3(x) { return d4(x + 1); }
        function d2(x) { return d3(x + 1); }
        function d1(x) { return d2(x + 1); }
        let total = 0;
        for (let i = 0; i < 12; ++i) {
            total += d1(i);
        }
        String(total);
    "#;
    let mut ctx = Context::builder().jit(true).build().expect("JIT context");
    ctx.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    ctx.with_jit_backend_mut(|backend| {
        backend.optimizing = Tier::new(256, true);
    });
    let value = ctx.eval(Source::from_bytes(SOURCE)).expect("cold eval");
    assert_eq!(value.to_string(&mut ctx).expect("string"), "366");
    let stats = ctx
        .with_jit_backend_mut(|backend| backend.optimizing.as_ref().expect("tier").stats())
        .expect("backend");
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.direct >= 10, "{stats:?}");
}

#[test]
fn loop_method_guards_recheck_inlined_targets_and_receiver_shapes() {
    let stats = differential(
        r#"
        function Row(x) { this.x = x; }
        Row.prototype.read = function() { return this.x; };
        Row.prototype.at = function(i) { return this.read() + i; };
        Row.prototype.bias = function() { return 2; };
        function fold(rows, n, state) {
            state.entered++;
            let sum = 0;
            for (let i = 0; i < n; ++i) {
                const row = rows[i & 1];
                sum += row.at(i) + row.bias();
            }
            return sum;
        }
        const rows = [new Row(1), new Row(4)], state = {entered: 0};
        function drive(n) {
            try { return fold(rows, n, state); } catch (e) { return e.message; }
        }
        for (let i = 0; i < 80; ++i) drive(16);
        const before = drive(16);
        Row.prototype.read = function() { return this.x * 3; };
        const replaced = drive(16);
        rows[1].bias = function() { return 10; };
        const shadowed = drive(16);
        let hits = 0;
        Object.defineProperty(Row.prototype, "read", {
            get() { ++hits; throw Error("read"); }
        });
        [before, replaced, shadowed, drive(0), hits, drive(1), hits, state.entered].join(",");
        "#,
        "192,272,336,0,0,read,1,85",
    );
    assert!(
        stats.shape_dispatches > 1000 && stats.inlined > 1000,
        "{stats:?}"
    );
}

#[test]
fn loop_method_guards_exclude_writes_through_a_prototype_alias() {
    let stats = differential(
        r#"
        function first() { return 1; }
        function second() { return 10; }
        const proto = { value: first, left() { return 2; }, right() { return 3; } };
        const item = { __proto__: proto };
        function run(obj, alias, replacement) {
            let sum = 0;
            for (let i = 0; i < 16; i++) {
                sum += obj.left() + obj.value() + obj.right();
                if (i === 7) alias.value = replacement;
            }
            return sum;
        }
        function drive(f) { try { return run(item, proto, f); } finally {} }
        for (let i = 0; i < 80; ++i) drive(first);
        [drive(first), drive(second), drive(second), drive(first)].join(",");
        "#,
        "96,168,240,168",
    );
    assert!(stats.inlined > 1000 && stats.own_writes > 0, "{stats:?}");
}

#[test]
fn inherited_valid_mask_method_elision_invalidation_and_deopt() {
    const SOURCE: &str = r#"
        function Box(x, y) {
            this.x = x;
            this.y = y;
        }
        Box.prototype.getY = function() {
            return this.y;
        };
        Box.prototype.add = function(a, b) {
            if (a < 0) {
                return Number(a) + this.x + b;
            }
            return this.x + a + b;
        };
        Box.prototype.bump = function(delta) {
            if (delta === 999) {
                return Number(delta) + this.x;
            }
            return this.x + delta;
        };

        function runLoop(boxes, mutateAt, deoptAt) {
            let total = 0;
            for (let i = 0; i < 40; ++i) {
                const b = boxes[i & 3];
                const other = boxes[(i + 1) & 3];
                // Generalized method load: arguments include property load + nested call.
                total += b.add(other.x, b.getY());
                // Pure-push elidable method load with cold deopt inside inlined callee.
                const delta = i === deoptAt ? 999 : 1;
                total += b.bump(delta);
                if (i === mutateAt) {
                    Box.prototype.bump = function(d) { return this.x + d * 10; };
                }
            }
            return total;
        }

        const boxes = [new Box(1, 2), new Box(3, 4), new Box(5, 6), new Box(7, 8)];
        let sum = 0;
        for (let iter = 0; iter < 30; ++iter) {
            sum += runLoop(boxes, iter === 25 ? 20 : -1, iter === 22 ? 15 : -1);
        }
        String(sum);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.inlined >= 1000, "{stats:?}");
    assert!(stats.shape_dispatches >= 1000, "{stats:?}");
    assert!(stats.inherited_loads < stats.shape_dispatches, "{stats:?}");
}

#[test]
fn array_push_cached_proto_guard_invalidation() {
    const SOURCE: &str = r#"
        let protoHits = 0;
        function poisonProto() {
            Object.defineProperty(Array.prototype, "1", {
                set(v) { protoHits += v; },
                configurable: true,
            });
        }
        function pushBatch(n, poisonAt) {
            let sum = 0;
            const arr = [1];
            arr.push(2);
            for (let i = 0; i < n; ++i) {
                const local = [i];
                local.push(i + 1);
                local.push(i + 2);
                sum += local.length;
                if (i === poisonAt) {
                    poisonProto();
                }
            }
            return sum;
        }

        let total = 0;
        for (let iter = 0; iter < 40; ++iter) {
            total += pushBatch(20, iter === 35 ? 10 : -1);
            if (iter === 35) {
                delete Array.prototype[1];
            }
        }
        String(total + protoHits * 1000);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 10, "{stats:?}");
}

#[test]
fn const_receiver_property_chain_and_mutation_deopts() {
    const SOURCE: &str = r#"
        const NS = {
            Inner: {
                value: 7,
                factor: 3,
            },
            Unique: {
                a: 1,
                b: 2,
                dropMe: 3,
            },
        };
        // Force NS.Unique into a UniqueShape (dictionary mode).
        delete NS.Unique.dropMe;

        function readChain(alias, writeAlias) {
            let v = NS.Inner.value * NS.Inner.factor + NS.Unique.a;
            if (writeAlias) {
                alias.value = alias.value + 1;
            }
            return v + NS.Inner.value + NS.Unique.b;
        }

        let total = 0;
        for (let i = 0; i < 120; ++i) {
            if (i === 40) {
                // Value mutation on constant-receiver chain.
                NS.Inner.factor = 5;
            }
            if (i === 60) {
                // UniqueShape property mutation.
                NS.Unique.a = 11;
                NS.Unique.b = 13;
            }
            if (i === 80) {
                // Shape transition on Inner.
                NS.Inner.extra = 100;
            }
            if (i === 100) {
                // Rebind nested object on namespace.
                NS.Inner = { value: 20, factor: 2 };
            }
            total += readChain(NS.Inner, i === 50 || i === 90);
        }
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn speculative_ic_deopt_refresh_and_polymorphic_dispatch() {
    const SOURCE: &str = r#"
        function A(x) { this.x = x; this.tag = 1; }
        A.prototype.compute = function(k) { return this.x + k; };

        function B(x) { this.pad = 0; this.x = x; this.tag = 2; }
        B.prototype.compute = function(k) { return this.x * 2 + k; };

        function C(x) { this.a = 1; this.b = 2; this.x = x; this.tag = 3; }
        C.prototype.compute = function(k) { return this.x * 3 + k; };

        function D(x) { this.p = 1; this.q = 2; this.r = 3; this.x = x; this.tag = 4; }
        D.prototype.compute = function(k) { return this.x * 4 + k; };

        function E(x) { this.u = 1; this.v = 2; this.w = 3; this.z = 4; this.x = x; }
        E.prototype.compute = function(k) { return this.x * 5 + k; };

        function step(obj, delta) {
            obj.x = obj.x + delta;
            return obj.compute(obj.x);
        }

        const objs = [new A(1), new B(2), new C(3), new D(4), new E(5)];
        let sum = 0;
        // Phase 1: monomorphic (A only) -> installs speculative IC.
        for (let i = 0; i < 40; ++i) {
            sum += step(objs[0], 1);
        }
        // Phase 2: polymorphic (A, B) -> triggers IC deopt & refresh.
        for (let i = 0; i < 40; ++i) {
            sum += step(objs[i & 1], 1);
        }
        // Phase 3: megamorphic (A..E) -> triggers fallback/retirement cleanly.
        for (let i = 0; i < 60; ++i) {
            sum += step(objs[i % objs.length], 1);
        }
        String(sum);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 40, "{stats:?}");
}

#[test]
fn instanceof_rhs_valid_cache_invalidation_and_unique_shape() {
    const SOURCE: &str = r#"
        function Widget(v) {
            this.v = v;
        }
        function Other(v) {
            this.v = v;
        }
        function swapProto() {
            Widget.prototype = { swapped: true };
        }
        function checkBatch(items, swapDirectAt, swapCallAt) {
            let count = 0;
            for (let i = 0; i < items.length; ++i) {
                const item = items[i];
                if (item instanceof Widget) {
                    count += item.v;
                }
                if (i === swapDirectAt) {
                    Widget.prototype = { direct: true };
                }
                if (i === swapCallAt) {
                    swapProto();
                }
                if (item instanceof Widget) {
                    count += 1;
                }
            }
            return count;
        }

        const items = [];
        for (let i = 0; i < 20; ++i) {
            const w = new Widget(i + 1);
            if ((i & 3) === 0) {
                // Force UniqueShape on a subset of lhs instances.
                w.tmp = i;
                delete w.tmp;
            }
            items.push(i % 5 === 0 ? new Other(i + 1) : w);
        }

        let total = 0;
        for (let iter = 0; iter < 40; ++iter) {
            total += checkBatch(
                items,
                iter === 20 ? 10 : -1,
                iter === 30 ? 5 : -1,
            );
            if (iter === 20 || iter === 30) {
                // Re-anchor a few fresh instances to the new prototype.
                items[0] = new Widget(7);
                items[1] = new Widget(9);
            }
        }
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 10, "{stats:?}");
}

#[test]
fn pinned_shape_tag_elision_mixed_shared_and_unique_shapes() {
    const SOURCE: &str = r#"
        function Node(x, y) {
            this.x = x;
            this.y = y;
        }
        function readAndBump(obj, bump) {
            const prev = obj.x + obj.y;
            if (bump) {
                obj.x = obj.x + 1;
                obj.y = obj.y + 2;
            }
            return prev + obj.x + obj.y;
        }

        const shared = new Node(1, 2);
        const unique = new Node(3, 4);
        unique.extra = 99;
        delete unique.extra;

        let total = 0;
        // Warm on SharedShape so receiver facts are established.
        for (let i = 0; i < 50; ++i) {
            total += readAndBump(shared, (i & 1) === 0);
        }
        // Interleave SharedShape and UniqueShape receivers.
        for (let i = 0; i < 50; ++i) {
            total += readAndBump((i & 1) === 0 ? shared : unique, true);
        }
        // Cold non-object primitive fallback must still respect tag checks.
        let caught = 0;
        try {
            readAndBump(null, false);
        } catch (_e) {
            caught += 1;
        }
        total += readAndBump({ x: 10, y: 20 }, false);
        String(total + caught * 1000);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn return_transient_chained_getters_array_push_and_gc_stress() {
    const SOURCE: &str = r#"
        function Payload(v) {
            this.v = v;
        }
        Payload.prototype.value = function() {
            return this.v;
        };

        function Box(p) {
            this.item = p;
        }
        Box.prototype.getItem = function() {
            return this.item;
        };

        function List() {
            this.elms = [];
        }
        List.prototype.add = function(x) {
            this.elms.push(x);
        };
        List.prototype.at = function(i) {
            return this.elms[i];
        };
        List.prototype.size = function() {
            return this.elms.length;
        };
        List.prototype.popLast = function() {
            return this.elms.pop();
        };

        function runCycle(box, list, n) {
            let sum = 0;
            // Chained inlined getters returning transient object references.
            for (let i = 0; i < n; ++i) {
                const it = box.getItem();
                sum += it.value();
                // Push self-aliased array element across backing-store growth.
                const first = list.at(0);
                list.add(first);
                // Overwrite box.item and allocate to exercise GC safety on chained loads.
                const held = box.getItem();
                const payloadVal = held.v;
                box.item = new Payload(i + 1);
                const garbage = { a: i, b: [i, i + 1, i + 2] };
                sum += payloadVal + held.v + garbage.a;
                // Indexed store + length check after push/pop.
                const lenBefore = list.size();
                list.elms[lenBefore - 1] = new Payload(i + 2);
                const popped = list.popLast();
                sum += popped.value() + list.size();
            }
            return sum;
        }

        const box = new Box(new Payload(5));
        const list = new List();
        list.add(new Payload(10));
        list.add(new Payload(20));

        let total = 0;
        for (let iter = 0; iter < 30; ++iter) {
            total += runCycle(box, list, 12);
        }
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 10, "{stats:?}");
}

#[test]
fn fast_call_cache_finalizer_releases_cached_artifact() {
    const SOURCE: &str = r#"
        function leaf(x) {
            return x + 1;
        }
        function caller(f, x) {
            return f(x) + f(x + 1);
        }
        let sum = 0;
        for (let i = 0; i < 64; ++i) {
            sum += caller(leaf, i);
        }
        sum;
    "#;

    for _ in 0..3 {
        let mut context = Context::builder().jit(true).build().expect("JIT context");
        context
            .with_jit_backend_mut(|backend| backend.optimizing = Tier::new(8, true))
            .expect("baseline");
        context.set_jit_thresholds(JitThresholds {
            function_entries: 1,
            loop_backedges: 1,
        });
        let value = context.eval(Source::from_bytes(SOURCE)).expect("eval");
        assert_eq!(value, JsValue::new(4224));
        assert!(context.jit_stats().expect("stats").optimizing.compiled >= 2);
        drop(context);
        boa_gc::force_collect();
        boa_gc::force_collect();
    }
}

#[test]
fn const_mask_cache_rechecks_recursive_guards_after_a_reentrant_getter() {
    let stats = differential(
        r#"
        var offset = 2, ticks = 0;
        function Box(n) { this.n = n; }
        Box.prototype.bias = 4;
        function visit(depth, original) {
            ++ticks;
            if (depth === 0) return original.n;
            const before = original.bias + offset;
            const value = visit(depth - 1, original);
            const fresh = new Box(value);
            return before + fresh.n + fresh.bias + offset + (original instanceof Box ? 1 : 0);
        }
        const original = new Box(1);
        let sum = 0;
        for (let i = 0; i < 80; ++i) sum += visit(3, original);
        Object.defineProperty(original, "n", {
            get() {
                // Grow the global storage and replace the constructor's prototype
                // while callers still hold facts about both. Re-enter before returning.
                for (let i = 0; i < 256; ++i) globalThis["extra" + i] = i;
                offset = 5;
                Box.prototype = {bias: 13};
                return visit(2, new Box(3));
            }
        });
        [sum, visit(3, original), visit(3, new Box(2)), ticks].join();
        "#,
        "3200,149,113,331",
    );
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn const_mask_cache_mutual_recursion_mutation_and_getter_reentrancy() {
    const SOURCE: &str = r#"
        var CONST_A = 7;
        var CONST_B = 11;
        var MUTABLE_G = 0;

        function Proto() {}
        Proto.prototype.bias = 3;
        Proto.prototype.scale = 2;

        function ping(n, obj) {
            if (n <= 0) {
                return CONST_A + obj.bias;
            }
            MUTABLE_G = MUTABLE_G + 1;
            return pong(n - 1, obj) + CONST_B;
        }

        function pong(n, obj) {
            if (n <= 0) {
                return CONST_B + obj.scale;
            }
            MUTABLE_G = MUTABLE_G + 2;
            return ping(n - 1, obj) + obj.bias;
        }

        function selfRec(n, obj) {
            if (n <= 0) {
                return CONST_A * obj.scale;
            }
            return selfRec(n - 1, obj) + obj.bias;
        }

        const p = new Proto();
        let sum = 0;
        // Warm ConstMaskCache across mutual and self recursion with disjoint mutable global writes.
        for (let i = 0; i < 60; ++i) {
            sum += ping(4, p) + selfRec(3, p);
        }

        // Mutate a previously-constant global and prototype property; cached masks must invalidate.
        CONST_A = 100;
        Proto.prototype.bias = 13;
        for (let i = 0; i < 20; ++i) {
            sum += ping(3, p) + selfRec(2, p);
        }

        // Getter reentrancy mutating CONST_B and Proto.prototype.scale mid-execution.
        let getterCount = 0;
        const sneaky = Object.create(Proto.prototype);
        Object.defineProperty(sneaky, "bias", {
            get() {
                getterCount += 1;
                if (getterCount === 2) {
                    CONST_B = 29;
                    Proto.prototype.scale = 5;
                }
                return 40 + getterCount;
            },
        });
        sum += ping(2, sneaky);
        sum += selfRec(2, p);
        sum += ping(2, p);
        String(sum + ":" + MUTABLE_G + ":" + getterCount);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn loop_callee_checks_identity_and_reloads_captured_slots() {
    let stats = differential(
        r#"
        function counter(value) {
            return function() { return ++value; };
        }
        function run(first, second, split) {
            let sum = 0;
            for (let i = 0; i < 8192; ++i) {
                const next = i < split ? first : second;
                sum = (sum + next()) | 0;
            }
            return sum;
        }
        const a = counter(0), b = counter(100000);
        run(a, a, 4096);
        run(a, a, 4096);
        const mixed = run(a, b, 4096);
        const swapped = run(b, a, 4096);
        let errors = 0;
        try { run(0, a, 1); } catch (e) { errors += e instanceof TypeError; }
        try { run(a, null, 3); } catch (e) { errors += e instanceof TypeError; }
        [mixed, swapped, a(), b(), errors].join(',');
        "#,
        "493490176,527044608,24580,108193,2",
    );
    // Graph inlining covers `run(a, a)` and the `a -> b` transition, while
    // guarded ordinary-callee code+realm identity lets `run(b, a)` reuse the
    // `(a, b)` loop kernel with reloaded captured slots.
    assert!(
        stats.inlined >= 12_000
            && stats.loop_iterations >= 8_192
            && stats.inlined + stats.loop_iterations >= 16_384,
        "{stats:?}"
    );
}

#[test]
fn partial_capture_batch_preserves_tdz_across_scopes() {
    let stats = differential(
        r#"
        function outer(base) {
            return function middle(offset) {
                function read(includeLate) {
                    const first = base + offset;
                    return includeLate ? first + late : first;
                }
                let sum = 0, throws = 0;
                for (let i = 0; i < 128; ++i) sum += read(false);
                try { read(true); } catch (e) { throws += e instanceof ReferenceError; }
                let late = 10;
                for (let i = 0; i < 128; ++i) sum += read(true);
                return sum + "/" + throws;
            };
        }
        [outer(2)(3), outer(7)(4)].join(",");
        "#,
        "2560/1,4096/1",
    );
    assert!(stats.entries > 128, "{stats:?}");
}

#[test]
fn captured_slots_cache_distinct_closures_eval_delete_tdz_and_cross_call() {
    const SOURCE: &str = r#"
        function helper(x) {
            return x * 2 + 1;
        }

        // Single-capture closure (tests CapturedSlotsCache for 1-capture closures).
        function makeSingle(init) {
            let v = init;
            return function single(n) {
                v += n;
                return helper(v) + v;
            };
        }

        // Multi-capture closure with self-recursion and native helper calls
        // (tests both CapturedSlotsCache and post-call captured_slots preservation).
        function makeCounter(a0, b0) {
            let a = a0;
            let b = b0;
            function step(n) {
                if (n <= 0) {
                    return a + b;
                }
                a += 1;
                const h = helper(a);
                b += h;
                return step(n - 1) + a + b;
            }
            return step;
        }

        const s1 = makeSingle(3);
        const s2 = makeSingle(10);
        const c1 = makeCounter(1, 2);
        const c2 = makeCounter(5, 7);

        let total = 0;
        // Repeated calls to the same closure (cache hits).
        for (let i = 0; i < 60; ++i) {
            total += s1(1) + c1(2);
        }
        // Interleave distinct closures sharing the same CodeBlock (cache misses + re-caching).
        for (let i = 0; i < 40; ++i) {
            total += ((i & 1) === 0 ? s1(2) : s2(3));
            total += ((i & 1) === 0 ? c1(1) : c2(1));
        }

        // Direct eval growing/poisoning outer scope across a call must invalidate cached slots.
        function makeEvalScope() {
            var x = 10;
            var y = 20;
            function trigger(doEval) {
                if (doEval) {
                    eval("var z = 5; x = 100; y = 200;");
                }
                return x + y;
            }
            function readAroundCall(doEval) {
                const before = x + y;
                const mid = trigger(doEval);
                return before + mid + x + y;
            }
            return readAroundCall;
        }
        const evalReader = makeEvalScope();
        for (let i = 0; i < 50; ++i) {
            total += evalReader(false);
        }
        total += evalReader(true);
        total += evalReader(false);

        // TDZ (`let`) capture: uninitialized access must throw, then once initialized must cache.
        function makeTdz() {
            function readTdz() {
                return late + 1;
            }
            let threw = 0;
            for (let i = 0; i < 5; ++i) {
                try {
                    readTdz();
                } catch (_e) {
                    threw += 1;
                }
            }
            let late = 41;
            let acc = threw * 1000;
            for (let i = 0; i < 60; ++i) {
                acc += readTdz();
            }
            return acc;
        }
        total += makeTdz();
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn instanceof_const_rhs_array_fast_path_and_prototype_mutation() {
    const SOURCE: &str = r#"
        function Pair(a, b) {
            this.a = a;
            this.b = b;
        }
        function Other(v) {
            this.v = v;
        }

        function check(x) {
            return (x instanceof Pair) ? 1 : 0;
        }

        const p = new Pair(1, 2);
        const o = new Other(3);
        const arr = [1, 2, 3];
        let acc = 0;

        // Warm with Pair (hit), Other (ordinary miss), Array (array vtable fast-path miss), primitives.
        for (let i = 0; i < 80; ++i) {
            acc += check(p) * 1;
            acc += check(o) * 2;
            acc += check(arr) * 4;
            acc += check(null) * 8;
            acc += check(42) * 16;
            acc += check("s") * 32;
        }

        // Mutate `Pair.prototype`: existing `p` is no longer `instanceof Pair`.
        const oldProto = Pair.prototype;
        Pair.prototype = {};
        const p2 = new Pair(4, 5);
        for (let i = 0; i < 20; ++i) {
            acc += check(p) * 100;
            acc += check(p2) * 10;
            acc += check(arr) * 1000;
        }

        // Restore and mutate prototype chain of a custom array subclass object & `Other.prototype`.
        Pair.prototype = oldProto;
        Object.setPrototypeOf(Other.prototype, Pair.prototype);
        for (let i = 0; i < 20; ++i) {
            acc += check(o) * 7;
            acc += check(p) * 3;
            acc += check(arr) * 11;
        }

        // Mutate `Array.prototype` chain so `arr instanceof Pair` becomes true (must invalidate cached array miss!).
        const origArrayProto = Object.getPrototypeOf(Array.prototype);
        Object.setPrototypeOf(Array.prototype, Pair.prototype);
        for (let i = 0; i < 20; ++i) {
            acc += check(arr) * 13;
        }
        Object.setPrototypeOf(Array.prototype, origArrayProto);
        acc += check(arr) * 17;

        String(acc);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn math_pow_constant_and_dynamic_exponent_edge_cases() {
    const SOURCE: &str = r#"
        function constZero(x) { return Math.pow(x, 0); }
        function constNegZero(x) { return Math.pow(x, -0); }
        function constOne(x) { return Math.pow(x, 1); }
        function constTwo(x) { return Math.pow(x, 2); }
        function constHalf(x) { return Math.pow(x, 0.5); }
        function dynPow(x, e) { return Math.pow(x, e); }

        function fmt(v) {
            if (Object.is(v, -0)) return "-0";
            return String(v);
        }

        // Warm all functions to trigger optimizing JIT compilation.
        let warm = 0;
        for (let i = 1; i <= 80; ++i) {
            warm += constZero(i) + constNegZero(i) + constOne(i) + constTwo(i) + constHalf(i);
            warm += dynPow(1.01, 2) + dynPow(1.01, 5) + dynPow(0, 1000) + dynPow(2, 10);
        }

        const bases = [0, -0, 1, -1, 2, -2, 0.5, 4, NaN, Infinity, -Infinity];
        const exps = [0, -0, 1, 2, 3, 10, 100, 1000, 1024, 1025, -1, -2, 0.5, 1.5, NaN, Infinity, -Infinity];
        const out = [String(Math.round(warm))];
        for (const b of bases) {
            out.push(
                fmt(constZero(b)),
                fmt(constNegZero(b)),
                fmt(constOne(b)),
                fmt(constTwo(b)),
                fmt(constHalf(b)),
            );
            for (const e of exps) {
                out.push(fmt(dynPow(b, e)));
            }
        }
        out.join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn fractional_powers_keep_their_rounding_when_optimized() {
    let stats = differential(
        r#"
        function builtin(x, y) { return Math.pow(x, y); }
        function operator(x, y) { return x ** y; }
        function cube(x) { return Math.pow(x, 3); }
        function cubeOperator(x) { return x ** 3; }

        const bases = [1.001, 1.01, 0.19294377067254687, -1.015625, 147, -147,
            241.983, 1e-90, 1e90, -7.921244093333203e121, 1e-107, -0,
            -Number.MIN_VALUE, NaN, Infinity, -Infinity, 2147483647];
        const exps = [-3, 0.5, 3, 4, 5, 10, 1024, 65536];
        const reference = bases.map(x => exps.map(y => Math.pow(x, y)));
        for (let i = 0; i < 120; ++i) {
            const x = bases[i % bases.length];
            for (let j = 0; j < exps.length; ++j) {
                const y = exps[j], value = reference[i % bases.length][j];
                if (!Object.is(builtin(x, y), value) || !Object.is(operator(x, y), value))
                    throw Error("power changed at " + x + " ** " + y);
                if (y === 3 && (!Object.is(cube(x), value) || !Object.is(cubeOperator(x), value)))
                    throw Error("cube changed at " + x);
            }
        }
        "stable";
        "#,
        "stable",
    );
    assert!(stats.entries >= 80, "{stats:?}");
}

#[test]
fn power_operator_exits_before_coercion_or_bigint_arithmetic() {
    let stats = differential(
        r#"
        function power(x, y) { return x ** y; }
        function square(x) { return x ** 2; }
        for (let i = 1; i < 160; ++i) {
            power(i + 0.5, i % 3);
            square(i + 0.25);
        }
        let trace = "";
        const x = {valueOf() { trace += "x"; return 3; }};
        const y = {valueOf() { trace += "y"; return 2; }};
        let result = [power(x, y), square(x), trace, power(3n, 4n)];
        try { power(3n, 2); } catch (e) { result.push(e.name); }
        try { power(3n, -2n); } catch (e) { result.push(e.name); }
        result.join(",");
        "#,
        "9,9,xyx,81,TypeError,RangeError",
    );
    assert!(stats.entries >= 80, "{stats:?}");
}

#[test]
fn write_slot_any_and_literal_prev_non_owning_all_value_kinds() {
    const SOURCE: &str = r#"
        function Cell(a, b) {
            this.a = a;
            this.b = b;
        }
        function setSlot(cell, v) {
            cell.a = v;
            cell.b = cell.a;
        }
        function makeLiteral(v1, v2) {
            return { x: v1, y: v2, z: 1 };
        }

        const sym = Symbol("k");
        const obj1 = { tag: 1 };
        const obj2 = { tag: 2 };
        const values = [
            obj1,
            obj2,
            null,
            obj1,
            42,
            3.5,
            obj2,
            "hello" + "_world",
            obj1,
            "another" + "_str",
            null,
            sym,
            12345678901234567890n,
            obj2,
            undefined,
            true,
            obj1,
        ];

        const cell = new Cell(null, 0);
        let acc = 0;
        for (let iter = 0; iter < 50; ++iter) {
            for (let i = 0; i < values.length; ++i) {
                const v = values[i];
                setSlot(cell, v);
                // Same-value write no-op path.
                setSlot(cell, v);
                const lit = makeLiteral(v, values[(i + 1) % values.length]);
                if (typeof lit.x === "object" && lit.x !== null) {
                    acc += lit.x.tag;
                } else if (typeof lit.x === "number") {
                    acc += Math.trunc(lit.x);
                } else if (typeof lit.x === "string") {
                    acc += lit.x.length;
                } else if (typeof lit.x === "bigint") {
                    acc += Number(lit.x % 100n);
                } else if (typeof lit.x === "symbol") {
                    acc += 7;
                }
                if (cell.a === v && cell.b === v) {
                    acc += 1;
                }
            }
        }
        String(acc);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn polymorphic_speculative_own_loads_and_const_property_fallback() {
    const SOURCE: &str = r#"
        function readVal(o) {
            return o.val + o.tag;
        }
        function readConstProto(o) {
            return o.kind + o.val;
        }

        function Base() {}
        Base.prototype.kind = 100;

        const s1 = Object.assign(new Base(), { val: 1, tag: 10 });
        const s2 = Object.assign(new Base(), { a: 0, val: 2, tag: 20 });
        const s3 = Object.assign(new Base(), { a: 0, b: 0, val: 3, tag: 30 });
        const s4 = Object.assign(new Base(), { a: 0, b: 0, c: 0, val: 4, tag: 40 });
        const shapes = [s1, s2, s3, s4];

        let sum = 0;
        // Warm polymorphic own loads across 4 shapes + const prototype property load.
        for (let i = 0; i < 80; ++i) {
            const obj = shapes[i & 3];
            sum += readVal(obj) + readConstProto(obj);
        }

        // Introduce a 5th shape and a getter-backed object to trigger speculative deopt + fallback.
        const s5 = Object.assign(new Base(), { a: 0, b: 0, c: 0, d: 0, val: 5, tag: 50 });
        const getterObj = Object.create(Base.prototype);
        getterObj.tag = 60;
        let getterHits = 0;
        Object.defineProperty(getterObj, "val", {
            get() {
                getterHits += 1;
                return 6 + getterHits;
            },
        });
        for (let i = 0; i < 20; ++i) {
            sum += readVal(s5) + readConstProto(s5);
            sum += readVal(getterObj) + readConstProto(getterObj);
        }
        // Mutate prototype const property after warming.
        Base.prototype.kind = 250;
        for (let i = 0; i < 10; ++i) {
            sum += readConstProto(shapes[i & 3]);
        }
        String(sum + ":" + getterHits);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn gc_free_loop_backedge_transient_loads_and_boxed_float_arith() {
    const SOURCE: &str = r#"
        function sumBoxed(arr, cfg) {
            let acc = 0.0;
            let k = cfg.step;
            let scale = cfg.scale;
            for (let i = 0; i < arr.length; ++i) {
                const v = arr[i];
                const d = (v * scale + k) - (v / 2.0);
                acc += d + (i % 3);
            }
            return acc;
        }

        function mixedArith(a, b) {
            const p = a + b;
            const m = a - b;
            const mul = a * b;
            const div = a / b;
            const rem = a % b;
            return p + m + mul + div + rem;
        }

        const arr = [1, 2.5, -3, 4.25, 0, -0.5, 7, 8.75];
        const cfg = { step: 1.5, scale: 2.25 };
        let total = 0;
        for (let i = 0; i < 80; ++i) {
            total += sumBoxed(arr, cfg);
            total += mixedArith(i + 1, 2);
            total += mixedArith(i + 0.5, 1.5);
        }
        // Check -0 preservation and non-finite boxed float results.
        const negZero = mixedArith(-0.0, 2.0);
        const isNegZero = Object.is(-0.0 * 1.0, -0);
        String(Math.round(total * 1000) + ":" + Math.round(negZero * 1000) + ":" + isNegZero);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn virtual_object_five_to_eight_fields_elision_and_materialization() {
    const SOURCE: &str = r#"
        function Vec6(a, b, c, d, e, f) {
            this.a = a;
            this.b = b;
            this.c = c;
            this.d = d;
            this.e = e;
            this.f = f;
        }
        function Vec8(a, b, c, d, e, f, g, h) {
            this.a = a;
            this.b = b;
            this.c = c;
            this.d = d;
            this.e = e;
            this.f = f;
            this.g = g;
            this.h = h;
        }

        function compute6(x, escape) {
            const v = new Vec6(x, x + 1, x + 2, x + 3, x + 4, x + 5);
            v.c = v.a + v.b;
            v.f = v.d + v.e;
            if (escape) {
                return v;
            }
            return v.a + v.b + v.c + v.d + v.e + v.f;
        }

        function compute8(x, escape) {
            const v = new Vec8(x, x + 1, x + 2, x + 3, x + 4, x + 5, x + 6, x + 7);
            v.d = v.a + v.h;
            v.g = v.b + v.c;
            if (escape) {
                return v;
            }
            return v.a + v.b + v.c + v.d + v.e + v.f + v.g + v.h;
        }

        let total = 0;
        // Warm non-escaping virtual paths.
        for (let i = 0; i < 80; ++i) {
            total += compute6(i, false) + compute8(i, false);
        }
        // Trigger materialization on escape paths and verify all 6 / 8 fields survive allocation.
        const kept = [];
        for (let i = 0; i < 10; ++i) {
            const m6 = compute6(i + 10, true);
            const m8 = compute8(i + 20, true);
            kept.push(m6, m8);
        }
        for (let i = 0; i < kept.length; i += 2) {
            const m6 = kept[i];
            const m8 = kept[i + 1];
            total += m6.a + m6.b + m6.c + m6.d + m6.e + m6.f;
            total += m8.a + m8.b + m8.c + m8.d + m8.e + m8.f + m8.g + m8.h;
        }
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn lazy_vm_env_fast_path_and_conditional_materialization() {
    const SOURCE: &str = r#"
        function maybeCapture(x, flag, bump) {
            var acc = x * 2;
            if (flag) {
                var fn = function () {
                    acc += bump;
                    return acc + x;
                };
                acc += 1;
                return fn;
            }
            return acc + bump;
        }

        function sloppyThisLazy(v, makeFn) {
            var local = v + 3;
            var self = this;
            if (makeFn) {
                return function () {
                    return typeof self + ":" + local;
                };
            }
            return local * 2;
        }

        var sum = 0;
        var closures = [];
        for (var i = 0; i < 60; ++i) {
            sum += maybeCapture(i, false, 5);
            sum += sloppyThisLazy(i, false);
        }
        for (var i = 0; i < 12; ++i) {
            var c = maybeCapture(i + 10, true, 7);
            closures.push(c);
            sum += c() + c();
        }
        var f1 = sloppyThisLazy.call(42, 10, true);
        var f2 = sloppyThisLazy.call({ tag: 1 }, 20, true);
        // Trigger a deopt on non-numeric input inside the lazy-env function.
        var deoptRes = maybeCapture("hi", false, "!");
        var out = [];
        for (var i = 0; i < closures.length; ++i) {
            out.push(closures[i]());
        }
        String(sum) + "|" + out.join(",") + "|" + f1() + "|" + f2() + "|" + deoptRes;
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn native_vm_frame_direct_call_and_captured_slots_cache() {
    const SOURCE: &str = r#"
        function makeCounter(base, step) {
            let count = base;
            let ticks = 0;
            function add(n) {
                let s = 0;
                for (let i = 0; i < n; ++i) {
                    count += step;
                    ticks += 1;
                    s += count + ticks;
                }
                return s;
            }
            function outer(reps, n) {
                let total = 0;
                for (let i = 0; i < reps; ++i) {
                    total += add(n);
                }
                return total + count * 10 + ticks;
            }
            return outer;
        }

        const runA = makeCounter(1, 2);
        const runB = makeCounter(10, 3);
        let out = 0;
        for (let i = 0; i < 40; ++i) {
            out += runA(4, 3) + runB(3, 2);
        }
        String(out);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.captured_loads > 0, "{stats:?}");
}

#[test]
fn intersect_slot_caches_across_if_else_diamonds() {
    const SOURCE: &str = r#"
        function diamond(obj, mode) {
            const beforeA = obj.a;
            const beforeB = obj.b;
            if (mode === 0) {
                obj.a = beforeA + 1;
            } else if (mode === 1) {
                // Leave obj.a untouched; obj.b untouched on both arms.
                obj.c = beforeB + 2;
            } else {
                // Reshape object on cold arm: must invalidate cached slots after merge.
                delete obj.a;
                obj.a = beforeA + 100;
            }
            return obj.a + obj.b * 3 + obj.c;
        }

        let total = 0;
        for (let i = 0; i < 60; ++i) {
            const o = { a: i, b: i + 1, c: i + 2 };
            total += diamond(o, i & 1);
        }
        const reshaped = { a: 5, b: 6, c: 7 };
        total += diamond(reshaped, 2);
        String(total) + ":" + reshaped.a + ":" + reshaped.b;
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn templates_convert_primitives_natively_and_keep_earlier_values_alive() {
    let stats = differential(
        r#"
        function render(x, i) {
            const old = `${x.name}|${x.name = "after"}`;
            const pair = `${i}${i}`;
            return `${old}:${pair}`;
        }
        function batch(x) {
            let result;
            for (let i = 0; i < 5; ++i) {
                x.name = "before" + i;
                result = render(x, i);
            }
            return result;
        }
        let result;
        for (let i = 0; i < 100; ++i) result = batch({name:""});
        result;
    "#,
        "before4|after:44",
    );
    assert!(stats.entries > 50 && stats.inlined > 0, "{stats:?}");
    assert_eq!(stats.exits, 0, "{stats:?}");
}

#[test]
fn template_ranges_keep_all_operands_live_across_native_joins() {
    for count in [4, 8, 9, 32, 55] {
        let substitutions = "${x}".repeat(count);
        let source = format!(
            r#"
            function render(x) {{
                let result;
                for (let i = 0; i < 3; ++i) result = `{substitutions}`;
                return result;
            }}
            let text;
            for (let j = 0; j < 20; ++j) text = render("β!");
            text;
            "#
        );
        let stats = differential(&source, &"β!".repeat(count));
        assert!(stats.entries > 0, "{count} parts: {stats:?}");
        assert_eq!(stats.exits, 0, "{count} parts: {stats:?}");
    }
}

#[test]
fn template_range_reentry_keeps_earlier_conversions() {
    let stats = differential(
        r#"
        let log = "";
        function render(o, last) {
            let result;
            for (let i = 0; i < 2; ++i) {
                result = `first:${o.name} next:${o.name = "new"} last:${last}!`;
            }
            return result;
        }
        for (let i = 0; i < 30; ++i) render({name: "warm"}, 5);
        const o = {name: "original"};
        const last = { toString() { log += o.name; o.name = "changed"; return "done"; } };
        render(o, last) + ":" + log;
        "#,
        "first:changed next:new last:done!:newnew",
    );
    assert!(stats.entries > 10 && stats.exits > 0, "{stats:?}");
}

#[test]
fn template_and_string_call_agree_on_primitives_but_distinguish_symbols() {
    let stats = differential(
        r#"
        function label(x) { return `(${x})`; }
        function render(x) {
            let value;
            for (let i = 0; i < 3; ++i) value = label(x);
            return value;
        }
        function explicit(x) { return String(x); }
        const inputs = [null, undefined, -0, NaN, Infinity, -1.25, false, true, 42n, "β"];
        const out = [];
        for (let i = 0; i < 100; ++i) {
            const x = inputs[i % inputs.length];
            const result = render(x);
            if (result !== "(" + explicit(x) + ")") throw Error("different conversions");
            if (i < inputs.length) out.push(result);
        }
        const symbol = Symbol("test");
        out.push(explicit(symbol));
        try { render(symbol); } catch (e) { out.push(e instanceof TypeError); }
        out.join("");
    "#,
        "(null)(undefined)(0)(NaN)(Infinity)(-1.25)(false)(true)(42)(β)Symbol(test)true",
    );
    assert!(stats.entries > 100 && stats.inlined > 0, "{stats:?}");
}

#[test]
fn template_guard_exits_resume_at_the_failing_substitution() {
    let stats = differential(
        r#"
        let log = "";
        function render(x, y) { return `${x}|${y()}`; }
        function next() { log += "N"; return "ok"; }
        for (let i = 0; i < 80; ++i) render(i, next);
        log = "";
        const part = { [Symbol.toPrimitive](hint) { log += hint; return "obj"; } };
        const result = render(part, next);
        try { render(Symbol(), next); } catch (e) { if (e instanceof TypeError) log += "T"; }
        const later = render("first", () => { log += "L"; return part; });
        result + ":" + later + ":" + log;
    "#,
        "obj|ok:first|obj:stringNTLstring",
    );
    assert!(stats.entries > 50 && stats.exits > 0, "{stats:?}");
}

#[test]
fn literal_slot_fusion_i32_array_and_concat_strings_3() {
    const SOURCE: &str = r#"
        function makeNode(prefix, mid, suffix, n) {
            return {
                array: [n, n + 1, n + 2, n - 1],
                str3: prefix + mid + suffix,
                strInt: "node-" + n + "-end",
            };
        }

        const out = [];
        for (let i = 0; i < 40; ++i) {
            const node = makeNode("p", "m", "s", i);
            if (i === 0 || i === 39) {
                out.push(node.array.join(",") + ":" + node.str3 + ":" + node.strInt);
            }
        }
        // Long Latin1 (> 64 bytes), UTF-16, negative i32 / INT32_MIN, and float/object fallback.
        const longStr = "a".repeat(40);
        const nLong = makeNode(longStr, "-", longStr, -2147483648);
        const nUtf16 = makeNode("\u03B1", "\u2603", "\u03B2", -42);
        const nObj = makeNode({ toString() { return "OBJ"; } }, ":", 3.5, 0);
        out.push(nLong.str3.length + ":" + nLong.strInt + ":" + nLong.array[0]);
        out.push(nUtf16.str3 + ":" + nUtf16.strInt + ":" + nUtf16.array.join(","));
        out.push(nObj.str3 + ":" + nObj.strInt);
        // Symbol operand must still throw TypeError.
        let threw = false;
        try {
            makeNode("a", Symbol("x"), "c", 1);
        } catch (e) {
            threw = e instanceof TypeError;
        }
        out.push("threw=" + threw);
        out.join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn array_push_dense_grow_widening_and_proto_setter_invalidation() {
    const SOURCE: &str = r#"
        function fillInts(n) {
            const arr = [];
            for (let i = 0; i < n; ++i) {
                arr.push(i * 3 - 1);
            }
            return arr;
        }

        function fillMixed(n, tail) {
            const arr = [];
            for (let i = 0; i < n; ++i) {
                arr.push(i);
            }
            arr.push(tail);
            return arr;
        }

        let sum = 0;
        for (let i = 0; i < 40; ++i) {
            const a = fillInts(20);
            sum += a.length + a[0] + a[19];
            const b = fillMixed(12, i % 2 === 0 ? 1.5 : { v: i });
            sum += b.length + (typeof b[12] === "number" ? b[12] : b[12].v);
        }

        // Install an indexed setter on Array.prototype and verify push observes it.
        let setterCalls = 0;
        Object.defineProperty(Array.prototype, 2, {
            configurable: true,
            set(v) {
                setterCalls += v;
            },
            get() {
                return 999;
            },
        });
        const guarded = fillInts(4);
        delete Array.prototype[2];
        String(sum) + ":" + setterCalls + ":" + guarded.length + ":" + guarded[3];
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn global_slot_prev_non_owning_and_inherited_speculate_ic() {
    const SOURCE: &str = r#"
        var gCounter = 0;
        function bumpGlobal(delta) {
            gCounter = gCounter + delta;
            return gCounter;
        }

        const protoA = { tag: 10 };
        const protoB = { tag: 20 };
        const protoC = { tag: 30 };
        function readTag(o) {
            return o.tag;
        }

        let total = 0;
        const a = Object.create(protoA);
        const b = Object.create(protoB);
        for (let i = 0; i < 50; ++i) {
            total += bumpGlobal(1);
            total += readTag(i % 2 === 0 ? a : b);
        }
        // Transition global from primitive to string (owning) and back to integer.
        gCounter = "prefix:";
        const s = bumpGlobal("ok");
        gCounter = 100;
        total += bumpGlobal(5);
        // Introduce a 3rd prototype on the inherited-only speculative IC site.
        const c = Object.create(protoC);
        for (let i = 0; i < 10; ++i) {
            total += readTag(c);
        }
        String(total) + "|" + s + "|" + gCounter;
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn deep_mutual_recursion_exact_inline_stack_and_depth_cap_refresh() {
    const SOURCE: &str = r#"
        function leafA(x) { return x + 1; }
        function leafB(x) { return x * 2; }
        function stepA(n, useB) {
            if (n <= 0) {
                return useB ? leafB(3) : leafA(3);
            }
            return stepB(n - 1, useB) + 1;
        }
        function stepB(n, useB) {
            if (n <= 0) {
                return useB ? leafB(5) : leafA(5);
            }
            return stepA(n - 1, useB) + 2;
        }

        let total = 0;
        for (let i = 0; i < 30; ++i) {
            // Warm with depth > MAX_NATIVE_CALL_DEPTH (16) and switch leaf branch mid-run.
            total += stepA(24, i >= 15);
        }
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn wave2_shape_preserving_self_recursive_and_native_slot_cache() {
    const SOURCE: &str = r#"
        function appendAndSum(arr, x) {
            arr[arr.length] = x;
            let s = 0;
            for (let i = 0; i < arr.length; ++i) {
                s += arr[i];
            }
            return s;
        }

        function walkTree(node, depth, arr) {
            if (depth <= 0 || !node) {
                return 0;
            }
            const before = node.a + node.b;
            const sub = walkTree(node.left, depth - 1, arr);
            const idxSum = appendAndSum(arr, node.a);
            const after = node.a + node.b + arr.length;
            return before + sub + idxSum + after;
        }

        // Also test speculative Step::Store transitioning on a fresh object without
        // corrupting caller slot caches.
        function mutateTarget(dst, v) {
            dst.x = v;
            dst.y = v + 1;
            return dst.x + dst.y;
        }
        function callerOfMutate(obj, dst, n) {
            let acc = 0;
            for (let i = 0; i < n; ++i) {
                acc += obj.x + obj.y;
                acc += mutateTarget(dst, i);
                acc += obj.x + obj.y;
            }
            return acc;
        }

        const leaf = { a: 3, b: 4, left: null };
        const mid = { a: 5, b: 6, left: leaf };
        const root = { a: 7, b: 8, left: mid };
        let total = 0;
        for (let i = 0; i < 40; ++i) {
            const arr = [1, 2];
            total += walkTree(root, 3, arr);
        }

        const shared = { x: 10, y: 20 };
        for (let i = 0; i < 30; ++i) {
            // Aliasing obj === dst checks written-property clobbering; fresh {} on
            // later iterations checks shape transition handling.
            const dst = i < 20 ? shared : {};
            total += callerOfMutate(shared, dst, 4);
        }
        String(total) + "|" + shared.x + "|" + shared.y;
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 3, "{stats:?}");
    assert!(stats.entries >= 30, "{stats:?}");
}

#[test]
fn wave2_loop_invariant_slot_cache_and_mutation_invalidation() {
    const SOURCE: &str = r#"
        function sumWithConditionalMutate(obj, arr, mutateAt) {
            let sum = 0;
            for (let i = 0; i < arr.length; ++i) {
                sum += obj.weight * arr[i] + obj.bias;
                if (i === mutateAt) {
                    obj.weight = obj.weight + 2;
                    obj.bias = obj.bias - 1;
                }
                sum += obj.weight + obj.bias;
            }
            return sum;
        }

        const arr = [1, 2, 3, 4, 5, 6, 7, 8];
        let total = 0;
        for (let i = 0; i < 60; ++i) {
            const obj = { weight: 3, bias: 10 };
            total += sumWithConditionalMutate(obj, arr, i >= 40 ? 3 : -1);
        }
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn array_named_stores_stay_optimized_across_additions_and_updates() {
    let stats = differential(
        r#"
        function make(n) {
            const a = [];
            a.x = n;
            a.y = n + 1;
            a.x = a.y + 1;
            return a.x + a.length;
        }
        function drive(n) { try { return make(n); } finally {} }
        let sum = 0;
        for (let i = 0; i < 128; ++i) sum += drive(i);
        String(sum);
        "#,
        "8384",
    );
    assert!(stats.entries > 80 && stats.exits < 8, "{stats:?}");
}

#[test]
fn array_named_stores_respect_exotic_definitions_and_setters() {
    differential(
        r#"
        function write(a, n) { "use strict"; a.field = n; }
        function resize(a, n) { "use strict"; a.field = n; a.length = n; }
        function error(f, a, n) {
            try { f(a, n); } catch (e) { return e.name; }
            return "missing";
        }
        for (let i = 0; i < 96; ++i) {
            const a = [1, 2, 3];
            write(a, i); write(a, i + 1); resize(a, 1);
            if (a.length !== 1 || 1 in a) throw Error("truncation");
        }
        const a = [1, 2];
        const result = [error(resize, a, -1), a.length, a.field];
        Object.defineProperty(a, "length", { writable: false });
        result.push(error(resize, a, 0), a.length, a.field);
        result.push(error(write, Object.freeze(a), 2), error(write, Object.seal([]), 3));
        const locked = Object.defineProperty([], "length", { writable: false });
        write(locked, 4);
        result.push(locked.field, locked.length);
        let observed = 0;
        write(new Proxy([], { set(t, k, v) { observed += v; return true; } }), 5);
        const own = Object.defineProperty([], "field", { set(v) { observed += v; } });
        write(own, 6);
        Object.defineProperty(Array.prototype, "field", {
            configurable: true, set(v) { observed += v; }
        });
        const fresh = [];
        write(fresh, 7);
        delete Array.prototype.field;
        result.push(observed, Object.hasOwn(fresh, "field"));
        result.join(",");
        "#,
        "RangeError,2,-1,TypeError,2,0,TypeError,TypeError,4,0,18,false",
    );
}

#[test]
fn wave2_write_indexed_array_proto_meta_and_shadowing() {
    const SOURCE: &str = r#"
        function writeAt(arr, idx, val) {
            arr[idx] = val;
            return arr.length;
        }

        let log = [];
        // Dense append and sparse write on normal arrays.
        for (let i = 0; i < 40; ++i) {
            const a = [10, 20];
            const l1 = writeAt(a, 2, i);
            const l2 = writeAt(a, 5, i + 1);
            if (i === 0 || i === 39) {
                log.push(l1 + ":" + l2 + ":" + a[2] + ":" + a[5]);
            }
        }

        // Non-writable length must not grow length.
        const fixed = [1, 2];
        Object.defineProperty(fixed, "length", { writable: false });
        const fixedLen = writeAt(fixed, 2, 99);
        log.push("fixed:" + fixedLen + ":" + fixed[2]);

        // Array.prototype indexed setter must be invoked instead of bypassing prototype chain.
        let setterHits = 0;
        Object.defineProperty(Array.prototype, 3, {
            set(v) { setterHits += v; },
            configurable: true,
        });
        try {
            for (let i = 0; i < 10; ++i) {
                const b = [1, 2, 3];
                writeAt(b, 3, 5);
            }
        } finally {
            delete Array.prototype[3];
        }
        log.push("setter:" + setterHits);

        // Object.prototype indexed setter must also be respected.
        let objSetterHits = 0;
        Object.defineProperty(Object.prototype, 4, {
            set(v) { objSetterHits += v; },
            configurable: true,
        });
        try {
            for (let i = 0; i < 10; ++i) {
                const c = [1, 2];
                writeAt(c, 4, 7);
            }
        } finally {
            delete Object.prototype[4];
        }
        log.push("objSetter:" + objSetterHits);
        log.join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn wave2_materialize_live_virtual_object_3_fields() {
    const SOURCE: &str = r#"
        function Vec3(x, y, z) {
            this.x = x;
            this.y = y;
            this.z = z;
        }
        function makeAndUse(i, escapeIt, label) {
            const v = new Vec3(i + 0.5, label, { k: i });
            if (escapeIt) {
                return v;
            }
            return v.x + v.z.k;
        }

        const out = [];
        let sum = 0;
        for (let i = 0; i < 60; ++i) {
            const r = makeAndUse(i, i % 3 === 0, "tag" + (i % 5));
            if (typeof r === "number") {
                sum += r;
            } else {
                out.push(r.x + ":" + r.y + ":" + r.z.k);
            }
        }
        sum + "|" + out.length + "|" + out[0] + "|" + out[out.length - 1];
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn wave2_unified_captured_slots_cache_and_eval_poisoning() {
    const SOURCE: &str = r#"
        var gScale = 2;
        function makeCounter(seed) {
            let acc = seed;
            let step = 1;
            function run(n) {
                if (n <= 0) {
                    return acc * gScale;
                }
                acc = acc + step;
                return run(n - 1);
            }
            return run;
        }

        function makeEvalPoisoned(seed) {
            let acc = seed;
            function runEval(n) {
                if (n <= 0) {
                    return acc * gScale;
                }
                acc = acc + 1;
                return runEval(n - 1);
            }
            return function driver(iters, doPoison) {
                if (doPoison) {
                    eval("var gScale = 10;");
                }
                return runEval(iters);
            };
        }

        const c1 = makeCounter(1);
        const c2 = makeCounter(100);
        const p = makeEvalPoisoned(5);
        let total = 0;
        for (let i = 0; i < 60; ++i) {
            const fn = i < 40 ? c1 : (i % 2 === 0 ? c1 : c2);
            total += fn(4);
            total += p(2, i === 45);
        }
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 30, "{stats:?}");
}

#[test]
fn wave2_resume_guard_exit_via_jit_finish_call() {
    const SOURCE: &str = r#"
        function hotChild(n, shouldThrow) {
            let s = 0;
            for (let i = 0; i < n; ++i) {
                s += i * 3 + 1;
            }
            if (shouldThrow) {
                throw new Error("boom:" + s);
            }
            return s;
        }

        function outer(x, n, shouldThrow) {
            // Exits early on primitive property access when x becomes a number.
            const prefix = x.toString();
            const childRes = hotChild(n, shouldThrow);
            return prefix + ":" + childRes;
        }

        const results = [];
        for (let i = 0; i < 60; ++i) {
            const arg = i < 30 ? { toString() { return "obj"; } } : i;
            try {
                const res = outer(arg, 20, i === 55);
                if (i === 0 || i === 30 || i === 59) {
                    results.push(res);
                }
            } catch (e) {
                results.push(e.message);
            }
        }
        results.join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 20, "{stats:?}");
}

#[test]
fn wave3_virtual_local_closures_and_tail_recursion() {
    const SOURCE: &str = r#"
        // 1. Single local closure (non-recursive) reading/writing outer captured var.
        function sumViaClosure(arr) {
            var total = 0;
            var addAll = function (idx) {
                while (idx < arr.length) {
                    total += arr[idx];
                    idx++;
                }
                return total;
            };
            return addAll(0);
        }

        // 2. Self-tail-recursive local closure (nb_deriv_trees pattern with while(true)).
        function countTree(n) {
            var loop1;
            var acc = 0;
            if (n <= 1) return 1;
            loop1 = function (k, sum) {
                while (true) {
                    if (k <= 0) return sum;
                    acc += 1;
                    if (k % 2 === 0) {
                        return loop1(k - 1, sum + countTree(k - 2));
                    }
                    k = k - 1;
                    sum += 1;
                }
            };
            return loop1(n, 0) + acc;
        }

        // 3. 3-level nested + mutual tail-recursive local closures (deriv_trees pattern).
        function nestedClosures(n, deoptTrigger) {
            var loop1;
            var tag = 7;
            loop1 = function (a, acc) {
                var loop2;
                while (true) {
                    if (a <= 0) return acc;
                    loop2 = function (b, acc2) {
                        var loop3;
                        while (true) {
                            if (b <= 0) return loop1(a - 1, acc2);
                            loop3 = function (c, acc3) {
                                if (c <= 0) return loop2(b - 1, acc3);
                                if (deoptTrigger && a === 1 && b === 1 && c === 1) {
                                    // Trigger deopt inside deepest virtual closure.
                                    return loop3(c - 1, acc3 + Number("3"));
                                }
                                return loop3(c - 1, acc3 + tag + a + b + c);
                            };
                            return loop3(2, acc2);
                        }
                    };
                    return loop2(a, acc);
                }
            };
            return loop1(n, 0);
        }

        // 4. Deopt before GetFunction, between GetFunction and store/call, and closure in while loop.
        function deoptAroundClosure(n, mode) {
            var total = 0;
            if (mode === 1) {
                total += Number("5");
            }
            var step = function (k) {
                if (k <= 0) return total;
                total += k;
                return step(k - 1);
            };
            if (mode === 2) {
                total += Number("7");
            }
            return step(n);
        }

        function closureInLoop(n) {
            var acc = 0;
            var i = 0;
            while (i < n) {
                var add = function (x) {
                    acc += x + i;
                };
                add(3);
                i++;
            }
            return acc;
        }

        let arr = [1, 2, 3, 4, 5];
        let s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
        for (let i = 0; i < 80; i++) {
            s1 += sumViaClosure(arr);
            s2 += countTree(5);
            s3 += nestedClosures(3, i === 65);
            s4 += deoptAroundClosure(4, i === 60 ? 1 : (i === 62 ? 2 : 0));
            s5 += closureInLoop(5);
        }
        [s1, s2, s3, s4, s5].join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1, "{stats:?}");
    assert!(stats.entries >= 50, "{stats:?}");
}

#[test]
fn wave3_no_gc_whole_function_skips_object_rooting_and_handles_deopt_and_primitives() {
    // Exercises:
    // 1. Whole-function `no_gc` (including a function with a skipped call-containing loop)
    //    skipping `borrow_object` on intermediate property/indexed/global/captured loads,
    //    rooting only the returned object once at `S::Return`.
    // 2. Cold `clone_root` on String/Symbol/BigInt loaded through `no_gc` slots.
    // 3. Deopt mid-execution while unrooted JsObject values are live in registers
    //    (`Value::clone_value` reconstructing JsObject from raw bits).
    // 4. Self-recursive GC-free function (`may_allocate_gc == false`).
    const SOURCE: &str = r#"
        var globalBox = { tag: "g", next: null };
        function leaf(node) {
            return node.val;
        }
        function walkAndReturn(head, n, deoptTrigger) {
            let cur = head;
            let acc = 0;
            // Loop with a call so loop kernel is skipped; function itself is GC-free.
            for (let i = 0; i < n; ++i) {
                const nxt = cur.next;
                acc += leaf(cur);
                if (deoptTrigger && i === 2) {
                    // Triggers getter/missing-property deopt while `cur` and `nxt` are live unrooted.
                    acc += cur.extra.nested;
                }
                cur = nxt;
            }
            return cur;
        }
        function selfRecDepth(node, depth) {
            if (depth <= 0) return node.val;
            return node.val + selfRecDepth(node.next, depth - 1);
        }
        function readMixedKinds(box) {
            const a = box.payload;
            const b = box.payload;
            return typeof a === "object" && a !== null
                ? a.val
                : (typeof b === "symbol" ? b.description : String(b));
        }

        const n3 = { val: 30, next: null, extra: { nested: 7 } };
        const n2 = { val: 20, next: n3, extra: { nested: 5 } };
        const n1 = { val: 10, next: n2, extra: { nested: 3 } };
        n3.next = n1;
        globalBox.next = n1;

        let out = 0;
        let lastNode = null;
        for (let i = 0; i < 80; ++i) {
            lastNode = walkAndReturn(n1, 5, false);
            out += lastNode.val;
            out += selfRecDepth(n1, 4);
        }
        // Trigger deopt with live unrooted objects in registers.
        const deoptNode = { val: 1, next: n1, extra: { nested: 9 } };
        Object.defineProperty(deoptNode, "extra", { get() { return { nested: 42 }; } });
        const dRes = walkAndReturn({ val: 2, next: { val: 3, next: deoptNode } }, 3, true);

        const box = { payload: n1 };
        let mix = "";
        for (let i = 0; i < 80; ++i) {
            box.payload = n1;
            const r1 = readMixedKinds(box);
            box.payload = "str-" + i;
            const r2 = readMixedKinds(box);
            box.payload = BigInt(i) + 100n;
            const r3 = readMixedKinds(box);
            box.payload = Symbol("sym-" + i);
            const r4 = readMixedKinds(box);
            if (i === 79) mix = [r1, r2, r3, r4].join("|");
        }
        [out, lastNode.val, dRes.val, mix, globalBox.next.val].join(",");
    "#;

    let mut interp = Context::default();
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.entries >= 100, "{stats:?}");
}

#[test]
fn wave3_per_load_no_gc_object_loads_and_slot_cache_across_allocations() {
    // Exercises `compute_frame_no_gc_object_loads` + `SlotCacheKind::NoGcObject` inside
    // functions that DO allocate GC objects:
    // - Loads whose results die before any allocation skip `borrow_object` and populate
    //   `SlotCacheKind::NoGcObject`.
    // - Loads whose results remain live across an allocation stay rooted (safe under BOA_GC_STRESS=1).
    // - A second load of the same property BEFORE allocation hits `SlotCacheKind::NoGcObject`
    //   (upgrading to Rooted if the second load survives across allocation), while an allocation
    //   invalidates `SlotCacheKind::NoGcObject` entries.
    const SOURCE: &str = r#"
        function Pair(a, b) {
            this.car = a;
            this.cdr = b;
        }
        function stepWithAlloc(holder, keepRef) {
            // `tmp` is dead before `new Pair(...)` -> eligible for per-load no_gc_object.
            const tmp = holder.node;
            const v1 = tmp.car;
            // Second read of `holder.node` BEFORE allocation must upgrade if live across alloc!
            const liveAcross = holder.node;
            // Overwrite holder.node so `liveAcross` is ONLY kept alive by JIT roots across GC.
            holder.node = null;
            const fresh = new Pair(v1 + 1, { inner: v1 * 2 });
            // Allocate more garbage to stress GC while `liveAcross` and `fresh` are live.
            const scratch = [fresh.car, fresh.cdr.inner, keepRef.car];
            const res = liveAcross.cdr + scratch[0] + scratch[1] + scratch[2];
            holder.node = new Pair(v1 + 1, liveAcross.cdr + 1);
            return res;
        }
        function treeWalkWithSetupAlloc(root, target) {
            // Single allocation before a GC-free traversal loop (splay-like pattern):
            const sentinel = new Pair(0, null);
            let cur = root;
            let sum = 0;
            while (cur !== null) {
                const next = cur.cdr;
                const val = cur.car;
                sum += val;
                if (val === target) {
                    sentinel.car = sum;
                    break;
                }
                cur = next;
            }
            return sentinel.car + sum;
        }

        const holder = { node: new Pair(1, 10) };
        const keepRef = new Pair(5, 6);
        let acc = 0;
        for (let i = 0; i < 80; ++i) {
            acc += stepWithAlloc(holder, keepRef);
        }

        let list = null;
        for (let i = 10; i >= 1; --i) {
            list = new Pair(i, list);
        }
        let walkSum = 0;
        for (let i = 0; i < 80; ++i) {
            walkSum += treeWalkWithSetupAlloc(list, (i % 10) + 1);
        }
        [acc, holder.node.car, holder.node.cdr, walkSum].join(",");
    "#;

    let mut interp = Context::default();
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.entries >= 80, "{stats:?}");
}

#[test]
fn peeled_for_loop_preserves_zero_trip_mutations_getters_and_shape_changes() {
    const SOURCE: &str = r#"
        function List(elms) {
            this.elms = elms;
        }
        List.prototype.size = function () {
            return this.elms.length;
        };
        List.prototype.at = function (i) {
            return this.elms[i];
        };
        function Plan(list) {
            this.v = list;
        }
        Plan.prototype.size = function () {
            return this.v.size();
        };
        Plan.prototype.at = function (i) {
            return this.v.at(i);
        };
        Plan.prototype.run = function () {
            let sum = 0;
            for (let i = 0; i < this.size(); i++) {
                const item = this.at(i);
                sum += item.execute();
            }
            return sum;
        };
        function MutatingPlan(list) {
            this.v = list;
        }
        MutatingPlan.prototype.runMutateLen = function (limit) {
            let sum = 0;
            for (let i = 0; i < this.v.elms.length; i++) {
                sum += this.v.elms[i];
                if (this.v.elms.length < limit) {
                    this.v.elms.push(i + 10);
                }
            }
            return sum;
        };
        function A(v) { this.value = v; }
        A.prototype.execute = function () { return this.value; };
        function B(v) { this.value = v; }
        B.prototype.execute = function () { return this.value * 2; };

        const plan = new Plan(new List([new A(1), new B(2), new A(3), new B(4)]));
        const emptyPlan = new Plan(new List([]));
        let total = 0;
        for (let i = 0; i < 90; i++) {
            total += plan.run();
            total += emptyPlan.run();
        }
        // Replace property with a getter that mutates `this.v` mid-loop.
        let getterCalls = 0;
        const dynamicList = new List([new A(5), new B(6)]);
        const getterPlan = new Plan(dynamicList);
        Object.defineProperty(getterPlan, "v", {
            get() {
                getterCalls++;
                return dynamicList;
            },
            configurable: true,
        });
        const getterSum = getterPlan.run();
        // Shape transition on an existing warmed-up plan.
        plan.extra = 99;
        const afterShape = plan.run();
        // Loop that grows the array whose length is checked in the condition.
        let mutTotal = 0;
        for (let i = 0; i < 90; i++) {
            const mp = new MutatingPlan(new List([1, 2]));
            mutTotal += mp.runMutateLen(5);
        }
        [total, getterCalls, getterSum, afterShape, mutTotal].join(",");
    "#;

    let mut interp = Context::default();
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.entries >= 80, "{stats:?}");
}

#[test]
fn loop_preguards_handle_polymorphic_method_const_global_and_eval_poison_mutations() {
    const SOURCE: &str = r#"
        var Dir = { FORWARD: 1, BACKWARD: 2 };
        function Base(dir, v1, v2) {
            this.direction = dir;
            this.v1 = v1;
            this.v2 = v2;
        }
        Base.prototype.output = function () {
            return this.direction == Dir.FORWARD ? this.v2 : this.v1;
        };
        Base.prototype.input = function () {
            return this.direction == Dir.FORWARD ? this.v1 : this.v2;
        };
        function CopyC(dir, v1, v2) {
            Base.call(this, dir, v1, v2);
        }
        CopyC.prototype = Object.create(Base.prototype);
        CopyC.prototype.execute = function () {
            this.output().value = this.input().value + 1;
        };
        function DoubleC(dir, v1, v2) {
            Base.call(this, dir, v1, v2);
        }
        DoubleC.prototype = Object.create(Base.prototype);
        DoubleC.prototype.execute = function () {
            this.output().value = this.input().value * 2;
        };
        function NoopC() {}
        NoopC.prototype.execute = function () {};
        function Runner(items) {
            this.items = items;
        }
        Runner.prototype.run = function () {
            for (var i = 0; i < this.items.length; i++) {
                this.items[i].execute();
            }
        };

        var v0 = { value: 1 }, v1 = { value: 0 }, v2 = { value: 0 };
        var r = new Runner([
            new NoopC(),
            new CopyC(Dir.FORWARD, v0, v1),
            new DoubleC(Dir.FORWARD, v1, v2),
        ]);
        for (var i = 0; i < 90; i++) {
            v0.value = i;
            r.run();
        }
        var phase1 = [v0.value, v1.value, v2.value].join(":");

        // 1. Mutate a nested inherited method inside a polymorphic inline arm.
        Base.prototype.output = function () {
            return this.direction == Dir.FORWARD ? this.v1 : this.v2;
        };
        v0.value = 10; v1.value = 20; v2.value = 30;
        r.run();
        var phase2 = [v0.value, v1.value, v2.value].join(":");

        // Restore and re-warm.
        Base.prototype.output = function () {
            return this.direction == Dir.FORWARD ? this.v2 : this.v1;
        };
        for (var i = 0; i < 90; i++) {
            v0.value = i;
            r.run();
        }

        // 2. Mutate a guarded constant-object property (Dir.FORWARD).
        Dir.FORWARD = 2;
        v0.value = 5; v1.value = 7; v2.value = 9;
        r.run();
        var phase3 = [v0.value, v1.value, v2.value].join(":");

        // 3. Mutate a guarded polymorphic arm while running a subset of shapes.
        DoubleC.prototype.execute = function () {
            this.output().value = this.input().value + 100;
        };
        var rSub = new Runner([new NoopC(), new CopyC(2, v0, v1)]);
        v0.value = 3; v1.value = 4; v2.value = 5;
        rSub.run();
        r.run();
        var phase4 = [v0.value, v1.value, v2.value].join(":");

        // 4. Replace global Dir object and trigger direct eval poisoning in a helper.
        Dir = { FORWARD: 1, BACKWARD: 2 };
        v0.value = 2; v1.value = 3; v2.value = 4;
        r.run();
        var phase5 = [v0.value, v1.value, v2.value].join(":");

        [phase1, phase2, phase3, phase4, phase5].join("|");
    "#;

    let mut interp = Context::default();
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2, "{stats:?}");
    assert!(stats.entries >= 80, "{stats:?}");
}

#[test]
fn captured_slots_cache_does_not_retain_ephemeral_closures_or_this() {
    let mut context = Context::default();
    context.enable_jit();
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });

    context
        .eval(Source::from_bytes(
            r#"
            function Node(key, next) {
                this.key = key;
                this.next = next;
            }
            Node.prototype.walk = function (f) {
                var cur = this;
                while (cur) {
                    f(cur);
                    cur = cur.next;
                }
            };
            function Tree() {
                this.root = null;
            }
            Tree.prototype.exportKeys = function () {
                var out = [];
                if (this.root) {
                    this.root.walk(function (n) {
                        out.push(n.key);
                    });
                }
                return out;
            };
            var globalTree = new Tree();
            for (var i = 0; i < 400; i++) {
                globalTree.root = new Node(i, globalTree.root);
            }
            var treeRef = new WeakRef(globalTree);
            var rootRef = new WeakRef(globalTree.root);
            var firstLen = globalTree.exportKeys().length;
            globalTree = null;
            "#,
        ))
        .expect("setup and first export");

    // Clear KeptAlive (`WeakRef` stays live within the same turn per ECMAScript spec).
    context.clear_kept_objects();
    boa_gc::force_collect();
    boa_gc::force_collect();

    let result = context
        .eval(Source::from_bytes(
            r#"
            var collected = (treeRef.deref() === undefined) && (rootRef.deref() === undefined);
            // Re-run with fresh allocations that may reuse the exact same arena slot addresses
            // to ensure GC-epoch invalidation prevents ABA on `CapturedSlotsCache`.
            var t2 = new Tree();
            for (var j = 1000; j < 1050; j++) {
                t2.root = new Node(j, t2.root);
            }
            var keys2 = t2.exportKeys();
            firstLen === 400 && collected && keys2.length === 50 && keys2[0] === 1049 && keys2[49] === 1000;
            "#,
        ))
        .expect("verify collection and post-GC ABA safety");
    assert_eq!(result.as_boolean(), Some(true));
}

#[test]
fn strict_tail_call_depth_bounce_preserves_ptc_and_does_not_disable_artifacts() {
    let mut context = Context::default();
    context.enable_jit();
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    context.runtime_limits_mut().set_recursion_limit(64);

    let result = context
        .eval(Source::from_bytes(
            r#"
            "use strict";
            function leaf(x) {
                return x + 1;
            }
            function deepWithTailLeaf(d, x) {
                if (d === 0) {
                    return leaf(x);
                }
                return deepWithTailLeaf(d - 1, x) + 1;
            }
            function even(n) {
                if (n === 0) return true;
                return odd(n - 1);
            }
            function odd(n) {
                if (n === 0) return false;
                return even(n - 1);
            }
            // Warm both functions and exercise repeated tail-call depth bounces
            // well past the recursion limit (64).
            let ok = true;
            for (let i = 0; i < 20; i++) {
                ok = ok && even(400) === true && odd(401) === true;
            }
            // After repeated tail bounces, shallow calls and recursive tail calls
            // must still run cleanly in the optimizing JIT.
            let sum = 0;
            for (let i = 0; i < 50; i++) {
                sum += deepWithTailLeaf(20, i);
                if (even(10)) sum += 1;
            }
            ok && sum === 2325;
            "#,
        ))
        .expect("strict PTC mutual recursion and leaf tail calls");
    assert_eq!(result.as_boolean(), Some(true));

    let before = context.jit_stats().expect("JIT counters").optimizing;
    let after_eval = context
        .eval(Source::from_bytes(
            r#"
            "use strict";
            let total = 0;
            for (let i = 0; i < 20; i++) {
                if (even(10)) total += 1;
                total += deepWithTailLeaf(20, 1);
            }
            total;
            "#,
        ))
        .expect("post-bounce native execution");
    assert_eq!(after_eval.as_number(), Some(460.0));
    let after = context.jit_stats().expect("JIT counters").optimizing;
    assert!(
        after.entries > before.entries,
        "expected optimizing entries after tail-call depth bounces, before={before:?}, after={after:?}"
    );
    assert_eq!(
        after.exits, before.exits,
        "expected zero speculation exits after tail-call depth bounces, before={before:?}, after={after:?}"
    );
}

#[test]
fn native_callee_no_gc_invalidation_keeps_live_objects_rooted() {
    // Warm a non-inlined native callee on a GC-free path so its caller compiles
    // with `no_gc_entry` (no_gc = true), then flip the callee onto an allocating
    // path (triggering `became_allocating` and caller refresh) under GC stress.
    let source = r#"
        "use strict";
        function Holder(a, b) {
            this.a = a;
            this.b = b;
        }
        let mode = 0;
        function largeCallee(h, k) {
            // Large enough to stay out-of-line (`Call::Native`) rather than inlined.
            let x = h.a.v + h.b.v + k;
            let s = 0;
            s += (x ^ 1) + (x & 3);
            s += (x ^ 2) + (x & 5);
            s += (x ^ 3) + (x & 7);
            s += (x ^ 4) + (x & 9);
            s += (x ^ 5) + (x & 11);
            s += (x ^ 6) + (x & 13);
            s += (x ^ 7) + (x & 15);
            s += (x ^ 8) + (x & 17);
            s += (x ^ 9) + (x & 19);
            s += (x ^ 10) + (x & 21);
            if (mode !== 0) {
                // Triggers property-addition shape transition + heap allocation.
                let tmp = { p0: s, p1: k, p2: h.a };
                h["extra_" + (k & 7)] = tmp.p0;
                return tmp.p0 + tmp.p2.v;
            }
            return s;
        }
        function caller(h, n) {
            let total = 0;
            for (let i = 0; i < n; i++) {
                let obj = h.a;
                let r = largeCallee(h, i);
                total += obj.v + r;
            }
            return total;
        }
        let h = new Holder({ v: 7 }, { v: 11 });
        let r1 = caller(h, 80);
        mode = 1;
        let r2 = caller(h, 40);
        String(r1) + ":" + String(r2);
    "#;
    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let expected = interpreter
        .eval(Source::from_bytes(source))
        .expect("interpreted")
        .as_string()
        .expect("string")
        .to_std_string_escaped();
    let stats = differential(source, &expected);
    assert!(
        stats.entries > 0,
        "expected optimizing JIT execution, got {stats:?}"
    );
}

#[test]
fn compiled_exponentiation_returns_nan_for_a_nan_exponent() {
    // The optimizing tier does not take `**`, so this is the baseline tier's code.
    const SOURCE: &str = r#"
        function power(b, e) { return b ** e; }
        function toNaN(b) { return b ** NaN; }
        function assign(b, e) { b **= e; return b; }
        for (let i = 0; i < 80; ++i) {
            power(2, 3); power(1.5, 2.5); toNaN(2); assign(2, 3);
        }
        [
            power(1, NaN), power(-1, NaN), power(1.5, NaN),
            toNaN(1), toNaN(1.5), assign(1, NaN),
        ].join();
    "#;
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let result = context
        .eval(Source::from_bytes(SOURCE))
        .expect("compiled program");
    assert_eq!(result, JsValue::from(js_string!("NaN,NaN,NaN,NaN,NaN,NaN")));
    let stats = context.jit_stats().expect("JIT counters");
    assert!(stats.compilations >= 3, "{stats:?}");
}

#[test]
fn compiled_string_index_past_the_end_reads_the_prototype() {
    const SOURCE: &str = r#"
        function at(s, i) { return s[i]; }
        function last(s) {
            let found;
            for (let i = 0; i < 4; ++i) found = s[i];
            return found;
        }
        for (let i = 0; i < 80; ++i) {
            at("abc", 1); at("abc", 3); last("abc");
        }
        const before = [at("abc", 3), last("abc")];
        String.prototype[3] = "p";
        const after = [at("abc", 3), last("abc")];
        delete String.prototype[3];
        before.concat(after).map(String).join();
    "#;
    let stats = differential(SOURCE, "undefined,undefined,p,p");
    assert!(stats.compiled >= 1, "{stats:?}");
}

#[test]
fn materialized_pairs_preserve_aliases_and_owned_values_across_collection() {
    let stats = differential(
        r#"
        function Pair(a, b) { this.a = a; this.b = b; }
        function make(x) { return new Pair(x, x); }
        const pairs = [];
        for (let i = 0; i < 96; ++i) {
            const leaf = { index: i };
            pairs.push(make(leaf));
        }
        const owned = [make("a".repeat(40)), make(Symbol("s")), make(12345678901234567890n)];
        for (let i = 0; i < 96; ++i) make(i);
        pairs[0].a.index = 123;
        const last = pairs[95];
        last.extra = [last.a, pairs[0].b];
        [pairs.every(p => p.a === p.b), last.extra[0].index, last.extra[1].index,
         owned[0].b.length, owned[1].a === owned[1].b, String(owned[2].a),
         Object.keys(last).join()].join("|");
        "#,
        "true|95|123|40|true|12345678901234567890|a,b,extra",
    );
    assert!(
        stats.entries > 100 && stats.constructor_calls > 100,
        "{stats:?}"
    );
}

#[test]
fn mixed_constructor_fields_survive_collection_and_storage_growth() {
    let stats = differential_with_setup(
        r#"
        function Record8(name, id, token, child) {
            this.name = name;
            this.id = id;
            this.token = token;
            this.child = child;
            this.alias = child;
            this.copy = name;
            this.flag = false;
            this.zero = -0;
        }
        function make(name, id, token, child) {
            return new Record8(name, id, token, child);
        }
        const rows = [];
        for (let i = 0; i < 256; i++) {
            rows.push(make("row-".repeat(12) + i, 9007199254740993n + BigInt(i),
                           Symbol(String(i)), { index: i }));
        }
        collect();
        for (const row of rows) row.extra = row.child;
        collect();
        String(rows.every((row, i) =>
            row.name === "row-".repeat(12) + i && row.copy === row.name &&
            row.token.description === String(i) && row.id === 9007199254740993n + BigInt(i) &&
            row.child.index === i && row.child === row.alias && row.extra === row.child &&
            row.flag === false && Object.is(row.zero, -0)));
        "#,
        "true",
        install_collector,
    );
    assert!(stats.constructor_calls > 128, "{stats:?}");
}

#[test]
fn materialized_fields_preserve_order_and_identity_after_a_guard_exit() {
    let stats = differential_with_setup(
        r#"
        function Row(label, key, id) {
            this.label = label;
            this.key = key;
            this.id = id;
        }
        function make(label, key, id, child, reverse, input) {
            const row = new Row(label, key, id);
            if (reverse) {
                row.b = child;
                row.a = key;
            } else {
                row.a = key;
                row.b = child;
            }
            row.extra = input.value;
            return row;
        }
        const input = { value: 42 };
        const rows = [];
        for (let i = 0; i < 96; ++i) {
            rows.push(make("row-".repeat(12) + i, Symbol(String(i)),
                9007199254740993n + BigInt(i), { i }, i % 2 === 1, input));
        }
        let reads = 0;
        Object.defineProperty(input, "value", {
            get() { ++reads; collect(); return -0; }
        });
        rows.push(make("row-".repeat(12) + 96, Symbol("96"),
            9007199254741089n, { i: 96 }, false, input));
        collect();
        [reads, rows.every((r, i) =>
            Object.keys(r).join() === "label,key,id," + (i % 2 ? "b,a" : "a,b") + ",extra" &&
            r.label === "row-".repeat(12) + i && r.key.description === String(i) &&
            r.key === r.a && r.b.i === i && r.id === 9007199254740993n + BigInt(i) &&
            Object.is(r.extra, i === 96 ? -0 : 42))].join();
        "#,
        "1,true",
        install_collector,
    );
    assert!(stats.constructor_calls > 64 && stats.exits > 0, "{stats:?}");
}

#[test]
fn virtual_closure_host_virtualizes_when_inner_closure_compiles_first() {
    // Inner closures execute more frequently than their recursive host (as in
    // Earley's `deriv_trees` -> `loop1` -> `loop2` -> `loop3`), so `loop2`
    // enters `compile()` first and compiles `host` as a dependency while
    // `loop2` is in `compiling`. `host` must still virtualize all three levels.
    const SOURCE: &str = r#"
        function make() {
            var host;
            host = function (n) {
                var loop1;
                if (n <= 0) return 1;
                loop1 = function (a, acc) {
                    var loop2;
                    while (true) {
                        if (a <= 0) return acc;
                        loop2 = function (b, acc2) {
                            var loop3;
                            while (true) {
                                if (b <= 0) return loop1(a - 1, acc2);
                                var sub = host(n - 1);
                                loop3 = function (c, acc3) {
                                    if (c <= 0) return loop2(b - 1, acc3);
                                    return loop3(c - 1, acc3 + sub + a + b + c);
                                };
                                return loop3(2, acc2);
                            }
                        };
                        return loop2(2, acc);
                    }
                };
                return loop1(2, 0);
            };
            return host;
        }
        const run = make();
        let total = 0;
        for (let i = 0; i < 40; i++) {
            total += run(2);
        }
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1 && stats.entries >= 30, "{stats:?}");
}

#[test]
fn deferred_two_field_object_literal_handles_recursion_deopts_and_gc() {
    // Exercises deferred 2-field object literal fusion across:
    // 1. Self-recursive tree construction (`{ left: build(d-1), right: build(d-1) }`),
    // 2. Cold deopt inside `e1` (after slot 0 is computed) and inside a recursive callee,
    // 3. Preserving `v0` across GC / root compaction during `e1`,
    // 4. Symbol and BigInt slow paths when materializing two fields.
    const SOURCE: &str = r#"
        let calls = 0;
        function build(depth, tag, trigger) {
            calls++;
            if (depth === 0) {
                if (trigger) {
                    return { a: Symbol(tag), b: 9007199254740993n };
                }
                return { a: tag, b: "leaf-" + tag };
            }
            return {
                left: build(depth - 1, tag + 1, false),
                right: build(depth - 1, tag + 2, trigger && depth === 1),
            };
        }
        function sumTree(n) {
            if ("a" in n) {
                return typeof n.a === "symbol" ? Number(n.b - 9007199254740990n) : n.a + n.b.length;
            }
            return sumTree(n.left) + sumTree(n.right);
        }
        let acc = 0;
        for (let i = 0; i < 80; i++) {
            const t = build(3, i, i === 70);
            acc += sumTree(t);
            if (i === 75) {
                collect();
            }
        }
        const pair = { x: Symbol("s"), y: 123n };
        const keys = Object.keys(build(1, 0, false)).join(",");
        [calls, acc, keys, pair.x.description, String(pair.y)].join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    install_collector(&mut interp);
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential_with_setup(SOURCE, &expected, install_collector);
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn value_knowledge_gvn_across_calls_merges_loops_and_coercion_deopt() {
    // Exercises ValueKnowledge equality GVN across:
    // 1. Cross-call reuse via canonical aliases (`output()` -> `input()`),
    // 2. Branch-edge constant refinement (`if (d == 1) { if (d == 1) ... }`),
    // 3. Peeled `for` loop whose condition property is mutated inside the loop
    //    (verifies pre-peel knowledge never masks in-loop mutations),
    // 4. `valueOf()` coercion deopt and float/boolean/string/nullish edge values.
    const SOURCE: &str = r#"
        var Dir = { FORWARD: 1, BACKWARD: -1, NONE: 0 };
        function Node(d, v1, v2) {
            this.dir = d;
            this.v1 = v1;
            this.v2 = v2;
        }
        Node.prototype.output = function () {
            return (this.dir == Dir.FORWARD) ? this.v2 : this.v1;
        };
        Node.prototype.input = function () {
            return (this.dir == Dir.FORWARD) ? this.v1 : this.v2;
        };
        Node.prototype.transfer = function () {
            var out = this.output();
            var inp = this.input();
            var bonus = 0;
            if (this.dir == Dir.FORWARD) {
                if (this.dir == Dir.FORWARD) bonus += 1;
                if (this.dir != Dir.FORWARD) bonus += 100;
            } else {
                if (this.dir == Dir.FORWARD) bonus += 1000;
                if (this.dir != Dir.FORWARD) bonus += 2;
            }
            return out.val * 3 + inp.val + bonus;
        };
        function mutateInPeeledLoop(box) {
            var trips = 0;
            for (var i = 0; box.flag == 1; i++) {
                trips++;
                if (i === 2) box.flag = 0;
                if (i > 10) return -999;
            }
            return trips;
        }
        var a = { val: 7 }, b = { val: 11 };
        var n1 = new Node(1, a, b);
        var n2 = new Node(-1, a, b);
        var sum = 0;
        for (var i = 0; i < 80; i++) {
            sum += (i & 1 ? n1 : n2).transfer();
            sum += mutateInPeeledLoop({ flag: 1 });
        }
        // Coercion & non-int32 edge cases.
        var valueOfCalls = 0;
        var tricky = [
            new Node(1.0, a, b),
            new Node(-0.0, a, b),
            new Node(NaN, a, b),
            new Node(null, a, b),
            new Node(undefined, a, b),
            new Node(true, a, b),
            new Node("1", a, b),
            new Node({ valueOf() { valueOfCalls++; return 1; } }, a, b),
        ];
        var edgeSum = 0;
        for (var j = 0; j < tricky.length; j++) {
            edgeSum += tricky[j].transfer();
        }
        [sum, edgeSum, valueOfCalls].join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn branchless_ternary_own_load_handles_getters_proxies_aliasing_and_gc() {
    // Verifies branchless ternary own-slot `select` fusion:
    // 1. Both `Equal + BooleanBranch` and standalone `BooleanBranch` diamonds,
    // 2. Destination aliasing the receiver (`p = flag ? p.left : p.right`),
    // 3. Untaken-arm getter MUST NOT execute (must deopt cleanly to interpreter),
    // 4. Proxy, missing property, null receiver TypeError, and GC stress.
    const SOURCE: &str = r#"
        function Pair(a, b) {
            this.a = a;
            this.b = b;
        }
        Pair.prototype.pickEq = function (k) {
            return (k == 1) ? this.a : this.b;
        };
        function walkAlias(node, bits) {
            var p = node;
            for (var i = 0; i < 4; i++) {
                p = ((bits >> i) & 1) ? p.a : p.b;
            }
            return p;
        }
        var leaf1 = { tag: "L1" }, leaf2 = { tag: "L2" };
        var mid1 = new Pair(leaf1, leaf2);
        var mid2 = new Pair(leaf2, leaf1);
        var root = new Pair(mid1, mid2);
        root.a.a = root;
        root.a.b = root;
        root.b.a = root;
        root.b.b = root;
        var hits = 0;
        for (var i = 0; i < 80; i++) {
            var x = mid1.pickEq(i & 1);
            var y = walkAlias(root, i);
            if (x && y) hits++;
            if (i === 40) collect();
        }
        // Getter on the UNTAKEN arm must NOT run!
        var getterCalls = 0;
        var guarded = new Pair("ok-a", "ok-b");
        Object.defineProperty(guarded, "b", {
            get() { getterCalls++; return "from-getter"; }
        });
        var resTakenA = guarded.pickEq(1);
        var afterA = getterCalls;
        var resTakenB = guarded.pickEq(0);
        var afterB = getterCalls;
        // Missing property on untaken arm & Proxy receiver & null TypeError.
        var partial = { a: "only-a" };
        var resPartial = Pair.prototype.pickEq.call(partial, 1);
        var proxyGets = [];
        var prox = new Proxy(new Pair("pa", "pb"), {
            get(t, k) { proxyGets.push(String(k)); return t[k]; }
        });
        var resProxy = Pair.prototype.pickEq.call(prox, 1);
        var threw = false;
        try {
            Pair.prototype.pickEq.call(null, 1);
        } catch (e) {
            threw = e instanceof TypeError;
        }
        [hits, resTakenA, afterA, resTakenB, afterB, resPartial, resProxy, proxyGets.join("+"), threw].join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    install_collector(&mut interp);
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential_with_setup(SOURCE, &expected, install_collector);
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn loop_hoisted_dense_array_handles_element_i32_f64_sparse_and_mutation() {
    // Verifies KnownArray::HoistedDense across peeled read-only loops:
    // 1. DenseElement (objects/strings with GC), DenseI32, and DenseF64 (-0, NaN),
    // 2. Fallback to sparse array with holes and non-array array-like object,
    // 3. Loops that mutate the array (push / store indexed / length=0) must
    //    downgrade hoisted headers and observe updated elements/lengths.
    const SOURCE: &str = r#"
        function Wrap(elms) { this.elms = elms; }
        Wrap.prototype.size = function () { return this.elms.length; };
        Wrap.prototype.at = function (i) { return this.elms[i]; };

        function sumObjs(w) {
            var s = 0;
            for (var i = 0; i < w.size(); i++) {
                var e = w.at(i);
                s += e ? e.v : 0;
            }
            return s;
        }
        function sumI32(arr) {
            var s = 0;
            for (var i = 0; i < arr.length; i++) {
                s += arr[i] || 0;
            }
            return s;
        }
        function sumF64(arr) {
            var s = 0;
            var negZeros = 0;
            var nans = 0;
            for (var i = 0; i < arr.length; i++) {
                var v = arr[i];
                if (Object.is(v, -0)) negZeros++;
                else if (v !== v) nans++;
                else s += v;
            }
            return s + negZeros * 100 + nans * 1000;
        }
        function mutateLoop(arr) {
            var s = 0;
            for (var i = 0; i < arr.length; i++) {
                s += arr[i];
                if (i === 1 && arr.length < 5) arr.push(10);
                if (i === 2) arr[3] = 20;
            }
            return s;
        }

        var objArr = [];
        var i32Arr = [];
        var f64Arr = [1.5, -0.0, NaN, 2.5];
        for (var i = 0; i < 8; i++) {
            objArr.push({ v: i + 1 });
            i32Arr.push(i + 10);
        }
        var wObj = new Wrap(objArr);
        var acc = 0;
        for (var k = 0; k < 80; k++) {
            acc += sumObjs(wObj);
            acc += sumI32(i32Arr);
            acc += sumF64(f64Arr);
            acc += mutateLoop([1, 2, 3]);
            if (k === 50) collect();
        }
        // Sparse array & non-array array-like fallback on already-compiled functions!
        var sparse = [];
        sparse[0] = { v: 7 };
        sparse[5] = { v: 13 };
        var arrayLike = { length: 3, 0: { v: 2 }, 1: { v: 4 }, 2: { v: 6 } };
        var sparseI32 = [];
        sparseI32[0] = 3;
        sparseI32[4] = 9;
        var extra = sumObjs(new Wrap(sparse)) + sumObjs(new Wrap(arrayLike)) + sumI32(sparseI32);
        [acc, extra].join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    install_collector(&mut interp);
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential_with_setup(SOURCE, &expected, install_collector);
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn inline_shape_transition_stores_polymorphic_setters_non_extensible_and_gc() {
    const SOURCE: &str = r#"
        function Base(strength, label) {
            this.strength = strength;
            this.label = label;
        }
        function SubA(a, b, strength, label) {
            Base.call(this, strength, label);
            this.v1 = a;
            this.v2 = b;
            this.dir = 0;
        }
        SubA.prototype = Object.create(Base.prototype);
        function SubB(a, b, scale, offset, strength, label) {
            this.dir = 0;
            this.scale = scale;
            this.offset = offset;
            Base.call(this, strength, label);
            this.v1 = a;
            this.v2 = b;
            this.dir = 1;
        }
        SubB.prototype = Object.create(Base.prototype);

        function buildPair(i, tag) {
            var a = new SubA(i, i + 1, { s: i }, "a" + i);
            var b = new SubB(i + 2, i + 3, 10, 100, { s: i + 1 }, tag);
            return a.v1 + a.v2 + a.strength.s + a.label.length + a.dir
                 + b.v1 + b.v2 + b.scale + b.offset + b.strength.s + b.dir;
        }

        function attachDynamic(obj, val) {
            obj.dyn = val;
            return obj.dyn;
        }

        var sum = 0;
        var sym = Symbol("s");
        for (var i = 0; i < 90; i++) {
            sum += buildPair(i, i % 3 === 0 ? sym : (i % 3 === 1 ? 10n : "b" + i));
            var d = new SubA(1, 2, { s: 3 }, "x");
            attachDynamic(d, i % 2 === 0 ? { k: i } : "v" + i);
            if (i === 60) collect();
        }

        // Non-extensible receiver must NOT append via inline transition.
        var frozen = Object.preventExtensions(new SubA(1, 2, { s: 4 }, "f"));
        var resFrozen = attachDynamic(frozen, 99);
        var hasDynOnFrozen = Object.prototype.hasOwnProperty.call(frozen, "dyn");

        // Installing a setter on the prototype must invalidate the transition ChainCell.
        var setterHits = 0;
        Object.defineProperty(SubA.prototype, "dyn", {
            set: function (v) { setterHits += v; },
            get: function () { return setterHits; },
            configurable: true,
        });
        var withSetter = new SubA(1, 2, { s: 5 }, "s");
        var resSetter = attachDynamic(withSetter, 42);
        var hasOwnAfterSetter = Object.prototype.hasOwnProperty.call(withSetter, "dyn");

        collect();
        [sum, String(resFrozen), hasDynOnFrozen, setterHits, resSetter, hasOwnAfterSetter].join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    install_collector(&mut interp);
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential_with_setup(SOURCE, &expected, install_collector);
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn native_entry_sentinel_return_preserves_all_nan_and_primitive_values() {
    // Verifies that the register-returned `Entry` ABI (`DEOPT_SENTINEL = u64::MAX`)
    // never collides with NaN (including arithmetic 0/0, -NaN, Float64Array
    // all-ones payload 0xFFFF_FFFF_FFFF_FFFF), -0, ±Infinity, booleans, null,
    // undefined, strings, BigInts, or objects across self-recursive calls and
    // native constructor calls.
    const SOURCE: &str = r#"
        var buf = new ArrayBuffer(8);
        var u32 = new Uint32Array(buf);
        var f64 = new Float64Array(buf);
        u32[0] = 0xffffffff;
        u32[1] = 0xffffffff;
        var allOnesNan = f64[0];

        function recNan(n, kind) {
            if (n <= 0) {
                if (kind === 0) return n / n;
                if (kind === 1) return -(n / n);
                if (kind === 2) return allOnesNan;
                if (kind === 3) return -0;
                if (kind === 4) return -Infinity;
                if (kind === 5) return null;
                if (kind === 6) return undefined;
                return { k: kind };
            }
            var sub = recNan(n - 1, kind);
            if (n === 999) return 0;
            return sub;
        }

        function BigCtor(a, b, c) {
            this.sum = a + b + c;
            if (a < 0) return { override: b };
        }

        var out = [];
        for (var w = 0; w < 8; w++) {
            recNan(0, w);
        }
        for (var i = 0; i < 160; i++) {
            var k = i & 7;
            var r = recNan(3, k);
            if (i >= 152) {
                if (typeof r === "number") {
                    out.push(Object.is(r, -0) ? "-0" : String(r));
                } else if (r && typeof r === "object") {
                    out.push("obj:" + r.k);
                } else {
                    out.push(String(r));
                }
            }
        }
        var c1 = new BigCtor(1, 2, 3);
        var c2 = new BigCtor(-1, 42, 0);
        out.push(c1.sum, c2.override);
        out.join("|");
    "#;
    assert_ne!(JsValue::nan().jit_bits(), super::DEOPT_SENTINEL);
    assert_ne!(
        JsValue::new(f64::from_bits(u64::MAX)).jit_bits(),
        super::DEOPT_SENTINEL
    );
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(
        stats.compiled >= 1 && stats.entries >= 60 && stats.direct >= 100 && stats.exits == 0,
        "{stats:?}"
    );
}

#[test]
fn polymorphic_shape_specialization_and_short_circuit_jump_threading() {
    // Exercises:
    // 1. Per-shape specialization in `emit_direct_method_dispatch` when multiple
    //    receiver shapes (SubA, SubB with distinct field offsets) share a prototype
    //    method alongside a second target (SubC), including writes to `this`, GC,
    //    prototype replacement, and Proxy receiver deopt.
    // 2. `Equal -> BooleanBranch -> BooleanBranch` jump-threading for `&&`, `||`,
    //    negated `&&`, early-return `then` blocks (where `else_pc` had pred_count=1),
    //    and live short-circuit result registers.
    // 3. Constant-folded `StoreNan` / `StorePositiveInfinity` / `StoreNegativeInfinity`.
    const SOURCE: &str = r#"
        function Base() {}
        Base.prototype.isActive = function () {
            return this.dir !== 0;
        };
        Base.prototype.bump = function (delta) {
            this.acc = this.acc + delta;
            return this.acc;
        };

        function SubA(dir, acc) {
            this.dir = dir;
            this.acc = acc;
        }
        SubA.prototype = Object.create(Base.prototype);

        function SubB(pad1, pad2, dir, acc) {
            this.pad1 = pad1;
            this.pad2 = pad2;
            this.dir = dir;
            this.acc = acc;
        }
        SubB.prototype = Object.create(Base.prototype);

        function SubC(flag, acc) {
            this.flag = flag;
            this.acc = acc;
        }
        SubC.prototype.isActive = function () {
            return this.flag;
        };
        SubC.prototype.bump = function (delta) {
            this.acc = this.acc + delta * 2;
            return this.acc;
        };

        function scan(list, skip) {
            var total = 0;
            for (var i = 0; i < list.length; i++) {
                var c = list[i];
                if (c != skip && c.isActive()) {
                    total += c.bump(1);
                }
                if (c === skip || !c.isActive()) {
                    total += 100;
                }
            }
            return total;
        }

        function earlyReturnThread(a, b, c) {
            if (a != b && c.isActive()) {
                return c.bump(3);
            }
            var keep = (a === b && c.isActive());
            return keep ? -1 : -2;
        }

        function constSpecials(k) {
            if (k === 0) return 0 / 0;
            if (k === 1) return 1 / 0;
            return -1 / 0;
        }

        var a1 = new SubA(1, 10);
        var a2 = new SubA(0, 20);
        var b1 = new SubB("p", "q", 2, 30);
        var b2 = new SubB("r", "s", 0, 40);
        var c1 = new SubC(true, 50);
        var c2 = new SubC(false, 60);
        var list = [a1, a2, b1, b2, c1, c2];

        var acc = 0;
        for (var i = 0; i < 120; i++) {
            var skip = list[i % list.length];
            acc += scan(list, skip);
            acc += earlyReturnThread(list[i % 3], skip, list[(i + 1) % list.length]);
            if (i === 80) collect();
        }

        // Constant-folded NaN / +Inf / -Inf must stay optimized with zero exits.
        var specials = 0;
        for (var j = 0; j < 100; j++) {
            var v = constSpecials(j % 3);
            if (v !== v) specials += 1;
            else if (v === Infinity) specials += 10;
            else if (v === -Infinity) specials += 100;
        }

        // Proxy receiver deopt on specialized direct-method site.
        var proxyHits = 0;
        var p = new Proxy(new SubA(1, 5), {
            get: function (target, prop, recv) {
                proxyHits++;
                return Reflect.get(target, prop, recv);
            }
        });
        var proxyRes = scan([p, b1, c1], null);

        // Prototype mutation invalidation on specialized site.
        Base.prototype.isActive = function () { return true; };
        var mutatedRes = scan([a2, b2, c2], null);

        [acc, specials, proxyHits > 0, proxyRes, mutatedRes].join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    install_collector(&mut interp);
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential_with_setup(SOURCE, &expected, install_collector);
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn inlined_rotated_callee_deopt_with_non_uniform_register_kind() {
    const SOURCE: &str = r#"
        function straight1(n, x, y) {
            let t = 0, u = 0.25;
            for (let i = 0; i < n; i++) {
                u = (i + 1 - n) * x;
            }
            return t + u;
        }

        function step(i, inc) {
            return i + inc;
        }

        function nestedUpdate(n, x, inc) {
            let t = 0, u = 0.5;
            for (let i = 0; i < n; i = step(i, inc)) {
                u = (i + 1 - n) * x;
            }
            return t + u;
        }

        function runDirect() {
            let result = 0;
            for (let call = 0; call < 90; call++) {
                result += straight1(10, call === 85 ? 1000000000 : 256, 4294967295);
            }
            return result;
        }

        function runNested() {
            let result = 0;
            for (let call = 0; call < 90; call++) {
                result += nestedUpdate(8, 256, call === 85 ? 2147483647 : 1);
            }
            return result;
        }

        [runDirect(), runNested()].join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(
        stats.loop_compiled >= 2 && stats.loop_entries >= 2,
        "{stats:?}"
    );
}

#[test]
fn slot_rep_signed_bounds_and_modular_range_cover_all_nan_boxed_kinds() {
    use crate::{
        JsBigInt, JsObject, JsString, JsSymbol, JsValue, object::shape::shared_shape::SlotRep,
    };

    let obj = JsObject::with_null_proto();
    let sym = JsSymbol::new(Some(JsString::from("rep_sym"))).expect("sym");
    let cases: [(&str, JsValue, SlotRep); 19] = [
        ("-0.0", JsValue::from(-0.0_f64), SlotRep::Number),
        ("+0.0", JsValue::from(0.0_f64), SlotRep::Number),
        ("-1.0", JsValue::from(-1.0_f64), SlotRep::Number),
        ("1.5", JsValue::from(1.5_f64), SlotRep::Number),
        ("NaN", JsValue::nan(), SlotRep::Number),
        ("+Inf", JsValue::from(f64::INFINITY), SlotRep::Number),
        ("-Inf", JsValue::from(f64::NEG_INFINITY), SlotRep::Number),
        ("i32::MIN", JsValue::from(i32::MIN), SlotRep::Int32),
        ("-1", JsValue::from(-1_i32), SlotRep::Int32),
        ("0", JsValue::from(0_i32), SlotRep::Int32),
        ("1", JsValue::from(1_i32), SlotRep::Int32),
        ("i32::MAX", JsValue::from(i32::MAX), SlotRep::Int32),
        ("false", JsValue::from(false), SlotRep::Bool),
        ("true", JsValue::from(true), SlotRep::Bool),
        ("null", JsValue::null(), SlotRep::NonOwning),
        ("undefined", JsValue::undefined(), SlotRep::NonOwning),
        ("object", JsValue::from(obj), SlotRep::Object),
        (
            "string",
            JsValue::from(JsString::from("hello")),
            SlotRep::Any,
        ),
        ("symbol", JsValue::from(sym), SlotRep::Any),
    ];
    let bigint_case = ("bigint", JsValue::from(JsBigInt::from(42)), SlotRep::Any);

    for (label, value, exact_rep) in cases.iter().chain(std::iter::once(&bigint_case)) {
        let bits = value.jit_bits();
        let (own, ni, nn, nb, no, non_obj_null) = JsValue::slot_rep_violations_bits(bits);
        let derived = if own {
            if !no {
                SlotRep::Object
            } else if !non_obj_null {
                SlotRep::ObjectOrNull
            } else {
                SlotRep::Any
            }
        } else if nn {
            if nb {
                SlotRep::NonOwning
            } else {
                SlotRep::Bool
            }
        } else if ni {
            SlotRep::Number
        } else {
            SlotRep::Int32
        };
        assert_eq!(derived, *exact_rep, "slot_rep_violations_bits for {label}");
        assert_eq!(
            value.slot_rep_violations(),
            (own, ni, nn, nb, no, non_obj_null),
            "{label}"
        );
        assert_eq!(
            !non_obj_null,
            value.is_object() || value.is_null(),
            "non_obj_or_null for {label}"
        );

        for rep in [
            SlotRep::Int32,
            SlotRep::Number,
            SlotRep::Bool,
            SlotRep::NonOwning,
            SlotRep::Object,
            SlotRep::ObjectOrNull,
            SlotRep::Any,
        ] {
            let expected_accept = if rep == SlotRep::ObjectOrNull {
                value.is_object() || value.is_null()
            } else {
                rep.join(*exact_rep) == rep
            };
            let (min_s, max_s) = rep.jit_signed_bounds();
            let signed_ok = (bits as i64) >= min_s && (bits as i64) <= max_s;
            let min_u = min_s.cast_unsigned();
            let span_u = max_s.cast_unsigned().wrapping_sub(min_u);
            let modular_ok = bits.wrapping_sub(min_u) <= span_u;
            assert_eq!(
                signed_ok, expected_accept,
                "signed bounds mismatch for {label} under {rep:?}"
            );
            assert_eq!(
                modular_ok, expected_accept,
                "modular range mismatch for {label} under {rep:?}"
            );
        }
    }
}

#[test]
fn shared_shape_slot_rep_widening_invalidation_and_gc_integrity() {
    const SOURCE: &str = r#"
        function Box(x, y) {
            this.x = x;
            this.y = y;
        }

        function readAdd(b) {
            return b.x + b.y;
        }

        function eqOne(b) {
            return b.x == 1 ? 10 : 20;
        }

        function writeX(b, v) {
            b.x = v;
            return b.x;
        }

        // Progressive widening: Int32 -> Number (-0.0, 1.5, NaN) -> NonOwning (bool/null/undef) -> Any (string/object).
        let out = [];
        let b1 = new Box(1, -1);
        let b2 = new Box(2, 3);
        for (let i = 0; i < 80; i++) {
            writeX(b1, (i & 1) === 0 ? 1 : -1);
            readAdd(b1);
            eqOne(b1);
        }
        out.push(readAdd(b1), eqOne(b1), eqOne(b2));

        // Widen via store guard to Number (float, -0.0, NaN).
        writeX(b1, 1.5);
        out.push(readAdd(b1), eqOne(b1));
        writeX(b1, -0.0);
        out.push(Object.is(b1.x, -0));
        writeX(b1, NaN);
        out.push(Number.isNaN(readAdd(b1)));
        writeX(b1, 1.0);
        out.push(eqOne(b1));

        // Widen to NonOwning (boolean, null, undefined).
        writeX(b1, true);
        out.push(readAdd(b1), eqOne(b1));
        writeX(b1, null);
        out.push(readAdd(b1), eqOne(b1));
        writeX(b1, undefined);
        out.push(Number.isNaN(readAdd(b1)));

        // Widen to Any (dynamically allocated string & object, verified across GC).
        for (let i = 0; i < 60; i++) {
            let s = "v" + i;
            writeX(b1, s);
            if (i === 59) {
                collect();
                out.push(readAdd(b1));
            }
        }
        writeX(b1, { valueOf() { return 42; } });
        collect();
        out.push(readAdd(b1));

        // Mid-frame invalidation across uninlined calls, Object.defineProperty, Reflect.set,
        // and fresh constructor allocation of the same shape without re-executing side effects.
        function Cell(v) {
            this.v = v;
        }
        let triggerCount = 0;
        function midCallRead(c, cb) {
            let before = c.v;
            cb(c);
            let after = c.v;
            return before + ":" + after;
        }
        let c1 = new Cell(7);
        let noop = function (_c) { triggerCount++; };
        for (let i = 0; i < 80; i++) {
            midCallRead(c1, noop);
        }
        triggerCount = 0;
        out.push(midCallRead(c1, function (c) { triggerCount++; c.v = 2.5; }), triggerCount);

        let c2 = new Cell(5);
        function Cell2(v) { this.v = v; }
        let c2a = new Cell2(5);
        for (let i = 0; i < 80; i++) {
            midCallRead(c2a, noop);
        }
        triggerCount = 0;
        out.push(
            midCallRead(c2a, function (c) {
                triggerCount++;
                Object.defineProperty(c, "v", { value: "defprop" });
            }),
            triggerCount
        );
        collect();
        out.push(c2a.v);

        function Cell3(v) { this.v = v; }
        let c3 = new Cell3(9);
        for (let i = 0; i < 80; i++) {
            midCallRead(c3, noop);
        }
        triggerCount = 0;
        out.push(
            midCallRead(c3, function (c) {
                triggerCount++;
                Reflect.set(c, "v", "refl");
            }),
            triggerCount
        );
        collect();
        out.push(c3.v);

        // Ancestor -> descendant propagation across transition chain S1({a}) -> S2({a, b}).
        function makeS1(a) {
            let o = {};
            o.a = a;
            return o;
        }
        function makeS2(a, b) {
            let o = makeS1(a);
            o.b = b;
            return o;
        }
        function sumS2(o) {
            return o.a + o.b;
        }
        let s1 = makeS1(1);
        let s2 = makeS2(3, 4);
        for (let i = 0; i < 80; i++) {
            sumS2(s2);
        }
        // Widen ancestor S1.a -> Any, then transition a fresh S1 with string into S2.
        s1.a = "anc";
        let s2Wide = makeS2("wide", 2);
        collect();
        out.push(sumS2(s2Wide));

        // Transition store guard: S0 -> S1 where S1.k is Int32, then widened via transition store.
        function addK(o, v) {
            o.k = v;
            return o;
        }
        function readK(o) {
            return o.k + 1;
        }
        for (let i = 0; i < 80; i++) {
            let obj = addK({}, i);
            readK(obj);
        }
        let wideTrans = addK({}, "tr_" + 9);
        collect();
        out.push(readK(wideTrans));

        // Unary Neg / Pos edge cases (-0, i32::MIN, -1).
        let zero = 0;
        let minI32 = -2147483648;
        let one = 1;
        out.push(Object.is(-zero, -0), -minI32, -one, +one, +"42");

        // SlotRep::Object specialization: object-only field dereference, equality,
        // object-to-object overwrite under GC, and widening Object -> null / string / int32.
        function Holder(a, b) {
            this.a = a;
            this.b = b;
        }
        function derefAndEq(h) {
            let same = h.a === h.b;
            let truthy = h.a ? 1 : 0;
            return (h.a.n + h.b.n) + (same ? 100 : 0) + truthy;
        }
        function swapA(h, next) {
            h.a = next;
            return h.a;
        }
        let leaf1 = { n: 10 };
        let leaf2 = { n: 20 };
        let h1 = new Holder(leaf1, leaf2);
        let h2 = new Holder(leaf1, leaf1);
        for (let i = 0; i < 80; i++) {
            swapA(h1, (i & 1) === 0 ? { n: i } : leaf1);
            derefAndEq(h1);
            derefAndEq(h2);
        }
        collect();
        out.push(derefAndEq(h1), derefAndEq(h2));
        // Widen Holder.a from Object -> Any via null, string, and int32.
        swapA(h1, null);
        out.push(h1.a === null, Boolean(h1.a));
        swapA(h1, "obj_to_str_" + 7);
        collect();
        out.push(h1.a, typeof h1.a);
        swapA(h1, 123);
        out.push(h1.a + 1);

        // Literal { obj, num } widening from (Object, Int32) -> (Any, Int32).
        function makePair(o, n) {
            return { obj: o, num: n };
        }
        function readPair(p) {
            return (p.obj ? p.obj.n : -1) + p.num;
        }
        let accPair = 0;
        for (let i = 0; i < 80; i++) {
            accPair += readPair(makePair(leaf2, i));
        }
        let nullPair = makePair(null, 5);
        let strPair = makePair("s" + 9, 5);
        collect();
        out.push(accPair, readPair(nullPair), typeof strPair.obj);

        out.join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    install_collector(&mut interp);
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential_with_setup(SOURCE, &expected, install_collector);
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn speculative_length_i32_handles_arrays_strings_huge_lengths_and_custom_objects() {
    const SOURCE: &str = r#"
        function sumLen(x) {
            let s = 0;
            for (let i = 0; i < x.length; i++) {
                s += i;
            }
            return s;
        }
        function getLen(x) {
            return x.length;
        }
        let arr = [1, 2, 3, 4, 5];
        let out = [];
        for (let i = 0; i < 80; i++) {
            sumLen(arr);
            getLen(arr);
            getLen("hello");
        }
        out.push(sumLen(arr), getLen(arr), getLen("hello"), getLen(""));

        // Transition speculative Int32 length site to huge array (> i32::MAX),
        // plain objects with numeric/string/getter lengths, and TypedArray.
        let huge = [];
        huge.length = 0x80000000;
        out.push(getLen(huge));
        out.push(getLen({ length: 7 }), getLen({ length: "abc" }), getLen({ get length() { return 99; } }));
        out.push(getLen(new Int32Array(6)));
        out.push(sumLen({ length: 4 }), sumLen("abcd"));
        // Verify subsequent calls after fallback still match interpreter cleanly.
        for (let i = 0; i < 40; i++) {
            getLen(arr);
            getLen({ length: i });
        }
        out.push(getLen(arr), getLen({ length: 12 }));
        out.join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn known_number_equality_fast_path_matches_interpreter_across_int32_and_float_edges() {
    const SOURCE: &str = r#"
        function Box(v) {
            this.v = v;
        }
        // Widen `Box.v` to `SlotRep::Number` (both Int32 and Float64 observed).
        let seedI = new Box(2);
        let seedF = new Box(2.5);

        function cmpConstBranch(b) {
            let r = 0;
            if (b.v == 2) r |= 1;
            if (b.v != 2) r |= 2;
            if (b.v === 0) r |= 4;
            if (b.v !== 0) r |= 8;
            if (b.v === -2147483648) r |= 16;
            return r;
        }
        function cmpConstVal(b) {
            return (b.v == 2) + ":" + (b.v != 2) + ":" + (b.v === 0) + ":" + (b.v !== 0);
        }
        function cmpTwoNumbers(a, b) {
            let eq = (a.v == b.v) ? 1 : 0;
            let seq = (a.v === b.v) ? 2 : 0;
            let neq = (a.v != b.v) ? 4 : 0;
            let sneq = (a.v !== b.v) ? 8 : 0;
            return eq | seq | neq | sneq;
        }
        function cmpNumberAny(a, x) {
            return ((a.v === x) ? 1 : 0) | ((a.v !== x) ? 2 : 0);
        }
        function bitAndThenEq(b) {
            return (b.v & 4) != 0 || (b.v == 2);
        }

        // Warm all functions on Int32 values so optimizing JIT specializes them.
        for (let i = 0; i < 80; i++) {
            cmpConstBranch(seedI);
            cmpConstVal(seedI);
            cmpTwoNumbers(seedI, seedI);
            cmpNumberAny(seedI, 2);
            bitAndThenEq(seedI);
        }

        let numVals = [
            0,
            -0.0,
            2,
            4.0 / 2.0,
            2.5,
            3,
            4,
            NaN,
            Infinity,
            -Infinity,
            2147483648.0,
            -2147483648,
        ];
        let boxes = numVals.map(function (v) { return new Box(v); });
        let anyVals = [0, -0.0, 2, 2.0, 2.5, NaN, "2", true, false, null, undefined, {}];

        let out = [];
        for (let i = 0; i < boxes.length; i++) {
            out.push(cmpConstBranch(boxes[i]), cmpConstVal(boxes[i]), bitAndThenEq(boxes[i]));
            for (let j = 0; j < boxes.length; j++) {
                out.push(cmpTwoNumbers(boxes[i], boxes[j]));
            }
            for (let j = 0; j < anyVals.length; j++) {
                out.push(cmpNumberAny(boxes[i], anyVals[j]));
            }
        }
        out.push(seedF.v);
        out.join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 4 && stats.entries >= 300, "{stats:?}");
}

#[test]
fn lean_self_entry_and_packed_const_mask_cache_invalidation_and_deopt() {
    // Exercises:
    // 1. Packed ConstMaskCache validity mask combining const_global, inherited,
    //    instanceof, and vconstruct guards in a single 31-bit-capped slot.
    // 2. Lean internal self-entry for direct self-recursion with argc = 0, 1, 2
    //    (including primary_holder in register r8 for argc <= 1 and ConstMaskCache
    //    load for argc == 2).
    // 3. External-entry invalidation and deopt paths:
    //    - const_gen invalidation (inherited method + global mutation)
    //    - FIELD_REP_GEN widening before entry and mid-recursion
    //    - alternate closure sharing the same CodeBlock (callee != primary)
    //    - realm global environment poisoning via indirect eval
    const SOURCE: &str = r#"
        function Node(val, next) {
            this.val = val;
            this.next = next;
        }
        Node.prototype.weight = function () {
            return this.val;
        };

        var GLOBAL_ACC = 0;
        var CONST_FACTOR = 3;

        // argc = 1, lean_self_entry + primary_holder (GLOBAL_ACC) + const_global
        // + inherited (weight) + instanceof (Node) + vconstruct (new Node).
        function walk1(n) {
            if (!(n instanceof Node)) return 0;
            GLOBAL_ACC += 1;
            var w = n.weight() * CONST_FACTOR;
            if (n.next === null) return w;
            return w + walk1(n.next);
        }

        // argc = 2, lean_self_entry + primary_holder (GLOBAL_ACC) + const_global + instanceof.
        function walk2(a, b) {
            if (!(a instanceof Node) || !(b instanceof Node)) return 0;
            GLOBAL_ACC += 1;
            var s = a.val + b.val + CONST_FACTOR;
            if (a.next === null || b.next === null) return s;
            return s + walk2(a.next, b.next);
        }

        // argc = 0, lean_self_entry + primary_holder + self_tail_call.
        var COUNT0 = 0;
        function countdown0() {
            if (COUNT0 <= 0) return GLOBAL_ACC;
            COUNT0 -= 1;
            GLOBAL_ACC += 2;
            return countdown0();
        }

        // Build a linked list of depth 12.
        var head = null;
        for (var i = 1; i <= 12; i++) {
            head = new Node(i, head);
        }

        var r1 = 0;
        var r2 = 0;
        var r0 = 0;
        for (var k = 0; k < 80; k++) {
            r1 += walk1(head);
            r2 += walk2(head, head);
            COUNT0 = 6;
            r0 += countdown0();
        }

        // 1. Invalidate inherited method in packed ConstMaskCache (const_gen bump).
        Node.prototype.weight = function () {
            return this.val * 2;
        };
        var afterProto = walk1(head);

        // 2. Widen Node.val from Int32 -> Number (FIELD_REP_GEN bump before external entry).
        var floatNode = new Node(1.5, head);
        var afterWiden = walk1(floatNode) + walk2(floatNode, head);

        // 3. Mutate CONST_FACTOR (const_global invalidation).
        CONST_FACTOR = 5;
        var afterConstMut = walk1(head) + walk2(head, head);

        // 4. Two distinct closures sharing the same CodeBlock (environments.len() == 0).
        var fns = [];
        for (var m = 0; m < 2; m++) {
            fns.push(function rec(x) {
                if (x <= 0) return CONST_FACTOR;
                return x + rec(x - 1);
            });
        }
        var sameCode = 0;
        for (var m = 0; m < 80; m++) {
            sameCode += fns[0](8);
        }
        sameCode += fns[1](8);

        // 5. Poison realm global environment via eval, then call lean_self_entry again.
        eval("var INJECTED_GLOBAL = 7;");
        var afterEval = walk1(head) + walk2(head, head) + INJECTED_GLOBAL;

        [r1, r2, r0, GLOBAL_ACC, afterProto, afterWiden, afterConstMut, sameCode, afterEval].join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 4 && stats.entries >= 100, "{stats:?}");
}

#[test]
fn active_borrow_gates_optimizing_jit_entry_and_reentry() {
    use crate::object::builtins::JsFunction;

    fn setup() -> (Context, crate::JsObject, JsFunction, JsFunction, JsFunction) {
        let mut ctx = Context::builder().jit(true).build().expect("jit context");
        let tier = Tier::new(8, true).expect("host optimizer");
        ctx.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
            .expect("baseline");
        ctx.set_jit_thresholds(JitThresholds {
            function_entries: 1,
            loop_backedges: 1,
        });
        ctx.eval(Source::from_bytes(
            r#"
            var target = { x: 10, y: 20 };
            function readTarget(o) { return o.x + o.y; }
            function writeTarget(o, v) { o.x = v; return o.x; }
            function loopRead(o) {
                let s = 0;
                for (let i = 0; i < 64; i++) s += o.x;
                return s;
            }
            for (let i = 0; i < 64; i++) {
                readTarget(target);
                writeTarget(target, 10);
                loopRead(target);
            }
            "#,
        ))
        .expect("warmup");
        let target = ctx
            .global_object()
            .get(js_string!("target"), &mut ctx)
            .expect("target")
            .as_object()
            .expect("object");
        let read_fn = JsFunction::from_object(
            ctx.global_object()
                .get(js_string!("readTarget"), &mut ctx)
                .expect("readTarget")
                .as_object()
                .expect("fn"),
        )
        .expect("JsFunction");
        let write_fn = JsFunction::from_object(
            ctx.global_object()
                .get(js_string!("writeTarget"), &mut ctx)
                .expect("writeTarget")
                .as_object()
                .expect("fn"),
        )
        .expect("JsFunction");
        let loop_fn = JsFunction::from_object(
            ctx.global_object()
                .get(js_string!("loopRead"), &mut ctx)
                .expect("loopRead")
                .as_object()
                .expect("fn"),
        )
        .expect("JsFunction");
        (ctx, target, read_fn, write_fn, loop_fn)
    }

    // 1. Holding a shared borrow prevents JIT entry, allows interpreter reads safely,
    //    and re-enables optimizing JIT once the borrow drops.
    {
        let (mut ctx, target, read_fn, write_fn, loop_fn) = setup();
        {
            let _shared = target.borrow();
            assert!(boa_gc::jit::has_active_borrows());
            let val = read_fn
                .call(&JsValue::undefined(), &[target.clone().into()], &mut ctx)
                .expect("shared read");
            assert_eq!(val.as_i32(), Some(30));
            let loop_val = loop_fn
                .call(&JsValue::undefined(), &[target.clone().into()], &mut ctx)
                .expect("shared loop read");
            assert_eq!(loop_val.as_i32(), Some(640));
        }
        assert!(!boa_gc::jit::has_active_borrows());

        let after = write_fn
            .call(
                &JsValue::undefined(),
                &[target.clone().into(), JsValue::from(42)],
                &mut ctx,
            )
            .expect("write after drop");
        assert_eq!(after.as_i32(), Some(42));
    }

    // 2. Writing to an actively shared-borrowed object panics cleanly via GcRefCell.
    {
        let (mut ctx, target, _, write_fn, _) = setup();
        let _shared = target.borrow();
        let write_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(write_fn.call(
                &JsValue::undefined(),
                &[target.clone().into(), JsValue::from(99)],
                &mut ctx,
            ));
        }));
        assert!(
            write_panic.is_err(),
            "writing to an actively borrowed object must panic via GcRefCell, not bypass borrow checks in JIT"
        );
    }
    assert!(!boa_gc::jit::has_active_borrows());

    // 3. Reading a mutably borrowed object panics cleanly via GcRefCell.
    {
        let (mut ctx, target, read_fn, _, _) = setup();
        let _mut_guard = target.borrow_mut();
        let read_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(read_fn.call(&JsValue::undefined(), &[target.clone().into()], &mut ctx));
        }));
        assert!(
            read_panic.is_err(),
            "reading a mutably borrowed object must panic via GcRefCell, not bypass borrow checks in JIT"
        );
    }
    assert!(!boa_gc::jit::has_active_borrows());
}

#[test]
fn leaked_borrow_in_native_call_forces_boundary_deopt() {
    // Run on a dedicated thread because this test intentionally leaks a `GcRef`
    // via `std::mem::forget` to verify that `call_boundary` detects `has_active_borrows()`
    // and deopts cleanly to the interpreter instead of resuming optimized JIT code.
    let handle = std::thread::spawn(|| {
        use crate::NativeFunction;

        let mut ctx = Context::builder().jit(true).build().expect("jit context");
        let tier = Tier::new(8, true).expect("host optimizer");
        ctx.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
            .expect("baseline");
        ctx.set_jit_thresholds(JitThresholds {
            function_entries: 16,
            loop_backedges: 16,
        });
        let leak_fn = NativeFunction::from_fn_ptr(|_this, args, _ctx| {
            let obj = args[0].as_object().expect("obj");
            if args[1].as_boolean().unwrap_or(false) {
                std::mem::forget(obj.borrow());
            }
            Ok(JsValue::from(1))
        });
        ctx.register_global_builtin_callable(js_string!("maybeLeakBorrow"), 2, leak_fn)
            .expect("register");

        ctx.eval(Source::from_bytes(
            r#"
            var box = { v: 7 };
            function stepRead(o, leak) {
                const a = o.v;
                maybeLeakBorrow(o, leak);
                return a + o.v;
            }
            function drive(o, leak) {
                try { return stepRead(o, leak); } finally {}
            }
            for (let i = 0; i < 64; i++) {
                if (drive(box, false) !== 14) throw new Error("warmup mismatch");
            }
            "#,
        ))
        .expect("warmup");
        let stats_before = ctx.jit_stats().expect("stats").optimizing;
        assert!(
            stats_before.compiled > 0 && stats_before.materialized_calls > 0,
            "stepRead must execute in optimizing JIT with call_boundary before leak check: {stats_before:?}"
        );

        // 1. Leaking a shared borrow inside `maybeLeakBorrow` must force `call_boundary` to
        //    deopt cleanly (`BoundaryStatus::Resume`), incrementing `exits` while still
        //    returning the right value from the interpreter continuation.
        let val = ctx
            .eval(Source::from_bytes("drive(box, true)"))
            .expect("shared borrow deopt read");
        assert_eq!(val.as_i32(), Some(14));
        assert!(boa_gc::jit::has_active_borrows());
        let stats_after = ctx.jit_stats().expect("stats").optimizing;
        assert_eq!(
            stats_after.entries,
            stats_before.entries + 1,
            "drive(box, true) must enter optimizing JIT: before={stats_before:?} after={stats_after:?}"
        );
        assert_eq!(
            stats_after.own_layout_loads,
            stats_before.own_layout_loads + 1,
            "only the pre-call `o.v` load may execute in optimizing JIT; post-call `o.v` must run in the interpreter after call_boundary deopt: before={stats_before:?} after={stats_after:?}"
        );
        assert_eq!(
            stats_after.materialized_calls, stats_before.materialized_calls,
            "call_boundary must take the BoundaryStatus::Resume early deopt when a native call leaks an active borrow: before={stats_before:?} after={stats_after:?}"
        );

        // 2. Subsequent write to `box` must run in the interpreter (gated by
        //    `has_active_borrows()`) and panic cleanly via GcRefCell.
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(ctx.eval(Source::from_bytes("box.v = 99")));
        }));
        assert!(
            panic_res.is_err(),
            "writing to an object with a leaked shared borrow must panic via GcRefCell"
        );
    });
    handle.join().expect("dedicated thread");
}

#[test]
fn finalize_leaking_borrow_during_jit_gc_panics_cleanly() {
    // Run on a dedicated thread because this test intentionally leaks a `GcRef` inside
    // `Finalize::finalize` during a GC triggered inside an active JIT borrow scope.
    let handle = std::thread::spawn(|| {
        use boa_gc::{Finalize, Gc, GcRefCell, Trace};

        thread_local! {
            static TARGET_CELL: std::cell::RefCell<Option<Gc<GcRefCell<u32>>>> =
                const { std::cell::RefCell::new(None) };
        }

        #[derive(Trace)]
        struct EvilFinalizer;

        impl Finalize for EvilFinalizer {
            fn finalize(&self) {
                TARGET_CELL.with(|slot| {
                    if let Some(cell) = slot.borrow().as_ref() {
                        std::mem::forget(cell.borrow());
                    }
                });
            }
        }

        let live = Gc::new(GcRefCell::new(123_u32));
        TARGET_CELL.with(|slot| *slot.borrow_mut() = Some(live.clone()));

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _scope = boa_gc::jit::enter_borrow_scope();
            drop(Gc::new(EvilFinalizer));
            boa_gc::force_collect();
        }));
        assert!(
            res.is_err(),
            "GC finalizer leaking a GcRefCell borrow while inside an active JIT borrow scope must panic cleanly"
        );
    });
    handle.join().expect("dedicated thread");
}

#[test]
fn slot_rep_object_or_null_refinement_and_widening() {
    const SOURCE: &str = r#"
        function Cell(val, next) {
            this.val = val;
            this.next = next;
        }

        function sumStrictNotNull(head) {
            var s = 0;
            var cur = head;
            while (cur !== null) {
                s += cur.val;
                cur = cur.next;
            }
            return s;
        }

        function sumLooseAndTruthy(head) {
            var s = 0;
            var cur = head;
            while (cur != null) {
                if (cur) {
                    s += cur.val;
                }
                if (!cur.next) {
                    s += 100;
                }
                var alt = cur.next ?? head;
                s += (alt === cur.next) ? 1 : 2;
                cur = cur.next;
            }
            return s;
        }

        function swapNext(node, replacement) {
            var prev = node.next;
            node.next = replacement;
            return prev === null ? 0 : (prev === replacement ? 1 : 2);
        }

        function inspectWidened(node) {
            var n = node.next;
            var r = 0;
            if (n) r += 1;
            if (!n) r += 2;
            if (n === null) r += 4;
            if (n !== null) r += 8;
            if (n == null) r += 16;
            if (n != null) r += 32;
            var c = n ?? "fallback";
            if (c === "fallback") r += 64;
            return r;
        }

        // Warm up with ObjectOrNull next slots and mixed Any val slots (tests per-slot bounds).
        var tail = new Cell(1, null);
        var mid = new Cell(2, tail);
        var head = new Cell(3, mid);
        var mixed = new Cell("str", tail);

        var acc = 0;
        for (var i = 0; i < 80; i++) {
            acc += sumStrictNotNull(head);
            acc += sumLooseAndTruthy(head);
            acc += swapNext(mid, tail);
            acc += swapNext(tail, null);
            acc += inspectWidened(head);
            acc += inspectWidened(tail);
            if (mixed.next !== null) acc += mixed.next.val;
        }

        // 1. Widen `Cell.next` from ObjectOrNull -> Any via `undefined` in constructor.
        var undefCell = new Cell(4, undefined);
        acc += inspectWidened(undefCell);
        acc += inspectWidened(tail);
        acc += inspectWidened(head);

        // 2. Store string, integer, and boolean into widened `next` slot.
        swapNext(mid, "abc");
        acc += inspectWidened(mid);
        swapNext(mid, "");
        acc += inspectWidened(mid);
        swapNext(mid, 0);
        acc += inspectWidened(mid);
        swapNext(mid, 7);
        acc += inspectWidened(mid);
        swapNext(mid, false);
        acc += inspectWidened(mid);
        swapNext(mid, tail);
        acc += sumStrictNotNull(head);
        acc += sumLooseAndTruthy(head);

        // 3. Object literal with mixed (Any, ObjectOrNull) slots widening on slot 1.
        function makePair(a, b) {
            return { car: a, cdr: b };
        }
        var pAcc = 0;
        for (var j = 0; j < 80; j++) {
            var p = makePair(j & 1 ? "k" : j, j & 1 ? tail : null);
            pAcc += p.cdr ? p.cdr.val : 5;
        }
        var dotted = makePair(1, "atom");
        pAcc += dotted.cdr === "atom" ? 1000 : 0;
        var dottedUndef = makePair(2, undefined);
        pAcc += (dottedUndef.cdr === null ? 1 : 0) + (dottedUndef.cdr == null ? 10 : 0);

        String(acc + pAcc);
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interpreter eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();

    let stats = differential(SOURCE, &expected);
    assert!(
        stats.compiled > 0 && stats.entries > 0,
        "expected optimizing JIT execution: {stats:?}"
    );
}

#[test]
fn preemption_invalidates_previously_compiled_non_preempting_artifacts() {
    let mut ctx = Context::builder().jit(true).build().expect("JIT context");
    let tier = Tier::new(4, true).expect("host optimizer");
    ctx.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    ctx.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    ctx.eval(Source::from_bytes(
        r#"
        function step(x) { return (x + 1) | 0; }
        function work(n) {
            let s = 0;
            for (let i = 0; i < n; ++i) {
                s = (s + step(i)) | 0;
            }
            return s;
        }
        function drive(n) {
            return work(n);
        }
        let acc = 0;
        for (let t = 0; t < 64; ++t) {
            acc = (acc + drive(32)) | 0;
        }
        acc;
        "#,
    ))
    .expect("warm non-preempting run");

    let before = ctx.jit_stats().expect("stats").optimizing;
    assert!(before.compiled >= 1 && before.entries >= 16, "{before:?}");

    // Installing an interrupt handle after compilation must invalidate
    // non-preempting artifacts and recompile with preemption checks.
    let interrupt = ctx.interrupt_handle();
    interrupt.interrupt();
    ctx.preemption_countdown = 16;
    let err = ctx
        .eval(Source::from_bytes("drive(1000000)"))
        .expect_err("interrupted loop must preempt");
    assert!(err.to_string().contains("Interrupt"), "{err}");
    let after = ctx.jit_stats().expect("stats").optimizing;
    assert!(
        after.compiled > before.compiled,
        "expected recompilation with preemption checks: {before:?} -> {after:?}"
    );
}

#[test]
fn host_callback_installing_interrupt_exits_non_preempting_boundary_caller() {
    use crate::native_function::NativeFunction;
    use crate::property::Attribute;

    let mut ctx = Context::builder().jit(true).build().expect("JIT context");
    let tier = Tier::new(4, true).expect("host optimizer");
    ctx.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    ctx.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let arm_fn = NativeFunction::from_fn_ptr(|_, args, context| {
        if args.first().is_some_and(JsValue::to_boolean) {
            let handle = context.interrupt_handle();
            handle.interrupt();
        }
        Ok(JsValue::undefined())
    });
    ctx.register_global_property(
        js_string!("armInterrupt"),
        arm_fn.to_js_function(ctx.realm()),
        Attribute::all(),
    )
    .expect("register armInterrupt");

    ctx.eval(Source::from_bytes(
        r#"
        function run(arm, limit) {
            armInterrupt(arm);
            let s = 0;
            for (let i = 0; i < limit; ++i) {
                s = (s + i) | 0;
            }
            return s;
        }
        let warm = 0;
        for (let t = 0; t < 128; ++t) {
            warm = (warm + run(false, 16)) | 0;
        }
        warm;
        "#,
    ))
    .expect("warm boundary caller");

    let before = ctx.jit_stats().expect("stats").optimizing;
    assert!(
        before.compiled >= 1 && before.entries >= 16 && before.materialized_calls >= 16,
        "{before:?}"
    );

    let err = ctx
        .eval(Source::from_bytes("run(true, 100000000)"))
        .expect_err("mid-execution interrupt from host callback must preempt");
    assert!(err.to_string().contains("Interrupt"), "{err}");
}

#[test]
fn optimizing_jit_compiles_private_fields_methods_and_in_private() {
    let source = r#"
        class Base {
            #baseVal = 10;
            #tag = "base";
            #child = null;
            static #staticCount = 0;

            constructor(n) {
                this.#baseVal = n;
                this.#child = { v: n * 2 };
                Base.#staticCount = Base.#staticCount + 1;
            }

            #double(x) {
                return x + x;
            }

            get #computed() {
                return this.#baseVal + 100;
            }

            set #computed(v) {
                this.#baseVal = v - 100;
            }

            step(delta) {
                const prev = this.#baseVal;
                this.#baseVal = prev + delta;
                this.#tag = "v" + this.#baseVal;
                const oldChild = this.#child;
                this.#child = { v: oldChild.v + delta };
                return this.#double(this.#baseVal) + oldChild.v + this.#tag.length;
            }

            check(other) {
                return (#baseVal in other) && (#double in other) && (#computed in other);
            }

            hasOnly(other) {
                return #baseVal in other;
            }

            readAccessor() {
                return this.#computed;
            }

            writeAccessor(v) {
                this.#computed = v;
                return this.#baseVal;
            }

            static readStatic() {
                return Base.#staticCount;
            }
        }

        class Sub extends Base {
            #subVal = 5;
            constructor(n) {
                super(n);
                this.#subVal = n + 3;
            }
            bump(d) {
                this.#subVal = this.#subVal + d;
                return this.step(d) + this.#subVal;
            }
            inBoth(x) {
                return (#subVal in x) ? 1 : 0;
            }
        }

        function makeFactoryClass(init) {
            return class {
                #x = init;
                getX() { return this.#x; }
                setX(v) { this.#x = v; }
                hasX(o) { return #x in o; }
            };
        }

        const a = new Base(1);
        const b = new Sub(2);
        const frozen = Object.freeze(new Base(7));
        const plain = {};
        const proxy = new Proxy(a, {});

        let sum = 0;
        for (let i = 0; i < 200; i++) {
            sum += a.step(1);
            sum += b.bump(1);
            sum += frozen.step(1);
            if (!a.check(a) || !a.check(b) || !a.check(frozen)) throw new Error("check true failed");
            if (a.check(plain) || a.check(proxy)) throw new Error("check false failed");
            if (a.hasOnly(plain) || a.hasOnly(proxy)) throw new Error("hasOnly false failed");
            if (b.inBoth(b) !== 1 || b.inBoth(a) !== 0) throw new Error("inBoth failed");
        }

        // Private getters & setters (deopt gracefully and match interpreter)
        const beforeAcc = a.readAccessor();
        const afterAcc = a.writeAccessor(500);
        const afterAccRead = a.readAccessor();

        // Missing private field and non-object `in` must still throw TypeError
        let missingGetThrew = false;
        try { a.step.call(plain, 1); } catch (e) { missingGetThrew = e instanceof TypeError; }
        let nonObjInThrew = false;
        try { a.hasOnly(42); } catch (e) { nonObjInThrew = e instanceof TypeError; }

        // Factory classes with separate private environments sharing one CodeBlock
        const F1 = makeFactoryClass(11);
        const F2 = makeFactoryClass(22);
        const f1 = new F1();
        const f2 = new F2();
        let factorySum = 0;
        for (let i = 0; i < 64; i++) {
            f1.setX(f1.getX() + 1);
            f2.setX(f2.getX() + 2);
            factorySum += f1.getX() + f2.getX();
            if (!f1.hasX(f1) || f1.hasX(f2) || !f2.hasX(f2) || f2.hasX(f1)) {
                throw new Error("factory private isolation failed");
            }
        }

        [
            sum,
            beforeAcc,
            afterAcc,
            afterAccRead,
            Base.readStatic(),
            missingGetThrew,
            nonObjInThrew,
            factorySum,
        ].join(",");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp string")
        .to_std_string_escaped();

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit
        .eval(Source::from_bytes(source))
        .expect("jit eval")
        .to_string(&mut jit)
        .expect("jit string")
        .to_std_string_escaped();

    assert_eq!(
        actual, expected,
        "JIT private-field execution must match interpreter"
    );

    let stats = jit.jit_stats().expect("stats").optimizing;
    assert!(
        stats.compiled >= 3 && stats.entries >= 200,
        "methods using private fields/methods/in must compile in optimizing JIT: {stats:?}"
    );
}

#[test]
fn private_hot_cache_gc_churn_and_polymorphic_slot_hints() {
    let source = r#"
        class Node {
            #id = 0;
            #payload = null;
            #label = "";
            constructor(id, payload) {
                this.#id = id;
                this.#payload = payload;
                this.#label = "n" + id;
            }
            touch(k) {
                const prev = this.#payload;
                this.#payload = { n: prev.n + k };
                this.#id = this.#id + k;
                return this.#id + this.#payload.n + this.#label.length;
            }
        }

        let total = 0;
        for (let i = 0; i < 400; i++) {
            const node = new Node(i, { n: i });
            total += node.touch(1);
            total += node.touch(2);
        }
        total;
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn shape_preserving_call_and_indexed_write_precise_clobber() {
    let source = r#"
        function Boxed(v) {
            this.v = v;
            this.arr = [1, 2];
        }
        Boxed.prototype.work = function() {
            return this.v + 1;
        };
        Boxed.prototype.bump = function(x) {
            this.v = x;
            this.arr.push(x);
            this.arr[0] = x;
            this.arr.pop();
            return this.v;
        };
        function overwriteWork(target, fn) {
            target.work = fn;
        }
        function addShadowingWork(target, fn) {
            target.work = fn;
        }
        function run(b, n, mutateAt, shadowAt) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                sum += b.work();
                b.bump(i);
                sum += b.work();
                if (i === mutateAt) {
                    overwriteWork(Boxed.prototype, function() {
                        return this.v + 100;
                    });
                }
                if (i === shadowAt) {
                    addShadowingWork(b, function() {
                        return this.v + 1000;
                    });
                }
            }
            return sum;
        }

        const b1 = new Boxed(1);
        let total = run(b1, 80, -1, -1);
        const b2 = new Boxed(2);
        total += run(b2, 80, 40, -1);
        const b3 = new Boxed(3);
        total += run(b3, 80, -1, 50);

        // Ensure indexed/push mutation of an array prototype invalidates cached `length`.
        const protoArr = [10, 20];
        const child = Object.create(protoArr);
        function readInheritedLength(o, p, growAt) {
            let acc = 0;
            for (let i = 0; i < 60; i++) {
                acc += o.length;
                if (i === growAt) {
                    p.push(i);
                }
                acc += o.length;
            }
            return acc;
        }
        total += readInheritedLength(child, protoArr, 30);
        total;
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn slack_capacity_virtual_ctor_and_inline_array_push_pop() {
    let source = r#"
        function SlackNode(k, v) {
            this.k = k;
            this.v = v;
        }
        SlackNode.prototype.left = null;
        SlackNode.prototype.right = null;

        function buildAndSum(n, useSym) {
            const stack = [];
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const payload = useSym ? Symbol("s") : (i % 3 === 0 ? "k" + i : { x: i });
                const node = new SlackNode(i, payload);
                if (i > 0) {
                    const prev = stack.pop();
                    node.left = prev;
                    node.right = new SlackNode(i + 1, i * 2);
                }
                stack.push(node);
                acc += stack.length + node.k;
                if (typeof node.v === "string") {
                    acc += node.v.length;
                } else if (typeof node.v === "object" && node.v !== null) {
                    acc += node.v.x;
                }
            }
            while (stack.length > 0) {
                const top = stack.pop();
                acc += top.k + (top.right ? top.right.v : 0);
            }
            return acc;
        }

        // Exercise non-default array shape and array-like fallback on push/pop/length.
        function mixedPushPop(arr, v) {
            const before = arr.length;
            arr.push(v);
            const mid = arr.length;
            const popped = arr.pop();
            return before + mid + arr.length + popped;
        }

        let total = buildAndSum(120, false);
        total += buildAndSum(20, true);
        const plain = [1, 2];
        const custom = [3, 4];
        custom.extra = 99;
        const arrayLike = { 0: 7, length: 1, push: Array.prototype.push, pop: Array.prototype.pop };
        for (let i = 0; i < 40; i++) {
            total += mixedPushPop(plain, i);
            total += mixedPushPop(custom, i);
            total += mixedPushPop(arrayLike, i);
        }
        total;
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn instanceof_branch_fusion_refinement_and_speculative_dense_index() {
    let source = r#"
        function Pair(car, cdr) {
            this.car = car;
            this.cdr = cdr;
        }
        function Other(v) {
            this.v = v;
        }

        function walkNegated(x) {
            let acc = 0;
            let cur = x;
            while (true) {
                if (!(cur instanceof Pair)) {
                    break;
                }
                acc += cur.car;
                cur = cur.cdr;
            }
            return acc;
        }

        function checkShortCircuit(x) {
            const flag = (x instanceof Pair) && (x.car > 0);
            const neg = !(x instanceof Pair) ? -1 : x.car * 2;
            return (flag ? 10 : 0) + neg;
        }

        function checkCustomHasInstance(x, ctor) {
            if (!(x instanceof ctor)) {
                return -7;
            }
            return typeof x === "number" ? x + 100 : x.car;
        }

        function sumElem(arr, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const v = arr[i];
                acc += typeof v === "object" && v !== null ? v.car : (v === undefined ? 0 : 1);
            }
            return acc;
        }
        function sumI32(arr, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                acc += arr[i];
            }
            return acc;
        }
        function sumF64(arr, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                acc += arr[i];
            }
            return acc;
        }

        let chain = null;
        for (let i = 1; i <= 10; i++) {
            chain = new Pair(i, chain);
        }
        const other = new Other(3);
        const uniquePair = new Pair(9, null);
        uniquePair.tmp = 1;
        delete uniquePair.tmp;

        let trapCount = 0;
        const proxyHit = new Proxy(new Pair(11, null), {
            getPrototypeOf(target) {
                trapCount++;
                return Object.getPrototypeOf(target);
            },
        });
        const proxyMiss = new Proxy({ car: 99 }, {
            getPrototypeOf() {
                trapCount++;
                return Other.prototype;
            },
        });

        let total = 0;
        for (let i = 0; i < 40; i++) {
            total += walkNegated(chain);
            total += walkNegated(other);
            total += walkNegated(null);
            total += walkNegated(42);
            total += checkShortCircuit(chain);
            total += checkShortCircuit(other);
            total += checkShortCircuit("str");
            total += checkShortCircuit(uniquePair);
        }
        total += walkNegated(proxyHit);
        total += walkNegated(proxyMiss);
        total += checkShortCircuit(proxyHit);
        total += checkShortCircuit(proxyMiss);

        // Warm custom @@hasInstance check on Pair, then pass a constructor that
        // returns true for a primitive receiver.
        const customCtor = { [Symbol.hasInstance](v) { return typeof v === "number"; } };
        for (let i = 0; i < 20; i++) {
            total += checkCustomHasInstance(chain, Pair);
            total += checkCustomHasInstance(other, Pair);
        }
        total += checkCustomHasInstance(5, customCtor);
        total += checkCustomHasInstance(other, customCtor);

        // Exercise DenseElement, DenseReadOnlyElement, DenseI32, DenseF64, and holey fallback.
        const elemArr = [new Pair(1, null), new Pair(2, null), "x", null];
        const roElemArr = Object.freeze([new Pair(3, null), new Pair(4, null), "y"]);
        const i32Arr = [10, 20, 30, 40];
        const f64Arr = [1.5, 2.5, 3.5, 4.5];
        const holeyArr = [new Pair(5, null), , new Pair(6, null)];
        for (let i = 0; i < 40; i++) {
            total += sumElem(elemArr, elemArr.length);
            total += sumElem(roElemArr, roElemArr.length);
            total += sumI32(i32Arr, i32Arr.length);
            total += sumF64(f64Arr, f64Arr.length);
        }
        total += sumElem(holeyArr, holeyArr.length);

        total + ":" + trapCount;
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn slot_rep_bool_and_stable_slot_shape_soundness() {
    let source = r#"
        // 1. SlotRep::Bool and widening Bool -> NonOwning -> Any
        function FlagBox(flag, n) {
            this.flag = flag;
            this.n = n;
        }
        function readFlag(b) {
            return b.flag ? b.n + 1 : b.n - 1;
        }
        function writeFlag(b, v) {
            b.flag = v;
            return b.flag;
        }
        const fb1 = new FlagBox(true, 10);
        const fb2 = new FlagBox(false, 20);
        let out = [];
        for (let i = 0; i < 60; i++) {
            writeFlag(fb1, (i & 1) === 0);
            out.push(readFlag(fb1) + readFlag(fb2));
        }
        // Widen Bool -> NonOwning (int32, null, undefined)
        writeFlag(fb1, 0);
        out.push(readFlag(fb1));
        writeFlag(fb1, 1);
        out.push(readFlag(fb1));
        writeFlag(fb1, null);
        out.push(readFlag(fb1));
        // Widen NonOwning -> Any (string)
        writeFlag(fb1, "truthy");
        out.push(readFlag(fb1));

        // 2. Monomorphic stable SlotShape + mixed inline/out-of-line 6-field objects
        function SixField(a, b, c, d, e, f) {
            this.a = a;
            this.b = b;
            this.c = c;
            this.d = d;
            this.e = e;
            this.f = f;
        }
        SixField.prototype.sum = function() {
            return this.a + this.b + this.c + this.d + this.e + this.f;
        };
        function Holder(child, items) {
            this.child = child;
            this.items = items;
        }
        Holder.prototype.total = function() {
            let s = this.child.sum() + this.child.f;
            const arr = this.items;
            for (let i = 0; i < arr.length; i++) s += arr[i];
            return s;
        };
        const sfFirst = new SixField(1, 2, 3, 4, 5, 6);   // out-of-line (overflows initial 4)
        const sfSecond = new SixField(2, 3, 4, 5, 6, 7);  // inline (6-slot template)
        const h1 = new Holder(sfFirst, [1, 2, 3]);
        const h2 = new Holder(sfSecond, [4, 5, 6]);
        let acc = 0;
        for (let i = 0; i < 60; i++) {
            acc += (i & 1) === 0 ? h1.total() : h2.total();
        }
        out.push(acc);

        // 3. Stability invalidations on separate dedicated shapes:
        // 3a. Property addition
        function AddTarget(v) { this.v = v; }
        function AddWrap(t) { this.t = t; }
        function readAddWrap(w) { return w.t.v; }
        const aw = new AddWrap(new AddTarget(10));
        for (let i = 0; i < 40; i++) readAddWrap(aw);
        aw.t.extra = 99;
        out.push(readAddWrap(aw), aw.t.extra);

        // 3b. Property deletion
        function DelTarget(v) { this.v = v; }
        function DelWrap(t) { this.t = t; }
        function readDelWrap(w) { return w.t.v; }
        const dw = new DelWrap(new DelTarget(20));
        for (let i = 0; i < 40; i++) readDelWrap(dw);
        delete dw.t.v;
        out.push(String(readDelWrap(dw)));

        // 3c. Object.defineProperty accessor
        function AccTarget(v) { this.v = v; }
        function AccWrap(t) { this.t = t; }
        function readAccWrap(w) { return w.t.v; }
        const accW = new AccWrap(new AccTarget(30));
        for (let i = 0; i < 40; i++) readAccWrap(accW);
        let getterHits = 0;
        Object.defineProperty(accW.t, "v", { get() { getterHits++; return 333; } });
        out.push(readAccWrap(accW), getterHits);

        // 3d. Object.setPrototypeOf
        function ProtoTarget(v) { this.v = v; }
        ProtoTarget.prototype.m = function() { return this.v + 1; };
        function ProtoWrap(t) { this.t = t; }
        function callProtoWrap(w) { return w.t.m(); }
        const pw = new ProtoWrap(new ProtoTarget(40));
        for (let i = 0; i < 40; i++) callProtoWrap(pw);
        Object.setPrototypeOf(pw.t, { m() { return this.v + 100; } });
        out.push(callProtoWrap(pw));

        // 3e. Object.freeze (read-only slot)
        function FreezeTarget(v) { this.v = v; }
        function FreezeWrap(t) { this.t = t; }
        function writeFreezeWrap(w, x) { w.t.v = x; return w.t.v; }
        const fw = new FreezeWrap(new FreezeTarget(50));
        for (let i = 0; i < 40; i++) writeFreezeWrap(fw, 50 + i);
        Object.freeze(fw.t);
        out.push(writeFreezeWrap(fw, 999));

        // 4. SlotShape widening via JIT store, object literal, constructor, and Proxy
        function WideTarget(v) { this.v = v; }
        function WideHolder(t) { this.t = t; }
        function readWide(h) { return h.t.v; }
        function setWide(h, t) { h.t = t; }
        const wh = new WideHolder(new WideTarget(7));
        for (let i = 0; i < 40; i++) readWide(wh);
        setWide(wh, new Proxy({ v: 70 }, { get(t, k) { return k === "v" ? 77 : t[k]; } }));
        out.push(readWide(wh));
        const wh2 = new WideHolder({ v: 88, extra: 1 });
        out.push(readWide(wh2));

        // Object literal with 2 monomorphic object slots that then widens
        function makeLit(a, b) { return { a, b }; }
        function readLit(o) { return o.a.v + o.b.v; }
        const wt1 = new WideTarget(3);
        const wt2 = new WideTarget(4);
        let litSum = 0;
        for (let i = 0; i < 40; i++) {
            const o = makeLit(wt1, wt2);
            litSum += readLit(o);
        }
        const oWide = makeLit(wt1, { v: 100, other: 1 });
        out.push(litSum, readLit(oWide));

        // 5. Self-referential object store (must not trigger BorrowError)
        function SelfNode(v) {
            this.v = v;
            this.self = this;
        }
        function readSelf(n) { return n.self.v; }
        const sn = new SelfNode(123);
        for (let i = 0; i < 40; i++) readSelf(sn);
        sn.self = sn;
        out.push(readSelf(sn));

        // 6. Array stability invalidation after monomorphic Array SlotShape
        function ArrWrap(arr) { this.arr = arr; }
        function pushLen(w, x) { w.arr.push(x); return w.arr.length; }
        const arw = new ArrWrap([1, 2]);
        for (let i = 0; i < 40; i++) pushLen(arw, i);
        arw.arr.custom = "mutated";
        out.push(pushLen(arw, 999), arw.arr.custom);

        // 7. Cold-IC ObjectShape load and store + non-writable/accessor invalidation
        function ColdCell(v) { this.v = v; }
        function ColdPair(a, b) { this.a = a; this.b = b; }
        function coldReadWrite(p, flag, next) {
            if (flag) {
                p.a.v = next;
                return p.a.v;
            }
            p.b.v = next + 1;
            return p.b.v;
        }
        const cp = new ColdPair(new ColdCell(1), new ColdCell(2));
        for (let i = 0; i < 40; i++) coldReadWrite(cp, true, i);
        out.push(coldReadWrite(cp, false, 50), cp.b.v);
        Object.defineProperty(cp.b, "v", { value: 77, writable: false });
        out.push(coldReadWrite(cp, false, 99), cp.b.v);

        // 8. KnownArray::Static loop hoisting on ObjectShape(Array) field + sparse transition
        function HoistWrap(elms) { this.elms = elms; }
        function sumHoisted(w) {
            let s = 0;
            for (let i = 0; i < w.elms.length; i++) {
                s += w.elms[i].v;
            }
            return s;
        }
        const hw = new HoistWrap([new ColdCell(10), new ColdCell(20), new ColdCell(30)]);
        for (let i = 0; i < 40; i++) sumHoisted(hw);
        out.push(sumHoisted(hw));
        Object.defineProperty(hw.elms, 1, { get() { return { v: 200 }; } });
        out.push(sumHoisted(hw));

        out.join(",");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn indexed_arith_fusion_dead_const_unboxing_and_exact_index_soundness() {
    let source = r#"
        const out = [];

        // 1. Dead var-hoisted loop counter unboxing + live-undefined control
        function varHoistedSum(arr) {
            var i;
            var s = 0;
            for (i = 0; i < arr.length; i++) {
                s += arr[i];
            }
            return s + i;
        }
        function liveUndefinedVar(flag) {
            var x;
            if (flag) {
                x = 7;
            }
            return x === undefined ? -1 : x;
        }
        const a1 = [1, 2, 3, 4, 5, 6];
        for (let t = 0; t < 40; t++) {
            varHoistedSum(a1);
            liveUndefinedVar(t % 2 === 0);
        }
        out.push(varHoistedSum(a1), liveUndefinedVar(true), liveUndefinedVar(false));

        // 2. exact_index must reject -0.0 so value_knowledge.int32 never conflates -0.0 with +0
        function indexThenNegZeroCheck(arr, idx) {
            var v = arr[idx];
            var inv = 1 / idx;
            var isNegZero = Object.is(idx, -0);
            var plus = idx + 1;
            var lt = idx < 1 ? 10 : 20;
            return v + ":" + inv + ":" + isNegZero + ":" + plus + ":" + lt;
        }
        const a2 = [100, 200, 300];
        for (let t = 0; t < 40; t++) {
            indexThenNegZeroCheck(a2, t % 3);
        }
        out.push(
            indexThenNegZeroCheck(a2, 0),
            indexThenNegZeroCheck(a2, -0.0),
            indexThenNegZeroCheck(a2, 1.0),
            indexThenNegZeroCheck(a2, 2),
        );

        // 3. Fused arr[a + b] / arr[a - b] load & store: normal, float sum, string concat, i32 overflow
        function fusedLoadAdd(arr, a, b) {
            return arr[a + b];
        }
        function fusedLoadSub(arr, a, b) {
            return arr[a - b];
        }
        function fusedStoreAdd(arr, a, b, v) {
            arr[a + b] = v;
            return arr[a + b];
        }
        function fusedLoop(arr) {
            var k;
            var acc = 0;
            for (k = 0; k < arr.length - 5; k++) {
                var v = arr[k + 5];
                arr[k + 5] = v + 1;
                acc += arr[k + 5] - arr[k];
            }
            return acc;
        }
        const a3 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        a3[2147483648] = 9999;
        for (let t = 0; t < 40; t++) {
            fusedLoadAdd(a3, 1, 2);
            fusedLoadSub(a3, 5, 2);
            fusedStoreAdd(a3, 1, 1, t);
            fusedLoop([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        }
        out.push(
            fusedLoadAdd(a3, 1, 2),
            fusedLoadAdd(a3, 1.5, 0.5),
            fusedLoadAdd(a3, "1", 2),
            fusedLoadAdd(a3, 2147483647, 1),
            fusedLoadSub(a3, 10, 3),
            fusedLoadSub(a3, 3.5, 0.5),
            fusedLoadSub(a3, -2147483648, 1),
            fusedStoreAdd(a3, 1, 2, 42),
            fusedStoreAdd(a3, 1.5, 0.5, 77),
            fusedStoreAdd(a3, "1", 2, 88),
            a3[2],
            a3[12],
            fusedLoop([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        );

        // Repeat overflow call to ensure IC fallback prevents deopt loops
        let overflowAcc = 0;
        for (let t = 0; t < 20; t++) {
            overflowAcc += fusedLoadAdd(a3, 2147483647, 1);
        }
        out.push(overflowAcc);

        // 4. Sparse / getter transition on fused load target
        const sparse = [10, 20, 30, 40, 50, 60];
        for (let t = 0; t < 40; t++) {
            fusedLoadAdd(sparse, 0, 5);
        }
        Object.defineProperty(sparse, 5, { get() { return 555; } });
        out.push(fusedLoadAdd(sparse, 0, 5));

        out.join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn self_inlining_and_nested_deferred_literal_deopt_soundness() {
    let source = r#"
        const out = [];

        // 1. Binary tree builder with nested deferred 2-field object literals across depth-0 and depth-1
        function buildTree(depth, tag) {
            if (depth == 0) {
                return {
                    array: [0, 1, 2, 3],
                    string: "leaf:" + tag + ":end",
                };
            }
            return {
                left: buildTree(depth - 1, tag),
                right: buildTree(depth - 1, tag),
            };
        }
        function countLeaves(node) {
            if (node.array) {
                return node.array.length + node.string.length;
            }
            return countLeaves(node.left) + countLeaves(node.right);
        }
        let warmTotal = 0;
        for (let i = 0; i < 40; i++) {
            warmTotal += countLeaves(buildTree(3, i));
        }
        out.push(warmTotal);

        // 2. Deopt inside depth-1's left and right deferred literal evaluations via object toString()
        let sideEffects = 0;
        const weirdTag = {
            toString() {
                sideEffects += 1;
                return "W" + sideEffects;
            },
        };
        const coercedTree = buildTree(3, weirdTag);
        out.push(
            sideEffects,
            coercedTree.left.left.left.string,
            coercedTree.right.right.right.string,
            countLeaves(coercedTree),
        );

        // 3. Throwing mid-way through depth-1's right subtree while depth-0 holds v0 (left)
        let throwCount = 0;
        const boomTag = {
            toString() {
                throwCount += 1;
                if (throwCount === 5) {
                    throw new Error("mid-tree-boom");
                }
                return "B" + throwCount;
            },
        };
        try {
            buildTree(3, boomTag);
            out.push("no-throw");
        } catch (e) {
            out.push(e.message + ":" + throwCount);
        }

        // 4. Non-lean 3-argument self-recursive function hitting recursion limit cleanly
        function sum3(n, a, b) {
            if (n <= 0) return a + b;
            return 1 + sum3(n - 1, a, b);
        }
        let s3 = 0;
        for (let i = 0; i < 40; i++) {
            s3 += sum3(6, 1, 2);
        }
        out.push(s3);
        try {
            sum3(100000, 1, 2);
            out.push("no-overflow");
        } catch (e) {
            out.push(e.name);
        }

        out.join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    interp.runtime_limits_mut().set_recursion_limit(64);
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    jit.runtime_limits_mut().set_recursion_limit(64);
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn method_receiver_shape_specialization_valuetypes_and_invalidation() {
    let source = r#"
        const out = [];

        function Var(v) {
            this.value = v;
            this.mark = 0;
        }
        function Unary(v, sat) {
            this.myOutput = v;
            this.satisfied = sat;
        }
        Unary.prototype.output = function () { return this.myOutput; };
        Unary.prototype.isSatisfied = function () { return this.satisfied; };
        Unary.prototype.checkMark = function (m) { return this.myOutput.mark === m; };

        function Binary(v1, v2, dir) {
            this.v1 = v1;
            this.v2 = v2;
            this.direction = dir;
        }
        Binary.prototype.output = function () {
            return this.direction === 1 ? this.v2 : this.v1;
        };
        Binary.prototype.isSatisfied = function () {
            return this.direction !== 0;
        };
        Binary.prototype.checkMark = function (m) {
            return this.v1.mark === m && this.v2.mark === m;
        };

        function Box(arr) { this.elms = arr; }
        Box.prototype.size = function () { return this.elms.length; };
        Box.prototype.at = function (i) { return this.elms[i]; };

        function runPoly(box, mark) {
            let sum = 0;
            for (let i = 0; i < box.size(); i++) {
                const c = box.at(i);
                if (c.isSatisfied() && c.checkMark(mark)) {
                    const v = c.output();
                    v.value = v.value + 1;
                    sum += v.value;
                }
            }
            return sum;
        }

        const v1 = new Var(10);
        const v2 = new Var(20);
        const u = new Unary(v1, true);
        const b = new Binary(v1, v2, 1);
        const box = new Box([u, b]);

        let warm = 0;
        for (let t = 0; t < 40; t++) {
            warm += runPoly(box, 0);
        }
        out.push(warm, v1.value, v2.value);

        // 1. Mutate slot shape (`myOutput` changes to a different shape) -> must deopt cleanly
        const altVar = { value: 100, mark: 0, extra: 1 };
        u.myOutput = altVar;
        out.push(runPoly(box, 0), altVar.value);

        // 2. Mutate prototype with accessor -> shape stability dependency must invalidate cleanly
        Object.defineProperty(Unary.prototype, "isSatisfied", {
            value: function () { return false; },
            configurable: true,
            writable: true,
        });
        out.push(runPoly(box, 0), altVar.value, v2.value);

        // 3. Receiver shape transition on non-direct method receiver `Box`
        Object.defineProperty(box, "elms", {
            get() { return [b]; },
        });
        out.push(runPoly(box, 0), v2.value);

        out.join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn lean_materialization_1_2any_and_i32_array_concat3_refill_soundness() {
    let source = r#"
        const out = [];

        // 1. 1-field virtual object materialization (`materialize_live_virtual_object_1`):
        //    object -> slot-shape widening -> string -> symbol -> nursery refill.
        function OneBox(v) {
            this.v = v;
        }
        function makeOne(v) {
            return new OneBox(v);
        }
        const shapeA = { a: 1 };
        const shapeB = { a: 1, b: 2 };
        let oneCount = 0;
        for (let i = 0; i < 60; i++) {
            oneCount += makeOne(shapeA).v.a;
        }
        out.push(oneCount);
        // Widen slot shape on field 0
        out.push(makeOne(shapeB).v.b);
        // Widen to string (non-GC owned retention) and refill nursery across >500 allocations
        let strLenSum = 0;
        for (let i = 0; i < 550; i++) {
            const b = makeOne("s:" + i);
            strLenSum += b.v.length;
        }
        out.push(strLenSum);
        // Symbol slow path
        const sym = Symbol("one-sym");
        out.push(makeOne(sym).v === sym);

        // 2. Permanently widened 2-field virtual object (`materialize_live_virtual_object_2_any`):
        //    widen both slots to SlotRep::Any BEFORE `makePair` compiles.
        function Pair(car, cdr) {
            this.car = car;
            this.cdr = cdr;
        }
        const pre1 = new Pair(1, "pre");
        const pre2 = new Pair({ x: 1 }, 2);
        const pre3 = new Pair("s", { y: 2 });
        function makePair(a, b) {
            return new Pair(a, b);
        }
        let pairSum = pre1.car + pre2.cdr + pre3.car.length;
        for (let i = 0; i < 600; i++) {
            const p = makePair(i % 2 === 0 ? i : "k" + i, i % 3 === 0 ? shapeA : "v" + i);
            pairSum += typeof p.car === "number" ? p.car : p.car.length;
            pairSum += typeof p.cdr === "object" ? p.cdr.a : p.cdr.length;
        }
        out.push(pairSum);
        // Symbol slow path in either slot
        const pSymA = makePair(sym, 42);
        const pSymB = makePair(42, sym);
        out.push(pSymA.car === sym, pSymA.cdr, pSymB.car, pSymB.cdr === sym);

        // 3. Fused 2-property object literal with i32 array + 3-part string concat
        //    (`new_object_literal_i32_array_concat3`), testing CONCAT3_LAST cache hit/miss,
        //    array + outer nursery page refills (>600 allocations), and object toString deopt.
        function makeLeaf(tag) {
            return {
                array: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                string: "String for key " + tag + " in leaf node",
            };
        }
        let leafAcc = 0;
        let lastLeaf = null;
        for (let i = 0; i < 650; i++) {
            // Mix repeated tags (CONCAT3_LAST hit) and changing tags (miss)
            const tag = i < 400 ? "42" : String(i);
            const leaf = makeLeaf(tag);
            leafAcc += leaf.array[9] + leaf.string.length;
            lastLeaf = leaf;
        }
        out.push(leafAcc, lastLeaf.array.join(","), lastLeaf.string);

        // Coerced object tag forces clean deopt before allocation
        let sideEffects = 0;
        const coercedLeaf = makeLeaf({
            toString() {
                sideEffects += 1;
                return "DEOPT-" + sideEffects;
            },
        });
        out.push(sideEffects, coercedLeaf.string, coercedLeaf.array.length);

        out.join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn slot_rep_object_or_null_stable_slot_shape_and_invalidation() {
    let source = r#"
        const out = [];

        function Item(v, next) {
            this.v = v;
            this.next = next;
        }
        Item.prototype.value = function () { return this.v; };
        Item.prototype.add = function (k) { return this.v + k; };

        function Holder() {
            this.head = null;
        }

        function sumHolder(h, k) {
            let total = 0;
            let cur = h.head;
            while (cur != null) {
                total += cur.value() + cur.add(k);
                cur = cur.next;
            }
            return total;
        }

        function setHead(h, node) {
            h.head = node;
            return h.head === null ? -1 : h.head.value();
        }

        function makeLink(v, next) {
            return new Item(v, next);
        }

        const n3 = new Item(3, null);
        const n2 = new Item(2, n3);
        const n1 = new Item(1, n2);
        const holder = new Holder();
        holder.head = n1;

        let warm = 0;
        for (let i = 0; i < 60; i++) {
            warm += sumHolder(holder, 10);
            setHead(holder, null);
            setHead(holder, n1);
            makeLink(i, i % 2 === 0 ? null : n3);
        }
        out.push(warm, sumHolder(holder, 5));

        // 1. Write a different object shape into an ObjectOrNull slot via JIT store -> must invalidate cleanly
        const alt = {
            v: 100,
            next: null,
            extra: 1,
            value() { return this.v * 2; },
            add(k) { return this.v + k + 1; },
        };
        out.push(setHead(holder, alt), sumHolder(holder, 5));

        // 2. Write a different object shape via virtual materialization (`makeLink`)
        const altLink = makeLink(7, alt);
        holder.head = altLink;
        out.push(sumHolder(holder, 5));

        // 3. Mutate Item.prototype method -> stability dependency must invalidate
        Object.defineProperty(Item.prototype, "add", {
            value(k) { return this.v * 3 + k; },
            configurable: true,
            writable: true,
        });
        holder.head = n1;
        out.push(sumHolder(holder, 5));

        // 4. Widen ObjectOrNull -> Any via non-object/non-null store
        holder.head = undefined;
        out.push(holder.head === undefined);
        holder.head = n2;
        out.push(sumHolder(holder, 1));

        out.join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn observed_root_input_type_specialization_deopt_and_convergence() {
    let source = r#"
        const out = [];

        // 1. Float parameter specialization (`key: Float`) + deopt on Int32, NaN, -0.0, string
        const keys = [0.25, 0.75, 1.25, 1.75, 2.25];
        function countBelow(key) {
            let c = 0;
            for (let i = 0; i < keys.length; i++) {
                if (key < keys[i]) c++;
            }
            return c;
        }
        let fSum = 0;
        for (let i = 0; i < 40; i++) {
            fSum += countBelow(0.5 + (i % 3) * 0.5);
        }
        out.push(
            fSum,
            countBelow(1),
            countBelow(NaN),
            countBelow(-0.0),
            countBelow("1.5"),
        );
        // Repeated mixed calls after widening must converge cleanly
        let mixSum = 0;
        for (let i = 0; i < 30; i++) {
            mixSum += countBelow(i % 2 === 0 ? 1 : 1.5);
        }
        out.push(mixSum);

        // 2. Int32 + Bool parameter specialization + widening across types
        function step(n, flag) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                acc += flag ? i : -i;
            }
            return acc;
        }
        let sWarm = 0;
        for (let i = 0; i < 40; i++) {
            sWarm += step(5, i % 2 === 0);
        }
        out.push(sWarm, step(4.5, true), step(4, 0), step("3", 1));

        // 3. Loop-bearing method ObjectShape specialization (`this` + arg) + deopt + proto mutation
        function Acc(base) {
            this.base = base;
        }
        Acc.prototype.sumBox = function (box) {
            let total = this.base;
            for (let i = 0; i < box.n; i++) {
                total += box.step;
            }
            return total;
        };
        function Box(n, step) {
            this.n = n;
            this.step = step;
        }
        const acc = new Acc(10);
        const box = new Box(4, 3);
        let objWarm = 0;
        for (let i = 0; i < 40; i++) {
            objWarm += acc.sumBox(box);
        }
        out.push(objWarm);
        // Different shape for `box` argument -> input guard deopt + widen
        out.push(acc.sumBox({ n: 3, step: 5, extra: 1 }));
        // Different shape for `this` receiver via .call -> input guard deopt + widen
        out.push(Acc.prototype.sumBox.call({ base: 100, extra: 2 }, box));
        // Mutate Box.prototype -> stability dependency check
        Object.defineProperty(Box.prototype, "step", {
            value: 99,
            configurable: true,
            writable: true,
        });
        out.push(acc.sumBox(box));

        // 4. Self-recursive function whose recursive call switches input type
        function recSwitch(x) {
            if (typeof x === "number") {
                if (x <= 0) return recSwitch("done");
                return 1 + recSwitch(x - 1);
            }
            return x;
        }
        let rWarm = 0;
        for (let i = 0; i < 40; i++) {
            const r = recSwitch(3);
            rWarm += r.length;
        }
        out.push(rWarm, recSwitch(2));

        out.join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn eager_sealing_non_null_and_type_name_equality_soundness() {
    let source = r#"
        function Node(id, state, next) {
            this.id = id;
            this.state = state;
            this.next = next;
        }
        Node.prototype.isSkip = function () {
            return (this.state & 4) != 0 || this.state == 2;
        };
        Node.prototype.step = function () {
            if (this.state == 3) {
                this.state = 1;
            }
            return this.next;
        };

        function Runner(head) {
            this.head = head;
            this.cur = null;
            this.lastId = 0;
        }
        // Exercises NullishBranch (`!= null`) -> ValueKnowledge::non_null across
        // eagerly-sealed forward blocks and inlined method calls, plus null TypeError
        // on non-dominated reads.
        Runner.prototype.run = function () {
            let sum = 0;
            this.cur = this.head;
            while (this.cur != null) {
                if (this.cur.isSkip()) {
                    this.cur = this.cur.next;
                } else {
                    this.lastId = this.cur.id;
                    sum += this.cur.id;
                    this.cur = this.cur.step();
                }
            }
            return sum + this.lastId;
        };
        Runner.prototype.strictCheck = function (n, useLooseUndef) {
            let acc = 0;
            this.cur = n;
            if (useLooseUndef) {
                if (this.cur != undefined) {
                    acc += this.cur.id;
                    acc += this.cur.isSkip() ? 10 : 20;
                    this.cur.state = this.cur.state | 1;
                }
            } else {
                if (this.cur !== null) {
                    acc += this.cur.id;
                    acc += this.cur.isSkip() ? 10 : 20;
                }
            }
            return acc;
        };
        Runner.prototype.unguardedNullThrow = function (n) {
            this.cur = n;
            return this.cur.id;
        };

        // Exercises `typeof x === "number"` (value and fused branch) with
        // `KnownType::TypeName` preserved across eager block sealing.
        function isNumVal(x) {
            return typeof x === "number";
        }
        function classifyTypeName(x) {
            let score = 0;
            if (isNumVal(x)) score += 1;
            if (typeof x === "number") score += 2;
            if (typeof x !== "string") score += 4;
            if (typeof x == "object") score += 8;
            if (typeof x === "boolean") score += 16;
            if (typeof x === "undefined") score += 32;
            if (typeof x === "function") score += 64;
            return score;
        }

        const n3 = new Node(3, 3, null);
        const n2 = new Node(2, 2, n3);
        const n1 = new Node(1, 0, n2);
        const runner = new Runner(n1);

        let out = [];
        let runAcc = 0;
        for (let i = 0; i < 60; i++) {
            n3.state = 3;
            runAcc += runner.run();
            runAcc += runner.strictCheck(n1, false);
            runAcc += runner.strictCheck(null, false);
            runAcc += runner.strictCheck(n2, true);
            runAcc += runner.strictCheck(null, true);
            runAcc += runner.unguardedNullThrow(n1);
        }
        out.push(runAcc);

        let threw = 0;
        try {
            runner.unguardedNullThrow(null);
        } catch (e) {
            if (e instanceof TypeError) threw = 1;
        }
        out.push(threw);

        const samples = [0, 1.5, NaN, "number", "x", null, undefined, true, false, n1, isNumVal];
        let clsAcc = 0;
        for (let i = 0; i < 60; i++) {
            for (let j = 0; j < samples.length; j++) {
                clsAcc += classifyTypeName(samples[j]);
            }
        }
        out.push(clsAcc);
        out.join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn canonical_f64_writeback_and_known_shape_load_through_fallback_ic() {
    let source = r#"
        function Holder(s) {
            this.state = s;
        }
        Holder.prototype.setOr = function (mask) {
            this.state = this.state | mask;
        };
        Holder.prototype.setXor = function (mask) {
            this.state = this.state ^ mask;
        };
        Holder.prototype.readBits = function () {
            return (this.state & 4) !== 0 || this.state === 2;
        };

        // Trigger baseline native.rs F64 mode on `setOr`/`setXor` before optimizing.
        const h = new Holder(2);
        let bitHits = 0;
        for (let i = 0; i < 80; i++) {
            h.setOr(1);
            h.setXor(1);
            if (h.readBits()) bitHits++;
        }
        // Widen `Holder.state` to float / -0.0 / out-of-i32-range after warmup.
        h.state = -0.0;
        const isNegZero = Object.is(h.state, -0);
        h.state = 2147483648;
        const bigNum = h.state;
        h.state = 1.5;
        const frac = h.state;
        const afterWiden = h.readBits();

        // Also test native.rs F64 preservation of -0.0 and NaN through return/store.
        function negZeroThroughF64(x) {
            const z = (x | 0) * -0.0;
            const o = { v: z };
            return o.v;
        }
        let negZeroOk = 0;
        for (let i = 0; i < 60; i++) {
            if (Object.is(negZeroThroughF64(i), -0)) negZeroOk++;
        }

        // Polymorphic/megamorphic shared method `output()` returning known-shape `Var`.
        function Var(v) { this.value = v; }
        function Base() {}
        Base.prototype.output = function () { return this.dir === 1 ? this.v2 : this.v1; };
        Base.prototype.input = function () { return this.dir === 1 ? this.v1 : this.v2; };

        function C1(a, b) { this.v1 = a; this.v2 = b; this.dir = 1; }
        C1.prototype = Object.create(Base.prototype);
        C1.prototype.exec = function () { this.output().value = this.input().value; };

        function C2(a, b) { this.pad = 1; this.v1 = a; this.v2 = b; this.dir = 2; }
        C2.prototype = Object.create(Base.prototype);
        function C3(a, b) { this.p1 = 1; this.p2 = 2; this.v1 = a; this.v2 = b; this.dir = 1; }
        C3.prototype = Object.create(Base.prototype);
        function C4(a, b) { this.p1 = 1; this.p2 = 2; this.p3 = 3; this.v1 = a; this.v2 = b; this.dir = 2; }
        C4.prototype = Object.create(Base.prototype);
        function C5(a, b) { this.p1 = 1; this.p2 = 2; this.p3 = 3; this.p4 = 4; this.v1 = a; this.v2 = b; this.dir = 1; }
        C5.prototype = Object.create(Base.prototype);

        const va = new Var(7);
        const vb = new Var(0);
        const c1 = new C1(va, vb);
        // Make Base.prototype.output's `this.v1`/`this.v2` ICs megamorphic (5 shapes).
        const others = [new C2(va, vb), new C3(va, vb), new C4(va, vb), new C5(va, vb)];
        for (let i = 0; i < 40; i++) {
            for (let j = 0; j < others.length; j++) {
                others[j].output();
            }
        }
        function runExec(c) {
            let sum = 0;
            for (let i = 0; i < 40; i++) {
                c.v1.value = i;
                c.exec();
                sum += c.v2.value;
            }
            return sum;
        }
        let execSum = 0;
        for (let i = 0; i < 20; i++) {
            execSum += runExec(c1);
        }

        // Now widen C1.v2 to an accessor-bearing object and verify invalidation.
        let setterCalls = 0;
        const custom = {
            _v: 0,
            set value(x) { setterCalls++; this._v = x * 2; },
            get value() { return this._v; }
        };
        c1.v2 = custom;
        const afterAccessor = runExec(c1);

        // And widen to null to verify TypeError is thrown on store.
        c1.v2 = null;
        let threw = 0;
        try {
            c1.exec();
        } catch (e) {
            if (e instanceof TypeError) threw = 1;
        }

        [bitHits, isNegZero, bigNum, frac, afterWiden, negZeroOk, execSum, setterCalls, afterAccessor, threw].join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interp eval");

    let mut jit = Context::builder().jit(true).build().expect("jit");
    let tier = Tier::new(4, true).expect("optimizer");
    jit.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    jit.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let actual = jit.eval(Source::from_bytes(source)).expect("jit eval");
    assert_eq!(actual, expected);
}

#[test]
fn inherited_slot_type_inference_boolean_non_null_and_object_or_null_cache() {
    // Exercises Pass J18:
    // 1. Combined `own` (`SlotRep::ObjectOrNull`) + constant `inherited` (`null`)
    //    type inference in `Step::Load` (like `SplayTree.Node.prototype.left = null`),
    // 2. `BooleanBranch` / `Not + BooleanBranch` / `InstanceOf + BooleanBranch`
    //    `value_knowledge.non_null` propagation eliminating `is_object` checks on
    //    subsequent `slot_cache`-hit property accesses (`if (!cur.left) break; cur.left.key`),
    // 3. `CachedSlot::object_or_null` skipping `retain_cached_pair` on `no_gc_object`
    //    loads while preserving exact GC safety and string cloning on widening,
    // 4. Sound deoptimization when `Node.prototype.left` is mutated to an `Int32` or
    //    `String`, when `Node.prototype.flag` (pure inherited primitive) is mutated,
    //    and when an own `left` slot widens to a `String`.
    const SOURCE: &str = r#"
        function Node(key, val) {
            this.key = key;
            this.val = val;
        }
        Node.prototype.left = null;
        Node.prototype.right = null;
        Node.prototype.flag = false;

        function walkLeft(root) {
            var dummy = new Node(0, 0);
            var cur = root;
            var acc = 0;
            while (cur) {
                if (!cur.left) {
                    acc += cur.key;
                    break;
                }
                var tmp = cur.left;
                acc += cur.left.key + tmp.val;
                if (cur.left instanceof Node) {
                    acc += cur.left.val;
                }
                if (cur.right) {
                    acc += cur.right.key;
                }
                if (cur.flag) {
                    acc += 1000;
                }
                cur = tmp;
            }
            return acc + dummy.key;
        }

        function checkPureInherited(n) {
            return n.flag ? 10 : 1;
        }

        // Build three distinct shapes matching SplayTree.Node:
        // {key,val}, {key,val,left,right}, and {key,val,right,left}.
        var leaf = new Node(5, 1);
        var mid = new Node(10, 2);
        mid.right = new Node(15, 3);
        mid.left = leaf;
        var root = new Node(20, 4);
        root.left = mid;
        root.right = new Node(25, 5);

        var warmSum = 0;
        for (var i = 0; i < 80; i++) {
            warmSum += walkLeft(root) + checkPureInherited(leaf);
            if (i === 40) collect();
        }

        // 1. Mutate prototype `flag` from false -> true, then to a non-owning/owning string.
        Node.prototype.flag = true;
        var afterFlagTrue = walkLeft(root) + checkPureInherited(leaf);
        Node.prototype.flag = "truthy-string-" + String(warmSum);
        var afterFlagStr = walkLeft(root) + checkPureInherited(leaf);
        Node.prototype.flag = false;

        // 2. Mutate prototype `left` from null -> Int32 (non-null truthy primitive!).
        // `leaf.left` must deopt and NOT treat `42` as a JsObject!
        Node.prototype.left = 42;
        var afterProtoInt = 0;
        try {
            afterProtoInt = walkLeft(leaf);
        } catch (e) {
            afterProtoInt = -1;
        }

        // 3. Mutate prototype `left` to an owning heap String and verify GC safety.
        Node.prototype.left = "proto-left-".repeat(4);
        var afterProtoStr = walkLeft(leaf);
        Node.prototype.left = null;
        collect();

        // 4. Widen own `left` slot to a heap String so `SlotRep::ObjectOrNull` widens to `Any`.
        var widened = new Node(7, 8);
        widened.left = "own-string-".repeat(4);
        widened.right = null;
        var afterOwnStr = walkLeft(widened);
        collect();

        // 5. Verify null receiver still throws TypeError cleanly.
        var threwNull = 0;
        try {
            walkLeft(null);
            // Accessing a property directly on null must throw:
            checkPureInherited(null);
        } catch (e) {
            if (e instanceof TypeError) threwNull = 1;
        }

        [
            warmSum,
            afterFlagTrue,
            afterFlagStr,
            afterProtoInt,
            afterProtoStr,
            afterOwnStr,
            threwNull,
        ].join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    install_collector(&mut interp);
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential_with_setup(SOURCE, &expected, install_collector);
    assert!(stats.compiled >= 1 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn array_proto_clean_const_mask_and_push_pop_cached_length() {
    const SOURCE: &str = r#"
        function pushPopObjects(n) {
            var stack = [];
            var acc = 0;
            for (var i = 0; i < n; i++) {
                var item = { v: i };
                stack.push(item);
                if (stack.length > 0) {
                    var top = stack.pop();
                    acc += top.v;
                }
            }
            return acc;
        }

        function writeIndexedInvalidatesProtoClean(target, arr) {
            var total = 0;
            for (var i = 0; i < 4; i++) {
                arr.push({ k: i });
                target[0] = i + 100;
                if (arr.length > 0) {
                    total += arr.pop().k;
                }
            }
            return total;
        }

        var warm1 = 0;
        var warm2 = 0;
        var dummy = {};
        for (var r = 0; r < 80; r++) {
            warm1 += pushPopObjects(6);
            warm2 += writeIndexedInvalidatesProtoClean(dummy, []);
        }

        var protoHits = 0;
        var arrA = [];
        var afterProtoWrite = writeIndexedInvalidatesProtoClean(Array.prototype, arrA);
        var protoZero = Array.prototype[0];
        delete Array.prototype[0];

        Object.defineProperty(Array.prototype, "0", {
            configurable: true,
            get: function() { return { v: 77 }; },
            set: function() { protoHits++; }
        });
        var afterSetter = pushPopObjects(3);
        delete Array.prototype[0];

        [warm1, warm2, afterProtoWrite, protoZero, protoHits, afterSetter].join("|");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn clean_indexed_raw_class_zero_deref_sweep_and_invalidations() {
    const SOURCE: &str = r#"
        function storeIdx(arr, i, v) {
            arr[i] = v;
            return arr[i];
        }

        function pushPop(arr, v) {
            arr.push(v);
            return arr.length;
        }

        function runCycle(k) {
            var sum = 0;

            // 1. Clean DenseElementVec (cap=4 -> 8 -> 16 -> >ARENA_MAX_CAP)
            var objs = [];
            for (var i = 0; i < 6; i++) {
                pushPop(objs, { x: i + k });
            }
            sum += objs.pop().x;

            var big = [];
            for (var i = 0; i < 70; i++) {
                pushPop(big, { x: i });
            }
            sum += big[69].x;

            // 2. Clean DenseElementVec invalidated by JIT StoreIndexed writing a heap String / Symbol
            var strOverwrite = [];
            pushPop(strOverwrite, { x: 1 });
            pushPop(strOverwrite, { x: 2 });
            var s = "heap-str-" + k + "-".repeat(16);
            storeIdx(strOverwrite, 0, s);
            sum += strOverwrite[0].length;

            var symOverwrite = [];
            pushPop(symOverwrite, { x: 3 });
            storeIdx(symOverwrite, 0, Symbol("s" + k));
            sum += typeof symOverwrite[0] === "symbol" ? 1 : 0;

            // 3. Clean DenseElementVec invalidated by JIT ArrayPush of heap String
            var pushStr = [];
            pushPop(pushStr, { x: 4 });
            pushPop(pushStr, "pushed-str-" + k + "-".repeat(16));
            sum += pushStr[1].length;

            // 4. Clean DenseI32Vec -> ObjectStorage growth -> pop -> shift -> widen to f64 -> holey
            var ints = [];
            for (var i = 0; i < 6; i++) {
                pushPop(ints, i + k);
            }
            // Grow ObjectStorage beyond inline slots while keeping clean_indexed_raw_class
            ints.p0 = 1; ints.p1 = 2; ints.p2 = 3; ints.p3 = 4;
            ints.p4 = 5; ints.p5 = 6; ints.p6 = 7; ints.p7 = 8; ints.p8 = 9;
            sum += ints.pop() + ints.shift() + ints.p8;

            var widenF64 = [];
            pushPop(widenF64, 1);
            pushPop(widenF64, 2.5);
            sum += widenF64[1];

            var holey = [];
            pushPop(holey, { x: 10 });
            pushPop(holey, { x: 20 });
            delete holey[0];
            sum += holey[1].x;

            var trunc = [];
            pushPop(trunc, { x: 30 });
            pushPop(trunc, { x: 40 });
            trunc.length = 1;
            sum += trunc[0].x;

            return sum;
        }

        var total = 0;
        for (var r = 0; r < 80; r++) {
            total += runCycle(r);
            if ((r & 15) === 15) collect();
        }
        collect();
        String(total);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    install_collector(&mut interp);
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential_with_setup(SOURCE, &expected, install_collector);
    assert!(stats.compiled >= 2 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn loop_root_inlines_mono_loop_helper_and_virtualizes_passed_object() {
    const SOURCE: &str = r#"
        function Box() {
            this.elms = [];
        }
        Box.prototype.add = function(x) { this.elms.push(x); };
        Box.prototype.pop = function() { return this.elms.pop(); };
        Box.prototype.size = function() { return this.elms.length; };
        Box.prototype.at = function(i) { return this.elms[i]; };

        function NodeA(v, kids) { this.v = v; this.kids = kids; this.mark = 0; }
        NodeA.prototype.score = function() { return this.v + 1; };
        NodeA.prototype.active = function() { return this.v > 0; };

        function NodeB(v, kids) { this.v = v; this.kids = kids; this.mark = 0; }
        NodeB.prototype.score = function() { return this.v * 2; };
        NodeB.prototype.active = function() { return this.v >= 0; };

        function Runner() {}
        // Monomorphic helper containing a loop (>36 bytecodes) taking a caller-allocated Box.
        Runner.prototype.enqueueKids = function(node, skip, coll) {
            var list = node.kids;
            for (var i = 0; i < list.size(); i++) {
                var c = list.at(i);
                if (c !== skip && c.active()) {
                    coll.add(c);
                }
            }
        };

        Runner.prototype.walk = function(root, mark) {
            var todo = new Box();
            todo.add(root);
            var sum = 0;
            while (todo.size() > 0) {
                var d = todo.pop();
                if (d.mark === mark) continue;
                d.mark = mark;
                sum += d.score();
                this.enqueueKids(d, null, todo);
            }
            return sum;
        };

        var empty = new Box();
        var leaf1 = new NodeA(3, empty);
        var leaf2 = new NodeB(4, empty);
        var midKids = new Box();
        midKids.add(leaf1);
        midKids.add(leaf2);
        var root = new NodeA(5, midKids);

        var runner = new Runner();
        var acc = 0;
        for (var r = 1; r <= 80; r++) {
            acc += runner.walk(root, r);
        }

        // Trigger a deopt inside the inlined loop helper via an unexpected node shape.
        var weird = { v: 10, kids: empty, mark: 0, score: function() { return 100; }, active: function() { return true; } };
        midKids.add(weird);
        acc += runner.walk(root, 81);
        String(acc);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2 && stats.entries >= 60, "{stats:?}");
}

#[test]
fn return_no_gc_object_deopt_materialization_and_array_shape_invalidation() {
    const SOURCE: &str = r#"
        function Holder() {
            this.elms = new Array();
        }
        Holder.prototype.add = function(x) { this.elms.push(x); };
        Holder.prototype.pop = function() { return this.elms.pop(); };
        Holder.prototype.size = function() { return this.elms.length; };
        Holder.prototype.at = function(i) { return this.elms[i]; };

        function Item(v, tag) {
            this.v = v;
            this.tag = tag;
            this.next = null;
        }
        Item.prototype.value = function() { return this.v; };

        function scanAndCollect(list, extra, triggerDeopt, mutateArray) {
            var todo = new Holder();
            todo.add(extra);
            var sum = 0;
            // Pure inlined `list.at(i)` returns an unrooted `no_gc_object` while `todo` is virtual.
            for (var i = 0; i < list.size(); i++) {
                var c = list.at(i);
                if (triggerDeopt && i === 1) {
                    // Cold deopt materializes virtual `todo` while `c` is live & unrooted.
                    sum += c.extraField;
                } else {
                    sum += c.value();
                }
                todo.add(c);
            }
            if (mutateArray) {
                todo.elms.customFlag = 7;
                sum += todo.elms.customFlag;
            }
            while (todo.size() > 0) {
                var d = todo.pop();
                sum += d.v;
            }
            return sum;
        }

        var list = new Holder();
        var a = new Item(10, "a");
        var b = new Item(20, "b");
        b.extraField = 99;
        var c = new Item(30, "c");
        list.add(a);
        list.add(b);
        list.add(c);

        var acc = 0;
        for (var r = 0; r < 60; r++) {
            acc += scanAndCollect(list, a, false, false);
        }
        // 1. Deopt with unrooted `c` live while materializing virtual `todo` (tests `with_gc_deferred`).
        acc += scanAndCollect(list, a, true, false);
        // 2. Transition `todo.elms` off `array_shape` (tests `FIELD_REP_GEN` invalidation).
        acc += scanAndCollect(list, a, false, true);
        // 3. Re-run after `array_shape` became unstable.
        for (var r = 0; r < 10; r++) {
            acc += scanAndCollect(list, a, false, false);
        }

        // Also verify `NewArray` literal shape invalidation via mid-call helper.
        function poisonArray(arr) {
            arr.poisoned = 42;
            return arr.poisoned;
        }
        function literalArrayTest(flag) {
            var arr = [];
            arr.push(1);
            arr.push(2);
            var res = arr.length;
            if (flag) {
                res += poisonArray(arr);
            }
            res += arr.length + arr.pop();
            return res;
        }
        for (var r = 0; r < 40; r++) {
            acc += literalArrayTest(false);
        }
        acc += literalArrayTest(true);
        acc += literalArrayTest(false);
        String(acc);
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2 && stats.entries >= 50, "{stats:?}");
}

#[test]
fn f64_truthiness_and_int32_math_pow_preserve_ieee754() {
    const SOURCE: &str = r#"
        function f64Truth(x, flag) {
            // Exercise RegSlot::F64 truthiness, known-double truthiness, and dynamic boxed truthiness.
            var d = x + 0.0;
            var a = d ? 1 : 0;
            var b = (x * 1.0) ? 2 : 0;
            var v = flag ? d : x;
            var c = v ? 4 : 0;
            var ternary = d ? d : 0;
            return a + b + c + (Object.is(ternary, -0) ? 100 : (Number.isNaN(ternary) ? 200 : 0));
        }

        function intExpPow(base, exp) {
            var n = exp | 0;
            return Math.pow(base + 0.0, n);
        }

        function fmt(v) {
            if (Object.is(v, -0)) return "-0";
            if (Number.isNaN(v)) return "NaN";
            return String(v);
        }

        var truthInputs = [
            0, -0, NaN, Infinity, -Infinity,
            5e-324, -5e-324, 0.5, -0.5, 1.5, -1.5, 1e308, -1e308
        ];
        // Warm up with finite floats first so JIT compiles with f64/int32 specialization.
        var out = [];
        for (var w = 0; w < 60; w++) {
            f64Truth(1.5, true);
            f64Truth(0.0, false);
            intExpPow(0.75, 10);
            intExpPow(0.5, 2);
        }
        for (var i = 0; i < truthInputs.length; i++) {
            out.push(f64Truth(truthInputs[i], true));
            out.push(f64Truth(truthInputs[i], false));
        }

        var bases = [0, -0, 1, -1, 0.5, -0.5, 2, -2, NaN, Infinity, -Infinity];
        var exps = [0, 1, 2, 3, 4, 10, 65536, 65537, -1, -2, -2147483648];
        for (var bi = 0; bi < bases.length; bi++) {
            for (var ei = 0; ei < exps.length; ei++) {
                out.push(fmt(intExpPow(bases[bi], exps[ei])));
            }
        }
        out.join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2 && stats.entries >= 100, "{stats:?}");
}

#[test]
fn virtual_array_lifo_scratch_and_deopt_materialization() {
    const SOURCE: &str = r#"
        function OrderedCollection() {
            this.elms = new Array();
        }
        OrderedCollection.prototype.add = function (elm) {
            this.elms.push(elm);
        };
        OrderedCollection.prototype.size = function () {
            return this.elms.length;
        };
        OrderedCollection.prototype.removeFirst = function () {
            return this.elms.pop();
        };
        OrderedCollection.prototype.at = function (i) {
            return this.elms[i];
        };

        function addConsuming(v, coll) {
            var cc = v.neighbors;
            for (var i = 0; i < cc.size(); i++) {
                var n = cc.at(i);
                if (n.mark === 0) {
                    n.mark = 1;
                    coll.add(n);
                }
            }
        }

        function walkGraph(root) {
            var todo = new OrderedCollection();
            todo.add(root);
            var sum = 0;
            while (todo.size() > 0) {
                var cur = todo.removeFirst();
                sum += cur.val;
                addConsuming(cur, todo);
            }
            return sum;
        }

        function standaloneStack(n, extra) {
            var stack = [];
            for (var i = 0; i < n; i++) {
                stack.push(i + 1);
            }
            if (extra !== undefined) {
                stack.push(extra);
            }
            var total = 0;
            var len = stack.length;
            if (len > 0 && typeof stack[0] === "number") {
                stack[0] = stack[0] + 10;
            }
            while (stack.length > 0) {
                var v = stack.pop();
                total += typeof v === "string" ? v.length : v;
            }
            var emptyPop = stack.pop();
            return total + (emptyPop === undefined ? 0 : 1000);
        }

        function recursiveStack(depth, n) {
            var s = new Array();
            for (var i = 0; i < n; i++) s.push(depth * 10 + i);
            var sub = depth > 0 ? recursiveStack(depth - 1, n) : 0;
            var acc = sub;
            while (s.length > 0) acc += s.pop();
            return acc;
        }

        function makeNodes(k) {
            var nodes = [];
            for (var i = 0; i < k; i++) {
                nodes.push({ val: i + 1, mark: 0, neighbors: new OrderedCollection() });
            }
            for (var i = 0; i + 1 < k; i++) {
                nodes[i].neighbors.add(nodes[i + 1]);
            }
            return nodes;
        }

        var r1 = 0;
        for (var iter = 0; iter < 60; iter++) {
            var nodes = makeNodes(6);
            nodes[0].mark = 1;
            r1 += walkGraph(nodes[0]);
        }

        var r2 = 0;
        for (var iter = 0; iter < 60; iter++) {
            r2 += standaloneStack(5, iter === 0 ? 1 : undefined);
        }
        // Trigger non-GC-owned string push deopt & materialization mid-function.
        var r2Str = standaloneStack(4, "hello");
        // Trigger > SCRATCH_ARRAY_CAP (512) overflow deopt & materialization.
        var r2Big = standaloneStack(600, undefined);

        var r3 = 0;
        for (var iter = 0; iter < 60; iter++) {
            r3 += recursiveStack(4, 3);
        }

        // Verify GC tracing keeps objects alive when held ONLY inside scratch_slots.
        function allocChurn() {
            var a = { x: 1, y: 2 };
            return a.x + a.y;
        }
        function gcAcrossScratch(n) {
            var todo = new OrderedCollection();
            for (var i = 0; i < n; i++) {
                todo.add({ v: i + 10 });
            }
            var churn = 0;
            for (var j = 0; j < 200; j++) {
                churn += allocChurn();
            }
            var s = 0;
            while (todo.size() > 0) {
                s += todo.removeFirst().v;
            }
            return s + churn;
        }
        var rGc = 0;
        for (var iter = 0; iter < 60; iter++) {
            rGc += gcAcrossScratch(6);
        }

        // Verify Array.prototype setter deopt materialization.
        var setterHits = 0;
        Object.defineProperty(Array.prototype, "0", {
            configurable: true,
            set: function () { setterHits++; },
            get: function () { return 0; }
        });
        var r4 = standaloneStack(2, undefined);
        delete Array.prototype[0];

        // Verify scratch stack still clean after deopts.
        var r5 = standaloneStack(5, undefined);
        [r1, r2, r2Str, r2Big, r3, rGc, setterHits, r4, r5].join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();
    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 3 && stats.entries >= 100, "{stats:?}");

    // Also run with high loop_backedges threshold so loops are NOT compiled as
    // opaque loop kernels and VirtualArray / DeferredArray actually activate on
    // walkGraph, standaloneStack, recursiveStack, and gcAcrossScratch.
    let mut ctx = Context::builder().jit(true).build().expect("jit context");
    let tier = Tier::new(8, true).expect("host optimizer");
    ctx.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    ctx.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 100_000,
    });
    let actual = ctx
        .eval(Source::from_bytes(SOURCE))
        .expect("jit eval")
        .to_string(&mut ctx)
        .expect("jit str")
        .to_std_string_escaped();
    assert_eq!(actual, expected);
}

#[test]
fn virtual_no_gc_promotion_array_pop_and_known_array_preservation() {
    const SOURCE: &str = r#"
        function Box(v, next) {
            this.v = v;
            this.next = next;
        }
        function Bag() {
            this.elms = new Array();
        }
        Bag.prototype.add = function (x) {
            this.elms.push(x);
        };
        Bag.prototype.size = function () {
            return this.elms.length;
        };
        Bag.prototype.removeFirst = function () {
            return this.elms.pop();
        };
        Bag.with = function (x) {
            var b = new Bag();
            b.add(x);
            return b;
        };

        var extraAllocSink = null;
        function coldAlloc(v) {
            extraAllocSink = new Box(v, extraAllocSink);
            return v + 1;
        }

        // Virtual-only allocation promotes `walkNoGc` to `no_gc = true` and cascades
        // `may_allocate_gc = false` into `driveCaller`; later taking `triggerCold`
        // recompiles `walkNoGc` as allocating and must invalidate `driveCaller`'s
        // `no_gc_entry` safely.
        function walkNoGc(head, triggerCold, triggerStr) {
            var todo = Bag.with(head);
            var sum = 0;
            while (todo.size() > 0) {
                var cur = todo.removeFirst();
                if (triggerCold) {
                    sum += coldAlloc(cur.v);
                } else {
                    sum += cur.v;
                }
                if (triggerStr) {
                    todo.add("s" + cur.v);
                    var poppedStr = todo.removeFirst();
                    sum += poppedStr.length;
                }
                if (cur.next !== null) {
                    todo.add(cur.next);
                }
            }
            return sum;
        }

        function driveCaller(head, triggerCold, triggerStr) {
            var total = 0;
            var cur = head;
            for (var i = 0; i < 4; i++) {
                total += walkNoGc(cur, triggerCold, triggerStr);
                if (cur.next !== null) {
                    cur = cur.next;
                }
            }
            return total;
        }

        var chain = null;
        for (var i = 1; i <= 12; i++) {
            chain = new Box(i, chain);
        }
        var rWarm = 0;
        for (var i = 0; i < 80; i++) {
            rWarm += driveCaller(chain, false, false);
        }
        // Trigger string push deopt inside promoted no_gc function.
        var rStr = driveCaller(chain, false, true);
        // Trigger cold allocating branch so callee transitions from no_gc -> allocating.
        var rCold = 0;
        for (var i = 0; i < 40; i++) {
            rCold += driveCaller(chain, true, false);
        }

        // Per-load `no_gc_object` on real-array `ArrayPop` (objects + strings) after
        // a pre-loop allocation, verifying RC transfer for strings and GC safety.
        function popRealArrayAfterAlloc(src) {
            var out = new Box(src.length, null);
            var sum = 0;
            while (src.length > 0) {
                var item = src.pop();
                if (typeof item === "string") {
                    sum += item.length;
                } else {
                    sum += item.v;
                }
            }
            return sum + out.v;
        }
        var rPopReal = 0;
        for (var i = 0; i < 60; i++) {
            var arr = [new Box(i, null), new Box(i + 1, null), "abc" + i, new Box(i + 2, null)];
            rPopReal += popRealArrayAfterAlloc(arr);
        }

        // Immutable `KnownArray` preservation across clobbering calls, constructors,
        // and reducible loops, plus fallback on a non-array / proxy receiver.
        var sideEffect = 0;
        function clobber(x) {
            sideEffect += x;
            return new Box(x, null);
        }
        function scanAcrossClobber(arr, n) {
            var acc = 0;
            if (arr.length === 0) return 0;
            for (var i = 0; i < n; i++) {
                var a = arr[i % arr.length];
                var b = clobber(a);
                acc += arr[i % arr.length] + b.v;
            }
            return acc;
        }
        var dense = [3, 5, 7, 11];
        var rKnown = 0;
        for (var i = 0; i < 80; i++) {
            rKnown += scanAcrossClobber(dense, 6);
        }
        var arrayLike = { 0: 13, 1: 17, length: 2 };
        var rLike = scanAcrossClobber(arrayLike, 4);
        var proxied = new Proxy([2, 4], {
            get: function (t, p) {
                if (p === "0") return 100;
                return t[p];
            }
        });
        var rProxy = scanAcrossClobber(proxied, 2);

        [rWarm, rStr, rCold, rPopReal, rKnown, rLike, rProxy, sideEffect].join(",");
    "#;
    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();

    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 4 && stats.entries >= 100, "{stats:?}");

    // High loop_backedges threshold so loops are compiled inside optimizing frames
    // (activating VirtualArray + post-escape no_gc promotion + KnownArray across loops).
    let mut ctx = Context::builder().jit(true).build().expect("jit context");
    let tier = Tier::new(8, true).expect("host optimizer");
    ctx.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    ctx.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 100_000,
    });
    let actual = ctx
        .eval(Source::from_bytes(SOURCE))
        .expect("jit eval")
        .to_string(&mut ctx)
        .expect("jit str")
        .to_std_string_escaped();
    assert_eq!(actual, expected);
}

#[test]
fn lazy_snapshot_boxing_phi_pruning_and_o1_call_roots() {
    const SOURCE: &str = r#"
        // 1. Polymorphic void inlined calls (dead return phi) + cold-sunk i32/f64/bool deopt snapshots.
        function A(v) { this.v = v; }
        A.prototype.exec = function(x) { this.v = this.v + x; };
        function B(v) { this.v = v; }
        B.prototype.exec = function(x) { this.v = this.v - x; };
        function C(v) { this.v = v; }
        C.prototype.exec = function(x) { this.v = this.v + (x * 2); };

        function at(arr, idx) { return arr[idx]; }
        function runPlan(list, n, triggerFloat, triggerFlag) {
            let f = 1.5;
            let flag = true;
            for (let i = 0; i < n; i++) {
                let item = at(list, i);
                item.exec(i);
                f = f + 0.5;
                flag = !flag;
                if (triggerFloat && i === 3) {
                    // Force mid-loop deopt with live unboxed i32, f64, and bool registers.
                    item.exec("deopt");
                }
                if (triggerFlag && i === 2) {
                    list[i] = { v: 100, exec(x) { this.v += x; } };
                }
            }
            return f + ":" + flag + ":" + list[0].v + ":" + list[list.length - 1].v;
        }

        const list = [];
        for (let i = 0; i < 6; i++) {
            list.push(i % 3 === 0 ? new A(i) : (i % 3 === 1 ? new B(i) : new C(i)));
        }
        let rWarm = "";
        for (let t = 0; t < 40; t++) {
            rWarm = runPlan(list, list.length, false, false);
        }
        const rDeopt1 = runPlan(list, list.length, true, false);
        const rDeopt2 = runPlan(list, list.length, false, true);

        // 2. O(1) ObjectRoots reclamation across deep recursive calls returning objects vs primitives.
        function makePairs(depth, returnObj) {
            if (depth <= 0) {
                const leaf = { a: 1, b: 2 };
                return returnObj ? leaf : 42;
            }
            const l = makePairs(depth - 1, returnObj);
            const r = makePairs(depth - 1, returnObj);
            if (returnObj) {
                return { left: l, right: r };
            }
            return l + r;
        }
        let objSum = 0;
        let primSum = 0;
        for (let t = 0; t < 30; t++) {
            const tree = makePairs(5, true);
            objSum += tree.left.left.left.left.left.a + tree.right.right.right.right.right.b;
            primSum += makePairs(5, false);
        }

        [rWarm, rDeopt1, rDeopt2, objSum, primSum].join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();

    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 3 && stats.entries >= 50, "{stats:?}");

    let mut ctx = Context::builder().jit(true).build().expect("jit context");
    let tier = Tier::new(8, true).expect("host optimizer");
    ctx.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    ctx.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 100_000,
    });
    let actual = ctx
        .eval(Source::from_bytes(SOURCE))
        .expect("jit eval")
        .to_string(&mut ctx)
        .expect("jit str")
        .to_std_string_escaped();
    assert_eq!(actual, expected);
}

#[test]
fn local_var_update_no_overflow_for_loops_and_unboxed_phis() {
    const SOURCE: &str = r#"
        // 1. ES5 `var i` bounded for-loops (< with i++, > with i--) and <= i32::MAX overflow guard.
        function sumUp(arr) {
            var acc = 0;
            for (var i = 0; i < arr.length; i++) {
                acc += arr[i];
            }
            return acc + i;
        }
        function sumDown(arr) {
            var acc = 0;
            for (var i = arr.length; i > 0; i--) {
                acc += arr[i - 1];
            }
            return acc + i;
        }
        function paramUpdate(n) {
            var acc = 0;
            while (n > 0) {
                acc += n--;
            }
            return acc + n;
        }
        function prePostVar(x) {
            var a = x;
            var r1 = a++;
            var r2 = ++a;
            var r3 = a--;
            var r4 = --a;
            return [r1, r2, r3, r4, a].join(":");
        }
        // `<=` with i32::MAX MUST still detect overflow and promote to 2147483648.
        function boundedLeOverflow(start, end) {
            var count = 0;
            for (var i = start; i <= end; i++) {
                count++;
                if (count > 5) break;
            }
            return i + ":" + count;
        }
        // `>=` with i32::MIN MUST still detect underflow and promote to -2147483649.
        function boundedGeUnderflow(start, end) {
            var count = 0;
            for (var i = start; i >= end; i--) {
                count++;
                if (count > 5) break;
            }
            return i + ":" + count;
        }
        // Custom valueOf() side effects and immutable named function expression bindings.
        function customUpdate(obj) {
            var v = obj;
            var old = v++;
            return old + ":" + v;
        }
        var nfeSloppy = function selfFn() {
            selfFn++;
            return typeof selfFn;
        };
        var nfeStrict = (function() {
            "use strict";
            return function strictSelf() {
                try {
                    strictSelf++;
                    return "no-throw";
                } catch (e) {
                    return e.name;
                }
            };
        })();

        // 2. Polymorphic bool return merge + unboxed i32 phi with mid-loop deopt.
        function T1(f) { this.f = f; }
        T1.prototype.ok = function() { return this.f; };
        function T2(v) { this.v = v; }
        T2.prototype.ok = function() { return this.v > 0; };
        function countOk(items, trigger) {
            var hits = 0;
            for (var i = 0; i < items.length; i++) {
                var item = items[i];
                if (item.ok()) {
                    hits++;
                }
                if (trigger && i === 2) {
                    items[i] = { ok() { return true; } };
                }
            }
            return hits + ":" + i;
        }

        const arr = [1, 2, 3, 4, 5, 6];
        const items = [new T1(true), new T2(3), new T1(false), new T2(0), new T1(true)];
        let rUp = 0, rDown = 0, rParam = 0, rPrePost = "", rOk = "";
        for (let t = 0; t < 40; t++) {
            rUp = sumUp(arr);
            rDown = sumDown(arr);
            rParam = paramUpdate(10);
            rPrePost = prePostVar(t);
            rOk = countOk(items, false);
            boundedLeOverflow(2147483640, 2147483642);
            boundedGeUnderflow(-2147483640, -2147483642);
        }
        const rLeOv = boundedLeOverflow(2147483646, 2147483647);
        const rGeUn = boundedGeUnderflow(-2147483647, -2147483648);
        let side = 0;
        const rCustom = customUpdate({ valueOf() { side++; return 41; } });
        const rOkDeopt = countOk(items, true);

        [
            rUp, rDown, rParam, rPrePost, rLeOv, rGeUn,
            rCustom, side, nfeSloppy(), nfeStrict(), rOk, rOkDeopt
        ].join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();

    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 5 && stats.entries >= 100, "{stats:?}");

    let mut ctx = Context::builder().jit(true).build().expect("jit context");
    let tier = Tier::new(8, true).expect("host optimizer");
    ctx.with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .expect("baseline");
    ctx.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 100_000,
    });
    let actual = ctx
        .eval(Source::from_bytes(SOURCE))
        .expect("jit eval")
        .to_string(&mut ctx)
        .expect("jit str")
        .to_std_string_escaped();
    assert_eq!(actual, expected);
}

#[test]
fn epoch_const_deps_invalidation_and_recompilation() {
    const SOURCE: &str = r#"
        globalThis.FACTOR = 3;
        globalThis.UNRELATED = 1;
        globalThis.CFG = { bias: 5 };

        function A(v) { this.v = v; }
        A.prototype.score = function () { return this.v * FACTOR + CFG.bias; };
        function B(v) { this.v = v; }
        B.prototype.score = function () { return this.v + 10; };

        function Pt(x, y) { this.x = x; this.y = y; }
        Pt.prototype.tag = 1;

        function computePoly(arr, deadFlag) {
            var s = 0;
            for (var i = 0; i < arr.length; i++) {
                s += arr[i].score();
            }
            if (deadFlag) {
                s += arr[0].score();
            }
            return s;
        }

        function sumPoints(n) {
            var s = 0;
            for (var i = 0; i < n; i++) {
                var p = new Pt(i, i + 1);
                s += p.x + p.y + p.tag;
            }
            return s;
        }

        function pushAll(n) {
            var a = [];
            for (var i = 0; i < n; i++) {
                a.push(i);
            }
            return a.length;
        }

        function recHelper(n, obj) {
            if (n <= 0) return obj.score();
            return recHelper(n - 1, obj) + 1;
        }

        function callCallee(n, obj) {
            var s = 0;
            for (var i = 0; i < 4; i++) {
                s += recHelper(n, obj);
            }
            return s;
        }

        const arr = [new A(1), new B(2), new A(3), new B(4)];
        const aObj = new A(7);
        for (let i = 0; i < 40; i++) {
            computePoly(arr, false);
            sumPoints(6);
            pushAll(6);
            callCallee(3, aObj);
        }

        // 1. Unrelated global mutation bumps const_gen; verify_const_deps succeeds without deopt.
        globalThis.UNRELATED = 99;
        const rUnrelated = [computePoly(arr, false), sumPoints(6), pushAll(6), callCallee(3, aObj)].join(",");

        // 2. Mutate const global and const object property; must deopt & recompile cleanly.
        globalThis.FACTOR = 4;
        globalThis.CFG.bias = 2;
        for (let i = 0; i < 15; i++) {
            computePoly(arr, false);
            callCallee(3, aObj);
        }
        const rGlobalMut = [computePoly(arr, false), callCallee(3, aObj)].join(",");

        // 3. Replace prototype method in place (no shape change); must invalidate & recompile cleanly.
        A.prototype.score = function () { return this.v * 10; };
        for (let i = 0; i < 15; i++) {
            computePoly(arr, false);
            callCallee(3, aObj);
        }
        const rMethodMut = [computePoly(arr, false), callCallee(3, aObj)].join(",");

        // 4. Mutate constructor prototype; must invalidate vconstruct ConstDep.
        Pt.prototype = { tag: 100 };
        for (let i = 0; i < 15; i++) {
            sumPoints(6);
        }
        const rVConstructMut = sumPoints(6);

        // 5. Define setter on Array.prototype[0]; must invalidate ArrayProtoClean ConstDep.
        let setterHits = 0;
        Object.defineProperty(Array.prototype, 0, {
            configurable: true,
            set() { setterHits++; },
            get() { return 0; },
        });
        const rPushLen = pushAll(4);
        delete Array.prototype[0];

        [rUnrelated, rGlobalMut, rMethodMut, rVConstructMut, rPushLen, setterHits].join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();

    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 4 && stats.entries >= 80, "{stats:?}");
}

#[test]
fn direct_lean_native_call_transitive_invalidation_and_mutual_recursion() {
    const SOURCE: &str = r#"
        var CALLEE_SCALE = 3;
        var PING_BIAS = 1;
        var PONG_BIAS = 2;
        function Tag() {}
        var tagInst = new Tag();
        var box = { v: 10 };

        // Self-recursive 2-arg callee with ConstDep::Global, ConstDep::InstanceOf,
        // and FieldRepDep (box.v), made large enough to stay Call::Native.
        function leanCallee(n, b) {
            if (n <= 0) {
                var extra = (tagInst instanceof Tag) ? 100 : 1;
                return b.v * CALLEE_SCALE + extra;
            }
            var t1 = b.v + 1;
            var t2 = t1 + 2;
            var t3 = t2 + 3;
            var t4 = t3 + 4;
            var t5 = t4 + 5;
            var t6 = t5 - 15;
            return leanCallee(n - 1, b) + (t6 - b.v) + 1;
        }

        // Caller does NOT directly reference CALLEE_SCALE, Tag, or box.v.
        function leanCaller(n, b) {
            var acc = 0;
            for (var i = 0; i < 4; i++) {
                acc += leanCallee(n, b);
            }
            return acc;
        }

        // Mutually recursive pair where each is also self-recursive (lean_entry).
        function ping(n, b) {
            if (n <= 0) return b.v + PING_BIAS;
            if ((n & 3) === 0) return ping(n - 1, b) + 1;
            return pong(n - 1, b) + 2;
        }
        function pong(n, b) {
            if (n <= 0) return b.v + PONG_BIAS;
            if ((n & 3) === 0) return pong(n - 1, b) + 3;
            return ping(n - 1, b) + 4;
        }

        for (var i = 0; i < 40; i++) {
            leanCaller(3, box);
            ping(5, box);
            pong(5, box);
        }
        var r0 = [leanCaller(3, box), ping(5, box), pong(5, box)].join(",");

        // 1. Unrelated global mutation bumps const_gen; exercises cycle-safe verify_const_deps.
        globalThis.UNRELATED_LEAN = 42;
        var r1 = [leanCaller(3, box), ping(5, box), pong(5, box)].join(",");

        // 2. Mutate callee-only ConstDep::Global -> must invalidate lean callee transitively.
        CALLEE_SCALE = 5;
        PING_BIAS = 10;
        for (var i = 0; i < 15; i++) {
            leanCaller(3, box);
            ping(5, box);
        }
        var r2 = [leanCaller(3, box), ping(5, box), pong(5, box)].join(",");

        // 3. Widen callee-only FieldRepDep (i32 -> f64) -> must invalidate transitively.
        box.v = 2.5;
        for (var i = 0; i < 15; i++) {
            leanCaller(3, box);
            ping(5, box);
        }
        var r3 = [leanCaller(3, box), ping(5, box), pong(5, box)].join(",");

        // 4. Mutate callee-only ConstDep::InstanceOf (Tag.prototype).
        Tag.prototype = {};
        var r4 = leanCaller(3, box);

        // 5. Deep recursion RangeError through lean Caller -> lean Callee.
        var threw = false;
        try {
            leanCaller(100000, box);
        } catch (e) {
            threw = e instanceof RangeError;
        }

        // 6. Poison realm global env via eval.
        eval("var EVAL_POISON_LEAN = 7;");
        var r5 = [leanCaller(3, box), ping(5, box), threw].join(",");

        [r0, r1, r2, r3, r4, r5].join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();

    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 4 && stats.entries >= 80, "{stats:?}");
}

#[test]
fn peeled_for_loop_bce_loose_object_eq_and_f64_reg_reuse() {
    const SOURCE: &str = r#"
        function Coll(elms) { this.elms = elms; }
        Coll.prototype.size = function () { return this.elms.length; };
        Coll.prototype.at = function (i) { return this.elms[i]; };
        function Plan(coll) { this.v = coll; }
        Plan.prototype.size = function () { return this.v.size(); };
        Plan.prototype.constraintAt = function (i) { return this.v.at(i); };
        Plan.prototype.sumExcept = function (skip) {
            var acc = 0;
            for (var i = 0; i < this.size(); i++) {
                var c = this.constraintAt(i);
                if (c != skip) acc += c.val;
            }
            return acc;
        };

        var items = [];
        for (var k = 0; k < 16; k++) items.push({ val: k + 1 });
        var plan = new Plan(new Coll(items));
        var steady = 0;
        for (var r = 0; r < 60; r++) {
            steady = plan.sumExcept(items[r & 15]);
        }

        // 1. Loose `!=` with null / undefined / primitive valueOf against ObjectOrNull.
        var box = { target: items[3] };
        function checkLoose(arr, b) {
            var t = b.target;
            var hits = 0;
            for (var i = 0; i < arr.length; i++) {
                if (arr[i] != t) hits++;
            }
            return hits;
        }
        var h1 = 0;
        for (var r = 0; r < 40; r++) h1 = checkLoose(items, box);
        box.target = null;
        var h2 = checkLoose([null, undefined, items[0], 0], box);
        var coercions = 0;
        var tricky = { valueOf: function () { coercions++; return 7; } };
        box.target = tricky;
        var h3 = checkLoose([7, 8, tricky, null], box);

        // 2. BCE preheader deopt on negative start index and trailing-hole array.
        function sumFrom(arr, start) {
            var s = 0;
            for (var i = start; i < arr.length; i++) {
                var v = arr[i];
                s += (v === undefined ? -100 : v);
            }
            return s;
        }
        var denseI32 = [1, 2, 3, 4, 5];
        var d0 = 0;
        for (var r = 0; r < 50; r++) d0 = sumFrom(denseI32, 0);
        var dNeg = sumFrom(denseI32, -1);
        var holey = [10, 20];
        holey.length = 4;
        var dHole = 0;
        for (var r = 0; r < 20; r++) dHole = sumFrom(holey, 0);

        // 3. `unboxed_registers` soundness: Float + Const(i32) register read as Int32.
        function f64RegReuse(flag, x) {
            var tmp = Math.sqrt(9);
            var y = tmp + 1.5;
            tmp = flag ? 1 : 2;
            return (x + tmp) + y;
        }
        var f64Acc = 0;
        for (var i = 0; i < 50; i++) {
            f64Acc += f64RegReuse((i & 1) === 0, i);
        }

        [steady, h1, h2, h3, coercions, d0, dNeg, dHole, f64Acc].join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();

    let stats = differential(SOURCE, &expected);
    assert!(
        stats.compiled >= 4 && stats.entries >= 120 && stats.exits < 25,
        "{stats:?}"
    );
}

#[test]
fn inline_typed_array_loads_handle_detached_oob_clamped_and_float_nan() {
    const SOURCE: &str = r#"
        function readAt(view, idx) {
            return view[idx];
        }
        function sumView(view) {
            let s = 0;
            for (let i = 0; i < view.length; i++) {
                s += view[i];
            }
            return s;
        }

        const u8 = new Uint8Array([1, 200, 255, 7]);
        const u8c = new Uint8ClampedArray([2, 128, 255, 9]);
        const i8 = new Int8Array([-128, -1, 0, 127]);
        const i16 = new Int16Array([-32768, -1, 42, 32767]);
        const u16 = new Uint16Array([0, 1, 32768, 65535]);
        const i32 = new Int32Array([-2147483648, -1, 0, 2147483647]);
        const u32 = new Uint32Array([0, 1, 2147483648, 4294967295]);
        const f32 = new Float32Array([1.5, -0.25, NaN, 42.0]);

        const nanBuf = new ArrayBuffer(24);
        const dv = new DataView(nanBuf);
        dv.setFloat64(0, 3.25, true);
        // Crafted NaN payloads that would collide with NaN-boxed tags if not canonicalized.
        dv.setUint32(8, 0x12345678, true);
        dv.setUint32(12, 0xfff8abcd, true);
        dv.setUint32(16, 0xdeadbeef, true);
        dv.setUint32(20, 0x7ff81234, true);
        const f64 = new Float64Array(nanBuf);

        const offsetBuf = new ArrayBuffer(16);
        const fullU16 = new Uint16Array(offsetBuf);
        for (let i = 0; i < fullU16.length; i++) fullU16[i] = (i + 1) * 10;
        const subU16 = new Uint16Array(offsetBuf, 4, 3);

        // Warm up inline TypedArray loads and loop fast views.
        let acc = 0;
        for (let r = 0; r < 60; r++) {
            acc += sumView(u8) + sumView(u8c) + sumView(i8) + sumView(i16);
            acc += sumView(u16) + sumView(i32) + sumView(u32) + sumView(subU16);
            acc += readAt(u8, 2) + readAt(u8c, 1) + readAt(u32, 3);
        }

        // OOB / negative indices must yield undefined.
        const oob = [
            readAt(u8, -1),
            readAt(u8, 4),
            readAt(u8, 100),
            readAt(subU16, -1),
            readAt(subU16, 3),
        ].map(String).join(",");

        // Crafted NaN canonicalization check: must stay typeof "number" and Number.isNaN.
        let nanOk = true;
        for (let r = 0; r < 40; r++) {
            const a = readAt(f64, 0);
            const b = readAt(f64, 1);
            const c = readAt(f64, 2);
            const d = readAt(f32, 2);
            if (a !== 3.25 || typeof b !== "number" || !Number.isNaN(b)
                || typeof c !== "number" || !Number.isNaN(c)
                || typeof d !== "number" || !Number.isNaN(d)) {
                nanOk = false;
            }
        }

        // Detached buffer check: transfer detaches backing ArrayBuffer after JIT warmup.
        const detachBuf = new ArrayBuffer(8);
        const detachView = new Int32Array(detachBuf);
        detachView[0] = 111;
        detachView[1] = 222;
        let beforeDetach = 0;
        for (let r = 0; r < 50; r++) {
            beforeDetach = readAt(detachView, 0) + sumView(detachView);
        }
        const transferred = detachBuf.transferToImmutable();
        const afterDetachRead = String(readAt(detachView, 0));
        const afterDetachSum = sumView(detachView);

        // Resizable ArrayBuffer fallback check.
        const rab = new ArrayBuffer(8, { maxByteLength: 32 });
        const rabView = new Uint16Array(rab);
        rabView[0] = 5;
        rabView[1] = 6;
        rabView[2] = 7;
        rabView[3] = 8;
        let rabBefore = 0;
        for (let r = 0; r < 50; r++) rabBefore = sumView(rabView);
        rab.resize(4);
        const rabShrunk = sumView(rabView);
        const rabOob = String(readAt(rabView, 2));

        [
            acc,
            oob,
            nanOk,
            beforeDetach,
            afterDetachRead,
            afterDetachSum,
            transferred.byteLength,
            rabBefore,
            rabShrunk,
            rabOob,
            u32[2],
            u32[3],
        ].join("|");
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();

    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 2 && stats.entries >= 100, "{stats:?}");
}

#[test]
fn inline_string_header_equality_handles_static_heap_utf16_slice_and_lengths() {
    const SOURCE: &str = r#"
        function eqStrict(a, b) { return a === b; }
        function neqStrict(a, b) { return a !== b; }
        function eqLoose(a, b) { return a == b; }
        function neqLoose(a, b) { return a != b; }

        const longBase = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        const pairs = [
            // Static vs dynamically built heap Latin1
            ["prototype", "pro" + "totype"],
            ["prototype", "pro" + "totypX"],
            ["length", "len" + "gth"],
            ["", "".slice(0)],
            ["", "a"],
            // Length 1 and 2
            ["x", String.fromCharCode(120)],
            ["x", String.fromCharCode(121)],
            ["ab", "a" + "b"],
            ["ab", "a" + "c"],
            ["ab", "x" + "b"],
            // Lengths 3..32 (first, middle, last mismatch and equal)
            ["abcdefghij", "abcde" + "fghij"],
            ["abcdefghij", "Xbcde" + "fghij"],
            ["abcdefghij", "abcdX" + "fghij"],
            ["abcdefghij", "abcde" + "fghiX"],
            ["0123456789abcdef0123456789abcdef", "0123456789abcdef" + "0123456789abcdef"],
            ["0123456789abcdef0123456789abcdef", "0123456789abcdef" + "0123456789abcdeX"],
            // Length > 32 (exceeds inline loop limit)
            [longBase, longBase.slice(0, 31) + longBase.slice(31)],
            [longBase, longBase.slice(0, 40) + "!" + longBase.slice(41)],
            // Sliced strings
            ["bcdef", longBase.slice(11, 16)],
            ["bcdeX", longBase.slice(11, 16)],
            // UTF-16 vs UTF-16 and UTF-16 vs Latin1
            ["caf\u0100", "caf" + "\u0100"],
            ["caf\u0100", "caf" + "\u0101"],
            ["caf\u0100", "cafa"],
            ["\uD83D\uDE00ok", "\uD83D" + "\uDE00ok"],
            // Non-string primitives (Symbol, BigInt)
            [Symbol.for("k"), Symbol.for("k")],
            [Symbol.for("k"), Symbol("k")],
            [Symbol.for("k"), "k"],
            [1n, "1"],
            [1n, "2"],
            [null, undefined],
            [null, ""],
        ];

        let mask = 0;
        for (let r = 0; r < 60; r++) {
            let m = 0;
            for (let i = 0; i < pairs.length; i++) {
                const a = pairs[i][0];
                const b = pairs[i][1];
                const s = eqStrict(a, b) ? 1 : 0;
                const ns = neqStrict(a, b) ? 2 : 0;
                const l = eqLoose(a, b) ? 4 : 0;
                const nl = neqLoose(a, b) ? 8 : 0;
                m = (m * 31 + (s | ns | l | nl)) | 0;
            }
            mask = m;
        }
        String(mask);
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interp");
    let expected = interp
        .eval(Source::from_bytes(SOURCE))
        .expect("interp eval")
        .to_string(&mut interp)
        .expect("interp str")
        .to_std_string_escaped();

    let stats = differential(SOURCE, &expected);
    assert!(stats.compiled >= 4 && stats.entries >= 200, "{stats:?}");
}

#[test]
fn global_env_resize_gen_invalidates_cached_declarative_binding_slots() {
    let setup_script = r#"
        let gCounter = 10;
        const gBytes = new Uint8Array([3, 5, 7, 11, 13, 17, 19, 23]);
        function readGlobalAndSum() {
            let s = gCounter;
            for (let i = 0; i < gBytes.length; i++) {
                s += gBytes[i];
            }
            return s;
        }
        let warm = 0;
        for (let r = 0; r < 80; r++) {
            warm = readGlobalAndSum();
        }
        warm;
    "#;

    // Declare enough fresh global `let` bindings in a second script to force
    // `Realm::resize_global_env()` to reallocate the declarative bindings buffer.
    let mut resize_script = String::new();
    for i in 0..256 {
        use std::fmt::Write;
        writeln!(&mut resize_script, "let extra_global_binding_{i} = {i};").unwrap();
    }
    resize_script.push_str("gCounter = 42;\n");

    let verify_script = r#"
        let total = 0;
        for (let r = 0; r < 40; r++) {
            total += readGlobalAndSum();
        }
        `${gCounter}|${extra_global_binding_255}|${total}`;
    "#;

    let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
    let mut optimized = Context::builder().jit(true).build().expect("JIT context");
    optimized
        .with_jit_backend_mut(|backend| backend.optimizing = Tier::new(8, true))
        .expect("baseline");
    optimized.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });

    for ctx in [&mut interpreter, &mut optimized] {
        ctx.eval(Source::from_bytes(setup_script)).expect("setup");
        ctx.eval(Source::from_bytes(&resize_script))
            .expect("resize");
    }
    let expected = interpreter
        .eval(Source::from_bytes(verify_script))
        .expect("interp verify");
    let actual = optimized
        .eval(Source::from_bytes(verify_script))
        .expect("jit verify");
    assert_eq!(actual, expected);
    assert_eq!(
        actual.as_string().expect("string").to_std_string_escaped(),
        "42|255|5600"
    );
}

#[test]
fn optimized_property_fallbacks_release_foreign_receivers() {
    let mut context = Context::builder().jit(true).build().unwrap();
    let mut tier = Tier::new(8, true).unwrap();
    tier.collect = true;
    context
        .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
        .unwrap();
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    context
        .eval(Source::from_bytes(
            "function read(o) {return o.x;}
         function write(o,x) {'use strict'; o.x=x; return o.x;}
         function add(o,x) {'use strict'; o.y=x; return o.y;}
         const shapes = Array.from({length:16}, (_, i) => ({ ['a'+i]:i, x:1 }));
         for (let i=0;i<512;++i) {
            const warm = shapes[i%16];
            read(warm); write(warm,i); add({ ['a'+(i%16)]:i }, i);
         }",
        ))
        .unwrap();
    for operation in ["read(item)", "write(item,3)", "add(item,3)"] {
        let foreign = context.create_realm().unwrap();
        let weak = foreign.global_object().downgrade();
        let parent = context.enter_realm(foreign);
        let object = context.eval(Source::from_bytes("({first:0,x:3})")).unwrap();
        context.enter_realm(parent);
        context
            .register_global_property(
                js_string!("item"),
                object,
                crate::property::Attribute::all(),
            )
            .unwrap();
        let check = format!(
            "{{ let n = 0; for (let i = 0; i < 64; i++) n += {operation}; item = null; n }}"
        );
        let result = context.eval(Source::from_bytes(&check)).unwrap();
        assert_eq!(result, JsValue::from(192));
        boa_gc::force_collect();
        assert!(
            weak.upgrade().is_none(),
            "retained foreign object after {operation}"
        );
    }
    assert!(context.jit_stats().unwrap().optimizing.entries > 100);
}

#[test]
fn arrow_callbacks_inline_in_graph_and_loop_calls() {
    let stats = differential(
        r#"
        const inc = x => x + 1;
        function invoke(x) { return inc(x); }
        let sum = 0;
        for (let i = 0; i < 300; i++) sum += invoke(i);
        String(sum);
        "#,
        "45150",
    );
    assert!(stats.inlined > 100, "{stats:?}");

    let stats = differential(
        r#"
        const scale = x => (x * 3 + 1) | 0;
        function run(n) {
            let sum = 0;
            for (let i = 0; i < n; ++i) sum = (sum + scale(i)) | 0;
            return sum;
        }
        let sum = 0;
        for (let r = 0; r < 20; r++) sum += run(1000);
        String(sum);
        "#,
        "29990000",
    );
    assert!(stats.loop_iterations > 10000, "{stats:?}");
}

#[test]
fn arrow_captures_and_bailouts_preserve_effects_and_exceptions() {
    let stats = differential(
        r#"
        function counter(n) { return x => n += x; }
        const a = counter(0), b = counter(1000);
        const twice = x => x * 2;
        const record = { value: 3 };
        let calls = 0;
        const apply = obj => { calls++; return twice(obj.value); };
        let total = 0;
        for (let i = 0; i < 150; ++i) {
            a(1); b(-1);
            total += apply(record);
        }
        let error;
        try { apply({ get value() { throw "boom"; } }); } catch (e) { error = e; }
        const defaults = (x = 5, ...tail) => x + tail.length;
        const local = n => { const add = x => x + n; return add(7); };
        for (let i = 0; i < 100; i++) local(i);
        [a(0), b(0), total, error, calls, apply({value:"4"}), local(3),
         defaults(undefined, 1, 2), [2,3].map(twice).join("-")].join(":");
        "#,
        "150:850:900:boom:151:8:10:7:4-6",
    );
    assert!(stats.entries > 100 && stats.exits > 0, "{stats:?}");
}

#[test]
fn arrow_lexical_receivers_arguments_super_and_new_target() {
    differential(
        r#"
        class Base { get name() { return this.id; } }
        class Derived extends Base {
            constructor(id) {
                const read = () => this;
                let unbound;
                try { read(); } catch (e) { unbound = e instanceof ReferenceError; }
                super();
                this.id = id;
                this.read = read;
                this.info = () => [super.name, arguments[0], new.target === Derived, unbound].join("-");
            }
        }
        const original = new Derived(42);
        const other = { id: 99, read: original.read, info: original.info };
        function make(n) {
            "use strict";
            return i => i < 0 ? this : arguments[0] + i;
        }
        const fn = make.call(17, 5);
        let sum = 0;
        for (let r = 0; r < 100; ++r) {
            if (other.read() !== original || other.read.call(other) !== original) throw "receiver";
            sum += fn.call(other, r);
        }
        const plain = x => x + 1;
        for (let i = 0; i < 100; i++) plain(i);
        let rejected;
        try { new plain(); } catch (e) { rejected = e instanceof TypeError; }
        [other.info(), sum, fn.call(other, -1), rejected, "prototype" in plain].join(":");
        "#,
        "42-42-true-true:5450:17:true:false",
    );
}

#[test]
fn typed_stores_in_graph_cover_numeric_conversions_without_exits() {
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
            function put(a, i, x) {{ return a[i] = x; }}
            const input = [0.5, 1.5, 2.5, 254.5, 255.5, -0, -1.9, NaN,
                65535.75, 16777217, 4294967295, -4294967297, Infinity,
                -Infinity, 2 ** 63 + 2048, -(2 ** 64) - 4096];
            const expected = new {kind}Array(input);
            const view = new {kind}Array(16);
            let ok = true;
            for (let r = 0; r < 16; r++) {{
                for (let i = 0; i < 16; i++) {{
                    const value = put(view, i, input[i]);
                    ok = ok && Object.is(value, input[i]) && Object.is(view[i], expected[i]);
                }}
                put(view, -1, 99);
                put(view, 16, 99);
            }}
            [ok, view.length, view[-1], view[16]].join();
        "#
        );
        let stats = differential(&source, "true,16,,");
        assert!(stats.entries > 200 && stats.exits < 5, "{kind}: {stats:?}");
    }
}

#[test]
fn typed_stores_preserve_key_and_value_coercion_and_bigint_errors() {
    differential(
        r#"
        function put(a, i, x) { "use strict"; return a[i] = x; }
        const a = new Uint8Array(2);
        for (let i = 0; i < 200; ++i) put(a, i & 1, i);
        let conversions = 0;
        const value = {valueOf() { ++conversions; return 21; }};
        for (const key of [-1, 1.5, "-0", "1.5", "NaN", "Infinity", "4294967295"])
            put(a, key, value);
        put(a, "01", value);
        put(a, -0, 17);
        put(a, "1", 18);
        let caught = 0;
        const b = new BigInt64Array(1);
        put(b, 0, -7n);
        try { put(b, 1, 4); } catch (e) { caught += e instanceof TypeError; }
        try { put(a, 20, 4n); } catch (e) { caught += e instanceof TypeError; }
        try { put(a, 0, {valueOf() { throw "boom"; }}); } catch (e) { caught += e === "boom"; }
        [a.join(), conversions, a["01"] === value, Object.keys(a).join(), b[0], caught].join(":");
        "#,
        "17,18:7:true:0,1,01:-7:3",
    );
}

#[test]
fn typed_stores_recheck_after_getters_calls_and_value_coercion() {
    differential(
        r#"
        function copy(dst, src) {
            for (let i = 0; i < 256; ++i) dst[i] = src[i];
        }
        const src = Array.from({length: 256}, (_, i) => i + 1);
        const a = new Int32Array(256);
        for (let r = 0; r < 30; ++r) copy(a, src);
        a.fill(-1);
        let moved, effects = 0;
        Object.defineProperty(src, 128, {get() {
            ++effects; moved = new Int32Array(a.buffer.transfer()); return 99;
        }});
        copy(a, src);
        const b = new Int32Array(256);
        let detached;
        function put(dst, i, x) { dst[i] = x; }
        for (let i = 0; i < 256; i++) {
            put(b, i, i === 192 ? {valueOf() {
                ++effects; detached = new Int32Array(b.buffer.transfer()); return 42;
            }} : 11);
        }
        function shrink(buffer) { ++effects; buffer.resize(8); return 13; }
        function fill(view, buffer) {
            for (let i = 0; i < 256; i++) view[i] = i === 160 ? shrink(buffer) : 7;
        }
        const rab = new ArrayBuffer(256, {maxByteLength: 512});
        const dynamic = new Uint8Array(rab);
        fill(dynamic, rab);
        rab.resize(256);
        [effects, a.length, moved[127], moved[128], moved[255], b.length,
         detached[191], detached[192], dynamic[7], dynamic[160], dynamic[255]].join();
        "#,
        "3,0,128,-1,-1,0,11,0,7,0,0",
    );
}

#[test]
fn arrow_nested_environment_survives_osr_and_a_cold_receiver_read() {
    differential(
        r#"
        function outer(n) {
            "use strict";
            return x => {
                const saved = n + x;
                return (stop, values) => {
                    let sum = 0;
                    for (let i = 0; i < values.length; i++) {
                        sum += values[i];
                        if (i === stop) return this.base + arguments[0] + saved + sum;
                    }
                    return sum;
                };
            };
        }
        const make = outer.call({base: 100}, 7);
        let f;
        for (let i = 0; i < 64; i++) f = make.call({base: -1}, i);
        const other = {base: 0, f};
        const a = new Int32Array(512).fill(1);
        let total = 0;
        for (let i = 0; i < 32; i++) total += other.f(-1, a);
        [total, other.f(400, a), f.call(null, 511, a)].join();
        "#,
        "16384,578,689",
    );
}

#[test]
fn typed_stores_recheck_mixed_receivers_and_immutable_or_shared_buffers() {
    differential(
        r#"
        function set(a, x) { "use strict"; a[0] = x; return a[0]; }
        const u = new Uint16Array(1);
        for (let i = 0; i < 128; i++) set(u, i);
        const immutable = new Uint16Array(u.buffer.transferToImmutable());
        let error;
        try { set(immutable, 9); } catch (e) { error = e instanceof TypeError; }
        const shared = new Uint8Array(new SharedArrayBuffer(4, {maxByteLength: 16}));
        const result = [error, immutable[0], set(shared, -2), set([3], 4), set(new Int8Array(1), 255)];
        const a = new Float64Array(1);
        function setKey(key) { a[key] = key; }
        for (let i = 0; i < 128; i++) setKey(0);
        setKey(-0);
        result.concat(Object.is(a[0], -0)).join();
        "#,
        "true,127,254,4,-1,true",
    );
}

#[test]
fn arrow_arguments_come_from_the_enclosing_call_even_after_a_bailout() {
    let stats = differential(
        r#"
        function make(value) {
            return obj => {
                const n = obj.n;
                return n === 3 ? arguments : arguments[0] + n;
            };
        }
        const one = make(1), two = make(2);
        const input = {n: 3};
        let sum = 0;
        for (let i = 0; i < 128; i++) sum += one(input)[0] + two(input)[0];
        let hits = 0;
        const changed = {get n() { ++hits; return 10; }};
        [sum, one.call(null, changed, 99), two(changed), hits].join();
        "#,
        "384,11,12,2",
    );
    assert!(stats.entries > 100 && stats.exits > 0, "{stats:?}");
}

#[test]
fn typed_stores_in_graph_reload_overlapping_views() {
    let stats = differential(
        r#"
        function update(bytes, words, x) {
            const old = bytes[1];
            words[0] = x;
            return bytes[1] - old;
        }
        const bytes = new Uint8Array(8);
        const words = new Uint16Array(bytes.buffer, 2, 1);
        const other = bytes.subarray(2, 4);
        let total = 0;
        for (let i = 0; i < 128; i++) {
            total += update(other, words, 65535);
            total -= update(other, words, 0);
        }
        [total, bytes.join("")].join();
        "#,
        "65280,00000000",
    );
    assert!(stats.entries > 200 && stats.exits < 5, "{stats:?}");
}

#[test]
fn sloppy_arrow_tail_returns_keep_each_recursive_frame() {
    let stats = differential_with_setup(
        r#"
        const f = n => n <= 0 ? 0 : f(n - 1);
        function local(n) {
            const step = k => k <= 0 ? 0 : step(k - 1);
            return step(n);
        }
        let entered = 0, finished = 0;
        const run = () => { entered++; Math.sqrt(4); finished++; return run(); };
        for (let i = 0; i < 64; ++i) {
            f(4);
            local(4);
            try { run(); } catch (e) { if (!(e instanceof RangeError)) throw e; }
        }
        entered = finished = 0;
        const errors = [];
        try { f(600); } catch (e) { errors.push(e.name); }
        try { local(600); } catch (e) { errors.push(e.name); }
        try { run(); } catch (e) { errors.push(e.name); }
        [errors.join(), entered, finished].join("|");
        "#,
        "RangeError,RangeError,RangeError|31|30",
        |ctx| ctx.runtime_limits_mut().set_recursion_limit(32),
    );
    assert!(stats.entries > 64 && stats.direct > 0, "{stats:?}");
}

#[test]
fn strict_arrow_tail_calls_can_reuse_the_frame() {
    let stats = differential_with_setup(
        r#"
        "use strict";
        const f = n => n <= 0 ? 7 : f(n - 1);
        function local(n) {
            const step = k => k <= 0 ? 8 : step(k - 1);
            return step(n);
        }
        for (let i = 0; i < 64; ++i) { f(4); local(4); }
        [f(600), local(600)].join();
        "#,
        "7,8",
        |ctx| ctx.runtime_limits_mut().set_recursion_limit(32),
    );
    assert!(stats.entries > 64, "{stats:?}");
}

#[test]
fn arrow_call_bind_and_direct_eval_keep_lexical_this() {
    let stats = differential(
        r#"
        function factory() { return x => this.base + x; }
        const arrow = factory.call({base: 10});
        const bound = arrow.bind({base: -1}, 3);
        function strictFactory() {
            "use strict";
            return x => x < 0 ? eval("this") : x + 1;
        }
        const read = strictFactory.call(17);
        let sum = 0;
        for (let i = 0; i < 128; ++i) sum += arrow.call(42, i) + bound() + read(i);
        [sum, arrow.call(42, 4), bound.call(null), read.call(42, -1)].join();
        "#,
        "19328,14,13,17",
    );
    assert!(stats.entries > 100, "{stats:?}");
}

#[test]
fn typed_array_stores_respect_exotic_keys_and_symbol_conversion() {
    let stats = differential(
        r#"
        let sets = 0;
        class Bytes extends Uint8Array {
            set 0(x) { ++sets; }
            set 1(x) { ++sets; }
            set extra(x) { sets += x; }
        }
        function put(a, key, x) { "use strict"; return a[key] = x; }
        const bytes = new Bytes(1);
        for (let i = 0; i < 128; ++i) put(bytes, 0, i);
        put(bytes, 1, 21);
        put(bytes, "extra", 3);
        const empty = Object.freeze(new Uint8Array(0));
        const result = put(empty, 0, 77);
        let errors = 0;
        for (const view of [bytes, empty]) {
            try { put(view, 0, Symbol()); } catch (e) { errors += e instanceof TypeError; }
        }
        [bytes[0], bytes[1], sets, Object.isFrozen(empty), result, empty[0], errors].join();
        "#,
        "127,,3,true,77,,2",
    );
    assert!(stats.entries > 100, "{stats:?}");
}

#[test]
fn typed_array_graph_clamps_unboxed_i32_stores() {
    let stats = differential(
        r#"
        function put(a, x) { a[0] = x | 0; return a[0]; }
        const a = new Uint8ClampedArray(1);
        let sum = 0;
        for (let i = 0; i < 512; ++i) sum += put(a, i - 128);
        [sum, put(a, -2147483648), put(a, 2147483647)].join();
        "#,
        "65280,0,255",
    );
    assert!(stats.entries > 500 && stats.exits < 5, "{stats:?}");
}

#[test]
fn packed_splice_slice_and_discard_respect_species_and_holes() {
    differential(
        r#"
        function edit(a, start, count) {
            const copy = a.slice(-4, 99);
            const removed = copy.splice(start, count, 8, 9);
            copy.splice(-1, 1);
            return removed.join() + ":" + copy.join();
        }
        let a = [0,1,2,3,4];
        for (let i=0; i<64; ++i) edit(a, 1, 1);
        let out = [edit(a, -3, 99), edit(a, 99, -2), edit(a, -100, 0), a.join()];
        delete a[2];
        out.push(edit(a, 0, 3));
        let calls = 0;
        class Sub extends Array {
            static get [Symbol.species]() { ++calls; return Sub; }
        }
        out.push(edit(new Sub(0,1,2,3,4), 1, 2), calls);
        let b = [1,2,3];
        Object.defineProperty(b, "length", {writable:false});
        try { b.splice(1, 1); } catch (e) { out.push(e.name, b.join()); }
        out.join("|");
        "#,
        "2,3,4:1,8|:1,2,3,4,8|:8,9,1,2,3|0,1,2,3,4|1,,3:8,9|2,3:1,8,9|3|TypeError|1,3,",
    );
}

#[test]
fn megamorphic_own_slots_revalidate_layout_and_prototype_changes() {
    differential(
        r#"
        function update(o) { "use strict"; o.x = o.x + 1; return o.x; }
        const a = Array.from({length:32}, (_,i)=>({["k"+i]:1,x:i,keep:45}));
        for (let i=0; i<512; ++i) update(a[i&31]);
        let o = a[3], out = [update(o)];
        delete o.x;
        let written = 0;
        Object.setPrototypeOf(o, {get x(){return 70}, set x(v){written=v}});
        out.push(update(o), written, o.keep);
        Object.defineProperty(o, "x", {value:4, writable:false});
        try {update(o)} catch(e) {out.push(e.name)}
        Object.defineProperty(a[7],"x",{get(){return 8},set(v){written=v}});
        out.push(update(a[7]), written, update(a[11]));
        out.join(",");
        "#,
        "20,70,71,45,TypeError,8,9,28",
    );
}

#[test]
fn loop_concat_preserves_shared_prefixes_and_widens() {
    super::graph::UNIQUE_APPENDS.set(0);
    super::graph::INLINE_APPENDS.set(0);
    differential(
        r#"
        function build(s, suffix, n) {
            let saved = s;
            for (let i=0; i<n; ++i) {
                if (i === 48) saved = s;
                s = s + suffix;
            }
            return saved + ":" + s;
        }
        function grow(n) {
            let s = "";
            for(let i=0; i<n; ++i) s = s + "a";
            return s;
        }
        // Three-byte suffixes use the general unique-owner helper.
        function triples(n) {
            let s = "";
            for(let i=0; i<n; ++i) s = s + "abc";
            return s;
        }
        for (let i=0; i<48; ++i) {grow(96); triples(96); build("","x",96)}
        const prefix = grow(80);
        const wide = build(prefix,"Ω",55);
        [prefix.length, wide.length, wide.indexOf(":"), wide.charCodeAt(80),
          wide.charCodeAt(208), wide.charCodeAt(209), grow(512).length, triples(123).length].join(",");
        "#,
        "80,264,128,937,97,937,512,369",
    );
    assert!(super::graph::UNIQUE_APPENDS.get() > 0);
    assert!(super::graph::INLINE_APPENDS.get() > 0);
}

#[test]
fn non_deferred_literal_widens_shared_slots_before_direct_stores() {
    use crate::object::shape::shared_shape::SlotRep;

    for (rep, initial, read, changed, expected) in [
        (
            SlotRep::Object,
            "new A(7)",
            "o.a.v",
            "42",
            "7,undefined,1,7",
        ),
        (SlotRep::Int32, "7", "o.a + 1", "'hi'", "8,hi1,1,8"),
    ] {
        let mut context = Context::builder().jit(true).build().unwrap();
        crate::jit::configure_for_tests(&mut context, true);
        // Keep both warmups and the changed call in the same script as the
        // callees so they pass the optimizer's active-runnable guard.
        context
            .register_global_builtin_callable(
                js_string!("checkSlots"),
                1,
                NativeFunction::from_copy_closure(move |_, args, _| {
                    let seed = args[0].as_object().unwrap();
                    let shape = seed.borrow().shape().to_shared().unwrap();
                    if let Some(made) = args.get(1) {
                        assert_eq!(
                            made.as_object().unwrap().borrow().shape().to_addr_usize(),
                            shape.to_addr_usize()
                        );
                        assert_eq!(shape.slot_rep(0), SlotRep::Any);
                        assert_eq!(shape.slot_rep(1), SlotRep::Any);
                    } else {
                        assert_eq!(shape.slot_rep(0), rep);
                        if rep == SlotRep::Object {
                            assert!(shape.stable_slot_shape(0).is_some());
                        }
                    }
                    Ok(JsValue::undefined())
                }),
            )
            .unwrap();
        let source = format!(
            "class A {{ constructor(v) {{ this.v = v; }} }}
             const seed = {{ a: {initial}, b: {{ z: 1 }} }};
             function read(o) {{ return {read}; }}
             function make(v) {{ return {{ a: v, b: {{ z: 1 }} }}; }}
             for (let i = 0; i < 80; ++i) read(seed);
             checkSlots(seed);
             // The nested literal prevents deferral. Slots must already be
             // widened before make receives its first input of a new type.
             let made;
             for (let i = 0; i < 80; ++i) made = make(seed.a);
             checkSlots(seed, made);
             const other = make({changed});
             [read(seed), String(read(other)), other.b.z, read(seed)].join();"
        );
        let result = context.eval(Source::from_bytes(&source)).unwrap();
        let stats = context.jit_stats().unwrap().optimizing;
        assert!(stats.compiled >= 2 && stats.entries > 100, "{stats:?}");
        assert_eq!(
            result.as_string().unwrap().to_std_string_escaped(),
            expected
        );
    }
}

#[test]
fn deferred_literal_preserves_all_fields_when_a_middle_expression_deopts() {
    differential(
        r#"
        function make(value, ref) {
            return {a:ref,b:1,c:"saved",d:value+1,e:ref,f:6,g:7,h:value+2};
        }
        function one(value) {return {only:value+1}}
        let ref = {v:23};
        for(let i=0;i<80;++i) {make(i,ref); one(i)}
        let calls = 0, odd = {valueOf(){return 10 + ++calls}};
        let o = make(odd,ref), single = one(odd);
        [Object.keys(o).join(""),o.a.v,o.b,o.c,o.d,o.e===ref,o.f,o.g,o.h,single.only,calls].join();
        "#,
        "abcdefgh,23,1,saved,12,true,6,7,14,14,3",
    );
}

#[test]
fn self_inlining_keeps_the_exact_first_failing_depth() {
    let source = r#"
        function fib(n) {
            if (n < 2) return n;
            return fib(n - 1) + fib(n - 2);
        }
        let out = [];
        for(let i=0; i<32; ++i) fib(3);
        for(let i=4; i<=15; ++i) {
            try { out.push(fib(i)); } catch(e) { out.push(e.name); }
        }
        out.join();
    "#;
    // Adjacent limits on either side of several complete interpreter
    // frames expose even a single extra argument slot on a resumed call.
    let limits = [(10, 4096), (11, 4096)]
        .into_iter()
        .chain((61..=83).map(|stack| (128, stack)));
    for (depth, stack) in limits {
        let setup = |ctx: &mut Context| {
            ctx.runtime_limits_mut().set_recursion_limit(depth);
            ctx.runtime_limits_mut().set_stack_size_limit(stack);
        };
        let mut reference = Context::builder().jit(false).build().unwrap();
        setup(&mut reference);
        let expected = reference
            .eval(Source::from_bytes(source))
            .unwrap()
            .as_string()
            .unwrap()
            .to_std_string_escaped();
        assert!(
            expected.starts_with("3,") && expected.contains("RangeError"),
            "depth {depth}, stack {stack}, {expected}"
        );
        differential_with_setup(source, &expected, setup);
    }
}

#[test]
fn dense_callback_guards_and_arithmetic_exits() {
    let mut context = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut context, true);
    let source = r#"
        const a=Array.from({length:512},(_,i)=>i);
        function plus(x,i) { return x+i+1; }
        const positive = x=>x>255;
        function run() {
            const result=a.map(plus);
            const kept=a.filter(positive);
            a.forEach(plus);
            return [result[0],result[511],kept.length,kept[0]].join();
        }
        for(let i=0;i<32;i++)run();
        const normal=run();
        a[400]=2147483647;
        let overflow=a.map(plus)[400];
        const mul=x=>x*-1;
        for(let i=0;i<16;i++)a.map(mul);
        [normal,overflow,Object.is(a.map(mul)[0],-0)].join();
    "#;
    let value = context.eval(Source::from_bytes(source)).unwrap();
    assert_eq!(
        value.as_string().unwrap().to_std_string_escaped(),
        "1,1023,256,256,2147484048,true"
    );
    let entries = context
        .with_jit_backend(|backend| {
            backend
                .optimizing
                .as_ref()
                .unwrap()
                .callbacks
                .values()
                .flatten()
                .count()
        })
        .unwrap();
    assert!(
        entries >= 2,
        "expected native arithmetic and comparison callbacks, got {entries}"
    );
}

#[test]
fn dense_callbacks_observe_mutation_holes_species_and_abrupt_completion() {
    differential(
        r#"
        const a=Array.from({length:300},(_,i)=>i);
        const f=x=>x+1;
        for(let i=0;i<24;i++)a.map(f);
        delete a[5];
        const hole=a.map(f);
        const proto=Object.create(Array.prototype);
        Object.defineProperty(proto,5,{get(){return 40;}});
        Object.setPrototypeOf(a,proto);
        const inherited=a.map(f)[5];
        let seen=0;
        const changed=a.map(function(v,k,source){
            if(k===0){source[1]=this.x;source.length=10;}
            seen++; return v;
        },{x:91});
        let speciesCalls=0;
        class Derived extends Array {
            static get [Symbol.species](){speciesCalls++;return class {constructor(n){this.n=n;}};}
        }
        const b=new Derived(...Array.from({length:300},(_,i)=>i));
        const custom=b.map(f);
        const filtered=b.filter(x=>x<2);
        let failed="";
        try{b.forEach((x,i)=>{if(i===123)throw i;});}catch(e){failed=String(e);}
        [5 in hole,inherited,seen,changed.length,changed[1],10 in changed,speciesCalls,
         custom.n,custom[299],filtered.n,filtered[1],failed].join();
    "#,
        "false,41,10,300,91,false,2,300,300,0,1,123",
    );
}

#[test]
fn empty_arrays_keep_realm_shape_and_indexed_semantics_after_collection() {
    differential_with_setup(
        r#"
        function make(flag){return flag?[]:new Array();}
        let saved=[];
        for(let i=0;i<100;i++){const a=make(i&1);a.push({v:i});saved.push(a);}
        collectNow();
        let calls=0;
        Object.defineProperty(Array.prototype,0,{configurable:true,set(v){calls+=v;}});
        const a=make(true), b=make(false);
        a[0]=2; b[0]=3;
        delete Array.prototype[0];
        const original=Array;
        Array=function(){return {marker:73};};
        const c=make(false), d=make(true);
        Array=original;
        [a.length,b.length,c.marker,Array.isArray(d),calls,saved[99][0].v,saved[0]!==saved[2]].join();
    "#,
        "0,0,73,true,5,99,true",
        |context| {
            context
                .register_global_builtin_callable(
                    js_string!("collectNow"),
                    0,
                    NativeFunction::from_copy_closure(|_, _, _| {
                        boa_gc::force_collect();
                        Ok(JsValue::undefined())
                    }),
                )
                .unwrap();
        },
    );
}

#[test]
fn guarded_call_inline_preserves_receiver_and_changes_target() {
    let stats = differential(
        r#"
        function plus(x){return this.n+x;}
        function times(x){return this.n*x;}
        function invoke(f,o,x){return f.call(o,x);}
        const receiver={n:9};
        let sum=0;
        for(let i=0;i<160;i++) sum+=invoke(i%2?plus:times,receiver,2);
        plus.call=function(){return 123;};
        [sum,invoke(plus,receiver,5),invoke(times,receiver,5)].join();
    "#,
        "2320,123,45",
    );
    assert!(stats.inlined > 0, "{stats:?}");
}

#[test]
fn short_latin1_literal_append_keeps_aliases_across_refills() {
    differential(
        r#"
        function grow(n,save){
            let s="", old="";
            for(let i=0;i<n;i++){
                if(i===save)old=s;
                s=s+"ab";
            }
            return old+":"+s;
        }
        function self(s,n){for(let i=0;i<n;i++)s=s+s;return s;}
        for(let i=0;i<30;i++){grow(100,49);self("xy",6);}
        const s=grow(512,80);
        [s.length,s.indexOf(":"),s.slice(158,165),s.slice(-5),self("xy",9).length].join();
    "#,
        "1185,160,ab:abab,babab,1024",
    );
}

#[test]
fn wide_deopt_keeps_upper_registers_after_coercion() {
    let mut source = String::from("function wide(x, y) {");
    for index in 0..48 {
        write!(&mut source, "let a{index}=x+{index};").unwrap();
    }
    source.push_str("let total=y+1;");
    for index in 0..48 {
        write!(&mut source, "total+=a{index};").unwrap();
    }
    source.push_str(
        "return total;} for(let i=0;i<48;i++)wide(i,1);String(wide(2,{valueOf(){return 7;}}));",
    );
    let stats = differential(&source, "1232");
    assert!(stats.entries > 20 && stats.exits > 0, "{stats:?}");
}

#[test]
fn constructor_constants_guard_identity_and_own_properties() {
    differential(
        r#"
        function Level(n) {this.value=n;}
        Level.DEFAULT=new Level(9);
        function read(){return Level.DEFAULT.value;}
        for(let i=0;i<64;i++)read();
        const a=read();
        Level.DEFAULT.value=17;
        const b=read();
        Level.DEFAULT=new Level(21);
        const c=read();
        let calls=0;
        Object.defineProperty(Level,"DEFAULT",{get(){calls++;return new Level(27);}});
        [a,b,c,read(),calls].join();
    "#,
        "9,17,21,27,1",
    );
}

#[test]
fn recursive_allocations_preserve_context_and_global_effects() {
    differential(
        r#"
        let writes=0;
        function chain(n, value){
            writes++;
            if(!n)return value;
            const link={value,n};
            return chain(n-1,link);
        }
        for(let i=0;i<64;i++)chain(10,null);
        const list=chain(128,null);
        [writes,list.n,list.value.n,list.value.value.n].join();
    "#,
        "833,1,2,3",
    );
}

#[test]
fn dense_callback_respects_new_iteration_limit_after_warmup() {
    use crate::error::{EngineError, RuntimeLimitError};

    let mut context = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut context, true);
    context
        .eval(Source::from_bytes(
            r#"
            const dense = Array.from({length:512}, (_, i) => i);
            function run(){ return dense.map(x=>x+1); }
            for (let i=0;i<32;i++) run();
            "#,
        ))
        .unwrap();
    context.runtime_limits_mut().set_loop_iteration_limit(3);
    let error = context.eval(Source::from_bytes("run()")).unwrap_err();
    assert_eq!(
        error.as_engine(),
        Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
    );
}

#[test]
fn recursive_allocations_stop_before_the_same_side_effect_at_tight_limits() {
    let source = r#"
        let writes=0;
        function walk(n, tail) {
            ++writes;
            if (!n) return tail;
            const node = {n, tail};
            return walk(n-1, node);
        }
        for (let i=0;i<48;i++) walk(2,null);
        let out=[];
        for(let n=4;n<=15;n++){
            writes=0;
            try { out.push(walk(n,null).n); } catch(e){ out.push(e.name); }
            out.push(writes);
        }
        out.join();
    "#;
    for limit in [9, 10, 11] {
        let setup = |ctx: &mut Context| ctx.runtime_limits_mut().set_recursion_limit(limit);
        let mut reference = Context::builder().jit(false).build().unwrap();
        setup(&mut reference);
        let expected = reference
            .eval(Source::from_bytes(source))
            .unwrap()
            .as_string()
            .unwrap()
            .to_std_string_escaped();
        assert!(expected.starts_with("1,5,") && expected.contains("RangeError"));
        differential_with_setup(source, &expected, setup);
    }
}

#[test]
fn wide_registers_survive_a_materialized_call_and_collection() {
    let mut source = String::from("function wide(x) {");
    for index in 0..48 {
        write!(&mut source, "let a{index}=x+{index};").unwrap();
    }
    source.push_str("let total=visit();");
    for index in 0..48 {
        write!(&mut source, "total+=a{index};").unwrap();
    }
    source.push_str("return total;} for(let i=0;i<32;i++)wide(i);String(wide(3));");
    let stats = differential_with_setup(&source, "1279", |context| {
        context
            .register_global_builtin_callable(
                js_string!("visit"),
                0,
                NativeFunction::from_copy_closure(|_, _, _| {
                    boa_gc::force_collect();
                    Ok(JsValue::from(7))
                }),
            )
            .unwrap();
    });
    assert!(
        stats.entries > 10 && stats.materialized_calls > 0,
        "{stats:?}"
    );
}

#[test]
fn dense_callbacks_preserve_js_types_and_non_integer_results() {
    differential(
        r#"
        const dense = Array.from({length:320},(_,i)=>i-10);
        const check = x=>x<0;
        const bits = (x,i)=>(x<<i)^(i>>x);
        const owner = {delta:9};
        function add(x){return this.delta+x;}
        const proxy = new Proxy(bits, { apply(f,t,args){return args[1]+10;} });
        function run() {
            let bools = dense.map(check);
            let out = dense.map(bits);
            let keep = dense.filter(check);
            return [typeof bools[0],bools[10],keep.length,keep[9],out[10],out[32],
                    dense.map(add, owner)[0],dense.map(proxy)[11],
                    dense.map((x,i,a)=>a[319-i])[0]].join();
        }
        for(let i=0;i<32;i++)run();
        run();
        "#,
        "boolean,false,10,-1,10,22,-1,21,309",
    );
}

#[test]
fn deferred_literal_elided_method_guard_restores_callee_and_object() {
    super::graph::LITERAL_EXIT_PREFIX.set(None);
    super::graph::FORCE_LITERAL_ARM_MISS.set(true);
    let stats = differential(
        r#"
        function Box(n) { this.n = n; }
        Box.prototype.read = function(x) { return this.n + x; };
        function make(box, x) { return {a: 1, b: box.read(x), c: 3}; }
        const box = new Box(7);
        let sum = 0;
        for (let i = 0; i < 80; ++i) {
            const obj = make(box, i);
            sum += obj.a + obj.b + obj.c;
        }
        String(sum);
        "#,
        "4040",
    );
    super::graph::FORCE_LITERAL_ARM_MISS.set(false);
    assert_eq!(super::graph::LITERAL_EXIT_PREFIX.get(), Some(1));
    assert!(stats.exits > 0 && stats.inherited_loads > 0, "{stats:?}");
}

#[test]
fn deferred_literal_exit_observes_only_the_completed_prefix() {
    use crate::object::shape::shared_shape::SlotRep;

    super::graph::LITERAL_EXIT_PREFIX.set(None);
    let mut context = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut context, true);
    let result = context
        .eval(Source::from_bytes(
            r#"
        let calls = 0;
        const source = {get n() { ++calls; return 7; }};
        function may_bail(x) { return x < 0 ? source.n : x + 1; }
        function make(x) { return {a: 1, b: may_bail(x), c: 3}; }
        for (let i = 0; i < 100; ++i) make(i);
        // The same int32 input type gets past entry guards. The cold
        // accessor requires the interpreter inside the inlined callee.
        const o = make(-1);
        if (calls !== 1 || Object.keys(o).join() !== "a,b,c" ||
            o.a !== 1 || o.b !== 7 || o.c !== 3) throw Error("bad literal");
        o;
    "#,
        ))
        .unwrap();
    let stats = context.jit_stats().unwrap().optimizing;
    assert_eq!(
        super::graph::LITERAL_EXIT_PREFIX.get(),
        Some(1),
        "{stats:?}"
    );
    let shape = result
        .as_object()
        .unwrap()
        .borrow()
        .shape()
        .to_shared()
        .unwrap();
    for i in 0..3 {
        assert_eq!(shape.slot_rep(i), SlotRep::Int32);
    }
}

#[test]
fn sparse_filter_releases_unused_dense_capacity() {
    use crate::object::IndexedPropertiesRef;
    let mut context = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut context, true);
    let result = context
        .eval(Source::from_bytes(
            r#"
        const input = Array.from({length: 16384}, (_, i) => i);
        function select() { return input.filter(x => x < 2); }
        for (let i = 0; i < 16; ++i) select();
        select();
    "#,
        ))
        .unwrap();
    let object = result.as_object().unwrap();
    let array = object.borrow();
    let IndexedPropertiesRef::DenseI32(values) = array.properties().indexed_properties().as_ref()
    else {
        panic!("expected dense integers");
    };
    assert_eq!(values.as_slice(), &[0, 1]);
    assert!(values.capacity() < 8192);
}

#[test]
fn lean_self_entry_dirty_write_does_not_reuse_stale_primary_holder() {
    differential(
        r#"
        var g = 1;
        let f = function (a, b) {
            g = g + 1;
            if (a <= 0) return g;
            if (a === 2) {
                b.p0 = 1; b.p1 = 1; b.p2 = 1; b.p3 = 1;
                b.p4 = 1; b.p5 = 1; b.p6 = 1; b.p7 = 1;
                b.p8 = 1; b.p9 = 1; b.p10 = 1; b.p11 = 1;
                b.p12 = 1; b.p13 = 1; b.p14 = 1; b.p15 = 1;
            }
            return f(a - 1, b);
        };
        for (let i = 0; i < 40; ++i) {
            f(2, {});
        }
        const before = g;
        const after = f(2, globalThis);
        [after - before, g - before, globalThis.p15].join(":");
        "#,
        "3:3:1",
    );
}

#[test]
fn boxed_baseline_write_invalidates_folded_enum_instance_property() {
    differential(
        r#"
        function Color(v) { this.x = v; }
        Color.RED = new Color(1);
        function read() { return Color.RED.x; }
        function mutate(o, v) { try { o.x = v; } catch (e) {} }
        const dummy = new Color(0);
        for (let i = 0; i < 500; ++i) read();
        for (let i = 0; i < 500; ++i) mutate(dummy, i);
        const a = read();
        mutate(Color.RED, 99);
        const b = read();
        mutate(Color.RED, 1);
        const c = read();
        [a, b, c].join(":");
        "#,
        "1:99:1",
    );
}

#[test]
fn dense_callback_respects_active_borrows_and_exclusive_callback_borrow() {
    use crate::object::builtins::JsFunction;

    let mut context = Context::builder().jit(true).build().unwrap();
    crate::jit::configure_for_tests(&mut context, true);
    let probe_borrow = NativeFunction::from_fn_ptr(|_this, args, ctx| {
        let cb = args[0].as_object().expect("callback");
        let _exclusive = cb.borrow_mut();
        let ran = ctx.with_integer_callback(&cb, |_, _| Some(())).is_some();
        Ok(JsValue::from(ran))
    });
    context
        .register_global_builtin_callable(js_string!("probeExclusiveCallback"), 1, probe_borrow)
        .unwrap();
    context
        .eval(Source::from_bytes(
            r#"
            var dense = Array.from({ length: 512 }, (_, i) => i);
            function plus(x, i) { return x + i + 1; }
            function run() { return dense.map(plus)[511]; }
            const small = [0, 1, 2, 3];
            for (let i = 0; i < 64; ++i) small.map(plus);
            if (probeExclusiveCallback(plus) !== false) {
                throw new Error("exclusive callback borrow must decline integer callback");
            }
            "#,
        ))
        .unwrap();
    let dense = context
        .global_object()
        .get(js_string!("dense"), &mut context)
        .unwrap()
        .as_object()
        .unwrap();
    let run = JsFunction::from_object(
        context
            .global_object()
            .get(js_string!("run"), &mut context)
            .unwrap()
            .as_object()
            .unwrap(),
    )
    .unwrap();
    let callback_count = |ctx: &Context| {
        ctx.with_jit_backend(|backend| {
            backend
                .optimizing
                .as_ref()
                .unwrap()
                .callbacks
                .values()
                .flatten()
                .count()
        })
        .unwrap()
    };
    assert_eq!(callback_count(&context), 0);
    {
        let _shared = dense.borrow();
        assert!(boa_gc::jit::has_active_borrows());
        assert_eq!(
            run.call(&JsValue::undefined(), &[], &mut context).unwrap(),
            JsValue::from(1023)
        );
        assert_eq!(callback_count(&context), 0);
    }
    assert!(!boa_gc::jit::has_active_borrows());
    assert_eq!(
        run.call(&JsValue::undefined(), &[], &mut context).unwrap(),
        JsValue::from(1023)
    );
    assert_eq!(callback_count(&context), 1);
}

#[test]
fn loop_literals_preserve_the_last_instance_and_all_escaping_aliases() {
    let stats = differential(
        r#"
        function latest(n) {
            let value;
            for (let i = 0; i < n; i++) value = {x: i, y: i + 1, z: i + 2};
            return value;
        }
        function last(n, skip) {
            let value;
            for (let i = 0; i < n; i++) {
                if (i === skip) continue;
                value = { x: i, y: i + 1, z: i + 2 };
            }
            return value;
        }
        function retain(n, save) {
            let a, b, original;
            for (let i = 0; i < n; i++) {
                if (i === save) original = b;
                a = { x: i, y: i + 1 };
                b = a;
            }
            return [original, b];
        }
        function publish(n, sink) {
            let value;
            for (let i = 0; i < n; i++) {
                value = { x: i, y: i + 1 };
                if (i === 3) sink[0] = value;
            }
            return value;
        }
        for (let t = 0; t < 40; t++) {
            latest(12); last(12, 10); retain(12, 7); publish(12, []);
        }
        let first = last(4097, 4096), second = last(8, -1);
        let long = latest(4097), short = latest(12);
        let pair = retain(4097, 8), sink = [], final = publish(4097, sink);
        [first.x, first.y, first.z, first === second, second.x, last(0, 0),
         pair[0] === pair[1], pair[0].x, pair[1].x,
         sink[0] === final, sink[0].x, final.y, long.x, short.y, long === short].join(',');
        "#,
        "4095,4096,4097,false,7,,false,7,4096,false,3,4097,4096,12,false",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn typed_lexical_load_rechecks_the_view_on_rebinding_and_detachment() {
    let stats = differential(
        r#"
        let view = new Int16Array([1, -2, 3]).subarray(1);
        function read(i) { return view[i]; }
        let result = 0;
        for (let i = 0; i < 100; i++) result += read(i & 1);
        const before = [read(0), read(2), read(-1)];
        view.buffer.transfer();
        const detached = read(0);
        view = new Uint32Array([4294967295]);
        const high = read(0);
        view = new Float32Array([NaN, -0]);
        const nan = read(0), zero = 1 / read(1);
        view = [42];
        [result, ...before, detached, high, nan, zero, read(0)].join(',');
        "#,
        "50,-2,,,,4294967295,NaN,-Infinity,42",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn recursive_direct_calls_revalidate_constructor_and_global_facts() {
    let stats = differential(
        r#"
        function Item() {}
        let item = new Item();
        var amount = 2;
        function recursive(value, depth) {
            if (depth === 0) return value instanceof Item ? amount : -1;
            return 1 + recursive(value, depth - 1);
        }
        function caller(value) { return recursive(value, 3) + recursive(value, 2); }
        let sum = 0;
        for (let i = 0; i < 120; i++) sum += caller(item);
        let primitive = caller(null);
        amount = 9;
        let changed = caller(item);
        Item.prototype = {};
        let stale = caller(item), fresh = caller(new Item());
        Object.defineProperty(Item, Symbol.hasInstance, {value: () => true});
        let custom = caller(0);
        [sum, primitive, changed, stale, fresh, custom].join(',');
        "#,
        "1080,3,23,3,23,23",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn fast_loop_exit_roots_unowned_global_and_lexical_strings_and_objects() {
    let stats = differential(
        r#"
        var gStr = "g".repeat(120) + "!";
        let lStr = "l".repeat(120) + "?";
        var gObj = { tag: "global-obj" };
        let lObj = { tag: "lexical-obj" };

        function readGlobalStr(n) {
            let out = "";
            for (let i = 0; i < n; i++) out = gStr;
            gStr = "x".repeat(120);
            for (let j = 0; j < 200; j++) ("churn" + j).repeat(16);
            return out.length + ":" + out[0] + out[out.length - 1];
        }

        function readLexicalStr(n) {
            let out = "";
            for (let i = 0; i < n; i++) out = lStr;
            lStr = "y".repeat(120);
            for (let j = 0; j < 200; j++) ("churn" + j).repeat(16);
            return out.length + ":" + out[0] + out[out.length - 1];
        }

        function readGlobalAndLexicalObj(n) {
            let a = null;
            let b = null;
            for (let i = 0; i < n; i++) {
                a = gObj;
                b = lObj;
            }
            gObj = { tag: "replaced-g" };
            lObj = { tag: "replaced-l" };
            let junk = [];
            for (let j = 0; j < 200; j++) junk.push({ j });
            return a.tag + "|" + b.tag + "|" + junk.length;
        }

        let res = "";
        for (let t = 0; t < 40; t++) {
            gStr = "g".repeat(120) + "!";
            lStr = "l".repeat(120) + "?";
            gObj = { tag: "global-obj" };
            lObj = { tag: "lexical-obj" };
            res = readGlobalStr(32) + "," + readLexicalStr(32) + "," + readGlobalAndLexicalObj(32);
        }
        res;
        "#,
        "121:g!,121:l?,global-obj|lexical-obj|200",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn store_indexed_dirty_write_invalidates_const_deps_for_lean_callee() {
    let stats = differential(
        r#"
        function readHole(a) {
            let v = a[0];
            return v === undefined ? -1 : v;
        }
        function mutateAndRead(target, holey) {
            target[0] = 42;
            return readHole(holey);
        }
        const scratch = [0];
        const holey = new Array(2);
        holey[1] = 7;
        let warm = 0;
        for (let i = 0; i < 120; i++) {
            warm += mutateAndRead(scratch, holey);
        }
        let afterProtoWrite;
        try {
            afterProtoWrite = mutateAndRead(Array.prototype, holey);
        } finally {
            delete Array.prototype[0];
        }
        warm + "," + afterProtoWrite + "," + mutateAndRead(scratch, holey);
        "#,
        "-120,42,-1",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn loop_global_lexical_and_named_inputs_root_outputs_across_gc() {
    let stats = differential(
        r#"
        let lexA = { tag: "lex-a" };
        let lexB = "s".repeat(96) + "!";
        var holder = { obj: { tag: "named-a" }, str: "n".repeat(96) + "?" };

        function scan(n) {
            let a = null;
            let b = "";
            let c = null;
            let d = "";
            for (let i = 0; i < n; i++) {
                a = lexA;
                b = lexB;
                c = holder.obj;
                d = holder.str;
            }
            lexA = { tag: "replaced-a" };
            lexB = "replaced-b";
            holder.obj = { tag: "replaced-c" };
            holder.str = "replaced-d";
            let churn = [];
            for (let j = 0; j < 200; j++) churn.push({ j });
            return a.tag + "|" + b.length + "|" + c.tag + "|" + d.length + "|" + churn.length;
        }

        let out = "";
        for (let t = 0; t < 24; t++) {
            lexA = { tag: "lex-a" };
            lexB = "s".repeat(96) + "!";
            holder.obj = { tag: "named-a" };
            holder.str = "n".repeat(96) + "?";
            out = scan(32);
        }
        out;
        "#,
        "lex-a|97|named-a|97|200",
    );
    assert!(
        stats.entries >= 10
            && stats.loop_compiled >= 1
            && stats.loop_entries >= 10
            && stats.loop_iterations >= 320
            && stats.exits == 0
            && stats.loop_exits == 0,
        "{stats:?}"
    );
}

#[test]
fn prefix_scan_rechecks_bounds_kind_binding_and_detachment() {
    super::loops::PREFIX_SCANS.set(0);
    let stats = differential(
        r#"
        let words = new Int32Array([0, -3, 42, 7, -3, 42, 7]).subarray(1);
        function run(a, b, n, start) {
            let total = 0;
            for (let k = 0; k < 32; k++) {
                let j = start;
                while (j < n + 1 && words[a + j] === words[b + j]) j++;
                total += j;
            }
            return total;
        }
        for (let i = 0; i < 20; ++i) run(0,3,2,0);
        const out = [run(0,3,2,0),run(0,3,-1,0),run(0,3,3,0),run(-1,0,2,0)];
        words[4] = -1;
        out.push(run(0,3,2,0),run(0,3,2,2));
        words.buffer.transfer();
        out.push(run(0,3,2,0));
        words = new Float64Array([NaN, 0, NaN, -0]);
        out.push(run(0,2,1,0),run(0,2,1,1));
        const buf = new ArrayBuffer(8, {maxByteLength: 16});
        words = new Int32Array(buf);
        out.push(run(0,1,0,0));
        buf.resize(4);
        out.push(run(0,1,0,0));
        let reads = 0;
        words = {get 0(){ reads++; return 1; }, 1: 2};
        out.push(run(0,1,0,0),reads);
        out.join(",");
        "#,
        "96,0,96,0,32,96,96,0,64,32,0,0,32",
    );
    assert!(stats.entries > 0, "{stats:?}");
    assert!(super::loops::PREFIX_SCANS.get() > 0, "{stats:?}");
}

#[test]
fn megamorphic_layout_collisions_preserve_neighboring_slots() {
    differential(
        r#"
        function visit(o) { "use strict"; o.x += 1; return o.x; }
        const list = Array.from({length: 260}, (_, i) => i & 1
            ? { ["p"+i]: i, x:i, guard:-i } : { x:i, guard:-i, ["q"+i]:i });
        let errors = 0;
        for (let j = 1; j <= 5; j++) {
            for (let i = 0; i < list.length; i++) {
                const o = list[i];
                if (visit(o) !== i+j || o.guard !== -i) errors++;
            }
        }
        const dict = list[0];
        for (let i=0; i<300; i++) dict["key"+i] = i;
        delete dict.key2;
        const before = visit(dict);
        Object.defineProperty(dict, "x", {value: 7, writable: false});
        try { visit(dict); } catch (e) { errors += e.name !== "TypeError"; }
        [errors,before,dict.x,dict.key299,visit(list[259])].join(",");
        "#,
        "0,6,7,299,265",
    );
}

#[test]
fn reusable_literals_with_live_virtuals_compact_loop_roots() {
    let stats = differential(
        r#"
        function Acc(a, b, c, d) {
            this.a = a;
            this.b = b;
            this.c = c;
            this.d = d;
        }
        function gcPoll(v) {
            let box = { v };
            return box.v;
        }
        function run(n, pollAt) {
            let acc = new Acc(0, 1, 2, 3);
            let anchor = { k: 0 };
            let last0 = null;
            let last1 = null;
            let sink = 0;
            for (let i = 0; i < n; i++) {
                if (i === pollAt) {
                    sink += gcPoll(1);
                }
                let t0 = { x: i, y: i + 1 };
                let t1 = { p: i + 2, q: i + 3 };
                let fresh = { ref: anchor, v: i };
                sink += fresh.v;
                last0 = t0;
                last1 = t1;
                if (i + 1 < n) {
                    last0 = null;
                    last1 = null;
                }
                acc.a += 1;
                acc.b += 2;
                acc.c += 3;
                acc.d += 4;
            }
            return acc.a + "," + acc.b + "," + acc.c + "," + acc.d
                + "," + last0.x + "," + last1.q + "," + sink;
        }

        for (let k = 0; k < 10; k++) {
            run(2, 1);
        }
        run(2300, 1025);
        "#,
        "2300,4601,6902,9203,2299,2302,2643851",
    );
    assert!(
        stats.compiled >= 1
            && stats.entries >= 4
            && stats.inlined >= 8
            && stats.constructor_calls == 0
            && stats.exits == 0
            && stats.loop_compiled == 0,
        "{stats:?}"
    );
}

#[test]
fn read_only_recursive_cycles_revalidate_callee_and_dependency_after_gc() {
    let stats = differential(
        r#"
        var scale = 2;
        function leaf(p) { return p.value * scale; }
        function ping(p,n) { if (n === 0) return leaf(p); return pong(p,n-1) + 1; }
        function pong(p,n) { if (n === 0) return leaf(p); return ping(p,n-1) + 2; }
        const p = {value:3, str:'a'.repeat(32)};
        for (let i=0; i<80; ++i) ping(p,8);
        const out = [ping(p,8)];
        scale = 5;
        out.push(ping(p,7));
        Object.defineProperty(p, 'value', {get(){return 4}});
        out.push(ping(p,8));
        pong = (arg, n) => arg.str.length+n;
        out.push(ping(p,8));
        out.join(',');
        "#,
        "18,25,32,40",
    );
    assert!(stats.direct > 0, "{stats:?}");
}

#[test]
fn consecutive_lexical_view_reads_stop_at_writes_calls_and_joins() {
    let stats = differential(
        r#"
        let words = new Int32Array([0, 3, 5, 7]).subarray(1);
        function read(i) {
            const x = words[i++];
            const y = words[i++];
            const z = words[i++];
            return x + y + z;
        }
        function mutate(i, detach) {
            const x = words[i++];
            if (detach) words.buffer.transfer();
            else words[i] = x + 10;
            return x + words[i];
        }
        function replace(){words = new Int16Array([21,22,23]);}
        function change(i) {
            const x = words[i++];
            replace();
            return x + words[i];
        }
        for(let k=0; k<100; ++k) read(0);
        const out = [read(0), read(1), mutate(0,false), read(0), mutate(0,true),
                     read(0)];
        words = new Int32Array([9,10,11]);
        out.push(change(0), read(0));
        out.join(',');
        "#,
        "15,NaN,16,23,NaN,NaN,31,66",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn lean_cycle_callee_field_rep_widening_revalidates_on_caller_reentry() {
    let stats = differential(
        r#"
        function Inner(v) { this.v = v; }
        function Outer(inner) { this.inner = inner; }
        function Box(child) { this.child = child; }

        function ping(o, n) {
            if (n <= 0) {
                return typeof o.inner === "object" && o.inner !== null ? o.inner.v : o.inner;
            }
            return pong(o, n - 1) + 1;
        }
        function pong(o, n) {
            if (n <= 0) {
                return typeof o.inner === "object" && o.inner !== null ? o.inner.v : o.inner;
            }
            return ping(o, n - 1) + 2;
        }
        function driver(box, o, count) {
            let acc = 0;
            for (let i = 0; i < count; i++) {
                acc += box.child.v + ping(o, 4);
            }
            return acc;
        }

        const box = new Box(new Inner(3));
        const o1 = new Outer(new Inner(10));
        const o2 = new Outer(new Inner(20));
        let warm = 0;
        for (let i = 0; i < 80; i++) {
            warm += driver(box, i & 1 ? o1 : o2, 4);
        }
        // Widen Outer.inner from SlotRep::Object(Inner) to a primitive outside `driver`,
        // leaving Box.child intact so `driver`'s own field_reps remain valid while
        // its `lean_cycle` callee's field_reps become stale.
        const widened = new Outer(new Inner(5));
        widened.inner = 42;
        const afterWiden = driver(box, widened, 4);
        warm + "," + afterWiden;
        "#,
        "7680,204",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn repeated_prefix_stops_before_changed_records_and_rechecks_the_target() {
    super::graph::REPEATED_PREFIXES.set(0);
    let stats = differential(
        r#"
        let data = new Int32Array([0, 5, 1, 7, 1, 7, 1, 7, 0, 0]).subarray(1);
        function group(runs) {
            let p = 1;
            let prev = 0;
            for (let i = 0; i < data[0]; i++) {
                const start = p;
                const n = data[p++];
                const end = p + n;
                let j = 0;
                if (prev) {
                    while (j < n + 1 && data[prev + j] === data[start + j]) j++;
                }
                if (j === n + 1) {
                    runs[runs.length - 1].size++;
                } else {
                    runs.push({ size: 1 });
                    prev = start;
                }
                p = end;
            }
            return runs.length + "/" + runs[0].size + "/" + runs[runs.length-1].size + "/" + p;
        }
        for (let k = 0; k < 40; k++) group([]);
        const out = [group([])];
        data[4] = 8;
        out.push(group([]));
        data[4] = 7;
        data[0] = 6;
        out.push(group([]));
        data[0] = 3;
        const nearLimit = [];
        nearLimit.push = function (item) { item.size = 2147483646; this[0] = item; };
        out.push(group(nearLimit));
        let x = 2147483647;
        const runs = [];
        runs.push = function (item) { this[0] = {get size(){return x}, set size(v){x=v}}; };
        out.push(group(runs));
        data.buffer.transfer();
        out.push(group([{size:5}]));
        data = new Float64Array([2, 1, NaN, 1, NaN]);
        out.push(group([]));
        out.join(",");
        "#,
        "2/3/2/9,4/1/2/9,3/3/1/NaN,1/2147483648/2147483648/7,1/2147483649/2147483649/7,1/5/5/1,2/1/1/5",
    );
    assert!(stats.entries > 0, "{stats:?}");
    assert!(super::graph::REPEATED_PREFIXES.get() > 0, "{stats:?}");
}

#[test]
fn live_materialization_checks_fields_in_insertion_order_after_widening() {
    let stats = differential(
        r#"
        function build(x, flip) {
            const p = {};
            if (flip) {
                p.y = 7;
                p.x = x;
            } else {
                p.x = x;
                p.y = 7;
            }
            p.z = x;
            return p;
        }
        const kept = [];
        for (let i = 0; i < 64; ++i) kept.push(build(i, i % 2));
        const ref = {value: 123};
        const a = build(ref, true);
        const b = build("owned" + kept.length, false);
        const c = build(-0, true);
        for (let i = 0; i < 500; ++i) build(i, i % 2);
        [Object.keys(a), a.x === ref, a.z.value, Object.keys(b), b.x, b.z,
         Object.is(c.x, -0), kept[3].x, kept[42].z].join("/");
        "#,
        "y,x,z/true/123/x,y,z/owned64/owned64/true/3/42",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn growing_virtual_load_never_speculates_heap_ic_slot_rep() {
    // Regression test for RayTrace `testIntersection`:
    // `best` starts as a growing virtual `Info` with `best.distance = 2097153`
    // (an Int32 whose IEEE-754 f64 bit pattern has low 32 bits `0x8000_0000`,
    // i.e. `-2147483648` if misread as Int32). When merged in a loop with an
    // inlined callee returning a growing virtual `info` that writes float
    // `distance` on one path and omits `distance` on an early return:
    // 1. `distance` is promoted to `FieldSlot::F64` (`forced_f64`), so `best.distance`
    //    stores `2097153.0_f64` (`0x4140_0000_8000_0000`).
    // 2. At `best.distance`, `distance` is not guaranteed own across all states,
    //    while the heap IC only ever observed `SlotRep::Int32` on `(color, distance)`.
    // 3. `value_types` must NOT fall through to the heap IC `SlotRep::Int32` for a
    //    virtual receiver, or downstream arithmetic/comparisons will `ireduce` the
    //    f64 bits to `-2147483648`.
    let stats = differential(
        r#"
        function Color(r) { this.r = r; }
        function Info() { this.color = new Color(0); }
        Info.prototype.isHit = false;
        Info.prototype.distance = null;
        Info.prototype.hitCount = 0;

        function Plane(d) { this.d = d; }
        Plane.prototype.intersect = function(v) {
            var info = new Info();
            if (v === 0) return info;
            var t = this.d / v;
            if (t <= 0) return info;
            info.isHit = true;
            info.distance = t;
            return info;
        };

        function Sphere(r) { this.r = r; }
        Sphere.prototype.intersect = function(v) {
            var info = new Info();
            if (v > this.r) {
                info.isHit = true;
                info.distance = v - this.r + 0.5;
            }
            return info;
        };

        function testIntersection(shapes, v) {
            var hits = 0;
            var best = new Info();
            best.distance = 2097153;
            for (var i = 0; i < shapes.length; i++) {
                var info = shapes[i].intersect(v);
                if (info.isHit && info.distance >= 0 && info.distance < best.distance) {
                    best = info;
                    hits++;
                }
            }
            best.hitCount = hits;
            return best;
        }

        // Also test a non-growing virtual object whose heap shape observed Int32,
        // then reads a widened field without going through the heap IC.
        function Box(x) { this.x = x; }
        function readVirtualBox(flag) {
            var b = new Box(2097153);
            if (flag) {
                b.x = 2097153.5;
            }
            return (b.x + 0) + ":" + (100 < b.x);
        }

        var shapes = [new Sphere(100), new Plane(43.42790938862906)];
        var out = [];
        for (var k = 0; k < 20; k++) {
            var res = testIntersection(shapes, k === 10 ? 0 : 2);
            out.push(res.isHit + ":" + res.hitCount + ":" + Math.round(res.distance * 100));
        }
        // Prime Box shape with Int32 before reading float/mixed on virtual Box.
        var heapBox = new Box(7);
        var primed = heapBox.x;
        var boxResults = [];
        for (var j = 0; j < 15; j++) {
            boxResults.push(readVirtualBox(j >= 6));
        }
        primed + "|" + out[0] + "|" + out[5] + "|" + out[10] + "|" + out[19] + "|" + boxResults[0] + "|" + boxResults[14];
        "#,
        "7|true:1:2171|true:1:2171|false:0:209715300|true:1:2171|2097153:true|2097153.5:true",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn fused_regexp_loop_does_not_tier_up_to_optimizing() {
    let source = r#"
        var tokenRe = /[a-zA-Z_$][a-zA-Z0-9_$]*|[0-9]+|[+\-*/=<>!&|]+/g;
        var chunk = "function alpha(x, y) { var total = x + y * 42; return total >= 100 ? total - 1 : total + 7; }\n";
        var code = "";
        for (var r = 0; r < 20; r++) code += chunk;

        function scanTokens(input) {
            tokenRe.lastIndex = 0;
            var matches = 0;
            var m;
            while ((m = tokenRe.exec(input)) !== null) {
                matches += m[0].length;
            }
            return matches;
        }

        var sum = 0;
        for (var call = 0; call < 12; call++) {
            sum += scanTokens(code);
        }
        sum;
    "#;

    let mut interp = Context::builder().jit(false).build().expect("interpreter");
    let expected = interp
        .eval(Source::from_bytes(source))
        .expect("interpreter eval")
        .to_string(&mut interp)
        .expect("interpreter string")
        .to_std_string_escaped();

    // Even with aggressive optimizing thresholds (tier-up on entry #1), a function
    // containing a baseline `FusedRegExpLoopMatch` must stay on the baseline JIT
    // rather than tiering up to optimizing (which does not fuse the RegExp loop
    // and would regress ~7x on call #3+).
    let mut ctx = optimizing_context();
    let actual = ctx
        .eval(Source::from_bytes(source))
        .expect("jit eval")
        .to_string(&mut ctx)
        .expect("jit string")
        .to_std_string_escaped();
    assert_eq!(actual, expected);

    let jit_stats = ctx.jit_stats().expect("jit stats");
    assert!(
        jit_stats.native_entries >= 10,
        "expected scanTokens calls 1..12 to run in baseline JIT, got {jit_stats:?}"
    );
    assert_eq!(
        jit_stats.optimizing.compiled, 0,
        "fused RegExp loop function must not be compiled by optimizing tier: {jit_stats:?}"
    );
}

#[test]
fn root_slots_only_objects_survive_call_release_and_loop_compaction_under_gc() {
    let stats = differential_with_setup(
        r#"
        function fetchFromUnique(holder) {
            // Reading from a unique-shape object hits `read` -> `RootSlots`, not `ObjectRoots`.
            const t = holder.target;
            holder.target = null;
            // Push >= 32 entries into `RootSlots` without pushing any `ObjectRoots`,
            // so `release_call_roots` invokes `runtime::release_call_roots` with `obj_count == object_base`.
            let acc = 0;
            for (let j = 0; j < 40; j++) {
                const s = holder.pad;
                acc += s.length;
            }
            if (acc === -1) return null;
            return t;
        }
        function fetchNoGc(holder) {
            const t = holder.target;
            holder.target = null;
            return t;
        }
        function callerRelease(n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const holder = { a: 1, target: { k: 42 + i }, pad: "pad_" + i };
                delete holder.a;
                const obj = fetchFromUnique(holder);
                // Force GC + overwrite nursery slots so any unrooted object is collected.
                collect();
                for (let g = 0; g < 32; g++) {
                    const trash = { x: g, y: g + 1 };
                    if (trash.x === -1) sum += trash.y;
                }
                sum += obj.k;

                const holder2 = { a: 1, target: { k: 100 + i } };
                delete holder2.a;
                const obj2 = fetchNoGc(holder2);
                collect();
                sum += obj2.k;
            }
            return sum;
        }
        function callerReleasePure(n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const holder = { a: 1, target: { k: 42 + i }, pad: "pad_" + i };
                delete holder.a;
                const obj = fetchFromUnique(holder);
                for (let g = 0; g < 64; g++) {
                    const trash = { x: g, y: g + 1 };
                    if (trash.x === -1) sum += trash.y;
                }
                sum += obj.k;

                const holder2 = { a: 1, target: { k: 100 + i } };
                delete holder2.a;
                const obj2 = fetchNoGc(holder2);
                for (let g = 0; g < 32; g++) {
                    const trash = { x: g, y: g + 3 };
                    if (trash.x === -1) sum += trash.y;
                }
                sum += obj2.k;
            }
            return sum;
        }
        function loopCompaction(n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const holder = { a: 1, target: { k: 7 + i }, pad: "loop_" + i };
                delete holder.a;
                const t = holder.target;
                holder.target = null;
                // Push > 1024 entries into `RootSlots` so `compact_loop_roots` runs while `t` is live.
                for (let j = 0; j < 1100; j++) {
                    const s = holder.pad;
                    if (s.length === 999) sum += 1;
                }
                collect();
                for (let g = 0; g < 32; g++) {
                    const trash = { x: g, y: g + 2 };
                    if (trash.x === -1) sum += trash.y;
                }
                sum += t.k;
            }
            return sum;
        }
        function loopCompactionPure(n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const holder = { a: 1, target: { k: 7 + i }, pad: "pure_" + i };
                delete holder.a;
                const t = holder.target;
                holder.target = null;
                for (let j = 0; j < 1100; j++) {
                    const s = holder.pad;
                    if (s.length === 999) sum += 1;
                }
                for (let g = 0; g < 64; g++) {
                    const trash = { x: g, y: g + 2 };
                    if (trash.x === -1) sum += trash.y;
                }
                sum += t.k;
            }
            return sum;
        }
        callerRelease(24) + "," + callerReleasePure(24) + "," + loopCompaction(8) + "," + loopCompactionPure(8);
        "#,
        "3960,3960,84,84",
        install_collector,
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn growing_virtual_merge_loss_materialization_guards_widened_field_rep() {
    let stats = differential(
        r#"
        function BoxFloat(a) {
            this.a = a;
        }
        function BoxObj(a) {
            this.a = a;
        }
        // Prime both `BoxFloat+{b}` and `BoxObj+{b}` shapes with `SlotRep::Int32` on `.b`.
        const primedFloat = new BoxFloat(1);
        primedFloat.b = 7;
        const primedObj = new BoxObj(1);
        primedObj.b = 7;

        function widenToFloat(primed, useVirtual, val) {
            let v = new BoxFloat(1);
            if (useVirtual) {
                v.b = val;
            }
            // Merge-loss materializes growing virtual `v` (`BoxFloat+{b}`) in this frame.
            const target = useVirtual ? v : primed;
            // Same-frame read on `BoxFloat+{b}.b` must see `FIELD_REP_GEN` bump when `val` is `1.5`.
            return target.b + 1;
        }

        function widenToObj(primed, useVirtual, val) {
            let v = new BoxObj(1);
            if (useVirtual) {
                v.b = val;
            }
            const target = useVirtual ? v : primed;
            const field = target.b;
            return typeof field === "object" ? field.k : field + 1;
        }

        const out = [];
        for (let i = 0; i < 20; i++) {
            out.push(widenToFloat(primedFloat, i % 2 === 1, 5));
            out.push(widenToObj(primedObj, i % 2 === 1, 5));
        }
        // Now widen `BoxFloat+{b}.b` from Int32 to Float (1.5) and `BoxObj+{b}.b` to Object in-frame.
        const rFloat = widenToFloat(primedFloat, true, 1.5);
        const rObj = widenToObj(primedObj, true, { k: 99 });
        [out[0], out[1], out[2], out[3], rFloat, rObj].join(",");
        "#,
        "8,8,6,6,2.5,99",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn wave7a_for_of_dense_arrays_mutations_deopts_and_iterator_close() {
    let stats = differential(
        r#"
        function sumI32(arr) {
            let s = 0;
            for (const x of arr) s += x;
            return s;
        }
        function sumF64(arr) {
            let s = 0;
            for (const x of arr) s += x;
            return s;
        }
        function sumObjs(arr) {
            let s = 0;
            for (const x of arr) s += x.v;
            return s;
        }
        function nestedBreak(a, b) {
            let s = 0;
            for (const x of a) {
                for (const y of b) {
                    if (y === 3) break;
                    s += x * 10 + y;
                }
            }
            return s;
        }
        function earlyReturn(arr, target) {
            let s = 0;
            for (const x of arr) {
                s += x;
                if (x === target) return s;
            }
            return -1;
        }
        function mutateDuringLoop(arr) {
            let s = 0;
            for (const x of arr) {
                s += x;
                if (x === 2) arr.push(10);
            }
            return s;
        }
        function shrinkDuringLoop(arr) {
            let s = 0;
            for (const x of arr) {
                s += x;
                if (x === 2) arr.length = 2;
            }
            return s;
        }
        const i32s = [1, 2, 3, 4, 5, 6, 7, 8];
        const f64s = [1.5, 2.5, 3.25, 4.75];
        const objs = [{ v: 1 }, { v: 2 }, { v: 3 }, { v: 4 }];
        let r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0;
        for (let i = 0; i < 64; i++) {
            r1 = sumI32(i32s);
            r2 = sumF64(f64s);
            r3 = sumObjs(objs);
            r4 = nestedBreak([1, 2], [1, 2, 3, 4]);
            r5 = earlyReturn(i32s, 4);
        }
        // Empty array, sparse array, non-array iterable (Set), and in-loop mutations:
        const rEmpty = sumI32([]);
        const sparse = [1, , 3];
        const rSparse = (() => {
            let out = "";
            for (const x of sparse) out += String(x) + ":";
            return out;
        })();
        const rSet = sumI32(new Set([10, 20, 30]));
        const rPush = mutateDuringLoop([1, 2, 3]);
        const rShrink = shrinkDuringLoop([1, 2, 3, 4]);

        // Monkey-patch %ArrayIteratorPrototype%.return and verify break calls it!
        const iterProto = Object.getPrototypeOf([][Symbol.iterator]());
        let returnCalls = 0;
        iterProto.return = function() {
            returnCalls++;
            return { value: undefined, done: true };
        };
        let rBreakWithReturn = 0;
        try {
            rBreakWithReturn = nestedBreak([1, 2], [1, 2, 3, 4]);
        } finally {
            delete iterProto.return;
        }
        [r1, r2, r3, r4, r5, rEmpty, rSparse, rSet, rPush, rShrink, rBreakWithReturn, returnCalls].join("|");
        "#,
        "36|12|10|66|10|0|1:undefined:3:|60|16|3|66|2",
    );
    assert!(stats.entries > 0, "{stats:?}");
}

#[test]
fn wave7a_dataview_object_assign_private_fields_and_collections() {
    let stats = differential(
        r#"
        // 1. DataView cached reads (LE, BE, dynamic LE, byteOffset, OOB, polymorphic)
        const buf = new ArrayBuffer(32);
        const dv1 = new DataView(buf, 4, 24);
        const dv2 = new DataView(buf, 8, 20);
        dv1.setInt32(0, 0x12345678, true);
        dv1.setInt32(4, -42, false);
        dv1.setFloat64(8, 3.5, true);
        dv1.setUint16(16, 0xabcd, false);
        function readDv(dv, le) {
            return dv.getInt32(0, true) + dv.getInt32(4, false) + dv.getFloat64(8, le) + dv.getUint16(16, false);
        }
        let dvSum = 0;
        for (let i = 0; i < 64; i++) {
            dvSum = readDv(dv1, true);
        }
        const dvPoly = readDv(dv2, true);
        let dvOob = "no";
        try { dv1.getInt32(22, true); } catch (e) { dvOob = e.name; }

        // 2. Object.assign cached multi-source transitions + overlapping keys + getters
        const srcA = { a: 1, b: 2 };
        const srcB = { b: 20, c: 30 };
        function merge(x, y) {
            return Object.assign({}, x, y);
        }
        let merged;
        for (let i = 0; i < 64; i++) {
            merged = merge(srcA, srcB);
        }
        let getterHits = 0;
        const srcGetter = { get c() { getterHits++; return 99; } };
        const mergedGetter = merge(srcA, srcGetter);

        // 3. Private fields: aliasing, load-store forwarding, object values
        class Counter {
            #x;
            #y;
            constructor(x, y) { this.#x = x; this.#y = y; }
            step(other, d) {
                const before = this.#x;
                other.#x = other.#x + d;
                // Must NOT return stale `before` when `other === this`!
                this.#y = this.#x + before;
                return this.#x + this.#y;
            }
            setObj(v) { this.#y = v; return this.#y; }
            has(o) { return #x in o; }
        }
        const c1 = new Counter(1, 0);
        const c2 = new Counter(10, 0);
        let privSame = 0, privDiff = 0;
        for (let i = 0; i < 64; i++) {
            c1.step(c2, 1);
            privSame = c1.step(c1, 2);
            privDiff = c2.step(c1, 3);
        }
        const privObj = c1.setObj({ k: 7 }).k;
        const privIn = c1.has(c2) && !c1.has({});

        // 4. Map/Set integer keys (-0 vs +0), WeakMap primitives, String/Array intrinsics
        const m = new Map();
        const s = new Set();
        const wm = new WeakMap();
        const keys = [];
        for (let i = 0; i < 256; i++) {
            m.set(i, i * 2);
            s.add(i);
            const o = { id: i };
            keys.push(o);
            wm.set(o, i + 1);
        }
        m.set(-0, 999);
        function checkCollections() {
            let acc = 0;
            for (let i = 0; i < 256; i++) {
                acc += m.get(i) + (s.has(i) ? 1 : 0) + wm.get(keys[i]);
            }
            return acc;
        }
        let colAcc = 0;
        for (let i = 0; i < 16; i++) colAcc = checkCollections();

        // 5. Array.sort integers, String.split/indexOf/slice, Array.join, Object.keys + obj[k]
        const nums = [5, -3, 0, 100, -100, 5, 2, 1];
        nums.sort((a, b) => a - b);
        function textWork(str, obj) {
            const parts = str.split(",");
            const idx = str.indexOf("gamma");
            const sub = str.slice(idx, idx + 5);
            const joined = parts.join("-");
            const ks = Object.keys(obj);
            let sum = 0;
            for (let i = 0; i < ks.length; i++) sum += obj[ks[i]];
            return sub + ":" + joined + ":" + sum;
        }
        let txt = "";
        const rec = { alpha: 1, beta: 2, gamma: 3 };
        for (let i = 0; i < 64; i++) txt = textWork("alpha,beta,gamma", rec);

        [
            dvSum,
            Number.isFinite(dvPoly),
            dvOob,
            merged.a + merged.b + merged.c,
            mergedGetter.c,
            getterHits,
            privSame,
            privDiff,
            privObj,
            privIn,
            colAcc,
            nums.join(","),
            txt,
        ].join("|");
        "#,
        "305463838.5|true|RangeError|51|99|1|952|222|7|true|99431|-100,-3,0,1,2,5,5,100|gamma:alpha-beta-gamma:6",
    );
    assert!(stats.entries > 0, "{stats:?}");
}
