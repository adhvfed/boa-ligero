use super::{
    differential, differential_with_setup, install_collecting_optimizer, optimizing_context,
};
use crate::{Source, js_string};

#[test]
fn nested_arrow_virtual_closure_lexical_this_distinct_closures() {
    let stats = differential(
        r#"
        function make(scale) {
            let cached = 0;
            const transform = n => {
                const add = k => this.offset + (n * scale + k);
                cached = (cached + add(5)) | 0;
                return cached;
            };
            return transform;
        }
        const left = make.call({ offset: 11 }, 3);
        const right = make.call({ offset: -3 }, 7);
        const poly = make.call({ extra: 1, offset: 5 }, 2);
        const boundLeft = left.bind({ offset: 999 });
        let result = 0;
        for (let i = 0; i < 120; ++i) {
            result = (result + left(i) - right(i) + poly.call({ offset: 777 }, i)) | 0;
        }
        [result, left.call({ offset: 888 }, 2), boundLeft(1), right(0)].join(",");
        "#,
        "-401720,23362,23381,50222",
    );
    assert!(
        stats.entries > 100 && stats.inlined > 0 && stats.materialized_calls == 0,
        "{stats:?}"
    );
}

#[test]
fn nested_arrow_lexical_this_derived_constructor_and_exclusions() {
    let stats = differential(
        r#"
        class Base {
            constructor(tag) { this.tag = tag; }
            get label() { return "B:" + this.tag; }
        }
        class Derived extends Base {
            constructor(tag, testUninit) {
                const direct = () => this.tag;
                const nested = n => {
                    const add = k => this.tag + n + k;
                    return add(2);
                };
                let preDirect = false, preNested = false;
                if (testUninit) {
                    try { direct(); } catch (e) { preDirect = e instanceof ReferenceError; }
                    try { nested(3); } catch (e) { preNested = e instanceof ReferenceError; }
                }
                const initAndRead = () => {
                    const finish = () => super(tag);
                    finish();
                    return this.tag;
                };
                const initVal = initAndRead();
                this.direct = direct;
                this.nested = nested;
                this.meta = () => [super.label, new.target === Derived].join("/");
                this.initCheck = [preDirect, preNested, initVal].join(":");
            }
        }
        const a = new Derived(10, false);
        const b = new Derived(20, false);
        let sum = 0;
        for (let i = 0; i < 64; ++i) {
            sum += a.direct.call({ tag: -1 }) + b.direct() + a.nested(i) + b.nested(i);
        }
        const c = new Derived(30, true);
        let getterHits = 0;
        const d = new Derived(0, false);
        Object.defineProperty(d, "tag", { get() { getterHits++; return 7; } });
        const afterDeopt = d.nested(1) + d.direct();
        let constructThrew = false;
        try { new a.direct(); } catch (e) { constructThrew = e instanceof TypeError; }
        [sum, c.initCheck, c.direct(), c.nested(4), c.meta(), afterDeopt, getterHits, constructThrew].join("|");
        "#,
        "8128|true:true:30|30|36|B:30/true|17|2|true",
    );
    assert!(stats.entries > 100 && stats.exits > 0, "{stats:?}");
}

#[test]
fn nested_arrow_lexical_this_enclosing_hosts_with_eval_and_tail_calls() {
    let stats = differential_with_setup(
        r#"
        function strictHost(x) {
            "use strict";
            const add = k => {
                const t = this;
                return typeof t + ":" + (t && typeof t === "object" ? t.v : String(t)) + ":" + (x + k);
            };
            return add(4);
        }
        function sloppyHost() {
            const read = () => this;
            const same = () => {
                const a = read();
                return a === this;
            };
            const r = read();
            const desc = r === globalThis ? "global" : r.v !== undefined ? r.v : r.valueOf();
            return same() + ":" + (r === globalThis) + ":" + typeof r + ":" + desc;
        }
        function multiLevel() {
            const mid = () => {
                const inner = () => this.v;
                return inner();
            };
            return mid();
        }
        function shadowedHost() {
            "use strict";
            const outer = () => {
                const mid = function () {
                    const inner = () => typeof this;
                    return inner();
                };
                return mid() + ":" + this.v;
            };
            return outer();
        }
        function withAndEvalHost() {
            eval("var injected = 2;");
            const decoy = { v: -999 };
            let fn;
            with (decoy) {
                fn = () => this.v + injected;
            }
            return fn;
        }
        function tailHost(n) {
            "use strict";
            const step = (k, acc) => k <= 0 ? acc : step(k - 1, acc + this.v);
            return step(n, 0);
        }
        let strictLast = "", sloppyLast = "", multiSum = 0, shadowLast = "", withSum = 0, tailSum = 0;
        const withObj = { v: 13 };
        const withFn = withAndEvalHost.call(withObj);
        const holder = { withFn, v: -1 };
        for (let i = 0; i < 64; ++i) {
            strictLast = strictHost.call({ v: 10 }, i);
            sloppyLast = sloppyHost.call({ v: 7 });
            multiSum += multiLevel.call({ v: 3 });
            shadowLast = shadowedHost.call({ v: 9 });
            with (holder) { withSum += withFn(); }
            tailSum += tailHost.call({ v: 2 }, 5);
        }
        [
            strictLast,
            strictHost.call(undefined, 1),
            strictHost.call(null, 1),
            strictHost.call(17, 1),
            strictHost.call("hi", 1),
            sloppyLast,
            sloppyHost.call(undefined),
            sloppyHost.call(null),
            sloppyHost.call(42),
            multiSum,
            shadowLast,
            withSum,
            tailSum,
            tailHost.call({ v: 3 }, 120),
        ].join("|");
        "#,
        "object:10:67|undefined:undefined:5|object:null:5|number:17:5|string:hi:5|true:false:object:7|true:true:object:global|true:true:object:global|true:false:object:42|192|undefined:9|960|640|360",
        |ctx| ctx.runtime_limits_mut().set_recursion_limit(32),
    );
    assert!(stats.entries > 100, "{stats:?}");
}

#[test]
fn arrow_lexical_this_cross_realm_global_this() {
    let mut context = optimizing_context();
    context
        .eval(Source::from_bytes("globalThis.realmTag = 'host';"))
        .expect("host tag");

    let foreign = context.create_realm().expect("foreign realm");
    let weak = foreign.global_object().downgrade();
    let parent = context.enter_realm(foreign);
    install_collecting_optimizer(&mut context);
    let foreign_fn = context
        .eval(Source::from_bytes(
            r#"
            globalThis.realmTag = "foreign";
            const direct = () => this.realmTag;
            const transform = n => {
                const add = k => this.realmTag + ":" + (n + k);
                return add(1);
            };
            for (let i = 0; i < 32; ++i) {
                direct();
                transform(i);
            }
            ({ direct, transform })
            "#,
        ))
        .expect("foreign closures");
    context.enter_realm(parent);

    context
        .register_global_property(
            js_string!("foreignApi"),
            foreign_fn,
            crate::property::Attribute::all(),
        )
        .expect("register foreignApi");
    let result = context
        .eval(Source::from_bytes(
            r#"
            let out = "";
            for (let i = 0; i < 64; ++i) {
                const a = foreignApi.direct.call({ realmTag: "wrong" });
                const b = foreignApi.transform.call({ realmTag: "wrong" }, i);
                out = a + "|" + b;
            }
            foreignApi = null;
            out
            "#,
        ))
        .expect("cross-realm eval");
    assert_eq!(
        result
            .as_string()
            .expect("string result")
            .to_std_string_escaped(),
        "foreign|foreign:64"
    );
    boa_gc::force_collect();
    assert!(
        weak.upgrade().is_none(),
        "foreign realm leaked after lexical-this arrow calls"
    );
}
