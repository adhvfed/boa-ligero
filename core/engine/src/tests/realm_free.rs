//! A Realm that nothing references must be freed by a collection, while the
//! [`Context`] that created it is still alive.

use std::cell::Cell;

use boa_gc::{Finalize, Trace};

use crate::{
    Context, JsData, JsResult, JsValue, Module, Source, builtins::promise::PromiseState,
    object::JsObject, realm::Realm,
};

thread_local! {
    /// The Realms in memory that `count_realm` counted, and the highest count.
    pub(crate) static REALMS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

struct CountedRealm;

impl Drop for CountedRealm {
    fn drop(&mut self) {
        let (count, highest) = REALMS.get();
        REALMS.set((count - 1, highest));
    }
}

/// Lives in the Realm's host data, so it is dropped with the Realm.
#[derive(Trace, Finalize, JsData)]
struct CountedRealmEntry {
    #[unsafe_ignore_trace]
    _count: CountedRealm,
}

/// Count `realm` until the garbage collector frees it.
pub(crate) fn count_realm(realm: &Realm) {
    let (count, highest) = REALMS.get();
    REALMS.set((count + 1, highest.max(count + 1)));
    realm.host_defined_mut().insert(CountedRealmEntry {
        _count: CountedRealm,
    });
}

pub(crate) fn live_realms() -> usize {
    REALMS.get().0
}

#[test]
fn boa_frees_a_realm_that_nothing_references() {
    REALMS.set((0, 0));
    let mut context = Context::default();
    for _ in 0..3 {
        count_realm(&context.create_realm().expect("create a Realm"));
    }
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
}

/// Create a counted Realm.
pub(crate) fn counted_realm(context: &mut Context) -> Realm {
    let realm = context.create_realm().expect("create a Realm");
    count_realm(&realm);
    realm
}

/// Run `source` as a script in `realm`.
pub(crate) fn run_in(context: &mut Context, realm: &Realm, source: &str) -> JsResult<JsValue> {
    let previous = context.enter_realm(realm.clone());
    let result = context.eval(Source::from_bytes(source));
    context.enter_realm(previous);
    result
}

/// Run the pending jobs of `context` with `realm` active.
pub(crate) fn run_jobs_in(context: &mut Context, realm: &Realm) {
    let previous = context.enter_realm(realm.clone());
    context.run_jobs().expect("run the jobs");
    context.enter_realm(previous);
}

pub(crate) const SCRIPT: &str = r#"
    function plain(a) { return a + 1; }
    class Base { constructor() { this.x = 1; } get y() { return 2; } static s() { return 3; } }
    class Derived extends Base { m() { return super.y + this.x; } }
    const closure = (() => { let n = 0; return () => ++n; })();
    function* gen() { yield 1; yield 2; }
    async function asyncFn() { await null; return 5; }
    const re = /a(b+)c/g;
    var results = [
        plain(1), new Derived().m(), closure(), [...gen()].join(), re.exec('xabbc')[1],
        'abc'.replace(/b/, 'x'), JSON.stringify({ a: [1, 2] }), new Map([[1, 2]]).size,
    ];
    var promise = asyncFn().then((v) => { results.push(v); });
    Promise.resolve(1).then(() => results.push('job'));
    results.join();
"#;

/// A Realm that ran script, including jobs, is freed when nothing references it.
#[test]
fn boa_frees_a_realm_that_ran_script() {
    REALMS.set((0, 0));
    let mut context = Context::default();
    for _ in 0..3 {
        let realm = counted_realm(&mut context);
        run_in(&mut context, &realm, SCRIPT).expect("run the script");
        run_jobs_in(&mut context, &realm);
    }
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
}

/// A Realm whose module was evaluated is freed when nothing references it.
#[test]
fn boa_frees_a_realm_that_ran_a_module() {
    REALMS.set((0, 0));
    let mut context = Context::default();
    for _ in 0..3 {
        let realm = counted_realm(&mut context);
        let source = "export const a = 1; export function f() { return a; } await null;";
        let module = Module::parse(Source::from_bytes(source), Some(realm), &mut context)
            .expect("parse the module");
        let promise = module.load_link_evaluate(&mut context);
        context.run_jobs().expect("run the jobs");
        assert!(matches!(promise.state(), PromiseState::Fulfilled(_)));
    }
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
}

/// Two Realms that reference each other's objects are freed together.
#[test]
fn boa_frees_realms_that_reference_each_other() {
    REALMS.set((0, 0));
    let mut context = Context::default();
    for _ in 0..3 {
        let first = counted_realm(&mut context);
        let second = counted_realm(&mut context);
        let from_first = run_in(&mut context, &first, "({ f() { return [1]; } })").unwrap();
        let from_second = run_in(&mut context, &second, "({ g() { return /x/; } })").unwrap();
        first
            .global_object()
            .set(
                crate::js_string!("other"),
                from_second.clone(),
                true,
                &mut context,
            )
            .unwrap();
        second
            .global_object()
            .set(
                crate::js_string!("other"),
                from_first.clone(),
                true,
                &mut context,
            )
            .unwrap();
        // Calling across Realms creates objects of the other Realm.
        run_in(&mut context, &first, "other.g()").unwrap();
        run_in(&mut context, &second, "other.f()").unwrap();
    }
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
}

/// An object that is still referenced keeps its Realm alive and working.
#[test]
fn a_referenced_object_keeps_its_realm_working() {
    REALMS.set((0, 0));
    let mut context = Context::default();
    let kept: JsObject = {
        let realm = counted_realm(&mut context);
        run_in(&mut context, &realm, SCRIPT).expect("run the script");
        run_jobs_in(&mut context, &realm);
        run_in(
            &mut context,
            &realm,
            "(function () { return [1, 2].map((x) => x * 2).join(); })",
        )
        .unwrap()
        .as_object()
        .unwrap()
        .clone()
    };
    boa_gc::force_collect();
    assert_eq!(live_realms(), 1);
    let result = kept.call(&JsValue::undefined(), &[], &mut context).unwrap();
    assert_eq!(
        result
            .to_string(&mut context)
            .unwrap()
            .to_std_string_escaped(),
        "2,4"
    );
    boa_gc::force_collect();
    assert_eq!(live_realms(), 1);
    drop(kept);
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
}

/// A generator object that is still referenced keeps its Realm alive and working.
#[test]
fn a_referenced_generator_keeps_its_realm_working() {
    REALMS.set((0, 0));
    let mut context = Context::default();
    let generator = {
        let realm = counted_realm(&mut context);
        run_in(
            &mut context,
            &realm,
            "(function* () { yield [1]; yield /a/; })()",
        )
        .unwrap()
        .as_object()
        .unwrap()
        .clone()
    };
    boa_gc::force_collect();
    assert_eq!(live_realms(), 1);
    let next = generator
        .get(crate::js_string!("next"), &mut context)
        .unwrap();
    let first = next
        .as_callable()
        .unwrap()
        .call(&generator.clone().into(), &[], &mut context)
        .unwrap();
    assert!(first.is_object());
    drop((generator, next, first));
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
}

/// Creating and dropping many Realms keeps the count of Realms in memory steady.
#[test]
fn realm_count_stays_steady_when_realms_are_replaced() {
    REALMS.set((0, 0));
    let mut context = Context::default();
    let mut frame: Option<Realm> = None;
    for _ in 0..200 {
        let realm = counted_realm(&mut context);
        run_in(&mut context, &realm, SCRIPT).expect("run the script");
        run_jobs_in(&mut context, &realm);
        frame = Some(realm);
        boa_gc::force_collect();
    }
    assert!(REALMS.get().1 <= 3, "highest count {}", REALMS.get().1);
    assert_eq!(live_realms(), 1);
    drop(frame);
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
}

/// Script that makes functions and loops hot, with objects of several shapes and prototypes.
pub(crate) const HOT_SCRIPT: &str = r#"
    class Point { constructor(x, y) { this.x = x; this.y = y; } sum() { return this.x + this.y; } }
    class Point3 extends Point { constructor(x, y, z) { super(x, y); this.z = z; } sum() { return super.sum() + this.z; } }
    function add(a, b) { return a + b; }
    function area(p) { return p.x * p.y + p.sum(); }
    let total = 0;
    for (let i = 0; i < 400; ++i) {
        const p = i % 2 ? new Point(i, 2) : new Point3(i, 2, 3);
        total = add(total, area(p));
        total += [i, i + 1].map((v) => v * 2).length + /a+/.exec('caab').index;
    }
    total;
"#;

#[test]
fn boa_frees_a_realm_that_ran_hot_code_in_the_interpreter() {
    REALMS.set((0, 0));
    let builder = Context::builder();
    #[cfg(feature = "jit")]
    let builder = builder.jit(false);
    let mut context = builder.build().expect("interpreter");
    for _ in 0..3 {
        let realm = counted_realm(&mut context);
        run_in(&mut context, &realm, HOT_SCRIPT).expect("run the script");
    }
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
}

#[cfg(feature = "jit")]
#[test]
fn boa_frees_a_realm_that_ran_hot_code_in_the_baseline_jit() {
    REALMS.set((0, 0));
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.set_jit_thresholds(crate::jit::JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let slabs_before = crate::jit::live_executable_slabs();
    let (_, modules_before) = crate::jit::released_code_totals();
    for _ in 0..3 {
        let realm = counted_realm(&mut context);
        run_in(&mut context, &realm, HOT_SCRIPT).expect("run the script");
    }
    let stats = context.jit_stats().expect("JIT counters");
    assert!(stats.compilations > 0, "the script compiled no code");
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
    assert_eq!(crate::jit::live_executable_slabs(), slabs_before);
    let (_, modules_after) = crate::jit::released_code_totals();
    assert!(
        modules_after >= modules_before + 3,
        "expected at least 3 released modules: before={modules_before}, after={modules_after}"
    );
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn boa_frees_a_realm_that_ran_hot_code_in_the_optimizing_jit() {
    const OPT_SCRIPT: &str = r#"
        class Vec2 {
            constructor(x, y) { this.x = x; this.y = y; }
            scale() { return this.x * 2 + this.y; }
        }
        function hotLoop(arr, n) {
            let acc = 0;
            for (let i = 0; i < n; ++i) {
                arr[i] = i + 0.5;
                acc += arr[i];
            }
            return acc;
        }
        function kernel(n) {
            let acc = 0;
            for (let i = 0; i < n; ++i) {
                acc += Math.abs(i - 50) + Math.imul(i, 3);
            }
            return acc;
        }
        function combine(v, n) {
            return v.scale() + kernel(n);
        }
        const buf = [];
        for (let i = 0; i < 64; ++i) buf[i] = i + 0.5;
        let loopSum = 0;
        for (let c = 0; c < 4; ++c) {
            loopSum += hotLoop(buf, 64);
        }
        const v = new Vec2(7, 11);
        let sum = loopSum;
        for (let i = 0; i < 64; ++i) {
            sum += combine(v, 200);
        }
        sum;
    "#;

    REALMS.set((0, 0));
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.set_jit_thresholds(crate::jit::JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let slabs_before = crate::jit::live_executable_slabs();
    let (_, modules_before) = crate::jit::released_code_totals();
    for _ in 0..3 {
        let realm = counted_realm(&mut context);
        let previous = context.enter_realm(realm.clone());
        crate::jit::configure_for_tests(&mut context, true);
        crate::jit::set_optimizing_loop_threshold_for_tests(&mut context, 4);
        context.enter_realm(previous);
        let result = run_in(&mut context, &realm, OPT_SCRIPT).expect("run optimizing script");
        assert!(result.as_number().is_some_and(|n| n > 0.0));
    }
    let stats = context.jit_stats().expect("JIT counters");
    assert!(
        stats.optimizing.compiled > 0,
        "expected optimizing compilations: {stats:?}"
    );
    assert!(
        stats.optimizing.entries > 0,
        "expected optimizing entries: {stats:?}"
    );
    assert!(
        stats.optimizing.loop_compiled > 0 && stats.optimizing.loop_entries > 0,
        "expected optimizing loop kernel activity: {stats:?}"
    );
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
    assert_eq!(crate::jit::live_executable_slabs(), slabs_before);
    let (_, modules_after) = crate::jit::released_code_totals();
    assert!(
        modules_after >= modules_before + 3,
        "expected at least 3 released modules: before={modules_before}, after={modules_after}"
    );
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn boa_frees_a_realm_that_ran_hot_constructors_and_literals_in_the_optimizing_jit() {
    const P2_SCRIPT: &str = r#"
        var Class = {
            create: function() {
                return function() {
                    this.initialize.apply(this, arguments);
                };
            }
        };
        function DirectStaged(x, y) {
            this.x = x;
            this.y = y;
        }
        function DirectDynamic(x, flag) {
            this.x = x;
            if (flag) {
                this.y = x + 1;
            }
        }
        var ForwardStaged = Class.create();
        ForwardStaged.prototype = {
            initialize: function(x, y) {
                this.x = x;
                this.y = y;
            }
        };
        var ForwardDynamic = Class.create();
        ForwardDynamic.prototype = {
            initialize: function(x, flag) {
                this.x = x;
                if (flag) {
                    this.y = x + 2;
                }
            }
        };
        function buildAll(i) {
            var a = new DirectStaged(i, i + 1);
            var b = new DirectDynamic(i, (i & 1) === 0);
            var c = new ForwardStaged(i, i + 2);
            var d = new ForwardDynamic(i, (i & 1) === 1);
            var arr = new Array(3);
            arr[0] = a.x;
            arr[1] = c.y;
            var lit = [1, 2, 3, 4];
            var obj = { v: b.x + d.x, tag: String(i) + "!" };
            return arr[0] + arr[1] + lit[2] + obj.v + obj.tag.length;
        }
        var total = 0;
        for (var i = 0; i < 64; ++i) {
            total += buildAll(i);
        }
        total;
    "#;

    REALMS.set((0, 0));
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.set_jit_thresholds(crate::jit::JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let slabs_before = crate::jit::live_executable_slabs();
    let (_, modules_before) = crate::jit::released_code_totals();
    for _ in 0..3 {
        let realm = counted_realm(&mut context);
        let previous = context.enter_realm(realm.clone());
        crate::jit::configure_for_tests(&mut context, true);
        context.enter_realm(previous);
        let result = run_in(&mut context, &realm, P2_SCRIPT).expect("run P2 optimizing script");
        assert!(result.as_number().is_some_and(|n| n > 0.0));
    }
    let stats = context.jit_stats().expect("JIT counters");
    assert!(
        stats.optimizing.compiled > 0 && stats.optimizing.entries > 0,
        "expected optimizing compilations and entries: {stats:?}"
    );
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
    assert_eq!(crate::jit::live_executable_slabs(), slabs_before);
    let (_, modules_after) = crate::jit::released_code_totals();
    assert!(
        modules_after >= modules_before + 3,
        "expected at least 3 released modules: before={modules_before}, after={modules_after}"
    );
}

#[cfg(feature = "jit")]
#[test]
fn boa_frees_cross_realm_jit_callers_and_callees_independently() {
    const CALLEE_SOURCE: &str = r#"
        function computeB(x) {
            let acc = x;
            for (let i = 0; i < 40; ++i) {
                acc += Math.abs(i - 10);
            }
            return acc;
        }
        computeB;
    "#;
    const CALLER_SOURCE: &str = r#"
        function localA(n) {
            let s = 0;
            for (let i = 0; i < n; ++i) {
                s += i;
            }
            return s;
        }
        function driveA(n) {
            let total = 0;
            for (let i = 0; i < n; ++i) {
                total += callB(i);
            }
            return total;
        }
        driveA(120);
    "#;

    REALMS.set((0, 0));
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.set_jit_thresholds(crate::jit::JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let slabs_before = crate::jit::live_executable_slabs();

    // Order 1: Drop caller Realm A while callee Realm B remains live and runnable.
    {
        let realm_b = counted_realm(&mut context);
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        {
            let previous = context.enter_realm(realm_b.clone());
            crate::jit::configure_for_tests(&mut context, true);
            context.enter_realm(previous);
        }
        let fn_b = run_in(&mut context, &realm_b, CALLEE_SOURCE).expect("define computeB");

        let expected = {
            let realm_a = counted_realm(&mut context);
            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            {
                let previous = context.enter_realm(realm_a.clone());
                crate::jit::configure_for_tests(&mut context, true);
                context.enter_realm(previous);
            }
            realm_a
                .global_object()
                .set(crate::js_string!("callB"), fn_b, true, &mut context)
                .expect("expose callB");
            run_in(&mut context, &realm_a, CALLER_SOURCE).expect("run cross-realm call")
        };
        assert_eq!(expected.as_i32(), Some(65_940));

        boa_gc::force_collect();
        assert_eq!(
            live_realms(),
            1,
            "caller Realm A must be freed while B lives"
        );

        let still_works =
            run_in(&mut context, &realm_b, "computeB(5)").expect("run B after A freed");
        assert_eq!(still_works.as_i32(), Some(495));
    }
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
    assert_eq!(crate::jit::live_executable_slabs(), slabs_before);

    // Order 2: Drop callee Realm B while caller Realm A remains live and runnable.
    {
        let realm_a = counted_realm(&mut context);
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        {
            let previous = context.enter_realm(realm_a.clone());
            crate::jit::configure_for_tests(&mut context, true);
            context.enter_realm(previous);
        }
        {
            let realm_b = counted_realm(&mut context);
            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            {
                let previous = context.enter_realm(realm_b.clone());
                crate::jit::configure_for_tests(&mut context, true);
                context.enter_realm(previous);
            }
            let fn_b = run_in(&mut context, &realm_b, CALLEE_SOURCE).expect("define computeB");
            realm_a
                .global_object()
                .set(crate::js_string!("callB"), fn_b, true, &mut context)
                .expect("expose callB");
            let result =
                run_in(&mut context, &realm_a, CALLER_SOURCE).expect("run cross-realm call");
            assert_eq!(result.as_i32(), Some(65_940));
            run_in(&mut context, &realm_a, "delete globalThis.callB;").expect("detach B from A");
        }
        boa_gc::force_collect();
        assert_eq!(
            live_realms(),
            1,
            "callee Realm B must be freed while caller Realm A lives"
        );

        let still_works =
            run_in(&mut context, &realm_a, "localA(100)").expect("run A after B freed");
        assert_eq!(still_works.as_i32(), Some(4_950));
    }
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
    assert_eq!(crate::jit::live_executable_slabs(), slabs_before);

    // Order 3: Mutually referencing cross-realm JIT callers collect together.
    {
        let realm_a = counted_realm(&mut context);
        let realm_b = counted_realm(&mut context);
        let fn_a = run_in(
            &mut context,
            &realm_a,
            "function ping(n) { return n <= 0 ? 1 : 1 + pong(n - 1); } ping;",
        )
        .expect("define ping");
        let fn_b = run_in(
            &mut context,
            &realm_b,
            "function pong(n) { return n <= 0 ? 1 : 1 + ping(n - 1); } pong;",
        )
        .expect("define pong");
        realm_a
            .global_object()
            .set(crate::js_string!("pong"), fn_b, true, &mut context)
            .expect("bind pong");
        realm_b
            .global_object()
            .set(crate::js_string!("ping"), fn_a, true, &mut context)
            .expect("bind ping");
        let result = run_in(
            &mut context,
            &realm_a,
            "let s = 0; for (let i = 0; i < 40; ++i) s += ping(6); s;",
        )
        .expect("mutual cross-realm calls");
        assert_eq!(result.as_i32(), Some(280));
    }
    boa_gc::force_collect();
    assert_eq!(live_realms(), 0);
    assert_eq!(crate::jit::live_executable_slabs(), slabs_before);
}

#[cfg(feature = "jit")]
#[test]
fn boa_reclaims_realms_and_executable_slabs_across_fifty_hot_jit_realms() {
    REALMS.set((0, 0));
    let mut context = Context::builder().jit(true).build().expect("JIT context");
    context.set_jit_thresholds(crate::jit::JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
    let slabs_before = crate::jit::live_executable_slabs();
    let (_, modules_before) = crate::jit::released_code_totals();
    let mut peak_slabs = slabs_before;

    for _ in 0..50 {
        let realm = counted_realm(&mut context);
        run_in(&mut context, &realm, HOT_SCRIPT).expect("run hot script");
        peak_slabs = peak_slabs.max(crate::jit::live_executable_slabs());
        drop(realm);
        boa_gc::force_collect();
        assert_eq!(live_realms(), 0);
        assert_eq!(crate::jit::live_executable_slabs(), slabs_before);
    }

    assert!(
        peak_slabs > slabs_before,
        "expected hot JIT realms to allocate executable slabs"
    );
    assert!(
        peak_slabs - slabs_before <= 16,
        "executable slab peak should stay bounded to a single realm: peak={peak_slabs}, before={slabs_before}"
    );
    let (_, modules_after) = crate::jit::released_code_totals();
    assert!(
        modules_after >= modules_before + 50,
        "expected at least 50 released modules: before={modules_before}, after={modules_after}"
    );
    let stats = context.jit_stats().expect("JIT counters");
    assert!(
        stats.compilations >= 50,
        "expected cumulative compilations across 50 realms: {stats:?}"
    );
}
