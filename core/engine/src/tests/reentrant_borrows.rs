//! Regression tests verifying that built-ins, iterators, modules, and runtime
//! conversions release `GcRefCell`/`RefCell` borrows before executing
//! user-observable JavaScript callbacks, getters, `toString`/`valueOf`, or host hooks.

use std::{cell::RefCell, rc::Rc};

use indoc::indoc;

use crate::{
    Context, JsObject, JsResult, JsValue, Module, Source, TestAction,
    builtins::promise::PromiseState,
    js_string,
    module::{ModuleLoader, ModuleRequest, Referrer},
    property::PropertyDescriptor,
    run_test_actions,
};

#[test]
fn regexp_string_iterator_reentrant_exec_and_getters_do_not_panic() {
    run_test_actions([TestAction::assert(indoc! {r#"
        (() => {
            // 1. Custom exec() re-entering iterator.next() and mutating iterator
            let it;
            let execCalls = 0;
            const matcher1 = {
                lastIndex: 0,
                exec() {
                    execCalls++;
                    it.mutated = execCalls;
                    if (execCalls === 1) {
                        it.next();
                    }
                    return null;
                },
            };
            const re = {
                constructor: {
                    [Symbol.species]: function () {
                        return matcher1;
                    },
                },
                [Symbol.matchAll](s) {
                    return RegExp.prototype[Symbol.matchAll].call(this, s);
                },
                flags: "g",
                lastIndex: 0,
            };
            it = "abc".matchAll(re);
            const r1 = it.next();
            if (!r1.done || it.mutated !== 2) return false;

            // 2. Empty-match getter on match[0] and lastIndex getter/setter mutating iterator
            let it2;
            let step = 0;
            const matcher2 = {
                get lastIndex() {
                    if (it2) it2.readLastIndex = true;
                    return 0;
                },
                set lastIndex(v) {
                    if (it2) it2.wroteLastIndex = v;
                },
                exec() {
                    if (step++ > 0) return null;
                    return {
                        get 0() {
                            it2.readZero = true;
                            return "";
                        },
                    };
                },
            };
            const re2 = {
                constructor: {
                    [Symbol.species]: function () {
                        return matcher2;
                    },
                },
                [Symbol.matchAll](s) {
                    return RegExp.prototype[Symbol.matchAll].call(this, s);
                },
                flags: "g",
                lastIndex: 0,
            };
            it2 = "ab".matchAll(re2);
            const r2 = it2.next();
            return !r2.done && it2.readZero === true && it2.readLastIndex === true && it2.wroteLastIndex === 1;
        })()
    "#})]);
}

#[cfg(feature = "intl")]
#[test]
fn intl_builtins_release_borrows_before_user_coercions() {
    run_test_actions([TestAction::assert(indoc! {r#"
        (() => {
            // Intl.Collator.prototype.compare
            const c = new Intl.Collator("en");
            const cmp = c.compare(
                { toString() { c.touchedA = 1; return "a"; } },
                { toString() { c.touchedB = 2; return "b"; } }
            );
            if (!(cmp < 0 && c.touchedA === 1 && c.touchedB === 2)) return false;

            // Intl.DurationFormat.prototype.{format, formatToParts}
            const df = new Intl.DurationFormat("en");
            const dfStr = df.format({ get hours() { df.touched1 = 1; return 2; } });
            const dfParts = df.formatToParts({ get minutes() { df.touched2 = 2; return 3; } });
            if (!(dfStr.length > 0 && dfParts.length > 0 && df.touched1 === 1 && df.touched2 === 2)) return false;

            // Intl.ListFormat.prototype.{format, formatToParts}
            const lf = new Intl.ListFormat("en");
            const lfStr = lf.format({
                [Symbol.iterator]() {
                    lf.touched1 = 1;
                    return ["a", "b"][Symbol.iterator]();
                },
            });
            const lfParts = lf.formatToParts({
                [Symbol.iterator]() {
                    lf.touched2 = 2;
                    return ["x", "y"][Symbol.iterator]();
                },
            });
            if (!(lfStr.length > 0 && lfParts.length > 0 && lf.touched1 === 1 && lf.touched2 === 2)) return false;

            // Intl.RelativeTimeFormat.prototype.{format, formatToParts}
            const rtf = new Intl.RelativeTimeFormat("en");
            const rtfStr = rtf.format(
                { valueOf() { rtf.touched1 = 1; return 2; } },
                { toString() { rtf.touched2 = 2; return "day"; } }
            );
            const rtfParts = rtf.formatToParts(
                { valueOf() { rtf.touched3 = 3; return -1; } },
                { toString() { rtf.touched4 = 4; return "hour"; } }
            );
            if (!(rtfStr.length > 0 && rtfParts.length > 0 && rtf.touched1 === 1 && rtf.touched4 === 4)) return false;

            // Intl.Segmenter Segments.prototype.containing
            const seg = new Intl.Segmenter("en");
            const segments = seg.segment("hello world");
            const segData = segments.containing({
                valueOf() {
                    segments.touched = 1;
                    seg.touched = 2;
                    return 0;
                },
            });
            return segData.segment === "h" && segments.touched === 1 && seg.touched === 2;
        })()
    "#})]);
}

#[cfg(feature = "temporal")]
#[test]
fn temporal_builtins_release_borrows_before_option_and_argument_coercions() {
    run_test_actions([TestAction::assert(indoc! {r#"
        (() => {
            // Temporal.Duration
            const d = Temporal.Duration.from({ hours: 1 });
            const d2 = d.add({ get hours() { d.t1 = 1; return 2; } });
            const d3 = d.with({ get minutes() { d.t2 = 2; return 30; } });
            if (!(d2.hours === 3 && d3.minutes === 30 && d.t1 === 1 && d.t2 === 2)) return false;

            // Temporal.Instant
            const inst = Temporal.Instant.from("2025-01-01T00:00:00Z");
            const inst2 = inst.add({ get seconds() { inst.t1 = 1; return 5; } });
            const instStr = inst.toString({ get smallestUnit() { inst.t2 = 2; return "second"; } });
            if (!(inst2.epochMilliseconds === inst.epochMilliseconds + 5000 && instStr.length > 0 && inst.t1 === 1 && inst.t2 === 2)) return false;

            // Temporal.PlainDate
            const pd = Temporal.PlainDate.from("2025-06-15");
            const pd2 = pd.add({ get days() { pd.t1 = 1; return 1; } });
            const pd3 = Temporal.PlainDate.from(pd, { get overflow() { pd.t2 = 2; return "constrain"; } });
            if (!(pd2.day === 16 && pd3.day === 15 && pd.t1 === 1 && pd.t2 === 2)) return false;

            // Temporal.PlainDateTime
            const pdt = Temporal.PlainDateTime.from("2025-06-15T10:20:30");
            const pdt2 = pdt.add({ get hours() { pdt.t1 = 1; return 2; } });
            const pdt3 = Temporal.PlainDateTime.from(pdt, { get overflow() { pdt.t2 = 2; return "constrain"; } });
            if (!(pdt2.hour === 12 && pdt3.hour === 10 && pdt.t1 === 1 && pdt.t2 === 2)) return false;

            // Temporal.PlainTime
            const pt = Temporal.PlainTime.from("10:20:30");
            const pt2 = pt.add({ get minutes() { pt.t1 = 1; return 5; } });
            const pt3 = Temporal.PlainTime.from(pt, { get overflow() { pt.t2 = 2; return "constrain"; } });
            if (!(pt2.minute === 25 && pt3.minute === 20 && pt.t1 === 1 && pt.t2 === 2)) return false;

            // Temporal.PlainMonthDay
            const pmd = Temporal.PlainMonthDay.from("06-15");
            const pmd2 = Temporal.PlainMonthDay.from(pmd, { get overflow() { pmd.t1 = 1; return "constrain"; } });
            const pmdStr = pmd.toString({ get calendarName() { pmd.t2 = 2; return "auto"; } });
            if (!(pmd2.day === 15 && pmdStr.length > 0 && pmd.t1 === 1 && pmd.t2 === 2)) return false;

            // Temporal.PlainYearMonth
            const pym = Temporal.PlainYearMonth.from("2025-06");
            const pym2 = Temporal.PlainYearMonth.from(pym, { get overflow() { pym.t1 = 1; return "constrain"; } });
            const pymStr = pym.toString({ get calendarName() { pym.t2 = 2; return "auto"; } });
            if (!(pym2.month === 6 && pymStr.length > 0 && pym.t1 === 1 && pym.t2 === 2)) return false;

            // Temporal.ZonedDateTime
            const zdt = Temporal.ZonedDateTime.from("2025-06-15T10:20:30[UTC]");
            const zdt2 = Temporal.ZonedDateTime.from(zdt, {
                get disambiguation() { zdt.t1 = 1; return "compatible"; },
                get offset() { zdt.t2 = 2; return "reject"; },
                get overflow() { zdt.t3 = 3; return "constrain"; },
            });
            const zdt3 = zdt.add({ get hours() { zdt.t4 = 4; return 1; } });
            return zdt2.hour === 10 && zdt3.hour === 11 && zdt.t1 === 1 && zdt.t2 === 2 && zdt.t3 === 3 && zdt.t4 === 4;
        })()
    "#})]);
}

#[test]
fn import_meta_loader_hook_reentrant_access_does_not_panic() {
    struct ReentrantMetaLoader;

    impl ModuleLoader for ReentrantMetaLoader {
        fn load_imported_module(
            self: Rc<Self>,
            _referrer: Referrer,
            _request: ModuleRequest,
            _context: &RefCell<&mut Context>,
        ) -> impl Future<Output = JsResult<Module>> {
            std::future::ready(Err(crate::JsNativeError::typ()
                .with_message("unexpected import")
                .into()))
        }

        fn init_import_meta(
            self: Rc<Self>,
            import_meta: &JsObject,
            _module: &Module,
            context: &mut Context,
        ) {
            // Re-enter JS execution while initializing `import.meta`.
            let url = context
                .eval(Source::from_bytes("'https://example.test/mod.mjs'"))
                .unwrap();
            import_meta
                .define_property_or_throw(
                    js_string!("url"),
                    PropertyDescriptor::builder()
                        .value(url)
                        .writable(true)
                        .enumerable(true)
                        .configurable(true),
                    context,
                )
                .unwrap();
        }
    }

    let mut ctx = Context::builder()
        .module_loader(Rc::new(ReentrantMetaLoader))
        .build()
        .unwrap();
    let module = Module::parse(
        Source::from_bytes("globalThis.metaUrl = import.meta.url;"),
        None,
        &mut ctx,
    )
    .unwrap();
    let promise = module.load_link_evaluate(&mut ctx);
    ctx.run_jobs().unwrap();
    assert_eq!(
        promise.state(),
        PromiseState::Fulfilled(JsValue::undefined())
    );
    assert_eq!(
        ctx.eval(Source::from_bytes("globalThis.metaUrl")).unwrap(),
        JsValue::from(js_string!("https://example.test/mod.mjs"))
    );
}
