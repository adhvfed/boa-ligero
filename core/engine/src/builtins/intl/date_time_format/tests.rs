use indoc::indoc;

use std::rc::Rc;

use crate::{
    Context, JsString, Source, TestAction, context::HostHooks, js_string, run_test_actions,
};

use super::{UtcOffset, parse_offset_time_zone_identifier};

// Intl.DateTimeFormat tests

#[cfg(feature = "intl_bundled")]
#[test]
fn dtf_basic() {
    run_test_actions([
        TestAction::run(indoc! {"
            // Setup date
            const date = new Date(Date.UTC(2020, 11, 20, 3, 23, 16, 738));

            let formatter = new Intl.DateTimeFormat('en-US', { timeZone: 'UTC' });
            let result = formatter.format(date);
        "}),
        TestAction::assert_eq("result === '12/20/2020'", true),
    ]);
    run_test_actions([
        TestAction::run(indoc! {"
            // Setup date
            const date = new Date(Date.UTC(2020, 11, 20, 3, 23, 16, 738));

            let formatter = new Intl.DateTimeFormat('en-US', {
                dateStyle: 'full',
                timeZone: 'UTC',
            });
            let result = formatter.format(date);
        "}),
        TestAction::assert_eq("result === 'Sunday, December 20, 2020'", true),
    ]);
    run_test_actions([
        TestAction::run(indoc! {"
            // Setup date
            const date = new Date(Date.UTC(2020, 11, 20, 3, 23, 16, 738));

            let formatter = new Intl.DateTimeFormat('en-GB', { timeZone: 'UTC' });
            let result = formatter.format(date);
        "}),
        TestAction::assert_eq("result === '20/12/2020'", true),
    ]);
    run_test_actions([
        TestAction::run(indoc! {"
            // Setup date
            const date = new Date(Date.UTC(2020, 11, 20, 3, 23, 16, 738));

            let formatter = new Intl.DateTimeFormat('en-GB', {
                dateStyle: 'full',
                timeStyle: 'long',
                timeZone: 'UTC',
            });
            let result = formatter.format(date);
        "}),
        TestAction::assert_eq(
            "result === 'Sunday, 20 December 2020 at 03:23:16 UTC'",
            true,
        ),
    ]);
    run_test_actions([
        TestAction::run(indoc! {"
            // Setup date
            const date = new Date(Date.UTC(2020, 11, 20, 3, 23, 16, 738));

            let formatter = new Intl.DateTimeFormat('en-GB', {
                dateStyle: 'full',
                timeStyle: 'long',
                timeZone: 'Australia/Sydney',
            });
            let result = formatter.format(date);
        "}),
        TestAction::assert_eq(
            "result === 'Sunday, 20 December 2020 at 14:23:16 GMT+11'",
            true,
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn dtf_formats_date_ranges_using_bundled_data() {
    run_test_actions([
        TestAction::run(
            "const dtf = new Intl.DateTimeFormat('en-US', { timeZone: 'UTC' });
             const end = Date.UTC(1970, 0, 3);
             const range = dtf.formatRange(0, end);",
        ),
        TestAction::assert("range.includes('1970') && range.includes('1/3')"),
        TestAction::assert("dtf.formatRange(0, 0) === dtf.format(0)"),
        TestAction::assert("dtf.formatRange(0, end) === range"),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn dtf_format_to_parts_creates_own_array_elements() {
    run_test_actions([TestAction::assert(indoc! {r#"
        (() => {
            const dtf = new Intl.DateTimeFormat('en-US', { timeZone: 'UTC' });
            Object.defineProperty(Array.prototype, '0', {
                configurable: true,
                set() { throw new Error('formatToParts must define its own element'); },
            });
            try {
                return Object.hasOwn(dtf.formatToParts(0), '0');
            } finally {
                delete Array.prototype[0];
            }
        })()
    "#})]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn dtf_uses_the_host_timezone_when_time_zone_is_omitted() {
    struct HelsinkiHooks;

    impl HostHooks for HelsinkiHooks {
        fn local_timezone_identifier(&self) -> JsString {
            JsString::from("Europe/Helsinki")
        }
    }

    let mut context = Context::builder()
        .host_hooks(Rc::new(HelsinkiHooks))
        .build()
        .expect("context");
    let result = context
        .eval(Source::from_bytes(
            r#"
            const date = new Date('2020-12-20T03:23:16.738Z');
            const formatter = new Intl.DateTimeFormat('en-GB', {
                hour: '2-digit',
                minute: '2-digit',
                hour12: false,
            });
            `${formatter.resolvedOptions().timeZone}|${formatter.format(date)}`;
            "#,
        ))
        .expect("format in host time zone")
        .to_string(&mut context)
        .expect("string result")
        .to_std_string_escaped();

    assert_eq!(result, "Europe/Helsinki|05:23");
}

#[cfg(feature = "intl_bundled")]
#[test]
fn date_to_locale_string() {
    run_test_actions([
        TestAction::run(indoc! {"
            // Setup date
            const date = new Date(Date.UTC(2021, 3, 12, 6, 7));

            let result = date.toLocaleString('en-US', { dateStyle: 'short', timeZone: 'UTC' });
        "}),
        TestAction::assert_eq("result", js_string!("4/12/21")),
    ]);
    run_test_actions([
        TestAction::run(indoc! {"
            // Setup date
            const date = new Date(Date.UTC(2021, 3, 12, 6, 7));

            let result = date.toLocaleString('en-US', { timeStyle: 'short', timeZone: 'UTC' });
        "}),
        TestAction::assert_eq("result", js_string!("6:07 AM")),
    ]);
    // Local Date components must match Intl.DateTimeFormat with omitted timeZone under any host TZ.
    run_test_actions([
        TestAction::run(indoc! {"
            const localDate = new Date(2021, 3, 12, 6, 7);
            let dateResult = localDate.toLocaleString('en-US', { dateStyle: 'short' });
            let timeResult = localDate.toLocaleString('en-US', { timeStyle: 'short' });
        "}),
        TestAction::assert_eq("dateResult", js_string!("4/12/21")),
        TestAction::assert_eq("timeResult", js_string!("6:07 AM")),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn dtf_ctor_observable_behavior() {
    run_test_actions([
        TestAction::run(indoc! {"
            const expected = [];

            const proxyConstructor = new Proxy(Intl.DateTimeFormat, {
              get(target, prop) {
                if (prop === 'prototype') {
                  expected.push('prototype-access');
                }
                return target[prop];
              }
            });

            try {
              new proxyConstructor('en', { timeZone: 'Invalid/Zone' });
            } catch (e) {
              expected.push('error-thrown');
            }
        "}),
        TestAction::assert_eq("expected.length === 2", true),
        TestAction::assert_eq("expected[0] === 'prototype-access'", true),
        TestAction::assert_eq("expected[1] === 'error-thrown'", true),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn resolved_options_preserve_components_and_object_identity() {
    run_test_actions([
        TestAction::run(indoc! {"
            const formatter = new Intl.DateTimeFormat('en-US', {
                year: 'numeric',
                month: 'long',
                day: '2-digit',
                hour: 'numeric',
                hourCycle: 'h24',
            });
            const first = formatter.resolvedOptions();
            const second = formatter.resolvedOptions();
        "}),
        TestAction::assert_eq("first !== second", true),
        TestAction::assert_eq("first.year === 'numeric'", true),
        TestAction::assert_eq("first.month === 'long'", true),
        TestAction::assert_eq("first.day === '2-digit'", true),
        TestAction::assert_eq("first.hour === 'numeric'", true),
        TestAction::assert_eq("first.hourCycle === 'h24'", true),
        TestAction::assert_eq("first.hour12 === false", true),
    ]);
}

#[test]
fn ecma402_offset_time_zone_grammar() {
    for (identifier, seconds) in [
        ("+00", 0),
        ("-00:00", 0),
        ("+23", 23 * 60 * 60),
        ("-2359", -(23 * 60 * 60 + 59 * 60)),
        ("+01:03", 63 * 60),
    ] {
        assert_eq!(
            parse_offset_time_zone_identifier(identifier).map(UtcOffset::to_seconds),
            Some(seconds),
            "{identifier}"
        );
    }

    for identifier in [
        "+3",
        "+24",
        "+23:0",
        "+2400",
        "+15:60",
        "+15:59:00",
        "−05",
        "Z",
    ] {
        assert!(
            parse_offset_time_zone_identifier(identifier).is_none(),
            "{identifier}"
        );
    }
}

#[test]
fn format_to_parts_splits_the_formatted_date_by_field() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const date = new Date(Date.UTC(2026, 7, 24, 15, 4, 5));
            const long = new Intl.DateTimeFormat("en-US", {
              year: "numeric", month: "long", day: "numeric",
              hour: "numeric", minute: "2-digit", timeZone: "UTC",
            });
            const short = new Intl.DateTimeFormat("en-US", { timeZone: "UTC" });
            const types = (f) => f.formatToParts(date).map(p => p.type).join(",");
            const joined = (f) => f.formatToParts(date).map(p => p.value).join("");
        "#}),
        // Numeric fields arrive through a decimal formatter that adds its own
        // annotations; reporting the innermost one would call a year a literal.
        TestAction::assert_eq(
            "types(long)",
            js_string!(
                "month,literal,day,literal,year,literal,hour,literal,minute,literal,dayPeriod"
            ),
        ),
        TestAction::assert_eq("types(short)", js_string!("month,literal,day,literal,year")),
        // The parts must reconstruct exactly what `format` produces.
        TestAction::assert("joined(long) === long.format(date)"),
        TestAction::assert("joined(short) === short.format(date)"),
        // Field order follows the locale, not the option order.
        TestAction::assert_eq(
            "new Intl.DateTimeFormat('de-DE', { dateStyle: 'long', timeZone: 'UTC' })\
               .formatToParts(date).map(p => p.type).join(',')",
            js_string!("day,literal,month,literal,year"),
        ),
        // Every entry is a plain `{ type, value }` pair of strings.
        TestAction::assert(
            "long.formatToParts(date).every(p => \
               typeof p.type === 'string' && typeof p.value === 'string' && \
               Object.keys(p).length === 2)",
        ),
        TestAction::assert_eq("Intl.DateTimeFormat.prototype.formatToParts.length", 1),
    ]);
}

#[test]
fn format_to_parts_rejects_a_non_finite_date() {
    run_test_actions([TestAction::assert_native_error(
        "new Intl.DateTimeFormat('en-US').formatToParts(NaN)",
        crate::JsNativeErrorKind::Range,
        "formatted date cannot be NaN",
    )]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn calendar_options_only_override_a_locale_when_supported() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function resolve(locale, calendar) {
                const formatter = new Intl.DateTimeFormat(locale, { calendar, timeZone: "UTC" });
                const options = formatter.resolvedOptions();
                return [options.locale, options.calendar, formatter.format(0)].join("|");
            }
        "#}),
        TestAction::assert(r#"resolve("en-u-ca-islamic-rgsa", undefined) === resolve("en")"#),
        TestAction::assert(
            r#"resolve("en-u-ca-hebrew-nu-arab", "ISLAMIC-RGSA") === resolve("en-u-ca-hebrew-nu-arab")"#,
        ),
        TestAction::assert(
            r#"resolve("en-u-ca-hebrew", "islamic") === resolve("en", "islamic-tbla")"#,
        ),
        TestAction::assert(
            r#"resolve("en-u-ca-islamic-rgsa", "islamic-civil") === resolve("en", "islamic-civil")"#,
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn resolved_date_preferences_match_the_calendar_and_digits_used() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function year(locale, options) {
                const formatter = new Intl.DateTimeFormat(locale, {
                    timeZone: "UTC", year: "numeric", ...options
                });
                const { calendar, numberingSystem } = formatter.resolvedOptions();
                const parts = formatter.formatToParts(Date.UTC(2020, 11, 20));
                return [calendar, numberingSystem, parts.find(p => p.type === "year").value].join("|");
            }
        "#}),
        TestAction::assert_eq(r#"year("th-TH")"#, js_string!("buddhist|latn|2563")),
        TestAction::assert_eq(
            r#"year("fa-IR")"#,
            js_string!("persian|arabext|\u{6f1}\u{6f3}\u{6f9}\u{6f9}"),
        ),
        TestAction::assert_eq(
            r#"year("fa-IR", { calendar: "gregory", numberingSystem: "latn" })"#,
            js_string!("gregory|latn|2020"),
        ),
        TestAction::assert(
            r#"new Intl.DateTimeFormat("ar-EG", { weekday: "long" }).resolvedOptions().numberingSystem
                === new Intl.NumberFormat("ar-EG").resolvedOptions().numberingSystem"#,
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn bundled_calendar_data_formats_non_gregorian_years() {
    run_test_actions([
        TestAction::run(
            r#"
            const calendarResults = ["gregory", "japanese", "buddhist"].map(calendar => {
                const formatter = new Intl.DateTimeFormat("en-US", {
                    calendar, year: "numeric", month: "numeric", day: "numeric", timeZone: "UTC"
                });
                const date = new Date(Date.UTC(2020, 11, 20));
                const parts = formatter.formatToParts(date);
                return {
                    year: parts.find(part => part.type === "year")?.value,
                    partsAgree: parts.map(part => part.value).join("") === formatter.format(date)
                };
            });
        "#,
        ),
        TestAction::assert_eq(
            "JSON.stringify(calendarResults.map(result => result.year))",
            js_string!(r#"["2020","2","2563"]"#),
        ),
        TestAction::assert("calendarResults.every(result => result.partsAgree)"),
        TestAction::assert_eq(
            r#"new Intl.DateTimeFormat("en-US", {
                year: "2-digit", month: "numeric", day: "numeric", timeZone: "UTC"
            }).formatToParts(new Date(Date.UTC(2020, 11, 20))).find(part => part.type === "year").value"#,
            js_string!("20"),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn dtf_collapses_same_month_and_year_ranges() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const d1 = new Date("2019-01-03T00:00:00Z");
            const d2 = new Date("2019-01-05T00:00:00Z");
            const d3 = new Date("2019-03-04T00:00:00Z");
            const dtf = new Intl.DateTimeFormat("en-US", {
                year: "numeric",
                month: "short",
                day: "numeric",
                timeZone: "UTC",
            });
            const sameMonth = dtf.formatRange(d1, d2);
            const sameYear = dtf.formatRange(d1, d3);
        "#}),
        TestAction::assert_eq("sameMonth", js_string!("Jan 3\u{2009}–\u{2009}5, 2019")),
        TestAction::assert_eq("sameYear", js_string!("Jan 3\u{2009}–\u{2009}Mar 4, 2019")),
    ]);
}

#[cfg(all(feature = "intl_bundled", feature = "temporal"))]
#[test]
fn offset_time_zone_zero_formats_as_gmt() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const z0 = new Temporal.ZonedDateTime(0n, "+00:00").toLocaleString("en");
            const zp = new Temporal.ZonedDateTime(0n, "+01:00").toLocaleString("en");
            const zm = new Temporal.ZonedDateTime(0n, "-01:00").toLocaleString("en");
        "#}),
        TestAction::assert("z0.includes('GMT') && !z0.includes('+') && !z0.includes('-')"),
        TestAction::assert("zp.includes('GMT+1')"),
        TestAction::assert("zm.includes('GMT-1')"),
    ]);
}

/// The expected texts are those of other browsers.
#[cfg(feature = "intl_bundled")]
#[test]
fn each_locale_orders_and_joins_the_fields_its_own_way() {
    let cases = [
        ("en-GB", "", "04/03/2026"),
        ("sv-SE", "", "2026-03-04"),
        (
            "nb-NO",
            r#"day: "2-digit", month: "2-digit", year: "numeric""#,
            "04.03.2026",
        ),
        (
            "de-DE",
            r#"day: "numeric", month: "long", year: "2-digit""#,
            "4. März 26",
        ),
        ("en-US", r#"month: "short", day: "numeric""#, "Mar 4"),
        ("fr-FR", r#"month: "long", year: "numeric""#, "mars 2026"),
        (
            "en-US",
            r#"weekday: "long", hour: "numeric""#,
            "Wednesday 3 PM",
        ),
        (
            "nb-NO",
            r#"day: "numeric", month: "long", hour: "2-digit", minute: "2-digit""#,
            "4. mars kl. 15:04",
        ),
        ("en-US", r#"month: "narrow", day: "numeric""#, "M 4"),
        (
            "en-GB",
            r#"dateStyle: "full", timeStyle: "short""#,
            "Wednesday, 4 March 2026 at 15:04",
        ),
        ("en-US", r#"timeStyle: "short", hour12: false"#, "15:04"),
        ("ja-JP", r#"dateStyle: "long""#, "2026年3月4日"),
        (
            "en-US",
            r#"hour: "2-digit", minute: "2-digit", second: "2-digit", fractionalSecondDigits: 2"#,
            "03:04:05.67 PM",
        ),
    ];
    run_test_actions(cases.map(|(locale, options, expected)| {
        TestAction::assert_eq(
            format!(
                r#"new Intl.DateTimeFormat("{locale}", {{ timeZone: "UTC", {options} }})
                    .format(Date.UTC(2026, 2, 4, 15, 4, 5, 678))"#
            ),
            js_string!(expected),
        )
    }));
}

#[cfg(feature = "intl_bundled")]
#[test]
fn zones_without_a_generic_name_are_named_after_their_place() {
    let cases = [
        ("en-US", "shortGeneric", "Asia/Tokyo", "9 AM Japan Time"),
        ("en-US", "shortGeneric", "Europe/Oslo", "1 AM Norway Time"),
        ("en-US", "shortGeneric", "America/New_York", "7 PM ET"),
        ("en-US", "long", "Asia/Tokyo", "9 AM Japan Standard Time"),
        (
            "nb-NO",
            "shortGeneric",
            "Asia/Tokyo",
            "09 tidssone for Japan",
        ),
    ];
    run_test_actions(cases.map(|(locale, name, zone, expected)| {
        TestAction::assert_eq(
            format!(
                r#"new Intl.DateTimeFormat("{locale}", {{ timeZone: "{zone}", timeZoneName: "{name}", hour: "numeric" }})
                    .format(Date.UTC(2026, 0, 5))"#
            ),
            js_string!(expected),
        )
    }));
}

/// More combinations than the context keeps formatters for, each twice.
#[cfg(feature = "intl_bundled")]
#[test]
fn kept_formatters_are_not_mixed_up() {
    run_test_actions([TestAction::assert_eq(
        r#"
            const formats = ["en-US", "nb-NO", "de-DE"].flatMap((locale) =>
                ["numeric", "2-digit", "short", "long"].map((month) => () =>
                    new Date(Date.UTC(2026, 2, 4))
                        .toLocaleDateString(locale, { month, day: "numeric", timeZone: "UTC" })));
            const once = formats.map((format) => format());
            const again = formats.flatMap((format) => [format(), format()]);
            [new Set(once).size, again.every((text, i) => text === once[i >> 1])].join()
        "#,
        js_string!("8,true"),
    )]);
}
