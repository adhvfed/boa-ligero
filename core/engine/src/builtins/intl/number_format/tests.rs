use crate::{
    builtins::intl::number_format::{
        IntlMathematicalValue, RoundingIncrement, SpecialValue,
        js_string_to_intl_mathematical_value,
    },
    builtins::intl::parts::{FormattedPart, PartsCollector, UnmarkedStyle},
    js_string,
};
use fixed_decimal::RoundingIncrement::*;
use fixed_decimal::{Decimal, Sign};
use num_bigint::BigInt;
use writeable::Writeable;

#[cfg(feature = "intl_bundled")]
use crate::{TestAction, run_test_actions};

#[cfg(feature = "intl_bundled")]
#[test]
fn numbering_system_preferences_reach_the_formatter() {
    run_test_actions([
        TestAction::assert_eq(
            r#"
                const fromExtension = new Intl.NumberFormat("en-u-nu-arab").resolvedOptions();
                const formatter = new Intl.NumberFormat("en-u-nu-latn", {
                    numberingSystem: "arab"
                });
                const fromOption = formatter.resolvedOptions();
                fromExtension.locale === "en-u-nu-arab"
                    && fromExtension.numberingSystem === "arab"
                    && fromOption.locale === "en"
                    && fromOption.numberingSystem === "arab"
                    && formatter.format(123) === "١٢٣";
            "#,
            true,
        ),
        TestAction::assert_eq(
            r#"
                const ahomFormatter = new Intl.NumberFormat("en-US", {
                    numberingSystem: "ahom"
                });
                ahomFormatter.resolvedOptions().numberingSystem === "ahom"
                    && ahomFormatter.format(123) === "𑜱𑜲𑜳";
            "#,
            true,
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { numberingSystem: "ahom", notation: "compact" }).format(1234)"#,
            js_string!("𑜱.𑜲K"),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn scientific_notation_formats_values_and_parts() {
    run_test_actions([
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { notation: "engineering" }).format(0.000345)"#,
            js_string!("345E-6"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { notation: "scientific" }).format(0.000345)"#,
            js_string!("3.45E-4"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { notation: "scientific", maximumSignificantDigits: 3 }).format(999.9)"#,
            js_string!("1E3"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { notation: "scientific", minimumSignificantDigits: 2, maximumSignificantDigits: 3 }).format(999.9)"#,
            js_string!("1.0E3"),
        ),
        TestAction::assert_eq(
            r#"JSON.stringify(new Intl.NumberFormat("en-US", { notation: "scientific" }).formatToParts(0.0345))"#,
            js_string!(
                r#"[{"type":"integer","value":"3"},{"type":"decimal","value":"."},{"type":"fraction","value":"45"},{"type":"exponentSeparator","value":"E"},{"type":"exponentMinusSign","value":"-"},{"type":"exponentInteger","value":"2"}]"#
            ),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("ar-EG", { notation: "scientific", maximumFractionDigits: 3 }).format(12345)"#,
            js_string!("١٫٢٣٥أس٤"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("ar", { numberingSystem: "arab", notation: "scientific", maximumFractionDigits: 3 }).format(12345)"#,
            js_string!("١٫٢٣٥أس٤"),
        ),
        TestAction::assert_eq(
            r#"JSON.stringify(new Intl.NumberFormat("ar-EG", { notation: "scientific", maximumFractionDigits: 3 }).formatToParts(12345))"#,
            js_string!(
                r#"[{"type":"integer","value":"١"},{"type":"decimal","value":"٫"},{"type":"fraction","value":"٢٣٥"},{"type":"exponentSeparator","value":"أس"},{"type":"exponentInteger","value":"٤"}]"#
            ),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn number_ranges_preserve_and_collapse_affixes_by_role() {
    run_test_actions([
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).formatRange(-3, -5)"#,
            js_string!("-3 – -5"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "unit", unit: "meter", unitDisplay: "long", maximumFractionDigits: 0 }).formatRange(-3, -5)"#,
            js_string!("-3 – -5 meters"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 0 }).formatRange(-3, -5)"#,
            js_string!("-300–500%"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 0 }).formatRange(3, 5)"#,
            js_string!("300% – 500%"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "unit", unit: "percent", unitDisplay: "short", maximumFractionDigits: 0 }).formatRange(-3, -5)"#,
            js_string!("-3–5%"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", currencySign: "accounting", maximumFractionDigits: 0 }).formatRange(-3, -5)"#,
            js_string!("($3–5)"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("ar-EG", { maximumFractionDigits: 0 }).formatRange(-3, -5)"#,
            js_string!("\u{61c}-٣–٥"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("ar-EG", { style: "unit", unit: "meter", unitDisplay: "long" }).formatRange(1, 1)"#,
            js_string!("متر"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("he-IL", { style: "currency", currency: "USD", maximumFractionDigits: 0 }).formatRange(1, 1)"#,
            js_string!("\u{200f}~1\u{a0}\u{200f}$"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("ar-EG", { style: "currency", currency: "USD", maximumFractionDigits: 0 }).formatRange(1, 1)"#,
            js_string!("~\u{200f}١\u{a0}US$"),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn significant_digit_padding_uses_rounded_magnitude() {
    run_test_actions([
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { minimumSignificantDigits: 2, maximumSignificantDigits: 3 }).format(9.999)"#,
            js_string!("10"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { minimumSignificantDigits: 2, maximumSignificantDigits: 3 }).format(0.9999)"#,
            js_string!("1.0"),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn currency_fraction_defaults_come_from_cldr() {
    run_test_actions([
        TestAction::assert_eq(
            r#"
                const currencyOptions = currency => new Intl.NumberFormat("en-US", {
                    style: "currency",
                    currency
                }).resolvedOptions();
                JSON.stringify([
                    currencyOptions("USD").minimumFractionDigits,
                    currencyOptions("JPY").minimumFractionDigits,
                    currencyOptions("KWD").minimumFractionDigits,
                    currencyOptions("CLF").minimumFractionDigits,
                    currencyOptions("XTS").minimumFractionDigits,
                ]);
            "#,
            js_string!("[2,0,3,4,2]"),
        ),
        TestAction::assert_eq(
            r#"
                const notationOptions = notation => new Intl.NumberFormat("en-US", {
                    style: "currency",
                    currency: "JPY",
                    notation
                }).resolvedOptions();
                JSON.stringify([
                    notationOptions("scientific").minimumFractionDigits,
                    notationOptions("scientific").maximumFractionDigits,
                    notationOptions("compact").minimumFractionDigits,
                    notationOptions("compact").maximumFractionDigits,
                ]);
            "#,
            js_string!("[0,3,0,0]"),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn currency_style_uses_localized_symbols_and_patterns() {
    run_test_actions([
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(-1234.5)"#,
            js_string!("-$1,234.50"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("de-DE", { style: "currency", currency: "USD" }).format(-1234.5)"#,
            js_string!("-1.234,50\u{a0}$"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("ko-KR", { style: "currency", currency: "USD" }).format(1234.5)"#,
            js_string!("US$1,234.50"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("ko-KR", { style: "currency", currency: "USD", currencyDisplay: "narrowSymbol" }).format(1234.5)"#,
            js_string!("$1,234.50"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", currencyDisplay: "code" }).format(1234.5)"#,
            js_string!("USD\u{a0}1,234.50"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "currency", currency: "ZZZ" }).format(1)"#,
            js_string!("ZZZ\u{a0}1.00"),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn currency_style_uses_accounting_patterns() {
    run_test_actions([
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", {
                style: "currency", currency: "USD", currencyDisplay: "code",
                currencySign: "accounting"
            }).format(-987)"#,
            js_string!("(USD\u{a0}987.00)"),
        ),
        TestAction::assert_eq(
            r#"
                JSON.stringify(["en-US", "ja-JP", "ko-KR", "zh-TW"].map(locale =>
                    new Intl.NumberFormat(locale, {
                        style: "currency",
                        currency: "USD",
                        currencySign: "accounting"
                    }).format(-987)
                ))
            "#,
            js_string!(r#"["($987.00)","($987.00)","(US$987.00)","(US$987.00)"]"#),
        ),
        TestAction::assert_eq(
            r#"
                JSON.stringify(new Intl.NumberFormat("en-US", {
                    style: "currency",
                    currency: "USD",
                    currencySign: "accounting"
                }).formatToParts(-987))
            "#,
            js_string!(
                r#"[{"type":"literal","value":"("},{"type":"currency","value":"$"},{"type":"integer","value":"987"},{"type":"decimal","value":"."},{"type":"fraction","value":"00"},{"type":"literal","value":")"}]"#
            ),
        ),
        TestAction::assert_eq(
            r#"
                new Intl.NumberFormat("en-US", {
                    style: "currency",
                    currency: "USD",
                    currencySign: "accounting",
                    signDisplay: "negative"
                }).format(-0.0001)
            "#,
            js_string!("$0.00"),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn currency_style_preserves_structured_parts() {
    run_test_actions([TestAction::assert_eq(
        r#"JSON.stringify(new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).formatToParts(-1234.5))"#,
        js_string!(
            r#"[{"type":"minusSign","value":"-"},{"type":"currency","value":"$"},{"type":"integer","value":"1"},{"type":"group","value":","},{"type":"integer","value":"234"},{"type":"decimal","value":"."},{"type":"fraction","value":"50"}]"#
        ),
    )]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn percent_style_scales_values_and_uses_locale_patterns() {
    run_test_actions([
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "percent" }).format(0.2)"#,
            js_string!("20%"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("tr", { style: "percent" }).format(0.2)"#,
            js_string!("%20"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("de-DE", { style: "percent" }).format(0.2)"#,
            js_string!("20\u{a0}%"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "percent", signDisplay: "always" }).format(0.2)"#,
            js_string!("+20%"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "percent", signDisplay: "negative" }).format(-0)"#,
            js_string!("0%"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "percent", notation: "scientific" }).format(0.0123)"#,
            js_string!("1E0%"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-u-nu-arab", { style: "percent" }).format(0.2)"#,
            js_string!("٢٠%"),
        ),
        TestAction::assert_eq(
            r#"
                const formatter = new Intl.NumberFormat("en-US", {
                    style: "percent",
                    signDisplay: "always"
                });
                JSON.stringify([
                    formatter.format(NaN),
                    formatter.format(Infinity),
                    formatter.format(-Infinity),
                ]);
            "#,
            js_string!(r#"["+NaN%","+∞%","-∞%"]"#),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn percent_style_preserves_structured_parts() {
    run_test_actions([
        TestAction::assert_eq(
            r#"JSON.stringify(new Intl.NumberFormat("en-US", { style: "percent" }).formatToParts(-123))"#,
            js_string!(
                r#"[{"type":"minusSign","value":"-"},{"type":"integer","value":"12"},{"type":"group","value":","},{"type":"integer","value":"300"},{"type":"percentSign","value":"%"}]"#
            ),
        ),
        TestAction::assert_eq(
            r#"JSON.stringify(new Intl.NumberFormat("de-DE", { style: "percent" }).formatToParts(0.2))"#,
            js_string!(
                r#"[{"type":"integer","value":"20"},{"type":"literal","value":" "},{"type":"percentSign","value":"%"}]"#
            ),
        ),
        TestAction::assert_eq(
            r#"JSON.stringify(new Intl.NumberFormat("en-US", { style: "percent", signDisplay: "always" }).formatToParts(NaN))"#,
            js_string!(
                r#"[{"type":"plusSign","value":"+"},{"type":"nan","value":"NaN"},{"type":"percentSign","value":"%"}]"#
            ),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn special_values_use_localized_symbols_for_every_notation() {
    run_test_actions([
        TestAction::assert_eq(
            r#"
                JSON.stringify([
                    new Intl.NumberFormat("zh-TW").format(NaN),
                    new Intl.NumberFormat("zh-TW", { notation: "scientific" }).format(NaN),
                    new Intl.NumberFormat("zh-TW", { notation: "compact" }).format(NaN),
                ])
            "#,
            js_string!(r#"["非數值","非數值","非數值"]"#),
        ),
        TestAction::assert_eq(
            r#"JSON.stringify(new Intl.NumberFormat("zh-TW").formatToParts(NaN))"#,
            js_string!(r#"[{"type":"nan","value":"非數值"}]"#),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn unit_style_uses_localized_patterns_and_plural_forms() {
    run_test_actions([
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "unit", unit: "meter", unitDisplay: "long" }).format(1)"#,
            js_string!("1 meter"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "unit", unit: "meter", unitDisplay: "long" }).format(2)"#,
            js_string!("2 meters"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "unit", unit: "kilometer-per-hour", unitDisplay: "long" }).format(-987)"#,
            js_string!("-987 kilometers per hour"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("de-DE", { style: "unit", unit: "kilometer-per-hour", unitDisplay: "long" }).format(987)"#,
            js_string!("987 Kilometer pro Stunde"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("ja-JP", { style: "unit", unit: "kilometer-per-hour", unitDisplay: "long" }).format(-987)"#,
            js_string!("時速 -987 キロメートル"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("ko-KR", { style: "unit", unit: "kilometer-per-hour", unitDisplay: "long" }).format(987)"#,
            js_string!("시속 987킬로미터"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("zh-TW", { style: "unit", unit: "kilometer-per-hour", unitDisplay: "long" }).format(987)"#,
            js_string!("每小時 987 公里"),
        ),
        TestAction::assert_eq(
            r#"new Intl.NumberFormat("en-US", { style: "unit", unit: "percent" }).format(12)"#,
            js_string!("12%"),
        ),
        TestAction::assert_eq(
            r#"
                const formatter = new Intl.NumberFormat("en-US", {
                    style: "unit",
                    unit: "meter",
                    unitDisplay: "long"
                });
                JSON.stringify([
                    formatter.format(NaN),
                    formatter.format(Infinity),
                    formatter.format(-Infinity),
                ]);
            "#,
            js_string!(r#"["NaN meters","∞ meters","-∞ meters"]"#),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn unit_style_preserves_structured_parts() {
    run_test_actions([
        TestAction::assert_eq(
            r#"JSON.stringify(new Intl.NumberFormat("en-US", { style: "unit", unit: "kilometer-per-hour", unitDisplay: "long" }).formatToParts(-987))"#,
            js_string!(
                r#"[{"type":"minusSign","value":"-"},{"type":"integer","value":"987"},{"type":"literal","value":" "},{"type":"unit","value":"kilometers per hour"}]"#
            ),
        ),
        TestAction::assert_eq(
            r#"JSON.stringify(new Intl.NumberFormat("en-US", { style: "unit", unit: "percent" }).formatToParts(-12))"#,
            js_string!(
                r#"[{"type":"minusSign","value":"-"},{"type":"integer","value":"12"},{"type":"unit","value":"%"}]"#
            ),
        ),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn compound_units_fall_back_to_locale_composition() {
    run_test_actions([TestAction::assert_eq(
        r#"new Intl.NumberFormat("en-US", { style: "unit", unit: "acre-per-bit", unitDisplay: "long" }).format(2)"#,
        js_string!("2 acres per bit"),
    )]);
}

#[test]
fn special_number_parts_are_tagged() {
    let mut parts = PartsCollector::new(UnmarkedStyle::Ignore);
    SpecialValue {
        value: "∞",
        part: "infinity",
    }
    .write_to_parts(&mut parts)
    .unwrap();
    assert_eq!(
        parts.parts,
        [FormattedPart {
            kind: "infinity",
            value: "∞".to_owned(),
        }]
    );
}

#[test]
fn intl_mathematical_value_preserves_special_values() {
    assert!(matches!(
        IntlMathematicalValue::try_from_f64(f64::NAN),
        Ok(IntlMathematicalValue::NaN)
    ));
    assert!(matches!(
        IntlMathematicalValue::try_from_f64(f64::INFINITY),
        Ok(IntlMathematicalValue::Infinity { negative: false })
    ));
    assert!(matches!(
        IntlMathematicalValue::try_from_f64(f64::NEG_INFINITY),
        Ok(IntlMathematicalValue::Infinity { negative: true })
    ));

    assert!(matches!(
        js_string_to_intl_mathematical_value(&js_string!("not a number")),
        IntlMathematicalValue::NaN
    ));
    assert!(matches!(
        js_string_to_intl_mathematical_value(&js_string!("-Infinity")),
        IntlMathematicalValue::Infinity { negative: true }
    ));

    let IntlMathematicalValue::Finite(value) =
        js_string_to_intl_mathematical_value(&js_string!("0x2a"))
    else {
        panic!("a valid numeric string must produce a finite value");
    };
    assert_eq!(value, Decimal::from(42));
}

#[test]
fn intl_mathematical_string_bounds_preserve_exact_values_between_them() {
    let first_overflow = (BigInt::from(1) << 1024_usize) - (BigInt::from(1) << 970_usize);
    let last_finite = &first_overflow - 1_u8;
    let exact = Decimal::try_from_str(&last_finite.to_string()).unwrap();

    for (prefix, radix) in [("", 10), ("0x", 16), ("0o", 8), ("0b", 2)] {
        let overflow = format!("{prefix}{}", first_overflow.to_str_radix(radix));
        let finite = format!("{prefix}{}", last_finite.to_str_radix(radix));
        assert_eq!(
            js_string_to_intl_mathematical_value(&js_string!(overflow)),
            IntlMathematicalValue::Infinity { negative: false }
        );
        assert_eq!(
            js_string_to_intl_mathematical_value(&js_string!(finite)),
            IntlMathematicalValue::Finite(exact.clone())
        );
    }

    for value in ["-1e-99999", "-0.", "-0e+2"] {
        assert_eq!(
            js_string_to_intl_mathematical_value(&js_string!(value)),
            IntlMathematicalValue::Finite(Decimal::from(0).with_sign(Sign::Negative))
        );
    }
}

#[test]
fn intl_mathematical_strings_use_ecmascript_numeric_syntax() {
    for (input, expected) in [
        ("1.", "1"),
        ("1.e+2", "100"),
        ("1.0000000000000001e+0", "1.0000000000000001"),
        (".5E1", "5"),
    ] {
        let IntlMathematicalValue::Finite(mut value) =
            js_string_to_intl_mathematical_value(&js_string!(input))
        else {
            panic!("expected a finite value for {input}");
        };
        value.trim_start();
        assert_eq!(value, Decimal::try_from_str(expected).unwrap(), "{input}");
    }
    for input in [".e2", "0x+2a", "0x_2a", "-inf", "+infinity"] {
        assert_eq!(
            js_string_to_intl_mathematical_value(&js_string!(input)),
            IntlMathematicalValue::NaN
        );
    }
}

#[test]
fn u16_to_rounding_increment_sunny_day() {
    #[rustfmt::skip]
    let valid_cases: [(u16, RoundingIncrement); 15] = [
        // Singles
        (1, RoundingIncrement::from_parts(MultiplesOf1, 0).unwrap()),
        (2, RoundingIncrement::from_parts(MultiplesOf2, 0).unwrap()),
        (5, RoundingIncrement::from_parts(MultiplesOf5, 0).unwrap()),
        // Tens
        (10, RoundingIncrement::from_parts(MultiplesOf1, 1).unwrap()),
        (20, RoundingIncrement::from_parts(MultiplesOf2, 1).unwrap()),
        (25, RoundingIncrement::from_parts(MultiplesOf25, 0).unwrap()),
        (50, RoundingIncrement::from_parts(MultiplesOf5, 1).unwrap()),
        // Hundreds
        (100, RoundingIncrement::from_parts(MultiplesOf1, 2).unwrap()),
        (200, RoundingIncrement::from_parts(MultiplesOf2, 2).unwrap()),
        (250, RoundingIncrement::from_parts(MultiplesOf25, 1).unwrap()),
        (500, RoundingIncrement::from_parts(MultiplesOf5, 2).unwrap()),
        // Thousands
        (1000, RoundingIncrement::from_parts(MultiplesOf1, 3).unwrap()),
        (2000, RoundingIncrement::from_parts(MultiplesOf2, 3).unwrap()),
        (2500, RoundingIncrement::from_parts(MultiplesOf25, 2).unwrap()),
        (5000, RoundingIncrement::from_parts(MultiplesOf5, 3).unwrap()),
    ];

    for (num, increment) in valid_cases {
        assert_eq!(RoundingIncrement::from_u16(num), Some(increment));
        assert_eq!(increment.to_u16(), num);
    }
}

#[test]
fn u16_to_rounding_increment_rainy_day() {
    const INVALID_CASES: [u16; 9] = [0, 4, 6, 24, 10000, 65535, 7373, 140, 1500];

    for num in INVALID_CASES {
        assert!(RoundingIncrement::from_u16(num).is_none());
    }
}

#[cfg(feature = "intl_bundled")]
#[test]
fn migrated_unit_data_preserves_format_and_parts_across_categories() {
    run_test_actions([TestAction::assert(
        r#"
        ["en", "nb", "ar"].every(locale =>
            ["byte", "megabit", "celsius", "fahrenheit", "degree", "percent", "meter", "liter"].every(unit =>
                ["long", "short", "narrow"].every(unitDisplay => {
                    const nf = new Intl.NumberFormat(locale, {style: "unit", unit, unitDisplay});
                    return [0, 1, 2, 5, -3].every(value => {
                        const parts = nf.formatToParts(value);
                        return parts.some(part => part.type === "unit") &&
                            parts.map(part => part.value).join("") === nf.format(value);
                    });
                })
            )
        )
    "#,
    )]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn currency_names_follow_the_number() {
    let cases = [
        ("en-US", "USD", 2, "1", "1.00 US dollars"),
        ("en-US", "USD", 0, "1", "1 US dollar"),
        ("en-US", "USD", 2, "-5", "-5.00 US dollars"),
        ("en-US", "USD", 2, "NaN", "NaN US dollars"),
        ("en-US", "XQQ", 2, "2", "2.00 XQQ"),
        ("nb-NO", "NOK", 2, "1234.5", "1\u{a0}234,50 norske kroner"),
        ("pl-PL", "PLN", 0, "3", "3 złote polskie"),
        ("ja-JP", "JPY", 0, "100", "100円"),
    ];
    run_test_actions(cases.map(|(locale, currency, digits, number, expected)| {
        TestAction::assert_eq(
            format!(
                r#"new Intl.NumberFormat("{locale}", {{
                    style: "currency",
                    currency: "{currency}",
                    currencyDisplay: "name",
                    minimumFractionDigits: {digits},
                    maximumFractionDigits: {digits},
                }}).format({number})"#
            ),
            js_string!(expected),
        )
    }));
    run_test_actions([TestAction::assert_eq(
        r#"
            JSON.stringify(new Intl.NumberFormat("en-US", {
                style: "currency",
                currency: "USD",
                currencyDisplay: "name",
            }).formatToParts(5))
        "#,
        js_string!(
            r#"[{"type":"integer","value":"5"},{"type":"decimal","value":"."},{"type":"fraction","value":"00"},{"type":"literal","value":" "},{"type":"currency","value":"US dollars"}]"#
        ),
    )]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn a_locale_can_write_a_code_where_others_have_a_symbol() {
    let cases = [
        ("en-US", "JPY", "standard", "¥5"),
        ("nb-NO", "JPY", "standard", "5\u{a0}JPY"),
        ("nb-NO", "EUR", "standard", "5\u{a0}€"),
        ("sv-SE", "GBP", "standard", "5\u{a0}GBP"),
        ("de-DE", "EUR", "standard", "5\u{a0}€"),
        ("de-CH", "EUR", "standard", "EUR\u{a0}5"),
        ("nb-NO", "NOK", "accounting", "kr\u{a0}5"),
    ];
    run_test_actions(cases.map(|(locale, currency, sign, expected)| {
        TestAction::assert_eq(
            format!(
                r#"new Intl.NumberFormat("{locale}", {{
                    style: "currency",
                    currency: "{currency}",
                    currencySign: "{sign}",
                    maximumFractionDigits: 0,
                }}).format(5)"#
            ),
            js_string!(expected),
        )
    }));
}
