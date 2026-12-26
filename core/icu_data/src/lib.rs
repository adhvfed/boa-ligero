//! Shared ICU4X data contracts used by Boa's ECMA-402 implementation.
//!
//! ICU4X does not yet expose every piece of CLDR number-format data required by
//! ECMA-402. Keeping those schemas in a small, engine-independent crate lets
//! both Boa's bundled provider and custom providers supply the missing data.
//! The experimental marker catalog also keeps generation and runtime routing in sync.

#![no_std]
#![allow(single_use_lifetimes, unused_crate_dependencies)]

extern crate alloc;

use alloc::borrow::Cow;

use icu_provider::prelude::*;
use yoke::Yokeable;
use zerofrom::ZeroFrom;

/// Sorted list of active ISO 4217 currency codes supported by Boa's `Intl` APIs
/// (`Intl.supportedValuesOf("currency")` and `Intl.DisplayNames` with `type: "currency"`).
pub const SUPPORTED_CURRENCIES: &[&str] = &[
    "AED", "AFN", "ALL", "AMD", "ANG", "AOA", "ARS", "AUD", "AWG", "AZN", "BAM", "BBD", "BDT",
    "BGN", "BHD", "BIF", "BMD", "BND", "BOB", "BRL", "BSD", "BTN", "BWP", "BYN", "BZD", "CAD",
    "CDF", "CHF", "CLP", "CNY", "COP", "CRC", "CUC", "CUP", "CVE", "CZK", "DJF", "DKK", "DOP",
    "DZD", "EGP", "ERN", "ETB", "EUR", "FJD", "FKP", "GBP", "GEL", "GHS", "GIP", "GMD", "GNF",
    "GTQ", "GYD", "HKD", "HNL", "HRK", "HTG", "HUF", "IDR", "ILS", "INR", "IQD", "IRR", "ISK",
    "JMD", "JOD", "JPY", "KES", "KGS", "KHR", "KMF", "KPW", "KRW", "KWD", "KYD", "KZT", "LAK",
    "LBP", "LKR", "LRD", "LSL", "LYD", "MAD", "MDL", "MGA", "MKD", "MMK", "MNT", "MOP", "MRU",
    "MUR", "MVR", "MWK", "MXN", "MYR", "MZN", "NAD", "NGN", "NIO", "NOK", "NPR", "NZD", "OMR",
    "PAB", "PEN", "PGK", "PHP", "PKR", "PLN", "PYG", "QAR", "RON", "RSD", "RUB", "RWF", "SAR",
    "SBD", "SCR", "SDG", "SEK", "SGD", "SHP", "SLE", "SLL", "SOS", "SRD", "SSP", "STN", "SVC",
    "SYP", "SZL", "THB", "TJS", "TMT", "TND", "TOP", "TRY", "TTD", "TWD", "TZS", "UAH", "UGX",
    "USD", "UYU", "UZS", "VED", "VES", "VND", "VUV", "WST", "XAF", "XCD", "XDR", "XOF", "XPF",
    "YER", "ZAR", "ZMW",
];

icu_provider::data_marker!(
    /// Locale- and numbering-system-specific symbols used by number formatting.
    BoaNumberSpecialSymbolsV2,
    "boa/number/special/symbols/v2",
    NumberSpecialSymbols<'static>,
    #[cfg(feature = "datagen")]
    attributes_domain = "numbering_system"
);

/// Locale- and numbering-system-specific symbols used by number formatting.
#[derive(Debug, Clone, PartialEq, Yokeable, ZeroFrom)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "datagen", derive(serde::Serialize, databake::Bake))]
#[cfg_attr(feature = "datagen", databake(path = boa_icu_data))]
pub struct NumberSpecialSymbols<'data> {
    /// The localized representation of positive infinity.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub infinity: Cow<'data, str>,

    /// The localized representation of `NaN`.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub nan: Cow<'data, str>,

    /// The localized separator between a significand and its exponent.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub exponential: Cow<'data, str>,

    /// The localized sign used to mark an approximate number.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub approximately_sign: Cow<'data, str>,

    /// The locale-specific infix placed between distinct range endpoints.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub range_separator: Cow<'data, str>,
}

icu_provider::data_struct!(
    NumberSpecialSymbols<'_>,
    #[cfg(feature = "datagen")]
);

icu_provider::data_marker!(
    /// Locale-specific negative currency patterns for accounting notation.
    BoaCurrencyAccountingPatternsV1,
    "boa/currency/accounting/patterns/v1",
    CurrencyAccountingPatterns<'static>,
);

/// Locale-specific negative currency patterns for accounting notation.
///
/// The patterns retain typed `number`, `currency`, and optional `minusSign`
/// placeholders so formatting parts remain structured.
#[derive(Debug, Clone, PartialEq, Yokeable, ZeroFrom)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "datagen", derive(serde::Serialize, databake::Bake))]
#[cfg_attr(feature = "datagen", databake(path = boa_icu_data))]
pub struct CurrencyAccountingPatterns<'data> {
    /// The explicit negative accounting pattern for symbolic currency displays.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub standard: Option<CurrencyAccountingPattern<'data>>,

    /// The explicit negative accounting pattern used when a currency display
    /// adjacent to the number begins or ends with a letter.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub alpha_next_to_number: Option<CurrencyAccountingPattern<'data>>,

    /// The localized minus sign substituted for the `minusSign` placeholder.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub minus_sign: Cow<'data, str>,
}

/// A negative accounting pattern split around its typed placeholders.
#[derive(Debug, Clone, PartialEq, Yokeable, ZeroFrom)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "datagen", derive(serde::Serialize, databake::Bake))]
#[cfg_attr(feature = "datagen", databake(path = boa_icu_data))]
pub struct CurrencyAccountingPattern<'data> {
    /// Text before the first placeholder.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub prefix: Cow<'data, str>,

    /// Text between the first and second placeholders.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub infix: Cow<'data, str>,

    /// Text between the second and optional third placeholders.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub second_infix: Cow<'data, str>,

    /// Text after the last placeholder.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub suffix: Cow<'data, str>,

    /// The placeholder order in this pattern.
    pub order: CurrencyAccountingPlaceholderOrder,
}

/// Placeholder orders supported by CLDR negative accounting patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Yokeable, ZeroFrom)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "datagen", derive(serde::Serialize, databake::Bake))]
#[cfg_attr(feature = "datagen", databake(path = boa_icu_data))]
#[non_exhaustive]
pub enum CurrencyAccountingPlaceholderOrder {
    /// Number, then currency.
    NumberCurrency,
    /// Currency, then number.
    CurrencyNumber,
    /// Minus sign, currency, then number.
    MinusCurrencyNumber,
    /// Minus sign, number, then currency.
    MinusNumberCurrency,
    /// Currency, minus sign, then number.
    CurrencyMinusNumber,
    /// Currency, number, then minus sign.
    CurrencyNumberMinus,
    /// Number, minus sign, then currency.
    NumberMinusCurrency,
    /// Number, currency, then minus sign.
    NumberCurrencyMinus,
}

icu_provider::data_struct!(
    CurrencyAccountingPatterns<'_>,
    #[cfg(feature = "datagen")]
);

icu_provider::data_marker!(
    /// Supplemental locale display patterns, calendar names, and dateTimeField names for `Intl.DisplayNames`.
    BoaDisplayNamesV1,
    "boa/display/names/v1",
    DisplayNamesSupplemental<'static>,
);

/// Display names for a single ECMA-402 `dateTimeField` across `long`, `short`, and `narrow` styles.
#[derive(Debug, Clone, PartialEq, Yokeable, ZeroFrom)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "datagen", derive(serde::Serialize, databake::Bake))]
#[cfg_attr(feature = "datagen", databake(path = boa_icu_data))]
pub struct DateTimeFieldDisplayNames<'data> {
    /// Display name for `style: "long"`.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub long: Cow<'data, str>,

    /// Display name for `style: "short"`, or `None` when identical to `long`.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub short: Option<Cow<'data, str>>,

    /// Display name for `style: "narrow"`, or `None` when identical to `short` (or `long`).
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub narrow: Option<Cow<'data, str>>,
}

/// Supplemental display names data not yet exposed by `icu_experimental::displaynames`.
#[derive(Debug, Clone, PartialEq, Yokeable, ZeroFrom)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "datagen", derive(serde::Serialize, databake::Bake))]
#[cfg_attr(feature = "datagen", databake(path = boa_icu_data))]
pub struct DisplayNamesSupplemental<'data> {
    /// CLDR `localeDisplayPattern.localePattern` (e.g. `"{0} ({1})"`).
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub locale_pattern: Cow<'data, str>,

    /// CLDR `localeDisplayPattern.localeSeparator` (e.g. `"{0}, {1}"`).
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub locale_separator: Cow<'data, str>,

    /// Zero-copy `\n`-delimited table of sorted `canonical_calendar_id\0display_name` records.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub calendars: Cow<'data, str>,

    /// Display names for the 12 ECMA-402 `dateTimeField` codes in fixed index order:
    /// `[era, year, quarter, month, weekOfYear, weekday, day, dayPeriod, hour, minute, second, timeZoneName]`.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub date_time_fields: [DateTimeFieldDisplayNames<'data>; 12],

    /// Comma-separated region codes whose CLDR `alt-short` display name equals the code itself
    /// (e.g. `"UN,US"` in English), which `icu_provider_source`'s legacy `LocaleNamesRegionV0`
    /// exporter strips as trivial identity entries.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub short_region_identities: Cow<'data, str>,
}

impl DisplayNamesSupplemental<'_> {
    /// Looks up the localized display name for a canonical calendar identifier.
    #[must_use]
    pub fn calendar_name(&self, canonical_key: &str) -> Option<&str> {
        for record in self.calendars.split('\n') {
            if let Some((key, value)) = record.split_once('\0')
                && key == canonical_key
            {
                return Some(value);
            }
        }
        None
    }

    /// Returns the region code slice from this payload if CLDR defines `<code>-alt-short`
    /// with value equal to `code`.
    #[must_use]
    pub fn short_region_identity(&self, code: &str) -> Option<&str> {
        if self.short_region_identities.is_empty() {
            return None;
        }
        self.short_region_identities
            .split(',')
            .find(|&entry| entry == code)
    }
}

icu_provider::data_struct!(
    DisplayNamesSupplemental<'_>,
    #[cfg(feature = "datagen")]
);

icu_provider::data_marker!(
    /// Localized currency display names and symbols for `Intl.DisplayNames` with `type: "currency"`.
    BoaCurrencyDisplayNamesV1,
    "boa/currency/display/names/v1",
    CurrencyDisplayNames<'static>,
);

/// Locale-specific currency display names stored as a zero-copy `\n`-delimited table.
///
/// Each record has the format `CODE\0long\0short\0narrow`, where `short` and `narrow` are
/// empty strings when they fall back to the preceding form (`short` -> `CODE`, `narrow` -> `short`).
#[derive(Debug, Clone, PartialEq, Yokeable, ZeroFrom)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "datagen", derive(serde::Serialize, databake::Bake))]
#[cfg_attr(feature = "datagen", databake(path = boa_icu_data))]
pub struct CurrencyDisplayNames<'data> {
    /// Zero-copy `\n`-delimited currency records sorted by 3-letter uppercase ISO 4217 code.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub entries: Cow<'data, str>,
}

/// Borrowed view of a single currency's localized display names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CurrencyDisplayName<'a> {
    /// `style: "long"` display name.
    pub long: &'a str,
    /// `style: "short"` symbol, or `None` when identical to the currency code.
    pub short: Option<&'a str>,
    /// `style: "narrow"` symbol, or `None` when identical to `short` (or the currency code).
    pub narrow: Option<&'a str>,
}

impl CurrencyDisplayNames<'_> {
    /// Looks up the localized display names for a 3-letter uppercase ISO 4217 currency code.
    #[must_use]
    pub fn get(&self, code: &str) -> Option<CurrencyDisplayName<'_>> {
        if code.len() != 3 {
            return None;
        }
        for record in self.entries.split('\n') {
            if record.len() < 4 || &record.as_bytes()[..3] != code.as_bytes() {
                continue;
            }
            let rest = record.get(4..)?;
            let mut fields = rest.split('\0');
            let long = fields.next()?;
            let short = fields.next().filter(|s| !s.is_empty());
            let narrow = fields.next().filter(|s| !s.is_empty());
            return Some(CurrencyDisplayName {
                long,
                short,
                narrow,
            });
        }
        None
    }
}

icu_provider::data_struct!(
    CurrencyDisplayNames<'_>,
    #[cfg(feature = "datagen")]
);

/// All supplemental markers currently defined by this crate.
pub const MARKERS: &[DataMarkerInfo] = &[
    BoaNumberSpecialSymbolsV2::INFO,
    BoaCurrencyAccountingPatternsV1::INFO,
    BoaUnitsDisplayNamesV1::INFO,
    BoaDisplayNamesV1::INFO,
    BoaCurrencyDisplayNamesV1::INFO,
];

/// Unit patterns for every ECMA-402 sanctioned unit, including categories not
/// covered by ICU4X's categorized unit inventory.
pub use icu_experimental::dimension::provider::units::display_names::UnitsDisplayNames;
icu_provider::data_marker!(
    /// Complete ECMA-402 unit-name inventory.
    BoaUnitsDisplayNamesV1,
    "boa/units/display/names/v1",
    UnitsDisplayNames<'static>,
    #[cfg(feature = "datagen")]
    attributes_domain = "units"
);

/// ICU experimental markers shared by data generation and runtime routing.
pub const EXPERIMENTAL_MARKERS: &[DataMarkerInfo] = &[
    icu_experimental::dimension::provider::currency::essentials::CurrencyEssentialsV1::INFO,
    icu_experimental::dimension::provider::currency::fractions::CurrencyFractionsV1::INFO,
    icu_experimental::dimension::provider::currency::symbols::CurrencySymbolsV1::INFO,
    icu_experimental::dimension::provider::percent::DecimalPercentV1::INFO,
    icu_experimental::dimension::provider::units::essentials::UnitsEssentialsV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeDayLongV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeHourLongV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeMinuteLongV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeMonthLongV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeQuarterLongV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeSecondLongV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeWeekLongV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeYearLongV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeDayNarrowV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeHourNarrowV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeMinuteNarrowV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeMonthNarrowV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeQuarterNarrowV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeSecondNarrowV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeWeekNarrowV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeYearNarrowV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeDayShortV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeHourShortV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeMinuteShortV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeMonthShortV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeQuarterShortV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeSecondShortV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeWeekShortV1::INFO,
    icu_experimental::relativetime::provider::DatetimeRelativeYearShortV1::INFO,
    icu_experimental::displaynames::provider::LocaleNamesLanguageV0::INFO,
    icu_experimental::displaynames::provider::LocaleNamesLocaleV0::INFO,
    icu_experimental::displaynames::provider::LocaleNamesRegionV0::INFO,
    icu_experimental::displaynames::provider::LocaleNamesScriptV0::INFO,
    icu_experimental::displaynames::provider::LocaleNamesVariantV0::INFO,
];
