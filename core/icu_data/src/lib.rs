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
    /// Supplemental calendar and dateTimeField display names for `Intl.DisplayNames`.
    BoaDisplayNamesSupplementalV1,
    "boa/displaynames/supplemental/v1",
    DisplayNamesSupplemental<'static>,
);

/// Locale-specific calendar and dateTimeField display names for `Intl.DisplayNames`.
///
/// Entries are packed as `<code>\t<name>\n` lines so postcard deserialization stays zero-copy.
#[derive(Debug, Clone, PartialEq, Default, Yokeable, ZeroFrom)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "datagen", derive(serde::Serialize, databake::Bake))]
#[cfg_attr(feature = "datagen", databake(path = boa_icu_data))]
pub struct DisplayNamesSupplemental<'data> {
    /// Newline-separated `<calendar_code>\t<display_name>` entries.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub calendars: Cow<'data, str>,

    /// Newline-separated `<style>/<field>\t<display_name>` entries.
    #[cfg_attr(feature = "serde", serde(borrow))]
    pub date_time_fields: Cow<'data, str>,
}

impl DisplayNamesSupplemental<'_> {
    /// Looks up a calendar display name by canonical calendar identifier (e.g. `"gregory"`).
    #[must_use]
    pub fn calendar(&self, code: &str) -> Option<&str> {
        lookup_packed(&self.calendars, code)
    }

    /// Looks up a dateTimeField display name by `"<style>/<field>"` key (e.g. `"short/year"`).
    #[must_use]
    pub fn date_time_field(&self, key: &str) -> Option<&str> {
        lookup_packed(&self.date_time_fields, key)
    }
}

fn lookup_packed<'a>(packed: &'a str, key: &str) -> Option<&'a str> {
    for line in packed.lines() {
        if let Some((k, v)) = line.split_once('\t')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

icu_provider::data_struct!(
    DisplayNamesSupplemental<'_>,
    #[cfg(feature = "datagen")]
);

/// All supplemental markers currently defined by this crate.
pub const MARKERS: &[DataMarkerInfo] = &[
    BoaNumberSpecialSymbolsV2::INFO,
    BoaCurrencyAccountingPatternsV1::INFO,
    BoaUnitsDisplayNamesV1::INFO,
    BoaDisplayNamesSupplementalV1::INFO,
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
    icu_experimental::dimension::provider::currency::displayname::CurrencyDisplaynameV1::INFO,
    icu_experimental::dimension::provider::currency::essentials::CurrencyEssentialsV1::INFO,
    icu_experimental::dimension::provider::currency::fractions::CurrencyFractionsV1::INFO,
    icu_experimental::dimension::provider::currency::symbols::CurrencySymbolsV1::INFO,
    icu_experimental::dimension::provider::percent::DecimalPercentV1::INFO,
    icu_experimental::dimension::provider::units::essentials::UnitsEssentialsV1::INFO,
    icu_experimental::displaynames::provider::LocaleNamesLanguageV0::INFO,
    icu_experimental::displaynames::provider::LocaleNamesLocaleV0::INFO,
    icu_experimental::displaynames::provider::LocaleNamesRegionV0::INFO,
    icu_experimental::displaynames::provider::LocaleNamesScriptV0::INFO,
    icu_experimental::displaynames::provider::LocaleNamesVariantV0::INFO,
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
];
