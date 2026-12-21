//! Boa's implementation of ECMAScript's `Intl.DurationFormat` builtin object.
//!
//! More information:
//!  - [ECMA-402 reference][spec]
//!  - [MDN documentation][mdn]
//!
//! [spec]: https://tc39.es/ecma402/#durationformat-objects
//! [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/DurationFormat

use std::fmt::Write as _;

use boa_gc::{Finalize, Trace};
use fixed_decimal::{Decimal, Sign, SignDisplay};
use icu_decimal::{
    DecimalFormatterPreferences, options::GroupingStrategy, preferences::NumberingSystem,
    provider::DecimalSymbolsV1,
};
use icu_list::{ListFormatter, ListFormatterPreferences, options::ListFormatterOptions};
use icu_locale::Locale;
use writeable::Writeable;

use crate::{
    Context, JsArgs, JsData, JsExpect, JsNativeError, JsResult, JsString, JsValue,
    builtins::{
        Array, BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject, OrdinaryObject,
        options::{get_option, get_options_object},
    },
    context::{
        icu::IntlProvider,
        intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    },
    js_string,
    object::{JsObject, internal_methods::get_prototype_from_constructor},
    property::Attribute,
    realm::Realm,
    symbol::JsSymbol,
};

use super::{
    Service,
    locale::{canonicalize_locale_list, filter_locales, resolve_locale},
    number_format::{IntlMathematicalValue, NumberFormat},
    options::{IntlOptions, get_number_option},
};

mod options;
use options::{
    DateUnitStyle, DurationFormatStyle, DurationUnitDisplay, DurationUnitStyle, SubSecondUnitStyle,
    TimeUnitStyle,
};

/// A validated ECMA-402 Duration Record with exact integer fields.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DurationRecord {
    pub(crate) years: i128,
    pub(crate) months: i128,
    pub(crate) weeks: i128,
    pub(crate) days: i128,
    pub(crate) hours: i128,
    pub(crate) minutes: i128,
    pub(crate) seconds: i128,
    pub(crate) milliseconds: i128,
    pub(crate) microseconds: i128,
    pub(crate) nanoseconds: i128,
}

impl DurationRecord {
    pub(crate) fn from_temporal(duration: &temporal_rs::Duration) -> Self {
        Self {
            years: i128::from(duration.years()),
            months: i128::from(duration.months()),
            weeks: i128::from(duration.weeks()),
            days: i128::from(duration.days()),
            hours: i128::from(duration.hours()),
            minutes: i128::from(duration.minutes()),
            seconds: i128::from(duration.seconds()),
            milliseconds: i128::from(duration.milliseconds()),
            microseconds: duration.microseconds(),
            nanoseconds: duration.nanoseconds(),
        }
    }

    const fn is_negative(&self) -> bool {
        self.years < 0
            || self.months < 0
            || self.weeks < 0
            || self.days < 0
            || self.hours < 0
            || self.minutes < 0
            || self.seconds < 0
            || self.milliseconds < 0
            || self.microseconds < 0
            || self.nanoseconds < 0
    }
}

/// A single formatted part produced by `PartitionDurationFormatPattern`.
#[derive(Debug, Clone)]
struct DurationPart {
    kind: &'static str,
    value: String,
    unit: Option<&'static str>,
}

/// Custom `PartsWrite` sink for `icu_list::ListFormatter` that expands each
/// `"element"` part into its pre-formatted `DurationPart` list without ever
/// merging adjacent `"element"` parts (important for separator-less narrow lists).
struct DurationListSink {
    elements: std::vec::IntoIter<Vec<DurationPart>>,
    output: Vec<DurationPart>,
    in_element: bool,
    current_literal: String,
}

impl DurationListSink {
    fn new(elements: Vec<Vec<DurationPart>>) -> Self {
        Self {
            elements: elements.into_iter(),
            output: Vec::new(),
            in_element: false,
            current_literal: String::new(),
        }
    }

    fn flush_literal(&mut self) {
        if !self.current_literal.is_empty() {
            let value = std::mem::take(&mut self.current_literal);
            if let Some(last) = self.output.last_mut()
                && last.kind == "literal"
                && last.unit.is_none()
            {
                last.value.push_str(&value);
            } else {
                self.output.push(DurationPart {
                    kind: "literal",
                    value,
                    unit: None,
                });
            }
        }
    }
}

impl core::fmt::Write for DurationListSink {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        if !self.in_element {
            self.current_literal.push_str(s);
        }
        Ok(())
    }
}

impl writeable::PartsWrite for DurationListSink {
    type SubPartsWrite = Self;

    fn with_part(
        &mut self,
        part: writeable::Part,
        mut write: impl FnMut(&mut Self::SubPartsWrite) -> core::fmt::Result,
    ) -> core::fmt::Result {
        if part.value == "element" {
            self.flush_literal();
            let prev = self.in_element;
            self.in_element = true;
            let res = write(self);
            self.in_element = prev;
            if let Some(parts) = self.elements.next() {
                self.output.extend(parts);
            }
            res
        } else {
            let prev = self.in_element;
            self.in_element = false;
            let res = write(self);
            self.flush_literal();
            self.in_element = prev;
            res
        }
    }
}

/// Extracts the locale's CLDR time separator (e.g. `":"` for `en`, `"."` for `fi`).
fn resolve_time_separator(locale: &Locale, provider: &IntlProvider) -> String {
    struct SeparatorExtractor {
        active_part: Option<&'static str>,
        saw_hour: bool,
        found: Option<String>,
        literal_buf: String,
    }

    impl core::fmt::Write for SeparatorExtractor {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            if self.saw_hour && self.found.is_none() && self.active_part.is_none() {
                self.literal_buf.push_str(s);
            }
            Ok(())
        }
    }

    impl writeable::PartsWrite for SeparatorExtractor {
        type SubPartsWrite = Self;

        fn with_part(
            &mut self,
            part: writeable::Part,
            mut write: impl FnMut(&mut Self::SubPartsWrite) -> core::fmt::Result,
        ) -> core::fmt::Result {
            if part.value == "hour" {
                self.saw_hour = true;
                self.literal_buf.clear();
            } else if part.value == "minute"
                && self.saw_hour
                && self.found.is_none()
                && !self.literal_buf.is_empty()
            {
                self.found = Some(std::mem::take(&mut self.literal_buf));
            }
            let prev = self.active_part.replace(part.value);
            let res = write(self);
            self.active_part = prev;
            res
        }
    }

    let prefs = icu_datetime::DateTimeFormatterPreferences::from(locale);
    let Ok(formatter) = icu_datetime::NoCalendarFormatter::try_new_with_buffer_provider(
        provider.erased_provider(),
        prefs,
        icu_datetime::fieldsets::T::medium(),
    ) else {
        return ":".to_owned();
    };
    let Ok(sample_time) = icu_time::Time::try_new(1, 2, 3, 0) else {
        return ":".to_owned();
    };
    let mut extractor = SeparatorExtractor {
        active_part: None,
        saw_hour: false,
        found: None,
        literal_buf: String::new(),
    };
    if formatter
        .format(&sample_time)
        .write_to_parts(&mut extractor)
        .is_ok()
        && let Some(sep) = extractor.found
    {
        return sep;
    }
    ":".to_owned()
}

/// JavaScript `Intl.DurationFormat` object.
#[derive(Debug, Trace, Finalize, JsData)]
// Safety: `DurationFormat` only contains non-traceable types.
#[boa_gc(unsafe_empty_trace)]
pub(crate) struct DurationFormat {
    locale: Locale,
    numbering_system: NumberingSystem,
    style: DurationFormatStyle,
    years_style: DurationUnitStyle,
    years_display: DurationUnitDisplay,
    months_style: DurationUnitStyle,
    months_display: DurationUnitDisplay,
    weeks_style: DurationUnitStyle,
    weeks_display: DurationUnitDisplay,
    days_style: DurationUnitStyle,
    days_display: DurationUnitDisplay,
    hours_style: DurationUnitStyle,
    hours_display: DurationUnitDisplay,
    minutes_style: DurationUnitStyle,
    minutes_display: DurationUnitDisplay,
    seconds_style: DurationUnitStyle,
    seconds_display: DurationUnitDisplay,
    milliseconds_style: DurationUnitStyle,
    milliseconds_display: DurationUnitDisplay,
    microseconds_style: DurationUnitStyle,
    microseconds_display: DurationUnitDisplay,
    nanoseconds_style: DurationUnitStyle,
    nanoseconds_display: DurationUnitDisplay,
    fractional_digits: Option<u8>,
    time_separator: String,
}

impl Service for DurationFormat {
    type LangMarker = DecimalSymbolsV1;

    type Preferences = DecimalFormatterPreferences;
}

impl IntrinsicObject for DurationFormat {
    fn init(realm: &Realm) {
        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .static_method(
                Self::supported_locales_of,
                js_string!("supportedLocalesOf"),
                1,
            )
            .property(
                JsSymbol::to_string_tag(),
                js_string!("Intl.DurationFormat"),
                Attribute::CONFIGURABLE,
            )
            .method(Self::format, js_string!("format"), 1)
            .method(Self::format_to_parts, js_string!("formatToParts"), 1)
            .method(Self::resolved_options, js_string!("resolvedOptions"), 0)
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for DurationFormat {
    const NAME: JsString = js_string!("DurationFormat");
}

impl BuiltInConstructor for DurationFormat {
    const CONSTRUCTOR_ARGUMENTS: usize = 0;
    const PROTOTYPE_STORAGE_SLOTS: usize = 4;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 1;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::duration_format;

    /// Constructor [`Intl.DurationFormat ( [ locales [ , options ] ] )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.durationformat
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. If NewTarget is undefined, throw a TypeError exception.
        if new_target.is_undefined() {
            return Err(JsNativeError::typ()
                .with_message("cannot call `Intl.DurationFormat` constructor without `new`")
                .into());
        }

        // 2. Let durationFormat be ? OrdinaryCreateFromConstructor(NewTarget, "%Intl.DurationFormat.prototype%", ...).
        let prototype = get_prototype_from_constructor(
            new_target,
            StandardConstructors::duration_format,
            context,
        )?;

        let locales = args.get_or_undefined(0);
        let options = args.get_or_undefined(1);

        let df = Self::new(locales, options, context)?;
        let object =
            JsObject::from_proto_and_data_with_shared_shape(context.root_shape(), prototype, df);

        Ok(object.into())
    }
}

/// Abstract operation [`GetDurationUnitOptions`][spec].
///
/// [spec]: https://tc39.es/ecma402/#sec-getdurationunitoptions
fn get_duration_unit_options(
    unit: &str,
    unit_style_opt: Option<DurationUnitStyle>,
    options: &JsObject,
    base_style: DurationFormatStyle,
    digital_base: DurationUnitStyle,
    prev_style: Option<DurationUnitStyle>,
    context: &mut Context,
) -> JsResult<(DurationUnitStyle, DurationUnitDisplay)> {
    // 1. Let style be ? GetOption(options, unit, string, stylesList, undefined).
    // (Already parsed into `unit_style_opt`.)

    // 2. Let displayDefault be "always".
    let mut display_default = DurationUnitDisplay::Always;

    // 3. If style is undefined, then
    let mut style = if let Some(s) = unit_style_opt {
        s
    } else if base_style == DurationFormatStyle::Digital {
        // a. If baseStyle is "digital", then
        //     i. If unit is not one of "hours", "minutes", or "seconds", then
        //         1. Set displayDefault to "auto".
        if !matches!(unit, "hours" | "minutes" | "seconds") {
            display_default = DurationUnitDisplay::Auto;
        }
        //     ii. Set style to digitalBase.
        digital_base
    } else if matches!(
        prev_style,
        Some(
            DurationUnitStyle::Fractional
                | DurationUnitStyle::Numeric
                | DurationUnitStyle::TwoDigit
        )
    ) {
        // b. Else,
        //     i. If prevStyle is "fractional", "numeric", or "2-digit", then
        //         1. If unit is not "minutes" and unit is not "seconds", then
        //             a. Set displayDefault to "auto".
        if !matches!(unit, "minutes" | "seconds") {
            display_default = DurationUnitDisplay::Auto;
        }
        //         2. Set style to "numeric".
        DurationUnitStyle::Numeric
    } else {
        //     ii. Else,
        //         1. Set displayDefault to "auto".
        display_default = DurationUnitDisplay::Auto;
        //         2. Set style to baseStyle.
        base_style.to_unit_style()
    };

    // 4. If style is "numeric", then
    if style == DurationUnitStyle::Numeric {
        // a. If unit is one of "milliseconds", "microseconds", or "nanoseconds", then
        if matches!(unit, "milliseconds" | "microseconds" | "nanoseconds") {
            // i. Set style to "fractional".
            style = DurationUnitStyle::Fractional;
            // ii. Set displayDefault to "auto".
            display_default = DurationUnitDisplay::Auto;
        }
    }

    // 5. Let displayField be the string-concatenation of unit and "Display".
    let display_field = js_string!(format!("{unit}Display"));

    // 6. Let display be ? GetOption(options, displayField, string, « "auto", "always" », displayDefault).
    let display = get_option::<DurationUnitDisplay>(options, display_field, context)?
        .unwrap_or(display_default);

    // 7. If display is "always" and style is "fractional", throw a RangeError exception.
    if display == DurationUnitDisplay::Always && style == DurationUnitStyle::Fractional {
        return Err(JsNativeError::range()
            .with_message(format!(
                "`{unit}Display` cannot be `always` when `{unit}` style is `numeric`"
            ))
            .into());
    }

    // 8. If prevStyle is "fractional", then
    if prev_style == Some(DurationUnitStyle::Fractional) {
        // a. If style is not "fractional", throw a RangeError exception.
        if style != DurationUnitStyle::Fractional {
            return Err(JsNativeError::range()
                .with_message(format!(
                    "`{unit}` style must be `numeric` when following a fractional unit"
                ))
                .into());
        }
    }

    // 9. If prevStyle is "numeric" or "2-digit", then
    if matches!(
        prev_style,
        Some(DurationUnitStyle::Numeric | DurationUnitStyle::TwoDigit)
    ) {
        // a. If style is not "fractional", "numeric", or "2-digit", throw a RangeError exception.
        if !matches!(
            style,
            DurationUnitStyle::Fractional
                | DurationUnitStyle::Numeric
                | DurationUnitStyle::TwoDigit
        ) {
            return Err(JsNativeError::range()
                .with_message(format!(
                    "`{unit}` style must be numeric when following a numeric unit"
                ))
                .into());
        }
        // b. If unit is "minutes" or "seconds", then
        //     i. Set style to "2-digit".
        if matches!(unit, "minutes" | "seconds") {
            style = DurationUnitStyle::TwoDigit;
        }
    }

    Ok((style, display))
}

/// Abstract operation [`ToDurationRecord ( input )`][spec].
///
/// [spec]: https://tc39.es/ecma402/#sec-todurationrecord
fn to_duration_record(input: &JsValue, context: &mut Context) -> JsResult<DurationRecord> {
    // 1. If input is not an Object, then
    let Some(obj) = input.as_object() else {
        // a. If input is a String, return ? ParseTemporalDurationString(input).
        if let Some(s) = input.as_string() {
            let parsed = s
                .to_std_string_escaped()
                .parse::<temporal_rs::Duration>()
                .map_err(|e| JsNativeError::range().with_message(e.to_string()))?;
            return Ok(DurationRecord::from_temporal(&parsed));
        }
        // b. Throw a TypeError exception.
        return Err(JsNativeError::typ()
            .with_message("duration must be an object or a duration string")
            .into());
    };

    // Fast path for Temporal.Duration objects (avoids invoking prototype getters).
    #[cfg(feature = "temporal")]
    if let Some(duration) = obj.downcast_ref::<crate::builtins::temporal::Duration>() {
        return Ok(DurationRecord::from_temporal(&duration.inner));
    }

    // Read fields in alphabetical order per ECMA-402 ToDurationRecord.
    let mut any_defined = false;

    let read_field = |name: &str, any_defined: &mut bool, context: &mut Context| -> JsResult<f64> {
        let val = obj.get(js_string!(name), context)?;
        if val.is_undefined() {
            return Ok(0.0);
        }
        *any_defined = true;
        let num = val.to_number(context)?;
        if !num.is_finite() || num.fract() != 0.0 {
            return Err(JsNativeError::range()
                .with_message(format!("duration field `{name}` must be a finite integer"))
                .into());
        }
        // Normalize -0.0 to +0.0 per ToIntegerIfIntegral.
        Ok(if num == 0.0 { 0.0 } else { num })
    };

    let days = read_field("days", &mut any_defined, context)?;
    let hours = read_field("hours", &mut any_defined, context)?;
    let microseconds = read_field("microseconds", &mut any_defined, context)?;
    let milliseconds = read_field("milliseconds", &mut any_defined, context)?;
    let minutes = read_field("minutes", &mut any_defined, context)?;
    let months = read_field("months", &mut any_defined, context)?;
    let nanoseconds = read_field("nanoseconds", &mut any_defined, context)?;
    let seconds = read_field("seconds", &mut any_defined, context)?;
    let weeks = read_field("weeks", &mut any_defined, context)?;
    let years = read_field("years", &mut any_defined, context)?;

    if !any_defined {
        return Err(JsNativeError::typ()
            .with_message("duration object must define at least one duration property")
            .into());
    }

    validate_duration_record(
        years,
        months,
        weeks,
        days,
        hours,
        minutes,
        seconds,
        milliseconds,
        microseconds,
        nanoseconds,
    )
}

/// Abstract operation [`IsValidDurationRecord`][spec] returning an exact [`DurationRecord`].
///
/// [spec]: https://tc39.es/ecma402/#sec-isvaliddurationrecord
#[allow(clippy::too_many_arguments)]
fn validate_duration_record(
    years: f64,
    months: f64,
    weeks: f64,
    days: f64,
    hours: f64,
    minutes: f64,
    seconds: f64,
    milliseconds: f64,
    microseconds: f64,
    nanoseconds: f64,
) -> JsResult<DurationRecord> {
    const MAX_DATE_UNIT: f64 = 4_294_967_296.0;
    const MAX_TIME_NS: i128 = ((1_i128 << 53) - 1) * 1_000_000_000 + 999_999_999;
    const SAFE_F64_BOUND: f64 = 1e30;

    let fields = [
        years,
        months,
        weeks,
        days,
        hours,
        minutes,
        seconds,
        milliseconds,
        microseconds,
        nanoseconds,
    ];

    // Check consistent sign across all non-zero fields.
    let mut sign = 0_i8;
    for v in fields {
        if v < 0.0 {
            if sign > 0 {
                return Err(JsNativeError::range()
                    .with_message("duration fields cannot mix positive and negative values")
                    .into());
            }
            sign = -1;
        } else if v > 0.0 {
            if sign < 0 {
                return Err(JsNativeError::range()
                    .with_message("duration fields cannot mix positive and negative values")
                    .into());
            }
            sign = 1;
        }
    }

    // years, months, weeks must have abs(v) < 2^32.
    if years.abs() >= MAX_DATE_UNIT || months.abs() >= MAX_DATE_UNIT || weeks.abs() >= MAX_DATE_UNIT
    {
        return Err(JsNativeError::range()
            .with_message("duration years, months, and weeks must be strictly less than 2^32")
            .into());
    }

    // Exact check for |normalizedSeconds| < 2^53.
    // Max valid total nanoseconds = (2^53 - 1) * 10^9 + 999_999_999 ≈ 9.007e24 < 1e25 << i128::MAX (1.7e38).
    // Since all non-zero fields have the same sign, any single field with |v| >= 1e30 is guaranteed out of range.

    let to_i128 = |v: f64| -> JsResult<i128> {
        if v.abs() >= SAFE_F64_BOUND {
            return Err(JsNativeError::range()
                .with_message("duration time fields exceed maximum representable duration")
                .into());
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(v as i128)
    };

    let days_i = to_i128(days)?;
    let hours_i = to_i128(hours)?;
    let minutes_i = to_i128(minutes)?;
    let seconds_i = to_i128(seconds)?;
    let milliseconds_i = to_i128(milliseconds)?;
    let microseconds_i = to_i128(microseconds)?;
    let nanoseconds_i = to_i128(nanoseconds)?;

    let mut total_ns: i128 = 0;
    for (val, scale) in [
        (days_i, 86_400_000_000_000_i128),
        (hours_i, 3_600_000_000_000_i128),
        (minutes_i, 60_000_000_000_i128),
        (seconds_i, 1_000_000_000_i128),
        (milliseconds_i, 1_000_000_i128),
        (microseconds_i, 1_000_i128),
        (nanoseconds_i, 1_i128),
    ] {
        let Some(scaled) = val.checked_mul(scale) else {
            return Err(JsNativeError::range()
                .with_message("duration time fields exceed maximum representable duration")
                .into());
        };
        let Some(next) = total_ns.checked_add(scaled) else {
            return Err(JsNativeError::range()
                .with_message("duration time fields exceed maximum representable duration")
                .into());
        };
        total_ns = next;
    }

    if total_ns.abs() > MAX_TIME_NS {
        return Err(JsNativeError::range()
            .with_message("duration time fields exceed maximum representable duration")
            .into());
    }

    #[allow(clippy::cast_possible_truncation)]
    Ok(DurationRecord {
        years: years as i128,
        months: months as i128,
        weeks: weeks as i128,
        days: days_i,
        hours: hours_i,
        minutes: minutes_i,
        seconds: seconds_i,
        milliseconds: milliseconds_i,
        microseconds: microseconds_i,
        nanoseconds: nanoseconds_i,
    })
}

impl DurationFormat {
    /// Creates a new `DurationFormat` instance from JS `locales` and `options` arguments.
    pub(crate) fn new(
        locales: &JsValue,
        options: &JsValue,
        context: &mut Context,
    ) -> JsResult<Self> {
        // 3. Let requestedLocales be ? CanonicalizeLocaleList(locales).
        let requested_locales = canonicalize_locale_list(locales, context)?;

        // 4. Let options be ? GetOptionsObject(options).
        let options = get_options_object(options)?;

        // 5. Let matcher be ? GetOption(options, "localeMatcher", string, « "lookup", "best fit" », "best fit").
        let matcher =
            get_option(&options, js_string!("localeMatcher"), context)?.unwrap_or_default();

        // 6. Let numberingSystem be ? GetOption(options, "numberingSystem", string, empty, undefined).
        let numbering_system =
            get_option::<NumberingSystem>(&options, js_string!("numberingSystem"), context)?;

        let mut intl_options = IntlOptions {
            matcher,
            preferences: {
                let mut prefs = DecimalFormatterPreferences::default();
                prefs.numbering_system = numbering_system;
                prefs
            },
        };

        // 9. Let r be ResolveLocale(%Intl.DurationFormat%.[[AvailableLocales]], requestedLocales, opt, %Intl.DurationFormat%.[[RelevantExtensionKeys]], localeData).
        let locale = resolve_locale::<Self>(
            requested_locales,
            &mut intl_options,
            context.intl_provider(),
        )?;

        let resolved_nu = NumberFormat::resolve_numbering_system(
            context.intl_provider(),
            intl_options.preferences,
        )?;

        // 13. Let style be ? GetOption(options, "style", string, « "long", "short", "narrow", "digital" », "short").
        let style = get_option::<DurationFormatStyle>(&options, js_string!("style"), context)?
            .unwrap_or_default();

        // 15-16. Read unit options in exact ECMA-402 Table 1 order.
        let mut prev_style: Option<DurationUnitStyle> = None;

        let years_opt =
            get_option::<DateUnitStyle>(&options, js_string!("years"), context)?.map(|s| s.0);
        let (years_style, years_display) = get_duration_unit_options(
            "years",
            years_opt,
            &options,
            style,
            DurationUnitStyle::Short,
            prev_style,
            context,
        )?;
        prev_style = Some(years_style);

        let months_opt =
            get_option::<DateUnitStyle>(&options, js_string!("months"), context)?.map(|s| s.0);
        let (months_style, months_display) = get_duration_unit_options(
            "months",
            months_opt,
            &options,
            style,
            DurationUnitStyle::Short,
            prev_style,
            context,
        )?;
        prev_style = Some(months_style);

        let weeks_opt =
            get_option::<DateUnitStyle>(&options, js_string!("weeks"), context)?.map(|s| s.0);
        let (weeks_style, weeks_display) = get_duration_unit_options(
            "weeks",
            weeks_opt,
            &options,
            style,
            DurationUnitStyle::Short,
            prev_style,
            context,
        )?;
        prev_style = Some(weeks_style);

        let days_opt =
            get_option::<DateUnitStyle>(&options, js_string!("days"), context)?.map(|s| s.0);
        let (days_style, days_display) = get_duration_unit_options(
            "days",
            days_opt,
            &options,
            style,
            DurationUnitStyle::Short,
            prev_style,
            context,
        )?;
        prev_style = Some(days_style);

        let hours_opt =
            get_option::<TimeUnitStyle>(&options, js_string!("hours"), context)?.map(|s| s.0);
        let (hours_style, hours_display) = get_duration_unit_options(
            "hours",
            hours_opt,
            &options,
            style,
            DurationUnitStyle::Numeric,
            prev_style,
            context,
        )?;
        prev_style = Some(hours_style);

        let minutes_opt =
            get_option::<TimeUnitStyle>(&options, js_string!("minutes"), context)?.map(|s| s.0);
        let (minutes_style, minutes_display) = get_duration_unit_options(
            "minutes",
            minutes_opt,
            &options,
            style,
            DurationUnitStyle::Numeric,
            prev_style,
            context,
        )?;
        prev_style = Some(minutes_style);

        let seconds_opt =
            get_option::<TimeUnitStyle>(&options, js_string!("seconds"), context)?.map(|s| s.0);
        let (seconds_style, seconds_display) = get_duration_unit_options(
            "seconds",
            seconds_opt,
            &options,
            style,
            DurationUnitStyle::Numeric,
            prev_style,
            context,
        )?;
        prev_style = Some(seconds_style);

        let milliseconds_opt =
            get_option::<SubSecondUnitStyle>(&options, js_string!("milliseconds"), context)?
                .map(|s| s.0);
        let (milliseconds_style, milliseconds_display) = get_duration_unit_options(
            "milliseconds",
            milliseconds_opt,
            &options,
            style,
            DurationUnitStyle::Numeric,
            prev_style,
            context,
        )?;
        prev_style = Some(milliseconds_style);

        let microseconds_opt =
            get_option::<SubSecondUnitStyle>(&options, js_string!("microseconds"), context)?
                .map(|s| s.0);
        let (microseconds_style, microseconds_display) = get_duration_unit_options(
            "microseconds",
            microseconds_opt,
            &options,
            style,
            DurationUnitStyle::Numeric,
            prev_style,
            context,
        )?;
        prev_style = Some(microseconds_style);

        let nanoseconds_opt =
            get_option::<SubSecondUnitStyle>(&options, js_string!("nanoseconds"), context)?
                .map(|s| s.0);
        let (nanoseconds_style, nanoseconds_display) = get_duration_unit_options(
            "nanoseconds",
            nanoseconds_opt,
            &options,
            style,
            DurationUnitStyle::Numeric,
            prev_style,
            context,
        )?;

        // 17. Set durationFormat.[[FractionalDigits]] to ? GetNumberOption(options, "fractionalDigits", 0, 9, undefined).
        let fractional_digits =
            get_number_option::<u8>(&options, js_string!("fractionalDigits"), 0, 9, context)?;

        let time_separator = resolve_time_separator(&locale, context.intl_provider());

        Ok(Self {
            locale,
            numbering_system: resolved_nu,
            style,
            years_style,
            years_display,
            months_style,
            months_display,
            weeks_style,
            weeks_display,
            days_style,
            days_display,
            hours_style,
            hours_display,
            minutes_style,
            minutes_display,
            seconds_style,
            seconds_display,
            milliseconds_style,
            milliseconds_display,
            microseconds_style,
            microseconds_display,
            nanoseconds_style,
            nanoseconds_display,
            fractional_digits,
            time_separator,
        })
    }

    /// Formats a [`DurationRecord`] into a plain [`String`] (used by `format` and `Temporal.Duration.prototype.toLocaleString`).
    pub(crate) fn format_duration_record(
        &self,
        duration: &DurationRecord,
        provider: &IntlProvider,
    ) -> JsResult<String> {
        let parts = self.partition_duration_format_pattern(duration, provider)?;
        let mut out = String::new();
        for part in parts {
            out.push_str(&part.value);
        }
        Ok(out)
    }

    /// Abstract operation [`PartitionDurationFormatPattern ( durationFormat, duration )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-partitiondurationformatpattern
    fn partition_duration_format_pattern(
        &self,
        duration: &DurationRecord,
        provider: &IntlProvider,
    ) -> JsResult<Vec<DurationPart>> {
        let is_negative = duration.is_negative();

        let rows: [(&'static str, i128, DurationUnitStyle, DurationUnitDisplay); 10] = [
            ("year", duration.years, self.years_style, self.years_display),
            (
                "month",
                duration.months,
                self.months_style,
                self.months_display,
            ),
            ("week", duration.weeks, self.weeks_style, self.weeks_display),
            ("day", duration.days, self.days_style, self.days_display),
            ("hour", duration.hours, self.hours_style, self.hours_display),
            (
                "minute",
                duration.minutes,
                self.minutes_style,
                self.minutes_display,
            ),
            (
                "second",
                duration.seconds,
                self.seconds_style,
                self.seconds_display,
            ),
            (
                "millisecond",
                duration.milliseconds,
                self.milliseconds_style,
                self.milliseconds_display,
            ),
            (
                "microsecond",
                duration.microseconds,
                self.microseconds_style,
                self.microseconds_display,
            ),
            (
                "nanosecond",
                duration.nanoseconds,
                self.nanoseconds_style,
                self.nanoseconds_display,
            ),
        ];

        let mut result: Vec<Vec<DurationPart>> = Vec::new();
        let mut need_separator = false;
        let mut display_negative_sign = true;

        for (idx, &(unit_name, raw_value, style, display)) in rows.iter().enumerate() {
            let mut done = false;
            let mut fractional: Option<(u8, u8)> = None;

            // Compute exact Decimal value, combining sub-second units when nextStyle is Fractional.
            let mut decimal =
                if matches!(idx, 6..=8) && rows[idx + 1].2 == DurationUnitStyle::Fractional {
                    let (total_ns, scale_exp): (i128, i16) = match idx {
                        // seconds + milliseconds / 10^3 + microseconds / 10^6 + nanoseconds / 10^9
                        6 => (
                            duration.seconds * 1_000_000_000
                                + duration.milliseconds * 1_000_000
                                + duration.microseconds * 1_000
                                + duration.nanoseconds,
                            -9,
                        ),
                        // milliseconds + microseconds / 10^3 + nanoseconds / 10^6
                        7 => (
                            duration.milliseconds * 1_000_000
                                + duration.microseconds * 1_000
                                + duration.nanoseconds,
                            -6,
                        ),
                        // microseconds + nanoseconds / 10^3
                        8 => (duration.microseconds * 1_000 + duration.nanoseconds, -3),
                        _ => unreachable!(),
                    };
                    let mut d = Decimal::from(total_ns);
                    d.multiply_pow10(scale_exp);
                    d.trim_end();

                    let (min_f, max_f) = match self.fractional_digits {
                        Some(fd) => (fd, fd),
                        None => (0, 9),
                    };
                    fractional = Some((min_f, max_f));
                    done = true;
                    d
                } else {
                    Decimal::from(raw_value)
                };

            // Display zero numeric minutes when hours were displayed numerically and seconds will be displayed.
            let display_required = if idx == 5 && need_separator {
                self.seconds_display == DurationUnitDisplay::Always
                    || duration.seconds != 0
                    || duration.milliseconds != 0
                    || duration.microseconds != 0
                    || duration.nanoseconds != 0
            } else {
                false
            };

            if !decimal.is_zero() || display != DurationUnitDisplay::Auto || display_required {
                let sign_display = if display_negative_sign {
                    display_negative_sign = false;
                    if decimal.is_zero() && is_negative {
                        decimal.set_sign(Sign::Negative);
                    }
                    SignDisplay::Auto
                } else {
                    SignDisplay::Never
                };

                let min_int_digits = if style == DurationUnitStyle::TwoDigit {
                    2
                } else {
                    1
                };
                let use_grouping = if style.is_numeric_like() {
                    GroupingStrategy::Never
                } else {
                    GroupingStrategy::Auto
                };
                let unit_opt = style.to_unit_display().map(|d| (unit_name, d));

                let nf = NumberFormat::for_duration_unit(
                    self.locale.clone(),
                    self.numbering_system,
                    unit_opt,
                    min_int_digits,
                    fractional,
                    use_grouping,
                    sign_display,
                    provider,
                )?;

                let mut imv = IntlMathematicalValue::Finite(decimal);
                let nf_parts = nf.collect_parts(&mut imv)?.parts;

                if need_separator {
                    let list = result
                        .last_mut()
                        .expect("need_separator is only set after pushing an element");
                    list.push(DurationPart {
                        kind: "literal",
                        value: self.time_separator.clone(),
                        unit: None,
                    });
                    for part in nf_parts {
                        list.push(DurationPart {
                            kind: part.kind,
                            value: part.value,
                            unit: Some(unit_name),
                        });
                    }
                } else {
                    let mut list = Vec::with_capacity(nf_parts.len());
                    for part in nf_parts {
                        list.push(DurationPart {
                            kind: part.kind,
                            value: part.value,
                            unit: Some(unit_name),
                        });
                    }
                    if style.is_numeric_like() {
                        need_separator = true;
                    }
                    result.push(list);
                }
            }

            if done {
                break;
            }
        }

        if result.is_empty() {
            return Ok(Vec::new());
        }

        // Format combined unit strings using ListFormat with type: "unit".
        let strings: Vec<String> = result
            .iter()
            .map(|parts| {
                let mut s = String::new();
                for p in parts {
                    let _ = s.write_str(&p.value);
                }
                s
            })
            .collect();

        let lf_prefs = ListFormatterPreferences::from(&self.locale);
        let lf_opts = ListFormatterOptions::default().with_length(self.style.to_list_length());
        let lf = ListFormatter::try_new_unit_with_buffer_provider(
            provider.erased_provider(),
            lf_prefs,
            lf_opts,
        )
        .map_err(|e| JsNativeError::typ().with_message(e.to_string()))?;

        let mut sink = DurationListSink::new(result);
        lf.format(strings.iter().map(String::as_str))
            .write_to_parts(&mut sink)
            .map_err(|e| JsNativeError::typ().with_message(e.to_string()))?;
        sink.flush_literal();

        Ok(sink.output)
    }

    /// [`Intl.DurationFormat.supportedLocalesOf ( locales [ , options ] )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.durationformat.supportedlocalesof
    fn supported_locales_of(
        _: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let locales = args.get_or_undefined(0);
        let options = args.get_or_undefined(1);

        let requested_locales = canonicalize_locale_list(locales, context)?;
        filter_locales::<Self>(requested_locales, options, context).map(JsValue::from)
    }

    /// [`Intl.DurationFormat.prototype.format ( duration )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.durationformat.prototype.format
    fn format(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let df be this value.
        // 2. Perform ? RequireInternalSlot(df, [[InitializedDurationFormat]]).
        let df_obj = this
            .as_object()
            .and_then(|o| o.downcast::<Self>().ok())
            .ok_or_else(|| {
                JsNativeError::typ()
                    .with_message("`format` can only be called on a `DurationFormat` object")
            })?;

        // 3. Let record be ? ToDurationRecord(duration).
        let record = to_duration_record(args.get_or_undefined(0), context)?;

        // 4-6. Format parts and concatenate.
        let formatted = df_obj
            .borrow()
            .data()
            .format_duration_record(&record, context.intl_provider())?;
        Ok(js_string!(formatted).into())
    }

    /// [`Intl.DurationFormat.prototype.formatToParts ( duration )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.durationformat.prototype.formattoparts
    fn format_to_parts(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let df be this value.
        // 2. Perform ? RequireInternalSlot(df, [[InitializedDurationFormat]]).
        let df_obj = this
            .as_object()
            .and_then(|o| o.downcast::<Self>().ok())
            .ok_or_else(|| {
                JsNativeError::typ()
                    .with_message("`formatToParts` can only be called on a `DurationFormat` object")
            })?;

        // 3. Let record be ? ToDurationRecord(duration).
        let record = to_duration_record(args.get_or_undefined(0), context)?;

        // 4. Let parts be PartitionDurationFormatPattern(df, record).
        let parts = df_obj
            .borrow()
            .data()
            .partition_duration_format_pattern(&record, context.intl_provider())?;

        // 5-6. Convert parts to JS Array.
        let result = Array::array_create(0, None, context)
            .js_expect("creating an empty array with the default prototype must not fail")?;

        for (index, part) in parts.into_iter().enumerate() {
            let obj = context
                .intrinsics()
                .templates()
                .ordinary_object()
                .create(OrdinaryObject, []);
            obj.create_data_property_or_throw(js_string!("type"), js_string!(part.kind), context)
                .js_expect("creating a property on a fresh ordinary object must not fail")?;
            obj.create_data_property_or_throw(js_string!("value"), js_string!(part.value), context)
                .js_expect("creating a property on a fresh ordinary object must not fail")?;
            if let Some(unit) = part.unit {
                obj.create_data_property_or_throw(js_string!("unit"), js_string!(unit), context)
                    .js_expect("creating a property on a fresh ordinary object must not fail")?;
            }
            result
                .create_data_property_or_throw(index, obj, context)
                .js_expect("creating an indexed property on a fresh array must not fail")?;
        }

        Ok(result.into())
    }

    /// [`Intl.DurationFormat.prototype.resolvedOptions ( )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.durationformat.prototype.resolvedoptions
    fn resolved_options(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let df be the this value.
        // 2. Perform ? RequireInternalSlot(df, [[InitializedDurationFormat]]).
        let object = this.as_object();
        let df = object
            .as_ref()
            .and_then(|o| o.downcast_ref::<Self>())
            .ok_or_else(|| {
                JsNativeError::typ().with_message(
                    "`resolvedOptions` can only be called on a `DurationFormat` object",
                )
            })?;

        let options = context
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, []);

        let props: [(&str, JsValue); 23] = [
            ("locale", js_string!(df.locale.to_string()).into()),
            (
                "numberingSystem",
                js_string!(df.numbering_system.as_str()).into(),
            ),
            ("style", df.style.to_js_string().into()),
            ("years", df.years_style.to_js_string().into()),
            ("yearsDisplay", df.years_display.to_js_string().into()),
            ("months", df.months_style.to_js_string().into()),
            ("monthsDisplay", df.months_display.to_js_string().into()),
            ("weeks", df.weeks_style.to_js_string().into()),
            ("weeksDisplay", df.weeks_display.to_js_string().into()),
            ("days", df.days_style.to_js_string().into()),
            ("daysDisplay", df.days_display.to_js_string().into()),
            ("hours", df.hours_style.to_js_string().into()),
            ("hoursDisplay", df.hours_display.to_js_string().into()),
            ("minutes", df.minutes_style.to_js_string().into()),
            ("minutesDisplay", df.minutes_display.to_js_string().into()),
            ("seconds", df.seconds_style.to_js_string().into()),
            ("secondsDisplay", df.seconds_display.to_js_string().into()),
            ("milliseconds", df.milliseconds_style.to_js_string().into()),
            (
                "millisecondsDisplay",
                df.milliseconds_display.to_js_string().into(),
            ),
            ("microseconds", df.microseconds_style.to_js_string().into()),
            (
                "microsecondsDisplay",
                df.microseconds_display.to_js_string().into(),
            ),
            ("nanoseconds", df.nanoseconds_style.to_js_string().into()),
            (
                "nanosecondsDisplay",
                df.nanoseconds_display.to_js_string().into(),
            ),
        ];

        for (key, value) in props {
            options
                .create_data_property_or_throw(js_string!(key), value, context)
                .js_expect("operation must not fail per the spec")?;
        }

        if let Some(fd) = df.fractional_digits {
            options
                .create_data_property_or_throw(
                    js_string!("fractionalDigits"),
                    JsValue::from(fd),
                    context,
                )
                .js_expect("operation must not fail per the spec")?;
        }

        Ok(options.into())
    }
}
