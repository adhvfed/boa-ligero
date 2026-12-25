//! This module implements the global `Intl.DateTimeFormat` object.
//!
//! `Intl.DateTimeFormat` is a built-in object that has properties and methods for date and time i18n.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!
//! [spec]: https://tc39.es/ecma402/#datetimeformat-objects

use std::rc::Rc;

use crate::{
    Context, JsArgs, JsData, JsExpect, JsResult, JsString, JsValue, NativeFunction,
    builtins::{
        BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject,
        date::utils::time_clip,
        intl::{
            Service,
            date_time_format::options::{
                DateStyle, DtfServicePreferences, FormatMatcher, FormatOptions, TimeStyle,
            },
            locale::{canonicalize_locale_list, filter_locales, resolve_locale},
            options::{IntlOptions, coerce_options_to_object},
        },
        options::get_option,
    },
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    error::JsNativeError,
    js_error, js_string,
    object::{
        FunctionObjectBuilder, JsFunction, JsObject, ObjectInitializer,
        internal_methods::get_prototype_from_constructor,
    },
    property::{Attribute, PropertyDescriptor},
    realm::Realm,
    string::StaticJsStrings,
};

use boa_gc::{Finalize, Trace};
use icu_calendar::{
    Gregorian, Iso,
    preferences::{CalendarAlgorithm, HijriCalendarAlgorithm},
    types::RataDie,
};
use icu_datetime::{
    DateTimeFormatter, DateTimeFormatterPreferences,
    fieldsets::{
        builder::{DateFields, FieldSetBuilder, ZoneStyle},
        enums::{CompositeFieldSet, TimeFieldSet},
    },
    input::{Date, DateTime, Time, TimeZone, UtcOffset},
    options::{Length, TimePrecision},
    pattern::{DateTimePattern, FixedCalendarDateTimeNames},
    preferences::HourCycle as IcuHourCycle,
    range::DateRangeFormatter,
};
use icu_decimal::preferences::NumberingSystem;
use icu_decimal::provider::DecimalSymbolsV1;
use icu_locale::{Locale, extensions::unicode::Value};
use icu_provider::buf::AsDeserializingBufferProvider;
use icu_time::{
    TimeZoneInfo, ZonedDateTime,
    zone::{IanaParser, models::Base},
};
use timezone_provider::provider::TimeZoneId;

mod options;
pub(crate) mod pattern_formatter;
mod pattern_generator;

use pattern_formatter::{PatternFormatter, Request};

#[cfg(all(test, feature = "intl_bundled"))]
mod tests;

#[derive(Debug, Clone)]
pub(crate) enum FormatTimeZone {
    UtcOffset(UtcOffset),
    Identifier((TimeZone, TimeZoneId)),
}

impl FormatTimeZone {
    pub(crate) fn to_time_zone_info(&self, offset_seconds: i32) -> TimeZoneInfo<Base> {
        let offset = UtcOffset::try_from_seconds(offset_seconds).ok();
        match self {
            Self::Identifier((tz, _)) => tz.with_offset(offset),
            Self::UtcOffset(utc_offset) => TimeZone::UNKNOWN.with_offset(Some(*utc_offset)),
        }
    }

    pub(crate) const fn is_offset(&self) -> bool {
        matches!(self, Self::UtcOffset(_))
    }
}

/// JavaScript `Intl.DateTimeFormat` object.
#[derive(Debug, Trace, Finalize, JsData)]
#[boa_gc(unsafe_empty_trace)] // Safety: No traceable types
#[allow(dead_code)]
pub(crate) struct DateTimeFormat {
    locale: Locale,
    calendar_algorithm: Option<CalendarAlgorithm>, // TODO: Potentially remove ?
    numbering_system: Option<NumberingSystem>,
    hour_cycle: Option<options::HourCycle>,
    date_style: Option<DateStyle>,
    time_style: Option<TimeStyle>,
    explicit_format_options: FormatOptions,
    format_options: FormatOptions,
    time_zone: FormatTimeZone,
    fieldset: CompositeFieldSet,
    formatter_preferences: DateTimeFormatterPreferences,
    /// Used when `pattern_formatter` is absent.
    formatter: DateTimeFormatter<CompositeFieldSet>,
    pattern_formatter: Option<Rc<PatternFormatter>>,
    weekday_formatter: Option<DateTimeFormatter<icu_datetime::fieldsets::DE>>,
    range_formatter: Option<DateRangeFormatter<CompositeFieldSet>>,
    day_period_names: Option<FixedCalendarDateTimeNames<Gregorian, TimeFieldSet>>,
    short_two_digit_year: bool,
    expanded_date_fields: bool,
    bound_format: Option<JsFunction>,
}

impl Service for DateTimeFormat {
    type LangMarker = DecimalSymbolsV1;

    type Preferences = DtfServicePreferences;
}

impl IntrinsicObject for DateTimeFormat {
    fn init(realm: &Realm) {
        use crate::JsSymbol;
        let get_format = BuiltInBuilder::callable(realm, Self::get_format)
            .name(js_string!("get format"))
            .build();

        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .static_method(
                Self::supported_locales_of,
                js_string!("supportedLocalesOf"),
                1,
            )
            .accessor(
                js_string!("format"),
                Some(get_format),
                None,
                Attribute::CONFIGURABLE,
            )
            .method(Self::format_to_parts, js_string!("formatToParts"), 1)
            .method(Self::format_range, js_string!("formatRange"), 2)
            .method(
                Self::format_range_to_parts,
                js_string!("formatRangeToParts"),
                2,
            )
            .method(Self::resolved_options, js_string!("resolvedOptions"), 0)
            .property(
                JsSymbol::to_string_tag(),
                js_string!("Intl.DateTimeFormat"),
                Attribute::READONLY | Attribute::NON_ENUMERABLE | Attribute::CONFIGURABLE,
            )
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for DateTimeFormat {
    const NAME: JsString = StaticJsStrings::DATE_TIME_FORMAT;
}

impl BuiltInConstructor for DateTimeFormat {
    const CONSTRUCTOR_ARGUMENTS: usize = 0;
    const PROTOTYPE_STORAGE_SLOTS: usize = 7;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 1;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::date_time_format;
    /// The `Intl.DateTimeFormat` constructor is the `%DateTimeFormat%` intrinsic object and a standard built-in property of the `Intl` object.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma402/#datetimeformat-objects
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/DateTimeFormat
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // NOTE (nekevss): separate calls to `CreateDateTimeFormat` to avoid clone.
        // 1. If NewTarget is undefined, let newTarget be the active function object, else let newTarget be NewTarget.
        let new_target_inner = &if new_target.is_undefined() {
            context
                .active_function_object()
                .unwrap_or_else(|| {
                    context
                        .intrinsics()
                        .constructors()
                        .date_time_format()
                        .constructor()
                })
                .into()
        } else {
            new_target.clone()
        };
        let locales = args.get_or_undefined(0);
        let options = args.get_or_undefined(1);

        // 2. Let dateTimeFormat be ? CreateDateTimeFormat(newTarget, locales, options, any, date).
        let prototype = get_prototype_from_constructor(
            new_target_inner,
            StandardConstructors::date_time_format,
            context,
        )?;
        let dtf = create_date_time_format(
            locales,
            options,
            FormatType::Any,
            FormatDefaults::Date,
            context,
        )?;
        let date_time_format = JsObject::from_proto_and_data(prototype, dtf);

        // 3. If the implementation supports the normative optional constructor mode of 4.3 Note 1, then
        //     a. Let this be the this value.
        //     b. Return ? ChainDateTimeFormat(dateTimeFormat, NewTarget, this).
        // ChainDateTimeFormat ( dateTimeFormat, newTarget, this )
        // <https://tc39.es/ecma402/#sec-chaindatetimeformat>

        // 1. If newTarget is undefined and ? OrdinaryHasInstance(%Intl.DateTimeFormat%, this) is true, then
        if new_target.is_undefined() {
            let Some(this) = context.vm.native_constructor_this.clone() else {
                return Ok(date_time_format.into());
            };
            let Some(this_obj) = this.as_object() else {
                return Ok(date_time_format.into());
            };

            let constructor = context
                .intrinsics()
                .constructors()
                .date_time_format()
                .constructor();

            if JsValue::ordinary_has_instance(&constructor.into(), &this, context)? {
                let fallback_symbol = context
                    .intrinsics()
                    .objects()
                    .intl()
                    .borrow()
                    .data()
                    .fallback_symbol();

                // a. Perform ? DefinePropertyOrThrow(this, %Intl%.[[FallbackSymbol]],
                //    PropertyDescriptor{ [[Value]]: dateTimeFormat, [[Writable]]: false,
                //    [[Enumerable]]: false, [[Configurable]]: false }).
                this_obj.define_property_or_throw(
                    fallback_symbol,
                    PropertyDescriptor::builder()
                        .value(date_time_format)
                        .writable(false)
                        .enumerable(false)
                        .configurable(false),
                    context,
                )?;
                // b. Return this.
                return Ok(this);
            }
        }

        // 4. Return dateTimeFormat.
        Ok(date_time_format.into())
    }
}

impl DateTimeFormat {
    /// `Intl.DateTimeFormat.prototype.formatToParts ( date )`
    ///
    /// The same formatting as `format`, split by the field each run came from.
    /// Date libraries reach for it constantly — redis.io's build logs
    /// "Error formatting date with Intl.DateTimeFormat" on every render
    /// without it.
    ///
    /// More information:
    ///  - [ECMA-402 reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DateTimeFormat.prototype.formatToParts
    fn format_to_parts(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let dtf be the this value.
        // 2. Perform ? RequireInternalSlot(dtf, [[InitializedDateTimeFormat]]).
        let dtf_object = require_date_time_format(this)?;

        let date = args.get_or_undefined(0);
        // 3. If date is undefined, then let x be ! Call(%Date.now%, undefined).
        // 4. Else, let x be ? ToDateTimeFormattable(date).
        let x = if date.is_undefined() {
            DateTimeFormattable::Number(context.clock().system_time_millis() as f64)
        } else {
            to_date_time_formattable(date, context)?
        };

        // 5. Return ? FormatDateTimeToParts(dtf, x).
        format_formattable_to_parts_with_dtf(dtf_object.borrow().data(), x, context)
    }

    /// [`Intl.DateTimeFormat.prototype.formatRange ( startDate, endDate )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.datetimeformat.prototype.formatrange
    fn format_range(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let dtf = require_date_time_format(this)?;
        let start = args.get_or_undefined(0);
        let end = args.get_or_undefined(1);
        if start.is_undefined() || end.is_undefined() {
            return Err(js_error!(TypeError: "both date range endpoints are required"));
        }

        let x = to_date_time_formattable(start, context)?;
        let y = to_date_time_formattable(end, context)?;
        let mut dtf = dtf.borrow_mut();
        let parts = partition_formattable_range_parts(dtf.data_mut(), x, y, context)?;
        let mut result = String::new();
        for (_, _, value) in parts {
            result.push_str(&value);
        }
        Ok(JsString::from(result).into())
    }

    /// [`Intl.DateTimeFormat.prototype.formatRangeToParts ( startDate, endDate )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.datetimeformat.prototype.formatrangetoparts
    fn format_range_to_parts(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let dtf = require_date_time_format(this)?;
        let start = args.get_or_undefined(0);
        let end = args.get_or_undefined(1);
        if start.is_undefined() || end.is_undefined() {
            return Err(js_error!(TypeError: "both date range endpoints are required"));
        }

        let x = to_date_time_formattable(start, context)?;
        let y = to_date_time_formattable(end, context)?;
        let mut dtf = dtf.borrow_mut();
        let parts = partition_formattable_range_parts(dtf.data_mut(), x, y, context)?;
        let array = crate::builtins::Array::array_create(0, None, context)?;
        for (index, (kind, source, value)) in parts.into_iter().enumerate() {
            let part = JsObject::with_object_proto(context.intrinsics());
            part.create_data_property_or_throw(js_string!("type"), js_string!(kind), context)?;
            part.create_data_property_or_throw(
                js_string!("value"),
                JsString::from(value),
                context,
            )?;
            part.create_data_property_or_throw(js_string!("source"), js_string!(source), context)?;
            array.create_data_property_or_throw(index, part, context)?;
        }
        Ok(array.into())
    }

    fn get_format(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let dtf be the this value.
        // 2. If the implementation supports the normative optional constructor mode of 4.3 Note 1, then
        //     a. Set dtf to ? UnwrapDateTimeFormat(dtf).
        // 3. Perform ? RequireInternalSlot(dtf, [[InitializedDateTimeFormat]]).
        let dtf_object = unwrap_date_time_format(this, context)?;
        let dtf_clone = dtf_object.clone();
        let mut dtf = dtf_object.borrow_mut();

        // 4. If dtf.[[BoundFormat]] is undefined, then
        // 5. Return dtf.[[BoundFormat]].
        if let Some(bound_format) = &dtf.data_mut().bound_format.clone() {
            Ok(bound_format.clone().into())
        } else {
            // a. Let F be a new built-in function object as defined in DateTime Format Functions (11.5.4).
            let bound_format = FunctionObjectBuilder::new(
                context.realm(),
                NativeFunction::from_copy_closure_with_captures(
                    |_, args, dtf, context| {
                        // 1. Let dtf be F.[[DateTimeFormat]].
                        // 2. Assert: dtf is an Object and dtf has an [[InitializedDateTimeFormat]] internal slot.
                        let date = args.get_or_undefined(0);
                        // 3. If date is not provided or is undefined, then
                        let x = if date.is_undefined() {
                            DateTimeFormattable::Number(context.clock().system_time_millis() as f64)
                        // 4. Else,
                        } else {
                            to_date_time_formattable(date, context)?
                        };

                        // 5. Return ? FormatDateTime(dtf, x).
                        format_formattable_with_dtf(dtf.borrow().data(), x, context)
                    },
                    dtf_clone,
                ),
            )
            .length(1)
            .build();

            // b. Set F.[[DateTimeFormat]] to dtf.
            // c. Set dtf.[[BoundFormat]] to F.
            dtf.data_mut().bound_format = Some(bound_format.clone());
            Ok(bound_format.into())
        }
    }

    /// [`Intl.DateTimeFormat.supportedLocalesOf ( locales [ , options ] )`][spec]
    ///
    /// Returns an array containing those of the provided locales that are
    /// supported in date and time formatting without having to fall back to
    /// the runtime's default locale.
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.datetimeformat.supportedlocalesof
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/DateTimeFormat/supportedLocalesOf
    fn supported_locales_of(
        _: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let locales = args.get_or_undefined(0);
        let options = args.get_or_undefined(1);

        // 1. Let availableLocales be %DateTimeFormat%.[[AvailableLocales]].
        // 2. Let requestedLocales be ? CanonicalizeLocaleList(locales).
        let requested_locales = canonicalize_locale_list(locales, context)?;

        // 3. Return ? FilterLocales(availableLocales, requestedLocales, options).
        filter_locales::<Self>(requested_locales, options, context).map(JsValue::from)
    }

    /// [`Intl.DateTimeFormat.prototype.resolvedOptions ( )`][spec]
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.datetimeformat.prototype.resolvedoptions
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/DateTimeFormat/resolvedOptions
    fn resolved_options(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        //This function provides access to the locale and options computed during initialization of the object.

        // 1. Let dtf be the this value.
        // 2. If the implementation supports the normative optional constructor mode of 4.3 Note 1, then
        //       a. Set dtf to ? UnwrapDateTimeFormat(dtf).
        // 3. Perform ? RequireInternalSlot(dtf, [[InitializedDateTimeFormat]]).
        let dtf_object = unwrap_date_time_format(this, context)?;
        // 4. Let options be OrdinaryObjectCreate(%Object.prototype%).
        // 5. For each row of Table 15, except the header row, in table order, do
        //      a. Let p be the Property value of the current row.
        //      b. If there is an Internal Slot value in the current row, then
        //          i. Let v be the value of dtf's internal slot whose name is the Internal Slot value of the current row.
        //      c. Else,
        //          i. Let format be dtf.[[DateTimeFormat]].
        //          ii. If format has a field [[<p>]] and dtf.[[DateStyle]] is undefined and dtf.[[TimeStyle]] is undefined, then
        //              1. Let v be format.[[<p>]].
        //          iii. Else,
        //              1. Let v be undefined.
        //      d. If v is not undefined, then
        //          i. If there is a Conversion value in the current row, then
        //              1. Let conversion be the Conversion value of the current row.
        //              2. If conversion is hour12, then
        //              a. If v is "h11" or "h12", set v to true. Otherwise, set v to false.
        //              3. Else,
        //              a. Assert: conversion is number.
        //              b. Set v to 𝔽(v).
        //          ii. Perform ! CreateDataPropertyOrThrow(options, p, v).
        let result = {
            let dtf = dtf_object.borrow();
            let dtf = dtf.data();

            let time_zone_str = match &dtf.time_zone {
                FormatTimeZone::UtcOffset(offset) => {
                    let seconds = offset.to_seconds();
                    let hours = seconds / 3600;
                    let minutes = (seconds.abs() % 3600) / 60;
                    format!("{hours:+03}:{minutes:02}")
                }
                FormatTimeZone::Identifier((_tz, id)) => context
                    .timezone_provider()
                    .identifier(*id)
                    .map_err(|error| {
                        JsNativeError::range().with_message(format!(
                            "Failed to resolve time zone identifier: {error:?}"
                        ))
                    })?
                    .into_owned(),
            };
            let mut options = ObjectInitializer::new(context);
            options.property(
                js_string!("locale"),
                js_string!(dtf.locale.to_string()),
                Attribute::all(),
            );

            if let Some(ca) = &dtf.calendar_algorithm {
                options.property(
                    js_string!("calendar"),
                    js_string!(ca.as_str()),
                    Attribute::all(),
                );
            }

            if let Some(nu) = &dtf.numbering_system {
                options.property(
                    js_string!("numberingSystem"),
                    js_string!(nu.as_str()),
                    Attribute::all(),
                );
            }

            options.property(
                js_string!("timeZone"),
                js_string!(time_zone_str),
                Attribute::all(),
            );

            if let Some(hc) = dtf
                .hour_cycle
                .filter(|_| dtf.format_options.has_hour() || dtf.time_style.is_some())
            {
                options.property(
                    js_string!("hourCycle"),
                    js_string!(hc.as_str()),
                    Attribute::all(),
                );
                options.property(js_string!("hour12"), hc.is_hour12(), Attribute::all());
            }

            dtf.format_options.for_each_resolved_option(|name, value| {
                options.property(js_string!(name), value, Attribute::all());
            });

            if let Some(ds) = dtf.date_style {
                let ds_str = match ds {
                    DateStyle::Full => "full",
                    DateStyle::Long => "long",
                    DateStyle::Medium => "medium",
                    DateStyle::Short => "short",
                };
                options.property(
                    js_string!("dateStyle"),
                    js_string!(ds_str),
                    Attribute::all(),
                );
            }

            if let Some(ts) = dtf.time_style {
                let ts_str = match ts {
                    TimeStyle::Full => "full",
                    TimeStyle::Long => "long",
                    TimeStyle::Medium => "medium",
                    TimeStyle::Short => "short",
                };
                options.property(
                    js_string!("timeStyle"),
                    js_string!(ts_str),
                    Attribute::all(),
                );
            }

            options.build()
        };

        // 6. Return options.
        Ok(result.into())
    }
}

// ==== Abstract Operations ====

/// Creates a [`DateTimeFormat`] struct (internal slots only). The constructor wraps this in a
/// `JsObject` with the correct prototype; Date.prototype.toLocaleString (and friends) use it
/// directly with [`format_timestamp_with_dtf`] without allocating a JS object.
pub(crate) fn create_date_time_format(
    locales: &JsValue,
    options: &JsValue,
    date_time_format_type: FormatType,
    defaults: FormatDefaults,
    context: &mut Context,
) -> JsResult<DateTimeFormat> {
    create_date_time_format_with_tz(
        locales,
        options,
        date_time_format_type,
        defaults,
        None,
        context,
    )
}

/// Core `CreateDateTimeFormat` abstract operation with optional `toLocaleStringTimeZone`
/// for `Temporal.ZonedDateTime.prototype.toLocaleString`.
pub(crate) fn create_date_time_format_with_tz(
    locales: &JsValue,
    options: &JsValue,
    date_time_format_type: FormatType,
    defaults: FormatDefaults,
    to_locale_string_time_zone: Option<&str>,
    context: &mut Context,
) -> JsResult<DateTimeFormat> {
    // ResolveOptions 1. Let requestedLocales be ? CanonicalizeLocaleList(locales).
    let requested_locales = canonicalize_locale_list(locales, context)?;
    // ResolveOptions 3. Set options to ? CoerceOptionsToObject(options).
    let options = coerce_options_to_object(options, context)?;
    // ResolveOptions 4. Let matcher be ? GetOption(options, "localeMatcher", string, « "lookup", "best fit" », "best fit").
    let matcher = get_option(&options, js_string!("localeMatcher"), context)?.unwrap_or_default();

    let mut preferences = DtfServicePreferences::default();

    // Handle { [[Key]]: "ca", [[Property]]: "calendar" }
    // `get_option::<Value>` validates the Unicode `type` nonterminal and lowercases ASCII.
    // Unknown calendars with valid syntax fall back to the locale's default calendar in `resolve_locale`.
    preferences.inner.calendar_algorithm =
        get_option::<Value>(&options, js_string!("calendar"), context)?.and_then(|ca| {
            match ca.to_string().as_str() {
                "islamicc" => Some(CalendarAlgorithm::Hijri(Some(
                    HijriCalendarAlgorithm::Civil,
                ))),
                "ethiopic-amete-alem" => Some(CalendarAlgorithm::Ethioaa),
                _ => CalendarAlgorithm::try_from(&ca).ok(),
            }
        });

    // { [[Key]]: "nu", [[Property]]: "numberingSystem" }
    preferences.inner.numbering_system =
        get_option::<Value>(&options, js_string!("numberingSystem"), context)?
            .and_then(|nu| NumberingSystem::try_from(nu).ok());

    // { [[Key]]: "hour12", [[Property]]: "hour12", [[Type]]: boolean }
    let hour_12 = get_option::<bool>(&options, js_string!("hour12"), context)?;

    // { [[Key]]: "hc", [[Property]]: "hourCycle", [[Values]]: « "h11", "h12", "h23", "h24" » }
    let requested_hour_cycle =
        get_option::<options::HourCycle>(&options, js_string!("hourCycle"), context)?;
    if hour_12.is_some() {
        // modifyResolutionOptions step 3.c: If hour12 is not undefined, set options.[[hc]] to null.
        preferences.ignore_locale_hc = true;
    } else {
        preferences.hour_cycle = requested_hour_cycle;
        preferences.inner.hour_cycle = requested_hour_cycle.map(options::HourCycle::to_icu);
    }

    let mut intl_options = IntlOptions {
        matcher,
        preferences,
    };

    // ResolveOptions 8. Let resolution be ResolveLocale(...).
    let resolved_locale = resolve_locale::<DateTimeFormat>(
        requested_locales,
        &mut intl_options,
        context.intl_provider(),
    )?;

    // CreateDateTimeFormat step 9:
    // If resolvedCalendar is "islamic" or "islamic-rgsa", fall back to a supported calendar.
    if matches!(
        intl_options.preferences.inner.calendar_algorithm,
        Some(CalendarAlgorithm::Hijri(
            None | Some(HijriCalendarAlgorithm::Rgsa)
        ))
    ) {
        intl_options.preferences.inner.calendar_algorithm =
            Some(CalendarAlgorithm::Hijri(Some(HijriCalendarAlgorithm::Tbla)));
    }

    // Pass the resolved preferences to ICU before the legacy reporting defaults
    // below fill absent values. Explicit options must reach the formatter, while
    // absent options must retain ICU's locale-specific defaults.
    let mut formatter_preferences = intl_options.preferences.inner;

    if intl_options.preferences.inner.calendar_algorithm.is_none() {
        intl_options.preferences.inner.calendar_algorithm = Some(CalendarAlgorithm::Gregory);
    }

    if intl_options.preferences.inner.numbering_system.is_none() {
        intl_options.preferences.inner.numbering_system = NumberingSystem::try_from(
            Value::try_from_str("latn").expect("'latn' is a valid BCP 47 value"),
        )
        .ok();
    }

    // 15. Let timeZone be ? Get(options, "timeZone").
    let time_zone_opt = options.get(js_string!("timeZone"), context)?;

    // 16-17. Handle toLocaleStringTimeZone (ZonedDateTime.prototype.toLocaleString) or normal timeZone.
    let time_zone_string = if let Some(forced_tz) = to_locale_string_time_zone {
        if !time_zone_opt.is_undefined() {
            return Err(js_error!(
                TypeError: "timeZone option is not allowed when formatting Temporal.ZonedDateTime"
            ));
        }
        forced_tz.to_string()
    } else if time_zone_opt.is_undefined() {
        resolve_default_time_zone(context)
    } else {
        time_zone_opt.to_string(context)?.to_std_string_escaped()
    };

    // 18-19. Parse offset or named IANA time zone.
    let time_zone = if let Some(utc_offset) = parse_offset_time_zone_identifier(&time_zone_string) {
        FormatTimeZone::UtcOffset(utc_offset)
    } else {
        let parser =
            IanaParser::try_new_with_buffer_provider(context.intl_provider().erased_provider())
                .map_err(|_| {
                    JsNativeError::error().with_message("Failed to init time zone data provider")
                })?;
        let time_zone = parser.as_borrowed().parse(&time_zone_string);
        let time_zone_id = context
            .timezone_provider()
            .get(time_zone_string.as_bytes())
            .map_err(|_| {
                JsNativeError::range()
                    .with_message(format!("{time_zone_string:#?} was not a valid time zone."))
            })?;
        FormatTimeZone::Identifier((time_zone, time_zone_id))
    };

    // 24. Read component options.
    let mut format_options = FormatOptions::try_init(&options, context)?;
    let explicit_format_options = format_options.clone();

    // 25. Let formatMatcher be ? GetOption(options, "formatMatcher", string, « "basic", "best fit" », "best fit").
    let format_matcher =
        get_option::<FormatMatcher>(&options, js_string!("formatMatcher"), context)?
            .unwrap_or(FormatMatcher::BestFit);
    // 26. Let dateStyle be ? GetOption(options, "dateStyle", string, « "full", "long", "medium", "short" », undefined).
    let date_style = get_option::<DateStyle>(&options, js_string!("dateStyle"), context)?;
    // 28. Let timeStyle be ? GetOption(options, "timeStyle", string, « "full", "long", "medium", "short" », undefined).
    let time_style = get_option::<TimeStyle>(&options, js_string!("timeStyle"), context)?;

    // 30. If dateStyle is not undefined or timeStyle is not undefined, then
    let is_offset_tz = time_zone.is_offset();
    let (fieldset, expanded_date_fields) = if date_style.is_some() || time_style.is_some() {
        if format_options.has_explicit_format_components() {
            return Err(
                js_error!(TypeError: "cannot have explicit format components when timeStyle or dateStyle is defined"),
            );
        }
        if date_time_format_type == FormatType::Date && time_style.is_some() {
            return Err(
                js_error!(TypeError: "timeStyle cannot be defined for a date DateTimeFormat"),
            );
        }
        if date_time_format_type == FormatType::Time && date_style.is_some() {
            return Err(
                js_error!(TypeError: "dateStyle cannot be defined for a time DateTimeFormat"),
            );
        }
        (
            date_time_style_format(date_style, time_style, true, is_offset_tz)?,
            false,
        )
    // 31. Else,
    } else {
        let needs_defaults = format_options.check_dtf_type(date_time_format_type);
        if needs_defaults && defaults != FormatDefaults::Time {
            format_options.set_date_defaults();
        }
        if needs_defaults && defaults != FormatDefaults::Date {
            format_options.set_time_defaults();
        }
        if needs_defaults
            && defaults == FormatDefaults::ZonedDateTime
            && format_options.time_zone_name.is_none()
        {
            format_options.time_zone_name = Some(options::TimeZoneName::Short);
        }
        match format_matcher {
            FormatMatcher::Basic | FormatMatcher::BestFit => {
                best_fit_date_time_format(&format_options, is_offset_tz)?
            }
        }
    };

    // Steps 12-14 & 33: Resolve hourCycle when hour is formatted (and preserve explicit hour12/hc
    // so Temporal time formatting can also respect it).
    let has_hour = format_options.has_hour() || time_style.is_some();
    let resolved_hour_cycle = match hour_12 {
        Some(true) => {
            let hc = if resolved_locale.id.language == icu_locale::subtags::language!("ja") {
                options::HourCycle::H11
            } else {
                options::HourCycle::H12
            };
            formatter_preferences.hour_cycle = Some(hc.to_icu());
            Some(hc)
        }
        Some(false) => {
            formatter_preferences.hour_cycle = Some(IcuHourCycle::H23);
            Some(options::HourCycle::H23)
        }
        None => {
            if let Some(hc) = intl_options.preferences.hour_cycle {
                formatter_preferences.hour_cycle = Some(hc.to_icu());
                Some(hc)
            } else if has_hour {
                Some(detect_locale_default_hour_cycle(
                    formatter_preferences,
                    context,
                ))
            } else {
                None
            }
        }
    };

    let formatter = DateTimeFormatter::try_new_with_buffer_provider(
        context.intl_provider().erased_provider(),
        formatter_preferences,
        fieldset,
    )
    .map_err(|e| JsNativeError::range().with_message(format!("failed to load formatter: {e}")))?;

    let weekday_formatter = if date_style.is_none()
        && let Some(wd) = format_options.week_day
        && format_options.to_length() != Some(wd.to_length())
    {
        DateTimeFormatter::try_new_with_buffer_provider(
            context.intl_provider().erased_provider(),
            formatter_preferences,
            icu_datetime::fieldsets::DE::for_length(wd.to_length()),
        )
        .ok()
    } else {
        None
    };

    let day_period_names =
        load_day_period_names(format_options.day_period, formatter_preferences, context)?;

    let short_two_digit_year = if date_style == Some(DateStyle::Short) {
        detect_short_two_digit_year(&formatter, &time_zone)
    } else {
        false
    };

    let pattern_formatter = PatternFormatter::for_request(
        Request {
            locale: &resolved_locale,
            preferences: formatter_preferences,
            date_style,
            time_style,
            options: &format_options,
            hour_cycle: resolved_hour_cycle,
        },
        context,
    );

    Ok(DateTimeFormat {
        locale: resolved_locale,
        calendar_algorithm: intl_options.preferences.inner.calendar_algorithm,
        numbering_system: intl_options.preferences.inner.numbering_system,
        hour_cycle: resolved_hour_cycle,
        date_style,
        time_style,
        explicit_format_options,
        format_options,
        time_zone,
        fieldset,
        formatter_preferences,
        formatter,
        pattern_formatter,
        weekday_formatter,
        range_formatter: None,
        day_period_names,
        short_two_digit_year,
        expanded_date_fields,
        bound_format: None,
    })
}

fn load_day_period_names(
    day_period: Option<options::DayPeriod>,
    prefs: DateTimeFormatterPreferences,
    context: &Context,
) -> JsResult<Option<FixedCalendarDateTimeNames<Gregorian, TimeFieldSet>>> {
    let Some(dp) = day_period else {
        return Ok(None);
    };
    let mut names =
        FixedCalendarDateTimeNames::<Gregorian, TimeFieldSet>::new_without_number_formatting(prefs);
    names
        .load_day_period_names(
            &context.intl_provider().erased_provider().as_deserializing(),
            dp.to_name_length(),
        )
        .map_err(|e| {
            JsNativeError::range().with_message(format!("failed to load dayPeriod names: {e}"))
        })?;
    Ok(Some(names))
}

/// Detect the locale's default hour cycle by probing how ICU4X formats `00:00`.
fn detect_locale_default_hour_cycle(
    mut prefs: DateTimeFormatterPreferences,
    context: &Context,
) -> options::HourCycle {
    use writeable::Writeable;

    prefs.hour_cycle = None;
    prefs.numbering_system = NumberingSystem::try_from(
        Value::try_from_str("latn").expect("'latn' is a valid BCP 47 value"),
    )
    .ok();

    let fieldset = icu_datetime::fieldsets::T::short().with_time_precision(TimePrecision::Hour);
    let Ok(probe) = DateTimeFormatter::try_new_with_buffer_provider(
        context.intl_provider().erased_provider(),
        prefs,
        fieldset,
    ) else {
        return options::HourCycle::H12;
    };

    let Ok(midnight) = Time::try_new(0, 0, 0, 0) else {
        return options::HourCycle::H12;
    };
    let mut recorder = DateTimePartsRecorder::new();
    if probe
        .format(&midnight)
        .write_to_parts(&mut recorder)
        .is_err()
    {
        return options::HourCycle::H12;
    }

    let parts = recorder.parts();
    let has_day_period = parts.iter().any(|(kind, _, _)| *kind == "dayPeriod");
    if !has_day_period {
        return options::HourCycle::H23;
    }
    if parts
        .iter()
        .any(|(kind, _, value)| *kind == "hour" && (*value == "0" || *value == "00"))
    {
        options::HourCycle::H11
    } else {
        options::HourCycle::H12
    }
}

/// Check whether a `dateStyle: "short"` formatter uses a 2-digit year pattern (e.g. `en-US` `"1/1/20"`).
fn detect_short_two_digit_year(
    formatter: &DateTimeFormatter<CompositeFieldSet>,
    time_zone: &FormatTimeZone,
) -> bool {
    use writeable::Writeable;

    let Ok(date) = Date::try_new_iso(2020, 1, 1) else {
        return false;
    };
    let Ok(time) = Time::try_new(0, 0, 0, 0) else {
        return false;
    };
    let dt = DateTime { date, time };
    let zdt = ZonedDateTime {
        date,
        time,
        zone: time_zone.to_time_zone_info(0).at_date_time(dt),
    };
    let mut recorder = DateTimePartsRecorder::new();
    if formatter
        .format(&zdt)
        .write_to_parts(&mut recorder)
        .is_err()
    {
        return false;
    }
    let parts = recorder.parts();
    let has_era = parts.iter().any(|(kind, _, _)| *kind == "era");
    !has_era
        && parts
            .iter()
            .any(|(kind, _, value)| *kind == "year" && value.chars().count() == 2)
}

/// Detects the system's IANA time zone identifier from OS configuration when `TZ` is unset.
fn detect_system_iana_timezone() -> Option<String> {
    #[cfg(feature = "system-time-zone")]
    if let Ok(tz) = iana_time_zone::get_timezone() {
        return Some(tz);
    }

    #[cfg(unix)]
    {
        if let Ok(path) = std::fs::read_link("/etc/localtime")
            && let Some(path_str) = path.to_str()
            && let Some((_, iana)) = path_str.rsplit_once("zoneinfo/")
            && !iana.is_empty()
        {
            return Some(iana.to_string());
        }
        if let Ok(contents) = std::fs::read_to_string("/etc/timezone") {
            let trimmed = contents.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }

    None
}

/// Resolves the host default time zone identifier for `Intl.DateTimeFormat` when `timeZone`
/// is omitted, ensuring consistency with `Date` (`HostHooks::local_timezone_offset_seconds`).
fn resolve_default_time_zone(context: &Context) -> String {
    let hooks = context.host_hooks();
    let local_tz = hooks.local_timezone_identifier();
    if local_tz != js_string!("Etc/UTC") {
        return local_tz.to_std_string_escaped();
    }

    let tz_provider = context.timezone_provider();
    let matches_host_offsets = |tz_id: TimeZoneId| -> bool {
        // Verify winter and summer timestamps against `HostHooks::local_timezone_offset_seconds`
        // so custom `HostHooks` returning UTC offsets still resolve to UTC.
        const JAN_2024: i64 = 1_704_067_200;
        const JUL_2024: i64 = 1_719_792_000;
        for ts in [JAN_2024, JUL_2024] {
            let host_offset = hooks.local_timezone_offset_seconds(ts);
            let Ok(provider_offset) = tz_provider.transition_nanoseconds_for_utc_epoch_nanoseconds(
                tz_id,
                i128::from(ts) * 1_000_000_000,
            ) else {
                return false;
            };
            if provider_offset.0 as i32 != host_offset {
                return false;
            }
        }
        true
    };

    // 1. Respect `TZ` environment variable when set (including POSIX `:zoneinfo/...` paths).
    if let Ok(tz_env) = std::env::var("TZ") {
        let trimmed = tz_env.trim();
        let candidate = trimmed.strip_prefix(':').unwrap_or(trimmed);
        let candidate = candidate
            .rsplit_once("zoneinfo/")
            .map_or(candidate, |(_, name)| name);
        if candidate.is_empty() || matches!(candidate, "UTC" | "Etc/UTC" | "Z" | "GMT" | "Etc/GMT")
        {
            return "UTC".to_string();
        }
        if parse_offset_time_zone_identifier(candidate).is_some() {
            return candidate.to_string();
        }
        if let Ok(tz_id) = tz_provider.get(candidate.as_bytes())
            && matches_host_offsets(tz_id)
        {
            return candidate.to_string();
        }
    } else if let Some(sys_tz) = detect_system_iana_timezone() {
        // 2. When `TZ` is unset, use the OS system IANA zone if it matches host offsets.
        if matches!(sys_tz.as_str(), "UTC" | "Etc/UTC" | "Z" | "GMT" | "Etc/GMT") {
            return "UTC".to_string();
        }
        if let Ok(tz_id) = tz_provider.get(sys_tz.as_bytes())
            && matches_host_offsets(tz_id)
        {
            return sys_tz;
        }
    }

    // 3. Fallback for POSIX TZ rules or custom `local_timezone_offset_seconds` hooks.
    let sample_ts = 1_704_067_200;
    let offset_secs = hooks.local_timezone_offset_seconds(sample_ts);
    if offset_secs != 0 && offset_secs % 60 == 0 && offset_secs.abs() < 24 * 3600 {
        let sign = if offset_secs < 0 { '-' } else { '+' };
        let abs = offset_secs.abs();
        let hours = abs / 3600;
        let minutes = (abs % 3600) / 60;
        return format!("{sign}{hours:02}:{minutes:02}");
    }

    "UTC".to_string()
}

/// Parses an ECMA-402 offset time-zone identifier.
///
/// ICU4X's `UtcOffset` parser accepts the ISO Unicode minus sign and limits offsets to 18 hours.
/// ECMA-402 instead requires an ASCII sign and permits offsets through 23:59, so this grammar is
/// deliberately owned at the JavaScript/ICU boundary.
fn parse_offset_time_zone_identifier(identifier: &str) -> Option<UtcOffset> {
    fn two_digits(tens: u8, ones: u8) -> Option<i32> {
        if !tens.is_ascii_digit() || !ones.is_ascii_digit() {
            return None;
        }
        Some(i32::from(tens - b'0') * 10 + i32::from(ones - b'0'))
    }

    let bytes = identifier.as_bytes();
    let (sign, rest) = match bytes {
        [b'+', rest @ ..] => (1, rest),
        [b'-', rest @ ..] => (-1, rest),
        _ => return None,
    };

    let (hours, minutes) = match rest {
        [h1, h2] => (two_digits(*h1, *h2)?, 0),
        [h1, h2, m1, m2] | [h1, h2, b':', m1, m2] => (two_digits(*h1, *h2)?, two_digits(*m1, *m2)?),
        _ => return None,
    };

    if hours >= 24 || minutes >= 60 {
        return None;
    }

    Some(UtcOffset::from_seconds_unchecked(
        sign * (hours * 60 + minutes) * 60,
    ))
}

// ── formatToParts / formatRangeToParts ───────────────────────────────

/// Records the text ICU4X writes together with the field and range source each run belongs to.
#[derive(Default)]
struct DateTimePartsRecorder {
    text: String,
    /// `(ECMA-402 type, range source, end offset)` per run, in order and contiguous from 0.
    runs: Vec<(&'static str, &'static str, usize)>,
    current: &'static str,
    current_source: &'static str,
}

impl DateTimePartsRecorder {
    fn new() -> Self {
        Self {
            text: String::new(),
            runs: Vec::new(),
            current: LITERAL,
            current_source: SOURCE_SHARED,
        }
    }

    /// `(type, source, value)` per run, in order.
    fn parts(&self) -> Vec<(&'static str, &'static str, &str)> {
        let mut parts = Vec::with_capacity(self.runs.len());
        let mut start = 0;
        for &(kind, source, end) in &self.runs {
            parts.push((kind, source, &self.text[start..end]));
            start = end;
        }
        parts
    }

    fn into_owned_parts(self) -> Vec<(&'static str, &'static str, String)> {
        let mut parts = Vec::with_capacity(self.runs.len());
        let mut start = 0;
        for (kind, source, end) in self.runs {
            parts.push((kind, source, self.text[start..end].to_string()));
            start = end;
        }
        parts
    }
}

impl core::fmt::Write for DateTimePartsRecorder {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        if s.is_empty() {
            return Ok(());
        }
        self.text.push_str(s);
        let end = self.text.len();
        match self.runs.last_mut() {
            Some((kind, source, last_end))
                if *kind == self.current && *source == self.current_source =>
            {
                *last_end = end;
            }
            _ => self.runs.push((self.current, self.current_source, end)),
        }
        Ok(())
    }
}

impl writeable::PartsWrite for DateTimePartsRecorder {
    type SubPartsWrite = Self;

    fn with_part(
        &mut self,
        part: writeable::Part,
        mut f: impl FnMut(&mut Self::SubPartsWrite) -> core::fmt::Result,
    ) -> core::fmt::Result {
        if part == icu_datetime::parts::RANGE_START {
            let outer_source = self.current_source;
            self.current_source = SOURCE_START_RANGE;
            let result = f(self);
            self.current_source = outer_source;
            return result;
        }
        if part == icu_datetime::parts::RANGE_END {
            let outer_source = self.current_source;
            self.current_source = SOURCE_END_RANGE;
            let result = f(self);
            self.current_source = outer_source;
            return result;
        }

        // Keep the outermost recognised datetime field, except inside `second` where
        // decimal separator maps to `literal` and fractional digits map to `fractionalSecond`.
        let outer = self.current;
        if outer == LITERAL {
            self.current = ecma_part_type(part);
        } else if outer == "second" {
            if part == icu_decimal::parts::DECIMAL {
                self.current = LITERAL;
            } else if part == icu_decimal::parts::FRACTION {
                self.current = "fractionalSecond";
            }
        }
        let result = f(self);
        self.current = outer;
        result
    }
}

/// Map an ICU4X datetime field to its ECMA-402 part type.
fn ecma_part_type(part: writeable::Part) -> &'static str {
    use icu_datetime::parts;
    if part == parts::ERA {
        "era"
    } else if part == parts::YEAR || part == parts::EXTENDED_YEAR {
        "year"
    } else if part == parts::RELATED_YEAR {
        "relatedYear"
    } else if part == parts::YEAR_NAME {
        "yearName"
    } else if part == parts::MONTH {
        "month"
    } else if part == parts::DAY {
        "day"
    } else if part == parts::WEEKDAY {
        "weekday"
    } else if part == parts::DAY_PERIOD {
        "dayPeriod"
    } else if part == parts::HOUR {
        "hour"
    } else if part == parts::MINUTE {
        "minute"
    } else if part == parts::SECOND {
        "second"
    } else if part == parts::TIME_ZONE_NAME {
        "timeZoneName"
    } else {
        LITERAL
    }
}

/// ECMA-402's type for text that belongs to no field.
const LITERAL: &str = "literal";
const SOURCE_SHARED: &str = "shared";
const SOURCE_START_RANGE: &str = "startRange";
const SOURCE_END_RANGE: &str = "endRange";

/// Epoch day offset for 1970-01-01 in Rata Die (`0001-01-01` = 1).
const UNIX_EPOCH_RATA_DIE: i64 = 719_163;
const MS_PER_DAY: i128 = 86_400_000;

/// Compute the ICU4X `ZonedDateTime` for an epoch-millisecond timestamp using integer math
/// and `RataDie` so full ECMAScript `TimeClip` bounds (±8.64e15 ms) and sub-second precision
/// are preserved without float rounding or ±9999 year limits.
fn zoned_date_time_for_timestamp(
    dtf: &DateTimeFormat,
    timestamp: f64,
    context: &mut Context,
) -> JsResult<ZonedDateTime<Iso, TimeZoneInfo<icu_time::zone::models::AtTime>>> {
    // PartitionDateTimePattern ( dtf, x ) step 1-2:
    let x = time_clip(timestamp);
    if x.is_nan() {
        return Err(js_error!(RangeError: "formatted date cannot be NaN"));
    }

    let x_ms = x as i128;
    let epoch_ns = x_ms * 1_000_000;

    let time_zone = &dtf.time_zone;
    let time_zone_offset_seconds = match time_zone {
        FormatTimeZone::UtcOffset(offset) => offset.to_seconds(),
        FormatTimeZone::Identifier((_, time_zone_id)) => {
            let offset_seconds = context
                .timezone_provider()
                .transition_nanoseconds_for_utc_epoch_nanoseconds(*time_zone_id, epoch_ns)
                .map_err(
                    |_e| js_error!(RangeError: "unable to determine transition nanoseconds"),
                )?;
            offset_seconds.0 as i32
        }
    };

    let local_ms = x_ms + i128::from(time_zone_offset_seconds) * 1_000;
    let local_days = local_ms.div_euclid(MS_PER_DAY) as i64;
    let ms_of_day = local_ms.rem_euclid(MS_PER_DAY) as u32;

    let hour = (ms_of_day / 3_600_000) as u8;
    let minute = ((ms_of_day % 3_600_000) / 60_000) as u8;
    let second = ((ms_of_day % 60_000) / 1_000) as u8;
    let subsecond = (ms_of_day % 1_000) * 1_000_000;

    let date = Date::from_rata_die(RataDie::new(UNIX_EPOCH_RATA_DIE + local_days), Iso);
    let time = Time::try_new(hour, minute, second, subsecond)
        .ok()
        .js_expect("valid time components")?;
    let dt = DateTime { date, time };
    let tz_info_at_time = time_zone
        .to_time_zone_info(time_zone_offset_seconds)
        .at_date_time(dt);
    Ok(ZonedDateTime {
        date,
        time,
        zone: tz_info_at_time,
    })
}

impl DateTimeFormat {
    fn is_day_period_only(&self) -> bool {
        self.date_style.is_none()
            && self.time_style.is_none()
            && self.format_options.day_period.is_some()
            && self.format_options.to_date_fields().is_none()
            && self.format_options.to_time_fields().is_none()
            && self.format_options.to_zone_style().is_none()
    }

    fn format_day_period_text(&self, time: Time) -> Option<String> {
        use writeable::TryWriteable;
        let dp = self.format_options.day_period?;
        let names = self.day_period_names.as_ref()?;
        let pattern = DateTimePattern::try_from_pattern_str(dp.flexible_pattern()).ok()?;
        let formatted = names.with_pattern_unchecked(&pattern);
        let text = formatted
            .format(&time)
            .try_write_to_string()
            .ok()
            .map(std::borrow::Cow::into_owned);

        // If the bundled `DayPeriodNamesV1` lacks CLDR flexible dayPeriod rules, ICU4X falls
        // back to AM/PM. Provide standard CLDR English flexible day periods in that case.
        if self.locale.id.language == icu_locale::subtags::language!("en")
            && matches!(
                text.as_deref(),
                None | Some("AM" | "PM" | "am" | "pm" | "a" | "p")
            )
        {
            let h = time.hour.number();
            let is_exact_noon = h == 12
                && time.minute.number() == 0
                && time.second.number() == 0
                && time.subsecond.number() == 0;
            let en_dp = if is_exact_noon {
                match dp {
                    options::DayPeriod::Narrow => "n",
                    options::DayPeriod::Short | options::DayPeriod::Long => "noon",
                }
            } else {
                match h {
                    0..12 => "in the morning",
                    12..18 => "in the afternoon",
                    18..21 => "in the evening",
                    _ => "at night",
                }
            };
            return Some(en_dp.to_string());
        }

        text
    }
}

/// Remove a specific field type and its adjacent separator literal from a part list.
fn strip_part_with_separator(parts: &mut Vec<(&'static str, &'static str, String)>, target: &str) {
    while let Some(idx) = parts.iter().position(|(k, _, _)| *k == target) {
        parts.remove(idx);
        if target == "dayPeriod" {
            // Day period usually follows a space/NBSP separator before it, or precedes one at start.
            if idx > 0 && parts[idx - 1].0 == LITERAL {
                parts.remove(idx - 1);
            } else if idx < parts.len() && parts[idx].0 == LITERAL {
                parts.remove(idx);
            }
        } else {
            // Hour/minute/second or date components usually precede a separator literal (`:`, `/`, `.`).
            if idx < parts.len() && parts[idx].0 == LITERAL {
                let is_date_time_glue = parts[idx].2.contains(',');
                if !is_date_time_glue {
                    parts.remove(idx);
                } else if idx > 0 && parts[idx - 1].0 == LITERAL {
                    parts.remove(idx - 1);
                }
            } else if idx > 0 && parts[idx - 1].0 == LITERAL {
                parts.remove(idx - 1);
            }
        }
    }
}

fn is_date_part_kind(kind: &str) -> bool {
    matches!(
        kind,
        "era" | "year" | "relatedYear" | "yearName" | "month" | "day" | "weekday"
    )
}

fn is_time_part_kind(kind: &str) -> bool {
    matches!(
        kind,
        "dayPeriod" | "hour" | "minute" | "second" | "fractionalSecond"
    )
}

/// Normalize the decimal separator before `fractionalSecond` for Arabic numbering systems
/// (`arab` / `arabext`) when ICU4X falls back to the Latin decimal point `.`.
fn normalize_fractional_second_separator(
    dtf: &DateTimeFormat,
    parts: &mut [(&'static str, &'static str, String)],
) {
    let uses_arabic_decimal = dtf
        .numbering_system
        .as_ref()
        .is_some_and(|nu| matches!(nu.as_str(), "arab" | "arabext"));
    if !uses_arabic_decimal {
        return;
    }
    for i in 1..parts.len() {
        if parts[i].0 == "fractionalSecond" && parts[i - 1].0 == LITERAL && parts[i - 1].2 == "." {
            parts[i - 1].2 = "\u{066B}".to_string();
        }
    }
}

/// Normalize `"GMT+0"` to `"GMT"` for zero-offset localized GMT short format (`gmtZeroFormat`).
fn normalize_zero_offset_gmt(
    dtf: &DateTimeFormat,
    parts: &mut [(&'static str, &'static str, String)],
) {
    if !matches!(dtf.time_zone, FormatTimeZone::UtcOffset(offset) if offset.to_seconds() == 0) {
        return;
    }
    for (kind, _, value) in parts {
        if *kind == "timeZoneName" && value == "GMT+0" {
            *value = "GMT".to_string();
        }
    }
}

/// Normalize narrow no-break space (`\u{202f}`) before `dayPeriod` (`AM`/`PM`) to ASCII space
/// consistently across all `DateTimeFormat` modes so skeleton and style formatters agree.
fn normalize_day_period_space(parts: &mut [(&'static str, &'static str, String)]) {
    for i in 1..parts.len() {
        if parts[i].0 == "dayPeriod" && parts[i - 1].0 == LITERAL && parts[i - 1].2 == "\u{202f}" {
            parts[i - 1].2 = " ".to_string();
        }
    }
}

/// Shows the time of day (`in the morning`) in place of `AM` and `PM`, or after
/// a time that has neither, when the options ask for it.
fn replace_day_period(
    dtf: &DateTimeFormat,
    time: Time,
    parts: &mut Vec<(&'static str, &'static str, String)>,
) {
    let Some(text) = dtf.format_day_period_text(time) else {
        return;
    };
    let mut replaced = false;
    for i in 0..parts.len() {
        if parts[i].0 == "dayPeriod" {
            parts[i].2.clone_from(&text);
            if i > 0
                && parts[i - 1].0 == LITERAL
                && (parts[i - 1].2 == "\u{202f}" || parts[i - 1].2 == "\u{00a0}")
            {
                parts[i - 1].2 = " ".to_string();
            }
            replaced = true;
        }
    }
    if !replaced {
        if !parts.is_empty() {
            parts.push((LITERAL, SOURCE_SHARED, " ".to_string()));
        }
        parts.push(("dayPeriod", SOURCE_SHARED, text));
    }
}

/// Post-processing that every way of formatting needs.
fn finish_parts(
    dtf: &DateTimeFormat,
    time: Time,
    parts: &mut [(&'static str, &'static str, String)],
) {
    // `hourCycle: "h24"` formats midnight hour 0 as 24.
    if dtf.hour_cycle == Some(options::HourCycle::H24) && time.hour.number() == 0 {
        for (kind, _, value) in &mut *parts {
            if *kind == "hour" && (*value == "0" || *value == "00") {
                *value = "24".to_string();
            }
        }
    }
    normalize_fractional_second_separator(dtf, parts);
    normalize_zero_offset_gmt(dtf, parts);
    normalize_day_period_space(parts);
}

/// Apply post-processing to single-datetime parts for ECMA-402 features that ICU4X's
/// composite field sets don't express directly (flexible `dayPeriod`, partial time
/// options without `hour`, expanded partial date+time options, 2-digit years, `h24` midnight).
fn postprocess_single_parts(
    dtf: &DateTimeFormat,
    date: Date<Iso>,
    time: Time,
    mut parts: Vec<(&'static str, &'static str, String)>,
) -> Vec<(&'static str, &'static str, String)> {
    use writeable::Writeable;

    // 0. Override weekday text when an explicit `weekday` length differs from the composite
    //    date fieldset's length (e.g. `{ weekday: "short", month: "long", day: "numeric" }`).
    if let Some(wd_formatter) = &dtf.weekday_formatter {
        let mut wd_recorder = DateTimePartsRecorder::new();
        if wd_formatter
            .format(&date)
            .write_to_parts(&mut wd_recorder)
            .is_ok()
            && let Some((_, _, wd_text)) = wd_recorder
                .into_owned_parts()
                .into_iter()
                .find(|(k, _, _)| *k == "weekday")
        {
            for (kind, _, value) in &mut parts {
                if *kind == "weekday" {
                    value.clone_from(&wd_text);
                }
            }
        }
    }

    // 1. Flexible dayPeriod replacement / insertion.
    replace_day_period(dtf, time, &mut parts);

    // 2. Partial date+time combinations expanded to an ICU4X-supported date fieldset.
    if dtf.expanded_date_fields && dtf.date_style.is_none() {
        if dtf.format_options.year.is_none() {
            strip_part_with_separator(&mut parts, "year");
        }
        if dtf.format_options.month.is_none() {
            strip_part_with_separator(&mut parts, "month");
        }
        if dtf.format_options.day.is_none() {
            strip_part_with_separator(&mut parts, "day");
        }
        if dtf.format_options.week_day.is_none() {
            strip_part_with_separator(&mut parts, "weekday");
        }
    }

    // 3. Partial time options without `hour` (e.g., `{ minute, second }`, `{ second }`,
    //    `{ fractionalSecondDigits }`).
    if dtf.time_style.is_none()
        && dtf.format_options.hour.is_none()
        && dtf.format_options.to_time_fields().is_some()
    {
        strip_part_with_separator(&mut parts, "hour");
        if dtf.format_options.day_period.is_none() {
            strip_part_with_separator(&mut parts, "dayPeriod");
        }
        if dtf.format_options.minute.is_none() {
            strip_part_with_separator(&mut parts, "minute");
        }
        if dtf.format_options.second.is_none()
            && dtf.format_options.fractional_second_digits.is_some()
        {
            strip_part_with_separator(&mut parts, "second");
        }
    }

    // 4. `dateStyle: "short"` 2-digit year & `year: "2-digit"` truncation.
    let truncate_year =
        dtf.short_two_digit_year || dtf.format_options.year == Some(options::Year::TwoDigit);
    if truncate_year {
        let has_era = parts.iter().any(|(k, _, _)| *k == "era");
        if !has_era {
            for (kind, _, value) in &mut parts {
                if *kind == "year" && !value.starts_with('-') {
                    let chars: Vec<char> = value.chars().collect();
                    if chars.len() > 2 {
                        *value = chars[chars.len() - 2..].iter().collect();
                    } else if chars.len() == 1
                        && dtf.format_options.year == Some(options::Year::TwoDigit)
                        && chars[0].is_ascii_digit()
                    {
                        *value = format!("0{}", chars[0]);
                    }
                }
            }
        }
    }

    finish_parts(dtf, time, &mut parts);

    // 5. When formatting explicit `numeric` month/day (not `dateStyle` and not `2-digit`),
    //    strip a leading zero that ICU4X's short-date pattern may emit (e.g. `de`: `02.01.1970` -> `2.1.1970`).
    if dtf.date_style.is_none() {
        let strip_month = dtf.format_options.month == Some(options::Month::Numeric);
        let strip_day = dtf.format_options.day == Some(options::Day::Numeric);
        if strip_month || strip_day {
            for (kind, _, value) in &mut parts {
                if ((*kind == "month" && strip_month) || (*kind == "day" && strip_day))
                    && value.len() == 2
                    && value.as_bytes()[0] == b'0'
                    && value.as_bytes()[1].is_ascii_digit()
                {
                    value.remove(0);
                }
            }
        }
    }

    parts
}

/// Produce formatted `(type, source, value)` parts for a single `ZonedDateTime`.
fn partition_date_time_parts(
    dtf: &DateTimeFormat,
    zdt: &ZonedDateTime<Iso, TimeZoneInfo<icu_time::zone::models::AtTime>>,
) -> JsResult<Vec<(&'static str, &'static str, String)>> {
    use writeable::Writeable;

    if dtf.is_day_period_only() {
        let text = dtf.format_day_period_text(zdt.time).unwrap_or_default();
        return Ok(vec![("dayPeriod", SOURCE_SHARED, text)]);
    }

    if let Some(formatter) = &dtf.pattern_formatter {
        let mut recorder = DateTimePartsRecorder::new();
        if formatter.write(zdt, &mut recorder) {
            let mut parts = recorder.into_owned_parts();
            replace_day_period(dtf, zdt.time, &mut parts);
            finish_parts(dtf, zdt.time, &mut parts);
            return Ok(parts);
        }
    }

    let mut recorder = DateTimePartsRecorder::new();
    dtf.formatter
        .format(zdt)
        .write_to_parts(&mut recorder)
        .map_err(|_| js_error!(RangeError: "could not format date"))?;
    Ok(postprocess_single_parts(
        dtf,
        zdt.date,
        zdt.time,
        recorder.into_owned_parts(),
    ))
}

/// Produce formatted `(type, source, value)` parts for a range between two `ZonedDateTime`s.
fn partition_date_time_range_parts(
    dtf: &mut DateTimeFormat,
    start: &ZonedDateTime<Iso, TimeZoneInfo<icu_time::zone::models::AtTime>>,
    end: &ZonedDateTime<Iso, TimeZoneInfo<icu_time::zone::models::AtTime>>,
    context: &Context,
) -> JsResult<Vec<(&'static str, &'static str, String)>> {
    use writeable::Writeable;

    // Step 13 of PartitionDateTimeRangePattern: if all formatted fields are practically equal,
    // return the single formatted pattern with every part's source set to "shared".
    let start_parts = partition_date_time_parts(dtf, start)?;
    let end_parts = partition_date_time_parts(dtf, end)?;
    if start_parts == end_parts {
        return Ok(start_parts);
    }

    // For options requiring custom post-processing that ICU4X's DateRangeFormatter doesn't
    // directly model (dayPeriod-only, partial time without hour, flexible dayPeriod,
    // expanded partial date+time), compose startRange + locale range separator + endRange directly.
    let needs_custom_range = dtf.is_day_period_only()
        || dtf.expanded_date_fields
        || dtf.weekday_formatter.is_some()
        || dtf.format_options.day_period.is_some()
        || (dtf.time_style.is_none()
            && dtf.format_options.hour.is_none()
            && dtf.format_options.to_time_fields().is_some());

    if needs_custom_range {
        let sep = detect_locale_range_separator(dtf.formatter_preferences, context);
        let mut out = Vec::with_capacity(start_parts.len() + 1 + end_parts.len());
        for (kind, _, val) in start_parts {
            out.push((kind, SOURCE_START_RANGE, val));
        }
        out.push((LITERAL, SOURCE_SHARED, sep));
        for (kind, _, val) in end_parts {
            out.push((kind, SOURCE_END_RANGE, val));
        }
        return Ok(out);
    }

    // Load range formatter lazily.
    let range_formatter = match &mut dtf.range_formatter {
        Some(formatter) => formatter,
        slot @ None => {
            if let Ok(rf) = DateRangeFormatter::try_new_with_buffer_provider(
                context.intl_provider().erased_provider(),
                dtf.formatter_preferences,
                dtf.fieldset,
            ) {
                slot.insert(rf)
            } else {
                // Fallback if ICU4X lacks range data for this fieldset combination.
                let sep = detect_locale_range_separator(dtf.formatter_preferences, context);
                let mut out = Vec::with_capacity(start_parts.len() + 1 + end_parts.len());
                for (kind, _, val) in start_parts {
                    out.push((kind, SOURCE_START_RANGE, val));
                }
                out.push((LITERAL, SOURCE_SHARED, sep));
                for (kind, _, val) in end_parts {
                    out.push((kind, SOURCE_END_RANGE, val));
                }
                return Ok(out);
            }
        }
    };

    let mut recorder = DateTimePartsRecorder::new();
    range_formatter
        .format(start, end)
        .write_to_parts(&mut recorder)
        .map_err(|_| js_error!(RangeError: "could not format date range"))?;
    let mut parts = recorder.into_owned_parts();

    // If ICU4X fell back to full `start + sep + end` (no shared non-literal parts),
    // collapse shared fields cleanly with accurate `startRange`/`endRange`/`shared` sources:
    // 1. Mixed date+time formatter with identical calendar dates (CLDR `TimeRangeMixed`).
    // 2. Date-only Gregorian formatter with non-numeric month (e.g. `Jan 3 – 5, 2019`,
    //    `Jan 3 – Mar 4, 2019`), sharing only fields coarser than the greatest difference.
    let has_shared_field = parts
        .iter()
        .any(|(kind, source, _)| *source == SOURCE_SHARED && *kind != LITERAL);
    if !has_shared_field {
        let sep = || {
            parts
                .iter()
                .find(|(k, s, _)| *k == LITERAL && *s == SOURCE_SHARED)
                .map_or_else(
                    || detect_locale_range_separator(dtf.formatter_preferences, context),
                    |(_, _, v)| v.clone(),
                )
        };

        if start.date == end.date
            && let Some(first_time_start) = start_parts
                .iter()
                .position(|(k, _, _)| is_time_part_kind(k))
            && let Some(first_time_end) =
                end_parts.iter().position(|(k, _, _)| is_time_part_kind(k))
            && first_time_start == first_time_end
            && first_time_start > 0
            && start_parts[..first_time_start] == end_parts[..first_time_end]
            && start_parts[..first_time_start]
                .iter()
                .any(|(k, _, _)| is_date_part_kind(k))
            && start_parts[..first_time_start]
                .iter()
                .all(|(k, _, _)| *k == LITERAL || is_date_part_kind(k))
        {
            let mut collapsed = Vec::with_capacity(start_parts.len() + 1 + end_parts.len());
            for (kind, _, val) in &start_parts[..first_time_start] {
                collapsed.push((*kind, SOURCE_SHARED, val.clone()));
            }
            for (kind, _, val) in &start_parts[first_time_start..] {
                collapsed.push((*kind, SOURCE_START_RANGE, val.clone()));
            }
            collapsed.push((LITERAL, SOURCE_SHARED, sep()));
            for (kind, _, val) in &end_parts[first_time_end..] {
                collapsed.push((*kind, SOURCE_END_RANGE, val.clone()));
            }
            return Ok(collapsed);
        }

        let is_gregorian = matches!(
            dtf.calendar_algorithm,
            None | Some(CalendarAlgorithm::Gregory | CalendarAlgorithm::Iso8601)
        );
        let has_named_month = matches!(
            dtf.format_options.month,
            Some(options::Month::Short | options::Month::Long)
        ) || (dtf.time_style.is_none()
            && matches!(dtf.date_style, Some(DateStyle::Medium | DateStyle::Long)));
        let pure_ymd_parts = start_parts.len() == end_parts.len()
            && start_parts
                .iter()
                .zip(end_parts.iter())
                .all(|((k1, _, _), (k2, _, _))| {
                    k1 == k2 && matches!(*k1, "year" | "month" | "day" | LITERAL)
                });

        if is_gregorian && has_named_month && pure_ymd_parts && start.date.year() == end.date.year()
        {
            let same_month = start.date.month() == end.date.month();
            let is_shareable_field = |k: &str| k == "year" || (same_month && k == "month");
            let len = start_parts.len();

            // Shared prefix: identical parts containing only shareable fields + literals,
            // bounded by the last shareable field and its immediately following literal.
            let mut prefix = 0;
            let mut last_shared_prefix_field = None;
            while prefix < len && start_parts[prefix] == end_parts[prefix] {
                let k = start_parts[prefix].0;
                if is_shareable_field(k) {
                    last_shared_prefix_field = Some(prefix);
                    prefix += 1;
                } else if k == LITERAL && last_shared_prefix_field.is_some() {
                    prefix += 1;
                } else {
                    break;
                }
            }
            if last_shared_prefix_field.is_none() {
                prefix = 0;
            }

            // Shared suffix: identical parts from the end containing only shareable fields + literals,
            // bounded by the first shareable field and its immediately preceding literal.
            let mut suffix = 0;
            let mut first_shared_suffix_field = None;
            while suffix < len - prefix {
                let idx = len - 1 - suffix;
                if start_parts[idx] != end_parts[idx] {
                    break;
                }
                let k = start_parts[idx].0;
                if is_shareable_field(k) {
                    first_shared_suffix_field = Some(idx);
                    suffix += 1;
                } else if k == LITERAL && first_shared_suffix_field.is_some() {
                    suffix += 1;
                } else {
                    break;
                }
            }
            if first_shared_suffix_field.is_none() {
                suffix = 0;
            }

            let mid_end = len - suffix;
            let has_shared = prefix > 0 || suffix > 0;
            let has_mid_field = start_parts[prefix..mid_end]
                .iter()
                .any(|(k, _, _)| *k != LITERAL);
            if has_shared && has_mid_field {
                let mut collapsed = Vec::with_capacity(len * 2 + 1);
                for (kind, _, val) in &start_parts[..prefix] {
                    collapsed.push((*kind, SOURCE_SHARED, val.clone()));
                }
                for (kind, _, val) in &start_parts[prefix..mid_end] {
                    collapsed.push((*kind, SOURCE_START_RANGE, val.clone()));
                }
                collapsed.push((LITERAL, SOURCE_SHARED, sep()));
                for (kind, _, val) in &end_parts[prefix..mid_end] {
                    collapsed.push((*kind, SOURCE_END_RANGE, val.clone()));
                }
                for (kind, _, val) in &start_parts[mid_end..] {
                    collapsed.push((*kind, SOURCE_SHARED, val.clone()));
                }
                return Ok(collapsed);
            }
        }
    }

    // Apply 2-digit year truncation and h24 midnight adjustment to range parts too.
    let truncate_year =
        dtf.short_two_digit_year || dtf.format_options.year == Some(options::Year::TwoDigit);
    if truncate_year {
        let has_era = parts.iter().any(|(k, _, _)| *k == "era");
        if !has_era {
            for (kind, _, value) in &mut parts {
                if *kind == "year" && !value.starts_with('-') {
                    let chars: Vec<char> = value.chars().collect();
                    if chars.len() > 2 {
                        *value = chars[chars.len() - 2..].iter().collect();
                    } else if chars.len() == 1
                        && dtf.format_options.year == Some(options::Year::TwoDigit)
                        && chars[0].is_ascii_digit()
                    {
                        *value = format!("0{}", chars[0]);
                    }
                }
            }
        }
    }

    if dtf.hour_cycle == Some(options::HourCycle::H24) {
        for (kind, source, value) in &mut parts {
            if *kind == "hour" && (*value == "0" || *value == "00") {
                let is_midnight = (*source == SOURCE_START_RANGE && start.time.hour.number() == 0)
                    || (*source == SOURCE_END_RANGE && end.time.hour.number() == 0)
                    || (*source == SOURCE_SHARED
                        && start.time.hour.number() == 0
                        && end.time.hour.number() == 0);
                if is_midnight {
                    *value = "24".to_string();
                }
            }
        }
    }

    normalize_fractional_second_separator(dtf, &mut parts);
    normalize_zero_offset_gmt(dtf, &mut parts);
    normalize_day_period_space(&mut parts);

    Ok(parts)
}

/// Probe the locale's standard range separator literal (e.g. `" – "` in `en-US`).
fn detect_locale_range_separator(prefs: DateTimeFormatterPreferences, context: &Context) -> String {
    use writeable::Writeable;

    let Ok(rf) = DateRangeFormatter::try_new_with_buffer_provider(
        context.intl_provider().erased_provider(),
        prefs,
        icu_datetime::fieldsets::YMD::short(),
    ) else {
        return " – ".to_string();
    };
    let (Ok(d1), Ok(d2)) = (Date::try_new_iso(1970, 1, 2), Date::try_new_iso(1971, 1, 2)) else {
        return " – ".to_string();
    };
    let mut recorder = DateTimePartsRecorder::new();
    if rf.format(&d1, &d2).write_to_parts(&mut recorder).is_err() {
        return " – ".to_string();
    }
    recorder
        .parts()
        .into_iter()
        .find(|(kind, source, _)| *kind == LITERAL && *source == SOURCE_SHARED)
        .map_or_else(|| " – ".to_string(), |(_, _, val)| val.to_string())
}

#[cfg(feature = "temporal")]
const NS_PER_DAY: i128 = 86_400_000_000_000;

/// Value accepted by `Intl.DateTimeFormat` formatting methods (`ToDateTimeFormattable`).
pub(crate) enum DateTimeFormattable {
    Number(f64),
    #[cfg(feature = "temporal")]
    PlainDate(temporal_rs::PlainDate),
    #[cfg(feature = "temporal")]
    PlainTime(temporal_rs::PlainTime),
    #[cfg(feature = "temporal")]
    PlainDateTime(temporal_rs::PlainDateTime),
    #[cfg(feature = "temporal")]
    PlainYearMonth(temporal_rs::PlainYearMonth),
    #[cfg(feature = "temporal")]
    PlainMonthDay(temporal_rs::PlainMonthDay),
    #[cfg(feature = "temporal")]
    Instant(temporal_rs::Instant),
    #[cfg(feature = "temporal")]
    ZonedDateTime,
}

#[cfg(feature = "temporal")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TemporalKind {
    PlainDate,
    PlainTime,
    PlainDateTime,
    PlainYearMonth,
    PlainMonthDay,
    Instant,
}

fn to_date_time_formattable(
    value: &JsValue,
    context: &mut Context,
) -> JsResult<DateTimeFormattable> {
    #[cfg(feature = "temporal")]
    if let Some(obj) = value.as_object() {
        use crate::builtins::temporal::{
            Instant, PlainDate, PlainDateTime, PlainMonthDay, PlainTime, PlainYearMonth,
            ZonedDateTime as TemporalZonedDateTime,
        };
        if let Some(d) = obj.downcast_ref::<PlainDate>() {
            return Ok(DateTimeFormattable::PlainDate(d.inner.clone()));
        }
        if let Some(t) = obj.downcast_ref::<PlainTime>() {
            return Ok(DateTimeFormattable::PlainTime(t.inner));
        }
        if let Some(dt) = obj.downcast_ref::<PlainDateTime>() {
            return Ok(DateTimeFormattable::PlainDateTime(dt.inner.clone()));
        }
        if let Some(ym) = obj.downcast_ref::<PlainYearMonth>() {
            return Ok(DateTimeFormattable::PlainYearMonth(ym.inner.clone()));
        }
        if let Some(md) = obj.downcast_ref::<PlainMonthDay>() {
            return Ok(DateTimeFormattable::PlainMonthDay(md.inner.clone()));
        }
        if let Some(i) = obj.downcast_ref::<Instant>() {
            return Ok(DateTimeFormattable::Instant(*i.inner));
        }
        if obj.downcast_ref::<TemporalZonedDateTime>().is_some() {
            return Ok(DateTimeFormattable::ZonedDateTime);
        }
    }

    Ok(DateTimeFormattable::Number(value.to_number(context)?))
}

fn same_formattable_kind(x: &DateTimeFormattable, y: &DateTimeFormattable) -> bool {
    core::mem::discriminant(x) == core::mem::discriminant(y)
}

#[cfg(feature = "temporal")]
fn zoned_date_time_for_epoch_nanoseconds(
    epoch_ns: i128,
    time_zone: &FormatTimeZone,
    is_plain: bool,
    context: &Context,
) -> JsResult<ZonedDateTime<Iso, TimeZoneInfo<icu_time::zone::models::AtTime>>> {
    let time_zone_offset_seconds = if is_plain {
        0
    } else {
        match time_zone {
            FormatTimeZone::UtcOffset(offset) => offset.to_seconds(),
            FormatTimeZone::Identifier((_, time_zone_id)) => {
                let offset_seconds = context
                    .timezone_provider()
                    .transition_nanoseconds_for_utc_epoch_nanoseconds(*time_zone_id, epoch_ns)
                    .map_err(
                        |_e| js_error!(RangeError: "unable to determine transition nanoseconds"),
                    )?;
                offset_seconds.0 as i32
            }
        }
    };

    let local_ns = epoch_ns + i128::from(time_zone_offset_seconds) * 1_000_000_000;
    let local_days = local_ns.div_euclid(NS_PER_DAY) as i64;
    let ns_of_day = local_ns.rem_euclid(NS_PER_DAY) as u64;

    let hour = (ns_of_day / 3_600_000_000_000) as u8;
    let minute = ((ns_of_day % 3_600_000_000_000) / 60_000_000_000) as u8;
    let second = ((ns_of_day % 60_000_000_000) / 1_000_000_000) as u8;
    let subsecond = (ns_of_day % 1_000_000_000) as u32;

    let date = Date::from_rata_die(RataDie::new(UNIX_EPOCH_RATA_DIE + local_days), Iso);
    let time = Time::try_new(hour, minute, second, subsecond)
        .ok()
        .js_expect("valid time components")?;
    let dt = DateTime { date, time };
    let tz_info_at_time = if is_plain {
        TimeZone::UNKNOWN
            .with_offset(Some(UtcOffset::zero()))
            .at_date_time(dt)
    } else {
        time_zone
            .to_time_zone_info(time_zone_offset_seconds)
            .at_date_time(dt)
    };
    Ok(ZonedDateTime {
        date,
        time,
        zone: tz_info_at_time,
    })
}

#[cfg(feature = "temporal")]
fn check_temporal_calendar(
    dtf: &DateTimeFormat,
    temporal_cal: &str,
    allow_iso_wildcard: bool,
) -> JsResult<()> {
    let dtf_cal = dtf
        .calendar_algorithm
        .as_ref()
        .map_or("gregory", CalendarAlgorithm::as_str);
    if temporal_cal == dtf_cal || (allow_iso_wildcard && temporal_cal == "iso8601") {
        Ok(())
    } else {
        Err(js_error!(
            RangeError: "Temporal object calendar '{}' does not match DateTimeFormat calendar '{}'",
            temporal_cal,
            dtf_cal
        ))
    }
}

#[cfg(feature = "temporal")]
fn build_temporal_dtf(
    dtf: &DateTimeFormat,
    kind: TemporalKind,
    context: &Context,
) -> JsResult<DateTimeFormat> {
    let explicit = &dtf.explicit_format_options;
    let explicit_has_dt = explicit.has_date_defaults() || explicit.has_time_defaults();
    let is_offset_tz = dtf.time_zone.is_offset();

    let (eff_date_style, eff_time_style, eff_options, fieldset, expanded_date_fields) = if dtf
        .date_style
        .is_some()
        || dtf.time_style.is_some()
    {
        match kind {
            TemporalKind::Instant => (
                dtf.date_style,
                dtf.time_style,
                FormatOptions::default(),
                dtf.fieldset,
                false,
            ),
            TemporalKind::PlainDateTime => {
                let fs = date_time_style_format(dtf.date_style, dtf.time_style, false, false)?;
                (
                    dtf.date_style,
                    dtf.time_style,
                    FormatOptions::default(),
                    fs,
                    false,
                )
            }
            TemporalKind::PlainDate => {
                let Some(ds) = dtf.date_style else {
                    return Err(js_error!(
                        TypeError: "cannot format Temporal.PlainDate with timeStyle only"
                    ));
                };
                let fs = date_time_style_format(Some(ds), None, false, false)?;
                (Some(ds), None, FormatOptions::default(), fs, false)
            }
            TemporalKind::PlainTime => {
                let Some(ts) = dtf.time_style else {
                    return Err(js_error!(
                        TypeError: "cannot format Temporal.PlainTime with dateStyle only"
                    ));
                };
                let fs = date_time_style_format(None, Some(ts), false, false)?;
                (None, Some(ts), FormatOptions::default(), fs, false)
            }
            TemporalKind::PlainYearMonth => {
                let Some(ds) = dtf.date_style else {
                    return Err(js_error!(
                        TypeError: "cannot format Temporal.PlainYearMonth with timeStyle only"
                    ));
                };
                let mut builder = FieldSetBuilder::default();
                builder.length = Some(match ds {
                    DateStyle::Full | DateStyle::Long => Length::Long,
                    DateStyle::Medium => Length::Medium,
                    DateStyle::Short => Length::Short,
                });
                builder.date_fields = Some(DateFields::YM);
                let fs = builder
                    .build_composite()
                    .map_err(|e| JsNativeError::range().with_message(e.to_string()))?;
                (Some(ds), None, FormatOptions::default(), fs, false)
            }
            TemporalKind::PlainMonthDay => {
                let Some(ds) = dtf.date_style else {
                    return Err(js_error!(
                        TypeError: "cannot format Temporal.PlainMonthDay with timeStyle only"
                    ));
                };
                let mut builder = FieldSetBuilder::default();
                builder.length = Some(match ds {
                    DateStyle::Full | DateStyle::Long => Length::Long,
                    DateStyle::Medium => Length::Medium,
                    DateStyle::Short => Length::Short,
                });
                builder.date_fields = Some(DateFields::MD);
                let fs = builder
                    .build_composite()
                    .map_err(|e| JsNativeError::range().with_message(e.to_string()))?;
                (Some(ds), None, FormatOptions::default(), fs, false)
            }
        }
    } else {
        let opts = if explicit_has_dt {
            match kind {
                TemporalKind::Instant => dtf.format_options.clone(),
                TemporalKind::PlainDateTime => {
                    let mut opts = explicit.clone();
                    opts.time_zone_name = None;
                    opts
                }
                TemporalKind::PlainDate => {
                    let opts = FormatOptions {
                        week_day: explicit.week_day,
                        era: explicit.era,
                        year: explicit.year,
                        month: explicit.month,
                        day: explicit.day,
                        ..FormatOptions::default()
                    };
                    if !opts.has_date_defaults() {
                        return Err(js_error!(
                            TypeError: "no overlapping date options for Temporal.PlainDate"
                        ));
                    }
                    opts
                }
                TemporalKind::PlainYearMonth => {
                    let opts = FormatOptions {
                        era: explicit.era,
                        year: explicit.year,
                        month: explicit.month,
                        ..FormatOptions::default()
                    };
                    if opts.year.is_none() && opts.month.is_none() {
                        return Err(js_error!(
                            TypeError: "no overlapping year/month options for Temporal.PlainYearMonth"
                        ));
                    }
                    opts
                }
                TemporalKind::PlainMonthDay => {
                    let opts = FormatOptions {
                        month: explicit.month,
                        day: explicit.day,
                        ..FormatOptions::default()
                    };
                    if opts.month.is_none() && opts.day.is_none() {
                        return Err(js_error!(
                            TypeError: "no overlapping month/day options for Temporal.PlainMonthDay"
                        ));
                    }
                    opts
                }
                TemporalKind::PlainTime => {
                    let opts = FormatOptions {
                        day_period: explicit.day_period,
                        hour: explicit.hour,
                        minute: explicit.minute,
                        second: explicit.second,
                        fractional_second_digits: explicit.fractional_second_digits,
                        ..FormatOptions::default()
                    };
                    if !opts.has_time_defaults() {
                        return Err(js_error!(
                            TypeError: "no overlapping time options for Temporal.PlainTime"
                        ));
                    }
                    opts
                }
            }
        } else {
            let mut opts = FormatOptions::default();
            match kind {
                TemporalKind::PlainDate => {
                    opts.era = explicit.era;
                    opts.set_date_defaults();
                }
                TemporalKind::PlainYearMonth => {
                    opts.era = explicit.era;
                    opts.year = Some(options::Year::Numeric);
                    opts.month = Some(options::Month::Numeric);
                }
                TemporalKind::PlainMonthDay => {
                    opts.month = Some(options::Month::Numeric);
                    opts.day = Some(options::Day::Numeric);
                }
                TemporalKind::PlainTime => {
                    opts.set_time_defaults();
                }
                TemporalKind::PlainDateTime => {
                    opts.era = explicit.era;
                    opts.set_date_defaults();
                    opts.set_time_defaults();
                }
                TemporalKind::Instant => {
                    opts.era = explicit.era;
                    opts.time_zone_name = dtf.format_options.time_zone_name;
                    opts.set_date_defaults();
                    opts.set_time_defaults();
                }
            }
            opts
        };
        let (fs, expanded) = best_fit_date_time_format(&opts, is_offset_tz)?;
        (None, None, opts, fs, expanded)
    };

    let formatter = DateTimeFormatter::try_new_with_buffer_provider(
        context.intl_provider().erased_provider(),
        dtf.formatter_preferences,
        fieldset,
    )
    .map_err(|e| JsNativeError::range().with_message(format!("failed to load formatter: {e}")))?;

    let weekday_formatter = if eff_date_style.is_none()
        && let Some(wd) = eff_options.week_day
        && eff_options.to_length() != Some(wd.to_length())
    {
        DateTimeFormatter::try_new_with_buffer_provider(
            context.intl_provider().erased_provider(),
            dtf.formatter_preferences,
            icu_datetime::fieldsets::DE::for_length(wd.to_length()),
        )
        .ok()
    } else {
        None
    };

    let day_period_names =
        load_day_period_names(eff_options.day_period, dtf.formatter_preferences, context)?;

    let short_two_digit_year = if eff_date_style == Some(DateStyle::Short) {
        detect_short_two_digit_year(&formatter, &dtf.time_zone)
    } else {
        false
    };

    // A style can name fields that the value does not have, which its patterns
    // cannot leave out.
    let has_style = eff_date_style.is_some() || eff_time_style.is_some();
    let pattern_formatter = if has_style && kind != TemporalKind::Instant {
        None
    } else {
        PatternFormatter::for_request(
            Request {
                locale: &dtf.locale,
                preferences: dtf.formatter_preferences,
                date_style: eff_date_style,
                time_style: eff_time_style,
                options: &eff_options,
                hour_cycle: dtf.hour_cycle,
            },
            context,
        )
    };

    Ok(DateTimeFormat {
        locale: dtf.locale.clone(),
        calendar_algorithm: dtf.calendar_algorithm,
        numbering_system: dtf.numbering_system,
        hour_cycle: dtf.hour_cycle,
        date_style: eff_date_style,
        time_style: eff_time_style,
        explicit_format_options: eff_options.clone(),
        format_options: eff_options,
        time_zone: dtf.time_zone.clone(),
        fieldset,
        formatter_preferences: dtf.formatter_preferences,
        formatter,
        pattern_formatter,
        weekday_formatter,
        range_formatter: None,
        day_period_names,
        short_two_digit_year,
        expanded_date_fields,
        bound_format: None,
    })
}

#[cfg(feature = "temporal")]
fn temporal_value_to_zdt(
    dtf: &DateTimeFormat,
    val: &DateTimeFormattable,
    context: &Context,
) -> JsResult<(
    TemporalKind,
    ZonedDateTime<Iso, TimeZoneInfo<icu_time::zone::models::AtTime>>,
)> {
    match val {
        DateTimeFormattable::PlainDate(pd) => {
            check_temporal_calendar(dtf, pd.calendar().identifier(), true)?;
            let zdt = zoned_date_time_for_epoch_nanoseconds(
                pd.epoch_ns_for_utc().as_i128(),
                &dtf.time_zone,
                true,
                context,
            )?;
            Ok((TemporalKind::PlainDate, zdt))
        }
        DateTimeFormattable::PlainTime(pt) => {
            let zdt = zoned_date_time_for_epoch_nanoseconds(
                pt.epoch_ns_for_utc().as_i128(),
                &dtf.time_zone,
                true,
                context,
            )?;
            Ok((TemporalKind::PlainTime, zdt))
        }
        DateTimeFormattable::PlainDateTime(pdt) => {
            check_temporal_calendar(dtf, pdt.calendar().identifier(), true)?;
            let zdt = zoned_date_time_for_epoch_nanoseconds(
                pdt.epoch_ns_for_utc().as_i128(),
                &dtf.time_zone,
                true,
                context,
            )?;
            Ok((TemporalKind::PlainDateTime, zdt))
        }
        DateTimeFormattable::PlainYearMonth(ym) => {
            check_temporal_calendar(dtf, ym.calendar().identifier(), false)?;
            let zdt = zoned_date_time_for_epoch_nanoseconds(
                ym.epoch_ns_for_utc().as_i128(),
                &dtf.time_zone,
                true,
                context,
            )?;
            Ok((TemporalKind::PlainYearMonth, zdt))
        }
        DateTimeFormattable::PlainMonthDay(md) => {
            check_temporal_calendar(dtf, md.calendar().identifier(), false)?;
            let zdt = zoned_date_time_for_epoch_nanoseconds(
                md.epoch_ns_for_utc().as_i128(),
                &dtf.time_zone,
                true,
                context,
            )?;
            Ok((TemporalKind::PlainMonthDay, zdt))
        }
        DateTimeFormattable::Instant(inst) => {
            let zdt = zoned_date_time_for_epoch_nanoseconds(
                inst.epoch_nanoseconds().as_i128(),
                &dtf.time_zone,
                false,
                context,
            )?;
            Ok((TemporalKind::Instant, zdt))
        }
        DateTimeFormattable::ZonedDateTime => Err(js_error!(
            TypeError: "Temporal.ZonedDateTime cannot be formatted with Intl.DateTimeFormat; use ZonedDateTime.prototype.toLocaleString"
        )),
        DateTimeFormattable::Number(_) => unreachable!("Number handled separately"),
    }
}

fn partition_formattable_parts(
    dtf: &DateTimeFormat,
    value: DateTimeFormattable,
    context: &mut Context,
) -> JsResult<Vec<(&'static str, &'static str, String)>> {
    match value {
        DateTimeFormattable::Number(timestamp) => {
            let zdt = zoned_date_time_for_timestamp(dtf, timestamp, context)?;
            partition_date_time_parts(dtf, &zdt)
        }
        #[cfg(feature = "temporal")]
        other => {
            let (kind, zdt) = temporal_value_to_zdt(dtf, &other, context)?;
            let temp_dtf = build_temporal_dtf(dtf, kind, context)?;
            partition_date_time_parts(&temp_dtf, &zdt)
        }
    }
}

fn partition_formattable_range_parts(
    dtf: &mut DateTimeFormat,
    x: DateTimeFormattable,
    y: DateTimeFormattable,
    context: &mut Context,
) -> JsResult<Vec<(&'static str, &'static str, String)>> {
    if !same_formattable_kind(&x, &y) {
        return Err(js_error!(
            TypeError: "formatRange arguments must be of the same Temporal type or both numeric"
        ));
    }
    match (x, y) {
        (DateTimeFormattable::Number(start), DateTimeFormattable::Number(end)) => {
            let start_zdt = zoned_date_time_for_timestamp(dtf, start, context)?;
            let end_zdt = zoned_date_time_for_timestamp(dtf, end, context)?;
            partition_date_time_range_parts(dtf, &start_zdt, &end_zdt, context)
        }
        #[cfg(feature = "temporal")]
        (x_val, y_val) => {
            let (kind, start_zdt) = temporal_value_to_zdt(dtf, &x_val, context)?;
            let (_, end_zdt) = temporal_value_to_zdt(dtf, &y_val, context)?;
            let mut temp_dtf = build_temporal_dtf(dtf, kind, context)?;
            partition_date_time_range_parts(&mut temp_dtf, &start_zdt, &end_zdt, context)
        }
        #[cfg(not(feature = "temporal"))]
        _ => unreachable!(),
    }
}

fn format_formattable_with_dtf(
    dtf: &DateTimeFormat,
    value: DateTimeFormattable,
    context: &mut Context,
) -> JsResult<JsValue> {
    let parts = partition_formattable_parts(dtf, value, context)?;
    let mut result = String::new();
    for (_, _, val) in parts {
        result.push_str(&val);
    }
    Ok(JsString::from(result).into())
}

fn format_formattable_to_parts_with_dtf(
    dtf: &DateTimeFormat,
    value: DateTimeFormattable,
    context: &mut Context,
) -> JsResult<JsValue> {
    let owned_parts = partition_formattable_parts(dtf, value, context)?;
    let parts = crate::builtins::Array::array_create(0, None, context)?;
    for (index, (kind, _, val)) in owned_parts.into_iter().enumerate() {
        let part = JsObject::with_object_proto(context.intrinsics());
        part.create_data_property_or_throw(js_string!("type"), js_string!(kind), context)?;
        part.create_data_property_or_throw(js_string!("value"), JsString::from(val), context)?;
        parts.create_data_property_or_throw(index, part, context)?;
    }
    Ok(parts.into())
}

/// `FormatDateTime` — the formatted string for a numeric timestamp (used by `Date.prototype.toLocale*String`).
pub(crate) fn format_timestamp_with_dtf(
    dtf: &DateTimeFormat,
    timestamp: f64,
    context: &mut Context,
) -> JsResult<JsValue> {
    format_formattable_with_dtf(dtf, DateTimeFormattable::Number(timestamp), context)
}

/// Helper for `Temporal.{PlainDate,PlainTime,PlainDateTime,PlainYearMonth,PlainMonthDay,Instant}.prototype.toLocaleString`.
#[cfg(feature = "temporal")]
pub(crate) fn format_temporal_to_locale_string(
    value: DateTimeFormattable,
    locales: &JsValue,
    options: &JsValue,
    required: FormatType,
    defaults: FormatDefaults,
    context: &mut Context,
) -> JsResult<JsValue> {
    let dtf = create_date_time_format(locales, options, required, defaults, context)?;
    format_formattable_with_dtf(&dtf, value, context)
}

/// Helper for `Temporal.ZonedDateTime.prototype.toLocaleString`.
#[cfg(feature = "temporal")]
pub(crate) fn format_zoned_date_time_to_locale_string(
    zdt: &temporal_rs::ZonedDateTime,
    locales: &JsValue,
    options: &JsValue,
    context: &mut Context,
) -> JsResult<JsValue> {
    let tz_id = zdt
        .time_zone()
        .identifier_with_provider(context.timezone_provider())?;
    let dtf = create_date_time_format_with_tz(
        locales,
        options,
        FormatType::Any,
        FormatDefaults::ZonedDateTime,
        Some(&tz_id),
        context,
    )?;
    check_temporal_calendar(&dtf, zdt.calendar().identifier(), true)?;
    let icu_zdt = zoned_date_time_for_epoch_nanoseconds(
        zdt.epoch_nanoseconds().as_i128(),
        &dtf.time_zone,
        false,
        context,
    )?;
    let parts = partition_date_time_parts(&dtf, &icu_zdt)?;
    let mut result = String::new();
    for (_, _, val) in parts {
        result.push_str(&val);
    }
    Ok(JsString::from(result).into())
}

fn adjust_zone_style_for_offset(
    zone_style: Option<ZoneStyle>,
    is_offset_tz: bool,
) -> Option<ZoneStyle> {
    if !is_offset_tz {
        return zone_style;
    }
    match zone_style {
        Some(ZoneStyle::SpecificShort | ZoneStyle::GenericShort) => {
            Some(ZoneStyle::LocalizedOffsetShort)
        }
        Some(ZoneStyle::SpecificLong | ZoneStyle::GenericLong) => {
            Some(ZoneStyle::LocalizedOffsetLong)
        }
        other => other,
    }
}

fn date_time_style_format(
    date_style: Option<DateStyle>,
    time_style: Option<TimeStyle>,
    include_zone: bool,
    is_offset_tz: bool,
) -> JsResult<CompositeFieldSet> {
    let mut builder = FieldSetBuilder::default();
    builder.length = match date_style {
        Some(DateStyle::Full | DateStyle::Long) => Some(Length::Long),
        Some(DateStyle::Medium) => Some(Length::Medium),
        Some(DateStyle::Short) => Some(Length::Short),
        None => match time_style {
            Some(TimeStyle::Full | TimeStyle::Long) => Some(Length::Long),
            Some(TimeStyle::Medium) => Some(Length::Medium),
            Some(TimeStyle::Short) => Some(Length::Short),
            None => return Err(js_error!(TypeError: "dateStyle or timeStyle must be defined")),
        },
    };
    builder.date_fields = match date_style {
        Some(DateStyle::Full) => Some(DateFields::YMDE),
        Some(DateStyle::Long | DateStyle::Medium | DateStyle::Short) => Some(DateFields::YMD),
        None => None,
    };
    builder.time_precision = match time_style {
        Some(TimeStyle::Full | TimeStyle::Long | TimeStyle::Medium) => Some(TimePrecision::Second),
        Some(TimeStyle::Short) => Some(TimePrecision::Minute),
        None => None,
    };
    builder.zone_style = if include_zone {
        adjust_zone_style_for_offset(
            match time_style {
                Some(TimeStyle::Full) => Some(ZoneStyle::SpecificLong),
                Some(TimeStyle::Long) => Some(ZoneStyle::SpecificShort),
                _ => None,
            },
            is_offset_tz,
        )
    } else {
        None
    };
    builder
        .build_composite()
        .map_err(|e| JsNativeError::range().with_message(e.to_string()).into())
}

fn best_fit_date_time_format(
    format_options: &FormatOptions,
    is_offset_tz: bool,
) -> JsResult<(CompositeFieldSet, bool)> {
    let mut builder = FieldSetBuilder::default();
    builder.length = format_options.to_length();
    builder.date_fields = format_options.to_date_fields();
    builder.year_style = format_options.to_year_style();
    builder.time_precision = format_options.to_time_fields();
    builder.zone_style = adjust_zone_style_for_offset(format_options.to_zone_style(), is_offset_tz);
    builder.alignment = format_options.to_alignment();

    // `dayPeriod`-only options are formatted via `FixedCalendarDateTimeNames`;
    // supply a minimal placeholder fieldset so `DateTimeFormatter` construction succeeds.
    if builder.date_fields.is_none()
        && builder.time_precision.is_none()
        && builder.zone_style.is_none()
        && format_options.day_period.is_some()
    {
        builder.time_precision = Some(TimePrecision::Hour);
    }

    if let Ok(fs) = builder.clone().build_composite() {
        return Ok((fs, false));
    }

    // Some valid ECMA-402 date+time combinations (such as `{ month, hour }` or `{ year, hour }`)
    // aren't directly represented by ICU4X's `CompositeFieldSet`. Expand to the smallest
    // supported date+time fieldset and strip the unrequested date components in postprocessing.
    if let Some(df) = builder.date_fields {
        let expanded = match df {
            DateFields::M | DateFields::D => Some(DateFields::MD),
            DateFields::Y | DateFields::YM => Some(DateFields::YMD),
            DateFields::E => Some(DateFields::DE),
            _ => None,
        };
        if let Some(expanded_df) = expanded {
            builder.date_fields = Some(expanded_df);
            if let Ok(fs) = builder.clone().build_composite() {
                return Ok((fs, true));
            }
        }
    }

    builder
        .build_composite()
        .map(|fs| (fs, false))
        .map_err(|e| JsNativeError::range().with_message(e.to_string()).into())
}

/// Identifies a specific category of date-time components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FormatType {
    Date,
    Time,
    Any,
}

/// Identifies which default values to use when none are specified.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FormatDefaults {
    Date,
    Time,
    All,
    ZonedDateTime,
}

fn require_date_time_format(value: &JsValue) -> JsResult<JsObject<DateTimeFormat>> {
    value
        .as_object()
        .and_then(|o| o.downcast::<DateTimeFormat>().ok())
        .ok_or_else(
            || js_error!(TypeError: "value was not an initialized `Intl.DateTimeFormat` object"),
        )
}

/// Abstract operation [`UnwrapDateTimeFormat ( dtf )`][spec].
///
/// This also checks that the returned object is a `DateTimeFormat`, which skips the
/// call to `RequireInternalSlot`.
///
/// [spec]: https://tc39.es/ecma402/#sec-unwrapdatetimeformat
fn unwrap_date_time_format(
    dtf: &JsValue,
    context: &mut Context,
) -> JsResult<JsObject<DateTimeFormat>> {
    // 1. If Type(dtf) is not Object, throw a TypeError exception.
    let dtf_o = dtf.as_object().ok_or_else(|| {
        JsNativeError::typ()
            .with_message("value was not an initialized `Intl.DateTimeFormat` object")
    })?;

    if let Ok(dtf) = dtf_o.clone().downcast::<DateTimeFormat>() {
        // 3. Return dtf.
        return Ok(dtf);
    }

    // 2. If dtf does not have an [[InitializedDateTimeFormat]] internal slot and
    //    ? OrdinaryHasInstance(%Intl.DateTimeFormat%, dtf) is true, then
    let constructor = context
        .intrinsics()
        .constructors()
        .date_time_format()
        .constructor();
    if JsValue::ordinary_has_instance(&constructor.into(), dtf, context)? {
        let fallback_symbol = context
            .intrinsics()
            .objects()
            .intl()
            .borrow()
            .data()
            .fallback_symbol();

        //    a. Return ? Get(dtf, %Intl%.[[FallbackSymbol]]).
        if let Some(dtf) = dtf_o
            .get(fallback_symbol, context)?
            .as_object()
            .and_then(|o| o.downcast::<DateTimeFormat>().ok())
        {
            return Ok(dtf);
        }
    }

    Err(JsNativeError::typ()
        .with_message("object was not an initialized `Intl.DateTimeFormat` object")
        .into())
}
