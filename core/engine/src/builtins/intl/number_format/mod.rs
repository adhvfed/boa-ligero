use std::{cell::Cell, rc::Rc};

use boa_gc::{Finalize, Trace, custom_trace};
use boa_icu_data::{
    BoaCurrencyAccountingPatternsV1, BoaCurrencyNamesV1, BoaNumberSpecialSymbolsV2,
    NumberSpecialSymbols,
};
use fixed_decimal::{Decimal, FloatPrecision, Sign, SignDisplay};
use icu_decimal::{
    AbstractFormatter, CompactDecimalFormatter, DecimalFormatter, DecimalFormatterPreferences,
    FormattedDecimal, FormattedSign,
    options::{DecimalFormatterOptions, GroupingStrategy},
    preferences::{CompactDecimalFormatterPreferences, NumberingSystem},
    provider::{DecimalDigitsV1, DecimalSymbolsV1},
};

use icu_experimental::dimension::currency::CurrencyType;
use icu_experimental::dimension::provider::{
    currency::{
        essentials::CurrencyEssentialsV1, fractions::CurrencyFractionsV1,
        symbols::CurrencySymbolsV1,
    },
    percent::DecimalPercentV1,
};
use icu_locale::{Locale, extensions::unicode::Value};
use icu_plurals::PluralOperands;
use icu_provider::{
    DataErrorKind, DataMarker, DataMarkerAttributes, DataPayload, DataProvider,
    DynamicDataProvider, buf::BufferMarker,
};
use num_bigint::BigInt;
use num_traits::Num;
use writeable::Writeable;

use super::{
    Service,
    locale::{canonicalize_locale_list, filter_locales, resolve_locale},
    options::{IntlOptions, coerce_options_to_object},
    parts::{PartsCollector, UnmarkedStyle, range_parts_into_js_array},
};
use crate::{
    Context, JsArgs, JsData, JsNativeError, JsObject, JsResult, JsString, JsSymbol, JsValue,
    NativeFunction,
    builtins::{
        BuiltInConstructor, BuiltInObject, IntrinsicObject, builder::BuiltInBuilder,
        options::get_option,
    },
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    js_string,
    object::{
        FunctionObjectBuilder, JsFunction, ObjectInitializer,
        internal_methods::get_prototype_from_constructor,
    },
    property::{Attribute, PropertyDescriptor},
    realm::Realm,
    string::StaticJsStrings,
    value::PreferredType,
};
use crate::{js_error, value::JsVariant};

mod options;
pub(crate) use options::*;
mod scientific;
use scientific::FormattedScientific;
mod percent;
use percent::FormattedPercent;
mod currency;
use currency::{CurrencyFormatterOptions, FormattedCurrency};
mod currency_name;
use currency_name::{CurrencyNameData, FormattedCurrencyName};
mod unit;
use unit::{FormattedUnit, UnitData};
mod range;
use range::RangeFormatter;

#[cfg(test)]
mod tests;

enum FormattedNumeric<'a, T> {
    Decimal(FormattedDecimal<'a>),
    Scientific(FormattedScientific<'a>),
    Compact(T),
    Special(FormattedSign<'a, SpecialValue<'a>>),
}

#[derive(Debug, Clone, Copy)]
struct SpecialValue<'a> {
    value: &'a str,
    part: &'static str,
}

impl Writeable for SpecialValue<'_> {
    fn write_to<W: core::fmt::Write + ?Sized>(&self, sink: &mut W) -> core::fmt::Result {
        sink.write_str(self.value)
    }

    fn write_to_parts<S: writeable::PartsWrite + ?Sized>(&self, sink: &mut S) -> core::fmt::Result {
        let part = writeable::Part {
            category: "number",
            value: self.part,
        };
        sink.with_part(part, |sink| self.write_to(sink))
    }
}

impl<T: Writeable> Writeable for FormattedNumeric<'_, T> {
    fn write_to<W: core::fmt::Write + ?Sized>(&self, sink: &mut W) -> core::fmt::Result {
        match self {
            Self::Decimal(d) => d.write_to(sink),
            Self::Scientific(s) => s.write_to(sink),
            Self::Compact(c) => c.write_to(sink),
            Self::Special(s) => s.write_to(sink),
        }
    }

    fn write_to_parts<S: writeable::PartsWrite + ?Sized>(&self, sink: &mut S) -> core::fmt::Result {
        match self {
            Self::Decimal(d) => d.write_to_parts(sink),
            Self::Scientific(s) => s.write_to_parts(sink),
            Self::Compact(c) => c.write_to_parts(sink),
            Self::Special(s) => s.write_to_parts(sink),
        }
    }

    fn writeable_length_hint(&self) -> writeable::LengthHint {
        match self {
            Self::Decimal(d) => d.writeable_length_hint(),
            Self::Scientific(s) => s.writeable_length_hint(),
            Self::Compact(c) => c.writeable_length_hint(),
            Self::Special(s) => s.writeable_length_hint(),
        }
    }

    fn writeable_borrow(&self) -> Option<&str> {
        match self {
            Self::Decimal(d) => d.writeable_borrow(),
            Self::Scientific(s) => s.writeable_borrow(),
            Self::Compact(c) => c.writeable_borrow(),
            Self::Special(s) => s.writeable_borrow(),
        }
    }

    fn write_to_string(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Decimal(d) => d.write_to_string(),
            Self::Scientific(s) => s.write_to_string(),
            Self::Compact(c) => c.write_to_string(),
            Self::Special(s) => s.write_to_string(),
        }
    }
}

enum FormattedNumber<'a, T> {
    Plain(FormattedNumeric<'a, T>),
    Percent(FormattedPercent<'a, FormattedNumeric<'a, T>>),
    Currency(FormattedCurrency<'a, FormattedNumeric<'a, T>>),
    CurrencyName(FormattedCurrencyName<'a, FormattedNumeric<'a, T>>),
    Unit(FormattedUnit<'a, FormattedNumeric<'a, T>>),
}

impl<T: Writeable> Writeable for FormattedNumber<'_, T> {
    fn write_to<W: core::fmt::Write + ?Sized>(&self, sink: &mut W) -> core::fmt::Result {
        match self {
            Self::Plain(number) => number.write_to(sink),
            Self::Percent(number) => number.write_to(sink),
            Self::Currency(number) => number.write_to(sink),
            Self::CurrencyName(number) => number.write_to(sink),
            Self::Unit(number) => number.write_to(sink),
        }
    }

    fn write_to_parts<S: writeable::PartsWrite + ?Sized>(&self, sink: &mut S) -> core::fmt::Result {
        match self {
            Self::Plain(number) => number.write_to_parts(sink),
            Self::Percent(number) => number.write_to_parts(sink),
            Self::Currency(number) => number.write_to_parts(sink),
            Self::CurrencyName(number) => number.write_to_parts(sink),
            Self::Unit(number) => number.write_to_parts(sink),
        }
    }

    fn writeable_length_hint(&self) -> writeable::LengthHint {
        match self {
            Self::Plain(number) => number.writeable_length_hint(),
            Self::Percent(number) => number.writeable_length_hint(),
            Self::Currency(number) => number.writeable_length_hint(),
            Self::CurrencyName(number) => number.writeable_length_hint(),
            Self::Unit(number) => number.writeable_length_hint(),
        }
    }
}

/// A value in the domain of ECMA-402's `Intl Mathematical Value` specification type.
#[derive(Debug, PartialEq)]
pub(crate) enum IntlMathematicalValue {
    Finite(Decimal),
    Infinity { negative: bool },
    NaN,
}

impl IntlMathematicalValue {
    pub(crate) fn try_from_f64(number: f64) -> Result<Self, fixed_decimal::LimitError> {
        if number.is_nan() {
            Ok(Self::NaN)
        } else if number.is_infinite() {
            Ok(Self::Infinity {
                negative: number.is_sign_negative(),
            })
        } else {
            Decimal::try_from_f64(number, FloatPrecision::RoundTrip).map(Self::Finite)
        }
    }
}

fn special_value_sign(value: &IntlMathematicalValue, sign_display: SignDisplay) -> Sign {
    match value {
        IntlMathematicalValue::Infinity { negative: true }
            if sign_display != SignDisplay::Never =>
        {
            Sign::Negative
        }
        IntlMathematicalValue::Infinity { negative: false }
            if matches!(sign_display, SignDisplay::Always | SignDisplay::ExceptZero) =>
        {
            Sign::Positive
        }
        IntlMathematicalValue::NaN if sign_display == SignDisplay::Always => Sign::Positive,
        _ => Sign::None,
    }
}

#[derive(Debug)]
enum Formatter {
    Standard(DecimalFormatter),
    Scientific {
        significand: DecimalFormatter,
        exponent: DecimalFormatter,
        notation: NotationKind,
    },
    Compact {
        inner: CompactDecimalFormatter,
        sign_formatter: Box<DecimalFormatter>,
        display: CompactDisplay,
    },
}

impl Formatter {
    fn format<'l>(
        &'l self,
        value: &'l IntlMathematicalValue,
        special_symbols: Option<&'l NumberSpecialSymbols<'l>>,
        sign_display: SignDisplay,
        exponent: i16,
    ) -> FormattedNumeric<'l, impl Writeable> {
        match value {
            IntlMathematicalValue::Finite(decimal) => match self {
                Formatter::Standard(fmt) => FormattedNumeric::Decimal(fmt.format(decimal)),
                Formatter::Scientific {
                    significand,
                    exponent: exponent_formatter,
                    ..
                } => FormattedNumeric::Scientific(FormattedScientific::new(
                    significand.format(decimal),
                    exponent,
                    exponent_formatter,
                    special_symbols.map_or("E", |symbols| &*symbols.exponential),
                )),
                Formatter::Compact { inner, .. } => FormattedNumeric::Compact(
                    inner
                        .format_with_exponent(decimal, u8::try_from(exponent).unwrap_or(0))
                        .expect("compact exponent matches decimal magnitude"),
                ),
            },
            IntlMathematicalValue::Infinity { .. } => {
                let sign = special_value_sign(value, sign_display);
                let value = special_symbols.map_or("∞", |symbols| &*symbols.infinity);
                FormattedNumeric::Special(self.sign_formatter().format_sign(
                    SpecialValue {
                        value,
                        part: "infinity",
                    },
                    sign,
                ))
            }
            IntlMathematicalValue::NaN => {
                let sign = special_value_sign(value, sign_display);
                let value = special_symbols.map_or("NaN", |symbols| &*symbols.nan);
                FormattedNumeric::Special(
                    self.sign_formatter()
                        .format_sign(SpecialValue { value, part: "nan" }, sign),
                )
            }
        }
    }

    fn sign_formatter(&self) -> &DecimalFormatter {
        match self {
            Self::Standard(formatter) => formatter,
            Self::Scientific { significand, .. } => significand,
            Self::Compact { sign_formatter, .. } => sign_formatter,
        }
    }

    const fn notation(&self) -> NotationKind {
        match self {
            Self::Standard(_) => NotationKind::Standard,
            Self::Scientific { notation, .. } => *notation,
            Self::Compact { .. } => NotationKind::Compact,
        }
    }
}

#[derive(Debug)]
enum StyleData {
    Plain,
    Percent(DataPayload<DecimalPercentV1>),
    Currency {
        essentials: DataPayload<CurrencyEssentialsV1>,
        symbol: Option<DataPayload<CurrencySymbolsV1>>,
        accounting_patterns: Option<DataPayload<BoaCurrencyAccountingPatternsV1>>,
    },
    CurrencyName(CurrencyNameData),
    Unit(UnitData),
}

#[derive(Debug, Finalize, JsData)]
// Safety: `NumberFormat` only contains non-traceable types.
pub(crate) struct NumberFormat {
    locale: Locale,
    formatter: Formatter,
    style_data: StyleData,
    special_symbols: Option<DataPayload<BoaNumberSpecialSymbolsV2>>,
    numbering_system: NumberingSystem,
    unit_options: UnitFormatOptions,
    digit_options: DigitFormatOptions,
    use_grouping: GroupingStrategy,
    sign_display: SignDisplay,
    bound_format: Option<JsFunction>,
}

// SAFETY: the implementation correctly traces the only field
// that needs tracing.
unsafe impl Trace for NumberFormat {
    custom_trace!(this, mark, {
        if let Some(f) = &this.bound_format {
            mark(f);
        }
    });
}

impl NumberFormat {
    fn exponent_for_magnitude(&self, magnitude: i16) -> i16 {
        match &self.formatter {
            Formatter::Scientific {
                notation: NotationKind::Scientific,
                ..
            } => magnitude,
            Formatter::Scientific {
                notation: NotationKind::Engineering,
                ..
            } => magnitude.div_euclid(3) * 3,
            Formatter::Compact { inner, .. } => {
                i16::from(inner.compact_exponent_for_magnitude(magnitude))
            }
            Formatter::Standard(_) | Formatter::Scientific { .. } => 0,
        }
    }

    /// [`ComputeExponent ( numberFormat, x )`][spec].
    ///
    /// The provisional formatting step is required for values such as `999.9`
    /// that cross an exponent boundary after rounding.
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-computeexponent
    fn compute_exponent(&self, value: &Decimal) -> i16 {
        if value.is_zero() {
            return 0;
        }

        let magnitude = value.nonzero_magnitude_start();
        let exponent = self.exponent_for_magnitude(magnitude);
        let Some(scale) = exponent.checked_neg() else {
            return exponent;
        };

        let mut rounded = value.clone();
        rounded.multiply_pow10(scale);
        self.digit_options.format_fixed_decimal(&mut rounded);

        if rounded.is_zero()
            || rounded.nonzero_magnitude_start() == magnitude.saturating_sub(exponent)
        {
            exponent
        } else {
            self.exponent_for_magnitude(magnitude.saturating_add(1))
        }
    }

    /// [`FormatNumeric ( numberFormat, x )`][full] and [`FormatNumericToParts ( numberFormat, x )`][parts].
    ///
    /// The returned struct implements `Writable`, allowing to either write the number as a full
    /// string or by parts.
    ///
    /// [full]: https://tc39.es/ecma402/#sec-formatnumber
    /// [parts]: https://tc39.es/ecma402/#sec-formatnumbertoparts
    pub(crate) fn format<'l>(
        &'l self,
        value: &'l mut IntlMathematicalValue,
    ) -> impl Writeable + 'l {
        let is_percent = matches!(self.style_data, StyleData::Percent(_));
        let owns_sign = matches!(
            self.style_data,
            StyleData::Percent(_) | StyleData::Currency { .. }
        );
        let mut style_sign = special_value_sign(value, self.sign_display);
        let mut operands = None;

        let exponent = if let IntlMathematicalValue::Finite(value) = value {
            if is_percent {
                value.multiply_pow10(2);
            }
            let mut exponent = if matches!(
                self.formatter.notation(),
                NotationKind::Scientific | NotationKind::Engineering | NotationKind::Compact
            ) {
                self.compute_exponent(value)
            } else {
                0
            };
            if let Some(scale) = exponent.checked_neg() {
                value.multiply_pow10(scale);
            }
            self.digit_options.format_fixed_decimal(value);
            if let Formatter::Compact { inner, .. } = &self.formatter {
                let expected = i16::from(inner.compact_exponent_for_magnitude(
                    value.nonzero_magnitude_start().saturating_add(exponent),
                ));
                if expected != exponent {
                    value.multiply_pow10(exponent - expected);
                    exponent = expected;
                }
            }
            value.apply_sign_display(self.sign_display);
            if matches!(
                self.style_data,
                StyleData::Unit(_) | StyleData::CurrencyName(_)
            ) {
                operands = Some(PluralOperands::from(&*value));
            }
            if owns_sign {
                style_sign = value.sign();
                value.set_sign(Sign::None);
            }
            exponent
        } else {
            0
        };

        let number = self.formatter.format(
            value,
            self.special_symbols.as_ref().map(DataPayload::get),
            if owns_sign {
                SignDisplay::Never
            } else {
                self.sign_display
            },
            exponent,
        );

        match &self.style_data {
            StyleData::Plain => FormattedNumber::Plain(number),
            StyleData::Percent(essentials) => FormattedNumber::Percent(FormattedPercent::new(
                number,
                essentials.get(),
                style_sign,
            )),
            StyleData::Currency {
                essentials,
                symbol,
                accounting_patterns,
            } => {
                let UnitFormatOptions::Currency {
                    currency,
                    display: _,
                    sign,
                } = &self.unit_options
                else {
                    unreachable!("currency style data requires currency format options")
                };
                FormattedNumber::Currency(FormattedCurrency::new(
                    number,
                    essentials.get(),
                    symbol.as_ref().map(DataPayload::get),
                    self.formatter.sign_formatter(),
                    style_sign,
                    CurrencyFormatterOptions {
                        currency: *currency,
                        sign: *sign,
                    },
                    accounting_patterns.as_ref().map(DataPayload::get),
                ))
            }
            StyleData::CurrencyName(data) => {
                FormattedNumber::CurrencyName(FormattedCurrencyName::new(number, data, operands))
            }
            StyleData::Unit(data) => {
                FormattedNumber::Unit(FormattedUnit::new(number, data, operands))
            }
        }
    }

    fn unmarked_style(&self) -> UnmarkedStyle {
        if matches!(self.formatter, Formatter::Compact { .. }) {
            UnmarkedStyle::Compact
        } else {
            UnmarkedStyle::Literal
        }
    }

    pub(crate) fn collect_parts(
        &self,
        value: &mut IntlMathematicalValue,
    ) -> JsResult<PartsCollector> {
        let mut parts = PartsCollector::new(self.unmarked_style());
        self.format(value)
            .write_to_parts(&mut parts)
            .map_err(|error| JsNativeError::typ().with_message(error.to_string()))?;
        Ok(parts)
    }

    /// Resolves the effective numbering system for the given decimal preferences.
    pub(crate) fn resolve_numbering_system(
        provider: &crate::context::icu::IntlProvider,
        preferences: DecimalFormatterPreferences,
    ) -> JsResult<NumberingSystem> {
        struct RequestInspector<'a> {
            inner: &'a dyn DynamicDataProvider<BufferMarker>,
            nu: Cell<Option<Box<DataMarkerAttributes>>>,
        }
        impl DynamicDataProvider<BufferMarker> for RequestInspector<'_> {
            fn load_data(
                &self,
                marker: icu_provider::DataMarkerInfo,
                req: icu_provider::DataRequest<'_>,
            ) -> Result<icu_provider::DataResponse<BufferMarker>, icu_provider::DataError>
            {
                if marker.id == DecimalDigitsV1::INFO.id {
                    self.nu.set(Some(req.id.marker_attributes.to_owned()));
                }
                self.inner.load_data(marker, req)
            }
        }

        let inspector = RequestInspector {
            inner: provider.erased_provider(),
            nu: Cell::new(None),
        };
        let _formatter = DecimalFormatter::try_new_with_buffer_provider(
            &inspector,
            preferences,
            DecimalFormatterOptions::default(),
        )
        .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?;

        (|| {
            let nu = inspector.nu.into_inner()?;
            let nu = Value::try_from_str(&nu).ok()?;
            NumberingSystem::try_from(nu).ok()
        })()
        .ok_or_else(|| {
            js_error!(
                TypeError: "could not obtain resolved numbering system from Intl provider"
            )
        })
    }

    /// Constructs a `NumberFormat` tailored for formatting a single duration unit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_duration_unit(
        locale: Locale,
        numbering_system: NumberingSystem,
        unit: Option<(&'static str, UnitDisplay)>,
        minimum_integer_digits: u8,
        fractional: Option<(u8, u8)>,
        use_grouping: GroupingStrategy,
        sign_display: SignDisplay,
        provider: &crate::context::icu::IntlProvider,
    ) -> JsResult<Self> {
        let (unit_options, style_data) = if let Some((unit_name, display)) = unit {
            let parsed_unit: Unit = unit_name
                .parse()
                .map_err(|_| js_error!(TypeError: "invalid duration unit"))?;
            let data = UnitData::try_new(provider, &locale, &parsed_unit, display)
                .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?;
            (
                UnitFormatOptions::Unit {
                    unit: parsed_unit,
                    display,
                },
                StyleData::Unit(data),
            )
        } else {
            (UnitFormatOptions::Decimal, StyleData::Plain)
        };

        let (min_frac, max_frac, rounding_mode) = if let Some((min_f, max_f)) = fractional {
            (
                min_f,
                max_f,
                fixed_decimal::SignedRoundingMode::Unsigned(
                    fixed_decimal::UnsignedRoundingMode::Trunc,
                ),
            )
        } else {
            (
                0,
                3,
                fixed_decimal::SignedRoundingMode::Unsigned(
                    fixed_decimal::UnsignedRoundingMode::HalfExpand,
                ),
            )
        };

        let digit_options = DigitFormatOptions {
            minimum_integer_digits,
            rounding_increment: RoundingIncrement::from_u16(1).expect("1 is a valid increment"),
            rounding_mode,
            trailing_zero_display: TrailingZeroDisplay::Auto,
            rounding_type: RoundingType::FractionDigits(Extrema {
                minimum: min_frac,
                maximum: max_frac,
            }),
            rounding_priority: RoundingPriority::Auto,
        };

        let mut preferences = DecimalFormatterPreferences::from(&locale);
        preferences.numbering_system = Some(numbering_system);

        let mut decimal_options = DecimalFormatterOptions::default();
        decimal_options.grouping_strategy = Some(use_grouping);

        let formatter = Formatter::Standard(
            DecimalFormatter::try_new_with_buffer_provider(
                provider.erased_provider(),
                preferences,
                decimal_options,
            )
            .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?,
        );

        Ok(Self {
            locale,
            formatter,
            style_data,
            special_symbols: None,
            numbering_system,
            unit_options,
            digit_options,
            use_grouping,
            sign_display,
            bound_format: None,
        })
    }

    fn partition_range(
        &self,
        start: &mut IntlMathematicalValue,
        end: &mut IntlMathematicalValue,
    ) -> JsResult<Vec<super::parts::RangePart>> {
        if matches!(start, IntlMathematicalValue::NaN) || matches!(end, IntlMathematicalValue::NaN)
        {
            return Err(JsNativeError::range()
                .with_message("number range endpoints must not be NaN")
                .into());
        }

        let start = self.collect_parts(start)?.parts;
        let end = self.collect_parts(end)?.parts;
        let (approximately_sign, range_separator) =
            self.special_symbols.as_ref().map_or(("~", "–"), |data| {
                (
                    &*data.get().approximately_sign,
                    &*data.get().range_separator,
                )
            });
        Ok(RangeFormatter::new(
            range_separator,
            approximately_sign,
            self.unit_options.style(),
        )
        .format(start, end))
    }
}

impl Service for NumberFormat {
    type LangMarker = DecimalSymbolsV1;

    type Preferences = DecimalFormatterPreferences;
}

impl IntrinsicObject for NumberFormat {
    fn init(realm: &Realm) {
        let get_format = BuiltInBuilder::callable(realm, Self::get_format)
            .name(js_string!("get format"))
            .build();

        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .static_method(
                Self::supported_locales_of,
                js_string!("supportedLocalesOf"),
                1,
            )
            .property(
                JsSymbol::to_string_tag(),
                js_string!("Intl.NumberFormat"),
                Attribute::CONFIGURABLE,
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
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for NumberFormat {
    const NAME: JsString = StaticJsStrings::NUMBER_FORMAT;
}

impl BuiltInConstructor for NumberFormat {
    const CONSTRUCTOR_ARGUMENTS: usize = 0;
    const PROTOTYPE_STORAGE_SLOTS: usize = 7;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 1;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::number_format;

    /// [`Intl.NumberFormat ( [ locales [ , options ] ] )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.numberformat
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let locales = args.get_or_undefined(0);
        let options = args.get_or_undefined(1);

        // 1. If NewTarget is undefined, let newTarget be the active function object, else let newTarget be NewTarget.
        let new_target_inner = &if new_target.is_undefined() {
            context
                .active_function_object()
                .unwrap_or_else(|| {
                    context
                        .intrinsics()
                        .constructors()
                        .number_format()
                        .constructor()
                })
                .into()
        } else {
            new_target.clone()
        };

        // 2. Let numberFormat be ? OrdinaryCreateFromConstructor(newTarget, "%Intl.NumberFormat.prototype%", « [[InitializedNumberFormat]], [[Locale]], [[DataLocale]], [[NumberingSystem]], [[Style]], [[Unit]], [[UnitDisplay]], [[Currency]], [[CurrencyDisplay]], [[CurrencySign]], [[MinimumIntegerDigits]], [[MinimumFractionDigits]], [[MaximumFractionDigits]], [[MinimumSignificantDigits]], [[MaximumSignificantDigits]], [[RoundingType]], [[Notation]], [[CompactDisplay]], [[UseGrouping]], [[SignDisplay]], [[RoundingIncrement]], [[RoundingMode]], [[ComputedRoundingPriority]], [[TrailingZeroDisplay]], [[BoundFormat]] »).
        let prototype = get_prototype_from_constructor(
            new_target_inner,
            StandardConstructors::number_format,
            context,
        )?;

        let number_format = Self::new(locales, options, context)?;

        let number_format = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            prototype,
            number_format,
        );

        // 31. Return unused.

        // 4. If the implementation supports the normative optional constructor mode of 4.3 Note 1, then
        //     a. Let this be the this value.
        //     b. Return ? ChainNumberFormat(numberFormat, NewTarget, this).
        // ChainNumberFormat ( numberFormat, newTarget, this )
        // <https://tc39.es/ecma402/#sec-chainnumberformat>

        // 1. If newTarget is undefined and ? OrdinaryHasInstance(%Intl.NumberFormat%, this) is true, then
        if new_target.is_undefined() {
            let Some(this) = context.vm.native_constructor_this.clone() else {
                return Ok(number_format.into());
            };
            let Some(this_obj) = this.as_object() else {
                return Ok(number_format.into());
            };

            let constructor = context
                .intrinsics()
                .constructors()
                .number_format()
                .constructor();

            if JsValue::ordinary_has_instance(&constructor.into(), &this, context)? {
                let fallback_symbol = context
                    .intrinsics()
                    .objects()
                    .intl()
                    .borrow()
                    .data()
                    .fallback_symbol();

                // a. Perform ? DefinePropertyOrThrow(this, %Intl%.[[FallbackSymbol]], PropertyDescriptor{ [[Value]]: numberFormat, [[Writable]]: false, [[Enumerable]]: false, [[Configurable]]: false }).
                this_obj.define_property_or_throw(
                    fallback_symbol,
                    PropertyDescriptor::builder()
                        .value(number_format)
                        .writable(false)
                        .enumerable(false)
                        .configurable(false),
                    context,
                )?;
                // b. Return this.
                return Ok(this);
            }
        }

        // 2. Return numberFormat.
        Ok(number_format.into())
    }
}

impl NumberFormat {
    /// The number format that a call without a `NumberFormat` object uses. The
    /// one for no locales and no options is kept.
    pub(crate) fn for_call(
        locales: &JsValue,
        options: &JsValue,
        context: &mut Context,
    ) -> JsResult<Rc<Self>> {
        let is_default = locales.is_undefined() && options.is_undefined();
        if is_default && let Some(format) = context.intl_provider().default_number_format().get() {
            return Ok(Rc::clone(format));
        }
        let format = Rc::new(Self::new(locales, options, context)?);
        if is_default {
            return Ok(Rc::clone(
                context
                    .intl_provider()
                    .default_number_format()
                    .get_or_init(|| format),
            ));
        }
        Ok(format)
    }

    /// Creates a new instance of `NumberFormat`.
    pub(crate) fn new(
        locales: &JsValue,
        options: &JsValue,
        context: &mut Context,
    ) -> JsResult<Self> {
        // 3. Perform ? InitializeNumberFormat(numberFormat, locales, options).

        // `InitializeNumberFormat ( numberFormat, locales, options )`
        // https://tc39.es/ecma402/#sec-initializenumberformat

        // 1. Let requestedLocales be ? CanonicalizeLocaleList(locales).
        let requested_locales = canonicalize_locale_list(locales, context)?;
        // 2. Set options to ? CoerceOptionsToObject(options).
        let options = coerce_options_to_object(options, context)?;

        // 3. Let opt be a new Record.

        // 4. Let matcher be ? GetOption(options, "localeMatcher", string, « "lookup", "best fit" », "best fit").
        // 5. Set opt.[[localeMatcher]] to matcher.
        let matcher =
            get_option(&options, js_string!("localeMatcher"), context)?.unwrap_or_default();

        // 6. Let numberingSystem be ? GetOption(options, "numberingSystem", string, empty, undefined).
        // 7. If numberingSystem is not undefined, then
        //     a. If numberingSystem cannot be matched by the type Unicode locale nonterminal, throw a RangeError exception.
        // 8. Set opt.[[nu]] to numberingSystem.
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

        // 9. Let localeData be %Intl.NumberFormat%.[[LocaleData]].
        // 10. Let r be ResolveLocale(%Intl.NumberFormat%.[[AvailableLocales]], requestedLocales, opt, %Intl.NumberFormat%.[[RelevantExtensionKeys]], localeData).
        let locale = resolve_locale::<Self>(
            requested_locales,
            &mut intl_options,
            context.intl_provider(),
        )?;

        // 11. Set numberFormat.[[Locale]] to r.[[locale]].
        // 12. Set numberFormat.[[DataLocale]] to r.[[dataLocale]].
        // 13. Set numberFormat.[[NumberingSystem]] to r.[[nu]].

        // 14. Perform ? SetNumberFormatUnitOptions(numberFormat, options).
        let unit_options = UnitFormatOptions::from_options(&options, context)?;

        // Let style be numberFormat.[[Style]].
        // Let notation be ? GetOption(options, "notation", string, « "standard", "scientific", "engineering", "compact" », "standard").
        // Set numberFormat.[[Notation]] to notation.
        let notation = get_option(&options, js_string!("notation"), context)?.unwrap_or_default();

        // If style is "currency" and notation is "standard", then
        let (min_fractional, max_fractional) =
            if let UnitFormatOptions::Currency { currency, .. } = &unit_options
                && notation == NotationKind::Standard
            {
                // a. Let currency be numberFormat.[[Currency]].
                // b. Let cDigits be CurrencyDigits(currency).
                // c. Let mnfdDefault be cDigits.
                // d. Let mxfdDefault be cDigits.
                let response: icu_provider::DataResponse<CurrencyFractionsV1> = context
                    .intl_provider()
                    .load(icu_provider::DataRequest::default())
                    .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?;
                let fractions = response.payload.get();
                let currency = currency.as_tinystr().to_unvalidated();
                let digits = fractions
                    .fractions
                    .get_copied(&currency)
                    .unwrap_or(fractions.default)
                    .digits;
                // CurrencyDigits must return an integer in the inclusive range 0 to 100.
                // Treat malformed host-provided data as missing currency metadata.
                let digits = if digits <= 100 { digits } else { 2 };
                (digits, digits)
            } else {
                // Else,
                (
                    // a. Let mnfdDefault be 0.
                    0,
                    // b. If style is "percent", then
                    if unit_options.style() == Style::Percent {
                        // i. Let mxfdDefault be 0.
                        0
                    } else {
                        // c. Else,
                        //    i. Let mxfdDefault be 3.
                        3
                    },
                )
            };

        // Perform ? SetNumberFormatDigitOptions(numberFormat, options, mnfdDefault, mxfdDefault, notation).
        let digit_options = DigitFormatOptions::from_options(
            &options,
            min_fractional,
            max_fractional,
            notation,
            context,
        )?;

        // 21. Let compactDisplay be ? GetOption(options, "compactDisplay", string, « "short", "long" », "short").
        let compact_display =
            get_option(&options, js_string!("compactDisplay"), context)?.unwrap_or_default();

        // 22. Let defaultUseGrouping be "auto".
        // 23. If notation is "compact", then
        //     b. Set defaultUseGrouping to "min2".
        //     a. Set numberFormat.[[CompactDisplay]] to compactDisplay.
        let default_use_grouping = if notation == NotationKind::Compact {
            GroupingStrategy::Min2
        } else {
            GroupingStrategy::Auto
        };

        // 24. NOTE: For historical reasons, the strings "true" and "false" are accepted and replaced with the default value.
        // 25. Let useGrouping be ? GetBooleanOrStringNumberFormatOption(options, "useGrouping",
        //     « "min2", "auto", "always", "true", "false" », defaultUseGrouping).
        // 26. If useGrouping is "true" or useGrouping is "false", set useGrouping to defaultUseGrouping.
        // 27. If useGrouping is true, set useGrouping to "always".
        // 28. Set numberFormat.[[UseGrouping]] to useGrouping.
        // useGrouping requires special handling because of the "true" and "false" exceptions.
        // We could also modify the `OptionType` interface but it complicates it a lot just for
        // a single exception.
        let use_grouping = 'block: {
            // GetBooleanOrStringNumberFormatOption ( options, property, stringValues, fallback )
            // <https://tc39.es/ecma402/#sec-getbooleanorstringnumberformatoption>

            // 1. Let value be ? Get(options, property).
            let value = options.get(js_string!("useGrouping"), context)?;

            // 2. If value is undefined, return fallback.
            if value.is_undefined() {
                break 'block default_use_grouping;
            }
            // 3. If value is true, return true.
            if let Some(true) = value.as_boolean() {
                break 'block GroupingStrategy::Always;
            }

            // 4. If ToBoolean(value) is false, return false.
            if !value.to_boolean() {
                break 'block GroupingStrategy::Never;
            }

            // 5. Set value to ? ToString(value).
            // 6. If stringValues does not contain value, throw a RangeError exception.
            // 7. Return value.
            match value.to_string(context)?.to_std_string_escaped().as_str() {
                "min2" => GroupingStrategy::Min2,
                "auto" => GroupingStrategy::Auto,
                "always" => GroupingStrategy::Always,
                // special handling for historical reasons
                "true" | "false" => default_use_grouping,
                _ => {
                    return Err(JsNativeError::range()
                        .with_message(
                            "expected one of `min2`, `auto`, `always`, `true`, or `false`",
                        )
                        .into());
                }
            }
        };

        // 29. Let signDisplay be ? GetOption(options, "signDisplay", string, « "auto", "never", "always", "exceptZero", "negative" », "auto").
        // 30. Set numberFormat.[[SignDisplay]] to signDisplay.
        let sign_display =
            get_option(&options, js_string!("signDisplay"), context)?.unwrap_or(SignDisplay::Auto);

        let data_locale = icu_provider::DataLocale::from(&locale);
        let request = icu_provider::DataRequest {
            id: icu_provider::DataIdentifierBorrowed::for_locale(&data_locale),
            ..icu_provider::DataRequest::default()
        };
        let currency_name = match &unit_options {
            UnitFormatOptions::Currency {
                currency,
                display: CurrencyDisplay::Name,
                ..
            } => CurrencyNameData::try_new(context.intl_provider(), &locale, *currency).ok(),
            _ => None,
        };
        let style_data = match (unit_options.style(), currency_name) {
            (Style::Percent, _) => {
                let response: icu_provider::DataResponse<DecimalPercentV1> = context
                    .intl_provider()
                    .load(request)
                    .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?;
                StyleData::Percent(response.payload)
            }
            (Style::Currency, Some(names)) => StyleData::CurrencyName(names),
            (Style::Currency, None) => {
                let response: icu_provider::DataResponse<CurrencyEssentialsV1> = context
                    .intl_provider()
                    .load(request)
                    .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?;
                let symbol = if let UnitFormatOptions::Currency {
                    currency, display, ..
                } = &unit_options
                {
                    let uses_symbol = match display {
                        CurrencyDisplay::NarrowSymbol => true,
                        CurrencyDisplay::Symbol => !DataProvider::<BoaCurrencyNamesV1>::load(
                            context.intl_provider(),
                            request,
                        )
                        .is_ok_and(|names| names.payload.get().has_no_symbol(currency.as_str())),
                        CurrencyDisplay::Code | CurrencyDisplay::Name => false,
                    };
                    if uses_symbol {
                        let currency_type =
                            CurrencyType::try_from_str(currency.as_tinystr().as_str())
                                .map_err(|_| js_error!(TypeError: "invalid currency code"))?;
                        let width = if *display == CurrencyDisplay::NarrowSymbol {
                            CurrencySymbolsV1::NARROW
                        } else {
                            CurrencySymbolsV1::SHORT
                        };
                        let mut attribute_buffer = tinystr::TinyAsciiStr::default();
                        let attributes = CurrencySymbolsV1::make_attributes(
                            currency_type,
                            width,
                            &mut attribute_buffer,
                        );
                        let mut symbol_request = request;
                        symbol_request.id.marker_attributes = attributes;
                        match DataProvider::<CurrencySymbolsV1>::load(
                            context.intl_provider(),
                            symbol_request,
                        ) {
                            Ok(response) => Some(response.payload),
                            Err(error)
                                if matches!(
                                    error.kind,
                                    DataErrorKind::IdentifierNotFound
                                        | DataErrorKind::MarkerNotFound
                                ) =>
                            {
                                None
                            }
                            Err(error) => {
                                return Err(js_error!(TypeError: "{}", error.to_string()));
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    unreachable!("currency style requires currency options")
                };
                let accounting_patterns = if matches!(
                    unit_options,
                    UnitFormatOptions::Currency {
                        sign: CurrencySign::Accounting,
                        ..
                    }
                ) {
                    match context.intl_provider().load(request) {
                        Ok(response) => {
                            let response: icu_provider::DataResponse<
                                BoaCurrencyAccountingPatternsV1,
                            > = response;
                            Some(response.payload)
                        }
                        Err(error)
                            if matches!(
                                error.kind,
                                DataErrorKind::MarkerNotFound | DataErrorKind::IdentifierNotFound
                            ) =>
                        {
                            None
                        }
                        Err(error) => {
                            return Err(js_error!(TypeError: "{}", error.to_string()));
                        }
                    }
                } else {
                    None
                };
                StyleData::Currency {
                    essentials: response.payload,
                    symbol,
                    accounting_patterns,
                }
            }
            (Style::Unit, _) => {
                let UnitFormatOptions::Unit { unit, display } = &unit_options else {
                    unreachable!("unit style requires unit format options")
                };
                StyleData::Unit(
                    UnitData::try_new(context.intl_provider(), &locale, unit, *display)
                        .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?,
                )
            }
            (Style::Decimal, _) => StyleData::Plain,
        };

        let mut options = DecimalFormatterOptions::default();
        options.grouping_strategy = Some(use_grouping);

        let preferences = intl_options.preferences;
        let compact_preferences = {
            let mut compact: CompactDecimalFormatterPreferences = (&locale).into();
            compact.numbering_system = preferences.numbering_system;
            compact
        };

        let (formatter, numbering_system) = {
            struct RequestInspector<'a> {
                inner: &'a dyn DynamicDataProvider<BufferMarker>,
                nu: Cell<Option<Box<DataMarkerAttributes>>>,
            }
            impl DynamicDataProvider<BufferMarker> for RequestInspector<'_> {
                fn load_data(
                    &self,
                    marker: icu_provider::DataMarkerInfo,
                    req: icu_provider::DataRequest<'_>,
                ) -> Result<icu_provider::DataResponse<BufferMarker>, icu_provider::DataError>
                {
                    if marker.id == DecimalDigitsV1::INFO.id {
                        self.nu.set(Some(req.id.marker_attributes.to_owned()));
                    }
                    self.inner.load_data(marker, req)
                }
            }

            let inspector = RequestInspector {
                inner: context.intl_provider().erased_provider(),
                nu: Cell::new(None),
            };

            let formatter = match (notation, compact_display) {
                (NotationKind::Standard, _) => Formatter::Standard(
                    DecimalFormatter::try_new_with_buffer_provider(
                        &inspector,
                        preferences,
                        options,
                    )
                    .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?,
                ),
                (notation @ (NotationKind::Scientific | NotationKind::Engineering), _) => {
                    Formatter::Scientific {
                        significand: DecimalFormatter::try_new_with_buffer_provider(
                            &inspector,
                            preferences,
                            options,
                        )
                        .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?,
                        exponent: DecimalFormatter::try_new_with_buffer_provider(
                            &inspector,
                            preferences,
                            GroupingStrategy::Never.into(),
                        )
                        .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?,
                        notation,
                    }
                }
                (NotationKind::Compact, CompactDisplay::Long) => Formatter::Compact {
                    inner: CompactDecimalFormatter::try_new_long_with_buffer_provider(
                        &inspector,
                        compact_preferences,
                        options.into(),
                    )
                    .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?,
                    sign_formatter: Box::new(
                        DecimalFormatter::try_new_with_buffer_provider(
                            &inspector,
                            preferences,
                            options,
                        )
                        .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?,
                    ),
                    display: CompactDisplay::Long,
                },
                (NotationKind::Compact, CompactDisplay::Short) => Formatter::Compact {
                    inner: CompactDecimalFormatter::try_new_short_with_buffer_provider(
                        &inspector,
                        compact_preferences,
                        options.into(),
                    )
                    .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?,
                    sign_formatter: Box::new(
                        DecimalFormatter::try_new_with_buffer_provider(
                            &inspector,
                            preferences,
                            options,
                        )
                        .map_err(|err| js_error!(TypeError: "{}", err.to_string()))?,
                    ),
                    display: CompactDisplay::Short,
                },
            };

            let nu = (|| {
                let nu = inspector.nu.into_inner()?;
                let nu = Value::try_from_str(&nu).ok()?;
                NumberingSystem::try_from(nu).ok()
            })()
            .ok_or_else(|| {
                js_error!(
                    TypeError: "could not obtain resolved numbering system from Intl provider"
                )
            })?;

            (formatter, nu)
        };

        let numbering_system_attributes =
            DataMarkerAttributes::try_from_str(numbering_system.as_str())
                .expect("resolved numbering systems are valid ICU marker attributes");
        let special_symbols = load_optional_payload::<BoaNumberSpecialSymbolsV2>(
            context.intl_provider(),
            icu_provider::DataRequest {
                id: icu_provider::DataIdentifierBorrowed::for_marker_attributes_and_locale(
                    numbering_system_attributes,
                    &data_locale,
                ),
                ..icu_provider::DataRequest::default()
            },
        )?;

        Ok(NumberFormat {
            locale,
            numbering_system,
            formatter,
            style_data,
            special_symbols,
            unit_options,
            digit_options,
            use_grouping,
            sign_display,
            bound_format: None,
        })
    }

    /// [`Intl.NumberFormat.supportedLocalesOf ( locales [ , options ] )`][spec].
    ///
    /// Returns an array containing those of the provided locales that are supported in number format
    /// without having to fall back to the runtime's default locale.
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.numberformat.supportedlocalesof
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/NumberFormat/supportedLocalesOf
    fn supported_locales_of(
        _: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let locales = args.get_or_undefined(0);
        let options = args.get_or_undefined(1);

        // 1. Let availableLocales be %Intl.NumberFormat%.[[AvailableLocales]].
        // 2. Let requestedLocales be ? CanonicalizeLocaleList(locales).
        let requested_locales = canonicalize_locale_list(locales, context)?;

        // 3. Return ? FilterLocales(availableLocales, requestedLocales, options).
        filter_locales::<Self>(requested_locales, options, context).map(JsValue::from)
    }

    /// [`get Intl.NumberFormat.prototype.format`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.numberformat.prototype.format
    fn get_format(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let nf be the this value.
        // 2. If the implementation supports the normative optional constructor mode of 4.3 Note 1, then
        //     a. Set nf to ? UnwrapNumberFormat(nf).
        // 3. Perform ? RequireInternalSlot(nf, [[InitializedNumberFormat]]).
        let nf = unwrap_number_format(this, context)?;
        let nf_clone = nf.clone();
        let mut nf = nf.borrow_mut();

        let bound_format = if let Some(f) = nf.data_mut().bound_format.clone() {
            f
        } else {
            // 4. If nf.[[BoundFormat]] is undefined, then
            //     a. Let F be a new built-in function object as defined in Number Format Functions (15.5.2).
            //     b. Set F.[[NumberFormat]] to nf.
            //     c. Set nf.[[BoundFormat]] to F.
            let bound_format = FunctionObjectBuilder::new(
                context.realm(),
                // Number Format Functions
                // <https://tc39.es/ecma402/#sec-number-format-functions>
                NativeFunction::from_copy_closure_with_captures(
                    |_, args, nf, context| {
                        // 1. Let nf be F.[[NumberFormat]].
                        // 2. Assert: Type(nf) is Object and nf has an [[InitializedNumberFormat]] internal slot.

                        // 3. If value is not provided, let value be undefined.
                        let value = args.get_or_undefined(0);

                        // 4. Let x be ? ToIntlMathematicalValue(value).
                        let mut x = to_intl_mathematical_value(value, context)?;

                        // 5. Return FormatNumeric(nf, x).
                        Ok(js_string!(nf.borrow().data().format(&mut x).write_to_string()).into())
                    },
                    nf_clone,
                ),
            )
            .length(1)
            .build();

            nf.data_mut().bound_format = Some(bound_format.clone());
            bound_format
        };

        // 5. Return nf.[[BoundFormat]].
        Ok(bound_format.into())
    }

    /// [`Intl.NumberFormat.prototype.formatToParts ( value )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.numberformat.prototype.formattoparts
    fn format_to_parts(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let nf be the this value.
        // 2. Perform ? RequireInternalSlot(nf, [[InitializedNumberFormat]]).
        let nf = unwrap_number_format(this, context)?;

        // 3. If value is not provided, let value be undefined.
        // 4. Let x be ? ToIntlMathematicalValue(value).
        let mut value = to_intl_mathematical_value(args.get_or_undefined(0), context)?;

        // 5. Return FormatNumericToParts(nf, x).
        let nf = nf.borrow();
        let nf = nf.data();
        nf.collect_parts(&mut value)?.into_js_array(context)
    }

    /// [`Intl.NumberFormat.prototype.formatRange ( start, end )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.numberformat.prototype.formatrange
    fn format_range(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let nf = unwrap_number_format(this, context)?;
        let (mut start, mut end) = range_endpoints(args, context)?;
        let parts = nf.borrow().data().partition_range(&mut start, &mut end)?;
        Ok(js_string!(
            parts
                .iter()
                .map(|part| part.value.as_str())
                .collect::<String>()
        )
        .into())
    }

    /// [`Intl.NumberFormat.prototype.formatRangeToParts ( start, end )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.numberformat.prototype.formatrangetoparts
    fn format_range_to_parts(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let nf = unwrap_number_format(this, context)?;
        let (mut start, mut end) = range_endpoints(args, context)?;
        let parts = nf.borrow().data().partition_range(&mut start, &mut end)?;
        range_parts_into_js_array(parts, context)
    }

    /// [`Intl.NumberFormat.prototype.resolvedOptions ( )`][spec].
    ///
    /// Returns a new object with properties reflecting the locale and options computed during the
    /// construction of the current `Intl.NumberFormat` object.
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-intl.numberformat.prototype.resolvedoptions
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/NumberFormat/resolvedOptions
    fn resolved_options(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // This function provides access to the locale and options computed during initialization of the object.

        // 1. Let nf be the this value.
        // 2. If the implementation supports the normative optional constructor mode of 4.3 Note 1, then
        //     a. Set nf to ? UnwrapNumberFormat(nf).
        // 3. Perform ? RequireInternalSlot(nf, [[InitializedNumberFormat]]).
        let nf = unwrap_number_format(this, context)?;
        let nf = nf.borrow();
        let nf = nf.data();

        // 4. Let options be OrdinaryObjectCreate(%Object.prototype%).
        // 5. For each row of Table 12, except the header row, in table order, do
        //     a. Let p be the Property value of the current row.
        //     b. Let v be the value of nf's internal slot whose name is the Internal Slot value of the current row.
        //     c. If v is not undefined, then
        //         i. If there is a Conversion value in the current row, then
        //             1. Assert: The Conversion value of the current row is number.
        //             2. Set v to 𝔽(v).
        //         ii. Perform ! CreateDataPropertyOrThrow(options, p, v).
        let mut options = ObjectInitializer::new(context);
        options.property(
            js_string!("locale"),
            js_string!(nf.locale.to_string()),
            Attribute::all(),
        );
        options.property(
            js_string!("numberingSystem"),
            js_string!(nf.numbering_system.as_str()),
            Attribute::all(),
        );

        options.property(
            js_string!("style"),
            nf.unit_options.style().to_js_string(),
            Attribute::all(),
        );

        match &nf.unit_options {
            UnitFormatOptions::Currency {
                currency,
                display,
                sign,
            } => {
                options.property(
                    js_string!("currency"),
                    currency.to_js_string(),
                    Attribute::all(),
                );
                options.property(
                    js_string!("currencyDisplay"),
                    display.to_js_string(),
                    Attribute::all(),
                );
                options.property(
                    js_string!("currencySign"),
                    sign.to_js_string(),
                    Attribute::all(),
                );
            }
            UnitFormatOptions::Unit { unit, display } => {
                options.property(js_string!("unit"), unit.to_js_string(), Attribute::all());
                options.property(
                    js_string!("unitDisplay"),
                    display.to_js_string(),
                    Attribute::all(),
                );
            }
            UnitFormatOptions::Decimal | UnitFormatOptions::Percent => {}
        }

        options.property(
            js_string!("minimumIntegerDigits"),
            nf.digit_options.minimum_integer_digits,
            Attribute::all(),
        );

        if let Some(Extrema { minimum, maximum }) = nf.digit_options.rounding_type.fraction_digits()
        {
            options
                .property(
                    js_string!("minimumFractionDigits"),
                    minimum,
                    Attribute::all(),
                )
                .property(
                    js_string!("maximumFractionDigits"),
                    maximum,
                    Attribute::all(),
                );
        }

        if let Some(Extrema { minimum, maximum }) =
            nf.digit_options.rounding_type.significant_digits()
        {
            options
                .property(
                    js_string!("minimumSignificantDigits"),
                    minimum,
                    Attribute::all(),
                )
                .property(
                    js_string!("maximumSignificantDigits"),
                    maximum,
                    Attribute::all(),
                );
        }

        let use_grouping = match nf.use_grouping {
            GroupingStrategy::Auto => js_string!("auto").into(),
            GroupingStrategy::Never => JsValue::from(false),
            GroupingStrategy::Always => js_string!("always").into(),
            GroupingStrategy::Min2 => js_string!("min2").into(),
            _ => {
                return Err(JsNativeError::typ()
                    .with_message("unsupported useGrouping value")
                    .into());
            }
        };

        options.property(js_string!("useGrouping"), use_grouping, Attribute::all());

        let (notation, compact_display) = match &nf.formatter {
            Formatter::Standard(_) => (NotationKind::Standard, None),
            Formatter::Scientific { notation, .. } => (*notation, None),
            Formatter::Compact { display, .. } => (NotationKind::Compact, Some(*display)),
        };

        options.property(
            js_string!("notation"),
            notation.to_js_string(),
            Attribute::all(),
        );

        if let Some(display) = compact_display {
            options.property(
                js_string!("compactDisplay"),
                display.to_js_string(),
                Attribute::all(),
            );
        }

        let sign_display = match nf.sign_display {
            SignDisplay::Auto => js_string!("auto"),
            SignDisplay::Never => js_string!("never"),
            SignDisplay::Always => js_string!("always"),
            SignDisplay::ExceptZero => js_string!("exceptZero"),
            SignDisplay::Negative => js_string!("negative"),
            _ => {
                return Err(JsNativeError::typ()
                    .with_message("unsupported signDisplay value")
                    .into());
            }
        };

        options
            .property(js_string!("signDisplay"), sign_display, Attribute::all())
            .property(
                js_string!("roundingIncrement"),
                nf.digit_options.rounding_increment.to_u16(),
                Attribute::all(),
            )
            .property(
                js_string!("roundingMode"),
                rounding_mode_to_js_string(nf.digit_options.rounding_mode),
                Attribute::all(),
            )
            .property(
                js_string!("roundingPriority"),
                nf.digit_options.rounding_priority.to_js_string(),
                Attribute::all(),
            )
            .property(
                js_string!("trailingZeroDisplay"),
                nf.digit_options.trailing_zero_display.to_js_string(),
                Attribute::all(),
            );

        // 6. Return options.
        Ok(options.build().into())
    }
}

fn load_optional_payload<M: DataMarker>(
    provider: &impl DataProvider<M>,
    mut request: icu_provider::DataRequest<'_>,
) -> JsResult<Option<DataPayload<M>>> {
    // Identifier misses are the expected fallback path for supplemental data,
    // so they must not produce provider warnings.
    request.metadata.silent = true;
    match provider.load(request) {
        Ok(response) => Ok(Some(response.payload)),
        Err(error)
            if matches!(
                error.kind,
                DataErrorKind::MarkerNotFound | DataErrorKind::IdentifierNotFound
            ) =>
        {
            Ok(None)
        }
        Err(error) => Err(js_error!(TypeError: "{}", error.to_string())),
    }
}

pub(super) fn range_endpoints(
    args: &[JsValue],
    context: &mut Context,
) -> JsResult<(IntlMathematicalValue, IntlMathematicalValue)> {
    let start = args.get_or_undefined(0);
    let end = args.get_or_undefined(1);
    if start.is_undefined() || end.is_undefined() {
        return Err(JsNativeError::typ()
            .with_message("number range endpoints must not be undefined")
            .into());
    }

    let start = to_intl_mathematical_value(start, context)?;
    let end = to_intl_mathematical_value(end, context)?;
    Ok((start, end))
}

/// Abstract operation [`UnwrapNumberFormat ( nf )`][spec].
///
/// This also checks that the returned object is a `NumberFormat`, which skips the
/// call to `RequireInternalSlot`.
///
/// [spec]: https://tc39.es/ecma402/#sec-unwrapnumberformat
fn unwrap_number_format(nf: &JsValue, context: &mut Context) -> JsResult<JsObject<NumberFormat>> {
    // 1. If Type(nf) is not Object, throw a TypeError exception.
    let nf_o = nf.as_object().ok_or_else(|| {
        JsNativeError::typ().with_message("value was not an `Intl.NumberFormat` object")
    })?;

    if let Ok(nf) = nf_o.clone().downcast::<NumberFormat>() {
        // 3. Return nf.
        return Ok(nf);
    }

    // 2. If nf does not have an [[InitializedNumberFormat]] internal slot and ? OrdinaryHasInstance(%Intl.NumberFormat%, nf)
    //    is true, then
    let constructor = context
        .intrinsics()
        .constructors()
        .number_format()
        .constructor();
    if JsValue::ordinary_has_instance(&constructor.into(), nf, context)? {
        let fallback_symbol = context
            .intrinsics()
            .objects()
            .intl()
            .borrow()
            .data()
            .fallback_symbol();

        //    a. Return ? Get(nf, %Intl%.[[FallbackSymbol]]).
        if let Some(nf) = nf_o
            .get(fallback_symbol, context)?
            .as_object()
            .and_then(|o| o.downcast::<NumberFormat>().ok())
        {
            return Ok(nf);
        }
    }

    Err(JsNativeError::typ()
        .with_message("object was not an `Intl.NumberFormat` object")
        .into())
}

/// Abstract operation [`ToIntlMathematicalValue ( value )`][spec].
///
/// [spec]: https://tc39.es/ecma402/#sec-tointlmathematicalvalue
pub(crate) fn to_intl_mathematical_value(
    value: &JsValue,
    context: &mut Context,
) -> JsResult<IntlMathematicalValue> {
    // 1. Let primValue be ? ToPrimitive(value, number).
    let prim_value = value.to_primitive(context, PreferredType::Number)?;

    match prim_value.variant() {
        // 2. If Type(primValue) is BigInt, return ℝ(primValue).
        JsVariant::BigInt(bi) => Decimal::try_from_str(&bi.to_string())
            .map(IntlMathematicalValue::Finite)
            .map_err(|err| JsNativeError::range().with_message(err.to_string()).into()),
        // 3. If Type(primValue) is String, then
        //     a. Let str be primValue.
        JsVariant::String(s) => {
            // 5. Let text be StringToCodePoints(str).
            // 6. Let literal be ParseText(text, StringNumericLiteral).
            // 7. If literal is a List of errors, return not-a-number.
            // 8. Let intlMV be the StringIntlMV of literal.
            // 9. If intlMV is a mathematical value, then
            //     a. Let rounded be RoundMVResult(abs(intlMV)).
            //     b. If rounded is +∞𝔽 and intlMV < 0, return negative-infinity.
            //     c. If rounded is +∞𝔽, return positive-infinity.
            //     d. If rounded is +0𝔽 and intlMV < 0, return negative-zero.
            //     e. If rounded is +0𝔽, return 0.
            Ok(js_string_to_intl_mathematical_value(&s))
        }
        // 4. Else,
        _ => {
            // a. Let x be ? ToNumber(primValue).
            // b. If x is -0𝔽, return negative-zero.
            // c. Let str be Number::toString(x, 10).
            let x = prim_value.to_number(context)?;

            IntlMathematicalValue::try_from_f64(x)
                .map_err(|err| JsNativeError::range().with_message(err.to_string()).into())
        }
    }
}

/// The string branch of [`ToIntlMathematicalValue`][spec].
///
/// [spec]: https://tc39.es/ecma402/#sec-tointlmathematicalvalue
pub(crate) fn js_string_to_intl_mathematical_value(string: &JsString) -> IntlMathematicalValue {
    // 1. Let text be ! StringToCodePoints(str).
    // 2. Let literal be ParseText(text, StringNumericLiteral).
    let Ok(string) = string.trim().to_std_string() else {
        // 3. If literal is a List of errors, return NaN.
        return IntlMathematicalValue::NaN;
    };
    match string.as_str() {
        "" => return IntlMathematicalValue::Finite(Decimal::from(0)),
        "-Infinity" => return IntlMathematicalValue::Infinity { negative: true },
        "Infinity" | "+Infinity" => {
            return IntlMathematicalValue::Infinity { negative: false };
        }
        _ => {}
    }

    let mut s = string.bytes();
    let base = match (s.next(), s.next()) {
        (Some(b'0'), Some(b'b' | b'B')) => Some(2),
        (Some(b'0'), Some(b'o' | b'O')) => Some(8),
        (Some(b'0'), Some(b'x' | b'X')) => Some(16),
        _ => None,
    };

    // Parse numbers that begin with `0b`, `0o` and `0x`.
    let s = if let Some(base) = base {
        let string = &string[2..];
        if string.is_empty() || !string.bytes().all(|digit| char::from(digit).is_digit(base)) {
            return IntlMathematicalValue::NaN;
        }
        let Ok(int) = BigInt::from_str_radix(string, base) else {
            return IntlMathematicalValue::NaN;
        };

        int.to_string()
    } else {
        string
    };

    // RoundMVResult is used only to detect the finite Number bounds. Keep
    // the original decimal for a nonzero finite result, including digits
    // that cannot be represented by a Number.
    let Ok(rounded) = s.parse::<f64>() else {
        return IntlMathematicalValue::NaN;
    };
    if rounded.is_nan() {
        return IntlMathematicalValue::NaN;
    }
    if rounded.is_infinite() {
        // The only valid infinity spellings returned above. An overflowing
        // decimal literal contains digits; aliases like `inf` do not.
        return if s.bytes().any(|byte| byte.is_ascii_digit()) {
            IntlMathematicalValue::Infinity {
                negative: rounded.is_sign_negative(),
            }
        } else {
            IntlMathematicalValue::NaN
        };
    }
    if rounded == 0.0 {
        let sign = if rounded.is_sign_negative() {
            Sign::Negative
        } else {
            Sign::None
        };
        return IntlMathematicalValue::Finite(Decimal::from(0).with_sign(sign));
    }

    let exact = Decimal::try_from_str(&s).or_else(|error| {
        // The fixed-decimal parser does not admit a trailing decimal point
        // or a leading plus sign in an exponent. The Number parser has
        // already validated the grammar, so normalize those spellings.
        if let Some((mantissa, exponent)) = s.split_once(['e', 'E']) {
            let mantissa = mantissa.strip_suffix('.').unwrap_or(mantissa);
            let exponent = exponent.strip_prefix('+').unwrap_or(exponent);
            Decimal::try_from_str(&format!("{mantissa}e{exponent}"))
        } else if let Some(integer) = s.strip_suffix('.') {
            Decimal::try_from_str(integer)
        } else {
            Err(error)
        }
    });
    exact.map_or(IntlMathematicalValue::NaN, IntlMathematicalValue::Finite)
}
