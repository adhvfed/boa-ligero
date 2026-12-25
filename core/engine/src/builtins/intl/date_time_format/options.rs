//! Intl.DateTimeFormat options module

use crate::{
    Context, JsNativeError, JsObject, JsResult, JsValue,
    builtins::{
        intl::{
            ServicePreferences, date_time_format::FormatType, locale::validate_extension_attribute,
            options::get_number_option,
        },
        options::{OptionType, get_option},
    },
    context::icu::IntlProvider,
    js_error, js_string,
};
use icu_calendar::cal::{
    Buddhist, ChineseTraditional, Coptic, Ethiopian, Gregorian, Hebrew, Hijri, Indian, Japanese,
    KoreanTraditional, Persian, Roc, hijri,
};
use icu_datetime::{
    DateTimeFormatterPreferences,
    fieldsets::builder::{DateFields, ZoneStyle},
    options::{Alignment, Length, SubsecondDigits as IcuSubsecondDigits, TimePrecision, YearStyle},
    preferences::{CalendarAlgorithm, HijriCalendarAlgorithm, HourCycle as IcuHourCycle},
    scaffold::CldrCalendar,
};

use icu_decimal::provider::DecimalDigitsV1;
use icu_locale::extensions::unicode::Value;
use icu_provider::{
    DataMarker, DataMarkerAttributes, DryDataProvider,
    prelude::icu_locale_core::{
        LanguageIdentifier, extensions::unicode, preferences::LocalePreferences,
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HourCycle {
    H11,
    H12,
    H23,
    H24,
}

impl OptionType for HourCycle {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "h11" => Ok(Self::H11),
            "h12" => Ok(Self::H12),
            "h23" => Ok(Self::H23),
            "h24" => Ok(Self::H24),
            _ => Err(js_error!(RangeError: "unknown hourCycle option")),
        }
    }
}

impl HourCycle {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::H11 => "h11",
            Self::H12 => "h12",
            Self::H23 => "h23",
            Self::H24 => "h24",
        }
    }

    /// The letter that stands for the hour in a CLDR pattern.
    pub(super) const fn letter(self) -> char {
        match self {
            Self::H11 => 'K',
            Self::H12 => 'h',
            // ICU4X has no `k`. The caller turns the hour 0 into 24.
            Self::H23 | Self::H24 => 'H',
        }
    }

    pub(super) const fn is_hour12(self) -> bool {
        matches!(self, Self::H11 | Self::H12)
    }

    pub(super) const fn to_icu(self) -> IcuHourCycle {
        match self {
            Self::H11 => IcuHourCycle::H11,
            Self::H12 => IcuHourCycle::H12,
            Self::H23 | Self::H24 => IcuHourCycle::H23,
        }
    }
}

pub(super) enum FormatMatcher {
    Basic,
    BestFit,
}

impl OptionType for FormatMatcher {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "basic" => Ok(Self::Basic),
            "best fit" => Ok(Self::BestFit),
            _ => Err(js_error!(RangeError: "unknown formatMatcher option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DateStyle {
    Full,
    Long,
    Medium,
    Short,
}

impl DateStyle {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Long => "long",
            Self::Medium => "medium",
            Self::Short => "short",
        }
    }
}

impl OptionType for DateStyle {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "full" => Ok(Self::Full),
            "long" => Ok(Self::Long),
            "medium" => Ok(Self::Medium),
            "short" => Ok(Self::Short),
            _ => Err(js_error!(RangeError: "unknown dateStyle option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TimeStyle {
    Full,
    Long,
    Medium,
    Short,
}

impl TimeStyle {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Long => "long",
            Self::Medium => "medium",
            Self::Short => "short",
        }
    }
}

impl OptionType for TimeStyle {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "full" => Ok(Self::Full),
            "long" => Ok(Self::Long),
            "medium" => Ok(Self::Medium),
            "short" => Ok(Self::Short),
            _ => Err(js_error!(RangeError: "unknown timeStyle option")),
        }
    }
}

impl OptionType for CalendarAlgorithm {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        let s = value.to_string(context)?.to_std_string_escaped();
        Value::try_from_str(&s)
            .ok()
            .and_then(|v| CalendarAlgorithm::try_from(&v).ok())
            .ok_or_else(|| {
                JsNativeError::range()
                    .with_message(format!("provided calendar `{s}` is invalid"))
                    .into()
            })
    }
}

// TODO: track https://github.com/unicode-org/icu4x/issues/6597 and
// https://github.com/tc39/ecma402/issues/1002 for resolution on
// `HourCycle::H24`.
impl OptionType for IcuHourCycle {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_str() {
            "h11" => Ok(IcuHourCycle::H11),
            "h12" => Ok(IcuHourCycle::H12),
            "h23" => Ok(IcuHourCycle::H23),
            _ => Err(js_error!(RangeError: "provided hour cycle was not `h11`, `h12` or `h23`")),
        }
    }
}

// ==== Formatting options ====
//
// This section includes formatting options that act as an intermediary between
// user space and ICU4X's datetimeformat composite fields.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct FormatOptions {
    pub(super) week_day: Option<WeekDay>, // e -> Maps to DateField
    pub(super) era: Option<Era>,          // G -> Maps to YearStyle
    pub(super) year: Option<Year>,        // Y -> Maps to DateField
    pub(super) month: Option<Month>,      // M -> Maps to DateField
    pub(super) day: Option<Day>,          // D -> Maps to DateField
    pub(super) day_period: Option<DayPeriod>, // B -> Flexible day period
    pub(super) hour: Option<Hour>,        // Maps to TimePrecision
    pub(super) minute: Option<Minute>,    // Maps to TimePrecision
    pub(super) second: Option<Second>,    // Maps to TimePrecision
    pub(super) fractional_second_digits: Option<SubsecondDigits>, // Maps to TimePrecision
    pub(super) time_zone_name: Option<TimeZoneName>, // Maps to ZoneStyle
}

impl FormatOptions {
    pub(super) fn try_init(options: &JsObject, context: &mut Context) -> JsResult<Self> {
        // Below is adapted and inlined from Step 24 of `CreateDateTimeFormat`
        let week_day = get_option::<WeekDay>(options, js_string!("weekday"), context)?;
        let era = get_option::<Era>(options, js_string!("era"), context)?;
        let year = get_option::<Year>(options, js_string!("year"), context)?;
        let month = get_option::<Month>(options, js_string!("month"), context)?;
        let day = get_option::<Day>(options, js_string!("day"), context)?;
        let day_period = get_option::<DayPeriod>(options, js_string!("dayPeriod"), context)?;
        let hour = get_option::<Hour>(options, js_string!("hour"), context)?;
        let minute = get_option::<Minute>(options, js_string!("minute"), context)?;
        let second = get_option::<Second>(options, js_string!("second"), context)?;
        let fractional_second_digits =
            get_number_option(options, js_string!("fractionalSecondDigits"), 1, 3, context)?
                .map(SubsecondDigits::from_i32);
        let time_zone_name =
            get_option::<TimeZoneName>(options, js_string!("timeZoneName"), context)?;

        Ok(Self {
            week_day,
            era,
            year,
            month,
            day,
            day_period,
            hour,
            minute,
            second,
            fractional_second_digits,
            time_zone_name,
        })
    }

    pub(super) const fn has_hour(&self) -> bool {
        self.hour.is_some()
    }

    /// Visits the resolved component options in the property order required by ECMA-402.
    pub(super) fn for_each_resolved_option(&self, mut visitor: impl FnMut(&'static str, JsValue)) {
        macro_rules! visit_string_option {
            ($field:ident, $name:literal) => {
                if let Some(value) = self.$field {
                    visitor($name, js_string!(value.as_str()).into());
                }
            };
        }

        visit_string_option!(week_day, "weekday");
        visit_string_option!(era, "era");
        visit_string_option!(year, "year");
        visit_string_option!(month, "month");
        visit_string_option!(day, "day");
        visit_string_option!(day_period, "dayPeriod");
        visit_string_option!(hour, "hour");
        visit_string_option!(minute, "minute");
        visit_string_option!(second, "second");
        if let Some(value) = self.fractional_second_digits {
            visitor("fractionalSecondDigits", value.digits().into());
        }
        visit_string_option!(time_zone_name, "timeZoneName");
    }

    pub(super) fn set_date_defaults(&mut self) {
        self.year = Some(Year::Numeric);
        self.month = Some(Month::Numeric);
        self.day = Some(Day::Numeric);
    }

    pub(super) fn set_time_defaults(&mut self) {
        self.hour = Some(Hour::Numeric);
        self.minute = Some(Minute::Numeric);
        self.second = Some(Second::Numeric);
    }

    pub(super) fn has_explicit_format_components(&self) -> bool {
        match self {
            Self {
                week_day: None,
                era: None,
                year: None,
                month: None,
                day: None,
                day_period: None,
                hour: None,
                minute: None,
                second: None,
                fractional_second_digits: None,
                time_zone_name: None,
                ..
            } => false,
            // If any of the format fields is Some(_), return true
            _ => true,
        }
    }

    pub(super) fn check_dtf_type(&self, required: FormatType) -> bool {
        // a. Let needDefaults be true.
        // b. If required is date or any, then
        // i. For each property name prop of « "weekday", "year", "month", "day" », do
        // 1. Let value be formatOptions.[[<prop>]].
        // 2. If value is not undefined, set needDefaults to false.
        // c. If required is time or any, then
        // i. For each property name prop of « "dayPeriod", "hour", "minute", "second", "fractionalSecondDigits" », do
        // 1. Let value be formatOptions.[[<prop>]].
        // 2. If value is not undefined, set needDefaults to false.
        if required != FormatType::Time && self.has_date_defaults() {
            return false;
        }
        if required != FormatType::Date && self.has_time_defaults() {
            return false;
        }
        true
    }

    pub(super) fn has_date_defaults(&self) -> bool {
        self.week_day.is_some() || self.year.is_some() || self.month.is_some() || self.day.is_some()
    }

    pub(super) fn has_time_defaults(&self) -> bool {
        self.day_period.is_some()
            || self.hour.is_some()
            || self.minute.is_some()
            || self.second.is_some()
            || self.fractional_second_digits.is_some()
    }

    pub(super) fn to_length(&self) -> Option<Length> {
        match (self.month, self.week_day, self.day_period, self.era) {
            (Some(month), _, _, _) => Some(month.to_length()),
            (None, Some(week_day), _, _) => Some(week_day.to_length()),
            (None, None, Some(day_period), _) => Some(day_period.to_length()),
            (None, None, None, Some(era)) => Some(era.to_length()),
            (None, None, None, None) => None,
        }
    }

    /// Keep numeric years complete even when the locale uses a short date pattern,
    /// and show eras whenever requested alongside a year.
    pub(super) fn to_year_style(&self) -> Option<YearStyle> {
        if self.year.is_some() && self.era.is_some() {
            return Some(YearStyle::WithEra);
        }
        match self.year {
            Some(Year::Numeric) if matches!(self.to_length(), Some(Length::Short) | None) => {
                Some(YearStyle::Full)
            }
            Some(Year::Numeric | Year::TwoDigit) => Some(YearStyle::Auto),
            None => None,
        }
    }

    /// The CLDR skeleton of these options, with `hour_letter` for the hour.
    pub(super) fn to_skeleton(&self, hour_letter: char) -> String {
        let fields = [
            self.week_day.map_or(("", 0), |weekday| match weekday {
                WeekDay::Narrow => ("E", 5),
                WeekDay::Short => ("E", 3),
                WeekDay::Long => ("E", 4),
            }),
            self.era.map_or(("", 0), |era| match era {
                Era::Narrow => ("G", 5),
                Era::Short => ("G", 3),
                Era::Long => ("G", 4),
            }),
            self.year.map_or(("", 0), |year| match year {
                Year::TwoDigit => ("y", 2),
                Year::Numeric => ("y", 1),
            }),
            self.month.map_or(("", 0), |month| match month {
                Month::TwoDigit => ("M", 2),
                Month::Numeric => ("M", 1),
                Month::Narrow => ("M", 5),
                Month::Short => ("M", 3),
                Month::Long => ("M", 4),
            }),
            self.day.map_or(("", 0), |day| match day {
                Day::TwoDigit => ("d", 2),
                Day::Numeric => ("d", 1),
            }),
            self.day_period
                .map_or(("", 0), |day_period| match day_period {
                    DayPeriod::Narrow => ("B", 5),
                    DayPeriod::Short => ("B", 1),
                    DayPeriod::Long => ("B", 4),
                }),
            self.minute.map_or(("", 0), |minute| match minute {
                Minute::TwoDigit => ("m", 2),
                Minute::Numeric => ("m", 1),
            }),
            self.second.map_or(("", 0), |second| match second {
                Second::TwoDigit => ("s", 2),
                Second::Numeric => ("s", 1),
            }),
            self.fractional_second_digits
                .map_or(("", 0), |digits| ("S", usize::from(digits.digits()))),
            self.time_zone_name.map_or(("", 0), |name| match name {
                TimeZoneName::Short => ("z", 1),
                TimeZoneName::Long => ("z", 4),
                TimeZoneName::ShortOffset => ("O", 1),
                TimeZoneName::LongOffset => ("O", 4),
                TimeZoneName::ShortGeneric => ("v", 1),
                TimeZoneName::LongGeneric => ("v", 4),
            }),
        ];
        let mut skeleton: String = fields
            .iter()
            .map(|(letter, length)| letter.repeat(*length))
            .collect();
        if let Some(hour) = self.hour {
            skeleton.push(hour_letter);
            if hour == Hour::TwoDigit {
                skeleton.push(hour_letter);
            }
        }
        skeleton
    }

    /// Request column alignment (zero-padding) when a numeric field is explicitly `2-digit`.
    pub(super) fn to_alignment(&self) -> Option<Alignment> {
        let wants_two_digit = matches!(self.month, Some(Month::TwoDigit))
            || matches!(self.day, Some(Day::TwoDigit))
            || matches!(self.hour, Some(Hour::TwoDigit))
            || matches!(self.minute, Some(Minute::TwoDigit))
            || matches!(self.second, Some(Second::TwoDigit));
        if !wants_two_digit {
            return None;
        }
        let has_alignable_date = matches!(
            self.to_date_fields(),
            Some(
                DateFields::D
                    | DateFields::MD
                    | DateFields::YMD
                    | DateFields::DE
                    | DateFields::MDE
                    | DateFields::YMDE
                    | DateFields::YM
            )
        );
        if has_alignable_date || self.to_time_fields().is_some() {
            Some(Alignment::Column)
        } else {
            None
        }
    }

    /// Convert the current `FormatOptions` to a [`DateFields`].
    pub(super) fn to_date_fields(&self) -> Option<DateFields> {
        match (self.year, self.month, self.day, self.week_day) {
            (Some(_y), _m, _d, Some(_e)) => Some(DateFields::YMDE),
            (Some(_y), _m, Some(_d), None) => Some(DateFields::YMD),
            (Some(_y), Some(_m), None, None) => Some(DateFields::YM),
            (Some(_y), None, None, None) => Some(DateFields::Y),
            (None, Some(_m), _d, Some(_e)) => Some(DateFields::MDE),
            (None, Some(_m), Some(_d), None) => Some(DateFields::MD),
            (None, Some(_m), None, None) => Some(DateFields::M),
            (None, None, Some(_d), Some(_e)) => Some(DateFields::DE),
            (None, None, Some(_d), None) => Some(DateFields::D),
            (None, None, None, Some(_e)) => Some(DateFields::E),
            (None, None, None, None) => None,
        }
    }

    /// Convert the current `FormatOptions` to a [`TimePrecision`].
    pub(super) fn to_time_fields(&self) -> Option<TimePrecision> {
        match (
            self.hour,
            self.minute,
            self.second,
            self.fractional_second_digits,
        ) {
            (_h, _m, _s, Some(digits)) => Some(TimePrecision::Subsecond(digits.into())),
            (_h, _m, Some(_s), None) => Some(TimePrecision::Second),
            (_h, Some(_m), None, None) => Some(TimePrecision::Minute),
            (Some(_h), None, None, None) => Some(TimePrecision::Hour),
            (None, None, None, None) => None,
        }
    }

    /// Convert the current `FormatOptions` to a [`ZoneStyle`].
    pub(super) fn shows_time_zone_name(&self) -> bool {
        self.time_zone_name.is_some()
    }

    pub(super) fn to_zone_style(&self) -> Option<ZoneStyle> {
        self.time_zone_name.map(TimeZoneName::to_zone_style)
    }
}

// ==== Format Options ====

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeekDay {
    Narrow,
    Short,
    Long,
}

impl OptionType for WeekDay {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "narrow" => Ok(Self::Narrow),
            "short" => Ok(Self::Short),
            "long" => Ok(Self::Long),
            _ => Err(js_error!(RangeError: "unknown weekDay option")),
        }
    }
}

impl WeekDay {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Narrow => "narrow",
            Self::Short => "short",
            Self::Long => "long",
        }
    }

    pub(crate) fn to_length(self) -> Length {
        match self {
            Self::Long => Length::Long,
            Self::Short => Length::Medium,
            Self::Narrow => Length::Short,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Era {
    Narrow,
    Short,
    Long,
}

impl Era {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Narrow => "narrow",
            Self::Short => "short",
            Self::Long => "long",
        }
    }

    pub(crate) fn to_length(self) -> Length {
        match self {
            Self::Long => Length::Long,
            Self::Short => Length::Medium,
            Self::Narrow => Length::Short,
        }
    }
}

impl OptionType for Era {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "narrow" => Ok(Self::Narrow),
            "short" => Ok(Self::Short),
            "long" => Ok(Self::Long),
            _ => Err(js_error!(RangeError: "unknown era option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Year {
    TwoDigit,
    Numeric,
}

impl Year {
    const fn as_str(self) -> &'static str {
        match self {
            Self::TwoDigit => "2-digit",
            Self::Numeric => "numeric",
        }
    }
}

impl OptionType for Year {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "2-digit" => Ok(Self::TwoDigit),
            "numeric" => Ok(Self::Numeric),
            _ => Err(js_error!(RangeError: "unknown year option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Month {
    TwoDigit,
    Numeric,
    Narrow,
    Short,
    Long,
}

impl Month {
    const fn as_str(self) -> &'static str {
        match self {
            Self::TwoDigit => "2-digit",
            Self::Numeric => "numeric",
            Self::Narrow => "narrow",
            Self::Short => "short",
            Self::Long => "long",
        }
    }

    pub(crate) fn to_length(self) -> Length {
        // NOTE (nekevss): after a brief glance, narrow does not appear to be
        // currently supported by ICU4X ... TBD
        match self {
            Self::Long => Length::Long,
            Self::Short => Length::Medium,
            _ => Length::Short,
        }
    }
}

impl OptionType for Month {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "2-digit" => Ok(Self::TwoDigit),
            "numeric" => Ok(Self::Numeric),
            "narrow" => Ok(Self::Narrow),
            "short" => Ok(Self::Short),
            "long" => Ok(Self::Long),
            _ => Err(js_error!(RangeError: "unknown month option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Day {
    TwoDigit,
    Numeric,
}

impl Day {
    const fn as_str(self) -> &'static str {
        match self {
            Self::TwoDigit => "2-digit",
            Self::Numeric => "numeric",
        }
    }
}

impl OptionType for Day {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "2-digit" => Ok(Self::TwoDigit),
            "numeric" => Ok(Self::Numeric),
            _ => Err(js_error!(RangeError: "unknown day option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DayPeriod {
    Narrow,
    Short,
    Long,
}

impl DayPeriod {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Narrow => "narrow",
            Self::Short => "short",
            Self::Long => "long",
        }
    }

    pub(crate) fn to_length(self) -> Length {
        match self {
            Self::Long => Length::Long,
            Self::Short => Length::Medium,
            Self::Narrow => Length::Short,
        }
    }

    pub(super) fn to_name_length(self) -> icu_datetime::pattern::DayPeriodNameLength {
        match self {
            Self::Long => icu_datetime::pattern::DayPeriodNameLength::Wide,
            Self::Short => icu_datetime::pattern::DayPeriodNameLength::Abbreviated,
            Self::Narrow => icu_datetime::pattern::DayPeriodNameLength::Narrow,
        }
    }

    pub(super) const fn flexible_pattern(self) -> &'static str {
        match self {
            Self::Long => "BBBB",
            Self::Short => "B",
            Self::Narrow => "BBBBB",
        }
    }
}

impl OptionType for DayPeriod {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "narrow" => Ok(Self::Narrow),
            "short" => Ok(Self::Short),
            "long" => Ok(Self::Long),
            _ => Err(js_error!(RangeError: "unknown dayPeriod option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Hour {
    TwoDigit,
    Numeric,
}

impl Hour {
    const fn as_str(self) -> &'static str {
        match self {
            Self::TwoDigit => "2-digit",
            Self::Numeric => "numeric",
        }
    }
}

impl OptionType for Hour {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "2-digit" => Ok(Self::TwoDigit),
            "numeric" => Ok(Self::Numeric),
            _ => Err(js_error!(RangeError: "unknown hour option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Minute {
    TwoDigit,
    Numeric,
}

impl Minute {
    const fn as_str(self) -> &'static str {
        match self {
            Self::TwoDigit => "2-digit",
            Self::Numeric => "numeric",
        }
    }
}

impl OptionType for Minute {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "2-digit" => Ok(Self::TwoDigit),
            "numeric" => Ok(Self::Numeric),
            _ => Err(js_error!(RangeError: "unknown minute option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Second {
    TwoDigit,
    Numeric,
}

impl Second {
    const fn as_str(self) -> &'static str {
        match self {
            Self::TwoDigit => "2-digit",
            Self::Numeric => "numeric",
        }
    }
}

impl OptionType for Second {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "2-digit" => Ok(Self::TwoDigit),
            "numeric" => Ok(Self::Numeric),
            _ => Err(js_error!(RangeError: "unknown second option")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubsecondDigits {
    S1,
    S2,
    S3,
}

impl SubsecondDigits {
    fn from_i32(i: i32) -> SubsecondDigits {
        match i {
            1 => SubsecondDigits::S1,
            2 => SubsecondDigits::S2,
            3 => SubsecondDigits::S3,
            _ => unreachable!("subSecondDigits must be previously constrained."),
        }
    }

    pub(super) fn digits(self) -> u8 {
        match self {
            SubsecondDigits::S1 => 1,
            SubsecondDigits::S2 => 2,
            SubsecondDigits::S3 => 3,
        }
    }
}

impl From<SubsecondDigits> for IcuSubsecondDigits {
    fn from(value: SubsecondDigits) -> Self {
        match value {
            SubsecondDigits::S1 => IcuSubsecondDigits::S1,
            SubsecondDigits::S2 => IcuSubsecondDigits::S2,
            SubsecondDigits::S3 => IcuSubsecondDigits::S3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimeZoneName {
    Short,
    Long,
    ShortOffset,
    LongOffset,
    ShortGeneric,
    LongGeneric,
}

impl OptionType for TimeZoneName {
    fn from_value(value: JsValue, context: &mut Context) -> JsResult<Self> {
        match value.to_string(context)?.to_std_string_escaped().as_ref() {
            "short" => Ok(Self::Short),
            "long" => Ok(Self::Long),
            "shortOffset" => Ok(Self::ShortOffset),
            "longOffset" => Ok(Self::LongOffset),
            "shortGeneric" => Ok(Self::ShortGeneric),
            "longGeneric" => Ok(Self::LongGeneric),
            _ => Err(js_error!(RangeError: "unknown timeZoneName option")),
        }
    }
}

impl TimeZoneName {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Short => "short",
            Self::Long => "long",
            Self::ShortOffset => "shortOffset",
            Self::LongOffset => "longOffset",
            Self::ShortGeneric => "shortGeneric",
            Self::LongGeneric => "longGeneric",
        }
    }

    fn to_zone_style(self) -> ZoneStyle {
        match self {
            TimeZoneName::LongGeneric => ZoneStyle::GenericLong,
            TimeZoneName::ShortGeneric => ZoneStyle::GenericShort,
            TimeZoneName::LongOffset => ZoneStyle::LocalizedOffsetLong,
            TimeZoneName::ShortOffset => ZoneStyle::LocalizedOffsetShort,
            TimeZoneName::Long => ZoneStyle::SpecificLong,
            TimeZoneName::Short => ZoneStyle::SpecificShort,
        }
    }
}

/// Service preferences wrapper for `Intl.DateTimeFormat` that preserves `h24`
/// (which ICU4X's `HourCycle` does not yet represent) and `hour12` override semantics.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DtfServicePreferences {
    pub(super) inner: DateTimeFormatterPreferences,
    pub(super) hour_cycle: Option<HourCycle>,
    pub(super) ignore_locale_hc: bool,
}

impl From<&icu_locale::Locale> for DtfServicePreferences {
    fn from(locale: &icu_locale::Locale) -> Self {
        let inner = DateTimeFormatterPreferences::from(locale);
        let hour_cycle = locale
            .extensions
            .unicode
            .keywords
            .get(&unicode::key!("hc"))
            .and_then(|val| match val.to_string().as_str() {
                "h11" => Some(HourCycle::H11),
                "h12" => Some(HourCycle::H12),
                "h23" => Some(HourCycle::H23),
                "h24" => Some(HourCycle::H24),
                _ => None,
            });
        Self {
            inner,
            hour_cycle,
            ignore_locale_hc: false,
        }
    }
}

// The below handles the [[RelevantExtensionKeys]] of DateTimeFormatters
// internal slots.
//
// See https://tc39.es/ecma402/#sec-intl.datetimeformat-internal-slots
impl ServicePreferences for DtfServicePreferences {
    fn validate(&mut self, id: &LanguageIdentifier, provider: &IntlProvider) {
        // Handle LDML unicode key "nu", Numbering system
        self.inner.numbering_system = self.inner.numbering_system.take().filter(|nu| {
            let attr = DataMarkerAttributes::from_str_or_panic(nu.as_str());
            validate_extension_attribute::<DecimalDigitsV1>(attr, provider)
        });

        // Handle LDML unicode key "ca", Calendar algorithm
        self.inner.calendar_algorithm =
            self.inner.calendar_algorithm.take().filter(|ca| match ca {
                CalendarAlgorithm::Buddhist => {
                    has_calendar_data_for_locale::<Buddhist>(id, provider)
                }
                CalendarAlgorithm::Chinese => {
                    has_calendar_data_for_locale::<ChineseTraditional>(id, provider)
                }
                CalendarAlgorithm::Coptic => has_calendar_data_for_locale::<Coptic>(id, provider),
                CalendarAlgorithm::Dangi => {
                    has_calendar_data_for_locale::<KoreanTraditional>(id, provider)
                }
                CalendarAlgorithm::Ethiopic | CalendarAlgorithm::Ethioaa => {
                    has_calendar_data_for_locale::<Ethiopian>(id, provider)
                }
                CalendarAlgorithm::Gregory | CalendarAlgorithm::Iso8601 => {
                    has_calendar_data_for_locale::<Gregorian>(id, provider)
                }
                CalendarAlgorithm::Hebrew => has_calendar_data_for_locale::<Hebrew>(id, provider),
                CalendarAlgorithm::Indian => has_calendar_data_for_locale::<Indian>(id, provider),
                CalendarAlgorithm::Japanese => {
                    has_calendar_data_for_locale::<Japanese>(id, provider)
                }
                CalendarAlgorithm::Persian => has_calendar_data_for_locale::<Persian>(id, provider),
                CalendarAlgorithm::Roc => has_calendar_data_for_locale::<Roc>(id, provider),
                CalendarAlgorithm::Hijri(Some(
                    HijriCalendarAlgorithm::Civil | HijriCalendarAlgorithm::Tbla,
                )) => has_calendar_data_for_locale::<Hijri<hijri::TabularAlgorithm>>(id, provider),
                CalendarAlgorithm::Hijri(Some(HijriCalendarAlgorithm::Umalqura)) => {
                    has_calendar_data_for_locale::<Hijri<hijri::UmmAlQura>>(id, provider)
                }
                CalendarAlgorithm::Hijri(Some(HijriCalendarAlgorithm::Rgsa) | None) => true,
                _ => false,
            });

        // Keep ICU4X's inner hour_cycle synced with our full HourCycle.
        self.inner.hour_cycle = self.hour_cycle.map(HourCycle::to_icu);
    }

    fn extended(&self, other: &Self) -> Self {
        let mut inner = self.inner;
        inner.extend(other.inner);
        let hour_cycle = if other.ignore_locale_hc {
            None
        } else {
            other.hour_cycle.or(self.hour_cycle)
        };
        inner.hour_cycle = hour_cycle.map(HourCycle::to_icu);
        Self {
            inner,
            hour_cycle,
            ignore_locale_hc: other.ignore_locale_hc,
        }
    }

    fn as_unicode(&self) -> unicode::Unicode {
        let mut exts = unicode::Unicode::new();
        if let Some(key) = &self.inner.numbering_system
            && let Some((k, v)) = crate::builtins::intl::get_kv_from_pref(key)
        {
            exts.keywords.set(k, v);
        }
        if let Some(key) = &self.inner.calendar_algorithm
            && let Some((k, v)) = crate::builtins::intl::get_kv_from_pref(key)
        {
            exts.keywords.set(k, v);
        }
        if let Some(hc) = self.hour_cycle
            && let Ok(v) = Value::try_from_str(hc.as_str())
        {
            exts.keywords.set(unicode::key!("hc"), v);
        }
        exts
    }

    fn intersection(&self, other: &Self) -> Self {
        let mut inner = self.inner;
        if inner.locale_preferences != other.inner.locale_preferences {
            inner.locale_preferences = LocalePreferences::default();
        }
        if inner.numbering_system != other.inner.numbering_system {
            inner.numbering_system.take();
        }
        if inner.calendar_algorithm != other.inner.calendar_algorithm {
            inner.calendar_algorithm.take();
        }
        let hour_cycle = if self.hour_cycle == other.hour_cycle {
            self.hour_cycle
        } else {
            None
        };
        inner.hour_cycle = hour_cycle.map(HourCycle::to_icu);
        Self {
            inner,
            hour_cycle,
            ignore_locale_hc: false,
        }
    }
}

fn has_calendar_data_for_locale<C: CldrCalendar>(
    id: &LanguageIdentifier,
    provider: &IntlProvider,
) -> bool
where
    IntlProvider: DryDataProvider<C::YearNamesV1>,
{
    use icu_datetime::provider::semantic_skeletons::marker_attrs;
    use icu_provider::prelude::{
        DataIdentifierBorrowed, DataRequest, DataRequestMetadata,
        icu_locale_core::preferences::LocalePreferences,
    };

    let info = <C::YearNamesV1 as DataMarker>::INFO;
    let locale = info.make_locale(LocalePreferences::from(id));
    let req = DataRequest {
        id: DataIdentifierBorrowed::for_marker_attributes_and_locale(marker_attrs::ABBR, &locale),
        metadata: {
            let mut md = DataRequestMetadata::default();
            md.silent = true;
            md
        },
    };

    let Ok(md) = DryDataProvider::dry_load(provider, req) else {
        return false;
    };

    md.locale.is_none_or(|loc| !loc.is_unknown())
}
