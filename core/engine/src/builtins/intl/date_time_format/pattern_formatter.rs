//! Formats a Gregorian date and time with a CLDR pattern.

use boa_icu_data::{BoaDateTimePatternsV1, BoaDisplayNamesSupplementalV1};
use icu_calendar::{AnyCalendarKind, Gregorian, Iso};
use icu_datetime::{
    DateTimeFormatterPreferences,
    fieldsets::enums::CompositeFieldSet,
    pattern::{DateTimePattern, FixedCalendarDateTimeNames},
};
use icu_locale::Locale;
use icu_provider::{
    DataIdentifierBorrowed, DataLocale, DataProvider, DataRequest,
    buf::AsDeserializingBufferProvider,
};
use icu_time::{TimeZoneInfo, ZonedDateTime, zone::models::AtTime};
use writeable::{PartsWrite, TryWriteable};

use super::{
    options::{DateStyle, FormatOptions, HourCycle, TimeStyle},
    pattern_generator::PatternGenerator,
};
use crate::Context;

/// What a `DateTimeFormat` was asked to show.
#[derive(Debug, Clone, Copy)]
pub(super) struct Request<'a> {
    pub(super) locale: &'a Locale,
    pub(super) preferences: DateTimeFormatterPreferences,
    pub(super) date_style: Option<DateStyle>,
    pub(super) time_style: Option<TimeStyle>,
    pub(super) options: &'a FormatOptions,
    pub(super) hour_cycle: Option<HourCycle>,
}

#[derive(Debug)]
pub(super) struct PatternFormatter {
    pattern: DateTimePattern,
    names: FixedCalendarDateTimeNames<Gregorian, CompositeFieldSet>,
}

impl PatternFormatter {
    /// The formatter for `request`, or `None` when its calendar is not
    /// Gregorian or the data provider has no patterns.
    pub(super) fn try_new(request: Request<'_>, context: &Context) -> Option<Self> {
        let provider = context.intl_provider().erased_provider().as_deserializing();
        let calendar =
            AnyCalendarKind::try_new_unstable(&provider, (&request.preferences).into()).ok()?;
        if calendar != AnyCalendarKind::Gregorian {
            return None;
        }
        let pattern = find_pattern(request, context)?;
        let pattern = DateTimePattern::try_from_pattern_str(&pattern).ok()?;
        let shows_zone_name =
            request.options.shows_time_zone_name() || request.time_style.is_some();

        let mut names =
            FixedCalendarDateTimeNames::new_without_number_formatting(request.preferences);
        if shows_zone_name {
            // `load_for_pattern` of ICU4X 2.4 confuses the location names of
            // the locale with those of the root, but keeps names it finds.
            names.load_time_zone_location_names(&provider).ok()?;
        }
        names.load_for_pattern(&provider, &pattern).ok()?;
        Some(Self { pattern, names })
    }

    /// Writes the date and its parts. `false` means that a name is missing.
    pub(super) fn write<W: PartsWrite + ?Sized>(
        &self,
        date_time: &ZonedDateTime<Iso, TimeZoneInfo<AtTime>>,
        sink: &mut W,
    ) -> bool {
        let date_time = ZonedDateTime {
            date: date_time.date.to_calendar(Gregorian),
            time: date_time.time,
            zone: date_time.zone,
        };
        self.names
            .with_pattern_unchecked(&self.pattern)
            .format(&date_time)
            .try_write_to_parts(sink)
            .is_ok_and(|written| written.is_ok())
    }
}

fn find_pattern(request: Request<'_>, context: &Context) -> Option<String> {
    let provider = context.intl_provider().erased_provider().as_deserializing();
    let locale = DataLocale::from(request.locale);
    let data_request = DataRequest {
        id: DataIdentifierBorrowed::for_locale(&locale),
        ..DataRequest::default()
    };
    let patterns = DataProvider::<BoaDateTimePatternsV1>::load(&provider, data_request).ok()?;
    let field_name = |key: &str| {
        let names =
            DataProvider::<BoaDisplayNamesSupplementalV1>::load(&provider, data_request).ok()?;
        names.payload.get().date_time_field(key).map(str::to_owned)
    };
    let generator = PatternGenerator::new(patterns.payload.get(), &field_name);

    if request.date_style.is_some() || request.time_style.is_some() {
        return generator.style_pattern(
            request.date_style.map(DateStyle::as_str),
            request.time_style.map(TimeStyle::as_str),
            request.hour_cycle.map(HourCycle::letter),
        );
    }
    let hour_letter = request
        .hour_cycle
        .map_or_else(|| generator.default_hour_letter(), HourCycle::letter);
    generator.best_pattern(&request.options.to_skeleton(hour_letter))
}
