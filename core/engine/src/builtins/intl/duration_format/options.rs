use std::fmt;
use std::str::FromStr;

use crate::{
    JsString,
    builtins::{intl::number_format::UnitDisplay, options::ParsableOptionType},
    js_string,
};
use icu_list::options::ListLength;

/// Overall style option for `Intl.DurationFormat`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum DurationFormatStyle {
    Long,
    #[default]
    Short,
    Narrow,
    Digital,
}

impl DurationFormatStyle {
    pub(crate) fn to_js_string(self) -> JsString {
        match self {
            Self::Long => js_string!("long"),
            Self::Short => js_string!("short"),
            Self::Narrow => js_string!("narrow"),
            Self::Digital => js_string!("digital"),
        }
    }

    pub(crate) const fn to_list_length(self) -> ListLength {
        match self {
            Self::Long => ListLength::Wide,
            Self::Short | Self::Digital => ListLength::Short,
            Self::Narrow => ListLength::Narrow,
        }
    }

    pub(crate) const fn to_unit_style(self) -> DurationUnitStyle {
        match self {
            Self::Long => DurationUnitStyle::Long,
            Self::Short => DurationUnitStyle::Short,
            Self::Narrow => DurationUnitStyle::Narrow,
            Self::Digital => DurationUnitStyle::Numeric,
        }
    }
}

#[derive(Debug)]
pub(crate) struct ParseDurationFormatStyleError;

impl fmt::Display for ParseDurationFormatStyleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("provided string was not `long`, `short`, `narrow`, or `digital`")
    }
}

impl FromStr for DurationFormatStyle {
    type Err = ParseDurationFormatStyleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "long" => Ok(Self::Long),
            "short" => Ok(Self::Short),
            "narrow" => Ok(Self::Narrow),
            "digital" => Ok(Self::Digital),
            _ => Err(ParseDurationFormatStyleError),
        }
    }
}

impl ParsableOptionType for DurationFormatStyle {}

/// Per-unit formatting style for `Intl.DurationFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DurationUnitStyle {
    Long,
    Short,
    Narrow,
    Numeric,
    TwoDigit,
    /// Internal style for sub-second units (`milliseconds`, `microseconds`, `nanoseconds`)
    /// when configured as `"numeric"`. Exposed as `"numeric"` in `resolvedOptions()`.
    Fractional,
}

impl DurationUnitStyle {
    pub(crate) fn to_js_string(self) -> JsString {
        match self {
            Self::Long => js_string!("long"),
            Self::Short => js_string!("short"),
            Self::Narrow => js_string!("narrow"),
            Self::Numeric | Self::Fractional => js_string!("numeric"),
            Self::TwoDigit => js_string!("2-digit"),
        }
    }

    pub(crate) const fn to_unit_display(self) -> Option<UnitDisplay> {
        match self {
            Self::Long => Some(UnitDisplay::Long),
            Self::Short => Some(UnitDisplay::Short),
            Self::Narrow => Some(UnitDisplay::Narrow),
            Self::Numeric | Self::TwoDigit | Self::Fractional => None,
        }
    }

    pub(crate) const fn is_numeric_like(self) -> bool {
        matches!(self, Self::Numeric | Self::TwoDigit)
    }
}

/// Date unit style (`years`, `months`, `weeks`, `days`): `"long" | "short" | "narrow"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DateUnitStyle(pub(crate) DurationUnitStyle);

#[derive(Debug)]
pub(crate) struct ParseUnitStyleError;

impl fmt::Display for ParseUnitStyleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("provided string was not a valid duration unit style")
    }
}

impl FromStr for DateUnitStyle {
    type Err = ParseUnitStyleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "long" => Ok(Self(DurationUnitStyle::Long)),
            "short" => Ok(Self(DurationUnitStyle::Short)),
            "narrow" => Ok(Self(DurationUnitStyle::Narrow)),
            _ => Err(ParseUnitStyleError),
        }
    }
}

impl ParsableOptionType for DateUnitStyle {}

/// Time unit style (`hours`, `minutes`, `seconds`): `"long" | "short" | "narrow" | "numeric" | "2-digit"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TimeUnitStyle(pub(crate) DurationUnitStyle);

impl FromStr for TimeUnitStyle {
    type Err = ParseUnitStyleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "long" => Ok(Self(DurationUnitStyle::Long)),
            "short" => Ok(Self(DurationUnitStyle::Short)),
            "narrow" => Ok(Self(DurationUnitStyle::Narrow)),
            "numeric" => Ok(Self(DurationUnitStyle::Numeric)),
            "2-digit" => Ok(Self(DurationUnitStyle::TwoDigit)),
            _ => Err(ParseUnitStyleError),
        }
    }
}

impl ParsableOptionType for TimeUnitStyle {}

/// Sub-second unit style (`milliseconds`, `microseconds`, `nanoseconds`): `"long" | "short" | "narrow" | "numeric"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SubSecondUnitStyle(pub(crate) DurationUnitStyle);

impl FromStr for SubSecondUnitStyle {
    type Err = ParseUnitStyleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "long" => Ok(Self(DurationUnitStyle::Long)),
            "short" => Ok(Self(DurationUnitStyle::Short)),
            "narrow" => Ok(Self(DurationUnitStyle::Narrow)),
            "numeric" => Ok(Self(DurationUnitStyle::Numeric)),
            _ => Err(ParseUnitStyleError),
        }
    }
}

impl ParsableOptionType for SubSecondUnitStyle {}

/// Per-unit display option: `"auto" | "always"`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum DurationUnitDisplay {
    #[default]
    Auto,
    Always,
}

impl DurationUnitDisplay {
    pub(crate) fn to_js_string(self) -> JsString {
        match self {
            Self::Auto => js_string!("auto"),
            Self::Always => js_string!("always"),
        }
    }
}

#[derive(Debug)]
pub(crate) struct ParseDurationUnitDisplayError;

impl fmt::Display for ParseDurationUnitDisplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("provided string was not `auto` or `always`")
    }
}

impl FromStr for DurationUnitDisplay {
    type Err = ParseDurationUnitDisplayError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            _ => Err(ParseDurationUnitDisplayError),
        }
    }
}

impl ParsableOptionType for DurationUnitDisplay {}
