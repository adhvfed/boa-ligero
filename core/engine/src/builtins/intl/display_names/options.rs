use std::{fmt, str::FromStr};

use crate::builtins::options::ParsableOptionType;

/// Formatting style for `Intl.DisplayNames`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DisplayNamesStyle {
    /// Long display name (e.g., `"United States"`).
    #[default]
    Long,
    /// Short display name (e.g., `"US"`).
    Short,
    /// Narrow display name (e.g., `"US"`).
    Narrow,
}

impl DisplayNamesStyle {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Long => "long",
            Self::Short => "short",
            Self::Narrow => "narrow",
        }
    }
}

#[derive(Debug)]
pub(crate) struct ParseDisplayNamesStyleError;

impl fmt::Display for ParseDisplayNamesStyleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        "provided string was not `narrow`, `short`, or `long`".fmt(f)
    }
}

impl FromStr for DisplayNamesStyle {
    type Err = ParseDisplayNamesStyleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "long" => Ok(Self::Long),
            "short" => Ok(Self::Short),
            "narrow" => Ok(Self::Narrow),
            _ => Err(ParseDisplayNamesStyleError),
        }
    }
}

impl ParsableOptionType for DisplayNamesStyle {}

/// Category type for `Intl.DisplayNames`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DisplayNamesType {
    /// Language / locale display names.
    Language,
    /// Region / territory display names.
    Region,
    /// Script display names.
    Script,
    /// ISO 4217 currency display names.
    Currency,
    /// Calendar display names.
    Calendar,
    /// Date-time field display names.
    DateTimeField,
}

impl DisplayNamesType {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Language => "language",
            Self::Region => "region",
            Self::Script => "script",
            Self::Currency => "currency",
            Self::Calendar => "calendar",
            Self::DateTimeField => "dateTimeField",
        }
    }
}

#[derive(Debug)]
pub(crate) struct ParseDisplayNamesTypeError;

impl fmt::Display for ParseDisplayNamesTypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        "provided string was not `language`, `region`, `script`, `currency`, `calendar`, or `dateTimeField`"
            .fmt(f)
    }
}

impl FromStr for DisplayNamesType {
    type Err = ParseDisplayNamesTypeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "language" => Ok(Self::Language),
            "region" => Ok(Self::Region),
            "script" => Ok(Self::Script),
            "currency" => Ok(Self::Currency),
            "calendar" => Ok(Self::Calendar),
            "dateTimeField" => Ok(Self::DateTimeField),
            _ => Err(ParseDisplayNamesTypeError),
        }
    }
}

impl ParsableOptionType for DisplayNamesType {}

/// Fallback behavior for `Intl.DisplayNames` when a code has no localized name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DisplayNamesFallback {
    /// Return the canonicalized input code.
    #[default]
    Code,
    /// Return `undefined`.
    None,
}

impl DisplayNamesFallback {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::None => "none",
        }
    }
}

#[derive(Debug)]
pub(crate) struct ParseDisplayNamesFallbackError;

impl fmt::Display for ParseDisplayNamesFallbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        "provided string was not `code` or `none`".fmt(f)
    }
}

impl FromStr for DisplayNamesFallback {
    type Err = ParseDisplayNamesFallbackError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "code" => Ok(Self::Code),
            "none" => Ok(Self::None),
            _ => Err(ParseDisplayNamesFallbackError),
        }
    }
}

impl ParsableOptionType for DisplayNamesFallback {}

/// Language display mode for `Intl.DisplayNames` with `type: "language"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DisplayNamesLanguageDisplay {
    /// Display dialects using combined dialect names when available (e.g. `"British English"`).
    #[default]
    Dialect,
    /// Always display language subtags separately (e.g. `"English (United Kingdom)"`).
    Standard,
}

impl DisplayNamesLanguageDisplay {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Dialect => "dialect",
            Self::Standard => "standard",
        }
    }
}

#[derive(Debug)]
pub(crate) struct ParseDisplayNamesLanguageDisplayError;

impl fmt::Display for ParseDisplayNamesLanguageDisplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        "provided string was not `dialect` or `standard`".fmt(f)
    }
}

impl FromStr for DisplayNamesLanguageDisplay {
    type Err = ParseDisplayNamesLanguageDisplayError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "dialect" => Ok(Self::Dialect),
            "standard" => Ok(Self::Standard),
            _ => Err(ParseDisplayNamesLanguageDisplayError),
        }
    }
}

impl ParsableOptionType for DisplayNamesLanguageDisplay {}

/// Valid codes for `Intl.DisplayNames` with `type: "dateTimeField"`.
///
/// Discriminants match the index order in [`boa_icu_data::DisplayNamesSupplemental::date_time_fields`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum DateTimeFieldCode {
    Era = 0,
    Year = 1,
    Quarter = 2,
    Month = 3,
    WeekOfYear = 4,
    Weekday = 5,
    Day = 6,
    DayPeriod = 7,
    Hour = 8,
    Minute = 9,
    Second = 10,
    TimeZoneName = 11,
}

impl DateTimeFieldCode {
    pub(crate) fn from_code(s: &str) -> Option<Self> {
        match s {
            "era" => Some(Self::Era),
            "year" => Some(Self::Year),
            "quarter" => Some(Self::Quarter),
            "month" => Some(Self::Month),
            "weekOfYear" => Some(Self::WeekOfYear),
            "weekday" => Some(Self::Weekday),
            "day" => Some(Self::Day),
            "dayPeriod" => Some(Self::DayPeriod),
            "hour" => Some(Self::Hour),
            "minute" => Some(Self::Minute),
            "second" => Some(Self::Second),
            "timeZoneName" => Some(Self::TimeZoneName),
            _ => None,
        }
    }

    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}
