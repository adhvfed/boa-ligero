use std::str::FromStr;

use icu_experimental::displaynames::{LanguageDisplay, Style};

use crate::builtins::options::ParsableOptionType;

/// The `style` option for `Intl.DisplayNames`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DisplayNamesStyle {
    Narrow,
    Short,
    #[default]
    Long,
}

impl DisplayNamesStyle {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Narrow => "narrow",
            Self::Short => "short",
            Self::Long => "long",
        }
    }

    pub(crate) const fn to_icu_style(self) -> Style {
        match self {
            Self::Narrow => Style::Narrow,
            Self::Short => Style::Short,
            Self::Long => Style::Long,
        }
    }
}

#[derive(Debug)]
pub(crate) struct ParseDisplayNamesOptionError;

impl std::fmt::Display for ParseDisplayNamesOptionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid `Intl.DisplayNames` option value")
    }
}

impl FromStr for DisplayNamesStyle {
    type Err = ParseDisplayNamesOptionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "narrow" => Ok(Self::Narrow),
            "short" => Ok(Self::Short),
            "long" => Ok(Self::Long),
            _ => Err(ParseDisplayNamesOptionError),
        }
    }
}

impl ParsableOptionType for DisplayNamesStyle {}

/// The `type` option for `Intl.DisplayNames`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DisplayNamesType {
    Language,
    Region,
    Script,
    Currency,
    Calendar,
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

impl FromStr for DisplayNamesType {
    type Err = ParseDisplayNamesOptionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "language" => Ok(Self::Language),
            "region" => Ok(Self::Region),
            "script" => Ok(Self::Script),
            "currency" => Ok(Self::Currency),
            "calendar" => Ok(Self::Calendar),
            "dateTimeField" => Ok(Self::DateTimeField),
            _ => Err(ParseDisplayNamesOptionError),
        }
    }
}

impl ParsableOptionType for DisplayNamesType {}

/// The `fallback` option for `Intl.DisplayNames`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DisplayNamesFallback {
    #[default]
    Code,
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

impl FromStr for DisplayNamesFallback {
    type Err = ParseDisplayNamesOptionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "code" => Ok(Self::Code),
            "none" => Ok(Self::None),
            _ => Err(ParseDisplayNamesOptionError),
        }
    }
}

impl ParsableOptionType for DisplayNamesFallback {}

/// The `languageDisplay` option for `Intl.DisplayNames`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DisplayNamesLanguageDisplay {
    #[default]
    Dialect,
    Standard,
}

impl DisplayNamesLanguageDisplay {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Dialect => "dialect",
            Self::Standard => "standard",
        }
    }

    pub(crate) const fn to_icu(self) -> LanguageDisplay {
        match self {
            Self::Dialect => LanguageDisplay::Dialect,
            Self::Standard => LanguageDisplay::Standard,
        }
    }
}

impl FromStr for DisplayNamesLanguageDisplay {
    type Err = ParseDisplayNamesOptionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "dialect" => Ok(Self::Dialect),
            "standard" => Ok(Self::Standard),
            _ => Err(ParseDisplayNamesOptionError),
        }
    }
}

impl ParsableOptionType for DisplayNamesLanguageDisplay {}
