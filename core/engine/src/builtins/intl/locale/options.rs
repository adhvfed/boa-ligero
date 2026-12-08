use icu_locale::{
    extensions::unicode::{Value, value},
    subtags::{Language, Region, Script, Variant, Variants},
};

use crate::{Context, JsNativeError, builtins::options::OptionType};

/// `hourCycle` option for `Intl.Locale`, supporting all 4 ECMA-402 hour cycles including `"h24"`.
#[derive(Debug, Clone)]
pub(super) struct LocaleHourCycle(pub(super) Value);

impl OptionType for LocaleHourCycle {
    fn from_value(value: crate::JsValue, context: &mut Context) -> crate::JsResult<Self> {
        let val = value.to_string(context)?.to_std_string_escaped();
        let v = match val.as_str() {
            "h11" => value!("h11"),
            "h12" => value!("h12"),
            "h23" => value!("h23"),
            "h24" => value!("h24"),
            _ => {
                return Err(JsNativeError::range()
                    .with_message("provided hourCycle option is invalid")
                    .into());
            }
        };
        Ok(Self(v))
    }
}

/// `firstDayOfWeek` option for `Intl.Locale`, implementing ECMA-402 `WeekdayToString`
/// followed by UTS #35 Unicode `type` nonterminal validation.
#[derive(Debug, Clone)]
pub(super) struct FirstDayOfWeek(pub(super) Value);

impl OptionType for FirstDayOfWeek {
    fn from_value(value: crate::JsValue, context: &mut Context) -> crate::JsResult<Self> {
        let raw = value.to_string(context)?.to_std_string_escaped();
        let mapped = match raw.as_str() {
            "0" | "7" => "sun",
            "1" => "mon",
            "2" => "tue",
            "3" => "wed",
            "4" => "thu",
            "5" => "fri",
            "6" => "sat",
            other => other,
        };

        // Validate the UTS #35 `type` nonterminal: `alphanum{3,8} ("-" alphanum{3,8})*`.
        if mapped.is_empty()
            || !mapped
                .split('-')
                .all(|s| (3..=8).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric()))
        {
            return Err(JsNativeError::range()
                .with_message("provided firstDayOfWeek option is invalid")
                .into());
        }

        let val = mapped
            .parse::<Value>()
            .map_err(|e| JsNativeError::range().with_message(e.to_string()))?;
        Ok(Self(val))
    }
}

impl OptionType for Value {
    fn from_value(value: crate::JsValue, context: &mut Context) -> crate::JsResult<Self> {
        let val = value.to_string(context)?.to_std_string_escaped();

        if val.is_empty() {
            return Err(JsNativeError::range()
                .with_message("nonterminal `type` must be at least 3 characters long")
                .into());
        }

        let val = val
            .parse::<Self>()
            .map_err(|e| JsNativeError::range().with_message(e.to_string()))?;

        for subtag in val.clone() {
            if subtag.len() < 3 {
                return Err(JsNativeError::range()
                    .with_message("nonterminal `type` must be at least 3 characters long")
                    .into());
            }
        }

        Ok(val)
    }
}

/// `language` option for `Intl.Locale`, supporting both 2–3 letter ISO 639 codes and
/// 5–8 letter UTS #35 `unicode_language_subtag` values.
#[derive(Debug, Clone)]
pub(super) enum LocaleLanguage {
    Standard(Language),
    Extended(String),
}

impl OptionType for LocaleLanguage {
    fn from_value(value: crate::JsValue, context: &mut Context) -> crate::JsResult<Self> {
        use cow_utils::CowUtils;

        let raw = value.to_string(context)?.to_std_string_escaped();
        if (5..=8).contains(&raw.len()) && raw.bytes().all(|b| b.is_ascii_alphabetic()) {
            return Ok(Self::Extended(raw.cow_to_ascii_lowercase().into_owned()));
        }
        raw.parse::<Language>()
            .map(Self::Standard)
            .map_err(|e| JsNativeError::range().with_message(e.to_string()).into())
    }
}

impl OptionType for Language {
    fn from_value(value: crate::JsValue, context: &mut Context) -> crate::JsResult<Self> {
        value
            .to_string(context)?
            .to_std_string_escaped()
            .parse::<Self>()
            .map_err(|e| JsNativeError::range().with_message(e.to_string()).into())
    }
}

impl OptionType for Script {
    fn from_value(value: crate::JsValue, context: &mut Context) -> crate::JsResult<Self> {
        value
            .to_string(context)?
            .to_std_string_escaped()
            .parse::<Self>()
            .map_err(|e| JsNativeError::range().with_message(e.to_string()).into())
    }
}

impl OptionType for Region {
    fn from_value(value: crate::JsValue, context: &mut Context) -> crate::JsResult<Self> {
        value
            .to_string(context)?
            .to_std_string_escaped()
            .parse::<Self>()
            .map_err(|e| JsNativeError::range().with_message(e.to_string()).into())
    }
}

impl OptionType for Variants {
    fn from_value(value: crate::JsValue, context: &mut Context) -> crate::JsResult<Self> {
        let variants = value.to_string(context)?.to_std_string_escaped();
        // a. If variants is the empty String, throw a RangeError exception.
        if variants.is_empty() {
            return Err(JsNativeError::range()
                .with_message("locale variants cannot be empty")
                .into());
        }

        // b. Let lowerVariants be the ASCII-lowercase of variants.
        // c. Let variantSubtags be StringSplitToList(lowerVariants, "-").
        let variants = variants.split('-');

        // d. For each element variant of variantSubtags, do
        let mut v = Vec::with_capacity(variants.size_hint().0);
        for variant in variants {
            //        i. If variant cannot be matched by the unicode_variant_subtag Unicode locale nonterminal, throw a RangeError exception.
            let variant = variant
                .parse::<Variant>()
                .map_err(|e| JsNativeError::range().with_message(e.to_string()))?;

            // e. If variantSubtags contains any duplicate elements, throw a RangeError exception.
            let Err(index) = v.binary_search(&variant) else {
                return Err(JsNativeError::range()
                    .with_message("locale variants cannot have duplicate subtags")
                    .into());
            };
            v.insert(index, variant);
        }

        Ok(Variants::from_vec_unchecked(v))
    }
}
