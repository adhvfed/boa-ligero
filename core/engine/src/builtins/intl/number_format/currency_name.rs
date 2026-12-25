//! Currency output with the name of the currency: `5.00 US dollars`.

use core::fmt::Write as _;

use boa_icu_data::BoaCurrencyNamesV1;
use icu_locale::Locale;
use icu_plurals::{PluralCategory, PluralOperands, PluralRules, PluralRulesPreferences};
use icu_provider::{DataError, DataIdentifierBorrowed, DataPayload, DataProvider, DataRequest};
use writeable::{LengthHint, PartsWrite, Writeable};

use super::{Currency, currency::CURRENCY};
use crate::context::icu::IntlProvider;

/// The names of one currency in one locale.
#[derive(Debug)]
pub(super) struct CurrencyNameData {
    code: Currency,
    names: DataPayload<BoaCurrencyNamesV1>,
    plural_rules: PluralRules,
}

impl CurrencyNameData {
    pub(super) fn try_new(
        provider: &IntlProvider,
        locale: &Locale,
        code: Currency,
    ) -> Result<Self, DataError> {
        let data_locale = locale.into();
        let request = DataRequest {
            id: DataIdentifierBorrowed::for_locale(&data_locale),
            ..DataRequest::default()
        };
        let names = DataProvider::<BoaCurrencyNamesV1>::load(provider, request)?.payload;
        let plural_rules = PluralRules::try_new_cardinal_with_buffer_provider(
            provider.erased_provider(),
            PluralRulesPreferences::from(locale),
        )?;
        Ok(Self {
            code,
            names,
            plural_rules,
        })
    }
}

/// A formatted number with the name of a currency.
pub(super) struct FormattedCurrencyName<'a, W> {
    number: W,
    /// The text around the number (`{0}`) and the name (`{1}`).
    pattern: &'a str,
    name: &'a str,
}

impl<'a, W> FormattedCurrencyName<'a, W> {
    /// `operands` is `None` when the number is infinite or `NaN`.
    pub(super) fn new(
        number: W,
        data: &'a CurrencyNameData,
        operands: Option<PluralOperands>,
    ) -> Self {
        let category = operands.map_or(PluralCategory::Other, |operands| {
            data.plural_rules.category_for(operands)
        });
        let category = category_name(category);
        let names = data.names.get();
        Self {
            number,
            pattern: names.pattern(category).unwrap_or("{0} {1}"),
            name: names
                .name(data.code.as_str(), category)
                .unwrap_or(data.code.as_str()),
        }
    }
}

/// The name of a category in CLDR.
const fn category_name(category: PluralCategory) -> &'static str {
    match category {
        PluralCategory::Zero => "zero",
        PluralCategory::One => "one",
        PluralCategory::Two => "two",
        PluralCategory::Few => "few",
        PluralCategory::Many => "many",
        PluralCategory::Other => "other",
    }
}

impl<W: Writeable> Writeable for FormattedCurrencyName<'_, W> {
    fn write_to_parts<S: PartsWrite + ?Sized>(&self, sink: &mut S) -> core::fmt::Result {
        let mut rest = self.pattern;
        while let Some((literal, placeholder)) = rest.split_once('{') {
            sink.write_str(literal)?;
            if let Some(after) = placeholder.strip_prefix("0}") {
                self.number.write_to_parts(sink)?;
                rest = after;
            } else {
                sink.with_part(CURRENCY, |sink| sink.write_str(self.name))?;
                rest = placeholder.strip_prefix("1}").unwrap_or_default();
            }
        }
        sink.write_str(rest)
    }

    fn writeable_length_hint(&self) -> LengthHint {
        self.number.writeable_length_hint() + self.name.len() + self.pattern.len()
    }
}
