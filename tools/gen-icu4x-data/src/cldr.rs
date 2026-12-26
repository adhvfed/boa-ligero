//! CLDR data that ICU4X's source provider does not expose yet.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    error::Error,
    fs::{self, File},
    io::{self, BufWriter},
    path::PathBuf,
};

use boa_icu_data::{
    CurrencyAccountingPattern, CurrencyAccountingPatterns, CurrencyAccountingPlaceholderOrder,
    CurrencyDisplayNames, DateTimeFieldDisplayNames, DisplayNamesSupplemental,
    NumberSpecialSymbols, SUPPORTED_CURRENCIES,
};
use icu_provider::{DataIdentifierCow, DataLocale, DataMarkerAttributes};
use icu_provider_source::SourceDataProvider;
use serde::Deserialize;
use zip::ZipArchive;

const CLDR_NUMBERS_PREFIX: &str = "cldr-numbers-full/main/";
const NUMBERS_SUFFIX: &str = "/numbers.json";
const CURRENCIES_SUFFIX: &str = "/currencies.json";
const CLDR_LOCALENAMES_PREFIX: &str = "cldr-localenames-full/main/";
const LOCALE_DISPLAY_NAMES_SUFFIX: &str = "/localeDisplayNames.json";
const CLDR_DATES_PREFIX: &str = "cldr-dates-full/main/";
const DATE_FIELDS_SUFFIX: &str = "/dateFields.json";

/// CLDR no-symbol marker (U+200B ZERO WIDTH SPACE, CLDR-19771).
const CLDR_NO_SYMBOL_MARKER: &str = "\u{200B}";

/// The 12 ECMA-402 `dateTimeField` codes mapped to their CLDR `dateFields.json` base keys.
const DATE_TIME_FIELD_CLDR_KEYS: [&str; 12] = [
    "era",
    "year",
    "quarter",
    "month",
    "week",
    "weekday",
    "day",
    "dayperiod",
    "hour",
    "minute",
    "second",
    "zone",
];

#[derive(Deserialize)]
struct NumbersResource {
    main: BTreeMap<String, LocaleResource>,
}

#[derive(Deserialize)]
struct LocaleResource {
    numbers: Numbers,
}

#[derive(Deserialize)]
struct Numbers {
    #[serde(rename = "defaultNumberingSystem")]
    default_numbering_system: String,
    #[serde(flatten)]
    sections: BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct Symbols {
    infinity: String,
    nan: String,
    exponential: String,
    #[serde(rename = "approximatelySign")]
    approximately_sign: String,
    #[serde(rename = "minusSign")]
    minus_sign: String,
}

#[derive(Deserialize)]
struct MiscPatterns {
    range: String,
}

#[derive(Deserialize)]
struct CurrencyFormats {
    accounting: String,
    #[serde(rename = "accounting-alphaNextToNumber")]
    accounting_alpha_next_to_number: Option<String>,
}

/// Supplemental CLDR data indexed by locale (and optional attributes).
pub(crate) struct SupplementalNumberData {
    unit_patterns: HashMap<DataIdentifierCow<'static>, boa_icu_data::UnitsDisplayNames<'static>>,
    special_symbols: HashMap<DataIdentifierCow<'static>, NumberSpecialSymbols<'static>>,
    accounting_patterns: HashMap<DataLocale, CurrencyAccountingPatterns<'static>>,
    display_names: HashMap<DataLocale, DisplayNamesSupplemental<'static>>,
    currency_display_names: HashMap<DataLocale, CurrencyDisplayNames<'static>>,
}

impl SupplementalNumberData {
    pub(crate) fn load() -> Result<Self, Box<dyn Error>> {
        let archive_path = cldr_archive_path()?;
        let mut archive = ZipArchive::new(File::open(archive_path)?)?;
        let unit_patterns = load_unit_patterns(&mut archive)?;
        let display_names = load_display_names_supplemental(&mut archive)?;
        let currency_display_names = load_currency_display_names(&mut archive)?;
        let mut special_symbols = HashMap::new();
        let mut accounting_patterns = HashMap::new();

        for index in 0..archive.len() {
            let file_name = archive.by_index_raw(index)?.name()?.into_owned();
            let Some(locale_name) = file_name
                .strip_prefix(CLDR_NUMBERS_PREFIX)
                .and_then(|name| name.strip_suffix(NUMBERS_SUFFIX))
            else {
                continue;
            };

            let resource: NumbersResource = serde_json::from_reader(archive.by_index(index)?)?;
            let Some(locale_resource) = resource.main.get(locale_name) else {
                return Err(
                    format!("CLDR numbers resource is missing locale {locale_name}").into(),
                );
            };
            let numbers = &locale_resource.numbers;
            let default_symbols_key =
                format!("symbols-numberSystem-{}", numbers.default_numbering_system);
            let Some(default_symbols) = numbers.sections.get(&default_symbols_key) else {
                return Err(
                    format!("CLDR locale {locale_name} is missing {default_symbols_key}").into(),
                );
            };
            let default_symbols: Symbols = serde_json::from_value(default_symbols.clone())?;
            let currency_key = format!(
                "currencyFormats-numberSystem-{}",
                numbers.default_numbering_system
            );
            let Some(currency_formats) = numbers.sections.get(&currency_key) else {
                return Err(format!("CLDR locale {locale_name} is missing {currency_key}").into());
            };
            let currency_formats: CurrencyFormats =
                serde_json::from_value(currency_formats.clone())?;
            let locale = parse_cldr_locale(locale_name)?;
            for (section, value) in &numbers.sections {
                let Some(numbering_system) = section.strip_prefix("symbols-numberSystem-") else {
                    continue;
                };
                let symbols: Symbols = serde_json::from_value(value.clone())?;
                let misc_key = format!("miscPatterns-numberSystem-{numbering_system}");
                let Some(misc_patterns) = numbers.sections.get(&misc_key) else {
                    return Err(format!("CLDR locale {locale_name} is missing {misc_key}").into());
                };
                let misc_patterns: MiscPatterns = serde_json::from_value(misc_patterns.clone())?;
                let range_separator = range_pattern_infix(&misc_patterns.range)?;
                let attributes = DataMarkerAttributes::try_from_str(numbering_system)
                    .map_err(|_| format!("invalid numbering system {numbering_system:?}"))?
                    .to_owned();
                special_symbols.insert(
                    DataIdentifierCow::from_owned(attributes, locale),
                    NumberSpecialSymbols {
                        infinity: Cow::Owned(symbols.infinity),
                        nan: Cow::Owned(symbols.nan),
                        exponential: Cow::Owned(symbols.exponential),
                        approximately_sign: Cow::Owned(symbols.approximately_sign),
                        range_separator: Cow::Owned(range_separator),
                    },
                );
            }
            let alpha_pattern = currency_formats
                .accounting_alpha_next_to_number
                .as_deref()
                .unwrap_or(&currency_formats.accounting);
            accounting_patterns.insert(
                locale,
                CurrencyAccountingPatterns {
                    standard: negative_accounting_pattern(&currency_formats.accounting)?,
                    alpha_next_to_number: negative_accounting_pattern(alpha_pattern)?,
                    minus_sign: Cow::Owned(default_symbols.minus_sign),
                },
            );
        }

        Ok(Self {
            unit_patterns,
            special_symbols,
            accounting_patterns,
            display_names,
            currency_display_names,
        })
    }

    pub(crate) const fn unit_patterns(
        &self,
    ) -> &HashMap<DataIdentifierCow<'static>, boa_icu_data::UnitsDisplayNames<'static>> {
        &self.unit_patterns
    }

    pub(crate) const fn special_symbols(
        &self,
    ) -> &HashMap<DataIdentifierCow<'static>, NumberSpecialSymbols<'static>> {
        &self.special_symbols
    }

    pub(crate) const fn accounting_patterns(
        &self,
    ) -> &HashMap<DataLocale, CurrencyAccountingPatterns<'static>> {
        &self.accounting_patterns
    }

    pub(crate) const fn display_names(
        &self,
    ) -> &HashMap<DataLocale, DisplayNamesSupplemental<'static>> {
        &self.display_names
    }

    pub(crate) const fn currency_display_names(
        &self,
    ) -> &HashMap<DataLocale, CurrencyDisplayNames<'static>> {
        &self.currency_display_names
    }
}

fn parse_cldr_locale(locale_name: &str) -> Result<DataLocale, Box<dyn Error>> {
    if locale_name == "root" {
        Ok(DataLocale::default())
    } else {
        Ok(DataLocale::try_from_str(locale_name)?)
    }
}

fn canonical_calendar_key(key: &str) -> Option<&str> {
    if key.contains("-alt-") {
        return None;
    }
    Some(match key {
        "gregorian" => "gregory",
        "ethiopic-amete-alem" => "ethioaa",
        "islamicc" => "islamic-civil",
        other => other,
    })
}

type LocalePatternAndCalendars = (String, String, String);

fn parse_locale_display_names_entry(
    resource: &serde_json::Value,
    locale_name: &str,
) -> Result<Option<LocalePatternAndCalendars>, Box<dyn Error>> {
    let Some(ldn) = resource
        .get("main")
        .and_then(|m| m.get(locale_name))
        .and_then(|e| e.get("localeDisplayNames"))
    else {
        return Ok(None);
    };
    let pattern = ldn
        .get("localeDisplayPattern")
        .and_then(|p| p.get("localePattern"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("{0} ({1})")
        .to_owned();
    let separator = ldn
        .get("localeDisplayPattern")
        .and_then(|p| p.get("localeSeparator"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("{0}, {1}")
        .to_owned();
    let mut calendars_map = BTreeMap::new();
    if let Some(cals) = ldn
        .get("types")
        .and_then(|t| t.get("calendar"))
        .and_then(serde_json::Value::as_object)
    {
        for (raw_key, val) in cals {
            let Some(key) = canonical_calendar_key(raw_key) else {
                continue;
            };
            if let Some(display_name) = val.as_str()
                && !display_name.is_empty()
            {
                if key.contains(['\0', '\n']) || display_name.contains(['\0', '\n']) {
                    return Err(format!(
                        "CLDR calendar entry contains control delimiter: {key:?} => {display_name:?}"
                    )
                    .into());
                }
                calendars_map.insert(key.to_owned(), display_name.to_owned());
            }
        }
    }
    let mut calendars = String::new();
    for (i, (k, v)) in calendars_map.into_iter().enumerate() {
        if i > 0 {
            calendars.push('\n');
        }
        calendars.push_str(&k);
        calendars.push('\0');
        calendars.push_str(&v);
    }
    Ok(Some((pattern, separator, calendars)))
}

fn parse_short_region_identities_entry(
    resource: &serde_json::Value,
    locale_name: &str,
) -> Option<String> {
    let territories = resource
        .get("main")
        .and_then(|m| m.get(locale_name))
        .and_then(|e| e.get("localeDisplayNames"))
        .and_then(|l| l.get("territories"))
        .and_then(serde_json::Value::as_object)?;
    let mut identities: Vec<&str> = territories
        .iter()
        .filter_map(|(k, v)| {
            let code = k.strip_suffix("-alt-short")?;
            (v.as_str() == Some(code)).then_some(code)
        })
        .collect();
    if identities.is_empty() {
        return None;
    }
    identities.sort_unstable();
    Some(identities.join(","))
}

fn parse_date_fields_entry(
    resource: &serde_json::Value,
    locale_name: &str,
) -> Option<[DateTimeFieldDisplayNames<'static>; 12]> {
    let fields = resource
        .get("main")
        .and_then(|m| m.get(locale_name))
        .and_then(|e| e.get("dates"))
        .and_then(|d| d.get("fields"))
        .and_then(serde_json::Value::as_object)?;

    let mut parsed: Vec<DateTimeFieldDisplayNames<'static>> = Vec::with_capacity(12);
    for base_key in DATE_TIME_FIELD_CLDR_KEYS {
        let get_name = |k: &str| -> Option<String> {
            fields
                .get(k)
                .and_then(|f| f.get("displayName"))
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        let long = get_name(base_key)?;
        let short_key = format!("{base_key}-short");
        let narrow_key = format!("{base_key}-narrow");
        let short = get_name(&short_key).filter(|s| s != &long);
        let effective_short = short.as_deref().unwrap_or(&long);
        let narrow = get_name(&narrow_key).filter(|n| n != effective_short);
        parsed.push(DateTimeFieldDisplayNames {
            long: Cow::Owned(long),
            short: short.map(Cow::Owned),
            narrow: narrow.map(Cow::Owned),
        });
    }
    <[DateTimeFieldDisplayNames<'static>; 12]>::try_from(parsed).ok()
}

fn load_display_names_supplemental(
    archive: &mut ZipArchive<File>,
) -> Result<HashMap<DataLocale, DisplayNamesSupplemental<'static>>, Box<dyn Error>> {
    const TERRITORIES_SUFFIX: &str = "/territories.json";

    let mut patterns_and_calendars: HashMap<DataLocale, LocalePatternAndCalendars> = HashMap::new();
    let mut date_fields_map: HashMap<DataLocale, [DateTimeFieldDisplayNames<'static>; 12]> =
        HashMap::new();
    let mut short_region_identities_map: HashMap<DataLocale, String> = HashMap::new();

    for index in 0..archive.len() {
        let name = archive.by_index_raw(index)?.name()?.into_owned();
        if let Some(locale_name) = name
            .strip_prefix(CLDR_LOCALENAMES_PREFIX)
            .and_then(|n| n.strip_suffix(LOCALE_DISPLAY_NAMES_SUFFIX))
        {
            let locale = parse_cldr_locale(locale_name)?;
            let resource: serde_json::Value = serde_json::from_reader(archive.by_index(index)?)?;
            if let Some(entry) = parse_locale_display_names_entry(&resource, locale_name)? {
                patterns_and_calendars.insert(locale, entry);
            }
        } else if let Some(locale_name) = name
            .strip_prefix(CLDR_LOCALENAMES_PREFIX)
            .and_then(|n| n.strip_suffix(TERRITORIES_SUFFIX))
        {
            let locale = parse_cldr_locale(locale_name)?;
            let resource: serde_json::Value = serde_json::from_reader(archive.by_index(index)?)?;
            if let Some(identities) = parse_short_region_identities_entry(&resource, locale_name) {
                short_region_identities_map.insert(locale, identities);
            }
        } else if let Some(locale_name) = name
            .strip_prefix(CLDR_DATES_PREFIX)
            .and_then(|n| n.strip_suffix(DATE_FIELDS_SUFFIX))
        {
            let locale = parse_cldr_locale(locale_name)?;
            let resource: serde_json::Value = serde_json::from_reader(archive.by_index(index)?)?;
            if let Some(array) = parse_date_fields_entry(&resource, locale_name) {
                date_fields_map.insert(locale, array);
            }
        }
    }

    let mut result = HashMap::new();
    for (locale, (locale_pattern, locale_separator, calendars)) in patterns_and_calendars {
        let Some(date_time_fields) = date_fields_map.remove(&locale) else {
            continue;
        };
        let short_region_identities = short_region_identities_map
            .remove(&locale)
            .unwrap_or_default();
        result.insert(
            locale,
            DisplayNamesSupplemental {
                locale_pattern: Cow::Owned(locale_pattern),
                locale_separator: Cow::Owned(locale_separator),
                calendars: Cow::Owned(calendars),
                date_time_fields,
                short_region_identities: Cow::Owned(short_region_identities),
            },
        );
    }

    Ok(result)
}

fn load_currency_display_names(
    archive: &mut ZipArchive<File>,
) -> Result<HashMap<DataLocale, CurrencyDisplayNames<'static>>, Box<dyn Error>> {
    let mut result = HashMap::new();

    for index in 0..archive.len() {
        let name = archive.by_index_raw(index)?.name()?.into_owned();
        let Some(locale_name) = name
            .strip_prefix(CLDR_NUMBERS_PREFIX)
            .and_then(|n| n.strip_suffix(CURRENCIES_SUFFIX))
        else {
            continue;
        };
        let locale = parse_cldr_locale(locale_name)?;
        let resource: serde_json::Value = serde_json::from_reader(archive.by_index(index)?)?;
        let Some(currencies) = resource
            .get("main")
            .and_then(|m| m.get(locale_name))
            .and_then(|e| e.get("numbers"))
            .and_then(|n| n.get("currencies"))
            .and_then(serde_json::Value::as_object)
        else {
            continue;
        };

        let mut entries = String::new();
        for &code_str in SUPPORTED_CURRENCIES {
            let Some(entry) = currencies
                .get(code_str)
                .and_then(serde_json::Value::as_object)
            else {
                continue;
            };
            let Some(display_name) = entry
                .get("displayName")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let short = entry
                .get("symbol")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty() && *s != CLDR_NO_SYMBOL_MARKER && *s != code_str);
            let effective_short = short.unwrap_or(code_str);
            let narrow = entry
                .get("symbol-alt-narrow")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty() && *s != CLDR_NO_SYMBOL_MARKER && *s != effective_short);
            if display_name.contains(['\0', '\n'])
                || short.is_some_and(|s| s.contains(['\0', '\n']))
                || narrow.is_some_and(|s| s.contains(['\0', '\n']))
            {
                return Err(format!(
                    "CLDR currency entry for {code_str} in {locale_name} contains control delimiter"
                )
                .into());
            }
            if !entries.is_empty() {
                entries.push('\n');
            }
            entries.push_str(code_str);
            entries.push('\0');
            entries.push_str(display_name);
            entries.push('\0');
            if let Some(s) = short {
                entries.push_str(s);
            }
            entries.push('\0');
            if let Some(n) = narrow {
                entries.push_str(n);
            }
        }
        if !entries.is_empty() {
            result.insert(
                locale,
                CurrencyDisplayNames {
                    entries: Cow::Owned(entries),
                },
            );
        }
    }

    Ok(result)
}

fn range_pattern_infix(pattern: &str) -> Result<String, Box<dyn Error>> {
    let Some(after_start) = pattern.strip_prefix("{0}") else {
        return Err(format!("number range pattern must start with {{0}}: {pattern:?}").into());
    };
    let Some(infix) = after_start.strip_suffix("{1}") else {
        return Err(format!("number range pattern must end with {{1}}: {pattern:?}").into());
    };
    if infix.is_empty() {
        return Err(
            format!("number range pattern must have a non-empty infix: {pattern:?}").into(),
        );
    }
    Ok(infix.to_owned())
}

#[derive(Debug)]
enum AccountingPatternItem {
    Literal(String),
    Number,
    Currency,
    MinusSign,
}

fn negative_accounting_pattern(
    pattern: &str,
) -> Result<Option<CurrencyAccountingPattern<'static>>, Box<dyn Error>> {
    let Some(negative) = split_negative_subpattern(pattern) else {
        return Ok(None);
    };
    let items = parse_accounting_subpattern(negative)?;
    let mut literals = vec![String::new()];
    let mut placeholders = Vec::new();
    for item in items {
        let placeholder = match item {
            AccountingPatternItem::Literal(literal) => {
                literals
                    .last_mut()
                    .expect("accounting patterns always have a literal slot")
                    .push_str(&literal);
                continue;
            }
            AccountingPatternItem::Number => AccountingPlaceholder::Number,
            AccountingPatternItem::Currency => AccountingPlaceholder::Currency,
            AccountingPatternItem::MinusSign => AccountingPlaceholder::MinusSign,
        };
        placeholders.push(placeholder);
        literals.push(String::new());
    }

    let order = match placeholders.as_slice() {
        [
            AccountingPlaceholder::Number,
            AccountingPlaceholder::Currency,
        ] => CurrencyAccountingPlaceholderOrder::NumberCurrency,
        [
            AccountingPlaceholder::Currency,
            AccountingPlaceholder::Number,
        ] => CurrencyAccountingPlaceholderOrder::CurrencyNumber,
        [
            AccountingPlaceholder::MinusSign,
            AccountingPlaceholder::Currency,
            AccountingPlaceholder::Number,
        ] => CurrencyAccountingPlaceholderOrder::MinusCurrencyNumber,
        [
            AccountingPlaceholder::MinusSign,
            AccountingPlaceholder::Number,
            AccountingPlaceholder::Currency,
        ] => CurrencyAccountingPlaceholderOrder::MinusNumberCurrency,
        [
            AccountingPlaceholder::Currency,
            AccountingPlaceholder::MinusSign,
            AccountingPlaceholder::Number,
        ] => CurrencyAccountingPlaceholderOrder::CurrencyMinusNumber,
        [
            AccountingPlaceholder::Currency,
            AccountingPlaceholder::Number,
            AccountingPlaceholder::MinusSign,
        ] => CurrencyAccountingPlaceholderOrder::CurrencyNumberMinus,
        [
            AccountingPlaceholder::Number,
            AccountingPlaceholder::MinusSign,
            AccountingPlaceholder::Currency,
        ] => CurrencyAccountingPlaceholderOrder::NumberMinusCurrency,
        [
            AccountingPlaceholder::Number,
            AccountingPlaceholder::Currency,
            AccountingPlaceholder::MinusSign,
        ] => CurrencyAccountingPlaceholderOrder::NumberCurrencyMinus,
        _ => {
            return Err(format!(
                "unsupported accounting placeholder order in pattern {negative:?}: {placeholders:?}"
            )
            .into());
        }
    };
    let mut literals = literals.into_iter();
    let prefix = literals.next().unwrap_or_default();
    let infix = literals.next().unwrap_or_default();
    let (second_infix, suffix) = if placeholders.len() == 3 {
        (
            literals.next().unwrap_or_default(),
            literals.next().unwrap_or_default(),
        )
    } else {
        (String::new(), literals.next().unwrap_or_default())
    };
    Ok(Some(CurrencyAccountingPattern {
        prefix: Cow::Owned(prefix),
        infix: Cow::Owned(infix),
        second_infix: Cow::Owned(second_infix),
        suffix: Cow::Owned(suffix),
        order,
    }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AccountingPlaceholder {
    Number,
    Currency,
    MinusSign,
}

fn split_negative_subpattern(pattern: &str) -> Option<&str> {
    let mut quoted = false;
    let mut chars = pattern.char_indices().peekable();
    while let Some((index, character)) = chars.next() {
        if character == '\'' {
            if chars.peek().is_some_and(|(_, next)| *next == '\'') {
                chars.next();
            } else {
                quoted = !quoted;
            }
        } else if character == ';' && !quoted {
            return pattern.get(index + character.len_utf8()..);
        }
    }
    None
}

fn parse_accounting_subpattern(
    pattern: &str,
) -> Result<Vec<AccountingPatternItem>, Box<dyn Error>> {
    fn push_literal(items: &mut Vec<AccountingPatternItem>, character: char) {
        if let Some(AccountingPatternItem::Literal(literal)) = items.last_mut() {
            literal.push(character);
        } else {
            items.push(AccountingPatternItem::Literal(character.to_string()));
        }
    }

    let mut items = Vec::new();
    let mut chars = pattern.chars().peekable();
    let mut quoted = false;
    while let Some(character) = chars.next() {
        if character == '\'' {
            if chars.peek() == Some(&'\'') {
                chars.next();
                push_literal(&mut items, '\'');
            } else {
                quoted = !quoted;
            }
            continue;
        }
        if quoted {
            push_literal(&mut items, character);
            continue;
        }

        match character {
            '¤' => {
                while chars.peek() == Some(&'¤') {
                    chars.next();
                }
                items.push(AccountingPatternItem::Currency);
            }
            '-' => items.push(AccountingPatternItem::MinusSign),
            '#' | '0' | '@' => {
                while chars
                    .peek()
                    .is_some_and(|next| matches!(next, '#' | '0' | '@' | '.' | ',' | 'E' | '+'))
                {
                    chars.next();
                }
                items.push(AccountingPatternItem::Number);
            }
            _ => push_literal(&mut items, character),
        }
    }
    if quoted {
        return Err("unclosed quote in CLDR accounting pattern".into());
    }
    Ok(items)
}

fn cldr_archive_path() -> Result<PathBuf, Box<dyn Error>> {
    let tag = SourceDataProvider::TESTED_CLDR_TAG;
    let relative_path = format!(
        "github.com/unicode-org/cldr-json/releases/download/{tag}/cldr-{tag}-json-full.zip"
    );
    let cache_root = std::env::var_os("ICU4X_SOURCE_CACHE").map_or_else(
        || std::env::temp_dir().join("icu4x-source-cache"),
        PathBuf::from,
    );
    let archive_path = cache_root.join(relative_path);
    if archive_path.exists() {
        return Ok(archive_path);
    }

    let url = format!(
        "https://github.com/unicode-org/cldr-json/releases/download/{tag}/cldr-{tag}-json-full.zip"
    );
    log::info!("Downloading supplemental number-format data from {url}");
    let response = ureq::get(&url)
        .call()
        .map_err(|error| io::Error::other(format!("failed to download CLDR: {error}")))?;
    let mut reader = response.into_body().into_reader();
    fs::create_dir_all(
        archive_path
            .parent()
            .expect("the CLDR cache path has a parent"),
    )?;
    let partial_path = archive_path.with_extension(format!("{}.partial", std::process::id()));
    let result = (|| -> io::Result<()> {
        let mut writer = BufWriter::new(File::create(&partial_path)?);
        io::copy(&mut reader, &mut writer)?;
        io::Write::flush(&mut writer)?;
        drop(writer);
        fs::rename(&partial_path, &archive_path)
    })();
    if let Err(error) = result {
        let _unused = fs::remove_file(&partial_path);
        return Err(error.into());
    }
    Ok(archive_path)
}

fn load_unit_patterns(
    archive: &mut ZipArchive<File>,
) -> Result<
    HashMap<DataIdentifierCow<'static>, boa_icu_data::UnitsDisplayNames<'static>>,
    Box<dyn Error>,
> {
    let mut unit_patterns = HashMap::new();
    for index in 0..archive.len() {
        let name = archive.by_index_raw(index)?.name()?.into_owned();
        let Some(locale_name) = name
            .strip_prefix("cldr-units-full/main/")
            .and_then(|n| n.strip_suffix("/units.json"))
        else {
            continue;
        };
        let locale = if locale_name == "root" {
            DataLocale::default()
        } else {
            DataLocale::try_from_str(locale_name)?
        };
        let resource: serde_json::Value = serde_json::from_reader(archive.by_index(index)?)?;
        let main = resource
            .get("main")
            .and_then(serde_json::Value::as_object)
            .ok_or("invalid CLDR unit resource")?;
        let entry = main.get(locale_name).ok_or("CLDR unit locale mismatch")?;
        for width in ["long", "short", "narrow"] {
            let units = entry
                .get("units")
                .and_then(|u| u.get(width))
                .and_then(serde_json::Value::as_object)
                .ok_or("missing CLDR unit width")?;
            for (key, value) in units {
                let Some((_, unit)) = key.split_once('-') else {
                    continue;
                };
                let attribute = format!("{width}-{unit}");
                if !super::is_sanctioned_unit_attribute(&attribute) {
                    continue;
                }
                unit_patterns.insert(
                    DataIdentifierCow::from_owned(
                        DataMarkerAttributes::try_from_str(&attribute)
                            .map_err(|_| "invalid CLDR unit attribute")?
                            .to_owned(),
                        locale,
                    ),
                    parse_unit_patterns(value)?,
                );
            }
        }
    }
    Ok(unit_patterns)
}

fn parse_unit_patterns(
    value: &serde_json::Value,
) -> Result<boa_icu_data::UnitsDisplayNames<'static>, Box<dyn Error>> {
    use icu_pattern::{PatternString, SinglePlaceholder};
    use icu_plurals::PluralElements;
    let parse = |key: &str| -> Result<Option<PatternString<SinglePlaceholder>>, serde_json::Error> {
        value
            .get(key)
            .cloned()
            .map(serde_json::from_value)
            .transpose()
    };
    let other = parse("unitPattern-count-other")?.ok_or("unit has no other plural pattern")?;
    let zero = parse("unitPattern-count-zero")?;
    let one = parse("unitPattern-count-one")?;
    let two = parse("unitPattern-count-two")?;
    let few = parse("unitPattern-count-few")?;
    let many = parse("unitPattern-count-many")?;
    let explicit_zero = parse("displayName-count-0")?;
    let explicit_one = parse("displayName-count-1")?;
    Ok(PluralElements::new(&*other)
        .with_zero_value(zero.as_deref())
        .with_one_value(one.as_deref())
        .with_two_value(two.as_deref())
        .with_few_value(few.as_deref())
        .with_many_value(many.as_deref())
        .with_explicit_zero_value(explicit_zero.as_deref())
        .with_explicit_one_value(explicit_one.as_deref())
        .into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbols<'a>(
        data: &'a SupplementalNumberData,
        locale: &str,
        numbering_system: &str,
    ) -> &'a NumberSpecialSymbols<'static> {
        let locale = DataLocale::try_from_str(locale).unwrap();
        let attributes = DataMarkerAttributes::try_from_str(numbering_system)
            .unwrap()
            .to_owned();
        data.special_symbols()
            .get(&DataIdentifierCow::from_owned(attributes, locale))
            .unwrap()
    }

    #[test]
    fn extracts_typed_accounting_patterns() {
        let data = SupplementalNumberData::load().unwrap();
        let en_symbols = symbols(&data, "en", "latn");
        assert_eq!(&*en_symbols.approximately_sign, "~");
        assert_eq!(&*en_symbols.exponential, "E");
        assert_eq!(&*en_symbols.range_separator, "–");
        let ar_symbols = symbols(&data, "ar", "arab");
        assert_eq!(&*ar_symbols.exponential, "أس");
        let pt_pt_symbols = symbols(&data, "pt-PT", "latn");
        assert_eq!(&*pt_pt_symbols.range_separator, " - ");

        let en = data
            .accounting_patterns()
            .get(&DataLocale::try_from_str("en").unwrap())
            .unwrap();
        let standard = en.standard.as_ref().unwrap();
        assert_eq!(
            standard.order,
            CurrencyAccountingPlaceholderOrder::CurrencyNumber
        );
        assert_eq!((&*standard.prefix, &*standard.suffix), ("(", ")"));

        let pt = data
            .accounting_patterns()
            .get(&DataLocale::try_from_str("pt").unwrap())
            .unwrap();
        assert!(pt.standard.is_none());
    }
}

#[cfg(test)]
mod unit_pattern_tests {
    use super::*;

    #[test]
    fn requires_other_plural_pattern_and_valid_placeholders() {
        assert!(
            parse_unit_patterns(&serde_json::json!({"unitPattern-count-one": "{0} byte"})).is_err()
        );
        assert!(
            parse_unit_patterns(&serde_json::json!({"unitPattern-count-other": "{0 bytes"}))
                .is_err()
        );
    }

    #[test]
    fn preserves_plural_categories_and_literal_patterns() {
        use icu_plurals::{PluralRules, PluralRulesPreferences};
        use writeable::Writeable;
        let patterns = parse_unit_patterns(&serde_json::json!({
            "unitPattern-count-one": "{0} byte",
            "unitPattern-count-other": "{0} bytes",
            "displayName-count-0": "no bytes"
        }))
        .unwrap();
        let rules =
            PluralRules::try_new_cardinal(PluralRulesPreferences::from(icu_locale::locale!("en")))
                .unwrap();
        assert_eq!(
            patterns
                .get(1.into(), &rules)
                .interpolate(["1"])
                .write_to_string(),
            "1 byte"
        );
        assert_eq!(
            patterns
                .get(2.into(), &rules)
                .interpolate(["2"])
                .write_to_string(),
            "2 bytes"
        );
        assert_eq!(
            patterns
                .get(0.into(), &rules)
                .interpolate(["0"])
                .write_to_string(),
            "no bytes"
        );
    }
}
