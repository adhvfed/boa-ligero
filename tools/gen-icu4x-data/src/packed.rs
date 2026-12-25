//! CLDR resources that the engine reads as packed `<key>\t<value>` lines.

use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap},
    error::Error,
    fs::File,
};

use boa_icu_data::{CurrencyNames, DateTimePatterns};
use icu_provider::DataLocale;
use serde_json::{Map, Value};
use zip::ZipArchive;

const GREGORIAN: (&str, &str) = ("cldr-dates-full/main/", "/ca-gregorian.json");
const CURRENCIES: (&str, &str) = ("cldr-numbers-full/main/", "/currencies.json");
const NUMBERS: (&str, &str) = ("cldr-numbers-full/main/", "/numbers.json");

const STYLES: [&str; 4] = ["full", "long", "medium", "short"];

/// The `appendItems` that a field of `Intl.DateTimeFormat` can need.
const APPEND_ITEMS: [&str; 10] = [
    "Era",
    "Year",
    "Month",
    "Day-Of-Week",
    "Day",
    "Hour",
    "Minute",
    "Second",
    "Timezone",
    "Week",
];

fn push(lines: &mut String, key: &str, value: &str) {
    lines.push_str(key);
    lines.push('\t');
    lines.push_str(value);
    lines.push('\n');
}

/// Reads one file of each locale, and hands over the locale's own object.
fn for_each_locale(
    archive: &mut ZipArchive<File>,
    (prefix, suffix): (&str, &str),
    mut read: impl FnMut(DataLocale, &Value) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    for index in 0..archive.len() {
        let file_name = archive.by_index_raw(index)?.name()?.into_owned();
        let Some(name) = file_name
            .strip_prefix(prefix)
            .and_then(|name| name.strip_suffix(suffix))
        else {
            continue;
        };
        let locale = if name == "root" {
            DataLocale::default()
        } else {
            DataLocale::try_from_str(name)?
        };
        let resource: Value = serde_json::from_reader(archive.by_index(index)?)?;
        read(locale, &resource["main"][name]).map_err(|error| format!("{file_name}: {error}"))?;
    }
    Ok(())
}

fn object<'a>(parent: &'a Value, key: &str) -> Result<&'a Map<String, Value>, String> {
    parent[key]
        .as_object()
        .ok_or_else(|| format!("{key} is missing"))
}

/// A pattern is a string, or an object that also names a numbering system.
fn pattern(value: &Value) -> Option<&str> {
    value.as_str().or_else(|| value["_value"].as_str())
}

/// Writes the four styles of `formats` as `<kind>/<style>` entries.
fn push_styles(lines: &mut String, kind: &str, formats: &Value) -> Result<(), String> {
    for style in STYLES {
        let pattern =
            pattern(&formats[style]).ok_or_else(|| format!("{kind}/{style} is missing"))?;
        push(lines, &format!("{kind}/{style}"), pattern);
    }
    Ok(())
}

pub(crate) fn load_date_time_patterns(
    archive: &mut ZipArchive<File>,
) -> Result<HashMap<DataLocale, DateTimePatterns<'static>>, Box<dyn Error>> {
    let mut by_locale = HashMap::new();
    for_each_locale(archive, GREGORIAN, |locale, resource| {
        let gregorian = &resource["dates"]["calendars"]["gregorian"];
        let joined = &gregorian["dateTimeFormats"];

        let mut available = String::new();
        for (skeleton, value) in object(joined, "availableFormats")? {
            // Alternatives (`-alt-ascii`) and plural forms (`-count-one`).
            if skeleton.contains('-') {
                continue;
            }
            let value = value.as_str().ok_or("a skeleton without a pattern")?;
            push(&mut available, skeleton, value);
        }

        let mut other = String::new();
        push_styles(&mut other, "date", &gregorian["dateFormats"])?;
        push_styles(&mut other, "time", &gregorian["timeFormats"])?;
        push_styles(
            &mut other,
            "at",
            &gregorian["dateTimeFormats-atTime"]["standard"],
        )?;
        let append = object(joined, "appendItems")?;
        for item in APPEND_ITEMS {
            let pattern = append[item]
                .as_str()
                .ok_or("an append item without a pattern")?;
            push(&mut other, &format!("append/{item}"), pattern);
        }

        by_locale.insert(
            locale,
            DateTimePatterns {
                available: Cow::Owned(available),
                other: Cow::Owned(other),
            },
        );
        Ok(())
    })?;
    Ok(by_locale)
}

/// Writes the `other` form under `key`, and the forms that differ from it
/// under `<key>/<category>`.
fn push_plurals(
    lines: &mut String,
    key: &str,
    forms: &Map<String, Value>,
    prefix: &str,
    fallback: Option<&str>,
) -> Result<(), String> {
    let form = |category: &str| forms.get(&format!("{prefix}{category}"))?.as_str();
    let other = form("other")
        .or(fallback)
        .ok_or_else(|| format!("{key} has no `other` form"))?;
    push(lines, key, other);
    for category in ["zero", "one", "two", "few", "many"] {
        if let Some(value) = form(category)
            && value != other
        {
            push(lines, &format!("{key}/{category}"), value);
        }
    }
    Ok(())
}

/// The currencies of a locale, by whether it writes them with a symbol or
/// with their code.
#[derive(Default)]
struct CurrencySymbols {
    with_symbol: BTreeSet<String>,
    without_symbol: BTreeSet<String>,
}

/// The codes that `locale` writes although its language or the root locale has
/// a symbol. ICU4X leaves these out, and would find the symbol.
fn codes_without_symbol(
    symbols: &HashMap<DataLocale, CurrencySymbols>,
    locale: DataLocale,
) -> String {
    let mut language = DataLocale::default();
    language.language = locale.language;
    let codes: Vec<&str> = symbols.get(&locale).map_or_else(Vec::new, |own| {
        let is_inherited = |code: &&String| {
            [DataLocale::default(), language]
                .iter()
                .filter_map(|parent| symbols.get(parent))
                .any(|parent| parent.with_symbol.contains(*code))
        };
        let codes = own.without_symbol.iter().filter(is_inherited);
        codes.map(String::as_str).collect()
    });
    codes.join(" ")
}

pub(crate) fn load_currency_names(
    archive: &mut ZipArchive<File>,
) -> Result<HashMap<DataLocale, CurrencyNames<'static>>, Box<dyn Error>> {
    let mut names_by_locale = HashMap::new();
    let mut symbols_by_locale: HashMap<DataLocale, CurrencySymbols> = HashMap::new();
    for_each_locale(archive, CURRENCIES, |locale, resource| {
        let mut names = String::new();
        let symbols = symbols_by_locale.entry(locale).or_default();
        for (code, currency) in object(&resource["numbers"], "currencies")? {
            match currency["symbol"].as_str() {
                Some(symbol) if symbol != code => symbols.with_symbol.insert(code.clone()),
                _ => symbols.without_symbol.insert(code.clone()),
            };
            let forms = currency.as_object().ok_or("a currency without names")?;
            let display_name = currency["displayName"].as_str();
            // A currency without a name is written as its code.
            if display_name.is_some_and(|name| name != code) {
                push_plurals(&mut names, code, forms, "displayName-count-", display_name)?;
            }
        }
        names_by_locale.insert(locale, names);
        Ok(())
    })?;

    let mut by_locale = HashMap::new();
    for_each_locale(archive, NUMBERS, |locale, resource| {
        let numbers = &resource["numbers"];
        let system = numbers["defaultNumberingSystem"]
            .as_str()
            .ok_or("no default numbering system")?;
        let formats = object(numbers, &format!("currencyFormats-numberSystem-{system}"))?;
        let mut patterns = String::new();
        push_plurals(
            &mut patterns,
            "pattern",
            formats,
            "unitPattern-count-",
            Some("{0} {1}"),
        )?;
        by_locale.insert(
            locale,
            CurrencyNames {
                names: Cow::Owned(names_by_locale.remove(&locale).unwrap_or_default()),
                patterns: Cow::Owned(patterns),
                without_symbol: Cow::Owned(codes_without_symbol(&symbols_by_locale, locale)),
            },
        );
        Ok(())
    })?;
    Ok(by_locale)
}
