//! Helper data and CLDR queries for ECMA-402 `Intl.Locale` info methods.

use std::rc::Rc;

use crate::{
    JsResult, JsString,
    builtins::intl::{Collator, collator},
    context::icu::IntlProvider,
    js_string,
};
use icu_calendar::{
    types::Weekday,
    week::{WeekInformation, WeekPreferences},
};
use icu_datetime::{
    DateTimeFormatter, DateTimeFormatterPreferences, input::Time, options::TimePrecision,
};
use icu_decimal::preferences::NumberingSystem;
use icu_locale::{
    Direction, LanguageIdentifier, Locale, LocaleExpander,
    extensions::unicode::{Key, Value, key},
    subtags::{Language, Region, Variants, language, region, script},
};
use writeable::Writeable;

use super::LocaleData;

/// Extracts the region prefix from a Unicode subdivision keyword (`"rg"` or `"sd"`).
fn subdivision_region(loc: &Locale, keyword: Key) -> Option<Region> {
    let val = loc.extensions.unicode.keywords.get(&keyword)?;
    let s = val.to_string();
    let bytes = s.as_bytes();
    let prefix = if bytes.len() >= 3 && bytes[0..3].iter().all(u8::is_ascii_digit) {
        &s[..3]
    } else if bytes.len() >= 2 && bytes[0..2].iter().all(u8::is_ascii_alphabetic) {
        &s[..2]
    } else {
        return None;
    };
    prefix.parse::<Region>().ok()
}

/// Implements ECMA-402 `RegionPreference ( locale )`.
fn region_preference(loc: &Locale, expander: &LocaleExpander) -> Region {
    if let Some(rg_override) = subdivision_region(loc, key!("rg")) {
        return rg_override;
    }
    if let Some(reg) = loc.id.region {
        return reg;
    }
    if let Some(sd_region) = subdivision_region(loc, key!("sd")) {
        return sd_region;
    }
    let mut id = loc.id.clone();
    expander.maximize(&mut id);
    if id.language.is_unknown() {
        id.language = language!("en");
        id.script.get_or_insert(script!("Latn"));
        id.region.get_or_insert(region!("US"));
    }
    id.region.unwrap_or(region!("001"))
}

/// Returns the CLDR preferred calendar identifiers for `loc` when no explicit `-u-ca-`
/// keyword is present.
pub(super) fn preferred_calendars(
    loc: &Locale,
    expander: &LocaleExpander,
) -> &'static [&'static str] {
    let reg = region_preference(loc, expander);

    match reg.as_str() {
        "TH" => &["buddhist", "gregory"],
        "SA" => &["islamic-umalqura", "gregory"],
        "AE" | "BH" | "DZ" | "EG" | "EH" | "IQ" | "JO" | "KW" | "LB" | "LY" | "MA" | "MR"
        | "OM" | "PS" | "QA" | "SD" | "SY" | "TN" | "YE" => {
            &["gregory", "islamic-civil", "islamic-tbla"]
        }
        "AF" | "IR" => &["persian", "gregory", "islamic-civil", "islamic-tbla"],
        "CN" | "CX" | "HK" | "MO" | "SG" => &["gregory", "chinese"],
        "TW" => &["gregory", "roc", "chinese"],
        "ET" => &["gregory", "ethiopic"],
        "IL" => &["gregory", "hebrew"],
        "IN" => &["gregory", "indian"],
        "JP" => &["gregory", "japanese"],
        "KR" => &["gregory", "dangi"],
        _ => &["gregory"],
    }
}

/// `CollationsOfLocale` uses prefix matching without host locale fallback.
/// Extended languages use the same unknown ICU language as und.
pub(super) fn preferred_collations(loc: &Locale, provider: &IntlProvider) -> Rc<[JsString]> {
    if !loc.id.language.is_unknown()
        && let Some(found) =
            super::lookup_matching_locale_by_prefix::<Collator>([loc.id.clone().into()], provider)
    {
        return collator::supported_collations(&[found.id], provider)
            .map(|co| js_string!(co))
            .collect();
    }
    [js_string!("emoji"), js_string!("eor")].into()
}

/// Minimal `PartsWrite` sink that detects whether a formatted midnight time has a
/// `dayPeriod` and whether its `hour` is zero (`h11` vs `h12` vs `h23`).
#[derive(Default)]
struct HourCycleProbe {
    in_hour: bool,
    has_day_period: bool,
    hour_text: String,
}

impl core::fmt::Write for HourCycleProbe {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        if self.in_hour {
            self.hour_text.push_str(s);
        }
        Ok(())
    }
}

impl writeable::PartsWrite for HourCycleProbe {
    type SubPartsWrite = Self;

    fn with_part(
        &mut self,
        part: writeable::Part,
        mut f: impl FnMut(&mut Self::SubPartsWrite) -> core::fmt::Result,
    ) -> core::fmt::Result {
        if part == icu_datetime::parts::DAY_PERIOD {
            self.has_day_period = true;
            return f(self);
        }
        if part == icu_datetime::parts::HOUR {
            let prev = self.in_hour;
            self.in_hour = true;
            let res = f(self);
            self.in_hour = prev;
            return res;
        }
        f(self)
    }
}

/// Detects the preferred hour cycle for `loc` from bundled CLDR datetime patterns.
pub(super) fn preferred_hour_cycle(loc: &Locale, provider: &IntlProvider) -> &'static str {
    let mut query_loc = loc.clone();
    if let Ok(expander) = provider.locale_expander() {
        let reg = region_preference(loc, expander);
        if reg == region!("001") {
            return "h23";
        }
        query_loc.id.region = Some(reg);
    }
    query_loc.extensions.unicode.keywords.remove(key!("rg"));
    query_loc.extensions.unicode.keywords.remove(key!("sd"));

    let mut prefs = DateTimeFormatterPreferences::from(&query_loc);
    prefs.hour_cycle = None;
    prefs.numbering_system = NumberingSystem::try_from(
        Value::try_from_str("latn").expect("'latn' is a valid BCP 47 value"),
    )
    .ok();

    let fieldset = icu_datetime::fieldsets::T::short().with_time_precision(TimePrecision::Hour);
    let Ok(formatter) = DateTimeFormatter::try_new_with_buffer_provider(
        provider.erased_provider(),
        prefs,
        fieldset,
    ) else {
        return "h12";
    };

    let Ok(midnight) = Time::try_new(0, 0, 0, 0) else {
        return "h12";
    };
    let mut probe = HourCycleProbe::default();
    if formatter
        .format(&midnight)
        .write_to_parts(&mut probe)
        .is_err()
    {
        return "h12";
    }

    if !probe.has_day_period {
        "h23"
    } else if probe.hour_text == "0" || probe.hour_text == "00" {
        "h11"
    } else {
        "h12"
    }
}

/// Returns `"rtl"`, `"ltr"`, or `None` for `data` per ECMA-402 `TextDirectionOfLocale`.
pub(super) fn text_direction(
    data: &LocaleData,
    provider: &IntlProvider,
) -> JsResult<Option<&'static str>> {
    let resolved_script = if let Some(sc) = data.locale.id.script {
        sc
    } else if data.extended_language.is_some() {
        return Ok(None);
    } else {
        let mut id = data.locale.id.clone();
        let expander = provider.locale_expander()?;
        expander.maximize(&mut id);
        if id.language.is_unknown() {
            id.language = language!("en");
            id.script.get_or_insert(script!("Latn"));
            id.region.get_or_insert(region!("US"));
        }
        let Some(sc) = id.script else {
            return Ok(None);
        };
        sc
    };

    let script_only = LanguageIdentifier {
        language: Language::UNKNOWN,
        script: Some(resolved_script),
        region: None,
        variants: Variants::default(),
    };
    let directionality = provider.locale_directionality()?;
    Ok(match directionality.get(&script_only) {
        Some(Direction::RightToLeft) => Some("rtl"),
        Some(Direction::LeftToRight) => Some("ltr"),
        _ => None,
    })
}

/// Returns the CLDR native numbering system for `loc` when a locale defines a secondary
/// native numbering system alongside its default.
pub(super) fn native_numbering_system(loc: &Locale) -> Option<&'static str> {
    if loc.id.region.is_some() {
        return None;
    }
    match loc.id.language.as_str() {
        "ar" => Some("arab"),
        "hi" | "sa" => Some("deva"),
        "fa" | "ps" | "ur" => Some("arabext"),
        "bn" | "as" => Some("beng"),
        "gu" => Some("gujr"),
        "kn" => Some("knda"),
        "ml" => Some("mlym"),
        "or" => Some("orya"),
        "pa" => Some("guru"),
        "ta" => Some("tamldec"),
        "te" => Some("telu"),
        "th" => Some("thai"),
        "lo" => Some("laoo"),
        "km" => Some("khmr"),
        "my" => Some("mymr"),
        "bo" | "dz" => Some("tibt"),
        _ => None,
    }
}

const fn weekday_to_number(day: Weekday) -> u8 {
    match day {
        Weekday::Monday => 1,
        Weekday::Tuesday => 2,
        Weekday::Wednesday => 3,
        Weekday::Thursday => 4,
        Weekday::Friday => 5,
        Weekday::Saturday => 6,
        Weekday::Sunday => 7,
    }
}

/// Returns `(first_day, weekend_days)` for `loc` per ECMA-402 `WeekInfoOfLocale`.
pub(super) fn week_info(loc: &Locale, provider: &IntlProvider) -> JsResult<(u8, Vec<u8>)> {
    let mut query_loc = loc.clone();
    let expander = provider.locale_expander()?;
    query_loc.id.region = Some(region_preference(loc, expander));
    query_loc.extensions.unicode.keywords.remove(key!("rg"));
    query_loc.extensions.unicode.keywords.remove(key!("sd"));

    let prefs = WeekPreferences::from(&query_loc);
    let info =
        WeekInformation::try_new_with_buffer_provider(provider.erased_provider(), prefs).ok();

    let (first_day, weekend) = if let Some(info) = info {
        let mut weekend: Vec<u8> = info.weekend().map(weekday_to_number).collect();
        weekend.sort_unstable();
        weekend.dedup();
        (weekday_to_number(info.first_weekday), weekend)
    } else {
        let first_day = match loc
            .extensions
            .unicode
            .keywords
            .get(&key!("fw"))
            .map(ToString::to_string)
            .as_deref()
        {
            Some("tue") => 2,
            Some("wed") => 3,
            Some("thu") => 4,
            Some("fri") => 5,
            Some("sat") => 6,
            Some("sun") => 7,
            _ => 1,
        };
        (first_day, vec![6, 7])
    };

    Ok((first_day, weekend))
}

/// Returns the sorted IANA time zone identifiers in common use for `region`.
pub(super) fn time_zones_for_region(reg: Region) -> &'static [&'static str] {
    REGION_TIME_ZONES
        .binary_search_by_key(&reg.as_str(), |(code, _)| *code)
        .map_or(&[], |idx| REGION_TIME_ZONES[idx].1)
}

/// Sorted mapping of ISO 3166-1 / UN M.49 region codes to sorted IANA time zone identifiers
/// (derived from IANA tzdb `zone.tab`).
const REGION_TIME_ZONES: &[(&str, &[&str])] = &[
    ("001", &["UTC"]),
    ("AD", &["Europe/Andorra"]),
    ("AE", &["Asia/Dubai"]),
    ("AF", &["Asia/Kabul"]),
    ("AG", &["America/Antigua"]),
    ("AI", &["America/Anguilla"]),
    ("AL", &["Europe/Tirane"]),
    ("AM", &["Asia/Yerevan"]),
    ("AO", &["Africa/Luanda"]),
    (
        "AQ",
        &[
            "Antarctica/Casey",
            "Antarctica/Davis",
            "Antarctica/DumontDUrville",
            "Antarctica/Mawson",
            "Antarctica/McMurdo",
            "Antarctica/Palmer",
            "Antarctica/Rothera",
            "Antarctica/Syowa",
            "Antarctica/Troll",
            "Antarctica/Vostok",
        ],
    ),
    (
        "AR",
        &[
            "America/Argentina/Buenos_Aires",
            "America/Argentina/Catamarca",
            "America/Argentina/Cordoba",
            "America/Argentina/Jujuy",
            "America/Argentina/La_Rioja",
            "America/Argentina/Mendoza",
            "America/Argentina/Rio_Gallegos",
            "America/Argentina/Salta",
            "America/Argentina/San_Juan",
            "America/Argentina/San_Luis",
            "America/Argentina/Tucuman",
            "America/Argentina/Ushuaia",
        ],
    ),
    ("AS", &["Pacific/Pago_Pago"]),
    ("AT", &["Europe/Vienna"]),
    (
        "AU",
        &[
            "Antarctica/Macquarie",
            "Australia/Adelaide",
            "Australia/Brisbane",
            "Australia/Broken_Hill",
            "Australia/Darwin",
            "Australia/Eucla",
            "Australia/Hobart",
            "Australia/Lindeman",
            "Australia/Lord_Howe",
            "Australia/Melbourne",
            "Australia/Perth",
            "Australia/Sydney",
        ],
    ),
    ("AW", &["America/Aruba"]),
    ("AX", &["Europe/Mariehamn"]),
    ("AZ", &["Asia/Baku"]),
    ("BA", &["Europe/Sarajevo"]),
    ("BB", &["America/Barbados"]),
    ("BD", &["Asia/Dhaka"]),
    ("BE", &["Europe/Brussels"]),
    ("BF", &["Africa/Ouagadougou"]),
    ("BG", &["Europe/Sofia"]),
    ("BH", &["Asia/Bahrain"]),
    ("BI", &["Africa/Bujumbura"]),
    ("BJ", &["Africa/Porto-Novo"]),
    ("BL", &["America/St_Barthelemy"]),
    ("BM", &["Atlantic/Bermuda"]),
    ("BN", &["Asia/Brunei"]),
    ("BO", &["America/La_Paz"]),
    ("BQ", &["America/Kralendijk"]),
    (
        "BR",
        &[
            "America/Araguaina",
            "America/Bahia",
            "America/Belem",
            "America/Boa_Vista",
            "America/Campo_Grande",
            "America/Cuiaba",
            "America/Eirunepe",
            "America/Fortaleza",
            "America/Maceio",
            "America/Manaus",
            "America/Noronha",
            "America/Porto_Velho",
            "America/Recife",
            "America/Rio_Branco",
            "America/Santarem",
            "America/Sao_Paulo",
        ],
    ),
    ("BS", &["America/Nassau"]),
    ("BT", &["Asia/Thimphu"]),
    ("BW", &["Africa/Gaborone"]),
    ("BY", &["Europe/Minsk"]),
    ("BZ", &["America/Belize"]),
    (
        "CA",
        &[
            "America/Atikokan",
            "America/Blanc-Sablon",
            "America/Cambridge_Bay",
            "America/Creston",
            "America/Dawson",
            "America/Dawson_Creek",
            "America/Edmonton",
            "America/Fort_Nelson",
            "America/Glace_Bay",
            "America/Goose_Bay",
            "America/Halifax",
            "America/Inuvik",
            "America/Iqaluit",
            "America/Moncton",
            "America/Rankin_Inlet",
            "America/Regina",
            "America/Resolute",
            "America/St_Johns",
            "America/Swift_Current",
            "America/Toronto",
            "America/Vancouver",
            "America/Whitehorse",
            "America/Winnipeg",
        ],
    ),
    ("CC", &["Indian/Cocos"]),
    ("CD", &["Africa/Kinshasa", "Africa/Lubumbashi"]),
    ("CF", &["Africa/Bangui"]),
    ("CG", &["Africa/Brazzaville"]),
    ("CH", &["Europe/Zurich"]),
    ("CI", &["Africa/Abidjan"]),
    ("CK", &["Pacific/Rarotonga"]),
    (
        "CL",
        &[
            "America/Coyhaique",
            "America/Punta_Arenas",
            "America/Santiago",
            "Pacific/Easter",
        ],
    ),
    ("CM", &["Africa/Douala"]),
    ("CN", &["Asia/Shanghai", "Asia/Urumqi"]),
    ("CO", &["America/Bogota"]),
    ("CR", &["America/Costa_Rica"]),
    ("CU", &["America/Havana"]),
    ("CV", &["Atlantic/Cape_Verde"]),
    ("CW", &["America/Curacao"]),
    ("CX", &["Indian/Christmas"]),
    ("CY", &["Asia/Famagusta", "Asia/Nicosia"]),
    ("CZ", &["Europe/Prague"]),
    ("DE", &["Europe/Berlin", "Europe/Busingen"]),
    ("DJ", &["Africa/Djibouti"]),
    ("DK", &["Europe/Copenhagen"]),
    ("DM", &["America/Dominica"]),
    ("DO", &["America/Santo_Domingo"]),
    ("DZ", &["Africa/Algiers"]),
    ("EC", &["America/Guayaquil", "Pacific/Galapagos"]),
    ("EE", &["Europe/Tallinn"]),
    ("EG", &["Africa/Cairo"]),
    ("EH", &["Africa/El_Aaiun"]),
    ("ER", &["Africa/Asmara"]),
    ("ES", &["Africa/Ceuta", "Atlantic/Canary", "Europe/Madrid"]),
    ("ET", &["Africa/Addis_Ababa"]),
    ("FI", &["Europe/Helsinki"]),
    ("FJ", &["Pacific/Fiji"]),
    ("FK", &["Atlantic/Stanley"]),
    (
        "FM",
        &["Pacific/Chuuk", "Pacific/Kosrae", "Pacific/Pohnpei"],
    ),
    ("FO", &["Atlantic/Faroe"]),
    ("FR", &["Europe/Paris"]),
    ("GA", &["Africa/Libreville"]),
    ("GB", &["Europe/London"]),
    ("GD", &["America/Grenada"]),
    ("GE", &["Asia/Tbilisi"]),
    ("GF", &["America/Cayenne"]),
    ("GG", &["Europe/Guernsey"]),
    ("GH", &["Africa/Accra"]),
    ("GI", &["Europe/Gibraltar"]),
    (
        "GL",
        &[
            "America/Danmarkshavn",
            "America/Nuuk",
            "America/Scoresbysund",
            "America/Thule",
        ],
    ),
    ("GM", &["Africa/Banjul"]),
    ("GN", &["Africa/Conakry"]),
    ("GP", &["America/Guadeloupe"]),
    ("GQ", &["Africa/Malabo"]),
    ("GR", &["Europe/Athens"]),
    ("GS", &["Atlantic/South_Georgia"]),
    ("GT", &["America/Guatemala"]),
    ("GU", &["Pacific/Guam"]),
    ("GW", &["Africa/Bissau"]),
    ("GY", &["America/Guyana"]),
    ("HK", &["Asia/Hong_Kong"]),
    ("HN", &["America/Tegucigalpa"]),
    ("HR", &["Europe/Zagreb"]),
    ("HT", &["America/Port-au-Prince"]),
    ("HU", &["Europe/Budapest"]),
    (
        "ID",
        &[
            "Asia/Jakarta",
            "Asia/Jayapura",
            "Asia/Makassar",
            "Asia/Pontianak",
        ],
    ),
    ("IE", &["Europe/Dublin"]),
    ("IL", &["Asia/Jerusalem"]),
    ("IM", &["Europe/Isle_of_Man"]),
    ("IN", &["Asia/Kolkata"]),
    ("IO", &["Indian/Chagos"]),
    ("IQ", &["Asia/Baghdad"]),
    ("IR", &["Asia/Tehran"]),
    ("IS", &["Atlantic/Reykjavik"]),
    ("IT", &["Europe/Rome"]),
    ("JE", &["Europe/Jersey"]),
    ("JM", &["America/Jamaica"]),
    ("JO", &["Asia/Amman"]),
    ("JP", &["Asia/Tokyo"]),
    ("KE", &["Africa/Nairobi"]),
    ("KG", &["Asia/Bishkek"]),
    ("KH", &["Asia/Phnom_Penh"]),
    (
        "KI",
        &["Pacific/Kanton", "Pacific/Kiritimati", "Pacific/Tarawa"],
    ),
    ("KM", &["Indian/Comoro"]),
    ("KN", &["America/St_Kitts"]),
    ("KP", &["Asia/Pyongyang"]),
    ("KR", &["Asia/Seoul"]),
    ("KW", &["Asia/Kuwait"]),
    ("KY", &["America/Cayman"]),
    (
        "KZ",
        &[
            "Asia/Almaty",
            "Asia/Aqtau",
            "Asia/Aqtobe",
            "Asia/Atyrau",
            "Asia/Oral",
            "Asia/Qostanay",
            "Asia/Qyzylorda",
        ],
    ),
    ("LA", &["Asia/Vientiane"]),
    ("LB", &["Asia/Beirut"]),
    ("LC", &["America/St_Lucia"]),
    ("LI", &["Europe/Vaduz"]),
    ("LK", &["Asia/Colombo"]),
    ("LR", &["Africa/Monrovia"]),
    ("LS", &["Africa/Maseru"]),
    ("LT", &["Europe/Vilnius"]),
    ("LU", &["Europe/Luxembourg"]),
    ("LV", &["Europe/Riga"]),
    ("LY", &["Africa/Tripoli"]),
    ("MA", &["Africa/Casablanca"]),
    ("MC", &["Europe/Monaco"]),
    ("MD", &["Europe/Chisinau"]),
    ("ME", &["Europe/Podgorica"]),
    ("MF", &["America/Marigot"]),
    ("MG", &["Indian/Antananarivo"]),
    ("MH", &["Pacific/Kwajalein", "Pacific/Majuro"]),
    ("MK", &["Europe/Skopje"]),
    ("ML", &["Africa/Bamako"]),
    ("MM", &["Asia/Yangon"]),
    ("MN", &["Asia/Hovd", "Asia/Ulaanbaatar"]),
    ("MO", &["Asia/Macau"]),
    ("MP", &["Pacific/Saipan"]),
    ("MQ", &["America/Martinique"]),
    ("MR", &["Africa/Nouakchott"]),
    ("MS", &["America/Montserrat"]),
    ("MT", &["Europe/Malta"]),
    ("MU", &["Indian/Mauritius"]),
    ("MV", &["Indian/Maldives"]),
    ("MW", &["Africa/Blantyre"]),
    (
        "MX",
        &[
            "America/Bahia_Banderas",
            "America/Cancun",
            "America/Chihuahua",
            "America/Ciudad_Juarez",
            "America/Hermosillo",
            "America/Matamoros",
            "America/Mazatlan",
            "America/Merida",
            "America/Mexico_City",
            "America/Monterrey",
            "America/Ojinaga",
            "America/Tijuana",
        ],
    ),
    ("MY", &["Asia/Kuala_Lumpur", "Asia/Kuching"]),
    ("MZ", &["Africa/Maputo"]),
    ("NA", &["Africa/Windhoek"]),
    ("NC", &["Pacific/Noumea"]),
    ("NE", &["Africa/Niamey"]),
    ("NF", &["Pacific/Norfolk"]),
    ("NG", &["Africa/Lagos"]),
    ("NI", &["America/Managua"]),
    ("NL", &["Europe/Amsterdam"]),
    ("NO", &["Europe/Oslo"]),
    ("NP", &["Asia/Kathmandu"]),
    ("NR", &["Pacific/Nauru"]),
    ("NU", &["Pacific/Niue"]),
    ("NZ", &["Pacific/Auckland", "Pacific/Chatham"]),
    ("OM", &["Asia/Muscat"]),
    ("PA", &["America/Panama"]),
    ("PE", &["America/Lima"]),
    (
        "PF",
        &["Pacific/Gambier", "Pacific/Marquesas", "Pacific/Tahiti"],
    ),
    ("PG", &["Pacific/Bougainville", "Pacific/Port_Moresby"]),
    ("PH", &["Asia/Manila"]),
    ("PK", &["Asia/Karachi"]),
    ("PL", &["Europe/Warsaw"]),
    ("PM", &["America/Miquelon"]),
    ("PN", &["Pacific/Pitcairn"]),
    ("PR", &["America/Puerto_Rico"]),
    ("PS", &["Asia/Gaza", "Asia/Hebron"]),
    (
        "PT",
        &["Atlantic/Azores", "Atlantic/Madeira", "Europe/Lisbon"],
    ),
    ("PW", &["Pacific/Palau"]),
    ("PY", &["America/Asuncion"]),
    ("QA", &["Asia/Qatar"]),
    ("RE", &["Indian/Reunion"]),
    ("RO", &["Europe/Bucharest"]),
    ("RS", &["Europe/Belgrade"]),
    (
        "RU",
        &[
            "Asia/Anadyr",
            "Asia/Barnaul",
            "Asia/Chita",
            "Asia/Irkutsk",
            "Asia/Kamchatka",
            "Asia/Khandyga",
            "Asia/Krasnoyarsk",
            "Asia/Magadan",
            "Asia/Novokuznetsk",
            "Asia/Novosibirsk",
            "Asia/Omsk",
            "Asia/Sakhalin",
            "Asia/Srednekolymsk",
            "Asia/Tomsk",
            "Asia/Ust-Nera",
            "Asia/Vladivostok",
            "Asia/Yakutsk",
            "Asia/Yekaterinburg",
            "Europe/Astrakhan",
            "Europe/Kaliningrad",
            "Europe/Kirov",
            "Europe/Moscow",
            "Europe/Samara",
            "Europe/Saratov",
            "Europe/Ulyanovsk",
            "Europe/Volgograd",
        ],
    ),
    ("RW", &["Africa/Kigali"]),
    ("SA", &["Asia/Riyadh"]),
    ("SB", &["Pacific/Guadalcanal"]),
    ("SC", &["Indian/Mahe"]),
    ("SD", &["Africa/Khartoum"]),
    ("SE", &["Europe/Stockholm"]),
    ("SG", &["Asia/Singapore"]),
    ("SH", &["Atlantic/St_Helena"]),
    ("SI", &["Europe/Ljubljana"]),
    ("SJ", &["Arctic/Longyearbyen"]),
    ("SK", &["Europe/Bratislava"]),
    ("SL", &["Africa/Freetown"]),
    ("SM", &["Europe/San_Marino"]),
    ("SN", &["Africa/Dakar"]),
    ("SO", &["Africa/Mogadishu"]),
    ("SR", &["America/Paramaribo"]),
    ("SS", &["Africa/Juba"]),
    ("ST", &["Africa/Sao_Tome"]),
    ("SV", &["America/El_Salvador"]),
    ("SX", &["America/Lower_Princes"]),
    ("SY", &["Asia/Damascus"]),
    ("SZ", &["Africa/Mbabane"]),
    ("TC", &["America/Grand_Turk"]),
    ("TD", &["Africa/Ndjamena"]),
    ("TF", &["Indian/Kerguelen"]),
    ("TG", &["Africa/Lome"]),
    ("TH", &["Asia/Bangkok"]),
    ("TJ", &["Asia/Dushanbe"]),
    ("TK", &["Pacific/Fakaofo"]),
    ("TL", &["Asia/Dili"]),
    ("TM", &["Asia/Ashgabat"]),
    ("TN", &["Africa/Tunis"]),
    ("TO", &["Pacific/Tongatapu"]),
    ("TR", &["Europe/Istanbul"]),
    ("TT", &["America/Port_of_Spain"]),
    ("TV", &["Pacific/Funafuti"]),
    ("TW", &["Asia/Taipei"]),
    ("TZ", &["Africa/Dar_es_Salaam"]),
    ("UA", &["Europe/Kyiv", "Europe/Simferopol"]),
    ("UG", &["Africa/Kampala"]),
    ("UM", &["Pacific/Midway", "Pacific/Wake"]),
    (
        "US",
        &[
            "America/Adak",
            "America/Anchorage",
            "America/Boise",
            "America/Chicago",
            "America/Denver",
            "America/Detroit",
            "America/Indiana/Indianapolis",
            "America/Indiana/Knox",
            "America/Indiana/Marengo",
            "America/Indiana/Petersburg",
            "America/Indiana/Tell_City",
            "America/Indiana/Vevay",
            "America/Indiana/Vincennes",
            "America/Indiana/Winamac",
            "America/Juneau",
            "America/Kentucky/Louisville",
            "America/Kentucky/Monticello",
            "America/Los_Angeles",
            "America/Menominee",
            "America/Metlakatla",
            "America/New_York",
            "America/Nome",
            "America/North_Dakota/Beulah",
            "America/North_Dakota/Center",
            "America/North_Dakota/New_Salem",
            "America/Phoenix",
            "America/Sitka",
            "America/Yakutat",
            "Pacific/Honolulu",
        ],
    ),
    ("UY", &["America/Montevideo"]),
    ("UZ", &["Asia/Samarkand", "Asia/Tashkent"]),
    ("VA", &["Europe/Vatican"]),
    ("VC", &["America/St_Vincent"]),
    ("VE", &["America/Caracas"]),
    ("VG", &["America/Tortola"]),
    ("VI", &["America/St_Thomas"]),
    ("VN", &["Asia/Ho_Chi_Minh"]),
    ("VU", &["Pacific/Efate"]),
    ("WF", &["Pacific/Wallis"]),
    ("WS", &["Pacific/Apia"]),
    ("YE", &["Asia/Aden"]),
    ("YT", &["Indian/Mayotte"]),
    ("ZA", &["Africa/Johannesburg"]),
    ("ZM", &["Africa/Lusaka"]),
    ("ZW", &["Africa/Harare"]),
];
