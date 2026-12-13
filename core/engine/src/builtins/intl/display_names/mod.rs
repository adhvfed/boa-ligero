//! Boa's implementation of ECMAScript's `Intl.DisplayNames` builtin object.
//!
//! More information:
//!  - [ECMA-402 reference][spec]
//!  - [MDN documentation][mdn]
//!
//! [spec]: https://tc39.es/ecma402/#intl-displaynames-objects
//! [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/DisplayNames

use boa_gc::{Finalize, Trace};
use boa_icu_data::BoaDisplayNamesSupplementalV1;
use cow_utils::CowUtils;
use icu_experimental::{
    dimension::provider::currency::{
        displayname::CurrencyDisplaynameV1, symbols::CurrencySymbolsV1,
    },
    displaynames::{
        DisplayNamesOptions, DisplayNamesPreferences,
        multi::{LocaleDisplayNamesFormatter, RegionDisplayNames, ScriptDisplayNames},
        provider::LocaleNamesRegionV0,
    },
};
use icu_locale::{
    LanguageIdentifier, Locale,
    subtags::{Region, Script},
};
use icu_provider::{
    DataIdentifierBorrowed, DataLocale, DataMarkerAttributes, DataProvider, DataRequest,
    buf::AsDeserializingBufferProvider,
};

use crate::{
    Context, JsArgs, JsData, JsNativeError, JsResult, JsString, JsValue,
    builtins::{
        BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject,
        intl::options::EmptyPreferences,
        options::{get_option, get_options_object},
    },
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    js_string,
    object::{JsObject, ObjectInitializer, internal_methods::get_prototype_from_constructor},
    property::Attribute,
    realm::Realm,
    symbol::JsSymbol,
};

use super::{
    Service,
    locale::{canonicalize_locale_list, filter_locales, resolve_locale},
    options::IntlOptions,
};

mod options;
use options::{
    DisplayNamesFallback, DisplayNamesLanguageDisplay, DisplayNamesStyle, DisplayNamesType,
};

const VALID_DATE_TIME_FIELDS: &[&str] = &[
    "era",
    "year",
    "quarter",
    "month",
    "weekOfYear",
    "weekday",
    "day",
    "dayPeriod",
    "hour",
    "minute",
    "second",
    "timeZoneName",
];

#[derive(Debug, Trace, Finalize, JsData)]
// Safety: `DisplayNames` only contains non-traceable types.
#[boa_gc(unsafe_empty_trace)]
pub(crate) struct DisplayNames {
    locale: Locale,
    style: DisplayNamesStyle,
    typ: DisplayNamesType,
    fallback: DisplayNamesFallback,
    language_display: Option<DisplayNamesLanguageDisplay>,
}

impl Service for DisplayNames {
    type LangMarker = LocaleNamesRegionV0;

    type Preferences = EmptyPreferences;
}

impl IntrinsicObject for DisplayNames {
    fn init(realm: &Realm) {
        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .static_method(
                Self::supported_locales_of,
                js_string!("supportedLocalesOf"),
                1,
            )
            .property(
                JsSymbol::to_string_tag(),
                js_string!("Intl.DisplayNames"),
                Attribute::CONFIGURABLE,
            )
            .method(Self::of, js_string!("of"), 1)
            .method(Self::resolved_options, js_string!("resolvedOptions"), 0)
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for DisplayNames {
    const NAME: JsString = js_string!("DisplayNames");
}

impl BuiltInConstructor for DisplayNames {
    const CONSTRUCTOR_ARGUMENTS: usize = 2;
    const PROTOTYPE_STORAGE_SLOTS: usize = 3;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 1;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::display_names;

    /// Constructor [`Intl.DisplayNames ( locales, options )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DisplayNames
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. If NewTarget is undefined, throw a TypeError exception.
        if new_target.is_undefined() {
            return Err(JsNativeError::typ()
                .with_message("cannot call `Intl.DisplayNames` constructor without `new`")
                .into());
        }

        // 2. Let displayNames be ? OrdinaryCreateFromConstructor(NewTarget, "%Intl.DisplayNames.prototype%", ...).
        let proto = get_prototype_from_constructor(
            new_target,
            StandardConstructors::display_names,
            context,
        )?;

        let locales = args.get_or_undefined(0);
        let options = args.get_or_undefined(1);

        // 3. Let requestedLocales be ? CanonicalizeLocaleList(locales).
        let requested_locales = canonicalize_locale_list(locales, context)?;

        // 4. Set options to ? GetOptionsObject(options).
        let options = get_options_object(options)?;

        // 5-8. Let matcher be ? GetOption(options, "localeMatcher", string, « "lookup", "best fit" », "best fit").
        let matcher =
            get_option(&options, js_string!("localeMatcher"), context)?.unwrap_or_default();

        // 9. Let r be ResolveLocale(%Intl.DisplayNames%.[[AvailableLocales]], requestedLocales, opt, ...).
        let locale = resolve_locale::<Self>(
            requested_locales,
            &mut IntlOptions {
                matcher,
                ..Default::default()
            },
            context.intl_provider(),
        )?;

        // 10-11. Let style be ? GetOption(options, "style", string, « "narrow", "short", "long" », "long").
        let style = get_option(&options, js_string!("style"), context)?.unwrap_or_default();

        // 12-14. Let type be ? GetOption(options, "type", string, « "language", "region", "script", "currency", "calendar", "dateTimeField" », undefined).
        let Some(typ) = get_option::<DisplayNamesType>(&options, js_string!("type"), context)?
        else {
            return Err(JsNativeError::typ()
                .with_message("missing required `type` option for `Intl.DisplayNames`")
                .into());
        };

        // 15-16. Let fallback be ? GetOption(options, "fallback", string, « "code", "none" », "code").
        let fallback = get_option(&options, js_string!("fallback"), context)?.unwrap_or_default();

        // 24. Let languageDisplay be ? GetOption(options, "languageDisplay", string, « "dialect", "standard" », "dialect").
        let language_display_opt = get_option::<DisplayNamesLanguageDisplay>(
            &options,
            js_string!("languageDisplay"),
            context,
        )?
        .unwrap_or_default();

        // 25. If type is "language", set displayNames.[[LanguageDisplay]] to languageDisplay.
        let language_display = (typ == DisplayNamesType::Language).then_some(language_display_opt);

        Ok(JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            proto,
            Self {
                locale,
                style,
                typ,
                fallback,
                language_display,
            },
        )
        .into())
    }
}

impl DisplayNames {
    /// [`Intl.DisplayNames.supportedLocalesOf ( locales [ , options ] )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DisplayNames.supportedLocalesOf
    fn supported_locales_of(
        _: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let locales = args.get_or_undefined(0);
        let options = args.get_or_undefined(1);

        let requested_locales = canonicalize_locale_list(locales, context)?;
        filter_locales::<Self>(requested_locales, options, context).map(JsValue::from)
    }

    /// [`Intl.DisplayNames.prototype.resolvedOptions ( )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DisplayNames.prototype.resolvedOptions
    fn resolved_options(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let object = this.as_object();
        let display_names = object
            .as_ref()
            .and_then(JsObject::downcast_ref::<Self>)
            .ok_or_else(|| {
                JsNativeError::typ().with_message(
                    "`resolvedOptions` can only be called on an `Intl.DisplayNames` object",
                )
            })?;

        let locale = display_names.locale.to_string();
        let style = display_names.style.as_str();
        let typ = display_names.typ.as_str();
        let fallback = display_names.fallback.as_str();
        let language_display = display_names
            .language_display
            .map(DisplayNamesLanguageDisplay::as_str);
        drop(display_names);

        let mut init = ObjectInitializer::new(context);
        init.property(js_string!("locale"), js_string!(locale), Attribute::all())
            .property(js_string!("style"), js_string!(style), Attribute::all())
            .property(js_string!("type"), js_string!(typ), Attribute::all())
            .property(
                js_string!("fallback"),
                js_string!(fallback),
                Attribute::all(),
            );
        if let Some(ld) = language_display {
            init.property(
                js_string!("languageDisplay"),
                js_string!(ld),
                Attribute::all(),
            );
        }
        Ok(init.build().into())
    }

    /// [`Intl.DisplayNames.prototype.of ( code )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DisplayNames.prototype.of
    fn of(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let object = this.as_object();
        let display_names = object
            .as_ref()
            .and_then(JsObject::downcast_ref::<Self>)
            .ok_or_else(|| {
                JsNativeError::typ()
                    .with_message("`of` can only be called on an `Intl.DisplayNames` object")
            })?;

        let locale = display_names.locale.clone();
        let style = display_names.style;
        let typ = display_names.typ;
        let fallback = display_names.fallback;
        let language_display = display_names.language_display;
        drop(display_names);

        let code = args.get_or_undefined(0).to_string(context)?;
        let code_str = code.to_std_string_escaped();

        let canonical = canonical_code_for_display_names(typ, &code_str, context)?;

        let result = match typ {
            DisplayNamesType::Region => lookup_region(&locale, style, &canonical, context),
            DisplayNamesType::Script => lookup_script(&locale, style, &canonical, context),
            DisplayNamesType::Currency => lookup_currency(&locale, style, &canonical, context),
            DisplayNamesType::Language => lookup_language(
                &locale,
                style,
                language_display.unwrap_or_default(),
                fallback,
                &canonical,
                context,
            ),
            DisplayNamesType::Calendar => lookup_calendar(&locale, &canonical, context),
            DisplayNamesType::DateTimeField => {
                lookup_date_time_field(&locale, style, &canonical, context)
            }
        };

        if let Some(name) = result {
            return Ok(js_string!(name).into());
        }

        match fallback {
            DisplayNamesFallback::Code => Ok(js_string!(canonical).into()),
            DisplayNamesFallback::None => Ok(JsValue::undefined()),
        }
    }
}

/// [`CanonicalCodeForDisplayNames ( type, code )`][spec].
///
/// [spec]: https://tc39.es/ecma402/#sec-canonicalcodefordisplaynames
fn canonical_code_for_display_names(
    typ: DisplayNamesType,
    code: &str,
    context: &Context,
) -> JsResult<String> {
    match typ {
        DisplayNamesType::Language => canonicalize_language_code(code, context),
        DisplayNamesType::Region => {
            let bytes = code.as_bytes();
            let valid = (bytes.len() == 2 && bytes.iter().all(u8::is_ascii_alphabetic))
                || (bytes.len() == 3 && bytes.iter().all(u8::is_ascii_digit));
            if !valid {
                return Err(JsNativeError::range()
                    .with_message(format!("invalid region code `{code}`"))
                    .into());
            }
            Ok(code.cow_to_ascii_uppercase().into_owned())
        }
        DisplayNamesType::Script => {
            let bytes = code.as_bytes();
            if bytes.len() != 4 || !bytes.iter().all(u8::is_ascii_alphabetic) {
                return Err(JsNativeError::range()
                    .with_message(format!("invalid script code `{code}`"))
                    .into());
            }
            let mut out = code.cow_to_ascii_lowercase().into_owned();
            // SAFETY: validated ASCII alphabetic length 4.
            out.as_mut_str()[..1].make_ascii_uppercase();
            Ok(out)
        }
        DisplayNamesType::Currency => {
            let bytes = code.as_bytes();
            if bytes.len() != 3 || !bytes.iter().all(u8::is_ascii_alphabetic) {
                return Err(JsNativeError::range()
                    .with_message(format!("invalid currency code `{code}`"))
                    .into());
            }
            Ok(code.cow_to_ascii_uppercase().into_owned())
        }
        DisplayNamesType::Calendar => {
            if code.is_empty()
                || !code.split('-').all(|seg| {
                    (3..=8).contains(&seg.len()) && seg.bytes().all(|b| b.is_ascii_alphanumeric())
                })
            {
                return Err(JsNativeError::range()
                    .with_message(format!("invalid calendar code `{code}`"))
                    .into());
            }
            Ok(code.cow_to_ascii_lowercase().into_owned())
        }
        DisplayNamesType::DateTimeField => {
            if !VALID_DATE_TIME_FIELDS.contains(&code) {
                return Err(JsNativeError::range()
                    .with_message(format!("invalid dateTimeField code `{code}`"))
                    .into());
            }
            Ok(code.to_owned())
        }
    }
}

/// Validates and canonicalizes a `unicode_language_id` code for `type: "language"`.
///
/// Rejects `"root"`, bare script subtags, underscores, extensions, and duplicate variants.
fn canonicalize_language_code(code: &str, context: &Context) -> JsResult<String> {
    if code.is_empty() || !code.is_ascii() || code.contains('_') {
        return Err(JsNativeError::range()
            .with_message(format!("invalid language code `{code}`"))
            .into());
    }

    let mut subtags = code.split('-').peekable();

    // Language subtag: alpha{2,3} | alpha{5,8} (rejects 4-letter like "root" or bare script).
    let Some(lang) = subtags.next() else {
        return Err(JsNativeError::range()
            .with_message(format!("invalid language code `{code}`"))
            .into());
    };
    let lang_valid =
        (matches!(lang.len(), 2 | 3 | 5..=8)) && lang.bytes().all(|b| b.is_ascii_alphabetic());
    if !lang_valid {
        return Err(JsNativeError::range()
            .with_message(format!("invalid language code `{code}`"))
            .into());
    }

    // Optional script subtag: alpha{4}
    let mut script_subtag = None;
    if let Some(&next) = subtags.peek()
        && next.len() == 4
        && next.bytes().all(|b| b.is_ascii_alphabetic())
    {
        script_subtag = subtags.next();
    }

    // Optional region subtag: alpha{2} | digit{3}
    let mut region_subtag = None;
    if let Some(&next) = subtags.peek()
        && ((next.len() == 2 && next.bytes().all(|b| b.is_ascii_alphabetic()))
            || (next.len() == 3 && next.bytes().all(|b| b.is_ascii_digit())))
    {
        region_subtag = subtags.next();
    }

    // Zero or more unique variant subtags: alphanum{5,8} | digit alphanum{3}
    let mut seen_variants = Vec::new();
    for seg in subtags {
        let b = seg.as_bytes();
        let is_variant = ((5..=8).contains(&b.len()) && b.iter().all(u8::is_ascii_alphanumeric))
            || (b.len() == 4
                && b[0].is_ascii_digit()
                && b[1..].iter().all(u8::is_ascii_alphanumeric));
        if !is_variant {
            return Err(JsNativeError::range()
                .with_message(format!("invalid language code `{code}`"))
                .into());
        }
        let lower = seg.cow_to_ascii_lowercase().into_owned();
        if seen_variants.contains(&lower) {
            return Err(JsNativeError::range()
                .with_message(format!("duplicate variant subtag in `{code}`"))
                .into());
        }
        seen_variants.push(lower);
    }

    if let Ok(langid) = code.parse::<LanguageIdentifier>() {
        let mut loc = Locale::from(langid);
        context
            .intl_provider()
            .locale_canonicalizer()?
            .canonicalize(&mut loc);
        return Ok(loc.id.to_string());
    }

    // Valid UTS 35 `alpha{5,8}` language subtag (beyond ICU4X's 3-byte `Language` subtag).
    let mut out = lang.cow_to_ascii_lowercase().into_owned();
    if let Some(script) = script_subtag {
        out.push('-');
        let mut s = script.cow_to_ascii_lowercase().into_owned();
        s[..1].make_ascii_uppercase();
        out.push_str(&s);
    }
    if let Some(region) = region_subtag {
        out.push('-');
        out.push_str(&region.cow_to_ascii_uppercase());
    }
    seen_variants.sort();
    for v in seen_variants {
        out.push('-');
        out.push_str(&v);
    }
    Ok(out)
}

fn lookup_region(
    locale: &Locale,
    style: DisplayNamesStyle,
    canonical: &str,
    context: &Context,
) -> Option<String> {
    let region = canonical.parse::<Region>().ok()?;
    let prefs = DisplayNamesPreferences::from(locale);
    let mut opts = DisplayNamesOptions::default();
    opts.style = Some(style.to_icu_style());
    let formatter = RegionDisplayNames::try_new_with_buffer_provider(
        context.intl_provider().erased_provider(),
        prefs,
        opts,
    )
    .ok()?;
    formatter.of(region).map(ToOwned::to_owned)
}

fn lookup_script(
    locale: &Locale,
    style: DisplayNamesStyle,
    canonical: &str,
    context: &Context,
) -> Option<String> {
    let script = canonical.parse::<Script>().ok()?;
    let prefs = DisplayNamesPreferences::from(locale);
    let mut opts = DisplayNamesOptions::default();
    opts.style = Some(style.to_icu_style());
    let formatter = ScriptDisplayNames::try_new_with_buffer_provider(
        context.intl_provider().erased_provider(),
        prefs,
        opts,
    )
    .ok()?;
    formatter.of(script).map(ToOwned::to_owned)
}

fn lookup_currency(
    locale: &Locale,
    style: DisplayNamesStyle,
    canonical: &str,
    context: &Context,
) -> Option<String> {
    if !super::is_supported_currency(canonical) {
        return None;
    }
    let provider = context.intl_provider().erased_provider().as_deserializing();
    let data_locale = DataLocale::from(locale);

    // For short/narrow styles, try CurrencySymbolsV1 first.
    if matches!(style, DisplayNamesStyle::Short | DisplayNamesStyle::Narrow)
        && let Ok(attr) = DataMarkerAttributes::try_from_str(canonical)
        && let Ok(resp) = DataProvider::<CurrencySymbolsV1>::load(
            &provider,
            DataRequest {
                id: DataIdentifierBorrowed::for_marker_attributes_and_locale(attr, &data_locale),
                ..Default::default()
            },
        )
    {
        return Some(resp.payload.get().as_str().to_owned());
    }

    // Long style (or fallback for short/narrow): CurrencyDisplaynameV1.
    let attr = DataMarkerAttributes::try_from_str(canonical).ok()?;
    let resp = DataProvider::<CurrencyDisplaynameV1>::load(
        &provider,
        DataRequest {
            id: DataIdentifierBorrowed::for_marker_attributes_and_locale(attr, &data_locale),
            ..Default::default()
        },
    )
    .ok()?;
    Some(resp.payload.get().to_string())
}

fn lookup_language(
    locale: &Locale,
    style: DisplayNamesStyle,
    language_display: DisplayNamesLanguageDisplay,
    fallback: DisplayNamesFallback,
    canonical: &str,
    context: &Context,
) -> Option<String> {
    let target = canonical.parse::<Locale>().ok()?;
    let prefs = DisplayNamesPreferences::from(locale);
    let mut opts = DisplayNamesOptions::default();
    opts.style = Some(style.to_icu_style());
    opts.language_display = language_display.to_icu();
    let formatter = LocaleDisplayNamesFormatter::try_new_with_buffer_provider(
        context.intl_provider().erased_provider(),
        prefs,
        opts,
    )
    .ok()?;

    // When `fallback: "none"`, verify that the base language subtag (or compound dialect) is known
    // before formatting, since ICU4X's `LocaleDisplayNamesFormatter::of` falls back to code.
    if fallback == DisplayNamesFallback::None {
        let lang_known = icu_experimental::displaynames::multi::LanguageDisplayNames::try_new_with_buffer_provider(
            context.intl_provider().erased_provider(),
            prefs,
            opts,
        )
        .ok()
        .and_then(|ldn| ldn.of(target.id.language).map(|_| ()))
        .is_some();
        if !lang_known {
            return None;
        }
    }

    Some(formatter.of(&target).into_owned())
}

fn lookup_calendar(locale: &Locale, canonical: &str, context: &Context) -> Option<String> {
    let provider = context.intl_provider().erased_provider().as_deserializing();
    let data_locale = DataLocale::from(locale);
    let resp = DataProvider::<BoaDisplayNamesSupplementalV1>::load(
        &provider,
        DataRequest {
            id: DataIdentifierBorrowed::for_locale(&data_locale),
            ..Default::default()
        },
    )
    .ok()?;
    resp.payload
        .get()
        .calendar(canonical)
        .map(ToOwned::to_owned)
}

fn lookup_date_time_field(
    locale: &Locale,
    style: DisplayNamesStyle,
    canonical: &str,
    context: &Context,
) -> Option<String> {
    let provider = context.intl_provider().erased_provider().as_deserializing();
    let data_locale = DataLocale::from(locale);
    let resp = DataProvider::<BoaDisplayNamesSupplementalV1>::load(
        &provider,
        DataRequest {
            id: DataIdentifierBorrowed::for_locale(&data_locale),
            ..Default::default()
        },
    )
    .ok()?;
    let key = format!("{}/{canonical}", style.as_str());
    resp.payload
        .get()
        .date_time_field(&key)
        .map(ToOwned::to_owned)
}
