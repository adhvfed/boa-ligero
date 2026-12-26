//! Boa's implementation of ECMAScript's `Intl.DisplayNames` builtin object.
//!
//! More information:
//!  - [ECMA-402 reference][spec]
//!  - [MDN documentation][mdn]
//!
//! [spec]: https://tc39.es/ecma402/#intl-displaynames-objects
//! [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/DisplayNames

use boa_gc::{Finalize, Trace};
use boa_icu_data::{BoaCurrencyDisplayNamesV1, BoaDisplayNamesV1};
use cow_utils::CowUtils;
use icu_experimental::displaynames::provider::{
    LocaleNamesLanguageV0, LocaleNamesLocaleV0, LocaleNamesRegionV0, LocaleNamesScriptV0,
    LocaleNamesVariantV0,
};
use icu_locale::{
    LanguageIdentifier, Locale, LocaleCanonicalizer,
    subtags::{Language, Region, Script},
};
use icu_provider::{
    DataIdentifierBorrowed, DataLocale, DataMarker, DataPayload, DataProvider, DataRequest,
};

use crate::{
    Context, JsArgs, JsData, JsExpect, JsNativeError, JsResult, JsString, JsValue,
    builtins::{
        BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject,
        intl::options::EmptyPreferences,
        options::{get_option, get_options_object},
    },
    context::{
        icu::IntlProvider,
        intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    },
    js_string,
    object::{JsObject, internal_methods::get_prototype_from_constructor},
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
    DateTimeFieldCode, DisplayNamesFallback, DisplayNamesLanguageDisplay, DisplayNamesStyle,
    DisplayNamesType,
};

/// Pre-loaded ICU4X data payloads needed for `type: "language"`.
#[derive(Debug)]
struct LanguageDisplayNamesPayloads {
    language: DataPayload<LocaleNamesLanguageV0>,
    locale: DataPayload<LocaleNamesLocaleV0>,
    script: DataPayload<LocaleNamesScriptV0>,
    region: DataPayload<LocaleNamesRegionV0>,
    variant: DataPayload<LocaleNamesVariantV0>,
    supplemental: DataPayload<BoaDisplayNamesV1>,
}

/// Pre-loaded ICU4X data payloads needed for a specific [`DisplayNamesType`].
#[derive(Debug)]
enum DisplayNamesData {
    Language(Box<LanguageDisplayNamesPayloads>),
    Region {
        region: DataPayload<LocaleNamesRegionV0>,
        supplemental: Box<DataPayload<BoaDisplayNamesV1>>,
    },
    Script {
        script: DataPayload<LocaleNamesScriptV0>,
    },
    Currency {
        currencies: DataPayload<BoaCurrencyDisplayNamesV1>,
    },
    Calendar {
        supplemental: Box<DataPayload<BoaDisplayNamesV1>>,
    },
    DateTimeField {
        supplemental: Box<DataPayload<BoaDisplayNamesV1>>,
    },
}

/// JavaScript `Intl.DisplayNames` object.
#[derive(Debug, Trace, Finalize, JsData)]
// Safety: `DisplayNames` only contains non-traceable ICU/Rust data types.
#[boa_gc(unsafe_empty_trace)]
pub(crate) struct DisplayNames {
    locale: Locale,
    style: DisplayNamesStyle,
    typ: DisplayNamesType,
    fallback: DisplayNamesFallback,
    language_display: Option<DisplayNamesLanguageDisplay>,
    data: DisplayNamesData,
}

impl Service for DisplayNames {
    type LangMarker = LocaleNamesLanguageV0;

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
        let prototype = get_prototype_from_constructor(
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

        // 9-10. Let style be ? GetOption(options, "style", string, « "narrow", "short", "long" », "long").
        let style: DisplayNamesStyle =
            get_option(&options, js_string!("style"), context)?.unwrap_or_default();

        // 11-12. Let type be ? GetOption(options, "type", string, « "language", "region", "script",
        //        "currency", "calendar", "dateTimeField" », undefined).
        // 13. If type is undefined, throw a TypeError exception.
        let typ: DisplayNamesType =
            get_option(&options, js_string!("type"), context)?.ok_or_else(|| {
                JsNativeError::typ().with_message("Intl.DisplayNames requires a `type` option")
            })?;

        // 14-15. Let fallback be ? GetOption(options, "fallback", string, « "code", "none" », "code").
        let fallback: DisplayNamesFallback =
            get_option(&options, js_string!("fallback"), context)?.unwrap_or_default();

        // 16-23. Resolve locale.
        let locale = resolve_locale::<Self>(
            requested_locales,
            &mut IntlOptions {
                matcher,
                ..Default::default()
            },
            context.intl_provider(),
        )?;

        // 24. Let languageDisplay be ? GetOption(options, "languageDisplay", string, « "dialect", "standard" », "dialect").
        // Note: per spec this option is always read even when `type !== "language"`.
        let language_display_opt: DisplayNamesLanguageDisplay =
            get_option(&options, js_string!("languageDisplay"), context)?.unwrap_or_default();

        // 25. If type is "language", set displayNames.[[LanguageDisplay]] to languageDisplay.
        let language_display = (typ == DisplayNamesType::Language).then_some(language_display_opt);

        let data = load_display_names_data(typ, &locale, context.intl_provider())?;

        let display_names = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            prototype,
            Self {
                locale,
                style,
                typ,
                fallback,
                language_display,
                data,
            },
        );

        Ok(display_names.into())
    }
}

fn load_locale_payload<M>(
    provider: &IntlProvider,
    data_locale: &DataLocale,
) -> JsResult<DataPayload<M>>
where
    M: DataMarker + 'static,
    IntlProvider: DataProvider<M>,
{
    DataProvider::<M>::load(
        provider,
        DataRequest {
            id: DataIdentifierBorrowed::for_locale(data_locale),
            ..Default::default()
        },
    )
    .map(|response| response.payload)
    .map_err(|e| JsNativeError::typ().with_message(e.to_string()).into())
}

fn load_display_names_data(
    typ: DisplayNamesType,
    locale: &Locale,
    provider: &IntlProvider,
) -> JsResult<DisplayNamesData> {
    let data_locale = DataLocale::from(&locale.id);
    match typ {
        DisplayNamesType::Language => Ok(DisplayNamesData::Language(Box::new(
            LanguageDisplayNamesPayloads {
                language: load_locale_payload::<LocaleNamesLanguageV0>(provider, &data_locale)?,
                locale: load_locale_payload::<LocaleNamesLocaleV0>(provider, &data_locale)?,
                script: load_locale_payload::<LocaleNamesScriptV0>(provider, &data_locale)?,
                region: load_locale_payload::<LocaleNamesRegionV0>(provider, &data_locale)?,
                variant: load_locale_payload::<LocaleNamesVariantV0>(provider, &data_locale)?,
                supplemental: load_locale_payload::<BoaDisplayNamesV1>(provider, &data_locale)?,
            },
        ))),
        DisplayNamesType::Region => Ok(DisplayNamesData::Region {
            region: load_locale_payload::<LocaleNamesRegionV0>(provider, &data_locale)?,
            supplemental: Box::new(load_locale_payload::<BoaDisplayNamesV1>(
                provider,
                &data_locale,
            )?),
        }),
        DisplayNamesType::Script => Ok(DisplayNamesData::Script {
            script: load_locale_payload::<LocaleNamesScriptV0>(provider, &data_locale)?,
        }),
        DisplayNamesType::Currency => Ok(DisplayNamesData::Currency {
            currencies: load_locale_payload::<BoaCurrencyDisplayNamesV1>(provider, &data_locale)?,
        }),
        DisplayNamesType::Calendar => Ok(DisplayNamesData::Calendar {
            supplemental: Box::new(load_locale_payload::<BoaDisplayNamesV1>(
                provider,
                &data_locale,
            )?),
        }),
        DisplayNamesType::DateTimeField => Ok(DisplayNamesData::DateTimeField {
            supplemental: Box::new(load_locale_payload::<BoaDisplayNamesV1>(
                provider,
                &data_locale,
            )?),
        }),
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

        // 1. Let availableLocales be %Intl.DisplayNames%.[[AvailableLocales]].
        // 2. Let requestedLocales be ? CanonicalizeLocaleList(locales).
        let requested_locales = canonicalize_locale_list(locales, context)?;

        // 3. Return ? FilterLocales(availableLocales, requestedLocales, options).
        filter_locales::<Self>(requested_locales, options, context).map(JsValue::from)
    }

    /// [`Intl.DisplayNames.prototype.of ( code )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DisplayNames.prototype.of
    fn of(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let displayNames be the this value.
        // 2. Perform ? RequireInternalSlot(displayNames, [[InitializedDisplayNames]]).
        let object = this.as_object();
        let dn = object
            .as_ref()
            .and_then(|o| o.downcast_ref::<Self>())
            .ok_or_else(|| {
                JsNativeError::typ()
                    .with_message("`of` can only be called on an `Intl.DisplayNames` object")
            })?;

        // 3. Let code be ? ToString(code).
        let code = args
            .get_or_undefined(0)
            .to_string(context)?
            .to_std_string_escaped();

        let result: Option<String> = match &dn.data {
            DisplayNamesData::Language(payloads) => {
                let canonicalizer = context.intl_provider().locale_canonicalizer()?;
                let parsed = canonicalize_language_code(&code, canonicalizer)?;
                let lang_display = dn.language_display.unwrap_or_default();
                format_language_display_name(
                    &parsed,
                    dn.style,
                    lang_display,
                    dn.fallback,
                    payloads.language.get(),
                    payloads.locale.get(),
                    payloads.script.get(),
                    payloads.region.get(),
                    payloads.variant.get(),
                    payloads.supplemental.get(),
                )
            }
            DisplayNamesData::Region {
                region,
                supplemental,
            } => {
                let canonical = canonicalize_region_code(&code)?;
                let canonicalizer = context.intl_provider().locale_canonicalizer()?;
                let found = lookup_region_name(
                    &canonical,
                    dn.style,
                    region.get(),
                    supplemental.get(),
                    canonicalizer,
                );
                match (found, dn.fallback) {
                    (Some(name), _) => Some(name.to_owned()),
                    (None, DisplayNamesFallback::Code) => Some(canonical),
                    (None, DisplayNamesFallback::None) => None,
                }
            }
            DisplayNamesData::Script { script } => {
                let canonical = canonicalize_script_code(&code)?;
                let found = lookup_script_name(&canonical, dn.style, script.get());
                match (found, dn.fallback) {
                    (Some(name), _) => Some(name.to_owned()),
                    (None, DisplayNamesFallback::Code) => Some(canonical),
                    (None, DisplayNamesFallback::None) => None,
                }
            }
            DisplayNamesData::Currency { currencies } => {
                let canonical = canonicalize_currency_code(&code)?;
                let found = currencies
                    .get()
                    .get(&canonical)
                    .map(|entry| match dn.style {
                        DisplayNamesStyle::Long => entry.long,
                        DisplayNamesStyle::Short => entry.short.unwrap_or(&canonical),
                        DisplayNamesStyle::Narrow => {
                            entry.narrow.or(entry.short).unwrap_or(&canonical)
                        }
                    });
                match (found, dn.fallback) {
                    (Some(name), _) => Some(name.to_owned()),
                    (None, DisplayNamesFallback::Code) => Some(canonical),
                    (None, DisplayNamesFallback::None) => None,
                }
            }
            DisplayNamesData::Calendar { supplemental } => {
                let canonical = canonicalize_calendar_code(&code)?;
                let lookup_key = canonical_calendar_alias(&canonical);
                let found = supplemental.get().calendar_name(lookup_key);
                match (found, dn.fallback) {
                    (Some(name), _) => Some(name.to_owned()),
                    (None, DisplayNamesFallback::Code) => Some(canonical),
                    (None, DisplayNamesFallback::None) => None,
                }
            }
            DisplayNamesData::DateTimeField { supplemental } => {
                let field = DateTimeFieldCode::from_code(&code).ok_or_else(|| {
                    JsNativeError::range()
                        .with_message(format!("invalid dateTimeField code `{code}`"))
                })?;
                let entry = &supplemental.get().date_time_fields[field.index()];
                let name = match dn.style {
                    DisplayNamesStyle::Long => entry.long.as_ref(),
                    DisplayNamesStyle::Short => {
                        entry.short.as_deref().unwrap_or(entry.long.as_ref())
                    }
                    DisplayNamesStyle::Narrow => entry
                        .narrow
                        .as_deref()
                        .or(entry.short.as_deref())
                        .unwrap_or(entry.long.as_ref()),
                };
                Some(name.to_owned())
            }
        };

        Ok(result.map_or_else(JsValue::undefined, |s| js_string!(s).into()))
    }

    /// [`Intl.DisplayNames.prototype.resolvedOptions ( )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma402/#sec-Intl.DisplayNames.prototype.resolvedOptions
    fn resolved_options(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let displayNames be the this value.
        // 2. Perform ? RequireInternalSlot(displayNames, [[InitializedDisplayNames]]).
        let object = this.as_object();
        let dn = object
            .as_ref()
            .and_then(|o| o.downcast_ref::<Self>())
            .ok_or_else(|| {
                JsNativeError::typ().with_message(
                    "`resolvedOptions` can only be called on an `Intl.DisplayNames` object",
                )
            })?;

        // 3. Let options be OrdinaryObjectCreate(%Object.prototype%).
        let options = JsObject::with_object_proto(context.intrinsics());

        // 4. Table 6 order: [[Locale]], [[Style]], [[Type]], [[Fallback]], [[LanguageDisplay]].
        options
            .create_data_property_or_throw(
                js_string!("locale"),
                js_string!(dn.locale.to_string()),
                context,
            )
            .js_expect("cannot fail on freshly created ordinary object")?;
        options
            .create_data_property_or_throw(
                js_string!("style"),
                js_string!(dn.style.as_str()),
                context,
            )
            .js_expect("cannot fail on freshly created ordinary object")?;
        options
            .create_data_property_or_throw(js_string!("type"), js_string!(dn.typ.as_str()), context)
            .js_expect("cannot fail on freshly created ordinary object")?;
        options
            .create_data_property_or_throw(
                js_string!("fallback"),
                js_string!(dn.fallback.as_str()),
                context,
            )
            .js_expect("cannot fail on freshly created ordinary object")?;
        if let Some(language_display) = dn.language_display {
            options
                .create_data_property_or_throw(
                    js_string!("languageDisplay"),
                    js_string!(language_display.as_str()),
                    context,
                )
                .js_expect("cannot fail on freshly created ordinary object")?;
        }

        // 5. Return options.
        Ok(options.into())
    }
}

/// Validated & canonicalized `unicode_language_id` for `type: "language"`.
struct CanonicalLanguageCode {
    id: LanguageIdentifier,
    /// Preserves UTS #35 5–8 letter `unicode_language_subtag` values that ICU4X's 2–3 letter
    /// `Language` type cannot store directly.
    extended_language: Option<String>,
    canonical_string: String,
}

/// Validates that `code` matches ECMA-402 `unicode_language_id` and `IsStructurallyValidLanguageTag`
/// (rejecting extensions, `"root"`, bare scripts, underscores, and duplicate variants) and returns
/// its canonicalized form.
fn canonicalize_language_code(
    code: &str,
    canonicalizer: &LocaleCanonicalizer,
) -> JsResult<CanonicalLanguageCode> {
    let invalid = || {
        JsNativeError::range()
            .with_message(format!("invalid language code `{code}`"))
            .into()
    };

    if code.is_empty() || !code.is_ascii() {
        return Err(invalid());
    }

    let mut segments = code.split('-').peekable();

    // unicode_language_subtag = alpha{2,3} | alpha{5,8}
    let first = segments.next().ok_or_else(invalid)?;
    let is_valid_lang =
        matches!(first.len(), 2 | 3 | 5..=8) && first.bytes().all(|b| b.is_ascii_alphabetic());
    if !is_valid_lang {
        return Err(invalid());
    }

    // Optional unicode_script_subtag = alpha{4}
    if let Some(&seg) = segments.peek()
        && seg.len() == 4
        && seg.bytes().all(|b| b.is_ascii_alphabetic())
    {
        segments.next();
    }

    // Optional unicode_region_subtag = alpha{2} | digit{3}
    if let Some(&seg) = segments.peek()
        && ((seg.len() == 2 && seg.bytes().all(|b| b.is_ascii_alphabetic()))
            || (seg.len() == 3 && seg.bytes().all(|b| b.is_ascii_digit())))
    {
        segments.next();
    }

    // Zero or more unicode_variant_subtag = alphanum{5,8} | digit alphanum{3}
    // Must not contain duplicate variant subtags (case-insensitive).
    let mut seen_variants: Vec<String> = Vec::new();
    for seg in segments {
        let is_valid_variant = ((5..=8).contains(&seg.len())
            && seg.bytes().all(|b| b.is_ascii_alphanumeric()))
            || (seg.len() == 4
                && seg.as_bytes()[0].is_ascii_digit()
                && seg.as_bytes()[1..].iter().all(u8::is_ascii_alphanumeric));
        if !is_valid_variant {
            return Err(invalid());
        }
        let lower = seg.cow_to_ascii_lowercase().into_owned();
        if seen_variants.contains(&lower) {
            return Err(invalid());
        }
        seen_variants.push(lower);
    }

    if first.len() >= 5 {
        let rewritten = format!("und{}", &code[first.len()..]);
        let mut locale = rewritten.parse::<Locale>().map_err(|_| invalid())?;
        canonicalizer.canonicalize(&mut locale);
        let extended = first.cow_to_ascii_lowercase().into_owned();
        let base = locale.id.to_string();
        let canonical_string = base
            .strip_prefix("und")
            .map_or_else(|| extended.clone(), |rest| format!("{extended}{rest}"));
        Ok(CanonicalLanguageCode {
            id: locale.id,
            extended_language: Some(extended),
            canonical_string,
        })
    } else {
        let mut locale = code.parse::<Locale>().map_err(|_| invalid())?;
        canonicalizer.canonicalize(&mut locale);
        let canonical_string = locale.id.to_string();
        Ok(CanonicalLanguageCode {
            id: locale.id,
            extended_language: None,
            canonical_string,
        })
    }
}

/// Validates `unicode_region_subtag` (`alpha{2} | digit{3}`) and returns ASCII-uppercase.
fn canonicalize_region_code(code: &str) -> JsResult<String> {
    let valid = (code.len() == 2 && code.bytes().all(|b| b.is_ascii_alphabetic()))
        || (code.len() == 3 && code.bytes().all(|b| b.is_ascii_digit()));
    if !valid {
        return Err(JsNativeError::range()
            .with_message(format!("invalid region code `{code}`"))
            .into());
    }
    Ok(code.cow_to_ascii_uppercase().into_owned())
}

/// Validates `unicode_script_subtag` (`alpha{4}`) and returns Title Case.
fn canonicalize_script_code(code: &str) -> JsResult<String> {
    if code.len() != 4 || !code.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err(JsNativeError::range()
            .with_message(format!("invalid script code `{code}`"))
            .into());
    }
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(4);
    out.push(bytes[0].to_ascii_uppercase() as char);
    for &b in &bytes[1..] {
        out.push(b.to_ascii_lowercase() as char);
    }
    Ok(out)
}

/// Validates `IsWellFormedCurrencyCode` (`alpha{3}`) and returns ASCII-uppercase.
fn canonicalize_currency_code(code: &str) -> JsResult<String> {
    if code.len() != 3 || !code.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err(JsNativeError::range()
            .with_message(format!("invalid currency code `{code}`"))
            .into());
    }
    Ok(code.cow_to_ascii_uppercase().into_owned())
}

/// Validates UTS #35 `type` nonterminal (`alphanum{3,8} ("-" alphanum{3,8})*`) and returns
/// ASCII-lowercase.
fn canonicalize_calendar_code(code: &str) -> JsResult<String> {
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

fn canonical_calendar_alias(code: &str) -> &str {
    match code {
        "gregorian" => "gregory",
        "ethiopic-amete-alem" => "ethioaa",
        "islamicc" => "islamic-civil",
        other => other,
    }
}

fn lookup_region_by_subtag<'a>(
    region: Region,
    style: DisplayNamesStyle,
    data: &'a icu_experimental::displaynames::provider::RegionDisplayNames<'_>,
    supplemental: &'a boa_icu_data::DisplayNamesSupplemental<'_>,
) -> Option<&'a str> {
    let key = region.to_tinystr().to_unvalidated();
    match style {
        DisplayNamesStyle::Short | DisplayNamesStyle::Narrow => data
            .short_names
            .get(&key)
            .or_else(|| supplemental.short_region_identity(region.as_str()))
            .or_else(|| data.names.get(&key)),
        DisplayNamesStyle::Long => data.names.get(&key),
    }
}

fn lookup_region_name<'a>(
    canonical: &str,
    style: DisplayNamesStyle,
    data: &'a icu_experimental::displaynames::provider::RegionDisplayNames<'_>,
    supplemental: &'a boa_icu_data::DisplayNamesSupplemental<'_>,
    canonicalizer: &LocaleCanonicalizer,
) -> Option<&'a str> {
    let region = Region::try_from_str(canonical).ok()?;
    if let Some(found) = lookup_region_by_subtag(region, style, data, supplemental) {
        return Some(found);
    }
    // Check CLDR territory alias replacement (e.g. UK -> GB, BU -> MM).
    let mut loc = Locale::from(LanguageIdentifier::from((
        Language::UNKNOWN,
        None,
        Some(region),
    )));
    canonicalizer.canonicalize(&mut loc);
    if let Some(aliased) = loc.id.region
        && aliased != region
    {
        return lookup_region_by_subtag(aliased, style, data, supplemental);
    }
    None
}

fn lookup_script_by_subtag<'a>(
    script: Script,
    style: DisplayNamesStyle,
    data: &'a icu_experimental::displaynames::provider::ScriptDisplayNames<'_>,
) -> Option<&'a str> {
    let key = script.to_tinystr().to_unvalidated();
    match style {
        DisplayNamesStyle::Short | DisplayNamesStyle::Narrow => {
            data.short_names.get(&key).or_else(|| data.names.get(&key))
        }
        DisplayNamesStyle::Long => data.names.get(&key),
    }
}

fn lookup_script_name<'a>(
    canonical: &str,
    style: DisplayNamesStyle,
    data: &'a icu_experimental::displaynames::provider::ScriptDisplayNames<'_>,
) -> Option<&'a str> {
    let script = Script::try_from_str(canonical).ok()?;
    lookup_script_by_subtag(script, style, data)
}

fn lookup_locale_dialect<'a>(
    id: &LanguageIdentifier,
    style: DisplayNamesStyle,
    data: &'a icu_experimental::displaynames::provider::LocaleDisplayNames<'_>,
) -> Option<&'a str> {
    match style {
        DisplayNamesStyle::Short | DisplayNamesStyle::Narrow => data
            .short_names
            .get_by(|uvstr| id.strict_cmp(uvstr.as_bytes()).reverse())
            .or_else(|| {
                data.names
                    .get_by(|uvstr| id.strict_cmp(uvstr.as_bytes()).reverse())
            }),
        DisplayNamesStyle::Long => data
            .names
            .get_by(|uvstr| id.strict_cmp(uvstr.as_bytes()).reverse()),
    }
}

fn lookup_language_subtag<'a>(
    language: Language,
    style: DisplayNamesStyle,
    data: &'a icu_experimental::displaynames::provider::LanguageDisplayNames<'_>,
) -> Option<&'a str> {
    let key = language.to_tinystr().to_unvalidated();
    match style {
        DisplayNamesStyle::Short | DisplayNamesStyle::Narrow => {
            data.short_names.get(&key).or_else(|| data.names.get(&key))
        }
        DisplayNamesStyle::Long => data.names.get(&key),
    }
}

/// Interpolates a CLDR double-placeholder pattern (`{0}` and `{1}`) in a single pass.
fn interpolate_double_placeholder(pattern: &str, first: &str, second: &str) -> String {
    let mut out = String::with_capacity(pattern.len() + first.len() + second.len());
    let mut rest = pattern;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("{0}") {
            out.push_str(first);
            rest = after;
        } else if let Some(after) = rest.strip_prefix("{1}") {
            out.push_str(second);
            rest = after;
        } else if let Some(ch) = rest.chars().next() {
            out.push(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn format_language_display_name(
    parsed: &CanonicalLanguageCode,
    style: DisplayNamesStyle,
    language_display: DisplayNamesLanguageDisplay,
    fallback: DisplayNamesFallback,
    language_data: &icu_experimental::displaynames::provider::LanguageDisplayNames<'_>,
    locale_data: &icu_experimental::displaynames::provider::LocaleDisplayNames<'_>,
    script_data: &icu_experimental::displaynames::provider::ScriptDisplayNames<'_>,
    region_data: &icu_experimental::displaynames::provider::RegionDisplayNames<'_>,
    variant_data: &icu_experimental::displaynames::provider::VariantDisplayNames<'_>,
    supplemental: &boa_icu_data::DisplayNamesSupplemental<'_>,
) -> Option<String> {
    let mut ldn: Option<&str> = None;
    let mut script_qs = parsed.id.script;
    let mut region_qs = parsed.id.region;
    let variants = &parsed.id.variants;

    // Step 1: Construct a locale display name (LDN) for the longest matching dialect subtag.
    if language_display == DisplayNamesLanguageDisplay::Dialect
        && parsed.extended_language.is_none()
    {
        if let (Some(script), Some(region)) = (script_qs, region_qs) {
            let candidate =
                LanguageIdentifier::from((parsed.id.language, Some(script), Some(region)));
            if let Some(name) = lookup_locale_dialect(&candidate, style, locale_data) {
                ldn = Some(name);
                script_qs = None;
                region_qs = None;
            }
        }

        if ldn.is_none()
            && let Some(script) = script_qs
        {
            let candidate = LanguageIdentifier::from((parsed.id.language, Some(script), None));
            if let Some(name) = lookup_locale_dialect(&candidate, style, locale_data) {
                ldn = Some(name);
                script_qs = None;
            }
        }

        if ldn.is_none()
            && let Some(region) = region_qs
        {
            let candidate = LanguageIdentifier::from((parsed.id.language, None, Some(region)));
            if let Some(name) = lookup_locale_dialect(&candidate, style, locale_data) {
                ldn = Some(name);
                region_qs = None;
            }
        }
    }

    if ldn.is_none() && parsed.extended_language.is_none() {
        ldn = lookup_language_subtag(parsed.id.language, style, language_data);
    }

    let base_name: &str = match ldn {
        Some(name) => name,
        None => match fallback {
            DisplayNamesFallback::None => return None,
            DisplayNamesFallback::Code => {
                if script_qs.is_none() && region_qs.is_none() && variants.is_empty() {
                    return Some(parsed.canonical_string.clone());
                }
                parsed
                    .extended_language
                    .as_deref()
                    .unwrap_or_else(|| parsed.id.language.as_str())
            }
        },
    };

    if script_qs.is_none() && region_qs.is_none() && variants.is_empty() {
        return Some(base_name.to_owned());
    }

    // Step 2: Construct the list of qualifying substrings (script, region, variants).
    let mut qualifiers: Vec<&str> = Vec::with_capacity(2 + variants.len());
    if let Some(script) = &script_qs {
        let name =
            lookup_script_by_subtag(*script, style, script_data).unwrap_or_else(|| script.as_str());
        qualifiers.push(name);
    }
    if let Some(region) = &region_qs {
        let name = lookup_region_by_subtag(*region, style, region_data, supplemental)
            .unwrap_or_else(|| region.as_str());
        qualifiers.push(name);
    }
    for variant in variants.iter() {
        let key = variant.to_tinystr().to_unvalidated();
        let name = variant_data
            .names
            .get(&key)
            .unwrap_or_else(|| variant.as_str());
        qualifiers.push(name);
    }

    // Step 3: Join qualifiers with `localeSeparator` and combine with `localePattern`.
    let mut qualifiers_iter = qualifiers.into_iter();
    let mut combined_qualifiers = qualifiers_iter
        .next()
        .map(str::to_owned)
        .unwrap_or_default();
    for q in qualifiers_iter {
        combined_qualifiers =
            interpolate_double_placeholder(&supplemental.locale_separator, &combined_qualifiers, q);
    }

    Some(interpolate_double_placeholder(
        &supplemental.locale_pattern,
        base_name,
        &combined_qualifiers,
    ))
}

#[cfg(all(test, feature = "intl_bundled"))]
mod tests {
    use crate::{JsValue, TestAction, js_string, run_test_actions};
    use indoc::indoc;

    #[test]
    fn display_names_language_dialect_and_standard() {
        run_test_actions([
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'language' }).of('en-GB')",
                js_string!("British English"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'language', languageDisplay: 'standard' }).of('en-GB')",
                js_string!("English (United Kingdom)"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'language', languageDisplay: 'dialect' }).of('zh-Hant')",
                js_string!("Traditional Chinese"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'language', languageDisplay: 'standard' }).of('zh-Hant')",
                js_string!("Chinese (Traditional)"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'language', style: 'short' }).of('en-GB')",
                js_string!("UK English"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'language', fallback: 'none' }).of('zz')",
                JsValue::undefined(),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'language', fallback: 'code' }).of('zz')",
                js_string!("zz"),
            ),
        ]);
    }

    #[test]
    fn display_names_region_script_currency_calendar_datetimefield() {
        run_test_actions([
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'region' }).of('US')",
                js_string!("United States"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'region', style: 'short' }).of('US')",
                js_string!("US"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'region', fallback: 'none' }).of('AA')",
                JsValue::undefined(),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'script' }).of('latn')",
                js_string!("Latin"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'currency' }).of('usd')",
                js_string!("US Dollar"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'currency', style: 'short' }).of('USD')",
                js_string!("$"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'currency', fallback: 'none' }).of('ZZZ')",
                JsValue::undefined(),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'calendar' }).of('gregory')",
                js_string!("Gregorian Calendar"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'calendar' }).of('hebrew')",
                js_string!("Hebrew Calendar"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'dateTimeField' }).of('year')",
                js_string!("year"),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'dateTimeField', style: 'short' }).of('year')",
                js_string!("yr."),
            ),
            TestAction::assert_eq(
                "new Intl.DisplayNames('en', { type: 'dateTimeField' }).of('timeZoneName')",
                js_string!("time zone"),
            ),
        ]);
    }

    #[test]
    fn display_names_resolved_options_and_option_order() {
        run_test_actions([TestAction::assert(indoc! {r#"
            const log = [];
            const options = {
                get localeMatcher() { log.push('localeMatcher'); return 'lookup'; },
                get style() { log.push('style'); return 'short'; },
                get type() { log.push('type'); return 'region'; },
                get fallback() { log.push('fallback'); return 'none'; },
                get languageDisplay() { log.push('languageDisplay'); return 'standard'; },
            };
            const dn = new Intl.DisplayNames('en-US', options);
            const resolved = dn.resolvedOptions();
            log.join(',') === 'localeMatcher,style,type,fallback,languageDisplay'
                && Object.keys(resolved).join(',') === 'locale,style,type,fallback'
                && resolved.locale === 'en-US'
                && resolved.style === 'short'
                && resolved.type === 'region'
                && resolved.fallback === 'none'
                && !('languageDisplay' in resolved);
        "#})]);
    }
}
