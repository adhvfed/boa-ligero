use icu_decimal::provider::DecimalSymbolsV1;
use icu_locale::{
    Locale, extensions_unicode_key as key, extensions_unicode_value as value, locale,
    preferences::extensions::unicode::keywords::NumberingSystem,
};
use icu_plurals::provider::PluralsCardinalV1;
use icu_provider::{
    DataIdentifierBorrowed, DataLocale, DataProvider, DataRequest, DataRequestMetadata,
    DryDataProvider,
    prelude::icu_locale_core::{LanguageIdentifier, extensions::unicode},
};

use crate::{
    builtins::intl::{
        Service, ServicePreferences,
        locale::{default_locale, resolve_locale},
        options::{IntlOptions, LocaleMatcher},
    },
    context::icu::IntlProvider,
};

#[derive(Debug, Copy, Clone)]
struct TestPreferences {
    nu: Option<NumberingSystem>,
}

impl From<&Locale> for TestPreferences {
    fn from(value: &Locale) -> Self {
        Self {
            nu: value
                .extensions
                .unicode
                .keywords
                .get(&unicode::key!("nu"))
                .and_then(|nu| NumberingSystem::try_from(nu.clone()).ok()),
        }
    }
}

impl ServicePreferences for TestPreferences {
    fn validate(&mut self, id: &LanguageIdentifier, provider: &IntlProvider) {
        if self.nu.is_some() {
            return;
        }

        let locale = &DataLocale::from(id);
        let req = DataRequest {
            id: DataIdentifierBorrowed::for_locale(locale),
            metadata: DataRequestMetadata::default(),
        };
        let data = DataProvider::<DecimalSymbolsV1>::load(provider, req).unwrap();
        let preferred = data.payload.get().numsys();
        self.nu = Some(
            NumberingSystem::try_from(unicode::Value::try_from_str(preferred).unwrap()).unwrap(),
        );
    }

    fn as_unicode(&self) -> unicode::Unicode {
        let mut exts = unicode::Unicode::new();
        if let Some(nu) = self.nu {
            exts.keywords.set(unicode::key!("nu"), nu.into());
        }
        exts
    }

    fn extended(&self, other: &Self) -> Self {
        let mut result = *self;
        if result.nu.is_none() {
            result.nu = other.nu;
        }
        result
    }

    fn intersection(&self, other: &Self) -> Self {
        let mut inter = *self;
        if inter.nu != other.nu {
            inter.nu.take();
        }
        inter
    }
}

struct TestService;

impl Service for TestService {
    type LangMarker = PluralsCardinalV1;

    type Preferences = TestPreferences;
}

#[test]
fn locale_resolution() {
    let provider = IntlProvider::try_new_buffer(boa_icu_provider::buffer());
    let mut default = default_locale(None, provider.locale_canonicalizer().unwrap());
    default = <IntlProvider as DryDataProvider<<TestService as Service>::LangMarker>>::dry_load(
        &provider,
        DataRequest {
            id: DataIdentifierBorrowed::for_locale(&default.clone().into()),
            metadata: {
                let mut md = DataRequestMetadata::default();
                md.silent = true;
                md
            },
        },
    )
    .unwrap()
    .locale
    .map_or(default, DataLocale::into_locale);

    default
        .extensions
        .unicode
        .keywords
        .set(key!("nu"), value!("latn"));

    // test lookup
    let mut options = IntlOptions {
        matcher: LocaleMatcher::Lookup,
        preferences: TestPreferences {
            nu: Some(NumberingSystem::try_from(value!("latn")).unwrap()),
        },
    };
    let locale = resolve_locale::<TestService>([], &mut options, &provider).unwrap();
    assert_eq!(locale, default);

    // test best fit
    let mut options = IntlOptions {
        matcher: LocaleMatcher::BestFit,
        preferences: TestPreferences {
            nu: Some(NumberingSystem::try_from(value!("latn")).unwrap()),
        },
    };

    let locale = resolve_locale::<TestService>([], &mut options, &provider).unwrap();
    assert_eq!(locale, default);

    // requested: [es-ES]
    let mut options = IntlOptions {
        matcher: LocaleMatcher::Lookup,
        preferences: TestPreferences { nu: None },
    };

    let locale =
        resolve_locale::<TestService>([locale!("bn-Arab")], &mut options, &provider).unwrap();
    assert_eq!(locale, "bn-u-nu-beng".parse().unwrap());
}

#[test]
fn locale_collations_are_sorted_and_selectable() {
    use crate::{TestAction, run_test_actions};

    run_test_actions([
        TestAction::run(
            r#"
            const supported = Intl.supportedValuesOf("collation");
            function checkCollations(tag) {
                const locale = new Intl.Locale(tag);
                const list = locale.getCollations();
                if (!list.length || list === locale.getCollations()) return false;
                return list.every((co, i) =>
                    (!i || list[i - 1] < co) && supported.includes(co) &&
                    new Intl.Collator(tag, {collation: co}).resolvedOptions().collation === co
                );
            }
        "#,
        ),
        TestAction::assert(r#"["ar", "de", "es", "ja", "ko", "sv", "zh"].every(checkCollations)"#),
        TestAction::assert(r#"new Intl.Locale("qfz-DE").getCollations().join() === "emoji,eor""#),
        TestAction::assert(
            r#"["search", "standard", "true", "abcdef"].every(co => {
            const locale = new Intl.Locale("de-u-co-" + co);
            const list = locale.getCollations();
            return list.length === 1 && list[0] === locale.collation;
        })"#,
        ),
    ]);
}

#[test]
fn cached_collations_do_not_share_arrays_or_mask_extensions() {
    use crate::{TestAction, run_test_actions};

    run_test_actions([
        TestAction::run(
            r#"
            const locale = new Intl.Locale("de");
            const expected = locale.getCollations().join();
            locale.getCollations().splice(0, 10, "changed");
        "#,
        ),
        TestAction::assert("locale.getCollations().join() === expected"),
        TestAction::assert(
            r#"new Intl.Locale("de-u-co-search").getCollations().join() === "search""#,
        ),
        TestAction::assert(
            r#"new Intl.Locale("de-u-nu-latn").getCollations().join() === expected"#,
        ),
        TestAction::assert(
            r#"new Intl.Locale(locale, {language: "es"}).getCollations().join() ===
               new Intl.Locale("es").getCollations().join()"#,
        ),
        TestAction::assert(
            r#"new Intl.Locale(locale, {collation: "search"}).getCollations().join() === "search""#,
        ),
        TestAction::assert("locale.getCollations().join() === expected"),
    ]);
}

#[cfg(feature = "intl_bundled")]
#[test]
fn the_host_can_choose_the_default_locale() {
    struct GermanHooks;

    impl crate::context::HostHooks for GermanHooks {
        fn default_locale(&self) -> Option<String> {
            Some("de-AT".to_owned())
        }
    }

    let mut context = crate::Context::builder()
        .host_hooks(std::rc::Rc::new(GermanHooks))
        .build()
        .expect("context");
    let result = context
        .eval(crate::Source::from_bytes(
            "[Intl.Collator().resolvedOptions().locale, (0.5).toLocaleString()].join(' ')",
        ))
        .expect("formats in the locale of the host");
    assert_eq!(result.as_string(), Some(crate::js_string!("de-AT 0,5")));
}

#[cfg(feature = "intl_bundled")]
#[test]
fn implicit_formatters_follow_the_exact_locale_and_keep_reading_objects() {
    use crate::{TestAction, run_test_actions};

    run_test_actions([
        TestAction::assert(
            r#"
            ["sv", "sv", "de", "de", "sv", undefined].every(tag =>
                Math.sign("ä".localeCompare("z", tag)) === Math.sign(new Intl.Collator(tag).compare("ä", "z"))
            )
        "#,
        ),
        TestAction::assert(
            r#"
            ["en", "en-u-kn", "en-u-kn", "en"].every(tag =>
                ("2".localeCompare("10", tag) < 0) === (tag === "en-u-kn")
            )
        "#,
        ),
        TestAction::assert(
            r#"
            ["de-DE", "de-DE", "en", "ar-u-nu-arab", "ar-u-nu-latn", undefined].every(tag => {
                const formatter = new Intl.NumberFormat(tag);
                return (1234.5).toLocaleString(tag) === formatter.format(1234.5) &&
                    (123456n).toLocaleString(tag) === formatter.format(123456n);
            })
        "#,
        ),
        TestAction::run(
            r#"
            let tags = 0, options = 0;
            const list = {length: 1, get 0() {return tags++ % 2 ? "de" : "sv"}};
            const numeric = {get numeric() {return ++options === 1}};
            const group = {get useGrouping() { return ++options === 3 }};
        "#,
        ),
        TestAction::assert(
            r#""ä".localeCompare("z", list) > 0 && "ä".localeCompare("z", list) < 0"#,
        ),
        TestAction::assert(
            r#""2".localeCompare("10", "en", numeric) < 0 && "2".localeCompare("10", "en", numeric) > 0"#,
        ),
        TestAction::assert(
            r#"(1234).toLocaleString("en", group) === "1,234" && (1234n).toLocaleString("en", group) === "1234""#,
        ),
        TestAction::assert("tags === 2 && options === 4"),
        TestAction::assert(
            r#"
            [() => "a".localeCompare("b", "bad_tag"), () => (1).toLocaleString("bad_tag")].every(call => {
                for (let i = 0; i < 2; i++) {
                    try { call(); return false; } catch (e) { if (!(e instanceof RangeError)) return false; }
                }
                return true;
            })
        "#,
        ),
    ]);
}
