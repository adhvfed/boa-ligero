use indexmap::IndexMap;
#[cfg(feature = "intl_bundled")]
use std::sync::OnceLock;
use std::{
    cell::{OnceCell, RefCell},
    fmt::Debug,
    rc::Rc,
};

use icu_casemap::CaseMapper;
use icu_decimal::provider::DecimalDigitsV1;
use icu_locale::{
    LanguageIdentifier, Locale, LocaleCanonicalizer, LocaleDirectionality, LocaleExpander,
};
use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};
use icu_provider::prelude::*;
use serde::Deserialize;
use thiserror::Error;
use yoke::Yokeable;
use zerofrom::ZeroFrom;

use crate::{
    Context, JsError, JsNativeError, JsResult, JsString, JsValue,
    builtins::{
        intl::{
            Collator, NumberFormat, date_time_format::pattern_formatter, locale::default_locale,
        },
        string::StringNormalizers,
    },
};

/// Error thrown when the engine cannot initialize the ICU4X utilities from a data provider.
#[derive(Debug, Error, Copy, Clone)]
pub enum IcuError {
    /// Failed to create the internationalization utilities.
    #[error("could not construct the internationalization utilities")]
    DataError(#[from] DataError),
}

impl From<IcuError> for JsNativeError {
    #[cfg_attr(feature = "native-backtrace", track_caller)]
    fn from(value: IcuError) -> Self {
        JsNativeError::typ().with_message(value.to_string())
    }
}

impl From<IcuError> for JsError {
    #[cfg_attr(feature = "native-backtrace", track_caller)]
    fn from(value: IcuError) -> Self {
        JsNativeError::from(value).into()
    }
}

#[cfg(feature = "intl_bundled")]
struct BundledIntlCache {
    locale_canonicalizer: OnceLock<LocaleCanonicalizer>,
    locale_expander: OnceLock<LocaleExpander>,
    locale_directionality: OnceLock<LocaleDirectionality>,
    string_normalizers: OnceLock<StringNormalizers>,
    case_mapper: OnceLock<CaseMapper>,
}

#[cfg(feature = "intl_bundled")]
static BUNDLED_INTL_CACHE: BundledIntlCache = BundledIntlCache {
    locale_canonicalizer: OnceLock::new(),
    locale_expander: OnceLock::new(),
    locale_directionality: OnceLock::new(),
    string_normalizers: OnceLock::new(),
    case_mapper: OnceLock::new(),
};

enum ProviderBacking {
    #[cfg(feature = "intl_bundled")]
    Bundled,
    Custom(Box<dyn DynamicDryDataProvider<BufferMarker>>),
}

impl DynamicDataProvider<BufferMarker> for ProviderBacking {
    fn load_data(
        &self,
        marker: DataMarkerInfo,
        req: DataRequest<'_>,
    ) -> Result<DataResponse<BufferMarker>, DataError> {
        match self {
            #[cfg(feature = "intl_bundled")]
            Self::Bundled => boa_icu_provider::buffer().load_data(marker, req),
            Self::Custom(provider) => provider.load_data(marker, req),
        }
    }
}

impl DynamicDryDataProvider<BufferMarker> for ProviderBacking {
    fn dry_load_data(
        &self,
        marker: DataMarkerInfo,
        req: DataRequest<'_>,
    ) -> Result<DataResponseMetadata, DataError> {
        match self {
            #[cfg(feature = "intl_bundled")]
            Self::Bundled => boa_icu_provider::buffer().dry_load_data(marker, req),
            Self::Custom(provider) => provider.dry_load_data(marker, req),
        }
    }
}

/// Custom [`DataProvider`] for `Intl` that caches some utilities.
pub(crate) struct IntlProvider {
    inner_provider: ProviderBacking,
    locale_canonicalizer: OnceCell<LocaleCanonicalizer>,
    locale_expander: OnceCell<LocaleExpander>,
    locale_directionality: OnceCell<LocaleDirectionality>,
    string_normalizers: OnceCell<StringNormalizers>,
    case_mapper: OnceCell<CaseMapper>,
    collations: RefCell<IndexMap<LanguageIdentifier, Rc<[JsString]>>>,
    /// The tag of the default locale, when the host chose one.
    host_locale: Option<String>,
    default_locale: OnceCell<Locale>,
    pub(crate) collators: LocaleCache<Collator>,
    pub(crate) number_formats: LocaleCache<NumberFormat>,
    date_pattern_formatters: pattern_formatter::Cache,
}

/// The implicit formatter used by e.g. `localeCompare` or `toLocaleString`.
/// Keep the default and the most recent explicit language tag separately so a
/// page can sort or format a whole table without rebuilding ICU data per row.
pub(crate) struct LocaleCache<T> {
    default: OnceCell<Rc<T>>,
    last: RefCell<Option<(JsString, Rc<T>)>>,
}

impl<T> LocaleCache<T> {
    const fn new() -> Self {
        Self {
            default: OnceCell::new(),
            last: RefCell::new(None),
        }
    }

    pub(crate) fn for_call(
        locales: &JsValue,
        options: &JsValue,
        context: &mut Context,
        cache: fn(&IntlProvider) -> &Self,
        make: fn(&JsValue, &JsValue, &mut Context) -> JsResult<T>,
    ) -> JsResult<Rc<T>> {
        // A locale list or options object can have observable getters. Only a
        // primitive string (or undefined) with no options is reusable.
        if !options.is_undefined() {
            return make(locales, options, context).map(Rc::new);
        }
        if locales.is_undefined() {
            if let Some(value) = cache(context.intl_provider()).default.get() {
                return Ok(Rc::clone(value));
            }
            let value = Rc::new(make(locales, options, context)?);
            return Ok(Rc::clone(
                cache(context.intl_provider()).default.get_or_init(|| value),
            ));
        }
        // Long tags are still valid inputs. Keep retained keys small and take
        // an independent copy so a substring cannot keep its source alive.
        let Some(tag) = locales.as_string().filter(|tag| tag.len() <= 128) else {
            return make(locales, options, context).map(Rc::new);
        };
        if let Some((key, value)) = &*cache(context.intl_provider()).last.borrow()
            && *key == tag
        {
            return Ok(Rc::clone(value));
        }
        let value = Rc::new(make(locales, options, context)?);
        cache(context.intl_provider())
            .last
            .replace(Some((JsString::from(tag.as_str()), Rc::clone(&value))));
        Ok(value)
    }
}

fn locale_independent_request(req: DataRequest<'_>) -> DataRequest<'_> {
    DataRequest {
        id: DataIdentifierBorrowed::for_marker_attributes(req.id.marker_attributes),
        metadata: req.metadata,
    }
}

impl DynamicDataProvider<BufferMarker> for IntlProvider {
    fn load_data(
        &self,
        marker: DataMarkerInfo,
        req: DataRequest<'_>,
    ) -> Result<DataResponse<BufferMarker>, DataError> {
        match self.inner_provider.load_data(marker, req) {
            Err(error)
                if error.kind == DataErrorKind::IdentifierNotFound
                    && marker.id == DecimalDigitsV1::INFO.id =>
            {
                self.inner_provider
                    .load_data(marker, locale_independent_request(req))
            }
            result => result,
        }
    }
}

impl DynamicDryDataProvider<BufferMarker> for IntlProvider {
    fn dry_load_data(
        &self,
        marker: DataMarkerInfo,
        req: DataRequest<'_>,
    ) -> Result<DataResponseMetadata, DataError> {
        match self.inner_provider.dry_load_data(marker, req) {
            Err(error)
                if error.kind == DataErrorKind::IdentifierNotFound
                    && marker.id == DecimalDigitsV1::INFO.id =>
            {
                self.inner_provider
                    .dry_load_data(marker, locale_independent_request(req))
            }
            result => result,
        }
    }
}

impl<M> DataProvider<M> for IntlProvider
where
    M: DataMarker + 'static,
    for<'de> <M::DataStruct as Yokeable<'de>>::Output: Deserialize<'de> + Clone,
    M::DataStruct: ZeroFrom<'static, M::DataStruct>,
{
    fn load(&self, req: DataRequest<'_>) -> Result<DataResponse<M>, DataError> {
        self.inner_provider
            .as_deserializing()
            .load_data(M::INFO, req)
    }
}

impl<M> DryDataProvider<M> for IntlProvider
where
    M: DataMarker + 'static,
    for<'de> <M::DataStruct as Yokeable<'de>>::Output: Deserialize<'de> + Clone,
    M::DataStruct: ZeroFrom<'static, M::DataStruct>,
{
    fn dry_load(&self, req: DataRequest<'_>) -> Result<DataResponseMetadata, DataError> {
        self.inner_provider.dry_load_data(M::INFO, req)
    }
}

impl Debug for IntlProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Icu")
            .field("locale_canonicalizer", &self.locale_canonicalizer)
            .field("locale_expander", &self.locale_expander)
            .field("locale_directionality", &self.locale_directionality)
            .field("string_normalizers", &self.string_normalizers)
            .field("case_mapper", &self.case_mapper)
            .finish_non_exhaustive()
    }
}

impl IntlProvider {
    /// Creates an [`IntlProvider`] backed by Boa's static bundled ICU4X data,
    /// sharing immutable deserialized utilities across contexts and threads.
    #[cfg(feature = "intl_bundled")]
    pub(crate) fn bundled() -> Self {
        Self {
            locale_canonicalizer: OnceCell::new(),
            locale_expander: OnceCell::new(),
            locale_directionality: OnceCell::new(),
            string_normalizers: OnceCell::new(),
            case_mapper: OnceCell::new(),
            collations: RefCell::default(),
            host_locale: None,
            default_locale: OnceCell::new(),
            collators: LocaleCache::new(),
            number_formats: LocaleCache::new(),
            date_pattern_formatters: pattern_formatter::Cache::default(),
            inner_provider: ProviderBacking::Bundled,
        }
    }

    /// Creates a new [`IntlProvider`] from a [`DynamicDryDataProvider<BufferMarker>`].
    ///
    /// # Errors
    ///
    /// Returns an error if any of the tools required cannot be constructed.
    pub(crate) fn try_new_buffer(
        provider: impl DynamicDryDataProvider<BufferMarker> + 'static,
    ) -> IntlProvider {
        Self {
            locale_canonicalizer: OnceCell::new(),
            locale_expander: OnceCell::new(),
            locale_directionality: OnceCell::new(),
            string_normalizers: OnceCell::new(),
            case_mapper: OnceCell::new(),
            collations: RefCell::default(),
            host_locale: None,
            default_locale: OnceCell::new(),
            collators: LocaleCache::new(),
            number_formats: LocaleCache::new(),
            date_pattern_formatters: pattern_formatter::Cache::default(),
            inner_provider: ProviderBacking::Custom(Box::new(provider)),
        }
    }

    /// Sets the default locale to the one that the host chose, if any.
    pub(crate) fn with_host_locale(mut self, tag: Option<String>) -> Self {
        self.host_locale = tag;
        self
    }

    /// Share immutable names between locale objects using this provider.
    /// Callers create a new JS array for every request.
    pub(crate) fn locale_collations(
        &self,
        id: &LanguageIdentifier,
        resolve: impl FnOnce() -> Rc<[JsString]>,
    ) -> Rc<[JsString]> {
        // Bound retained data even for arbitrary user-supplied identifiers.
        // Variants are variable-length, so leave those requests uncached.
        const MAX_LOCALES: usize = 128;
        if !id.variants.is_empty() {
            return resolve();
        }
        if let Some(names) = self.collations.borrow().get(id) {
            return Rc::clone(names);
        }
        let names = resolve();
        let mut cache = self.collations.borrow_mut();
        if cache.len() == MAX_LOCALES {
            // Evict only the oldest identifier, keeping other locales warm.
            cache.shift_remove_index(0);
        }
        cache.insert(id.clone(), Rc::clone(&names));
        names
    }

    /// The locale of the host, or else of the system. It stays the same for as
    /// long as the context lives, because the system needs longer to give it
    /// than most operations need to use it.
    pub(crate) fn default_locale(&self) -> Result<&Locale, IcuError> {
        if let Some(locale) = self.default_locale.get() {
            return Ok(locale);
        }
        let locale = default_locale(self.host_locale.as_deref(), self.locale_canonicalizer()?);
        Ok(self.default_locale.get_or_init(|| locale))
    }

    /// The formatters of dates that were asked for last.
    pub(crate) const fn date_pattern_formatters(&self) -> &pattern_formatter::Cache {
        &self.date_pattern_formatters
    }

    /// Gets the [`LocaleCanonicalizer`] tool.
    pub(crate) fn locale_canonicalizer(&self) -> Result<&LocaleCanonicalizer, IcuError> {
        #[cfg(feature = "intl_bundled")]
        if matches!(self.inner_provider, ProviderBacking::Bundled) {
            if let Some(lc) = BUNDLED_INTL_CACHE.locale_canonicalizer.get() {
                return Ok(lc);
            }
            let expander = self.locale_expander()?.clone();
            let buf = boa_icu_provider::buffer();
            let lc =
                LocaleCanonicalizer::try_new_with_expander_with_buffer_provider(&buf, expander)?;
            return Ok(BUNDLED_INTL_CACHE.locale_canonicalizer.get_or_init(|| lc));
        }
        if let Some(lc) = self.locale_canonicalizer.get() {
            return Ok(lc);
        }
        let expander = self.locale_expander()?.clone();
        let lc = LocaleCanonicalizer::try_new_with_expander_with_buffer_provider(
            &self.inner_provider,
            expander,
        )?;
        Ok(self.locale_canonicalizer.get_or_init(|| lc))
    }

    /// Gets the [`LocaleExpander`] tool.
    pub(crate) fn locale_expander(&self) -> Result<&LocaleExpander, IcuError> {
        #[cfg(feature = "intl_bundled")]
        if matches!(self.inner_provider, ProviderBacking::Bundled) {
            if let Some(le) = BUNDLED_INTL_CACHE.locale_expander.get() {
                return Ok(le);
            }
            let buf = boa_icu_provider::buffer();
            let le = LocaleExpander::try_new_extended_with_buffer_provider(&buf)?;
            return Ok(BUNDLED_INTL_CACHE.locale_expander.get_or_init(|| le));
        }
        if let Some(le) = self.locale_expander.get() {
            return Ok(le);
        }

        let le = LocaleExpander::try_new_extended_with_buffer_provider(&self.inner_provider)?;
        Ok(self.locale_expander.get_or_init(|| le))
    }

    /// Gets the [`LocaleDirectionality`] tool.
    pub(crate) fn locale_directionality(&self) -> Result<&LocaleDirectionality, IcuError> {
        #[cfg(feature = "intl_bundled")]
        if matches!(self.inner_provider, ProviderBacking::Bundled) {
            if let Some(ld) = BUNDLED_INTL_CACHE.locale_directionality.get() {
                return Ok(ld);
            }
            let expander = self.locale_expander()?.clone();
            let buf = boa_icu_provider::buffer();
            let ld = LocaleDirectionality::try_new_with_expander_unstable(
                &buf.as_deserializing(),
                expander,
            )?;
            return Ok(BUNDLED_INTL_CACHE.locale_directionality.get_or_init(|| ld));
        }
        if let Some(ld) = self.locale_directionality.get() {
            return Ok(ld);
        }
        let expander = self.locale_expander()?.clone();
        let ld = LocaleDirectionality::try_new_with_expander_unstable(
            &self.inner_provider.as_deserializing(),
            expander,
        )?;
        Ok(self.locale_directionality.get_or_init(|| ld))
    }

    /// Gets the [`StringNormalizers`] tools.
    pub(crate) fn string_normalizers(&self) -> Result<&StringNormalizers, IcuError> {
        #[cfg(feature = "intl_bundled")]
        if matches!(self.inner_provider, ProviderBacking::Bundled) {
            if let Some(sn) = BUNDLED_INTL_CACHE.string_normalizers.get() {
                return Ok(sn);
            }
            let buf = boa_icu_provider::buffer();
            let sn = StringNormalizers {
                nfc: ComposingNormalizer::try_new_nfc_with_buffer_provider(&buf)?,
                nfkc: ComposingNormalizer::try_new_nfkc_with_buffer_provider(&buf)?,
                nfd: DecomposingNormalizer::try_new_nfd_with_buffer_provider(&buf)?,
                nfkd: DecomposingNormalizer::try_new_nfkd_with_buffer_provider(&buf)?,
            };
            return Ok(BUNDLED_INTL_CACHE.string_normalizers.get_or_init(|| sn));
        }
        if let Some(sn) = self.string_normalizers.get() {
            return Ok(sn);
        }
        let sn = StringNormalizers {
            nfc: ComposingNormalizer::try_new_nfc_with_buffer_provider(&self.inner_provider)?,
            nfkc: ComposingNormalizer::try_new_nfkc_with_buffer_provider(&self.inner_provider)?,
            nfd: DecomposingNormalizer::try_new_nfd_with_buffer_provider(&self.inner_provider)?,
            nfkd: DecomposingNormalizer::try_new_nfkd_with_buffer_provider(&self.inner_provider)?,
        };
        Ok(self.string_normalizers.get_or_init(|| sn))
    }

    /// Gets the [`CaseMapper`] tool.
    pub(crate) fn case_mapper(&self) -> Result<&CaseMapper, IcuError> {
        #[cfg(feature = "intl_bundled")]
        if matches!(self.inner_provider, ProviderBacking::Bundled) {
            if let Some(cm) = BUNDLED_INTL_CACHE.case_mapper.get() {
                return Ok(cm);
            }
            let buf = boa_icu_provider::buffer();
            let cm = CaseMapper::try_new_with_buffer_provider(&buf)?;
            return Ok(BUNDLED_INTL_CACHE.case_mapper.get_or_init(|| cm));
        }
        if let Some(cm) = self.case_mapper.get() {
            return Ok(cm);
        }
        let cm = CaseMapper::try_new_with_buffer_provider(&self.inner_provider)?;

        Ok(self.case_mapper.get_or_init(|| cm))
    }

    /// Gets this provider with its data marker erased.
    pub(crate) fn erased_provider(&self) -> &dyn DynamicDryDataProvider<BufferMarker> {
        self
    }
}

#[cfg(all(test, feature = "intl_bundled"))]
mod tests {
    use super::IntlProvider;
    use crate::js_string;
    use icu_locale::locale;
    use std::rc::Rc;

    #[test]
    fn collation_cache_is_shared_only_within_a_provider() {
        let first = IntlProvider::try_new_buffer(boa_icu_provider::buffer());
        let second = IntlProvider::try_new_buffer(boa_icu_provider::buffer());
        let names = first.locale_collations(&locale!("de").id, || [js_string!("phonebk")].into());
        let hit = first.locale_collations(&locale!("de").id, || panic!("unexpected cache miss"));
        assert!(Rc::ptr_eq(&names, &hit));
        let other = second.locale_collations(&locale!("de").id, || [js_string!("eor")].into());
        assert_ne!(names, other);

        let variant = locale!("de-1901").id;
        first.locale_collations(&variant, || Rc::clone(&names));
        assert!(!first.collations.borrow().contains_key(&variant));
    }

    #[test]
    fn collation_cache_evicts_one_locale_at_a_time() {
        let provider = IntlProvider::try_new_buffer(boa_icu_provider::buffer());
        let names = [js_string!("emoji")].into();
        let mut previous = None;
        for a in 'a'..='z' {
            for b in 'a'..='z' {
                let id = format!("q{a}{b}").parse().unwrap();
                provider.locale_collations(&id, || Rc::clone(&names));
                if let Some(prior) = previous {
                    assert!(provider.collations.borrow().contains_key(&prior));
                }
                previous = Some(id);
            }
        }
        assert!(
            !provider
                .collations
                .borrow()
                .contains_key(&locale!("qaa").id)
        );
    }
}
