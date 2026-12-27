//! Shared ECMA-402 numbering system options and ICU digit resolution.

use std::cell::Cell;

use icu_decimal::{
    DecimalFormatter, DecimalFormatterPreferences, options::DecimalFormatterOptions,
    preferences::NumberingSystem, provider::DecimalDigitsV1,
};
use icu_locale::extensions::unicode::Value;
use icu_provider::{
    DataError, DataMarker, DataMarkerAttributes, DataMarkerInfo, DataRequest, DataResponse,
    DynamicDataProvider, buf::BufferMarker,
};

use super::locale::validate_extension_attribute;
use crate::{
    Context, JsObject, JsResult, builtins::options::get_option, context::icu::IntlProvider,
    js_error, js_string,
};

/// Reject malformed Unicode types, but ignore well-formed, unsupported systems.
/// A supported locale extension may still apply when an option is ignored.
pub(super) fn option(
    options: &JsObject,
    context: &mut Context,
) -> JsResult<Option<NumberingSystem>> {
    Ok(
        get_option::<Value>(options, js_string!("numberingSystem"), context)?
            .and_then(|value| NumberingSystem::try_from(value).ok()),
    )
}

pub(super) fn validate(system: &mut Option<NumberingSystem>, provider: &IntlProvider) {
    *system = system.filter(|nu| {
        let attr = DataMarkerAttributes::from_str_or_panic(nu.as_str());
        validate_extension_attribute::<DecimalDigitsV1>(attr, provider)
    });
}

/// ICU may fall back to different data for symbols and digits. Observe the
/// successful digit request on the actual formatter, including any fallback.
pub(super) struct DigitProvider<'a> {
    inner: &'a dyn DynamicDataProvider<BufferMarker>,
    system: Cell<Option<NumberingSystem>>,
}

impl<'a> DigitProvider<'a> {
    pub(super) fn new(provider: &'a IntlProvider) -> Self {
        Self {
            inner: provider.erased_provider(),
            system: Cell::new(None),
        }
    }

    pub(super) fn resolved(&self) -> JsResult<NumberingSystem> {
        self.system.get().ok_or_else(|| {
            js_error!(TypeError: "could not obtain resolved numbering system from Intl provider")
        })
    }

    /// A weekday-only date pattern, for example, may never request digits.
    pub(super) fn resolve_or_load(
        &self,
        preferences: DecimalFormatterPreferences,
    ) -> JsResult<NumberingSystem> {
        if self.system.get().is_none() {
            self.decimal(preferences)?;
        }
        self.resolved()
    }

    pub(super) fn decimal(
        &self,
        preferences: DecimalFormatterPreferences,
    ) -> JsResult<DecimalFormatter> {
        DecimalFormatter::try_new_with_buffer_provider(
            self,
            preferences,
            DecimalFormatterOptions::default(),
        )
        .map_err(|err| js_error!(TypeError: "{}", err.to_string()))
    }
}

impl DynamicDataProvider<BufferMarker> for DigitProvider<'_> {
    fn load_data(
        &self,
        marker: DataMarkerInfo,
        request: DataRequest<'_>,
    ) -> Result<DataResponse<BufferMarker>, DataError> {
        let response = self.inner.load_data(marker, request)?;
        if marker.id == DecimalDigitsV1::INFO.id {
            let system = Value::try_from_str(request.id.marker_attributes.as_str())
                .ok()
                .and_then(|value| NumberingSystem::try_from(value).ok());
            self.system.set(system);
        }
        Ok(response)
    }
}

#[cfg(all(test, feature = "intl_bundled"))]
mod tests {
    use crate::{TestAction, run_test_actions};

    #[test]
    fn number_options_validate_syntax_before_testing_for_support() {
        run_test_actions([
            TestAction::run(
                r#"
                const constructors = [
                    Intl.NumberFormat, Intl.DurationFormat,
                    Intl.DateTimeFormat, Intl.RelativeTimeFormat
                ];
                function resolve(ctor, numberingSystem) {
                    return new ctor("en-u-nu-arab", {numberingSystem}).resolvedOptions();
                }
                function rejects(ctor, invalid) {
                    try { resolve(ctor, invalid); }
                    catch (error) { return error instanceof RangeError; }
                    return false;
                }
                "#,
            ),
            TestAction::assert(
                r#"constructors.every(ctor => {
                    const opts = resolve(ctor, "unknown-abc");
                    return opts.numberingSystem === "arab" && opts.locale === "en-u-nu-arab";
                })"#,
            ),
            TestAction::assert(
                r#"constructors.every(ctor => resolve(ctor, "LaTn").numberingSystem === "latn")"#,
            ),
            TestAction::assert(
                r#"constructors.every(ctor => ["", "ab", "latn-ca", "latn_abc", "123456789", "latn-"]
                    .every(option => rejects(ctor, option)))"#,
            ),
        ]);
    }
}
