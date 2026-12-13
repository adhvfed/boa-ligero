//! Boa's implementation of the ECMAScript `%AbstractModuleSource%` intrinsic object.
//!
//! More information:
//!  - [TC39 Source Phase Imports specification][spec]
//!
//! [spec]: https://tc39.es/proposal-source-phase-imports/#sec-%abstractmodulesource%-intrinsic-object

use boa_gc::{Finalize, Trace};

use crate::{
    Context, JsNativeError, JsObject, JsResult, JsString, JsSymbol, JsValue,
    builtins::{BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject},
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    js_string,
    object::JsData,
    property::Attribute,
    realm::Realm,
};

/// An instance of a concrete subclass of `%AbstractModuleSource%` carrying the
/// `[[ModuleSourceClassName]]` internal slot.
#[derive(Debug, Clone, Trace, Finalize)]
pub(crate) struct ModuleSourceObject {
    class_name: JsString,
}

impl JsData for ModuleSourceObject {}

impl ModuleSourceObject {
    /// Creates a new `ModuleSourceObject` with the given `[[ModuleSourceClassName]]`.
    pub(crate) const fn new(class_name: JsString) -> Self {
        Self { class_name }
    }
}

/// The JavaScript `%AbstractModuleSource%` intrinsic object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AbstractModuleSource;

impl IntrinsicObject for AbstractModuleSource {
    fn init(realm: &Realm) {
        let get_to_string_tag = BuiltInBuilder::callable(realm, Self::to_string_tag)
            .name(js_string!("get [Symbol.toStringTag]"))
            .build();

        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .accessor(
                JsSymbol::to_string_tag(),
                Some(get_to_string_tag),
                None,
                Attribute::CONFIGURABLE | Attribute::NON_ENUMERABLE,
            )
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for AbstractModuleSource {
    const NAME: JsString = js_string!("AbstractModuleSource");
}

impl BuiltInConstructor for AbstractModuleSource {
    const CONSTRUCTOR_ARGUMENTS: usize = 0;
    const PROTOTYPE_STORAGE_SLOTS: usize = 2;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 0;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::abstract_module_source;

    /// `%AbstractModuleSource% ( )`
    ///
    /// Always throws a `TypeError` when called or constructed directly.
    fn constructor(_: &JsValue, _: &[JsValue], _: &mut Context) -> JsResult<JsValue> {
        // 1. Throw a TypeError exception.
        Err(JsNativeError::typ()
            .with_message("AbstractModuleSource constructor cannot be invoked directly")
            .into())
    }
}

impl AbstractModuleSource {
    /// `get %AbstractModuleSource%.prototype [ @@toStringTag ]`
    #[allow(clippy::unnecessary_wraps)]
    fn to_string_tag(this: &JsValue, _: &[JsValue], _: &mut Context) -> JsResult<JsValue> {
        // 1. Let O be the this value.
        // 2. If O is not an Object, return undefined.
        let Some(obj) = this.as_object() else {
            return Ok(JsValue::undefined());
        };
        // 3. If O does not have a [[ModuleSourceClassName]] internal slot, return undefined.
        let Some(source) = obj.downcast_ref::<ModuleSourceObject>() else {
            return Ok(JsValue::undefined());
        };
        // 4. Let name be O.[[ModuleSourceClassName]].
        // 5. Assert: name is a String.
        // 6. Return name.
        Ok(source.class_name.clone().into())
    }
}
