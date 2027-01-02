//! Boa's ECMAScript built-in object implementations, e.g. Object, String, Math, Array, etc.

pub mod array;
pub mod array_buffer;
pub mod async_disposable_stack;
pub mod async_function;
pub mod async_generator;
pub mod async_generator_function;
pub mod atomics;
pub mod bigint;
pub mod boolean;
pub mod dataview;
pub mod date;
pub mod disposable_stack;
pub mod error;
pub mod eval;
pub mod finalization_registry;
pub mod function;
pub mod generator;
pub mod generator_function;
#[cfg(feature = "annex-b")]
pub mod is_html_dda;
pub mod iterable;
pub mod json;
pub mod map;
pub mod math;
pub mod number;
pub mod object;
pub mod promise;
pub mod proxy;
pub mod reflect;
pub mod regexp;
pub(crate) mod resource_management;
pub mod set;
pub mod shadow_realm;
pub mod string;
pub mod symbol;
pub mod typed_array;
pub mod uri;
pub mod weak;
pub mod weak_map;
pub mod weak_set;

mod builder;

pub(crate) use builder::BuiltInBuilder;
use error::Error;
use num_traits::Zero;

#[cfg(feature = "annex-b")]
pub mod escape;

#[cfg(feature = "intl")]
pub mod intl;

pub(crate) mod options;

#[cfg(feature = "temporal")]
pub mod temporal;

pub(crate) use self::{
    array::Array,
    async_disposable_stack::AsyncDisposableStack,
    async_function::AsyncFunction,
    bigint::BigInt,
    boolean::Boolean,
    dataview::DataView,
    date::Date,
    disposable_stack::DisposableStack,
    error::{
        AggregateError, EvalError, RangeError, ReferenceError, SuppressedError, SyntaxError,
        TypeError, UriError,
    },
    eval::Eval,
    finalization_registry::FinalizationRegistry,
    function::BuiltInFunctionObject,
    json::Json,
    map::Map,
    math::Math,
    number::{IsFinite, IsNaN, Number, ParseFloat, ParseInt},
    object::OrdinaryObject,
    promise::Promise,
    proxy::Proxy,
    reflect::Reflect,
    regexp::RegExp,
    set::Set,
    shadow_realm::ShadowRealm,
    string::String,
    symbol::Symbol,
    typed_array::{
        BigInt64Array, BigUint64Array, Float32Array, Float64Array, Int8Array, Int16Array,
        Int32Array, Uint8Array, Uint8ClampedArray, Uint16Array, Uint32Array,
    },
};

use crate::{
    Context, JsResult, JsString, JsValue,
    builtins::{
        array::ArrayIterator,
        array_buffer::{ArrayBuffer, SharedArrayBuffer},
        async_generator::AsyncGenerator,
        async_generator_function::AsyncGeneratorFunction,
        atomics::Atomics,
        error::r#type::ThrowTypeError,
        generator::Generator,
        generator_function::GeneratorFunction,
        iterable::iterator_constructor::IteratorConstructor,
        iterable::iterator_helper::IteratorHelper,
        iterable::wrap_for_valid_iterator::WrapForValidIterator,
        iterable::{AsyncFromSyncIterator, AsyncIterator, Iterator},
        map::MapIterator,
        object::for_in_iterator::ForInIterator,
        regexp::RegExpStringIterator,
        set::SetIterator,
        string::StringIterator,
        typed_array::BuiltinTypedArray,
        uri::{DecodeUri, DecodeUriComponent, EncodeUri, EncodeUriComponent},
        weak::WeakRef,
        weak_map::WeakMap,
        weak_set::WeakSet,
    },
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    js_string,
    object::JsObject,
    property::{Attribute, PropertyDescriptor},
    realm::Realm,
};

/// A [Well-Known Intrinsic Object].
///
/// Well-known intrinsics are built-in objects that are explicitly referenced by the algorithms of
/// the specification and which usually have realm-specific identities.
///
/// [Well-Known Intrinsic Object]: https://tc39.es/ecma262/#sec-well-known-intrinsic-objects
pub(crate) trait IntrinsicObject {
    /// Initializes the intrinsic object.
    ///
    /// This is where the methods, properties, static methods and the constructor of a built-in must
    /// be initialized to be accessible from ECMAScript.
    fn init(realm: &Realm);

    /// Gets the intrinsic object.
    fn get(intrinsics: &Intrinsics) -> JsObject;
}

/// A [built-in object].
///
/// This trait must be implemented for any global built-in that lives in the global context of a script.
///
/// [built-in object]: https://tc39.es/ecma262/#sec-built-in-object
pub(crate) trait BuiltInObject: IntrinsicObject {
    /// Binding name of the builtin inside the global object.
    ///
    /// E.g. If you want access the properties of a `Complex` built-in with the name `Cplx` you must
    /// assign `"Cplx"` to this constant, making any property inside it accessible from ECMAScript
    /// as `Cplx.prop`
    // `JsString` can only be const-constructed for static strings.
    #[allow(clippy::declare_interior_mutable_const)]
    const NAME: JsString;

    /// Property attribute flags of the built-in. Check [`Attribute`] for more information.
    const ATTRIBUTE: Attribute = Attribute::WRITABLE
        .union(Attribute::NON_ENUMERABLE)
        .union(Attribute::CONFIGURABLE);
}

/// A [built-in object] that is also a constructor.
///
/// This trait must be implemented for any global built-in that can also be called with `new` to
/// construct an object instance e.g. `Array`, `Map` or `Object`.
///
/// [built-in object]: https://tc39.es/ecma262/#sec-built-in-object
pub(crate) trait BuiltInConstructor: BuiltInObject {
    /// The minimum storage slots that need to be allocated for the constructor's
    /// prototype object.
    ///
    /// This is always equivalent to the number of plain properties + 2 times the
    /// number of properties that require accessor functions.
    ///
    /// Note that a "storage slot" is any `JsValue` that needs to be stored
    /// in the prototype object; for accessors the storage count would need
    /// to be increased by two, since accessors can have a getter and a setter
    /// value.
    const PROTOTYPE_STORAGE_SLOTS: usize;

    /// The minimum storage slots that need to be allocated for the constructor
    /// object.
    ///
    /// This is always equivalent to the number of plain static properties + 2
    /// times the number of static properties that require accessor functions.
    ///
    /// Note that a "storage slot" is any `JsValue` that needs to be stored
    /// in the constructor object; for accessors the storage count would need
    /// to be increased by two, since accessors can have a getter and a setter
    /// value.
    const CONSTRUCTOR_STORAGE_SLOTS: usize;

    /// The amount of arguments the constructor function takes.
    const CONSTRUCTOR_ARGUMENTS: usize;

    /// The corresponding standard constructor of this constructor.
    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor;

    /// The native constructor function.
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue>;
}

fn global_binding<B: BuiltInObject>(fast_insert: bool, context: &mut Context) -> JsResult<()> {
    // Resolve the per-`B` constants here, then defer to a non-generic
    // body. Without this, the generic `define_property_or_throw` /
    // `PropertyDescriptor::builder` chain below was monomorphised once
    // per builtin (~57 copies, ~10k LLVM lines per the llvm-lines report);
    // collapsing it to a single shared body cuts compile time meaningfully.
    let intrinsic = B::get(context.intrinsics());
    define_global_binding(fast_insert, B::NAME, B::ATTRIBUTE, intrinsic, context)
}

fn define_global_binding(
    fast_insert: bool,
    name: JsString,
    attr: Attribute,
    intrinsic: JsObject,
    context: &mut Context,
) -> JsResult<()> {
    let global_object = context.global_object();
    let desc = PropertyDescriptor::builder()
        .value(intrinsic)
        .writable(attr.writable())
        .enumerable(attr.enumerable())
        .configurable(attr.configurable())
        .build();
    if fast_insert {
        global_object.insert(name, desc);
    } else {
        global_object.define_property_or_throw(name, desc, context)?;
    }
    Ok(())
}

/// [`CanonicalizeKeyedCollectionKey ( key )`][spec]
///
/// The abstract operation `CanonicalizeKeyedCollectionKey` takes argument key (an ECMAScript
/// language value) and returns an ECMAScript language value. It performs the following steps
/// when called:
///
///    1. If key is -0𝔽, return +0𝔽.
///    2. Return key.
///
/// [spec]: https://tc39.es/ecma262/multipage/keyed-collections.html#sec-canonicalizekeyedcollectionkey
pub(crate) fn canonicalize_keyed_collection_key(value: JsValue) -> JsValue {
    match value.as_number() {
        Some(n) if n.is_zero() => JsValue::new(0),
        _ => value,
    }
}

/// Borrowed form of [`canonicalize_keyed_collection_key`] that avoids cloning
/// reference-counted keys (strings, objects, symbols, bigints) on lookup.
#[inline]
pub(crate) fn canonicalize_keyed_collection_key_ref<'a>(
    value: &'a JsValue,
    zero: &'a JsValue,
) -> &'a JsValue {
    if value.as_i32().is_none() && value.as_number().is_some_and(|n| n == 0.0) {
        zero
    } else {
        value
    }
}

impl Realm {
    /// Abstract operation [`CreateIntrinsics ( realmRec )`][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createintrinsics
    pub(crate) fn initialize(&self) {
        BuiltInFunctionObject::init(self);
        OrdinaryObject::init(self);
        Iterator::init(self);
        ForInIterator::init(self);
        AsyncIterator::init(self);
        AsyncFromSyncIterator::init(self);
        IteratorConstructor::init(self);
        WrapForValidIterator::init(self);
        IteratorHelper::init(self);
        Math::init(self);
        Json::init(self);
        Array::init(self);
        ArrayIterator::init(self);
        Proxy::init(self);
        ArrayBuffer::init(self);
        SharedArrayBuffer::init(self);
        crate::module::AbstractModuleSource::init(self);
        BigInt::init(self);
        Boolean::init(self);
        Date::init(self);
        DataView::init(self);
        Map::init(self);
        MapIterator::init(self);
        IsFinite::init(self);
        IsNaN::init(self);
        ParseInt::init(self);
        ParseFloat::init(self);
        Number::init(self);
        Eval::init(self);
        Set::init(self);
        SetIterator::init(self);
        String::init(self);
        StringIterator::init(self);
        RegExp::init(self);
        RegExpStringIterator::init(self);
        BuiltinTypedArray::init(self);
        Int8Array::init(self);
        Uint8Array::init(self);
        Uint8ClampedArray::init(self);
        Int16Array::init(self);
        Uint16Array::init(self);
        Int32Array::init(self);
        Uint32Array::init(self);
        BigInt64Array::init(self);
        BigUint64Array::init(self);
        #[cfg(feature = "float16")]
        typed_array::Float16Array::init(self);
        Float32Array::init(self);
        Float64Array::init(self);
        Symbol::init(self);
        Error::init(self);
        RangeError::init(self);
        ReferenceError::init(self);
        TypeError::init(self);
        ThrowTypeError::init(self);
        SyntaxError::init(self);
        EvalError::init(self);
        UriError::init(self);
        AggregateError::init(self);
        SuppressedError::init(self);
        DisposableStack::init(self);
        AsyncDisposableStack::init(self);
        Reflect::init(self);
        Generator::init(self);
        GeneratorFunction::init(self);
        Promise::init(self);
        AsyncFunction::init(self);
        AsyncGenerator::init(self);
        AsyncGeneratorFunction::init(self);
        EncodeUri::init(self);
        EncodeUriComponent::init(self);
        DecodeUri::init(self);
        DecodeUriComponent::init(self);
        WeakRef::init(self);
        WeakMap::init(self);
        WeakSet::init(self);
        Atomics::init(self);
        FinalizationRegistry::init(self);
        ShadowRealm::init(self);

        #[cfg(feature = "annex-b")]
        {
            escape::Escape::init(self);
            escape::Unescape::init(self);
        }

        #[cfg(feature = "intl")]
        {
            intl::Intl::init(self);
            intl::Collator::init(self);
            intl::ListFormat::init(self);
            intl::Locale::init(self);
            intl::DateTimeFormat::init(self);
            intl::Segmenter::init(self);
            intl::segmenter::Segments::init(self);
            intl::segmenter::SegmentIterator::init(self);
            intl::PluralRules::init(self);
            intl::RelativeTimeFormat::init(self);
            intl::NumberFormat::init(self);
        }

        #[cfg(feature = "temporal")]
        {
            temporal::Temporal::init(self);
            temporal::Now::init(self);
            temporal::Instant::init(self);
            temporal::Duration::init(self);
            temporal::PlainDate::init(self);
            temporal::PlainTime::init(self);
            temporal::PlainDateTime::init(self);
            temporal::PlainMonthDay::init(self);
            temporal::PlainYearMonth::init(self);
            temporal::ZonedDateTime::init(self);
        }
    }
}

/// Abstract operation [`SetDefaultGlobalBindings ( realmRec )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-setdefaultglobalbindings
pub(crate) fn set_default_global_bindings(context: &mut Context) -> JsResult<()> {
    let global_object = context.global_object();
    let fast_insert = global_object.is_ordinary() && {
        let obj = global_object.borrow();
        obj.extensible()
            && obj.properties().storage.is_empty()
            && obj.properties().indexed_properties().is_known_empty()
    };

    let global_this_desc = PropertyDescriptor::builder()
        .value(context.realm().global_this().clone())
        .writable(true)
        .enumerable(false)
        .configurable(true)
        .build();
    let restricted = PropertyDescriptor::builder()
        .writable(false)
        .enumerable(false)
        .configurable(false);
    if fast_insert {
        global_object.insert(js_string!("globalThis"), global_this_desc);
        global_object.insert(
            js_string!("Infinity"),
            restricted.clone().value(f64::INFINITY).build(),
        );
        global_object.insert(
            js_string!("NaN"),
            restricted.clone().value(f64::NAN).build(),
        );
        global_object.insert(
            js_string!("undefined"),
            restricted.value(JsValue::undefined()).build(),
        );
    } else {
        global_object.define_property_or_throw(
            js_string!("globalThis"),
            global_this_desc,
            context,
        )?;
        global_object.define_property_or_throw(
            js_string!("Infinity"),
            restricted.clone().value(f64::INFINITY),
            context,
        )?;
        global_object.define_property_or_throw(
            js_string!("NaN"),
            restricted.clone().value(f64::NAN),
            context,
        )?;
        global_object.define_property_or_throw(
            js_string!("undefined"),
            restricted.value(JsValue::undefined()),
            context,
        )?;
    }

    global_binding::<BuiltInFunctionObject>(fast_insert, context)?;
    global_binding::<OrdinaryObject>(fast_insert, context)?;
    global_binding::<Math>(fast_insert, context)?;
    global_binding::<Json>(fast_insert, context)?;
    global_binding::<Array>(fast_insert, context)?;
    global_binding::<Proxy>(fast_insert, context)?;
    global_binding::<ArrayBuffer>(fast_insert, context)?;
    global_binding::<SharedArrayBuffer>(fast_insert, context)?;
    global_binding::<BigInt>(fast_insert, context)?;
    global_binding::<Boolean>(fast_insert, context)?;
    global_binding::<Date>(fast_insert, context)?;
    global_binding::<DataView>(fast_insert, context)?;
    global_binding::<Map>(fast_insert, context)?;
    global_binding::<IsFinite>(fast_insert, context)?;
    global_binding::<IsNaN>(fast_insert, context)?;
    global_binding::<ParseInt>(fast_insert, context)?;
    global_binding::<ParseFloat>(fast_insert, context)?;
    global_binding::<Number>(fast_insert, context)?;
    global_binding::<Eval>(fast_insert, context)?;
    global_binding::<Set>(fast_insert, context)?;
    global_binding::<String>(fast_insert, context)?;
    global_binding::<RegExp>(fast_insert, context)?;
    global_binding::<BuiltinTypedArray>(fast_insert, context)?;
    global_binding::<Int8Array>(fast_insert, context)?;
    global_binding::<Uint8Array>(fast_insert, context)?;
    global_binding::<Uint8ClampedArray>(fast_insert, context)?;
    global_binding::<Int16Array>(fast_insert, context)?;
    global_binding::<Uint16Array>(fast_insert, context)?;
    global_binding::<Int32Array>(fast_insert, context)?;
    global_binding::<Uint32Array>(fast_insert, context)?;
    global_binding::<BigInt64Array>(fast_insert, context)?;
    global_binding::<BigUint64Array>(fast_insert, context)?;
    #[cfg(feature = "float16")]
    global_binding::<typed_array::Float16Array>(fast_insert, context)?;
    global_binding::<Float32Array>(fast_insert, context)?;
    global_binding::<Float64Array>(fast_insert, context)?;
    global_binding::<Symbol>(fast_insert, context)?;
    global_binding::<Error>(fast_insert, context)?;
    global_binding::<RangeError>(fast_insert, context)?;
    global_binding::<ReferenceError>(fast_insert, context)?;
    global_binding::<TypeError>(fast_insert, context)?;
    global_binding::<SyntaxError>(fast_insert, context)?;
    global_binding::<EvalError>(fast_insert, context)?;
    global_binding::<UriError>(fast_insert, context)?;
    global_binding::<AggregateError>(fast_insert, context)?;
    global_binding::<SuppressedError>(fast_insert, context)?;
    global_binding::<DisposableStack>(fast_insert, context)?;
    global_binding::<AsyncDisposableStack>(fast_insert, context)?;
    global_binding::<Reflect>(fast_insert, context)?;
    global_binding::<Promise>(fast_insert, context)?;
    global_binding::<EncodeUri>(fast_insert, context)?;
    global_binding::<EncodeUriComponent>(fast_insert, context)?;
    global_binding::<DecodeUri>(fast_insert, context)?;
    global_binding::<DecodeUriComponent>(fast_insert, context)?;
    global_binding::<WeakRef>(fast_insert, context)?;
    global_binding::<WeakMap>(fast_insert, context)?;
    global_binding::<WeakSet>(fast_insert, context)?;
    global_binding::<IteratorConstructor>(fast_insert, context)?;
    global_binding::<Atomics>(fast_insert, context)?;
    global_binding::<FinalizationRegistry>(fast_insert, context)?;
    global_binding::<ShadowRealm>(fast_insert, context)?;

    #[cfg(feature = "annex-b")]
    {
        global_binding::<escape::Escape>(fast_insert, context)?;
        global_binding::<escape::Unescape>(fast_insert, context)?;
    }

    #[cfg(feature = "intl")]
    global_binding::<intl::Intl>(fast_insert, context)?;

    #[cfg(feature = "temporal")]
    {
        global_binding::<temporal::Temporal>(fast_insert, context)?;
    }

    Ok(())
}
