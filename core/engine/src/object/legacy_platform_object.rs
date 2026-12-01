//! Objects with their own indexed and named properties, as Web IDL calls "legacy platform
//! objects".
//!
//! An embedder describes the behaviour of a Rust type once, as a [`LegacyPlatformObjectType`], and
//! returns it from [`JsData::legacy_platform_object_type`]. Boa then runs the internal methods that
//! [Web IDL][spec] defines, and calls the functions of the type for the items. The data stays in the
//! object, so [`JsObject::downcast_ref`] works on `this`.
//!
//! [spec]: https://webidl.spec.whatwg.org/#js-legacy-platform-objects

use crate::{
    Context, JsResult, JsValue,
    object::{
        JsObject,
        internal_methods::{
            InternalMethodPropertyContext, InternalObjectMethods, ORDINARY_METHODS, READS_NAMED,
            ordinary_define_own_property, ordinary_delete, ordinary_get, ordinary_get_own_property,
            ordinary_has_property, ordinary_own_property_keys, ordinary_set, ordinary_try_get,
        },
    },
    property::{PropertyDescriptor, PropertyKey},
};

/// Returns the value of an indexed property, or `None` when the index is not supported.
///
/// `this` is the object that the property is read from. Do not hold a borrow of its data when the
/// function runs script, and expect that the items can change between two calls.
pub type IndexedGetter =
    fn(this: &JsObject, index: u32, context: &mut Context) -> JsResult<Option<JsValue>>;

/// Returns the number of supported indexed properties. The supported indices are `0..length`.
pub type IndexedLength = fn(this: &JsObject, context: &mut Context) -> JsResult<u32>;

/// Stores `value` as the indexed property `index`, which can be a new one.
///
/// The function converts `value` to the IDL type of the property first, and then sets or adds the
/// item. The conversion can run script that changes the object. The setter can run script too, so
/// do not hold a borrow of the data of `this` while it runs. After the setter returns, the engine
/// does not use anything that it knew about the object before.
pub type IndexedSetter =
    fn(this: &JsObject, index: u32, value: &JsValue, context: &mut Context) -> JsResult<()>;

/// The functions of a legacy platform object. Empty for every other object.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LegacyHooks {
    pub(crate) indexed_getter: Option<IndexedGetter>,
    pub(crate) indexed_length: Option<IndexedLength>,
    pub(crate) indexed_setter: Option<IndexedSetter>,
}

impl LegacyHooks {
    pub(crate) const NONE: Self = Self {
        indexed_getter: None,
        indexed_length: None,
        indexed_setter: None,
    };
}

/// The behaviour of a Rust type whose objects have their own indexed and named properties.
///
/// Build it in a `static` with the `const fn` methods, and return it from
/// [`JsData::legacy_platform_object_type`]. The value is `Copy`: a type that inherits the
/// operations of another one starts from the other one and replaces a function.
///
/// # Example
///
/// ```
/// use boa_engine::{
///     Context, Finalize, JsData, JsObject, JsResult, JsValue, Trace,
///     object::LegacyPlatformObjectType,
/// };
///
/// #[derive(Trace, Finalize)]
/// struct Numbers(#[unsafe_ignore_trace] Vec<i32>);
///
/// fn item(this: &JsObject, index: u32, _: &mut Context) -> JsResult<Option<JsValue>> {
///     let numbers = this.downcast_ref::<Numbers>().expect("a `Numbers` object");
///     Ok(numbers.0.get(index as usize).map(|&n| JsValue::from(n)))
/// }
///
/// fn length(this: &JsObject, _: &mut Context) -> JsResult<u32> {
///     let numbers = this.downcast_ref::<Numbers>().expect("a `Numbers` object");
///     Ok(numbers.0.len() as u32)
/// }
///
/// static NUMBERS: LegacyPlatformObjectType =
///     LegacyPlatformObjectType::new().indexed(item, length);
///
/// impl JsData for Numbers {
///     fn legacy_platform_object_type(&self) -> Option<&'static LegacyPlatformObjectType> {
///         Some(&NUMBERS)
///     }
/// }
///
/// let context = &mut Context::default();
/// let numbers = JsObject::from_proto_and_data(None, Numbers(vec![10, 20]));
/// context.register_global_property(
///     boa_engine::js_string!("numbers"),
///     numbers,
///     boa_engine::property::Attribute::all(),
/// )?;
/// let sum = context.eval(boa_engine::Source::from_bytes("numbers[0] + numbers[1]"))?;
/// assert_eq!(sum.to_i32(context)?, 30);
/// # Ok::<(), boa_engine::JsError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct LegacyPlatformObjectType {
    pub(crate) methods: InternalObjectMethods,
}

impl LegacyPlatformObjectType {
    /// A type without items. Add them with the other methods.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            methods: InternalObjectMethods {
                __get_own_property__: legacy_get_own_property,
                __define_own_property__: legacy_define_own_property,
                __has_property__: legacy_has_property,
                __get__: legacy_get,
                __try_get__: legacy_try_get,
                __set__: legacy_set,
                __delete__: legacy_delete,
                __own_property_keys__: legacy_own_property_keys,
                __prevent_extensions__: legacy_prevent_extensions,
                property_reads: READS_NAMED,
                ..ORDINARY_METHODS
            },
        }
    }

    /// Gives the objects the indexed properties `0..length`, which `getter` reads.
    ///
    /// Without an indexed setter, the properties are read-only and no property with an
    /// index can be defined, as Web IDL says.
    #[must_use]
    pub const fn indexed(self, getter: IndexedGetter, length: IndexedLength) -> Self {
        Self {
            methods: InternalObjectMethods {
                legacy: LegacyHooks {
                    indexed_getter: Some(getter),
                    indexed_length: Some(length),
                    ..self.methods.legacy
                },
                ..self.methods
            },
        }
    }

    /// Lets scripts write the indexed properties, with `setter`.
    ///
    /// Web IDL allows a setter only for an interface that has a getter, so this panics, at
    /// compile time in a `static`, when [`indexed`](Self::indexed) did not come first.
    #[must_use]
    pub const fn indexed_setter(self, setter: IndexedSetter) -> Self {
        assert!(
            self.methods.legacy.indexed_getter.is_some(),
            "an indexed setter needs an indexed getter: call `indexed` first"
        );
        Self {
            methods: InternalObjectMethods {
                legacy: LegacyHooks {
                    indexed_setter: Some(setter),
                    ..self.methods.legacy
                },
                ..self.methods
            },
        }
    }
}

impl Default for LegacyPlatformObjectType {
    fn default() -> Self {
        Self::new()
    }
}

/// Runs a function of the embedder as one more nested native call, because it can run script.
fn call_hook<R>(
    context: &mut Context,
    hook: impl FnOnce(&mut Context) -> JsResult<R>,
) -> JsResult<R> {
    context.enter_native_nesting()?;
    let result = hook(context);
    context.leave_native_nesting();
    result
}

/// The value of the indexed property `index`, or `None` when the object does not support it.
fn indexed_value(
    obj: &JsObject,
    getter: IndexedGetter,
    index: u32,
    context: &mut Context,
) -> JsResult<Option<JsValue>> {
    call_hook(context, |context| getter(obj, index, context))
}

/// `LegacyPlatformObjectGetOwnProperty` for an index that the object supports.
fn indexed_descriptor(value: JsValue, writable: bool) -> PropertyDescriptor {
    PropertyDescriptor::builder()
        .value(value)
        .writable(writable)
        .enumerable(true)
        .configurable(true)
        .build()
}

/// [`[[GetOwnProperty]]`][spec] of a legacy platform object.
///
/// [spec]: https://webidl.spec.whatwg.org/#legacy-platform-object-getownproperty
fn legacy_get_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<Option<PropertyDescriptor>> {
    let hooks = obj.vtable().legacy;
    if let PropertyKey::Index(index) = key
        && let Some(getter) = hooks.indexed_getter
        && let Some(value) = indexed_value(obj, getter, index.get(), context)?
    {
        return Ok(Some(indexed_descriptor(
            value,
            hooks.indexed_setter.is_some(),
        )));
    }
    #[cfg(test)]
    tests::ORDINARY_LOOKUPS.with(|count| count.set(count.get() + 1));
    ordinary_get_own_property(obj, key, context)
}

/// [`[[DefineOwnProperty]]`][spec] of a legacy platform object.
///
/// [spec]: https://webidl.spec.whatwg.org/#legacy-platform-object-defineownproperty
fn legacy_define_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    desc: PropertyDescriptor,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    let hooks = obj.vtable().legacy;
    // An object that supports indexed properties never gets an own property with an index.
    if let PropertyKey::Index(index) = key
        && hooks.indexed_getter.is_some()
    {
        let (true, Some(setter)) = (desc.is_data_descriptor(), hooks.indexed_setter) else {
            return Ok(false);
        };
        let value = desc.value().cloned().unwrap_or_default();
        call_hook(context, |context| setter(obj, index.get(), &value, context))?;
        return Ok(true);
    }
    ordinary_define_own_property(obj, key, desc, context)
}

/// `[[HasProperty]]` of a legacy platform object. This is the ordinary operation, without the
/// descriptor that it would build for an index.
fn legacy_has_property(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    if let PropertyKey::Index(index) = key
        && let Some(getter) = obj.vtable().legacy.indexed_getter
    {
        if indexed_value(obj, getter, index.get(), context)?.is_some() {
            return Ok(true);
        }
        return match obj.__get_prototype_of__(context)? {
            Some(parent) => parent.__has_property__(key, context),
            None => Ok(false),
        };
    }
    ordinary_has_property(obj, key, context)
}

/// `[[Get]]` of a legacy platform object. This is the ordinary operation, without the descriptor
/// that it would build for an index.
fn legacy_get(
    obj: &JsObject,
    key: &PropertyKey,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<JsValue> {
    if let PropertyKey::Index(index) = key
        && let Some(getter) = obj.vtable().legacy.indexed_getter
    {
        if let Some(value) = indexed_value(obj, getter, index.get(), context)? {
            return Ok(value);
        }
        return match obj.__get_prototype_of__(context)? {
            Some(parent) => parent.__get__(key, receiver, context),
            None => Ok(JsValue::undefined()),
        };
    }
    ordinary_get(obj, key, receiver, context)
}

/// The combination of `[[HasProperty]]` and `[[Get]]` that the ordinary operations offer.
fn legacy_try_get(
    obj: &JsObject,
    key: &PropertyKey,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<Option<JsValue>> {
    if let PropertyKey::Index(index) = key
        && let Some(getter) = obj.vtable().legacy.indexed_getter
    {
        if let Some(value) = indexed_value(obj, getter, index.get(), context)? {
            return Ok(Some(value));
        }
        return match obj.__get_prototype_of__(context)? {
            Some(parent) => parent.__try_get__(key, receiver, context),
            None => Ok(None),
        };
    }
    ordinary_try_get(obj, key, receiver, context)
}

/// [`[[Set]]`][spec] of a legacy platform object.
///
/// [spec]: https://webidl.spec.whatwg.org/#legacy-platform-object-set
fn legacy_set(
    obj: &JsObject,
    key: PropertyKey,
    value: JsValue,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    let hooks = obj.vtable().legacy;
    let PropertyKey::Index(index) = &key else {
        return ordinary_set(obj, key, value, receiver, context);
    };
    let Some(getter) = hooks.indexed_getter else {
        return ordinary_set(obj, key, value, receiver, context);
    };

    if let Some(setter) = hooks.indexed_setter
        && receiver
            .as_object()
            .is_some_and(|receiver| JsObject::equals(&receiver, obj))
    {
        call_hook(context, |context| setter(obj, index.get(), &value, context))?;
        return Ok(true);
    }

    // `LegacyPlatformObjectGetOwnProperty(O, P, true)`: an index that the object supports.
    let own = match indexed_value(obj, getter, index.get(), context)? {
        Some(value) => Some(indexed_descriptor(value, hooks.indexed_setter.is_some())),
        None => ordinary_get_own_property(obj, &key, context)?,
    };
    set_with_own_descriptor(obj, key, value, receiver, own, context)
}

/// `OrdinarySetWithOwnDescriptor`, for a descriptor that the caller has already looked up.
fn set_with_own_descriptor(
    obj: &JsObject,
    key: PropertyKey,
    value: JsValue,
    receiver: JsValue,
    own: Option<PropertyDescriptor>,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    let own = match own {
        Some(own) => own,
        None => {
            // a. Let parent be ? O.[[GetPrototypeOf]]().
            // b. If parent is not null, return ? parent.[[Set]](P, V, Receiver).
            if let Some(parent) = obj.__get_prototype_of__(context)? {
                return parent.__set__(key, value, receiver, context);
            }
            // c. Else, set ownDesc to a writable, enumerable, configurable data property.
            PropertyDescriptor::builder()
                .value(JsValue::undefined())
                .writable(true)
                .enumerable(true)
                .configurable(true)
                .build()
        }
    };

    if own.is_data_descriptor() {
        if !own.expect_writable() {
            return Ok(false);
        }
        let Some(receiver) = receiver.as_object() else {
            return Ok(false);
        };
        if let Some(existing) = receiver.__get_own_property__(&key, context)? {
            if existing.is_accessor_descriptor() || !existing.expect_writable() {
                return Ok(false);
            }
            return receiver.__define_own_property__(
                &key,
                PropertyDescriptor::builder().value(value).build(),
                context,
            );
        }
        return receiver.create_data_property_with_slot(key, value, context);
    }

    match own.set() {
        Some(set) if !set.is_undefined() => {
            set.call(&receiver, &[value], context)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// [`[[Delete]]`][spec] of a legacy platform object.
///
/// [spec]: https://webidl.spec.whatwg.org/#legacy-platform-object-delete
fn legacy_delete(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    if let PropertyKey::Index(index) = key
        && let Some(getter) = obj.vtable().legacy.indexed_getter
    {
        // A property with a supported index cannot be deleted. Any other index is not there.
        let supported = indexed_value(obj, getter, index.get(), context)?.is_some();
        return Ok(!supported);
    }
    ordinary_delete(obj, key, context)
}

/// [`[[PreventExtensions]]`][spec] of a legacy platform object. It fails, so the object stays
/// extensible.
///
/// [spec]: https://webidl.spec.whatwg.org/#legacy-platform-object-preventextensions
#[allow(clippy::unnecessary_wraps)]
fn legacy_prevent_extensions(_: &JsObject, _: &mut Context) -> JsResult<bool> {
    Ok(false)
}

/// [`[[OwnPropertyKeys]]`][spec] of a legacy platform object: the supported indices, then the
/// ordinary keys.
///
/// [spec]: https://webidl.spec.whatwg.org/#legacy-platform-object-ownpropertykeys
fn legacy_own_property_keys(obj: &JsObject, context: &mut Context) -> JsResult<Vec<PropertyKey>> {
    let hooks = obj.vtable().legacy;
    let mut keys = Vec::new();
    if let Some(length) = hooks.indexed_length {
        // The largest array index is `u32::MAX - 1`.
        let length = call_hook(context, |context| length(obj, context))?.min(u32::MAX - 1);
        context.check_loop_iterations(u64::from(length))?;
        keys.extend((0..length).map(PropertyKey::from));
    }
    keys.extend(ordinary_own_property_keys(obj, context)?);
    Ok(keys)
}

#[cfg(test)]
mod tests;
