//! Objects with their own indexed and named properties, as Web IDL calls "legacy platform
//! objects".
//!
//! An embedder describes the behaviour of a Rust type once, as a [`LegacyPlatformObjectType`], and
//! returns it from [`JsData::legacy_platform_object_type`]. Boa then runs the internal methods that
//! [Web IDL][spec] defines, and calls the functions of the type for the items. The data stays in the
//! object, so [`JsObject::downcast_ref`] works on `this`.
//!
//! [spec]: https://webidl.spec.whatwg.org/#js-legacy-platform-objects

use std::collections::HashSet;

use crate::{
    Context, JsResult, JsString, JsValue,
    object::{
        JsObject,
        internal_methods::{
            InternalMethodPropertyContext, InternalObjectMethods, ORDINARY_METHODS, READS_NAMED,
            READS_NONE, ordinary_define_own_property, ordinary_delete, ordinary_get_own_property,
            ordinary_own_property_keys, ordinary_set,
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

/// Returns the value of the named property `name`, or `None` when the name is not supported.
///
/// An index like `5` is passed as the string `"5"` when the type has no indexed properties.
pub type NamedGetter =
    fn(this: &JsObject, name: &JsString, context: &mut Context) -> JsResult<Option<JsValue>>;

/// Returns the supported property names, each once. Boa shows the ones that are visible, in this
/// order, after the indices.
pub type NamedNames = fn(this: &JsObject, context: &mut Context) -> JsResult<Vec<JsString>>;

/// Stores `value` as the named property `name`, which can be a new one. Like an
/// [`IndexedSetter`], the function converts the value and can run script.
pub type NamedSetter =
    fn(this: &JsObject, name: &JsString, value: &JsValue, context: &mut Context) -> JsResult<()>;

/// Removes the named property `name`. Returns `false` when the property cannot be removed.
pub type NamedDeleter =
    fn(this: &JsObject, name: &JsString, context: &mut Context) -> JsResult<bool>;

/// The functions of a legacy platform object. Empty for every other object.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LegacyHooks {
    pub(crate) indexed_getter: Option<IndexedGetter>,
    pub(crate) indexed_length: Option<IndexedLength>,
    pub(crate) indexed_setter: Option<IndexedSetter>,
    pub(crate) named_getter: Option<NamedGetter>,
    pub(crate) named_names: Option<NamedNames>,
    pub(crate) named_setter: Option<NamedSetter>,
    pub(crate) named_deleter: Option<NamedDeleter>,
    /// `[LegacyOverrideBuiltIns]`.
    pub(crate) override_builtins: bool,
    /// `[LegacyUnenumerableNamedProperties]`.
    pub(crate) unenumerable_names: bool,
    /// The names of `[LegacyUnforgeable]` members.
    pub(crate) unforgeable: &'static [&'static str],
    /// Where this vtable sits in the pair of its [`LegacyPlatformObjectType`].
    pub(crate) pair: Pair,
}

/// The place of a vtable in the pair of vtables of a [`LegacyPlatformObjectType`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pair {
    /// The vtable is not part of a pair.
    Alone,
    /// The vtable of an object that may have named properties.
    MayHaveNames,
    /// The vtable of an object that has no named properties, right after the other one.
    NoNames,
}

impl LegacyHooks {
    pub(crate) const NONE: Self = Self {
        indexed_getter: None,
        indexed_length: None,
        indexed_setter: None,
        named_getter: None,
        named_names: None,
        named_setter: None,
        named_deleter: None,
        override_builtins: false,
        unenumerable_names: false,
        unforgeable: &[],
        pair: Pair::Alone,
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
///
/// # Example: named properties, like `element.dataset`
///
/// `DOMStringMap` has a named getter, setter and deleter, and `[LegacyOverrideBuiltIns]`.
///
/// ```
/// use boa_engine::{
///     Context, Finalize, JsData, JsObject, JsResult, JsString, JsValue, Source, Trace,
///     js_string, object::LegacyPlatformObjectType, property::Attribute,
/// };
///
/// #[derive(Trace, Finalize)]
/// struct Dataset(#[unsafe_ignore_trace] Vec<(String, String)>);
///
/// fn get(this: &JsObject, name: &JsString, _: &mut Context) -> JsResult<Option<JsValue>> {
///     let name = name.to_std_string_escaped();
///     let dataset = this.downcast_ref::<Dataset>().expect("a `Dataset` object");
///     let value = dataset.0.iter().find(|(key, _)| *key == name);
///     Ok(value.map(|(_, value)| JsString::from(value.as_str()).into()))
/// }
///
/// fn names(this: &JsObject, _: &mut Context) -> JsResult<Vec<JsString>> {
///     let dataset = this.downcast_ref::<Dataset>().expect("a `Dataset` object");
///     Ok(dataset.0.iter().map(|(key, _)| JsString::from(key.as_str())).collect())
/// }
///
/// fn set(
///     this: &JsObject,
///     name: &JsString,
///     value: &JsValue,
///     context: &mut Context,
/// ) -> JsResult<()> {
///     // The conversion to the IDL type comes first. It can run script, so no borrow is held.
///     let value = value.to_string(context)?.to_std_string_escaped();
///     let name = name.to_std_string_escaped();
///     {
///         let mut dataset = this.downcast_mut::<Dataset>().expect("a `Dataset` object");
///         match dataset.0.iter_mut().find(|(key, _)| *key == name) {
///             Some(entry) => entry.1 = value,
///             None => dataset.0.push((name, value)),
///         }
///     }
///     // The object has a name now, so the claim of "no names" ends before script runs again.
///     this.set_may_have_named_properties(true);
///     Ok(())
/// }
///
/// fn delete(this: &JsObject, name: &JsString, _: &mut Context) -> JsResult<bool> {
///     let name = name.to_std_string_escaped();
///     let empty = {
///         let mut dataset = this.downcast_mut::<Dataset>().expect("a `Dataset` object");
///         dataset.0.retain(|(key, _)| *key != name);
///         dataset.0.is_empty()
///     };
///     this.set_may_have_named_properties(!empty);
///     Ok(true)
/// }
///
/// static DATASET: LegacyPlatformObjectType = LegacyPlatformObjectType::new()
///     .named(get, names)
///     .named_setter(set)
///     .named_deleter(delete)
///     .legacy_override_builtins();
///
/// impl JsData for Dataset {
///     fn legacy_platform_object_type(&self) -> Option<&'static LegacyPlatformObjectType> {
///         Some(&DATASET)
///     }
/// }
///
/// let context = &mut Context::default();
/// let dataset = JsObject::from_proto_and_data(None, Dataset(Vec::new()));
/// // It has no names yet, so reads of `dataset.toString` and the like can use the caches.
/// dataset.set_may_have_named_properties(false);
/// context.register_global_property(js_string!("dataset"), dataset, Attribute::all())?;
/// let result = context.eval(Source::from_bytes(
///     "dataset.fooBar = 12; dataset.fooBar + '|' + Object.keys(dataset) + '|' + delete dataset.fooBar + '|' + dataset.fooBar",
/// ))?;
/// assert_eq!(
///     result.to_string(context)?.to_std_string_escaped(),
///     "12|fooBar|true|undefined"
/// );
/// # Ok::<(), boa_engine::JsError>(())
/// ```
#[derive(Clone, Copy, Debug)]
// SAFETY: `JsObject::set_may_have_named_properties` finds the second vtable right after the first
// one, so the order and the layout of the two fields must not change.
#[repr(C)]
pub struct LegacyPlatformObjectType {
    /// The vtable of an object that may have named properties.
    pub(crate) methods: InternalObjectMethods,
    /// The same, for an object that has none (see `JsObject::set_may_have_named_properties`).
    /// Only the cached reads differ.
    without_names: InternalObjectMethods,
}

impl LegacyPlatformObjectType {
    /// A type without items. Add them with the other methods.
    #[must_use]
    pub const fn new() -> Self {
        Self::pair(InternalObjectMethods {
            __get_own_property__: legacy_get_own_property,
            __define_own_property__: legacy_define_own_property,
            __set__: legacy_set,
            __delete__: legacy_delete,
            __own_property_keys__: legacy_own_property_keys,
            __prevent_extensions__: legacy_prevent_extensions,
            property_reads: READS_NAMED,
            ..ORDINARY_METHODS
        })
    }

    /// Makes the pair of vtables of a type from the one of an object that may have names.
    ///
    /// The second one is the same with one change: an object that has no named properties
    /// reads the keys that are not indices as an ordinary object does, even with
    /// `[LegacyOverrideBuiltIns]`.
    const fn pair(methods: InternalObjectMethods) -> Self {
        // The claim only matters to a type whose names can hide inherited properties.
        let (first, second) = if methods.legacy.override_builtins {
            (Pair::MayHaveNames, Pair::NoNames)
        } else {
            (Pair::Alone, Pair::Alone)
        };
        let methods = InternalObjectMethods {
            legacy: LegacyHooks {
                pair: first,
                ..methods.legacy
            },
            ..methods
        };
        Self {
            methods,
            without_names: InternalObjectMethods {
                property_reads: READS_NAMED,
                legacy: LegacyHooks {
                    pair: second,
                    ..methods.legacy
                },
                ..methods
            },
        }
    }

    /// Gives the objects the indexed properties `0..length`, which `getter` reads.
    ///
    /// Without an indexed setter, the properties are read-only and no property with an
    /// index can be defined, as Web IDL says.
    #[must_use]
    pub const fn indexed(self, getter: IndexedGetter, length: IndexedLength) -> Self {
        Self::pair(InternalObjectMethods {
            legacy: LegacyHooks {
                indexed_getter: Some(getter),
                indexed_length: Some(length),
                ..self.methods.legacy
            },
            ..self.methods
        })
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
        Self::pair(InternalObjectMethods {
            legacy: LegacyHooks {
                indexed_setter: Some(setter),
                ..self.methods.legacy
            },
            ..self.methods
        })
    }
}

impl LegacyPlatformObjectType {
    /// Gives the objects named properties. `getter` reads one, and `names` lists the supported names.
    ///
    /// Without [`legacy_override_builtins`](Self::legacy_override_builtins), a name is visible only
    /// when the object and its prototype chain have no property of that name.
    /// A type that inherits from another one can call this again to replace the functions.
    #[must_use]
    pub const fn named(self, getter: NamedGetter, names: NamedNames) -> Self {
        let legacy = LegacyHooks {
            named_getter: Some(getter),
            named_names: Some(names),
            ..self.methods.legacy
        };
        Self::pair(InternalObjectMethods {
            property_reads: reads_of(&legacy),
            legacy,
            ..self.methods
        })
    }

    /// Lets scripts write the named properties, with `setter`. It needs [`named`](Self::named) first.
    #[must_use]
    pub const fn named_setter(self, setter: NamedSetter) -> Self {
        assert!(
            self.methods.legacy.named_getter.is_some(),
            "a named setter needs a named getter: call `named` first"
        );
        Self::pair(InternalObjectMethods {
            legacy: LegacyHooks {
                named_setter: Some(setter),
                ..self.methods.legacy
            },
            ..self.methods
        })
    }

    /// Lets scripts delete the named properties, with `deleter`. It needs [`named`](Self::named) first.
    #[must_use]
    pub const fn named_deleter(self, deleter: NamedDeleter) -> Self {
        assert!(
            self.methods.legacy.named_getter.is_some(),
            "a named deleter needs a named getter: call `named` first"
        );
        Self::pair(InternalObjectMethods {
            legacy: LegacyHooks {
                named_deleter: Some(deleter),
                ..self.methods.legacy
            },
            ..self.methods
        })
    }

    /// `[LegacyOverrideBuiltIns]`: a visible name hides the properties of the prototype chain.
    /// It needs [`named`](Self::named) first.
    ///
    /// Reads of other properties of the object, like `form.action`, then have to check the names,
    /// so Boa does not serve them from its inline caches.
    #[must_use]
    pub const fn legacy_override_builtins(self) -> Self {
        assert!(
            self.methods.legacy.named_getter.is_some(),
            "LegacyOverrideBuiltIns needs a named getter: call `named` first"
        );
        let legacy = LegacyHooks {
            override_builtins: true,
            ..self.methods.legacy
        };
        Self::pair(InternalObjectMethods {
            property_reads: reads_of(&legacy),
            legacy,
            ..self.methods
        })
    }

    /// `[LegacyUnenumerableNamedProperties]`: the named properties are not enumerable.
    /// It needs [`named`](Self::named) first.
    #[must_use]
    pub const fn legacy_unenumerable_named_properties(self) -> Self {
        assert!(
            self.methods.legacy.named_getter.is_some(),
            "LegacyUnenumerableNamedProperties needs a named getter: call `named` first"
        );
        Self::pair(InternalObjectMethods {
            legacy: LegacyHooks {
                unenumerable_names: true,
                ..self.methods.legacy
            },
            ..self.methods
        })
    }

    /// `[[IsHTMLDDA]]`: `typeof` gives `"undefined"`, the object is falsy, and `==` finds it equal
    /// to `null` and `undefined`, like `document.all`. This has no effect in a build without the
    /// `annex-b` feature. The objects are not callable.
    #[must_use]
    pub const fn html_dda(self) -> Self {
        Self::pair(InternalObjectMethods {
            is_html_dda: true,
            ..self.methods
        })
    }

    /// The names of the members that are `[LegacyUnforgeable]`. The embedder defines them as own
    /// properties, and a named property never answers for them.
    #[must_use]
    pub const fn unforgeable_names(self, names: &'static [&'static str]) -> Self {
        Self::pair(InternalObjectMethods {
            legacy: LegacyHooks {
                unforgeable: names,
                ..self.methods.legacy
            },
            ..self.methods
        })
    }
}

/// How an object that has these functions reads a string or symbol key that is not an index.
///
/// Without `[LegacyOverrideBuiltIns]`, a property of the prototype chain wins over a named
/// property, and an own property always does. So a read that finds a property on the object or its
/// chain is the same as the ordinary read, and a read that finds none is not cached anywhere. With
/// it, a named property can hide an inherited property at any time.
const fn reads_of(legacy: &LegacyHooks) -> u8 {
    if legacy.override_builtins {
        READS_NONE
    } else {
        READS_NAMED
    }
}

impl LegacyPlatformObjectType {
    /// The vtable that a new object of this type starts with. It is the only way to get a vtable
    /// from a type, and it makes the address of the whole type known to
    /// [`switch_vtable`](switch_vtable).
    pub(crate) fn vtable(&'static self) -> &'static InternalObjectMethods {
        // The provenance of this pointer covers the whole type, and not only the field that
        // the object will point to. `switch_vtable` needs the other field later.
        let _ = std::ptr::from_ref(self).expose_provenance();
        &self.methods
    }
}

/// Returns the other vtable of the type that `current` is a field of, if the claim of an object
/// that has `current` must change to `may_have_names`. Returns `None` when there is nothing to
/// change.
///
/// This cannot fail, which an embedder relies on when it switches back to "may have names".
pub(crate) fn switch_vtable(
    current: &'static InternalObjectMethods,
    may_have_names: bool,
) -> Option<&'static InternalObjectMethods> {
    let first = match (current.legacy.pair, may_have_names) {
        (Pair::MayHaveNames, true) | (Pair::NoNames, false) | (Pair::Alone, _) => return None,
        (Pair::MayHaveNames, false) => true,
        (Pair::NoNames, true) => false,
    };
    let offset = if first {
        std::mem::offset_of!(LegacyPlatformObjectType, methods)
    } else {
        std::mem::offset_of!(LegacyPlatformObjectType, without_names)
    };
    let address = std::ptr::from_ref(current).addr() - offset;
    let whole = std::ptr::with_exposed_provenance::<LegacyPlatformObjectType>(address);
    // SAFETY: A vtable that has the mark `MayHaveNames` or `NoNames` is the field `methods` or
    // `without_names` of a `LegacyPlatformObjectType`, because
    //  - only `LegacyPlatformObjectType::pair` sets the mark, and it stores both tables in the two
    //    fields of the one value that it returns, `methods` with `MayHaveNames` and `without_names`
    //    with `NoNames`;
    //  - an object gets such a table only from `LegacyPlatformObjectType::vtable`, which returns
    //    `&self.methods` and nothing else. Its only caller is `JsData::internal_methods`. The type
    //    `InternalObjectMethods` has no name outside of this crate, so code of an embedder cannot
    //    write an `internal_methods` of its own that returns a copy of a marked table, and
    //    no function of the public API returns a table or a field of the type.
    // So `address` is the address of a `LegacyPlatformObjectType` that `vtable` was called on. That
    // call needed a `&'static` reference, so the value is alive for the rest of the program and is
    // never moved or modified. The call also exposed the provenance of a pointer to the whole value,
    // which `with_exposed_provenance` picks up, so a reference to the other field is allowed.
    let whole = unsafe { &*whole };
    Some(if first {
        &whole.without_names
    } else {
        &whole.methods
    })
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

/// The result of [`read_index`].
pub(crate) enum IndexRead {
    /// The object has no indexed properties, or it may have an own property with the index. The
    /// ordinary `[[Get]]` has to run.
    Ordinary,
    /// The value of the indexed property.
    Value(JsValue),
    /// The getter did not support the index, and the object has no own property with it. The
    /// lookup goes on with the prototype, with no second call of the getter.
    Unsupported,
}

/// Reads the indexed property `index` of a legacy platform object for `object[index]`, without a
/// property descriptor.
#[inline(never)]
pub(crate) fn read_index(obj: &JsObject, index: u32, context: &mut Context) -> JsResult<IndexRead> {
    let Some(getter) = obj.vtable().legacy.indexed_getter else {
        return Ok(IndexRead::Ordinary);
    };
    if let Some(value) = indexed_value(obj, getter, index, context)? {
        return Ok(IndexRead::Value(value));
    }
    // An object that supports indexed properties refuses to define one, so it has no own
    // property with an index. Check it, because this is the spec's `OrdinaryGetOwnProperty`.
    let no_own_elements = obj
        .try_borrow()
        .is_ok_and(|object| object.properties().indexed_properties.is_known_empty());
    Ok(if no_own_elements {
        IndexRead::Unsupported
    } else {
        IndexRead::Ordinary
    })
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

/// The text that a property key has when it is a name: a string, or an index on an object that
/// has no indexed properties. Symbols are no names.
fn name_of(key: &PropertyKey, hooks: &LegacyHooks) -> Option<JsString> {
    match key {
        PropertyKey::String(name) => Some(name.clone()),
        PropertyKey::Index(index) if hooks.indexed_getter.is_none() => {
            Some(JsString::from(index.get().to_string()))
        }
        _ => None,
    }
}

/// Whether the object or its prototype chain has a property that hides the named property `key`.
///
/// This is the second half of the spec's named property visibility algorithm. The lookups start
/// with a context of their own, because they must not leave a cache slot behind.
fn hidden_by_properties(
    obj: &JsObject,
    key: &PropertyKey,
    hooks: &LegacyHooks,
    context: &mut Context,
) -> JsResult<bool> {
    // The lookups of the prototypes can come back here for another legacy platform object, so a
    // long prototype chain of them would use a lot of native stack.
    context.enter_native_nesting()?;
    let hidden = hidden_by_properties_unguarded(obj, key, hooks, context);
    context.leave_native_nesting();
    hidden
}

fn hidden_by_properties_unguarded(
    obj: &JsObject,
    key: &PropertyKey,
    hooks: &LegacyHooks,
    context: &mut Context,
) -> JsResult<bool> {
    let context = &mut InternalMethodPropertyContext::new(context);
    if obj.borrow().properties().contains_key(key) {
        return Ok(true);
    }
    if hooks.override_builtins {
        return Ok(false);
    }
    let mut prototype = obj.__get_prototype_of__(context)?;
    while let Some(current) = prototype {
        if current.__get_own_property__(key, context)?.is_some() {
            return Ok(true);
        }
        prototype = current.__get_prototype_of__(context)?;
    }
    Ok(false)
}

/// The value of the named property `key` if it is visible on the object.
fn visible_named_value(
    obj: &JsObject,
    key: &PropertyKey,
    hooks: &LegacyHooks,
    context: &mut Context,
) -> JsResult<Option<JsValue>> {
    let (Some(getter), Some(name)) = (hooks.named_getter, name_of(key, hooks)) else {
        return Ok(None);
    };
    let Some(value) = call_hook(context, |context| getter(obj, &name, context))? else {
        return Ok(None);
    };
    Ok((!hidden_by_properties(obj, key, hooks, context)?).then_some(value))
}

/// `LegacyPlatformObjectGetOwnProperty(O, P, ignoreNamedProps)`.
fn legacy_platform_object_get_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    ignore_named: bool,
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
    // An index that is not supported is no named property either, when there are indexed ones.
    // With the claim that there are no named properties, nothing asks for one.
    if !ignore_named
        && hooks.pair != Pair::NoNames
        && let Some(value) = visible_named_value(obj, key, &hooks, context)?
    {
        return Ok(Some(
            PropertyDescriptor::builder()
                .value(value)
                .writable(hooks.named_setter.is_some())
                .enumerable(!hooks.unenumerable_names)
                .configurable(true)
                .build(),
        ));
    }
    #[cfg(test)]
    tests::ORDINARY_LOOKUPS.with(|count| count.set(count.get() + 1));
    ordinary_get_own_property(obj, key, context)
}

/// [`[[GetOwnProperty]]`][spec] of a legacy platform object.
///
/// [spec]: https://webidl.spec.whatwg.org/#legacy-platform-object-getownproperty
fn legacy_get_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<Option<PropertyDescriptor>> {
    legacy_platform_object_get_own_property(obj, key, false, context)
}

fn is_unforgeable(hooks: &LegacyHooks, name: &JsString) -> bool {
    hooks
        .unforgeable
        .iter()
        .any(|unforgeable| *name == *unforgeable)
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
    if let Some(getter) = hooks.named_getter
        && let Some(name) = name_of(key, &hooks)
        && !is_unforgeable(&hooks, &name)
    {
        let creating = if hooks.named_setter.is_none() {
            call_hook(context, |context| getter(obj, &name, context))?.is_none()
        } else {
            false
        };
        if hooks.override_builtins || !obj.borrow().properties().contains_key(key) {
            if !creating && hooks.named_setter.is_none() {
                return Ok(false);
            }
            if let Some(setter) = hooks.named_setter {
                if !desc.is_data_descriptor() {
                    return Ok(false);
                }
                let value = desc.value().cloned().unwrap_or_default();
                call_hook(context, |context| setter(obj, &name, &value, context))?;
                return Ok(true);
            }
        }
    }
    ordinary_define_own_property(obj, key, desc, context)
}

/// [`[[Set]]`][spec] of a legacy platform object.
///
/// The set of an object whose prototype is another legacy platform object calls this function
/// again, so each level counts as a nested native call.
///
/// [spec]: https://webidl.spec.whatwg.org/#legacy-platform-object-set
fn legacy_set(
    obj: &JsObject,
    key: PropertyKey,
    value: JsValue,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    context.enter_native_nesting()?;
    let result = legacy_set_unguarded(obj, key, value, receiver, context);
    context.leave_native_nesting();
    result
}

fn legacy_set_unguarded(
    obj: &JsObject,
    key: PropertyKey,
    value: JsValue,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    let hooks = obj.vtable().legacy;
    let indexed = matches!(key, PropertyKey::Index(_)) && hooks.indexed_getter.is_some();
    if !indexed && (hooks.named_getter.is_none() || matches!(key, PropertyKey::Symbol(_))) {
        return ordinary_set(obj, key, value, receiver, context);
    }

    let same_receiver = receiver
        .as_object()
        .is_some_and(|receiver| JsObject::equals(&receiver, obj));
    if same_receiver {
        if let PropertyKey::Index(index) = &key
            && let Some(setter) = hooks.indexed_setter
        {
            call_hook(context, |context| setter(obj, index.get(), &value, context))?;
            return Ok(true);
        }
        // Web IDL asks for a named setter when "P is a String", and an index is a String too.
        // An indexed setter, if there is one, has already taken the index.
        if let Some(setter) = hooks.named_setter
            && let Some(name) = match &key {
                PropertyKey::String(name) => Some(name.clone()),
                PropertyKey::Index(index) => Some(JsString::from(index.get().to_string())),
                PropertyKey::Symbol(_) => None,
            }
        {
            call_hook(context, |context| setter(obj, &name, &value, context))?;
            return Ok(true);
        }
    }

    // `LegacyPlatformObjectGetOwnProperty(O, P, true)`: the named properties are not looked at.
    let own = legacy_platform_object_get_own_property(obj, &key, true, context)?;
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
    let own = if let Some(own) = own {
        own
    } else {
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
    let hooks = obj.vtable().legacy;
    if visible_named_value(obj, key, &hooks, context)?.is_some() {
        let (Some(deleter), Some(name)) = (hooks.named_deleter, name_of(key, &hooks)) else {
            return Ok(false);
        };
        return call_hook(context, |context| deleter(obj, &name, context));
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
    if let Some(names) = hooks.named_names {
        let names = call_hook(context, |context| names(obj, context))?;
        context.check_loop_iterations(names.len() as u64)?;
        let mut seen = HashSet::with_capacity(names.len());
        for name in names {
            let key = PropertyKey::from(name);
            // An index is not a name of an object that has indexed properties.
            if hooks.indexed_getter.is_some() && matches!(key, PropertyKey::Index(_)) {
                continue;
            }
            if seen.insert(key.clone()) && !hidden_by_properties(obj, &key, &hooks, context)? {
                keys.push(key);
            }
        }
    }
    keys.extend(ordinary_own_property_keys(obj, context)?);
    Ok(keys)
}

#[cfg(test)]
mod tests;
