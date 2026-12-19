//! This module defines the object internal methods.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!
//! [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots

use core::ptr::fn_addr_eq;
use std::ops::{Deref, DerefMut};

use super::{
    JsPrototype, PROTOTYPE,
    shape::slot::{Slot, SlotAttributes},
};
use crate::{
    Context, JsNativeError, JsResult,
    context::intrinsics::{StandardConstructor, StandardConstructors},
    object::JsObject,
    property::{DescriptorKind, PropertyDescriptor, PropertyKey},
    value::JsValue,
    vm::source_info::NativeSourceInfo,
};

pub(crate) use super::legacy_platform_object::LegacyHooks;

pub(crate) mod immutable_prototype;
pub(crate) mod prototype;
pub(crate) mod string;

/// A lightweight wrapper around [`Context`] used in [`InternalObjectMethods`].
#[derive(Debug)]
pub(crate) struct InternalMethodPropertyContext<'ctx> {
    context: &'ctx mut Context,
    slot: Slot,
}

impl<'ctx> InternalMethodPropertyContext<'ctx> {
    /// Create a new [`InternalMethodPropertyContext`].
    pub(crate) fn new(context: &'ctx mut Context) -> Self {
        Self {
            context,
            slot: Slot::new(),
        }
    }

    /// Gets the [`Slot`] associated with this [`InternalMethodPropertyContext`].
    #[inline]
    pub(crate) fn slot(&mut self) -> &mut Slot {
        &mut self.slot
    }
}

impl Deref for InternalMethodPropertyContext<'_> {
    type Target = Context;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.context
    }
}

impl DerefMut for InternalMethodPropertyContext<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.context
    }
}

impl<'context> From<&'context mut Context> for InternalMethodPropertyContext<'context> {
    #[inline]
    fn from(context: &'context mut Context) -> Self {
        Self::new(context)
    }
}

/// A lightweight wrapper around [`Context`] used in internal call methods.
#[derive(Debug)]
pub(crate) struct InternalMethodCallContext<'ctx> {
    context: &'ctx mut Context,
    native_source_info: NativeSourceInfo,
}

impl<'ctx> InternalMethodCallContext<'ctx> {
    /// Create a new [`InternalMethodCallContext`].
    #[inline]
    #[cfg_attr(feature = "native-backtrace", track_caller)]
    pub(crate) fn new(context: &'ctx mut Context) -> Self {
        Self {
            context,
            native_source_info: NativeSourceInfo::caller(),
        }
    }

    /// Create a new [`InternalMethodCallContext`].
    #[inline]
    pub(crate) fn with_native_source_info(
        context: &'ctx mut Context,
        native_source_info: NativeSourceInfo,
    ) -> Self {
        Self {
            context,
            native_source_info,
        }
    }

    #[inline]
    pub(crate) fn context(&mut self) -> &mut Context {
        self.context
    }

    #[inline]
    pub(crate) fn native_source_info(&self) -> NativeSourceInfo {
        self.native_source_info
    }
}

impl Deref for InternalMethodCallContext<'_> {
    type Target = Context;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.context
    }
}

impl DerefMut for InternalMethodCallContext<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.context
    }
}

impl<'context> From<&'context mut Context> for InternalMethodCallContext<'context> {
    #[inline]
    fn from(context: &'context mut Context) -> Self {
        Self::new(context)
    }
}

impl JsObject {
    /// Internal method `[[GetPrototypeOf]]`
    ///
    /// Return either the prototype of this object or null.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-getprototypeof
    #[track_caller]
    pub(crate) fn __get_prototype_of__(&self, context: &mut Context) -> JsResult<JsPrototype> {
        (self.vtable().__get_prototype_of__)(self, context)
    }

    /// Internal method `[[SetPrototypeOf]]`
    ///
    /// Set the property of a specified object to another object or `null`.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-setprototypeof-v
    pub(crate) fn __set_prototype_of__(
        &self,
        val: JsPrototype,
        context: &mut Context,
    ) -> JsResult<bool> {
        (self.vtable().__set_prototype_of__)(self, val, context)
    }

    /// Internal method `[[IsExtensible]]`
    ///
    /// Check if the object is extensible.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-isextensible
    pub(crate) fn __is_extensible__(&self, context: &mut Context) -> JsResult<bool> {
        (self.vtable().__is_extensible__)(self, context)
    }

    /// Internal method `[[PreventExtensions]]`
    ///
    /// Disable extensibility for this object.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-preventextensions
    pub(crate) fn __prevent_extensions__(&self, context: &mut Context) -> JsResult<bool> {
        (self.vtable().__prevent_extensions__)(self, context)
    }

    /// Internal method `[[GetOwnProperty]]`
    ///
    /// Get the specified property of this object.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-getownproperty-p
    pub(crate) fn __get_own_property__(
        &self,
        key: &PropertyKey,
        context: &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<Option<PropertyDescriptor>> {
        (self.vtable().__get_own_property__)(self, key, context)
    }

    /// Internal method `[[DefineOwnProperty]]`
    ///
    /// Define a new property of this object.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-defineownproperty-p-desc
    pub(crate) fn __define_own_property__(
        &self,
        key: &PropertyKey,
        desc: PropertyDescriptor,
        context: &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<bool> {
        (self.vtable().__define_own_property__)(self, key, desc, context)
    }

    /// Internal method `[[hasProperty]]`.
    ///
    /// Check if the object or its prototype has the required property.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-hasproperty-p
    pub(crate) fn __has_property__(
        &self,
        key: &PropertyKey,
        context: &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<bool> {
        (self.vtable().__has_property__)(self, key, context)
    }

    /// Internal optimization method.
    ///
    /// This method combines the internal methods `[[hasProperty]]` and `[[Get]]`.
    ///
    /// More information:
    ///  - [ECMAScript reference hasProperty][spec0]
    ///  - [ECMAScript reference get][spec1]
    ///
    /// [spec0]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-hasproperty-p
    /// [spec1]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-get-p-receiver
    pub(crate) fn __try_get__(
        &self,
        key: &PropertyKey,
        receiver: JsValue,
        context: &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<Option<JsValue>> {
        (self.vtable().__try_get__)(self, key, receiver, context)
    }

    /// Internal method `[[Get]]`
    ///
    /// Get the specified property of this object or its prototype.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-get-p-receiver
    pub(crate) fn __get__(
        &self,
        key: &PropertyKey,
        receiver: JsValue,
        context: &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<JsValue> {
        (self.vtable().__get__)(self, key, receiver, context)
    }

    /// Internal method `[[Set]]`
    ///
    /// Set the specified property of this object or its prototype to the provided value.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-set-p-v-receiver
    pub(crate) fn __set__(
        &self,
        key: PropertyKey,
        value: JsValue,
        receiver: JsValue,
        context: &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<bool> {
        (self.vtable().__set__)(self, key, value, receiver, context)
    }

    /// Internal method `[[Delete]]`
    ///
    /// Delete the specified own property of this object.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-delete-p
    pub(crate) fn __delete__(
        &self,
        key: &PropertyKey,
        context: &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<bool> {
        (self.vtable().__delete__)(self, key, context)
    }

    /// Internal method `[[OwnPropertyKeys]]`
    ///
    /// Get all the keys of the properties of this object.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinary-object-internal-methods-and-internal-slots-ownpropertykeys
    #[track_caller]
    pub(crate) fn __own_property_keys__(
        &self,
        context: &mut Context,
    ) -> JsResult<Vec<PropertyKey>> {
        (self.vtable().__own_property_keys__)(self, context)
    }

    /// Internal method `[[Call]]`
    ///
    /// The caller must ensure that the following values are pushed on the stack.
    ///
    /// Stack: `this, function, arg0, arg1, ..., argN`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ecmascript-function-objects-call-thisargument-argumentslist
    #[track_caller]
    pub(crate) fn __call__(&self, argument_count: usize) -> CallValue {
        CallValue::Pending {
            func: self.vtable().__call__,
            object: self.clone(),
            argument_count,
            native_source_info: NativeSourceInfo::caller(),
        }
    }

    /// Internal method `[[Construct]]`
    ///
    /// The caller must ensure that the following values are pushed on the stack.
    ///
    /// Stack: `function, arg0, arg1, ..., argN, new.target`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ecmascript-function-objects-construct-argumentslist-newtarget
    #[track_caller]
    pub(crate) fn __construct__(&self, argument_count: usize) -> CallValue {
        CallValue::Pending {
            func: self.vtable().__construct__,
            object: self.clone(),
            argument_count,
            native_source_info: NativeSourceInfo::caller(),
        }
    }
}

/// Definitions of the internal object methods for ordinary objects.
///
/// If you want to implement an exotic object, create a new `static InternalObjectMethods`
/// overriding the desired internal methods with the definitions of the spec
/// and set all other methods to the default ordinary values, if necessary.
///
/// E.g. `string::STRING_EXOTIC_INTERNAL_METHODS`
///
/// Then, reference this static in the creation phase of an `ObjectData`.
///
/// E.g. `ObjectData::string`
pub(crate) static ORDINARY_INTERNAL_METHODS: InternalObjectMethods = ORDINARY_METHODS;

/// The value of [`ORDINARY_INTERNAL_METHODS`], for constants that start from it.
pub(crate) const ORDINARY_METHODS: InternalObjectMethods = InternalObjectMethods {
    __get_prototype_of__: ordinary_get_prototype_of,
    __set_prototype_of__: ordinary_set_prototype_of,
    __is_extensible__: ordinary_is_extensible,
    __prevent_extensions__: ordinary_prevent_extensions,
    __get_own_property__: ordinary_get_own_property,
    __define_own_property__: ordinary_define_own_property,
    __has_property__: ordinary_has_property,
    __try_get__: ordinary_try_get,
    __get__: ordinary_get,
    __set__: ordinary_set,
    __delete__: ordinary_delete,
    __own_property_keys__: ordinary_own_property_keys,
    __call__: non_existent_call,
    __construct__: non_existent_construct,
    property_reads: READS_ALL,
    legacy: LegacyHooks::NONE,
    is_html_dda: false,
    tag: VTABLE_TAG_ORDINARY,
};

/// The internal representation of the internal methods of a `JsObject`.
///
/// This struct allows us to dynamically dispatch exotic objects with their
/// exclusive definitions of the internal methods, without having to
/// resort to `dyn Object`.
///
/// For a guide on how to implement exotic internal methods, see `ORDINARY_INTERNAL_METHODS`.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::type_complexity, clippy::struct_field_names)]
pub struct InternalObjectMethods {
    pub(crate) __get_prototype_of__: fn(&JsObject, &mut Context) -> JsResult<JsPrototype>,
    pub(crate) __set_prototype_of__: fn(&JsObject, JsPrototype, &mut Context) -> JsResult<bool>,
    pub(crate) __is_extensible__: fn(&JsObject, &mut Context) -> JsResult<bool>,
    pub(crate) __prevent_extensions__: fn(&JsObject, &mut Context) -> JsResult<bool>,
    pub(crate) __get_own_property__: fn(
        &JsObject,
        &PropertyKey,
        &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<Option<PropertyDescriptor>>,
    pub(crate) __define_own_property__: fn(
        &JsObject,
        &PropertyKey,
        PropertyDescriptor,
        &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<bool>,
    pub(crate) __has_property__:
        fn(&JsObject, &PropertyKey, &mut InternalMethodPropertyContext<'_>) -> JsResult<bool>,
    pub(crate) __get__: fn(
        &JsObject,
        &PropertyKey,
        JsValue,
        &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<JsValue>,
    pub(crate) __try_get__: fn(
        &JsObject,
        &PropertyKey,
        JsValue,
        &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<Option<JsValue>>,
    pub(crate) __set__: fn(
        &JsObject,
        PropertyKey,
        JsValue,
        JsValue,
        &mut InternalMethodPropertyContext<'_>,
    ) -> JsResult<bool>,
    pub(crate) __delete__:
        fn(&JsObject, &PropertyKey, &mut InternalMethodPropertyContext<'_>) -> JsResult<bool>,
    pub(crate) __own_property_keys__:
        fn(&JsObject, context: &mut Context) -> JsResult<Vec<PropertyKey>>,
    pub(crate) __call__: fn(
        &JsObject,
        argument_count: usize,
        context: &mut InternalMethodCallContext<'_>,
    ) -> JsResult<CallValue>,
    pub(crate) __construct__: fn(
        &JsObject,
        argument_count: usize,
        context: &mut InternalMethodCallContext<'_>,
    ) -> JsResult<CallValue>,
    /// Which keys [`JsObject::uses_ordinary_property_reads`] and [`JsObject::uses_ordinary_named_reads`]
    /// may treat as ordinary: [`READS_ALL`], [`READS_NAMED`] or [`READS_NONE`]. Clear it for vtables
    /// that override property reads or own-property lookup.
    pub(crate) property_reads: u8,
    /// The functions of a legacy platform object. Empty for every other vtable.
    pub(crate) legacy: LegacyHooks,
    /// Whether the objects have the `[[IsHTMLDDA]]` internal slot.
    pub(crate) is_html_dda: bool,
    /// Packed `u32` tag stored inside `GcRefCell`'s header (bits `0..24` = vtable index,
    /// bits `27..32` = capability flags), or [`VTABLE_TAG_DYNAMIC`] for embedder-created
    /// `LegacyPlatformObjectType` tables registered on first use.
    pub(crate) tag: u32,
}

/// Bit 31 of `GcRefCell::tag`: set iff `__get_prototype_of__ != ordinary_get_prototype_of`.
pub(crate) const VTABLE_FLAG_NON_ORDINARY_PROTO: u32 = 1 << 31;
/// Bit 30 of `GcRefCell::tag`: set iff `property_reads & READS_NAMED == 0` (`READS_NONE`).
/// Always set whenever [`VTABLE_FLAG_NON_ORDINARY_PROTO`] is set.
pub(crate) const VTABLE_FLAG_NOT_READS_NAMED: u32 = 1 << 30;
/// Bit 29 of `GcRefCell::tag`: set iff `property_reads != READS_ALL`.
/// Always set whenever [`VTABLE_FLAG_NOT_READS_NAMED`] is set.
pub(crate) const VTABLE_FLAG_NOT_READS_ALL: u32 = 1 << 29;
/// Bit 28 of `GcRefCell::tag`: set iff any of `__get_own_property__`, `__set__`,
/// `__get_prototype_of__`, or `__define_own_property__` is non-ordinary.
/// Always set whenever [`VTABLE_FLAG_NOT_READS_ALL`] is set.
pub(crate) const VTABLE_FLAG_NON_ORDINARY_OWN_WRITE: u32 = 1 << 28;
/// Bit 27 of `GcRefCell::tag`: set iff `is_html_dda == true`.
pub(crate) const VTABLE_FLAG_HTML_DDA: u32 = 1 << 27;

/// Low 24 bits of `GcRefCell::tag`: index into [`STATIC_VTABLES`] or the dynamic registry.
pub(crate) const VTABLE_INDEX_MASK: u32 = (1 << 24) - 1;
/// Sentinel stored in [`InternalObjectMethods::tag`] for dynamically registered vtables.
pub(crate) const VTABLE_TAG_DYNAMIC: u32 = u32::MAX;

const VTABLE_FLAGS_EXOTIC_READS_NONE: u32 =
    VTABLE_FLAG_NOT_READS_NAMED | VTABLE_FLAG_NOT_READS_ALL | VTABLE_FLAG_NON_ORDINARY_OWN_WRITE;
const VTABLE_FLAGS_EXOTIC_PROTO: u32 =
    VTABLE_FLAG_NON_ORDINARY_PROTO | VTABLE_FLAGS_EXOTIC_READS_NONE;

pub(crate) const VTABLE_TAG_ORDINARY: u32 = 0x0000;
pub(crate) const VTABLE_TAG_ARRAY: u32 = VTABLE_FLAG_NON_ORDINARY_OWN_WRITE | 0x0001;
pub(crate) const VTABLE_TAG_ORDINARY_FUNCTION: u32 = 0x0002;
pub(crate) const VTABLE_TAG_ORDINARY_CONSTRUCTOR: u32 = 0x0003;
pub(crate) const VTABLE_TAG_NATIVE_FUNCTION: u32 = 0x0004;
pub(crate) const VTABLE_TAG_NATIVE_CONSTRUCTOR: u32 = 0x0005;
pub(crate) const VTABLE_TAG_BOUND_FUNCTION: u32 = 0x0006;
pub(crate) const VTABLE_TAG_BOUND_CONSTRUCTOR: u32 = 0x0007;
pub(crate) const VTABLE_TAG_WRAPPED_FUNCTION: u32 = 0x0008;
pub(crate) const VTABLE_TAG_IMMUTABLE_PROTOTYPE: u32 = 0x0009;
#[cfg(feature = "annex-b")]
pub(crate) const VTABLE_TAG_IS_HTML_DDA: u32 = VTABLE_FLAG_HTML_DDA | 0x000a;
pub(crate) const VTABLE_TAG_STRING_EXOTIC: u32 = VTABLE_FLAGS_EXOTIC_READS_NONE | 0x000b;
pub(crate) const VTABLE_TAG_TYPED_ARRAY: u32 = VTABLE_FLAGS_EXOTIC_READS_NONE | 0x000c;
pub(crate) const VTABLE_TAG_MAPPED_ARGUMENTS: u32 = VTABLE_FLAGS_EXOTIC_READS_NONE | 0x000d;
pub(crate) const VTABLE_TAG_MODULE_NAMESPACE: u32 = VTABLE_FLAGS_EXOTIC_PROTO | 0x000e;
pub(crate) const VTABLE_TAG_PROXY_BASIC: u32 = VTABLE_FLAGS_EXOTIC_PROTO | 0x000f;
pub(crate) const VTABLE_TAG_PROXY_CALLABLE: u32 = VTABLE_FLAGS_EXOTIC_PROTO | 0x0010;
pub(crate) const VTABLE_TAG_PROXY_CONSTRUCTOR: u32 = VTABLE_FLAGS_EXOTIC_PROTO | 0x0011;

/// 64-bit masks against the little-endian `(tag: u32, borrow: u32)` word at
/// `JsObject::JIT_TAG_BORROW_OFFSET` (`((borrow as u64) << 32) | (tag as u64)`).
///
/// Every mask is a sign-extended 32-bit immediate so x86-64 encodes `test r64, imm32`
/// without `movabs`, testing both `borrow == 0` and the corresponding capability bits in one op.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) const VTABLE_MASK_BORROW_OR_NON_ORDINARY_PROTO: i64 =
    VTABLE_FLAG_NON_ORDINARY_PROTO.cast_signed() as i64;
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) const VTABLE_MASK_BORROW_OR_NOT_READS_NAMED: i64 =
    (VTABLE_FLAG_NON_ORDINARY_PROTO | VTABLE_FLAG_NOT_READS_NAMED).cast_signed() as i64;
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) const VTABLE_MASK_BORROW_OR_NOT_READS_ALL: i64 =
    (VTABLE_FLAG_NON_ORDINARY_PROTO | VTABLE_FLAG_NOT_READS_NAMED | VTABLE_FLAG_NOT_READS_ALL)
        .cast_signed() as i64;
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) const VTABLE_MASK_BORROW_OR_NON_ORDINARY_OWN_WRITE: i64 = (VTABLE_FLAG_NON_ORDINARY_PROTO
    | VTABLE_FLAG_NOT_READS_NAMED
    | VTABLE_FLAG_NOT_READS_ALL
    | VTABLE_FLAG_NON_ORDINARY_OWN_WRITE)
    .cast_signed() as i64;

pub(crate) static STATIC_VTABLES: [&InternalObjectMethods; 18] = [
    &ORDINARY_INTERNAL_METHODS,
    &crate::builtins::array::ARRAY_EXOTIC_INTERNAL_METHODS,
    &crate::builtins::function::ORDINARY_FUNCTION_METHODS,
    &crate::builtins::function::ORDINARY_CONSTRUCTOR_METHODS,
    &crate::native_function::NATIVE_FUNCTION_METHODS,
    &crate::native_function::NATIVE_CONSTRUCTOR_METHODS,
    &crate::builtins::function::BOUND_FUNCTION_METHODS,
    &crate::builtins::function::BOUND_CONSTRUCTOR_METHODS,
    &crate::builtins::shadow_realm::WRAPPED_FUNCTION_METHODS,
    &immutable_prototype::IMMUTABLE_PROTOTYPE_EXOTIC_INTERNAL_METHODS,
    #[cfg(feature = "annex-b")]
    &crate::builtins::is_html_dda::IS_HTML_DDA_INTERNAL_METHODS,
    #[cfg(not(feature = "annex-b"))]
    &ORDINARY_INTERNAL_METHODS,
    &string::STRING_EXOTIC_INTERNAL_METHODS,
    &crate::builtins::typed_array::TYPED_ARRAY_EXOTIC_INTERNAL_METHODS,
    &crate::builtins::function::arguments::MAPPED_ARGUMENTS_EXOTIC_INTERNAL_METHODS,
    &crate::module::MODULE_NAMESPACE_EXOTIC_INTERNAL_METHODS,
    &crate::builtins::proxy::PROXY_BASIC_METHODS,
    &crate::builtins::proxy::PROXY_CALLABLE_METHODS,
    &crate::builtins::proxy::PROXY_CONSTRUCTOR_METHODS,
];

/// Computes the capability flag bits of `methods`, enforcing the monotonic hierarchy:
/// `NON_ORDINARY_PROTO => NOT_READS_NAMED => NOT_READS_ALL => NON_ORDINARY_OWN_WRITE`.
pub(crate) fn compute_vtable_flags(methods: &InternalObjectMethods) -> u32 {
    let mut flags = 0u32;
    let non_ordinary_proto = !fn_addr_eq(
        methods.__get_prototype_of__,
        ORDINARY_INTERNAL_METHODS.__get_prototype_of__,
    );
    let not_reads_named = methods.property_reads & READS_NAMED == 0;
    let not_reads_all = methods.property_reads != READS_ALL;
    let non_ordinary_own_write = non_ordinary_proto
        || !fn_addr_eq(
            methods.__get_own_property__,
            ORDINARY_INTERNAL_METHODS.__get_own_property__,
        )
        || !fn_addr_eq(methods.__set__, ORDINARY_INTERNAL_METHODS.__set__)
        || !fn_addr_eq(
            methods.__define_own_property__,
            ORDINARY_INTERNAL_METHODS.__define_own_property__,
        );
    if non_ordinary_proto {
        flags |= VTABLE_FLAGS_EXOTIC_PROTO;
    } else if not_reads_named {
        flags |= VTABLE_FLAGS_EXOTIC_READS_NONE;
    } else if not_reads_all {
        flags |= VTABLE_FLAG_NOT_READS_ALL | VTABLE_FLAG_NON_ORDINARY_OWN_WRITE;
    } else if non_ordinary_own_write {
        flags |= VTABLE_FLAG_NON_ORDINARY_OWN_WRITE;
    }
    if methods.is_html_dda {
        flags |= VTABLE_FLAG_HTML_DDA;
    }
    flags
}

struct DynamicVTableRegistry {
    by_ptr: rustc_hash::FxHashMap<usize, u32>,
    by_index: Vec<&'static InternalObjectMethods>,
}

static DYNAMIC_VTABLES: std::sync::LazyLock<std::sync::RwLock<DynamicVTableRegistry>> =
    std::sync::LazyLock::new(|| {
        std::sync::RwLock::new(DynamicVTableRegistry {
            by_ptr: rustc_hash::FxHashMap::default(),
            by_index: Vec::new(),
        })
    });

#[cold]
#[inline(never)]
fn register_dynamic_vtable(methods: &'static InternalObjectMethods) -> u32 {
    let key = std::ptr::from_ref(methods).addr();
    if let Ok(guard) = DYNAMIC_VTABLES.read()
        && let Some(&tag) = guard.by_ptr.get(&key)
    {
        return tag;
    }
    let mut guard = DYNAMIC_VTABLES
        .write()
        .expect("dynamic vtable registry poisoned");
    if let Some(&tag) = guard.by_ptr.get(&key) {
        return tag;
    }
    let idx = STATIC_VTABLES.len() + guard.by_index.len();
    assert!(
        idx <= VTABLE_INDEX_MASK as usize,
        "exceeded maximum number of distinct InternalObjectMethods vtables"
    );
    let tag = compute_vtable_flags(methods) | (idx as u32);
    guard.by_index.push(methods);
    guard.by_ptr.insert(key, tag);
    tag
}

#[cold]
#[inline(never)]
fn dynamic_vtable_from_index(idx: usize) -> &'static InternalObjectMethods {
    let guard = DYNAMIC_VTABLES
        .read()
        .expect("dynamic vtable registry poisoned");
    guard.by_index[idx - STATIC_VTABLES.len()]
}

/// Returns the packed 32-bit `GcRefCell` tag for `methods`.
///
/// For all built-in static vtables this is a single field load (and constant-folds for
/// statically known vtables). Embedder `LegacyPlatformObjectType` vtables register once
/// on first use.
#[inline]
pub(crate) fn vtable_tag(methods: &'static InternalObjectMethods) -> u32 {
    let tag = methods.tag;
    if tag != VTABLE_TAG_DYNAMIC {
        return tag;
    }
    register_dynamic_vtable(methods)
}

/// Resolves a packed 32-bit `GcRefCell` tag back to its `&'static InternalObjectMethods`.
#[inline]
pub(crate) fn vtable_from_tag(tag: u32) -> &'static InternalObjectMethods {
    let idx = (tag & VTABLE_INDEX_MASK) as usize;
    if let Some(&methods) = STATIC_VTABLES.get(idx) {
        return methods;
    }
    dynamic_vtable_from_index(idx)
}

/// Reads of no key are known to be ordinary.
pub(crate) const READS_NONE: u8 = 0;

/// A property of a string or symbol key that is not an index, and that a lookup **found** on the
/// object or on its prototype chain, is the one that an ordinary lookup finds. A cache or a fast
/// path may use this for a hit only. It must never use it for a miss: the key can still be a
/// named property of a legacy platform object (`Storage` has names, and no override), and only the
/// generic lookup asks the embedder. So a miss goes to the generic lookup.
pub(crate) const READS_NAMED: u8 = 1;

/// Reads of every key are ordinary.
pub(crate) const READS_ALL: u8 = 3;

/// The return value of an internal method (`[[Call]]` or `[[Construct]]`).
///
/// This is done to avoid recursion.
#[allow(variant_size_differences)]
pub(crate) enum CallValue {
    /// Calling is ready, the frames have been setup.
    ///
    /// Requires calling [`Context::run()`].
    Ready,

    /// Further processing is needed.
    Pending {
        func: fn(
            &JsObject,
            argument_count: usize,
            context: &mut InternalMethodCallContext<'_>,
        ) -> JsResult<CallValue>,
        object: JsObject,
        argument_count: usize,
        native_source_info: NativeSourceInfo,
    },

    /// The value has been computed and is the first element on the stack.
    Complete,
}

impl CallValue {
    #[cold]
    #[inline(never)]
    fn resolve_pending(
        mut func: fn(
            &JsObject,
            argument_count: usize,
            context: &mut InternalMethodCallContext<'_>,
        ) -> JsResult<CallValue>,
        mut object: JsObject,
        mut argument_count: usize,
        mut native_source_info: NativeSourceInfo,
        context: &mut Context,
    ) -> JsResult<bool> {
        loop {
            match func(
                &object,
                argument_count,
                &mut InternalMethodCallContext::with_native_source_info(
                    context,
                    native_source_info,
                ),
            )? {
                CallValue::Ready => return Ok(false),
                CallValue::Complete => return Ok(true),
                CallValue::Pending {
                    func: next_func,
                    object: next_object,
                    argument_count: next_argument_count,
                    native_source_info: next_native_source_info,
                } => {
                    func = next_func;
                    object = next_object;
                    argument_count = next_argument_count;
                    native_source_info = next_native_source_info;
                }
            }
        }
    }

    /// Resolves the [`CallValue`], and return if the value is complete.
    #[cfg_attr(feature = "native-backtrace", track_caller)]
    #[inline]
    pub(crate) fn resolve(self, context: &mut Context) -> JsResult<bool> {
        match self {
            CallValue::Ready => Ok(false),
            CallValue::Complete => Ok(true),
            CallValue::Pending {
                func,
                object,
                argument_count,
                native_source_info,
            } => Self::resolve_pending(func, object, argument_count, native_source_info, context),
        }
    }
}

/// Abstract operation `OrdinaryGetPrototypeOf`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinarygetprototypeof
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn ordinary_get_prototype_of(
    obj: &JsObject,
    _context: &mut Context,
) -> JsResult<JsPrototype> {
    // 1. Return O.[[Prototype]].
    Ok(obj.prototype().clone())
}

/// Abstract operation `OrdinarySetPrototypeOf`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinarysetprototypeof
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn ordinary_set_prototype_of(
    obj: &JsObject,
    val: JsPrototype,
    _: &mut Context,
) -> JsResult<bool> {
    // 1. Assert: Either Type(V) is Object or Type(V) is Null.
    // 2. Let current be O.[[Prototype]].
    let current = obj.prototype();

    // 3. If SameValue(V, current) is true, return true.
    if val == current {
        return Ok(true);
    }

    // 4. Let extensible be O.[[Extensible]].
    // 5. If extensible is false, return false.
    if !obj.extensible() {
        return Ok(false);
    }

    // 6. Let p be V.
    let mut p = val.clone();

    // 7. Let done be false.
    // 8. Repeat, while done is false,
    // a. If p is null, set done to true.
    while let Some(proto) = p {
        // b. Else if SameValue(p, O) is true, return false.
        if &proto == obj {
            return Ok(false);
        }
        // c. Else,
        // i. If p.[[GetPrototypeOf]] is not the ordinary object internal method defined
        // in 10.1.1, set done to true.
        else if proto.vtable().__get_prototype_of__ as usize
            != ordinary_get_prototype_of as *const () as usize
        {
            break;
        }
        // ii. Else, set p to p.[[Prototype]].
        p = proto.prototype();
    }

    // 9. Set O.[[Prototype]] to V.
    obj.set_prototype(val);

    // 10. Return true.
    Ok(true)
}

/// Abstract operation `OrdinaryIsExtensible`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinaryisextensible
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn ordinary_is_extensible(obj: &JsObject, _context: &mut Context) -> JsResult<bool> {
    // 1. Return O.[[Extensible]].
    Ok(obj.borrow().extensible())
}

/// Abstract operation `OrdinaryPreventExtensions`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinarypreventextensions
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn ordinary_prevent_extensions(
    obj: &JsObject,
    _context: &mut Context,
) -> JsResult<bool> {
    // 1. Set O.[[Extensible]] to false.
    obj.borrow_mut().set_extensible(false);

    // 2. Return true.
    Ok(true)
}

/// Abstract operation `OrdinaryGetOwnProperty`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinarygetownproperty
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn ordinary_get_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<Option<PropertyDescriptor>> {
    // 1. Assert: IsPropertyKey(P) is true.
    // 2. If O does not have an own property with key P, return undefined.
    // 3. Let D be a newly created Property Descriptor with no fields.
    // 4. Let X be O's own property whose key is P.
    // 5. If X is a data property, then
    //      a. Set D.[[Value]] to the value of X's [[Value]] attribute.
    //      b. Set D.[[Writable]] to the value of X's [[Writable]] attribute.
    // 6. Else,
    //      a. Assert: X is an accessor property.
    //      b. Set D.[[Get]] to the value of X's [[Get]] attribute.
    //      c. Set D.[[Set]] to the value of X's [[Set]] attribute.
    // 7. Set D.[[Enumerable]] to the value of X's [[Enumerable]] attribute.
    // 8. Set D.[[Configurable]] to the value of X's [[Configurable]] attribute.
    // 9. Return D.
    Ok(obj.borrow().properties.get_with_slot(key, context.slot()))
}

/// Abstract operation `OrdinaryDefineOwnProperty`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinarydefineownproperty
pub(crate) fn ordinary_define_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    desc: PropertyDescriptor,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    // 1. Let current be ? O.[[GetOwnProperty]](P).
    let current = obj.__get_own_property__(key, context)?;

    // 2. Let extensible be ? IsExtensible(O).
    let extensible = obj.__is_extensible__(context)?;

    // 3. Return ValidateAndApplyPropertyDescriptor(O, P, extensible, Desc, current).
    Ok(validate_and_apply_property_descriptor(
        Some((obj, key)),
        extensible,
        desc,
        current,
        context.slot(),
    ))
}

/// Abstract operation `OrdinaryHasProperty`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinaryhasproperty
pub(crate) fn ordinary_has_property(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    // The loop continues with the prototype while it uses this same function, so that the
    // length of a prototype chain does not use native stack.
    let mut holder: Option<JsObject> = None;
    loop {
        let current = holder.as_ref().unwrap_or(obj);

        // 1. Assert: IsPropertyKey(P) is true.
        // 2. Let hasOwn be ? O.[[GetOwnProperty]](P).
        // 3. If hasOwn is not undefined, return true.
        if current.__get_own_property__(key, context)?.is_some() {
            return Ok(true);
        }

        // 4. Let parent be ? O.[[GetPrototypeOf]]().
        let parent = current.__get_prototype_of__(context)?;

        context.slot().set_not_cacheable_if_already_prototype();
        context.slot().attributes |= SlotAttributes::PROTOTYPE;

        // 5. If parent is not null, then
        // a. Return ? parent.[[HasProperty]](P).
        // 6. Return false.
        let Some(parent) = parent else {
            return Ok(false);
        };
        if !fn_addr_eq(
            parent.vtable().__has_property__,
            ORDINARY_INTERNAL_METHODS.__has_property__,
        ) {
            return parent.__has_property__(key, context);
        }
        holder = Some(parent);
    }
}

/// Abstract operation `OrdinaryGet`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinaryget
pub(crate) fn ordinary_get(
    obj: &JsObject,
    key: &PropertyKey,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<JsValue> {
    // The loop continues with the prototype while it uses this same function, so that the
    // length of a prototype chain does not use native stack.
    let mut holder: Option<JsObject> = None;
    loop {
        let current = holder.as_ref().unwrap_or(obj);

        // Fast path for ordinary own-property lookup: reads simple indexed or named data values
        // directly without materializing a `PropertyDescriptor` and cloning the value twice.
        if fn_addr_eq(
            current.vtable().__get_own_property__,
            ORDINARY_INTERNAL_METHODS.__get_own_property__,
        ) {
            let fast = {
                let borrowed = current.borrow();
                match key {
                    PropertyKey::Index(index) => borrowed
                        .properties
                        .indexed_properties
                        .get_simple_value(index.get()),
                    _ => match borrowed.properties.shape.lookup(key) {
                        Some(slot) if !slot.attributes.is_accessor_descriptor() => {
                            let out_slot = context.slot();
                            out_slot.index = slot.index;
                            out_slot.attributes = (out_slot.attributes
                                & SlotAttributes::INLINE_CACHE_BITS)
                                | slot.attributes
                                | SlotAttributes::FOUND;
                            Some(Some(
                                borrowed.properties.storage[slot.index as usize].clone(),
                            ))
                        }
                        None => Some(None),
                        Some(_) => None,
                    },
                }
            };
            match fast {
                Some(Some(value)) => return Ok(value),
                Some(None) => {
                    let Some(parent) = current.__get_prototype_of__(context)? else {
                        return Ok(JsValue::undefined());
                    };
                    context.slot().set_not_cacheable_if_already_prototype();
                    context.slot().attributes |= SlotAttributes::PROTOTYPE;

                    if !fn_addr_eq(parent.vtable().__get__, ORDINARY_INTERNAL_METHODS.__get__) {
                        return parent.__get__(key, receiver, context);
                    }
                    holder = Some(parent);
                    continue;
                }
                None => {}
            }
        }

        // 1. Assert: IsPropertyKey(P) is true.
        // 2. Let desc be ? O.[[GetOwnProperty]](P).
        match current.__get_own_property__(key, context)? {
            // If desc is undefined, then
            None => {
                // a. Let parent be ? O.[[GetPrototypeOf]]().
                let Some(parent) = current.__get_prototype_of__(context)? else {
                    // b. If parent is null, return undefined.
                    return Ok(JsValue::undefined());
                };
                context.slot().set_not_cacheable_if_already_prototype();
                context.slot().attributes |= SlotAttributes::PROTOTYPE;

                // c. Return ? parent.[[Get]](P, Receiver).
                if !fn_addr_eq(parent.vtable().__get__, ORDINARY_INTERNAL_METHODS.__get__) {
                    return parent.__get__(key, receiver, context);
                }
                holder = Some(parent);
            }
            Some(ref desc) => {
                return match desc.kind() {
                    // 4. If IsDataDescriptor(desc) is true, return desc.[[Value]].
                    DescriptorKind::Data {
                        value: Some(value), ..
                    } => Ok(value.clone()),
                    // 5. Assert: IsAccessorDescriptor(desc) is true.
                    // 6. Let getter be desc.[[Get]].
                    DescriptorKind::Accessor { get: Some(get), .. } if !get.is_undefined() => {
                        if let Some(res) =
                            crate::builtins::function::try_legacy_function_property_get(
                                current, key, get, &receiver, context,
                            )
                        {
                            return res;
                        }
                        // 8. Return ? Call(getter, Receiver).
                        get.call(&receiver, &[], context)
                    }
                    // 7. If getter is undefined, return undefined.
                    _ => Ok(JsValue::undefined()),
                };
            }
        }
    }
}

/// Abstract optimization operation.
///
/// This operation combines the abstract operations `OrdinaryHasProperty` and `OrdinaryGet`.
///
/// More information:
///  - [ECMAScript reference OrdinaryHasProperty][spec0]
///  - [ECMAScript reference OrdinaryGet][spec1]
///
/// [spec0]: https://tc39.es/ecma262/#sec-ordinaryhasproperty
/// [spec1]: https://tc39.es/ecma262/#sec-ordinaryget
pub(crate) fn ordinary_try_get(
    obj: &JsObject,
    key: &PropertyKey,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<Option<JsValue>> {
    // The loop continues with the prototype while it uses this same function, so that the
    // length of a prototype chain does not use native stack.
    let mut holder: Option<JsObject> = None;
    loop {
        let current = holder.as_ref().unwrap_or(obj);

        if fn_addr_eq(
            current.vtable().__get_own_property__,
            ORDINARY_INTERNAL_METHODS.__get_own_property__,
        ) {
            let fast = {
                let borrowed = current.borrow();
                match key {
                    PropertyKey::Index(index) => borrowed
                        .properties
                        .indexed_properties
                        .get_simple_value(index.get()),
                    _ => match borrowed.properties.shape.lookup(key) {
                        Some(slot) if !slot.attributes.is_accessor_descriptor() => {
                            let out_slot = context.slot();
                            out_slot.index = slot.index;
                            out_slot.attributes = (out_slot.attributes
                                & SlotAttributes::INLINE_CACHE_BITS)
                                | slot.attributes
                                | SlotAttributes::FOUND;
                            Some(Some(
                                borrowed.properties.storage[slot.index as usize].clone(),
                            ))
                        }
                        None => Some(None),
                        Some(_) => None,
                    },
                }
            };
            match fast {
                Some(Some(value)) => return Ok(Some(value)),
                Some(None) => {
                    let Some(parent) = current.__get_prototype_of__(context)? else {
                        return Ok(None);
                    };
                    context.slot().set_not_cacheable_if_already_prototype();
                    context.slot().attributes |= SlotAttributes::PROTOTYPE;

                    if !fn_addr_eq(
                        parent.vtable().__try_get__,
                        ORDINARY_INTERNAL_METHODS.__try_get__,
                    ) {
                        return parent.__try_get__(key, receiver, context);
                    }
                    holder = Some(parent);
                    continue;
                }
                None => {}
            }
        }

        // 1. Assert: IsPropertyKey(P) is true.
        // 2. Let desc be ? O.[[GetOwnProperty]](P).
        match current.__get_own_property__(key, context)? {
            // If desc is undefined, then
            None => {
                // a. Let parent be ? O.[[GetPrototypeOf]]().
                let Some(parent) = current.__get_prototype_of__(context)? else {
                    // b. If parent is null, return undefined.
                    return Ok(None);
                };
                context.slot().set_not_cacheable_if_already_prototype();
                context.slot().attributes |= SlotAttributes::PROTOTYPE;

                // c. Return ? parent.[[Get]](P, Receiver).
                if !fn_addr_eq(
                    parent.vtable().__try_get__,
                    ORDINARY_INTERNAL_METHODS.__try_get__,
                ) {
                    return parent.__try_get__(key, receiver, context);
                }
                holder = Some(parent);
            }
            Some(ref desc) => {
                return match desc.kind() {
                    // 4. If IsDataDescriptor(desc) is true, return desc.[[Value]].
                    DescriptorKind::Data {
                        value: Some(value), ..
                    } => Ok(Some(value.clone())),
                    // 5. Assert: IsAccessorDescriptor(desc) is true.
                    // 6. Let getter be desc.[[Get]].
                    DescriptorKind::Accessor { get: Some(get), .. } if !get.is_undefined() => {
                        if let Some(res) =
                            crate::builtins::function::try_legacy_function_property_get(
                                current, key, get, &receiver, context,
                            )
                        {
                            return res.map(Some);
                        }
                        // 8. Return ? Call(getter, Receiver).
                        get.call(&receiver, &[], context).map(Some)
                    }
                    // 7. If getter is undefined, return undefined.
                    _ => Ok(Some(JsValue::undefined())),
                };
            }
        }
    }
}

/// Abstract operation `OrdinarySet`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinaryset
pub(crate) fn ordinary_set(
    obj: &JsObject,
    key: PropertyKey,
    value: JsValue,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    // 1. Assert: IsPropertyKey(P) is true.
    // 2. Let ownDesc be ? O.[[GetOwnProperty]](P).
    // 3. Return OrdinarySetWithOwnDescriptor(O, P, V, Receiver, ownDesc).

    // OrdinarySetWithOwnDescriptor ( O, P, V, Receiver, ownDesc )
    // https://tc39.es/ecma262/multipage/ordinary-and-exotic-objects-behaviours.html#sec-ordinarysetwithowndescriptor

    // The loop continues with the prototype while it uses this same function, so that the
    // length of a prototype chain does not use native stack.
    let mut holder: Option<JsObject> = None;
    let mut has_own_desc = false;
    let own_desc = loop {
        let current = holder.as_ref().unwrap_or(obj);

        // 1. Assert: IsPropertyKey(P) is true.
        if let Some(desc) = current.__get_own_property__(&key, context)? {
            has_own_desc = true;
            break desc;
        }
        // 2. If ownDesc is undefined, then
        // a. Let parent be ? O.[[GetPrototypeOf]]().
        // b. If parent is not null, then
        if let Some(parent) = current.__get_prototype_of__(context)? {
            context.slot().set_not_cacheable_if_already_prototype();
            context.slot().attributes |= SlotAttributes::PROTOTYPE;

            // i. Return ? parent.[[Set]](P, V, Receiver).
            if !fn_addr_eq(parent.vtable().__set__, ORDINARY_INTERNAL_METHODS.__set__) {
                return parent.__set__(key, value, receiver, context);
            }
            holder = Some(parent);
            continue;
        }
        // c. Else,
        // It's not on prototype chain.
        context
            .slot()
            .attributes
            .remove(SlotAttributes::PROTOTYPE | SlotAttributes::NOT_CACHEABLE);

        // i. Set ownDesc to the PropertyDescriptor { [[Value]]: undefined, [[Writable]]: true,
        // [[Enumerable]]: true, [[Configurable]]: true }.
        break PropertyDescriptor::builder()
            .value(JsValue::undefined())
            .writable(true)
            .enumerable(true)
            .configurable(true)
            .build();
    };
    let obj = holder.as_ref().unwrap_or(obj);

    // 3. If IsDataDescriptor(ownDesc) is true, then
    if own_desc.is_data_descriptor() {
        // a. If ownDesc.[[Writable]] is false, return false.
        if !own_desc.expect_writable() {
            return Ok(false);
        }

        // b. If Type(Receiver) is not Object, return false.
        let Some(receiver) = receiver.as_object() else {
            return Ok(false);
        };

        let obj_is_receiver = JsObject::equals(obj, &receiver);

        // NOTE(HaledOdat): If the object and receiver are not the same then it's not inline cacheable for now.
        context
            .slot()
            .attributes
            .set(SlotAttributes::NOT_CACHEABLE, !obj_is_receiver);

        // OPTIMIZATION: If obj and receiver are the same, there's no need to call [[GetOwnProperty]](P)
        //              again because it was already performed above.
        let existing_descriptor = if has_own_desc && obj_is_receiver {
            Some(own_desc)
        } else {
            // c. Let existingDescriptor be ? Receiver.[[GetOwnProperty]](P).
            receiver.__get_own_property__(&key, context)?
        };

        // d. If existingDescriptor is not undefined, then
        if let Some(ref existing_desc) = existing_descriptor {
            // i. If IsAccessorDescriptor(existingDescriptor) is true, return false.
            if existing_desc.is_accessor_descriptor() {
                return Ok(false);
            }

            // ii. If existingDescriptor.[[Writable]] is false, return false.
            if !existing_desc.expect_writable() {
                return Ok(false);
            }

            // iii. Let valueDesc be the PropertyDescriptor { [[Value]]: V }.
            // iv. Return ? Receiver.[[DefineOwnProperty]](P, valueDesc).
            return receiver.__define_own_property__(
                &key,
                PropertyDescriptor::builder().value(value).build(),
                context,
            );
        }

        // e. Else
        // i. Assert: Receiver does not currently have a property P.
        // ii. Return ? CreateDataProperty(Receiver, P, V).
        return receiver.create_data_property_with_slot(key, value, context);
    }

    // 4. Assert: IsAccessorDescriptor(ownDesc) is true.
    debug_assert!(own_desc.is_accessor_descriptor());

    // 5. Let setter be ownDesc.[[Set]].
    match own_desc.set() {
        Some(set) if !set.is_undefined() => {
            // 7. Perform ? Call(setter, Receiver, « V »).
            set.call(&receiver, &[value], context)?;

            // 8. Return true.
            Ok(true)
        }
        // 6. If setter is undefined, return false.
        _ => Ok(false),
    }
}

/// Abstract operation `OrdinaryDelete`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinarydelete
pub(crate) fn ordinary_delete(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    // 1. Assert: IsPropertyKey(P) is true.
    Ok(
        // 2. Let desc be ? O.[[GetOwnProperty]](P).
        match obj.__get_own_property__(key, context)? {
            // 4. If desc.[[Configurable]] is true, then
            Some(desc) if desc.expect_configurable() => {
                // a. Remove the own property with name P from O.
                obj.borrow_mut().remove(key);
                // b. Return true.
                true
            }
            // 5. Return false.
            Some(_) => false,
            // 3. If desc is undefined, return true.
            None => true,
        },
    )
}

/// Abstract operation `OrdinaryOwnPropertyKeys`.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ordinaryownpropertykeys
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn ordinary_own_property_keys(
    obj: &JsObject,
    _context: &mut Context,
) -> JsResult<Vec<PropertyKey>> {
    // 1. Let keys be a new empty List.
    let mut keys = Vec::new();

    let ordered_indexes = {
        let mut indexes: Vec<_> = obj.borrow().properties.index_property_keys().collect();
        indexes.sort_unstable();
        indexes
    };

    // 2. For each own property key P of O such that P is an array index, in ascending numeric index order, do
    // a. Add P as the last element of keys.
    keys.extend(ordered_indexes.into_iter().map(Into::into));

    // 3. For each own property key P of O such that Type(P) is String and P is not an array index, in ascending chronological order of property creation, do
    //     a. Add P as the last element of keys.
    //
    // 4. For each own property key P of O such that Type(P) is Symbol, in ascending chronological order of property creation, do
    //     a. Add P as the last element of keys.
    keys.extend(obj.borrow().properties.shape.keys());

    // 5. Return keys.
    Ok(keys)
}

/// Abstract operation `IsCompatiblePropertyDescriptor`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-iscompatiblepropertydescriptor
pub(crate) fn is_compatible_property_descriptor(
    extensible: bool,
    desc: PropertyDescriptor,
    current: Option<PropertyDescriptor>,
) -> bool {
    // 1. Return ValidateAndApplyPropertyDescriptor(undefined, undefined, Extensible, Desc, Current).
    validate_and_apply_property_descriptor(None, extensible, desc, current, &mut Slot::new())
}

/// Abstract operation `ValidateAndApplyPropertyDescriptor`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-validateandapplypropertydescriptor
pub(crate) fn validate_and_apply_property_descriptor(
    obj_and_key: Option<(&JsObject, &PropertyKey)>,
    extensible: bool,
    desc: PropertyDescriptor,
    current: Option<PropertyDescriptor>,
    slot: &mut Slot,
) -> bool {
    // 1. Assert: If O is not undefined, then IsPropertyKey(P) is true.

    let Some(mut current) = current else {
        // 2. If current is undefined, then
        // a. If extensible is false, return false.
        if !extensible {
            return false;
        }

        // b. Assert: extensible is true.

        if let Some((obj, key)) = obj_and_key {
            obj.borrow_mut().properties.insert_with_slot(
                key,
                // c. If IsGenericDescriptor(Desc) is true or IsDataDescriptor(Desc) is true, then
                if desc.is_generic_descriptor() || desc.is_data_descriptor() {
                    // i. If O is not undefined, create an own data property named P of
                    // object O whose [[Value]], [[Writable]], [[Enumerable]], and
                    // [[Configurable]] attribute values are described by Desc.
                    // If the value of an attribute field of Desc is absent, the attribute
                    // of the newly created property is set to its default value.
                    desc.into_data_defaulted()
                }
                // d. Else,
                else {
                    // i. Assert: ! IsAccessorDescriptor(Desc) is true.

                    // ii. If O is not undefined, create an own accessor property named P
                    // of object O whose [[Get]], [[Set]], [[Enumerable]], and [[Configurable]]
                    // attribute values are described by Desc. If the value of an attribute field
                    // of Desc is absent, the attribute of the newly created property is set to
                    // its default value.
                    desc.into_accessor_defaulted()
                },
                slot,
            );
        }

        // e. Return true.
        return true;
    };

    // 3. If every field in Desc is absent, return true.
    if desc.is_empty() {
        return true;
    }

    // 4. If current.[[Configurable]] is false, then
    if !current.expect_configurable() {
        // a. If Desc.[[Configurable]] is present and its value is true, return false.
        if matches!(desc.configurable(), Some(true)) {
            return false;
        }

        // b. If Desc.[[Enumerable]] is present and ! SameValue(Desc.[[Enumerable]], current.[[Enumerable]])
        // is false, return false.
        if matches!(desc.enumerable(), Some(desc_enum) if desc_enum != current.expect_enumerable())
        {
            return false;
        }
    }

    // 5. If ! IsGenericDescriptor(Desc) is true, then
    if desc.is_generic_descriptor() {
        // a. NOTE: No further validation is required.
    }
    // 6. Else if ! SameValue(! IsDataDescriptor(current), ! IsDataDescriptor(Desc)) is false, then
    else if current.is_data_descriptor() != desc.is_data_descriptor() {
        // a. If current.[[Configurable]] is false, return false.
        if !current.expect_configurable() {
            return false;
        }

        if obj_and_key.is_some() {
            // b. If IsDataDescriptor(current) is true, then
            if current.is_data_descriptor() {
                // i. If O is not undefined, convert the property named P of object O from a data
                // property to an accessor property. Preserve the existing values of the converted
                // property's [[Configurable]] and [[Enumerable]] attributes and set the rest of
                // the property's attributes to their default values.
                current = current.into_accessor_defaulted();
            }
            // c. Else,
            else {
                // i. If O is not undefined, convert the property named P of object O from an
                // accessor property to a data property. Preserve the existing values of the
                // converted property's [[Configurable]] and [[Enumerable]] attributes and set
                // the rest of the property's attributes to their default values.
                current = current.into_data_defaulted();
            }
        }
    }
    // 7. Else if IsDataDescriptor(current) and IsDataDescriptor(Desc) are both true, then
    else if current.is_data_descriptor() && desc.is_data_descriptor() {
        // a. If current.[[Configurable]] is false and current.[[Writable]] is false, then
        if !current.expect_configurable() && !current.expect_writable() {
            // i. If Desc.[[Writable]] is present and Desc.[[Writable]] is true, return false.
            if matches!(desc.writable(), Some(true)) {
                return false;
            }
            // ii. If Desc.[[Value]] is present and SameValue(Desc.[[Value]], current.[[Value]]) is false, return false.
            if matches!(desc.value(), Some(value) if !JsValue::same_value(value, current.expect_value()))
            {
                return false;
            }
            // iii. Return true.
            return true;
        }
    }
    // 8. Else,
    // a. Assert: ! IsAccessorDescriptor(current) and ! IsAccessorDescriptor(Desc) are both true.
    // b. If current.[[Configurable]] is false, then
    else if !current.expect_configurable() {
        // i. If Desc.[[Set]] is present and SameValue(Desc.[[Set]], current.[[Set]]) is false, return false.
        if matches!(desc.set(), Some(set) if !JsValue::same_value(set, current.expect_set())) {
            return false;
        }

        // ii. If Desc.[[Get]] is present and SameValue(Desc.[[Get]], current.[[Get]]) is false, return false.
        if matches!(desc.get(), Some(get) if !JsValue::same_value(get, current.expect_get())) {
            return false;
        }
        // iii. Return true.
        return true;
    }

    // 9. If O is not undefined, then
    if let Some((obj, key)) = obj_and_key {
        // a. For each field of Desc that is present, set the corresponding attribute of the
        // property named P of object O to the value of the field.
        current.fill_with(desc);
        obj.borrow_mut()
            .properties
            .insert_with_slot(key, current, slot);
        slot.attributes |= SlotAttributes::FOUND;
    }

    // 10. Return true.
    true
}

/// Abstract operation `GetPrototypeFromConstructor`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-getprototypefromconstructor
// Takes a `fn` pointer rather than `impl FnOnce(...)` so that every caller
// (all of which pass a zero-sized fn item like `StandardConstructors::array`
// or an associated `fn`-pointer const) shares a single monomorphisation
// instead of producing a unique copy per closure type. Saves ~5k LLVM lines.
#[track_caller]
pub(crate) fn get_prototype_from_constructor(
    constructor: &JsValue,
    default: fn(&StandardConstructors) -> &StandardConstructor,
    context: &mut Context,
) -> JsResult<JsObject> {
    // 1. Assert: intrinsicDefaultProto is this specification's name of an intrinsic
    // object.
    // The corresponding object must be an intrinsic that is intended to be used
    // as the [[Prototype]] value of an object.
    // 2. Let proto be ? Get(constructor, "prototype").
    let realm = if let Some(constructor) = constructor.as_object_borrowed() {
        let own_prototype = if constructor.uses_ordinary_property_reads() {
            constructor
                .borrow()
                .properties()
                .get_own_named_data_property_value(&PROTOTYPE.into())
                .map(JsValue::as_object)
        } else {
            None
        };
        let prototype = match own_prototype {
            Some(value) => value,
            None => constructor.get(PROTOTYPE, context)?.as_object(),
        };
        if let Some(prototype) = prototype {
            return Ok(prototype);
        }
        // 3. If Type(proto) is not Object, then
        // a. Let realm be ? GetFunctionRealm(constructor).
        constructor.get_function_realm(context)?
    } else {
        context.realm().clone()
    };
    // b. Set proto to realm's intrinsic object named intrinsicDefaultProto.
    Ok(default(realm.intrinsics().constructors()).prototype())
}

fn non_existent_call(
    _obj: &JsObject,
    _argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    Err(JsNativeError::typ()
        .with_message("not a callable function")
        .with_realm(context.realm().clone())
        .into())
}

fn non_existent_construct(
    obj: &JsObject,
    _argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    // A callable object reaching this point is a function without a [[Construct]]
    // slot (e.g. an arrow function or method), so report it as a function.
    let type_of = if obj.is_callable() {
        "function"
    } else {
        "object"
    };
    Err(JsNativeError::typ()
        .with_message(format!("{type_of} is not a constructor"))
        .with_realm(context.realm().clone())
        .into())
}
