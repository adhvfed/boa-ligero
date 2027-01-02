//! This module implements the `ArrayIterator` object.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!
//! [spec]: https://tc39.es/ecma262/#sec-array-iterator-objects

use crate::{
    Context, JsData, JsResult,
    builtins::{
        Array, BuiltInBuilder, IntrinsicObject, JsValue, iterable::create_iter_result_object,
        typed_array::TypedArray,
    },
    context::intrinsics::Intrinsics,
    error::JsNativeError,
    js_string,
    object::JsObject,
    property::{Attribute, PropertyNameKind},
    realm::Realm,
    symbol::JsSymbol,
};
use boa_gc::{Finalize, Trace};

/// The Array Iterator object represents an iteration over an array. It implements the iterator protocol.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-array-iterator-objects
#[derive(Debug, Clone, Finalize, Trace, JsData)]
pub(crate) struct ArrayIterator {
    array: Option<JsObject>,
    next_index: u64,
    #[unsafe_ignore_trace]
    kind: PropertyNameKind,
}

impl IntrinsicObject for ArrayIterator {
    fn init(realm: &Realm) {
        BuiltInBuilder::with_intrinsic::<Self>(realm)
            .prototype(realm.intrinsics().constructors().iterator().prototype())
            .static_method(Self::next, js_string!("next"), 0)
            .static_property(
                JsSymbol::to_string_tag(),
                js_string!("Array Iterator"),
                Attribute::CONFIGURABLE,
            )
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        intrinsics.objects().iterator_prototypes().array()
    }
}

impl ArrayIterator {
    fn new(array: JsObject, kind: PropertyNameKind) -> Self {
        Self {
            array: Some(array),
            kind,
            next_index: 0,
        }
    }

    /// Creates an `ArrayIterator` starting at an explicit `next_index` (or
    /// exhausted when `array` is `None`), used when materializing a virtual
    /// `for..of` iterator on JIT deoptimization.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn create_array_iterator_at(
        array: Option<JsObject>,
        kind: PropertyNameKind,
        next_index: u64,
        context: &Context,
    ) -> JsObject {
        JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            context.intrinsics().objects().iterator_prototypes().array(),
            Self {
                array,
                next_index,
                kind,
            },
        )
        .upcast()
    }

    /// `CreateArrayIterator( array, kind )`
    ///
    /// Creates a new iterator over the given array.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createarrayiterator
    pub(crate) fn create_array_iterator(
        array: JsObject,
        kind: PropertyNameKind,
        context: &Context,
    ) -> JsValue {
        let array_iterator = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            context.intrinsics().objects().iterator_prototypes().array(),
            Self::new(array, kind),
        );
        array_iterator.into()
    }

    /// %ArrayIteratorPrototype%.next( )
    ///
    /// Gets the next result in the array.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-%arrayiteratorprototype%.next
    pub(crate) fn next(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let iterator = this
            .as_object()
            .and_then(|object| object.downcast::<Self>().ok())
            .ok_or_else(|| JsNativeError::typ().with_message("`this` is not an ArrayIterator"))?;
        // Both length and indexed getters may call next() again. Snapshot the
        // index before reading length and release the borrow before either Get.
        let (array, index, kind) = {
            let object = iterator.borrow();
            let state = object.data();
            (state.array.clone(), state.next_index, state.kind)
        };
        let Some(array) = array else {
            return Ok(create_iter_result_object(
                JsValue::undefined(),
                true,
                context,
            ));
        };

        let (len, own_value) = if let Some(f) = array.downcast_ref::<TypedArray>() {
            let buf = f.viewed_array_buffer().as_buffer();
            let Some(buf) = buf
                .bytes(std::sync::atomic::Ordering::SeqCst)
                .filter(|buf| !f.is_out_of_bounds(buf.len()))
            else {
                return Err(JsNativeError::typ()
                    .with_message("Cannot get value from out of bounds typed array")
                    .into());
            };

            (f.array_length(buf.len()), None)
        } else if array.is_array() {
            Self::array_element(&array, index, kind)
        } else {
            (array.length_of_array_like(context)?, None)
        };

        if index >= len {
            iterator.borrow_mut().data_mut().array = None;
            return Ok(create_iter_result_object(
                JsValue::undefined(),
                true,
                context,
            ));
        }
        iterator.borrow_mut().data_mut().next_index = index + 1;
        if matches!(kind, PropertyNameKind::Key) {
            return Ok(create_iter_result_object(index.into(), false, context));
        }

        // A hole can be inherited, and an accessor can re-enter next().
        let element_value = match own_value {
            Some(value) => value,
            None => array.get(index, context)?,
        };
        let value = if matches!(kind, PropertyNameKind::KeyAndValue) {
            Array::create_array_from_list([index.into(), element_value], context).into()
        } else {
            element_value
        };
        Ok(create_iter_result_object(value, false, context))
    }

    /// Read the live length and own indexed value of a genuine array together.
    #[inline]
    fn array_element(
        array: &JsObject,
        index: u64,
        kind: PropertyNameKind,
    ) -> (u64, Option<JsValue>) {
        let array = array.borrow();
        let properties = array.properties();
        let length = Array::length_slot(properties);
        let len = length.as_integer32().map_or_else(
            || length.as_number().expect("array length is a number") as u64,
            |length| u64::from(length.cast_unsigned()),
        );
        let value = if index < len && !matches!(kind, PropertyNameKind::Key) {
            properties
                .indexed_properties()
                .get_simple_value(u32::try_from(index).expect("index is below array length"))
                .flatten()
        } else {
            None
        };
        (len, value)
    }
}
