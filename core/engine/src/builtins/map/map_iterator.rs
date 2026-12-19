//! This module implements the `MapIterator` object.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!
//! [spec]: https://tc39.es/ecma262/#sec-map-iterator-objects

use super::ordered_map::OrderedMap;
use crate::{
    Context, JsData, JsResult,
    builtins::{
        Array, BuiltInBuilder, IntrinsicObject, JsValue, iterable::create_iter_result_object,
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
use std::rc::Rc;

#[derive(Debug, Finalize, Trace)]
// SAFETY: The object handle and iteration token manage their own drops.
#[boa_gc(unsafe_no_drop)]
struct MapIteratorLock {
    map: JsObject<OrderedMap<JsValue>>,
    // The token has no GC handles.
    #[unsafe_ignore_trace]
    _lock: Rc<()>,
}

impl MapIteratorLock {
    fn new(map: JsObject<OrderedMap<JsValue>>, context: &mut Context) -> JsResult<Self> {
        let lock = map.borrow_mut().data_mut().lock(Some(context))?;
        Ok(Self { map, _lock: lock })
    }
}

/// The Map Iterator object represents an iteration over a map. It implements the iterator protocol.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-map-iterator-objects
#[derive(Debug, Finalize, Trace, JsData)]
pub(crate) struct MapIterator {
    iterated_map: Option<MapIteratorLock>,
    next_index: usize,
    #[unsafe_ignore_trace]
    iteration_kind: PropertyNameKind,
}

impl IntrinsicObject for MapIterator {
    fn init(realm: &Realm) {
        BuiltInBuilder::with_intrinsic::<Self>(realm)
            .prototype(realm.intrinsics().constructors().iterator().prototype())
            .static_method(Self::next, js_string!("next"), 0)
            .static_property(
                JsSymbol::to_string_tag(),
                js_string!("Map Iterator"),
                Attribute::CONFIGURABLE,
            )
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        intrinsics.objects().iterator_prototypes().map()
    }
}

impl MapIterator {
    /// Abstract operation `CreateMapIterator( map, kind )`
    ///
    /// Creates a new iterator over the given map.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createmapiterator
    pub(crate) fn create_map_iterator(
        map: JsObject<OrderedMap<JsValue>>,
        kind: PropertyNameKind,
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let iter = Self {
            iterated_map: Some(MapIteratorLock::new(map, context)?),
            next_index: 0,
            iteration_kind: kind,
        };
        let map_iterator = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            context.intrinsics().objects().iterator_prototypes().map(),
            iter,
        );
        Ok(map_iterator.into())
    }

    /// %MapIteratorPrototype%.next( )
    ///
    /// Advances the iterator and gets the next result in the map.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-%mapiteratorprototype%.next
    pub(crate) fn next(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let object = this.as_object();
        let mut map_iterator = object
            .as_ref()
            .and_then(JsObject::downcast_mut::<Self>)
            .ok_or_else(|| JsNativeError::typ().with_message("`this` is not a MapIterator"))?;

        let item_kind = map_iterator.iteration_kind;

        let next = if let Some(obj) = &map_iterator.iterated_map {
            let mut entries = obj.map.borrow_mut();
            entries
                .data_mut()
                .next_entry(map_iterator.next_index, Some(context))?
                .map(|(index, (key, value))| (index, key.clone(), value.clone()))
        } else {
            None
        };
        if let Some((index, key, value)) = next {
            map_iterator.next_index = index + 1;
            let item = match item_kind {
                PropertyNameKind::Key => key,
                PropertyNameKind::Value => value,
                PropertyNameKind::KeyAndValue => {
                    Array::create_array_from_list([key, value], context).into()
                }
            };
            return Ok(create_iter_result_object(item, false, context));
        }

        map_iterator.iterated_map = None;
        Ok(create_iter_result_object(
            JsValue::undefined(),
            true,
            context,
        ))
    }
}
