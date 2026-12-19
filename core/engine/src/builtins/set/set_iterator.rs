//! This module implements the `SetIterator` object.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!
//! [spec]: https://tc39.es/ecma262/#sec-set-iterator-objects

use super::ordered_set::OrderedSet;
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
struct SetIteratorLock {
    set: JsObject<OrderedSet>,
    // The token has no GC handles.
    #[unsafe_ignore_trace]
    _lock: Rc<()>,
}

impl SetIteratorLock {
    fn new(set: JsObject<OrderedSet>, context: &mut Context) -> JsResult<Self> {
        let lock = set.borrow_mut().data_mut().lock(Some(context))?;
        Ok(Self { set, _lock: lock })
    }
}

/// The Set Iterator object represents an iteration over a set. It implements the iterator protocol.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-set-iterator-objects
#[derive(Debug, Finalize, Trace, JsData)]
pub(crate) struct SetIterator {
    iterated_set: Option<SetIteratorLock>,
    next_index: usize,
    #[unsafe_ignore_trace]
    iteration_kind: PropertyNameKind,
}

impl IntrinsicObject for SetIterator {
    fn init(realm: &Realm) {
        BuiltInBuilder::with_intrinsic::<Self>(realm)
            .prototype(realm.intrinsics().constructors().iterator().prototype())
            .static_method(Self::next, js_string!("next"), 0)
            .static_property(
                JsSymbol::to_string_tag(),
                js_string!("Set Iterator"),
                Attribute::CONFIGURABLE,
            )
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        intrinsics.objects().iterator_prototypes().set()
    }
}

impl SetIterator {
    /// Abstract operation `CreateSetIterator( set, kind )`
    ///
    /// Creates a new iterator over the given set.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createsetiterator
    pub(crate) fn create_set_iterator(
        set: JsObject<OrderedSet>,
        kind: PropertyNameKind,
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let lock = SetIteratorLock::new(set, context)?;
        let set_iterator = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            context.intrinsics().objects().iterator_prototypes().set(),
            Self {
                iterated_set: Some(lock),
                next_index: 0,
                iteration_kind: kind,
            },
        );
        Ok(set_iterator.into())
    }

    /// %SetIteratorPrototype%.next( )
    ///
    /// Advances the iterator and gets the next result in the set.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-%setiteratorprototype%.next
    pub(crate) fn next(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let object = this.as_object();
        let mut set_iterator = object
            .as_ref()
            .and_then(JsObject::downcast_mut::<Self>)
            .ok_or_else(|| JsNativeError::typ().with_message("`this` is not an SetIterator"))?;

        let item_kind = set_iterator.iteration_kind;

        let next = if let Some(obj) = &set_iterator.iterated_set {
            let mut entries = obj.set.borrow_mut();
            entries
                .data_mut()
                .next_entry(set_iterator.next_index, Some(context))?
                .map(|(index, value)| (index, value.clone()))
        } else {
            None
        };
        if let Some((index, element)) = next {
            set_iterator.next_index = index + 1;
            let item = match item_kind {
                PropertyNameKind::KeyAndValue => {
                    Array::create_array_from_list([element.clone(), element], context).into()
                }
                _ => element,
            };
            return Ok(create_iter_result_object(item, false, context));
        }

        set_iterator.iterated_set = None;
        Ok(create_iter_result_object(
            JsValue::undefined(),
            true,
            context,
        ))
    }
}
