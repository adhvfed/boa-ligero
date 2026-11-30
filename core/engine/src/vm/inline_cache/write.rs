use arrayvec::ArrayVec;
use boa_gc::{Finalize, Trace};

use crate::{
    object::{
        ErasedObject,
        shape::{Shape, WeakShape, slot::SlotAttributes},
    },
    property::PropertyKey,
};

const MAX_PROTOTYPES: usize = 4;

#[derive(Debug, Clone, Trace, Finalize)]
struct PrototypeGuard {
    shape: WeakShape,
    #[unsafe_ignore_trace]
    layout_version: u64,
}

/// A shared layout transition for an ordinary own property addition.
#[derive(Debug, Clone, Trace, Finalize)]
pub(super) struct WriteTransition {
    before: WeakShape,
    after: WeakShape,
    prototypes: ArrayVec<PrototypeGuard, MAX_PROTOTYPES>,
}

impl WriteTransition {
    pub(super) fn new(key: &PropertyKey, before: &Shape, object: &ErasedObject) -> Option<Self> {
        Self::new_checking_prototypes(key, before, object, true)
    }

    /// A transition for a definition of an own property, which never reads
    /// the prototypes, so it has no prototype guards.
    pub(super) fn new_definition(
        key: &PropertyKey,
        before: &Shape,
        object: &ErasedObject,
    ) -> Option<Self> {
        Self::new_checking_prototypes(key, before, object, false)
    }

    fn new_checking_prototypes(
        key: &PropertyKey,
        before: &Shape,
        object: &ErasedObject,
        check_prototypes: bool,
    ) -> Option<Self> {
        let after = object.shape();
        if !after.appends_to(before) {
            return None;
        }

        let slot = after.lookup(key)?;
        let default_attributes =
            SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE;
        if slot.attributes != default_attributes
            || slot.index as usize + 1 != object.properties().storage.len()
        {
            return None;
        }

        let mut prototypes = ArrayVec::new();
        if check_prototypes {
            Self::capture_prototypes(before, key, &mut prototypes)?;
        }
        Some(Self {
            before: before.into(),
            after: after.into(),
            prototypes,
        })
    }

    fn capture_prototypes(
        shape: &Shape,
        key: &PropertyKey,
        guards: &mut ArrayVec<PrototypeGuard, MAX_PROTOTYPES>,
    ) -> Option<()> {
        shape.with_prototype(|prototype| {
            let Some(prototype) = prototype else {
                return Some(());
            };
            if !prototype.uses_ordinary_set_lookup() || guards.is_full() {
                return None;
            }

            let object = prototype.borrow();
            let shape = object.shape();
            let own = shape.lookup(key);
            if own.is_some_and(|slot| {
                slot.attributes.is_accessor_descriptor()
                    || !slot.attributes.contains(SlotAttributes::WRITABLE)
            }) {
                return None;
            }

            guards.push(PrototypeGuard {
                shape: shape.into(),
                layout_version: shape.layout_version(),
            });
            if own.is_some() {
                return Some(());
            }
            Self::capture_prototypes(shape, key, guards)
        })
    }

    fn prototypes_match(shape: &Shape, guards: &[PrototypeGuard]) -> bool {
        let Some((guard, rest)) = guards.split_first() else {
            return true;
        };
        shape.with_prototype(|prototype| {
            let Some(prototype) = prototype else {
                return false;
            };
            let object = prototype.borrow();
            let shape = object.shape();
            guard.shape.points_to(shape)
                && guard.layout_version == shape.layout_version()
                && Self::prototypes_match(shape, rest)
        })
    }

    pub(super) fn destination(&self, object: &ErasedObject) -> Option<Shape> {
        if !object.extensible {
            return None;
        }
        self.destination_for_shape(object.shape())
    }

    pub(super) fn destination_for_shape(&self, shape: &Shape) -> Option<Shape> {
        if !self.before.points_to(shape) || !Self::prototypes_match(shape, &self.prototypes) {
            return None;
        }
        self.after.upgrade()
    }
}
