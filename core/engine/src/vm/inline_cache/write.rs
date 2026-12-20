#[cfg(any(
    test,
    all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    )
))]
use std::cell::Cell;
use std::rc::Rc;

use arrayvec::ArrayVec;
use boa_gc::{Finalize, Trace};

use crate::{
    JsObject,
    object::{
        ErasedObject,
        shape::{Shape, WeakShape, chain::ChainCell, slot::SlotAttributes},
    },
    property::PropertyKey,
};

use super::PIC_CAPACITY;

#[cfg(test)]
thread_local! {
    /// How many additions a transition that depends on the prototype chain served on this thread.
    pub(crate) static CHAIN_ADDITIONS: Cell<usize> = const { Cell::new(0) };
}

/// A shared layout transition for an ordinary own property addition.
#[derive(Debug, Clone, Trace, Finalize)]
pub(super) struct WriteTransition {
    pub(super) before: WeakShape,
    pub(super) after: WeakShape,
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    pub(super) index: u32,
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    pub(super) inline_storage: Cell<u8>,
    /// Whether the prototype chain of `before` still has the layouts that it had when the
    /// transition was made. Then no object on it has gained a setter or a read-only property
    /// of the name. `None` when the addition does not depend on the chain: for a definition,
    /// and for a layout without a prototype.
    // SAFETY: A cell holds no garbage collected values.
    #[unsafe_ignore_trace]
    pub(super) chain: Option<Rc<ChainCell>>,
}

impl WriteTransition {
    pub(super) fn new(key: &PropertyKey, before: &Shape, object: &ErasedObject) -> Option<Self> {
        Self::new_checking_prototypes(key, before, object, true)
    }

    /// A transition for a definition of an own property, which never reads
    /// the prototypes, so it does not depend on them.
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

        let chain = if check_prototypes {
            match before.prototype() {
                Some(first) => Some(Self::chain_without_setter(&first, key)?),
                None => None,
            }
        } else {
            None
        };
        Some(Self {
            before: before.into(),
            after: after.into(),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            index: slot.index,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            inline_storage: Cell::new(super::CacheEntry::inline_bit_for(after)),
            chain,
        })
    }

    /// The cell of the prototype chain that starts at `first`, if it covers the whole chain,
    /// every object on it uses the ordinary `[[Set]]`, and none of them has an accessor or a
    /// read-only property called `key`. An ordinary `[[Set]]` then adds an own data property
    /// to the receiver, until the cell is cleared.
    fn chain_without_setter(first: &JsObject, key: &PropertyKey) -> Option<Rc<ChainCell>> {
        let cell = ChainCell::of_chain(first)?;
        let mut covered = 0;
        let mut next = Some(first.clone());
        while let Some(object) = next {
            if covered == cell.len() || !object.uses_ordinary_set_lookup() {
                return None;
            }
            let object = object.try_borrow().ok()?;
            if object.shape().lookup(key).is_some_and(|slot| {
                slot.attributes.is_accessor_descriptor()
                    || !slot.attributes.contains(SlotAttributes::WRITABLE)
            }) {
                return None;
            }
            covered += 1;
            next = object.shape().prototype();
        }
        (covered == cell.len() && cell.is_valid()).then_some(cell)
    }

    pub(super) fn destination(&self, object: &ErasedObject) -> Option<Shape> {
        if !object.extensible() {
            return None;
        }
        self.destination_for_shape(object.shape())
    }

    #[inline]
    pub(super) fn destination_for_shape(&self, shape: &Shape) -> Option<Shape> {
        if !self.before.points_to(shape)
            || self.chain.as_ref().is_some_and(|chain| !chain.is_valid())
        {
            return None;
        }
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        self.inline_storage
            .set(self.inline_storage.get() | super::CacheEntry::inline_bit_for(shape));
        #[cfg(test)]
        if self.chain.is_some() {
            CHAIN_ADDITIONS.with(|count| count.set(count.get() + 1));
        }
        self.after.upgrade()
    }
}

/// Polymorphic set of up to `PIC_CAPACITY` shared layout transitions observed at one store site.
#[derive(Debug, Clone, Trace, Finalize)]
pub(super) struct WriteTransitions {
    entries: ArrayVec<WriteTransition, PIC_CAPACITY>,
}

impl WriteTransitions {
    pub(super) fn from_first(first: WriteTransition) -> Self {
        let mut entries = ArrayVec::new();
        entries.push(first);
        Self { entries }
    }

    pub(super) fn record(&mut self, next: WriteTransition) {
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        for entry in &self.entries {
            if entry.before == next.before {
                next.inline_storage
                    .set(next.inline_storage.get() | entry.inline_storage.get());
            }
        }
        self.entries.retain(|entry| {
            entry.before != next.before
                && entry.chain.as_ref().is_none_or(|c| c.is_valid())
                && entry.before.upgrade().is_some()
                && entry.after.upgrade().is_some()
        });
        if self.entries.is_full() {
            drop(self.entries.pop());
        }
        self.entries.push(next);
    }

    pub(super) fn destination(&self, object: &ErasedObject) -> Option<Shape> {
        if !object.extensible() {
            return None;
        }
        self.destination_for_shape(object.shape())
    }

    #[inline]
    pub(super) fn destination_for_shape(&self, shape: &Shape) -> Option<Shape> {
        for entry in &self.entries {
            if let Some(after) = entry.destination_for_shape(shape) {
                return Some(after);
            }
        }
        None
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(super) fn entries(&self) -> &[WriteTransition] {
        &self.entries
    }
}
