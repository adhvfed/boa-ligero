//! The generated named-access fast path reads a single guarded slot.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use arrayvec::ArrayVec;

use crate::{
    JsValue,
    object::shape::{
        Shape, SharedShape,
        slot::{Slot, SlotAttributes},
    },
};

use super::{InlineCache, PIC_CAPACITY};

/// A snapshot of an immediate-prototype data read. The two shape owners
/// protect the numeric identities from reuse, and the immutable receiver
/// shape owns the prototype itself.
pub(crate) struct NativeInheritedSlot {
    receiver: SharedShape,
    holder: SharedShape,
    pub(crate) prototype: usize,
    pub(crate) index: u32,
    pub(crate) value_bits: u64,
}

impl NativeInheritedSlot {
    pub(crate) fn receiver_shape(&self) -> usize {
        self.receiver.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }

    pub(crate) fn holder_shape(&self) -> usize {
        self.holder.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }
}

/// The numeric portion of the cache shared with generated code.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct NativeOwnSlot {
    pub(crate) shape: usize,
    pub(crate) index: u32,
    pub(crate) writable: u8,
}

#[derive(Debug, Default)]
pub(crate) struct NativeOwnCache {
    slot: Cell<NativeOwnSlot>,
    // Keep the shared shape alive while its address can match the guard.
    owner: RefCell<Option<SharedShape>>,
    #[cfg(test)]
    hits: Cell<u64>,
}

impl NativeOwnCache {
    pub(crate) fn slot_ptr(&self) -> *const NativeOwnSlot {
        self.slot.as_ptr()
    }

    #[cfg(test)]
    pub(crate) fn hits_ptr(&self) -> *mut u64 {
        self.hits.as_ptr()
    }

    pub(super) fn observe(&self, shape: &Shape, slot: Slot) -> bool {
        if slot.attributes.contains(SlotAttributes::PROTOTYPE)
            || slot.attributes.is_accessor_descriptor()
        {
            return false;
        }
        let Some(shape) = shape.as_shared() else {
            return false;
        };
        *self.owner.borrow_mut() = Some(shape.clone());
        self.slot.set(NativeOwnSlot {
            shape: shape.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET,
            index: slot.index,
            writable: u8::from(slot.attributes.contains(SlotAttributes::WRITABLE)),
        });
        true
    }

    pub(super) fn clear(&self) {
        self.slot.set(NativeOwnSlot::default());
        *self.owner.borrow_mut() = None;
    }
}

impl InlineCache {
    pub(crate) fn native_inherited_slots(&self) -> ArrayVec<NativeInheritedSlot, PIC_CAPACITY> {
        self.entries
            .borrow()
            .iter()
            .filter_map(|entry| {
                let expected = entry.prototype_shape.as_ref()?;
                let receiver = entry.shape.upgrade()?.as_shared()?.clone();
                let prototype = receiver.prototype()?;
                if !prototype.uses_ordinary_property_reads() {
                    return None;
                }
                let (holder, value_bits) = {
                    let object = prototype.try_borrow().ok()?;
                    let shape = object.shape();
                    if !expected.points_to(shape) {
                        return None;
                    }
                    let value = object.properties().storage.get(entry.slot.index as usize)?;
                    (shape.as_shared()?.clone(), value.jit_bits())
                };
                Some(NativeInheritedSlot {
                    receiver,
                    holder,
                    prototype: (JsValue::from(prototype).jit_bits() & JsValue::JIT_POINTER_MASK)
                        as usize,
                    index: entry.slot.index,
                    value_bits,
                })
            })
            .collect()
    }

    pub(crate) fn native_own_slot(&self) -> Rc<NativeOwnCache> {
        if let Some(cache) = self.native_own.borrow().upgrade() {
            return cache;
        }
        let cache = Rc::<NativeOwnCache>::default();
        for entry in self.entries.borrow().iter().rev() {
            if let Some(shape) = entry.shape.upgrade()
                && cache.observe(&shape, entry.slot)
            {
                break;
            }
        }
        // Native artifacts own the snapshot and its root. The code block
        // holds a weak reference so prototype or function cycles can collect.
        *self.native_own.borrow_mut() = Rc::downgrade(&cache);
        cache
    }

    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) fn native_own_hits(&self) -> u64 {
        self.native_own
            .borrow()
            .upgrade()
            .map_or(0, |cache| cache.hits.get())
    }
}
