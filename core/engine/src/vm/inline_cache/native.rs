//! The generated named-access fast path reads a single guarded slot.

use std::cell::Cell;

use arrayvec::ArrayVec;
use boa_gc::{Finalize, Gc, GcRefCell, Trace, WeakGc};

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
#[derive(Trace, Finalize)]
pub(crate) struct NativeInheritedSlot {
    receiver: SharedShape,
    pub(crate) field: NativeNamedSlot,
    #[unsafe_ignore_trace]
    pub(crate) prototype: usize,
    pub(crate) value: Box<JsValue>,
}

impl NativeInheritedSlot {
    pub(crate) fn receiver_shape(&self) -> usize {
        self.receiver.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }

    pub(crate) fn value_bits(&self) -> u64 {
        self.value.jit_bits()
    }
}

/// A snapshot of an own data read at one receiver layout. The shape owner
/// protects the numeric identity from reuse.
#[derive(Trace, Finalize)]
pub(crate) struct NativeOwnSnapshot {
    owner: SharedShape,
    #[unsafe_ignore_trace]
    pub(crate) index: u32,
}

impl NativeOwnSnapshot {
    pub(crate) fn shape(&self) -> usize {
        self.owner.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }
}

/// A fixed data slot guarded by its layout. Unique layouts also carry a
/// revision because they can be edited in place.
#[derive(Trace, Finalize)]
pub(crate) struct NativeNamedSlot {
    pub(crate) shape: Shape,
    #[unsafe_ignore_trace]
    pub(crate) index: u32,
    #[unsafe_ignore_trace]
    pub(crate) version: u64,
}

impl NativeNamedSlot {
    pub(crate) fn new(shape: &Shape, index: u32) -> Self {
        Self {
            shape: shape.clone(),
            index,
            version: shape.layout_version(),
        }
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

#[derive(Debug, Default, Trace, Finalize)]
pub(crate) struct NativeOwnCache {
    #[unsafe_ignore_trace]
    slot: Cell<NativeOwnSlot>,
    // Keep the shared shape alive while its address can match the guard.
    owner: GcRefCell<Option<SharedShape>>,
    #[cfg(test)]
    #[unsafe_ignore_trace]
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
                if !prototype.uses_ordinary_named_reads() {
                    return None;
                }
                let (field, value) = {
                    let object = prototype.try_borrow().ok()?;
                    let shape = object.shape();
                    if !expected.points_to(shape) {
                        return None;
                    }
                    let value = object.properties().storage.get(entry.slot.index as usize)?;
                    (
                        NativeNamedSlot::new(shape, entry.slot.index),
                        Box::new(value.clone()),
                    )
                };
                Some(NativeInheritedSlot {
                    receiver,
                    field,
                    prototype: (JsValue::from(prototype).jit_bits() & JsValue::JIT_POINTER_MASK)
                        as usize,
                    value,
                })
            })
            .collect()
    }

    /// The own data properties that the site read from each of its receiver
    /// layouts, so that generated code can serve a site with several shapes.
    pub(crate) fn native_own_snapshots(&self) -> ArrayVec<NativeOwnSnapshot, PIC_CAPACITY> {
        self.entries
            .borrow()
            .iter()
            .filter_map(|entry| {
                if entry.prototype_shape.is_some()
                    || entry.slot.attributes.contains(SlotAttributes::PROTOTYPE)
                    || entry.slot.attributes.is_accessor_descriptor()
                {
                    return None;
                }
                Some(NativeOwnSnapshot {
                    owner: entry.shape.upgrade()?.as_shared()?.clone(),
                    index: entry.slot.index,
                })
            })
            .collect()
    }

    pub(crate) fn native_own_slot(&self) -> Gc<NativeOwnCache> {
        let existing = self.native_own.borrow().as_ref().and_then(WeakGc::upgrade);
        if let Some(cache) = existing {
            return cache;
        }
        let cache = Gc::new(NativeOwnCache::default());
        for entry in self.entries.borrow().iter().rev() {
            if let Some(shape) = entry.shape.upgrade()
                && cache.observe(&shape, entry.slot)
            {
                break;
            }
        }
        // Native artifacts own the snapshot and its root. The code block
        // holds a weak reference so prototype or function cycles can collect.
        let weak = WeakGc::new(&cache);
        *self.native_own.borrow_mut() = Some(weak);
        self.has_native_own.set(true);
        cache
    }

    #[cold]
    #[inline(never)]
    pub(super) fn update_native_own(&self, shape: &Shape, slot: Slot) {
        let native = self.native_own.borrow().as_ref().and_then(WeakGc::upgrade);
        if let Some(native) = native {
            if self.megamorphic.get() {
                native.clear();
            } else {
                native.observe(shape, slot);
            }
        } else {
            *self.native_own.borrow_mut() = None;
            self.has_native_own.set(false);
        }
    }

    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) fn native_own_hits(&self) -> u64 {
        self.native_own
            .borrow()
            .as_ref()
            .and_then(WeakGc::upgrade)
            .map_or(0, |cache| cache.hits.get())
    }
}
