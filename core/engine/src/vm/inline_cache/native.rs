//! Guarded named slots shared with generated code.

use std::{cell::Cell, rc::Rc};

use arrayvec::ArrayVec;
use boa_gc::{Finalize, Gc, GcRefCell, Trace, WeakGc};

use crate::{
    JsValue,
    object::shape::{
        Shape, SharedShape,
        chain::ChainCell,
        shared_shape::SlotRep,
        slot::{Slot, SlotAttributes},
    },
};

use super::{CacheEntry, ChainRead, InlineCache};

/// Maximum number of receiver shapes exposed to generated code per property site.
pub(crate) const NATIVE_PIC_CAPACITY: usize = 8;

/// Observed `INLINE_STORAGE_BIT` status for one cached receiver layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InlineStorageMode {
    /// Every observed receiver had `INLINE_STORAGE_BIT == 1`.
    InlineOnly,
    /// Every observed receiver had `INLINE_STORAGE_BIT == 0`.
    NonInlineOnly,
    /// Both inline and non-inline receivers were observed; guards must mask bit 1.
    Mixed,
}

impl InlineStorageMode {
    #[inline]
    pub(super) const fn from_bits(bits: u8) -> Self {
        match bits {
            CacheEntry::INLINE_SEEN_INLINE => Self::InlineOnly,
            CacheEntry::INLINE_SEEN_NON_INLINE => Self::NonInlineOnly,
            _ => Self::Mixed,
        }
    }

    #[inline]
    pub(crate) const fn is_inline_only(self) -> bool {
        matches!(self, Self::InlineOnly)
    }

    #[inline]
    pub(crate) const fn is_exact(self) -> bool {
        !matches!(self, Self::Mixed)
    }

    #[inline]
    pub(crate) const fn exact_shape(self, clean_shape: usize) -> Option<usize> {
        match self {
            Self::InlineOnly => Some(clean_shape | Shape::JIT_INLINE_STORAGE_BIT),
            Self::NonInlineOnly => Some(clean_shape),
            Self::Mixed => None,
        }
    }
}

/// A snapshot of an inherited data read (immediate prototype or multi-hop chain).
/// The two shape owners protect the numeric identities from reuse; the immutable
/// receiver shape owns the first prototype, and for multi-hop reads `chain_cell`
/// proves every intermediate prototype stayed intact so `prototype` (the holder)
/// remains live and reachable from the receiver while `chain_cell.is_valid()`.
#[derive(Trace, Finalize)]
pub(crate) struct NativeInheritedSlot {
    receiver: SharedShape,
    pub(crate) field: NativeNamedSlot,
    #[unsafe_ignore_trace]
    pub(crate) prototype: usize,
    #[unsafe_ignore_trace]
    pub(crate) chain_cell: Option<Rc<ChainCell>>,
    pub(crate) value: Box<JsValue>,
    #[unsafe_ignore_trace]
    pub(crate) inline_mode: InlineStorageMode,
}

impl NativeInheritedSlot {
    pub(crate) fn receiver_shape(&self) -> usize {
        self.receiver.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }

    pub(crate) fn exact_receiver_shape(&self) -> Option<usize> {
        self.inline_mode.exact_shape(self.receiver_shape())
    }

    pub(crate) fn value_bits(&self) -> u64 {
        self.value.jit_bits()
    }

    pub(crate) fn is_ordinary_vtable(&self) -> bool {
        self.receiver.is_ordinary_vtable()
    }

    pub(crate) fn receiver_shared_shape(&self) -> &SharedShape {
        &self.receiver
    }

    pub(crate) fn is_ordinary_named_reads(&self) -> bool {
        self.receiver.is_ordinary_named_reads()
    }

    pub(crate) fn is_inline_storage(&self) -> bool {
        self.inline_mode.is_inline_only()
    }

    pub(crate) fn is_exact_shape(&self) -> bool {
        self.inline_mode.is_exact()
    }
}

/// A snapshot of a missing-property read on a shared receiver shape whose
/// prototype chain is complete and uses ordinary property reads for every key.
#[derive(Trace, Finalize)]
pub(crate) struct NativeMissingSlot {
    receiver: SharedShape,
    #[unsafe_ignore_trace]
    pub(crate) chain_cell: Rc<ChainCell>,
    #[unsafe_ignore_trace]
    pub(crate) inline_mode: InlineStorageMode,
}

impl NativeMissingSlot {
    pub(crate) fn receiver_shape(&self) -> usize {
        self.receiver.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }

    pub(crate) fn exact_receiver_shape(&self) -> Option<usize> {
        self.inline_mode.exact_shape(self.receiver_shape())
    }

    pub(crate) fn is_ordinary_vtable(&self) -> bool {
        self.receiver.is_ordinary_vtable()
    }

    pub(crate) fn is_ordinary_named_reads(&self) -> bool {
        self.receiver.is_ordinary_named_reads()
    }

    pub(crate) fn is_inline_storage(&self) -> bool {
        self.inline_mode.is_inline_only()
    }

    pub(crate) fn is_exact_shape(&self) -> bool {
        self.inline_mode.is_exact()
    }
}

/// A snapshot of an own data slot at one receiver layout. The shape owner
/// protects the numeric identity from reuse.
#[derive(Trace, Finalize)]
pub(crate) struct NativeOwnSnapshot {
    owner: SharedShape,
    #[unsafe_ignore_trace]
    pub(crate) index: u32,
    #[unsafe_ignore_trace]
    pub(crate) writable: bool,
    #[unsafe_ignore_trace]
    pub(crate) inline_mode: InlineStorageMode,
}

impl NativeOwnSnapshot {
    pub(crate) fn shared_shape(&self) -> &SharedShape {
        &self.owner
    }

    pub(crate) fn slot_rep(&self) -> SlotRep {
        self.owner.slot_rep(self.index)
    }

    pub(crate) fn stable_slot_shape(&self) -> Option<(SharedShape, usize)> {
        self.owner.stable_slot_shape(self.index)
    }

    pub(crate) fn raw_slot_shape(&self) -> usize {
        self.owner.raw_slot_shape(self.index)
    }

    pub(crate) fn shape(&self) -> usize {
        self.owner.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }

    pub(crate) fn shape_inline(&self) -> usize {
        self.shape() | Shape::JIT_INLINE_STORAGE_BIT
    }

    pub(crate) fn exact_shape(&self) -> Option<usize> {
        self.inline_mode.exact_shape(self.shape())
    }

    pub(crate) fn is_ordinary_vtable(&self) -> bool {
        self.owner.is_ordinary_vtable()
    }

    pub(crate) fn is_ordinary_named_reads(&self) -> bool {
        self.owner.is_ordinary_named_reads()
    }

    pub(crate) fn is_inline_storage(&self) -> bool {
        self.inline_mode.is_inline_only()
    }

    pub(crate) fn is_exact_shape(&self) -> bool {
        self.inline_mode.is_exact()
    }
}

/// A snapshot of an ordinary own-property shape transition (`before -> after`)
/// appending a writable/enumerable/configurable data property at `index`.
/// Pinning both `before` and `after` keeps their `GcBox` addresses and refcounts
/// live (`ref_count >= 2` while held by an object) for the lifetime of the artifact.
#[derive(Trace, Finalize)]
pub(crate) struct NativeWriteTransition {
    before: SharedShape,
    after: SharedShape,
    #[unsafe_ignore_trace]
    pub(crate) index: u32,
    #[unsafe_ignore_trace]
    chain: Option<Rc<ChainCell>>,
    #[unsafe_ignore_trace]
    pub(crate) inline_mode: InlineStorageMode,
}

impl NativeWriteTransition {
    /// Raw `Shape` bits (and `GcBox<SharedShape>` header address) of the source layout.
    pub(crate) fn before_shape(&self) -> usize {
        self.before.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }

    /// Exact raw `PropertyMap::shape` word of the source layout if non-mixed.
    pub(crate) fn exact_before_shape(&self) -> Option<usize> {
        self.inline_mode.exact_shape(self.before_shape())
    }

    /// Raw `Shape` bits (and `GcBox<SharedShape>` header address) of the destination layout.
    pub(crate) fn after_shape(&self) -> usize {
        self.after.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }

    /// Exact raw `PropertyMap::shape` word of the destination layout if non-mixed.
    pub(crate) fn exact_after_shape(&self) -> Option<usize> {
        self.inline_mode.exact_shape(self.after_shape())
    }

    /// `SharedShape` identity used by `ConstWatch` / `const_shared_shapes`.
    pub(crate) fn before_identity(&self) -> usize {
        self.before.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }

    /// `SharedShape` identity of the destination layout.
    pub(crate) fn after_identity(&self) -> usize {
        self.after.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET
    }

    pub(crate) fn is_ordinary_vtable(&self) -> bool {
        self.before.is_ordinary_vtable() && self.after.is_ordinary_vtable()
    }

    pub(crate) fn is_inline_storage(&self) -> bool {
        self.inline_mode.is_inline_only()
    }

    pub(crate) fn is_exact_shape(&self) -> bool {
        self.inline_mode.is_exact()
    }

    pub(crate) fn chain_valid_ptr(&self) -> Option<*const bool> {
        self.chain.as_ref().map(|cell| cell.valid_ptr())
    }

    pub(crate) fn after_shared_shape(&self) -> &SharedShape {
        &self.after
    }

    pub(crate) fn after_slot_rep(&self) -> SlotRep {
        self.after.slot_rep(self.index)
    }

    pub(crate) fn after_raw_slot_shape(&self) -> usize {
        self.after.raw_slot_shape(self.index)
    }
}

/// A fixed data slot guarded by its layout. Unique layouts also carry a
/// revision because they can be edited in place.
#[derive(Clone, Trace, Finalize)]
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
    /// Immutable nonzero [`SharedShape`] layout ID. The monomorphic probe
    /// checks `shape` first, the megamorphic probe indexes directly by ID.
    pub(crate) layout_id: u64,
    pub(crate) shape: usize,
    pub(crate) index: u32,
    pub(crate) writable: u8,
    /// Unsigned modular range `(incoming.wrapping_sub(min_bits)) <= span_bits`
    /// of NaN-boxed values accepted by native writes without widening `shape`'s
    /// [`SlotRep`].
    pub(crate) min_bits: u64,
    pub(crate) span_bits: u64,
    /// When nonzero, any `JsObject` written to this slot must carry this exact
    /// raw `[obj + SHAPE_OFFSET]` word (or fall back to `write_slot` to widen
    /// `slot_shape_raws`). Sentinel `1` forces a single fallback on an unseen
    /// object slot.
    pub(crate) expected_slot_shape: usize,
}

#[derive(Debug, Default, Trace, Finalize)]
pub(crate) struct NativeOwnCache {
    #[unsafe_ignore_trace]
    slot: Cell<NativeOwnSlot>,
    /// Numeric guards only. No shape, prototype or realm is kept alive.
    #[unsafe_ignore_trace]
    table: Option<Box<[Cell<NativeOwnSlot>]>>,
    #[cfg(test)]
    #[unsafe_ignore_trace]
    hits: Cell<u64>,
}

impl NativeOwnCache {
    pub(crate) const SETS: usize = 128;
    // The nonzero layout ID is unique for the lifetime of this thread,
    // even if GC reuses a shape address. Consecutive transitions populate
    // consecutive sets. Generated probes use the same mask.
    pub(crate) const SET_MASK: usize = Self::SETS - 1;

    pub(crate) fn slot_ptr(&self) -> *const NativeOwnSlot {
        self.table.as_ref().map_or_else(
            || self.slot.as_ptr().cast_const(),
            |table| table.as_ptr().cast(),
        )
    }

    pub(crate) fn is_megamorphic(&self) -> bool {
        self.table.is_some()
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
        let Some(shape) = shape.to_shared() else {
            return false;
        };
        let (min_bits, span_bits, expected_slot_shape) = if slot.index < 64
            && ((shape.owning_slots() | shape.non_object_slots()) & (1u64 << slot.index)) == 0
        {
            (JsValue::JIT_SYMBOL_TAG, 0, 0)
        } else {
            let rep = shape.slot_rep(slot.index);
            let (min_signed, max_signed) = rep.jit_signed_bounds();
            let min_bits = min_signed.cast_unsigned();
            let span_bits = max_signed.cast_unsigned().wrapping_sub(min_bits);
            let expected_slot_shape = if matches!(rep, SlotRep::Object | SlotRep::ObjectOrNull) {
                match shape.raw_slot_shape(slot.index) {
                    usize::MAX => 0,
                    0 => 1,
                    raw => raw,
                }
            } else {
                0
            };
            (min_bits, span_bits, expected_slot_shape)
        };
        // Neither probe roots a prototype or realm. Checking the full layout
        // ID rejects both hash collisions and address reuse after collection.
        let raw = shape.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
        let target = self.table.as_ref().map_or(&self.slot, |table| {
            &table[shape.layout_id() as usize & Self::SET_MASK]
        });
        target.set(NativeOwnSlot {
            layout_id: shape.layout_id(),
            shape: raw,
            index: slot.index,
            writable: u8::from(slot.attributes.contains(SlotAttributes::WRITABLE)),
            min_bits,
            span_bits,
            expected_slot_shape,
        });
        true
    }
}

/// Number of runtime-updated inherited cache entries per property site.
pub(crate) const NATIVE_INHERITED_CACHE_WAYS: usize = 4;

/// Numeric descriptor shared with generated code for a runtime-updated
/// inherited (1-hop or multi-hop) data property read.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct NativeInheritedCachedSlot {
    pub(crate) receiver_shape: usize,
    pub(crate) chain_valid_ptr: usize,
    pub(crate) holder_object: usize,
    pub(crate) holder_shape: usize,
    pub(crate) holder_version_ptr: usize,
    pub(crate) holder_version: u64,
    pub(crate) index: u32,
    pub(crate) holder_shape_tag: u8,
}

#[derive(Debug, Default, Trace, Finalize)]
struct NativeInheritedEntryOwner {
    receiver: Option<SharedShape>,
    holder_shape: Option<Shape>,
    #[unsafe_ignore_trace]
    _chain_cell: Option<Rc<ChainCell>>,
}

/// Runtime-mutable 2-way cache for inherited data reads (both 1-hop and
/// multi-hop prototype chains) seen after native compilation.
#[derive(Debug, Default, Trace, Finalize)]
pub(crate) struct NativeInheritedCache {
    #[unsafe_ignore_trace]
    slots: [Cell<NativeInheritedCachedSlot>; NATIVE_INHERITED_CACHE_WAYS],
    #[unsafe_ignore_trace]
    next: Cell<u8>,
    owners: GcRefCell<[NativeInheritedEntryOwner; NATIVE_INHERITED_CACHE_WAYS]>,
}

impl NativeInheritedCache {
    pub(crate) fn slot_ptr(&self, way: usize) -> *const NativeInheritedCachedSlot {
        self.slots[way].as_ptr()
    }

    pub(super) fn observe(
        &self,
        receiver: &SharedShape,
        holder: &crate::JsObject,
        chain_cell: Option<&Rc<ChainCell>>,
        index: u32,
    ) -> bool {
        if !holder.uses_ordinary_named_reads() {
            return false;
        }
        let Ok(borrowed) = holder.try_borrow() else {
            return false;
        };
        if (index as usize) >= borrowed.properties().storage.len() {
            return false;
        }
        let holder_shape = borrowed.shape().clone();
        let (tag, identity) = holder_shape.jit_identity();
        let version_ptr = holder_shape
            .jit_layout_version_ptr()
            .map_or(0, |ptr| ptr as usize);
        let version = holder_shape.layout_version();
        drop(borrowed);

        let receiver_shape = receiver.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
        let new_slot = NativeInheritedCachedSlot {
            receiver_shape,
            chain_valid_ptr: chain_cell.map_or(0, |cell| cell.valid_ptr() as usize),
            holder_object: (JsValue::from(holder.clone()).jit_bits() & JsValue::JIT_POINTER_MASK)
                as usize,
            holder_shape: identity,
            holder_version_ptr: version_ptr,
            holder_version: version,
            index,
            holder_shape_tag: tag as u8,
        };

        let way = if let Some(pos) = self
            .slots
            .iter()
            .position(|slot| slot.get().receiver_shape == receiver_shape)
        {
            pos
        } else if let Some(pos) = self
            .slots
            .iter()
            .position(|slot| slot.get().receiver_shape == 0)
        {
            pos
        } else {
            let way = usize::from(self.next.get());
            self.next
                .set(((way + 1) % NATIVE_INHERITED_CACHE_WAYS) as u8);
            way
        };

        {
            let mut owners = self.owners.borrow_mut();
            owners[way] = NativeInheritedEntryOwner {
                receiver: Some(receiver.clone()),
                holder_shape: Some(holder_shape),
                _chain_cell: chain_cell.cloned(),
            };
        }
        self.slots[way].set(new_slot);
        true
    }
}

fn snapshot_direct_inherited(entry: &CacheEntry) -> Option<NativeInheritedSlot> {
    let expected = entry.prototype_shape.as_ref()?;
    let receiver = entry.shape.upgrade()?.to_shared()?;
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
        prototype: (JsValue::from(prototype).jit_bits() & JsValue::JIT_POINTER_MASK) as usize,
        chain_cell: None,
        value,
        inline_mode: entry.inline_mode(),
    })
}

fn snapshot_own(entry: &CacheEntry) -> Option<NativeOwnSnapshot> {
    if entry.prototype_shape.is_some()
        || entry.slot.attributes.contains(SlotAttributes::PROTOTYPE)
        || entry.slot.attributes.is_accessor_descriptor()
    {
        return None;
    }
    Some(NativeOwnSnapshot {
        owner: entry.shape.upgrade()?.to_shared()?,
        index: entry.slot.index,
        writable: entry.slot.attributes.contains(SlotAttributes::WRITABLE),
        inline_mode: entry.inline_mode(),
    })
}

fn push_unique_inherited(
    out: &mut ArrayVec<(u32, NativeInheritedSlot), NATIVE_PIC_CAPACITY>,
    hits: u32,
    slot: NativeInheritedSlot,
) {
    let receiver = slot.receiver_shape();
    if !out.is_full()
        && !out
            .iter()
            .any(|(_, existing)| existing.receiver_shape() == receiver)
    {
        out.push((hits, slot));
    }
}

fn push_unique_own(
    out: &mut ArrayVec<(u32, NativeOwnSnapshot), NATIVE_PIC_CAPACITY>,
    hits: u32,
    slot: NativeOwnSnapshot,
) {
    let shape = slot.shape();
    if !out.is_full() && !out.iter().any(|(_, existing)| existing.shape() == shape) {
        out.push((hits, slot));
    }
}

impl InlineCache {
    pub(crate) fn native_inherited_slots(
        &self,
    ) -> ArrayVec<NativeInheritedSlot, NATIVE_PIC_CAPACITY> {
        let mut ranked: ArrayVec<(u32, NativeInheritedSlot), NATIVE_PIC_CAPACITY> = ArrayVec::new();

        for entry in self.entries.borrow().iter() {
            if ranked.is_full() {
                break;
            }
            if let Some(slot) = snapshot_direct_inherited(entry) {
                push_unique_inherited(&mut ranked, entry.hits.get(), slot);
            }
        }

        if !ranked.is_full() && self.megamorphic.get() {
            let table = self.megamorphic_entries.borrow();
            if let Some(table) = table.as_ref() {
                for entry in table.iter().flatten() {
                    if ranked.is_full() {
                        break;
                    }
                    if let Some(slot) = snapshot_direct_inherited(entry) {
                        push_unique_inherited(&mut ranked, entry.hits.get(), slot);
                    }
                }
            }
        }

        if !ranked.is_full() && self.has_chain.get() {
            let chain = self.chain.borrow();
            if let Some(entries) = chain.as_ref() {
                for entry in entries.iter() {
                    if ranked.is_full() {
                        break;
                    }
                    let ChainRead::Data { index, .. } = entry.read else {
                        continue;
                    };
                    if !entry.cell.is_valid() {
                        continue;
                    }
                    let Some(receiver) = entry.shape.upgrade().and_then(|s| s.to_shared()) else {
                        continue;
                    };
                    let Some(holder) = entry
                        .holder
                        .as_ref()
                        .and_then(crate::object::WeakJsObject::upgrade)
                    else {
                        continue;
                    };
                    if !holder.uses_ordinary_named_reads() {
                        continue;
                    }
                    let Some((field, value)) = (|| {
                        let object = holder.try_borrow().ok()?;
                        let value = object.properties().storage.get(index as usize)?;
                        Some((
                            NativeNamedSlot::new(object.shape(), index),
                            Box::new(value.clone()),
                        ))
                    })() else {
                        continue;
                    };
                    push_unique_inherited(
                        &mut ranked,
                        entry.hits.get(),
                        NativeInheritedSlot {
                            receiver,
                            field,
                            prototype: (JsValue::from(holder).jit_bits()
                                & JsValue::JIT_POINTER_MASK)
                                as usize,
                            chain_cell: Some(Rc::clone(&entry.cell)),
                            value,
                            inline_mode: entry.inline_mode(),
                        },
                    );
                }
            }
        }

        if ranked.len() > 1 {
            ranked.sort_by_key(|a| std::cmp::Reverse(a.0));
        }
        ranked.into_iter().map(|(_, slot)| slot).collect()
    }

    /// Snapshots valid missing-property chain entries observed at this site so
    /// generated code can return `undefined` after a shape + `ChainCell` guard.
    pub(crate) fn native_missing_slots(&self) -> ArrayVec<NativeMissingSlot, NATIVE_PIC_CAPACITY> {
        let mut ranked: ArrayVec<(u32, NativeMissingSlot), NATIVE_PIC_CAPACITY> = ArrayVec::new();
        if !self.has_chain.get() {
            return ArrayVec::new();
        }
        let chain = self.chain.borrow();
        let Some(entries) = chain.as_ref() else {
            return ArrayVec::new();
        };
        for entry in entries.iter() {
            if ranked.is_full() {
                break;
            }
            if !matches!(entry.read, ChainRead::Missing)
                || !entry.cell.is_complete()
                || !entry.cell.is_valid()
            {
                continue;
            }
            let Some(receiver) = entry.shape.upgrade().and_then(|s| s.to_shared()) else {
                continue;
            };
            // Missing-property reads require ordinary reads for every key.
            if !receiver.is_ordinary_vtable() {
                continue;
            }
            let slot = NativeMissingSlot {
                receiver,
                chain_cell: Rc::clone(&entry.cell),
                inline_mode: entry.inline_mode(),
            };
            let shape = slot.receiver_shape();
            if !ranked
                .iter()
                .any(|(_, existing)| existing.receiver_shape() == shape)
            {
                ranked.push((entry.hits.get(), slot));
            }
        }
        if ranked.len() > 1 {
            ranked.sort_by_key(|a| std::cmp::Reverse(a.0));
        }
        ranked.into_iter().map(|(_, slot)| slot).collect()
    }

    /// The own data properties that the site observed at each of its receiver
    /// layouts, so that generated code can serve polymorphic and megamorphic
    /// sites inline without falling back to C helpers.
    pub(crate) fn native_own_snapshots(&self) -> ArrayVec<NativeOwnSnapshot, NATIVE_PIC_CAPACITY> {
        let mut ranked: ArrayVec<(u32, NativeOwnSnapshot), NATIVE_PIC_CAPACITY> = ArrayVec::new();

        for entry in self.entries.borrow().iter() {
            if ranked.is_full() {
                break;
            }
            if let Some(slot) = snapshot_own(entry) {
                push_unique_own(&mut ranked, entry.hits.get(), slot);
            }
        }

        if !ranked.is_full() && self.megamorphic.get() {
            let table = self.megamorphic_entries.borrow();
            if let Some(table) = table.as_ref() {
                for entry in table.iter().flatten() {
                    if ranked.is_full() {
                        break;
                    }
                    if let Some(slot) = snapshot_own(entry) {
                        push_unique_own(&mut ranked, entry.hits.get(), slot);
                    }
                }
            }
        }

        if ranked.len() > 1 {
            ranked.sort_by_key(|a| std::cmp::Reverse(a.0));
        }
        ranked.into_iter().map(|(_, slot)| slot).collect()
    }

    /// Snapshots valid shared-shape property-addition transitions observed at this site
    /// so generated code can append ordinary properties inline without calling `graph::write`.
    pub(crate) fn native_write_transitions(
        &self,
    ) -> ArrayVec<NativeWriteTransition, NATIVE_PIC_CAPACITY> {
        let mut out = ArrayVec::new();
        let transitions = self.transition.borrow();
        let Some(list) = transitions.as_deref() else {
            return out;
        };
        for entry in list.entries() {
            if out.is_full() {
                break;
            }
            if entry.chain.as_ref().is_some_and(|c| !c.is_valid()) {
                continue;
            }
            let Some(before_shape) = entry.before.upgrade() else {
                continue;
            };
            let Some(after_shape) = entry.after.upgrade() else {
                continue;
            };
            if !after_shape.appends_to(&before_shape) {
                continue;
            }
            let (Some(before), Some(after)) = (before_shape.to_shared(), after_shape.to_shared())
            else {
                continue;
            };
            if !before.is_ordinary_vtable() || !after.is_ordinary_vtable() {
                continue;
            }
            let before_addr = before.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
            if out
                .iter()
                .any(|t: &NativeWriteTransition| t.before_shape() == before_addr)
            {
                continue;
            }
            out.push(NativeWriteTransition {
                before,
                after,
                index: entry.index,
                chain: entry.chain.clone(),
                inline_mode: InlineStorageMode::from_bits(entry.inline_storage.get()),
            });
        }
        out
    }

    pub(crate) fn native_own_slot(&self) -> Gc<NativeOwnCache> {
        let existing = self.native_own.borrow().as_ref().and_then(WeakGc::upgrade);
        let mega = self.megamorphic.get();
        if let Some(cache) = existing
            && cache.is_megamorphic() == mega
        {
            return cache;
        }
        // Previously compiled guards keep their own allocation and layout.
        let cache = Gc::new(NativeOwnCache {
            table: mega.then(|| {
                vec![Cell::new(NativeOwnSlot::default()); NativeOwnCache::SETS].into_boxed_slice()
            }),
            slot: Cell::default(),
            #[cfg(test)]
            hits: Cell::default(),
        });
        if mega && let Some(table) = self.megamorphic_entries.borrow().as_ref() {
            for entry in table.iter().flatten() {
                if entry.prototype_shape.is_none()
                    && let Some(shape) = entry.shape.upgrade()
                {
                    cache.observe(&shape, entry.slot);
                }
            }
        }
        for entry in self.entries.borrow().iter().rev() {
            if let Some(shape) = entry.shape.upgrade()
                && cache.observe(&shape, entry.slot)
            {
                break;
            }
        }
        // The address embedded in native code belongs to the compiled artifact.
        // A code block can outlive the artifact without retaining its cache.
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
            native.observe(shape, slot);
        } else {
            *self.native_own.borrow_mut() = None;
            self.has_native_own.set(false);
        }
    }

    pub(crate) fn native_inherited_cache(&self) -> Gc<NativeInheritedCache> {
        let existing = self
            .native_inherited
            .borrow()
            .as_ref()
            .and_then(WeakGc::upgrade);
        if let Some(cache) = existing {
            return cache;
        }
        let cache = Gc::new(NativeInheritedCache::default());
        let weak = WeakGc::new(&cache);
        *self.native_inherited.borrow_mut() = Some(weak);
        self.has_native_inherited.set(true);
        cache
    }

    #[cold]
    #[inline(never)]
    pub(super) fn update_native_inherited_direct(&self, shape: &Shape, slot: Slot) {
        if !slot.attributes.contains(SlotAttributes::PROTOTYPE)
            || slot.attributes.is_accessor_descriptor()
        {
            return;
        }
        let native = self
            .native_inherited
            .borrow()
            .as_ref()
            .and_then(WeakGc::upgrade);
        let Some(native) = native else {
            *self.native_inherited.borrow_mut() = None;
            self.has_native_inherited.set(false);
            return;
        };
        let Some(receiver) = shape.to_shared() else {
            return;
        };
        let Some(prototype) = receiver.prototype() else {
            return;
        };
        native.observe(&receiver, &prototype, None, slot.index);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn update_native_inherited_chain(
        &self,
        shape: &Shape,
        holder: &crate::JsObject,
        cell: &Rc<ChainCell>,
        index: u32,
    ) {
        if !cell.is_valid() {
            return;
        }
        let native = self
            .native_inherited
            .borrow()
            .as_ref()
            .and_then(WeakGc::upgrade);
        let Some(native) = native else {
            *self.native_inherited.borrow_mut() = None;
            self.has_native_inherited.set(false);
            return;
        };
        let Some(receiver) = shape.to_shared() else {
            return;
        };
        native.observe(&receiver, holder, Some(cell), index);
    }

    /// Returns `true` if this inline cache has observed inherited lookups or
    /// already hosts a live native inherited cache.
    pub(crate) fn has_observed_inherited(&self) -> bool {
        self.has_native_inherited.get() || self.chain.borrow().is_some()
    }

    /// Populate the runtime native own or inherited cache from an already-cached
    /// entry for `object` (called on JIT fallback `graph::read` hits).
    #[cold]
    #[inline(never)]
    pub(crate) fn refresh_native_caches(&self, object: &crate::object::ErasedObject) {
        let shape = object.shape();
        let Some(receiver) = shape.to_shared() else {
            return;
        };
        if self.megamorphic.get() {
            self.with_megamorphic_entry(shape, |entry| {
                entry.observe_inline(shape);
                if self.has_native_own.get() && entry.prototype_shape.is_none() {
                    self.update_native_own(shape, entry.slot);
                }
                Some(())
            });
        } else {
            for entry in self.entries.borrow().iter() {
                if entry.shape.points_to(shape) {
                    entry.observe_inline(shape);
                }
            }
        }
        if self.has_native_own.get() && !self.megamorphic.get() {
            let own_slot = self.entries.borrow().iter().find_map(|entry| {
                (entry.shape.points_to(shape)
                    && entry.prototype_shape.is_none()
                    && !entry.slot.attributes.contains(SlotAttributes::PROTOTYPE)
                    && !entry.slot.attributes.is_accessor_descriptor())
                .then_some(entry.slot)
            });
            if let Some(slot) = own_slot {
                self.update_native_own(shape, slot);
                return;
            }
        }
        if !self.has_native_inherited.get() {
            return;
        }
        let native = self
            .native_inherited
            .borrow()
            .as_ref()
            .and_then(WeakGc::upgrade);
        let Some(native) = native else {
            *self.native_inherited.borrow_mut() = None;
            self.has_native_inherited.set(false);
            return;
        };

        // Check 1-hop inherited entries first, validating that the prototype's
        // current shape still matches the cached entry (a prototype converted
        // to UniqueShape by ChainCell::of_chain will fall through to `chain`).
        if let Some(prototype) = receiver.prototype()
            && let Ok(proto_borrowed) = prototype.try_borrow()
        {
            let proto_shape = proto_borrowed.shape();
            let direct_index = if self.megamorphic.get() {
                self.with_megamorphic_entry(shape, |entry| {
                    entry
                        .prototype_shape
                        .as_ref()
                        .is_some_and(|expected| expected.points_to(proto_shape))
                        .then_some(entry.slot.index)
                })
            } else {
                self.entries.borrow().iter().find_map(|entry| {
                    (entry.shape.points_to(shape)
                        && entry
                            .prototype_shape
                            .as_ref()
                            .is_some_and(|expected| expected.points_to(proto_shape)))
                    .then_some(entry.slot.index)
                })
            };
            drop(proto_borrowed);
            if let Some(index) = direct_index {
                native.observe(&receiver, &prototype, None, index);
                return;
            }
        }

        // Check multi-hop chain entries.
        if self.has_chain.get() {
            let chain = self.chain.borrow();
            if let Some(entries) = chain.as_ref() {
                for entry in entries.iter() {
                    if !entry.shape.points_to(shape) || !entry.cell.is_valid() {
                        continue;
                    }
                    let ChainRead::Data { index, .. } = entry.read else {
                        continue;
                    };
                    if let Some(holder) = entry
                        .holder
                        .as_ref()
                        .and_then(crate::object::WeakJsObject::upgrade)
                    {
                        entry.observe_inline(shape);
                        native.observe(&receiver, &holder, Some(&entry.cell), index);
                    }
                    return;
                }
            }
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
