mod forward_transition;
pub(crate) mod template;

#[cfg(test)]
mod tests;

use std::{
    cell::{Cell, OnceCell},
    hash::Hash,
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

use bitflags::bitflags;
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
use boa_gc::GcRefCell;
use boa_gc::{Finalize, Gc, Trace, WeakGc, empty_trace};

use crate::{
    JsObject, JsValue,
    object::{IntegrityLevel, JsPrototype},
    property::PropertyKey,
};

/// Number of leading slots per [`SharedShape`] that track monomorphic target
/// object shapes (`SlotShape`).
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) const SLOT_SHAPE_LIMIT: usize = 16;

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
thread_local! {
    static NEXT_LAYOUT_ID: Cell<u64> = const { Cell::new(1) };
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[inline]
fn next_layout_id() -> u64 {
    NEXT_LAYOUT_ID.with(|cell| {
        let id = cell.get();
        let next = id
            .checked_add(1)
            .expect("SharedShape layout ID counter overflowed u64");
        cell.set(next);
        id
    })
}

/// Global monotonic generation bumped whenever any [`SharedShape`] widens one
/// of its per-slot representation masks (`owning_slots`, `non_int32_slots`,
/// `non_number_slots`, `non_bool_slots`, `non_object_slots`,
/// `non_obj_or_null_slots`), widens a monomorphic slot target shape, or marks
/// itself unstable. Compiled code checks this single pinned counter at entry
/// and after JS-reentrant calls to validate its slot-representation and
/// shape-stability assumptions in two instructions on the steady state.
pub(crate) static FIELD_REP_GEN: AtomicU64 = AtomicU64::new(1);

/// Monotone per-slot representation lattice tracked on [`SharedShape`].
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotRep {
    /// Every live object with this shape holds a NaN-boxed `Int32` in the slot.
    Int32,
    /// Every live object with this shape holds an `Int32` or `Double` in the slot.
    Number,
    /// Every live object with this shape holds a `Boolean` (`true` or `false`) in the slot.
    Bool,
    /// Every live object with this shape holds a non-owning primitive in the slot.
    NonOwning,
    /// Every live object with this shape holds a [`JsObject`] in the slot.
    Object,
    /// Every live object with this shape holds either a [`JsObject`] or `null` in the slot.
    ObjectOrNull,
    /// Arbitrary `JsValue`, accessor slot, or slot index `>= 64`.
    Any,
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl SlotRep {
    /// Returns `true` if every value admitted by this representation is non-owning.
    #[inline]
    pub(crate) const fn is_non_owning(self) -> bool {
        matches!(
            self,
            Self::Int32 | Self::Number | Self::Bool | Self::NonOwning
        )
    }

    /// Least upper bound in the monotone lattice where `Int32 < Number < NonOwning < Any`,
    /// `Bool < NonOwning < Any`, and `Object < ObjectOrNull < Any`.
    #[inline]
    pub(crate) const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Object, Self::Object) => Self::Object,
            (Self::Object | Self::ObjectOrNull, Self::Object | Self::ObjectOrNull) => {
                Self::ObjectOrNull
            }
            (Self::Any | Self::Object | Self::ObjectOrNull, _)
            | (_, Self::Any | Self::Object | Self::ObjectOrNull) => Self::Any,
            (Self::Bool, Self::Bool) => Self::Bool,
            (Self::Bool | Self::NonOwning, _) | (_, Self::Bool | Self::NonOwning) => {
                Self::NonOwning
            }
            (Self::Number, _) | (_, Self::Number) => Self::Number,
            (Self::Int32, Self::Int32) => Self::Int32,
        }
    }

    /// Returns the inclusive signed `i64` NaN-boxed interval `[min_bits, max_bits]`
    /// of values that satisfy this representation without widening the shape.
    #[inline]
    pub(crate) const fn jit_signed_bounds(self) -> (i64, i64) {
        match self {
            Self::Int32 => (
                JsValue::JIT_INT32_TAG.cast_signed(),
                JsValue::JIT_BOOLEAN_TAG.cast_signed() - 1,
            ),
            Self::Number => (i64::MIN, JsValue::JIT_BOOLEAN_TAG.cast_signed() - 1),
            Self::Bool => (
                JsValue::JIT_BOOLEAN_TAG.cast_signed(),
                JsValue::JIT_NULLISH_TAG.cast_signed() - 1,
            ),
            Self::NonOwning => (i64::MIN, JsValue::JIT_FIRST_POINTER_TAG.cast_signed() - 1),
            Self::Object => (
                JsValue::JIT_FIRST_POINTER_TAG.cast_signed(),
                JsValue::JIT_STRING_TAG.cast_signed() - 1,
            ),
            Self::ObjectOrNull => (
                JsValue::JIT_NULL_BITS.cast_signed(),
                JsValue::JIT_STRING_TAG.cast_signed() - 1,
            ),
            Self::Any => (i64::MIN, i64::MAX),
        }
    }
}

use self::forward_transition::ForwardTransition;

use super::{
    ChangeTransition, ChangeTransitionAction, NamedSlots, Slot, UniqueShape,
    property_table::PropertyTable, slot::SlotAttributes,
};

/// Represent a [`SharedShape`] property transition.
#[derive(Debug, Finalize, Clone, PartialEq, Eq, Hash)]
pub(crate) struct TransitionKey {
    pub(crate) property_key: PropertyKey,
    pub(crate) attributes: SlotAttributes,
}

// SAFETY: Non of the member of this struct are garbage collected,
//         so this should be fine.
unsafe impl Trace for TransitionKey {
    empty_trace!();
}

const INSERT_PROPERTY_TRANSITION_TYPE: u8 = 0b0000_0000;
const CONFIGURE_PROPERTY_TRANSITION_TYPE: u8 = 0b0000_0001;
const PROTOTYPE_TRANSITION_TYPE: u8 = 0b0000_0010;

// Reserved for future use!
#[allow(unused)]
const RESERVED_TRANSITION_TYPE: u8 = 0b0000_0011;

bitflags! {
    /// Flags of a shape.
    #[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Finalize)]
    pub struct ShapeFlags: u8 {
        /// Represents the transition type of a [`SharedShape`].
        const TRANSITION_TYPE = 0b0000_0011;
        /// Set on shapes rooted at the ordinary-vtable root. Any object carrying
        /// a [`SharedShape`] with this flag is guaranteed to use
        /// [`ORDINARY_INTERNAL_METHODS`](crate::object::internal_methods::ORDINARY_INTERNAL_METHODS).
        const ORDINARY_VTABLE = 0b0000_0100;
        /// Set on shapes rooted at either the ordinary-vtable root or the
        /// permanent ordinary-named-reads root (`Array`, `Function`, etc.).
        /// Any object carrying a [`SharedShape`] with this flag is permanently
        /// guaranteed to use ordinary named property reads (no `READS_NONE` or
        /// `legacy.override_builtins`).
        const ORDINARY_NAMED_READS = 0b0000_1000;
    }
}

impl ShapeFlags {
    // NOTE: Remove type bits and set the new ones.
    fn insert_property_transition_from(previous: Self) -> Self {
        previous.difference(Self::TRANSITION_TYPE)
            | Self::from_bits_retain(INSERT_PROPERTY_TRANSITION_TYPE)
    }
    fn configure_property_transition_from(previous: Self) -> Self {
        previous.difference(Self::TRANSITION_TYPE)
            | Self::from_bits_retain(CONFIGURE_PROPERTY_TRANSITION_TYPE)
    }
    fn prototype_transition_from(previous: Self) -> Self {
        previous.difference(Self::TRANSITION_TYPE)
            | Self::from_bits_retain(PROTOTYPE_TRANSITION_TYPE)
    }

    const fn is_insert_transition_type(self) -> bool {
        self.intersection(Self::TRANSITION_TYPE).bits() == INSERT_PROPERTY_TRANSITION_TYPE
    }
    const fn is_configure_transition_type(self) -> bool {
        self.intersection(Self::TRANSITION_TYPE).bits() == CONFIGURE_PROPERTY_TRANSITION_TYPE
    }
}

// SAFETY: Non of the member of this struct are garbage collected,
//         so this should be fine.
unsafe impl Trace for ShapeFlags {
    empty_trace!();
}

/// The internal representation of a [`SharedShape`].
#[derive(Debug, Trace, Finalize)]
// SAFETY: `Inner` does not implement `Drop`.
#[boa_gc(unsafe_no_drop)]
struct Inner {
    /// See [`ForwardTransition`].
    forward_transitions: ForwardTransition,

    /// The count of how many properties this [`SharedShape`] holds.
    property_count: u32,

    /// Instance prototype `__proto__`.
    prototype: JsPrototype,

    // SAFETY: This is safe because nothing in [`PropertyTable`]
    //         needs tracing
    #[unsafe_ignore_trace]
    property_table: PropertyTable,

    /// The attributes of the first properties, where they can differ from the property table.
    ///
    /// A change of attributes keeps every slot, so the shape that it makes shares the property
    /// table of the shape it starts from, and keeps the attributes of its properties here. A
    /// property at an index past the end of this list has the attributes in the table.
    /// [`SharedShape::lookup`] and [`SharedShape::attributes`] read both.
    //
    // SAFETY: Attributes are plain bits and need no tracing.
    #[unsafe_ignore_trace]
    attributes: Option<Rc<[SlotAttributes]>>,

    /// The previous shape in the layout history. A prototype replacement may skip directly
    /// to the null-prototype root, leaving the property table to describe the skipped prefix.
    previous: Option<SharedShape>,

    /// Cached weak handle to this shape so inline caches and transitions share one ephemeron.
    weak_self: OnceCell<WeakGc<Inner>>,

    /// The number of transitions represented by this shared layout.
    transition_count: u16,

    /// Flags about the shape.
    flags: ShapeFlags,

    /// Set once any live object carrying this shape transitions to another shape
    /// or loses its inline storage bit. While `false`, any object verified to
    /// carry this shape is guaranteed to retain the exact same raw shape word.
    // SAFETY: Plain boolean cell, needs no tracing.
    #[unsafe_ignore_trace]
    unstable: Cell<bool>,

    /// Monotone bitmask for slots `0..64` that have ever observed an owning
    /// value (`Object`/`String`/`Symbol`/`BigInt`) or an accessor descriptor.
    // SAFETY: Plain integer bitmask, needs no tracing.
    #[unsafe_ignore_trace]
    owning_slots: Cell<u64>,

    /// Monotone bitmask for slots `0..64` that have ever observed a non-`Int32`
    /// value or an accessor descriptor.
    // SAFETY: Plain integer bitmask, needs no tracing.
    #[unsafe_ignore_trace]
    non_int32_slots: Cell<u64>,

    /// Monotone bitmask for slots `0..64` that have ever observed a non-`Number`
    /// value or an accessor descriptor.
    // SAFETY: Plain integer bitmask, needs no tracing.
    #[unsafe_ignore_trace]
    non_number_slots: Cell<u64>,

    /// Monotone bitmask for slots `0..64` that have ever observed a non-`Boolean`
    /// value or an accessor descriptor.
    // SAFETY: Plain integer bitmask, needs no tracing.
    #[unsafe_ignore_trace]
    non_bool_slots: Cell<u64>,

    /// Monotone bitmask for slots `0..64` that have ever observed a non-`Object`
    /// value or an accessor descriptor.
    // SAFETY: Plain integer bitmask, needs no tracing.
    #[unsafe_ignore_trace]
    non_object_slots: Cell<u64>,

    /// Monotone bitmask for slots `0..64` that have ever observed a value outside
    /// `{ null } ∪ Objects` or an accessor descriptor.
    // SAFETY: Plain integer bitmask, needs no tracing.
    #[unsafe_ignore_trace]
    non_obj_or_null_slots: Cell<u64>,

    /// Monomorphic target raw shape words (`[obj + SHAPE_OFFSET]`, including
    /// `JIT_INLINE_STORAGE_BIT`) observed for slots `0..SLOT_SHAPE_LIMIT`.
    /// `0` = unseen, `usize::MAX` = polymorphic / non-ordinary.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    // SAFETY: Plain integer words; liveness is verified through `slot_shape_weaks`.
    #[unsafe_ignore_trace]
    slot_shape_raws: [Cell<usize>; SLOT_SHAPE_LIMIT],

    /// Weak references corresponding to monomorphic entries in `slot_shape_raws`,
    /// allocated lazily on first object observation.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    slot_shape_weaks: GcRefCell<Vec<Option<WeakGc<Inner>>>>,

    /// Immutable monotone per-thread ID distinguishing this [`SharedShape`]
    /// from any later allocation that reuses the same `GcBox` address. Never `0`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    // SAFETY: Plain integer ID, needs no tracing.
    #[unsafe_ignore_trace]
    layout_id: u64,
}

impl Inner {
    #[inline]
    pub(super) fn weak_self(this: &Gc<Self>) -> WeakGc<Self> {
        if let Some(weak) = this.weak_self.get() {
            return weak.clone();
        }
        let weak = WeakGc::new(this);
        drop(this.weak_self.set(weak.clone()));
        weak
    }
}

/// Represents a shared object shape.
#[derive(Debug, Trace, Finalize, Clone)]
// SAFETY: `SharedShape` does not implement `Drop`.
#[boa_gc(unsafe_no_drop)]
#[repr(transparent)]
pub struct SharedShape {
    inner: Gc<Inner>,
}

impl SharedShape {
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_VALUE_OFFSET: usize = boa_gc::GcBox::<Inner>::VALUE_OFFSET;

    /// Byte offset of the immutable monotone layout ID from a [`SharedShape`]'s
    /// `GcBox` header address.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_LAYOUT_ID_OFFSET: usize =
        boa_gc::GcBox::<Inner>::VALUE_OFFSET + std::mem::offset_of!(Inner, layout_id);

    /// Returns the immutable nonzero monotone layout ID of this [`SharedShape`].
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn layout_id(&self) -> u64 {
        self.inner.layout_id
    }

    /// Returns `true` if no live object carrying this shape has ever
    /// transitioned away from it or lost its inline storage bit.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn is_stable(&self) -> bool {
        !self.inner.unstable.get()
    }

    /// Marks this shape as unstable (some live object transitioned away from it
    /// or lost inline storage), bumping [`FIELD_REP_GEN`] on the first transition.
    #[inline]
    pub(crate) fn mark_unstable(&self) {
        if !self.inner.unstable.get() {
            self.mark_unstable_cold();
        }
    }

    #[cold]
    #[inline(never)]
    fn mark_unstable_cold(&self) {
        self.inner.unstable.set(true);
        FIELD_REP_GEN.fetch_add(1, Ordering::Relaxed);
    }

    /// Returns the raw `PropertyMap::shape` word (`GcBox` address + optional
    /// `JIT_INLINE_STORAGE_BIT`) for an object carrying this [`SharedShape`].
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_raw_shape(&self, inline: bool) -> usize {
        let base = self.to_addr_usize() - Self::JIT_VALUE_OFFSET;
        if inline {
            base | super::Shape::JIT_INLINE_STORAGE_BIT
        } else {
            base
        }
    }

    /// Returns the raw tracked slot target shape word (`0` = unseen,
    /// `usize::MAX` = polymorphic, otherwise monomorphic raw shape word) for `index`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn raw_slot_shape(&self, index: u32) -> usize {
        let idx = index as usize;
        if idx >= SLOT_SHAPE_LIMIT {
            return usize::MAX;
        }
        self.inner.slot_shape_raws[idx].get()
    }

    /// If slot `index` holds only objects (`SlotRep::Object`) or objects and `null`
    /// (`SlotRep::ObjectOrNull`) with a single live, stable, ordinary-named-reads
    /// [`SharedShape`], returns `(target_shape, raw_shape)`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn stable_slot_shape(&self, index: u32) -> Option<(Self, usize)> {
        let idx = index as usize;
        if idx >= SLOT_SHAPE_LIMIT {
            return None;
        }
        if !matches!(
            self.slot_rep(index),
            SlotRep::Object | SlotRep::ObjectOrNull
        ) {
            return None;
        }
        let raw = self.inner.slot_shape_raws[idx].get();
        if raw == 0 || raw == usize::MAX {
            return None;
        }
        let weaks = self.inner.slot_shape_weaks.borrow();
        let inner = weaks.get(idx)?.as_ref()?.upgrade()?;
        let target = Self { inner };
        let expected_base = target.to_addr_usize() - Self::JIT_VALUE_OFFSET;
        if (raw & !super::Shape::JIT_INLINE_STORAGE_BIT) != expected_base {
            return None;
        }
        if !target.is_stable() || !target.is_ordinary_named_reads() {
            return None;
        }
        Some((target, raw))
    }

    /// Returns the monotone [`SlotRep`] observed for slot `index` on this shape.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn slot_rep(&self, index: u32) -> SlotRep {
        if index >= 64 {
            return SlotRep::Any;
        }
        let bit = 1u64 << index;
        if self.inner.owning_slots.get() & bit != 0 {
            if self.inner.non_object_slots.get() & bit == 0 {
                SlotRep::Object
            } else if self.inner.non_obj_or_null_slots.get() & bit == 0 {
                SlotRep::ObjectOrNull
            } else {
                SlotRep::Any
            }
        } else if self.inner.non_number_slots.get() & bit != 0 {
            if self.inner.non_bool_slots.get() & bit == 0 {
                SlotRep::Bool
            } else {
                SlotRep::NonOwning
            }
        } else if self.inner.non_int32_slots.get() & bit != 0 {
            SlotRep::Number
        } else {
            SlotRep::Int32
        }
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn owning_slots(&self) -> u64 {
        self.inner.owning_slots.get()
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn non_int32_slots(&self) -> u64 {
        self.inner.non_int32_slots.get()
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn non_number_slots(&self) -> u64 {
        self.inner.non_number_slots.get()
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn non_bool_slots(&self) -> u64 {
        self.inner.non_bool_slots.get()
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn non_object_slots(&self) -> u64 {
        self.inner.non_object_slots.get()
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn non_obj_or_null_slots(&self) -> u64 {
        self.inner.non_obj_or_null_slots.get()
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[cold]
    #[inline(never)]
    fn observe_slot_shape_cold(&self, index: usize, incoming: Option<&(usize, Self)>) {
        const INLINE_BIT: usize = super::Shape::JIT_INLINE_STORAGE_BIT;
        let mut widened = false;
        let mut stack = vec![self.inner.clone()];
        let incoming_weak = incoming.map(|(_, s)| Inner::weak_self(&s.inner));
        let incoming_raw = incoming.map(|(raw, _)| *raw);
        while let Some(node) = stack.pop() {
            let cur = node.slot_shape_raws[index].get();
            if cur == usize::MAX {
                continue;
            }
            match (cur, incoming_raw) {
                (0, Some(raw)) => {
                    node.slot_shape_raws[index].set(raw);
                    let mut weaks = node.slot_shape_weaks.borrow_mut();
                    if weaks.len() <= index {
                        weaks.resize(index + 1, None);
                    }
                    weaks[index].clone_from(&incoming_weak);
                    node.forward_transitions.live_all_targets(&mut stack);
                }
                (cur_raw, Some(raw)) if cur_raw == raw => {}
                (cur_raw, Some(raw)) if (cur_raw & !INLINE_BIT) == (raw & !INLINE_BIT) => {
                    let merged = cur_raw & raw;
                    if merged != cur_raw {
                        node.slot_shape_raws[index].set(merged);
                        widened = true;
                        node.forward_transitions.live_all_targets(&mut stack);
                    }
                }
                _ => {
                    node.slot_shape_raws[index].set(usize::MAX);
                    let mut weaks = node.slot_shape_weaks.borrow_mut();
                    if index < weaks.len() {
                        weaks[index] = None;
                    }
                    if cur != 0 {
                        widened = true;
                    }
                    node.forward_transitions.live_all_targets(&mut stack);
                }
            }
        }
        if widened {
            FIELD_REP_GEN.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    fn observe_object_value_shape(&self, index: usize, value: &JsValue) {
        const INLINE_BIT: usize = super::Shape::JIT_INLINE_STORAGE_BIT;
        if index >= SLOT_SHAPE_LIMIT {
            return;
        }
        let cur = self.inner.slot_shape_raws[index].get();
        if cur == usize::MAX {
            return;
        }
        let Some(obj) = value.as_object_borrowed() else {
            self.observe_slot_shape_cold(index, None);
            return;
        };
        let Ok(borrowed) = obj.try_borrow() else {
            self.observe_slot_shape_cold(index, None);
            return;
        };
        let shape = borrowed.properties().shape.as_shape();
        let raw = shape.raw_bits();
        if raw != 0
            && raw != usize::MAX
            && (cur == raw || ((cur & INLINE_BIT) == 0 && cur == (raw & !INLINE_BIT)))
        {
            return;
        }
        let incoming = shape
            .to_shared()
            .filter(Self::is_ordinary_named_reads)
            .map(|s| (raw, s));
        drop(borrowed);
        self.observe_slot_shape_cold(index, incoming.as_ref());
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn widen_slots_cold(
        &self,
        add_owning: u64,
        add_non_int32: u64,
        add_non_num: u64,
        add_non_bool: u64,
        add_non_obj: u64,
        add_non_obj_or_null: u64,
    ) {
        let mut changed = false;
        let mut stack = vec![self.inner.clone()];
        while let Some(node) = stack.pop() {
            let old_owning = node.owning_slots.get();
            let old_non_int32 = node.non_int32_slots.get();
            let old_non_num = node.non_number_slots.get();
            let old_non_bool = node.non_bool_slots.get();
            let old_non_obj = node.non_object_slots.get();
            let old_non_obj_or_null = node.non_obj_or_null_slots.get();
            let new_owning = old_owning | add_owning;
            let new_non_int32 = old_non_int32 | add_non_int32;
            let new_non_num = old_non_num | add_non_num;
            let new_non_bool = old_non_bool | add_non_bool;
            let new_non_obj = old_non_obj | add_non_obj;
            let new_non_obj_or_null = old_non_obj_or_null | add_non_obj_or_null;
            if new_owning == old_owning
                && new_non_int32 == old_non_int32
                && new_non_num == old_non_num
                && new_non_bool == old_non_bool
                && new_non_obj == old_non_obj
                && new_non_obj_or_null == old_non_obj_or_null
            {
                continue;
            }
            node.owning_slots.set(new_owning);
            node.non_int32_slots.set(new_non_int32);
            node.non_number_slots.set(new_non_num);
            node.non_bool_slots.set(new_non_bool);
            node.non_object_slots.set(new_non_obj);
            node.non_obj_or_null_slots.set(new_non_obj_or_null);
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            {
                let mut invalid_shapes = add_non_obj_or_null & ((1u64 << SLOT_SHAPE_LIMIT) - 1);
                if invalid_shapes != 0 {
                    let mut weaks = node.slot_shape_weaks.borrow_mut();
                    while invalid_shapes != 0 {
                        let idx = invalid_shapes.trailing_zeros() as usize;
                        invalid_shapes &= invalid_shapes - 1;
                        node.slot_shape_raws[idx].set(usize::MAX);
                        if idx < weaks.len() {
                            weaks[idx] = None;
                        }
                    }
                }
            }
            changed = true;
            node.forward_transitions.live_all_targets(&mut stack);
        }
        if changed {
            FIELD_REP_GEN.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records a value written into slot `index`, widening this shape and all
    /// live forward descendants if the value exceeds the current slot rep.
    #[inline]
    pub(crate) fn observe_slot_value(&self, index: u32, value: &JsValue) {
        if index >= 64 {
            return;
        }
        let bit = 1u64 << index;
        if (self.inner.owning_slots.get() & self.inner.non_obj_or_null_slots.get() & bit) != 0 {
            return;
        }
        let (owning, non_int32, non_number, non_bool, non_object, non_obj_or_null) =
            value.slot_rep_violations();
        let add_owning = if owning { bit } else { 0 };
        let add_non_int32 = if non_int32 { bit } else { 0 };
        let add_non_num = if non_number { bit } else { 0 };
        let add_non_bool = if non_bool { bit } else { 0 };
        let add_non_obj = if non_object { bit } else { 0 };
        let add_non_obj_or_null = if non_obj_or_null { bit } else { 0 };
        if ((add_owning & !self.inner.owning_slots.get())
            | (add_non_int32 & !self.inner.non_int32_slots.get())
            | (add_non_num & !self.inner.non_number_slots.get())
            | (add_non_bool & !self.inner.non_bool_slots.get())
            | (add_non_obj & !self.inner.non_object_slots.get())
            | (add_non_obj_or_null & !self.inner.non_obj_or_null_slots.get()))
            != 0
        {
            self.widen_slots_cold(
                add_owning,
                add_non_int32,
                add_non_num,
                add_non_bool,
                add_non_obj,
                add_non_obj_or_null,
            );
        }
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        if owning && !non_object {
            self.observe_object_value_shape(index as usize, value);
        }
    }

    /// Records a full slice of slot values (slots `0..values.len()`).
    #[inline]
    pub(crate) fn observe_slot_values(&self, values: &[JsValue]) {
        let n = values.len().min(64);
        if n == 0 {
            return;
        }
        let all_bits = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        if ((self.inner.owning_slots.get() & self.inner.non_obj_or_null_slots.get()) & all_bits)
            == all_bits
        {
            return;
        }
        let mut add_owning = 0u64;
        let mut add_non_int32 = 0u64;
        let mut add_non_num = 0u64;
        let mut add_non_bool = 0u64;
        let mut add_non_obj = 0u64;
        let mut add_non_obj_or_null = 0u64;
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        let mut obj_mask = 0u32;
        for (i, value) in values.iter().take(n).enumerate() {
            let bit = 1u64 << i;
            let (owning, non_int32, non_number, non_bool, non_object, non_obj_or_null) =
                value.slot_rep_violations();
            if owning {
                add_owning |= bit;
            }
            if non_int32 {
                add_non_int32 |= bit;
            }
            if non_number {
                add_non_num |= bit;
            }
            if non_bool {
                add_non_bool |= bit;
            }
            if non_object {
                add_non_obj |= bit;
            }
            if non_obj_or_null {
                add_non_obj_or_null |= bit;
            }
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            if owning && !non_object && i < SLOT_SHAPE_LIMIT {
                obj_mask |= 1u32 << i;
            }
        }
        if ((add_owning & !self.inner.owning_slots.get())
            | (add_non_int32 & !self.inner.non_int32_slots.get())
            | (add_non_num & !self.inner.non_number_slots.get())
            | (add_non_bool & !self.inner.non_bool_slots.get())
            | (add_non_obj & !self.inner.non_object_slots.get())
            | (add_non_obj_or_null & !self.inner.non_obj_or_null_slots.get()))
            != 0
        {
            self.widen_slots_cold(
                add_owning,
                add_non_int32,
                add_non_num,
                add_non_bool,
                add_non_obj,
                add_non_obj_or_null,
            );
        }
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        while obj_mask != 0 {
            let idx = obj_mask.trailing_zeros() as usize;
            obj_mask &= obj_mask - 1;
            self.observe_object_value_shape(idx, &values[idx]);
        }
    }

    /// Raw NaN-boxed counterpart of [`Self::observe_slot_values`].
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn observe_slot_bits_slice(&self, values: &[u64]) {
        let n = values.len().min(64);
        if n == 0 {
            return;
        }
        let all_bits = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        if ((self.inner.owning_slots.get() & self.inner.non_obj_or_null_slots.get()) & all_bits)
            == all_bits
        {
            return;
        }
        let mut add_owning = 0u64;
        let mut add_non_int32 = 0u64;
        let mut add_non_num = 0u64;
        let mut add_non_bool = 0u64;
        let mut add_non_obj = 0u64;
        let mut add_non_obj_or_null = 0u64;
        let mut obj_mask = 0u32;
        for (i, &bits) in values.iter().take(n).enumerate() {
            let bit = 1u64 << i;
            let (owning, non_int32, non_number, non_bool, non_object, non_obj_or_null) =
                JsValue::slot_rep_violations_bits(bits);
            if owning {
                add_owning |= bit;
            }
            if non_int32 {
                add_non_int32 |= bit;
            }
            if non_number {
                add_non_num |= bit;
            }
            if non_bool {
                add_non_bool |= bit;
            }
            if non_object {
                add_non_obj |= bit;
            }
            if non_obj_or_null {
                add_non_obj_or_null |= bit;
            }
            if owning && !non_object && i < SLOT_SHAPE_LIMIT {
                obj_mask |= 1u32 << i;
            }
        }
        if ((add_owning & !self.inner.owning_slots.get())
            | (add_non_int32 & !self.inner.non_int32_slots.get())
            | (add_non_num & !self.inner.non_number_slots.get())
            | (add_non_bool & !self.inner.non_bool_slots.get())
            | (add_non_obj & !self.inner.non_object_slots.get())
            | (add_non_obj_or_null & !self.inner.non_obj_or_null_slots.get()))
            != 0
        {
            self.widen_slots_cold(
                add_owning,
                add_non_int32,
                add_non_num,
                add_non_bool,
                add_non_obj,
                add_non_obj_or_null,
            );
        }
        while obj_mask != 0 {
            let idx = obj_mask.trailing_zeros() as usize;
            obj_mask &= obj_mask - 1;
            // SAFETY: On 64-bit NaN-boxed builds (`not(feature = "jsvalue-enum")`),
            // `JsValue` has identical layout to `u64` and `values` contains live
            // NaN-boxed values kept alive by the caller.
            let val = unsafe { &*std::ptr::from_ref(&values[idx]).cast::<JsValue>() };
            self.observe_object_value_shape(idx, val);
        }
    }

    /// Marks slot `index` as [`SlotRep::Any`] (e.g., accessor or owning write).
    #[inline]
    pub(crate) fn observe_slot_any(&self, index: u32) {
        if index >= 64 {
            return;
        }
        let bit = 1u64 << index;
        if (self.inner.owning_slots.get() & self.inner.non_obj_or_null_slots.get() & bit) == 0 {
            self.widen_slots_cold(bit, bit, bit, bit, bit, bit);
        }
    }

    /// Marks slot `index` as having observed an `Int32` (widening `Bool`/`Object`
    /// if previously narrower).
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn observe_slot_int32(&self, index: u32) {
        if index >= 64 {
            return;
        }
        let bit = 1u64 << index;
        if (self.inner.non_bool_slots.get()
            & self.inner.non_object_slots.get()
            & self.inner.non_obj_or_null_slots.get()
            & bit)
            == 0
        {
            self.widen_slots_cold(0, 0, 0, bit, bit, bit);
        }
    }

    /// Marks slot `index` as at least [`SlotRep::Number`] (e.g., `f64` write).
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn observe_slot_non_int32(&self, index: u32) {
        if index >= 64 {
            return;
        }
        let bit = 1u64 << index;
        if (self.inner.non_int32_slots.get()
            & self.inner.non_bool_slots.get()
            & self.inner.non_object_slots.get()
            & self.inner.non_obj_or_null_slots.get()
            & bit)
            == 0
        {
            self.widen_slots_cold(0, bit, 0, bit, bit, bit);
        }
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_PROTOTYPE_OFFSET: usize = {
        assert!(size_of::<JsPrototype>() == size_of::<usize>());
        assert!(align_of::<JsPrototype>() == align_of::<usize>());
        boa_gc::GcBox::<Inner>::VALUE_OFFSET + std::mem::offset_of!(Inner, prototype)
    };

    fn property_table(&self) -> &PropertyTable {
        &self.inner.property_table
    }
    /// Return the property count that this shape owns in the [`PropertyTable`].
    fn property_count(&self) -> u32 {
        self.inner.property_count
    }
    /// Getter for the transition count field.
    #[must_use]
    pub fn transition_count(&self) -> u16 {
        self.inner.transition_count
    }
    /// Returns the previous shape in the layout history, if one is retained.
    #[must_use]
    pub fn previous(&self) -> Option<&Self> {
        self.inner.previous.as_ref()
    }
    /// Get the prototype of the shape.
    #[must_use]
    pub fn prototype(&self) -> JsPrototype {
        self.inner.prototype.clone()
    }

    #[inline]
    pub(crate) fn prototype_ref(&self) -> Option<&JsObject> {
        self.inner.prototype.as_ref()
    }
    /// Get the flags of the shape.
    fn flags(&self) -> ShapeFlags {
        self.inner.flags
    }
    /// Returns `true` if every object carrying this [`SharedShape`] is guaranteed
    /// to use [`ORDINARY_INTERNAL_METHODS`](crate::object::internal_methods::ORDINARY_INTERNAL_METHODS).
    #[inline]
    pub(crate) fn is_ordinary_vtable(&self) -> bool {
        self.inner.flags.contains(ShapeFlags::ORDINARY_VTABLE)
    }
    /// Returns `true` if every object carrying this [`SharedShape`] is permanently
    /// guaranteed to use ordinary named property reads.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn is_ordinary_named_reads(&self) -> bool {
        self.inner.flags.contains(ShapeFlags::ORDINARY_NAMED_READS)
    }
    /// Getter for the [`ForwardTransition`] field.
    fn forward_transitions(&self) -> &ForwardTransition {
        &self.inner.forward_transitions
    }

    /// Walks live forward property-insertion transitions (bounded) to determine
    /// the maximum observed slot count up to `max_slots` (constructor slack tracking).
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn max_observed_inline_slots(&self, max_slots: usize) -> usize {
        let base_len = self.property_count() as usize;
        if base_len >= max_slots {
            return max_slots;
        }
        let mut best = base_len;
        let mut stack = vec![self.clone()];
        let mut visited = 0usize;
        let mut children = Vec::new();
        while let Some(current) = stack.pop() {
            if visited >= 16 || best >= max_slots {
                break;
            }
            visited += 1;
            let current_len = current.property_count() as usize;
            children.clear();
            current
                .forward_transitions()
                .live_property_targets(&mut children);
            for child_inner in children.drain(..) {
                let child = Self { inner: child_inner };
                let len = child.property_count() as usize;
                if len > current_len {
                    if len > best {
                        best = len.min(max_slots);
                        if best >= max_slots {
                            break;
                        }
                    }
                    if len < max_slots {
                        stack.push(child);
                    }
                }
            }
        }
        best
    }
    /// Check if the shape has the given prototype.
    #[must_use]
    pub fn has_prototype(&self, prototype: &JsObject) -> bool {
        self.inner.prototype.as_ref() == Some(prototype)
    }

    pub(super) fn appends_to(&self, parent: &Self) -> bool {
        self.flags().is_insert_transition_type()
            && self
                .previous()
                .is_some_and(|previous| Gc::ptr_eq(&previous.inner, &parent.inner))
    }

    /// Create a new [`SharedShape`].
    fn new(inner: Inner) -> Self {
        Self {
            // SAFETY: `Inner` contains only `Gc`/`WeakGc`/primitive fields with no custom `Finalize`.
            // `NO_PRE_SWEEP_BIT` keeps `SharedShape` alive across Phase 0.5 pre-sweep even when
            // only uncounted `PropertyMap` (`ObjectShape`) edges reference it; full Phase 2 mark
            // still traces every live object's shape.
            inner: unsafe { Gc::new_non_resurrecting_no_pre_sweep(inner) },
        }
    }

    /// Create an ordinary-vtable root [`SharedShape`].
    #[must_use]
    pub(crate) fn root() -> Self {
        Self::root_with_flags(ShapeFlags::ORDINARY_VTABLE | ShapeFlags::ORDINARY_NAMED_READS)
    }

    /// Create a root [`SharedShape`] for non-ordinary objects (`Array`, `Function`,
    /// etc.) whose vtable permanently uses ordinary named property reads.
    #[must_use]
    pub(crate) fn ordinary_named_reads_root() -> Self {
        Self::root_with_flags(ShapeFlags::ORDINARY_NAMED_READS)
    }

    /// Create a non-ordinary-vtable root [`SharedShape`] for exotic objects with
    /// custom or switchable named property reads.
    #[must_use]
    pub(crate) fn exotic_root() -> Self {
        Self::root_with_flags(ShapeFlags::empty())
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[allow(clippy::type_complexity)]
    fn clone_slot_shapes(
        &self,
        limit: usize,
        invalidate_mask: u64,
    ) -> (
        [Cell<usize>; SLOT_SHAPE_LIMIT],
        GcRefCell<Vec<Option<WeakGc<Inner>>>>,
    ) {
        let mut raws = [const { Cell::new(0) }; SLOT_SHAPE_LIMIT];
        let src_weaks = self.inner.slot_shape_weaks.borrow();
        let mut weaks = if src_weaks.is_empty() {
            Vec::new()
        } else {
            let take = src_weaks.len().min(limit);
            src_weaks[..take].to_vec()
        };
        for (i, dst) in raws
            .iter_mut()
            .enumerate()
            .take(limit.min(SLOT_SHAPE_LIMIT))
        {
            if (invalidate_mask & (1u64 << i)) != 0 {
                *dst = Cell::new(usize::MAX);
                if i < weaks.len() {
                    weaks[i] = None;
                }
            } else {
                *dst = Cell::new(self.inner.slot_shape_raws[i].get());
            }
        }
        (raws, GcRefCell::new(weaks))
    }

    fn root_with_flags(flags: ShapeFlags) -> Self {
        Self::new(Inner {
            forward_transitions: ForwardTransition::default(),
            prototype: None,
            property_count: 0,
            // Most of the time the root shape initiates with between 1-4 properties.
            property_table: PropertyTable::with_capacity(4),
            attributes: None,
            previous: None,
            weak_self: OnceCell::new(),
            flags,
            unstable: Cell::new(false),
            transition_count: 0,
            owning_slots: Cell::new(0),
            non_int32_slots: Cell::new(0),
            non_number_slots: Cell::new(0),
            non_bool_slots: Cell::new(0),
            non_object_slots: Cell::new(0),
            non_obj_or_null_slots: Cell::new(0),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_raws: [const { Cell::new(0) }; SLOT_SHAPE_LIMIT],
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_weaks: GcRefCell::new(Vec::new()),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            layout_id: next_layout_id(),
        })
    }

    /// Create a [`SharedShape`] change prototype transition.
    pub(crate) fn change_prototype_transition(&self, prototype: JsPrototype) -> Self {
        if let Some(shape) = self.forward_transitions().get_prototype(&prototype) {
            // A shape that can be upgraded is alive, so it owns its prototype and the address the
            // entry was stored under still belongs to that prototype. A shape that was collected
            // cannot be upgraded: the collector clears its weak references before it frees the
            // shape, and the prototype with it. So an entry left behind by a freed prototype never
            // returns a shape, even when a new object is allocated at the same address.
            // The comparison states this invariant and costs one pointer comparison.
            if let Some(inner) = shape.upgrade()
                && inner.prototype == prototype
            {
                return Self { inner };
            }

            self.forward_transitions().prune_prototype_transitions();
        }
        // A prototype replacement must not keep the old prototype alive through
        // the layout history. Keep the canonical root for later property rollbacks.
        let mut previous = self;
        if self.inner.prototype.is_some() {
            while let Some(parent) = previous.previous() {
                previous = parent;
            }
        }
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        let (slot_shape_raws, slot_shape_weaks) = self.clone_slot_shapes(SLOT_SHAPE_LIMIT, 0);
        let new_inner_shape = Inner {
            forward_transitions: ForwardTransition::default(),
            prototype,
            property_table: self.property_table().clone(),
            attributes: self.inner.attributes.clone(),
            property_count: self.property_count(),
            previous: Some(previous.clone()),
            weak_self: OnceCell::new(),
            transition_count: self.transition_count() + 1,
            flags: ShapeFlags::prototype_transition_from(self.flags()),
            unstable: Cell::new(false),
            owning_slots: Cell::new(self.inner.owning_slots.get()),
            non_int32_slots: Cell::new(self.inner.non_int32_slots.get()),
            non_number_slots: Cell::new(self.inner.non_number_slots.get()),
            non_bool_slots: Cell::new(self.inner.non_bool_slots.get()),
            non_object_slots: Cell::new(self.inner.non_object_slots.get()),
            non_obj_or_null_slots: Cell::new(self.inner.non_obj_or_null_slots.get()),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_raws,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_weaks,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            layout_id: next_layout_id(),
        };
        let new_shape = Self::new(new_inner_shape);

        self.forward_transitions()
            .insert_prototype(&new_shape.inner.prototype, &new_shape.inner);

        new_shape
    }

    /// Create a [`SharedShape`] insert property transition.
    pub(crate) fn insert_property_transition(&self, key: TransitionKey) -> Self {
        self.cached_insertion(&key)
            .unwrap_or_else(|| self.new_insertion(key))
    }

    /// Ordinary additions can fall back to a private table. Template
    /// construction and replay above always require a shared result.
    pub(super) fn try_insert_property_transition(
        &self,
        key: TransitionKey,
    ) -> Result<Self, TransitionKey> {
        if let Some(shape) = self.cached_insertion(&key) {
            return Ok(shape);
        }
        if !self
            .forward_transitions()
            .has_property_capacity(self.property_count())
        {
            return Err(key);
        }
        Ok(self.new_insertion(key))
    }

    fn cached_insertion(&self, key: &TransitionKey) -> Option<Self> {
        let shape = self.forward_transitions().get_property(key)?;
        if let Some(inner) = shape.upgrade() {
            return Some(Self { inner });
        }
        self.forward_transitions().prune_property_transitions();
        None
    }

    fn new_insertion(&self, key: TransitionKey) -> Self {
        let property_table = self.property_table().add_property_deep_clone_if_needed(
            key.property_key.clone(),
            key.attributes,
            self.property_count(),
        );
        let accessor_bits = if key.attributes.is_accessor_descriptor() {
            let slot_idx = property_table
                .inner()
                .borrow()
                .keys
                .get(self.property_count() as usize)
                .map_or(0, |(_, slot)| slot.index);
            let b0 = if slot_idx < 64 { 1u64 << slot_idx } else { 0 };
            let b1 = if slot_idx + 1 < 64 {
                1u64 << (slot_idx + 1)
            } else {
                0
            };
            b0 | b1
        } else {
            0
        };
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        let (slot_shape_raws, slot_shape_weaks) =
            self.clone_slot_shapes(SLOT_SHAPE_LIMIT, accessor_bits);
        let new_inner_shape = Inner {
            prototype: self.prototype(),
            forward_transitions: ForwardTransition::default(),
            property_table,
            attributes: self.inner.attributes.clone(),
            property_count: self.property_count() + 1,
            previous: Some(self.clone()),
            weak_self: OnceCell::new(),
            transition_count: self.transition_count() + 1,
            flags: ShapeFlags::insert_property_transition_from(self.flags()),
            unstable: Cell::new(false),
            owning_slots: Cell::new(self.inner.owning_slots.get() | accessor_bits),
            non_int32_slots: Cell::new(self.inner.non_int32_slots.get() | accessor_bits),
            non_number_slots: Cell::new(self.inner.non_number_slots.get() | accessor_bits),
            non_bool_slots: Cell::new(self.inner.non_bool_slots.get() | accessor_bits),
            non_object_slots: Cell::new(self.inner.non_object_slots.get() | accessor_bits),
            non_obj_or_null_slots: Cell::new(
                self.inner.non_obj_or_null_slots.get() | accessor_bits,
            ),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_raws,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_weaks,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            layout_id: next_layout_id(),
        };
        let new_shape = Self::new(new_inner_shape);

        self.forward_transitions()
            .insert_property(key, &new_shape.inner);

        new_shape
    }

    /// Create a [`SharedShape`] change prototype transition, returning [`ChangeTransition`].
    pub(crate) fn change_attributes_transition(
        &self,
        key: TransitionKey,
    ) -> ChangeTransition<Self> {
        let (index, slot) = self
            .index_of(&key.property_key)
            .expect("the property must exist");

        // Check if we have already created such a transition, if so use it!
        if let Some(shape) = self.forward_transitions().get_property(&key) {
            if let Some(inner) = shape.upgrade() {
                let action = if slot.attributes.width_match(key.attributes) {
                    ChangeTransitionAction::Nothing
                } else if slot.attributes.is_accessor_descriptor() {
                    // Accessor property --> Data property
                    ChangeTransitionAction::Remove
                } else {
                    // Data property --> Accessor property
                    ChangeTransitionAction::Insert
                };

                return ChangeTransition {
                    shape: Self { inner },
                    action,
                };
            }

            self.forward_transitions().prune_property_transitions();
        }

        // The attribute change transitions, didn't change from accessor to data property or vice-versa.
        if slot.attributes.width_match(key.attributes) {
            let mut attributes = self.attributes();
            attributes[index] = key.attributes;
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            let (slot_shape_raws, slot_shape_weaks) = self.clone_slot_shapes(SLOT_SHAPE_LIMIT, 0);
            let inner_shape = Inner {
                forward_transitions: ForwardTransition::default(),
                prototype: self.prototype(),
                property_table: self.property_table().clone(),
                attributes: Some(attributes.into()),
                property_count: self.property_count(),
                previous: Some(self.clone()),
                weak_self: OnceCell::new(),
                transition_count: self.transition_count() + 1,
                flags: ShapeFlags::configure_property_transition_from(self.flags()),
                unstable: Cell::new(false),
                owning_slots: Cell::new(self.inner.owning_slots.get()),
                non_int32_slots: Cell::new(self.inner.non_int32_slots.get()),
                non_number_slots: Cell::new(self.inner.non_number_slots.get()),
                non_bool_slots: Cell::new(self.inner.non_bool_slots.get()),
                non_object_slots: Cell::new(self.inner.non_object_slots.get()),
                non_obj_or_null_slots: Cell::new(self.inner.non_obj_or_null_slots.get()),
                #[cfg(all(
                    feature = "jit",
                    target_pointer_width = "64",
                    not(feature = "jsvalue-enum")
                ))]
                slot_shape_raws,
                #[cfg(all(
                    feature = "jit",
                    target_pointer_width = "64",
                    not(feature = "jsvalue-enum")
                ))]
                slot_shape_weaks,
                #[cfg(all(
                    feature = "jit",
                    target_pointer_width = "64",
                    not(feature = "jsvalue-enum")
                ))]
                layout_id: next_layout_id(),
            };
            let shape = Self::new(inner_shape);

            self.forward_transitions()
                .insert_property(key, &shape.inner);

            return ChangeTransition {
                shape,
                action: ChangeTransitionAction::Nothing,
            };
        }

        // Rollback to before the property was added.
        let (mut base, transitions) = self.rollback_before(&key.property_key);

        // Apply this property.
        base = base.insert_property_transition(key);

        // Apply the properties that were added after it.
        for transition in transitions {
            base = base.insert_property_transition(transition);
        }

        // Determine action to be performed on the storage.
        let action = if slot.attributes.is_accessor_descriptor() {
            // Accessor property --> Data property
            ChangeTransitionAction::Remove
        } else {
            // Data property --> Accessor property
            ChangeTransitionAction::Insert
        };

        ChangeTransition {
            shape: base,
            action,
        }
    }

    /// The shape that `Object.seal` or `Object.freeze` gives to an object with this shape.
    ///
    /// Every property becomes non-configurable, and a frozen data property also non-writable. Each
    /// shape keeps the result of each level, so objects that start from the same shape share it.
    /// Returns this shape if no attribute changes.
    pub(crate) fn integrity_transition(&self, level: IntegrityLevel) -> Self {
        if let Some(inner) = self.forward_transitions().get_integrity(level) {
            return Self { inner };
        }

        let attributes = self.attributes();
        let changed: Vec<_> = attributes
            .iter()
            .map(|attributes| attributes.with_integrity(level))
            .collect();
        if changed == attributes {
            return self.clone();
        }

        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        let (slot_shape_raws, slot_shape_weaks) = self.clone_slot_shapes(SLOT_SHAPE_LIMIT, 0);
        let shape = Self::new(Inner {
            forward_transitions: ForwardTransition::default(),
            prototype: self.prototype(),
            property_table: self.property_table().clone(),
            attributes: Some(changed.into()),
            property_count: self.property_count(),
            previous: Some(self.clone()),
            weak_self: OnceCell::new(),
            transition_count: self.transition_count() + 1,
            flags: ShapeFlags::configure_property_transition_from(self.flags()),
            unstable: Cell::new(false),
            owning_slots: Cell::new(self.inner.owning_slots.get()),
            non_int32_slots: Cell::new(self.inner.non_int32_slots.get()),
            non_number_slots: Cell::new(self.inner.non_number_slots.get()),
            non_bool_slots: Cell::new(self.inner.non_bool_slots.get()),
            non_object_slots: Cell::new(self.inner.non_object_slots.get()),
            non_obj_or_null_slots: Cell::new(self.inner.non_obj_or_null_slots.get()),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_raws,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_weaks,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            layout_id: next_layout_id(),
        });
        self.forward_transitions()
            .insert_integrity(level, &shape.inner);
        shape
    }

    /// Shares a restored prefix by replaying the current slots under the current prototype.
    fn replay_prefix(&self, root: &Self, attributes: &[SlotAttributes]) -> Self {
        let mut base = if let Some(prototype) = self.prototype() {
            root.change_prototype_transition(Some(prototype))
        } else {
            root.clone()
        };
        let transitions: Vec<_> = self
            .property_table()
            .inner()
            .borrow()
            .keys
            .iter()
            .zip(attributes)
            .map(|((property_key, _), attributes)| TransitionKey {
                property_key: property_key.clone(),
                attributes: *attributes,
            })
            .collect();
        for transition in transitions {
            let Ok(next) = base.try_insert_property_transition(transition) else {
                return self.detached_prefix(root, attributes.len());
            };
            base = next;
        }
        base
    }

    /// Restores a prefix without adding edges to a full transition map.
    fn detached_prefix(&self, root: &Self, count: usize) -> Self {
        debug_assert!(root.previous().is_none() && root.inner.prototype.is_none());
        let attributes = self
            .inner
            .attributes
            .as_deref()
            .map(|attributes| Rc::from(&attributes[..count.min(attributes.len())]));
        let transition_count = u16::try_from(count + usize::from(self.inner.prototype.is_some()))
            .expect("a shared shape's prefix fits in its transition count");

        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        let (slot_shape_raws, slot_shape_weaks) =
            self.clone_slot_shapes(count.min(SLOT_SHAPE_LIMIT), 0);
        Self::new(Inner {
            forward_transitions: ForwardTransition::default(),
            prototype: self.prototype(),
            property_table: self.property_table().clone(),
            attributes,
            property_count: count as u32,
            previous: Some(root.clone()),
            weak_self: OnceCell::new(),
            transition_count,
            flags: ShapeFlags::prototype_transition_from(self.flags()),
            unstable: Cell::new(false),
            owning_slots: Cell::new(self.inner.owning_slots.get()),
            non_int32_slots: Cell::new(self.inner.non_int32_slots.get()),
            non_number_slots: Cell::new(self.inner.non_number_slots.get()),
            non_bool_slots: Cell::new(self.inner.non_bool_slots.get()),
            non_object_slots: Cell::new(self.inner.non_object_slots.get()),
            non_obj_or_null_slots: Cell::new(self.inner.non_obj_or_null_slots.get()),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_raws,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            slot_shape_weaks,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            layout_id: next_layout_id(),
        })
    }

    /// Rollback to the shape before the insertion of the property with the given key.
    ///
    /// This returns a shape that has the prototype of this shape, and the properties that were
    /// inserted before `key`. It also returns the transitions that insert the properties that come
    /// after `key`, in insertion order. Every property has its current attributes.
    ///
    /// For example, with the following chain:
    ///
    /// ```text
    ///        INSERT(x)             INSERT(y)                INSERT(z)                  CONFIGURE(x)
    /// { }  ------------>  { x }  ------------>  { x, y }  ------------>  { x, y, z }  -------------->  { x, y, z }
    /// ```
    ///
    /// A rollback of `y` finds the shape `{ x }`, applies `CONFIGURE(x)` to it, and returns the
    /// result with the transition `INSERT(z)`.
    ///
    /// The attributes come from [`Self::attributes`]. A transition that changed the attributes of
    /// a property does not store which property it changed.
    fn rollback_before(&self, key: &PropertyKey) -> (Self, Vec<TransitionKey>) {
        let attributes = self.attributes();
        let (index, _) = self.index_of(key).expect("the property must exist");

        // The borrow ends before the transitions below, which can add to this table.
        let transitions = {
            let table = self.property_table().inner().borrow();
            table.keys[index + 1..self.property_count() as usize]
                .iter()
                .zip(&attributes[index + 1..])
                .map(|((property_key, _), attributes)| TransitionKey {
                    property_key: property_key.clone(),
                    attributes: *attributes,
                })
                .collect()
        };

        // Only an insertion adds to the property count.
        let mut configured = false;
        let mut base = self;
        while base.property_count() as usize > index {
            configured |= base.flags().is_configure_transition_type();
            let previous = base
                .previous()
                .expect("the root shape does not have properties");
            if (previous.property_count() as usize) < index {
                // The current table and attributes give the entire surviving prefix.
                return (
                    self.replay_prefix(previous, &attributes[..index]),
                    transitions,
                );
            }
            base = previous;
        }
        let mut base = base.clone();

        if base.inner.prototype != self.inner.prototype {
            base = base.change_prototype_transition(self.prototype());
        }

        // The attributes of an earlier property can have changed after `key` was inserted.
        if configured {
            let changed: Vec<_> = {
                let base_attributes = base.attributes();
                let table = self.property_table().inner().borrow();
                table.keys[..index]
                    .iter()
                    .zip(&attributes[..index])
                    .zip(&base_attributes[..index])
                    .filter(|((_, attributes), base_attributes)| attributes != base_attributes)
                    .map(|(((property_key, _), attributes), _)| TransitionKey {
                        property_key: property_key.clone(),
                        attributes: *attributes,
                    })
                    .collect()
            };
            for key in changed {
                base = base.change_attributes_transition(key).shape;
            }
        }

        (base, transitions)
    }

    /// Remove a property from [`SharedShape`], returning the new [`SharedShape`].
    pub(crate) fn remove_property_transition(&self, key: &PropertyKey) -> Self {
        let (mut base, transitions) = self.rollback_before(key);

        for transition in transitions {
            base = base.insert_property_transition(transition);
        }

        base
    }

    /// Do a property lookup, returns [`None`] if property not found.
    #[inline]
    pub(crate) fn lookup(&self, key: &PropertyKey) -> Option<Slot> {
        self.index_of(key).map(|(_, slot)| slot)
    }

    /// Zero-clone string-key lookup optimized for small shapes (`<= 8` properties),
    /// comparing `JsString` pointers before content equality to skip `PropertyKey`
    /// cloning and hash probing.
    #[inline]
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn lookup_str(&self, key: &crate::JsString) -> Option<Slot> {
        let property_count = self.property_count();
        if property_count == 0 {
            return None;
        }
        if property_count <= 8 {
            let property_table_inner = self.property_table().inner().borrow();
            for (idx, (entry_key, entry_slot)) in property_table_inner.keys
                [..property_count as usize]
                .iter()
                .enumerate()
            {
                if let PropertyKey::String(entry_str) = entry_key
                    && (crate::JsString::ptr_eq(entry_str, key) || entry_str == key)
                {
                    let mut slot = *entry_slot;
                    if let Some(attributes) = self.inner.attributes.as_deref()
                        && let Some(attributes) = attributes.get(idx)
                    {
                        slot.attributes = *attributes;
                    }
                    return Some(slot);
                }
            }
            return None;
        }
        self.lookup(&PropertyKey::String(key.clone()))
    }

    /// The index of a property in insertion order, and its slot with its attributes in this shape.
    fn index_of(&self, key: &PropertyKey) -> Option<(usize, Slot)> {
        let property_count = self.property_count();
        if property_count == 0 {
            return None;
        }

        let property_table_inner = self.property_table().inner().borrow();
        let (index, mut slot) = if property_count <= 4 {
            let mut found = None;
            for (idx, (entry_key, entry_slot)) in property_table_inner.keys
                [..property_count as usize]
                .iter()
                .enumerate()
            {
                if entry_key == key {
                    found = Some((idx, *entry_slot));
                    break;
                }
            }
            found?
        } else {
            // The table can hold properties that only later shapes have.
            let (index, slot) = property_table_inner.map.get(key)?;
            if *index >= property_count {
                return None;
            }
            (*index as usize, *slot)
        };
        if let Some(attributes) = self.inner.attributes.as_deref()
            && let Some(attributes) = attributes.get(index)
        {
            slot.attributes = *attributes;
        }
        Some((index, slot))
    }

    /// The number of properties that were inserted after `key`.
    pub(crate) fn count_after(&self, key: &PropertyKey) -> usize {
        self.index_of(key)
            .map_or(0, |(index, _)| self.property_count() as usize - index - 1)
    }

    /// The attributes of every property of this shape, in insertion order.
    fn attributes(&self) -> Vec<SlotAttributes> {
        let table = self.property_table().inner().borrow();
        let mut attributes: Vec<_> = table.keys[..self.property_count() as usize]
            .iter()
            .map(|(_, slot)| slot.attributes)
            .collect();
        if let Some(changed) = self.inner.attributes.as_deref() {
            attributes[..changed.len()].copy_from_slice(changed);
        }
        attributes
    }

    /// Gets all keys first strings then symbols in creation order.
    pub(crate) fn keys(&self) -> Vec<PropertyKey> {
        let property_table = self.property_table().inner().borrow();
        property_table.keys_cloned_n(self.property_count())
    }

    pub(super) fn with_named_slots<R>(&self, read: impl FnOnce(NamedSlots<'_>) -> R) -> R {
        let table = self.property_table().inner().borrow();
        read(NamedSlots::new(
            &table.keys[..self.property_count() as usize],
            self.inner.attributes.as_deref().unwrap_or_default(),
        ))
    }

    /// Returns a new [`UniqueShape`] with the properties of the [`SharedShape`].
    pub(crate) fn to_unique(&self) -> UniqueShape {
        let table = self.property_table().inner().borrow().clone_count(
            self.property_count(),
            self.inner.attributes.as_deref().unwrap_or_default(),
        );
        UniqueShape::new(self.prototype(), table)
    }

    /// Return location in memory of the [`SharedShape`].
    pub(crate) fn to_addr_usize(&self) -> usize {
        let ptr: *const _ = self.inner.as_ref();
        ptr as usize
    }

    /// Returns `true` if `self` or any live descendant in its forward-transition
    /// tree matches a shape pointer in `targets`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn reaches_any_shape(&self, targets: &[usize]) -> bool {
        if targets.is_empty() {
            return false;
        }
        let mut stack = vec![self.inner.clone()];
        while let Some(inner) = stack.pop() {
            let addr = std::ptr::from_ref(inner.as_ref()) as usize;
            if targets.contains(&addr) {
                return true;
            }
            inner.forward_transitions.live_all_targets(&mut stack);
        }
        false
    }
}

/// Represents a weak reference to [`SharedShape`].
#[derive(Debug, Trace, Finalize, Clone, PartialEq)]
pub(crate) struct WeakSharedShape {
    inner: WeakGc<Inner>,
}

impl WeakSharedShape {
    /// Upgrade returns a [`SharedShape`] pointer for the internal value if the pointer is still live,
    /// or [`None`] if the value was already garbage collected.
    #[inline]
    #[allow(dead_code)] // Used by tests; the hot path uses `is_upgradable` to avoid atomics.
    #[must_use]
    pub(crate) fn upgrade(&self) -> Option<SharedShape> {
        Some(SharedShape {
            inner: self.inner.upgrade()?,
        })
    }

    /// Check if the referenced [`SharedShape`] is still live, without incurring the atomic
    /// ref-count increment of [`upgrade`](Self::upgrade). Hot-path callers (IC fast path)
    /// prefer this.
    #[inline]
    #[must_use]
    pub(crate) fn is_upgradable(&self) -> bool {
        self.inner.is_upgradable()
    }

    #[inline]
    pub(super) fn points_to(&self, shape: &SharedShape) -> bool {
        self.inner.points_to(&shape.inner)
    }
}

impl From<&SharedShape> for WeakSharedShape {
    #[inline]
    fn from(value: &SharedShape) -> Self {
        WeakSharedShape {
            inner: Inner::weak_self(&value.inner),
        }
    }
}
