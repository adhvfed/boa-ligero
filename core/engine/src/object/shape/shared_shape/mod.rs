mod forward_transition;
pub(crate) mod template;

#[cfg(test)]
mod tests;

use std::{cell::OnceCell, hash::Hash, rc::Rc};

use bitflags::bitflags;
use boa_gc::{Finalize, Gc, Trace, WeakGc, empty_trace};

use crate::{
    JsObject,
    object::{IntegrityLevel, JsPrototype},
    property::PropertyKey,
};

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
            inner: unsafe { Gc::new_non_resurrecting(inner) },
        }
    }

    /// Create an ordinary-vtable root [`SharedShape`].
    #[must_use]
    pub(crate) fn root() -> Self {
        Self::root_with_flags(ShapeFlags::ORDINARY_VTABLE)
    }

    /// Create a non-ordinary-vtable root [`SharedShape`] for exotic and callable objects.
    #[must_use]
    pub(crate) fn exotic_root() -> Self {
        Self::root_with_flags(ShapeFlags::empty())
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
            transition_count: 0,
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
        if !self.forward_transitions().has_property_capacity() {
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
