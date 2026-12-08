use std::{
    cell::{Cell, OnceCell, RefCell},
    fmt::Debug,
    rc::Rc,
};

use boa_gc::{Finalize, Gc, GcRefCell, Trace, WeakGc};

use crate::{object::IntegrityLevel, property::PropertyKey};

use super::{
    ChangeTransition, ChangeTransitionAction, JsPrototype, Shape, Slot,
    chain::{ChainCell, Watchers},
    property_table::PropertyTableInner,
    shared_shape::TransitionKey,
};

/// The internal representation of [`UniqueShape`].
#[derive(Default, Debug, Trace, Finalize)]
// SAFETY: `Inner` does not implement `Drop`.
#[boa_gc(unsafe_no_drop)]
struct Inner {
    /// The property table that maps a [`PropertyKey`] to a slot in the objects storage.
    //
    // SAFETY: This is safe because nothing in this field needs tracing.
    #[unsafe_ignore_trace]
    property_table: RefCell<PropertyTableInner>,

    /// The prototype of the shape.
    prototype: GcRefCell<JsPrototype>,

    /// Revision for guards that depend on the absence of a named property.
    #[unsafe_ignore_trace]
    layout_version: Cell<u64>,

    /// The cells of the prototype chains that this layout is part of.
    //
    // SAFETY: `Watchers` holds no garbage collected values.
    #[unsafe_ignore_trace]
    watchers: RefCell<Option<Box<Watchers>>>,

    /// Cached weak handle to this shape so inline caches share one ephemeron per live shape.
    weak_self: OnceCell<WeakGc<Inner>>,
}

/// Represents a [`Shape`] that is not shared with any other object.
///
/// This is useful for objects that are inherently unique like,
/// the builtin object.
///
/// Cloning this does a shallow clone.
#[derive(Debug, Clone, Trace, Finalize)]
// SAFETY: `UniqueShape` does not implement `Drop`.
#[boa_gc(unsafe_no_drop)]
#[repr(transparent)]
pub(crate) struct UniqueShape {
    inner: Gc<Inner>,
}

impl Default for UniqueShape {
    fn default() -> Self {
        Self {
            // SAFETY: `Inner` contains only `GcRefCell`/`JsPrototype`/non-GC fields with no custom `Finalize`.
            inner: unsafe { Gc::new_non_resurrecting(Inner::default()) },
        }
    }
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl UniqueShape {
    pub(super) const JIT_VALUE_OFFSET: usize = boa_gc::GcBox::<Inner>::VALUE_OFFSET;

    pub(super) fn jit_layout_version_ptr(&self) -> *const u64 {
        self.inner.layout_version.as_ptr()
    }
}

impl UniqueShape {
    /// Marks this shape's inner GC box without checking mark-stack capacity.
    ///
    /// # Safety
    ///
    /// Caller must ensure `cursor` has capacity for at least 1 entry.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn trace_unchecked(&self, cursor: &mut boa_gc::MarkCursor<'_>) {
        // SAFETY: Forwarded to caller's contract.
        unsafe { cursor.enqueue_gc_unchecked(&self.inner) };
    }

    #[cfg(not(feature = "trace"))]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn finalize_with_cascade_cursor(&self, cursor: &mut boa_gc::CascadeCursor<'_>) {
        cursor.finalize_gc(&self.inner);
    }

    /// Create a new [`UniqueShape`].
    pub(crate) fn new(prototype: JsPrototype, property_table: PropertyTableInner) -> Self {
        Self {
            // SAFETY: `Inner` contains only `GcRefCell`/`JsPrototype`/`OnceCell<WeakGc>`/non-GC fields
            // with no custom `Finalize`.
            inner: unsafe {
                Gc::new_non_resurrecting(Inner {
                    property_table: RefCell::new(property_table),
                    prototype: GcRefCell::new(prototype),
                    layout_version: Cell::new(0),
                    watchers: RefCell::default(),
                    weak_self: OnceCell::new(),
                })
            },
        }
    }

    pub(crate) fn override_internal(
        &self,
        property_table: PropertyTableInner,
        prototype: JsPrototype,
    ) {
        *self.inner.property_table.borrow_mut() = property_table;
        *self.inner.prototype.borrow_mut() = prototype;
        self.bump_layout_version();
        self.changed();
    }

    /// Clear the cells of every prototype chain that this layout is part of. Each method that
    /// changes the layout, or replaces it with a new one, calls this.
    #[inline]
    fn changed(&self) {
        // The cells are cleared when the watchers are dropped, after the borrow ends.
        let watchers = self.inner.watchers.borrow_mut().take();
        drop(watchers);
    }

    /// Clear the cells of a chain that this layout is part of, when it changes.
    pub(super) fn watch(&self, cell: &Rc<ChainCell>) {
        self.inner
            .watchers
            .borrow_mut()
            .get_or_insert_with(Box::default)
            .watch(cell);
    }

    /// The valid cell of the chain that starts at the object with this layout.
    pub(super) fn chain_cell(&self) -> Option<Rc<ChainCell>> {
        self.inner.watchers.borrow().as_ref()?.own()
    }

    pub(super) fn set_chain_cell(&self, cell: Rc<ChainCell>) {
        self.inner
            .watchers
            .borrow_mut()
            .get_or_insert_with(Box::default)
            .set_own(cell);
    }

    fn bump_layout_version(&self) {
        self.inner.layout_version.set(
            self.layout_version()
                .checked_add(1)
                .expect("unique shape layout version overflow"),
        );
    }

    #[inline]
    pub(super) fn layout_version(&self) -> u64 {
        self.inner.layout_version.get()
    }

    /// Get the prototype of the [`UniqueShape`].
    pub(crate) fn prototype(&self) -> JsPrototype {
        self.inner.prototype.borrow().clone()
    }

    #[inline]
    pub(super) fn with_prototype<R>(&self, f: impl FnOnce(&JsPrototype) -> R) -> R {
        f(&self.inner.prototype.borrow())
    }

    /// Get the property table of the [`UniqueShape`].
    fn property_table(&self) -> &RefCell<PropertyTableInner> {
        &self.inner.property_table
    }

    /// Inserts a new property into the [`UniqueShape`].
    pub(super) fn insert_property_transition(&self, key: TransitionKey) {
        let mut property_table = self.property_table().borrow_mut();
        property_table.insert(key.property_key, key.attributes);
        self.bump_layout_version();
        drop(property_table);
        self.changed();
    }

    /// Remove a property from the [`UniqueShape`].
    ///
    /// This will cause the current shape to be invalidated, and a new [`UniqueShape`] will be returned.
    pub(crate) fn remove_property_transition(&self, key: &PropertyKey) -> Self {
        let mut property_table = self.property_table().borrow_mut();
        let Some((index, _attributes)) = property_table.map.remove(key) else {
            return self.clone();
        };
        self.changed();

        let index = index as usize;

        // shift elements
        property_table.keys.remove(index);

        // The property that was deleted was not the last property added.
        // Therefore we need to create a new unique shape,
        // to invalidate any pointers to this shape i.e inline caches.
        let mut property_table = std::mem::take(&mut *property_table);

        // If it is not the last property that was deleted,
        // then update all the property slots that are after it.
        if index != property_table.keys.len() {
            // Get the previous value before the value at index,
            //
            // NOTE: calling wrapping_sub when usize index is 0 will wrap into usize::MAX
            //       which will return None, avoiding unneeded checks.
            let mut previous_slot = property_table.keys.get(index.wrapping_sub(1)).map(|x| x.1);

            // Update all slot positions
            for (index, (key, slot)) in property_table.keys.iter_mut().enumerate().skip(index) {
                *slot = Slot::from_previous(previous_slot, slot.attributes);

                let Some((map_index, map_slot)) = property_table.map.get_mut(key) else {
                    unreachable!("There should already be a property")
                };
                *map_index = index as u32;
                *map_slot = *slot;

                previous_slot = Some(*slot);
            }
        }

        let prototype = self.inner.prototype.borrow_mut().take();
        Self::new(prototype, property_table)
    }

    /// Does a property lookup on the [`UniqueShape`] returning the [`Slot`] where it's
    /// located or [`None`] otherwise.
    pub(crate) fn lookup(&self, key: &PropertyKey) -> Option<Slot> {
        let property_table = self.property_table().borrow();
        if let Some((_, slot)) = property_table.map.get(key) {
            return Some(*slot);
        }

        None
    }

    /// Change the attributes of a property from the [`UniqueShape`].
    ///
    /// This will cause the current shape to be invalidated, and a new [`UniqueShape`] will be returned.
    ///
    /// NOTE: This assumes that the property had already been inserted.
    pub(crate) fn change_attributes_transition(
        &self,
        key: &TransitionKey,
    ) -> ChangeTransition<Shape> {
        self.changed();
        let mut property_table = self.property_table().borrow_mut();
        let Some((index, slot)) = property_table.map.get_mut(&key.property_key) else {
            unreachable!("Attribute change can only happen on existing property")
        };

        let index = *index as usize;

        // If property does not change type (same storage width), there is no need
        // to shift slots — but we must STILL hand back a fresh shape with a new
        // heap address so that any inline cache keyed on the old shape pointer
        // misses and re-reads the changed attributes. Returning `self.clone()`
        // here (same address) let a write IC keep treating a property as writable
        // after `Object.defineProperty(obj, k, { writable: false })`, allowing a
        // write that must throw (strict) / no-op (sloppy) to silently succeed.
        if slot.attributes.width_match(key.attributes) {
            slot.attributes = key.attributes;
            property_table.keys[index].1.attributes = key.attributes;
            // Move the table into a brand-new unique shape (fresh Gc allocation),
            // mirroring `change_prototype_transition` / the type-changing branch.
            let property_table = std::mem::take(&mut *property_table);
            let prototype = self.inner.prototype.borrow_mut().take();
            let shape = Self::new(prototype, property_table);
            return ChangeTransition {
                shape: shape.into(),
                action: ChangeTransitionAction::Nothing,
            };
        }
        slot.attributes = key.attributes;

        let mut previous_slot = *slot;

        property_table.keys[index].1.attributes = key.attributes;

        let action = if key.attributes.is_accessor_descriptor() {
            // Data --> Accessor
            ChangeTransitionAction::Insert
        } else {
            // Accessor --> Data
            ChangeTransitionAction::Remove
        };

        // The property that was deleted was not the last property added.
        // Therefore we need to create a new unique shape,
        // to invalidate any pointers to this shape i.e inline caches.
        let mut property_table = std::mem::take(&mut *property_table);

        // Update all slot positions, after the target property.
        //
        // Example: Change 2nd one from accessor to data
        //
        // | Idx: 0, DATA  | Idx: 1, ACCESSOR | Idx: 3, DATA |
        //                         \----- target
        //
        // Change attributes of target (given trough arguments).
        //
        // | Idx: 0, DATA  | Idx: 1, DATA | Idx: 3, DATA |
        //                         \----- target
        //
        // The target becomes the previous pointer and next is target_index + 1,
        // continue until we reach the end.
        //
        // | Idx: 0, DATA  | Idx: 1, DATA | Idx: 3, DATA |
        //           previous ----/               \-------- next
        //
        // When next is out of range we quit, everything has been set.
        //
        // | Idx: 0, DATA  | Idx: 1, DATA | Idx: 2, DATA |    EMPTY   |
        //                          previous ----/              \-------- next
        //
        let next = index + 1;
        for (key, slot) in property_table.keys.iter_mut().skip(next) {
            *slot = Slot::from_previous(Some(previous_slot), slot.attributes);

            let Some((_, map_slot)) = property_table.map.get_mut(key) else {
                unreachable!("There should already be a property")
            };
            *map_slot = *slot;

            previous_slot = *slot;
        }

        let prototype = self.inner.prototype.borrow_mut().take();
        let shape = Self::new(prototype, property_table);

        ChangeTransition {
            shape: shape.into(),
            action,
        }
    }

    /// Make every property non-configurable, and for `Object.freeze` every data property also
    /// non-writable.
    ///
    /// This will cause the current shape to be invalidated, and a new [`UniqueShape`] will be returned.
    pub(crate) fn integrity_transition(&self, level: IntegrityLevel) -> Self {
        self.changed();
        let mut property_table = std::mem::take(&mut *self.property_table().borrow_mut());
        for (_, slot) in &mut property_table.keys {
            slot.attributes = slot.attributes.with_integrity(level);
        }
        for (_, slot) in property_table.map.values_mut() {
            slot.attributes = slot.attributes.with_integrity(level);
        }
        let prototype = self.inner.prototype.borrow_mut().take();
        Self::new(prototype, property_table)
    }

    /// Change the prototype of the [`UniqueShape`].
    ///
    /// This will cause the current shape to be invalidated, and a new [`UniqueShape`] will be returned.
    pub(crate) fn change_prototype_transition(&self, prototype: JsPrototype) -> Self {
        self.changed();
        let mut property_table = self.inner.property_table.borrow_mut();

        // We need to create a new unique shape,
        // to invalidate any pointers to this shape i.e inline caches.
        let property_table = std::mem::take(&mut *property_table);
        Self::new(prototype, property_table)
    }

    /// Gets all keys first strings then symbols in creation order.
    pub(crate) fn keys(&self) -> Vec<PropertyKey> {
        self.property_table().borrow().keys()
    }

    /// Return location in memory of the [`UniqueShape`].
    pub(crate) fn to_addr_usize(&self) -> usize {
        let ptr: *const _ = self.inner.as_ref();
        ptr as usize
    }
}

/// Represents a weak reference to [`UniqueShape`].
#[derive(Debug, Clone, Trace, Finalize, PartialEq)]
pub(crate) struct WeakUniqueShape {
    inner: WeakGc<Inner>,
}

impl WeakUniqueShape {
    /// Upgrade returns a [`UniqueShape`] pointer for the internal value if the pointer is still live,
    /// or [`None`] if the value was already garbage collected.
    #[inline]
    #[allow(dead_code)] // Used by tests; the hot path uses `is_upgradable` to avoid atomics.
    #[must_use]
    pub(crate) fn upgrade(&self) -> Option<UniqueShape> {
        Some(UniqueShape {
            inner: self.inner.upgrade()?,
        })
    }

    /// Liveness check that avoids the atomic ref-count traffic of `upgrade()`. Used on the
    /// IC fast path.
    #[inline]
    #[must_use]
    pub(crate) fn is_upgradable(&self) -> bool {
        self.inner.is_upgradable()
    }

    #[inline]
    pub(super) fn points_to(&self, shape: &UniqueShape) -> bool {
        self.inner.points_to(&shape.inner)
    }
}

impl From<&UniqueShape> for WeakUniqueShape {
    #[inline]
    fn from(value: &UniqueShape) -> Self {
        if let Some(weak) = value.inner.weak_self.get() {
            return WeakUniqueShape {
                inner: weak.clone(),
            };
        }
        let weak = WeakGc::new(&value.inner);
        drop(value.inner.weak_self.set(weak.clone()));
        WeakUniqueShape { inner: weak }
    }
}
