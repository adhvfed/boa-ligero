//! Implements a set type that preserves insertion order.

use crate::{
    Context, JsData, JsResult, JsValue,
    builtins::map::ordered_map::{
        EmptySlots, IterationLocks, MapKey, OrderedCollectionBuildHasher,
    },
};
use boa_gc::{Finalize, Trace, custom_trace};
use indexmap::IndexSet;
use std::{fmt::Debug, rc::Rc};

/// A type wrapping `indexmap::IndexSet`
#[derive(Default, Clone, Finalize, JsData)]
pub struct OrderedSet {
    inner: IndexSet<MapKey, OrderedCollectionBuildHasher>,
    locks: IterationLocks,
    empty: EmptySlots,
}

unsafe impl Trace for OrderedSet {
    custom_trace!(this, mark, {
        for value in this.iter() {
            mark(value);
        }
    });
}

impl Debug for OrderedSet {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        self.inner.fmt(formatter)
    }
}

impl OrderedSet {
    /// Creates a new empty `OrderedSet`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new empty `OrderedSet` with the specified capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: IndexSet::with_capacity_and_hasher(capacity, OrderedCollectionBuildHasher),
            locks: IterationLocks::default(),
            empty: EmptySlots::default(),
        }
    }

    /// Return the number of elements in the set, including empty elements.
    ///
    /// Computes in **O(1)** time.
    #[must_use]
    pub fn full_len(&self) -> usize {
        self.inner.len()
    }

    /// Return the number of elements in the set.
    ///
    /// Computes in **O(1)** time.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len() - self.empty.count()
    }

    /// Returns true if the set contains no elements.
    ///
    /// Computes in **O(1)** time.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Insert a value pair in the set.
    ///
    /// If an equivalent value already exists in the set, returns `false` leaving
    /// original value in the set and without altering its insertion order.
    ///
    /// If no equivalent value existed in the set, returns `true` and inserts
    /// the new value at the end of the set.
    ///
    /// Computes in **O(1)** time (amortized average).
    pub fn add(&mut self, value: JsValue) -> bool {
        self.compact_if_idle();
        self.inner.insert(MapKey::Key(value))
    }

    /// Add `value` without cloning it when already present.
    #[inline]
    pub(crate) fn add_ref(&mut self, value: &JsValue) -> bool {
        self.compact_if_idle();
        if self.inner.contains(value) {
            return false;
        }
        self.inner.insert(MapKey::Key(value.clone()))
    }

    /// Delete the `value` from the set and return true if successful
    ///
    /// Return `false` if `value` is not in set.
    ///
    /// Computes in **O(1)** time (amortized average). Active iterators
    /// keep their slot indices until they release their iteration tokens.
    pub fn delete(&mut self, value: &JsValue) -> bool {
        self.compact_if_idle();
        if self.inner.len() <= EmptySlots::SMALL_COLLECTION && !self.locks.is_active() {
            return self.inner.shift_remove(value);
        }

        let Some(index) = self.inner.get_index_of(value) else {
            return false;
        };
        let _value = self
            .inner
            .replace_index(index, MapKey::Empty(self.empty.count()))
            .expect("each empty slot has a unique marker");
        self.empty.record_removal(index);
        true
    }

    /// Removes all elements in the set, while preserving its capacity.
    pub fn clear(&mut self) {
        if self.locks.is_active() {
            let len = self.inner.len();
            self.inner.clear();
            for i in 0..len {
                self.inner.insert(MapKey::Empty(i));
            }
            self.empty = EmptySlots::after_clear(len);
        } else {
            self.inner.clear();
            self.inner.shrink_to_fit();
            self.empty = EmptySlots::default();
        }
    }

    /// Checks if a given value is present in the set
    ///
    /// Return `true` if `value` is present in set, false otherwise.
    ///
    /// Computes in **O(1)** time (average).
    #[must_use]
    pub fn contains(&self, value: &JsValue) -> bool {
        self.inner.contains(value)
    }

    /// Get a key-value pair by index
    /// Valid indices are 0 <= `index` < `self.full_len()`.
    /// Computes in O(1) time.
    #[must_use]
    pub fn get_index(&self, index: usize) -> Option<&JsValue> {
        if let MapKey::Key(value) = self.inner.get_index(index)? {
            Some(value)
        } else {
            None
        }
    }

    pub(crate) fn next_entry(
        &mut self,
        from: usize,
        context: Option<&mut Context>,
    ) -> JsResult<Option<(usize, &JsValue)>> {
        self.empty.next_live_entry(
            from,
            self.inner.len(),
            |index| {
                if let MapKey::Key(value) = self.inner.get_index(index)? {
                    Some(value)
                } else {
                    None
                }
            },
            context,
        )
    }

    /// Return an iterator over the values of the set, in their order
    pub fn iter(&self) -> impl Iterator<Item = &JsValue> {
        self.inner
            .iter()
            .skip(self.empty.first_candidate())
            .filter_map(|v| {
                if let MapKey::Key(v) = v {
                    Some(v)
                } else {
                    None
                }
            })
    }

    /// Prevents entries from moving until the returned token is dropped.
    pub(crate) fn lock(&mut self, context: Option<&mut Context>) -> JsResult<Rc<()>> {
        if let Some(context) = context {
            self.charge_compaction(context)?;
        }
        self.compact_if_idle();
        Ok(self.locks.acquire())
    }

    pub(crate) fn will_compact(&self) -> bool {
        self.empty.should_compact(self.inner.len(), &self.locks)
    }

    pub(crate) fn charge_compaction(&self, context: &mut Context) -> JsResult<()> {
        if context.requires_execution_checkpoints() && self.will_compact() {
            context.charge_native_instructions(self.inner.len() as u64)?;
        }
        Ok(())
    }

    pub(crate) fn copy_data(&self, context: &mut Context) -> JsResult<Self> {
        context.charge_native_instructions(self.full_len() as u64)?;
        Ok(self.clone())
    }

    pub(crate) fn compact_if_idle(&mut self) {
        if self.will_compact() {
            self.inner.retain(|k| matches!(k, MapKey::Key(_)));
            self.empty = EmptySlots::default();
            if self.inner.capacity()
                > self
                    .inner
                    .len()
                    .saturating_mul(4)
                    .max(EmptySlots::SMALL_COLLECTION)
            {
                self.inner.shrink_to_fit();
            }
        }
    }
}
