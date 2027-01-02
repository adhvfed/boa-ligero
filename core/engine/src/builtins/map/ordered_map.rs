//! Implements a map type that preserves insertion order.

use crate::{Context, JsData, JsResult, JsValue, vm::NATIVE_WORK_CHUNK};
use boa_gc::{Finalize, Trace, custom_trace};
use indexmap::{Equivalent, IndexMap};
use rustc_hash::FxHasher;
use std::{
    fmt::Debug,
    hash::{BuildHasher, Hash, Hasher},
    rc::Rc,
};

/// Fast non-cryptographic hasher with a SplitMix64/Murmur3 finalizer avalanche.
///
/// Plain `FxHasher` lacks right-shift mixing, so `f64::to_bits()` values for
/// small integers (`0..255`, which have 44 trailing zero bits) collide heavily
/// in `SwissTable`'s low bucket bits. Adding a 2-instruction finalizer in
/// `finish()` distributes entropy uniformly across both low bucket bits and
/// high `h2` control-byte bits while remaining ~10x faster than `SipHash`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OrderedCollectionBuildHasher;

pub(crate) struct OrderedCollectionHasher(FxHasher);

impl BuildHasher for OrderedCollectionBuildHasher {
    type Hasher = OrderedCollectionHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        OrderedCollectionHasher(FxHasher::default())
    }
}

impl Hasher for OrderedCollectionHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0.finish();
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^ (h >> 33)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0.write(bytes);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0.write_u8(i);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.0.write_u16(i);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0.write_u32(i);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0.write_u64(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0.write_usize(i);
    }
}

/// A collection owns one reference and each active iterator owns another.
/// Releasing an iterator's reference needs no borrow of the collection.
#[derive(Debug, Default)]
pub(crate) struct IterationLocks(Option<Rc<()>>);

impl Clone for IterationLocks {
    fn clone(&self) -> Self {
        // A copy of the entries has its own iterator positions.
        Self::default()
    }
}

impl IterationLocks {
    pub(crate) fn acquire(&mut self) -> Rc<()> {
        self.0.get_or_insert_with(|| Rc::new(())).clone()
    }

    pub(crate) fn is_active(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|token| Rc::strong_count(token) > 1)
    }
}

/// Tracks empty slots and a lower bound on the first occupied index.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EmptySlots {
    count: usize,
    first_candidate: usize,
}

impl EmptySlots {
    // Tiny unlocked collections can shift a few entries instead of retaining
    // empty slots or adding another key to the hash table.
    pub(crate) const SMALL_COLLECTION: usize = 32;

    pub(crate) const fn count(self) -> usize {
        self.count
    }

    pub(crate) const fn first_candidate(self) -> usize {
        self.first_candidate
    }

    pub(crate) fn after_clear(previous_len: usize) -> Self {
        Self {
            count: previous_len,
            first_candidate: previous_len,
        }
    }

    pub(crate) fn record_removal(&mut self, index: usize) {
        self.count += 1;
        if index == self.first_candidate {
            self.first_candidate += 1;
        }
    }

    pub(crate) fn should_compact(self, len: usize, locks: &IterationLocks) -> bool {
        self.count != 0
            && (len <= Self::SMALL_COLLECTION || self.count >= len - self.count)
            && !locks.is_active()
    }

    /// Finds the next occupied index without changing the caller's cursor. A
    /// scan from the front can cache the skipped prefix for later iterators.
    pub(crate) fn next_live_entry<T>(
        &mut self,
        from: usize,
        len: usize,
        mut get: impl FnMut(usize) -> Option<T>,
        mut context: Option<&mut Context>,
    ) -> JsResult<Option<(usize, T)>> {
        let mut index = from.max(self.first_candidate);
        if let Some(entry) = get(index) {
            return Ok(Some((index, entry)));
        }
        let from_front = index == self.first_candidate;
        let chunk_len = if context
            .as_deref()
            .is_some_and(Context::requires_execution_checkpoints)
        {
            NATIVE_WORK_CHUNK / 8
        } else {
            len
        };
        while index < len {
            let end = index + chunk_len.min(len - index);
            let found = (index..end).find_map(|slot| get(slot).map(|entry| (slot, entry)));
            let next = found.as_ref().map_or(end, |(slot, _)| *slot);
            if next != index
                && let Some(context) = context.as_deref_mut()
            {
                context.charge_native_work((next - index) as u64)?;
            }
            if from_front {
                self.first_candidate = next;
            }
            if found.is_some() {
                return Ok(found);
            }
            index = end;
        }
        Ok(None)
    }
}

#[derive(PartialEq, Eq, Clone, Debug)]
pub(crate) enum MapKey {
    Key(JsValue),
    Empty(usize), // Necessary to ensure empty keys are still unique.
}

// This ensures that a MapKey::Key(value) hashes to the same as value. The derived PartialEq implementation still holds.
impl Hash for MapKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Key(v) => v.hash(state),
            Self::Empty(e) => e.hash(state),
        }
    }
}

impl Equivalent<MapKey> for JsValue {
    fn equivalent(&self, key: &MapKey) -> bool {
        match key {
            MapKey::Key(v) => v == self,
            MapKey::Empty(_) => false,
        }
    }
}

/// A structure wrapping `indexmap::IndexMap`.
#[derive(Clone, Finalize, JsData)]
pub struct OrderedMap<V> {
    map: IndexMap<MapKey, Option<V>, OrderedCollectionBuildHasher>,
    locks: IterationLocks,
    empty: EmptySlots,
}

unsafe impl<V: Trace> Trace for OrderedMap<V> {
    custom_trace!(this, mark, {
        for (key, value) in this.iter() {
            mark(key);
            mark(value);
        }
    });
}

impl<V: Debug> Debug for OrderedMap<V> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        self.map.fmt(formatter)
    }
}

impl<V> Default for OrderedMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> OrderedMap<V> {
    /// Creates a new empty `OrderedMap`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            map: IndexMap::with_hasher(OrderedCollectionBuildHasher),
            locks: IterationLocks::default(),
            empty: EmptySlots::default(),
        }
    }

    /// Creates a new empty `OrderedMap` with the specified capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            map: IndexMap::with_capacity_and_hasher(capacity, OrderedCollectionBuildHasher),
            locks: IterationLocks::default(),
            empty: EmptySlots::default(),
        }
    }

    /// Return the number of key-value pairs in the map, including empty values.
    ///
    /// Computes in **O(1)** time.
    #[must_use]
    pub fn full_len(&self) -> usize {
        self.map.len()
    }

    /// Gets the number of key-value pairs in the map, not including empty values.
    ///
    /// Computes in **O(1)** time.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len() - self.empty.count()
    }

    /// Returns true if the map contains no elements.
    ///
    /// Computes in **O(1)** time.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Insert a key-value pair in the map.
    ///
    /// If an equivalent key already exists in the map: the key remains and
    /// retains in its place in the order, its corresponding value is updated
    /// with `value` and the older value is returned inside `Some(_)`.
    ///
    /// If no equivalent key existed in the map: the new key-value pair is
    /// inserted, last in order, and `None` is returned.
    ///
    /// Computes in **O(1)** time (amortized average).
    pub fn insert(&mut self, key: JsValue, value: V) -> Option<V> {
        self.compact_if_idle();
        self.map.insert(MapKey::Key(key), Some(value)).flatten()
    }

    /// Update an existing entry in place without cloning `key`, or insert a new
    /// entry cloning `key` only on miss.
    #[inline]
    pub(crate) fn insert_or_update(&mut self, key: &JsValue, value: V) {
        self.compact_if_idle();
        if let Some(slot) = self.map.get_mut(key) {
            *slot = Some(value);
        } else {
            self.map.insert(MapKey::Key(key.clone()), Some(value));
        }
    }

    /// Remove the key-value pair equivalent to `key` and return
    /// its value.
    ///
    /// Return `None` if `key` is not in map.
    ///
    /// Computes in **O(1)** time (amortized average). Active iterators
    /// keep their slot indices until they release their iteration tokens.
    pub fn remove(&mut self, key: &JsValue) -> Option<V> {
        self.compact_if_idle();
        if self.map.len() <= EmptySlots::SMALL_COLLECTION && !self.locks.is_active() {
            return self.map.shift_remove(key).flatten();
        }

        let index = self.map.get_index_of(key)?;
        let _key = self
            .map
            .replace_index(index, MapKey::Empty(self.empty.count()))
            .expect("each empty slot has a unique marker");
        let removed = self.map[index].take();
        self.empty.record_removal(index);
        removed
    }

    /// Removes all elements from the map and resets the counter of
    /// empty entries.
    pub fn clear(&mut self) {
        if self.locks.is_active() {
            let len = self.map.len();
            self.map.clear();
            for i in 0..len {
                self.map.insert(MapKey::Empty(i), None);
            }
            self.empty = EmptySlots::after_clear(len);
        } else {
            self.map.clear();
            self.map.shrink_to_fit();
            self.empty = EmptySlots::default();
        }
    }

    /// Return a reference to the value stored for `key`, if it is present,
    /// else `None`.
    ///
    /// Computes in **O(1)** time (average).
    pub fn get(&self, key: &JsValue) -> Option<&V> {
        self.map.get(key).and_then(Option::as_ref)
    }

    /// Get a key-value pair by index.
    ///
    /// Valid indices are `0 <= index < self.full_len()`.
    ///
    /// Computes in O(1) time.
    #[must_use]
    pub fn get_index(&self, index: usize) -> Option<(&JsValue, &V)> {
        if let (MapKey::Key(key), Some(value)) = self.map.get_index(index)? {
            Some((key, value))
        } else {
            None
        }
    }

    pub(crate) fn next_entry(
        &mut self,
        from: usize,
        context: Option<&mut Context>,
    ) -> JsResult<Option<(usize, (&JsValue, &V))>> {
        self.empty.next_live_entry(
            from,
            self.map.len(),
            |index| {
                if let (MapKey::Key(key), Some(value)) = self.map.get_index(index)? {
                    Some((key, value))
                } else {
                    None
                }
            },
            context,
        )
    }

    /// Return an iterator over the key-value pairs of the map, in their order
    pub fn iter(&self) -> impl Iterator<Item = (&JsValue, &V)> {
        self.map
            .iter()
            .skip(self.empty.first_candidate())
            .filter_map(|o| {
                if let (MapKey::Key(key), Some(value)) = o {
                    Some((key, value))
                } else {
                    None
                }
            })
    }

    /// Return `true` if an equivalent to `key` exists in the map.
    ///
    /// Computes in **O(1)** time (average).
    #[must_use]
    pub fn contains_key(&self, key: &JsValue) -> bool {
        self.map.contains_key(key)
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
        self.empty.should_compact(self.map.len(), &self.locks)
    }

    pub(crate) fn charge_compaction(&self, context: &mut Context) -> JsResult<()> {
        if context.requires_execution_checkpoints() && self.will_compact() {
            context.charge_native_instructions(self.map.len() as u64)?;
        }
        Ok(())
    }

    fn compact_if_idle(&mut self) {
        if self.will_compact() {
            self.map.retain(|k, _| matches!(k, MapKey::Key(_)));
            self.empty = EmptySlots::default();
            if self.map.capacity()
                > self
                    .map
                    .len()
                    .saturating_mul(4)
                    .max(EmptySlots::SMALL_COLLECTION)
            {
                self.map.shrink_to_fit();
            }
        }
    }
}
