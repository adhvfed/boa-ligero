//! Contiguous storage for indexed properties with absent indices.

use super::{DenseI32Vec, IndexedProperties};
use crate::{Context, JsResult, JsValue, vm::NATIVE_WORK_CHUNK};
use boa_gc::{Finalize, Trace};
use rustc_hash::{FxBuildHasher, FxHashMap};

/// The most consecutive absent indices one insertion can create. Storage up
/// to this length can have any number of absent indices.
const MAX_GAP: usize = 1024;

/// Longer storage keeps at least one present element in this many indices.
const MIN_DENSITY: usize = 8;

const WORD_BITS: usize = u64::BITS as usize;

/// Dense elements with a bitmap of the indices that hold a property.
///
/// Every property is writable, enumerable and configurable, and the last
/// index is always present.
#[derive(Debug, Trace, Finalize)]
pub struct HoleyElements {
    /// `DenseI32`, `DenseF64` or `DenseElement` storage. Absent indices hold
    /// an arbitrary primitive.
    elements: IndexedProperties,
    present: Vec<u64>,
    holes: usize,
}

impl HoleyElements {
    /// A range within a sparse array can be compact even when the source
    /// cannot. Keep dense windows on the same path as other dense arrays.
    pub(super) fn from_sliced_sparse(
        values: FxHashMap<u32, JsValue>,
        len: usize,
        context: &mut Context,
    ) -> JsResult<IndexedProperties> {
        let count = values.len();
        if count.saturating_mul(MIN_DENSITY) < len {
            return Ok(IndexedProperties::sparse_element(values));
        }

        context.charge_native_work((len as u64).saturating_mul(16))?;
        let metered = context.requires_execution_checkpoints();
        let mut elements = IndexedProperties::dense_i32(DenseI32Vec::with_capacity(len));
        let holes = len - count;
        let mut present = if holes == 0 {
            Vec::new()
        } else {
            vec![0; len.div_ceil(WORD_BITS)]
        };
        let zero = JsValue::new(0);
        for index in 0..len {
            if metered && index != 0 && index % (NATIVE_WORK_CHUNK / 16) == 0 {
                context.check_deadline_and_interrupt()?;
            }
            let value = values.get(&(index as u32));
            if value.is_some() && holes != 0 {
                present[index / WORD_BITS] |= 1 << (index % WORD_BITS);
            }
            let pushed = elements.push_dense(value.unwrap_or(&zero), None);
            debug_assert!(pushed.is_some(), "new storage remains dense");
        }
        if holes == 0 {
            return Ok(elements);
        }
        Ok(IndexedProperties::holey_element(Self {
            elements,
            present,
            holes,
        }))
    }

    /// Whether `key` can extend contiguous storage with `count` properties.
    pub(super) fn can_extend(len: usize, count: usize, key: u32) -> bool {
        let key = key as usize;
        key < len || (key - len < MAX_GAP && is_dense_enough(key + 1, count + 1))
    }

    /// Track the indices of dense storage, all of which are present.
    pub(super) fn from_dense(mut elements: IndexedProperties) -> Self {
        // `HoleyElements` stores counted `JsObject` edges; restore refcounts if detaching from a
        // heap-owned `GcBox`.
        elements.detach_from_gc_box();
        let len = elements.dense_len().expect("dense storage");
        let mut present = vec![u64::MAX; len.div_ceil(WORD_BITS)];
        if !len.is_multiple_of(WORD_BITS) {
            *present.last_mut().expect("partial word") = (1 << (len % WORD_BITS)) - 1;
        }
        Self {
            elements,
            present,
            holes: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.elements.dense_len().expect("dense storage")
    }

    /// The number of present properties.
    pub(super) fn count(&self) -> usize {
        self.len() - self.holes
    }

    pub(super) fn is_full(&self) -> bool {
        self.holes == 0
    }

    pub(super) fn is_dense_enough(&self) -> bool {
        is_dense_enough(self.len(), self.count())
    }

    /// Take the elements of storage without absent indices.
    pub(super) fn take_dense(&mut self) -> IndexedProperties {
        debug_assert!(self.is_full());
        std::mem::take(&mut self.elements)
    }

    #[inline]
    pub(super) fn contains(&self, key: u32) -> bool {
        let key = key as usize;
        self.present
            .get(key / WORD_BITS)
            .is_some_and(|word| word & (1 << (key % WORD_BITS)) != 0)
    }

    #[inline]
    pub(super) fn get(&self, key: u32) -> Option<JsValue> {
        if !self.contains(key) {
            return None;
        }
        self.elements.dense_value(key)
    }

    /// Replace a present property. An absent one leaves the storage as it is.
    #[inline]
    pub(super) fn replace(&mut self, key: u32, value: &JsValue) -> bool {
        self.contains(key) && self.elements.replace_dense(key, value, None)
    }

    /// Insert a property that `can_extend` accepts, and return whether it
    /// replaced another one.
    pub(super) fn insert(&mut self, key: u32, value: &JsValue) -> bool {
        let index = key as usize;
        let len = self.len();
        let replaced = self.contains(key);
        if index >= len {
            self.elements.fill_dense(index);
            self.present.resize(index / WORD_BITS + 1, 0);
            self.holes += index - len;
        } else if !replaced {
            self.holes -= 1;
        }
        self.present[index / WORD_BITS] |= 1 << (index % WORD_BITS);
        self.elements
            .insert_dense(key, value, None)
            .expect("contiguous storage");
        replaced
    }

    pub(super) fn remove(&mut self, key: u32) -> bool {
        if !self.contains(key) {
            return false;
        }
        let index = key as usize;
        self.present[index / WORD_BITS] &= !(1 << (index % WORD_BITS));
        self.elements.replace_dense(key, &JsValue::new(0), None);
        self.holes += 1;
        self.trim_trailing_holes();
        true
    }

    /// Clear the removed bits in bulk, counting only the discarded words.
    pub(super) fn truncate(&mut self, len: usize) {
        if len >= self.len() {
            return;
        }
        for word in self.present.drain(len.div_ceil(WORD_BITS)..) {
            self.holes += word.count_ones() as usize;
        }
        let kept = len % WORD_BITS;
        if kept != 0 {
            let last = self.present.last_mut().expect("partial word");
            self.holes += (*last >> kept).count_ones() as usize;
            *last &= (1 << kept) - 1;
        }
        self.trim_trailing_holes();
    }

    fn trim_trailing_holes(&mut self) {
        let len = self
            .present
            .iter()
            .rposition(|word| *word != 0)
            .map_or(0, |word| {
                (word + 1) * WORD_BITS - self.present[word].leading_zeros() as usize
            });
        self.holes -= self.len() - len;
        self.elements.as_mut().truncate_dense(len);
        self.present.truncate(len.div_ceil(WORD_BITS));
    }

    pub(super) fn entries(&self) -> HoleyIter<'_> {
        HoleyIter {
            elements: self,
            next: 0,
            remaining: self.count(),
        }
    }

    pub(super) fn slice_data(
        &self,
        start: usize,
        end: usize,
        context: &mut Context,
    ) -> JsResult<IndexedProperties> {
        let end = end.min(self.len());
        if start >= end {
            return Ok(IndexedProperties::default());
        }

        let len = end - start;
        let words = len.div_ceil(WORD_BITS);
        let first_word = start / WORD_BITS;
        let shift = start % WORD_BITS;
        let metered = context.requires_execution_checkpoints();
        let check_interval = NATIVE_WORK_CHUNK / 64;
        context.charge_native_work((words as u64).saturating_mul(24))?;
        let mut present = Vec::with_capacity(words);
        let mut last_word = None;
        let mut count = 0;
        let tail = len % WORD_BITS;
        for i in 0..words {
            if metered && i != 0 && i % check_interval == 0 {
                context.check_deadline_and_interrupt()?;
            }
            let source = first_word + i;
            let mut word = self.present[source] >> shift;
            if shift != 0 {
                word |= self.present.get(source + 1).copied().unwrap_or(0) << (WORD_BITS - shift);
            }
            if i + 1 == words && tail != 0 {
                word &= (1 << tail) - 1;
            }
            if word != 0 {
                last_word = Some(i);
                count += word.count_ones() as usize;
            }
            present.push(word);
        }

        // The array keeps the requested length, but this storage ends at the
        // last present index, even when the requested range has trailing holes.
        let Some(last_word) = last_word else {
            return Ok(IndexedProperties::default());
        };
        present.truncate(last_word + 1);
        let len = (last_word + 1) * WORD_BITS - present[last_word].leading_zeros() as usize;
        if !is_dense_enough(len, count) {
            context.charge_native_work((count as u64).saturating_mul(16))?;
            let mut sparse = FxHashMap::with_capacity_and_hasher(count, FxBuildHasher);
            for (i, mut word) in present.into_iter().enumerate() {
                if metered && i != 0 && i % check_interval == 0 {
                    context.check_deadline_and_interrupt()?;
                }
                while word != 0 {
                    let index = i * WORD_BITS + word.trailing_zeros() as usize;
                    let value = self
                        .elements
                        .dense_value((start + index) as u32)
                        .expect("present bitmap entry has a value");
                    sparse.insert(index as u32, value);
                    word &= word - 1;
                }
            }
            return Ok(IndexedProperties::sparse_element(sparse));
        }

        let elements = self.elements.slice_dense(start, start + len, context)?;
        let holes = len - count;
        if holes == 0 {
            return Ok(elements);
        }
        Ok(IndexedProperties::holey_element(Self {
            elements,
            present,
            holes,
        }))
    }
}

fn is_dense_enough(len: usize, count: usize) -> bool {
    len <= MAX_GAP || count.saturating_mul(MIN_DENSITY) >= len
}

/// An iterator over the present elements of holey storage, in index order.
#[derive(Debug, Clone)]
pub struct HoleyIter<'a> {
    elements: &'a HoleyElements,
    next: u32,
    remaining: usize,
}

impl HoleyIter<'_> {
    pub(super) fn next_key(&mut self) -> Option<u32> {
        self.remaining = self.remaining.checked_sub(1)?;
        while !self.elements.contains(self.next) {
            self.next += 1;
        }
        let key = self.next;
        self.next += 1;
        Some(key)
    }

    pub(super) const fn remaining(&self) -> usize {
        self.remaining
    }
}

impl Iterator for HoleyIter<'_> {
    type Item = (u32, JsValue);

    fn next(&mut self) -> Option<Self::Item> {
        let key = self.next_key()?;
        Some((key, self.elements.get(key)?))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
