//! Contiguous storage for indexed properties with absent indices.

use super::IndexedProperties;
use crate::JsValue;
use boa_gc::{Finalize, Trace};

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
    /// Whether `key` can extend contiguous storage with `count` properties.
    pub(super) fn can_extend(len: usize, count: usize, key: u32) -> bool {
        let key = key as usize;
        key < len || (key - len < MAX_GAP && is_dense_enough(key + 1, count + 1))
    }

    /// Track the indices of dense storage, all of which are present.
    pub(super) fn from_dense(elements: IndexedProperties) -> Self {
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
        self.contains(key) && self.elements.replace_dense(key, value)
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
            .insert_dense(key, value)
            .expect("contiguous storage");
        replaced
    }

    pub(super) fn remove(&mut self, key: u32) -> bool {
        if !self.contains(key) {
            return false;
        }
        let index = key as usize;
        self.present[index / WORD_BITS] &= !(1 << (index % WORD_BITS));
        self.elements.replace_dense(key, &JsValue::new(0));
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
