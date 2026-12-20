use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error},
    fmt,
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
    ptr::{self, NonNull},
    slice,
};

use crate::JsValue;

#[repr(C, align(8))]
struct Header {
    len: usize,
    cap: usize,
}

const HEADER_SIZE: usize = size_of::<Header>();
const HEADER_ALIGN: usize = align_of::<Header>();
const ARENA_MAX_CAP: usize = (boa_gc::raw::MAX_BYTES - HEADER_SIZE) / size_of::<JsValue>();

const _: () = {
    assert!(HEADER_SIZE == 2 * size_of::<usize>());
    assert!(HEADER_ALIGN >= align_of::<JsValue>());
    assert!(std::mem::offset_of!(Header, len) == 0);
    assert!(std::mem::offset_of!(Header, cap) == size_of::<usize>());
};

static EMPTY_HEADER: Header = Header { len: 0, cap: 0 };

/// Thin, single-pointer dense `JsValue` vector with the exact same `{ len, cap, data }` header
/// layout as `ThinVec<JsValue>`, backed by `boa_gc::raw` for small capacities (`<= 62` elements
/// with NaN-boxed `JsValue` on 64-bit) and the system allocator for larger arrays.
#[repr(transparent)]
pub struct DenseElementVec {
    ptr: NonNull<Header>,
}

impl DenseElementVec {
    /// Creates an empty, unallocated `DenseElementVec`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            // SAFETY: `&EMPTY_HEADER` is a valid non-null static address.
            ptr: unsafe { NonNull::new_unchecked((&raw const EMPTY_HEADER).cast_mut()) },
        }
    }

    /// Returns `true` if this vector points to the static empty header (zero heap allocation).
    #[inline]
    #[must_use]
    pub fn is_empty_unallocated(&self) -> bool {
        ptr::eq(self.ptr.as_ptr(), &raw const EMPTY_HEADER)
    }

    /// Allocates a header + element buffer holding at least `min_cap` `JsValue` elements,
    /// returning `(header_ptr, actual_cap)`.
    #[inline]
    fn allocate_raw(min_cap: usize) -> (NonNull<Header>, usize) {
        if min_cap == 0 {
            return (Self::new().ptr, 0);
        }
        if min_cap <= ARENA_MAX_CAP {
            let req_bytes = HEADER_SIZE + min_cap * size_of::<JsValue>();
            let slot_bytes = boa_gc::raw::slot_size(req_bytes);
            let actual_cap = (slot_bytes - HEADER_SIZE) / size_of::<JsValue>();
            debug_assert!(actual_cap >= min_cap && actual_cap <= ARENA_MAX_CAP);
            let ptr = boa_gc::raw::allocate(req_bytes).cast::<Header>();
            return (ptr, actual_cap);
        }
        Self::allocate_heap(min_cap)
    }

    #[cold]
    #[inline(never)]
    fn allocate_heap(cap: usize) -> (NonNull<Header>, usize) {
        let bytes = cap
            .checked_mul(size_of::<JsValue>())
            .and_then(|n| n.checked_add(HEADER_SIZE))
            .expect("DenseElementVec capacity overflow");
        let layout = Layout::from_size_align(bytes, HEADER_ALIGN).expect("DenseElementVec layout");
        // SAFETY: `bytes >= HEADER_SIZE > 0`.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        (ptr.cast::<Header>(), cap)
    }

    #[inline]
    unsafe fn deallocate_raw(ptr: NonNull<Header>, cap: usize) {
        if cap == 0 {
            return;
        }
        let bytes = HEADER_SIZE + cap * size_of::<JsValue>();
        if cap <= ARENA_MAX_CAP {
            // SAFETY: Block was allocated from `boa_gc::raw` with `bytes`.
            unsafe { boa_gc::raw::deallocate(ptr.cast(), bytes) };
        } else {
            // SAFETY: Block was allocated via `std::alloc::alloc` with `(bytes, HEADER_ALIGN)`.
            unsafe {
                let layout = Layout::from_size_align_unchecked(bytes, HEADER_ALIGN);
                dealloc(ptr.as_ptr().cast(), layout);
            }
        }
    }

    /// Creates an empty `DenseElementVec` with space for at least `capacity` elements.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        if capacity == 0 {
            return Self::new();
        }
        let (ptr, cap) = Self::allocate_raw(capacity);
        // SAFETY: `ptr` points to a newly allocated, writable `Header`.
        unsafe {
            ptr.as_ptr().write(Header { len: 0, cap });
        }
        Self { ptr }
    }

    /// Creates a `DenseElementVec` with space for at least `capacity` elements
    /// (`>= 1`) initialized with `first` at index `0`.
    #[inline]
    #[must_use]
    pub fn with_capacity_and_one(capacity: usize, first: JsValue) -> Self {
        let (ptr, cap) = Self::allocate_raw(capacity.max(1));
        // SAFETY: `ptr` holds `Header` followed by at least `cap >= 1` writable `JsValue` slots.
        unsafe {
            ptr.as_ptr().write(Header { len: 1, cap });
            ptr.as_ptr().add(1).cast::<JsValue>().write(first);
        }
        Self { ptr }
    }

    /// Creates a `DenseElementVec` cloned from `slice`.
    #[inline]
    #[must_use]
    pub fn from_slice(slice: &[JsValue]) -> Self {
        let len = slice.len();
        if len == 0 {
            return Self::new();
        }
        let (ptr, cap) = Self::allocate_raw(len);
        // SAFETY: `ptr` holds `Header` followed by at least `len` `JsValue` slots.
        unsafe {
            ptr.as_ptr().write(Header { len: 0, cap });
            let mut out = Self { ptr };
            let dst = out.as_mut_ptr();
            for (i, v) in slice.iter().enumerate() {
                dst.add(i).write(v.clone());
                (*out.ptr.as_ptr()).len = i + 1;
            }
            out
        }
    }

    /// Finalizes GC references and drops non-GC resources in a single raw-pointer pass
    /// during fused non-resurrecting GC sweep (`!boa_gc::finalizer_safe()`), then releases
    /// the backing buffer directly without `IntoIter` unwind overhead.
    ///
    /// # Safety
    ///
    /// Must be called only when `!boa_gc::finalizer_safe()`.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) unsafe fn finalize_and_drop_in_sweep(self, cascade: &boa_gc::CascadeSink) {
        let vec = ManuallyDrop::new(self);
        let ptr = vec.ptr;
        // SAFETY: `ptr` always points to an initialized `Header`.
        let (len, cap) = unsafe {
            let hdr = &*ptr.as_ptr();
            (hdr.len, hdr.cap)
        };
        if len != 0 {
            let mut cursor = cascade.cursor();
            // SAFETY: `len` initialized `JsValue` elements sit immediately after `Header`.
            unsafe {
                let mut cur = ptr.as_ptr().add(1).cast::<JsValue>();
                let end = cur.add(len);
                while cur < end {
                    (*cur).finalize_and_drop_in_sweep(&mut cursor);
                    cur = cur.add(1);
                }
            }
            cursor.finish();
        }
        if cap != 0 {
            // SAFETY: `cap != 0` guarantees `ptr` was allocated by `allocate_raw` with `cap`.
            unsafe { Self::deallocate_raw(ptr, cap) };
        }
    }

    /// Returns the number of elements.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        // SAFETY: `self.ptr` always points to an initialized `Header`.
        unsafe { (*self.ptr.as_ptr()).len }
    }

    /// Returns `true` if the vector contains no elements.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the allocated capacity in elements.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        // SAFETY: `self.ptr` always points to an initialized `Header`.
        unsafe { (*self.ptr.as_ptr()).cap }
    }

    /// Returns a pointer to the element buffer.
    #[inline]
    #[must_use]
    pub fn as_ptr(&self) -> *const JsValue {
        // SAFETY: Data sits immediately after `Header` (aligned to `HEADER_ALIGN >= align_of::<JsValue>()`).
        unsafe { self.ptr.as_ptr().add(1).cast::<JsValue>() }
    }

    /// Returns a mutable pointer to the element buffer.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut JsValue {
        // SAFETY: Data sits immediately after `Header`.
        unsafe { self.ptr.as_ptr().add(1).cast::<JsValue>() }
    }

    /// Returns the elements as a slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[JsValue] {
        // SAFETY: `len` elements starting at `as_ptr()` are initialized.
        unsafe { slice::from_raw_parts(self.as_ptr(), self.len()) }
    }

    /// Returns the elements as a mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [JsValue] {
        let len = self.len();
        // SAFETY: `len` elements starting at `as_mut_ptr()` are initialized.
        unsafe { slice::from_raw_parts_mut(self.as_mut_ptr(), len) }
    }

    /// Reserves capacity for at least `additional` more elements.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        let len = self.len();
        let cap = self.capacity();
        if additional <= cap - len {
            return;
        }
        self.grow_to(
            len.checked_add(additional)
                .expect("DenseElementVec overflow"),
        );
    }

    /// Reserves the minimum capacity for at least `additional` more elements.
    #[inline]
    pub fn reserve_exact(&mut self, additional: usize) {
        let len = self.len();
        let cap = self.capacity();
        if additional <= cap - len {
            return;
        }
        let req = len
            .checked_add(additional)
            .expect("DenseElementVec overflow");
        self.reallocate(req);
    }

    #[cold]
    #[inline(never)]
    fn grow_to(&mut self, required: usize) {
        let doubled = self.capacity().saturating_mul(2).max(4);
        self.reallocate(required.max(doubled));
    }

    fn reallocate(&mut self, min_cap: usize) {
        let old_ptr = self.ptr;
        let len = self.len();
        let old_cap = self.capacity();
        let (new_ptr, new_cap) = Self::allocate_raw(min_cap);
        // SAFETY: Both pointers are disjoint; `new_ptr` holds at least `len` elements.
        // Ownership of `len` `JsValue` elements moves bitwise from `old_ptr` to `new_ptr`.
        unsafe {
            new_ptr.as_ptr().write(Header { len, cap: new_cap });
            if len > 0 {
                let src = old_ptr.as_ptr().add(1).cast::<JsValue>();
                let dst = new_ptr.as_ptr().add(1).cast::<JsValue>();
                ptr::copy_nonoverlapping(src, dst, len);
            }
            self.ptr = new_ptr;
            Self::deallocate_raw(old_ptr, old_cap);
        }
    }

    /// Appends an element to the back of the vector.
    #[inline]
    pub fn push(&mut self, value: JsValue) {
        let len = self.len();
        if len == self.capacity() {
            self.grow_to(len + 1);
        }
        // SAFETY: `len < capacity()`.
        unsafe {
            self.as_mut_ptr().add(len).write(value);
            (*self.ptr.as_ptr()).len = len + 1;
        }
    }

    /// Removes and returns the last element, or `None` if empty.
    #[inline]
    pub fn pop(&mut self) -> Option<JsValue> {
        let len = self.len();
        if len == 0 {
            return None;
        }
        let new_len = len - 1;
        // SAFETY: `new_len < len` is initialized and `self.ptr` is allocated (`len > 0`).
        unsafe {
            (*self.ptr.as_ptr()).len = new_len;
            Some(self.as_ptr().add(new_len).read())
        }
    }

    /// Inserts an element at `index`, shifting elements after it to the right.
    pub fn insert(&mut self, index: usize, value: JsValue) {
        let len = self.len();
        assert!(index <= len, "DenseElementVec::insert index out of bounds");
        if len == self.capacity() {
            self.grow_to(len + 1);
        }
        // SAFETY: `index <= len < capacity()`.
        unsafe {
            let p = self.as_mut_ptr().add(index);
            if index < len {
                ptr::copy(p, p.add(1), len - index);
            }
            p.write(value);
            (*self.ptr.as_ptr()).len = len + 1;
        }
    }

    /// Removes and returns the element at `index`, shifting elements after it to the left.
    pub fn remove(&mut self, index: usize) -> JsValue {
        let len = self.len();
        assert!(index < len, "DenseElementVec::remove index out of bounds");
        // SAFETY: `index < len`, so `self.ptr` is allocated and `p` is initialized.
        unsafe {
            let p = self.as_mut_ptr().add(index);
            let value = p.read();
            let tail = len - index - 1;
            if tail > 0 {
                ptr::copy(p.add(1), p, tail);
            }
            (*self.ptr.as_ptr()).len = len - 1;
            value
        }
    }

    /// Shortens the vector, keeping the first `new_len` elements and dropping the rest.
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        let len = self.len();
        if new_len < len {
            // SAFETY: `new_len < len`, so `self.ptr` is allocated and `new_len..len` are initialized.
            unsafe {
                (*self.ptr.as_ptr()).len = new_len;
                let tail =
                    ptr::slice_from_raw_parts_mut(self.as_mut_ptr().add(new_len), len - new_len);
                ptr::drop_in_place(tail);
            }
        }
    }

    /// Clears the vector, dropping all elements.
    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Resizes the vector in-place so that `len` is equal to `new_len`.
    #[allow(clippy::needless_pass_by_value)]
    pub fn resize(&mut self, new_len: usize, value: JsValue) {
        let len = self.len();
        if new_len <= len {
            self.truncate(new_len);
            return;
        }
        self.reserve(new_len - len);
        // SAFETY: `new_len <= capacity()` and `new_len > 0` so `self.ptr` is allocated.
        unsafe {
            let base = self.as_mut_ptr();
            for i in len..new_len {
                base.add(i).write(value.clone());
                (*self.ptr.as_ptr()).len = i + 1;
            }
        }
    }

    /// Appends clones of all elements from `other`.
    pub fn extend_from_slice(&mut self, other: &[JsValue]) {
        if other.is_empty() {
            return;
        }
        let len = self.len();
        self.reserve(other.len());
        // SAFETY: `len + other.len() <= capacity()`.
        unsafe {
            let base = self.as_mut_ptr();
            for (i, v) in other.iter().enumerate() {
                base.add(len + i).write(v.clone());
                (*self.ptr.as_ptr()).len = len + i + 1;
            }
        }
    }

    /// Splits the collection into two at `at`, returning a newly allocated vector containing `[at, len)`.
    #[must_use]
    pub fn split_off(&mut self, at: usize) -> Self {
        let len = self.len();
        assert!(at <= len, "DenseElementVec::split_off index out of bounds");
        let tail_len = len - at;
        if tail_len == 0 {
            return Self::new();
        }
        let (ptr, cap) = Self::allocate_raw(tail_len);
        // SAFETY: Moves `tail_len` initialized `JsValue` elements bitwise into `ptr`.
        unsafe {
            ptr.as_ptr().write(Header { len: tail_len, cap });
            let src = self.as_ptr().add(at);
            let dst = ptr.as_ptr().add(1).cast::<JsValue>();
            ptr::copy_nonoverlapping(src, dst, tail_len);
            (*self.ptr.as_ptr()).len = at;
        }
        Self { ptr }
    }

    /// Shrinks capacity if possible.
    pub fn shrink_to_fit(&mut self) {
        let len = self.len();
        let cap = self.capacity();
        if len == cap {
            return;
        }
        if len == 0 {
            let old_ptr = self.ptr;
            self.ptr = Self::new().ptr;
            // SAFETY: `cap > 0` so `old_ptr` was allocated and holds 0 elements.
            unsafe { Self::deallocate_raw(old_ptr, cap) };
        } else if cap > ARENA_MAX_CAP
            || boa_gc::raw::slot_size(HEADER_SIZE + len * size_of::<JsValue>())
                < HEADER_SIZE + cap * size_of::<JsValue>()
        {
            self.reallocate(len);
        }
    }

    /// Extends from an iterator.
    pub fn extend_from_iter<I: IntoIterator<Item = JsValue>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        if lower > 0 {
            self.reserve(lower);
        }
        for v in iter {
            self.push(v);
        }
    }
}

impl Default for DenseElementVec {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for DenseElementVec {
    #[inline]
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl Drop for DenseElementVec {
    #[inline]
    fn drop(&mut self) {
        let len = self.len();
        let cap = self.capacity();
        if len > 0 {
            // SAFETY: `0..len` are initialized and will not be accessed again.
            unsafe {
                let slice = ptr::slice_from_raw_parts_mut(self.as_mut_ptr(), len);
                ptr::drop_in_place(slice);
            }
        }
        if cap != 0 {
            // SAFETY: `cap != 0` guarantees `self.ptr` was allocated by `allocate_raw`.
            unsafe { Self::deallocate_raw(self.ptr, cap) };
        }
    }
}

impl Deref for DenseElementVec {
    type Target = [JsValue];

    #[inline]
    fn deref(&self) -> &[JsValue] {
        self.as_slice()
    }
}

impl DerefMut for DenseElementVec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [JsValue] {
        self.as_mut_slice()
    }
}

impl fmt::Debug for DenseElementVec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

impl PartialEq for DenseElementVec {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl From<&[JsValue]> for DenseElementVec {
    #[inline]
    fn from(slice: &[JsValue]) -> Self {
        Self::from_slice(slice)
    }
}

impl From<Vec<JsValue>> for DenseElementVec {
    #[inline]
    fn from(vec: Vec<JsValue>) -> Self {
        vec.into_iter().collect()
    }
}

impl FromIterator<JsValue> for DenseElementVec {
    fn from_iter<T: IntoIterator<Item = JsValue>>(iter: T) -> Self {
        let mut out = Self::new();
        out.extend_from_iter(iter);
        out
    }
}

impl Extend<JsValue> for DenseElementVec {
    fn extend<T: IntoIterator<Item = JsValue>>(&mut self, iter: T) {
        self.extend_from_iter(iter);
    }
}

/// Owning iterator over a [`DenseElementVec`].
pub struct IntoIter {
    ptr: NonNull<Header>,
    index: usize,
    len: usize,
    cap: usize,
}

impl fmt::Debug for IntoIter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // SAFETY: `index..len` are initialized elements.
        let remaining = unsafe {
            slice::from_raw_parts(
                self.ptr.as_ptr().add(1).cast::<JsValue>().add(self.index),
                self.len - self.index,
            )
        };
        fmt::Debug::fmt(remaining, f)
    }
}

impl Iterator for IntoIter {
    type Item = JsValue;

    #[inline]
    fn next(&mut self) -> Option<JsValue> {
        if self.index < self.len {
            // SAFETY: `self.index < self.len` holds an initialized `JsValue` that we move out.
            let value = unsafe {
                self.ptr
                    .as_ptr()
                    .add(1)
                    .cast::<JsValue>()
                    .add(self.index)
                    .read()
            };
            self.index += 1;
            Some(value)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len - self.index;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for IntoIter {}

impl Drop for IntoIter {
    fn drop(&mut self) {
        let rem = self.len - self.index;
        if rem > 0 {
            // SAFETY: `self.index..self.len` are initialized and unyielded.
            unsafe {
                let ptr = self.ptr.as_ptr().add(1).cast::<JsValue>().add(self.index);
                ptr::drop_in_place(ptr::slice_from_raw_parts_mut(ptr, rem));
            }
        }
        if self.cap != 0 {
            // SAFETY: `self.cap != 0` guarantees `self.ptr` was allocated by `allocate_raw`.
            unsafe { DenseElementVec::deallocate_raw(self.ptr, self.cap) };
        }
    }
}

impl IntoIterator for DenseElementVec {
    type Item = JsValue;
    type IntoIter = IntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        let vec = ManuallyDrop::new(self);
        IntoIter {
            ptr: vec.ptr,
            index: 0,
            len: vec.len(),
            cap: vec.capacity(),
        }
    }
}

impl<'a> IntoIterator for &'a DenseElementVec {
    type Item = &'a JsValue;
    type IntoIter = slice::Iter<'a, JsValue>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a> IntoIterator for &'a mut DenseElementVec {
    type Item = &'a mut JsValue;
    type IntoIter = slice::IterMut<'a, JsValue>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{JsObject, JsString};

    #[test]
    fn empty_arena_and_heap_transitions_with_objects_and_strings() {
        let mut v = DenseElementVec::new();
        assert!(v.is_empty());
        assert!(v.is_empty_unallocated());
        assert_eq!(v.capacity(), 0);
        assert_eq!(v.pop(), None);

        for i in 0..=(ARENA_MAX_CAP + 20) {
            let val = if i % 3 == 0 {
                JsValue::from(JsObject::with_null_proto())
            } else if i % 3 == 1 {
                JsValue::from(JsString::from(format!("elem-{i}")))
            } else {
                JsValue::new(i as i32)
            };
            v.push(val);
        }
        assert!(!v.is_empty_unallocated());
        assert!(v.capacity() > ARENA_MAX_CAP);
        assert_eq!(v.len(), ARENA_MAX_CAP + 21);

        v.truncate(8);
        assert_eq!(v.len(), 8);
        v.shrink_to_fit();
        assert!(v.capacity() <= ARENA_MAX_CAP);

        let cloned = v.clone();
        assert_eq!(cloned.len(), 8);
        let tail = v.split_off(3);
        assert_eq!(v.len(), 3);
        assert_eq!(tail.len(), 5);

        let mut iter = tail.into_iter();
        assert!(iter.next().is_some());
        drop(iter);

        v.clear();
        v.shrink_to_fit();
        assert!(v.is_empty_unallocated());
        boa_gc::force_collect();
    }
}
