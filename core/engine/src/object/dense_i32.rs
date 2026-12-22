use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error},
    fmt,
    ops::{Deref, DerefMut},
    ptr::{self, NonNull},
    slice,
};

#[repr(C, align(8))]
struct Header {
    len: usize,
    cap: usize,
}

const HEADER_SIZE: usize = size_of::<Header>();
const HEADER_ALIGN: usize = align_of::<Header>();
const ARENA_MAX_CAP: usize = (boa_gc::raw::MAX_BYTES - HEADER_SIZE) / size_of::<i32>();

const _: () = {
    assert!(HEADER_SIZE == 2 * size_of::<usize>());
    assert!(HEADER_ALIGN >= align_of::<i32>());
    assert!(std::mem::offset_of!(Header, len) == 0);
    assert!(std::mem::offset_of!(Header, cap) == size_of::<usize>());
};

static EMPTY_HEADER: Header = Header { len: 0, cap: 0 };

/// Thin, single-pointer dense `i32` vector with the exact same `{ len, cap, data }` header layout
/// as `ThinVec<i32>`, backed by `boa_gc::raw` for small capacities (`<= 124` elements on 64-bit)
/// and the system allocator for larger arrays.
#[repr(transparent)]
pub struct DenseI32Vec {
    ptr: NonNull<Header>,
}

impl DenseI32Vec {
    /// Creates an empty, unallocated `DenseI32Vec`.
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

    /// Returns the address of the static empty header sentinel (8-byte aligned).
    #[inline]
    pub(crate) const fn empty_header_ptr() -> *const u8 {
        (&raw const EMPTY_HEADER).cast()
    }

    /// Returns the `boa_gc::raw` size class if this vector is a non-empty arena-backed
    /// `DenseI32Vec`, or `0` otherwise.
    #[inline]
    pub(crate) fn clean_arena_raw_class(&self) -> usize {
        // SAFETY: `self.ptr` always points to an initialized `Header`.
        let cap = unsafe { (*self.ptr.as_ptr()).cap };
        if cap == 0 || cap > ARENA_MAX_CAP {
            return 0;
        }
        boa_gc::raw::size_class(HEADER_SIZE + cap * size_of::<i32>())
    }

    #[cfg(all(debug_assertions, not(feature = "trace")))]
    pub(crate) fn debug_assert_clean_arena_raw_class(&self, class: usize) {
        // SAFETY: `self.ptr` always points to an initialized `Header`.
        let cap = unsafe { (*self.ptr.as_ptr()).cap };
        debug_assert!(cap > 0 && cap <= ARENA_MAX_CAP);
        debug_assert_eq!(
            boa_gc::raw::size_class(HEADER_SIZE + cap * size_of::<i32>()),
            class,
            "clean_indexed_raw_class mismatch for DenseI32Vec"
        );
    }

    /// Allocates a header + element buffer holding at least `min_cap` `i32` elements,
    /// returning `(header_ptr, actual_cap)`.
    #[inline]
    fn allocate_raw(min_cap: usize) -> (NonNull<Header>, usize) {
        if min_cap == 0 {
            return (Self::new().ptr, 0);
        }
        if min_cap <= ARENA_MAX_CAP {
            let req_bytes = HEADER_SIZE + min_cap * size_of::<i32>();
            let slot_bytes = boa_gc::raw::slot_size(req_bytes);
            let actual_cap = (slot_bytes - HEADER_SIZE) / size_of::<i32>();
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
            .checked_mul(size_of::<i32>())
            .and_then(|n| n.checked_add(HEADER_SIZE))
            .expect("DenseI32Vec capacity overflow");
        let layout = Layout::from_size_align(bytes, HEADER_ALIGN).expect("DenseI32Vec layout");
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
        let bytes = HEADER_SIZE + cap * size_of::<i32>();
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

    /// Creates an empty `DenseI32Vec` with space for at least `capacity` elements.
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

    /// Creates a `DenseI32Vec` copied from `slice`.
    #[inline]
    #[must_use]
    pub fn from_slice(slice: &[i32]) -> Self {
        let len = slice.len();
        if len == 0 {
            return Self::new();
        }
        let (ptr, cap) = Self::allocate_raw(len);
        // SAFETY: `ptr` holds `Header` followed by at least `len` `i32` slots.
        unsafe {
            ptr.as_ptr().write(Header { len, cap });
            let dst = ptr.as_ptr().add(1).cast::<i32>();
            ptr::copy_nonoverlapping(slice.as_ptr(), dst, len);
        }
        Self { ptr }
    }

    /// Creates a `DenseI32Vec` copied from `slice` using the process-global system allocator
    /// (never thread-local `boa_gc::raw`), intended solely for `'static` immortal `SharedI32`
    /// literals that are never dropped.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(miri)
    ))]
    #[must_use]
    pub(crate) fn from_slice_static(slice: &[i32]) -> Self {
        let len = slice.len();
        if len == 0 {
            return Self::new();
        }
        let (ptr, cap) = Self::allocate_heap(len);
        // SAFETY: `ptr` holds `Header` followed by at least `len` `i32` slots.
        unsafe {
            ptr.as_ptr().write(Header { len, cap });
            let dst = ptr.as_ptr().add(1).cast::<i32>();
            ptr::copy_nonoverlapping(slice.as_ptr(), dst, len);
        }
        Self { ptr }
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
    pub fn as_ptr(&self) -> *const i32 {
        // SAFETY: Data sits immediately after `Header` (aligned to `HEADER_ALIGN >= 4`).
        unsafe { self.ptr.as_ptr().add(1).cast::<i32>() }
    }

    /// Returns a mutable pointer to the element buffer.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut i32 {
        // SAFETY: Data sits immediately after `Header` (aligned to `HEADER_ALIGN >= 4`).
        unsafe { self.ptr.as_ptr().add(1).cast::<i32>() }
    }

    /// Returns the elements as a slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[i32] {
        // SAFETY: `len` elements starting at `as_ptr()` are initialized.
        unsafe { slice::from_raw_parts(self.as_ptr(), self.len()) }
    }

    /// Returns the elements as a mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [i32] {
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
        self.grow_to(len.checked_add(additional).expect("DenseI32Vec overflow"));
    }

    /// Reserves the minimum capacity for at least `additional` more elements.
    #[inline]
    pub fn reserve_exact(&mut self, additional: usize) {
        let len = self.len();
        let cap = self.capacity();
        if additional <= cap - len {
            return;
        }
        let req = len.checked_add(additional).expect("DenseI32Vec overflow");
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
        unsafe {
            new_ptr.as_ptr().write(Header { len, cap: new_cap });
            if len > 0 {
                let src = old_ptr.as_ptr().add(1).cast::<i32>();
                let dst = new_ptr.as_ptr().add(1).cast::<i32>();
                ptr::copy_nonoverlapping(src, dst, len);
            }
            self.ptr = new_ptr;
            Self::deallocate_raw(old_ptr, old_cap);
        }
    }

    /// Appends an element to the back of the vector.
    #[inline]
    pub fn push(&mut self, value: i32) {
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
    pub fn pop(&mut self) -> Option<i32> {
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
    pub fn insert(&mut self, index: usize, value: i32) {
        let len = self.len();
        assert!(index <= len, "DenseI32Vec::insert index out of bounds");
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
    pub fn remove(&mut self, index: usize) -> i32 {
        let len = self.len();
        assert!(index < len, "DenseI32Vec::remove index out of bounds");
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

    /// Shortens the vector, keeping the first `new_len` elements.
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len() {
            // SAFETY: `new_len < len`, so `self.ptr` is allocated and mutable.
            unsafe {
                (*self.ptr.as_ptr()).len = new_len;
            }
        }
    }

    /// Clears the vector, removing all values.
    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Resizes the vector in-place so that `len` is equal to `new_len`.
    pub fn resize(&mut self, new_len: usize, value: i32) {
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
                base.add(i).write(value);
            }
            (*self.ptr.as_ptr()).len = new_len;
        }
    }

    /// Appends all elements from `other`.
    pub fn extend_from_slice(&mut self, other: &[i32]) {
        if other.is_empty() {
            return;
        }
        let len = self.len();
        self.reserve(other.len());
        // SAFETY: `len + other.len() <= capacity()`.
        unsafe {
            ptr::copy_nonoverlapping(other.as_ptr(), self.as_mut_ptr().add(len), other.len());
            (*self.ptr.as_ptr()).len = len + other.len();
        }
    }

    /// Splits the collection into two at `at`, returning a newly allocated vector containing `[at, len)`.
    #[must_use]
    pub fn split_off(&mut self, at: usize) -> Self {
        let len = self.len();
        assert!(at <= len, "DenseI32Vec::split_off index out of bounds");
        let tail = Self::from_slice(&self.as_slice()[at..]);
        self.truncate(at);
        tail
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
            // SAFETY: `cap > 0` so `old_ptr` was allocated.
            unsafe { Self::deallocate_raw(old_ptr, cap) };
        } else if cap > ARENA_MAX_CAP
            || boa_gc::raw::slot_size(HEADER_SIZE + len * 4) < HEADER_SIZE + cap * 4
        {
            self.reallocate(len);
        }
    }

    /// Extends from an iterator.
    pub fn extend_from_iter<I: IntoIterator<Item = i32>>(&mut self, iter: I) {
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

impl Default for DenseI32Vec {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for DenseI32Vec {
    #[inline]
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl Drop for DenseI32Vec {
    #[inline]
    fn drop(&mut self) {
        let cap = self.capacity();
        if cap != 0 {
            // SAFETY: `cap != 0` guarantees `self.ptr` was allocated by `allocate_raw`.
            unsafe { Self::deallocate_raw(self.ptr, cap) };
        }
    }
}

impl Deref for DenseI32Vec {
    type Target = [i32];

    #[inline]
    fn deref(&self) -> &[i32] {
        self.as_slice()
    }
}

impl DerefMut for DenseI32Vec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [i32] {
        self.as_mut_slice()
    }
}

impl fmt::Debug for DenseI32Vec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

impl PartialEq for DenseI32Vec {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for DenseI32Vec {}

impl From<&[i32]> for DenseI32Vec {
    #[inline]
    fn from(slice: &[i32]) -> Self {
        Self::from_slice(slice)
    }
}

impl From<Vec<i32>> for DenseI32Vec {
    #[inline]
    fn from(vec: Vec<i32>) -> Self {
        Self::from_slice(&vec)
    }
}

impl FromIterator<i32> for DenseI32Vec {
    fn from_iter<T: IntoIterator<Item = i32>>(iter: T) -> Self {
        let mut out = Self::new();
        out.extend_from_iter(iter);
        out
    }
}

impl Extend<i32> for DenseI32Vec {
    fn extend<T: IntoIterator<Item = i32>>(&mut self, iter: T) {
        self.extend_from_iter(iter);
    }
}

/// Owning iterator over a [`DenseI32Vec`].
#[derive(Debug)]
pub struct IntoIter {
    vec: DenseI32Vec,
    index: usize,
}

impl Iterator for IntoIter {
    type Item = i32;

    #[inline]
    fn next(&mut self) -> Option<i32> {
        let slice = self.vec.as_slice();
        if self.index < slice.len() {
            let v = slice[self.index];
            self.index += 1;
            Some(v)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.vec.len() - self.index;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for IntoIter {}

impl IntoIterator for DenseI32Vec {
    type Item = i32;
    type IntoIter = IntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        IntoIter {
            vec: self,
            index: 0,
        }
    }
}

impl<'a> IntoIterator for &'a DenseI32Vec {
    type Item = &'a i32;
    type IntoIter = slice::Iter<'a, i32>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a> IntoIterator for &'a mut DenseI32Vec {
    type Item = &'a mut i32;
    type IntoIter = slice::IterMut<'a, i32>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_arena_and_heap_transitions() {
        let mut v = DenseI32Vec::new();
        assert!(v.is_empty());
        assert!(v.is_empty_unallocated());
        assert_eq!(v.capacity(), 0);
        assert_eq!(v.pop(), None);

        // Grow through multiple arena size classes and across ARENA_MAX_CAP into system heap.
        for i in 0..=(ARENA_MAX_CAP as i32 + 40) {
            v.push(i * 3 - 7);
        }
        assert!(!v.is_empty_unallocated());
        assert!(v.capacity() > ARENA_MAX_CAP);
        assert_eq!(v.len(), ARENA_MAX_CAP + 41);
        for i in 0..v.len() {
            assert_eq!(v[i], (i as i32) * 3 - 7);
        }

        // Truncate back into arena range and shrink_to_fit.
        v.truncate(10);
        assert_eq!(v.len(), 10);
        v.shrink_to_fit();
        assert!(v.capacity() <= ARENA_MAX_CAP);
        assert_eq!(v.as_slice(), &[-7, -4, -1, 2, 5, 8, 11, 14, 17, 20]);

        // Shrink empty back to static empty header.
        v.clear();
        v.shrink_to_fit();
        assert!(v.is_empty_unallocated());
        assert_eq!(v.capacity(), 0);
    }

    #[test]
    fn mutations_cloning_and_iteration() {
        let mut v = DenseI32Vec::from_slice(&[10, 20, 30, 40]);
        v.insert(0, 5);
        v.insert(3, 25);
        v.insert(v.len(), 50);
        assert_eq!(v.as_slice(), &[5, 10, 20, 25, 30, 40, 50]);
        assert_eq!(v.remove(0), 5);
        assert_eq!(v.remove(2), 25);
        assert_eq!(v.pop(), Some(50));
        assert_eq!(v.as_slice(), &[10, 20, 30, 40]);

        let tail = v.split_off(2);
        assert_eq!(v.as_slice(), &[10, 20]);
        assert_eq!(tail.as_slice(), &[30, 40]);

        v.extend_from_slice(&[30, 40, 50]);
        v.resize(7, -1);
        assert_eq!(v.as_slice(), &[10, 20, 30, 40, 50, -1, -1]);

        let cloned = v.clone();
        assert_eq!(cloned, v);
        let collected: Vec<i32> = cloned.into_iter().collect();
        assert_eq!(collected, vec![10, 20, 30, 40, 50, -1, -1]);

        // Stress arena raw slot reuse across GC collections.
        for _ in 0..500 {
            let small = DenseI32Vec::from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
            assert_eq!(small.len(), 10);
            assert!(small.capacity() <= ARENA_MAX_CAP);
        }
        boa_gc::force_collect();
    }
}
