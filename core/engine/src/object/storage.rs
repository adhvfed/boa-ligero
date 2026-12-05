use std::{
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
    ptr::{self, NonNull},
    slice,
};

use boa_gc::{Finalize, RawTrailingStorage, Trace};

use crate::JsValue;

/// Storage for named property values. Generated code can address slots using
/// the data pointer and length without depending on Rust's `Vec` layout.
///
/// The values live in one block, and `capacity` alone tells which kind:
///
/// - 0: no block.
/// - `INLINE_TAG | 1..=MAX_INLINE_VALUES`: the trailing slots of the object's own GC allocation,
///   leased through [`RawTrailingStorage`]. The lease moves with the storage, so the slots stay
///   valid when a caller swaps or takes the object, and they stay allocated until both are dropped.
/// - 1 to `ARENA_VALUES`: a raw slot of the collector's arena (`boa_gc::raw`).
/// - Larger: an allocation of `Vec<JsValue>`.
///
/// Small blocks are common, and a freed `malloc` block of that size stays in the allocator's
/// zone, which the system does not take back. The arena's pages go back with their chunks.
#[derive(Debug)]
#[repr(C)]
pub(crate) struct ObjectStorage {
    data: NonNull<JsValue>,
    length: usize,
    capacity: usize,
}

impl ObjectStorage {
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const DATA_OFFSET: usize = std::mem::offset_of!(Self, data);
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const LENGTH_OFFSET: usize = std::mem::offset_of!(Self, length);

    /// The largest number of values in a block from the collector's arena.
    const ARENA_VALUES: usize = boa_gc::raw::MAX_BYTES / size_of::<JsValue>();

    /// Default inline slots for empty literal templates, and the capacity of the first raw block
    /// that `push` allocates.
    pub(super) const DEFAULT_INLINE_VALUES: usize = 4;

    /// Maximum number of values stored inline in an object's GC arena slot.
    pub(super) const MAX_INLINE_VALUES: usize = 8;

    // Rust allocation sizes are bounded by isize::MAX, so external capacities never use this bit.
    const INLINE_TAG: usize = 1 << (usize::BITS - 1);

    #[inline]
    const fn inline_capacity(cap: usize) -> usize {
        Self::INLINE_TAG | cap
    }

    #[inline]
    const fn is_inline_capacity(capacity: usize) -> bool {
        (capacity as isize) < 0
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity & !Self::INLINE_TAG
    }

    #[cfg(test)]
    pub(super) fn is_inline(&self) -> bool {
        Self::is_inline_capacity(self.capacity)
    }

    /// Leases the trailing slots of the containing box for fresh storage and populates them
    /// from `values`.
    ///
    /// # Safety
    ///
    /// `inline` must lease at least `capacity * size_of::<JsValue>()` 8-byte-aligned bytes,
    /// with `1 <= capacity <= Self::MAX_INLINE_VALUES`.
    #[inline]
    pub(super) unsafe fn bind_inline_values(
        &mut self,
        inline: RawTrailingStorage,
        capacity: usize,
        mut values: impl Iterator<Item = JsValue>,
    ) {
        // Fresh storage has no block and no values, so nothing is lost or left behind.
        debug_assert_eq!(self.capacity, 0, "inline slots require fresh storage");
        debug_assert!((1..=Self::MAX_INLINE_VALUES).contains(&capacity));
        self.data = inline.into_raw().cast();
        self.capacity = Self::inline_capacity(capacity);
        // Write up to `capacity` values directly without per-element capacity/grow checks.
        // Updating `self.length` on each write keeps unwind drop sound if the iterator panics.
        for value in values.by_ref().take(capacity) {
            // SAFETY: `self.length < capacity`, and `self.data` owns `capacity` uninitialized slots.
            unsafe { self.data.as_ptr().add(self.length).write(value) };
            self.length += 1;
        }
        // Handle iterators that yield more values than their initial hint.
        for value in values {
            self.push(value);
        }
    }

    /// Writes `values` into empty storage, reusing the existing block when it already has enough
    /// capacity and otherwise allocating a fresh exact-sized block.
    #[inline]
    pub(crate) fn init_empty_from_slice_cloned(&mut self, values: &[&JsValue]) {
        debug_assert_eq!(self.length, 0);
        let len = values.len();
        if len == 0 {
            return;
        }
        if self.capacity() < len {
            let (data, capacity) = Self::allocate(len);
            // SAFETY: `self.length == 0`, so no values need dropping before replacing the block.
            unsafe { Self::deallocate(self.data, self.capacity) };
            self.data = data;
            self.capacity = capacity;
        }
        let dst = self.data.as_ptr();
        for &value in values {
            // SAFETY: `self.length < len <= self.capacity()`.
            unsafe { dst.add(self.length).write(value.clone()) };
            self.length += 1;
        }
    }

    /// Allocates an uninitialized block for at least `capacity` values. Returns it with its
    /// capacity, which uses the whole raw slot.
    #[inline]
    fn allocate(capacity: usize) -> (NonNull<JsValue>, usize) {
        debug_assert!(capacity > 0);
        if capacity <= Self::ARENA_VALUES {
            let bytes = capacity * size_of::<JsValue>();
            let capacity =
                (boa_gc::raw::slot_size(bytes) / size_of::<JsValue>()).min(Self::ARENA_VALUES);
            (boa_gc::raw::allocate(bytes).cast(), capacity)
        } else {
            let mut values = ManuallyDrop::new(Vec::<JsValue>::with_capacity(capacity));
            // SAFETY: A `Vec` with a nonzero capacity has a non-null pointer.
            let data = unsafe { NonNull::new_unchecked(values.as_mut_ptr()) };
            (data, values.capacity())
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn deallocate_vec(data: NonNull<JsValue>, capacity: usize) {
        // SAFETY: A larger block is the allocation of a `Vec<JsValue>` with this capacity.
        drop(unsafe { Vec::from_raw_parts(data.as_ptr(), 0, capacity) });
    }

    /// Frees a block without dropping its values.
    ///
    /// # Safety
    ///
    /// `data` and `capacity` must describe an inline lease or an allocated block that nothing
    /// uses afterwards.
    #[inline]
    unsafe fn deallocate(data: NonNull<JsValue>, capacity: usize) {
        if capacity == 0 {
        } else if Self::is_inline_capacity(capacity) {
            // SAFETY: Only inline constructors set `INLINE_TAG`, with the pointer of a lease.
            unsafe { Self::release_inline(data) };
        } else if capacity <= Self::ARENA_VALUES {
            // SAFETY: A block of this capacity is a raw slot (see the type's documentation), and
            // the caller gives it back once.
            unsafe { boa_gc::raw::deallocate(data.cast(), capacity * size_of::<JsValue>()) };
        } else {
            // SAFETY: A larger block is the allocation of a `Vec<JsValue>` with this capacity.
            unsafe { Self::deallocate_vec(data, capacity) };
        }
    }

    /// Ends the lease of the inline slots.
    ///
    /// # Safety
    ///
    /// `data` must be the pointer that `bind_inline_values` stored, and nothing may use it
    /// afterwards.
    #[inline]
    unsafe fn release_inline(data: NonNull<JsValue>) {
        // SAFETY: The caller passes the pointer of a lease, once.
        drop(unsafe { RawTrailingStorage::from_raw(data.cast()) });
    }

    /// Drops all non-GC-object resources owned by this storage during GC sweep
    /// (`!boa_gc::finalizer_safe()`) and releases the backing block.
    ///
    /// # Safety
    ///
    /// Must be called at most once, only when `!boa_gc::finalizer_safe()`, and `self`
    /// must not be used or dropped afterwards.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(super) unsafe fn drop_in_sweep(&mut self) {
        let len = self.length;
        if len > 0 {
            let data = self.data.as_ptr();
            for i in 0..len {
                // SAFETY: `i < len`, so the slot holds an initialized `JsValue`.
                let slot = unsafe { data.add(i) };
                // SAFETY: Reading the value's tag bits only.
                let value = unsafe { &*slot };
                if value.has_pointer() && !value.is_object() {
                    // SAFETY: Non-object heap pointer is dropped once before deallocating.
                    unsafe { ptr::drop_in_place(slot) };
                }
            }
        }
        // SAFETY: All initialized values that needed dropping have been dropped; free the block
        // once.
        unsafe { Self::deallocate(self.data, self.capacity) };
    }

    /// Finalizes GC object references, drops non-object heap values, and releases the backing
    /// block in a single pass during fused non-resurrecting GC sweep (`!boa_gc::finalizer_safe()`).
    ///
    /// # Safety
    ///
    /// Must be called at most once, only when `!boa_gc::finalizer_safe()`, and `self`
    /// must not be used or dropped afterwards.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(super) unsafe fn finalize_and_drop_in_sweep(&mut self) {
        let len = self.length;
        if len > 0 {
            let data = self.data.as_ptr();
            for i in 0..len {
                // SAFETY: `i < len`, so the slot holds an initialized `JsValue`.
                let slot = unsafe { data.add(i) };
                // SAFETY: Reading the value's tag bits only.
                let value = unsafe { &*slot };
                if value.has_pointer() {
                    if value.is_object() {
                        Trace::run_finalizer(value);
                    } else {
                        // SAFETY: Non-object heap pointer is dropped once before deallocating.
                        unsafe { ptr::drop_in_place(slot) };
                    }
                }
            }
        }
        // SAFETY: All initialized values have been finalized/dropped; free the block once.
        unsafe { Self::deallocate(self.data, self.capacity) };
    }

    /// Moves the values to a block of at least `capacity` values.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, capacity: usize) {
        debug_assert!(capacity > self.capacity());
        let (data, capacity) = Self::allocate(capacity);
        // SAFETY: Both blocks hold at least `length` values and do not overlap. The values move,
        // so the old block is freed without dropping them.
        unsafe {
            ptr::copy_nonoverlapping(self.data.as_ptr(), data.as_ptr(), self.length);
            Self::deallocate(self.data, self.capacity);
        }
        self.data = data;
        self.capacity = capacity;
    }

    /// Makes room for one more value.
    #[inline]
    fn reserve_one(&mut self) {
        let capacity = self.capacity();
        if self.length == capacity {
            self.grow((capacity * 2).max(Self::DEFAULT_INLINE_VALUES));
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, value: JsValue) {
        self.reserve_one();
        // SAFETY: The block has a spare slot at length, beyond all initialized values, and is
        // uniquely borrowed.
        unsafe { self.data.as_ptr().add(self.length).write(value) };
        self.length += 1;
    }

    #[inline]
    pub(crate) fn insert(&mut self, index: usize, value: JsValue) {
        assert!(index <= self.length, "insertion index is out of bounds");
        self.reserve_one();
        // SAFETY: The block has room for `length + 1` values. The values from `index` move up by
        // one, and the slot at `index` is written before anything reads it.
        unsafe {
            let slot = self.data.as_ptr().add(index);
            ptr::copy(slot, slot.add(1), self.length - index);
            slot.write(value);
        }
        self.length += 1;
    }

    #[inline]
    pub(crate) fn remove(&mut self, index: usize) -> JsValue {
        assert!(index < self.length, "removal index is out of bounds");
        // SAFETY: The value at `index` is initialized. It is moved out, and the values after it
        // move down by one, so each initialized value is held once.
        unsafe {
            let slot = self.data.as_ptr().add(index);
            let value = slot.read();
            ptr::copy(slot.add(1), slot, self.length - index - 1);
            self.length -= 1;
            value
        }
    }

    /// Storage for the values of a new object, in a block of exactly their number when the
    /// iterator knows it.
    pub(crate) fn from_values<I: IntoIterator<Item = JsValue>>(values: I) -> Self {
        let mut values = values.into_iter();
        let (low, high) = values.size_hint();
        if high != Some(low) {
            return values.collect::<Vec<_>>().into();
        }
        if low == 0 {
            return Self::default();
        }
        let (data, capacity) = Self::allocate(low);
        let mut storage = Self {
            data,
            length: 0,
            capacity,
        };
        // Fast path for the hinted `low` values without per-element capacity/grow checks.
        for value in values.by_ref().take(low) {
            // SAFETY: `storage.length < low <= capacity`.
            unsafe { storage.data.as_ptr().add(storage.length).write(value) };
            storage.length += 1;
        }
        // An iterator that yields more than it said grows the block.
        for value in values {
            storage.push(value);
        }
        storage
    }
}

impl From<Vec<JsValue>> for ObjectStorage {
    #[inline]
    fn from(values: Vec<JsValue>) -> Self {
        if values.capacity() <= Self::ARENA_VALUES {
            // A `Vec` of this capacity would read as a raw slot, so its values move to one.
            return Self::from_values(values);
        }
        let mut values = ManuallyDrop::new(values);
        // SAFETY: Vec's data pointer is non-null.
        let data = unsafe { NonNull::new_unchecked(values.as_mut_ptr()) };
        Self {
            data,
            length: values.len(),
            capacity: values.capacity(),
        }
    }
}

impl Default for ObjectStorage {
    fn default() -> Self {
        Self {
            data: NonNull::dangling(),
            length: 0,
            capacity: 0,
        }
    }
}

impl Deref for ObjectStorage {
    type Target = [JsValue];

    #[inline]
    fn deref(&self) -> &Self::Target {
        // SAFETY: storage owns a block containing length initialized values.
        unsafe { slice::from_raw_parts(self.data.as_ptr(), self.length) }
    }
}

impl DerefMut for ObjectStorage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: the unique borrow covers the owned, initialized values.
        unsafe { slice::from_raw_parts_mut(self.data.as_ptr(), self.length) }
    }
}

impl ObjectStorage {
    #[inline(never)]
    fn drop_non_empty(&mut self) {
        let len = self.length;
        if len > 0 {
            #[cfg(not(feature = "trace"))]
            {
                let data = self.data.as_ptr();
                if boa_gc::finalizer_safe() {
                    for i in 0..len {
                        // SAFETY: `i < len`, so the slot holds an initialized `JsValue`.
                        let slot = unsafe { data.add(i) };
                        // SAFETY: Reading the value's tag bits only.
                        if unsafe { (*slot).has_pointer() } {
                            // SAFETY: Each initialized value is dropped once before deallocating.
                            unsafe { ptr::drop_in_place(slot) };
                        }
                    }
                } else {
                    // During GC sweep, `Gc::drop` is a no-op because `Gc::finalize` already
                    // decremented reference counts. Only non-object heap pointers (`JsString`,
                    // `JsSymbol`, `JsBigInt`) need dropping.
                    for i in 0..len {
                        // SAFETY: `i < len`, so the slot holds an initialized `JsValue`.
                        let slot = unsafe { data.add(i) };
                        // SAFETY: Reading the value's tag bits only.
                        let value = unsafe { &*slot };
                        if value.has_pointer() && !value.is_object() {
                            // SAFETY: Non-object heap pointer is dropped once before deallocating.
                            unsafe { ptr::drop_in_place(slot) };
                        }
                    }
                }
            }
            #[cfg(feature = "trace")]
            // SAFETY: storage owns `length` initialized values in its block, and the block is
            // freed once, after them.
            unsafe {
                ptr::drop_in_place(ptr::slice_from_raw_parts_mut(self.data.as_ptr(), len));
            }
        }
        // SAFETY: All initialized values that needed dropping have been dropped; free the block
        // once.
        unsafe { Self::deallocate(self.data, self.capacity) };
    }
}

impl Drop for ObjectStorage {
    #[inline]
    fn drop(&mut self) {
        if self.capacity != 0 {
            self.drop_non_empty();
        }
    }
}

impl Finalize for ObjectStorage {}

// SAFETY: trace and finalize every initialized value held by storage.
unsafe impl Trace for ObjectStorage {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        for value in &**self {
            // SAFETY: Forwarding trace to each initialized value in storage.
            unsafe { Trace::trace(value, tracer) };
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        for value in &**self {
            // SAFETY: Forwarding trace_non_roots to each initialized value in storage.
            unsafe { Trace::trace_non_roots(value) };
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        for value in &**self {
            Trace::run_finalizer(value);
        }
    }
}
