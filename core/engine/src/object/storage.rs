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
/// The values live in one block, and `capacity` holds both the storage kind/capacity and the
/// object's `[[Extensible]]` bit:
///
/// - Bit 31 (`INLINE_TAG`): trailing slots of the object's own GC allocation, leased through
///   [`RawTrailingStorage`].
/// - Bit 30 (`NON_EXTENSIBLE_TAG`): set when the owning object is non-extensible.
/// - Bits 0..30 (`CAPACITY_MASK`):
///   - 0: no block.
///   - With `INLINE_TAG` (`1..=MAX_INLINE_VALUES`): inline trailing slots.
///   - Without `INLINE_TAG` (`1..=ARENA_VALUES`): a raw slot of the collector's arena (`boa_gc::raw`).
///   - Larger: an allocation of `Vec<JsValue>`.
///
/// Small blocks are common, and a freed `malloc` block of that size stays in the allocator's
/// zone, which the system does not take back. The arena's pages go back with their chunks.
#[derive(Debug)]
#[repr(C)]
pub(crate) struct ObjectStorage {
    data: NonNull<JsValue>,
    length: u32,
    capacity: u32,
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
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const CAPACITY_OFFSET: usize = std::mem::offset_of!(Self, capacity);
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_NON_EXTENSIBLE_TAG: u32 = Self::NON_EXTENSIBLE_TAG;

    /// Constructs a prototype inline `ObjectStorage` header for JIT inline allocation templates.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const fn jit_inline_prototype(inline_slots: usize) -> Self {
        Self::jit_inline_prototype_with_capacity(inline_slots, inline_slots)
    }

    /// Constructs a prototype inline `ObjectStorage` header for JIT inline allocation templates
    /// with `initial_len` populated slots and `inline_capacity` total inline slots.
    /// The `data` field is filled in dynamically with `slot + payload_offset` by generated code.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const fn jit_inline_prototype_with_capacity(
        initial_len: usize,
        inline_capacity: usize,
    ) -> Self {
        debug_assert!(initial_len <= Self::MAX_INLINE_VALUES);
        debug_assert!(inline_capacity <= Self::MAX_INLINE_VALUES);
        Self {
            data: NonNull::dangling(),
            length: initial_len as u32,
            capacity: Self::inline_capacity(inline_capacity),
        }
    }

    /// The largest number of values in a block from the collector's arena.
    const ARENA_VALUES: usize = boa_gc::raw::MAX_BYTES / size_of::<JsValue>();

    /// Default inline slots for empty literal templates, and the capacity of the first raw block
    /// that `push` allocates.
    pub(super) const DEFAULT_INLINE_VALUES: usize = 4;

    /// Maximum number of values stored inline in an object's GC arena slot.
    pub(super) const MAX_INLINE_VALUES: usize = 8;

    const INLINE_TAG: u32 = 1 << 31;
    const NON_EXTENSIBLE_TAG: u32 = 1 << 30;
    const CAPACITY_MASK: u32 = !(Self::INLINE_TAG | Self::NON_EXTENSIBLE_TAG);

    #[inline]
    const fn inline_capacity(cap: usize) -> u32 {
        debug_assert!(cap <= Self::CAPACITY_MASK as usize);
        Self::INLINE_TAG | (cap as u32)
    }

    #[inline]
    const fn is_inline_capacity(capacity: u32) -> bool {
        (capacity as i32) < 0
    }

    #[inline]
    pub(crate) const fn extensible(&self) -> bool {
        (self.capacity & Self::NON_EXTENSIBLE_TAG) == 0
    }

    #[inline]
    pub(crate) const fn set_extensible(&mut self, extensible: bool) {
        if extensible {
            self.capacity &= !Self::NON_EXTENSIBLE_TAG;
        } else {
            self.capacity |= Self::NON_EXTENSIBLE_TAG;
        }
    }

    #[inline]
    pub(crate) const fn capacity(&self) -> usize {
        (self.capacity & Self::CAPACITY_MASK) as usize
    }

    #[cfg(test)]
    pub(super) fn is_inline(&self) -> bool {
        Self::is_inline_capacity(self.capacity)
    }

    /// Creates an empty inline storage leasing `inline` with capacity `capacity`, also returning
    /// its raw slot pointer so immediate initialization does not have to reload `self.data`.
    ///
    /// # Safety
    ///
    /// `inline` must lease at least `capacity * size_of::<JsValue>()` 8-byte-aligned bytes,
    /// with `1 <= capacity <= Self::MAX_INLINE_VALUES`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn from_inline_empty_with_ptr(
        inline: RawTrailingStorage,
        capacity: usize,
    ) -> (Self, *mut JsValue) {
        debug_assert!((1..=Self::MAX_INLINE_VALUES).contains(&capacity));
        let data: NonNull<JsValue> = inline.into_raw().cast();
        let ptr = data.as_ptr();
        (
            Self {
                data,
                length: 0,
                capacity: Self::inline_capacity(capacity),
            },
            ptr,
        )
    }

    #[cold]
    #[inline(never)]
    unsafe fn push_overflow(storage: *mut Self, value: JsValue) {
        // SAFETY: Caller has exclusive access to `storage` outside `values.next()`.
        unsafe { (*storage).push(value) };
    }

    /// Populates a freshly-bound empty inline [`ObjectStorage`] via raw pointer so callers do not
    /// need a `GcRefCell` mutable borrow or a live `&mut` across `values.next()`.
    ///
    /// # Safety
    ///
    /// - `storage` must point to a freshly initialized empty inline [`ObjectStorage`] with
    ///   `capacity` slots at `dst` that no other code mutates concurrently.
    #[inline]
    pub(super) unsafe fn populate_inline_raw(
        storage: *mut Self,
        dst: *mut JsValue,
        capacity: usize,
        mut values: impl Iterator<Item = JsValue>,
    ) {
        let mut len = 0usize;
        while len < capacity {
            let Some(value) = values.next() else {
                return;
            };
            // SAFETY: `len < capacity`, and `dst` owns `capacity` uninitialized slots.
            // Updating `(*storage).length` on each write keeps GC tracing and unwind drop sound
            // if `values.next()` collects or panics.
            unsafe {
                dst.add(len).write(value);
                len += 1;
                (*storage).length = len as u32;
            }
        }
        // Handle iterators that yield more values than their initial hint.
        if let Some(value) = values.next() {
            // SAFETY: Forwarded to caller's contract.
            unsafe {
                Self::push_overflow(storage, value);
                for value in values {
                    Self::push_overflow(storage, value);
                }
            }
        }
    }

    /// Populates a freshly-bound empty inline [`ObjectStorage`] from an iterator known to yield
    /// at most `capacity` values, without an overflow branch.
    ///
    /// # Safety
    ///
    /// - `storage` must point to a freshly initialized empty inline [`ObjectStorage`] with
    ///   `capacity <= Self::MAX_INLINE_VALUES` slots at `dst` that no other code mutates concurrently.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn populate_inline_exact_raw(
        storage: *mut Self,
        dst: *mut JsValue,
        capacity: usize,
        values: impl Iterator<Item = JsValue>,
    ) {
        debug_assert!(capacity <= Self::MAX_INLINE_VALUES);
        if capacity > Self::MAX_INLINE_VALUES {
            // SAFETY: Inline `ObjectStorage` capacity never exceeds `MAX_INLINE_VALUES`.
            unsafe { std::hint::unreachable_unchecked() };
        }
        let mut len = 0usize;
        for value in values {
            if len == capacity {
                break;
            }
            // SAFETY: `len < capacity`, and `dst` owns `capacity` uninitialized slots.
            // Updating `(*storage).length` on each write keeps GC tracing and unwind drop sound
            // if `values.next()` collects or panics.
            unsafe {
                dst.add(len).write(value);
                len += 1;
                (*storage).length = len as u32;
            }
        }
    }

    /// Writes `values` into empty storage, reusing the existing block when it already has enough
    /// capacity and otherwise allocating a fresh exact-sized block.
    #[inline]
    #[cfg(not(feature = "trace"))]
    pub(crate) fn init_empty_from_slice_cloned(&mut self, values: &[&JsValue]) {
        #[cold]
        #[inline(never)]
        fn realloc_empty(storage: &mut ObjectStorage, len: usize) {
            let (data, capacity) = ObjectStorage::allocate(len);
            let flags = storage.capacity & ObjectStorage::NON_EXTENSIBLE_TAG;
            // SAFETY: `storage.length == 0`, so no values need dropping before replacing the block.
            unsafe { ObjectStorage::deallocate(storage.data, storage.capacity) };
            storage.data = data;
            storage.capacity = capacity | flags;
        }

        debug_assert_eq!(self.length, 0);
        let len = values.len();
        if len == 0 {
            return;
        }
        if self.capacity() < len {
            realloc_empty(self, len);
        }
        let dst = self.data.as_ptr();
        for (i, &value) in values.iter().enumerate() {
            // SAFETY: `i < len <= self.capacity()`, and `JsValue::clone` cannot panic.
            unsafe { dst.add(i).write(value.clone()) };
        }
        self.length = len as u32;
    }

    /// Allocates an uninitialized block for at least `capacity` values. Returns it with its
    /// capacity, which uses the whole raw slot.
    #[inline]
    fn allocate(capacity: usize) -> (NonNull<JsValue>, u32) {
        debug_assert!(capacity > 0);
        if capacity <= Self::ARENA_VALUES {
            let bytes = capacity * size_of::<JsValue>();
            let capacity =
                (boa_gc::raw::slot_size(bytes) / size_of::<JsValue>()).min(Self::ARENA_VALUES);
            (boa_gc::raw::allocate(bytes).cast(), capacity as u32)
        } else {
            let mut values = ManuallyDrop::new(Vec::<JsValue>::with_capacity(capacity));
            assert!(
                values.capacity() <= Self::CAPACITY_MASK as usize,
                "ObjectStorage capacity exceeds maximum supported named property count"
            );
            // SAFETY: A `Vec` with a nonzero capacity has a non-null pointer.
            let data = unsafe { NonNull::new_unchecked(values.as_mut_ptr()) };
            (data, values.capacity() as u32)
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn deallocate_vec(data: NonNull<JsValue>, capacity: usize) {
        // SAFETY: A larger block is the allocation of a `Vec<JsValue>` with this capacity.
        drop(unsafe { Vec::from_raw_parts(data.as_ptr(), 0, capacity) });
    }

    #[cold]
    #[inline(never)]
    unsafe fn deallocate_non_inline(data: NonNull<JsValue>, capacity: usize) {
        if capacity <= Self::ARENA_VALUES {
            // SAFETY: A block of this capacity is a raw slot (see the type's documentation), and
            // the caller gives it back once.
            unsafe { boa_gc::raw::deallocate(data.cast(), capacity * size_of::<JsValue>()) };
        } else {
            // SAFETY: A larger block is the allocation of a `Vec<JsValue>` with this capacity.
            unsafe { Self::deallocate_vec(data, capacity) };
        }
    }

    #[cfg(not(feature = "trace"))]
    #[cold]
    #[inline(never)]
    unsafe fn drop_non_object_slot(slot: *mut JsValue) {
        // SAFETY: Non-object heap pointer is dropped once before deallocating.
        unsafe { ptr::drop_in_place(slot) };
    }

    /// Frees a block without dropping its values.
    ///
    /// # Safety
    ///
    /// `data` and `capacity` must describe an inline lease or an allocated block that nothing
    /// uses afterwards.
    #[inline]
    unsafe fn deallocate(data: NonNull<JsValue>, capacity: u32) {
        let cap = (capacity & Self::CAPACITY_MASK) as usize;
        if cap == 0 {
        } else if Self::is_inline_capacity(capacity) {
            // SAFETY: Only inline constructors set `INLINE_TAG`, with the pointer of a lease.
            unsafe { Self::release_inline(data) };
        } else {
            // SAFETY: Forwarded to caller's contract.
            unsafe { Self::deallocate_non_inline(data, cap) };
        }
    }

    /// Ends the lease of the inline slots.
    ///
    /// # Safety
    ///
    /// `data` must be the pointer that `from_inline_empty` stored, and nothing may use it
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
        let len = self.length as usize;
        if len > 0 {
            let data = self.data.as_ptr();
            for i in 0..len {
                // SAFETY: `i < len`, so the slot holds an initialized `JsValue`.
                let slot = unsafe { data.add(i) };
                // SAFETY: Reading the value's tag bits only.
                let value = unsafe { &mut *slot };
                if value.has_pointer() && !value.is_object() {
                    if value.is_string() {
                        // SAFETY: Tag confirmed `JsString`; slot will not be dropped again.
                        if unsafe { !value.try_drop_string_fast() } {
                            unsafe { value.drop_string_in_place() };
                        }
                    } else {
                        // SAFETY: Non-object, non-string heap pointer is dropped once before deallocating.
                        unsafe { Self::drop_non_object_slot(slot) };
                    }
                }
            }
        }
        // SAFETY: All initialized values that needed dropping have been dropped; free the block
        // once.
        unsafe { Self::deallocate(self.data, self.capacity) };
    }

    /// Attempts a leaf-friendly release of empty or non-deferred inline storage.
    ///
    /// Returns `Ok(())` when done, `Err(0)` when storage is non-inline (`deallocate_non_inline`
    /// needed), or `Err(state)` when an inline slot had the deferred bit set.
    ///
    /// # Safety
    ///
    /// Must be called at most once after all stored values have been finalized/dropped.
    #[cfg(not(feature = "trace"))]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn try_deallocate_fast(&self) -> Result<(), usize> {
        let raw = self.capacity;
        if (raw & Self::CAPACITY_MASK) == 0 {
            return Ok(());
        }
        if !Self::is_inline_capacity(raw) {
            return Err(0);
        }
        // SAFETY: Only inline constructors set `INLINE_TAG`, with the pointer of a lease.
        let deferred = unsafe { RawTrailingStorage::try_release_raw_fast(self.data.cast()) };
        if deferred == 0 { Ok(()) } else { Err(deferred) }
    }

    /// Completes a slow storage deallocation after [`Self::try_deallocate_fast`] returned `Err`.
    ///
    /// # Safety
    ///
    /// `deferred_state` must be the error value returned by [`Self::try_deallocate_fast`].
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(super) unsafe fn finish_deallocate_slow(&self, deferred_state: usize) {
        if deferred_state == 0 {
            // SAFETY: Non-inline block with nonzero capacity.
            unsafe { Self::deallocate_non_inline(self.data, self.capacity()) };
        } else {
            // SAFETY: Inline lease whose box head already dropped.
            unsafe {
                RawTrailingStorage::finish_deferred_release(self.data.cast(), deferred_state);
            }
        }
    }

    /// Finishes finalizing and dropping storage slots in `slot..end` during GC sweep
    /// (`!boa_gc::finalizer_safe()`), where `slot` is already known to hold a non-object
    /// pointer value (or a `JsString` with refcount 1).
    ///
    /// # Safety
    ///
    /// - `slot < end`, and `slot..end` must point to initialized `JsValue`s in `self`.
    /// - Preceding slots must already be finalized/dropped; the caller must deallocate the
    ///   backing block afterwards and must not drop `self` again.
    #[cfg(not(feature = "trace"))]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn finalize_and_drop_values_range(
        mut slot: *mut JsValue,
        end: *mut JsValue,
        cascade: &boa_gc::CascadeSink,
    ) {
        // SAFETY: Caller guarantees `slot < end` and `*slot` holds a non-object heap pointer
        // or final-ref string.
        let first = unsafe { &mut *slot };
        if first.is_string() {
            // SAFETY: Tag confirmed `JsString`; slot will not be dropped again.
            unsafe { first.drop_string_in_place() };
        } else {
            // SAFETY: Non-object heap pointer is dropped once before deallocating.
            unsafe { ptr::drop_in_place(first) };
        }
        // SAFETY: `slot < end`, advancing within `slot..=end`.
        slot = unsafe { slot.add(1) };
        if slot == end {
            return;
        }
        let mut cursor = cascade.cursor();
        while slot < end {
            // SAFETY: `slot < end`, so the slot holds an initialized `JsValue`.
            let value = unsafe { &mut *slot };
            if !unsafe { value.try_finalize_in_sweep_fast(&mut cursor) } {
                if value.is_string() {
                    // SAFETY: Tag confirmed `JsString`; slot will not be dropped again.
                    unsafe { value.drop_string_in_place() };
                } else {
                    // SAFETY: Non-object heap pointer is dropped once before deallocating.
                    unsafe { ptr::drop_in_place(value) };
                }
            }
            // SAFETY: `slot < end`, advancing within `slot..=end`.
            slot = unsafe { slot.add(1) };
        }
        cursor.finish();
    }

    /// Returns `true` if this storage directly owns its enclosing extended `GcBox`'s trailing
    /// payload at `own_payload`.
    ///
    /// When this returns `true` during sweep, dropping the enclosing `GcBox` releases both the
    /// box head and the trailing lease together, so the caller can skip touching the trailing
    /// owner header word completely.
    #[cfg(not(feature = "trace"))]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn is_own_inline(&self, own_payload: NonNull<u8>) -> bool {
        let own = self.data.cast::<u8>() == own_payload;
        if own {
            debug_assert!(Self::is_inline_capacity(self.capacity));
        }
        own
    }

    /// Marks every object value in storage without per-slot mark-stack capacity checks.
    ///
    /// # Safety
    ///
    /// Caller must ensure `cursor` has capacity for at least `self.len()` entries.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn trace_unchecked(&self, cursor: &mut boa_gc::MarkCursor<'_>) {
        for value in &**self {
            if let Some(object) = value.as_object_borrowed() {
                // SAFETY: Caller guarantees sufficient capacity in `cursor`.
                unsafe { object.trace_unchecked(cursor) };
            }
        }
    }

    /// Moves the values to a block of at least `capacity` values.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, capacity: usize) {
        debug_assert!(capacity > self.capacity());
        let (data, capacity) = Self::allocate(capacity);
        let flags = self.capacity & Self::NON_EXTENSIBLE_TAG;
        // SAFETY: Both blocks hold at least `length` values and do not overlap. The values move,
        // so the old block is freed without dropping them.
        unsafe {
            ptr::copy_nonoverlapping(self.data.as_ptr(), data.as_ptr(), self.length as usize);
            Self::deallocate(self.data, self.capacity);
        }
        self.data = data;
        self.capacity = capacity | flags;
    }

    /// Makes room for one more value.
    #[inline]
    fn reserve_one(&mut self) {
        let capacity = self.capacity();
        if self.length as usize == capacity {
            self.grow((capacity * 2).max(Self::DEFAULT_INLINE_VALUES));
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, value: JsValue) {
        self.reserve_one();
        // SAFETY: The block has a spare slot at length, beyond all initialized values, and is
        // uniquely borrowed.
        unsafe { self.data.as_ptr().add(self.length as usize).write(value) };
        self.length += 1;
    }

    #[inline]
    pub(crate) fn insert(&mut self, index: usize, value: JsValue) {
        let len = self.length as usize;
        assert!(index <= len, "insertion index is out of bounds");
        self.reserve_one();
        // SAFETY: The block has room for `length + 1` values. The values from `index` move up by
        // one, and the slot at `index` is written before anything reads it.
        unsafe {
            let slot = self.data.as_ptr().add(index);
            ptr::copy(slot, slot.add(1), len - index);
            slot.write(value);
        }
        self.length += 1;
    }

    #[inline]
    pub(crate) fn remove(&mut self, index: usize) -> JsValue {
        let len = self.length as usize;
        assert!(index < len, "removal index is out of bounds");
        // SAFETY: The value at `index` is initialized. It is moved out, and the values after it
        // move down by one, so each initialized value is held once.
        unsafe {
            let slot = self.data.as_ptr().add(index);
            let value = slot.read();
            ptr::copy(slot.add(1), slot, len - index - 1);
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
            unsafe {
                storage
                    .data
                    .as_ptr()
                    .add(storage.length as usize)
                    .write(value);
            }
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
        assert!(
            values.capacity() <= Self::CAPACITY_MASK as usize,
            "ObjectStorage capacity exceeds maximum supported named property count"
        );
        let mut values = ManuallyDrop::new(values);
        // SAFETY: Vec's data pointer is non-null.
        let data = unsafe { NonNull::new_unchecked(values.as_mut_ptr()) };
        Self {
            data,
            length: values.len() as u32,
            capacity: values.capacity() as u32,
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
        unsafe { slice::from_raw_parts(self.data.as_ptr(), self.length as usize) }
    }
}

impl DerefMut for ObjectStorage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: the unique borrow covers the owned, initialized values.
        unsafe { slice::from_raw_parts_mut(self.data.as_ptr(), self.length as usize) }
    }
}

impl ObjectStorage {
    #[inline(never)]
    fn drop_non_empty(&mut self) {
        let len = self.length as usize;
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
        if (self.capacity & Self::CAPACITY_MASK) != 0 {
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
