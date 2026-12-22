use std::{
    mem::ManuallyDrop,
    ops::Deref,
    ptr::{self, NonNull},
    slice,
};

use boa_gc::{Finalize, RawTrailingStorage, Trace};

use crate::JsValue;

/// Storage for named property values. Generated code can address slots using
/// the data pointer and length without depending on Rust's `Vec` layout.
///
/// The values live in one block, and `capacity` holds the storage kind/capacity, the
/// object's `[[Extensible]]` bit, whether the object has side-table `[[PrivateElements]]`,
/// whether any non-GC-owned value (`JsString`, `JsSymbol`, `JsBigInt`) has ever been stored,
/// and whether the storage lives inside a `GcBox<VTableObject<T>>`:
///
/// - Bit 31 (`INLINE_TAG`): trailing slots of the object's own GC allocation, leased through
///   [`RawTrailingStorage`].
/// - Bit 30 (`NON_EXTENSIBLE_TAG`): set when the owning object is non-extensible.
/// - Bit 29 (`HAS_PRIVATE_ELEMENTS_TAG`): set when the owning object has private fields/brands.
/// - Bit 28 (`HAS_NON_GC_OWNED_TAG`): sticky flag set once any `JsString`, `JsSymbol`, or
///   `JsBigInt` is written; when clear, sweep and drop skip scanning slots entirely.
/// - Bit 27 (`HEAP_OWNED_TAG`): set once installed inside a `GcBox<VTableObject<T>>`, meaning
///   `JsObject` slots are uncounted GC-graph edges guarded by the generational write barrier.
/// - Bits 21..27 (`CLEAN_INDEXED_CLASS_MASK`): 6-bit cached `boa_gc::raw` size class (`encoded + 1`
///   when nonzero, covering all raw classes `2..=64`) of the owning object's `indexed_properties`
///   when it is a non-empty arena-backed `DenseI32Vec` or a heap-owned, non-GC-owned-free
///   `DenseElementVec`. Enables zero-dereference deallocation during GC sweep.
/// - Bits 0..21 (`CAPACITY_MASK`):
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
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_HAS_NON_GC_OWNED_TAG: u32 = Self::HAS_NON_GC_OWNED_TAG;
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_CLEAN_INDEXED_CLASS_MASK: u32 = Self::CLEAN_INDEXED_CLASS_MASK;
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_CAPACITY_MASK: u32 = Self::CAPACITY_MASK;

    /// Byte offset of `PropertyMap::storage` inside every `GcBox<VTableObject<T>>`.
    const OFFSET_IN_GC_BOX: usize = boa_gc::GcBox::<super::ErasedVTableObject>::VALUE_OFFSET
        + std::mem::offset_of!(super::ErasedVTableObject, object)
        + boa_gc::GcRefCell::<super::ErasedObject>::VALUE_OFFSET
        + std::mem::offset_of!(super::ErasedObject, properties)
        + std::mem::offset_of!(super::PropertyMap, storage);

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
            capacity: Self::inline_capacity(inline_capacity) | Self::HEAP_OWNED_TAG,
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
    const HAS_PRIVATE_ELEMENTS_TAG: u32 = 1 << 29;
    const HAS_NON_GC_OWNED_TAG: u32 = 1 << 28;
    const HEAP_OWNED_TAG: u32 = 1 << 27;
    const CLEAN_INDEXED_CLASS_SHIFT: u32 = 21;
    const CLEAN_INDEXED_CLASS_BITS: u32 = 0x3F;
    const CLEAN_INDEXED_CLASS_MASK: u32 =
        Self::CLEAN_INDEXED_CLASS_BITS << Self::CLEAN_INDEXED_CLASS_SHIFT;
    const OBJECT_FLAGS_MASK: u32 = Self::NON_EXTENSIBLE_TAG
        | Self::HAS_PRIVATE_ELEMENTS_TAG
        | Self::HAS_NON_GC_OWNED_TAG
        | Self::HEAP_OWNED_TAG
        | Self::CLEAN_INDEXED_CLASS_MASK;
    const CAPACITY_MASK: u32 = !(Self::INLINE_TAG | Self::OBJECT_FLAGS_MASK);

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
    pub(crate) const fn has_private_elements(&self) -> bool {
        (self.capacity & Self::HAS_PRIVATE_ELEMENTS_TAG) != 0
    }

    #[inline]
    pub(crate) const fn set_has_private_elements(&mut self, has_private: bool) {
        if has_private {
            self.capacity |= Self::HAS_PRIVATE_ELEMENTS_TAG;
        } else {
            self.capacity &= !Self::HAS_PRIVATE_ELEMENTS_TAG;
        }
    }

    #[inline]
    pub(crate) const fn has_non_gc_owned(&self) -> bool {
        (self.capacity & Self::HAS_NON_GC_OWNED_TAG) != 0
    }

    #[inline]
    pub(crate) const fn is_heap_owned(&self) -> bool {
        (self.capacity & Self::HEAP_OWNED_TAG) != 0
    }

    /// Returns the cached `boa_gc::raw` size class (`MIN_SIZE_CLASS..=MAX_SIZE_CLASS`) for a
    /// clean arena-backed `DenseElementVec` or `DenseI32Vec`, or `0` when the slow path is needed.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) const fn clean_indexed_raw_class(&self) -> usize {
        let encoded =
            (self.capacity >> Self::CLEAN_INDEXED_CLASS_SHIFT) & Self::CLEAN_INDEXED_CLASS_BITS;
        if encoded == 0 {
            0
        } else {
            (encoded as usize) + 1
        }
    }

    /// Updates the cached `boa_gc::raw` size class (`0` to clear, or `MIN_SIZE_CLASS..=MAX_SIZE_CLASS`).
    #[inline]
    pub(crate) fn set_clean_indexed_raw_class(&mut self, class: usize) {
        let encoded = if class == 0 {
            0
        } else {
            debug_assert!(
                (boa_gc::raw::MIN_SIZE_CLASS..=boa_gc::raw::MAX_SIZE_CLASS).contains(&class)
            );
            let e = class - 1;
            debug_assert!(e <= Self::CLEAN_INDEXED_CLASS_BITS as usize);
            e as u32
        };
        self.capacity = (self.capacity & !Self::CLEAN_INDEXED_CLASS_MASK)
            | (encoded << Self::CLEAN_INDEXED_CLASS_SHIFT);
    }

    #[inline]
    pub(crate) fn clear_clean_indexed_raw_class(&mut self) {
        self.capacity &= !Self::CLEAN_INDEXED_CLASS_MASK;
    }

    /// Fires the generational write barrier on the enclosing `GcBox<VTableObject<T>>` when this
    /// storage is heap-owned.
    #[inline]
    fn write_barrier_if_heap_owned(&self) {
        if self.is_heap_owned() {
            let gc_box_addr = ptr::from_ref(self).addr() - Self::OFFSET_IN_GC_BOX;
            // SAFETY: `HEAP_OWNED_TAG` is set exclusively on `ObjectStorage` embedded inside a
            // live `GcBox<VTableObject<T>>` at exact offset `OFFSET_IN_GC_BOX`, whose provenance
            // was exposed on allocation. `GcHeader` (bytes `0..8`) is disjoint from `&self`.
            let owner = unsafe {
                NonNull::new_unchecked(ptr::with_exposed_provenance_mut::<u8>(gc_box_addr))
            };
            // SAFETY: `owner` points to the live enclosing `GcBox` with `NO_PRE_SWEEP_BIT` set.
            unsafe { boa_gc::write_barrier_raw(owner) };
        }
    }

    /// Converts stack-owned storage (counted `JsObject` slots) into heap-owned storage (uncounted
    /// `JsObject` edges) after its enclosing `GcBox<VTableObject<T>>` has been allocated.
    ///
    /// Returns `true` if any existing slot holds a `JsObject`.
    #[inline]
    pub(crate) fn adopt_into_gc_box(&mut self) -> bool {
        if self.is_heap_owned() {
            return false;
        }
        self.capacity |= Self::HEAP_OWNED_TAG;
        let len = self.length as usize;
        if len == 0 {
            return false;
        }
        let mut saw_object = false;
        let mut saw_non_gc_owned = false;
        let base = self.data.as_ptr();
        for i in 0..len {
            // SAFETY: `i < len` is initialized.
            let slot = unsafe { &*base.add(i) };
            if slot.is_non_gc_owned() {
                saw_non_gc_owned = true;
            } else if let Some(obj) = slot.as_object_borrowed() {
                saw_object = true;
                // SAFETY: Stack-owned storage held one counted reference per `JsObject` slot;
                // transferring into the `GcBox` converts it to an uncounted GC-graph edge.
                unsafe { obj.release_counted_ref() };
            }
        }
        if saw_non_gc_owned {
            self.capacity |= Self::HAS_NON_GC_OWNED_TAG;
        }
        saw_object
    }

    /// Replaces the backing storage with `new_storage` while preserving object-level flags
    /// (`NON_EXTENSIBLE_TAG`, `HAS_PRIVATE_ELEMENTS_TAG`, `HEAP_OWNED_TAG`,
    /// `CLEAN_INDEXED_CLASS_MASK`) and maintaining uncounted-object and write-barrier invariants.
    pub(crate) fn replace_storage(&mut self, mut new_storage: Self) {
        let keep_flags = self.capacity
            & (Self::NON_EXTENSIBLE_TAG
                | Self::HAS_PRIVATE_ELEMENTS_TAG
                | Self::HEAP_OWNED_TAG
                | Self::CLEAN_INDEXED_CLASS_MASK);
        let saw_object = if self.is_heap_owned() {
            new_storage.adopt_into_gc_box()
        } else {
            false
        };
        new_storage.capacity = (new_storage.capacity
            & !(Self::NON_EXTENSIBLE_TAG
                | Self::HAS_PRIVATE_ELEMENTS_TAG
                | Self::CLEAN_INDEXED_CLASS_MASK))
            | keep_flags;
        let _old = std::mem::replace(self, new_storage);
        if saw_object {
            self.write_barrier_if_heap_owned();
        }
    }

    #[inline]
    pub(crate) const fn capacity(&self) -> usize {
        (self.capacity & Self::CAPACITY_MASK) as usize
    }

    #[inline]
    pub(super) const fn is_inline(&self) -> bool {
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
                capacity: Self::inline_capacity(capacity) | Self::HEAP_OWNED_TAG,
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
            // SAFETY: `len < capacity`, `dst` owns `capacity` uninitialized slots, and `storage`
            // is a freshly allocated (young) heap-owned inline `ObjectStorage`. Updating
            // `(*storage).length` on each write keeps GC tracing and unwind drop sound if
            // `values.next()` collects or panics.
            unsafe {
                if value.is_non_gc_owned() {
                    (*storage).capacity |= Self::HAS_NON_GC_OWNED_TAG;
                }
                dst.add(len)
                    .cast::<ManuallyDrop<JsValue>>()
                    .write(value.into_uncounted_object_slot());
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
            // SAFETY: `len < capacity`, `dst` owns `capacity` uninitialized slots, and `storage`
            // is a freshly allocated (young) heap-owned inline `ObjectStorage`. Updating
            // `(*storage).length` on each write keeps GC tracing and unwind drop sound if
            // `values.next()` collects or panics.
            unsafe {
                if value.is_non_gc_owned() {
                    (*storage).capacity |= Self::HAS_NON_GC_OWNED_TAG;
                }
                dst.add(len)
                    .cast::<ManuallyDrop<JsValue>>()
                    .write(value.into_uncounted_object_slot());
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
            let flags = storage.capacity & ObjectStorage::OBJECT_FLAGS_MASK;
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
        if self.is_heap_owned() {
            let mut saw_object = false;
            let mut saw_non_gc_owned = false;
            for (i, &value) in values.iter().enumerate() {
                if value.is_non_gc_owned() {
                    saw_non_gc_owned = true;
                } else if value.is_object() {
                    saw_object = true;
                }
                // SAFETY: `i < len <= self.capacity()`, and cloning into an uncounted-object slot
                // cannot panic.
                unsafe {
                    dst.add(i)
                        .cast::<ManuallyDrop<JsValue>>()
                        .write(value.clone_uncounted_object_slot());
                }
            }
            if saw_non_gc_owned {
                self.capacity |= Self::HAS_NON_GC_OWNED_TAG;
            }
            self.length = len as u32;
            if saw_object {
                self.write_barrier_if_heap_owned();
            }
        } else {
            for (i, &value) in values.iter().enumerate() {
                // SAFETY: `i < len <= self.capacity()`, and `JsValue::clone` cannot panic.
                unsafe { dst.add(i).write(value.clone()) };
            }
            self.length = len as u32;
        }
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
        if !self.is_heap_owned() || self.has_non_gc_owned() {
            // SAFETY: All slots are initialized and the caller relinquishes them.
            unsafe { self.drop_non_gc_owned_slots_in_sweep() };
        }
        // SAFETY: All initialized values that needed dropping have been dropped; free the block
        // once.
        unsafe { Self::deallocate(self.data, self.capacity) };
    }

    /// Drops all non-GC-owned (`JsString`, `JsSymbol`, `JsBigInt`) values in this storage during
    /// GC sweep without touching `JsObject` reference counts or freeing the backing block.
    ///
    /// # Safety
    ///
    /// Must be called at most once, only when `!boa_gc::finalizer_safe()`, and the caller must
    /// release the backing block afterwards without dropping `self` again.
    #[cfg(not(feature = "trace"))]
    #[cold]
    #[inline(never)]
    pub(super) unsafe fn drop_non_gc_owned_slots_in_sweep(&mut self) {
        let len = self.length as usize;
        let mut slot = self.data.as_ptr();
        // SAFETY: `slot..end` spans all `len` initialized property slots.
        let end = unsafe { slot.add(len) };
        while slot < end {
            // SAFETY: `slot < end`, and `drop_in_sweep` releases only non-GC-owned values.
            unsafe { (*slot).drop_in_sweep() };
            // SAFETY: `slot < end`, advancing within `slot..=end`.
            slot = unsafe { slot.add(1) };
        }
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
        let flags = self.capacity & Self::OBJECT_FLAGS_MASK;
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

    /// Overwrites the initialized slot at `index` with `value`.
    #[inline]
    pub(crate) fn set(&mut self, index: usize, value: JsValue) {
        assert!(index < self.length as usize, "slot index is out of bounds");
        // SAFETY: `index < self.length` is initialized and uniquely borrowed.
        unsafe {
            let slot = self.data.as_ptr().add(index);
            if self.is_heap_owned() {
                let is_obj = value.is_object();
                let had_non_gc_owned = self.has_non_gc_owned();
                if value.is_non_gc_owned() {
                    self.capacity |= Self::HAS_NON_GC_OWNED_TAG;
                }
                let new_slot = value.into_uncounted_object_slot();
                let slot_md = slot.cast::<ManuallyDrop<JsValue>>();
                if had_non_gc_owned {
                    let mut old = slot_md.read();
                    slot_md.write(new_slot);
                    JsValue::drop_uncounted_object_slot(&mut old);
                } else {
                    slot_md.write(new_slot);
                }
                if is_obj {
                    self.write_barrier_if_heap_owned();
                }
            } else {
                *slot = value;
            }
        }
    }

    /// Overwrites the initialized slot at `index` by cloning `value` directly without touching
    /// `JsObject` reference counts when heap-owned.
    #[inline]
    pub(crate) fn set_cloned(&mut self, index: usize, value: &JsValue) {
        assert!(index < self.length as usize, "slot index is out of bounds");
        // SAFETY: `index < self.length` is initialized and uniquely borrowed.
        unsafe {
            let slot = self.data.as_ptr().add(index);
            if self.is_heap_owned() {
                let is_obj = value.is_object();
                let had_non_gc_owned = self.has_non_gc_owned();
                if value.is_non_gc_owned() {
                    self.capacity |= Self::HAS_NON_GC_OWNED_TAG;
                }
                let new_slot = value.clone_uncounted_object_slot();
                let slot_md = slot.cast::<ManuallyDrop<JsValue>>();
                if had_non_gc_owned {
                    let mut old = slot_md.read();
                    slot_md.write(new_slot);
                    JsValue::drop_uncounted_object_slot(&mut old);
                } else {
                    slot_md.write(new_slot);
                }
                if is_obj {
                    self.write_barrier_if_heap_owned();
                }
            } else {
                *slot = value.clone();
            }
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, value: JsValue) {
        self.reserve_one();
        // SAFETY: The block has a spare slot at length, beyond all initialized values, and is
        // uniquely borrowed.
        unsafe {
            let slot = self.data.as_ptr().add(self.length as usize);
            if self.is_heap_owned() {
                let is_obj = value.is_object();
                if value.is_non_gc_owned() {
                    self.capacity |= Self::HAS_NON_GC_OWNED_TAG;
                }
                slot.cast::<ManuallyDrop<JsValue>>()
                    .write(value.into_uncounted_object_slot());
                self.length += 1;
                if is_obj {
                    self.write_barrier_if_heap_owned();
                }
            } else {
                slot.write(value);
                self.length += 1;
            }
        }
    }

    #[inline]
    pub(crate) fn push_cloned(&mut self, value: &JsValue) {
        self.reserve_one();
        // SAFETY: The block has a spare slot at length, beyond all initialized values, and is
        // uniquely borrowed.
        unsafe {
            let slot = self.data.as_ptr().add(self.length as usize);
            if self.is_heap_owned() {
                let is_obj = value.is_object();
                if value.is_non_gc_owned() {
                    self.capacity |= Self::HAS_NON_GC_OWNED_TAG;
                }
                slot.cast::<ManuallyDrop<JsValue>>()
                    .write(value.clone_uncounted_object_slot());
                self.length += 1;
                if is_obj {
                    self.write_barrier_if_heap_owned();
                }
            } else {
                slot.write(value.clone());
                self.length += 1;
            }
        }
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
            if self.is_heap_owned() {
                let is_obj = value.is_object();
                if value.is_non_gc_owned() {
                    self.capacity |= Self::HAS_NON_GC_OWNED_TAG;
                }
                slot.cast::<ManuallyDrop<JsValue>>()
                    .write(value.into_uncounted_object_slot());
                self.length += 1;
                if is_obj {
                    self.write_barrier_if_heap_owned();
                }
            } else {
                slot.write(value);
                self.length += 1;
            }
        }
    }

    #[inline]
    pub(crate) fn remove(&mut self, index: usize) -> JsValue {
        let len = self.length as usize;
        assert!(index < len, "removal index is out of bounds");
        // SAFETY: The value at `index` is initialized. It is moved out, and the values after it
        // move down by one, so each initialized value is held once.
        unsafe {
            let slot = self.data.as_ptr().add(index);
            let value = if self.is_heap_owned() {
                JsValue::take_from_uncounted_object_slot(
                    slot.cast::<ManuallyDrop<JsValue>>().read(),
                )
            } else {
                slot.read()
            };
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

impl ObjectStorage {
    #[inline(never)]
    fn drop_non_empty(&mut self) {
        let len = self.length as usize;
        if len > 0 {
            if self.is_heap_owned() {
                if self.has_non_gc_owned() {
                    let base = self.data.as_ptr().cast::<ManuallyDrop<JsValue>>();
                    for i in 0..len {
                        // SAFETY: `i < len` is initialized and will not be accessed or dropped
                        // again.
                        unsafe { JsValue::drop_uncounted_object_slot(&mut *base.add(i)) };
                    }
                }
                // SAFETY: All non-GC-owned resources have been released; free the block once.
                unsafe { Self::deallocate(self.data, self.capacity) };
                return;
            }
            #[cfg(not(feature = "trace"))]
            if !boa_gc::finalizer_safe() {
                // SAFETY: Drop runs once and the collector already finalized the object edges.
                unsafe { self.drop_in_sweep() };
                return;
            }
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

// SAFETY: trace every initialized value held by storage; heap-owned storage holds `JsObject`
// values as uncounted GC-graph edges so `trace_non_roots` and `run_finalizer` skip them.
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
        if !self.is_heap_owned() {
            for value in &**self {
                // SAFETY: Forwarding trace_non_roots to each initialized value in storage.
                unsafe { Trace::trace_non_roots(value) };
            }
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        if !self.is_heap_owned() {
            for value in &**self {
                Trace::run_finalizer(value);
            }
        }
    }
}
