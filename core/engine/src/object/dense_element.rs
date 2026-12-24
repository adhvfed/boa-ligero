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

/// Sticky flag in `Header::cap` set once any non-GC-owned value (`JsString`, `JsSymbol`,
/// `JsBigInt`) is stored into a heap-owned `DenseElementVec`. When clear on a heap-owned
/// vector, sweep, drop, and truncate skip scanning element slots completely.
const HAS_NON_GC_OWNED_BIT: usize = 1usize << (usize::BITS - 1);
/// Flag in `Header::cap` set when this `DenseElementVec` is owned by an `IndexedProperties`
/// inside a live `GcBox<VTableObject<T>>`, meaning `JsObject` elements are uncounted GC-graph
/// edges guarded by the generational write barrier.
const HEAP_OWNED_BIT: usize = 1usize << (usize::BITS - 2);
const FLAGS_MASK: usize = HAS_NON_GC_OWNED_BIT | HEAP_OWNED_BIT;
const CAP_MASK: usize = !FLAGS_MASK;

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
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_CAP_MASK: usize = CAP_MASK;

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
        assert!(cap <= CAP_MASK, "DenseElementVec capacity overflow");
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
    fn raw_cap(&self) -> usize {
        // SAFETY: `self.ptr` always points to an initialized `Header`.
        unsafe { (*self.ptr.as_ptr()).cap }
    }

    #[inline]
    pub(crate) fn is_heap_owned(&self) -> bool {
        (self.raw_cap() & HEAP_OWNED_BIT) != 0
    }

    #[inline]
    pub(crate) fn has_non_gc_owned(&self) -> bool {
        (self.raw_cap() & HAS_NON_GC_OWNED_BIT) != 0
    }

    /// Returns the `boa_gc::raw` size class for an arena-backed `DenseElementVec` with `min_cap`
    /// (`1..=ARENA_MAX_CAP`), or `0` if `min_cap` exceeds `ARENA_MAX_CAP`.
    #[inline]
    pub(crate) const fn arena_raw_class_for_cap(min_cap: usize) -> usize {
        if min_cap == 0 || min_cap > ARENA_MAX_CAP {
            0
        } else {
            boa_gc::raw::size_class(HEADER_SIZE + min_cap * size_of::<JsValue>())
        }
    }

    /// Returns the `boa_gc::raw` size class if this vector is a non-empty arena-backed,
    /// heap-owned `DenseElementVec` with no non-GC-owned elements, or `0` otherwise.
    #[inline]
    pub(crate) fn clean_arena_raw_class(&self) -> usize {
        let raw = self.raw_cap();
        if (raw & FLAGS_MASK) != HEAP_OWNED_BIT {
            return 0;
        }
        let cap = raw & CAP_MASK;
        if cap == 0 || cap > ARENA_MAX_CAP {
            return 0;
        }
        boa_gc::raw::size_class(HEADER_SIZE + cap * size_of::<JsValue>())
    }

    #[cfg(all(debug_assertions, not(feature = "trace")))]
    pub(crate) fn debug_assert_clean_arena_raw_class(&self, class: usize) {
        let raw = self.raw_cap();
        debug_assert_eq!(
            raw & FLAGS_MASK,
            HEAP_OWNED_BIT,
            "clean_indexed_raw_class set on non-heap-owned or non-GC-owned DenseElementVec"
        );
        let cap = raw & CAP_MASK;
        debug_assert!(cap > 0 && cap <= ARENA_MAX_CAP);
        debug_assert_eq!(
            boa_gc::raw::size_class(HEADER_SIZE + cap * size_of::<JsValue>()),
            class,
            "clean_indexed_raw_class mismatch for DenseElementVec"
        );
    }

    /// Converts a stack-owned (counted) `DenseElementVec` into heap-owned uncounted-`JsObject`
    /// storage once attached to a live `GcBox<VTableObject<T>>`. Returns `true` if any existing
    /// slot holds a `JsObject`.
    #[inline]
    pub(crate) fn adopt_into_gc_box(&mut self) -> bool {
        let raw = self.raw_cap();
        let cap = raw & CAP_MASK;
        if cap == 0 || (raw & HEAP_OWNED_BIT) != 0 {
            return false;
        }
        // SAFETY: `cap != 0` guarantees `self.ptr` is a uniquely owned writable heap/arena header.
        unsafe {
            (*self.ptr.as_ptr()).cap = raw | HEAP_OWNED_BIT;
        }
        let len = self.len();
        if len == 0 {
            return false;
        }
        let mut saw_object = false;
        let mut saw_non_gc_owned = false;
        let base = self.as_ptr();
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
            // SAFETY: `cap != 0` guarantees `self.ptr` is writable.
            unsafe {
                (*self.ptr.as_ptr()).cap |= HAS_NON_GC_OWNED_BIT;
            }
        }
        saw_object
    }

    /// Marks an already-allocated `DenseElementVec` containing only primitive values (such as
    /// widened `DenseI32` / `DenseF64` elements) as heap-owned in O(1) without scanning elements.
    #[inline]
    pub(crate) fn mark_heap_owned_primitives(&mut self) {
        let raw = self.raw_cap();
        let cap = raw & CAP_MASK;
        if cap == 0 {
            return;
        }
        debug_assert!(
            self.as_slice()
                .iter()
                .all(|v| !v.is_object() && !v.is_non_gc_owned()),
            "mark_heap_owned_primitives requires primitive-only elements"
        );
        // SAFETY: `cap != 0` guarantees `self.ptr` is uniquely owned and writable.
        unsafe {
            (*self.ptr.as_ptr()).cap = raw | HEAP_OWNED_BIT;
        }
    }

    /// Converts a heap-owned (uncounted-`JsObject`) `DenseElementVec` back into stack-owned
    /// (counted) storage before detaching it from its enclosing `GcBox` (e.g. moving into
    /// `HoleyElements`).
    #[cold]
    #[inline(never)]
    pub(crate) fn detach_from_gc_box(&mut self) {
        let raw = self.raw_cap();
        if (raw & HEAP_OWNED_BIT) == 0 {
            return;
        }
        let len = self.len();
        let base = self.as_ptr();
        for i in 0..len {
            // SAFETY: `i < len` is initialized.
            let slot = unsafe { &*base.add(i) };
            if let Some(obj) = slot.as_object_borrowed() {
                // SAFETY: Restoring counted ownership for a live object leaving heap-owned storage.
                unsafe { obj.acquire_counted_ref() };
            }
        }
        // SAFETY: `HEAP_OWNED_BIT` is only ever set on allocated writable headers (`cap != 0`).
        unsafe {
            (*self.ptr.as_ptr()).cap = raw & CAP_MASK;
        }
    }

    /// Sets `HAS_NON_GC_OWNED_BIT` on the `Header` pointed to by `hdr`.
    ///
    /// # Safety
    ///
    /// `hdr` must point to a uniquely-borrowed, heap-allocated `DenseElementVec` header
    /// (`cap != 0`).
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[allow(clippy::cast_ptr_alignment)]
    #[inline]
    pub(crate) unsafe fn set_has_non_gc_owned_raw(hdr: *mut u8) {
        // SAFETY: Forwarded to caller's contract; `Header` is 8-byte aligned.
        unsafe {
            debug_assert!(hdr.cast::<Header>().is_aligned());
            let header = &mut *hdr.cast::<Header>();
            debug_assert!((header.cap & CAP_MASK) != 0);
            header.cap |= HAS_NON_GC_OWNED_BIT;
        }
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
    /// (`>= 1`) initialized with `first` at index `0`, adopting heap-owned uncounted-object
    /// storage and firing the generational write barrier when `owner` is `Some`.
    #[inline]
    #[must_use]
    pub(crate) fn with_capacity_and_one_owned(
        capacity: usize,
        first: JsValue,
        owner: Option<NonNull<u8>>,
    ) -> Self {
        let (ptr, cap) = Self::allocate_raw(capacity.max(1));
        if let Some(gc_box) = owner {
            let is_obj = first.is_object();
            let mut flags = HEAP_OWNED_BIT;
            if first.is_non_gc_owned() {
                flags |= HAS_NON_GC_OWNED_BIT;
            }
            // SAFETY: `ptr` holds `Header` followed by at least `cap >= 1` writable slots.
            unsafe {
                ptr.as_ptr().write(Header {
                    len: 1,
                    cap: cap | flags,
                });
                ptr.as_ptr()
                    .add(1)
                    .cast::<ManuallyDrop<JsValue>>()
                    .write(first.into_uncounted_object_slot());
                if is_obj {
                    boa_gc::write_barrier_raw(gc_box);
                }
            }
            return Self { ptr };
        }
        // SAFETY: `ptr` holds `Header` followed by at least `cap >= 1` writable `JsValue` slots.
        unsafe {
            ptr.as_ptr().write(Header { len: 1, cap });
            ptr.as_ptr().add(1).cast::<JsValue>().write(first);
        }
        Self { ptr }
    }

    /// Creates a `DenseElementVec` with space for at least `capacity` elements
    /// (`>= 1`) initialized with a clone of `first` at index `0`, adopting heap-owned
    /// uncounted-object storage without touching `JsObject` refcounts when `owner` is `Some`.
    #[inline]
    #[must_use]
    pub(crate) fn with_capacity_and_one_cloned_owned(
        capacity: usize,
        first: &JsValue,
        owner: Option<NonNull<u8>>,
    ) -> Self {
        let (ptr, cap) = Self::allocate_raw(capacity.max(1));
        if let Some(gc_box) = owner {
            let is_obj = first.is_object();
            let mut flags = HEAP_OWNED_BIT;
            if first.is_non_gc_owned() {
                flags |= HAS_NON_GC_OWNED_BIT;
            }
            // SAFETY: `ptr` holds `Header` followed by at least `cap >= 1` writable slots.
            unsafe {
                ptr.as_ptr().write(Header {
                    len: 1,
                    cap: cap | flags,
                });
                ptr.as_ptr()
                    .add(1)
                    .cast::<ManuallyDrop<JsValue>>()
                    .write(first.clone_uncounted_object_slot());
                if is_obj {
                    boa_gc::write_barrier_raw(gc_box);
                }
            }
            return Self { ptr };
        }
        // SAFETY: `ptr` holds `Header` followed by at least `cap >= 1` writable `JsValue` slots.
        unsafe {
            ptr.as_ptr().write(Header { len: 1, cap });
            ptr.as_ptr().add(1).cast::<JsValue>().write(first.clone());
        }
        Self { ptr }
    }

    /// Creates a `DenseElementVec` with space for at least `capacity` elements
    /// (`>= 1`) initialized with `first` at index `0`.
    #[inline]
    #[must_use]
    pub fn with_capacity_and_one(capacity: usize, first: JsValue) -> Self {
        Self::with_capacity_and_one_owned(capacity, first, None)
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
        let (len, raw_cap) = unsafe {
            let hdr = &*ptr.as_ptr();
            (hdr.len, hdr.cap)
        };
        let cap = raw_cap & CAP_MASK;
        if (raw_cap & HEAP_OWNED_BIT) != 0 {
            if len != 0 && (raw_cap & HAS_NON_GC_OWNED_BIT) != 0 {
                // SAFETY: `len` initialized slots sit after `Header`; `JsObject` edges are
                // uncounted, so only non-GC-owned (`JsString`/`JsSymbol`/`JsBigInt`) slots drop.
                unsafe {
                    let mut cur = ptr.as_ptr().add(1).cast::<JsValue>();
                    let end = cur.add(len);
                    while cur < end {
                        (*cur).drop_in_sweep();
                        cur = cur.add(1);
                    }
                }
            }
        } else if len != 0 {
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
        self.raw_cap() & CAP_MASK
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
        debug_assert!(
            !self.is_heap_owned(),
            "cannot take `&mut [JsValue]` of a heap-owned DenseElementVec"
        );
        let len = self.len();
        // SAFETY: `len` elements starting at `as_mut_ptr()` are initialized.
        unsafe { slice::from_raw_parts_mut(self.as_mut_ptr(), len) }
    }

    /// Returns the slots of the elements. A slot can move, but its value must not
    /// be replaced: a heap-owned vector counts only some of its references.
    #[inline]
    pub(crate) fn as_mut_slots(&mut self) -> &mut [ManuallyDrop<JsValue>] {
        let len = self.len();
        // SAFETY: `len` elements starting at `as_mut_ptr()` are initialized, and
        // `ManuallyDrop` has the layout of what it holds.
        unsafe { slice::from_raw_parts_mut(self.as_mut_ptr().cast(), len) }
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

    #[cold]
    #[inline(never)]
    fn grow_to_with_flags(&mut self, required: usize, extra_flags: usize) {
        let doubled = self.capacity().saturating_mul(2).max(4);
        self.reallocate_with_flags(required.max(doubled), extra_flags);
    }

    fn reallocate(&mut self, min_cap: usize) {
        self.reallocate_with_flags(min_cap, 0);
    }

    fn reallocate_with_flags(&mut self, min_cap: usize, extra_flags: usize) {
        let old_ptr = self.ptr;
        let len = self.len();
        let old_raw_cap = self.raw_cap();
        let old_cap = old_raw_cap & CAP_MASK;
        let flags = (old_raw_cap & FLAGS_MASK) | extra_flags;
        let (new_ptr, new_cap) = Self::allocate_raw(min_cap);
        // SAFETY: Both pointers are disjoint; `new_ptr` holds at least `len` elements.
        // Ownership of `len` `JsValue` elements moves bitwise from `old_ptr` to `new_ptr`.
        unsafe {
            new_ptr.as_ptr().write(Header {
                len,
                cap: new_cap | flags,
            });
            if len > 0 {
                let src = old_ptr.as_ptr().add(1).cast::<JsValue>();
                let dst = new_ptr.as_ptr().add(1).cast::<JsValue>();
                ptr::copy_nonoverlapping(src, dst, len);
            }
            self.ptr = new_ptr;
            Self::deallocate_raw(old_ptr, old_cap);
        }
    }

    /// Overwrites the initialized element at `index` by cloning `value` directly without touching
    /// `JsObject` reference counts when `owner` is `Some`.
    #[inline]
    pub(crate) fn set_element_cloned(
        &mut self,
        index: usize,
        value: &JsValue,
        owner: Option<NonNull<u8>>,
    ) {
        assert!(
            index < self.len(),
            "DenseElementVec::set_element_cloned index out of bounds"
        );
        if let Some(gc_box) = owner {
            debug_assert!(self.is_heap_owned());
            let is_obj = value.is_object();
            let had_non_gc_owned = self.has_non_gc_owned();
            if value.is_non_gc_owned() {
                // SAFETY: `index < self.len()` implies `self.ptr` is allocated and writable.
                unsafe { (*self.ptr.as_ptr()).cap |= HAS_NON_GC_OWNED_BIT };
            }
            let new_slot = value.clone_uncounted_object_slot();
            // SAFETY: `index < self.len()` is initialized and uniquely borrowed.
            unsafe {
                let slot_md = self.as_mut_ptr().add(index).cast::<ManuallyDrop<JsValue>>();
                if had_non_gc_owned {
                    let mut old = slot_md.read();
                    slot_md.write(new_slot);
                    JsValue::drop_uncounted_object_slot(&mut old);
                } else {
                    slot_md.write(new_slot);
                }
                if is_obj {
                    boa_gc::write_barrier_raw(gc_box);
                }
            }
        } else {
            debug_assert!(!self.is_heap_owned());
            // SAFETY: `index < self.len()` is initialized.
            unsafe { *self.as_mut_ptr().add(index) = value.clone() };
        }
    }

    /// Appends `value` to the back of the vector, maintaining heap-owned uncounted-`JsObject`
    /// and generational write-barrier invariants when `owner` is `Some`.
    /// Appends a clone of `value` directly without touching `JsObject` reference counts when
    /// `owner` is `Some`.
    #[inline]
    pub(crate) fn push_element_cloned(&mut self, value: &JsValue, owner: Option<NonNull<u8>>) {
        let len = self.len();
        if let Some(gc_box) = owner {
            if len == self.capacity() {
                self.grow_to_with_flags(len + 1, HEAP_OWNED_BIT);
            }
            debug_assert!(self.is_heap_owned());
            let is_obj = value.is_object();
            if value.is_non_gc_owned() {
                // SAFETY: `len < capacity()` guarantees `self.ptr` is allocated and writable.
                unsafe { (*self.ptr.as_ptr()).cap |= HAS_NON_GC_OWNED_BIT };
            }
            // SAFETY: `len < capacity()`.
            unsafe {
                self.as_mut_ptr()
                    .add(len)
                    .cast::<ManuallyDrop<JsValue>>()
                    .write(value.clone_uncounted_object_slot());
                (*self.ptr.as_ptr()).len = len + 1;
                if is_obj {
                    boa_gc::write_barrier_raw(gc_box);
                }
            }
        } else {
            self.push(value.clone());
        }
    }

    /// Appends an element to the back of the vector.
    #[inline]
    pub fn push(&mut self, value: JsValue) {
        debug_assert!(
            !self.is_heap_owned(),
            "use push_element on heap-owned DenseElementVec"
        );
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
            let slot = self.as_ptr().add(new_len);
            if self.is_heap_owned() {
                Some(JsValue::take_from_uncounted_object_slot(
                    slot.cast::<ManuallyDrop<JsValue>>().read(),
                ))
            } else {
                Some(slot.read())
            }
        }
    }

    /// Inserts an element at `index`, shifting elements after it to the right.
    pub fn insert(&mut self, index: usize, value: JsValue) {
        debug_assert!(!self.is_heap_owned());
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
            let value = if self.is_heap_owned() {
                JsValue::take_from_uncounted_object_slot(p.cast::<ManuallyDrop<JsValue>>().read())
            } else {
                p.read()
            };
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
                if self.is_heap_owned() {
                    if self.has_non_gc_owned() {
                        let base = self.as_mut_ptr().cast::<ManuallyDrop<JsValue>>();
                        for i in new_len..len {
                            JsValue::drop_uncounted_object_slot(&mut *base.add(i));
                        }
                    }
                } else {
                    let tail = ptr::slice_from_raw_parts_mut(
                        self.as_mut_ptr().add(new_len),
                        len - new_len,
                    );
                    ptr::drop_in_place(tail);
                }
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
        debug_assert!(!self.is_heap_owned());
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

    /// Overwrites `start..kept` and extends up to `new_len` with clones of `value`, maintaining
    /// heap-owned uncounted-`JsObject` and write-barrier invariants when `owner` is `Some`.
    pub(crate) fn fill_element_range(
        &mut self,
        start: usize,
        kept: usize,
        new_len: usize,
        value: &JsValue,
        owner: Option<NonNull<u8>>,
    ) {
        if let Some(gc_box) = owner {
            let len = self.len();
            if new_len > self.capacity() {
                self.grow_to_with_flags(new_len, HEAP_OWNED_BIT);
            }
            debug_assert!(self.is_heap_owned());
            let is_obj = value.is_object();
            let had_non_gc_owned = self.has_non_gc_owned();
            if value.is_non_gc_owned() {
                // SAFETY: `new_len > 0` guarantees `self.ptr` is allocated and writable.
                unsafe { (*self.ptr.as_ptr()).cap |= HAS_NON_GC_OWNED_BIT };
            }
            // SAFETY: `start <= kept <= len <= new_len <= capacity()`.
            unsafe {
                let base = self.as_mut_ptr().cast::<ManuallyDrop<JsValue>>();
                for i in start..kept {
                    let slot_md = base.add(i);
                    let new_slot = value.clone_uncounted_object_slot();
                    if had_non_gc_owned {
                        let mut old = slot_md.read();
                        slot_md.write(new_slot);
                        JsValue::drop_uncounted_object_slot(&mut old);
                    } else {
                        slot_md.write(new_slot);
                    }
                }
                for i in len..new_len {
                    base.add(i).write(value.clone_uncounted_object_slot());
                    (*self.ptr.as_ptr()).len = i + 1;
                }
                if is_obj {
                    boa_gc::write_barrier_raw(gc_box);
                }
            }
        } else {
            debug_assert!(!self.is_heap_owned());
            self.as_mut_slice()[start..kept].fill(value.clone());
            self.resize(new_len, value.clone());
        }
    }

    /// Appends clones of all elements from `other`.
    pub fn extend_from_slice(&mut self, other: &[JsValue]) {
        debug_assert!(!self.is_heap_owned());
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
        // SAFETY: Moves `tail_len` initialized `JsValue` elements into `ptr`, re-acquiring counted
        // `JsObject` references when splitting off from a heap-owned vector.
        unsafe {
            ptr.as_ptr().write(Header { len: tail_len, cap });
            let src = self.as_ptr().add(at);
            let dst = ptr.as_ptr().add(1).cast::<JsValue>();
            if self.is_heap_owned() {
                let src_md = src.cast::<ManuallyDrop<JsValue>>();
                for i in 0..tail_len {
                    dst.add(i).write(JsValue::take_from_uncounted_object_slot(
                        src_md.add(i).read(),
                    ));
                }
            } else {
                ptr::copy_nonoverlapping(src, dst, tail_len);
            }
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
        let raw_cap = self.raw_cap();
        let cap = raw_cap & CAP_MASK;
        if len > 0 {
            if (raw_cap & HEAP_OWNED_BIT) != 0 {
                if (raw_cap & HAS_NON_GC_OWNED_BIT) != 0 {
                    let base = self.as_mut_ptr().cast::<ManuallyDrop<JsValue>>();
                    for i in 0..len {
                        // SAFETY: `i < len` is initialized and will not be accessed again.
                        unsafe { JsValue::drop_uncounted_object_slot(&mut *base.add(i)) };
                    }
                }
            } else {
                // SAFETY: `0..len` are initialized and will not be accessed again.
                unsafe {
                    let slice = ptr::slice_from_raw_parts_mut(self.as_mut_ptr(), len);
                    ptr::drop_in_place(slice);
                }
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
    raw_cap: usize,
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
            let slot = unsafe { self.ptr.as_ptr().add(1).cast::<JsValue>().add(self.index) };
            let value = if (self.raw_cap & HEAP_OWNED_BIT) != 0 {
                unsafe {
                    JsValue::take_from_uncounted_object_slot(
                        slot.cast::<ManuallyDrop<JsValue>>().read(),
                    )
                }
            } else {
                unsafe { slot.read() }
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
        let cap = self.raw_cap & CAP_MASK;
        if rem > 0 {
            if (self.raw_cap & HEAP_OWNED_BIT) != 0 {
                if (self.raw_cap & HAS_NON_GC_OWNED_BIT) != 0 {
                    // SAFETY: `self.index..self.len` are initialized and unyielded.
                    unsafe {
                        let base = self
                            .ptr
                            .as_ptr()
                            .add(1)
                            .cast::<ManuallyDrop<JsValue>>()
                            .add(self.index);
                        for i in 0..rem {
                            JsValue::drop_uncounted_object_slot(&mut *base.add(i));
                        }
                    }
                }
            } else {
                // SAFETY: `self.index..self.len` are initialized and unyielded.
                unsafe {
                    let ptr = self.ptr.as_ptr().add(1).cast::<JsValue>().add(self.index);
                    ptr::drop_in_place(ptr::slice_from_raw_parts_mut(ptr, rem));
                }
            }
        }
        if cap != 0 {
            // SAFETY: `cap != 0` guarantees `self.ptr` was allocated by `allocate_raw`.
            unsafe { DenseElementVec::deallocate_raw(self.ptr, cap) };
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
            raw_cap: vec.raw_cap(),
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
