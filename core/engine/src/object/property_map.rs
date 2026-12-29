use super::{
    DenseElementVec, DenseI32Vec, JsPrototype, ObjectStorage, PropertyDescriptor, PropertyKey,
    shape::{
        ChangeTransitionAction, ObjectShape, RootShape, Shape, UniqueShape,
        property_table::PropertyTableInner,
        shared_shape::TransitionKey,
        slot::{Slot, SlotAttributes, SlotIndex},
    },
};
use crate::{
    Context, JsResult, JsValue,
    builtins::{Number, array::ArraySearch},
    property::PropertyDescriptorBuilder,
    vm::NATIVE_WORK_CHUNK,
};
use boa_gc::{Finalize, Trace};
use rustc_hash::FxHashMap;
use std::{
    collections::hash_map,
    fmt,
    iter::FusedIterator,
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
    ptr::{self, NonNull},
    rc::Rc,
    slice,
};
use thin_vec::ThinVec;

mod holey;
pub use holey::{HoleyElements, HoleyIter};

/// Sum native integer lanes with JavaScript's per-addition int32 truncation.
#[cfg(any(feature = "jit", test))]
#[allow(
    clippy::inline_always,
    reason = "vectorize the reduction using the selected CPU features"
)]
#[inline(always)]
pub(crate) fn wrapping_sum_i32<T: Copy + Into<i64>>(values: &[T], initial: i32) -> i32 {
    let mut sum = initial;
    for &value in values {
        sum = sum.wrapping_add(value.into() as i32);
    }
    sum
}

/// This represents all the indexed properties.
///
/// The index properties can be stored in three storage methods:
///
/// ## Dense Storage
///
/// Dense storage holds a contiguous array of properties where the index in the array is the key of the property.
/// Ordinary dense elements are data descriptors whose writable, configurable,
/// and enumerable fields are all `true`. A second compact form stores the
/// readonly, enumerable, configurable descriptors used by Web IDL snapshots.
///
/// Since we know the properties of the property descriptors (and they are all the same) we can omit it and just store only
/// the value field and construct the data property descriptor on demand.
///
/// ## Holey Storage
///
/// Holey storage is dense storage with a bitmap of the indices that hold a property. It stores elements
/// with small gaps between them, such as an array filled from its last element to its first.
///
/// ## Sparse Storage
///
/// This storage is used as a backup if the element keys are far apart or the property descriptors
/// are not data descriptors with a value field, writable field set to `true`, configurable field set to `true`, enumerable field set to `true`.
///
/// This method uses more space, since we also have to store the property descriptors, not just the value.
/// It is also slower because we need to do a hash lookup.
#[repr(align(8))]
struct AlignedBox<T>(T);

const TAG_MASK: usize = 0b111;
const TAG_DENSE_I32: usize = 0;
const TAG_DENSE_F64: usize = 1;
const TAG_DENSE_ELEMENT: usize = 2;
const TAG_DENSE_READONLY_ELEMENT: usize = 3;
const TAG_HOLEY_ELEMENT: usize = 4;
const TAG_SPARSE_ELEMENT: usize = 5;
const TAG_SPARSE_PROPERTY: usize = 6;
const TAG_SHARED_I32: usize = 7;

/// A literal's immutable initial elements. Each array either borrows a bounded
/// `'static` interned literal (`is_static == true`, zero RC traffic and trivial
/// GC drop) or owns one `Rc` reference until its first mutation.
#[repr(C, align(8))]
pub(crate) struct SharedI32 {
    values: DenseI32Vec,
    written: std::sync::atomic::AtomicBool,
    is_static: bool,
}

// SAFETY: `SharedI32::values` is immutable after construction (and backed by the
// process-global allocator when `is_static == true`), and `written` is atomic.
unsafe impl Send for SharedI32 {}
// SAFETY: Shared references only read `values` and perform atomic operations on `written`.
unsafe impl Sync for SharedI32 {}

/// Owning handle for a compiled constant integer array literal.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) enum SharedI32Handle {
    #[cfg(not(miri))]
    Static(&'static SharedI32),
    Rc(Rc<SharedI32>),
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl SharedI32Handle {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn instantiate(&self) -> (u32, IndexedProperties) {
        match self {
            #[cfg(not(miri))]
            Self::Static(shared) => {
                let len = shared.values.len() as u32;
                let storage = if shared.written.load(std::sync::atomic::Ordering::Relaxed) {
                    IndexedProperties::dense_i32(shared.values.clone())
                } else {
                    IndexedProperties::from_ptr_and_tag(
                        NonNull::from(*shared).cast(),
                        TAG_SHARED_I32,
                    )
                };
                (len, storage)
            }
            Self::Rc(rc) => rc.instantiate(),
        }
    }
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl SharedI32 {
    pub(crate) fn new(values: &[i32]) -> Self {
        Self {
            values: DenseI32Vec::from_slice(values),
            written: std::sync::atomic::AtomicBool::new(false),
            is_static: false,
        }
    }

    /// Interns short constant integer array literals (`1..=32` elements) into a bounded
    /// process-global `'static` pool (at most 256 unique slices, ~40 `KiB` upper bound),
    /// falling back to `Rc<SharedI32>` for longer slices or when the pool is full.
    pub(crate) fn intern_or_rc(values: &[i32]) -> SharedI32Handle {
        #[cfg(not(miri))]
        {
            use std::sync::{OnceLock, RwLock};
            const MAX_INTERNED_LEN: usize = 32;
            const MAX_INTERNED_ENTRIES: usize = 256;
            static POOL: OnceLock<RwLock<FxHashMap<&'static [i32], &'static SharedI32>>> =
                OnceLock::new();

            if !values.is_empty() && values.len() <= MAX_INTERNED_LEN {
                let pool = POOL.get_or_init(|| RwLock::new(FxHashMap::default()));
                if let Ok(guard) = pool.read()
                    && let Some(&entry) = guard.get(values)
                {
                    return SharedI32Handle::Static(entry);
                }
                if let Ok(mut guard) = pool.write() {
                    if let Some(&entry) = guard.get(values) {
                        return SharedI32Handle::Static(entry);
                    }
                    if guard.len() < MAX_INTERNED_ENTRIES {
                        let leaked: &'static SharedI32 = Box::leak(Box::new(Self {
                            values: DenseI32Vec::from_slice_static(values),
                            written: std::sync::atomic::AtomicBool::new(false),
                            is_static: true,
                        }));
                        guard.insert(leaked.values.as_slice(), leaked);
                        return SharedI32Handle::Static(leaked);
                    }
                }
            }
        }
        SharedI32Handle::Rc(Rc::new(Self::new(values)))
    }

    /// After the first mutation at this literal site, subsequent arrays
    /// start with private storage so generated stores can update it directly.
    #[inline]
    pub(crate) fn instantiate(self: &Rc<Self>) -> (u32, IndexedProperties) {
        let len = self.values.len() as u32;
        let storage = if self.written.load(std::sync::atomic::Ordering::Relaxed) {
            IndexedProperties::dense_i32(self.values.clone())
        } else {
            let ptr = NonNull::new(Rc::into_raw(self.clone()).cast_mut()).expect("Rc is non-null");
            IndexedProperties::from_ptr_and_tag(ptr.cast(), TAG_SHARED_I32)
        };
        (len, storage)
    }
}

const _: () = {
    assert!(size_of::<DenseI32Vec>() == size_of::<NonNull<u8>>());
    assert!(align_of::<DenseI32Vec>() == align_of::<NonNull<u8>>());
    assert!(size_of::<ThinVec<f64>>() == size_of::<NonNull<u8>>());
    assert!(align_of::<ThinVec<f64>>() == align_of::<NonNull<u8>>());
    assert!(size_of::<DenseElementVec>() == size_of::<NonNull<u8>>());
    assert!(align_of::<DenseElementVec>() == align_of::<NonNull<u8>>());
    assert!(align_of::<AlignedBox<HoleyElements>>() >= 8);
    assert!(align_of::<AlignedBox<FxHashMap<u32, JsValue>>>() >= 8);
    assert!(align_of::<AlignedBox<FxHashMap<u32, PropertyDescriptor>>>() >= 8);
};

/// Mutable borrow guard for a pointer-tagged dense vector inside [`IndexedProperties`].
///
/// Untags the pointer on entry and writes the (possibly reallocated) pointer back with `TAG`
/// on drop, including during unwind.
pub(crate) struct TaggedMut<'a, T, const TAG: usize> {
    slot: &'a mut NonNull<u8>,
    value: ManuallyDrop<T>,
}

impl<T, const TAG: usize> Deref for TaggedMut<'_, T, TAG> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<T, const TAG: usize> DerefMut for TaggedMut<'_, T, TAG> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.value
    }
}

impl<T, const TAG: usize> Drop for TaggedMut<'_, T, TAG> {
    #[inline]
    fn drop(&mut self) {
        debug_assert_eq!(size_of::<T>(), size_of::<NonNull<u8>>());
        // SAFETY: `T` is a single non-null 8-byte-aligned pointer (`ThinVec<f64>` or `DenseElementVec`).
        let ptr: NonNull<u8> = unsafe { std::mem::transmute_copy(&*self.value) };
        debug_assert_eq!(ptr.addr().get() & TAG_MASK, 0);
        // SAFETY: Re-applying `TAG` to an aligned non-null pointer keeps it non-null and preserves provenance.
        *self.slot = unsafe { NonNull::new_unchecked(ptr.as_ptr().map_addr(|a| a | TAG)) };
    }
}

/// Borrowed view of an [`IndexedProperties`] storage representation.
pub(crate) enum IndexedPropertiesRef<'a> {
    DenseI32(&'a DenseI32Vec),
    DenseF64(&'a [f64]),
    DenseElement(&'a [JsValue]),
    DenseReadOnlyElement(&'a [JsValue]),
    HoleyElement(&'a HoleyElements),
    SparseElement(&'a FxHashMap<u32, JsValue>),
    SparseProperty(&'a FxHashMap<u32, PropertyDescriptor>),
}

/// Mutably borrowed view of an [`IndexedProperties`] storage representation.
pub(crate) enum IndexedPropertiesMut<'a> {
    DenseI32(&'a mut DenseI32Vec),
    DenseF64(TaggedMut<'a, ThinVec<f64>, TAG_DENSE_F64>),
    DenseElement(TaggedMut<'a, DenseElementVec, TAG_DENSE_ELEMENT>),
    DenseReadOnlyElement(TaggedMut<'a, DenseElementVec, TAG_DENSE_READONLY_ELEMENT>),
    HoleyElement(&'a mut HoleyElements),
    SparseElement(&'a mut FxHashMap<u32, JsValue>),
    SparseProperty(&'a mut FxHashMap<u32, PropertyDescriptor>),
}

impl IndexedPropertiesMut<'_> {
    fn truncate_dense(self, len: usize) {
        match self {
            Self::DenseI32(vec) => vec.truncate(len),
            Self::DenseF64(mut vec) => vec.truncate(len),
            Self::DenseElement(mut vec) => vec.truncate(len),
            Self::DenseReadOnlyElement(mut vec) => vec.truncate(len),
            _ => unreachable!("dense storage"),
        }
    }
}

/// Compact 8-byte pointer-tagged representation of all indexed properties of an object.
///
/// Low 3 bits store the variant tag (`0..=7`); all backing allocations are at least 8-byte aligned:
/// - `0`: `DenseI32(DenseI32Vec)` (untagged; default empty sentinel needs zero heap allocation).
/// - `1`: `DenseF64(ThinVec<f64>)`
/// - `2`: `DenseElement(DenseElementVec)`
/// - `3`: `DenseReadOnlyElement(DenseElementVec)`
/// - `4`: `HoleyElement(Box<AlignedBox<HoleyElements>>)`
/// - `5`: `SparseElement(Box<AlignedBox<FxHashMap<u32, JsValue>>>)`
/// - `6`: `SparseProperty(Box<AlignedBox<FxHashMap<u32, PropertyDescriptor>>>)`
/// - `7`: `Rc<SharedI32>`
#[repr(transparent)]
pub struct IndexedProperties {
    raw: NonNull<u8>,
}

impl IndexedProperties {
    #[inline]
    fn from_ptr_and_tag(ptr: NonNull<u8>, tag: usize) -> Self {
        debug_assert_eq!(ptr.addr().get() & TAG_MASK, 0);
        debug_assert!(tag <= TAG_SHARED_I32);
        // SAFETY: Tagging an aligned non-null pointer keeps it non-null and preserves provenance.
        let raw = unsafe { NonNull::new_unchecked(ptr.as_ptr().map_addr(|a| a | tag)) };
        Self { raw }
    }

    fn shared_values(&self) -> &SharedI32 {
        assert_eq!(self.tag(), TAG_SHARED_I32);
        // SAFETY: This tagged value owns an Rc and remains borrowed.
        unsafe { self.untagged_ptr().cast::<SharedI32>().as_ref() }
    }

    #[cold]
    fn detach_shared_i32(&mut self) {
        let shared = self.shared_values();
        shared
            .written
            .store(true, std::sync::atomic::Ordering::Relaxed);
        *self = Self::dense_i32(shared.values.clone());
    }

    /// # Safety
    /// The caller must own a shared integer array reference and must never
    /// access or drop this storage again.
    unsafe fn drop_shared_i32(&mut self) {
        debug_assert_eq!(self.tag(), TAG_SHARED_I32);
        let ptr = self.untagged_ptr().cast::<SharedI32>();
        // SAFETY: `TAG_SHARED_I32` points to either a `'static` interned `SharedI32`
        // (`is_static == true`) or an `Rc<SharedI32>` owned by this storage.
        if !unsafe { ptr.as_ref() }.is_static {
            // SAFETY: The caller releases exactly the reference from Rc::into_raw.
            unsafe { Rc::decrement_strong_count(ptr.as_ptr()) };
        }
    }

    #[inline]
    pub(crate) fn dense_i32(vec: DenseI32Vec) -> Self {
        // SAFETY: `DenseI32Vec` is `#[repr(transparent)]` around an 8-byte-aligned `NonNull`.
        let ptr: NonNull<u8> = unsafe { std::mem::transmute(vec) };
        debug_assert_eq!(ptr.addr().get() & TAG_MASK, 0);
        Self { raw: ptr }
    }

    #[inline]
    pub(crate) fn dense_f64(vec: ThinVec<f64>) -> Self {
        // SAFETY: `ThinVec<f64>` is a single 8-byte-aligned `NonNull` pointer.
        let ptr: NonNull<u8> = unsafe { std::mem::transmute(vec) };
        Self::from_ptr_and_tag(ptr, TAG_DENSE_F64)
    }

    #[inline]
    pub(crate) fn dense_element(vec: DenseElementVec) -> Self {
        // SAFETY: `DenseElementVec` is `#[repr(transparent)]` around an 8-byte-aligned `NonNull`.
        let ptr: NonNull<u8> = unsafe { std::mem::transmute(vec) };
        Self::from_ptr_and_tag(ptr, TAG_DENSE_ELEMENT)
    }

    #[inline]
    pub(crate) fn dense_readonly_element(vec: DenseElementVec) -> Self {
        // SAFETY: `DenseElementVec` is `#[repr(transparent)]` around an 8-byte-aligned `NonNull`.
        let ptr: NonNull<u8> = unsafe { std::mem::transmute(vec) };
        Self::from_ptr_and_tag(ptr, TAG_DENSE_READONLY_ELEMENT)
    }

    #[inline]
    pub(crate) fn holey_element(elements: HoleyElements) -> Self {
        let ptr = NonNull::from(Box::leak(Box::new(AlignedBox(elements)))).cast::<u8>();
        Self::from_ptr_and_tag(ptr, TAG_HOLEY_ELEMENT)
    }

    #[inline]
    pub(crate) fn sparse_element(map: FxHashMap<u32, JsValue>) -> Self {
        let ptr = NonNull::from(Box::leak(Box::new(AlignedBox(map)))).cast::<u8>();
        Self::from_ptr_and_tag(ptr, TAG_SPARSE_ELEMENT)
    }

    #[inline]
    pub(crate) fn sparse_property(map: FxHashMap<u32, PropertyDescriptor>) -> Self {
        let ptr = NonNull::from(Box::leak(Box::new(AlignedBox(map)))).cast::<u8>();
        Self::from_ptr_and_tag(ptr, TAG_SPARSE_PROPERTY)
    }

    #[inline]
    fn tag(&self) -> usize {
        self.raw.addr().get() & TAG_MASK
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn untagged_ptr(&self) -> NonNull<u8> {
        // SAFETY: Clearing the low 3 tag bits restores the original aligned non-null pointer.
        unsafe { NonNull::new_unchecked(self.raw.as_ptr().map_addr(|a| a & !TAG_MASK)) }
    }

    #[inline]
    pub(crate) fn as_ref(&self) -> IndexedPropertiesRef<'_> {
        match self.tag() {
            TAG_SHARED_I32 => IndexedPropertiesRef::DenseI32(&self.shared_values().values),
            TAG_DENSE_I32 => {
                // SAFETY: Tag 0 guarantees `self.raw` is an untagged `DenseI32Vec`.
                IndexedPropertiesRef::DenseI32(unsafe {
                    &*ptr::from_ref(self).cast::<DenseI32Vec>()
                })
            }
            TAG_DENSE_F64 => {
                // SAFETY: Tag 1 guarantees `untagged_ptr()` is a live `ThinVec<f64>` header whose
                // slice remains immutably borrowed for the lifetime of `&self`.
                let vec: ManuallyDrop<ThinVec<f64>> =
                    unsafe { std::mem::transmute(self.untagged_ptr()) };
                let s = unsafe { slice::from_raw_parts(vec.as_ptr(), vec.len()) };
                IndexedPropertiesRef::DenseF64(s)
            }
            TAG_DENSE_ELEMENT => {
                // SAFETY: Tag 2 guarantees `untagged_ptr()` is a live `DenseElementVec` header.
                let vec: ManuallyDrop<DenseElementVec> =
                    unsafe { std::mem::transmute(self.untagged_ptr()) };
                let s = unsafe { slice::from_raw_parts(vec.as_ptr(), vec.len()) };
                IndexedPropertiesRef::DenseElement(s)
            }
            TAG_DENSE_READONLY_ELEMENT => {
                // SAFETY: Tag 3 guarantees `untagged_ptr()` is a live `DenseElementVec` header.
                let vec: ManuallyDrop<DenseElementVec> =
                    unsafe { std::mem::transmute(self.untagged_ptr()) };
                let s = unsafe { slice::from_raw_parts(vec.as_ptr(), vec.len()) };
                IndexedPropertiesRef::DenseReadOnlyElement(s)
            }
            TAG_HOLEY_ELEMENT => {
                // SAFETY: Tag 4 guarantees `untagged_ptr()` points to a live `AlignedBox<HoleyElements>`.
                let aligned = unsafe {
                    self.untagged_ptr()
                        .cast::<AlignedBox<HoleyElements>>()
                        .as_ref()
                };
                IndexedPropertiesRef::HoleyElement(&aligned.0)
            }
            TAG_SPARSE_ELEMENT => {
                // SAFETY: Tag 5 guarantees `untagged_ptr()` points to a live `AlignedBox<FxHashMap<u32, JsValue>>`.
                let aligned = unsafe {
                    self.untagged_ptr()
                        .cast::<AlignedBox<FxHashMap<u32, JsValue>>>()
                        .as_ref()
                };
                IndexedPropertiesRef::SparseElement(&aligned.0)
            }
            TAG_SPARSE_PROPERTY => {
                // SAFETY: Tag 6 guarantees `untagged_ptr()` points to a live `AlignedBox<FxHashMap<u32, PropertyDescriptor>>`.
                let aligned = unsafe {
                    self.untagged_ptr()
                        .cast::<AlignedBox<FxHashMap<u32, PropertyDescriptor>>>()
                        .as_ref()
                };
                IndexedPropertiesRef::SparseProperty(&aligned.0)
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    pub(crate) fn as_mut(&mut self) -> IndexedPropertiesMut<'_> {
        if self.tag() == TAG_SHARED_I32 {
            self.detach_shared_i32();
        }
        let untagged = self.untagged_ptr();
        match self.tag() {
            TAG_DENSE_I32 => {
                // SAFETY: Tag 0 guarantees `self.raw` is an untagged `DenseI32Vec`.
                IndexedPropertiesMut::DenseI32(unsafe {
                    &mut *ptr::from_mut(self).cast::<DenseI32Vec>()
                })
            }
            TAG_DENSE_F64 => {
                // SAFETY: Tag 1 guarantees `untagged` is a live `ThinVec<f64>`.
                // `TaggedMut::drop` writes the (possibly updated) tagged pointer back to `self.raw`.
                let value: ManuallyDrop<ThinVec<f64>> = unsafe { std::mem::transmute(untagged) };
                IndexedPropertiesMut::DenseF64(TaggedMut {
                    slot: &mut self.raw,
                    value,
                })
            }
            TAG_DENSE_ELEMENT => {
                // SAFETY: Tag 2 guarantees `untagged` is a live `DenseElementVec`.
                let value: ManuallyDrop<DenseElementVec> = unsafe { std::mem::transmute(untagged) };
                IndexedPropertiesMut::DenseElement(TaggedMut {
                    slot: &mut self.raw,
                    value,
                })
            }
            TAG_DENSE_READONLY_ELEMENT => {
                // SAFETY: Tag 3 guarantees `untagged` is a live `DenseElementVec`.
                let value: ManuallyDrop<DenseElementVec> = unsafe { std::mem::transmute(untagged) };
                IndexedPropertiesMut::DenseReadOnlyElement(TaggedMut {
                    slot: &mut self.raw,
                    value,
                })
            }
            TAG_HOLEY_ELEMENT => {
                // SAFETY: Tag 4 guarantees `untagged` points to a live `AlignedBox<HoleyElements>`.
                let aligned = unsafe { untagged.cast::<AlignedBox<HoleyElements>>().as_mut() };
                IndexedPropertiesMut::HoleyElement(&mut aligned.0)
            }
            TAG_SPARSE_ELEMENT => {
                // SAFETY: Tag 5 guarantees `untagged` points to a live `AlignedBox<FxHashMap<u32, JsValue>>`.
                let aligned = unsafe {
                    untagged
                        .cast::<AlignedBox<FxHashMap<u32, JsValue>>>()
                        .as_mut()
                };
                IndexedPropertiesMut::SparseElement(&mut aligned.0)
            }
            TAG_SPARSE_PROPERTY => {
                // SAFETY: Tag 6 guarantees `untagged` points to a live `AlignedBox<FxHashMap<u32, PropertyDescriptor>>`.
                let aligned = unsafe {
                    untagged
                        .cast::<AlignedBox<FxHashMap<u32, PropertyDescriptor>>>()
                        .as_mut()
                };
                IndexedPropertiesMut::SparseProperty(&mut aligned.0)
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    pub(crate) fn as_dense_i32_mut(&mut self) -> Option<&mut DenseI32Vec> {
        if self.tag() == TAG_DENSE_I32 {
            // SAFETY: Tag 0 guarantees `self.raw` is an untagged `DenseI32Vec`.
            Some(unsafe { &mut *ptr::from_mut(self).cast::<DenseI32Vec>() })
        } else {
            None
        }
    }

    /// Returns the `boa_gc::raw` size class (`MIN_SIZE_CLASS..=MAX_SIZE_CLASS`) if this storage
    /// is a non-empty arena-backed `DenseI32Vec` or a heap-owned, non-GC-owned-free
    /// `DenseElementVec`, or `0` otherwise.
    #[inline]
    pub(super) fn clean_arena_raw_class(&self) -> usize {
        if self.is_empty_dense_i32() || self.tag() == TAG_SHARED_I32 {
            return 0;
        }
        self.clean_arena_raw_class_non_empty()
    }

    #[cold]
    #[inline(never)]
    fn clean_arena_raw_class_non_empty(&self) -> usize {
        match self.tag() {
            TAG_DENSE_I32 => {
                // SAFETY: Tag 0 guarantees `self.raw` is an untagged `DenseI32Vec`.
                let vec: ManuallyDrop<DenseI32Vec> = unsafe { std::mem::transmute(self.raw) };
                vec.clean_arena_raw_class()
            }
            TAG_DENSE_ELEMENT | TAG_DENSE_READONLY_ELEMENT => {
                // SAFETY: Tag 2/3 guarantees `untagged_ptr()` is a live `DenseElementVec`.
                let vec: ManuallyDrop<DenseElementVec> =
                    unsafe { std::mem::transmute(self.untagged_ptr()) };
                vec.clean_arena_raw_class()
            }
            _ => 0,
        }
    }

    /// Zero-dereference sweep deallocation for a clean arena-backed `DenseI32Vec` or
    /// `DenseElementVec` whose `boa_gc::raw` size class was cached on `ObjectStorage`.
    ///
    /// Kept `#[inline(never)]` so `finalize_and_drop_extended_in_sweep` stays a lean leaf-like
    /// fast path for ordinary objects with empty `indexed_properties` and tail-calls here when
    /// `clean_class != 0`.
    ///
    /// # Safety
    ///
    /// `class` must match `self.clean_arena_raw_class()`, `!boa_gc::finalizer_safe()`, and
    /// `self` must not be used or dropped afterwards.
    #[cfg(not(feature = "trace"))]
    #[inline(never)]
    pub(super) unsafe fn deallocate_clean_raw_in_sweep(
        &mut self,
        class: usize,
    ) -> boa_gc::DropStorage {
        #[cfg(debug_assertions)]
        {
            debug_assert!(!self.is_empty_dense_i32());
            match self.tag() {
                TAG_DENSE_I32 => {
                    let vec: ManuallyDrop<DenseI32Vec> = unsafe { std::mem::transmute(self.raw) };
                    vec.debug_assert_clean_arena_raw_class(class);
                }
                TAG_DENSE_ELEMENT | TAG_DENSE_READONLY_ELEMENT => {
                    let vec: ManuallyDrop<DenseElementVec> =
                        unsafe { std::mem::transmute(self.untagged_ptr()) };
                    vec.debug_assert_clean_arena_raw_class(class);
                }
                other => {
                    panic!("unexpected indexed_properties tag {other} with clean class {class}")
                }
            }
        }
        // SAFETY: Caller's invariant guarantees `untagged_ptr()` is a live `boa_gc::raw` slot of
        // `class` with no counted edges or non-GC-owned elements to drop.
        unsafe { boa_gc::raw::deallocate_class(self.untagged_ptr(), class) };
        boa_gc::DropStorage::Release
    }

    /// Drops non-GC shared integer indexed storage (`TAG_SHARED_I32`) inline during fused sweep,
    /// returning `true` if handled. (Arena-backed `DenseI32` is handled by the zero-dereference
    /// `deallocate_clean_raw_in_sweep` tail-call path.)
    ///
    /// # Safety
    ///
    /// If this returns `true`, `self` must not be used or dropped afterwards.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(super) unsafe fn try_drop_i32_in_sweep_fast(&mut self) -> bool {
        if self.tag() == TAG_SHARED_I32 {
            // SAFETY: `TAG_SHARED_I32` owns one `Rc<SharedI32>` ref with no GC refs.
            unsafe { self.drop_shared_i32() };
            true
        } else {
            false
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn trace_slow(&self, tracer: &mut boa_gc::Tracer) {
        match self.as_ref() {
            IndexedPropertiesRef::HoleyElement(elements) => {
                // SAFETY: Forwarding trace to holey storage.
                unsafe { Trace::trace(elements, tracer) };
            }
            IndexedPropertiesRef::SparseElement(map) => {
                for value in map.values() {
                    // SAFETY: Forwarding trace to each sparse value.
                    unsafe { Trace::trace(value, tracer) };
                }
            }
            IndexedPropertiesRef::SparseProperty(map) => {
                for descriptor in map.values() {
                    // SAFETY: Forwarding trace to each sparse descriptor.
                    unsafe { Trace::trace(descriptor, tracer) };
                }
            }
            IndexedPropertiesRef::DenseI32(_)
            | IndexedPropertiesRef::DenseF64(_)
            | IndexedPropertiesRef::DenseElement(_)
            | IndexedPropertiesRef::DenseReadOnlyElement(_) => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn trace_non_roots_slow(&self) {
        match self.as_ref() {
            IndexedPropertiesRef::HoleyElement(elements) => {
                // SAFETY: Forwarding trace_non_roots to holey storage.
                unsafe { Trace::trace_non_roots(elements) };
            }
            IndexedPropertiesRef::SparseElement(map) => {
                for value in map.values() {
                    // SAFETY: Forwarding trace_non_roots to each sparse value.
                    unsafe { Trace::trace_non_roots(value) };
                }
            }
            IndexedPropertiesRef::SparseProperty(map) => {
                for descriptor in map.values() {
                    // SAFETY: Forwarding trace_non_roots to each sparse descriptor.
                    unsafe { Trace::trace_non_roots(descriptor) };
                }
            }
            IndexedPropertiesRef::DenseI32(_)
            | IndexedPropertiesRef::DenseF64(_)
            | IndexedPropertiesRef::DenseElement(_)
            | IndexedPropertiesRef::DenseReadOnlyElement(_) => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    fn run_finalizer_slow(&self) {
        match self.as_ref() {
            IndexedPropertiesRef::HoleyElement(elements) => {
                Trace::run_finalizer(elements);
            }
            IndexedPropertiesRef::SparseElement(map) => {
                for value in map.values() {
                    Trace::run_finalizer(value);
                }
            }
            IndexedPropertiesRef::SparseProperty(map) => {
                for descriptor in map.values() {
                    Trace::run_finalizer(descriptor);
                }
            }
            IndexedPropertiesRef::DenseI32(_)
            | IndexedPropertiesRef::DenseF64(_)
            | IndexedPropertiesRef::DenseElement(_)
            | IndexedPropertiesRef::DenseReadOnlyElement(_) => unreachable!(),
        }
    }

    /// Whether this indexed property storage may contain GC-traced references.
    #[inline]
    pub(super) fn needs_trace(&self) -> bool {
        (TAG_DENSE_ELEMENT..TAG_SHARED_I32).contains(&self.tag())
    }

    /// Whether this indexed property storage is a non-dense variant (`HoleyElement`,
    /// `SparseElement`, or `SparseProperty`) whose `JsObject` edges remain ref-counted even on a
    /// heap-owned `Object`.
    #[inline]
    pub(super) fn is_non_dense_traced(&self) -> bool {
        (TAG_HOLEY_ELEMENT..=TAG_SPARSE_PROPERTY).contains(&self.tag())
    }

    /// Converts stack-owned (counted) `DenseElement` / `DenseReadOnlyElement` storage into
    /// heap-owned uncounted-`JsObject` storage once attached to a live `GcBox<VTableObject<T>>`.
    /// Returns `true` if any existing slot holds a `JsObject`.
    #[inline]
    pub(crate) fn adopt_into_gc_box(&mut self) -> bool {
        match self.tag() {
            TAG_DENSE_ELEMENT | TAG_DENSE_READONLY_ELEMENT => {
                // SAFETY: Tag guarantees `untagged_ptr()` is a live `DenseElementVec` whose header
                // pointer is not reallocated by `adopt_into_gc_box`.
                let mut vec: ManuallyDrop<DenseElementVec> =
                    unsafe { std::mem::transmute(self.untagged_ptr()) };
                vec.adopt_into_gc_box()
            }
            _ => false,
        }
    }

    /// Adopts `self` into `owner`'s `GcBox` (when `Some`) and fires the generational write barrier
    /// if any adopted `DenseElement` / `DenseReadOnlyElement` slot holds a `JsObject`.
    #[inline]
    pub(crate) fn adopt_into_gc_box_with_barrier(&mut self, owner: Option<NonNull<u8>>) {
        if let Some(gc_box) = owner
            && self.adopt_into_gc_box()
        {
            // SAFETY: `owner` is a live `GcBox<VTableObject<T>>`.
            unsafe { boa_gc::write_barrier_raw(gc_box) };
        }
    }

    /// Converts heap-owned `DenseElement` / `DenseReadOnlyElement` storage back into stack-owned
    /// (counted) storage before detaching it from its enclosing `GcBox` (e.g. `HoleyElements`).
    #[inline]
    pub(super) fn detach_from_gc_box(&mut self) {
        if matches!(self.tag(), TAG_DENSE_ELEMENT | TAG_DENSE_READONLY_ELEMENT) {
            // SAFETY: Tag guarantees `untagged_ptr()` is a live `DenseElementVec` whose header
            // pointer is not reallocated by `detach_from_gc_box`.
            let mut vec: ManuallyDrop<DenseElementVec> =
                unsafe { std::mem::transmute(self.untagged_ptr()) };
            vec.detach_from_gc_box();
        }
    }

    /// Whether this indexed property storage is an unallocated empty `DenseI32` (the default for
    /// ordinary objects without indexed properties).
    #[inline]
    pub(crate) fn is_empty_dense_i32(&self) -> bool {
        ptr::eq(self.raw.as_ptr(), DenseI32Vec::empty_header_ptr())
    }

    /// Whether dropping this indexed property storage is a guaranteed no-op (either an unallocated
    /// empty `DenseI32` or a `'static` interned `SharedI32`).
    #[inline]
    pub(crate) fn is_trivial_drop(&self) -> bool {
        if self.is_empty_dense_i32() {
            return true;
        }
        self.tag() == TAG_SHARED_I32 && self.shared_values().is_static
    }

    #[cfg(not(feature = "trace"))]
    #[inline(never)]
    unsafe fn finalize_and_drop_dense_elements(
        vec: DenseElementVec,
        cascade: &boa_gc::CascadeSink,
    ) {
        // SAFETY: Forwarded to caller's sweep contract.
        unsafe { vec.finalize_and_drop_in_sweep(cascade) };
    }

    #[cfg(not(feature = "trace"))]
    #[cold]
    #[inline(never)]
    unsafe fn finalize_and_drop_sparse(&mut self) {
        let untagged = self.untagged_ptr();
        match self.tag() {
            TAG_HOLEY_ELEMENT => {
                // SAFETY: Caller guarantees `self` will not be dropped again.
                let boxed =
                    unsafe { Box::from_raw(untagged.cast::<AlignedBox<HoleyElements>>().as_ptr()) };
                Trace::run_finalizer(&boxed.0);
                drop(boxed);
            }
            TAG_SPARSE_ELEMENT => {
                // SAFETY: Caller guarantees `self` will not be dropped again.
                let boxed = unsafe {
                    Box::from_raw(
                        untagged
                            .cast::<AlignedBox<FxHashMap<u32, JsValue>>>()
                            .as_ptr(),
                    )
                };
                for value in boxed.0.values() {
                    Trace::run_finalizer(value);
                }
                drop(boxed);
            }
            TAG_SPARSE_PROPERTY => {
                // SAFETY: Caller guarantees `self` will not be dropped again.
                let boxed = unsafe {
                    Box::from_raw(
                        untagged
                            .cast::<AlignedBox<FxHashMap<u32, PropertyDescriptor>>>()
                            .as_ptr(),
                    )
                };
                for descriptor in boxed.0.values() {
                    Trace::run_finalizer(descriptor);
                }
                drop(boxed);
            }
            _ => unreachable!("expected sparse indexed properties"),
        }
    }

    /// Finalizes GC references and drops non-GC resources in a single pass during fused
    /// non-resurrecting GC sweep (`!boa_gc::finalizer_safe()`) for non-empty storage.
    ///
    /// # Safety
    ///
    /// Must be called at most once, only when `!boa_gc::finalizer_safe()`, and `self`
    /// must not be used or dropped afterwards.
    #[cfg(not(feature = "trace"))]
    #[inline(never)]
    pub(super) unsafe fn finalize_and_drop_in_sweep_non_empty(
        &mut self,
        cascade: &boa_gc::CascadeSink,
    ) {
        let untagged = self.untagged_ptr();
        match self.tag() {
            // SAFETY: The shared vector owns no GC references and is dropped once.
            TAG_SHARED_I32 => unsafe { self.drop_shared_i32() },
            TAG_DENSE_I32 => {
                // SAFETY: `DenseI32` holds no GC references; free buffer once.
                drop(unsafe { std::mem::transmute::<NonNull<u8>, DenseI32Vec>(untagged) });
            }
            TAG_DENSE_F64 => {
                // SAFETY: `DenseF64` holds no GC references; free buffer once.
                drop(unsafe { std::mem::transmute::<NonNull<u8>, ThinVec<f64>>(untagged) });
            }
            TAG_DENSE_ELEMENT | TAG_DENSE_READONLY_ELEMENT => {
                // SAFETY: Forwarded to caller's contract.
                let vec: DenseElementVec = unsafe { std::mem::transmute(untagged) };
                unsafe { Self::finalize_and_drop_dense_elements(vec, cascade) };
            }
            TAG_HOLEY_ELEMENT | TAG_SPARSE_ELEMENT | TAG_SPARSE_PROPERTY => {
                // SAFETY: Forwarded to caller's contract.
                unsafe { self.finalize_and_drop_sparse() };
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn drop_non_empty(&mut self) {
        let untagged = self.untagged_ptr();
        match self.tag() {
            // SAFETY: The shared vector owns no GC references and is dropped once.
            TAG_SHARED_I32 => unsafe { self.drop_shared_i32() },
            TAG_DENSE_I32 => {
                drop(unsafe { std::mem::transmute::<NonNull<u8>, DenseI32Vec>(untagged) });
            }
            TAG_DENSE_F64 => {
                drop(unsafe { std::mem::transmute::<NonNull<u8>, ThinVec<f64>>(untagged) });
            }
            TAG_DENSE_ELEMENT | TAG_DENSE_READONLY_ELEMENT => {
                // SAFETY: The tag identifies a dense vector and ownership moves here.
                let vec: DenseElementVec = unsafe { std::mem::transmute(untagged) };
                #[cfg(not(feature = "trace"))]
                if !vec.is_heap_owned() && !vec.is_empty() && !boa_gc::finalizer_safe() {
                    for value in vec {
                        // SAFETY: Object edges are finalized. The iterator transfers each slot once.
                        unsafe { ManuallyDrop::new(value).drop_in_sweep() };
                    }
                    return;
                }
                drop(vec);
            }
            TAG_HOLEY_ELEMENT => {
                drop(unsafe {
                    Box::from_raw(untagged.cast::<AlignedBox<HoleyElements>>().as_ptr())
                });
            }
            TAG_SPARSE_ELEMENT => {
                drop(unsafe {
                    Box::from_raw(
                        untagged
                            .cast::<AlignedBox<FxHashMap<u32, JsValue>>>()
                            .as_ptr(),
                    )
                });
            }
            TAG_SPARSE_PROPERTY => {
                drop(unsafe {
                    Box::from_raw(
                        untagged
                            .cast::<AlignedBox<FxHashMap<u32, PropertyDescriptor>>>()
                            .as_ptr(),
                    )
                });
            }
            _ => unreachable!(),
        }
    }
}

impl fmt::Debug for IndexedProperties {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.as_ref() {
            IndexedPropertiesRef::DenseI32(v) => f.debug_tuple("DenseI32").field(v).finish(),
            IndexedPropertiesRef::DenseF64(v) => f.debug_tuple("DenseF64").field(&v).finish(),
            IndexedPropertiesRef::DenseElement(v) => {
                f.debug_tuple("DenseElement").field(&v).finish()
            }
            IndexedPropertiesRef::DenseReadOnlyElement(v) => {
                f.debug_tuple("DenseReadOnlyElement").field(&v).finish()
            }
            IndexedPropertiesRef::HoleyElement(v) => {
                f.debug_tuple("HoleyElement").field(v).finish()
            }
            IndexedPropertiesRef::SparseElement(v) => {
                f.debug_tuple("SparseElement").field(v).finish()
            }
            IndexedPropertiesRef::SparseProperty(v) => {
                f.debug_tuple("SparseProperty").field(v).finish()
            }
        }
    }
}

impl Drop for IndexedProperties {
    #[inline]
    fn drop(&mut self) {
        if !self.is_empty_dense_i32() {
            self.drop_non_empty();
        }
    }
}

impl Finalize for IndexedProperties {}

// SAFETY: `DenseI32` and `DenseF64` hold only primitive numbers and no GC pointers. All other
// variants trace and finalize every contained `JsValue` / `PropertyDescriptor` / `HoleyElements`.
unsafe impl Trace for IndexedProperties {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        match self.as_ref() {
            IndexedPropertiesRef::DenseI32(_) | IndexedPropertiesRef::DenseF64(_) => {}
            IndexedPropertiesRef::DenseElement(vec)
            | IndexedPropertiesRef::DenseReadOnlyElement(vec) => {
                let len = vec.len();
                if len > 0 {
                    if tracer.remaining_capacity() < len {
                        tracer.reserve(len);
                    }
                    let mut cursor = tracer.unchecked_cursor();
                    for value in vec {
                        if let Some(object) = value.as_object_borrowed() {
                            // SAFETY: Mark stack has capacity for at least `len` entries.
                            unsafe { object.trace_unchecked(&mut cursor) };
                        }
                    }
                    cursor.finish();
                }
            }
            _ => {
                // SAFETY: Forwarding trace to cold non-dense variants.
                unsafe { self.trace_slow(tracer) };
            }
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        match self.tag() {
            TAG_DENSE_I32 | TAG_DENSE_F64 | TAG_SHARED_I32 => {}
            TAG_DENSE_ELEMENT | TAG_DENSE_READONLY_ELEMENT => {
                // SAFETY: Tag guarantees `untagged_ptr()` is a live `DenseElementVec`.
                let vec: ManuallyDrop<DenseElementVec> =
                    unsafe { std::mem::transmute(self.untagged_ptr()) };
                if vec.is_heap_owned() {
                    return;
                }
                for value in vec.as_slice() {
                    // SAFETY: Forwarding trace_non_roots to each counted element.
                    unsafe { Trace::trace_non_roots(value) };
                }
            }
            _ => {
                // SAFETY: Forwarding trace_non_roots to cold non-dense variants.
                unsafe { self.trace_non_roots_slow() };
            }
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        match self.tag() {
            TAG_DENSE_I32 | TAG_DENSE_F64 | TAG_SHARED_I32 => {}
            TAG_DENSE_ELEMENT | TAG_DENSE_READONLY_ELEMENT => {
                // SAFETY: Tag guarantees `untagged_ptr()` is a live `DenseElementVec`.
                let vec: ManuallyDrop<DenseElementVec> =
                    unsafe { std::mem::transmute(self.untagged_ptr()) };
                if vec.is_heap_owned() {
                    return;
                }
                for value in vec.as_slice() {
                    Trace::run_finalizer(value);
                }
            }
            _ => self.run_finalizer_slow(),
        }
    }
}

impl Default for IndexedProperties {
    #[inline]
    fn default() -> Self {
        Self::dense_i32(DenseI32Vec::new())
    }
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl IndexedProperties {
    pub(crate) const JIT_TAG_MASK: i64 = TAG_MASK as i64;
    pub(crate) const JIT_PTR_MASK: i64 = !(TAG_MASK as i64);
    pub(crate) const JIT_SHARED_I32_TAG: i64 = TAG_SHARED_I32 as i64;
    pub(crate) const JIT_SHARED_I32_VALUES_OFFSET: usize = std::mem::offset_of!(SharedI32, values);
    pub(crate) const JIT_DENSE_I32_TAG: i64 = TAG_DENSE_I32 as i64;
    #[allow(
        dead_code,
        reason = "used in layout assertions and DenseF64 tag documentation"
    )]
    pub(crate) const JIT_DENSE_F64_TAG: i64 = TAG_DENSE_F64 as i64;
    pub(crate) const JIT_DENSE_ELEMENT_TAG: i64 = TAG_DENSE_ELEMENT as i64;
    pub(crate) const JIT_DENSE_READONLY_ELEMENT_TAG: i64 = TAG_DENSE_READONLY_ELEMENT as i64;
    /// Byte offset of `_len: usize` inside `thin_vec::Header`.
    pub(crate) const JIT_THIN_VEC_LEN_OFFSET: usize = 0;
    /// Byte offset of the first element inside `thin_vec::Header` (`{ _len: usize, _cap: usize }`).
    pub(crate) const JIT_THIN_VEC_DATA_OFFSET: usize = 2 * size_of::<usize>();
}

impl IndexedProperties {
    pub(crate) fn from_dense_js_value(elements: DenseElementVec) -> Self {
        if elements.is_empty() {
            return Self::default();
        }
        Self::dense_element(elements)
    }

    /// Take a dense prefix, retaining the compact storage used by numeric property writes.
    pub(crate) fn from_dense_prefix(
        elements: DenseElementVec,
        context: &mut Context,
    ) -> JsResult<Self> {
        let element_size = size_of::<JsValue>();
        let mut integers = true;
        for chunk in elements.chunks(NATIVE_WORK_CHUNK / element_size) {
            for (index, value) in chunk.iter().enumerate() {
                if integers && value.as_i32().is_some() {
                    continue;
                }
                if !value.is_number() {
                    context.charge_native_work(((index + 1) * element_size) as u64)?;
                    return Ok(Self::dense_element(elements));
                }
                integers = false;
            }
            context.charge_native_work(size_of_val(chunk) as u64)?;
        }

        // Keep the existing spare capacity for values after the hole.
        let capacity = elements.capacity();
        if integers {
            let numbers = Self::collect_numeric_prefix(
                elements,
                DenseI32Vec::with_capacity(capacity),
                |value| value.as_i32().expect("i32 prefix"),
                context,
            )?;
            Ok(Self::dense_i32(numbers))
        } else {
            let numbers = Self::collect_numeric_prefix(
                elements,
                ThinVec::with_capacity(capacity),
                |value| value.as_number().expect("numeric prefix"),
                context,
            )?;
            Ok(Self::dense_f64(numbers))
        }
    }

    fn collect_numeric_prefix<T, V: Extend<T>>(
        elements: DenseElementVec,
        mut result: V,
        unbox: impl Fn(&JsValue) -> T,
        context: &mut Context,
    ) -> JsResult<V> {
        let element_size = size_of::<JsValue>();
        let mut values = elements.into_iter();
        while values.len() != 0 {
            let count = values.len().min(NATIVE_WORK_CHUNK / element_size);
            context.charge_native_work((count * element_size) as u64)?;
            result.extend((&mut values).take(count).map(|value| unbox(&value)));
        }
        Ok(result)
    }

    /// Copy indexed data in `start..end` into a fresh zero-based store.
    /// The caller must exclude accessor descriptors and inherited reads.
    pub(crate) fn slice_data(
        &self,
        start: usize,
        end: usize,
        context: &mut Context,
    ) -> JsResult<Self> {
        match self.as_ref() {
            IndexedPropertiesRef::HoleyElement(values) => values.slice_data(start, end, context),
            IndexedPropertiesRef::SparseElement(values) => {
                Self::slice_sparse(values, start, end, context)
            }
            IndexedPropertiesRef::SparseProperty(_) => {
                unreachable!("indexed descriptors are observable")
            }
            _ => {
                let end = end.min(self.dense_len().expect("dense indexed properties"));
                if start >= end {
                    return Ok(Self::default());
                }
                self.slice_dense(start, end, context)
            }
        }
    }

    /// Copy a range already checked to be entirely covered by dense storage.
    pub(crate) fn slice_dense(
        &self,
        start: usize,
        end: usize,
        context: &mut Context,
    ) -> JsResult<Self> {
        let range = start..end;
        Ok(match self.as_ref() {
            IndexedPropertiesRef::DenseI32(values) => Self::dense_i32(Self::copy_dense_elements(
                &values[range],
                context,
                DenseI32Vec::with_capacity,
                DenseI32Vec::extend_from_slice,
            )?),
            IndexedPropertiesRef::DenseF64(values) => Self::dense_f64(Self::copy_dense_elements(
                &values[range],
                context,
                ThinVec::with_capacity,
                ThinVec::extend_from_slice,
            )?),
            IndexedPropertiesRef::DenseElement(values)
            | IndexedPropertiesRef::DenseReadOnlyElement(values) => {
                Self::dense_element(Self::copy_dense_elements(
                    &values[range],
                    context,
                    DenseElementVec::with_capacity,
                    DenseElementVec::extend_from_slice,
                )?)
            }
            _ => unreachable!("expected dense indexed properties"),
        })
    }

    fn copy_dense_elements<T, V>(
        elements: &[T],
        context: &mut Context,
        with_capacity: impl FnOnce(usize) -> V,
        mut extend: impl FnMut(&mut V, &[T]),
    ) -> JsResult<V> {
        let len = elements.len();
        let element_size = size_of::<T>();
        context.charge_native_work((len as u64).saturating_mul(element_size as u64))?;
        let mut result = with_capacity(len);
        if context.requires_execution_checkpoints() {
            for (i, chunk) in elements
                .chunks(NATIVE_WORK_CHUNK / element_size)
                .enumerate()
            {
                if i != 0 {
                    context.check_deadline_and_interrupt()?;
                }
                extend(&mut result, chunk);
            }
        } else {
            extend(&mut result, elements);
        }
        Ok(result)
    }

    fn slice_sparse(
        values: &FxHashMap<u32, JsValue>,
        start: usize,
        end: usize,
        context: &mut Context,
    ) -> JsResult<Self> {
        let mut copied = FxHashMap::default();
        let (start, end) = (start as u32, end as u32);
        let metered = context.requires_execution_checkpoints();
        let check_interval = NATIVE_WORK_CHUNK / 16;
        let mut last = 0;
        let mut copy = |key, value: &JsValue| {
            let index = key - start;
            last = last.max(index);
            copied.insert(index, value.clone());
        };

        // For a narrow interval it is cheaper to probe the keys directly
        // than to scan every bucket of the sparse table.
        let range = start..end;
        let count = range.len();
        context.charge_native_work((count.min(values.capacity()) as u64).saturating_mul(16))?;
        if count < values.capacity() {
            for (i, key) in range.enumerate() {
                if metered && i != 0 && i % check_interval == 0 {
                    context.check_deadline_and_interrupt()?;
                }
                if let Some(value) = values.get(&key) {
                    copy(key, value);
                }
            }
        } else {
            for (i, (&key, value)) in values.iter().enumerate() {
                if metered && i != 0 && i % check_interval == 0 {
                    context.check_deadline_and_interrupt()?;
                }
                if range.contains(&key) {
                    copy(key, value);
                }
            }
        }
        if copied.is_empty() {
            Ok(Self::default())
        } else {
            HoleyElements::from_sliced_sparse(copied, last as usize + 1, context)
        }
    }

    #[inline]
    fn property_simple_value(property: &PropertyDescriptor) -> Option<&JsValue> {
        if property.writable().unwrap_or(false)
            && property.enumerable().unwrap_or(false)
            && property.configurable().unwrap_or(false)
        {
            property.value()
        } else {
            None
        }
    }

    #[inline]
    fn property_readonly_value(property: &PropertyDescriptor) -> Option<&JsValue> {
        if !property.writable().unwrap_or(false)
            && property.enumerable().unwrap_or(false)
            && property.configurable().unwrap_or(false)
            && property.is_data_descriptor()
        {
            property.value()
        } else {
            None
        }
    }

    /// Get a property descriptor if it exists.
    fn get(&self, key: u32) -> Option<PropertyDescriptor> {
        let value = match self.as_ref() {
            IndexedPropertiesRef::DenseI32(vec) => vec.get(key as usize).copied()?.into(),
            IndexedPropertiesRef::DenseF64(vec) => vec.get(key as usize).copied()?.into(),
            IndexedPropertiesRef::DenseElement(vec) => vec.get(key as usize)?.clone(),
            IndexedPropertiesRef::DenseReadOnlyElement(vec) => {
                return Some(
                    PropertyDescriptorBuilder::new()
                        .writable(false)
                        .enumerable(true)
                        .configurable(true)
                        .value(vec.get(key as usize)?.clone())
                        .build(),
                );
            }
            IndexedPropertiesRef::HoleyElement(elements) => elements.get(key)?,
            IndexedPropertiesRef::SparseElement(map) => map.get(&key)?.clone(),
            IndexedPropertiesRef::SparseProperty(map) => return map.get(&key).cloned(),
        };

        Some(
            PropertyDescriptorBuilder::new()
                .writable(true)
                .enumerable(true)
                .configurable(true)
                .value(value)
                .build(),
        )
    }

    /// Reads an indexed data value directly without constructing a [`PropertyDescriptor`].
    ///
    /// Returns `Some(Some(value))` when found as a simple data property, `Some(None)` when
    /// definitely absent, or `None` when stored in `SparseProperty` (which may hold an accessor).
    #[inline]
    #[allow(
        clippy::option_option,
        reason = "found, absent and unknown are the three answers of this read"
    )]
    pub(crate) fn get_simple_value(&self, key: u32) -> Option<Option<JsValue>> {
        let value = match self.as_ref() {
            IndexedPropertiesRef::DenseI32(vec) => {
                vec.get(key as usize).copied().map(JsValue::from)
            }
            IndexedPropertiesRef::DenseF64(vec) => {
                vec.get(key as usize).copied().map(JsValue::from)
            }
            IndexedPropertiesRef::DenseElement(vec)
            | IndexedPropertiesRef::DenseReadOnlyElement(vec) => vec.get(key as usize).cloned(),
            IndexedPropertiesRef::HoleyElement(elements) => elements.get(key),
            IndexedPropertiesRef::SparseElement(map) => map.get(&key).cloned(),
            IndexedPropertiesRef::SparseProperty(_) => return None,
        };
        Some(value)
    }

    /// Helper function for converting from a dense storage type to sparse storage type.
    fn convert_dense_to_sparse<V>(vec: &mut V) -> FxHashMap<u32, PropertyDescriptor>
    where
        V: Default + IntoIterator,
        V::Item: Into<JsValue>,
    {
        let data = std::mem::take(vec);

        data.into_iter()
            .enumerate()
            .map(|(index, value)| {
                (
                    index as u32,
                    PropertyDescriptorBuilder::new()
                        .writable(true)
                        .enumerable(true)
                        .configurable(true)
                        .value(value.into())
                        .build(),
                )
            })
            .collect()
    }

    fn convert_dense_to_sparse_values<V>(vec: &mut V) -> FxHashMap<u32, JsValue>
    where
        V: Default + IntoIterator,
        V::Item: Into<JsValue>,
    {
        let data = std::mem::take(vec);

        data.into_iter()
            .enumerate()
            .map(|(index, value)| (index as u32, value.into()))
            .collect()
    }

    fn convert_readonly_dense_to_sparse(
        vec: &mut DenseElementVec,
    ) -> FxHashMap<u32, PropertyDescriptor> {
        std::mem::take(vec)
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                (
                    index as u32,
                    PropertyDescriptorBuilder::new()
                        .writable(false)
                        .enumerable(true)
                        .configurable(true)
                        .value(value)
                        .build(),
                )
            })
            .collect()
    }

    fn convert_to_sparse_and_insert(&mut self, key: u32, property: PropertyDescriptor) -> bool {
        let mut descriptors = match self.tag() {
            TAG_HOLEY_ELEMENT | TAG_SPARSE_ELEMENT => self.iter().collect(),
            _ => match self.as_mut() {
                IndexedPropertiesMut::DenseI32(vec) => Self::convert_dense_to_sparse(vec),
                IndexedPropertiesMut::DenseF64(mut vec) => Self::convert_dense_to_sparse(&mut *vec),
                IndexedPropertiesMut::DenseElement(mut vec) => {
                    Self::convert_dense_to_sparse(&mut *vec)
                }
                IndexedPropertiesMut::DenseReadOnlyElement(mut vec) => {
                    Self::convert_readonly_dense_to_sparse(&mut vec)
                }
                IndexedPropertiesMut::SparseProperty(map) => {
                    return map.insert(key, property).is_some();
                }
                IndexedPropertiesMut::HoleyElement(_) | IndexedPropertiesMut::SparseElement(_) => {
                    unreachable!()
                }
            },
        };

        let replaced = descriptors.insert(key, property).is_some();
        *self = Self::sparse_property(descriptors);
        replaced
    }

    /// Inserts a property descriptor with the specified key.
    fn insert(
        &mut self,
        key: u32,
        property: PropertyDescriptor,
        owner: Option<NonNull<u8>>,
    ) -> bool {
        if let Some(value) = Self::property_readonly_value(&property) {
            let start_readonly = match self.as_mut() {
                IndexedPropertiesMut::DenseI32(vec) if vec.is_empty() && key == 0 => true,
                IndexedPropertiesMut::DenseReadOnlyElement(mut vec) if key <= vec.len() as u32 => {
                    if key == vec.len() as u32 {
                        vec.push_element_cloned(value, owner);
                        return false;
                    }
                    vec.set_element_cloned(key as usize, value, owner);
                    return true;
                }
                _ => false,
            };
            if start_readonly {
                *self = Self::dense_readonly_element(
                    DenseElementVec::with_capacity_and_one_cloned_owned(1, value, owner),
                );
                return false;
            }
            return self.convert_to_sparse_and_insert(key, property);
        }

        let Some(value) = Self::property_simple_value(&property) else {
            return self.convert_to_sparse_and_insert(key, property);
        };

        if let Some(replaced) = self.insert_dense(key, value, owner) {
            return replaced;
        }

        match self.tag() {
            // Creating a hole.
            TAG_DENSE_I32 | TAG_DENSE_F64 | TAG_DENSE_ELEMENT => {
                let len = self.dense_len().expect("dense storage");
                if HoleyElements::can_extend(len, len, key) {
                    let mut elements = HoleyElements::from_dense(std::mem::take(self));
                    elements.insert(key, value);
                    *self = Self::holey_element(elements);
                    return false;
                }
                let mut values = self.take_values();
                let replaced = values.insert(key, value.clone()).is_some();
                *self = Self::sparse_element(values);
                replaced
            }
            TAG_HOLEY_ELEMENT => {
                let IndexedPropertiesMut::HoleyElement(elements) = self.as_mut() else {
                    unreachable!()
                };
                if !HoleyElements::can_extend(elements.len(), elements.count(), key) {
                    let mut values = self.take_values();
                    let replaced = values.insert(key, value.clone()).is_some();
                    *self = Self::sparse_element(values);
                    return replaced;
                }
                let replaced = elements.insert(key, value);
                if elements.is_full() {
                    let mut dense = elements.take_dense();
                    dense.adopt_into_gc_box_with_barrier(owner);
                    *self = dense;
                }
                replaced
            }
            TAG_DENSE_READONLY_ELEMENT => self.convert_to_sparse_and_insert(key, property),
            TAG_SPARSE_ELEMENT => {
                let IndexedPropertiesMut::SparseElement(map) = self.as_mut() else {
                    unreachable!()
                };
                map.insert(key, value.clone()).is_some()
            }
            TAG_SPARSE_PROPERTY => {
                let IndexedPropertiesMut::SparseProperty(map) = self.as_mut() else {
                    unreachable!()
                };
                let descriptor = PropertyDescriptorBuilder::new()
                    .value(value.clone())
                    .writable(true)
                    .enumerable(true)
                    .configurable(true)
                    .build();
                map.insert(key, descriptor).is_some()
            }
            _ => unreachable!(),
        }
    }

    /// Insert a value into writable dense storage without creating a hole.
    ///
    /// Returns whether the value replaced another one, or `None` if the
    /// insertion needs another storage method.
    fn insert_dense(
        &mut self,
        key: u32,
        value: &JsValue,
        owner: Option<NonNull<u8>>,
    ) -> Option<bool> {
        enum Widen {
            I32ToF64(f64),
            I32ToElement,
            F64ToElement,
        }
        let widen = match self.as_mut() {
            // Fast Path: contiguous array access without creating holes.
            IndexedPropertiesMut::DenseI32(vec) if key <= vec.len() as u32 => {
                let len = vec.len() as u32;

                if let Some(val) = value.as_i32() {
                    // If the key is pointing one past the last element, we push it!
                    //
                    // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                    if key == len {
                        vec.push(val);
                        return Some(false);
                    }

                    // If the key points at an already taken index, set it.
                    vec[key as usize] = val;
                    return Some(true);
                }

                if let Some(num) = value.as_number() {
                    Widen::I32ToF64(num)
                } else {
                    Widen::I32ToElement
                }
            }
            IndexedPropertiesMut::DenseF64(mut vec) if key <= vec.len() as u32 => {
                let len = vec.len() as u32;

                if let Some(num) = value.as_number() {
                    // If the key is pointing one past the last element, we push it!
                    //
                    // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                    if key == len {
                        vec.push(num);
                        return Some(false);
                    }

                    // If the key points at an already taken index, swap and return it.
                    vec[key as usize] = num;
                    return Some(true);
                }

                Widen::F64ToElement
            }
            IndexedPropertiesMut::DenseElement(mut vec) if key <= vec.len() as u32 => {
                let len = vec.len() as u32;

                // If the key is pointing one past the last element, we push it!
                //
                // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                if key == len {
                    vec.push_element_cloned(value, owner);
                    return Some(false);
                }

                // If the key points at an already taken index, set it.
                vec.set_element_cloned(key as usize, value, owner);
                return Some(true);
            }
            _ => return None,
        };
        Some(match widen {
            Widen::I32ToF64(num) => self.widen_i32_to_f64_insert(key, num),
            Widen::I32ToElement => self.widen_i32_to_element_insert(key, value, owner),
            Widen::F64ToElement => self.widen_f64_to_element_insert(key, value, owner),
        })
    }

    /// The number of elements in writable dense storage.
    pub(crate) fn dense_len(&self) -> Option<usize> {
        match self.as_ref() {
            IndexedPropertiesRef::DenseI32(vec) => Some(vec.len()),
            IndexedPropertiesRef::DenseF64(vec) => Some(vec.len()),
            IndexedPropertiesRef::DenseElement(vec) => Some(vec.len()),
            _ => None,
        }
    }

    /// Read an element of writable dense storage.
    #[inline]
    fn dense_value(&self, key: u32) -> Option<JsValue> {
        match self.as_ref() {
            IndexedPropertiesRef::DenseI32(vec) => {
                vec.get(key as usize).copied().map(JsValue::from)
            }
            IndexedPropertiesRef::DenseF64(vec) => {
                vec.get(key as usize).copied().map(JsValue::from)
            }
            IndexedPropertiesRef::DenseElement(vec) => vec.get(key as usize).cloned(),
            _ => None,
        }
    }

    /// Read a data property from storage other than writable dense storage.
    #[inline(never)]
    fn other_data_value(&self, key: u32) -> Option<JsValue> {
        match self.as_ref() {
            IndexedPropertiesRef::DenseReadOnlyElement(vec) => vec.get(key as usize).cloned(),
            IndexedPropertiesRef::HoleyElement(elements) => elements.get(key),
            IndexedPropertiesRef::SparseElement(map) => map.get(&key).cloned(),
            IndexedPropertiesRef::SparseProperty(map) => {
                let descriptor = map.get(&key)?;
                if descriptor.is_accessor_descriptor() {
                    None
                } else {
                    Some(descriptor.value().cloned().unwrap_or_default())
                }
            }
            IndexedPropertiesRef::DenseI32(_)
            | IndexedPropertiesRef::DenseF64(_)
            | IndexedPropertiesRef::DenseElement(_) => None,
        }
    }

    /// Replace a value in holey storage or a sparse map of values.
    #[inline(never)]
    fn replace_other(&mut self, key: u32, value: &JsValue) -> bool {
        match self.as_mut() {
            IndexedPropertiesMut::HoleyElement(elements) => elements.replace(key, value),
            IndexedPropertiesMut::SparseElement(map) => map
                .get_mut(&key)
                .map(|element| *element = value.clone())
                .is_some(),
            _ => false,
        }
    }

    /// Extend writable dense storage to `len` elements with a primitive.
    fn fill_dense(&mut self, len: usize) {
        match self.as_mut() {
            IndexedPropertiesMut::DenseI32(vec) => vec.resize(len, 0),
            IndexedPropertiesMut::DenseF64(mut vec) => vec.resize(len, 0.0),
            IndexedPropertiesMut::DenseElement(mut vec) => vec.resize(len, JsValue::new(0)),
            _ => unreachable!("writable dense storage"),
        }
    }

    /// Dense elements are configurable, so shrinking cannot partially fail.
    /// Other representations are left untouched for ordinary array deletion.
    #[inline]
    pub(crate) fn try_truncate_dense(&mut self, len: u32) -> bool {
        let Some(current) = self.dense_len() else {
            return false;
        };
        if current > len as usize {
            self.as_mut().truncate_dense(len as usize);
        }
        true
    }

    /// Delete indices at or above `len` in descending order. Only sparse
    /// descriptors can stop deletion. On failure, keep the highest blocking
    /// index and everything below it, and return that index.
    pub(crate) fn truncate(&mut self, len: u32, owner: Option<NonNull<u8>>) -> Result<(), u32> {
        match self.as_mut() {
            IndexedPropertiesMut::HoleyElement(elements) => {
                elements.truncate(len as usize);
            }
            IndexedPropertiesMut::SparseElement(map) => {
                map.retain(|&index, _| index < len);
                return Ok(());
            }
            IndexedPropertiesMut::SparseProperty(map) => {
                let blocked = map
                    .iter()
                    .filter_map(|(&index, desc)| {
                        (index >= len && !desc.expect_configurable()).then_some(index)
                    })
                    .max();
                if let Some(index) = blocked {
                    map.retain(|&key, _| key <= index);
                    return Err(index);
                }
                map.retain(|&index, _| index < len);
                return Ok(());
            }
            dense => {
                dense.truncate_dense(len as usize);
                return Ok(());
            }
        }
        self.normalize_holey(owner);
        Ok(())
    }

    /// Keep the most compact representation after removing holey elements.
    fn normalize_holey(&mut self, owner: Option<NonNull<u8>>) {
        let IndexedPropertiesMut::HoleyElement(elements) = self.as_mut() else {
            unreachable!("holey storage");
        };
        if elements.is_full() {
            let mut dense = elements.take_dense();
            dense.adopt_into_gc_box_with_barrier(owner);
            *self = dense;
        } else if !elements.is_dense_enough() {
            *self = Self::sparse_element(self.take_values());
        }
    }

    /// Replace an existing element of writable dense storage.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn replace_dense(&mut self, key: u32, value: &JsValue, owner: Option<NonNull<u8>>) -> bool {
        let index = key as usize;
        match self.as_mut() {
            IndexedPropertiesMut::DenseI32(vec) => {
                let Some(element) = vec.get_mut(index) else {
                    return false;
                };
                if let Some(value) = value.as_i32() {
                    *element = value;
                    return true;
                }
            }
            IndexedPropertiesMut::DenseF64(mut vec) => {
                let Some(element) = vec.get_mut(index) else {
                    return false;
                };
                if let Some(value) = value.as_number() {
                    *element = value;
                    return true;
                }
            }
            IndexedPropertiesMut::DenseElement(mut vec) => {
                if index >= vec.len() {
                    return false;
                }
                vec.set_element_cloned(index, value, owner);
                return true;
            }
            _ => return false,
        }
        self.promote_dense(index, value, owner);
        true
    }

    /// Store an in-range element that requires a wider dense representation.
    #[cold]
    fn promote_dense(&mut self, index: usize, value: &JsValue, owner: Option<NonNull<u8>>) {
        if let IndexedPropertiesRef::DenseI32(vec) = self.as_ref()
            && let Some(value) = value.as_number()
        {
            let mut vec: ThinVec<_> = vec.iter().copied().map(f64::from).collect();
            vec[index] = value;
            *self = Self::dense_f64(vec);
            return;
        }

        let mut vec = self
            .to_dense_values()
            .expect("promotion requires writable dense elements");
        if owner.is_some() {
            vec.mark_heap_owned_primitives();
        }
        vec.set_element_cloned(index, value, owner);
        *self = Self::dense_element(vec);
    }

    /// Copy the elements of writable dense storage.
    fn to_dense_values(&self) -> Option<DenseElementVec> {
        match self.as_ref() {
            IndexedPropertiesRef::DenseI32(vec) => {
                Some(vec.iter().copied().map(JsValue::from).collect())
            }
            IndexedPropertiesRef::DenseF64(vec) => {
                Some(vec.iter().copied().map(JsValue::from).collect())
            }
            IndexedPropertiesRef::DenseElement(vec) => Some(DenseElementVec::from_slice(vec)),
            _ => None,
        }
    }

    /// Take the values of dense or holey storage with writable elements.
    fn take_values(&mut self) -> FxHashMap<u32, JsValue> {
        match self.as_mut() {
            IndexedPropertiesMut::DenseI32(vec) => Self::convert_dense_to_sparse_values(vec),
            IndexedPropertiesMut::DenseF64(mut vec) => {
                Self::convert_dense_to_sparse_values(&mut *vec)
            }
            IndexedPropertiesMut::DenseElement(mut vec) => {
                Self::convert_dense_to_sparse_values(&mut *vec)
            }
            IndexedPropertiesMut::HoleyElement(elements) => elements.entries().collect(),
            _ => unreachable!("writable contiguous storage"),
        }
    }

    /// Removes a property descriptor with the specified key.
    fn remove(&mut self, key: u32, owner: Option<NonNull<u8>>) -> bool {
        let mut create_hole = false;
        let mut holey_removed = None;
        let mut replacement = None;
        match self.as_mut() {
            // Fast Paths: contiguous storage.
            //
            // If the key is pointing at the last element, then we pop it.
            IndexedPropertiesMut::DenseI32(vec) if (key + 1) == vec.len() as u32 => {
                vec.pop();
                return true;
            }
            // If the key is out of range then don't do anything.
            IndexedPropertiesMut::DenseI32(vec) if key >= vec.len() as u32 => return false,
            IndexedPropertiesMut::DenseF64(mut vec) if (key + 1) == vec.len() as u32 => {
                vec.pop();
                return true;
            }
            IndexedPropertiesMut::DenseF64(vec) if key >= vec.len() as u32 => return false,
            IndexedPropertiesMut::DenseElement(mut vec) if (key + 1) == vec.len() as u32 => {
                vec.pop();
                return true;
            }
            IndexedPropertiesMut::DenseElement(vec) if key >= vec.len() as u32 => return false,
            IndexedPropertiesMut::DenseReadOnlyElement(mut vec)
                if (key + 1) == vec.len() as u32 =>
            {
                vec.pop();
                return true;
            }
            IndexedPropertiesMut::DenseReadOnlyElement(vec) if key >= vec.len() as u32 => {
                return false;
            }
            IndexedPropertiesMut::HoleyElement(elements) => {
                holey_removed = Some(elements.remove(key));
            }
            // Slow Paths: non-contiguous storage.
            IndexedPropertiesMut::SparseElement(map) => return map.remove(&key).is_some(),
            IndexedPropertiesMut::SparseProperty(map) => return map.remove(&key).is_some(),
            IndexedPropertiesMut::DenseReadOnlyElement(mut vec) => {
                let mut descriptors = Self::convert_readonly_dense_to_sparse(&mut vec);
                let removed = descriptors.remove(&key).is_some();
                replacement = Some((Self::sparse_property(descriptors), removed));
            }
            // Creating a hole.
            IndexedPropertiesMut::DenseI32(_)
            | IndexedPropertiesMut::DenseF64(_)
            | IndexedPropertiesMut::DenseElement(_) => create_hole = true,
        }
        if create_hole {
            let mut elements = HoleyElements::from_dense(std::mem::take(self));
            let removed = elements.remove(key);
            *self = Self::holey_element(elements);
            removed
        } else if let Some((next, removed)) = replacement {
            *self = next;
            removed
        } else if let Some(removed) = holey_removed {
            self.normalize_holey(owner);
            removed
        } else {
            unreachable!()
        }
    }

    /// Check if we contain the key to a property descriptor.
    fn contains_key(&self, key: u32) -> bool {
        match self.as_ref() {
            IndexedPropertiesRef::DenseI32(vec) => (0..vec.len() as u32).contains(&key),
            IndexedPropertiesRef::DenseF64(vec) => (0..vec.len() as u32).contains(&key),
            IndexedPropertiesRef::DenseElement(vec)
            | IndexedPropertiesRef::DenseReadOnlyElement(vec) => {
                (0..vec.len() as u32).contains(&key)
            }
            IndexedPropertiesRef::HoleyElement(elements) => elements.contains(key),
            IndexedPropertiesRef::SparseElement(map) => map.contains_key(&key),
            IndexedPropertiesRef::SparseProperty(map) => map.contains_key(&key),
        }
    }

    #[cold]
    #[inline(never)]
    fn widen_i32_to_f64_insert(&mut self, key: u32, num: f64) -> bool {
        let Some(vec) = self.as_dense_i32_mut() else {
            unreachable!("expected DenseI32");
        };
        let len = vec.len();
        let mut new_vec = ThinVec::with_capacity((len + 1).max(4));
        let replaced = if len == 0 {
            new_vec.push(num);
            false
        } else {
            new_vec.extend(vec.iter().copied().map(f64::from));
            if key as usize == len {
                new_vec.push(num);
                false
            } else {
                new_vec[key as usize] = num;
                true
            }
        };
        // SAFETY: `DenseI32Vec::drop` cannot unwind; dropping `vec` directly and writing the
        // new tagged pointer avoids running the full `IndexedProperties::drop` match.
        unsafe {
            ptr::drop_in_place(vec);
            ptr::write(self, Self::dense_f64(new_vec));
        }
        replaced
    }

    #[inline(never)]
    fn widen_i32_to_element_insert(
        &mut self,
        key: u32,
        value: &JsValue,
        owner: Option<NonNull<u8>>,
    ) -> bool {
        let Some(vec) = self.as_dense_i32_mut() else {
            unreachable!("expected DenseI32");
        };
        let len = vec.len();
        let (new_vec, replaced) = if len == 0 {
            (
                DenseElementVec::with_capacity_and_one_cloned_owned(4, value, owner),
                false,
            )
        } else {
            let mut new_vec = DenseElementVec::with_capacity((len + 1).max(4));
            new_vec.extend(vec.iter().copied().map(JsValue::from));
            if owner.is_some() {
                new_vec.mark_heap_owned_primitives();
            }
            let replaced = if key as usize == len {
                new_vec.push_element_cloned(value, owner);
                false
            } else {
                new_vec.set_element_cloned(key as usize, value, owner);
                true
            };
            (new_vec, replaced)
        };
        // SAFETY: `DenseI32Vec::drop` cannot unwind; dropping `vec` directly and writing the
        // new tagged pointer avoids running the full `IndexedProperties::drop` match.
        unsafe {
            ptr::drop_in_place(vec);
            ptr::write(self, Self::dense_element(new_vec));
        }
        replaced
    }

    #[cold]
    #[inline(never)]
    fn widen_f64_to_element_insert(
        &mut self,
        key: u32,
        value: &JsValue,
        owner: Option<NonNull<u8>>,
    ) -> bool {
        debug_assert_eq!(self.tag(), TAG_DENSE_F64);
        // SAFETY: Tag confirmed `DenseF64`. We take ownership and overwrite `*self` below.
        let old_vec: ThinVec<f64> = unsafe { std::mem::transmute(self.untagged_ptr()) };
        let len = old_vec.len();
        let (new_vec, replaced) = if len == 0 {
            (
                DenseElementVec::with_capacity_and_one_cloned_owned(4, value, owner),
                false,
            )
        } else {
            let mut new_vec = DenseElementVec::with_capacity((len + 1).max(4));
            new_vec.extend(old_vec.iter().copied().map(JsValue::from));
            if owner.is_some() {
                new_vec.mark_heap_owned_primitives();
            }
            let replaced = if key as usize == len {
                new_vec.push_element_cloned(value, owner);
                false
            } else {
                new_vec.set_element_cloned(key as usize, value, owner);
                true
            };
            (new_vec, replaced)
        };
        drop(old_vec);
        // SAFETY: `old_vec` was just dropped; write the new `DenseElement` directly into `self`.
        unsafe { ptr::write(self, Self::dense_element(new_vec)) };
        replaced
    }

    /// Pushes a value to the end of the dense indexed properties.
    ///
    /// Returns `Some(clean_raw_class)` if the push succeeded (storage is dense), where
    /// `clean_raw_class` is the updated [`Self::clean_arena_raw_class`] computed without
    /// re-reading a freshly allocated cold header from memory; returns `None` if the storage is
    /// sparse and the caller should fall back to the slow path.
    ///
    /// Handles type transitions: `DenseI32` → `DenseF64` → `DenseElement`.
    #[inline]
    pub(crate) fn push_dense(
        &mut self,
        value: &JsValue,
        owner: Option<NonNull<u8>>,
    ) -> Option<usize> {
        enum Widen {
            I32ToF64(u32, f64),
            EmptyI32ToElement,
            I32ToElement(u32),
            F64ToElement(u32),
        }
        let widen = match self.as_mut() {
            IndexedPropertiesMut::DenseI32(vec) => {
                if let Some(i) = value.as_i32() {
                    vec.push(i);
                    return Some(vec.clean_arena_raw_class());
                } else if let Some(n) = value.as_number() {
                    Widen::I32ToF64(vec.len() as u32, n)
                } else if vec.is_empty() {
                    Widen::EmptyI32ToElement
                } else {
                    Widen::I32ToElement(vec.len() as u32)
                }
            }
            IndexedPropertiesMut::DenseF64(mut vec) => {
                if let Some(n) = value.as_number() {
                    vec.push(n);
                    return Some(0);
                }
                Widen::F64ToElement(vec.len() as u32)
            }
            IndexedPropertiesMut::DenseElement(mut vec) => {
                vec.push_element_cloned(value, owner);
                return Some(vec.clean_arena_raw_class());
            }
            IndexedPropertiesMut::DenseReadOnlyElement(_)
            | IndexedPropertiesMut::HoleyElement(_)
            | IndexedPropertiesMut::SparseElement(_)
            | IndexedPropertiesMut::SparseProperty(_) => return None,
        };
        let clean_class = match widen {
            Widen::I32ToF64(len, n) => {
                self.widen_i32_to_f64_insert(len, n);
                0
            }
            Widen::EmptyI32ToElement => {
                let new_vec = DenseElementVec::with_capacity_and_one_cloned_owned(4, value, owner);
                // SAFETY: `self` is empty `DenseI32`; drop it directly and overwrite `*self`.
                unsafe {
                    if let Some(vec) = self.as_dense_i32_mut() {
                        ptr::drop_in_place(vec);
                    }
                    ptr::write(self, Self::dense_element(new_vec));
                }
                if owner.is_some() && !value.is_non_gc_owned() {
                    const { DenseElementVec::arena_raw_class_for_cap(4) }
                } else {
                    0
                }
            }
            Widen::I32ToElement(len) => {
                self.widen_i32_to_element_insert(len, value, owner);
                self.clean_arena_raw_class()
            }
            Widen::F64ToElement(len) => {
                self.widen_f64_to_element_insert(len, value, owner);
                self.clean_arena_raw_class()
            }
        };
        Some(clean_class)
    }

    /// Sets the elements `start..end` of writable dense storage to `value`, and
    /// appends the ones past its end. The elements after `end` stay. Widens the
    /// storage when `value` needs it.
    /// Returns `false`, and changes nothing, when the storage is not writable
    /// dense storage or `start` is past its end.
    pub(crate) fn fill_dense_range(
        &mut self,
        start: usize,
        end: usize,
        value: &JsValue,
        owner: Option<NonNull<u8>>,
    ) -> bool {
        let Some(len) = self.dense_len() else {
            return false;
        };
        if start > len {
            return false;
        }
        if start >= end {
            return true;
        }
        let kept = end.min(len);
        let widened_f64 = match self.as_mut() {
            IndexedPropertiesMut::DenseI32(vec) if let Some(value) = value.as_i32() => {
                vec[start..kept].fill(value);
                vec.resize(end.max(len), value);
                return true;
            }
            IndexedPropertiesMut::DenseI32(vec) if let Some(value) = value.as_number() => {
                let mut wide: ThinVec<f64> = vec.iter().copied().map(f64::from).collect();
                wide[start..kept].fill(value);
                wide.resize(end.max(len), value);
                Some(wide)
            }
            IndexedPropertiesMut::DenseF64(mut vec) if let Some(value) = value.as_number() => {
                vec[start..kept].fill(value);
                vec.resize(end.max(len), value);
                return true;
            }
            IndexedPropertiesMut::DenseElement(mut vec) => {
                vec.fill_element_range(start, kept, end.max(len), value, owner);
                return true;
            }
            _ => None,
        };
        if let Some(wide) = widened_f64 {
            *self = Self::dense_f64(wide);
            return true;
        }
        let mut values = self
            .to_dense_values()
            .expect("writable dense storage has values");
        if owner.is_some() {
            values.mark_heap_owned_primitives();
        }
        values.fill_element_range(start, kept, end.max(len), value, owner);
        *self = Self::dense_element(values);
        true
    }

    /// Moves the elements from index `from` on, so that they start at index
    /// `to`. The storage gets longer or shorter by the distance. The caller must
    /// overwrite the elements `from..to` of longer storage.
    /// Returns `false`, and changes nothing, when the storage is not writable
    /// dense storage.
    pub(crate) fn move_dense_tail(
        &mut self,
        from: usize,
        to: usize,
        owner: Option<NonNull<u8>>,
    ) -> bool {
        let Some(len) = self.dense_len() else {
            return false;
        };
        debug_assert!(from <= len);
        let longer = len + to.saturating_sub(from);
        self.fill_dense_range(len, longer, &JsValue::new(0), owner);
        match self.as_mut() {
            IndexedPropertiesMut::DenseI32(vec) => vec.copy_within(from..len, to),
            IndexedPropertiesMut::DenseF64(mut vec) => vec.copy_within(from..len, to),
            // Rotate owned slots so a moved reference is never duplicated and
            // each displaced value is dropped once, by the overwrite or truncate.
            IndexedPropertiesMut::DenseElement(mut vec) => {
                let slots = vec.as_mut_slots();
                if from < to {
                    slots[from..].rotate_right(to - from);
                } else {
                    slots[to..].rotate_left(from - to);
                }
            }
            _ => unreachable!("writable dense storage"),
        }
        self.as_mut().truncate_dense(len - from + to);
        true
    }

    /// Whether there are no elements. Storage that is not dense counts as not empty.
    #[inline]
    pub(crate) fn is_known_empty(&self) -> bool {
        self.dense_len() == Some(0)
    }

    /// Removes the last element of dense storage and returns it. Returns `None` if the storage
    /// is not dense, or has no elements. The storage keeps its kind.
    #[inline]
    pub(crate) fn pop_dense(&mut self) -> Option<JsValue> {
        match self.as_mut() {
            IndexedPropertiesMut::DenseI32(vec) => vec.pop().map(JsValue::from),
            IndexedPropertiesMut::DenseF64(mut vec) => vec.pop().map(JsValue::from),
            IndexedPropertiesMut::DenseElement(mut vec) => vec.pop(),
            IndexedPropertiesMut::DenseReadOnlyElement(_)
            | IndexedPropertiesMut::HoleyElement(_)
            | IndexedPropertiesMut::SparseElement(_)
            | IndexedPropertiesMut::SparseProperty(_) => None,
        }
    }

    /// Transform this array into a sparse array if it isn't so already.
    pub(crate) fn transform_to_sparse(&mut self) {
        let replacement = match self.as_ref() {
            IndexedPropertiesRef::DenseI32(v) => Some(Self::sparse_element(
                v.iter()
                    .copied()
                    .enumerate()
                    .map(|(i, v)| (i as u32, JsValue::from(v)))
                    .collect(),
            )),
            IndexedPropertiesRef::DenseF64(v) => Some(Self::sparse_element(
                v.iter()
                    .copied()
                    .enumerate()
                    .map(|(i, v)| (i as u32, JsValue::from(v)))
                    .collect(),
            )),
            IndexedPropertiesRef::DenseElement(v) => Some(Self::sparse_element(
                v.iter()
                    .enumerate()
                    .map(|(i, v)| (i as u32, v.clone()))
                    .collect(),
            )),
            IndexedPropertiesRef::HoleyElement(elements) => {
                Some(Self::sparse_element(elements.entries().collect()))
            }
            IndexedPropertiesRef::DenseReadOnlyElement(v) => Some(Self::sparse_property(
                v.iter()
                    .cloned()
                    .enumerate()
                    .map(|(index, value)| {
                        (
                            index as u32,
                            PropertyDescriptorBuilder::new()
                                .writable(false)
                                .enumerable(true)
                                .configurable(true)
                                .value(value)
                                .build(),
                        )
                    })
                    .collect(),
            )),
            IndexedPropertiesRef::SparseElement(_) | IndexedPropertiesRef::SparseProperty(_) => {
                None
            }
        };
        if let Some(replacement) = replacement {
            *self = replacement;
        }
    }

    fn iter(&self) -> IndexProperties<'_> {
        match self.as_ref() {
            IndexedPropertiesRef::DenseI32(vec) => {
                IndexProperties::DenseI32(vec.iter().enumerate())
            }
            IndexedPropertiesRef::DenseF64(vec) => {
                IndexProperties::DenseF64(vec.iter().enumerate())
            }
            IndexedPropertiesRef::DenseElement(vec) => {
                IndexProperties::DenseElement(vec.iter().enumerate())
            }
            IndexedPropertiesRef::DenseReadOnlyElement(vec) => {
                IndexProperties::DenseReadOnlyElement(vec.iter().enumerate())
            }
            IndexedPropertiesRef::HoleyElement(elements) => {
                IndexProperties::HoleyElement(elements.entries())
            }
            IndexedPropertiesRef::SparseElement(map) => IndexProperties::SparseElement(map.iter()),
            IndexedPropertiesRef::SparseProperty(map) => {
                IndexProperties::SparseProperty(map.iter())
            }
        }
    }

    fn keys(&self) -> IndexPropertyKeys<'_> {
        match self.as_ref() {
            IndexedPropertiesRef::DenseI32(vec) => IndexPropertyKeys::Dense(0..vec.len() as u32),
            IndexedPropertiesRef::DenseF64(vec) => IndexPropertyKeys::Dense(0..vec.len() as u32),
            IndexedPropertiesRef::DenseElement(vec)
            | IndexedPropertiesRef::DenseReadOnlyElement(vec) => {
                IndexPropertyKeys::Dense(0..vec.len() as u32)
            }
            IndexedPropertiesRef::HoleyElement(elements) => {
                IndexPropertyKeys::HoleyElement(elements.entries())
            }
            IndexedPropertiesRef::SparseElement(map) => {
                IndexPropertyKeys::SparseElement(map.keys())
            }
            IndexedPropertiesRef::SparseProperty(map) => {
                IndexPropertyKeys::SparseProperty(map.keys())
            }
        }
    }

    fn values(&self) -> IndexPropertyValues<'_> {
        match self.as_ref() {
            IndexedPropertiesRef::DenseI32(vec) => IndexPropertyValues::DenseI32(vec.iter()),
            IndexedPropertiesRef::DenseF64(vec) => IndexPropertyValues::DenseF64(vec.iter()),
            IndexedPropertiesRef::DenseElement(vec) => {
                IndexPropertyValues::DenseElement(vec.iter())
            }
            IndexedPropertiesRef::DenseReadOnlyElement(vec) => {
                IndexPropertyValues::DenseReadOnlyElement(vec.iter())
            }
            IndexedPropertiesRef::HoleyElement(elements) => {
                IndexPropertyValues::HoleyElement(elements.entries())
            }
            IndexedPropertiesRef::SparseElement(map) => {
                IndexPropertyValues::SparseElement(map.values())
            }
            IndexedPropertiesRef::SparseProperty(map) => {
                IndexPropertyValues::SparseProperty(map.values())
            }
        }
    }
}

impl<'a> IntoIterator for &'a IndexedProperties {
    type IntoIter = IndexProperties<'a>;
    type Item = (u32, PropertyDescriptor);
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A [`PropertyMap`] contains all the properties of an object.
///
/// The property values are stored in different data structures based on keys.
#[derive(Default, Debug)]
pub struct PropertyMap {
    /// Properties stored with integers as keys.
    ///
    /// Restricted to `crate::object` so all external mutations either go through tracked
    /// `PropertyMap` mutators or [`Self::indexed_properties_mut`], keeping
    /// `storage.clean_indexed_raw_class()` sound.
    pub(super) indexed_properties: IndexedProperties,

    pub(crate) shape: ObjectShape,
    pub(crate) storage: ObjectStorage,
}

impl Finalize for PropertyMap {}

// SAFETY: Traces and finalizes `shape`, `storage`, and `indexed_properties`.
unsafe impl Trace for PropertyMap {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        // SAFETY: Forwarding trace to all owned GC-containing fields.
        unsafe {
            Trace::trace(&self.shape, tracer);
            Trace::trace(&self.storage, tracer);
            Trace::trace(&self.indexed_properties, tracer);
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to all owned GC-containing fields.
        unsafe {
            Trace::trace_non_roots(&self.shape);
            Trace::trace_non_roots(&self.storage);
            Trace::trace_non_roots(&self.indexed_properties);
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        Trace::run_finalizer(&self.shape);
        Trace::run_finalizer(&self.storage);
        Trace::run_finalizer(&self.indexed_properties);
    }
}

impl PropertyMap {
    /// Byte offset of `indexed_properties` inside [`PropertyMap`].
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const INDEXED_PROPERTIES_OFFSET: usize =
        std::mem::offset_of!(Self, indexed_properties);

    /// Byte offset of `Object::properties` inside every `GcBox<VTableObject<T>>`.
    const OFFSET_IN_GC_BOX: usize = boa_gc::GcBox::<super::ErasedVTableObject>::VALUE_OFFSET
        + std::mem::offset_of!(super::ErasedVTableObject, object)
        + boa_gc::GcRefCell::<super::ErasedObject>::VALUE_OFFSET
        + std::mem::offset_of!(super::ErasedObject, properties);

    /// Returns the enclosing `GcBox<VTableObject<T>>` pointer when this `PropertyMap` lives on
    /// the GC heap (as indicated by `storage.is_heap_owned()`).
    #[inline]
    fn owner_gc_box(&self) -> Option<NonNull<u8>> {
        if !self.storage.is_heap_owned() {
            return None;
        }
        let addr = ptr::from_ref(self).addr() - Self::OFFSET_IN_GC_BOX;
        // SAFETY: `self.storage.is_heap_owned()` guarantees `self` lives inside a live
        // `GcBox<VTableObject<T>>` at exact offset `OFFSET_IN_GC_BOX`, whose provenance was
        // exposed at allocation time in `boa_gc::Gc`.
        Some(unsafe { NonNull::new_unchecked(ptr::with_exposed_provenance_mut(addr)) })
    }

    /// Create a new [`PropertyMap`].
    #[must_use]
    #[inline]
    pub fn new(shape: Shape, indexed_properties: IndexedProperties) -> Self {
        Self {
            indexed_properties,
            shape: ObjectShape::from_shape(shape),
            storage: ObjectStorage::default(),
        }
    }

    /// Construct a [`PropertyMap`] with the given prototype with a unique [`Shape`].
    #[must_use]
    #[inline]
    pub fn from_prototype_unique_shape(prototype: JsPrototype) -> Self {
        Self {
            indexed_properties: IndexedProperties::default(),
            shape: UniqueShape::new(prototype, PropertyTableInner::default()).into(),
            storage: ObjectStorage::default(),
        }
    }

    /// Construct a [`PropertyMap`] with the given prototype with a shared shape [`Shape`].
    #[must_use]
    #[inline]
    pub fn from_prototype_with_shared_shape(
        root_shape: &RootShape,
        prototype: JsPrototype,
    ) -> Self {
        Self::from_prototype_with_shared_shape_root(root_shape.shape(), prototype)
    }

    /// Construct a [`PropertyMap`] with the given prototype starting from `root`.
    #[must_use]
    #[inline]
    pub(crate) fn from_prototype_with_shared_shape_root(
        root: &crate::object::shape::SharedShape,
        prototype: JsPrototype,
    ) -> Self {
        let shape = root.change_prototype_transition(prototype);
        Self {
            indexed_properties: IndexedProperties::default(),
            shape: shape.into(),
            storage: ObjectStorage::default(),
        }
    }

    /// Get the property with the given key from the [`PropertyMap`].
    #[must_use]
    pub fn get(&self, key: &PropertyKey) -> Option<PropertyDescriptor> {
        if let PropertyKey::Index(index) = key {
            return self.indexed_properties.get(index.get());
        }
        if let Some(slot) = self.shape.lookup(key) {
            return Some(self.get_storage(slot));
        }

        None
    }

    /// Get the property with the given key from the [`PropertyMap`].
    #[must_use]
    pub(crate) fn get_with_slot(
        &self,
        key: &PropertyKey,
        out_slot: &mut Slot,
    ) -> Option<PropertyDescriptor> {
        if let PropertyKey::Index(index) = key {
            return self.indexed_properties.get(index.get());
        }
        if let Some(slot) = self.shape.lookup(key) {
            out_slot.index = slot.index;

            // Remove all descriptor attributes, but keep inline caching bits.
            out_slot.attributes = (out_slot.attributes & SlotAttributes::INLINE_CACHE_BITS)
                | slot.attributes
                | SlotAttributes::FOUND;
            return Some(self.get_storage(slot));
        }

        None
    }

    /// Borrow an own named data property's value without materializing a
    /// [`PropertyDescriptor`]. Accessors and indexed properties deliberately
    /// return `None` so callers can preserve their observable slow paths.
    #[must_use]
    pub(crate) fn get_own_named_data_property_value(&self, key: &PropertyKey) -> Option<&JsValue> {
        self.storage
            .get(self.get_own_named_data_property_index(key)? as usize)
    }

    /// Borrow an own named accessor property's getter without reading its setter.
    #[inline]
    pub(crate) fn get_own_named_getter(&self, key: &PropertyKey) -> Option<&JsValue> {
        if matches!(key, PropertyKey::Index(_)) {
            return None;
        }
        let slot = self.shape.lookup(key)?;
        if !slot.attributes.has_get() {
            return None;
        }
        self.storage.get(slot.index as usize)
    }

    /// Find the storage index of an own named data property.
    #[inline]
    pub(crate) fn get_own_named_data_property_index(&self, key: &PropertyKey) -> Option<SlotIndex> {
        if matches!(key, PropertyKey::Index(_)) {
            return None;
        }
        let slot = self.shape.lookup(key)?;
        (!slot.attributes.is_accessor_descriptor()).then_some(slot.index)
    }

    /// Get the property with the given key from the [`PropertyMap`].
    #[must_use]
    pub(crate) fn get_storage(&self, Slot { index, attributes }: Slot) -> PropertyDescriptor {
        let index = index as usize;
        let mut builder = PropertyDescriptor::builder()
            .configurable(attributes.contains(SlotAttributes::CONFIGURABLE))
            .enumerable(attributes.contains(SlotAttributes::ENUMERABLE));
        if attributes.is_accessor_descriptor() {
            builder = builder.get(if attributes.has_get() {
                self.storage[index].clone()
            } else {
                JsValue::undefined()
            });
            builder = builder.set(if attributes.has_set() {
                self.storage[index + 1].clone()
            } else {
                JsValue::undefined()
            });
        } else {
            builder = builder.writable(attributes.contains(SlotAttributes::WRITABLE));
            builder = builder.value(self.storage[index].clone());
        }
        builder.build()
    }

    /// Replace `self.shape`, preserving `INLINE_STORAGE_BIT` iff this map still
    /// holds its own inline trailing storage at `JsObject::JIT_PAYLOAD_OFFSET`.
    #[inline]
    pub(crate) fn set_shape(&mut self, mut shape: Shape) {
        if self.shape.to_addr_usize() != shape.to_addr_usize()
            || (self.shape.has_inline_storage() && !self.storage.is_inline())
        {
            self.shape
                .with_shared(super::shape::SharedShape::mark_unstable);
        }
        if !self.storage.is_empty() {
            shape.observe_slot_values(&self.storage);
        }
        if self.shape.has_inline_storage() && self.storage.is_inline() {
            shape.set_inline_storage(true);
        }
        self.shape = ObjectShape::from_shape(shape);
    }

    /// Overwrites named property slot `index` and records its representation on
    /// any shared shape.
    #[inline]
    pub(crate) fn write_slot(&mut self, index: usize, value: JsValue) {
        self.shape.observe_slot_value(index as u32, &value);
        self.storage.set(index, value);
    }

    /// Clear `INLINE_STORAGE_BIT` on `self.shape` if `self.storage` moved out of
    /// inline trailing storage.
    #[inline]
    pub(crate) fn sync_inline_storage_bit(&mut self) {
        if self.shape.has_inline_storage() && !self.storage.is_inline() {
            self.shape
                .with_shared(super::shape::SharedShape::mark_unstable);
            self.shape.set_inline_storage(false);
        }
    }

    /// Insert the given property descriptor with the given key [`PropertyMap`].
    pub fn insert(&mut self, key: &PropertyKey, property: PropertyDescriptor) -> bool {
        let mut dummy_slot = Slot::new();
        self.insert_with_slot(key, property, &mut dummy_slot)
    }

    /// Insert the given property descriptor with the given key [`PropertyMap`].
    pub(crate) fn insert_with_slot(
        &mut self,
        key: &PropertyKey,
        property: PropertyDescriptor,
        out_slot: &mut Slot,
    ) -> bool {
        if let PropertyKey::Index(index) = key {
            let owner = self.owner_gc_box();
            let replaced = self.indexed_properties.insert(index.get(), property, owner);
            self.sync_clean_indexed_raw_class();
            return replaced;
        }

        let attributes = property.to_slot_attributes();

        if let Some(slot) = self.shape.lookup(key) {
            let index = slot.index as usize;

            if slot.attributes != attributes {
                let key = TransitionKey {
                    property_key: key.clone(),
                    attributes,
                };
                let transition = self.shape.change_attributes_transition(key);
                match transition.action {
                    ChangeTransitionAction::Nothing => {}
                    ChangeTransitionAction::Remove => {
                        self.storage.remove(slot.index as usize + 1);
                    }
                    ChangeTransitionAction::Insert => {
                        // insert after index which is (index + 1).
                        self.storage.insert(index, JsValue::undefined());
                    }
                }
                self.set_shape(transition.shape);
            }

            if attributes.is_accessor_descriptor() {
                if attributes.has_get() {
                    self.storage.set(
                        index,
                        property
                            .get()
                            .cloned()
                            .map(JsValue::new)
                            .unwrap_or_default(),
                    );
                }
                if attributes.has_set() {
                    self.storage.set(
                        index + 1,
                        property
                            .set()
                            .cloned()
                            .map(JsValue::new)
                            .unwrap_or_default(),
                    );
                }
                self.shape.observe_slot_any(slot.index);
                self.shape.observe_slot_any(slot.index + 1);
            } else {
                let value = property.expect_value();
                self.shape.observe_slot_value(slot.index, value);
                self.storage.set_cloned(index, value);
            }
            out_slot.index = slot.index;
            out_slot.attributes =
                (out_slot.attributes & SlotAttributes::INLINE_CACHE_BITS) | attributes;
            return true;
        }

        self.append_named_slot(key, attributes);
        out_slot.index = self.storage.len() as u32;
        out_slot.attributes =
            (out_slot.attributes & SlotAttributes::INLINE_CACHE_BITS) | attributes;

        if attributes.is_accessor_descriptor() {
            self.storage.push(
                property
                    .get()
                    .cloned()
                    .map(JsValue::new)
                    .unwrap_or_default(),
            );
            self.storage.push(
                property
                    .set()
                    .cloned()
                    .map(JsValue::new)
                    .unwrap_or_default(),
            );
        } else {
            let value = property.value().cloned().unwrap_or_default();
            self.shape.observe_slot_value(out_slot.index, &value);
            self.storage.push(value);
        }
        self.sync_inline_storage_bit();

        false
    }

    /// Append a new own data property with the default literal attributes.
    pub(crate) fn try_insert_default_named(&mut self, key: &PropertyKey, value: &JsValue) -> bool {
        if matches!(key, PropertyKey::Index(_)) || self.shape.lookup(key).is_some() {
            return false;
        }

        let index = self.storage.len() as u32;
        self.append_named_slot(
            key,
            SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE,
        );
        self.shape.observe_slot_value(index, value);
        self.storage.push_cloned(value);
        self.sync_inline_storage_bit();
        true
    }

    fn append_named_slot(&mut self, key: &PropertyKey, attributes: SlotAttributes) {
        self.shape
            .with_shared(super::shape::SharedShape::mark_unstable);
        self.shape.insert_property_transition(TransitionKey {
            property_key: key.clone(),
            attributes,
        });
        debug_assert_eq!(
            self.shape.lookup(key),
            Some(Slot {
                index: self.storage.len() as u32,
                attributes
            })
        );
    }

    /// Remove the property with the given key from the [`PropertyMap`].
    pub fn remove(&mut self, key: &PropertyKey) -> bool {
        if let PropertyKey::Index(index) = key {
            let owner = self.owner_gc_box();
            let removed = self.indexed_properties.remove(index.get(), owner);
            self.sync_clean_indexed_raw_class();
            return removed;
        }
        if let Some(slot) = self.shape.lookup(key) {
            // shift all elements when removing.
            if slot.attributes.is_accessor_descriptor() {
                self.storage.remove(slot.index as usize + 1);
            }
            self.storage.remove(slot.index as usize);

            let next_shape = self.shape.remove_property_transition(key);
            self.set_shape(next_shape);
            return true;
        }

        false
    }

    /// Immutable access to indexed properties.
    #[inline]
    pub(crate) const fn indexed_properties(&self) -> &IndexedProperties {
        &self.indexed_properties
    }

    /// Mutable access to indexed properties. Clears the cached `clean_indexed_raw_class` hint so
    /// arbitrary mutations (growth, widening, non-GC-owned writes) cannot leave a stale size class.
    #[inline]
    pub(crate) fn indexed_properties_mut(&mut self) -> &mut IndexedProperties {
        self.storage.clear_clean_indexed_raw_class();
        &mut self.indexed_properties
    }

    /// Synchronizes `storage.clean_indexed_raw_class()` with the current `indexed_properties`.
    #[inline]
    pub(crate) fn sync_clean_indexed_raw_class(&mut self) {
        self.storage
            .set_clean_indexed_raw_class(self.indexed_properties.clean_arena_raw_class());
    }

    /// Pops the last element from dense indexed storage without invalidating
    /// `clean_indexed_raw_class` (popping never reallocates or adds non-GC-owned values).
    #[inline]
    pub(crate) fn pop_dense_indexed(&mut self) -> Option<JsValue> {
        self.indexed_properties.pop_dense()
    }

    /// Overwrites an existing `DenseI32` element in place without invalidating
    /// `clean_indexed_raw_class`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn replace_dense_i32_element(&mut self, index: usize, value: i32) -> bool {
        if let Some(values) = self.indexed_properties.as_dense_i32_mut()
            && let Some(slot) = values.get_mut(index)
        {
            *slot = value;
            return true;
        }
        false
    }

    /// Overrides all the indexed properties, setting it to dense storage.
    pub(crate) fn override_indexed_properties(&mut self, properties: DenseElementVec) {
        let owner = self.owner_gc_box();
        self.indexed_properties = IndexedProperties::dense_element(properties);
        self.indexed_properties
            .adopt_into_gc_box_with_barrier(owner);
        self.sync_clean_indexed_raw_class();
    }

    /// Replaces `indexed_properties`, adopting any `DenseElement` / `DenseReadOnlyElement` storage
    /// into this map's enclosing `GcBox` when heap-owned.
    pub(crate) fn set_indexed_properties(&mut self, indexed: IndexedProperties) {
        let owner = self.owner_gc_box();
        self.indexed_properties = indexed;
        self.indexed_properties
            .adopt_into_gc_box_with_barrier(owner);
        self.sync_clean_indexed_raw_class();
    }

    /// Pushes `value` to dense indexed storage, maintaining heap-owned uncounted-`JsObject`
    /// invariants and generational write barriers.
    #[inline]
    pub(crate) fn push_dense_indexed(&mut self, value: &JsValue) -> bool {
        let owner = self.owner_gc_box();
        if let Some(clean_class) = self.indexed_properties.push_dense(value, owner) {
            self.storage.set_clean_indexed_raw_class(clean_class);
            true
        } else {
            false
        }
    }

    /// Sets `start..end` of writable dense indexed storage to `value`.
    #[inline]
    pub(crate) fn fill_dense_indexed_range(
        &mut self,
        start: usize,
        end: usize,
        value: &JsValue,
    ) -> bool {
        let owner = self.owner_gc_box();
        let filled = self
            .indexed_properties
            .fill_dense_range(start, end, value, owner);
        self.sync_clean_indexed_raw_class();
        filled
    }

    /// Moves the elements of writable dense indexed storage from index `from` on
    /// to index `to`, see [`IndexedProperties::move_dense_tail`].
    pub(crate) fn move_dense_indexed_tail(&mut self, from: usize, to: usize) -> bool {
        let owner = self.owner_gc_box();
        let moved = self.indexed_properties.move_dense_tail(from, to, owner);
        self.sync_clean_indexed_raw_class();
        moved
    }

    /// Truncates indexed properties to `len`, adopting any normalized dense storage into the GC box.
    #[inline]
    pub(crate) fn truncate_indexed(&mut self, len: u32) -> Result<(), u32> {
        let owner = self.owner_gc_box();
        let res = self.indexed_properties.truncate(len, owner);
        self.sync_clean_indexed_raw_class();
        res
    }

    /// Get an own indexed data property's value without materializing its full
    /// descriptor. Returns `None` for holes and accessor properties so callers
    /// can fall back to ordinary lookup and preserve observable behavior.
    pub(crate) fn get_indexed_data_property(&self, index: u32) -> Option<JsValue> {
        match self.indexed_properties.as_ref() {
            IndexedPropertiesRef::DenseI32(properties) => {
                properties.get(index as usize).copied().map(JsValue::from)
            }
            IndexedPropertiesRef::DenseF64(properties) => {
                properties.get(index as usize).copied().map(JsValue::from)
            }
            IndexedPropertiesRef::DenseElement(properties) => {
                properties.get(index as usize).cloned()
            }
            _ => self.indexed_properties.other_data_value(index),
        }
    }

    /// Search packed numbers two vectors at a time. Select the vector width
    /// outside the scan and share the same tail and index accounting.
    fn find_dense_number<const N: usize, T>(
        values: &[T],
        reverse: bool,
        matches: impl Fn(&T) -> bool,
    ) -> Option<usize> {
        #[cfg(target_arch = "x86_64")]
        if values.len() >= N && std::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            fn avx2<const N: usize, T>(
                values: &[T],
                reverse: bool,
                matches: impl Fn(&T) -> bool,
            ) -> Option<usize> {
                PropertyMap::find_dense::<N, _>(values, reverse, matches)
            }
            // SAFETY: the host feature was checked above.
            return unsafe { avx2::<N, _>(values, reverse, matches) };
        }
        Self::find_dense::<N, _>(values, reverse, matches)
    }

    /// Compare a chunk of dense data per branch. The predicate must be
    /// side-effect free, since a chunk can extend past the first match.
    /// Inspect the matching chunk in search order to recover the exact index.
    #[allow(
        clippy::inline_always,
        reason = "vectorize for the selected CPU features"
    )]
    #[inline(always)]
    fn find_dense<const N: usize, T>(
        values: &[T],
        reverse: bool,
        matches: impl Fn(&T) -> bool,
    ) -> Option<usize> {
        let (chunks, tail) = values.as_chunks::<N>();
        let hit = |chunk: &[T; N]| {
            chunk
                .iter()
                .fold(false, |found, value| found | matches(value))
        };
        let base = chunks.len() * N;
        if reverse {
            if let Some(i) = tail.iter().rposition(&matches) {
                return Some(base + i);
            }
            let i = chunks.iter().rposition(hit)?;
            chunks[i].iter().rposition(matches).map(|j| i * N + j)
        } else if let Some(i) = chunks.iter().position(hit) {
            chunks[i].iter().position(matches).map(|j| i * N + j)
        } else {
            tail.iter().position(matches).map(|j| base + j)
        }
    }

    /// Search a contiguous range of own indexed data properties without going
    /// through the generic internal-method machinery for every element.
    ///
    /// Returns `Err((index, scanned))` when the range contains a hole or an
    /// accessor descriptor. Callers must then resume at `index` through the
    /// observable generic path so prototype getters and accessors retain their
    /// exact semantics. The range is half-open in both directions.
    pub(crate) fn find_contiguous_own_data(
        &self,
        start: u32,
        end: u32,
        search: &JsValue,
        kind: ArraySearch,
    ) -> Result<(Option<u32>, u64), (u32, u64)> {
        let reverse = kind == ArraySearch::LastIndexOf;
        let scanned_before = |index| {
            u64::from(if reverse {
                end - 1 - index
            } else {
                index - start
            })
        };
        if start >= end {
            return Ok((None, 0));
        }

        // Search unboxed numbers in place. A non-number cannot match a
        // number under either strict equality or SameValueZero.
        let dense = |len: usize| {
            let len = u32::try_from(len).unwrap_or(u32::MAX);
            if reverse && end > len {
                return Err((end - 1, 0));
            }
            if start >= len {
                return Err((start, 0));
            }
            Ok(end.min(len))
        };
        let (limit, offset) = match self.indexed_properties.as_ref() {
            IndexedPropertiesRef::DenseI32(values) => {
                let limit = dense(values.len())?;
                let offset = search.as_number().and_then(|number| {
                    let needle = number as i32;
                    // Includes -0, which is equal to integer zero in both comparisons.
                    if !Number::equal(f64::from(needle), number) {
                        return None;
                    }
                    Self::find_dense_number::<16, _>(
                        &values[start as usize..limit as usize],
                        reverse,
                        |&n| n == needle,
                    )
                });
                (limit, offset)
            }
            IndexedPropertiesRef::DenseF64(values) => {
                let limit = dense(values.len())?;
                let offset = search.as_number().and_then(|number| {
                    let values = &values[start as usize..limit as usize];
                    if kind == ArraySearch::Includes && number.is_nan() {
                        Self::find_dense_number::<8, _>(values, false, |n| n.is_nan())
                    } else {
                        Self::find_dense_number::<8, _>(values, reverse, |&n| {
                            Number::equal(n, number)
                        })
                    }
                });
                (limit, offset)
            }
            IndexedPropertiesRef::DenseElement(values)
            | IndexedPropertiesRef::DenseReadOnlyElement(values) => {
                let limit = dense(values.len())?;
                let mut values = values[start as usize..limit as usize].iter();
                // Strict equality and SameValueZero both use identity for objects.
                let offset = if search.is_object() {
                    Self::find_dense::<4, _>(values.as_slice(), reverse, |v| search.same_object(v))
                } else if reverse {
                    values.rposition(|v| kind.matches(search, v))
                } else {
                    values.position(|v| kind.matches(search, v))
                };
                (limit, offset)
            }
            _ => {
                let mut indices = start..end;
                while let Some(index) = if reverse {
                    indices.next_back()
                } else {
                    indices.next()
                } {
                    let Some(value) = self.indexed_properties.other_data_value(index) else {
                        return Err((index, scanned_before(index)));
                    };
                    if kind.matches(search, &value) {
                        return Ok((Some(index), scanned_before(index) + 1));
                    }
                }
                return Ok((None, u64::from(end - start)));
            }
        };
        if let Some(offset) = offset {
            let found = start + offset as u32;
            return Ok((Some(found), scanned_before(found) + 1));
        }
        if limit < end {
            return Err((limit, u64::from(limit - start)));
        }
        Ok((None, u64::from(end - start)))
    }

    /// Add a fully available range of dense i32 elements with wrapping i32
    /// semantics. Returning `None` before iterating lets native callers replay
    /// the original property access when the storage kind or range is not
    /// exact.
    #[cfg(any(feature = "jit", test))]
    pub(crate) fn wrapping_sum_contiguous_i32(
        &self,
        start: u32,
        end: u32,
        initial: i32,
    ) -> Option<i32> {
        let IndexedPropertiesRef::DenseI32(values) = self.indexed_properties.as_ref() else {
            return None;
        };
        let values = values.get(start as usize..end as usize)?;
        // The native indexed helper receives a slice, without the CPU
        // specialization already selected by the optimizing loop compiler.
        #[cfg(target_arch = "x86_64")]
        if values.len() >= 32 && std::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            fn avx2(values: &[i32], initial: i32) -> i32 {
                wrapping_sum_i32(values, initial)
            }
            // SAFETY: the host feature was checked above.
            return Some(unsafe { avx2(values, initial) });
        }
        Some(wrapping_sum_i32(values, initial))
    }

    /// Replace the value of an existing indexed property in storage where
    /// every property is writable. Returns `false` without any change if the
    /// property is absent or the storage keeps property attributes.
    #[inline]
    pub(crate) fn replace_element(&mut self, index: u32, value: &JsValue) -> bool {
        let owner = self.owner_gc_box();
        let replaced = self.indexed_properties.replace_dense(index, value, owner)
            || self.indexed_properties.replace_other(index, value);
        if replaced {
            self.sync_clean_indexed_raw_class();
        }
        replaced
    }

    /// Returns the vec of dense indexed properties if they exist.
    pub(crate) fn to_dense_indexed_properties(&self) -> Option<DenseElementVec> {
        self.indexed_properties.to_dense_values()
    }

    /// An iterator visiting all indexed key-value pairs in arbitrary order. The iterator element type is `(&'a u32, &'a Property)`.
    ///
    /// This iterator does not recurse down the prototype chain.
    #[inline]
    #[must_use]
    pub fn index_properties(&self) -> IndexProperties<'_> {
        self.indexed_properties.iter()
    }

    /// An iterator visiting all index keys in arbitrary order. The iterator element type is `&'a u32`.
    ///
    /// This iterator does not recurse down the prototype chain.
    #[inline]
    #[must_use]
    pub fn index_property_keys(&self) -> IndexPropertyKeys<'_> {
        self.indexed_properties.keys()
    }

    /// An iterator visiting all index values in arbitrary order. The iterator element type is `&'a Property`.
    ///
    /// This iterator does not recurse down the prototype chain.
    #[inline]
    #[must_use]
    pub fn index_property_values(&self) -> IndexPropertyValues<'_> {
        self.indexed_properties.values()
    }

    /// Returns `true` if the given key is contained in the [`PropertyMap`].
    #[inline]
    #[must_use]
    pub fn contains_key(&self, key: &PropertyKey) -> bool {
        if let PropertyKey::Index(index) = key {
            return self.indexed_properties.contains_key(index.get());
        }
        self.shape.lookup(key).is_some()
    }
}

/// An iterator over the indexed property entries of an `Object`.
#[derive(Debug, Clone)]
pub enum IndexProperties<'a> {
    /// An iterator over dense i32, Vec backed indexed property entries of an `Object`.
    DenseI32(std::iter::Enumerate<slice::Iter<'a, i32>>),

    /// An iterator over dense f64, Vec backed indexed property entries of an `Object`.
    DenseF64(std::iter::Enumerate<slice::Iter<'a, f64>>),

    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseElement(std::iter::Enumerate<slice::Iter<'a, JsValue>>),

    /// An iterator over dense readonly indexed property entries of an `Object`.
    DenseReadOnlyElement(std::iter::Enumerate<slice::Iter<'a, JsValue>>),

    /// An iterator over indexed property entries of contiguous storage with absent indices.
    HoleyElement(HoleyIter<'a>),

    /// An iterator over sparse, `HashMap` backed indexed property entries storing raw values.
    SparseElement(hash_map::Iter<'a, u32, JsValue>),

    /// An iterator over sparse, `HashMap` backed indexed property entries storing descriptors.
    SparseProperty(hash_map::Iter<'a, u32, PropertyDescriptor>),
}

impl Iterator for IndexProperties<'_> {
    type Item = (u32, PropertyDescriptor);

    fn next(&mut self) -> Option<Self::Item> {
        let (index, value) = match self {
            Self::DenseI32(vec) => vec
                .next()
                .map(|(index, value)| (index, JsValue::from(*value)))?,
            Self::DenseF64(vec) => vec
                .next()
                .map(|(index, value)| (index, JsValue::from(*value)))?,
            Self::DenseElement(vec) => vec.next().map(|(index, value)| (index, value.clone()))?,
            Self::DenseReadOnlyElement(vec) => {
                let (index, value) = vec.next()?;
                return Some((
                    index as u32,
                    PropertyDescriptorBuilder::new()
                        .writable(false)
                        .configurable(true)
                        .enumerable(true)
                        .value(value.clone())
                        .build(),
                ));
            }
            Self::SparseProperty(map) => {
                return map.next().map(|(index, value)| (*index, value.clone()));
            }
            Self::HoleyElement(elements) => elements
                .next()
                .map(|(index, value)| (index as usize, value))?,
            Self::SparseElement(map) => map
                .next()
                .map(|(index, value)| (*index as usize, value.clone()))?,
        };

        Some((
            index as u32,
            PropertyDescriptorBuilder::new()
                .writable(true)
                .configurable(true)
                .enumerable(true)
                .value(value.clone())
                .build(),
        ))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::DenseI32(vec) => vec.size_hint(),
            Self::DenseF64(vec) => vec.size_hint(),
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => vec.size_hint(),
            Self::HoleyElement(elements) => elements.size_hint(),
            Self::SparseProperty(map) => map.size_hint(),
            Self::SparseElement(map) => map.size_hint(),
        }
    }
}

impl ExactSizeIterator for IndexProperties<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::DenseI32(vec) => vec.len(),
            Self::DenseF64(vec) => vec.len(),
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => vec.len(),
            Self::HoleyElement(elements) => elements.remaining(),
            Self::SparseProperty(map) => map.len(),
            Self::SparseElement(map) => map.len(),
        }
    }
}

impl FusedIterator for IndexProperties<'_> {}

/// An iterator over the index keys (`u32`) of an `Object`.
#[derive(Debug, Clone)]
pub enum IndexPropertyKeys<'a> {
    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    Dense(std::ops::Range<u32>),

    /// An iterator over indexed property keys of contiguous storage with absent indices.
    HoleyElement(HoleyIter<'a>),

    /// An iterator over sparse, `HashMap` backed indexed property entries of an `Object`.
    SparseProperty(hash_map::Keys<'a, u32, PropertyDescriptor>),

    /// An iterator over sparse, `HashMap` backed indexed property entries storing values.
    SparseElement(hash_map::Keys<'a, u32, JsValue>),
}

impl Iterator for IndexPropertyKeys<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Dense(vec) => vec.next(),
            Self::HoleyElement(elements) => elements.next_key(),
            Self::SparseProperty(map) => map.next().copied(),
            Self::SparseElement(map) => map.next().copied(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Dense(vec) => vec.size_hint(),
            Self::HoleyElement(elements) => elements.size_hint(),
            Self::SparseProperty(map) => map.size_hint(),
            Self::SparseElement(map) => map.size_hint(),
        }
    }
}

impl ExactSizeIterator for IndexPropertyKeys<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Dense(vec) => vec.len(),
            Self::HoleyElement(elements) => elements.remaining(),
            Self::SparseProperty(map) => map.len(),
            Self::SparseElement(map) => map.len(),
        }
    }
}

impl FusedIterator for IndexPropertyKeys<'_> {}

/// An iterator over the index values (`Property`) of an `Object`.
#[derive(Debug, Clone)]
#[allow(variant_size_differences)]
pub enum IndexPropertyValues<'a> {
    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseI32(slice::Iter<'a, i32>),

    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseF64(slice::Iter<'a, f64>),

    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseElement(slice::Iter<'a, JsValue>),

    /// An iterator over dense readonly indexed property entries of an `Object`.
    DenseReadOnlyElement(slice::Iter<'a, JsValue>),

    /// An iterator over indexed property values of contiguous storage with absent indices.
    HoleyElement(HoleyIter<'a>),

    /// An iterator over sparse, `HashMap` backed indexed property entries of an `Object`.
    SparseProperty(hash_map::Values<'a, u32, PropertyDescriptor>),

    /// An iterator over sparse, `HashMap` backed indexed property entries storing values.
    SparseElement(hash_map::Values<'a, u32, JsValue>),
}

impl Iterator for IndexPropertyValues<'_> {
    type Item = PropertyDescriptor;

    fn next(&mut self) -> Option<Self::Item> {
        let value = match self {
            Self::DenseI32(vec) => vec.next().copied()?.into(),
            Self::DenseF64(vec) => vec.next().copied()?.into(),
            Self::DenseElement(vec) => vec.next().cloned()?,
            Self::DenseReadOnlyElement(vec) => {
                return Some(
                    PropertyDescriptorBuilder::new()
                        .writable(false)
                        .configurable(true)
                        .enumerable(true)
                        .value(vec.next()?.clone())
                        .build(),
                );
            }
            Self::HoleyElement(elements) => elements.next()?.1,
            Self::SparseProperty(map) => return map.next().cloned(),
            Self::SparseElement(map) => map.next().cloned()?,
        };

        Some(
            PropertyDescriptorBuilder::new()
                .writable(true)
                .configurable(true)
                .enumerable(true)
                .value(value)
                .build(),
        )
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::DenseI32(vec) => vec.size_hint(),
            Self::DenseF64(vec) => vec.size_hint(),
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => vec.size_hint(),
            Self::HoleyElement(elements) => elements.size_hint(),
            Self::SparseProperty(map) => map.size_hint(),
            Self::SparseElement(map) => map.size_hint(),
        }
    }
}

impl ExactSizeIterator for IndexPropertyValues<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::DenseI32(vec) => vec.len(),
            Self::DenseF64(vec) => vec.len(),
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => vec.len(),
            Self::HoleyElement(elements) => elements.remaining(),
            Self::SparseProperty(map) => map.len(),
            Self::SparseElement(map) => map.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{IndexedProperties, IndexedPropertiesRef, PropertyDescriptorBuilder, PropertyMap};
    use crate::JsValue;
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    use thin_vec::thin_vec;

    fn readonly(value: i32) -> crate::property::PropertyDescriptor {
        PropertyDescriptorBuilder::new()
            .value(JsValue::from(value))
            .writable(false)
            .enumerable(true)
            .configurable(true)
            .build()
    }

    #[test]
    fn inline_storage_survives_moving_out_of_its_gc_box() {
        use crate::{Context, JsObject, builtins::object::OrdinaryObject, js_string};

        // An empty object literal comes from this template, which gives it inline slots.
        let context = Context::default();
        let object = context
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, Vec::new())
            .downcast::<OrdinaryObject>()
            .expect("the template creates an ordinary object");
        assert!(object.borrow().properties.storage.is_inline());
        for index in 0..4 {
            object
                .borrow_mut()
                .insert(js_string!(format!("slot{index}")), readonly(index));
        }
        let weak = object.downgrade();
        let spare = JsObject::<OrdinaryObject>::new_unique(None, OrdinaryObject);
        std::mem::swap(&mut *object.borrow_mut(), &mut *spare.borrow_mut());
        drop(object);
        boa_gc::force_collect();
        assert!(weak.upgrade().is_none());

        let mut moved = std::mem::take(&mut *spare.borrow_mut());
        assert!(moved.properties.storage.is_inline());
        for (index, value) in moved.properties.storage.iter().enumerate() {
            assert_eq!(value.as_number(), Some(index as f64));
        }
        moved.insert(js_string!("fifth"), readonly(4));
        assert!(!moved.properties.storage.is_inline());
        boa_gc::force_collect();
        assert_eq!(moved.properties.storage[4].as_number(), Some(4.0));
    }

    #[test]
    fn unique_shape_growth_keeps_slots_and_advances_the_layout_version() {
        let mut properties = PropertyMap::default();
        let first = crate::js_string!("first").into();
        let second = crate::js_string!("second").into();
        assert!(!properties.insert(&first, readonly(1)));
        let shape_address = properties.shape.to_addr_usize();
        let first_slot = properties.shape.lookup(&first);
        let version = properties.shape.layout_version();

        assert!(!properties.insert(&second, readonly(2)));
        assert_eq!(properties.shape.to_addr_usize(), shape_address);
        assert_eq!(properties.shape.layout_version(), version + 1);
        assert_eq!(properties.shape.lookup(&first), first_slot);
        assert_eq!(properties.get(&second).unwrap().value(), Some(&2.into()));
    }

    #[test]
    fn contiguous_readonly_properties_use_dense_storage() {
        let mut properties = IndexedProperties::default();
        for index in 0..100 {
            assert!(!properties.insert(index, readonly(index as i32), None));
        }
        assert!(matches!(
            properties.as_ref(),
            IndexedPropertiesRef::DenseReadOnlyElement(_)
        ));
    }

    fn writable(value: impl Into<JsValue>) -> crate::property::PropertyDescriptor {
        PropertyDescriptorBuilder::new()
            .value(value)
            .writable(true)
            .enumerable(true)
            .configurable(true)
            .build()
    }

    fn keys(properties: &IndexedProperties) -> Vec<u32> {
        let mut keys: Vec<_> = properties.keys().collect();
        keys.sort_unstable();
        assert_eq!(keys.len(), properties.iter().len());
        assert_eq!(keys.len(), properties.values().len());
        assert!(keys.iter().all(|key| properties.contains_key(*key)));
        keys
    }

    #[test]
    fn truncate_holey_elements_preserves_the_prefix_across_bitmap_words() {
        let indices = (0..260).filter(|i| !matches!(i, 3 | 60..=127 | 130 | 195..=198));
        for len in [
            0, 1, 3, 4, 60, 63, 64, 65, 127, 128, 129, 130, 192, 259, 260, 300,
        ] {
            let mut properties = IndexedProperties::default();
            for index in indices.clone() {
                properties.insert(index, writable(index), None);
            }
            properties.truncate(len, None).unwrap();
            let expected: Vec<_> = indices.clone().take_while(|&i| i < len).collect();
            assert_eq!(keys(&properties), expected, "truncate to {len}");
            if len <= 4 {
                assert!(matches!(
                    properties.as_ref(),
                    IndexedPropertiesRef::DenseI32(_)
                ));
            }
            for index in 0..260 {
                let replaced = properties.insert(index, writable(index), None);
                assert_eq!(replaced, expected.contains(&index));
            }
            assert!(matches!(
                properties.as_ref(),
                IndexedPropertiesRef::DenseI32(_)
            ));
        }
    }

    #[test]
    fn truncate_preserves_readonly_and_sparse_values() {
        let mut properties = IndexedProperties::default();
        for index in 0..8 {
            properties.insert(index, readonly(index as i32), None);
        }
        properties.truncate(2, None).unwrap();
        assert_eq!(keys(&properties), [0, 1]);
        assert_eq!(properties.get(1).unwrap().writable(), Some(false));

        let mut sparse = IndexedProperties::default();
        for index in [1, 100_000, u32::MAX - 1] {
            sparse.insert(index, writable(index), None);
        }
        sparse.truncate(100_000, None).unwrap();
        assert_eq!(keys(&sparse), [1]);
    }

    #[test]
    fn descending_insertions_end_in_dense_storage() {
        for len in [2, 63, 64, 65, 200, 1024] {
            let mut properties = IndexedProperties::default();
            for index in (0..len).rev() {
                assert!(matches!(
                    properties.as_ref(),
                    IndexedPropertiesRef::DenseI32(_) | IndexedPropertiesRef::HoleyElement(_)
                ));
                assert!(!properties.contains_key(index));
                assert!(!properties.insert(index, writable(index), None));
                assert_eq!(keys(&properties), (index..len).collect::<Vec<_>>());
            }
            let IndexedPropertiesRef::DenseI32(values) = properties.as_ref() else {
                panic!("{properties:?}");
            };
            assert!(values.iter().copied().eq(0..len as i32));
        }
    }

    #[test]
    fn holey_storage_keeps_absent_indices_and_mixed_values() {
        let mut properties = IndexedProperties::default();
        assert!(!properties.insert(70, writable(1), None));
        assert!(!properties.insert(3, writable(0.5), None));
        assert!(!properties.insert(5, writable(crate::js_string!("text")), None));
        assert!(properties.insert(3, writable(-0.0), None));
        assert!(matches!(
            properties.as_ref(),
            IndexedPropertiesRef::HoleyElement(_)
        ));
        assert_eq!(keys(&properties), [3, 5, 70]);
        let value = properties.get(3).unwrap().value().unwrap().as_number();
        assert_eq!(value.unwrap().to_bits(), (-0.0_f64).to_bits());
        assert!(properties.get(0).is_none() && properties.get(71).is_none());

        assert!(!properties.remove(4, None));
        assert!(properties.remove(70, None));
        assert_eq!(keys(&properties), [3, 5]);
        assert!(!properties.insert(70, readonly(2), None));
        assert!(matches!(
            properties.as_ref(),
            IndexedPropertiesRef::SparseProperty(_)
        ));
        assert_eq!(keys(&properties), [3, 5, 70]);
        assert_eq!(properties.get(5).unwrap().writable(), Some(true));
    }

    #[test]
    fn removed_dense_elements_leave_holes_that_can_be_filled() {
        let mut properties = IndexedProperties::default();
        for index in 0..130 {
            properties.insert(index, writable(index), None);
        }
        assert!(properties.remove(64, None));
        assert!(!properties.remove(64, None));
        assert!(matches!(
            properties.as_ref(),
            IndexedPropertiesRef::HoleyElement(_)
        ));
        assert_eq!(keys(&properties).len(), 129);
        for index in (65..130).rev() {
            assert!(properties.remove(index, None));
        }
        assert!(matches!(
            properties.as_ref(),
            IndexedPropertiesRef::DenseI32(values) if values.len() == 64
        ));
        assert!(!properties.insert(65, writable(65), None));
        assert!(!properties.insert(64, writable(64), None));
        assert!(matches!(
            properties.as_ref(),
            IndexedPropertiesRef::DenseI32(values) if values.len() == 66
        ));
    }

    #[test]
    fn distant_elements_use_sparse_storage() {
        let mut properties = IndexedProperties::default();
        properties.insert(0, writable(0), None);
        properties.insert(u32::MAX - 1, writable(1), None);
        assert!(matches!(
            properties.as_ref(),
            IndexedPropertiesRef::SparseElement(_)
        ));
        assert_eq!(keys(&properties), [0, u32::MAX - 1]);

        // Short gaps stay contiguous only while enough indices are present.
        let mut properties = IndexedProperties::default();
        for index in (0..4096).step_by(512) {
            properties.insert(index, writable(index), None);
        }
        assert!(matches!(
            properties.as_ref(),
            IndexedPropertiesRef::SparseElement(_)
        ));
        assert_eq!(
            keys(&properties),
            (0..4096).step_by(512).collect::<Vec<_>>()
        );
    }

    #[test]
    fn dense_search_preserves_match_order_and_scan_count() {
        use crate::{JsObject, builtins::array::ArraySearch, object::DenseI32Vec};

        const LEN: usize = 19;

        fn check(storage: IndexedProperties, needle: &JsValue) {
            let properties = PropertyMap {
                indexed_properties: storage,
                ..PropertyMap::default()
            };
            for start in 0..=LEN as u32 {
                for end in start..=LEN as u32 {
                    for kind in [
                        ArraySearch::IndexOf,
                        ArraySearch::LastIndexOf,
                        ArraySearch::Includes,
                    ] {
                        let mut scanned = 0;
                        let matches = |&i: &u32| {
                            scanned += 1;
                            let value = properties
                                .get_indexed_data_property(i)
                                .expect("dense element");
                            kind.matches(needle, &value)
                        };
                        let found = if kind == ArraySearch::LastIndexOf {
                            (start..end).rfind(matches)
                        } else {
                            (start..end).find(matches)
                        };
                        assert_eq!(
                            properties.find_contiguous_own_data(start, end, needle, kind),
                            Ok((found, scanned)),
                            "range {start}..{end}, needle {needle:?}"
                        );
                    }
                }
            }
        }

        // Exercise every alignment, partial chunks, misses and duplicate matches.
        let needle = JsValue::from(JsObject::with_null_proto());
        let other = JsValue::from(JsObject::with_null_proto());
        for first in 0..LEN {
            let mut values =
                super::DenseElementVec::from_iter(std::iter::repeat_n(other.clone(), LEN));
            let mut integers = [i32::MIN; LEN];
            let mut floats = [0.5; LEN];
            for i in [first, LEN - 1] {
                values[i] = needle.clone();
                integers[i] = 0;
                floats[i] = -0.0;
            }
            check(
                IndexedProperties::dense_readonly_element(values.clone()),
                &needle,
            );
            check(IndexedProperties::dense_element(values), &needle);
            check(
                IndexedProperties::dense_i32(DenseI32Vec::from_slice(&integers)),
                &JsValue::new(-0.0),
            );
            check(
                IndexedProperties::dense_f64(floats.into_iter().collect()),
                &JsValue::new(0),
            );
            floats[first] = f64::NAN;
            check(
                IndexedProperties::dense_f64(floats.into_iter().collect()),
                &JsValue::new(f64::NAN),
            );
        }
    }

    #[test]
    fn dense_wrapping_sum_handles_vector_boundaries_and_unaligned_slices() {
        let values = std::array::from_fn::<_, 99, _>(|i| [i32::MIN, -7, i32::MAX, 11][i % 4]);
        let properties = PropertyMap {
            indexed_properties: IndexedProperties::dense_i32(super::DenseI32Vec::from_slice(
                &values,
            )),
            ..PropertyMap::default()
        };
        for start in 0..16 {
            for end in start..=values.len() {
                let expected = values[start..end]
                    .iter()
                    .copied()
                    .fold(i32::MAX, i32::wrapping_add);
                assert_eq!(
                    properties.wrapping_sum_contiguous_i32(start as u32, end as u32, i32::MAX),
                    Some(expected),
                    "{start}..{end}"
                );
            }
        }
    }

    #[test]
    fn contiguous_i32_sum_requires_an_exact_dense_range_and_wraps() {
        let properties = PropertyMap {
            indexed_properties: IndexedProperties::dense_i32(
                crate::object::DenseI32Vec::from_slice(&[i32::MAX, 1, 7, -2]),
            ),
            ..PropertyMap::default()
        };

        assert_eq!(
            properties.wrapping_sum_contiguous_i32(0, 2, 0),
            Some(i32::MIN)
        );
        assert_eq!(properties.wrapping_sum_contiguous_i32(2, 4, 10), Some(15));
        assert_eq!(properties.wrapping_sum_contiguous_i32(3, 5, 0), None);
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[test]
    fn shared_literal_detaches_on_write_and_releases_each_owner_once() {
        use crate::{Context, builtins::Array};
        use std::rc::Rc;
        let context = Context::default();
        let literal = Rc::new(super::SharedI32::new(&[3, 5, 7]));
        let (_, mut a) = literal.instantiate();
        let (len, b) = literal.instantiate();
        assert_eq!(a.raw, b.raw);
        assert_eq!(Rc::strong_count(&literal), 3);
        assert_eq!(a.dense_len(), Some(3));
        assert!(!a.needs_trace());
        assert!(a.replace_dense(1, &11.into(), None));
        assert_eq!(a.dense_value(1), Some(11.into()));
        assert_eq!(b.dense_value(1), Some(5.into()));
        assert_eq!(Rc::strong_count(&literal), 2);
        let (_, c) = literal.instantiate();
        assert_eq!(c.tag(), super::TAG_DENSE_I32);
        assert_eq!(c.dense_value(1), Some(5.into()));
        let weak = Rc::downgrade(&literal);
        let array = context
            .intrinsics()
            .templates()
            .array()
            .create_with_indexed_properties(Array, [len.into()], b);
        drop(literal);
        boa_gc::force_collect();
        assert_eq!(weak.strong_count(), 1);
        assert_eq!(
            array.borrow().properties.indexed_properties.dense_value(2),
            Some(7.into())
        );
        drop(array);
        boa_gc::force_collect();
        assert!(weak.upgrade().is_none());
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[test]
    fn jit_indexed_properties_layout_matches_runtime() {
        unsafe fn read_raw(props: &IndexedProperties) -> u64 {
            unsafe { *std::ptr::from_ref(props).cast::<u64>() }
        }
        unsafe fn read_tag(props: &IndexedProperties) -> i64 {
            (unsafe { read_raw(props) } as i64) & IndexedProperties::JIT_TAG_MASK
        }
        unsafe fn read_hdr(props: &IndexedProperties) -> *const usize {
            ((unsafe { read_raw(props) } as i64) & IndexedProperties::JIT_PTR_MASK) as usize
                as *const usize
        }
        unsafe fn read_len(hdr: *const usize) -> usize {
            unsafe { *hdr.byte_add(IndexedProperties::JIT_THIN_VEC_LEN_OFFSET) }
        }

        // Empty DenseI32
        let empty_i32 = IndexedProperties::dense_i32(crate::object::DenseI32Vec::new());
        unsafe {
            assert_eq!(read_tag(&empty_i32), IndexedProperties::JIT_DENSE_I32_TAG);
            assert_eq!(read_len(read_hdr(&empty_i32)), 0);
        }

        // Non-empty DenseI32
        let dense_i32 =
            IndexedProperties::dense_i32(crate::object::DenseI32Vec::from_slice(&[11, -22, 33]));
        unsafe {
            assert_eq!(read_tag(&dense_i32), IndexedProperties::JIT_DENSE_I32_TAG);
            let hdr = read_hdr(&dense_i32);
            assert_eq!(read_len(hdr), 3);
            let data = hdr
                .byte_add(IndexedProperties::JIT_THIN_VEC_DATA_OFFSET)
                .cast::<i32>();
            assert_eq!(*data.add(0), 11);
            assert_eq!(*data.add(1), -22);
            assert_eq!(*data.add(2), 33);
        }

        // Empty & non-empty DenseF64
        let empty_floats = IndexedProperties::dense_f64(super::ThinVec::new());
        unsafe {
            assert_eq!(
                read_tag(&empty_floats),
                IndexedProperties::JIT_DENSE_F64_TAG
            );
            assert_eq!(read_len(read_hdr(&empty_floats)), 0);
        }
        let floats = IndexedProperties::dense_f64(thin_vec![1.5, -2.25]);
        unsafe {
            assert_eq!(read_tag(&floats), IndexedProperties::JIT_DENSE_F64_TAG);
            let hdr = read_hdr(&floats);
            assert_eq!(read_len(hdr), 2);
            let data = hdr
                .byte_add(IndexedProperties::JIT_THIN_VEC_DATA_OFFSET)
                .cast::<f64>();
            assert_eq!((*data.add(0)).to_bits(), 1.5_f64.to_bits());
            assert_eq!((*data.add(1)).to_bits(), (-2.25_f64).to_bits());
        }

        // Empty & non-empty DenseElement
        let empty_el = IndexedProperties::dense_element(super::DenseElementVec::new());
        unsafe {
            assert_eq!(
                read_tag(&empty_el),
                IndexedProperties::JIT_DENSE_ELEMENT_TAG
            );
            assert_eq!(read_len(read_hdr(&empty_el)), 0);
        }
        let dense_el = IndexedProperties::dense_element(super::DenseElementVec::from_slice(&[
            JsValue::new(7),
            JsValue::from(true),
        ]));
        unsafe {
            assert_eq!(
                read_tag(&dense_el),
                IndexedProperties::JIT_DENSE_ELEMENT_TAG
            );
            let hdr = read_hdr(&dense_el);
            assert_eq!(read_len(hdr), 2);
            let data = hdr
                .byte_add(IndexedProperties::JIT_THIN_VEC_DATA_OFFSET)
                .cast::<u64>();
            assert_eq!(*data.add(0), JsValue::new(7).jit_bits());
            assert_eq!(*data.add(1), JsValue::from(true).jit_bits());
        }
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(miri)
    ))]
    #[test]
    fn static_interned_shared_i32_deduplicates_is_trivial_and_detaches() {
        let h1 = super::SharedI32::intern_or_rc(&[10, 20, 30, 40]);
        let h2 = super::SharedI32::intern_or_rc(&[10, 20, 30, 40]);
        let (_, mut a) = h1.instantiate();
        let (_, b) = h2.instantiate();
        assert_eq!(a.raw, b.raw);
        assert!(a.is_trivial_drop());
        assert!(b.is_trivial_drop());
        assert_eq!(a.dense_value(2), Some(30.into()));

        // Mutating detaches only `a` into private `DenseI32` storage.
        assert!(a.replace_dense(1, &99.into(), None));
        assert!(!a.is_trivial_drop());
        assert!(b.is_trivial_drop());
        assert_eq!(a.dense_value(1), Some(99.into()));
        assert_eq!(b.dense_value(1), Some(20.into()));

        // Long literals (>32 elements) fall back to `Rc<SharedI32>` (non-trivial drop).
        let long: Vec<i32> = (0..40).collect();
        let h_long = super::SharedI32::intern_or_rc(&long);
        let (_, long_props) = h_long.instantiate();
        assert!(!long_props.is_trivial_drop());
        assert_eq!(long_props.dense_len(), Some(40));
    }
}
