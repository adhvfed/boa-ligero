use super::{
    DenseElementVec, JsPrototype, ObjectStorage, PropertyDescriptor, PropertyKey,
    shape::{
        ChangeTransitionAction, RootShape, Shape, UniqueShape,
        property_table::PropertyTableInner,
        shared_shape::TransitionKey,
        slot::{Slot, SlotAttributes, SlotIndex},
    },
};
use crate::{
    JsValue,
    builtins::{Number, array::ArraySearch},
    property::PropertyDescriptorBuilder,
};
use boa_gc::{Finalize, Trace};
use rustc_hash::FxHashMap;
use std::{collections::hash_map, iter::FusedIterator};
use thin_vec::ThinVec;

mod holey;
pub use holey::{HoleyElements, HoleyIter};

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
#[derive(Debug)]
#[repr(C, u8)]
pub enum IndexedProperties {
    /// Dense [`i32`] storage.
    DenseI32(crate::object::DenseI32Vec) = 0,

    /// Dense [`f64`] storage.
    DenseF64(ThinVec<f64>) = 1,

    /// Dense [`JsValue`] storage.
    DenseElement(DenseElementVec) = 2,

    /// Dense [`JsValue`] storage for readonly, enumerable, configurable data
    /// properties. Web IDL snapshot collections commonly expose contiguous
    /// indexed properties with exactly these attributes.
    DenseReadOnlyElement(DenseElementVec) = 3,

    /// Contiguous storage with absent indices.
    HoleyElement(Box<HoleyElements>) = 4,

    /// Sparse storage that only keeps element values.
    SparseElement(Box<FxHashMap<u32, JsValue>>) = 5,

    /// Sparse storage that keeps full property descriptors.
    SparseProperty(Box<FxHashMap<u32, PropertyDescriptor>>) = 6,
}

impl IndexedProperties {
    #[cold]
    #[inline(never)]
    unsafe fn trace_slow(&self, tracer: &mut boa_gc::Tracer) {
        match self {
            Self::HoleyElement(elements) => {
                // SAFETY: Forwarding trace to holey storage.
                unsafe { Trace::trace(&**elements, tracer) };
            }
            Self::SparseElement(map) => {
                for value in map.values() {
                    // SAFETY: Forwarding trace to each sparse value.
                    unsafe { Trace::trace(value, tracer) };
                }
            }
            Self::SparseProperty(map) => {
                for descriptor in map.values() {
                    // SAFETY: Forwarding trace to each sparse descriptor.
                    unsafe { Trace::trace(descriptor, tracer) };
                }
            }
            Self::DenseI32(_)
            | Self::DenseF64(_)
            | Self::DenseElement(_)
            | Self::DenseReadOnlyElement(_) => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn trace_non_roots_slow(&self) {
        match self {
            Self::HoleyElement(elements) => {
                // SAFETY: Forwarding trace_non_roots to holey storage.
                unsafe { Trace::trace_non_roots(&**elements) };
            }
            Self::SparseElement(map) => {
                for value in map.values() {
                    // SAFETY: Forwarding trace_non_roots to each sparse value.
                    unsafe { Trace::trace_non_roots(value) };
                }
            }
            Self::SparseProperty(map) => {
                for descriptor in map.values() {
                    // SAFETY: Forwarding trace_non_roots to each sparse descriptor.
                    unsafe { Trace::trace_non_roots(descriptor) };
                }
            }
            Self::DenseI32(_)
            | Self::DenseF64(_)
            | Self::DenseElement(_)
            | Self::DenseReadOnlyElement(_) => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    fn run_finalizer_slow(&self) {
        match self {
            Self::HoleyElement(elements) => {
                Trace::run_finalizer(&**elements);
            }
            Self::SparseElement(map) => {
                for value in map.values() {
                    Trace::run_finalizer(value);
                }
            }
            Self::SparseProperty(map) => {
                for descriptor in map.values() {
                    Trace::run_finalizer(descriptor);
                }
            }
            Self::DenseI32(_)
            | Self::DenseF64(_)
            | Self::DenseElement(_)
            | Self::DenseReadOnlyElement(_) => unreachable!(),
        }
    }

    /// Whether this indexed property storage may contain GC-traced references.
    #[inline]
    pub(super) const fn needs_trace(&self) -> bool {
        !matches!(self, Self::DenseI32(_) | Self::DenseF64(_))
    }

    /// Whether this indexed property storage is an unallocated empty `DenseI32` (the default for
    /// ordinary objects without indexed properties).
    #[inline]
    #[cfg(not(feature = "trace"))]
    pub(super) fn is_empty_dense_i32(&self) -> bool {
        matches!(self, Self::DenseI32(vec) if vec.is_empty_unallocated())
    }

    /// Drops all non-GC-object resources owned by `self` during GC sweep
    /// (`!boa_gc::finalizer_safe()`).
    ///
    /// # Safety
    ///
    /// Must be called at most once, only when `!boa_gc::finalizer_safe()`, and `self`
    /// must not be used or dropped afterwards.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(super) unsafe fn drop_in_sweep(&mut self) {
        if self.is_empty_dense_i32() {
            return;
        }
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.drop_in_sweep_non_empty() };
    }

    #[cfg(not(feature = "trace"))]
    #[inline(never)]
    unsafe fn drop_in_sweep_non_empty(&mut self) {
        match self {
            Self::DenseI32(vec) => {
                // SAFETY: Caller guarantees `self` will not be dropped again.
                unsafe { std::ptr::drop_in_place(vec) };
            }
            Self::DenseF64(vec) => {
                // SAFETY: Caller guarantees `self` will not be dropped again.
                unsafe { std::ptr::drop_in_place(vec) };
            }
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => {
                let len = vec.len();
                if len > 0 {
                    let data = vec.as_mut_ptr();
                    // SAFETY: Setting length to 0 keeps the heap buffer owned by `vec` so
                    // `ThinVec::drop` frees it without re-dropping elements. During GC sweep,
                    // `Gc::drop` is a no-op, so only non-object heap pointers need dropping.
                    unsafe { vec.set_len(0) };
                    for i in 0..len {
                        // SAFETY: `i < len`, so the slot held an initialized `JsValue`.
                        let slot = unsafe { data.add(i) };
                        // SAFETY: Reading the value's tag bits only.
                        let value = unsafe { &*slot };
                        if value.has_pointer() && !value.is_object() {
                            // SAFETY: Non-object heap pointer is dropped once before buffer free.
                            unsafe { std::ptr::drop_in_place(slot) };
                        }
                    }
                }
                // SAFETY: `vec` has length 0; drop frees the backing buffer if allocated.
                unsafe { std::ptr::drop_in_place(vec) };
            }
            Self::HoleyElement(elements) => {
                // SAFETY: Caller guarantees `self` will not be dropped again.
                unsafe { std::ptr::drop_in_place(elements) };
            }
            Self::SparseElement(map) => {
                // SAFETY: Caller guarantees `self` will not be dropped again.
                unsafe { std::ptr::drop_in_place(map) };
            }
            Self::SparseProperty(map) => {
                // SAFETY: Caller guarantees `self` will not be dropped again.
                unsafe { std::ptr::drop_in_place(map) };
            }
        }
    }

    #[cfg(not(feature = "trace"))]
    #[inline(never)]
    unsafe fn finalize_and_drop_dense_elements(
        vec: &mut DenseElementVec,
        cascade: &boa_gc::CascadeSink,
    ) {
        #[cold]
        #[inline(never)]
        unsafe fn drop_dense_element_slow(slot: *mut JsValue) {
            // SAFETY: Caller guarantees `*slot` is a non-object heap pointer or final-ref string
            // that will not be dropped again.
            unsafe {
                let value = &mut *slot;
                if value.is_string() {
                    value.drop_string_in_place();
                } else {
                    std::ptr::drop_in_place(value);
                }
            }
        }

        let len = vec.len();
        if len > 0 {
            let data = vec.as_mut_ptr();
            // SAFETY: Setting length to 0 keeps the buffer owned by `vec` so
            // `ThinVec::drop` frees it without re-dropping elements.
            unsafe { vec.set_len(0) };
            let mut cursor = cascade.cursor();
            let mut slot = data;
            // SAFETY: `data..end` spans all `len` initialized `JsValue` elements.
            let end = unsafe { data.add(len) };
            while slot < end {
                // SAFETY: `slot < end`, so the slot holds an initialized `JsValue`.
                if !unsafe { (*slot).try_finalize_in_sweep_fast(&mut cursor) } {
                    // SAFETY: `*slot` holds a non-object pointer or final-ref string.
                    unsafe { drop_dense_element_slow(slot) };
                }
                // SAFETY: `slot < end`, advancing within `data..=end`.
                slot = unsafe { slot.add(1) };
            }
            cursor.finish();
        }
        // SAFETY: `vec` has length 0; drop frees the backing buffer if allocated.
        unsafe { std::ptr::drop_in_place(vec) };
    }

    #[cfg(not(feature = "trace"))]
    #[cold]
    #[inline(never)]
    unsafe fn finalize_and_drop_sparse(&mut self) {
        match self {
            Self::HoleyElement(elements) => {
                Trace::run_finalizer(&**elements);
                // SAFETY: Caller guarantees `self` will not be dropped again.
                unsafe { std::ptr::drop_in_place(elements) };
            }
            Self::SparseElement(map) => {
                for value in map.values() {
                    Trace::run_finalizer(value);
                }
                // SAFETY: Caller guarantees `self` will not be dropped again.
                unsafe { std::ptr::drop_in_place(map) };
            }
            Self::SparseProperty(map) => {
                for descriptor in map.values() {
                    Trace::run_finalizer(descriptor);
                }
                // SAFETY: Caller guarantees `self` will not be dropped again.
                unsafe { std::ptr::drop_in_place(map) };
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
        match self {
            Self::DenseI32(vec) => {
                // SAFETY: `DenseI32` holds no GC references; free buffer once.
                unsafe { std::ptr::drop_in_place(vec) };
            }
            Self::DenseF64(vec) => {
                // SAFETY: `DenseF64` holds no GC references; free buffer once.
                unsafe { std::ptr::drop_in_place(vec) };
            }
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => {
                // SAFETY: Forwarded to caller's contract.
                unsafe { Self::finalize_and_drop_dense_elements(vec, cascade) };
            }
            Self::HoleyElement(_) | Self::SparseElement(_) | Self::SparseProperty(_) => {
                // SAFETY: Forwarded to caller's contract.
                unsafe { self.finalize_and_drop_sparse() };
            }
        }
    }
}

#[cfg(not(feature = "trace"))]
impl Drop for IndexedProperties {
    #[inline]
    fn drop(&mut self) {
        if let Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) = self {
            let len = vec.len();
            if len > 0 && !boa_gc::finalizer_safe() {
                let data = vec.as_mut_ptr();
                // SAFETY: Setting length to 0 keeps the heap buffer allocated (owned by `vec`
                // so `ThinVec::drop` frees it without re-dropping elements). During GC sweep,
                // `Gc::drop` is a no-op, so only non-object heap pointers need dropping.
                unsafe { vec.set_len(0) };
                for i in 0..len {
                    // SAFETY: `i < len`, so the slot held an initialized `JsValue`.
                    let slot = unsafe { data.add(i) };
                    // SAFETY: Reading the value's tag bits only.
                    let value = unsafe { &*slot };
                    if value.has_pointer() && !value.is_object() {
                        // SAFETY: Non-object heap pointer is dropped once before buffer free.
                        unsafe { std::ptr::drop_in_place(slot) };
                    }
                }
            }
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
        match self {
            Self::DenseI32(_) | Self::DenseF64(_) => {}
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => {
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
        match self {
            Self::DenseI32(_) | Self::DenseF64(_) => {}
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => {
                for value in vec {
                    // SAFETY: Forwarding trace_non_roots to each element.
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
        match self {
            Self::DenseI32(_) | Self::DenseF64(_) => {}
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => {
                for value in vec {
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
        Self::DenseI32(crate::object::DenseI32Vec::new())
    }
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl IndexedProperties {
    pub(crate) const JIT_DENSE_I32_TAG: i64 = 0;
    #[allow(
        dead_code,
        reason = "used in layout assertions and DenseF64 tag documentation"
    )]
    pub(crate) const JIT_DENSE_F64_TAG: i64 = 1;
    pub(crate) const JIT_DENSE_ELEMENT_TAG: i64 = 2;
    /// Byte offset of the dense vector header pointer inside `#[repr(C, u8)] IndexedProperties`.
    pub(crate) const JIT_THIN_VEC_OFFSET: usize = align_of::<DenseElementVec>();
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
        Self::DenseElement(elements)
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
        let value = match self {
            Self::DenseI32(vec) => vec.get(key as usize).copied()?.into(),
            Self::DenseF64(vec) => vec.get(key as usize).copied()?.into(),
            Self::DenseElement(vec) => vec.get(key as usize)?.clone(),
            Self::DenseReadOnlyElement(vec) => {
                return Some(
                    PropertyDescriptorBuilder::new()
                        .writable(false)
                        .enumerable(true)
                        .configurable(true)
                        .value(vec.get(key as usize)?.clone())
                        .build(),
                );
            }
            Self::HoleyElement(elements) => elements.get(key)?,
            Self::SparseElement(map) => map.get(&key)?.clone(),
            Self::SparseProperty(map) => return map.get(&key).cloned(),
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
        let value = match self {
            Self::DenseI32(vec) => vec.get(key as usize).copied().map(JsValue::from),
            Self::DenseF64(vec) => vec.get(key as usize).copied().map(JsValue::from),
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => {
                vec.get(key as usize).cloned()
            }
            Self::HoleyElement(elements) => elements.get(key),
            Self::SparseElement(map) => map.get(&key).cloned(),
            Self::SparseProperty(_) => return None,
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
        let mut descriptors = match self {
            Self::DenseI32(vec) => Self::convert_dense_to_sparse(vec),
            Self::DenseF64(vec) => Self::convert_dense_to_sparse(vec),
            Self::DenseElement(vec) => Self::convert_dense_to_sparse(vec),
            Self::DenseReadOnlyElement(vec) => Self::convert_readonly_dense_to_sparse(vec),
            Self::HoleyElement(_) | Self::SparseElement(_) => self.iter().collect(),
            Self::SparseProperty(map) => {
                return map.insert(key, property).is_some();
            }
        };

        let replaced = descriptors.insert(key, property).is_some();
        *self = Self::SparseProperty(Box::new(descriptors));
        replaced
    }

    /// Inserts a property descriptor with the specified key.
    fn insert(&mut self, key: u32, property: PropertyDescriptor) -> bool {
        if let Some(value) = Self::property_readonly_value(&property) {
            return match self {
                Self::DenseI32(vec) if vec.is_empty() && key == 0 => {
                    *self = Self::DenseReadOnlyElement(DenseElementVec::from_iter([value.clone()]));
                    false
                }
                Self::DenseReadOnlyElement(vec) if key <= vec.len() as u32 => {
                    if key == vec.len() as u32 {
                        vec.push(value.clone());
                        false
                    } else {
                        vec[key as usize] = value.clone();
                        true
                    }
                }
                _ => self.convert_to_sparse_and_insert(key, property),
            };
        }

        let Some(value) = Self::property_simple_value(&property) else {
            return self.convert_to_sparse_and_insert(key, property);
        };

        if let Some(replaced) = self.insert_dense(key, value) {
            return replaced;
        }

        match self {
            // Creating a hole.
            Self::DenseI32(_) | Self::DenseF64(_) | Self::DenseElement(_) => {
                let len = self.dense_len().expect("dense storage");
                if HoleyElements::can_extend(len, len, key) {
                    let mut elements = HoleyElements::from_dense(std::mem::take(self));
                    elements.insert(key, value);
                    *self = Self::HoleyElement(Box::new(elements));
                    return false;
                }
                let mut values = self.take_values();
                let replaced = values.insert(key, value.clone()).is_some();
                *self = Self::SparseElement(Box::new(values));
                replaced
            }
            Self::HoleyElement(elements) => {
                if !HoleyElements::can_extend(elements.len(), elements.count(), key) {
                    let mut values = self.take_values();
                    let replaced = values.insert(key, value.clone()).is_some();
                    *self = Self::SparseElement(Box::new(values));
                    return replaced;
                }
                let replaced = elements.insert(key, value);
                if elements.is_full() {
                    *self = elements.take_dense();
                }
                replaced
            }
            Self::DenseReadOnlyElement(_) => self.convert_to_sparse_and_insert(key, property),
            Self::SparseElement(map) => map.insert(key, value.clone()).is_some(),
            Self::SparseProperty(map) => {
                let descriptor = PropertyDescriptorBuilder::new()
                    .value(value.clone())
                    .writable(true)
                    .enumerable(true)
                    .configurable(true)
                    .build();
                map.insert(key, descriptor).is_some()
            }
        }
    }

    /// Insert a value into writable dense storage without creating a hole.
    ///
    /// Returns whether the value replaced another one, or `None` if the
    /// insertion needs another storage method.
    fn insert_dense(&mut self, key: u32, value: &JsValue) -> Option<bool> {
        match self {
            // Fast Path: contiguous array access without creating holes.
            Self::DenseI32(vec) if key <= vec.len() as u32 => {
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
                    return Some(self.widen_i32_to_f64_insert(key, num));
                }

                Some(self.widen_i32_to_element_insert(key, value))
            }
            Self::DenseF64(vec) if key <= vec.len() as u32 => {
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

                Some(self.widen_f64_to_element_insert(key, value))
            }
            Self::DenseElement(vec) if key <= vec.len() as u32 => {
                let len = vec.len() as u32;

                // If the key is pointing one past the last element, we push it!
                //
                // Since the previous key is the current key - 1. Meaning that the elements are continuous.
                if key == len {
                    vec.push(value.clone());
                    return Some(false);
                }

                // If the key points at an already taken index, set it.
                vec[key as usize] = value.clone();
                Some(true)
            }
            _ => None,
        }
    }

    /// The number of elements in writable dense storage.
    pub(crate) fn dense_len(&self) -> Option<usize> {
        match self {
            Self::DenseI32(vec) => Some(vec.len()),
            Self::DenseF64(vec) => Some(vec.len()),
            Self::DenseElement(vec) => Some(vec.len()),
            _ => None,
        }
    }

    /// Read an element of writable dense storage.
    #[inline]
    fn dense_value(&self, key: u32) -> Option<JsValue> {
        match self {
            Self::DenseI32(vec) => vec.get(key as usize).copied().map(JsValue::from),
            Self::DenseF64(vec) => vec.get(key as usize).copied().map(JsValue::from),
            Self::DenseElement(vec) => vec.get(key as usize).cloned(),
            _ => None,
        }
    }

    /// Read a data property from storage other than writable dense storage.
    #[inline(never)]
    fn other_data_value(&self, key: u32) -> Option<JsValue> {
        match self {
            Self::DenseReadOnlyElement(vec) => vec.get(key as usize).cloned(),
            Self::HoleyElement(elements) => elements.get(key),
            Self::SparseElement(map) => map.get(&key).cloned(),
            Self::SparseProperty(map) => {
                let descriptor = map.get(&key)?;
                if descriptor.is_accessor_descriptor() {
                    None
                } else {
                    Some(descriptor.value().cloned().unwrap_or_default())
                }
            }
            Self::DenseI32(_) | Self::DenseF64(_) | Self::DenseElement(_) => None,
        }
    }

    /// Replace a value in holey storage or a sparse map of values.
    #[inline(never)]
    fn replace_other(&mut self, key: u32, value: &JsValue) -> bool {
        match self {
            Self::HoleyElement(elements) => elements.replace(key, value),
            Self::SparseElement(map) => map
                .get_mut(&key)
                .map(|element| *element = value.clone())
                .is_some(),
            _ => false,
        }
    }

    /// Extend writable dense storage to `len` elements with a primitive.
    fn fill_dense(&mut self, len: usize) {
        match self {
            Self::DenseI32(vec) => vec.resize(len, 0),
            Self::DenseF64(vec) => vec.resize(len, 0.0),
            Self::DenseElement(vec) => vec.resize(len, JsValue::new(0)),
            _ => unreachable!("writable dense storage"),
        }
    }

    fn truncate_dense(&mut self, len: usize) {
        match self {
            Self::DenseI32(vec) => vec.truncate(len),
            Self::DenseF64(vec) => vec.truncate(len),
            Self::DenseElement(vec) => vec.truncate(len),
            _ => unreachable!("writable dense storage"),
        }
    }

    /// Replace an existing element of writable dense storage.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn replace_dense(&mut self, key: u32, value: &JsValue) -> bool {
        let index = key as usize;
        match self {
            Self::DenseI32(vec) => {
                let Some(element) = vec.get_mut(index) else {
                    return false;
                };
                if let Some(value) = value.as_i32() {
                    *element = value;
                    return true;
                }
            }
            Self::DenseF64(vec) => {
                let Some(element) = vec.get_mut(index) else {
                    return false;
                };
                if let Some(value) = value.as_number() {
                    *element = value;
                    return true;
                }
            }
            Self::DenseElement(vec) => {
                let Some(element) = vec.get_mut(index) else {
                    return false;
                };
                *element = value.clone();
                return true;
            }
            _ => return false,
        }
        self.promote_dense(index, value);
        true
    }

    /// Store an in-range element that requires a wider dense representation.
    #[cold]
    fn promote_dense(&mut self, index: usize, value: &JsValue) {
        if let Self::DenseI32(vec) = self
            && let Some(value) = value.as_number()
        {
            let mut vec: ThinVec<_> = vec.iter().copied().map(f64::from).collect();
            vec[index] = value;
            *self = Self::DenseF64(vec);
            return;
        }

        let mut vec = self
            .to_dense_values()
            .expect("promotion requires writable dense elements");
        vec[index] = value.clone();
        *self = Self::DenseElement(vec);
    }

    /// Copy the elements of writable dense storage.
    fn to_dense_values(&self) -> Option<DenseElementVec> {
        match self {
            Self::DenseI32(vec) => Some(vec.iter().copied().map(JsValue::from).collect()),
            Self::DenseF64(vec) => Some(vec.iter().copied().map(JsValue::from).collect()),
            Self::DenseElement(vec) => Some(vec.clone()),
            _ => None,
        }
    }

    /// Take the values of dense or holey storage with writable elements.
    fn take_values(&mut self) -> FxHashMap<u32, JsValue> {
        match self {
            Self::DenseI32(vec) => Self::convert_dense_to_sparse_values(vec),
            Self::DenseF64(vec) => Self::convert_dense_to_sparse_values(vec),
            Self::DenseElement(vec) => Self::convert_dense_to_sparse_values(vec),
            Self::HoleyElement(elements) => elements.entries().collect(),
            _ => unreachable!("writable contiguous storage"),
        }
    }

    /// Removes a property descriptor with the specified key.
    fn remove(&mut self, key: u32) -> bool {
        match self {
            // Fast Paths: contiguous storage.
            //
            // If the key is pointing at the last element, then we pop it.
            Self::DenseI32(vec) if (key + 1) == vec.len() as u32 => {
                vec.pop();
                true
            }
            // If the key is out of range then don't do anything.
            Self::DenseI32(vec) if key >= vec.len() as u32 => false,
            Self::DenseF64(vec) if (key + 1) == vec.len() as u32 => {
                vec.pop();
                true
            }
            Self::DenseF64(vec) if key >= vec.len() as u32 => false,
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec)
                if (key + 1) == vec.len() as u32 =>
            {
                vec.pop();
                true
            }
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec)
                if key >= vec.len() as u32 =>
            {
                false
            }
            Self::HoleyElement(elements) => {
                let removed = elements.remove(key);
                if elements.is_full() {
                    *self = elements.take_dense();
                } else if !elements.is_dense_enough() {
                    *self = Self::SparseElement(Box::new(self.take_values()));
                }
                removed
            }
            // Slow Paths: non-contiguous storage.
            Self::SparseElement(map) => map.remove(&key).is_some(),
            Self::SparseProperty(map) => map.remove(&key).is_some(),
            Self::DenseReadOnlyElement(vec) => {
                let mut descriptors = Self::convert_readonly_dense_to_sparse(vec);
                let removed = descriptors.remove(&key).is_some();
                *self = Self::SparseProperty(Box::new(descriptors));
                removed
            }
            // Creating a hole.
            Self::DenseI32(_) | Self::DenseF64(_) | Self::DenseElement(_) => {
                let mut elements = HoleyElements::from_dense(std::mem::take(self));
                let removed = elements.remove(key);
                *self = Self::HoleyElement(Box::new(elements));
                removed
            }
        }
    }

    /// Check if we contain the key to a property descriptor.
    fn contains_key(&self, key: u32) -> bool {
        match self {
            Self::DenseI32(vec) => (0..vec.len() as u32).contains(&key),
            Self::DenseF64(vec) => (0..vec.len() as u32).contains(&key),
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => {
                (0..vec.len() as u32).contains(&key)
            }
            Self::HoleyElement(elements) => elements.contains(key),
            Self::SparseElement(map) => map.contains_key(&key),
            Self::SparseProperty(map) => map.contains_key(&key),
        }
    }

    #[cold]
    #[inline(never)]
    fn widen_i32_to_f64_insert(&mut self, key: u32, num: f64) -> bool {
        let Self::DenseI32(vec) = self else {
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
        // SAFETY: `ThinVec<i32>::drop` cannot unwind; dropping `vec` directly and writing the
        // new variant avoids running the full 7-variant `IndexedProperties::drop` match.
        unsafe {
            std::ptr::drop_in_place(vec);
            std::ptr::write(self, Self::DenseF64(new_vec));
        }
        replaced
    }

    #[inline(never)]
    fn widen_i32_to_element_insert(&mut self, key: u32, value: &JsValue) -> bool {
        let Self::DenseI32(vec) = self else {
            unreachable!("expected DenseI32");
        };
        let len = vec.len();
        let mut new_vec = DenseElementVec::with_capacity((len + 1).max(4));
        let replaced = if len == 0 {
            new_vec.push(value.clone());
            false
        } else {
            new_vec.extend(vec.iter().copied().map(JsValue::from));
            if key as usize == len {
                new_vec.push(value.clone());
                false
            } else {
                new_vec[key as usize] = value.clone();
                true
            }
        };
        // SAFETY: `DenseI32Vec::drop` cannot unwind; dropping `vec` directly and writing the
        // new variant avoids running the full 7-variant `IndexedProperties::drop` match.
        unsafe {
            std::ptr::drop_in_place(vec);
            std::ptr::write(self, Self::DenseElement(new_vec));
        }
        replaced
    }

    #[cold]
    #[inline(never)]
    fn widen_f64_to_element_insert(&mut self, key: u32, value: &JsValue) -> bool {
        let Self::DenseF64(vec) = self else {
            unreachable!("expected DenseF64");
        };
        let len = vec.len();
        let mut new_vec = DenseElementVec::with_capacity((len + 1).max(4));
        let replaced = if len == 0 {
            new_vec.push(value.clone());
            false
        } else {
            new_vec.extend(vec.iter().copied().map(JsValue::from));
            if key as usize == len {
                new_vec.push(value.clone());
                false
            } else {
                new_vec[key as usize] = value.clone();
                true
            }
        };
        // SAFETY: `ThinVec<f64>::drop` cannot unwind; dropping `vec` directly and writing the
        // new variant avoids running the full 7-variant `IndexedProperties::drop` match.
        unsafe {
            std::ptr::drop_in_place(vec);
            std::ptr::write(self, Self::DenseElement(new_vec));
        }
        replaced
    }

    /// Pushes a value to the end of the dense indexed properties.
    ///
    /// Returns `true` if the push succeeded (storage is dense), `false` if
    /// the storage is sparse and the caller should fall back to the slow path.
    ///
    /// Handles type transitions: `DenseI32` → `DenseF64` → `DenseElement`.
    pub(crate) fn push_dense(&mut self, value: &JsValue) -> bool {
        match self {
            Self::DenseI32(vec) => {
                if let Some(i) = value.as_i32() {
                    vec.push(i);
                } else if let Some(n) = value.as_number() {
                    let len = vec.len() as u32;
                    self.widen_i32_to_f64_insert(len, n);
                } else {
                    let len = vec.len() as u32;
                    self.widen_i32_to_element_insert(len, value);
                }
                true
            }
            Self::DenseF64(vec) => {
                if let Some(n) = value.as_number() {
                    vec.push(n);
                } else {
                    let len = vec.len() as u32;
                    self.widen_f64_to_element_insert(len, value);
                }
                true
            }
            Self::DenseElement(vec) => {
                vec.push(value.clone());
                true
            }
            Self::DenseReadOnlyElement(_)
            | Self::HoleyElement(_)
            | Self::SparseElement(_)
            | Self::SparseProperty(_) => false,
        }
    }

    /// Sets the elements `start..end` of writable dense storage to `value`, and
    /// appends the ones past its end. The elements after `end` stay. Widens the
    /// storage when `value` needs it.
    /// Returns `false`, and changes nothing, when the storage is not writable
    /// dense storage or `start` is past its end.
    pub(crate) fn fill_dense_range(&mut self, start: usize, end: usize, value: &JsValue) -> bool {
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
        match self {
            Self::DenseI32(vec) if let Some(value) = value.as_i32() => {
                vec[start..kept].fill(value);
                vec.resize(end.max(len), value);
            }
            Self::DenseI32(vec) if let Some(value) = value.as_number() => {
                let mut wide: ThinVec<f64> = vec.iter().copied().map(f64::from).collect();
                wide[start..kept].fill(value);
                wide.resize(end.max(len), value);
                *self = Self::DenseF64(wide);
            }
            Self::DenseF64(vec) if let Some(value) = value.as_number() => {
                vec[start..kept].fill(value);
                vec.resize(end.max(len), value);
            }
            Self::DenseElement(vec) => {
                vec[start..kept].fill(value.clone());
                vec.resize(end.max(len), value.clone());
            }
            _ => {
                let mut values = self
                    .to_dense_values()
                    .expect("writable dense storage has values");
                values[start..kept].fill(value.clone());
                values.resize(end.max(len), value.clone());
                *self = Self::DenseElement(values);
            }
        }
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
        match self {
            Self::DenseI32(vec) => vec.pop().map(JsValue::from),
            Self::DenseF64(vec) => vec.pop().map(JsValue::from),
            Self::DenseElement(vec) => vec.pop(),
            Self::DenseReadOnlyElement(_)
            | Self::HoleyElement(_)
            | Self::SparseElement(_)
            | Self::SparseProperty(_) => None,
        }
    }

    /// Transform this array into a sparse array if it isn't so already.
    pub(crate) fn transform_to_sparse(&mut self) {
        match &*self {
            Self::DenseI32(v) => {
                *self = Self::SparseElement(Box::new(
                    v.into_iter()
                        .copied()
                        .enumerate()
                        .map(|(i, v)| (i as u32, JsValue::from(v)))
                        .collect(),
                ));
            }
            Self::DenseF64(v) => {
                *self = Self::SparseElement(Box::new(
                    v.into_iter()
                        .copied()
                        .enumerate()
                        .map(|(i, v)| (i as u32, JsValue::from(v)))
                        .collect(),
                ));
            }
            Self::DenseElement(v) => {
                *self = Self::SparseElement(Box::new(
                    v.into_iter()
                        .enumerate()
                        .map(|(i, v)| (i as u32, v.clone()))
                        .collect(),
                ));
            }
            Self::HoleyElement(elements) => {
                *self = Self::SparseElement(Box::new(elements.entries().collect()));
            }
            Self::DenseReadOnlyElement(v) => {
                *self = Self::SparseProperty(Box::new(
                    v.into_iter()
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
                ));
            }
            _ => {}
        }
    }

    fn iter(&self) -> IndexProperties<'_> {
        match self {
            Self::DenseI32(vec) => IndexProperties::DenseI32(vec.iter().enumerate()),
            Self::DenseF64(vec) => IndexProperties::DenseF64(vec.iter().enumerate()),
            Self::DenseElement(vec) => IndexProperties::DenseElement(vec.iter().enumerate()),
            Self::DenseReadOnlyElement(vec) => {
                IndexProperties::DenseReadOnlyElement(vec.iter().enumerate())
            }
            Self::HoleyElement(elements) => IndexProperties::HoleyElement(elements.entries()),
            Self::SparseElement(map) => IndexProperties::SparseElement(map.iter()),
            Self::SparseProperty(map) => IndexProperties::SparseProperty(map.iter()),
        }
    }

    fn keys(&self) -> IndexPropertyKeys<'_> {
        match self {
            Self::DenseI32(vec) => IndexPropertyKeys::Dense(0..vec.len() as u32),
            Self::DenseF64(vec) => IndexPropertyKeys::Dense(0..vec.len() as u32),
            Self::DenseElement(vec) | Self::DenseReadOnlyElement(vec) => {
                IndexPropertyKeys::Dense(0..vec.len() as u32)
            }
            Self::HoleyElement(elements) => IndexPropertyKeys::HoleyElement(elements.entries()),
            Self::SparseElement(map) => IndexPropertyKeys::SparseElement(map.keys()),
            Self::SparseProperty(map) => IndexPropertyKeys::SparseProperty(map.keys()),
        }
    }

    fn values(&self) -> IndexPropertyValues<'_> {
        match self {
            Self::DenseI32(vec) => IndexPropertyValues::DenseI32(vec.iter()),
            Self::DenseF64(vec) => IndexPropertyValues::DenseF64(vec.iter()),
            Self::DenseElement(vec) => IndexPropertyValues::DenseElement(vec.iter()),
            Self::DenseReadOnlyElement(vec) => {
                IndexPropertyValues::DenseReadOnlyElement(vec.iter())
            }
            Self::HoleyElement(elements) => IndexPropertyValues::HoleyElement(elements.entries()),
            Self::SparseElement(map) => IndexPropertyValues::SparseElement(map.values()),
            Self::SparseProperty(map) => IndexPropertyValues::SparseProperty(map.values()),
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
    pub(crate) indexed_properties: IndexedProperties,

    pub(crate) shape: Shape,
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
    /// Create a new [`PropertyMap`].
    #[must_use]
    #[inline]
    pub fn new(shape: Shape, indexed_properties: IndexedProperties) -> Self {
        Self {
            indexed_properties,
            shape,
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
        let shape = root_shape.shape().change_prototype_transition(prototype);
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
            return self.indexed_properties.insert(index.get(), property);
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
                self.shape = transition.shape;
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
            }

            if attributes.is_accessor_descriptor() {
                if attributes.has_get() {
                    self.storage[index] = property
                        .get()
                        .cloned()
                        .map(JsValue::new)
                        .unwrap_or_default();
                }
                if attributes.has_set() {
                    self.storage[index + 1] = property
                        .set()
                        .cloned()
                        .map(JsValue::new)
                        .unwrap_or_default();
                }
            } else {
                self.storage[index] = property.expect_value().clone();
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
            self.storage
                .push(property.value().cloned().unwrap_or_default());
        }

        false
    }

    /// Append a new own data property with the default literal attributes.
    pub(crate) fn try_insert_default_named(&mut self, key: &PropertyKey, value: &JsValue) -> bool {
        if matches!(key, PropertyKey::Index(_)) || self.shape.lookup(key).is_some() {
            return false;
        }

        self.append_named_slot(
            key,
            SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE,
        );
        self.storage.push(value.clone());
        true
    }

    fn append_named_slot(&mut self, key: &PropertyKey, attributes: SlotAttributes) {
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
            return self.indexed_properties.remove(index.get());
        }
        if let Some(slot) = self.shape.lookup(key) {
            // shift all elements when removing.
            if slot.attributes.is_accessor_descriptor() {
                self.storage.remove(slot.index as usize + 1);
            }
            self.storage.remove(slot.index as usize);

            self.shape = self.shape.remove_property_transition(key);
            return true;
        }

        false
    }

    /// Overrides all the indexed properties, setting it to dense storage.
    pub(crate) fn override_indexed_properties(&mut self, properties: DenseElementVec) {
        self.indexed_properties = IndexedProperties::DenseElement(properties);
    }

    /// Get an own indexed data property's value without materializing its full
    /// descriptor. Returns `None` for holes and accessor properties so callers
    /// can fall back to ordinary lookup and preserve observable behavior.
    pub(crate) fn get_indexed_data_property(&self, index: u32) -> Option<JsValue> {
        match &self.indexed_properties {
            IndexedProperties::DenseI32(properties) => {
                properties.get(index as usize).copied().map(JsValue::from)
            }
            IndexedProperties::DenseF64(properties) => {
                properties.get(index as usize).copied().map(JsValue::from)
            }
            IndexedProperties::DenseElement(properties) => properties.get(index as usize).cloned(),
            properties => properties.other_data_value(index),
        }
    }

    /// Compare four independent object identities per branch. Only dense own
    /// data is inspected, so looking past a match cannot invoke user code.
    fn find_object(values: &[JsValue], search: &JsValue) -> Option<usize> {
        let (chunks, tail) = values.as_chunks::<4>();
        for (i, chunk) in chunks.iter().enumerate() {
            let [a, b, c, d] = chunk;
            if search.same_object(a)
                | search.same_object(b)
                | search.same_object(c)
                | search.same_object(d)
            {
                return chunk
                    .iter()
                    .position(|v| search.same_object(v))
                    .map(|j| i * 4 + j);
            }
        }
        tail.iter()
            .position(|v| search.same_object(v))
            .map(|j| chunks.len() * 4 + j)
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
        let (limit, offset) = match &self.indexed_properties {
            IndexedProperties::DenseI32(values) => {
                let limit = dense(values.len())?;
                let offset = search.as_number().and_then(|number| {
                    let needle = number as i32;
                    // Includes -0, which is equal to integer zero in both comparisons.
                    if !Number::equal(f64::from(needle), number) {
                        return None;
                    }
                    let mut values = values[start as usize..limit as usize].iter();
                    if reverse {
                        values.rposition(|&n| n == needle)
                    } else {
                        values.position(|&n| n == needle)
                    }
                });
                (limit, offset)
            }
            IndexedProperties::DenseF64(values) => {
                let limit = dense(values.len())?;
                let offset = search.as_number().and_then(|number| {
                    let mut values = values[start as usize..limit as usize].iter();
                    if reverse {
                        values.rposition(|&n| Number::equal(n, number))
                    } else if kind == ArraySearch::Includes && number.is_nan() {
                        values.position(|n| n.is_nan())
                    } else {
                        values.position(|&n| Number::equal(n, number))
                    }
                });
                (limit, offset)
            }
            IndexedProperties::DenseElement(values)
            | IndexedProperties::DenseReadOnlyElement(values) => {
                let limit = dense(values.len())?;
                let mut values = values[start as usize..limit as usize].iter();
                // Strict equality and SameValueZero both use identity for objects.
                let offset = if search.is_object() {
                    let matches = |v: &JsValue| search.same_object(v);
                    if reverse {
                        values.rposition(matches)
                    } else {
                        Self::find_object(values.as_slice(), search)
                    }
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
        let IndexedProperties::DenseI32(values) = &self.indexed_properties else {
            return None;
        };
        let values = values.get(start as usize..end as usize)?;
        Some(
            values
                .iter()
                .fold(initial, |sum, value| sum.wrapping_add(*value)),
        )
    }

    /// Replace the value of an existing indexed property in storage where
    /// every property is writable. Returns `false` without any change if the
    /// property is absent or the storage keeps property attributes.
    #[inline]
    pub(crate) fn replace_element(&mut self, index: u32, value: &JsValue) -> bool {
        self.indexed_properties.replace_dense(index, value)
            || self.indexed_properties.replace_other(index, value)
    }

    /// Returns the vec of dense indexed properties if they exist.
    pub(crate) fn to_dense_indexed_properties(&self) -> Option<DenseElementVec> {
        self.indexed_properties.to_dense_values()
    }

    /// Returns the vec of dense indexed properties if they exist.
    pub(crate) fn dense_indexed_properties_mut(&mut self) -> Option<&mut DenseElementVec> {
        if let IndexedProperties::DenseElement(properties) = &mut self.indexed_properties {
            Some(properties)
        } else {
            None
        }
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
    DenseI32(std::iter::Enumerate<std::slice::Iter<'a, i32>>),

    /// An iterator over dense f64, Vec backed indexed property entries of an `Object`.
    DenseF64(std::iter::Enumerate<std::slice::Iter<'a, f64>>),

    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseElement(std::iter::Enumerate<std::slice::Iter<'a, JsValue>>),

    /// An iterator over dense readonly indexed property entries of an `Object`.
    DenseReadOnlyElement(std::iter::Enumerate<std::slice::Iter<'a, JsValue>>),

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
    DenseI32(std::slice::Iter<'a, i32>),

    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseF64(std::slice::Iter<'a, f64>),

    /// An iterator over dense, Vec backed indexed property entries of an `Object`.
    DenseElement(std::slice::Iter<'a, JsValue>),

    /// An iterator over dense readonly indexed property entries of an `Object`.
    DenseReadOnlyElement(std::slice::Iter<'a, JsValue>),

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
    use super::{IndexedProperties, PropertyDescriptorBuilder, PropertyMap};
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
            assert!(!properties.insert(index, readonly(index as i32)));
        }
        assert!(matches!(
            properties,
            IndexedProperties::DenseReadOnlyElement(_)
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
    fn descending_insertions_end_in_dense_storage() {
        for len in [2, 63, 64, 65, 200, 1024] {
            let mut properties = IndexedProperties::default();
            for index in (0..len).rev() {
                assert!(matches!(
                    properties,
                    IndexedProperties::DenseI32(_) | IndexedProperties::HoleyElement(_)
                ));
                assert!(!properties.contains_key(index));
                assert!(!properties.insert(index, writable(index)));
                assert_eq!(keys(&properties), (index..len).collect::<Vec<_>>());
            }
            let IndexedProperties::DenseI32(values) = &properties else {
                panic!("{properties:?}");
            };
            assert!(values.iter().copied().eq(0..len as i32));
        }
    }

    #[test]
    fn holey_storage_keeps_absent_indices_and_mixed_values() {
        let mut properties = IndexedProperties::default();
        assert!(!properties.insert(70, writable(1)));
        assert!(!properties.insert(3, writable(0.5)));
        assert!(!properties.insert(5, writable(crate::js_string!("text"))));
        assert!(properties.insert(3, writable(-0.0)));
        assert!(matches!(properties, IndexedProperties::HoleyElement(_)));
        assert_eq!(keys(&properties), [3, 5, 70]);
        let value = properties.get(3).unwrap().value().unwrap().as_number();
        assert_eq!(value.unwrap().to_bits(), (-0.0_f64).to_bits());
        assert!(properties.get(0).is_none() && properties.get(71).is_none());

        assert!(!properties.remove(4));
        assert!(properties.remove(70));
        assert_eq!(keys(&properties), [3, 5]);
        assert!(!properties.insert(70, readonly(2)));
        assert!(matches!(properties, IndexedProperties::SparseProperty(_)));
        assert_eq!(keys(&properties), [3, 5, 70]);
        assert_eq!(properties.get(5).unwrap().writable(), Some(true));
    }

    #[test]
    fn removed_dense_elements_leave_holes_that_can_be_filled() {
        let mut properties = IndexedProperties::default();
        for index in 0..130 {
            properties.insert(index, writable(index));
        }
        assert!(properties.remove(64));
        assert!(!properties.remove(64));
        assert!(matches!(properties, IndexedProperties::HoleyElement(_)));
        assert_eq!(keys(&properties).len(), 129);
        for index in (65..130).rev() {
            assert!(properties.remove(index));
        }
        assert!(matches!(&properties, IndexedProperties::DenseI32(values) if values.len() == 64));
        assert!(!properties.insert(65, writable(65)));
        assert!(!properties.insert(64, writable(64)));
        assert!(matches!(&properties, IndexedProperties::DenseI32(values) if values.len() == 66));
    }

    #[test]
    fn distant_elements_use_sparse_storage() {
        let mut properties = IndexedProperties::default();
        properties.insert(0, writable(0));
        properties.insert(u32::MAX - 1, writable(1));
        assert!(matches!(properties, IndexedProperties::SparseElement(_)));
        assert_eq!(keys(&properties), [0, u32::MAX - 1]);

        // Short gaps stay contiguous only while enough indices are present.
        let mut properties = IndexedProperties::default();
        for index in (0..4096).step_by(512) {
            properties.insert(index, writable(index));
        }
        assert!(matches!(properties, IndexedProperties::SparseElement(_)));
        assert_eq!(
            keys(&properties),
            (0..4096).step_by(512).collect::<Vec<_>>()
        );
    }

    #[test]
    fn dense_identity_search_preserves_the_first_match_and_scan_count() {
        use crate::{JsObject, builtins::array::ArraySearch};

        let needle = JsValue::from(JsObject::with_null_proto());
        let other = JsValue::from(JsObject::with_null_proto());
        for first in 0..=13 {
            let mut values =
                super::DenseElementVec::from_iter(std::iter::repeat_n(other.clone(), 14));
            values[first] = needle.clone();
            values[13] = needle.clone();
            let properties = PropertyMap {
                indexed_properties: IndexedProperties::DenseElement(values),
                ..PropertyMap::default()
            };
            for start in 0..=14_u32 {
                for end in start..=14 {
                    let found = (start..end).find(|&i| i as usize == first || i == 13);
                    let scanned = found.map_or(end - start, |i| i - start + 1);
                    for kind in [ArraySearch::IndexOf, ArraySearch::Includes] {
                        assert_eq!(
                            properties.find_contiguous_own_data(start, end, &needle, kind),
                            Ok((found, u64::from(scanned))),
                            "range {start}..{end}, first match at {first}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn contiguous_i32_sum_requires_an_exact_dense_range_and_wraps() {
        let properties = PropertyMap {
            indexed_properties: IndexedProperties::DenseI32(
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
    fn jit_indexed_properties_layout_matches_runtime() {
        unsafe fn read_tag(props: &IndexedProperties) -> i64 {
            i64::from(unsafe { *std::ptr::from_ref(props).cast::<u8>() })
        }
        unsafe fn read_hdr(props: &IndexedProperties) -> *const u8 {
            unsafe {
                *std::ptr::from_ref(props)
                    .cast::<u8>()
                    .add(IndexedProperties::JIT_THIN_VEC_OFFSET)
                    .cast::<*const u8>()
            }
        }
        unsafe fn read_len(hdr: *const u8) -> usize {
            unsafe {
                *hdr.add(IndexedProperties::JIT_THIN_VEC_LEN_OFFSET)
                    .cast::<usize>()
            }
        }

        // Empty DenseI32
        let empty_i32 = IndexedProperties::DenseI32(crate::object::DenseI32Vec::new());
        unsafe {
            assert_eq!(read_tag(&empty_i32), IndexedProperties::JIT_DENSE_I32_TAG);
            assert_eq!(read_len(read_hdr(&empty_i32)), 0);
        }

        // Non-empty DenseI32
        let dense_i32 =
            IndexedProperties::DenseI32(crate::object::DenseI32Vec::from_slice(&[11, -22, 33]));
        unsafe {
            assert_eq!(read_tag(&dense_i32), IndexedProperties::JIT_DENSE_I32_TAG);
            let hdr = read_hdr(&dense_i32);
            assert_eq!(read_len(hdr), 3);
            let data = hdr
                .add(IndexedProperties::JIT_THIN_VEC_DATA_OFFSET)
                .cast::<i32>();
            assert_eq!(*data.add(0), 11);
            assert_eq!(*data.add(1), -22);
            assert_eq!(*data.add(2), 33);
        }

        // Empty & non-empty DenseF64
        let empty_f64 = IndexedProperties::DenseF64(super::ThinVec::new());
        unsafe {
            assert_eq!(read_tag(&empty_f64), IndexedProperties::JIT_DENSE_F64_TAG);
            assert_eq!(read_len(read_hdr(&empty_f64)), 0);
        }
        let dense_f64 = IndexedProperties::DenseF64(thin_vec![1.5, -2.25]);
        unsafe {
            assert_eq!(read_tag(&dense_f64), IndexedProperties::JIT_DENSE_F64_TAG);
            let hdr = read_hdr(&dense_f64);
            assert_eq!(read_len(hdr), 2);
            let data = hdr
                .add(IndexedProperties::JIT_THIN_VEC_DATA_OFFSET)
                .cast::<f64>();
            assert_eq!((*data.add(0)).to_bits(), 1.5_f64.to_bits());
            assert_eq!((*data.add(1)).to_bits(), (-2.25_f64).to_bits());
        }

        // Empty & non-empty DenseElement
        let empty_el = IndexedProperties::DenseElement(super::DenseElementVec::new());
        unsafe {
            assert_eq!(
                read_tag(&empty_el),
                IndexedProperties::JIT_DENSE_ELEMENT_TAG
            );
            assert_eq!(read_len(read_hdr(&empty_el)), 0);
        }
        let dense_el = IndexedProperties::DenseElement(super::DenseElementVec::from_slice(&[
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
                .add(IndexedProperties::JIT_THIN_VEC_DATA_OFFSET)
                .cast::<u64>();
            assert_eq!(*data.add(0), JsValue::new(7).jit_bits());
            assert_eq!(*data.add(1), JsValue::from(true).jit_bits());
        }
    }
}
