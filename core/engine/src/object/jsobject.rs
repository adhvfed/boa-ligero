//! This module implements the `JsObject` structure.
//!
//! The `JsObject` is a garbage collected Object.

use super::{
    IndexedProperties, JsPrototype, NativeObject, Object, ObjectData, PropertyMap, WeakJsObject,
    internal_methods::{
        InternalObjectMethods, ORDINARY_INTERNAL_METHODS, READS_NAMED, VTABLE_FLAG_HTML_DDA,
        VTABLE_FLAG_NON_ORDINARY_OWN_WRITE, VTABLE_FLAG_NOT_READS_ALL, VTABLE_FLAG_NOT_READS_NAMED,
        VTABLE_TAG_ARRAY, VTABLE_TAG_ORDINARY, vtable_from_tag, vtable_tag,
    },
    shape::{RootShape, Shape, SharedShape},
    storage::ObjectStorage,
};
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
use crate::builtins::array::ARRAY_EXOTIC_INTERNAL_METHODS;
use crate::{
    Context, JsData, JsResult, JsString, JsSymbol, JsValue,
    builtins::{
        array_buffer::{ArrayBuffer, BufferObject, SharedArrayBuffer},
        function::OrdinaryFunction,
        object::OrdinaryObject,
    },
    context::intrinsics::Intrinsics,
    error::JsNativeError,
    js_error, js_string,
    property::{PropertyDescriptor, PropertyKey},
    value::PreferredType,
};
use boa_gc::{self, Finalize, Gc, GcBox, GcRef, GcRefCell, GcRefMut, Trace};
use core::ptr::fn_addr_eq;
use std::any::TypeId;
use std::collections::HashSet;
use std::{
    cell::RefCell,
    collections::HashMap,
    error::Error,
    fmt::{self, Debug, Display},
    hash::Hash,
    mem::ManuallyDrop,
    result::Result as StdResult,
};

#[cfg(any(not(feature = "jsvalue-enum"), not(feature = "trace")))]
use std::ptr::NonNull;

/// A wrapper type for an immutably borrowed type T.
pub type Ref<'a, T> = GcRef<'a, T>;

/// A wrapper type for a mutably borrowed type T.
pub type RefMut<'a, T> = GcRefMut<'a, T>;

pub(crate) type ErasedVTableObject = VTableObject<ErasedObjectData>;

/// An `Object` with inner data set to `ErasedObjectData`.
pub type ErasedObject = Object<ErasedObjectData>;

/// A erased object data type that must never be used directly.
#[derive(Debug, Clone, Copy, Trace, Finalize)]
// SAFETY: `ErasedObjectData` is a ZST with no custom finalizer or `Drop` implementation.
#[boa_gc(unsafe_no_drop)]
pub struct ErasedObjectData {}

impl JsData for ErasedObjectData {}

thread_local! {
    /// Monotonic counter incremented whenever any `JsObject` is mutably borrowed
    /// through `try_borrow_mut` / dense-grow helpers. Used by the optimizing JIT
    /// to avoid bumping `Tier::const_gen` on re-entry when the interpreter only
    /// executed pure / read-only operations between native calls.
    static OBJECT_MUTATION_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
}

#[inline]
fn bump_object_mutation_epoch() {
    OBJECT_MUTATION_EPOCH.with(|epoch| {
        let next = epoch.get().wrapping_add(1);
        epoch.set(if next == 0 { 1 } else { next });
    });
}

impl JsObject {
    /// Returns the thread-local object mutation epoch.
    #[cfg(all(feature = "jit", not(feature = "jsvalue-enum")))]
    #[inline]
    pub(crate) fn object_mutation_epoch() -> u64 {
        OBJECT_MUTATION_EPOCH.with(std::cell::Cell::get)
    }

    /// Returns a pointer to the thread-local object mutation epoch cell for
    /// JIT fast-path writes that bypass `try_borrow_mut`.
    #[cfg(all(feature = "jit", not(feature = "jsvalue-enum")))]
    #[inline]
    pub(crate) fn object_mutation_epoch_ptr() -> *mut u64 {
        OBJECT_MUTATION_EPOCH.with(std::cell::Cell::as_ptr)
    }
}

/// Garbage collected `Object`.
#[derive(Trace, Finalize)]
#[boa_gc(unsafe_no_drop)]
pub struct JsObject<T: NativeObject = ErasedObjectData> {
    inner: Gc<VTableObject<T>>,
}

impl<T: NativeObject> Clone for JsObject<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<T: NativeObject> JsObject<T> {
    /// Finalizes this object's GC handle directly through `cascade` during sweep.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn finalize_with_cascade(&self, cascade: &boa_gc::CascadeSink) {
        cascade.finalize_gc(&self.inner);
    }

    /// Finalizes this object's GC handle directly through `cursor` during sweep.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn finalize_with_cascade_cursor(&self, cursor: &mut boa_gc::CascadeCursor<'_>) {
        cursor.finalize_gc(&self.inner);
    }

    /// Acquires one counted reference on the underlying `GcBox` (used when moving an uncounted
    /// edge out of `ObjectStorage` into a regular counted `JsValue`).
    ///
    /// # Safety
    ///
    /// Caller guarantees `self` is live and balances the increment with a matching drop.
    #[inline]
    pub(crate) unsafe fn acquire_counted_ref(&self) {
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.inner.inc_ref_raw() };
    }

    /// Releases one counted reference on the underlying `GcBox` (used when converting a counted
    /// `JsObject` into an uncounted `ObjectStorage` edge).
    ///
    /// # Safety
    ///
    /// Caller owns a counted reference to `self` and will not drop it again.
    #[inline]
    pub(crate) unsafe fn release_counted_ref(&self) {
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.inner.dec_ref_raw() };
    }
}

/// An `Object` whose internal-methods vtable is encoded as a packed 32-bit tag inside its
/// `GcRefCell` header alongside the 32-bit borrow flag.
// We have to skip implementing `Debug` for this because not using the
// implementation of `Debug` for `JsObject` could easily cause stack overflows,
// so we have to force our users to debug the `JsObject` instead.
#[allow(missing_debug_implementations)]
#[repr(C)]
pub(crate) struct VTableObject<T: NativeObject + ?Sized> {
    pub(super) object: ManuallyDrop<GcRefCell<Object<T>>>,
}

impl<T: NativeObject + ?Sized> Drop for VTableObject<T> {
    #[inline]
    fn drop(&mut self) {
        #[cold]
        #[inline(never)]
        unsafe fn drop_normal<T: NativeObject + ?Sized>(
            object: &mut ManuallyDrop<GcRefCell<Object<T>>>,
        ) {
            object.get_mut().drop_private_elements_if_any();
            // SAFETY: `VTableObject::drop` runs once and `object` is not used afterwards.
            unsafe { ManuallyDrop::drop(object) };
        }

        #[cfg(not(feature = "trace"))]
        if !boa_gc::finalizer_safe() {
            // SAFETY: `VTableObject::drop` runs once during GC sweep, and `self.object` is
            // `ManuallyDrop`, so its inner `Object<T>` is not dropped again.
            unsafe { self.object.get_mut().drop_in_sweep() };
            return;
        }

        // SAFETY: `VTableObject::drop` runs once.
        unsafe { drop_normal(&mut self.object) };
    }
}

impl<T: NativeObject + ?Sized> Finalize for VTableObject<T> {}

// SAFETY: `vtable` holds only a static reference; `object` is forwarded to `Trace`.
// `VTableObject::drop` only runs a sweep-specialized drop of `object`'s non-GC resources.
unsafe impl<T: NativeObject + ?Sized> Trace for VTableObject<T> {
    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        // SAFETY: Forwarding trace to `self.object`.
        unsafe { Trace::trace(&*self.object, tracer) };
    }

    #[inline]
    unsafe fn trace_batch(first: boa_gc::GcErasedPointer, tracer: &mut boa_gc::Tracer)
    where
        Self: Sized + 'static,
    {
        if !Self::is_plain_zst() {
            // SAFETY: Caller guarantees `first` points to a live `GcBox<Self>`.
            let value = unsafe { first.cast::<GcBox<Self>>().as_ref().value() };
            // SAFETY: Forwarding trace to `value.object`.
            unsafe { Trace::trace(&*value.object, tracer) };
            return;
        }

        // SAFETY: `first` points to a live plain-ZST `VTableObject<T>` whose `data` is a
        // non-traced ZST (guaranteed by `Self::is_plain_zst()`).
        let expected_vtable = unsafe { first.as_ref() }.vtable_ptr();
        let mut cur_node = first;
        let mut last_marked_shape = 0usize;
        let mut cursor = tracer.unchecked_cursor();

        loop {
            // SAFETY: `cur_node` is a live `GcBox<Self>` (either `first` or popped via
            // `pop_same_vtable`, whose vtable matches `expected_vtable`).
            let vobj = unsafe { cur_node.cast::<GcBox<Self>>().as_ref().value() };
            // SAFETY: Single-threaded GC trace; no mutable borrow can begin during tracing.
            if let Ok(obj) = unsafe { vobj.object.try_borrow_unguarded() } {
                let needed = obj.properties.storage.len() + 1;
                if cursor.remaining_capacity() < needed {
                    cursor.finish();
                    tracer.reserve(needed);
                    cursor = tracer.unchecked_cursor();
                }
                let shape_addr = obj.properties.shape.raw_addr();
                if shape_addr != last_marked_shape {
                    // SAFETY: `cursor.remaining_capacity() >= storage.len() + 1`.
                    unsafe { obj.properties.shape.trace_unchecked(&mut cursor) };
                    last_marked_shape = shape_addr;
                }
                // SAFETY: `cursor.remaining_capacity() >= storage.len()`.
                unsafe { obj.properties.storage.trace_unchecked(&mut cursor) };

                if obj.properties.indexed_properties.needs_trace()
                    || obj.properties.storage.has_private_elements()
                {
                    cursor.finish();
                    // SAFETY: Tracing rare indexed properties / private elements.
                    unsafe { obj.trace_rare_fields(tracer) };
                    cursor = tracer.unchecked_cursor();
                }
            }

            // SAFETY: All queued pointers on the mark stack are valid live `GcBox` allocations.
            let Some(next) = (unsafe { cursor.pop_same_vtable(expected_vtable) }) else {
                break;
            };
            cur_node = next;
        }

        cursor.finish();
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to `self.object`.
        unsafe { Trace::trace_non_roots(&*self.object) };
    }

    #[inline]
    fn run_finalizer(&self) {
        Trace::run_finalizer(&*self.object);
    }

    #[cfg(not(feature = "trace"))]
    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink)
    where
        Self: Sized,
    {
        // SAFETY: `this` is an unreachable `VTableObject<T>` being swept while
        // `!boa_gc::finalizer_safe()`, and its `ManuallyDrop` field will not be dropped again.
        unsafe { (*this).object.get_mut().finalize_and_drop_in_sweep(cascade) };
    }

    #[cfg(not(feature = "trace"))]
    #[inline]
    unsafe fn finalize_and_drop_extended_in_sweep(
        this: *mut Self,
        own_payload: NonNull<u8>,
        cascade: &boa_gc::CascadeSink,
    ) -> boa_gc::DropStorage
    where
        Self: Sized,
    {
        // SAFETY: `this` is an unreachable extended `VTableObject<T>` being swept while
        // `!boa_gc::finalizer_safe()`, and `own_payload` is its own trailing storage address.
        unsafe {
            (*this)
                .object
                .get_mut()
                .finalize_and_drop_extended_in_sweep(own_payload, cascade)
        }
    }
}

impl<T: NativeObject + ?Sized> VTableObject<T> {
    /// Whether `T` is a plain ZST whose `VTableObject<T>` has identical memory layout, trace,
    /// finalize, and drop behavior to [`ErasedVTableObject`], allowing all such types to share
    /// monomorphic GC vtable function pointers while retaining distinct `VTable.type_id` values.
    #[inline]
    fn is_plain_zst() -> bool {
        if cfg!(feature = "jsvalue-enum") {
            return false;
        }
        TypeId::of::<T>() == TypeId::of::<OrdinaryObject>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::Array>()
            || TypeId::of::<T>()
                == TypeId::of::<crate::builtins::function::arguments::UnmappedArguments>()
            || TypeId::of::<T>() == TypeId::of::<ErasedObjectData>()
    }
}

impl<T: NativeObject> VTableObject<T> {
    /// Whether finalizing a `VTableObject<T>` is guaranteed not to run custom resurrection code.
    #[inline]
    fn is_non_resurrecting() -> bool {
        if cfg!(feature = "jsvalue-enum") {
            return false;
        }
        !T::needs_finalize_resurrection_check()
            || TypeId::of::<T>() == TypeId::of::<OrdinaryObject>()
            || TypeId::of::<T>() == TypeId::of::<OrdinaryFunction>()
            || TypeId::of::<T>() == TypeId::of::<crate::native_function::NativeFunctionObject>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::function::BoundFunction>()
            || TypeId::of::<T>()
                == TypeId::of::<crate::builtins::function::arguments::UnmappedArguments>()
            || TypeId::of::<T>()
                == TypeId::of::<crate::builtins::function::arguments::MappedArguments>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::date::Date>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::regexp::RegExp>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::error::Error>()
            || TypeId::of::<T>() == TypeId::of::<ArrayBuffer>()
            || TypeId::of::<T>() == TypeId::of::<SharedArrayBuffer>()
            || TypeId::of::<T>() == TypeId::of::<JsString>()
            || TypeId::of::<T>() == TypeId::of::<JsSymbol>()
            || TypeId::of::<T>() == TypeId::of::<crate::JsBigInt>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::array::ArrayIterator>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::string::StringIterator>()
            || TypeId::of::<T>()
                == TypeId::of::<crate::builtins::object::for_in_iterator::ForInIterator>()
            || TypeId::of::<T>()
                == TypeId::of::<crate::builtins::map::ordered_map::OrderedMap<JsValue>>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::set::ordered_set::OrderedSet>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::proxy::Proxy>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::promise::Promise>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::typed_array::TypedArray>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::dataview::DataView>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::generator::Generator>()
            || TypeId::of::<T>() == TypeId::of::<crate::builtins::async_generator::AsyncGenerator>()
    }

    /// Writes all fields of `VTableObject<T>` directly into uninitialized memory at `dst`.
    ///
    /// # Safety
    ///
    /// `dst` must point to properly aligned, writable memory for `VTableObject<T>`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn write_parts_in_place(
        dst: *mut Self,
        vtable: &'static InternalObjectMethods,
        shape: Shape,
        storage: ObjectStorage,
        indexed_properties: IndexedProperties,
        extensible: bool,
        data: T,
    ) {
        // SAFETY: Caller guarantees `dst` is valid for writes of `VTableObject<T>`.
        unsafe {
            let cell_ptr = (&raw mut (*dst).object).cast::<GcRefCell<Object<T>>>();
            let obj_ptr = GcRefCell::init_tag_borrow_and_value_ptr(cell_ptr, vtable_tag(vtable));
            Object::write_in_place(
                obj_ptr,
                shape,
                storage,
                indexed_properties,
                extensible,
                data,
            );
        }
    }

    /// Allocates a `VTableObject<T>` in a `Gc` box by writing all fields directly into the slot.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn alloc_parts_gc(
        vtable: &'static InternalObjectMethods,
        shape: Shape,
        storage: ObjectStorage,
        indexed_properties: IndexedProperties,
        extensible: bool,
        data: T,
    ) -> Gc<Self> {
        if !storage.is_empty() {
            shape.observe_slot_values(&storage);
        }
        let gc = if Self::is_plain_zst() {
            // SAFETY: Plain ZST `VTableObject<T>` has identical layout and trace/finalize/drop
            // semantics to `ErasedVTableObject`; the initializer writes all fields without
            // panicking or collecting.
            unsafe {
                Gc::new_init_canonical::<ErasedVTableObject>(move |dst| {
                    Self::write_parts_in_place(
                        dst,
                        vtable,
                        shape,
                        storage,
                        indexed_properties,
                        extensible,
                        data,
                    );
                })
            }
        } else {
            let non_resurrecting = Self::is_non_resurrecting();
            // SAFETY: The initializer writes every field of `VTableObject<T>` directly without
            // panicking or collecting; `non_resurrecting` matches `Self::is_non_resurrecting()`.
            unsafe {
                Gc::new_init(non_resurrecting, move |dst| {
                    Self::write_parts_in_place(
                        dst,
                        vtable,
                        shape,
                        storage,
                        indexed_properties,
                        extensible,
                        data,
                    );
                })
            }
        };
        // SAFETY: `gc` was just allocated and has no other handles or borrows yet.
        let props = unsafe { &(*gc.object.as_ptr()).properties };
        let is_plain_shared = Self::is_plain_zst() && props.shape.is_shared();
        let no_counted = is_plain_shared
            && !props.indexed_properties.is_non_dense_traced()
            && !props.storage.has_private_elements();
        let trivial_drop = cfg!(not(feature = "trace"))
            && no_counted
            && props.storage.is_empty()
            && props.indexed_properties.is_trivial_drop();
        Gc::set_no_pre_sweep_flags(&gc, trivial_drop, no_counted);
        gc
    }

    /// Allocates a `VTableObject<T>` with exact inline trailing slots for `inline_slots` property
    /// values, writing all fields directly into the arena slot without staging an `Object<T>` on
    /// the stack or capturing fields in a closure across allocation.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn allocate_parts_with_inline_values(
        vtable: &'static InternalObjectMethods,
        mut shape: Shape,
        indexed_properties: IndexedProperties,
        extensible: bool,
        data: T,
        inline_slots: usize,
        exact: bool,
        values: impl Iterator<Item = JsValue>,
    ) -> Gc<Self> {
        debug_assert!((1..=ObjectStorage::MAX_INLINE_VALUES).contains(&inline_slots));
        let bytes = inline_slots * size_of::<JsValue>();
        let always_fits = const {
            Gc::<Self>::fits_trailing_bytes(ObjectStorage::MAX_INLINE_VALUES * size_of::<JsValue>())
        };
        if always_fits || Gc::<Self>::fits_trailing_bytes(bytes) {
            // SAFETY: `fits_trailing_bytes(bytes)` is verified above; all fields are written
            // directly into `*dst` before wrapping `gc_box` without panicking or collecting.
            // `shape` is already cloned before constructing `values`, avoiding `IntoIter` unwind pads.
            let (inner, slots_ptr) = unsafe {
                let (gc_box, dst, slots) = if Self::is_plain_zst() {
                    Gc::<Self>::alloc_with_trailing_bytes_uninit_canonical::<ErasedVTableObject>(
                        bytes,
                    )
                } else {
                    Gc::<Self>::alloc_with_trailing_bytes_uninit(bytes, Self::is_non_resurrecting())
                };
                let (storage, slots_ptr) =
                    ObjectStorage::from_inline_empty_with_ptr(slots, inline_slots);
                if Self::is_plain_zst() {
                    #[cfg(all(
                        feature = "jit",
                        target_pointer_width = "64",
                        not(feature = "jsvalue-enum")
                    ))]
                    debug_assert_eq!(
                        slots_ptr as usize - gc_box.as_ptr() as usize,
                        JsObject::JIT_PAYLOAD_OFFSET
                    );
                    shape.set_inline_storage(true);
                }
                Self::write_parts_in_place(
                    dst,
                    vtable,
                    shape,
                    storage,
                    indexed_properties,
                    extensible,
                    data,
                );
                let gc = Gc::from_raw_box(gc_box);
                (gc, slots_ptr)
            };
            // SAFETY: `inner` was just allocated and has no other handles or borrows yet.
            // Populating via raw pointer avoids `GcRefCell::borrow_mut()` overhead and avoids
            // holding a Rust `&mut` across `values.next()`.
            unsafe {
                let storage = &raw mut (*inner.object.as_ptr()).properties.storage;
                if exact {
                    ObjectStorage::populate_inline_exact_raw(
                        storage,
                        slots_ptr,
                        inline_slots,
                        values,
                    );
                } else {
                    ObjectStorage::populate_inline_raw(storage, slots_ptr, inline_slots, values);
                }
                let props = &(*inner.object.as_ptr()).properties;
                if !props.storage.is_empty() {
                    props.shape.observe_slot_values(&props.storage);
                }
                let is_plain_shared = Self::is_plain_zst() && props.shape.is_shared();
                let no_counted = is_plain_shared
                    && !props.indexed_properties.is_non_dense_traced()
                    && !props.storage.has_private_elements();
                let trivial_drop = cfg!(not(feature = "trace"))
                    && no_counted
                    && props.indexed_properties.is_trivial_drop()
                    && !props.storage.has_non_gc_owned();
                Gc::set_no_pre_sweep_flags(&inner, trivial_drop, no_counted);
            }
            inner
        } else {
            let storage = ObjectStorage::from_values(values);
            Self::alloc_parts_gc(vtable, shape, storage, indexed_properties, extensible, data)
        }
    }

    /// Allocates a `VTableObject<T>` with `inline_slots` inline trailing slots populated from an
    /// exact-size iterator, without closures or overflow branches on the hot path.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn allocate_parts_with_exact_inline_values(
        vtable: &'static InternalObjectMethods,
        mut shape: Shape,
        extensible: bool,
        data: T,
        inline_slots: usize,
        values: impl ExactSizeIterator<Item = JsValue>,
    ) -> Gc<Self> {
        debug_assert!((1..=ObjectStorage::MAX_INLINE_VALUES).contains(&inline_slots));
        let bytes = inline_slots * size_of::<JsValue>();
        let always_fits = const {
            Gc::<Self>::fits_trailing_bytes(ObjectStorage::MAX_INLINE_VALUES * size_of::<JsValue>())
        };
        if always_fits || Gc::<Self>::fits_trailing_bytes(bytes) {
            // SAFETY: `fits_trailing_bytes(bytes)` is verified above; all fields are written
            // directly into `*dst` before wrapping `gc_box` without panicking or collecting.
            let (inner, slots_ptr) = unsafe {
                let (gc_box, dst, slots) = if Self::is_plain_zst() {
                    Gc::<Self>::alloc_with_trailing_bytes_uninit_canonical::<ErasedVTableObject>(
                        bytes,
                    )
                } else {
                    Gc::<Self>::alloc_with_trailing_bytes_uninit(bytes, Self::is_non_resurrecting())
                };
                let (storage, slots_ptr) =
                    ObjectStorage::from_inline_empty_with_ptr(slots, inline_slots);
                if Self::is_plain_zst() {
                    #[cfg(all(
                        feature = "jit",
                        target_pointer_width = "64",
                        not(feature = "jsvalue-enum")
                    ))]
                    debug_assert_eq!(
                        slots_ptr as usize - gc_box.as_ptr() as usize,
                        JsObject::JIT_PAYLOAD_OFFSET
                    );
                    shape.set_inline_storage(true);
                }
                Self::write_parts_in_place(
                    dst,
                    vtable,
                    shape,
                    storage,
                    IndexedProperties::default(),
                    extensible,
                    data,
                );
                let gc = Gc::from_raw_box(gc_box);
                (gc, slots_ptr)
            };
            // SAFETY: `inner` was just allocated and has no other handles or borrows yet.
            unsafe {
                let storage = &raw mut (*inner.object.as_ptr()).properties.storage;
                ObjectStorage::populate_inline_exact_raw(storage, slots_ptr, inline_slots, values);
                let props = &(*inner.object.as_ptr()).properties;
                if !props.storage.is_empty() {
                    props.shape.observe_slot_values(&props.storage);
                }
                let is_plain_shared = Self::is_plain_zst() && props.shape.is_shared();
                let no_counted = is_plain_shared && !props.storage.has_private_elements();
                let trivial_drop =
                    cfg!(not(feature = "trace")) && no_counted && !props.storage.has_non_gc_owned();
                Gc::set_no_pre_sweep_flags(&inner, trivial_drop, no_counted);
            }
            inner
        } else {
            let storage = ObjectStorage::from_values(values);
            Self::alloc_parts_gc(
                vtable,
                shape,
                storage,
                IndexedProperties::default(),
                extensible,
                data,
            )
        }
    }

    /// Allocates a `VTableObject<T>` with `inline_slots` empty inline trailing slots, writing all
    /// fields directly into the arena slot without staging an `Object<T>` on the stack.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn allocate_parts_with_empty_inline_slots(
        vtable: &'static InternalObjectMethods,
        mut shape: Shape,
        extensible: bool,
        data: T,
        inline_slots: usize,
    ) -> Gc<Self> {
        debug_assert!((1..=ObjectStorage::MAX_INLINE_VALUES).contains(&inline_slots));
        let bytes = inline_slots * size_of::<JsValue>();
        let always_fits = const {
            Gc::<Self>::fits_trailing_bytes(ObjectStorage::MAX_INLINE_VALUES * size_of::<JsValue>())
        };
        if always_fits || Gc::<Self>::fits_trailing_bytes(bytes) {
            // SAFETY: `fits_trailing_bytes(bytes)` is verified above; all fields are written
            // directly into `*dst` before wrapping `gc_box` without panicking or collecting.
            unsafe {
                let (gc_box, dst, slots) = if Self::is_plain_zst() {
                    Gc::<Self>::alloc_with_trailing_bytes_uninit_canonical::<ErasedVTableObject>(
                        bytes,
                    )
                } else {
                    Gc::<Self>::alloc_with_trailing_bytes_uninit(bytes, Self::is_non_resurrecting())
                };
                let (storage, slots_ptr) =
                    ObjectStorage::from_inline_empty_with_ptr(slots, inline_slots);
                let _ = slots_ptr;
                if Self::is_plain_zst() {
                    #[cfg(all(
                        feature = "jit",
                        target_pointer_width = "64",
                        not(feature = "jsvalue-enum")
                    ))]
                    debug_assert_eq!(
                        slots_ptr as usize - gc_box.as_ptr() as usize,
                        JsObject::JIT_PAYLOAD_OFFSET
                    );
                    shape.set_inline_storage(true);
                }
                Self::write_parts_in_place(
                    dst,
                    vtable,
                    shape,
                    storage,
                    IndexedProperties::default(),
                    extensible,
                    data,
                );
                let gc = Gc::from_raw_box(gc_box);
                let is_plain_shared =
                    Self::is_plain_zst() && (*gc.object.as_ptr()).properties.shape.is_shared();
                let trivial_drop = cfg!(not(feature = "trace")) && is_plain_shared;
                Gc::set_no_pre_sweep_flags(&gc, trivial_drop, is_plain_shared);
                gc
            }
        } else {
            Self::alloc_parts_gc(
                vtable,
                shape,
                ObjectStorage::default(),
                IndexedProperties::default(),
                extensible,
                data,
            )
        }
    }

    /// Allocates a `VTableObject<T>` in a `Gc` box with the tightest sound resurrection metadata.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn alloc_gc(object: Object<T>, vtable: &'static InternalObjectMethods) -> Gc<Self> {
        // Keep any uncounted `SharedShape` rooted on the Rust stack across `Gc` allocation,
        // which may trigger a full collection before `object` enters the GC heap.
        let _keep_shape = object.properties.shape.clone_shape();
        let value = Self {
            object: ManuallyDrop::new(GcRefCell::new_with_tag(vtable_tag(vtable), object)),
        };
        let gc = if Self::is_plain_zst() {
            // SAFETY: Plain ZST `VTableObject<T>` has identical layout and trace/finalize/drop
            // semantics to `ErasedVTableObject`.
            unsafe {
                Gc::new_init_canonical::<ErasedVTableObject>(move |dst: *mut Self| {
                    dst.write(value);
                })
            }
        } else if Self::is_non_resurrecting() {
            // SAFETY: `Object`'s properties, shape, storage, and private slots have no custom
            // finalizers, and `is_non_resurrecting()` verifies `T` cannot resurrect either.
            unsafe { Gc::new_non_resurrecting(value) }
        } else {
            Gc::new(value)
        };
        // SAFETY: `gc` was just allocated and has no other handles or borrows yet; convert its
        // `ObjectStorage` and dense `IndexedProperties` to heap-owned uncounted `JsObject` edges
        // now that GC cannot run first.
        unsafe {
            let props = &mut (*gc.object.as_ptr()).properties;
            props.storage.adopt_into_gc_box();
            props.indexed_properties.adopt_into_gc_box();
            props.sync_clean_indexed_raw_class();
            let is_plain_shared = Self::is_plain_zst() && props.shape.is_shared();
            let no_counted = is_plain_shared
                && !props.indexed_properties.is_non_dense_traced()
                && !props.storage.has_private_elements();
            let trivial_drop = cfg!(not(feature = "trace"))
                && no_counted
                && props.storage.is_empty()
                && props.indexed_properties.is_trivial_drop();
            Gc::set_no_pre_sweep_flags(&gc, trivial_drop, no_counted);
        }
        gc
    }
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl JsObject {
    pub(crate) const JIT_REF_COUNT_OFFSET: usize = GcBox::<ErasedVTableObject>::REF_COUNT_OFFSET;
    pub(crate) const JIT_REF_COUNT_MASK: u32 = GcBox::<ErasedVTableObject>::REF_COUNT_MASK;
    pub(crate) const JIT_NO_PRE_SWEEP_BIT: u32 = GcBox::<ErasedVTableObject>::NO_PRE_SWEEP_BIT;
    pub(crate) const JIT_NEEDS_BARRIER_BIT: u32 = GcBox::<ErasedVTableObject>::NEEDS_BARRIER_BIT;
    pub(crate) const JIT_TRIVIAL_DROP_BIT: u32 = GcBox::<ErasedVTableObject>::TRIVIAL_DROP_BIT;
    pub(crate) const JIT_IN_UNCOUNTED_LIST_BIT: u32 =
        GcBox::<ErasedVTableObject>::IN_UNCOUNTED_LIST_BIT;
    pub(crate) const JIT_IN_RC_CANDIDATES_BIT: u32 =
        GcBox::<ErasedVTableObject>::IN_RC_CANDIDATES_BIT;
    pub(crate) const JIT_NO_COUNTED_EDGES_BIT: u32 =
        GcBox::<ErasedVTableObject>::NO_COUNTED_EDGES_BIT;
    pub(crate) const JIT_LEAF_TRACE_BIT: u32 = GcBox::<ErasedVTableObject>::LEAF_TRACE_BIT;
    const JIT_CELL_OFFSET: usize = GcBox::<ErasedVTableObject>::VALUE_OFFSET
        + std::mem::offset_of!(ErasedVTableObject, object);
    /// Byte offset of the packed 64-bit little-endian `(vtable_tag: u32, borrow: u32)` word.
    pub(crate) const JIT_TAG_BORROW_OFFSET: usize = {
        assert!(cfg!(target_endian = "little"));
        assert!(GcRefCell::<ErasedObject>::TAG_OFFSET == 0);
        assert!(GcRefCell::<ErasedObject>::BORROW_OFFSET == 4);
        Self::JIT_CELL_OFFSET + GcRefCell::<ErasedObject>::TAG_OFFSET
    };
    pub(crate) const JIT_VTABLE_TAG_OFFSET: usize = Self::JIT_TAG_BORROW_OFFSET;
    pub(crate) const JIT_PROPERTIES_OFFSET: usize = Self::JIT_CELL_OFFSET
        + GcRefCell::<ErasedObject>::VALUE_OFFSET
        + std::mem::offset_of!(ErasedObject, properties);
    const JIT_ORDINARY_DATA_OFFSET: usize = {
        assert!(
            GcBox::<VTableObject<OrdinaryFunction>>::VALUE_OFFSET
                == GcBox::<ErasedVTableObject>::VALUE_OFFSET
        );
        assert!(
            std::mem::offset_of!(VTableObject<OrdinaryFunction>, object)
                == std::mem::offset_of!(ErasedVTableObject, object)
        );
        assert!(
            GcRefCell::<Object<OrdinaryFunction>>::VALUE_OFFSET
                == GcRefCell::<ErasedObject>::VALUE_OFFSET
        );
        Self::JIT_CELL_OFFSET
            + GcRefCell::<Object<OrdinaryFunction>>::VALUE_OFFSET
            + Object::<OrdinaryFunction>::JIT_DATA_OFFSET
    };
    pub(crate) const JIT_ORDINARY_CODE_OFFSET: usize =
        Self::JIT_ORDINARY_DATA_OFFSET + std::mem::offset_of!(OrdinaryFunction, code);
    pub(crate) const JIT_ORDINARY_REALM_OFFSET: usize = Self::JIT_ORDINARY_DATA_OFFSET
        + std::mem::offset_of!(OrdinaryFunction, realm)
        + crate::realm::Realm::JIT_INNER_OFFSET;
    pub(crate) const JIT_ORDINARY_ENV_DEPTH_OFFSET: usize = Self::JIT_ORDINARY_DATA_OFFSET
        + std::mem::offset_of!(OrdinaryFunction, environments)
        + crate::environments::EnvironmentStack::JIT_DEPTH_OFFSET;
    const JIT_TYPED_ARRAY_DATA_OFFSET: usize = {
        assert!(
            GcBox::<VTableObject<crate::builtins::typed_array::TypedArray>>::VALUE_OFFSET
                == GcBox::<ErasedVTableObject>::VALUE_OFFSET
        );
        assert!(
            std::mem::offset_of!(
                VTableObject<crate::builtins::typed_array::TypedArray>,
                object
            ) == std::mem::offset_of!(ErasedVTableObject, object)
        );
        assert!(
            GcRefCell::<Object<crate::builtins::typed_array::TypedArray>>::VALUE_OFFSET
                == GcRefCell::<ErasedObject>::VALUE_OFFSET
        );
        Self::JIT_CELL_OFFSET
            + GcRefCell::<Object<crate::builtins::typed_array::TypedArray>>::VALUE_OFFSET
            + Object::<crate::builtins::typed_array::TypedArray>::JIT_DATA_OFFSET
    };
    pub(crate) const JIT_TYPED_ARRAY_DATA_SLOT_OFFSET: usize = Self::JIT_TYPED_ARRAY_DATA_OFFSET
        + std::mem::offset_of!(crate::builtins::typed_array::TypedArray, jit_data_slot);
    pub(crate) const JIT_TYPED_ARRAY_BYTE_OFFSET_OFFSET: usize = Self::JIT_TYPED_ARRAY_DATA_OFFSET
        + std::mem::offset_of!(crate::builtins::typed_array::TypedArray, byte_offset);
    pub(crate) const JIT_TYPED_ARRAY_LENGTH_OFFSET: usize = Self::JIT_TYPED_ARRAY_DATA_OFFSET
        + std::mem::offset_of!(crate::builtins::typed_array::TypedArray, jit_length);
    pub(crate) const JIT_TYPED_ARRAY_KIND_OFFSET: usize = Self::JIT_TYPED_ARRAY_DATA_OFFSET
        + std::mem::offset_of!(crate::builtins::typed_array::TypedArray, jit_kind);

    /// Builds a compile-time byte template for JIT-inlined allocation of an ordinary object
    /// with exact `inline_slots` inline properties in `shape`.
    pub(crate) fn jit_inline_ordinary_template(
        shape: &Shape,
        inline_slots: usize,
    ) -> Option<JitInlineTemplate<OrdinaryObject>> {
        Self::jit_inline_ordinary_template_with_capacity(shape, inline_slots, inline_slots)
    }

    /// Builds a compile-time byte template for JIT-inlined constructor allocation, reserving
    /// inline slack capacity up to `ObjectStorage::MAX_INLINE_VALUES` when `shape` has observed
    /// live post-constructor property-addition transitions.
    pub(crate) fn jit_inline_ordinary_template_for_constructor(
        shape: &Shape,
        initial_slots: usize,
    ) -> Option<JitInlineTemplate<OrdinaryObject>> {
        let inline_capacity = shape
            .with_shared(|shared| {
                shared.max_observed_inline_slots(ObjectStorage::MAX_INLINE_VALUES)
            })
            .unwrap_or(initial_slots)
            .max(initial_slots);
        Self::jit_inline_ordinary_template_with_capacity(shape, initial_slots, inline_capacity)
    }

    /// Builds a compile-time byte template for JIT-inlined allocation of an ordinary object
    /// with `initial_slots` populated inline properties and `inline_capacity` total inline slots.
    pub(crate) fn jit_inline_ordinary_template_with_capacity(
        shape: &Shape,
        initial_slots: usize,
        inline_capacity: usize,
    ) -> Option<JitInlineTemplate<OrdinaryObject>> {
        JitInlineTemplate::new(
            shape,
            initial_slots,
            inline_capacity,
            &ORDINARY_INTERNAL_METHODS,
            OrdinaryObject,
        )
    }

    pub(crate) fn jit_inline_array_template(
        shape: &SharedShape,
    ) -> Option<JitInlineTemplate<crate::builtins::Array>> {
        #[cfg_attr(feature = "trace", allow(unused_mut))]
        let mut tpl = JitInlineTemplate::new(
            &Shape::from(shape.clone()),
            1,
            1,
            &ARRAY_EXOTIC_INTERNAL_METHODS,
            crate::builtins::Array,
        )?;
        #[cfg(not(feature = "trace"))]
        {
            // SAFETY: A freshly allocated template `Array` has only a numeric `length` slot,
            // non-traced dense/shared `i32` indexed storage, ZST `Array` data, and no private
            // elements; its sole outgoing GC edge is `properties.shape` at `JIT_SHAPE_OFFSET`
            // masked with `!ObjectShape::JIT_LEAF_EDGE_MASK`. Any mutation (`try_borrow_mut`,
            // `try_borrow_mut_dense_grow`, `clear_trivial_drop_raw`) clears `LEAF_TRACE_BIT`.
            unsafe {
                boa_gc::register_leaf_single_edge(
                    Self::JIT_SHAPE_OFFSET,
                    crate::object::shape::ObjectShape::JIT_LEAF_EDGE_MASK,
                );
                boa_gc::set_leaf_trace_raw(NonNull::from(&mut tpl.words).cast());
            }
        }
        Some(tpl)
    }

    // Only the trailing capacity varies between plain objects. Keep these offsets
    // constant so the hot allocation path can inline the entire header copy.
    pub(crate) const JIT_PAYLOAD_OFFSET: usize =
        boa_gc::jit::extended_box_layout::<ErasedVTableObject>(0)
            .expect("the erased object header fits an arena slot")
            .payload_offset();
    #[cfg(not(feature = "trace"))]
    pub(crate) const JIT_SHAPE_OFFSET: usize =
        Self::JIT_PROPERTIES_OFFSET + std::mem::offset_of!(PropertyMap, shape);
    pub(crate) const JIT_STORAGE_DATA_OFFSET: usize = Self::JIT_PROPERTIES_OFFSET
        + std::mem::offset_of!(PropertyMap, storage)
        + ObjectStorage::DATA_OFFSET;
    pub(crate) const JIT_STORAGE_CAPACITY_OFFSET: usize = Self::JIT_PROPERTIES_OFFSET
        + std::mem::offset_of!(PropertyMap, storage)
        + ObjectStorage::CAPACITY_OFFSET;
    pub(crate) const JIT_INDEXED_PROPERTIES_OFFSET: usize =
        Self::JIT_PROPERTIES_OFFSET + std::mem::offset_of!(PropertyMap, indexed_properties);
}

/// A template borrows the shared shape pinned by its enclosing JIT metadata.
/// Keep the object kind in the type so array and ordinary templates cannot mix.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) struct JitInlineTemplate<T: NativeObject> {
    pub(super) layout: boa_gc::jit::ExtendedBoxLayout<VTableObject<T>>,
    inline_capacity: usize,
    pub(super) words: [u64; JsObject::JIT_PAYLOAD_OFFSET / size_of::<u64>()],
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl<T: NativeObject> JitInlineTemplate<T> {
    fn new(
        shape: &Shape,
        initial_slots: usize,
        inline_capacity: usize,
        vtable: &'static InternalObjectMethods,
        data: T,
    ) -> Option<Self> {
        const {
            assert!(boa_gc::jit::BOX_ALIGNMENT <= align_of::<u64>());
            assert!(JsObject::JIT_PAYLOAD_OFFSET.is_multiple_of(size_of::<u64>()));
            assert!(JsObject::JIT_STORAGE_DATA_OFFSET.is_multiple_of(align_of::<*mut u8>()));
            assert!(
                JsObject::JIT_STORAGE_DATA_OFFSET + size_of::<*mut u8>()
                    <= JsObject::JIT_PAYLOAD_OFFSET
            );
            assert!(
                JsObject::JIT_INDEXED_PROPERTIES_OFFSET + size_of::<IndexedProperties>()
                    <= JsObject::JIT_PAYLOAD_OFFSET
            );
        }
        if initial_slots == 0
            || inline_capacity < initial_slots
            || inline_capacity > ObjectStorage::MAX_INLINE_VALUES
            || !VTableObject::<T>::is_plain_zst()
        {
            return None;
        }
        let (shape_tag, shape_gc_ptr) = shape.jit_identity();
        if shape_tag != Shape::JIT_SHARED_TAG || shape_gc_ptr == 0 {
            return None;
        }
        let layout = boa_gc::jit::extended_box_layout::<VTableObject<T>>(
            inline_capacity * size_of::<JsValue>(),
        )?;
        if layout.payload_offset() != JsObject::JIT_PAYLOAD_OFFSET {
            return None;
        }
        let mut words = [0u64; JsObject::JIT_PAYLOAD_OFFSET / size_of::<u64>()];
        let base = NonNull::from(&mut words).cast::<u8>();
        // SAFETY: The aligned buffer holds exactly the extended header. Plain
        // ZSTs share the erased layout and GC semantics. The uncounted `SharedShape`
        // pointer is kept alive by the enclosing JIT metadata and never dropped here,
        // and the default indexed storage owns no allocation.
        unsafe {
            let dst = boa_gc::jit::write_extended_prototype_header_canonical_unrooted::<
                VTableObject<T>,
                ErasedVTableObject,
            >(base, true, cfg!(not(feature = "trace")), true);
            let cell_ptr = (&raw mut (*dst).object).cast::<GcRefCell<Object<T>>>();
            let obj_ptr = GcRefCell::init_tag_borrow_and_value_ptr(cell_ptr, vtable_tag(vtable));
            let props = &raw mut (*obj_ptr).properties;
            let mut storage =
                ObjectStorage::jit_inline_prototype_with_capacity(initial_slots, inline_capacity);
            storage.set_extensible(true);
            (&raw mut (*props).indexed_properties).write(IndexedProperties::default());
            (&raw mut (*props).shape)
                .write(crate::object::shape::ObjectShape::from_shared_inline_borrowed(shape));
            (&raw mut (*props).storage).write(storage);
            (&raw mut (*obj_ptr).data).write(ObjectData::new(data));
        }
        Some(Self {
            layout,
            inline_capacity,
            words,
        })
    }

    #[inline]
    pub(crate) const fn inline_capacity(&self) -> usize {
        self.inline_capacity
    }

    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) const fn words(&self) -> &[u64; JsObject::JIT_PAYLOAD_OFFSET / size_of::<u64>()] {
        &self.words
    }

    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) const fn class(&self) -> usize {
        self.layout.class()
    }

    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) const fn head_size() -> usize {
        size_of::<GcBox<VTableObject<T>>>()
    }

    #[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
    #[inline(always)]
    unsafe fn try_allocate_with_layout<const INLINE_ONLY: bool>(
        &self,
        gc: *mut u8,
        layout: &boa_gc::jit::ExtendedBoxLayout<VTableObject<T>>,
    ) -> Option<(NonNull<u8>, *mut JsValue)> {
        if gc.is_null() {
            return None;
        }
        // SAFETY: The caller supplies the thread's unborrowed collector. The
        // reservation cannot trigger GC, the layout includes the payload, and
        // `PropertyMap` stores `SharedShape` as an uncounted GC-graph edge.
        unsafe {
            let slot = if INLINE_ONLY {
                boa_gc::jit::try_alloc_fast_slot_inline(gc, layout)?
            } else {
                boa_gc::jit::try_alloc_fast_slot(gc, layout)?
            };
            let base = slot.as_ptr();
            std::ptr::copy_nonoverlapping(
                self.words.as_ptr().cast::<u8>(),
                base,
                JsObject::JIT_PAYLOAD_OFFSET,
            );
            #[cfg(feature = "trace")]
            boa_gc::clear_trivial_drop_raw(slot);
            let payload = base.add(JsObject::JIT_PAYLOAD_OFFSET).cast::<JsValue>();
            base.add(JsObject::JIT_STORAGE_DATA_OFFSET)
                .cast::<*mut JsValue>()
                .write(payload);
            Some((slot, payload))
        }
    }

    /// Reserves an unrooted object and returns its base and uninitialized property slots.
    /// Failure leaves the collector untouched.
    ///
    /// # Safety
    ///
    /// The template's shape must be live. A non-null `gc` must be this thread's
    /// unborrowed fast GC pointer. Initialize all live slots and root the object
    /// before any operation that could collect or unwind.
    #[inline]
    pub(crate) unsafe fn try_allocate(&self, gc: *mut u8) -> Option<(NonNull<u8>, *mut JsValue)> {
        // SAFETY: Forwarded to caller's contract using `self.layout`.
        unsafe { self.try_allocate_with_layout::<false>(gc, &self.layout) }
    }

    /// Pure inline variant of [`Self::try_allocate`] with zero out-of-line calls, returning
    /// `None` when a nursery refill or collection is required.
    ///
    /// # Safety
    ///
    /// Same safety contract as [`Self::try_allocate`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn try_allocate_inline(
        &self,
        gc: *mut u8,
    ) -> Option<(NonNull<u8>, *mut JsValue)> {
        // SAFETY: Forwarded to caller's contract using `self.layout`.
        unsafe { self.try_allocate_with_layout::<true>(gc, &self.layout) }
    }

    /// Reserves an unrooted object specializing for exact `SLOTS` trailing capacity so
    /// the arena size class folds to a compile-time constant in hot helpers, returning
    /// `None` when the template carries slack inline capacity so callers tail-call their
    /// slow path without spilling registers across an extra out-of-line call.
    ///
    /// # Safety
    ///
    /// Same safety contract as [`Self::try_allocate`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn try_allocate_exact<const SLOTS: usize>(
        &self,
        gc: *mut u8,
    ) -> Option<(NonNull<u8>, *mut JsValue)> {
        if let Some(exact) = const {
            boa_gc::jit::extended_box_layout::<VTableObject<T>>(SLOTS * size_of::<JsValue>())
        } && self.layout.class() == exact.class()
        {
            // SAFETY: `self.layout == exact`, so `exact` matches the template's exact capacity.
            return unsafe { self.try_allocate_with_layout::<false>(gc, &exact) };
        }
        None
    }

    /// Returns whether this template's arena layout matches `SLOTS` exact inline properties.
    #[inline]
    pub(crate) fn matches_exact_slots<const SLOTS: usize>(&self) -> bool {
        if let Some(exact) = const {
            boa_gc::jit::extended_box_layout::<VTableObject<T>>(SLOTS * size_of::<JsValue>())
        } {
            self.layout.class() == exact.class()
        } else {
            false
        }
    }

    /// Pure inline variant of [`Self::try_allocate_exact`] with zero out-of-line calls,
    /// keeping hot JIT materialization helpers as zero-push leaf functions.
    ///
    /// # Safety
    ///
    /// Same safety contract as [`Self::try_allocate`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn try_allocate_exact_inline<const SLOTS: usize>(
        &self,
        gc: *mut u8,
    ) -> Option<(NonNull<u8>, *mut JsValue)> {
        if let Some(exact) = const {
            boa_gc::jit::extended_box_layout::<VTableObject<T>>(SLOTS * size_of::<JsValue>())
        } && self.layout.class() == exact.class()
        {
            // SAFETY: `self.layout == exact`, so `exact` matches the template's exact capacity.
            return unsafe { self.try_allocate_with_layout::<true>(gc, &exact) };
        }
        None
    }

    /// Pure inline variant when the caller has already verified `self.matches_exact_slots::<SLOTS>()`,
    /// eliminating the runtime size-class check on hot leaf paths while still respecting
    /// null `gc` (e.g. under `gc-stress` or reentrant borrows).
    ///
    /// # Safety
    ///
    /// `self.matches_exact_slots::<SLOTS>()` must be true, and all `Self::try_allocate`
    /// invariants apply.
    #[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
    #[inline(always)]
    pub(crate) unsafe fn try_allocate_exact_inline_verified<const SLOTS: usize>(
        &self,
        gc: *mut u8,
    ) -> Option<(NonNull<u8>, *mut JsValue)> {
        if gc.is_null() {
            return None;
        }
        let exact = const {
            boa_gc::jit::extended_box_layout::<VTableObject<T>>(SLOTS * size_of::<JsValue>())
                .expect("verified SLOTS must fit in extended box layout")
        };
        debug_assert_eq!(self.layout.class(), exact.class());
        // SAFETY: Checked `gc != null` and caller verified `self.layout.class() == exact.class()`.
        unsafe {
            let slot = boa_gc::jit::try_alloc_fast_slot_inline(gc, &exact)?;
            let base = slot.as_ptr();
            std::ptr::copy_nonoverlapping(
                self.words.as_ptr().cast::<u8>(),
                base,
                JsObject::JIT_PAYLOAD_OFFSET,
            );
            #[cfg(feature = "trace")]
            boa_gc::clear_trivial_drop_raw(slot);
            let payload = base.add(JsObject::JIT_PAYLOAD_OFFSET).cast::<JsValue>();
            base.add(JsObject::JIT_STORAGE_DATA_OFFSET)
                .cast::<*mut JsValue>()
                .write(payload);
            Some((slot, payload))
        }
    }
}

impl JsObject {
    /// Converts the `JsObject` into a raw pointer to its inner `GcBox<ErasedVTableObject>`.
    #[cfg(not(feature = "jsvalue-enum"))]
    #[inline]
    pub(crate) fn into_raw(self) -> NonNull<GcBox<ErasedVTableObject>> {
        Gc::into_raw(self.inner)
    }

    /// Creates a new `JsObject` from a raw pointer.
    ///
    /// # Safety
    /// The caller must ensure that the pointer is valid and points to a `GcBox<ErasedVTableObject>`.
    /// The pointer must not be null.
    #[cfg(not(feature = "jsvalue-enum"))]
    #[inline]
    pub(crate) unsafe fn from_raw(raw: NonNull<GcBox<ErasedVTableObject>>) -> Self {
        // SAFETY: The caller guaranteed the value to be a valid pointer to a `GcBox<ErasedVTableObject>`.
        let inner = unsafe { Gc::from_raw(raw) };

        JsObject { inner }
    }

    /// Creates a new ordinary object with its prototype set to the `Object` prototype.
    ///
    /// This is an alias for [`Self::with_object_proto`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject};
    /// let context = &mut Context::default();
    /// let obj = JsObject::default(context.intrinsics());
    ///
    /// assert!(obj.is_ordinary());
    /// ```
    #[inline]
    #[must_use]
    pub fn default(intrinsics: &Intrinsics) -> Self {
        Self::with_object_proto(intrinsics)
    }

    #[inline]
    fn ensure_shape_vtable(shape: Shape, vtable: &'static InternalObjectMethods) -> Shape {
        if !std::ptr::eq(vtable, &raw const ORDINARY_INTERNAL_METHODS)
            && let Some(unique) = shape
                .with_shared(|shared| {
                    shared.is_ordinary_vtable().then(|| {
                        debug_assert!(
                            false,
                            "non-ordinary InternalObjectMethods paired with ordinary-vtable SharedShape"
                        );
                        shared.to_unique().into()
                    })
                })
                .flatten()
        {
            return unique;
        }
        shape
    }

    /// Creates a new `JsObject` from its inner object and its vtable.
    pub(crate) fn from_object_and_vtable<T: NativeObject>(
        mut object: Object<T>,
        vtable: &'static InternalObjectMethods,
    ) -> Self {
        if !std::ptr::eq(vtable, &raw const ORDINARY_INTERNAL_METHODS)
            && let Some(unique) = object
                .properties
                .shape
                .with_shared(|shared| {
                    shared.is_ordinary_vtable().then(|| {
                        debug_assert!(
                            false,
                            "non-ordinary InternalObjectMethods paired with ordinary-vtable SharedShape"
                        );
                        shared.to_unique().into()
                    })
                })
                .flatten()
        {
            object.properties.set_shape(unique);
        }
        let inner = VTableObject::alloc_gc(object, vtable);

        JsObject { inner }.upcast()
    }

    /// Creates an object from a template's parts and its named property values without staging an
    /// intermediate `Object<T>` on the stack.
    ///
    /// An empty object literal template gets [`ObjectStorage::DEFAULT_INLINE_VALUES`] inline
    /// slots for the properties added right after; templates with `1..=8` known values get the
    /// exact number of inline slots. Objects with larger data seldom gain properties, so their
    /// values stay in a separate block.
    #[inline]
    pub(crate) fn from_template_parts<T: NativeObject>(
        shape: &SharedShape,
        indexed_properties: IndexedProperties,
        data: T,
        values: impl IntoIterator<Item = JsValue>,
    ) -> Self {
        #[cold]
        #[inline(never)]
        fn from_template_parts_slow<T: NativeObject>(
            vtable: &'static InternalObjectMethods,
            shape: Shape,
            indexed_properties: IndexedProperties,
            data: T,
            values: impl Iterator<Item = JsValue>,
        ) -> JsObject {
            let storage = ObjectStorage::from_values(values);
            let inner = VTableObject::alloc_parts_gc(
                vtable,
                shape,
                storage,
                indexed_properties,
                true,
                data,
            );
            JsObject { inner }.upcast()
        }

        let vtable = data.internal_methods();
        let shape: Shape = Self::ensure_shape_vtable(shape.clone().into(), vtable);
        let values = values.into_iter();
        let (low, high) = values.size_hint();
        if let Some(high) = high
            && high <= ObjectStorage::MAX_INLINE_VALUES
            && (size_of::<T>() == 0 || (low == high && high > 0))
        {
            let exact = low == high && high > 0;
            let inline_slots = if high == 0 {
                ObjectStorage::DEFAULT_INLINE_VALUES
            } else if exact {
                high
            } else {
                high.clamp(
                    ObjectStorage::DEFAULT_INLINE_VALUES,
                    ObjectStorage::MAX_INLINE_VALUES,
                )
            };
            let inner = VTableObject::allocate_parts_with_inline_values(
                vtable,
                shape,
                indexed_properties,
                true,
                data,
                inline_slots,
                exact,
                values,
            );
            return JsObject { inner }.upcast();
        }
        from_template_parts_slow(vtable, shape, indexed_properties, data, values)
    }

    /// Creates a new ordinary object with its prototype set to the `Object` prototype.
    ///
    /// This is equivalent to calling the specification's abstract operation
    /// [`OrdinaryObjectCreate(%Object.prototype%)`][call].
    ///
    /// [call]: https://tc39.es/ecma262/#sec-ordinaryobjectcreate
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject};
    /// let context = &mut Context::default();
    /// let obj = JsObject::with_object_proto(context.intrinsics());
    ///
    /// assert!(obj.is_ordinary());
    /// assert!(obj.prototype().is_some());
    /// ```
    #[inline]
    #[must_use]
    pub fn with_object_proto(intrinsics: &Intrinsics) -> Self {
        Self::from_proto_and_data(
            intrinsics.constructors().object().prototype(),
            OrdinaryObject,
        )
    }

    /// Creates a new ordinary object, with its prototype set to null.
    ///
    /// This is equivalent to calling the specification's abstract operation
    /// [`OrdinaryObjectCreate(null)`][call].
    ///
    /// [call]: https://tc39.es/ecma262/#sec-ordinaryobjectcreate
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::JsObject;
    /// let obj = JsObject::with_null_proto();
    /// assert!(obj.prototype().is_none());
    /// assert!(obj.is_ordinary());
    /// ```
    #[inline]
    #[must_use]
    pub fn with_null_proto() -> Self {
        Self::from_proto_and_data(None, OrdinaryObject)
    }

    /// Creates a new object with the provided prototype and object data.
    ///
    /// This is equivalent to calling the specification's abstract operation [`OrdinaryObjectCreate`],
    /// with the difference that the `additionalInternalSlotsList` parameter is determined by
    /// the provided `data`.
    ///
    /// [`OrdinaryObjectCreate`]: https://tc39.es/ecma262/#sec-ordinaryobjectcreate
    ///
    /// The object gets a shape of its own, which takes about 200 bytes. Use it for an object that
    /// exists once, such as a prototype or a global object, or that gets many properties of its own.
    /// For objects that scripts create many of, use
    /// [`from_proto_and_data_with_shared_shape`](Self::from_proto_and_data_with_shared_shape):
    /// objects with the same prototype then share one shape.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject};
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// let context = &mut Context::default();
    /// let obj = JsObject::from_proto_and_data(
    ///     context.intrinsics().constructors().object().prototype(),
    ///     OrdinaryObject,
    /// );
    ///
    /// assert!(obj.is_ordinary());
    /// assert!(obj.prototype().is_some());
    ///
    /// // Create an object with no prototype.
    /// let null_obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    /// assert!(null_obj.prototype().is_none());
    /// ```
    pub fn from_proto_and_data<O: Into<Option<Self>>, T: NativeObject>(
        prototype: O,
        data: T,
    ) -> Self {
        let internal_methods = data.internal_methods();
        let inner = VTableObject::alloc_gc(
            Object {
                data: ObjectData::new(data),
                properties: PropertyMap::from_prototype_unique_shape(prototype.into()),
            },
            internal_methods,
        );

        JsObject { inner }.upcast()
    }

    /// Schedules this object's GC box for tracing without checking mark-stack capacity.
    ///
    /// # Safety
    ///
    /// Caller must ensure `cursor` has capacity for at least 1 entry.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn trace_unchecked(&self, cursor: &mut boa_gc::MarkCursor<'_>) {
        // SAFETY: Forwarded to caller's contract.
        unsafe { cursor.enqueue_prefetched_unchecked(&self.inner) };
    }

    /// Creates a new object with the provided prototype and object data.
    ///
    /// This is equivalent to calling the specification's abstract operation [`OrdinaryObjectCreate`],
    /// with the difference that the `additionalInternalSlotsList` parameter is determined by
    /// the provided `data`.
    ///
    /// [`OrdinaryObjectCreate`]: https://tc39.es/ecma262/#sec-ordinaryobjectcreate
    ///
    /// Objects with the same prototype share one shape, which `root_shape` starts. This is the
    /// constructor for objects that scripts create many of, such as the items of a collection.
    /// Pass [`Context::root_shape`](crate::Context::root_shape).
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject};
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// let context = &mut Context::default();
    /// let prototype = context.intrinsics().constructors().object().prototype();
    /// let a = JsObject::from_proto_and_data_with_shared_shape(
    ///     context.root_shape(),
    ///     prototype.clone(),
    ///     OrdinaryObject,
    /// )
    /// .upcast();
    /// let b = JsObject::from_proto_and_data_with_shared_shape(
    ///     context.root_shape(),
    ///     prototype,
    ///     OrdinaryObject,
    /// )
    /// .upcast();
    /// assert!(a.prototype().is_some());
    /// assert!(b.is_ordinary());
    /// ```
    pub fn from_proto_and_data_with_shared_shape<O: Into<Option<Self>>, T: NativeObject>(
        root_shape: &RootShape,
        prototype: O,
        data: T,
    ) -> JsObject<T> {
        let internal_methods = data.internal_methods();
        let shape = root_shape
            .shape_for_vtable(internal_methods)
            .change_prototype_transition(prototype.into())
            .into();
        let inner = VTableObject::alloc_parts_gc(
            internal_methods,
            shape,
            ObjectStorage::default(),
            IndexedProperties::default(),
            true,
            data,
        );

        JsObject { inner }
    }

    /// Creates a new extensible object without properties that has `shape`, pre-allocating
    /// inline trailing slots for constructor-initialized properties.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn from_proto_and_data_with_shared_shape_inline<
        O: Into<Option<Self>>,
        T: NativeObject,
    >(
        root_shape: &RootShape,
        prototype: O,
        data: T,
    ) -> JsObject<T> {
        let internal_methods = data.internal_methods();
        let shape = root_shape
            .shape_for_vtable(internal_methods)
            .change_prototype_transition(prototype.into())
            .into();
        Self::from_shape_and_data(shape, data)
    }

    /// Computes the inline slot capacity to reserve for a constructor's initial
    /// `instance_shape`. Callers on hot paths should cache this per constructor
    /// rather than traversing `SharedShape`'s transition tree on every allocation.
    #[inline]
    pub(crate) fn observed_constructor_inline_slots(shape: &Shape) -> usize {
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        {
            shape
                .with_shared(|shared| {
                    let observed =
                        shared.max_observed_inline_slots(ObjectStorage::MAX_INLINE_VALUES);
                    if observed == 0 {
                        ObjectStorage::MAX_INLINE_VALUES
                    } else {
                        observed.clamp(
                            ObjectStorage::DEFAULT_INLINE_VALUES,
                            ObjectStorage::MAX_INLINE_VALUES,
                        )
                    }
                })
                .unwrap_or(ObjectStorage::DEFAULT_INLINE_VALUES)
        }
        #[cfg(not(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )))]
        {
            let _ = shape;
            ObjectStorage::DEFAULT_INLINE_VALUES
        }
    }

    /// Creates a new extensible object without properties that has `shape`, pre-allocating
    /// `inline_slots` empty inline trailing slots.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn from_shape_and_data_with_inline_slots<T: NativeObject>(
        shape: Shape,
        inline_slots: usize,
        data: T,
    ) -> JsObject<T> {
        let internal_methods = data.internal_methods();
        let shape = Self::ensure_shape_vtable(shape, internal_methods);
        let inner = VTableObject::allocate_parts_with_empty_inline_slots(
            internal_methods,
            shape,
            true,
            data,
            inline_slots,
        );

        JsObject { inner }
    }

    /// Creates a new extensible object without properties that has `shape`, pre-allocating
    /// inline trailing slots for constructor-initialized properties.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn from_shape_and_data<T: NativeObject>(shape: Shape, data: T) -> JsObject<T> {
        let inline_slots = Self::observed_constructor_inline_slots(&shape);
        Self::from_shape_and_data_with_inline_slots(shape, inline_slots, data)
    }

    /// Creates a new extensible object with `shape`, `data`, and pre-populated named property
    /// `values`.
    ///
    /// When `1..=8` values are provided and the combined allocation fits in a GC arena slot, the
    /// values are stored inline in the object's trailing storage with zero wasted slots. Empty
    /// objects (`values.len() == 0`) receive no inline slots, and larger objects fall back to
    /// out-of-line [`ObjectStorage`].
    #[cfg_attr(
        not(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )),
        allow(dead_code)
    )]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn from_shape_and_values<T: NativeObject>(
        shape: Shape,
        values: impl ExactSizeIterator<Item = JsValue>,
        data: T,
    ) -> Self {
        #[cold]
        #[inline(never)]
        fn from_shape_and_values_slow<T: NativeObject>(
            vtable: &'static InternalObjectMethods,
            shape: Shape,
            values: impl ExactSizeIterator<Item = JsValue>,
            data: T,
        ) -> JsObject {
            let storage = if values.len() == 0 {
                ObjectStorage::default()
            } else {
                ObjectStorage::from_values(values)
            };
            let inner = VTableObject::alloc_parts_gc(
                vtable,
                shape,
                storage,
                IndexedProperties::default(),
                true,
                data,
            );
            JsObject { inner }.upcast()
        }

        let vtable = data.internal_methods();
        let shape = Self::ensure_shape_vtable(shape, vtable);
        let len = values.len();
        if len == 0 || len > ObjectStorage::MAX_INLINE_VALUES {
            return from_shape_and_values_slow(vtable, shape, values, data);
        }
        let inner = VTableObject::allocate_parts_with_exact_inline_values(
            vtable, shape, true, data, len, values,
        );
        JsObject { inner }.upcast()
    }

    /// Creates a new extensible object with `shape`, `data`, and pre-populated named property
    /// `values`, reserving up to `inline_capacity` inline trailing slots (clamped to
    /// `values.len()..=ObjectStorage::MAX_INLINE_VALUES`) so slow constructor fallbacks keep
    /// the same inline slack as [`JitInlineTemplate`].
    #[cfg_attr(
        not(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )),
        allow(dead_code)
    )]
    #[inline]
    pub(crate) fn from_shape_and_values_with_capacity<T: NativeObject>(
        shape: Shape,
        values: impl ExactSizeIterator<Item = JsValue>,
        inline_capacity: usize,
        data: T,
    ) -> Self {
        let len = values.len();
        if len == 0 || len > ObjectStorage::MAX_INLINE_VALUES {
            return Self::from_shape_and_values(shape, values, data);
        }
        let capacity = inline_capacity.clamp(len, ObjectStorage::MAX_INLINE_VALUES);
        if capacity <= len {
            return Self::from_shape_and_values(shape, values, data);
        }
        let vtable = data.internal_methods();
        let shape = Self::ensure_shape_vtable(shape, vtable);
        let inner = VTableObject::allocate_parts_with_inline_values(
            vtable,
            shape,
            IndexedProperties::default(),
            true,
            data,
            capacity,
            false,
            values,
        );
        JsObject { inner }.upcast()
    }

    /// Downcasts the object's inner data if the object is of type `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{JsObject, JsData, Trace, Finalize};
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// #[derive(Debug, Trace, Finalize, JsData)]
    /// struct CustomStruct;
    ///
    /// let obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    ///
    /// // Downcast consumes the object on success.
    /// let typed = obj.downcast::<OrdinaryObject>();
    /// assert!(typed.is_ok());
    ///
    /// // Downcast fails for a wrong type, returning the original object.
    /// let obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    /// let result = obj.downcast::<CustomStruct>();
    /// assert!(result.is_err());
    /// ```
    pub fn downcast<T: NativeObject>(self) -> Result<JsObject<T>, Self> {
        if self.is::<T>() {
            // SAFETY: We have verified that the object is of type `T`, so we can safely cast it.
            let object = unsafe { self.downcast_unchecked::<T>() };

            Ok(object)
        } else {
            Err(self)
        }
    }

    /// Downcasts the object's inner data to `T` without verifying the inner type of `T`.
    ///
    /// # Safety
    ///
    /// For this cast to be sound, `self` must contain an instance of `T` inside its inner data.
    #[must_use]
    pub unsafe fn downcast_unchecked<T: NativeObject>(self) -> JsObject<T> {
        // SAFETY: The caller guarantees `T` is the original inner data type of the underlying
        // object.
        // The pointer is guaranteed to be valid because we just created it.
        // `VTableObject<ErasedObjectData>` and `VTableObject<T>` have the same size and alignment.
        let inner = unsafe { Gc::cast_unchecked::<VTableObject<T>>(self.inner) };

        JsObject { inner }
    }

    /// Downcasts a reference to the object,
    /// if the object is of type `T`.
    ///
    /// # Panics
    ///
    /// Panics if the type matches and the object is currently mutably borrowed.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{JsObject, JsData, Trace, Finalize};
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// #[derive(Debug, Trace, Finalize, JsData)]
    /// struct CustomStruct;
    ///
    /// let obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    ///
    /// // Downcast ref succeeds for the correct type.
    /// assert!(obj.downcast_ref::<OrdinaryObject>().is_some());
    ///
    /// // Returns `None` for a wrong type.
    /// assert!(obj.downcast_ref::<CustomStruct>().is_none());
    /// ```
    #[must_use]
    #[track_caller]
    #[inline]
    pub fn downcast_ref<T: NativeObject>(&self) -> Option<Ref<'_, T>> {
        let obj = self
            .try_borrow_typed::<T>()?
            .expect("Object already mutably borrowed");
        Some(Ref::map(obj, Object::data))
    }

    #[inline]
    fn try_borrow_typed<T: NativeObject>(
        &self,
    ) -> Option<StdResult<Ref<'_, Object<T>>, BorrowError>> {
        if !self.is::<T>() {
            return None;
        }
        Some(self.try_borrow().map(|obj| {
            // SAFETY: the runtime type check above established that the data is a `T`.
            unsafe { GcRef::cast::<Object<T>>(obj) }
        }))
    }

    /// Downcasts a reference to the object's inner data if the object is of type `T`
    /// and is not currently mutably borrowed.
    #[cfg(any(feature = "jit", test))]
    #[must_use]
    #[inline]
    pub(crate) fn try_downcast_ref<T: NativeObject>(&self) -> Option<Ref<'_, T>> {
        let obj = self.try_borrow_as::<T>()?;
        Some(Ref::map(obj, Object::data))
    }

    /// Immutably borrows the typed `Object<T>` if the object is of type `T`
    /// and is not currently mutably borrowed.
    #[cfg(any(feature = "jit", test))]
    #[must_use]
    #[inline]
    pub(crate) fn try_borrow_as<T: NativeObject>(&self) -> Option<Ref<'_, Object<T>>> {
        self.try_borrow_typed::<T>()?.ok()
    }

    /// Downcasts a reference to the object's inner data as `T` without
    /// checking the runtime type tag.
    ///
    /// Intended for vtable-dispatched call sites (e.g. `function_call`) where
    /// the dispatch target is wired to a specific `T` at construction time —
    /// the type check inside [`Self::downcast_ref`] would otherwise be pure
    /// overhead on every invocation.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that the object's inner data is an instance
    /// of `T`. If `T` does not match the actual stored type, dereferencing
    /// the returned `Ref` is undefined behavior.
    #[must_use]
    #[track_caller]
    #[inline]
    pub unsafe fn downcast_ref_unchecked<T: NativeObject>(&self) -> Ref<'_, T> {
        debug_assert!(
            self.is::<T>(),
            "downcast_ref_unchecked called with a mismatched type — safety invariant violated"
        );
        let obj = self.borrow();
        // SAFETY: the caller asserts that the inner data is of type `T`.
        let obj = unsafe { GcRef::cast::<Object<T>>(obj) };
        Ref::map(obj, |r| r.data())
    }

    /// Reads the object's inner data as `T` without recording a borrow and without
    /// checking the runtime type tag. Returns `None` if the object is mutably borrowed.
    ///
    /// This is [`Self::downcast_ref_unchecked`] without the `Ref` that counts the borrow, which costs
    /// about 30 machine instructions in a hot path. It is for code that reads a few fields
    /// and then moves on.
    ///
    /// # Safety
    ///
    /// - The object's inner data must be an instance of `T`.
    /// - While the reference is in use, nothing may borrow the object mutably (see
    ///   `GcRefCell::try_borrow_unguarded`), and the object must stay alive. So the code that
    ///   uses the reference must not run JavaScript, a native function, a getter, a proxy trap
    ///   or anything else that can reach the object. It may clone `Gc` pointers and
    ///   `JsValue`s, move values on the stack, and allocate memory that is not garbage
    ///   collected. Give up the reference before anything else runs.
    /// - The caller must hold a strong reference to the object, for example in a stack slot.
    #[must_use]
    #[inline]
    #[cfg(not(feature = "trace"))]
    pub(crate) unsafe fn downcast_ref_unguarded<T: NativeObject>(&self) -> Option<&T> {
        debug_assert!(self.is::<T>());
        // SAFETY: The caller keeps the object from being borrowed mutably.
        let object = unsafe { self.inner.object.try_borrow_unguarded() }.ok()?;
        // SAFETY: The caller asserts that the inner data is of type `T`, so the object has
        // the layout of `Object<T>`.
        let object = unsafe { &*std::ptr::from_ref(object).cast::<Object<T>>() };
        Some(object.data())
    }

    /// Reads the object's inner data without recording a borrow. Returns `None` if the object is
    /// currently mutably borrowed.
    ///
    /// # Safety
    ///
    /// - While the returned reference is in use, nothing may borrow the object mutably (see
    ///   `GcRefCell::try_borrow_unguarded`), and the object must stay alive. So the code that
    ///   uses the reference must not run JavaScript, a native function, a getter, a proxy trap,
    ///   a finalizer, or anything else that can reach the object. Reading fields and cloning `Gc`
    ///   pointers or `JsValue`s are sound.
    /// - The caller must hold a strong reference to the object.
    #[must_use]
    #[inline]
    #[cfg(not(feature = "trace"))]
    pub(crate) unsafe fn try_borrow_unguarded(&self) -> Option<&ErasedObject> {
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.inner.object.try_borrow_unguarded() }.ok()
    }

    /// Borrows the inner data mutably if the object is of type `T`.
    ///
    /// # Panics
    ///
    /// Panics if the type matches and the object is currently borrowed.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{JsObject, JsData, Trace, Finalize};
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// #[derive(Debug, Trace, Finalize, JsData)]
    /// struct CustomStruct;
    ///
    /// let obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    ///
    /// // Downcast mut succeeds for the correct type.
    /// assert!(obj.downcast_mut::<OrdinaryObject>().is_some());
    ///
    /// // Returns `None` for a wrong type.
    /// assert!(obj.downcast_mut::<CustomStruct>().is_none());
    /// ```
    #[must_use]
    #[track_caller]
    pub fn downcast_mut<T: NativeObject>(&self) -> Option<RefMut<'_, T>> {
        if self.is::<T>() {
            let obj = self.borrow_mut();

            // SAFETY: We have verified that the object is of type `T`, so we can safely cast it.
            let obj = unsafe { GcRefMut::cast::<Object<T>>(obj) };

            return Some(RefMut::map(obj, |c| c.data_mut()));
        }
        None
    }

    /// Checks if this object is an instance of a certain `NativeObject`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{JsObject, JsData, Trace, Finalize};
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// #[derive(Debug, Trace, Finalize, JsData)]
    /// struct CustomStruct;
    ///
    /// let obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    ///
    /// assert!(obj.is::<OrdinaryObject>());
    /// assert!(!obj.is::<CustomStruct>());
    /// ```
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn is<T: NativeObject>(&self) -> bool {
        Gc::is::<VTableObject<T>>(&self.inner)
    }

    /// Checks if it's an ordinary object.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject};
    /// let context = &mut Context::default();
    /// let obj = JsObject::with_object_proto(context.intrinsics());
    ///
    /// assert!(obj.is_ordinary());
    /// ```
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn is_ordinary(&self) -> bool {
        self.is::<OrdinaryObject>()
    }

    /// Whether this object's property reads use the ordinary internal methods.
    ///
    /// Native host data objects commonly use the ordinary vtable without being
    /// represented by [`OrdinaryObject`]. This narrower predicate lets guarded
    /// builtin fast paths include them while still excluding proxies and other
    /// exotic objects.
    #[inline]
    #[must_use]
    pub(crate) fn uses_ordinary_property_reads(&self) -> bool {
        (self.vtable_tag() & VTABLE_FLAG_NOT_READS_ALL) == 0
    }

    /// Whether reads of a string or symbol key that is not an index use the ordinary internal
    /// methods. A legacy platform object with only indexed properties does, for the keys that
    /// its indexed properties cannot answer for. The key must not be an index.
    #[inline]
    pub(crate) fn uses_ordinary_named_reads(&self) -> bool {
        (self.vtable_tag() & VTABLE_FLAG_NOT_READS_NAMED) == 0
    }

    /// Whether this object uses the exact [`ORDINARY_INTERNAL_METHODS`] vtable.
    #[inline]
    #[must_use]
    pub(crate) fn has_ordinary_internal_methods(&self) -> bool {
        self.vtable_tag() == VTABLE_TAG_ORDINARY
    }

    /// Like [`Self::uses_ordinary_named_reads`], and the answer cannot change later. A cache that
    /// looks at the object only when it fills must use this one.
    #[inline]
    pub(crate) fn uses_permanently_ordinary_named_reads(&self) -> bool {
        let methods = self.vtable();
        methods.property_reads & READS_NAMED != 0 && !methods.legacy.override_builtins
    }

    /// Tells Boa whether this legacy platform object may have named properties right now.
    ///
    /// The default is `true`. Then every read of a property that is not an index asks the
    /// embedder whether a name hides it, if the type has `legacy_override_builtins`. That is
    /// correct, and it keeps `form.action` and `document.body` out of the inline caches and the
    /// compiled code.
    ///
    /// Calling this with `false` claims that the object has no supported property names at all.
    /// While the claim stands, Boa treats the object as an ordinary one for every read of a key
    /// that is not an index: it serves them from the caches and the compiled code, and it never
    /// calls the named getter. `[[GetOwnProperty]]`, `[[Get]]` and `[[HasProperty]]` do not see
    /// names. Writes, definitions, deletions and the list of keys do not change, so a named setter
    /// still receives `obj.name = value`.
    ///
    /// The embedder must call it with `true` before the first name can be observed: when a name is
    /// added, before any script can run, and before the embedder returns to script. If a name
    /// exists while the claim stands, reads of that name return a property of the prototype chain,
    /// or `undefined`, instead of the named property. This is the only effect, and it never makes
    /// the engine unsound.
    ///
    /// This has no effect on an object that is not a legacy platform object, or whose type does
    /// not have `legacy_override_builtins` (Boa then serves the reads from the caches anyway).
    pub fn set_may_have_named_properties(&self, may_have: bool) {
        if let Some(target) = super::legacy_platform_object::switch_vtable(self.vtable(), may_have)
        {
            self.inner.object.set_tag(vtable_tag(target));
        }
    }

    /// Whether this object has the `[[IsHTMLDDA]]` internal slot.
    #[inline]
    pub(crate) fn is_html_dda(&self) -> bool {
        cfg!(feature = "annex-b") && (self.vtable_tag() & VTABLE_FLAG_HTML_DDA) != 0
    }

    /// Tests whether `[[Set]]` searches this object's ordinary named layout and prototype.
    #[inline]
    pub(crate) fn uses_ordinary_set_lookup(&self) -> bool {
        let methods = self.vtable();
        fn_addr_eq(methods.__set__, ORDINARY_INTERNAL_METHODS.__set__)
            && fn_addr_eq(
                methods.__get_own_property__,
                ORDINARY_INTERNAL_METHODS.__get_own_property__,
            )
            && fn_addr_eq(
                methods.__get_prototype_of__,
                ORDINARY_INTERNAL_METHODS.__get_prototype_of__,
            )
    }

    /// Tests whether this object reads, defines and lists its own properties with the ordinary
    /// internal methods. A change of attributes then runs no code and only changes the layout.
    #[inline]
    pub(crate) fn uses_ordinary_own_properties(&self) -> bool {
        let methods = self.vtable();
        fn_addr_eq(
            methods.__define_own_property__,
            ORDINARY_INTERNAL_METHODS.__define_own_property__,
        ) && fn_addr_eq(
            methods.__get_own_property__,
            ORDINARY_INTERNAL_METHODS.__get_own_property__,
        ) && fn_addr_eq(
            methods.__own_property_keys__,
            ORDINARY_INTERNAL_METHODS.__own_property_keys__,
        )
    }

    /// Tests whether a named write can update this object's property storage directly.
    #[inline]
    pub(crate) fn uses_ordinary_named_writes(&self) -> bool {
        (self.vtable_tag() & VTABLE_FLAG_NON_ORDINARY_OWN_WRITE) == 0
    }

    /// Array `[[DefineOwnProperty]]` delegates to the ordinary algorithm
    /// for every name except "length" and array indices. Keep this check
    /// specific to the cache key, never a fact about all receiver writes.
    #[inline]
    pub(crate) fn can_cache_named_write(&self, name: &JsString) -> bool {
        self.uses_ordinary_named_writes()
            || (self.is_array()
                && name != &crate::string::StaticJsStrings::LENGTH
                && !matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_)))
    }

    /// Checks if it's an `Array` object.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject, JsValue ,JsResult};
    /// # use boa_engine::object::builtins::JsArray;
    /// # fn main() -> JsResult<()> {
    /// let context = &mut Context::default();
    ///
    /// let array = JsArray::new(context)?;
    /// // A JsArray's inner JsObject is an array.
    /// assert!(JsObject::from(array).is_array());
    ///
    /// // An ordinary object is not an array.
    /// let obj = JsObject::with_object_proto(context.intrinsics());
    /// assert!(!obj.is_array());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn is_array(&self) -> bool {
        self.vtable_tag() == VTABLE_TAG_ARRAY
    }

    /// The inner implementation of `deep_strict_equals`, which keeps a list of values we've
    /// seen to avoid recursive objects.
    pub(crate) fn deep_strict_equals_inner(
        lhs: &Self,
        rhs: &Self,
        encounters: &mut HashSet<usize>,
        context: &mut Context,
    ) -> JsResult<bool> {
        // Loop through all the keys and if one is not equal, return false.
        fn key_loop(
            lhs: &JsObject,
            rhs: &JsObject,
            encounters: &mut HashSet<usize>,
            context: &mut Context,
        ) -> JsResult<bool> {
            let l_keys = lhs.own_property_keys(context)?;
            let r_keys = rhs.own_property_keys(context)?;

            if l_keys.len() != r_keys.len() {
                return Ok(false);
            }

            for key in &l_keys {
                let vl = lhs.get_property(key);
                let vr = rhs.get_property(key);

                match (vl, vr) {
                    (None, None) => {}
                    (Some(vl), Some(vr)) => match (vl.value(), vr.value()) {
                        (None, None) => {}
                        (Some(lv), Some(rv)) => {
                            if !lv.deep_strict_equals_inner(rv, encounters, context)? {
                                return Ok(false);
                            }
                        }
                        _ => {
                            return Ok(false);
                        }
                    },
                    _ => {
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        }

        let addr_l = std::ptr::from_ref::<Self>(lhs) as usize;
        let addr_r = std::ptr::from_ref::<Self>(rhs) as usize;

        if addr_r == addr_l {
            return Ok(true);
        }

        let contains_l = encounters.contains(&addr_l);
        let contains_r = encounters.contains(&addr_r);
        if contains_l || contains_r {
            return Ok(false);
        }

        encounters.insert(addr_l);
        encounters.insert(addr_r);

        // Make sure we clean up after the recursion.
        let result = key_loop(lhs, rhs, encounters, context);
        encounters.remove(&addr_l);
        encounters.remove(&addr_r);
        result
    }

    /// Checks that all own property keys and values are equal (recursively).
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject, JsResult, js_string};
    /// # fn main() -> JsResult<()> {
    /// let context = &mut Context::default();
    ///
    /// let obj1 = JsObject::with_object_proto(context.intrinsics());
    /// obj1.set(js_string!("key"), 42, false, context)?;
    ///
    /// let obj2 = JsObject::with_object_proto(context.intrinsics());
    /// obj2.set(js_string!("key"), 42, false, context)?;
    ///
    /// assert!(JsObject::deep_strict_equals(&obj1, &obj2, context)?);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn deep_strict_equals(lhs: &Self, rhs: &Self, context: &mut Context) -> JsResult<bool> {
        Self::deep_strict_equals_inner(lhs, rhs, &mut HashSet::new(), context)
    }

    /// The abstract operation `ToPrimitive` takes an input argument and an optional argument
    /// `PreferredType`.
    ///
    /// <https://tc39.es/ecma262/#sec-toprimitive>
    pub fn to_primitive(
        &self,
        context: &mut Context,
        preferred_type: PreferredType,
    ) -> JsResult<JsValue> {
        // a. Let exoticToPrim be ? GetMethod(input, @@toPrimitive).
        let Some(exotic_to_prim) = self.get_method(JsSymbol::to_primitive(), context)? else {
            // c. If preferredType is not present, let preferredType be number.
            let preferred_type = match preferred_type {
                PreferredType::Default | PreferredType::Number => PreferredType::Number,
                PreferredType::String => PreferredType::String,
            };
            return self.ordinary_to_primitive(context, preferred_type);
        };

        // b. If exoticToPrim is not undefined, then
        //    i. If preferredType is not present, let hint be "default".
        //    ii. Else if preferredType is string, let hint be "string".
        //    iii. Else,
        //        1. Assert: preferredType is number.
        //        2. Let hint be "number".
        let hint = match preferred_type {
            PreferredType::Default => js_string!("default"),
            PreferredType::String => js_string!("string"),
            PreferredType::Number => js_string!("number"),
        }
        .into();

        //    iv. Let result be ? Call(exoticToPrim, input, « hint »).
        let result = exotic_to_prim.call(&self.clone().into(), &[hint], context)?;

        //    v. If Type(result) is not Object, return result.
        //    vi. Throw a TypeError exception.
        if result.is_object() {
            Err(js_error!(
                TypeError: "method `[Symbol.toPrimitive]` cannot return an object"
            ))
        } else {
            Ok(result)
        }
    }

    /// Converts an object to a primitive.
    ///
    /// Diverges from the spec to prevent a stack overflow when the object is recursive.
    /// For example,
    /// ```javascript
    /// let a = [1];
    /// a[1] = a;
    /// console.log(a.toString()); // We print "1,"
    /// ```
    /// The spec doesn't mention what to do in this situation, but a naive implementation
    /// would overflow the stack recursively calling `toString()`. We follow v8 and SpiderMonkey
    /// instead by returning a default value for the given `hint` -- either `0.` or `""`.
    /// Example in v8: <https://repl.it/repls/IvoryCircularCertification#index.js>
    ///
    /// More information:
    ///  - [ECMAScript][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-ordinarytoprimitive
    pub(crate) fn ordinary_to_primitive(
        &self,
        context: &mut Context,
        hint: PreferredType,
    ) -> JsResult<JsValue> {
        // 1. Assert: Type(O) is Object.
        //      Already is JsObject by type.
        // 2. Assert: Type(hint) is String and its value is either "string" or "number".
        debug_assert!(hint == PreferredType::String || hint == PreferredType::Number);

        // Diverge from the spec here to make sure we aren't going to overflow the stack by converting
        // a recursive structure
        // We can follow v8 & SpiderMonkey's lead and return a default value for the hint in this situation
        // (see https://repl.it/repls/IvoryCircularCertification#index.js)
        let recursion_limiter = RecursionLimiter::new(self.as_ref());
        if recursion_limiter.live {
            // we're in a recursive object, bail
            return Ok(match hint {
                PreferredType::Number => JsValue::new(0),
                PreferredType::String => JsValue::new(js_string!()),
                PreferredType::Default => unreachable!("checked type hint in step 2"),
            });
        }

        // 3. If hint is "string", then
        //    a. Let methodNames be « "toString", "valueOf" ».
        // 4. Else,
        //    a. Let methodNames be « "valueOf", "toString" ».
        let method_names = if hint == PreferredType::String {
            [js_string!("toString"), js_string!("valueOf")]
        } else {
            [js_string!("valueOf"), js_string!("toString")]
        };

        // 5. For each name in methodNames in List order, do
        for name in method_names {
            // a. Let method be ? Get(O, name).
            let method = self.get(name, context)?;

            // b. If IsCallable(method) is true, then
            if let Some(method) = method.as_callable() {
                // i. Let result be ? Call(method, O).
                let result = method.call(&self.clone().into(), &[], context)?;

                // ii. If Type(result) is not Object, return result.
                if !result.is_object() {
                    return Ok(result);
                }
            }
        }

        // 6. Throw a TypeError exception.
        Err(JsNativeError::typ()
            .with_message("cannot convert object to primitive value")
            .into())
    }

    /// The abstract operation `ToPropertyDescriptor`.
    ///
    /// More information:
    /// - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-topropertydescriptor
    pub fn to_property_descriptor(&self, context: &mut Context) -> JsResult<PropertyDescriptor> {
        // 1 is implemented on the method `to_property_descriptor` of value

        // 2. Let desc be a new Property Descriptor that initially has no fields.
        let mut desc = PropertyDescriptor::builder();

        // 3. Let hasEnumerable be ? HasProperty(Obj, "enumerable").
        // 4. If hasEnumerable is true, then ...
        if let Some(enumerable) = self.try_get(js_string!("enumerable"), context)? {
            // a. Let enumerable be ! ToBoolean(? Get(Obj, "enumerable")).
            // b. Set desc.[[Enumerable]] to enumerable.
            desc = desc.enumerable(enumerable.to_boolean());
        }

        // 5. Let hasConfigurable be ? HasProperty(Obj, "configurable").
        // 6. If hasConfigurable is true, then ...
        if let Some(configurable) = self.try_get(js_string!("configurable"), context)? {
            // a. Let configurable be ! ToBoolean(? Get(Obj, "configurable")).
            // b. Set desc.[[Configurable]] to configurable.
            desc = desc.configurable(configurable.to_boolean());
        }

        // 7. Let hasValue be ? HasProperty(Obj, "value").
        // 8. If hasValue is true, then ...
        if let Some(value) = self.try_get(js_string!("value"), context)? {
            // a. Let value be ? Get(Obj, "value").
            // b. Set desc.[[Value]] to value.
            desc = desc.value(value);
        }

        // 9. Let hasWritable be ? HasProperty(Obj, ).
        // 10. If hasWritable is true, then ...
        if let Some(writable) = self.try_get(js_string!("writable"), context)? {
            // a. Let writable be ! ToBoolean(? Get(Obj, "writable")).
            // b. Set desc.[[Writable]] to writable.
            desc = desc.writable(writable.to_boolean());
        }

        // 11. Let hasGet be ? HasProperty(Obj, "get").
        // 12. If hasGet is true, then
        // 12.a. Let getter be ? Get(Obj, "get").
        let get = if let Some(getter) = self.try_get(js_string!("get"), context)? {
            // b. If IsCallable(getter) is false and getter is not undefined, throw a TypeError exception.
            // todo: extract IsCallable to be callable from Value
            if !getter.is_undefined() && getter.as_object().is_none_or(|o| !o.is_callable()) {
                return Err(JsNativeError::typ()
                    .with_message("Property descriptor getter must be callable")
                    .into());
            }
            // c. Set desc.[[Get]] to getter.
            Some(getter)
        } else {
            None
        };

        // 13. Let hasSet be ? HasProperty(Obj, "set").
        // 14. If hasSet is true, then
        // 14.a. Let setter be ? Get(Obj, "set").
        let set = if let Some(setter) = self.try_get(js_string!("set"), context)? {
            // 14.b. If IsCallable(setter) is false and setter is not undefined, throw a TypeError exception.
            // todo: extract IsCallable to be callable from Value
            if !setter.is_undefined() && setter.as_object().is_none_or(|o| !o.is_callable()) {
                return Err(JsNativeError::typ()
                    .with_message("Property descriptor setter must be callable")
                    .into());
            }
            // 14.c. Set desc.[[Set]] to setter.
            Some(setter)
        } else {
            None
        };

        // 15. If desc.[[Get]] is present or desc.[[Set]] is present, then ...
        // a. If desc.[[Value]] is present or desc.[[Writable]] is present, throw a TypeError exception.
        if get.as_ref().or(set.as_ref()).is_some() && desc.inner().is_data_descriptor() {
            return Err(JsNativeError::typ()
                .with_message(
                    "Invalid property descriptor.\
Cannot both specify accessors and a value or writable attribute",
                )
                .into());
        }

        desc = desc.maybe_get(get).maybe_set(set);

        // 16. Return desc.
        Ok(desc.build())
    }

    // Allow lint, false positive.
    #[allow(clippy::assigning_clones)]
    pub(crate) fn get_property(&self, key: &PropertyKey) -> Option<PropertyDescriptor> {
        let mut obj = Some(self.clone());

        while let Some(o) = obj {
            if let Some(v) = o.borrow().properties.get(key) {
                return Some(v);
            }
            obj = o.borrow().prototype().clone();
        }
        None
    }

    /// Casts to a `BufferObject` if the object is an `ArrayBuffer` or a `SharedArrayBuffer`.
    #[inline]
    pub(crate) fn into_buffer_object(self) -> Result<BufferObject, JsObject> {
        match self.downcast::<ArrayBuffer>() {
            Ok(buffer) => Ok(BufferObject::Buffer(buffer)),
            Err(object) => object
                .downcast::<SharedArrayBuffer>()
                .map(BufferObject::SharedBuffer),
        }
    }
}

impl<T: NativeObject> JsObject<T> {
    /// Creates a weak handle that does not keep this object alive.
    #[inline]
    #[must_use]
    pub fn downgrade(&self) -> WeakJsObject<T> {
        WeakJsObject::new(self)
    }

    /// Immutably borrows the `Object`.
    ///
    /// The borrow lasts until the returned `Ref` exits scope.
    /// Multiple immutable borrows can be taken out at the same time.
    ///
    /// # Panics
    ///
    /// Panics if the object is currently mutably borrowed.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::JsObject;
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// let obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    ///
    /// // Multiple immutable borrows are allowed.
    /// let borrowed = obj.borrow();
    /// assert!(borrowed.prototype().is_none());
    /// ```
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn borrow(&self) -> Ref<'_, Object<T>> {
        self.try_borrow().expect("Object already mutably borrowed")
    }

    /// Mutably borrows the Object.
    ///
    /// The borrow lasts until the returned `RefMut` exits scope.
    /// The object cannot be borrowed while this borrow is active.
    ///
    /// # Panics
    /// Panics if the object is currently borrowed.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject};
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// let context = &mut Context::default();
    /// let obj = JsObject::from_proto_and_data(
    ///     context.intrinsics().constructors().object().prototype(),
    ///     OrdinaryObject,
    /// );
    ///
    /// // Set the prototype to `None` via a mutable borrow.
    /// obj.borrow_mut().set_prototype(None);
    /// assert!(obj.prototype().is_none());
    /// ```
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn borrow_mut(&self) -> RefMut<'_, Object<T>> {
        self.try_borrow_mut().expect("Object already borrowed")
    }

    /// Immutably borrows the `Object`, returning an error if the value is currently mutably borrowed.
    ///
    /// The borrow lasts until the returned `GcCellRef` exits scope.
    /// Multiple immutable borrows can be taken out at the same time.
    ///
    /// This is the non-panicking variant of [`borrow`](#method.borrow).
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::JsObject;
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// let obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    ///
    /// // Non-panicking immutable borrow.
    /// let result = obj.try_borrow();
    /// assert!(result.is_ok());
    /// ```
    #[inline]
    pub fn try_borrow(&self) -> StdResult<Ref<'_, Object<T>>, BorrowError> {
        self.inner.object.try_borrow().map_err(|_| BorrowError)
    }

    /// Mutably borrows the object, returning an error if the value is currently borrowed.
    ///
    /// The borrow lasts until the returned `GcCellRefMut` exits scope.
    /// The object be borrowed while this borrow is active.
    ///
    /// This is the non-panicking variant of [`borrow_mut`](#method.borrow_mut).
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::JsObject;
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// let obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    ///
    /// // Non-panicking mutable borrow.
    /// let result = obj.try_borrow_mut();
    /// assert!(result.is_ok());
    /// ```
    #[inline]
    pub fn try_borrow_mut(&self) -> StdResult<RefMut<'_, Object<T>>, BorrowMutError> {
        let borrowed = self
            .inner
            .object
            .try_borrow_mut()
            .map_err(|_| BorrowMutError)?;
        Gc::clear_trivial_and_no_counted(&self.inner);
        bump_object_mutation_epoch();
        Ok(borrowed)
    }

    /// Mutably borrows an `Object` strictly for in-place dense indexed array growth (never
    /// swapping `Object<T>` or introducing `UniqueShape`, holey/sparse storage, or private
    /// elements), clearing `TRIVIAL_DROP_BIT` while preserving `NO_COUNTED_EDGES_BIT`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn try_borrow_mut_dense_grow(
        &self,
    ) -> StdResult<RefMut<'_, Object<T>>, BorrowMutError> {
        let borrowed = self
            .inner
            .object
            .try_borrow_mut()
            .map_err(|_| BorrowMutError)?;
        Gc::clear_trivial_drop(&self.inner);
        bump_object_mutation_epoch();
        Ok(borrowed)
    }

    /// Mutates an unborrowed object in-place for a non-GC, non-reentrant dense array grow
    /// without bumping thread-local borrow counters.
    ///
    /// # Safety
    ///
    /// `f` must not trigger garbage collection, re-enter JS, or borrow any `GcRefCell`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) unsafe fn with_unborrowed_mut_dense_grow<R>(
        &self,
        f: impl FnOnce(&mut Object<T>) -> R,
    ) -> Option<R> {
        if !self.inner.object.is_unborrowed() {
            return None;
        }
        Gc::clear_trivial_drop(&self.inner);
        bump_object_mutation_epoch();
        // SAFETY: `is_unborrowed()` verified no active borrow exists on this cell, and the
        // caller guarantees `f` neither triggers GC nor re-enters any `GcRefCell` borrow.
        Some(f(unsafe { &mut *self.inner.object.as_ptr() }))
    }

    /// Checks if the garbage collected memory is the same.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::JsObject;
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// let obj = JsObject::from_proto_and_data(None, OrdinaryObject);
    /// let clone = obj.clone();
    ///
    /// // A clone points to the same GC allocation.
    /// assert!(JsObject::equals(&obj, &clone));
    ///
    /// // A separate object is different, even with identical data.
    /// let other = JsObject::from_proto_and_data(None, OrdinaryObject);
    /// assert!(!JsObject::equals(&obj, &other));
    /// ```
    #[must_use]
    #[inline]
    pub fn equals(lhs: &Self, rhs: &Self) -> bool {
        Gc::ptr_eq(lhs.inner(), rhs.inner())
    }

    /// The address that identifies this object while it is alive.
    #[inline]
    pub(crate) fn addr(&self) -> usize {
        std::ptr::from_ref(&*self.inner.object).addr()
    }

    /// Get the prototype of the object.
    ///
    /// # Panics
    ///
    /// Panics if the object is currently mutably borrowed.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject};
    /// let context = &mut Context::default();
    ///
    /// let obj = JsObject::with_object_proto(context.intrinsics());
    /// assert!(obj.prototype().is_some());
    ///
    /// let null_obj = JsObject::with_null_proto();
    /// assert!(null_obj.prototype().is_none());
    /// ```
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn prototype(&self) -> JsPrototype {
        self.borrow().prototype()
    }

    /// Get the extensibility of the object.
    ///
    /// # Panics
    ///
    /// Panics if the object is currently mutably borrowed.
    pub(crate) fn extensible(&self) -> bool {
        self.borrow().extensible()
    }

    /// Set the prototype of the object.
    ///
    /// # Panics
    ///
    /// Panics if the object is currently mutably borrowed
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject};
    /// let context = &mut Context::default();
    /// let obj = JsObject::with_object_proto(context.intrinsics());
    ///
    /// assert!(obj.prototype().is_some());
    ///
    /// // Set the prototype to `None`.
    /// obj.set_prototype(None);
    /// assert!(obj.prototype().is_none());
    /// ```
    #[inline]
    #[track_caller]
    #[allow(clippy::must_use_candidate)]
    pub fn set_prototype(&self, prototype: JsPrototype) -> bool {
        self.borrow_mut().set_prototype(prototype)
    }

    /// Helper function for property insertion.
    #[track_caller]
    pub(crate) fn insert<K, P>(&self, key: K, property: P) -> bool
    where
        K: Into<PropertyKey>,
        P: Into<PropertyDescriptor>,
    {
        self.borrow_mut().insert(key, property)
    }

    /// Inserts a field in the object `properties` without checking if it's writable.
    ///
    /// If a field was already in the object with the same name, than `true` is returned
    /// with that field, otherwise `false` is returned.
    pub fn insert_property<K, P>(&self, key: K, property: P) -> bool
    where
        K: Into<PropertyKey>,
        P: Into<PropertyDescriptor>,
    {
        self.insert(key.into(), property)
    }

    /// It determines if Object is a callable function with a `[[Call]]` internal method.
    ///
    /// More information:
    /// - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-iscallable
    #[inline]
    #[must_use]
    pub fn is_callable(&self) -> bool {
        !fn_addr_eq(self.vtable().__call__, ORDINARY_INTERNAL_METHODS.__call__)
    }

    /// It determines if Object is a function object with a `[[Construct]]` internal method.
    ///
    /// More information:
    /// - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-isconstructor
    #[inline]
    #[must_use]
    pub fn is_constructor(&self) -> bool {
        !fn_addr_eq(
            self.vtable().__construct__,
            ORDINARY_INTERNAL_METHODS.__construct__,
        )
    }

    #[inline]
    pub(crate) fn vtable_tag(&self) -> u32 {
        self.inner.object.tag()
    }

    #[inline]
    pub(crate) fn vtable(&self) -> &'static InternalObjectMethods {
        vtable_from_tag(self.vtable_tag())
    }

    pub(crate) fn inner(&self) -> &Gc<VTableObject<T>> {
        &self.inner
    }

    pub(crate) fn from_inner(inner: Gc<VTableObject<T>>) -> Self {
        Self { inner }
    }
}

impl<T: NativeObject> JsObject<T> {
    /// Creates a new `JsObject` from its root shape, prototype, and data.
    ///
    /// Note that the returned object will not be erased to be convertible to a
    /// `JsValue`. To erase the pointer, call [`JsObject::upcast`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::{Context, JsObject};
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// let context = &mut Context::default();
    ///
    /// let typed_obj = JsObject::new(
    ///     context.root_shape(),
    ///     context.intrinsics().constructors().object().prototype(),
    ///     OrdinaryObject,
    /// );
    ///
    /// // Upcast to an erased JsObject to use with JsValue.
    /// let obj = typed_obj.upcast();
    /// assert!(obj.is_ordinary());
    /// ```
    pub fn new<O: Into<Option<JsObject>>>(root_shape: &RootShape, prototype: O, data: T) -> Self {
        let internal_methods = data.internal_methods();
        let inner = VTableObject::alloc_gc(
            Object {
                data: ObjectData::new(data),
                properties: PropertyMap::from_prototype_with_shared_shape_root(
                    root_shape.shape_for_vtable(internal_methods),
                    prototype.into(),
                ),
            },
            internal_methods,
        );

        Self { inner }
    }

    /// Creates a new `JsObject` from prototype, and data.
    ///
    /// Note that the returned object will not be erased to be convertible to a
    /// `JsValue`. To erase the pointer, call [`JsObject::upcast`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::JsObject;
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// let typed_obj = JsObject::new_unique(None, OrdinaryObject);
    ///
    /// // Upcast to an erased JsObject.
    /// let obj = typed_obj.upcast();
    /// assert!(obj.is_ordinary());
    /// assert!(obj.prototype().is_none());
    /// ```
    pub fn new_unique<O: Into<Option<JsObject>>>(prototype: O, data: T) -> Self {
        let internal_methods = data.internal_methods();
        let inner = VTableObject::alloc_gc(
            Object {
                data: ObjectData::new(data),
                properties: PropertyMap::from_prototype_unique_shape(prototype.into()),
            },
            internal_methods,
        );

        Self { inner }
    }

    /// Upcasts this object's inner data from a specific type `T` to an erased type
    /// `dyn NativeObject`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use boa_engine::JsObject;
    /// # use boa_engine::builtins::object::OrdinaryObject;
    /// // Create a typed JsObject<OrdinaryObject>.
    /// let typed_obj = JsObject::new_unique(None, OrdinaryObject);
    ///
    /// // Upcast erases the type, producing an untyped JsObject.
    /// let obj: JsObject = typed_obj.upcast();
    /// assert!(obj.is_ordinary());
    /// ```
    #[must_use]
    pub fn upcast(self) -> JsObject {
        // SAFETY: The pointer is guaranteed to be valid.
        // `VTableObject<ErasedObjectData>` and `VTableObject<T>` have the same size and alignment.
        let inner = unsafe { Gc::cast_unchecked::<ErasedVTableObject>(self.inner) };

        JsObject { inner }
    }
}

impl<T: NativeObject> AsRef<GcRefCell<Object<T>>> for JsObject<T> {
    #[inline]
    fn as_ref(&self) -> &GcRefCell<Object<T>> {
        &self.inner.object
    }
}

impl<T: NativeObject> From<Gc<VTableObject<T>>> for JsObject<T> {
    #[inline]
    fn from(inner: Gc<VTableObject<T>>) -> Self {
        Self { inner }
    }
}

impl<T: NativeObject> PartialEq for JsObject<T> {
    fn eq(&self, other: &Self) -> bool {
        Self::equals(self, other)
    }
}

impl<T: NativeObject> Eq for JsObject<T> {}

impl<T: NativeObject> Hash for JsObject<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::hash(self.as_ref(), state);
    }
}

/// An error returned by [`JsObject::try_borrow`](struct.JsObject.html#method.try_borrow).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BorrowError;

impl Display for BorrowError {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt("Object already mutably borrowed", f)
    }
}

impl Error for BorrowError {}

/// An error returned by [`JsObject::try_borrow_mut`](struct.JsObject.html#method.try_borrow_mut).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BorrowMutError;

impl Display for BorrowMutError {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt("Object already borrowed", f)
    }
}

impl Error for BorrowMutError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum RecursionValueState {
    /// This value is "live": there's an active `RecursionLimiter` that hasn't been dropped.
    Live,
    /// This value has been seen before, but the recursion limiter has been dropped.
    /// For example:
    /// ```javascript
    /// let b = [];
    /// JSON.stringify([ // Create a recursion limiter for the root here
    ///    b,            // state for b's &JsObject here is None
    ///    b,            // state for b's &JsObject here is Visited
    /// ]);
    /// ```
    Visited,
}

/// Prevents infinite recursion during `Debug::fmt`, `JSON.stringify`, and other conversions.
/// This uses a thread local, so is not safe to use where the object graph will be traversed by
/// multiple threads!
#[derive(Debug)]
pub struct RecursionLimiter {
    /// If this was the first `JsObject` in the tree.
    top_level: bool,
    /// The ptr being kept in the `HashSet`, so we can delete it when we drop.
    ptr: usize,
    /// If this `JsObject` has been visited before in the graph, but not in the current branch.
    pub visited: bool,
    /// If this `JsObject` has been visited in the current branch of the graph.
    pub live: bool,
}

impl Drop for RecursionLimiter {
    fn drop(&mut self) {
        if self.top_level {
            // When the top level of the graph is dropped, we can free the entire map for the next traversal.
            SEEN.with(|hm| hm.borrow_mut().clear());
        } else if !self.live {
            // This was the first RL for this object to become live, so it's no longer live now that it's dropped.
            SEEN.with(|hm| {
                hm.borrow_mut()
                    .insert(self.ptr, RecursionValueState::Visited)
            });
        }
    }
}

thread_local! {
    /// The map of pointers to `JsObject` that have been visited during the current `Debug::fmt` graph,
    /// and the current state of their RecursionLimiter (dropped or live -- see `RecursionValueState`)
    static SEEN: RefCell<HashMap<usize, RecursionValueState>> = RefCell::new(HashMap::new());
}

impl RecursionLimiter {
    /// Determines if the specified `T` has been visited, and returns a struct that will free it when dropped.
    ///
    /// This is done by maintaining a thread-local hashset containing the pointers of `T` values that have been
    /// visited. The first `T` visited will clear the hashset, while any others will check if they are contained
    /// by the hashset.
    pub fn new<T: ?Sized>(o: &T) -> Self {
        let ptr: *const _ = o;
        let ptr = ptr.cast::<()>() as usize;
        let (top_level, visited, live) = SEEN.with(|hm| {
            let mut hm = hm.borrow_mut();
            let top_level = hm.is_empty();
            let old_state = hm.insert(ptr, RecursionValueState::Live);

            (
                top_level,
                old_state == Some(RecursionValueState::Visited),
                old_state == Some(RecursionValueState::Live),
            )
        });

        Self {
            top_level,
            ptr,
            visited,
            live,
        }
    }
}

impl<T: NativeObject> Debug for JsObject<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let limiter = RecursionLimiter::new(self.as_ref());

        // Typically, using `!limiter.live` would be good enough here.
        // However, the JS object hierarchy involves quite a bit of repetition, and the sheer amount of data makes
        // understanding the Debug output impossible; limiting the usefulness of it.
        //
        // Instead, we check if the object has appeared before in the entire graph. This means that objects will appear
        // at most once, hopefully making things a bit clearer.
        if !limiter.visited && !limiter.live {
            let ptr: *const _ = self.as_ref();
            let ptr = ptr.cast::<()>();
            let obj = self.borrow();
            let kind = obj.data().type_name_of_value();
            if self.is_callable() {
                let name_prop = obj
                    .properties()
                    .get(&PropertyKey::String(js_string!("name")));
                let name = match name_prop {
                    None => JsString::default(),
                    Some(prop) => prop
                        .value()
                        .and_then(JsValue::as_string)
                        .unwrap_or_default(),
                };

                return f.write_fmt(format_args!("({:?}) {:?} 0x{:X}", kind, name, ptr as usize));
            }

            f.write_fmt(format_args!("({:?}) 0x{:X}", kind, ptr as usize))
        } else {
            f.write_str("{ ... }")
        }
    }
}
