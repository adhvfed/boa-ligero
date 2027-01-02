//! Boa's representation of a JavaScript object and builtin object wrappers
//!
//! For the builtin object wrappers, please see [`object::builtins`][builtins] for implementors.

use datatypes::ObjectData;
pub use jsobject::{RecursionLimiter, Ref, RefMut};
pub use operations::IntegrityLevel;
pub use property_map::*;

use self::{internal_methods::ORDINARY_INTERNAL_METHODS, shape::Shape};
use crate::{
    Context, JsString, JsSymbol, JsValue,
    builtins::{OrdinaryObject, function::ConstructorKind},
    context::intrinsics::StandardConstructor,
    js_string,
    native_function::{NativeFunction, NativeFunctionObject},
    property::{Attribute, PropertyDescriptor, PropertyKey},
    realm::Realm,
    string::StaticJsStrings,
};

use boa_gc::{Finalize, Trace};
use rustc_hash::FxHashMap;
use std::{
    any::{Any, TypeId},
    cell::{Cell, RefCell, UnsafeCell},
    fmt::Debug,
};

const PRIVATE_HOT_CACHE_SIZE: usize = 64;
const PRIVATE_HOT_CACHE_MASK: usize = PRIVATE_HOT_CACHE_SIZE - 1;

#[derive(Clone, Copy)]
struct PrivateHotCacheEntry {
    /// Pinned `Object<T>` address (`0` = empty).
    obj_addr: usize,
    /// Pointer to the live `Vec<PrivateSlot>` buffer owned by `PRIVATE_ELEMENTS[obj_addr]`.
    slots_ptr: *mut PrivateSlot,
    /// Number of initialized `PrivateSlot` entries at `slots_ptr`.
    slots_len: usize,
}

impl PrivateHotCacheEntry {
    const EMPTY: Self = Self {
        obj_addr: 0,
        slots_ptr: std::ptr::null_mut(),
        slots_len: 0,
    };
}

#[inline]
const fn private_hot_cache_index(obj_addr: usize) -> usize {
    ((obj_addr >> 6) ^ (obj_addr >> 12)) & PRIVATE_HOT_CACHE_MASK
}

thread_local! {
    /// Side table for `[[PrivateElements]]` (ES2022 private fields and class brands),
    /// keyed by the pinned address of the owning `Object<T>` inside its GC box.
    ///
    /// Keeping this out of `Object<T>` shrinks every `JsObject` by 8 bytes so the entire
    /// `GcBox<VTableObject<OrdinaryObject>>` header fits in a single 64-byte cache line.
    static PRIVATE_ELEMENTS: RefCell<FxHashMap<usize, UnsafeCell<Vec<PrivateSlot>>>> =
        RefCell::new(FxHashMap::default());

    /// Direct-mapped L1 hot cache over `PRIVATE_ELEMENTS` for O(1) private-field lookups
    /// without `FxHashMap` hashing/probing, `RefCell` borrows, or lazy TLS init checks.
    ///
    /// Invariant: any entry with `obj_addr != 0` points to the live `Vec<PrivateSlot>` buffer
    /// currently stored in `PRIVATE_ELEMENTS[obj_addr]`. Refreshed on every insert/grow and
    /// cleared before removal in `take_private_elements`.
    static PRIVATE_HOT_CACHE: UnsafeCell<[PrivateHotCacheEntry; PRIVATE_HOT_CACHE_SIZE]> =
        const { UnsafeCell::new([PrivateHotCacheEntry::EMPTY; PRIVATE_HOT_CACHE_SIZE]) };

    /// Monotonic epoch bumped whenever any `Vec<PrivateSlot>` buffer in `PRIVATE_ELEMENTS`
    /// is potentially reallocated or removed (on finalization). Never bumped on in-place
    /// private field reads or writes, allowing JIT inline caches to validate cached
    /// `*mut PrivateSlot` pointers with a single 64-bit load and compare.
    static PRIVATE_ELEMENTS_EPOCH: Cell<u64> = const { Cell::new(1) };
}

/// Returns the current private-elements structural epoch for this thread.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[inline]
pub(crate) fn private_elements_epoch() -> u64 {
    PRIVATE_ELEMENTS_EPOCH.with(Cell::get)
}

/// Returns a raw pointer to the thread-local private-elements structural epoch word.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[inline]
pub(crate) fn private_elements_epoch_ptr() -> *const u64 {
    PRIVATE_ELEMENTS_EPOCH.with(Cell::as_ptr).cast_const()
}

#[inline]
fn bump_private_elements_epoch() {
    let _ = PRIVATE_ELEMENTS_EPOCH.try_with(|epoch| {
        epoch.set(epoch.get().wrapping_add(1).max(1));
    });
}

#[inline]
fn update_private_hot_cache(obj_addr: usize, slots_ptr: *mut PrivateSlot, slots_len: usize) {
    PRIVATE_HOT_CACHE.with(|cache| {
        // SAFETY: Single-threaded TLS access; no re-entrancy while touching this slot.
        let entries = unsafe { &mut *cache.get() };
        entries[private_hot_cache_index(obj_addr)] = PrivateHotCacheEntry {
            obj_addr,
            slots_ptr,
            slots_len,
        };
    });
}

#[inline]
fn invalidate_private_hot_cache(obj_addr: usize) {
    PRIVATE_HOT_CACHE.with(|cache| {
        // SAFETY: Single-threaded TLS access; no re-entrancy while touching this slot.
        let entries = unsafe { &mut *cache.get() };
        let entry = &mut entries[private_hot_cache_index(obj_addr)];
        if entry.obj_addr == obj_addr {
            *entry = PrivateHotCacheEntry::EMPTY;
        }
    });
}

/// Finds a live `*mut PrivateSlot` for `(obj_addr, key)` using `PRIVATE_HOT_CACHE` and
/// `slot_hint`, falling back to `PRIVATE_ELEMENTS` on cache miss.
#[inline]
pub(super) fn find_private_slot_ptr(
    obj_addr: usize,
    key: usize,
    slot_hint: &Cell<u32>,
) -> Option<*mut PrivateSlot> {
    let (slots_ptr, slots_len) = PRIVATE_HOT_CACHE.with(|cache| {
        // SAFETY: Single-threaded TLS access; no mutation to `PRIVATE_HOT_CACHE` occurs here.
        let entry = unsafe { &(*cache.get())[private_hot_cache_index(obj_addr)] };
        if entry.obj_addr == obj_addr {
            (entry.slots_ptr, entry.slots_len)
        } else {
            (std::ptr::null_mut(), 0)
        }
    });
    if !slots_ptr.is_null() {
        return find_in_private_slots_raw(slots_ptr, slots_len, key, slot_hint);
    }
    find_private_slot_ptr_slow(obj_addr, key, slot_hint)
}

#[inline]
fn find_in_private_slots_raw(
    slots_ptr: *mut PrivateSlot,
    slots_len: usize,
    key: usize,
    slot_hint: &Cell<u32>,
) -> Option<*mut PrivateSlot> {
    let hint = slot_hint.get() as usize;
    if hint < slots_len {
        // SAFETY: `hint < slots_len`, and `slots_ptr..slots_ptr + slots_len` is initialized.
        let candidate = unsafe { slots_ptr.add(hint) };
        if unsafe { (*candidate).key } == key {
            return Some(candidate);
        }
    }
    for i in 0..slots_len {
        // SAFETY: `i < slots_len`, and `slots_ptr..slots_ptr + slots_len` is initialized.
        let candidate = unsafe { slots_ptr.add(i) };
        if unsafe { (*candidate).key } == key {
            slot_hint.set(i as u32);
            return Some(candidate);
        }
    }
    None
}

#[cold]
#[inline(never)]
fn find_private_slot_ptr_slow(
    obj_addr: usize,
    key: usize,
    slot_hint: &Cell<u32>,
) -> Option<*mut PrivateSlot> {
    let (slots_ptr, slots_len) = PRIVATE_ELEMENTS
        .try_with(|table| {
            let map = table.borrow();
            let cell = map.get(&obj_addr)?;
            // SAFETY: Single-threaded TLS access; no concurrent mutation to this `Vec`.
            let slots = unsafe { &mut *cell.get() };
            Some((slots.as_mut_ptr(), slots.len()))
        })
        .ok()
        .flatten()?;
    update_private_hot_cache(obj_addr, slots_ptr, slots_len);
    find_in_private_slots_raw(slots_ptr, slots_len, key, slot_hint)
}

#[cfg(test)]
mod tests;

pub(crate) mod internal_methods;
mod legacy_platform_object;

pub mod builtins;
mod datatypes;
mod dense_element;
mod dense_i32;
mod jsobject;
mod operations;
mod property_map;
mod storage;
mod weak;

pub mod shape;

pub(crate) use builtins::*;

pub use datatypes::JsData;
pub use dense_element::DenseElementVec;
pub use dense_i32::DenseI32Vec;
pub use jsobject::*;
pub use legacy_platform_object::{
    IndexedGetter, IndexedLength, IndexedSetter, LegacyPlatformObjectType, NamedDeleter,
    NamedGetter, NamedNames, NamedSetter,
};
pub(crate) use storage::ObjectStorage;
pub use weak::WeakJsObject;

/// Const `constructor`, usually set on prototypes as a key to point to their respective constructor object.
pub const CONSTRUCTOR: JsString = js_string!("constructor");

/// Const `prototype`, usually set on constructors as a key to point to their respective prototype object.
pub const PROTOTYPE: JsString = js_string!("prototype");

/// A type alias for an object prototype.
///
/// A `None` values means that the prototype is the `null` value.
pub type JsPrototype = Option<JsObject>;

/// This trait allows Rust types to be passed around as objects.
///
/// This is automatically implemented when a type implements `Any`, `Trace`, and `JsData`.
pub trait NativeObject: Any + Trace + JsData {
    /// Convert the Rust type which implements `NativeObject` to a `&dyn Any`.
    fn as_any(&self) -> &dyn Any;

    /// Convert the Rust type which implements `NativeObject` to a `&mut dyn Any`.
    fn as_mut_any(&mut self) -> &mut dyn Any;

    /// Gets the type name of the value.
    fn type_name_of_value(&self) -> &'static str;
}

// TODO: Use super trait casting in Rust 1.75
impl<T: Any + Trace + JsData> NativeObject for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_mut_any(&mut self) -> &mut dyn Any {
        self
    }

    fn type_name_of_value(&self) -> &'static str {
        fn name_of_val<T: ?Sized>(_val: &T) -> &'static str {
            std::any::type_name::<T>()
        }

        name_of_val(self)
    }
}

// TODO: Use super trait casting in Rust 1.75
impl dyn NativeObject {
    /// Returns `true` if the inner type is the same as `T`.
    #[inline]
    pub fn is<T: NativeObject>(&self) -> bool {
        // Get `TypeId` of the type this function is instantiated with.
        let t = TypeId::of::<T>();

        // Get `TypeId` of the type in the trait object (`self`).
        let concrete = self.type_id();

        // Compare both `TypeId`s on equality.
        t == concrete
    }

    /// Returns some reference to the inner value if it is of type `T`, or
    /// `None` if it isn't.
    #[inline]
    pub fn downcast_ref<T: NativeObject>(&self) -> Option<&T> {
        if self.is::<T>() {
            // SAFETY: just checked whether we are pointing to the correct type, and we can rely on
            // that check for memory safety because we have implemented NativeObject for all types; no other
            // impls can exist as they would conflict with our impl.
            unsafe { Some(self.downcast_ref_unchecked()) }
        } else {
            None
        }
    }

    /// Returns some mutable reference to the inner value if it is of type `T`, or
    /// `None` if it isn't.
    #[inline]
    pub fn downcast_mut<T: NativeObject>(&mut self) -> Option<&mut T> {
        if self.is::<T>() {
            // SAFETY: Already checked if inner type is T, so this is safe.
            unsafe { Some(self.downcast_mut_unchecked()) }
        } else {
            None
        }
    }

    /// Returns a reference to the inner value as type `dyn T`.
    ///
    /// # Safety
    ///
    /// The contained value must be of type `T`. Calling this method
    /// with the incorrect type is *undefined behavior*.
    #[inline]
    pub unsafe fn downcast_ref_unchecked<T: NativeObject>(&self) -> &T {
        debug_assert!(self.is::<T>());
        let ptr: *const dyn NativeObject = self;
        // SAFETY: caller guarantees that T is the correct type
        unsafe { &*ptr.cast::<T>() }
    }

    /// Returns a mutable reference to the inner value as type `dyn T`.
    ///
    /// # Safety
    ///
    /// The contained value must be of type `T`. Calling this method
    /// with the incorrect type is *undefined behavior*.
    #[inline]
    pub unsafe fn downcast_mut_unchecked<T: NativeObject>(&mut self) -> &mut T {
        debug_assert!(self.is::<T>());
        // SAFETY: caller guarantees that T is the correct type
        let ptr: *mut dyn NativeObject = self;
        unsafe { &mut *ptr.cast::<T>() }
    }
}

/// The internal representation of a JavaScript object.
#[derive(Debug, Finalize)]
// SAFETY: This type must use `#[repr(C)]` to prevent the compiler from reordering fields,
//         as it is used for casting between types.
#[repr(C)]
pub struct Object<T: ?Sized> {
    /// The collection of properties contained in the object (also packs the `[[Extensible]]`
    /// and `[[PrivateElements]]` presence bits inside `properties.storage`).
    pub(crate) properties: PropertyMap,
    /// The inner object data
    data: ObjectData<T>,
}

// SAFETY: `Object<T>` traces `properties.shape`, `properties.storage`, `properties.indexed_properties`,
// any side-table `private_elements`, and `data`. `Object` does not implement `Drop`.
unsafe impl<T: Trace + ?Sized> Trace for Object<T> {
    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        #[cold]
        #[inline(never)]
        unsafe fn trace_slow<T: Trace + ?Sized>(this: &Object<T>, tracer: &mut boa_gc::Tracer) {
            tracer.reserve(this.properties.storage.len() + 1);
            // SAFETY: Tracing all GC-managed fields of `Object<T>`.
            unsafe {
                Trace::trace(&this.properties.shape, tracer);
                Trace::trace(&this.properties.storage, tracer);
                Trace::trace(&this.data, tracer);
                if this.properties.indexed_properties.needs_trace() {
                    Trace::trace(&this.properties.indexed_properties, tracer);
                }
                if this.properties.storage.has_private_elements() {
                    this.with_private_elements(|slots| {
                        for slot in slots {
                            Trace::trace(slot, tracer);
                        }
                    });
                }
            }
        }

        let needed = self.properties.storage.len() + 1;
        if tracer.remaining_capacity() < needed {
            // SAFETY: Tail-call slow path reserves capacity and traces all fields.
            unsafe { trace_slow(self, tracer) };
            return;
        }

        // SAFETY: `tracer.remaining_capacity() >= storage.len() + 1`, so enqueuing `shape`
        // plus at most `storage.len()` objects fits without reallocating.
        unsafe {
            let mut cursor = tracer.unchecked_cursor();
            self.properties.shape.trace_unchecked(&mut cursor);
            self.properties.storage.trace_unchecked(&mut cursor);
            cursor.finish();
            Trace::trace(&self.data, tracer);
            if self.properties.indexed_properties.needs_trace()
                || self.properties.storage.has_private_elements()
            {
                self.trace_rare_fields(tracer);
            }
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        #[cold]
        #[inline(never)]
        unsafe fn trace_non_roots_rare(indexed: &IndexedProperties, private_key: Option<usize>) {
            if indexed.needs_trace() {
                // SAFETY: Forwarding trace_non_roots to indexed properties.
                unsafe { Trace::trace_non_roots(indexed) };
            }
            if let Some(key) = private_key {
                let _ = PRIVATE_ELEMENTS.try_with(|table| {
                    if let Some(cell) = table.borrow().get(&key) {
                        // SAFETY: Single-threaded GC trace; no concurrent mutation.
                        for slot in unsafe { &*cell.get() } {
                            // SAFETY: Forwarding trace_non_roots to private slot.
                            unsafe { Trace::trace_non_roots(slot) };
                        }
                    }
                });
            }
        }

        // SAFETY: Tracing non-roots of all GC-managed fields of `Object<T>`.
        unsafe {
            Trace::trace_non_roots(&self.properties.shape);
            Trace::trace_non_roots(&self.properties.storage);
            Trace::trace_non_roots(&self.data);
            let indexed_needs = if self.properties.storage.is_heap_owned() {
                self.properties.indexed_properties.is_non_dense_traced()
            } else {
                self.properties.indexed_properties.needs_trace()
            };
            if indexed_needs || self.properties.storage.has_private_elements() {
                let private_key = self
                    .properties
                    .storage
                    .has_private_elements()
                    .then(|| self.private_elements_key());
                trace_non_roots_rare(&self.properties.indexed_properties, private_key);
            }
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        #[cold]
        #[inline(never)]
        fn run_finalizer_rare(indexed: &IndexedProperties, private_key: Option<usize>) {
            if indexed.needs_trace() {
                Trace::run_finalizer(indexed);
            }
            if let Some(key) = private_key {
                let _ = PRIVATE_ELEMENTS.try_with(|table| {
                    if let Some(cell) = table.borrow().get(&key) {
                        // SAFETY: Single-threaded GC finalizer; no concurrent mutation.
                        for slot in unsafe { &*cell.get() } {
                            Trace::run_finalizer(slot);
                        }
                    }
                });
            }
        }

        Finalize::finalize(self);
        Trace::run_finalizer(&self.properties.shape);
        Trace::run_finalizer(&self.properties.storage);
        Trace::run_finalizer(&self.data);
        let indexed_needs = if self.properties.storage.is_heap_owned() {
            self.properties.indexed_properties.is_non_dense_traced()
        } else {
            self.properties.indexed_properties.needs_trace()
        };
        if indexed_needs || self.properties.storage.has_private_elements() {
            let private_key = self
                .properties
                .storage
                .has_private_elements()
                .then(|| self.private_elements_key());
            run_finalizer_rare(&self.properties.indexed_properties, private_key);
        }
    }
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl<T> Object<T> {
    pub(crate) const JIT_DATA_OFFSET: usize = std::mem::offset_of!(Self, data);
}

impl<T: Default> Default for Object<T> {
    fn default() -> Self {
        Self {
            properties: PropertyMap::default(),
            data: ObjectData::default(),
        }
    }
}

/// A private field of an object, or a brand.
///
/// A class with private methods or accessors gives each object that its constructor initialises
/// one brand, as the specification's `[[PrivateMethods]]` implies, instead of copies of the
/// methods. A brand has an undefined value.
#[derive(Debug, Trace, Finalize)]
// SAFETY: `PrivateSlot` does not implement `Drop`.
#[boa_gc(unsafe_no_drop)]
pub(crate) struct PrivateSlot {
    /// The key of the field, or the brand.
    #[unsafe_ignore_trace]
    pub(crate) key: usize,

    /// The value of the field.
    pub(crate) value: JsValue,
}

fn take_private_elements(key: usize) -> Option<Vec<PrivateSlot>> {
    bump_private_elements_epoch();
    invalidate_private_hot_cache(key);
    PRIVATE_ELEMENTS
        .try_with(|table| table.borrow_mut().remove(&key).map(UnsafeCell::into_inner))
        .ok()
        .flatten()
}

impl<T> Object<T> {
    /// Writes all fields of `Object<T>` directly into uninitialized memory at `dst` without
    /// staging an intermediate `Object<T>` or `PropertyMap` on the stack.
    ///
    /// # Safety
    ///
    /// `dst` must point to properly aligned, writable memory for `Object<T>`.
    #[inline]
    pub(super) unsafe fn write_in_place(
        dst: *mut Self,
        shape: Shape,
        mut storage: ObjectStorage,
        mut indexed_properties: IndexedProperties,
        extensible: bool,
        data: T,
    ) {
        storage.set_extensible(extensible);
        storage.adopt_into_gc_box();
        indexed_properties.adopt_into_gc_box();
        storage.set_clean_indexed_raw_class(indexed_properties.clean_arena_raw_class());
        // SAFETY: Caller guarantees `dst` is valid for writes of `Object<T>`.
        unsafe {
            let props = &raw mut (*dst).properties;
            (&raw mut (*props).indexed_properties).write(indexed_properties);
            (&raw mut (*props).shape).write(shape::ObjectShape::from_shape(shape));
            (&raw mut (*props).storage).write(storage);
            (&raw mut (*dst).data).write(ObjectData::new(data));
        }
    }
}

impl<T: ?Sized> Object<T> {
    #[inline]
    pub(super) fn private_elements_key(&self) -> usize {
        std::ptr::from_ref(self).cast::<()>() as usize
    }

    #[inline]
    pub(super) fn with_private_elements<R>(
        &self,
        f: impl FnOnce(&[PrivateSlot]) -> R,
    ) -> Option<R> {
        if !self.properties.storage.has_private_elements() {
            return None;
        }
        let key = self.private_elements_key();
        PRIVATE_ELEMENTS
            .try_with(|table| {
                table.borrow().get(&key).map(|cell| {
                    // SAFETY: Single-threaded TLS access; no concurrent mutation to this `Vec`.
                    f(unsafe { &*cell.get() })
                })
            })
            .ok()
            .flatten()
    }

    #[inline]
    pub(super) fn with_private_elements_mut<R>(
        &mut self,
        f: impl FnOnce(&mut Vec<PrivateSlot>) -> R,
    ) -> Option<R> {
        if !self.properties.storage.has_private_elements() {
            return None;
        }
        let key = self.private_elements_key();
        PRIVATE_ELEMENTS.with(|table| {
            table.borrow_mut().get_mut(&key).map(|cell| {
                let slots = cell.get_mut();
                let prev_ptr = slots.as_mut_ptr();
                let result = f(slots);
                if slots.as_mut_ptr() != prev_ptr {
                    bump_private_elements_epoch();
                }
                update_private_hot_cache(key, slots.as_mut_ptr(), slots.len());
                result
            })
        })
    }

    #[inline]
    pub(super) fn with_private_elements_or_insert<R>(
        &mut self,
        f: impl FnOnce(&mut Vec<PrivateSlot>) -> R,
    ) -> R {
        let key = self.private_elements_key();
        self.properties.storage.set_has_private_elements(true);
        PRIVATE_ELEMENTS.with(|table| {
            let mut map = table.borrow_mut();
            let slots = map
                .entry(key)
                .or_insert_with(|| UnsafeCell::new(Vec::with_capacity(4)))
                .get_mut();
            let prev_ptr = slots.as_mut_ptr();
            let result = f(slots);
            if slots.as_mut_ptr() != prev_ptr {
                bump_private_elements_epoch();
            }
            update_private_hot_cache(key, slots.as_mut_ptr(), slots.len());
            result
        })
    }

    /// Removes and drops any side-table private elements attached to this object.
    /// Traces rare indexed properties (`DenseElement`, sparse maps) and side-table private elements.
    ///
    /// # Safety
    ///
    /// Must only be called during GC tracing.
    #[inline]
    pub(super) unsafe fn trace_rare_fields(&self, tracer: &mut boa_gc::Tracer) {
        #[cold]
        #[inline(never)]
        unsafe fn trace_rare(
            indexed: &IndexedProperties,
            private_key: Option<usize>,
            tracer: &mut boa_gc::Tracer,
        ) {
            if indexed.needs_trace() {
                // SAFETY: Forwarding trace to indexed properties.
                unsafe { Trace::trace(indexed, tracer) };
            }
            if let Some(key) = private_key {
                let _ = PRIVATE_ELEMENTS.try_with(|table| {
                    if let Some(cell) = table.borrow().get(&key) {
                        // SAFETY: Single-threaded GC trace; no concurrent mutation.
                        for slot in unsafe { &*cell.get() } {
                            // SAFETY: Forwarding trace to private slot.
                            unsafe { Trace::trace(slot, tracer) };
                        }
                    }
                });
            }
        }

        let private_key = self
            .properties
            .storage
            .has_private_elements()
            .then(|| self.private_elements_key());
        // SAFETY: Forwarded from caller's GC tracing contract.
        unsafe { trace_rare(&self.properties.indexed_properties, private_key, tracer) };
    }

    #[inline]
    pub(super) fn drop_private_elements_if_any(&mut self) {
        #[cold]
        #[inline(never)]
        fn drop_slow(key: usize) {
            drop(take_private_elements(key));
        }

        if self.properties.storage.has_private_elements() {
            self.properties.storage.set_has_private_elements(false);
            drop_slow(self.private_elements_key());
        }
    }

    /// Drops all non-GC-object resources owned by this object during GC sweep
    /// (`!boa_gc::finalizer_safe()`).
    ///
    /// # Safety
    ///
    /// Must be called at most once, only when `!boa_gc::finalizer_safe()`, and `self`
    /// must not be used or dropped afterwards.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(super) unsafe fn drop_in_sweep(&mut self) {
        #[cold]
        #[inline(never)]
        fn drop_private_elements(key: usize) {
            drop(take_private_elements(key));
        }

        let private_key = self
            .properties
            .storage
            .has_private_elements()
            .then(|| self.private_elements_key());
        // `self.properties.shape` holds only a `Gc<...>` whose `Drop` is a no-op during sweep.
        // SAFETY: Forwarded to caller's contract.
        unsafe {
            std::ptr::drop_in_place(&raw mut self.properties.indexed_properties);
            self.properties.storage.drop_in_sweep();
        }
        if let Some(key) = private_key {
            drop_private_elements(key);
        }
        // SAFETY: `self.data` is dropped once; for ZSTs such as `OrdinaryObject` and `Array`,
        // this compiles away completely.
        unsafe { std::ptr::drop_in_place(&raw mut self.data) };
    }

    /// Finalizes GC references and drops non-GC resources owned by this object in a single pass
    /// during fused non-resurrecting GC sweep (`!boa_gc::finalizer_safe()`).
    ///
    /// # Safety
    ///
    /// Must be called at most once, only when `!boa_gc::finalizer_safe()`, and `self`
    /// must not be used or dropped afterwards.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(super) unsafe fn finalize_and_drop_in_sweep(&mut self, cascade: &boa_gc::CascadeSink)
    where
        T: Trace,
    {
        #[cold]
        #[inline(never)]
        unsafe fn finalize_and_drop_after_slots<T: Trace + ?Sized>(
            this: &mut Object<T>,
            deferred_inline_state: usize,
            cascade: &boa_gc::CascadeSink,
        ) {
            // SAFETY: All storage slots are already finalized/dropped; finish releasing the
            // storage block, `data`, `indexed`, and `private_elements`.
            unsafe {
                let private_key = this
                    .properties
                    .storage
                    .has_private_elements()
                    .then(|| this.private_elements_key());
                this.properties
                    .storage
                    .finish_deallocate_slow(deferred_inline_state);
                this.data.finalize_and_drop_in_sweep_in_place(cascade);
                if !this.properties.indexed_properties.is_empty_dense_i32() || private_key.is_some()
                {
                    let clean_class = this.properties.storage.clean_indexed_raw_class();
                    if clean_class != 0 && private_key.is_none() {
                        let _ = this
                            .properties
                            .indexed_properties
                            .deallocate_clean_raw_in_sweep(clean_class);
                    } else {
                        finalize_and_drop_rare(
                            &mut this.properties.indexed_properties,
                            private_key,
                            cascade,
                        );
                    }
                }
            }
        }

        #[cold]
        #[inline(never)]
        unsafe fn finalize_and_drop_rare(
            indexed: &mut IndexedProperties,
            private_key: Option<usize>,
            cascade: &boa_gc::CascadeSink,
        ) {
            // SAFETY: Caller guarantees `indexed` will not be dropped again.
            unsafe {
                if let Some(vec) = indexed.as_dense_i32_mut() {
                    std::ptr::drop_in_place(vec);
                } else {
                    indexed.finalize_and_drop_in_sweep_non_empty(cascade);
                }
            }
            if let Some(key) = private_key
                && let Some(slots) = take_private_elements(key)
            {
                for slot in &slots {
                    Trace::run_finalizer(slot);
                }
                drop(slots);
            }
        }

        // `self.properties.shape` holds an uncounted `SharedShape` (no-op) or counted `UniqueShape`.
        self.properties.shape.finalize_in_sweep(cascade);
        debug_assert!(self.properties.storage.is_heap_owned());
        if self.properties.storage.has_non_gc_owned() {
            // SAFETY: Heap-owned `ObjectStorage` holds uncounted `JsObject` edges; only
            // non-GC-owned (`JsString`, `JsSymbol`, `JsBigInt`) slots need dropping.
            unsafe { self.properties.storage.drop_non_gc_owned_slots_in_sweep() };
        }
        let private_key = self
            .properties
            .storage
            .has_private_elements()
            .then(|| self.private_elements_key());
        // SAFETY: All storage slots are finalized; try leaf-releasing empty or non-deferred inline storage.
        if let Err(deferred_state) = unsafe { self.properties.storage.try_deallocate_fast() } {
            // SAFETY: Tail-call continuation finishes releasing storage + rest of object.
            unsafe { finalize_and_drop_after_slots(self, deferred_state, cascade) };
            return;
        }
        // SAFETY: `self.data` is finalized and dropped once; for ZSTs such as `OrdinaryObject`
        // and `Array`, both compile away completely.
        unsafe {
            self.data.finalize_and_drop_in_sweep_in_place(cascade);
        }
        if !self.properties.indexed_properties.is_empty_dense_i32() || private_key.is_some() {
            let clean_class = self.properties.storage.clean_indexed_raw_class();
            if clean_class != 0 && private_key.is_none() {
                // SAFETY: Zero-dereference sweep for clean arena-backed `DenseElementVec` / `DenseI32Vec`.
                let _ = unsafe {
                    self.properties
                        .indexed_properties
                        .deallocate_clean_raw_in_sweep(clean_class)
                };
                return;
            }
            // SAFETY: Forwarded to caller's contract.
            unsafe {
                finalize_and_drop_rare(
                    &mut self.properties.indexed_properties,
                    private_key,
                    cascade,
                );
            }
        }
    }

    /// Finalizes GC references and drops non-GC resources for an extended arena `GcBox` whose own
    /// trailing payload sits at `own_payload`, returning what remains of the slot.
    ///
    /// When this object still directly owns `own_payload`, it skips touching the trailing owner
    /// header word and returns [`boa_gc::DropStorage::Release`] directly.
    ///
    /// # Safety
    ///
    /// Must be called at most once, only when `!boa_gc::finalizer_safe()`, `own_payload` must
    /// be the enclosing extended `GcBox`'s trailing payload address, and `self` must not be used
    /// or dropped afterwards.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(super) unsafe fn finalize_and_drop_extended_in_sweep(
        &mut self,
        own_payload: std::ptr::NonNull<u8>,
        cascade: &boa_gc::CascadeSink,
    ) -> boa_gc::DropStorage
    where
        T: Trace,
    {
        #[inline(never)]
        unsafe fn finalize_and_drop_rare(
            indexed: &mut IndexedProperties,
            private_key: Option<usize>,
            cascade: &boa_gc::CascadeSink,
        ) -> boa_gc::DropStorage {
            // SAFETY: Caller guarantees `indexed` will not be dropped again.
            unsafe {
                if let Some(vec) = indexed.as_dense_i32_mut() {
                    std::ptr::drop_in_place(vec);
                } else {
                    indexed.finalize_and_drop_in_sweep_non_empty(cascade);
                }
            }
            if let Some(key) = private_key
                && let Some(slots) = take_private_elements(key)
            {
                for slot in &slots {
                    Trace::run_finalizer(slot);
                }
                drop(slots);
            }
            boa_gc::DropStorage::Release
        }

        #[cold]
        #[inline(never)]
        unsafe fn finalize_and_drop_non_own<T: Trace + ?Sized>(
            this: &mut Object<T>,
            own_payload: std::ptr::NonNull<u8>,
            cascade: &boa_gc::CascadeSink,
        ) -> boa_gc::DropStorage {
            // SAFETY: All storage slots are finalized and storage is not `own_payload`; release
            // storage, finalize/drop `data`, handle `indexed`/`private_elements`, and release
            // the enclosing box head.
            unsafe {
                let private_key = this
                    .properties
                    .storage
                    .has_private_elements()
                    .then(|| this.private_elements_key());
                if let Err(deferred_state) = this.properties.storage.try_deallocate_fast() {
                    this.properties
                        .storage
                        .finish_deallocate_slow(deferred_state);
                }
                this.data.finalize_and_drop_in_sweep_in_place(cascade);
                if !this.properties.indexed_properties.is_empty_dense_i32() || private_key.is_some()
                {
                    let clean_class = this.properties.storage.clean_indexed_raw_class();
                    if clean_class != 0 && private_key.is_none() {
                        let _ = this
                            .properties
                            .indexed_properties
                            .deallocate_clean_raw_in_sweep(clean_class);
                    } else {
                        let _ = finalize_and_drop_rare(
                            &mut this.properties.indexed_properties,
                            private_key,
                            cascade,
                        );
                    }
                }
                boa_gc::release_dropped_head_from_payload(own_payload)
            }
        }

        // `self.properties.shape` holds an uncounted `SharedShape` (no-op) or counted `UniqueShape`.
        self.properties.shape.finalize_in_sweep(cascade);
        debug_assert!(self.properties.storage.is_heap_owned());
        if self.properties.storage.has_non_gc_owned() {
            // SAFETY: Heap-owned `ObjectStorage` holds uncounted `JsObject` edges; only
            // non-GC-owned (`JsString`, `JsSymbol`, `JsBigInt`) slots need dropping.
            unsafe { self.properties.storage.drop_non_gc_owned_slots_in_sweep() };
        }
        if !self.properties.storage.is_own_inline(own_payload) {
            debug_assert!(!self.properties.shape.has_inline_storage());
            // SAFETY: Storage grew or was swapped away from `own_payload`; release it normally
            // and inspect the trailing owner word in the cold tail-call helper.
            return unsafe { finalize_and_drop_non_own(self, own_payload, cascade) };
        }
        let private_key = self
            .properties
            .storage
            .has_private_elements()
            .then(|| self.private_elements_key());
        // SAFETY: `self.data` is finalized and dropped once; for ZSTs such as `OrdinaryObject`
        // and `Array`, both compile away completely.
        unsafe {
            self.data.finalize_and_drop_in_sweep_in_place(cascade);
        }
        if !self.properties.indexed_properties.is_empty_dense_i32() || private_key.is_some() {
            let clean_class = self.properties.storage.clean_indexed_raw_class();
            if clean_class != 0 && private_key.is_none() {
                // SAFETY: Tail-call zero-dereference sweep for clean arena-backed
                // `DenseElementVec` / `DenseI32Vec`.
                return unsafe {
                    self.properties
                        .indexed_properties
                        .deallocate_clean_raw_in_sweep(clean_class)
                };
            }
            if private_key.is_none()
                && unsafe {
                    self.properties
                        .indexed_properties
                        .try_drop_i32_in_sweep_fast()
                }
            {
                return boa_gc::DropStorage::Release;
            }
            // SAFETY: Tail-call continuation handles rare fields and returns `Release`.
            return unsafe {
                finalize_and_drop_rare(
                    &mut self.properties.indexed_properties,
                    private_key,
                    cascade,
                )
            };
        }
        boa_gc::DropStorage::Release
    }

    /// Returns the shape of the object.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        self.properties.shape.as_shape()
    }

    /// Returns the data of the object.
    #[inline]
    #[must_use]
    pub fn data(&self) -> &T {
        self.data.as_ref()
    }

    /// Returns the data of the object.
    #[inline]
    #[must_use]
    pub fn data_mut(&mut self) -> &mut T {
        self.data.as_mut()
    }

    /// Gets the prototype instance of this object.
    #[inline]
    #[must_use]
    pub fn prototype(&self) -> JsPrototype {
        self.properties.shape.prototype()
    }

    /// Returns whether this object is extensible (`[[Extensible]]`).
    #[inline]
    #[must_use]
    pub(crate) const fn extensible(&self) -> bool {
        self.properties.storage.extensible()
    }

    /// Updates the object's `[[Extensible]]` internal slot.
    #[inline]
    pub(crate) const fn set_extensible(&mut self, extensible: bool) {
        self.properties.storage.set_extensible(extensible);
    }

    /// Sets the prototype instance of the object.
    ///
    /// [More information][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-invariants-of-the-essential-internal-methods
    #[track_caller]
    pub fn set_prototype<O: Into<JsPrototype>>(&mut self, prototype: O) -> bool {
        let prototype = prototype.into();
        if self.extensible() {
            let next_shape = self.properties.shape.change_prototype_transition(prototype);
            self.properties.set_shape(next_shape);
            true
        } else {
            // If target is non-extensible, [[SetPrototypeOf]] must return false
            // unless V is the SameValue as the target's observed [[GetPrototypeOf]] value.
            self.prototype() == prototype
        }
    }

    /// Returns the properties of the object.
    #[inline]
    #[must_use]
    pub const fn properties(&self) -> &PropertyMap {
        &self.properties
    }

    #[inline]
    pub(crate) fn properties_mut(&mut self) -> &mut PropertyMap {
        &mut self.properties
    }

    /// Inserts a field in the object `properties` without checking if it's writable.
    ///
    /// If a field was already in the object with the same name, then `true` is returned
    /// otherwise, `false` is returned.
    pub(crate) fn insert<K, P>(&mut self, key: K, property: P) -> bool
    where
        K: Into<PropertyKey>,
        P: Into<PropertyDescriptor>,
    {
        self.properties.insert(&key.into(), property.into())
    }

    /// Helper function for property removal without checking if it's configurable.
    ///
    /// Returns `true` if the property was removed, `false` otherwise.
    #[inline]
    pub(crate) fn remove(&mut self, key: &PropertyKey) -> bool {
        self.properties.remove(key)
    }
}

/// The functions binding.
///
/// Specifies what is the name of the function object (`name` property),
/// and the binding name of the function object which can be different
/// from the function name.
///
/// The only way to construct this is with the `From` trait.
///
/// There are two implementations:
///  - From a single type `T` which implements `Into<FunctionBinding>` which sets the binding
///    name and the function name to the same value.
///  - From a tuple `(B: Into<PropertyKey>, N: Into<JsString>)`, where the `B` is the binding name
///    and the `N` is the function name.
#[derive(Debug, Clone)]
pub struct FunctionBinding {
    pub(crate) binding: PropertyKey,
    pub(crate) name: JsString,
}

impl From<JsString> for FunctionBinding {
    #[inline]
    fn from(name: JsString) -> Self {
        Self {
            binding: name.clone().into(),
            name,
        }
    }
}

impl From<JsSymbol> for FunctionBinding {
    #[inline]
    fn from(binding: JsSymbol) -> Self {
        Self {
            name: binding.fn_name(),
            binding: binding.into(),
        }
    }
}

impl<B, N> From<(B, N)> for FunctionBinding
where
    B: Into<PropertyKey>,
    N: Into<JsString>,
{
    fn from((binding, name): (B, N)) -> Self {
        Self {
            binding: binding.into(),
            name: name.into(),
        }
    }
}

/// Builder for creating native function objects
#[derive(Debug)]
pub struct FunctionObjectBuilder<'realm> {
    realm: &'realm Realm,
    function: NativeFunction,
    constructor: Option<ConstructorKind>,
    name: JsString,
    length: usize,
}

impl<'realm> FunctionObjectBuilder<'realm> {
    /// Create a new `FunctionBuilder` for creating a native function.
    #[inline]
    #[must_use]
    pub fn new(realm: &'realm Realm, function: NativeFunction) -> Self {
        Self {
            realm,
            function,
            constructor: None,
            name: js_string!(),
            length: 0,
        }
    }

    /// Specify the name property of object function object.
    ///
    /// The default is `""` (empty string).
    #[must_use]
    pub fn name<N>(mut self, name: N) -> Self
    where
        N: Into<JsString>,
    {
        self.name = name.into();
        self
    }

    /// Specify the length property of object function object.
    ///
    /// How many arguments this function takes.
    ///
    /// The default is `0`.
    #[inline]
    #[must_use]
    pub const fn length(mut self, length: usize) -> Self {
        self.length = length;
        self
    }

    /// Specify whether the object function object can be called with `new` keyword.
    ///
    /// The default is `false`.
    #[must_use]
    pub fn constructor(mut self, yes: bool) -> Self {
        self.constructor = yes.then_some(ConstructorKind::Base);
        self
    }

    /// Build the function object.
    #[must_use]
    pub fn build(self) -> JsFunction {
        let object = self.realm.intrinsics().templates().function().create(
            NativeFunctionObject {
                f: self.function,
                name: self.name.clone(),
                constructor: self.constructor,
                realm: Some(self.realm.clone()),
            },
            [self.length.into(), self.name.into()],
        );

        JsFunction::from_object_unchecked(object)
    }
}

/// Builder for creating objects with properties.
///
/// # Examples
///
/// ```
/// # use boa_engine::{
/// #     Context,
/// #     JsValue,
/// #     NativeFunction,
/// #     object::ObjectInitializer,
/// #     property::Attribute,
/// #     js_string,
/// # };
/// let mut context = Context::default();
/// let object = ObjectInitializer::new(&mut context)
///     .property(js_string!("hello"), js_string!("world"), Attribute::all())
///     .property(1, 1, Attribute::all())
///     .function(
///         NativeFunction::from_fn_ptr(|_, _, _| Ok(JsValue::undefined())),
///         js_string!("func"),
///         0,
///     )
///     .build();
/// ```
///
/// The equivalent in JavaScript would be:
/// ```text
/// let object = {
///     hello: "world",
///     "1": 1,
///     func: function() {}
/// }
/// ```
#[derive(Debug)]
pub struct ObjectInitializer<'ctx> {
    context: &'ctx mut Context,
    object: JsObject,
}

impl<'ctx> ObjectInitializer<'ctx> {
    /// Create a new `ObjectBuilder`.
    #[inline]
    pub fn new(context: &'ctx mut Context) -> Self {
        let object = JsObject::with_object_proto(context.intrinsics());
        Self { context, object }
    }

    /// Create a new `ObjectBuilder` with custom [`NativeObject`] data.
    pub fn with_native_data<T: NativeObject>(data: T, context: &'ctx mut Context) -> Self {
        let object = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            context.intrinsics().constructors().object().prototype(),
            data,
        )
        .upcast();
        Self { context, object }
    }

    /// Create a new `ObjectBuilder` with custom [`NativeObject`] data and custom prototype.
    pub fn with_native_data_and_proto<T: NativeObject>(
        data: T,
        proto: JsObject,
        context: &'ctx mut Context,
    ) -> Self {
        let object =
            JsObject::from_proto_and_data_with_shared_shape(context.root_shape(), proto, data)
                .upcast();
        Self { context, object }
    }

    /// Add a function to the object.
    pub fn function<B>(&mut self, function: NativeFunction, binding: B, length: usize) -> &mut Self
    where
        B: Into<FunctionBinding>,
    {
        let binding = binding.into();
        let function = FunctionObjectBuilder::new(self.context.realm(), function)
            .name(binding.name)
            .length(length)
            .constructor(false)
            .build();

        self.object.borrow_mut().insert(
            binding.binding,
            PropertyDescriptor::builder()
                .value(function)
                .writable(true)
                .enumerable(false)
                .configurable(true),
        );
        self
    }

    /// Add a property to the object.
    pub fn property<K, V>(&mut self, key: K, value: V, attribute: Attribute) -> &mut Self
    where
        K: Into<PropertyKey>,
        V: Into<JsValue>,
    {
        let property = PropertyDescriptor::builder()
            .value(value)
            .writable(attribute.writable())
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.object.borrow_mut().insert(key, property);
        self
    }

    /// Add new accessor property to the object.
    ///
    /// # Panics
    ///
    /// If both getter or setter are [`None`].
    pub fn accessor<K>(
        &mut self,
        key: K,
        get: Option<JsFunction>,
        set: Option<JsFunction>,
        attribute: Attribute,
    ) -> &mut Self
    where
        K: Into<PropertyKey>,
    {
        // Accessors should have at least one function.
        assert!(set.is_some() || get.is_some());

        let property = PropertyDescriptor::builder()
            .maybe_get(get)
            .maybe_set(set)
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.object.borrow_mut().insert(key, property);
        self
    }

    /// Build the object.
    #[inline]
    pub fn build(&mut self) -> JsObject {
        self.object.clone()
    }

    /// Gets the context used to create the object.
    #[inline]
    pub fn context(&mut self) -> &mut Context {
        self.context
    }
}

/// Builder for creating constructors objects, like `Array`.
#[derive(Debug)]
pub struct ConstructorBuilder<'ctx> {
    context: &'ctx mut Context,
    function: NativeFunction,
    constructor_object: Object<OrdinaryObject>,
    has_prototype_property: bool,
    prototype: Object<OrdinaryObject>,
    name: JsString,
    length: usize,
    callable: bool,
    kind: Option<ConstructorKind>,
    inherit: Option<JsPrototype>,
    custom_prototype: Option<JsPrototype>,
}

impl<'ctx> ConstructorBuilder<'ctx> {
    /// Create a new `ConstructorBuilder`.
    #[inline]
    pub fn new(context: &'ctx mut Context, function: NativeFunction) -> ConstructorBuilder<'ctx> {
        Self {
            context,
            function,
            constructor_object: Object {
                data: ObjectData::new(OrdinaryObject),
                properties: PropertyMap::default(),
            },
            prototype: Object {
                data: ObjectData::new(OrdinaryObject),
                properties: PropertyMap::default(),
            },
            length: 0,
            name: js_string!(),
            callable: true,
            kind: Some(ConstructorKind::Base),
            inherit: None,
            custom_prototype: None,
            has_prototype_property: true,
        }
    }

    /// Add new method to the constructors prototype.
    pub fn method<B>(&mut self, function: NativeFunction, binding: B, length: usize) -> &mut Self
    where
        B: Into<FunctionBinding>,
    {
        let binding = binding.into();
        let function = FunctionObjectBuilder::new(self.context.realm(), function)
            .name(binding.name)
            .length(length)
            .constructor(false)
            .build();

        self.prototype.insert(
            binding.binding,
            PropertyDescriptor::builder()
                .value(function)
                .writable(true)
                .enumerable(false)
                .configurable(true),
        );
        self
    }

    /// Add new static method to the constructors object itself.
    pub fn static_method<B>(
        &mut self,
        function: NativeFunction,
        binding: B,
        length: usize,
    ) -> &mut Self
    where
        B: Into<FunctionBinding>,
    {
        let binding = binding.into();
        let function = FunctionObjectBuilder::new(self.context.realm(), function)
            .name(binding.name)
            .length(length)
            .constructor(false)
            .build();

        self.constructor_object.insert(
            binding.binding,
            PropertyDescriptor::builder()
                .value(function)
                .writable(true)
                .enumerable(false)
                .configurable(true),
        );
        self
    }

    /// Add new data property to the constructor's prototype.
    pub fn property<K, V>(&mut self, key: K, value: V, attribute: Attribute) -> &mut Self
    where
        K: Into<PropertyKey>,
        V: Into<JsValue>,
    {
        let property = PropertyDescriptor::builder()
            .value(value)
            .writable(attribute.writable())
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.prototype.insert(key, property);
        self
    }

    /// Add new static data property to the constructor object itself.
    pub fn static_property<K, V>(&mut self, key: K, value: V, attribute: Attribute) -> &mut Self
    where
        K: Into<PropertyKey>,
        V: Into<JsValue>,
    {
        let property = PropertyDescriptor::builder()
            .value(value)
            .writable(attribute.writable())
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.constructor_object.insert(key, property);
        self
    }

    /// Add new accessor property to the constructor's prototype.
    pub fn accessor<K>(
        &mut self,
        key: K,
        get: Option<JsFunction>,
        set: Option<JsFunction>,
        attribute: Attribute,
    ) -> &mut Self
    where
        K: Into<PropertyKey>,
    {
        let property = PropertyDescriptor::builder()
            .maybe_get(get)
            .maybe_set(set)
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.prototype.insert(key, property);
        self
    }

    /// Add new static accessor property to the constructor object itself.
    pub fn static_accessor<K>(
        &mut self,
        key: K,
        get: Option<JsFunction>,
        set: Option<JsFunction>,
        attribute: Attribute,
    ) -> &mut Self
    where
        K: Into<PropertyKey>,
    {
        let property = PropertyDescriptor::builder()
            .maybe_get(get)
            .maybe_set(set)
            .enumerable(attribute.enumerable())
            .configurable(attribute.configurable());
        self.constructor_object.insert(key, property);
        self
    }

    /// Add new property to the constructor's prototype.
    pub fn property_descriptor<K, P>(&mut self, key: K, property: P) -> &mut Self
    where
        K: Into<PropertyKey>,
        P: Into<PropertyDescriptor>,
    {
        let property = property.into();
        self.prototype.insert(key, property);
        self
    }

    /// Add new static property to the constructor object itself.
    pub fn static_property_descriptor<K, P>(&mut self, key: K, property: P) -> &mut Self
    where
        K: Into<PropertyKey>,
        P: Into<PropertyDescriptor>,
    {
        let property = property.into();
        self.constructor_object.insert(key, property);
        self
    }

    /// Specify how many arguments the constructor function takes.
    ///
    /// Default is `0`.
    #[inline]
    pub fn length(&mut self, length: usize) -> &mut Self {
        self.length = length;
        self
    }

    /// Specify the name of the constructor function.
    ///
    /// Default is `"[object]"`
    pub fn name<N>(&mut self, name: N) -> &mut Self
    where
        N: AsRef<str>,
    {
        self.name = name.as_ref().into();
        self
    }

    /// Specify whether the constructor function can be called.
    ///
    /// Default is `true`
    #[inline]
    pub fn callable(&mut self, callable: bool) -> &mut Self {
        self.callable = callable;
        self
    }

    /// Specify whether the constructor function can be called with `new` keyword.
    ///
    /// Default is `true`
    #[inline]
    pub fn constructor(&mut self, constructor: bool) -> &mut Self {
        self.kind = constructor.then_some(ConstructorKind::Base);
        self
    }

    /// Specify the parent prototype which objects created by this constructor
    /// inherit from.
    ///
    /// Default is `Object.prototype`
    pub fn inherit<O: Into<JsPrototype>>(&mut self, prototype: O) -> &mut Self {
        self.inherit = Some(prototype.into());
        self
    }

    /// Specify the `[[Prototype]]` internal field of this constructor.
    ///
    /// Default is `Function.prototype`
    pub fn custom_prototype<O: Into<JsPrototype>>(&mut self, prototype: O) -> &mut Self {
        self.custom_prototype = Some(prototype.into());
        self
    }

    /// Specify whether the constructor function has a 'prototype' property.
    ///
    /// Default is `true`
    #[inline]
    pub fn has_prototype_property(&mut self, has_prototype_property: bool) -> &mut Self {
        self.has_prototype_property = has_prototype_property;
        self
    }

    /// Return the current context.
    #[inline]
    pub fn context(&mut self) -> &mut Context {
        self.context
    }

    /// Build the constructor function object.
    #[must_use]
    pub fn build(mut self) -> StandardConstructor {
        let length = PropertyDescriptor::builder()
            .value(self.length)
            .writable(false)
            .enumerable(false)
            .configurable(true);
        let name = PropertyDescriptor::builder()
            .value(self.name.clone())
            .writable(false)
            .enumerable(false)
            .configurable(true);

        let prototype = {
            if let Some(proto) = self.inherit.take() {
                self.prototype.set_prototype(proto);
            } else {
                self.prototype.set_prototype(
                    self.context
                        .intrinsics()
                        .constructors()
                        .object()
                        .prototype(),
                );
            }

            JsObject::from_object_and_vtable(self.prototype, &ORDINARY_INTERNAL_METHODS)
        };

        let constructor = {
            let data = NativeFunctionObject {
                f: self.function,
                name: self.name.clone(),
                constructor: self.kind,
                realm: Some(self.context.realm().clone()),
            };
            let internal_methods = data.internal_methods();
            let mut constructor = Object {
                properties: self.constructor_object.properties,
                data: ObjectData::new(data),
            };

            constructor.insert(StaticJsStrings::LENGTH, length);
            constructor.insert(js_string!("name"), name);

            if let Some(proto) = self.custom_prototype.take() {
                constructor.set_prototype(proto);
            } else {
                constructor.set_prototype(
                    self.context
                        .intrinsics()
                        .constructors()
                        .function()
                        .prototype(),
                );
            }

            if self.has_prototype_property {
                constructor.insert(
                    PROTOTYPE,
                    PropertyDescriptor::builder()
                        .value(prototype.clone())
                        .writable(false)
                        .enumerable(false)
                        .configurable(false),
                );
            }

            JsObject::from_object_and_vtable(constructor, internal_methods)
        };

        {
            let mut prototype = prototype.borrow_mut();
            prototype.insert(
                CONSTRUCTOR,
                PropertyDescriptor::builder()
                    .value(constructor.clone())
                    .writable(true)
                    .enumerable(false)
                    .configurable(true),
            );
        }

        StandardConstructor::new(JsFunction::from_object_unchecked(constructor), prototype)
    }
}
