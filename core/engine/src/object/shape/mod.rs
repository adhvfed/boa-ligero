//! Implements object shapes.

pub(crate) mod chain;
pub(crate) mod property_table;
mod root_shape;
pub(crate) mod shared_shape;
pub(crate) mod slot;
pub(crate) mod unique_shape;

pub use root_shape::RootShape;
pub use shared_shape::SharedShape;
pub(crate) use unique_shape::UniqueShape;

use std::{fmt::Debug, mem::ManuallyDrop, ptr::NonNull};

use boa_gc::{Finalize, Trace};

use crate::property::PropertyKey;

use self::{
    shared_shape::{TransitionKey, WeakSharedShape},
    slot::{Slot, SlotAttributes},
    unique_shape::WeakUniqueShape,
};

use super::{IntegrityLevel, JsPrototype};

/// A shape's borrowed named properties in creation order.
pub(crate) struct NamedSlots<'a> {
    slots: &'a [(PropertyKey, Slot)],
    overrides: &'a [SlotAttributes],
}

impl<'a> NamedSlots<'a> {
    fn new(slots: &'a [(PropertyKey, Slot)], overrides: &'a [SlotAttributes]) -> Self {
        Self { slots, overrides }
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = (&PropertyKey, Slot)> {
        self.slots.iter().enumerate().map(|(index, (key, slot))| {
            let mut slot = *slot;
            if let Some(attributes) = self.overrides.get(index) {
                slot.attributes = *attributes;
            }
            (key, slot)
        })
    }
}

/// Action to be performed after a property attribute change
//
// Example: of { get/set x() { ... }, y: ... } into { x: ..., y: ... }
//
//                 0       1       2
//    Storage: | get x | set x |   y   |
//
// We delete at position of x which is index 0 (it spans two elements) + 1:
//
//                 0      1
//    Storage: |   x  |   y   |
pub(crate) enum ChangeTransitionAction {
    /// Do nothing to storage.
    Nothing,

    /// Remove element at (index + 1) from storage.
    Remove,

    /// Insert element at (index + 1) into storage.
    Insert,
}

/// The result of a change property attribute transition.
pub(crate) struct ChangeTransition<T> {
    /// The shape after transition.
    pub(crate) shape: T,

    /// The needed action to be performed after transition to the object storage.
    pub(crate) action: ChangeTransitionAction,
}

/// The internal representation of [`Shape`]: a single tagged pointer.
///
/// Both [`SharedShape`] and [`UniqueShape`] are `#[repr(transparent)]` wrappers around
/// `Gc<...>` (an 8-byte-aligned `NonNull<GcBox<_>>`):
/// - Bit 0 (`UNIQUE_TAG_BIT`): `0` for [`SharedShape`], `1` for [`UniqueShape`].
/// - Bit 1 (`INLINE_STORAGE_BIT`): `1` only while stored inside a [`PropertyMap`] whose
///   `storage` is inline at exact offset `JsObject::JIT_PAYLOAD_OFFSET` from the enclosing
///   `GcBox` header; always `0` on standalone [`Shape`] values (and stripped on [`Clone`]).
#[repr(transparent)]
struct Inner(NonNull<u8>);

const _: () = {
    assert!(size_of::<SharedShape>() == size_of::<NonNull<u8>>());
    assert!(align_of::<SharedShape>() == align_of::<NonNull<u8>>());
    assert!(size_of::<UniqueShape>() == size_of::<NonNull<u8>>());
    assert!(align_of::<UniqueShape>() == align_of::<NonNull<u8>>());
    assert!(size_of::<boa_gc::GcErased>() == size_of::<NonNull<u8>>());
    assert!(align_of::<boa_gc::GcErased>() == align_of::<NonNull<u8>>());
};

impl Inner {
    const UNIQUE_TAG_BIT: usize = 0b01;
    const INLINE_STORAGE_BIT: usize = 0b10;
    const TAG_MASK: usize = Self::UNIQUE_TAG_BIT | Self::INLINE_STORAGE_BIT;

    #[inline]
    fn from_shared(shape: SharedShape) -> Self {
        // SAFETY: `SharedShape` is a `#[repr(transparent)]` `Gc<...>` backed by a `NonNull`
        // aligned to at least 8 bytes, so bits 0..=1 are always 0.
        let ptr: NonNull<u8> = unsafe { std::mem::transmute(shape) };
        debug_assert_eq!(ptr.addr().get() & Self::TAG_MASK, 0);
        Self(ptr)
    }

    #[inline]
    fn from_unique(shape: UniqueShape) -> Self {
        // SAFETY: `UniqueShape` is a `#[repr(transparent)]` `Gc<...>` backed by a `NonNull`
        // aligned to at least 8 bytes, so bits 0..=1 are always 0 before tagging.
        let ptr: NonNull<u8> = unsafe { std::mem::transmute(shape) };
        debug_assert_eq!(ptr.addr().get() & Self::TAG_MASK, 0);
        // SAFETY: Setting bit 0 on a non-null pointer keeps it non-null and preserves provenance.
        let tagged =
            unsafe { NonNull::new_unchecked(ptr.as_ptr().map_addr(|a| a | Self::UNIQUE_TAG_BIT)) };
        Self(tagged)
    }

    #[inline]
    fn is_shared(&self) -> bool {
        (self.0.addr().get() & Self::UNIQUE_TAG_BIT) == 0
    }

    #[inline]
    fn is_unique(&self) -> bool {
        (self.0.addr().get() & Self::UNIQUE_TAG_BIT) != 0
    }

    #[inline]
    fn has_inline_storage(&self) -> bool {
        (self.0.addr().get() & Self::INLINE_STORAGE_BIT) != 0
    }

    #[inline]
    fn set_inline_storage(&mut self, inline: bool) {
        let ptr = self.0.as_ptr().map_addr(|a| {
            if inline {
                a | Self::INLINE_STORAGE_BIT
            } else {
                a & !Self::INLINE_STORAGE_BIT
            }
        });
        // SAFETY: Setting or clearing bit 1 on an 8-byte-aligned non-null pointer preserves
        // non-nullness and provenance.
        self.0 = unsafe { NonNull::new_unchecked(ptr) };
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    fn raw_bits(&self) -> usize {
        self.0.addr().get()
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn untagged_ptr(&self) -> NonNull<u8> {
        // SAFETY: Clearing bits 0..=1 restores the original non-null `GcBox` pointer with provenance.
        unsafe { NonNull::new_unchecked(self.0.as_ptr().map_addr(|a| a & !Self::TAG_MASK)) }
    }

    #[inline]
    fn with_shared<R>(&self, f: impl FnOnce(&SharedShape) -> R) -> Option<R> {
        if self.is_shared() {
            // SAFETY: Bit 0 == 0 guarantees `untagged_ptr()` is a live `SharedShape`.
            // `ManuallyDrop` borrows it without altering its reference count.
            let shared: ManuallyDrop<SharedShape> =
                unsafe { std::mem::transmute(self.untagged_ptr()) };
            Some(f(&shared))
        } else {
            None
        }
    }

    #[inline]
    fn with_unique<R>(&self, f: impl FnOnce(&UniqueShape) -> R) -> Option<R> {
        if self.is_unique() {
            // SAFETY: Bit 0 == 1 guarantees `untagged_ptr()` is a live `UniqueShape`.
            // `ManuallyDrop` borrows it without altering its reference count.
            let unique: ManuallyDrop<UniqueShape> =
                unsafe { std::mem::transmute(self.untagged_ptr()) };
            Some(f(&unique))
        } else {
            None
        }
    }

    /// Borrows the active variant's `Gc` handle as `&GcErased` without branching on the tag bits.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn with_gc_erased<R>(&self, f: impl FnOnce(&boa_gc::GcErased) -> R) -> R {
        // SAFETY: Both `SharedShape` and `UniqueShape` wrap a `#[repr(transparent)]` `Gc<...>`,
        // matching `GcErased`'s transparent `NonNull<GcBox<_>>` once tag bits are cleared.
        let erased: ManuallyDrop<boa_gc::GcErased> =
            unsafe { std::mem::transmute(self.untagged_ptr()) };
        f(&erased)
    }
}

impl Clone for Inner {
    #[inline]
    fn clone(&self) -> Self {
        if let Some(cloned) = self.with_shared(|shared| Self::from_shared(shared.clone())) {
            cloned
        } else {
            self.with_unique(|unique| Self::from_unique(unique.clone()))
                .unwrap_or_else(|| unreachable!())
        }
    }
}

impl Drop for Inner {
    #[inline]
    fn drop(&mut self) {
        if self.is_shared() {
            // SAFETY: `self` is being dropped; take ownership of the untagged `SharedShape`.
            drop(unsafe { std::mem::transmute::<NonNull<u8>, SharedShape>(self.untagged_ptr()) });
        } else {
            // SAFETY: `self` is being dropped; take ownership of the untagged `UniqueShape`.
            drop(unsafe { std::mem::transmute::<NonNull<u8>, UniqueShape>(self.untagged_ptr()) });
        }
    }
}

impl Debug for Inner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(res) = self.with_shared(|shared| f.debug_tuple("Shared").field(shared).finish())
        {
            res
        } else {
            self.with_unique(|unique| f.debug_tuple("Unique").field(unique).finish())
                .unwrap_or_else(|| unreachable!())
        }
    }
}

impl Finalize for Inner {}

// SAFETY: Both `SharedShape` and `UniqueShape` store a `#[repr(transparent)]` `Gc<...>` whose
// tag bit is cleared by `with_gc_erased`, and GC trace/non-root/finalizer operations only touch
// `GcBox::header`.
unsafe impl Trace for Inner {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        // SAFETY: `with_gc_erased` borrows the untagged `Gc<...>` header pointer.
        self.with_gc_erased(|erased| unsafe { Trace::trace(erased, tracer) });
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: `with_gc_erased` borrows the untagged `Gc<...>` header pointer.
        self.with_gc_erased(|erased| unsafe { Trace::trace_non_roots(erased) });
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn run_finalizer(&self) {
        self.with_gc_erased(Trace::run_finalizer);
    }
}

/// Represents the shape of an object.
#[derive(Debug, Clone)]
#[repr(transparent)]
pub struct Shape {
    inner: Inner,
}

impl Finalize for Shape {}

// SAFETY: Forwards trace and finalization to `inner`.
unsafe impl Trace for Shape {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        unsafe { Trace::trace(&self.inner, tracer) };
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        unsafe { Trace::trace_non_roots(&self.inner) };
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn run_finalizer(&self) {
        Trace::run_finalizer(&self.inner);
    }
}

impl Shape {
    /// Marks this shape's underlying GC box without checking mark-stack capacity.
    ///
    /// # Safety
    ///
    /// Caller must ensure `cursor` has capacity for at least 1 entry.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn trace_unchecked(&self, cursor: &mut boa_gc::MarkCursor<'_>) {
        // SAFETY: Forwarded to caller's contract.
        self.inner
            .with_gc_erased(|erased| unsafe { cursor.enqueue_gc_erased_unchecked(erased) });
    }
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl Shape {
    pub(crate) const JIT_SHARED_TAG: i64 = 0;
    pub(crate) const JIT_UNIQUE_TAG: i64 = 1;
    pub(crate) const JIT_TAG_MASK: i64 = 1;
    pub(crate) const JIT_INLINE_STORAGE_BIT: usize = Inner::INLINE_STORAGE_BIT;
    pub(crate) const JIT_SHARED_POINTER_OFFSET: usize = 0;

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn raw_bits(&self) -> usize {
        self.inner.raw_bits()
    }

    pub(crate) fn jit_identity(&self) -> (i64, usize) {
        let bits = self.inner.raw_bits() & !Inner::INLINE_STORAGE_BIT;
        if self.is_shared() {
            debug_assert_eq!(
                bits,
                self.with_shared(SharedShape::to_addr_usize)
                    .expect("shared shape")
                    - SharedShape::JIT_VALUE_OFFSET
            );
            (Self::JIT_SHARED_TAG, bits)
        } else {
            debug_assert_eq!(
                bits & !Inner::UNIQUE_TAG_BIT,
                self.with_unique(UniqueShape::to_addr_usize)
                    .expect("unique shape")
                    - UniqueShape::JIT_VALUE_OFFSET
            );
            (Self::JIT_UNIQUE_TAG, bits)
        }
    }

    pub(crate) fn jit_layout_version_ptr(&self) -> Option<*const u64> {
        self.with_unique(UniqueShape::jit_layout_version_ptr)
    }
}

impl Default for Shape {
    #[inline]
    fn default() -> Self {
        UniqueShape::default().into()
    }
}

impl Shape {
    /// The max transition count of a [`SharedShape`] from the root node,
    /// before the shape will be converted into a [`UniqueShape`]
    ///
    /// NOTE: This only applies to [`SharedShape`].
    const TRANSITION_COUNT_MAX: u16 = 1024;

    /// How many properties the removal of another one may insert again, before
    /// the shape is converted into a [`UniqueShape`].
    ///
    /// NOTE: This only applies to [`SharedShape`].
    const REINSERTED_PROPERTIES_MAX: usize = 32;

    /// Returns `true` if it's a shared shape, `false` otherwise.
    #[inline]
    #[must_use]
    pub fn is_shared(&self) -> bool {
        self.inner.is_shared()
    }

    /// Tests whether `prototype` is the prototype that this shape gives to its objects.
    #[inline]
    pub(crate) fn has_prototype(&self, prototype: &crate::JsObject) -> bool {
        self.with_prototype(|own| own.is_some_and(|own| crate::JsObject::equals(own, prototype)))
    }

    /// Returns `true` if it's a unique shape, `false` otherwise.
    #[inline]
    #[must_use]
    pub fn is_unique(&self) -> bool {
        self.inner.is_unique()
    }

    /// Returns `true` if this shape carries the `INLINE_STORAGE_BIT` marker indicating
    /// its owning [`PropertyMap`](super::PropertyMap) stores named slots inline at
    /// `JsObject::JIT_PAYLOAD_OFFSET`.
    #[inline]
    pub(crate) fn has_inline_storage(&self) -> bool {
        self.inner.has_inline_storage()
    }

    /// Sets or clears the `INLINE_STORAGE_BIT` marker on this shape word.
    #[inline]
    pub(crate) fn set_inline_storage(&mut self, inline: bool) {
        self.inner.set_inline_storage(inline);
    }

    #[inline]
    pub(crate) fn with_shared<R>(&self, f: impl FnOnce(&SharedShape) -> R) -> Option<R> {
        self.inner.with_shared(f)
    }

    #[inline]
    pub(crate) fn to_shared(&self) -> Option<SharedShape> {
        self.inner.with_shared(Clone::clone)
    }

    #[inline]
    pub(crate) fn observe_slot_value(&self, index: u32, value: &crate::JsValue) {
        self.with_shared(|s| s.observe_slot_value(index, value));
    }

    #[inline]
    pub(crate) fn observe_slot_values(&self, values: &[crate::JsValue]) {
        self.with_shared(|s| s.observe_slot_values(values));
    }

    #[inline]
    pub(crate) fn observe_slot_any(&self, index: u32) {
        self.with_shared(|s| s.observe_slot_any(index));
    }

    #[inline]
    pub(crate) fn with_unique<R>(&self, f: impl FnOnce(&UniqueShape) -> R) -> Option<R> {
        self.inner.with_unique(f)
    }

    /// Add a property to this shape. The key must be absent from the layout.
    #[cfg(any(
        test,
        all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )
    ))]
    pub(crate) fn insert_property_transition(&mut self, key: TransitionKey) {
        let inline = self.inner.has_inline_storage();
        if self.is_shared() {
            let mut next_inner = self
                .with_shared(|shape| match shape.try_insert_property_transition(key) {
                    Ok(next) if next.transition_count() < Self::TRANSITION_COUNT_MAX => {
                        Inner::from_shared(next)
                    }
                    Ok(next) => Inner::from_unique(next.to_unique()),
                    Err(key) => {
                        let unique = shape.to_unique();
                        unique.insert_property_transition(key);
                        Inner::from_unique(unique)
                    }
                })
                .unwrap_or_else(|| unreachable!());
            if inline {
                next_inner.set_inline_storage(true);
            }
            self.inner = next_inner;
        } else {
            self.with_unique(|shape| shape.insert_property_transition(key));
        }
    }

    /// Create a change attribute property transitions returning [`ChangeTransition`] containing the new [`Shape`]
    /// and actions to be performed
    ///
    /// NOTE: This assumes that there already is a property with the given key!
    pub(crate) fn change_attributes_transition(
        &self,
        key: TransitionKey,
    ) -> ChangeTransition<Self> {
        if self.is_shared() {
            self.with_shared(|shape| {
                let change_transition = shape.change_attributes_transition(key);
                let shape =
                    if change_transition.shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                        change_transition.shape.to_unique().into()
                    } else {
                        change_transition.shape.into()
                    };
                ChangeTransition {
                    shape,
                    action: change_transition.action,
                }
            })
            .unwrap_or_else(|| unreachable!())
        } else {
            self.with_unique(|shape| shape.change_attributes_transition(&key))
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Remove a property property from the [`Shape`] returning the new transitioned [`Shape`].
    ///
    /// NOTE: This assumes that there already is a property with the given key!
    ///
    /// A shared shape has to insert the properties after the removed one again,
    /// which can create a shape for each. An object with many of those is used
    /// as a dictionary, and gets a shape of its own.
    pub(crate) fn remove_property_transition(&self, key: &PropertyKey) -> Self {
        if let Some(res) = self.with_shared(|shape| {
            if shape.count_after(key) > Self::REINSERTED_PROPERTIES_MAX {
                return shape.to_unique().remove_property_transition(key).into();
            }
            let shape = shape.remove_property_transition(key);
            if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                return shape.to_unique().into();
            }
            shape.into()
        }) {
            res
        } else {
            self.with_unique(|shape| shape.remove_property_transition(key).into())
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// The shape after `Object.seal` or `Object.freeze`, with the same slots.
    pub(crate) fn integrity_transition(&self, level: IntegrityLevel) -> Self {
        if let Some(res) = self.with_shared(|shape| {
            let shape = shape.integrity_transition(level);
            if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                return shape.to_unique().into();
            }
            shape.into()
        }) {
            res
        } else {
            self.with_unique(|shape| shape.integrity_transition(level).into())
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Create a prototype transitions returning the new transitioned [`Shape`].
    pub(crate) fn change_prototype_transition(&self, prototype: JsPrototype) -> Self {
        if self.is_shared() {
            self.with_shared(|shape| {
                let shape = shape.change_prototype_transition(prototype);
                if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                    return shape.to_unique().into();
                }
                shape.into()
            })
            .unwrap_or_else(|| unreachable!())
        } else {
            self.with_unique(|shape| shape.change_prototype_transition(prototype).into())
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Get the [`JsPrototype`] of the [`Shape`].
    #[must_use]
    pub fn prototype(&self) -> JsPrototype {
        if let Some(proto) = self.with_shared(SharedShape::prototype) {
            proto
        } else {
            self.with_unique(UniqueShape::prototype)
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Access the prototype without cloning its GC handle.
    #[inline]
    pub(crate) fn with_prototype<R>(&self, f: impl FnOnce(Option<&crate::JsObject>) -> R) -> R {
        if self.is_shared() {
            self.with_shared(|shape| f(shape.prototype_ref()))
                .unwrap_or_else(|| unreachable!())
        } else {
            self.with_unique(|shape| shape.with_prototype(|prototype| f(prototype.as_ref())))
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Revision of a mutable shape's named layout. Shared shapes are immutable.
    #[inline]
    pub(crate) fn layout_version(&self) -> u64 {
        if self.is_shared() {
            0
        } else {
            self.with_unique(UniqueShape::layout_version)
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Tests whether this is a shared shape reached by appending to `parent`.
    pub(crate) fn appends_to(&self, parent: &Self) -> bool {
        self.with_shared(|shape| parent.with_shared(|p| shape.appends_to(p)).unwrap_or(false))
            .unwrap_or(false)
    }

    /// Lookup a property in the shape
    #[inline]
    pub(crate) fn lookup(&self, key: &PropertyKey) -> Option<Slot> {
        if let Some(res) = self.with_shared(|shape| shape.lookup(key)) {
            res
        } else {
            self.with_unique(|shape| shape.lookup(key))
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Zero-clone string-key property lookup.
    #[inline]
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn lookup_str(&self, key: &crate::JsString) -> Option<Slot> {
        if let Some(res) = self.with_shared(|shape| shape.lookup_str(key)) {
            res
        } else {
            self.with_unique(|shape| shape.lookup(&PropertyKey::String(key.clone())))
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Returns the keys of the [`Shape`], in insertion order.
    #[inline]
    #[must_use]
    pub fn keys(&self) -> Vec<PropertyKey> {
        if let Some(keys) = self.with_shared(SharedShape::keys) {
            keys
        } else {
            self.with_unique(UniqueShape::keys)
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Borrow the effective named slots in creation order.
    /// The callback must run without invoking JavaScript or changing the shape.
    pub(crate) fn with_named_slots<R>(&self, read: impl FnOnce(NamedSlots<'_>) -> R) -> R {
        if self.is_shared() {
            self.with_shared(|shape| shape.with_named_slots(read))
                .unwrap_or_else(|| unreachable!())
        } else {
            self.with_unique(|shape| shape.with_named_slots(read))
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Return location in memory of the [`Shape`].
    #[inline]
    #[must_use]
    pub fn to_addr_usize(&self) -> usize {
        if let Some(addr) = self.with_shared(SharedShape::to_addr_usize) {
            addr
        } else {
            self.with_unique(UniqueShape::to_addr_usize)
                .unwrap_or_else(|| unreachable!())
        }
    }
}

impl From<UniqueShape> for Shape {
    #[inline]
    fn from(shape: UniqueShape) -> Self {
        Self {
            inner: Inner::from_unique(shape),
        }
    }
}

impl From<SharedShape> for Shape {
    #[inline]
    fn from(shape: SharedShape) -> Self {
        Self {
            inner: Inner::from_shared(shape),
        }
    }
}

/// Shape slot stored inside a [`PropertyMap`](super::PropertyMap).
///
/// Shares the exact 8-byte tagged pointer layout of [`Shape`], but holds [`SharedShape`] as an
/// **uncounted** GC-graph edge while keeping [`UniqueShape`] counted:
/// - `SharedShape::Inner` is allocated with `NO_PRE_SWEEP_BIT`, so Phase 0.5 zero-RC pre-sweep
///   and cascade-drop never collect it while live objects reference it.
/// - `Trace::trace` / `trace_unchecked` still mark `SharedShape::Inner` during Phase 2 so live
///   objects keep their shared shapes alive across full GC, while unreachable shared shapes are
///   still swept in Phase 3.
/// - `Drop`, `Trace::trace_non_roots`, `Trace::run_finalizer`, and `finalize_with_cascade_cursor`
///   all skip `SharedShape` completely, eliminating per-object shape RC traffic on alloc,
///   transition, trace-non-roots, and sweep.
///
/// Only implements `Deref<Target = Shape>` (never `DerefMut`), preventing `&mut Shape` mutation
/// from running `Shape::drop` on an uncounted `SharedShape`.
#[repr(transparent)]
pub(crate) struct ObjectShape {
    raw: NonNull<u8>,
}

const _: () = {
    assert!(size_of::<ObjectShape>() == size_of::<Shape>());
    assert!(align_of::<ObjectShape>() == align_of::<Shape>());
};

impl ObjectShape {
    /// Low-bit tag mask stripped from an [`ObjectShape`]'s raw pointer word to recover the
    /// underlying `GcBox<SharedShape>` / `GcBox<UniqueShape>` address.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    pub(crate) const JIT_LEAF_EDGE_MASK: usize = Inner::TAG_MASK;

    /// Converts a counted [`Shape`] into an [`ObjectShape`], releasing the temporary RC on
    /// [`SharedShape`] while transferring ownership of [`UniqueShape`].
    ///
    /// Callers constructing a `PropertyMap` on the Rust stack before `Gc` allocation must keep a
    /// counted [`Shape`] alive across any operation that can trigger GC.
    #[inline]
    pub(crate) fn from_shape(shape: Shape) -> Self {
        let shape = ManuallyDrop::new(shape);
        let raw = shape.inner.0;
        if (raw.addr().get() & Inner::UNIQUE_TAG_BIT) == 0 {
            // `shape` owns a counted `SharedShape`; drop it so `ObjectShape` holds an
            // uncounted GC-graph edge. `Gc::drop` cannot trigger GC.
            drop(ManuallyDrop::into_inner(shape));
        }
        Self { raw }
    }

    /// Creates an inline-tagged uncounted [`ObjectShape`] from a live borrowed shared [`Shape`]
    /// without touching its reference count (for `JitInlineTemplate` header initialization).
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn from_shared_inline_borrowed(shape: &Shape) -> Self {
        debug_assert!(shape.is_shared());
        // SAFETY: Setting bit 1 on an 8-byte-aligned non-null pointer preserves non-nullness and provenance.
        let raw = unsafe {
            NonNull::new_unchecked(
                shape
                    .inner
                    .0
                    .as_ptr()
                    .map_addr(|a| a | Inner::INLINE_STORAGE_BIT),
            )
        };
        Self { raw }
    }

    /// Borrows this slot as `&Shape` without altering reference counts.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) const fn as_shape(&self) -> &Shape {
        // SAFETY: `ObjectShape` and `Shape` are both `#[repr(transparent)]` over `NonNull<u8>`
        // with identical tag bits, and `&Shape` cannot drop or mutate the underlying pointer.
        unsafe { &*std::ptr::from_ref(self).cast::<Shape>() }
    }

    /// Returns a properly counted owned [`Shape`].
    #[inline]
    pub(crate) fn clone_shape(&self) -> Shape {
        self.as_shape().clone()
    }

    #[inline]
    pub(crate) fn set_inline_storage(&mut self, inline: bool) {
        let ptr = self.raw.as_ptr().map_addr(|a| {
            if inline {
                a | Inner::INLINE_STORAGE_BIT
            } else {
                a & !Inner::INLINE_STORAGE_BIT
            }
        });
        // SAFETY: Setting or clearing bit 1 on an 8-byte-aligned non-null pointer preserves provenance.
        self.raw = unsafe { NonNull::new_unchecked(ptr) };
    }

    /// Performs an in-place insert-property transition, replacing `self` with the next shape while
    /// preserving `INLINE_STORAGE_BIT`.
    pub(crate) fn insert_property_transition(&mut self, key: TransitionKey) {
        let inline = self.as_shape().has_inline_storage();
        if self.as_shape().is_shared() {
            let mut next = self
                .as_shape()
                .with_shared(|shape| match shape.try_insert_property_transition(key) {
                    Ok(next) if next.transition_count() < Shape::TRANSITION_COUNT_MAX => {
                        Shape::from(next)
                    }
                    Ok(next) => Shape::from(next.to_unique()),
                    Err(key) => {
                        let unique = shape.to_unique();
                        unique.insert_property_transition(key);
                        Shape::from(unique)
                    }
                })
                .unwrap_or_else(|| unreachable!());
            if inline {
                next.set_inline_storage(true);
            }
            *self = Self::from_shape(next);
        } else {
            self.as_shape()
                .with_unique(|shape| shape.insert_property_transition(key));
        }
    }

    /// Marks this shape's underlying GC box without checking mark-stack capacity.
    ///
    /// # Safety
    ///
    /// Caller must ensure `cursor` has capacity for at least 1 entry.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn trace_unchecked(&self, cursor: &mut boa_gc::MarkCursor<'_>) {
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.as_shape().trace_unchecked(cursor) };
    }

    /// Raw tagged address of this shape's underlying GC box for batch-trace deduplication.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn raw_addr(&self) -> usize {
        self.raw.addr().get()
    }

    /// Finalizes this shape's underlying GC handle during sweep.
    ///
    /// Shared shapes are uncounted edges and require no finalization work.
    /// Takes `&CascadeSink` (not `&mut CascadeCursor`) so callers keep their
    /// `CascadeCursor` entirely in registers without spilling to the stack.
    #[cfg(not(feature = "trace"))]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn finalize_in_sweep(&self, cascade: &boa_gc::CascadeSink) {
        #[cold]
        #[inline(never)]
        fn finalize_unique(raw: NonNull<u8>, cascade: &boa_gc::CascadeSink) {
            // SAFETY: Bit 0 == 1 guarantees `untagged` is a live counted `UniqueShape`.
            let untagged =
                unsafe { NonNull::new_unchecked(raw.as_ptr().map_addr(|a| a & !Inner::TAG_MASK)) };
            let erased: ManuallyDrop<boa_gc::GcErased> = unsafe { std::mem::transmute(untagged) };
            let mut cursor = cascade.cursor();
            cursor.finalize_likely_shared_erased(&erased);
            cursor.finish();
        }

        if (self.raw.addr().get() & Inner::UNIQUE_TAG_BIT) != 0 {
            finalize_unique(self.raw, cascade);
        }
    }
}

impl std::ops::Deref for ObjectShape {
    type Target = Shape;

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.as_shape()
    }
}

impl Default for ObjectShape {
    #[inline]
    fn default() -> Self {
        Self::from_shape(Shape::default())
    }
}

impl From<Shape> for ObjectShape {
    #[inline]
    fn from(shape: Shape) -> Self {
        Self::from_shape(shape)
    }
}

impl From<SharedShape> for ObjectShape {
    #[inline]
    fn from(shape: SharedShape) -> Self {
        Self::from_shape(Shape::from(shape))
    }
}

impl From<UniqueShape> for ObjectShape {
    #[inline]
    fn from(shape: UniqueShape) -> Self {
        Self::from_shape(Shape::from(shape))
    }
}

impl Debug for ObjectShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Debug::fmt(self.as_shape(), f)
    }
}

impl Drop for ObjectShape {
    #[inline]
    fn drop(&mut self) {
        if (self.raw.addr().get() & Inner::UNIQUE_TAG_BIT) != 0 {
            // SAFETY: Bit 0 == 1 guarantees `self` owns a counted `UniqueShape`.
            let untagged = unsafe {
                NonNull::new_unchecked(self.raw.as_ptr().map_addr(|a| a & !Inner::TAG_MASK))
            };
            drop(unsafe { std::mem::transmute::<NonNull<u8>, UniqueShape>(untagged) });
        }
    }
}

impl Finalize for ObjectShape {}

// SAFETY: `trace` marks both `SharedShape` and `UniqueShape`; `trace_non_roots` and
// `run_finalizer` visit only counted `UniqueShape` edges, matching `ObjectShape`'s RC invariant.
unsafe impl Trace for ObjectShape {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        // SAFETY: Both `SharedShape` and `UniqueShape` must be marked when reachable from live objects.
        unsafe { Trace::trace(self.as_shape(), tracer) };
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        if (self.raw.addr().get() & Inner::UNIQUE_TAG_BIT) != 0 {
            // SAFETY: Only `UniqueShape` holds a counted `Gc` edge from `ObjectShape`.
            unsafe { Trace::trace_non_roots(self.as_shape()) };
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn run_finalizer(&self) {
        if (self.raw.addr().get() & Inner::UNIQUE_TAG_BIT) != 0 {
            Trace::run_finalizer(self.as_shape());
        }
    }
}

/// Represents a weak reaference to an object's [`Shape`].
#[derive(Debug, Trace, Finalize, Clone, PartialEq)]
pub(crate) enum WeakShape {
    Unique(WeakUniqueShape),
    Shared(WeakSharedShape),
}

impl WeakShape {
    /// Return location in memory of the [`Shape`].
    ///
    /// Returns `0` if the shape has been freed.
    #[inline]
    #[allow(dead_code)] // Used by tests; the hot path now stores addresses directly.
    #[must_use]
    pub(crate) fn to_addr_usize(&self) -> usize {
        self.upgrade().as_ref().map_or(0, Shape::to_addr_usize)
    }

    /// Return location in memory of the [`Shape`].
    ///
    /// Returns `0` if the shape has been freed.
    #[inline]
    #[allow(dead_code)] // Used by tests; the hot path uses `is_upgradable` to avoid atomics.
    #[must_use]
    pub(crate) fn upgrade(&self) -> Option<Shape> {
        match self {
            WeakShape::Shared(shape) => Some(shape.upgrade()?.into()),
            WeakShape::Unique(shape) => Some(shape.upgrade()?.into()),
        }
    }

    /// Tests whether the cache still refers to a live shape.
    #[inline]
    #[must_use]
    pub(crate) fn is_upgradable(&self) -> bool {
        match self {
            WeakShape::Shared(shape) => shape.is_upgradable(),
            WeakShape::Unique(shape) => shape.is_upgradable(),
        }
    }

    /// Tests shape identity directly against the collector's weak key.
    #[inline]
    pub(crate) fn points_to(&self, shape: &Shape) -> bool {
        match self {
            Self::Shared(weak) => shape.with_shared(|s| weak.points_to(s)).unwrap_or(false),
            Self::Unique(weak) => shape.with_unique(|u| weak.points_to(u)).unwrap_or(false),
        }
    }
}

impl From<&Shape> for WeakShape {
    fn from(value: &Shape) -> Self {
        if let Some(weak) = value.with_shared(|shape| WeakShape::Shared(shape.into())) {
            weak
        } else {
            value
                .with_unique(|shape| WeakShape::Unique(shape.into()))
                .unwrap_or_else(|| unreachable!())
        }
    }
}
