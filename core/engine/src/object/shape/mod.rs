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
    slot::Slot,
    unique_shape::WeakUniqueShape,
};

use super::{IntegrityLevel, JsPrototype};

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
/// - Bit 0 == `0`: [`SharedShape`] (stored untagged so `&SharedShape` can be borrowed directly
///   and JIT guards compare the word directly against pinned `SharedShape` box pointers).
/// - Bit 0 == `1`: [`UniqueShape`] (pointer tagged with `UNIQUE_TAG_BIT`).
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
    const UNIQUE_TAG_BIT: usize = 1;

    #[inline]
    fn from_shared(shape: SharedShape) -> Self {
        // SAFETY: `SharedShape` is a `#[repr(transparent)]` `Gc<...>` backed by a `NonNull`
        // aligned to at least 8 bytes, so bit 0 is always 0.
        let ptr: NonNull<u8> = unsafe { std::mem::transmute(shape) };
        debug_assert_eq!(ptr.addr().get() & Self::UNIQUE_TAG_BIT, 0);
        Self(ptr)
    }

    #[inline]
    fn from_unique(shape: UniqueShape) -> Self {
        // SAFETY: `UniqueShape` is a `#[repr(transparent)]` `Gc<...>` backed by a `NonNull`
        // aligned to at least 8 bytes, so bit 0 is always 0 before tagging.
        let ptr: NonNull<u8> = unsafe { std::mem::transmute(shape) };
        debug_assert_eq!(ptr.addr().get() & Self::UNIQUE_TAG_BIT, 0);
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
        // SAFETY: Clearing bit 0 restores the original non-null `GcBox` pointer with provenance.
        unsafe { NonNull::new_unchecked(self.0.as_ptr().map_addr(|a| a & !Self::UNIQUE_TAG_BIT)) }
    }

    #[inline]
    fn as_shared(&self) -> Option<&SharedShape> {
        if self.is_shared() {
            // SAFETY: Bit 0 == 0 guarantees `self.0` holds a valid untagged `SharedShape`.
            Some(unsafe { &*std::ptr::from_ref(self).cast::<SharedShape>() })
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

    /// Borrows the active variant's `Gc` handle as `&GcErased` without branching on the tag bit.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn with_gc_erased<R>(&self, f: impl FnOnce(&boa_gc::GcErased) -> R) -> R {
        // SAFETY: Both `SharedShape` and `UniqueShape` wrap a `#[repr(transparent)]` `Gc<...>`,
        // matching `GcErased`'s transparent `NonNull<GcBox<_>>` once bit 0 is cleared.
        let erased: ManuallyDrop<boa_gc::GcErased> =
            unsafe { std::mem::transmute(self.untagged_ptr()) };
        f(&erased)
    }
}

impl Clone for Inner {
    #[inline]
    fn clone(&self) -> Self {
        if let Some(shared) = self.as_shared() {
            Self::from_shared(shared.clone())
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
            drop(unsafe { std::mem::transmute::<NonNull<u8>, SharedShape>(self.0) });
        } else {
            // SAFETY: `self` is being dropped; take ownership of the untagged `UniqueShape`.
            drop(unsafe { std::mem::transmute::<NonNull<u8>, UniqueShape>(self.untagged_ptr()) });
        }
    }
}

impl Debug for Inner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(shared) = self.as_shared() {
            f.debug_tuple("Shared").field(shared).finish()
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

    /// Finalizes this shape's underlying GC handle directly through `cursor`.
    #[cfg(not(feature = "trace"))]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn finalize_with_cascade_cursor(&self, cursor: &mut boa_gc::CascadeCursor<'_>) {
        self.inner
            .with_gc_erased(|erased| cursor.finalize_likely_shared_erased(erased));
    }
}

/// Object-owned shape edge stored inside [`PropertyMap`](crate::object::PropertyMap).
///
/// Identical 8-byte tagged-pointer layout to [`Shape`]:
/// - Bit 0 == `0`: uncounted [`SharedShape`] edge (no `ref_count`/`non_root_count`/sweep RC
///   traffic; kept alive in minor GC because `SharedShape` is allocated directly in `old_strongs`,
///   and kept alive in full GC because `ObjectShape::trace` traces it and `SharedShape` carries
///   `NO_ZERO_RC_DROP_BIT`).
/// - Bit 0 == `1`: counted [`UniqueShape`] edge.
#[repr(transparent)]
pub(crate) struct ObjectShape(NonNull<u8>);

const _: () = {
    assert!(size_of::<ObjectShape>() == size_of::<Shape>());
    assert!(align_of::<ObjectShape>() == align_of::<Shape>());
};

impl Default for ObjectShape {
    #[inline]
    fn default() -> Self {
        Self::from_shape(Shape::default())
    }
}

impl Debug for ObjectShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Debug::fmt(&**self, f)
    }
}

impl std::ops::Deref for ObjectShape {
    type Target = Shape;

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn deref(&self) -> &Shape {
        // SAFETY: `ObjectShape` and `Shape` are both `#[repr(transparent)]` over the same
        // tagged `NonNull<u8>` representation, and borrowing `&Shape` (including `Shape::clone`,
        // which increments `ref_count` to mint a new counted handle) never assumes `&Shape` owns
        // a reference-count increment.
        unsafe { &*std::ptr::from_ref(self).cast::<Shape>() }
    }
}

impl ObjectShape {
    /// Borrows this [`ObjectShape`] as `&Shape` in `const` contexts.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) const fn as_shape(&self) -> &Shape {
        // SAFETY: `ObjectShape` and `Shape` share the identical `#[repr(transparent)]` layout.
        unsafe { &*std::ptr::from_ref(self).cast::<Shape>() }
    }

    /// Converts a counted [`Shape`] into an [`ObjectShape`], releasing the caller's counted
    /// `Gc` handle when the shape is shared.
    #[inline]
    pub(crate) fn from_shape(shape: Shape) -> Self {
        if shape.is_shared() {
            let raw = shape.inner.0;
            // Releases the caller's counted `Gc<SharedShape>` handle. No GC runs during `drop`.
            drop(shape);
            Self(raw)
        } else {
            let shape = ManuallyDrop::new(shape);
            Self(shape.inner.0)
        }
    }

    /// Creates an [`ObjectShape`] from a borrowed [`Shape`] without touching reference counts
    /// for shared shapes.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn from_shape_ref(shape: &Shape) -> Self {
        if shape.is_shared() {
            Self(shape.inner.0)
        } else {
            Self::from_shape(shape.clone())
        }
    }

    /// Borrows a [`SharedShape`]-backed [`Shape`] as an uncounted [`ObjectShape`] without
    /// altering reference counts (for pre-built JIT object templates).
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn from_shared_uncounted(shape: &Shape) -> Self {
        debug_assert!(shape.is_shared());
        Self(shape.inner.0)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn is_unique(&self) -> bool {
        (self.0.addr().get() & Inner::UNIQUE_TAG_BIT) != 0
    }

    /// Add a property to this object's shape. The key must be absent from the layout.
    pub(crate) fn insert_property_transition(&mut self, key: TransitionKey) {
        if let Some(shape) = self.as_shared() {
            let next = match shape.try_insert_property_transition(key) {
                Ok(next) if next.transition_count() < Shape::TRANSITION_COUNT_MAX => {
                    Self::from_shape(next.into())
                }
                Ok(next) => Self::from_shape(next.to_unique().into()),
                Err(key) => {
                    let unique = shape.to_unique();
                    unique.insert_property_transition(key);
                    Self::from_shape(unique.into())
                }
            };
            *self = next;
        } else {
            self.with_unique(|shape| shape.insert_property_transition(key));
        }
    }

    /// Marks this shape's underlying GC box without checking mark-stack capacity.
    ///
    /// Skips shared shapes during minor collections, where every `SharedShape` is already marked
    /// in the old generation.
    ///
    /// # Safety
    ///
    /// Caller must ensure `cursor` has capacity for at least 1 entry.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn trace_unchecked(&self, cursor: &mut boa_gc::MarkCursor<'_>) {
        if !cursor.is_full_gc() && !self.is_unique() {
            return;
        }
        // SAFETY: Forwarded to caller's contract.
        unsafe { (**self).trace_unchecked(cursor) };
    }

    /// Finalizes this shape's underlying GC handle through `cursor` only when it is unique.
    #[cfg(not(feature = "trace"))]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn finalize_with_cascade_cursor(&self, cursor: &mut boa_gc::CascadeCursor<'_>) {
        #[cold]
        #[inline(never)]
        fn finalize_unique(shape: &Shape, cursor: &mut boa_gc::CascadeCursor<'_>) {
            shape.finalize_with_cascade_cursor(cursor);
        }

        if self.is_unique() {
            finalize_unique(self, cursor);
        }
    }
}

impl Drop for ObjectShape {
    #[inline]
    fn drop(&mut self) {
        if self.is_unique() {
            // SAFETY: Bit 0 == 1 means this `ObjectShape` owns a counted `UniqueShape`.
            let untagged = unsafe {
                NonNull::new_unchecked(self.0.as_ptr().map_addr(|a| a & !Inner::UNIQUE_TAG_BIT))
            };
            drop(unsafe { std::mem::transmute::<NonNull<u8>, UniqueShape>(untagged) });
        }
    }
}

impl Finalize for ObjectShape {}

// SAFETY: Traces both shared and unique shapes during marking, while skipping non-root RC and
// finalizer RC decrements for uncounted shared shape edges.
unsafe impl Trace for ObjectShape {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        // SAFETY: Forwarded to `Shape::trace`.
        unsafe { Trace::trace(&**self, tracer) };
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        if self.is_unique() {
            // SAFETY: Only unique shapes participate in `ObjectShape` reference counting.
            unsafe { Trace::trace_non_roots(&**self) };
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn run_finalizer(&self) {
        if self.is_unique() {
            Trace::run_finalizer(&**self);
        }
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
    pub(crate) const JIT_SHARED_POINTER_OFFSET: usize = 0;

    pub(crate) fn jit_identity(&self) -> (i64, usize) {
        let bits = self.inner.raw_bits();
        if self.is_shared() {
            debug_assert_eq!(
                bits,
                self.as_shared().expect("shared shape").to_addr_usize()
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

    #[inline]
    pub(crate) fn as_shared(&self) -> Option<&SharedShape> {
        self.inner.as_shared()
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
        if let Some(shape) = self.as_shared() {
            self.inner = match shape.try_insert_property_transition(key) {
                Ok(next) if next.transition_count() < Self::TRANSITION_COUNT_MAX => {
                    Inner::from_shared(next)
                }
                Ok(next) => Inner::from_unique(next.to_unique()),
                Err(key) => {
                    let unique = shape.to_unique();
                    unique.insert_property_transition(key);
                    Inner::from_unique(unique)
                }
            };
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
        if let Some(shape) = self.as_shared() {
            let change_transition = shape.change_attributes_transition(key);
            let shape = if change_transition.shape.transition_count() >= Self::TRANSITION_COUNT_MAX
            {
                change_transition.shape.to_unique().into()
            } else {
                change_transition.shape.into()
            };
            ChangeTransition {
                shape,
                action: change_transition.action,
            }
        } else {
            self.with_unique(|shape| shape.change_attributes_transition(&key))
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Remove a property property from the [`Shape`] returning the new transitioned [`Shape`].
    ///
    /// NOTE: This assumes that there already is a property with the given key!
    pub(crate) fn remove_property_transition(&self, key: &PropertyKey) -> Self {
        if let Some(shape) = self.as_shared() {
            let shape = shape.remove_property_transition(key);
            if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                return shape.to_unique().into();
            }
            shape.into()
        } else {
            self.with_unique(|shape| shape.remove_property_transition(key).into())
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// The shape after `Object.seal` or `Object.freeze`, with the same slots.
    pub(crate) fn integrity_transition(&self, level: IntegrityLevel) -> Self {
        if let Some(shape) = self.as_shared() {
            let shape = shape.integrity_transition(level);
            if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                return shape.to_unique().into();
            }
            shape.into()
        } else {
            self.with_unique(|shape| shape.integrity_transition(level).into())
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Create a prototype transitions returning the new transitioned [`Shape`].
    pub(crate) fn change_prototype_transition(&self, prototype: JsPrototype) -> Self {
        if let Some(shape) = self.as_shared() {
            let shape = shape.change_prototype_transition(prototype);
            if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                return shape.to_unique().into();
            }
            shape.into()
        } else {
            self.with_unique(|shape| shape.change_prototype_transition(prototype).into())
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Get the [`JsPrototype`] of the [`Shape`].
    #[must_use]
    pub fn prototype(&self) -> JsPrototype {
        if let Some(shape) = self.as_shared() {
            shape.prototype()
        } else {
            self.with_unique(UniqueShape::prototype)
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Access the prototype without cloning its GC handle.
    #[inline]
    pub(crate) fn with_prototype<R>(&self, f: impl FnOnce(Option<&crate::JsObject>) -> R) -> R {
        if let Some(shape) = self.as_shared() {
            f(shape.prototype_ref())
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
        match (self.as_shared(), parent.as_shared()) {
            (Some(shape), Some(parent)) => shape.appends_to(parent),
            _ => false,
        }
    }

    /// Lookup a property in the shape
    #[inline]
    pub(crate) fn lookup(&self, key: &PropertyKey) -> Option<Slot> {
        if let Some(shape) = self.as_shared() {
            shape.lookup(key)
        } else {
            self.with_unique(|shape| shape.lookup(key))
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Returns the keys of the [`Shape`], in insertion order.
    #[inline]
    #[must_use]
    pub fn keys(&self) -> Vec<PropertyKey> {
        if let Some(shape) = self.as_shared() {
            shape.keys()
        } else {
            self.with_unique(UniqueShape::keys)
                .unwrap_or_else(|| unreachable!())
        }
    }

    /// Return location in memory of the [`Shape`].
    #[inline]
    #[must_use]
    pub fn to_addr_usize(&self) -> usize {
        if let Some(shape) = self.as_shared() {
            shape.to_addr_usize()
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
            Self::Shared(weak) => shape.as_shared().is_some_and(|s| weak.points_to(s)),
            Self::Unique(weak) => shape.with_unique(|u| weak.points_to(u)).unwrap_or(false),
        }
    }
}

impl From<&Shape> for WeakShape {
    fn from(value: &Shape) -> Self {
        if let Some(shape) = value.as_shared() {
            WeakShape::Shared(shape.into())
        } else {
            value
                .with_unique(|shape| WeakShape::Unique(shape.into()))
                .unwrap_or_else(|| unreachable!())
        }
    }
}
