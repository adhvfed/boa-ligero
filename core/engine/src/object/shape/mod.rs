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

use std::fmt::Debug;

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

/// The internal representation of [`Shape`].
#[derive(Debug, Clone)]
#[repr(C, u8)]
enum Inner {
    Unique(UniqueShape) = 0,
    Shared(SharedShape) = 1,
}

impl Finalize for Inner {}

// SAFETY: Both `Inner::Unique` and `Inner::Shared` store a `#[repr(transparent)]` `Gc<...>` at
// `Shape::GC_POINTER_OFFSET`, and GC trace/non-root/finalizer operations only touch `GcBox::header`.
unsafe impl Trace for Inner {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        // SAFETY: `as_gc_erased` points to the active variant's `Gc<...>` header pointer.
        unsafe { Trace::trace(Self::as_gc_erased(self), tracer) };
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: `as_gc_erased` points to the active variant's `Gc<...>` header pointer.
        unsafe { Trace::trace_non_roots(Self::as_gc_erased(self)) };
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn run_finalizer(&self) {
        Trace::run_finalizer(Self::as_gc_erased(self));
    }
}

impl Inner {
    const GC_POINTER_OFFSET: usize = {
        #[repr(C)]
        struct TaggedShared {
            tag: u8,
            shape: SharedShape,
        }
        #[repr(C)]
        struct TaggedUnique {
            tag: u8,
            shape: UniqueShape,
        }
        #[repr(C)]
        struct TaggedErased {
            tag: u8,
            gc: boa_gc::GcErased,
        }

        assert!(size_of::<TaggedShared>() == size_of::<Self>());
        assert!(align_of::<TaggedShared>() == align_of::<Self>());
        assert!(size_of::<TaggedUnique>() == size_of::<Self>());
        assert!(align_of::<TaggedUnique>() == align_of::<Self>());
        assert!(size_of::<TaggedErased>() == size_of::<Self>());
        assert!(align_of::<TaggedErased>() == align_of::<Self>());
        let offset = std::mem::offset_of!(TaggedShared, shape);
        assert!(std::mem::offset_of!(TaggedUnique, shape) == offset);
        assert!(std::mem::offset_of!(TaggedErased, gc) == offset);
        offset
    };

    /// Borrows the active variant's `Gc` handle as `&GcErased` without branching on the enum tag.
    #[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
    #[inline(always)]
    const fn as_gc_erased(&self) -> &boa_gc::GcErased {
        // SAFETY: `Inner` is `#[repr(C, u8)]` and both variants wrap a `#[repr(transparent)]`
        // `Gc<...>` at `Self::GC_POINTER_OFFSET`, matching `GcErased`'s transparent `NonNull<GcBox<_>>`.
        unsafe {
            &*std::ptr::from_ref(self)
                .cast::<u8>()
                .add(Self::GC_POINTER_OFFSET)
                .cast::<boa_gc::GcErased>()
        }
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
        unsafe { cursor.enqueue_gc_erased_unchecked(self.inner.as_gc_erased()) };
    }

    /// Finalizes this shape's underlying GC handle directly through `cursor`.
    #[cfg(not(feature = "trace"))]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn finalize_with_cascade_cursor(&self, cursor: &mut boa_gc::CascadeCursor<'_>) {
        cursor.finalize_likely_shared_erased(self.inner.as_gc_erased());
    }
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
impl Shape {
    pub(crate) const JIT_UNIQUE_TAG: i64 = 0;
    pub(crate) const JIT_SHARED_TAG: i64 = 1;
    pub(crate) const JIT_SHARED_POINTER_OFFSET: usize = {
        #[repr(C)]
        struct TaggedShared {
            tag: u8,
            shape: SharedShape,
        }
        #[repr(C)]
        struct TaggedUnique {
            tag: u8,
            shape: UniqueShape,
        }

        assert!(align_of::<TaggedShared>() == align_of::<Inner>());
        assert!(
            std::mem::offset_of!(TaggedUnique, shape) == std::mem::offset_of!(TaggedShared, shape)
        );
        std::mem::offset_of!(TaggedShared, shape)
    };

    pub(crate) fn jit_identity(&self) -> (i64, usize) {
        match &self.inner {
            Inner::Unique(shape) => (
                Self::JIT_UNIQUE_TAG,
                shape.to_addr_usize() - UniqueShape::JIT_VALUE_OFFSET,
            ),
            Inner::Shared(shape) => (
                Self::JIT_SHARED_TAG,
                shape.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET,
            ),
        }
    }

    pub(crate) fn jit_layout_version_ptr(&self) -> Option<*const u64> {
        self.as_unique().map(UniqueShape::jit_layout_version_ptr)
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
    pub const fn is_shared(&self) -> bool {
        matches!(self.inner, Inner::Shared(_))
    }

    /// Tests whether `prototype` is the prototype that this shape gives to its objects.
    #[inline]
    pub(crate) fn has_prototype(&self, prototype: &crate::JsObject) -> bool {
        self.with_prototype(|own| own.is_some_and(|own| crate::JsObject::equals(own, prototype)))
    }

    /// Returns `true` if it's a unique shape, `false` otherwise.
    #[inline]
    #[must_use]
    pub const fn is_unique(&self) -> bool {
        matches!(self.inner, Inner::Unique(_))
    }

    pub(crate) const fn as_shared(&self) -> Option<&SharedShape> {
        if let Inner::Shared(shape) = &self.inner {
            Some(shape)
        } else {
            None
        }
    }

    pub(crate) const fn as_unique(&self) -> Option<&UniqueShape> {
        if let Inner::Unique(shape) = &self.inner {
            return Some(shape);
        }
        None
    }

    /// Add a property to this shape. The key must be absent from the layout.
    pub(crate) fn insert_property_transition(&mut self, key: TransitionKey) {
        match &self.inner {
            Inner::Shared(shape) => {
                self.inner = match shape.try_insert_property_transition(key) {
                    Ok(next) if next.transition_count() < Self::TRANSITION_COUNT_MAX => {
                        Inner::Shared(next)
                    }
                    Ok(next) => Inner::Unique(next.to_unique()),
                    Err(key) => {
                        let unique = shape.to_unique();
                        unique.insert_property_transition(key);
                        Inner::Unique(unique)
                    }
                };
            }
            Inner::Unique(shape) => shape.insert_property_transition(key),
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
        match &self.inner {
            Inner::Shared(shape) => {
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
            }
            Inner::Unique(shape) => shape.change_attributes_transition(&key),
        }
    }

    /// Remove a property property from the [`Shape`] returning the new transitioned [`Shape`].
    ///
    /// NOTE: This assumes that there already is a property with the given key!
    pub(crate) fn remove_property_transition(&self, key: &PropertyKey) -> Self {
        match &self.inner {
            Inner::Shared(shape) => {
                let shape = shape.remove_property_transition(key);
                if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                    return shape.to_unique().into();
                }
                shape.into()
            }
            Inner::Unique(shape) => shape.remove_property_transition(key).into(),
        }
    }

    /// The shape after `Object.seal` or `Object.freeze`, with the same slots.
    pub(crate) fn integrity_transition(&self, level: IntegrityLevel) -> Self {
        match &self.inner {
            Inner::Shared(shape) => {
                let shape = shape.integrity_transition(level);
                if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                    return shape.to_unique().into();
                }
                shape.into()
            }
            Inner::Unique(shape) => shape.integrity_transition(level).into(),
        }
    }

    /// Create a prototype transitions returning the new transitioned [`Shape`].
    pub(crate) fn change_prototype_transition(&self, prototype: JsPrototype) -> Self {
        match &self.inner {
            Inner::Shared(shape) => {
                let shape = shape.change_prototype_transition(prototype);
                if shape.transition_count() >= Self::TRANSITION_COUNT_MAX {
                    return shape.to_unique().into();
                }
                shape.into()
            }
            Inner::Unique(shape) => shape.change_prototype_transition(prototype).into(),
        }
    }

    /// Get the [`JsPrototype`] of the [`Shape`].
    #[must_use]
    pub fn prototype(&self) -> JsPrototype {
        match &self.inner {
            Inner::Shared(shape) => shape.prototype(),
            Inner::Unique(shape) => shape.prototype(),
        }
    }

    /// Access the prototype without cloning its GC handle.
    #[inline]
    pub(crate) fn with_prototype<R>(&self, f: impl FnOnce(Option<&crate::JsObject>) -> R) -> R {
        match &self.inner {
            Inner::Shared(shape) => f(shape.prototype_ref()),
            Inner::Unique(shape) => shape.with_prototype(|prototype| f(prototype.as_ref())),
        }
    }

    /// Revision of a mutable shape's named layout. Shared shapes are immutable.
    #[inline]
    pub(crate) fn layout_version(&self) -> u64 {
        match &self.inner {
            Inner::Shared(_) => 0,
            Inner::Unique(shape) => shape.layout_version(),
        }
    }

    /// Tests whether this is a shared shape reached by appending to `parent`.
    pub(crate) fn appends_to(&self, parent: &Self) -> bool {
        match (&self.inner, &parent.inner) {
            (Inner::Shared(shape), Inner::Shared(parent)) => shape.appends_to(parent),
            _ => false,
        }
    }

    /// Lookup a property in the shape
    #[inline]
    pub(crate) fn lookup(&self, key: &PropertyKey) -> Option<Slot> {
        match &self.inner {
            Inner::Shared(shape) => shape.lookup(key),
            Inner::Unique(shape) => shape.lookup(key),
        }
    }

    /// Returns the keys of the [`Shape`], in insertion order.
    #[inline]
    #[must_use]
    pub fn keys(&self) -> Vec<PropertyKey> {
        match &self.inner {
            Inner::Shared(shape) => shape.keys(),
            Inner::Unique(shape) => shape.keys(),
        }
    }

    /// Return location in memory of the [`Shape`].
    #[inline]
    #[must_use]
    pub fn to_addr_usize(&self) -> usize {
        match &self.inner {
            Inner::Shared(shape) => shape.to_addr_usize(),
            Inner::Unique(shape) => shape.to_addr_usize(),
        }
    }
}

impl From<UniqueShape> for Shape {
    fn from(shape: UniqueShape) -> Self {
        Self {
            inner: Inner::Unique(shape),
        }
    }
}

impl From<SharedShape> for Shape {
    fn from(shape: SharedShape) -> Self {
        Self {
            inner: Inner::Shared(shape),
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
        match (self, &shape.inner) {
            (Self::Shared(weak), Inner::Shared(shape)) => weak.points_to(shape),
            (Self::Unique(weak), Inner::Unique(shape)) => weak.points_to(shape),
            _ => false,
        }
    }
}

impl From<&Shape> for WeakShape {
    fn from(value: &Shape) -> Self {
        match &value.inner {
            Inner::Shared(shape) => WeakShape::Shared(shape.into()),
            Inner::Unique(shape) => WeakShape::Unique(shape.into()),
        }
    }
}
