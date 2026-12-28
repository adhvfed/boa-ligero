use crate::{
    Allocator, Ephemeron, GcErasedPointer, Tracer, WeakGc, finalizer_safe,
    internals::{EphemeronBox, GcBox, GcHeader, VTable},
    trace::{Finalize, Trace},
};
use std::{
    any::TypeId,
    cmp::Ordering,
    fmt::{self, Debug, Display},
    hash::{Hash, Hasher},
    marker::PhantomData,
    ops::Deref,
    ptr::NonNull,
    rc::Rc,
};

/// Zero sized struct that is used to ensure that we do not call trace methods,
/// call its finalization method or drop it.
///
/// This can only happen if we are accessing a [`GcErasedPointer`] directly which is a bug.
/// Panics if any of it's methods are called.
///
/// Note: Accessing the [`crate::internals::GcHeader`] of [`GcErasedPointer`] is fine.
/// Placeholder type used for type-erased `GcBox` pointers.
#[doc(hidden)]
#[derive(Debug)]
pub struct NonTraceable(());

impl Finalize for NonTraceable {
    fn finalize(&self) {
        unreachable!()
    }
}

unsafe impl Trace for NonTraceable {
    unsafe fn trace(&self, _tracer: &mut Tracer) {
        unreachable!()
    }
    unsafe fn trace_non_roots(&self) {
        unreachable!()
    }
    fn run_finalizer(&self) {
        unreachable!()
    }
}

impl Drop for NonTraceable {
    fn drop(&mut self) {
        unreachable!()
    }
}

/// A type erased [`Gc<T>`] pointer type.
#[repr(transparent)]
pub struct GcErased {
    inner: Gc<NonTraceable>,
}

impl GcErased {
    /// Convert a [`Gc<T>`] into a type erased [`GcErased`].
    #[inline]
    #[must_use]
    pub fn new<T: Trace>(gc: Gc<T>) -> Self {
        let inner_ptr = gc.inner_ptr;
        std::mem::forget(gc);

        Self {
            inner: Gc {
                inner_ptr: inner_ptr.cast(),
                marker: PhantomData,
            },
        }
    }

    /// Returns `true` if the two [`GcErased`]s point to the same allocation.
    #[must_use]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        Gc::ptr_eq(&this.inner, &other.inner)
    }

    /// Returns the [`TypeId`] of the inner type.
    #[inline]
    #[must_use]
    pub fn type_id(&self) -> TypeId {
        Gc::type_id(&self.inner)
    }

    /// Returns true if the inner type is the same as `T`.
    #[inline]
    #[must_use]
    pub fn is<T: Trace + 'static>(&self) -> bool {
        Gc::is::<T>(&self.inner)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) const fn as_erased_pointer(&self) -> GcErasedPointer {
        self.inner.inner_ptr
    }

    /// Returns [`Some`] `Gc<T>` if it is of type `T`, or [`None`] if it isn’t.
    #[inline]
    #[must_use]
    pub fn downcast<T: Trace + 'static>(self) -> Option<Gc<T>> {
        Gc::downcast::<T>(self.inner)
    }

    /// Downcast the inner value of type `T`.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the cast is valid.
    #[inline]
    #[must_use]
    pub unsafe fn downcast_unchecked<T: Trace + 'static>(self) -> Gc<T> {
        // SAFETY: It's the callers responsibility to make sure this is valid.
        unsafe { Gc::cast_unchecked::<T>(self.inner) }
    }

    /// Returns reference to the inner value of type `T`.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the cast is valid.
    #[inline]
    #[must_use]
    pub unsafe fn downcast_ref_unchecked<T: Trace + 'static>(&self) -> &Gc<T> {
        // SAFETY: It's the callers responsibility to make sure this is valid.
        unsafe { Gc::cast_ref_unchecked::<T>(&self.inner) }
    }
}

impl Debug for GcErased {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GcErased")
            .field("inner", &self.inner.inner_ptr)
            .finish()
    }
}

impl Finalize for GcErased {
    fn finalize(&self) {}
}

// SAFETY: We only have one transparent field in GcErased that needs trace,
//         so this is safe.
unsafe impl Trace for GcErased {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: `self.inner` is a valid `Gc<NonTraceable>`.
        unsafe {
            Trace::trace(&self.inner, tracer);
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: `self.inner` is a valid `Gc<NonTraceable>`.
        unsafe {
            Trace::trace_non_roots(&self.inner);
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        Trace::run_finalizer(&self.inner);
    }
}

impl Clone for GcErased {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

/// A garbage-collected pointer type over an immutable value.
#[repr(transparent)]
pub struct Gc<T: Trace + ?Sized + 'static> {
    pub(crate) inner_ptr: NonNull<GcBox<T>>,
    pub(crate) marker: PhantomData<Rc<T>>,
}

impl<T: Trace + ?Sized> Gc<T> {
    /// Constructs a new `Gc<T>` with the given value.
    #[inline]
    #[must_use]
    pub fn new(value: T) -> Self
    where
        T: Sized,
    {
        // Create GcBox and allocate it to heap.
        //
        // Note: Allocator can cause Collector to run
        let inner_ptr = Allocator::alloc_gc_value(value);

        Self {
            inner_ptr,
            marker: PhantomData,
        }
    }

    /// Constructs a new `Gc<T>` whose finalizer is known to never resurrect dead allocations.
    ///
    /// # Safety
    ///
    /// Running [`Trace::run_finalizer`] on `value` must only decrement `Gc`/`Ephemeron` reference
    /// counts and must never resurrect any unreachable GC allocation.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub unsafe fn new_non_resurrecting(value: T) -> Self
    where
        T: Sized,
    {
        let inner_ptr = Allocator::alloc_gc_value_non_resurrecting(value);

        Self {
            inner_ptr,
            marker: PhantomData,
        }
    }

    /// Marks a freshly allocated `Gc<T>` as exempt from Phase 0.5 zero-RC pre-sweep and
    /// cascade-drop (so it may hold or be referenced by uncounted GC-graph edges) and exposes its
    /// `GcBox` pointer provenance so interior write barriers can access its `GcHeader` cleanly.
    #[doc(hidden)]
    #[inline]
    pub fn set_no_pre_sweep(this: &Self) {
        Self::set_no_pre_sweep_flags(this, false, false);
    }

    /// Marks this `Gc<T>` box with `NO_PRE_SWEEP_BIT` and optional `TRIVIAL_DROP_BIT` /
    /// `NO_COUNTED_EDGES_BIT` flags, exposing its address provenance.
    #[doc(hidden)]
    #[inline]
    pub fn set_no_pre_sweep_flags(this: &Self, trivial_drop: bool, no_counted_edges: bool) {
        let _ = this.inner_ptr.as_ptr().expose_provenance();
        // SAFETY: `this` is a live `Gc<T>`, so its header is valid.
        unsafe {
            this.inner_ptr
                .as_ref()
                .header
                .set_no_pre_sweep_flags(trivial_drop, no_counted_edges);
        }
    }

    /// Clears `TRIVIAL_DROP_BIT` on this `Gc<T>` box.
    #[doc(hidden)]
    #[inline]
    pub fn clear_trivial_drop(this: &Self) {
        // SAFETY: `this` is a live `Gc<T>`, so its header is valid.
        let header = unsafe { &this.inner_ptr.as_ref().header };
        header.clear_trivial_drop();
        if header.in_uncounted_list() {
            // SAFETY: Every `IN_UNCOUNTED_LIST_BIT` box lives in a live arena `Page`.
            unsafe { crate::arena::Arena::mark_nursery_non_trivial(this.inner_ptr.cast()) };
        }
    }

    /// Clears both `TRIVIAL_DROP_BIT` and `NO_COUNTED_EDGES_BIT` on this `Gc<T>` box, recording
    /// it in `EXTRA_COUNTED` if it resides in `uncounted_young`/`uncounted_old`.
    #[doc(hidden)]
    #[inline]
    pub fn clear_trivial_and_no_counted(this: &Self) {
        // SAFETY: `this` is a live `Gc<T>`, so its header is valid and `inner_ptr` carries full
        // `GcBox` provenance.
        let header = unsafe { &this.inner_ptr.as_ref().header };
        let need_record = header.clear_trivial_and_no_counted();
        if header.in_uncounted_list() {
            // SAFETY: Every `IN_UNCOUNTED_LIST_BIT` box lives in a live arena `Page`.
            unsafe { crate::arena::Arena::mark_nursery_non_trivial(this.inner_ptr.cast()) };
        }
        if need_record {
            // SAFETY: `this.inner_ptr` points to a live `IN_UNCOUNTED_LIST_BIT` box.
            unsafe { crate::record_extra_counted_cold(this.inner_ptr.as_ptr().cast::<u8>()) };
        }
    }

    /// Increments the underlying `GcBox` reference count directly.
    ///
    /// # Safety
    ///
    /// Caller must ensure `this` is live and balances the increment with a matching decrement or
    /// `Gc` drop.
    #[doc(hidden)]
    #[inline]
    pub unsafe fn inc_ref_raw(&self) {
        // SAFETY: Caller guarantees `self` is live.
        unsafe { GcBox::inc_ref_count_ptr(self.inner_ptr) };
    }

    /// Decrements the underlying `GcBox` reference count directly.
    ///
    /// # Safety
    ///
    /// Caller must own a counted reference to `self` and must not drop it again.
    #[doc(hidden)]
    #[inline]
    pub unsafe fn dec_ref_raw(&self) {
        // SAFETY: Caller owns a counted reference to `self`.
        unsafe { self.inner_ptr.as_ref().dec_ref_count() };
    }

    /// Constructs a new non-resurrecting `Gc<T>` that is exempt from Phase 0.5 zero-RC pre-sweep
    /// and cascade-drop, so uncounted GC-graph edges that still mark `T` during Phase 2 remain
    /// valid until full sweep.
    ///
    /// # Safety
    ///
    /// Same safety contract as [`Self::new_non_resurrecting`].
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub unsafe fn new_non_resurrecting_no_pre_sweep(value: T) -> Self
    where
        T: Sized,
    {
        let inner_ptr = Allocator::alloc_gc_value_non_resurrecting(value);
        // SAFETY: `inner_ptr` was just allocated into `strongs` as non-resurrecting; promoting
        // it directly to `old_strongs` with `NO_PRE_SWEEP_BIT` keeps it alive across minor
        // collections and Phase 0.5 pre-sweep even when referenced only by uncounted GC-graph
        // edges from old objects, while full Phase 2/3 mark-and-sweep still collects it.
        unsafe { Allocator::promote_fresh_to_old_no_pre_sweep(inner_ptr.cast()) };

        Self {
            inner_ptr,
            marker: PhantomData,
        }
    }

    /// Allocates a value and uninitialized trailing storage in a single arena slot.
    ///
    /// The trailing storage stays allocated until both the box and the lease are gone.
    /// Its owner is responsible for tracing and dropping any initialized contents.
    ///
    /// # Errors
    ///
    /// Returns the value back when the box and the storage together do not fit in an arena
    /// slot.
    #[inline]
    pub fn try_new_with_trailing_storage<S: 'static>(
        value: T,
    ) -> Result<(Self, crate::TrailingStorage<S>), T>
    where
        T: Sized,
    {
        crate::trailing::ExtendedBox::allocate(value).map(|(inner_ptr, storage)| {
            (
                Self {
                    inner_ptr,
                    marker: PhantomData,
                },
                storage,
            )
        })
    }

    /// Allocates a value and `bytes` bytes of uninitialized 8-byte-aligned trailing storage
    /// in a single arena slot.
    ///
    /// The trailing storage stays allocated until both the box and the lease are gone.
    /// Its owner is responsible for tracing and dropping any initialized contents.
    ///
    /// # Errors
    ///
    /// Returns the value back when the box and the requested trailing bytes together do not
    /// fit in an arena slot.
    #[inline]
    pub fn try_new_with_trailing_bytes(
        value: T,
        bytes: usize,
    ) -> Result<(Self, crate::RawTrailingStorage), T>
    where
        T: Sized,
    {
        crate::trailing::ExtendedBox::allocate_bytes(value, bytes, false).map(
            |(inner_ptr, storage)| {
                (
                    Self {
                        inner_ptr,
                        marker: PhantomData,
                    },
                    storage,
                )
            },
        )
    }

    /// Allocates a non-resurrecting value and `bytes` bytes of uninitialized 8-byte-aligned
    /// trailing storage in a single arena slot.
    ///
    /// # Errors
    ///
    /// Returns the value back when the box and the requested trailing bytes together do not
    /// fit in an arena slot.
    ///
    /// # Safety
    ///
    /// Running [`Trace::run_finalizer`] on `value` must only decrement `Gc`/`Ephemeron` reference
    /// counts and must never resurrect any unreachable GC allocation.
    #[doc(hidden)]
    #[inline]
    pub unsafe fn try_new_with_trailing_bytes_non_resurrecting(
        value: T,
        bytes: usize,
    ) -> Result<(Self, crate::RawTrailingStorage), T>
    where
        T: Sized,
    {
        crate::trailing::ExtendedBox::allocate_bytes(value, bytes, true).map(
            |(inner_ptr, storage)| {
                (
                    Self {
                        inner_ptr,
                        marker: PhantomData,
                    },
                    storage,
                )
            },
        )
    }

    /// Returns whether `T` plus `bytes` of 8-byte-aligned trailing storage fits in an arena slot.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn fits_trailing_bytes(bytes: usize) -> bool
    where
        T: Sized,
    {
        crate::trailing::ExtendedBox::<T>::fits_bytes(bytes)
    }

    /// Allocates a `Gc<T>` and initializes `T` directly into the allocation slot.
    ///
    /// Any garbage collection triggered by this allocation runs before `init` executes,
    /// regardless of whether `T` fits in the arena or is heap-boxed.
    ///
    /// # Safety
    ///
    /// - `init` must completely initialize `*dst` without panicking or invoking the collector.
    /// - When `non_resurrecting` is `true`, running [`Trace::run_finalizer`] on the resulting
    ///   value must never resurrect any unreachable GC allocation.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub unsafe fn new_init(non_resurrecting: bool, init: impl FnOnce(*mut T)) -> Self
    where
        T: Sized,
    {
        // SAFETY: Forwarded to caller's contract.
        let inner_ptr = unsafe { Allocator::alloc_gc_init(non_resurrecting, init) };
        Self {
            inner_ptr,
            marker: PhantomData,
        }
    }

    /// Allocates a non-resurrecting `Gc<T>` sharing GC vtable function pointers with `C` while
    /// keeping `T`'s own [`TypeId`].
    ///
    /// Any garbage collection triggered by this allocation runs before `init` executes,
    /// regardless of whether `T` fits in the arena or is heap-boxed.
    ///
    /// # Safety
    ///
    /// - `GcBox<T>` must have identical layout and GC trace/finalize/drop semantics to `GcBox<C>`,
    ///   and must be non-resurrecting.
    /// - `init` must completely initialize `*dst` without panicking or invoking the collector.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub unsafe fn new_init_canonical<C: Trace + 'static>(init: impl FnOnce(*mut T)) -> Self
    where
        T: Sized,
    {
        // SAFETY: Forwarded to caller's contract.
        let inner_ptr = unsafe { Allocator::alloc_gc_init_canonical::<T, C>(init) };
        Self {
            inner_ptr,
            marker: PhantomData,
        }
    }

    /// Allocates an arena slot with `bytes` of trailing storage and initializes `T` directly at
    /// its `*mut T` address.
    ///
    /// # Safety
    ///
    /// - [`Self::fits_trailing_bytes`]`(bytes)` must be `true`.
    /// - `init` must completely initialize `*dst` without panicking or invoking the collector.
    /// - When `non_resurrecting` is `true`, running [`Trace::run_finalizer`] on the resulting
    ///   value must never resurrect any unreachable GC allocation.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub unsafe fn new_with_trailing_bytes_init(
        bytes: usize,
        non_resurrecting: bool,
        init: impl FnOnce(*mut T, crate::RawTrailingStorage),
    ) -> Self
    where
        T: Sized,
    {
        // SAFETY: Forwarded to caller's contract.
        let inner_ptr = unsafe {
            crate::trailing::ExtendedBox::allocate_bytes_init(bytes, non_resurrecting, init)
        };
        Self {
            inner_ptr,
            marker: PhantomData,
        }
    }

    /// Allocates an arena slot with `bytes` of trailing storage and returns the raw box pointer,
    /// uninitialized value pointer, and trailing lease so callers can initialize fields directly
    /// without capturing them in a closure across allocation.
    ///
    /// # Safety
    ///
    /// - [`Self::fits_trailing_bytes`]`(bytes)` must be `true`.
    /// - Caller must completely initialize the returned `*mut T` without panicking or invoking
    ///   the collector before constructing a [`Gc`] via [`Self::from_raw_box`].
    /// - When `non_resurrecting` is `true`, running [`Trace::run_finalizer`] on the resulting
    ///   value must never resurrect any unreachable GC allocation.
    #[doc(hidden)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    #[must_use]
    pub unsafe fn alloc_with_trailing_bytes_uninit(
        bytes: usize,
        non_resurrecting: bool,
    ) -> (NonNull<GcBox<T>>, *mut T, crate::RawTrailingStorage)
    where
        T: Sized,
    {
        // SAFETY: Forwarded to caller's contract.
        unsafe { crate::trailing::ExtendedBox::allocate_bytes_uninit(bytes, non_resurrecting) }
    }

    /// Allocates a non-resurrecting extended arena slot sharing GC vtable function pointers with
    /// `C` while keeping `T`'s own [`TypeId`].
    ///
    /// # Safety
    ///
    /// - [`Self::fits_trailing_bytes`]`(bytes)` must be `true`.
    /// - `GcBox<T>` must have identical layout, trailing offsets, and GC trace/finalize/drop
    ///   semantics to `GcBox<C>`, and must be non-resurrecting.
    /// - Caller must completely initialize the returned `*mut T` without panicking or invoking
    ///   the collector before constructing a [`Gc`] via [`Self::from_raw_box`].
    #[doc(hidden)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    #[must_use]
    pub unsafe fn alloc_with_trailing_bytes_uninit_canonical<C: Trace + 'static>(
        bytes: usize,
    ) -> (NonNull<GcBox<T>>, *mut T, crate::RawTrailingStorage)
    where
        T: Sized,
    {
        // SAFETY: Forwarded to caller's contract.
        unsafe { crate::trailing::ExtendedBox::allocate_bytes_uninit_canonical::<C>(bytes) }
    }

    /// Wraps a fully initialized `NonNull<GcBox<T>>` returned by
    /// [`Self::alloc_with_trailing_bytes_uninit`].
    ///
    /// # Safety
    ///
    /// `inner_ptr` must come from [`Self::alloc_with_trailing_bytes_uninit`] and its value must
    /// be fully initialized.
    #[doc(hidden)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    #[must_use]
    pub const unsafe fn from_raw_box(inner_ptr: NonNull<GcBox<T>>) -> Self
    where
        T: Sized,
    {
        Self {
            inner_ptr,
            marker: PhantomData,
        }
    }

    /// Allocates an arena slot with `bytes` of trailing storage and constructs `T` in place.
    ///
    /// # Safety
    ///
    /// - [`Self::fits_trailing_bytes`]`(bytes)` must be `true`.
    /// - `build` must not panic or invoke the garbage collector.
    /// - When `non_resurrecting` is `true`, running [`Trace::run_finalizer`] on the resulting
    ///   value must never resurrect any unreachable GC allocation.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub unsafe fn new_with_trailing_bytes_in_place(
        bytes: usize,
        non_resurrecting: bool,
        build: impl FnOnce(crate::RawTrailingStorage) -> T,
    ) -> Self
    where
        T: Sized,
    {
        // SAFETY: Forwarded to caller's contract.
        let inner_ptr = unsafe {
            crate::trailing::ExtendedBox::allocate_bytes_in_place(bytes, non_resurrecting, build)
        };
        Self {
            inner_ptr,
            marker: PhantomData,
        }
    }

    /// Constructs a new `Gc<T>` while giving you a `WeakGc<T>` to the allocation, to allow
    /// constructing a T which holds a weak pointer to itself.
    ///
    /// Since the new `Gc<T>` is not fully-constructed until `Gc<T>::new_cyclic` returns, calling
    /// [`upgrade`][WeakGc::upgrade]  on the weak reference inside the closure will fail and result
    /// in a `None` value.
    #[must_use]
    pub fn new_cyclic<F>(data_fn: F) -> Self
    where
        F: FnOnce(&WeakGc<T>) -> T,
        T: Sized,
    {
        // SAFETY: The newly allocated ephemeron is only live here, meaning `Ephemeron` is the
        // sole owner of the allocation after passing it to `from_raw`, making this operation safe.
        let weak = unsafe {
            Ephemeron::from_raw(Allocator::alloc_ephemeron(EphemeronBox::new_empty())).into()
        };

        let gc = Self::new(data_fn(&weak));

        // SAFETY:
        // - `as_mut`: `weak` is properly initialized by `alloc_ephemeron` and cannot escape the
        //   `unsafe` block.
        // - `set_kv`: `weak` is a newly created `EphemeronBox`, meaning it isn't possible to
        //   collect it since `weak` is still live.
        unsafe { weak.inner().inner_ptr().as_mut().set(&gc, ()) }

        gc
    }

    /// Consumes the `Gc`, returning a wrapped raw pointer.
    ///
    /// To avoid a memory leak, the pointer must be converted back to a `Gc` using [`Gc::from_raw`].
    #[must_use]
    #[inline]
    pub fn into_raw(this: Self) -> NonNull<GcBox<T>> {
        let ptr = this.inner_ptr();
        std::mem::forget(this);
        ptr
    }

    /// Returns the raw pointer to the underlying [`GcBox`].
    #[inline]
    #[must_use]
    pub const fn as_raw(this: &Self) -> NonNull<GcBox<T>> {
        this.inner_ptr
    }

    /// Returns `true` if the two `Gc`s point to the same allocation.
    #[must_use]
    pub fn ptr_eq<U: Trace + ?Sized>(this: &Self, other: &Gc<U>) -> bool {
        std::ptr::addr_eq(this.inner(), other.inner())
    }

    /// Constructs a `Gc<T>` from a raw pointer.
    ///
    /// The raw pointer must have been returned by a previous call to [`Gc<U>::into_raw`][Gc::into_raw]
    /// where `U` must have the same size and alignment as `T`.
    ///
    /// # Safety
    ///
    /// This function is unsafe because improper use may lead to memory corruption, double-free,
    /// or misbehaviour of the garbage collector.
    #[must_use]
    #[inline]
    pub const unsafe fn from_raw(inner_ptr: NonNull<GcBox<T>>) -> Self {
        Self {
            inner_ptr,
            marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn as_erased_pointer(&self) -> GcErasedPointer {
        self.inner_ptr.cast()
    }

    /// Return the [`TypeId`] of the `T`.
    #[inline]
    #[must_use]
    pub fn type_id(this: &Self) -> TypeId {
        this.vtable().type_id()
    }

    /// Returns true if the inner type is the same as `T`.
    #[inline]
    #[must_use]
    pub fn is<U: Trace + 'static>(this: &Self) -> bool {
        Gc::type_id(this) == TypeId::of::<U>()
    }

    /// Returns [`Some`] reference to the inner value if it is of type `T`, or [`None`] if it isn’t.
    #[inline]
    #[must_use]
    pub fn downcast<U: Trace + 'static>(this: Self) -> Option<Gc<U>> {
        if !Gc::is::<U>(&this) {
            return None;
        }

        // SAFETY: We check that the type is correct above, so this is safe.
        Some(unsafe { Gc::cast_unchecked::<U>(this) })
    }

    /// Returns reference to the inner value of type `T`.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the cast is valid.
    #[inline]
    #[must_use]
    pub unsafe fn cast_unchecked<U: Trace + 'static>(this: Self) -> Gc<U> {
        let inner_ptr = this.inner_ptr.cast::<U>();
        core::mem::forget(this); // Prevents double free.
        Gc {
            inner_ptr: inner_ptr.cast(),
            marker: PhantomData,
        }
    }

    /// Returns reference to the inner value of type `T`.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the cast is valid.
    #[inline]
    #[must_use]
    pub unsafe fn cast_ref_unchecked<U: Trace + 'static>(this: &Self) -> &Gc<U> {
        // SAFETY: Casting a Gc<T> to a Gc<U> of any type is safe, as long as you don’t actually access it as a U.
        //         The correct functions for T will still be called during tracing, finalization, and dropping.
        unsafe { &(*(&raw const *this).cast::<Gc<U>>()) }
    }
}

impl<T: Trace + ?Sized> Gc<T> {
    #[inline]
    pub(crate) fn vtable(&self) -> &'static VTable {
        // SAFETY: The inner pointer is valid at all times.
        unsafe { self.inner_ptr.as_ref() }.vtable
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn inner_ptr(&self) -> NonNull<GcBox<T>> {
        debug_assert!(finalizer_safe());
        self.inner_ptr
    }

    #[inline]
    fn inner(&self) -> &GcBox<T> {
        // SAFETY: Please see Gc::inner_ptr()
        unsafe { self.inner_ptr().as_ref() }
    }
}

impl<T: Trace + ?Sized> Finalize for Gc<T> {
    #[inline]
    fn finalize(&self) {
        let node = self.as_erased_pointer();
        // SAFETY: A dead cycle can point to a previously dropped value.
        // Sweep keeps its header mapped until all edges are finalized.
        let header = unsafe { GcHeader::from_erased(&node) };
        if !header.try_dec_shared_ref_count()
            // SAFETY: This handle still owns the last reference being finalized.
            && !unsafe { crate::try_defer_final_decrement(node) }
        {
            header.dec_ref_count();
        }
    }
}

// SAFETY: `Gc` maintains it's own rootedness and implements all methods of
// Trace. It is not possible to root an already rooted `Gc` and vice versa.
unsafe impl<T: Trace + ?Sized> Trace for Gc<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        tracer.enqueue(self.as_erased_pointer());
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        self.inner().inc_non_root_count();
    }

    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
    }
}

impl<T: Trace + ?Sized> Clone for Gc<T> {
    #[inline]
    fn clone(&self) -> Self {
        let ptr = self.inner_ptr();
        // SAFETY: though `ptr` doesn't come from a `into_raw` call, it essentially does the same,
        // but it skips the call to `std::mem::forget` since we have a reference instead of an owned
        // value.
        unsafe {
            GcBox::inc_ref_count_ptr(ptr);
            Self::from_raw(ptr)
        }
    }
}

impl<T: Trace + ?Sized> Deref for Gc<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        self.inner().value()
    }
}

impl<T: Trace + ?Sized> Drop for Gc<T> {
    #[inline]
    fn drop(&mut self) {
        if finalizer_safe() {
            // SAFETY: `inner_ptr` is alive while a live `Gc` handle is being dropped outside sweep.
            unsafe {
                self.inner_ptr.as_ref().dec_ref_count();
            }
        }
    }
}

impl<T: Trace + Default> Default for Gc<T> {
    fn default() -> Self {
        Self::new(Default::default())
    }
}

#[allow(clippy::inline_always)]
impl<T: Trace + ?Sized + PartialEq> PartialEq for Gc<T> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Trace + ?Sized + Eq> Eq for Gc<T> {}

#[allow(clippy::inline_always)]
impl<T: Trace + ?Sized + PartialOrd> PartialOrd for Gc<T> {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (**self).partial_cmp(&**other)
    }

    #[inline(always)]
    fn lt(&self, other: &Self) -> bool {
        **self < **other
    }

    #[inline(always)]
    fn le(&self, other: &Self) -> bool {
        **self <= **other
    }

    #[inline(always)]
    fn gt(&self, other: &Self) -> bool {
        **self > **other
    }

    #[inline(always)]
    fn ge(&self, other: &Self) -> bool {
        **self >= **other
    }
}

impl<T: Trace + ?Sized + Ord> Ord for Gc<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (**self).cmp(&**other)
    }
}

impl<T: Trace + ?Sized + Hash> Hash for Gc<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

impl<T: Trace + ?Sized + Display> Display for Gc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt(&**self, f)
    }
}

impl<T: Trace + ?Sized + Debug> Debug for Gc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Debug::fmt(&**self, f)
    }
}

impl<T: Trace + ?Sized> fmt::Pointer for Gc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Pointer::fmt(&self.inner(), f)
    }
}

impl<T: Trace + ?Sized> std::borrow::Borrow<T> for Gc<T> {
    fn borrow(&self) -> &T {
        self
    }
}

impl<T: Trace + ?Sized> AsRef<T> for Gc<T> {
    fn as_ref(&self) -> &T {
        self
    }
}
