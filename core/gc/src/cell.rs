//! A garbage collected cell implementation

use crate::{
    Tracer,
    trace::{Finalize, Trace},
};
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::{
    cell::{Cell, UnsafeCell},
    cmp::Ordering,
    fmt::{self, Debug, Display},
    hash::Hash,
    ops::{Deref, DerefMut},
};

thread_local! {
    /// Count of live `GcRef` / `GcRefMut` guards on the current thread.
    ///
    /// While this count is zero, every `GcRefCell` reachable on this thread is
    /// guaranteed to have `BorrowState::Unused`, letting the optimizing JIT omit
    /// per-access `borrow == 0` checks once entry and native call boundaries are guarded.
    static ACTIVE_BORROWS: Cell<usize> = const { Cell::new(0) };

    /// Count of live `GcRefMut` (`BorrowState::Writing`) guards on the current thread.
    ///
    /// Automatic garbage collections (`Allocator::manage_state`) are deferred while this count
    /// is non-zero because `GcRefCell::trace` cannot inspect a mutably borrowed cell without
    /// violating Rust aliasing, which would leave uncounted GC edges inside `ObjectStorage` or
    /// `DenseElementVec` unmarked.
    static ACTIVE_MUT_BORROWS: Cell<usize> = const { Cell::new(0) };

    /// Nesting depth of active optimizing-JIT frames that rely on `ACTIVE_BORROWS == 0`.
    static ACTIVE_JIT_DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[cold]
#[inline(never)]
fn active_borrow_overflow() -> ! {
    panic!("GcRefCell active borrow counter overflowed")
}

#[inline]
fn inc_active_borrows() {
    ACTIVE_BORROWS.with(|count| {
        let current = count.get();
        if current == usize::MAX {
            active_borrow_overflow();
        }
        count.set(current + 1);
    });
}

#[inline]
fn dec_active_borrows() {
    ACTIVE_BORROWS.with(|count| {
        let current = count.get();
        debug_assert!(current > 0, "ACTIVE_BORROWS underflow");
        count.set(current - 1);
    });
}

#[inline]
fn inc_active_mut_borrows() {
    ACTIVE_MUT_BORROWS.with(|count| {
        let current = count.get();
        if current == usize::MAX {
            active_borrow_overflow();
        }
        count.set(current + 1);
    });
}

#[inline]
fn dec_active_mut_borrows() {
    ACTIVE_MUT_BORROWS.with(|count| {
        let current = count.get();
        debug_assert!(current > 0, "ACTIVE_MUT_BORROWS underflow");
        count.set(current - 1);
    });
}

/// Returns `true` if any `GcRefCell` mutable borrow (`BorrowState::Writing`) is currently active
/// on this thread.
#[inline]
pub(crate) fn has_active_mut_borrows() -> bool {
    ACTIVE_MUT_BORROWS.with(Cell::get) != 0
}

/// Returns the number of currently active `GcRefCell` borrows on this thread.
#[inline]
pub(crate) fn active_borrow_count() -> usize {
    ACTIVE_BORROWS.with(Cell::get)
}

/// Returns `true` if any `GcRefCell` borrow is currently active on this thread.
#[inline]
pub(crate) fn has_active_borrows() -> bool {
    active_borrow_count() != 0
}

/// Returns `true` if an optimizing JIT frame relying on `ACTIVE_BORROWS == 0` is active.
#[inline]
pub(crate) fn in_active_jit_frame() -> bool {
    ACTIVE_JIT_DEPTH.with(|depth| depth.get() != 0)
}

/// RAII scope marking an active optimizing-JIT invocation that assumes no `GcRefCell`
/// borrows are active on this thread.
#[doc(hidden)]
#[derive(Debug)]
pub struct JitBorrowScope {
    _private: (),
}

impl JitBorrowScope {
    #[inline]
    pub(crate) fn enter() -> Self {
        ACTIVE_JIT_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self { _private: () }
    }
}

impl Drop for JitBorrowScope {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_JIT_DEPTH.with(|depth| {
            let current = depth.get();
            debug_assert!(current > 0, "ACTIVE_JIT_DEPTH underflow");
            depth.set(current - 1);
        });
    }
}

/// RAII scope suspending `ACTIVE_JIT_DEPTH` across a call-out boundary from optimizing JIT
/// into arbitrary Rust/JS code (which validates `has_active_borrows()` before resuming JIT).
#[doc(hidden)]
#[derive(Debug)]
pub struct SuspendedJitBorrowScope {
    saved_depth: usize,
}

impl SuspendedJitBorrowScope {
    #[inline]
    pub(crate) fn suspend() -> Self {
        let saved_depth = ACTIVE_JIT_DEPTH.with(|depth| depth.replace(0));
        Self { saved_depth }
    }
}

impl Drop for SuspendedJitBorrowScope {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_JIT_DEPTH.with(|depth| depth.set(self.saved_depth));
    }
}

/// `BorrowFlag` represent the internal state of a `GcCell` and
/// keeps track of the number of current borrows.
#[derive(Copy, Clone)]
#[repr(transparent)]
struct BorrowFlag(u32);

/// `BorrowState` represents the various states of a `BorrowFlag`
///
///  - Reading: the value is currently being read/borrowed.
///  - Writing: the value is currently being written/borrowed mutably.
///  - Unused: the value is currently unrooted.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum BorrowState {
    Reading,
    Writing,
    Unused,
}

const WRITING: u32 = !0;
const UNUSED: u32 = 0;

/// The base borrow flag init is rooted, and has no outstanding borrows.
const BORROWFLAG_INIT: BorrowFlag = BorrowFlag(UNUSED);

impl BorrowFlag {
    /// Check the current `BorrowState` of `BorrowFlag`.
    #[inline]
    const fn borrowed(self) -> BorrowState {
        match self.0 {
            UNUSED => BorrowState::Unused,
            WRITING => BorrowState::Writing,
            _ => BorrowState::Reading,
        }
    }

    /// Set the `BorrowFlag`'s state to writing.
    #[inline]
    const fn set_writing(self) -> Self {
        Self(self.0 | WRITING)
    }

    /// Increments the counter for a new borrow.
    ///
    /// # Panic
    ///  - This method will panic if the current `BorrowState` is writing.
    ///  - This method will panic after incrementing if the borrow count overflows.
    #[inline]
    fn add_reading(self) -> Self {
        #[cold]
        #[inline(never)]
        fn borrow_overflow() -> ! {
            panic!("GcRefCell borrow count overflowed or cell is mutably borrowed")
        }

        if self.0 >= WRITING - 1 {
            borrow_overflow();
        }
        Self(self.0 + 1)
    }

    /// Decrements the counter to remove a borrow.
    #[inline]
    fn sub_reading(self) -> Self {
        debug_assert_eq!(self.borrowed(), BorrowState::Reading);
        Self(self.0 - 1)
    }
}

impl Debug for BorrowFlag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BorrowFlag")
            .field("State", &self.borrowed())
            .finish()
    }
}

/// A mutable memory location with dynamically checked borrow rules
/// that can be used inside of a garbage-collected pointer.
///
/// This object is a `RefCell` that can be used inside of a `Gc<T>`.
#[repr(C)]
pub struct GcRefCell<T: ?Sized + 'static> {
    tag: Cell<u32>,
    borrow: Cell<BorrowFlag>,
    cell: UnsafeCell<T>,
}

impl<T> GcRefCell<T> {
    #[doc(hidden)]
    pub const TAG_OFFSET: usize = std::mem::offset_of!(Self, tag);
    #[doc(hidden)]
    pub const BORROW_OFFSET: usize = std::mem::offset_of!(Self, borrow);
    #[doc(hidden)]
    pub const VALUE_OFFSET: usize = std::mem::offset_of!(Self, cell);
    #[doc(hidden)]
    pub const UNBORROWED: u32 = UNUSED;

    /// Creates a new `GcCell` containing `value`.
    #[inline]
    pub const fn new(value: T) -> Self {
        Self::new_with_tag(0, value)
    }

    /// Creates a new `GcRefCell` containing `value` with an inline 32-bit `tag`
    /// packed alongside the borrow flag in the cell header.
    #[doc(hidden)]
    #[inline]
    pub const fn new_with_tag(tag: u32, value: T) -> Self {
        Self {
            tag: Cell::new(tag),
            borrow: Cell::new(BORROWFLAG_INIT),
            cell: UnsafeCell::new(value),
        }
    }

    /// Initializes the tag and borrow flag of an uninitialized `GcRefCell<T>` at `dst` and
    /// returns a raw pointer to its uninitialized inner `T` slot.
    ///
    /// # Safety
    ///
    /// `dst` must point to properly aligned, writable memory for a `GcRefCell<T>`.
    #[doc(hidden)]
    #[inline]
    pub unsafe fn init_tag_borrow_and_value_ptr(dst: *mut Self, tag: u32) -> *mut T {
        // SAFETY: Caller guarantees `dst` is valid for writes of `GcRefCell<T>`.
        unsafe {
            std::ptr::addr_of_mut!((*dst).tag).write(Cell::new(tag));
            std::ptr::addr_of_mut!((*dst).borrow).write(Cell::new(BORROWFLAG_INIT));
            std::ptr::addr_of_mut!((*dst).cell).cast::<T>()
        }
    }

    /// Consumes the `GcCell`, returning the wrapped value.
    #[inline]
    pub fn into_inner(self) -> T {
        self.cell.into_inner()
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn panic_borrow_error(e: BorrowError) -> ! {
    panic!("{e}")
}

#[cold]
#[inline(never)]
#[track_caller]
fn panic_borrow_mut_error(e: BorrowMutError) -> ! {
    panic!("{e}")
}

impl<T: ?Sized> GcRefCell<T> {
    /// Returns the inline 32-bit tag packed alongside the borrow flag.
    #[doc(hidden)]
    #[inline]
    pub fn tag(&self) -> u32 {
        self.tag.get()
    }

    /// Updates the inline 32-bit tag packed alongside the borrow flag.
    #[doc(hidden)]
    #[inline]
    pub fn set_tag(&self, tag: u32) {
        self.tag.set(tag);
    }

    /// Returns a mutable reference to the underlying data.
    ///
    /// Because this call borrows the `GcRefCell` mutably, no dynamic borrow check is needed.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.cell.get_mut()
    }

    /// Returns a raw pointer to the underlying data in this cell.
    #[inline]
    pub const fn as_ptr(&self) -> *mut T {
        self.cell.get()
    }

    /// Returns `true` when this cell has no active shared or mutable borrows.
    #[doc(hidden)]
    #[inline]
    pub fn is_unborrowed(&self) -> bool {
        self.borrow.get().0 == UNUSED
    }

    /// Immutably borrows the wrapped value.
    ///
    /// The borrow lasts until the returned `GcCellRef` exits scope.
    /// Multiple immutable borrows can be taken out at the same time.
    ///
    /// # Panics
    ///
    /// Panics if the value is currently mutably borrowed.
    #[inline]
    #[track_caller]
    pub fn borrow(&self) -> GcRef<'_, T> {
        match self.try_borrow() {
            Ok(value) => value,
            Err(e) => panic_borrow_error(e),
        }
    }

    /// Mutably borrows the wrapped value.
    ///
    /// The borrow lasts until the returned `GcCellRefMut` exits scope.
    /// The value cannot be borrowed while this borrow is active.
    ///
    /// # Panics
    ///
    /// Panics if the value is currently borrowed.
    #[inline]
    #[track_caller]
    pub fn borrow_mut(&self) -> GcRefMut<'_, T> {
        match self.try_borrow_mut() {
            Ok(value) => value,
            Err(e) => panic_borrow_mut_error(e),
        }
    }

    /// Immutably borrows the wrapped value, returning an error if the value is currently mutably
    /// borrowed.
    ///
    /// The borrow lasts until the returned `GcCellRef` exits scope. Multiple immutable borrows can be
    /// taken out at the same time.
    ///
    /// This is the non-panicking variant of [`borrow`](#method.borrow).
    ///
    /// # Errors
    ///
    /// Returns an `Err` if the value is currently mutably borrowed.
    #[inline]
    pub fn try_borrow(&self) -> Result<GcRef<'_, T>, BorrowError> {
        let borrow = self.borrow.get();
        if borrow.0 >= WRITING - 1 {
            return Err(BorrowError);
        }
        self.borrow.set(BorrowFlag(borrow.0 + 1));
        inc_active_borrows();

        // SAFETY: calling value on a rooted value may cause Undefined Behavior
        unsafe {
            Ok(GcRef {
                borrow: BorrowGcRef {
                    borrow: &self.borrow,
                },
                value: NonNull::new_unchecked(self.cell.get()),
            })
        }
    }

    /// Reads the wrapped value without recording a borrow, returning an error if the value is
    /// currently mutably borrowed.
    ///
    /// A normal [`try_borrow`](Self::try_borrow) adds one to the borrow count and subtracts it
    /// again on drop, which is two writes and a call. This method only reads the borrow flag.
    /// It does not stop a mutable borrow from starting later, so the caller must.
    ///
    /// # Safety
    ///
    /// While the returned reference is in use, all of these must stay true:
    /// - No mutable borrow of this cell starts: no [`borrow_mut`](Self::borrow_mut) or
    ///   [`try_borrow_mut`](Self::try_borrow_mut), also not through a wrapper such as
    ///   `JsObject::borrow_mut`. This means that no code runs that could do it. JavaScript, a
    ///   native function, a getter, a proxy trap and a finalizer can all do it. A function that
    ///   only moves values and changes reference counts cannot.
    /// - The cell is not freed. The caller must hold a strong reference to the `Gc` that
    ///   owns the cell, and no code may run that could drop it.
    ///
    /// A collection does not break these rules by itself. It reads the borrow flag, as
    /// `Trace` does for every cell, and it does not move or write the value.
    ///
    /// # Errors
    ///
    /// Returns an `Err` if the value is currently mutably borrowed.
    #[inline]
    pub unsafe fn try_borrow_unguarded(&self) -> Result<&T, BorrowError> {
        if self.borrow.get().borrowed() == BorrowState::Writing {
            return Err(BorrowError);
        }
        // SAFETY: No mutable borrow exists now, and the caller keeps it that way.
        Ok(unsafe { &*self.cell.get() })
    }

    /// Mutably borrows the wrapped value, returning an error if the value is currently borrowed.
    ///
    /// The borrow lasts until the returned `GcCellRefMut` exits scope.
    /// The value cannot be borrowed while this borrow is active.
    ///
    /// This is the non-panicking variant of [`borrow_mut`](#method.borrow_mut).
    ///
    /// # Errors
    ///
    /// Returns an `Err` if the value is currently borrowed.
    #[inline]
    pub fn try_borrow_mut(&self) -> Result<GcRefMut<'_, T>, BorrowMutError> {
        let borrow = self.borrow.get();
        if borrow.0 != UNUSED {
            return Err(BorrowMutError);
        }
        self.borrow.set(borrow.set_writing());
        inc_active_borrows();
        inc_active_mut_borrows();

        // SAFETY: This is safe as the value is rooted if it was not previously rooted,
        // so it cannot be dropped.
        unsafe {
            Ok(GcRefMut {
                borrow: BorrowGcRefMut {
                    borrow: &self.borrow,
                },
                value: NonNull::new_unchecked(self.cell.get()),
                marker: PhantomData,
            })
        }
    }
}

/// An error returned by [`GcCell::try_borrow`](struct.GcCell.html#method.try_borrow).
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Default, Hash)]
pub struct BorrowError;

impl Display for BorrowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt("GcCell<T> already mutably borrowed", f)
    }
}

/// An error returned by [`GcCell::try_borrow_mut`](struct.GcCell.html#method.try_borrow_mut).
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Default, Hash)]
pub struct BorrowMutError;

impl Display for BorrowMutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt("GcCell<T> already borrowed", f)
    }
}

impl<T: Trace + ?Sized> Finalize for GcRefCell<T> {}

// SAFETY: GcCell maintains its own BorrowState and rootedness. GcCell's implementation
// focuses on only continuing Trace-based methods while the cell state is not written.
// Implementing a Trace while the cell is being written to or incorrectly implementing Trace
// on GcCell's value may cause Undefined Behavior
unsafe impl<T: Trace + ?Sized> Trace for GcRefCell<T> {
    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        match self.borrow.get().borrowed() {
            BorrowState::Writing => (),
            // SAFETY: Please see GcCell's Trace impl Safety note.
            _ => unsafe { (*self.cell.get()).trace(tracer) },
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        match self.borrow.get().borrowed() {
            BorrowState::Writing => (),
            // SAFETY: Please see GcCell's Trace impl Safety note.
            _ => unsafe { (*self.cell.get()).trace_non_roots() },
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        match self.borrow.get().borrowed() {
            BorrowState::Writing => (),
            // SAFETY: Please see GcCell's Trace impl Safety note.
            _ => unsafe { (*self.cell.get()).run_finalizer() },
        }
    }
}

struct BorrowGcRef<'a> {
    borrow: &'a Cell<BorrowFlag>,
}

impl Drop for BorrowGcRef<'_> {
    #[inline]
    fn drop(&mut self) {
        self.borrow.set(self.borrow.get().sub_reading());
        dec_active_borrows();
    }
}

impl Clone for BorrowGcRef<'_> {
    #[inline]
    fn clone(&self) -> Self {
        self.borrow.set(self.borrow.get().add_reading());
        inc_active_borrows();
        BorrowGcRef {
            borrow: self.borrow,
        }
    }
}

/// A wrapper type for an immutably borrowed value from a `GcCell<T>`.
pub struct GcRef<'a, T: ?Sized + 'static> {
    value: NonNull<T>,
    borrow: BorrowGcRef<'a>,
}

impl<'a, T: ?Sized> GcRef<'a, T> {
    /// Casts to a `GcRef` of another type.
    ///
    /// # Safety
    /// * The caller must ensure that `T` can be safely cast to `U`.
    #[must_use]
    #[inline]
    pub unsafe fn cast<U>(orig: Self) -> GcRef<'a, U> {
        let value = orig.value.cast::<U>();

        GcRef {
            borrow: orig.borrow,
            value,
        }
    }

    /// Copies a `GcCellRef`.
    ///
    /// The `GcCell` is already immutably borrowed, so this cannot fail.
    ///
    /// This is an associated function that needs to be used as
    /// `GcCellRef::clone(...)`. A `Clone` implementation or a method
    /// would interfere with the use of `c.borrow().clone()` to clone
    /// the contents of a `GcCell`.
    #[allow(clippy::should_implement_trait)]
    #[must_use]
    pub fn clone(orig: &GcRef<'a, T>) -> GcRef<'a, T> {
        GcRef {
            borrow: orig.borrow.clone(),
            value: orig.value,
        }
    }

    /// Tries to make a new `GcCellRef` from a component of the borrowed data, returning `None`
    /// if the mapping function returns `None`.
    ///
    /// The `GcCell` is already immutably borrowed, so this cannot fail.
    ///
    /// This is an associated function that needs to be used as `GcCellRef::try_map(...)`.
    /// A method would interfere with methods of the same name on the contents
    /// of a `GcCellRef` used through `Deref`.
    pub fn try_map<U, F>(orig: Self, f: F) -> Option<GcRef<'a, U>>
    where
        U: ?Sized,
        F: FnOnce(&T) -> Option<&U>,
    {
        let value = NonNull::from(f(&*orig)?);

        let ret = GcRef {
            borrow: orig.borrow,
            value,
        };

        Some(ret)
    }

    /// Makes a new `GcCellRef` from a component of the borrowed data.
    ///
    /// The `GcCell` is already immutably borrowed, so this cannot fail.
    ///
    /// This is an associated function that needs to be used as `GcCellRef::map(...)`.
    /// A method would interfere with methods of the same name on the contents
    /// of a `GcCellRef` used through `Deref`.
    #[inline]
    pub fn map<U, F>(orig: Self, f: F) -> GcRef<'a, U>
    where
        U: ?Sized,
        F: FnOnce(&T) -> &U,
    {
        let value = NonNull::from(f(&*orig));

        GcRef {
            borrow: orig.borrow,
            value,
        }
    }

    /// Splits a `GcCellRef` into multiple `GcCellRef`s for different components of the borrowed data.
    ///
    /// The `GcCell` is already immutably borrowed, so this cannot fail.
    ///
    /// This is an associated function that needs to be used as `GcCellRef::map_split(...)`.
    /// A method would interfere with methods of the same name on the contents of a `GcCellRef` used through `Deref`.
    pub fn map_split<U, V, F>(orig: Self, f: F) -> (GcRef<'a, U>, GcRef<'a, V>)
    where
        U: ?Sized,
        V: ?Sized,
        F: FnOnce(&T) -> (&U, &V),
    {
        let (a, b) = f(&*orig);
        let borrow = orig.borrow.clone();

        (
            GcRef {
                borrow,
                value: NonNull::from(a),
            },
            GcRef {
                value: NonNull::from(b),
                borrow: orig.borrow,
            },
        )
    }
}

impl<T: ?Sized> Deref for GcRef<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        unsafe { self.value.as_ref() }
    }
}

impl<T: ?Sized + Debug> Debug for GcRef<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Debug::fmt(&**self, f)
    }
}

impl<T: ?Sized + Display> Display for GcRef<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt(&**self, f)
    }
}

struct BorrowGcRefMut<'a> {
    borrow: &'a Cell<BorrowFlag>,
}

impl Drop for BorrowGcRefMut<'_> {
    #[inline]
    fn drop(&mut self) {
        debug_assert_eq!(self.borrow.get().borrowed(), BorrowState::Writing);
        self.borrow.set(BorrowFlag(UNUSED));
        dec_active_mut_borrows();
        dec_active_borrows();
    }
}

/// A wrapper type for a mutably borrowed value from a `GcCell<T>`.
pub struct GcRefMut<'a, T: ?Sized> {
    // NB: we use a pointer instead of `&'a mut U` to avoid `noalias` violations, because
    // a `GcRefMut` argument doesn't hold exclusivity for its whole scope, only until it
    // drops.
    value: NonNull<T>,
    borrow: BorrowGcRefMut<'a>,
    // `NonNull` is covariant over `T`, so we need to reintroduce invariance.
    marker: PhantomData<&'a mut T>,
}

impl<'a, T: ?Sized> GcRefMut<'a, T> {
    /// Casts to a `GcRefMut` of another type.
    ///
    /// # Safety
    /// * The caller must ensure that `U` can be safely cast to `V`.
    #[inline]
    #[must_use]
    pub unsafe fn cast<V>(orig: Self) -> GcRefMut<'a, V> {
        let value = orig.value.cast::<V>();

        GcRefMut {
            borrow: orig.borrow,
            value,
            marker: PhantomData,
        }
    }

    /// Tries to make a new `GcCellRefMut` for a component of the borrowed data, returning `None`
    /// if the mapping function returns `None`.
    ///
    /// The `GcCellRefMut` is already mutably borrowed, so this cannot fail.
    ///
    /// This is an associated function that needs to be used as
    /// `GcCellRefMut::map(...)`. A method would interfere with methods of the same
    /// name on the contents of a `GcCell` used through `Deref`.
    #[inline]
    pub fn try_map<V, F>(mut orig: GcRefMut<'a, T>, f: F) -> Option<GcRefMut<'a, V>>
    where
        V: ?Sized,
        F: FnOnce(&mut T) -> Option<&mut V>,
    {
        let value = NonNull::from(f(&mut *orig)?);

        let ret = GcRefMut {
            borrow: orig.borrow,
            value,
            marker: PhantomData,
        };

        Some(ret)
    }

    /// Makes a new `GcCellRefMut` for a component of the borrowed data, e.g., an enum
    /// variant.
    ///
    /// The `GcCellRefMut` is already mutably borrowed, so this cannot fail.
    ///
    /// This is an associated function that needs to be used as
    /// `GcCellRefMut::map(...)`. A method would interfere with methods of the same
    /// name on the contents of a `GcCell` used through `Deref`.
    #[inline]
    pub fn map<V, F>(mut orig: Self, f: F) -> GcRefMut<'a, V>
    where
        V: ?Sized,
        F: FnOnce(&mut T) -> &mut V,
    {
        let value = NonNull::from(f(&mut *orig));

        GcRefMut {
            borrow: orig.borrow,
            value,
            marker: PhantomData,
        }
    }
}

impl<T: ?Sized> Deref for GcRefMut<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: the value is accessible as long as we hold our borrow.
        unsafe { self.value.as_ref() }
    }
}

impl<T: ?Sized> DerefMut for GcRefMut<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: the value is accessible as long as we hold our borrow.
        unsafe { self.value.as_mut() }
    }
}

impl<T: Debug + ?Sized> Debug for GcRefMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Debug::fmt(&**self, f)
    }
}

impl<T: Display + ?Sized> Display for GcRefMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt(&**self, f)
    }
}

// SAFETY: GcCell<T> tracks it's `BorrowState` is `Writing`
unsafe impl<T: ?Sized + Send> Send for GcRefCell<T> {}

impl<T: Trace + Clone> Clone for GcRefCell<T> {
    fn clone(&self) -> Self {
        Self::new_with_tag(self.tag.get(), self.borrow().clone())
    }
}

impl<T: Default> Default for GcRefCell<T> {
    fn default() -> Self {
        Self::new(Default::default())
    }
}

#[allow(clippy::inline_always)]
impl<T: ?Sized + PartialEq> PartialEq for GcRefCell<T> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        *self.borrow() == *other.borrow()
    }
}

impl<T: ?Sized + Eq> Eq for GcRefCell<T> {}

#[allow(clippy::inline_always)]
impl<T: ?Sized + PartialOrd> PartialOrd for GcRefCell<T> {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (*self.borrow()).partial_cmp(&*other.borrow())
    }

    #[inline(always)]
    fn lt(&self, other: &Self) -> bool {
        *self.borrow() < *other.borrow()
    }

    #[inline(always)]
    fn le(&self, other: &Self) -> bool {
        *self.borrow() <= *other.borrow()
    }

    #[inline(always)]
    fn gt(&self, other: &Self) -> bool {
        *self.borrow() > *other.borrow()
    }

    #[inline(always)]
    fn ge(&self, other: &Self) -> bool {
        *self.borrow() >= *other.borrow()
    }
}

impl<T: ?Sized + Ord> Ord for GcRefCell<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (*self.borrow()).cmp(&*other.borrow())
    }
}

impl<T: ?Sized + Debug> Debug for GcRefCell<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.borrow.get().borrowed() {
            BorrowState::Unused | BorrowState::Reading => f
                .debug_struct("GcCell")
                .field("flags", &self.borrow.get())
                .field("value", &self.borrow())
                .finish_non_exhaustive(),
            BorrowState::Writing => f
                .debug_struct("GcCell")
                .field("flags", &self.borrow.get())
                .field("value", &"<borrowed>")
                .finish_non_exhaustive(),
        }
    }
}
