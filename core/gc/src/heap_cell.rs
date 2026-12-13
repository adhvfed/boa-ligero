use std::{
    cell::{Cell, UnsafeCell},
    ops::{Deref, DerefMut},
};

/// Protects the thread-local heap from reentrant operations. The allocator can use an
/// unguarded access when it only touches reserved storage and cannot call back into the heap.
#[repr(C)]
pub(crate) struct HeapCell<T> {
    borrowed: Cell<bool>,
    value: UnsafeCell<T>,
}

impl<T> HeapCell<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self {
            borrowed: Cell::new(false),
            value: UnsafeCell::new(value),
        }
    }

    #[inline]
    #[track_caller]
    pub(crate) fn borrow(&self) -> HeapBorrow<'_, T> {
        self.borrow_mut()
    }

    #[inline]
    #[track_caller]
    pub(crate) fn borrow_mut(&self) -> HeapBorrow<'_, T> {
        self.try_borrow_mut().expect("collector already borrowed")
    }

    #[inline]
    pub(crate) fn try_borrow_mut(&self) -> Option<HeapBorrow<'_, T>> {
        if self.borrowed.replace(true) {
            return None;
        }
        Some(HeapBorrow { cell: self })
    }

    /// Temporarily accesses the heap if no guarded borrow is active.
    ///
    /// # Safety
    /// The callback must neither reenter the heap cell nor call code that can do so.
    #[inline]
    pub(crate) unsafe fn try_with_unchecked<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        if self.borrowed.get() {
            return None;
        }
        // SAFETY: There is no outstanding guarded borrow and the caller excludes reentrancy
        // for the entire lifetime of this exclusive reference.
        Some(f(unsafe { &mut *self.value.get() }))
    }

    /// Returns a raw pointer to the inner value if no guarded borrow is active.
    #[inline]
    pub(crate) fn value_ptr_if_unborrowed(&self) -> *mut T {
        if self.borrowed.get() {
            std::ptr::null_mut()
        } else {
            self.value.get()
        }
    }
}

pub(crate) struct HeapBorrow<'a, T> {
    cell: &'a HeapCell<T>,
}

impl<T> Deref for HeapBorrow<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: This guard owns the only active borrow.
        unsafe { &*self.cell.value.get() }
    }
}

impl<T> DerefMut for HeapBorrow<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: This guard owns the only active borrow and is mutably borrowed.
        unsafe { &mut *self.cell.value.get() }
    }
}

impl<T> Drop for HeapBorrow<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.cell.borrowed.set(false);
    }
}
