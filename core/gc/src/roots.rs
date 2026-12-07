use std::{cell::Cell, ptr};

use crate::{Trace, Tracer};

struct RootArea {
    previous: *const Self,
    roots: *const (),
    trace: unsafe fn(*const (), &mut Tracer),
}

thread_local! {
    static ACTIVE_ROOTS: Cell<*const RootArea> = const { Cell::new(ptr::null()) };
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
mod fast_roots {
    use super::RootArea;
    use std::{
        cell::{Cell, OnceCell},
        sync::atomic::{AtomicPtr, AtomicUsize, Ordering},
    };

    // 0 = unclaimed, 1 = transitioning, even non-zero = owning thread's `apple_thread_token()`.
    #[repr(C)]
    struct FastSlot {
        owner: AtomicUsize,
        ptr: AtomicPtr<Cell<*const RootArea>>,
    }

    static SLOT: FastSlot = FastSlot {
        owner: AtomicUsize::new(0),
        ptr: AtomicPtr::new(std::ptr::null_mut()),
    };

    struct Guard {
        token: usize,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if SLOT.owner.load(Ordering::Relaxed) == self.token {
                SLOT.ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
                SLOT.owner.store(0, Ordering::Release);
            }
        }
    }

    thread_local! {
        static UNREGISTER: OnceCell<Guard> = const { OnceCell::new() };
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn active_roots_ptr() -> *const Cell<*const RootArea> {
        let token = crate::apple_thread_token();
        if SLOT.owner.load(Ordering::Relaxed) == token {
            return SLOT.ptr.load(Ordering::Relaxed);
        }
        active_roots_ptr_slow(token)
    }

    #[cold]
    #[inline(never)]
    fn active_roots_ptr_slow(token: usize) -> *const Cell<*const RootArea> {
        super::ACTIVE_ROOTS.with(|active| {
            let ptr = std::ptr::from_ref(active);
            if SLOT.owner.load(Ordering::Relaxed) == 0 {
                // Only claim if `UNREGISTER` is still accessible (not torn down during thread exit).
                let _ = UNREGISTER.try_with(|cell| {
                    if cell.get().is_none()
                        && SLOT
                            .owner
                            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                            .is_ok()
                    {
                        SLOT.ptr.store(ptr.cast_mut(), Ordering::Relaxed);
                        cell.get_or_init(|| Guard { token });
                        SLOT.owner.store(token, Ordering::Release);
                    }
                });
            }
            ptr
        })
    }
}

struct Scope<'a> {
    active: &'a Cell<*const RootArea>,
    previous: *const RootArea,
}

impl Drop for Scope<'_> {
    #[inline]
    fn drop(&mut self) {
        self.active.set(self.previous);
    }
}

/// Trace a root area during any garbage collection that runs inside `operation`.
///
/// The area is scanned alongside reference-counted roots. It is never
/// finalized by the collector and its edges never contribute to heap
/// reference counts. The area's `Trace` implementation must be able to
/// trace all initialized slots whenever the operation can collect.
#[allow(clippy::inline_always)]
#[inline(always)]
pub fn with_roots<T: Trace, R>(roots: &T, operation: impl FnOnce() -> R) -> R {
    unsafe fn trace<T: Trace>(roots: *const (), tracer: &mut Tracer) {
        // SAFETY: the scope keeps the borrowed root area live.
        unsafe { T::trace(&*roots.cast::<T>(), tracer) };
    }

    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: `active_roots_ptr()` points to this thread's `const`-initialized
        // `ACTIVE_ROOTS` `Cell`, which remains valid for the entire duration of `with_roots`.
        let active = unsafe { &*fast_roots::active_roots_ptr() };
        let previous = active.get();
        let area = RootArea {
            previous,
            roots: ptr::from_ref(roots).cast(),
            trace: trace::<T>,
        };
        let _scope = Scope { active, previous };
        active.set(&raw const area);
        operation()
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
    {
        ACTIVE_ROOTS.with(|active| {
            let previous = active.get();
            let area = RootArea {
                previous,
                roots: ptr::from_ref(roots).cast(),
                trace: trace::<T>,
            };
            let _scope = Scope { active, previous };
            active.set(&raw const area);
            operation()
        })
    }
}

#[inline]
pub(crate) fn has_active_roots() -> bool {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    let area = {
        // SAFETY: `active_roots_ptr()` points to this thread's `ACTIVE_ROOTS` `Cell`.
        unsafe { &*fast_roots::active_roots_ptr() }.get()
    };
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
    let area = ACTIVE_ROOTS.with(Cell::get);
    !area.is_null()
}

pub(crate) fn enqueue(tracer: &mut Tracer) {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    let mut area = {
        // SAFETY: `active_roots_ptr()` points to this thread's `ACTIVE_ROOTS` `Cell`.
        unsafe { &*fast_roots::active_roots_ptr() }.get()
    };
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
    let mut area = ACTIVE_ROOTS.with(Cell::get);
    // SAFETY: registered areas are borrowed by with_roots on this thread.
    while let Some(current) = unsafe { area.as_ref() } {
        unsafe { (current.trace)(current.roots, tracer) };
        area = current.previous;
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::mem::ManuallyDrop;
    use std::rc::Rc;

    use crate::{BOA_GC, Collector, Finalize, Gc, Trace, Tracer, WeakGc, force_collect};

    use super::with_roots;

    struct Borrowed(ManuallyDrop<Gc<u32>>);

    impl Finalize for Borrowed {}

    // SAFETY: the test only traces pointers still owned by a handle or
    // retained from a preceding collection by the same active area.
    unsafe impl Trace for Borrowed {
        unsafe fn trace(&self, tracer: &mut Tracer) {
            unsafe { Trace::trace(&*self.0, tracer) };
        }

        unsafe fn trace_non_roots(&self) {}

        fn run_finalizer(&self) {}
    }

    #[test]
    fn scoped_roots_survive_minor_and_full_collection() {
        let outer = Gc::new(17);
        let inner = Gc::new(42);
        let weak_outer = WeakGc::new(&outer);
        let weak_inner = WeakGc::new(&inner);
        // SAFETY: each copy is traced only in its registered scope and has
        // no destructor. The owning handles stay live until registration.
        let outer_area = Borrowed(ManuallyDrop::new(unsafe {
            std::ptr::read(&raw const outer)
        }));
        let inner_area = Borrowed(ManuallyDrop::new(unsafe {
            std::ptr::read(&raw const inner)
        }));
        with_roots(&outer_area, || {
            drop(outer);
            with_roots(&inner_area, || {
                drop(inner);
                BOA_GC.with(|gc| Collector::collect(&mut gc.borrow_mut(), true, false));
                force_collect();
                assert_eq!(**outer_area.0, 17);
                assert_eq!(**inner_area.0, 42);
            });
            force_collect();
            assert!(weak_outer.upgrade().is_some());
            assert!(weak_inner.upgrade().is_none());
        });
        force_collect();
        assert!(weak_outer.upgrade().is_none());
    }

    struct DropCounter {
        value: u32,
        drops: Rc<Cell<u32>>,
        child: Option<Gc<Self>>,
    }

    impl Finalize for DropCounter {}

    unsafe impl Trace for DropCounter {
        unsafe fn trace(&self, tracer: &mut Tracer) {
            if let Some(child) = &self.child {
                unsafe { Trace::trace(child, tracer) };
            }
        }

        unsafe fn trace_non_roots(&self) {
            if let Some(child) = &self.child {
                unsafe { Trace::trace_non_roots(child) };
            }
        }

        fn run_finalizer(&self) {
            if let Some(child) = &self.child {
                Trace::run_finalizer(child);
            }
        }
    }

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    struct BorrowedCounter(ManuallyDrop<Gc<DropCounter>>);

    impl Finalize for BorrowedCounter {}

    unsafe impl Trace for BorrowedCounter {
        unsafe fn trace(&self, tracer: &mut Tracer) {
            unsafe { Trace::trace(&*self.0, tracer) };
        }

        unsafe fn trace_non_roots(&self) {}

        fn run_finalizer(&self) {}
    }

    #[test]
    fn scoped_roots_without_weak_handles_survive_full_collection() {
        let drops = Rc::new(Cell::new(0));
        let child = Gc::new(DropCounter {
            value: 99,
            drops: Rc::clone(&drops),
            child: None,
        });
        let parent = Gc::new(DropCounter {
            value: 7,
            drops: Rc::clone(&drops),
            child: Some(child),
        });
        // SAFETY: `parent_area` traces `parent` for the duration of `with_roots`
        // without incrementing its refcount (so `parent` has `ref_count == 0` once
        // `parent` is dropped, with no `WeakGc` pinning it).
        let parent_area = BorrowedCounter(ManuallyDrop::new(unsafe {
            std::ptr::read(&raw const parent)
        }));
        with_roots(&parent_area, || {
            drop(parent);
            // Promote `parent` and `child` to `old_strongs` via a minor GC.
            BOA_GC.with(|gc| Collector::collect(&mut gc.borrow_mut(), true, false));
            assert_eq!(drops.get(), 0);
            // Full collection must not pre-sweep `parent` before Phase 0 marks `with_roots`.
            force_collect();
            assert_eq!(drops.get(), 0);
            assert_eq!(parent_area.0.value, 7);
            assert_eq!(parent_area.0.child.as_ref().unwrap().value, 99);
            // Second full collection to confirm marks stayed consistent.
            force_collect();
            assert_eq!(drops.get(), 0);
        });
        force_collect();
        assert_eq!(drops.get(), 2);
    }
}
