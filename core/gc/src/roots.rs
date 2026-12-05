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
    static OWNER: AtomicUsize = AtomicUsize::new(0);
    static PTR: AtomicPtr<Cell<*const RootArea>> = AtomicPtr::new(std::ptr::null_mut());

    struct Guard {
        token: usize,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if OWNER.load(Ordering::Relaxed) == self.token {
                PTR.store(std::ptr::null_mut(), Ordering::Relaxed);
                OWNER.store(0, Ordering::Release);
            }
        }
    }

    thread_local! {
        static UNREGISTER: OnceCell<Guard> = const { OnceCell::new() };
    }

    #[inline]
    pub(super) fn with_active_roots<R>(f: impl FnOnce(&Cell<*const RootArea>) -> R) -> R {
        let token = crate::apple_thread_token();
        if OWNER.load(Ordering::Relaxed) == token {
            let ptr = PTR.load(Ordering::Relaxed);
            // SAFETY: `OWNER == token` guarantees this is the owning thread and its `UNREGISTER`
            // guard has not been dropped yet, so `ACTIVE_ROOTS` is alive at `ptr`.
            return f(unsafe { &*ptr });
        }
        with_active_roots_slow(token, f)
    }

    #[cold]
    #[inline(never)]
    fn with_active_roots_slow<R>(token: usize, f: impl FnOnce(&Cell<*const RootArea>) -> R) -> R {
        super::ACTIVE_ROOTS.with(|active| {
            if OWNER.load(Ordering::Relaxed) == 0 {
                // Only claim if `UNREGISTER` is still accessible (not torn down during thread exit).
                let _ = UNREGISTER.try_with(|cell| {
                    if cell.get().is_none()
                        && OWNER
                            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                            .is_ok()
                    {
                        PTR.store(std::ptr::from_ref(active).cast_mut(), Ordering::Relaxed);
                        cell.get_or_init(|| Guard { token });
                        OWNER.store(token, Ordering::Release);
                    }
                });
            }
            f(active)
        })
    }
}

#[inline]
fn with_active_roots<R>(f: impl FnOnce(&Cell<*const RootArea>) -> R) -> R {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    {
        fast_roots::with_active_roots(f)
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
    {
        ACTIVE_ROOTS.with(f)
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
#[inline]
pub fn with_roots<T: Trace, R>(roots: &T, operation: impl FnOnce() -> R) -> R {
    unsafe fn trace<T: Trace>(roots: *const (), tracer: &mut Tracer) {
        // SAFETY: the scope keeps the borrowed root area live.
        unsafe { T::trace(&*roots.cast::<T>(), tracer) };
    }

    with_active_roots(|active| {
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

pub(crate) fn enqueue(tracer: &mut Tracer) {
    let mut area = with_active_roots(Cell::get);
    // SAFETY: registered areas are borrowed by with_roots on this thread.
    while let Some(current) = unsafe { area.as_ref() } {
        unsafe { (current.trace)(current.roots, tracer) };
        area = current.previous;
    }
}

#[cfg(test)]
mod tests {
    use std::mem::ManuallyDrop;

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
}
