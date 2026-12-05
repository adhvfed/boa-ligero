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

struct Scope(*const RootArea);

impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE_ROOTS.with(|active| active.set(self.0));
    }
}

/// Trace a root area during any garbage collection that runs inside `operation`.
///
/// The area is scanned alongside reference-counted roots. It is never
/// finalized by the collector and its edges never contribute to heap
/// reference counts. The area's `Trace` implementation must be able to
/// trace all initialized slots whenever the operation can collect.
pub fn with_roots<T: Trace, R>(roots: &T, operation: impl FnOnce() -> R) -> R {
    unsafe fn trace<T: Trace>(roots: *const (), tracer: &mut Tracer) {
        // SAFETY: the scope keeps the borrowed root area live.
        unsafe { T::trace(&*roots.cast::<T>(), tracer) };
    }

    let area = RootArea {
        previous: ACTIVE_ROOTS.with(Cell::get),
        roots: ptr::from_ref(roots).cast(),
        trace: trace::<T>,
    };
    let _scope = Scope(area.previous);
    ACTIVE_ROOTS.with(|active| active.set(&raw const area));
    operation()
}

pub(crate) fn enqueue(tracer: &mut Tracer) {
    let mut area = ACTIVE_ROOTS.with(Cell::get);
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
