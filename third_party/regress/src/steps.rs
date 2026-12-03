//! Lets the caller of a match stop it when it runs too long.
//!
//! The backtracking engine counts its steps. A step is one backtrack, or one
//! character that a single-character loop, an end-anchored loop or a
//! backreference scans. Every backtrack checks the count. When
//! [`STEP_CHECK_INTERVAL`] steps have run since the last report, it passes
//! them to the check that [`with_step_check`] installed for the thread, and so
//! does an executor when it is dropped. When the check returns `false`, the
//! match stops and reports no match, and so does every later match of the same
//! executor.
//!
//! An exponential match backtracks, so its steps grow with its work. The work
//! between two backtracks is a forward run, which takes time linear in the
//! length of the text, like the search for a start position.

/// The steps after which the next backtrack reports them to the step check.
pub const STEP_CHECK_INTERVAL: u32 = 4096;

#[cfg(feature = "std")]
mod installed {
    use core::cell::Cell;
    use core::ptr::NonNull;
    use core::sync::atomic::{AtomicUsize, Ordering};

    /// The calls of `with_step_check` that run on any thread. While there are
    /// none, a match skips the report of its last steps.
    static INSTALLED: AtomicUsize = AtomicUsize::new(0);

    type Check = dyn FnMut(u64) -> bool;

    std::thread_local! {
        static CHECK: Cell<Option<NonNull<Check>>> = const { Cell::new(None) };
    }

    /// Puts the previous check back when the call of `with_step_check` ends,
    /// also when it unwinds.
    struct Restore(Option<NonNull<Check>>);

    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = CHECK.try_with(|slot| slot.set(self.0));
        }
    }

    /// Counts a call of `with_step_check` in `INSTALLED` while it runs.
    struct Installed;

    impl Installed {
        fn new() -> Self {
            INSTALLED.fetch_add(1, Ordering::Relaxed);
            Self
        }
    }

    impl Drop for Installed {
        fn drop(&mut self) {
            INSTALLED.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Whether a check may be installed on this thread.
    #[inline]
    pub(crate) fn any_check_installed() -> bool {
        INSTALLED.load(Ordering::Relaxed) != 0
    }

    /// Runs `f`, and lets every match that `f` runs on this thread report its
    /// steps to `check`. See the module documentation.
    pub fn with_step_check<R>(check: &mut dyn FnMut(u64) -> bool, f: impl FnOnce() -> R) -> R {
        let _installed = Installed::new();
        let check = NonNull::from(check);
        // SAFETY: This only extends the lifetime bound of the trait object.
        // The pointer is in the slot only while `f` runs, because `Restore`
        // puts the previous value back before this function returns or
        // unwinds, and `check` is borrowed for all of that time.
        let check: NonNull<Check> = unsafe { core::mem::transmute(check) };
        let previous = CHECK.with(|slot| slot.replace(Some(check)));
        let _restore = Restore(previous);
        f()
    }

    /// Passes `steps` to the installed check. Returns `false` when the match
    /// must stop, and `true` when no check is installed.
    pub(crate) fn report(steps: u64) -> bool {
        CHECK
            .try_with(|slot| {
                // The check is out of the slot while it runs, so a match that
                // it starts itself cannot reach it a second time.
                let Some(mut check) = slot.take() else {
                    return true;
                };
                let _restore = Restore(Some(check));
                // SAFETY: `with_step_check` keeps the closure borrowed while
                // the pointer is in the slot (see there), and the pointer is
                // out of the slot now, so this is the only reference to it.
                unsafe { check.as_mut()(steps) }
            })
            .unwrap_or(true)
    }
}

#[cfg(feature = "std")]
pub use installed::with_step_check;

#[cfg(feature = "std")]
pub(crate) use installed::{any_check_installed, report};

/// Without `std` there is no way to install a check, so a match never stops.
#[cfg(not(feature = "std"))]
pub(crate) fn report(_steps: u64) -> bool {
    true
}

#[cfg(not(feature = "std"))]
pub(crate) fn any_check_installed() -> bool {
    false
}
