//! A flag that another thread sets to stop the script that a context runs.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// Stops the script that a [`Context`](crate::Context) runs, from any thread.
///
/// Get it with [`Context::interrupt_handle`](crate::Context::interrupt_handle)
/// and keep a clone on another thread, for example in a watchdog. After
/// [`InterruptHandle::interrupt`], the context ends the run with
/// [`EngineError::Interrupted`](crate::error::EngineError::Interrupted) at its
/// next check, which a script cannot catch. The context checks where it
/// checks its execution deadline: every 128 instructions, in the long loops of
/// built-ins and in the matching of regular expressions.
///
/// The flag stays set until [`InterruptHandle::clear`], so every run of the
/// context stops until then.
#[derive(Debug, Clone, Default)]
pub struct InterruptHandle {
    flag: Arc<AtomicBool>,
}

impl InterruptHandle {
    /// Asks the context to stop at its next check.
    pub fn interrupt(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    /// Lets the context run again.
    pub fn clear(&self) {
        self.flag.store(false, Ordering::Relaxed);
    }

    /// Whether the context stops at its next check.
    #[must_use]
    pub fn is_interrupted(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }
}
