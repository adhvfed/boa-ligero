//! Lets the caller of a match stop it when it runs too long.
//!
//! The backtracking engine counts its steps. A character that a
//! single-character loop, an end-anchored loop or a backreference scans is
//! one step. A backtrack is [`BACKTRACK_STEPS`] steps, because restoring the
//! state of the match costs about as much as scanning that many characters.
//! Every backtrack checks the count. When
//! [`STEP_CHECK_INTERVAL`] steps have run since the last report, it passes
//! them to the check that the caller passed to the match. When the check
//! returns `false`, the match stops and reports no match, and so does every
//! later match of the same executor.
//!
//! An exponential match backtracks, so its steps grow with its work. The work
//! between two backtracks is a forward run, which takes time linear in the
//! length of the text, like the search for a start position.

/// The steps after which the next backtrack reports them to the step check.
pub const STEP_CHECK_INTERVAL: u32 = 4096;

/// The steps that one backtrack counts as.
pub const BACKTRACK_STEPS: isize = 16;

/// The step check of a match.
///
/// The match counts its steps down in `steps_left`. When the count is below
/// zero at a backtrack, it calls `check` with the steps since the last call,
/// and sets the count back to [`STEP_CHECK_INTERVAL`]. A caller that keeps
/// `steps_left` from one match to the next lets short matches add up, and
/// pays for a call of `check` only every [`STEP_CHECK_INTERVAL`] steps. When
/// `check` returns `false`, the match stops and reports no match.
pub struct StepCheck<'c> {
    /// The steps left until the next call of `check`.
    pub steps_left: &'c mut isize,
    /// Receives the steps since its last call. Returns `false` to stop.
    pub check: &'c mut dyn FnMut(u64) -> bool,
}

impl core::fmt::Debug for StepCheck<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StepCheck")
            .field("steps_left", &self.steps_left)
            .finish_non_exhaustive()
    }
}

/// Counts the steps of a match, or does not. A matcher without a step check
/// uses [`NoCount`], which takes no space and compiles to nothing.
pub trait StepCounter: core::fmt::Debug {
    /// Counts `steps` without a check.
    fn add(&mut self, steps: usize);

    /// Counts one backtrack, and calls the check when enough steps have run.
    /// Returns `false` when the match must stop.
    fn backtrack(&mut self) -> bool;

    /// Whether the step check stopped the match.
    fn stopped(&self) -> bool;
}

/// The counter of a match without a step check.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoCount;

impl StepCounter for NoCount {
    #[inline(always)]
    fn add(&mut self, _steps: usize) {}

    #[inline(always)]
    fn backtrack(&mut self) -> bool {
        true
    }

    #[inline(always)]
    fn stopped(&self) -> bool {
        false
    }
}

/// The counter of a match with a step check.
#[derive(Debug)]
pub struct Counter<'c> {
    step_check: StepCheck<'c>,
    stopped: bool,
}

impl<'c> Counter<'c> {
    /// A counter that counts in and reports to `step_check`.
    #[cfg(feature = "utf16")]
    pub(crate) fn new(step_check: StepCheck<'c>) -> Self {
        Self {
            step_check,
            stopped: false,
        }
    }

    #[cfg(feature = "utf16")]
    #[inline]
    pub(crate) fn remaining(&self) -> usize {
        (*self.step_check.steps_left).clamp(1, STEP_CHECK_INTERVAL as isize) as usize
    }

    /// Forward-only scanners have no backtrack at which to poll.
    #[cfg(feature = "utf16")]
    #[inline]
    pub(crate) fn advance(&mut self, steps: usize) -> bool {
        self.add(steps);
        *self.step_check.steps_left > 0 || self.report()
    }

    #[cold]
    #[inline(never)]
    fn report(&mut self) -> bool {
        if self.stopped {
            return false;
        }
        let steps_left = &mut *self.step_check.steps_left;
        let used = (STEP_CHECK_INTERVAL as isize - *steps_left) as u64;
        *steps_left = STEP_CHECK_INTERVAL as isize;
        if (self.step_check.check)(used) {
            return true;
        }
        // Every later backtrack reports again, and finds the match stopped.
        self.stopped = true;
        *self.step_check.steps_left = -1;
        false
    }
}

impl StepCounter for Counter<'_> {
    #[inline(always)]
    fn add(&mut self, steps: usize) {
        *self.step_check.steps_left -= steps as isize;
    }

    #[inline(always)]
    fn backtrack(&mut self) -> bool {
        *self.step_check.steps_left -= BACKTRACK_STEPS;
        *self.step_check.steps_left >= 0 || self.report()
    }

    #[inline(always)]
    fn stopped(&self) -> bool {
        self.stopped
    }
}
