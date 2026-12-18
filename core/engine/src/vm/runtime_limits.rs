/// Represents the limits of different runtime operations.
#[derive(Debug, Clone, Copy)]
pub struct RuntimeLimits {
    /// Max stack size before an error is thrown.
    stack_size: usize,

    /// Max loop iterations before an error is thrown.
    loop_iteration: u64,

    /// Max backtrace count in exception.
    backtrace_limit: usize,

    /// Max function recursion limit
    recursion: usize,

    /// Native-stack cost of one host re-entry, in units of one plain JS frame.
    host_frame_cost: usize,
}

impl Default for RuntimeLimits {
    #[inline]
    fn default() -> Self {
        Self {
            loop_iteration: u64::MAX,
            recursion: 512,
            backtrace_limit: 50,
            stack_size: 1024 * 10,
            host_frame_cost: 1,
        }
    }
}

impl RuntimeLimits {
    /// Return the loop iteration limit.
    ///
    /// If the limit is exceeded in a loop it will throw an error.
    ///
    /// The limit value [`u64::MAX`] means that there is no limit.
    #[inline]
    #[must_use]
    pub const fn loop_iteration_limit(&self) -> u64 {
        self.loop_iteration
    }

    /// Set the loop iteration limit.
    ///
    /// If the limit is exceeded in a loop it will throw an error.
    ///
    /// Setting the limit to [`u64::MAX`] means that there is no limit.
    #[inline]
    pub fn set_loop_iteration_limit(&mut self, value: u64) {
        self.loop_iteration = value;
    }

    /// Disable loop iteration limit.
    #[inline]
    pub fn disable_loop_iteration_limit(&mut self) {
        self.loop_iteration = u64::MAX;
    }

    /// Get max backtrace limit for an exception.
    ///
    /// Default is 50.
    #[inline]
    #[must_use]
    pub const fn backtrace_limit(&self) -> usize {
        self.backtrace_limit
    }

    /// Set max backtrace limit for an exception.
    #[inline]
    pub fn set_backtrace_limit(&mut self, value: usize) {
        self.backtrace_limit = value;
    }

    /// Get max stack size.
    #[inline]
    #[must_use]
    pub const fn stack_size_limit(&self) -> usize {
        self.stack_size
    }

    /// Set max stack size before an error is thrown.
    #[inline]
    pub fn set_stack_size_limit(&mut self, value: usize) {
        self.stack_size = value;
    }

    /// Get recursion limit.
    #[inline]
    #[must_use]
    pub const fn recursion_limit(&self) -> usize {
        self.recursion
    }

    /// Set recursion limit before an error is thrown.
    #[inline]
    pub fn set_recursion_limit(&mut self, value: usize) {
        self.recursion = value;
    }

    /// Get the native-stack cost charged against [`Self::recursion_limit`] for
    /// each host re-entry, expressed in units of one plain JS frame.
    ///
    /// Not every frame the recursion limit counts costs the same amount of
    /// native stack. A plain JS call pushes a heap-allocated `CallFrame` and
    /// keeps running inside the *same* `Context::run()` loop, so its native
    /// footprint is just the interpreter's own per-call bookkeeping. A host
    /// call that re-enters the VM (an accessor, or an embedder API such as
    /// `dispatchEvent` invoking a JS listener) instead nests a whole new
    /// native `Context::run()` frame chain underneath itself.
    ///
    /// Recursive VM entries can grow the native stack in segments. The
    /// recursion limit still bounds the work and memory used by those
    /// entries. For example, a cost of 16 charges 17 units for a host call
    /// that also pushes one JS frame. At zero cost, host calls add no weight
    /// to the JS frame count, but the number of nested host calls itself
    /// still cannot exceed the recursion limit. This covers native functions
    /// that call each other without ever pushing a JS frame.
    ///
    /// Default is 1, preserving the historical 1:1 accounting.
    #[inline]
    #[must_use]
    pub const fn host_frame_cost(&self) -> usize {
        self.host_frame_cost
    }

    /// Host calls can recurse without pushing a JS frame. Keep the depth
    /// bound even when an embedder disables the extra weight for re-entry.
    #[inline]
    pub(crate) fn recursion_depth(&self, frames: usize, host_calls: usize) -> usize {
        frames
            .saturating_add(host_calls.saturating_mul(self.host_frame_cost))
            .max(host_calls)
    }

    /// Set the native-stack cost charged per host re-entry.
    ///
    /// See [`Self::host_frame_cost`] for how to pick a value.
    #[inline]
    pub fn set_host_frame_cost(&mut self, value: usize) {
        self.host_frame_cost = value;
    }
}
