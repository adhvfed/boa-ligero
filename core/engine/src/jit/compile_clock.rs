//! Time spent in the synchronous compiler.

use std::time::Instant;

pub(super) struct CompileClock {
    wall_start: Instant,
    cpu_start: Option<u128>,
}

impl CompileClock {
    pub(super) fn start() -> Self {
        Self {
            wall_start: Instant::now(),
            cpu_start: thread_cpu_ns(),
        }
    }

    /// Return elapsed wall time for diagnostics and active compiler time for
    /// admission, so a descheduled compiler does not exhaust the work budget.
    pub(super) fn finish(self) -> (u128, u128) {
        let wall_ns = self.wall_start.elapsed().as_nanos();
        let cpu_ns = self
            .cpu_start
            .zip(thread_cpu_ns())
            .and_then(|(start, end)| end.checked_sub(start))
            .unwrap_or(wall_ns);
        (wall_ns, cpu_ns)
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn thread_cpu_ns() -> Option<u128> {
    let mut time = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: clock_gettime writes to the provided timespec on success.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, time.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: a successful clock_gettime initializes the timespec.
    let time = unsafe { time.assume_init() };
    let seconds = u128::try_from(time.tv_sec).ok()?;
    let nanoseconds = u128::try_from(time.tv_nsec).ok()?;
    Some(seconds * 1_000_000_000 + nanoseconds)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
const fn thread_cpu_ns() -> Option<u128> {
    None
}
