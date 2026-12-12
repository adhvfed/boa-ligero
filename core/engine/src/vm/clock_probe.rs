//! Hooks for tests of metering: a fake clock for the execution deadline, and a
//! switch for dispatching one canonical instruction at a time.
//!
//! While a probe is running on a thread, the interpreter does not read the
//! system clock. Each read is counted, and the probe decides when the
//! deadline passes, so that tests do not depend on the speed of the machine.

use std::cell::{Cell, RefCell};

#[derive(Default)]
struct Probe {
    /// The instruction budget left at each read, when there is a budget.
    reads: Vec<Option<usize>>,
    /// The fused runs that ended after the point where a read was due.
    late_runs: usize,
    /// The payments in advance, and the instructions that went back unspent.
    refills: usize,
    given_back: usize,
    /// Whether a fused run ended after the point where a read was due, and no
    /// read has come since.
    late_run_pending: bool,
    /// The number of reads after which the deadline has passed.
    expires_at_read: Option<usize>,
}

thread_local! {
    static PROBE: RefCell<Option<Probe>> = const { RefCell::new(None) };
    static CANONICAL_DISPATCH: Cell<bool> = const { Cell::new(false) };
}

/// Makes the interpreter on this thread dispatch one canonical instruction at
/// a time, without fused paths, when the context has no JIT backend.
pub(crate) fn set_canonical_dispatch(canonical: bool) {
    CANONICAL_DISPATCH.with(|flag| flag.set(canonical));
}

/// Whether [`set_canonical_dispatch`] is on.
pub(crate) fn canonical_dispatch() -> bool {
    CANONICAL_DISPATCH.with(Cell::get)
}

/// What a probe saw.
#[derive(Default)]
pub(crate) struct Finished {
    /// The instruction budget left at each read.
    pub(crate) reads: Vec<Option<usize>>,
    /// The fused runs that ended after the point where a read was due.
    pub(crate) late_runs: usize,
    /// The times the interpreter loop paid for dispatches in advance.
    pub(crate) refills: usize,
    /// The instructions that the loop had paid for and gave back unspent.
    pub(crate) given_back: usize,
}

/// Starts counting reads on this thread. The deadline passes at the read with
/// the given number, counted from one, or never.
pub(crate) fn start(expires_at_read: Option<usize>) {
    PROBE.with(|probe| {
        *probe.borrow_mut() = Some(Probe {
            expires_at_read,
            ..Probe::default()
        });
    });
}

/// Stops the probe and returns what it saw.
pub(crate) fn finish() -> Finished {
    PROBE.with(|probe| {
        probe
            .borrow_mut()
            .take()
            .map(|probe| Finished {
                reads: probe.reads,
                late_runs: probe.late_runs,
                refills: probe.refills,
                given_back: probe.given_back,
            })
            .unwrap_or_default()
    })
}

/// Records a read. Returns `None` when no probe runs, and otherwise whether the
/// deadline has passed.
pub(crate) fn read(remaining: Option<usize>) -> Option<bool> {
    PROBE.with(|probe| {
        let mut probe = probe.borrow_mut();
        let probe = probe.as_mut()?;
        probe.reads.push(remaining);
        probe.late_run_pending = false;
        Some(
            probe
                .expires_at_read
                .is_some_and(|at| probe.reads.len() >= at),
        )
    })
}

/// Records a fused run that ends after the point where a read is due.
pub(crate) fn late_run() {
    PROBE.with(|probe| {
        if let Some(probe) = probe.borrow_mut().as_mut() {
            probe.late_runs += 1;
            probe.late_run_pending = true;
        }
    });
}

/// Called by a step that can take long, such as a built-in. Panics when a fused
/// run ended after the point where a read was due and the clock has not been
/// read since: the step would then run before the late read.
pub(crate) fn assert_clock_read_since_late_run() {
    PROBE.with(|probe| {
        if let Some(probe) = probe.borrow().as_ref() {
            assert!(
                !probe.late_run_pending,
                "a slow step ran between a late fused run and the next clock read"
            );
        }
    });
}

/// Records a payment in advance.
pub(crate) fn refill() {
    PROBE.with(|probe| {
        if let Some(probe) = probe.borrow_mut().as_mut() {
            probe.refills += 1;
        }
    });
}

/// Records instructions that went back unspent.
pub(crate) fn give_back(unspent: u32) {
    PROBE.with(|probe| {
        if let Some(probe) = probe.borrow_mut().as_mut() {
            probe.given_back += unspent as usize;
        }
    });
}

// The first poll can be the entry check. The next one happens after compiled
// code has consumed the active countdown, even if the test thread was delayed.
#[cfg(feature = "jit")]
thread_local! {
    static JIT_POLL: Cell<Option<(bool, std::sync::mpsc::Sender<()>)>> = const { Cell::new(None) };
}

#[cfg(feature = "jit")]
pub(crate) fn wait_for_jit_loop() -> std::sync::mpsc::Receiver<()> {
    let (sender, receiver) = std::sync::mpsc::channel();
    JIT_POLL.set(Some((false, sender)));
    receiver
}

#[cfg(feature = "jit")]
pub(crate) fn jit_poll() {
    match JIT_POLL.take() {
        Some((false, sender)) => JIT_POLL.set(Some((true, sender))),
        Some((true, sender)) => {
            let _ = sender.send(());
        }
        None => {}
    }
}
