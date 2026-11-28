use std::{env, num::NonZeroUsize, sync::OnceLock};

#[derive(Debug)]
pub(super) struct Stress {
    interval: NonZeroUsize,
    remaining: usize,
    next_minor: bool,
}

impl Stress {
    pub(super) fn new(interval: NonZeroUsize) -> Self {
        Self {
            interval,
            remaining: interval.get(),
            next_minor: true,
        }
    }

    pub(super) fn from_env() -> Option<Self> {
        static INTERVAL: OnceLock<Option<NonZeroUsize>> = OnceLock::new();
        INTERVAL
            .get_or_init(|| {
                env::var_os("BOA_GC_STRESS").map(|value| {
                    value
                        .to_str()
                        .and_then(|value| value.parse().ok())
                        .unwrap_or_else(|| panic!("BOA_GC_STRESS must be a positive integer"))
                })
            })
            .map(Self::new)
    }

    /// Returns whether the next scheduled collection visits only young objects.
    pub(super) fn on_allocation(&mut self) -> Option<bool> {
        self.remaining -= 1;
        if self.remaining != 0 {
            return None;
        }
        self.remaining = self.interval.get();
        let young_only = self.next_minor;
        self.next_minor = !young_only;
        Some(young_only)
    }
}
