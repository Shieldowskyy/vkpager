//! Injectable time source.

use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic nanosecond clock.
pub trait Clock {
    /// Current time in nanoseconds since an arbitrary epoch.
    fn now_ns(&self) -> u64;
}

/// Hand-driven clock for deterministic tests.
#[derive(Debug, Default)]
pub struct ManualClock(AtomicU64);

impl ManualClock {
    /// Creates a clock starting at zero.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Moves time forward by `ns`.
    pub fn advance(&self, ns: u64) {
        self.0.fetch_add(ns, Ordering::Relaxed);
    }
}

impl Clock for ManualClock {
    fn now_ns(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}
