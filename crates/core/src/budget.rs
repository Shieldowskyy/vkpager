//! Byte budget of one memory pool.

/// A usage counter with a soft limit.
///
/// `try_reserve` respects the limit; `force_reserve` does not, because some
/// allocations (dedicated, external) cannot be redirected yet still consume
/// the pool and must show up in the accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Budget {
    limit: u64,
    used: u64,
}

impl Budget {
    /// Creates an empty budget with the given limit in bytes.
    #[must_use]
    pub fn new(limit: u64) -> Self {
        Self { limit, used: 0 }
    }

    /// Reserves `bytes` if that stays within the limit.
    pub fn try_reserve(&mut self, bytes: u64) -> bool {
        match self.used.checked_add(bytes) {
            Some(total) if total <= self.limit => {
                self.used = total;
                true
            }
            _ => false,
        }
    }

    /// Reserves `bytes` regardless of the limit.
    pub fn force_reserve(&mut self, bytes: u64) {
        self.used = self.used.saturating_add(bytes);
    }

    /// Gives `bytes` back (saturating, so a double release cannot underflow).
    pub fn release(&mut self, bytes: u64) {
        self.used = self.used.saturating_sub(bytes);
    }

    /// Bytes currently reserved.
    #[must_use]
    pub fn used(&self) -> u64 {
        self.used
    }

    /// Current limit in bytes.
    #[must_use]
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Changes the limit; existing reservations stay.
    pub fn set_limit(&mut self, limit: u64) {
        self.limit = limit;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn respects_limit() {
        let mut b = Budget::new(100);
        assert!(b.try_reserve(60));
        assert!(!b.try_reserve(41));
        assert!(b.try_reserve(40));
        b.release(100);
        assert_eq!(b.used(), 0);
    }

    #[test]
    fn force_exceeds_and_release_saturates() {
        let mut b = Budget::new(10);
        b.force_reserve(50);
        assert!(!b.try_reserve(1));
        b.release(1000);
        assert_eq!(b.used(), 0);
    }

    #[test]
    fn overflow_is_rejected() {
        let mut b = Budget::new(u64::MAX);
        b.force_reserve(u64::MAX);
        assert!(!b.try_reserve(1));
    }
}
