//! Error type of the core crate.

/// Everything that can go wrong in the core crate.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Not enough free pages, even after evicting what policy allows.
    #[error("out of memory: {requested_pages} pages requested")]
    OutOfMemory {
        /// Number of pages that could not be placed.
        requested_pages: u64,
    },
    /// A zero-sized or absurdly large allocation was requested.
    #[error("invalid allocation size")]
    InvalidSize,
    /// The allocation id is not (or no longer) known.
    #[error("unknown allocation {0}")]
    UnknownAllocation(u64),
    /// Split position is outside the allocation.
    #[error("invalid split position")]
    InvalidSplit,
    /// Only allocations of the same class can be merged.
    #[error("cannot merge allocations of different classes")]
    ClassMismatch,
    /// Submit serials must never go backwards.
    #[error("submit serial went backwards")]
    SerialWentBackwards,
    /// A page was freed that the pool did not hand out.
    #[error("page was not allocated")]
    PageNotAllocated,
    /// A trace line could not be parsed.
    #[error("invalid trace at line {line}")]
    InvalidTrace {
        /// 1-based line number.
        line: usize,
    },
    /// Internal bookkeeping is inconsistent (a bug).
    #[error("invariant violated: {0}")]
    InvariantViolated(&'static str),
}
