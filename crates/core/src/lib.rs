//! Pure-Rust core of vkpager: page pools, page table and eviction policy.
//!
//! This crate has no Vulkan dependency, no OS-specific API and no `unsafe`,
//! so it builds and is tested on every target Rust supports. Time is injected
//! through [`Clock`] so tests are deterministic.
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![warn(clippy::pedantic)]
// Page/serial arithmetic reads better without the `# Errors` boilerplate on
// every fallible method; the error enum documents the failure modes.
#![allow(clippy::missing_errors_doc)]

mod budget;
mod clock;
mod error;
mod pool;
mod table;
mod tiering;
mod trace;

pub use budget::Budget;
pub use clock::{Clock, ManualClock};
pub use error::Error;
pub use pool::{PageLoc, PagePool, PoolId};
pub use table::{AllocId, Allocation, ResourceClass};
pub use tiering::{Config, Move, Stats, Tiering};
pub use trace::{parse_trace, replay, ReplayReport, TraceEvent};
