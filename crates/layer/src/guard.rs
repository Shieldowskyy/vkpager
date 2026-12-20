//! Panic firewall for `extern "C"` entry points.

use std::panic::{catch_unwind, AssertUnwindSafe};

/// Runs `f`, converting a panic into `fallback` so it never unwinds into the host.
pub fn guard<R>(fallback: R, f: impl FnOnce() -> R) -> R {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| {
        log::error!("panic caught at FFI boundary; using fallback");
        fallback
    })
}
