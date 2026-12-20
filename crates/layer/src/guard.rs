//! Panic firewall for `extern "C"` entry points.

use std::panic::{catch_unwind, AssertUnwindSafe};

/// Runs `f`, converting a panic into `fallback` so it never unwinds into the host.
pub fn guard<R>(fallback: R, f: impl FnOnce() -> R) -> R {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| {
        log::error!("panic caught at FFI boundary; using fallback");
        fallback
    })
}

/// Like [`guard`] but reports a panic as `None` so the caller can pass through.
pub fn guard_opt<R>(f: impl FnOnce() -> R) -> Option<R> {
    let r = catch_unwind(AssertUnwindSafe(f)).ok();
    if r.is_none() {
        log::error!("panic caught at FFI boundary; passing through");
    }
    r
}
