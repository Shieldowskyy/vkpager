//! Safety nets: application allow/deny filter, built-in compositor guard,
//! and migration watchdog / device-lost circuit breaker.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk;

use crate::config::{LayerConfig, Mode};

/// Compositors and display servers are bypassed by default so the layer
/// cannot destabilize the user's desktop unless explicitly allow-listed.
const BUILTIN_COMPOSITOR_DENY: &[&str] = &[
    "kwin_wayland",
    "kwin_x11",
    "gnome-shell",
    "mutter",
    "sway",
    "hyprland",
    "weston",
    "xorg",
    "xwayland",
    "plasmashell",
    "cosmic-comp",
];

/// Case-insensitive glob match supporting `*` wildcards (no allocation).
#[must_use]
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().flat_map(char::to_lowercase).collect();
    let t: Vec<char> = text.chars().flat_map(char::to_lowercase).collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ti));
            pi += 1;
        } else if let Some((sp, st)) = star {
            pi = sp + 1;
            ti = st + 1;
            star = Some((sp, ti));
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Evaluates whether the layer should activate for the current application.
pub struct AppFilter;

impl AppFilter {
    /// Returns `true` when tiering/sparse interception is allowed for any of
    /// `candidates` (exe basename, `argv[0]` basename, Vulkan app name).
    #[must_use]
    pub fn is_allowed(cfg: &LayerConfig, candidates: &[String]) -> bool {
        if cfg.disabled || cfg.mode == Mode::Off {
            return false;
        }
        let matches_any = |patterns: &[String]| {
            candidates
                .iter()
                .any(|c| patterns.iter().any(|p| wildcard_match(p, c)))
        };
        if matches_any(&cfg.deny_apps) {
            return false;
        }
        if !cfg.allow_apps.is_empty() {
            return matches_any(&cfg.allow_apps);
        }
        !candidates.iter().any(|c| {
            BUILTIN_COMPOSITOR_DENY
                .iter()
                .any(|&d| wildcard_match(d, c))
        })
    }
}

/// Number of consecutive `VKPAGER_WATCHDOG_MS` timeout windows with zero GPU
/// timeline progress required before tripping the watchdog circuit breaker.
pub const STALL_WINDOWS_TO_TRIP: u64 = 3;
/// Hard ceiling on wait extensions for a single target serial even when GPU
/// timeline counters continue advancing slowly during level loads.
pub const MAX_WAIT_EXTENSIONS: u32 = 15;

/// Outcome of evaluating one `vkWaitSemaphores` window through [`Watchdog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    /// Target `mig_timeline` value has been reached on the GPU.
    Ready,
    /// Wait timed out while heavy GPU work (shader compilation / level load) is
    /// still draining; caller should wait another window instead of tripping.
    Retry,
    /// Fatal `VK_ERROR_DEVICE_LOST` or sustained GPU hang with zero timeline
    /// progress across [`STALL_WINDOWS_TO_TRIP`] windows; circuit breaker tripped.
    Tripped(vk::Result),
}

/// Circuit breaker that disables further sparse migrations when a timeline wait
/// hangs persistently with zero GPU progress or reports `VK_ERROR_DEVICE_LOST`.
pub struct Watchdog {
    tripped: AtomicBool,
    device_lost: AtomicBool,
    trips: AtomicU64,
    consecutive_stalls: AtomicU64,
    timeout_ns: u64,
}

impl Watchdog {
    /// Creates a healthy watchdog with timeout `timeout_ms` milliseconds.
    #[must_use]
    pub fn new(timeout_ms: u64) -> Self {
        Self {
            tripped: AtomicBool::new(false),
            device_lost: AtomicBool::new(false),
            trips: AtomicU64::new(0),
            consecutive_stalls: AtomicU64::new(0),
            timeout_ns: timeout_ms.max(10).saturating_mul(1_000_000),
        }
    }

    /// Wait timeout in nanoseconds.
    #[must_use]
    pub fn timeout_ns(&self) -> u64 {
        self.timeout_ns
    }

    fn trip_on_failure(&self, res: vk::Result, target_mig: u64, cur_mig: u64) {
        if !self.tripped.swap(true, Ordering::Relaxed) {
            self.trips.fetch_add(1, Ordering::Relaxed);
            log::error!(
                "migration watchdog tripped ({res:?}) waiting for mig_timeline={target_mig} (current={cur_mig}); disabling further sparse migrations"
            );
        }
    }

    /// Evaluates one bounded `vkWaitSemaphores` call against GPU timeline progress
    /// `(app_serial, mig_serial)` so multi-second shader compilation or loading
    /// dispatches do not falsely disable sparse paging.
    pub fn evaluate_wait(
        &self,
        res: vk::Result,
        target_mig: u64,
        prev_counters: (u64, u64),
        cur_counters: (u64, u64),
        extension_idx: u32,
    ) -> WaitOutcome {
        let (prev_app, prev_mig) = prev_counters;
        let (cur_app, cur_mig) = cur_counters;
        if res == vk::Result::SUCCESS || cur_mig >= target_mig {
            self.consecutive_stalls.store(0, Ordering::Relaxed);
            return WaitOutcome::Ready;
        }
        if res == vk::Result::ERROR_DEVICE_LOST {
            self.mark_device_lost("vkWaitSemaphores");
            return WaitOutcome::Tripped(vk::Result::ERROR_DEVICE_LOST);
        }
        if res == vk::Result::TIMEOUT {
            let progressed = cur_app > prev_app || cur_mig > prev_mig;
            let stalls = if progressed {
                self.consecutive_stalls.store(0, Ordering::Relaxed);
                0
            } else {
                self.consecutive_stalls.fetch_add(1, Ordering::Relaxed) + 1
            };
            if stalls < STALL_WINDOWS_TO_TRIP && extension_idx < MAX_WAIT_EXTENSIONS {
                if progressed {
                    log::debug!(
                        "heavy GPU submit draining while waiting for mig_timeline={target_mig} \
                         (app {prev_app}->{cur_app}, mig {prev_mig}->{cur_mig}); extending wait"
                    );
                } else {
                    log::warn!(
                        "GPU busy with no timeline advance ({stalls}/{STALL_WINDOWS_TO_TRIP}) \
                         waiting for mig_timeline={target_mig} (app={cur_app}, mig={cur_mig}); retrying"
                    );
                }
                return WaitOutcome::Retry;
            }
        }
        self.trip_on_failure(res, target_mig, cur_mig);
        WaitOutcome::Tripped(if self.is_device_lost() {
            vk::Result::ERROR_DEVICE_LOST
        } else {
            res
        })
    }

    /// Checks a terminal `vkWaitSemaphores` result directly in unit tests.
    #[cfg(test)]
    pub fn check_wait_result(&self, res: vk::Result, target_mig: u64, cur_mig: u64) -> bool {
        if res == vk::Result::SUCCESS || cur_mig >= target_mig {
            self.consecutive_stalls.store(0, Ordering::Relaxed);
            return true;
        }
        if res == vk::Result::ERROR_DEVICE_LOST {
            self.mark_device_lost("vkWaitSemaphores");
            return false;
        }
        self.trip_on_failure(res, target_mig, cur_mig);
        false
    }

    /// Records `VK_ERROR_DEVICE_LOST` and disables further migrations.
    pub fn mark_device_lost(&self, where_: &str) {
        self.device_lost.store(true, Ordering::Relaxed);
        if !self.tripped.swap(true, Ordering::Relaxed) {
            self.trips.fetch_add(1, Ordering::Relaxed);
            log::error!(
                "VK_ERROR_DEVICE_LOST observed in {where_}; disabling further sparse migrations"
            );
        }
    }

    /// Whether the circuit breaker has tripped (timeout or device lost).
    #[must_use]
    pub fn is_tripped(&self) -> bool {
        self.tripped.load(Ordering::Relaxed)
    }

    /// Whether `VK_ERROR_DEVICE_LOST` was observed.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Relaxed)
    }

    /// Number of times the watchdog tripped.
    #[must_use]
    pub fn trips(&self) -> u64 {
        self.trips.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> LayerConfig {
        LayerConfig {
            mode: Mode::Sparse,
            ..LayerConfig::default()
        }
    }

    fn names(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn wildcard_matching() {
        assert!(wildcard_match("kwin*", "kwin_wayland"));
        assert!(wildcard_match("*.exe", "Game.EXE"));
        assert!(wildcard_match("vkcube", "VKCUBE"));
        assert!(!wildcard_match("vkcube", "vkcube2"));
        assert!(!wildcard_match("a*b*c", "acb"));
    }

    #[test]
    fn app_filter_precedence() {
        let mut c = cfg();
        assert!(AppFilter::is_allowed(&c, &names(&["mygame"])));
        assert!(!AppFilter::is_allowed(&c, &names(&["kwin_wayland"])));
        assert!(!AppFilter::is_allowed(&c, &names(&["gnome-shell"])));

        c.allow_apps = names(&["kwin*", "*.exe"]);
        assert!(AppFilter::is_allowed(&c, &names(&["kwin_wayland"])));
        assert!(AppFilter::is_allowed(&c, &names(&["Foo.exe"])));
        assert!(!AppFilter::is_allowed(&c, &names(&["mygame"])));

        c.deny_apps = names(&["Foo.exe"]);
        assert!(!AppFilter::is_allowed(&c, &names(&["Foo.exe"])));

        c.deny_apps.clear();
        c.disabled = true;
        assert!(!AppFilter::is_allowed(&c, &names(&["kwin_wayland"])));
    }

    #[test]
    fn watchdog_trips_and_tracks_device_lost() {
        let w = Watchdog::new(100);
        assert!(w.check_wait_result(vk::Result::SUCCESS, 5, 5));
        assert!(!w.is_tripped());
        assert!(!w.check_wait_result(vk::Result::TIMEOUT, 10, 5));
        assert!(w.is_tripped());
        assert!(!w.is_device_lost());
        assert_eq!(w.trips(), 1);
        // Second timeout does not double-count trip.
        assert!(!w.check_wait_result(vk::Result::TIMEOUT, 11, 5));
        assert_eq!(w.trips(), 1);
        w.mark_device_lost("vkQueueSubmit");
        assert!(w.is_device_lost());
    }

    #[test]
    fn watchdog_extends_on_progress_and_tolerates_transient_load_stalls() {
        let w = Watchdog::new(100);
        // Transient stall window 1/3 and 2/3 with zero progress retry instead of tripping.
        assert_eq!(
            w.evaluate_wait(vk::Result::TIMEOUT, 20, (10, 5), (10, 5), 0),
            WaitOutcome::Retry
        );
        assert!(!w.is_tripped());
        assert_eq!(
            w.evaluate_wait(vk::Result::TIMEOUT, 20, (10, 5), (10, 5), 1),
            WaitOutcome::Retry
        );
        assert!(!w.is_tripped());

        // `app_timeline` advancing during a heavy loading screen resets the stall counter.
        assert_eq!(
            w.evaluate_wait(vk::Result::TIMEOUT, 20, (10, 5), (11, 5), 2),
            WaitOutcome::Retry
        );
        assert!(!w.is_tripped());

        // Completion clears state with 0 trips.
        assert_eq!(
            w.evaluate_wait(vk::Result::SUCCESS, 20, (11, 5), (12, 20), 3),
            WaitOutcome::Ready
        );
        assert_eq!(w.trips(), 0);

        // Three consecutive zero-progress timeouts trip the circuit breaker cleanly.
        assert_eq!(
            w.evaluate_wait(vk::Result::TIMEOUT, 30, (12, 20), (12, 20), 0),
            WaitOutcome::Retry
        );
        assert_eq!(
            w.evaluate_wait(vk::Result::TIMEOUT, 30, (12, 20), (12, 20), 1),
            WaitOutcome::Retry
        );
        assert_eq!(
            w.evaluate_wait(vk::Result::TIMEOUT, 30, (12, 20), (12, 20), 2),
            WaitOutcome::Tripped(vk::Result::TIMEOUT)
        );
        assert!(w.is_tripped());
        assert_eq!(w.trips(), 1);
    }
}
