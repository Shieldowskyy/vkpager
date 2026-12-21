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

/// Circuit breaker that disables further sparse migrations when a timeline wait
/// times out or the GPU reports `VK_ERROR_DEVICE_LOST`.
pub struct Watchdog {
    tripped: AtomicBool,
    device_lost: AtomicBool,
    trips: AtomicU64,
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
            timeout_ns: timeout_ms.max(10).saturating_mul(1_000_000),
        }
    }

    /// Wait timeout in nanoseconds.
    #[must_use]
    pub fn timeout_ns(&self) -> u64 {
        self.timeout_ns
    }

    /// Checks a `vkWaitSemaphores` result. Returns `true` if healthy.
    pub fn check_wait_result(&self, res: vk::Result, target_mig: u64, cur_mig: u64) -> bool {
        if res == vk::Result::SUCCESS {
            return true;
        }
        if res == vk::Result::ERROR_DEVICE_LOST {
            self.mark_device_lost("vkWaitSemaphores");
            return false;
        }
        if !self.tripped.swap(true, Ordering::Relaxed) {
            self.trips.fetch_add(1, Ordering::Relaxed);
            log::error!(
                "migration watchdog tripped ({res:?}) waiting for mig_timeline={target_mig} (current={cur_mig}); disabling further sparse migrations"
            );
        }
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
}
