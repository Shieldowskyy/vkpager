//! Layer configuration from environment variables (documented in docs/CONFIG.md).

use std::sync::OnceLock;

use crate::hud::hotkey::HudHotkey;

/// Operating mode selected by `VKPAGER_MODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Layer is loaded but does nothing.
    Off,
    /// Layer tracks nothing and forwards everything (default).
    Passthrough,
    /// Spill device-local allocations to pinned host memory.
    Tier,
    /// Sparse migration (`VKPAGER_MODE=sparse`); falls back to `Tier` when unsupported.
    Sparse,
}

impl Mode {
    /// Whether allocation interception is active.
    #[must_use]
    pub fn uses_tiering(self) -> bool {
        matches!(self, Self::Tier | Self::Sparse)
    }

    /// Whether sparse-backed page migration is requested.
    #[must_use]
    pub fn uses_sparse(self) -> bool {
        matches!(self, Self::Sparse)
    }
}

/// Optional virtual VRAM size reported to applications via
/// `vkGetPhysicalDeviceMemoryProperties(2)` and `VK_EXT_memory_budget`
/// (`VKPAGER_REPORT_VRAM_MB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportVram {
    /// Report real hardware VRAM size and budget unchanged (default).
    Off,
    /// Report `real_vram + pinned_host_spill_pool` automatically.
    Auto,
    /// Report at least the specified size in MiB (never shrinks below real VRAM).
    FixedMb(u64),
}

/// Corner placement for the in-game statistics overlay (`VKPAGER_HUD`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudCorner {
    /// Top-right corner (default; avoids colliding with MangoHud's top-left).
    TopRight,
    /// Top-left corner.
    TopLeft,
    /// Bottom-right corner.
    BottomRight,
    /// Bottom-left corner.
    BottomLeft,
}

/// On-screen Vulkan swapchain HUD mode (`VKPAGER_HUD`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudMode {
    /// HUD disabled (default).
    Off,
    /// Full card with VRAM/RAM bars, live PCIe speed, and activity sparkline.
    Full(HudCorner),
    /// Single-row compact bar.
    Compact(HudCorner),
}

impl HudMode {
    /// Whether the on-screen HUD is enabled.
    #[must_use]
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Parsed configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerConfig {
    /// Hard kill switch (`VKPAGER_DISABLE=1|true`).
    pub disabled: bool,
    /// Operating mode.
    pub mode: Mode,
    /// Share of the VRAM budget the layer lets applications use.
    pub vram_fraction: f64,
    /// Share of system RAM the layer may pin as spill space.
    pub host_fraction: f64,
    /// VRAM reserved for other processes, in MiB.
    pub vram_headroom_mb: u64,
    /// Optional hard cap on the virtual VRAM pool, in MiB (`VKPAGER_VRAM_LIMIT_MB`).
    pub vram_limit_mb: Option<u64>,
    /// Minimum resource size eligible for sparse creation, in KiB (`VKPAGER_SPARSE_MIN_KB`).
    pub sparse_min_kb: u64,
    /// Low VRAM watermark percentage (`VKPAGER_LOW_WATERMARK`, default 94).
    pub low_watermark_pct: u8,
    /// High VRAM watermark percentage (`VKPAGER_HIGH_WATERMARK`, default 98).
    pub high_watermark_pct: u8,
    /// Optional comma-separated allow-list of app/exe patterns (`VKPAGER_ALLOW_APPS`).
    pub allow_apps: Vec<String>,
    /// Comma-separated deny-list of app/exe patterns (`VKPAGER_DENY_APPS`).
    pub deny_apps: Vec<String>,
    /// Migration wait timeout in milliseconds (`VKPAGER_WATCHDOG_MS`, default 2000).
    pub watchdog_ms: u64,
    /// Steady-state migration bandwidth cap in MiB/s
    /// (`VKPAGER_MIGRATE_MBPS`, default 2048; 0 = unlimited).
    pub migrate_mbps: u64,
    /// Virtual VRAM size reported to applications (`VKPAGER_REPORT_VRAM_MB`).
    pub report_vram: ReportVram,
    /// In-game Vulkan overlay configuration (`VKPAGER_HUD`).
    pub hud: HudMode,
    /// In-game overlay opacity multiplier in `[0.0, 1.0]` (`VKPAGER_HUD_ALPHA`, default `1.0`).
    pub hud_alpha: f32,
    /// Keyboard shortcut to toggle HUD visibility (`VKPAGER_HUD_TOGGLE`, default `Shift_R+F11`).
    pub hud_toggle: Option<HudHotkey>,
    /// File that receives the per-submit access trace (`VKPAGER_TRACE`).
    pub trace_path: Option<String>,
}

impl Default for LayerConfig {
    fn default() -> Self {
        Self {
            disabled: false,
            mode: Mode::Passthrough,
            vram_fraction: 0.95,
            host_fraction: 0.20,
            vram_headroom_mb: 256,
            vram_limit_mb: None,
            sparse_min_kb: 256,
            low_watermark_pct: 94,
            high_watermark_pct: 98,
            allow_apps: Vec::new(),
            deny_apps: Vec::new(),
            watchdog_ms: 2000,
            migrate_mbps: 2048,
            report_vram: ReportVram::Off,
            hud: HudMode::Off,
            hud_alpha: 1.0,
            hud_toggle: Some(HudHotkey::default()),
            trace_path: None,
        }
    }
}

fn fraction(value: Option<String>, name: &str, default: f64) -> f64 {
    let Some(raw) = value else { return default };
    match raw.parse::<f64>() {
        Ok(v) if v > 0.0 && v <= 1.0 => v,
        _ => {
            log::warn!("ignoring invalid {name}={raw:?}; using {default}");
            default
        }
    }
}

fn percentage(value: Option<String>, name: &str, default: u8) -> u8 {
    let Some(raw) = value else { return default };
    match raw.parse::<u8>() {
        Ok(v) if (1..=100).contains(&v) => v,
        _ => {
            log::warn!("ignoring invalid {name}={raw:?}; using {default}");
            default
        }
    }
}

fn parse_corner(s: &str) -> Option<HudCorner> {
    Some(match s {
        "top-right" | "topright" | "tr" => HudCorner::TopRight,
        "top-left" | "topleft" | "tl" => HudCorner::TopLeft,
        "bottom-right" | "bottomright" | "br" => HudCorner::BottomRight,
        "bottom-left" | "bottomleft" | "bl" => HudCorner::BottomLeft,
        _ => return None,
    })
}

fn parse_hud(raw: Option<String>, disabled: bool) -> HudMode {
    if disabled {
        return HudMode::Off;
    }
    let Some(raw) = raw else {
        return HudMode::Off;
    };
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "" | "0" | "off" | "false" | "none" => HudMode::Off,
        "1" | "on" | "true" | "full" => HudMode::Full(HudCorner::TopRight),
        "compact" => HudMode::Compact(HudCorner::TopRight),
        s => {
            if let Some(c) = parse_corner(s) {
                return HudMode::Full(c);
            }
            if let Some(rest) = s
                .strip_prefix("compact:")
                .or_else(|| s.strip_prefix("compact-"))
            {
                if let Some(c) = parse_corner(rest) {
                    return HudMode::Compact(c);
                }
            }
            log::warn!("ignoring invalid VKPAGER_HUD={raw:?}; using off");
            HudMode::Off
        }
    }
}

fn parse_hud_alpha(value: Option<String>, default: f32) -> f32 {
    let Some(raw) = value else { return default };
    match raw.trim().parse::<f32>() {
        Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => v,
        _ => {
            log::warn!("ignoring invalid VKPAGER_HUD_ALPHA={raw:?}; using {default}");
            default
        }
    }
}

fn parse_hud_toggle(value: Option<String>, default: Option<HudHotkey>) -> Option<HudHotkey> {
    let Some(raw) = value else { return default };
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed == "0"
    {
        return None;
    }
    if let Some(hotkey) = HudHotkey::parse(trimmed) {
        Some(hotkey)
    } else {
        log::warn!("ignoring invalid VKPAGER_HUD_TOGGLE={raw:?}; using default");
        default
    }
}

fn csv_list(value: Option<String>) -> Vec<String> {
    value
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default()
}

impl LayerConfig {
    /// Builds a config from a variable lookup. Invalid values fall back to
    /// defaults: a typo must never break the host application.
    #[must_use]
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        let d = Self::default();
        let disabled =
            get("VKPAGER_DISABLE").is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let mode = if disabled {
            Mode::Off
        } else {
            match get("VKPAGER_MODE").as_deref() {
                None => d.mode,
                Some("off") => Mode::Off,
                Some("passthrough") => Mode::Passthrough,
                Some("tier") => Mode::Tier,
                Some("sparse") => Mode::Sparse,
                Some(other) => {
                    log::warn!("ignoring invalid VKPAGER_MODE={other:?}; using passthrough");
                    d.mode
                }
            }
        };
        let headroom = get("VKPAGER_VRAM_HEADROOM_MB").map_or(d.vram_headroom_mb, |raw| {
            raw.parse().unwrap_or_else(|_| {
                log::warn!("ignoring invalid VKPAGER_VRAM_HEADROOM_MB={raw:?}");
                d.vram_headroom_mb
            })
        });
        let vram_limit_mb = get("VKPAGER_VRAM_LIMIT_MB").and_then(|raw| match raw.parse::<u64>() {
            Ok(v) if v > 0 => Some(v),
            _ => {
                log::warn!("ignoring invalid VKPAGER_VRAM_LIMIT_MB={raw:?}");
                None
            }
        });
        let sparse_min_kb =
            get("VKPAGER_SPARSE_MIN_KB").map_or(d.sparse_min_kb, |raw| match raw.parse::<u64>() {
                Ok(v) if v >= 64 => v,
                _ => {
                    log::warn!(
                        "ignoring invalid VKPAGER_SPARSE_MIN_KB={raw:?}; using {}",
                        d.sparse_min_kb
                    );
                    d.sparse_min_kb
                }
            });
        let high_watermark_pct = percentage(
            get("VKPAGER_HIGH_WATERMARK"),
            "VKPAGER_HIGH_WATERMARK",
            d.high_watermark_pct,
        );
        let mut low_watermark_pct = percentage(
            get("VKPAGER_LOW_WATERMARK"),
            "VKPAGER_LOW_WATERMARK",
            d.low_watermark_pct,
        );
        if low_watermark_pct > high_watermark_pct {
            log::warn!(
                "VKPAGER_LOW_WATERMARK ({low_watermark_pct}) > VKPAGER_HIGH_WATERMARK ({high_watermark_pct}); clamping"
            );
            low_watermark_pct = high_watermark_pct;
        }
        let watchdog_ms =
            get("VKPAGER_WATCHDOG_MS").map_or(d.watchdog_ms, |raw| match raw.parse::<u64>() {
                Ok(v) if v >= 10 => v,
                _ => {
                    log::warn!(
                        "ignoring invalid VKPAGER_WATCHDOG_MS={raw:?}; using {}",
                        d.watchdog_ms
                    );
                    d.watchdog_ms
                }
            });
        let migrate_mbps = get("VKPAGER_MIGRATE_MBPS").map_or(d.migrate_mbps, |raw| {
            raw.parse().unwrap_or_else(|_| {
                log::warn!(
                    "ignoring invalid VKPAGER_MIGRATE_MBPS={raw:?}; using {}",
                    d.migrate_mbps
                );
                d.migrate_mbps
            })
        });
        let report_vram = get("VKPAGER_REPORT_VRAM_MB").map_or(d.report_vram, |raw| {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
                ReportVram::Off
            } else if trimmed.eq_ignore_ascii_case("auto") {
                ReportVram::Auto
            } else {
                match trimmed.parse::<u64>() {
                    Ok(v) if v > 0 => ReportVram::FixedMb(v),
                    _ => {
                        log::warn!("ignoring invalid VKPAGER_REPORT_VRAM_MB={raw:?}; using off");
                        ReportVram::Off
                    }
                }
            }
        });
        Self {
            disabled,
            mode,
            vram_fraction: fraction(
                get("VKPAGER_VRAM_FRACTION"),
                "VKPAGER_VRAM_FRACTION",
                d.vram_fraction,
            ),
            host_fraction: fraction(
                get("VKPAGER_HOST_FRACTION"),
                "VKPAGER_HOST_FRACTION",
                d.host_fraction,
            ),
            vram_headroom_mb: headroom,
            vram_limit_mb,
            sparse_min_kb,
            low_watermark_pct,
            high_watermark_pct,
            allow_apps: csv_list(get("VKPAGER_ALLOW_APPS")),
            deny_apps: csv_list(get("VKPAGER_DENY_APPS")),
            watchdog_ms,
            migrate_mbps,
            report_vram,
            hud: parse_hud(get("VKPAGER_HUD"), disabled),
            hud_alpha: parse_hud_alpha(get("VKPAGER_HUD_ALPHA"), d.hud_alpha),
            hud_toggle: parse_hud_toggle(get("VKPAGER_HUD_TOGGLE"), d.hud_toggle),
            trace_path: get("VKPAGER_TRACE").filter(|p| !p.is_empty()),
        }
    }
}

/// Process-wide configuration, read once from the environment.
pub fn get() -> &'static LayerConfig {
    static CONFIG: OnceLock<LayerConfig> = OnceLock::new();
    CONFIG.get_or_init(|| LayerConfig::from_lookup(&|k| std::env::var(k).ok()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(pairs: &[(&str, &str)]) -> LayerConfig {
        LayerConfig::from_lookup(&|k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| (*v).to_string())
        })
    }

    #[test]
    fn defaults() {
        assert_eq!(cfg(&[]), LayerConfig::default());
    }

    #[test]
    fn parses_values() {
        let c = cfg(&[
            ("VKPAGER_MODE", "sparse"),
            ("VKPAGER_VRAM_FRACTION", "0.5"),
            ("VKPAGER_VRAM_HEADROOM_MB", "512"),
            ("VKPAGER_VRAM_LIMIT_MB", "64"),
            ("VKPAGER_SPARSE_MIN_KB", "256"),
            ("VKPAGER_LOW_WATERMARK", "70"),
            ("VKPAGER_HIGH_WATERMARK", "90"),
            ("VKPAGER_ALLOW_APPS", "vkcube, *.exe "),
            ("VKPAGER_DENY_APPS", "badapp"),
            ("VKPAGER_WATCHDOG_MS", "500"),
            ("VKPAGER_MIGRATE_MBPS", "4096"),
            ("VKPAGER_REPORT_VRAM_MB", "16384"),
            ("VKPAGER_HUD", "compact-tl"),
            ("VKPAGER_HUD_ALPHA", "0.65"),
            ("VKPAGER_HUD_TOGGLE", "Ctrl+Shift+H"),
        ]);
        assert!(!c.disabled);
        assert_eq!(c.mode, Mode::Sparse);
        assert!(c.mode.uses_sparse());
        assert!(c.mode.uses_tiering());
        assert!((c.vram_fraction - 0.5).abs() < f64::EPSILON);
        assert_eq!(c.vram_headroom_mb, 512);
        assert_eq!(c.vram_limit_mb, Some(64));
        assert_eq!(c.sparse_min_kb, 256);
        assert_eq!(c.low_watermark_pct, 70);
        assert_eq!(c.high_watermark_pct, 90);
        assert_eq!(c.allow_apps, vec!["vkcube", "*.exe"]);
        assert_eq!(c.deny_apps, vec!["badapp"]);
        assert_eq!(c.watchdog_ms, 500);
        assert_eq!(c.migrate_mbps, 4096);
        assert_eq!(c.report_vram, ReportVram::FixedMb(16384));
        assert_eq!(c.hud, HudMode::Compact(HudCorner::TopLeft));
        assert!(c.hud.is_enabled());
        assert!((c.hud_alpha - 0.65).abs() < 1e-6);
        assert_eq!(c.hud_toggle, HudHotkey::parse("Ctrl+Shift+H"));
    }

    #[test]
    fn invalid_values_fall_back() {
        let c = cfg(&[
            ("VKPAGER_MODE", "bogus"),
            ("VKPAGER_VRAM_FRACTION", "7"),
            ("VKPAGER_HOST_FRACTION", "abc"),
            ("VKPAGER_VRAM_LIMIT_MB", "0"),
            ("VKPAGER_SPARSE_MIN_KB", "16"),
            ("VKPAGER_LOW_WATERMARK", "0"),
            ("VKPAGER_HIGH_WATERMARK", "200"),
            ("VKPAGER_WATCHDOG_MS", "1"),
            ("VKPAGER_MIGRATE_MBPS", "nope"),
            ("VKPAGER_REPORT_VRAM_MB", "bogus"),
            ("VKPAGER_HUD_ALPHA", "1.5"),
            ("VKPAGER_HUD_TOGGLE", "NotAValidKey"),
        ]);
        assert_eq!(c, LayerConfig::default());
        let disabled_toggle = cfg(&[("VKPAGER_HUD_TOGGLE", "off"), ("VKPAGER_HUD_ALPHA", "0")]);
        assert_eq!(disabled_toggle.hud_toggle, None);
        assert_eq!(disabled_toggle.hud_alpha, 0.0);
    }

    #[test]
    fn disable_kill_switch_and_watermark_clamp() {
        let c = cfg(&[("VKPAGER_DISABLE", "1"), ("VKPAGER_MODE", "sparse")]);
        assert!(c.disabled);
        assert_eq!(c.mode, Mode::Off);
        let w = cfg(&[
            ("VKPAGER_LOW_WATERMARK", "98"),
            ("VKPAGER_HIGH_WATERMARK", "80"),
            ("VKPAGER_MIGRATE_MBPS", "0"),
            ("VKPAGER_REPORT_VRAM_MB", "auto"),
        ]);
        assert_eq!((w.low_watermark_pct, w.high_watermark_pct), (80, 80));
        assert_eq!(w.migrate_mbps, 0);
        assert_eq!(w.report_vram, ReportVram::Auto);
    }
}
