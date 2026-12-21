//! Layer configuration from environment variables (documented in docs/CONFIG.md).

use std::sync::OnceLock;

/// Operating mode selected by `VKPAGER_MODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Layer is loaded but does nothing.
    Off,
    /// Layer tracks nothing and forwards everything (default).
    Passthrough,
    /// Spill device-local allocations to pinned host memory.
    Tier,
    /// Sparse migration (not implemented yet; behaves like `Tier`).
    Sparse,
}

impl Mode {
    /// Whether allocation interception is active.
    #[must_use]
    pub fn uses_tiering(self) -> bool {
        matches!(self, Self::Tier | Self::Sparse)
    }
}

/// Parsed configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerConfig {
    /// Operating mode.
    pub mode: Mode,
    /// Share of the VRAM budget the layer lets applications use.
    pub vram_fraction: f64,
    /// Share of system RAM the layer may pin as spill space.
    pub host_fraction: f64,
    /// VRAM reserved for other processes, in MiB.
    pub vram_headroom_mb: u64,
    /// File that receives the per-submit access trace (`VKPAGER_TRACE`).
    pub trace_path: Option<String>,
}

impl Default for LayerConfig {
    fn default() -> Self {
        Self {
            mode: Mode::Passthrough,
            vram_fraction: 0.90,
            host_fraction: 0.20,
            vram_headroom_mb: 0,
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

impl LayerConfig {
    /// Builds a config from a variable lookup. Invalid values fall back to
    /// defaults: a typo must never break the host application.
    #[must_use]
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        let d = Self::default();
        let mode = match get("VKPAGER_MODE").as_deref() {
            None => d.mode,
            Some("off") => Mode::Off,
            Some("passthrough") => Mode::Passthrough,
            Some("tier") => Mode::Tier,
            Some("sparse") => Mode::Sparse,
            Some(other) => {
                log::warn!("ignoring invalid VKPAGER_MODE={other:?}; using passthrough");
                d.mode
            }
        };
        let headroom = get("VKPAGER_VRAM_HEADROOM_MB").map_or(d.vram_headroom_mb, |raw| {
            raw.parse().unwrap_or_else(|_| {
                log::warn!("ignoring invalid VKPAGER_VRAM_HEADROOM_MB={raw:?}");
                d.vram_headroom_mb
            })
        });
        Self {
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
            ("VKPAGER_MODE", "tier"),
            ("VKPAGER_VRAM_FRACTION", "0.5"),
            ("VKPAGER_VRAM_HEADROOM_MB", "512"),
        ]);
        assert_eq!(c.mode, Mode::Tier);
        assert!((c.vram_fraction - 0.5).abs() < f64::EPSILON);
        assert_eq!(c.vram_headroom_mb, 512);
    }

    #[test]
    fn invalid_values_fall_back() {
        let c = cfg(&[
            ("VKPAGER_MODE", "bogus"),
            ("VKPAGER_VRAM_FRACTION", "7"),
            ("VKPAGER_HOST_FRACTION", "abc"),
        ]);
        assert_eq!(c, LayerConfig::default());
    }
}
