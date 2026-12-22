//! Minimal stderr logger configured by `VKPAGER_LOG`.

use std::sync::Once;

use log::{LevelFilter, Log, Metadata, Record};

struct StderrLogger;

impl Log for StderrLogger {
    fn enabled(&self, _: &Metadata) -> bool {
        true
    }

    fn log(&self, record: &Record) {
        eprintln!("[vkpager {}] {}", record.level(), record.args());
    }

    fn flush(&self) {
        let _ = std::io::Write::flush(&mut std::io::stderr());
    }
}

static LOGGER: StderrLogger = StderrLogger;
static INIT: Once = Once::new();

/// Parses a `VKPAGER_LOG` value; unknown values fall back to `warn`.
pub fn parse_level(value: Option<&str>) -> LevelFilter {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("off") => LevelFilter::Off,
        Some(v) if v.eq_ignore_ascii_case("error") => LevelFilter::Error,
        Some(v) if v.eq_ignore_ascii_case("warn") => LevelFilter::Warn,
        Some(v) if v.eq_ignore_ascii_case("info") => LevelFilter::Info,
        Some(v) if v.eq_ignore_ascii_case("debug") => LevelFilter::Debug,
        Some(v) if v.eq_ignore_ascii_case("trace") => LevelFilter::Trace,
        _ => LevelFilter::Warn,
    }
}

/// Installs the logger once. A host that already installed one is left alone.
pub fn init() {
    INIT.call_once(|| {
        let level = parse_level(std::env::var("VKPAGER_LOG").ok().as_deref());
        if log::set_logger(&LOGGER).is_ok() {
            log::set_max_level(level);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_levels() {
        assert_eq!(parse_level(Some("off")), LevelFilter::Off);
        assert_eq!(parse_level(Some("ERROR")), LevelFilter::Error);
        assert_eq!(parse_level(Some("warn")), LevelFilter::Warn);
        assert_eq!(parse_level(Some(" Info ")), LevelFilter::Info);
        assert_eq!(parse_level(Some("debug")), LevelFilter::Debug);
        assert_eq!(parse_level(Some("trace")), LevelFilter::Trace);
        assert_eq!(parse_level(Some("bogus")), LevelFilter::Warn);
        assert_eq!(parse_level(None), LevelFilter::Warn);
    }
}
