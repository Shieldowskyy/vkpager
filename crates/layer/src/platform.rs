//! OS-specific queries, isolated so everything else stays portable.

/// Total physical RAM in bytes, if the platform can tell.
#[must_use]
pub fn total_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Extracts `MemTotal` (reported in kiB) from `/proc/meminfo` text.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_meminfo(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mem_total() {
        let t = "MemFree: 1 kB\nMemTotal:       16384 kB\n";
        assert_eq!(parse_meminfo(t), Some(16384 * 1024));
        assert_eq!(parse_meminfo("nothing"), None);
    }
}
