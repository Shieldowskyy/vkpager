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

/// Extracts the final path component, handling both `/` and Windows `\`
/// separators (useful for Proton/Wine `argv[0]` paths like `Z:\games\Foo.exe`).
#[must_use]
pub fn extract_basename(path: &str) -> Option<&str> {
    let name = path.rsplit(['/', '\\']).next()?.trim();
    (!name.is_empty()).then_some(name)
}

/// Deduplicated candidate names identifying the current process.
#[must_use]
pub fn process_names() -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |raw: &str| {
        if let Some(base) = extract_basename(raw) {
            if !out.iter().any(|s: &String| s == base) {
                out.push(base.to_string());
            }
        }
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(s) = exe.file_name().and_then(|n| n.to_str()) {
            push(s);
        }
    }
    if let Some(arg0) = std::env::args_os()
        .next()
        .and_then(|a| a.into_string().ok())
    {
        push(&arg0);
    }
    out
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

    #[test]
    fn extracts_unix_and_windows_basenames() {
        assert_eq!(extract_basename("/usr/bin/vkcube"), Some("vkcube"));
        assert_eq!(
            extract_basename("Z:\\games\\App\\Game.exe"),
            Some("Game.exe")
        );
        assert_eq!(extract_basename(""), None);
        assert_eq!(extract_basename("/"), None);
    }
}
