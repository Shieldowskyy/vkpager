//! OS-specific queries and 2 MiB Transparent Huge Page host allocations,
//! isolated so everything else stays portable.

use std::ffi::c_void;

/// Linux x86_64 / aarch64 PMD Transparent Huge Page size (2 MiB).
pub const HUGE_PAGE_SIZE: u64 = 2 * 1024 * 1024;

/// Allocates anonymous read/write host RAM rounded up and aligned to 2 MiB
/// (`HUGE_PAGE_SIZE`) and advises the Linux kernel to back it with 2 MiB
/// Transparent Huge Pages (`MADV_HUGEPAGE`, requiring no root privileges).
///
/// Returns `(aligned_ptr, aligned_byte_len)` on success.
#[must_use]
pub fn alloc_hugepage_ram(min_bytes: u64) -> Option<(*mut c_void, usize)> {
    #[cfg(target_os = "linux")]
    {
        let hp = usize::try_from(HUGE_PAGE_SIZE).ok()?;
        let req = usize::try_from(min_bytes).ok()?;
        if req == 0 {
            return None;
        }
        let rem = req % hp;
        let aligned_len = if rem == 0 {
            req
        } else {
            req.checked_add(hp - rem)?
        };
        let over_len = aligned_len.checked_add(hp)?;
        // SAFETY: anonymous private mapping with no file descriptor.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                over_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED || raw.is_null() {
            return None;
        }
        let base = raw as usize;
        let aligned = (base + hp - 1) & !(hp - 1);
        let prefix = aligned - base;
        let suffix = over_len - prefix - aligned_len;
        // SAFETY: trimming unaligned prefix/suffix sub-ranges of `raw..raw+over_len`
        // leaves `[aligned, aligned + aligned_len)` mapped and 2 MiB-aligned.
        unsafe {
            if prefix > 0 {
                let _ = libc::munmap(raw, prefix);
            }
            if suffix > 0 {
                let _ = libc::munmap((aligned + aligned_len) as *mut libc::c_void, suffix);
            }
            let _ = libc::madvise(
                aligned as *mut libc::c_void,
                aligned_len,
                libc::MADV_HUGEPAGE,
            );
            // Fault one byte per 2 MiB stride AFTER `MADV_HUGEPAGE` sets `VM_HUGEPAGE`
            // so the kernel instantiates 2 MiB PMD pages immediately and the Vulkan
            // driver's `pin_user_pages_fast` takes the lockless fast path.
            let bytes_ptr = aligned as *mut u8;
            let mut off = 0usize;
            while off < aligned_len {
                std::ptr::write_volatile(bytes_ptr.add(off), 0);
                off += hp;
            }
        }
        Some((aligned as *mut c_void, aligned_len))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = min_bytes;
        None
    }
}

/// Unmaps a region previously returned by [`alloc_hugepage_ram`].
///
/// # Safety
/// `(ptr, len)` must have been returned by [`alloc_hugepage_ram`], must not be
/// unmapped more than once, and must no longer be mapped/pinned by any Vulkan device.
pub unsafe fn free_hugepage_ram(ptr: *mut c_void, len: usize) {
    #[cfg(target_os = "linux")]
    if !ptr.is_null() && len > 0 {
        // SAFETY: caller guarantees `(ptr, len)` is a live mapping from `alloc_hugepage_ram`.
        unsafe {
            let _ = libc::munmap(ptr.cast(), len);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, len);
    }
}

/// Total physical RAM in bytes, if the platform can tell.
#[must_use]
pub fn total_ram_bytes() -> Option<u64> {
    meminfo_ram_bytes().map(|(total, _)| total)
}

/// Currently available system RAM in bytes (`MemAvailable`, reclaimable without
/// swapping or triggering OOM), if the platform can tell.
#[must_use]
pub fn available_ram_bytes() -> Option<u64> {
    meminfo_ram_bytes().and_then(|(_, avail)| avail)
}

/// Reads `(MemTotal, Option<MemAvailable>)` in bytes in a single `/proc/meminfo` pass.
#[must_use]
pub fn meminfo_ram_bytes() -> Option<(u64, Option<u64>)> {
    #[cfg(target_os = "linux")]
    {
        parse_meminfo_pair(&std::fs::read_to_string("/proc/meminfo").ok()?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Extracts `(MemTotal, Option<MemAvailable>)` (reported in kiB) from `/proc/meminfo` text.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_meminfo_pair(text: &str) -> Option<(u64, Option<u64>)> {
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            total = kib.checked_mul(1024);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kib) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                avail = kib.checked_mul(1024);
            }
        }
        if total.is_some() && avail.is_some() {
            break;
        }
    }
    total.map(|t| (t, avail))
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
    fn parses_mem_total_and_available() {
        let t = "MemTotal:       16384 kB\nMemFree: 1024 kB\nMemAvailable:    6144 kB\n";
        assert_eq!(
            parse_meminfo_pair(t),
            Some((16384 * 1024, Some(6144 * 1024)))
        );
        let no_avail = "MemFree: 1 kB\nMemTotal:       16384 kB\n";
        assert_eq!(parse_meminfo_pair(no_avail), Some((16384 * 1024, None)));
        assert_eq!(parse_meminfo_pair("nothing"), None);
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

    #[cfg(target_os = "linux")]
    #[test]
    fn allocates_2mib_aligned_hugepage_ram() {
        let (ptr, len) = alloc_hugepage_ram(3 * 1024 * 1024).unwrap();
        assert_eq!(len, 4 * 1024 * 1024);
        assert_eq!((ptr as usize) % (2 * 1024 * 1024), 0);
        // SAFETY: writing to the start and end of our freshly mapped 4 MiB region.
        unsafe {
            std::ptr::write_volatile(ptr.cast::<u64>(), 0xDEAD_BEEF_CAFE_BABE);
            let tail = ptr.cast::<u8>().add(len - 8).cast::<u64>();
            std::ptr::write_volatile(tail, 0x1234_5678_9ABC_DEF0);
            assert_eq!(
                std::ptr::read_volatile(ptr.cast::<u64>()),
                0xDEAD_BEEF_CAFE_BABE
            );
            assert_eq!(std::ptr::read_volatile(tail), 0x1234_5678_9ABC_DEF0);
            free_hugepage_ram(ptr, len);
        }
    }
}
