//! Pure-Rust core of vkpager: page pools, page table and eviction policy.
//!
//! This crate has no Vulkan dependency, no OS-specific API and no `unsafe`,
//! so it builds and is tested on every target Rust supports.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[cfg(test)]
mod tests {
    #[test]
    fn crate_builds() {}
}
