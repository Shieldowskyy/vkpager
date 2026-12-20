# Architecture

Skeleton. See ROADMAP.md section 1 and 2 for the design intent.

- `crates/core`: page pools, page table, eviction policy (pure Rust, no unsafe).
- `crates/layer`: Vulkan layer cdylib (loader interface, dispatch, hooks).
- `crates/testapp`: stress and frame-time benchmark.
- `xtask`: build and check automation.
