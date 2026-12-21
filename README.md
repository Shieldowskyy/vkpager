# vkpager

An implicit Vulkan layer written in Rust that tiers memory between VRAM and
pinned host RAM, so applications get slower instead of crashing with
`VK_ERROR_OUT_OF_DEVICE_MEMORY` when VRAM runs out.

Status: milestones **M0–M8 completed** on Linux `x86_64` (pass-through layer,
stage-1 host-memory allocation spilling `tier`, per-submit resource tracking and
trace replay, stage-2 64 KiB sparse 2D texture migration `sparse` with timeline
semaphores, dynamic `VK_EXT_memory_budget` watermarks with compositor headroom
and watchdog/app-filter safety nets, plus DXVK, VKD3D-Proton, Wayland, X11,
multi-device, and multi-GPU compatibility). Next: **M9** (portability pass) and
**M10** (packaging and `v0.1.0` release). See [ROADMAP.md](ROADMAP.md).

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — crate structure, dispatch,
  policy, tracking, sparse migration, safety nets, and compatibility layer
- [docs/CONFIG.md](docs/CONFIG.md) — environment variables and safe-testing
  examples
- [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) — measured hardware benchmarks,
  WSI / multi-GPU / DXVK / VKD3D-Proton matrix, limitations, and workarounds
- [docs/DECISIONS.md](docs/DECISIONS.md) — append-only design decision log

## Workspace layout

- `crates/core` — pure-Rust page pools, page table, LRU eviction policy, budget
  accounting, and trace replay (`#![forbid(unsafe_code)]`, no Vulkan dependency)
- `crates/layer` — implicit Vulkan layer `cdylib` (loader negotiation, dispatch
  firewall, allocation interception, usage tracking, sparse migration engine)
- `crates/testapp` — deterministic CPU simulator (`--mode off|tier`) and
  hard-capped real-GPU suites (`gpu-probe`, `gpu-bench`, `gpu-soak`,
  `gpu-compat`)
- `xtask` — build, check, and GPU test automation

## Trying the layer

Build the release library and generate a local implicit-layer manifest:

```bash
cargo build --release -p vkpager-layer
mkdir -p /tmp/vkpager && sed "s|@LIBRARY_PATH@|$PWD/target/release/libvkpager_layer.so|" \
  crates/layer/manifest/vkpager_layer.json.in > /tmp/vkpager/vkpager_layer.json
```

Run an application in `sparse` mode (recommended; automatically falls back to
`tier` on Vulkan 1.0 or when sparse residency / timeline semaphores are
unavailable, and passes through untouched on UMA / integrated / CPU GPUs):

```bash
VK_ADD_IMPLICIT_LAYER_PATH=/tmp/vkpager VKPAGER_ENABLE=1 VKPAGER_MODE=sparse VKPAGER_LOG=info vkcube
```

For stage-1 whole-allocation spilling only:

```bash
VK_ADD_IMPLICIT_LAYER_PATH=/tmp/vkpager VKPAGER_ENABLE=1 VKPAGER_MODE=tier VKPAGER_LOG=info <app>
```

For single-player Proton/Steam titles (do **not** use with anti-cheat
multiplayer titles), set launch options to:

```bash
VK_ADD_IMPLICIT_LAYER_PATH=/tmp/vkpager VKPAGER_ENABLE=1 VKPAGER_MODE=sparse %command%
```

Outside Steam (standalone Wine, Lutris, Heroic), set the same environment
variables in the game's launch environment. If Steam Linux Runtime (`sniper`)
hides the manifest directory inside the container, also add
`PRESSURE_VESSEL_FILESYSTEMS_RW=/tmp/vkpager` (untested).

To verify the layer loaded, add `VKPAGER_LOG=info` (for Steam, add `PROTON_LOG=1`
and check `~/steam-<appid>.log`) and look for:

- `sparse mode active` — sparse 2D texture paging is active
- `tier mode active` — stage-1 allocation spilling only (e.g. Vulkan 1.0 apps)
- `unified-memory device` or `bypassed` — pass-through (no-op)

Useful safety and diagnostic variables (full reference in
[docs/CONFIG.md](docs/CONFIG.md)):

- `VKPAGER_DISABLE=1` — hard kill switch
- `VKPAGER_DENY_APPS=foo,bar*` — per-application bypass (compositors are
  bypassed by default unless explicitly listed in `VKPAGER_ALLOW_APPS`)
- `VKPAGER_VRAM_LIMIT_MB=64` — hard cap on the virtual VRAM pool for safe
  overcommit testing without exhausting physical VRAM
- `VKPAGER_LOG=error|warn|info|debug|trace` — stderr logging level

## Development and verification

```bash
cargo xtask check                        # fmt, clippy -D warnings, unit/property/simulation/replay tests
cargo xtask gpu-tests                    # capped hardware suite: probe, bench, soak, deny-list, compat
cargo xtask soak 1800                    # timed GPU soak test in sparse mode (default: 1800 s)
cargo run -p vkpager-testapp -- --mode tier  # deterministic CPU simulation (no GPU needed)
```

## License

Dual-licensed under MIT or Apache-2.0, at your option.
