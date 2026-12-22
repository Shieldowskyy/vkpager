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
  firewall, allocation interception, usage tracking, sparse migration engine,
  optional virtual VRAM reporting)
- `crates/cli` — self-configuring `vkpager` launcher binary (auto-locates
  `libvkpager_layer.so`, generates the implicit-layer manifest, sets env vars
  and Steam/Proton paths, streams live logs to stderr)
- `crates/testapp` — deterministic CPU simulator (`--mode off|tier`) and
  hard-capped real-GPU suites (`gpu-probe`, `gpu-bench`, `gpu-soak`,
  `gpu-compat`)
- `xtask` — build, check, and GPU test automation

## Trying the layer

Build the release layer and launcher binary:

```bash
cargo build --release -p vkpager-layer -p vkpager
```

Launch any Vulkan game or app directly with `vkpager` — it automatically finds
`libvkpager_layer.so`, writes `vkpager_layer.json` into your cache directory,
sets `VK_ADD_IMPLICIT_LAYER_PATH`, `VKPAGER_ENABLE=1`, `VKPAGER_MODE=sparse`,
and `VKPAGER_LOG=info`, and prints live migration status to the console:

```bash
./target/release/vkpager ./game --fullscreen
```

To advertise more VRAM than physically installed (e.g. to pass a game's minimum
VRAM check on a low-VRAM GPU), use `--report-vram-mb`:

```bash
# Advertise real VRAM + pinned host spill pool automatically:
./target/release/vkpager --report-vram-mb auto ./game

# Or advertise a fixed virtual VRAM size in MiB (e.g. 16 GiB):
./target/release/vkpager --report-vram-mb 16384 ./game
```

For single-player Proton/Steam titles (do **not** use with anti-cheat
multiplayer titles), set Steam Launch Options to:

```bash
/path/to/vkpager %command%
# or with virtual VRAM reporting:
/path/to/vkpager --report-vram-mb auto %command%
```

When invoked under Steam/Proton, `vkpager` also appends the manifest and library
directories to `PRESSURE_VESSEL_FILESYSTEMS_RO` automatically so Steam Linux
Runtime (`sniper`) exposes them inside the container.

You can also configure the layer manually via environment variables without the
launcher (see [docs/CONFIG.md](docs/CONFIG.md)):

```bash
mkdir -p /tmp/vkpager && sed "s|@LIBRARY_PATH@|$PWD/target/release/libvkpager_layer.so|" \
  crates/layer/manifest/vkpager_layer.json.in > /tmp/vkpager/vkpager_layer.json
VK_ADD_IMPLICIT_LAYER_PATH=/tmp/vkpager VKPAGER_ENABLE=1 VKPAGER_MODE=sparse VKPAGER_LOG=info vkcube
```

Console log lines to look for with `VKPAGER_LOG=info` (default in the launcher;
for Steam, add `PROTON_LOG=1` and check `~/steam-<appid>.log`):

- `sparse mode active` — sparse 2D/3D texture & buffer paging is active
- `sparse status: vram=... ram=... migrated=...` — periodic live offload progress
- `reporting virtual VRAM on heap ...` — virtual VRAM reporting is active
- `tier mode active` — stage-1 allocation spilling only (e.g. Vulkan 1.0 apps)
- `unified-memory device` or `bypassed` — pass-through (no-op)

Useful safety and diagnostic variables (full reference in
[docs/CONFIG.md](docs/CONFIG.md)):

- `VKPAGER_DISABLE=1` — hard kill switch
- `VKPAGER_REPORT_VRAM_MB=auto|<MB>` — opt-in virtual VRAM reporting
- `VKPAGER_DENY_APPS=foo,bar*` — per-application bypass (compositors are
  bypassed by default unless explicitly listed in `VKPAGER_ALLOW_APPS`)
- `VKPAGER_VRAM_LIMIT_MB=64` — hard cap on the virtual VRAM pool for safe
  overcommit testing without exhausting physical VRAM
- `VKPAGER_LOG=off|error|warn|info|debug|trace` — stderr logging level

## Development and verification

```bash
cargo xtask check                        # fmt, clippy -D warnings, unit/property/simulation/replay tests
cargo xtask gpu-tests                    # capped hardware suite: probe, bench, soak, deny-list, compat
cargo xtask soak 1800                    # timed GPU soak test in sparse mode (default: 1800 s)
cargo run -p vkpager-testapp -- --mode tier  # deterministic CPU simulation (no GPU needed)
```

## License

Dual-licensed under MIT or Apache-2.0, at your option.
