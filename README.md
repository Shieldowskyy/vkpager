# vkpager

[![Release v0.1.17](https://img.shields.io/badge/release-v0.1.17-2ea44f?logo=github&logoColor=white)](https://github.com/Shieldowskyy/vkpager/releases)
[![Pure Rust](https://img.shields.io/badge/language-Pure_Rust-CE422B?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Vulkan](https://img.shields.io/badge/API-Vulkan_1.1%E2%80%931.4-AC162C?logo=vulkan&logoColor=white)](https://www.vulkan.org/)
[![NVIDIA](https://img.shields.io/badge/NVIDIA-VRAM_Offload-76B900?logo=nvidia&logoColor=white)](#why-vkpager)
[![Linux](https://img.shields.io/badge/Linux-x86__64_%7C_aarch64-FCC624?logo=linux&logoColor=black)](#1-one-time-install-no-compiling-no-sudo)

An implicit Vulkan layer written in Rust that tiers memory between VRAM and
pinned host RAM, so applications get slower instead of crashing with
`VK_ERROR_OUT_OF_DEVICE_MEMORY` when VRAM runs out.

## Why `vkpager`?

On Windows (WDDM) and on Linux Mesa drivers (AMD/Intel), running out of physical
VRAM transparently offloads excess GPU memory into system RAM. **On Linux with
the proprietary NVIDIA driver, Vulkan does not automatically offload excess
`DEVICE_LOCAL` VRAM allocations to system RAM by default** — once physical VRAM
fills up, allocations fail hard with `VK_ERROR_OUT_OF_DEVICE_MEMORY` and the
game crashes (or refuses to enable High/Ultra textures on 4–8 GB cards).

`vkpager` works around this limitation entirely in userspace — with **no kernel
modules and no driver patches** — by intercepting Vulkan memory and resource
creation, paging 2D/3D textures in 64 KiB sparse blocks between VRAM and pinned
host RAM, and spilling excess buffers to host memory. The layer remains
vendor-neutral using standard Vulkan APIs and automatically acts as a safe
no-op pass-through on integrated / unified-memory GPUs.

Status: **`v0.1.17` portable Linux release** (`x86_64` & `aarch64`, static CLI
launcher + `glibc 2.28` Vulkan layer; milestones **M0–M8** & **M10** packaging
completed: pass-through layer, stage-1 host-memory allocation spilling `tier`,
per-submit resource tracking and trace replay, stage-2 64 KiB sparse 2D/3D
texture migration `sparse` with timeline semaphores, dynamic
`VK_EXT_memory_budget` watermarks with compositor headroom and
watchdog/app-filter safety nets, built-in zero-dependency Vulkan WSI in-game HUD
overlay (`--hud`), plus DXVK, VKD3D-Proton, Wayland, X11, multi-device, and
multi-GPU compatibility). See [ROADMAP.md](ROADMAP.md).

## Real-World Results & Tested Configuration

Tested on:
- **GPU:** NVIDIA GeForce RTX 3060 Ti (8 GiB VRAM, proprietary Linux driver `620.85.02`)
- **Desktop:** Linux / Wayland (KDE Plasma `kwin_wayland`, with ~1–2 GiB VRAM used by desktop/compositor)

Measured behavior on real workloads:
- **Unreal Engine 5.6 Editor (Vulkan SM6, Hardware Ray Tracing + MegaLights + Lumen, large PIE level):**
  - Sustained **11,500+ PIE frames** on an 8 GiB RTX 3060 Ti with **>10.1 GiB** migrated seamlessly and up to **5.7 GiB** offloaded to host RAM (with **0 OOM crashes**).
  - Eliminated HWRT / MegaLights `VK_ERROR_DEVICE_LOST` and transient OOM crashes via VRAM-pinned RT BVH/SBT buffers, GPU-deferred `DEVICE_ADDRESS` sub-backing teardown, synchronous `emergency_reclaim_vram` slab reclamation, and over-budget `Tiering` host-spill fixes.
- **Unreal Engine 5 Editor (Vulkan SM5, heavy Megascans / level streaming project):**
  - Offloaded up to **3.45 GiB** of textures into pinned host RAM (`ram=3452 / 4786 MiB`) with **~10 GiB** seamlessly migrated back and forth.
  - Sustained **~50 FPS** with **0 OOM crashes** and physical VRAM held safely below saturation (`7.4–7.9 / 8.0 GiB`).
  - Eliminated UE5's `FVulkanTransientResourceAllocator` assertion and mip-tail OOM crashes via sparse-aware `vkGetDevice*MemoryRequirements`, host-RAM mip-tail fallback, and `VK_SHARING_MODE_CONCURRENT` queue-family upgrades.
- **Cyberpunk 2077 (Proton / `vkd3d-proton`, DX12 + Ray Tracing + FSR Frame Generation):**
  - Eliminated `D3D12MA: Out of memory` crashes and drained **100% of sparse textures (~1.6 GiB)** into host RAM cleanly (`0 MiB` QFOT-blocked), while keeping all RT buffers (BVH/SBT/build inputs) and FSR FrameGen / RT denoiser `STORAGE` UAVs & render targets strictly pinned in physical VRAM.
  - *Honest physical limit:* when non-sparse per-frame resources alone (Ray Tracing BVH, G-Buffer, Render Targets, DLSS) plus desktop overhead exceed 8 GiB, PCIe bandwidth still caps FPS — `vkpager` shines most when the **active per-frame working set** fits in VRAM while excess/streamed textures spill to RAM.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — crate structure, dispatch,
  policy, tracking, sparse migration, safety nets, and compatibility layer
- [docs/CONFIG.md](docs/CONFIG.md) — environment variables and safe-testing
  examples
- [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) — measured hardware benchmarks,
  WSI / multi-GPU / DXVK / VKD3D-Proton matrix, limitations, and workarounds
- [docs/DECISIONS.md](docs/DECISIONS.md) — append-only design decision log
- [docs/PACKAGING.md](docs/PACKAGING.md) — Debian/Ubuntu `.deb`, Arch AUR,
  Fedora Copr, and Flatpak Vulkan layer packaging guide

## Workspace layout

- `crates/core` — pure-Rust page pools, page table, LRU eviction policy, budget
  accounting, and trace replay (`#![forbid(unsafe_code)]`, no Vulkan dependency)
- `crates/layer` — implicit Vulkan layer `cdylib` (loader negotiation, dispatch
  firewall, allocation interception, usage tracking, sparse migration engine,
  optional virtual VRAM reporting, built-in WSI in-game HUD overlay)
- `crates/cli` — self-configuring `vkpager` launcher binary (auto-locates
  `libvkpager_layer.so`, generates the implicit-layer manifest, sets env vars
  and Steam/Proton paths, streams live logs to stderr)
- `crates/testapp` — deterministic CPU simulator (`--mode off|tier`) and
  hard-capped real-GPU suites (`gpu-probe`, `gpu-bench`, `gpu-soak`,
  `gpu-compat`)
- `xtask` — build, check, and GPU test automation

## Quick Start (Simple Guide for Gamers)

When a game uses more VRAM than your graphics card physically has, it normally
crashes (`VK_ERROR_OUT_OF_DEVICE_MEMORY`) or blocks High/Ultra textures.
`vkpager` automatically spills excess textures and buffers into your system RAM
so the game slows down slightly instead of crashing.

> **Important:** Use `vkpager` **only in single-player games** (or offline /
> non-anti-cheat modes). Do **not** use it in online multiplayer titles with
> anti-cheat (EAC, BattlEye, etc.).

### 1. One-time install (no compiling, no `sudo`)

Paste this one-liner in your terminal — works on any modern Linux distro
(Ubuntu, Debian, Mint, Pop!_OS, Fedora, Nobara, Bazzite, SteamOS, Arch,
CachyOS, openSUSE, NixOS, etc.):

```bash
curl -fsSL https://github.com/Shieldowskyy/vkpager/releases/latest/download/install.sh | sh
```

*(If your system has `wget` instead of `curl`:
`wget -qO- https://github.com/Shieldowskyy/vkpager/releases/latest/download/install.sh | sh`)*

It downloads the prebuilt portable `vkpager` launcher (`~/.local/bin/vkpager`)
and Vulkan layer (`~/.local/lib/vkpager/libvkpager_layer.so`), verifies the
SHA-256 checksum, and sets everything up automatically.

**Distro packages:** native packages for **Debian/Ubuntu (`.deb`)**,
**Fedora/openSUSE (`.rpm`)**, and **Arch/CachyOS (`.pkg.tar.zst`)** (`x86_64` &
`aarch64`) are attached to every GitHub Release; recipes for **AUR**, **Copr**,
**OBS**, and **Flatpak** are documented in [docs/PACKAGING.md](docs/PACKAGING.md).

To **uninstall** cleanly at any time:

```bash
curl -fsSL https://github.com/Shieldowskyy/vkpager/releases/latest/download/install.sh | sh -s -- --uninstall
```

### 2. Run your game

#### Steam (Proton / DXVK / VKD3D-Proton / Native Vulkan)

Right-click the game in Steam → **Properties** → **General** → **Launch Options**:

- **Stop out-of-VRAM crashes:**
  ```bash
  $HOME/.local/bin/vkpager %command%
  ```
- **With live in-game HUD overlay** (top-right corner by default, works alongside MangoHud):
  ```bash
  $HOME/.local/bin/vkpager --hud %command%
  ```
- **Game refuses to start or locks texture settings ("Not enough VRAM"):**
  ```bash
  $HOME/.local/bin/vkpager --report-vram-mb auto %command%
  ```
  *(Or report a specific VRAM size in MB, e.g. 16 GB:
  `$HOME/.local/bin/vkpager --report-vram-mb 16384 %command%`)*

#### Heroic Games Launcher / Lutris

Add `vkpager` as a wrapper command (use your full `/home/<username>` path, as
launchers do not always expand `$HOME`):

- **Heroic:** *Game Settings* → *Advanced* → *Wrapper command*:
  `/home/<your-user>/.local/bin/vkpager` (add `--report-vram-mb auto` in wrapper arguments if needed)
- **Lutris:** *Configure* → *System options* → *Command prefix*:
  `/home/<your-user>/.local/bin/vkpager --report-vram-mb auto`

#### Flatpak Steam note

If you run the **Flatpak** version of Steam (`com.valvesoftware.Steam`), run
this once so the Flatpak sandbox can read `vkpager`:

```bash
flatpak override --user --filesystem=~/.local/bin:ro --filesystem=~/.local/lib/vkpager:ro com.valvesoftware.Steam
```

#### Terminal / standalone game

```bash
~/.local/bin/vkpager ./game
```

### 3. Quick cheat-sheet (common scenarios)

| Goal | Steam Launch Options |
|------|----------------------|
| Prevent crashes when VRAM runs out | `$HOME/.local/bin/vkpager %command%` |
| Show live in-game VRAM / RAM offload / PCIe HUD overlay | `$HOME/.local/bin/vkpager --hud %command%` |
| Compact single-line HUD bar | `$HOME/.local/bin/vkpager --hud compact %command%` |
| HUD-only overlay (no tiering/paging, pure pass-through for A/B testing) | `$HOME/.local/bin/vkpager --mode off --hud %command%` |
| Bypass minimum-VRAM checks / unlock Ultra textures | `$HOME/.local/bin/vkpager --report-vram-mb auto %command%` |
| Fake 16 GB VRAM specifically | `$HOME/.local/bin/vkpager --report-vram-mb 16384 %command%` |
| Allow using more system RAM (e.g. 35% on a 32+ GB RAM PC) | `$HOME/.local/bin/vkpager --host-fraction 0.35 --report-vram-mb auto %command%` |
| Reduce PCIe transfer spikes during fast camera movement | `$HOME/.local/bin/vkpager --migrate-mbps 1024 %command%` |
| Quiet mode (only print warnings/errors) | `$HOME/.local/bin/vkpager -q %command%` |
| Temporarily disable `vkpager` without clearing options | `VKPAGER_DISABLE=1 $HOME/.local/bin/vkpager %command%` |

### 4. How do I know it's working?

- **In-game HUD (easiest):** add `--hud` (`$HOME/.local/bin/vkpager --hud %command%`)
  to see a live MangoHud-style overlay in the top-right corner showing your mode
  (`SPARSE` / `TIER`), FPS & frame time, physical VRAM bar, system RAM offload
  (`+GiB`), PCIe migration throughput (`MB/s`), and a 48-frame activity graph.
- **From terminal:** you will see `[vkpager] launching ...` followed by
  `sparse mode active`, and `sparse status: vram=... ram=... migrated=...` once
  memory starts paging to RAM.
- **On Steam:** prepend `PROTON_LOG=1` to your Launch Options
  (`PROTON_LOG=1 $HOME/.local/bin/vkpager %command%`), launch the game, and open
  `~/steam-<appid>.log` in your home folder to see the `vkpager` status lines.

---

## Advanced Guide (Power Users & Developers)

### Launcher CLI reference

```text
vkpager [OPTIONS] [--] <COMMAND> [ARGS...]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--mode <sparse\|tier\|passthrough\|off>` | `sparse` | `sparse`: 64 KiB sparse 2D/3D texture paging + buffer host spill (falls back to `tier` on Vulkan 1.0). `tier`: allocation-time host-RAM spill only. `passthrough` / `off`: no-op. |
| `--report-vram-mb <off\|auto\|MB>` | `off` | Virtual VRAM size advertised to the application (`auto` = physical VRAM + pinned host spill pool; `<MB>` = fixed target floor such as `16384`). Never shrinks below physical VRAM. |
| `--vram-fraction <0.0..1.0>` | `0.95` | Fraction of physical VRAM usable by the game before spilling/evicting to RAM (capped by `heapBudget - headroom`). |
| `--host-fraction <0.0..1.0>` | `0.20` | Fraction of total system RAM allowed for the pinned spill pool. |
| `--vram-limit-mb <MB>` | unset | Hard cap on `vkpager`'s virtual VRAM pool in MiB (useful for deterministic overcommit testing without exhausting physical VRAM). |
| `--migrate-mbps <MB/s>` | `2048` | Steady-state background migration bandwidth limit in MiB/s (`0` = unlimited; emergency evictions above the high watermark bypass pacing). |
| `--hud [POS]` | `off` (`top-right` when passed bare) | Live in-game Vulkan swapchain overlay: `top-right` (default, coexists with MangoHud), `top-left`, `bottom-right`, `bottom-left`, `compact` (or `compact-tl`/`compact-br`/`compact-bl`), `off`. |
| `--hud-alpha <0.0..1.0>` | `1.0` | In-game HUD opacity multiplier (`0.0` = transparent, `1.0` = default). |
| `--hud-toggle <KEY[+KEY...]\|off>` | `Shift_R+F11` | Hotkey to toggle the in-game HUD on/off (`off`/`none` disables toggling). |
| `--log <off\|error\|warn\|info\|debug\|trace>` | `info` | Console (`stderr`) log verbosity. |
| `-q`, `--quiet` | off | Suppresses the `[vkpager] launching ...` banner and defaults `--log` to `warn`. |
| `--layer-lib <PATH>` | auto | Explicit path to `libvkpager_layer.so` (also overridable via `VKPAGER_LAYER_LIB`). |
| `--manifest-dir <DIR>` | `~/.cache/vkpager/implicit_layer.d` | Directory where `vkpager_layer.json` is generated. |

What `vkpager` sets up automatically:
1. Locates `libvkpager_layer.so` (checks `--layer-lib`, `VKPAGER_LAYER_LIB`,
   sibling `../lib/vkpager` / `../lib64/vkpager` / `../lib` / `../lib64`,
   `./target/{release,debug}`, and system library paths).
2. Atomically writes `vkpager_layer.json` into `$XDG_CACHE_HOME/vkpager/implicit_layer.d`
   (or `~/.cache/vkpager/implicit_layer.d`) and prepends it to
   `VK_ADD_IMPLICIT_LAYER_PATH`.
3. Under Steam/Proton (`STEAM_COMPAT_DATA_PATH` / `pressure-vessel`), appends
   both the manifest directory and library directory to
   `PRESSURE_VESSEL_FILESYSTEMS_RO` so Steam Linux Runtime (`sniper`) mounts
   them inside the container.

### Building from source

If you prefer compiling from source instead of using the prebuilt release
binaries:

```bash
cargo xtask install      # builds release & installs into ~/.local (or $VKPAGER_PREFIX)
cargo xtask uninstall    # removes ~/.local/{bin/vkpager,lib/vkpager} and ~/.cache/vkpager
```

### Fine-tuning via environment variables

All variables fall back safely to defaults on invalid input (full table in
[docs/CONFIG.md](docs/CONFIG.md)):

- **Watermarks & desktop headroom:**
  - `VKPAGER_VRAM_HEADROOM_MB=256` — physical VRAM reserved for Wayland/X11
    compositors and background apps.
  - `VKPAGER_HIGH_WATERMARK=98` / `VKPAGER_LOW_WATERMARK=94` — VRAM usage
    percentages that trigger trimming to RAM and cap hot-page promotions.
  - `VKPAGER_SPARSE_MIN_KB=256` — minimum resource size (min `64` KiB) eligible
    for sparse residency.
- **Safety, filtering & watchdog:**
  - `VKPAGER_DISABLE=1` — hard kill switch (disables the layer at both Vulkan
    loader and config levels).
  - `VKPAGER_DENY_APPS=foo,bar*` / `VKPAGER_ALLOW_APPS=game.exe` — wildcard
    process filtering (compositors are bypassed automatically unless listed in
    `VKPAGER_ALLOW_APPS`).
  - `VKPAGER_WATCHDOG_MS=2000` — timeline semaphore wait timeout; disables
    further sparse migrations cleanly on timeout or `VK_ERROR_DEVICE_LOST`.
- **Telemetry, tracing & D3D12 descriptor tracking:**
  - `VKPAGER_STATUS_FILE=/tmp/vkpager.status` — rewritten ~1/s in `sparse` mode
    with live pool statistics.
  - `VKPAGER_TRACE=/tmp/game.trace` — records per-submit resource access traces
    for deterministic offline replay (`vkpager-core`).
  - `VKD3D_CONFIG=no_descriptor_buffer` — optional VKD3D-Proton flag for D3D12
    games if tighter per-command descriptor tracking is desired over
    `VK_EXT_descriptor_buffer`'s conservative submit-wide guard.

### Manual setup (without the `vkpager` launcher)

If you prefer loading the implicit Vulkan layer directly without the CLI wrapper
(for example in custom test harnesses or system-wide packaging):

```bash
cargo build --release -p vkpager-layer
mkdir -p /tmp/vkpager && sed "s|@LIBRARY_PATH@|$PWD/target/release/libvkpager_layer.so|" \
  crates/layer/manifest/vkpager_layer.json.in > /tmp/vkpager/vkpager_layer.json

VK_ADD_IMPLICIT_LAYER_PATH=/tmp/vkpager \
  VKPAGER_ENABLE=1 \
  VKPAGER_MODE=sparse \
  VKPAGER_LOG=info \
  vkcube
```

Safe overcommit test on a desktop GPU (caps `vkpager`'s virtual VRAM pool to
64 MiB so paging is exercised without filling physical VRAM):

```bash
./target/release/vkpager --vram-limit-mb 64 ./your_vulkan_app
```

### Interpreting log messages

- `sparse mode active` — sparse 2D/3D texture paging + buffer host spill active
- `sparse status: vram=... ram=... migrated=...` — periodic live paging counters
- `reporting virtual VRAM on heap ...` — virtual VRAM reporting enabled
- `tier mode active` — stage-1 allocation spilling only (e.g. Vulkan 1.0 apps)
- `unified-memory device` or `bypassed` — clean pass-through (integrated/UMA GPU
  or filtered process)

## Development and verification

```bash
cargo xtask check                        # fmt, clippy -D warnings, unit/property/simulation/replay tests
cargo xtask gpu-tests                    # capped hardware suite: probe, bench, soak, deny-list, compat
cargo xtask soak 1800                    # timed GPU soak test in sparse mode (default: 1800 s)
cargo run -p vkpager-testapp -- --mode tier  # deterministic CPU simulation (no GPU needed)
```

## License

Dual-licensed under MIT or Apache-2.0, at your option.
