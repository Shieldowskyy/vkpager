# Compatibility and baseline

## Baseline behavior

On the primary machine (RTX 3060 Ti, proprietary NVIDIA driver `620.85.02`, 8 GiB
VRAM, Wayland desktop), the desktop compositor shares `GPU0` VRAM. To avoid
crashing the desktop, real-GPU tests never allocate near the physical 8 GiB limit;
instead they hard-cap working sets (`<= 256 MiB`) and simulate overcommit via
`VKPAGER_VRAM_LIMIT_MB` or `VKPAGER_VRAM_FRACTION`.

Expected uncapped baseline on discrete GPUs without a tiering layer: device-local
allocations fail with `VK_ERROR_OUT_OF_DEVICE_MEMORY` once VRAM is exhausted.
Although the NVIDIA driver advertises `VK_EXT_pageable_device_local_memory`,
paging requires explicit opt-in and does not prevent OOM across uncooperative
applications.

## Simulation (`vkpager-testapp`)

Deterministic, no GPU. Example (simulated 8 GiB VRAM, 4 GiB host pool, 12 GiB working set):

```
cargo run -p vkpager-testapp -- --mode off
cargo run -p vkpager-testapp -- --mode tier
```

| mode | probe | render loop | frame p50 / p99 (ms, simulated) |
|------|-------|-------------|-------------------------------|
| off  | OOM at 8192 MiB | cannot start | - |
| tier | OOM at 12288 MiB | runs | 41.1 / 66.1 |

The cost model uses round, unmeasured numbers (VRAM 300 GiB/s, PCIe 12 GiB/s); only the
relative behavior is meaningful. Output is one JSON object (see `--help` text on error).

## Allocation spilling on the primary machine (M4, measured)

RTX 3060 Ti, proprietary driver. Test: `vkpager-testapp gpu-probe` (hard-capped
at 1 GiB) with `VKPAGER_MODE=tier VKPAGER_VRAM_FRACTION=0.01`, which makes the
layer's VRAM limit tiny so spilling is exercised without exhausting VRAM.

- Without the layer, 4 x 16 MiB device-local chunks allocate and fill normally.
- With the layer, 16 x 16 MiB chunks all succeed; 12 are redirected to pinned
  host memory, the GPU fills them successfully, and accounting returns to zero
  on free. Validation layer (stacked below ours): no errors.
- **Finding:** buffers accept the host fallback type, but optimal-tiling images
  (e.g. vkcube's swapchain-related images) report a `memoryTypeBits` without it.
  The layer detects this per device and then spills only after a real
  `VK_ERROR_OUT_OF_DEVICE_MEMORY`, never pre-emptively. Moving images out of VRAM
  therefore needs sparse binding (M6).
- `vkcube` in `tier` mode, default and tiny limits: runs normally, no validation errors.

## Tracking overhead and signal check (M5, measured)

RTX 3060 Ti, `tier` mode, release build, wall-clock cost measured inside the hooks
(includes the two `Instant::now()` calls, so slightly pessimistic):

| workload | tracked calls | cost per call | cost per submit |
|----------|---------------|---------------|-----------------|
| vkcube, 600 frames | ~5 per frame | 3-5 us | 16-26 us (~0.1-0.15% of a 16.7 ms frame) |

This is a tiny workload; real engines issue orders of magnitude more tracked
commands per frame, so re-measure with a real title in M8. Validation layer
(stacked below): no errors.

Signal correctness: `cargo xtask gpu-tests` runs the capped probe, which fills
chunk *k* in submit *k*; the trace shows exactly one distinct memory object per
submit, and replaying it into the policy (pools smaller than the working set)
evicts and promotes with invariants intact. The same trace and a vkcube trace
are committed as fixtures for `core/tests/replay.rs`.

## Sparse migration benchmark on the primary machine (M6, measured)

RTX 3060 Ti, proprietary driver `620.85.02`, Wayland desktop. `VK_LAYER_KHRONOS_validation`
is not installed on this host, so validation-layer sync checking was not run here.
Hardware finding:

- Sparse 2D `OPTIMAL` images report `memoryTypeBits = 0x3` (both `memoryTypes[1]`
  VRAM and `memoryTypes[0]` pinned host RAM on heap 1).
- Sparse buffers report `memoryTypeBits = 0x2` (VRAM only), so `sparse` mode
  runs in hybrid configuration: sparse 2D optimal images (including mip tails)
  page asynchronously between VRAM and host RAM, while non-sparse buffers spill
  to `memoryTypes[3]` when over budget.
- `vkcube` requests a Vulkan 1.0 instance API, so `sparse` mode gracefully falls
  back to `tier` mode.

Workload: `vkpager-testapp gpu-bench --working-set-mib 96 --frames 120`
(1 pinned 1024x1024 RT, 17 x 1024x1024 RGBA8 2D textures — 9 with 10-level mip
chains and opaque mip tails — 5 x 4 MiB buffers + 4 MiB scratch; virtual VRAM
pool capped at `64 MiB` via `VKPAGER_VRAM_LIMIT_MB=64`, i.e. ~1.5x overcommit;
every buffer and texture mip 0 + mip tail verified bit-exact after the loop):

| mode | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | hitches | migrated | verified |
|------|----------|----------|----------|----------|---------|----------|----------|
| off (no layer) | 0.105 | 0.114 | 0.129 | 0.219 | 1 | 0 B | yes |
| tier (64 MiB cap) | 0.114 | 0.126 | 0.267 | 0.272 | 3 | 0 B | yes |
| sparse (64 MiB cap) | 2.674 | 3.372 | 3.485 | 3.545 | 0 | 105.4 MiB (108 batches) | yes |

In `sparse` mode, all 6 non-sparse 4 MiB buffers spilled to host memory type 3,
4 VRAM slabs + 2 host slabs were allocated, tracking overhead was 623 ns/call
(10.4 us/submit), and teardown reported 0 live allocations / 0 leaked pages.
In `cargo xtask gpu-tests` (`--frames 90`), `sparse` likewise completed with
`p50=2.824 ms`, `p95=3.366 ms`, `p99=3.563 ms`, `hitches=0`, `verified_ok=true`.

## Soak test and safety checks (M7, measured)

RTX 3060 Ti, driver `620.85.02`, `VKPAGER_MODE=sparse VKPAGER_VRAM_LIMIT_MB=64`,
96 MiB working set (full create -> upload -> 3-phase migrate -> bit-exact readback
verify -> destroy per cycle):

| run | cycles | total frames | elapsed | frame p50 / p95 / p99 / max (ms) | RSS start -> end | leaked | device_lost | verified |
|-----|--------|--------------|---------|----------------------------------|------------------|--------|-------------|----------|
| `gpu-tests` 4c | 4 | 120 | 2.17 s | 1.141 / 3.513 / 3.715 / 3.726 | 42,984 -> 44,508 KiB | 0 | 0 | yes |
| `cargo xtask soak 90` | 130 | 11,700 | 90.07 s | 2.869 / 3.940 / 4.768 / 7.479 | 42,956 -> 45,232 KiB | 0 | 0 | yes |

Additional checks:
- Deterministic core churn soak (`long_soak_churn_no_leaks`, 10,000 submits with
  oscillating VRAM limits): invariants intact, `(0, 0, 0)` after free.
- `VKPAGER_DENY_APPS=vkpager-testapp` verified in `cargo xtask gpu-tests` to
  bypass the layer cleanly.
- Full 30-minute soak is available via `cargo xtask soak` (default 1800 s).

## Compatibility matrix (M8, measured)

Host environment: RTX 3060 Ti (`GPU0`, proprietary driver `620.85.02`, Vulkan
`1.4.357`, discrete 8 GiB VRAM) + Mesa `llvmpipe` (`GPU1`, Mesa `26.3.2`, Vulkan
`1.4.363`, CPU/UMA), Wayland session (`wayland-1`) + Xwayland (`:0`). Active
system layers stacked alongside `vkpager`: `VK_LAYER_NV_optimus`,
`VK_LAYER_NV_present`, `VK_LAYER_MESA_device_select`, `VK_LAYER_MANGOHUD_overlay_*`,
`VK_LAYER_FROG_gamescope_wsi_x86_64`, `VK_LAYER_VALVE_steam_*`.
`VK_LAYER_KHRONOS_validation` is not installed on this host.

All GPU tests used capped working sets (`<= 96 MiB`) and virtual VRAM limits
(`VKPAGER_VRAM_LIMIT_MB=48` or `64`).

| target | API / WSI | modes tested | result | migration / tracking notes |
|--------|-----------|--------------|--------|----------------------------|
| `vkpager-testapp gpu-compat` | Vulkan 1.3 (headless, `MUTABLE_FORMAT` + `VkImageFormatListCreateInfo`, `VkMemoryAllocateFlagsInfo(DEVICE_ADDRESS)`, `vkGetDeviceImageMemoryRequirements`, `vkBind*Memory2`, `vkSetDeviceMemoryPriorityEXT`, `vkMapMemory2KHR`) | `sparse` (48 MiB cap) | **Pass** (`verified_ok: true`, 0 live allocs) | 28.0 MiB migrated in 28 batches (3 VRAM + 2 host slabs); `watchdog_trips=0`; `compat.trace` + `compat.trace.1` isolated |
| Multi-device per process | 2 concurrent `VkDevice`s on `GPU0` (destroy A while B stays active) | `sparse` (48 MiB cap) | **Pass** (`multi_device_ok: true`) | Independent dispatch keys, workers, virtual memory handles, and trace files (`TRACE_SEQ`) |
| Multi-GPU / UMA coexistence | Concurrent `VkDevice`s on `GPU0` (RTX 3060 Ti) + `GPU1` (`llvmpipe`) | `sparse` (48 MiB cap) | **Pass** (`devices_tested: 2`, `multi_gpu_ok: true`) | `GPU0` active sparse; `GPU1` skipped augmentation (`unified-memory device`) and forwarded cleanly |
| `vkcube` (`GPU0`) | Vulkan 1.0, Wayland / X11 XCB / X11 Xlib | `off`, `tier`, `sparse` | **Pass** (all 9 combos, 0 leaks) | Vulkan 1.0 falls back from `sparse` to `tier`; tracking 6.4–7.4 us/submit (1201–1396 ns/call) |
| `vkcube` (`GPU1`, `llvmpipe`) | Vulkan 1.0, Wayland / X11 XCB | `sparse` | **Pass** (pass-through) | Clean UMA pass-through |
| `vkcubepp` (`GPU0`) | Vulkan 1.0, Wayland / X11 XCB | `sparse` | **Pass** (0 leaks) | Falls back to `tier`; tracking 8.1–10.1 us/submit (1520–1906 ns/call) |
| **DXVK** (`GE-Proton11-17`, offscreen D3D11 harness, 80 MiB WS, 16 `R8G8B8A8_TYPELESS` textures + UNORM/SRGB SRVs + 4 buffers) | D3D11 -> Vulkan (`Binding model: Descriptor heap`) | `off`, `tier`, `sparse` (48 MiB cap) | **Pass** (`verified_ok: true`, 0 leaks) | `tier`: 5.0 us/submit (564 ns/call). `sparse`: **40.0 MiB migrated in 40 batches**, spilled 16 + 32 MiB non-sparse buffers to host RAM, `sparse_q=(1, 1)` (DXVK used `(1, 0)`), 53.0 us/submit (includes `mig_timeline` waits), `watchdog_trips=0` |
| **VKD3D-Proton** (`GE-Proton11-17`, offscreen D3D12 harness, 80 MiB WS, 16 `R8G8B8A8_UNORM` textures + 4 buffers) | D3D12 -> Vulkan (default `VK_EXT_descriptor_buffer`) | `off`, `tier`, `sparse` (48 MiB cap) | **Pass** (`verified_ok: true`, 0 leaks) | `tier`: 3.4 us/submit (382 ns/call). `sparse`: **69.9 MiB migrated in 74 batches**, `transfer_q=(0, 5)`, `sparse_q=(3, 0)`, 17.2 us/submit (1955 ns/call), `watchdog_trips=0` |
| **VKD3D-Proton** (`GE-Proton11-17`, `VKD3D_CONFIG=no_descriptor_buffer`) | D3D12 -> Vulkan (descriptor sets) | `sparse` (48 MiB cap) | **Pass** (`verified_ok: true`, 0 leaks) | **69.9 MiB migrated in 74 batches**, 12.6 us/submit (1431 ns/call), `watchdog_trips=0` |

Note on Proton testing scope: commercial Steam titles were intentionally **not**
launched to respect the host desktop's shared VRAM safety cap and single-player /
anti-cheat policy. DXVK and VKD3D-Proton were exercised directly with standalone
80 MiB offscreen D3D11 and D3D12 executables running under `GE-Proton11-17`'s
Wine (`wine-11.0 (Staging)`) with Proton's bundled `d3d11.dll`, `dxgi.dll`,
`d3d12.dll`, and `d3d12core.dll`.

## Known good, known limitations, and workarounds

**Known good:**
- Single-player D3D11 (DXVK) and D3D12 (VKD3D-Proton) textures with
  `MUTABLE_FORMAT` + `VkImageFormatListCreateInfo` migrate sparsely across VRAM
  and system RAM with bit-exact integrity.
- Mixed `VkDeviceMemory` allocations carrying `VkMemoryAllocateFlagsInfo`
  (`DEVICE_ADDRESS`, `deviceMask == 0`) work with `SHADER_DEVICE_ADDRESS`
  buffers and `vkBindBufferMemory2` / `vkBindImageMemory2` (preserving `pNext`).
- Devices that claim extra queues on family 0 or transfer families (DXVK taking
  `(1, 0)`, VKD3D-Proton taking `(0, 0..4)`) coexist with `vkpager`'s hidden
  queues automatically.
- `VK_EXT_pageable_device_local_memory` (`vkSetDeviceMemoryPriorityEXT`),
  `VK_KHR_map_memory2`, `VK_KHR_maintenance4` (`vkGetDevice*MemoryRequirements`),
  and `vkGetInstanceProcAddr`-resolved device hooks are handled cleanly without
  exposing virtual `vmem` handles to the driver.

**Known limitations and workarounds:**
- **NVIDIA sparse buffers are VRAM-only (`buf_bits=0x2`):** 2D and 3D optimal
  color images expose a host sparse memory type (`img_bits=0x3`). Non-sparse
  buffers automatically use host-spill fallback on `memoryTypes[3]` when over
  budget.
- **Pinned resource classes:** 1D images, MSAA, render targets, depth-stencil
  attachments, swapchain images, external/imported/exported memory, DRM format
  modifiers, non-standard block sizes, opaque mip tails, BDA buffers, and UBOs
  are pinned in VRAM rather than paged sparsely.
- **`VK_EXT_descriptor_buffer` sync scope:** `vkGetDescriptorEXT` tracks which
  sparse image views are written into bindless descriptor buffers, feeding
  per-submit LRU touches and scoping GPU `mig_timeline` waits to descriptor-
  exposed resources (falling back to all live sparse resources only if
  `vkGetDescriptorEXT` was never observed). Optional D3D12 flag if classic
  descriptor sets are still preferred: `VKD3D_CONFIG=no_descriptor_buffer`.
- **D3D12 `CreatePlacedResource` (`VK_IMAGE_CREATE_ALIAS_BIT`) and UE5 / Cyberpunk / HWRT / FSR FrameGen:**
  pure sampled 2D/3D textures (including `VK_IMAGE_CREATE_ALIAS_BIT`) are
  promoted to sparse residency (`ALIAS` stripped), while `STORAGE_IMAGE` UAVs
  (FSR FrameGen optical flow / motion vectors / history, RT denoisers, Lumen
  caches), `COLOR_ATTACHMENT` / `DEPTH_STENCIL_ATTACHMENT` render targets, and
  Ray Tracing buffers (`ACCELERATION_STRUCTURE_STORAGE`,
  `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY`, `SHADER_BINDING_TABLE`,
  `MICROMAP_STORAGE`) remain strictly pinned in physical VRAM (`allow_host_spill
  = false`, never sparse, never using `VK_EXT_external_memory_host`). Destroyed
  `DEVICE_ADDRESS` sub-backings are freed only after `app_timeline` completes,
  and real VRAM OOM triggers synchronous `emergency_reclaim_vram` slab
  reclamation of cold textures before retrying. Host buffer spills `>= 2 MiB`
  (without `DEVICE_ADDRESS`) use 2 MiB-aligned `MADV_HUGEPAGE` regions via
  `VK_EXT_external_memory_host` when supported. For very large UE5 HWRT +
  MegaLights scenes that spill more than 20% of system RAM, increase the host
  pool via `VKPAGER_HOST_FRACTION=0.45`.
- **Games with strict minimum-VRAM startup checks:** by default the layer
  reports real physical VRAM. Pass `--report-vram-mb auto` (or an explicit MiB
  value such as `--report-vram-mb 16384` / `VKPAGER_REPORT_VRAM_MB`) to advertise
  virtual VRAM on the primary `DEVICE_LOCAL` heap and `heapBudget`.
- **Vulkan 1.0 applications (`vkcube`, `vkcubepp`):** `sparse` mode requires
  Vulkan 1.1+ instance API (plus timeline semaphores); older apps gracefully
  fall back to `tier` mode.
- **Anti-cheat and multiplayer titles:** use `vkpager` for single-player workloads
  only; bypass specific executables with `VKPAGER_DENY_APPS` or globally with
  `VKPAGER_DISABLE=1`.

## Comparison against baseline and existing approaches (behavior only)

No source code from external tiering projects was read or copied; this compares
high-level architectural behavior and concepts only.

| approach | allocation-time overcommit | optimal 2D texture eviction | tracking / sync model | failure mode & desktop safety |
|----------|----------------------------|-----------------------------|-----------------------|-------------------------------|
| **Baseline (no layer)** | Fails with `VK_ERROR_OUT_OF_DEVICE_MEMORY` | None | None | App crash / device loss |
| **Allocation-redirect layers** (concept, e.g. `tier`-style) | Redirects compatible buffer allocations to host-visible coherent RAM | Cannot move already-allocated `OPTIMAL` images whose `memoryTypeBits` exclude host RAM | Minimal / none | Pre-emptive spill can break incompatible resources unless detected; low CPU overhead (< 1 us/call) |
| **Sparse-residency tiering layers** (concept, e.g. `sparse`-style) | Virtual handles + lazy backing + host spill for non-sparse buffers | Pages 64 KiB tiles of 2D optimal images between VRAM and pinned host RAM | Per-submit usage signal + async copy/rebind queues + timeline semaphores | Higher submit overhead during active migration (tens of us/submit); requires watchdog, headroom, and fail-open fallbacks |
| **`vkpager` `tier` (M4/M5)** | Budget-aware host spill (`memoryTypes[3]`); auto-switches to post-OOM only if a resource forbids fallback | None (keeps optimal images intact) | ~88 Vulkan hooks, 0.4–1.9 us/call | Never modifies `VkDeviceCreateInfo`; safe fallback on Vulkan 1.0 and UMA |
| **`vkpager` `sparse` (M6–M8)** | Virtual `vmem` handles + lazy materialization + host spill for buffers | Hybrid: sparse 2D optimal color images (incl. `MUTABLE_FORMAT` + format lists) paged on `vkpager-migrate` | Timeline semaphores, strict 3-lock order, `VK_EXT_descriptor_buffer` guard | Watchdog + `VK_ERROR_DEVICE_LOST` circuit breaker + built-in compositor deny list + dynamic `VK_EXT_memory_budget` headroom |
