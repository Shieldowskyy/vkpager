# Compatibility and baseline

## Baseline behavior (not yet measured on hardware)

Expected on the primary machine (proprietary NVIDIA driver, 8 GB VRAM): device-local
allocation fails with `VK_ERROR_OUT_OF_DEVICE_MEMORY` at the VRAM limit. This has
**not** been verified on the GPU: the maintainer's desktop shares the VRAM, so
M2 ships a simulation only. A real-GPU probe must be capped (headroom for the
compositor) and is future work.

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
