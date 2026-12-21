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
