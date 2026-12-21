# Architecture

See [ROADMAP.md](../ROADMAP.md) sections 1 and 2 for the design goals and
constraints, and [docs/DECISIONS.md](DECISIONS.md) for the rationale behind each
architectural choice.

## Workspace overview

- `crates/core` (`vkpager-core`): pure Rust (`#![forbid(unsafe_code)]`,
  `#![deny(missing_docs)]`, no Vulkan or OS API). Owns `PagePool` (lowest-first
  `BTreeSet<u32>` page recycling and `is_range_free`), `PageTable` (virtual
  allocation -> pages with split/merge), `Tiering` (LRU-by-submit-serial
  eviction with resource class ranks, pinned classes, and 85%/95% watermarks),
  `Budget`, `Clock`/`ManualClock`, and deterministic `TraceEvent` replay.
- `crates/layer` (`vkpager-layer`): implicit Vulkan layer `cdylib`.
  - **Loader negotiation & dispatch firewall** (`proc_addr.rs`, `instance.rs`,
    `device.rs`, `registry.rs`, `ffi.rs`, `guard.rs`, `logging.rs`): exports
    `vkNegotiateLoaderLayerInterfaceVersion` (interface v2), keys instance and
    device tables by loader dispatch pointer, copies the parent `VkDevice`
    dispatch pointer onto private queues/command buffers via
    `ffi::init_child_dispatch`, resolves device pointers from the device link
    (never relying on instance-level `vkGetDeviceProcAddr`), and wraps every
    `extern "system"` entry point in `catch_unwind` (`guard` / `guard_opt`).
  - **Configuration & platform** (`config.rs`, `platform.rs`): parses
    environment variables (invalid values warn and fall back to defaults), reads
    total RAM, and extracts process names (including Wine/Proton `\` paths).
  - **Stage-1 allocation spilling** (`tier.rs`, `memory.rs`): reads
    `VK_EXT_memory_budget`, accounts pure `DEVICE_LOCAL` allocations via
    `core::Budget`, and redirects over-budget plain allocations (or
    post-`VK_ERROR_OUT_OF_DEVICE_MEMORY` failures) to a host-visible coherent
    memory type on a non-device-local heap. Requirement queries are observed,
    never rewritten; if any resource forbids the fallback type, pre-emptive
    spilling switches off automatically.
  - **Usage tracking** (`tracker.rs`, `track.rs`), **sparse migration**
    (`sparse/`), and **safety nets** (`safety.rs`): detailed below.
- `crates/testapp` (`vkpager-testapp`): deterministic CPU simulator
  (`sim.rs`, `stats.rs`) and capped real-GPU harnesses (`gpu.rs` `gpu-probe`,
  `bench.rs` `gpu-bench`, `soak.rs` `gpu-soak`, `compat.rs` `gpu-compat`).
- `xtask`: `cargo xtask check`, `gpu-tests`, and `soak [secs]`.

## Usage tracking (M5)

In `tier` and `sparse` modes every tiered device gets a `Tracker`
(`crates/layer/src/tracker.rs`, pure, unit-tested) fed by hooks in `track.rs`.
Hooks forward the call unchanged (via `DeviceData::track_next`, even on
pass-through devices) and record afterwards, behind `catch_unwind`.

Signal: per `vkQueueSubmit`, the set of `VkDeviceMemory` objects reachable from the
submitted command buffers, via buffers/images bound to them:

- descriptor sets (writes, copies, update templates), push descriptors, and
  push-descriptor templates (incl. Vulkan 1.4 core and `KHR` aliases)
- vertex/index/indirect buffers (incl. `vkCmdDraw*IndirectCount` core and `KHR`),
  transfers (copy/blit/resolve/clear/fill/update, incl. 1.3 `*2` forms)
- render pass framebuffers, imageless attachments, dynamic rendering attachments
- secondary command buffers (up to depth 4); resets/frees drop references

Class of a memory object = strongest class of any bound resource (never downgraded):
pinned (BDA usage or address taken, external memory/DRM modifier, any non-trivial
`pNext` on allocate) > render target (attachment usage) > geometry buffer > texture > staging
(transfer-source-only buffer). Swapchain images are not created through `vkCreateImage`,
so they are never tracked (and never move).

**Not observed (gaps):** acceleration structures, transform feedback, conditional
rendering, query-result copies, `vkCmdDraw*IndirectCountAMD` aliases,
per-resource reads inside `VK_EXT_descriptor_buffer` (covered conservatively by
the M8 sync guard below), and external sparse binds. Memory touched only that
way looks unused, so eviction must not rely on this signal alone.

`VKPAGER_TRACE=file` writes the access stream; `vkpager_core::replay` feeds it
into the policy deterministically.

## Sparse migration (M6)

In `VKPAGER_MODE=sparse`, `crates/layer/src/sparse/` layers asynchronous
64 KiB page migration on top of `vkpager_core::Tiering`:

- `caps.rs`: checks Vulkan 1.1+, `sparseBinding`, `sparseResidencyBuffer` /
  `sparseResidencyImage2D`, and `timelineSemaphore` (1.2 core or
  `VK_KHR_timeline_semaphore`). Picks private transfer and sparse-binding
  queue slots (preferring a spare slot in the app's graphics/compute family
  for transfers, and a dedicated `TRANSFER | SPARSE_BINDING` family for
  `vkQueueBindSparse`), patches `vkCreateDevice` without altering caller
  structs permanently, retries unmodified on failure (fail open), and hides
  added queues in `vkGetDeviceQueue(2)`.
- `arena.rs`: probes sparse buffer and sparse 2D `OPTIMAL` image
  `memoryTypeBits` independently. Allocates 16 MiB (256 × 64 KiB) slabs lazily
  for VRAM and host pools, plus pinned VRAM for opaque image mip tails. Tracks
  per-page GPU busy serials so recycled pages are never overwritten early.
- `resource.rs`: eligibility rules for large buffers (excludes BDA and UBO)
  and 2D `OPTIMAL` color images (excludes attachments, non-standard block
  sizes, mip-tail-only images). Mints synthetic virtual `VkDeviceMemory`
  handles (`0xFE56_4B50_...`) for pure `DEVICE_LOCAL` allocations; non-sparse
  resources bound to a virtual handle lazily materialize real backing memory
  (spilling buffers to host RAM when over budget).
- `migrate.rs`: coordinates two timeline semaphores (`app_timeline` and
  `mig_timeline`) with strict lock order (`engine` -> `submit_gate`; never
  waits under a lock). Copies up to 16 pages per batch through a 1 MiB scratch
  buffer (`cmd_pre` -> `vkQueueBindSparse` -> `cmd_post`), splitting chunks to
  avoid intra-batch page-reuse hazards and deduplicating image subresource
  layout barriers. A background `vkpager-migrate` thread consumes submit
  notifications and calls `Tiering::rebalance(64)`.

On the NVIDIA proprietary driver (`620.85.02`), sparse 2D `OPTIMAL` images
support both VRAM (`memoryTypes[1]`) and host RAM (`memoryTypes[0]`), while
sparse buffers report VRAM only (`memoryTypeBits = 0x2`). The layer therefore
pages 2D images sparsely and spills non-sparse buffers to `memoryTypes[3]`.

## Policy tuning and safety nets (M7)

- **Dynamic budgets & headroom**: `BudgetProber` samples `VK_EXT_memory_budget`
  at most every 500 ms (on `Tier::admit` in `tier` mode, on `vkpager-migrate` in
  `sparse` mode). Per-heap limits use
  `min(fraction * avail, avail - headroom)` where `avail` subtracts only
  untracked in-process VRAM (`heapUsage - ourVramBytes`) to avoid self-usage
  feedback loops. A 4 MiB hysteresis prevents thrashing.
- **Watermarks & slab reclamation**: `core::PagePool` recycles the lowest free
  page index first (`BTreeSet`), packing live pages into lower 16 MiB slabs.
  `Tiering::rebalance` drains VRAM from above `high_watermark` (95%) down to
  `low_watermark` (85%) and caps promotions at `high_watermark`. Upper empty
  VRAM slabs whose pages are GPU-idle are freed back to the driver.
- **App filter & kill switch (`safety.rs`)**: `VKPAGER_DISABLE=1|true`,
  `VKPAGER_DENY_APPS`, `VKPAGER_ALLOW_APPS`, and a built-in compositor deny
  list match executable basename, `argv[0]` (including Wine/Proton `\` paths),
  and `VkApplicationInfo::pApplicationName`.
- **Watchdog & device-lost circuit breaker**: strict lock order
  `gpu_serial (0) -> state (1) -> submit_gate (2)`; timeline waits run outside
  `state` and `submit_gate` with `VKPAGER_WATCHDOG_MS` timeout. Timeout or
  `VK_ERROR_DEVICE_LOST` trips the watchdog permanently for the device and
  avoids resetting potentially in-flight command buffers.

## Compatibility layer fixes (M8)

- **Multi-device, multi-GPU & `vkGetInstanceProcAddr`**: `DeviceData` holds
  `track_next: NextTable` unconditionally so pass-through devices (e.g. UMA /
  `llvmpipe`) forward cleanly even when a device hook was resolved via
  `vkGetInstanceProcAddr` (common in Wine/Proton). `caps::detect` skips
  `vkCreateDevice` augmentation on non-discrete heaps
  (`Tier::has_discrete_heaps`). `VKPAGER_TRACE` appends `.<seq>` for secondary
  devices so concurrent devices never clobber one trace file.
- **DXVK / VKD3D-Proton hooks**: `is_image_eligible` accepts
  `VkImageFormatListCreateInfo` in `pNext` (unlocking `MUTABLE_FORMAT` typeless
  D3D11/D3D12 textures for sparse paging). `try_virtual_allocate` and
  `chain_is_redirectable` accept `VkMemoryAllocateFlagsInfo` with
  `deviceMask == 0` and at most `DEVICE_ADDRESS`, replaying those flags on
  lazy materialization (with duplicate-race cleanup for free-threaded binds) and
  preserving `pNext` in `vkBind*Memory2(KHR)`. Added hooks for
  `vkGetDevice{Buffer,Image}MemoryRequirements(KHR)`,
  `vkSetDeviceMemoryPriorityEXT`, `vkMapMemory2(KHR)`, `vkUnmapMemory(2)(KHR)`,
  `vkGetDeviceMemoryOpaqueCaptureAddress(KHR)`, push-descriptor templates, and
  KHR indirect-count aliases.
- **`VK_EXT_descriptor_buffer` sync guard**: when an app enables
  `VK_EXT_descriptor_buffer`, `wrap_queue_submit(2)` waits on and marks busy all
  live sparse resources conservatively so `vkQueueBindSparse` cannot race with
  bindless descriptor-buffer shader reads.
