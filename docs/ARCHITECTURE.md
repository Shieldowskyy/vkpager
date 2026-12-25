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
  - **Loader negotiation, dispatch firewall & virtual VRAM reporting**
    (`proc_addr.rs`, `instance.rs`, `device.rs`, `registry.rs`, `ffi.rs`,
    `guard.rs`, `logging.rs`): exports `vkNegotiateLoaderLayerInterfaceVersion`
    (interface v2), keys instance and device tables by loader dispatch pointer,
    copies the parent `VkDevice` dispatch pointer onto private queues/command
    buffers via `ffi::init_child_dispatch`, resolves device pointers from the
    device link (never relying on instance-level `vkGetDeviceProcAddr`), wraps
    every `extern "system"` entry point in `catch_unwind` (`guard` /
    `guard_opt`), and optionally inflates the primary `DEVICE_LOCAL` heap size
    and `VK_EXT_memory_budget::heapBudget` in
    `vkGetPhysicalDeviceMemoryProperties(2)(KHR)` when `VKPAGER_REPORT_VRAM_MB`
    is set (while internal layer queries go straight to `next_get_instance_proc_addr`
    so physical budget accounting always sees real VRAM).
  - **Configuration & platform** (`config.rs`, `platform.rs`): parses
    environment variables (invalid values warn and fall back to defaults), reads
    total RAM, and extracts process names (including Wine/Proton `\` paths).
  - **Stage-1 allocation spilling** (`tier.rs`, `memory.rs`): reads
    `VK_EXT_memory_budget`, accounts pure `DEVICE_LOCAL` and Resizable BAR
    (`DEVICE_LOCAL | HOST_VISIBLE` sharing a VRAM heap) allocations via
    `core::Budget`, and redirects over-budget plain allocations (or
    post-`VK_ERROR_OUT_OF_DEVICE_MEMORY` failures) to a host-visible coherent
    memory type on a non-device-local heap when host-property compatible.
    Requirement queries are observed, never rewritten; if any resource forbids
    the fallback type, pre-emptive spilling switches off automatically.
  - **Usage tracking** (`tracker.rs`, `track.rs`), **sparse migration**
    (`sparse/`), and **safety nets** (`safety.rs`): detailed below.
- `crates/cli` (`vkpager`): pure-`std` self-configuring launcher binary.
  Locates `libvkpager_layer.so`, atomically writes `vkpager_layer.json` into
  the user cache directory, configures `VK_ADD_IMPLICIT_LAYER_PATH`,
  `VKPAGER_ENABLE=1`, `VKPAGER_MODE`, `VKPAGER_LOG`, and Steam/Proton
  `PRESSURE_VESSEL_FILESYSTEMS_RO`, then `exec`s the target process with
  inherited console stdout/stderr.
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
  transfers (copy/blit/resolve/clear/fill/update, incl. 1.3 `*2` forms), and
  buffer/image pipeline/event barriers (providing LRU signal even under
  bindless / `VK_EXT_descriptor_buffer` workloads)
- render pass framebuffers, imageless attachments, implicit `VkRenderPass`
  attachment `finalLayout` transitions (flushed on `vkCmdEndRenderPass(2)`),
  and dynamic rendering attachments
- secondary command buffers (up to depth 4); resets/frees drop references;
  `vkCmdBindDescriptorBuffersEXT` usage is propagated per command buffer

Class of a memory object = strongest class of any bound resource (never downgraded):
pinned (BDA usage or address taken, external memory/DRM modifier, any non-trivial
`pNext` on allocate) > render target (attachment usage) > geometry buffer > texture > staging
(transfer-source-only buffer). Swapchain images are not created through `vkCreateImage`,
so they are never tracked (and never move).

- **Not observed (gaps):** transform feedback, conditional rendering,
  query-result copies, and `vkCmdDraw*IndirectCountAMD` aliases. Memory touched
  only that way looks unused, so eviction must not rely on this signal alone.
  (`VK_KHR_acceleration_structure`, `VK_EXT_descriptor_buffer`,
  `VK_EXT_descriptor_heap`, and application `vkQueueBindSparse` calls are
  tracked and synchronized.)

`VKPAGER_TRACE=file` writes the access stream; `vkpager_core::replay` feeds it
into the policy deterministically.

## Sparse migration (M6)

In `VKPAGER_MODE=sparse`, `crates/layer/src/sparse/` layers asynchronous
64 KiB page migration on top of `vkpager_core::Tiering`:

- `caps.rs`: checks Vulkan 1.1+, `sparseBinding`, `sparseResidencyBuffer` /
  `sparseResidencyImage2D` / `sparseResidencyImage3D`, and `timelineSemaphore`
  (1.2 core or `VK_KHR_timeline_semaphore`). Picks private transfer and
  sparse-binding queue slots (preferring a spare slot in the app's
  graphics/compute family for transfers, and a dedicated
  `TRANSFER | SPARSE_BINDING` family for `vkQueueBindSparse`), patches
  `vkCreateDevice` without altering caller structs permanently, retries
  unmodified on failure (fail open), and hides added queues in
  `vkGetDeviceQueue(2)`.
- `arena.rs`: probes sparse buffer, sparse 2D, and sparse 3D `OPTIMAL` image
  `memoryTypeBits` independently. Allocates 16 MiB (256 × 64 KiB) slabs lazily
  for VRAM and host pools, plus pinned VRAM for opaque image mip tails. Tracks
  per-page GPU busy serials so recycled pages are never overwritten early.
- `resource.rs`: eligibility rules for large buffers (excludes BDA and UBO)
  and 2D/3D `OPTIMAL` color images (excludes attachments, non-standard block
  sizes, mip-tail-only images, and `CONCURRENT` images whose family list omits
  the migrator's transfer family). Mints synthetic virtual `VkDeviceMemory`
  handles (`0xFE56_4B50_...`) for pure `DEVICE_LOCAL` allocations. Non-aliasing
  non-sparse resources sharing a sub-allocator `vmem` get a refcounted
  `SubBacking` (freed immediately on destroy for plain handles, or deferred
  until `app_timeline >= app_serial` for `DEVICE_ADDRESS` handles so in-flight
  RT/BDA GPU reads complete safely) so large VMA/DXVK chunks are never
  double-allocated, while contained D3D12 placed sub-buffers share that
  `SubBacking` at exact relative offsets and overlapping, full-span,
  `VK_IMAGE_CREATE_ALIAS_BIT`, or application `vkQueueBindSparse` resources
  materialize a shared full-size `real_backing` with `memoryTypeBits`
  validation. Ray Tracing buffers (`ACCELERATION_STRUCTURE_*`,
  `SHADER_BINDING_TABLE`, `MICROMAP_STORAGE`) and per-frame images
  (`COLOR_ATTACHMENT`, `DEPTH_STENCIL_ATTACHMENT`, `STORAGE` UAVs such as FSR
  FrameGen optical flow and RT denoisers) stay pinned in physical VRAM (never
  sparse, `allow_host_spill = false`), and `DEVICE_ADDRESS` spills never use
  `VK_EXT_external_memory_host` imports.
- `migrate.rs`: coordinates two timeline semaphores (`app_timeline` and
  `mig_timeline`) with strict lock order (`gpu_serial` -> `state` ->
  `submit_gate`; never waits under `state`). `wrap_queue_submit(2)` injects
  `mig_timeline` waits directly into each non-empty `VkSubmitInfo(2)` batch so
  the driver enforces exact cross-queue memory visibility, and initial sparse
  binds rely on GPU timeline waits instead of blocking the CPU. Tracks
  per-`(mip, layer)` image layouts and `EXCLUSIVE` queue-family ownership
  across `vkCmdPipelineBarrier(2)`, `vkCmdWaitEvents(2)`, and `VkRenderPass`
  `finalLayout` transitions, deferring images currently owned by a foreign
  queue family. Uses 4 pipelined ring slots of 4 MiB scratch (64 pages/batch,
  256 pages = 16 MiB per rebalance), copies non-colliding buffer pages directly
  `src -> dst` (staging only WAR-colliding buffer moves and optimal images
  through scratch), paces steady-state throughput via `VKPAGER_MIGRATE_MBPS`
  (bypassed during emergency eviction above `high_watermark`), rolls back
  unexecuted `Tiering` moves on any failure via `Tiering::revert_moves`, and
  wakes the `vkpager-migrate` worker on sparse touches and periodically on
  quiet submits.

On the NVIDIA proprietary driver (`620.85.02`), sparse 2D/3D `OPTIMAL` images
support both VRAM (`memoryTypes[1]`) and host RAM (`memoryTypes[0]`), while
sparse buffers report VRAM only (`memoryTypeBits = 0x2`). The layer therefore
pages 2D/3D images sparsely and spills non-sparse buffers to `memoryTypes[3]`.

## Policy tuning and safety nets (M7)

- **Dynamic budgets & headroom**: `BudgetProber` samples `VK_EXT_memory_budget`
  and `MemAvailable` (`/proc/meminfo`) at most every 500 ms (on `Tier::admit` /
  `host_reserve` in `tier` mode, on `vkpager-migrate` in `sparse` mode).
  Per-heap VRAM limits use `min(fraction * avail, avail - headroom)` where
  `avail` subtracts only untracked in-process VRAM (`heapUsage - ourVramBytes`),
  and host-RAM limits preserve up to 1 GiB (`min(1 GiB, MemTotal / 8)`) of free
  system RAM without self-usage feedback so pinned DMA allocations cannot drive
  Linux into `oom-killer` (dropping idle host-slab hysteresis to 0 under host
  memory pressure). A 4 MiB hysteresis prevents thrashing.
- **Watermarks, compaction & slab reclamation**: `core::PagePool` recycles the
  lowest free page index first (`BTreeSet`), packing live pages into lower
  16 MiB slabs. `Tiering::rebalance` drains VRAM from above `high_watermark`
  (98%) down to `low_watermark` (94%) and caps promotions at `high_watermark`.
  When VRAM slab footprint stays above target due to fragmentation,
  `Tiering::compact_vram` packs upper-slab pages down into lower free holes.
  Empty GPU-idle upper VRAM slabs and excess empty host slabs are freed back to
  the driver unconditionally on worker ticks. On real
  `VK_ERROR_OUT_OF_DEVICE_MEMORY`, `emergency_reclaim_vram` synchronously
  drains deferred `SubBacking`s, evicts and compacts sparse VRAM slabs, waits
  for `mig_timeline`, and reclaims empty 16 MiB slabs before retrying VRAM (or
  spilling via `Tier::force_host`), while initial sparse binds fall back
  directly to host RAM without failing on soft caps.
- **App filter & kill switch (`safety.rs`)**: `VKPAGER_DISABLE=1|true`,
  `VKPAGER_DENY_APPS`, `VKPAGER_ALLOW_APPS`, and a built-in compositor deny
  list match executable basename, `argv[0]` (including Wine/Proton `\` paths),
  and `VkApplicationInfo::pApplicationName`.
- **Watchdog & device-lost circuit breaker**: strict lock order
  `gpu_serial (0) -> state (1) -> submit_gate (2)`; timeline waits run outside
  `state` with `VKPAGER_WATCHDOG_MS` windows. Heavy loading or shader-compile
  dispatches extend the wait while `app_timeline` or `mig_timeline` advances
  (and tolerate transient busy windows up to 3 consecutive zero-progress
  windows), tripping the circuit breaker permanently only on sustained GPU
  stalls or immediate `VK_ERROR_DEVICE_LOST`. Application `vkQueueBindSparse`
  and shared-queue `vkQueueWaitIdle` calls are serialized under `submit_gate`.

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
- **`VK_EXT_descriptor_buffer` & `VK_EXT_descriptor_heap` sync guard**: when an
  app enables `VK_EXT_descriptor_buffer` or `VK_EXT_descriptor_heap`, `track.rs`
  hooks `vkCmdBindDescriptorBuffersEXT`, `vkGetDescriptorEXT`,
  `vkCmdBindResourceHeapEXT` (plus secondary descriptor-heap inheritance), and
  `vkWriteResourceDescriptorsEXT`, recording exposed sparse images and buffer/image
  barrier references. Only submits that actually bound a descriptor buffer or
  resource heap apply the scoped bindless GPU wait and busy-serial mark.
