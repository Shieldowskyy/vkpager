# Decisions (append-only)

Format: date, decision, alternatives considered, reason.

## 2026-12-20: License
- Decision: MIT OR Apache-2.0 dual license.
- Alternatives: GPL-3.0.
- Reason: maintainer's choice; permissive and common in the Rust ecosystem.

## 2026-12-20: Name, minimum Vulkan version, scope
- Name stays `vkpager`. Minimum Vulkan instance version 1.1 with extension fallbacks.
- v0.1 statistics are log-based only (no on-screen overlay).
- Post-Linux targets: Windows x86_64 first, then Android arm64.

## 2026-12-20: Layer is opt-in via VKPAGER_ENABLE=1 until tiering works
- Decision: manifest sets `enable_environment` VKPAGER_ENABLE=1 (and `disable_environment` VKPAGER_DISABLE=1).
- Alternatives: enabled by default.
- Reason: a half-finished layer must not affect every Vulkan app on the system. Revisit at M10.

## 2026-12-20: Device dispatch resolved via the device link
- Decision: device function pointers come from the `next_get_device_proc_addr` in the loader's device link, not from the instance-level `vkGetDeviceProcAddr`.
- Reason: the instance-level lookup returned null from inside the layer chain and crashed `ash::Device::load` (found with vkcube).

## 2026-12-20: testapp is a simulation first
- Decision: M2 testapp is a deterministic CPU simulation with JSON output; no Vulkan allocation.
- Alternatives: real VRAM exhaustion test.
- Reason: maintainer's desktop shares the GPU and could crash. A capped real-GPU mode comes later.

## 2026-12-20: Eviction policy is LRU by submit serial (not CLOCK)
- Decision: victims ordered by (class rank, last-use serial, use count in a serial window, larger first); pinned classes (Pinned, RenderTarget) are never evicted; allocations used in the current submit are protected.
- Alternatives: CLOCK (second chance).
- Reason: the layer sees exact submit serials, so CLOCK's sampled reference bit adds nothing. Victim scan is O(allocations); acceptable at this granularity, can be indexed later if tracking shows it matters.

## 2026-12-20: Core only decides, the layer executes
- Decision: `Tiering` does bookkeeping and returns `Move`s; it never copies data. A move is "from stays valid until the copy completes" by convention of the caller.
- Reason: keeps core free of Vulkan and unsafe, and makes it deterministic to test.

## 2026-12-20: M4 redirects whole allocations; no arena sub-allocator yet
- Decision: the layer returns the driver's own `VkDeviceMemory` handles. Device-local allocations over the VRAM budget (or failing with out-of-memory) are re-issued with a host-visible+coherent memory type. Accounting uses `core::Budget`.
- Alternatives: arena sub-allocator over page pools with fake handles (ROADMAP M4 text).
- Reason: no handle translation means no risk of missing a `VkDeviceMemory` entry point (map, bind, export, ...), which is the main hazard to real applications. Arenas are only needed once pages migrate (M6), so they move there.

## 2026-12-20: Never advertise a memory type the driver did not
- Decision: requirement queries are observed, not edited. If a resource's `memoryTypeBits` lacks the fallback type, pre-emptive spilling is disabled for the device; spilling after a real OOM remains.
- Alternatives: OR the fallback bit into every mask (ROADMAP M4 text).
- Reason: lying to the application is not spec-conformant; for optimal images on NVIDIA it would bind images to unsupported memory. Fail open takes priority.

## 2026-12-20: Only plain allocations are redirected
- Dedicated, exported/imported, device-address and unknown `pNext` structures pass through (still counted against the VRAM budget).
- `VK_EXT_memory_budget` is read only when the device supports it and the app requested Vulkan 1.1+; vkGetPhysicalDeviceMemoryProperties(2) are not modified.

## 2026-12-20: Usage signal is memory-object granular
- Decision: tracking resolves submits to `VkDeviceMemory` objects (not sub-ranges), because M4 moves whole allocations. Class is the strongest class of any bound resource and never downgrades.
- Alternatives: per-resource ranges (needed once sparse paging moves pages, M6).
- Reason: matches current granularity; cheap; conservative toward pinning.

## 2026-12-20: Trace is first-sighting based
- Decision: an allocation appears in the trace (`A` line) just before the first submit that references it, with its class at that moment; class upgrades afterwards are not replayed.
- Reason: class is unknown at `vkAllocateMemory`. Never-referenced memory has no accesses and is irrelevant to policy.

## 2026-12-21: Per-class sparse memory-type probing (NVIDIA `buf_bits=0x2, img_bits=0x3`)
- Decision: `probe_memory_types` enables sparse buffers and sparse 2D `OPTIMAL` images independently. On drivers where only 2D images expose a non-`DEVICE_LOCAL` sparse memory type (verified on RTX 3060 Ti, driver `620.85.02`: `img_bits=0x3` includes `memoryTypes[0]` on heap 1, while `buf_bits=0x2` is VRAM-only), the layer pages 2D images sparsely and keeps buffers non-sparse using budget-aware host-spill fallback on `memoryTypes[3]`. Slab `copy_buffer`s are created only when `sparse_buffers` is enabled.
- Alternatives: require common VRAM+host memory types for both classes (fell back completely to M4 `tier` mode on NVIDIA).
- Reason: textures dominate real VRAM usage, and NVIDIA's `memoryTypes[0]` (`propertyFlags = 0`) explicitly supports sparse optimal 2D images while rejecting buffers.

## 2026-12-21: Virtual `VkDeviceMemory` with lazy materialization
- Decision: in `sparse` mode, pure `DEVICE_LOCAL` allocations (with empty, priority-only, or sparse-dedicated `pNext`) return synthetic handles tagged `0xFE56_4B50_...`. Sparse resources bind pages from `SlabArena`; non-sparse resources bound to a virtual handle lazily materialize real driver backing (spilling to host fallback when over budget and compatible).
- Reason: avoids upfront VRAM consumption for sparse resources while remaining transparent to non-sparse resources (render targets, BDA buffers, swapchain).

## 2026-12-21: Scratch-buffered migration DAG with timeline semaphores
- Decision: migration batches copy `<= 16` pages (1 MiB scratch) in order: `from -> scratch`, barrier, buffer `scratch -> to`, `vkQueueBindSparse`, image `scratch -> to` + layout restore, synchronized via `app_timeline` and `mig_timeline` with strict lock order (`engine` -> `submit_gate`). Each chunk waits for `mig_timeline` before reusing `cmd_pre` / `cmd_post`.
- Alternatives: direct `from -> to` buffer copies without scratch; pipelining multiple chunks on one command-buffer pair.
- Reason: scratch eliminates arbitrary intra-batch page-reuse cycles between evictions and promotions; waiting per chunk before command-buffer reset prevents resetting in-flight GPU work.

## 2026-12-21: Dynamic budget headroom formula avoids self-usage feedback
- Decision: `limit = min(fraction * avail, avail - headroom)` with `avail = min(heapSize, heapBudget) - max(0, heapUsage - ourVramBytes)`, 4 MiB hysteresis, 500 ms poll interval, and default headroom 256 MiB.
- Alternatives: subtracting `headroom` after `fraction * budget` (collapsed small test fractions to 0); subtracting raw `heapUsage` (shrank the pool because of our own allocations).
- Reason: matches Vulkan spec semantics where `heapBudget` already includes the current process's usage while preserving a real cushion for the compositor.

## 2026-12-21: Lowest-first page recycling and watermark trimming (85% / 95%)
- Decision: `PagePool` uses a `BTreeSet<u32>` so recycled pages are reused lowest-index first, letting upper 16 MiB slabs drain completely and be freed via `vkFreeMemory` once GPU-idle. `Tiering::rebalance` trims above 95% down toward 85% and caps hot promotions at 95%.
- Reason: dynamic budget shrinking requires both logical eviction and physical slab reclamation without oscillating on every submit.

## 2026-12-21: Watchdog circuit breaker and built-in compositor guard
- Decision: `gpu_serial` (Lock 0) serializes `Migrator`'s command buffers across bounded `vkWaitSemaphores` calls outside `state`/`submit_gate`. On timeout or `VK_ERROR_DEVICE_LOST`, the watchdog trips permanently for that device and leaves in-flight command buffers untouched. Compositors are bypassed by default unless listed in `VKPAGER_ALLOW_APPS`.
- Reason: fail open takes priority; a stuck migration must never hang or corrupt the desktop.

## 2026-12-22: DXVK / VKD3D-Proton compatibility surface (M8)
- Decision: allow `VkImageFormatListCreateInfo` in sparse 2D image `pNext` chains and `VkMemoryAllocateFlagsInfo` (`deviceMask == 0`, only `DEVICE_ADDRESS`) in `vmem` / redirectable allocations; hook `VK_KHR_maintenance4`, `VK_EXT_pageable_device_local_memory`, `VK_KHR_map_memory2`, and `vkGetDeviceMemoryOpaqueCaptureAddress(KHR)`; resolve device hooks via `vkGetInstanceProcAddr` when downstream supports them; skip sparse augmentation on UMA devices; conservatively synchronize all live sparse resources when `VK_EXT_descriptor_buffer` is enabled.
- Alternatives: keep strict `p_next.is_null()` (rejected nearly all DXVK/VKD3D-Proton typeless textures and heaps); ignore `VK_EXT_descriptor_buffer` (risks races with bindless descriptor-buffer reads).
- Reason: validated with real GE-Proton11-17 DXVK (40 MiB migrated) and VKD3D-Proton (69.9 MiB migrated), plus multi-device and RTX 3060 Ti + `llvmpipe` multi-GPU coexistence.

## 2026-12-22: Game-readiness fixes (spec-compliant submit sync, mixed `vmem`, subresource layouts/QFOT, pipelining, rollback, ReBAR)
- Decision:
  1. Inject `mig_timeline` waits directly into each non-empty `VkSubmitInfo` / `VkSubmitInfo2` batch (rather than prepending an empty semaphore-only submit) and remove the synchronous CPU wait from `bind_sparse_resource`.
  2. Allocate exact-sized per-resource `SubBacking`s at offset 0 for non-aliasing non-sparse resources bound to a virtual `vmem` (freed on resource destroy), reserving full-size shared `real_backing` (with `memoryTypeBits` validation) for `VK_IMAGE_CREATE_ALIAS_BIT` images.
  3. Track per-`(mip, layer)` image layouts and `EXCLUSIVE` queue-family ownership across `vkCmdPipelineBarrier(2)` and `vkCmdWaitEvents(2)`, deferring migrations for images owned by a foreign queue family and rejecting `CONCURRENT` sparse images whose family list excludes the migrator's transfer family.
  4. Upgrade the migrator to 4 pipelined ring slots × 4 MiB scratch (64 pages/batch, 16 MiB rebalance budget), roll back unexecuted `Tiering` moves via `Tiering::revert_moves` on any failure, add `Tiering::compact_vram` + host slab reclamation, remove the 512 MiB `MIN_POOL_BYTES` overcommit floor, account ReBAR `DEVICE_LOCAL | HOST_VISIBLE` VRAM types, and restore sensible defaults (`vram_fraction=0.90`, `headroom=256 MiB`, `sparse_min_kb=256`, watermarks `85%/95%`).
- Reason: eliminates Vulkan spec UB on async sparse migration, double-allocation of 128–256 MiB VMA/DXVK sub-allocator blocks, mipmap/QFOT corruption, texture-streaming stutters, and VRAM/RAM slab leaks in real DXVK/VKD3D-Proton and native Vulkan games.

## 2026-12-22: Direct buffer copies, scoped descriptor-buffer/render-pass tracking, sparse 3D images, and bandwidth pacing
- Decision:
  1. Copy non-WAR-colliding sparse buffer pages directly `src -> dst` in `record_cmd_pre`, staging through scratch only when a move's destination page is read by another move in the same chunk (halving PCIe/VRAM transfer traffic for buffer migrations).
  2. Scope conservative `VK_EXT_descriptor_buffer` synchronization to submits whose primary or secondary command buffers actually called `vkCmdBindDescriptorBuffersEXT`; record buffer/image references from `vkCmdPipelineBarrier(2)` and `vkCmdWaitEvents(2)` for bindless LRU accuracy; and hook `vkCreateRenderPass(2)` / `vkDestroyRenderPass` / `vkCmdEndRenderPass(2)` so implicit attachment `finalLayout` transitions update per-subresource image layout state.
  3. Detect, enable, probe, and tile `VK_IMAGE_TYPE_3D` sparse images (`sparseResidencyImage3D`) across `(x, y, z)` 64 KiB standard blocks.
  4. Add a token-bucket migration bandwidth pacer (`VKPAGER_MIGRATE_MBPS`, default `2048` MiB/s; `0` = unlimited) that smooths steady-state promotions and compaction across multi-submit frames while bypassing rate limits during emergency eviction above `VKPAGER_HIGH_WATERMARK`.
- Reason: cuts migration PCIe overhead in half for buffers, avoids false all-resource stalls and layout desyncs in modern DXVK/VKD3D-Proton engines, extends sparse paging to 3D volumetric textures, and prevents background migration bursts from causing frame-time spikes.

## 2026-12-22: Opt-in virtual VRAM reporting and self-configuring `vkpager` launcher CLI
- Decision:
  1. Add opt-in `VKPAGER_REPORT_VRAM_MB` (`off`/`0` default, `auto` = real VRAM + pinned host spill pool, or explicit MiB) hooking `vkGetPhysicalDeviceMemoryProperties`, `vkGetPhysicalDeviceMemoryProperties2`, and `vkGetPhysicalDeviceMemoryProperties2KHR` (including `VkPhysicalDeviceMemoryBudgetPropertiesEXT::heapBudget`). Only the largest `DEVICE_LOCAL` heap is inflated (leaving 256 MiB BAR heaps untouched), values never shrink below real VRAM, UMA/non-tiered/denied apps are untouched, and internal layer queries bypass our hooks via `next_get_instance_proc_addr`.
  2. Add a pure-`std` `crates/cli` (`vkpager`) launcher binary that locates `libvkpager_layer.so`, atomically writes `vkpager_layer.json` into the user cache dir, sets `VK_ADD_IMPLICIT_LAYER_PATH`, `VKPAGER_ENABLE=1`, `VKPAGER_MODE=sparse`, `VKPAGER_LOG=info`, and Steam/Proton `PRESSURE_VESSEL_FILESYSTEMS_RO`, then `exec`s the target command with inherited console output; emit throttled 5-second `info` migration status lines from the sparse worker.
- Alternatives: always inflate reported VRAM by default (risks causing games that don't need it to allocate huge unnecessary caches); rely on shell wrapper scripts (brittle path quoting and Steam container setup).
- Reason: lets users launch games with a single command (`vkpager ./game` or Steam `vkpager %command%`) with live console telemetry, and optionally bypass strict minimum-VRAM startup gates on low-VRAM GPUs without breaking default behavior for other workloads.

## 2026-12-22: VRAM scratch ring, 2 MiB HugePage host imports, 64 MiB host slabs, and UE5 / Lumen / RT hardening
- Decision:
  1. Allocate the migrator's `4 x 4 MiB` scratch ring in `DEVICE_LOCAL` VRAM when the VRAM budget is `>= 256 MiB` (falling back per slot to host-visible memory and accounting VRAM scratch bytes in `pinned_vram_bytes`), and grow host-RAM sparse slabs to `64 MiB` (`1024 x 64 KiB`, `32 x 2 MiB` compound pages) while keeping VRAM slabs at `16 MiB` for fine-grained reclamation.
  2. Enable `VK_EXT_external_memory_host` when supported and back host-RAM buffer spills `>= 2 MiB` with 2 MiB-aligned `mmap` + `madvise(MADV_HUGEPAGE)` mappings (`HostHugeImporter`), unmapping strictly after driver `vkFreeMemory` / `vkDestroyDevice` returns and failing open to ordinary `vkAllocateMemory` on any driver refusal.
  3. Add an optional non-`HOST_VISIBLE` host-RAM fallback (`device_only_fallback`, e.g. NVIDIA `memoryTypes[0]`) so non-sparse `IMAGE_TILING_OPTIMAL` images can spill to system RAM on VRAM exhaustion; allow D3D12 `CreatePlacedResource` (`VK_IMAGE_CREATE_ALIAS_BIT`) pure sampled/transfer 2D/3D textures to become sparse (stripping `ALIAS`) while keeping aliased `STORAGE` / attachment RenderGraph targets non-sparse.
  4. Protect `STORAGE_IMAGE` sparse resources (UE5 Lumen 2D/3D caches, Virtual Shadow Maps) at higher eviction resistance than ordinary `SAMPLED` textures, proactively evict cold sparse textures (`evict_for_vram_need`) before materializing or allocating VRAM-critical resources (Render Targets, Ray Tracing BVH/SBT, BDA Nanite/Lumen buffers, and Resizable BAR `DEVICE_LOCAL | HOST_VISIBLE` buffers), and hook `vkGetDescriptorEXT` + `VK_KHR_acceleration_structure` for scoped bindless descriptor-buffer sync/LRU touches and RT BVH pinning.
  5. Order every migration batch after `g.mig_serial` across `transfer_queue` and `sparse_queue` and chain cross-queue `app_timeline` signals after `prev_app` when an application switches queues, satisfying Vulkan's strictly monotonic timeline-semaphore signal execution rules (`VUID-03242` / `VUID-03245`) and eliminating multi-cycle soak stalls.
- Alternatives: keep `scratch_buf` in host RAM (caused 3 PCIe traversals per image tile move and PCIe round-trips on VRAM compaction); rely on default 4 KiB pages under `THP=[madvise]`; reject all `VK_IMAGE_CREATE_ALIAS_BIT` textures (excluded most UE5 D3D12 placed textures).
- Reason: minimizes PCIe bandwidth and GPU/IOMMU TLB misses, keeps ReBAR, Lumen, Nanite, and Ray Tracing BVH data in physical VRAM while offloading streamed world textures to HugePage-backed RAM, and prevents OOM crashes in D3D12 placed-resource engines such as Unreal Engine 5.

## 2026-12-24: Built-in zero-dependency WSI in-game HUD overlay (`--hud` / `VKPAGER_HUD`)
- Decision:
  1. Render an opt-in MangoHud-style overlay directly inside `vkpager-layer` by hooking `vkCreateSwapchainKHR`, `vkDestroySwapchainKHR`, and `vkQueuePresentKHR` (`crates/layer/src/hud/`). Default anchor is `top-right` (with `top-left`, `bottom-right`, `bottom-left`, and single-line `compact` variants) so it coexists cleanly alongside MangoHud's default `top-left`.
  2. Use pre-assembled SPIR-V 1.0 vertex/fragment shaders, an embedded 8x12 monospace bitmap font with horizontal scanline run merging and drop shadows, sRGB-aware color linearization, DPI auto-scaling (`1x`/`2x`/`3x`), and a single instanced `TRIANGLE_STRIP` draw call per presented frame (zero descriptor sets, zero push constants, zero external font/UI/C crates).
  3. Fail open strictly: patch `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT` into eligible swapchains (retrying unmodified on refusal), wait at most `50 ms` on per-slot fences, chain incoming `vkQueuePresentKHR` wait semaphores into the HUD submit under `SparseEngine::submit_gate`, and bypass denied/compositor processes via `is_app_allowed`.
- Alternatives: external ImGui / `freetype` / `ab_glyph` dependencies (bloats binary size, complicates `cargo-deny` and `glibc 2.28` cross-compilation); standalone external MangoHud script polling `VKPAGER_STATUS_FILE` (adds extra setup steps for gamers and cannot highlight per-frame PCIe migration spikes).
- Reason: gives gamers immediate visual confirmation of mode (`SPARSE` / `TIER` / `WATCHDOG` / `PASSTHRU`), FPS/frame time, physical VRAM vs. system RAM offload, virtual VRAM reporting, and per-frame PCIe migration throughput with a single `--hud` flag while keeping portable static/cross builds 100% dependency-free.

## 2026-12-24: Reliability hardening (D3D12 placed-buffer aliasing, external `vkQueueBindSparse`, `VK_EXT_descriptor_heap`, dynamic `MemAvailable`, progressive watchdog)
- Decision:
  1. Track `[vmem_offset, size)` and refcounted `owners` on `SubBacking` records, pre-scan `vkBindBufferMemory2` / `vkBindImageMemory2` batches for overlapping `vmem` intervals, share containing `SubBacking`s at relative byte offsets, and promote full-coverage (`offset == 0 && req.size >= vm.size`) or overlapping non-sparse binds onto `VirtualMem::real_backing`.
  2. Hook `vkQueueBindSparse` and `vkQueueWaitIdle` to serialize queue access against `vkpager-migrate` (`submit_gate`), detect `VK_ERROR_DEVICE_LOST`, and lazily materialize `VirtualMem::real_backing` whenever an application passes a virtual `vmem` handle as a tile pool to its own `vkQueueBindSparse`.
  3. Support DXVK / VKD3D-Proton's `VK_EXT_descriptor_heap` model (`vkCmdBindResourceHeapEXT`, secondary `VkCommandBufferInheritanceDescriptorHeapInfoEXT`, and `vkWriteResourceDescriptorsEXT`) alongside `VK_EXT_descriptor_buffer`, and pin `VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT` + `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR` (`0x0010_0000`) buffers.
  4. Poll `MemAvailable` from `/proc/meminfo` every 500 ms across `Tier` and `SparseEngine`, preserving up to 1 GiB (`min(1 GiB, MemTotal / 8)`) of system RAM headroom without self-usage feedback and dropping idle host-slab hysteresis to 0 under host RAM pressure.
  5. Make `Watchdog` progressive (`evaluate_wait`): trip immediately on `VK_ERROR_DEVICE_LOST`, extend waits when `app_timeline` or `mig_timeline` advances during heavy shader-compile / loading screens, and require 3 consecutive zero-progress timeout windows before permanently disabling sparse migrations.
- Reason: closes five real-game reliability hazards (D3D12 placed-buffer aliasing corruption, `SIGSEGV` / queue races on app-owned `vkQueueBindSparse`, bindless `VK_EXT_descriptor_heap` desync in modern DXVK, Linux `oom-killer` under high host RAM pressure, and false watchdog trips on multi-second loading dispatches).

## 2026-12-24: Full-VRAM utilization policy and true physical GPU VRAM HUD reporting
- Decision:
  1. Compute per-heap process VRAM ceiling as `min(heapSize * vram_fraction, min(heapSize, heapBudget) - headroom)` and subtract untracked in-process VRAM (`heapUsage - ourVramBytes`) afterwards, rather than multiplying `(heapBudget - untracked)` by `vram_fraction`.
  2. Raise default `vram_fraction` from `0.90` to `0.95` and default `low_watermark_pct` / `high_watermark_pct` from `85% / 95%` to `94% / 98%`, and balance `tier.force_vram` on `vmem` `SubBacking` / `real_backing` VRAM allocations.
  3. Display total physical GPU VRAM (`external_vram + process_vram` / `phys_vram_bytes`, e.g. `X.X / 8.0G`) in the WSI HUD overlay unless an explicit `--vram-limit-mb` test cap is active.
- Reason: previously, multiplying `(heapBudget - untracked)` by `0.90` after desktop usage and non-vmem Render Target / ReBAR allocations, combined with an `85%` low-watermark drain, left ~1–1.5 GiB of an 8 GiB GPU idle while displaying the shrunk sparse-only sub-budget (`~3.0 GiB`) as the HUD's VRAM denominator.

## 2026-12-24: QFOT-safe eviction filtering, `CONCURRENT` sparse upgrades, UE5 requirements matching, and dynamic `VK_EXT_memory_priority` steering (`v0.1.5`–`v0.1.10`)
- Decision:
  1. Push QFOT (`is_image_migratable`) filtering directly into `Tiering` (`allocate_with_filter`, `evict_vram_pages_with_filter`, `rebalance_with_filter`) so blocked images never cause head-of-line blocking or spurious `VK_ERROR_OUT_OF_DEVICE_MEMORY` on bind.
  2. Allow over-budget (`vram_used > high_pages`) and emergency evictions to fall back to `is_protected` (current-submit bindless-touched) `ResourceClass::Texture` allocations only — sparing active `STORAGE`/RT (`GeometryBuffer`) and `Pinned`/`RenderTarget` resources — and return after Step A to avoid bindless ping-pong. Increase emergency rebalance budget 4× (64 MiB/submit) and poll `VK_EXT_memory_budget` every 100 ms.
  3. Upgrade `VK_SHARING_MODE_EXCLUSIVE` sparse images to `VK_SHARING_MODE_CONCURRENT` across all active app queue families + `transfer_family` (when ≥2 distinct families exist), and patch matching sparse flags + `CONCURRENT` sharing mode in `vkGetDevice*MemoryRequirements(KHR)` so UE5's `FVulkanTransientResourceAllocator` sees exact sparse sizes.
  4. Fall back to `host_type` when allocating opaque sparse mip tails if `vram_type` returns `VK_ERROR_OUT_OF_DEVICE_MEMORY`, and log rate-limited `sparse eviction stalled` breakdowns whenever over-budget rebalance produces 0 moves.
  5. Drive `vkSetDeviceMemoryPriorityEXT` when enabled by the application/runtime (`Pinned`/`RenderTarget` → `1.0`, `GeometryBuffer` → `0.8`, `Texture` → `0.3`, `Staging` → `0.0`), dynamically demoting cold `Texture` heaps (unused ≥120 submits, checked every 64 submits) to `0.0` and restoring `0.3` on reuse.
- Reason: eliminates `D3D12MA: Out of memory` in Cyberpunk 2077, fixes UE5 transient-heap size assertions and mip-tail OOM crashes, removes 100% of `qfot_blocked` stalls (2.5 GiB in UE5, 1.6 GiB in Cyberpunk 2077), and sustains ~50 FPS with ~3.45 GiB offloaded to RAM in UE5 on an 8 GiB RTX 3060 Ti.

## 2026-12-26: Hardware Ray Tracing, MegaLights, and OOM recovery hardening (`v0.1.15`)
- Decision:
  1. Never proactively spill `vram_critical` allocations (`DEVICE_ADDRESS`, optimal images, or RT buffers) to host RAM (`prefer_host = !vram_critical && ...`), never back `DEVICE_ADDRESS` allocations with `HostHugeImporter` (`VK_EXT_external_memory_host`), and keep `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR` / `VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR` buffers VRAM-only (`allow_host_spill = false`).
  2. Defer freeing empty `DEVICE_ADDRESS` `SubBacking`s on `vkDestroyBuffer` / `vkDestroyImage` into `deferred_sub_backings` tagged with the current `app_serial`, freeing them in `drain_deferred_sub_backings()` once `app_timeline >= app_serial` (eliminating GPU virtual-address use-after-free on in-flight `VkAccelerationStructureKHR` / BDA reads without leaking VRAM until `vkFreeMemory(vmem)`).
  3. Add synchronous `emergency_reclaim_vram(needed_bytes)` (up to 6 eviction + multi-slab compaction rounds, waiting on `mig_timeline` before calling `reclaim_empty_vram_slabs`) invoked on real `VK_ERROR_OUT_OF_DEVICE_MEMORY` in `tiered_allocate` and `alloc_driver_backing` before retrying VRAM or spilling to host RAM; bypass the soft `host_pool` cap via `Tier::force_host` after real VRAM OOM so non-RT buffers can spill into remaining system RAM instead of crashing.
  4. In `bind_sparse_resource`, expand soft `host_limit_pages` on synthetic `Tiering` OOM and fall back directly to `PoolId::Host` (zero copy) if initial sparse bind hits VRAM OOM; in `Tiering::allocate_with_filter`, skip non-pinned eviction when VRAM is already over-budget (`vram.used > vram.limit`) so eviction cannot consume `host.free()` without freeing VRAM below `vram.limit`.
- Reason: eliminates `VK_ERROR_DEVICE_LOST` and `VK_ERROR_OUT_OF_DEVICE_MEMORY` crashes in Unreal Engine 5.6 with Hardware Ray Tracing + MegaLights enabled on an 8 GiB RTX 3060 Ti, sustaining 11,500+ PIE frames with >10 GiB migrated and up to 5.7 GiB offloaded to RAM.

## 2026-12-26: Strict VRAM pinning for RT, FSR FrameGen, and per-frame `STORAGE` UAVs (`v0.1.16`)
- Decision:
  1. Exclude `VK_IMAGE_USAGE_STORAGE_BIT` from sparse image eligibility in `is_image_eligible`, keeping per-frame compute UAVs (FSR Frame Generation optical flow / motion vectors / disocclusion / history / interpolated frames, RT denoisers / ReSTIR, Lumen caches) strictly in physical VRAM rather than paging them over PCIe.
  2. Track `COLOR_ATTACHMENT | DEPTH_STENCIL_ATTACHMENT | STORAGE` images in `vram_only_images` (`note_non_sparse_image`) and expand `RT_VRAM_ONLY_USAGE` to include `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR` and `MICROMAP_STORAGE_BIT_EXT`, setting `allow_host_spill = false` in `materialize_non_sparse` so RT and FrameGen resources trigger `emergency_reclaim_vram` of cold textures instead of spilling to host RAM.
- Reason: guarantees zero PCIe offload of Ray Tracing and FSR Frame Generation working sets in DX12/VKD3D-Proton titles (e.g. Cyberpunk 2077) while continuing to page all world `SAMPLED | TRANSFER_DST` textures into RAM.
