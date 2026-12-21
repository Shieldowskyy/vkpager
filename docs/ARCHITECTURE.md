# Architecture

Skeleton. See ROADMAP.md section 1 and 2 for the design intent.

- `crates/core`: page pools, page table, eviction policy (pure Rust, no unsafe).
- `crates/layer`: Vulkan layer cdylib (loader interface, dispatch, hooks).
- `crates/testapp`: stress and frame-time benchmark.
- `xtask`: build and check automation.

## Usage tracking (M5)

In `tier` mode every device also gets a `Tracker` (`crates/layer/src/tracker.rs`,
pure, unit-tested) fed by hooks in `track.rs`. Hooks forward the call unchanged
and record afterwards, behind `catch_unwind`.

Signal: per `vkQueueSubmit`, the set of `VkDeviceMemory` objects reachable from the
submitted command buffers, via buffers/images bound to them:

- descriptor sets (writes, copies, update templates), push descriptors
- vertex/index/indirect buffers, transfers (copy/blit/resolve/clear/fill/update, incl. 1.3 `*2` forms)
- render pass framebuffers, imageless attachments, dynamic rendering attachments
- secondary command buffers (up to depth 4); resets/frees drop references

Class of a memory object = strongest class of any bound resource (never downgraded):
pinned (BDA usage or address taken, external memory/DRM modifier, any non-trivial
`pNext` on allocate) > render target (attachment usage) > geometry buffer > texture > staging
(transfer-source-only buffer). Swapchain images are not created through `vkCreateImage`,
so they are never tracked (and never move).

**Not observed (gaps):** acceleration structures, transform feedback, conditional
rendering, query-result copies, push-descriptor templates, `vkCmdDraw*IndirectCount`
KHR/AMD aliases, descriptor-buffer, sparse binds. Memory touched only that way looks
unused, so eviction must not rely on this signal alone (decision for M6/M7).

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
