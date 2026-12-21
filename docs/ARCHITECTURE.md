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
