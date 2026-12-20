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
