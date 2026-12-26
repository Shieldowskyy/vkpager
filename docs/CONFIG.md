# Configuration

All settings are environment variables. Invalid values are ignored with a
warning and the default is used: a typo must never break an application.

| Variable | Default | Meaning |
|----------|---------|---------|
| `VKPAGER_ENABLE` | unset | Must be `1` to load the layer (manifest `enable_environment`). Removed at M10 when the layer becomes default-on. |
| `VKPAGER_DISABLE` | unset | `1` or `true` is a hard kill switch (manifest `disable_environment` + config override forcing `mode=off`). |
| `VKPAGER_MODE` | `passthrough` | `off`, `passthrough`, `tier` (spill allocations to host RAM), `sparse` (sparse-backed page migration with timeline semaphores; falls back to `tier` when unsupported). |
| `VKPAGER_VRAM_FRACTION` | `0.95` | Share of physical VRAM (`heapSize`) the game process may use before spilling/evicting (also bounded by `heapBudget - headroom`). Range (0, 1]. |
| `VKPAGER_HOST_FRACTION` | `0.20` | Share of system RAM the layer may pin as spill space. Range (0, 1]. |
| `VKPAGER_STATUS_FILE` | unset | Sparse mode: file rewritten about once a second with the current pool state. |
| `VKPAGER_VRAM_HEADROOM_MB` | `256` | VRAM reserved for the compositor and other processes, in MiB. |
| `VKPAGER_VRAM_LIMIT_MB` | unset | Optional hard cap on the virtual VRAM pool, in MiB (used for safe overcommit testing without exhausting physical VRAM). |
| `VKPAGER_REPORT_VRAM_MB` | `off` | Opt-in virtual VRAM reporting via `vkGetPhysicalDeviceMemoryProperties(2)(KHR)` (including `VK_EXT_memory_budget::heapBudget`) on discrete GPUs in `tier`/`sparse` mode: `off`/`0` (report real VRAM), `auto` (real VRAM + pinned host spill pool), or a positive MiB target (e.g. `16384`). Never shrinks below real VRAM and never affects internal layer budget queries. |
| `VKPAGER_SPARSE_MIN_KB` | `256` | Minimum byte size (in KiB, at least `64`) for a buffer or 2D/3D image to be created as sparse in `sparse` mode. |
| `VKPAGER_LOW_WATERMARK` | `94` | Low VRAM watermark percentage (`1..=100`): trimming stops here once above the high watermark. |
| `VKPAGER_HIGH_WATERMARK` | `98` | High VRAM watermark percentage (`1..=100`): triggers trimming and caps hot promotions. |
| `VKPAGER_ALLOW_APPS` | unset | Optional comma-separated case-insensitive wildcard allow-list (exe basename, `argv[0]` basename incl. Wine `\`, or `pApplicationName`). |
| `VKPAGER_DENY_APPS` | unset | Comma-separated case-insensitive wildcard deny-list (takes precedence over allow-list). Built-in compositor guard bypasses compositors by default when no allow-list is set. |
| `VKPAGER_WATCHDOG_MS` | `2000` | Timeout in ms (min `10`) for migration timeline waits; on timeout or `VK_ERROR_DEVICE_LOST`, further sparse migrations are disabled. |
| `VKPAGER_MIGRATE_MBPS` | `2048` | Steady-state migration bandwidth cap in MiB/s (`0` = unlimited). Emergency evictions above `VKPAGER_HIGH_WATERMARK` bypass pacing. |
| `VKPAGER_HUD` | `off` | Built-in Vulkan WSI swapchain overlay rendered before `vkQueuePresentKHR`: `off`/`0`, `1`/`on`/`top-right` (default corner, avoids MangoHud's `top-left`), `top-left`, `bottom-right`, `bottom-left`, `compact` (single-line bar; also `compact-tl`, `compact-br`, `compact-bl`). |
| `VKPAGER_HUD_ALPHA` | `1.0` | In-game HUD opacity multiplier in `[0.0, 1.0]` (`1.0` = default translucency, `0.5` = 50% opacity, `0.0` = fully transparent). |
| `VKPAGER_HUD_TOGGLE` | `Shift_R+F11` | Keyboard shortcut to toggle the HUD on/off at runtime (case-insensitive `+`-separated chord such as `Shift_R+F11`, `Ctrl+Shift+H`, `F10`, or `off`/`none` to disable). Polls X11 (`XQueryKeymap` on X11/XWayland) and Linux `evdev` (`/dev/input/event*` on Wayland when readable). |
| `VKPAGER_TRACE` | unset | File that receives the per-submit access trace (format in `core/src/trace.rs`). Only in `tier` / `sparse` mode. Additional tiered `VkDevice`s in the same process write to `<path>.1`, `<path>.2`, etc. |
| `VKPAGER_LOG` | `warn` (`info` via `vkpager` launcher) | Case-insensitive stderr log level: `off`, `error`, `warn`, `info`, `debug`, `trace`. |
| `VKPAGER_LAYER_LIB` | unset | Optional explicit path to `libvkpager_layer.so` used by the `vkpager` launcher CLI (overridden by `--layer-lib`). |

In both `tier` and `sparse` modes, the layer passes through unmodified on
unified-memory devices (UMA / integrated / CPU software renderers such as
`llvmpipe`) without a separate non-`DEVICE_LOCAL` host heap, or when system RAM
size is unknown.

## Examples

Self-configuring launcher (auto-generates the manifest, enables `sparse` mode
and `info` console logging):

```bash
vkpager ./game --fullscreen
vkpager --hud ./game
vkpager --hud --hud-alpha 0.65 --hud-toggle F10 ./game
vkpager --hud compact --report-vram-mb auto ./game
vkpager --mode off --hud ./game   # HUD-only pass-through (FPS, frame time & live VRAM, no tiering/paging)
vkpager --report-vram-mb 16384 --host-fraction 0.40 ./game
```

Manual environment setup (sparse mode with info logging):

```bash
VK_ADD_IMPLICIT_LAYER_PATH=/path/to/manifest \
  VKPAGER_ENABLE=1 VKPAGER_MODE=sparse VKPAGER_LOG=info <app>
```

Safe overcommit testing on a shared desktop GPU (virtual 64 MiB VRAM cap):

```bash
vkpager --vram-limit-mb 64 <app>
```

Emergency bypass without removing the manifest:

```bash
VKPAGER_DISABLE=1 <app>
```
