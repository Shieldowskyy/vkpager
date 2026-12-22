# Configuration

All settings are environment variables. Invalid values are ignored with a
warning and the default is used: a typo must never break an application.

| Variable | Default | Meaning |
|----------|---------|---------|
| `VKPAGER_ENABLE` | unset | Must be `1` to load the layer (manifest `enable_environment`). Removed at M10 when the layer becomes default-on. |
| `VKPAGER_DISABLE` | unset | `1` or `true` is a hard kill switch (manifest `disable_environment` + config override forcing `mode=off`). |
| `VKPAGER_MODE` | `passthrough` | `off`, `passthrough`, `tier` (spill allocations to host RAM), `sparse` (sparse-backed page migration with timeline semaphores; falls back to `tier` when unsupported). |
| `VKPAGER_VRAM_FRACTION` | `1.0` | Share of the available VRAM budget (after subtracting untracked in-process usage) applications may use before spilling/evicting. Range (0, 1]. |
| `VKPAGER_HOST_FRACTION` | `0.20` | Share of system RAM the layer may pin as spill space. Range (0, 1]. |
| `VKPAGER_STATUS_FILE` | unset | Sparse mode: file rewritten about once a second with the current pool state. |
| `VKPAGER_VRAM_HEADROOM_MB` | `512` | VRAM reserved for the compositor and other processes, in MiB. |
| `VKPAGER_VRAM_LIMIT_MB` | unset | Optional hard cap on the virtual VRAM pool, in MiB (used for safe overcommit testing without exhausting physical VRAM). |
| `VKPAGER_SPARSE_MIN_KB` | `1024` | Minimum byte size (in KiB, at least `64`) for a buffer or 2D image to be created as sparse in `sparse` mode. |
| `VKPAGER_LOW_WATERMARK` | `95` | Low VRAM watermark percentage (`1..=100`): trimming stops here once above the high watermark. |
| `VKPAGER_HIGH_WATERMARK` | `100` | High VRAM watermark percentage (`1..=100`): triggers trimming and caps hot promotions. |
| `VKPAGER_ALLOW_APPS` | unset | Optional comma-separated case-insensitive wildcard allow-list (exe basename, `argv[0]` basename incl. Wine `\`, or `pApplicationName`). |
| `VKPAGER_DENY_APPS` | unset | Comma-separated case-insensitive wildcard deny-list (takes precedence over allow-list). Built-in compositor guard bypasses compositors by default when no allow-list is set. |
| `VKPAGER_WATCHDOG_MS` | `2000` | Timeout in ms (min `10`) for migration timeline waits; on timeout or `VK_ERROR_DEVICE_LOST`, further sparse migrations are disabled. |
| `VKPAGER_TRACE` | unset | File that receives the per-submit access trace (format in `core/src/trace.rs`). Only in `tier` / `sparse` mode. Additional tiered `VkDevice`s in the same process write to `<path>.1`, `<path>.2`, etc. |
| `VKPAGER_LOG` | `warn` | `error`, `warn`, `info`, `debug`, `trace`. |

In both `tier` and `sparse` modes, the layer passes through unmodified on
unified-memory devices (UMA / integrated / CPU software renderers such as
`llvmpipe`) without a separate non-`DEVICE_LOCAL` host heap, or when system RAM
size is unknown.

## Examples

Normal single-player desktop / Proton run (sparse mode with info logging):

```bash
VK_ADD_IMPLICIT_LAYER_PATH=/path/to/manifest \
  VKPAGER_ENABLE=1 VKPAGER_MODE=sparse VKPAGER_LOG=info <app>
```

Safe overcommit testing on a shared desktop GPU (virtual 64 MiB VRAM cap):

```bash
VK_ADD_IMPLICIT_LAYER_PATH=/path/to/manifest \
  VKPAGER_ENABLE=1 VKPAGER_MODE=sparse VKPAGER_VRAM_LIMIT_MB=64 VKPAGER_LOG=info <app>
```

Emergency bypass without removing the manifest:

```bash
VKPAGER_DISABLE=1 <app>
```
