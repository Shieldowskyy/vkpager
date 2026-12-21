# Configuration

All settings are environment variables. Invalid values are ignored with a
warning and the default is used: a typo must never break an application.

| Variable | Default | Meaning |
|----------|---------|---------|
| `VKPAGER_ENABLE` | unset | Must be `1` to load the layer (manifest `enable_environment`). Removed at M10 when the layer becomes default-on. |
| `VKPAGER_DISABLE` | unset | `1` is a hard kill switch (manifest `disable_environment`). |
| `VKPAGER_MODE` | `passthrough` | `off`, `passthrough`, `tier` (spill allocations to host RAM), `sparse` (not implemented; behaves like `tier`). |
| `VKPAGER_VRAM_FRACTION` | `0.90` | Share of the VRAM heap (or its `VK_EXT_memory_budget` budget, if smaller) applications may use before allocations spill. Range (0, 1]. |
| `VKPAGER_HOST_FRACTION` | `0.20` | Share of system RAM the layer may pin as spill space. Range (0, 1]. |
| `VKPAGER_VRAM_HEADROOM_MB` | `0` | VRAM subtracted from the limit, for the compositor and other processes. |
| `VKPAGER_TRACE` | unset | File that receives the per-submit access trace (format in `core/src/trace.rs`). Only in `tier` mode. |
| `VKPAGER_LOG` | `warn` | `error`, `warn`, `info`, `debug`, `trace`. |

In `tier` mode the layer does nothing on devices without a separate host
memory heap (integrated GPUs) or when system RAM size is unknown.
