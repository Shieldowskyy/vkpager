# vkpager

An implicit Vulkan layer that tiers memory between VRAM and pinned host RAM, so
applications get slower instead of failing when VRAM runs out.

Status: early development (milestone M0). See [ROADMAP.md](ROADMAP.md).

## Development

```
cargo xtask check   # fmt, clippy -D warnings, tests
```

## License

Dual-licensed under MIT or Apache-2.0, at your option.
