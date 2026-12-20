# vkpager

An implicit Vulkan layer that tiers memory between VRAM and pinned host RAM, so
applications get slower instead of failing when VRAM runs out.

Status: early development (milestone M0). See [ROADMAP.md](ROADMAP.md).

## Development

```
cargo xtask check   # fmt, clippy -D warnings, tests
```

## Trying the layer (M1, pass-through)

```
cargo build -p vkpager-layer --release
mkdir -p /tmp/vkpager && sed "s|@LIBRARY_PATH@|$PWD/target/release/libvkpager_layer.so|" \
  crates/layer/manifest/vkpager_layer.json.in > /tmp/vkpager/vkpager_layer.json
VK_ADD_IMPLICIT_LAYER_PATH=/tmp/vkpager VKPAGER_ENABLE=1 VKPAGER_LOG=info vkcube
```

`VKPAGER_DISABLE=1` is the kill switch; `VKPAGER_LOG=error|warn|info|debug|trace`.

## License

Dual-licensed under MIT or Apache-2.0, at your option.
