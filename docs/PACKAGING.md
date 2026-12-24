# Packaging & Distribution Guide

`vkpager` ships portable Linux tarballs (`x86_64` & `aarch64`) and native
Debian/Ubuntu `.deb` packages on every GitHub Release, plus packaging recipes
for Arch AUR, Fedora Copr, and Flatpak.

## Debian / Ubuntu (`.deb`)

Every tagged release automatically attaches `vkpager_<version>_amd64.deb` and
`vkpager_<version>_arm64.deb` to the
[GitHub Releases](https://github.com/Shieldowskyy/vkpager/releases) page.

Install with:
```bash
sudo apt install ./vkpager_<version>_amd64.deb
```

Files installed:
- `/usr/bin/vkpager`
- `/usr/lib/vkpager/libvkpager_layer.so`
- `/usr/share/vulkan/implicit_layer.d/vkpager_layer.json`

## Arch Linux / CachyOS / Manjaro (AUR)

Recipe: [`packaging/aur/PKGBUILD`](../packaging/aur/PKGBUILD) (`vkpager-bin`).

To publish or update on AUR:
1. Update `pkgver` in `packaging/aur/PKGBUILD` and fill `sha256sums_x86_64` /
   `sha256sums_aarch64` from the release `SHA256SUMS` file (or run `updpkgsums`).
2. Generate `.SRCINFO`:
   ```bash
   cd packaging/aur && makepkg --printsrcinfo > .SRCINFO
   ```
3. Push `PKGBUILD` and `.SRCINFO` to `ssh://aur@aur.archlinux.org/vkpager-bin.git`.

## Fedora / Nobara / Bazzite (Copr)

Recipe: [`packaging/rpm/vkpager.spec`](../packaging/rpm/vkpager.spec).

To build locally with `rpmbuild` or hook up to **Fedora Copr**:
- In Copr, create a project and configure **SCM** pointing to
  `https://github.com/Shieldowskyy/vkpager.git` with spec path
  `packaging/rpm/vkpager.spec` (enable auto-rebuild on GitHub tags).
- Users can then install via:
  ```bash
  sudo dnf copr enable <your-copr-user>/vkpager
  sudo dnf install vkpager
  ```

## Flatpak (Vulkan Layer Extension)

Recipe: [`packaging/flatpak/org.freedesktop.Platform.VulkanLayer.vkpager.yaml`](../packaging/flatpak/org.freedesktop.Platform.VulkanLayer.vkpager.yaml).

This builds a standard Freedesktop Vulkan layer extension (the same mechanism
used by `org.freedesktop.Platform.VulkanLayer.MangoHud`), making `vkpager`
available inside Flatpak apps such as Steam, Lutris, and Heroic:

```bash
flatpak-builder --user --install --force-clean build-dir \
  packaging/flatpak/org.freedesktop.Platform.VulkanLayer.vkpager.yaml
```

Then enable it for a Flatpak app via `VKPAGER_ENABLE=1 VKPAGER_MODE=sparse`
(and optionally `VKPAGER_HUD=1`).
