Name:           vkpager
Version:        0.1.13
Release:        1%{?dist}
Summary:        Implicit Vulkan layer that tiers VRAM to pinned host RAM
License:        MIT OR Apache-2.0
URL:            https://github.com/Shieldowskyy/vkpager
Source0:        %{url}/archive/refs/tags/v%{version}.tar.gz#/%{name}-%{version}.tar.gz

ExclusiveArch:  x86_64 aarch64
%global debug_package %{nil}
BuildRequires:  cargo >= 1.80
BuildRequires:  rust >= 1.80
%if 0%{?suse_version}
Requires:       libvulkan1
%else
Requires:       vulkan-loader
%endif

%description
An implicit Vulkan layer written in Rust that tiers memory between VRAM and
pinned host RAM using 64 KiB sparse texture paging, allocation spilling, and
dynamic VK_EXT_memory_priority steering, so applications slow down gracefully
instead of crashing with VK_ERROR_OUT_OF_DEVICE_MEMORY on Linux NVIDIA GPUs.

%prep
%autosetup -n %{name}-%{version}

%build
cargo build --release --locked -p vkpager -p vkpager-layer

%install
install -Dm755 target/release/vkpager %{buildroot}%{_bindir}/vkpager
install -Dm755 target/release/libvkpager_layer.so %{buildroot}%{_libdir}/vkpager/libvkpager_layer.so
install -dm755 %{buildroot}%{_datadir}/vulkan/implicit_layer.d
cat > %{buildroot}%{_datadir}/vulkan/implicit_layer.d/vkpager_layer.json <<EOF
{
  "file_format_version": "1.2.0",
  "layer": {
    "name": "VK_LAYER_VKPAGER_pager",
    "type": "GLOBAL",
    "library_path": "%{_libdir}/vkpager/libvkpager_layer.so",
    "api_version": "1.3.0",
    "implementation_version": "1",
    "description": "vkpager: VRAM/RAM memory tiering layer",
    "functions": {
      "vkNegotiateLoaderLayerInterfaceVersion": "vkNegotiateLoaderLayerInterfaceVersion"
    },
    "enable_environment": { "VKPAGER_ENABLE": "1" },
    "disable_environment": { "VKPAGER_DISABLE": "1" }
  }
}
EOF

%files
%license LICENSE-MIT LICENSE-APACHE
%doc README.md
%{_bindir}/vkpager
%{_libdir}/vkpager/libvkpager_layer.so
%{_datadir}/vulkan/implicit_layer.d/vkpager_layer.json

%changelog
* Thu Dec 24 2026 Shieldziak <https://github.com/Shieldowskyy/vkpager> - 0.1.10-1
- Initial Fedora Copr RPM spec for vkpager
