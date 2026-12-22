#!/bin/sh
# Portable user-space installer for vkpager (no root/sudo or Rust toolchain required).
#
# Usage:
#   curl -fsSL https://github.com/Shieldowskyy/vkpager/releases/latest/download/install.sh | sh
#   curl -fsSL https://github.com/Shieldowskyy/vkpager/releases/latest/download/install.sh | sh -s -- --uninstall
#
# Environment overrides:
#   VKPAGER_PREFIX   Install prefix (default: "$HOME/.local")
#   VKPAGER_VERSION  Release tag to install, e.g. "v0.1.0" (default: "latest")
#   VKPAGER_REPO     GitHub owner/repo (default: "Shieldowskyy/vkpager")

set -eu

REPO="${VKPAGER_REPO:-Shieldowskyy/vkpager}"
VERSION="${VKPAGER_VERSION:-latest}"
PREFIX="${VKPAGER_PREFIX:-}"
UNINSTALL=0

log() {
    printf '[vkpager-install] %s\n' "$*"
}

err() {
    printf '[vkpager-install] error: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage: install.sh [OPTIONS]

Installs prebuilt portable vkpager binaries into ~/.local (no sudo required).

Options:
  --prefix <DIR>     Install prefix (default: $HOME/.local)
  --version <TAG>    Release tag to download, e.g. v0.1.0 (default: latest)
  --uninstall        Remove vkpager binary, Vulkan layer, and cached manifest
  -h, --help         Show this help text
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix)
            [ "$#" -ge 2 ] || err "--prefix requires a directory argument"
            PREFIX="$2"
            shift 2
            ;;
        --prefix=*)
            PREFIX="${1#*=}"
            shift
            ;;
        --version)
            [ "$#" -ge 2 ] || err "--version requires a tag argument"
            VERSION="$2"
            shift 2
            ;;
        --version=*)
            VERSION="${1#*=}"
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            err "unknown option: $1 (run with --help for usage)"
            ;;
    esac
done

if [ -z "$PREFIX" ]; then
    [ -n "${HOME:-}" ] || err "HOME is not set; pass --prefix <DIR> or set VKPAGER_PREFIX"
    PREFIX="$HOME/.local"
fi

CACHE_BASE="${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}"

if [ "$UNINSTALL" -eq 1 ]; then
    for f in \
        "$PREFIX/bin/vkpager" \
        "$PREFIX/lib/vkpager/libvkpager_layer.so" \
        "$PREFIX/lib/libvkpager_layer.so"
    do
        if [ -e "$f" ] || [ -L "$f" ]; then
            rm -f "$f"
            log "removed $f"
        fi
    done
    rmdir "$PREFIX/lib/vkpager" 2>/dev/null || true
    if [ -d "$CACHE_BASE/vkpager" ]; then
        rm -rf "$CACHE_BASE/vkpager"
        log "removed $CACHE_BASE/vkpager"
    fi
    log "vkpager uninstalled."
    exit 0
fi

OS="$(uname -s 2>/dev/null || printf 'unknown')"
[ "$OS" = "Linux" ] || err "prebuilt releases currently support Linux only (detected: $OS)"

RAW_ARCH="$(uname -m 2>/dev/null || printf 'unknown')"
case "$RAW_ARCH" in
    x86_64|amd64)
        ARCH="x86_64"
        ;;
    aarch64|arm64)
        ARCH="aarch64"
        ;;
    *)
        err "unsupported CPU architecture: $RAW_ARCH (supported: x86_64, aarch64)"
        ;;
esac

download() {
    url="$1"
    dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 "$url" -o "$dest"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$dest" "$url"
    else
        err "neither curl nor wget was found; install curl or wget and retry"
    fi
}

verify_sha256() {
    archive_path="$1"
    archive_name="$2"
    sums_path="$3"

    expected="$(awk -v target="$archive_name" '
        {
            file = $2
            sub(/^\*/, "", file)
            sub(/^\.\//, "", file)
            if (file == target) {
                print $1
                exit
            }
        }
    ' "$sums_path")"

    [ -n "$expected" ] || err "checksum for $archive_name not found in SHA256SUMS"

    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$archive_path" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$archive_path" | awk '{print $1}')"
    else
        log "warning: sha256sum/shasum not found; skipping checksum verification"
        return 0
    fi

    [ "$actual" = "$expected" ] || err "SHA-256 mismatch for $archive_name (expected $expected, got $actual)"
}

install_atomic() {
    src="$1"
    dst="$2"
    dst_dir="$(dirname "$dst")"
    mkdir -p "$dst_dir"
    tmp_dst="$dst_dir/.$(basename "$dst").tmp.$$"
    cp "$src" "$tmp_dst"
    chmod 0755 "$tmp_dst"
    mv -f "$tmp_dst" "$dst"
}

# Check if running directly from an already-extracted release tarball.
SCRIPT_DIR=""
case "$0" in
    */*)
        if [ -f "$0" ]; then
            SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
        fi
        ;;
esac

TMP_DIR=""
cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}
trap cleanup EXIT INT TERM

if [ -n "$SCRIPT_DIR" ] \
    && [ -f "$SCRIPT_DIR/bin/vkpager" ] \
    && [ -f "$SCRIPT_DIR/lib/vkpager/libvkpager_layer.so" ]
then
    SRC_ROOT="$SCRIPT_DIR"
    log "installing from local archive directory $SRC_ROOT"
else
    command -v tar >/dev/null 2>&1 || err "tar is required to extract the release archive"

    if [ "$VERSION" = "latest" ]; then
        BASE_URL="https://github.com/$REPO/releases/latest/download"
    else
        case "$VERSION" in
            v*) TAG="$VERSION" ;;
            *)  TAG="v$VERSION" ;;
        esac
        BASE_URL="https://github.com/$REPO/releases/download/$TAG"
    fi

    ARCHIVE="vkpager-linux-$ARCH.tar.gz"
    TMP_DIR="$(mktemp -d 2>/dev/null || mktemp -d -t vkpager)"

    log "downloading $ARCHIVE ($VERSION) for Linux $ARCH..."
    download "$BASE_URL/$ARCHIVE" "$TMP_DIR/$ARCHIVE"
    download "$BASE_URL/SHA256SUMS" "$TMP_DIR/SHA256SUMS"

    verify_sha256 "$TMP_DIR/$ARCHIVE" "$ARCHIVE" "$TMP_DIR/SHA256SUMS"
    tar -xzf "$TMP_DIR/$ARCHIVE" -C "$TMP_DIR"

    SRC_ROOT="$TMP_DIR/vkpager-linux-$ARCH"
    [ -f "$SRC_ROOT/bin/vkpager" ] || err "malformed archive: missing bin/vkpager"
    [ -f "$SRC_ROOT/lib/vkpager/libvkpager_layer.so" ] || err "malformed archive: missing lib/vkpager/libvkpager_layer.so"
fi

DST_BIN="$PREFIX/bin/vkpager"
DST_LIB="$PREFIX/lib/vkpager/libvkpager_layer.so"

install_atomic "$SRC_ROOT/bin/vkpager" "$DST_BIN"
install_atomic "$SRC_ROOT/lib/vkpager/libvkpager_layer.so" "$DST_LIB"

# Clean up any legacy flat ~/.local/lib/libvkpager_layer.so copy and stale cached manifest
# so the next launch points cleanly to $PREFIX/lib/vkpager/libvkpager_layer.so.
if [ -f "$PREFIX/lib/libvkpager_layer.so" ]; then
    rm -f "$PREFIX/lib/libvkpager_layer.so"
fi
rm -f "$CACHE_BASE/vkpager/implicit_layer.d/vkpager_layer.json" 2>/dev/null || true

INSTALLED_VER="$("$DST_BIN" --version 2>/dev/null || printf 'vkpager')"
log "installed $INSTALLED_VER"
log "  launcher: $DST_BIN"
log "  layer:    $DST_LIB"

if [ "${HOME:-}" != "" ] && [ "$PREFIX" = "$HOME/.local" ]; then
    STEAM_BIN='$HOME/.local/bin/vkpager'
else
    STEAM_BIN="$DST_BIN"
fi

printf '\n'
printf 'Steam Launch Options (single-player games only):\n'
printf '  Prevent VRAM crashes:          %s %%command%%\n' "$STEAM_BIN"
printf '  Unlock Ultra / VRAM checks:    %s --report-vram-mb auto %%command%%\n' "$STEAM_BIN"

case ":${PATH:-}:" in
    *":$PREFIX/bin:"*) ;;
    *)
        printf '\nNote: %s/bin is not in your shell PATH (Steam Launch Options above still work as-is).\n' "$PREFIX"
        ;;
esac

if [ -n "${HOME:-}" ] && [ -d "$HOME/.var/app/com.valvesoftware.Steam" ]; then
    printf '\nFlatpak Steam detected — grant read-only access once so the sandbox can see vkpager:\n'
    printf '  flatpak override --user --filesystem=%s/bin:ro --filesystem=%s/lib/vkpager:ro com.valvesoftware.Steam\n' "$PREFIX" "$PREFIX"
fi
