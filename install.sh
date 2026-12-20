#!/bin/sh
# cheetah installer: the zero-prerequisite build from source.
#
# Provisions a minimal Rust toolchain itself (the rustc + cargo + rust-std
# component tarballs from the official dist — no rustup), detects the CPU
# tier, builds the machine-optimal release binary, installs it to
# ~/.local/bin, and cleans everything up. The only real prerequisites:
# a C compiler and curl or wget.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/DA3M0/Cheetah/main/install.sh | sh
#   sh install.sh                        # from a clone: builds the checkout
#
# Environment (all optional):
#   CHEETAH_VERSION       the source tag for the curl|sh path (default
#                         v1.5.3; "main" tracks the branch)
#   CHEETAH_SRC           build a local source tree instead of downloading
#   CHEETAH_SRC_URL       build from an arbitrary source tarball URL
#   CHEETAH_RUST_VERSION  the toolchain pin (default 1.98.0)
#   CHEETAH_RUST_MIRROR   the Rust dist mirror base (e.g.
#                         https://mirrors.tuna.tsinghua.edu.cn/rustup)
#   CHEETAH_VULKAN=1      opt into the Vulkan backend (needs a GLSL compiler
#                         + the Vulkan headers — checked, with install hints)
#   CHEETAH_FEATURES      override the feature set wholesale ("avx512 hub")
#   CHEETAH_INSTALL_TMP   the build workspace (default $TMPDIR/cheetah-install-PID)
#   CHEETAH_KEEP=1        keep the workspace for debugging
#
# Disk: ~3 GB free in TMPDIR during the build (cleaned after).
set -eu

RUST_VERSION="${CHEETAH_RUST_VERSION:-1.98.0}"
CHEETAH_VERSION="${CHEETAH_VERSION:-v1.5.3}"
REPO="DA3M0/Cheetah"
INSTALL_DIR="${HOME}/.local/bin"
CPUINFO="/proc/cpuinfo"

log()  { printf '%s\n' "$*"; }
fail() { printf 'cheetah-install: %s\n' "$*" >&2; exit 1; }

fetch() { # fetch <output> <url>
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 --retry-delay 2 -o "$1" "$2"
    else
        wget -q -O "$1" "$2"
    fi
}

# ── the platform gate (the installer ships the glibc Linux toolchain) ──
case "$(uname -s)" in
    Linux) ;;
    *) fail "install.sh targets Linux — on macOS use rustup + cargo build (the mac support lands with 2.0)" ;;
esac
if ldd --version 2>/dev/null | grep -q musl; then
    fail "musl systems are not covered — install rust+cargo via the package manager and build per the README"
fi

# ── the C compiler prerequisite (the substrate needs cc; we never sudo) ─
if ! command -v cc >/dev/null 2>&1 && ! command -v gcc >/dev/null 2>&1 \
    && ! command -v clang >/dev/null 2>&1; then
    fail "no C compiler found — install one first (apt install build-essential / dnf install gcc)"
fi

# ── the temp workspace (the real disk when TMPDIR is a small tmpfs) ────
WORK="${CHEETAH_INSTALL_TMP:-${TMPDIR:-/tmp}/cheetah-install-$$}"
mkdir -p "$WORK"
cleanup() { [ "${CHEETAH_KEEP:-0}" = "1" ] || rm -rf "$WORK"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ── the CPU tier detection (avx512-vnni > avx512 > avx-vnni > avx2) ────
detect_tier() {
    if [ "$(uname -m)" != "x86_64" ] || [ ! -r "$CPUINFO" ]; then
        echo ""   # non-x86 (or no cpuinfo): the scalar default
        return
    fi
    if grep -q ' avx512_vnni' "$CPUINFO"; then
        echo "avx512-vnni"
    elif grep -q ' avx512f' "$CPUINFO"; then
        echo "avx512"
    elif grep -q ' avx_vnni' "$CPUINFO"; then
        echo "avx-vnni"
    elif grep -q ' avx2' "$CPUINFO"; then
        echo "avx2"
    else
        echo ""
    fi
}
TIER="$(detect_tier)"
log "cheetah installer: tier='${TIER:-scalar (default)}'"

# ── the feature set (the tier + the opt-in backends, or the override) ──
FEATURES="${CHEETAH_FEATURES:-}"
if [ -z "$FEATURES" ]; then
    FEATURES="$TIER"
    if [ "${CHEETAH_VULKAN:-0}" = "1" ]; then
        FEATURES="${FEATURES:+$FEATURES }vulkan"
    fi
fi

# ── the minimal Rust toolchain (the component tarballs — no rustup) ────
ARCH="$(uname -m)"
TRIPLE="${ARCH}-unknown-linux-gnu"
case "${CHEETAH_RUST_MIRROR:-}" in
    "")  DIST_BASE="https://static.rust-lang.org/dist" ;;
    *)   DIST_BASE="${CHEETAH_RUST_MIRROR%/}/dist" ;;
esac

RUST_DIR="$WORK/rust"
mkdir -p "$RUST_DIR"
for component in rustc cargo "rust-std-${TRIPLE}"; do
    TARBALL="${component}-${RUST_VERSION}-${TRIPLE}.tar.gz"
    log "downloading ${TARBALL}..."
    fetch "$WORK/$TARBALL" "${DIST_BASE}/${TARBALL}" \
        || fail "the toolchain download failed from ${DIST_BASE}/${TARBALL} (set CHEETAH_RUST_MIRROR to a mirror)"
    # The component tarballs nest the prefix one level deeper
    # (rustc-<v>-<triple>/rustc/bin/rustc) — strip two to merge them.
    tar -xzf "$WORK/$TARBALL" -C "$RUST_DIR" --strip-components=2 \
        || fail "the toolchain extraction failed (${TARBALL})"
    rm "$WORK/$TARBALL"
done
[ -x "$RUST_DIR/bin/cargo" ] || fail "the toolchain extraction did not produce bin/cargo"
[ -x "$RUST_DIR/bin/rustc" ] || fail "the toolchain extraction did not produce bin/rustc"
PATH="$RUST_DIR/bin:$PATH"
export PATH

# ── the source: the checkout wins, then the pinned tag tarball ─────────
SRC="${CHEETAH_SRC:-}"
SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" 2>/dev/null && pwd -P) || SCRIPT_DIR=""
if [ -z "$SRC" ] && [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/Cargo.toml" ]; then
    SRC="$SCRIPT_DIR"
    log "the source: the checkout at $SRC"
fi
if [ -z "$SRC" ]; then
    if [ -n "${CHEETAH_SRC_URL:-}" ]; then
        URL="$CHEETAH_SRC_URL"
    elif [ "$CHEETAH_VERSION" = "main" ]; then
        URL="https://github.com/${REPO}/archive/refs/heads/main.tar.gz"
    else
        URL="https://github.com/${REPO}/archive/refs/tags/${CHEETAH_VERSION}.tar.gz"
    fi
    log "downloading the cheetah source (${CHEETAH_VERSION})..."
    fetch "$WORK/source.tar.gz" "$URL" \
        || fail "the source download failed from $URL (set CHEETAH_VERSION to a tag, or CHEETAH_SRC_URL to a tarball)"
    mkdir -p "$WORK/source"
    tar -xzf "$WORK/source.tar.gz" -C "$WORK/source" \
        || fail "the source extraction failed"
    rm "$WORK/source.tar.gz"
    for SRC in "$WORK/source"/*/; do break; done
    [ -f "${SRC}Cargo.toml" ] || fail "the source archive has no Cargo.toml at its root — unexpected layout"
    log "the source: the ${CHEETAH_VERSION} tarball"
fi

# ── the Vulkan opt-in needs the shader compiler + the headers ──────────
case " $FEATURES " in
    *" vulkan "*)
        if command -v glslc >/dev/null 2>&1; then
            :
        elif command -v glslangValidator >/dev/null 2>&1; then
            GLSLC="$(command -v glslangValidator)"
            export GLSLC
            log "the GLSL compiler: glslangValidator"
        else
            fail "the vulkan feature needs a GLSL compiler — apt install glslang-tools / dnf install glslang (or the SDK's glslc); drop CHEETAH_VULKAN for the CPU-only build"
        fi
        if ! pkg-config --exists vulkan 2>/dev/null && [ ! -f /usr/include/vulkan/vulkan.h ]; then
            fail "the vulkan feature needs the Vulkan headers — apt install libvulkan-dev / dnf install vulkan-loader-devel"
        fi
        ;;
esac

# ── the machine-optimal build ──────────────────────────────────────────
log "building cheetah (release, the machine-optimal tiers)..."
set -- --release --manifest-path "$SRC/Cargo.toml" --target-dir "$WORK/target"
if [ -n "$FEATURES" ]; then
    set -- "$@" --features "$FEATURES"
fi
RUSTFLAGS="-C target-cpu=native" "$RUST_DIR/bin/cargo" build "$@" \
    || fail "the build failed"

BINARY="$WORK/target/release/cheetah"
[ -x "$BINARY" ] || fail "the build produced no binary"

mkdir -p "$INSTALL_DIR"
cp "$BINARY" "$INSTALL_DIR/cheetah"
log "installed: $INSTALL_DIR/cheetah"

case ":$PATH:" in
    *":$INSTALL_DIR:"*) ;;
    *) log "NOTE: $INSTALL_DIR is not on your PATH — add it:"
       log "       echo 'export PATH=\"$INSTALL_DIR:\$PATH\"' >> ~/.shellrc" ;;
esac

log "done. try: cheetah --help"
