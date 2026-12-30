#!/bin/sh
# cheetah installer: the zero-prerequisite build from source. — STATUS: BETA
#
# The Linux paths are CI-verified on every push; the macOS branch is
# structured but not yet verified end to end (the hosted-runner check is
# pending — report what you hit as an issue); Windows has no installer
# yet (issue #16).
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
#   CHEETAH_VERSION       the source tag override (default: the LATEST
#                         GitHub release, resolved live; "main" tracks the
#                         branch). The interactive mode lists the releases
#                         and asks.
#   CHEETAH_SRC           build a local source tree instead of downloading
#   CHEETAH_SRC_URL       build from an arbitrary source tarball URL
#   CHEETAH_RUST_VERSION  the toolchain pin (default: the CURRENT stable,
#                         resolved live from the Rust channel manifest)
#   CHEETAH_RUST_MIRROR   the Rust dist mirror base (e.g.
#                         https://mirrors.tuna.tsinghua.edu.cn/rustup)
#   CHEETAH_VULKAN=1      opt into the Vulkan backend (needs a GLSL compiler
#                         + the Vulkan headers — checked, with install hints)
#   CHEETAH_FEATURES      override the feature set wholesale ("avx512 hub")
#   CHEETAH_INSTALL_TMP   the build workspace (default $TMPDIR/cheetah-install-PID)
#   CHEETAH_KEEP=1        keep the workspace for debugging
#
# Platforms: Linux (x86_64 / aarch64) and macOS (Intel / Apple Silicon) —
# the CPU-native build on all four. Linux x86_64 gets the extension
# tiers; aarch64 gets the portable scalar build (the ARM instruction
# tiers land in 1.6.1+, and this installer probes and reports what the
# cpu would take). The mac FEATURE layer (the substrate platform branch
# + MoltenVK) stays 2.0. Windows has its own installer path (issue #16).
#
# Disk: ~3 GB free in TMPDIR during the build (cleaned after).
set -eu

RUST_VERSION="${CHEETAH_RUST_VERSION:-}"
CHEETAH_VERSION="${CHEETAH_VERSION:-}"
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

# ── the platform gate ──────────────────────────────────────────────────
# Linux (x86_64 / aarch64) and macOS (Intel / Apple Silicon) — the
# CPU-native build on all four. x86_64 gets the extension tiers;
# aarch64 gets the portable scalar build today (the ARM instruction
# tiers land in 1.6.1+ — P1 #9 — and this installer already probes what
# this cpu would take). The mac FEATURE layer (the substrate platform
# branch + MoltenVK) stays 2.0 — what installs on macOS today is the
# CPU-native binary.
OS="$(uname -s)"
ARCH="$(uname -m)"
[ "$ARCH" = "arm64" ] && ARCH="aarch64"   # macOS names it arm64
case "$OS" in
    Linux|Darwin) ;;
    *) fail "unsupported platform '$OS' — install.sh targets Linux and macOS (x86_64 / aarch64); Windows has its own installer path (issue #16)" ;;
esac
case "$ARCH" in
    x86_64|aarch64) ;;
    *) fail "unsupported architecture '$ARCH' — the tiers cover x86_64 and aarch64 (the ARM tiers land in 1.6.1+)" ;;
esac
if [ "$OS" = "Linux" ] && ldd --version 2>/dev/null | grep -q musl; then
    fail "musl systems are not covered — install rust+cargo via the package manager and build per the README"
fi

# ── the C compiler prerequisite (the substrate needs cc; we never sudo) ─
if ! command -v cc >/dev/null 2>&1 && ! command -v gcc >/dev/null 2>&1 \
    && ! command -v clang >/dev/null 2>&1; then
    if [ "$OS" = "Darwin" ]; then
        log "no C compiler — triggering the Command Line Tools install (a dialog appears)"
        xcode-select --install >/dev/null 2>&1 || true
        fail "click through the Command Line Tools dialog, then re-run this script"
    fi
    fail "no C compiler found — install one first (apt install build-essential / dnf install gcc)"
fi

# ── the temp workspace (the real disk when TMPDIR is a small tmpfs) ────
WORK="${CHEETAH_INSTALL_TMP:-${TMPDIR:-/tmp}/cheetah-install-$$}"
mkdir -p "$WORK"
cleanup() { [ "${CHEETAH_KEEP:-0}" = "1" ] || rm -rf "$WORK"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ── the version resolution (the releases-driven flow) ──────────────────
# The available cheetah releases, newest first (the GitHub API; no auth —
# the 60/hr anonymous budget is ample for an installer). A piped stdin
# (curl | sh) skips the interactive pick and takes the newest.
fetch_releases() {
    fetch /tmp/cheetah-releases.json "https://api.github.com/repos/${REPO}/releases?per_page=10" \
        || return 1
    # The tag names in arrival order, the v-prefixed semver-ish only.
    grep -o '"tag_name": *"[^"]*"' /tmp/cheetah-releases.json \
        | sed 's/"tag_name": *"//; s/"$//' \
        | grep '^v[0-9]' || true
}

select_version() {
    # $1 = the newline-separated tag list; echoes the chosen tag.
    releases="$1"
    latest=$(printf '%s' "$releases" | head -n 1)
    if [ -z "$latest" ]; then
        latest="${CHEETAH_VERSION:-v2.1.0}"
        log "cheetah installer: the releases query failed — falling back to ${latest}"
        CHEETAH_VERSION="$latest"
        return 0
    fi
    if [ ! -t 0 ]; then
        log "cheetah installer: the non-interactive install — the latest release (${latest})"
        CHEETAH_VERSION="$latest"
        return 0
    fi
    # The interactive pick (a TTY): the list + the numbered prompt.
    log "cheetah installer: the detected platform — ${OS} / ${ARCH} (the CPU tier: ${TIER:-scalar})"
    index=0
    printf '%s' "$releases" | while IFS= read -r tag; do
        index=$((index + 1))
        marker=""
        [ "$index" = "1" ] && marker=" (latest)"
        echo "  ${index}) ${tag}${marker}"
    done
    printf "Install which version? [1]: "
    read -r choice || choice="1"
    [ -z "$choice" ] && choice="1"
    case "$choice" in
        *[!0-9]*|'') choice="1" ;;
    esac
    chosen=$(printf '%s' "$releases" | sed -n "${choice}p")
    [ -n "$chosen" ] || chosen="$latest"
    log "cheetah installer: installing ${chosen}"
    CHEETAH_VERSION="$chosen"
}

# The current stable toolchain, resolved live from the Rust channel
# manifest (no hardcoded pin — the installer always builds with the
# toolchain the release expects: the CURRENT stable).
detect_rust_version() {
    [ -n "${CHEETAH_RUST_VERSION:-}" ] && { echo "$CHEETAH_RUST_VERSION"; return 0; }
    manifest=$(fetch - "https://static.rust-lang.org/dist/channel-rust-stable.toml" && cat /tmp/cheetah-rust-channel.toml 2>/dev/null) || true
    # `fetch -` streams to stdout in some fetchers; do the two-step for the
    # file-based one.
    if [ -z "$manifest" ]; then
        fetch /tmp/cheetah-rust-channel.toml "https://static.rust-lang.org/dist/channel-rust-stable.toml" || true
        manifest=$(cat /tmp/cheetah-rust-channel.toml 2>/dev/null || true)
    fi
    # The manifest's FIRST version field is cargo's — anchor on the
    # [pkg.rust] section and strip the hash parenthetical (the tarball
    # needs the bare version).
    version=$(printf '%s' "$manifest" | awk '/^\[pkg\.rust\]/{found=1; next} found && /^version/{gsub(/^version = "/, ""); sub(/ .*/, ""); print; exit}')
    if [ -z "$version" ]; then
        # The manifest fetch failed (the static server unreachable from
        # this network) — the system rustc is the same stable channel by
        # definition and every stable release ships the component
        # tarballs, so its version is a valid resolution.
        version=$(rustc --version 2>/dev/null | awk '{print $2}' | cut -d- -f1)
    fi
    [ -n "$version" ] && echo "$version" || echo ""
}

# ── the CPU tier detection ─────────────────────────────────────────────
# x86_64: the extension tiers, highest first (avx512-vnni > avx512 >
# avx-vnni > avx2; each cargo feature implies its lower, so one name
# carries the stack) — probed via /proc/cpuinfo on Linux and sysctl on
# macOS (the flags print uppercase there; the match is case-blind).
# aarch64: the instruction map is PROBED and SELECTED — the fp16/bf16
# counterparts of the x86 tiers build for this machine (2.1.0 Wave 2
# Phase A, stable-only; neon is the universal baseline).
detect_tier() {
    # aarch64 (2.1.0 Wave 2 Phase A): neon is the ARMv8-A baseline (universal),
    # the higher tiers probe per machine — the x86 build-for-this-machine
    # contract, mirrored. The binary then requires this machine's tiers.
    if [ "$ARCH" = "aarch64" ]; then
        tier="neon"
        if [ "$OS" = "Linux" ] && [ -r "$CPUINFO" ]; then
            arm_features=$(grep -m1 '^Features' "$CPUINFO" || true)
            case "$arm_features" in
                *asimdhp*|*fphp*)   tier="$tier fp16" ;;
            esac
            case "$arm_features" in
                *bf16*)             tier="$tier bf16" ;;
            esac
        fi
        if [ "$OS" = "Darwin" ]; then
            for pair in "hw.optional.arm.FEAT_FP16:fp16" "hw.optional.arm.FEAT_BF16:bf16"; do
                key=${pair%%:*}
                name=${pair##*:}
                [ "$(sysctl -n "$key" 2>/dev/null)" = "1" ] && tier="$tier $name"
            done
        fi
        echo "$tier"
        return 0
    fi
    [ "$ARCH" = "x86_64" ] || return 0
    if [ "$OS" = "Linux" ] && [ -r "$CPUINFO" ]; then
        if grep -q ' avx512_vnni' "$CPUINFO"; then
            echo "avx512-vnni"
        elif grep -q ' avx512f' "$CPUINFO"; then
            echo "avx512"
        elif grep -q ' avx_vnni' "$CPUINFO"; then
            echo "avx-vnni"
        elif grep -q ' avx2' "$CPUINFO"; then
            echo "avx2"
        fi
        return 0
    fi
    if [ "$OS" = "Darwin" ]; then
        cpu_flags=$(sysctl -n machdep.cpu.features machdep.cpu.leaf7_features 2>/dev/null || true)
        case "$cpu_flags" in
            *AVX512_VNNI*|*AVX512VNNI*) echo "avx512-vnni" ;;
            *AVX512F*)                  echo "avx512" ;;
            *AVX2*)                     echo "avx2" ;;
            *)                          echo "" ;;
        esac
        return 0
    fi
    return 0
}

# The aarch64 forward-report: which of the future tier map's extensions
# THIS cpu carries (report-only — the portable default builds today).
report_arm_map() {
    [ "$ARCH" = "aarch64" ] || return 0
    log "cheetah installer: aarch64 — the tier features build for THIS machine (the x86 contract mirrored; 2.1.0 Wave 2 Phase A)"
    if [ "$OS" != "Linux" ] || [ ! -r "$CPUINFO" ]; then
        log "  the Darwin aarch64 tiers probe via hw.optional.arm.FEAT_* (detect_tier selects the build set)"
        return 0
    fi
    arm_features=$(grep -m1 '^Features' "$CPUINFO" || true)
    [ -n "$arm_features" ] || return 0
    future=""
    echo "$arm_features" | grep -q 'fphp' && future="$future fp16"
    echo "$arm_features" | grep -q 'sve' && future="$future sve"
    if [ -n "$future" ]; then
        log "  the higher tiers this cpu carries (detect_tier already selected them):$future"
    else
        log "  neon is the aarch64 baseline; no higher extensions probed"
    fi
    return 0
}
TIER="$(detect_tier)"
log "cheetah installer: tier='${TIER:-scalar (default)}'"
report_arm_map

# ── the feature set (the tier + the opt-in backends, or the override) ──
FEATURES="${CHEETAH_FEATURES:-}"
if [ -z "$FEATURES" ]; then
    FEATURES="$TIER"
    if [ "${CHEETAH_VULKAN:-0}" = "1" ]; then
        FEATURES="${FEATURES:+$FEATURES }vulkan"
    fi
fi

# ── the minimal Rust toolchain (the component tarballs — no rustup) ────
# The version resolves BEFORE the download on every path — the checkout
# flow skips the release branch below, and an empty RUST_VERSION here
# would fabricate the malformed rustc--<triple> URL (the 12-30 CI
# failure).
if [ -z "$RUST_VERSION" ]; then
    RUST_VERSION="$(detect_rust_version)"
    if [ -z "$RUST_VERSION" ]; then
        fail "the Rust toolchain version could not be resolved (set CHEETAH_RUST_VERSION to pin one)"
    fi
    log "cheetah installer: the toolchain — stable ${RUST_VERSION} (resolved live)"
fi
case "$OS" in
    Linux)  TRIPLE="${ARCH}-unknown-linux-gnu" ;;
    Darwin) TRIPLE="${ARCH}-apple-darwin" ;;
esac
case "${CHEETAH_RUST_MIRROR:-}" in
    "")  DIST_BASE="https://static.rust-lang.org/dist" ;;
    *)   DIST_BASE="${CHEETAH_RUST_MIRROR%/}/dist" ;;
esac

RUST_DIR="$WORK/rust"
mkdir -p "$RUST_DIR"
for component in rustc cargo rust-std; do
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
    # The version resolution (v2): the releases-driven, no hardcoded pins.
    # The platform summary prints first (the user sees what was detected),
    # then the release list (interactive on a TTY, the latest when piped),
    # then the toolchain resolves live from the Rust channel manifest.
    if [ -z "$CHEETAH_VERSION" ]; then
        releases=$(fetch_releases || true)
        TIER="$(detect_tier 2>/dev/null || true)"
        select_version "$releases"
    fi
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
        if [ "$OS" = "Darwin" ]; then
            fail "the Vulkan backend on macOS rides MoltenVK — 2.0 scope; drop CHEETAH_VULKAN for the CPU-native build"
        fi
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
if ! RUSTFLAGS="-C target-cpu=native" "$RUST_DIR/bin/cargo" build "$@"; then
    if [ "$ARCH" = "aarch64" ]; then
        fail "the build failed — the aarch64 port is 1.6.1+ work (P1 #9) and untested at scale; what broke is worth an issue"
    fi
    if [ "$OS" = "Darwin" ]; then
        fail "the build failed — the macOS build is fresh (the CI macos lane covers it continuously); what broke is worth an issue"
    fi
    fail "the build failed"
fi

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
