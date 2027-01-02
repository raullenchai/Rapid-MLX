#!/usr/bin/env bash
#
# build-sidecar.sh — produces the rapid-mlx sidecar artifact that
# rapid-desktop stages under Rapid.app/Contents/Resources/rapid-mlx/.
#
# Codifies the recipe validated by Phase 2 spike on 2026-06-13. See
# docs/sidecar-bundle-build.md for design + measurements.
#
# Lives in **rapid-desktop**, not vllm-mlx. Sidecar packaging is a
# rapid-desktop concern — tunables like MACHO_BASELINE_COUNT, extras
# (mlx-vlm, Pillow, mflux), trim rules, and size gates all gate a
# rapid-desktop artifact, so they live next to it. Submodule
# indirection used to put this script in the rapid-mlx repo (v0.6.6 →
# v0.7.7), and the v0.7.4 slim mechanism notes flagged that as a
# hidden landmine. Migrated to rapid-desktop in v0.7.8 (PR migrating
# scripts/build-sidecar.sh, scripts/sidecar-shim.sh,
# scripts/sidecar-entitlements.plist out of third_party/rapid-mlx).
#
# MONOREPO note: in this repo the rapid-mlx engine IS the repository
# root (apps/rapid-mac/ is a subdirectory of the engine). There is no
# git submodule — the pip-install source is the engine at the repo
# root. See ENGINE_ROOT / RAPID_MLX_SOURCE below.
#
# Usage:
#   scripts/build-sidecar.sh [--out OUT_DIR] [--developer-id ID]
#
#   --out OUT_DIR        Staging directory. Default: build/sidecar-stage
#   --developer-id ID    Apple Developer ID for codesigning. Default: -
#                        (adhoc — for local testing only; CI passes a
#                        real "Developer ID Application: <Team>".)
#   --skip-codesign      Skip the codesign sweep entirely (smoke tests).
#   --skip-verify        Skip the post-build smoke (no system Python
#                        guarantees) — for CI staging steps where the
#                        smoke runs in a separate job.
#
# Outputs:
#   $OUT_DIR/rapid-mlx/               # the bundle root
#   $OUT_DIR/rapid-mlx/bin/rapid-mlx  # entrypoint shim
#   $OUT_DIR/rapid-mlx/python/        # embedded python 3.12
#   $OUT_DIR/rapid-mlx/site-packages/ # rapid-mlx + deps
#   $OUT_DIR/rapid-mlx-sidecar.tar.gz # packaged artifact
#   $OUT_DIR/rapid-mlx-sidecar.sha256 # SHA-256 of the tarball
#
# Exit codes:
#   0 = success
#   1 = generic failure (build step error)
#   2 = Mach-O count mismatch (signing baseline drift)
#   3 = smoke test failure (bundle can't load mlx or import rapid-mlx)

set -euo pipefail

# ----- configuration ---------------------------------------------------

# Pin python-build-standalone to a known-signing-clean release. Bump
# carefully — every tag bump needs a re-run of the Phase 2 spike to
# confirm the .so / .dylib count is unchanged. The hardcoded baseline
# in MACHO_BASELINE_COUNT below depends on this version.
PBS_TAG="${PBS_TAG:-20260610}"
PBS_VERSION="${PBS_VERSION:-3.12.13}"
# Published SHA256SUMS for the exact arm64 stripped archive:
# https://github.com/astral-sh/python-build-standalone/releases/download/20260610/SHA256SUMS
# A version/tag override must provide its own independently reviewed digest.
PBS_SHA256="${PBS_SHA256:-}"
if [ -z "$PBS_SHA256" ] && [ "$PBS_TAG" = "20260610" ] && [ "$PBS_VERSION" = "3.12.13" ]; then
    PBS_SHA256="f0a7fa7decc75df2b1a789329a44f657c4a15c0a683f197ce46a5cb621bc6ef4"
fi
if [[ ! "$PBS_SHA256" =~ ^[0-9a-f]{64}$ ]]; then
    echo "ERR: PBS_SHA256 must be a reviewed SHA-256 digest for PBS_VERSION/PBS_TAG" >&2
    exit 1
fi
# compileall uses all cores by default. Restricted builders that cannot query
# process semaphore limits can set this to 1 without changing bundle contents.
COMPILEALL_JOBS="${COMPILEALL_JOBS:-0}"
FFMPEG_VERSION="7.1.5"
FFMPEG_SHA256="de668509caf9e35e3cd162473441fdb29538c6d96ed080292b3cf9e6fc5d558f"
FFMPEG_BUILD_JOBS="${FFMPEG_BUILD_JOBS:-4}"

# How many Mach-Os we expect to sign. A drift here means a new wheel
# added a .so OR a dependency moved a binary, both of which need
# re-baselining. Re-locked on the first authoritative CI run on
# GitHub-hosted macos-15 (run 27472544784) at 51 (the canonical "what
# actually ships" number — the original Phase 2 spike value of 77
# included build-time artifacts the strip step removes on a fresh
# runner). Re-locked again at 77 on 2026-06-18 after bundling Pillow
# alongside mlx-vlm in step 2.5: Pillow ships 8 `.cpython-312-darwin.so`
# modules (_avif, _imaging{,cms,ft,math,morph,tk}, _webp) + 18
# `.dylibs/` vendored libraries (libavif, libbrotli{common,dec},
# libfreetype, libharfbuzz, libjpeg, liblcms2, liblzma, libopenjp2,
# libpng16, libsharpyuv, libtiff, libwebp{,demux,mux}, libXau, libxcb,
# libz). All 26 new Mach-Os are standard well-formed Pillow-wheel
# binaries (same mechanism as mlx_metal / numpy / safetensors etc.
# already vendor) and codesign cleanly with the existing identity
# loop at the end of this script — no signing-safety spike re-run
# needed.
#
# Re-locked at 70 on 2026-07-21 (slim-down pass): step 3 now drops the
# orphaned Tcl/Tk runtime (tkinter's Python package was already stripped,
# so its 7 Mach-Os — libtcl9.0, libtcl9tk9.0, the itcl4.3.5 pair, the
# thread3.0.4 pair, and _tkinter.cpython-312-darwin.so — were unreachable
# dead weight). No signing-safety implication: we are REMOVING Mach-Os we
# used to sign, not adding new ones. The embedded-pip and numpy-tests
# trims in the same pass are pure-Python and Mach-O-neutral.
#
# Re-locked at 174 on 2026-08-10 after adding the bounded desktop Audio
# runtime (mlx-audio, SciPy's signal import closure, and libsndfile). This is
# the measured post-trim count from the pinned Python 3.12 bundle with both
# STT and Qwen3-TTS smoke imports passing. The non-Qwen TTS implementations
# and SciPy subpackages outside the signal closure have already been removed
# before this count is taken.
#
# Re-locked at 172 on 2026-08-25 (bundle slim-down): step 3 now also drops the
# orphaned libpython3.12.dylib — exactly one Mach-O, and one we used to sign
# rather than a new one, so no signing-safety spike re-run is needed. The
# console-script and sysconfig trims in the same pass are shell/pure-Python
# and Mach-O-neutral. The interpreter remains unstripped so native crashes
# retain internal CPython frame names.
#
# NOTE: the 174 above was itself stale — a pre-change bundle measures 173, so
# the committed baseline had drifted by one and was being masked by
# MACHO_TOLERANCE. The libpython trim brought that to 172; the bounded FFmpeg
# executable added here brings the directly measured baseline back to 173.
# PyObjC's Computer Use framework closure adds 21 runtime extension modules
# after its test/debug payload is trimmed below. They use the same signed
# universal-wheel mechanism as the native extensions already in the bundle.
#
# Re-locked at 228 on 2026-10-07: the sidecar now ships the base vision/
# image/video runtimes (torch, torchvision, matplotlib, mflux, mlx-video)
# instead of reduced --no-deps copies; OpenCV and imageio-ffmpeg's binary are
# excluded (GPL FFmpeg). Measured on an Apple Silicon build host.
# Re-locked at 231 after the same bundle added three extensionless regular
# Mach-O executables under torch/bin. Content-based inventory now includes them.
# Re-locked at 229 on 2026-10-17: removed two build-only protoc executables.
# These are Mach-Os we used to sign; no new signing surface is introduced.
# Re-locked at 230: bundled ffprobe adds one executable.
# Re-locked at 217 on 2026-12-28: PyTorch and torchvision are no longer bundled.
# The 17 removed Mach-Os (234 measured before) were all theirs; nothing new is signed.
# Re-locked at 206 on 2026-12-28: matplotlib's 11 extension modules are gone too.
# Re-locked at 205 on 2027-01-01: hf_transfer's extension module is gone.
# Re-locked at 105 on 2027-01-01: SciPy's 100 native libraries are gone.
# Re-locked at 99 on 2027-01-01: fontTools' 6 extension modules are gone.
# Re-locked at 98 on 2027-01-01: the cryptography package's library is gone.
# Re-locked at 96 on 2027-01-01: so are PortAudio and the wcwidth extension.
MACHO_BASELINE_COUNT="${MACHO_BASELINE_COUNT:-96}"
# Allow modest drift without blocking — wheel updates sometimes shift
# 1-2 .so files. Bigger drift means a new dependency, needs review.
# Kept at 5 across the 51 → 77 baseline rebase to give Pillow and
# mlx-vlm minor wheel releases a bit of headroom before tripping the
# gate (Pillow ships a longer .dylib chain than the original 51-file
# bundle, so a single dylib add/remove is a bigger proportional
# wobble than it used to be).
MACHO_TOLERANCE="${MACHO_TOLERANCE:-5}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # = apps/rapid-mac
# MONOREPO layout: the rapid-mlx engine IS the repository root, two
# levels up from apps/rapid-mac (this script lives at
# apps/rapid-mac/scripts/). We pip-install the sidecar directly from the
# in-tree engine — there is NO git submodule in this repo. The engine
# version we ship is therefore exactly what is checked out at the
# monorepo root for this commit, reviewable in the same PR diff (no
# separate submodule-pointer bump).
#
# The desktop repo used $REPO_ROOT/third_party/rapid-mlx here; that path
# no longer exists. Override RAPID_MLX_ENGINE_ROOT / RAPID_MLX_SOURCE for
# CI or dev layouts that put the engine somewhere else.
ENGINE_ROOT="${RAPID_MLX_ENGINE_ROOT:-$(cd "${REPO_ROOT}/../.." && pwd)}"
RAPID_MLX_SOURCE="${RAPID_MLX_SOURCE:-${ENGINE_ROOT}}"
# Release jobs set this to the exact candidate wheel already exercised by the
# fresh text-lane venv. Local builds retain the source-tree fallback.
RAPID_MLX_WHEEL="${RAPID_MLX_WHEEL:-}"
SIDECAR_CONSTRAINTS="${REPO_ROOT}/scripts/sidecar-constraints.txt"
SIDECAR_LOCK="${REPO_ROOT}/scripts/sidecar-requirements.lock"
PYOBJC_LICENSE="${REPO_ROOT}/licenses/PyObjC-MIT.txt"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/sidecar-stage}"
DEVELOPER_ID="${DEVELOPER_ID:--}"
SKIP_CODESIGN=0
SKIP_VERIFY=0

# Product code executed during assembly is build-machine work, even when the
# staged package carries an official release stamp. Keep both kill switches in
# the inherited environment and explicitly restore them after every clean-env call.
TELEMETRY_OFF_ENV=(RAPID_MLX_TELEMETRY=0 DO_NOT_TRACK=1)
export "${TELEMETRY_OFF_ENV[@]}"

while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT_DIR="$2"; shift 2 ;;
        --developer-id) DEVELOPER_ID="$2"; shift 2 ;;
        --skip-codesign) SKIP_CODESIGN=1; shift ;;
        --skip-verify) SKIP_VERIFY=1; shift ;;
        -h|--help)
            sed -n '2,32p' "$0"
            exit 0
            ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
    esac
done

STAGE="${OUT_DIR}/rapid-mlx"
ENTITLEMENTS="${REPO_ROOT}/scripts/sidecar-entitlements.plist"

# ----- preflight -------------------------------------------------------

require() {
    command -v "$1" > /dev/null 2>&1 || {
        echo "ERR: missing required binary: $1" >&2
        exit 1
    }
}

require curl
require tar
require codesign
require shasum
require make
require otool
require strip
require xcrun

if [ ! -f "$ENTITLEMENTS" ] && [ "$SKIP_CODESIGN" != "1" ]; then
    echo "ERR: entitlements file missing at $ENTITLEMENTS" >&2
    exit 1
fi

if [ ! -f "$SIDECAR_CONSTRAINTS" ]; then
    echo "ERR: sidecar constraints missing at $SIDECAR_CONSTRAINTS" >&2
    exit 1
fi
if [ ! -f "$PYOBJC_LICENSE" ]; then
    echo "ERR: PyObjC license notice missing at $PYOBJC_LICENSE" >&2
    exit 1
fi
if [ -n "$RAPID_MLX_WHEEL" ] && [ ! -f "$RAPID_MLX_WHEEL" ]; then
    echo "ERR: RAPID_MLX_WHEEL does not exist: $RAPID_MLX_WHEEL" >&2
    exit 1
fi

ARCH="$(uname -m)"
if [ "$ARCH" != "arm64" ]; then
    echo "ERR: sidecar is arm64-only (mlx requires Apple Silicon); got $ARCH" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
# Resolve to absolute so paths derived from $OUT_DIR survive the
# `cd "$OUT_DIR"` we do later when invoking tar — otherwise a relative
# `--out build/sidecar-stage` (CI passes this) makes tar look for
# `./build/sidecar-stage/rapid-mlx-sidecar.tar.gz` from inside its own
# target directory and fail with "no such file or directory".
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

# Belt-and-suspenders (codex r3 N5): if the absolutise step above ever
# silently produced an empty OUT_DIR (impossible under set -e for the
# realistic failure modes, but the consequence of getting it wrong is
# `rm -rf "/rapid-mlx"` two lines down — same family as the famous
# Steam shell-script bug). Guard explicitly.
if [ -z "$OUT_DIR" ] || [ ! -d "$OUT_DIR" ]; then
    echo "ERR: OUT_DIR resolution produced an invalid path: '$OUT_DIR'" >&2
    exit 1
fi

STAGE="${OUT_DIR}/rapid-mlx"

rm -rf "$STAGE"
mkdir -p "$STAGE/bin"
mkdir -p "$STAGE/licenses"
cp "$PYOBJC_LICENSE" "$STAGE/licenses/PyObjC-MIT.txt"
# Other packages published without their license text.
cp "${REPO_ROOT}/licenses/"{logfire-MIT,mflux-MIT,Apache-2.0}.txt "$STAGE/licenses/"

# ----- step 1: embedded python interpreter -----------------------------

PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}/cpython-${PBS_VERSION}+${PBS_TAG}-aarch64-apple-darwin-install_only_stripped.tar.gz"
PBS_TAR="${OUT_DIR}/cpython-${PBS_VERSION}-${PBS_TAG}-${PBS_SHA256}.tar.gz"
PBS_TAR_TMP="${PBS_TAR}.tmp"

# Validate bytes before tar parses either cached or newly downloaded content.
# Listing an archive alone only proves structural validity, not provenance.
verify_pbs_archive() {
    local actual_sha
    actual_sha="$(shasum -a 256 "$1" | awk '{print $1}')" || return 1
    [ "$actual_sha" = "$PBS_SHA256" ] && tar -tzf "$1" > /dev/null 2>&1
}
if [ -f "$PBS_TAR" ] && ! verify_pbs_archive "$PBS_TAR"; then
    echo "warning: discarding untrusted python-build-standalone cache" >&2
    rm -f "$PBS_TAR"
fi
if [ ! -f "$PBS_TAR" ]; then
    echo "==> downloading python-build-standalone $PBS_VERSION ($PBS_TAG)"
    rm -f "$PBS_TAR_TMP"
    if ! curl --http1.1 -fsSL \
        --retry 5 --retry-delay 2 --retry-all-errors \
        -o "$PBS_TAR_TMP" "$PBS_URL"; then
        rm -f "$PBS_TAR_TMP"
        exit 1
    fi
    if ! verify_pbs_archive "$PBS_TAR_TMP"; then
        echo "ERR: python-build-standalone archive failed SHA-256/integrity validation" >&2
        rm -f "$PBS_TAR_TMP"
        exit 1
    fi
    mv "$PBS_TAR_TMP" "$PBS_TAR"
fi
echo "==> extracting python interpreter"
tar -xzf "$PBS_TAR" -C "$STAGE"
test -x "$STAGE/python/bin/python3.12" \
    || { echo "ERR: extracted python is missing executable" >&2; exit 1; }

# ----- step 1.5: minimal LGPL ffmpeg ----------------------------------

# Video generation needs raw-RGB encoding plus MP4 crop/remux. Build only
# those codecs, reference decoders and Apple media frameworks; prebuilt distributions
# include GPL codecs and tens of megabytes of unrelated network/protocol
# surface. The exact corresponding source archive travels in the app.
FFMPEG_URL="https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz"
# TMPDIR is private to this account on macOS; /tmp is shared.
FFMPEG_TAR="${TMPDIR:-/tmp}/rapid-ffmpeg-${FFMPEG_VERSION}.tar.xz"
FFMPEG_TAR_TMP="${FFMPEG_TAR}.tmp"
if [ -f "$FFMPEG_TAR" ]; then
    CACHED_FFMPEG_SHA="$(shasum -a 256 "$FFMPEG_TAR" | awk '{print $1}')"
    if [ "$CACHED_FFMPEG_SHA" != "$FFMPEG_SHA256" ] \
        || ! tar -tJf "$FFMPEG_TAR" > /dev/null 2>&1; then
        echo "warning: discarding invalid FFmpeg source cache" >&2
        rm -f "$FFMPEG_TAR"
    fi
fi
if [ ! -f "$FFMPEG_TAR" ]; then
    echo "==> downloading FFmpeg $FFMPEG_VERSION source"
    rm -f "$FFMPEG_TAR_TMP"
    curl --http1.1 -fsSL --retry 5 --retry-delay 2 --retry-all-errors \
        -o "$FFMPEG_TAR_TMP" "$FFMPEG_URL"
    DOWNLOADED_FFMPEG_SHA="$(shasum -a 256 "$FFMPEG_TAR_TMP" | awk '{print $1}')"
    if [ "$DOWNLOADED_FFMPEG_SHA" != "$FFMPEG_SHA256" ] \
        || ! tar -tJf "$FFMPEG_TAR_TMP" > /dev/null 2>&1; then
        echo "ERR: FFmpeg source archive failed integrity validation" >&2
        rm -f "$FFMPEG_TAR_TMP"
        exit 1
    fi
    mv "$FFMPEG_TAR_TMP" "$FFMPEG_TAR"
fi

echo "==> building minimal LGPL FFmpeg with VideoToolbox"
(
    set -e
    FFMPEG_BUILD_DIR="$(mktemp -d -t rapid-ffmpeg-build.XXXXXX)"
    trap 'rm -rf "$FFMPEG_BUILD_DIR"' EXIT INT TERM
    tar -xJf "$FFMPEG_TAR" -C "$FFMPEG_BUILD_DIR"
    cd "$FFMPEG_BUILD_DIR/ffmpeg-${FFMPEG_VERSION}"
    # HEVC VideoToolbox needs the native HEVC decoder for bitstream parsing.
    # Configure calls the s16le/f32le pipe muxers pcm_s16le/pcm_f32le.
    MACOSX_DEPLOYMENT_TARGET=14.0 ./configure \
        --disable-everything \
        --disable-doc \
        --disable-debug \
        --disable-network \
        --disable-autodetect \
        --disable-shared \
        --enable-ffmpeg \
        --enable-ffprobe \
        --enable-avcodec \
        --enable-avformat \
        --enable-avfilter \
        --enable-swscale \
        --enable-protocol=file,pipe \
        --enable-demuxer=mov,rawvideo,matroska,wav,mp3,aac,flac,ogg \
        --enable-muxer=mov,mp4,rawvideo,pcm_s16le,pcm_f32le,image2pipe \
        --enable-decoder=h264,hevc,vp8,vp9,rawvideo,aac_at,mp3float,flac,vorbis,opus,pcm_s16le,pcm_s24le,pcm_s32le,pcm_f32le,pcm_u8 \
        --enable-parser=h264,hevc,vp8,vp9,aac,mpegaudio,flac,opus,vorbis \
        --enable-encoder=h264_videotoolbox,rawvideo,pcm_s16le,pcm_f32le,ppm \
        --enable-filter=crop,format,scale,aresample,aformat,anull,null,transpose,hflip,vflip \
        --enable-hwaccel=h264_videotoolbox,hevc_videotoolbox \
        --enable-audiotoolbox \
        --enable-videotoolbox > /dev/null
    if ! MACOSX_DEPLOYMENT_TARGET=14.0 make -j "$FFMPEG_BUILD_JOBS" ffmpeg ffprobe \
        > ffmpeg-build.log 2>&1; then
        echo "ERR: minimal FFmpeg build failed; compiler tail:" >&2
        tail -n 200 ffmpeg-build.log >&2
        exit 1
    fi
    strip -x ffmpeg ffprobe
    cp ffmpeg ffprobe "$STAGE/bin/"
    mkdir -p "$STAGE/licenses/sources"
    cp COPYING.LGPLv2.1 "$STAGE/licenses/FFmpeg-LGPL-2.1.txt"
    cp "$FFMPEG_TAR" "$STAGE/licenses/sources/ffmpeg-${FFMPEG_VERSION}.tar.xz"
)
for MEDIA_TOOL in ffmpeg ffprobe; do
    chmod +x "$STAGE/bin/$MEDIA_TOOL"
    otool -l "$STAGE/bin/$MEDIA_TOOL" | grep -q 'minos 14.0' || {
        echo "ERR: bundled $MEDIA_TOOL does not target macOS 14" >&2
        exit 1
    }
    FFMPEG_CONFIG="$("$STAGE/bin/$MEDIA_TOOL" -version | sed -n 's/^configuration: //p')"
    if [ -z "$FFMPEG_CONFIG" ]; then
        echo "ERR: bundled $MEDIA_TOOL did not report its build configuration" >&2
        exit 1
    fi
    case "$FFMPEG_CONFIG" in
        *--enable-gpl*|*--enable-nonfree*|*--enable-version3*)
            echo "ERR: bundled $MEDIA_TOOL enables GPL/nonfree/version3" >&2
            exit 1 ;;
    esac
done
mkdir -p "$STAGE/media-bin"
ln -s ../bin/ffmpeg "$STAGE/media-bin/ffmpeg"
ln -s ../bin/ffprobe "$STAGE/media-bin/ffprobe"

# ----- step 2: install rapid-mlx + runtime deps ------------------------

echo "==> installing rapid-mlx into site-packages (audio + Computer Use)"
if [ ! -d "$RAPID_MLX_SOURCE" ] || [ ! -f "$RAPID_MLX_SOURCE/pyproject.toml" ]; then
    echo "ERR: rapid-mlx engine source tree missing at: $RAPID_MLX_SOURCE" >&2
    echo "     In the monorepo the engine is the repository root (two levels" >&2
    echo "     up from apps/rapid-mac). If you copied apps/rapid-mac out of the" >&2
    echo "     monorepo, set RAPID_MLX_SOURCE (or RAPID_MLX_ENGINE_ROOT) to a" >&2
    echo "     checkout of the rapid-mlx engine." >&2
    exit 1
fi
RAPID_MLX_INSTALL_TARGET="$RAPID_MLX_SOURCE"
if [ -n "$RAPID_MLX_WHEEL" ]; then
    RAPID_MLX_INSTALL_TARGET="$RAPID_MLX_WHEEL"
    echo "==> using candidate wheel: $RAPID_MLX_WHEEL"
fi
# Drive dependency resolution with the pinned interpreter extracted above.
# Its pip is present during assembly and stripped only after both installs,
# keeping wheel selection tied to the exact ABI that ships in the bundle.
#
# Install the reviewed index closure with hashes before the source packages.
# Target macOS 14 for every native wheel, including MLX's metallib payload.
# No source distribution or unlisted transitive dependency may enter the bundle.
"$STAGE/python/bin/python3.12" -m pip install \
    --target "$STAGE/site-packages" \
    --platform macosx_14_0_arm64 \
    --only-binary=:all: \
    --require-hashes \
    --no-warn-script-location \
    --no-compile \
    --upgrade \
    --constraint "$SIDECAR_CONSTRAINTS" \
    --requirement "$SIDECAR_LOCK"

# The local application and immutable runtime source are installed separately;
# --no-deps prevents either from bypassing the reviewed index closure.
# Compute / Earn's Qwen27 default needs the immutable, qualified runtime.
# Derive its source pin from the adapter policy rather than duplicating it.
TENSORFOLD_RUNTIME_SPEC="$(python3 - "$RAPID_MLX_SOURCE" <<'PY'
import pathlib
import runpy
import sys

policy = runpy.run_path(str(pathlib.Path(sys.argv[1]) / "rapid_mlx/speculative/tensorfold_runtime.py"))
print(f"tensorfold @ git+{policy['SUPPORTED_RUNTIME_URL']}@{policy['SUPPORTED_REVISION']}")
PY
)"
# Build both with the locked setuptools and wheel. By default pip downloads the
# newest ones, unchecked, for every source build. They stay out of the bundle.
BUILD_TOOLS="$(mktemp -d -t rapid-build-tools.XXXXXX)"
"$STAGE/python/bin/python3.12" -m pip install \
    --target "$BUILD_TOOLS" \
    --only-binary=:all: \
    --require-hashes \
    --constraint "$RAPID_MLX_SOURCE/config/release-build-requirements.txt" \
    $(grep -oE '^(setuptools|wheel)==[0-9.]+' "$RAPID_MLX_SOURCE/config/release-build-requirements.txt")
PYTHONPATH="$BUILD_TOOLS" "$STAGE/python/bin/python3.12" -m pip install \
    --target "$STAGE/site-packages" \
    --no-warn-script-location \
    --no-compile \
    --upgrade \
    --no-build-isolation \
    --constraint "$SIDECAR_CONSTRAINTS" \
    --no-deps \
    "${RAPID_MLX_INSTALL_TARGET}[audio-desktop,computer-use]" \
    "$TENSORFOLD_RUNTIME_SPEC"
rm -rf "$BUILD_TOOLS"

# Verify the locked MLX pair targets the minimum supported macOS.
MLX_VERSION="$(PYTHONPATH="$STAGE/site-packages" \
    "$STAGE/python/bin/python3.12" -c \
    'from importlib.metadata import version; print(version("mlx"))')"
MLX_METAL_VERSION="$(PYTHONPATH="$STAGE/site-packages" \
    "$STAGE/python/bin/python3.12" -c \
    'from importlib.metadata import version; print(version("mlx-metal"))')"
for wheel in \
    "$STAGE/site-packages/mlx-${MLX_VERSION}.dist-info/WHEEL" \
    "$STAGE/site-packages/mlx_metal-${MLX_METAL_VERSION}.dist-info/WHEEL"; do
    grep -q '^Tag: .*macosx_14_0_arm64$' "$wheel" || {
        echo "ERR: Desktop sidecar resolved a non-macOS-14 MLX wheel: $wheel" >&2
        exit 1
    }
done

# The complete native stack is resolved for the build
# host. Fail closed if any platform wheel requires a macOS newer than the
# app's macOS 14 minimum, so a newer builder can never ship a binary that
# only loads on its own OS.
PYTHONPATH="$STAGE/site-packages" PYTHONNOUSERSITE=1 "$STAGE/python/bin/python3.12" -s - "$STAGE/site-packages" <<'PY'
import re
import sys
from pathlib import Path

too_new = []
for wheel in sorted(Path(sys.argv[1]).glob("*.dist-info/WHEEL")):
    for tag in re.findall(r"^Tag: \S+-macosx_(\d+)_(\d+)_\w+$", wheel.read_text(), re.M):
        if (int(tag[0]), int(tag[1])) > (14, 0):
            too_new.append(f"{wheel.parent.name}: macOS {tag[0]}.{tag[1]}")
if too_new:
    raise SystemExit(
        "ERR: sidecar wheels require a macOS newer than Desktop's macOS 14 "
        "minimum:\n  " + "\n  ".join(too_new)
    )
print("==> every bundled platform wheel targets macOS 14 or older: OK")
PY

# ----- step 2.5: full vision / image / video runtimes ------------------
#
# mlx-vlm, Pillow, mflux and mlx-video arrive with step 2's ordinary
# dependency resolution — the same runtimes a ``pip install rapid-mlx`` user
# gets, minus PyTorch and OpenCV (removed below). Video encoding is still routed through the first-party
# VideoToolbox bridge and the minimal LGPL FFmpeg built above (step 2.7
# below; the shim exports FFMPEG_BINARY so the video lane resolves it first).
#
# imageio-ffmpeg's wheel carries its own prebuilt, GPL-configured ffmpeg
# executable. Desktop never invokes it (FFMPEG_BINARY wins), it would be an
# unsigned extensionless Mach-O outside the signing sweep, and it would break
# the LGPL-only FFmpeg policy, so drop the binary and keep the Python package.
rm -rf "$STAGE/site-packages/imageio_ffmpeg/binaries/"ffmpeg-*
#
# OpenCV is excluded from the DMG pending a licensing decision: every
# opencv-python / opencv-python-headless macOS wheel embeds a GPL-configured
# FFmpeg (--enable-gpl --enable-version3, libx264/x265) in cv2/.dylibs, which
# conflicts with the Desktop's LGPL-only FFmpeg policy. The pip/PyPI base
# install keeps it. Nothing the Desktop advertises imports cv2 at module load
# (image input, image generation and video generation were smoke-proven
# without it); VLM *video input* is the one feature that needs it, and the
# engine rejects that request with a clear 400 when cv2 is absent.
rm -rf \
    "$STAGE/site-packages/cv2" \
    "$STAGE/site-packages/"opencv_python-*.dist-info \
    "$STAGE/site-packages/"opencv_python_headless-*.dist-info
# PyTorch is excluded too: with its exclusive dependencies it is ~560 MB of the
# installed app, and every model runs on MLX. The packages that declare it
# (rapid-mlx, mflux) only import it to read pickle checkpoints (.pt/.bin),
# which no model the Desktop offers uses; rapid_mlx.utils.torch_checkpoint
# explains that case to the user. The pip/PyPI base install keeps it. The
# step 6 smoke runs without these packages, so a dependency that starts
# importing them at load time fails the build.
rm -rf \
    "$STAGE/site-packages/torch" \
    "$STAGE/site-packages/"torch-*.dist-info \
    "$STAGE/site-packages/torchgen" \
    "$STAGE/site-packages/functorch" \
    "$STAGE/site-packages/torchvision" \
    "$STAGE/site-packages/"torchvision-*.dist-info \
    "$STAGE/site-packages/sympy" \
    "$STAGE/site-packages/isympy.py" \
    "$STAGE/site-packages/"sympy-*.dist-info \
    "$STAGE/site-packages/mpmath" \
    "$STAGE/site-packages/"mpmath-*.dist-info \
    "$STAGE/site-packages/networkx" \
    "$STAGE/site-packages/"networkx-*.dist-info
# mflux declares matplotlib (~27 MB with its exclusive dependencies) for a FLUX
# attention heatmap the engine never calls; the only other use is a plotting
# helper in mlx-vlm. fontTools goes further down, after pypdf is moved off it.
rm -rf \
    "$STAGE/site-packages/matplotlib" \
    "$STAGE/site-packages/"matplotlib-*.dist-info \
    "$STAGE/site-packages/mpl_toolkits" \
    "$STAGE/site-packages/pylab.py" \
    "$STAGE/site-packages/contourpy" \
    "$STAGE/site-packages/"contourpy-*.dist-info \
    "$STAGE/site-packages/kiwisolver" \
    "$STAGE/site-packages/"kiwisolver-*.dist-info \
    "$STAGE/site-packages/cycler" \
    "$STAGE/site-packages/"cycler-*.dist-info
# Installed because another package declares them, imported by nothing the app
# runs (~12 MB): hf_transfer (mflux declares it, huggingface_hub no longer uses
# it), setuptools (only builds C extensions; its .pth file also ran at every
# start), tzdata (macOS has its own time zone files, and Python reads those
# first) and what matplotlib leaves behind.
rm -rf \
    "$STAGE/site-packages/hf_transfer" \
    "$STAGE/site-packages/"hf_transfer-*.dist-info \
    "$STAGE/site-packages/setuptools" \
    "$STAGE/site-packages/"setuptools-*.dist-info \
    "$STAGE/site-packages/_distutils_hack" \
    "$STAGE/site-packages/distutils-precedence.pth" \
    "$STAGE/site-packages/tzdata" \
    "$STAGE/site-packages/"tzdata-*.dist-info \
    "$STAGE/site-packages/pyparsing" \
    "$STAGE/site-packages/"pyparsing-*.dist-info \
    "$STAGE/site-packages/dateutil" \
    "$STAGE/site-packages/"python_dateutil-*.dist-info \
    "$STAGE/site-packages/six.py" \
    "$STAGE/site-packages/"six-*.dist-info
# transformers decides that an image-processing module needs torchvision when
# its source merely mentions "TorchvisionBackend". That also hides the
# AutoImageProcessor entry point and the PIL-only SmolVLM / Idefics processors,
# whose docstrings name it. Match modules that subclass it instead. Fail when
# upstream changes the rule, so the patch is reviewed and not skipped.
"$STAGE/python/bin/python3.12" - \
    "$STAGE/site-packages/transformers/utils/import_utils.py" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
source = path.read_text(encoding="utf-8")
old = '"image_processing_" in name and "TorchvisionBackend" in content'
new = '"image_processing_" in name and "(TorchvisionBackend)" in content'
if source.count(old) != 1:
    raise SystemExit(
        "ERR: transformers' torchvision rule changed; re-check that "
        "AutoImageProcessor loads without PyTorch"
    )
path.write_text(source.replace(old, new), encoding="utf-8")
PY
# Fail closed if any GPL FFmpeg component is still staged (OpenCV, PyAV or any
# future wheel can carry one). The minimal FFmpeg built above is LGPL-only.
GPL_FFMPEG_LIBS="$(find "$STAGE" \( -name 'libx264*' -o -name 'libx265*' \
    -o -name 'libpostproc*' -o -name 'libvidstab*' -o -name 'librubberband*' \) -print)"
if [ -n "$GPL_FFMPEG_LIBS" ]; then
    echo "ERR: GPL FFmpeg components staged in the Desktop sidecar:" >&2
    echo "$GPL_FFMPEG_LIBS" >&2
    exit 1
fi
# Filenames are not enough: a statically linked FFmpeg embeds its configure
# line. Reject any staged native binary that carries a GPL/nonfree build.
GPL_FFMPEG_BINARIES="$(find "$STAGE" -type f \( -name '*.dylib' -o -name '*.so' -o -perm -u+x \) \
    -not -name '*.py' -not -name '*.pyc' -not -name '*.sh' -print0 \
    | xargs -0 grep -laE -- '--enable-(gpl|nonfree)' 2>/dev/null || true)"
if [ -n "$GPL_FFMPEG_BINARIES" ]; then
    echo "ERR: GPL/nonfree FFmpeg build staged in the Desktop sidecar:" >&2
    echo "$GPL_FFMPEG_BINARIES" >&2
    exit 1
fi
echo "==> no GPL FFmpeg components staged: OK"

# ----- step 2.7: video encoder routing + LTX-2.5 runtime ----------------
#
# LTX-2.5 ships inside the rapid-mlx distribution as two vendored top-level
# packages (ltx_core_mlx, ltx_pipelines_mlx). A signed app cannot clone a
# repository or provision a runtime after launch, so embed the exact packages
# from the source tree. Verify their provenance and tree digest first: an
# unaudited or locally modified runtime must never be signed into the app.
LTX25_PACKAGES="ltx_core_mlx ltx_pipelines_mlx"
echo "==> verifying vendored LTX-2.5 runtime provenance"
if ! "$STAGE/python/bin/python3.12" \
    "$RAPID_MLX_SOURCE/scripts/vendor_ltx25.py" \
    --check --root "$RAPID_MLX_SOURCE"; then
    echo "ERR: vendored LTX-2.5 runtime failed provenance verification" >&2
    exit 1
fi
mkdir -p "$STAGE/licenses"
for LTX25_PACKAGE in $LTX25_PACKAGES; do
    LTX25_PACKAGE_DIR="$RAPID_MLX_SOURCE/$LTX25_PACKAGE"
    if [ ! -d "$LTX25_PACKAGE_DIR" ]; then
        echo "ERR: vendored LTX-2.5 package missing: $LTX25_PACKAGE_DIR" >&2
        exit 1
    fi
    # ``pip install --target`` of the source tree may already have placed the
    # package here; replace it so the audited copy is not nested one level down.
    rm -rf "$STAGE/site-packages/$LTX25_PACKAGE"
    cp -R "$LTX25_PACKAGE_DIR" "$STAGE/site-packages/$LTX25_PACKAGE"
    cp "$LTX25_PACKAGE_DIR/LICENSE" \
        "$STAGE/licenses/LTX-2.5-MLX-MIT-$LTX25_PACKAGE.txt"
    cp "$LTX25_PACKAGE_DIR/NOTICE" \
        "$STAGE/licenses/LTX-2.5-MLX-NOTICE-$LTX25_PACKAGE.txt"
done

# Upstream 0.1.36 writes MP4 through optional OpenCV/imageio. Replace only
# the two pinned encoder seams with Rapid's atomic VideoToolbox bridge. Hashes
# make an upstream reshaping a hard build failure instead of a guessed patch.
"$STAGE/python/bin/python3.12" - "$STAGE/site-packages" <<'PY'
import hashlib
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
ltx = root / "mlx_video/generate_av.py"
wan = root / "mlx_video/models/wan/postprocess.py"
expected = {
    ltx: "df0b12b32639815bb53bc1803e00fa0fa5ecfcbbc3ecc1f81c2817f9494a4687",
    wan: "772904d1447ab109417141c6cbde43561cb32eb4f800f66d50a4b83b0ab877ff",
}
for path, digest in expected.items():
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        raise SystemExit(
            f"ERR: pinned video runtime changed at {path}; "
            "re-audit the OpenCV-free encoder patch"
        )

ltx_source = ltx.read_text()
old = '''    try:
        import cv2

        h, w = video_np.shape[1], video_np.shape[2]
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out = cv2.VideoWriter(str(temp_video_path), fourcc, fps, (w, h))
        for frame in video_np:
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        out.release()
        print(f"{Colors.GREEN}✅ Video encoded{Colors.RESET}")
    except Exception as e:
        print(f"{Colors.RED}❌ Video encoding failed: {e}{Colors.RESET}")
        return None, None
'''
new = '''    try:
        from rapid_mlx.video.encoding import encode_rgb_video

        encode_rgb_video(video_np, temp_video_path, fps)
        print(f"{Colors.GREEN}✅ Video encoded{Colors.RESET}")
    except Exception as e:
        print(f"{Colors.RED}❌ Video encoding failed: {e}{Colors.RESET}")
        return None, None
'''
if ltx_source.count(old) != 1:
    raise SystemExit("ERR: LTX encoder block no longer matches the audited patch")
ltx.write_text(ltx_source.replace(old, new, 1))

wan.write_text('''import numpy as np


def save_video(frames: np.ndarray, output_path: str, fps: int = 16):
    """Save RGB video frames through Rapid's bundled VideoToolbox bridge."""
    from rapid_mlx.video.encoding import encode_rgb_video

    encode_rgb_video(frames, output_path, fps)
''')
print("==> mlx-video encoders routed through bundled FFmpeg: OK")
PY

# Check installed dependency edges, including the pinned TensorFold MLX exception.
PYTHONPATH="$STAGE/site-packages" PYTHONNOUSERSITE=1 \
    "$STAGE/python/bin/python3.12" -s \
    "$REPO_ROOT/scripts/check-sidecar-distributions.py" \
    "$STAGE/site-packages" --notices "$STAGE/licenses"

# ----- step 3: strip dev / unused artifacts ----------------------------

echo "==> stripping dev artifacts"
rm -rf \
    "$STAGE/site-packages/pip" \
    "$STAGE/site-packages/pip-"*.dist-info \
    "$STAGE/site-packages/bin" \
    "$STAGE/site-packages/mlx/include" \
    "$STAGE/site-packages/mlx/lib/cmake"
rm -rf \
    "$STAGE/python/lib/python3.12/ensurepip" \
    "$STAGE/python/lib/python3.12/idlelib" \
    "$STAGE/python/lib/python3.12/turtledemo" \
    "$STAGE/python/lib/python3.12/tkinter" \
    "$STAGE/python/lib/python3.12/test" \
    "$STAGE/python/include" \
    "$STAGE/python/share/man"
# The embedded python ships a full pip in its OWN site-packages
# (python/lib/.../site-packages/pip, ~12 MB) — distinct from the
# rapid-mlx site-packages/pip stripped above. Nothing at runtime pip-
# installs from the bundle; build-time installs are complete before this
# point and ensurepip is removed just above, so this is pure dead weight.
rm -rf \
    "$STAGE/python/lib/python3.12/site-packages/pip" \
    "$STAGE/python/lib/python3.12/site-packages/pip-"*.dist-info
# Drop the orphaned Tcl/Tk runtime. tkinter's Python package was removed
# just above, so the Tcl/Tk script libraries + dylibs + the _tkinter C
# extension are unreachable (nothing else in the bundle links Tcl/Tk —
# mlx / numpy / PIL.ImageTk all route through tkinter). ~10 MB + 7
# Mach-Os; MACHO_BASELINE_COUNT above is set to the post-trim count.
rm -rf \
    "$STAGE/python/lib/"libtcl*.dylib \
    "$STAGE/python/lib/"libtk*.dylib \
    "$STAGE/python/lib/"tcl* \
    "$STAGE/python/lib/"tk* \
    "$STAGE/python/lib/"thread* \
    "$STAGE/python/lib/"itcl* \
    "$STAGE/python/lib/python3.12/lib-dynload/"_tkinter*.so
# python-build-standalone includes a shared libpython for embedders in
# addition to its statically linked interpreter. The helper scans every
# bundled Mach-O and refuses deletion if any current or future wheel links
# the shared library; it also refuses an incomplete or broken scan.
"$REPO_ROOT/scripts/prune-unused-libpython.sh" "$STAGE"
# Console scripts for modules step 3 just deleted. python-build-standalone's
# bin/ ships launchers for pip, idlelib, 2to3, pydoc and the build-time
# sysconfig helpers; with those packages gone each one is a shell stub that
# execs the interpreter straight into `ModuleNotFoundError` (verified: pip →
# "No module named 'pip'", idle3.12 → "No module named 'idlelib'"). Only the
# interpreter and its python / python3 symlinks are reachable from
# sidecar-shim.sh. Tiny on disk, but they are signed and sealed like
# everything else, so a user who finds one and runs it gets a traceback out
# of an otherwise-working install.
rm -f \
    "$STAGE/python/bin/"pip "$STAGE/python/bin/"pip3 "$STAGE/python/bin/"pip3.12 \
    "$STAGE/python/bin/"idle3 "$STAGE/python/bin/"idle3.12 \
    "$STAGE/python/bin/"2to3 "$STAGE/python/bin/"2to3-3.12 \
    "$STAGE/python/bin/"pydoc3 "$STAGE/python/bin/"pydoc3.12 \
    "$STAGE/python/bin/"python3-config "$STAGE/python/bin/"python3.12-config
# Build-time-only sysconfig data: pkgconfig/ and config-3.12-darwin/ exist to
# compile C extensions against this interpreter (the latter also carries a
# static libpython*.a), and pydoc_data backs the pydoc launcher removed just
# above. The bundle never compiles anything at runtime.
rm -rf \
    "$STAGE/python/lib/pkgconfig" \
    "$STAGE/python/lib/python3.12/config-3.12-darwin" \
    "$STAGE/python/lib/python3.12/pydoc_data"
find "$STAGE" -type d -name __pycache__ -prune -exec rm -rf {} +

# ----- step 3.5: aggressive trim (post-strip, pre-compileall) ----------
#
# rapid-desktop's `.app` bundle hit 858 MB (machinefi/rapid-desktop#242
# CI gate caps at 500 MB). The sidecar contributes ~498 MB raw; this
# step trims ~80 MB of code we never load at runtime.
#
# Two safe drops:
#   1. transformers/models/*/modeling_*.py — PyTorch model classes. PyTorch
#      is not bundled, so none of them can be imported, whichever family
#      they belong to. transformers/models/auto/ stays: it holds the
#      tokenizer + config dispatch we do need. modular_*.py go too: they
#      are what the other files are generated from, and transformers' lazy
#      loader skips them.
#   2. image_processing_*.py + feature_extraction_*.py — historically
#      treated as text-only-sidecar dead code. NO LONGER TRUE: as of
#      v0.7.41 the bundled rapid-mlx ships multimodal aliases
#      (gemma-3n-e2b-4bit, gemma-3n-e4b-4bit, qwen3-vl-2b-4bit, ...)
#      that route through mlx-vlm, and mlx-vlm DOES instantiate the
#      transformers processor / feature-extractor for those families.
#
# rapid-desktop#312 (v0.7.17 P0): the unconditional trim deleted
# transformers/models/gemma3n/feature_extraction_gemma3n.py and
# transformers/models/gemma3n/modeling_gemma3n.py; first boot of
# `rapid-mlx serve gemma-3n-e2b-4bit` crashed with
# `ValueError: Could not find Gemma3nAudioFeatureExtractor` and
# `Application startup failed`. Same shape for qwen3-vl.
#
# Fix: build an allowlist of transformers/models/<dir>/ subtrees to
# PRESERVE their processors by enumerating mlx-vlm's bundled model dirs
# at $STAGE/site-packages/mlx_vlm/models/. Any transformers/models/
# subdir whose basename matches an mlx-vlm model dir keeps its image
# processors and feature extractors. The allowlist is regenerated each
# build, so a future v0.7.42 that adds another VLM family to mlx-vlm
# automatically picks up the new dir with no script edit.
#
# Edge cases handled below:
#   * mlx-vlm not bundled (text-only build) → VLM_DIRS empty → the
#     find behaviour is identical to the pre-#312 version.
#   * mlx-vlm dir name with no matching transformers/models/<dir>/ →
#     -path prune is a no-op for that name, no harm.
#   * step 3.6 .pyc hoist (below) already skips
#     transformers/models/* via `-not -path "*/transformers/models/*"`,
#     so the preserved .py files stay in source form and the
#     transformers lazy import_structure registry still finds them.
#
# The desktop STT lane also needs WhisperFeatureExtractor. mlx-community's
# MLX Whisper checkpoints intentionally contain weights/config only, so
# STTEngine attaches a WhisperProcessor from the matching openai/whisper-*
# repo. Deleting feature_extraction_whisper.py makes that processor fail even
# when all of its config/tokenizer files are available. Preserve this single
# audio implementation without retaining every transformers audio family.

echo "==> building multimodal trim allowlist from mlx-vlm bundled models"
VLM_DIRS=()
if [ -d "$STAGE/site-packages/mlx_vlm/models" ]; then
    while IFS= read -r d; do
        VLM_DIRS+=("$(basename "$d")")
    done < <(find "$STAGE/site-packages/mlx_vlm/models" \
        -mindepth 1 -maxdepth 1 -type d -not -name "__pycache__")
fi
echo "==> mlx-vlm bundled model dirs: ${#VLM_DIRS[@]}"

# Compose the find -path ... -prune args once. Each preserved dir
# contributes ` -o -path "*/transformers/models/<dir>/*" -prune` so the
# media-processor find below honours the allowlist. `auto/` stays pruned for
# the same reason as before (tokenizer/config dispatch we DO need).
#
# Note on array under `set -u`: the script enables `set -u` at top.
# `"${VLM_DIRS[@]}"` with an empty array would trip nounset on bash
# < 4.4 (macos system bash is 3.2, but the CI runner + dev shells we
# care about use bash 5+). We guard the expansion with the
# `${#VLM_DIRS[@]}` length check so the empty-array branch never
# touches `${VLM_DIRS[@]}`.
PRUNE_ARGS=( -path "*/auto/*" -prune )
if (( ${#VLM_DIRS[@]} > 0 )); then
    for v in "${VLM_DIRS[@]}"; do
        PRUNE_ARGS+=( -o -path "*/transformers/models/$v/*" -prune )
    done
fi

echo "==> trimming transformers PyTorch model implementations and their templates"
find "$STAGE/site-packages/transformers/models" -type f \
    \( -name "modeling_*.py" -o -name "modular_*.py" \) \
    -not -path "*/transformers/models/auto/*" \
    -print -delete
echo "==> trimming transformers media processors (preserving multimodal allowlist)"
find "$STAGE/site-packages/transformers/models" \
    "${PRUNE_ARGS[@]}" -o \
    \( -name "image_processing_*.py" -o -name "feature_extraction_*.py" \) \
    -not -path "*/transformers/models/whisper/feature_extraction_whisper.py" \
    -print -delete

echo "==> trimming numpy dev/test detritus"
rm -rf \
    "$STAGE/site-packages/numpy/random/_examples" 2>/dev/null || true
# Sweep every numpy `tests/` package (~9 MB across _core, lib, ma,
# random, linalg, polynomial, matrixlib, fft, testing, typing, f2py,
# distutils). numpy never imports its own test suites at runtime, and
# they carry no Mach-Os (verified: pure .py + data fixtures).
find "$STAGE/site-packages/numpy" -type d -name tests -prune -exec rm -rf {} + 2>/dev/null || true

# Runtime never imports mlx-audio's own unit suites either.
find "$STAGE/site-packages/mlx_audio" -type d -name tests -prune -exec rm -rf {} + 2>/dev/null || true

# pyobjc-core wheels include their upstream extension test bundle and dSYM
# companions. Neither is imported by ApplicationServices/Quartz at runtime;
# leaving them would add more than a hundred debug/test Mach-Os to the signing
# sweep. Keep the 21 framework/runtime extensions and remove only that payload.
rm -rf "$STAGE/site-packages/PyObjCTest"
find "$STAGE/site-packages" -type d -name '*.dSYM' -prune -exec rm -rf {} +

# Speech recognition and Phi-4 multimodal use SciPy for one thing: resampling
# audio. rapid_mlx.audio.resampling has the same two functions in NumPy, so
# point them there and drop SciPy (52 MB and 100 native libraries). Fail when an
# upstream import changes, so the patch is reviewed and not skipped.
"$STAGE/python/bin/python3.12" - "$STAGE/site-packages" <<'PY'
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
patches = (
    (
        "mlx_audio/resample.py",
        r"^from scipy import signal$",
        "from rapid_mlx.audio import resampling as signal",
        1,
    ),
    (
        "mlx_vlm/models/phi4mm/processing_phi4mm.py",
        r"\bimport scipy\.signal$",
        "from rapid_mlx.audio import resampling",
        3,
    ),
    (
        "mlx_vlm/models/phi4mm/processing_phi4mm.py",
        r"\bscipy\.signal\.resample_poly\(",
        "resampling.resample_poly(",
        3,
    ),
)
for name, old, new, expected in patches:
    path = root / name
    source, count = re.subn(old, new, path.read_text(encoding="utf-8"), flags=re.M)
    if count != expected:
        raise SystemExit(f"ERR: {name} uses SciPy differently; re-check its resampling")
    path.write_text(source, encoding="utf-8")
PY
rm -rf "$STAGE/site-packages/scipy" "$STAGE/site-packages/"scipy-*.dist-info

# pypdf uses fontTools for one thing when it reads text: the character encoding
# inside an embedded CFF font. rapid_mlx.local_search.cff_encoding reads that
# table, so point pypdf there and drop fontTools (14 MB and 6 native libraries).
# Its other use, writing text into PDF forms, is never called here.
"$STAGE/python/bin/python3.12" - "$STAGE/site-packages/pypdf/_cmap.py" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
source = path.read_text(encoding="utf-8")
patches = (
    (
        "    from .generic._font import HAS_FONTTOOLS  # noqa: PLC0415\n",
        "    HAS_FONTTOOLS = True  # rapid_mlx.local_search.cff_encoding\n",
    ),
    (
        "        from fontTools.cffLib import CFFFontSet  # noqa: PLC0415\n"
        "        cff_set = CFFFontSet()\n"
        "        cff_set.decompile(BytesIO(font_data), None)\n"
        "        cff_font = cff_set.topDictIndex[0]\n"
        "        cff_encoding = cff_font.Encoding\n",
        "        from rapid_mlx.local_search.cff_encoding import read_encoding\n"
        "        cff_encoding = read_encoding(font_data)\n",
    ),
    (
        "        if isinstance(cff_encoding, str):\n",
        "        if cff_encoding is None:\n",
    ),
)
for old, new in patches:
    if source.count(old) != 1:
        raise SystemExit("ERR: pypdf uses fontTools differently; re-check PDF fonts")
    source = source.replace(old, new)
path.write_text(source, encoding="utf-8")
PY
rm -rf \
    "$STAGE/site-packages/fontTools" \
    "$STAGE/site-packages/"fonttools-*.dist-info

# The cryptography package (11 MB) is only used to decrypt PDF files. macOS has
# the same ciphers built in, and rapid_mlx.local_search.pdf_crypto calls them
# through pypdf's provider interface. PyJWT also imports it, but only to sign
# with a private key, which the app never does.
"$STAGE/python/bin/python3.12" - \
    "$STAGE/site-packages/pypdf/_crypt_providers/__init__.py" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
source = path.read_text(encoding="utf-8")
old = "    from pypdf._crypt_providers._cryptography import (\n"
new = "    from rapid_mlx.local_search.pdf_crypto import (\n"
if source.count(old) != 1:
    raise SystemExit("ERR: pypdf picks its cipher library differently; re-check it")
path.write_text(source.replace(old, new), encoding="utf-8")
PY
rm -rf \
    "$STAGE/site-packages/cryptography" \
    "$STAGE/site-packages/"cryptography-*.dist-info

# mlx-audio's speech loader imports an audio player for its command line, and
# with it sounddevice and PortAudio (2 MB, loaded at the first spoken reply).
# The app plays audio itself. Fail when the import changes.
"$STAGE/python/bin/python3.12" - \
    "$STAGE/site-packages/mlx_audio/tts/generate.py" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
source = path.read_text(encoding="utf-8")
old = "from .audio_player import AudioPlayer\n"
new = "AudioPlayer = None  # playback needs sounddevice, which is not bundled\n"
if source.count(old) != 1:
    raise SystemExit("ERR: mlx-audio loads its audio player differently; re-check it")
path.write_text(source.replace(old, new), encoding="utf-8")
PY
rm -rf \
    "$STAGE/site-packages/sounddevice.py" \
    "$STAGE/site-packages/_sounddevice.py" \
    "$STAGE/site-packages/_sounddevice_data" \
    "$STAGE/site-packages/"sounddevice-*.dist-info

# wcwidth's optional C extension only speeds up the width of terminal text; the
# package falls back to its Python version.
rm -f "$STAGE/site-packages/wcwidth/"_wcwidth_c*.so

# mlx-audio ships implementations for dozens of TTS families. The desktop
# picker deliberately exposes only Qwen3 CustomVoice: it offers real named
# preset speakers without the large Kokoro G2P or F5 cloning dependency
# stacks. mlx-audio 0.5.3's Qwen3 speech tokenizer imports the shared codec
# registry, whose StepAudio2 implementation reuses Chatterbox's S3Gen
# transformer blocks. Keep that transitive runtime closure even though
# Chatterbox is not exposed in the Desktop picker. Drop the remaining family
# implementations to keep the bundle lean.
if [ -d "$STAGE/site-packages/mlx_audio/tts/models" ]; then
    find "$STAGE/site-packages/mlx_audio/tts/models" \
        -mindepth 1 -maxdepth 1 -type d \
        -not -name qwen3_tts -not -name chatterbox -not -name __pycache__ \
        -prune -exec rm -rf {} +
fi

# Pre-compile every .py in the bundled stdlib + site-packages BEFORE
# we codesign. Otherwise CPython's import machinery writes .pyc files
# into __pycache__/ at runtime on first use, those additions are
# unsealed (codesign --verify --deep reports "a sealed resource is
# missing or invalid"), and any `spctl --assess` after first launch
# rejects the bundle:
#
#   * Migration Assistant copy to a new Mac → first launch fails
#     "App is damaged, move to Trash".
#   * macOS major upgrade re-evaluates Gatekeeper → same.
#   * User moves /Applications/Rapid-MLX Desktop.app and back → same.
#
# rapid-desktop issue #230 — confirmed in v0.6.14 with 1008 stray
# .pyc files post-launch. Notarisation is unaffected (the ticket lives
# in xattr metadata, not the sealed resource directory), only the
# spctl-assess re-check path.
#
# SOURCE_DATE_EPOCH freezes the .pyc magic-number timestamp so builds
# stay byte-reproducible — without it every CI re-run produces a
# different bundle and the upstream `MACHO_BASELINE_COUNT` drift
# heuristic becomes meaningless. Falls back to 0 when the build runs
# outside a git checkout (smoke test fixtures).
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "$REPO_ROOT" log -1 --format=%ct HEAD 2>/dev/null || echo 0)}"
export SOURCE_DATE_EPOCH
echo "==> pre-compiling .pyc cache (SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH)"
"$STAGE/python/bin/python3.12" -m compileall -q -f -j "$COMPILEALL_JOBS" \
    "$STAGE/python/lib/python3.12" \
    "$STAGE/site-packages" \
    || { echo "ERR: compileall failed; bundle would seal-break on first launch" >&2; exit 1; }

# ----- step 3.6: drop .py sources in site-packages, hoist .pyc ---------
#
# Scope: site-packages only. The bundled stdlib under
# $STAGE/python/lib/python3.12/ is left in source form on purpose — the
# stdlib is only ~30 MB on disk after the step-3 strip, and its
# __pycache__/ entries are already populated by the compileall step
# above so import latency is identical either way.
#
# After compileall, every imported module has a sibling .pyc under
# __pycache__/<name>.<cache-tag>.pyc. Python's regular-package loader
# only treats __pycache__/<name>.<cache-tag>.pyc as a CACHE for an
# adjacent <name>.py; if the .py is missing, that .pyc is ignored
# (verified empirically — websockets.imports, every submodule, broke).
#
# For sourceless loading we hoist the .pyc up to the package directory
# and rename it to plain <name>.pyc — that IS a real module file from
# Python's perspective (see PEP 488 / importlib._bootstrap_external
# SourcelessFileLoader). Then we can safely delete the .py.
#
# IMPORTANT EXCLUSIONS:
#   * __init__.py — we keep the source to guarantee the package is
#     treated as a regular package (sourceless __init__.pyc also works
#     in theory, but keeping the source is ~negligible cost and avoids
#     a class of namespace-package downgrade bugs in tools that probe
#     __file__).
#   * site-packages/cv2/ — OpenCV's loader exec()s its config*.py files
#     by source path and refuses to import without them.
#   * Anything under site-packages/transformers/models/ — transformers
#     scans that subtree at import time (define_import_structure /
#     create_import_structure_from_path) and only recognises .py
#     files when building its lazy-load registry; sourceless .pyc
#     makes the registry empty and the top-level `import transformers`
#     raises `KeyError: frozenset()`. Other transformers subpackages
#     (utils/, generation/, models/auto/) are hoisted normally.
#
# The sidecar-shim exports PYTHONDONTWRITEBYTECODE=1 so Python won't
# attempt to write new .pyc on startup (which would also break the
# codesign seal — see step 3 above).
#
# Caveat: crash tracebacks lose source-line CONTENT for non-__init__
# modules (file:line is still shown, but the actual line of source is
# not). Acceptable for the sidecar — we capture structured logs via
# rapid-mlx telemetry. Set SKIP_SOURCE_DROP=1 to keep .py sources for
# local sidecar debugging.

if [[ "${SKIP_SOURCE_DROP:-0}" != "1" ]]; then
    # Derive the cpython cache tag from the bundled interpreter so a
    # future PBS bump to 3.13 / 3.14 doesn't silently skip this whole
    # step (the .pyc filenames embed the major.minor in the tag —
    # `cpython-312` today, `cpython-313` tomorrow). Falls back to the
    # build-host interpreter if the bundled one can't be invoked, which
    # is fine in practice (PBS_VERSION pins major.minor).
    CACHE_TAG="$("$STAGE/python/bin/python3.12" -c \
        'import sys; print(sys.implementation.cache_tag)' \
        2>/dev/null || echo "cpython-312")"
    PYC_SUFFIX=".${CACHE_TAG}.pyc"
    echo "==> hoisting .pyc out of __pycache__/ and dropping .py sources (cache tag: $CACHE_TAG)"
    # Strategy: walk every __pycache__/ in site-packages, for each
    # <name>.<cache-tag>.pyc whose adjacent <parent>/<name>.py exists,
    # `mv` the .pyc up to <parent>/<name>.pyc and delete the .py.
    # Skip __init__ so packages stay regular packages.
    #
    # EXCLUSIONS: transformers/models/ needs its source registry. TensorFold
    # also loads its vendored drafter by an explicit model_mlx.py path and
    # fingerprints Python kernel sources; a .pyc-only package cannot load.
    # The vendored LTX-2.5 packages keep their sources because the runtime
    # reads ``_vendored.py`` provenance from disk to decide whether the
    # bundled runtime is intact; a .pyc-only copy would be rejected as
    # damaged at preflight and on every generation request.
    find "$STAGE/site-packages" -type d -name __pycache__ \
        -not -path "*/transformers/models/*" \
        -not -path "*/site-packages/tensorfold/*" \
        -not -path "*/site-packages/ltx_core_mlx/*" \
        -not -path "*/site-packages/ltx_pipelines_mlx/*" \
        -not -path "*/site-packages/cv2/*" -print | \
    while read -r cachedir; do
        parent="$(dirname "$cachedir")"
        for pyc in "$cachedir"/*"$PYC_SUFFIX"; do
            [[ -f "$pyc" ]] || continue
            base="$(basename "$pyc" "$PYC_SUFFIX")"
            [[ "$base" == "__init__" ]] && continue
            src="$parent/$base.py"
            [[ -f "$src" ]] || continue
            mv -f "$pyc" "$parent/$base.pyc"
            rm -f "$src"
        done
        # Drop the cache dir entirely if it's now empty. Keep a
        # non-empty __pycache__ otherwise so packages that still
        # have remaining .py (e.g. __init__.py) cache normally.
        rmdir "$cachedir" 2>/dev/null || true
    done
else
    echo "==> SKIP_SOURCE_DROP=1, keeping .py sources for sidecar debug"
fi

# ----- step 4: shim entrypoint -----------------------------------------

# Verify the actual post-trim runtime even on local builds that skip the
# expensive multimodal smoke. Missing provenance or a wrong MLX pin must
# fail assembly before Compute / Earn can offer the TensorFold default.
PYTHONPATH="$STAGE/site-packages" PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 "$STAGE/python/bin/python3.12" -s -c \
    'from rapid_mlx.speculative.tensorfold_qwen27 import require_runtime, require_environment; require_runtime(); require_environment(); from tensorfold.engine.lane_engine import LaneEngine; from tensorfold.engine.prefill_plan import PrefillPlan, message_markers; from tensorfold.server.app import ChatApp; from tensorfold.drafters.dflash_drafter import _vendor; _vendor(); print("==> bundled Qwen27 TensorFold runtime: OK")'

# Pasted Hugging Face links are judged against the loader inventory, which
# must still be readable once site-packages is sourceless. Without it every
# non-catalog link reports "could not be verified" in Desktop.
PYTHONPATH="$STAGE/site-packages" PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 "$STAGE/python/bin/python3.12" -s -c \
    'from rapid_mlx.byom.preflight import supported_model_types as s; t = s(); assert t and {"llama", "qwen3", "gemma4"} <= t, t; print("==> bundled model-architecture inventory: OK (%d types)" % len(t))'

cp "${REPO_ROOT}/scripts/sidecar-shim.sh" "$STAGE/bin/rapid-mlx"
chmod +x "$STAGE/bin/rapid-mlx"

# ----- step 5: count + sign Mach-Os ------------------------------------

echo "==> enumerating Mach-Os"
MACHOS_LIST="$(mktemp)"
# Catch INT/TERM in addition to normal exit so Ctrl-C in interactive
# runs doesn't leak the tmpfile (codex r1 NIT).
trap 'rm -f "$MACHOS_LIST"' EXIT INT TERM
"$STAGE/python/bin/python3.12" "$ENGINE_ROOT/scripts/sidecar_macho_inventory.py" "$STAGE" "$MACHOS_LIST"

# The sidecar interpreter is arm64-only. Drop unused Intel slices from
# universal wheels before counting/signing, including --skip-codesign builds.
# Preserve each file's mode when replacing it with the thinned Mach-O.
THINNED_COUNT=0
while IFS= read -r f; do
    if ! arches="$(lipo -archs "$f")"; then
        echo "ERR: lipo could not inspect $f" >&2
        exit 1
    fi
    read -r -a MACHO_ARCHS <<< "$arches"
    if [ "${#MACHO_ARCHS[@]}" -gt 1 ]; then
        case " $arches " in
            *" arm64 "*) ;;
            *) echo "ERR: multi-arch Mach-O lacks arm64: $f ($arches)" >&2; exit 1 ;;
        esac
        if ! mode="$(stat -f '%Lp' "$f")"; then
            echo "ERR: could not read Mach-O mode: $f" >&2
            exit 1
        fi
        if ! lipo "$f" -thin arm64 -output "$f.thin.$$" \
            || ! chmod "$mode" "$f.thin.$$" \
            || ! mv "$f.thin.$$" "$f"; then
            rm -f "$f.thin.$$"
            echo "ERR: could not thin Mach-O to arm64: $f" >&2
            exit 1
        fi
        THINNED_COUNT=$(( THINNED_COUNT + 1 ))
    fi
done < "$MACHOS_LIST"
echo "==> thinned $THINNED_COUNT multi-arch Mach-Os to arm64"

MACHO_COUNT="$(wc -l < "$MACHOS_LIST" | tr -d ' ')"
echo "    found $MACHO_COUNT Mach-Os (baseline $MACHO_BASELINE_COUNT, tolerance $MACHO_TOLERANCE)"

# Sanity guard (codex r1 B2 + r2 N4): a partial pip install can leave us
# with 30-50 Mach-Os instead of 77 and we'd report "drift" pointing the
# operator at re-baselining when the real fix is reading the pip log.
# Anything below half the baseline is almost certainly an install bug,
# not a wheel-set evolution. For very small baselines (test fixtures
# overriding via env) we clamp the floor to baseline-2 so a 5-mach-o
# baseline doesn't end up with a floor of 2 that masks real drops.
if [ "$MACHO_BASELINE_COUNT" -gt 20 ]; then
    MACHO_FLOOR=$(( MACHO_BASELINE_COUNT / 2 ))
else
    MACHO_FLOOR=$(( MACHO_BASELINE_COUNT - 2 ))
fi
if [ "$MACHO_COUNT" -lt "$MACHO_FLOOR" ]; then
    cat >&2 <<EOF
ERR: only $MACHO_COUNT Mach-Os found (< floor $MACHO_FLOOR ≈ half baseline
$MACHO_BASELINE_COUNT). This almost always means pip install above
silently dropped wheels — re-read the pip output, do NOT bump
MACHO_BASELINE_COUNT to paper over this.
EOF
    exit 1
fi

DIFF=$(( MACHO_COUNT - MACHO_BASELINE_COUNT ))
ABS_DIFF=${DIFF#-}
if [ "$ABS_DIFF" -gt "$MACHO_TOLERANCE" ]; then
    cat >&2 <<EOF
ERR: Mach-O count drift ($MACHO_COUNT vs baseline $MACHO_BASELINE_COUNT,
diff $DIFF > tolerance $MACHO_TOLERANCE). A new wheel added or moved a
binary. Re-run Phase 2 spike to confirm signing is still safe, then
bump MACHO_BASELINE_COUNT in this script. See the docs/sidecar-bundle-build.md
'Bump MACHO_BASELINE_COUNT' section.

Full Mach-O list (relative to \$STAGE) for forensic diff:
EOF
    sed "s#$STAGE/##" "$MACHOS_LIST" | sort >&2
    exit 2
fi

if [ "$SKIP_CODESIGN" = "1" ]; then
    echo "==> SKIPPING codesign sweep (--skip-codesign)"
else
    echo "==> codesigning $MACHO_COUNT Mach-Os with identity '$DEVELOPER_ID'"
    while IFS= read -r f; do
        codesign --force --options runtime --timestamp \
            --entitlements "$ENTITLEMENTS" \
            --sign "$DEVELOPER_ID" "$f" \
            > /dev/null 2>&1 || {
                echo "ERR: codesign failed on $f" >&2
                exit 1
            }
        if [ "$DEVELOPER_ID" = "-" ]; then
            "$REPO_ROOT/scripts/verify-sidecar-signature.sh" "$f"
        else
            "$REPO_ROOT/scripts/verify-sidecar-signature.sh" "$f" --official
        fi
    done < "$MACHOS_LIST"
    automation_events=$(codesign -d --entitlements :- \
        "$STAGE/python/bin/python3.12" 2>/dev/null \
        | plutil -extract 'com\.apple\.security\.automation\.apple-events' raw -o - - 2>/dev/null || true)
    if [ "$automation_events" != "true" ]; then
        echo "ERR: sealed sidecar Python lacks com.apple.security.automation.apple-events=true" >&2
        exit 1
    fi
fi

# ----- step 6: smoke test (codex r1 B1: BEFORE packaging) --------------
#
# Order matters: smoke must run BEFORE we package the tarball so a smoke
# failure prevents the Upload artifact / Release upload steps from ever
# seeing a bundle. Running smoke after packaging would still block the
# release (set -e halts the workflow), but you'd waste minutes of CI
# producing an artifact you immediately throw away.

if [ "$SKIP_VERIFY" = "1" ]; then
    echo "==> SKIPPING smoke (--skip-verify)"
else
    echo "==> smoke test (env-stripped, no system Python)"
    # codex r2 N1: use a throwaway HOME for the smoke so the JIT cache
    # mlx writes (under HOME/Library/Caches/mlx) doesn't pollute the
    # caller's real cache during interactive runs. CI has $HOME set;
    # local devs running this script repeatedly should not see their
    # personal mlx cache grow by a few KB each call.
    SMOKE_HOME="$(mktemp -d -t rapid-sidecar-smoke.XXXXXX)"
    trap 'rm -rf "$MACHOS_LIST" "$SMOKE_HOME"' EXIT INT TERM

    SMOKE_OUT="$(env -i "${TELEMETRY_OFF_ENV[@]}" HOME="$SMOKE_HOME" PATH=/usr/bin:/bin \
        "$STAGE/bin/rapid-mlx" --version 2>&1)" || {
        echo "ERR: bundle --version failed:" >&2
        echo "$SMOKE_OUT" >&2
        exit 3
    }
    echo "    $SMOKE_OUT"

    # Two-stage mlx smoke. First the import-only check (works in
    # virtualized macos-15 runners that don't expose a Metal GPU);
    # then the Metal JIT eval which we make best-effort because GHA
    # macOS runners are virtualized and may lack working Metal.
    #
    # NOTE: must mirror sidecar-shim.sh env vars (PYTHONHOME +
    # PYTHONPATH + PYTHONNOUSERSITE) — without them the bundled
    # python3.12 can't find `mlx` in site-packages because the install
    # used `pip --target site-packages/` which isn't on the default
    # interpreter path.
    IMPORT_OUT="$(env -i "${TELEMETRY_OFF_ENV[@]}" HOME="$SMOKE_HOME" PATH=/usr/bin:/bin \
        PYTHONHOME="$STAGE/python" \
        PYTHONPATH="$STAGE/site-packages" \
        PYTHONNOUSERSITE=1 \
        "$STAGE/python/bin/python3.12" -s -c \
        'import mlx.core as mx; print("mlx", mx.__version__)' 2>&1)" || {
        echo "ERR: bundled mlx import failed (this is a hard bundling bug):" >&2
        echo "$IMPORT_OUT" >&2
        exit 3
    }
    echo "    mlx import: $IMPORT_OUT"

    CUA_IMPORT_OUT="$(env -i "${TELEMETRY_OFF_ENV[@]}" HOME="$SMOKE_HOME" PATH=/usr/bin:/bin \
        PYTHONHOME="$STAGE/python" \
        PYTHONPATH="$STAGE/site-packages" \
        PYTHONNOUSERSITE=1 \
        "$STAGE/python/bin/python3.12" -s -c \
        'import ApplicationServices, Quartz; print("macOS Computer Use frameworks: OK")' 2>&1)" || {
        echo "ERR: bundled macOS Computer Use framework import failed:" >&2
        echo "$CUA_IMPORT_OUT" >&2
        exit 3
    }
    echo "    $CUA_IMPORT_OUT"

    # Vision + image runtime smoke. The bundle carries the complete base
    # runtimes (step 2.5, PyTorch and OpenCV excluded): import every
    # architecture family Desktop exposes and the mflux loaders, so a trim or
    # source-drop regression (steps 3-3.6) fails the build instead of the
    # user's first multimodal or image-generation start.
    VLM_OUT="$(env -i "${TELEMETRY_OFF_ENV[@]}" HOME="$SMOKE_HOME" PATH=/usr/bin:/bin \
        PYTHONHOME="$STAGE/python" \
        PYTHONPATH="$STAGE/site-packages" \
        PYTHONNOUSERSITE=1 \
        "$STAGE/python/bin/python3.12" -s -c \
        'import importlib.metadata
import importlib.util
import mlx_vlm
import sentencepiece
from mlx_vlm.models import (
    diffusion_gemma, gemma3, gemma3n, gemma4, gemma4_unified,
    qwen3_5, qwen3_5_moe, qwen3_vl, qwen3_vl_moe,
)
from rapid_mlx.image.minimax_h3_image import MiniMaxH3Image
from rapid_mlx.image.hidream_runtime import HiDreamO1
from rapid_mlx.image.sd35_runtime import SD35Large
from rapid_mlx.image.sdxl_runtime import SDXL
assert importlib.util.find_spec("torch") is None, "PyTorch must stay out of the DMG (size)"
assert importlib.util.find_spec("matplotlib") is None, "matplotlib must stay out of the DMG (size)"
for unused in ("hf_transfer", "setuptools", "pyparsing", "dateutil", "six", "scipy", "fontTools", "cryptography",
               "tzdata", "sounddevice"):
    assert importlib.util.find_spec(unused) is None, unused + " must stay out of the DMG (unused)"
# The bundle reads CFF font encodings without fontTools: code 65 is glyph "B".
from pypdf._cmap import _derive_character_map_from_cff_type1_font_file as cff_map
cff_font = bytes.fromhex(
    "010004010001010102460001010107a40fa710aa1100000000"
    "0000230001410002010102030e0e"
)
import wcwidth
import zoneinfo
assert wcwidth.wcswidth("a中") == 3
assert zoneinfo.ZoneInfo("America/Los_Angeles").key
assert cff_map(cff_font, {}, []) == ({"A": "B"}, [65])
# It decrypts PDFs with the ciphers built into macOS.
import io
import jwt
import pypdf
assert pypdf._crypt_providers.crypt_provider[0] == "CommonCrypto"
pdf = pypdf.PdfWriter()
pdf.add_blank_page(9, 9)
pdf.encrypt(user_password="", owner_password="owner", algorithm="AES-256")
pdf_file = io.BytesIO()
pdf.write(pdf_file)
assert len(pypdf.PdfReader(pdf_file).pages) == 1
import transformers
transformers.AutoImageProcessor.from_pretrained
for family in ("Gemma3", "SmolVLM", "Idefics2", "Idefics3"):
    getattr(transformers, family + "ImageProcessorPil")()
assert importlib.util.find_spec("cv2") is None, "OpenCV must stay out of the DMG (GPL FFmpeg)"
importlib.import_module("mflux.models.common.weights.loading.weight_loader")
importlib.import_module("mflux.models.qwen.variants.txt2img.qwen_image")
importlib.import_module("mflux.models.qwen21.variants.txt2img.qwen_image_21")
importlib.import_module("rapid_mlx.image.bonsai_runtime")
from rapid_mlx.runtime.image_lane import image_runtime_issue
assert image_runtime_issue("flux2-klein-4b") is None
print("mlx_vlm", mlx_vlm.__version__, "mflux", importlib.metadata.version("mflux"), "desktop vision/image runtimes OK (no PyTorch, no OpenCV)")' 2>&1)" || {
        echo "ERR: bundled vision/image runtime smoke failed:" >&2
        echo "$VLM_OUT" >&2
        exit 3
    }
    echo "    vision/image runtimes: $VLM_OUT"

    # Audio surface smoke. Import both engine lanes and the Qwen3 preset-voice
    # implementation without loading model weights. A base-only sidecar can
    # register the routes but exits when an audio alias boots; checking the
    # actual loader modules here prevents the desktop from shipping controls
    # that can never complete a request.
    AUDIO_OUT="$(env -i "${TELEMETRY_OFF_ENV[@]}" HOME="$SMOKE_HOME" PATH=/usr/bin:/bin \
        PYTHONHOME="$STAGE/python" \
        PYTHONPATH="$STAGE/site-packages" \
        PYTHONNOUSERSITE=1 \
        "$STAGE/python/bin/python3.12" -s -c \
        'from importlib.metadata import version; import numpy as np; import mlx_audio; from mlx_audio.stt.utils import load_model as load_stt_model; from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor; from mlx_audio.tts.generate import load_model as load_tts_model; from mlx_audio.tts.models.qwen3_tts import Model as Qwen3TTSModel; from mlx_audio.resample import resample_audio_array; assert resample_audio_array(np.zeros(441, dtype=np.float32), 44100, 16000).shape == (160,); import mlx_vlm.models.phi4mm.processing_phi4mm; import soundfile; from rapid_mlx.audio.tts import AudioOutput, TTSEngine; payload = TTSEngine.__new__(TTSEngine).to_bytes(AudioOutput(audio=np.zeros(8, dtype=np.float32), sample_rate=24000, duration=8/24000), format="wav"); assert payload.startswith(b"RIFF"); print("mlx_audio", version("mlx-audio"))' 2>&1)" || {
        echo "ERR: bundled audio runtime import failed — desktop Audio would be unusable:" >&2
        echo "$AUDIO_OUT" >&2
        exit 3
    }
    echo "    audio import: $AUDIO_OUT"

    for MEDIA_TOOL in ffmpeg ffprobe; do
        if [ ! -x "$STAGE/bin/$MEDIA_TOOL" ] || [ ! -L "$STAGE/media-bin/$MEDIA_TOOL" ] \
            || [ ! -x "$STAGE/media-bin/$MEDIA_TOOL" ]; then
            echo "ERR: missing bundled $MEDIA_TOOL or media-bin symlink" >&2
            exit 3
        fi
    done
    VIDEO_OUT="$(env -i "${TELEMETRY_OFF_ENV[@]}" HOME="$SMOKE_HOME" PATH="$STAGE/media-bin:/usr/bin:/bin" \
        PYTHONHOME="$STAGE/python" \
        PYTHONPATH="$STAGE/site-packages" \
        PYTHONNOUSERSITE=1 \
        FFMPEG_BINARY="$STAGE/bin/ffmpeg" \
        "$STAGE/python/bin/python3.12" -s -c \
        'import importlib.metadata
import importlib.util
import inspect
import tempfile
from pathlib import Path
import numpy as np
import mlx_video
import mlx_video.generate_wan as wan_generator
from mlx_video import generate_video_with_audio
from mlx_video.generate_wan import generate_video
from mlx_video.models.wan.config import WanModelConfig
from ltx_pipelines_mlx.cli import main as ltx25_main
from videox_fun_mlx.models.cogvideox_transformer3d import CogVideoXTransformer3DModel
from videox_fun_mlx.models.cogvideox_vae import AutoencoderKLCogVideoX
from videox_fun_mlx.models.t5_encoder import T5Encoder
from videox_fun_mlx.models.tokenizer import T5Tokenizer
from videox_fun_mlx.pipeline.pipeline_cogvideox_fun_inpaint import CogVideoXFunInpaintPipeline
from videox_fun_mlx.pipeline.scheduler import DDIMScheduler
from rapid_mlx.runtime.video_lane import VideoEngine
from rapid_mlx.video.encoding import encode_rgb_video
from mlx_vlm.generate import (
    VideoGenerationRequest,
    generate_video as generate_h3_video,
    load_video_generation_model,
)
from mlx_vlm.generate.video_generation import VideoReference
from mlx_vlm.models.minimax_h3 import processing as h3_processing
from mlx_vlm.models.minimax_h3.references import MiniMaxH3PreparedReference, validate_references
from mlx_vlm.models.minimax_h3.weights import load_transformer
from rapid_mlx.video.minimax_h3 import MiniMaxH3VideoEngine
from rapid_mlx.video.pika_h3_flex import PikaH3FlexVideoEngine
from safetensors import safe_open
from huggingface_hub import try_to_load_from_cache
import imageio_ffmpeg
from rapid_mlx.runtime.video_lane import registered_wan_runtime_issue
assert registered_wan_runtime_issue("wan2.2-ti2v-5b-q8") is None
from ltx_core_mlx._vendored import COMMIT as ltx_core_commit, VERSION as ltx_core_version
from ltx_pipelines_mlx._vendored import COMMIT as ltx_pipelines_commit, VERSION as ltx_pipelines_version
assert ltx_core_commit == "57952288076766abe27dda3a774b2c24f7346977"
assert ltx_pipelines_commit == "57952288076766abe27dda3a774b2c24f7346977"
assert ltx_core_version == "0.14.15"
assert ltx_pipelines_version == "0.14.15"
from rapid_mlx.video.ltx25 import embedded_ltx25_interpreter
assert embedded_ltx25_interpreter() is not None, "LTX-2.5 provenance rejected"
assert {"model_dir", "prompt"} <= set(inspect.signature(generate_video).parameters)
assert {"load_wan_model", "load_t5_encoder", "load_vae_decoder"} <= set(generate_video.__globals__)
wan21 = WanModelConfig.wan21_t2v_1_3b()
assert (wan21.dim, wan21.ffn_dim, wan21.num_heads, wan21.num_layers) == (1536, 8960, 12, 30)
with tempfile.TemporaryDirectory() as directory:
    output = Path(directory) / "smoke.mp4"
    encode_rgb_video(np.zeros((2, 32, 16, 3), dtype=np.uint8), output, 2)
    VideoEngine._crop_generated_output(
        output_path=output,
        width=16,
        height=32,
        output_width=16,
        output_height=16,
        family="smoke",
    )
    assert output.stat().st_size > 0
    # H3 outputs synchronized 32 kHz audio. Exercise AAC conversion and MP4
    # audio remuxing with the same bounded encoder shipped in the signed bundle.
    audio_output = Path(directory) / "smoke-audio.mp4"
    encode_rgb_video(
        np.zeros((2, 32, 16, 3), dtype=np.uint8), audio_output, 2,
        audio=np.zeros((2, 32000), dtype=np.float32), sampling_rate=32000,
    )
    assert audio_output.stat().st_size > 0
    # Reference I/O must work with only the bundled tools on PATH.
    import json
    import shutil
    import subprocess
    import wave
    from rapid_mlx.video.reference_media import decode_video_with_ffmpeg, install_reference_decoders
    from rapid_mlx.routes.video import _reference_decoder_kinds
    assert Path(shutil.which("ffmpeg")).parent.name == "media-bin"
    assert Path(shutil.which("ffprobe")).parent.name == "media-bin"
    reference_video = Path(directory) / "reference.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "64x48", "-r", "8", "-i", "pipe:0",
        "-c:v", "h264_videotoolbox", str(reference_video),
    ], input=np.zeros((16, 48, 64, 3), dtype=np.uint8).tobytes(), check=True, timeout=60)
    def streams(path):
        result = subprocess.run([
            "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path),
        ], capture_output=True, text=True, check=True, timeout=30)
        return json.loads(result.stdout)["streams"]
    assert streams(reference_video)[0]["codec_type"] == "video"
    install_reference_decoders()
    decoded, fps = decode_video_with_ffmpeg(reference_video)
    assert decoded.shape == (16, 48, 64, 3), decoded.shape
    assert fps == 8, fps
    wav = Path(directory) / "reference.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(32000)
        handle.writeframes(np.zeros(32000, dtype="<i2").tobytes())
    m4a = Path(directory) / "reference.m4a"
    subprocess.run(["/usr/bin/afconvert", "-f", "m4af", "-d", "aac", str(wav), str(m4a)],
                   check=True, timeout=60)
    for reference in (wav, m4a):
        assert streams(reference)[0]["codec_type"] == "audio"
        audio, rate = h3_processing.decode_audio(reference)
        assert audio.size > 0 and rate == 32000, (reference, audio.shape, rate)
    assert any(s["codec_type"] == "audio" for s in streams(audio_output))
    soundtrack, rate = h3_processing.decode_video_soundtrack(audio_output)
    assert soundtrack.size > 0 and rate == 32000
    assert _reference_decoder_kinds() == {"video", "audio"}
    # A nonempty file is not proof of audio: walk the MP4 boxes and require
    # both a video and a sound track. ``-shortest`` trims audio to the last
    # frame timestamp (0.5 s for this 2-frame, 2 fps clip) plus AAC framing.
    import struct
    def mp4_tracks(data):
        def boxes(start, end):
            while start + 8 <= end:
                size, kind = struct.unpack(">I4s", data[start:start + 8])
                header = 8
                if size == 1:
                    size, header = struct.unpack(">Q", data[start + 8:start + 16])[0], 16
                elif size == 0:
                    size = end - start
                if size < header:
                    return
                yield kind, start + header, start + size
                start += size
        tracks = {}
        for kind, body, end in boxes(0, len(data)):
            if kind != b"moov":
                continue
            for trak, tbody, tend in boxes(body, end):
                if trak != b"trak":
                    continue
                for mdia, mbody, mend in boxes(tbody, tend):
                    if mdia != b"mdia":
                        continue
                    handler, seconds = None, None
                    for child, cbody, _ in boxes(mbody, mend):
                        if child == b"hdlr":
                            handler = data[cbody + 8:cbody + 12]
                        elif child == b"mdhd":
                            if data[cbody] == 1:
                                scale, length = struct.unpack(">IQ", data[cbody + 20:cbody + 32])
                            else:
                                scale, length = struct.unpack(">II", data[cbody + 12:cbody + 20])
                            seconds = length / scale if scale else None
                    tracks[handler] = seconds
        return tracks
    tracks = mp4_tracks(audio_output.read_bytes())
    assert {b"vide", b"soun"} <= set(tracks), f"audio smoke tracks: {tracks}"
    assert (tracks[b"soun"] or 0) >= 0.45, f"audio smoke duration: {tracks}"
    assert b"soun" not in mp4_tracks(output.read_bytes()), "silent smoke gained audio"
print("video runtimes including H3 + VideoToolbox encode/crop + AAC audio OK")' 2>&1)" || {
        echo "ERR: bundled video runtime or encoder smoke failed:" >&2
        echo "$VIDEO_OUT" >&2
        exit 3
    }
    echo "    video runtime: $VIDEO_OUT"

    # codex r3 B1: capture inside an `if` instead of separate
    # `X=$(...); RC=$?` lines — under `set -e`, a command-substitution
    # assignment that exits non-zero aborts the script BEFORE the
    # `$?` capture runs, making the soft-skip branch below dead code.
    # `if X="$(...)" ; then` lets `set -e` see the explicit guard and
    # falls through normally on both success and failure.
    METAL_RC=0
    if METAL_OUT="$(env -i "${TELEMETRY_OFF_ENV[@]}" HOME="$SMOKE_HOME" PATH=/usr/bin:/bin \
        PYTHONHOME="$STAGE/python" \
        PYTHONPATH="$STAGE/site-packages" \
        PYTHONNOUSERSITE=1 \
        "$STAGE/python/bin/python3.12" -s -c \
        'import mlx.core as mx; mx.eval(mx.zeros((4,4))); print("ok")' 2>&1)"; then
        METAL_RC=0
    else
        METAL_RC=$?
    fi
    if [ "$METAL_RC" -eq 0 ]; then
        echo "    mlx Metal JIT: OK"
    elif [ -n "${CI:-}" ]; then
        # Best-effort on CI. GitHub-hosted macos-15 runners are
        # virtualized and the Metal device may not be exposed; we
        # don't want to fail the build for a runner-environment
        # constraint. Real Metal exercise happens in rapid-desktop's
        # post-notary smoke (Phase 5).
        echo "    mlx Metal JIT: SKIPPED on CI (rc=$METAL_RC) — $METAL_OUT" >&2
    else
        echo "ERR: bundled mlx Metal JIT failed (local run, this is a real regression):" >&2
        echo "$METAL_OUT" >&2
        exit 3
    fi
fi

# Release-candidate builds can opt into a real chat-photo request against a
# cached checkpoint. Once configured, this gate is fail-closed: a missing
# model/image, failed server start, non-200 response, or implausible description
# aborts the build. Hosted package builders do not download multi-GB model
# weights, so the release operator supplies the immutable local snapshot.
if [[ -n "${SIDECAR_VISION_SMOKE_MODEL:-}" ]]; then
    SIDECAR_VISION_SMOKE_IMAGE="${SIDECAR_VISION_SMOKE_IMAGE:-$REPO_ROOT/Sources/Rapid/Resources/cheetah.png}"
    SIDECAR_VISION_SMOKE_NEGATIVE_IMAGE="${SIDECAR_VISION_SMOKE_NEGATIVE_IMAGE:-$REPO_ROOT/Sources/Rapid/Resources/Assets.xcassets/RapidLogo.imageset/RapidLogo.png}"
    SIDECAR_VISION_SMOKE_ARGS=(
        --sidecar-root "$STAGE"
        --model "$SIDECAR_VISION_SMOKE_MODEL"
        --image "$SIDECAR_VISION_SMOKE_IMAGE"
        --negative-image "$SIDECAR_VISION_SMOKE_NEGATIVE_IMAGE"
    )
    if [[ -n "${SIDECAR_VISION_SMOKE_REVISION:-}" ]]; then
        SIDECAR_VISION_SMOKE_ARGS+=(--revision "$SIDECAR_VISION_SMOKE_REVISION")
    fi
    PYTHONPATH="$STAGE/site-packages" PYTHONNOUSERSITE=1 \
        "$STAGE/python/bin/python3.12" \
        "$REPO_ROOT/scripts/smoke-sidecar-vision.py" \
        "${SIDECAR_VISION_SMOKE_ARGS[@]}"
else
    echo "==> real chat-photo smoke: not configured (set SIDECAR_VISION_SMOKE_MODEL for release candidates)"
fi

# Image generation is a separate runtime and route from chat-photo vision.
# Importing mflux above cannot prove that its reduced dependency set can load
# the component-layout checkpoint or return a real PNG. Release candidates run
# this after the vision process has exited, keeping Metal model loads serialized.
if [[ -n "${SIDECAR_IMAGE_SMOKE_MODEL:-}" ]]; then
    SIDECAR_IMAGE_SMOKE_ARGS=(
        --sidecar-root "$STAGE"
        --model "$SIDECAR_IMAGE_SMOKE_MODEL"
    )
    if [[ -n "${SIDECAR_IMAGE_SMOKE_REVISION:-}" ]]; then
        SIDECAR_IMAGE_SMOKE_ARGS+=(--revision "$SIDECAR_IMAGE_SMOKE_REVISION")
    fi
    PYTHONPATH="$STAGE/site-packages" PYTHONNOUSERSITE=1 \
        "$STAGE/python/bin/python3.12" \
        "$REPO_ROOT/scripts/smoke-sidecar-image.py" \
        "${SIDECAR_IMAGE_SMOKE_ARGS[@]}"
else
    echo "==> real image-generation smoke: not configured (set SIDECAR_IMAGE_SMOKE_MODEL for release candidates)"
fi

# ----- step 6b: stamp provenance ----------------------------------------
#
# A packaged runtime states how it was built instead of inferring it by
# probing a Git checkout that may not be there. That probe used to run only
# once a benchmark had finished measuring, so a Mac without usable `git` threw
# away several minutes of work with "could not resolve the Rapid-MLX source
# revision". The stamp removes the probe from the packaged path entirely.
#
# It records WHICH KIND of build this is, not merely that it was packaged.
# Stamping everything "release" meant a developer's branch build published its
# benchmarks as an official release with the commit that produced them
# dropped, so numbers were attributed to a build nobody could identify. So: a
# release must say so explicitly (RAPID_MLX_OFFICIAL_RELEASE=1, which the
# release pipeline sets); everything else is a source build and must carry the
# commit it was built from.
STAMP="$STAGE/site-packages/rapid_mlx/_build_stamp.json"
OFFICIAL_RELEASE="${RAPID_MLX_OFFICIAL_RELEASE:-0}"
# Validated here, not just by the writer: this script branches on the value a
# few lines down, so an unrecognised one would announce "source", build, and
# only then be refused. Same rule, stated once, at the point of entry.
if [[ "$OFFICIAL_RELEASE" != "0" && "$OFFICIAL_RELEASE" != "1" ]]; then
    echo "ERR: RAPID_MLX_OFFICIAL_RELEASE must be exactly 0 or 1, got" >&2
    echo "     '$OFFICIAL_RELEASE'. Refusing to guess what was meant." >&2
    exit 1
fi
SIDECAR_REVISION="$(git -C "$RAPID_MLX_SOURCE" rev-parse HEAD 2>/dev/null || true)"
# `git diff --quiet HEAD` sees tracked modifications and nothing else. An
# untracked `rapid_mlx/whatever.py` is copied into site-packages by the install
# step and runs in the packaged app, so a build containing one is NOT the
# named commit. `status --porcelain` reports tracked edits, staged changes,
# deletions and untracked files alike; `--untracked-files=normal` keeps
# ignored build output (build/, .venv) out of it.
# A nonempty revision that is not a real sha means `git rev-parse` answered
# with something unexpected, and every later decision — cleanliness, the stamp,
# what the benchmark record claims — rests on it. Rejected here so the failure
# names the cause; `write-sidecar-stamp.py` enforces the same rule as the
# authoritative boundary for any other caller.
if [[ -n "$SIDECAR_REVISION" ]] \
    && ! printf %s "$SIDECAR_REVISION" | grep -Eq '^[0-9a-f]{40}$'; then
    echo "ERR: git rev-parse HEAD in $RAPID_MLX_SOURCE returned" >&2
    echo "     '$SIDECAR_REVISION', which is not a 40-character lowercase" >&2
    echo "     commit sha. Refusing to stamp a build on an unusable revision." >&2
    exit 1
fi

SIDECAR_DIRTY=0
SIDECAR_STATUS=""
if [[ -n "$SIDECAR_REVISION" ]]; then
    # `|| true` here was a fail-open: a git that errored produced empty output,
    # which is indistinguishable from a clean tree, so an unverifiable checkout
    # was stamped clean and could ship as an official release. Capture the exit
    # status and treat a failure as "cleanliness unknown", never as "clean".
    set +e
    SIDECAR_STATUS="$(
        git -C "$RAPID_MLX_SOURCE" status --porcelain --untracked-files=normal 2>&1
    )"
    SIDECAR_STATUS_RC=$?
    set -e
    if [[ "$SIDECAR_STATUS_RC" -ne 0 ]]; then
        echo "ERR: could not determine whether $RAPID_MLX_SOURCE is clean." >&2
        echo "     \`git status --porcelain\` exited $SIDECAR_STATUS_RC:" >&2
        echo "$SIDECAR_STATUS" | head -10 | sed 's/^/       /' >&2
        echo "     Refusing to stamp a build whose source state is unknown." >&2
        exit 1
    fi
    if [[ -n "$SIDECAR_STATUS" ]]; then
        SIDECAR_DIRTY=1
    fi
fi
echo "==> stamping build provenance -> $STAMP"
if [[ "$OFFICIAL_RELEASE" == "1" ]]; then
    echo "    distribution: release (RAPID_MLX_OFFICIAL_RELEASE=1)"
    # A release stamp carries no revision, so it says nothing about the tree it
    # was built from — which means a modified tree would ship as an official
    # release with no trace. Being at the expected candidate SHA is not enough:
    # the SHA names a commit, not the working tree that was compiled.
    if [[ "$SIDECAR_DIRTY" == "1" ]]; then
        echo "ERR: refusing to build an OFFICIAL RELEASE from a modified" >&2
        echo "     working tree. The release stamp cannot describe a tree" >&2
        echo "     that is not a commit, so these bytes would ship as an" >&2
        echo "     official build of code that was never committed." >&2
        echo "     Uncommitted changes in $RAPID_MLX_SOURCE:" >&2
        echo "$SIDECAR_STATUS" | head -20 | sed 's/^/       /' >&2
        echo "     Commit or stash them, or drop RAPID_MLX_OFFICIAL_RELEASE." >&2
        exit 1
    fi
    if [[ -z "$SIDECAR_REVISION" ]]; then
        echo "ERR: refusing to build an OFFICIAL RELEASE outside a Git" >&2
        echo "     checkout: there is no commit to verify the tree against." >&2
        exit 1
    fi
else
    echo "    distribution: source (set RAPID_MLX_OFFICIAL_RELEASE=1 for a release)"
    if [[ -z "$SIDECAR_REVISION" ]]; then
        echo "ERR: cannot stamp a source build: no Git revision for" >&2
        echo "     $RAPID_MLX_SOURCE" >&2
        echo "     A packaged source build must name the commit it was built" >&2
        echo "     from, or its benchmark records cannot be attributed." >&2
        echo "     Build from a checkout, or set RAPID_MLX_OFFICIAL_RELEASE=1." >&2
        exit 1
    fi
    if [[ "$SIDECAR_DIRTY" == "1" ]]; then
        # Recorded, not blocked: a dirty tree is the normal state while
        # iterating, and refusing to build would stop development. The build
        # runs and benchmarks save; only *publishing* is refused, because the
        # wire contract has no way to name a tree that is not a commit.
        echo "    WARNING: working tree differs from HEAD. Benchmarks from this" >&2
        echo "             build can be run and saved, but NOT published." >&2
        echo "$SIDECAR_STATUS" | head -5 | sed 's/^/             /' >&2
    fi
fi
PYTHONNOUSERSITE=1 python3 "$REPO_ROOT/scripts/write-sidecar-stamp.py" \
    "$STAMP" "$OFFICIAL_RELEASE" "$SIDECAR_REVISION" "$SIDECAR_DIRTY"

# --- telemetry release stamp (begin) ---
# Telemetry v2 transmits only when the installed package contains the release
# stamp AND build_gate can prove that the running code is a non-editable,
# non-source install. Write only into the fresh sidecar stage: the checkout
# must never be stamped. Derive the channel from the distribution actually
# bundled above (including rc versions), not from the Desktop tag prefix.
TELEMETRY_STAMP="$STAGE/site-packages/rapid_mlx/telemetry/_release_stamp.json"
if [[ "$OFFICIAL_RELEASE" == "1" ]]; then
    SIDECAR_ENGINE_VERSION="$(
        PYTHONPATH="$STAGE/site-packages" PYTHONNOUSERSITE=1 \
            "$STAGE/python/bin/python3.12" -c \
            'from importlib.metadata import version; print(version("rapid-mlx"))'
    )"
    echo "==> stamping telemetry release v$SIDECAR_ENGINE_VERSION -> $TELEMETRY_STAMP"
    # No --force by design: a wheel carrying a different stamp must fail an
    # official build instead of silently replacing its provenance.
    PYTHONNOUSERSITE=1 python3 "$ENGINE_ROOT/scripts/write_release_stamp.py" \
        --version "$SIDECAR_ENGINE_VERSION" \
        --dest "$TELEMETRY_STAMP"
else
    # A source tree normally has no stamp, but removing one here also keeps a
    # non-official build silent if RAPID_MLX_WHEEL points at stamped bytes.
    rm -f "$TELEMETRY_STAMP"
fi
# --- telemetry release stamp (end) ---

# Run the gate through the exact interpreter and package tree that ship. This
# also proves that pip's non-editable local-directory install is accepted by
# the PEP 610/source-tree checks. Keep the inverse assertion in every cheap
# dev/smoke build so a stray inherited stamp cannot enable transmission.
PYTHONPATH="$STAGE/site-packages" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    "$STAGE/python/bin/python3.12" - "$OFFICIAL_RELEASE" <<'PY'
import sys

from rapid_mlx.telemetry.build_gate import official_build

official = sys.argv[1] == "1"
result = official_build()
if (result is not None) != official:
    raise SystemExit(
        "telemetry release gate mismatch: "
        f"official_release={official}, official_build()={result!r}"
    )
print(f"telemetry release gate verified: official_build()={result!r}")
PY
# Recompile so the stamped package is consistent with the .pyc set shipped
# alongside it.
PYTHONNOUSERSITE=1 "$STAGE/python/bin/python3.12" -m compileall -q \
    "$STAGE/site-packages/rapid_mlx" >/dev/null 2>&1 || true

# ----- step 7: package --------------------------------------------------

TARBALL="${OUT_DIR}/rapid-mlx-sidecar.tar.gz"
echo "==> packaging $TARBALL"
( cd "$OUT_DIR" && tar -czf "$TARBALL" rapid-mlx )
shasum -a 256 "$TARBALL" | awk '{print $1}' > "${OUT_DIR}/rapid-mlx-sidecar.sha256"

RAW_SIZE="$(du -sh "$STAGE" | cut -f1)"
TAR_SIZE="$(du -sh "$TARBALL" | cut -f1)"
echo "==> raw bundle:    $RAW_SIZE"
echo "==> tarball:       $TAR_SIZE  ($TARBALL)"
echo "==> sha256:        $(cat "${OUT_DIR}/rapid-mlx-sidecar.sha256")"

echo "==> sidecar build complete"
