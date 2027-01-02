#!/usr/bin/env bash
# build.sh — produce a launchable "Rapid-MLX Desktop.app" from the SPM executable.
#
# Naming (see issue #164): the .app bundle on disk is
# ``Rapid-MLX Desktop.app`` for fresh installs. Existing 0.5.21 installs
# auto-update in place — the updater replaces the running bundle at its
# existing path, so a user with ``/Applications/Rapid.app``
# keeps that path forever (or until they manually re-install from the
# DMG). The display name everywhere (Dock, About, menus) reads
# "Rapid-MLX Desktop" via CFBundleDisplayName.
#
# SwiftUI executables built by `swift build` are bare Mach-O binaries; macOS
# needs them wrapped in a versioned bundle (Contents/MacOS + Info.plist +
# Resources) before LaunchServices will treat them as an app. We assemble
# that bundle manually and codesign it so Gatekeeper recognises a
# well-formed signature (the previous Tauri build hit the "damaged" trap
# whenever the seal was incomplete — see archive/tauri-v0.1).
#
# Signing is env-driven: ad-hoc by default (local dev, no Apple account
# needed), or a real Developer ID identity when CODESIGN_IDENTITY is set
# (CI release path — adds hardened runtime + secure timestamp, which
# Apple notarisation requires). See scripts/notarize.sh + the release
# GitHub Actions workflow.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/.build/release"
APP="$ROOT/build/Rapid-MLX Desktop.app"
CONTENTS="$APP/Contents"
CUA_HELPER="$CONTENTS/Helpers/Rapid Computer Use.app"
CUA_HELPER_EXECUTABLE="$CUA_HELPER/Contents/MacOS/RapidComputerUse"

CONFIG="${RAPID_BUILD_CONFIG:-release}"

assert_debug_map_removed() {
    # Consume all nm output so pipefail also catches nm errors, without SIGPIPE.
    if ! nm -a "$1" | awk '
        / T / { has_text = 1 }
        / - / { has_debug = 1 }
        END { exit (!has_text || has_debug) }
    '; then
        echo "ERR: $1 must retain text symbols and contain no STABS debug map" >&2
        exit 1
    fi
}

# A signed release spends roughly the same amount of time compiling Swift as it
# does assembling and signing the Python sidecar.  They share only read-only
# source inputs and write to disjoint staging directories, so the release action
# may overlap them on the same trusted runner.  Local/ad-hoc builds retain the
# serial path (and its sidecar cache) unless explicitly promoted to a signed
# build by the caller.
ENGINE_ROOT="${RAPID_MLX_ENGINE_ROOT:-$(cd "$ROOT/../.." && pwd)}"
SKIP_SIDECAR="${SKIP_SIDECAR:-0}"
# Full-app updates migrate legacy slim installs without trusting or deleting
# their writable runtime. A distributable app must carry its replacement engine.
if [[ "$SKIP_SIDECAR" == "1" && ( "${RAPID_MLX_OFFICIAL_RELEASE:-0}" == "1" || "${CODESIGN_IDENTITY:--}" != "-" ) ]]; then
    echo "ERR: signed releases require a bundled engine; SKIP_SIDECAR is for local development only." >&2
    exit 1
fi
SIDECAR_SCRIPT="${RAPID_SIDECAR_SCRIPT:-$ROOT/scripts/build-sidecar.sh}"
SIDECAR_STAGE="${RAPID_SIDECAR_STAGE:-$ROOT/build/sidecar-stage}"
SIDECAR_CACHE_STAMP="$SIDECAR_STAGE/.rapid-sidecar-cache-key"
PARALLEL_SIDECAR_BUILD="${PARALLEL_SIDECAR_BUILD:-0}"
SIDECAR_BUILD_PID=""
SIDECAR_BUILD_PGID=""
SIDECAR_BUILD_LOG=""
SIDECAR_BUILD_READY=""
SIDECAR_BUILD_STARTED=0
PARALLEL_SIDECAR_COMPLETE=0

# A build host is never a telemetry user. This reaches both serial and
# process-group sidecar builders and every staged-engine check they perform.
export RAPID_MLX_TELEMETRY=0 DO_NOT_TRACK=1

validate_sidecar_stage_for_rebuild() {
    local requested="$1"
    local canonical
    canonical="$(python3 - "$requested" <<'PY'
import os
import sys

print(os.path.realpath(sys.argv[1]))
PY
)"
    if [[ -z "$requested" || "$requested" != /* \
        || "$canonical" == "/" \
        || "$(basename "$canonical")" != "sidecar-stage" \
        || "$canonical" == "$ROOT" \
        || "$canonical" == "$ENGINE_ROOT" \
        || "$ROOT" == "$canonical"/* \
        || "$ENGINE_ROOT" == "$canonical"/* ]]; then
        echo "ERR: refusing unsafe sidecar staging path: ${requested:-<empty>}" >&2
        exit 1
    fi
    SIDECAR_STAGE="$canonical"
    SIDECAR_CACHE_STAMP="$SIDECAR_STAGE/.rapid-sidecar-cache-key"
}

terminate_parallel_sidecar_group() {
    local pgid="$1"
    [[ -n "$pgid" ]] || return 0
    kill -TERM -- "-$pgid" 2>/dev/null || true
    for _ in {1..40}; do
        kill -0 -- "-$pgid" 2>/dev/null || return 0
        sleep 0.05
    done
    echo "warning: sidecar process group $pgid ignored SIGTERM; sending SIGKILL" >&2
    kill -KILL -- "-$pgid" 2>/dev/null || true
}

cleanup_parallel_sidecar() {
    local status=$?
    if [[ -n "$SIDECAR_BUILD_PGID" ]]; then
        # The launcher creates a dedicated session whose id matches its pid.
        # Terminate the entire group so pip/build subprocesses cannot outlive
        # an early Swift/app failure on a persistent runner.
        terminate_parallel_sidecar_group "$SIDECAR_BUILD_PGID"
    fi
    if [[ -n "$SIDECAR_BUILD_PID" ]]; then
        wait "$SIDECAR_BUILD_PID" 2>/dev/null || true
        if [[ -f "$SIDECAR_BUILD_LOG" ]]; then
            echo "==> sidecar build log (app build exited before join)"
            cat "$SIDECAR_BUILD_LOG"
            rm -f "$SIDECAR_BUILD_LOG"
        fi
    fi
    [[ -z "$SIDECAR_BUILD_READY" ]] || rm -f "$SIDECAR_BUILD_READY"
    return "$status"
}
trap cleanup_parallel_sidecar EXIT

join_parallel_sidecar() {
    [[ -n "$SIDECAR_BUILD_PID" ]] || return 0
    echo "==> waiting for parallel rapid-mlx sidecar"
    SIDECAR_JOIN_STARTED=$SECONDS
    if wait "$SIDECAR_BUILD_PID"; then
        SIDECAR_BUILD_STATUS=0
    else
        SIDECAR_BUILD_STATUS=$?
    fi
    SIDECAR_BUILD_SECONDS=$((SECONDS - SIDECAR_BUILD_STARTED))
    SIDECAR_JOIN_SECONDS=$((SECONDS - SIDECAR_JOIN_STARTED))
    rm -f "$SIDECAR_BUILD_READY"
    SIDECAR_BUILD_READY=""
    cat "$SIDECAR_BUILD_LOG"
    rm -f "$SIDECAR_BUILD_LOG"
    if [[ "$SIDECAR_BUILD_STATUS" -ne 0 ]]; then
        terminate_parallel_sidecar_group "$SIDECAR_BUILD_PGID"
        SIDECAR_BUILD_PID=""
        SIDECAR_BUILD_PGID=""
        echo "ERR: parallel rapid-mlx sidecar build failed ($SIDECAR_BUILD_STATUS)" >&2
        exit "$SIDECAR_BUILD_STATUS"
    fi
    if kill -0 -- "-$SIDECAR_BUILD_PGID" 2>/dev/null; then
        terminate_parallel_sidecar_group "$SIDECAR_BUILD_PGID"
        SIDECAR_BUILD_PID=""
        SIDECAR_BUILD_PGID=""
        echo "ERR: parallel sidecar launcher exited with live descendants" >&2
        exit 1
    fi
    SIDECAR_BUILD_PID=""
    SIDECAR_BUILD_PGID=""
    PARALLEL_SIDECAR_COMPLETE=1
    echo "::notice::parallel build timing: Swift ${SWIFT_BUILD_SECONDS}s; sidecar ${SIDECAR_BUILD_SECONDS}s; join wait ${SIDECAR_JOIN_SECONDS}s"
}

if [[ "$PARALLEL_SIDECAR_BUILD" == "1" \
    && "$SKIP_SIDECAR" != "1" \
    && "${CODESIGN_IDENTITY:--}" != "-" ]]; then
    if [[ ! -f "$SIDECAR_SCRIPT" ]]; then
        echo "ERR: scripts/build-sidecar.sh missing: $SIDECAR_SCRIPT" >&2
        exit 1
    fi
    if [[ ! -d "$ENGINE_ROOT" || ! -f "$ENGINE_ROOT/pyproject.toml" ]]; then
        echo "ERR: rapid-mlx engine source missing: $ENGINE_ROOT" >&2
        exit 1
    fi
    mkdir -p "$ROOT/build" "${RUNNER_TEMP:-$ROOT/build}"
    SIDECAR_BUILD_LOG="${RUNNER_TEMP:-$ROOT/build}/rapid-sidecar-build-$$.log"
    SIDECAR_BUILD_READY="${RUNNER_TEMP:-$ROOT/build}/rapid-sidecar-ready-$$"
    rm -f "$SIDECAR_BUILD_READY"
    validate_sidecar_stage_for_rebuild "$SIDECAR_STAGE"
    rm -rf "$SIDECAR_STAGE"
    echo "==> starting signed sidecar build beside Swift compilation"
    RAPID_MLX_ENGINE_ROOT="$ENGINE_ROOT" RAPID_MLX_SOURCE="$ENGINE_ROOT" python3 -c \
        'import os, pathlib, sys; os.setsid(); pathlib.Path(sys.argv[1]).touch(); os.execvp(sys.argv[2], sys.argv[2:])' \
        "$SIDECAR_BUILD_READY" bash "$SIDECAR_SCRIPT" \
        --out "$SIDECAR_STAGE" \
        --developer-id "$CODESIGN_IDENTITY" \
        >"$SIDECAR_BUILD_LOG" 2>&1 &
    SIDECAR_BUILD_PID=$!
    SIDECAR_BUILD_STARTED=$SECONDS
    for _ in {1..500}; do
        [[ -f "$SIDECAR_BUILD_READY" ]] && break
        if ! kill -0 "$SIDECAR_BUILD_PID" 2>/dev/null; then
            if wait "$SIDECAR_BUILD_PID"; then
                SIDECAR_BUILD_STATUS=0
            else
                SIDECAR_BUILD_STATUS=$?
            fi
            SIDECAR_BUILD_PID=""
            cat "$SIDECAR_BUILD_LOG"
            rm -f "$SIDECAR_BUILD_LOG"
            echo "ERR: parallel sidecar launcher exited before process-group readiness ($SIDECAR_BUILD_STATUS)" >&2
            [[ "$SIDECAR_BUILD_STATUS" -ne 0 ]] || SIDECAR_BUILD_STATUS=1
            exit "$SIDECAR_BUILD_STATUS"
        fi
        sleep 0.01
    done
    if [[ ! -f "$SIDECAR_BUILD_READY" ]]; then
        kill -TERM -- "-$SIDECAR_BUILD_PID" 2>/dev/null \
            || kill "$SIDECAR_BUILD_PID" 2>/dev/null \
            || true
        wait "$SIDECAR_BUILD_PID" 2>/dev/null || true
        SIDECAR_BUILD_PID=""
        echo "ERR: parallel sidecar process group was not ready within 5 seconds" >&2
        exit 1
    fi
    SIDECAR_BUILD_PGID="$SIDECAR_BUILD_PID"
fi

cd "$ROOT"
echo "==> swift build -c $CONFIG"
SWIFT_BUILD_STARTED=$SECONDS
# Build exactly the package revisions in the committed Package.resolved; fail
# instead of fetching a newer one. To update: `swift package update`, commit.
swift build -c "$CONFIG" --force-resolved-versions
SWIFT_BUILD_SECONDS=$((SECONDS - SWIFT_BUILD_STARTED))
echo "==> Swift compilation completed in ${SWIFT_BUILD_SECONDS}s"
join_parallel_sidecar

echo "==> assembling Rapid-MLX Desktop.app"
rm -rf "$APP"
mkdir -p "$CONTENTS/MacOS" "$CONTENTS/Resources" "$CONTENTS/Frameworks"
cp "$ROOT/.build/$CONFIG/Rapid" "$CONTENTS/MacOS/Rapid"
cp "$ROOT/Resources/Info.plist" "$CONTENTS/Info.plist"

# Browser domain enforcement reads only the selected browser's trusted active
# tab API. Without the privacy purpose string macOS refuses the Apple Event
# before it can present the target-specific Automation consent prompt.
apple_events_usage=$(plutil -extract NSAppleEventsUsageDescription raw -o - \
    "$CONTENTS/Info.plist" 2>/dev/null || true)
if [[ -z "$apple_events_usage" ]]; then
    echo "ERR: Info.plist lacks NSAppleEventsUsageDescription; browser domain guards would be unusable" >&2
    exit 1
fi
cp "$ROOT/Resources/AppIcon.icns" "$CONTENTS/Resources/AppIcon.icns"

# Only the canonical public-release lane may enable the anonymous first-run
# funnel. This exact packaged Info.plist bit survives app launch; build-process
# environment variables do not. The helper also removes the bit for the normal
# local/ad-hoc path so copying a previously stamped plist can never authorize it.
bash "$ROOT/scripts/configure-desktop-funnel-build.sh" \
    "$CONTENTS/Info.plist" "${RAPID_MLX_OFFICIAL_RELEASE:-0}" \
    "${CODESIGN_IDENTITY:--}" "${APPLE_TEAM_ID:-}"

# Candidate builds keep the release/Sparkle version fields byte-for-byte
# identical to source. A separate, validated identity lets About and tester
# filenames expose the exact source without making CFBundleVersion non-numeric.
if [[ -n "${RAPID_CANDIDATE_IDENTITY:-}" ]]; then
    if [[ ! "$RAPID_CANDIDATE_IDENTITY" =~ ^candidate-[0-9a-f]{8}$ ]]; then
        echo "ERR: RAPID_CANDIDATE_IDENTITY must be candidate-<8 lowercase hex>" >&2
        exit 1
    fi
    plutil -insert RapidCandidateIdentity -string "$RAPID_CANDIDATE_IDENTITY" \
        "$CONTENTS/Info.plist"
fi

# SwiftPM links Sparkle dynamically but this app is assembled by hand rather
# than by Xcode, so its normal "Embed & Sign" phase does not run for us. Copy
# the complete framework (including symlinks and installer helpers), then add
# the conventional app-framework search path to the executable before any
# code signing seals it.
SPARKLE_FRAMEWORK_SRC="$ROOT/.build/$CONFIG/Sparkle.framework"
SPARKLE_FRAMEWORK_DST="$CONTENTS/Frameworks/Sparkle.framework"
if [[ ! -d "$SPARKLE_FRAMEWORK_SRC" ]]; then
    echo "ERR: SwiftPM Sparkle.framework missing: $SPARKLE_FRAMEWORK_SRC" >&2
    exit 1
fi
ditto "$SPARKLE_FRAMEWORK_SRC" "$SPARKLE_FRAMEWORK_DST"
if ! otool -l "$CONTENTS/MacOS/Rapid" | grep -Fq '@executable_path/../Frameworks'; then
    install_name_tool -add_rpath '@executable_path/../Frameworks' "$CONTENTS/MacOS/Rapid"
fi

# Remove only Rapid's debug map; keep its symbol table for crash-report symbolication.
# Never use -x. Set RAPID_KEEP_DEBUG_MAP=1 for local debugging.
if [[ "${RAPID_KEEP_DEBUG_MAP:-0}" != "1" ]]; then
    if ! strip -S "$CONTENTS/MacOS/Rapid"; then
        echo "ERR: failed to strip Rapid debug map" >&2
        exit 1
    fi
    assert_debug_map_removed "$CONTENTS/MacOS/Rapid"
fi

# The EdDSA public key is release configuration, injected from an Actions
# variable. A local build without it deliberately omits SUPublicEDKey and the
# app keeps using the legacy updater fallback. Fail closed on a malformed key
# instead of shipping a Sparkle client that can never validate an update.
if [[ -n "${SPARKLE_PUBLIC_ED_KEY:-}" ]]; then
    if ! printf '%s' "$SPARKLE_PUBLIC_ED_KEY" \
        | openssl base64 -d -A 2>/dev/null \
        | wc -c | tr -d ' ' | grep -qx '32'; then
        echo "ERR: SPARKLE_PUBLIC_ED_KEY must be base64 for a 32-byte Ed25519 public key" >&2
        exit 1
    fi
    plutil -replace SUPublicEDKey -string "$SPARKLE_PUBLIC_ED_KEY" "$CONTENTS/Info.plist"
fi

# Sentry is being removed from the monorepo app (SENTRY_DSN is no longer
# a required/plumbed secret). This block is retained as an inert no-op:
# if SENTRY_DSN is ever set it is still validated + injected, but the
# release workflow does not pass it and the default build leaves Sentry
# disabled with the in-app GitHub-issue route as the reporting fallback.
if [[ -n "${SENTRY_DSN:-}" ]]; then
    if [[ "$SENTRY_DSN" != https://* ]]; then
        echo "error: SENTRY_DSN must use HTTPS" >&2
        exit 1
    fi
    plutil -replace SentryDSN -string "$SENTRY_DSN" "$CONTENTS/Info.plist"
fi

# Privacy manifest: copy it into the bundle only if the Swift sources
# still ship one. Guarded (was unconditional in the desktop repo) so the
# build does not hard-fail once Sentry — and its statically-linked
# PrivacyInfo.xcprivacy — is removed from Sources/ by the app rebrand.
if [[ -f "$ROOT/Sources/Rapid/Resources/PrivacyInfo.xcprivacy" ]]; then
    cp "$ROOT/Sources/Rapid/Resources/PrivacyInfo.xcprivacy" \
       "$CONTENTS/Resources/PrivacyInfo.xcprivacy"
fi

# v0.5.10: SHIP-BLOCKER fix. v0.5.9 attempted to satisfy
# ``Bundle.module`` by copying SPM's ``Rapid_Rapid.bundle`` into
# ``Contents/Resources/``. That looked plausible but doesn't work:
# SPM's auto-generated ``resource_bundle_accessor.swift`` for
# executable targets only probes
# ``Bundle.main.bundleURL/Rapid_Rapid.bundle`` (i.e. the .app's
# TOP level, sibling to ``Contents/``) — not anywhere inside
# ``Contents/``. On miss it ``fatalError``s inside
# ``dispatch_once``, which crashed the v0.5.9 DMG on first
# render of ``CheetahLogo``. Putting the bundle at the .app
# top-level satisfies the accessor but trips
# ``codesign --deep --strict`` (the SPM-emitted directory has
# no ``Info.plist`` and Apple's .app structure expects nothing
# at the top besides ``Contents/``).
#
# The correct fix:
#   * ``CheetahLogo`` no longer uses ``Bundle.module``; it uses
#     ``Bundle.main.url(forResource:)``.
#   * We copy the PNGs into ``Contents/Resources/`` as flat
#     files, so ``Bundle.main`` resolves them the way macOS
#     resource lookup expects.
# Source-of-truth for the assets stays under
# ``Sources/Rapid/Resources/`` so SPM keeps them on the test
# target's ``Bundle.module`` (used by the snapshot suite via
# the ``BundleFinder`` walk in ``CheetahLogo``).
for asset in cheetah.png cheetah-sm.png; do
    if [[ -f "$ROOT/Sources/Rapid/Resources/$asset" ]]; then
        cp "$ROOT/Sources/Rapid/Resources/$asset" "$CONTENTS/Resources/$asset"
    else
        echo "warning: Sources/Rapid/Resources/$asset missing — CheetahLogo will fall back to SF Symbol" >&2
    fi
done

# Community Benchmark identity artwork (same Bundle.main story as the PNGs
# above). These are NOT decorative: the contributor portrait is the shared
# identity between this app and rapidmlx.com, so a missing plate would show a
# different face for the same installation depending on where you looked.
#
# The plate list mirrors `CommunityContributorAvatar.assetPlates`, which
# mirrors `AVATAR_ASSETS` on the website. A missing file is a hard error, not a
# warning: shipping a build whose avatars silently all collapse to the fallback
# would break the identity contract quietly.
COMMUNITY_AVATAR_PLATES=(01 02 05 09 10 11 12 13 14 15 16 17 18 19 20 21 22 24)
for plate in "${COMMUNITY_AVATAR_PLATES[@]}"; do
    asset="cheetah-avatar-${plate}.webp"
    if [[ -f "$ROOT/Sources/Rapid/Resources/$asset" ]]; then
        cp "$ROOT/Sources/Rapid/Resources/$asset" "$CONTENTS/Resources/$asset"
    else
        echo "ERR: Sources/Rapid/Resources/$asset missing — contributor avatars would not match rapidmlx.com" >&2
        exit 1
    fi
done

# Agent logos for the Connect an agent page (same Bundle.main story). The list
# mirrors `ConnectToolIdentity.logoAgents`; a missing file would silently put a
# letter badge back, so it is a hard error.
AGENT_LOGOS=(aider claude-code cline codex continue-dev crush cursor goose hermes opencode pi qwen-code)
for agent in "${AGENT_LOGOS[@]}"; do
    asset="agent-logo-${agent}.png"
    if [[ -f "$ROOT/Sources/Rapid/Resources/$asset" ]]; then
        cp "$ROOT/Sources/Rapid/Resources/$asset" "$CONTENTS/Resources/$asset"
    else
        echo "ERR: Sources/Rapid/Resources/$asset missing — the agent would show a letter badge instead of its logo" >&2
        exit 1
    fi
done

for asset in cheetah-invite-wave.png cheetah-run.png; do
    if [[ -f "$ROOT/Sources/Rapid/Resources/$asset" ]]; then
        cp "$ROOT/Sources/Rapid/Resources/$asset" "$CONTENTS/Resources/$asset"
    else
        echo "ERR: Sources/Rapid/Resources/$asset missing — Community Benchmark mascot art is required" >&2
        exit 1
    fi
done

# Localizable.xcstrings: same Bundle.main vs Bundle.module story as the PNGs
# above. A String Catalog is build input, not a runtime localization resource:
# copying only the JSON file leaves Bundle.main with no .lproj strings to
# resolve. Compile it exactly as Xcode does, directly into Contents/Resources,
# and retain the source catalog beside the products for the bundle-integrity
# verifier and support diagnostics.
if [[ -f "$ROOT/Sources/Rapid/Resources/Localizable.xcstrings" ]]; then
    LOCALIZABLE_CATALOG="$ROOT/Sources/Rapid/Resources/Localizable.xcstrings"
    XCSTRINGSTOOL="$(xcrun --find xcstringstool 2>/dev/null || true)"
    if [[ -z "$XCSTRINGSTOOL" ]]; then
        echo "ERR: xcstringstool is required to compile Desktop localizations" >&2
        exit 1
    fi
    "$XCSTRINGSTOOL" compile "$LOCALIZABLE_CATALOG" \
        --output-directory "$CONTENTS/Resources" \
        --serialization-format binary
    cp "$LOCALIZABLE_CATALOG" "$CONTENTS/Resources/Localizable.xcstrings"
else
    echo "ERR: Localizable.xcstrings missing — refusing to ship an English-only app" >&2
    exit 1
fi

# v0.7.16: benchmark-scores.json drives the picker hover tooltip.
# Same Bundle.main vs Bundle.module story as the PNGs / xcstrings
# above — ``BenchScoresCatalog`` falls back to
# ``Bundle.main.url(forResource:)`` in the shipped .app, so the JSON
# must live as a flat file under Contents/Resources/. SPM also embeds
# it via Package.swift's ``.process`` block so tests resolve it via
# the SPM resource bundle; the production .app uses this flat copy.
if [[ -f "$ROOT/Sources/Rapid/Resources/benchmark-scores.json" ]]; then
    cp "$ROOT/Sources/Rapid/Resources/benchmark-scores.json" "$CONTENTS/Resources/benchmark-scores.json"
else
    echo "warning: benchmark-scores.json missing — picker hover tooltip will show dashed bars only" >&2
fi

# The recommendation catalog is owned by the Python package so the CLI and
# desktop app consume one physical source file. Copy that SSOT into the shipped
# app; SwiftPM source-checkout tests load it directly from ../../rapid_mlx.
# The telemetry v2 event registry is owned by the Python package for the same
# reason as the recommendation catalog above: engine and app validate against
# ONE physical file, so their enums cannot drift. SwiftPM source-checkout tests
# read ../../rapid_mlx/telemetry/events.json directly; the shipped .app uses
# this flat copy. tests/test_telemetry_registry_drift.py asserts no second copy
# exists anywhere under apps/rapid-mac.
TELEMETRY_EVENTS_SRC="$ROOT/../../rapid_mlx/telemetry/events.json"
if [[ -f "$TELEMETRY_EVENTS_SRC" ]]; then
    cp "$TELEMETRY_EVENTS_SRC" "$CONTENTS/Resources/events.json"
else
    echo "ERR: rapid_mlx/telemetry/events.json missing — refusing to ship a telemetry validator with no registry" >&2
    exit 1
fi

RECOMMENDATIONS_SRC="$ROOT/../../rapid_mlx/model_recommendations.json"
if [[ -f "$RECOMMENDATIONS_SRC" ]]; then
    cp "$RECOMMENDATIONS_SRC" "$CONTENTS/Resources/model_recommendations.json"
else
    echo "ERR: shared model_recommendations.json missing" >&2
    exit 1
fi

DECODE_EXPECTATIONS_SRC="$ROOT/../../rapid_mlx/decode_expectations.json"
if [[ -f "$DECODE_EXPECTATIONS_SRC" ]]; then
    cp "$DECODE_EXPECTATIONS_SRC" "$CONTENTS/Resources/decode_expectations.json"
else
    echo "ERR: shared decode_expectations.json missing" >&2
    exit 1
fi

# SwiftMath's upstream resource accessor looks beside `Contents/`, a location
# that makes a strict app signature invalid. Our vendored resolver loads this
# nested bundle through Bundle.main instead. Ship only the default font pair
# and all upstream licence notices. Adopting another MathFont case requires
# adding its font pair here.
# >>> swiftmath-font-staging
SWIFTMATH_FONTS="$ROOT/Vendor/SwiftMath/Sources/SwiftMath/mathFonts.bundle"
# Must match SwiftMath's default MathFont.latinModernFont, the only font the app renders with.
SWIFTMATH_DEFAULT_FONT="latinmodern-math"
if [[ ! -d "$SWIFTMATH_FONTS" ]]; then
    echo "ERR: vendored SwiftMath font bundle missing: $SWIFTMATH_FONTS" >&2
    exit 1
fi
SWIFTMATH_REQUIRED_FILES=(
    "${SWIFTMATH_DEFAULT_FONT}.otf"
    "${SWIFTMATH_DEFAULT_FONT}.plist"
    "LICENSE"
    "OFL.txt"
    "GUST-FONT-LICENSE.txt"
)
# Recreate the font bundle so stale resources cannot survive staging.
rm -rf "$CONTENTS/Resources/mathFonts.bundle"
mkdir -p "$CONTENTS/Resources/mathFonts.bundle"
for file in "${SWIFTMATH_REQUIRED_FILES[@]}"; do
    if [[ ! -f "$SWIFTMATH_FONTS/$file" ]]; then
        echo "ERR: required vendored SwiftMath resource missing: $SWIFTMATH_FONTS/$file" >&2
        exit 1
    fi
    cp "$SWIFTMATH_FONTS/$file" "$CONTENTS/Resources/mathFonts.bundle/"
done
# <<< swiftmath-font-staging

# Third-party license texts (#1596). BSD-2-Clause (swift-cmark) and the MIT
# licenses of the other linked Swift packages ask their notice to travel "with
# the distribution" — and a downloaded .app IS that distribution. Assembling
# only the repo's THIRD_PARTY.md does not satisfy that; the notice has to be
# inside the bundle. `stage-licenses.sh` copies each into
# Contents/Resources/Licenses/, driven off the resolved pins in
# Package.resolved (so stale checkouts are ignored) plus the in-tree vendored
# SwiftMath notice, and FAILS the build if any linked package has no license
# file — in the same spirit as the offline link-target test from #1595. It is a
# separate script so the test suite can exercise it against fixtures. The Python
# payload's licenses already travel via pip's `*.dist-info/licenses/` under the
# staged sidecar and are not re-copied.
# Mermaid, for diagram previews. Hard fail rather than the `warning:`
# treatment the PNGs get: a silent fallback ships a DMG where the Preview
# button never appears, which is the v0.5.9 class of bug this file's
# resource-staging comment is about.
MERMAID_DIR="$ROOT/Vendor/mermaid"
if [[ ! -f "$MERMAID_DIR/mermaid.min.js" ]]; then
    echo "ERROR: Vendor/mermaid/mermaid.min.js is missing" >&2
    exit 1
fi
( cd "$MERMAID_DIR" && shasum -a 256 -c mermaid.min.js.sha256 >/dev/null ) || {
    echo "ERROR: Vendor/mermaid/mermaid.min.js does not match its digest" >&2
    exit 1
}
cp "$MERMAID_DIR/mermaid.min.js" "$CONTENTS/Resources/mermaid.min.js"
cp "$MERMAID_DIR/mermaid.min.js.sha256" "$CONTENTS/Resources/mermaid.min.js.sha256"
echo "==> mermaid staged ($(du -h "$MERMAID_DIR/mermaid.min.js" | cut -f1))"

# Voice input: a separate GPL-3.0-or-later program (VoiceInputHelper/) the app starts as a child
# process. RAPID_VOICE_INPUT=0 builds the app without it, and the microphone button then goes away.
# Unset, it is built wherever Rust is installed. A signed release must say 0 to ship without it.
rm -rf "$CONTENTS/Helpers/rapid-voice-input" "$CONTENTS/Resources/voice-input"
EXTRA_LICENSES=()
if [[ -z "${RAPID_VOICE_INPUT:-}" ]] && ! command -v cargo >/dev/null \
    && [[ "${RAPID_MLX_OFFICIAL_RELEASE:-0}" != "1" && "${CODESIGN_IDENTITY:--}" == "-" ]]; then
    echo "warning: Rust is not installed — building without voice input" >&2
elif [[ "${RAPID_VOICE_INPUT:-1}" != "0" ]]; then
    echo "==> building voice input"
    VOICE_STAGE="$ROOT/build/voice-input-stage"
    "$ROOT/scripts/build-voice-input.sh" "$VOICE_STAGE"
    mkdir -p "$CONTENTS/Helpers"
    cp "$VOICE_STAGE/rapid-voice-input" "$CONTENTS/Helpers/"
    cp -R "$VOICE_STAGE/models" "$CONTENTS/Resources/voice-input"
    EXTRA_LICENSES+=("$ROOT/VoiceInputHelper/LICENSE")
fi

echo "==> staging third-party license texts"
"$ROOT/scripts/stage-licenses.sh" \
    "$ROOT/Package.resolved" \
    "$ROOT/.build/checkouts" \
    "$ROOT/Vendor/SwiftMath/LICENSE" \
    "$CONTENTS/Resources/Licenses" \
    "$ROOT/Vendor/mermaid/LICENSE" \
    "$ROOT/Vendor/Freefall/LICENSE" \
    ${EXTRA_LICENSES[@]+"${EXTRA_LICENSES[@]}"}

# App accent colour. AppKit paints NSMenu highlights, checkboxes and focus
# rings with the app's accent colour, and nothing in SwiftUI reaches those:
# ``.tint()`` styles SwiftUI's own views only, so without this the ··· row
# menu highlighted in stock macOS system blue — the one colour the v0.6
# palette deliberately avoids.
#
# The lookup is Info.plist ``NSAccentColorName`` → a NAMED COLOR inside a
# COMPILED Assets.car. A raw .xcassets directory is not readable at
# runtime, so it has to go through actool. actool ships with Xcode, not
# the Command Line Tools: a machine with only the CLT builds a .app whose
# menus fall back to system blue rather than failing the build, which is a
# cosmetic degradation and not worth blocking a local build over.
ASSETS_SRC="$ROOT/Sources/Rapid/Resources/Assets.xcassets"
if [[ -d "$ASSETS_SRC" ]]; then
    if ACTOOL="$(xcrun --find actool 2>/dev/null)"; then
        "$ACTOOL" "$ASSETS_SRC" \
            --compile "$CONTENTS/Resources" \
            --platform macosx \
            --minimum-deployment-target 14.0 \
            --output-format human-readable-text \
            >/dev/null
    else
        echo "warning: actool not found (Xcode not selected) — menus will use the system accent colour" >&2
    fi
fi

# v0.6.6: embed rapid-mlx sidecar (issue #171). MONOREPO: the sidecar is
# built from the rapid-mlx engine that lives at the repository ROOT (two
# levels up from apps/rapid-mac). There is NO git submodule here — the
# engine checked out at this commit IS the version contract, reviewable
# in the same PR diff. (The desktop repo built the sidecar from a
# ``third_party/rapid-mlx`` submodule; build-sidecar.sh now points
# RAPID_MLX_SOURCE at the engine root instead — see ENGINE_ROOT below.)
#
# Why staging happens BEFORE codesign below: the outer codesign step
# seals every file under Contents/ into CodeResources. The sidecar's
# 77 Mach-Os are individually signed inside build-sidecar.sh; the
# outer (non-deep) codesign then hashes their bytes into the resource
# envelope so any post-build tampering invalidates the seal.
#
# SKIP_SIDECAR=1 short-circuits the 5-10 min pip install for local
# iteration. The resulting .app has no bundled rapid-mlx, so
# set RAPID_BIN to select a development engine explicitly.
#
# Normal local builds retain the last complete sidecar stage and reuse it when
# the rapid-mlx commit and all packaging inputs are unchanged. Set
# FORCE_SIDECAR_REBUILD=1 to refresh floating Python dependencies explicitly.
# Developer ID release builds always rebuild and verify from scratch.
#
# scripts/build-sidecar.sh lives alongside this script; the packaging
# logic is the app's concern. In the desktop repo the pip-install source
# was a third_party/rapid-mlx submodule — MONOREPO removes that
# indirection: the pip-install source is the engine at the repo root.
# MONOREPO: the engine source is the repository root, two levels up from
# apps/rapid-mac (this script lives at apps/rapid-mac/scripts/). Override
# RAPID_MLX_ENGINE_ROOT to point the sidecar build at a different engine
# checkout. build-sidecar.sh independently defaults RAPID_MLX_SOURCE to
# the same location; we compute it here too so the preflight check and
# the cache-key/version derivation below agree with what the sidecar
# build will actually pip-install.
if [[ "$SKIP_SIDECAR" == "1" ]]; then
    echo "==> SKIPPING sidecar bundling (SKIP_SIDECAR=1)"
elif [[ ! -f "$SIDECAR_SCRIPT" ]]; then
    echo "ERR: scripts/build-sidecar.sh missing at:" >&2
    echo "     $SIDECAR_SCRIPT" >&2
    echo "     (Check git status / re-clone if the file is gone.)" >&2
    exit 1
elif [[ ! -d "$ENGINE_ROOT" || ! -f "$ENGINE_ROOT/pyproject.toml" ]]; then
    echo "ERR: rapid-mlx engine source not found at the monorepo root:" >&2
    echo "     $ENGINE_ROOT" >&2
    echo "     The sidecar build pip-installs the engine into the bundle." >&2
    echo "     Expected apps/rapid-mac to be nested inside the rapid-mlx" >&2
    echo "     engine repo. Set RAPID_MLX_ENGINE_ROOT to an engine checkout," >&2
    echo "     or set SKIP_SIDECAR=1 for a dev build without a bundled engine." >&2
    exit 1
else
    FORCE_SIDECAR_REBUILD="${FORCE_SIDECAR_REBUILD:-0}"
    SIDECAR_OFFICIAL_RELEASE="${RAPID_MLX_OFFICIAL_RELEASE:-0}"
    SIDECAR_CACHE_KEY=""
    SIDECAR_CACHE_HIT=0

    # Cache only clean, default-source local builds. Official and source builds
    # use distinct keys because the staged package's telemetry stamp differs.
    # A release identity must sign and verify every Mach-O afresh; a dirty source
    # tree has no stable commit identity and must not be hidden behind an old bundle.
    if [[ "${CODESIGN_IDENTITY:--}" == "-" && -z "${RAPID_MLX_SOURCE:-}" ]]; then
        SIDECAR_SOURCE_SHA="$(git -C "$ENGINE_ROOT" rev-parse HEAD 2>/dev/null || true)"
        SIDECAR_SOURCE_STATUS="$(git -C "$ENGINE_ROOT" status --porcelain --untracked-files=normal 2>/dev/null || echo unavailable)"
        if [[ -n "$SIDECAR_SOURCE_SHA" && -z "$SIDECAR_SOURCE_STATUS" ]]; then
            SIDECAR_RECIPE_HASH="$(
                shasum -a 256 "$SIDECAR_SCRIPT" \
                    "$ROOT/scripts/sidecar-shim.sh" \
                    "$ROOT/scripts/sidecar-entitlements.plist" \
                | awk '{print $1}' \
                | shasum -a 256 \
                | awk '{print $1}'
            )"
            SIDECAR_CACHE_KEY="v2:${SIDECAR_SOURCE_SHA}:${SIDECAR_RECIPE_HASH}:${SIDECAR_OFFICIAL_RELEASE}"
            if [[ "$FORCE_SIDECAR_REBUILD" != "1" \
                && -f "$SIDECAR_CACHE_STAMP" \
                && "$(cat "$SIDECAR_CACHE_STAMP")" == "$SIDECAR_CACHE_KEY" \
                && -x "$SIDECAR_STAGE/rapid-mlx/python/bin/python3.12" \
                && -x "$SIDECAR_STAGE/rapid-mlx/bin/rapid-mlx" \
                && -d "$SIDECAR_STAGE/rapid-mlx/site-packages/rapid_mlx" ]]; then
                SIDECAR_CACHE_HIT=1
            fi
        fi
    fi

    # Pre-fix local caches contain a linker-signed Python with no Automation
    # entitlement. Never stage one into a new app: the outer --deep signature
    # does not add entitlements to that nested sender, and macOS then denies
    # browser Apple Events without presenting consent UI.
    if [[ "$SIDECAR_CACHE_HIT" == "1" ]]; then
        cached_automation=$(codesign -d --entitlements :- \
            "$SIDECAR_STAGE/rapid-mlx/python/bin/python3.12" 2>/dev/null \
            | plutil -extract 'com\.apple\.security\.automation\.apple-events' raw -o - - 2>/dev/null || true)
        if [[ "$cached_automation" != "true" ]]; then
            echo "==> cached sidecar lacks browser Automation entitlement; rebuilding"
            SIDECAR_CACHE_HIT=0
        fi
    fi

    SIDECAR_ARGS=(--out "$SIDECAR_STAGE")
    if [[ "${CODESIGN_IDENTITY:--}" != "-" ]]; then
        # CI release path — use the Developer ID identity already
        # imported into the temp keychain. build-sidecar.sh codesigns
        # the 77 Mach-Os; the outer step below seals them into the
        # resource envelope without re-signing (no --deep).
        SIDECAR_ARGS+=(--developer-id "$CODESIGN_IDENTITY")
    else
        # Local dogfood uses the same per-Mach-O entitlements with an ad-hoc
        # identity. Skip only the expensive smoke; skipping the signing sweep
        # leaves nested Python unable to request browser Automation consent.
        SIDECAR_ARGS+=(--skip-verify)
    fi
    if [[ "$PARALLEL_SIDECAR_COMPLETE" == "1" ]]; then
        echo "==> parallel rapid-mlx sidecar is ready"
    elif [[ "$SIDECAR_CACHE_HIT" == "1" ]]; then
        echo "==> reusing cached rapid-mlx sidecar (${SIDECAR_SOURCE_SHA:0:12})"
        echo "    set FORCE_SIDECAR_REBUILD=1 to rebuild Python dependencies"
    else
        echo "==> building rapid-mlx sidecar"
        rm -rf "$SIDECAR_STAGE"
        bash "$SIDECAR_SCRIPT" "${SIDECAR_ARGS[@]}"
        if [[ -n "$SIDECAR_CACHE_KEY" ]]; then
            printf '%s\n' "$SIDECAR_CACHE_KEY" > "$SIDECAR_CACHE_STAMP"
        fi
    fi

    # Stage into the .app at the exact path ServerLocator's .bundled
    # case expects (Sources/Rapid/Server/ServerLocator.swift:211-215).
    rm -rf "$CONTENTS/Resources/rapid-mlx"
    cp -R "$SIDECAR_STAGE/rapid-mlx" "$CONTENTS/Resources/rapid-mlx"

    # Computer Use must make Accessibility and Screen Capture calls from a
    # stable, user-visible code identity. Copy the statically linked embedded
    # interpreter into a helper app as its MAIN executable. It runs rapid_mlx
    # directly and must never exec the raw interpreter, or the TCC authority
    # split returns.
    mkdir -p "$CUA_HELPER/Contents/MacOS" "$CUA_HELPER/Contents/Resources"
    cp "$ROOT/Resources/RapidComputerUseHelper-Info.plist" \
        "$CUA_HELPER/Contents/Info.plist"
    HELPER_VERSION="$(plutil -extract CFBundleShortVersionString raw -o - "$CONTENTS/Info.plist")"
    HELPER_BUILD="$(plutil -extract CFBundleVersion raw -o - "$CONTENTS/Info.plist")"
    plutil -replace CFBundleShortVersionString -string "$HELPER_VERSION" \
        "$CUA_HELPER/Contents/Info.plist"
    plutil -replace CFBundleVersion -string "$HELPER_BUILD" \
        "$CUA_HELPER/Contents/Info.plist"
    # The bundled interpreter has no STABS debug map. Preserve its symbols unchanged;
    # strip -S would only make this helper executable larger.
    cp "$CONTENTS/Resources/rapid-mlx/python/bin/python3.12" \
        "$CUA_HELPER_EXECUTABLE"
    cp "$CONTENTS/Resources/AppIcon.icns" "$CUA_HELPER/Contents/Resources/AppIcon.icns"
    test -x "$CUA_HELPER_EXECUTABLE"
    if otool -L "$CUA_HELPER_EXECUTABLE" | grep -q 'libpython3\.12\.dylib'; then
        echo "ERROR: Computer Use helper unexpectedly needs an external libpython" >&2
        exit 1
    fi

    # Stamp VERSION from the engine's own version. MONOREPO: the sidecar
    # IS the engine, so its VERSION is the engine version. Downstream
    # consumers (AboutPanel, bootstrapper manifest emit at
    # scripts/build-sidecar-tarball.sh, BootstrapCoordinator validator)
    # all require a stable or RC SemVer-shaped string.
    #
    # SSOT precedence:
    #   1. the engine's pyproject.toml ``[project] version = "X.Y.Z"`` at
    #      the repo root (the canonical engine version in this monorepo);
    #   2. an engine ``v*`` git tag exactly at HEAD (--points-at), then
    #   3. the nearest preceding engine ``v*`` tag (git describe).
    #
    # Hard-fail if the final value isn't dotted-digit SemVer — the
    # alternative is shipping a SHA into latest.json, which the
    # bootstrapper validator rejects and which bricked 100% of slim-DMG
    # installs on v0.8.6 (issue #411). Grammar MUST stay in lockstep with
    # ``Sources/Rapid/Bootstrapper/BootstrapCoordinator.swift``'s
    # ``isValidVersionString`` (strip optional ``v``/``V`` then every
    # dot-separated segment must be pure decimal digits). The only supported
    # prerelease suffix is ``-rcN``; arbitrary prerelease/build suffixes remain
    # forbidden so malformed values cannot enter the manifest.
    SIDECAR_SEMVER_RE='^[0-9]+(\.[0-9]+)+(-rc[1-9][0-9]*)?$'
    SIDECAR_VERSION=""
    if [[ -f "$ENGINE_ROOT/pyproject.toml" ]]; then
        # Scope to the [project] table so a version key in another table
        # (e.g. [tool.*]) can't be picked by mistake. Strip surrounding
        # quotes from the RHS.
        SIDECAR_VERSION="$(awk '
            /^\[project\]/ {inproj=1; next}
            /^\[/ {inproj=0}
            inproj && /^[[:space:]]*version[[:space:]]*=/ {
                sub(/^[^=]*=[[:space:]]*/, "")
                gsub(/["'"'"']/, "")
                print
                exit
            }' "$ENGINE_ROOT/pyproject.toml" 2>/dev/null || true)"
    fi
    if [[ -z "$SIDECAR_VERSION" || ! "$SIDECAR_VERSION" =~ $SIDECAR_SEMVER_RE ]]; then
        SIDECAR_EXACT_TAG="$(cd "$ENGINE_ROOT" && git tag --points-at HEAD --list 'v[0-9]*' 2>/dev/null | sort -V | tail -1 || true)"
        if [[ -n "$SIDECAR_EXACT_TAG" ]]; then
            SIDECAR_VERSION="${SIDECAR_EXACT_TAG#v}"
        fi
    fi
    if [[ -z "$SIDECAR_VERSION" || ! "$SIDECAR_VERSION" =~ $SIDECAR_SEMVER_RE ]]; then
        SIDECAR_DESCRIBE="$(cd "$ENGINE_ROOT" && git describe --tags --abbrev=0 --match 'v[0-9]*' 2>/dev/null || true)"
        if [[ -n "$SIDECAR_DESCRIBE" ]]; then
            SIDECAR_VERSION="${SIDECAR_DESCRIBE#v}"
        fi
    fi
    if [[ -z "$SIDECAR_VERSION" || ! "$SIDECAR_VERSION" =~ $SIDECAR_SEMVER_RE ]]; then
        echo "::error::Could not derive a SemVer-shaped engine/sidecar version (got '${SIDECAR_VERSION:-<empty>}'). Tried $ENGINE_ROOT/pyproject.toml [project].version and engine 'v*' git tags. Ensure the engine pyproject.toml carries a dotted-digit version, or tag a 'v*' release at the engine root (#411)." >&2
        exit 1
    fi
    printf '%s\n' "$SIDECAR_VERSION" > "$CONTENTS/Resources/rapid-mlx/VERSION"
    echo "==> sidecar staged ($SIDECAR_VERSION)"
fi

# v0.7.1 #229: bundle the lfm2.5-1b-4bit weights inside the DMG so
# first-launch chat happens with zero HuggingFace round-trips. The HF
# Hub snapshot layout (``models--<owner>--<name>``) lives under
# ``Contents/Resources/models/hf-cache/hub/``; ``BundledModel.swift``
# symlinks it into the user's ``~/.cache/huggingface/hub/`` at first
# launch so the sidecar resolves it like any other cached model.
#
# post-v0.7.3: DEFAULT-OFF since the .app size cap from #242 (500 MB)
# forces us to drop the ~340 MB of weights. First launch instead pulls
# from the R2 mirror (BundledModel falls through to the existing
# DownloadManager path; ~90 s on home Wi-Fi at ~4 MB/s, instant on
# wired). Set ``BUNDLE_MODEL=1`` locally for offline / airgapped builds
# where the user can't reach the R2 mirror on first launch.
#
# ``SKIP_BUNDLED_MODEL=1`` is preserved as a backward-compatible
# negative gate so existing CI invocations don't blow up — it forces
# the skip path even if a future maintainer flips the default back to
# 1.
BUNDLE_MODEL="${BUNDLE_MODEL:-0}"
SKIP_BUNDLED_MODEL="${SKIP_BUNDLED_MODEL:-0}"
BUNDLED_MODEL_REPO="${BUNDLED_MODEL_REPO:-mlx-community/LFM2.5-1.2B-Instruct-4bit}"
# HF Hub cache encodes ``owner/name`` as ``models--owner--name`` —
# each ``/`` becomes a literal ``--`` (double dash). Matches the
# derivation in Sources/Rapid/Server/BundledModel.swift's
# ``bundledCacheDirName`` so the symlink target the desktop lays
# down at first launch points at exactly what we stage here.
BUNDLED_MODEL_DIRNAME="models--$(echo "$BUNDLED_MODEL_REPO" | sed 's|/|--|g')"
MODEL_CACHE_ROOT="$CONTENTS/Resources/models/hf-cache"
if [[ "$BUNDLE_MODEL" != "1" ]] || [[ "$SKIP_BUNDLED_MODEL" == "1" ]]; then
    echo "==> SKIPPING bundled-model staging (BUNDLE_MODEL=$BUNDLE_MODEL, SKIP_BUNDLED_MODEL=$SKIP_BUNDLED_MODEL)"
    echo "    first launch will pull $BUNDLED_MODEL_REPO from the R2 mirror"
elif [[ -d "$MODEL_CACHE_ROOT/hub/$BUNDLED_MODEL_DIRNAME" ]]; then
    # Already staged (re-running build.sh without `rm -rf build/`).
    # Re-stamp the path so the log line confirms the bundle survived.
    echo "==> bundled model already staged at $MODEL_CACHE_ROOT/hub/$BUNDLED_MODEL_DIRNAME"
else
    echo "==> downloading bundled model $BUNDLED_MODEL_REPO (~500 MB)"
    mkdir -p "$MODEL_CACHE_ROOT"
    # Use huggingface_hub.snapshot_download — the same path the sidecar
    # consults at load time. ``HF_HOME`` (NOT ``HF_HUB_CACHE``) points at
    # our staging directory: HF_HOME implies the ``hub/`` subdirectory
    # so the resulting tree at
    # ``$HF_HOME/hub/models--<owner>--<name>/`` mirrors the shape of the
    # user's default ``~/.cache/huggingface/hub/`` cache. HF_HUB_CACHE
    # would have produced a FLAT
    # ``$HF_HUB_CACHE/models--<owner>--<name>/`` layout WITHOUT the
    # ``hub/`` segment — the symlink ``BundledModel.swift`` lays down
    # would then point at a non-existent path. (Verified with a direct
    # snapshot_download probe on the host before wiring this in.)
    # ``HF_HUB_DISABLE_XET=1`` matches the sidecar default added in the
    # submodule's "disable hf_xet by default" fix — cas-bridge.xethub.hf.co
    # has been the dominant download stall surface on Apple Silicon.
    #
    # Pulls from the host's Python (NOT the bundled python — that hasn't
    # been signed yet at this point in the build). The host needs
    # huggingface_hub on PATH; ``pip install --user huggingface_hub`` is
    # listed in the Contributing guide. If it's missing we surface a
    # clear error rather than a Python ImportError stack.
    if ! python3 -c "import huggingface_hub" 2>/dev/null; then
        echo "ERR: huggingface_hub not installed on host Python." >&2
        echo "     Install with: pip install --user huggingface_hub" >&2
        echo "     Or unset BUNDLE_MODEL to skip the bundled-model staging" >&2
        echo "     (first launch then pulls from the R2 mirror)." >&2
        exit 1
    fi
    HF_HOME="$MODEL_CACHE_ROOT" HF_HUB_DISABLE_XET=1 \
        python3 -c "
import sys
from huggingface_hub import snapshot_download
try:
    path = snapshot_download('$BUNDLED_MODEL_REPO')
    print('snapshot:', path)
except Exception as e:
    print('ERR: snapshot_download failed:', e, file=sys.stderr)
    sys.exit(1)
"
    # snapshot_download writes to ``$HF_HOME/hub/...`` — verify the
    # directory we expect ended up where BundledModel.swift will look
    # for it.
    if [[ ! -d "$MODEL_CACHE_ROOT/hub/$BUNDLED_MODEL_DIRNAME" ]]; then
        echo "ERR: expected snapshot directory missing:" >&2
        echo "     $MODEL_CACHE_ROOT/hub/$BUNDLED_MODEL_DIRNAME" >&2
        ls -la "$MODEL_CACHE_ROOT/hub/" >&2 || true
        exit 1
    fi
    BUNDLED_SIZE="$(du -sh "$MODEL_CACHE_ROOT/hub/$BUNDLED_MODEL_DIRNAME" | cut -f1)"
    echo "==> bundled model staged ($BUNDLED_SIZE) at"
    echo "    $MODEL_CACHE_ROOT/hub/$BUNDLED_MODEL_DIRNAME"
fi

# Signing: ad-hoc by default (local dev), real Developer ID when
# CODESIGN_IDENTITY is set (CI release). CODESIGN_IDENTITY can be the
# identity's common name ("Developer ID Application: … (TEAMID)") or its
# SHA-1 hash from `security find-identity -v -p codesigning`.
SIGN_IDENTITY="${CODESIGN_IDENTITY:--}"
if [[ "$SIGN_IDENTITY" == "-" ]]; then
    echo "==> ad-hoc codesign"
    if [[ -d "$CUA_HELPER" ]]; then
        codesign --force --options runtime \
            --entitlements "$ROOT/Resources/RapidComputerUseHelper.entitlements" \
            --identifier com.rapidmlx.rapid.computer-use \
            --sign - "$CUA_HELPER"
    fi
    codesign --force --deep \
        --entitlements "$ROOT/Resources/Rapid.entitlements" \
        --sign - "$APP"
    codesign --verify --deep --strict "$APP"
else
    echo "==> Developer ID codesign ($SIGN_IDENTITY)"
    # Xcode's CodeSignOnCopy phase normally re-signs Sparkle's nested code
    # with the host application's Team ID. Reproduce that from the inside out
    # so Sparkle's IPC team checks accept its helpers in this hand-built app.
    SPARKLE_VERSION="$SPARKLE_FRAMEWORK_DST/Versions/B"
    for nested in \
        "$SPARKLE_VERSION/Autoupdate" \
        "$SPARKLE_VERSION/Updater.app" \
        "$SPARKLE_VERSION/XPCServices/Downloader.xpc" \
        "$SPARKLE_VERSION/XPCServices/Installer.xpc"; do
        codesign --force --options runtime --timestamp \
            --preserve-metadata=identifier,entitlements,flags \
            --sign "$SIGN_IDENTITY" "$nested"
    done
    codesign --force --options runtime --timestamp \
        --preserve-metadata=identifier,entitlements,flags \
        --sign "$SIGN_IDENTITY" "$SPARKLE_FRAMEWORK_DST"
    codesign --verify --deep --strict "$SPARKLE_FRAMEWORK_DST"
    if [[ -d "$CUA_HELPER" ]]; then
        codesign --force --options runtime --timestamp \
            --entitlements "$ROOT/Resources/RapidComputerUseHelper.entitlements" \
            --identifier com.rapidmlx.rapid.computer-use \
            --sign "$SIGN_IDENTITY" "$CUA_HELPER"
        codesign --verify --strict "$CUA_HELPER"
    fi
    if [[ -f "$CONTENTS/Helpers/rapid-voice-input" ]]; then
        codesign --force --options runtime --timestamp \
            --identifier com.rapidmlx.rapid.voice-input \
            --sign "$SIGN_IDENTITY" "$CONTENTS/Helpers/rapid-voice-input"
    fi
    # No --deep: the sidecar's Mach-Os under Contents/Resources/rapid-mlx/
    # are already individually signed by build-sidecar.sh; this outer
    # (non-deep) codesign hashes their bytes into the .app's resource
    # envelope without re-signing them, which is what Apple recommends for
    # distribution signing (and --deep would clobber the per-Mach-O
    # sidecar entitlements).
    # --options runtime = hardened runtime; --timestamp = secure
    # timestamp; both are prerequisites for notarisation.
    # Resources/Rapid.entitlements carries the 3 hardened-runtime JIT keys
    # (allow-jit, disable-library-validation, allow-unsigned-executable-
    # memory) the bundled Python/MLX sidecar needs — see the file's own
    # comments and scripts/sidecar-entitlements.plist (the per-Mach-O
    # counterpart) — plus device.audio-input, without which dictation's
    # microphone request is silently refused in hardened builds (#2134).
    # No app-sandbox: Rapid is non-sandboxed. The keys are flagged
    # informationally (not errors) in the notary report.
    codesign --force --options runtime --timestamp \
        --entitlements "$ROOT/Resources/Rapid.entitlements" \
        --sign "$SIGN_IDENTITY" "$APP"
    codesign --verify --strict "$APP"
    # Dictation is dead without the audio-input entitlement in the SEALED
    # signature (not just the source plist) — 0.12.16 shipped that way
    # (#2134). Fail the build rather than notarize another silent brick.
    # Parse the value, don't grep the name: a sealed <false/> must fail too.
    audio_input=$(codesign -d --entitlements :- "$APP" 2>/dev/null \
        | plutil -extract 'com\.apple\.security\.device\.audio-input' raw -o - - 2>/dev/null || true)
    if [[ "$audio_input" != "true" ]]; then
        echo "ERROR: sealed entitlements lack com.apple.security.device.audio-input=true (got: '${audio_input:-absent}') — dictation would ship broken (#2134)" >&2
        exit 1
    fi
    codesign -dv --verbose=4 "$APP" 2>&1 | grep -E 'Authority|TeamIdentifier|flags=' || true
fi

# TCC belongs to the process that calls AX/CG. Assert the packaged executable
# is the stable helper identity and still carries the runtime entitlements
# after the outer application has been sealed.
if [[ -d "$CUA_HELPER" ]]; then
    helper_identifier=$(codesign -dvv "$CUA_HELPER" 2>&1 \
        | sed -n 's/^Identifier=//p' | head -1)
    if [[ "$helper_identifier" != "com.rapidmlx.rapid.computer-use" ]]; then
        echo "ERROR: packaged Computer Use helper has unstable identity '$helper_identifier'" >&2
        exit 1
    fi
    helper_jit=$(codesign -d --entitlements :- "$CUA_HELPER" 2>/dev/null \
        | plutil -extract 'com\.apple\.security\.cs\.allow-jit' raw -o - - 2>/dev/null || true)
    if [[ "$helper_jit" != "true" ]]; then
        echo "ERROR: packaged Computer Use helper lost its runtime entitlements" >&2
        exit 1
    fi
    codesign --verify --strict "$CUA_HELPER"
elif [[ "$SKIP_SIDECAR" != "1" ]]; then
    echo "ERROR: packaged sidecar is missing the Computer Use helper" >&2
    exit 1
fi

# Check both ad-hoc dogfood and Developer ID artifacts. Source entitlements do
# not prove that the sealed application carries the permission.
automation_events=$(codesign -d --entitlements :- "$APP" 2>/dev/null \
    | plutil -extract 'com\.apple\.security\.automation\.apple-events' raw -o - - 2>/dev/null || true)
if [[ "$automation_events" != "true" ]]; then
    echo "ERROR: sealed entitlements lack com.apple.security.automation.apple-events=true (got: '${automation_events:-absent}') — browser domain guards could not request Automation access" >&2
    exit 1
fi
if [[ "$SKIP_SIDECAR" != "1" ]]; then
    nested_automation=$(codesign -d --entitlements :- \
        "$APP/Contents/Resources/rapid-mlx/python/bin/python3.12" 2>/dev/null \
        | plutil -extract 'com\.apple\.security\.automation\.apple-events' raw -o - - 2>/dev/null || true)
    if [[ "$nested_automation" != "true" ]]; then
        echo "ERROR: packaged sidecar Python lacks com.apple.security.automation.apple-events=true (got: '${nested_automation:-absent}') — macOS would deny browser URL access without a consent prompt" >&2
        exit 1
    fi
fi

echo
echo "Rapid-MLX Desktop.app ready at: $APP"
echo "Launch with: open '$APP'"
