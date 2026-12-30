#!/usr/bin/env bash
# build-voice-input.sh — build the voice-input helper and stage it with its models.
#
# The helper (VoiceInputHelper/) is GPL-3.0-or-later and stays a separate program: the app
# starts it as a child process and never links it. RAPID_VOICE_INPUT=0 in build.sh leaves it
# out, and the app then hides its microphone button.
#
# Usage: build-voice-input.sh <out-dir>
#   <out-dir>/rapid-voice-input   the program
#   <out-dir>/models/             the speech models, pinned by commit and SHA-256
set -euo pipefail

[[ $# -eq 1 ]] || { echo "usage: $0 <out-dir>" >&2; exit 2; }
OUT="$1"
HELPER="$(cd "$(dirname "$0")/../VoiceInputHelper" && pwd)"
COMMIT=39021c5372df3d311c9968583c60331e03ab097b
CACHE="${RAPID_VOICE_MODEL_CACHE:-$HELPER/target/models-$COMMIT}"

# SHA-256 of each unpacked model.
MODELS=(
    "zh.tzf 77e634e6b16298862169df056b9f279dc9d4fd13f982eccc4f690c86a35e1bdd"
    "en-ru-uk.tzf 78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"
    "silero_vad.onnx f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
    "tinylid.bin fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc"
)

matches() { [[ -f "$1" && "$(shasum -a 256 "$1" | cut -d' ' -f1)" == "$2" ]]; }

fetch() {
    local name="$1" sha="$2" part
    matches "$CACHE/$name" "$sha" && return
    part="$(mktemp "$CACHE/.$name.XXXXXX")"
    curl -fsSL --retry 3 --retry-all-errors --max-time 600 \
        "https://github.com/raullenchai/rapid-voice-models/releases/download/tinyasr-${COMMIT:0:7}/$name.gz" | gunzip > "$part"
    matches "$part" "$sha" || { rm -f "$part"; echo "ERR: $name does not match its pinned SHA-256" >&2; return 1; }
    mv -f "$part" "$CACHE/$name"
}

mkdir -p "$CACHE" "$OUT/models"
pids=()
for entry in "${MODELS[@]}"; do fetch ${entry} & pids+=($!); done
MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release --locked --target aarch64-apple-darwin \
    --manifest-path "$HELPER/Cargo.toml"
for pid in "${pids[@]}"; do wait "$pid"; done

for entry in "${MODELS[@]}"; do install -m 644 "$CACHE/${entry%% *}" "$OUT/models/"; done
install -m 755 "$HELPER/target/aarch64-apple-darwin/release/rapid-voice-input" "$OUT/"
echo "voice input staged ($(du -sh "$OUT" | cut -f1 | tr -d ' '))"
