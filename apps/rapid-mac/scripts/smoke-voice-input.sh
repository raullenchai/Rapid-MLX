#!/usr/bin/env bash
# smoke-voice-input.sh — speak one sentence to a staged voice-input helper and check the text.
# Usage: smoke-voice-input.sh <dir written by build-voice-input.sh>
set -euo pipefail
DIR="$1"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
say -o "$TMP/a.wav" --file-format=WAVE --data-format=LEF32@16000 "Please write a short email to my landlord."
# Samples follow the "data" chunk header.
python3 - "$TMP/a.wav" > "$TMP/a.f32" <<'PY'
import sys
b = open(sys.argv[1], "rb").read()
at = b.index(b"data") + 8
sys.stdout.buffer.write(b[at : at + int.from_bytes(b[at - 4 : at], "little")])
PY
# The wrong first guess on purpose: the helper must find the language itself.
"$DIR/rapid-voice-input" "$DIR/models" "$TMP" zh-Hans < "$TMP/a.f32" | tee "$TMP/out"
tail -1 "$TMP/out" | grep '"type":"done"' | grep -qi "email to my landlord"
