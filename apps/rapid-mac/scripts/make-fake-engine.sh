#!/usr/bin/env bash
# make-fake-engine.sh DIRECTORY APP
# Lay out the scripted engine the way a real one is laid out, and print the
# path for RAPID_BIN.
#
# The app answers chats through the agent harness, a Python process of its own
# that runs from the same installation as the engine. Only the model server is
# faked here: the harness is the real one. Its Python is the app's own, or,
# for an app built without an engine, RAPID_GUI_CHAT_PYTHON with this
# checkout's sources.
set -euo pipefail

SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
DIRECTORY="${1:?directory}"
RUNTIME="${2:?app}/Contents/Resources/rapid-mlx"

mkdir -p "$DIRECTORY/bin"
BIN="$(cd "$DIRECTORY/bin" && pwd)"
printf '#!/bin/bash\nexec %q "$@"\n' "$SCRIPTS/fake-rapid-mlx.sh" > "$BIN/rapid-mlx"
chmod +x "$BIN/rapid-mlx"
rm -f "$BIN/python3"
if [[ -n "${RAPID_GUI_CHAT_PYTHON:-}" ]]; then
    printf '#!/bin/bash\nPYTHONPATH=%q exec %q "$@"\n' \
        "$(cd "$SCRIPTS/../../.." && pwd)" "$RAPID_GUI_CHAT_PYTHON" > "$BIN/python3"
elif [[ -x "$RUNTIME/python/bin/python3.12" ]]; then
    RUNTIME="$(cd "$RUNTIME" && pwd)"
    printf '#!/bin/bash\nPYTHONHOME=%q PYTHONPATH=%q exec %q "$@"\n' \
        "$RUNTIME/python" "$RUNTIME/site-packages" "$RUNTIME/python/bin/python3.12" > "$BIN/python3"
fi
if [[ -f "$BIN/python3" ]]; then
    chmod +x "$BIN/python3"
    "$BIN/python3" -P -s -c 'import rapid_mlx.chat_runtime.owner' \
        || { echo "ERR: the chat harness does not start with $BIN/python3" >&2; exit 1; }
else
    echo "WARN: no Python for the chat harness: chats on this Mac will fail" >&2
    echo "      (build the app with its engine or set RAPID_GUI_CHAT_PYTHON)" >&2
fi
printf '%s\n' "$BIN/rapid-mlx"
