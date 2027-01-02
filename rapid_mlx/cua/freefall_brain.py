# SPDX-License-Identifier: Apache-2.0
"""Rapid-MLX entrypoint for the vendored MIT Freefall Computer Use Brain.

Launches Freefall's loopback WebSocket brain (``freefall serve``) using Rapid's
bundled Python runtime without colliding with any ambient ``freefall`` install.
Supports both Rapid Cloud (``quicksilverpro.io``) and Rapid-MLX local MLX VLM
endpoints via Freefall's OpenAI-compatible provider.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

_VENDOR_ROOT = Path(__file__).resolve().parent / "_vendor"


def ensure_vendor_on_path() -> Path:
    """Ensure ``rapid_mlx/cua/_vendor`` is first on ``sys.path``."""
    vendor_str = str(_VENDOR_ROOT)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)
    return _VENDOR_ROOT


def default_rapid_serve_args(argv: Sequence[str]) -> list[str]:
    """Normalize argv for ``python -m rapid_mlx.cua.freefall_brain``.

    When invoked with no subcommand (or directly with ``serve`` flags), defaults
    to ``serve`` with loopback-only binding, local multilingual safety decider,
    and STT disabled (Rapid's native ``TinyASR`` voice pipeline owns speech
    input). Explicit flags supplied by the caller always win.
    """
    args = list(argv)
    if not args:
        return ["serve", "--host", "127.0.0.1", "--decider", "local", "--stt", "off"]
    if args[0] in ("-h", "--help", "--version"):
        return args
    if args[0] != "serve":
        return args

    out = list(args)
    flags = {token.split("=", 1)[0] for token in out[1:]}
    if "--host" not in flags:
        out.extend(["--host", "127.0.0.1"])
    if "--decider" not in flags and "FREEFALL_DECIDER" not in os.environ:
        out.extend(["--decider", "local"])
    if "--stt" not in flags and "FREEFALL_STT" not in os.environ:
        out.extend(["--stt", "off"])
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ensure_vendor_on_path()
    # Keep Freefall's runtime data/logs under Rapid's isolated namespace when
    # the caller did not specify a custom data dir.
    os.environ.setdefault("FREEFALL_EXIT_WITH_APP", "1")
    from freefall.cli import main as freefall_main  # type: ignore[import-not-found]

    normalized = default_rapid_serve_args(sys.argv[1:] if argv is None else argv)
    result = freefall_main(normalized)
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
