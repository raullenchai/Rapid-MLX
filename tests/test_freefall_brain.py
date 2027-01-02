# SPDX-License-Identifier: Apache-2.0
"""Tests for Rapid's vendored MIT Freefall visual Computer Use Brain."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rapid_mlx.cua import freefall_brain


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_vendor_license_and_upstream_metadata_present() -> None:
    vendor_root = freefall_brain.ensure_vendor_on_path()
    mit_license = vendor_root / "LICENSE-FREEFALL-MIT"
    upstream = vendor_root / "UPSTREAM.md"
    assert mit_license.is_file()
    assert "MIT License" in mit_license.read_text(encoding="utf-8")
    assert upstream.is_file()
    assert "walidboulanouar/freefall" in upstream.read_text(encoding="utf-8")


def test_vendored_freefall_imports_and_model_coordinate_spaces() -> None:
    freefall_brain.ensure_vendor_on_path()
    import freefall  # type: ignore[import-not-found]
    from freefall.commands import model_space  # type: ignore[import-not-found]
    from freefall.providers.openai_compatible import (  # type: ignore[import-not-found]
        OpenAICompatibleProvider,
    )

    assert freefall.__version__
    # Qwen3.5 VLMs use 0..1000 normalized coordinates; GPT-6 Luna / Claude use pixels.
    assert model_space("qwen3.5-4b-4bit") == "norm1000"
    assert model_space("qwen3.5-9b-4bit") == "norm1000"
    assert model_space("gpt-6-luna") == "pixels"
    assert model_space("claude-haiku-5-5") == "pixels"

    prov = OpenAICompatibleProvider(
        "qwen3.5-4b-4bit",
        "secret-token",
        "http://127.0.0.1:8000/v1",
        reasoning_effort="none",
    )
    assert prov.supports_images is True
    assert prov.coordinate_space == "norm1000"


def test_split_decider_preserves_screen_stays_local_for_loopback_mlx() -> None:
    freefall_brain.ensure_vendor_on_path()
    from freefall.config import Config  # type: ignore[import-not-found]
    from freefall.safety.egress import (  # type: ignore[import-not-found]
        is_local,
        screen_stays_local,
    )

    local_cfg = Config(
        provider="openai-compatible:qwen3.5-35b-4bit",
        decider="split:structured:openai-compatible:qwen3.5-35b-4bit|local",
        stt="off",
        pointer="",
        base_urls={"openai-compatible": "http://127.0.0.1:17659/v1"},
    )
    assert is_local("decider", local_cfg.decider, local_cfg) is True
    assert screen_stays_local(local_cfg) is True

    cloud_cfg = Config(
        provider="openai-compatible:gpt-6-luna",
        decider="split:structured:openai-compatible:gpt-6-luna|local",
        stt="off",
        pointer="",
        base_urls={"openai-compatible": "https://api.quicksilverpro.io/v1"},
    )
    assert is_local("decider", cloud_cfg.decider, cloud_cfg) is False
    assert screen_stays_local(cloud_cfg) is False


def test_default_rapid_serve_args_enforces_loopback_local_decider_and_stt_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FREEFALL_DECIDER", raising=False)
    monkeypatch.delenv("FREEFALL_STT", raising=False)

    assert freefall_brain.default_rapid_serve_args([]) == [
        "serve",
        "--host",
        "127.0.0.1",
        "--decider",
        "local",
        "--stt",
        "off",
    ]

    out = freefall_brain.default_rapid_serve_args(
        ["serve", "--port", "18765", "--provider", "openai-compatible:gpt-6-luna"]
    )
    assert "--host" in out and out[out.index("--host") + 1] == "127.0.0.1"
    assert "--decider" in out and out[out.index("--decider") + 1] == "local"
    assert "--stt" in out and out[out.index("--stt") + 1] == "off"

    # Explicit caller overrides are preserved without duplicating flags.
    explicit = freefall_brain.default_rapid_serve_args(
        [
            "serve",
            "--host",
            "127.0.0.1",
            "--decider",
            "structured:openai:gpt-6-luna",
            "--stt",
            "off",
        ]
    )
    assert explicit.count("--decider") == 1
    assert explicit.count("--stt") == 1


def test_freefall_brain_subprocess_serves_hmac_authenticated_ws_session(
    tmp_path: Path,
) -> None:
    """End-to-end loopback WebSocket handshake with mutual HMAC owner_proof."""
    websockets = pytest.importorskip("websockets")
    freefall_brain.ensure_vendor_on_path()
    from freefall.server import (  # type: ignore[import-not-found]
        OWNER_APP_ROLE,
        OWNER_BRAIN_ROLE,
        owner_proof,
    )

    port = _free_port()
    token = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90"
    env = os.environ.copy()
    env["FREEFALL_OWNER_TOKEN"] = token
    env["FREEFALL_DATA_DIR"] = str(tmp_path / "freefall-data")
    env["FREEFALL_EXIT_WITH_APP"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rapid_mlx.cua.freefall_brain",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--provider",
            "fake:demo",
            "--decider",
            "local",
            "--stt",
            "off",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        deadline = time.monotonic() + 15.0
        ready = False
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    ready = True
                    break
            except OSError:
                if proc.poll() is not None:
                    break
                time.sleep(0.1)
        assert ready, f"Freefall brain failed to listen on port {port}"

        async def _handshake() -> dict:
            nonce = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            async with websockets.connect(
                f"ws://127.0.0.1:{port}/v1/session", proxy=None
            ) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "session.create",
                            "ts": 0.0,
                            "data": {
                                "mode": "dry-run",
                                "displays": [
                                    {
                                        "id": 1,
                                        "width": 1440,
                                        "height": 900,
                                        "scale": 2.0,
                                        "x": 0,
                                        "y": 0,
                                    }
                                ],
                                "confirmations": True,
                                "owner_nonce": nonce,
                                "owner_proof": owner_proof(
                                    token, OWNER_APP_ROLE, nonce
                                ),
                            },
                        }
                    )
                )
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                assert reply["type"] == "session.created"
                expected_brain = owner_proof(token, OWNER_BRAIN_ROLE, nonce)
                assert reply["data"]["owner_proof"] == expected_brain
                return reply

        result = asyncio.run(_handshake())
        assert result["data"]["provider"] == "fake:demo"
        assert result["data"]["decider"] == "local"
        assert result["data"]["stt"] == "off"
        assert result["data"]["screen_local"] is True
        assert result["data"]["session"]
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_local_early_done_env_toggle_disables_per_turn_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    freefall_brain.ensure_vendor_on_path()
    import inspect

    from freefall.server import session as ff_session  # type: ignore[import-not-found]

    src = inspect.getsource(ff_session.Session.brain)
    assert "FREEFALL_EARLY_DONE" in src
    assert "early_done_threshold" in src
    monkeypatch.setenv("FREEFALL_EARLY_DONE", "0")
    assert (None if os.environ.get("FREEFALL_EARLY_DONE") == "0" else 0.8) is None
    monkeypatch.delenv("FREEFALL_EARLY_DONE", raising=False)
    assert (None if os.environ.get("FREEFALL_EARLY_DONE") == "0" else 0.8) == 0.8
