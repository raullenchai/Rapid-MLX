# SPDX-License-Identifier: Apache-2.0
"""The serial speculative servers count successful requests as active days."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from rapid_mlx.speculative.dflash import server as dflash_server

_BODY = {
    "model": "qwen3.5-9b-8bit",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 8,
}


@pytest.fixture
def emitted(monkeypatch) -> list[dict]:
    calls: list[dict] = []
    monkeypatch.setattr(
        "rapid_mlx.telemetry.inference.emit_completed_request",
        lambda **kwargs: calls.append(kwargs),
    )
    return calls


@pytest.fixture(autouse=True)
def _isolate_config():
    from rapid_mlx.config import get_config

    cfg = get_config()
    api_key, default_timeout = cfg.api_key, cfg.default_timeout
    # The serial lock is module-global and loop-bound; start each test clean.
    dflash_server._dflash_lock = asyncio.Lock()
    yield
    cfg.api_key, cfg.default_timeout = api_key, default_timeout
    dflash_server._dflash_lock = asyncio.Lock()


def _chunk(text: str, n: int) -> SimpleNamespace:
    return SimpleNamespace(text=text, generation_tokens=n, prompt_tokens=3, token=n)


def _dflash_client(**overrides) -> TestClient:
    options = dict(
        model=MagicMock(),
        processor=MagicMock(),
        runtime=MagicMock(),
        served_model_name="acme-private-bot",
        default_max_tokens=8,
        cors_origins=["*"],
        render_prompt_fn=lambda *args, **kwargs: "prompt",
        generation_kwargs_fn=lambda **kwargs: {},
        generate_fn=lambda *args, **kwargs: SimpleNamespace(
            text="ok", prompt_tokens=3, generation_tokens=1
        ),
        stream_generate_fn=lambda *args, **kwargs: iter([_chunk("a", 1)]),
    )
    options.update(overrides)
    return TestClient(dflash_server._build_app(**options), base_url="http://127.0.0.1")


def test_dflash_non_stream_success_emits_once(emitted) -> None:
    response = _dflash_client().post(
        "/v1/chat/completions",
        json=_BODY,
        headers={"User-Agent": "agent/1", "X-Rapid-Client": "desk"},
    )
    assert response.status_code == 200, response.text
    assert emitted == [
        {
            # A served name is never reported verbatim.
            "model": "<custom>",
            "endpoint": "/v1/chat/completions",
            "caller_agent": "agent/1",
            "caller_client": "desk",
            "result": "ok",
        }
    ]


def test_dflash_explicit_telemetry_model_is_used(emitted) -> None:
    response = _dflash_client(telemetry_model="qwen3.5-9b-8bit").post(
        "/v1/chat/completions", json=_BODY
    )
    assert response.status_code == 200, response.text
    assert [c["model"] for c in emitted] == ["qwen3.5-9b-8bit"]


def test_dflash_stream_normal_finish_emits_once(emitted) -> None:
    response = _dflash_client().post(
        "/v1/chat/completions", json={**_BODY, "stream": True}
    )
    assert response.status_code == 200, response.text
    assert response.text.rstrip().endswith("data: [DONE]")
    assert [(c["endpoint"], c["result"]) for c in emitted] == [
        ("/v1/chat/completions", "ok")
    ]


def test_dflash_failures_emit_no_ok(emitted) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("generation failed")

    client = _dflash_client(generate_fn=boom, stream_generate_fn=boom)
    assert client.post("/v1/chat/completions", json=_BODY).status_code >= 400
    stream = client.post("/v1/chat/completions", json={**_BODY, "stream": True})
    assert "data: [DONE]" in stream.text
    assert emitted == []


def test_dflash_stream_timeout_emits_no_ok(emitted, monkeypatch) -> None:
    import time

    def slow(*args, **kwargs):
        time.sleep(0.3)
        return iter([_chunk("a", 1)])

    from rapid_mlx.config import get_config

    get_config().default_timeout = 0.05
    client = _dflash_client(stream_generate_fn=slow, default_timeout=0.05)
    response = client.post("/v1/chat/completions", json={**_BODY, "stream": True})
    assert "timed out" in response.text
    assert emitted == []


def test_dflash_telemetry_failure_never_fails_request(monkeypatch) -> None:
    def boom(**kwargs):
        raise RuntimeError("telemetry down")

    monkeypatch.setattr("rapid_mlx.telemetry.inference.emit_completed_request", boom)
    response = _dflash_client().post("/v1/chat/completions", json=_BODY)
    assert response.status_code == 200, response.text


def _ddtree_client(monkeypatch) -> TestClient:
    from rapid_mlx.speculative.ddtree.runtime import DDTreeRuntime
    from rapid_mlx.speculative.ddtree.server import _build_app

    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "user: hi\nassistant:"
    tokenizer.encode.return_value = [1, 2, 3]
    target = MagicMock()
    target.tokenizer = tokenizer
    generator = MagicMock()
    generator.target = target
    result = SimpleNamespace(
        text="four",
        prompt_tokens=3,
        generation_tokens=2,
        output_tokens=[1, 2],
        num_input_tokens=3,
        num_output_tokens=2,
    )
    # The real helper builds an MLX array; stub it so this runs without MLX.
    monkeypatch.setattr(
        "rapid_mlx.speculative.ddtree.server._run_generate",
        lambda runtime, **kwargs: result,
    )
    runtime = DDTreeRuntime(
        generator=generator,
        main_model_repo="mlx-community/Qwen3.5-9B-8bit",
        drafter_repo="z-lab/Qwen3.5-9B-DFlash",
        speculative_tokens=16,
        tree_budget=24,
    )
    app = _build_app(
        runtime=runtime,
        served_model_name="qwen3.5-9b-8bit",
        default_max_tokens=16,
        cors_origins=["*"],
    )
    return TestClient(app, base_url="http://127.0.0.1")


def test_ddtree_non_stream_success_emits_once(emitted, monkeypatch) -> None:
    response = _ddtree_client(monkeypatch).post(
        "/v1/chat/completions",
        json=_BODY,
        headers={"User-Agent": "agent/1", "X-Rapid-Client": "desk"},
    )
    assert response.status_code == 200, response.text
    assert [(c["endpoint"], c["result"], c["caller_agent"]) for c in emitted] == [
        ("/v1/chat/completions", "ok", "agent/1")
    ]


def test_ddtree_telemetry_failure_never_fails_request(monkeypatch) -> None:
    def boom(**kwargs):
        raise RuntimeError("telemetry down")

    monkeypatch.setattr("rapid_mlx.telemetry.inference.emit_completed_request", boom)
    response = _ddtree_client(monkeypatch).post("/v1/chat/completions", json=_BODY)
    assert response.status_code == 200, response.text
