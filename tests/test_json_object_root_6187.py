"""#6187 — ``json_object`` yields an object root on /v1/responses and /v1/completions.

Chat completions constrains ``json_object`` to ``{"type": "object"}`` (#6183).
The Responses and legacy completions routes applied no constraint, so "List
three fruits as a JSON array." returned a top-level array. Both now attach the
same request-local grammar processor, best effort: when it cannot be built the
request still succeeds unconstrained. No model is loaded here.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rapid_mlx.api import guided
from rapid_mlx.config import get_config, reset_config
from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.middleware.exception_handlers import install_exception_handlers
from rapid_mlx.routes.completions import router as completions_router
from tests.test_response_format_json_schema_strict import (
    _Engine,
    _make_responses_client,
)

pytestmark = pytest.mark.requires_mlx

_OBJECT_ROOT = {"type": "object"}
_TEXT = '{"fruits": ["apple"]}'


class _Tokenizer:
    def __init__(self, atomic_end: bool = True):
        self._atomic_end = atomic_end

    def encode(self, text, **kwargs):
        return [7] if text == "</think>" and self._atomic_end else [1, 2]

    def decode(self, ids):
        return "</think>" if ids == [7] else "prompt"


@pytest.fixture
def limiter():
    """Disable the global rate limiter for the test and restore it after."""
    from rapid_mlx.middleware.auth import rate_limiter

    saved = (
        rate_limiter.enabled,
        rate_limiter.requests_per_minute,
        dict(rate_limiter._requests),
    )
    rate_limiter.enabled = False
    rate_limiter._requests.clear()
    yield rate_limiter
    rate_limiter.enabled, rate_limiter.requests_per_minute = saved[0], saved[1]
    rate_limiter._requests.clear()
    rate_limiter._requests.update(saved[2])


@pytest.fixture
def built(monkeypatch):
    """Record every processor build and hand back a distinct sentinel each time."""
    calls: list[dict] = []

    def build(tokenizer, schema, **kwargs):
        processor = object()
        calls.append({"schema": schema, "kwargs": kwargs, "processor": processor})
        return processor

    monkeypatch.setattr(guided, "build_json_schema_logits_processor", build)
    return calls


def _responses_body(stream: bool, **extra) -> dict:
    return {
        "model": "test-model",
        "input": "List three fruits as a JSON array.",
        "stream": stream,
        "text": {"format": {"type": "json_object"}},
        **extra,
    }


def _thinking_body(stream: bool) -> dict:
    # Pin thinking on: short prompts otherwise have it switched off.
    return _responses_body(stream, chat_template_kwargs={"enable_thinking": True})


def _responses_kwargs(engine, stream: bool) -> dict:
    calls = engine.stream_calls if stream else engine.chat_calls
    assert len(calls) == 1
    return calls[0]["kwargs"]


@pytest.mark.parametrize("stream", [False, True])
def test_responses_json_object_attaches_object_root_grammar(built, limiter, stream):
    engine = _Engine(chat_text=_TEXT)
    client = _make_responses_client(engine, limiter)

    response = client.post("/v1/responses", json=_responses_body(stream))

    assert response.status_code == 200, response.text
    assert [c["schema"] for c in built] == [_OBJECT_ROOT]
    assert built[0]["kwargs"] == {}
    kwargs = _responses_kwargs(engine, stream)
    assert kwargs["grammar_logits_processor"] is built[0]["processor"]
    assert engine.guided_calls == []  # never the strict path


@pytest.mark.parametrize("stream", [False, True])
def test_responses_json_object_waits_for_reasoning_end(built, limiter, stream):
    from rapid_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    engine = _Engine(chat_text=f"<think>ok</think>{_TEXT}")
    engine.tokenizer = _Tokenizer()
    client = _make_responses_client(engine, limiter)
    cfg = get_config()
    cfg.no_thinking = False
    cfg.reasoning_parser_name = "qwen3"
    cfg.reasoning_parser = Qwen3ReasoningParser()

    response = client.post("/v1/responses", json=_thinking_body(stream))

    assert response.status_code == 200, response.text
    assert built[0]["schema"] == _OBJECT_ROOT
    assert built[0]["kwargs"] == {"reasoning_end_id": 7}
    assert "grammar_logits_processor" in _responses_kwargs(engine, stream)


@pytest.mark.parametrize("stream", [False, True])
def test_responses_json_object_unconstrained_without_atomic_reasoning_end(
    built, limiter, stream
):
    from rapid_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    engine = _Engine(chat_text=f"<think>ok</think>{_TEXT}")
    engine.tokenizer = _Tokenizer(atomic_end=False)
    client = _make_responses_client(engine, limiter)
    cfg = get_config()
    cfg.no_thinking = False
    cfg.reasoning_parser_name = "qwen3"
    cfg.reasoning_parser = Qwen3ReasoningParser()

    response = client.post("/v1/responses", json=_thinking_body(stream))

    assert response.status_code == 200, response.text
    assert built == []
    assert "grammar_logits_processor" not in _responses_kwargs(engine, stream)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["none", "raises"])
def test_responses_json_object_still_succeeds_when_grammar_unavailable(
    monkeypatch, limiter, stream, failure
):
    def build(tokenizer, schema, **kwargs):
        if failure == "raises":
            raise RuntimeError("no llguidance")
        return None

    monkeypatch.setattr(guided, "build_json_schema_logits_processor", build)
    engine = _Engine(chat_text=_TEXT)
    client = _make_responses_client(engine, limiter)

    response = client.post("/v1/responses", json=_responses_body(stream))

    assert response.status_code == 200, response.text
    assert "grammar_logits_processor" not in _responses_kwargs(engine, stream)


@pytest.mark.parametrize("stream", [False, True])
def test_responses_tool_turn_and_plain_text_are_not_constrained(built, limiter, stream):
    tools = [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look something up.",
            "parameters": {"type": "object", "properties": {}},
        }
    ]
    for body in (
        _responses_body(stream, tools=tools),
        {"model": "test-model", "input": "hi", "stream": stream},
    ):
        engine = _Engine(chat_text=_TEXT)
        client = _make_responses_client(engine, limiter)
        response = client.post("/v1/responses", json=body)
        assert response.status_code == 200, response.text
        assert "grammar_logits_processor" not in _responses_kwargs(engine, stream)
    assert built == []


class _CompletionEngine:
    preserve_native_tool_format = False
    is_mllm = False
    supports_guided_generation = False
    tokenizer = None

    def __init__(self):
        self.calls: list[dict] = []

    def _output(self):
        return GenerationOutput(
            text=_TEXT,
            new_text=_TEXT,
            prompt_tokens=8,
            completion_tokens=6,
            finished=True,
            finish_reason="stop",
        )

    async def generate(self, prompt, **kwargs):
        self.calls.append(kwargs)
        return self._output()

    async def stream_generate(self, prompt, **kwargs):
        self.calls.append(kwargs)
        yield self._output()


def _completions_client(engine) -> TestClient:
    cfg = reset_config()
    cfg.engine = engine
    cfg.model_name = "test-model"
    cfg.model_registry = None
    cfg.no_thinking = True
    app = FastAPI()
    install_exception_handlers(app)
    app.include_router(completions_router)
    return TestClient(app)


@pytest.mark.parametrize("stream", [False, True])
def test_completions_json_object_attaches_one_grammar_per_prompt(built, stream):
    # A prompt array is only accepted without streaming.
    prompts = ["List three fruits as a JSON array."] + (
        [] if stream else ["Two colours."]
    )
    engine = _CompletionEngine()
    client = _completions_client(engine)

    response = client.post(
        "/v1/completions",
        json={
            "model": "test-model",
            "prompt": prompts,
            "stream": stream,
            "response_format": {"type": "json_object"},
        },
    )

    assert response.status_code == 200, response.text
    assert [c["schema"] for c in built] == [_OBJECT_ROOT] * len(prompts)
    used = [call["grammar_logits_processor"] for call in engine.calls]
    assert used == [c["processor"] for c in built]
    assert len(set(map(id, used))) == len(prompts)  # one reply's state each


@pytest.mark.parametrize("stream", [False, True])
def test_completions_without_json_object_is_not_constrained(built, stream):
    engine = _CompletionEngine()
    client = _completions_client(engine)

    response = client.post(
        "/v1/completions",
        json={"model": "test-model", "prompt": "hi", "stream": stream},
    )

    assert response.status_code == 200, response.text
    assert built == []
    assert "grammar_logits_processor" not in engine.calls[0]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["none", "raises"])
def test_completions_json_object_still_succeeds_when_grammar_unavailable(
    monkeypatch, stream, failure
):
    def build(*args, **kwargs):
        if failure == "raises":
            raise RuntimeError("no llguidance")
        return None

    monkeypatch.setattr(guided, "build_json_object_logits_processor", build)
    engine = _CompletionEngine()
    client = _completions_client(engine)

    response = client.post(
        "/v1/completions",
        json={
            "model": "test-model",
            "prompt": "List three fruits as a JSON array.",
            "stream": stream,
            "response_format": {"type": "json_object"},
        },
    )

    assert response.status_code == 200, response.text
    assert "grammar_logits_processor" not in engine.calls[0]


class _Parser:
    reasoning_end_str = "</think>"

    def __init__(self, **flags):
        for name, value in flags.items():
            setattr(self, name, value)


@pytest.mark.parametrize(
    "parser, thinking, starts_in_thinking, atomic_end, expected",
    [
        (None, None, False, True, {}),
        (None, None, True, True, None),  # prompt opens a thinking block
        (_Parser(), False, False, True, {}),
        (_Parser(), None, False, True, {"reasoning_end_id": 7}),
        (_Parser(), True, False, True, {"reasoning_end_id": 7}),
        (_Parser(), True, False, False, None),  # marker is not one token
        (_Parser(), False, False, False, None),  # not a plain close-tag parser
        (_Parser(implicit_reasoning_until_close=True), False, False, True, None),
        (_Parser(sanitize_when_thinking_disabled=True), False, False, True, None),
        (_Parser(sanitize_when_thinking_disabled=True), True, False, True, None),
    ],
)
def test_constraint_only_where_the_answer_position_is_unambiguous(
    built, parser, thinking, starts_in_thinking, atomic_end, expected
):
    processor = guided.build_json_object_logits_processor(
        _Tokenizer(atomic_end=atomic_end),
        reasoning_parser=parser,
        thinking=thinking,
        starts_in_thinking=starts_in_thinking,
    )

    if expected is None:
        assert processor is None
        assert built == []
    else:
        assert processor is built[0]["processor"]
        assert built[0]["schema"] == _OBJECT_ROOT
        assert built[0]["kwargs"] == expected
