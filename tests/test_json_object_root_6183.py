"""#6183 — ``response_format={"type": "json_object"}`` must yield a JSON object.

The json_object contract is an object at the root. The chat route used to
constrain json_object with ``{"type": ["object", "array"]}``, so a prompt such
as "List three fruits as a JSON array." produced a top-level array that
clients reject. These tests pin the constraint, prompt fallback and
post-generation validation to an object root without loading a model.
"""

from __future__ import annotations

import pytest

from rapid_mlx.api.tool_calling import build_json_system_prompt, parse_json_output
from rapid_mlx.config import get_config
from tests.test_response_format_json_schema_strict import (
    _Engine,
    _make_client,
    _payload,
)

pytestmark = pytest.mark.requires_mlx

_OBJECT_ROOT = {"type": "object"}


def _json_object_payload(stream: bool) -> dict:
    payload = _payload(strict=False, stream=stream)
    payload["response_format"] = {"type": "json_object"}
    return payload


@pytest.mark.parametrize("stream", [False, True])
def test_guided_json_object_constrains_root_to_object(stream):
    engine = _Engine(guided_text='{"fruits": ["apple"]}')
    client = _make_client(engine)

    response = client.post("/v1/chat/completions", json=_json_object_payload(stream))

    assert response.status_code == 200, response.text
    assert len(engine.guided_calls) == 1
    assert engine.guided_calls[0]["json_schema"] == _OBJECT_ROOT


@pytest.mark.parametrize("stream", [False, True])
def test_reasoning_gated_json_object_constrains_root_to_object(monkeypatch, stream):
    from rapid_mlx.api import guided
    from rapid_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    class Tokenizer:
        def encode(self, text, **kwargs):
            return [7] if text == "</think>" else [1, 2]

        def decode(self, ids):
            return "</think>" if ids == [7] else "prompt"

    engine = _Engine(chat_text='<think>ok</think>{"fruits": ["apple"]}')
    engine.tokenizer = Tokenizer()
    client = _make_client(engine)
    cfg = get_config()
    cfg.no_thinking = False
    cfg.reasoning_parser_name = "qwen3"
    cfg.reasoning_parser = Qwen3ReasoningParser()
    schemas = []

    def build(tokenizer, schema, **kwargs):
        schemas.append(schema)
        return object()

    monkeypatch.setattr(guided, "build_json_schema_logits_processor", build)
    payload = _json_object_payload(stream)
    payload["enable_thinking"] = True

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200, response.text
    assert schemas == [_OBJECT_ROOT]


def test_fallback_instruction_asks_for_object():
    instruction = build_json_system_prompt({"type": "json_object"})
    assert "JSON object" in instruction


@pytest.mark.parametrize("text", ['["apple", "banana"]', "42", '"apple"'])
def test_parse_json_output_rejects_non_object_root(text):
    _, parsed, is_valid, error = parse_json_output(text, {"type": "json_object"})
    assert parsed is not None
    assert not is_valid
    assert "JSON object" in error


def test_parse_json_output_accepts_object_root():
    _, parsed, is_valid, error = parse_json_output(
        '{"fruits": ["apple"]}', {"type": "json_object"}
    )
    assert parsed == {"fruits": ["apple"]}
    assert is_valid
    assert error is None
