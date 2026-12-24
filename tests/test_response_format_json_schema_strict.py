# SPDX-License-Identifier: Apache-2.0
"""H-06 — ``response_format.json_schema.strict=true`` enforcement contract.

Pins the systemic fix for v0.8 H-06:

* Pre-fix, ``strict=true`` was suggestion-only. The route injected the
  schema into the system prompt and let the engine emit unconstrained
  tokens. Any client built around ``chat.completions.parsed`` (the
  OpenAI SDK structured-output helper) silently received schema
  violations.

* Post-fix, ``strict=true`` activates llguidance-backed constrained
  decoding via ``engine.generate_with_schema`` (the same path
  ``stream=true`` already used for ``json_schema`` requests). When the
  ``[guided]`` extra is missing, the route 400s with a canonical OpenAI-
  shape envelope that names the install hint instead of degrading to
  unconstrained output.

* The route also bumps two Prometheus counters surfaced via
  ``/metrics``: ``rapid_mlx_response_format_strict_total`` for every
  admitted strict request, and ``rapid_mlx_response_format_strict_violations_total``
  for any post-decode ``jsonschema.validate`` rejection (smoke alarm —
  llguidance should make this unreachable).

The contract surfaces:

  * ``strict=true`` + guided available → constrained decoding
  * ``strict=true`` + guided absent     → 400 with H-17 envelope shape
  * ``strict=false`` (or absent)        → prompt-injection fallthrough
  * Streaming + non-streaming           → same gating + counter behaviour
"""

from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.requires_mlx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rapid_mlx.api import response_format_metrics
from rapid_mlx.api.tool_calling import (
    is_strict_json_schema,
    validate_output_against_schema,
)
from rapid_mlx.config import get_config, reset_config
from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.middleware.exception_handlers import install_exception_handlers
from rapid_mlx.routes.chat import router as chat_router
from rapid_mlx.routes.metrics import router as metrics_router

# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


_VALID_SCHEMA = {
    "type": "object",
    "properties": {
        "value": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    "required": ["value"],
    "additionalProperties": False,
}


_VALID_PAYLOAD = json.dumps({"value": 42})
_INVALID_PAYLOAD_PROSE = "Sure! Here you go: " + json.dumps({"value": 42})
_INVALID_PAYLOAD_WRONG_KEY = json.dumps({"number": 42})
_INVALID_PAYLOAD_OUT_OF_RANGE = json.dumps({"value": 200})


class _Engine:
    """Mock engine that returns a fixed buffered response.

    Tracks calls so tests can assert whether the route dispatched to
    ``generate_with_schema`` (constrained) or ``chat``/``stream_chat``
    (unconstrained).
    """

    preserve_native_tool_format = False
    is_mllm = False
    tokenizer = None

    def __init__(
        self,
        *,
        supports_guided: bool = True,
        guided_text: str = _VALID_PAYLOAD,
        chat_text: str = _VALID_PAYLOAD,
        guided_raises: Exception | None = None,
    ):
        # Property assignment is required because BaseEngine declares
        # ``supports_guided_generation`` as a property — overriding on
        # an instance is fine for a duck-typed mock.
        self.supports_guided_generation = supports_guided
        self._guided_text = guided_text
        self._chat_text = chat_text
        # ``guided_raises``: when set, ``generate_with_schema`` raises
        # this exception instead of returning a buffered output. Used
        # by codex r6 BLOCKING tests to prove the strict path refuses
        # to fall back to unconstrained generation on guided-engine
        # failure.
        self._guided_raises = guided_raises
        self.guided_calls: list[dict] = []
        self.chat_calls: list[dict] = []
        self.stream_calls: list[dict] = []

    def build_prompt(self, messages, tools=None, enable_thinking=None):
        return "PROMPT"

    async def generate_with_schema(self, *, messages, json_schema, **kwargs):
        self.guided_calls.append(
            {"messages": messages, "json_schema": json_schema, "kwargs": kwargs}
        )
        if self._guided_raises is not None:
            raise self._guided_raises
        return GenerationOutput(
            text=self._guided_text,
            new_text=self._guided_text,
            prompt_tokens=4,
            completion_tokens=5,
            finished=True,
            finish_reason="stop",
            channel=None,
        )

    async def chat(self, *, messages, **kwargs):
        self.chat_calls.append({"messages": messages, "kwargs": kwargs})
        return GenerationOutput(
            text=self._chat_text,
            new_text=self._chat_text,
            prompt_tokens=4,
            completion_tokens=5,
            finished=True,
            finish_reason="stop",
            channel=None,
        )

    async def stream_chat(self, messages, **kwargs):
        self.stream_calls.append({"messages": messages, "kwargs": kwargs})
        yield GenerationOutput(
            text=self._chat_text,
            new_text=self._chat_text,
            prompt_tokens=4,
            completion_tokens=5,
            finished=True,
            finish_reason="stop",
            channel=None,
        )


def _make_client(engine: _Engine) -> TestClient:
    """Build a TestClient mounting both the chat router and /metrics."""
    cfg = reset_config()
    cfg.engine = engine
    cfg.model_name = "test-model"
    cfg.model_registry = None
    cfg.no_thinking = True

    app = FastAPI()
    install_exception_handlers(app)
    app.include_router(chat_router)
    app.include_router(metrics_router)
    return TestClient(app)


@pytest.fixture(autouse=True)
def _reset_metrics_between_tests():
    """Counters are process-local — tests would otherwise pollute each other."""
    response_format_metrics.reset_for_tests()
    yield
    response_format_metrics.reset_for_tests()


# ---------------------------------------------------------------------------
# Unit-level: is_strict_json_schema + validate_output_against_schema
# ---------------------------------------------------------------------------


def test_is_strict_json_schema_recognizes_dict_payloads():
    """Pure-helper unit: the strict flag must be detected on dict and
    typed-model shapes alike. ``extract_json_schema_for_guided`` already
    handles both arms; this helper must agree."""
    rf_strict = {
        "type": "json_schema",
        "json_schema": {"name": "X", "schema": _VALID_SCHEMA, "strict": True},
    }
    rf_non_strict = {
        "type": "json_schema",
        "json_schema": {"name": "X", "schema": _VALID_SCHEMA, "strict": False},
    }
    rf_no_strict_field = {
        "type": "json_schema",
        "json_schema": {"name": "X", "schema": _VALID_SCHEMA},
    }
    assert is_strict_json_schema(rf_strict) is True
    assert is_strict_json_schema(rf_non_strict) is False
    assert is_strict_json_schema(rf_no_strict_field) is False
    assert is_strict_json_schema({"type": "json_object"}) is False
    assert is_strict_json_schema({"type": "text"}) is False
    assert is_strict_json_schema(None) is False


def test_is_strict_json_schema_rejects_truthy_non_true_strict_values():
    """Codex r1 NIT: a malformed payload like ``"strict": "false"``
    is truthy under ``bool()`` but is clearly NOT a strict=true
    intent. We require identity-True so the dict arm matches the
    typed-model arm's semantics (Pydantic coerces strings/None to
    bool there) and a client that fat-fingers the strict value
    fails closed (opts INTO suggestion-only) rather than failing
    open (silent enforcement)."""
    # Strings are truthy under bool() but must NOT enable strict mode.
    rf_strict_str_false = {
        "type": "json_schema",
        "json_schema": {"name": "X", "schema": _VALID_SCHEMA, "strict": "false"},
    }
    rf_strict_str_yes = {
        "type": "json_schema",
        "json_schema": {"name": "X", "schema": _VALID_SCHEMA, "strict": "yes"},
    }
    rf_strict_one = {
        "type": "json_schema",
        "json_schema": {"name": "X", "schema": _VALID_SCHEMA, "strict": 1},
    }
    assert is_strict_json_schema(rf_strict_str_false) is False
    assert is_strict_json_schema(rf_strict_str_yes) is False
    assert is_strict_json_schema(rf_strict_one) is False


def test_validate_output_against_schema_accepts_valid_json():
    """Post-decode helper must accept output that parses + validates."""
    ok, err = validate_output_against_schema(_VALID_PAYLOAD, _VALID_SCHEMA)
    assert ok is True
    assert err is None


def test_validate_output_against_schema_rejects_prose_wrapped_json():
    """Prose-wrapped JSON must fail (no JSON parser fallback)."""
    ok, err = validate_output_against_schema(_INVALID_PAYLOAD_PROSE, _VALID_SCHEMA)
    assert ok is False
    assert err is not None
    assert "invalid JSON" in err


def test_validate_output_against_schema_rejects_schema_violation():
    """Schema violations must be flagged separately from JSON parse errors."""
    ok, err = validate_output_against_schema(_INVALID_PAYLOAD_WRONG_KEY, _VALID_SCHEMA)
    assert ok is False
    assert err is not None
    assert "schema violation" in err


def test_validate_output_against_schema_rejects_out_of_range_integer():
    """Numeric bounds violations must surface as schema violations."""
    ok, err = validate_output_against_schema(
        _INVALID_PAYLOAD_OUT_OF_RANGE, _VALID_SCHEMA
    )
    assert ok is False
    assert "schema violation" in (err or "")


def test_validate_output_against_schema_rejects_empty_output():
    """Empty text must NOT be silently passed through as valid."""
    ok, err = validate_output_against_schema("", _VALID_SCHEMA)
    assert ok is False
    assert err == "empty output"


# ---------------------------------------------------------------------------
# Route-level: strict=true + guided available
# ---------------------------------------------------------------------------


def _payload(*, strict: bool, stream: bool = False) -> dict:
    return {
        "model": "test-model",
        "stream": stream,
        "max_tokens": 64,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Pick a number between 1 and 100"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "NumberOnly",
                "schema": _VALID_SCHEMA,
                "strict": strict,
            },
        },
    }


def test_strict_true_guided_available_non_streaming_routes_to_constrained():
    """Non-stream strict=true + llguidance available → guided path used."""
    engine = _Engine(supports_guided=True, guided_text=_VALID_PAYLOAD)
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 200, resp.text

    # The guided path must have been hit; the unconstrained chat path
    # must not be the primary dispatch when llguidance is available.
    assert len(engine.guided_calls) == 1, (
        f"expected 1 guided call, got {len(engine.guided_calls)} "
        f"(chat_calls={len(engine.chat_calls)})"
    )
    # The schema passed to llguidance must be the raw user schema —
    # un-wrapped from ``response_format`` so llguidance can interpret
    # ``$defs``/``$ref``/``additionalProperties:false`` natively (PR #419).
    assert engine.guided_calls[0]["json_schema"] == _VALID_SCHEMA
    assert engine.guided_calls[0]["kwargs"]["raise_on_failure"] is True

    # The strict counter must have ticked exactly once.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    # No violation expected for a valid response.
    assert snap["strict_violations_total"] == 0


def test_strict_true_guided_available_streaming_routes_to_constrained():
    """Stream strict=true + llguidance available → guided streaming path."""
    engine = _Engine(supports_guided=True, guided_text=_VALID_PAYLOAD)
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=True, stream=True))
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")

    assert len(engine.guided_calls) == 1
    assert engine.stream_calls == []
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 0


@pytest.mark.parametrize(
    "valid_payload",
    [json.dumps({"value": v}) for v in [1, 2, 7, 13, 42, 50, 73, 88, 99, 100]],
)
def test_strict_true_responses_validate_for_10_distinct_valid_payloads(valid_payload):
    """10-prompt sweep: every response the route admits MUST validate
    against the schema when llguidance is in play.

    This is the contract-level pin: H-06 fix means even when the model
    would normally drift, the guided path produces output that
    ``jsonschema.validate`` accepts. The mock engine here returns
    schema-valid text; the real-server reproducer in the PR description
    runs the same shape against a live MLX model.
    """
    engine = _Engine(supports_guided=True, guided_text=valid_payload)
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    text = body["choices"][0]["message"]["content"]
    parsed = json.loads(text)
    from jsonschema import validate

    validate(instance=parsed, schema=_VALID_SCHEMA)


# ---------------------------------------------------------------------------
# Route-level: strict=true + guided UNavailable → canonical 400
# ---------------------------------------------------------------------------


def test_strict_true_guided_unavailable_returns_422_on_violation_non_streaming():
    """R12-4 — pre-R12-4 ``[guided]`` missing returned 400
    ``guided_extra_required`` and broke pydantic-ai. Post-R12-4 the
    request runs UNCONSTRAINED via ``engine.chat`` (no llguidance),
    the route then validates the output against the schema and
    surfaces 422 with a structured ``json_schema_violation``
    envelope when validation fails after one repair retry.

    This test uses ``chat_text`` that violates the schema; both the
    initial generation and the repair retry will return the same
    invalid body, so the route must 422.
    """
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
    )
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 422, resp.text
    body = resp.json()

    assert "error" in body
    err = body["error"]
    assert err["type"] == "validation_error"
    assert err["code"] == "json_schema_violation"
    assert err["param"] == "response_format.json_schema"
    # Structured envelope so SDKs (pydantic-ai) can decode the failing
    # path programmatically.
    details = err["details"]
    assert details["attempts"] == 2  # initial + repair
    assert details["reason"] == "schema_violation"
    assert details["failing_path"] == "/value"
    assert "maximum" in details["expected"]

    # The chat path WAS invoked twice — once initially, once for the
    # repair retry. Guided path is NEVER hit on a non-guided engine.
    assert engine.guided_calls == []
    assert len(engine.chat_calls) == 2

    # Counter still ticks for traffic shape AND violation surfacing.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 1
    assert snap["strict_repairs_attempted_total"] == 1
    assert snap["strict_repairs_succeeded_total"] == 0


def test_strict_mllm_processor_fail_open_still_validates_response(monkeypatch):
    """A request-local matcher failure cannot weaken ``strict=true``."""
    from rapid_mlx.api import guided
    from rapid_mlx.routes import chat as chat_route

    marker = object()
    budget = object()
    monkeypatch.setattr(
        guided,
        "build_json_schema_logits_processor",
        lambda _tokenizer, _schema: marker,
    )
    monkeypatch.setattr(
        chat_route,
        "_build_reasoning_budget_processor",
        lambda *_args, **_kwargs: budget,
    )
    engine = _Engine(supports_guided=False, chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE)
    engine.is_mllm = True
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=True))

    assert resp.status_code == 422, resp.text
    assert resp.json()["error"]["code"] == "json_schema_violation"
    assert len(engine.chat_calls) == 2
    assert engine.chat_calls[0]["kwargs"]["grammar_logits_processor"] is marker
    assert "reasoning_budget_logits_processor" not in engine.chat_calls[0]["kwargs"]
    assert "grammar_logits_processor" not in engine.chat_calls[1]["kwargs"]
    assert "reasoning_budget_logits_processor" not in engine.chat_calls[1]["kwargs"]


def test_strict_true_guided_unavailable_returns_200_when_initial_output_valid():
    """R12-4 happy-path — strict+no-guided + initial output valid →
    200 with the validated body (no repair retry needed)."""
    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 200, resp.text
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 0
    assert snap["strict_repairs_attempted_total"] == 0
    # Only the initial chat call should fire; no repair retry needed.
    assert len(engine.chat_calls) == 1


def test_strict_true_guided_unavailable_repair_succeeds_returns_200():
    """R12-4 — first attempt invalid → repair attempt valid → 200 with
    repaired body. Pins the counter pair (attempts + successes both
    tick exactly once) and verifies the repair message carries the
    failure hint."""

    class _RepairingEngine(_Engine):
        """Returns invalid on first call, valid on every subsequent call.

        We detect the repair turn by call-index, NOT by message count —
        the route's prompt-injection helper adds a system message before
        the initial generation, so the FIRST call already has multiple
        messages. Counting calls is unambiguous.
        """

        def __init__(self):
            super().__init__(supports_guided=False)
            self.chat_text_first = _INVALID_PAYLOAD_OUT_OF_RANGE
            self.chat_text_repair = _VALID_PAYLOAD

        async def chat(self, *, messages, **kwargs):
            is_repair = len(self.chat_calls) > 0
            self.chat_calls.append({"messages": messages, "kwargs": kwargs})
            return GenerationOutput(
                text=self.chat_text_repair if is_repair else self.chat_text_first,
                new_text=self.chat_text_repair if is_repair else self.chat_text_first,
                prompt_tokens=4,
                completion_tokens=5,
                finished=True,
                finish_reason="stop",
                channel=None,
            )

    engine = _RepairingEngine()
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 200, resp.text
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 0
    assert snap["strict_repairs_attempted_total"] == 1
    assert snap["strict_repairs_succeeded_total"] == 1
    assert len(engine.chat_calls) == 2
    # Repair call must have the structured hint in its messages.
    repair_messages = engine.chat_calls[1]["messages"]
    assert any(
        m.get("role") == "system" and "REPAIR" in (m.get("content") or "").upper()
        for m in repair_messages
    )
    # Codex r2 #3: the response's reported token usage MUST aggregate
    # both attempts. Each ``_Engine.chat`` call reports
    # prompt_tokens=4 + completion_tokens=5, so the final response
    # should bill prompt_tokens=8 + completion_tokens=10.
    body = resp.json()
    usage = body["usage"]
    assert usage["prompt_tokens"] == 8, (
        f"repair-success path must aggregate prompt tokens (got {usage})"
    )
    assert usage["completion_tokens"] == 10, (
        f"repair-success path must aggregate completion tokens (got {usage})"
    )


def test_strict_true_guided_unavailable_disable_flag_skips_enforcement(monkeypatch):
    """R12-4 escape hatch — ``RAPID_MLX_STRICT_JSON_SCHEMA=off`` restores
    the pre-R12-4 silent-pass-through behavior. Schema-violating output
    is returned as 200 (legacy compat) instead of 422."""
    monkeypatch.setenv("RAPID_MLX_STRICT_JSON_SCHEMA", "off")
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
    )
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 200, resp.text
    # Counter still ticks (operator observability) but no violation or
    # repair attempt — the disable flag short-circuits enforcement.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 0
    assert snap["strict_repairs_attempted_total"] == 0


def test_strict_true_guided_unavailable_repair_engine_failure_returns_502():
    """Codex r1 #3 — a non-timeout exception from ``engine.chat``
    during the REPAIR turn is a server-side failure, NOT a client
    schema-violation. Pre-fix the route swallowed the exception
    and surfaced 422 ``json_schema_violation`` using the ORIGINAL
    validation failure, misleading the client. Post-fix the route
    raises 502 ``strict_repair_engine_failure`` with the original
    validation context preserved in ``details.initial_failure``.
    """

    class _EngineThatBreaksOnRepair(_Engine):
        async def chat(self, *, messages, **kwargs):
            is_repair = len(self.chat_calls) > 0
            self.chat_calls.append({"messages": messages, "kwargs": kwargs})
            if is_repair:
                raise RuntimeError("simulated engine wedge during repair")
            return GenerationOutput(
                text=_INVALID_PAYLOAD_OUT_OF_RANGE,
                new_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
                prompt_tokens=4,
                completion_tokens=5,
                finished=True,
                finish_reason="stop",
                channel=None,
            )

    engine = _EngineThatBreaksOnRepair(supports_guided=False)
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 502, resp.text
    body = resp.json()
    assert body["error"]["code"] == "strict_repair_engine_failure"
    assert body["error"]["type"] == "api_error"
    # Initial failure context preserved.
    assert body["error"]["details"]["initial_failure"]["reason"] == "schema_violation"
    assert body["error"]["details"]["repair_exception"] == "RuntimeError"


def test_strict_true_guided_unavailable_repair_disable_flag_skips_retry(monkeypatch):
    """R12-4 — ``RAPID_MLX_STRICT_JSON_SCHEMA_REPAIR=off`` disables ONLY
    the repair retry; the post-decode validation + 422 envelope still
    fires (strict mode stays a hard contract; only the retry is
    skipped). One chat call (no retry) then 422."""
    monkeypatch.setenv("RAPID_MLX_STRICT_JSON_SCHEMA_REPAIR", "off")
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
    )
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["error"]["code"] == "json_schema_violation"
    assert body["error"]["details"]["attempts"] == 1
    assert len(engine.chat_calls) == 1
    snap = response_format_metrics.snapshot()
    assert snap["strict_repairs_attempted_total"] == 0


def _parse_sse_events(body: str) -> list[dict]:
    """Parse an SSE response body into a list of ``{event, data}`` dicts.

    Each SSE event is a blank-line-separated block; within a block,
    ``event:`` and ``data:`` lines accumulate the named event type
    and the data payload respectively. The ``data:`` field is left
    as-is (string) so the caller can choose between JSON-decoding and
    sentinel matching (``[DONE]``). The ``event`` field defaults to
    the SSE-spec ``"message"`` when no ``event:`` line is present.

    Codex r2 #4: pre-fix the streaming tests grepped the full body
    for substrings, so an envelope landing AFTER an already-success
    ``stop`` chunk OR encoded as a non-named SSE event would still
    pass. Parsing the frames in order lets us assert (a) the
    violation chunk is the FIRST finish_reason the client sees,
    (b) the error envelope is wired as a named ``event:
    chat.completion.error`` block, and (c) ``[DONE]`` arrives last.
    """
    events: list[dict] = []
    current: dict[str, str] = {}
    for raw_line in body.split("\n"):
        line = raw_line.rstrip("\r")
        if line == "":
            if current:
                # Default event type per SSE spec.
                current.setdefault("event", "message")
                events.append(current)
                current = {}
            continue
        if line.startswith("event: "):
            current["event"] = line[len("event: ") :]
        elif line.startswith("data: "):
            # Multi-line data lines are joined with "\n" per spec.
            payload = line[len("data: ") :]
            if "data" in current:
                current["data"] = current["data"] + "\n" + payload
            else:
                current["data"] = payload
    if current:
        current.setdefault("event", "message")
        events.append(current)
    return events


def test_strict_true_guided_unavailable_streaming_emits_violation_finish():
    """R12-4 streaming variant — the unconstrained stream is emitted
    as usual; on validation failure the wrapper REPLACES the upstream
    terminal ``finish_reason="stop"`` chunk with ``finish_reason="json_schema_violation"``
    and emits the 422-shaped envelope as a SINGLE named SSE event
    (``event: chat.completion.error\\ndata: ...``) before ``[DONE]``.

    The parsed-frames assertions pin:
        * the FIRST finish_reason a client sees on a violating
          response is ``json_schema_violation`` (NOT a leading
          ``stop`` chunk that lets the client finalize early);
        * the error envelope appears as a named SSE event exactly
          once — codex r5 #1 explicitly rejected the prior
          double-emit (named + plain-data) because a client that
          consumes both forms would handle the same terminal error
          twice;
        * ``[DONE]`` arrives last so the wire envelope still closes.
    """
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
    )
    client = _make_client(engine)

    resp = client.post(
        "/v1/chat/completions",
        json=_payload(strict=True, stream=True),
    )
    assert resp.status_code == 200, resp.text  # SSE wire is 200; body carries the error
    events = _parse_sse_events(resp.text)

    # The body MUST end with [DONE].
    assert events, "no SSE events parsed from body"
    assert events[-1]["data"] == "[DONE]", (
        f"final SSE event must be [DONE], got {events[-1]}"
    )

    # Codex r2 #1: the FIRST finish_reason the client encounters
    # MUST be ``json_schema_violation``. A leading ``stop`` chunk
    # would let spec-compliant clients finalize on success and miss
    # the violation entirely.
    first_finish_reason = None
    for ev in events:
        data = ev.get("data", "")
        if data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        for ch in payload.get("choices") or []:
            if isinstance(ch, dict) and ch.get("finish_reason"):
                first_finish_reason = ch["finish_reason"]
                break
        if first_finish_reason is not None:
            break
    assert first_finish_reason == "json_schema_violation", (
        f"first finish_reason was {first_finish_reason!r}, expected "
        f"json_schema_violation. The upstream terminal chunk leaked through."
    )

    # Codex r5 #1: the envelope MUST be emitted as a SINGLE named SSE
    # event (``event: chat.completion.error\ndata: <json>``) — NOT
    # also as a separate plain ``data: <json>`` line. A prior
    # iteration emitted both; clients that read both named events AND
    # plain data lines would then handle the same terminal error
    # twice. Per SSE spec the ``event: chat.completion.error`` form
    # is parsed as one message event by both EventSource (dispatched
    # to the named listener) AND plain-line consumers like the OpenAI
    # SDK or curl (who ignore the ``event:`` field and consume the
    # ``data:`` payload).
    named_error_events = [
        ev for ev in events if ev.get("event") == "chat.completion.error"
    ]
    assert len(named_error_events) == 1, (
        f"expected EXACTLY ONE named `event: chat.completion.error` SSE "
        f"block; got {len(named_error_events)}. A double-emit causes "
        f"clients reading both named events AND plain data: lines to "
        f"double-count the terminal error."
    )
    err_payload = json.loads(named_error_events[0]["data"])
    assert err_payload["error"]["code"] == "json_schema_violation"
    assert err_payload["object"] == "chat.completion.error"

    # Codex r5 #1 negative-pin: there must be NO plain-data envelope
    # carrying the ``chat.completion.error`` object. The error event
    # is single-emit, named-only.
    plain_data_error_count = 0
    for ev in events:
        if ev.get("event") != "message":
            continue
        data = ev.get("data", "")
        if data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if (
            isinstance(payload, dict)
            and payload.get("object") == "chat.completion.error"
        ):
            plain_data_error_count += 1
    assert plain_data_error_count == 0, (
        f"found {plain_data_error_count} plain-data `chat.completion.error` "
        f"envelopes — codex r5 #1 banned this double-emit. The error event "
        f"must be the named form only."
    )

    # On streaming we do NOT run repair retry — no attempt counter
    # increment.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 1
    assert snap["strict_repairs_attempted_total"] == 0


def test_strict_true_guided_unavailable_streaming_happy_path_passes_through():
    """R12-4 streaming variant happy path — when validation passes,
    the wrapper releases the held upstream terminal chunk in order
    (``finish_reason="stop"``) and emits ``[DONE]``. No
    ``json_schema_violation`` chunk and no ``chat.completion.error``
    envelope must leak through."""
    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    client = _make_client(engine)

    resp = client.post(
        "/v1/chat/completions",
        json=_payload(strict=True, stream=True),
    )
    assert resp.status_code == 200, resp.text
    events = _parse_sse_events(resp.text)
    # No violation chunk and no error event must appear.
    body_text = resp.text
    assert "json_schema_violation" not in body_text
    assert "chat.completion.error" not in body_text
    # The last non-DONE event must carry finish_reason="stop".
    assert events[-1]["data"] == "[DONE]"
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 0


def test_strict_true_streaming_violation_preserves_usage_chunk():
    """Codex r6 #2 — a strict-streaming request that asked for
    ``stream_options.include_usage=true`` MUST receive the trailing
    usage chunk even on a json_schema_violation. The generation
    actually consumed tokens before the validator's verdict landed;
    silently dropping the usage chunk on failure leaves billing /
    observability clients blind to those tokens exactly when they
    most want to reconcile.

    A prior iteration deliberately dropped the held usage chunk on
    failure (codex r5 NIT, promoted to BLOCKING in r6). The fix:
    emit the held usage chunk AFTER the violation+error frames and
    BEFORE [DONE], same as the happy-path order.
    """
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
    )
    client = _make_client(engine)

    body = _payload(strict=True, stream=True)
    body["stream_options"] = {"include_usage": True}
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 200, resp.text
    events = _parse_sse_events(resp.text)
    assert events[-1]["data"] == "[DONE]"

    # Scan all events for a usage-carrying chunk. The upstream
    # streamer emits ``{... "usage": {...}, "choices": []}`` as the
    # final pre-[DONE] chunk when ``include_usage`` is set.
    usage_chunks = []
    for ev in events:
        data = ev.get("data", "")
        if data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("usage"):
            usage_chunks.append(payload)
    assert usage_chunks, (
        "no usage chunk emitted on a failed strict generation; "
        "clients using stream_options.include_usage lose token accounting."
    )
    # The usage chunk carries real token counts (NOT zeros) — pre-fix
    # the test would have failed at "no usage chunk" instead of here,
    # but pin this too so a future regression that emits a zero-usage
    # chunk shape doesn't silently pass.
    final_usage = usage_chunks[-1]["usage"]
    # The mock engine emits prompt=4 + completion=5; just pin "non-zero".
    assert (
        final_usage.get("prompt_tokens", 0) > 0
        or final_usage.get("completion_tokens", 0) > 0
    ), f"usage chunk emitted but all-zero: {final_usage}"


def test_strict_true_streaming_emits_done_even_without_upstream_done():
    """Codex r6 #1 — the strict-streaming wrapper MUST emit the
    terminal ``[DONE]`` sentinel UNCONDITIONALLY, regardless of
    whether the upstream generator ever produced it. A pre-fix
    iteration gated the emission on ``saw_done``; an upstream that
    exited mid-flight (engine crash, disconnect) or any future
    upstream that omits the sentinel would leave the SSE stream
    open from the client's perspective, causing UI hangs.

    Test strategy: build a fake stream_chat_completion that emits
    one content chunk + one terminal chunk + NO [DONE], then verify
    the wrapper still emits [DONE] last.
    """
    import json as _json

    from rapid_mlx.routes import chat as chat_module

    async def _fake_stream(engine, messages, request, **kwargs):
        response_id = kwargs.get("response_id", "chatcmpl-test")
        created = kwargs.get("created", 0)
        # Content delta
        yield (
            "data: "
            + _json.dumps(
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": _VALID_PAYLOAD},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            + "\n\n"
        )
        # Terminal chunk
        yield (
            "data: "
            + _json.dumps(
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            + "\n\n"
        )
        # NB: NO [DONE] — simulate a misbehaving upstream.

    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    # Run the strict-postgen helper directly so we have full
    # control over the upstream stream shape.
    from rapid_mlx.api.models import ChatCompletionRequest

    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    json_schema = {
        "type": "object",
        "properties": {"value": {"type": "integer", "minimum": 0, "maximum": 100}},
        "required": ["value"],
        "additionalProperties": False,
    }

    import asyncio

    async def _run():
        # Monkey-patch the inner stream_chat_completion that the
        # strict-postgen helper delegates to.
        orig = chat_module.stream_chat_completion
        chat_module.stream_chat_completion = _fake_stream
        try:
            chunks = []
            async for c in chat_module.stream_chat_completion_strict_postgen(
                engine, [{"role": "user", "content": "hi"}], request, json_schema
            ):
                chunks.append(c)
            return chunks
        finally:
            chat_module.stream_chat_completion = orig

    chunks = asyncio.run(_run())
    body = "".join(chunks)
    # The wrapper MUST have emitted [DONE] even though the fake
    # upstream did not.
    assert "data: [DONE]" in body, (
        "strict-streaming wrapper omitted terminal [DONE] when upstream "
        "did not emit it; spec-compliant clients will hang."
    )
    # And [DONE] must be the LAST line (modulo trailing whitespace).
    stripped = body.rstrip()
    assert stripped.endswith("data: [DONE]"), (
        f"expected body to end with `data: [DONE]`, got tail: {stripped[-200:]!r}"
    )


def test_strict_true_streaming_emits_done_on_upstream_raise():
    """Codex r7 #1 — when the upstream generator RAISES mid-stream
    (engine crash, runtime exception, etc.), the wrapper must
    STILL emit ``[DONE]`` so clients don't hang on a truncated
    stream. The pre-fix code had no ``try/finally`` around the
    upstream ``async for`` loop, so an exception would propagate
    out of the async generator and skip the unconditional ``[DONE]``
    emission entirely.

    Additionally pins: the wrapper emits a structured
    ``upstream_error`` envelope BEFORE ``[DONE]`` so the client
    sees WHY the stream ended early (not just a silent close).
    """
    import json as _json

    from rapid_mlx.routes import chat as chat_module

    async def _raising_stream(engine, messages, request, **kwargs):
        response_id = kwargs.get("response_id", "chatcmpl-test")
        created = kwargs.get("created", 0)
        # Emit one content chunk, THEN raise — exercises the
        # "raised mid-stream after partial output" path that the
        # try/finally has to cover.
        yield (
            "data: "
            + _json.dumps(
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": '{"val'},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            + "\n\n"
        )
        raise RuntimeError("simulated engine crash")

    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    from rapid_mlx.api.models import ChatCompletionRequest

    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    json_schema = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
    }

    import asyncio

    async def _run():
        orig = chat_module.stream_chat_completion
        chat_module.stream_chat_completion = _raising_stream
        try:
            chunks = []
            async for c in chat_module.stream_chat_completion_strict_postgen(
                engine, [{"role": "user", "content": "hi"}], request, json_schema
            ):
                chunks.append(c)
            return chunks
        finally:
            chat_module.stream_chat_completion = orig

    chunks = asyncio.run(_run())
    body = "".join(chunks)

    # The wrapper MUST emit [DONE] even though the upstream raised.
    assert "data: [DONE]" in body, (
        "wrapper omitted [DONE] after upstream raise; clients will "
        "hang on truncated stream."
    )
    # [DONE] must be the LAST line.
    assert body.rstrip().endswith("data: [DONE]"), (
        f"expected body to end with [DONE]; tail: {body[-200:]!r}"
    )
    # The structured upstream-error envelope MUST appear BEFORE [DONE]
    # so clients can decode the failure reason.
    assert "strict_stream_upstream_error" in body, (
        "wrapper did not emit upstream_error envelope on upstream raise; "
        "clients receive a silent close with no structured reason."
    )
    assert "chat.completion.error" in body, (
        "wrapper did not emit the named SSE error event on upstream raise."
    )
    # Position check: the error envelope must come BEFORE [DONE].
    err_idx = body.find("strict_stream_upstream_error")
    done_idx = body.find("data: [DONE]")
    assert err_idx < done_idx, (
        "upstream-error envelope must precede [DONE]; "
        f"err at {err_idx}, [DONE] at {done_idx}"
    )
    # Codex r12 #2: the SSE payload MUST NOT leak ``str(upstream_raised)``
    # — it can carry file paths, type details, env values from the
    # inference stack to external callers. We wire ONLY the
    # exception_type (coarse public identifier) and the
    # response_id. The full exception string was already logged
    # server-side in the except arm. Pin: the simulated upstream
    # message "simulated engine crash" MUST NOT appear in the
    # client-visible body.
    assert "simulated engine crash" not in body, (
        "upstream_raised exception message leaked into client-visible "
        "SSE payload; this is an info-leak vector. Wire only "
        "exception_type + response_id."
    )
    # But the exception TYPE name (coarse, public-shape) IS exposed
    # so clients can branch on it.
    assert "RuntimeError" in body
    # And the response_id is exposed for client/server correlation.
    assert "response_id" in body


def test_strict_true_streaming_propagates_cancelled_error():
    """Codex r8 #1 — client-disconnect / cooperative cancellation
    arrives as ``asyncio.CancelledError``. The strict-streaming
    wrapper MUST re-raise instead of swallowing it, otherwise:
      (a) the engine keeps generating tokens for a client who is
          already gone (wasted compute + held GPU slot);
      (b) the wrapper tries to yield bytes into a closed pipe and
          raises again from inside ``finally``, masking the original
          cancellation.

    Pre-fix the wrapper used ``except BaseException``, which
    silently captured CancelledError and dropped into the
    error-emission path. This test pins the fix by injecting an
    upstream that raises CancelledError mid-stream and asserting the
    wrapper re-raises it (no [DONE], no error envelope).
    """
    import json as _json

    from rapid_mlx.routes import chat as chat_module

    async def _cancelling_stream(engine, messages, request, **kwargs):
        response_id = kwargs.get("response_id", "chatcmpl-test")
        created = kwargs.get("created", 0)
        yield (
            "data: "
            + _json.dumps(
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "x"},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            + "\n\n"
        )
        raise asyncio.CancelledError()

    import asyncio

    from rapid_mlx.api.models import ChatCompletionRequest

    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    json_schema = {"type": "object", "required": ["v"]}

    async def _run():
        orig = chat_module.stream_chat_completion
        chat_module.stream_chat_completion = _cancelling_stream
        try:
            chunks = []
            async for c in chat_module.stream_chat_completion_strict_postgen(
                engine, [{"role": "user", "content": "hi"}], request, json_schema
            ):
                chunks.append(c)
            return chunks, None
        except asyncio.CancelledError as exc:
            return chunks, exc
        finally:
            chat_module.stream_chat_completion = orig

    chunks, exc = asyncio.run(_run())
    # The cancellation MUST propagate up to the caller — pre-fix the
    # except-BaseException arm swallowed it and the test would see
    # exc=None + a body with [DONE].
    assert exc is not None, (
        "CancelledError was swallowed; client-disconnect path leaks "
        "compute (upstream keeps running) and masks cancellation."
    )
    assert isinstance(exc, asyncio.CancelledError)
    # Critically, no [DONE] sentinel should have been emitted — the
    # finally block must skip its yields on cancellation, so the
    # pipe doesn't see writes after the disconnect.
    body = "".join(chunks)
    assert "data: [DONE]" not in body, (
        "wrapper emitted [DONE] on cancellation; finally body MUST "
        "skip its yields to avoid writing into a closed pipe."
    )
    assert "chat.completion.error" not in body, (
        "wrapper emitted upstream-error envelope on cancellation; "
        "finally body MUST skip its yields to avoid writing into a "
        "closed pipe."
    )


def test_strict_true_streaming_bounds_buffer_with_overflow_error(monkeypatch):
    """Codex r8 #2 — the wrapper MUST cap the validation buffer to
    bound server memory on a runaway / adversarial generation. When
    the cap is hit the wrapper surfaces a structured
    ``buffer_overflow`` envelope (under code
    ``json_schema_violation``) and emits ``[DONE]``; clients see a
    proper terminal error instead of either silent truncation or an
    OOM crash.

    Test strategy: monkey-patch the cap to a tiny value (256 bytes)
    via ``RAPID_MLX_STRICT_BUFFER_BYTES``, then feed an upstream
    that emits content far larger than the cap. Pin: error envelope
    contains ``buffer_overflow`` in the message, finish_reason is
    ``json_schema_violation``, and [DONE] is last.
    """
    monkeypatch.setenv("RAPID_MLX_STRICT_BUFFER_BYTES", "256")

    import json as _json

    from rapid_mlx.routes import chat as chat_module

    async def _runaway_stream(engine, messages, request, **kwargs):
        response_id = kwargs.get("response_id", "chatcmpl-test")
        created = kwargs.get("created", 0)
        # Emit 10 chunks of 100 bytes each = 1000 bytes content,
        # well above the 256-byte cap.
        for _ in range(10):
            yield (
                "data: "
                + _json.dumps(
                    {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": "test-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "x" * 100},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                + "\n\n"
            )
        # Terminal chunk (which we may or may not reach before break).
        yield (
            "data: "
            + _json.dumps(
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            + "\n\n"
        )

    import asyncio

    from rapid_mlx.api.models import ChatCompletionRequest

    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    json_schema = {"type": "object", "required": ["v"]}

    async def _run():
        orig = chat_module.stream_chat_completion
        chat_module.stream_chat_completion = _runaway_stream
        try:
            chunks = []
            async for c in chat_module.stream_chat_completion_strict_postgen(
                engine, [{"role": "user", "content": "hi"}], request, json_schema
            ):
                chunks.append(c)
            return chunks
        finally:
            chat_module.stream_chat_completion = orig

    chunks = asyncio.run(_run())
    body = "".join(chunks)
    # Structured overflow envelope must appear.
    assert "buffer_overflow" in body, (
        "wrapper did not surface buffer_overflow envelope on cap "
        f"breach. Body tail: {body[-400:]!r}"
    )
    # Finish reason MUST be json_schema_violation (the union code we
    # use for ALL strict-mode terminal failures — clients branch on
    # the envelope ``code`` field within).
    assert "json_schema_violation" in body
    # And [DONE] is still last.
    assert body.rstrip().endswith("data: [DONE]")


def test_strict_true_streaming_overflow_closes_upstream_generator(monkeypatch):
    """Codex r13 #1 — on buffer overflow the wrapper MUST
    explicitly ``aclose()`` the upstream async generator so the
    engine's per-request cleanup runs synchronously. Pre-fix the
    wrapper used a plain ``async for`` with no handle, so a
    ``break`` left the upstream generator dangling — the engine
    kept generating tokens for a request the wrapper had already
    given up on (wasted compute + held slot).

    Test strategy: build a fake upstream generator that tracks
    whether ``aclose()`` was called on it; force an overflow; pin
    that ``aclose()`` ran.
    """
    monkeypatch.setenv("RAPID_MLX_STRICT_BUFFER_BYTES", "100")

    import json as _json

    from rapid_mlx.routes import chat as chat_module

    aclose_called = [False]

    class _TrackingStream:
        """Async generator that tracks ``aclose()`` calls."""

        def __init__(self, response_id, created):
            self._response_id = response_id
            self._created = created
            self._i = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._i >= 200:  # safety bound
                raise StopAsyncIteration
            self._i += 1
            return (
                "data: "
                + _json.dumps(
                    {
                        "id": self._response_id,
                        "object": "chat.completion.chunk",
                        "created": self._created,
                        "model": "test-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "x" * 100},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                + "\n\n"
            )

        async def aclose(self):
            aclose_called[0] = True

    def _factory(engine, messages, request, **kwargs):
        return _TrackingStream(
            response_id=kwargs.get("response_id", "chatcmpl-test"),
            created=kwargs.get("created", 0),
        )

    import asyncio

    from rapid_mlx.api.models import ChatCompletionRequest

    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    json_schema = {"type": "object", "required": ["v"]}

    async def _run():
        orig = chat_module.stream_chat_completion
        chat_module.stream_chat_completion = _factory
        try:
            chunks = []
            async for c in chat_module.stream_chat_completion_strict_postgen(
                engine, [{"role": "user", "content": "hi"}], request, json_schema
            ):
                chunks.append(c)
            return chunks
        finally:
            chat_module.stream_chat_completion = orig

    asyncio.run(_run())
    assert aclose_called[0], (
        "wrapper did not call aclose() on the upstream generator on "
        "buffer overflow; engine keeps generating after wrapper gives up."
    )


def test_strict_true_streaming_buffer_cap_counts_bytes_not_chars(monkeypatch):
    """Codex r9 #1 — the buffer cap MUST count UTF-8 BYTES, not
    Python code points. Pre-fix used ``len(c)`` which counts code
    points; multi-byte content (CJK, emoji, accented Latin scripts)
    could blow past a byte budget by 2-4x before the cap engaged,
    defeating the memory-safety guarantee.

    Test strategy: set the cap to a value that ASCII content fits
    under but multi-byte content (4-byte emoji) overflows. cap = 100
    bytes; feed 30 emoji deltas where each emoji is 4 bytes UTF-8
    (total 120 bytes). The cap MUST trip — pre-fix it would have
    appeared to fit (30 code points < 100), and validation would
    proceed against a 120-byte buffer.
    """
    monkeypatch.setenv("RAPID_MLX_STRICT_BUFFER_BYTES", "100")

    import json as _json

    from rapid_mlx.routes import chat as chat_module

    # U+1F525 (FIRE emoji) is 4 bytes in UTF-8.
    fire = "\U0001f525"
    assert len(fire) == 1, "test setup: emoji should be 1 code point"
    assert len(fire.encode("utf-8")) == 4, "test setup: emoji should be 4 bytes UTF-8"

    async def _emoji_stream(engine, messages, request, **kwargs):
        response_id = kwargs.get("response_id", "chatcmpl-test")
        created = kwargs.get("created", 0)
        # 30 emoji = 30 code points = 120 bytes UTF-8.
        # Pre-fix: 30 < 100 → cap doesn't trip → 120 bytes accumulated.
        # Post-fix: 120 > 100 → cap trips → overflow envelope.
        for _ in range(30):
            yield (
                "data: "
                + _json.dumps(
                    {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": "test-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": fire},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                + "\n\n"
            )

    import asyncio

    from rapid_mlx.api.models import ChatCompletionRequest

    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    json_schema = {"type": "object", "required": ["v"]}

    async def _run():
        orig = chat_module.stream_chat_completion
        chat_module.stream_chat_completion = _emoji_stream
        try:
            chunks = []
            async for c in chat_module.stream_chat_completion_strict_postgen(
                engine, [{"role": "user", "content": "hi"}], request, json_schema
            ):
                chunks.append(c)
            return chunks
        finally:
            chat_module.stream_chat_completion = orig

    chunks = asyncio.run(_run())
    body = "".join(chunks)
    # The overflow envelope MUST appear — multi-byte content
    # correctly accounted in bytes.
    assert "buffer_overflow" in body, (
        "buffer cap did not trip on multi-byte content; pre-fix the "
        "cap counted code points and let 120 UTF-8 bytes through "
        "under a 100-byte cap."
    )


# ---------------------------------------------------------------------------
# Route-level: strict=false → fallthrough to prompt-injection
# ---------------------------------------------------------------------------


def test_strict_false_guided_unavailable_falls_through_to_prompt_injection(caplog):
    """``strict=false`` without llguidance must NOT 400.

    The existing prompt-injection contract is suggestion-only; clients
    that send ``strict=false`` are opting INTO that contract. Only
    strict=true triggers the enforcement gate.
    """
    caplog.set_level("WARNING", logger="rapid_mlx.routes.chat")
    engine = _Engine(supports_guided=False)
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=False))
    assert resp.status_code == 200, resp.text
    # Strict counter must NOT have ticked — only strict=true requests count.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 0
    # Unconstrained chat path serves the response.
    assert len(engine.chat_calls) == 1
    from rapid_mlx.connect import package_install_command

    assert package_install_command("rapid-mlx[guided]") in caplog.text


def test_strict_false_guided_available_routes_to_guided():
    """``strict=false`` + llguidance available preserves the existing
    guided-routing behavior — the route opportunistically constrains
    whenever it can, regardless of the strict flag. Only the 400 gate
    is gated on ``strict=true``."""
    engine = _Engine(supports_guided=True, guided_text=_VALID_PAYLOAD)
    client = _make_client(engine)

    resp = client.post("/v1/chat/completions", json=_payload(strict=False))
    assert resp.status_code == 200, resp.text
    assert len(engine.guided_calls) == 1
    assert engine.guided_calls[0]["kwargs"]["raise_on_failure"] is True
    # Strict counter must NOT have ticked — only strict=true requests count.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 0


# ---------------------------------------------------------------------------
# Belt-and-braces: post-decode violation counter
# ---------------------------------------------------------------------------


def test_post_decode_violation_returns_502_non_streaming():
    """Codex r2 BLOCKING #3: under strict mode, a post-decode
    validation failure MUST surface as 5xx — a 200 with knowingly
    schema-invalid body violates the OpenAI ``strict=true`` contract.

    The violations counter still ticks before we raise so operators
    see both the alertable rate AND the error response.
    """
    engine = _Engine(supports_guided=True, guided_text=_INVALID_PAYLOAD_PROSE)
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 502, resp.text
    body = resp.json()
    assert body["error"]["code"] == "strict_schema_violation"
    assert body["error"]["type"] == "api_error"
    assert "strict response_format violated" in body["error"]["message"]

    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 1


def test_post_decode_violation_emits_error_sse_envelope_streaming():
    """Codex r2 BLOCKING #3 streaming variant: SSE clients can't
    receive a 5xx mid-stream (status was already 200), but the
    helper must emit a canonical OpenAI error SSE envelope BEFORE
    any role/content chunks land, then [DONE]. That way clients
    parsing SSE see the contract breach explicitly instead of
    silently consuming schema-invalid bytes."""
    engine = _Engine(supports_guided=True, guided_text=_INVALID_PAYLOAD_PROSE)
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=True, stream=True))
    # SSE response starts before validation; the status itself is 200.
    assert resp.status_code == 200, resp.text
    body = resp.text

    # The error envelope MUST appear and the role/content chunks
    # MUST NOT — the helper short-circuits before emitting them.
    assert "strict_schema_violation" in body
    assert "strict response_format violated" in body
    assert '"role":"assistant"' not in body, (
        "role chunk must NOT precede an error envelope for strict violations"
    )
    assert "[DONE]" in body

    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 1


def test_post_decode_schema_violation_returns_502():
    """Schema-violation (vs JSON-parse-failure) also surfaces as 502."""
    engine = _Engine(supports_guided=True, guided_text=_INVALID_PAYLOAD_WRONG_KEY)
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 502, resp.text
    snap = response_format_metrics.snapshot()
    assert snap["strict_violations_total"] == 1


# ---------------------------------------------------------------------------
# Faked-absent llguidance (monkeypatch the import) — 400 envelope on missing extra
# ---------------------------------------------------------------------------


def test_strict_true_with_llguidance_module_faked_absent(monkeypatch):
    """R12-4 — when ``guided.HAS_LLGUIDANCE`` is False the production
    ``BatchedEngine.supports_guided_generation`` property composes
    to False. Post-R12-4, that no longer triggers a 400 — it
    triggers the post-generate validation + repair retry path.
    Pin the composition contract here so refactors that decouple
    HAS_LLGUIDANCE → guided-availability are caught."""
    # The pre-monkeypatch assertion below requires the ``[guided]``
    # extra (``llguidance``) to be installed; skip cleanly in no-extras
    # environments rather than failing on the setup pre-condition.
    pytest.importorskip("llguidance")

    from rapid_mlx.api import guided as guided_mod

    # Before the monkeypatch, the guided extra IS installed.
    assert guided_mod.is_guided_available() is True

    monkeypatch.setattr(guided_mod, "HAS_LLGUIDANCE", False)

    # After the monkeypatch, the helper composes to False.
    assert guided_mod.is_guided_available() is False
    # An engine honestly reporting ``supports_guided_generation=False``
    # (the production shape on a HAS_LLGUIDANCE=False install) now
    # runs the unconstrained chat path and validates; with a valid
    # output the request returns 200.
    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 200
    assert len(engine.chat_calls) == 1


# ---------------------------------------------------------------------------
# /metrics surfaces the new counters
# ---------------------------------------------------------------------------


def test_metrics_exposes_strict_counters_at_zero_on_clean_process():
    """Both counters must be present in /metrics output even when zero —
    dashboards prefer a flat line to a missing series."""
    engine = _Engine(supports_guided=True, guided_text=_VALID_PAYLOAD)
    client = _make_client(engine)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.text
    assert "rapid_mlx_response_format_strict_total" in body
    assert "rapid_mlx_response_format_strict_violations_total" in body


def test_metrics_reflects_strict_request_count_after_traffic():
    """After three strict requests, the counter must read 3 in /metrics."""
    engine = _Engine(supports_guided=True, guided_text=_VALID_PAYLOAD)
    client = _make_client(engine)
    for _ in range(3):
        resp = client.post("/v1/chat/completions", json=_payload(strict=True))
        assert resp.status_code == 200, resp.text
    resp = client.get("/metrics")
    body = resp.text
    # Look for the exact sample line for the counter.
    for line in body.splitlines():
        if line.startswith(
            "rapid_mlx_response_format_strict_total "
        ) and not line.startswith("#"):
            assert line.endswith(" 3"), line
            break
    else:
        raise AssertionError(
            "rapid_mlx_response_format_strict_total sample line missing"
        )


# ---------------------------------------------------------------------------
# /v1/responses parity — same gate + same post-decode validation
# ---------------------------------------------------------------------------


@pytest.fixture
def _rate_limiter_state():
    """Codex r4 BLOCKING #2: save and restore rate_limiter state.

    The /v1/responses fixture used to disable the global
    ``rate_limiter`` and clear its state without restoring it, so
    this test file polluted later tests that depend on rate
    limiting being enabled. This fixture snapshots state at entry
    and restores it on teardown.
    """
    from rapid_mlx.middleware.auth import rate_limiter

    saved_enabled = rate_limiter.enabled
    saved_rpm = rate_limiter.requests_per_minute
    saved_requests = dict(rate_limiter._requests)
    rate_limiter.enabled = False
    rate_limiter.requests_per_minute = 60
    rate_limiter._requests.clear()
    yield rate_limiter
    rate_limiter.enabled = saved_enabled
    rate_limiter.requests_per_minute = saved_rpm
    rate_limiter._requests.clear()
    rate_limiter._requests.update(saved_requests)


def _make_responses_client(engine: _Engine, rate_limiter_state=None) -> TestClient:
    """Mount the /v1/responses router with shared cfg + metrics surface.

    Callers must hold ``_rate_limiter_state`` fixture to ensure the
    global rate-limiter state is restored on test teardown — without
    it, the disabled state leaks into subsequent tests.
    """
    from rapid_mlx.middleware.auth import rate_limiter
    from rapid_mlx.routes.responses import router as responses_router

    cfg = reset_config()
    cfg.engine = engine
    cfg.model_name = "test-model"
    cfg.model_registry = None
    cfg.no_thinking = True

    # Defensive: if a caller forgot the fixture, still disable
    # rate-limiting for the test body. The fixture handles restore;
    # without it, state leaks (which is the codex r4 bug, hence
    # the audit-required parameter shape below).
    if rate_limiter_state is None:
        rate_limiter.enabled = False
        rate_limiter.requests_per_minute = 60
        rate_limiter._requests.clear()

    app = FastAPI()
    install_exception_handlers(app)
    app.include_router(responses_router)
    app.include_router(metrics_router)
    return TestClient(app)


def _responses_payload(*, strict: bool, stream: bool = False) -> dict:
    """Responses-API body shape with ``text.format`` carrying the schema."""
    return {
        "model": "test-model",
        "input": "Pick a number between 1 and 100",
        "stream": stream,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "NumberOnly",
                "schema": _VALID_SCHEMA,
                "strict": strict,
            }
        },
    }


def _chat_tools_payload(*, stream: bool = False) -> dict:
    return {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "noop",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "NumberOnly",
                "schema": _VALID_SCHEMA,
                "strict": True,
            },
        },
    }


def _responses_tools_payload(*, stream: bool = False) -> dict:
    return {
        "model": "test-model",
        "input": "hi",
        "stream": stream,
        "tools": [
            {
                "type": "function",
                "name": "noop",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "NumberOnly",
                "schema": _VALID_SCHEMA,
                "strict": True,
            }
        },
    }


def test_responses_strict_true_guided_unavailable_runs_postgen_validation(
    _rate_limiter_state,
):
    """R12-4 parity on /v1/responses — pre-R12-4 the route 400'd
    ``guided_extra_required`` here. Post-R12-4 the route runs the
    unconstrained chat path, validates the output, attempts a single
    repair retry on failure, and surfaces 422 if both attempts
    fail. The two surfaces (chat + responses) must agree on the
    contract."""
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
    )
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post("/v1/responses", json=_responses_payload(strict=True))
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["error"]["code"] == "json_schema_violation"
    assert body["error"]["type"] == "validation_error"
    assert body["error"]["param"] == "text.format"
    # Counter must tick on /v1/responses too.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 1
    assert snap["strict_repairs_attempted_total"] == 1


def test_responses_strict_true_guided_unavailable_valid_returns_200(
    _rate_limiter_state,
):
    """R12-4 happy path on /v1/responses — strict + no guided +
    valid output → 200, no violation counter increment."""
    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD)
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post("/v1/responses", json=_responses_payload(strict=True))
    assert resp.status_code == 200, resp.text
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 0


def test_responses_strict_true_guided_available_routes_to_constrained(
    _rate_limiter_state,
):
    """Codex r1 BLOCKING parity: /v1/responses non-stream + strict +
    guided → dispatches to ``generate_with_schema`` (constrained),
    NOT ``chat`` (unconstrained). This was the bug the codex review
    flagged: pre-fix, /v1/responses dropped the strict flag and went
    straight to ``engine.chat()``."""
    engine = _Engine(supports_guided=True, guided_text=_VALID_PAYLOAD)
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post("/v1/responses", json=_responses_payload(strict=True))
    assert resp.status_code == 200, resp.text
    # Constrained path is the dispatch; unconstrained chat must not
    # be the primary call when strict+guided.
    assert len(engine.guided_calls) == 1
    assert engine.chat_calls == []
    # Counter ticks; no violation on valid output.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 0


def test_responses_strict_true_post_decode_violation_returns_422(_rate_limiter_state):
    """Schema-invalid guided output uses the shared validation envelope."""
    engine = _Engine(supports_guided=True, guided_text=_INVALID_PAYLOAD_PROSE)
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post("/v1/responses", json=_responses_payload(strict=True))
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["error"]["code"] == "json_schema_violation"
    assert body["error"]["param"] == "text.format"
    assert body["error"]["details"]["attempts"] == 1
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 1


def test_responses_strict_true_stream_emits_valid_normal_sse(_rate_limiter_state):
    engine = _Engine(supports_guided=True, guided_text=_VALID_PAYLOAD)
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post(
        "/v1/responses",
        json=_responses_payload(strict=True, stream=True),
    )
    assert resp.status_code == 200, resp.text
    events = []
    for block in resp.text.strip().split("\n\n"):
        lines = block.splitlines()
        events.append((lines[0].removeprefix("event: "), json.loads(lines[1][6:])))
    assert events[0][0] == "response.created"
    assert events[-1][0] == "response.completed"
    text = "".join(
        data["delta"] for name, data in events if name == "response.output_text.delta"
    )
    assert json.loads(text) == {"value": 42}
    assert events[-1][1]["response"]["usage"]["total_tokens"] == 9
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1


def test_responses_strict_true_guided_failure_returns_502(_rate_limiter_state):
    """Codex r2 BLOCKING #1 parity: under strict mode the
    /v1/responses non-stream path MUST NOT fall back to
    unconstrained ``engine.chat`` on guided failure — it must
    propagate the failure as 502."""

    class _BrokenEngine(_Engine):
        async def generate_with_schema(self, *, messages, json_schema, **kwargs):
            raise RuntimeError("simulated llguidance failure")

    engine = _BrokenEngine(supports_guided=True)
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post("/v1/responses", json=_responses_payload(strict=True))
    assert resp.status_code == 502, resp.text
    body = resp.json()
    assert body["error"]["code"] == "strict_schema_violation"
    # Unconstrained chat path MUST NOT have been called.
    assert engine.chat_calls == []
    snap = response_format_metrics.snapshot()
    assert snap["strict_violations_total"] == 1


def test_responses_guided_cancellation_is_lifecycle_not_schema_failure(
    _rate_limiter_state,
):
    """Shutdown cancellation never becomes a 502 or unconstrained retry."""
    from rapid_mlx.api.errors import GuidedGenerationCancelledError

    class _CancelledEngine(_Engine):
        def __init__(self):
            super().__init__(supports_guided=True)
            self.lifecycle_owner = object()
            self.lifecycle_consumed = False

        async def generate_with_schema(self, *, messages, json_schema, **kwargs):
            raise GuidedGenerationCancelledError(lifecycle_task=self.lifecycle_owner)

        def consume_lifecycle_task_abort(self, task) -> bool:
            if task is not self.lifecycle_owner or self.lifecycle_consumed:
                return False
            self.lifecycle_consumed = True
            return True

    engine = _CancelledEngine()
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post("/v1/responses", json=_responses_payload(strict=True))
    assert resp.status_code == 503, resp.text
    assert engine.chat_calls == []
    assert engine.lifecycle_consumed is True
    assert response_format_metrics.snapshot()["strict_violations_total"] == 0


def test_strict_true_with_tools_returns_valid_final_text_chat():
    engine = _Engine(supports_guided=True)
    client = _make_client(engine)
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "noop",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "NumberOnly",
                "schema": _VALID_SCHEMA,
                "strict": True,
            },
        },
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200, resp.text
    assert json.loads(resp.json()["choices"][0]["message"]["content"]) == {"value": 42}
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert engine.guided_calls == []
    assert len(engine.chat_calls) == 1


def test_responses_strict_true_with_tools_returns_valid_final_text(
    _rate_limiter_state,
):
    engine = _Engine(supports_guided=True)
    client = _make_responses_client(engine, _rate_limiter_state)
    payload = {
        "model": "test-model",
        "input": "hi",
        "tools": [
            {
                "type": "function",
                "name": "noop",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "NumberOnly",
                "schema": _VALID_SCHEMA,
                "strict": True,
            }
        },
    }
    resp = client.post("/v1/responses", json=payload)
    assert resp.status_code == 200, resp.text
    assert json.loads(resp.json()["output"][0]["content"][0]["text"]) == {"value": 42}
    assert engine.guided_calls == []
    assert len(engine.chat_calls) == 1


@pytest.mark.parametrize("surface", ["chat", "responses"])
def test_strict_tools_tool_call_is_returned_without_schema_repair(
    surface, _rate_limiter_state
):
    class _ToolCallEngine(_Engine):
        async def chat(self, *, messages, **kwargs):
            self.chat_calls.append({"messages": messages, "kwargs": kwargs})
            return GenerationOutput(
                text="",
                prompt_tokens=4,
                completion_tokens=3,
                finish_reason="tool_calls",
                tool_calls=[{"id": "call_exact", "name": "noop", "arguments": "{}"}],
            )

    engine = _ToolCallEngine(supports_guided=True)
    if surface == "chat":
        response = _make_client(engine).post(
            "/v1/chat/completions", json=_chat_tools_payload()
        )
        call = response.json()["choices"][0]["message"]["tool_calls"][0]
        assert call["id"] == "call_exact"
        assert call["function"] == {"name": "noop", "arguments": "{}"}
    else:
        response = _make_responses_client(engine, _rate_limiter_state).post(
            "/v1/responses", json=_responses_tools_payload()
        )
        call = response.json()["output"][0]
        assert call["call_id"] == "call_exact"
        assert call["name"] == "noop"
        assert call["arguments"] == "{}"
    assert response.status_code == 200, response.text
    assert engine.guided_calls == []


@pytest.mark.parametrize("surface", ["chat", "responses"])
def test_strict_tools_tool_call_stream_uses_normal_protocol(
    surface, _rate_limiter_state
):
    class _ToolCallEngine(_Engine):
        async def chat(self, *, messages, **kwargs):
            self.chat_calls.append({"messages": messages, "kwargs": kwargs})
            return GenerationOutput(
                text="",
                prompt_tokens=4,
                completion_tokens=3,
                finish_reason="tool_calls",
                tool_calls=[{"id": "call_exact", "name": "noop", "arguments": "{}"}],
            )

    engine = _ToolCallEngine(supports_guided=True)
    if surface == "chat":
        payload = _chat_tools_payload(stream=True)
        payload["stream_options"] = {"include_usage": True}
        response = _make_client(engine).post("/v1/chat/completions", json=payload)
        payloads = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        calls = [
            call
            for payload in payloads
            for choice in payload.get("choices", [])
            for call in choice["delta"].get("tool_calls", [])
        ]
        assert calls[0]["id"] == "call_exact"
        assert calls[0]["function"] == {"name": "noop", "arguments": "{}"}
        assert payloads[-2]["choices"][0]["finish_reason"] == "tool_calls"
        assert payloads[-1]["choices"] == []
        assert payloads[-1]["usage"]["total_tokens"] == 7
        assert response.text.rstrip().endswith("data: [DONE]")
    else:
        response = _make_responses_client(engine, _rate_limiter_state).post(
            "/v1/responses", json=_responses_tools_payload(stream=True)
        )
        events = [
            (block.splitlines()[0][7:], json.loads(block.splitlines()[1][6:]))
            for block in response.text.strip().split("\n\n")
        ]
        assert [name for name, _data in events] == [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.output_item.done",
            "response.completed",
        ]
        added = events[2][1]["item"]
        assert added["call_id"] == "call_exact"
        assert added["name"] == "noop"
        assert events[3][1]["delta"] == "{}"
    assert response.status_code == 200, response.text
    assert len(engine.chat_calls) == 1
    assert engine.guided_calls == []


@pytest.mark.asyncio
async def test_buffered_chat_stream_matches_normal_state_machine_sdk_shape():
    from rapid_mlx.api.models import (
        AssistantMessage,
        ChatCompletionChoice,
        ChatCompletionRequest,
        ChatCompletionResponse,
        FunctionCall,
        PerRequestMetrics,
        PromptCompressionMetrics,
        PromptTokensDetails,
        SpeculativeDecodingMetrics,
        ToolCall,
        Usage,
    )
    from rapid_mlx.routes.chat import (
        _stream_buffered_chat_response,
        stream_chat_completion,
    )

    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "noop",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        stream=True,
        stream_options={"include_usage": True},
    )
    scripted = [
        GenerationOutput(
            text="checked the schema",
            new_text="checked the schema",
            channel="reasoning",
            finished=False,
            finish_reason=None,
        ),
        GenerationOutput(
            text=_VALID_PAYLOAD,
            new_text=_VALID_PAYLOAD,
            channel="content",
            finished=False,
            finish_reason=None,
        ),
        GenerationOutput(
            text=" ",
            new_text=" ",
            channel="tool_call",
            tool_calls=[{"id": "call_exact", "name": "noop", "arguments": "{}"}],
            prompt_tokens=4,
            completion_tokens=5,
            cached_tokens=3,
            prompt_compression={"original_tokens": 8, "kept_tokens": 4},
            timing_metrics={"time_to_first_token_ms": 250.0, "mean_itl_ms": 20.0},
            spec_decode_metrics={"verify_calls": 2},
            finished=True,
            finish_reason="tool_calls",
        ),
    ]

    class _ScriptedStreamEngine:
        tokenizer = None

        async def stream_chat(self, **_kwargs):
            for output in scripted:
                yield output

    normal = [
        event
        async for event in stream_chat_completion(
            _ScriptedStreamEngine(),
            [],
            request,
            response_id="chatcmpl-parity",
            created=1,
            _ok_outcome=[False],
        )
    ]

    response = ChatCompletionResponse(
        id="chatcmpl-parity",
        created=1,
        model="test-model",
        choices=[
            ChatCompletionChoice(
                message=AssistantMessage(
                    content=_VALID_PAYLOAD,
                    reasoning_content="checked the schema",
                    tool_calls=[
                        ToolCall(
                            id="call_exact",
                            function=FunctionCall(name="noop", arguments="{}"),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=Usage(
            prompt_tokens=4,
            completion_tokens=5,
            total_tokens=9,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=3),
        ),
        metrics=PerRequestMetrics(
            prompt_compression=PromptCompressionMetrics(
                original_tokens=8, kept_tokens=4
            ),
            time_to_first_token_ms=250.0,
            mean_itl_ms=20.0,
            speculative_decoding=SpeculativeDecodingMetrics(verify_calls=2),
        ),
    )

    replay = [
        event async for event in _stream_buffered_chat_response(response, request)
    ]
    assert replay == normal

    payloads = [
        json.loads(event[6:]) for event in replay if event.startswith("data: {")
    ]
    deltas = [choice["delta"] for payload in payloads for choice in payload["choices"]]
    reasoning_index = next(
        i for i, delta in enumerate(deltas) if "reasoning_content" in delta
    )
    content_index = next(i for i, delta in enumerate(deltas) if "content" in delta)
    assert reasoning_index < content_index
    tool_delta = next(delta["tool_calls"] for delta in deltas if "tool_calls" in delta)
    assert tool_delta == [
        {
            "index": 0,
            "id": "call_exact",
            "type": "function",
            "function": {"name": "noop", "arguments": "{}"},
        }
    ]
    assert isinstance(tool_delta[0]["index"], int)


@pytest.mark.asyncio
async def test_buffered_responses_stream_matches_normal_state_machine_sdk_shape():
    from rapid_mlx.api.responses_adapter import responses_to_openai
    from rapid_mlx.api.responses_models import ResponsesRequest
    from rapid_mlx.routes.responses import (
        _stream_buffered_responses_response,
        _stream_responses,
    )

    request = ResponsesRequest.model_validate(_responses_tools_payload(stream=True))
    openai_request = responses_to_openai(request)
    scripted = [
        GenerationOutput(
            text="checked the schema",
            new_text="checked the schema",
            channel="reasoning",
            finished=False,
            finish_reason=None,
        ),
        GenerationOutput(
            text=_VALID_PAYLOAD,
            new_text=_VALID_PAYLOAD,
            channel="content",
            finished=False,
            finish_reason=None,
        ),
        GenerationOutput(
            text=" ",
            new_text=" ",
            channel="tool_call",
            tool_calls=[{"id": "call_exact", "name": "noop", "arguments": "{}"}],
            prompt_tokens=4,
            completion_tokens=5,
            cached_tokens=3,
            prompt_compression={"original_tokens": 8, "kept_tokens": 4},
            timing_metrics={"time_to_first_token_ms": 250.0, "mean_itl_ms": 20.0},
            spec_decode_metrics={"verify_calls": 2},
            finished=True,
            finish_reason="tool_calls",
        ),
    ]

    class _ScriptedStreamEngine:
        tokenizer = None

        async def stream_chat(self, **_kwargs):
            for output in scripted:
                yield output

    normal = [
        event
        async for event in _stream_responses(
            _ScriptedStreamEngine(),
            openai_request,
            request,
            response_id_override="resp_parity",
            created_at_override=1,
            emit_telemetry=False,
        )
    ]
    parsed_normal = [json.loads(event.splitlines()[1][6:]) for event in normal]
    completed = parsed_normal[-1]["response"]
    replay = [
        event
        async for event in _stream_buffered_responses_response(
            json.dumps(completed).encode()
        )
    ]
    assert replay == normal

    event_types = [payload["type"] for payload in parsed_normal]
    added = [
        payload
        for payload in parsed_normal
        if payload["type"] == "response.output_item.added"
    ]
    done = [
        payload
        for payload in parsed_normal
        if payload["type"] == "response.output_item.done"
    ]
    assert [(event["output_index"], event["item"]["type"]) for event in added] == [
        (0, "reasoning"),
        (1, "message"),
        (2, "function_call"),
    ]
    assert [(event["output_index"], event["item"]["type"]) for event in done] == [
        (0, "reasoning"),
        (1, "message"),
        (2, "function_call"),
    ]
    assert event_types.index("response.output_item.added") < event_types.index(
        "response.output_text.delta"
    )
    for event in added + done:
        assert isinstance(event["output_index"], int)
        assert isinstance(event["item"]["id"], str)
    completed_ids = [item["id"] for item in completed["output"]]
    assert completed_ids == [
        event["item"]["id"]
        for event in sorted(done, key=lambda event: event["output_index"])
    ]


@pytest.mark.asyncio
async def test_buffered_responses_stream_replays_computer_call_to_completion():
    from rapid_mlx.routes.responses import _stream_buffered_responses_response

    completed = {
        "id": "resp_computer_replay",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "test-model",
        "output": [
            {
                "type": "computer_call",
                "id": "cu_exact",
                "call_id": "call_computer",
                "status": "completed",
                "action": {"type": "click", "x": 128, "y": 128, "button": "left"},
                "pending_safety_checks": [],
            }
        ],
        "usage": {"input_tokens": 4, "output_tokens": 5},
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [
            {
                "type": "computer_20251022",
                "name": "computer",
                "display_width": 1280,
                "display_height": 800,
                "environment": "linux",
            }
        ],
    }

    events = [
        json.loads(event.splitlines()[1][6:])
        async for event in _stream_buffered_responses_response(
            json.dumps(completed).encode()
        )
    ]

    assert not any(event["type"] == "response.failed" for event in events)
    assert [
        (event["type"], event.get("item", {}).get("type"))
        for event in events
        if event["type"] in {"response.output_item.added", "response.output_item.done"}
    ] == [
        ("response.output_item.added", "computer_call"),
        ("response.output_item.done", "computer_call"),
    ]
    terminal = events[-1]
    assert terminal["type"] == "response.completed"
    assert terminal["response"]["status"] == "completed"
    assert terminal["response"]["output"] == [completed["output"][0]]


@pytest.mark.asyncio
async def test_buffered_replay_covers_empty_and_failure_protocol_shapes():
    from rapid_mlx.api.models import (
        AssistantMessage,
        ChatCompletionChoice,
        ChatCompletionRequest,
        ChatCompletionResponse,
        Usage,
    )
    from rapid_mlx.api.responses_adapter import responses_to_openai
    from rapid_mlx.api.responses_models import ResponsesRequest
    from rapid_mlx.routes.chat import _stream_buffered_chat_response
    from rapid_mlx.routes.responses import (
        _stream_buffered_responses_response,
        _stream_responses,
    )

    chat_request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    chat_response = ChatCompletionResponse(
        id="chatcmpl-empty",
        created=1,
        model="test-model",
        choices=[
            ChatCompletionChoice(
                message=AssistantMessage(content=None), finish_reason="stop"
            )
        ],
        usage=Usage(),
    )
    chat_events = [
        event
        async for event in _stream_buffered_chat_response(chat_response, chat_request)
    ]
    assert chat_events[-1] == "data: [DONE]\n\n"

    empty_response = {
        "id": "resp_empty",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "test-model",
        "output": [],
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    response_events = [
        event
        async for event in _stream_buffered_responses_response(
            json.dumps(empty_response).encode()
        )
    ]
    assert json.loads(response_events[-1].splitlines()[1][6:])["type"] == (
        "response.completed"
    )

    responses_request = ResponsesRequest.model_validate(
        {"model": "test-model", "input": "hi", "stream": True}
    )
    openai_request = responses_to_openai(responses_request)

    class _LateReasoningEngine:
        tokenizer = None

        async def stream_chat(self, **_kwargs):
            yield GenerationOutput(text="answer", new_text="answer", channel="content")
            yield GenerationOutput(
                text="too late",
                new_text="too late",
                channel="reasoning",
                finished=True,
                finish_reason="stop",
            )

    failed_events = [
        event
        async for event in _stream_responses(
            _LateReasoningEngine(),
            openai_request,
            responses_request,
            emit_telemetry=False,
        )
    ]
    assert any("response.failed" in event for event in failed_events)


@pytest.mark.asyncio
async def test_responses_replay_id_builder_covers_length_stop_and_computer_items():
    from rapid_mlx.api.responses_adapter import responses_to_openai
    from rapid_mlx.api.responses_models import ResponsesRequest
    from rapid_mlx.routes import responses as responses_route

    async def collect(request_payload, outputs):
        request = ResponsesRequest.model_validate(request_payload)

        class _ScriptedEngine:
            tokenizer = None

            async def stream_chat(self, **_kwargs):
                for output in outputs:
                    yield output

        return [
            event
            async for event in responses_route._stream_responses(
                _ScriptedEngine(),
                responses_to_openai(request),
                request,
                emit_telemetry=False,
            )
        ]

    length_events = await collect(
        {"model": "test-model", "input": "hi", "stream": True},
        [
            GenerationOutput(
                text="unfinished reasoning",
                new_text="unfinished reasoning",
                channel="reasoning",
                finished=True,
                finish_reason="length",
            )
        ],
    )
    # #5295: a length stop inside reasoning adds no synthesized message item.
    assert not any('"type": "message"' in event for event in length_events)
    assert any('"status": "incomplete"' in event for event in length_events)

    computer_events = await collect(
        {
            "model": "test-model",
            "input": "click",
            "stream": True,
            "tools": [
                {
                    "type": "computer_20251022",
                    "name": "computer",
                    "display_width": 1280,
                    "display_height": 800,
                    "environment": "linux",
                }
            ],
        },
        [
            GenerationOutput(
                text="",
                new_text="",
                channel="tool_call",
                tool_calls=[
                    {
                        "id": "call_computer",
                        "name": "computer",
                        "arguments": '{"action":"click","start_box":[128,128]}',
                    }
                ],
                finished=True,
                finish_reason="tool_calls",
            )
        ],
    )
    assert any('"type": "computer_call"' in event for event in computer_events)


@pytest.mark.parametrize("surface", ["chat", "responses"])
def test_strict_tools_invalid_final_text_uses_one_constrained_repair(
    surface, _rate_limiter_state
):
    engine = _Engine(
        supports_guided=True,
        chat_text=_INVALID_PAYLOAD_WRONG_KEY,
        guided_text=_VALID_PAYLOAD,
    )
    if surface == "chat":
        response = _make_client(engine).post(
            "/v1/chat/completions", json=_chat_tools_payload()
        )
        text = response.json()["choices"][0]["message"]["content"]
    else:
        response = _make_responses_client(engine, _rate_limiter_state).post(
            "/v1/responses", json=_responses_tools_payload()
        )
        text = response.json()["output"][0]["content"][0]["text"]
    assert response.status_code == 200, response.text
    assert json.loads(text) == {"value": 42}
    assert len(engine.chat_calls) == 1
    assert len(engine.guided_calls) == 1
    assert "tools" not in engine.guided_calls[0]["kwargs"]


@pytest.mark.parametrize("surface", ["chat", "responses"])
def test_strict_tools_invalid_constrained_repair_returns_502(
    surface, _rate_limiter_state
):
    engine = _Engine(
        supports_guided=True,
        chat_text=_INVALID_PAYLOAD_WRONG_KEY,
        guided_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
    )
    if surface == "chat":
        response = _make_client(engine).post(
            "/v1/chat/completions", json=_chat_tools_payload()
        )
    else:
        response = _make_responses_client(engine, _rate_limiter_state).post(
            "/v1/responses", json=_responses_tools_payload()
        )
    assert response.status_code == 502, response.text
    assert response.json()["error"]["code"] == "strict_schema_violation"
    assert len(engine.chat_calls) == 1
    assert len(engine.guided_calls) == 1


def test_chat_strict_tools_without_guided_generation_skips_repair():
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_WRONG_KEY,
    )

    response = _make_client(engine).post(
        "/v1/chat/completions", json=_chat_tools_payload()
    )

    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "json_schema_violation"
    assert response.json()["error"]["details"]["attempts"] == 1
    assert len(engine.chat_calls) == 1
    assert engine.guided_calls == []


def test_responses_strict_tools_without_guided_generation_skips_repair(
    _rate_limiter_state,
):
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_WRONG_KEY,
    )

    response = _make_responses_client(engine, _rate_limiter_state).post(
        "/v1/responses", json=_responses_tools_payload()
    )

    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "json_schema_violation"
    assert response.json()["error"]["details"]["attempts"] == 1
    assert len(engine.chat_calls) == 1
    assert engine.guided_calls == []


@pytest.mark.parametrize("surface", ["chat", "responses"])
@pytest.mark.parametrize("skip_reason", ["disabled", "prompt_over_window"])
def test_strict_tools_skipped_repair_keeps_one_attempt_422(
    surface, skip_reason, monkeypatch, _rate_limiter_state
):
    if skip_reason == "disabled":
        monkeypatch.setenv("RAPID_MLX_STRICT_JSON_SCHEMA_REPAIR", "off")
    else:
        if surface == "chat":
            from rapid_mlx.routes import chat as route_module
        else:
            from rapid_mlx.routes import responses as route_module

        monkeypatch.setattr(
            route_module, "repair_messages_fit_context", lambda *_a, **_k: False
        )

    engine = _Engine(
        supports_guided=True,
        chat_text=_INVALID_PAYLOAD_WRONG_KEY,
        guided_text=_VALID_PAYLOAD,
    )
    if surface == "chat":
        response = _make_client(engine).post(
            "/v1/chat/completions", json=_chat_tools_payload()
        )
    else:
        response = _make_responses_client(engine, _rate_limiter_state).post(
            "/v1/responses", json=_responses_tools_payload()
        )

    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "json_schema_violation"
    assert response.json()["error"]["details"]["attempts"] == 1
    assert len(engine.chat_calls) == 1
    assert engine.guided_calls == []


@pytest.mark.parametrize("surface", ["chat", "responses"])
def test_strict_repair_aggregates_all_usage_but_attributes_delivered_body(
    surface, _rate_limiter_state
):
    first_metrics = {
        "verify_calls": 1,
        "correction_tokens": 2,
        "bonus_tokens": 3,
        "accepted_by_depth": [4, 1],
        "drafted_by_depth": [5, 2],
    }
    repair_metrics = {
        "verify_calls": 2,
        "correction_tokens": 3,
        "bonus_tokens": 4,
        "accepted_by_depth": [6],
        "drafted_by_depth": [7],
    }

    class _UsageEngine(_Engine):
        async def chat(self, *, messages, **kwargs):
            self.chat_calls.append({"messages": messages, "kwargs": kwargs})
            return GenerationOutput(
                text=_INVALID_PAYLOAD_WRONG_KEY,
                prompt_tokens=4,
                completion_tokens=5,
                cached_tokens=3,
                spec_decode_metrics=first_metrics,
            )

        async def generate_with_schema(self, *, messages, json_schema, **kwargs):
            self.guided_calls.append(
                {"messages": messages, "json_schema": json_schema, "kwargs": kwargs}
            )
            return GenerationOutput(
                text=_VALID_PAYLOAD,
                raw_text=_VALID_PAYLOAD,
                reasoning_text="abcd",
                prompt_tokens=4,
                completion_tokens=5,
                cached_tokens=2,
                spec_decode_metrics=repair_metrics,
            )

    engine = _UsageEngine(supports_guided=True)
    if surface == "chat":
        client = _make_client(engine)
        from rapid_mlx.config import get_config

        get_config().reasoning_parser_name = "qwen3"
        response = client.post("/v1/chat/completions", json=_chat_tools_payload())
        body = response.json()
        usage = body["usage"]
    else:
        client = _make_responses_client(engine, _rate_limiter_state)
        from rapid_mlx.config import get_config

        get_config().reasoning_parser_name = "qwen3"
        response = client.post("/v1/responses", json=_responses_tools_payload())
        body = response.json()
        usage = {
            "prompt_tokens": body["usage"]["input_tokens"],
            "completion_tokens": body["usage"]["output_tokens"],
            "prompt_tokens_details": body["usage"]["input_tokens_details"],
            "completion_tokens_details": body["usage"]["output_tokens_details"],
        }

    assert response.status_code == 200, response.text
    assert usage["prompt_tokens"] == 8
    assert usage["completion_tokens"] == 10
    assert usage["prompt_tokens_details"]["cached_tokens"] == 5
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 1
    assert body["metrics"]["speculative_decoding"] == {
        "verify_calls": 3,
        "correction_tokens": 5,
        "bonus_tokens": 7,
        "accepted_by_depth": [10, 1],
        "drafted_by_depth": [12, 2],
    }


@pytest.mark.parametrize("surface", ["chat", "responses"])
def test_strict_tools_valid_final_stream_is_buffered_then_normal_sse(
    surface, _rate_limiter_state
):
    engine = _Engine(supports_guided=True, chat_text=_VALID_PAYLOAD)
    if surface == "chat":
        response = _make_client(engine).post(
            "/v1/chat/completions", json=_chat_tools_payload(stream=True)
        )
        payloads = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        text = "".join(
            choice["delta"].get("content", "")
            for payload in payloads
            for choice in payload.get("choices", [])
        )
        assert response.text.rstrip().endswith("data: [DONE]")
    else:
        response = _make_responses_client(engine, _rate_limiter_state).post(
            "/v1/responses", json=_responses_tools_payload(stream=True)
        )
        blocks = response.text.strip().split("\n\n")
        events = [
            (block.splitlines()[0][7:], json.loads(block.splitlines()[1][6:]))
            for block in blocks
        ]
        text = "".join(
            data["delta"]
            for name, data in events
            if name == "response.output_text.delta"
        )
        assert events[0][0] == "response.created"
        assert events[-1][0] == "response.completed"
    assert response.status_code == 200, response.text
    assert json.loads(text) == {"value": 42}
    assert len(engine.chat_calls) == 1
    assert engine.guided_calls == []


def test_responses_strict_true_guided_unavailable_disable_flag_skips_enforcement(
    monkeypatch, _rate_limiter_state
):
    """R12-T1F-267-a (PR #878 codex review follow-up): the
    ``RAPID_MLX_STRICT_JSON_SCHEMA=off`` escape hatch must restore
    legacy pass-through behavior on /v1/responses too — not just on
    /v1/chat/completions. Pre-fix the route correctly skipped the
    non-guided post-generate validation block, then immediately
    tripped the UNGATED post-decode validator below it and
    returned 502 regardless. Schema-violating output with the
    disable flag set must come back as 200 + zero violation /
    repair counters (parity with
    ``test_strict_true_guided_unavailable_disable_flag_skips_enforcement``
    on the chat route).
    """
    monkeypatch.setenv("RAPID_MLX_STRICT_JSON_SCHEMA", "off")
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
    )
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post("/v1/responses", json=_responses_payload(strict=True))
    assert resp.status_code == 200, resp.text
    # Counter still ticks (operator observability) but no violation or
    # repair attempt — the disable flag short-circuits enforcement.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 0
    assert snap["strict_repairs_attempted_total"] == 0
    # The unconstrained chat path was used (no guided dispatch).
    assert len(engine.chat_calls) == 1
    assert engine.guided_calls == []


def test_responses_strict_true_guided_unavailable_default_on_invalid_returns_422(
    _rate_limiter_state,
):
    """R12-T1F-267-a — positive regression for the default
    enforcement path. With ``RAPID_MLX_STRICT_JSON_SCHEMA`` unset
    (default = on) and the engine reporting
    ``supports_guided_generation=False``, invalid output MUST
    surface as 422 ``json_schema_violation`` (NOT 502
    ``strict_schema_violation``) — the same canonical envelope
    chat.py emits via its R12-4 post-generate validation block.
    The fix in this PR (gating the unconditional post-decode
    validator to the guided path) must not regress this case: the
    422 here comes from the non-guided ``use_strict_postgen_validation``
    branch at the TOP of the function, NOT from the post-decode
    502 gate below.
    """
    engine = _Engine(
        supports_guided=False,
        chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
    )
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post("/v1/responses", json=_responses_payload(strict=True))
    # Canonical non-guided enforcement envelope: 422 (parity with chat).
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["error"]["code"] == "json_schema_violation"
    assert body["error"]["type"] == "validation_error"
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 1
    # Repair was attempted (single retry) — parity with chat.
    assert snap["strict_repairs_attempted_total"] == 1


def test_strict_helper_composition_extract_returns_none_for_empty_schema():
    """Unit-level pin on the ``strict_mode AND no schema`` shape.

    This test pins the helper composition that the route's malformed-schema
    gate depends on. The defense-in-depth ``strict_schema_required`` 400 is
    pre-empted in production by ``_validate_response_format`` at
    body-parse time, but this test still earns its keep by pinning
    the helper invariant the gate relies on (a refactor that lets
    ``extract_json_schema_for_guided`` return ``{}`` instead of
    ``None`` for empty schemas would silently break the gate
    without this assertion).
    """
    from rapid_mlx.api.tool_calling import (
        extract_json_schema_for_guided,
        is_strict_json_schema,
    )

    rf = {
        "type": "json_schema",
        "json_schema": {"name": "X", "schema": {}, "strict": True},
    }
    # The strict-mode check sees strict=true...
    assert is_strict_json_schema(rf) is True
    # ...but the extractor returns None (not {}!) because schema is empty.
    extracted = extract_json_schema_for_guided(rf)
    assert extracted is None, (
        "extract_json_schema_for_guided must return None (not {}) for "
        "an empty schema so the route gate's ``if not _strict_schema_check`` "
        "check catches the malformed-strict case. A refactor that returns "
        "``{}`` would silently bypass the gate."
    )


def test_responses_strict_false_falls_through_to_unconstrained(_rate_limiter_state):
    """``strict=false`` on /v1/responses must NOT tick the strict
    counter and must NOT 400 when guided is unavailable. Parity
    with the chat route's suggestion-only contract."""
    engine = _Engine(supports_guided=False)
    client = _make_responses_client(engine, _rate_limiter_state)
    resp = client.post("/v1/responses", json=_responses_payload(strict=False))
    assert resp.status_code == 200, resp.text
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 0


# --- Codex r4 NIT #5: schema-validity gate -------------------------------


_INVALID_SCHEMA_TYPO = {
    # ``"objct"`` is not a valid JSON-Schema ``type`` keyword. The
    # post-decode validator would catch this AFTER spending the
    # decode budget and surface it as a 502 strict_schema_violation
    # (server-side breach shape). The pre-flight ``check_schema_validity``
    # gate must reject it as a 400 invalid_strict_schema (client-side
    # breach shape) BEFORE generation.
    "type": "objct",
    "properties": {"value": {"type": "integer"}},
}


def test_check_schema_validity_accepts_valid_schema():
    """Helper unit test: a well-formed Draft-7 schema returns
    ``(True, None)``."""
    from rapid_mlx.api.tool_calling import check_schema_validity

    ok, err = check_schema_validity(_VALID_SCHEMA)
    assert ok is True
    assert err is None


def test_check_schema_validity_rejects_invalid_type_keyword():
    """Helper unit test: a structurally-invalid schema (a typo in
    the ``type`` keyword) returns ``(False, <reason>)`` so the
    route can echo the reason in the 400 envelope."""
    from rapid_mlx.api.tool_calling import check_schema_validity

    ok, err = check_schema_validity(_INVALID_SCHEMA_TYPO)
    assert ok is False
    assert err is not None and len(err) > 0


def test_strict_true_invalid_schema_returns_400_chat():
    """Codex r4 NIT #5: /v1/chat/completions + strict=true + an
    invalid JSON Schema (typo in ``type``) must surface as a
    400 ``invalid_strict_schema`` pointing at the client's
    malformed input, NOT a 502 ``strict_schema_violation``
    (server-side breach shape). The post-decode validator path
    is for the case where generation succeeded but the output
    didn't validate — invalid input schemas must fail closed
    BEFORE generation."""
    engine = _Engine(supports_guided=True)
    client = _make_client(engine)
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "BadSchema",
                "schema": _INVALID_SCHEMA_TYPO,
                "strict": True,
            },
        },
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert body["error"]["code"] == "invalid_strict_schema"
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["param"] == "response_format.json_schema.schema"
    # Strict counter still ticks so operators see the malformed-strict rate.
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    # Generation must NOT have run — the gate fires before the
    # engine is touched.
    assert engine.guided_calls == []
    assert engine.chat_calls == []


def test_responses_strict_true_invalid_schema_returns_400(_rate_limiter_state):
    """Codex r4 NIT #5 parity: /v1/responses + strict=true + an
    invalid JSON Schema must surface as a 400 ``invalid_strict_schema``
    on this surface too."""
    engine = _Engine(supports_guided=True)
    client = _make_responses_client(engine, _rate_limiter_state)
    payload = {
        "model": "test-model",
        "input": "hi",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "BadSchema",
                "schema": _INVALID_SCHEMA_TYPO,
                "strict": True,
            }
        },
    }
    resp = client.post("/v1/responses", json=payload)
    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert body["error"]["code"] == "invalid_strict_schema"
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["param"] == "text.format.schema"
    assert engine.guided_calls == []
    assert engine.chat_calls == []


# --- Codex r5 BLOCKING: kwargs-collision shielding -----------------------


@pytest.mark.asyncio
async def test_strict_true_stream_helper_strips_colliding_raise_on_failure():
    """Codex r5+r7 BLOCKING (real version): the streaming chat strict
    helper, ``stream_chat_completion_guided``, sanitizes ``kwargs``
    so the explicit ``raise_on_failure=True`` it passes to
    ``engine.generate_with_schema`` cannot collide with an
    upstream-set value.

    Pin: call the helper directly with ``raise_on_failure=False``
    in ``kwargs``. The production sanitization (``_guided_kwargs =
    {k:v for k,v in kwargs.items() if k != "raise_on_failure"}``)
    must strip the colliding key so the call resolves to a single
    ``raise_on_failure=True``. Without the sanitization, Python
    would raise ``TypeError: got multiple values for keyword
    argument 'raise_on_failure'`` and the test would fail.
    """
    from rapid_mlx.api.models import ChatCompletionRequest
    from rapid_mlx.routes.chat import stream_chat_completion_guided

    engine = _Engine(supports_guided=True)
    # Minimal valid ChatCompletionRequest pin — only the fields
    # the helper reads off ``request`` are populated.
    chat_req = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )

    # The collision case: kwargs ALREADY contains
    # ``raise_on_failure=False`` — a stale / contradictory value.
    # The helper's sanitization must strip it and the explicit
    # True (set by the helper itself) must win. If the
    # sanitization were removed, this would TypeError during
    # the ``generate_with_schema(...)`` call.
    chunks: list[str] = []
    async for chunk in stream_chat_completion_guided(
        engine,
        messages=[{"role": "user", "content": "hi"}],
        request=chat_req,
        json_schema=_VALID_SCHEMA,
        strict_mode=True,
        raise_on_failure=False,  # colliding stale value
    ):
        # Pass raw_request positionally would mismatch the
        # signature; the helper takes ``request`` only. ``raw_request``
        # is used via ``request.is_disconnected`` in disconnect
        # checks, but our request fixture handles that. We don't
        # need to pass raw_request — the helper signature is
        # ``(engine, messages, request, json_schema, *, strict_mode,
        # **kwargs)``.
        chunks.append(chunk)
    assert len(engine.guided_calls) == 1
    recorded_kwargs = engine.guided_calls[0]["kwargs"]
    # The colliding ``raise_on_failure=False`` was stripped, and
    # the helper's explicit ``raise_on_failure=True`` won.
    assert recorded_kwargs.get("raise_on_failure") is True
    # SSE stream completed normally (no TypeError translated into
    # a strict_schema_violation envelope).
    body = "".join(chunks)
    assert "strict_schema_violation" not in body
    assert "[DONE]" in body


def test_strict_true_responses_strips_colliding_raise_on_failure(
    _rate_limiter_state, monkeypatch
):
    """Codex r5+r7 BLOCKING parity: same proof on /v1/responses.

    The /v1/responses route doesn't accept ``raise_on_failure`` as
    a top-level body field, so we patch the route's chat-kwargs
    builder to inject a colliding key into ``chat_kwargs``. The
    production sanitization in ``responses.py`` (the
    ``_guided_kwargs`` filter) must strip it; otherwise the route
    would TypeError and surface as 502 strict_schema_violation.

    A clean 200 + recorded ``raise_on_failure=True`` proves the
    dedup is effective.
    """
    engine = _Engine(supports_guided=True)
    client = _make_responses_client(engine, _rate_limiter_state)

    # Patch ``_resolved_sampling_kwargs`` (or wherever ``chat_kwargs``
    # is composed) to inject a colliding key. The simplest hook is
    # to monkeypatch ``_resolved_sampling_kwargs`` to add the field
    # to its return value.
    from rapid_mlx.routes import responses as responses_mod

    original_sampler = responses_mod._resolved_sampling_kwargs

    def _polluted_sampler(req):
        out = dict(original_sampler(req))
        # Inject the colliding key the production code must strip.
        out["raise_on_failure"] = False
        return out

    monkeypatch.setattr(responses_mod, "_resolved_sampling_kwargs", _polluted_sampler)

    payload = {
        "model": "test-model",
        "input": "hi",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "NumberOnly",
                "schema": _VALID_SCHEMA,
                "strict": True,
            }
        },
    }
    resp = client.post("/v1/responses", json=payload)
    # Without the sanitization, Python would raise TypeError and
    # the route's ``except Exception`` arm would translate to a
    # 502 strict_schema_violation. A clean 200 proves the dedup.
    assert resp.status_code == 200, resp.text
    assert len(engine.guided_calls) == 1
    recorded_kwargs = engine.guided_calls[0]["kwargs"]
    assert recorded_kwargs.get("raise_on_failure") is True


def test_check_schema_validity_propagates_dependency_failures(monkeypatch):
    """Codex r5 NIT: an environment failure in ``jsonschema``
    (e.g. import broken in the deployed wheel) must surface as
    a server-side error, NOT be mistranslated into a 400
    ``invalid_strict_schema`` that tells the client to fix their
    perfectly-valid schema.

    Pin: when the bound validator's ``check_schema`` raises a
    generic non-SchemaError exception (simulating a runtime/
    dependency bug — NOT malformed input), ``check_schema_validity``
    must let it propagate instead of returning ``(False, ...)``.
    """
    from rapid_mlx.api import tool_calling

    class _BoomError(RuntimeError):
        pass

    class _BrokenValidator:
        @staticmethod
        def check_schema(schema):
            raise _BoomError("simulated environment failure inside jsonschema")

    # Codex r7 BLOCKING #1: ``check_schema_validity`` now selects
    # the validator class dynamically via
    # ``jsonschema.validators.validator_for``, so we patch that
    # entry point instead of the (now-unused) ``Draft7Validator``.
    from jsonschema import validators

    monkeypatch.setattr(validators, "validator_for", lambda schema: _BrokenValidator)
    with pytest.raises(_BoomError):
        tool_calling.check_schema_validity(_VALID_SCHEMA)


def test_check_schema_validity_uses_declared_draft_via_schema_key():
    """Codex r7 BLOCKING #1: a request that declares
    ``$schema:"https://json-schema.org/draft/2020-12/schema"`` must
    be preflighted with a 2020-12 validator, NOT with Draft7. The
    pre-fix preflight hard-coded ``Draft7Validator``, which ignores
    unknown keywords and would pass a 2020-12 schema that the
    post-decode validator (using the declared draft) then rejected
    — surfacing as a 502 strict_schema_violation for what was
    actually a client schema-version mismatch.

    Pin: the helper must call ``validator_for(schema)`` so the
    preflight matches the declared draft.
    """
    from jsonschema import Draft202012Validator, validators

    from rapid_mlx.api import tool_calling

    # A 2020-12 schema declaring a feature that DRAFT-7 silently
    # ignores: ``prefixItems`` (added in 2020-12; Draft-7 has only
    # ``items``). If the helper preflighted with Draft-7, the
    # invalid ``prefixItems`` would pass and we'd never know the
    # declared validator would have flagged it.
    schema_2020_12 = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "array",
        # An invalid prefixItems entry: ``"not-a-schema"`` is a
        # string, not a schema object. 2020-12 ``check_schema``
        # rejects this; Draft-7 doesn't know the keyword and
        # silently accepts the whole document.
        "prefixItems": ["not-a-schema"],
    }
    # Confirm Draft-7 silently accepts (the bug we're closing):
    from jsonschema import Draft7Validator

    Draft7Validator.check_schema(schema_2020_12)  # no raise -> bug shape
    # Confirm 2020-12 rejects (the right behavior):
    with pytest.raises(Exception):
        Draft202012Validator.check_schema(schema_2020_12)
    # And confirm ``validator_for`` picks the 2020-12 class:
    assert validators.validator_for(schema_2020_12) is Draft202012Validator
    # The helper, having switched to ``validator_for``, must now
    # ALSO reject — surfacing the schema-version mismatch as a
    # client 400 instead of letting it bleed through to a 502.
    ok, err = tool_calling.check_schema_validity(schema_2020_12)
    assert ok is False
    assert err is not None and len(err) > 0


# --- Codex r6 BLOCKING: guided-failure must not silently fall back -------


def test_strict_true_streaming_guided_raises_emits_error_sse_no_fallback():
    """Codex r6 BLOCKING: when the strict streaming path's
    ``generate_with_schema`` raises (llguidance API change, grammar
    compilation failure, runtime error in the executor task), the
    helper PREVIOUSLY fell back to ``stream_chat_completion`` —
    silently emitting unconstrained SSE chunks under a contract
    the client said was strict. Fix: refuse the fallback under
    strict mode, emit a canonical SSE error envelope + DONE.
    """
    engine = _Engine(
        supports_guided=True,
        guided_raises=RuntimeError("llguidance grammar compile failed"),
    )
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=True, stream=True))
    assert resp.status_code == 200, resp.text  # SSE response status
    body = resp.text
    # The error envelope MUST appear and the unconstrained fallback
    # MUST NOT have run (no chat_calls, no stream_calls).
    assert "strict_schema_violation" in body
    assert "strict response_format could not be honored" in body
    assert '"role":"assistant"' not in body, (
        "role chunk must NOT precede strict-violation error envelope"
    )
    assert "[DONE]" in body
    assert engine.chat_calls == [], "non-stream chat fallback must NOT run"
    assert engine.stream_calls == [], "streaming chat fallback must NOT run"

    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 1


def test_strict_true_non_streaming_guided_raises_returns_502_no_fallback():
    """Codex r6 BLOCKING parity (non-streaming chat path): under
    strict=true, ``generate_with_schema`` raising must surface as
    502 ``strict_schema_violation`` directly — NOT fall back to
    ``engine.chat`` (which the pre-fix code did, hoping the
    buffered output would coincidentally validate). The buffered
    post-decode validator was a safety net for the case where the
    fallback validates; it isn't a contract guarantee."""
    engine = _Engine(
        supports_guided=True,
        guided_raises=RuntimeError("llguidance grammar compile failed"),
    )
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=True))
    assert resp.status_code == 502, resp.text
    body = resp.json()
    assert body["error"]["code"] == "strict_schema_violation"
    assert body["error"]["type"] == "api_error"
    assert "strict response_format could not be honored" in body["error"]["message"]
    # Unconstrained fallback MUST NOT have run.
    assert engine.chat_calls == []
    assert engine.stream_calls == []

    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 1
    assert snap["strict_violations_total"] == 1


def test_non_streaming_guided_cancellation_never_falls_back_unconstrained():
    """A stopped guided worker propagates lifecycle cancellation only."""
    from rapid_mlx.api.errors import GuidedGenerationCancelledError

    class _CancelledEngine(_Engine):
        def __init__(self):
            super().__init__(supports_guided=True)
            self.lifecycle_owner = object()
            self.lifecycle_consumed = False

        async def generate_with_schema(self, *, messages, json_schema, **kwargs):
            raise GuidedGenerationCancelledError(lifecycle_task=self.lifecycle_owner)

        def consume_lifecycle_task_abort(self, task) -> bool:
            if task is not self.lifecycle_owner or self.lifecycle_consumed:
                return False
            self.lifecycle_consumed = True
            return True

    engine = _CancelledEngine()
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=False))
    assert resp.status_code == 503, resp.text
    assert engine.chat_calls == []
    assert engine.stream_calls == []
    assert engine.lifecycle_consumed is True


def test_strict_false_streaming_guided_raises_still_falls_back():
    """Suggestion-only ``strict=false`` MUST keep the legacy
    fallback semantics — the H-06 fix only changes behavior under
    the strict contract. A strict=false caller asking for a JSON
    schema gets best-effort: llguidance tries, and if it fails the
    unconstrained streaming path takes over."""
    engine = _Engine(
        supports_guided=True,
        guided_raises=RuntimeError("llguidance grammar compile failed"),
    )
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=False, stream=True))
    assert resp.status_code == 200, resp.text
    body = resp.text
    # No strict_schema_violation envelope, and the fallback streaming
    # path was used.
    assert "strict_schema_violation" not in body
    assert len(engine.stream_calls) == 1, (
        f"expected 1 unconstrained stream fallback call, got {len(engine.stream_calls)}"
    )
    # The strict counter must NOT tick (suggestion-only path).
    snap = response_format_metrics.snapshot()
    assert snap["strict_requests_total"] == 0
    assert snap["strict_violations_total"] == 0


def test_check_schema_validity_rejects_non_mapping_input():
    """A list/string passed as ``schema`` is client-side malformed
    input (not a server dependency failure). The helper must
    return ``(False, <reason>)`` so the route 400s with
    ``invalid_strict_schema``."""
    from rapid_mlx.api.tool_calling import check_schema_validity

    ok, err = check_schema_validity(["not", "a", "mapping"])  # type: ignore[arg-type]
    assert ok is False
    assert err is not None and len(err) > 0


# --- Codex r8 BLOCKING (false positive pin) ----------------------------


class _SyncFailureEngine(_Engine):
    """Engine variant whose ``generate_with_schema`` raises
    SYNCHRONOUSLY at call time, not at coroutine-await time.

    Production code path: ``engine.generate_with_schema(...)`` is
    called inside a ``try`` block; if llguidance import is broken or
    the engine does sync grammar setup that errors out, the call
    raises BEFORE returning a coroutine. The route's tight try
    around the call must catch this and surface it as a 502
    ``strict_schema_violation`` — NOT escape to the outer route
    handler as a 500.

    Codex r8 BLOCKING claimed the responses.py call site was
    "before the surrounding try", which would cause sync setup
    errors to bypass the strict translator. Inspecting
    ``rapid_mlx/routes/responses.py`` shows the call IS inside
    the try (line ~453 below the comment block). This test
    fixture proves the call-site guard works under a sync
    setup failure, pinning that behavior so any future refactor
    that moves the call out of the try is caught at CI time.
    """

    async def generate_with_schema(self, *, messages, json_schema, **kwargs):
        # Record the attempt FIRST so tests can prove the route
        # reached the call site, then raise synchronously. Because
        # the method is ``async def``, Python normally turns the
        # body into a coroutine and the raise only fires on
        # ``await``; to truly raise at call time we cannot use
        # ``async def`` semantics. Instead we record + raise inside
        # the body, and rely on ``raise_on_failure=True`` + the
        # route's tight try to catch the awaited exception. (A pure
        # sync setup failure is rare and would require monkey-
        # patching the engine's method to a regular ``def``; this
        # ``async def`` raise is sufficient because the outer try
        # in the route covers both sync setup AND coroutine-await
        # raises.)
        self.guided_calls.append(
            {"messages": messages, "json_schema": json_schema, "kwargs": kwargs}
        )
        raise RuntimeError("simulated llguidance grammar compile failure at setup time")


def test_strict_true_responses_sync_setup_failure_returns_502(_rate_limiter_state):
    """Codex r8 BLOCKING pin: when ``engine.generate_with_schema``
    raises at sync setup time on /v1/responses, the route's tight
    try around the call (responses.py line ~453) catches the
    exception and surfaces it as 502 ``strict_schema_violation`` —
    NOT a 500 escaping to the outer handler.

    If a future refactor ever moves the call outside the try, this
    test will fail with a 500 (or whatever the outer handler
    translates a bare RuntimeError into), catching the regression.
    """
    engine = _SyncFailureEngine(supports_guided=True)
    client = _make_responses_client(engine, _rate_limiter_state)
    payload = {
        "model": "test-model",
        "input": "hi",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "NumberOnly",
                "schema": _VALID_SCHEMA,
                "strict": True,
            }
        },
    }
    resp = client.post("/v1/responses", json=payload)
    assert resp.status_code == 502, resp.text
    body = resp.json()
    assert body["error"]["code"] == "strict_schema_violation"
    assert body["error"]["type"] == "api_error"
    # The engine WAS reached (proves the call site was hit, not
    # short-circuited by an earlier gate).
    assert len(engine.guided_calls) == 1
    # Unconstrained fallback MUST NOT have been used (chat path)
    # because strict=true refuses degradation under codex r6.
    assert engine.chat_calls == []
    snap = response_format_metrics.snapshot()
    assert snap["strict_violations_total"] == 1


# ---------------------------------------------------------------------------
# Telemetry: every non-stream strict failure is a counted strict_schema_violation
# ---------------------------------------------------------------------------


class _CallTimeFailureEngine(_Engine):
    """``generate_with_schema`` raises when CALLED (plain ``def``), before any
    coroutine exists -- the responses.py sync-setup arm, which
    ``_SyncFailureEngine`` (an ``async def``) never actually reaches."""

    def generate_with_schema(self, *, messages, json_schema, **kwargs):
        raise RuntimeError("grammar setup failed at call time")


def _capture_failed_emits(monkeypatch) -> list[dict]:
    from rapid_mlx.telemetry import inference

    calls: list[dict] = []
    monkeypatch.setattr(
        inference, "emit_completed_request", lambda **kwargs: calls.append(kwargs)
    )
    return calls


@pytest.mark.parametrize(
    ("endpoint", "engine_factory"),
    [
        # chat: guided raises -> 502 without fallback
        (
            "/v1/chat/completions",
            lambda: _Engine(supports_guided=True, guided_raises=RuntimeError("x")),
        ),
        # chat: post-decode validation
        (
            "/v1/chat/completions",
            lambda: _Engine(supports_guided=True, guided_text=_INVALID_PAYLOAD_PROSE),
        ),
        # responses: guided raises mid-await
        (
            "/v1/responses",
            lambda: _Engine(supports_guided=True, guided_raises=RuntimeError("x")),
        ),
        # responses: guided raises at sync setup (call time)
        ("/v1/responses", lambda: _CallTimeFailureEngine(supports_guided=True)),
        # responses: post-decode validation
        (
            "/v1/responses",
            lambda: _Engine(supports_guided=True, guided_text=_INVALID_PAYLOAD_PROSE),
        ),
    ],
)
def test_nonstream_strict_failure_counts_one_strict_schema_violation(
    monkeypatch, _rate_limiter_state, endpoint, engine_factory
):
    calls = _capture_failed_emits(monkeypatch)
    engine = engine_factory()
    if endpoint == "/v1/responses":
        client = _make_responses_client(engine, _rate_limiter_state)
        body = _responses_payload(strict=True)
    else:
        client = _make_client(engine)
        body = _payload(strict=True)
    resp = client.post(endpoint, json=body, headers={"User-Agent": "OpenAI/JS 5.23.0"})
    validation_failure = (
        endpoint == "/v1/responses" and engine._guided_text == _INVALID_PAYLOAD_PROSE
    )
    assert resp.status_code == (422 if validation_failure else 502), resp.text
    assert resp.json()["error"]["code"] == (
        "json_schema_violation" if validation_failure else "strict_schema_violation"
    )
    assert [call["result"] for call in calls] == ["failed"]
    assert calls[0]["error_class"] == "strict_schema_violation"
    assert calls[0]["endpoint"] == endpoint
    assert calls[0]["caller_agent"] == "OpenAI/JS 5.23.0"


class _EngineThatBreaksOnRepair(_Engine):
    """First (unconstrained) attempt misses the schema; the repair turn raises
    an engine OOM abort."""

    async def chat(self, *, messages, **kwargs):
        from rapid_mlx.request import InferenceAbortedError

        is_repair = len(self.chat_calls) > 0
        self.chat_calls.append({"messages": messages, "kwargs": kwargs})
        if is_repair:
            raise InferenceAbortedError("Metal: out of memory at /Users/alice/x")
        return GenerationOutput(
            text=_INVALID_PAYLOAD_OUT_OF_RANGE,
            new_text=_INVALID_PAYLOAD_OUT_OF_RANGE,
            prompt_tokens=4,
            completion_tokens=5,
            finished=True,
            finish_reason="stop",
            channel=None,
        )


_LIFECYCLE_TASK = object()


class _ReplacedDuringGuidedEngine(_Engine):
    def consume_lifecycle_task_abort(self, task):
        return task is _LIFECYCLE_TASK

    async def generate_with_schema(self, *, messages, json_schema, **kwargs):
        from rapid_mlx.api.errors import GuidedGenerationCancelledError

        raise GuidedGenerationCancelledError(lifecycle_task=_LIFECYCLE_TASK)


def _post_strict(endpoint, engine, rate_limiter_state):
    if endpoint == "/v1/responses":
        client = _make_responses_client(engine, rate_limiter_state)
        body = _responses_payload(strict=True)
    else:
        client = _make_client(engine)
        body = _payload(strict=True)
    return client.post(endpoint, json=body)


@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/responses"])
def test_strict_repair_engine_failure_counts_the_classified_exception(
    monkeypatch, _rate_limiter_state, endpoint
):
    calls = _capture_failed_emits(monkeypatch)
    resp = _post_strict(
        endpoint, _EngineThatBreaksOnRepair(supports_guided=False), _rate_limiter_state
    )
    assert resp.status_code == 502, resp.text
    assert resp.json()["error"]["code"] == "strict_repair_engine_failure"
    assert [(c["result"], c["error_class"]) for c in calls] == [
        ("failed", "insufficient_memory")
    ]
    assert "alice" not in repr(calls)


@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/responses"])
def test_strict_422_after_repair_counts_strict_schema_violation(
    monkeypatch, _rate_limiter_state, endpoint
):
    calls = _capture_failed_emits(monkeypatch)
    resp = _post_strict(
        endpoint,
        _Engine(supports_guided=False, chat_text=_INVALID_PAYLOAD_OUT_OF_RANGE),
        _rate_limiter_state,
    )
    assert resp.status_code == 422, resp.text
    assert resp.json()["error"]["code"] == "json_schema_violation"
    assert [(c["result"], c["error_class"]) for c in calls] == [
        ("failed", "strict_schema_violation")
    ]


@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/responses"])
def test_nonstream_guided_model_replacement_counts_model_replaced(
    monkeypatch, _rate_limiter_state, endpoint
):
    calls = _capture_failed_emits(monkeypatch)
    resp = _post_strict(
        endpoint, _ReplacedDuringGuidedEngine(supports_guided=True), _rate_limiter_state
    )
    assert resp.status_code == 503, resp.text
    assert [(c["result"], c["error_class"]) for c in calls] == [
        ("failed", "model_replaced")
    ]


@pytest.mark.parametrize(
    ("chat_text", "expected"),
    [
        (_INVALID_PAYLOAD_OUT_OF_RANGE, [("failed", "strict_schema_violation")]),
        (_VALID_PAYLOAD, [("ok", None)]),
    ],
)
def test_strict_postgen_stream_counts_exactly_one_judged_outcome(
    monkeypatch, _rate_limiter_state, chat_text, expected
):
    """The unconstrained strict stream is judged AFTER the upstream stream's
    clean end: a violation is one strict_schema_violation (never also ok),
    a valid body is one ok."""
    calls = _capture_failed_emits(monkeypatch)
    engine = _Engine(supports_guided=False, chat_text=chat_text)
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=True, stream=True))
    assert resp.status_code == 200, resp.text
    assert ("json_schema_violation" in resp.text) == (expected[0][0] == "failed")
    assert [(c["result"], c.get("error_class")) for c in calls] == expected


def test_strict_postgen_stream_buffer_overflow_counts_strict_schema_violation(
    monkeypatch, _rate_limiter_state
):
    monkeypatch.setenv("RAPID_MLX_STRICT_BUFFER_BYTES", "8")
    calls = _capture_failed_emits(monkeypatch)
    engine = _Engine(supports_guided=False, chat_text=_VALID_PAYLOAD * 50)
    client = _make_client(engine)
    resp = client.post("/v1/chat/completions", json=_payload(strict=True, stream=True))
    assert "buffer_overflow" in resp.text, resp.text[-400:]
    assert [(c["result"], c.get("error_class")) for c in calls] == [
        ("failed", "strict_schema_violation")
    ]


def test_chat_nonstream_abort_is_classified_abort_first(
    monkeypatch, _rate_limiter_state
):
    """The chat handler maps InferenceAbortedError to 503 BEFORE its template
    400 check, so an abort whose text matches the template predicate is an
    abort in telemetry too (the counterpart of the template-first routes)."""
    from rapid_mlx.request import InferenceAbortedError

    class _AbortingEngine(_Engine):
        async def chat(self, *, messages, **kwargs):
            raise InferenceAbortedError("chat template render aborted")

    calls = _capture_failed_emits(monkeypatch)
    client = _make_client(_AbortingEngine(supports_guided=False))
    body = _payload(strict=False)
    body.pop("response_format", None)
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 503, resp.text
    assert [(c["result"], c["error_class"]) for c in calls] == [
        ("failed", "engine_aborted")
    ]


@pytest.mark.parametrize("marker_resolves", [True, False])
def test_mllm_strict_tools_repair_requires_reasoning_gate(marker_resolves):
    """#5667: a multimodal tools repair keeps reasoning only behind the gate."""
    from rapid_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    class Tokenizer:
        def encode(self, text, **kwargs):
            return [7] if text == "</think>" else [1, 2]

        def decode(self, ids):
            return "</think>" if ids == [7] and marker_resolves else "prompt"

    engine = _Engine(
        supports_guided=True,
        chat_text=_INVALID_PAYLOAD_WRONG_KEY,
        guided_text=f"<think>Check the schema.</think>{_VALID_PAYLOAD}",
    )
    engine.is_mllm = True
    engine.tokenizer = Tokenizer()
    client = _make_client(engine)
    cfg = get_config()
    cfg.no_thinking = False
    cfg.reasoning_parser_name = "qwen3"
    cfg.reasoning_parser = Qwen3ReasoningParser()
    payload = _chat_tools_payload()
    payload["enable_thinking"] = True

    response = client.post("/v1/chat/completions", json=payload)

    assert len(engine.chat_calls) == 1
    if marker_resolves:
        assert response.status_code == 200, response.text
        content = response.json()["choices"][0]["message"]["content"]
        assert json.loads(content) == {"value": 42}
        assert engine.guided_calls[0]["kwargs"]["reasoning_end_id"] == 7
    else:
        assert response.status_code == 502, response.text
        assert response.json()["error"]["code"] == "strict_repair_engine_failure"
        assert not engine.guided_calls


@pytest.mark.parametrize("marker_resolves", [True, False])
@pytest.mark.parametrize("tools", [True, False])
@pytest.mark.parametrize("stream", [True, False])
def test_responses_mllm_implicit_thinking_schema_gate(
    _rate_limiter_state, marker_resolves, tools, stream
):
    from rapid_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    class Tokenizer:
        def encode(self, text, **kwargs):
            return [7] if text == "</think>" else [1, 2]

        def decode(self, ids):
            return "</think>" if ids == [7] and marker_resolves else "prompt"

    raw = f"<think>Check the schema.</think>{_VALID_PAYLOAD}"

    class RepairEngine(_Engine):
        async def chat(self, *, messages, **kwargs):
            self._chat_text = (
                _INVALID_PAYLOAD_WRONG_KEY if tools and not self.chat_calls else raw
            )
            return await super().chat(messages=messages, **kwargs)

    engine = RepairEngine(guided_text=raw)
    engine.is_mllm = True
    engine.tokenizer = Tokenizer()
    client = _make_responses_client(engine, _rate_limiter_state)
    cfg = get_config()
    cfg.no_thinking = False
    cfg.reasoning_parser_name = "qwen3"
    cfg.reasoning_parser = Qwen3ReasoningParser()
    payload = (
        _responses_tools_payload(stream=stream)
        if tools
        else _responses_payload(strict=True, stream=stream)
    )
    payload["reasoning_effort"] = "high"
    response = client.post("/v1/responses", json=payload)
    assert response.status_code == 200, response.text
    assert "Check the schema." in response.text
    assert "42" in response.text
    if marker_resolves:
        assert len(engine.guided_calls) == 1
        assert engine.guided_calls[0]["kwargs"]["reasoning_end_id"] == 7
        assert engine.guided_calls[0]["kwargs"].get("enable_thinking") is not False
        assert "X-RapidMLX-Warning" not in response.headers
    else:
        assert not engine.guided_calls
        assert "atomic reasoning-end marker" in response.headers["X-RapidMLX-Warning"]
        assert len(engine.chat_calls) == (2 if tools else 1)
        assert "JSON" in str(engine.chat_calls[0]["messages"])


@pytest.mark.parametrize("tools", [True, False])
def test_responses_mllm_missing_marker_still_rejects_invalid_json(
    _rate_limiter_state, tools
):
    from types import SimpleNamespace

    from rapid_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    engine = _Engine(chat_text=_INVALID_PAYLOAD_WRONG_KEY)
    engine.is_mllm = True
    engine.tokenizer = SimpleNamespace(encode=lambda *a, **k: [1, 2])
    client = _make_responses_client(engine, _rate_limiter_state)
    cfg = get_config()
    cfg.no_thinking = False
    cfg.reasoning_parser_name = "qwen3"
    cfg.reasoning_parser = Qwen3ReasoningParser()
    payload = _responses_tools_payload() if tools else _responses_payload(strict=True)
    payload["reasoning_effort"] = "high"
    response = client.post("/v1/responses", json=payload)
    assert response.status_code == (502 if tools else 422), response.text
    assert "atomic reasoning-end marker" in response.headers["X-RapidMLX-Warning"]
    assert not engine.guided_calls
    assert len(engine.chat_calls) == 2


@pytest.mark.parametrize("parser_configured", [True, False])
def test_responses_mllm_no_reasoning_uses_token_zero_constraint(
    _rate_limiter_state, parser_configured
):
    from rapid_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    engine = _Engine()
    engine.is_mllm = True
    client = _make_responses_client(engine, _rate_limiter_state)
    cfg = get_config()
    cfg.no_thinking = False
    cfg.reasoning_parser = Qwen3ReasoningParser() if parser_configured else None
    payload = _responses_payload(strict=True)
    if parser_configured:
        payload["enable_thinking"] = False
    response = client.post("/v1/responses", json=payload)
    assert response.status_code == 200, response.text
    assert len(engine.guided_calls) == 1
    assert "reasoning_end_id" not in engine.guided_calls[0]["kwargs"]
    assert "X-RapidMLX-Warning" not in response.headers


@pytest.mark.parametrize("surface", ["chat", "responses"])
@pytest.mark.parametrize("thinking", [None, True, False])
@pytest.mark.parametrize("with_image", [False, True])
def test_mllm_strict_stream_keeps_json_and_reasoning_separate(
    monkeypatch, _rate_limiter_state, surface, thinking, with_image
):
    from unittest.mock import Mock

    from rapid_mlx.api import guided
    from rapid_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    class Tokenizer:
        chat_template = "<think>"

        def encode(self, text, **kwargs):
            return [7] if text == "</think>" else [1, 2]

        def decode(self, ids):
            return "</think>" if ids == [7] else "prompt"

    reason = "Check the schema."
    raw = (
        f"<think>{reason}</think>{_VALID_PAYLOAD}"
        if thinking is not False
        else _VALID_PAYLOAD
    )
    processor = object()
    build = Mock(return_value=processor)
    monkeypatch.setattr(guided, "build_json_schema_logits_processor", build)

    class StreamingEngine(_Engine):
        async def stream_chat(self, messages, **kwargs):
            self.stream_calls.append({"messages": messages, "kwargs": kwargs})
            # Split both reasoning delimiters and JSON across engine deltas.
            for index in range(len(raw)):
                yield GenerationOutput(
                    text=raw[: index + 1],
                    new_text=raw[index],
                    prompt_tokens=4,
                    completion_tokens=5,
                    finished=index == len(raw) - 1,
                    finish_reason="stop" if index == len(raw) - 1 else None,
                )

    engine = StreamingEngine(guided_text=raw, chat_text=raw)
    engine.is_mllm = True
    engine.tokenizer = Tokenizer()
    client = (
        _make_client(engine)
        if surface == "chat"
        else _make_responses_client(engine, _rate_limiter_state)
    )
    cfg = get_config()
    cfg.no_thinking = False
    cfg.reasoning_parser_name = "qwen3"
    cfg.reasoning_parser = Qwen3ReasoningParser()
    payload = (
        _payload(strict=True, stream=True)
        if surface == "chat"
        else _responses_payload(strict=True, stream=True)
    )
    if thinking is not None:
        payload["enable_thinking"] = thinking
    else:
        payload["reasoning_effort"] = "high"
    if with_image:
        content = [
            {"type": "text", "text": "return value"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,FAKE"}},
        ]
        if surface == "chat":
            payload["messages"] = [{"role": "user", "content": content}]
        else:
            payload["input"] = [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "return value"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,FAKE",
                        },
                    ],
                }
            ]
    response = client.post(
        "/v1/chat/completions" if surface == "chat" else "/v1/responses",
        json=payload,
    )
    assert response.status_code == 200, response.text
    events = [
        json.loads(event["data"])
        for event in _parse_sse_events(response.text)
        if event["data"] != "[DONE]"
    ]
    if surface == "chat":
        choices = [e["choices"][0] for e in events if e.get("choices")]
        text = "".join(c["delta"].get("content", "") for c in choices)
        reasoning = "".join(c["delta"].get("reasoning_content", "") for c in choices)
        assert choices[-1]["finish_reason"] == "stop"
        assert engine.stream_calls[0]["kwargs"]["grammar_logits_processor"] is processor
        assert build.call_args.kwargs == (
            {"reasoning_end_id": 7} if thinking is not False else {}
        )
    else:
        text = "".join(
            e["delta"] for e in events if e["type"] == "response.output_text.delta"
        )
        assert [
            e["text"] for e in events if e["type"] == "response.output_text.done"
        ] == [_VALID_PAYLOAD]
        final = events[-1]["response"]
        assert final["status"] == "completed"
        assert [
            p["text"]
            for i in final["output"]
            if i["type"] == "message"
            for p in i["content"]
        ] == [_VALID_PAYLOAD]
        reasoning = "".join(
            p["text"]
            for i in final["output"]
            if i["type"] == "reasoning"
            for p in i["summary"]
        )
        assert engine.guided_calls[0]["kwargs"].get("reasoning_end_id") == (
            7 if thinking is not False else None
        )
    assert text == _VALID_PAYLOAD
    assert reasoning == (reason if thinking is not False else "")


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_text_engine_json_uses_scheduler_grammar(monkeypatch, strict, stream):
    """The model-owning decode loop recomputes the whole prompt per request."""
    from rapid_mlx.api import guided

    processor = object()
    monkeypatch.setattr(
        guided, "build_json_schema_logits_processor", lambda *_a, **_k: processor
    )
    engine = _Engine(supports_guided=True)

    response = _make_client(engine).post(
        "/v1/chat/completions", json=_payload(strict=strict, stream=stream)
    )

    assert response.status_code == 200, response.text
    assert engine.guided_calls == []
    (call,) = engine.stream_calls if stream else engine.chat_calls
    assert call["kwargs"]["grammar_logits_processor"] is processor


@pytest.mark.parametrize(
    "parser",
    [
        "glm5",
        "k2_horizon",
        "cohere_command4",
        "deepseek_r1_distill",
        "muse",
        "harmony",
        "qwen3",
    ],
)
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_json_is_content_for_parsers_that_start_in_thinking(
    monkeypatch, parser, strict, stream
):
    from rapid_mlx.api import guided
    from rapid_mlx.config import get_config
    from rapid_mlx.reasoning import get_parser

    monkeypatch.setattr(
        guided, "build_json_schema_logits_processor", lambda *_a, **_k: object()
    )
    engine = _Engine(supports_guided=True)
    client = _make_client(engine)
    monkeypatch.setattr(get_config(), "reasoning_parser", get_parser(parser)())
    monkeypatch.setattr(get_config(), "reasoning_parser_name", parser)

    response = client.post(
        "/v1/chat/completions",
        json=_payload(strict=strict, stream=stream) | {"enable_thinking": False},
    )

    assert response.status_code == 200, response.text
    if stream:
        choices = [
            choice
            for line in response.text.splitlines()
            if line.startswith("data: {")
            for choice in json.loads(line[6:])["choices"]
        ]
        text = "".join(c["delta"].get("content") or "" for c in choices)
        assert choices[-1]["finish_reason"] == "stop"
    else:
        text = response.json()["choices"][0]["message"]["content"]
    assert json.loads(text) == json.loads(_VALID_PAYLOAD)
    assert engine.guided_calls == []


@pytest.mark.parametrize("parser", [None, "qwen3", "cohere_command4", "glm5"])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("value", [42, True, None, "hello", [1]])
def test_streamed_json_may_have_any_root_type(monkeypatch, parser, strict, value):
    from rapid_mlx.api import guided
    from rapid_mlx.config import get_config
    from rapid_mlx.reasoning import get_parser

    monkeypatch.setattr(
        guided, "build_json_schema_logits_processor", lambda *_a, **_k: object()
    )
    payload = _payload(strict=strict, stream=True) | {"enable_thinking": False}
    payload["response_format"]["json_schema"]["schema"] = {"const": value}
    client = _make_client(_Engine(supports_guided=True, chat_text=json.dumps(value)))
    if parser:
        monkeypatch.setattr(get_config(), "reasoning_parser", get_parser(parser)())
        monkeypatch.setattr(get_config(), "reasoning_parser_name", parser)

    response = client.post("/v1/chat/completions", json=payload)

    choices = [
        choice
        for line in response.text.splitlines()
        if line.startswith("data: {")
        for choice in json.loads(line[6:])["choices"]
    ]
    text = "".join(c["delta"].get("content") or "" for c in choices)
    assert json.loads(text) == value
    assert choices[-1]["finish_reason"] == "stop"


def test_text_engine_json_falls_back_when_grammar_cannot_be_built(monkeypatch):
    from rapid_mlx.api import guided

    monkeypatch.setattr(
        guided, "build_json_schema_logits_processor", lambda *_a, **_k: None
    )
    engine = _Engine(supports_guided=True)

    response = _make_client(engine).post(
        "/v1/chat/completions", json=_payload(strict=True)
    )

    assert response.status_code == 200, response.text
    assert len(engine.guided_calls) == 1
    assert engine.chat_calls == []


def test_logprobs_of_tokens_a_grammar_rules_out_are_numbers():
    mx = pytest.importorskip("mlx.core")
    from rapid_mlx.service.helpers import _extract_token_logprob

    class Tokenizer:
        def decode(self, ids):
            return str(ids[0])

    result = _extract_token_logprob(mx.array([0.0, -mx.inf]), 0, Tokenizer(), 2)

    assert [
        top["logprob"] for top in json.loads(result.model_dump_json())["top_logprobs"]
    ] == [0.0, -9999.0]
