# SPDX-License-Identifier: Apache-2.0
"""User ``stop`` strings match the answer of a ``<think>`` model, not its
reasoning.

The ``<think>`` counterpart of #1049 (harmony final-channel scoping). A
reasoning model that writes a client stop string while it thinks used to
end the request inside the ``<think>`` block, so ``content`` came back
empty: ``stop=["10"]`` on "count to 10" fires while the model counts in its
reasoning, and an agent's ``</execute_bash>`` stop fires while the model
plans which action to take.

This module runs without MLX:

1. The pure helpers in ``rapid_mlx.reasoning.think_stop``.
2. Routes: chat / Anthropic attach the scope when a ``<think>`` reasoning
   parser is configured and the request sets ``stop``.

The scheduler integration lives in ``test_think_stop_scheduler.py`` (MLX
lane), and engine dispatch of the scope to both lanes in
``test_lane_parity_contract.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from rapid_mlx.reasoning.think_stop import (
    ReasoningStopScope,
    answer_start,
    build_reasoning_stop_scope,
    find_stop_in_answer,
)

PROMPT_OPENED = ReasoningStopScope("<think>", "</think>", starts_in_reasoning=True)
MODEL_OPENED = ReasoningStopScope("<think>", "</think>", starts_in_reasoning=False)

# Qwen3.5-style: the template opens <think> in the prompt, the model counts
# in its reasoning, closes it, and answers.
COUNTING = "I will count 1 to 10 and stop at 10.\n</think>\n\n1\n2\n9\n10\n11"
COUNTING_ANSWER_BEFORE_STOP = (
    "I will count 1 to 10 and stop at 10.\n</think>\n\n1\n2\n9\n"
)


# ---------------------------------------------------------------------------
# Layer 1: helpers
# ---------------------------------------------------------------------------


def test_prompt_opened_reasoning_is_stop_agnostic():
    text = "The action ends with </execute_bash>, so I will"
    assert answer_start(text, PROMPT_OPENED) is None
    assert find_stop_in_answer(text, ["</execute_bash>"], PROMPT_OPENED) is None


def test_stop_matches_the_answer_occurrence_not_the_reasoning_one():
    match = find_stop_in_answer(COUNTING, ["10"], PROMPT_OPENED)
    assert match is not None
    stop_str, idx = match
    assert stop_str == "10"
    assert COUNTING[:idx] == COUNTING_ANSWER_BEFORE_STOP


def test_model_opened_reasoning_is_stop_agnostic_until_close():
    reasoning = "<think>\nmention STOP while thinking"
    assert find_stop_in_answer(reasoning, ["STOP"], MODEL_OPENED) is None
    text = reasoning + "</think>answer STOP tail"
    stop_str, idx = find_stop_in_answer(text, ["STOP"], MODEL_OPENED)
    assert text[:idx].endswith("</think>answer ")


@pytest.mark.parametrize("partial", ["", "  ", "<", "<thi", "\n<think"])
def test_partial_opener_waits(partial):
    """Output that may still become ``<think>`` is not classified yet."""
    assert answer_start(partial, MODEL_OPENED) is None


@pytest.mark.parametrize("partial", ["<", "<thi"])
def test_terminal_partial_opener_is_plain_answer_text(partial):
    """An EOS/length boundary resolves an incomplete opener as answer text."""
    assert answer_start(partial, MODEL_OPENED, terminal=True) == 0
    assert find_stop_in_answer(partial, ["<"], MODEL_OPENED, terminal=True) == ("<", 0)


def test_no_reasoning_keeps_raw_stream_semantics():
    """A thinking-off answer (no markers) matches exactly as before,
    including the first-listed-stop-wins iteration order."""
    text = "B then A"
    assert answer_start(text, MODEL_OPENED) == 0
    assert find_stop_in_answer(text, ["A", "B"], MODEL_OPENED) == ("A", 7)


def test_plain_answer_end_marker_does_not_retroactively_open_reasoning():
    """Thinking-off text may mention ``</think>`` as ordinary content."""
    text = "STOP before a literal </think> marker"
    assert answer_start(text, MODEL_OPENED) == 0
    assert find_stop_in_answer(text, ["STOP"], MODEL_OPENED) == ("STOP", 0)


def test_stop_spanning_the_close_marker_is_not_an_answer_stop():
    text = "ends with 1</think>0 ok"
    assert find_stop_in_answer(text, ["10"], PROMPT_OPENED) is None


def test_separator_after_close_is_not_answer_text():
    """The template's whitespace after ``</think>`` is stripped from
    ``content`` by the parser, so a ``\\n`` stop applies inside the answer."""
    text = "why</think>\n\nA\nB"
    stop_str, idx = find_stop_in_answer(text, ["\n"], PROMPT_OPENED)
    assert text[:idx] == "why</think>\n\nA"
    # Only the separator so far: nothing to match yet.
    assert find_stop_in_answer("why</think>\n\n", ["\n"], PROMPT_OPENED) is None


def test_empty_stop_strings_are_ignored():
    assert find_stop_in_answer("x</think>a", ["", "a"], PROMPT_OPENED) == ("a", 9)


def test_scope_for_think_tag_parsers_and_unsupported_parsers():
    from rapid_mlx.reasoning import get_parser

    for name in ("qwen3", "deepseek_r1"):
        scope = build_reasoning_stop_scope(get_parser(name)(), starts_in_reasoning=True)
        assert scope == PROMPT_OPENED
    assert build_reasoning_stop_scope(None, starts_in_reasoning=True) is None
    # Harmony models are scoped by the scheduler's family gate (#1049).
    harmony = get_parser("gpt_oss")()
    assert build_reasoning_stop_scope(harmony, starts_in_reasoning=True) is None


def test_scope_rejects_a_think_parser_with_empty_markers():
    from rapid_mlx.reasoning import get_parser

    parser_type = type(get_parser("qwen3")())

    class EmptyStartParser(parser_type):
        @property
        def start_token(self):
            return ""

    assert (
        build_reasoning_stop_scope(EmptyStartParser(), starts_in_reasoning=True) is None
    )


@pytest.mark.parametrize("starts_in_reasoning", [False, True])
def test_inkling_report_stop_matches_only_answer(starts_in_reasoning):
    from rapid_mlx.reasoning.inkling_parser import (
        END,
        TEXT,
        THINKING,
        InklingReasoningParser,
    )

    parser = InklingReasoningParser()
    raw = THINKING + "Question: 17*23" + END + TEXT + "391"
    assert parser.extract_reasoning(raw) == ("Question: 17*23", "391")
    scope = build_reasoning_stop_scope(parser, starts_in_reasoning=starts_in_reasoning)
    assert scope is not None
    start = raw.index(TEXT) + len(TEXT)
    for end in range(len(raw) + 1):
        assert find_stop_in_answer(raw[:end], ["Question:"], scope) is None
    assert answer_start(raw, scope) == start
    assert find_stop_in_answer(raw + "Question: tail", ["Question:"], scope) == (
        "Question:",
        len(raw),
    )


@pytest.mark.parametrize("with_close", [False, True])
def test_inkling_answer_starts_at_text_block_after_header(with_close):
    from rapid_mlx.reasoning.inkling_parser import (
        END,
        MESSAGE,
        TEXT,
        THINKING,
        InklingReasoningParser,
    )

    scope = build_reasoning_stop_scope(
        InklingReasoningParser(), starts_in_reasoning=False
    )
    raw = MESSAGE + "Question: header" + THINKING + "Question: reasoning"
    if with_close:
        raw += END + MESSAGE + "Question: next header"
    for terminal in (False, True):
        assert find_stop_in_answer(raw, ["Question:"], scope, terminal=terminal) is None
        assert answer_start(raw + TEXT[:-1], scope, terminal=terminal) is None
    raw += TEXT
    assert answer_start(raw, scope) == len(raw)
    assert find_stop_in_answer(raw + "Question:", ["Question:"], scope) == (
        "Question:",
        len(raw),
    )
    assert find_stop_in_answer(raw + "\nanswer", ["\n"], scope) == ("\n", len(raw))


def test_inkling_quoted_tool_marker_does_not_start_answer():
    from rapid_mlx.reasoning.inkling_parser import (
        END,
        TEXT,
        TOOL,
        InklingReasoningParser,
    )

    scope = build_reasoning_stop_scope(
        InklingReasoningParser(), starts_in_reasoning=False
    )
    raw = TOOL + '{"value":"' + TEXT + 'Question:"}' + END
    assert find_stop_in_answer(raw, ["Question:"], scope) is None
    raw += TEXT
    assert find_stop_in_answer(raw + "Question:", ["Question:"], scope) == (
        "Question:",
        len(raw),
    )


@pytest.mark.parametrize("suffix", ["", " tail"])
@pytest.mark.parametrize("padding", ["", "x" * 1024])
def test_inkling_non_prefix_replacement_resets_pending_parser(suffix, padding):
    from rapid_mlx.reasoning.inkling_parser import (
        TEXT,
        THINKING,
        InklingReasoningParser,
    )

    scope = build_reasoning_stop_scope(
        InklingReasoningParser(), starts_in_reasoning=False
    )
    previous = THINKING + padding + TEXT[:-1] + "\ufffd"
    assert answer_start(previous, scope) is None
    replaced = THINKING + padding + TEXT + suffix
    assert len(replaced) >= len(previous)
    assert not replaced.startswith(previous)
    start = len(THINKING + padding + TEXT)
    assert answer_start(replaced, scope) == start
    assert find_stop_in_answer(replaced + "STOP", ["STOP"], scope) == (
        "STOP",
        len(replaced),
    )


@pytest.mark.parametrize("suffix", ["", " tail"])
def test_inkling_cached_answer_start_recomputes_when_marker_moves(suffix):
    from rapid_mlx.reasoning.inkling_parser import (
        TEXT,
        THINKING,
        InklingReasoningParser,
    )

    scope = build_reasoning_stop_scope(
        InklingReasoningParser(), starts_in_reasoning=False
    )
    previous = THINKING + TEXT + " STOP"
    start = len(THINKING + TEXT)
    assert answer_start(previous, scope) == start
    replaced = THINKING + "x" + TEXT + "STOP" + suffix
    assert len(replaced) >= len(previous)
    assert not replaced.startswith(previous)

    # The marker moved, so the cached offset is stale and must be recomputed.
    assert answer_start(replaced, scope) == start + 1
    assert find_stop_in_answer(replaced, ["STOP"], scope) == ("STOP", start + 1)


def test_inkling_scan_state_tracks_decoded_text_by_reference():
    from rapid_mlx.reasoning.inkling_parser import THINKING, InklingReasoningParser

    scope = build_reasoning_stop_scope(
        InklingReasoningParser(), starts_in_reasoning=False
    )
    decoded = THINKING
    for chunk in ("", "x" * 32, "y" * 1024, "z" * 100_000):
        decoded += chunk
        assert answer_start(decoded, scope) is None
        state = scope._inkling_state
        assert state.scanned == len(decoded)
        assert state.scanned_text is decoded


def test_inkling_answer_start_is_cached_after_text_marker(monkeypatch):
    from rapid_mlx.reasoning.inkling_parser import (
        TEXT,
        THINKING,
        InklingBlocks,
        InklingReasoningParser,
    )

    fed = []
    feed = InklingBlocks.feed

    def counted_feed(self, text, final=False):
        fed.append(len(text))
        return feed(self, text, final=final)

    monkeypatch.setattr(InklingBlocks, "feed", counted_feed)
    scope = build_reasoning_stop_scope(
        InklingReasoningParser(), starts_in_reasoning=False
    )
    raw = THINKING + "reasoning" + TEXT
    start = len(raw)
    assert answer_start(raw, scope) == start
    initial_feeds = fed.copy()
    raw += "x" * 100_000
    for terminal in (False, True):
        assert answer_start(raw, scope, terminal=terminal) == start
        assert find_stop_in_answer(raw, ["STOP"], scope, terminal=terminal) is None
        assert find_stop_in_answer(raw + "STOP", ["STOP"], scope) == ("STOP", len(raw))
    assert fed == initial_feeds


def test_inkling_answer_start_feeds_only_new_text_before_marker(monkeypatch):
    from rapid_mlx.reasoning.inkling_parser import (
        END,
        TEXT,
        THINKING,
        TOOL,
        InklingBlocks,
        InklingReasoningParser,
    )

    fed = []
    feed = InklingBlocks.feed

    def counted_feed(self, text, final=False):
        fed.append(text)
        return feed(self, text, final=final)

    monkeypatch.setattr(InklingBlocks, "feed", counted_feed)
    scope = build_reasoning_stop_scope(
        InklingReasoningParser(), starts_in_reasoning=False
    )
    raw = THINKING + "x" * 100_000 + END + TOOL + '{"value":"'
    # Split the quoted marker and closing quote across calls as well.
    chunks = [raw[i : i + 1024] for i in range(0, len(raw), 1024)]
    chunks += list(TEXT + '"}' + END)
    chunks += list(TEXT[:-1])
    decoded = ""
    for chunk in chunks:
        decoded += chunk
        assert answer_start(decoded, scope) is None
    decoded += TEXT[-1]
    assert answer_start(decoded, scope) == len(decoded)
    assert "".join(fed) == decoded
    assert max(map(len, fed)) <= 1024


@pytest.mark.parametrize("parser_name", ["inkling", "qwen3", None])
@pytest.mark.parametrize("registered", [False, True])
def test_stop_scope_helper_supports_inkling_and_existing_parsers(
    monkeypatch, parser_name, registered
):
    from rapid_mlx.reasoning import get_parser
    from rapid_mlx.service import helpers

    parser = get_parser(parser_name)() if parser_name else None
    engine = SimpleNamespace(tokenizer=SimpleNamespace(chat_template=""))
    entry = SimpleNamespace(engine=engine, reasoning_parser=parser_name)
    cfg = SimpleNamespace(
        no_thinking=False,
        reasoning_parser=None if registered else parser,
        model_registry=SimpleNamespace(get_entry=lambda _model: entry)
        if registered
        else None,
        model_name="inkling-stop-test",
        model_path="inkling-stop-test",
    )
    monkeypatch.setattr(helpers, "get_config", lambda: cfg)
    request = SimpleNamespace(model="inkling-stop-test", stop=["Question:"])
    expected = build_reasoning_stop_scope(parser, starts_in_reasoning=False)
    result = helpers.reasoning_stop_scope_kwargs(engine, request)
    assert result == ({"reasoning_stop_scope": expected} if parser else {})
    if parser:
        assert result["reasoning_stop_scope"] is not None
    if parser_name == "qwen3":
        assert expected == MODEL_OPENED


# ---------------------------------------------------------------------------
# Layer 2: routes attach the scope
# ---------------------------------------------------------------------------

_THINK_TEMPLATE = (
    "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}"
)


class _RecordingEngine:
    preserve_native_tool_format = False
    supports_guided_generation = False
    is_mllm = False

    def __init__(self) -> None:
        self.tokenizer = SimpleNamespace(chat_template=_THINK_TEMPLATE)
        self.calls: list[dict[str, Any]] = []

    def build_prompt(self, messages, **_kwargs):
        return "PROMPT"

    @staticmethod
    def _output():
        from rapid_mlx.engine.base import GenerationOutput

        return GenerationOutput(
            text="reasoning</think>answer",
            new_text="reasoning</think>answer",
            tokens=[1],
            prompt_tokens=2,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    async def chat(self, messages, **kwargs):
        self.calls.append(kwargs)
        return self._output()

    async def stream_chat(self, messages, **kwargs):
        self.calls.append(kwargs)
        yield self._output()


def _client(surface: str, engine: _RecordingEngine, *, parser_name: str | None):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from rapid_mlx.config import reset_config
    from rapid_mlx.middleware.exception_handlers import install_exception_handlers
    from rapid_mlx.reasoning import get_parser

    cfg = reset_config()
    cfg.engine = engine
    cfg.model_name = "think-stop-test"
    cfg.model_path = "think-stop-test"
    cfg.model_registry = None
    cfg.reasoning_parser = get_parser(parser_name)() if parser_name else None
    cfg.reasoning_parser_name = parser_name
    cfg.tool_parser = None
    cfg.tool_call_parser = None
    if surface == "chat":
        from rapid_mlx.routes.chat import router
    else:
        from rapid_mlx.routes.anthropic import router
    app = FastAPI()
    install_exception_handlers(app)
    app.include_router(router)
    return TestClient(app)


def _post(
    surface: str,
    *,
    parser_name: str | None,
    stop: list[str] | None,
    stream: bool,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """Send one request and return the kwargs the engine received."""
    from rapid_mlx.config import reset_config

    engine = _RecordingEngine()
    client = _client(surface, engine, parser_name=parser_name)
    body: dict[str, Any] = {
        "model": "think-stop-test",
        "messages": [{"role": "user", "content": "count to 10"}],
        "max_tokens": 64,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if stop is not None:
        body["stop" if surface == "chat" else "stop_sequences"] = stop
    path = "/v1/chat/completions" if surface == "chat" else "/v1/messages"
    try:
        if stream:
            with client.stream("POST", path, json=body) as response:
                assert response.status_code == 200, response.text
                list(response.iter_lines())
        else:
            response = client.post(path, json=body)
            assert response.status_code == 200, response.text
        return engine.calls[-1]
    finally:
        reset_config()


_SURFACES = pytest.mark.parametrize("surface", ["chat", "anthropic"])
_STREAM = pytest.mark.parametrize("stream", [False, True], ids=["generate", "stream"])


@_SURFACES
@_STREAM
def test_routes_attach_the_scope_for_a_think_parser(surface, stream):
    kwargs = _post(surface, parser_name="qwen3", stop=["10"], stream=stream)
    assert kwargs["reasoning_stop_scope"] == PROMPT_OPENED


@_SURFACES
def test_thinking_off_scope_does_not_start_in_reasoning(surface):
    """With thinking disabled the template does not open ``<think>``, so an
    answer without markers is matched from its first character, as before."""
    kwargs = _post(
        surface, parser_name="qwen3", stop=["10"], stream=False, enable_thinking=False
    )
    assert kwargs["reasoning_stop_scope"] == MODEL_OPENED


@_SURFACES
@pytest.mark.parametrize(
    ("parser_name", "stop"),
    [("qwen3", None), (None, ["10"]), ("gpt_oss", ["10"])],
    ids=["no-stop", "no-reasoning-parser", "harmony-parser"],
)
def test_routes_leave_other_requests_unscoped(surface, parser_name, stop):
    kwargs = _post(surface, parser_name=parser_name, stop=stop, stream=False)
    assert "reasoning_stop_scope" not in kwargs


def test_multimodel_scope_uses_the_selected_entry_not_the_global_parser():
    """A reasoning sidecar gets its parser even when the default is plain."""
    from rapid_mlx.config import reset_config
    from rapid_mlx.service.helpers import reasoning_stop_scope_kwargs

    engine = _RecordingEngine()
    entry = SimpleNamespace(engine=engine, reasoning_parser="qwen3")
    registry = SimpleNamespace(get_entry=lambda _model: entry)
    request = SimpleNamespace(
        model="reasoning-sidecar",
        stop=["10"],
        tools=None,
        enable_thinking=None,
        chat_template_kwargs={"enable_thinking": True},
    )
    cfg = reset_config()
    cfg.model_registry = registry
    cfg.reasoning_parser = None
    cfg.reasoning_parser_name = None
    try:
        assert reasoning_stop_scope_kwargs(engine, request) == {
            "reasoning_stop_scope": PROMPT_OPENED
        }
    finally:
        reset_config()


def test_multimodel_plain_entry_does_not_borrow_the_global_parser():
    """A plain sidecar keeps raw stops when the default model reasons."""
    from rapid_mlx.config import reset_config
    from rapid_mlx.reasoning import get_parser
    from rapid_mlx.service.helpers import reasoning_stop_scope_kwargs

    engine = _RecordingEngine()
    entry = SimpleNamespace(engine=engine, reasoning_parser=None)
    registry = SimpleNamespace(get_entry=lambda _model: entry)
    request = SimpleNamespace(
        model="plain-sidecar",
        stop=["10"],
        tools=None,
        enable_thinking=None,
        chat_template_kwargs={"enable_thinking": True},
    )
    cfg = reset_config()
    cfg.model_registry = registry
    cfg.reasoning_parser = get_parser("qwen3")()
    cfg.reasoning_parser_name = "qwen3"
    try:
        assert reasoning_stop_scope_kwargs(engine, request) == {}
    finally:
        reset_config()


def test_multimodel_scope_fails_closed_on_registry_replacement():
    """Do not attach a replacement entry's parser to a retired engine."""
    from rapid_mlx.config import reset_config
    from rapid_mlx.service.helpers import reasoning_stop_scope_kwargs

    captured_engine = _RecordingEngine()
    replacement = _RecordingEngine()
    entry = SimpleNamespace(engine=replacement, reasoning_parser="qwen3")
    registry = SimpleNamespace(get_entry=lambda _model: entry)
    request = SimpleNamespace(
        model="replaced-sidecar",
        stop=["10"],
        tools=None,
        enable_thinking=None,
        chat_template_kwargs={"enable_thinking": True},
    )
    cfg = reset_config()
    cfg.model_registry = registry
    try:
        assert reasoning_stop_scope_kwargs(captured_engine, request) == {}
    finally:
        reset_config()


def test_multimodel_scope_fails_closed_when_registry_entry_disappears():
    """A concurrent registry removal must keep raw stop semantics."""
    from rapid_mlx.config import reset_config
    from rapid_mlx.service.helpers import reasoning_stop_scope_kwargs

    engine = _RecordingEngine()

    def missing_entry(_model):
        raise KeyError("removed-sidecar")

    request = SimpleNamespace(model="removed-sidecar", stop=["10"])
    cfg = reset_config()
    cfg.model_registry = SimpleNamespace(get_entry=missing_entry)
    try:
        assert reasoning_stop_scope_kwargs(engine, request) == {}
    finally:
        reset_config()


def test_mllm_scope_uses_the_processor_template_rendered_by_the_engine():
    """Processor and tokenizer templates can disagree on multimodal models."""
    from rapid_mlx.config import reset_config
    from rapid_mlx.reasoning import get_parser
    from rapid_mlx.service.helpers import reasoning_stop_scope_kwargs

    engine = _RecordingEngine()
    engine._is_mllm = True
    engine._processor = SimpleNamespace(
        apply_chat_template=lambda *_args, **_kwargs: "",
        chat_template=_THINK_TEMPLATE,
    )
    engine.tokenizer.chat_template = "{{ messages }}"
    request = SimpleNamespace(
        model="vision-reasoning",
        stop=["10"],
        tools=None,
        enable_thinking=None,
        chat_template_kwargs={"enable_thinking": True},
    )
    cfg = reset_config()
    cfg.model_registry = None
    cfg.reasoning_parser = get_parser("qwen3")()
    cfg.reasoning_parser_name = "qwen3"
    try:
        assert reasoning_stop_scope_kwargs(engine, request) == {
            "reasoning_stop_scope": PROMPT_OPENED
        }
    finally:
        reset_config()


def test_inkling_cached_answer_start_reparses_when_earlier_marker_appears():
    from rapid_mlx.reasoning.inkling_parser import (
        TEXT,
        THINKING,
        InklingReasoningParser,
    )

    scope = build_reasoning_stop_scope(
        InklingReasoningParser(), starts_in_reasoning=False
    )
    previous = THINKING + "y" * len(TEXT) + TEXT + " x"
    assert answer_start(previous, scope) == len(previous) - 2
    # A revision keeps the old marker at the cached offset but exposes an
    # earlier one; the answer now starts after the earlier marker.
    replaced = THINKING + TEXT + TEXT + " x"
    assert len(replaced) == len(previous)
    assert answer_start(replaced, scope) == len(THINKING + TEXT)


def test_inkling_same_length_rewrite_before_window_is_reparsed():
    from rapid_mlx.reasoning.inkling_parser import (
        TEXT,
        THINKING,
        InklingReasoningParser,
    )

    scope = build_reasoning_stop_scope(
        InklingReasoningParser(), starts_in_reasoning=False
    )
    previous = THINKING + "y" * len(TEXT) + "z" * 200
    assert answer_start(previous, scope) is None
    # A same-length rewrite far before the tail exposes a complete marker.
    replaced = THINKING + TEXT + "z" * 200
    assert answer_start(replaced, scope) == len(THINKING + TEXT)
