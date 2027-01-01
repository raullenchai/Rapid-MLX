# SPDX-License-Identifier: Apache-2.0
"""``[THINK]...[/THINK]`` replies with ``[TOOL_CALLS]name[ARGS]{...}`` calls."""

import json

import pytest

from rapid_mlx.config import get_config, reset_config
from rapid_mlx.model_auto_config import detect_model_config
from rapid_mlx.reasoning import get_parser
from rapid_mlx.utils.chat_template import (
    detect_native_reasoning_effort_levels,
    map_reasoning_effort_to_native,
)
from tests.test_no_tool_parse_sanitizer_parity import _payload, _visible_and_calls
from tests.test_tool_call_finish_reason import TOOLS, ReplayEngine, client_for, sse

CALL = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
ROUTES = ["chat/completions", "messages", "responses"]


@pytest.fixture(autouse=True)
def _restore_config():
    yield
    reset_config()


def _replay(text, step, finish):
    deltas = [text[i : i + step] for i in range(0, len(text), step)]
    client = client_for(ReplayEngine(deltas, finish, separate_finish=True))
    config = get_config()
    config.tool_call_parser = "mistral"
    config.reasoning_parser_name = "mistral"
    config.reasoning_parser = get_parser("mistral")()
    return client


def _reply(route, text, step, finish="stop"):
    """Text and call count of the whole reply and of the streamed one."""
    client = _replay(text, step, finish)
    if route != "chat/completions":
        payload = _payload(route, "auto")
        body = client.post("/v1/" + route, json=payload).json()
        raw = client.post("/v1/" + route, json=payload | {"stream": True}).text
        whole, sent, calls, sent_calls = _visible_and_calls(route, body, sse(raw))
        return (whole.strip(), len(calls)), (sent.strip(), len(sent_calls))
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": TOOLS,
    }
    message = client.post("/v1/" + route, json=payload).json()["choices"][0]["message"]
    raw = client.post("/v1/" + route, json=payload | {"stream": True}).text
    deltas = [c["delta"] for e in sse(raw) for c in e.get("choices", [])]
    names = [
        call
        for delta in deltas
        for call in delta.get("tool_calls") or []
        if (call.get("function") or {}).get("name")
    ]
    sent = "".join(delta.get("content") or "" for delta in deltas)
    return (
        ((message["content"] or "").strip(), len(message.get("tool_calls") or [])),
        (sent.strip(), len(names)),
    )


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("step", [1, 3, 999])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[THINK]why[/THINK]Hello", ("Hello", 0)),
        ("Hello", ("Hello", 0)),
        ("a[0] is <b>", ("a[0] is <b>", 0)),
        ("[THINK]a[0] <think>?[/THINK]Hello [", ("Hello [", 0)),
        ("[THINK]Never write [TOOL_CALLS] here.[/THINK]Hello", ("Hello", 0)),
        ("[THINK]Not [TOOL_CALLS]foo or [TOOL_CALLS][1][/THINK]Hello", ("Hello", 0)),
        ("[THINK]why" + CALL, ("", 1)),
        ("[THINK]why[/THINK]" + CALL, ("", 1)),
        (
            "[THINK]why[/THINK]Sure. " + CALL + CALL.replace("Paris", "Rome"),
            ("Sure.", 2),
        ),
    ],
)
def test_streamed_and_whole_replies_agree(route, step, text, expected):
    assert _reply(route, text, step) == (expected, expected)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("step", [1, 999])
def test_a_cut_thought_is_not_an_answer(route, step):
    assert _reply(route, "[THINK]why a [", step, "length") == (("", 0), ("", 0))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("step", [1, 999])
def test_a_reply_that_ends_inside_a_thought_shows_no_marker(route, step):
    whole, sent = _reply(route, "[THINK]why", step)
    assert "[THINK]" not in whole[0] + sent[0]


@pytest.mark.parametrize("enable_thinking", [None, True, False])
@pytest.mark.parametrize("step", [1, 999])
def test_low_effort_thoughts_stay_out_of_the_answer(enable_thinking, step):
    # Without thinking the model still thinks, only less.
    text = "[THINK]why[/THINK]Hello"
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {}
        if enable_thinking is None
        else {"enable_thinking": enable_thinking},
    }
    client = _replay(text, step, "stop")
    body = client.post("/v1/chat/completions", json=payload).json()
    assert body["choices"][0]["message"]["content"] == "Hello"
    raw = client.post("/v1/chat/completions", json=payload | {"stream": True}).text
    deltas = [c["delta"] for e in sse(raw) for c in e.get("choices", [])]
    assert "".join(d.get("content") or "" for d in deltas) == "Hello"


@pytest.mark.parametrize(
    ("effort", "native"),
    [("minimal", "low"), ("low", "low"), ("high", "high"), ("xhigh", "max")],
)
def test_effort_uses_the_levels_the_model_knows(effort, native):
    template = "{{ '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + effort + '\"}' }}"
    levels = detect_native_reasoning_effort_levels(template)
    assert map_reasoning_effort_to_native(effort, levels) == native


def test_a_nemochonk_checkpoint_gets_both_parsers(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"model_type": "nemochonk", "architectures": ["NemoChonkForCausalLM"]}
        )
    )
    config = detect_model_config(str(tmp_path))
    assert (config.tool_call_parser, config.reasoning_parser) == ("mistral", "mistral")
    assert config.is_hybrid and config.is_moe and config.is_text_only


@pytest.mark.parametrize("enable_thinking", [None, False])
@pytest.mark.parametrize("step", [1, 5, 999])
@pytest.mark.parametrize("end", ["[/THINK]Hello", "", "[TOOL_CALLS]get_we"])
def test_a_marker_named_in_a_thought_stays_in_the_thought(enable_thinking, step, end):
    thought = "Never write [TOOL_CALLS] here"
    text = "[THINK]" + thought + end
    if not end.startswith("[/THINK]"):
        thought += end
    parser = get_parser("mistral")()
    parser.configure_request(enable_thinking=enable_thinking)
    parts = [
        parser.extract_reasoning_streaming("", "", text[i : i + step])
        for i in range(0, len(text), step)
    ] + [parser.finish_stream()]
    reasoning = "".join(part.reasoning or "" for part in parts if part)
    content = "".join(part.content or "" for part in parts if part)
    assert content == ("Hello" if "Hello" in end else "")
    assert reasoning == ("" if enable_thinking is False else thought)
    whole = parser.extract_reasoning(text, enable_thinking=enable_thinking)
    assert whole == (reasoning or None, content or None)


@pytest.mark.parametrize(
    ("text", "is_open"),
    [
        ("Hello", False),
        ("[THINK]why", True),
        ("[THINK]why[/THINK]Hello", False),
        ("[THINK]why" + CALL, False),
    ],
)
def test_an_unfinished_thought_is_reported_as_open(text, is_open):
    assert get_parser("mistral")().is_open_in_think(text) is is_open


def test_a_thinking_budget_knows_the_markers():
    from types import SimpleNamespace

    from rapid_mlx.api.reasoning_budget import resolve_think_token_ids
    from rapid_mlx.api.tool_grammar import resolve_reasoning_sentinels

    ids = {"[THINK]": 34, "[/THINK]": 35}
    tokenizer = SimpleNamespace(
        encode=lambda text, **_: [ids.get(text, 1)],
        decode=lambda tokens, **_: {v: k for k, v in ids.items()}.get(tokens[0], "x"),
        convert_tokens_to_ids=lambda text: ids.get(text),
        all_special_tokens=list(ids),
        all_special_ids=list(ids.values()),
        unk_token_id=0,
    )
    assert resolve_think_token_ids(tokenizer, "mistral") == (34, 35)
    assert resolve_reasoning_sentinels("mistral", tokenizer) == (
        "[THINK]",
        "[/THINK]",
    )
