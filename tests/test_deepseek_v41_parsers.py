import json
from pathlib import Path

import pytest

from rapid_mlx.reasoning import get_parser
from rapid_mlx.tool_parsers import ToolParserManager
from rapid_mlx.tool_parsers.streaming import tool_openers

# Assistant message rendered by encoding.py:render_message from Flash-1214
# revision 1589ebaad349c28fa53ee02584ff0b48c1728522, thinking mode with
# wo_eos=True. The fixture contains only the assistant completion.
COMPLETION = (
    Path(__file__)
    .with_name("fixtures")
    .joinpath("deepseek_v41_1214_two_calls.txt")
    .read_text(encoding="utf-8")
)
THOUGHT, WIRE = COMPLETION.split("</think>", 1)
EXPECTED = [
    (
        "echo",
        {
            "text": (
                " café <｜User｜> </｜DSML｜ calls> <think>literal</think> </｜DSML｜ invoke> "
            ),
            "literal": "false",
        },
    ),
    (
        "lookup",
        {"count": 2, "active": False, "items": [None, {"key": "<｜DSML｜ calls>"}]},
    ),
]


@pytest.fixture
def tool_parser():
    return ToolParserManager.get_tool_parser("deepseek_v41")(None)


def assert_calls(calls):
    assert len(calls) == 2
    assert len({call["id"] for call in calls}) == 2
    assert all(call["id"].startswith("call_") for call in calls)
    assert [(call["name"], json.loads(call["arguments"])) for call in calls] == EXPECTED


@pytest.mark.parametrize("think_close", ["</think>", ""])
def test_nonstream_reasoning_and_tools(tool_parser, think_close):
    reasoning = get_parser("deepseek_v41")()
    thought, content = reasoning.extract_reasoning(THOUGHT + think_close + WIRE)
    assert thought.strip() == THOUGHT
    assert content == (WIRE if think_close else WIRE.lstrip())

    result = tool_parser.extract_tool_calls(content)
    assert result.tools_called
    assert result.content is None
    assert_calls(result.tool_calls)
    assert tool_openers(tool_parser) == ("<｜DSML｜ calls>",)


@pytest.mark.parametrize("think_close", ["</think>", ""])
def test_stream_every_split(tool_parser, think_close):
    text = THOUGHT + think_close + WIRE
    reasoning = get_parser("deepseek_v41")()

    for split in range(1, len(text)):
        tool_parser.reset()
        reasoning.configure_request(enable_thinking=True)
        first = reasoning.extract_reasoning_streaming("", text[:split], text[:split])
        second = reasoning.extract_reasoning_streaming(text[:split], text, text[split:])
        deltas = [delta for delta in (first, second) if delta is not None]
        assert "".join(delta.reasoning or "" for delta in deltas).strip() == THOUGHT
        before = first.content if first and first.content else ""
        after = second.content if second and second.content else ""
        assert before + after == (WIRE if think_close else WIRE.lstrip())

        early = tool_parser.extract_tool_calls_streaming("", before, before)
        assert not (early or {}).get("tool_calls"), split
        finish = tool_parser.extract_tool_calls_streaming(before, before + after, after)
        calls = finish["tool_calls"]
        assert [call["index"] for call in calls] == [0, 1]
        assert [call["type"] for call in calls] == ["function", "function"]
        assert_calls([{"id": call["id"], **call["function"]} for call in calls])
        assert (
            tool_parser.extract_tool_calls_streaming(
                before + after, before + after + "\n", "\n"
            )
            is None
        )


def test_truncated_second_invoke_and_literal_envelope_close(tool_parser):
    truncated = WIRE[: WIRE.index('[null, {"key":') + len("[null,")]
    assert "</｜DSML｜ calls>" in truncated  # The first argument contains this literal.
    assert not tool_parser.extract_tool_calls(truncated).tools_called
    for end in range(1, len(truncated) + 1):
        delta = tool_parser.extract_tool_calls_streaming(
            truncated[: end - 1], truncated[:end], truncated[end - 1 : end]
        )
        assert not (delta or {}).get("tool_calls")
    # Nothing became a call, so the held wire is released as content, matching
    # the non-streaming result for the same text.
    held = tool_parser.flush_held_content(truncated)
    assert held == truncated[truncated.index("<｜DSML｜ calls>") :]


def test_second_envelope_waits_for_its_own_close(tool_parser):
    new_envelope = (
        '\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="ping">\n\n</｜DSML｜ invoke>\n'
    )
    first = tool_parser.extract_tool_calls_streaming("", WIRE, WIRE)
    assert [call["index"] for call in first["tool_calls"]] == [0, 1]

    open_text = WIRE + new_envelope
    assert (
        tool_parser.extract_tool_calls_streaming(WIRE, open_text, new_envelope) is None
    )
    assert_calls(tool_parser.extract_tool_calls(open_text).tool_calls)

    closer = "</｜DSML｜ calls>"
    last = tool_parser.extract_tool_calls_streaming(
        open_text, open_text + closer, closer
    )
    [call] = last["tool_calls"]
    assert call["index"] == 2
    assert call["id"] not in {call["id"] for call in first["tool_calls"]}
    assert call["function"] == {"name": "ping", "arguments": "{}"}


@pytest.mark.parametrize(
    "wire",
    [
        WIRE.replace('name="count"', 'name="items"', 1),
        WIRE.replace("</｜DSML｜ invoke>\n</｜DSML｜ calls>", "</｜DSML｜ calls>"),
    ],
)
def test_rejects_malformed_envelope_without_emitting_first_call(tool_parser, wire):
    assert not tool_parser.extract_tool_calls(wire).tools_called
    delta = tool_parser.extract_tool_calls_streaming("", wire, wire)
    assert not (delta or {}).get("tool_calls")


@pytest.mark.parametrize("raw", ["src/main.py", "NaN", "-Infinity", "{oops", ""])
def test_a_value_mislabelled_as_json_keeps_its_text(tool_parser, raw):
    """One unquoted value used to turn the whole envelope into plain text."""
    wire = WIRE.replace('string="false">2', f'string="false">{raw}', 1)
    calls = tool_parser.extract_tool_calls(wire).tool_calls
    intact = tool_parser.extract_tool_calls(WIRE).tool_calls
    assert [c["name"] for c in calls] == [c["name"] for c in intact]
    assert calls[0]["arguments"] == intact[0]["arguments"]
    assert json.loads(calls[1]["arguments"]) == {
        **json.loads(intact[1]["arguments"]),
        "count": raw,
    }
    streamed = tool_parser.extract_tool_calls_streaming("", wire, wire)
    assert [c["function"]["arguments"] for c in streamed["tool_calls"]] == [
        c["arguments"] for c in calls
    ]


@pytest.mark.parametrize(
    ("raw", "kind", "expected"),
    [
        ("False", "boolean", False),
        ("True", "boolean", True),
        ("maybe", "boolean", "maybe"),
        ("NaN", "number", "NaN"),
        ("[Infinity]", "array", "[Infinity]"),
        ("x y", "string", "x y"),
    ],
)
def test_a_mislabelled_value_is_read_as_the_tool_declares_it(
    tool_parser, raw, kind, expected
):
    wire = WIRE.replace('string="false">2', f'string="false">{raw}', 1)
    name = tool_parser.extract_tool_calls(wire).tool_calls[1]["name"]
    request = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {
                        "type": "object",
                        "properties": {"count": {"type": kind}},
                    },
                },
            }
        ]
    }
    call = tool_parser.extract_tool_calls(wire, request).tool_calls[1]
    assert json.loads(call["arguments"])["count"] == expected
    streamed = tool_parser.extract_tool_calls_streaming("", wire, wire, request=request)
    sent = streamed["tool_calls"][1]["function"]["arguments"]
    assert json.loads(sent)["count"] == expected


def test_plain_text_and_partial_opener_flush(tool_parser):
    text = "No call here. Literal prefix <｜DSML｜ ca"
    reasoning = get_parser("deepseek_v41")()
    assert reasoning.extract_reasoning(text, enable_thinking=False) == (None, text)

    result = tool_parser.extract_tool_calls(text)
    assert not result.tools_called
    assert result.content == text
    streamed = []
    for index, char in enumerate(text):
        delta = tool_parser.extract_tool_calls_streaming(
            text[:index], text[: index + 1], char
        )
        if delta:
            assert not delta.get("tool_calls")
            streamed.append(delta["content"])
    streamed.append(tool_parser.flush_held_content(text))
    assert "".join(streamed) == text


_OPEN, _CLOSE = "<｜DSML｜ calls>", "</｜DSML｜ calls>"


def _invoke(name, parameter):
    return f'<｜DSML｜ invoke name="{name}">\n{parameter}\n</｜DSML｜ invoke>\n'


_BAD = '<｜DSML｜ parameter name="n">1</｜DSML｜ parameter>'
_GOOD = '<｜DSML｜ parameter name="n" string="false">1</｜DSML｜ parameter>'


@pytest.mark.parametrize(
    "text",
    [
        f"Sure. {_OPEN}\n{_invoke('echo', _BAD)}{_CLOSE}",
        f"{_OPEN}\n{_invoke('echo', _GOOD)}{_invoke('echo', _BAD)}{_CLOSE}",
        f"{_OPEN}\n{_invoke('echo', _GOOD)[:40]}",
        f"To call a tool write {_OPEN} and then the invokes. That is all.",
        f"Sure. {_OPEN[:6]}",
    ],
    ids=["no-string-attr", "bad-sibling", "truncated", "prose", "partial"],
)
def test_stream_without_a_call_ends_with_the_non_stream_content(tool_parser, text):
    expected = tool_parser.extract_tool_calls(text)
    assert not expected.tools_called
    streamed = ""
    for end in range(1, len(text) + 1):
        delta = tool_parser.extract_tool_calls_streaming(
            text[: end - 1], text[:end], text[end - 1 : end]
        )
        assert not (delta or {}).get("tool_calls")
        streamed += (delta or {}).get("content") or ""
    assert streamed + tool_parser.flush_held_content(text) == expected.content == text


def test_flush_after_an_emitted_call_releases_nothing(tool_parser):
    assert tool_parser.extract_tool_calls(WIRE).tools_called
    assert tool_parser.flush_held_content(WIRE) == ""
    assert tool_parser.flush_held_content(WIRE + "\n" + _OPEN) == ""
