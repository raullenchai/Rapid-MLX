# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for declared Qwen calls adjacent to Markdown examples."""

import json

import pytest

from rapid_mlx.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
from tests.qwen3coder_stream_harness import non_stream, stream_chunks


def _call(city: str) -> str:
    return (
        "<tool_call><function=get_weather><parameter=city>"
        f"{city}</parameter></function></tool_call>"
    )


REQUEST = {
    "tool_choice": "auto",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ],
}

CASES = [
    pytest.param(
        _call("Paris") + "\nUse `" + _call("Example") + "`" + _call("Rome"),
        ["Paris", "Rome"],
        id="call-example-call",
    ),
    pytest.param(
        "Use `" + _call("Example") + "` before " + _call("Paris"),
        ["Paris"],
        id="example-first",
    ),
    pytest.param(
        "```xml\n" + _call("Example") + "\n```\n" + _call("Paris"),
        ["Paris"],
        id="fenced-example-first",
    ),
]


def _assert_stream_matches(text: str, expected_cities: list[str], chunks: list[str]):
    expected = non_stream(text, REQUEST)
    assert [json.loads(args)["city"] for _, args in expected[0]] == expected_cities
    actual = stream_chunks(text, REQUEST, chunks)
    assert actual[0] == expected[0]
    assert [json.loads(args)["city"] for _, args in actual[0]] == expected_cities
    # Streaming may suppress ordinary prose after a delivered tool call. The
    # quoted XML itself must still reach clients exactly once as content.
    assert actual[1].count(_call("Example")) == 1
    assert _call("Paris") not in actual[1]
    assert _call("Rome") not in actual[1]


@pytest.mark.parametrize(("text", "cities"), CASES)
def test_every_two_way_split_matches_non_streaming(text: str, cities: list[str]):
    for split in range(1, len(text)):
        _assert_stream_matches(text, cities, [text[:split], text[split:]])


def test_first_opener_own_chunk_then_open_example_then_real_call():
    text = _call("Paris") + "\nUse `" + _call("Example") + "`" + _call("Rome")
    _assert_stream_matches(
        text,
        ["Paris", "Rome"],
        [
            "<tool_call>",
            _call("Paris")[len("<tool_call>") :] + "\nUse `" + _call("Example"),
            "`" + _call("Rome"),
        ],
    )


def test_held_example_after_wrapper_only_chunk_does_not_repeat_intro():
    intro = "Intro\n"
    paris = _call("Paris")
    example = "\nUse `" + _call("Example") + "`"
    rome = _call("Rome")
    text = intro + paris + example + rome
    calls, content = stream_chunks(
        text,
        REQUEST,
        [intro, "<tool_call>", paris[len("<tool_call>") :] + example, rome],
    )

    assert calls == non_stream(text, REQUEST)[0]
    assert content == non_stream(text, REQUEST)[1]
    assert content.startswith(intro)
    assert content.count(intro) == 1
    assert content.count(_call("Example")) == 1


@pytest.mark.parametrize("lead_in", ["<b>Use `", "<toolkit>Use `", "\n<b>Use `"])
def test_held_cutoff_inside_completed_call_preserves_structural_prose(lead_in: str):
    intro = "Intro\n"
    paris = _call("Paris")
    example = lead_in + _call("Example")
    rome = _call("Rome")
    text = intro + paris + example + "`" + rome

    calls, content = stream_chunks(
        text,
        REQUEST,
        [intro, "<tool_call>", paris[len("<tool_call>") :] + example, "`" + rome],
    )

    assert calls == non_stream(text, REQUEST)[0]
    assert content == non_stream(text, REQUEST)[1]
    assert content.startswith(intro + lead_in.removesuffix("Use `"))
    assert content.count(_call("Example")) == 1


@pytest.mark.parametrize("rejected_last", [False, True])
def test_held_markdown_does_not_drop_buffered_calls_around_rejected_sibling(
    rejected_last: bool,
):
    paris = _call("Paris")
    rome = _call("Rome")
    example = "\nUse `" + _call("Example") + "`"
    rejected = _call("Paris</parameter><parameter=unknown>ignored")
    siblings = [rome, rejected] if rejected_last else [rejected, rome]
    text = paris + example + "".join(siblings)

    calls, content = stream_chunks(text, REQUEST, [paris, example, *siblings])

    assert calls == [
        ("get_weather", '{"city": "Paris"}'),
        ("get_weather", '{"city": "Rome"}'),
    ]
    assert content.count(_call("Example")) == 1
    assert _call("Paris") not in content
    assert _call("Rome") not in content


@pytest.mark.parametrize(
    "prefix",
    ["<function=get_weather ", "<function=get_weather><parameter=city"],
    ids=["incomplete-function-header", "incomplete-parameter-header"],
)
def test_malformed_protocol_header_before_inline_marker_stays_literal(prefix: str):
    text = prefix + "`<function=`"
    parser = Qwen3CoderToolParser(tokenizer=None)

    streamed = parser.extract_tool_calls_streaming("", text, text, request=REQUEST)
    finalized = parser.finalize_legacy_raw_stream(text, request=REQUEST)

    assert streamed is None
    assert finalized == {"content": text, "tool_calls": []}


def test_pending_raw_argument_keeps_real_sibling_before_held_example():
    paris = _call("Paris")
    oslo = _call("Oslo")
    example = "\nUse `" + _call("Example") + "`"
    rome = _call("Rome")
    text = paris + oslo + example + rome
    split = text.index("Paris") + 1
    _assert_stream_matches(
        text,
        ["Paris", "Oslo", "Rome"],
        [
            text[:split],
            text[split : len(paris)],
            oslo,
            example,
            rome,
        ],
    )


@pytest.mark.parametrize(("text", "cities"), CASES)
def test_three_way_splits_around_markdown_and_xml_markers(text: str, cities: list[str]):
    boundaries = sorted(
        {
            boundary
            for marker in (
                "<tool_call>",
                "</tool_call>",
                "<function=",
                "</function>",
                "<parameter=",
                "</parameter>",
                "`",
                "```xml",
                "```\n",
            )
            for position in range(len(text))
            if text.startswith(marker, position)
            for boundary in (
                position - 1,
                position,
                position + 1,
                position + len(marker) - 1,
                position + len(marker),
                position + len(marker) + 1,
            )
            if 1 <= boundary < len(text)
        }
    )
    pairs = {
        (left, right) for left in boundaries for right in boundaries if left < right
    }

    # Include the exact review reproduction: the first opener is its own
    # chunk, then the open inline example, then the closing backtick + call.
    first_inline = text.find("Use `")
    if first_inline >= 0:
        opener_end = len("<tool_call>")
        close_quote = text.find("`", first_inline + len("Use `"))
        if opener_end < close_quote < len(text):
            pairs.add((opener_end, close_quote))

    for first, second in sorted(pairs):
        _assert_stream_matches(
            text,
            cities,
            [text[:first], text[first:second], text[second:]],
        )
