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


def test_stray_inline_backtick_does_not_consume_fence_opener():
    chunks = [
        "Here is a stray ` backtick:\n",
        "```\n",
        "text with ` backtick\n",
        _call("Example") + "\n",
        "```\n",
        _call("Paris"),
    ]
    text = "".join(chunks)
    _assert_stream_matches(text, ["Paris"], chunks)
    assert stream_chunks(text, REQUEST, chunks) == non_stream(text, REQUEST)


@pytest.mark.parametrize("splits", [(1, 2), (1,), (), (0, 1, 2)])
def test_closed_inline_example_does_not_hold_later_content_or_calls(splits):
    parts = ["Example: `" + _call("Example"), "`\n", "x" * 70_000, _call("Paris")]
    ends = [0, *(split + 1 for split in splits), len(parts)]
    chunks = ["".join(parts[start:end]) for start, end in zip(ends, ends[1:])]
    text = "".join(parts)
    _assert_stream_matches(text, ["Paris"], chunks)
    assert stream_chunks(text, REQUEST, chunks) == non_stream(text, REQUEST)


@pytest.mark.parametrize("coalesce", ["none", "first", "all"])
def test_calls_on_both_sides_of_example_with_long_prose(coalesce):
    first = _call("London")
    prose = "\nExample: `" + _call("Example") + "`\n" + "x" * 70_000
    last = _call("Paris")
    text = first + prose + last
    chunks = {
        "none": [first, prose, last],
        "first": [first + prose, last],
        "all": [text],
    }[coalesce]
    _assert_stream_matches(text, ["London", "Paris"], chunks)


def _string_argument_chunks(size: int) -> list[str]:
    return [
        '<tool_call><function=format_text><parameter=content>\n"const s = `hi`;\\n',
        *["function f() { return { a: 1, b: 2 }; }\\n"] * size,
        '"\n</parameter></function></tool_call>',
    ]


TEXT_REQUEST = {
    "tool_choice": "auto",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "format_text",
                "parameters": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                },
            },
        }
    ],
}


def test_open_string_argument_is_not_rescanned_as_markdown(monkeypatch):
    markdown_scanned = 0
    json_scanned = 0
    markdown_ranges = Qwen3CoderToolParser._markdown_code_ranges
    decode_json = Qwen3CoderToolParser._decoded_json_string_prefix

    def track_markdown(self, text: str, *, pending: bool = False):
        nonlocal markdown_scanned
        markdown_scanned += len(text)
        return markdown_ranges(self, text, pending=pending)

    def track_json(text: str, *, with_end: bool = False, start: int = 1):
        nonlocal json_scanned
        json_scanned += len(text) - start
        return decode_json(text, with_end=with_end, start=start)

    monkeypatch.setattr(Qwen3CoderToolParser, "_markdown_code_ranges", track_markdown)
    monkeypatch.setattr(
        Qwen3CoderToolParser, "_decoded_json_string_prefix", staticmethod(track_json)
    )
    chunks = _string_argument_chunks(100)
    text = "".join(chunks)
    expected = non_stream(text, TEXT_REQUEST)
    markdown_scanned = json_scanned = 0
    assert stream_chunks(text, TEXT_REQUEST, chunks) == expected
    # Allow the fixed number of scans used to admit and finish the call,
    # regardless of how many deltas arrive while the string value is open.
    assert markdown_scanned < 10 * len(text)
    assert json_scanned < 2 * len(text)


def test_interrupted_wrapper_prose_before_inline_example_is_preserved():
    chunks = ["Intro <tool_call> text `", "<function=get_weather></function>`"]
    text = "".join(chunks)
    assert stream_chunks(text, REQUEST, chunks) == ([], text)


def test_escaped_backtick_does_not_start_an_inline_example():
    prefix = r"Use \` for a backtick. "
    chunks = [prefix, _call("Paris")]
    text = "".join(chunks)
    assert stream_chunks(text, REQUEST, chunks) == non_stream(text, REQUEST)
    assert non_stream(text, REQUEST) == ([("get_weather", '{"city": "Paris"}')], prefix)


def test_closed_example_does_not_resume_over_rejected_preceding_markup():
    bare = "<function=get_weather></function>"
    example = "`" + _call("Example") + "`"
    prefix = bare + " is wire syntax. " + example + " is an example. "
    text = prefix + _call("Paris")
    actual = stream_chunks(text, REQUEST, [prefix, _call("Paris")])
    assert actual == non_stream(text, REQUEST)
    assert actual == ([("get_weather", '{"city": "Paris"}')], prefix)


def test_incomplete_json_argument_does_not_advance_past_invalid_bytes():
    decode = Qwen3CoderToolParser._decoded_json_string_prefix
    assert decode("raw", with_end=True) == ("", 1)
    assert decode('"ok\x00', with_end=True, start=3) == ("", 3)


def test_tool_like_text_is_owned_by_the_open_parameter():
    text = '<tool_call><function=format_text><parameter=content>"show '
    position = len(text)
    text += "<function=get_weather>"
    parser = Qwen3CoderToolParser(None)
    assert parser._inside_parameter_value(text, position)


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


@pytest.mark.parametrize("size", [1, 30])
def test_a_mentioned_tag_does_not_hide_a_large_call(size):
    city = "x" * 70_000
    text = "Use `<tool_call>` as the opening tag. " + _call(city)
    chunks = [text[i : i + size] for i in range(0, len(text), size)]
    if size == 1:
        # Character by character only matters up to the real call.
        cut = text.index(city)
        chunks = list(text[:cut]) + [text[cut:]]
    calls, _ = stream_chunks(text, REQUEST, chunks)
    assert [json.loads(args)["city"] for _, args in calls] == [city]
