# SPDX-License-Identifier: Apache-2.0
"""Unquoted Qwen XML string values reach the client while they are generated.

They used to be held until the end of the stream, so a client writing a long
file or document through a tool saw no output for the whole call.
"""

from __future__ import annotations

import json

import pytest

from rapid_mlx.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
from tests.qwen3coder_stream_harness import non_stream, stream

REQUEST = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "lines": {"type": "integer"},
                        "content": {"type": "string"},
                    },
                },
            },
        }
    ],
    "tool_choice": "auto",
}


def wire(*parameters: tuple[str, str]) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in parameters)
    return f"<tool_call>\n<function=write>\n{body}</function>\n</tool_call>"


def live_arguments(text: str, size: int = 4) -> list[str]:
    """Argument fragments sent before the end-of-stream parse."""
    parser = Qwen3CoderToolParser(None)
    current, fragments = "", []
    for start in range(0, len(text), size):
        delta = text[start : start + size]
        previous, current = current, current + delta
        update = parser.extract_tool_calls_streaming(
            previous, current, delta, request=REQUEST
        )
        for call in (update or {}).get("tool_calls", []):
            if arguments := call["function"].get("arguments"):
                fragments.append(arguments)
    return fragments


def test_long_value_streams_while_it_is_generated():
    content = "".join(f'line {i}: if a < b then "é😀"\n' for i in range(40)) + "end"
    fragments = live_arguments(wire(("path", "a.py"), ("content", content)))

    assert max(map(len, fragments)) < 80
    # Only the closing quote and brace wait for the end of the stream.
    assert json.loads("".join(fragments) + '"}') == {"path": "a.py", "content": content}


def test_declared_sibling_settles_every_earlier_parameter():
    text = wire(("path", "a.py"), ("lines", "3"), ("content", "body"))
    sent = "".join(live_arguments(text))
    assert sent == '{"path": "a.py", "lines": 3, "content": "body'


@pytest.mark.parametrize(
    ("text", "sent"),
    [
        # ``null`` converts to None, and a quoted value is JSON-decoded.
        (wire(("content", "null")), "{"),
        (wire(("path", "a"), ("content", '"q"')), '{"path": "a'),
        # From the first markup on, the bytes may be payload or structure.
        (wire(("content", "a</function>b")), '{"content": "a'),
        # A repeated name is last-value-wins.
        (wire(("content", "one"), ("content", "two")), '{"content": "one"'),
    ],
)
def test_undecided_text_waits_for_the_end_of_the_stream(text, sent):
    assert "".join(live_arguments(text)).startswith(sent)
    assert "two" not in "".join(live_arguments(text))
    assert "</" not in "".join(live_arguments(text))


def test_rejected_call_is_never_completed():
    """#5636: an undeclared sibling rejects the call; its JSON stays open."""
    text = wire(("content", "body"), ("undeclared", "x"))
    assert non_stream(text, REQUEST)[0] == []
    ((_, arguments),) = stream(text, REQUEST, 3)[0]
    with pytest.raises(json.JSONDecodeError):
        json.loads(arguments)
    assert "undeclared" not in arguments


VALUES = [
    "plain",
    "two\nlines\n",
    "",
    "null",
    "nullable",
    " indented",
    '"quoted"',
    '"quoted" tail',
    "a < b </par",
    "x</parameter>y",
    "x</parameter>\n<parameter=content>\nz",
    "x</function>\n</tool_call>y",
    "<parameter=path>",
    "ends with cr\r",
    "\n\n x \n\n",
]


@pytest.mark.parametrize("size", [0, 1, 3, 11])
@pytest.mark.parametrize("second", VALUES)
def test_streamed_arguments_equal_the_buffered_ones(second, size):
    for first in ("plain", second, "null", "x</parameter>y"):
        for text in (
            wire(("path", first), ("content", second)),
            wire(("path", first), ("lines", "3"), ("content", second)),
        ):
            expected = [(n, json.loads(a)) for n, a in non_stream(text, REQUEST)[0]]
            got = [(n, json.loads(a)) for n, a in stream(text, REQUEST, size)[0]]
            assert got == expected, text


@pytest.mark.parametrize("size", [1, 17])
def test_unclosed_earlier_parameter_keeps_the_buffered_order(size):
    text = (
        "<tool_call>\n<function=write>\n<parameter=lines>\n3<parameter=content>x\n"
        "</parameter>\n<parameter=lines>\n4\n</parameter>\n</function>\n</tool_call>"
    )
    ((_, expected),) = non_stream(text, REQUEST)[0]
    ((_, arguments),) = stream(text, REQUEST, size)[0]
    assert json.loads(arguments) == json.loads(expected)


def test_parameters_without_a_schema_wait_for_the_end_of_the_stream():
    request = {
        "tools": [{"type": "function", "function": {"name": "write"}}],
        "tool_choice": "auto",
    }
    text = wire(("path", "a.py"), ("content", "body"))
    parser = Qwen3CoderToolParser(None)
    current, sent = "", ""
    for char in text:
        previous, current = current, current + char
        update = parser.extract_tool_calls_streaming(
            previous, current, char, request=request
        )
        for call in (update or {}).get("tool_calls", []):
            sent += call["function"].get("arguments") or ""
    assert sent == "{"
    ((_, arguments),) = stream(text, request, 1)[0]
    assert json.loads(arguments) == {"path": "a.py", "content": "body"}


def test_header_and_first_value_in_one_delta_still_stream():
    text = wire(("content", "body text"))
    cut = text.index("text")
    parser = Qwen3CoderToolParser(None)
    sent, current = "", ""
    for delta in (text[:cut], "te", "xt"):
        previous, current = current, current + delta
        update = parser.extract_tool_calls_streaming(
            previous, current, delta, request=REQUEST
        )
        for call in (update or {}).get("tool_calls", []):
            sent += call["function"].get("arguments") or ""
    assert sent == '{"content": "body text'


def test_each_delta_only_handles_the_unsent_text(monkeypatch):
    """Cost follows the output length, not its square."""
    from rapid_mlx.tool_parsers import qwen3coder_tool_parser as module

    handled = []
    fragment = module.Qwen3CoderToolParser._raw_string_fragment

    def spy(self, text, end):
        handled.append(end - self._raw_start)
        return fragment(self, text, end)

    def no_full_trim(value):
        raise AssertionError("the whole value was copied")

    monkeypatch.setattr(module.Qwen3CoderToolParser, "_raw_string_fragment", spy)
    monkeypatch.setattr(module, "trim_wrapping_newlines", no_full_trim)
    live_arguments(wire(("content", "x" * 4096)), size=16)
    assert max(handled) <= 32


@pytest.mark.parametrize("size", [1, 10])
def test_quoted_value_that_swallowed_markup_keeps_the_later_parameters(size):
    text = wire(
        ("path", '"open'), ("lines", '</param"'), ("content", "body"), ("path", "p")
    )
    ((_, expected),) = non_stream(text, REQUEST)[0]
    ((_, arguments),) = stream(text, REQUEST, size)[0]
    assert json.loads(arguments) == json.loads(expected)


@pytest.mark.parametrize("start", ["", "null"])
def test_long_undecided_start_stops_being_examined(start):
    """Blank padding must not be rescanned on every delta."""
    text = wire(("content", start + " " * 300 + "tail"))
    assert "".join(live_arguments(text)) == "{"
    ((_, expected),) = non_stream(text, REQUEST)[0]
    ((_, arguments),) = stream(text, REQUEST, 4)[0]
    assert json.loads(arguments) == json.loads(expected)
