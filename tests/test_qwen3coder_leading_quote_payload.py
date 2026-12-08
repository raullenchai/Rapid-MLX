# SPDX-License-Identifier: Apache-2.0
"""A leading quote in a raw payload is content, not a JSON string opener.

Found by dogfooding ``Qwen4-35B-A3B`` through OpenCode on a real server. Every
Python file the model wrote whose first line is a module docstring landed on
disk corrupted::

    sent:    \"\"\"Core store.\"\"\"\\nimport os
    written: \"Core store.\"\"\"\\nimport os     -> SyntaxError at line 1

The model then spent turns "fixing" its own non-existent typo.

``_convert_param_value`` treats any string-typed value that starts with ``"``
as a JSON string on the wire. A COMPLETE one is decoded by the ``json.loads``
branch above and never reaches here. The recovery branch exists for the
TRUNCATED one: the incremental path has already emitted a decoded prefix and a
stream cannot retract bytes, so EOS must decode the same way. But it fired for
ANY leading quote and unconditionally dropped the opening quote (and a closing
one), which silently rewrites raw payload.

The discriminator is what is left after the decoded prefix. A truncated JSON
string leaves nothing; raw payload leaves the rest of the file. Gating on that
keeps stream/non-stream parity for the truncated case -- the only case the
branch was written for -- and returns everything else untouched.
"""

import json

import pytest

from rapid_mlx.tool_parsers.qwen3coder_tool_parser import _convert_param_value
from tests.qwen3coder_stream_harness import non_stream, stream

STRING_SCHEMA = {"content": {"type": "string"}}

REQUEST = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                },
            },
        }
    ]
}

PY_DOCSTRING = '"""Core store."""\nimport os\n'
JS_DIRECTIVE = '"use strict";\nconst a = 1;\n'
PROSE = '"A quotation," he said.\n'
TWO_WORDS = '"hello" world'

# Raw payload whose leading quotes decode to an EMPTY prefix: nothing was
# streamed yet, so every byte, quotes included, must survive untouched.
PAYLOADS = [
    pytest.param(PY_DOCSTRING, id="python-module-docstring"),
    pytest.param('""\nstill text', id="empty-quotes-then-text"),
]

# Raw payload whose first quoted run decodes to a NON-empty prefix. The
# streaming path has already emitted that prefix by the time the closing
# quote and the trailing text arrive, and a stream cannot retract bytes, so
# both paths deliberately agree on the unquoted form (see
# test_qwen3_coder_malformed_quoted_suffix_keeps_stream_parity). Kept here as
# a known limitation so a future streaming fix can flip these to passing.
LIMITATION = [
    pytest.param(JS_DIRECTIVE, id="js-use-strict"),
    pytest.param(PROSE, id="prose-opening-quotation"),
    pytest.param(TWO_WORDS, id="quoted-word-then-text"),
]

# A JSON string on the wire: decoding is the contract and must not regress.
JSON_STRINGS = [
    pytest.param(json.dumps("a\nb\tc \u00e9 end"), "a\nb\tc \u00e9 end", id="complete"),
    pytest.param('""', "", id="empty"),
    pytest.param('"abc', "abc", id="truncated-at-eos"),
    pytest.param('"a\\u00e9', "a\u00e9", id="truncated-after-escape"),
]


@pytest.mark.parametrize("payload", PAYLOADS)
def test_raw_payload_keeps_its_quotes(payload):
    assert (
        _convert_param_value(payload, "content", STRING_SCHEMA, "write_file") == payload
    )


@pytest.mark.parametrize(("wire", "expected"), JSON_STRINGS)
def test_json_string_on_the_wire_still_decodes(wire, expected):
    assert (
        _convert_param_value(wire, "content", STRING_SCHEMA, "write_file") == expected
    )


def _envelope(value: str) -> str:
    return (
        "<tool_call>\n<function=write_file>\n"
        f"<parameter=content>\n{value}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


@pytest.mark.parametrize("payload", PAYLOADS)
def test_payload_survives_end_to_end(payload):
    calls, _ = non_stream(_envelope(payload), REQUEST)
    assert len(calls) == 1
    assert json.loads(calls[0][1])["content"] == payload


@pytest.mark.parametrize("size", [1, 3, 7, 0])
@pytest.mark.parametrize("payload", PAYLOADS + LIMITATION)
def test_stream_matches_non_stream(payload, size):
    text = _envelope(payload)
    assert stream(text, REQUEST, size) == non_stream(text, REQUEST)


@pytest.mark.xfail(strict=True, reason="needs a streaming-side fix; see LIMITATION")
@pytest.mark.parametrize("payload", LIMITATION)
def test_known_limitation_quoted_prefix_then_text(payload):
    calls, _ = non_stream(_envelope(payload), REQUEST)
    assert json.loads(calls[0][1])["content"] == payload


# A quoted run that contains a raw control character before its first closing
# quote fails the strict decode at EOS and yields an empty prefix, even though
# earlier stream chunks (which had not seen the control character yet) already
# emitted decoded text. These must keep stream/non-stream parity, i.e. stay on
# the recovery path, so the gate keys on the leading `""` shape and not on an
# empty decoded prefix.
CONTROL_CHAR_RUNS = [
    pytest.param('"line1\nline2"', id="newline-inside-quoted-run"),
    pytest.param('"line1\nline2', id="newline-inside-unterminated-run"),
    pytest.param('"col1\tcol2"', id="tab-inside-quoted-run"),
    pytest.param('"abc\nd"e"f', id="newline-then-more-quotes"),
]


@pytest.mark.parametrize("size", [1, 3, 7, 0])
@pytest.mark.parametrize("value", CONTROL_CHAR_RUNS)
def test_control_character_in_quoted_run_keeps_stream_parity(value, size):
    text = _envelope(value)
    assert stream(text, REQUEST, size) == non_stream(text, REQUEST)
