# SPDX-License-Identifier: MIT
"""Tool-call parser for DeepSeek-V4.1-Flash-1214's spaced DSML."""

import json
import re
import uuid
from contextlib import suppress
from typing import Any

from ..api.tool_calling import _coerce_schema_value, _get_tool_param_config
from .abstract_tool_parser import ExtractedToolCallInformation, ToolParserManager
from .deepseek_v4_0731_tool_parser import DeepSeekV40731ToolParser

_INVOKE = re.compile(r'<｜DSML｜ invoke name="(?P<name>[^"]+)">')
_INVOKE_END = "</｜DSML｜ invoke>"
_PARAM = re.compile(
    r'<｜DSML｜ parameter name="(?P<name>[^"]*)" '
    r'string="(?P<string>true|false)">(?P<value>.*?)</｜DSML｜ parameter>',
    re.DOTALL,
)


def _skip_whitespace(text: str, cursor: int) -> int:
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    return cursor


def _reject_constant(name: str) -> None:
    # NaN and Infinity are not JSON; arguments must re-serialize as valid JSON.
    raise ValueError(f"non-finite JSON constant: {name}")


class DeepSeekV41ToolParser(DeepSeekV40731ToolParser):  # type: ignore[misc]
    EXPECTED_WIRE_FORMATS = ("deepseek_v41_dsml",)
    # The V4.1 prompt format carries tool definitions and results itself.
    SUPPORTS_NATIVE_TOOL_FORMAT = True
    START = "<｜DSML｜ calls>"
    START_R = None
    END = "</｜DSML｜ calls>"

    @classmethod
    def _read_envelope(
        cls, text: str, cursor: int, request: dict[str, Any] | None = None
    ) -> tuple[int, list[tuple[str, dict[str, Any]]]] | None:
        """Read an entire envelope before making any of its invokes available."""
        invokes = []
        cursor = _skip_whitespace(text, cursor)
        while not text.startswith(cls.END, cursor):
            invoke = _INVOKE.match(text, cursor)
            if invoke is None:
                return None
            arguments: dict[str, Any] = {}
            declared = _get_tool_param_config(invoke["name"], request)
            cursor = _skip_whitespace(text, invoke.end())
            while not text.startswith(_INVOKE_END, cursor):
                # Only the parameter closer delimits a value. Invoke and
                # envelope tags within it are ordinary argument text.
                parameter = _PARAM.match(text, cursor)
                if parameter is None or parameter["name"] in arguments:
                    return None
                value: Any = parameter["value"]
                if parameter["string"] == "false":
                    # A value the model mislabelled as JSON is still its
                    # argument: read it as the tool declares it (``True`` for a
                    # boolean), or keep the text, and the calls beside it.
                    try:
                        value = json.loads(value, parse_constant=_reject_constant)
                    except ValueError:
                        coerced = _coerce_schema_value(
                            value, declared.get(parameter["name"])
                        )
                        with suppress(ValueError):
                            json.dumps(coerced, allow_nan=False)
                            value = coerced
                arguments[parameter["name"]] = value
                cursor = _skip_whitespace(text, parameter.end())
            invokes.append((invoke["name"], arguments))
            cursor = _skip_whitespace(text, cursor + len(_INVOKE_END))
        return cursor + len(cls.END), invokes

    def flush_held_content(self, full_text: str) -> str:
        """Release text held behind an opener that never became a call.

        A rejected, truncated or merely quoted envelope is content in the
        non-streaming response; the stream must end with the same text.
        """
        if self.extract_tool_calls(full_text).tools_called:
            return ""
        return full_text[len(self._safe_content_prefix(full_text)) :]

    def extract_tool_calls(
        self, model_output: str, request: dict[str, Any] | None = None
    ) -> ExtractedToolCallInformation:
        first = model_output.find(self.START)
        calls: list[dict[str, str]] = []
        start = first
        while start >= 0:
            envelope = self._read_envelope(
                model_output, start + len(self.START), request
            )
            if envelope is None:
                break
            end, invokes = envelope
            calls.extend(
                {
                    "id": f"call_{uuid.uuid4().hex}",
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                }
                for name, arguments in invokes
            )
            start = model_output.find(self.START, end)
        content = (model_output[:first].strip() or None) if calls else model_output
        return ExtractedToolCallInformation(bool(calls), calls, content)


ToolParserManager.register_module("deepseek_v41", DeepSeekV41ToolParser)
