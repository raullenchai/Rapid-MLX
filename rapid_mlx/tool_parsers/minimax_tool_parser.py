# SPDX-License-Identifier: Apache-2.0
"""
MiniMax tool call parser for rapid-mlx.

Parses the MiniMax-M2 native XML tool call format:
<minimax:tool_call>
<invoke name="tool-name">
<parameter name="param-key">param-value</parameter>
</invoke>
</minimax:tool_call>
"""

import json
import re
import uuid
from collections.abc import Sequence
from typing import Any

from .abstract_tool_parser import (
    TEXT_TOOL_CALL_FN_PATTERN,
    TEXT_TOOL_CALL_KV_PATTERN,
    ExtractedToolCallInformation,
    ToolParser,
    ToolParserManager,
    string_parameter_names,
)


def generate_tool_id() -> str:
    return f"call_{uuid.uuid4().hex[:8]}"


@ToolParserManager.register_module(["minimax", "minimax_m2"])
class MiniMaxToolParser(ToolParser):
    """
    Parser for MiniMax-M2 tool call format.

    Format:
        <minimax:tool_call>
        <invoke name="func_name">
        <parameter name="key">value</parameter>
        </invoke>
        </minimax:tool_call>
    """

    EXPECTED_WIRE_FORMATS = ("minimax_native",)

    # MiniMax-M2 templates consume assistant ``tool_calls`` plus ``tool``
    # messages and render the matching minimax tool-call/result envelopes.
    SUPPORTS_NATIVE_TOOL_FORMAT = True

    TOOL_CALL_BLOCK = re.compile(
        r"<minimax:tool_call>(.*?)</minimax:tool_call>", re.DOTALL
    )
    INVOKE_PATTERN = re.compile(r'<invoke\s+name="([^"]+)">(.*?)</invoke>', re.DOTALL)
    # Fallback: <invoke name="..."> without closing </invoke> (truncated stream)
    INVOKE_PARTIAL = re.compile(r'<invoke\s+name="([^"]+)">(.*)', re.DOTALL)
    PARAM_PATTERN = re.compile(
        r'<parameter\s+name="([^"]+)">(.*?)</parameter>', re.DOTALL
    )
    # Fallback: <parameter name="..."> without closing </parameter>
    PARAM_PARTIAL = re.compile(r'<parameter\s+name="([^"]+)">([^<]*)', re.DOTALL)
    THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)

    def has_pending_tool_call(self, text: str) -> bool:
        return (
            "<minimax:tool_call>" in text
            or "<invoke name=" in text
            or self.has_text_format_tool_call(text)
        )

    def _extract_invokes(
        self, text: str, request: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Extract tool calls from invoke elements, with or without wrapper.

        Handles truncated input where closing tags (</parameter>, </invoke>)
        may be missing due to streaming ending early.
        """
        tool_calls: list[dict[str, Any]] = []

        # Try complete invokes first
        invokes = self.INVOKE_PATTERN.findall(text)

        # If none found, try partial (truncated) invokes
        if not invokes:
            invokes = self.INVOKE_PARTIAL.findall(text)

        for func_name, params_block in invokes:
            # Try complete params first, then fall back to partial
            params = self.PARAM_PATTERN.findall(params_block)
            string_names = string_parameter_names(func_name.strip(), request)
            if not params:
                params = self.PARAM_PARTIAL.findall(params_block)
                # A cut-off value has no reliable end, so it is not verbatim text.
                string_names = set()
            # Skip bare <invoke> tags without parameters (hallucinated junk)
            if not params:
                continue
            arguments = {}
            for p_name, p_value in params:
                # The chat template writes strings verbatim between the tags, so
                # whitespace, quotes and an empty value are all part of the text.
                if p_name in string_names and p_value.strip() != "null":
                    arguments[p_name] = p_value
                    continue
                p_value = p_value.strip()
                if not p_value:
                    continue
                try:
                    arguments[p_name] = json.loads(p_value)
                except (json.JSONDecodeError, ValueError):
                    arguments[p_name] = p_value

            if not arguments:
                continue

            tool_calls.append(
                {
                    "id": generate_tool_id(),
                    "name": func_name.strip(),
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                }
            )
        return tool_calls

    def extract_tool_calls(
        self, model_output: str, request: dict[str, Any] | None = None
    ) -> ExtractedToolCallInformation:
        # Try wrapped format first: <minimax:tool_call>...<invoke>...</minimax:tool_call>
        blocks = self.TOOL_CALL_BLOCK.findall(model_output)
        if blocks:
            tool_calls: list[dict[str, Any]] = []
            for block in blocks:
                tool_calls.extend(self._extract_invokes(block, request))

            cleaned = self.TOOL_CALL_BLOCK.sub("", model_output).strip()
            cleaned = self.THINK_PATTERN.sub("", cleaned).strip()
            cleaned = re.sub(r"\[e~\[.*$", "", cleaned).strip()

            return ExtractedToolCallInformation(
                tools_called=bool(tool_calls),
                tool_calls=tool_calls,
                content=cleaned if cleaned else None,
            )

        # Fallback: bare <invoke> without <minimax:tool_call> wrapper
        # (model sometimes emits tool calls inside <think> without wrapper)
        tool_calls = self._extract_invokes(model_output, request)
        if tool_calls:
            # Strip matched invoke blocks and thinking from content
            cleaned = self.INVOKE_PATTERN.sub("", model_output).strip()
            cleaned = self.THINK_PATTERN.sub("", cleaned).strip()
            cleaned = re.sub(r"\[e~\[.*$", "", cleaned).strip()
            # Remove leftover closing tags
            cleaned = cleaned.replace("</invoke>", "").strip()

            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=cleaned if cleaned else None,
            )

        # Fallback: text-format tool calls (general degradation at low quantization)
        text_tool_calls = self.extract_text_format_tool_calls(model_output)
        if text_tool_calls:
            cleaned = TEXT_TOOL_CALL_KV_PATTERN.sub("", model_output)
            cleaned = TEXT_TOOL_CALL_FN_PATTERN.sub("", cleaned).strip()
            cleaned = self.THINK_PATTERN.sub("", cleaned).strip()
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=text_tool_calls,
                content=cleaned if cleaned else None,
            )

        return ExtractedToolCallInformation(
            tools_called=False, tool_calls=[], content=model_output
        )

    def _has_tool_start(self, text: str) -> bool:
        """Check if text contains the start of a tool call block."""
        return (
            "<minimax:tool_call>" in text
            or (
                '<invoke name="' in text
                and self.INVOKE_PATTERN.search(text) is not None
            )
            or self.has_text_format_tool_call(text)
        )

    def _has_tool_end(self, current: str, previous: str) -> bool:
        """Check if a tool call block just completed."""
        # If wrapped format is used, trigger when a NEW closing tag appears
        if "<minimax:tool_call>" in current:
            return current.count("</minimax:tool_call>") > previous.count(
                "</minimax:tool_call>"
            )
        # Bare invoke: new </invoke> appeared
        if current.count("</invoke>") > previous.count("</invoke>"):
            return True

        # Text-format: [Calling tool="..." ...] or [Calling tool: name({...})]
        def _text_tc_count(text: str) -> int:
            return len(TEXT_TOOL_CALL_KV_PATTERN.findall(text)) + len(
                TEXT_TOOL_CALL_FN_PATTERN.findall(text)
            )

        cur_count = _text_tc_count(current)
        prev_count = _text_tc_count(previous)
        if cur_count > prev_count:
            return True
        return False

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int] | None = None,
        current_token_ids: Sequence[int] | None = None,
        delta_token_ids: Sequence[int] | None = None,
        request: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        # Not inside a tool call block yet — pass content through
        if not self._has_tool_start(current_text):
            return {"content": delta_text}

        # Tool call block just completed
        if self._has_tool_end(current_text, previous_text):
            result = self.extract_tool_calls(current_text, request)
            if result.tools_called:
                # Count previously completed blocks to only emit NEW tool calls.
                prev_complete = previous_text.count("</minimax:tool_call>")
                if prev_complete == 0:
                    # Check bare </invoke> completions (not in wrapped mode)
                    if "<minimax:tool_call>" not in previous_text:
                        prev_complete = previous_text.count("</invoke>")
                # Also count text-format completions from previous text
                prev_complete += len(
                    TEXT_TOOL_CALL_KV_PATTERN.findall(previous_text)
                ) + len(TEXT_TOOL_CALL_FN_PATTERN.findall(previous_text))
                new_calls = result.tool_calls[prev_complete:]
                if new_calls:
                    return {
                        "tool_calls": [
                            {
                                "index": prev_complete + i,
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": tc["arguments"],
                                },
                            }
                            for i, tc in enumerate(new_calls)
                        ]
                    }

        # Inside tool call block but not yet complete — suppress output
        return None
