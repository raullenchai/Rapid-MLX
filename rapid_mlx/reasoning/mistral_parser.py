# SPDX-License-Identifier: Apache-2.0
"""Reasoning parser for Mistral models that think in ``[THINK]...[/THINK]``."""

import re

from .deepseek_v4_parser import DeepSeekV4ReasoningParser


class MistralReasoningParser(DeepSeekV4ReasoningParser):
    """The DeepSeek V4 state machine with Mistral markers.

    The model writes ``[THINK]`` itself, so a reply starts as an answer.
    A call has no closing marker: all text after ``[TOOL_CALLS]`` is left to
    the tool parser, and thinking markers in it are argument text. Inside a
    thought the marker opens a call only when a call follows it
    (``name[ARGS]``, ``name{`` or ``[{``); otherwise the thought mentions it.
    """

    _THINK_START = "[THINK]"
    _THINK_END = "[/THINK]"
    _TOOL_STARTS = ("[TOOL_CALLS]",)
    _TOOL_END = None
    _TOOL_SHAPE = re.compile(r"\s*(?:\[\s*\{|[\w.-]{1,128}(?:\[ARGS\]|\{))")
    _TOOL_SHAPE_PREFIX = re.compile(
        r"\s*(?:\[\s*|[\w.-]{1,128}(?:\[(?:A(?:R(?:GS?)?)?)?)?)?"
    )
    parsed_content_is_final = True

    @property
    def start_token(self) -> str:
        """The thinking budget is enforced with the model's own markers."""
        return self._THINK_START

    @property
    def end_token(self) -> str:
        return self._THINK_END

    def configure_request(self, *, enable_thinking: bool | None = None) -> None:
        self.reset_state(thinking_enabled=enable_thinking is not False)

    def extract_reasoning(
        self, model_output: str, enable_thinking: bool | None = None
    ) -> tuple[str | None, str | None]:
        self.configure_request(enable_thinking=enable_thinking)
        parsed = self._consume(model_output, final=True)
        if parsed is None:
            return None, None
        return parsed.reasoning, parsed.content

    def is_open_in_think(self, accumulated_text: str) -> bool:
        probe = type(self)()
        probe.configure_request()
        probe._consume(accumulated_text)
        return probe._in_reasoning
