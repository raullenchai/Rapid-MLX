# SPDX-License-Identifier: Apache-2.0
"""
Answer-scoped stop-string matching for think-tag and Inkling reasoning models.

User-supplied ``stop=[...]`` sequences truncate the text the client gets
back. For a reasoning model that text is the answer: the chain of thought
between ``<think>`` and ``</think>`` is returned separately as
``reasoning_content`` (or dropped). The schedulers used to match stops
against the raw decoded stream, so a stop string the model merely wrote
while reasoning ended the request inside the ``<think>`` block, and the
client received an empty ``content``. A model asked to count to 10 with
``stop=["10"]`` counts in its reasoning first; an agent whose stop markers
are ``</execute_bash>``-style tags names them while planning.

#1049 fixed this for harmony models by scoping stops to the ``final``
channel (:mod:`.harmony_stop`). This module is the ``<think>`` counterpart:
stops only match the text after the reasoning close marker.

The scheduler cannot tell by itself whether generation starts inside a
reasoning block, because Qwen3.5 / DeepSeek-R1-style templates open
``<think>`` in the prompt and only ``</think>`` appears in the output. The
route layer already answers that question for the streaming reasoning
router (``service.helpers._should_start_in_thinking``), so it attaches a
:class:`ReasoningStopScope` to the request's ``SamplingParams`` and the
schedulers consult it here. Requests without a scope keep the raw-stream
match unchanged.

Inkling scopes begin at the first typed text block, using its parser's
block transitions. Both paths retain a single answer-start offset: later
reasoning blocks after the answer starts are not excluded from stop matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class _InklingStopState:
    blocks: Any = None
    scanned: int = 0
    scanned_text: str = ""
    answer_start: int | None = None
    answer_prefix: str = ""


@dataclass(frozen=True)
class ReasoningStopScope:
    """Where user stops may match for one request.

    ``start_marker`` / ``end_marker`` are the reasoning parser's
    ``start_token`` / ``end_token`` (``<think>`` / ``</think>``).
    ``starts_in_reasoning`` is True when the chat template opened the
    reasoning block in the prompt, so the output begins inside it.
    """

    start_marker: str
    end_marker: str
    starts_in_reasoning: bool = False
    # The engine refines the start from the rendered prompt suffix.
    prompt_owned: bool = False
    # Inkling requires an explicit text-block opener before stops may match.
    answer_marker: str | None = None
    _inkling_state: _InklingStopState = field(
        default_factory=_InklingStopState, init=False, repr=False, compare=False
    )


def build_reasoning_stop_scope(
    reasoning_parser: Any, *, starts_in_reasoning: bool, prompt_owned: bool = False
) -> ReasoningStopScope | None:
    """Return the stop scope for a configured reasoning parser, or ``None``.

    Think-tag parsers and Inkling get a scope. Other parser families keep
    their existing stop matching behavior.
    """
    if reasoning_parser is None:
        return None
    from .inkling_parser import END, TEXT, THINKING, InklingReasoningParser
    from .think_parser import BaseThinkingReasoningParser

    if isinstance(reasoning_parser, InklingReasoningParser):
        return ReasoningStopScope(
            start_marker=THINKING,
            end_marker=END,
            starts_in_reasoning=bool(starts_in_reasoning),
            prompt_owned=prompt_owned,
            answer_marker=TEXT,
        )
    if not isinstance(reasoning_parser, BaseThinkingReasoningParser):
        return None
    start = reasoning_parser.start_token
    end = reasoning_parser.end_token
    if not (isinstance(start, str) and start and isinstance(end, str) and end):
        return None
    return ReasoningStopScope(
        start_marker=start,
        end_marker=end,
        starts_in_reasoning=bool(starts_in_reasoning),
        prompt_owned=prompt_owned,
    )


def answer_start(
    decoded_so_far: str,
    scope: ReasoningStopScope,
    *,
    terminal: bool = False,
) -> int | None:
    """Offset in ``decoded_so_far`` where the answer begins, or ``None``.

    Inkling waits for its first text-block marker, including across headers
    and direct reasoning-to-text transitions. Its block parser keeps quoted
    tool arguments from being mistaken for framing. Whitespace inside the
    text block is answer content. The rules below apply to think-tag scopes.

    * When the prompt opened reasoning, or the output begins with the start
      marker, the first following ``end_marker`` closes reasoning; the answer
      starts after it and after the whitespace the template writes there (the
      reasoning parser strips that whitespace from ``content`` as well).
    * With no close yet, the output is still reasoning when the prompt
      opened the block or the output itself opened it, and cannot be
      classified yet while it is empty or a partial ``start_marker``.
      ``None`` means no user stop may match yet. The scheduler searches the
      whole decoded text on every step, so a stop in text that later turns
      out to be answer is still found at its original position. ``terminal``
      resolves an incomplete opener prefix as ordinary answer text when no
      more output can arrive.
    * Otherwise the model answered without reasoning: ``0``, i.e. the
      pre-scope raw-stream match.
    """
    if scope.answer_marker is not None:
        from .inkling_parser import InklingBlocks

        state = scope._inkling_state
        if state.answer_start is not None:
            # The cached offset is valid while the text that established it
            # is unchanged. ``startswith`` is a memory compare bounded by the
            # reasoning length, negligible next to a decode step; any
            # revision before the offset forces a full reparse.
            if decoded_so_far.startswith(state.answer_prefix):
                return state.answer_start
            state.answer_start = None
            state.answer_prefix = ""
            state.blocks = None
            state.scanned = 0
            state.scanned_text = ""
        # Any revision of already scanned text forces a full reparse.
        # ``startswith`` against the previous text (kept by reference) is a
        # memory compare. The sum over a whole generation is quadratic in
        # characters but tiny in practice: 32k steps growing to 128k
        # characters total about 0.09 s on an M3 Ultra, against minutes of
        # decoding. A bounded window would miss an earlier revision, and
        # the stop path only receives text, not decoder revision metadata.
        if not decoded_so_far.startswith(state.scanned_text):
            state.blocks = None
            state.scanned = 0
            state.scanned_text = ""
        if state.blocks is None:
            state.blocks = InklingBlocks()
        # The parser retains partial markers and quoted-tool state. Only feed
        # newly decoded text; pending marker prefixes are not answer openers,
        # even at a terminal boundary, so they need no final flush here.
        offset = state.scanned - len(state.blocks.buffer)
        events = state.blocks.feed(decoded_so_far[state.scanned :])
        state.scanned = len(decoded_so_far)
        state.scanned_text = decoded_so_far
        for kind, value in events:
            offset += len(value)
            if kind == "marker" and value == scope.answer_marker:
                state.answer_start = offset
                state.answer_prefix = decoded_so_far[:offset]
                return offset
        return None
    head = decoded_so_far.lstrip()
    leading_offset = len(decoded_so_far) - len(head)
    opened_in_output = head.startswith(scope.start_marker)
    close_from = (
        0 if scope.starts_in_reasoning else leading_offset + len(scope.start_marker)
    )
    close = (
        decoded_so_far.find(scope.end_marker, close_from)
        if scope.starts_in_reasoning or opened_in_output
        else -1
    )
    if close != -1:
        start = close + len(scope.end_marker)
        while start < len(decoded_so_far) and decoded_so_far[start].isspace():
            start += 1
        return start
    if scope.starts_in_reasoning:
        return None
    if opened_in_output:
        return None
    if scope.start_marker.startswith(head) and not terminal:
        return None
    return 0


def find_stop_in_answer(
    decoded_so_far: str,
    stop_params: list[str],
    scope: ReasoningStopScope,
    *,
    terminal: bool = False,
) -> tuple[str, int] | None:
    """Match ``stop_params`` against the answer part of ``decoded_so_far``.

    Returns ``(stop_str, global_offset)`` or ``None``. Iteration order
    matches the scheduler's raw-stream path (the first stop in
    ``stop_params`` that occurs wins), so a request whose answer starts at
    offset 0 behaves exactly as before.
    """
    start = answer_start(decoded_so_far, scope, terminal=terminal)
    if start is None:
        return None
    for stop_str in stop_params:
        if not stop_str:
            continue
        idx = decoded_so_far.find(stop_str, start)
        if idx != -1:
            return (stop_str, idx)
    return None
