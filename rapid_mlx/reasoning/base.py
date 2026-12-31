# SPDX-License-Identifier: Apache-2.0
"""
Base classes for reasoning content extraction.

This module provides the abstract base class for reasoning parsers that extract
thinking/reasoning content from model outputs (e.g., <think>...</think> tags).
"""

import inspect
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class DeltaMessage:
    """
    Delta message for streaming reasoning output.

    Contains either reasoning content, regular content, or both when
    transitioning from reasoning to content phase.

    Note: reasoning and content should typically not both be non-None
    except during the transition chunk.

    ``source_segments`` retains the ordered reasoning/content pieces when a
    parser promotes markup from inside the reasoning lane.  Consumers that
    reclassify only a suffix of reasoning can then rebuild interleaved shapes
    such as ``reasoning -> tool call -> reasoning -> answer`` losslessly.
    """

    role: str | None = None
    content: str | None = None
    reasoning: str | None = None
    source_segments: tuple[tuple[str, str], ...] | None = None
    # Token IDs for ``content`` only, when an opt-in reasoning parser can
    # provide an exact aligned projection of its input delta.
    content_token_ids: tuple[int, ...] | None = None

    @property
    def reasoning_content(self) -> str | None:
        """Deprecated: use reasoning instead. Maintained for backward compatibility."""
        return self.reasoning


class ReasoningParser(ABC):
    """
    Abstract base class for reasoning content extraction.

    Reasoning parsers extract thinking/reasoning content from model outputs,
    separating it from the final response content. This is useful for models
    like DeepSeek-R1, Qwen3, etc. that use special tokens to denote reasoning.

    Example:
        Input: "<think>Let me solve this step by step...</think>The answer is 42."
        Output: reasoning="Let me solve this step by step...", content="The answer is 42."
    """

    # Protocols whose private reasoning bytes this parser explicitly owns and
    # removes before a downstream tool parser sees streamed content.
    SANITIZED_REASONING_PROTOCOLS: frozenset[str] = frozenset()

    def __init__(self, tokenizer: Any | None = None):
        """
        Initialize parser with optional tokenizer.

        Args:
            tokenizer: Optional tokenizer for token-based parsing. For rapid-mlx,
                      text-based parsing is sufficient, so this is optional.
        """
        self.tokenizer = tokenizer

    @abstractmethod
    def extract_reasoning(
        self,
        model_output: str,
        enable_thinking: bool | None = None,
    ) -> tuple[str | None, str | None]:
        """
        Extract reasoning content from complete model output.

        Args:
            model_output: Complete text output from the model.
            enable_thinking: Whether the request set
                ``chat_template_kwargs.enable_thinking=True``. ``None``
                preserves pre-#575 behaviour — the load-bearing path is
                ``BaseThinkingReasoningParser`` Case 4 / Qwen3 fallback
                where ``True`` routes truncated bare-text to reasoning
                instead of leaking the whole thought trace to content.
                Channel-based parsers (Harmony / GPT-OSS / Gemma 4) can
                accept and ignore the flag — their tags are unambiguous.

        Returns:
            Tuple of (reasoning_content, final_content).
            Either may be None if not present.
        """
        pass

    @abstractmethod
    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
    ) -> DeltaMessage | None:
        """
        Extract reasoning from streaming delta.

        Uses the "previous + delta = current" model where:
        - previous_text: All text accumulated before this delta
        - current_text: All text including this delta (previous + delta)
        - delta_text: Just the new text in this chunk

        Args:
            previous_text: Accumulated text before this delta.
            current_text: Accumulated text including this delta.
            delta_text: The new text in this streaming chunk.

        Returns:
            DeltaMessage with reasoning and/or content populated,
            or None if this delta should be skipped (e.g., special tokens).
        """
        pass

    def reset_state(self):  # noqa: B027
        """
        Reset any internal state for a new request.

        Called before starting to process a new streaming request.
        Override in subclasses if stateful parsing is needed.
        This is intentionally a default no-op implementation.
        """
        pass

    @property
    def reasoning_start_str(self) -> str | None:  # noqa: B027
        """Protocol marker that opens reasoning, when one exists.

        The serving layer uses this explicit capability when it must
        synthesize a reasoning boundary (for example after a per-request
        reasoning budget is exhausted). Parsers without textual boundaries
        keep the default ``None``.
        """
        return None

    @property
    def reasoning_end_str(self) -> str | None:  # noqa: B027
        """Protocol marker that closes reasoning, when one exists."""
        return None

    def finish_stream(self) -> "DeltaMessage | None":  # noqa: B027
        """Drain bytes held only for incremental marker detection.

        This is the streaming-detector lifecycle hook. Unlike
        :meth:`finalize_streaming`, it must not re-parse accumulated output or
        reclassify an already emitted response; it may only release bytes the
        incremental parser still owns. The postprocessor invokes it once at
        end-of-stream for every parser. Stateless parsers return ``None``.
        """
        return None

    def prepare_forced_reasoning_end(self) -> None:  # noqa: B027
        """Notify a stateful parser that the next end marker is synthetic.

        The default is a no-op because ordinary think-tag parsers use the same
        post-close state for natural and budget-forced transitions. Protocols
        whose model will later emit its genuine close marker may override this
        to keep that later marker structural rather than user-visible.
        """
        return None

    def finalize_streaming(  # noqa: B027
        self,
        accumulated_text: str,
        *,
        matched_stop: str | None = None,
        prompt_thinking_active: bool = False,
        finish_reason: str | None = None,
    ) -> "DeltaMessage | None":
        """
        Finalize streaming and return optional correction chunk.

        Called after the stream loop completes. Subclasses can override
        to emit a correction (e.g., reclassifying short no-tag output
        that was initially treated as reasoning).

        Args:
            accumulated_text: Complete accumulated text from the stream.
            matched_stop: When non-None, indicates the engine truncated
                the output because a user-supplied stop string matched
                (scheduler.py:3673). Combined with
                ``prompt_thinking_active=True`` this is the
                D-STOP-THINK signal: the chat template injected
                ``<think>\\n`` so the opener never reaches the parser,
                yet the model WAS in active thinking mode when the
                user stop fired. ``matched_stop`` alone is NOT
                sufficient — a casual answer like ``"The answer is
                STOP"`` under ``stop=["STOP"]`` also has
                ``matched_stop`` set but is not chain-of-thought.
            prompt_thinking_active: True when the request's
                ``enable_thinking`` resolved to non-False AND the
                chat template contains a ``<think>`` injection (the
                same boolean ``_should_start_in_thinking`` computes in
                routes/anthropic.py). Combined with ``matched_stop``
                this distinguishes "model is thinking via injected
                template, user stop trimmed mid-thought" (route to
                reasoning) from "model is answering casually, the
                stop string is part of the literal answer" (flip to
                content).
            finish_reason: D-STOP-THINK codex round-6 BLOCKING (PR #799).
                When ``"length"`` AND ``prompt_thinking_active=True``,
                this is the ``max_tokens``-cut analogue of stop-mid-think:
                the model was thinking via the injected template and the
                budget ran out before ``</think>`` was emitted. Subclasses
                MUST route the accumulated bytes to ``reasoning`` (not
                ``content``) under this condition — otherwise the same
                reasoning trace leaks into both channels, exactly the
                D-STOP-THINK bug this PR closes.

        Returns:
            DeltaMessage correction chunk, or None if no correction needed.
        """
        pass

    # ------------------------------------------------------------------
    # r5-D — finalize-on-truncation hook (shared across parser families)
    # ------------------------------------------------------------------
    #
    # When the non-streaming aggregator finishes with
    # ``finish_reason="length"`` and the parser was still mid-think (the
    # closing sentinel — ``</think>``, ``<channel|>``, harmony
    # ``<|end|>`` — never arrived), the default ``extract_reasoning``
    # routing on several parsers leaked the in-progress thought into
    # ``content`` (glm4 autonomous, minimax <think>-opener) or duplicated
    # it across both fields (gemma4 ``<|channel>thought``). Each parser
    # SHOULD return True from ``is_open_in_think`` when its accumulated
    # buffer indicates a not-yet-closed reasoning state so the route's
    # finalize layer can re-classify the buffer as ``reasoning_content``
    # and set ``content=None``. The default implementation returns False
    # so non-thinking parsers (ui_tars, models that never opened a think
    # span) keep current behaviour.
    #
    # See ``finalize_truncation`` below for the shared router and the
    # ``gemma4`` / ``glm4`` / ``minimax`` / ``think_parser`` overrides
    # for the family-specific marker checks.
    def is_open_in_think(self, accumulated_text: str) -> bool:  # noqa: B027
        """Return True iff ``accumulated_text`` ends inside an
        unclosed reasoning span this parser would route as reasoning.

        Default: ``False`` (no-think / safe fallback). Subclasses with
        explicit think markers (``<think>``, ``<|channel>thought``,
        Harmony analysis) override and inspect their own tags.
        """
        del accumulated_text  # noqa: F841 — default is no-think
        return False


def release_held_text(parser: ReasoningParser) -> DeltaMessage | None:
    """The end of a stream that ``parser`` still held back, or ``None``.

    Call it once, before :func:`finalize_streaming_compat`, and skip that call
    if this returned something: some parsers release the same text from both.
    """
    finish_stream = getattr(parser, "finish_stream", None)
    if not callable(finish_stream):
        return None
    try:
        held: DeltaMessage | None = finish_stream()
        return held
    except Exception:
        logger.warning(
            "%s.finish_stream raised; held text is lost",
            type(parser).__name__,
            exc_info=True,
        )
        return None


def finalize_streaming_compat(
    parser: ReasoningParser,
    accumulated_text: str,
    *,
    matched_stop: str | None = None,
    prompt_thinking_active: bool = False,
    finish_reason: str | None = None,
) -> DeltaMessage | None:
    """Call ``finalize_streaming`` without breaking legacy parsers.

    Also flushes any pending streaming ``<tool_call>`` buffer if the
    parser supports the promotion port (waybarrios#433 / #344). A
    pending buffer means the stream ended after a ``<tool_call>``
    opener but before the closer — the bytes must be flushed to
    ``content`` so the downstream tool parser sees them. The flush
    output is merged with the subclass's ``finalize_streaming`` return
    (subclass content + tool buffer concatenated; subclass reasoning
    preserved) so finalize behaviour for non-promotion paths
    (D-STOP-THINK suppression, bare-text fallback, #569 rescue) is
    unchanged.
    """
    params = inspect.signature(parser.finalize_streaming).parameters
    supports_kwargs = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    supports_new_args = supports_kwargs or {
        "matched_stop",
        "prompt_thinking_active",
        "finish_reason",
    }.issubset(params)
    if supports_new_args:
        msg = parser.finalize_streaming(
            accumulated_text,
            matched_stop=matched_stop,
            prompt_thinking_active=prompt_thinking_active,
            finish_reason=finish_reason,
        )
    else:
        msg = parser.finalize_streaming(accumulated_text)

    # Tool-call promotion flush — only fires when the parser carries
    # an unflushed ``<tool_call>`` buffer from streaming. Local import
    # avoids a circular import between ``base.py`` and
    # ``think_parser.py``.
    flush_method = getattr(parser, "_flush_pending_tool_call", None)
    if callable(flush_method):
        flush = flush_method()
        if flush is not None:
            if msg is None:
                return flush
            # Merge: subclass content + flushed tool_call; subclass
            # reasoning preserved (the flush is a content-only emit
            # for the tool-call buffer plus an optional reasoning-only
            # emit for an unresolved ``_reasoning_carry``).
            #
            # Dedup guard (codex round-3 BLOCKING): the subclass
            # ``finalize_streaming`` re-derives its emission from
            # ``accumulated_text`` and has no knowledge of the
            # streaming filter's buffered state. For Qwen3 at natural
            # EOS the override returns ``DeltaMessage(content=cleaned)``
            # where ``cleaned`` already includes the buffered
            # ``<tool_call>`` bytes; at ``finish_reason="length"`` it
            # returns ``DeltaMessage(reasoning=cleaned)`` with the
            # buffered bytes routed to reasoning. Appending
            # ``flush.content`` blindly would duplicate the tool_call
            # block (natural EOS) or leak it into BOTH channels
            # (length truncation). Strip the exact buffered span from
            # ``msg.content``/``msg.reasoning`` before merging — the
            # flush owns the wire emission of the tool-call buffer.
            subclass_content = msg.content
            subclass_reasoning = msg.reasoning
            if flush.content:
                # The flush content is the buffered tool-call XML/JSON
                # block — ALWAYS the trailing in-progress call (the
                # only unclosed one at stream end). Use ``rfind`` and
                # only strip when the match is at the END of the
                # subclass output (modulo trailing whitespace). An
                # earlier completed call may share the same prefix
                # (e.g. two ``<tool_call>\n{"name": "f"…`` blocks);
                # a first-occurrence ``replace`` could corrupt that
                # earlier block instead of removing the trailing
                # buffered duplicate — codex round-4 finding #7.
                def _strip_trailing(buf: str, span: str) -> str | None:
                    idx = buf.rfind(span)
                    if idx < 0:
                        return buf or None
                    # Trailing modulo whitespace: any chars after the
                    # match must be only whitespace.
                    if buf[idx + len(span) :].strip() != "":
                        return buf or None
                    stripped = buf[:idx] + buf[idx + len(span) :]
                    return stripped or None

                if subclass_content:
                    subclass_content = _strip_trailing(subclass_content, flush.content)
                if subclass_reasoning:
                    subclass_reasoning = _strip_trailing(
                        subclass_reasoning, flush.content
                    )
            merged_content_parts: list[str] = []
            if subclass_content:
                merged_content_parts.append(subclass_content)
            if flush.content:
                merged_content_parts.append(flush.content)
            merged_content = "".join(merged_content_parts) or None
            merged_reasoning_parts: list[str] = []
            if subclass_reasoning:
                merged_reasoning_parts.append(subclass_reasoning)
            if flush.reasoning:
                merged_reasoning_parts.append(flush.reasoning)
            merged_reasoning = "".join(merged_reasoning_parts) or None
            return DeltaMessage(
                role=msg.role,
                reasoning=merged_reasoning,
                content=merged_content,
            )
    return msg


def finalize_truncation(
    open_in_think: bool, buffer: str | None
) -> tuple[str | None, str | None]:
    """Route an unclosed reasoning buffer at ``finish_reason="length"``.

    Shared finalize-on-truncation helper invoked by the non-streaming
    aggregator (``rapid_mlx/service/helpers.py::_finalize_content_and_reasoning``)
    when a reasoning parser's first-pass ``extract_reasoning`` would
    otherwise emit ``(None, buffer)`` (content leak) or
    ``(buffer, buffer)`` (duplication). Each parser exposes the
    family-specific open-in-think check via ``is_open_in_think``; the
    router itself is parser-agnostic.

    The contract is symmetric:

    * ``open_in_think=True``  → ``(reasoning_content=buffer,
      content=None)`` — everything in the buffer was inside the
      think tag.
    * ``open_in_think=False`` → ``(reasoning_content=None,
      content=buffer)`` — think already closed (or never opened);
      the buffer is plain content.

    Empty / ``None`` buffer short-circuits to ``(None, None)`` so
    callers do not need to guard the empty case at the call site.

    Returns ``(reasoning_content, final_content)``. Either may be
    ``None``.
    """
    if not buffer:
        return None, None
    if open_in_think:
        return buffer, None
    return None, buffer
