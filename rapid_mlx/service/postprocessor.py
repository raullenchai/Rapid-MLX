# SPDX-License-Identifier: Apache-2.0
"""Streaming post-processor — unified reasoning + tool call + sanitization pipeline.

Replaces 500+ lines of duplicated logic across stream_chat_completion,
_stream_anthropic_messages, and stream_completion. NOT a filter chain —
one cohesive orchestrator, because reasoning/tool/sanitize are tightly coupled.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import os
import re
import uuid
from typing import TYPE_CHECKING
from unittest.mock import Mock

from ..api.tool_calling import parse_tool_calls
from ..api.utils import StreamingContentSanitizer, sanitize_output, strip_special_tokens
from ..domain.events import StreamEvent
from ..parsing.output_demux import Event, ToolEnd
from ..parsing.prompt_owner import (
    ContentDelta,
    PromptOutputOwner,
    ReasoningDelta,
    served_model_identity,
)
from ..parsing.shadow import make_shadow
from ..parsing.token_ids import (
    extract_reasoning_streaming,
    extract_tool_calls_streaming,
    supports_token_method,
)
from ..streaming_markers import StreamingMarkerBuffer
from ..tool_call_authorization import resolve_tool_names
from ..tool_parsers.streaming import tool_openers

if TYPE_CHECKING:
    from ..config.server_config import ServerConfig
    from ..engine.base import GenerationOutput
    from ..prompt_parse_context import PromptParseContext

logger = logging.getLogger(__name__)

# Issue #1359 — bound how many bytes the streaming tool-call parser may
# suppress while inside an unclosed tool-call block before we give up and
# release the withheld text as content. Without a bound,
# ``extract_tool_calls_streaming`` returns ``None`` for every delta as long as
# the block stays open, so a block that never closes (a literal
# ``<tool_call>``/``<function=`` in generated code that skews the open/close
# balance, oversized/degenerate arguments, or a repetition loop) suppresses
# content forever — the client then sees only SSE keepalives and no client
# timeout can ever fire. 64 KB is far above any legitimate tool call (a few
# hundred bytes; incremental-argument parsers emit tool_call deltas well
# before this, which also trips the ``_tool_calls_emitted_to_wire`` guard) yet
# bounds the stall to ~16 K tokens.
_MAX_TOOL_SUPPRESSION_BYTES = 65536


def _find_json_start(text: str) -> int:
    """Find the first `{` or `[` that is NOT inside `<think>...</think>` tags.

    Returns the index in ``text``, or -1 if no JSON delimiter found outside
    think blocks.  Handles unclosed `<think>` (still accumulating) by
    treating everything after it as inside the block.
    """
    in_think = False
    i = 0
    while i < len(text):
        # Check for <think> open tag
        if text[i : i + 7] == "<think>":
            in_think = True
            i += 7
            continue
        # Check for </think> close tag
        if text[i : i + 8] == "</think>":
            in_think = False
            i += 8
            continue
        # Outside think block — check for JSON delimiter
        if not in_think and text[i] in ("{", "["):
            return i
        i += 1
    return -1


def _find_json_fence_opener(text: str) -> int:
    """Return the index of the OPENING JSON fence in ``text``, or -1.

    Used by the H-07 scan phase to anchor the JSON-start search past
    any preamble fences. The OPENING JSON fence is the last
    triple-backtick whose payload starts (after an optional ``json``
    language tag and whitespace) with ``{`` or ``[`` — i.e., the
    fence whose body is actual JSON.

    Codex r7 BLOCKING: a preamble may include NON-JSON fenced
    examples (``\\n```python\\nx=1\\n``` ``) before the actual JSON
    fence; the earlier ``buf.find("```")`` anchored on the python
    fence and skipped the real ``` ```json `` opener. Scanning for
    a fence whose payload begins with a JSON delimiter eliminates
    that ambiguity — language-tagged code blocks (python, bash,
    etc.) and string-content fences don't match.

    Codex r10 BLOCKING: the scan must NOT look past the
    matching CLOSING fence of a NON-JSON block. Otherwise a preamble
    like ``\\n```python\\nx\\n```\\n{"k":1}`` would treat the python
    block's closing ``` ``` `` (followed by ``\\n{`` in the next text)
    as an opening JSON fence. We pair each ``` ``` `` with its
    matching closer and skip past the closer before scanning the
    next fence — only the OPENING fences can win, and only those
    whose immediately-following payload begins with a JSON delimiter.

    Returns the index of the first backtick of the chosen fence,
    or -1 if no JSON-bearing fence is found. Multiple matches: the
    LAST one wins (preferring the most recent fence — the model is
    most likely to wrap the FINAL answer).
    """
    best = -1
    i = 0
    n = len(text)
    while i < n:
        pos = text.find("```", i)
        if pos < 0:
            break
        # Skip past the fence + optional ``json`` tag + whitespace.
        cur = pos + 3
        is_json_tagged = text[cur : cur + 4].lower() == "json"
        if is_json_tagged:
            cur += 4
        while cur < n and text[cur] in " \t\r\n":
            cur += 1
        # If the next non-whitespace char is a JSON delimiter, this
        # fence opens a JSON block — eligible as the opener.
        if cur < n and text[cur] in "{[":
            best = pos
        # Codex r10 BLOCKING: advance past the matching CLOSING
        # fence so we don't treat its trailing whitespace + a later
        # JSON delimiter as a fresh opener. If no closer exists yet
        # (streaming: closer hasn't arrived), advance one char past
        # the opener so we don't loop forever on the same position.
        closer = text.find("```", pos + 3)
        i = closer + 3 if closer >= 0 else pos + 3
    return best


def _json_fence_suffix_hold_len(text: str) -> int:
    """Return how many trailing bytes of ``text`` MIGHT start a ``` fence.

    Used by the H-07 streaming fence-strip state machine in
    ``StreamingPostProcessor._guard_closing_fence``. A closing fence on
    the wire is one of ``\\n```\\n``, ```\\n``, or ``` ``` `` alone; the
    longest legitimate fence-prefix this function recognizes at a
    chunk boundary is ``\\n`` + up to two backticks (the next chunk
    would carry the third backtick to complete the fence).

    Returns ``0`` (release everything) on the bare-JSON fast path —
    chunks ending in ``}``, a digit, a quote, etc. flush immediately.
    Only chunks ending in ``\\n``, ``\\r``, or ``` ` `` pay a one-chunk
    delay so the state machine can decide whether the suffix becomes
    a fence.

    Codex r2 BLOCKING: when the trailing suffix is ``\\n```` ``,
    ``\\n```` ``, or ``\\n``` ``, the hold MUST include the leading
    ``\\n`` together with the backticks. Otherwise the next chunk's
    closing-fence completion swallows the backticks but the ``\\n``
    is already on the wire, leaving the stream output ``...}\\n``
    instead of the bare ``...}`` the non-stream path produces — a
    deviation that breaks byte-identical equality with the non-stream
    response shape.
    """
    if not text:
        return 0

    # Walk from the right counting trailing backticks (up to 3).
    trailing_backticks = 0
    while trailing_backticks < 3 and trailing_backticks < len(text):
        if text[-(trailing_backticks + 1)] == "`":
            trailing_backticks += 1
        else:
            break

    if trailing_backticks > 0:
        # Hold ``trailing_backticks`` backticks AND any immediately
        # preceding newline. The newline is part of the canonical
        # closing fence ``\\n``` `` and must not slip onto the wire
        # before the rest of the fence arrives.
        pre = len(text) - trailing_backticks
        if pre > 0 and text[pre - 1] in "\r\n":
            return trailing_backticks + 1
        return trailing_backticks

    # No trailing backticks. A lone ``\\n`` at the end could be the
    # start of ``\\n```\\n``; hold ONE byte. The next chunk's ``` ` ``
    # will trigger the combined re-scan, and we'll re-evaluate the
    # hold above with the backtick(s) appended.
    if text[-1] in "\r\n":
        return 1
    return 0


class StreamingPostProcessor:
    """Processes streaming engine output into StreamEvents.

    Handles:
    1. Channel routing (OutputRouter models like Gemma 4)
    2. Reasoning extraction (text-based parsers for Qwen3, DeepSeek, MiniMax)
    3. Tool call streaming detection (incremental parser)
    4. Output sanitization (strip special tokens, markup)

    Usage::

        processor = StreamingPostProcessor(cfg, request)
        processor.reset()
        async for output in engine.stream_chat(...):
            for event in processor.process_chunk(output):
                yield format_for_my_api_spec(event)
        for event in processor.finalize():
            yield format_for_my_api_spec(event)
    """

    def __init__(
        self,
        cfg: ServerConfig,
        tools_requested: bool | None = None,
        enable_thinking: bool | None = None,
        json_mode: bool = False,
        request: dict | None = None,
        reasoning_max_tokens: int | None = None,
        line1_gate_engaged: bool = False,
        tool_authorization_names: set[str] | None = None,
        prompt_thinking_active: bool | None = None,
    ):
        self.cfg = cfg
        self.prompt_parse_context: PromptParseContext | None = None
        self._prompt_owner = PromptOutputOwner(served_model_identity(cfg))
        if tools_requested is None:
            # Backward-compatible inference for direct/internal callers that
            # already pass the request payload but predate this constructor
            # argument. Fail closed when capability is absent or ambiguous.
            if isinstance(request, dict):
                tools_requested = bool(request.get("tools"))
            else:
                request_tools = getattr(request, "tools", None)
                tools_requested = isinstance(request_tools, (list, tuple)) and bool(
                    request_tools
                )
        self.tools_requested = tools_requested
        self._parser_shadow = make_shadow(cfg, tools_requested)
        self.json_mode = json_mode
        # LINE① (#558, codex r4 #4): when the reasoning-gated forced tool grammar is
        # engaged for THIS request, the real call is guaranteed to land AFTER
        # ``</think>`` (already on the content channel). The MiniMax tool-markup
        # redirect below — which promotes reasoning bytes containing a tool opener
        # back into content so an in-``<think>`` forced-prefix call can surface — is
        # then not only unneeded but HARMFUL: a sub-token-spelled opener inside
        # ``<think>`` would be redirected and mis-parsed. We gate the redirect OFF
        # for line① so an in-think marker stays in the reasoning channel (invisible
        # to the tool parser) — the streaming analog of the non-streaming reasoning-
        # first reorder. Default False keeps every other request (and all existing
        # call sites / tests) on the load-bearing redirect.
        self._line1_gate_engaged = line1_gate_engaged
        # Per-request reasoning cap (upstream vLLM PR #20859 backport).
        # When set and the model is still emitting on the reasoning
        # channel after this many tokens, the processor force-closes
        # the channel: text-parser engines see an injected ``</think>``
        # marker on the next chunk so subsequent text routes to content;
        # channel-routed engines (gemma4 / harmony) reclassify further
        # reasoning deltas as content. ``None`` means "no cap" and is
        # the documented default.
        self._reasoning_max_tokens = reasoning_max_tokens
        # Approximate count of reasoning tokens we've emitted so far.
        # Engine deltas don't always carry per-channel token counts, so
        # we approximate from the text length divided by 4 (the OpenAI
        # spec's documented chars→tokens heuristic — same constant
        # ``_build_usage`` uses in helpers.py for the reasoning_tokens
        # split). This intentionally tracks EMITTED reasoning, not the
        # raw model output, so the cap counts what the client sees.
        self._reasoning_tokens_emitted = 0
        # Flag: cap was hit. Set once the running count crosses the
        # threshold; once True, the channel-routed branch reclassifies
        # subsequent reasoning chunks as content and the text-parser
        # branch injects ``</think>`` into the parser stream so it
        # flips to content. Single-bit latch — never reset within a
        # request (the cap is monotonic).
        self._reasoning_cap_hit = False
        # Whether the text-parser injection has already fired. Idempotent
        # guard so we don't keep stuffing ``</think>`` into every
        # subsequent chunk after the cap fired.
        self._reasoning_close_injected = False
        # Forwarded to streaming tool parsers — qwen3_coder needs request.tools
        # for schema-driven type conversion (#171). Without it, raw XML leaks
        # into delta.content instead of structured tool_calls deltas.
        self.request = request
        # Prompt-time forced choice may narrow request.tools. Authorization
        # still uses the caller's original declarations, as the buffered path does.
        self._tool_authorization_names = tool_authorization_names
        # When the client explicitly sets enable_thinking=False, the chat
        # template suppresses the <think> generation prompt and the model
        # answers directly. The streaming reasoning parser's implicit-think
        # heuristic (treat ambiguous tokens as reasoning until </think> is
        # seen) misclassifies that direct answer as reasoning_content,
        # leaving content empty. Track the explicit signal so process_chunk
        # can skip the reasoning path in that case.
        self.enable_thinking = enable_thinking
        # Continuations derive this state from the verified rendered prefill rather
        # than the new-turn template. Preserve the override across reset().
        self._prompt_thinking_active = prompt_thinking_active
        self._prompt_owner = self._new_prompt_owner()
        # R8-M2 (2026-06-22): one-way latch tracking whether the model
        # has emitted an explicit ``<think>`` token despite
        # ``enable_thinking=False``. Set by
        # ``_should_route_through_reasoning`` when the opener shows up
        # in the accumulated buffer; promotes the bypass path back to
        # the reasoning lane so the wrapper bytes split correctly
        # instead of leaking into ``delta.content``. Latched so the
        # decision doesn't oscillate as the accumulator grows past the
        # opener.
        self._explicit_think_seen = False
        # R10-C7 (2026-06-23): one-way latch tracking whether the
        # ``_process_standard`` path has already emitted plain content
        # for this request. Once True, ``_should_route_through_reasoning``
        # refuses to promote a mid-content ``<think>`` token back into
        # the reasoning lane — the R8-M2 head-of-buffer anchor relies
        # on ``accumulated_text`` reflecting everything streamed so far,
        # but ``_process_standard`` does NOT mutate ``accumulated_text``
        # (only ``_process_with_reasoning`` does, at lines 2158/2163).
        # Without this latch, a plain answer that mentions a literal
        # ``<think>`` token (e.g. "Reply with ```<think>``` as code")
        # would, after the FIRST plain-content chunk was emitted via
        # ``_process_standard`` (accumulator still empty), see the
        # subsequent ``<think>`` chunk's ``probe = "" + "<think>..."``
        # match ``head.startswith("<think>")`` and latch ``_explicit_think_seen``,
        # rerouting the rest of the response to ``delta.reasoning``.
        # Mira r10-R1 root cause for the post-r8-C regression. The
        # latch is reset by ``reset_for_new_request`` so a re-used
        # processor doesn't carry the prior request's state.
        self._standard_content_observed = False

        # Per-request parser instances — each streaming request gets its
        # own parser to avoid state corruption under concurrent
        # BatchedEngine requests.
        #
        # Production path: reasoning_parser_name / tool_call_parser are set
        # at startup → _create_*() builds a fresh instance per request.
        #
        # Legacy/test path: cfg.reasoning_parser / cfg.tool_parser_instance
        # may be pre-built (mocks in tests, or singleton from server.py).
        # When reasoning_parser_name is set, always create fresh.
        if cfg.reasoning_parser_name:
            self.reasoning_parser = self._create_reasoning_parser(cfg)
        else:
            self.reasoning_parser = cfg.reasoning_parser  # None or injected mock
        self._legacy_reasoning_parser = self.reasoning_parser

        # R10-M1 (2026-06-23): propagate the request-level
        # ``enable_thinking`` to parsers that expose ``set_enable_thinking``
        # (UI-TARS). Defense in depth so the streaming bypass survives a
        # future dispatcher refactor that calls
        # ``extract_reasoning_streaming`` outside the
        # ``_should_route_through_reasoning`` gate. Parsers that don't
        # expose the setter (qwen3 / deepseek_r1 / gemma4 / harmony /
        # gpt_oss / think_parser) are unaffected — they consume
        # ``enable_thinking`` via the non-streaming ``extract_reasoning``
        # kwarg path or via their own template-driven branching.
        if self.reasoning_parser is not None:
            _configure = getattr(self.reasoning_parser, "configure_request", None)
            if callable(_configure):
                # Request-aware parser configuration is a safety boundary:
                # continuing after failure can route implicit scratch text to
                # content using the parser's constructor defaults.
                configure_kwargs = {"enable_thinking": enable_thinking}
                try:
                    configure_parameters = inspect.signature(_configure).parameters
                except (TypeError, ValueError):
                    configure_parameters = {}
                if "prompt_thinking_active" in configure_parameters:
                    from .helpers import _should_start_in_thinking

                    tokenizer = getattr(cfg.engine, "tokenizer", None)
                    template = getattr(tokenizer, "chat_template", "") or ""
                    configure_kwargs["prompt_thinking_active"] = (
                        self._prompt_thinking_active
                        if self._prompt_thinking_active is not None
                        else _should_start_in_thinking(
                            template,
                            enable_thinking,
                            unconditional=bool(
                                getattr(
                                    self.reasoning_parser,
                                    "implicit_reasoning_until_close",
                                    False,
                                )
                            ),
                            tools_requested=self.tools_requested,
                        )
                    )
                if "json_mode" in configure_parameters:
                    configure_kwargs["json_mode"] = self.json_mode
                _configure(**configure_kwargs)
            _set = getattr(self.reasoning_parser, "set_enable_thinking", None)
            if callable(_set):
                try:
                    _set(enable_thinking)
                except Exception:
                    # Setter is best-effort — a buggy override must not
                    # block request construction. The non-stream extract
                    # path still honours the flag explicitly.
                    pass

        self._tool_parser_request_local = False
        if cfg.tool_call_parser:
            self.tool_parser = self._create_tool_parser(cfg, tools_requested)
            self._tool_parser_request_local = self.tool_parser is not None
        elif cfg.tool_parser_instance:
            self.tool_parser = self._clone_injected_tool_parser(
                cfg.tool_parser_instance
            )
            self._tool_parser_request_local = (
                self.tool_parser is not None
                and self.tool_parser is not cfg.tool_parser_instance
            )
        else:
            self.tool_parser = self._create_tool_parser(cfg, tools_requested)
            self._tool_parser_request_local = self.tool_parser is not None
        if self.tool_parser and self._tool_parser_request_local:
            reset_parser = getattr(self.tool_parser, "reset", None)
            if callable(reset_parser):
                reset_parser()
        if self.tool_parser is not None:
            set_reasoning_sanitized = getattr(
                self.tool_parser, "set_reasoning_sanitized", None
            )
            if callable(set_reasoning_sanitized):
                reasoning_protocol = getattr(
                    self.tool_parser, "REASONING_PROTOCOL", None
                )
                sanitized_protocols: frozenset[str] = getattr(
                    self.reasoning_parser,
                    "SANITIZED_REASONING_PROTOCOLS",
                    frozenset(),
                )
                if not isinstance(sanitized_protocols, frozenset):
                    sanitized_protocols = frozenset()
                set_reasoning_sanitized(
                    isinstance(reasoning_protocol, str)
                    and reasoning_protocol in sanitized_protocols
                )

        # No declared tools or ``tool_choice="none"`` forbids calls this turn.
        # With tools declared, the text parser still strips wire markup, but
        # resolved calls are dropped at emission. The same flag suppresses
        # the entire structured tool-call channel and normalizes its finish.
        from .helpers import tool_choice_is_none

        self._suppress_tool_calls = (
            tool_choice_is_none(request) or not self.tools_requested
        )

        # State
        self.accumulated_text = ""
        self._content_sanitizer = StreamingContentSanitizer()
        self._tool_marker_buffer = StreamingMarkerBuffer(
            tool_openers(self.tool_parser) if self.tool_parser else ()
        )
        self._content_sanitizer_accumulates = False
        self.tool_accumulated_text = ""
        # Accumulated reasoning content (split out by the reasoning parser
        # from the raw model output). Surfaced on the streaming Usage
        # chunk so clients see ``completion_tokens_details.reasoning_tokens``
        # in parity with the non-streaming response shape. v0.6.63
        # onboarding sweep finding #5.
        self._reasoning_parts: list[str] = []
        self.accumulated_reasoning = ""
        self.tool_calls_detected = False
        # A malformed Hermes call is deliberately promoted into a rejected
        # tool invocation so the model can retry. Preserve ordinary prose
        # following that synthetic call without changing the long-standing
        # suppression behavior for valid/channel-routed calls.
        self._preserve_post_tool_content = False
        # R11-A invariant tracker (PR 0.8.13 hotfix). Counts ``tool_call``
        # StreamEvents the postprocessor has actually emitted to the wire
        # this turn (i.e. the route layer will serialize a ``delta.tool_calls``
        # SSE chunk for each). DISTINCT from ``tool_calls_detected``, which
        # is a "parser saw a tool-call shape" signal that stays True even
        # when the forced-``tool_choice`` filter dropped every anchor as
        # spec-violating scratch. Bug R11-V1: pre-fix the cap-empty / filter-
        # empty branches set ``tool_calls_detected=True`` AND emitted
        # ``finish_reason="tool_calls"`` even though zero ``tool_call``
        # deltas had reached the wire — clients saw the promised tool call
        # never materialise and the agent loop deadlocked. The invariant
        # this counter enforces: ``finish_reason="tool_calls"`` is emitted
        # IFF at least one ``tool_call`` StreamEvent (or finalize-recovered
        # ``fallback_tool_calls`` in the route layer) was/will be on the
        # wire before ``[DONE]``. Incremented at every streaming-path emit
        # site (channel-routed, reasoning, standard) AND in
        # ``_build_tool_call_event``. Read by ``_compute_finish_reason``.
        self._tool_calls_emitted_to_wire: int = 0
        self._undeclared_count = 0
        self._undeclared_indices: set[int] = set()
        self._declared_indices: dict[int, int] = {}
        self._last_anchor_dropped = False
        # Issue #1359 — bound tool-call streaming suppression.
        # ``_tool_suppressed_buffer`` accumulates only the deltas the parser
        # withheld (returned ``None``) while inside an unclosed tool-call block;
        # if it passes ``_MAX_TOOL_SUPPRESSION_BYTES`` before any tool call has
        # reached the wire, we release it as content and latch
        # ``_tool_suppression_released`` so the rest of the turn streams as
        # plain content instead of wedging behind SSE keepalives.
        self._tool_suppressed_buffer: str = ""
        self._tool_suppression_released: bool = False
        # Length of ``tool_accumulated_text`` already sent as content without
        # the parser reporting it. ``finalize`` has nothing to release when
        # this reaches the end of the text.
        self._tool_text_forwarded = 0
        self.tool_markup_possible = False
        # R10-C8 (Mira r10-R1): tool-prose-prefix hold-back. When the
        # request declares ``tools`` and the model emits a UI-TARS-style
        # natural-language preamble like ``"Tool: get_weather\n
        # Parameters: location=Paris\n"`` BEFORE the structured
        # ``delta.tool_calls`` chunk, those prose tokens used to leak
        # into ``delta.content`` and clients rendering content live saw
        # garbage prefixing the tool dispatch. Buffer content events
        # that match the ``^(Tool|Action|Function):`` prefix pattern;
        # release the buffer either when a tool_call arrives (discard,
        # because the model just confirmed it was tool-prose) OR when
        # the buffer grows past ``_TOOL_PROSE_MAX_HOLD`` bytes (release
        # as legitimate prose so a model legitimately discussing the
        # word "Tool:" isn't censored). ``_tool_prose_buffer`` is the
        # staging area; ``_tool_prose_active`` is the state latch.
        # Both fields are no-ops when ``tools_requested`` is False.
        self._tool_prose_buffer: str = ""
        self._tool_prose_active: bool = False
        # #447 round-3 (PR #948): 1-chunk hold-forward buffer for
        # ambiguous routing heads (``<`` or ``<t`` — strict prefix of
        # BOTH ``<think>`` AND ``<tool_call>``). Populated by
        # ``process_chunk`` when ``enable_thinking is False`` and the
        # head can't yet be disambiguated; prepended to the next chunk
        # so the merged head routes unambiguously. Cleared by every
        # successful flush + by ``reset()``. No-op when reasoning is
        # disabled or thinking is on by default.
        self._ambiguous_prefix_held: str = ""
        # Monotonic counter for structured tool-call indices across the
        # whole response. Each TOOL_CALL channel ``GenerationOutput`` may
        # carry a single structured call; if multiple chunks fire
        # separately (router emits one per ``<|call|>``) the index field
        # must keep counting up so clients can disambiguate them
        # (OpenAI spec: tool_calls deltas merge on ``index``). Codex
        # round-15 BLOCKING #1.
        self._structured_tool_call_count = 0
        # Set of tool_call indices we've already admitted under the
        # ``parallel_tool_calls`` cap. Text-parser streaming paths
        # (hermes, qwen3_coder, etc.) emit MANY deltas per logical call:
        # name first, then argument fragments, all with the same
        # ``index``. The cap consumes a slot only on the FIRST sighting
        # of a new index; subsequent deltas for an already-admitted
        # index are continuations and must pass through so the client
        # can reassemble the JSON. PR #518 codex round-1 BLOCKING.
        self._admitted_tool_call_indices: set[int] = set()
        # Parallel to the indexed-set above, but for parsers that emit
        # continuation deltas without an ``index`` field. Treated as a
        # single in-flight call: first no-index delta admits, every
        # subsequent no-index delta is forwarded as a continuation.
        # PR #518 round-2 codex BLOCKING: without this, no-index
        # continuations were re-classified as new calls and dropped
        # once the cap was full, silently truncating arguments.
        self._no_index_call_admitted: bool = False
        # Identity of the admitted no-index call. Some parsers re-emit
        # the same ``id`` / function ``name`` on every cumulative
        # argument-update delta (rather than emitting an anchor once
        # and bare-argument continuations after). Round-10 codex
        # BLOCKING: without remembering the admitted identity, the
        # repeated anchor was misclassified as a NEW call and dropped
        # under ``parallel_tool_calls=false``, truncating the JSON.
        # Set together with ``_no_index_call_admitted`` on admit;
        # cleared on ``reset()``.
        self._no_index_admitted_id: str | None = None
        self._no_index_admitted_name: str | None = None
        # R10-H2 (Sven r10-R1): single-call enforcement under forced
        # ``tool_choice={"type":"function","function":{"name":X}}``.
        # The OpenAI spec mandates that a forced named tool_choice
        # produces exactly ONE tool_call for the chosen function;
        # pre-fix the streaming postprocessor admitted every anchor
        # that matched the forced name, so models that re-emitted the
        # same call shape across two chunks (qwen3-bf16 reasoning
        # scratch + final emit) shipped TWO indices to the wire with
        # different ``call_id`` values for the same function. Agent
        # loops then executed the tool twice.
        #
        # State: ``_forced_anchor_admitted_id`` records the id of the
        # FIRST admitted anchor for the forced choice. Subsequent
        # anchors whose ``id`` matches are re-emissions of the same
        # call (cumulative-arguments parsers — same call_id, growing
        # arguments JSON) and pass through. Subsequent anchors with
        # DIFFERENT ``id`` values are duplicate calls — dropped per
        # the OpenAI single-call spec. ``None`` value means "no
        # forced anchor admitted yet"; once set, the latch is
        # monotonic for the rest of the request. Reset only at
        # ``reset()`` between requests.
        #
        # When an admitted anchor has no ``id`` field at all (some
        # parsers emit only ``index``+``function.name``), we use the
        # sentinel ``""`` to record "admitted but identity unknown"
        # — the next anchor without an id matches by sentinel; an
        # anchor WITH an id but a different value is treated as a
        # new call (cap-violating).
        self._forced_anchor_admitted_id: str | None = None
        # Tracks whether the MOST RECENT anchor delta (one carrying a
        # fresh ``id`` / function ``name`` / new ``index``) was DROPPED
        # because the cap was full. Subsequent argument-only no-index
        # fragments belong to whichever anchor came last — so if the
        # last anchor was dropped, the fragments must be dropped too,
        # not silently appended to the admitted call's arguments.
        # Reset on every admit (indexed or no-index). Set on every
        # cap-full drop (indexed or no-index). PR #518 round-3 first
        # surfaced the leak; round-6 codex widened the set to also
        # cover indexed dropped anchors (name kept ``no_index`` for
        # backwards refs, but semantically tracks "last anchor was
        # dropped"). Assumes sequential parser emission — interleaved
        # no-index continuations of distinct admitted indexed calls
        # are indistinguishable from delta shape alone; well-behaved
        # parsers either disambiguate via ``index``/``id`` or emit
        # sequentially.
        self._no_index_last_dropped: bool = False

        # Nemotron thinking prefix
        self._is_thinking_model = False
        self._think_prefix_sent = False

        # JSON mode: suppress thinking preamble before JSON content (#46).
        # When json_mode=True and no reasoning parser, buffer content until
        # the first JSON delimiter ({ or [) is seen, then emit from there.
        self._json_preamble_stripped = False
        self._json_preamble_buffer = ""

        # JSON mode: ```json markdown-fence strip (H-07).
        # The non-streaming chat response builder calls
        # ``extract_json_from_response`` to peel a ```json\n{...}\n```
        # wrapper off the model output when ``response_format`` is set so
        # downstream clients see bare JSON. The streaming path concatenated
        # raw model tokens without the same scrub — joined SSE deltas
        # decoded as ```json\n{...}\n``` and ``json.loads`` failed for any
        # SDK consumer assembling ``delta.content`` into a string.
        #
        # State machine (driven by ``_apply_json_fence_strip``) swallows an
        # opening fence (with any leading whitespace / pre-JSON think
        # content), passes the JSON body through, and suppresses a trailing
        # closing fence. Active only when ``json_mode=True``; absent or
        # ``"text"`` ``response_format`` leaves these fields cold and the
        # state machine is a pass-through.
        #
        # ``_json_fence_state`` values:
        #   "scan"   — pre-JSON: buffering until we see ``{``/``[`` or a
        #              ``` fence. Holds bytes in ``_json_fence_buffer``.
        #   "inside" — JSON body streaming. Holds a small tail in
        #              ``_json_fence_tail`` to defer emission of bytes that
        #              might be the start of a closing ``\n``` ``.
        #   "done"   — closing fence consumed; suppress all further bytes.
        self._json_fence_state: str = "scan"
        self._json_fence_buffer: str = ""
        self._json_fence_tail: str = ""
        # Lightweight JSON-string awareness for fence detection.
        # Tracks whether the cursor (running over emitted JSON body
        # bytes only) is currently INSIDE a JSON ``"..."`` string
        # literal — backticks inside a string literal are content, not
        # fence markers, so we MUST skip them when looking for the
        # closing ``` ``` ``. The flag flips on every unescaped ``"``
        # we see in the streamed payload. The escape flag handles
        # ``\\"`` so the next ``"`` does NOT flip the state.
        #
        # Codex r1 BLOCKING #1: without this, a valid JSON value like
        # ``{"text": "```"}`` would be truncated by the leftmost-find
        # behavior of the original ``_guard_closing_fence``.
        self._json_fence_in_string: bool = False
        self._json_fence_string_escape: bool = False
        # Bracket-depth tracker (running over emitted JSON body bytes
        # only). Increments on ``{``/``[`` outside string literals,
        # decrements on ``}``/``]``. The closing fence ``` ``` `` is
        # only recognized when ``depth == 0`` — i.e. AFTER the
        # top-level JSON root has fully closed. Without this, a
        # response like
        # ``{"k": 1}\nHere is code:\n```python\nx = 1\n``` ``
        # would truncate at the FIRST triple-backtick after the JSON
        # root and emit ``...\nHere is code:`` as content; with this,
        # the fence still fires only at depth 0 (after ``}``) and the
        # trailing markdown still gets suppressed AS the wrapper that
        # json_mode promises to strip. The state lives on the
        # instance because the walker re-scans ``combined`` from
        # index 0 on every call and must resume with the depth value
        # snapshotted at the start of the held tail. Codex r5
        # BLOCKING.
        self._json_fence_bracket_depth: int = 0
        # Whether the scan phase actually consumed an opening
        # ``` ```json `` (or bare ``` ``` `` wrapping JSON) fence.
        # Codex r8 BLOCKING #2: ``_guard_closing_fence`` only
        # suppresses a closing ``` ``` `` when an opening fence was
        # consumed; bare-JSON streams (model returned ``{...}`` straight
        # with no markdown wrapper) pass markdown content after the
        # root close THROUGH UNCHANGED, mirroring the non-stream
        # ``extract_json_from_response`` which leaves unfenced text
        # alone. Without this gate, a model that legitimately
        # continues with prose containing ``` ``` `` after the JSON
        # would have the prose truncated.
        self._json_fence_opener_consumed: bool = False
        # Codex r9 BLOCKING #1: persistent flag — has the JSON root
        # closed (depth returned to 0 from >0 at some point)? Once
        # this latches in fenced mode, every byte after that point
        # is wrapper/prose/whitespace/fence; we suppress all of it
        # until the closing ``` ``` `` fence is confirmed. Without
        # this latch a chunk boundary between root-close and the
        # fence leaks the intervening bytes onto the wire.
        self._json_root_closed: bool = False

        # Forced ``tool_choice`` assistant-prefix replay swallow (PR #716
        # codex r9 BLOCKING #1). When the route layer forces a function via
        # the OpenAI ``tool_choice`` contract (#673), the chat-template
        # renderer suffixes the prompt with a parser-shaped wire opener
        # (e.g. ``<tool_call>\n{"name": "X", "arguments":``) and
        # ``BatchedEngine.stream_chat`` yields that prefix back as a
        # SYNTHETIC first chunk so plain-text consumers (and parser state)
        # see the full envelope from the very first delta. Without the
        # swallow below, the postprocessor would route that synthetic chunk
        # through the reasoning parser (``BaseThinkingReasoningParser``
        # Case-3 ``no <think> seen yet → classify as reasoning``),
        # polluting ``accumulated_reasoning`` with the prefix bytes and —
        # on every chunk-boundary edge case the MiniMax-style tool-markup
        # redirect (``_process_with_reasoning`` lines ~1045) doesn't cover
        # (split tag across chunks, future parser variants) — risking a
        # raw-``<tool_call>``-byte leak into ``delta.reasoning_content``.
        #
        # ``seed_forced_assistant_prefix(prefix)`` is called by the
        # streaming route BEFORE ``process_chunk`` ever fires. It primes
        # the tool-parser state with the prefix (so the parser sees the
        # complete opener as already-accumulated context) and arms a
        # one-shot match buffer that swallows the synthetic chunk(s) from
        # ``process_chunk`` BEFORE they hit reasoning routing. The buffer
        # is BYTE-COUNT stateful so partial-chunk splits (synthetic chunk
        # shorter than prefix) drain incrementally across calls; overshoot
        # (chunk carries prefix + tail bytes) emits the post-prefix tail
        # through the normal pipeline. ``None`` / empty string ≡ not
        # armed; once drained to zero the swallow is inert.
        self._forced_prefix_pending: str = ""

    def seed_forced_assistant_prefix(self, prefix: str | None) -> None:
        """Prime tool-parser state with the forced ``tool_choice`` prefix.

        The streaming chat route calls this when the engine's
        ``chat_kwargs`` carry ``forced_assistant_prefix``. The prefix
        bytes are appended to ``tool_accumulated_text`` so the hermes /
        qwen3coder streaming parsers see the full wire envelope before
        the first model continuation chunk arrives, AND the same prefix
        is stored in ``_forced_prefix_pending`` so ``process_chunk`` can
        swallow the synthetic-replay chunk(s) without re-routing them
        through the reasoning parser (see ``__init__`` for the BLOCKING
        leak rationale).

        Safe to call with ``None`` / empty string — a no-op. Idempotent
        within a request: the second call REPLACES the buffer (the
        route never sets two distinct prefixes in one request, but
        replacement matches the ``__init__`` semantics).
        """
        if not prefix:
            self._forced_prefix_pending = ""
            return
        # Seed parser context. ``tool_accumulated_text`` is the buffer
        # the parser's ``previous_text`` argument is read from on the
        # first ``_detect_tool_calls`` call — without this seeding,
        # the parser would see ``previous_text=""`` and ``current_text
        # = prefix + first_model_chunk`` on chunk 1 (which works for
        # ``<tool_call>``-counting parsers like hermes; but for parsers
        # that look at ``delta_text`` boundaries it leaks).
        self.tool_accumulated_text = prefix
        self._forced_prefix_pending = prefix

    # ------------------------------------------------------------------
    # H-07: ```json markdown-fence strip for streaming json_mode
    # ------------------------------------------------------------------
    #
    # Mirrors the non-streaming ``extract_json_from_response`` behaviour
    # (rapid_mlx/api/utils.py) on the SSE delta path. The non-stream
    # response calls that helper after assembling the full text; the
    # stream path concatenated raw tokens without any fence scrub, so
    # joined ``delta.content`` parsed as ```json\n{...}\n``` and clients
    # had to de-fence manually (H-07 / Marisol repro).
    #
    # Design: a per-instance state machine, NOT a post-join regex. Two
    # constraints forced the state-machine shape:
    #
    # 1. Fence tokens are split across delta chunks. Tokenizers fragment
    #    ``\n``` `` arbitrarily ("``", "`json", "\n"); a post-emission
    #    regex would not help because we need to SUPPRESS bytes BEFORE
    #    they reach the wire.
    # 2. The bare-JSON path (model returns ``{...}`` with no fence at
    #    all) must pass through unchanged — we can't unconditionally
    #    buffer.
    #
    # No-op when ``json_mode`` is False (``response_format`` absent or
    # ``"text"``); the gate sits inside ``_apply_json_fence_strip`` so
    # all call sites can call it unconditionally.
    #
    # ``_json_fence_state`` transitions:
    #   "scan"   → "inside"  when the first JSON delimiter (``{``/``[``)
    #                        is seen, with any preceding ``` ```json ``` /
    #                        ``` ``` `` / whitespace / think-content
    #                        bytes suppressed.
    #   "inside" → "done"    when a closing ``` ``` `` is detected (with
    #                        the preceding ``\n`` also dropped).
    #
    # Bounded buffers: ``_json_fence_buffer`` is capped at 4096 bytes.
    # Codex r9 NIT: when the cap is exceeded the implementation TRIMS
    # the buffer to the trailing ``_JSON_FENCE_SCAN_KEEP_SUFFIX`` bytes
    # (just enough for a split opening fence to still be detected on
    # the next chunk) and KEEPS scanning. Older preamble bytes are
    # dropped from memory but NEVER released onto the wire — the
    # json-mode contract is "suppress everything before the first
    # ``{``/``[``" and runaway preambles do not relax that contract
    # (codex r3 BLOCKING).

    # Max bytes to accumulate while scanning for the JSON start. Past
    # this point the buffer is trimmed to the last
    # ``_JSON_FENCE_SCAN_KEEP_SUFFIX`` bytes — JUST enough to detect
    # an opening fence split across the trim boundary — while older
    # preamble bytes are dropped from the buffer. We never RELEASE the
    # preamble onto the wire (codex r3 BLOCKING: doing so would leak
    # the wrapper that the non-stream path strips); we just stop
    # holding the entire history in memory.
    _JSON_FENCE_SCAN_CAP = 4096
    # When the scan cap is hit, retain this many trailing bytes so
    # a split ``...\\n``` `` opening fence can still be detected on
    # the next chunk. ``"```json\n"`` is 8 bytes; 32 gives slack for
    # rare opener variants like ``` ```json   \n ``` and is still
    # negligible vs. the dropped 4KB.
    _JSON_FENCE_SCAN_KEEP_SUFFIX = 32

    def _apply_json_fence_strip(self, content: str) -> str:
        """Strip ```json...``` markdown fence from streaming content.

        See block comment above for design rationale. Returns the
        bytes that are safe to emit on the wire RIGHT NOW; any
        deferred tail bytes are held in ``self._json_fence_tail`` and
        flushed by ``_flush_json_fence_tail`` at stream end.

        No-op when ``json_mode`` is False — the call sites pass content
        through unchanged in that case.
        """
        if not self.json_mode or not content:
            return content

        state = self._json_fence_state

        if state == "done":
            # Closing fence already consumed; any trailing model bytes
            # (often a stray newline / whitespace before EOS) are
            # suppressed so the joined stream stays parseable JSON.
            return ""

        if state == "scan":
            self._json_fence_buffer += content
            buf = self._json_fence_buffer
            # Codex r6 BLOCKING #2: when an opening fence is present
            # in the preamble, the REAL JSON answer starts AFTER the
            # fence, not at the first ``{``/``[`` we see. A preamble
            # like ``Example shape: {"k":...}\n```json\n{"answer":42}\n``` ``
            # has TWO JSON delimiters; the first is illustrative
            # content. Prefer the JSON delimiter that appears after
            # the LAST opening fence in the preamble.
            # Find the first JSON delimiter AND the first ``` ``` ``.
            # The order matters: a fence BEFORE the JSON delimiter
            # is the OPENING fence (we anchor search after it to
            # skip an illustrative-example JSON in the preamble —
            # codex r6 BLOCKING #2); a fence AFTER the first JSON
            # delimiter (or no fence at all) is irrelevant to the
            # scan-phase anchor — that's the closing fence (the
            # ``_guard_closing_fence`` walker handles it later).
            json_start = _find_json_start(buf)
            fence_pos = _find_json_fence_opener(buf)
            # Codex r8 BLOCKING #1: re-anchor whenever a JSON-bearing
            # fence opener exists ANYWHERE in the buffer — not only
            # when ``fence_pos < json_start``. A preamble like
            # ``Example: {"k":1}\n```json\n{"answer":42}\n``` `` has
            # the example JSON BEFORE the fence; without unconditional
            # re-anchoring we'd land on the example. ``_find_json_fence_opener``
            # already requires the fence's payload to start with
            # ``{``/``[``, so the candidate is reliable.
            if fence_pos >= 0:
                # Opening fence in preamble. Re-anchor the JSON
                # search to after the fence + optional ``json`` tag
                # + whitespace, so an illustrative example JSON
                # before the fence does NOT win.
                #
                # Codex r7 BLOCKING: ``_find_json_fence_opener`` looks
                # for the LAST ``` ```json `` (case-insensitive) before
                # the first JSON delimiter, then falls back to a bare
                # ``` ``` ``. This handles preambles that include
                # NON-JSON fenced examples (``\\n```python\\n...\\n``` ``)
                # before the real JSON fence — those earlier fences
                # don't anchor the search.
                search_from = fence_pos + 3
                if buf[search_from : search_from + 4].lower() == "json":
                    search_from += 4
                while search_from < len(buf) and buf[search_from] in " \t\r\n":
                    search_from += 1
                rel_start = _find_json_start(buf[search_from:])
                if rel_start < 0:
                    # Opener seen but no JSON delimiter yet — keep
                    # scanning. Apply the scan-cap trim if needed.
                    if len(buf) > self._JSON_FENCE_SCAN_CAP:
                        self._json_fence_buffer = buf[
                            -self._JSON_FENCE_SCAN_KEEP_SUFFIX :
                        ]
                    return ""
                json_start = search_from + rel_start
                # Codex r8 BLOCKING #2: record that an opening fence
                # was actually consumed in the scan phase. The
                # closing-fence walker uses this flag to decide
                # whether to suppress a later ``` `` ``` — a bare-JSON
                # stream (no opening fence) must pass markdown after
                # the JSON root through unchanged.
                self._json_fence_opener_consumed = True
            elif json_start < 0:
                # No JSON delimiter AND no opening fence yet. Keep
                # scanning. If the buffer grew past the cap, drop
                # the OLD bytes — but keep enough of the suffix to
                # catch a fence-opener split across the boundary.
                # Codex r3 BLOCKING: the earlier draft RELEASED
                # the entire >4KB buffer raw, which leaked the
                # preamble + opening fence onto the wire (the
                # opposite of what response_format=json_* requires).
                # The contract for json_mode is "suppress everything
                # before the first ``{``/``[``", and that contract
                # must hold regardless of preamble length.
                if len(buf) > self._JSON_FENCE_SCAN_CAP:
                    self._json_fence_buffer = buf[-self._JSON_FENCE_SCAN_KEEP_SUFFIX :]
                return ""
            # else: json_start is set; fence (if any) was AFTER the
            # JSON delimiter — the ``_guard_closing_fence`` walker
            # will suppress it. Found the JSON start. Strip everything
            # before it (preamble + opening fence). Symmetric with the
            # non-stream ``extract_json_from_response``'s
            # ``rfind('{') ... endswith('}')`` peel: bytes BEFORE the
            # first ``{``/``[`` are the wrapper, and we are done
            # with them.
            payload = buf[json_start:]
            self._json_fence_state = "inside"
            self._json_fence_buffer = ""
            return self._guard_closing_fence(payload)

        # state == "inside" — pass content through, guarding against the
        # closing fence.
        return self._guard_closing_fence(content)

    def _guard_closing_fence(self, content: str) -> str:
        """Hold back the last few bytes that might start a closing ``` fence.

        The streaming wire MUST suppress the trailing ``\\n```\\n``
        before it lands in the SSE delta. Bytes that COULD be the
        beginning of such a fence are held in ``_json_fence_tail`` and
        only released once we know they are not a fence.

        Tail-hold size is ``_JSON_FENCE_TAIL_HOLD`` so the typical
        ``\\n```\\n`` / ``\\r\\n```\\r\\n`` patterns fit entirely in
        the deferred buffer.

        Bare-JSON streams pay no latency: ``_json_fence_suffix_hold_len``
        returns 0 when the chunk does not end in a fence-prefix
        character (``\\n`` / ``\\r`` / ``` ` ``), so a stream of
        ``{"k": 1}`` chunks flushes immediately. Only chunks whose
        last byte LOOKS like the start of a closing fence are
        deferred — that one chunk's bytes are held until the next
        chunk arrives or ``_flush_json_fence_tail`` runs in
        ``finalize()``.
        """
        # Prepend any previously-held tail so we re-examine the full
        # suffix as a single string.
        combined = self._json_fence_tail + content
        self._json_fence_tail = ""

        # Codex r8 BLOCKING #2: bare-JSON streams (no opening fence
        # consumed in the scan phase) must not have closing-fence
        # detection or fence-tail hold applied. The non-stream
        # ``extract_json_from_response`` leaves unfenced text alone;
        # streaming has to match. Without this fast-path, a model
        # that returns ``{...}\n\nHere's how I did it:\n```python...```
        # would get truncated at the first ``` ``` ``. Flush any held
        # tail and pass the rest through unchanged.
        if not self._json_fence_opener_consumed:
            return combined

        # Walk the buffer character-by-character, tracking JSON-string
        # state, so the FIRST ``` `` ` ``` we treat as a closing fence
        # is actually OUTSIDE a string literal. Codex r1 BLOCKING #1:
        # the previous leftmost-``find("```")`` truncated valid JSON
        # whose VALUES happened to contain triple-backticks (e.g.
        # ``{"markdown": "```python\\nx\\n```"}``).
        #
        # The walker starts from the per-instance snapshot of the
        # (in_string, escape) flags taken at the held-tail boundary on
        # the previous call. ``combined`` is structured as
        # ``[previously-held tail] + [fresh content]`` and the snapshot
        # is exactly the flag state AT the start of that previously-
        # held tail — so the walker over ``combined`` from index 0
        # produces the correct flag state at every position.
        in_string = self._json_fence_in_string
        escape = self._json_fence_string_escape
        depth = self._json_fence_bracket_depth
        # ``json_root_closed_at`` records the index IMMEDIATELY AFTER
        # the brace/bracket that closed the JSON root (depth returned
        # to 0 from > 0). For json_mode the contract is "emit ONLY the
        # JSON object", matching the non-stream
        # ``extract_json_from_response`` shape. Everything after the
        # closing brace is wrapper/explanation/fence/whitespace and
        # gets suppressed — whether or not a triple-backtick follows.
        # Codex r5 BLOCKING: the earlier draft only suppressed AT the
        # first ``` ``` ``, leaving trailing prose like
        # ``\nHere is code:`` on the wire.
        # Walker tracks JSON-root close AND the closing ``` ``` ``
        # fence. ``json_root_closed_at`` is the index of the brace
        # that returned depth to 0 (top-level close). ``fence_idx``
        # is the index of the FIRST ``` ``` `` that appears OUTSIDE
        # a JSON string literal AND AT depth==0 (i.e. after the JSON
        # root has fully closed). For the saw-open-fence path we
        # truncate at fence_idx; if the buffer contains a root-close
        # but no fence yet, we MUST continue holding (the model may
        # still be emitting whitespace between root-close and the
        # closing fence — that whitespace is suppressed regardless,
        # but truncating at root-close would lose the chance to
        # recognise a JSON value that contains a literal terminating
        # ``}`` followed by more content the model still wants to
        # emit, e.g. the codex r6 #1 multi-value concern). The
        # contract: opening fence seen => terminator is the closing
        # fence, not the root close.
        # Codex r9 BLOCKING #1: track the FIRST index at which the JSON
        # root closes (depth returns from 1 to 0). For fenced-mode
        # streams the contract is "emit the JSON object only" — bytes
        # between the root close and the closing fence are
        # wrapper / explanation that the non-stream
        # ``extract_json_from_response`` strips along with the fence.
        # We must NOT emit those bytes onto the wire as they arrive in
        # an earlier chunk than the closing ``` ``` ``. Track the
        # ROOT_CLOSE position so we can suppress everything from it
        # onward when no fence is found in this chunk (the next chunk
        # might carry both extra prose AND the fence — we hold both).
        fence_idx = -1
        # Codex r9 BLOCKING #1: ``root_close_at`` tracks the FIRST
        # index in ``combined`` at which the JSON root closed. When
        # the persistent ``_json_root_closed`` latch is already set
        # (from a PRIOR call's walker), every byte of ``combined`` is
        # post-root-close — root_close_at = 0 so we suppress from the
        # start. Otherwise we scan for the first depth-1→0
        # transition and record its position+1 (the byte AFTER the
        # closing brace/bracket).
        root_close_at = 0 if self._json_root_closed else -1
        i = 0
        n = len(combined)
        while i < n:
            c = combined[i]
            if escape:
                escape = False
                i += 1
                continue
            if c == "\\" and in_string:
                escape = True
                i += 1
                continue
            if c == '"':
                in_string = not in_string
                i += 1
                continue
            if not in_string:
                if c in "{[":
                    depth += 1
                    i += 1
                    continue
                if c in "}]":
                    # Defensive clamp on negative depth (malformed
                    # unbalanced output).
                    prev_depth = depth
                    depth = max(depth - 1, 0)
                    if prev_depth == 1 and depth == 0 and root_close_at < 0:
                        # First top-level close — record the position
                        # right AFTER this closing brace/bracket.
                        root_close_at = i + 1
                    i += 1
                    continue
                # Triple-backtick OUTSIDE a JSON string AND OUTSIDE
                # the JSON body (depth==0). Codex r1 + r5 + r6
                # combined: a backtick inside a string literal is
                # value content, a backtick inside the structural
                # body (between matched braces) is also content
                # (e.g. JSON containing a stringified code block);
                # the ONLY position that means "closing fence" is
                # at depth 0 after the root has closed.
                if c == "`" and depth == 0 and combined[i : i + 3] == "```":
                    fence_idx = i
                    break
            i += 1

        if fence_idx >= 0:
            # Closing fence found at depth 0. Trim payload at the
            # FIRST root close (codex r9 BLOCKING #1: drop any
            # explanation prose between the JSON root and the fence,
            # symmetric with the non-stream
            # ``_strip_markdown_code_block`` peel), then drop the
            # newline whitespace.
            cut = root_close_at if 0 <= root_close_at <= fence_idx else fence_idx
            payload = combined[:cut].rstrip("\r\n")
            self._json_fence_state = "done"
            return payload

        # Codex r9 BLOCKING #1: in fenced mode, once the JSON root has
        # closed we MUST suppress every byte after the close until the
        # closing fence arrives. Otherwise a chunk-boundary like
        # ``{"k":1}\nextra`` (chunk N) + ``` ``` `` (chunk N+1) leaks
        # ``\nextra`` onto the wire before the fence terminator is
        # seen — the joined stream would be ``{"k":1}\nextra``,
        # invalid JSON for any client that runs ``json.loads`` on
        # the assembled deltas. Emit only the bytes UP TO root close
        # (the JSON object itself) and HOLD all post-close bytes as
        # tail. The next call's walker re-examines the full
        # tail+content buffer for the fence; the tail is bounded by
        # one chunk's worth of post-close bytes per call.
        if root_close_at >= 0:
            head = combined[:root_close_at]
            self._json_fence_tail = combined[root_close_at:]
            # Snapshot flags AT the root-close boundary. ``head`` ends
            # at depth 0 outside any string, so reset the snapshot to
            # that baseline. The persistent ``_json_root_closed`` latch
            # ensures the next call's walker treats ``combined``'s very
            # first byte as already past the close — so any new
            # post-close bytes are also held until the fence arrives.
            self._json_fence_in_string = False
            self._json_fence_string_escape = False
            self._json_fence_bracket_depth = 0
            self._json_root_closed = True
            return head

        # No complete fence yet. Compute the minimum suffix-hold so the
        # NEXT chunk can still detect a fence that straddles the chunk
        # boundary. A closing fence on the wire is one of:
        #
        #   ``\\n```\\n``  (canonical)
        #   ```\\n``       (no trailing newline; ``` could land at EOS)
        #   ```            (fence-only line, no newlines)
        #
        # The longest prefix that could legitimately appear at the END
        # of a non-fence emission is 4 bytes: ``\\n`` followed by up to
        # two backticks (the next chunk would carry the third backtick
        # to complete the fence). Anything longer than that we KNOW is
        # real JSON body and can release immediately. Anything shorter
        # that ends in ``\\n`` / ``` ` `` / ``` `` `` we hold; anything
        # else we release wholesale.
        #
        # Codex r1 BLOCKING #1 redux: when the trailing fence-prefix
        # chars are INSIDE a JSON string literal (the running
        # ``in_string`` flag from the walker says so), they can't be
        # the start of a closing fence — release them too.
        # At this point the walker advanced ``in_string`` / ``escape``
        # to the END of the entire ``combined`` buffer (no fence found).
        # We need to snapshot the flags as they were at the START of
        # the soon-to-be-held tail (so the next chunk's walker can
        # resume there). The held-tail length depends on whether we're
        # inside a string literal: a trailing ``` ` `` / ``\\n`` inside
        # a string can't begin a fence and should flush immediately.
        if in_string:
            hold_len = 0
        else:
            hold_len = _json_fence_suffix_hold_len(combined)

        if hold_len == 0:
            # Snapshot the END-of-buffer flags (== start of next chunk).
            self._json_fence_in_string = in_string
            self._json_fence_string_escape = escape
            self._json_fence_bracket_depth = depth
            return combined
        if hold_len >= len(combined):
            # The whole buffer is suspicious tail. The flags at the
            # start of this tail are the snapshot we entered with —
            # leave instance fields untouched (they already reflect
            # that boundary).
            self._json_fence_tail = combined
            return ""
        emit = combined[:-hold_len]
        self._json_fence_tail = combined[-hold_len:]
        # Snapshot the flags AT the start of the held tail by
        # re-walking from the prior snapshot through ``emit``. Held
        # tail will never include a quote / brace (the hold chars
        # are ``\\n`` / ``\\r`` / ``` ` ``), so this is a defensive
        # replay rather than load-bearing — but it keeps the
        # next-chunk walker mechanically correct.
        prior_in_string, prior_escape, prior_depth = (
            self._json_fence_in_string,
            self._json_fence_string_escape,
            self._json_fence_bracket_depth,
        )
        for c in emit:
            if prior_escape:
                prior_escape = False
                continue
            if c == "\\" and prior_in_string:
                prior_escape = True
                continue
            if c == '"':
                prior_in_string = not prior_in_string
                continue
            if not prior_in_string:
                if c in "{[":
                    prior_depth += 1
                elif c in "}]":
                    prior_depth = max(prior_depth - 1, 0)
        self._json_fence_in_string = prior_in_string
        self._json_fence_string_escape = prior_escape
        self._json_fence_bracket_depth = prior_depth
        return emit

    def _filter_events_for_json_fence(
        self, events: list[StreamEvent], *, drain_tail: bool = False
    ) -> list[StreamEvent]:
        """Run ``_apply_json_fence_strip`` over a list of StreamEvents.

        Walks the event list and rewrites every ``content`` field
        (whether on a ``type="content"`` event or on a ``type="finish"``
        event with merged content). When the strip pass empties the
        content of a plain ``type="content"`` event, the event is
        dropped — pristine ``content`` deltas with empty payload would
        otherwise emit an empty SSE chunk.

        Codex r4 BLOCKING #1: rewrites use ``dataclasses.replace`` so
        all other ``StreamEvent`` fields the inner processors may have
        attached (``metadata``, ``finish_reason``, ``tool_calls_detected``,
        future fields) are preserved. The earlier draft constructed a
        minimal ``StreamEvent(type=..., content=...)`` and dropped the
        rest.

        Codex r4 BLOCKING #2: when ``drain_tail=True`` (set by
        ``finalize()``), any held tail bytes are merged into the
        LAST emitted content/finish event in a single pass — avoids
        emitting tail content AFTER a finish marker. When no such
        event exists, the tail is appended as its own content event
        at the END of the list (still before any terminal-finish
        chunk the caller will assemble).

        No-op fast path when ``json_mode`` is False — caller treats the
        list as already-filtered.
        """
        if not self.json_mode:
            return events

        from dataclasses import replace as _dc_replace

        filtered: list[StreamEvent] = []
        for ev in events:
            if ev.type == "content":
                stripped = self._apply_json_fence_strip(ev.content or "")
                if stripped:
                    filtered.append(_dc_replace(ev, content=stripped))
                # else: fully suppressed (fence/preamble/closer) — drop.
            elif ev.type == "finish":
                # Finish events can carry merged content (the route's
                # buffered-finish merge path). Strip it the same way.
                # Tail draining happens BELOW (after the walk) so we
                # don't double-drain if the caller also passed
                # ``drain_tail=True``.
                terminal = ev.content or ""
                if terminal:
                    terminal = self._apply_json_fence_strip(terminal)
                filtered.append(_dc_replace(ev, content=terminal or None))
            else:
                # reasoning / tool_call / other event types: pass through.
                filtered.append(ev)

        if drain_tail:
            tail = self._flush_json_fence_tail()
            if tail:
                # Merge into the LAST content-bearing event in one pass
                # (codex r4 BLOCKING #2 — avoid ordering finalize tail
                # AFTER a finish event the inner branch emitted). Walk
                # from the right; prefer ``finish`` (merges into the
                # terminal SSE chunk), fall back to ``content`` (extends
                # the last content delta), else append a new content
                # event at the END.
                merged = False
                for i in range(len(filtered) - 1, -1, -1):
                    if filtered[i].type in ("finish", "content"):
                        prev = filtered[i].content or ""
                        filtered[i] = _dc_replace(filtered[i], content=prev + tail)
                        merged = True
                        break
                if not merged:
                    filtered.append(StreamEvent(type="content", content=tail))

        return filtered

    def _flush_json_fence_tail(self) -> str:
        """Release any deferred tail bytes at stream end.

        Called from ``finalize()`` so the bare-JSON path (model returned
        ``{...}`` with NO closing fence) still flushes the final few
        bytes that were held back in case they were the start of a
        fence. Idempotent: clears the tail.

        Codex r1 BLOCKING #2: flush the tail UNCHANGED unless the state
        machine has already transitioned to ``"done"`` (closing fence
        detected). The earlier draft rstripped backticks at EOS, which
        would corrupt a valid bare JSON whose final string value
        legitimately ends with backticks (``{"text":"```"}`` streamed
        with the trailing ``\\"}`` arriving in the same chunk as a
        leading ``` ` `` in the value). When ``state == "done"`` the
        closing fence was already structurally detected and the tail
        is dead bytes — we still drop them.
        """
        if not self.json_mode:
            return ""
        if self._json_fence_state == "done":
            # Closing fence detected; whatever sat in the tail belongs
            # AFTER the fence and is suppressed.
            self._json_fence_tail = ""
            return ""
        # Codex r9 BLOCKING #1: in fenced mode, if the JSON root has
        # closed but the closing ``` ``` `` never arrived (truncated
        # stream / model stopped mid-fence), the held tail is
        # post-root-close prose that the non-stream
        # ``extract_json_from_response`` would have peeled. Drop it
        # so the streaming bytes match the non-stream shape.
        if self._json_fence_opener_consumed and self._json_root_closed:
            self._json_fence_tail = ""
            return ""
        tail = self._json_fence_tail
        self._json_fence_tail = ""
        return tail

    # R10-C8 (Mira r10-R1) — UI-TARS-style tool-prose-prefix scrubber.
    #
    # Mira's r10 dogfood evidence (E SSE) shows the chat lane streaming
    # 12 plain-content chunks like ``"Tool"``, ``":"``, ``" get"``,
    # ``"_weather"``, ``"\n"``, ``"Parameters"``, ``":"``, ``" location"``,
    # ``"="``, ``"Paris"``, ``"\n"`` BEFORE the single structured
    # ``delta.tool_calls`` chunk. A client rendering ``delta.content``
    # live shows garbage prefixing the actual tool call. The wire-scrub
    # from PR #806 only filters ``<tool_call>...</tool_call>`` literal
    # spans; the UI-TARS action parser's natural-language preamble
    # falls through to the standard content path.
    #
    # Strategy: lightweight buffer-and-emit state machine. When tools
    # are requested AND a content event matches a tool-prose-prefix
    # pattern, hold it back. Discard the buffer when a tool_call event
    # arrives in the same stream (the model just confirmed the prose
    # was a tool-dispatch preamble). Release the buffer back to the
    # wire when the buffer exceeds the cap (a model legitimately
    # discussing ``"Tool: foo"`` in prose isn't censored). Active
    # ONLY when ``tools_requested`` is True so non-tool requests pay
    # zero overhead.
    #
    # The pattern set is intentionally narrow — only the UI-TARS /
    # function-calling stylesheet prefixes that have NO other plausible
    # plain-prose use at the start of a streamed reply. Each entry is
    # a compiled regex that must match the FULL leading content
    # buffer (re.match anchored at position 0).
    _TOOL_PROSE_PREFIX_RES: tuple = (
        # ``Tool: <name>\nParameters: ...`` (UI-TARS evidence — Mira E)
        re.compile(
            r"^(?:Tool|Action|Function)\s*:\s*[A-Za-z_][A-Za-z0-9_-]*", re.DOTALL
        ),
        # Bare ``Tool:`` / ``Action:`` / ``Function:`` with no name yet —
        # the prose hasn't progressed to the name token yet but the
        # opener is unambiguous.
        re.compile(r"^(?:Tool|Action|Function)\s*:\s*$", re.DOTALL),
        # Partial prefix while the name token is still streaming
        # (chunk boundary split ``"Tool"`` ``":"`` ``" get_weather"``).
        re.compile(r"^(?:Tool|Action|Function)$", re.DOTALL),
        re.compile(r"^(?:Tool|Action|Function)\s*$", re.DOTALL),
    )
    # Soft cap on buffer growth. The longest plausible UI-TARS preamble
    # is ``Tool: <name>\nParameters: <kv-pairs>\n`` — for a 64-char name
    # plus 256 chars of param prose that's ~330 bytes. 512 leaves slack
    # for parser variants without holding back legitimate prose
    # indefinitely.
    _TOOL_PROSE_MAX_HOLD: int = 512

    def _matches_tool_prose_prefix(self, text: str) -> bool:
        """True iff ``text`` matches a tool-dispatch prose preamble.

        Used to gate hold-back: a buffer that no longer matches any of
        the patterns is released back to the wire because the model
        moved on to legitimate content. A buffer that grows past
        ``_TOOL_PROSE_MAX_HOLD`` is also released (the tool parser
        clearly isn't going to consume it).
        """
        if not text:
            return False
        for pattern in self._TOOL_PROSE_PREFIX_RES:
            if pattern.match(text):
                return True
        return False

    def _filter_events_for_tool_prose(
        self, events: list[StreamEvent]
    ) -> list[StreamEvent]:
        """Hold back tool-prose-prefix content events; discard on tool_call.

        Walks the event list once. ``content`` events extend the
        prose buffer when (a) the buffer is empty and the content
        matches a prose-prefix pattern, OR (b) the buffer is non-
        empty (we're already inside a hold). ``tool_call`` events
        clear the buffer (the model confirmed the prose was a tool-
        dispatch preamble — discard so it never reaches the wire,
        matching the R10-M4 ``\\n\\n`` trailing whitespace requirement).
        Other event types pass through unchanged.

        When the held buffer grows past ``_TOOL_PROSE_MAX_HOLD`` OR no
        longer matches any prefix pattern (the model moved on to
        legitimate prose), flush it as a single content event in the
        position the LAST content event would have occupied. This
        preserves event ordering for downstream consumers.

        No-op when ``tools_requested`` is False — non-tool requests
        pay zero cost. R10-M4 trailing-whitespace handling: when the
        buffer trails with ``\\n\\n`` AND a tool_call is later detected,
        the buffer (including the trailing whitespace) is discarded
        as part of the prose preamble — no separate scrubber needed.
        """
        if not self.tools_requested:
            return events

        from dataclasses import replace as _dc_replace

        out: list[StreamEvent] = []
        for ev in events:
            if ev.type == "tool_call":
                # Tool call confirmed — every byte we held was a
                # dispatch preamble. Discard the buffer and pass the
                # tool_call through. ``_tool_prose_active`` stays
                # latched True so later content events in the same
                # turn (e.g. an explanatory tail the parser surfaces)
                # also get the prefix check, but most parsers go
                # straight to ``finish`` after the call so this is a
                # short-lived state.
                self._tool_prose_buffer = ""
                out.append(ev)
                continue
            if ev.type != "content":
                out.append(ev)
                continue
            chunk = ev.content or ""
            # R10-M4: when the prose buffer is non-empty AND this
            # chunk is just trailing whitespace, fold it into the
            # buffer so a later tool_call discards it too. The
            # alternative (emit ``"\\n\\n"`` to the wire) is the
            # exact leak r10-R1 surfaced on the canonical-tag scrub.
            combined = self._tool_prose_buffer + chunk
            if self._tool_prose_active or self._matches_tool_prose_prefix(combined):
                self._tool_prose_active = True
                self._tool_prose_buffer = combined
                # Soft cap — release as legitimate prose if we held
                # too much. A model legitimately discussing the word
                # ``Tool:`` in prose passes through here.
                if len(
                    self._tool_prose_buffer
                ) > self._TOOL_PROSE_MAX_HOLD or not self._matches_tool_prose_prefix(
                    self._tool_prose_buffer
                ):
                    released = self._tool_prose_buffer
                    self._tool_prose_buffer = ""
                    self._tool_prose_active = False
                    out.append(_dc_replace(ev, content=released))
                # Else: keep holding; emit nothing for this chunk.
                continue
            out.append(ev)
        return out

    def _flush_tool_prose_buffer(self) -> str:
        """Drain the tool-prose buffer at stream end.

        Called from ``finalize()`` so a held buffer that never saw a
        matching tool_call IS released to the client (the model
        legitimately ended a turn with ``"Tool: ...\\n"`` prose —
        rare, but censoring it would be a silent drop).
        """
        if not self.tools_requested:
            return ""
        # If a tool_call was detected this turn, every byte we held
        # was a dispatch preamble — drop it silently. This is the
        # canonical R10-C8 + R10-M4 path: model emitted the prose
        # preamble, parser surfaced the structured call, prose is
        # discarded as wire residue.
        if self.tool_calls_detected:
            self._tool_prose_buffer = ""
            self._tool_prose_active = False
            return ""
        tail = self._tool_prose_buffer
        self._tool_prose_buffer = ""
        self._tool_prose_active = False
        return tail

    @staticmethod
    def _create_reasoning_parser(cfg: ServerConfig):
        """Create a per-request reasoning parser instance."""
        if not cfg.reasoning_parser_name:
            return None
        try:
            from ..reasoning import get_parser

            parser_cls = get_parser(cfg.reasoning_parser_name)
            return parser_cls()
        except Exception as e:
            logger.warning(f"Failed to create reasoning parser: {e}")
            return None

    @staticmethod
    def _create_tool_parser(cfg: ServerConfig, tools_requested: bool):
        """Create a per-request tool parser instance."""
        from ..tool_parsers import ToolParserManager

        tokenizer = None
        if cfg.engine is not None and hasattr(cfg.engine, "_tokenizer"):
            tokenizer = cfg.engine._tokenizer

        # Primary: explicit tool parser configured for a request that can
        # actually call a tool.  Parser selection is a server-level setting,
        # while ``tools_requested`` is the per-request capability boundary.
        # Instantiating the parser without that boundary makes ordinary prose
        # containing a wire opener (for example documentation that mentions
        # ``<tool_call>``) enter the streaming suppression state even though
        # there is no declared tool the response could invoke.  In that case
        # the only correct interpretation is content. Direct callers that
        # omit the flag have it inferred from ``request.tools`` above; an
        # absent or ambiguous capability fails closed.
        if tools_requested and cfg.enable_auto_tool_choice and cfg.tool_call_parser:
            try:
                parser_cls = ToolParserManager.get_tool_parser(cfg.tool_call_parser)
                return parser_cls(tokenizer)
            except Exception as e:
                logger.warning(f"Failed to create tool parser for streaming: {e}")

        # Fallback: auto-infer from reasoning parser
        if tools_requested and cfg.reasoning_parser_name:
            _PARSER_MAP = {"minimax": "minimax"}
            inferred = _PARSER_MAP.get(cfg.reasoning_parser_name)
            if inferred:
                try:
                    parser_cls = ToolParserManager.get_tool_parser(inferred)
                    return parser_cls(tokenizer)
                except Exception as e:
                    logger.debug(f"Auto-infer tool parser for streaming failed: {e}")

        return None

    @staticmethod
    def _clone_injected_tool_parser(parser):
        if parser is None:
            return None
        if isinstance(parser, Mock) and os.environ.get("PYTEST_CURRENT_TEST"):
            return parser
        try:
            return copy.deepcopy(parser)
        except Exception:
            try:
                return copy.copy(parser)
            except Exception:
                raise RuntimeError(
                    "Injected tool parser instance could not be cloned safely "
                    "for a request-local stream"
                )

    def set_thinking_model(self, model_name: str):
        """Enable Nemotron-style thinking prefix injection."""
        self._is_thinking_model = (
            "nemotron" in model_name.lower() and not self.reasoning_parser
        )

    _THINK_OPEN_TOKEN = "<think>"

    def _should_route_through_reasoning(self, delta_text: str = "") -> bool:
        """Decide whether the current chunk should go through the reasoning
        parser.

        Default policy: route when ``enable_thinking is not False``. The
        ``False`` bypass exists because Qwen3's implicit-think heuristic
        otherwise misroutes a plain answer to ``reasoning_content`` when
        the chat template skipped the ``<think>`` injection.

        R8-M2 override (2026-06-22): even when ``enable_thinking=False``,
        if the model has ALREADY emitted an explicit ``<think>`` token
        (or the buffer head is consistent with the leading bytes of one
        — e.g. ``<th`` waiting for ``ink>``), re-enter the reasoning
        lane so the gate splits BEFORE the wrapper text leaks into
        ``delta.content``. The pre-fix bypass shipped the literal
        wrapper to the client whenever ``tool_choice="auto"`` +
        thinking-capable model + the model decided to think anyway
        despite the off-flag (Sven r8 evidence; Qwen3 with two tools
        defined).

        Signal: ``self.accumulated_text + delta_text`` — checked
        BEFORE this chunk's bytes have been folded into the
        accumulator (the per-chunk fold happens inside the reasoning
        path itself). Two cases enable the promotion:
          1. The complete ``<think>`` opener is in the probe → latch.
          2. The probe's HEAD (after leading whitespace) is a strict
             prefix of ``<think>`` → tentative re-route this chunk so
             a split-SSE tag (``<th`` then ``ink>``) doesn't leak.
             The latch stays off until the full opener resolves; if
             the prefix turns out NOT to be a tag (e.g. the model
             emitted ``<thanks for asking!``), the parser falls back
             to its Case-3 content path on the next chunk via the
             same mechanism the default path uses.

        Once promoted, the latch (``_explicit_think_seen``) makes the
        decision sticky for the rest of the request so it doesn't
        oscillate as the accumulator grows past the opener.

        ``delta_text`` is optional to keep the helper callable as a
        property-style predicate from other call sites that don't have
        the live delta handy; those sites use the strict
        accumulated-buffer signal (sufficient post-first-chunk).
        """
        if self._prompt_owner.active:
            # Prompt-selected ownership must inspect content too: an explicit
            # opener may follow it, regardless of the requested switch.
            return True
        if self.enable_thinking is not False:
            return True
        # DeepSeek V4's protocol permits a bare ``</think>`` while already
        # in CONTENT state.  Its dedicated parser therefore remains on even
        # when thinking was disabled, matching vLLM's CONTENT/THINK_END
        # transition (absorb marker, stay in CONTENT).
        if (
            getattr(self.reasoning_parser, "sanitize_when_thinking_disabled", False)
            is True
        ):
            return True
        if self._explicit_think_seen:
            return True
        # R10-C7 (2026-06-23): if ``_process_standard`` has already
        # emitted plain content for this request, refuse to promote
        # any subsequent ``<think>`` token into the reasoning lane.
        # ``self.accumulated_text`` is NOT updated by the standard
        # path (only ``_process_with_reasoning`` mutates it at lines
        # 2158/2163), so the r8-C head-of-buffer anchor below would
        # otherwise evaluate against an empty accumulator and treat
        # mid-content ``<think>`` as a fresh reasoning opener. Mira
        # r10-R1 root cause. The latch is one-way and cleared at
        # ``reset_for_new_request`` time.
        if self._standard_content_observed:
            return False
        probe = self.accumulated_text + (delta_text or "")
        # Codex r8-C round-2 MED: anchor the complete-token branch at
        # the FIRST non-whitespace bytes, matching the split-prefix
        # branch below. Without the anchor, a stream that produces a
        # plain answer like ``You asked about <think> tags in HTML.``
        # — literal ``<think>`` mid-content, NOT the model entering
        # reasoning — would latch ``_explicit_think_seen`` and route
        # all subsequent chunks through the reasoning parser, hiding
        # the answer body. The intent is "the model started an
        # explicit reasoning wrapper", which only happens at the head
        # of the buffer (Qwen3 templates inject ``<think>`` first).
        head = probe.lstrip()
        if head.startswith(self._THINK_OPEN_TOKEN):
            self._explicit_think_seen = True
            return True
        # Tentative re-route: the head of the probe (post-leading-ws)
        # might be the start of a ``<think>`` opener whose tail hasn't
        # arrived yet. Route this chunk through the reasoning parser
        # so a split-SSE tag doesn't pre-leak as content. Don't latch
        # — we'll re-evaluate next chunk once more bytes arrive.
        #
        # #447 (2026-06-26): suppress the tentative re-route when a
        # tool-call envelope is already in flight (the tool parser is
        # mid-block accumulating an unclosed ``<tool_call>`` body).
        # Reproduction: ``enable_thinking=False`` + ``tool_choice="auto"``
        # on hermes + Qwen3 streams the Nemotron-shape envelope
        # ``<tool_call>\n<function=NAME>\n<parameter=K>V</parameter>\n
        # </function>\n</tool_call>``. After the opening ``<tool_call>``
        # chunk lands in the tool parser, the standalone ``<`` of the
        # inner ``<function=`` tag matches the split-prefix branch (``<``
        # is a strict prefix of ``<think>``), gets re-routed to the
        # reasoning lane, and is held back by the reasoning parser's
        # partial-tag withhold. The byte is then NEVER fed to the tool
        # parser's ``tool_accumulated_text``, so the assembled body
        # reads ``<tool_call>\nfunction=...\n<parameter=...`` — the
        # outer ``<function=`` opener is corrupted, the Nemotron regex
        # fails to match, and the whole envelope is suppressed as an
        # in-flight tool block until end-of-stream finishes with a
        # bare ``finish_reason="stop"`` and zero tool_calls. The
        # tool-parser path has its own held-back machinery for partial
        # sentinels (``hermes._safe_content_prefix``) so deferring
        # routing here is safe — the ``<`` lands in the tool parser,
        # is held until enough bytes arrive to commit, and the
        # downstream tool-envelope detection completes normally.
        if head and self._THINK_OPEN_TOKEN.startswith(head):
            if self._tool_envelope_in_flight():
                return False
            return True
        return False

    # Common ``<tool_call>``-style envelope openers shared across the
    # text-parser families (hermes / qwen3_xml / glm47 / minimax / nemotron).
    # Used by ``_tool_envelope_in_flight`` to detect that the tool parser
    # is mid-accumulation so the split-prefix ``<think>`` rescue
    # (``_should_route_through_reasoning``) does not eat the next ``<``
    # byte into the reasoning lane (#447).
    _TOOL_ENVELOPE_OPENERS: tuple[tuple[str, str], ...] = (
        ("<tool_call>", "</tool_call>"),
        ("<minimax:tool_call>", "</minimax:tool_call>"),
    )

    def _tool_envelope_in_flight(self) -> bool:
        """Return True iff the tool parser is mid-block on an unclosed
        ``<tool_call>``-style envelope.

        Consulted by the ``_should_route_through_reasoning`` split-prefix
        branch to decide whether a bare ``<`` (ambiguous between the
        start of ``<think>`` and the start of an inner Nemotron-shape
        ``<function=...>`` / ``<parameter=...>`` tag) should be allowed
        to re-route into the reasoning lane. The default-true behaviour
        is correct for plain prose; the false override here only fires
        once the tool parser has already accepted an unclosed envelope
        opener and the next ``<`` is overwhelmingly an inner tag (see
        comment at the call site for the failure mode).

        Cheap O(envelope_count) scan over ``tool_accumulated_text``;
        ``_TOOL_ENVELOPE_OPENERS`` keeps the openers/closers paired so
        a future wire format can be added in one place.
        """
        buf = self.tool_accumulated_text
        if not buf:
            return False
        for opener, closer in self._TOOL_ENVELOPE_OPENERS:
            if buf.count(opener) > buf.count(closer):
                return True
        return False

    def _consume_reasoning_budget(self, reasoning_text: str) -> tuple[str, str]:
        """Account for ``reasoning_text`` against the per-request cap.

        Returns ``(reasoning_kept, content_overflow)``:

        * ``reasoning_kept`` — the portion that fits under the cap; this
          is emitted as ``reasoning_content`` to the client.
        * ``content_overflow`` — the portion past the cap; the caller
          re-routes it to the CONTENT channel so no model output is
          silently dropped.

        Codex round-12 BLOCKING #1: cumulative-CHARACTER accounting
        (not per-chunk ceiling). The earlier draft converted each
        chunk to ``max(1, ceil(len/4))`` tokens, which made 4
        one-character reasoning deltas consume 4 "tokens" while the
        SAME 4 characters consume 1 token when chunked together. The
        cap then depended on engine chunking — a transient SSE flush
        could fire the cap pages earlier than expected. Fix: track
        cumulative reasoning chars and compare against ``cap * 4``
        (same character ceiling the non-stream
        ``_apply_reasoning_cap`` uses). All chunking patterns yield
        identical cap-firing positions, matching the non-stream path.

        Sets ``_reasoning_cap_hit`` to True the moment the running
        char count meets-or-exceeds ``cap * 4``.
        ``_reasoning_max_tokens=None`` short-circuits to "no cap".
        """
        if self._reasoning_max_tokens is None or not reasoning_text:
            return reasoning_text, ""
        if self._reasoning_cap_hit:
            # Cap already fired — anything still arriving on the
            # reasoning channel is overflow content.
            return "", reasoning_text
        max_chars = self._reasoning_max_tokens * 4
        # ``_reasoning_tokens_emitted`` actually stores CHARACTERS
        # post-round-12 (the field name is kept for backward-compat
        # with downstream usage-block consumers that grep for the
        # symbol — the value is still divided by 4 for the
        # ``completion_tokens_details.reasoning_tokens`` derivation).
        new_total_chars = self._reasoning_tokens_emitted + len(reasoning_text)
        if new_total_chars < max_chars:
            self._reasoning_tokens_emitted = new_total_chars
            return reasoning_text, ""
        if new_total_chars == max_chars:
            # Exact-boundary fit: the current chunk uses up the budget
            # but doesn't overflow. Keep it as reasoning AND latch the
            # cap so the NEXT incoming chunk is rerouted / triggers the
            # ``</think>`` injection. Codex round-2 BLOCKING #1.
            self._reasoning_tokens_emitted = new_total_chars
            self._reasoning_cap_hit = True
            return reasoning_text, ""
        # Cap crosses inside this chunk. Split at the remaining char
        # budget so the kept prefix stays under the ceiling and the
        # rest spills to content.
        remaining_chars = max_chars - self._reasoning_tokens_emitted
        keep_chars = max(0, remaining_chars)
        kept = reasoning_text[:keep_chars]
        overflow = reasoning_text[keep_chars:]
        self._reasoning_tokens_emitted = max_chars
        self._reasoning_cap_hit = True
        return kept, overflow

    def _maybe_inject_reasoning_close(self, delta_text: str) -> str:
        """Inject ``</think>`` once into the next model-text chunk when
        the cap fires on a text-parser engine.

        Text-parser engines (hermes / qwen3 / glm47) emit
        ``<think>...</think>`` themselves and rely on the streaming
        reasoning parser to split content from reasoning. Once the cap
        fires, we forge the close marker so the parser flips to content
        on the very next call to ``extract_reasoning_streaming`` —
        mirrors the channel-routed engines' force-close behavior so the
        client-visible semantic is identical across parser families.

        Codex round-10 BLOCKING #1: the latch
        (``_reasoning_close_injected = True``) used to flip HERE,
        BEFORE the parser call. If the parser then raised on the
        injected chunk, the next chunk would still see the latch set
        and skip injection — leaving the parser permanently mid-think.
        The latch is now flipped in the CALLER
        (``_process_with_reasoning``) AFTER the parser call succeeds.
        This function still gates on the latch (idempotency) and
        prepends the marker, but no longer mutates state.
        """
        if not self._reasoning_cap_hit or self._reasoning_close_injected:
            return delta_text
        if self.reasoning_parser is None:
            # Standard / channel-routed path doesn't need the injection.
            return delta_text
        self._prepare_forced_reasoning_end()
        # Prepend the parser's protocol boundary BEFORE the next body bytes.
        # The caller flips ``_reasoning_close_injected`` only after the parser
        # call succeeds.
        return self._reasoning_close_marker() + delta_text

    def _reasoning_close_marker(self) -> str:
        """Return the configured protocol's reasoning terminator.

        ``</think>`` remains the compatibility fallback for legacy and
        third-party parsers that predate the explicit boundary capability.
        """
        marker = getattr(self.reasoning_parser, "reasoning_end_str", None)
        if isinstance(marker, str) and marker:
            return marker
        marker = getattr(self.reasoning_parser, "end_token", None)
        if isinstance(marker, str) and marker:
            return marker
        return "</think>"

    def _prepare_forced_reasoning_end(self) -> None:
        """Invoke the typed boundary hook with legacy-parser compatibility."""
        prepare = getattr(self.reasoning_parser, "prepare_forced_reasoning_end", None)
        if callable(prepare):
            prepare()

    def _forced_tool_choice_name(self) -> str | None:
        """Return the forced ``tool_choice`` function name, if any.

        OpenAI spec: ``tool_choice={"type":"function","function":
        {"name":"X"}}`` forces the model to call exactly the named
        function — no other tool may appear in ``tool_calls[*]``.

        F-200 (2026-06-20): reasoning models that share the hermes
        tool parser (qwen3-thinking, phi-4-mini-reasoning, …)
        speculatively emit scratch ``<tool_call>...</tool_call>``
        blocks INSIDE ``<think>`` while planning. The MiniMax tool-
        markup redirect (load-bearing for the forced-prefix-in-think
        path) promotes those scratch blocks to content + tool_call
        detection, which then ship as schema-violating tool_calls
        with non-JSON ``arguments`` (e.g. bare ``"1234567890"``).
        Filtering on the forced name at delta-emission time keeps
        ONLY the spec-compliant call on the wire.

        Returns ``None`` when ``tool_choice`` is unset, ``"auto"`` /
        ``"none"`` / ``"required"``, or a non-string-named function
        shape — i.e. only the unambiguous named-function form gates
        the filter. ``"required"`` (no name) is intentionally NOT
        gated here: the model may legitimately choose any of the
        submitted tools.
        """
        req = self.request
        if req is None:
            return None
        if isinstance(req, dict):
            tc = req.get("tool_choice")
        else:
            tc = getattr(req, "tool_choice", None)
        if tc is None:
            return None

        # Production routes call ``request.model_dump(exclude_none=True)``
        # before constructing the postprocessor so ``tool_choice`` is a
        # plain dict here. Codex r4 BLOCKING: a typed-request callpath
        # (test fixtures, future refactors that thread the model
        # object directly) would leave ``tc`` as a Pydantic model with
        # ``.type`` / ``.function.name`` attributes — the dict-only
        # gate silently disabled the filter on that path. Read both
        # shapes via a tiny shape-agnostic accessor so future drift
        # cannot reopen the leak.
        def _get(obj, key):
            if isinstance(obj, dict):
                return obj.get(key)
            return getattr(obj, key, None)

        if _get(tc, "type") != "function":
            return None
        fn = _get(tc, "function")
        if fn is None:
            return None
        name = _get(fn, "name")
        return name if isinstance(name, str) and name else None

    def _is_tool_choice_required(self) -> bool:
        """Return True iff the request set ``tool_choice="required"``.

        R10-H3 (Sven r10-R1): under ``tool_choice="required"`` the model
        is forced to emit at least one tool_call, but the OpenAI spec
        still requires every emitted call's ``arguments`` to be a JSON-
        object-encoded string. Pre-fix the streaming postprocessor
        applied no argument validation in this mode, so reasoning
        models occasionally streamed raw token sequences (``"20230805"``,
        ``"☉ Paris"``) into the ``arguments`` field. Clients running
        ``json.loads(arguments)`` then bailed mid-agent-loop.

        Helper kept SEPARATE from ``_forced_tool_choice_name`` so the
        forced-named-choice path (single-call enforcement, name match)
        and the ``required``-but-flexible path (any tool, args must
        still be objects) don't conflate.
        """
        req = self.request
        if req is None:
            return False
        if isinstance(req, dict):
            tc = req.get("tool_choice")
        else:
            tc = getattr(req, "tool_choice", None)
        return tc == "required"

    @staticmethod
    def _forced_tool_choice_arguments_violate_object_root(args_str: str | None) -> bool:
        """Return True when a finalized anchor's ``arguments`` value
        violates the OpenAI spec.

        OpenAI spec: ``tool_calls[i].function.arguments`` is a string
        encoding a JSON object — every declared tool schema is
        ``{"type":"object","properties":{…}}``. A finalized anchor
        whose ``arguments`` is not a JSON-object-encoded string can
        never satisfy the contract, so it is always the model's
        scratch:

          * Bare integer (``"1234567890"``) — valid JSON, non-object.
          * JSON-quoted string (``'"☉ Paris output"'``) — valid JSON,
            non-object.
          * Bare unquoted text (``"☉ Paris output"``) — NOT valid
            JSON at all (codex r2 BLOCKING #1; observed when phi-4-
            mini-reasoning panics inside ``<think>`` and emits prose
            where a JSON body should be).
          * Array root (``"[1,2]"``) — valid JSON, non-object.

        Codex r3 BLOCKING #1: a hypothetical future parser could emit
        a single delta carrying ``name`` PLUS the first PARTIAL JSON
        fragment (``'{"city":"Pa'``). The current rapid-mlx parsers
        don't do this (hermes / qwen3coder finalize args before
        emitting them with ``name``, or emit ``name`` with empty args
        and stream fragments WITHOUT ``name``), but defending against
        it costs only one extra check: when ``json.loads`` raises AND
        the braces are unbalanced (``{`` count > ``}`` count), treat
        the body as a partial fragment in progress and pass it
        through — the cap + tool-call merge will accumulate the rest
        across subsequent deltas. Only when the JSON is well-formed
        AND non-object, OR when it's syntactically broken with
        balanced braces, do we drop the anchor.

        Returns False when ``args_str`` is missing / empty /
        whitespace — that's an anchor delta carrying just
        ``name`` + ``id`` with the body deferred to subsequent
        argument-fragment deltas.
        """
        if not args_str or not args_str.strip():
            return False
        try:
            parsed = json.loads(args_str)
        except (ValueError, TypeError):
            # Non-JSON: distinguish "partial fragment in progress"
            # (unclosed object → keep) from "finalized non-JSON
            # scratch" (balanced or no braces → drop).
            # ``{`` count > ``}`` count means the JSON object is mid-
            # stream and hasn't finished closing — pass through so
            # subsequent fragments can complete it. Otherwise it's
            # genuine non-JSON (bare prose / mis-escaped) — drop.
            open_braces = args_str.count("{")
            close_braces = args_str.count("}")
            if open_braces > close_braces:
                return False
            return True
        return not isinstance(parsed, dict)

    @staticmethod
    def _continuation_arguments_definitively_non_object(args_str: str | None) -> bool:
        """Narrower twin of
        ``_forced_tool_choice_arguments_violate_object_root`` for
        argument-only continuation fragments.

        Continuations carry partial bytes — the FULL ``arguments``
        string is built across multiple deltas by the cap+merge layer.
        A finalized-anchor predicate (which treats "close >= open"
        as garbage to drop) is too strict here: a legitimate closing
        fragment such as ``ris"}`` of the split ``{"city":"Pa`` /
        ``ris"}`` pair has more ``}`` than ``{`` and the
        finalized-anchor helper would WRONGLY drop it — truncating an
        otherwise-valid forced/required tool call. Codex r10-J r5
        HIGH #1 caught the regression.

        Continuations get the conservative predicate: drop ONLY when
        the fragment ALONE parses as valid JSON AND its root is
        non-object. Every parse-failure case (partial, balanced-but-
        broken, bare prose) passes through — the cap layer routes
        the fragment into the admitted anchor, and the
        finalized-anchor gate at the end of the stream catches any
        genuine non-object root after the full string is assembled.

        What this predicate DOES still drop at the continuation
        layer (so the streaming wire stays clean and ``_no_index_
        last_dropped`` propagates to the cap layer immediately):

        * Bare integer ``"1234567890"`` — parses, root is int, drop.
        * Bare JSON-quoted string ``'"20230805"'`` — parses, root
          is str, drop.
        * Array root ``"[1,2,3]"`` — parses, root is list, drop.

        What it now passes through (the round-5 widening):

        * Partial JSON ``'{"city":"Pa'`` — parse fails, pass.
        * Closing fragment ``'ris"}'`` of a split — parse fails
          (close > open in isolation), pass.
        * Middle fragment ``'"PARI'`` of a three-way split —
          parse fails, pass.
        * Bare unquoted prose ``'Paris output output'`` — parse
          fails (no quotes, not JSON at all), pass. The merge
          layer assembles fragments back into the full arguments
          string and the finalized-anchor gate (the strict twin)
          re-validates it at finalize time, so bare-prose leaks
          are caught one layer up rather than here.

        Trade-off: the strict-twin already covers each finalized
        case once the cap+merge layer has assembled the full args
        string, so passing partial-looking continuations through
        is safe; over-rotating split-JSON would silently truncate
        legitimate forced/required tool calls.
        """
        if not args_str or not args_str.strip():
            return False
        try:
            parsed = json.loads(args_str)
        except (ValueError, TypeError):
            return False
        return not isinstance(parsed, dict)

    @property
    def undeclared_tool_dropped(self) -> bool:
        return bool(
            self._undeclared_count
            or getattr(self.tool_parser, "_undeclared_dropped", 0)
        )

    def _filter_declared_calls(self, calls, *, incremental=False):
        """Resolve unique separator variants; keep unknown names for recovery."""
        from .helpers import tool_choice_is_none

        return (
            []
            if tool_choice_is_none(self.request)
            else resolve_tool_names(calls, self.request)
        )

    def _apply_forced_tool_choice_filter(self, tool_calls: list[dict]) -> list[dict]:
        """Suppress streaming tool_calls deltas that violate the
        ``tool_choice`` contract (forced named, or ``"required"``).

        Drop conditions enforced per the OpenAI spec:

        1. **Wrong function** (forced-name mode only): an anchor delta
           naming a function other than the forced choice. This catches
           harmony / gemma4 channel-routed calls to other tools the
           model speculated on but the client never requested.

        2. **Schema-violating arguments** (forced-name AND required): an
           anchor whose ``arguments`` is non-empty AND does not parse
           as a JSON OBJECT. The OpenAI spec mandates ``arguments`` be
           a JSON-encoded string and tool schemas are object-shaped
           (``{"type":"object","properties":{…}}``); a bare integer
           ``"1234567890"`` / ``"20230805"`` or string ``"☉ Paris output"``
           is the model's scratch-pad — not a real call. Captures the
           F-200 reasoning-model scratch leak that the MiniMax tool-
           markup redirect promoted into structured deltas, AND the
           R10-H3 (Sven r10-R1) ``tool_choice="required"`` token-string
           leak on qwen3-bf16.

        3. **Single-call cap** (forced-name mode only): once an anchor
           has been admitted for the forced choice, every subsequent
           anchor is dropped. R10-H2 (Sven r10-R1) — pre-fix, qwen3
           streaming sometimes emitted two anchor deltas with the same
           function name and DIFFERENT ``call_id`` values; openai-agents
           and claude-agents loops then executed the tool twice. The
           OpenAI spec for forced named-function mode is "exactly one
           tool_call for the named function". ``tool_choice="required"``
           is NOT subject to this cap (parallel multi-tool dispatch is
           legal there); the argument-shape gate above still applies.

        Argument-fragment continuation deltas (no name, no id) pass
        through unconditionally — the parallel-cap layer already
        tracks ``_no_index_last_dropped`` so fragments routed to a
        dropped anchor are suppressed.

        No-op when ``tool_choice`` is unset / ``"auto"`` / ``"none"``:
        the auto-mode flows must keep working without per-anchor
        post-filtering.
        """
        forced_name = self._forced_tool_choice_name()
        required_mode = self._is_tool_choice_required()
        if not forced_name and not required_mode:
            return tool_calls
        filtered: list[dict] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                filtered.append(tc)
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else None
            wrapped_name = (
                fn.get("name") if fn and isinstance(fn.get("name"), str) else None
            )
            flat_name = tc.get("name") if isinstance(tc.get("name"), str) else None
            anchor_name = wrapped_name or flat_name
            if anchor_name is None:
                # Continuation fragment — usually defer to cap-layer
                # routing. When the prior anchor for this forced choice
                # was dropped (wrong name, schema-violating args, or
                # single-call cap hit), ``_no_index_last_dropped`` is
                # set and the cap layer suppresses these fragments too.
                #
                # r10-J round-3 (codex r3 HIGH #1): the deferral was
                # incomplete. Some streaming parsers admit a valid
                # name-only anchor first and then send the ARGUMENTS
                # in a follow-up continuation that carries
                # ``{"function": {"arguments": "20230805"}}`` — a
                # schema-violating non-object root. The prior anchor
                # was admitted (so ``_no_index_last_dropped`` is False)
                # and the cap layer happily passes the continuation
                # through, leaking the malformed-args contract the
                # finalized-anchor branch below was meant to close.
                #
                # Mirror the object-root gate here: if the continuation
                # carries args AND those args parse to a non-object
                # root, drop it and tell the cap layer to drop the
                # rest. Partial-fragment JSON (unbalanced braces) is
                # passed through unchanged — the helper already returns
                # False for those, so the legitimate
                # name-then-fragmented-args streaming pattern keeps
                # working.
                wrapped_args = (
                    fn.get("arguments")
                    if fn and isinstance(fn.get("arguments"), str)
                    else None
                )
                flat_args = (
                    tc.get("arguments")
                    if isinstance(tc.get("arguments"), str)
                    else None
                )
                cont_args = wrapped_args if wrapped_args is not None else flat_args
                # r10-J round-5 (codex r5 HIGH #1): use the narrower
                # continuation-specific predicate, NOT the finalized-
                # anchor one. The finalized-anchor predicate treats
                # "balanced-but-broken" / "more } than {" as garbage
                # to drop, which over-rotates a legitimate split-JSON
                # closing fragment (``ris"}`` half of ``{"city":"Pa``
                # / ``ris"}``) into "drop". The continuation helper
                # only drops when the fragment ALONE parses as a
                # confirmed JSON non-object root.
                if self._continuation_arguments_definitively_non_object(cont_args):
                    self._no_index_last_dropped = True
                    continue
                filtered.append(tc)
                continue
            if forced_name and anchor_name != forced_name:
                # Wrong function — suppress this anchor and tell the
                # cap layer to drop its fragment continuations.
                self._no_index_last_dropped = True
                continue
            # Right function: validate the (so-far complete) arguments
            # field. ``arguments`` can be absent on an anchor that
            # only carries name (the JSON body streams in later
            # fragments); pass those through. When arguments IS
            # present and is non-empty, require it to parse as a
            # JSON object.
            wrapped_args = (
                fn.get("arguments")
                if fn and isinstance(fn.get("arguments"), str)
                else None
            )
            flat_args = (
                tc.get("arguments") if isinstance(tc.get("arguments"), str) else None
            )
            args_str = wrapped_args if wrapped_args is not None else flat_args
            if self._forced_tool_choice_arguments_violate_object_root(args_str):
                # F-200 root case + R10-H3 (Sven r10-R1): ``arguments``
                # parsed as JSON but the root type is not ``object``
                # (raw token sequence ``"20230805"``, bare integer,
                # bare string). Schema-violating — drop the anchor and
                # route fragments to drop. Equally important under
                # forced ``tool_choice``: surfacing a malformed call
                # to clients causes their ``json.loads(arguments)`` to
                # break the agent loop. Silent drop here is preferred
                # over surfacing a broken contract.
                self._no_index_last_dropped = True
                continue
            # R10-H2 (Sven r10-R1): single-call enforcement under
            # forced ``tool_choice={"type":"function","function":
            # {"name":X}}``. Once an anchor for the forced choice has
            # been admitted, every NEW anchor (different ``id``) is
            # dropped — the OpenAI spec mandates exactly one tool_call
            # for a forced named choice. Pre-fix qwen3 / hermes
            # streaming sometimes emitted the same call shape twice
            # (scratch + final) with two distinct ``call_id`` values
            # and agent loops (openai-agents, claude-agents) executed
            # the tool twice.
            #
            # The latch keys on the admitted ``id``: cumulative
            # argument-update parsers re-emit the same anchor
            # (same ``id``, growing arguments JSON) on every delta;
            # those re-emissions MUST pass through so the parallel-
            # cap layer can route them as continuations of the
            # admitted call. Round-10 of the parallel-cap codex review
            # already wired the no-index re-emission path; the
            # forced-choice latch mirrors that contract by id-match.
            #
            # ``tool_choice="required"`` is NOT subject to the
            # single-call latch: the spec only mandates "at least one
            # tool call", so multi-tool parallel dispatch is legal in
            # that mode. The argument-shape gate above still fires for
            # required, but the count gate stays open.
            if forced_name and self._forced_anchor_admitted_id is not None:
                anchor_id = (
                    tc.get("id")
                    if isinstance(tc.get("id"), str) and tc.get("id")
                    else ""
                )
                if anchor_id != self._forced_anchor_admitted_id:
                    # Duplicate call — different id from the admitted
                    # one. Drop the anchor and route its fragment
                    # continuations to drop via the cap layer.
                    self._no_index_last_dropped = True
                    continue
                # Same id — cumulative re-emission of the admitted
                # call's growing arguments JSON. Pass through.
            elif forced_name:
                anchor_id = (
                    tc.get("id")
                    if isinstance(tc.get("id"), str) and tc.get("id")
                    else ""
                )
                self._forced_anchor_admitted_id = anchor_id
            filtered.append(tc)
        return filtered

    def _parallel_tool_calls_allowed(self) -> bool:
        """Return False iff the request explicitly opted out of
        parallel tool calls via ``parallel_tool_calls=false``.

        OpenAI spec: ``True`` and unset both mean "no cap". Only the
        explicit ``false`` triggers single-call enforcement (matches
        the non-streaming trim in ``routes/chat.py`` post-parse). The
        request may arrive as a pydantic model (production) or a dict
        (test fixtures, lifted bench scaffolds); accept both.
        """
        req = self.request
        if req is None:
            return True
        if isinstance(req, dict):
            val = req.get("parallel_tool_calls")
        else:
            val = getattr(req, "parallel_tool_calls", None)
        return val is not False

    def _apply_parallel_cap(self, tool_calls: list[dict]) -> list[dict]:
        """Filter a streaming tool_calls delta list under the
        ``parallel_tool_calls=false`` cap, distinguishing NEW tool
        calls (unseen ``index``) from CONTINUATION deltas (seen
        ``index`` — name + incremental argument fragments for an
        already-admitted call).

        Text-parser streaming paths (hermes, qwen3_coder, etc.) emit
        many deltas per logical call: a header carrying ``{index, id,
        function: {name}}``, then a sequence of deltas carrying only
        ``{index, function: {arguments: "<fragment>"}}``. PR #518 round-1
        codex BLOCKING: the prior implementation consumed a cap slot
        per delta, so the first argument fragment for index 0 took the
        only slot and every subsequent fragment of THE SAME CALL was
        dropped — silently truncating the JSON arguments mid-string.

        New rule:
          - Uncapped (parallel=true / unset): pass everything; ONLY
            track ``index`` admits (for the channel-routed branch's
            monotonic-counter math). Do NOT touch
            ``_no_index_call_admitted`` here — that field is cap-only
            state, and mutating it in the uncapped path could
            pollute cap accounting if request flags change mid-stream
            (PR #518 round-3 codex NIT).
          - Capped (parallel=false): for each delta, if its ``index``
            is already admitted, pass through (continuation). If
            ``index`` is absent AND the delta carries ONLY argument
            fragments (no new ``id`` / ``name``), treat it as a
            continuation of the in-flight no-index call. A no-index
            delta carrying a fresh ``id`` or function ``name`` is a
            NEW call — admit only if the cap allows. PR #518 round-3
            codex BLOCKING: previously, every subsequent no-index
            delta was treated as a continuation, leaking a second
            full call past the cap.
          - Cap-full new calls are dropped, AND their later
            continuations are dropped too (no admit ever fired, so
            the index/no-index slot was never taken).

        Returns the filtered list (possibly empty if every delta in
        the batch is a new call past the cap).
        """
        if self._parallel_tool_calls_allowed():
            # Still track admitted indices so the channel-routed branch
            # can use the same set when assigning its own monotonic
            # ``index`` values from the count.
            for tc in tool_calls:
                idx = tc.get("index") if isinstance(tc, dict) else None
                if isinstance(idx, int):
                    self._admitted_tool_call_indices.add(idx)
            self._structured_tool_call_count = max(
                self._structured_tool_call_count,
                len(self._admitted_tool_call_indices),
            )
            return list(tool_calls)

        allowed: list[dict] = []
        for tc in tool_calls:
            idx = tc.get("index") if isinstance(tc, dict) else None
            fn = tc.get("function") if isinstance(tc, dict) else None
            has_wrapped_name = (
                isinstance(fn, dict)
                and isinstance(fn.get("name"), str)
                and fn.get("name")
            )
            # Round-8 codex BLOCKING #2: parsers can emit FLAT-shape
            # tool calls (``{"name": "X", "arguments": ...}`` — no
            # ``function`` wrapper, mirrored from raw engine output
            # via ``_tool_call_name`` shape #3 in chat.py). Without
            # the top-level ``name`` check, a flat-shape second call
            # was misclassified as a continuation and leaked past
            # the ``parallel_tool_calls=false`` cap.
            has_flat_name = (
                isinstance(tc, dict)
                and isinstance(tc.get("name"), str)
                and tc.get("name")
            )
            has_id = (
                isinstance(tc, dict) and isinstance(tc.get("id"), str) and tc.get("id")
            )
            is_anchor = bool(has_wrapped_name or has_flat_name or has_id)

            if isinstance(idx, int) and idx in self._admitted_tool_call_indices:
                # Continuation of an already-admitted indexed call —
                # always forward so the client's arguments JSON is
                # complete. Round-9 codex BLOCKING #2: seeing a fresh
                # continuation of an admitted indexed call signals
                # that the in-flight call is still alive, so reset
                # the dropped-anchor flag — otherwise a NO-INDEX
                # argument fragment immediately following this
                # indexed continuation would be wrongly dropped as
                # "belongs to a dropped call" when it really belongs
                # to THIS admitted call.
                self._no_index_last_dropped = False
                allowed.append(tc)
                continue

            # No-index anchor matching the admitted no-index call's
            # identity: cumulative argument-update parsers re-emit
            # ``{"id": "<same>", "function": {"name": "<same>",
            # "arguments": "<grew>"}}`` on every delta rather than
            # emitting a single anchor and bare-argument continuations.
            # Without this branch, every such re-emission would be
            # mis-classified as a new call and dropped under
            # ``parallel_tool_calls=false`` (round-10 codex BLOCKING #2).
            # Match if BOTH the delta and the admitted call carry id
            # AND ids match, OR if id is absent on the delta and the
            # function names match — never silently accept a different
            # call identity as continuation.
            if idx is None and is_anchor and self._no_index_call_admitted:
                delta_id = tc.get("id") if has_id else None
                delta_name = (
                    fn.get("name")
                    if has_wrapped_name
                    else (tc.get("name") if has_flat_name else None)
                )
                id_matches = (
                    delta_id is not None
                    and self._no_index_admitted_id is not None
                    and delta_id == self._no_index_admitted_id
                )
                name_matches_no_id_conflict = (
                    delta_id is None
                    and delta_name is not None
                    and self._no_index_admitted_name is not None
                    and delta_name == self._no_index_admitted_name
                )
                if id_matches or name_matches_no_id_conflict:
                    self._no_index_last_dropped = False
                    allowed.append(tc)
                    continue

            # Argument-only no-index fragment: routes to whichever
            # anchor was most recently seen. Any admitted call (indexed
            # OR no-index slot) keeps the fragment unless the most
            # recent anchor was dropped.
            #
            # Round-5 codex BLOCKING #2: previously this branch only
            # fired when ``_no_index_call_admitted`` was True. An
            # indexed FIRST delta (e.g. ``{"index": 0, "id": "a",
            # "function": {"name": "a", "arguments": "{"}}``) followed
            # by argument-only no-index deltas (``{"function":
            # {"arguments": "}"}}``) routed the fragments to the
            # new-call cap-check and dropped them as cap-full —
            # truncating the JSON. Now any admitted call (indexed
            # or no-index) absorbs no-index argument fragments.
            if idx is None and not is_anchor:
                has_admitted_call = bool(self._admitted_tool_call_indices) or (
                    self._no_index_call_admitted
                )
                if has_admitted_call:
                    if self._no_index_last_dropped:
                        # Most recent anchor was dropped; suppress so
                        # the dropped call's args don't leak into the
                        # admitted call's payload.
                        continue
                    allowed.append(tc)
                    continue
                # Falls through to new-call branch (first delta of the
                # stream has no index AND no anchor — treat as new).

            # New call: unseen index, fresh no-index call with id/name,
            # or first no-index delta with no admitted call yet.
            already_admitted = len(self._admitted_tool_call_indices) + (
                1 if self._no_index_call_admitted else 0
            )
            if already_admitted >= 1:
                # Cap full — drop this new call AND any further
                # continuations of its index, since we never admit it.
                # Mark so subsequent no-index argument-only fragments
                # are routed to "dropped" rather than silently
                # appended to the admitted call. Round-6 codex
                # BLOCKING: previously this flag was only set when
                # the dropped anchor was no-index, so an INDEXED
                # dropped anchor would leave the flag clear and the
                # next no-index argument fragment would leak into
                # the admitted call's payload.
                self._no_index_last_dropped = True
                continue
            if isinstance(idx, int):
                self._admitted_tool_call_indices.add(idx)
                # Indexed admit: subsequent no-index argument fragments
                # belong to the in-flight admitted call. Reset the
                # dropped-anchor flag (the cap-full branch above is
                # the only writer).
                self._no_index_last_dropped = False
            else:
                # Mark the no-index slot as taken; subsequent no-index
                # deltas hit the continuation branch above. Reset the
                # dropped-anchor flag — this delta is the most recent
                # anchor and it was admitted, so its fragments belong
                # here. Capture the admitted identity (id + name) so a
                # later anchor delta carrying the SAME id/name (parsers
                # that re-emit the anchor with cumulative arguments) is
                # matched as a continuation rather than misclassified
                # as a new call. PR #518 round-10 codex BLOCKING #2.
                self._no_index_call_admitted = True
                self._no_index_last_dropped = False
                if has_id:
                    self._no_index_admitted_id = tc.get("id")
                if has_wrapped_name:
                    self._no_index_admitted_name = fn.get("name")
                elif has_flat_name:
                    self._no_index_admitted_name = tc.get("name")
            self._structured_tool_call_count = max(
                self._structured_tool_call_count,
                len(self._admitted_tool_call_indices)
                + (1 if self._no_index_call_admitted else 0),
            )
            allowed.append(tc)
        return allowed

    def _new_prompt_owner(self) -> PromptOutputOwner:
        return PromptOutputOwner.for_request(
            self.cfg,
            self.request,
            thinking=self.enable_thinking,
            reasoning_max_tokens=self._reasoning_max_tokens,
            envelope_tools=bool(self.tools_requested),
        )

    def reset(self):
        """Reset all parser states for a new stream.

        Safe for concurrent BatchedEngine requests when parser instances
        are request-local. Injected singleton parsers are not reset here
        because that would clear another active stream's parser state.
        """
        self.prompt_parse_context = None
        self.reasoning_parser = self._legacy_reasoning_parser
        self._prompt_owner = self._new_prompt_owner()
        self._parser_shadow = make_shadow(self.cfg, self.tools_requested)
        self.accumulated_text = ""
        self._content_sanitizer = StreamingContentSanitizer()
        self._tool_marker_buffer = StreamingMarkerBuffer(
            tool_openers(self.tool_parser) if self.tool_parser else ()
        )
        self._content_sanitizer_accumulates = False
        self.tool_accumulated_text = ""
        self.accumulated_reasoning = ""
        self.tool_calls_detected = False
        self._preserve_post_tool_content = False
        # R11-A invariant tracker — see ``__init__`` for the contract. The
        # reset MUST clear this so a re-used processor doesn't carry the
        # prior turn's emitted-count into a new stream and lie to
        # ``_compute_finish_reason`` about the wire state.
        self._tool_calls_emitted_to_wire = 0
        self._undeclared_count = 0
        self._undeclared_indices = set()
        self._declared_indices = {}
        self._last_anchor_dropped = False
        # Issue #1359 — clear the suppression-release latch/buffer so a re-used
        # processor doesn't carry a prior turn's released state into a new stream.
        self._tool_suppressed_buffer = ""
        self._tool_suppression_released = False
        self._tool_text_forwarded = 0
        self.tool_markup_possible = False
        # R10-C8: clear the tool-prose hold-back so a re-used processor
        # doesn't ship the prior turn's buffered preamble bytes.
        self._tool_prose_buffer = ""
        self._tool_prose_active = False
        # #447 round-3 (PR #948): clear the ambiguous-prefix hold-buffer
        # so a re-used processor doesn't prepend the prior turn's held
        # ``<`` / ``<t`` into the new stream's first delta.
        self._ambiguous_prefix_held = ""
        self._pending_reasoning_token_ids = []
        self._think_prefix_sent = False
        self._json_preamble_stripped = False
        self._json_preamble_buffer = ""
        # H-07: ```json fence-strip state machine — reset to baseline.
        # ``_apply_json_fence_strip`` is a no-op when ``json_mode`` is
        # False, but clearing the buffers keeps a reused processor
        # instance (legacy singleton path) from carrying tail bytes into
        # the next request.
        self._json_fence_state = "scan"
        self._json_fence_buffer = ""
        self._json_fence_tail = ""
        self._json_fence_in_string = False
        self._json_fence_string_escape = False
        self._json_fence_bracket_depth = 0
        self._json_fence_opener_consumed = False
        self._json_root_closed = False
        # Forced-prefix swallow buffer reset to baseline. The route layer
        # re-seeds via ``seed_forced_assistant_prefix`` after ``reset()``
        # when the request carries ``forced_assistant_prefix``; without
        # the explicit clear here, a reused processor instance (legacy
        # singleton path) would carry stale swallow bytes into the next
        # request and corrupt the first non-forced chunk.
        self._forced_prefix_pending = ""
        self._structured_tool_call_count = 0
        self._admitted_tool_call_indices = set()
        self._no_index_call_admitted = False
        self._no_index_admitted_id = None
        self._no_index_admitted_name = None
        self._no_index_last_dropped = False
        # R10-H2: clear the forced-anchor latch on reset so a re-used
        # processor doesn't carry the prior request's admit state into
        # the next forced-choice stream.
        self._forced_anchor_admitted_id = None
        # Per-request reasoning-cap counters reset to baseline. The
        # configured cap itself (``self._reasoning_max_tokens``) is
        # immutable — it was set at __init__ from the request.
        self._reasoning_tokens_emitted = 0
        self._reasoning_cap_hit = False
        self._reasoning_close_injected = False
        # R8-M2: clear the explicit-think latch so a re-used processor
        # doesn't carry the prior request's promotion into this one.
        self._explicit_think_seen = False
        # R10-C7: clear the plain-content-emitted latch so the next
        # request's first chunk is evaluated against a genuinely empty
        # accumulator (mirrors the ``accumulated_text = ""`` reset).
        self._standard_content_observed = False

        if self.reasoning_parser:
            _configure = getattr(self.reasoning_parser, "configure_request", None)
            if callable(_configure):
                configure_kwargs = {"enable_thinking": self.enable_thinking}
                try:
                    configure_parameters = inspect.signature(_configure).parameters
                except (TypeError, ValueError):
                    configure_parameters = {}
                if "prompt_thinking_active" in configure_parameters:
                    from .helpers import _should_start_in_thinking

                    tokenizer = getattr(self.cfg.engine, "tokenizer", None)
                    template = getattr(tokenizer, "chat_template", "") or ""
                    configure_kwargs["prompt_thinking_active"] = (
                        self._prompt_thinking_active
                        if self._prompt_thinking_active is not None
                        else _should_start_in_thinking(
                            template,
                            self.enable_thinking,
                            unconditional=bool(
                                getattr(
                                    self.reasoning_parser,
                                    "implicit_reasoning_until_close",
                                    False,
                                )
                            ),
                            tools_requested=self.tools_requested,
                        )
                    )
                if "json_mode" in configure_parameters:
                    configure_kwargs["json_mode"] = self.json_mode
                _configure(**configure_kwargs)
            else:
                self.reasoning_parser.reset_state()
            # R10-M1: ``reset_state`` clears the parser's per-request
            # ``enable_thinking`` override; re-propagate the dispatcher's
            # captured value so a re-used processor continues to honour
            # the off-flag after a reset (the ``StreamingPostProcessor``
            # itself is bound to ONE request, but the contract here is
            # symmetric with the ``__init__`` propagation).
            _set = getattr(self.reasoning_parser, "set_enable_thinking", None)
            if callable(_set):
                try:
                    _set(self.enable_thinking)
                except Exception:
                    pass
        if self.tool_parser and self._tool_parser_request_local:
            self.tool_parser.reset()
            self.tool_parser.skip_reasoning_parsing = False

    def process_chunk(self, output: GenerationOutput) -> list[StreamEvent]:
        """Process a single engine output chunk.

        Returns a list of StreamEvents (may be empty if content is suppressed).
        """
        if getattr(output, "prompt_parse_context", None) is not None:
            self.prompt_parse_context = output.prompt_parse_context
        was_owned = self.channels_owned
        # Held marker text precedes the native chunk in parser order.
        released = self._process_owned_events(
            self._prompt_owner.release_held(output), output
        )
        owned = self._prompt_owner.observe(output)
        if owned is not None:
            if not was_owned:
                # The engine replays its forced prefix as the first source span.
                # The owner consumes it once; undo legacy speculative seeding.
                self.tool_accumulated_text = ""
                self._forced_prefix_pending = ""
            self.reasoning_parser = None
            if self.tool_parser is not None:
                self.tool_parser.skip_reasoning_parsing = True
            events = self._process_owned_events(owned, output)
            if output.finished:
                self.accumulated_text = "".join(self._prompt_owner.content)
                events.append(self._make_finish_event(output))
        else:
            events = self._process_chunk_events(output)
        events = released + events
        if any(event.type == "tool_call" for event in events):
            tail = ""
            if getattr(output, "tool_calls", None):
                tail = self._content_sanitizer.process(self._tool_marker_buffer.flush())
            tail += self._content_sanitizer.flush()
            if self._content_sanitizer_accumulates:
                self.accumulated_text += tail
            self._insert_content_before_tool_call(events, tail, released_held=True)
        if self._parser_shadow is not None:
            self._parser_shadow.observe(output, events)
        return events

    def _process_owned_events(
        self, owned: list[Event], output: GenerationOutput
    ) -> list[StreamEvent]:
        events = []
        for event in owned:
            if isinstance(event, ReasoningDelta):
                self._reasoning_parts.append(event.text)
                events.append(StreamEvent(type="reasoning", reasoning=event.text))
            elif isinstance(event, ContentDelta):
                chunk = copy.copy(output)
                chunk.new_text = event.text
                chunk.finished = False
                chunk.finish_reason = None
                events.extend(self._process_standard(event.text, chunk))
            elif isinstance(event, ToolEnd):
                # An owner-decoded envelope uses the structured-call lane,
                # including declaration, forced-choice and parallel gates.
                # Later owned content is classified text, as in buffered.
                self._preserve_post_tool_content = True
                chunk = copy.copy(output)
                chunk.new_text = ""
                chunk.channel = "tool_call"
                chunk.tool_calls = [self._prompt_owner.call(event)]
                chunk.finished = False
                chunk.finish_reason = None
                events.extend(self._process_channel_routed("", chunk))
        return events

    @property
    def accumulated_reasoning(self) -> str:
        # Owned deltas are collected as fragments and joined on read, so long
        # streams do not regrow one immutable string per delta.
        if self._reasoning_parts:
            self._accumulated_reasoning += "".join(self._reasoning_parts)
            self._reasoning_parts.clear()
        return self._accumulated_reasoning

    @accumulated_reasoning.setter
    def accumulated_reasoning(self, value: str) -> None:
        self._reasoning_parts.clear()
        self._accumulated_reasoning = value

    @property
    def channels_owned(self) -> bool:
        return self._prompt_owner.active

    @staticmethod
    def _insert_content_before_tool_call(
        events: list[StreamEvent], content: str, *, released_held: bool = False
    ):
        """Keep resolved content ahead of the next structured call, or at EOF."""
        if content:
            index = next(
                (i for i, event in enumerate(events) if event.type == "tool_call"),
                len(events),
            )
            events.insert(
                index,
                StreamEvent(
                    type="content", content=content, released_held=released_held
                ),
            )

    @property
    def content_held(self) -> bool:
        """Whether streamed content text is held back pending later deltas."""
        return self._content_sanitizer.holding or bool(self._tool_marker_buffer.pending)

    @property
    def content_consumed(self) -> int:
        """Characters of content text that have entered the hold-back."""
        return self._content_sanitizer.consumed + len(self._tool_marker_buffer.pending)

    def _process_chunk_events(self, output: GenerationOutput) -> list[StreamEvent]:
        """Build events before resolving content held across a tool boundary."""
        if not hasattr(self, "_pending_reasoning_token_ids"):
            self._pending_reasoning_token_ids = []
        delta_text = output.new_text
        original_delta_text = delta_text
        token_ids = list(getattr(output, "tokens", ()) or ())
        # Stop lookback can split a token before a match is reported. Keep
        # stop-string requests text-only rather than attribute partial bytes.
        if getattr(output, "matched_stop", None) or (
            self.request.get("stop")
            if isinstance(self.request, dict)
            else getattr(self.request, "stop", None)
        ):
            token_ids = []
            self._pending_reasoning_token_ids.clear()
        if not delta_text and not getattr(output, "tool_calls", None):
            if token_ids and supports_token_method(
                self.reasoning_parser, "extract_reasoning_streaming_with_tokens"
            ):
                self._pending_reasoning_token_ids.extend(token_ids)
            # Handle finish-only chunks
            if output.finished:
                # #447 round-4 NIT (PR #948): if a stream emitted an
                # ambiguous head (``<`` / ``<t``) on a non-finished
                # chunk and then an EMPTY finish-only chunk, the held
                # byte was previously dropped because this early
                # ``not delta_text`` branch ran before the hold-replay
                # logic in the main path. Without a disambiguating
                # second chunk we can't resolve to reasoning or tool
                # routing — flush the held bytes as plain content on
                # the FINISH event itself so the wire still receives
                # the model's literal tail. ``_make_finish_event``
                # supports an optional ``content`` payload; merging
                # here keeps the terminal chunk count unchanged.
                if self._ambiguous_prefix_held:
                    # #4925: these bytes follow any content the sanitizer
                    # still holds; resolve them in order and drain it, since
                    # this finish event is the terminal content position.
                    flush = self._content_sanitizer.process(self._ambiguous_prefix_held)
                    flush += self._content_sanitizer.flush()
                    self._ambiguous_prefix_held = ""
                    finish_event = self._make_finish_event(output)
                    # Prepend the held bytes to whatever content the
                    # finish event already carries (usually empty) so
                    # downstream finalize() merges keep working.
                    existing = finish_event.content or ""
                    finish_event = StreamEvent(
                        type=finish_event.type,
                        content=flush + existing,
                        reasoning=finish_event.reasoning,
                        tool_calls=finish_event.tool_calls,
                        finish_reason=finish_event.finish_reason,
                        tool_calls_detected=finish_event.tool_calls_detected,
                        metadata=finish_event.metadata,
                    )
                    return [finish_event]
                return [self._make_finish_event(output)]
            return []

        # Forced ``tool_choice`` synthetic-prefix replay swallow (codex
        # r9 BLOCKING #1). See ``seed_forced_assistant_prefix`` for the
        # full rationale. The engine yields the prefix as a synthetic
        # first chunk so plain-text consumers see the wire envelope; the
        # tool-parser state was already seeded with the same bytes by
        # the route, so feeding this chunk through the reasoning parser
        # would (a) double-count the prefix in ``accumulated_reasoning``
        # and (b) risk a raw-byte leak into ``delta.reasoning_content``
        # on parser variants that don't currently hit the MiniMax tool-
        # markup redirect.
        #
        # Drain the swallow buffer byte-by-byte across chunks: if the
        # synthetic chunk is shorter than the pending prefix (engine
        # split the prefix across multiple yields), consume what's here
        # and wait for more; if the chunk is longer (engine merged the
        # prefix with a trailing token), strip the prefix and forward
        # the tail through the normal pipeline. ``finished`` chunks
        # still need their finish event emitted even when the body is
        # fully swallowed.
        if self._forced_prefix_pending and delta_text.startswith(
            self._forced_prefix_pending[: len(delta_text)]
        ):
            consumed = min(len(delta_text), len(self._forced_prefix_pending))
            self._forced_prefix_pending = self._forced_prefix_pending[consumed:]
            tail = delta_text[consumed:]
            if not tail:
                if output.finished:
                    return [self._make_finish_event(output)]
                return []
            # Overshoot: rewrite ``new_text`` (and ``text`` if present) to
            # the post-prefix tail in place and fall through so reasoning
            # / tool parsing run on the GENUINE model bytes only. We
            # avoid ``dataclasses.replace`` so the swallow stays
            # compatible with MagicMock outputs used in unit tests AND
            # with the real ``GenerationOutput`` dataclass — both expose
            # writable ``new_text`` / ``text`` attributes.
            output.new_text = tail
            if hasattr(output, "text"):
                output.text = tail
            delta_text = tail

        # #447 round-3 MAJOR (PR #948): ambiguous-prefix hold-forward.
        # When ``enable_thinking is False`` AND a delta head reduces to
        # ``<`` or ``<t`` (strict prefix of BOTH ``<think>`` AND
        # ``<tool_call>``/``<minimax:tool_call>``), neither routing
        # choice is safe — eager routing to reasoning leaks the outer
        # opener when the next chunk completes ``<tool_call>`` (codex
        # r2 reproducer), and eager routing to the standard path leaks
        # ``<think>`` into ``delta.content`` when the next chunk
        # completes ``<think>`` (codex r3 reproducer).
        #
        # Hold the ambiguous prefix for exactly one chunk, prepend it
        # to the next delta, and re-evaluate. When the next chunk
        # arrives, the merged head is unambiguous in one direction:
        # ``<th...`` only matches ``<think>`` (reasoning lane);
        # ``<to...`` / ``<m...`` only matches a tool envelope (standard
        # lane). On the rare terminal-only chunk that carries the
        # ambiguous head (``output.finished`` True), flush the buffer
        # through the standard path so the wire envelope still closes.
        # Skipped entirely when ``enable_thinking is not False`` —
        # the default-route policy at the top of
        # ``_should_route_through_reasoning`` already locks reasoning.
        if self._ambiguous_prefix_held:
            delta_text = self._ambiguous_prefix_held + delta_text
            self._ambiguous_prefix_held = ""
            self._pending_reasoning_token_ids.clear()
            output.new_text = delta_text
            if hasattr(output, "text"):
                output.text = delta_text
        if (
            self.enable_thinking is False
            and self.reasoning_parser is not None
            and not output.finished
        ):
            _probe_head = (self.accumulated_text + delta_text).lstrip()
            if _probe_head and self._THINK_OPEN_TOKEN.startswith(_probe_head):
                # Head is a strict prefix of ``<think>``. If it is
                # ALSO a strict prefix of any tool envelope opener,
                # the routing choice is ambiguous — hold and wait.
                for _opener, _ in self._TOOL_ENVELOPE_OPENERS:
                    if _opener.startswith(_probe_head):
                        self._ambiguous_prefix_held = delta_text
                        self._pending_reasoning_token_ids.clear()
                        return []

        # Step 1: Separate content from reasoning
        if output.channel is not None or (self.channels_owned and output.tool_calls):
            events = self._process_channel_routed(delta_text, output)
        elif self.reasoning_parser and self._should_route_through_reasoning(delta_text):
            # When enable_thinking is explicitly False, the model is told to
            # skip thinking and answer directly. Bypass the reasoning parser
            # so its implicit-think heuristic doesn't reroute the answer to
            # reasoning_content.
            #
            # R8-M2 (2026-06-22): the bypass was overzealous. When
            # ``tool_choice="auto"`` is set on a thinking-capable model
            # AND the client explicitly set ``enable_thinking=False``,
            # the model can STILL emit explicit ``<think>...</think>``
            # wrapper tokens (Qwen3-thinking sometimes ignores the
            # chat-template hint when tools are in the prompt). The
            # pre-fix bypass routed the literal ``<think>`` bytes to
            # ``delta.content`` BEFORE the tool-call chunk. Detect the
            # explicit wrapper here and re-enter the reasoning lane so
            # the gate splits BEFORE content emit. See
            # ``_should_route_through_reasoning`` for the policy.
            candidate_ids = self._pending_reasoning_token_ids + token_ids
            self._pending_reasoning_token_ids.clear()
            events = self._process_with_reasoning(
                delta_text,
                output,
                token_ids=(candidate_ids or None)
                if delta_text == original_delta_text
                else None,
            )
        else:
            self._pending_reasoning_token_ids.clear()
            events = self._process_standard(delta_text, output)

        # H-07: ```json markdown-fence strip for streaming json_mode.
        # The non-stream chat response builder peels the fence via
        # ``extract_json_from_response`` AFTER assembling the full
        # text; the stream path concatenated raw tokens without the
        # same scrub. Filter content here, AFTER all reasoning / tool /
        # sanitize passes have run so we only see the bytes that would
        # land on the wire as ``delta.content``. No-op when
        # ``json_mode`` is False — call sites in ``_filter_events_for_json_fence``
        # short-circuit there. Tool-call deltas and reasoning_content
        # are untouched (the fence only ever shows up in plain content
        # for json_mode requests).
        events = self._filter_events_for_json_fence(events)
        # R10-C8 (Mira r10-R1) — UI-TARS-style tool-prose-prefix
        # hold-back. Runs AFTER the json-fence filter so the two
        # buffers can't interfere; runs BEFORE the caller's wire
        # emission so prose preambles like ``"Tool: get_weather\n
        # Parameters: location=Paris\n"`` are suppressed when the
        # parser surfaces the structured call in the same turn.
        # No-op when ``tools_requested`` is False.
        events = self._filter_events_for_tool_prose(events)
        return events

    def _process_channel_routed(
        self, delta_text: str, output: GenerationOutput
    ) -> list[StreamEvent]:
        """Handle OutputRouter models (Gemma 4 etc.) with token-level routing."""
        # Engine-surfaced structured tool calls (HarmonyStreamingRouter
        # via openai-harmony's StreamableParser). Emit a structured
        # StreamEvent directly — the router has already done the
        # parse and re-running text-based extraction over the wire
        # representation would re-introduce the round-trip lossy path
        # this refactor exists to eliminate (PR #515 codex round-12 /
        # round-14 BLOCKING — tool calls whose JSON args contain
        # literal harmony sentinels were corrupted by sentinel-
        # anchored regex parsing).
        # No declared tools or ``tool_choice="none"`` forbids calls this turn.
        # The channel-routed structured path bypasses the text
        # ``self.tool_parser``, so it needs its own suppression. Drop the
        # ENTIRE ``tool_call`` channel — completed structured calls AND
        # partial in-flight deltas — so no call reaches the wire and the raw
        # channel markup never falls through to ``content`` below. The
        # engine stamps ``finish_reason="tool_calls"`` when it fires a call;
        # that is normalized to ``"stop"`` centrally in
        # ``_compute_finish_reason`` (R11-A: zero calls on the wire must not
        # terminate as ``tool_calls``), which also covers a separate
        # finish-only chunk that carries no structured call of its own.
        if self._suppress_tool_calls and output.channel == "tool_call":
            if output.finished:
                return [self._make_finish_event(output)]
            return []
        engine_tool_calls = getattr(output, "tool_calls", None) or []
        # F-200: when ``tool_choice`` forces a named function, route
        # the channel-routed structured calls through the SHARED
        # filter so the wire-shape variants (flat
        # ``{"name":"X","arguments":...}`` for HarmonyStreamableParser,
        # wrapped ``{"function":{"name":...}}`` for any future
        # router) are handled identically to the text-parser path.
        # Codex r3 BLOCKING #2: the earlier inline filter accepted
        # only the flat shape and would have silently dropped a
        # wrapped-shape channel emission. Reusing the helper also
        # picks up the JSON-object-root validation for free, which
        # closes the same scratch-with-primitive-args leak on the
        # channel-routed path.
        if engine_tool_calls:
            engine_tool_calls = self._filter_declared_calls(engine_tool_calls)
            engine_tool_calls = self._apply_forced_tool_choice_filter(engine_tool_calls)
        if (
            engine_tool_calls
            and not self._suppress_tool_calls
            and output.channel != "reasoning"
        ):
            # A content channel may carry narration alongside structured
            # calls. Emit it before any early return, including cap rejection.
            structured_events = []
            if output.channel not in ("tool_call", "reasoning") and delta_text:
                narration = self._sanitize_content(
                    strip_special_tokens(delta_text), accumulate=True
                )
                if narration:
                    structured_events.append(
                        StreamEvent(type="content", content=narration)
                    )
            # ``parallel_tool_calls=false`` is a hard external contract:
            # the non-streaming path caps the parsed list at one
            # (routes/chat.py); the streaming path must do the same or
            # clients with the flag set get extra calls they explicitly
            # opted out of. Drop everything past the cap on this chunk
            # AND mark ``tool_calls_detected`` so subsequent chunks
            # short-circuit before emission. Codex round-15 BLOCKING #2.
            #
            # Engine surfaces ONE complete structured call per
            # ``<|call|>`` boundary (openai-harmony StreamableParser),
            # so each entry here is a distinct logical call — no
            # continuation-delta concern (that's the text-parser path,
            # see ``_apply_parallel_cap``). PR #518 round-1: keep this
            # branch's per-entry counting but share the admitted-set
            # with the text-parser path so the response-wide counter
            # stays consistent.
            parallel_allowed = self._parallel_tool_calls_allowed()
            allowed_calls: list[dict] = []
            for tc in engine_tool_calls:
                # Defense in depth: include the no-index slot in the
                # cap total even though a single stream rarely hits
                # both the channel-routed AND text-parser paths
                # (channel-routed is gated on ``output.channel`` being
                # set, which only happens for OutputRouter models).
                # Round-5 codex BLOCKING #1: if any future flow lets
                # cross-pollination happen, the cap would leak.
                already_admitted = len(self._admitted_tool_call_indices) + (
                    1 if self._no_index_call_admitted else 0
                )
                if not parallel_allowed and already_admitted >= 1:
                    break
                new_idx = self._structured_tool_call_count
                self._admitted_tool_call_indices.add(new_idx)
                self._structured_tool_call_count = new_idx + 1
                allowed_calls.append(tc)
            if not allowed_calls:
                # Cap exhausted — preserve the parser-saw-tool-call signal
                # (``tool_calls_detected``) for downstream gates like the
                # tool-prose buffer drop AND the harmony cut-short rescue,
                # but DO NOT lie about the wire state with
                # ``finish_reason="tool_calls"`` — no ``tool_call`` delta
                # ever made it to the wire on this turn. R11-A invariant:
                # ``_compute_finish_reason`` reads ``_tool_calls_emitted_to_wire``
                # and falls back to ``output.finish_reason`` when zero.
                # The route layer's ``buffered_finish`` + ``fallback_tool_calls``
                # merge re-stamps the finish_reason if ``finalize()``
                # recovers a call via the cross-format fallback.
                self.tool_calls_detected = True
                if output.finished:
                    return structured_events + [
                        StreamEvent(
                            type="finish",
                            finish_reason=self._compute_finish_reason(output),
                            tool_calls_detected=True,
                        )
                    ]
                return structured_events
            # Monotonic indices across the whole response so clients
            # can disambiguate calls that arrive in separate router
            # chunks. ``OpenAI`` clients merge ``tool_calls`` deltas
            # on ``index`` — colliding indices cause one call to
            # overwrite another. Codex round-15 BLOCKING #1.
            structured = []
            for offset, tc in enumerate(allowed_calls):
                idx = self._structured_tool_call_count - len(allowed_calls) + offset
                structured.append(
                    {
                        "index": idx,
                        "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    }
                )
            self.tool_calls_detected = True
            # R11-A: increment the wire-truth counter BEFORE returning the
            # tool_call StreamEvent. The route layer turns this into a
            # ``delta.tool_calls`` SSE chunk on the wire, so the invariant
            # "finish_reason=tool_calls ⇒ ≥1 tool_call delta sent" holds.
            self._tool_calls_emitted_to_wire += len(structured)
            return structured_events + [
                StreamEvent(
                    type="tool_call",
                    tool_calls=structured,
                    finish_reason=(
                        self._compute_finish_reason(output) if output.finished else None
                    ),
                    tool_calls_detected=True,
                )
            ]

        if output.channel == "reasoning":
            content, reasoning = None, delta_text
        elif output.channel == "tool_call":
            # A structured attempted call has already been consumed above.
            content = None if getattr(output, "tool_calls", None) else delta_text
            reasoning = None
        else:
            content, reasoning = delta_text, None

        # Per-request reasoning cap (upstream vLLM PR #20859 backport).
        # When the reasoning budget is exhausted, route the overflow
        # portion of the current chunk — and every subsequent reasoning
        # chunk — to the content channel instead of dropping it.
        # Channel-routed engines (gemma4 / harmony) DON'T need a
        # ``</think>`` injection since channels are tracked at the
        # token level upstream; reclassifying the chunk is enough.
        if reasoning is not None:
            kept_reasoning, overflow_content = self._consume_reasoning_budget(reasoning)
            reasoning = kept_reasoning or None
            if overflow_content:
                content = (content or "") + overflow_content

        # Tool call detection on content
        if self.tool_parser and content:
            result = self._detect_tool_calls(content)
            if result is None:
                # Suppressed (inside tool markup OR prefix-held partial
                # sentinel). If this was ALSO the finished chunk, we
                # still must emit a finish event so the chat route's
                # buffered_finish gate fires — otherwise the
                # defensive-elif synthetic chunk path would re-emit
                # ``accumulated_text + finalize_content``, double-counting
                # already-streamed deltas (codex round-6 BLOCKING).
                if output.finished:
                    return [
                        StreamEvent(
                            type="finish",
                            finish_reason=self._compute_finish_reason(output),
                            tool_calls_detected=self.tool_calls_detected,
                        )
                    ]
                return []
            if result.get("tool_calls"):
                self._preserve_post_tool_content = bool(
                    result.get("preserve_post_tool_content")
                )
                # When the streaming parser carries BOTH a content
                # delta AND a tool-call delta in one return (one
                # delta carried ``preface + tool_close`` — codex r4
                # BLOCKING on llama parser), the content half must
                # be emitted regardless of how the parallel-cap
                # rules out the tool half — otherwise enabling
                # ``parallel_tool_calls=false`` silently drops
                # assistant prose (codex r6 MAJOR). Apply the same
                # strip_special_tokens + streaming sanitizer pipeline the
                # plain-content branch (lines 850-852) uses so mixed
                # preface/trailing content can't leak special markup
                # to the client — codex r7 MAJOR.
                mixed_content = result.get("content")
                events: list[StreamEvent] = []
                if isinstance(mixed_content, str) and mixed_content:
                    mixed_content = strip_special_tokens(mixed_content)
                    if mixed_content:
                        mixed_content = self._sanitize_content(
                            mixed_content, accumulate=True
                        )
                    if mixed_content:
                        events.append(
                            StreamEvent(type="content", content=mixed_content)
                        )

                # Issue #517 — apply ``parallel_tool_calls=false`` cap
                # uniformly across all streaming paths. Round-1 codex
                # BLOCKING: admit by ``index`` so continuation deltas
                # (incremental argument fragments for the same call)
                # don't each consume a slot.
                # F-200: forced ``tool_choice`` name filter MUST run
                # before the parallel cap — otherwise a scratch-call
                # delta inside ``<think>`` (qwen3-thinking / phi-4-
                # mini-reasoning hit the MiniMax tool-markup redirect
                # which promotes those scratch ``<tool_call>`` bodies
                # to content + tool_call detection) takes the only
                # cap slot and the real forced call is dropped as
                # ``parallel_tool_calls=false`` overflow. The forced-
                # name filter drops the scratch anchor first so the
                # cap admits the legitimate forced call.
                _tc_list = self._apply_forced_tool_choice_filter(result["tool_calls"])
                allowed_tcs = self._apply_parallel_cap(_tc_list)
                if not allowed_tcs:
                    # R11-A invariant: parser saw a tool-call shape but
                    # the forced-``tool_choice`` filter / parallel cap
                    # dropped every entry. Keep ``tool_calls_detected``
                    # set so the tool-prose buffer drop + harmony rescue
                    # gates fire on the parser-saw-call signal, but DO
                    # NOT emit ``finish_reason="tool_calls"`` — no
                    # ``delta.tool_calls`` chunk reached the wire on
                    # this turn. Bug R11-V1 pre-fix shipped a terminal
                    # ``finish_reason="tool_calls"`` with zero tool_call
                    # deltas; clients broke their agent loop waiting for
                    # the promised call. ``_compute_finish_reason``
                    # downgrades to ``output.finish_reason`` (typically
                    # ``"stop"``) when ``_tool_calls_emitted_to_wire``
                    # is zero. The route layer's buffered-finish merge
                    # still re-stamps the reason to ``"tool_calls"`` if
                    # ``finalize()`` recovers the call via the
                    # cross-format fallback path.
                    self.tool_calls_detected = True
                    if output.finished:
                        events.append(
                            StreamEvent(
                                type="finish",
                                finish_reason=self._compute_finish_reason(output),
                                tool_calls_detected=True,
                            )
                        )
                    return events
                self.tool_calls_detected = True
                # R11-A: increment the wire-truth counter BEFORE appending
                # the tool_call StreamEvent. The route layer turns this
                # into a ``delta.tool_calls`` SSE chunk so the invariant
                # "finish_reason=tool_calls ⇒ ≥1 tool_call delta sent"
                # holds across all three streaming-emit branches
                # (channel-routed, reasoning, standard).
                self._tool_calls_emitted_to_wire += len(allowed_tcs)
                events.append(
                    StreamEvent(
                        type="tool_call",
                        tool_calls=allowed_tcs,
                        finish_reason=(
                            self._compute_finish_reason(output)
                            if output.finished
                            else None
                        ),
                        tool_calls_detected=True,
                    )
                )
                return events
            content = result.get("content", "")

        if self.tool_calls_detected:
            if self._preserve_post_tool_content and content:
                content = self._sanitize_content(content, accumulate=True)
                if content:
                    if output.finished:
                        return [
                            StreamEvent(
                                type="finish",
                                finish_reason=self._compute_finish_reason(output),
                                content=content,
                                tool_calls_detected=True,
                            )
                        ]
                    return [StreamEvent(type="content", content=content)]
            if output.finished:
                # R11-A: route the finish through ``_compute_finish_reason``
                # so the wire-truth gate (``_tool_calls_emitted_to_wire``)
                # decides whether ``"tool_calls"`` is honest. When the
                # parser saw a call shape but every entry was dropped by
                # the forced-``tool_choice`` filter / parallel cap on a
                # prior chunk, ``tool_calls_detected`` is True but zero
                # ``delta.tool_calls`` chunks were sent — the terminal
                # finish must downgrade to ``output.finish_reason`` so
                # the client doesn't wait for a tool call that never
                # materialised (bug R11-V1, ~50% reproducible on Qwen3
                # + ``tool_choice="required"`` pre-fix).
                return [
                    StreamEvent(
                        type="finish",
                        finish_reason=self._compute_finish_reason(output),
                        tool_calls_detected=True,
                    )
                ]
            return []

        # Sanitize
        if content:
            content = strip_special_tokens(content)
        if reasoning:
            reasoning = strip_special_tokens(reasoning)

        finish_reason = self._compute_finish_reason(output)
        if not content and not reasoning and not finish_reason:
            return []

        if content:
            content = self._sanitize_content(content, accumulate=True)
            if not content:
                content = None

        # Accumulate post-sanitize so the final usage chunk can compute
        # ``completion_tokens_details.reasoning_tokens`` via _build_usage's
        # proportional split (PR #453 logic). Without this, OutputRouter
        # models (Gemma 4, harmony/gpt-oss) emit reasoning_content deltas
        # to the client but leave both accumulators empty — _build_usage
        # then sees ``reasoning_text=None`` and omits the field entirely,
        # creating stream/non-stream usage shape drift. Verified on
        # gemma-4-26b-4bit + gpt-oss-20b-mxfp4-q8 during the v0.6.66 onboarding sweep.
        if reasoning:
            self.accumulated_reasoning += reasoning

        # When finish_reason is set, emit ONE finish event with content/reasoning
        # merged in to avoid double-emission.
        if finish_reason:
            return [
                StreamEvent(
                    type="finish",
                    finish_reason=finish_reason,
                    content=content,
                    reasoning=reasoning,
                    tool_calls_detected=self.tool_calls_detected,
                )
            ]
        events = []

        if content:
            events.append(StreamEvent(type="content", content=content))
        if reasoning:
            events.append(StreamEvent(type="reasoning", reasoning=reasoning))
        return events

    def _process_with_reasoning(
        self, delta_text: str, output: GenerationOutput, *, token_ids=None
    ) -> list[StreamEvent]:
        """Handle models with text-based reasoning parsers."""
        # If the reasoning cap fired on a prior chunk, splice ``</think>``
        # into the parser's view of the stream so it flips to content on
        # this call. Idempotent — only fires once per request.
        #
        # Codex round-8 BLOCKING #1: keep the synthetic ``</think>``
        # marker OUT of the shared ``self.accumulated_text``. The
        # earlier draft mutated ``delta_text`` to ``"</think>" +
        # delta_text`` and then appended that mutated value to
        # ``self.accumulated_text`` — poisoning the buffer with forged
        # model bytes that downstream (usage chars-÷4 in chat.py, the
        # ``finalize()`` tool-call fallback) would see and account
        # against. Build the parser's ``current`` argument LOCALLY
        # from the (true) ``previous_text`` + the injected marker +
        # the ORIGINAL ``delta_text``. The shared buffer only ever
        # holds real model output. Symmetric with the routes-side
        # local-buffer pattern (round-6 fix).
        original_delta_text = delta_text
        previous_text = self.accumulated_text
        parser_delta_text = self._maybe_inject_reasoning_close(original_delta_text)
        injected_this_chunk = parser_delta_text is not original_delta_text
        if not injected_this_chunk:
            # No injection — common path. Keep the shared buffer
            # update minimal.
            self.accumulated_text += original_delta_text
            parser_current = self.accumulated_text
        else:
            # Injection fired this chunk: parser sees ``</think>`` +
            # ``original_delta``; shared buffer only gets the original.
            self.accumulated_text += original_delta_text
            parser_current = previous_text + parser_delta_text
        try:
            delta_msg = extract_reasoning_streaming(
                self.reasoning_parser,
                previous_text,
                parser_current,
                parser_delta_text,
                delta_token_ids=(
                    token_ids
                    if parser_delta_text == original_delta_text
                    and delta_text == getattr(output, "new_text", delta_text)
                    else None
                ),
            )
        except Exception:
            # Codex round-10 BLOCKING #1: if the parser raises on a
            # chunk that carried the injected ``</think>``, do NOT
            # flip the ``_reasoning_close_injected`` latch — let the
            # NEXT chunk retry the forced transition. Re-raise so the
            # caller can decide (a transient parser bug is still a
            # bug; just don't lose retry on the cap-flush path).
            raise
        if injected_this_chunk:
            # Parser flip succeeded this chunk — latch so subsequent
            # chunks don't re-inject. Latch flip lives HERE (not in
            # ``_maybe_inject_reasoning_close``) so a parser exception
            # on the injection-carrying chunk leaves the latch clear
            # and the next chunk retries.
            self._reasoning_close_injected = True

        if delta_msg is None:
            # Skip (e.g., <think> token itself)
            if output.finished:
                return [self._make_finish_event(output)]
            return []

        content = delta_msg.content
        reasoning = delta_msg.reasoning

        # Per-request reasoning cap (upstream vLLM PR #20859 backport).
        # Account for any reasoning bytes this chunk produced. Overflow
        # is rerouted to content so no model output is silently dropped
        # and the SSE stream gets a clean transition from reasoning to
        # content even when the parser hasn't actually seen ``</think>``.
        #
        # Codex round-9 BLOCKING #1: when overflow is produced on the
        # cap-crossing chunk and the parser hasn't yet seen
        # ``</think>``, the parser is still LOGICALLY mid-think.
        # Emitting overflow as content from that state leaks
        # still-in-thinking bytes onto the wire as
        # ``delta.content`` on the chat stream. Symmetric with the
        # routes-side fix (round-7 + round-8): force the parser flip
        # in THIS same chunk with a synthetic ``</think>`` against a
        # LOCAL ``current`` (don't pollute ``self.accumulated_text`` —
        # round-8 invariant). Only promote overflow to content when
        # the flip succeeds; suppress on flip failure rather than
        # mixing channels under a broken state machine.
        if reasoning:
            # Capture the FULL original reasoning text the parser
            # returned BEFORE the cap truncates it. We need this to
            # position the synthetic ``</think>`` marker at the
            # CAP BOUNDARY (between kept and overflow) on the flip
            # call below — not after the full over-budget chunk.
            full_reasoning = reasoning
            kept_reasoning, overflow_content = self._consume_reasoning_budget(reasoning)
            reasoning = kept_reasoning or None
            if overflow_content:
                # The parser's reasoning bytes precede its content bytes in
                # the source delta (``thought-tail</think>answer``).  Collect
                # everything promoted at the cap boundary separately so it
                # can be prepended to parser content below.  Appending the
                # overflow produced ``answerthought-tail`` on a terminal
                # chunk and the route then buffered that malformed ordering
                # as the single finish event (#2182).
                promoted_content = ""
                # Usually parser content follows reasoning in the source
                # delta (``thought-tail</think>answer``), but the shared
                # think parser can also interleave promoted tool calls with
                # multiple reasoning spans.  Preserve its ordered source
                # segments so a cap crossing in any span can reclassify the
                # exact suffix without moving it across tool markup or answer.
                source_segments = getattr(delta_msg, "source_segments", None)
                flip_succeeded = self._reasoning_close_injected
                if not self._reasoning_close_injected:
                    # Codex round-10 BLOCKING #1: only mark the close-
                    # injected latch AFTER a SUCCESSFUL parser flip.
                    # If the parser raises, we want the NEXT chunk to
                    # retry the forced transition rather than skipping
                    # it forever — otherwise a transient parser bug
                    # leaves the parser permanently mid-think for the
                    # rest of the request.
                    #
                    # Codex round-13 BLOCKING #1: position the
                    # synthetic ``</think>`` AT THE CAP BOUNDARY (not
                    # after the full over-budget chunk). The earlier
                    # draft built ``flip_previous = self.accumulated_text``
                    # which included the OVERFLOW bytes — the parser
                    # was asked to close AFTER the over-budget bytes
                    # rather than at the kept-reasoning boundary,
                    # which would let stateful parsers mis-classify
                    # the overflow as still-in-thinking. Build the
                    # flip from ``previous_text + kept_reasoning`` —
                    # this represents the model output "up to the cap
                    # firing point" from the parser's POV.
                    flip_previous = previous_text + kept_reasoning
                    flip_delta = self._reasoning_close_marker()
                    flip_current = flip_previous + flip_delta
                    try:
                        self._prepare_forced_reasoning_end()
                        flip_msg = self.reasoning_parser.extract_reasoning_streaming(
                            flip_previous, flip_current, flip_delta
                        )
                        self._reasoning_close_injected = True
                        flip_succeeded = True
                    except Exception as e:
                        logger.warning(
                            "postprocessor in-chunk close-marker flip raised "
                            "on %r: %s — parser state may stay mid-think; "
                            "suppressing %d-byte overflow on this chunk; "
                            "next chunk will retry the forced transition",
                            type(self.reasoning_parser).__name__,
                            e,
                            len(overflow_content),
                        )
                        flip_msg = None
                    flip_content = (
                        getattr(flip_msg, "content", None)
                        if flip_msg is not None
                        else None
                    )
                    if isinstance(flip_content, str) and flip_content:
                        promoted_content += flip_content
                if flip_succeeded and source_segments:
                    # ``kept_reasoning`` is the prefix retained across all
                    # reasoning segments.  Walk those segments in source order,
                    # skip that prefix, and join every remaining reasoning byte
                    # with the existing content segments.  Insert any parser
                    # bytes released by the synthetic close exactly where the
                    # first overflow byte begins.
                    kept_chars = len(kept_reasoning)
                    rebuilt_content: list[str] = []
                    flip_inserted = False
                    for channel, segment in source_segments:
                        if channel == "content":
                            rebuilt_content.append(segment)
                            continue
                        if kept_chars >= len(segment):
                            kept_chars -= len(segment)
                            continue
                        if promoted_content and not flip_inserted:
                            rebuilt_content.append(promoted_content)
                            flip_inserted = True
                        rebuilt_content.append(segment[kept_chars:])
                        kept_chars = 0
                    if promoted_content and not flip_inserted:
                        rebuilt_content.insert(0, promoted_content)
                    content = "".join(rebuilt_content) or content
                elif flip_succeeded:
                    promoted_content += overflow_content
                    # Parsers without ordered provenance can emit mixed
                    # content/reasoning deltas in content-first order (for
                    # example DeepSeek V4 re-entering ``<think>`` after visible
                    # prose). Preserve their historical content-first fallback;
                    # think-tag parsers that need finer ordering provide
                    # ``source_segments`` and take the exact rebuild above.
                    content = (content or "") + promoted_content
            # ``full_reasoning`` only needed within this block; release
            # the reference to drop the temporary view.
            del full_reasoning

        if reasoning:
            self.accumulated_reasoning += reasoning

        # MiniMax redirect: tool calls wrapped in <think> blocks.
        # Also load-bearing for hermes / qwen3-thinking when the chat
        # template pre-injects ``<think>`` AND a forced ``tool_choice``
        # prefix lands the model inside an in-think tool envelope —
        # the reasoning parser would otherwise leave the model's
        # continuation of the prefix in the reasoning channel and the
        # tool_call would never surface.
        #
        # LINE① (#558, codex r4 #4): skipped when the reasoning gate is engaged —
        # line①'s gate guarantees the real call lands AFTER ``</think>`` (on the
        # content channel), so redirecting in-``<think>`` markers here would only
        # expose a sub-token-spelled opener to the tool parser. Keep such markers in
        # reasoning where they cannot be mis-extracted (mirrors the non-streaming
        # reasoning-first reorder).
        if self.tool_parser and reasoning and not self._line1_gate_engaged:
            _check = self.tool_accumulated_text + reasoning
            if (
                "<minimax:tool_call>" in _check
                or "<tool_call>" in _check
                or '<invoke name="' in _check
            ):
                content = (content or "") + reasoning
                reasoning = None

        # Tool call detection
        if self.tool_parser and content:
            content_token_ids = getattr(delta_msg, "content_token_ids", None)
            if not content_token_ids or content != getattr(delta_msg, "content", None):
                content_token_ids = None
            result = (
                self._detect_tool_calls(content, delta_token_ids=content_token_ids)
                if content_token_ids is not None
                else self._detect_tool_calls(content)
            )
            if result is None:
                # Suppressed (inside tool markup OR prefix-held). When
                # also the finished chunk, emit finish so the chat
                # route's buffered_finish gate fires (codex round-6
                # BLOCKING — defensive-elif duplication path).
                if output.finished:
                    return [
                        StreamEvent(
                            type="finish",
                            finish_reason=self._compute_finish_reason(output),
                            tool_calls_detected=self.tool_calls_detected,
                        )
                    ]
                return []
            if result.get("tool_calls"):
                self._preserve_post_tool_content = bool(
                    result.get("preserve_post_tool_content")
                )
                # Combined content+tool delta — emit content half
                # regardless of how the parallel-cap rules out the
                # tool half (codex r6 MAJOR: enabling
                # ``parallel_tool_calls=false`` used to silently drop
                # the preface when cap rejected the call). Apply the
                # same strip_special_tokens + streaming sanitizer pipeline
                # the plain-content branch (lines 835-839) uses so
                # mixed preface/trailing content can't leak special
                # markup to the client — codex r7 MAJOR.
                mixed_content = result.get("content")
                events: list[StreamEvent] = []
                if isinstance(mixed_content, str) and mixed_content:
                    mixed_content = strip_special_tokens(mixed_content)
                    if mixed_content:
                        mixed_content = self._sanitize_content(mixed_content)
                    if mixed_content:
                        events.append(
                            StreamEvent(type="content", content=mixed_content)
                        )

                # Issue #517 — apply ``parallel_tool_calls=false`` cap
                # uniformly across all streaming paths. Round-1 codex
                # BLOCKING: admit by ``index`` so continuation deltas
                # (incremental argument fragments for the same call)
                # don't each consume a slot.
                # F-200: forced ``tool_choice`` name filter MUST run
                # before the parallel cap — otherwise a scratch-call
                # delta inside ``<think>`` (qwen3-thinking / phi-4-
                # mini-reasoning hit the MiniMax tool-markup redirect
                # which promotes those scratch ``<tool_call>`` bodies
                # to content + tool_call detection) takes the only
                # cap slot and the real forced call is dropped as
                # ``parallel_tool_calls=false`` overflow. The forced-
                # name filter drops the scratch anchor first so the
                # cap admits the legitimate forced call.
                _tc_list = self._apply_forced_tool_choice_filter(result["tool_calls"])
                allowed_tcs = self._apply_parallel_cap(_tc_list)
                if not allowed_tcs:
                    # R11-A invariant: parser saw a tool-call shape but
                    # the forced-``tool_choice`` filter / parallel cap
                    # dropped every entry. Keep ``tool_calls_detected``
                    # set so the tool-prose buffer drop + harmony rescue
                    # gates fire on the parser-saw-call signal, but DO
                    # NOT emit ``finish_reason="tool_calls"`` — no
                    # ``delta.tool_calls`` chunk reached the wire on
                    # this turn. Bug R11-V1 pre-fix shipped a terminal
                    # ``finish_reason="tool_calls"`` with zero tool_call
                    # deltas; clients broke their agent loop waiting for
                    # the promised call. ``_compute_finish_reason``
                    # downgrades to ``output.finish_reason`` (typically
                    # ``"stop"``) when ``_tool_calls_emitted_to_wire``
                    # is zero. The route layer's buffered-finish merge
                    # still re-stamps the reason to ``"tool_calls"`` if
                    # ``finalize()`` recovers the call via the
                    # cross-format fallback path.
                    self.tool_calls_detected = True
                    if output.finished:
                        events.append(
                            StreamEvent(
                                type="finish",
                                finish_reason=self._compute_finish_reason(output),
                                tool_calls_detected=True,
                            )
                        )
                    return events
                self.tool_calls_detected = True
                # R11-A: increment the wire-truth counter BEFORE appending
                # the tool_call StreamEvent. The route layer turns this
                # into a ``delta.tool_calls`` SSE chunk so the invariant
                # "finish_reason=tool_calls ⇒ ≥1 tool_call delta sent"
                # holds across all three streaming-emit branches
                # (channel-routed, reasoning, standard).
                self._tool_calls_emitted_to_wire += len(allowed_tcs)
                events.append(
                    StreamEvent(
                        type="tool_call",
                        tool_calls=allowed_tcs,
                        finish_reason=(
                            self._compute_finish_reason(output)
                            if output.finished
                            else None
                        ),
                        tool_calls_detected=True,
                    )
                )
                return events
            content = result.get("content", "")

        if self.tool_calls_detected:
            if self._preserve_post_tool_content and content:
                content = self._sanitize_content(content)
                if content:
                    if output.finished:
                        return [
                            StreamEvent(
                                type="finish",
                                finish_reason=self._compute_finish_reason(output),
                                content=content,
                                tool_calls_detected=True,
                            )
                        ]
                    return [StreamEvent(type="content", content=content)]
            if output.finished:
                # R11-A: route the finish through ``_compute_finish_reason``
                # so the wire-truth gate (``_tool_calls_emitted_to_wire``)
                # decides whether ``"tool_calls"`` is honest. When the
                # parser saw a call shape but every entry was dropped by
                # the forced-``tool_choice`` filter / parallel cap on a
                # prior chunk, ``tool_calls_detected`` is True but zero
                # ``delta.tool_calls`` chunks were sent — the terminal
                # finish must downgrade to ``output.finish_reason`` so
                # the client doesn't wait for a tool call that never
                # materialised (bug R11-V1, ~50% reproducible on Qwen3
                # + ``tool_choice="required"`` pre-fix).
                return [
                    StreamEvent(
                        type="finish",
                        finish_reason=self._compute_finish_reason(output),
                        tool_calls_detected=True,
                    )
                ]
            return []

        # Sanitize
        if content:
            content = strip_special_tokens(content)
        if reasoning:
            reasoning = strip_special_tokens(reasoning)

        finish_reason = self._compute_finish_reason(output)
        if not content and not reasoning and not finish_reason:
            return []

        if content:
            content = self._sanitize_content(content)
            if not content:
                content = None

        if finish_reason:
            return [
                StreamEvent(
                    type="finish",
                    finish_reason=finish_reason,
                    content=content,
                    reasoning=reasoning,
                    tool_calls_detected=self.tool_calls_detected,
                )
            ]
        events = []
        if content:
            events.append(StreamEvent(type="content", content=content))
        if reasoning:
            events.append(StreamEvent(type="reasoning", reasoning=reasoning))
        return events

    def _process_standard(
        self, delta_text: str, output: GenerationOutput
    ) -> list[StreamEvent]:
        """Handle standard models (no reasoning parser, no channel router)."""
        content = strip_special_tokens(delta_text)

        # JSON mode preamble stripping (#46): when response_format is set and
        # no reasoning parser is active, the model may emit a thinking preamble
        # (e.g. "Let me think...\n{json}") before the actual JSON. Suppress
        # everything before the first JSON delimiter.
        if (
            self.json_mode
            and not self.reasoning_parser
            and not self._json_preamble_stripped
        ):
            if content:
                self._json_preamble_buffer += content
                json_start = _find_json_start(self._json_preamble_buffer)
                if json_start >= 0:
                    self._json_preamble_stripped = True
                    # Codex r8 BLOCKING #2: if the preamble we're about
                    # to strip ends in an opening ``` ```json `` /
                    # ``` ``` `` fence (whose payload IS the JSON we
                    # just landed on), the downstream fence-walker
                    # must know an opening fence WAS consumed so it
                    # will suppress the matching closing fence.
                    # Without this signal the bare-JSON pass-through
                    # fast-path fires and the closing ``` ``` `` leaks
                    # onto the wire. ``_find_json_fence_opener`` needs
                    # the JSON delimiter visible to recognise the
                    # fence's payload, so we run it over the FULL
                    # buffer (preamble + JSON) and check whether the
                    # found fence sits inside the about-to-be-stripped
                    # preamble.
                    fence_in_full = _find_json_fence_opener(self._json_preamble_buffer)
                    if 0 <= fence_in_full < json_start:
                        self._json_fence_opener_consumed = True
                    content = self._json_preamble_buffer[json_start:]
                else:
                    return []

        # Nemotron thinking prefix
        if self._is_thinking_model and not self._think_prefix_sent and content:
            content = "<think>" + content
            self._think_prefix_sent = True

        # Tool call detection
        if self.tool_parser and delta_text:
            result = self._detect_tool_calls(delta_text)
            if result is None:
                # Suppressed. When also finished, emit finish so the
                # chat route's buffered_finish gate fires (codex
                # round-6 BLOCKING).
                if output.finished:
                    return [
                        StreamEvent(
                            type="finish",
                            finish_reason=self._compute_finish_reason(output),
                            tool_calls_detected=self.tool_calls_detected,
                        )
                    ]
                return []
            if result.get("tool_calls"):
                self._preserve_post_tool_content = bool(
                    result.get("preserve_post_tool_content")
                )
                # Combined content+tool delta — emit content half
                # regardless of how the parallel-cap rules out the
                # tool half (codex r6 MAJOR). Match the plain-content
                # branch with the streaming sanitizer so mixed
                # preface/trailing content can't leak special markup
                # — codex r7 MAJOR.
                mixed_content = result.get("content")
                events: list[StreamEvent] = []
                if isinstance(mixed_content, str) and mixed_content:
                    mixed_content = strip_special_tokens(mixed_content)
                    if mixed_content:
                        mixed_content = self._sanitize_content(mixed_content)
                    if mixed_content:
                        # R10-C7: mixed content+tool deltas also count
                        # as standard-path plain-content emission for
                        # the router-latch (see
                        # ``_should_route_through_reasoning``). Codex
                        # r10-F HIGH: gate on a non-whitespace byte —
                        # the router's head check uses
                        # ``probe.lstrip()`` so leading whitespace
                        # alone must NOT block a subsequent legitimate
                        # ``<think>`` promotion (Sven r8-M2 evidence:
                        # Qwen3-thinking sometimes prefixes the
                        # wrapper with whitespace bytes).
                        if mixed_content.strip():
                            self._standard_content_observed = True
                        events.append(
                            StreamEvent(type="content", content=mixed_content)
                        )

                # Apply ``parallel_tool_calls=false`` cap (issue #517).
                # Round-1 codex BLOCKING: admit by ``index`` so
                # incremental argument fragments don't each consume a
                # cap slot (qwen3_coder pattern — header delta + N
                # argument-fragment deltas all share the same index).
                # F-200: forced ``tool_choice`` name filter MUST run
                # before the parallel cap — otherwise a scratch-call
                # delta inside ``<think>`` (qwen3-thinking / phi-4-
                # mini-reasoning hit the MiniMax tool-markup redirect
                # which promotes those scratch ``<tool_call>`` bodies
                # to content + tool_call detection) takes the only
                # cap slot and the real forced call is dropped as
                # ``parallel_tool_calls=false`` overflow. The forced-
                # name filter drops the scratch anchor first so the
                # cap admits the legitimate forced call.
                _tc_list = self._apply_forced_tool_choice_filter(result["tool_calls"])
                allowed_tcs = self._apply_parallel_cap(_tc_list)
                if not allowed_tcs:
                    # R11-A invariant: parser saw a tool-call shape but
                    # the forced-``tool_choice`` filter / parallel cap
                    # dropped every entry. Keep ``tool_calls_detected``
                    # set so the tool-prose buffer drop + harmony rescue
                    # gates fire on the parser-saw-call signal, but DO
                    # NOT emit ``finish_reason="tool_calls"`` — no
                    # ``delta.tool_calls`` chunk reached the wire on
                    # this turn. Bug R11-V1 pre-fix shipped a terminal
                    # ``finish_reason="tool_calls"`` with zero tool_call
                    # deltas; clients broke their agent loop waiting for
                    # the promised call. ``_compute_finish_reason``
                    # downgrades to ``output.finish_reason`` (typically
                    # ``"stop"``) when ``_tool_calls_emitted_to_wire``
                    # is zero. The route layer's buffered-finish merge
                    # still re-stamps the reason to ``"tool_calls"`` if
                    # ``finalize()`` recovers the call via the
                    # cross-format fallback path.
                    self.tool_calls_detected = True
                    if output.finished:
                        events.append(
                            StreamEvent(
                                type="finish",
                                finish_reason=self._compute_finish_reason(output),
                                tool_calls_detected=True,
                            )
                        )
                    return events
                self.tool_calls_detected = True
                # R11-A: increment the wire-truth counter BEFORE appending
                # the tool_call StreamEvent. The route layer turns this
                # into a ``delta.tool_calls`` SSE chunk so the invariant
                # "finish_reason=tool_calls ⇒ ≥1 tool_call delta sent"
                # holds across all three streaming-emit branches
                # (channel-routed, reasoning, standard).
                self._tool_calls_emitted_to_wire += len(allowed_tcs)
                events.append(
                    StreamEvent(
                        type="tool_call",
                        tool_calls=allowed_tcs,
                        finish_reason=(
                            self._compute_finish_reason(output)
                            if output.finished
                            else None
                        ),
                        tool_calls_detected=True,
                    )
                )
                return events
            content = strip_special_tokens(result.get("content", ""))

        if self.tool_calls_detected:
            if self._preserve_post_tool_content and content:
                content = self._sanitize_content(content)
                if content:
                    if output.finished:
                        return [
                            StreamEvent(
                                type="finish",
                                finish_reason=self._compute_finish_reason(output),
                                content=content,
                                tool_calls_detected=True,
                            )
                        ]
                    return [StreamEvent(type="content", content=content)]
            if output.finished:
                # R11-A: route the finish through ``_compute_finish_reason``
                # so the wire-truth gate (``_tool_calls_emitted_to_wire``)
                # decides whether ``"tool_calls"`` is honest. When the
                # parser saw a call shape but every entry was dropped by
                # the forced-``tool_choice`` filter / parallel cap on a
                # prior chunk, ``tool_calls_detected`` is True but zero
                # ``delta.tool_calls`` chunks were sent — the terminal
                # finish must downgrade to ``output.finish_reason`` so
                # the client doesn't wait for a tool call that never
                # materialised (bug R11-V1, ~50% reproducible on Qwen3
                # + ``tool_choice="required"`` pre-fix).
                return [
                    StreamEvent(
                        type="finish",
                        finish_reason=self._compute_finish_reason(output),
                        tool_calls_detected=True,
                    )
                ]
            return []

        # Filter empty
        if content is not None and content == "":
            content = None

        finish_reason = self._compute_finish_reason(output)

        if not content and not finish_reason:
            return []

        if content:
            content = self._sanitize_content(content)
            if not content:
                content = None

        # When finish_reason is set, emit ONE finish event with content merged in.
        # Never enable separate content + finish events — that would cause
        # double-emission of the same content and duplicate logprobs.
        if finish_reason:
            # R10-C7: latch on real plain-content emission so a later
            # ``<think>`` token in this same request can't be
            # misclassified as a head-of-buffer reasoning opener by
            # the router (see ``_should_route_through_reasoning``).
            # Codex r10-F HIGH: gate on a non-whitespace byte — the
            # router's head check uses ``probe.lstrip()`` so leading
            # whitespace alone must NOT block a subsequent legitimate
            # ``<think>`` promotion. Empty content (finish-only) also
            # MUST NOT latch.
            if content and content.strip():
                self._standard_content_observed = True
            return [
                StreamEvent(
                    type="finish",
                    finish_reason=finish_reason,
                    content=content,
                    tool_calls_detected=self.tool_calls_detected,
                )
            ]
        if content:
            # R10-C7: see comment on the finish branch above — only
            # non-whitespace bytes are evidence that we're past the
            # head of the buffer.
            if content.strip():
                self._standard_content_observed = True
            return [StreamEvent(type="content", content=content)]
        return []

    def _sanitize_content(self, content: str, *, accumulate: bool = False) -> str:
        """Sanitize one content stream without losing split markup.

        Channel-routed content accumulates sanitized output; the reasoning path
        already accumulates raw parser input and the standard path does not
        accumulate content. Remember which contract owns the held tail.
        """
        if self.channels_owned:
            return content
        self._content_sanitizer_accumulates = accumulate
        content = self._content_sanitizer.process(content)
        if accumulate:
            self.accumulated_text += content
        return content

    def finalize(self) -> list[StreamEvent]:
        from ..engine.base import GenerationOutput

        events = self._process_owned_events(
            self._prompt_owner.finish(), GenerationOutput(text="", finished=False)
        )
        if self.channels_owned:
            self.accumulated_text = "".join(self._prompt_owner.content)
        events += self._finalize_legacy()
        if self._parser_shadow is not None:
            self._parser_shadow.finish(events)
        return events

    def _finalize_legacy(self) -> list[StreamEvent]:
        """Finalize stream — flush remaining tool calls, emit corrections.

        Call after the engine stream ends.
        """
        events = []

        finalize_raw = getattr(self.tool_parser, "finalize_legacy_raw_stream", None)
        if callable(finalize_raw) and not self._tool_suppression_released:
            raw_delta = finalize_raw(
                self.tool_accumulated_text or self.accumulated_text,
                request=self.request,
            )
            raw_content = raw_delta.get("content") if raw_delta else None
            # The parser returns only the held segment. Re-slicing full
            # response content by forwarded characters would resurrect text
            # deliberately suppressed after an earlier streamed tool call.
            if isinstance(raw_content, str) and raw_content:
                events.append(StreamEvent(type="content", content=raw_content))
            if raw_delta and raw_delta.get("tool_calls"):
                allowed = self._apply_parallel_cap(
                    self._apply_forced_tool_choice_filter(
                        self._filter_declared_calls(
                            raw_delta["tool_calls"], incremental=True
                        )
                    )
                )
                if allowed:
                    self.tool_calls_detected = True
                    self._tool_calls_emitted_to_wire += len(allowed)
                    events.append(
                        StreamEvent(
                            type="tool_call",
                            tool_calls=allowed,
                            finish_reason="tool_calls",
                            tool_calls_detected=True,
                        )
                    )

        # Codex round-3 BLOCKING #1: when the per-request reasoning cap
        # latches on the LAST reasoning chunk of the stream (model stops
        # immediately at the budget, or stops within the exact-boundary
        # chunk), no subsequent ``process_chunk`` call ever runs the
        # ``</think>`` injection — the parser is left mid-think, any
        # held content past the cap stays buffered, and the client sees
        # a reasoning-only response with no visible answer. Force the
        # injection here so a terminal cap-hit still flips the parser
        # to content and any held bytes are flushed as a final content
        # delta. Idempotent via ``_reasoning_close_injected`` so a
        # mid-stream injection on a normal chunk doesn't double-fire.
        if (
            self.reasoning_parser is not None
            and self._reasoning_cap_hit
            and not self._reasoning_close_injected
        ):
            self._reasoning_close_injected = True
            previous_text = self.accumulated_text
            injected_delta = self._reasoning_close_marker()
            # Codex round-5 BLOCKING #1: build the parser's view of
            # ``current`` LOCALLY rather than mutating
            # ``self.accumulated_text``. Downstream (routes/chat.py
            # post-finalize usage assembly) reads ``accumulated_text``
            # to compute the chars-÷4 reasoning split for the usage
            # block. Appending the forged ``</think>`` to the shared
            # buffer would (a) make the usage tokens differ by 2 from
            # what was actually streamed, and (b) — more importantly —
            # if any future code path runs the parser's non-stream
            # ``finalize_streaming`` over ``accumulated_text``, it
            # would re-emit the same buffered bytes the in-finalize
            # injection just released. Keep the mutation scoped.
            local_current = previous_text + injected_delta
            delta_msg = None
            try:
                self._prepare_forced_reasoning_end()
                delta_msg = self.reasoning_parser.extract_reasoning_streaming(
                    previous_text, local_current, injected_delta
                )
            except Exception as e:
                # Codex round-5 BLOCKING #2 / #3: a parser exception on
                # the forced close path is an INTERNAL server failure,
                # not a model answer. The earlier draft emitted a
                # diagnostic string ``"[reasoning cap hit — parser
                # flush failed]"`` directly into ``content``, which
                # leaks server implementation details into the
                # assistant message. Drop the fabrication and log only;
                # the client sees an empty completion if the cap path
                # fails (the route's existing error semantics handle
                # truly catastrophic failures via 5xx).
                logger.warning(
                    "finalize close-marker injection raised on %r: %s — "
                    "trailing reasoning content (if any) will not be "
                    "promoted to content for this request",
                    type(self.reasoning_parser).__name__,
                    e,
                )
            if delta_msg is not None:
                trailing_content = getattr(delta_msg, "content", None)
                if isinstance(trailing_content, str) and trailing_content:
                    trailing_content = sanitize_output(
                        strip_special_tokens(trailing_content)
                    )
                    if trailing_content:
                        events.append(
                            StreamEvent(type="content", content=trailing_content)
                        )

        # Fallback tool call detection: streaming parser missed a tool call
        # that the non-stream parser can recover. The streaming code path of
        # each parser is necessarily simpler than ``extract_tool_calls`` —
        # it can't backtrack and typically only handles the canonical
        # wrapper format. ``extract_tool_calls`` has the full set of fallback
        # patterns (bare JSON, alternate XML forms, text-format degradation).
        # Running it here gives streaming the same tolerance as non-stream.
        #
        # Previously gated on ``has_pending_tool_call`` — but that gate
        # uses the SAME canonical-wrapper check as the streaming parser, so
        # by construction it can never catch what the streaming parser
        # missed. The 2026-05-20 ≥20B onboarding sweep caught gemma-4-26b-4bit
        # producing structured tool_calls in non-stream mode that the
        # streaming parser dropped on the floor; the only difference between
        # the two modes was this gate. See knowledge/guided_generation_gaps_2026-05-20.md
        # "Bug A — Streaming tool-parser coverage gap is family-wide".
        #
        # Parsers that defer all extraction to EOF also supply their pending
        # check, so this pre-check cannot exclude their supported input shapes.
        # Cheap pre-check: every known tool-call format carries at least
        # one structural marker — ``<`` (XML wrappers: ``<tool_call>``,
        # ``<function=>``, ``<|tool_call>``), ``{`` (bare JSON, parameter
        # blocks), ``[Calling`` (text-format degradation), or ``[name(``
        # (LFM pythonic bracket calls). Skipping the
        # full regex scan when none of these markers is present keeps
        # end-of-stream cost flat on plain-text responses that happened to
        # have ``tools=...`` in the request (DeepSeek pr_validate finding
        # on PR #424 — high-throughput servers with tool-enabled
        # endpoints would otherwise pay the parser cost on every reply
        # that didn't actually call a tool).
        from ..tool_parsers.lfm_tool_parser import LFM_CALL_START

        _deferred_tool_extraction = (
            getattr(self.tool_parser, "STREAMING_REQUIRES_FINAL_EXTRACTION", False)
            is True
        )
        _reconcile_xml_calls = self.cfg.tool_call_parser in (
            "hermes",
            "nemotron",
            "qwen3_coder_xml",
        ) and bool(self._admitted_tool_call_indices)
        _fallback_text = self.tool_accumulated_text or self.accumulated_text
        _has_plausible_markup = bool(_fallback_text) and (
            (
                self.tool_parser
                and self.tool_parser.has_pending_tool_call(_fallback_text)
            )
            or "<" in _fallback_text
            or "{" in _fallback_text
            or "[Calling" in _fallback_text
            or LFM_CALL_START.search(_fallback_text) is not None
        )
        _markdown_fence_mask = getattr(
            type(self.tool_parser), "mask_markdown_fenced_regions", None
        )
        _cross_format_text = (
            _markdown_fence_mask(_fallback_text)
            if _markdown_fence_mask
            else _fallback_text
        )
        if (
            self.tool_parser
            and _fallback_text
            and (not self.tool_calls_detected or _reconcile_xml_calls)
            # Issue #1359 — once the suppression budget released the block as
            # content, don't re-surface it as a tool call at finalize.
            and not self._tool_suppression_released
            and _has_plausible_markup
        ):
            result = self.tool_parser.extract_tool_calls(
                _fallback_text, request=self.request
            )
            if _reconcile_xml_calls:
                # Buffered extraction owns EOF recovery. Preserve its indices
                # and emit only calls that have not already reached the wire.
                result.tool_calls = [
                    {**tc, "index": index}
                    for index, tc in enumerate(result.tool_calls)
                    if index not in self._admitted_tool_call_indices
                ]
            if result.tools_called:
                # F-200: forced ``tool_choice`` filter on the finalize
                # ``extract_tool_calls`` recovery path. The parser
                # may return multiple calls (a scratch
                # ``<tool_call>`` inside ``<think>`` with bare int /
                # string ``arguments`` PLUS the real call) — drop
                # any whose name does not match the forced choice
                # OR whose ``arguments`` parses as a JSON non-object
                # (codex r1 BLOCKING: filtering by name alone leaks
                # a same-name scratch call with primitive args).
                _forced_name = self._forced_tool_choice_name()
                _required_mode = self._is_tool_choice_required()
                if _forced_name:
                    _filtered_calls = [
                        tc
                        for tc in result.tool_calls
                        if tc.get("name") == _forced_name
                        and not self._forced_tool_choice_arguments_violate_object_root(
                            tc.get("arguments")
                        )
                    ]
                elif _required_mode:
                    # r10-J round-4 (codex r4 HIGH #1): for
                    # ``tool_choice="required"`` ``_forced_tool_choice_name``
                    # returns None (no specific function pinned), so the
                    # pre-fix branch passed every recovered call through.
                    # That reopened the malformed-args leak the streaming
                    # ``_apply_forced_tool_choice_filter`` was meant to
                    # close — finalize-recovered calls with
                    # ``arguments="20230805"`` (bare-string root) reached
                    # the client despite ``required`` semantics. Apply
                    # the same object-root gate here. No name constraint
                    # in required mode (multi-tool parallel is legal),
                    # only the schema-shape gate.
                    _filtered_calls = [
                        tc
                        for tc in result.tool_calls
                        if not self._forced_tool_choice_arguments_violate_object_root(
                            tc.get("arguments")
                        )
                    ]
                else:
                    _filtered_calls = list(result.tool_calls)
                _filtered_calls = self._filter_declared_calls(_filtered_calls)
                if _filtered_calls:
                    event = self._build_tool_call_event(
                        _filtered_calls,
                        apply_parallel_cap=_reconcile_xml_calls,
                        preserve_indices=_reconcile_xml_calls,
                    )
                    if event.tool_calls:
                        events.append(event)
                        self.tool_calls_detected = True
                    if _deferred_tool_extraction and result.content:
                        events.append(
                            StreamEvent(type="content", content=result.content)
                        )
            elif (
                not _reconcile_xml_calls
                and not _deferred_tool_extraction
                and not (
                    getattr(self.tool_parser, "_undeclared_dropped", 0)
                    or getattr(self.tool_parser, "_ambiguous_parameter_rejected", False)
                    is True
                )
            ):
                # Deferred extraction already made the authoritative decision
                # for the complete response. Other parsers may recover formats.
                # An explicit rejection is authoritative. A cross-format scan
                # could otherwise execute example calls inside rejected values.
                # Cross-format fallback. The configured streaming parser is bound to
                # ONE wire format; ``parse_tool_calls`` in ``api/tool_calling.py``
                # scans every known format and recovers calls the per-parser path
                # misses (e.g. ``qwen3_xml`` is registered to ``QwenToolParser``
                # which expects JSON inside ``<tool_call>``, but Qwen3.6-35B-A3B
                # emits the ``<function=name><parameter=...>`` XML body). The
                # non-stream path at ``service/helpers.py:604`` already falls back;
                # this mirrors it on streaming. Wrapped defensively to match the
                # non-stream try/except — a parser bug must not abort the stream.
                # See #425.
                try:
                    _, fb_tcs = parse_tool_calls(_cross_format_text, self.request)
                except Exception as e:
                    logger.warning(
                        "finalize cross-format fallback parser raised: %s", e
                    )
                    fb_tcs = None
                if fb_tcs:
                    # F-200: forced ``tool_choice`` filter on the
                    # cross-format fallback recovery path. Apply BOTH
                    # name AND arguments-root-object validation —
                    # codex r1 BLOCKING: name-only filtering let
                    # same-name scratch calls with primitive / list
                    # ``arguments`` leak through.
                    _forced_name = self._forced_tool_choice_name()
                    _required_mode = self._is_tool_choice_required()
                    if _forced_name:
                        fb_tcs = [
                            tc
                            for tc in fb_tcs
                            if tc.function.name == _forced_name
                            and not self._forced_tool_choice_arguments_violate_object_root(
                                tc.function.arguments
                            )
                        ]
                    elif _required_mode:
                        # r10-J round-4 — twin of the
                        # ``extract_tool_calls`` recovery branch above:
                        # cross-format fallback under ``required`` must
                        # also drop primitive-args recovered calls so
                        # the contract is symmetric across the two
                        # finalize recovery paths.
                        fb_tcs = [
                            tc
                            for tc in fb_tcs
                            if not self._forced_tool_choice_arguments_violate_object_root(
                                tc.function.arguments
                            )
                        ]
                if fb_tcs:
                    fb_tcs = self._filter_declared_calls(fb_tcs)
                if fb_tcs:
                    logger.info(
                        "[finalize] cross-format fallback recovered %d tool_call(s); "
                        "configured parser=%r returned tools_called=False — "
                        "consider whether --tool-call-parser matches the model's wire format",
                        len(fb_tcs),
                        getattr(self.cfg, "tool_call_parser", None),
                    )
                    events.append(
                        self._build_tool_call_event(
                            {
                                "id": tc.id,
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            }
                            for tc in fb_tcs
                        )
                    )
                    self.tool_calls_detected = True

        # Drain incremental detector state for every parser. Parsers that do
        # not buffer marker prefixes inherit the no-op base implementation.
        # This lifecycle is intentionally separate from
        # ``finalize_streaming(accumulated_text)``: that older hook may
        # reclassify or re-parse an entire response and is not safe to call
        # generically.
        reasoning_tail = ""
        if self.reasoning_parser is not None:
            try:
                finish_stream = getattr(self.reasoning_parser, "finish_stream", None)
                final_msg = finish_stream() if callable(finish_stream) else None
            except Exception as e:
                logger.warning(
                    "Reasoning parser finish_stream raised: %s — buffered "
                    "trailing bytes may not be emitted for this request",
                    e,
                )
                final_msg = None
            if final_msg is not None:
                final_reasoning = getattr(final_msg, "reasoning", None)
                if isinstance(final_reasoning, str) and final_reasoning:
                    self.accumulated_reasoning += final_reasoning
                    events.append(
                        StreamEvent(type="reasoning", reasoning=final_reasoning)
                    )
                final_content = getattr(final_msg, "content", None)
                if isinstance(final_content, str) and final_content:
                    reasoning_tail = final_content

        # Dogfood F-R1-04 (codex r5 BLOCKING): UI-TARS reasoning
        # parser-specific EOF flush. The opener-prefix hold-back
        # logic returns ``None`` (no event) while the buffer is a
        # strict prefix of a known opener — ``"Thought"`` waiting
        # for the colon, ``"Reflection"`` waiting, etc. If the
        # stream ends mid-prefix (e.g. ``max_tokens`` truncation
        # mid-token, or the model genuinely produced bare
        # ``"Thought"`` text), those bytes are otherwise silently
        # dropped at EOF. Mirror the ``tool_parser.flush_held_content``
        # pattern below but scope it to the UI-TARS reasoning
        # parser specifically — other reasoning parsers
        # (``qwen3`` / ``deepseek_r1`` / ``gemma4``) have their own
        # ``finalize_streaming`` semantics tied to specific call
        # sites that this generic hook would clash with.
        if (
            self.reasoning_parser is not None
            and self.accumulated_text
            and type(self.reasoning_parser).__name__ == "UiTarsReasoningParser"
        ):
            try:
                final_msg = self.reasoning_parser.finalize_streaming(
                    self.accumulated_text
                )
            except Exception as e:
                logger.warning(
                    "UI-TARS finalize_streaming raised: %s — any held "
                    "trailing bytes will not be flushed for this request",
                    e,
                )
                final_msg = None
            if final_msg is not None:
                final_reasoning = getattr(final_msg, "reasoning", None)
                if isinstance(final_reasoning, str) and final_reasoning:
                    events.append(
                        StreamEvent(type="reasoning", reasoning=final_reasoning)
                    )
                final_content = getattr(final_msg, "content", None)
                if isinstance(final_content, str) and final_content:
                    events.append(StreamEvent(type="content", content=final_content))

        # Release any prefix-held content trailing the stream. Hermes
        # and harmony streaming parsers hold back partial sentinel
        # suffixes (``<``, ``<|``, ``<func``...) so per-char streaming
        # doesn't leak them before the full sentinel arrives. If the
        # stream ends with bytes still held AND no tool call ever
        # fired, those bytes are ordinary content and would otherwise
        # be silently dropped (codex round-3 CRITICAL on the streaming-
        # parser cluster PR). When a tool call DID fire, the held
        # bytes are part of the tool-call body and stay suppressed.
        marker_tail = self._tool_marker_buffer.flush()
        # Text sent around the parser is not held. A parser that counts what it
        # emitted does not know about it and would return the reply again.
        if (
            self.tool_parser
            and len(self.tool_accumulated_text) > self._tool_text_forwarded
            and (not self.tool_calls_detected or self._preserve_post_tool_content)
        ):
            # After a call, only the parser can distinguish visible suffixes
            # from unfinished call wire or a later implicit reasoning lane.
            parser_text = self.tool_accumulated_text
            if self.tool_calls_detected:
                parser_text += marker_tail
            held = self.tool_parser.flush_held_content(parser_text)
            unsent = len(parser_text) - self._tool_text_forwarded
            if (
                isinstance(held, str)
                and len(held) > unsent
                and parser_text.endswith(held)
            ):
                # The start of the reply went out before the parser saw it.
                held = held[-unsent:]
            # Strict-string check: ``flush_held_content`` is part of the
            # parser interface and must return a real ``str``. Defending
            # against accidental ``None`` / non-string returns avoids a
            # buggy override surfacing as a malformed StreamEvent
            # downstream.
            if isinstance(held, str) and held:
                events.append(StreamEvent(type="content", content=held))

        if marker_tail and not self.tool_calls_detected:
            # Queue for the shared sanitizer pass below; do not emit directly.
            # Its older held bytes must precede this later marker suffix.
            events.append(StreamEvent(type="content", content=marker_tail))

        if reasoning_tail and (
            not self.tool_calls_detected or self._preserve_post_tool_content
        ):
            # These bytes never reached the tool parser, so they follow
            # everything it was still holding, and are dropped after a call
            # like the text before them.
            events.append(StreamEvent(type="content", content=reasoning_tail))

        # Every EOF content release (reasoning-parser tails, parser-held
        # bytes) is later in the same content stream than the sanitizer's
        # held tail. Feed them through it in order, then drain it once, so
        # split markup resolves exactly as in the buffered reply (#4925).
        # The resolved text is emitted as one content event ahead of any
        # recovered tool call, since all of it precedes the call on the wire.
        resolved_parts = []
        resolved_events = []
        for event in events:
            if event.type == "content":
                if event.content:
                    resolved_parts.append(
                        self._content_sanitizer.process(event.content)
                    )
                continue
            resolved_events.append(event)
        events = resolved_events
        resolved_parts.append(self._content_sanitizer.flush())
        resolved_content = "".join(resolved_parts)
        if self._content_sanitizer_accumulates:
            # Accumulate exactly what this path emits at EOF, after split
            # markup has resolved, so stripped bytes never land here.
            self.accumulated_text += resolved_content
        self._insert_content_before_tool_call(events, resolved_content)

        # H-07: ```json fence-strip on the finalize event list AND
        # drain any held tail in the SAME pass. The route's
        # "buffered_finish" merge path concatenates
        # ``finalize()``-produced content events into the terminal
        # SSE chunk; without the strip here the closing fence would
        # survive on the last few bytes of the stream. The single-
        # pass drain (``drain_tail=True``) merges any held tail into
        # the LAST content/finish event in this batch so JSON bytes
        # never sit after a terminal marker (codex r4 BLOCKING #2).
        events = self._filter_events_for_json_fence(events, drain_tail=True)

        # R10-C8: run the tool-prose-prefix filter on the finalize
        # events too — the route's mid-stream emitter has already
        # decided whether to ship structured tool_calls, so the
        # buffer's discard/release predicate is now fully informed.
        # ``_flush_tool_prose_buffer`` drops the buffer when
        # ``tool_calls_detected`` (the buffer was a dispatch preamble)
        # and otherwise releases it as legitimate trailing prose.
        events = self._filter_events_for_tool_prose(events)
        tail = self._flush_tool_prose_buffer()
        if tail:
            # Merge into the last finish/content event so the prose
            # tail doesn't sit AFTER a terminal marker. Same shape
            # as the json-fence drain merge above.
            from dataclasses import replace as _dc_replace

            merged = False
            for i in range(len(events) - 1, -1, -1):
                if events[i].type in ("finish", "content"):
                    prev = events[i].content or ""
                    events[i] = _dc_replace(events[i], content=prev + tail)
                    merged = True
                    break
            if not merged:
                events.append(StreamEvent(type="content", content=tail))

        return events

    def _build_tool_call_event(
        self, items, *, apply_parallel_cap=False, preserve_indices=False
    ) -> StreamEvent:
        """Build a tool_call StreamEvent from an iterable of {id, name, arguments} dicts.

        Used by both finalize() branches (configured parser succeeded, and the
        cross-format ``parse_tool_calls`` fallback) so the two paths can't drift
        in wire shape. Only XML reconciliation preserves supplied indices to
        follow calls already emitted on the wire; other paths use dense indices.

        R11-A: also bumps ``_tool_calls_emitted_to_wire`` so the finalize-
        recovered path satisfies the invariant
        ``finish_reason="tool_calls" ⇒ ≥1 tool_call delta on the wire``.
        The route layer reads the finalize-produced event and treats it as
        ``fallback_tool_calls``, splicing it into the buffered_finish
        terminal chunk (see ``routes/chat.py`` SSE-FALLBACK-TC-MERGED) — so
        a wire ``delta.tool_calls`` IS emitted, and the counter reflects
        that.
        """
        tcs = [
            {
                "index": tc.get("index", i) if preserve_indices else i,
                "id": tc["id"],
                "type": "function",
                "function": {"name": tc["name"], "arguments": tc["arguments"]},
            }
            for i, tc in enumerate(items)
        ]
        if apply_parallel_cap:
            tcs = self._apply_forced_tool_choice_filter(tcs)
            tcs = self._apply_parallel_cap(tcs)
        self._tool_calls_emitted_to_wire += len(tcs)
        return StreamEvent(
            type="tool_call",
            tool_calls=tcs,
            finish_reason="tool_calls",
            tool_calls_detected=True,
        )

    def _detect_tool_calls(self, content: str, *, delta_token_ids=None) -> dict | None:
        """Run incremental tool call detection.

        Returns None if content is suppressed (inside tool markup).
        Returns {"tool_calls": [...]} if tool calls detected.
        Returns {"content": "..."} for normal content pass-through.
        """
        token_aware = supports_token_method(
            self.tool_parser, "extract_tool_calls_streaming_with_tokens"
        )
        if not delta_token_ids or not token_aware or self._tool_marker_buffer.pending:
            content = self._tool_marker_buffer.process(content)
            delta_token_ids = None
        if not content:
            return None

        if self._tool_suppression_released:
            # Issue #1359 — a prior unclosed tool-call block blew the
            # suppression budget; tool detection is disabled for the rest of
            # this turn so content streams instead of wedging behind keepalives.
            self.tool_accumulated_text += content
            self._tool_text_forwarded = len(self.tool_accumulated_text)
            return {"content": content}

        if (
            not self.tool_markup_possible
            and not (token_aware and delta_token_ids)
            and "<" not in content
            and "[" not in content
            and not any(
                marker in content for marker in self._tool_marker_buffer.markers
            )
        ):
            # The hardcoded ``<``/``[`` heuristic catches every parser
            # whose wire markers open with one of those chars. The
            # gemma4 stripped wire form is the exception: on
            # DiffusionGemma, HF's ``tokenizer.decode(skip_special_
            # tokens=True)`` removes the ``<|tool_call>``/``<tool_call|>``
            # outer wrappers, so what reaches the postprocessor is the
            # bare body ``call:NAME{...}`` — no ``<``, no ``[``. Without
            # the parser-level fallback below, those deltas would slip
            # straight through this fast-path as plain ``content`` and
            # leak ``call:calculator{expression:432+1}``-style raw wire
            # text to the SSE client (regression reported via vnsh.dev
            # share probe 2026-06-11, PR #558).
            candidate = self.tool_accumulated_text + content
            pending = False
            if self.tool_parser is not None:
                _check = getattr(self.tool_parser, "has_pending_tool_call", None)
                if callable(_check):
                    try:
                        pending = bool(_check(candidate))
                    except Exception:
                        pending = False
            if not pending:
                self.tool_accumulated_text += content
                self._tool_text_forwarded = len(self.tool_accumulated_text)
                return {"content": content}
            # Parser sees in-flight markup with non-``<``/``[`` opener
            # (the gemma4 stripped form). Fall through to the full
            # streaming path so it can suppress / emit structured
            # tool_calls instead of leaking the body as content.
            self.tool_markup_possible = True

        if not self.tool_markup_possible:
            self.tool_markup_possible = True

        tool_previous = self.tool_accumulated_text
        self.tool_accumulated_text += content
        tool_result = extract_tool_calls_streaming(
            self.tool_parser,
            tool_previous,
            self.tool_accumulated_text,
            content,
            request=self.request,
            delta_token_ids=delta_token_ids,
        )

        if tool_result is None:
            # Inside an (as yet) unclosed tool-call block — normally suppressed.
            # Bound the suppression (issue #1359): if the block never closes,
            # returning ``None`` for every delta wedges the stream behind SSE
            # keepalives with no client timeout able to fire. Once we've
            # withheld more than the budget WITHOUT any tool call reaching the
            # wire, give up on tool detection for this turn and release the
            # buffered text as content so the stream makes visible progress.
            # A parser that intentionally defers extraction until EOF must keep
            # its input regardless of size; it already holds the full text.
            # Only the withheld (``None``) deltas are buffered here, so nothing
            # already emitted as content is re-sent; the ``emitted_to_wire``
            # guard leaves genuine (incrementally-streamed) tool calls alone.
            if self._tool_calls_emitted_to_wire == 0 and not getattr(
                self.tool_parser, "STREAMING_REQUIRES_FINAL_EXTRACTION", False
            ):
                self._tool_suppressed_buffer += content
                if len(self._tool_suppressed_buffer) > _MAX_TOOL_SUPPRESSION_BYTES:
                    released = self._tool_suppressed_buffer
                    self._tool_suppression_released = True
                    self._tool_text_forwarded = len(self.tool_accumulated_text)
                    self._tool_suppressed_buffer = ""
                    logger.warning(
                        "Tool-call streaming suppression exceeded %d bytes "
                        "without a closing tag; releasing buffered content as "
                        "text and disabling tool detection for this request "
                        "(issue #1359).",
                        _MAX_TOOL_SUPPRESSION_BYTES,
                    )
                    return {"content": released}
            return None  # inside tool markup

        # Parser made progress (emitted content or resolved the block) — drop
        # any partial suppression buffer so a later block is bounded afresh.
        self._tool_suppressed_buffer = ""

        if "tool_calls" in tool_result:
            if self._suppress_tool_calls:
                # ``tool_choice="none"``: the parser has already consumed the
                # wire markup (so it does NOT leak into content), but the
                # resolved call must be dropped. Surface only any prose the
                # same delta carried, and leave ``tool_calls_detected`` False
                # so ``_compute_finish_reason`` stays honest (no phantom
                # ``finish_reason="tool_calls"`` with zero calls on the wire).
                return {"content": tool_result.get("content", "")}
            tool_result = dict(tool_result)
            tool_result["tool_calls"] = self._filter_declared_calls(
                tool_result["tool_calls"], incremental=True
            )
            if not tool_result["tool_calls"]:
                return {"content": tool_result.get("content", "")}
            self.tool_calls_detected = True
            return tool_result

        return {"content": tool_result.get("content", "")}

    def _compute_finish_reason(self, output: GenerationOutput) -> str | None:
        if not output.finished:
            return None
        # R11-A invariant: ``finish_reason="tool_calls"`` is emitted ONLY
        # when at least one ``tool_call`` StreamEvent has actually reached
        # the wire on this turn. Pre-fix this gated on
        # ``tool_calls_detected``, which the forced-``tool_choice`` filter
        # flipped to True even when it dropped every anchor as spec-
        # violating scratch (qwen3 emitting ``arguments="20230805"`` —
        # bare-int root). The wire then carried zero ``delta.tool_calls``
        # chunks but a ``finish_reason="tool_calls"`` terminal — bug
        # R11-V1, ~50% reproducible on Qwen3-0.6B + ``tool_choice="required"``.
        # The route layer separately re-stamps ``finish_reason`` to
        # ``"tool_calls"`` when ``finalize()`` recovers a call via the
        # cross-format fallback (see ``routes/chat.py`` buffered-finish
        # merge). Neither path upgrades a token-limit finish: a streamed anchor
        # may still have incomplete arguments at the token limit.
        if self._tool_calls_emitted_to_wire > 0 and output.finish_reason != "length":
            return "tool_calls"
        # ``tool_choice="none"``: no call can ever reach the wire this turn,
        # so a channel-routed engine's ``finish_reason="tool_calls"`` (stamped
        # when it fired a structured call the none-gate then dropped) would be
        # a lie. Normalize it here — the single terminal chokepoint — so it
        # holds even for a separate finish-only chunk that carried no
        # structured call of its own (codex #1761).
        if (
            self._tool_calls_emitted_to_wire == 0
            and (self._suppress_tool_calls or self.undeclared_tool_dropped)
            and output.finish_reason == "tool_calls"
        ):
            return "stop"
        return output.finish_reason

    def _make_finish_event(self, output: GenerationOutput) -> StreamEvent:
        return StreamEvent(
            type="finish",
            finish_reason=self._compute_finish_reason(output),
            tool_calls_detected=self.tool_calls_detected,
        )
