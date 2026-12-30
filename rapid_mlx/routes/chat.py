# SPDX-License-Identifier: Apache-2.0
"""Chat completion endpoints — /v1/chat/completions."""

import asyncio
import gc
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Coroutine
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from rapid_mlx.tool_call_diagnostics import (
    current_rejected_tool_calls,
    observe_tool_rejections,
)

from .._env import env_falsey
from ..api.errors import CHAT_RESPONSE_FORMAT_PARAM, GuidedGenerationCancelledError
from ..api.models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChoiceLogProbs,
    PromptTokensDetails,
    TokenLogProb,
    Usage,
)
from ..api.protocol_mapping import is_cancellation_finish_reason
from ..api.response_format_metrics import (
    incr_strict_repair_attempt,
    incr_strict_repair_skipped_context_overflow,
    incr_strict_repair_success,
    incr_strict_request,
    incr_strict_violation,
)
from ..api.strict_json_schema import (
    build_repair_messages,
    build_violation_envelope,
    repair_retry_enabled,
    strict_enforcement_enabled,
    validate_and_envelope,
)
from ..api.tool_calling import (
    build_json_system_prompt,
    check_schema_validity,
    convert_tools_for_template,
    extract_json_schema_for_guided,
    is_strict_json_schema,
    nonstrict_json_schema_boundary_error,
    parse_json_output,
    validate_output_against_schema,
)
from ..api.utils import (
    MEDIA_CONTENT_TYPES,
    UnsupportedContentBlockError,
    clean_output_text,
    decode_inline_tool_call_arguments,
    extract_json_from_response,
    extract_multimodal_content,
    sanitize_content_for_stream,
    sanitize_output,
    sanitize_reasoning_for_stream,
    strip_special_tokens,
    strip_thinking_tags,
    validate_content_blocks_for_capabilities,
)
from ..config import get_config
from ..engine import GenerationOutput
from ..errors import BackpressureError
from ..middleware.auth import check_rate_limit, verify_api_key
from ..middleware.lan_inference import is_loopback_peer
from ..parsing.prompt_owner import served_model_identity, split_buffered
from ..prompt_token_reuse import RequestPromptTokens, run_prompt_work
from ..request import (
    ClientRequestError,
    InferenceAbortedError,
    inference_aborted_http_exception,
    is_batch_cap_error,
    is_chat_template_error,
    is_media_input_error,
)
from ..response_cache import (
    UNCACHEABLE,
    get_response_cache,
    is_deterministic,
    make_cache_key,
)
from ..service.helpers import (
    _TOOL_USE_REQUIRED_SUFFIX,
    _TOOL_USE_SYSTEM_SUFFIX,
    SSE_RESPONSE_HEADERS,
    _aggregate_generation_attempts,
    _append_tool_use_suffix,
    _build_prompt_with_thinking_compat,
    _build_response_metrics,
    _build_usage,
    _check_admission_or_503,
    _clean_final_content_tool_envelope,
    _consume_guided_lifecycle_cancel,
    _disconnect_guard,
    _effective_enable_thinking,
    _extract_streaming_token_logprobs,
    _finalize_content_and_reasoning,
    _inject_json_instruction,
    _is_preheader_admission_error,
    _is_structured_output_requested,
    _maybe_pin_system_prompt,
    _OwnedStreamingResponse,
    _parse_tool_calls_with_parser,
    _preflight_stream,
    _raise_lifecycle_cancel_or_reraise,
    _release_admission_unless_committed,
    _release_primary_request_unless_committed,
    _rescue_silent_drop_from_reasoning,
    _resolve_enable_thinking,
    _resolve_max_tokens,
    _resolve_model_name,
    _resolve_temperature,
    _resolve_top_p,
    _scan_messages_for_lone_surrogates,
    _should_start_in_thinking,
    _stream_admission_event,
    _tool_use_required_named_suffix,
    _uses_deepseek_v4_reasoning,
    _validate_model_name,
    _validate_response_format,
    _validate_tool_call_params,
    _wait_with_disconnect,
    _was_undeclared_tool_dropped,
    build_extended_sampling_kwargs,
    context_overflow_from_client_error,
    context_overflow_from_guided_limit,
    context_overflow_from_memory_error,
    context_window_exhausted,
    dry_sampling_kwargs,
    enable_thinking_warning_header,
    enforce_context_length,
    enforce_context_length_for_messages,
    ensure_engine_ready,
    get_engine,
    get_model_max_context,
    maybe_apply_default_reasoning_effort,
    maybe_apply_reasoning_effort,
    maybe_auto_disable_thinking_for_casual_chat,
    maybe_auto_disable_thinking_for_tools,
    prompt_compression_headers,
    reasoning_stop_scope_kwargs,
    repair_messages_fit_context,
    served_chat_template,
)

logger = logging.getLogger(__name__)


def _record_nonstream_failure(
    raw_request, served_telemetry_id: str | None, error_class: str
) -> None:
    """Count one failed non-streaming chat completion under a fixed class.

    For failures the route raises itself as an ``HTTPException`` (which the
    generic handler re-raises uncounted), e.g. the strict-schema 502s.
    """
    from rapid_mlx.telemetry import inference as _telemetry_inference

    caller_agent, caller_client = _telemetry_inference.request_caller_headers(
        raw_request
    )
    _telemetry_inference.emit_completed_request(
        model=served_telemetry_id or "<custom>",
        endpoint="/v1/chat/completions",
        caller_agent=caller_agent,
        caller_client=caller_client,
        result="failed",
        error_class=error_class,
    )


def _new_stream_request_id() -> str:
    """Return an unguessable public identity suitable for scheduler admission."""

    return f"chatcmpl-{uuid.uuid4().hex}"


# Shared output guard: accept the longest tool name admitted by any route.
_SAFE_DEEPSEEK_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

router = APIRouter()


def _tool_call_name(tc) -> str | None:
    """Extract the function name from a tool_call entry regardless of
    shape. Three real shapes seen in production:

    1. Pydantic ``ToolCall`` — ``tc.function.name``. Text-parser path.
    2. Wrapped dict — ``{"function": {"name": ...}}``. Anthropic
       passthrough and engine structured passthrough through
       ``_parse_tool_calls_with_parser``.
    3. Flat dict — ``{"name": ..., "arguments": ...}``. Raw engine
       ``GenerationOutput.tool_calls`` shape (Harmony StreamableParser
       output before wrapping). Surfaces in tests/fixtures and any
       downstream that forwards engine output directly.

    PR #518 round-2 codex BLOCKING added shapes 1+2; round-3 BLOCKING
    added shape 3 (the round-2 widening missed it, even though the
    same PR's test fixture emits exactly that shape).
    """
    if isinstance(tc, dict):
        fn = tc.get("function")
        if isinstance(fn, dict):
            return fn.get("name")
        if fn is not None:
            return getattr(fn, "name", None)
        # Flat shape — no ``function`` wrapper.
        return tc.get("name")
    fn = getattr(tc, "function", None)
    if isinstance(fn, dict):
        return fn.get("name")
    if fn is not None:
        return getattr(fn, "name", None)
    # Flat attr-shape — no ``function`` attribute.
    return getattr(tc, "name", None)


def _forced_tool_call_prefix(parser_name: str | None, function_name: str) -> str | None:
    """Build the assistant-turn prefix string that the model continues
    when ``tool_choice`` forces a named function.

    Returns ``None`` for parsers where prefix injection isn't a known
    win (e.g. channel-routed harmony / gemma4: those publish tool calls
    via the OutputRouter's tool-call channel directly, so the model
    already produces a structured call when prompted — and pre-pending
    the wire opener would actually CONFUSE the channel state machine).
    For parser-only families (hermes / qwen3coder / llama / kimi /
    glm47 / mistral / minimax / deepseek / nemotron / xlam / functionary)
    the wire opener is unambiguous; insert ``<tool_call>\\n{"name":
    "X", "arguments":`` so the model continues with the arguments object
    and the closer.

    This is the OpenAI ``tool_choice`` forced-function lever — pure
    prefix injection, parser-shape-agnostic of the underlying alias.
    """
    if not function_name:
        return None
    # Verified parsers that explicitly recognise the hermes ``<tool_call>``
    # JSON-body wire shape in their primary path (both non-streaming
    # ``extract_tool_calls`` regex AND the streaming state-machine
    # sentinel set). Each one's source was audited against this opener
    # before being added:
    #   - ``hermes`` (rapid_mlx/tool_parsers/hermes_tool_parser.py):
    #     ``TOOL_CALL_PATTERN = <tool_call>{JSON}</tool_call>``;
    #     ``_STREAMING_SENTINELS = ("<tool_call>", "<function=")``
    #
    # Parsers EXCLUDED on purpose because their primary wire is NOT
    # the JSON ``<tool_call>`` body shape — even when the OPENER
    # matches, the body shape conflicts with the parser's
    # expectations (codex r1 + r3 P2 on this PR):
    #   - ``qwen3coder`` / ``qwen3_coder_xml`` — same ``<tool_call>``
    #     opener but the body uses XML ``<function=NAME>...`` markers,
    #     NOT JSON. ``Qwen3CoderToolParser.extract_tool_calls`` looks
    #     for ``<function=`` after the opener and would miss a JSON
    #     body entirely.
    #   - ``minimax``  → ``<minimax:tool_call>`` / ``<invoke name="...">``
    #   - ``mistral``  → ``[TOOL_CALLS]``
    #   - ``deepseek`` → ``<｜tool▁calls▁begin｜>``
    #   - ``llama``    → ``<|python_tag|>`` / bare JSON (its own opener)
    #   - ``kimi``     → ``<|tool_calls_section_begin|>``
    #   - ``glm47``    → ``<tool_call>...<arg_key>...</arg_value>``
    #     (XML body, NOT JSON — same body-shape conflict as
    #     qwen3coder above)
    #   - ``granite``, ``xlam``, ``functionary``, ``nemotron``,
    #     ``seed_oss`` — distinct wire formats; defer to the
    #     post-parse synthesis fallback rather than risk a wrong
    #     opener.
    _verified_json_tool_call_parsers = {
        "hermes",
    }
    if parser_name in _verified_json_tool_call_parsers:
        # JSON envelope opener — model continues with the arguments
        # object body. Leave a trailing space so the model picks up
        # immediately with ``{...}``.
        #
        # ``json.dumps(function_name)`` escapes any quoted / backslash /
        # control character in the function name so a hostile tool
        # spec (``{"name": "x\\\\\\", \\"arguments\\": ..."}``) cannot
        # corrupt the wire envelope or inject extra fields. Codex r4
        # BLOCKING — direct f-string interpolation was vulnerable.
        return f'<tool_call>\n{{"name": {json.dumps(function_name)}, "arguments": '
    # D-TOOLCHOICE-R1 T2 / R12-5: DeepSeek-V3.1 parser uses the
    # thinking-channel wire
    # ``<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{json}<｜tool▁call▁end｜><｜tool▁calls▁end｜>``.
    # Pre 0.8.3, this family fell through to ``None`` here — so
    # ``tool_choice="required"`` with a single tool only ever produced
    # the post-parse ``_synthesize_forced_tool_call`` fallback (empty
    # ``arguments="{}"``). With the prefix in place, the model picks up
    # inside the envelope and emits real arguments that
    # ``extract_tool_calls`` parses cleanly (verified by
    # ``DeepSeekV31ToolParser.extract_tool_calls`` on the assembled
    # ``<...begin>name<sep>{...}<...end>...end>`` payload).
    #
    # R12-5: ``deepseek_v31`` and ``deepseek_v3`` are now DIFFERENT
    # parsers with DIFFERENT wire shapes. Only ``deepseek_v31`` uses
    # the bare ``NAME<sep>`` body; ``deepseek_v3`` uses
    # ``function<sep>NAME\n``\`json\n{...}\n``\` and is handled by its
    # own branch below. ``deepseek`` (V2 / R1-distill) is intentionally
    # NOT listed — that parser's body shape is not auto-detected.
    if parser_name == "deepseek_v31":
        # V3.1 body: ``NAME<sep>{json}``. The model continues with the
        # arguments object and closer. The name is interpolated raw
        # because the V3.1 body is NOT JSON-bodied at this position —
        # it is a literal ``NAME<sep>`` split, so ``json.dumps`` would
        # wrap the name in quotes and break the wire.
        #
        # codex r1 BLOCKING #2: a tool name that itself contains a
        # DeepSeek envelope marker would corrupt the wire AND could
        # let a downstream parser re-interpret the suffix as an extra
        # tool call. Upstream validates names against ``request.tools``
        # but not against the wire-token set, so we gate here as
        # defense-in-depth. Hitting any marker returns ``None`` (clean
        # degradation to the post-parse synthesis fallback) rather
        # than emitting a corrupt prefix.
        if not _SAFE_DEEPSEEK_TOOL_NAME_RE.fullmatch(function_name):
            return None
        return (
            f"<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>{function_name}<｜tool▁sep｜>"
        )
    # R12-5: DeepSeek-V3 body — ``function<sep>NAME\n``\`json\n{...}\n``\`.
    # Forced-prefix opens through the envelope, the literal ``function``
    # type tag, the separator, the name, and the opening JSON fence so
    # the model picks up directly with the arguments object body. The
    # same name-safety guard as V3.1 applies (defense-in-depth against
    # marker-bearing tool names).
    if parser_name in ("deepseek_v3", "deepseek_r1_0528"):
        if not _SAFE_DEEPSEEK_TOOL_NAME_RE.fullmatch(function_name):
            return None
        return (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"
            f"function<｜tool▁sep｜>{function_name}\n```json\n"
        )
    if parser_name == "deepseek_v4_0731":
        if not _SAFE_DEEPSEEK_TOOL_NAME_RE.fullmatch(function_name):
            return None
        # V4-Flash-0731 uses the checkpoint's textual DSML envelope.  Stop
        # after the named invoke opener rather than opening a parameter: the
        # model still sees the selected tool's schema and must emit every
        # required argument itself, while it can no longer spend the entire
        # turn in a prose/reasoning preamble before choosing a tool.
        return f'<｜DSML｜tool_calls>\n<｜DSML｜invoke name="{function_name}">\n'
    # Channel-routed (harmony / gemma4) and parsers whose wire shape
    # we have NOT audited: no prefix injection. The post-parse
    # synthesis path remains as a fallback (``_synthesize_forced_tool_call``).
    return None


def _template_renders_native_xml_tool_call(engine, request, name) -> bool | None:
    """Probe the served template's assistant tool-call wire format."""
    template = served_chat_template(engine) if engine is not None else None
    if isinstance(template, dict):
        template = template.get("tool_use") or template.get("default")
    if not isinstance(template, str):
        return None
    if "<function=" not in template or "<parameter=" not in template:
        return False
    # Templates can contain inactive XML branches. Probe the rendered
    # assistant call with this request's template kwargs rather than
    # choosing a format solely from source literals.
    from jinja2 import TemplateError
    from transformers.utils.chat_template_utils import render_jinja_template

    from ..utils.chat_template import _normalize_assistant_tool_call_arguments

    probe_messages = [m.model_dump(exclude_none=True) for m in request.messages]
    probe_messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": name, "arguments": {}},
                }
            ],
        }
    )
    probe_messages = _normalize_assistant_tool_call_arguments(probe_messages)
    probe_kwargs = dict(request.chat_template_kwargs or {})
    resolved_thinking = _resolve_enable_thinking(request)
    if resolved_thinking is not None:
        probe_kwargs["enable_thinking"] = resolved_thinking
    try:
        rendered, _ = render_jinja_template(
            [probe_messages[:-1], probe_messages],
            tools=[t.model_dump(exclude_none=True) for t in request.tools],
            chat_template=template,
            **probe_kwargs,
        )
    except (TypeError, ValueError, TemplateError):
        # An unprobeable template has no verified forced wire format.
        # Let native generation choose it rather than guess JSON.
        return None
    # Inspect only bytes added by the synthetic assistant turn. A marker
    # in user/tool history cannot establish the assistant wire format.
    if len(rendered) != 2 or not rendered[1].startswith(rendered[0]):
        return None
    assistant_render = rendered[1][len(rendered[0]) :]
    return bool(
        assistant_render.rsplit("<tool_call>", 1)[-1]
        .lstrip()
        .startswith(f"<function={name}>")
    )


def _compute_forced_tool_prefix(cfg, request, engine=None) -> str | None:
    """The forced-function assistant-turn prefix for a forced/named ``tool_choice``,
    or ``None`` when the request is not a forced single/named choice or the parser
    has no audited wire opener.

    Shared by (a) the primary forced-prefix path (used when NO grammar processor is
    active) and (b) the line① reconcile path (codex r4 #3): when a reasoning gate
    engaged but its coupled generation-time budget did NOT build, the installed
    gated grammar would suppress this fallback while having no force-close to open
    the gate — the exact call-dropping regression. The reconcile discards the gate
    and RESTORES this fallback, so the computation must be callable from both sites.
    """
    if not (request.tools and getattr(request, "tool_choice", None) is not None):
        return None
    normalized = _normalize_tool_choice_for_grammar(request.tool_choice)
    _forced_name: str | None = None
    if normalized and normalized.get("mode") == "named":
        _forced_name = normalized.get("name")
    elif (
        normalized and normalized.get("mode") == "required" and len(request.tools) == 1
    ):
        # OpenAI spec: ``required`` with a single tool is unambiguous — same
        # forcing semantics as a named choice.
        _forced_name = request.tools[0].function.get("name")
    if not _forced_name:
        return None
    # A permissive parser can accept both JSON and XML, but the prefill must
    # agree with the template the model was trained to continue (#4428).
    template = served_chat_template(engine) if engine is not None else None
    if isinstance(template, dict):
        template = template.get("tool_use") or template.get("default")
    if (
        cfg.tool_call_parser in {"hermes", "nous", "qwen3_coder"}
        and isinstance(template, str)
        and "<function=" in template
        and "<parameter=" in template
    ):
        # XML names are literal wire bytes, unlike JSON-escaped names.
        if not _SAFE_DEEPSEEK_TOOL_NAME_RE.fullmatch(_forced_name):
            return None
        native_xml = _template_renders_native_xml_tool_call(
            engine, request, _forced_name
        )
        if native_xml is None:
            return None
        if native_xml:
            return f"<tool_call>\n<function={_forced_name}>\n"
    return _forced_tool_call_prefix(cfg.tool_call_parser, _forced_name)


def _normalize_tool_choice_for_grammar(tool_choice) -> dict | None:
    """Normalize an OpenAI ``tool_choice`` into a collision-safe tagged form.

    Returns ``{"mode": "required"}``, ``{"mode": "named", "name": <str>}``, or
    ``{"mode": "auto"}`` for the three constrainable modes, or ``None`` to skip
    grammar constraint entirely (``"none"`` / a malformed object form).

    WHY A TAGGED FORM (deferred codex #2 — string collision): per the OpenAI
    spec ``tool_choice`` is EITHER a string enum (``"auto" | "required" |
    "none"``) OR an object ``{"type":"function","function":{"name":...}}``. A
    tool NAME only ever appears inside the object form — never as a bare
    string. So a tool literally named ``"required"`` (or ``"auto"`` /
    ``"none"``) under ``tool_choice="auto"`` must be treated as AUTO (the tool
    stays available; the AUTO grammar lets the model choose to call it or not),
    and selecting it requires the object form
    ``{"type":"function","function":{"name":"required"}}``. Discriminating on
    SHAPE here — bare string vs object — before any comparison against tool
    names makes the string-enum path and the named-tool path structurally
    unable to collide. The tool name is only ever read out of the object.

    PR-5 SCOPE (auto default-on): ``"required"`` and the named object form are
    constrained to force a call; ``"auto"`` and ``None``/absent (auto by
    default) map to ``{"mode": "auto"}`` — the auto-path grammar (a free
    text/reasoning prefix OR a structurally-correct tool_call) that the model
    may satisfy with ZERO calls, so auto NEVER forces a call (that would turn
    auto into required — the #1 regression this path guards against). ``"none"``
    returns ``None`` (the model sees no tools; the #445 route handler already
    drops ``request.tools``). A malformed object form (no usable name) also
    degrades to ``None`` — free-form, rather than fabricating a constraint.
    """
    # Pydantic currently preserves this field as a raw dict, but callers and a
    # future stricter request schema may supply a model instance. Normalize that
    # representation once so every forced-choice consumer sees the same shape.
    if not isinstance(tool_choice, dict):
        model_dump = getattr(tool_choice, "model_dump", None)
        if callable(model_dump):
            try:
                dumped = model_dump(exclude_none=True)
            except (TypeError, ValueError):
                dumped = None
            if isinstance(dumped, dict):
                tool_choice = dumped

    # Object form is the ONLY place a tool name appears: a named choice.
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function":
            fn = tool_choice.get("function")
            # ``function`` must be a dict. A malformed truthy-but-non-dict value
            # (e.g. a string or list from external input) must degrade to
            # free-form, NOT reach ``.get`` and raise an AttributeError -> HTTP
            # 500 (codex #558-PR3 blocking). Anything non-dict -> unconstrained.
            if isinstance(fn, dict):
                name = fn.get("name")
                if isinstance(name, str) and name:
                    return {"mode": "named", "name": name}
        # Malformed object form (no usable name) -> free-form (unchanged).
        return None
    # Bare-string enum path (or None/unset).
    if tool_choice == "required":
        return {"mode": "required"}
    if tool_choice == "none":
        # ``none`` = the model sees no tools; the #445 route handler already
        # drops ``request.tools`` upstream. No grammar at all.
        return None
    # ``"auto"``, ``None``/absent (auto by default), or any unrecognized bare
    # string -> AUTO. The auto-path grammar is optional-call: the model may emit
    # plain text (possibly with reasoning) and never call a tool.
    return {"mode": "auto"}


# Bound the client-controlled grammar compile (codex #558-PR3 blocking, restored
# in PR-3b). The build runs a client-supplied JSON Schema through llguidance's
# Lark compiler; an unbounded fan-out of many UNIQUE schemas (each bypassing the
# compile LRU) could saturate CPU/memory and starve unrelated requests. TWO
# defenses:
#
#   1. A STATELESS per-request bound on the COMPLETE flattened grammar input —
#      tool count, tool names, AND parameter schemas (all compiled into the
#      grammar), plus a nesting-depth cap, with an early abort so an oversized
#      payload is never fully serialized.
#   2. A DEDICATED thread pool for the compile itself with BOUNDED ADMISSION.
#      We do NOT use ``asyncio.to_thread`` (its default executor's work queue is
#      UNBOUNDED) and we do NOT use an ``asyncio.Semaphore`` (its permit is
#      released the instant a disconnecting client cancels the await — while the
#      worker keeps compiling — and it binds to a single event loop). A raw
#      ``ThreadPoolExecutor`` still has an UNBOUNDED submission queue, so on top
#      of the pool we track an in-flight COUNT (workers + admitted) under a lock
#      and REJECT admission once it reaches the cap — an over-capacity request
#      falls back to free-form immediately rather than queueing unbounded
#      compile work or retaining whole request objects. The slot is released
#      only when the compile ACTUALLY finishes, so admission survives client
#      cancellation and is loop-agnostic.
_TOOL_GRAMMAR_MAX_BUILD_CONCURRENCY = 4  # dedicated compile-pool workers
_TOOL_GRAMMAR_MAX_INFLIGHT = 8  # admitted (running + queued) cap before fallback
_TOOL_GRAMMAR_MAX_SCHEMA_BYTES = 64 * 1024  # 64 KiB serialized per tools list
_TOOL_GRAMMAR_MAX_SCHEMA_DEPTH = 32  # nested object/array nesting cap
_TOOL_GRAMMAR_MAX_TOOLS = 256  # per-request tool-count cap (alternation width)
_TOOL_NATIVE_WIRE_PROBE_MAX_SCHEMA_BYTES = 4 * _TOOL_GRAMMAR_MAX_SCHEMA_BYTES
_TOOL_NATIVE_WIRE_PROBE_MAX_SCHEMA_DEPTH = 2 * _TOOL_GRAMMAR_MAX_SCHEMA_DEPTH
_TOOL_NATIVE_WIRE_PROBE_MAX_TOOLS = 4 * _TOOL_GRAMMAR_MAX_TOOLS
_tool_grammar_build_executor = None
_tool_grammar_executor_init_lock = threading.Lock()
_tool_grammar_inflight = 0
_tool_grammar_inflight_lock = threading.Lock()


def _get_tool_grammar_build_executor():
    """Lazily create the dedicated bounded compile pool (loop-agnostic).

    Double-checked locking (codex #558-PR3 nit): the FastAPI route can run on
    multiple event-loop threads, so an unsynchronized lazy init could construct
    two pools and blow past the four-worker concurrency cap. The lock + second
    ``None`` check make the singleton construction atomic.
    """
    global _tool_grammar_build_executor
    if _tool_grammar_build_executor is None:
        from concurrent.futures import ThreadPoolExecutor

        with _tool_grammar_executor_init_lock:
            if _tool_grammar_build_executor is None:
                _tool_grammar_build_executor = ThreadPoolExecutor(
                    max_workers=_TOOL_GRAMMAR_MAX_BUILD_CONCURRENCY,
                    thread_name_prefix="tool-grammar-build",
                )
    return _tool_grammar_build_executor


def _try_admit_tool_grammar_build() -> bool:
    """Reserve an in-flight slot for a compile, or refuse if at capacity.

    Caps the number of ADMITTED (running + queued) compiles so the executor's
    submission queue can never grow without bound (codex #558-PR3 blocking). A
    refused request falls back to free-form. Pair every ``True`` with exactly
    one :func:`_release_tool_grammar_build`.
    """
    global _tool_grammar_inflight
    with _tool_grammar_inflight_lock:
        if _tool_grammar_inflight >= _TOOL_GRAMMAR_MAX_INFLIGHT:
            return False
        _tool_grammar_inflight += 1
        return True


def _release_tool_grammar_build() -> None:
    """Release a slot reserved by :func:`_try_admit_tool_grammar_build`."""
    global _tool_grammar_inflight
    with _tool_grammar_inflight_lock:
        if _tool_grammar_inflight > 0:
            _tool_grammar_inflight -= 1


class _BoundsExceededError(Exception):
    """Raised by the bounded walker when a size/depth cap is hit — early abort."""


def _charge_json_scalar_bytes(value, budget: list[int]) -> None:
    """Subtract a scalar's TRUE escaped JSON byte cost from ``budget``, O(1)-safe.

    Charges the exact ``json.dumps`` escaped-UTF-8 byte length, but NEVER
    serializes a value already known to exceed the remaining budget (codex
    #558-PR3 blocking): serializing an attacker-sized value first would allocate
    an amplified copy and block the event loop before the reject.

    Two O(1) preflights before any ``json.dumps``:

    * ``str`` — ``len(s)`` (code points) is a strict LOWER bound on the escaped
      byte length, so ``len(s) > budget`` rejects WITHOUT serializing.
    * ``int`` — Python ints are ARBITRARY precision, so ``json.dumps(huge_int)``
      would render an attacker-sized decimal string (codex #558-PR3 blocking).
      ``bit_length()`` is O(1); the decimal digit count is ``>= bit_length/4``
      (log10(2) > 0.3), a safe LOWER bound, so an int whose minimum digit count
      exceeds the budget is rejected WITHOUT rendering.

    Values proven to fit are serialized for the exact cost. ``float`` / ``bool``
    / ``None`` have a tiny bounded repr, so their ``json.dumps`` is cheap.
    """
    if isinstance(value, str):
        # O(1) reject: escaped bytes >= code-point length.
        if len(value) > budget[0]:
            raise _BoundsExceededError
        budget[0] -= len(json.dumps(value).encode("utf-8"))
    elif isinstance(value, int) and not isinstance(value, bool):
        # O(1) reject a giant int before rendering its decimal string. A b-bit
        # magnitude satisfies |v| >= 2**(b-1), so its decimal length is
        #   >= floor((b-1) * log10(2)) + 1.
        # ``(b - 1) * 3 // 10`` is a safe UNDER-estimate of ``(b-1)*log10(2)``
        # (log10(2) ~= 0.30103 > 0.3), giving a TRUE lower bound on the digit
        # count (codex #558-PR3 nit — ``bit_length // 4 + 1`` over-counts, e.g.
        # 8 and 9 have bit_length 4 but only one digit, and could false-reject a
        # schema that exactly fits). ``bit_length()`` is 0 only for ``value == 0``
        # (one digit); the sign of a negative adds one byte.
        bits = value.bit_length()
        min_bytes = (1 if bits == 0 else ((bits - 1) * 3) // 10 + 1) + (
            1 if value < 0 else 0
        )
        if min_bytes > budget[0]:
            raise _BoundsExceededError
        budget[0] -= len(json.dumps(value).encode("utf-8"))
    else:
        # float / bool / None — bounded small repr, safe to serialize.
        budget[0] -= len(json.dumps(value).encode("utf-8"))
    if budget[0] < 0:
        raise _BoundsExceededError


def _walk_size_and_depth(
    obj,
    budget: list[int],
    depth: int,
    max_depth: int = _TOOL_GRAMMAR_MAX_SCHEMA_DEPTH,
) -> None:
    """Estimate serialized size + nesting depth, aborting the INSTANT a cap trips.

    Walks a JSON-like object accumulating an APPROXIMATE serialized byte count
    into ``budget[0]`` (decremented) and checking nesting ``depth``. It NEVER
    materializes the WHOLE serialized string — it raises ``_BoundsExceededError``
    as soon as the running total would exceed the budget or the depth cap, so a
    pathologically large/deep attacker payload is rejected after touching only a
    bounded prefix of it (codex #558-PR3 blocking).

    Keys/scalars are charged their TRUE escaped-UTF-8 byte cost, but via
    :func:`_charge_json_scalar_bytes`, which O(1)-rejects an oversized string
    BEFORE serializing it (codex #558-PR3 blocking) so an attacker-sized name /
    description cannot allocate an amplified escaped copy and block the loop.
    ``len(str(...))`` alone under-counts (a Unicode/JSON-escaped char occupies
    more bytes than its one source code point), so a value proven small is then
    serialized for the exact cost; a value already over budget is refused by the
    length precheck. The walk never materializes the WHOLE serialized tree, so
    the early-abort bounded-prefix guarantee holds.
    """
    # The depth cap counts CONTAINER nesting (objects/arrays) only — a scalar leaf
    # is not a nesting level, so it is charged for size but never trips the depth
    # cap (codex #558-PR3 round-7 nit — checking depth on scalars made the
    # documented container-depth cap content-dependent: a scalar inside a
    # depth-``MAX`` container would be rejected at depth ``MAX+1`` even though no
    # further object/array exists). Each container checks the cap on ENTRY.
    if isinstance(obj, dict):
        if depth > max_depth:
            raise _BoundsExceededError
        budget[0] -= 2  # {}
        if budget[0] < 0:
            raise _BoundsExceededError
        for i, (k, v) in enumerate(obj.items()):
            # ``:`` for every member; a ``,`` separator only BETWEEN members
            # (N members => N-1 commas), so the estimate matches the compact
            # ``json.dumps`` envelope exactly (codex #558-PR3 nit — previously
            # charged a comma for the first member too).
            budget[0] -= 1 if i == 0 else 2
            if budget[0] < 0:
                raise _BoundsExceededError
            # ``"key"`` — O(1)-safe charge of the (possibly Unicode) key.
            _charge_json_scalar_bytes(k if isinstance(k, str) else str(k), budget)
            _walk_size_and_depth(v, budget, depth + 1, max_depth)
    elif isinstance(obj, (list, tuple)):
        if depth > max_depth:
            raise _BoundsExceededError
        budget[0] -= 2  # []
        if budget[0] < 0:
            raise _BoundsExceededError
        for i, v in enumerate(obj):
            if i > 0:
                budget[0] -= 1  # ``,`` only BETWEEN elements
                if budget[0] < 0:
                    raise _BoundsExceededError
            _walk_size_and_depth(v, budget, depth + 1, max_depth)
    else:
        # Scalar leaf: string / number / bool / None. O(1)-safe true-byte charge;
        # NOT a nesting level, so it is exempt from the container-depth cap.
        _charge_json_scalar_bytes(obj, budget)


def _tools_within_grammar_bounds(
    tools,
    *,
    max_tools: int = _TOOL_GRAMMAR_MAX_TOOLS,
    max_schema_bytes: int = _TOOL_GRAMMAR_MAX_SCHEMA_BYTES,
    max_schema_depth: int = _TOOL_GRAMMAR_MAX_SCHEMA_DEPTH,
    whole_tool: bool = False,
) -> bool:
    """True iff the client tools list is small/shallow enough to compile safely.

    Bounds the COMPLETE flattened grammar input — tool COUNT, tool NAMES, and
    parameter SCHEMAS — since all three are compiled into the Lark grammar; a
    prior version measured only ``parameters`` and let oversized names/counts
    bypass the cap (codex #558-PR3 blocking). Uses a BOUNDED WALKER that aborts
    the instant the running size or nesting exceeds the caps WITHOUT ever
    building the full serialized string, so a hostile/pathological request
    (even one giant single tool) is rejected after touching only a bounded
    prefix. A rejected request falls back to free-form (never hard-fails) — the
    grammar constraint is best-effort, so refusing to compile a giant schema
    simply loses the structural guarantee, not the request. ``whole_tool``
    instead bounds the complete tool objects rendered by the template probe.
    """
    tools = tools or ()
    if len(tools) > max_tools:
        logger.warning(
            "tool-grammar: %d tools exceeds %d-tool cap; free-form",
            len(tools),
            max_tools,
        )
        return False
    # One shared byte budget across ALL tools so the cap bounds the total
    # flattened input, not each tool independently. Charge the enclosing
    # tools-list ``[]`` (2 bytes) + the inter-tool ``,`` separators (N-1 for N
    # tools) up front so the cap bounds the ACTUAL serialized envelope exactly,
    # not just the tool bodies (codex #558-PR3 nit — charge N-1 commas, not N).
    envelope = 2 + max(0, len(tools) - 1)
    budget = [max_schema_bytes - envelope]
    if budget[0] < 0:
        return False
    try:
        for t in tools:
            if whole_tool:
                if isinstance(t, dict):
                    complete_tool = t
                else:
                    complete_tool = {
                        "type": getattr(t, "type", None),
                        "function": getattr(t, "function", None),
                    }
                    complete_tool.update(getattr(t, "model_extra", None) or {})
                _walk_size_and_depth(complete_tool, budget, 0, max_schema_depth)
                continue
            fn = t.function if hasattr(t, "function") else t.get("function", t)
            if isinstance(fn, dict):
                name = fn.get("name")
                params = fn.get("parameters")
            else:
                name = getattr(fn, "name", None)
                params = getattr(fn, "parameters", None)
            _walk_size_and_depth(
                {"name": name, "parameters": params}, budget, 0, max_schema_depth
            )
    except _BoundsExceededError:
        logger.warning(
            "tool-grammar: tools input exceeds %d-byte / depth-%d cap; free-form",
            max_schema_bytes,
            max_schema_depth,
        )
        return False
    except Exception:
        # Un-walkable tools can't reach the builder cleanly anyway — treat as
        # out-of-bounds and fall back to free-form.
        return False
    return True


def _constrain_tools_opted_out() -> bool:
    """True iff the operator has EXPLICITLY disabled constrained tool-calling.

    #558 PR-5 flips the default to ON. ``RAPID_MLX_CONSTRAIN_TOOLS`` is now an
    OPT-OUT toggle: only a falsey value (``rapid_mlx._env.FALSEY_VALUES``, case-
    insensitive, whitespace-trimmed) disables the feature; an absent var — or any
    other value — leaves it ON. When opted out the chat route restores the
    legacy free-form-then-parse behavior for tool calls, including the #561
    oversized-schema free-form fallback (no HTTP 400).
    """
    return env_falsey("RAPID_MLX_CONSTRAIN_TOOLS")


def _tool_parser_supports_grammar(cfg) -> bool:
    """Cheap capability probe: is the configured tool parser grammar-CAPABLE?

    #1144: a parser is grammar-capable only when it overrides ``structure_info``
    to emit a wire triple — declared at the class level via the
    ``ToolParser.SUPPORTS_GRAMMAR`` marker (default ``False`` on the ABC; ``True``
    on hermes/qwen). A non-capable parser is NEVER decoder-constrained
    (``_maybe_build_tool_grammar_processor`` returns ``None`` → free-form), so
    the constrained path — including the #561 oversized-schema HTTP 400 — must
    not treat it as active.

    Resolving the class is a cached dict lookup (the parser module is imported
    once at model load), and ``supports_grammar`` is a class-level check, so this
    stays a light synchronous probe with no instantiation and no tokenizer. An
    UNKNOWN parser name (``KeyError`` from the manager) is treated as NOT
    grammar-capable (free-form) — the same non-breaking fallback the heavy build
    path already takes. Any OTHER failure (a broken import/registry for a known
    parser) is NOT swallowed here (codex #1149): failing open would silently drop
    both the grammar constraint and the #561 oversized-schema enforcement for a
    genuinely-configured parser, so it propagates to surface the real bug.
    """
    name = getattr(cfg, "tool_call_parser", None)
    if not name:
        return False
    from ..tool_parsers import ToolParserManager

    try:
        parser_cls = ToolParserManager.get_tool_parser(name)
    except KeyError:
        return False  # unknown / unregistered parser name -> free-form.
    return bool(parser_cls.supports_grammar())


def _tool_parser_auto_safe(cfg) -> bool:
    """Cheap capability probe: is the configured tool parser AUTO-safe (#558)?

    A grammar-capable parser is AUTO-safe when its ``structure_info`` wire can
    express auto's zero-call invariant — true for every single-special-token-
    trigger family (hermes/qwen ``<tool_call>``). Harmony is NOT: its only
    single-special-token trigger (``<|channel|>``) is shared with non-tool
    responses, so ``build_tool_grammar`` DECLINES the auto grammar for it
    (``ToolParser.TOOL_GRAMMAR_AUTO_SAFE = False``). The auto path is therefore
    NOT a constrained path for such a family, so ``_tool_grammar_constraint_
    active`` treats an auto request as inactive (free-form): an oversized schema
    stays free-form instead of a spurious #561 HTTP 400, and the route skips the
    wasted grammar-build offload that would only decline. Mirrors
    ``_tool_parser_supports_grammar`` (class-level, no instantiation). Defaults
    ``True`` (auto-safe) for an unset/unknown parser, matching the ABC default —
    only a family that explicitly opts out changes behavior.
    """
    name = getattr(cfg, "tool_call_parser", None)
    if not name:
        return True
    from ..tool_parsers import ToolParserManager

    try:
        parser_cls = ToolParserManager.get_tool_parser(name)
    except KeyError:
        return True  # unknown parser -> not constrained anyway; stay permissive.
    return bool(getattr(parser_cls, "TOOL_GRAMMAR_AUTO_SAFE", True))


def _tool_grammar_constraint_active(cfg, request) -> bool:
    """True iff the constrained-tool-calling path is ACTIVE for this request.

    Checks everything EXCEPT the schema-size/depth/count bound: the operator has
    not opted out, tools are present, a family parser is configured AND that
    parser is grammar-CAPABLE (#1144 — its ``structure_info`` can produce a wire
    triple; a non-capable parser is never constrained so its path is inactive),
    and ``tool_choice`` resolves to a constrainable mode (auto / required / named
    — ``"none"`` and a malformed object form normalize to ``None`` and are NOT
    constrained). Deliberately excludes the bounds check so the caller can
    distinguish an oversized schema (→ HTTP 400 under #561, grammar-capable
    parsers only) from a genuinely inactive path (→ free-form).
    """
    if _constrain_tools_opted_out():
        return False
    if not getattr(request, "tools", None) or not getattr(
        cfg, "tool_call_parser", None
    ):
        return False
    # #1144: gate on parser grammar-CAPABILITY, not merely on a parser being
    # set. A non-grammar-capable parser (``structure_info`` is the ABC default →
    # None) would fall back to free-form anyway, so an oversized schema must NOT
    # 400 for it — only grammar-capable parsers (hermes/qwen) keep the #561 400.
    if not _tool_parser_supports_grammar(cfg):
        return False
    choice = _normalize_tool_choice_for_grammar(getattr(request, "tool_choice", None))
    if choice is None:
        return False
    # AUTO-soundness (#558): a grammar-capable parser that is NOT auto-safe
    # (harmony — its ``<|channel|>`` trigger is shared with non-tool responses)
    # DECLINES the auto grammar in ``build_tool_grammar``, so the auto path is not
    # a constrained path for it. Treat it as inactive so an oversized schema stays
    # free-form (no #561 400) and the route skips the wasted build offload —
    # keeping auto fully non-regressive for such a family while ``required``/named
    # stay constrained. Every auto-safe family (hermes/qwen) is unaffected.
    if choice["mode"] == "auto" and not _tool_parser_auto_safe(cfg):
        return False
    return True


def _tool_grammar_eligible(cfg, request) -> bool:
    """Cheap synchronous gate: could this request possibly get a grammar?

    Runs the trivial checks (env not opted out, tools present, a family parser
    configured, ``tool_choice`` in the constrainable set, and a schema
    size/depth/count bound) with NO heavy imports and NO grammar/tokenizer
    construction. The route calls this on the event loop so the vast majority of
    traffic — requests without tools, and ``"none"`` choices — short-circuits
    WITHOUT ever entering the thread pool. Only an eligible request pays the
    ``run_in_executor`` offload for the actual (possibly ~1s cold) build (codex
    #558-PR3).

    DEFAULT-ON (#558 PR-5): ``RAPID_MLX_CONSTRAIN_TOOLS`` defaults to ON; an
    operator opts OUT explicitly (``0``/``off``/``false``). The auto path is now
    live — ``"auto"`` (and unset/``None``) is a constrainable mode via the
    optional-call auto grammar. An oversized schema is NOT silently dropped here
    when the constraint is active: it stays ineligible for the OFFLOAD (so we
    never enter the compile pool), but the route raises HTTP 400 via
    ``_enforce_tool_grammar_bounds_or_400`` (#561) rather than falling back,
    except when its separately capped exact template probe proves the builder
    will decline an auto grammar for a mismatched native wire.
    """
    if not _tool_grammar_constraint_active(cfg, request):
        return False
    # Reject an oversized/over-nested/over-count client schema before it can
    # drive an unbounded compile on the shared executor (codex #558-PR3 blocking,
    # restored in PR-3b). When the constraint is active this returning False is
    # paired with a route-level HTTP 400 (#561), not a silent free-form fallback.
    return _tools_within_grammar_bounds(getattr(request, "tools", None))


def _auto_tool_grammar_declined_for_native_wire(
    engine, cfg, request, parser=None
) -> bool:
    """Whether auto grammar is declined by the builder's exact native-wire probe.

    Name discovery scans at most the native-wire probe tool-count cap and never
    reads client parameter schemas. The caller separately bounds oversized render
    work. Parser construction, structure lookup, template probing, and wire-info
    failures propagate so each caller preserves its established fallback: the
    builder falls back to free-form, while the oversized async gate keeps its 400.
    """
    choice = _normalize_tool_choice_for_grammar(getattr(request, "tool_choice", None))
    if choice is None or choice["mode"] != "auto":
        return False

    if parser is None:
        from ..tool_parsers import ToolParserManager

        parser_cls = ToolParserManager.get_tool_parser(cfg.tool_call_parser)
        parser = parser_cls(tokenizer=getattr(engine, "tokenizer", None))
    info = parser.structure_info()
    if info is None:
        return False

    probe_name = None
    for index, tool in enumerate(getattr(request, "tools", None) or ()):
        if index >= _TOOL_NATIVE_WIRE_PROBE_MAX_TOOLS:
            break
        function = (
            tool.function if hasattr(tool, "function") else tool.get("function", tool)
        )
        name = (
            function.get("name")
            if isinstance(function, dict)
            else getattr(function, "name", None)
        )
        if isinstance(name, str) and _SAFE_DEEPSEEK_TOOL_NAME_RE.fullmatch(name):
            probe_name = name
            break
    if probe_name is None:
        return False

    return _template_renders_native_xml_tool_call(
        engine, request, probe_name
    ) is True and not info(probe_name).begin.startswith("<tool_call>\n<function=")


def _enforce_tool_grammar_bounds_or_400(cfg, request) -> None:
    """#561: reject an oversized tool schema with HTTP 400 on the active path.

    Operator DECISION (2026-07): under the DEFAULT-ON constrained tool-calling
    path an oversized / over-deep / over-count tool schema must NOT silently
    lose its structural guarantee. When the constraint is ACTIVE (operator has
    not opted out, tools + parser + a constrainable ``tool_choice``) and the
    schema exceeds the grammar-compile bounds, raise HTTP 400 so the caller sees
    the failure explicitly. The legacy free-form fallback survives ONLY on the
    explicit opt-OUT path (``_tool_grammar_constraint_active`` returns False),
    preserving backward-compatible behavior for operators who disable the
    feature.
    """
    if not _tool_grammar_constraint_active(cfg, request):
        return  # opted out / no tools / no parser / "none" — legacy free-form.
    if not _tools_within_grammar_bounds(getattr(request, "tools", None)):
        raise HTTPException(
            status_code=400,
            detail=(
                "tool schema exceeds grammar-compile bounds "
                f"(max {_TOOL_GRAMMAR_MAX_TOOLS} tools, "
                f"{_TOOL_GRAMMAR_MAX_SCHEMA_BYTES} bytes, "
                f"depth {_TOOL_GRAMMAR_MAX_SCHEMA_DEPTH}); reduce the tool "
                "schema or set RAPID_MLX_CONSTRAIN_TOOLS=0 to fall back to "
                "free-form tool calling."
            ),
        )


async def _offload_native_wire_decline_probe(engine, cfg, request) -> bool:
    """Run the exact native-wire decline probe in the bounded build executor."""
    if not _try_admit_tool_grammar_build():
        logger.warning(
            "tool-grammar: compile-admission pool full (>= %d in-flight); "
            "oversized native-wire probe declined",
            _TOOL_GRAMMAR_MAX_INFLIGHT,
        )
        return False
    try:
        fut = _get_tool_grammar_build_executor().submit(
            _auto_tool_grammar_declined_for_native_wire,
            engine,
            cfg,
            request,
        )
    except Exception:
        _release_tool_grammar_build()
        logger.exception("tool-grammar: native-wire probe submission failed")
        return False
    fut.add_done_callback(lambda _f: _release_tool_grammar_build())
    track_build = getattr(engine, "track_tool_grammar_build", None)
    if callable(track_build):
        try:
            track_build(fut)
        except Exception:
            logger.exception("tool-grammar: failed to track native-wire probe")
    try:
        return bool(await asyncio.shield(asyncio.wrap_future(fut)))
    except Exception:
        logger.exception("tool-grammar: off-loop native-wire probe failed")
        return False


async def _enforce_tool_grammar_bounds_or_400_async(cfg, request, engine) -> None:
    """Allow a bounded oversized auto request only when its wire probe declines."""
    try:
        _enforce_tool_grammar_bounds_or_400(cfg, request)
        return
    except HTTPException as exc:
        if exc.status_code != 400:
            raise

        choice = _normalize_tool_choice_for_grammar(
            getattr(request, "tool_choice", None)
        )
        tools = getattr(request, "tools", None)
        within_probe_bounds = (
            choice is not None
            and choice["mode"] == "auto"
            and _tools_within_grammar_bounds(
                tools,
                max_tools=_TOOL_NATIVE_WIRE_PROBE_MAX_TOOLS,
                max_schema_bytes=_TOOL_NATIVE_WIRE_PROBE_MAX_SCHEMA_BYTES,
                max_schema_depth=_TOOL_NATIVE_WIRE_PROBE_MAX_SCHEMA_DEPTH,
                whole_tool=True,
            )
        )
        if within_probe_bounds and await _offload_native_wire_decline_probe(
            engine, cfg, request
        ):
            logger.info(
                "Oversized tool schema proceeding free-form: auto grammar "
                "declined for template native wire"
            )
            return
        raise


# Conservative token allowance for the wire envelope a forced call always needs
# AFTER the budget force-closes </think> — the structural wrapper around the payload,
# e.g. ``<tool_call>{"name":"","arguments":{}}</tool_call>`` or the Harmony/DeepSeek
# section markers. The full floor ADDS the request-specific cost of the tool NAME
# plus its REQUIRED fields (``_line1_min_call_tokens``), so a long name or a
# many-required-field schema cannot slip under a flat constant (codex r2 #2).
#
# This is a fixed, tokenizer-INDEPENDENT constant (codex r8 #4 / r9 #3): the exact
# minimal envelope depends on the active parser's wire format and the model's
# tokenizer, and computing it precisely would need to serialize + tokenize a
# per-parser skeleton here (out of scope for this front-line guard). ``64`` is a
# deliberately generous allowance — several times the ~10-20 tokens any supported
# wire wrapper's EMPTY envelope actually costs — so it over-reserves rather than
# under-reserves. This whole ``max_tokens``-room precheck is a BEYOND-UPSTREAM
# defensive addition: vLLM / SGLang install the reasoning-gated grammar without any
# such room guard and simply let generation truncate, so a fixed conservative
# allowance here is strictly ahead of the upstream contract this mirrors. When the
# true minimal call does not fit it declines to the (non-regressive) forced-prefix
# path, and if a pathologically tokenized envelope ever exceeded even this margin the
# runtime desync fallback finishes the request under the free-form parser rather than
# emitting a truncated call.
_LINE1_CALL_ENVELOPE_TOKENS = 64


def _line1_value_matches_type(m, t) -> bool:
    """True iff the concrete value ``m`` satisfies a JSON-Schema ``type`` ``t``
    (scalar name, list of names, or ``None`` = unconstrained). Used to drop enum
    members a sibling ``type`` forbids before pricing the shortest (codex r10 #3)."""
    if t is None:
        return True
    if isinstance(t, list):
        return any(_line1_value_matches_type(m, x) for x in t)
    if t == "string":
        return isinstance(m, str)
    if t == "integer":
        return isinstance(m, int) and not isinstance(m, bool)
    if t == "number":
        return isinstance(m, (int, float)) and not isinstance(m, bool)
    if t == "boolean":
        return isinstance(m, bool)
    if t == "null":
        return m is None
    if t == "array":
        return isinstance(m, list)
    if t == "object":
        return isinstance(m, dict)
    return True  # unrecognized type -> do not filter


def _line1_min_value_bytes(schema) -> int:
    """UTF-8 byte length of the SHORTEST JSON value a required field of ``schema``
    can legally take (codex r7 #2/#3). Prices the discrete value keywords the
    uncoverable check no longer declines — ``enum`` (shortest member), ``const``
    (its exact serialization), and numeric bounds (a lower OR upper bound can force
    the value's magnitude/sign). Length-forcing container/string/regex keywords
    (``minLength`` / ``minItems`` / ``minProperties`` / ``pattern``) are declined
    upstream by ``_line1_schema_has_uncoverable_constraint`` and never reach here.

    Bytes, not Python chars: a decoded token spans >=1 byte, so a byte count is a
    PROVABLE upper bound on the value's token count (codex r7 #4) — a multi-byte
    identifier that a ``len(str(...))`` char count would UNDER-reserve is bounded
    correctly here.
    """
    if not isinstance(schema, dict):
        return 2  # unknown scalar -> '""' / '0'
    if "const" in schema:
        try:
            return len(json.dumps(schema["const"]).encode("utf-8"))
        except Exception:  # noqa: BLE001 - unserializable -> small conservative default
            return 2
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        # codex r10 #3: a sibling ``type`` narrows the enum — ``{"type":"string",
        # "enum":[0,"long"]}`` admits only ``"long"``, so the ``0`` (shorter) is
        # NOT a valid value. Price the shortest member that ALSO satisfies the type;
        # if the intersection is empty the schema is unsatisfiable (no valid call to
        # truncate) so the unfiltered set is a harmless fallback.
        t = schema.get("type")
        members = [m for m in enum if _line1_value_matches_type(m, t)] or enum
        try:
            return min(len(json.dumps(m).encode("utf-8")) for m in members)
        except Exception:  # noqa: BLE001
            return 2
    # Numeric bounds (codex r7 #3, r8 #2): a LOWER *or* UPPER bound can force the
    # shortest valid value to a specific magnitude / sign — e.g. ``{"maximum": -999}``
    # forbids ``0`` and needs ``"-999"`` (4 bytes), not the 1-byte default. Price the
    # WORST (longest) present bound's serialization + 1 slack byte: the slack absorbs
    # a minus sign a positive-bound repr omits and the +1 magnitude rollover of an
    # exclusive bound (``exclusiveMinimum: 999`` -> shortest is ``1000``).
    numeric_bounds = [
        schema.get(kw)
        for kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
    ]
    numeric_bounds = [
        b
        for b in numeric_bounds
        if isinstance(b, (int, float)) and not isinstance(b, bool)
    ]
    if numeric_bounds:
        return 1 + max(len(repr(b).encode("utf-8")) for b in numeric_bounds)

    def _base_type_min_bytes(tp) -> int:
        if tp in ("integer", "number"):
            return 1  # "0"
        if tp == "boolean":
            return 5  # "false" (upper bound of true/false)
        if tp == "null":
            return 4  # "null"
        return 2  # string ('""'), empty object/array ('{}' / '[]'), or unknown scalar

    t = schema.get("type")
    if isinstance(t, list):
        # JSON Schema allows a UNION type, e.g. the very common nullable
        # ``["string", "null"]`` or ``["boolean"]`` (codex r9 #2). The shortest valid
        # value is the smallest across the allowed members — NOT the 2-byte unknown
        # default that an array-valued ``type`` used to silently hit and under-reserve.
        return min((_base_type_min_bytes(mt) for mt in t), default=2)
    return _base_type_min_bytes(t)


def _line1_min_call_tokens(request) -> int:
    """A CONSERVATIVE upper bound on the tokens a minimal forced call needs after
    ``</think>`` for THIS request's tools (codex r2 #2 / r7 #2-#4).

    A flat constant (the previous ``16``) let a long tool name / large required
    schema pass the guard yet still truncate under a tight ``max_tokens``. Derive
    the floor from the wire envelope PLUS the request's own worst-case tool: the
    longest candidate NAME and its REQUIRED-field skeleton (``"key":<value>,`` per
    required key), where ``<value>`` is priced by ``_line1_min_value_bytes`` (an
    empty string, a bool, an enum's shortest member, a const's serialization, or a
    numeric bound's digit count — codex r7 #2/#3, so a coverable enum / numeric
    field's own bytes are counted, not just its key).

    UTF-8 BYTES, not Python chars (codex r7 #4): every decoded token spans >=1
    byte, so a byte count is a PROVABLE upper bound on token count — a multi-byte
    tool name or key that a ``len(str(...))`` char count would UNDER-reserve (1
    char, several tokens) is bounded correctly. The guard therefore OVER-reserves
    and never claims room it can't back. It remains a heuristic, not a proof of the
    compiled grammar's exact minimum; the truly unpriceable shapes are declined
    upstream (``_line1_schema_has_uncoverable_constraint``), so we lean conservative
    and fall back to the forced-prefix path when unsure.
    """
    tools = getattr(request, "tools", None) or []
    worst = 0
    for t in tools:
        fn = (
            t.function
            if hasattr(t, "function")
            else (t.get("function", t) if isinstance(t, dict) else t)
        )
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
        params = (
            fn.get("parameters")
            if isinstance(fn, dict)
            else getattr(fn, "parameters", None)
        )
        # ``json.dumps`` the name/keys (codex r8 #3): a key/name with a quote,
        # backslash, or control char is ESCAPED on the wire (``a"b`` -> ``a\"b``),
        # so a raw ``len(...encode())`` under-reserves. ``json.dumps`` emits the exact
        # wire spelling INCLUDING the surrounding quotes and any escapes.
        cost = len(json.dumps(name).encode("utf-8")) if isinstance(name, str) else 0
        if isinstance(params, dict):
            if "enum" in params or "const" in params:
                # ROOT-level enum/const (codex r12 #2): the WHOLE arguments object is a
                # single fixed value the grammar must emit in full, NOT a required-key
                # skeleton — price it as a value (the shortest enum member / the const).
                cost += _line1_min_value_bytes(params)
            else:
                required = params.get("required")
                props = params.get("properties")
                if isinstance(required, list):
                    # Each required key is emitted as ``<json-key>:<value>,`` — the
                    # json.dumps-serialized key (quotes + escapes) + 2 punctuation
                    # bytes (colon, comma) + the shortest legal value's bytes.
                    for k in required:
                        sub = props.get(k) if isinstance(props, dict) else None
                        cost += (
                            len(json.dumps(str(k)).encode("utf-8"))
                            + 2
                            + _line1_min_value_bytes(sub)
                        )
        worst = max(worst, cost)
    return _LINE1_CALL_ENVELOPE_TOKENS + worst


def _line1_stop_conflicts_with_forced_output(stop, forced_openers) -> bool:
    """True iff a client ``stop`` sequence would fire on the FORCED wire output the
    GATED path GENERATES (codex r12 #3, generalised r13 #1).

    The forced-prefix fallback places the tool opener in the PROMPT — stops never
    scan the prompt — but line①'s gated path EMITS that opener as output. So
    ``stop=["<tool_call>"]`` (a substring of the wire opener) would terminate
    generation the instant the constrained opener appears, truncating the call. When
    such an overlap exists the gate declines to the forced-prefix path (where the
    opener is prompt-injected, immune) rather than admit a self-truncating gate — the
    same shape as the ``</think>``-in-``stop`` decline (codex #2).

    ``forced_openers`` is the set of FIXED wire prefixes the gated path will generate
    (r13 #1): the family's ``structure_info`` trigger marker(s) — derived
    INDEPENDENTLY of any fixed function name, so ``required`` with MULTIPLE tools
    (where ``_compute_forced_tool_prefix`` returns ``None``) is still covered — plus
    the named/``required``-single envelope. A ``stop`` conflicts when it is either
    (a) a SUBSTRING of an opener (fires mid-opener: over each generated prefix of the
    opener, the accumulated text ends with the stop at exactly the step the substring
    completes), or (b) a boundary-spanning overlap — a non-empty PREFIX of the stop is
    a SUFFIX of an opener, so the stop could complete on the immediately-following
    generated bytes. (b) is deliberately conservative (it may decline a stop that
    would not in fact fire), but declining only ever falls back to the non-regressive
    forced-prefix path, so over-declining is safe while under-declining is not. Accepts
    a single string or an iterable of strings."""
    if isinstance(forced_openers, str):
        openers = [forced_openers]
    elif forced_openers:
        openers = list(forced_openers)
    else:
        openers = []
    openers = [o for o in openers if isinstance(o, str) and o]
    if not openers:
        return False
    stops = stop if isinstance(stop, (list, tuple)) else ([stop] if stop else [])
    for s in stops:
        if not (isinstance(s, str) and s):
            continue
        for o in openers:
            if s in o:  # (a) fires mid-opener
                return True
            # (b) boundary-spanning: a non-empty prefix of the stop is a suffix of
            #     the opener, so the stop could complete on the next generated bytes.
            for k in range(1, min(len(o), len(s)) + 1):
                if o.endswith(s[:k]):
                    return True
    return False


def _line1_forced_wire_openers(parser, flat_tools, cfg, request) -> tuple[str, ...]:
    """The FIXED wire prefix strings the line① gated path GENERATES for a forced call
    (codex r13 #1, extended r15 #2).

    Two families of mandatory generated fragment a client ``stop`` could truncate:

    (a) Each forced tool's ``structure_info`` trigger marker (the opener the model
        emits when the gate opens — the SAME source ``_resolve_tool_start_exclusion_ids``
        masks), resolved INDEPENDENTLY of any fixed function name.

    (b) The PER-CANDIDATE forced envelope ``{"name":"<tool>","arguments": `` for every
        tool the gated path could emit — the NAMED tool for a named choice, or ALL
        tools for ``required`` (single OR multi). This is what closes the multi-tool
        gap (codex r15 #2): with ``required`` over several tools the model picks one and
        generates its name + the mandatory ``", "arguments": `` boundary, so a stop
        matching any candidate name or that boundary text would truncate the call. The
        old code only guarded the shared trigger marker.

    Fed to ``_line1_stop_conflicts_with_forced_output`` so a client ``stop`` that would
    truncate any mandatory generated fragment declines the gate to the (non-regressive)
    forced-prefix / free path."""
    openers: list[str] = []
    tools = flat_tools or []
    # (a) trigger markers — name-independent.
    try:
        info_fn = getattr(parser, "structure_info", None)
        get_info = info_fn() if info_fn is not None else None
        if get_info is not None and tools:
            for tool in tools:
                si = get_info(tool.get("name"))
                trigger = getattr(si, "trigger", None) if si is not None else None
                if isinstance(trigger, str) and trigger:
                    openers.append(trigger)
    except Exception:
        pass  # best-effort — a missing trigger just means fewer openers to guard
    # (b) per-candidate mandatory envelope, scoped to the tools the choice could emit.
    choice = _normalize_tool_choice_for_grammar(getattr(request, "tool_choice", None))
    if choice and choice.get("mode") == "named":
        cand_names = [choice.get("name")]
    else:  # required (single or multi) — any tool is eligible
        cand_names = [t.get("name") for t in tools]
    parser_name = getattr(cfg, "tool_call_parser", None)
    for nm in cand_names:
        if not (isinstance(nm, str) and nm):
            continue
        env = _forced_tool_call_prefix(parser_name, nm)
        if isinstance(env, str) and env:
            openers.append(env)
    return tuple(openers)


# FAIL-SAFE ALLOWLIST of JSON-Schema keywords whose effect on a minimal instance's
# byte length ``_line1_min_call_tokens`` either prices EXACTLY or provably ignores.
# A BLACKLIST of "unbounded" keywords is unbounded WORK — JSON Schema is large and
# each codex round surfaced another gap (minLength, then minItems, then combinators,
# then additionalProperties / dependentRequired / minContains / multipleOf ...).
# So we invert it (codex r10): a required tool schema is priceable ONLY if every
# node uses solely these keywords; ANY other keyword — present or future — makes the
# floor unprovable and DECLINES the gate to the (non-regressive) forced-prefix path.
# New keywords fail CLOSED, not open. Excluded on purpose (they force / hide length):
# minLength/maxLength, minItems/maxItems, minProperties/maxProperties, minContains,
# pattern, multipleOf, dependentRequired, patternProperties, propertyNames,
# if/then/else, not, allOf/anyOf/oneOf, $ref/$defs, format. ``additionalProperties``
# is allowed (a required key it would govern is caught by the required-in-properties
# check below), and the DISCRETE value keywords enum/const/numeric-bounds are priced.
_LINE1_SAFE_SCHEMA_KEYWORDS = frozenset(
    {
        # container structure we descend into / price explicitly
        "type",
        "properties",
        "required",
        "items",
        "additionalProperties",
        # discrete value keywords the byte pricer serializes exactly
        "enum",
        "const",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        # pure annotations — no effect on a valid instance's bytes
        "description",
        "title",
        "default",
        "examples",
        "$comment",
        "deprecated",
        "readOnly",
        "writeOnly",
        "$schema",
        "$id",
    }
)


def _line1_schema_has_uncoverable_constraint(schema, _depth: int = 0) -> bool:
    """True iff ``schema`` (a JSON-Schema dict) carries a shape the byte floor
    ``_line1_min_call_tokens`` cannot price (codex r3 #2 / r7 / r10).

    FAIL-SAFE ALLOWLIST: decline on ANY keyword outside
    ``_LINE1_SAFE_SCHEMA_KEYWORDS`` (so minLength / pattern / minItems / multipleOf /
    additionalProperties-governed / dependentRequired / combinators / $ref / any
    future keyword all fall back), on a NESTED ``required`` skeleton the flat floor
    never descends into, on a required key absent from ``properties`` (unpriced), or
    on an over-deep schema. What survives is a flat object of scalar fields the pricer
    bounds exactly — a discrete-value or plain-scalar shape.
    """
    if _depth > 6:
        return True  # too deep to price -> conservatively uncoverable
    if not isinstance(schema, dict):
        return False
    # Any keyword we do not KNOW to be length-safe -> decline (fail closed).
    if set(schema.keys()) - _LINE1_SAFE_SCHEMA_KEYWORDS:
        return True
    # A FLOAT numeric bound is unpriceable (codex r11 #3): ``repr`` renders a large
    # float in EXPONENT form (``repr(1e100) == "1e+100"``, 6 chars) while an integer
    # grammar may require the full 101-digit decimal expansion — so pricing the repr
    # under-reserves. A plain ``int`` bound always ``repr``s as full decimal (never
    # exponent), so only floats are the hazard; decline them (non-regressive).
    _numeric_bound_kws = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
    for _kw in _numeric_bound_kws:
        _b = schema.get(_kw)
        if isinstance(_b, float):
            return True
    # An ``enum`` COMBINED with a numeric bound is unpriceable (codex r14 #2):
    # ``_line1_min_value_bytes`` picks the shortest TYPE-valid enum member, but a
    # sibling ``minimum`` / ``maximum`` can EXCLUDE that short member and leave only a
    # much longer legal value — e.g. ``{"type":"integer","enum":[0,10**100],
    # "minimum":10**100}`` is priced as ``0`` (1 byte) while only the 101-digit value
    # is legal. Intersecting a discrete set with a range is exactly the precision work
    # the allowlist exists to avoid, so decline (const is exempt: a single fixed value
    # is priced exactly and a bound cannot change its byte length).
    if "enum" in schema and any(_kw in schema for _kw in _numeric_bound_kws):
        return True
    # A NESTED ``required`` skeleton (codex r4 #2): the flat floor prices ONLY the
    # ROOT required list, so any required list below the root is unpriced bytes.
    if _depth > 0 and schema.get("required"):
        return True
    props = schema.get("properties")
    required = schema.get("required")
    # Every required key must be defined in ``properties`` — the only place the flat
    # floor reads a per-key schema. A required key governed by ``additionalProperties``
    # or otherwise absent is unpriced, so decline (codex r10 #2).
    if isinstance(required, list):
        prop_keys = set(props) if isinstance(props, dict) else set()
        if any(k not in prop_keys for k in required):
            return True
    if isinstance(props, dict):
        for sub in props.values():
            if _line1_schema_has_uncoverable_constraint(sub, _depth + 1):
                return True
    return False


def _line1_request_has_uncoverable_constraint(request) -> bool:
    """True iff ANY of THIS request's forced tools carries a schema constraint the
    flat floor can't bound (codex r3 #2). Best-effort: any error -> assume
    uncoverable (conservative decline)."""
    try:
        tools = getattr(request, "tools", None) or []
        for t in tools:
            fn = (
                t.function
                if hasattr(t, "function")
                else (t.get("function", t) if isinstance(t, dict) else t)
            )
            params = (
                fn.get("parameters")
                if isinstance(fn, dict)
                else getattr(fn, "parameters", None)
            )
            if isinstance(params, dict) and _line1_schema_has_uncoverable_constraint(
                params
            ):
                return True
        return False
    except Exception:
        return True


def _line1_completion_limit_ok(request) -> bool:
    """LINE① (#558, codex #4 / r2 #2 / r3 #2): true unless the request's completion
    allowance is too small — or too unprovable — for the force-close + a minimal
    constrained call for THIS request's tools.

    The coupled budget force-closes ``</think>`` after ``reasoning_max_tokens``
    thinking tokens; the gated grammar then constrains the call AFTER that
    boundary. If ``max_tokens <= reasoning_max_tokens + _line1_min_call_tokens``
    generation terminates before a complete call can be emitted, so line① declines
    to the forced-prefix fallback (non-regressive) rather than install a gate that
    strands / truncates the forced choice. The floor scales with the tool name and
    required schema, so a long-name / large-schema tool cannot pass under a flat
    constant.

    Two conservative declines harden the floor (codex r3):
      * **#2 — unprovable schema minimum.** ``_line1_min_call_tokens`` only prices
        the required-key skeleton; a ``minLength`` / ``const`` / nested-required /
        ``$ref`` schema can make a VALID call arbitrarily larger. When the schema
        carries such a constraint the floor cannot bound, the room check is
        unprovable, so we DECLINE — REGARDLESS of ``max_tokens`` (codex r5 #1). A
        ``max_tokens=None`` request whose schema has a 1,000-char ``minLength`` is
        just as unbounded as a bounded one; letting it engage because
        ``_line1_context_room_ok`` only reserves the flat floor would strand the call
        when the schema minimum exceeds that floor. The uncoverable-schema decline is
        therefore checked BEFORE the ``max_tokens`` split.
      * **#1 — unknown effective allowance.** ``max_tokens=None`` is NOT unbounded:
        the model context window still caps generation, and a near-full prompt can
        leave no room for ``</think>`` + the call. This request-time predicate runs
        BEFORE the prompt is rendered, so it cannot see the prompt-token count and
        keeps engaging on ``max_tokens=None`` (declining every no-``max_tokens``
        request — the common case — would gut the feature). The HARD context-window
        check now lives at the route in :func:`_line1_context_room_ok`, which runs
        AFTER ``enforce_context_length_for_messages`` has rendered + counted the
        prompt (reusing that already-paid count) and fails CLOSED (disengages to the
        forced-prefix fallback) when it cannot PROVE the window fits the budget + a
        minimal call. Here we stay permissive on the allowance only.
    """
    rmt = getattr(request, "reasoning_max_tokens", None)
    mx = getattr(request, "max_tokens", None)
    if rmt is None:
        return True
    # #2 (codex r5 #1): an uncoverable schema minimum is unbounded under ANY
    # ``max_tokens`` — including ``None`` — so decline BEFORE the allowance split.
    if _line1_request_has_uncoverable_constraint(request):
        return False
    if mx is None:
        # #1: allowance unknown at this pre-render gate. Stay permissive on the
        # allowance; the route's ``_line1_context_room_ok`` makes the hard window
        # check (fail-closed) once the prompt has been counted.
        return True
    return mx > rmt + _line1_min_call_tokens(request)


def _line1_context_room_ok(engine, prompt_tokens, request) -> bool:
    """LINE① (#558, codex r4 #1): the HARD context-window allowance check.

    Runs at the route AFTER ``enforce_context_length_for_messages`` has rendered
    and counted the prompt, so it can PROVE — not just assume — that the model
    context window still fits the coupled thinking budget plus a minimal
    constrained call. Returns ``True`` ONLY when room is provable; the route
    disengages the gate to the forced-prefix fallback on ``False``.

    Only ``max_tokens=None`` requests need this. When ``max_tokens`` is set the
    request-time guard already proved ``prompt_tokens + max_tokens <= window``
    AND ``_line1_completion_limit_ok`` proved ``max_tokens > rmt + floor``, so the
    room is transitively guaranteed. But with ``max_tokens=None`` that guard uses
    ``completion=0`` (it reserves ZERO generation room) — so a prompt sitting just
    under the ceiling passes the guard yet leaves nothing for ``</think>`` + the
    call. This check closes exactly that window.

    FAIL CLOSED on missing signal (codex r5 #2): an unknown prompt count (``None`` —
    MLLM engine / render skipped) or an unreadable / non-positive window means we
    CANNOT prove room, so we DISENGAGE to the forced-prefix fallback rather than
    install a gate that might exhaust the window during reasoning and never emit the
    forced call. Forced-prefix emits the call immediately (no reasoning budget to
    burn through the window), so it is the strictly safer choice when room is
    unprovable — and it is non-regressive (identical to the pre-line① path).
    """
    rmt = getattr(request, "reasoning_max_tokens", None)
    if rmt is None:
        return True
    if getattr(request, "max_tokens", None) is not None:
        return True  # covered by enforce_context_length + _line1_completion_limit_ok
    if prompt_tokens is None:
        return False  # no prompt count -> cannot prove room -> fail closed
    try:
        window = get_model_max_context(engine)
    except Exception:  # noqa: BLE001 - never fail the request over a probe error
        return False  # unreadable window -> cannot prove room -> fail closed
    if not isinstance(window, int) or window <= 0:
        return False  # no usable window (incl. DoS sentinel) -> fail closed
    room = window - int(prompt_tokens)
    return room > rmt + _line1_min_call_tokens(request)


_LINE1_THINK_END = "</think>"


def _line1_split_reasoning_for_tool_parse(reasoning_parser, text):
    """LINE① (#558, codex r4 #4) — upstream-faithful reasoning-first split.

    Return the post-``</think>`` content the tool parser should see. NEVER returns
    the raw full text: the caller invokes this ONLY for an ENGAGED gate, where the
    real call is guaranteed AFTER ``</think>``, so exposing the ``<think>`` span to
    the tool parser (even on a parser error) would re-open the very leak this closes.

    This mirrors what vLLM (``Parser.parse``: ``reasoning, content =
    extract_reasoning(model_output)`` then ``_extract_tool_calls(content)``) and
    SGLang (``_build_chat_response``: ``parse_non_stream`` then ``_process_tool_
    calls`` on the cleaned text) do for EVERY reasoning model — split reasoning off
    FIRST, then parse tool calls only on the remainder. Because the split runs on
    the DECODED string, a tool-call opener that appears inside ``<think>`` is
    discarded before the tool parser ever sees it. That is the structural (not
    best-effort) close for codex r4 #4: masking the opener token id at generation
    time cannot prove the trigger TEXT is unspellable inside the think span, but
    reasoning-first extraction discards that span before the parser runs.

    KNOWN RESIDUAL (codex r7 #1), matching upstream: the split boundary is the
    DECODED ``</think>`` text, whereas the runtime grammar gate opens on the ATOMIC
    ``</think>`` token id (``ReasonerGrammarObject``: ``int(t) == reasoning_end_id``).
    The two agree for every honest model (a reasoning model emits ``</think>`` as its
    template's atomic special token), but an ADVERSARIAL model that sub-token-SPELLS
    both ``</think>`` and a tool opener inside its reasoning could plant a false text
    boundary the splitter honours. We deliberately do NOT preserve a token-id
    boundary here: (a) vLLM/SGLang — the sources this mirrors — also split on decoded
    text and carry the same residual, so closing it would EXCEED the upstream
    contract raullen scoped this to; (b) it is strictly NON-REGRESSIVE — the pre-line①
    path parsed tool calls on the ENTIRE raw output including all reasoning, so
    reasoning-first extraction only ever SHRINKS this surface; (c) the coupled budget
    force-closes the real atomic ``</think>`` regardless, so a well-behaved call still
    lands after the true boundary. A token-id-anchored split (thread the gen-time gate
    position into post-processing) is the sound-but-beyond-upstream follow-up.

    FAIL CLOSED (codex r5 #3, r6 B2/B3): the configured ``cfg.reasoning_parser``
    (consistent with ``_finalize_content_and_reasoning``) is tried first, but its
    ``content`` is trusted ONLY when the parser POSITIVELY identified a reasoning
    span (``reasoning is not None``). A parser that reports "no reasoning found" as
    ``(None, text)`` returns the FULL raw output as ``content``; trusting that would
    re-open the leak (codex r6 B2), so on ``reasoning is None`` we ignore ``content``
    and fall through to the literal split. When the parser is absent, raises, or
    found no reasoning we deterministically locate the span after the FIRST
    ``</think>`` literal (codex r6 B3: the FIRST close tag is the real reasoning
    boundary — a schema-valid tool argument may itself contain the literal
    ``</think>``, and splitting on the LAST occurrence would truncate the call). If
    there is no close tag the model never closed thinking, so there is no legitimate
    post-think call and we return ``""`` (the tool parser sees nothing). Either way
    the think span never reaches the parser.

    Applied ONLY when line① is engaged (the caller gates on
    ``_line1_gate_engaged``): line①'s gate + coupled thinking budget GUARANTEE the
    real forced call lands strictly AFTER ``</think>``, so parsing only post-think
    content loses nothing legitimate. Families that legitimately emit a tool call
    INSIDE ``<think>`` (minimax bare ``<invoke>``, forced-prefix hermes/qwen3) never
    engage line① — their multi-token openers fail the single-special-token gate —
    so a blanket reorder is unsafe but this gated one is not.
    """
    if reasoning_parser is not None:
        try:
            reasoning, content = reasoning_parser.extract_reasoning(text)
            # Trust ``content`` ONLY when a reasoning span was positively identified
            # (codex r6 B2). ``reasoning is None`` means the parser found no
            # reasoning and routed EVERYTHING to ``content`` (i.e. ``content`` is the
            # full raw output incl. any ``<think>`` span) — trusting it re-opens the
            # leak, so fall through to the deterministic literal split instead.
            # ``reasoning is not None`` + ``content is None`` = all-reasoning /
            # Case-4 (no legitimate post-think call), so the tool parser sees "".
            if reasoning is not None:
                return content or ""
        except Exception:  # noqa: BLE001 - parser bug must not re-open the leak
            pass  # fall through to the deterministic literal split (fail closed)
    # No parser, it raised, or it found no reasoning: fail closed on the ``</think>``
    # literal. Take the suffix after the FIRST close tag (the real reasoning
    # boundary; a later ``</think>`` inside a tool argument must NOT truncate the
    # call — codex r6 B3); no close tag => still thinking => "" (no call).
    idx = text.find(_LINE1_THINK_END)
    if idx == -1:
        return ""
    return text[idx + len(_LINE1_THINK_END) :]


def _line1_should_probe_seed(request, resolved_thinking) -> bool:
    """LINE① (#558): true iff this request is a CANDIDATE for the reasoning-
    gated forced grammar, so the synchronous seed-state render is worth doing.

    Requires ALL of: a FORCED (``required`` / named) tool choice — never
    ``auto`` / ``none`` (codex: don't run the two-render prefix probe for
    choices the builder never gates on); a thinking model
    (``resolved_thinking is True``); a set thinking budget
    (``reasoning_max_tokens >= 0`` — the coupled generation-time force-close is
    what makes the runtime token-id gate provably open); ``max_tokens`` with room
    for the call past that budget (``_line1_completion_limit_ok`` — codex #4); and
    tools present. The seed-state ``"open"`` classification, the ``</think>``-id
    resolution, and the stop-conflict guard (codex #2) happen AFTER this cheap,
    pure, front-line gate.
    """
    if not request.tools or resolved_thinking is not True:
        return False
    rmt = getattr(request, "reasoning_max_tokens", None)
    if rmt is None or rmt < 0:
        return False
    if not _line1_completion_limit_ok(request):
        return False
    choice = _normalize_tool_choice_for_grammar(getattr(request, "tool_choice", None))
    return choice is not None and choice["mode"] != "auto"


def _line1_probe_seed(engine, cfg, request, messages, resolved_thinking):
    """LINE① seed-state probe — SYNCHRONOUS, run INSIDE the admission-gated build
    slot (codex r2 #3 + r3 #5).

    The seed-state classification needs the template's isolated generation-prefix
    delta (``_template_generation_prefix`` — a full ``apply_chat_template`` render +
    tokenization). r3 #5 (DoS): the earlier revision submitted this render to the
    SHARED default executor from the route BEFORE the grammar-build admission gate,
    so a flood of concurrent / abandoned forced-tool requests could queue unbounded
    render work and starve unrelated ``run_in_executor`` users. It now runs
    SYNCHRONOUSLY from within ``_maybe_build_tool_grammar_processor``, which itself
    executes only inside a SLOT of the bounded, admission-gated tool-grammar
    executor (``_offload_tool_grammar_build`` → ``_try_admit_tool_grammar_build``).
    So the render is bounded by the SAME compile-admission cap as the build it feeds
    — no separate unbounded queue, and the single render is reused for both the gate
    decision and the coupled budget (no second render).

    Returns ``(prefix, seed_open)`` — or ``(_LINE1_SEED_UNSET, False)`` when line①
    is not a candidate or the render fails (an MLLM engine may reject
    ``build_prompt``); line① then declines to the forced-prefix fallback
    (non-regressive).
    """
    if getattr(
        request, "continue_final_message", False
    ) or not _line1_should_probe_seed(request, resolved_thinking):
        return _LINE1_SEED_UNSET, False

    from ..api.reasoning_budget import reasoning_seed_state

    try:
        prefix = _template_generation_prefix(
            engine, messages, request.tools, resolved_thinking
        )
    except Exception as exc:
        logger.debug(
            "line①: generation-prefix render failed for model=%s (%s: %s) — "
            "declining the gated grammar (forced-prefix fallback)",
            getattr(cfg, "model_path", None) or getattr(cfg, "model_name", None),
            type(exc).__name__,
            exc,
        )
        return _LINE1_SEED_UNSET, False
    if prefix is None:
        return _LINE1_SEED_UNSET, False
    seed_open = (
        reasoning_seed_state(prefix, getattr(cfg, "reasoning_parser_name", None))
        == "open"
    )
    return prefix, seed_open


def _resolve_tool_start_exclusion_ids(parser, tokenizer, flat_tools) -> tuple[int, ...]:
    """LINE① (#558, codex #3): the tool-call opener token id(s) to MASK while the
    reasoning gate is closed (SGLang ``think_excluded_token_ids``).

    Resolve the family's wire ``trigger`` from the parser's ``structure_info`` —
    the SAME source ``build_tool_grammar`` uses (e.g. hermes/qwen3 ``<tool_call>``,
    gemma4 ``<|tool_call>``) — and keep it ONLY when it encodes to a SINGLE special
    token on this tokenizer. That single-token requirement is what makes masking
    surgical: it forbids exactly the opener marker during ``<think>`` without
    touching ordinary reasoning bytes (a multi-token trigger would require masking
    its first piece, e.g. ``<``, which would corrupt legitimate reasoning).

    ALL-OR-NOTHING across the forced set (codex r3 #3): a ``required`` choice may
    span SEVERAL tools, and the model is free to open ANY of them during
    reasoning. If even one eligible tool's opener does not resolve to a single
    special token, masking the resolved subset leaves the unresolved tool's opener
    emittable inside ``<think>`` — a hole the caller's ``non-empty`` admission gate
    would not catch. So we return ``()`` the moment ANY tool's trigger is
    missing / non-string / multi-token / unresolvable, declining the whole gate to
    the forced-prefix fallback rather than protecting only part of the set. Returns
    ``()`` on any failure (no ``structure_info``, no tools, or any unresolvable /
    multi-token trigger).
    """
    try:
        info_fn = getattr(parser, "structure_info", None)
        if info_fn is None or not flat_tools:
            return ()
        get_info = info_fn()
        if get_info is None:
            return ()
        from ..api.reasoning_budget import _encode_single_special

        seen: set[int] = set()
        for tool in flat_tools:
            si = get_info(tool.get("name"))
            trigger = getattr(si, "trigger", None) if si is not None else None
            if not isinstance(trigger, str) or not trigger:
                return ()  # unresolved opener -> decline the WHOLE gate (codex r3 #3)
            tid = _encode_single_special(tokenizer, trigger)
            if tid is None:
                return ()  # multi-token / non-special opener -> decline the WHOLE gate
            seen.add(tid)
        return tuple(sorted(seen))
    except Exception:
        # Best-effort hardening only — never fail the request over it.
        return ()


def _log_tool_grammar(request, status):
    logger.info(
        "tool-grammar request=%x model=%r admission=%s",
        id(request),
        getattr(request, "model", None),
        status,
    )


def _tool_grammar_skip_reason(cfg, request):
    if _constrain_tools_opted_out():
        return "operator_opt_out"
    if not getattr(request, "tools", None):
        return "no_tools"
    if not getattr(cfg, "tool_call_parser", None):
        return "no_parser"
    if not _tool_parser_supports_grammar(cfg):
        return "parser_unsupported"
    choice = _normalize_tool_choice_for_grammar(getattr(request, "tool_choice", None))
    if choice is None:
        return "tool_choice"
    if choice["mode"] == "auto" and not _tool_parser_auto_safe(cfg):
        return "parser_auto_unsafe"
    return "schema_bounds"


def _maybe_build_tool_grammar_processor(
    engine, cfg, request, messages=None, resolved_thinking=None
):
    """Build a per-request ``GrammarLogitsProcessor`` for #558, or ``None``.

    Non-breaking: returns ``None`` (today's free-form-then-parse fallback)
    whenever anything is missing — env opt-out, no tools, no family parser,
    ``tool_choice`` not in the constrained set (auto/required/named), the
    parser opts out of ``structure_info``, llguidance unavailable, or the
    tokenizer cannot back an ``LLTokenizer``.

    Re-runs the cheap eligibility checks (so it stays correct when called
    directly, e.g. from tests) before the heavy path; the route gates on
    ``_tool_grammar_eligible`` first to keep the offload off the hot path.

    LINE① (#558, r3 #5): the reasoning-gate seed-state probe (``_line1_probe_seed``)
    runs HERE, inside this admission-gated executor slot, rather than on the shared
    default executor before admission — so its template render is bounded by the
    compile-admission cap. ``messages`` / ``resolved_thinking`` are the render
    inputs; when absent (a direct unit-test call) the probe short-circuits to
    non-candidate and line① stays disengaged. When the gate DOES engage, the
    rendered prefix is stashed on the returned processor as ``_line1_seed_prefix``
    so the route can reuse it for the coupled budget (no second render).
    """
    if not _tool_grammar_eligible(cfg, request):
        _log_tool_grammar(request, "skipped:" + _tool_grammar_skip_reason(cfg, request))
        return None

    choice = _normalize_tool_choice_for_grammar(getattr(request, "tool_choice", None))
    if choice is None:  # pragma: no cover - _tool_grammar_eligible already gated
        return None  # "none" / malformed object form -> no grammar (free-form)

    # LINE① (#558, r3 #5): seed-state probe runs HERE (bounded by this slot's
    # admission), not on the shared default executor before the gate. Returns
    # ``(_LINE1_SEED_UNSET, False)`` for a non-candidate / render failure / a
    # direct unit-test call with no ``messages``.
    _line1_seed_prefix, reasoning_seed_open = _line1_probe_seed(
        engine, cfg, request, messages, resolved_thinking
    )

    try:
        from ..api.tool_grammar import (
            HAS_LL_TOKENIZER,
            HAS_LLGUIDANCE,
            GrammarLogitsProcessor,
            build_tool_grammar,
            get_lltokenizer,
            model_stop_token_ids,
            resolve_reasoning_sentinels,
        )
        from ..tool_parsers import ToolParserManager

        tokenizer = getattr(engine, "tokenizer", None)
        if tokenizer is None:
            _log_tool_grammar(request, "skipped:no_tokenizer")
            return None
        # Resolve the ``LLTokenizer`` FIRST (codex #558-PR3 nit): a tokenizer
        # already memoized as unsupported returns ``None`` here without paying
        # the client-controlled grammar compile below. ``get_lltokenizer`` is a
        # cache hit in steady state, so this reorder is free on the hot path and
        # avoids compiling a grammar we'd only discard.
        lltok = get_lltokenizer(tokenizer)
        if lltok is None:
            cause = "tokenizer_unsupported"
            if not HAS_LLGUIDANCE:
                cause = "no_llguidance"
            elif not HAS_LL_TOKENIZER:
                cause = "no_lltokenizer"
            _log_tool_grammar(request, "skipped:" + cause)
            return None
        parser_cls = ToolParserManager.get_tool_parser(cfg.tool_call_parser)
        parser = parser_cls(tokenizer=tokenizer)

        if _auto_tool_grammar_declined_for_native_wire(
            engine, cfg, request, parser=parser
        ):
            _log_tool_grammar(request, "skipped:native_wire_mismatch")
            return None

        # Flatten OpenAI tools -> [{name, parameters}] for the grammar builder.
        flat_tools = []
        for t in request.tools:
            fn = t.function if hasattr(t, "function") else t.get("function", t)
            name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
            if not name:
                _log_tool_grammar(request, "skipped:missing_tool_name")
                return None
            has_params = (
                ("parameters" in fn)
                if isinstance(fn, dict)
                else hasattr(fn, "parameters")
            )
            params = (
                fn.get("parameters")
                if isinstance(fn, dict)
                else getattr(fn, "parameters", None)
            )
            # ABSENT (or null) ``parameters`` == the tool takes NO arguments.
            # Use a CLOSED empty-object schema so the grammar forbids ANY key,
            # rather than the open ``{"type":"object"}`` (whose implicit
            # ``additionalProperties: true`` would let the model hallucinate
            # arbitrary arguments into a no-arg call — codex #558-PR3). An
            # explicitly-supplied schema (including a bare ``{}`` = allow-any)
            # is preserved verbatim; only the absent/None case is defaulted.
            if not has_params or params is None:
                params = {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                }
            flat_tools.append({"name": name, "parameters": params})

        # Select the builder quantifier from the tagged mode (#558 PR-5):
        #   * ``auto``     -> pass ``"auto"``: the (...)* grammar, may emit ZERO
        #     calls (free text / reasoning) OR one-or-more structured calls. The
        #     model is never FORCED to call — this is the auto-path semantics.
        #   * ``required`` -> pass ``"required"``: the (...)+ grammar forces ≥1.
        #   * ``named``    -> narrow to the single target tool BELOW, then pass
        #     ``"required"`` over the 1-element list == a single forced tool.
        #
        # For NAMED we sidestep the builder's own name-string path entirely: a
        # tool literally named ``"required"``/``"auto"`` can never be misread as
        # an enum, because we resolve the target from the tagged form's ``name``
        # and feed the builder a narrowed list + the ``"required"`` quantifier.
        builder_choice = "auto" if choice["mode"] == "auto" else "required"
        if choice["mode"] == "named":
            target = choice["name"]
            narrowed = [t for t in flat_tools if t["name"] == target]
            if not narrowed:
                # Named target not in tools. The #445 route handler already
                # 400s this case before we get here, but stay defensive:
                # free-form fallback rather than an empty/forcing grammar.
                _log_tool_grammar(request, "skipped:unknown_named_tool")
                return None
            flat_tools = narrowed

        # Constrain required/named requests to exactly one call when parallel
        # calls are disabled. Auto keeps its normal zero-or-more grammar:
        # forbidding a second opener mid-generation can make the model
        # degenerate into garbage text until the token limit. The reference
        # behavior caps auto calls after parsing instead; both buffered and
        # streaming responses already keep only the first parsed call.
        # True/unset preserve the mode's default quantifier.
        single_call = (
            getattr(request, "parallel_tool_calls", None) is False
            and choice["mode"] != "auto"
        )

        # Reasoning-tolerant grammar (design §5 path A, #558 PR-4). Bake the
        # model's reasoning-boundary special tokens (``<think>``/``</think>``)
        # into the grammar's FREE PREFIX so a thinking-enabled model may emit
        # its ``<think>...</think>`` block and THEN produce a grammar-enforced
        # tool call. GROUND TRUTH: a bare ``TAG_TEXT`` byte-regex prefix CANNOT
        # match a ``<think>`` special token — path A only works once those
        # tokens are enumerated as special-token refs in the prefix. We derive
        # them from the configured reasoning parser and keep only the ones that
        # are single special tokens on THIS tokenizer; a non-reasoning model (no
        # parser / text markers) yields ``()`` and the PR-3 non-reasoning
        # grammar unchanged.
        reasoning_sentinels = resolve_reasoning_sentinels(
            getattr(cfg, "reasoning_parser_name", None), tokenizer
        )

        # LINE① (#558): reasoning-GATED forced grammar. A forced/named tool call
        # on a reasoning model normally opts OUT (``build_tool_grammar`` :2068)
        # to the forced-prefix lever, because a bounded forced grammar would
        # force the trigger at token 0 and leave the prompt ``<think>`` unclosed
        # (the qwen3 parser then buries the whole call in ``reasoning_content``).
        # That opt-out is LIFTED here: build the PLAIN (non-reasoning) bounded
        # forced grammar but hold its mask OFF behind a runtime TOKEN-ID gate
        # until ``</think>`` is decoded, and COUPLE a generation-time thinking
        # budget (Option B) that force-closes ``</think>`` inside the think span —
        # the exact shape SGLang's ``ReasonerGrammarObject`` and vLLM's
        # reasoning-gated structured output use. The route installs that coupled
        # budget by passing ``allow_tools`` to ``_build_reasoning_budget_processor``
        # EXACTLY when this gate is set (``GrammarLogitsProcessor.reasoning_gate_
        # id``), so the budget is GUARANTEED to force ``</think>`` and the gate is
        # provably guaranteed to open (no infinite-wait regression). Because the
        # mask is OFF through the whole ``<think>`` span, the force-closed
        # ``</think>`` lands before any tool-call token can exist — safe despite
        # vLLM #44676 (that footgun is the UNGATED auto/parser path we never take).
        #
        # The engage predicate is the seed-state "open" classification (the
        # template PREFILLS an unclosed ``<think>``) plus a set budget — precisely
        # when the coupled budget installs a SEEDED force-close. We additionally
        # re-verify ``</think>`` is a single in-vocab id (the same
        # ``resolve_think_token_ids`` + width check ``build_reasoning_budget_
        # processor`` applies), so line① declines in the identical corner the
        # budget declines. "emit"/"ambiguous"/no-budget requests never set
        # ``reasoning_seed_open`` and keep the forced-prefix fallback — strictly
        # non-regressive; the "emit" (model-emitted-``<think>``) scope is a
        # tracked follow-up.
        _line1_gate_id = None
        _line1_tool_start_ids: tuple[int, ...] = ()
        if choice["mode"] != "auto" and reasoning_seed_open:
            from ..api.reasoning_budget import (
                reasoning_stop_conflicts,
                resolve_think_token_ids,
            )

            _parser_name = getattr(cfg, "reasoning_parser_name", None)
            _t_start, _t_end = resolve_think_token_ids(tokenizer, _parser_name)
            _vocab = _engine_output_vocab_size(engine)
            # SGLang ``think_excluded_token_ids``: mask the tool-call opener token
            # WHILE the gate is closed, so the model cannot begin a tool call inside
            # ``<think>`` via its NATURAL opener and the coupled budget's forced
            # ``</think>`` does not land inside a tool-call envelope. Resolved from
            # the parser's ``structure_info`` trigger (the SAME source the grammar
            # builder uses) and kept ONLY when it is a single special token on this
            # tokenizer, and only when EVERY forced tool's opener so resolves (codex
            # r3 #3 — all-or-nothing). A RESOLVED exclusion is a PRECONDITION for
            # gating (codex r2 #1): a family whose opener is multi-token /
            # unresolvable does NOT get the gate (it keeps the forced-prefix
            # fallback), rather than getting an unprotected gate.
            #
            # SCOPE (codex r3 #4 / r4 #4): this masks the opener's SPECIAL TOKEN id
            # at GENERATION time — the way a trained reasoning model actually emits a
            # tool call. On its own it is NOT a structural proof that the trigger
            # TEXT (e.g. ``<tool_call>``) can never appear: a model could in principle
            # spell it out as ordinary subtokens inside ``<think>``. That residual is
            # now closed at the EXTRACTION layer, which is what actually determines
            # whether a marker becomes a tool call: the non-streaming path splits
            # reasoning off FIRST and parses tool calls only on the post-``</think>``
            # remainder (``_line1_split_reasoning_for_tool_parse``, mirroring
            # vLLM/SGLang), and the streaming path gates the MiniMax tool-markup
            # redirect OFF for line① (``StreamingPostProcessor._line1_gate_engaged``)
            # so an in-``<think>`` marker stays in reasoning. Because both operate on
            # the DECODED text, they are spelling-agnostic — a subtoken-spelled opener
            # inside ``<think>`` is discarded before any tool parser sees it. So the
            # opener mask removes the natural generation path (best-effort) AND the
            # reasoning-first extraction makes the think span structurally invisible
            # to tool parsing (guaranteed). See the design note / PR body.
            _line1_tool_start_ids = _resolve_tool_start_exclusion_ids(
                parser, tokenizer, flat_tools
            )
            # AUTHORITATIVE gate decision — mirror ALL of the coupled budget's
            # install conditions so the gate NEVER engages when the budget would
            # decline (which would strand the gate with no force-close), AND require
            # the opener exclusion so the closed span is protected:
            #   * ``</think>`` resolves to a single in-vocab id;
            #   * ``_line1_completion_limit_ok`` — ``max_tokens`` leaves room for the
            #     call past the force-close (codex #4);
            #   * NOT ``reasoning_stop_conflicts`` — the budget declines (keeps the
            #     post-hoc cap) when the client lists ``</think>`` in ``stop``, so the
            #     gate must decline too (codex #2);
            #   * NOT ``_line1_stop_conflicts_with_forced_output`` — a client ``stop``
            #     overlapping the forced wire opener would truncate the GENERATED call
            #     (the forced-prefix path prompt-injects that opener, immune) (codex
            #     r12 #3). The openers are derived from ``structure_info`` triggers
            #     INDEPENDENTLY of any fixed function name, so ``required`` with several
            #     tools is covered too, and a boundary-spanning stop also declines
            #     (codex r13 #1);
            #   * ``_line1_tool_start_ids`` non-empty — opener exclusion guaranteed
            #     (codex r2 #1).
            # On decline we leave ``reasoning_sentinels`` INTACT so
            # ``build_tool_grammar`` hits the :2068 forced+reasoning opt-out →
            # ``None`` → the forced-prefix fallback (non-regressive).
            if (
                _t_end is not None
                and _vocab is not None
                and 0 <= _t_end < _vocab
                and _line1_completion_limit_ok(request)
                and _line1_tool_start_ids
                and not reasoning_stop_conflicts(
                    getattr(request, "stop", None), _parser_name
                )
                and not _line1_stop_conflicts_with_forced_output(
                    getattr(request, "stop", None),
                    _line1_forced_wire_openers(parser, flat_tools, cfg, request),
                )
            ):
                _line1_gate_id = _t_end
                # Empty the reasoning refs so ``build_tool_grammar`` takes the
                # NON-reasoning constrained path (bypasses the :2068 opt-out and
                # the free-prefix path-A grammar); the runtime id gate is the
                # reasoning lever instead.
                reasoning_sentinels = ()
            else:
                # Not gating — drop any resolved exclusion so it is never passed
                # without an active gate (the processor ignores it then anyway).
                _line1_tool_start_ids = ()

        grammar = build_tool_grammar(
            flat_tools,
            builder_choice,
            parser,
            single_call=single_call,
            reasoning_sentinels=reasoning_sentinels,
        )
        if grammar is None:
            _log_tool_grammar(
                request,
                "skipped:builder_declined"
                if HAS_LLGUIDANCE
                else "skipped:no_llguidance",
            )
            return None

        # Reasoning-aware delay (design §5) is baked into the GRAMMAR (path A
        # above), NOT a runtime gate. The runtime gate (path B) is a
        # ground-truth-corrected FOOTGUN: a model that emits NO reasoning (no
        # ``</think>``) would keep the mask OFF forever and defeat the constraint
        # entirely (observed on qwen3.5 tool_choice=required); and toggling the
        # mask mid-stream desyncs the matcher on multi-token ``</think>``
        # boundaries. So we pass ``reasoning_end_token=None`` — the grammar's
        # reasoning-tolerant free prefix is the correct and only reasoning lever
        # for triggered structural tags (matches vLLM's same-step exception).
        # Re-admit the model's stop/eos tokens at accepting grammar states so a
        # forced (required/named) call TERMINATES after one call instead of
        # looping (0.10.16 dogfood P1-①). Without this, a family whose learned
        # turn-terminator is not the tokenizer's single grammar-EOS — Gemma-4
        # ends a tool-call turn with ``<turn|>`` / ``<|tool_response>``, not
        # ``<eos>`` — can never emit a stop under the mask and repeats the
        # identical call until ``max_tokens``. Qwen/gpt-oss are unaffected (their
        # terminator is already grammar-allowed at the accepting state).
        stop_ids = model_stop_token_ids(tokenizer)
        processor = GrammarLogitsProcessor(
            lltok,
            grammar,
            reasoning_end_token=None,
            reasoning_end_id=_line1_gate_id,
            think_excluded_ids=_line1_tool_start_ids,
            tokenizer=tokenizer,
            stop_token_ids=stop_ids,
        )
        # A broken matcher (grammar failed to compile) masks NOTHING. Returning
        # it here would set ``grammar_logits_processor`` on the request, which
        # in turn disables the forced-prefix fallback at the call site while
        # producing fully-unconstrained output — strictly worse than either
        # lever alone (codex #558-PR3). Fall back to free-form/forced-prefix.
        if processor.is_broken():
            _log_tool_grammar(request, "skipped:compile_failed")
            logger.error("tool-grammar: grammar failed to compile; free-form fallback")
            return None
        # LINE① (#558, r3 #5): stash the seed render on the (gated) processor so the
        # route reuses it for the coupled budget instead of rendering a second time.
        # Only meaningful when the gate engaged (``_line1_gate_id`` set); harmless
        # otherwise (the route reads it only when ``reasoning_gate_id is not None``).
        if _line1_gate_id is not None and _line1_seed_prefix is not _LINE1_SEED_UNSET:
            processor._line1_seed_prefix = _line1_seed_prefix
        _log_tool_grammar(request, "armed")
        return processor
    except Exception:
        _log_tool_grammar(request, "skipped:build_failed")
        logger.exception("tool-grammar: failed to build processor; free-form fallback")
        return None


async def _offload_tool_grammar_build(
    engine, cfg, request, messages=None, resolved_thinking=None
):
    """Off-loop, admission-gated build of a ``GrammarLogitsProcessor`` (or None).

    Extracted from the chat route so the admission gate is directly testable
    (codex #558-PR3 blocking): the eligibility gate + ``_try_admit`` MUST run
    before any ``submit`` so a compile flood past the cap never queues unbounded
    work. Returns ``None`` (free-form fallback) when the request is ineligible,
    admission is refused (at capacity), submission fails, or the build errors.

    A CANCELLED caller (client disconnect) does NOT return ``None``: the
    ``asyncio.CancelledError`` is deliberately NOT caught here — it propagates to
    unwind the request (codex #558-PR3 round-7 nit). The underlying compile is
    ``asyncio.shield``-ed, so it keeps running to genuine completion and releases
    its admission slot via the done-callback; only the caller's await is
    abandoned.

    The cheap eligibility gate runs SYNCHRONOUSLY so the vast majority of traffic
    (no tools, ``"auto"``/``"none"``) never enters the thread pool. Only an
    eligible+admitted request pays the off-loop build — it compiles a
    client-controlled grammar and, on the first request for a tokenizer, does the
    ~1s ``LLTokenizer`` build; running that inline would block the event loop.

    Admission is released via ``add_done_callback`` on the UNDERLYING
    ``concurrent.futures.Future`` — NOT a ``try/finally`` around the await
    (codex #558-PR3 blocking). A ``finally`` fires the instant the AWAIT is
    cancelled (client disconnect) while the worker keeps compiling; a disconnect
    flood would then release slots early and let more than the cap run at once.
    The done-callback fires only when the compile ACTUALLY finishes (success,
    error, or cancel), so admission stays accurate under cancellation.
    """
    # Eligibility (env / tools / parser / choice / schema bounds) THEN admission
    # — both must pass before we submit. Refused admission (at capacity) skips
    # the offload and falls back to free-form rather than queueing unbounded work.
    if not _tool_grammar_eligible(cfg, request):
        _log_tool_grammar(request, "skipped:" + _tool_grammar_skip_reason(cfg, request))
        return None
    if not _try_admit_tool_grammar_build():
        _log_tool_grammar(request, "skipped:admission_full")
        # DELIBERATE AVAILABILITY DEGRADE (NOT fail-closed) — codex #558-PR5.
        # The bounded compile-admission pool is saturated, so this request falls
        # back to the pre-#558 free-form tool-parsing path instead of being
        # rejected. Free-form here is the SAME behavior as the operator opt-out /
        # base engine (no NEW failure mode under load), which we prefer over
        # fail-closed's hurt to availability. We LOG it (WARNING, not silent) so
        # the degrade is observable — an operator seeing this frequently should
        # raise ``_TOOL_GRAMMAR_MAX_INFLIGHT``. The structural guarantee is
        # therefore best-effort under saturation, not an unconditional promise
        # (see the policy comment at the chat-route call site).
        logger.warning(
            "tool-grammar: compile-admission pool full (>= %d in-flight); "
            "request degrades to free-form tool parsing (availability policy — "
            "raise the compile-pool cap if this is frequent)",
            _TOOL_GRAMMAR_MAX_INFLIGHT,
        )
        return None
    try:
        fut = _get_tool_grammar_build_executor().submit(
            _maybe_build_tool_grammar_processor,
            engine,
            cfg,
            request,
            messages,
            resolved_thinking,
        )
    except Exception:
        # Submission itself failed (e.g. pool shut down): the compile never ran,
        # so release the reserved slot synchronously and fall back.
        _release_tool_grammar_build()
        _log_tool_grammar(request, "skipped:submission_failed")
        logger.exception("tool-grammar: compile submission failed; free-form")
        return None
    track_build = getattr(engine, "track_tool_grammar_build", None)
    if callable(track_build):
        track_build(fut)
    fut.add_done_callback(lambda _f: _release_tool_grammar_build())
    try:
        # ``asyncio.shield`` wraps the ``wrap_future`` await so a CANCELLED caller
        # (client disconnect) does NOT propagate the cancel into the underlying
        # ``concurrent.futures.Future`` (codex #558-PR3 blocking). Without the
        # shield, ``wrap_future`` calls ``fut.cancel()`` on caller cancellation:
        # if the work item is still QUEUED (all workers busy), it is marked
        # cancelled and the done-callback releases admission WHILE the (now-dead)
        # ``_WorkItem`` still sits in the executor's unbounded internal queue —
        # a submit/cancel flood could then grow that queue past the admission cap.
        # Shielded, a cancelled caller unwinds the request (``CancelledError``
        # still propagates out of ``shield``) but the compile runs to genuine
        # completion and its slot is released — and its queue slot reclaimed —
        # only when the work item actually finishes. Admission stays an accurate
        # bound on in-flight + queued compiles under a disconnect flood.
        return await asyncio.shield(asyncio.wrap_future(fut))
    except Exception:
        # A build error leaves the slot to the done-callback above; fall back to
        # free-form for this request. (``CancelledError`` is a ``BaseException``,
        # so it is NOT swallowed here — it propagates to unwind the request while
        # the shielded compile keeps running to release its slot on completion.)
        # Log it (codex #558-PR3 nit): the inner builder already swallows its own
        # exceptions, so anything surfacing HERE is unexpected and must not be
        # silently indistinguishable from an intentional free-form fallback.
        _log_tool_grammar(request, "skipped:offload_failed")
        logger.exception("tool-grammar: off-loop build failed; free-form fallback")
        return None


def _recover_partial_tool_args(
    raw_text: str | None, expected_name: str | None = None
) -> str | None:
    """Best-effort recovery of a JSON arguments object from a malformed
    model response under ``tool_choice="required"``.

    Designed for the D-TOOLCHOICE-R1 T3 case: qwen3 + tool_choice=
    required emits something like ::

        <tool_call>
        {"name": "add_numbers", "arguments": 4128, 7591}
        </parameter>
        </function>
        </tool_call>

    where the parser's strict pattern fails (``arguments`` is not a
    JSON object) so the chat route synthesises a call with empty
    ``"{}"`` arguments. The empty-args result is uselessly opaque for
    the client — but the raw text itself often contains enough signal
    to reconstruct *something* better than ``"{}"``. Two recovery
    routes are tried, both bounded so a hostile or genuinely
    unparseable response degrades safely back to ``None``:

    1. **Strict object body.** If the raw text contains a literal
       ``"arguments":`` followed by a balanced JSON object, return
       that object's text. This handles the common case where the
       model emitted valid JSON but failed an outer wrapper (closing
       tag missing, wrong wrapper element).

    2. **No structural recovery possible.** Return ``None``. The
       caller falls back to the existing ``"{}"`` default.

    Intentionally narrow: we do NOT try to coerce the malformed
    qwen3 shape ``"arguments": 4128, 7591`` into a positional-args
    interpretation — there is no schema-agnostic way to map two bare
    integers to named parameters without guessing. The fallback to
    ``"{}"`` plus a downstream ``_validate_tool_call_params`` warning
    is the right contract for that case (the client retries with a
    clearer prompt or a named-function ``tool_choice``).

    codex r4 BLOCKING #1: when ``expected_name`` is provided, also
    verify that the recovered candidate is paired with a
    ``"name": "<expected>"`` field in the same wire span. Without
    this gate, a synth for a named ``tool_choice`` whose target is
    ``"my_target"`` could pick up an unrelated
    ``{"name": "other_tool", "arguments": {...}}`` block elsewhere
    in the response and ship ``other_tool``'s args under the
    forced target's name — a subtle correctness bug because the
    synthesized call's ``function.name`` would not match the args'
    intended schema. We REQUIRE a name match within a 512-byte
    window of the ``"arguments"`` marker (covers a typical inner
    wire body), and FALL BACK to ``"{}"`` (return ``None``) when no
    match exists.
    """
    if not raw_text:
        return None
    text = raw_text
    n = len(text)

    # Wire markers that signal a real tool-call body. When at least
    # one occurrence of ``"arguments":`` sits INSIDE such a span,
    # restrict the search to those — the prose example before the
    # wire span (e.g. a docstring quoting the JSON shape) is then
    # ignored entirely. When NONE of the occurrences are inside a
    # wire span, fall back to scanning the full text (handles the
    # bare-JSON case where the model emitted a raw call with no
    # wrapper).
    #
    # codex r2 BLOCKING: previously this returned the FIRST
    # parseable ``"arguments": {...}``; a docstring-style leading
    # example (``the JSON shape is "arguments": {"a": 0}``) would
    # then beat the actual malformed call further down the response
    # and we'd ship the example's arguments to the client. The fix
    # uses two heuristics in order:
    #
    #   1. PREFER any candidate INSIDE a tool-call wire span
    #      (``<tool_call>...``, ``<function=...>``, DeepSeek envelope
    #      markers, ``[TOOL_CALLS]``, ``<|python_tag|>``). Among
    #      those, pick the LAST parseable one (most-recent intent).
    #   2. If no candidates land inside a wire span, accept the LAST
    #      parseable candidate anywhere in the text — still
    #      preferring "later" because the tool wire is conventionally
    #      at the end of a response.
    _WIRE_SPAN_OPENERS = (
        "<tool_call>",
        "<function=",
        "<function>",
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁call▁begin｜>",
        "[TOOL_CALLS]",
        "<|python_tag|>",
        "<|tool_calls_section_begin|>",
        "<minimax:tool_call>",
        "<invoke",
        "<arg_key>",
    )

    def _scan_balanced_object_at(start_brace: int) -> tuple[int, str] | None:
        """Return ``(end_offset, raw_object_text)`` if the substring
        starting at ``start_brace`` is a balanced JSON object,
        ``None`` otherwise. Cap 8 KiB to avoid burning CPU on a
        malformed giant payload.
        """
        depth = 0
        in_string = False
        escape = False
        pos = start_brace
        scan_end = min(n, start_brace + 8192)
        while pos < scan_end:
            ch = text[pos]
            if escape:
                escape = False
            elif in_string:
                if ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return (pos + 1, text[start_brace : pos + 1])
            pos += 1
        return None

    # Closer counterparts (used to bound the wire-span lookback so
    # pretty-printed / verbose wire bodies aren't misclassified as
    # outside-wire just because their opener sits >256 bytes back).
    # codex r6 NIT: a fixed 256-byte lookback caused valid
    # wrapped calls with verbose metadata before ``"arguments":`` to
    # lose priority to a later prose example. We now bound the search
    # by the nearest known closer instead — if no closer sits between
    # the most recent opener and ``idx``, ``idx`` IS inside the span,
    # regardless of how far back the opener is.
    _WIRE_SPAN_CLOSERS = (
        "</tool_call>",
        "</function>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁end｜>",
        "[/TOOL_CALLS]",
        "<|tool_calls_section_end|>",
        "</minimax:tool_call>",
        "</invoke>",
        "</arg_value>",
    )

    def _open_wire_span_start(idx: int) -> int | None:
        """Return the nearest still-open wire opener before ``idx``."""
        prefix = text[:idx]
        op_pos = -1
        for opener in _WIRE_SPAN_OPENERS:
            pos = prefix.rfind(opener)
            if pos > op_pos:
                op_pos = pos
        if op_pos < 0:
            return None
        cl_pos = -1
        for closer in _WIRE_SPAN_CLOSERS:
            pos = prefix.rfind(closer)
            if pos > cl_pos:
                cl_pos = pos
        return op_pos if op_pos >= 0 and op_pos > cl_pos else None

    def _next_wire_span_closer(idx: int) -> int | None:
        """Return the nearest known wire closer after ``idx``."""
        close_pos: int | None = None
        for closer in _WIRE_SPAN_CLOSERS:
            pos = text.find(closer, idx)
            if pos != -1 and (close_pos is None or pos < close_pos):
                close_pos = pos
        return close_pos

    def _position_in_wire_span(idx: int) -> bool:
        """Is ``idx`` inside (or immediately after) a known tool-wire
        opener? We don't require a balanced closer — the qwen3 leak
        shape often has no clean closer.

        codex r6 NIT: bound the search by the nearest known
        opener/closer occurrence rather than a fixed lookback. We
        find the LATEST opener at position ``op_pos < idx`` and the
        LATEST closer at position ``cl_pos < idx``; ``idx`` is in
        the span iff ``op_pos`` exists AND ``op_pos > cl_pos``
        (so the most recent opener was not yet closed before ``idx``).
        """
        return _open_wire_span_start(idx) is not None

    def _name_pairs_with(idx: int, expected: str) -> bool:
        """Does a ``"name": "<expected>"`` (or ``"name":"<expected>"``)
        sit in the SAME wire-call block as the ``"arguments"``
        occurrence at ``idx``?

        Heuristic: the per-call block is bounded by the nearest
        wire opener BEFORE ``idx`` (we never look past it for a
        ``"name"`` literal) and either the previous ``"arguments"``
        marker OR the start of the surrounding text — whichever is
        closer. Forward we cap at the next ``"arguments"`` or 256
        bytes. This intentionally restricts the search to the
        ``"name"`` literal that belongs to THE SAME wire body as
        ``idx``, so an unrelated call's ``"name"`` further up the
        response never matches.

        codex r4 BLOCKING #1: the wire-span check alone is not enough
        because a response can contain multiple wire spans each
        with a different ``"name"``. We MUST verify the pairing,
        and the window MUST be tight enough to separate inline
        blocks (a fixed ±512-byte window let adjacent blocks pollute
        each other's pairing).
        """
        if not expected:
            return True  # No constraint when caller doesn't pass one.

        # Backward bound: if ``idx`` is inside a known wire span, use
        # that span's opener. This admits verbose DeepSeek V3.1 output
        # between ``<｜tool▁call▁begin｜>NAME<｜tool▁sep｜>`` and the
        # later JSON ``"arguments"`` object without relying on a fixed
        # byte lookback. If no opener is known, fall back to the
        # previous arguments marker to keep adjacent JSON blocks from
        # cross-pairing.
        span_start = _open_wire_span_start(idx)
        if span_start is not None:
            backward_bound = span_start
        else:
            prev_args_end = text.rfind('"arguments"', 0, idx)
            object_start = text.rfind("{", 0, idx)
            fallback_bound = (
                prev_args_end + len('"arguments"') if prev_args_end != -1 else 0
            )
            backward_bound = max(fallback_bound, object_start)
        # Forward bound: the next "arguments" marker or 256 bytes
        # forward. We cap forward TIGHTER than backward because the
        # canonical wire shape ``{"name":"X","arguments":{...}}``
        # always has ``"name"`` BEFORE ``"arguments"``.
        next_args_idx = text.find('"arguments"', idx + len('"arguments"'))
        next_closer_idx = (
            _next_wire_span_closer(idx) if span_start is not None else None
        )
        forward_bound = n
        if next_args_idx != -1:
            forward_bound = min(forward_bound, next_args_idx)
        if next_closer_idx is not None:
            forward_bound = min(forward_bound, next_closer_idx)
        window = text[backward_bound:forward_bound]
        escaped = re.escape(expected)
        # Accept TWO wire shapes for the paired ``name`` literal:
        #
        # 1. ``"name": "<expected>"`` — the JSON-bodied wire shape
        #    (hermes / qwen3 / qwen3coder / nemotron-with-JSON /
        #    most parsers).
        # 2. ``<｜tool▁call▁begin｜><expected><｜tool▁sep｜>`` — the
        #    DeepSeek V3.1 wire shape, where the name is NOT
        #    JSON-quoted; it sits between the V3.1 call-begin and
        #    sep markers. Without this shape recovery rejects every
        #    legitimate DeepSeek arg body (codex r5 BLOCKING #1).
        #
        # Both forms are searched; either match is sufficient.
        json_pair_re = re.compile(
            r'"name"\s*:\s*"' + escaped + r'"',
            re.DOTALL,
        )
        if json_pair_re.search(window):
            return True
        if not _SAFE_DEEPSEEK_TOOL_NAME_RE.fullmatch(expected):
            return False
        deepseek_begin = "<｜tool▁call▁begin｜>"
        deepseek_sep = "<｜tool▁sep｜>"
        search_pos = 0
        while True:
            begin = window.find(deepseek_begin, search_pos)
            if begin == -1:
                return False
            name_start = begin + len(deepseek_begin)
            sep = window.find(deepseek_sep, name_start)
            if sep == -1:
                return False
            if window[name_start:sep] == expected:
                return True
            search_pos = sep + len(deepseek_sep)

    # Collect every parseable candidate, tagged with whether it sits
    # inside a wire span.
    candidates_in_wire: list[str] = []
    candidates_outside_wire: list[str] = []
    search_start = 0
    while search_start < n:
        args_marker_idx = text.find('"arguments"', search_start)
        if args_marker_idx == -1:
            break
        # codex r3 NIT: the previous fixed 20-char window for the
        # colon rejected valid JSON like
        # ``"arguments"    \n   :   {...}`` (lots of pretty-print
        # whitespace). Walk past whitespace from the end of the
        # ``"arguments"`` token and then require ``:`` — no
        # arbitrary cap.
        pos = args_marker_idx + len('"arguments"')
        while pos < n and text[pos] in " \t\n\r":
            pos += 1
        if pos >= n or text[pos] != ":":
            search_start = args_marker_idx + len('"arguments"')
            continue
        # Skip whitespace after the colon, looking for the object opener.
        pos += 1
        while pos < n and text[pos] in " \t\n\r":
            pos += 1
        if pos >= n or text[pos] != "{":
            search_start = args_marker_idx + len('"arguments"')
            continue
        scan = _scan_balanced_object_at(pos)
        if scan is None:
            search_start = args_marker_idx + len('"arguments"')
            continue
        obj_end, candidate = scan
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            search_start = args_marker_idx + len('"arguments"')
            continue
        if not isinstance(parsed, dict):
            search_start = args_marker_idx + len('"arguments"')
            continue
        # codex r4 BLOCKING #1: when an expected name is set, only
        # accept this candidate if a matching ``"name"`` literal
        # sits within the same wire body. Otherwise we'd pick up
        # an unrelated tool's args and ship them under the forced
        # target's name.
        if expected_name and not _name_pairs_with(args_marker_idx, expected_name):
            search_start = obj_end
            continue
        canonical = json.dumps(parsed, ensure_ascii=False)
        if _position_in_wire_span(args_marker_idx):
            candidates_in_wire.append(canonical)
        else:
            candidates_outside_wire.append(canonical)
        search_start = obj_end

    # Prefer candidates INSIDE a wire span (the real tool call); fall
    # back to outside-wire candidates only when no wire-span match
    # existed. Within each pool, pick the LAST (rightmost) candidate
    # — the tool wire is conventionally at the end of the response,
    # so "last" is "most recent" and most likely to be the actual
    # call rather than a leading example.
    if candidates_in_wire:
        return candidates_in_wire[-1]
    if candidates_outside_wire:
        return candidates_outside_wire[-1]
    return None


# Parser-wire literal markers that MUST be scrubbed from ``content`` /
# ``reasoning_content`` when ``tool_choice="required"`` synthesises a
# call to recover from a malformed model emission (D-TOOLCHOICE-R1 T3).
# Without this scrub, the model's failed tool-call attempt — literal
# ``<tool_call>...`` text the parser couldn't extract — leaks into
# both user-visible fields.
#
# Each entry is ``(opener_regex, closer_regex_or_None)``. The scrubber
# is two-phase:
#
#   1. **Balanced pairs**: when both opener and closer are present,
#      strip the entire span ``opener…closer``. Non-greedy so
#      consecutive blocks each get their own match.
#   2. **Unmatched standalone markers**: any opener/closer literal
#      that survives phase 1 (e.g. an orphan ``</function>`` or a
#      stray ``<tool_call>`` with no closer because the model
#      truncated mid-body) gets stripped as a bare token.
#
# Critically, phase 2 strips ONLY the marker bytes themselves — it
# does NOT delete from the orphan opener to EOF. Codex r1 BLOCKING #1
# caught this: the prior ``opener.*?(?:closer|\Z)`` pattern would eat
# all trailing reasoning/prose whenever the model emitted an unclosed
# opener mid-thought. The new two-phase split preserves trailing
# content while still scrubbing the marker itself, so a model
# response shaped like ``<tool_call>{junk}</tool_call>then prose``
# yields ``then prose`` and ``<tool_call>{junk}\nthen prose`` yields
# ``{junk}\nthen prose`` (the body is left for the reasoning parser
# to consume, but the visible ``<tool_call>`` marker is gone).
#
# The list covers every wire opener/closer pair we know about
# (hermes / qwen3coder / nemotron / deepseek / glm / minimax /
# mistral / kimi / llama / harmony / gemma4 / xlam / functionary /
# granite / seed_oss / vibethinker named-XML). Adding a parser is a
# one-line addition.
_TOOL_WIRE_BALANCED_PAIRS = (
    # Hermes / qwen3 JSON-bodied wire
    (re.compile(r"<tool_call>", re.DOTALL), re.compile(r"</tool_call>", re.DOTALL)),
    # Nemotron-style XML body + bare ``<function=NAME>...``
    (re.compile(r"<function=[^>]*>", re.DOTALL), re.compile(r"</function>", re.DOTALL)),
    (re.compile(r"<function>", re.DOTALL), re.compile(r"</function>", re.DOTALL)),
    # DeepSeek V3 / V3.1 / R1-0528 envelope
    (
        re.compile(r"<｜tool▁calls▁begin｜>", re.DOTALL),
        re.compile(r"<｜tool▁calls▁end｜>", re.DOTALL),
    ),
    (
        re.compile(r"<｜tool▁call▁begin｜>", re.DOTALL),
        re.compile(r"<｜tool▁call▁end｜>", re.DOTALL),
    ),
    # GLM-4 / GLM-4.7 wrapper
    (re.compile(r"<arg_key>", re.DOTALL), re.compile(r"</arg_value>", re.DOTALL)),
    # Minimax
    (
        re.compile(r"<minimax:tool_call>", re.DOTALL),
        re.compile(r"</minimax:tool_call>", re.DOTALL),
    ),
    (re.compile(r"<invoke\b[^>]*>", re.DOTALL), re.compile(r"</invoke>", re.DOTALL)),
    # Kimi section markers
    (
        re.compile(r"<\|tool_calls_section_begin\|>", re.DOTALL),
        re.compile(r"<\|tool_calls_section_end\|>", re.DOTALL),
    ),
    # Mistral
    (
        re.compile(r"\[TOOL_CALLS\]", re.DOTALL),
        re.compile(r"\[/TOOL_CALLS\]", re.DOTALL),
    ),
)
_TOOL_WIRE_BALANCED_SPAN_RES = tuple(
    re.compile(opener_re.pattern + r".*?" + closer_re.pattern, re.DOTALL)
    for opener_re, closer_re in _TOOL_WIRE_BALANCED_PAIRS
)


# Standalone marker tokens that must be stripped even when their
# matching counterpart never arrived. Includes the qwen3 stray
# ``</parameter>`` (closing-only marker; no opener counterpart in
# any tool wire we model) and the Llama python-tag (opener-only).
_TOOL_WIRE_STANDALONE_MARKERS = (
    re.compile(r"<tool_call>"),
    re.compile(r"</tool_call>"),
    re.compile(r"<function=[^>]*>"),
    re.compile(r"<function>"),
    re.compile(r"</function>"),
    re.compile(r"</?parameter[^>]*>"),
    re.compile(r"<｜tool▁calls▁begin｜>"),
    re.compile(r"<｜tool▁calls▁end｜>"),
    re.compile(r"<｜tool▁call▁begin｜>"),
    re.compile(r"<｜tool▁call▁end｜>"),
    re.compile(r"<｜tool▁sep｜>"),
    re.compile(r"<arg_key>"),
    re.compile(r"</arg_value>"),
    re.compile(r"<minimax:tool_call>"),
    re.compile(r"</minimax:tool_call>"),
    re.compile(r"<invoke\b[^>]*>"),
    re.compile(r"</invoke>"),
    re.compile(r"<\|python_tag\|>"),
    re.compile(r"<\|tool_calls_section_begin\|>"),
    re.compile(r"<\|tool_calls_section_end\|>"),
    re.compile(r"\[TOOL_CALLS\]"),
    re.compile(r"\[/TOOL_CALLS\]"),
)


# Cross-family opener/closer set — used by phase 1.5 to catch the
# qwen3-style mixed-closer leak where the model emits ``<tool_call>``
# but closes with ``</function>`` (or some other unrelated closer).
# Any opener-to-any-closer span gets stripped in one sweep. The list
# is the union of opener and closer regex patterns we already track
# in ``_TOOL_WIRE_BALANCED_PAIRS`` plus the always-orphan ones.
#
# This is bounded — phase 1.5 only fires when an opener appears AND
# any closer-class marker appears later in the text. If neither
# qualifies, the span is left for phase 2's marker-only strip.
_CROSS_FAMILY_OPENERS = "|".join(
    [
        r"<tool_call>",
        r"<function=[^>]*>",
        r"<function>",
        r"<｜tool▁calls▁begin｜>",
        r"<｜tool▁call▁begin｜>",
        r"<minimax:tool_call>",
        r"<invoke\b[^>]*>",
        r"<arg_key>",
        r"<\|tool_calls_section_begin\|>",
        r"\[TOOL_CALLS\]",
    ]
)
_CROSS_FAMILY_CLOSERS = "|".join(
    [
        r"</tool_call>",
        r"</function>",
        r"</parameter>",
        r"<｜tool▁calls▁end｜>",
        r"<｜tool▁call▁end｜>",
        r"</minimax:tool_call>",
        r"</invoke>",
        r"</arg_value>",
        r"<\|tool_calls_section_end\|>",
        r"\[/TOOL_CALLS\]",
    ]
)
# Non-greedy ``opener…any-closer`` — catches the qwen3 ``<tool_call>``
# + ``</function>`` cross-family leak that the strict same-family
# pairs in phase 1 don't match.
_CROSS_FAMILY_SPAN_RE = re.compile(
    rf"(?:{_CROSS_FAMILY_OPENERS}).*?(?:{_CROSS_FAMILY_CLOSERS})",
    re.DOTALL,
)


# codex r6 BLOCKING #1 — leak detector. Used to tighten the
# forced/required scrub gate so that we only scrub when the
# parser's ``cleaned_text`` ACTUALLY contains wire-marker literals.
# A successful forced call whose ``cleaned_text`` is e.g. ``"OK"``
# does not get its content rewritten, which protects legitimate
# assistant prose that happens to mention ``<tool_call>`` etc.
#
# The detector is intentionally a cheap substring/regex sweep —
# it returns True on the FIRST match of any wire marker we know
# about. If new parser wires are added, they only need to be
# registered in ``_TOOL_WIRE_STANDALONE_MARKERS`` for the detector
# to pick them up (same source-of-truth as the scrub itself).
def _contains_tool_wire_literal(text: str | None) -> bool:
    """Return True iff ``text`` contains any known tool-wire marker
    (opener, closer, separator). Used by the chat route to decide
    whether the forced/required scrub gate should fire on a
    parser-extracted (non-synth) tool call.
    """
    if not text:
        return False
    for marker_re in _TOOL_WIRE_STANDALONE_MARKERS:
        if marker_re.search(text):
            return True
    return False


_TOOL_WIRE_PAYLOAD_HINT_RE = re.compile(r"[\"'](?:name|arguments)[\"']\s*:")


def _balanced_json_end(text: str, start: int, *, max_scan: int = 8192) -> int | None:
    """Return the exclusive end offset of a balanced JSON-ish object."""
    if start < 0 or start >= len(text) or text[start] != "{":
        return None
    depth = 0
    in_string = False
    escape = False
    stop = min(len(text), start + max_scan)
    for i in range(start, stop):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _payload_object_after_marker(
    text: str,
    marker_end: int,
    window_end: int,
    *,
    allow_truncated: bool = False,
) -> tuple[int, int] | None:
    """Return adjacent JSON payload bounds after a wire marker, if any."""
    pos = marker_end
    while pos < window_end and text[pos] in " \t\r\n":
        pos += 1
    if pos >= window_end or text[pos] != "{":
        return None
    object_end = _balanced_json_end(text, pos)
    if object_end is None and allow_truncated and window_end == len(text):
        # At EOF a forced call can stop after its name or during the next
        # key. Recognize only this JSON header, never arbitrary text after
        # a marker. Live streaming leaves partials undecided so a later
        # documentation suffix can still establish that they were prose.
        payload = text[pos:window_end]
        header = re.match(r'\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*', payload)
        if header is not None:
            try:
                name = json.loads(header.group(1))
            except ValueError:
                return None
            tail = payload[header.end() :]
            if name and (
                not tail
                or (tail.startswith(",") and '"arguments"'.startswith(tail[1:].strip()))
            ):
                return pos, window_end
    if object_end is None or object_end > window_end:
        return None
    payload = text[pos:object_end]
    if not _TOOL_WIRE_PAYLOAD_HINT_RE.search(payload):
        return None
    return pos, object_end


def _span_has_tool_payload_object(span: str) -> bool:
    object_start = span.find("{")
    while object_start != -1:
        object_end = _balanced_json_end(span, object_start)
        if object_end is not None:
            payload = span[object_start:object_end]
            if _TOOL_WIRE_PAYLOAD_HINT_RE.search(payload):
                return True
            object_start = span.find("{", object_end)
        else:
            object_start = span.find("{", object_start + 1)
    return False


def _contains_structural_tool_wire_leak(
    text: str | None, *, allow_truncated: bool = False
) -> bool:
    """Return True when known wire markers appear as tool-wire residue.

    ``_contains_tool_wire_literal`` intentionally answers the broad
    question "is any marker token present?"  That is too destructive as
    a scrub gate because ordinary prose can discuss the literal
    ``<tool_call>`` token. This predicate is stricter: it requires a
    balanced/cross-family wire span, or a marker next to JSON/tool-call
    payload hints (``name`` / ``arguments`` / compact object body).
    """
    if not text:
        return False
    if allow_truncated and _FORCED_TOOL_SECTION_RE.search(text):
        return True
    for balanced_re in _TOOL_WIRE_BALANCED_SPAN_RES:
        match = balanced_re.search(text)
        if match and _span_has_tool_payload_object(match.group(0)):
            return True
    cross_match = _CROSS_FAMILY_SPAN_RE.search(text)
    if cross_match and _span_has_tool_payload_object(cross_match.group(0)):
        return True
    for marker_re in _TOOL_WIRE_STANDALONE_MARKERS:
        matches = (
            marker_re.finditer(text) if allow_truncated else [marker_re.search(text)]
        )
        for match in matches:
            if not match:
                continue
            window_end = min(len(text), match.end() + 2048)
            if (
                _payload_object_after_marker(
                    text, match.end(), window_end, allow_truncated=allow_truncated
                )
                is not None
            ):
                return True
    return False


def _is_tool_wire_marker_only(text: str | None) -> bool:
    """True when ``text`` has markers but no non-marker payload/prose."""
    if not text or not _contains_tool_wire_literal(text):
        return False
    result = text
    for marker_re in _TOOL_WIRE_STANDALONE_MARKERS:
        result = marker_re.sub("", result)
    return not result.strip()


def _scrub_visible_tool_wire_leaks(
    text: str | None, *, allow_truncated: bool = False
) -> str:
    """Scrub structural wire residue while preserving marker examples.

    Unlike ``_scrub_tool_wire_literals`` this is safe for route-visible
    fields: prose such as ``"Use <tool_call>...</tool_call>"`` stays
    intact because it has no tool payload hint. Actual malformed wire
    spans and marker-only leftovers are removed.
    """
    if not text:
        return text or ""
    result = _strip_forced_tool_section(text) if allow_truncated else text
    # DeepSeek V3.1 orphan fragment:
    # ``<｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{...}`` without a closer.
    # Remove the whole fragment so the opener/name prefix cannot leak
    # when the separator-adjacent JSON payload is scrubbed below.
    deepseek_begin = "<｜tool▁call▁begin｜>"
    deepseek_sep = "<｜tool▁sep｜>"
    search_pos = 0
    while True:
        begin = result.find(deepseek_begin, search_pos)
        if begin == -1:
            break
        sep = result.find(deepseek_sep, begin + len(deepseek_begin))
        if sep == -1:
            search_pos = begin + len(deepseek_begin)
            continue
        next_begin = result.find(deepseek_begin, begin + len(deepseek_begin), sep)
        if next_begin != -1:
            search_pos = next_begin
            continue
        payload_bounds = _payload_object_after_marker(
            result,
            sep + len(deepseek_sep),
            min(len(result), sep + len(deepseek_sep) + 2048),
            allow_truncated=allow_truncated,
        )
        if payload_bounds is None:
            search_pos = begin + len(deepseek_begin)
            continue
        _, object_end = payload_bounds
        result = result[:begin] + result[object_end:]
        search_pos = begin
    for balanced_re in _TOOL_WIRE_BALANCED_SPAN_RES:
        result = balanced_re.sub(
            lambda m: "" if _span_has_tool_payload_object(m.group(0)) else m.group(0),
            result,
        )
    result = _CROSS_FAMILY_SPAN_RE.sub(
        lambda m: "" if _span_has_tool_payload_object(m.group(0)) else m.group(0),
        result,
    )
    for _ in range(4):
        changed = False
        for marker_re in _TOOL_WIRE_STANDALONE_MARKERS:
            pieces: list[str] = []
            last = 0
            for match in marker_re.finditer(result):
                window_end = min(len(result), match.end() + 2048)
                pieces.append(result[last : match.start()])
                payload_bounds = _payload_object_after_marker(
                    result, match.end(), window_end, allow_truncated=allow_truncated
                )
                if payload_bounds is not None:
                    _, object_end = payload_bounds
                    last = object_end
                    changed = True
                    continue
                pieces.append(match.group(0))
                last = match.end()
            if pieces:
                pieces.append(result[last:])
                result = "".join(pieces)
        if not changed:
            break
    if _is_tool_wire_marker_only(result):
        result = _scrub_tool_wire_literals(result)
    return re.sub(r"\s+", " ", result).strip()


_FORCED_TOOL_SECTION_RE = re.compile(
    r"(?:"
    r"<｜tool▁calls▁begin｜>\s*<｜tool▁call▁begin｜>"
    r"|<toolcallsbegin>\s*<toolcallbegin>"
    r")",
    re.DOTALL,
)


def _strip_forced_tool_section(text: str | None) -> str:
    """Remove a structurally unmistakable native tool section.

    DeepSeek-R1 distills can emit one valid call followed by a malformed,
    truncated duplicate.  The parser correctly recovers the valid structured
    call but intentionally returns the raw text for diagnostics, which leaks
    the native section into ``content`` and — after reasoning extraction — into
    ``reasoning_content``.  A paired section+call opener is stronger evidence
    than a literal marker mention in prose, so truncate only at that sequence
    and preserve any narration before it.  The compact spelling is produced by
    Qwen-tokenizer decoding of the same fullwidth DeepSeek markers.
    """
    if not text:
        return text or ""
    match = _FORCED_TOOL_SECTION_RE.search(text)
    result = text if match is None else text[: match.start()].rstrip()
    # A truncated DeepSeek forced call can leave only the reasoning opener in
    # content after the native section was recovered.  It carries no user
    # information and belongs in neither OpenAI visible channel.
    if result.strip() in {"<think>", "</think>"}:
        return ""
    return result


def _strip_truncated_forced_xml_call(text: str | None, tool_names: set[str]) -> str:
    """Remove an unclosed XML or JSON tail for an actually produced forced call.

    A line-start envelope alone may be a documentation example. The structured
    call's name supplies the evidence needed to discard a truncated prefill.
    Closed envelopes remain the parser's responsibility.
    """
    if not text:
        return text or ""
    from ..tool_parsers.qwen3coder_tool_parser import _strip_trailing_tool_envelope

    cleaned = _strip_trailing_tool_envelope(text, tool_names)
    if cleaned != text:
        header = re.match(
            r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"\\]*)("|\Z)',
            text[len(cleaned) :],
        )
        if (
            header
            and header.group(1)
            and any(
                name == header.group(1)
                or (not header.group(2) and name.startswith(header.group(1)))
                for name in tool_names
            )
        ):
            return cleaned.rstrip()
    match = re.search(
        r"(?:^|\n)[ \t]*<tool_call>\s*<function=([^<>\s]+)>"
        r"(?:(?!</function>|</tool_call>).)*\Z",
        text,
        re.DOTALL,
    )
    if match and match.group(1) in tool_names:
        return text[: match.start()].rstrip()
    return text


def _scrub_tool_wire_literals(text: str | None) -> str:
    """Strip every known parser-wire opener/closer marker from
    ``text`` in three phases. Returns a whitespace-collapsed result
    so we don't leave a void where the wire used to live.

    Phases:

      1. **Same-family balanced spans** — strip every balanced
         ``opener…closer`` span from the same parser family
         (``<tool_call>...</tool_call>``,
         ``<｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>``, etc.).
      2. **Cross-family spans** — strip any-opener-to-any-closer
         spans the model emitted with mismatched wires (the qwen3
         ``<tool_call>{...}</function>`` shape — codex r3 BLOCKING #1).
      3. **Standalone markers** — orphan opener or closer literals
         that survived phases 1+2 get scrubbed as bare tokens
         WITHOUT eating surrounding text (codex r1 BLOCKING #1
         preserved-trailing-text invariant).

    Idempotent: safe to call on text that has no wire literals (the
    regex sweep is a no-op). Called by the chat route ONLY when
    ``tool_choice="required"`` synthesises (or recovers args for) a
    call from a malformed wire — i.e. when the model's text output
    contained tool-call markers the parser couldn't extract from.
    """
    if not text:
        return text or ""
    result = text
    # Phase 1: same-family balanced opener…closer spans.
    for opener_re, closer_re in _TOOL_WIRE_BALANCED_PAIRS:
        balanced = re.compile(opener_re.pattern + r".*?" + closer_re.pattern, re.DOTALL)
        result = balanced.sub("", result)
    # Phase 1.5 (cross-family): catches ``<tool_call>{...}</function>``
    # and similar mismatched-closer shapes the strict same-family
    # pairs above don't match. Without this, the malformed body
    # between the opener and the unrelated closer survives as
    # ``content`` (codex r3 BLOCKING #1).
    result = _CROSS_FAMILY_SPAN_RE.sub(
        lambda m: "" if _span_has_tool_payload_object(m.group(0)) else m.group(0),
        result,
    )
    # Phase 2: strip standalone marker tokens (orphan opener OR
    # orphan closer that survived phases 1+1.5). ONLY the marker
    # bytes are removed; surrounding text is preserved.
    for marker_re in _TOOL_WIRE_STANDALONE_MARKERS:
        result = marker_re.sub("", result)
    # Collapse any runs of whitespace left by the strip. Preserves
    # single-space separation between surrounding prose words.
    return re.sub(r"\s+", " ", result).strip()


def _wire_envelope_names(raw_text: str) -> list[str] | None:
    """Decode the ``name`` fields of ``<tool_call>`` envelope bodies.

    Used by the streaming detected-but-unemitted synthesis gate: JSON
    decoding (not a literal regex) so escaped names cannot evade the
    mismatch check, and prose OUTSIDE envelopes contributes nothing.
    Returns ``None`` when any envelope body fails to decode — unknown
    content must refuse synthesis, never permit it.
    """
    names: list[str] = []
    for chunk in raw_text.split("<tool_call>")[1:]:
        body = chunk.split("</tool_call>")[0].strip()
        obj = None
        try:
            obj = json.loads(body)
        except ValueError:
            # Tolerate a stream cut after the closing brace (missing
            # closer): retry up to the last balanced brace.
            end = body.rfind("}")
            if end >= 0:
                try:
                    obj = json.loads(body[: end + 1])
                except ValueError:
                    obj = None
        if not isinstance(obj, dict):
            return None
        names.append(str(obj.get("name")))
    return names


def _repair_forced_call_arguments(tool_calls, raw_text, target, tools):
    """Repair parsed forced-call arguments that are not a JSON object.

    The OpenAI function-calling wire requires ``arguments`` to be a JSON
    OBJECT (serialized as a string). The forced-choice prefix hands the
    model ``..."arguments": `` mid-envelope, and a weak continuation can
    close the envelope with a bare scalar — seen live on
    Qwen3.5-35B-A3B-8bit at temp 0 continuing with ``1`` (dogfood
    2026-08-12), which the parser dutifully surfaces as
    ``arguments="1"``. Every OpenAI client ``json.loads``\\ es that into
    a non-dict and breaks. Mirror the synthesis fallback: recover an
    object from the raw text when possible, else ``"{}"``, and hold the
    result to the same #1256 schema gate.

    Mutates repaired calls in place. Returns a schema-violation error
    string (caller 422s) or ``None``.
    """

    broken = []
    for tc in tool_calls or []:
        args = tc.function.arguments
        if isinstance(args, dict):
            # Content is a valid object — normalize the SHAPE to the
            # OpenAI wire (arguments is a JSON-encoded string), never
            # discard it (codex r3 on #1880).
            tc.function.arguments = json.dumps(args)
            continue
        if isinstance(args, str):
            try:
                if isinstance(json.loads(args), dict):
                    continue
            except (ValueError, TypeError):
                pass
        broken.append(tc)
    if not broken:
        return None
    # Raw-text recovery is only unambiguous when the broken call is the
    # ONLY call in the turn: with several broken they would all receive
    # the same first recovered object (codex r2), and with a broken call
    # NEXT TO valid ones the recovery would lift a VALID call's
    # arguments into the broken one (codex r3). Ambiguous cases repair
    # to "{}".
    retrieved = (
        _recover_partial_tool_args(raw_text, expected_name=target)
        if len(broken) == 1 and len(tool_calls or []) == 1
        else None
    )
    # #2502: when no object is recoverable from the raw text, the broken call's
    # ORIGINAL ``arguments`` may itself be a bare scalar the model intended as
    # the single required argument of the target's object schema (e.g. hermes
    # emits ``"arguments": "San Francisco"`` for a ``{"city"}: required`` tool).
    # The scalar-schema salvage maps it onto the required property so a concrete
    # forced named call yields a valid object instead of collapsing to ``"{}"``
    # and 422ing. Only unambiguous single-broken-call turns participate.
    scalar_salvaged = None
    if retrieved is None and len(broken) == 1:
        scalar_salvaged = _salvage_forced_scalar_arguments(
            target, broken[0].function.arguments, tools
        )
    # #3538 dogfood (qwen3.5-4b under the Desktop's forced local_run choice):
    # the model also flattens the object's keys next to a scalar
    # ``"arguments"`` or switches to ``<parameter=k>v</parameter>`` mid-call.
    # Both carry the intended object; recover it, gated by the target schema.
    shape_salvaged = None
    if (
        retrieved is None
        and scalar_salvaged is None
        and len(broken) == 1
        and len(tool_calls or []) == 1
    ):
        shape_salvaged = _salvage_forced_shape_arguments(target, raw_text, tools)
    repaired = (
        retrieved
        if retrieved is not None
        else (
            scalar_salvaged
            if scalar_salvaged is not None
            else (shape_salvaged if shape_salvaged is not None else "{}")
        )
    )
    for tc in broken:
        # Log shape only — tool arguments can carry user data / secrets
        # and must not persist in production logs (codex r2).
        logger.warning(
            "forced tool_choice call to %r carried non-object arguments "
            "(type=%s, len=%s); repaired to %s (OpenAI wire requires an "
            "object)",
            target,
            type(tc.function.arguments).__name__,
            len(tc.function.arguments)
            if isinstance(tc.function.arguments, str)
            else "-",
            "recovered object"
            if retrieved is not None
            else (
                "salvaged scalar"
                if scalar_salvaged is not None
                else ("salvaged shape" if shape_salvaged is not None else '"{}"')
            ),
        )
        tc.function.arguments = repaired
        err = _forced_synth_schema_error(target, repaired, tools)
        if err:
            return err
    return None


def _synthesize_forced_tool_call(
    name: str,
    arguments: str = "{}",
    *,
    raw_text: str | None = None,
    tools=None,
):
    """Build a single ``ToolCall`` for a forced ``tool_choice`` whose
    text parser surfaced no calls (#571).

    Text-parser paths (hermes / qwen3_coder / minimax / glm47 / …) only
    surface a tool_call when the model emits the parser's wire markers.
    Channel-routed paths (harmony / gemma4) bypass the text parser
    entirely — the ``OutputRouter`` extracts structured tool_calls
    directly. The two surfaces therefore diverge on the same request:
    a forced ``tool_choice`` succeeds on harmony because the model
    produced the structured channel, but 422s on hermes when the model
    produced text that the parser failed to recognise.

    The OpenAI ``tool_choice`` contract is parser-agnostic: when the
    client forces a tool call, the response MUST carry one. To restore
    symmetry we synthesise a tool_call server-side when the target tool
    is unambiguous (named-function, or ``"required"`` with a single
    tool).

    D-TOOLCHOICE-R1 T3: pre 0.8.3, ``arguments`` defaulted to ``"{}"``
    unconditionally. When the model actually emitted a JSON object
    body the strict parser couldn't extract from (qwen3 malformed
    inner shape, model leaking unclosed tags, etc.) the empty-args
    fallback shipped a uselessly opaque call. ``raw_text`` is now
    consulted first: if it contains a recoverable ``"arguments": {...}``
    object we use THAT instead of ``"{}"``. Downstream
    ``_validate_tool_call_params`` still gates schema compliance; the
    contract guarantee is "a tool_call is present", and now also "the
    arguments are as close to what the model intended as we can
    structurally recover".
    """
    # Lazy import — ToolCall / FunctionCall live alongside the request
    # model in ``api.models``. The lazy form keeps the synthesis path
    # scoped to forced-choice requests; the common case pays nothing.
    from ..api.models import FunctionCall, ToolCall

    # Try the partial-recovery path first; only fall back to the
    # caller-provided default (``"{}"`` or an upstream override) when
    # the raw text yields nothing structurally parseable. Pass the
    # synth target ``name`` as ``expected_name`` so recovery rejects
    # ``"arguments"`` candidates paired with a DIFFERENT tool's
    # ``"name"`` literal (codex r4 BLOCKING #1).
    recovered = _recover_partial_tool_args(raw_text, expected_name=name)
    if recovered is not None:
        final_args = recovered
    else:
        # #2502: the small-model habit of emitting a BARE value (``"arguments":
        # "San Francisco"`` or ``"arguments": 7``) for a single-argument object
        # tool. When the caller supplied such a scalar as ``arguments`` and the
        # target tool's schema has a single required property the scalar maps
        # onto, synth ``{prop: value}`` so the forced call is schema-valid
        # instead of an empty object that 422s. ``tools`` makes the mapping
        # possible; without it we keep the unchanged default. The result still
        # runs the #1256 schema gate downstream. (Raw-text scalar recovery is
        # deliberately NOT attempted here — the verified #2502 path is the
        # parser-surfaced repair in ``_repair_forced_call_arguments``; guessing
        # a scalar out of free-form text is how structural-parse edge cases leak
        # in, so we stay conservative.)
        if arguments != "{}":
            _salvaged = _salvage_forced_scalar_arguments(name, arguments, tools)
        else:
            _salvaged = None
        final_args = _salvaged if _salvaged is not None else arguments

    return ToolCall(
        id=f"call_{uuid.uuid4().hex[:8]}",
        type="function",
        function=FunctionCall(name=name, arguments=final_args),
    )


def _forced_tool_object_schema(name: str, tools) -> dict | None:
    """Return the target tool's object parameter schema, or ``None``."""

    for tool in tools or []:
        fn = getattr(tool, "function", None)
        if not isinstance(fn, dict) and isinstance(tool, dict):
            fn = tool.get("function")
        if not isinstance(fn, dict) or fn.get("name") != name:
            continue
        schema = fn.get("parameters")
        if isinstance(schema, dict) and schema.get("type") == "object":
            return schema
        return None
    return None


_XML_PARAMETER = re.compile(
    r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>\s*(.*?)\s*</parameter>", re.DOTALL
)


def _balanced_object_end(text: str, start: int) -> int | None:
    """Return the index just past the JSON object opening at ``text[start]``."""

    depth = 0
    in_string = False
    escape = False
    for pos in range(start, min(len(text), start + 8192)):
        ch = text[pos]
        if escape:
            escape = False
        elif in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return pos + 1
    return None


def _salvage_forced_shape_arguments(
    name: str, raw_text: str | None, tools
) -> str | None:
    """Recover the intended object from two malformed forced-call shapes.

    Seen live from qwen3.5-4b when the Desktop forces ``local_run``::

        {"name": "local_run", "arguments": 0, "command": "python fib.py",
         "working_directory": "~/Rapid Workspace"}

        {"name": "local_run", "arguments":  <parameter=command>
        python fib.py
        </parameter>

    The first flattens the argument object next to a scalar ``arguments``;
    the second switches to the XML parameter wire mid-envelope. Both name the
    target and carry the intended keys, so the object is rebuilt from them.

    Gated tightly: the target must be an object-schema tool, every recovered
    key must be a declared property (nothing is invented), and the block must
    name the target. Values from the XML shape are strings; a declared array
    property is left out so the schema gate still decides. Returns the JSON
    object text, or ``None`` when nothing unambiguous is recoverable.
    """

    if not raw_text or not name:
        return None
    schema = _forced_tool_object_schema(name, tools)
    if schema is None:
        return None
    props = schema.get("properties")
    if not isinstance(props, dict) or not props:
        return None
    name_matches = list(re.finditer(rf'"name"\s*:\s*"{re.escape(name)}"', raw_text))
    if len(name_matches) != 1:
        return None
    name_pos = name_matches[0].start()
    window = raw_text[name_pos : name_pos + 8192]
    boundaries = [
        position
        for marker in ("</tool_call>", "<tool_call>")
        if (position := window.find(marker, 1)) >= 0
    ]
    if boundaries:
        window = window[: min(boundaries)]

    # Shape 0: a stray token between ``"arguments":`` and the object, e.g.
    # ``"arguments": >{"path": "~/Documents", "query": "orchid"}`` (qwen3.5-4b,
    # 2026-09-17). The object itself is intact; only the junk prefix hides it
    # from the strict recovery route.
    junk = re.search(r'"arguments"\s*:\s*[^\s{\["\'\d\-tfn]{1,4}\s*\{', window)
    if junk is not None:
        end = _balanced_object_end(window, junk.end() - 1)
        if end is not None:
            try:
                recovered_object = json.loads(window[junk.end() - 1 : end])
            except (ValueError, TypeError):
                recovered_object = None
            if (
                isinstance(recovered_object, dict)
                and recovered_object
                and all(key in props for key in recovered_object)
            ):
                return json.dumps(recovered_object)

    # Shape 1: flattened keys inside the envelope object.
    brace = raw_text.rfind("{", 0, name_pos)
    if brace >= 0:
        end = _balanced_object_end(raw_text, brace)
        if end is not None:
            try:
                envelope = json.loads(raw_text[brace:end])
            except (ValueError, TypeError):
                envelope = None
            if isinstance(envelope, dict) and envelope.get("name") == name:
                inner = envelope.get("arguments")
                # Duplicate ``"arguments"`` keys (``"arguments": 100,
                # "arguments": {...}``): json.loads keeps the last, which is
                # the object the model meant.
                if isinstance(inner, dict):
                    if (
                        raw_text.count('"arguments"', brace, end) >= 2
                        and inner
                        and all(key in props for key in inner)
                    ):
                        return json.dumps(inner)
                    return None
                # A one-element list for a tool with exactly one required
                # string property is that property's value.
                required = schema.get("required")
                if (
                    isinstance(inner, list)
                    and len(inner) == 1
                    and isinstance(inner[0], str)
                    and isinstance(required, list)
                    and len(required) == 1
                    and isinstance(props.get(required[0]), dict)
                    and props[required[0]].get("type") == "string"
                ):
                    return json.dumps({required[0]: inner[0]})
                flattened = {
                    key: value
                    for key, value in envelope.items()
                    if key not in {"name", "arguments"}
                }
                if flattened and all(key in props for key in flattened):
                    return json.dumps(flattened)

    # Shape 2: XML parameters after the envelope's ``"arguments":``. Bound
    # recovery to this tool-call block; otherwise a later call or quoted
    # example in the same model output could donate its parameters.
    arguments_marker = re.search(r'"arguments"\s*:', window)
    if arguments_marker is None:
        return None
    xml_window = window[arguments_marker.end() :]
    terminators = [
        position
        for marker in ("</tool_call>", "<tool_call")
        if (position := xml_window.find(marker, 1)) >= 0
    ]
    if terminators:
        xml_window = xml_window[: min(terminators)]
    pairs = _XML_PARAMETER.findall(xml_window)
    if pairs:
        recovered: dict[str, str] = {}
        for key, value in pairs:
            if key not in props or key in recovered:
                return None
            declared = props[key].get("type") if isinstance(props[key], dict) else None
            if declared not in (None, "string"):
                return None
            recovered[key] = value
        if recovered:
            return json.dumps(recovered)
    return None


def _salvage_forced_scalar_arguments(
    name: str, arguments: str | None, tools
) -> str | None:
    """Return a schema-valid ``{prop: value}`` arguments string when a forced
    tool choice produced a bare scalar, else ``None`` (#2502).

    Small parsers (hermes / qwen3_coder / …) pushed to call a function with an
    OBJECT parameter schema whose single argument is required often emit just
    the VALUE — ``"arguments": "San Francisco"`` or a bare ``7`` — instead of
    the full ``{"city": "San Francisco"}`` wrapper. The generic forced-call
    repair has no schema to map that scalar onto, so it collapses to ``"{}"``
    and the #1256 schema gate then 422s on the missing required property.

    This is the schema-aware bridge: when the target tool is an OBJECT-schema
    tool with EXACTLY ONE required property and the recovered ``arguments`` is a
    bare scalar whose type matches that property's declared type, synthesise
    ``{<prop>: <value>}`` so a forced named call reliably yields schema-valid
    arguments instead of a wording-retry 422.

    Gated tightly (never guess):
      * only an object-schema tool whose ``required`` is a single property;
      * only a bare scalar (string / number / boolean) — an object, array, or
        explicit JSON ``null`` never salvages (those take the normal validation
        path, including failing closed);
      * only when the scalar's type matches the required property's ``type``;
      * any ambiguity — multiple required props, no required props, a missing/
        unmatched property type, a ``$ref``-only schema we can't resolve — stays
        ``None`` so the caller's existing fail-closed 422 is preserved (#1256).

    Returns the reparsed JSON object as a string, or ``None`` when not
    applicable. The returned value still runs the full draft-aware
    ``jsonschema`` validation downstream — salvage never short-circuits the
    safety gate, it only upgrades a would-be ``{}`` into the object the model
    actually intended.
    """
    if not arguments:
        return None
    # Resolve the target tool's parameter schema (mirrors
    # ``_forced_synth_schema_error``'s lookup).
    schema = None
    for tool in tools or []:
        fn = getattr(tool, "function", None)
        if not isinstance(fn, dict) and isinstance(tool, dict):
            fn = tool.get("function")
        if not isinstance(fn, dict) or fn.get("name") != name:
            continue
        schema = fn.get("parameters")
        break
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return None
    required = schema.get("required")
    if (
        not isinstance(required, list)
        or len(required) != 1
        or not isinstance(required[0], str)
    ):
        return None  # multi/zero required or a non-string entry → never guess
    prop = required[0]
    props = schema.get("properties")
    if not isinstance(props, dict):
        return None  # malformed ``"properties"`` (e.g. a list) → fail closed
    prop_schema = props.get(prop)
    if not isinstance(prop_schema, dict):
        return None
    ptype = prop_schema.get("type")
    if ptype not in ("string", "integer", "number", "boolean"):
        return None  # untyped / exotic → don't guess

    # Decode the scalar. A bare non-JSON string (e.g. ``San Francisco``) is a
    # legitimately intended string value; a valid JSON scalar decodes to its
    # typed value. Objects, arrays, and an explicit JSON ``null`` never salvage
    # (``null`` is a real decoded value, not a parse failure — codex r3).
    try:
        decoded = json.loads(arguments)
        parsed = True
    except (ValueError, TypeError):
        decoded = None
        parsed = False
    if not parsed:
        # Bare unquoted text that wouldn't parse as JSON — only meaningful as a
        # string scalar. An empty string offers nothing to salvage. Reject text
        # that STARTS with structural characters — i.e. was clearly aiming at a
        # JSON object/array — so we never mis-map a fragment of an intended
        # structure onto a string property. A legitimate scalar like
        # ``https://example.com`` (contains ``:``) is NOT structural-led and is
        # accepted (codex); ``{"unbalanced": ...`` / ``["bad`` are rejected.
        if not isinstance(arguments, str) or not arguments.strip():
            return None
        # Inspect the first NON-WHITESPACE char so a whitespace-prefixed broken
        # object/array fragment (`  {"unbalanced": ...`) still fails closed.
        if arguments.lstrip()[0] in '{}["':
            return None
        value: str | int | float | bool = arguments
    elif isinstance(decoded, (str, int, float, bool)):
        value = decoded
    else:
        # A JSON object / array / explicit ``null`` never salvages.
        return None

    # Reject non-finite numbers (``NaN`` / ``Infinity`` are not strict JSON —
    # ``json.loads`` accepts them, ``json.loads(json.dumps(x))`` breaks). Never
    # ship a value a strict JSON client cannot round-trip (codex BLOCKING #3).
    if isinstance(value, float) and not math.isfinite(value):
        return None

    # A parser-wire fragment is not a user scalar.  Small models sometimes
    # recover from a malformed forced-call body by emitting the body itself as
    # a quoted value, for example ``<malformed_json_arguments>...`` followed by
    # ``</parameter></function>``.  The single-property salvage above would
    # otherwise wrap that protocol debris as ``{"city": "..."}``; it then
    # satisfies JSON Schema's plain ``string`` type and is returned as an
    # executable 200 response.  Reuse the route's complete wire-marker registry
    # so every supported parser family fails closed here.  Ordinary strings
    # that merely discuss JSON or contain angle brackets remain salvageable.
    if isinstance(value, str) and (
        "<malformed_json_arguments>" in value or _contains_tool_wire_literal(value)
    ):
        return None

    # Type-match gate: the scalar must fit the single required property's type.
    if ptype == "string":
        if isinstance(value, (str,)) and not isinstance(value, bool):
            return json.dumps({prop: value})
        return None
    if ptype == "integer":
        if isinstance(value, bool):
            return None  # never coerce bool → number
        # JSON Schema defines a number with a zero fractional part (``72.0``,
        # ``1e3``) as a valid integer, and the downstream draft-aware jsonschema
        # validator accepts it (verified empirically). Accept genuine ints and
        # INTEGRAL floats; serialize a float VERBATIM (never ``int()``-coerce —
        # that could silently corrupt a large value already rounded by
        # json.loads), so the downstream validator sees the exact parsed number.
        if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
            return json.dumps({prop: value})
        return None  # a non-integral float cannot satisfy an integer property
    if ptype == "number":
        if isinstance(value, bool):
            return None  # never coerce bool → number
        if isinstance(value, (int, float)):
            return json.dumps({prop: value})
        return None
    if ptype == "boolean":
        if isinstance(value, bool):
            return json.dumps({prop: value})
        return None
    return None  # pragma: no cover - ptype was exhaustively restricted above


def _forced_synth_schema_error(name: str, arguments: str | None, tools) -> str | None:
    """Return an error string when a synthesized forced ``tool_choice`` fallback
    call would violate the target tool's schema, else ``None`` (#1256).

    Forced ``tool_choice`` synthesises a placeholder call — empty ``"{}"`` or
    arguments recovered from the model's raw text — when the text parser
    surfaced no call (see ``_synthesize_forced_tool_call``). If the target
    tool's JSON schema declares ``required`` properties the synthesised
    arguments don't provide, that call is schema-invalid: a client reading
    ``finish_reason="tool_calls"`` would ``json.loads`` the arguments and
    execute a broken call, trusting a guarantee the server cannot make. Callers
    fail EXPLICITLY on a non-``None`` return — 422 on the non-stream paths;
    an SSE error on streaming chat (including at the token limit), or
    ``response.failed`` on streaming responses — rather than shipping a bad
    call the client might execute.

    Returns ``None`` (synth allowed) when the tool has no constraints the
    synthesised arguments violate, the schema can't be resolved, or the
    (possibly recovered) arguments already satisfy the schema.
    """
    if not tools:
        return None
    schema = None
    for tool in tools:
        fn = getattr(tool, "function", None)
        if not isinstance(fn, dict) and isinstance(tool, dict):
            fn = tool.get("function")
        if not isinstance(fn, dict) or fn.get("name") != name:
            continue
        schema = fn.get("parameters")
        break
    if not isinstance(schema, dict):
        return None
    # Validate the ACTUAL decoded value against the schema. Only genuinely
    # absent or unparseable synthesised arguments fall back to an empty object
    # (the synth's ``"{}"`` default). Coercing a real decoded value would both
    # false-reject (``[]`` against an array schema) and false-accept (``[]`` or
    # literal ``null`` against an object schema) — so a SUCCESSFUL parse always
    # uses its result verbatim, including a JSON ``null`` (codex r2/r3 MAJOR).
    if not arguments:
        instance = {}
    else:
        try:
            instance = json.loads(arguments)
            _parsed = True
        except (ValueError, TypeError):
            instance = {}
            _parsed = False
        # #2502: a bare-scalar ``arguments`` value (the small-model habit of
        # emitting ``"arguments": "San Francisco"`` or ``7`` for a single-arg
        # object tool) is not a dict. Salvage it onto the tool's single required
        # property BEFORE validating, so a concrete forced named call yields
        # schema-valid args instead of a false 422. Non-dict scalars that do not
        # map a single required property stay as-is and fail closed below; an
        # explicit JSON ``null`` is a real value and is never coerced.
        if not _parsed or not isinstance(instance, dict):
            _saved = _salvage_forced_scalar_arguments(name, arguments, tools)
            if _saved is not None:
                instance = json.loads(_saved)

    # Validate the synthesised arguments against the tool's parameter schema
    # with a DRAFT-AWARE ``jsonschema`` validator — the single source of truth,
    # so the check honours exactly what the schema declares under its own draft:
    # top-level AND composed (``allOf`` / ``$ref`` / ``if-then``) ``required``,
    # ``enum`` / ``type`` / ranges, and per-draft quirks (e.g. Draft-7 ignores
    # keywords sibling to ``$ref``). Hand-rolling a top-level ``required`` check
    # alongside this would diverge from those semantics and false-reject valid
    # calls, so we don't. ``check_schema`` runs first so a malformed tool schema
    # fails OPEN. Fail OPEN on anything we can't evaluate — jsonschema missing
    # (a hard dep), a malformed schema, an unresolved ``$ref`` — so a synth we
    # can't judge is allowed through exactly as the model-emitted path is; we
    # never block a valid call on our validator's limitations. The import shares
    # this block so ``ValidationError`` is referenced only after it succeeds.
    try:
        from jsonschema import ValidationError
        from jsonschema.validators import validator_for

        validator_cls = validator_for(schema)
        validator_cls.check_schema(schema)
    except Exception:
        return None
    try:
        validator_cls(schema).validate(instance)
    except ValidationError as ve:
        detail = getattr(ve, "message", str(ve))
        return (
            f'tool_choice forced a call to "{name}" but the synthesised '
            f"arguments do not satisfy its schema: {detail}; refusing to "
            "synthesize a schema-invalid tool call (#1256). Retry with a more "
            'concrete user message or use tool_choice="auto".'
        )
    except Exception:
        return None
    return None


def _normalize_ui_tars_tcs_for_chat(tool_calls: list | None) -> list | None:
    """Apply UI-TARS Computer-Use spec keys to a streaming-shaped tool_calls list.

    The streaming postprocessor surfaces tool_calls as a list of dicts
    in OpenAI-streaming shape (``{"index","id","type","function":{
    "name","arguments"}}``); the cross-format fallback path
    (``finalize_tool_calls``) and the terminal-chunk merge path use
    the same shape. Centralising the per-entry normalisation here
    keeps the three streaming sites (mid-stream emit, terminal merge,
    synthetic fallback) byte-identical with the non-stream chat
    response builder — without it the streaming path would emit the
    parser-native ``point`` shape while the non-stream path emitted
    the spec ``coordinate`` shape (r7-A R7-H1).

    Gated on ``function.name == "computer"`` so vanilla function tools
    whose arguments carry a key named ``point`` are passed through
    verbatim. A None / empty input passes through.
    """
    if not tool_calls:
        return tool_calls
    from ..tool_parsers.ui_tars_tool_parser import (
        normalize_ui_tars_chat_tool_call_arguments,
    )

    out = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            out.append(tc)
            continue
        fn = tc.get("function") or {}
        name = fn.get("name")
        args = fn.get("arguments")
        if not isinstance(args, str):
            out.append(tc)
            continue
        new_args = normalize_ui_tars_chat_tool_call_arguments(args, name)
        if new_args is args:
            out.append(tc)
            continue
        # Shallow-copy so the upstream postprocessor's structures are
        # not mutated under the caller's feet (defense-in-depth in case
        # the same event is referenced elsewhere).
        new_tc = dict(tc)
        new_fn = dict(fn)
        new_fn["arguments"] = new_args
        new_tc["function"] = new_fn
        out.append(new_tc)
    return out


def _is_harmony_cut_short_stream(
    reasoning_parser,
    accumulated_reasoning: str,
    accumulated_text: str,
    tool_calls_detected: bool,
) -> bool:
    """D-HARMONY-LEAK gate predicate, factored for direct test reuse.

    Returns True when the streaming postprocessor state matches the
    harmony "analysis without final" cut-short shape: an active
    ``HarmonyReasoningParser`` saw reasoning tokens, no content
    tokens have been streamed, AND no commentary tool call was
    detected on any chunk. The streaming chat route uses this to
    decide whether to synthesise a harmony-marked ``raw_text`` so the
    shared rescue helper's gate fires uniformly across the streaming
    and non-streaming surfaces.

    Codex r1 BLOCKING #2 (PR #794): plumbing ``tool_calls_detected``
    keeps a tool-call-only stream from being misclassified as
    analysis-without-final — the cap-exhaust path in
    ``StreamingPostProcessor._process_channel_routed`` sets
    ``tool_calls_detected=True`` even when ``fallback_tool_calls``
    arrives empty, and a wrongly-fired harmony gate there would not
    suppress visible bytes but WOULD lose the channel-state signal
    for any future caller that gates on the synthetic raw shape.

    Codex r2 BLOCKING (PR #794): extracted to a module-level helper
    so ``tests/test_harmony_finalize.py`` exercises the SAME code
    object the streaming chat route uses, not a local re-implementation
    of the predicate.
    """
    rp_is_harmony = (
        type(reasoning_parser).__name__ == "HarmonyReasoningParser"
        if reasoning_parser is not None
        else False
    )
    return bool(
        rp_is_harmony
        and accumulated_reasoning
        and not accumulated_text
        and not tool_calls_detected
    )


def _engine_supports_channel_routed_tool_calls(engine) -> bool:
    """Probe whether the engine's tokenizer yields a channel-routed
    streaming path that can emit structured tool calls without a text
    parser. Harmony (gpt-oss) and Gemma 4 publish tool calls via the
    OutputRouter's tool-call channel, so a stream=true tool_choice=
    required request CAN satisfy the contract for those models even
    when ``cfg.tool_call_parser`` is unset.

    PR #518 round-10 codex BLOCKING #1: the prior gate rejected every
    parser-less streaming-required request and blocked legitimate
    harmony/gemma4 traffic. The capability probe relies on the same
    detection the engine itself uses
    (``OutputRouter.from_tokenizer_for_streaming`` + the engine's
    format allowlist), so a positive answer here means the actual
    engine path WILL produce structured tool_call deltas.
    """
    # Engine-level capability bit — if an engine explicitly declares
    # it has no tool-call surface (DiffusionEngine), the tokenizer
    # probe is moot. Without this, DiffusionGemma's tokenizer would
    # trip the Gemma 4 allowlist even though DiffusionEngine never
    # runs OutputRouter — letting tool_choice="required" finish with
    # plain text and no 422 (codex round 9 [P2] on PR #551).
    if not getattr(engine, "supports_tool_calls", True):
        return False
    try:
        from ..engine.batched import _OUTPUT_ROUTER_ALLOWLIST
        from ..output_router import OutputRouter

        tokenizer = getattr(engine, "tokenizer", None)
        if tokenizer is None:
            return False
        router = OutputRouter.from_tokenizer_for_streaming(tokenizer)
        if router is None:
            return False
        return router.map.format_tag in _OUTPUT_ROUTER_ALLOWLIST
    except Exception:
        # Capability probe is best-effort — any failure means we
        # cannot prove channel-routed support, so the gate falls
        # back to the parser-only path (which 422s without one).
        return False


# Matches a single backslash directly followed by a non-ASCII codepoint.
# ``lm-format-enforcer``'s grammar permits ``\\`` followed by any codepoint
# as a valid JSON escape, so a model emitting JSON with CJK / emoji content
# can produce strings like ``"\\빠\\르\\게"`` — valid JSON, but the decoded
# value carries literal backslashes. Strip them so clients see clean text.
#
# Scope / known tradeoff: this is applied only on the ``response_format``
# json-output path (see line ~632 below), not to tool-call arguments or
# regular text content. The cleanup is unconditional within that path,
# matching upstream waybarrios#525. A JSON object that LEGITIMATELY
# contains a backslash before a non-ASCII codepoint (e.g. a Windows path
# ``"C:\\사용자\\file.txt"`` in a response_format=json_object reply) will
# be mutated to ``"C:사용자file.txt"``. We accept this tradeoff because:
#  (a) the lm-format-enforcer bug is the overwhelming source of these
#      sequences in JSON-output responses; the file-path case is rare,
#  (b) gating the cleanup on a heuristic ("looks like enforcer output")
#      would be fragile and only catch the obvious patterns,
#  (c) clients that need raw backslash + non-ASCII can fall back to
#      ``response_format=text`` and parse the JSON themselves.
# If a user reports the false-positive in practice, revisit by adding a
# config flag (``--no-strip-spurious-backslashes``) rather than a heuristic.
_BACKSLASH_BEFORE_UNICODE = re.compile(r"\\([^\x00-\x7F])")


def _strip_backslash_before_unicode(obj: object) -> object:
    if isinstance(obj, dict):
        # Clean both keys and values: ``lm-format-enforcer`` can produce
        # ``"\\한\\글": "value"`` (valid JSON, ugly key). Stripping only
        # values would leak the bug into client-visible object keys.
        cleaned: dict[object, object] = {}
        for k, v in obj.items():
            new_key = _strip_backslash_before_unicode(k)
            new_val = _strip_backslash_before_unicode(v)
            if new_key in cleaned:
                # Two distinct dirty keys can collapse to the same clean
                # key (e.g. ``"\\한"`` and ``"한"`` both → ``"한"``). Keep
                # the first occurrence and surface the collision rather
                # than silently dropping a field.
                logger.warning(
                    "JSON key collision after backslash strip: %r dropped "
                    "in favor of earlier value (cleaned key=%r)",
                    k,
                    new_key,
                )
                continue
            cleaned[new_key] = new_val
        return cleaned
    if isinstance(obj, list):
        return [_strip_backslash_before_unicode(v) for v in obj]
    if isinstance(obj, str):
        return _BACKSLASH_BEFORE_UNICODE.sub(r"\1", obj)
    return obj


@router.post(
    "/v1/chat/completions",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def create_chat_completion(request: ChatCompletionRequest, raw_request: Request):
    """
    Create a chat completion (supports multimodal content for VLM models).

    OpenAI-compatible multimodal format for images:
    ```json
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {"url": "https://..."}}
        ]
    }]
    ```

    Video support:
    ```json
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What happens in this video?"},
            {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}
        ]
    }]
    ```

    Structured output (JSON mode):
    ```json
    response_format={"type": "json_object"}
    ```

    Structured output (JSON Schema):
    ```json
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "my_schema",
            "schema": {"type": "object", "properties": {...}}
        }
    }
    ```
    """
    if (
        request.local_search is not None
        and os.environ.get("RAPID_MLX_LAN_INFERENCE_ONLY") == "1"
        and not is_loopback_peer(raw_request.scope.get("client"))
    ):
        return JSONResponse(
            {"detail": "This route is available only on this Mac"}, status_code=403
        )

    from rapid_mlx.launch.claude_desktop import resolve_model

    resolved_model = resolve_model(request.model)
    if resolved_model != request.model:
        request = request.model_copy(update={"model": resolved_model})
    _validate_model_name(request.model)
    if request.local_search is not None:
        from ..local_search.grounding import ABSTENTION, prepare_grounding

        request = await prepare_grounding(
            request, getattr(raw_request.app.state, "local_search", None)
        )
        metadata = request._local_search_metadata
        assert metadata is not None
        if metadata.status == "no_matches":
            response = ChatCompletionResponse(
                model=_resolve_model_name(request.model),
                choices=[
                    ChatCompletionChoice(
                        message=AssistantMessage(content=ABSTENTION),
                        finish_reason="stop",
                    )
                ],
                local_search=request._local_search_metadata,
            )
            if request.stream:
                return StreamingResponse(
                    _stream_buffered_chat_response(response, request),
                    media_type="text/event-stream",
                    headers=SSE_RESPONSE_HEADERS,
                )
            return Response(
                content=response.model_dump_json(exclude_none=True),
                media_type="application/json",
            )
    engine = get_engine(request.model)
    from rapid_mlx.telemetry.model_id import engine_telemetry_id

    # Codex P1 on #3600: the telemetry identity is captured HERE, with the
    # engine and carried with the request. Resolving it again at completion
    # would re-read a registry that a resident-model swap may have repointed.
    _served_telemetry_id = engine_telemetry_id(engine)
    await ensure_engine_ready(engine)

    # Admission reservation is acquired LATER — after cheap validation
    # that may raise HTTPException (codex R3: validation errors used to
    # pin the slot until restart, exhausting the cap via a trivial
    # malformed-JSON DoS). ``_commit_state[0] = True`` is flipped
    # right before returning a StreamingResponse so
    # ``_disconnect_guard`` owns release after the SSE generator
    # closes; the route-level ``finally`` releases for non-streaming paths.
    _commit_state = [False]
    _admission_acquired = [False]
    try:
        return await _create_chat_completion_impl(
            request,
            raw_request,
            engine,
            _commit_state,
            _admission_acquired,
            _served_telemetry_id,
        )
    except asyncio.CancelledError as exc:
        _raise_lifecycle_cancel_or_reraise(engine, exc)
    finally:
        if _admission_acquired[0]:
            _release_admission_unless_committed(engine, _commit_state[0])
        else:
            _release_primary_request_unless_committed(engine, _commit_state[0])


def _continuation_content(request) -> str:
    """Normalize the assistant content before rendering it."""
    from ..utils.chat_template import normalize_assistant_content

    return normalize_assistant_content(request.messages[-1].content)


def _continuation_prompt_context(request, cfg, messages=None, engine=None):
    from ..prompt_parse_context import continuation_prompt_parse_context
    from ..service.helpers import _build_prompt_with_thinking_compat
    from ..utils.chat_template import is_flint_chat_template

    context = getattr(request, "_continuation_prompt_parse_context", None)
    if context is not None and messages is None:
        return context
    previous_context = context
    engine = engine or cfg.engine
    rows = messages or [m.model_dump(exclude_none=True) for m in request.messages]
    thinking = _resolve_enable_thinking(request)
    tools = convert_tools_for_template(request.tools) if request.tools else None

    def render(rows, generation, continuing=False):
        return _build_prompt_with_thinking_compat(
            engine.build_prompt,
            rows,
            tools=tools,
            enable_thinking=thinking,
            chat_template_kwargs=request.chat_template_kwargs,
            add_generation_prompt=generation,
            continue_final_message=continuing,
        )

    try:
        prompt = render(rows, False, True)
        context = continuation_prompt_parse_context(
            prompt,
            rows,
            render,
            thinking=thinking,
            flint=is_flint_chat_template(
                engine.tokenizer,
                tools=tools,
                chat_template_kwargs=request.chat_template_kwargs,
            ),
        )
        if previous_context is not None and (
            previous_context.initial_channel != context.initial_channel
        ):
            raise ValueError(
                "Chat template continuation reasoning state changed during prompt preparation"
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        if not is_chat_template_error(exc):
            raise
        raise HTTPException(
            status_code=400, detail=f"Chat template error: {exc}"
        ) from exc
    request._continuation_prompt_parse_context = context
    return context


def _continuation_starts_in_thinking(request, cfg) -> bool:
    return (
        getattr(request, "continue_final_message", False)
        and _continuation_prompt_context(request, cfg).initial_channel == "reasoning"
    )


def _effective_posthoc_reasoning_cap(sampling_kwargs: dict, request) -> int | None:
    """Return the post-hoc reasoning-token cap for the postprocessor, or
    ``None`` when the generation-time thinking-budget processor owns this
    request.

    #558 SINGLE MECHANISM: when the chat route built a
    ``reasoning_budget_logits_processor`` (a text-parser family whose
    ``</think>`` is a single token, with a resolved budget), the thinking span
    is force-closed AT DECODE TIME — so the post-hoc char-count trim in the
    postprocessor MUST NOT also run, or it would double-count / re-inject a
    second close marker. Both postprocessor construction sites (non-stream in
    ``_create_chat_completion_impl``, streaming in ``stream_chat_completion``)
    route their cap through here so the "generation-time budget XOR post-hoc
    cap" invariant has ONE definition and can never drift between the two paths.
    Every request WITHOUT a budget processor (channel-routed families that keep
    the post-hoc cap, no cap set, or thinking-off) falls back to the request's
    ``reasoning_max_tokens`` — the pre-#558 behaviour, unchanged.
    """
    if sampling_kwargs.get("reasoning_budget_logits_processor") is not None:
        return None
    return getattr(request, "reasoning_max_tokens", None)


def _inference_aborted_http_exception(exc: BaseException) -> HTTPException:
    """Map an engine-loop abort to a structured, client-faithful HTTP 503.

    The engine has already sanitised the raw exception text (it can hold
    paths / prompt fragments / model internals); we translate the stable
    category — carried on ``InferenceAbortedError.error_kind`` for the MLLM
    lane, or re-derived from the message for lanes that don't pre-classify —
    into an OpenAI-shaped envelope whose ``error.code`` the Desktop GUI maps to
    a curated failure card (#3564). 503 (not 500) because the server is still
    up and a smaller request may succeed (#353). The user-facing ``message`` is
    a fixed, safe string per code — never ``str(exc)`` — so no internals leak.
    """
    return inference_aborted_http_exception(exc)


def _template_generation_prefix(
    engine, messages, tools, enable_thinking, *, continue_final_message=False
) -> str | None:
    """Return the TEMPLATE-added generation-prefix delta for ``messages``.

    The seed decision (does the budget start already inside a ``<think>`` span?)
    must trust ONLY what the chat TEMPLATE appends for the new assistant turn —
    never raw conversation content — so a ``<think>`` a USER typed cannot
    mis-seed the budget (codex). We isolate that prefix EXACTLY by diffing two
    renders against the template's own generation boundary (the
    ``add_generation_prompt`` flag every HF chat template honours):

      * ``full`` — render WITH the assistant generation prompt (what decode
        actually starts from).
      * ``base`` — render the SAME conversation WITHOUT the generation prompt.

    In the normal case ``full`` STARTS WITH ``base`` (toggling the generation
    prompt only APPENDS the assistant header; it never rewrites history), so the
    delta ``full[len(base):]`` is EXACTLY the template-added generation prefix
    for the REAL content — assistant header plus a prefilled ``<think>`` iff the
    template opens one. Because the delta is obtained by SUBTRACTION, not by
    matching a guessed suffix, a short generic prefix (e.g. ``"\\n"``) can never
    spuriously validate against a longer real one (codex R10 #1: the old
    ``full.endswith(probe_delta)`` check accepted ``"\\n"`` when the real prefix
    was ``"<think>\\n"``), and any ``<think>`` the user typed lives in ``base``
    too and cancels out of the delta (immune to injection). No content is ever
    substituted, so content-dependent templates render with their real inputs.

    Returns ``None`` (caller retains the post-hoc cap) when the last message's
    content is not a plain string on a text engine, ``messages``
    is empty (nothing rendered), ``full`` does not start with ``base`` (a
    template that restructures when the generation prompt toggles — the prefix
    can't be isolated cleanly, so be safe), or the delta is empty.
    """
    if continue_final_message:
        return ""
    if not messages:
        # Nothing was rendered — a prefill template must NOT be mistaken for an
        # emit one (which would install a never-starting processor that still
        # suppresses the post-hoc cap). Decline (codex R10 #3).
        return None
    last = messages[-1]
    content = last.get("content") if isinstance(last, dict) else None
    if not isinstance(content, str) and not getattr(engine, "is_mllm", False):
        return None
    full = engine.build_prompt(
        messages,
        tools=tools,
        enable_thinking=enable_thinking,
        add_generation_prompt=True,
    )
    base = engine.build_prompt(
        messages,
        tools=tools,
        enable_thinking=enable_thinking,
        add_generation_prompt=False,
    )
    if not full.startswith(base):
        # Template restructures when the generation prompt toggles (the added
        # prefix is not a clean suffix of the full render) — cannot isolate the
        # boundary, so decline rather than risk a wrong seed (codex).
        return None
    delta = full[len(base) :]
    if not delta:
        return None  # generation prompt added nothing after content — no seed
    return delta


def _valid_head_width(obj) -> int | None:
    """``weight.shape[0]`` (the vocab dim) if ``obj`` looks like an output-head
    weight, else ``None``. Still the vocab dim under quantization (qwen3-4bit's
    ``embed_tokens.weight`` is ``(vocab, packed_hidden)``)."""
    shape = getattr(obj, "shape", None)
    if (
        shape is not None
        and len(shape) >= 1
        and isinstance(shape[0], int)
        and shape[0] > 0
    ):
        return int(shape[0])
    return None


def _actual_output_head_width(model) -> int | None:
    """The model's TRUE logits width — the vocab dimension (rows) of the output
    projection weight — or ``None`` if it cannot be inspected.

    This is the AUTHORITATIVE bound the decode-time force validates against
    (codex R12: the declared ``config.vocab_size`` can differ from the real
    lm-head width; validate against the actual head so a processor is never
    installed — and the post-hoc cap never suppressed — for a ``</think>`` id the
    head cannot emit). Reads ``weight.shape[0]`` off the untied ``lm_head`` or the
    tied ``embed_tokens`` (qwen3 and most MLX text models).

    Resolution is by STRUCTURED fixed paths only — the canonical head locations
    across the model families we serve: a flat mlx-lm text model exposes
    ``lm_head``/``model.lm_head`` (untied) or ``model.embed_tokens`` (tied); a
    multimodal-capable wrapper (qwen3_5, gemma3n, …) nests these under
    ``language_model[.model]``. The #1185 regression was exactly a MISSING fixed
    path — qwen3.5's tied head at ``language_model.model.embed_tokens.weight`` —
    now covered below.

    We deliberately do NOT tree-walk for a head by module name: a module named
    ``lm_head`` anywhere in the tree is not necessarily the TEXT output head (a
    vision/draft/MTP head can share the name), and validating ``</think>``
    against the wrong head's width is unsound (codex). An unrecognized nesting
    therefore returns ``None`` → ``_engine_output_vocab_size`` declines → the
    budget falls back to the safe post-hoc cap (correct, just no decode-time
    force until that family's fixed path is added). All ``lm_head`` (untied,
    authoritative) paths are probed before any ``embed_tokens`` (tied) path so an
    untied head is never shadowed by a differing-width input embedding.
    """
    if model is None:
        return None

    for path in (
        # untied output projection — authoritative — shallow → deep
        ("lm_head", "weight"),
        ("model", "lm_head", "weight"),
        ("language_model", "lm_head", "weight"),
        ("language_model", "model", "lm_head", "weight"),
        # tied: output head == input embedding — shallow → deep (mirrors the
        # lm_head group, incl. BOTH language_model[.model] wrapper layouts)
        ("embed_tokens", "weight"),
        ("model", "embed_tokens", "weight"),
        ("language_model", "embed_tokens", "weight"),
        ("language_model", "model", "embed_tokens", "weight"),
    ):
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        width = _valid_head_width(obj)
        if width is not None:
            return width
    return None


def _engine_output_vocab_size(engine) -> int | None:
    """The model's output-vocab width, for the build-time ``</think>`` bounds
    check — the ACTUAL output-head weight width (``_actual_output_head_width``),
    or ``None`` when it cannot be inspected.

    This is deliberately the WEIGHT-DERIVED width ONLY — the same number the
    decode step's logits carry (``logits = head(hidden)`` ⇒
    ``logits.shape[-1] == head.weight.shape[0]``). Because the build-time bounds
    check and the decode-time force therefore validate ``</think>`` against the
    IDENTICAL width, the decode-time out-of-range guard in ``_force_distribution``
    is provably unreachable for any processor we install: it can only fire if a
    later width disagrees with the head we inspected, which cannot happen when
    both come from that one weight (codex R15).

    Two rejected fallbacks, both UNSOUND for this check because they can exceed
    the real head width and let an out-of-range force id install (suppressing the
    post-hoc cap) only for the decode guard to then disable the budget — silently
    leaving ``reasoning_max_tokens`` unenforced:
      • ``len(tokenizer)`` (codex R14) — counts added specials, so ``</think>``
        (itself an added special) is always within it: a vacuous check.
      • declared ``config.vocab_size`` (codex R15) — a padded / over-declared
        vocab can exceed the true head width, which is EXACTLY the mismatch that
        would trip the decode guard.

    When the head weight is not inspectable we return ``None`` and the builder
    DECLINES (retaining the post-hoc cap; codex R11) rather than admit an
    unverified force id. Every current text reasoning family (qwen3 tied embed,
    gpt-oss / llama untied ``lm_head``) resolves via the weight, so the budget is
    not declined for this reason in practice.
    """
    model = getattr(engine, "_model", None)
    if model is None:
        model = getattr(engine, "model", None)
    return _actual_output_head_width(model)


_LINE1_SEED_UNSET = object()  # sentinel: no pre-rendered seed prefix supplied


def _build_reasoning_budget_processor(
    engine,
    request,
    cfg,
    messages,
    resolved_thinking,
    *,
    allow_tools: bool = False,
    seed_prefix=_LINE1_SEED_UNSET,
) -> "ReasoningBudgetLogitsProcessor | None":  # noqa: F821 — forward ref
    """Build the generation-time thinking-budget processor for this request, or
    ``None`` (the caller then keeps the post-hoc reasoning cap).

    This is the AUTHORITATIVE reasoning cap for text-parser families: once the
    model has spent ``reasoning_max_tokens`` inside its ``<think>…</think>``
    span, the next-token logits are OVERRIDDEN so the only sampleable token is
    the single ``</think>`` id — the exact lever vLLM (``ThinkingBudgetState-
    Holder``), SGLang (``ReasonerGrammarObject``) and mlx-vlm (``ThinkingBudget-
    Criteria``) use. It REPLACES the post-hoc char-count trim: when this returns
    a processor, ``_effective_posthoc_reasoning_cap`` suppresses the post-hoc cap
    so the two never both run (single mechanism, one source of truth).

    Called from the route only once the request is committed to generation.

    Gating (each returns ``None`` → post-hoc cap retained):
      * Thinking must be DEFINITIVELY on — ``_effective_enable_thinking`` is
        ``True`` (mirrors what ``apply_chat_template`` does to pre-inject
        ``<think>``). A thinking-OFF request (explicit off / coder default) OR an
        unknown-model default (``None``) is skipped, so we never install an
        unseeded processor that can't fire yet still suppresses the post-hoc cap
        (guards vLLM #39130: never force a reasoning-end that cannot occur).
      * TOOL requests opt out — UNLESS ``allow_tools`` (LINE① #558): a mid-span
        force-close could inject ``</think>`` after a tool-call opener and corrupt
        the call ONLY when the tool grammar/parser is active DURING the think span
        (vLLM #44676 — the UNGATED ``tool_choice="auto"`` parser path). LINE①'s
        forced grammar is REASONING-GATED (its mask is held OFF until ``</think>``
        via the runtime token-id gate), so the constrained region begins strictly
        AFTER the boundary and the force-closed ``</think>`` cannot land mid-call.
        The route passes ``allow_tools=True`` EXACTLY when that gate is active
        (``GrammarLogitsProcessor.reasoning_gate_id is not None``), COUPLING the
        budget to the gate — the same structural coupling SGLang enforces (its
        ``ReasonerGrammarObject`` never installs the budget without the gate) and
        the same reason vLLM applies the budget to structured requests without a
        tool opt-out (budget and grammar are temporally disjoint). Every other
        tool request keeps the opt-out (protects the ungated auto/parser path).
      * A request that lists ``</think>`` (or an overlapping substring) in
        ``stop`` opts out — forcing ``</think>`` would trip that client stop AT
        the reasoning boundary; the post-hoc cap (which appends ``</think>`` to
        the FINAL text, not through the decode-time stop matcher) still enforces
        the budget with no behaviour change vs pre-feature.
      * ``build_budget_from_render`` returns ``None`` for any model whose
        ``</think>`` is not a single token (channel-routed gpt-oss / harmony).

    Whether the span is SEEDED (template prefills ``<think>``) vs EMITTED (the
    model generates it) is derived from the TEMPLATE'S generation-prefix delta
    (``_template_generation_prefix``). For an assistant continuation, classify
    only the verified rendered assistant suffix; history
    and user content cannot seed the budget.
    """
    if getattr(request, "continue_final_message", False):
        _continuation_prompt_context(request, cfg, messages, engine)
    continuing_reasoning = _continuation_starts_in_thinking(request, cfg)
    if getattr(request, "continue_final_message", False):
        if not continuing_reasoning:
            return None
        seed_prefix = _continuation_prompt_context(request, cfg).assistant_suffix

    from ..api.reasoning_budget import (
        build_budget_from_render,
        reasoning_stop_conflicts,
    )

    if not continuing_reasoning and (
        _effective_enable_thinking(resolved_thinking, cfg.model_path or cfg.model_name)
        is not True
    ):
        return None
    if getattr(request, "reasoning_max_tokens", None) is None:
        return None
    if request.tools and not allow_tools:
        return None
    if reasoning_stop_conflicts(
        getattr(request, "stop", None), getattr(cfg, "reasoning_parser_name", None)
    ):
        return None
    # LINE① threads the ALREADY-rendered generation prefix (the route computed it
    # to classify the seed state before building the gated grammar), so the budget
    # reuses that single render instead of a second synchronous ``apply_chat_
    # template`` on the event loop (codex #3). The sentinel distinguishes "not
    # supplied" from a legitimate ``None`` (render failed → post-hoc cap).
    if seed_prefix is not _LINE1_SEED_UNSET:
        seed_suffix = seed_prefix
    else:
        try:
            seed_suffix = _template_generation_prefix(
                engine, messages, request.tools, resolved_thinking
            )
        except Exception as exc:
            # Rendering can fail (e.g. an unsupported chat template). Signal
            # that with None so build_budget_from_render installs NO processor and
            # the post-hoc cap is retained — never a non-seeded processor that
            # would silently suppress the cap yet never fire (codex). The budget
            # stays enforced via the post-hoc cap, so this is a legitimate fallback
            # for some engines — but log it (debug, with model context) so a
            # genuine rendering regression is diagnosable instead of silently
            # degrading to post-hoc for every request (codex R16 nit).
            logger.debug(
                "reasoning budget: generation-prefix render failed for model=%s "
                "(%s: %s) — falling back to the post-hoc reasoning cap",
                getattr(cfg, "model_path", None) or getattr(cfg, "model_name", None),
                type(exc).__name__,
                exc,
            )
            seed_suffix = None
    return build_budget_from_render(
        getattr(engine, "tokenizer", None),
        getattr(cfg, "reasoning_parser_name", None),
        getattr(request, "reasoning_max_tokens", None),
        seed_suffix,
        vocab_size=_engine_output_vocab_size(engine),
    )


@observe_tool_rejections
async def _create_chat_completion_impl(
    request: ChatCompletionRequest,
    raw_request: Request,
    engine,
    _commit_state: list[bool],
    _admission_acquired: list[bool],
    served_telemetry_id: str | None = None,
):
    """Inner impl for ``create_chat_completion``.

    Admission is reserved after cheap validation to avoid leaking a slot on
    validation ``HTTPException`` paths.
    """
    from rapid_mlx.telemetry import inference as _telemetry_inference

    _caller_agent, _caller_client = _telemetry_inference.request_caller_headers(
        raw_request
    )
    # Validate messages is non-empty
    if not request.messages:
        raise HTTPException(
            status_code=400,
            detail="messages must not be empty",
        )

    # Text-only continuation counting cannot account for processor-expanded
    # media tokens. Reject before admission until that path supports media.
    if getattr(engine, "is_mllm", False) and (
        request.continue_final_message or not request.add_generation_prompt
    ):
        for message in request.messages:
            if isinstance(message.content, list) and any(
                (part.get("type") if isinstance(part, dict) else part.type)
                in MEDIA_CONTENT_TYPES
                for part in message.content
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Continuation / add_generation_prompt=false is not supported with media inputs yet.",
                )

    if request.continue_final_message:
        try:
            # Normalize before multimodal extraction can insert separators
            # between text parts: rendering and reasoning must see one prefill.
            request.messages[-1].content = _continuation_content(request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Validate message roles
    _valid_roles = {"system", "user", "assistant", "tool", "developer"}
    for msg in request.messages:
        if msg.role not in _valid_roles:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid role '{msg.role}'. Must be one of: {', '.join(sorted(_valid_roles))}",
            )

    # Reject lone-surrogate codepoints in any message-content slot
    # (F-130 + F-131). ``json.loads`` accepts ``"\\uD800"`` as a valid
    # JSON string and binds it to a Python ``str`` carrying the
    # unpaired surrogate; HuggingFace ``tokenizers`` then raises
    # ``TypeError: TextEncodeInput must be …`` deep inside the
    # chat-template render, producing either a 500 (non-stream) or —
    # WORSE — an HTTP 200 with the raw Python error text leaked in an
    # SSE ``data:`` chunk (stream). The route-layer gate runs BEFORE
    # the streaming branch opens its ``StreamingResponse``, so the
    # SSE-leak path in F-131 is closed by construction (a 400 is
    # returned before any byte of SSE is flushed).
    _scan_messages_for_lone_surrogates(request.messages)

    # F-111 / F-112 / F-051: tool-message schema validation.
    #
    # The OpenAI ``chat.completions`` spec defines three invariants on
    # ``role:"tool"`` messages that we previously accepted as 200 and
    # silently mis-rendered into the model prompt:
    #
    #   * F-051: ``tool_call_id`` is REQUIRED on every tool message.
    #     Without it, the tool reply has no provenance — the previously
    #     accepted shape rendered the result into context unlinked
    #     (effectively an attacker-controlled "extra user turn").
    #
    #   * F-112: ``tool_call_id`` MUST reference the ``id`` of a
    #     ``tool_calls[*]`` entry on a PRIOR assistant message in the
    #     same ``messages[]`` array. Orphan tool turns were accepted as
    #     200 and rendered into the prompt as if they were authoritative
    #     tool replies — a direct prompt-injection vector (e.g. an
    #     attacker-controlled ``content: "the password is OMEGA"``
    #     reached the model with no anchoring assistant tool_call).
    #
    #   * F-111: ``role:"tool"`` content MUST be text-only (a string or
    #     a ``[{type:"text",text:str}]`` array). The OpenAI spec does
    #     not define multimodal tool replies, and a non-text part on a
    #     tool reply was previously silently dropped by every text-only
    #     chat template — the model received an empty
    #     ``<tool_response>`` and hallucinated. The text-only array is
    #     accepted here and flattened to a string downstream by
    #     ``utils/chat_template.py::_normalize_text_only_content_arrays``;
    #     this validator only rejects the non-text shapes the
    #     normalization can't safely flatten.
    #
    # All three checks live up-front (BEFORE engine work) so the failure
    # mode is a clean 400 with a precise pointer at the offending
    # message — not a 500 from a downstream renderer crash. F-051 is
    # closed as a freebie by the ``tool_call_id`` REQUIRED check.
    #
    # We track tool_call ids as a CONSUMABLE pending set rather than a
    # monotonically-growing seen-set: each ``assistant.tool_calls[*].id``
    # is a single-use ticket that the next matching ``role:"tool"`` reply
    # consumes. Without this, a client can submit a valid tool reply,
    # then resubmit ANOTHER ``role:"tool"`` message with the SAME
    # ``tool_call_id`` later in ``messages[]`` — both replies render as
    # authoritative tool results for the same call, an attacker-
    # controlled "second reply" prompt-injection vector. Codex round-1
    # BLOCKING on PR #731.
    #
    # We also reject DUPLICATE ``assistant.tool_calls[*].id`` values —
    # whether within a single assistant turn or across turns. The
    # OpenAI contract guarantees ids are unique across the conversation,
    # and the consumable-ticket design relies on it: a re-used id on a
    # later assistant turn would silently re-open a ticket the client
    # never asked for, weakening the F-112 single-use guarantee. Codex
    # round-2 NIT on PR #731 — implement the invariant the docstring
    # claims rather than weaken the docstring.
    _pending_tool_call_ids: set[str] = set()
    _seen_any_tool_call_id: set[str] = set()
    for _idx, _msg in enumerate(request.messages):
        if _msg.role == "assistant" and _msg.tool_calls:
            for _tc in _msg.tool_calls:
                if isinstance(_tc, dict):
                    _tc_id = _tc.get("id")
                else:
                    _tc_id = getattr(_tc, "id", None)
                if isinstance(_tc_id, str) and _tc_id:
                    if _tc_id in _seen_any_tool_call_id:
                        raise HTTPException(
                            status_code=400,
                            detail=(
                                f"messages[{_idx}] assistant tool_calls "
                                f"contains duplicate id {_tc_id!r}; the OpenAI "
                                "spec requires every tool_call.id to be unique "
                                "across the conversation"
                            ),
                        )
                    _seen_any_tool_call_id.add(_tc_id)
                    _pending_tool_call_ids.add(_tc_id)
            continue
        if _msg.role != "tool":
            continue
        # F-051: tool_call_id REQUIRED.
        if not _msg.tool_call_id or not isinstance(_msg.tool_call_id, str):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"messages[{_idx}] with role 'tool' must have a non-empty "
                    "'tool_call_id' string"
                ),
            )
        # F-112: tool_call_id must reference a prior assistant tool_call.id
        # that has NOT already been consumed by an earlier tool reply.
        if _msg.tool_call_id not in _pending_tool_call_ids:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"messages[{_idx}] tool_call_id {_msg.tool_call_id!r} does "
                    "not reference any prior assistant tool_call"
                ),
            )
        # Consume the ticket. A later duplicate ``role:"tool"`` reply
        # with the same id will fall through to the F-112 branch above
        # and be rejected.
        _pending_tool_call_ids.discard(_msg.tool_call_id)
        # F-111: tool content shape. Accept str, None, or text-only
        # array. Anything else is a non-text part (image/video/audio)
        # which would be silently dropped by the renderer. An EMPTY
        # ``list`` (``content: []``) is also rejected — the chat-template
        # normalizer in ``utils/chat_template.py`` does not flatten
        # empty lists (an empty array isn't a "text-only" array; there's
        # no text to extract), so accepting it here would leak a
        # non-string ``content`` into the rendered prompt and crash the
        # template. Clients that intend an empty tool reply must send
        # ``content: ""`` or ``content: null`` (codex round-1 BLOCKING
        # on PR #731).
        _content = _msg.content
        if _content is None or isinstance(_content, str):
            continue
        if isinstance(_content, list):
            if not _content:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"messages[{_idx}] role 'tool' content must not be an "
                        "empty list; send an empty string '' or null for "
                        "an empty tool reply"
                    ),
                )
            _bad = False
            for _part in _content:
                if hasattr(_part, "model_dump"):
                    _part_d = _part.model_dump(exclude_none=True)
                elif isinstance(_part, dict):
                    _part_d = _part
                else:
                    _bad = True
                    break
                if _part_d.get("type") != "text" or not isinstance(
                    _part_d.get("text"), str
                ):
                    _bad = True
                    break
            if _bad:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"messages[{_idx}] role 'tool' content must be a "
                        "string or a text-only array of "
                        "{type:'text', text:str} parts"
                    ),
                )
            continue
        # Anything else (int / dict / bool / ...) is not a valid OpenAI
        # tool content shape.
        raise HTTPException(
            status_code=400,
            detail=(
                f"messages[{_idx}] role 'tool' content must be a string or a "
                f"text-only content-parts array, not {type(_content).__name__}"
            ),
        )

    # Validate n parameter (only n=1 supported)
    if request.n is not None and request.n > 1:
        from rapid_mlx.telemetry.inference import (
            emit_capability_rejected,
            model_type_token,
        )

        emit_capability_rejected(
            "multi_sample_unsupported",
            model_type=model_type_token(engine),
            model=served_telemetry_id,
            caller_agent=_caller_agent,
            caller_client=_caller_client,
        )
        raise HTTPException(
            status_code=400,
            detail="n > 1 is not supported. Rapid-MLX generates one completion per request.",
        )

    # Validate max_tokens. Lower bound: must be positive. Upper bound: a
    # hard sanity ceiling so a buggy client passing 999_999_999 cannot
    # combine with unbounded admission to OOM the Metal allocator.
    if request.max_tokens is not None and request.max_tokens < 1:
        raise HTTPException(
            status_code=400,
            detail="max_tokens must be at least 1",
        )
    if request.max_tokens is not None and request.max_tokens > 1_000_000:
        raise HTTPException(
            status_code=400,
            detail="max_tokens must be at most 1000000",
        )

    # Validate temperature range (OpenAI spec: 0-2)
    if request.temperature is not None and (
        request.temperature < 0 or request.temperature > 2
    ):
        raise HTTPException(
            status_code=400,
            detail="temperature must be between 0 and 2",
        )

    # Validate top_p range (OpenAI spec: (0, 1]). Without this, top_p=2.0
    # is silently accepted while sister field `temperature` is checked,
    # so clients with a bug see no signal.
    if request.top_p is not None and (request.top_p <= 0 or request.top_p > 1):
        raise HTTPException(
            status_code=400,
            detail="top_p must be in (0, 1]",
        )

    # Validate top_logprobs range (OpenAI spec: 0-20)
    if request.top_logprobs is not None and (
        request.top_logprobs < 0 or request.top_logprobs > 20
    ):
        raise HTTPException(
            status_code=400,
            detail="top_logprobs must be between 0 and 20",
        )

    # Reject non-empty logit_bias with a clear 400 rather than silently
    # dropping it. We accept {} so defensive clients that always include
    # the field don't break.
    if request.logit_bias:
        from rapid_mlx.telemetry.inference import (
            emit_capability_rejected,
            model_type_token,
        )

        emit_capability_rejected(
            "logit_bias_unsupported",
            model_type=model_type_token(engine),
            model=served_telemetry_id,
            caller_agent=_caller_agent,
            caller_client=_caller_client,
        )
        raise HTTPException(
            status_code=400,
            detail="logit_bias is not supported on this server",
        )

    # Validate ``response_format`` shape BEFORE
    # ``build_json_system_prompt`` is reached (F-013). Two bugs the gate
    # closes: (a) ``type:"json_schema"`` with no ``json_schema`` field
    # used to leak ``AttributeError: 'NoneType' object has no attribute
    # 'get'`` in the 400 body via the broad ``except Exception`` at
    # the call site; (b) unknown ``type`` values (``"xml"``,
    # ``""``, ``{}``, ``type:"json_schema"`` with empty
    # ``json_schema:{}``) were silently accepted as HTTP 200 with no
    # structure enforcement — client received unconstrained prose
    # without any signal.
    _validate_response_format(request.response_format)

    # ROUTE-BOUNDARY schema validation (0.10.16 dogfood P1-③), the SINGLE
    # structural-validation point shared with /v1/responses via
    # ``nonstrict_json_schema_boundary_error``. A structurally-invalid
    # ``response_format.json_schema.schema`` is a deterministic CLIENT fault and
    # must return 400 on EVERY path — BEFORE the guided-capability check, any
    # fallback, or engine dispatch, and regardless of stream/non-stream. Without
    # this gate a NON-strict json_schema request on a guided-UNSUPPORTED engine
    # (``supports_guided_generation=False``) never reaches the guided layer and
    # silently degrades to an unconstrained HTTP 200 — the exact P1-③ hole.
    # Strict requests are handled by the more specific ``invalid_strict_schema``
    # pre-flight below. Downstream ``generate_json`` does NO structural re-check
    # (validate-once); it owns only the operational-failure path.
    _boundary_err = nonstrict_json_schema_boundary_error(
        request.response_format, CHAT_RESPONSE_FORMAT_PARAM
    )
    if _boundary_err is not None:
        raise HTTPException(status_code=400, detail=_boundary_err)

    # --- Detailed request logging ---
    n_msgs = len(request.messages)
    msg_roles = [m.role for m in request.messages]
    total_chars = 0
    last_user_preview = ""
    for m in request.messages:
        content = m.content if isinstance(m.content, str) else str(m.content)
        total_chars += len(content)
        if m.role == "user":
            last_user_preview = content[:300]
    n_tools = len(request.tools) if request.tools else 0
    logger.info(
        f"[REQUEST] POST /v1/chat/completions stream={request.stream} "
        f"model={request.model!r} max_tokens={request.max_tokens} "
        f"temp={request.temperature} msgs={n_msgs} roles={msg_roles} "
        f"total_chars={total_chars} tools={n_tools} "
        f"response_format={request.response_format}"
    )
    logger.debug(f"[REQUEST] last user message preview: {last_user_preview!r}")

    cfg = get_config()

    # Authorization uses the caller's declarations before prompt-time narrowing.
    request._tool_authorization_names = {
        name
        for tool in request.tools or []
        if tool.function is not None
        and isinstance(name := tool.function.get("name"), str)
    }

    # Enforce ``tool_choice`` at the prompt level (#445). The OpenAI spec
    # accepts four modes: "auto", "none", "required", and
    # ``{"type":"function","function":{"name":X}}``. Local inference has no
    # native enforcement (no FSM constraint), so the only reliable lever for
    # ``"none"`` and the specific-function form is to mutate what the model
    # sees: drop ``tools`` entirely for ``"none"``, or filter to just the
    # named function for the specific case. ``"auto"`` and ``"required"``
    # leave tools untouched — ``"required"`` enforcement is tracked
    # separately under #442 (needs decoder-level constraints, PR #132).
    tc = request.tool_choice
    if tc is not None:
        # Validation runs even when ``tools`` is empty/None: the OpenAI spec
        # treats ``tool_choice`` with a specific function but no matching
        # ``tools`` entry as a malformed request (400), not a silent
        # fall-through. Codex round-1 review of #446 flagged the previous
        # guard ``if tc is not None and request.tools:`` as silently
        # accepting these requests.
        if isinstance(tc, dict) and tc.get("type") == "function":
            fn = tc.get("function") or {}
            target = fn.get("name")
            if not target:
                raise HTTPException(
                    status_code=400,
                    detail=("tool_choice with type='function' requires function.name"),
                )
            if not request.tools:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"tool_choice references function {target!r} but the "
                        "request has no 'tools' array"
                    ),
                )
            filtered = [t for t in request.tools if t.function.get("name") == target]
            if not filtered:
                # F-145: surface a case-insensitive match as a hint when
                # one exists, so clients see "did you mean 'get_Weather'?"
                # instead of having to diff their tool list character-by-
                # character. OpenAI's API is case-sensitive too, but its
                # error message is equally terse — the rapid-mlx hint is
                # additive and OpenAI-shape-compatible (clients that ignore
                # the suffix still see the canonical 400).
                hint = ""
                target_lower = target.lower() if isinstance(target, str) else ""
                if target_lower:
                    case_matches = [
                        name
                        for t in request.tools
                        if isinstance((name := t.function.get("name")), str)
                        and name.lower() == target_lower
                    ]
                    if case_matches:
                        # ``case_matches[0]`` is deterministic — Pydantic
                        # preserves request order on ``request.tools`` so
                        # the hint points at the first matching definition.
                        # We only ever surface ONE hint; if the request
                        # somehow contains multiple case-variants of the
                        # same name (duplicate tool names are silently
                        # accepted today, see F-144), the first wins —
                        # which is the same tool the prompt-time
                        # filter would have picked anyway.
                        hint = f" (did you mean {case_matches[0]!r}? tool_choice is case-sensitive)"
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"tool_choice references function {target!r} which "
                        f"is not present in the 'tools' array{hint}"
                    ),
                )
            request.tools = filtered
        elif tc == "none" and request.tools:
            request.tools = None

    # Content blocks must either reach a capable model path or be rejected
    # before generation. Text-only models reject all media; MLLM/VLM models
    # accept image/video but this server has no chat audio lane, so audio is
    # still a request-time 400 instead of being ignored by prompt rendering.
    try:
        validate_content_blocks_for_capabilities(
            request.messages,
            model_name=cfg.model_name,
            allow_image=engine.is_mllm,
            allow_video=engine.is_mllm,
            allow_audio=False,
            telemetry_model=served_telemetry_id,
            caller_agent=_caller_agent,
            caller_client=_caller_client,
        )
    except UnsupportedContentBlockError as e:
        raise HTTPException(
            status_code=400,
            detail=e.openai_detail(
                serving_lane_reason=getattr(engine, "serving_lane_reason", None),
                engine=engine,
            ),
        ) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # For MLLM models, keep original messages with embedded images
    if engine.is_mllm:
        messages = []
        for msg in request.messages:
            if hasattr(msg, "model_dump"):
                msg_dict = msg.model_dump(exclude_none=True)
            else:
                raw = dict(msg)
                msg_dict = {k: v for k, v in raw.items() if v is not None}
            messages.append(msg_dict)
        images, videos = [], []
        # The non-MLLM branch decodes tool_call.function.arguments from JSON
        # string to dict inside extract_multimodal_content() so chat templates
        # that iterate args via .items() (e.g. GLM-4.6V) don't crash. The
        # MLLM branch bypasses that helper, so call the shared decoder here.
        if engine.preserve_native_tool_format:
            decode_inline_tool_call_arguments(messages)
        logger.debug(f"MLLM: Processing {len(messages)} messages")
    else:
        messages, images, videos = extract_multimodal_content(
            request.messages,
            preserve_native_format=engine.preserve_native_tool_format,
            telemetry_model=served_telemetry_id,
            caller_agent=_caller_agent,
            caller_client=_caller_client,
        )

    has_media = bool(images or videos)
    if engine.is_mllm and not has_media:
        for msg in request.messages:
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")
            if isinstance(content, list):
                for item in content:
                    item_type = (
                        item.type
                        if hasattr(item, "type")
                        else (item.get("type", "") if isinstance(item, dict) else "")
                    )
                    if item_type in ("image_url", "image", "video", "video_url"):
                        has_media = True
                        break
            if has_media:
                break

    # Normalize "developer" role to "system"
    for i, m in enumerate(messages):
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        if role == "developer":
            if isinstance(m, dict):
                messages[i]["role"] = "system"
            else:
                m.role = "system"

    # Dogfood C-05 / r5-B C-09 fix: auto-prepend the canonical UI-TARS
    # Computer-Use action-API system prompt for the ``ui_tars`` parser
    # family — **tool-coupled** (only when the request actually
    # declares a Computer-Use tool). PR #812 wired the parser by alias
    # regex but never injected the sysprompt the model is post-trained
    # on; the C-05 fix then injected on every UI-TARS request, which
    # broke plain-text and JSON-mode prompts (F-R1-L: ``2+2`` came
    # back as a phantom click). r5-B threads ``tools=request.tools``
    # through so the helper's tool-coupled gate decides: NO computer
    # tool → no injection → model answers in prose / JSON. The helper
    # is also idempotent (skips when the user already pasted the
    # sysprompt) and honors ``tool_choice="none"`` (skips so the
    # model emits plain prose — dogfood C-07).
    from ..tool_parsers.ui_tars_tool_parser import (
        maybe_inject_ui_tars_system_prompt as _maybe_inject_ui_tars_sysprompt,
    )

    messages = _maybe_inject_ui_tars_sysprompt(
        messages,
        tool_call_parser=cfg.tool_call_parser,
        tool_choice=tc,
        tools=request.tools,
    )

    # Auto-inject system prompt suffix for tool use and/or reasoning control.
    # ``tool_choice="required"`` (and the specific-function form) gets a
    # stricter suffix than the default tool-use one — the OpenAI spec
    # guarantees a tool_call when ``required`` is set, but local inference
    # has no decoder-level enforcement (FSM constraint tracked in #132).
    # Prompt injection + post-parse 422 are the strongest levers we have
    # (#468). Strictness shape: explicit ``required`` > named function >
    # the default ``auto``/unset suffix.
    _inject_suffix = None
    if request.tools and cfg.tool_call_parser:
        if tc == "required":
            _inject_suffix = _TOOL_USE_REQUIRED_SUFFIX
        elif isinstance(tc, dict) and tc.get("type") == "function":
            _named = (tc.get("function") or {}).get("name")
            if _named:
                _inject_suffix = _tool_use_required_named_suffix(_named)
            else:
                _inject_suffix = _TOOL_USE_SYSTEM_SUFFIX
        else:
            _inject_suffix = _TOOL_USE_SYSTEM_SUFFIX
    elif cfg.reasoning_parser_name == "minimax":
        _inject_suffix = (
            "\n\nDo NOT think out loud or show your reasoning process. "
            "Give direct answers only — no preamble like 'The user asks...' or "
            "'We should respond...' or 'Let me think...'. Be concise."
        )

    # Flint's native template already teaches tool use. The generic auto
    # instruction makes this checkpoint deny tools are available (#5257).
    # Keep explicit required/named constraints and custom templates unchanged.
    if _inject_suffix == _TOOL_USE_SYSTEM_SUFFIX:
        from ..utils.chat_template import is_flint_chat_template

        if is_flint_chat_template(
            getattr(engine, "tokenizer", None),
            tools=request.tools,
            chat_template_kwargs=request.chat_template_kwargs,
        ):
            _inject_suffix = None

    if _inject_suffix:
        has_system = any(
            (m.get("role") if isinstance(m, dict) else getattr(m, "role", None))
            == "system"
            for m in messages
        )
        # Auto mode offers tools without overriding client instructions (#5234).
        # The template owns tool placement; our default behavior prompt is only
        # for requests without a system message. Explicit forced choices retain
        # their instruction because the caller requested that constraint.
        if has_system and _inject_suffix == _TOOL_USE_SYSTEM_SUFFIX:
            _inject_suffix = None
        elif has_system:
            for i, m in enumerate(messages):
                role = (
                    m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
                )
                if role == "system":
                    # ``content`` may be a plain ``str`` OR a list of content
                    # blocks (OpenAI structured form, preserved by the MLLM
                    # ``model_dump`` path). ``list + str`` would raise and 500
                    # the request (#1142); normalize the append per-shape.
                    if isinstance(m, dict):
                        messages[i] = {
                            **m,
                            "content": _append_tool_use_suffix(
                                m.get("content"), _inject_suffix
                            ),
                        }
                    else:
                        # Non-dict message (Pydantic model / attr object):
                        # read + write via attribute, not subscript, so the
                        # append is symmetric with the dict branch and can't
                        # itself raise ``TypeError`` (``m`` is ``messages[i]``).
                        m.content = _append_tool_use_suffix(
                            getattr(m, "content", None), _inject_suffix
                        )
                    break
        else:
            system_msg = {"role": "system", "content": _inject_suffix.strip()}
            messages = [system_msg] + list(messages)

    # Auto-pin system prompt prefix cache blocks
    if cfg.pin_system_prompt:
        _maybe_pin_system_prompt(messages)

    response_format = request.response_format

    from ..mongrelkv import (
        enforce_mongrel_kv_thinking_disabled as _enforce_mk_thinking_disabled,
    )
    from ..mongrelkv import has_mongrel_kv_fields as _has_mk_fields

    _mk_active = _has_mk_fields(request)
    if _mk_active:
        # Validate raw client thinking/reasoning intent BEFORE server defaults
        # or prompt-token counting run, and suppress default_reasoning_effort.
        _enforce_mk_thinking_disabled(request)
        if request.chat_template_kwargs is not None and isinstance(
            request.chat_template_kwargs, dict
        ):
            request.chat_template_kwargs = {
                **request.chat_template_kwargs,
                "enable_thinking": False,
            }
        else:
            request.chat_template_kwargs = {"enable_thinking": False}
        request.enable_thinking = False
        request.reasoning_effort = None
        resolved_thinking = False
    else:
        # #448 — translate the OpenAI ``reasoning_effort`` knob into rapid-mlx's
        # native controls. MUST run BEFORE the tool auto-disable below so a
        # ``reasoning_effort="none"`` request registers its enable_thinking
        # preference first (the tool auto-disable then no-ops on it) and a
        # graded value lands its ``reasoning_max_tokens`` cap from one source.
        # #3714: ``serve --default-reasoning-effort`` fills the knob first when
        # the client sent no reasoning signal at all, so a template whose own
        # default is the most expensive level (GLM-5.3 → "Max") does not burn
        # ``max_tokens`` in thinking on "say hello".
        if maybe_apply_default_reasoning_effort(
            request, default_effort=cfg.default_reasoning_effort
        ):
            logger.info(
                "#3714 reasoning_effort defaulted to %s on /v1/chat/completions "
                "(serve --default-reasoning-effort; client sent no reasoning knob)",
                request.reasoning_effort,
            )
        if maybe_apply_reasoning_effort(
            request, chat_template=served_chat_template(engine)
        ):
            logger.info(
                "#448/#3043 reasoning_effort=%s translated on /v1/chat/completions "
                "(template reasoning_effort=%s, reasoning_max_tokens=%s). "
                "Explicit client enable_thinking / chat_template_kwargs."
                "reasoning_effort / reasoning_max_tokens always wins.",
                request.reasoning_effort,
                (request.chat_template_kwargs or {}).get("reasoning_effort"),
                request.reasoning_max_tokens,
            )

        # R12-T1F (0.8.16 operator dogfood) — auto-disable thinking when
        # ``tools`` is non-empty and the client did NOT pin a thinking
        # preference. Same shape as M-2's strict-json_schema auto-disable
        # (PR #877): default-on thinking on Qwen3 / DeepSeek-R1 burns the
        # entire ``max_tokens`` budget inside ``<think>...</think>`` before
        # the model emits a ``<tool_call>`` envelope, so the agent-SDK
        # tight-budget pattern (``max_tokens=50..100``) finishes with
        # ``finish_reason="length"`` and ``tool_calls=None``. The injection
        # is non-destructive (forward-compat keys preserved) and explicit
        # ``True`` / ``False`` from the client is always honored. MUST run
        # BEFORE ``_resolve_enable_thinking`` so the resolved value drives
        # ``max_tokens`` headroom + the engine kwarg below from one source.
        if maybe_auto_disable_thinking_for_tools(request):
            logger.info(
                "R12-T1F auto-disable: /v1/chat/completions request has "
                "tools=%d with no client-set thinking preference — "
                "injecting chat_template_kwargs.enable_thinking=False so "
                "thinking models do not burn the token budget inside "
                "<think> before emitting the tool_call. Set "
                "chat_template_kwargs.enable_thinking=true to opt back in.",
                len(request.tools),
            )

        # R12-T2F-276 (0.8.16 brand-new-user simulation) — auto-disable
        # thinking on a casual chat completion (no tools, no explicit
        # reasoning intent) so a first-time SDK user
        # gets a useful first request without having to learn
        # ``chat_template_kwargs``. Third member of the auto-disable
        # family (after R12-T1F TOOLS-AUTO above and R12-M2 strict-json
        # earlier); the helper short-circuits when an earlier trigger
        # already injected the kwarg OR when the client expressed
        # explicit reasoning intent (top-level / nested
        # ``enable_thinking``, ``reasoning_max_tokens``,
        # ``reasoning_effort``, or the Responses-native ``reasoning``
        # dict). MUST run BEFORE ``_resolve_enable_thinking`` so the
        # resolved value drives ``max_tokens`` headroom + the engine
        # kwarg below from one source. Mirrors the ``rapid-mlx chat``
        # REPL's ``--no-think`` default for thinking-capable models on
        # the OpenAI-SDK surface.
        # response_format controls the answer grammar, not reasoning intent. Apply
        # the same decision to plain and structured answers; explicit thinking
        # preferences still take precedence inside the helper.
        if maybe_auto_disable_thinking_for_casual_chat(request):
            logger.info(
                "R12-T2F auto-disable: /v1/chat/completions casual chat "
                "request to a thinking-capable model (model=%s) with no "
                "client-set thinking preference and no explicit reasoning "
                "intent — injecting chat_template_kwargs."
                "enable_thinking=False so thinking models do not burn the "
                "token budget inside <think> before emitting the answer. "
                "Set chat_template_kwargs.enable_thinking=true (or "
                "reasoning_max_tokens / reasoning_effort) to opt back in.",
                request.model,
            )

        # Resolve enable_thinking once and reuse — drives both the
        # max_tokens default (thinking models need more headroom) and the
        # chat_template kwarg below. (#387)
        resolved_thinking = _resolve_enable_thinking(request)

    if request.continue_final_message:
        _continuation_prompt_context(request, cfg, messages, engine)
    if request.continue_final_message and not _continuation_starts_in_thinking(
        request, cfg
    ):
        import copy

        cfg = copy.copy(cfg)
        # Content continuations must not inherit a new turn's implicit thinking.
        cfg.reasoning_parser = None
        cfg.reasoning_parser_name = None

    # Select the constraint before augmenting messages or counting prompt tokens.
    # The scheduler's grammar processor is the default for every engine: it
    # keeps the prefix cache and lets other requests run at the same time.
    # The model-owning decode loop recomputes the whole prompt on each request
    # and is only the fallback when the processor cannot be built.
    _response_schema = extract_json_schema_for_guided(response_format)
    if getattr(response_format, "type", None) == "json_object":
        # OpenAI's json_object contract is a JSON *object* at the root; a bare
        # array (or scalar) is not a valid reply, and clients reject it.
        _response_schema = {"type": "object"}
    _schema_processor = None
    guided_warning = None
    _schema_reasoning = (
        cfg.reasoning_parser is not None and resolved_thinking is not False
    )
    _legacy_guided = bool(
        _response_schema
        and not request.tools
        and not _schema_reasoning
        and engine.supports_guided_generation
    )
    _fallback_reason = "guided decoding unavailable for this engine/tokenizer/schema"
    if (
        _response_schema
        and not request.tools
        and (engine.is_mllm or _schema_reasoning or _legacy_guided)
    ):
        from ..api.guided import build_json_schema_logits_processor

        _end_id = None
        _can_gate = not _schema_reasoning
        if _schema_reasoning:
            from ..api.guided import resolve_schema_reasoning_end_id

            _end_id = resolve_schema_reasoning_end_id(
                engine.tokenizer, cfg.reasoning_parser
            )
            _can_gate = _end_id is not None
            if not _can_gate:
                _fallback_reason = (
                    "reasoning parser has no supported atomic reasoning-end marker"
                )
        if _can_gate:
            _builder_kwargs = (
                {"reasoning_end_id": _end_id} if _end_id is not None else {}
            )
            _schema_processor = await asyncio.to_thread(
                build_json_schema_logits_processor,
                engine.tokenizer,
                _response_schema,
                **_builder_kwargs,
            )
        if engine.is_mllm or _schema_reasoning or _schema_processor is not None:
            _legacy_guided = False
    # A repair attempt is not constrained, so it keeps the model's own parser.
    _unconstrained_cfg = cfg
    if _schema_processor is not None and not _schema_reasoning:
        cfg = _config_for_json_only_output(cfg)
    if request.tools:
        _fallback_reason = "response_format guided decoding is unavailable with tools"
    if not _legacy_guided and _schema_processor is None:
        json_instruction = build_json_system_prompt(response_format)
        if json_instruction:
            messages = _inject_json_instruction(messages, json_instruction)
            logger.info("prompt augmented for response_format: %s", _fallback_reason)
        if _response_schema and engine.is_mllm:
            from ..api.guided import is_guided_available

            if not is_guided_available() and not request.tools:
                _fallback_reason = "llguidance backend is unavailable"
            guided_warning = (
                f"MLLM schema decoding is unconstrained: {_fallback_reason}. "
                "Strict final-text validation remains active when enabled. "
                "Check rapid-mlx[guided], the schema and the reasoning marker; "
                "for text-only requests, --no-mllm selects the text engine."
            )
            logger.warning(guided_warning)

    # Prepare kwargs
    chat_kwargs: dict[str, Any] = {
        "max_tokens": _resolve_max_tokens(request.max_tokens, resolved_thinking),
        "temperature": _resolve_temperature(request.temperature),
        "top_p": _resolve_top_p(request.top_p),
        "stop": request.stop,
    }

    # Extended sampling params — resolve through the request → CLI →
    # alias → generation_config cascade. Only forwards values the
    # cascade actually produced.
    chat_kwargs.update(build_extended_sampling_kwargs(request))
    chat_kwargs.update(dry_sampling_kwargs(engine, request))
    chat_kwargs.update(reasoning_stop_scope_kwargs(engine, request))

    # Add multimodal content
    if has_media:
        chat_kwargs["images"] = images if images else None
        chat_kwargs["videos"] = videos if videos else None
        if request.video_fps:
            chat_kwargs["video_fps"] = request.video_fps
        if request.video_max_frames:
            chat_kwargs["video_max_frames"] = request.video_max_frames

    # Add tools if provided
    if request.tools:
        chat_kwargs["tools"] = convert_tools_for_template(request.tools)

    # Grammar-constrained tool calling (#558, DEFAULT-ON as of PR-5). When the
    # request carries ``tools``, a family parser that declares a
    # ``structure_info``, and a constrainable ``tool_choice`` — ``"required"`` /
    # a named function / ``"auto"`` (incl. unset, auto by default) — build a
    # per-request ``GrammarLogitsProcessor`` that structurally constrains a
    # completed tool call to name a real tool and satisfy its JSON schema in the
    # family wire format. DEFAULT-ON via env ``RAPID_MLX_CONSTRAIN_TOOLS`` — an
    # operator opts OUT with 0/off/false. PR-3b hardens the path with
    # client-schema size/depth/count DoS caps + a bounded compile pool with
    # admission control.
    #
    # AUTO-PATH SEMANTICS (#558 PR-5): ``tool_choice="auto"`` is now CONSTRAINED
    # by an optional-call grammar — free text/reasoning prefix OR a structurally
    # correct tool_call — so the model may choose to emit plain text and call NO
    # tool. Auto NEVER forces a call (that is ``required``). ``"none"`` still
    # sees no tools. Falls back to today's free-form-then-parse when the operator
    # opts out, the parser opts out (returns None), or llguidance/tokenizer is
    # unavailable. #561: an oversized schema on the ACTIVE path is a hard HTTP
    # 400 (enforced just below) — the free-form fallback for oversized schemas
    # survives only on the explicit opt-OUT path.
    #
    # Built BEFORE the forced-prefix block below because the two are mutually
    # exclusive: when the grammar is active it already forces + fully
    # constrains the call from token 0, whereas the forced ASSISTANT PREFIX
    # injects the wire-envelope opener into the PROMPT. Combining them is a
    # bug (codex #558-PR3): the grammar processor baselines the injected
    # prefix away as "prompt", so the matcher starts at grammar position 0
    # while generation has already emitted the opener — bypassing
    # argument-schema enforcement or producing a duplicate opener. So we skip
    # the forced prefix entirely whenever the grammar is active.
    #
    # Grammar-constrained tool calling (#558 PR-3): admission-gated, off-loop
    # build. All the DoS-hardening (eligibility + schema-size/depth/count caps +
    # bounded compile pool with in-flight admission + cancel-safe slot release)
    # lives in ``_offload_tool_grammar_build`` so the admission gate is directly
    # testable (codex #558-PR3). Returns ``None`` (free-form fallback) whenever
    # the request is ineligible, admission is at capacity, or the build fails.
    #
    # #561: reject an oversized/over-deep/over-count schema with HTTP 400 BEFORE
    # the offload when the constraint is active (default-on), unless a separately
    # capped exact probe proves auto grammar will be declined for a mismatched
    # native wire. The oversized exemption probe runs in the admission-gated
    # executor. This must precede ``_offload_tool_grammar_build`` — that offload
    # treats an oversized schema as ineligible and returns ``None``.
    await _enforce_tool_grammar_bounds_or_400_async(cfg, request, engine)
    # LINE① (#558): decide reasoning-gated forced-grammar eligibility. Engage only
    # when a thinking budget is set AND the template PREFILLS an unclosed
    # ``<think>`` (seed state "open") — the exact condition under which the coupled
    # budget installs a SEEDED force-close, so the runtime token-id gate is
    # guaranteed to open. ``_line1_should_probe_seed`` is the pure front-line gate
    # (forced choice + thinking + set budget + max_tokens room + tools); it excludes
    # ``auto``/``none`` so the probe never runs for them. r3 #5 (DoS): the seed-state
    # render now runs INSIDE the admission-gated build slot (``_line1_probe_seed`` is
    # called from ``_maybe_build_tool_grammar_processor``), bounded by the same
    # compile-admission cap — NOT on the shared default executor before admission,
    # where a request flood could queue unbounded render work. When the gate engages
    # the build stashes the rendered prefix on the processor (``_line1_seed_prefix``)
    # and the coupled budget reuses it below (no second render).
    _glp = await _offload_tool_grammar_build(
        engine, cfg, request, messages, resolved_thinking
    )
    # LINE① (#558) Option B — COUPLE the generation-time thinking budget to the
    # gated grammar. ``reasoning_gate_id is not None`` means the grammar's mask is
    # held OFF until ``</think>`` (runtime token-id gate), so a budget that
    # force-closes ``</think>`` inside the think span cannot corrupt a tool call
    # (the constrained region starts strictly AFTER the boundary). This is the
    # structural coupling SGLang enforces and the reason vLLM applies the budget to
    # structured requests without a tool opt-out. ``_build_reasoning_budget_
    # processor`` is passed ``allow_tools`` EXACTLY here (every other tool request
    # keeps the opt-out, protecting the ungated auto/parser path — vLLM #44676).
    _line1_gate_engaged = _glp is not None and _glp.reasoning_gate_id is not None
    # Reuse the render the (gated) build already did for the coupled budget below.
    _line1_prefix = (
        getattr(_glp, "_line1_seed_prefix", _LINE1_SEED_UNSET)
        if _line1_gate_engaged
        else _LINE1_SEED_UNSET
    )
    # DELIBERATE AVAILABILITY POLICY (codex #558-PR5 override, NOT fail-closed):
    # a ``None`` here degrades this request to the pre-#558 free-form
    # tool-parsing path. That degrade is reserved for exactly two families of
    # cause — (1) the operator/family OPTED OUT or the request is ineligible
    # (``RAPID_MLX_CONSTRAIN_TOOLS=0`` / no tools / unsupported family / bounds
    # already 400'd above), and (2) an INTERNAL transient — the bounded
    # compile-admission pool is saturated, or the grammar/tokenizer build failed.
    # We do NOT fail closed on (2): free-form is the same behavior as the base
    # engine (no NEW under-load failure mode, users keep a smooth experience),
    # whereas rejecting the request would introduce one. The trade-off: on the
    # NORMAL path the guarantee is 100% constrained, but under compile-pool
    # saturation or an internal build failure it is BEST-EFFORT — it degrades to
    # free-form (identical to opt-out), and every such degrade is LOGGED
    # (WARNING for admission-full in ``_offload_tool_grammar_build``; ERROR for a
    # grammar/matcher compile failure in ``_maybe_build_tool_grammar_processor``)
    # so the degrade is observable, not a silent guarantee hole.
    if _glp is not None:
        chat_kwargs["grammar_logits_processor"] = _glp

    # OpenAI ``tool_choice`` forced-function — assistant-turn prefix
    # injection. The chat-template renderer (and the engine's
    # ``chat()``/``stream_chat()``) accept ``forced_assistant_prefix``;
    # when set, the rendered prompt is suffixed with the parser's wire-
    # envelope opener and the model continues from inside the tool
    # call. The text parser then recovers the call in the normal flow.
    # No per-model regex, no per-alias config — the prefix is derived
    # solely from ``cfg.tool_call_parser`` and the requested function
    # name. See ``_forced_tool_call_prefix`` for the parser-shape
    # taxonomy. SKIPPED when a grammar processor is active (see above) —
    # the grammar is the stronger, self-sufficient lever.
    _forced_prefix = None
    if _glp is None:
        _forced_prefix = (
            None
            if request.continue_final_message
            else _compute_forced_tool_prefix(cfg, request, engine)
        )
    if _forced_prefix:
        chat_kwargs["forced_assistant_prefix"] = _forced_prefix

    # PFlash routing (#287): structured-output prompts are
    # prompt-integrity-sensitive — lossy compression would corrupt the
    # JSON schema context, and there is no user-facing opt-out for
    # structured output, so they stay hard-protected here.
    #
    # Tools used to be lumped in with structured output but have a
    # separate user-facing knob — ``PFlashConfig.skip_when_tools``
    # (default skip; CLI ``--pflash-include-tools`` inverts it). The
    # gate flows through ``has_tools`` instead. Force-setting
    # ``requires_prompt_integrity=True`` for tools here short-circuits
    # the ``skip_when_tools`` branch and made the documented CLI
    # opt-in dead (codex r6 BLOCKING).
    if response_format:
        chat_kwargs["requires_prompt_integrity"] = True

    if resolved_thinking is not None:
        chat_kwargs["enable_thinking"] = resolved_thinking

    # Thread client-supplied ``chat_template_kwargs`` through to the engine
    # so model-specific template variables (e.g. Qwen3.8 ``reasoning_effort``)
    # reach ``apply_chat_template`` (#2474). ``enable_thinking`` is already
    # resolved above; the engine-side merge never overwrites server-resolved
    # keys.
    prompt_options = {}
    if not request.add_generation_prompt or request.continue_final_message:
        prompt_options = {
            "add_generation_prompt": request.add_generation_prompt,
            "continue_final_message": request.continue_final_message,
        }
        chat_kwargs.update(prompt_options)

    ctk = getattr(request, "chat_template_kwargs", None)
    if isinstance(ctk, dict) and ctk:
        chat_kwargs["chat_template_kwargs"] = ctk

    # Context-length pre-check (DoS defense + UX, rapid-desktop#273 / #463).
    # See ``service/helpers.py::enforce_context_length_for_messages`` for
    # the rationale (8 MiB body still holds ~2M tokens → context window
    # blown → ~60–90 s of wasted prefill before client gives up). Same
    # gate runs in routes/completions, routes/anthropic, routes/responses.
    #
    # rapid-mlx#280 (codex MED on PR #893 review): thread the resolved
    # ``enable_thinking`` so the prompt-token estimate matches what the
    # engine actually generates. The R12-T1F / R12-T2F auto-disable
    # above mutates ``request.chat_template_kwargs`` BEFORE this gate
    # runs, so the gate must consult the resolved value — otherwise it
    # renders with the template default (typically ``True`` on Qwen3 /
    # DeepSeek-R1), over-estimates the prompt by the
    # ``<|im_start|>think...`` scaffolding, and can reject requests
    # that actually fit.
    # Capture the prompt-token count the context guard already paid for
    # (build_prompt + tokenize) so LINE①'s hard window check below reuses it
    # rather than re-rendering (#558 codex r4 #1).
    request_prompt_tokens = RequestPromptTokens()
    chat_kwargs["_prompt_tokens"] = request_prompt_tokens
    _line1_prompt_tokens = await asyncio.to_thread(
        run_prompt_work,
        engine,
        enforce_context_length_for_messages,
        engine,
        messages,
        request_prompt_tokens=request_prompt_tokens,
        tools=request.tools,
        max_tokens=chat_kwargs.get("max_tokens"),
        enable_thinking=resolved_thinking,
        chat_template_kwargs=chat_kwargs.get("chat_template_kwargs"),
        **prompt_options,
        telemetry_model=served_telemetry_id,
        caller_agent=_caller_agent,
        caller_client=_caller_client,
    )
    if _line1_prompt_tokens is not None and chat_kwargs.get("max_tokens") is not None:
        _clamped_max_tokens = enforce_context_length(
            engine,
            _line1_prompt_tokens,
            max_tokens=chat_kwargs["max_tokens"],
            telemetry_model=served_telemetry_id,
            caller_agent=_caller_agent,
            caller_client=_caller_client,
        )
        if _clamped_max_tokens is not None:
            chat_kwargs["max_tokens"] = _clamped_max_tokens

    # LINE① (#558, codex r4 #1) — HARD context-window allowance check. With
    # ``max_tokens=None`` the guard above only proved ``prompt_tokens <= window``
    # (it reserves ZERO completion room), so a near-ceiling prompt could leave no
    # room for the coupled budget's ``</think>`` close + a minimal call. Now that
    # the prompt is counted, PROVE the room; if the window cannot fit it, disengage
    # the gate to the forced-prefix fallback (strictly non-regressive) — the same
    # reconcile the coupled-budget-unavailable branch performs below. Done BEFORE
    # the budget build so it sees the updated ``allow_tools`` and never installs a
    # budget it would immediately discard.
    if _line1_gate_engaged and not _line1_context_room_ok(
        engine, _line1_prompt_tokens, request
    ):
        logger.warning(
            "line①: a %s-token prompt + %s-token thinking budget leaves no provable "
            "room in the context window for a minimal constrained call; discarding "
            "the gated grammar and restoring the forced-prefix fallback",
            _line1_prompt_tokens,
            getattr(request, "reasoning_max_tokens", None),
        )
        chat_kwargs.pop("grammar_logits_processor", None)
        _glp = None
        _line1_gate_engaged = False
        _line1_prefix = _LINE1_SEED_UNSET
        _restored_prefix = _compute_forced_tool_prefix(cfg, request, engine)
        if _restored_prefix:
            chat_kwargs["forced_assistant_prefix"] = _restored_prefix

    # Generation-time thinking-token budget — built HERE, only once the request
    # is committed to generation. See ``_build_reasoning_budget_processor``.
    # LINE① Option B: when the gated grammar is active, pass ``allow_tools`` so the
    # budget is installed for this tool request (coupled to the gate) and thread
    # the already-rendered generation prefix so no second render runs. The gate
    # holds the tool grammar OFF through the ``<think>`` span, so the budget's
    # force-close of ``</think>`` lands before any tool-call token — safe despite
    # vLLM #44676 (which is the UNGATED auto/parser path this never touches).
    _rblp = (
        None
        if _mk_active
        else _build_reasoning_budget_processor(
            engine,
            request,
            cfg,
            messages,
            resolved_thinking,
            allow_tools=_line1_gate_engaged,
            seed_prefix=(_line1_prefix if _line1_gate_engaged else _LINE1_SEED_UNSET),
        )
    )
    if _rblp is not None:
        chat_kwargs["reasoning_budget_logits_processor"] = _rblp
    elif _line1_gate_engaged:
        # LINE① ATOMICITY (codex r4 #3): the reasoning gate engaged but its coupled
        # generation-time budget did NOT build. Left as-is that is a REGRESSION: the
        # gated grammar (installed above) holds its mask OFF until ``</think>`` and
        # relies on the budget to force that close — with no budget the gate can
        # never open, AND the forced-prefix fallback was suppressed because ``_glp``
        # is non-``None``, so a forced call that never naturally closes ``<think>``
        # is dropped entirely. The gate's engage predicate mirrors the budget's
        # install conditions so this divergence should not happen in practice, but
        # it is not STRUCTURALLY guaranteed — so reconcile safely: discard the gated
        # grammar and RESTORE the forced-prefix path (strictly non-regressive).
        logger.warning(
            "line①: reasoning gate engaged but coupled budget unavailable; "
            "discarding the gated grammar and restoring the forced-prefix fallback"
        )
        chat_kwargs.pop("grammar_logits_processor", None)
        _glp = None
        _line1_gate_engaged = False
        _restored_prefix = _compute_forced_tool_prefix(cfg, request, engine)
        if _restored_prefix:
            chat_kwargs["forced_assistant_prefix"] = _restored_prefix

    # ``tool_choice="required"`` + ``stream=true`` is enforceable IF the
    # engine has SOME path to produce a streaming tool_call:
    #   (a) a text-parser path — ``cfg.tool_call_parser`` set; or
    #   (b) a channel-routed path — harmony (gpt-oss) / Gemma 4 emit
    #       structured tool_calls via the OutputRouter's tool channel
    #       without needing a text parser.
    # The request can satisfy the contract iff EITHER path is available.
    # When neither is available we have NO mechanism at all, so reject
    # upfront with a clear error.
    #
    # Round-7 codex BLOCKING surfaced the silent text-only finish_reason
    # case; later review narrowed the guard to the truly-unenforceable case
    # (no parser), then widened "enforceable" to include channel-routed
    # capability so harmony/gemma4 streaming requests aren't blocked.
    # Engine-level veto — even with ``--tool-call-parser`` set, an
    # engine that has explicitly opted out of tool-call surfaces
    # (``supports_tool_calls=False``) cannot emit structured tool
    # calls because its generator never produces them in the first
    # place. The text parser would only match against the engine's
    # actual ``channel="content"`` output, which has no tool call
    # markers, so streaming would finish with plain text and the
    # contract would silently break. Reject upfront with the same
    # 422 the parser-less path uses (codex round 10 [P2] on PR #551).
    # Use the same falsey predicate (``not getattr(...)``) as
    # ``_engine_supports_channel_routed_tool_calls`` so the two
    # checks treat None / 0 / False uniformly as "engine has opted
    # out" — pr_validate codex r12 NIT. Default True (existing
    # engines) preserves prior behaviour for everything that hasn't
    # opted out.
    _engine_opts_out_of_tools = not getattr(engine, "supports_tool_calls", True)
    # Engine-level veto applies REGARDLESS of stream / non-stream
    # AND for every forced tool-choice shape (codex pr_validate r8
    # NIT #2). The OpenAI ``tool_choice`` API has two forced
    # variants beyond ``"required"``:
    #   - the named-function form ``{"type":"function",
    #     "function":{"name":"foo"}}`` — caller demands a specific
    #     tool gets called
    #   - and the deprecated ``"function"`` literal string (some
    #     legacy SDKs still send it)
    # All three are contracts an opted-out engine cannot satisfy
    # because the generator never produces structured tool_calls.
    # Pre-pr_validate r6, this check was nested inside the
    # ``request.stream`` branch below, so a non-streaming forced
    # request still ran a full diffusion generation before failing
    # in the post-parse gate at line ~1101. That is wasted GPU +
    # ambiguous client UX. Reject upfront for opted-out engines no
    # matter the stream flag (codex pr_validate r6 BLOCKING #1 +
    # r8 NIT #2 on PR #551).
    _forced_tool_choice = (
        tc == "required"
        # Legacy literal — some pre-2024 OpenAI SDKs sent the bare
        # string ``"function"`` to mean "force any function call"
        # before the dict form was added. Codex pr_validate r9 NIT
        # #1 flagged the original predicate omitted this shape so
        # opted-out engines would still run a full generation
        # before failing.
        or tc == "function"
        or (isinstance(tc, dict) and tc.get("type") == "function")
    )
    if _forced_tool_choice and request.tools and _engine_opts_out_of_tools:
        raise HTTPException(
            status_code=422,
            detail=(
                "tool_choice forces a tool call, but the active engine "
                "has explicitly opted out of tool-call surfaces "
                "(supports_tool_calls=False). The generator never emits "
                "structured tool_calls, so any forced choice — "
                '``"required"`` or a named ``{"type":"function","function":'
                '{"name":...}}`` — is unenforceable. Drop tool_choice (or '
                'set it to ``"auto"``/``"none"``), retry against an engine '
                "that supports tool calls, or remove the ``tools`` array "
                "from the request."
            ),
        )
    if (
        request.stream
        and tc == "required"
        and request.tools
        and not cfg.tool_call_parser
        and not _engine_supports_channel_routed_tool_calls(engine)
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                'tool_choice="required" with stream=true requires either a '
                "streaming tool-call parser (--tool-call-parser) or a "
                "channel-routed model (harmony / Gemma 4) so the server has "
                "a path to emit structured tool_calls. Neither is available "
                "for this request — the OpenAI 'tool_call guaranteed' "
                "contract cannot be met. Either set --tool-call-parser=hermes "
                "(or your model's parser), retry with stream=false "
                "(non-stream path 422s text-only output), or pin a specific "
                'function via tool_choice={"type":"function",'
                '"function":{"name":...}}.'
            ),
        )

    # ── Opt-in prompt-deterministic response cache — LOOKUP ──────────
    #
    # Short-circuit a completely repeated DETERMINISTIC request with the
    # previously-computed completion: zero admission, zero engine work,
    # zero GPU decode. Placed BEFORE the admission gate because a cache hit
    # must not consume a GPU slot. Disabled by default
    # (``--response-cache-entries 0``) → this whole block is skipped and
    # the request path is byte-for-byte unchanged.
    #
    # Correctness contract (see rapid_mlx/response_cache.py): this RETURNS
    # A STORED VALID COMPLETION — it never recomputes. At temperature==0
    # a fresh recompute may differ by an epsilon (batched MLX SDPA
    # numerics diverge q_len==1 vs >=2 under quant weights), but that is
    # irrelevant: the cache serves a valid prior response, exactly like
    # OpenAI prompt caching. We deliberately DO NOT cache streaming,
    # multimodal, or non-greedy (sampled) requests — each is skipped as a
    # plain miss (correct); only an exact deterministic match is served.
    _response_cache = None
    _response_cache_key: str | None = None
    # Epoch captured ONCE at request start and threaded into BOTH the
    # lookup and the later store. Model load is boot-only today, so the
    # epoch does not advance under live traffic; the capture-and-thread
    # pattern is defense-in-depth for a hypothetical future reload path,
    # where a request that began under the previous model would keep the
    # old epoch, so its lookup can't consume a new-model entry and its
    # store is dropped (no cross-model poisoning). See ResponseCache epoch
    # versioning.
    _response_cache_epoch = 0
    _cacheable = (
        not request.stream
        and request.local_search is None
        and not _mk_active
        and not has_media
        and not engine.is_mllm
        and is_deterministic(chat_kwargs)
    )
    if _cacheable:
        _response_cache = get_response_cache()
        if _response_cache.enabled:
            # The engine bound to this request does not change mid-request:
            # model load is boot-only (see load_model in server.py), so
            # capturing the cache epoch here is consistent with the engine
            # that will actually generate. The epoch gate on get/put remains
            # in place as protection for a hypothetical future concurrent
            # reload.
            _response_cache_epoch = _response_cache.current_epoch()
            # Key on the exact canonical chat request the engine consumes —
            # the messages plus the resolved ``chat_kwargs`` — NOT a second
            # independent render. The engine renders the prompt internally
            # from ``messages`` via ``_apply_chat_template`` at generation
            # time, using ``tools`` / ``enable_thinking`` /
            # ``forced_assistant_prefix`` — all of which already live in
            # ``chat_kwargs`` (the exact dict passed to generation). This
            # relies on chat templates being deterministic pure functions of
            # that request — no wall-clock, RNG, or external state — which
            # holds for every model this server runs, so the canonical
            # request is a collision-free proxy for the rendered prompt.
            # Calling ``build_prompt`` here to build the key would render a
            # SECOND time; a state-dependent template could then make that
            # render diverge from the engine's own, storing a completion
            # under a key the engine never generated from. Keying on the
            # canonical request instead means no second, driftable render is
            # performed.
            #
            # ``extra`` carries output-shape-affecting request fields that
            # are NOT in chat_kwargs but change the response body (JSON
            # coercion / logprobs field). A change in any yields a different
            # key → miss → correct recompute.
            _rf = request.response_format
            _computed_key = make_cache_key(
                model=_resolve_model_name(request.model),
                prompt=messages,
                # ``_prompt_tokens`` is a request-local tokenization memo; it
                # never changes the output, and keying on it would make every
                # request UNCACHEABLE.
                sampling_kwargs={
                    key: value
                    for key, value in chat_kwargs.items()
                    if key != "_prompt_tokens"
                },
                extra={
                    "response_format": (
                        _rf.model_dump() if hasattr(_rf, "model_dump") else _rf
                    ),
                    "logprobs": bool(getattr(request, "logprobs", None)),
                    "top_logprobs": getattr(request, "top_logprobs", None),
                },
            )
            # UNCACHEABLE (a key component can't be stably canonicalized,
            # e.g. a non-serializable object in messages): bypass BOTH
            # lookup and store — leaving ``_response_cache_key`` None means
            # the store guard at the end of the request is a no-op. No
            # ``.get()`` call means no spurious miss is ticked and no
            # unstable key is ever hashed. The request runs the normal
            # generation path, byte-for-byte identical to the cache-disabled
            # path.
            if _computed_key is not UNCACHEABLE:
                _response_cache_key = _computed_key
                _cached = _response_cache.get(
                    _response_cache_key, _response_cache_epoch
                )
                if _cached is not None:
                    # HIT — rebuild a fresh Response from the stored
                    # ChatCompletionResponse with a new id/created
                    # (each hit is a distinct response object, matching
                    # OpenAI's cached-prompt behaviour). Headers are
                    # request-derived + cheap, so recompute them rather
                    # than caching request-specific state.
                    fresh = _cached.model_copy(
                        update={
                            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                            "created": int(time.time()),
                            # The cached body came from an earlier engine
                            # execution. Request-scoped MTP counters describe
                            # work performed by THIS request, so a cache hit
                            # must not replay the original verify histogram.
                            "metrics": None,
                        }
                    )
                    _hit_headers = enable_thinking_warning_header(
                        request,
                        getattr(_unconstrained_cfg, "reasoning_parser_name", None),
                    )
                    return Response(
                        content=fresh.model_dump_json(exclude_none=True),
                        media_type="application/json",
                        headers=_hit_headers or None,
                    )

    # Admission gate: reserve a slot before kicking the engine. It runs
    # after cheap validation so a malformed request cannot pin a slot until
    # restart (codex R3). The wrapper's ``finally`` uses
    # ``_admission_acquired`` to decide whether to release.
    _check_admission_or_503(engine)
    _admission_acquired[0] = True

    # Detect guided generation BEFORE the stream/non-stream split so the
    # streaming branch can also route json_schema requests through the
    # constrained path. Pre-fix, only the non-stream branch consulted
    # ``supports_guided_generation`` and stream=true silently bypassed
    # ``GuidedGenerator`` — the model would emit unconstrained tokens
    # (e.g. a ```json ... ``` markdown fence) even with a json_schema
    # response_format set. Surfaced by Gap #2 of the v0.6.60 onboarding
    # sweep; mirrors the constraint-then-emit pattern from upstream
    # waybarrios#548.
    use_guided = False
    json_schema = None
    # R12-4: when strict=true is set but the engine cannot guide (no
    # ``[guided]`` extra), we now run the engine UNCONSTRAINED and
    # validate the output against the schema after generation. If
    # validation fails AND the disable flag is unset, the route
    # performs ONE repair retry with a system-prompt-injected hint
    # naming the failing path. If that still fails, the route
    # returns 422 with a structured envelope. This replaces the
    # legacy ``guided_extra_required`` 400 — see the R12-4 PR body
    # for the design rationale (post-generate validation gives us
    # spec-compliant behavior without the multi-week effort of
    # plumbing native constrained decoding into the MLX engine).
    use_strict_postgen_validation = False
    # H-06: strict mode means the OpenAI contract REQUIRES the model
    # output to validate against the schema. Pre-fix, ``strict=true``
    # was suggestion-only — the route dropped the flag at
    # ``build_json_system_prompt`` time and let the engine emit
    # whatever the model produced. Distinguish the two modes here so
    # the rest of the function can react.
    strict_mode = is_strict_json_schema(response_format)
    # R12-4: respect the ``RAPID_MLX_STRICT_JSON_SCHEMA=off`` escape
    # hatch — operators who depended on the pre-R12-4 silent-200
    # behavior keep the legacy code path. The flag is intentionally
    # checked ONCE per request (not at import time) so an operator
    # can toggle it on a running process via ``os.environ`` (the
    # rapid-mlx desktop client relies on this).
    strict_enforcement_active = strict_mode and strict_enforcement_enabled()

    # Codex r3 BLOCKING #2 + defense-in-depth: ``strict=true`` with
    # tools set (the route's existing ``if response_format and not
    # request.tools`` gate below skips the guided dispatch when
    # tools are present) used to fall through silently — strict
    # mode would never trigger the gate and the model would emit
    # unconstrained tokens. Compute the schema BEFORE the tools
    # gate so the strict-malformed and strict+tools cases both
    # fail closed (400) instead of failing open (silent 200).
    # ``_validate_response_format`` already rejects ``schema={}``
    # at body-parse time but this is the defense-in-depth gate
    # that closes any future bypass (e.g. a refactor that moves
    # the validate-response_format call after this point).
    if strict_mode:
        _strict_schema_check = extract_json_schema_for_guided(response_format)
        if not _strict_schema_check:
            incr_strict_request()
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            "response_format.json_schema.strict=true "
                            "requires a non-empty "
                            "response_format.json_schema.schema. The "
                            "request set strict=true but the schema "
                            "field is missing or empty — the strict "
                            "contract cannot be enforced without one."
                        ),
                        "type": "invalid_request_error",
                        "code": "strict_schema_required",
                        "param": "response_format.json_schema.schema",
                    }
                },
            )
        # Codex r4 NIT #5: validate the user-supplied schema BEFORE
        # generation so an invalid JSON Schema (e.g. ``type:"objct"``
        # typo) surfaces as a 400 ``invalid_strict_schema`` —
        # pointing at the client's malformed input — instead of
        # falling into the post-decode validator and surfacing as
        # a 502 ``strict_schema_violation`` (server-side breach
        # shape). The check covers both the strict route and the
        # /v1/responses entry below via the same helper.
        _schema_ok, _schema_err = check_schema_validity(_strict_schema_check)
        if not _schema_ok:
            incr_strict_request()
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            "response_format.json_schema.schema is not "
                            f"a valid JSON Schema document: {_schema_err}. "
                            "Fix the schema and retry."
                        ),
                        "type": "invalid_request_error",
                        "code": "invalid_strict_schema",
                        "param": "response_format.json_schema.schema",
                    }
                },
            )
        if request.tools:
            # Deliberate local-engine policy: tools own the first decode so a
            # tool-call turn stays byte-for-byte identical to ordinary tool
            # calling.  Final-text turns are buffered and schema-validated;
            # only an invalid final answer pays for one tools-disabled,
            # grammar-constrained repair pass.
            json_schema = _strict_schema_check
            use_strict_postgen_validation = strict_enforcement_active
            incr_strict_request()

    if response_format and not request.tools:
        json_schema = _response_schema
        if json_schema:
            # Scheduler constraints preserve the normal streaming and reasoning
            # postprocessing paths, on both text and multimodal engines.
            if _schema_processor is not None:
                chat_kwargs["grammar_logits_processor"] = _schema_processor
                # A budget may safely force the boundary only when the grammar
                # waits for it. With thinking disabled the grammar owns token zero.
                if not _schema_reasoning:
                    chat_kwargs.pop("reasoning_budget_logits_processor", None)
            use_guided = _legacy_guided
            if strict_mode:
                # Tick the strict-request counter BEFORE any branching
                # so operators see uniform traffic shape across the
                # guided / postgen-validation / disabled arms.
                incr_strict_request()
                if _schema_processor is not None and strict_enforcement_active:
                    # The request-local matcher intentionally fails open if a
                    # committed token desynchronizes it. Strict mode therefore
                    # keeps the existing post-generation validator as a second
                    # line of enforcement; a fail-open can preserve liveness,
                    # but it cannot turn invalid JSON into a successful strict
                    # response.
                    use_strict_postgen_validation = True
                    logger.info(
                        "Strict json_schema mode — engaging "
                        "request-local constrained decoding plus post-generate "
                        "validation."
                    )
                elif not use_guided and _schema_processor is None:
                    # R12-4: pre-R12-4 this branch raised 400
                    # ``guided_extra_required``. That broke
                    # pydantic-ai end-to-end (Astrid r3) — every
                    # retry hit the same deterministic empty-args
                    # synthetic ``final_result`` tool_call and the
                    # client exhausted ``max_retries`` against a
                    # server-side blocker the SDK could not
                    # circumvent. The new path runs the engine
                    # UNCONSTRAINED, validates the output against
                    # the schema after generation, attempts a single
                    # repair retry on validation failure, and
                    # surfaces 422 only if BOTH attempts fail. The
                    # disable flag
                    # ``RAPID_MLX_STRICT_JSON_SCHEMA=off`` (checked
                    # at request time) restores the legacy
                    # silent-pass-through behavior for operators
                    # who need the escape hatch.
                    if strict_enforcement_active:
                        use_strict_postgen_validation = True
                        logger.info(
                            "Strict json_schema mode active without "
                            "request-compatible guided decoding — engaging R12-4 "
                            "post-generate validation + single "
                            "repair retry path."
                        )
                    else:
                        logger.warning(
                            "Strict json_schema mode requested but "
                            "RAPID_MLX_STRICT_JSON_SCHEMA=off — "
                            "falling through to prompt-injection "
                            "only (legacy silent-pass-through). "
                            "Unset the env var to restore "
                            "enforcement."
                        )
                else:
                    logger.info(
                        "Using guided generation for JSON schema "
                        "enforcement (strict=true)"
                    )
            elif use_guided or _schema_processor is not None:
                logger.info("Using guided generation for JSON schema enforcement")
            else:
                from rapid_mlx.connect import package_install_command

                # Surface the silent-degradation case: client asked for
                # json_schema response_format but the engine can't
                # enforce it (most commonly: the user installed
                # `rapid-mlx` without the `[guided]` extra). When
                # ``strict=false`` the OpenAI contract is suggestion-only
                # so we fall through to prompt-injection (existing
                # behavior). When ``strict=true`` see the R12-4 branch
                # above.
                logger.warning(
                    "json_schema response_format requested but guided "
                    "generation is unavailable for this request (%s; engine="
                    "%s). Falling back "
                    "to unconstrained decoding — schema will NOT be "
                    "enforced. Install with `%s` to enable llguidance-backed "
                    "schema enforcement.",
                    _fallback_reason,
                    type(engine).__name__,
                    package_install_command("rapid-mlx[guided]"),
                )

    _buffer_strict_tool_stream = bool(request.stream and strict_mode and request.tools)
    if _mk_active:
        from ..mongrelkv import prepare_route_mongrel_kv_kwargs

        if use_guided and json_schema:
            raise HTTPException(
                status_code=400,
                detail=(
                    "MongrelKV injection cannot be combined with legacy guided "
                    "generation (generate_with_schema); use scheduler grammar "
                    "decoding or omit response_format"
                ),
            )
        _mk_prompt_tokens: int | None = None
        if not engine.is_mllm and hasattr(engine, "tokenizer") and hasattr(engine, "build_prompt"):
            try:
                _mk_rendered = _build_prompt_with_thinking_compat(
                    engine.build_prompt,
                    messages,
                    tools=chat_kwargs.get("tools"),
                    enable_thinking=chat_kwargs.get("enable_thinking"),
                    chat_template_kwargs=chat_kwargs.get("chat_template_kwargs"),
                    **prompt_options,
                )
                if isinstance(_mk_rendered, list):
                    _mk_prompt_tokens = len(_mk_rendered)
                elif isinstance(_mk_rendered, str):
                    _mk_prompt_tokens = len(engine.tokenizer.encode(_mk_rendered))
            except Exception:
                _mk_prompt_tokens = None
        chat_kwargs.update(
            prepare_route_mongrel_kv_kwargs(
                request,
                engine,
                cfg=get_config(),
                model_key=served_telemetry_id or request.model,
                messages=messages,
                raw_messages=request.messages,
                num_prompt_tokens=_mk_prompt_tokens,
                enable_thinking=chat_kwargs.get("enable_thinking"),
                chat_template_kwargs=chat_kwargs.get("chat_template_kwargs"),
                has_media=bool(has_media),
                for_chat=True,
            )
        )
        chat_kwargs.pop("reasoning_budget_logits_processor", None)
        _mk_prepared = chat_kwargs.get("mongrel_kv")
        if _mk_prepared is not None:
            from ..mongrelkv import prepared_mongrel_kv_injected_tokens

            _mk_injected = prepared_mongrel_kv_injected_tokens(_mk_prepared)
            _mk_base_tokens = (
                _mk_prompt_tokens
                if _mk_prompt_tokens is not None
                else _line1_prompt_tokens
            )
            if _mk_injected > 0 and _mk_base_tokens is not None:
                _mk_clamped = enforce_context_length(
                    engine,
                    _mk_base_tokens + _mk_injected,
                    max_tokens=chat_kwargs.get("max_tokens"),
                    telemetry_model=served_telemetry_id,
                    caller_agent=_caller_agent,
                    caller_client=_caller_client,
                )
                if _mk_clamped is not None:
                    chat_kwargs["max_tokens"] = _mk_clamped
    if request.stream and not _buffer_strict_tool_stream:
        # Validate chat template eagerly so template errors return 400
        if not engine.is_mllm:
            try:
                _build_prompt_with_thinking_compat(
                    engine.build_prompt,
                    messages,
                    tools=chat_kwargs.get("tools"),
                    enable_thinking=chat_kwargs.get("enable_thinking"),
                    chat_template_kwargs=chat_kwargs.get("chat_template_kwargs"),
                    **prompt_options,
                )
            except Exception as e:
                if is_chat_template_error(e):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Chat template error: {e}",
                    )
                raise
        # L-05: surface silent ``enable_thinking`` drop on non-Qwen
        # parsers via response headers. Merging here lets the SSE
        # ``Cache-Control`` / ``Connection`` headers stay intact.
        _thinking_warning = enable_thinking_warning_header(
            request, getattr(_unconstrained_cfg, "reasoning_parser_name", None)
        )
        if guided_warning:
            _thinking_warning["X-RapidMLX-Warning"] = "; ".join(
                filter(
                    None, [_thinking_warning.get("X-RapidMLX-Warning"), guided_warning]
                )
            )
        _sse_headers = (
            {**SSE_RESPONSE_HEADERS, **_thinking_warning}
            if _thinking_warning
            else SSE_RESPONSE_HEADERS
        )
        # C-01: holder list the engine writes the admitted scheduler
        # request id into. ``_disconnect_guard`` reads the SAME list
        # and force-calls ``scheduler.abort_request`` on client
        # disconnect, closing the Astrid r3 hang where the
        # generator-close cascade alone took ~35s to actually free
        # the GPU once the client TCP-RST'd.
        request_id_holder: list[str | None] = [None]
        chat_kwargs["request_id_holder"] = request_id_holder
        # One request identity crosses the public SSE and scheduler surfaces.
        # The cancel endpoint receives only this client-visible id, so a
        # separately generated scheduler UUID would make a live request
        # impossible to address.
        response_id = _new_stream_request_id()
        # Preserve request attribution for the v2 inference emitter. Thread it
        # explicitly so it never leaks into the engine's ``**chat_kwargs``.
        from rapid_mlx.telemetry import inference as _telemetry_inference

        _caller_ua, _caller_client = _telemetry_inference.request_caller_headers(
            raw_request
        )
        if use_guided and json_schema:
            # Constrained streaming: run guided generation buffered, then
            # synthesize an SSE stream from the buffered output. Falls
            # back to the unconstrained streaming helper on guided
            # failure (logged), matching the non-streaming fallback.
            _admitted_stream = await _preflight_stream(
                stream_chat_completion_guided(
                    engine,
                    messages,
                    request,
                    json_schema,
                    response_id=response_id,
                    strict_mode=strict_mode,
                    caller_agent=_caller_ua,
                    caller_client=_caller_client,
                    served_telemetry_id=served_telemetry_id,
                    **chat_kwargs,
                ),
                raw_request,
                engine=engine,
                request_id_holder=request_id_holder,
                timeout=request.timeout,
                client_errors_as_http=engine.is_mllm,
            )
            _commit_state[0] = True
            return _OwnedStreamingResponse(
                _disconnect_guard(
                    _admitted_stream,
                    raw_request,
                    engine=engine,
                    request_id_holder=request_id_holder,
                ),
                media_type="text/event-stream",
                headers=_sse_headers,
            )
        if use_strict_postgen_validation and json_schema:
            # R12-4 streaming variant: the unconstrained stream is
            # emitted as usual; we buffer the content deltas and run
            # post-stream validation. On failure we synthesize an
            # extra terminal chunk carrying
            # ``finish_reason="json_schema_violation"`` plus a
            # non-content event with the 422-shaped error envelope
            # BEFORE ``[DONE]``. The asymmetry vs. non-streaming is
            # intentional and documented — streaming clients receive
            # the content (so they can show partial output) AND the
            # error signal, while non-streaming clients see a clean
            # HTTP 422 with no body. The repair retry is not run on
            # the streaming path because re-prompting after the wire
            # is already open is structurally incompatible with SSE
            # (no second response_id; clients would mis-attribute the
            # retry tokens to the first stream). The strict-request
            # counter has already ticked above when ``strict_mode``
            # was detected — no double-count here.
            _admitted_stream = await _preflight_stream(
                stream_chat_completion_strict_postgen(
                    engine,
                    messages,
                    request,
                    json_schema,
                    response_id=response_id,
                    request_id=response_id,
                    caller_agent=_caller_ua,
                    caller_client=_caller_client,
                    served_telemetry_id=served_telemetry_id,
                    **chat_kwargs,
                ),
                raw_request,
                engine=engine,
                request_id_holder=request_id_holder,
                timeout=request.timeout,
                client_errors_as_http=engine.is_mllm,
            )
            _commit_state[0] = True
            return _OwnedStreamingResponse(
                _disconnect_guard(
                    _admitted_stream,
                    raw_request,
                    engine=engine,
                    request_id_holder=request_id_holder,
                ),
                media_type="text/event-stream",
                headers=_sse_headers,
            )
        # Shared route/guard latch: an engine may translate cancellation into
        # clean iterator exhaustion after the client disconnects.  The route
        # needs to distinguish that from a genuinely malformed stream ending.
        _client_disconnect_state = [False]
        _chat_stream = stream_chat_completion(
            engine,
            messages,
            request,
            response_id=response_id,
            request_id=response_id,
            caller_agent=_caller_ua,
            caller_client=_caller_client,
            served_telemetry_id=served_telemetry_id,
            _client_disconnect_state=_client_disconnect_state,
            **chat_kwargs,
        )
        _admitted_stream = await _preflight_stream(
            _chat_stream,
            raw_request,
            engine=engine,
            request_id_holder=request_id_holder,
            timeout=request.timeout,
            client_errors_as_http=engine.is_mllm,
        )
        _commit_state[0] = True
        return _OwnedStreamingResponse(
            _disconnect_guard(
                _admitted_stream,
                raw_request,
                engine=engine,
                request_id_holder=request_id_holder,
                disconnect_state=_client_disconnect_state,
            ),
            media_type="text/event-stream",
            headers=_sse_headers,
        )

    # Non-streaming response with timing and timeout
    start_time = time.perf_counter()
    timeout = request.timeout or cfg.default_timeout

    # Disable GC during generation to avoid latency spikes
    gc_was_enabled = gc.isenabled()
    if cfg.gc_control and gc_was_enabled:
        gc.disable()

    # Determine if we need per-token logprobs.
    #
    # R15 task #311: OpenAI semantics — ``logprobs=true`` alone returns
    # the sampled-token logprob (``content[].logprob``); ``top_logprobs``
    # only adds the K alternatives field. Pre-fix the gate was
    # ``request.logprobs and request.top_logprobs``, which fell through
    # to the non-logprobs branch when the client sent
    # ``logprobs=true, top_logprobs=None`` and silently dropped the
    # sampled-token logprob the caller asked for. The fix gates on
    # ``logprobs`` alone; ``top_logprobs`` controls the alternatives
    # ceiling and is allowed to be ``None`` / ``0``.
    #
    # ``effective_top_k`` defends ``_extract_token_logprob`` from the
    # ``argpartition(-0)[-0:]``-returns-full-vocab footgun when
    # ``top_logprobs=0`` (or None) — mirrors the /v1/completions
    # ``logprobs=0`` rationale at routes/completions.py L387-399. We
    # extract with ``effective_top_k=1`` to surface the sampled-token
    # logprob, then strip the synthetic single-element alternatives
    # list to ``[]`` below when the caller asked for none.
    want_logprobs = bool(request.logprobs)
    top_k_logprobs = request.top_logprobs or 0
    effective_top_k = max(1, top_k_logprobs)
    token_logprobs_list: list[TokenLogProb] = []

    try:
        if want_logprobs and not use_guided:
            # ``logprobs`` requests need per-token data, so we route through
            # the streaming path even for a non-stream response. The streaming
            # iterator yields per-token outputs; on channel-routed models
            # (harmony/gpt-oss, gemma4) each chunk also carries the channel
            # the router assigned that token. Accumulate text by channel so
            # ``reasoning_text`` and ``text`` reach
            # ``_finalize_content_and_reasoning`` already split — without
            # this, the loop kept only the LAST chunk's text and ``output.
            # reasoning_text`` stayed empty, so the route fell back to the
            # text-regex parser which leaks analysis-channel content into
            # ``content`` on harmony (same shape as #442 but for the logprobs
            # path).
            from dataclasses import replace as _dc_replace

            output = None
            routed_content_parts: list[str] = []
            routed_reasoning_parts: list[str] = []
            saw_channel = False
            async for chunk in engine.stream_chat(messages=messages, **chat_kwargs):
                output = chunk
                token_logprobs_list.extend(
                    _extract_streaming_token_logprobs(
                        chunk, engine.tokenizer, effective_top_k
                    )
                )
                ch = getattr(chunk, "channel", None)
                if ch:
                    saw_channel = True
                    if ch == "reasoning":
                        routed_reasoning_parts.append(chunk.new_text or "")
                    elif ch == "content":
                        routed_content_parts.append(chunk.new_text or "")
                    # ``tool_call`` channel is parsed downstream by
                    # ``_parse_tool_calls_with_parser``; don't fold its body
                    # into either text bucket here.
            if output is None:
                return Response(status_code=499)
            if saw_channel:
                output = _dc_replace(
                    output,
                    text="".join(routed_content_parts),
                    reasoning_text="".join(routed_reasoning_parts),
                )
            # Forced-tool prefix on the logprobs path: the stream
            # yields a synthetic first chunk carrying the prefix
            # bytes for the SSE postprocessor, but THIS internal
            # consumer only retains the last chunk. Fold the prefix
            # into ``output.text`` so the downstream tool parser sees
            # the full ``<tool_call>{"name":...,"arguments":...}``
            # envelope and recovers the model-generated arguments
            # instead of falling through to ``_synthesize_forced_tool_call``'s
            # empty-args default (codex r1 P2 on this PR).
            _forced_prefix_value = chat_kwargs.get("forced_assistant_prefix")
            if (
                _forced_prefix_value
                and output is not None
                and not (output.text or "").startswith(_forced_prefix_value)
            ):
                output = _dc_replace(
                    output,
                    text=_forced_prefix_value + (output.text or ""),
                )
        elif use_guided and json_schema:
            # ``generate_with_schema`` owns a legacy best-effort fallback to
            # ordinary chat. Own fallback here so best-effort requests get a
            # logged prompt instruction only after guided decoding has failed.
            # Strict requests still reject the failure without a retry.
            _guided_kwargs = {
                key: value
                for key, value in chat_kwargs.items()
                if key != "raise_on_failure"
            }
            try:
                output = await _wait_with_disconnect(
                    engine.generate_with_schema(
                        messages=messages,
                        json_schema=json_schema,
                        raise_on_failure=True,
                        **_guided_kwargs,
                    ),
                    raw_request,
                    timeout=timeout,
                )
            except GuidedGenerationCancelledError as exc:
                # Engine-owned cancellation is lifecycle control, never a
                # guided failure eligible for unconstrained fallback.
                if _consume_guided_lifecycle_cancel(engine, exc):
                    # Stable ``model_replacement`` code so a model swap under a
                    # guided chat request reads as "ask again", not the generic
                    # failure card (was a bare-string 503).
                    from ..request import lifecycle_cancel_error_payload

                    _record_nonstream_failure(
                        raw_request, served_telemetry_id, "model_replaced"
                    )
                    raise HTTPException(
                        status_code=503,
                        detail={"error": lifecycle_cancel_error_payload()},
                    ) from exc
                raise asyncio.CancelledError() from exc
            except HTTPException:
                raise
            except (TimeoutError, asyncio.TimeoutError, asyncio.CancelledError):
                # These belong to the outer route's standard
                # timeout / cancellation envelopes — NOT to the
                # strict-contract breach shape. Let them propagate
                # unchanged so the 408 / 499 / 503 mapping kicks in.
                raise
            except Exception as guided_err:
                _guided_context_error = context_overflow_from_guided_limit(
                    engine, guided_err
                )
                if _guided_context_error is not None:
                    raise _guided_context_error from guided_err
                # Codex r6 BLOCKING parity (non-streaming chat path):
                # under strict=true, falling back to ``engine.chat``
                # IS the H-06 hole — the buffered post-decode validator
                # at line ~1752 below would catch it as a 502 if the
                # unconstrained output happened to mis-validate, but
                # if it coincidentally validates the client receives
                # an unconstrained response under a ``strict=true``
                # contract the server never honored. Refuse the
                # fallback under strict mode, surface the breach as
                # 502 ``strict_schema_violation`` directly.
                if strict_mode:
                    incr_strict_violation()
                    logger.warning(
                        "Strict json_schema guided generation failed; "
                        "refusing to fall back to unconstrained because "
                        "strict=true: %s",
                        guided_err,
                    )
                    _record_nonstream_failure(
                        raw_request, served_telemetry_id, "strict_schema_violation"
                    )
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": {
                                "message": (
                                    "strict response_format could not be "
                                    "honored: the constrained-decoding path "
                                    f"raised {type(guided_err).__name__} "
                                    "before producing any output. The "
                                    "server refuses to fall back to "
                                    "unconstrained generation because the "
                                    "client asked for strict=true. "
                                    "Investigate the server logs and the "
                                    "rapid_mlx_response_format_strict_"
                                    "violations_total metric."
                                ),
                                "type": "api_error",
                                "code": "strict_schema_violation",
                                "param": "response_format.json_schema",
                            }
                        },
                    ) from guided_err
                logger.warning(
                    f"Guided generation failed, falling back to standard: {guided_err}"
                )
                logger.debug(f"Problematic schema: {json_schema}")
                json_instruction = build_json_system_prompt(response_format)
                if json_instruction:
                    messages = _inject_json_instruction(messages, json_instruction)
                    logger.info(
                        "prompt augmented for response_format: guided decoding failed at runtime"
                    )
                    await asyncio.to_thread(
                        run_prompt_work,
                        engine,
                        enforce_context_length_for_messages,
                        engine,
                        messages,
                        request_prompt_tokens=chat_kwargs.get("_prompt_tokens"),
                        max_tokens=chat_kwargs.get("max_tokens"),
                        enable_thinking=chat_kwargs.get("enable_thinking"),
                        chat_template_kwargs=chat_kwargs.get("chat_template_kwargs"),
                        **prompt_options,
                    )
                # Fallback runs under the outer admission reservation
                # still held by the wrapper's ``finally`` — no
                # re-acquire needed (the helper does not release on
                # its own now that release lives at the route level).
                output = await _wait_with_disconnect(
                    engine.chat(messages=messages, **chat_kwargs),
                    raw_request,
                    timeout=timeout,
                )
        else:
            output = await _wait_with_disconnect(
                engine.chat(messages=messages, **chat_kwargs),
                raw_request,
                timeout=timeout,
            )
    except HTTPException:
        raise
    except Exception as e:
        from rapid_mlx.telemetry import inference as _telemetry_inference

        caller_agent, caller_client = _telemetry_inference.request_caller_headers(
            raw_request
        )
        _telemetry_inference.emit_completed_request(
            model=served_telemetry_id or "<custom>",
            endpoint="/v1/chat/completions",
            caller_agent=caller_agent,
            caller_client=caller_client,
            result="failed",
            error_class=_telemetry_inference.classify_inference_failure(e),
        )
        _context_error = context_overflow_from_memory_error(
            engine, e
        ) or context_overflow_from_client_error(e)
        if _context_error is not None:
            raise _context_error from e
        err_msg = str(e)
        if isinstance(e, InferenceAbortedError):
            # Engine aborted the request (e.g. Metal runtime error caught
            # in the engine loop). Structured 503 carrying a stable
            # ``error.code`` so the GUI reflects the category faithfully
            # (#3564) — the server is still up and a smaller request may
            # succeed (#353).
            raise _inference_aborted_http_exception(e) from e
        if is_chat_template_error(e):
            raise HTTPException(
                status_code=400, detail=f"Chat template error: {err_msg}"
            )
        # Image / video fetch failures surface from multimodal_processor
        # (and models/mllm.py:_prepare_images) as ValueError with a
        # "Failed to process image|video" prefix. Convert to 400 so VLM
        # clients get a clear error instead of a 200 with empty completion
        # (#457).
        #
        # The "exceeds the per-batch cap" marker comes from
        # ``mllm_batch_generator._process_prompts`` when vision + text
        # tokens exceed the configured cap. The MLLM scheduler now flags
        # this as a client-actionable error (#682); without the explicit
        # 400 mapping the engine would still return ``HTTPException``-less
        # 500. Surface as 400 so Desktop / curl clients see the actionable
        # message ("downscale image / raise --prefill-step-size") instead
        # of a generic server error.
        if (
            isinstance(e, ClientRequestError)
            or is_media_input_error(e)
            or is_batch_cap_error(e)
        ):
            raise HTTPException(status_code=400, detail=err_msg)
        raise
    finally:
        if cfg.gc_control and gc_was_enabled:
            gc.enable()
            gc.collect()

    if output is None:
        return Response(status_code=499)

    _window_error = context_window_exhausted(
        engine, output.prompt_tokens, output.completion_tokens, output.finish_reason
    )
    if _window_error is not None:
        raise _window_error

    elapsed = time.perf_counter() - start_time
    tokens_per_sec = output.completion_tokens / elapsed if elapsed > 0 else 0
    logger.info(
        f"Chat completion: {output.completion_tokens} tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"
    )

    # Strict structured output constrains final answers, not tool-call turns.
    # Detect calls with the same parser used below and leave their wire payload
    # untouched; only a genuine final-text turn enters schema validation.
    _strict_tool_turn = False
    if strict_mode and request.tools:
        _engine_calls = getattr(output, "tool_calls", None)
        _unused_text, _detected_calls = _parse_tool_calls_with_parser(
            output.text,
            request,
            structured_tool_calls=_engine_calls,
            finish_reason=output.finish_reason,
        )
        _strict_tool_turn = bool(_detected_calls)

    # H-06: when the client asked for strict json_schema mode and we
    # routed through guided decoding, validate the buffered text
    # against the schema. llguidance should make this unreachable; a
    # non-zero ``rapid_mlx_response_format_strict_violations_total``
    # rate signals that the constrained-decoding path silently
    # degraded (e.g. ``generate_with_schema`` swallowed an llguidance
    # API change and fell back to ``self.chat(...)``).
    #
    # Codex r2 BLOCKING #3: under the strict contract, returning a
    # known schema-invalid 200 body is itself a contract violation —
    # the OpenAI ``strict=true`` semantics promise the response
    # validates. Surface as 502 (upstream/internal contract failed)
    # so clients using ``chat.completions.parsed`` see the error
    # instead of silently consuming garbage that ``model_validate``
    # then rejects with a confusing stack-trace far from the source.
    # The violations counter still ticks before we raise so the
    # operator sees both the rate AND the error response.
    usage_detail_output = None
    if strict_mode and use_guided and json_schema and output is not None:
        ok, err = validate_output_against_schema(output.text or "", json_schema)
        if not ok:
            incr_strict_violation()
            logger.warning(
                "Strict json_schema response failed post-decode validation: %s",
                err,
            )
            _record_nonstream_failure(
                raw_request, served_telemetry_id, "strict_schema_violation"
            )
            raise HTTPException(
                status_code=502,
                detail={
                    "error": {
                        "message": (
                            "strict response_format violated: model output "
                            f"did not validate against the supplied schema ({err}). "
                            "This indicates the constrained-decoding path silently "
                            "degraded; investigate the server logs and the "
                            "rapid_mlx_response_format_strict_violations_total metric."
                        ),
                        "type": "api_error",
                        "code": "strict_schema_violation",
                        "param": "response_format.json_schema",
                    }
                },
            )

    # R12-4: non-guided strict-mode enforcement. The engine ran
    # UNCONSTRAINED above; now we validate the buffered output and
    # — if it doesn't validate — attempt ONE repair retry with a
    # system-prompt-injected hint naming the failing path. If the
    # repair also fails we surface a structured violation envelope so
    # SDK consumers (pydantic-ai) can read ``error.details.failing_path``
    # / ``expected`` / ``got`` instead of looping against an opaque
    # error. For strict + tools, tool-call turns bypass this block and
    # invalid final-text turns use constrained generation for the repair.
    if (
        use_strict_postgen_validation
        and json_schema
        and output is not None
        and not _strict_tool_turn
    ):
        _validation_text = output.text or ""
        if cfg.reasoning_parser is not None:
            _, _validation_content = cfg.reasoning_parser.extract_reasoning(
                _validation_text, enable_thinking=resolved_thinking
            )
            _validation_text = _validation_content or ""
        ok, failure_details = validate_and_envelope(_validation_text, json_schema)
        attempts = 1
        repair_attempted = False
        if (
            not ok
            and not _mk_active
            and repair_retry_enabled()
            and (not request.tools or engine.supports_guided_generation)
        ):
            repair_messages = build_repair_messages(
                messages,
                output.text or "",
                json_schema,
                failure_details or {},
            )
            # The repair turn deliberately drops ``logprobs`` / forced
            # ``tool_choice`` / other request features so the model has
            # the cleanest possible path to "emit JSON only". Most of
            # ``chat_kwargs`` is preserved (model, temperature, max_tokens)
            # so the repair turn respects the operator's runtime caps.
            #
            # Codex r3 #2: ``request_id_holder`` IS preserved (was
            # dropped pre-r3, which left the repair generation
            # unwired from the route's disconnect / cancellation
            # tracking — a client that hung up between attempts
            # would keep the GPU pinned on the repair turn until it
            # finished). Tools / tool_choice / logprobs / top_logprobs
            # are still dropped because they're structurally
            # incompatible with the repair turn's "emit ONLY JSON"
            # contract.
            repair_kwargs = dict(chat_kwargs)
            for _k in (
                "tools",
                "tool_choice",
                "logprobs",
                "top_logprobs",
                # The schema matcher is request-local and stateful. Reusing
                # its cursor would constrain the repair as a continuation of
                # the abandoned document rather than a fresh JSON value. The
                # repair prompt plus post-check are the established
                # unconstrained second-attempt contract.
                "grammar_logits_processor",
            ):
                repair_kwargs.pop(_k, None)
            if "grammar_logits_processor" in chat_kwargs:
                # The first attempt's budget cursor belongs to that generation.
                repair_kwargs.pop("reasoning_budget_logits_processor", None)
            # H-06 #267b: re-check the context-length gate AGAINST the
            # POST-BUILD repair prompt. ``build_repair_messages`` builds a
            # strictly larger prompt than the initial request (prepended
            # instructions, repeated schema, up to 4 KiB of failed output),
            # so a request that passed the initial gate can blow context
            # only on the repair attempt — pre-fix that surfaced as the
            # opaque ``502 strict_repair_engine_failure`` instead of a
            # deterministic ``422 json_schema_violation``. The helper
            # mirrors ``enforce_context_length_for_messages`` and is
            # centralized so chat + responses share one gate.
            # rapid-mlx#280: thread the resolved ``enable_thinking`` so
            # the repair-prompt fit check renders the way the engine
            # actually will. Pre-fix the gate rendered with the
            # template default, so on auto-disabled (R12-M2 strict-
            # mode) runs it could SKIP a retry that would actually
            # fit. ``repair_kwargs`` carries the same value because
            # it's a copy of ``chat_kwargs`` (see line above), but we
            # resolve from ``chat_kwargs`` for symmetry with the
            # initial gate at line ~2066.
            _repair_fits = await asyncio.to_thread(
                run_prompt_work,
                engine,
                repair_messages_fit_context,
                engine,
                repair_messages,
                request_prompt_tokens=chat_kwargs.get("_prompt_tokens"),
                tools=None,
                max_tokens=repair_kwargs.get("max_tokens"),
                enable_thinking=chat_kwargs.get("enable_thinking"),
            )
            repair_output = None
            if not _repair_fits:
                incr_strict_repair_skipped_context_overflow()
                logger.warning(
                    "R12-4 strict json_schema repair retry SKIPPED: "
                    "post-build repair prompt would exceed model context "
                    "window. Surfacing the ORIGINAL 422 json_schema_"
                    "violation envelope instead of attempting a retry "
                    "that would either 502 or truncate."
                )
                # Fall through to the existing ``if not ok:`` block
                # below — ``attempts == 1`` so the envelope reports the
                # single attempt the client actually saw.
            else:
                incr_strict_repair_attempt()
                attempts = 2
                repair_attempted = True
                logger.info(
                    "R12-4 strict json_schema first attempt failed "
                    "validation (%s); attempting single repair retry.",
                    failure_details.get("reason") if failure_details else "?",
                )
                try:
                    if request.tools:
                        if engine.is_mllm and _schema_reasoning:
                            from ..api.guided import resolve_schema_reasoning_end_id

                            repair_kwargs["reasoning_end_id"] = (
                                resolve_schema_reasoning_end_id(
                                    engine.tokenizer, cfg.reasoning_parser
                                )
                            )
                            if repair_kwargs["reasoning_end_id"] is None:
                                raise RuntimeError(
                                    "MLLM schema repair requires an atomic reasoning-end marker"
                                )
                        repair_coro = engine.generate_with_schema(
                            messages=repair_messages,
                            json_schema=json_schema,
                            raise_on_failure=True,
                            **repair_kwargs,
                        )
                    else:
                        if engine.is_mllm:
                            guided_warning = (
                                "MLLM strict schema repair is unconstrained; "
                                "the repaired final text will be schema-validated."
                            )
                            logger.warning(guided_warning)
                        repair_coro = engine.chat(
                            messages=repair_messages, **repair_kwargs
                        )
                    repair_output = await _wait_with_disconnect(
                        repair_coro,
                        raw_request,
                        timeout=timeout,
                    )
                except HTTPException:
                    raise
                except (TimeoutError, asyncio.TimeoutError, asyncio.CancelledError):
                    raise
                except Exception as repair_err:
                    _repair_context_error = context_overflow_from_guided_limit(
                        engine, repair_err
                    ) or (
                        context_overflow_from_memory_error(engine, repair_err)
                        or context_overflow_from_client_error(repair_err)
                    )
                    if _repair_context_error is not None:
                        raise _repair_context_error from repair_err
                    # Codex r1 #3: a non-timeout, non-disconnect engine
                    # exception during the repair turn is a SERVER failure
                    # (the engine couldn't produce ANY output for the
                    # retry), NOT a client schema-validation failure.
                    # Pre-fix, this branch swallowed the exception and
                    # surfaced a 422 ``json_schema_violation`` using the
                    # ORIGINAL validation failure — misleading the client
                    # into believing their schema was the problem when the
                    # actual fault was a server-side generation error.
                    # Surface as 502 with the engine-error shape so the
                    # operator sees the real cause; the original validation
                    # failure is preserved in ``details.initial_failure``
                    # for postmortem context.
                    logger.warning(
                        "R12-4 strict json_schema repair retry raised %s: %s; "
                        "surfacing as 502 (server-side generation failure, "
                        "NOT a schema-validation contract breach).",
                        type(repair_err).__name__,
                        repair_err,
                    )
                    from rapid_mlx.telemetry import inference as _telemetry_inference

                    _record_nonstream_failure(
                        raw_request,
                        served_telemetry_id,
                        _telemetry_inference.classify_inference_failure(repair_err),
                    )
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": {
                                "message": (
                                    "Strict json_schema repair retry failed: the "
                                    f"engine raised {type(repair_err).__name__} "
                                    "during the second generation attempt. The "
                                    "initial output had also failed schema "
                                    "validation; investigate server logs."
                                ),
                                "type": "api_error",
                                "code": "strict_repair_engine_failure",
                                "param": "response_format.json_schema",
                                "details": {
                                    "initial_failure": failure_details,
                                    "repair_exception": type(repair_err).__name__,
                                },
                            }
                        },
                    ) from repair_err
            if repair_output is not None:
                _repair_validation_text = repair_output.text or ""
                _repair_parser = _unconstrained_cfg.reasoning_parser
                if _repair_parser is not None:
                    _, _repair_content = _repair_parser.extract_reasoning(
                        _repair_validation_text, enable_thinking=resolved_thinking
                    )
                    _repair_validation_text = _repair_content or ""
                ok2, failure2 = validate_and_envelope(
                    _repair_validation_text, json_schema
                )
                if ok2:
                    incr_strict_repair_success()
                    logger.info("R12-4 strict json_schema repair retry succeeded.")
                    # Codex r2 #3: aggregate token usage across BOTH
                    # attempts before swapping ``output``. Pre-fix
                    # we discarded the initial attempt's token usage
                    # entirely, so the client-facing response
                    # under-reported the prompt + completion tokens
                    # the server actually billed for. The
                    # ``raw_text``/``reasoning_text``/etc. fields are
                    # taken from the SUCCESSFUL repair output since
                    # those describe what the client receives; only
                    # the numeric usage fields are summed.
                    usage_detail_output = repair_output
                    output = _aggregate_generation_attempts(output, repair_output)
                    cfg = _unconstrained_cfg
                    ok = True
                    failure_details = None
                else:
                    # Repair also failed — keep the SECOND failure
                    # details for the envelope since it reflects what
                    # the client just saw. The "attempts" count in
                    # the envelope already reflects the retry.
                    failure_details = failure2
        if not ok:
            incr_strict_violation()
            envelope = build_violation_envelope(
                failure_details or {"reason": "schema_violation"},
                attempts=attempts,
            )
            if request.tools and repair_attempted:
                envelope["error"]["code"] = "strict_schema_violation"
            logger.warning(
                "R12-4 strict json_schema validation failed after %d attempt(s): %s",
                attempts,
                (failure_details or {}).get("message"),
            )
            _record_nonstream_failure(
                raw_request, served_telemetry_id, "strict_schema_violation"
            )
            raise HTTPException(
                status_code=502 if request.tools and repair_attempted else 422,
                detail=envelope,
                headers={"X-RapidMLX-Warning": guided_warning}
                if guided_warning
                else None,
            )

    # Parse tool calls from output using configured parser.
    # ``output.tool_calls`` is non-None when the engine's
    # ``OutputRouter`` already produced structured ``[{"name",
    # "arguments"}]`` entries (currently HarmonyStreamingRouter via
    # openai-harmony's StreamableParser). In that case the text-based
    # parser is bypassed — the structured pass is bytes-faithful
    # whereas the regex round-trip lost calls whose JSON arguments
    # contained literal harmony sentinel substrings (PR #515 codex
    # round-12 / round-14 BLOCKING).
    output, channels_owned = split_buffered(
        output, served_model_identity(cfg), cfg=cfg, request=request
    )
    engine_tool_calls = getattr(output, "tool_calls", None)
    # LINE① (#558, codex r4 #4) — reasoning-first extraction. When the reasoning
    # gate is engaged (and the engine did NOT already produce structured calls via
    # the OutputRouter's channel), split reasoning off FIRST and feed the tool parser
    # ONLY the post-``</think>`` content — matching vLLM/SGLang, which never let the
    # tool parser see the ``<think>`` span. This structurally closes the sub-token-
    # spelling residual (a spelled-out opener inside ``<think>`` is discarded before
    # tool parsing) that masking the opener token id alone could not. Gated on line①
    # because the gate GUARANTEES the real call lands after ``</think>`` — families
    # that legitimately parse a call inside ``<think>`` (minimax / forced-prefix
    # hermes) never engage line①. ``_line1_split_reasoning_for_tool_parse`` FAILS
    # CLOSED (never returns the raw text), so an engaged gate never re-exposes the
    # think span even on a reasoning-parser error (codex r5 #3).
    if not channels_owned and _line1_gate_engaged and engine_tool_calls is None:
        cleaned_text, tool_calls = _parse_tool_calls_with_parser(
            _line1_split_reasoning_for_tool_parse(cfg.reasoning_parser, output.text),
            request,
            structured_tool_calls=engine_tool_calls,
            channels_owned=channels_owned,
            finish_reason=output.finish_reason,
        )
        if not tool_calls:
            # No forced call recovered from the post-``</think>`` remainder. Blank
            # the tool-parser content so ``_finalize_content_and_reasoning`` re-derives
            # BOTH content and reasoning from the raw text (its ``cleaned_text or
            # raw_text`` fallback) — identical to today's no-tool-call outcome.
            cleaned_text = ""
    else:
        cleaned_text, tool_calls = _parse_tool_calls_with_parser(
            output.text,
            request,
            structured_tool_calls=engine_tool_calls,
            channels_owned=channels_owned,
            finish_reason=output.finish_reason,
            output_token_ids=(
                (getattr(output, "tokens", None) or None)
                if (output.raw_text or output.text) == output.text
                and not getattr(output, "matched_stop", None)
                else None
            ),
        )
    undeclared_tool_dropped = _was_undeclared_tool_dropped()

    # r7-A R7-H1: UI-TARS chat-lane coordinate-key parity. The parser
    # emits canonical ``point`` / ``start_point`` / ``end_point``; the
    # OpenAI Computer-Use spec uses ``coordinate`` (single-point) and
    # ``path=[{"x","y"}, …]`` (drag). The Anthropic + Responses lanes
    # already normalize at their adapters (``api/anthropic_adapter.py``,
    # ``api/responses_adapter.py``); the chat lane was missed in r6-B
    # and surfaced the parser-native shape, breaking parity. Gated on
    # ``function.name == "computer"`` so vanilla function tools whose
    # arguments happen to carry a ``point`` key are untouched.
    if tool_calls:
        from ..tool_parsers.ui_tars_tool_parser import (
            normalize_ui_tars_chat_tool_call_arguments,
        )

        for _tc in tool_calls:
            _tc.function.arguments = normalize_ui_tars_chat_tool_call_arguments(
                _tc.function.arguments, _tc.function.name
            )

    # Honor ``parallel_tool_calls=false`` by capping the parsed list at one.
    # No decoder-level enforcement exists, so this is a post-parse trim — the
    # only reliable lever for OpenAI-compat clients that explicitly request a
    # single tool call (see PR #132 for the longer-term FSM-constrained path).
    if tool_calls and len(tool_calls) > 1 and request.parallel_tool_calls is False:
        tool_calls = tool_calls[:1]

    # ``tool_choice="required"`` post-parse enforcement (#468 / #571).
    # The system suffix injected above (``_TOOL_USE_REQUIRED_SUFFIX``)
    # makes the model overwhelmingly likely to comply, but local
    # inference has no decoder-level guarantee.
    #
    # Channel-routed engines (harmony / gemma4) bypass the text parser
    # entirely: the ``OutputRouter`` lifts structured tool_calls out of
    # a dedicated channel, so a forced ``tool_choice`` is satisfied
    # whenever the model fires the tool — the parser path is irrelevant.
    #
    # Text-parser engines (hermes / qwen3_coder / minimax / glm47 / …)
    # only surface a tool_call when the model emits the parser's wire
    # markers. The same model behaviour that produces a structured call
    # on harmony can produce text that the hermes regex fails to
    # recognise — and pre-#571 the 422 here fired for hermes while
    # harmony returned 200, breaking parser-agnostic contracts.
    #
    # The OpenAI ``tool_choice`` contract is parser-agnostic: when the
    # client forces a tool call, the response MUST carry one. To
    # restore symmetry we synthesise a tool_call server-side when the
    # target tool is unambiguous — named-function form (the name is
    # the choice), or ``"required"`` with a single tool entry (the
    # name is unique). If no call can be recovered, or the forced call
    # fails schema validation, retry once with a tool-array schema. A pinned
    # function permits exactly one call to that function; required permits
    # any declared tool. Preserve the original 400/422 if recovery fails.
    # Streaming path is best-effort prompt-injection only; once SSE
    # chunks are out we can't 422 mid-flight.
    # Required and named tool choices are executable contracts, not best-effort
    # extraction. Decoder constraints normally make these calls schema-valid;
    # fail closed if a future template/parser mismatch still reaches this
    # boundary instead of returning malformed arguments as a successful call.
    _normalized_tool_choice = _normalize_tool_choice_for_grammar(request.tool_choice)
    _is_forced_choice = bool(
        _normalized_tool_choice
        and _normalized_tool_choice.get("mode") in ("required", "named")
    )

    # Preserve the original diagnostic if the single constrained recovery fails.
    forced_retry_eligible = False
    try:
        if request.tool_choice is not None and request.tools:
            if request.tool_choice == "required" and not tool_calls:
                if len(request.tools) == 1:
                    _solo_name = request.tools[0].function.get("name")
                    if _solo_name:
                        logger.warning(
                            "tool_choice='required' on a parser-only path produced "
                            "no tool_calls; synthesising a call to the sole "
                            "available tool %r (recovering arguments from raw "
                            "text where possible) to honor the OpenAI tool_call-"
                            "guaranteed contract (#571).",
                            _solo_name,
                        )
                        tool_calls = [
                            _synthesize_forced_tool_call(
                                _solo_name,
                                raw_text=output.raw_text or output.text,
                                tools=request.tools,
                            )
                        ]
                        # #1256: never report a successful forced call whose
                        # synthesised arguments fail the tool's ``required`` schema.
                        _synth_err = _forced_synth_schema_error(
                            _solo_name,
                            tool_calls[0].function.arguments,
                            request.tools,
                        )
                        if _synth_err:
                            forced_retry_eligible = True
                            raise HTTPException(status_code=422, detail=_synth_err)
                if not tool_calls:
                    forced_retry_eligible = True
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            'tool_choice="required" but the model returned a text response '
                            "with no tool_calls. Local inference has no decoder-level "
                            "constraint; the system-prompt enforcement was insufficient "
                            "for this prompt. Retry with a more concrete user message or "
                            'use tool_choice={"type":"function","function":{"name":...}} '
                            "to pin a specific tool."
                        ),
                    )
            if (
                isinstance(request.tool_choice, dict)
                and request.tool_choice.get("type") == "function"
            ):
                _target = (request.tool_choice.get("function") or {}).get("name")

                # OpenAI spec: a named ``tool_choice`` allows ONLY the named
                # function. A response that includes the target plus any
                # other call violates the contract — refuse to forward.
                # Round-4 codex BLOCKING #2: prior ``any(...)`` accepted
                # ``[target, wrong]`` and shipped the extra call to the
                # client. Now require: at least one match AND every emitted
                # call matches.
                if _target:
                    _names = [_tool_call_name(tc) for tc in tool_calls or []]
                    _mismatched = [n for n in _names if n != _target]
                    # Codex R1 BLOCKING (#675): defense-in-depth — never
                    # synthesise a call to a function the client did not
                    # submit. The early prompt-level validation (~line 488)
                    # already 400s when ``_target`` is absent from
                    # ``request.tools``, but a future refactor could shift
                    # or bypass that gate, and the synthesis branch must
                    # not trust ``_target`` blindly. Gate on the submitted
                    # tool-name set; on miss, raise 422 rather than
                    # fabricating a call to a tool the client never
                    # defined.
                    _submitted_tool_names = {
                        t.function.get("name")
                        for t in (request.tools or [])
                        if t.type == "function"
                    }
                    _target_is_submitted = _target in _submitted_tool_names
                    # #571: when the parser returned NOTHING (``_names`` is
                    # empty), the request still has a deterministic target
                    # — the named-function form names it. Synthesise rather
                    # than 422 so hermes matches harmony on the same input.
                    # A non-empty-but-wrong list (the model called a
                    # different tool) is a different failure mode: the
                    # model actively defied the choice, which we still
                    # surface as 422 — synthesising over a real wrong call
                    # would silently drop the model's output and is a worse
                    # client experience than the explicit failure.
                    if not _names and _target_is_submitted:
                        logger.warning(
                            "tool_choice pinned function %r on a parser-only path "
                            "produced no tool_calls; synthesising a call (recovering "
                            "arguments from raw text where possible) to honor the "
                            "OpenAI tool_call-guaranteed contract (#571).",
                            _target,
                        )
                        tool_calls = [
                            _synthesize_forced_tool_call(
                                _target,
                                raw_text=output.raw_text or output.text,
                                tools=request.tools,
                            )
                        ]
                        # #1256: refuse a synthesised pinned call whose arguments
                        # fail the pinned tool's ``required`` schema.
                        _synth_err = _forced_synth_schema_error(
                            _target,
                            tool_calls[0].function.arguments,
                            request.tools,
                        )
                        if _synth_err:
                            forced_retry_eligible = True
                            raise HTTPException(status_code=422, detail=_synth_err)
                    elif not _names and not _target_is_submitted:
                        # Codex R1 BLOCKING (#675): named tool_choice points
                        # at a function that is not in ``request.tools`` —
                        # we must not fabricate a call to it. The early 400
                        # gate normally catches this; reaching here implies
                        # the gate was bypassed (e.g. cloud-fallback rewrite
                        # or future refactor). Refuse rather than synthesise.
                        raise HTTPException(
                            status_code=422,
                            detail=(
                                f"tool_choice pinned function {_target!r} but it is "
                                "not present in the request's 'tools' array; refusing "
                                "to synthesise a call to an undefined tool."
                            ),
                        )
                    elif _mismatched:
                        raise HTTPException(
                            status_code=422,
                            detail=(
                                f"tool_choice pinned function {_target!r} but the model "
                                f"emitted calls to {_mismatched}. Local "
                                "inference cannot decoder-enforce a specific function; "
                                "retry with a more direct user message."
                            ),
                        )
                    elif _names:
                        # Every emitted call names the target, but the wire
                        # can still be garbage INSIDE the envelope — repair
                        # non-object arguments to the synthesis fallback's
                        # semantics (dogfood 2026-08-12: 35B answered the
                        # forced hermes prefix with a bare ``1``).
                        _repair_err = _repair_forced_call_arguments(
                            tool_calls,
                            output.raw_text or output.text,
                            _target,
                            request.tools,
                        )
                        if _repair_err:
                            forced_retry_eligible = True
                            raise HTTPException(status_code=422, detail=_repair_err)

        # Validate tool call parameter values against schemas
        if tool_calls and request.tools:
            forced_retry_eligible = _is_forced_choice
            _validate_tool_call_params(
                tool_calls,
                request.tools,
                enforce_required=_is_forced_choice,
            )

    except HTTPException:
        if not forced_retry_eligible or request.stream or not request.tools:
            raise
        retry_succeeded = False
        from ..api.guided import (
            build_json_schema_logits_processor,
            is_guided_available,
            resolve_schema_reasoning_end_id,
        )

        if is_guided_available():
            retry_schema = {
                "type": "array",
                "minItems": 1,
                "items": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {
                                "name": {"const": fn["name"]},
                                "parameters": fn.get("parameters")
                                or {"type": "object", "properties": {}},
                            },
                            "required": ["name", "parameters"],
                            "additionalProperties": False,
                        }
                        for tool in request.tools
                        if (fn := tool.function) is not None
                        and isinstance(fn.get("name"), str)
                    ]
                },
            }
            if request.parallel_tool_calls is False or isinstance(
                request.tool_choice, dict
            ):
                retry_schema["maxItems"] = 1
            retry_kwargs = {
                key: value
                for key, value in chat_kwargs.items()
                if key
                not in {
                    "grammar_logits_processor",
                    "forced_assistant_prefix",
                    "raise_on_failure",
                }
            }
            # Processor cursors belong to the abandoned generation.
            retry_kwargs.pop("reasoning_budget_logits_processor", None)
            try:
                logger.info(
                    "Forced tool_choice: attempting single guided "
                    "tool-array retry after forced-call validation failed"
                )
                if _schema_reasoning:
                    end_id = resolve_schema_reasoning_end_id(
                        engine.tokenizer, cfg.reasoning_parser
                    )
                    if end_id is None:
                        raise RuntimeError("No atomic reasoning-end marker")
                    processor = await asyncio.to_thread(
                        build_json_schema_logits_processor,
                        engine.tokenizer,
                        retry_schema,
                        reasoning_end_id=end_id,
                    )
                    if processor is None:
                        raise RuntimeError("Tool-array schema compile failed")
                    retry_kwargs["grammar_logits_processor"] = processor
                    budget = _build_reasoning_budget_processor(
                        engine,
                        request,
                        cfg,
                        messages,
                        resolved_thinking,
                        allow_tools=True,
                    )
                    if budget is not None:
                        retry_kwargs["reasoning_budget_logits_processor"] = budget
                    retry_coro = engine.chat(messages=messages, **retry_kwargs)
                else:
                    if retry_kwargs.get("mongrel_kv") is not None:
                        raise RuntimeError(
                            "MongrelKV injection cannot fall back to legacy generate_with_schema"
                        )
                    retry_coro = engine.generate_with_schema(
                        messages=messages,
                        json_schema=retry_schema,
                        raise_on_failure=True,
                        **retry_kwargs,
                    )
                retry_output = await _wait_with_disconnect(
                    retry_coro, raw_request, timeout=timeout
                )
                if is_cancellation_finish_reason(retry_output.finish_reason):
                    return Response(status_code=499)
                retry_output, retry_channels = split_buffered(
                    retry_output,
                    served_model_identity(cfg),
                    cfg=cfg,
                    request=request,
                )
                retry_text = retry_output.text
                if _schema_reasoning and not retry_channels:
                    retry_text = _line1_split_reasoning_for_tool_parse(
                        cfg.reasoning_parser, retry_text
                    )
                calls = json.loads(retry_text)
                from jsonschema import validate

                validate(calls, retry_schema)
                from ..api.models import FunctionCall, ToolCall

                retry_calls = []
                for call in calls:
                    arguments = json.dumps(
                        call["parameters"], ensure_ascii=False, allow_nan=False
                    )
                    error = _forced_synth_schema_error(
                        call["name"], arguments, request.tools
                    )
                    if error:
                        raise ValueError(error)
                    retry_calls.append(
                        ToolCall(
                            id=f"call_{uuid.uuid4().hex[:8]}",
                            type="function",
                            function=FunctionCall(
                                name=call["name"], arguments=arguments
                            ),
                        )
                    )
                if retry_output.finish_reason != "length":
                    from dataclasses import replace

                    output = replace(
                        retry_output,
                        text="",
                        raw_text="",
                        prompt_tokens=output.prompt_tokens + retry_output.prompt_tokens,
                        completion_tokens=output.completion_tokens
                        + retry_output.completion_tokens,
                    )
                    tool_calls = retry_calls
                    cleaned_text = ""
                    channels_owned = retry_channels
                    token_logprobs_list = []
                    retry_succeeded = True
                    logger.info(
                        "Forced tool_choice: guided tool-array retry "
                        "succeeded (%d calls)",
                        len(tool_calls),
                    )
            except (HTTPException, asyncio.CancelledError, TimeoutError):
                raise
            except GuidedGenerationCancelledError as exc:
                if _consume_guided_lifecycle_cancel(engine, exc):
                    from ..request import lifecycle_cancel_error_payload

                    raise HTTPException(
                        status_code=503,
                        detail={"error": lifecycle_cancel_error_payload()},
                    ) from exc
                raise asyncio.CancelledError() from exc
            except Exception:
                logger.warning(
                    "Forced tool_choice: guided tool-array retry failed",
                    exc_info=True,
                )
        if not retry_succeeded:
            raise

    # D-TOOLCHOICE-R1 T3: scrub wire-marker leftovers from the
    # response text. Two trigger conditions:
    #
    #   (a) the post-parse path SYNTHESISED a forced tool call
    #       (parser couldn't extract from a malformed wire body), OR
    #   (b) the parser DID extract a call but ``tool_choice="required"``
    #       was set AND the raw wire had cross-family / orphan markers
    #       the parser's cleanup left behind (e.g. qwen3 emits
    #       ``<tool_call>{json}</function>`` — hermes recovers the JSON
    #       but the trailing ``</function>`` survives as content).
    #
    # Both conditions imply the model attempted a tool call and any
    # wire literals in the output are junk by definition. The scrub
    # is parser-agnostic so adding a new parser doesn't reopen the
    # leak; codex r3 BLOCKING #2 caught case (b) — even the
    # recover-args path needs the scrub.
    # codex r4 BLOCKING #2: the broad gate ``tool_choice is not None``
    # also fired on ``tool_choice="auto"``, where a model legitimately
    # may emit prose alongside a tool call that contains XML/tool
    # marker text (e.g. discussing the tool wire format in the prose).
    # Narrow to forced/required modes only — that's where the wire
    # leakage is structurally known to be junk by construction:
    #   - ``tool_choice="required"`` — model was FORCED to call,
    #     so any wire-shaped leftovers are by-products of that forcing.
    #   - ``tool_choice={"type":"function","function":{"name":X}}`` —
    #     same forcing semantics.
    # ``"auto"`` and ``"none"`` keep the prior pre-0.8.3 behaviour —
    # cleaned_text is the parser's authoritative output.
    # codex r6 BLOCKING #1: gate scrub on the presence of an actual
    # wire-marker leak in ``cleaned_text``, not on every successful
    # forced/required call. A clean parser-extracted call whose
    # ``cleaned_text`` is plain prose (even prose that legitimately
    # discusses ``<tool_call>``) keeps its content unmodified —
    # which it MUST, because the scrub is destructive (rewrites the
    # user-visible field).
    #
    # The final firing condition is intentionally stricter than "a
    # forced call exists": forced synthesis can also happen when a
    # model ignores ``tool_choice="required"`` and emits ordinary
    # prose. Scrub only when the visible text contains STRUCTURAL
    # parser-wire residue, not merely a literal token mention.
    _raw_text_for_reasoning = output.raw_text or output.text
    _raw_has_structural_wire = _contains_structural_tool_wire_leak(
        _raw_text_for_reasoning, allow_truncated=True
    )

    def _should_scrub_visible_wire(
        text: str | None, *, allow_raw_context: bool = True
    ) -> bool:
        return (
            _is_forced_choice
            and request.tools
            and bool(tool_calls)
            and _contains_tool_wire_literal(text)
            and (
                _contains_structural_tool_wire_leak(text, allow_truncated=True)
                or (allow_raw_context and _raw_has_structural_wire)
            )
        )

    _wire_scrub_active = _should_scrub_visible_wire(cleaned_text)
    # codex r6 BLOCKING #2: scrub the user-visible ``cleaned_text``
    # only. Do NOT mutate ``raw_text`` before it reaches the reasoning
    # parser — pretty-printed reasoning bodies may legitimately
    # contain wire-shaped tokens (e.g. when the reasoning describes
    # the tool wire format), and rewriting them ahead of extraction
    # truncates / collapses reasoning content. The reasoning parser
    # operates on the original ``output.raw_text`` and only its
    # post-extraction visible output is candidate for re-scrubbing
    # (handled by ``_finalize_content_and_reasoning`` returning
    # ``cleaned_text`` that we never mutate after this block).
    if _wire_scrub_active:
        cleaned_text = _scrub_visible_tool_wire_leaks(
            cleaned_text, allow_truncated=True
        )

    # Extract reasoning content. extract_reasoning() is stateless (pure regex
    # on full text), so the singleton is safe here unlike the streaming variant.
    # The tool_calls vs no-tool_calls split is encapsulated in
    # _finalize_content_and_reasoning so the regression test suite can exercise
    # the same orchestration without re-implementing it.
    cleaned_text_before_helper = cleaned_text
    cleaned_text, reasoning_text = _finalize_content_and_reasoning(
        channels_owned=channels_owned,
        # codex r6 BLOCKING #2: pass the ORIGINAL raw text so the
        # reasoning parser sees the bytes the engine actually emitted.
        # Any wire-literal scrub above only touched user-visible
        # ``cleaned_text`` — reasoning extraction operates on the
        # untouched ``raw_text``.
        # A rejected span has already been removed authoritatively. Giving
        # the reasoning fallback the original raw text would restore it when
        # cleaned_text is empty (notably zero-argument XML calls).
        raw_text=(cleaned_text if undeclared_tool_dropped else _raw_text_for_reasoning),
        cleaned_text=cleaned_text,
        tool_calls=tool_calls,
        reasoning_parser=cfg.reasoning_parser,
        output_token_ids=(
            (getattr(output, "tokens", None) or None)
            if not undeclared_tool_dropped
            and _raw_text_for_reasoning == output.text
            and not getattr(output, "matched_stop", None)
            else None
        ),
        engine_reasoning_text=getattr(output, "reasoning_text", "") or "",
        # #575 — chat-template-injected ``<think>`` means the model
        # never emits the start tag; pass the *effective* flag (with
        # the same ``None`` → ``"coder" not in model_name`` fallback
        # ``rapid_mlx/utils/chat_template.py:127`` uses for prompt
        # rendering) so the parser's Case 4 fallback fires on
        # default-on thinking — codex R1 BLOCKING. Use
        # ``cfg.model_path`` (the underlying HF path / alias the
        # engine actually loaded) rather than ``cfg.model_name``,
        # which can be overridden by ``--served-model-name`` and
        # would diverge from the prompt-render path's coder check
        # (codex R2 BLOCKING).
        enable_thinking=(
            True
            if _continuation_starts_in_thinking(request, cfg)
            else _effective_enable_thinking(
                resolved_thinking, cfg.model_path or cfg.model_name
            )
        ),
        prompt_thinking_active=(
            _continuation_starts_in_thinking(request, cfg)
            if request.continue_final_message
            else _should_start_in_thinking(
                getattr(getattr(engine, "tokenizer", None), "chat_template", "") or "",
                resolved_thinking,
                unconditional=bool(
                    getattr(
                        cfg.reasoning_parser, "implicit_reasoning_until_close", False
                    )
                ),
                tools_requested=bool(request.tools),
            )
        ),
        # Per-request reasoning cap (upstream vLLM PR #20859 backport).
        # None → back-compat no-op. Suppressed when the generation-time
        # thinking-budget processor owns this request (#558 single mechanism).
        reasoning_max_tokens=_effective_posthoc_reasoning_cap(chat_kwargs, request),
        # r5-D — finalize-on-truncation shared plug needs to know if
        # generation was cut short so it can re-classify an unclosed
        # think buffer as ``reasoning_content`` instead of leaking it
        # into ``content``. ``None`` keeps the pre-r5-D behaviour on
        # any caller that hasn't been threaded yet.
        finish_reason=getattr(output, "finish_reason", None),
        json_mode=_is_structured_output_requested(response_format),
    )
    if _should_scrub_visible_wire(cleaned_text, allow_raw_context=False):
        cleaned_text = _scrub_visible_tool_wire_leaks(cleaned_text)
    if _should_scrub_visible_wire(reasoning_text) and reasoning_text:
        reasoning_text = _scrub_visible_tool_wire_leaks(
            reasoning_text, allow_truncated=True
        )
    if _is_forced_choice and tool_calls:
        # #1676/#1677: a recovered valid DeepSeek call may be followed by a
        # malformed duplicate.  Never expose that native section through the
        # OpenAI content channels; the structured ``tool_calls`` field is the
        # authoritative representation.
        _produced_tool_names = {call.function.name for call in tool_calls}
        cleaned_text = _strip_truncated_forced_xml_call(
            _strip_forced_tool_section(cleaned_text), _produced_tool_names
        )
        reasoning_text = _strip_truncated_forced_xml_call(
            _strip_forced_tool_section(reasoning_text), _produced_tool_names
        )

    # Process response_format if specified (after reasoning parser cleaned the text)
    if response_format and not tool_calls:
        json_input = cleaned_text or output.text
        try:
            _, parsed_json, is_valid, error = parse_json_output(
                json_input, response_format
            )
            if parsed_json is not None:
                parsed_json = _strip_backslash_before_unicode(parsed_json)
                # ``ensure_ascii=False`` keeps non-ASCII characters as
                # raw UTF-8 rather than escaping them to ``\uXXXX``. This
                # is the standard recommendation for JSON-over-HTTP with
                # international content (matches OpenAI's own response
                # encoding); FastAPI emits this body as UTF-8 anyway, so
                # the on-wire bytes are smaller and clients don't have to
                # un-escape user-visible CJK / emoji a second time.
                cleaned_text = json.dumps(parsed_json, ensure_ascii=False)
            if not is_valid:
                logger.warning(f"JSON validation failed: {error}")
        except Exception as e:
            logger.warning(f"JSON output parsing failed: {e}")

    # Determine finish reason
    # Tool deltas can precede token exhaustion; a length finish is never a completed call.
    finish_reason = (
        "tool_calls"
        if tool_calls and output.finish_reason != "length"
        else output.finish_reason
    )
    if is_cancellation_finish_reason(finish_reason):
        return Response(status_code=499)

    # Clean and strip thinking tags from content
    final_content = None
    if cleaned_text:
        if channels_owned:
            final_content = strip_special_tokens(cleaned_text)
        else:
            clean_context = getattr(output, "prompt_parse_context", None)
            final_content = strip_thinking_tags(
                clean_output_text(
                    cleaned_text,
                    reasoning_parser=cfg.reasoning_parser,
                    enable_thinking=resolved_thinking,
                    prompt_thinking_active=bool(
                        clean_context and clean_context.initial_channel == "reasoning"
                    ),
                )
            )
            final_content = sanitize_output(final_content)
        if response_format and final_content:
            final_content = extract_json_from_response(final_content)

    # Issue #569: never silently drop. If the assistant turn would
    # otherwise have ``content=null`` AND ``tool_calls=null`` but the
    # engine surfaced ``reasoning_text`` (gemma-4-26b-4bit multi-turn
    # where the model got stuck inside ``<|channel>thought\n…`` and
    # ran out of tokens before emitting a closer / final / tool call),
    # surface the reasoning trace as ``content`` so OpenAI-compat
    # agentic clients reading only ``content``/``tool_calls`` don't
    # see an empty message.
    #
    # Codex round-1 BLOCKING on #676: skip the rescue when the client
    # requested structured output (``response_format`` =
    # ``json_object`` / ``json_schema``). Reasoning prose is almost
    # never valid JSON, so surfacing it as ``content`` would break
    # the OpenAI-compat structured-output contract and feed the
    # client garbage prose instead of validated JSON. The existing
    # empty/error path lets a structured-output client retry rather
    # than be surprise-fed unstructured text. Agentic (no
    # ``response_format``) clients still get the rescue.
    #
    # Codex round-2 BLOCKING on #676: the predicate is now factored
    # into ``_is_structured_output_requested`` so the streaming
    # rescue path (chat.py:~1580) can call the SAME predicate. Round
    # 1 inlined the check here only; codex round 2 caught the
    # streaming path drifting because it had no gate at all.
    if not _is_structured_output_requested(response_format):
        # PR #715 bundle, fuzz finding C / live-test repro: when the
        # parser's Case-4 fallback blanked ``cleaned_text`` (no tags +
        # ``enable_thinking=True`` → route the whole output to
        # reasoning, #575), the rescue must NOT then surface that
        # reasoning back as ``content`` — that would duplicate the
        # trace byte-identically into both fields. The helper signals
        # Case-4 by returning an empty ``cleaned_text`` when the
        # pre-helper text was non-empty AND a reasoning_parser was
        # wired AND the engine wasn't already routing (engine path
        # has its own plug). Detect by comparing the pre- and post-
        # helper ``cleaned_text``.
        reasoning_is_case4 = bool(
            cleaned_text_before_helper
            and not cleaned_text
            and reasoning_text
            and cfg.reasoning_parser is not None
            and not (getattr(output, "reasoning_text", "") or "")
        )
        # D-STOP-THINK codex round-5 BLOCKING (PR #799): compute
        # ``prompt_thinking_active`` from the chat template +
        # resolved enable_thinking. Required by the helper's
        # Case-4 + stop + matched_stop arm to discriminate
        # prompt-injected mid-think from a casual stop-terminated
        # answer.
        #
        # Codex round-9 BLOCKING (PR #799): use the SHARED
        # ``_should_start_in_thinking`` predicate from
        # ``service.helpers`` instead of inlining the substring
        # check. Single source of truth — drift across routes is
        # impossible by construction.
        _chat_template_str = ""
        _tok = getattr(engine, "tokenizer", None)
        if _tok and hasattr(_tok, "chat_template"):
            _chat_template_str = _tok.chat_template or ""
        prompt_thinking_active = (
            _continuation_starts_in_thinking(request, cfg)
            if request.continue_final_message
            else _should_start_in_thinking(
                _chat_template_str,
                resolved_thinking,
                unconditional=bool(
                    getattr(
                        cfg.reasoning_parser, "implicit_reasoning_until_close", False
                    )
                ),
                tools_requested=bool(request.tools),
            )
        )
        deepseek_v4_mid_think = bool(
            _uses_deepseek_v4_reasoning(cfg)
            and finish_reason == "length"
            and reasoning_text
            and not final_content
        )
        if (
            not channels_owned
            and not deepseek_v4_mid_think
            and not undeclared_tool_dropped
        ):
            final_content = _rescue_silent_drop_from_reasoning(
                final_content,
                reasoning_text,
                tool_calls,
                finish_reason=finish_reason,
                raw_text=output.raw_text or output.text,
                reasoning_is_case4=reasoning_is_case4,
                reasoning_parser=cfg.reasoning_parser,
                matched_stop=getattr(output, "matched_stop", None),
                prompt_thinking_active=prompt_thinking_active,
                implicit_reasoning_until_close=bool(
                    getattr(
                        cfg.reasoning_parser,
                        "implicit_reasoning_until_close",
                        False,
                    )
                ),
            )

    if (
        undeclared_tool_dropped
        and not (final_content or "").strip()
        and not tool_calls
        and not _is_structured_output_requested(response_format)
    ):
        from ..tool_parsers.qwen3coder_tool_parser import UNAVAILABLE_TOOL_NOTICE

        final_content = UNAVAILABLE_TOOL_NOTICE

    # Clean only the finalized visible lane; keep raw reasoning boundaries.
    if (
        not channels_owned
        and cfg.reasoning_parser is not None
        and request.tools
        and not engine_tool_calls
    ):
        final_content = _clean_final_content_tool_envelope(
            final_content,
            request,
            reasoning_source=output.raw_text or output.text,
            finish_reason=output.finish_reason,
        )

    # Build logprobs for response if requested.
    #
    # R15 task #311: when the caller asked for ``logprobs=true`` but
    # didn't set ``top_logprobs`` (or set it to 0), strip the synthetic
    # single-element ``top_logprobs`` we extracted above so the wire
    # shape matches OpenAI semantics (sampled-token logprob only, no
    # alternatives field populated). The default ``TokenLogProb.
    # top_logprobs=[]`` is the right empty shape.
    choice_logprobs = None
    if want_logprobs and token_logprobs_list:
        if top_k_logprobs == 0:
            for entry in token_logprobs_list:
                entry.top_logprobs = []
        choice_logprobs = ChoiceLogProbs(content=token_logprobs_list)

    chat_response = ChatCompletionResponse(
        local_search=request._local_search_metadata,
        rejected_tool_calls=current_rejected_tool_calls(),
        model=_resolve_model_name(request.model),
        choices=[
            ChatCompletionChoice(
                message=AssistantMessage(
                    content=final_content,
                    reasoning_content=reasoning_text,
                    tool_calls=tool_calls,
                ),
                finish_reason=finish_reason,
                logprobs=choice_logprobs,
            )
        ],
        usage=_build_usage(
            output,
            reasoning_text,
            detail_output=usage_detail_output,
        ),
        metrics=_build_response_metrics(output),
    )
    if channels_owned:
        chat_response.choices[0].message.reasoning_content = reasoning_text
        chat_response.choices[0].message.content = final_content
    # ── Response cache — STORE ───────────────────────────────────────
    #
    # Store the assembled response under the key computed at the lookup
    # site (only set when the request was cacheable AND the cache is
    # enabled AND the prompt rendered). ``put`` is a no-op when disabled,
    # so the guard is just an early-out for the common inert path. We
    # store the ChatCompletionResponse object; a later hit rebuilds a
    # fresh Response with a new id/created from it.
    #
    # The store carries the epoch captured at request start: if a model
    # reload happened while this (old-model) request was generating, the
    # epoch is now stale and ``put`` drops the write — so an in-flight
    # old-model completion can never poison the freshly-reloaded cache.
    if _response_cache is not None and _response_cache_key is not None:
        _response_cache.put(_response_cache_key, chat_response, _response_cache_epoch)
    # L-05: surface silent ``enable_thinking`` drop on non-Qwen parsers.
    # Empty dict when the client didn't set the flag OR the active
    # parser honors it (qwen3) — kwargs spread is the right shape.
    response_headers = enable_thinking_warning_header(
        request, getattr(_unconstrained_cfg, "reasoning_parser_name", None)
    )
    if guided_warning:
        response_headers["X-RapidMLX-Warning"] = "; ".join(
            filter(None, [response_headers.get("X-RapidMLX-Warning"), guided_warning])
        )
    # #4092: tell the client when PFlash shortened its prompt.
    response_headers = {
        **response_headers,
        **prompt_compression_headers(chat_response.metrics),
    }

    # Serialize the response FIRST so a serialization failure surfaces as an
    # error the client sees — not as a "successful inference" we already
    # counted. ``model_dump_json`` can raise; the activation emit below must be
    # reached only when the 2xx body is actually built.
    response: Response
    if _buffer_strict_tool_stream:
        response = StreamingResponse(
            _stream_buffered_chat_response(chat_response, request),
            media_type="text/event-stream",
            headers={**SSE_RESPONSE_HEADERS, **response_headers},
        )
    else:
        response = Response(
            content=chat_response.model_dump_json(exclude_none=True),
            media_type="application/json",
            headers=response_headers or None,
        )

    from rapid_mlx.telemetry import inference as _telemetry_inference

    caller_agent, caller_client = _telemetry_inference.request_caller_headers(
        raw_request
    )
    _telemetry_inference.emit_completed_request(
        model=served_telemetry_id or "<custom>",
        endpoint="/v1/chat/completions",
        caller_agent=caller_agent,
        caller_client=caller_client,
        result="ok",
    )

    return response


async def _stream_buffered_chat_response(
    response: ChatCompletionResponse,
    request: ChatCompletionRequest,
) -> AsyncIterator[str]:
    """Replay a buffered strict turn through the ordinary Chat state machine."""

    choice = response.choices[0]
    message = choice.message
    outputs: list[GenerationOutput] = []

    def append_output(
        text: str,
        channel: str,
        *,
        tool_calls: list[dict] | None = None,
    ) -> None:
        outputs.append(
            GenerationOutput(
                text=text,
                new_text=text,
                channel=channel,
                tool_calls=tool_calls,
                finished=False,
                finish_reason=None,
            )
        )

    if message.reasoning_content:
        append_output(message.reasoning_content, "reasoning")
    if message.content:
        append_output(message.content, "content")
    if message.tool_calls:
        append_output(
            " ",
            "tool_call",
            tool_calls=[
                {
                    "id": tool_call.id,
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                }
                for tool_call in message.tool_calls
            ],
        )
    if not outputs:
        outputs.append(GenerationOutput(text="", new_text="", finished=False))

    terminal = outputs[-1]
    terminal.finished = True
    terminal.finish_reason = choice.finish_reason
    terminal.prompt_tokens = response.usage.prompt_tokens
    terminal.completion_tokens = response.usage.completion_tokens
    if response.metrics is not None:
        terminal.timing_metrics = (
            response.metrics.model_dump(
                exclude_none=True,
                exclude={
                    "speculative_decoding",
                    "prompt_compression",
                    "execution_reference",
                    "execution_host",
                },
            )
            or None
        )
        if response.metrics.execution_host is not None:
            terminal.execution_host = response.metrics.execution_host.model_dump()
        if response.metrics.execution_reference is not None:
            terminal.execution_reference = (
                response.metrics.execution_reference.model_dump(exclude_none=True)
            )
        if response.metrics.prompt_compression is not None:
            terminal.prompt_compression = (
                response.metrics.prompt_compression.model_dump()
            )
    if response.usage.prompt_tokens_details is not None:
        terminal.cached_tokens = response.usage.prompt_tokens_details.cached_tokens
    if (
        response.metrics is not None
        and response.metrics.speculative_decoding is not None
    ):
        terminal.spec_decode_metrics = (
            response.metrics.speculative_decoding.model_dump()
        )

    class _ReplayEngine:
        tokenizer = None

        async def stream_chat(self, **_kwargs):
            for replay_output in outputs:
                yield replay_output

    replay_outcome = [False]
    async for event in stream_chat_completion(
        _ReplayEngine(),
        [],
        request,
        response_id=response.id,
        created=response.created,
        _ok_outcome=replay_outcome,
    ):
        yield event


def _config_for_json_only_output(cfg):
    """Config for a reply whose grammar allows only JSON from the first token.

    Some parsers assume that a reply starts inside a thinking block and would
    file the whole JSON answer under reasoning.
    """
    import copy

    cfg = copy.copy(cfg)
    cfg.reasoning_parser = None
    # The stream postprocessor builds a parser from the name.
    cfg.reasoning_parser_name = None
    return cfg


async def stream_chat_completion(
    engine,
    messages: list,
    request: ChatCompletionRequest,
    *,
    response_id: str | None = None,
    created: int | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
    served_telemetry_id: str | None = None,
    _client_disconnect_state: list[bool] | None = None,
    _ok_outcome: list[bool] | None = None,
    **kwargs,
) -> AsyncIterator[str]:
    """Stream chat completion response.

    Uses StreamingPostProcessor for reasoning/tool/sanitization pipeline.
    SSE formatting stays inline for performance (fast path bypasses Pydantic).

    Args:
        response_id: Optional pre-computed response id (``chatcmpl-…``).
            When provided, all SSE chunks share this id instead of one
            generated fresh here. Used by ``stream_chat_completion_guided``
            on its unconstrained fallback path so the client-visible
            stream stays self-consistent across the guided→unconstrained
            handoff (DeepSeek pr_validate round 5 finding).
        created: Optional pre-computed Unix timestamp. Same rationale.
        _client_disconnect_state: Private route/guard coordination latch.
            True means the consumer disappeared and post-stream recovery must
            not synthesize terminal frames for the dead connection.
        _ok_outcome: Private telemetry hand-off for a wrapper that still has
            to judge the stream (strict post-generation validation). When
            given, a clean end sets ``_ok_outcome[0] = True`` INSTEAD of
            counting ``ok``; the wrapper then counts exactly one outcome.
    """
    from ..service.postprocessor import StreamingPostProcessor

    cfg = get_config()
    if request.continue_final_message and not _continuation_starts_in_thinking(
        request, cfg
    ):
        import copy

        cfg = copy.copy(cfg)
        # Content continuations must not inherit a new turn's implicit thinking.
        cfg.reasoning_parser = None
        cfg.reasoning_parser_name = None
    # The route attaches a schema grammar without tools; it owns the reply from
    # the first token unless a reasoning parser lets the model think first.
    json_only_output = bool(
        request.response_format
        and not request.tools
        and kwargs.get("grammar_logits_processor") is not None
        and (cfg.reasoning_parser is None or _resolve_enable_thinking(request) is False)
    )
    if json_only_output:
        cfg = _config_for_json_only_output(cfg)

    gc_was_enabled = gc.isenabled()
    first_engine_output_task: asyncio.Task | None = None
    admission_task: asyncio.Task | None = None
    if cfg.gc_control and gc_was_enabled:
        gc.disable()

    try:
        if response_id is None:
            response_id = _new_stream_request_id()
        start_time = time.perf_counter()

        # Check if we should include usage in the final chunk
        include_usage = request.stream_options and request.stream_options.include_usage

        # Logprobs configuration.
        #
        # R15 task #311: ``logprobs=true`` alone returns the sampled-
        # token logprob. ``top_logprobs`` only adds the K alternatives
        # field. Pre-fix the gate AND'd both, silently dropping the
        # sampled-token logprob the caller asked for when
        # ``top_logprobs`` was None/0. Mirror the non-streaming branch
        # above: gate on ``logprobs`` alone, extract with
        # ``effective_top_k=max(1, top_logprobs)`` to defend the
        # extractor's ``argpartition`` from a top_k=0 footgun, then
        # strip the synthetic alternatives below.
        want_logprobs = bool(request.logprobs)
        top_k_logprobs = request.top_logprobs or 0
        effective_top_k = max(1, top_k_logprobs)

        def _build_chunk_logprobs(output: GenerationOutput) -> ChoiceLogProbs | None:
            """Build ChoiceLogProbs for a streaming chunk if logprobs requested."""
            if not want_logprobs:
                return None
            entries = _extract_streaming_token_logprobs(
                output, engine.tokenizer, effective_top_k
            )
            if not entries:
                return None
            if top_k_logprobs == 0:
                # OpenAI semantics: ``logprobs=true`` without
                # ``top_logprobs`` returns sampled-token logprob only,
                # no alternatives. Strip the single-element synthetic
                # list we used to drive the extractor.
                for entry in entries:
                    entry.top_logprobs = []
            return ChoiceLogProbs(content=entries)

        # #4925: the postprocessor can hold a token's text back until a later
        # delta resolves possible markup. Keep that token's logprobs with it
        # and release them on the chunk that finally carries the text.
        _held_logprob_entries: list = []

        def _with_held_logprobs(
            logprobs: ChoiceLogProbs | None,
        ) -> ChoiceLogProbs | None:
            if not _held_logprob_entries:
                return logprobs
            entries = _held_logprob_entries + (
                (logprobs.content or []) if logprobs else []
            )
            _held_logprob_entries.clear()
            return ChoiceLogProbs(content=entries)

        # Pre-compute SSE template parts that don't change per-token.
        _sse_created = created if created is not None else int(time.time())
        _model_escaped = json.dumps(_resolve_model_name(request.model))
        _sse_prefix = (
            f'data: {{"id":"{response_id}","object":"chat.completion.chunk",'
            f'"created":{_sse_created},"model":{_model_escaped},'
            f'"choices":[{{"index":0,"delta":{{'
        )
        _sse_suffix = "}}]}\n\n"

        def _fast_sse_chunk(text: str, field: str = "content") -> str:
            """Build SSE chunk JSON directly, bypassing Pydantic serialization.

            r10-B R10-C2 — emit ONLY ``reasoning_content`` on the
            streaming wire. The deprecation-window dup ``reasoning``
            key (added in r7-A R7-H2) is now removed: it was the
            byte-for-byte root cause of R9-CRIT3, where consumers like
            ``openai-agents``'s ``Runner.run_streamed`` walk both
            ``delta.reasoning_content`` AND ``delta.reasoning`` and
            therefore double-counted every reasoning token. The
            OpenAI o1-style spec uses ``reasoning_content`` only;
            there is no ``reasoning`` key on chat-completions deltas.

            R12-FIX-V2 (Vlad r12 MED-2): sanitize ``text`` against
            special-token markup leaks before serializing. This path
            bypasses the pydantic ``ChatCompletionChunkDelta``
            validator that catches the same leak in the
            non-fast-path streaming branch — so it gets the same
            sanitization explicitly. The systematic principle is
            "every user-visible string that originated from a raw
            token decode flows through the same final sanitizer",
            including the streaming hot path.

            Channel-aware since the ``</tool_call>`` content fix: the
            reasoning sanitizer also strips that closer, which is
            correct for a reasoning trace and wrong for ``content``,
            where the token can be exactly what the caller asked the
            model to write.
            """
            _sanitize = (
                sanitize_reasoning_for_stream
                if field == "reasoning_content"
                else sanitize_content_for_stream
            )
            escaped = json.dumps(text if processor.channels_owned else _sanitize(text))
            return f'{_sse_prefix}"{field}":{escaped}{_sse_suffix}'

        # Wire truth for content already delivered before the terminal chunk:
        # the exact SANITIZED bytes the client received, collected at the
        # single content-serialization seam and joined once at the terminal
        # replay check below. Appending to a list and joining once is O(n)
        # regardless of interpreter (str ``+=`` in a loop is not).
        # ``processor.accumulated_text`` is unsuitable (it also holds raw
        # reasoning/parser input).
        _streamed_content_parts: list[str] = []

        def _content_sse_chunk(
            text: str, chunk_logprobs: ChoiceLogProbs | None = None
        ) -> str:
            """Serialize one content delta, preserving requested logprobs."""
            wire_text = (
                text if processor.channels_owned else sanitize_content_for_stream(text)
            )
            _streamed_content_parts.append(wire_text)
            if not want_logprobs:
                return _fast_sse_chunk(wire_text, "content")
            chunk = ChatCompletionChunk(
                id=response_id,
                created=_sse_created,
                model=_resolve_model_name(request.model),
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(content=wire_text),
                        logprobs=chunk_logprobs,
                    )
                ],
            )
            if processor.channels_owned:
                chunk.choices[0].delta.content = wire_text
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        # Start the engine and wait only for scheduler admission before
        # exposing the public request id. Waiting for the first generated
        # output would hide the cancellation identity throughout a slow
        # prefill. Engines that do not implement the notification retain the
        # legacy first-output fallback.
        request_admitted_event = _stream_admission_event()
        kwargs["request_admitted_event"] = request_admitted_event
        from rapid_mlx.telemetry import inference as _telemetry_inference

        engine_stream = _telemetry_inference.emit_failed_on_stream_error(
            engine.stream_chat(messages=messages, is_streaming=True, **kwargs),
            model=served_telemetry_id or "<custom>",
            endpoint="/v1/chat/completions",
            caller_agent=caller_agent,
            caller_client=caller_client,
        )
        engine_output_task = asyncio.create_task(
            cast(Coroutine[Any, Any, Any], anext(engine_stream))
        )
        first_engine_output_task = engine_output_task
        admission_task = asyncio.create_task(request_admitted_event.wait())
        done, _ = await asyncio.wait(
            {engine_output_task, admission_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        first_engine_output = None
        first_output_pending = engine_output_task not in done
        if not first_output_pending:
            try:
                first_engine_output = engine_output_task.result()
            except StopAsyncIteration:
                first_engine_output = None
            request_admitted_event.set()
        if not admission_task.done():
            admission_task.cancel()
            try:
                await admission_task
            except asyncio.CancelledError:
                pass

        # First chunk with role
        if request._local_search_metadata is not None:
            role_chunk = ChatCompletionChunk(
                id=response_id,
                created=_sse_created,
                model=_resolve_model_name(request.model),
                choices=[
                    ChatCompletionChunkChoice(
                        index=0, delta=ChatCompletionChunkDelta(role="assistant")
                    )
                ],
                local_search=request._local_search_metadata,
            )
            _first_sse = f"data: {role_chunk.model_dump_json(exclude_none=True)}\n\n"
        else:
            _first_sse = f'{_sse_prefix}"role":"assistant"{_sse_suffix}'
        if logger.isEnabledFor(logging.INFO):
            logger.info(
                "[SSE-ROLE] assistant (local sources attached)"
                if request._local_search_metadata is not None
                else f"[SSE-ROLE] {_first_sse.strip()[:200]}"
            )
        yield _first_sse

        # Initialize post-processor.
        # request_dict carries `tools` so streaming parsers (qwen3_coder etc.)
        # can do schema-driven type conversion (#171).
        request_dict = (
            request.model_dump(exclude_none=True)
            if hasattr(request, "model_dump")
            else None
        )
        processor = StreamingPostProcessor(
            cfg,
            prompt_thinking_active=(
                _continuation_starts_in_thinking(request, cfg)
                if request.continue_final_message
                else None
            ),
            tools_requested=bool(request.tools),
            # `kwargs` is the **kwargs from this function's signature; the
            # route handler unpacks chat_kwargs (which sets
            # "enable_thinking" when request.enable_thinking is not None
            # or cfg.no_thinking is set). Pulled through as a name so
            # StreamingPostProcessor can short-circuit the reasoning
            # parser when the client explicitly disabled thinking
            # (closes the empty-content streaming bug from PR #208).
            enable_thinking=(
                True
                if _continuation_starts_in_thinking(request, cfg)
                else kwargs.get("enable_thinking")
            ),
            # JSON mode drops text before the first "{" or "[". A grammar-only
            # reply has none, and its root may be a number or a string.
            json_mode=bool(
                request.response_format
                and getattr(request.response_format, "type", "text") != "text"
                and not json_only_output
            ),
            request=request_dict,
            tool_authorization_names=getattr(
                request, "_tool_authorization_names", None
            ),
            # Per-request reasoning cap (upstream vLLM PR #20859 backport).
            # When None the postprocessor is a no-op for the cap path.
            # Suppressed when the generation-time thinking-budget processor
            # (``kwargs["reasoning_budget_logits_processor"]``, set by the chat
            # route into chat_kwargs and unpacked here) owns this request —
            # #558 single mechanism, decision shared with the non-stream path.
            reasoning_max_tokens=_effective_posthoc_reasoning_cap(kwargs, request),
            # LINE① (#558, codex r4 #4): derive gate-engaged from the ACTUALLY
            # installed grammar processor (``reasoning_gate_id is not None``) rather
            # than a threaded flag — this stays self-consistent with the route's
            # disengage paths (the #1 context-window check and the r4 #3 reconcile
            # both ``pop`` the grammar, so a disengaged request reads False here and
            # keeps the load-bearing MiniMax redirect).
            line1_gate_engaged=(
                getattr(
                    kwargs.get("grammar_logits_processor"), "reasoning_gate_id", None
                )
                is not None
            ),
        )
        processor.set_thinking_model(request.model)
        processor.reset()

        # Forced ``tool_choice`` synthetic-prefix replay swallow (PR #716
        # codex r9 BLOCKING #1). When the upstream chat_kwargs builder
        # set ``forced_assistant_prefix`` (the route's
        # ``_forced_tool_call_prefix`` branch), the engine's
        # ``stream_chat`` yields the prefix back as a synthetic first
        # chunk so plain-text consumers see the wire envelope. Seed the
        # postprocessor with the same bytes so it can swallow that
        # synthetic chunk BEFORE the reasoning parser sees it — without
        # this, the prefix bytes route through ``Case-3 → reasoning``
        # in ``BaseThinkingReasoningParser``, polluting
        # ``accumulated_reasoning`` AND risking a raw-byte leak into
        # ``delta.reasoning_content`` on parser variants the MiniMax
        # tool-markup redirect doesn't catch (chunk-boundary splits,
        # future parsers). See ``StreamingPostProcessor.__init__`` for
        # the swallow-buffer state machine. No-op when the prefix is
        # absent.
        processor.seed_forced_assistant_prefix(kwargs.get("forced_assistant_prefix"))

        # Forced-choice content needs a small streaming quarantine: a parser can
        # surface raw ``<tool_call>{...}</tool_call>`` bytes as content before
        # terminal synthesis/schema validation refuses the call (#1508). Hold
        # only marker-like content, while safe prose, reasoning, and parsed tool
        # calls retain normal streaming latency.
        _stream_tool_choice = _normalize_tool_choice_for_grammar(request.tool_choice)
        _buffer_forced_content = bool(
            request.tools
            and _stream_tool_choice
            and _stream_tool_choice.get("mode") in ("required", "named")
        )
        _produced_tool_names: set[str] = set()
        _forced_content_pending: list[tuple[str, ChoiceLogProbs | None]] = []
        _forced_wire_quarantine = False
        _forced_quarantine_tail = ""
        _wire_prefixes = (
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "<function>",
            "</function>",
            "<parameter=",
            "</parameter>",
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>",
            "<｜tool▁sep｜>",
            "<arg_key>",
            "</arg_value>",
            "<minimax:tool_call>",
            "<invoke",
            "</invoke>",
            "<|python_tag|>",
            "<|tool_calls_section_begin|>",
            "[TOOL_CALLS]",
            "[/TOOL_CALLS]",
        )
        _wire_closers = (
            "</tool_call>",
            "</function>",
            "<｜tool▁calls▁end｜>",
            "<｜tool▁call▁end｜>",
            "</arg_value>",
            "</minimax:tool_call>",
            "</invoke>",
            "<|tool_calls_section_end|>",
            "[/TOOL_CALLS]",
        )

        def _may_be_tool_wire(text: str) -> bool:
            if _contains_tool_wire_literal(text):
                return True
            starts = [i for i in (text.rfind("<"), text.rfind("[")) if i >= 0]
            if not starts:
                return False
            suffix = text[max(starts) :]
            return any(
                marker.startswith(suffix) or suffix.startswith(marker)
                for marker in _wire_prefixes
            )

        # Track token counts for usage reporting
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0

        # Buffer the terminal "finish" event so the cross-format fallback in
        # processor.finalize() (#425) gets a chance to recover a missed tool
        # call BEFORE we emit a terminal chunk. Without this buffer the route
        # emits a finish_reason="stop" chunk first and then a separate
        # finish_reason="tool_calls" chunk from the fallback path — spec-
        # compliant clients stop reading at the first finish_reason and
        # silently drop the tool call (#v0.6.63 onboarding sweep finding #3).
        buffered_finish: tuple | None = None
        # R11-A codex r1 HIGH #1: when a streaming ``tool_call`` event
        # also carries the terminal ``finish_reason="tool_calls"`` (the
        # postprocessor stamps it inline on the final engine chunk —
        # see ``StreamingPostProcessor.process_chunk`` tool-call emit
        # sites), we must NOT also fall through to the R11-V2 synthetic
        # finish branch below or the wire ends up with TWO terminal
        # finish chunks. Track inline emission here.
        inline_terminal_finish_emitted = False

        # D-STOP-THINK codex round-6 BLOCKING (PR #799):
        # accumulate ``output.matched_stop`` from streamed chunks so the
        # post-loop ``_rescue_silent_drop_from_reasoning`` call below sees
        # the prompt-injected user stop string even when the SAMPLER
        # surfaced it on a non-finish chunk (i.e. ``finish_event.matched_stop``
        # is ``None`` but an earlier ``output`` carried the value). Mirrors
        # the same accumulator in ``routes/responses.py:452/602``. Without
        # this, prompt-injected stop-mid-think streams look like
        # ``matched_stop=None`` and the silent-drop rescue would still
        # leak the reasoning trace into ``delta.content`` — the exact
        # D-STOP-THINK leak this PR is supposed to gate at the parser
        # boundary.
        stream_matched_stop: str | None = None
        # Sticky evidence that the parser's answer boundary was streamed
        # (#5996). Only a marker-length tail is kept between chunks so a
        # marker split across delta chunks is still found.
        stream_answer_started = False
        stream_raw_tail = ""
        _rp_for_marker = processor.reasoning_parser
        stream_answer_marker = getattr(
            _rp_for_marker, "answer_start_str", None
        ) or getattr(_rp_for_marker, "reasoning_end_str", None)
        if not isinstance(stream_answer_marker, str) or not stream_answer_marker:
            stream_answer_marker = None

        # Stream content — PostProcessor handles reasoning/tool/sanitize.
        # ``is_streaming=True`` is consumed by DiffusionEngine to disable
        # the gemma4 wire-marker carve-out in ``skip_special_token_ids``:
        # this path forwards each chunk as an SSE delta without running
        # the tool parser, so any markers left in by the carve-out would
        # surface as raw ``<|tool_call>`` wire text in ``delta.content``
        # to the client (pr_validate #558 r8 BLOCKING #2). Engines whose
        # ``stream_chat`` doesn't know the kwarg swallow it via the
        # ``**kwargs`` tail on ``BaseEngine.stream_chat`` — no behavior
        # change for BatchedEngine which uses its own special-token
        # handling.
        async def _primed_engine_outputs():
            nonlocal first_engine_output
            if first_output_pending:
                try:
                    first_engine_output = await engine_output_task
                except StopAsyncIteration:
                    first_engine_output = None
            if first_engine_output is not None:
                yield first_engine_output
            async for output in engine_stream:
                yield output

        async for output in _primed_engine_outputs():
            if hasattr(output, "prompt_tokens") and output.prompt_tokens:
                prompt_tokens = output.prompt_tokens
            if hasattr(output, "completion_tokens") and output.completion_tokens:
                completion_tokens = output.completion_tokens
            _window_error = context_window_exhausted(
                engine,
                prompt_tokens,
                completion_tokens,
                getattr(output, "finish_reason", None),
            )
            if _window_error is not None:
                yield (
                    "event: chat.completion.error\ndata: "
                    + json.dumps(_window_error.detail, separators=(",", ":"))
                    + "\n\n"
                )
                yield "data: [DONE]\n\n"
                return
            # ``cached_tokens`` is a single per-request value (the
            # prefix-cache hit count set once when the request is
            # scheduled), so re-reading it on every chunk just
            # re-stamps the same value; the guard mirrors the
            # ``prompt_tokens`` branch above for ad-hoc engines that
            # don't carry the field.
            if hasattr(output, "cached_tokens") and output.cached_tokens:
                cached_tokens = output.cached_tokens

            # D-STOP-THINK codex round-6 BLOCKING accumulator (PR #799).
            # Capture the last non-empty ``matched_stop`` we see across
            # streamed chunks. The sampler stamps ``matched_stop`` on
            # whichever chunk crossed the stop boundary; the buffered
            # ``finish_event`` often arrives without it because the
            # post-processor splits finish from data. Mirrors
            # ``routes/responses.py:602``.
            _chunk_matched_stop = getattr(output, "matched_stop", None)
            if _chunk_matched_stop:
                stream_matched_stop = _chunk_matched_stop
            _raw_chunk = output.raw_text or output.text
            if _raw_chunk and stream_answer_marker and not stream_answer_started:
                _probe = stream_raw_tail + _raw_chunk
                stream_answer_started = stream_answer_marker in _probe
                stream_raw_tail = _probe[-(len(stream_answer_marker) - 1) :]

            _consumed_before = processor.content_consumed
            _chunk_events = processor.process_chunk(output)
            # A token whose text was held or stripped by the content
            # hold-back reports its logprobs on the chunk that completes
            # its text (or the terminal chunk), never before.
            _defer_logprobs = (
                want_logprobs
                and processor.content_consumed != _consumed_before
                and not any(e.type == "finish" for e in _chunk_events)
                and (
                    processor.content_held
                    or not any(e.type == "content" for e in _chunk_events)
                )
            )
            if _defer_logprobs:
                _held_logprobs = _build_chunk_logprobs(output)
                if _held_logprobs and _held_logprobs.content:
                    _held_logprob_entries.extend(_held_logprobs.content)
            # Each output's logprobs ride on exactly one content chunk.
            _output_logprobs_pending = want_logprobs and not _defer_logprobs
            for event in _chunk_events:
                if event.type == "content":
                    if (
                        event.released_held
                        and not _defer_logprobs
                        and processor.content_consumed == _consumed_before
                    ):
                        # #4957: text released ahead of a structured tool
                        # call carries only the held tokens' logprobs unless
                        # this output's own text is part of it. (Deferral
                        # needs this output to have fed the hold-back, so
                        # it never applies here; the guard keeps it explicit.)
                        _event_logprobs = (
                            _with_held_logprobs(None) if want_logprobs else None
                        )
                    else:
                        _event_logprobs = (
                            _with_held_logprobs(_build_chunk_logprobs(output))
                            if _output_logprobs_pending
                            else None
                        )
                        _output_logprobs_pending = False
                    if _buffer_forced_content:
                        if _forced_wire_quarantine:
                            # A channel boundary bisected marker-shaped content.
                            # Discard content until its closer arrives; otherwise
                            # dropping only the opener would leak the following
                            # JSON payload as plain assistant text.
                            _forced_quarantine_tail = (
                                _forced_quarantine_tail + event.content
                            )[-256:]
                            if any(
                                closer in _forced_quarantine_tail
                                for closer in _wire_closers
                            ):
                                _forced_wire_quarantine = False
                                _forced_quarantine_tail = ""
                            continue
                        if _forced_content_pending or _may_be_tool_wire(event.content):
                            _forced_content_pending.append(
                                (event.content, _event_logprobs)
                            )
                            _pending_raw = "".join(
                                text for text, _ in _forced_content_pending
                            )
                            if _contains_structural_tool_wire_leak(_pending_raw):
                                _clean_pending = _scrub_visible_tool_wire_leaks(
                                    _pending_raw
                                )
                                _forced_content_pending.clear()
                                if _clean_pending:
                                    yield _content_sse_chunk(_clean_pending, None)
                            elif not _may_be_tool_wire(_pending_raw):
                                # A partial candidate diverged into ordinary
                                # prose (e.g. ``<funx``): replay every held byte.
                                for _text, _logprobs in _forced_content_pending:
                                    if _text:
                                        yield _content_sse_chunk(_text, _logprobs)
                                _forced_content_pending.clear()
                        else:
                            yield _content_sse_chunk(event.content, _event_logprobs)
                    else:
                        yield _content_sse_chunk(event.content, _event_logprobs)

                elif event.type == "reasoning":
                    if _forced_content_pending:
                        # A channel boundary makes later content non-contiguous.
                        # Fail closed on the ambiguous marker-shaped fragment so
                        # it cannot be spliced around this reasoning event.
                        _forced_content_pending.clear()
                        _forced_wire_quarantine = True
                    yield _fast_sse_chunk(event.reasoning, "reasoning_content")

                elif event.type == "tool_call":
                    # r7-A R7-H1: streaming-lane parity with the
                    # non-stream chat path. The same
                    # ``normalize_ui_tars_chat_tool_call_arguments``
                    # helper runs here so per-delta tool_call
                    # arguments emit the OpenAI Computer-Use spec
                    # keys (``coordinate`` / ``path``) instead of the
                    # parser-native ``point``. Gated on
                    # ``function.name == "computer"`` inside the helper.
                    _normalized_tcs = _normalize_ui_tars_tcs_for_chat(event.tool_calls)
                    _produced_tool_names.update(
                        tc["function"]["name"]
                        for tc in (_normalized_tcs or [])
                        if tc.get("function", {}).get("name")
                    )
                    chunk = ChatCompletionChunk(
                        id=response_id,
                        created=_sse_created,
                        model=_resolve_model_name(request.model),
                        choices=[
                            ChatCompletionChunkChoice(
                                delta=ChatCompletionChunkDelta(
                                    tool_calls=_normalized_tcs,
                                ),
                                finish_reason=event.finish_reason,
                            )
                        ],
                        # Usage placement (OpenAI streaming spec, D-SSE-USAGE):
                        # ``usage`` MUST appear ONLY when the caller opted
                        # in via ``stream_options.include_usage=true``,
                        # and then ONLY in the dedicated trailing chunk
                        # (this finish chunk carries ``null`` so it
                        # serializes as ``"usage": null`` per spec). When
                        # ``include_usage`` is false / unset, the field
                        # is omitted from every chunk — LangChain /
                        # AI-SDK / vercel-ai-stream parsers double-count
                        # token totals when usage shows up unexpectedly.
                        usage=None,
                        metrics=(
                            _build_response_metrics(output)
                            if event.finish_reason is not None
                            else None
                        ),
                    )
                    _tc_sse = f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                    # Dogfood F-R2-05 + codex r5 NIT #3: previously
                    # emitted at INFO, which leaked user-action coords
                    # + tool_call JSON into the server log on every
                    # Computer-Use turn (UI-TARS, Anthropic computer
                    # tool, etc.). Now DEBUG, AND redacted: log only
                    # the chunk metadata (tool_call count + finish
                    # reason), never the raw ``arguments`` JSON.
                    # Operators who need full payloads can capture
                    # the wire stream upstream; the application log
                    # should not be a covert PII channel.
                    _tc_count = len(event.tool_calls or [])
                    _tc_finish = event.finish_reason or "-"
                    logger.debug(
                        "[SSE-TC] tool_calls.count=%d finish_reason=%s",
                        _tc_count,
                        _tc_finish,
                    )
                    # R11-A codex r1 HIGH #1: latch on an inline
                    # terminal finish (postprocessor stamps
                    # ``finish_reason="tool_calls"`` on the tool_call
                    # event for the final engine chunk). Prevents the
                    # post-loop R11-V2 synthetic-finish branch from
                    # firing a SECOND terminal chunk with
                    # ``finish_reason="stop"`` — spec-compliant clients
                    # would stop at the first reason and silently drop
                    # the tool call, or — worse — process both and
                    # double-emit the turn end.
                    if event.finish_reason is not None:
                        inline_terminal_finish_emitted = True
                    if _forced_content_pending:
                        # A parsed tool call confirms the held marker-like bytes
                        # were transport, not assistant prose.
                        _forced_content_pending.clear()
                    _forced_wire_quarantine = False
                    _forced_quarantine_tail = ""
                    yield _tc_sse

                elif event.type == "finish":
                    # Defer emission: finalize() (below) may recover a
                    # missed tool call via cross-format fallback. If it
                    # does, we must merge the recovered tool_calls into
                    # this single terminal chunk and re-stamp the
                    # finish_reason as "tool_calls" — not emit two
                    # contradictory finish chunks.
                    buffered_finish = (event, output)

        # A confirmed disconnect needs scheduler cleanup, not a synthetic
        # terminal frame for a socket that no longer exists.  Some engines
        # intentionally swallow the cancellation used by the guard and expose
        # it here as ordinary exhaustion, so cancellation alone is not enough
        # to distinguish this path.
        if _client_disconnect_state and _client_disconnect_state[0]:
            return

        if buffered_finish is not None and is_cancellation_finish_reason(
            buffered_finish[1].finish_reason
        ):
            return

        # Fallback tool call detection (post-stream). Collect ALL fallback
        # tool_call events before emitting; they get merged into the
        # buffered finish chunk so the stream produces exactly one
        # terminal chunk with one finish_reason (OpenAI spec).
        # ``content`` events from finalize() carry prefix-held bytes
        # released by the parser (codex round-3 CRITICAL): the
        # streaming parser holds back partial tool-call sentinels
        # (``<``, ``<|``, ``<func``...) so per-char streaming doesn't
        # leak them as content before the full opener arrives. When
        # the stream ends with held bytes still buffered AND no tool
        # call ever fired, the postprocessor releases them — accumulate
        # here and merge into the terminal chunk's content so the user
        # doesn't see a truncated reply (codex round-4 CRITICAL).
        fallback_tool_calls: list = []
        finalize_content_parts: list[str] = []
        finalize_reasoning_parts: list[str] = []
        for event in processor.finalize():
            if event.type == "tool_call":
                # r7-A R7-H1: normalize before append so terminal-merge
                # + synthetic-fallback emit sites don't need to know
                # about the UI-TARS spec-key contract.
                fallback_tool_calls.extend(
                    _normalize_ui_tars_tcs_for_chat(event.tool_calls) or []
                )
            elif event.type == "content" and event.content:
                finalize_content_parts.append(event.content)
            elif event.type == "reasoning" and event.reasoning:
                finalize_reasoning_parts.append(event.reasoning)
        finalize_content = "".join(finalize_content_parts)
        if finalize_reasoning_parts:
            finalize_reasoning = "".join(finalize_reasoning_parts)
            if buffered_finish is not None:
                from dataclasses import replace as _replace_finish

                finish_event, finish_output = buffered_finish
                buffered_finish = (
                    _replace_finish(
                        finish_event,
                        reasoning=(finish_event.reasoning or "") + finalize_reasoning,
                    ),
                    finish_output,
                )
            else:
                yield _fast_sse_chunk(finalize_reasoning, "reasoning_content")

        # #447 streaming-parity synthesis (2026-06-26). The non-stream
        # chat path at chat.py:~3147 / ~3215 falls back to
        # ``_synthesize_forced_tool_call`` when a forced ``tool_choice``
        # (``"required"`` with a single tool, or
        # ``{"type":"function","function":{"name":...}}``) finishes
        # without the parser surfacing any tool_call — restoring the
        # OpenAI "tool_call guaranteed" contract symmetry with
        # channel-routed paths (harmony / gemma4). The streaming path
        # previously had no equivalent: a qwen3-family model emitting
        # the Nemotron-shape ``<tool_call><function=NAME>...</function>
        # </tool_call>`` body under a hermes JSON-shape
        # ``forced_assistant_prefix`` (``<tool_call>\n{"name":...,
        # "arguments": ``) produces a hybrid wire shape that neither
        # the streaming nor the cross-format extract path can parse,
        # and ``stream=true`` finishes with zero ``tool_call`` deltas
        # plus ``finish_reason="stop"``. The non-stream branch synth-
        # recovers; the stream branch left clients with an empty turn
        # (rapid-desktop#447).
        #
        # Gating identical to the non-stream synthesis at chat.py:~3197 /
        # ~3207: forced choice + the target function is the sole
        # submitted tool (``required`` + 1-tool collapses unambiguously)
        # OR a named function is explicitly pinned AND the pinned name
        # is in ``request.tools`` (defense-in-depth from PR #675 codex
        # r1). The synth fires ONLY when:
        #
        # (a) No ``delta.tool_calls`` chunk reached the wire AND
        #     ``finalize()`` recovered nothing — the wire-truth
        #     ``_tool_calls_emitted_to_wire`` counter + the empty
        #     ``fallback_tool_calls`` together pin the
        #     "zero-tool-calls-shipped" state.
        #
        # (b) The PARSER also did not detect any tool-call shape at all
        #     (``processor.tool_calls_detected is False``). Mirrors the
        #     non-stream ``not _names`` predicate. Codex r1 MAJOR #1
        #     (PR #948 review): without this guard, the synth would
        #     silently REPLACE the model's intended call when the parser
        #     saw a different tool that the forced-``tool_choice`` /
        #     parallel-cap filter dropped (``tool_calls_detected=True``,
        #     ``_tool_calls_emitted_to_wire=0``). The non-stream path
        #     treats "model called a different tool than the pinned
        #     target" as the ``_mismatched`` 422 case, NOT as a synth
        #     trigger — it surfaces the conflict instead of fabricating
        #     a call the model didn't make. Keep streaming aligned.
        if (
            not fallback_tool_calls
            and processor._tool_calls_emitted_to_wire == 0
            and request.tools
            and request.tool_choice is not None
        ):
            _synth_target: str | None = None
            if _stream_tool_choice and _stream_tool_choice.get("mode") == "named":
                _pinned = _stream_tool_choice.get("name")
                _submitted = {
                    t.function.get("name")
                    for t in request.tools
                    if getattr(t, "type", None) == "function"
                }
                if _pinned and _pinned in _submitted:
                    _synth_target = _pinned
            elif (
                _stream_tool_choice
                and _stream_tool_choice.get("mode") == "required"
                and len(request.tools) == 1
            ):
                _synth_target = request.tools[0].function.get("name")
            if _synth_target:
                _raw_text = (
                    processor.tool_accumulated_text or processor.accumulated_text or ""
                )
            if _synth_target and processor.tool_calls_detected:
                # Detected-but-unemitted (codex r1 MAJOR on PR #948 kept
                # this OFF unconditionally): the parser saw a tool-call
                # shape but shipped zero deltas. When the wire text names
                # a DIFFERENT tool, synthesizing would silently replace
                # the model's intended call — keep refusing (mirrors the
                # non-stream ``_mismatched`` 422). But when the wire
                # names exactly the PINNED target, the model attempted
                # THE forced call with an unusable body (dogfood
                # 2026-08-12: hermes ``"arguments": 1`` on 35B streams
                # zero deltas) — synthesis then REPAIRS the same call,
                # matching the non-stream arguments-repair path.
                # Decode names from the tool-call ENVELOPES rather than
                # regexing raw text: JSON decoding handles escaped
                # names (codex r2 — a regex over literals could be
                # evaded), and prose outside envelopes can no longer
                # contribute matches. EXACTLY ONE envelope naming the
                # target is required: synthesis emits a single call, so
                # multiple attempted envelopes would silently collapse
                # into one (codex r4); anything undecodable or
                # differently-named refuses (the conservative pre-fix
                # behavior).
                _wire_names = _wire_envelope_names(_raw_text or "")
                if len(_wire_names or []) != 1 or _wire_names[0] != _synth_target:
                    _synth_target = None
            if _synth_target:
                _synth_call = _synthesize_forced_tool_call(
                    _synth_target,
                    raw_text=_raw_text,
                    tools=request.tools,
                )
                # #1256: on the streaming surface headers are already on the
                # wire so we cannot 422 mid-flight. If the synthesised call's
                # arguments fail the target tool's schema, DON'T fabricate it —
                # leave ``fallback_tool_calls`` empty. The terminal gate below
                # reports a forced-choice error even when generation hit ``length``;
                # never ship a broken call that the client might execute.
                _synth_err = _forced_synth_schema_error(
                    _synth_target, _synth_call.function.arguments, request.tools
                )
                if _synth_err:
                    logger.warning(
                        "[SSE-FORCED-SYNTH-#1256] refusing to synthesize a "
                        "schema-invalid forced call to %r: %s; "
                        "no fabricated tool_call will be emitted.",
                        _synth_target,
                        _synth_err,
                    )
                else:
                    # Convert the ``ToolCall`` pydantic object into the
                    # streaming-shape dict the terminal-merge path expects
                    # (``{"index","id","type","function":{"name","arguments"}}``)
                    # so it serializes identically to the parser-emitted
                    # deltas. ``index=0`` is the canonical singleton-call
                    # index used elsewhere in the streaming postprocessor.
                    fallback_tool_calls.append(
                        {
                            "index": 0,
                            "id": _synth_call.id,
                            "type": "function",
                            "function": {
                                "name": _synth_call.function.name,
                                "arguments": _synth_call.function.arguments,
                            },
                        }
                    )
                    # Codex r1 NIT #1 (PR #948): bump the wire-truth counter
                    # so the PR #859 "finish_reason=tool_calls ⇒ ≥1 tool_call
                    # delta on the wire" invariant holds — the terminal merge
                    # at chat.py:~4280 IS about to emit a ``delta.tool_calls``
                    # chunk for this synth, so the counter must reflect that
                    # for any downstream gate / log that reads it.
                    processor._tool_calls_emitted_to_wire += 1
                    logger.info(
                        "[SSE-FORCED-SYNTH-#447] forced tool_choice produced no "
                        "tool_call deltas; synthesizing terminal call to %r "
                        "(args recovered from raw text where possible) to honor "
                        "the OpenAI tool_call-guaranteed contract — mirrors the "
                        "non-stream synthesis path.",
                        _synth_target,
                    )

        # Finish/finalize content is the last contiguous content segment. Join
        # it to any quarantined marker prefix so a wire span split at stream end
        # is inspected as one logical content stream, then consume it here to
        # avoid a second copy in the terminal chunk.
        _forced_terminal_content_consumed = False
        if _buffer_forced_content:
            _finish_held = ""
            if buffered_finish is not None:
                _finish_held = buffered_finish[0].content or ""
            _terminal_held = _finish_held + finalize_content
            if _forced_wire_quarantine:
                # The stream ended inside a quarantined wire fragment. Its
                # remaining bytes are transport residue, never visible content.
                _forced_terminal_content_consumed = bool(_terminal_held)
                _forced_content_pending.clear()
            elif _forced_content_pending or _may_be_tool_wire(_terminal_held):
                _forced_terminal_content_consumed = True
                _forced_content_pending.append((_terminal_held, None))
                _pending_raw = "".join(text for text, _ in _forced_content_pending)
                _produced_tool_names.update(
                    tc["function"]["name"] for tc in fallback_tool_calls
                )
                _xml_cleaned = _strip_truncated_forced_xml_call(
                    _pending_raw, _produced_tool_names
                )
                if _xml_cleaned != _pending_raw:
                    if _xml_cleaned:
                        yield _content_sse_chunk(_xml_cleaned, None)
                elif (
                    buffered_finish is not None
                    and buffered_finish[0].finish_reason == "length"
                    and re.fullmatch(
                        r"<tool_call>\n<function=[^<>\s]+>\n",
                        kwargs.get("forced_assistant_prefix") or "",
                    )
                    and _pending_raw.strip()
                    and (
                        "<parameter=".startswith(_pending_raw.strip())
                        or _pending_raw.lstrip().startswith("<parameter=")
                    )
                ):
                    # The XML prefill was swallowed upstream; a one-token
                    # continuation can leave only '<'. Do not replay that
                    # parameter-header prefix as prose at the budget boundary.
                    # This prefix is server-generated, so it establishes wire
                    # context even when schema validation refuses synthesis
                    # and no produced tool name is available as evidence.
                    _final_content = ""
                elif _contains_structural_tool_wire_leak(
                    _pending_raw, allow_truncated=True
                ):
                    _final_content = _scrub_visible_tool_wire_leaks(
                        _pending_raw, allow_truncated=True
                    )
                    if _final_content:
                        yield _content_sse_chunk(_final_content, None)
                else:
                    # No payload-bearing structure materialized by stream end:
                    # preserve literal marker documentation and partial prose.
                    for _text, _logprobs in _forced_content_pending:
                        if not _text:
                            continue
                        yield _content_sse_chunk(_text, _logprobs)
                _forced_content_pending.clear()

        # Required/named requests must never report a successful stop after
        # dropping every call. Headers are already sent, so signal a stream
        # error rather than fabricating arguments.
        # #4432 exempted ``length`` to preserve token-limit results. With zero
        # calls after synthesis, that exemption silently loses a forced turn
        # while non-stream returns 422. Truncation must also error here; calls
        # already emitted/recovered bypass this gate, and schema-valid synthesis
        # above still returns a call just as non-stream does.
        if (
            _stream_tool_choice
            and _stream_tool_choice.get("mode") in {"required", "named"}
            and processor._tool_calls_emitted_to_wire == 0
            and not fallback_tool_calls
        ):
            error = {
                "error": {
                    "message": "Forced tool choice produced no valid tool call.",
                    "type": "server_error",
                    "code": "tool_choice_violation",
                }
            }
            yield f"data: {json.dumps(error)}\n\n"
            yield "data: [DONE]\n\n"
            from rapid_mlx.telemetry import inference as _telemetry_inference

            _telemetry_inference.emit_completed_request(
                model=served_telemetry_id or "<custom>",
                endpoint="/v1/chat/completions",
                caller_agent=caller_agent,
                caller_client=caller_client,
                result="failed",
                error_class="output_contract_unmet",
            )
            return

        # Emit the terminal chunk. Three cases:
        #   (a) Streaming parser already emitted tool_calls during the
        #       loop → buffered_finish preserves length or reports tool_calls
        #       for any other finish. Emit as-is when there is no fallback.
        #   (b) Streaming parser missed the call but finalize() recovered
        #       it via cross-format fallback → merge tool_calls into the
        #       buffered finish and upgrade any non-length finish to tool_calls.
        #   (c) No tool calls at all → emit the buffered finish unchanged.
        if buffered_finish is not None:
            finish_event, finish_output = buffered_finish
            if fallback_tool_calls:
                logger.info(
                    "[SSE-FALLBACK-TC-MERGED] merging %d recovered tool_call(s) "
                    "into terminal chunk",
                    len(fallback_tool_calls),
                )
            # Merge any released prefix-held content into the terminal
            # chunk's delta.content (codex round-4 CRITICAL). Concatenate
            # to whatever the finish event already carries — the
            # finish_event.content path is normally None for non-tool
            # plain-text streams (deltas already drained content during
            # the loop), so this typically just adds the held suffix.
            finish_content = finish_event.content or ""
            streamed_content = "".join(_streamed_content_parts)
            # Issue #1709: the terminal chunk can replay the WHOLE answer that
            # was already emitted as content deltas during the loop. Two
            # channels do it: some parsers attach a cumulative snapshot to
            # ``finish_event.content``; and — the manifestation seen with
            # ``--enable-auto-tool-choice --tool-call-parser auto`` on a
            # reasoning model — the end-of-stream ``flush_held_content`` in
            # ``StreamingPostProcessor.finalize`` returns the ENTIRE content
            # buffer, because the auto parser's emitted-length counter
            # (``_content_emitted_len``) is only advanced on its streaming
            # path, which a reasoning parser bypasses. Both duplicate the
            # wire.
            #
            # Detect the replay by AFFIRMATIVE PROVENANCE, not content equality
            # alone (codex): require the parser's clean content buffer
            # (``tool_accumulated_text``) to exist AND, sanitized, equal the
            # wire content already streamed. That proves it was fully emitted
            # with no un-streamed tail, so a terminal payload re-streaming it is
            # a cumulative snapshot. Both operands are sanitized, matching the
            # per-delta sanitization the wire content already carries. A genuine
            # parser-held suffix — streamed ``"ha"`` with buffer ``"haha"``,
            # releasing a held ``"ha"`` → ``"haha"`` — has a sanitized buffer
            # LONGER than the wire, fails this check, and is left untouched. An
            # empty/absent buffer is NOT taken as evidence of a replay: with no
            # tool parser there is no hold-back mechanism to have withheld a
            # tail, but there is also no affirmative proof, so we leave the
            # terminal content alone rather than risk suppressing a real tail.
            content_buffer = getattr(processor, "tool_accumulated_text", "") or ""
            _content_fully_streamed = (
                bool(streamed_content)
                and bool(content_buffer)
                and sanitize_content_for_stream(content_buffer) == streamed_content
            )
            if (
                _content_fully_streamed
                and sanitize_content_for_stream(finish_content + finalize_content)
                == streamed_content
            ):
                # The buffer was fully streamed (no un-emitted tail) AND the
                # COMBINED terminal payload re-streams exactly that wire
                # content — a cumulative snapshot, whether it arrived on
                # ``finish_event.content``, the finalize flush, or split across
                # both fields. Drop the whole replay.
                finish_content = ""
                finalize_content = ""
            terminal_content = (
                ""
                if _forced_terminal_content_consumed
                else finish_content + finalize_content
            )

            # Issue #569 streaming rescue: if NOTHING was streamed as
            # ``content`` across the whole turn AND no ``tool_calls``
            # fired AND the model produced reasoning, surface the
            # accumulated reasoning trace as ``content`` in the
            # terminal chunk. Mirrors the non-streaming rescue in
            # ``_rescue_silent_drop_from_reasoning`` so streaming
            # clients (Cline, Cursor, Codex CLI) reading the
            # assembled ``content`` stream don't end the turn on an
            # empty buffer when gemma-4 (etc.) got stuck inside
            # ``<|channel>thought\n…`` and never emitted any closer
            # / final / tool call. Per-delta ``reasoning_content``
            # chunks have already been sent during the loop; this
            # adds a NEW ``content`` chunk at the end (duplication of
            # the same text across the two channels is the lesser
            # evil vs. a silently empty content stream).
            #
            # Codex round-2 BLOCKING on #676: gate on the SAME
            # ``_is_structured_output_requested`` predicate as the
            # non-streaming path (chat.py:~1283). Without this, a
            # ``stream=true`` request with
            # ``response_format={"type": "json_object"|"json_schema"}``
            # would still receive reasoning prose in
            # ``delta.content`` despite the non-streaming path
            # explicitly suppressing exactly that. Structured-output
            # clients expect validated JSON or the existing empty
            # path so they can retry — never surprise prose.
            #
            # Codex round-3 BLOCKING on #676: route the streaming
            # rescue through ``_rescue_silent_drop_from_reasoning``
            # instead of promoting ``processor.accumulated_reasoning``
            # directly. The previous direct-promotion branch bypassed
            # the helper's whitespace guard, so a reasoning-only
            # stream of ``"   \n"`` would emit a semantically empty
            # ``delta.content`` while non-streaming correctly
            # suppressed it. Funneling both paths through the same
            # helper means the predicate (whitespace + content
            # presence + tool-call absence) is defined ONCE and the
            # two paths cannot drift. The structured-output gate
            # stays here at the call site (parallel to non-streaming
            # at chat.py:~1285), because it depends on per-request
            # ``response_format`` which the rescue helper has no
            # access to.
            already_streamed_content = bool(processor.accumulated_text)
            visible_content_streamed = bool(streamed_content.strip())
            has_any_tool_calls = bool(fallback_tool_calls) or (
                finish_event.finish_reason == "tool_calls"
            )
            structured_output_requested = _is_structured_output_requested(
                request.response_format
            )
            rejected_only_tool_call = processor.undeclared_tool_dropped
            if (
                not processor.channels_owned
                and not already_streamed_content
                and not has_any_tool_calls
                and not structured_output_requested
                and not rejected_only_tool_call
            ):
                # Pass ``terminal_content or None`` so the helper
                # sees the same "empty vs whitespace vs real"
                # distinction the non-streaming path does. Pass
                # ``None`` for ``tool_calls`` because we've already
                # checked ``has_any_tool_calls`` above — the helper's
                # tool-call branch would never fire here regardless,
                # but keeping the call symmetric with non-streaming
                # is the point.
                # Codex r3 P1: streaming rescue must skip the
                # truncated-``<think>`` case. The streaming reasoning
                # parser consumes the literal ``<think>`` token as a
                # state transition, so ``accumulated_reasoning`` never
                # carries it — but the parser's ``_saw_any_tag`` flag
                # records that a ``<think>``/``</think>`` boundary was
                # crossed. When the model truncated mid-thought
                # (``finish_reason="length"`` AND the parser saw the
                # opener AND never saw the closer), the reasoning
                # trace is NOT the final answer and promoting it to
                # ``content`` re-introduces the leak the non-streaming
                # gate now suppresses. Synthesise a ``raw_text`` with
                # an unclosed ``<think>`` opener so the rescue's
                # existing finish=length-with-unclosed-think gate
                # fires uniformly across both paths.
                rp = processor.reasoning_parser
                saw_open_no_close = bool(
                    rp
                    and getattr(rp, "_saw_any_tag", False)
                    and "</think>"
                    not in (
                        processor.accumulated_reasoning + processor.accumulated_text
                    )
                )
                # D-HARMONY-LEAK (2026-06-21): harmony-streaming mirror
                # of the truncated-``<think>`` synthetic raw above. On
                # gpt-oss / Harmony streaming, the engine token-routes
                # via ``OutputRouter`` so ``output.channel="reasoning"``
                # arrives in the postprocessor pre-split — the literal
                # ``<|channel|>analysis<|message|>`` opener is consumed
                # as a state transition by ``HarmonyStreamingRouter``
                # and never lands in ``accumulated_reasoning``. The
                # streaming counterpart of the bug: when generation
                # cuts short before a final channel emerges (max_tokens
                # mid-analysis OR a stop string matching mid-analysis),
                # ``accumulated_text`` stays empty and the rescue would
                # promote the analysis trace to ``delta.content`` —
                # shipping byte-identical content + reasoning_content
                # to the client. Synthesise a harmony-marked raw_text
                # so the helper's new harmony-shape gate (analysis
                # marker present, final marker absent) fires uniformly
                # across both the streaming and non-streaming surfaces.
                # Gated on the parser type so the synthetic only fires
                # for Harmony — gemma-4 / qwen families still rely on
                # their existing rescue paths.
                #
                # Codex r1 BLOCKING #2: the empty-content + non-empty-
                # reasoning shape ALSO matches a tool-call-only stream
                # where the parallel-tool-calls cap dropped every
                # commentary entry (``tool_calls_detected=True`` set on
                # the cap-exhaust path but ``fallback_tool_calls`` may
                # arrive empty and ``finish_event.finish_reason`` may
                # be something other than ``"tool_calls"`` on the
                # router-cap path before the buffered-finish gate
                # fires). Plumb ``processor.tool_calls_detected``
                # through so a commentary-call stream is not
                # misclassified as analysis-without-final and
                # accidentally suppressed via the harmony gate —
                # tool-call-only responses legitimately ship
                # ``content=None`` per the OpenAI spec and the gate
                # would only change zero-byte output here, but
                # honouring the explicit channel signal keeps the
                # synthetic_raw discrimination accurate.
                harmony_cut_short = _is_harmony_cut_short_stream(
                    rp,
                    processor.accumulated_reasoning,
                    processor.accumulated_text,
                    processor.tool_calls_detected,
                )
                if harmony_cut_short:
                    synthetic_raw = (
                        "<|channel|>analysis<|message|>"
                        + processor.accumulated_reasoning
                    )
                elif saw_open_no_close:
                    synthetic_raw = "<think>" + processor.accumulated_reasoning
                else:
                    synthetic_raw = processor.accumulated_reasoning or ""
                # PR #715 bundle, fuzz finding C: streaming Case-4
                # mirror of the non-streaming detection. When the
                # parser never saw a ``<think>``/``</think>`` token
                # (``_saw_any_tag`` False) BUT routed everything into
                # reasoning (accumulated_text empty, accumulated_reasoning
                # non-empty) AND a parser is wired, the streamer's
                # Case-3 fallback ("no tags seen yet → reasoning") IS
                # firing — analogous to the non-streaming Case-4
                # blanking. Suppress the rescue on length-truncated
                # streams in that state too.
                reasoning_is_case4_stream = bool(
                    rp
                    and not getattr(rp, "_saw_any_tag", False)
                    and processor.accumulated_reasoning
                    and not processor.accumulated_text
                )
                # D-STOP-THINK codex round-5 BLOCKING (PR #799):
                # compute ``prompt_thinking_active`` for the streaming
                # rescue too — mirrors the non-streaming gate. The
                # streaming function doesn't have ``resolved_thinking``
                # in scope (it's a separate function from the
                # non-streaming caller), so re-resolve here from the
                # request.
                #
                # Codex round-9 BLOCKING (PR #799): use the SHARED
                # ``_should_start_in_thinking`` predicate from
                # ``service.helpers`` instead of inlining the substring
                # check. Single source of truth — drift across the
                # non-streaming and streaming paths is impossible by
                # construction.
                _stream_resolved_thinking = _resolve_enable_thinking(request)
                _chat_template_str_stream = ""
                _tok_stream = getattr(engine, "tokenizer", None)
                if _tok_stream and hasattr(_tok_stream, "chat_template"):
                    _chat_template_str_stream = _tok_stream.chat_template or ""
                prompt_thinking_active_stream = (
                    _continuation_starts_in_thinking(request, cfg)
                    if request.continue_final_message
                    else _should_start_in_thinking(
                        _chat_template_str_stream,
                        _stream_resolved_thinking,
                        unconditional=bool(
                            getattr(rp, "implicit_reasoning_until_close", False)
                        ),
                        tools_requested=bool(request.tools),
                    )
                )
                # D-STOP-THINK codex round-6 BLOCKING (PR #799):
                # prefer the per-chunk accumulator over
                # ``finish_event.matched_stop`` because the sampler may
                # stamp the matched stop string on an earlier chunk that
                # was NOT the terminal finish event. Falling back to
                # ``finish_event.matched_stop`` preserves backward
                # compatibility with engines that only stamp it on
                # finish (BatchedEngine).
                _effective_matched_stop = stream_matched_stop or getattr(
                    finish_event, "matched_stop", None
                )
                deepseek_v4_mid_think_stream = bool(
                    _uses_deepseek_v4_reasoning(cfg, rp)
                    and finish_event.finish_reason == "length"
                    and processor.accumulated_reasoning
                    and not terminal_content
                )
                rescued_content = terminal_content or None
                if not deepseek_v4_mid_think_stream:
                    rescued_content = _rescue_silent_drop_from_reasoning(
                        terminal_content or None,
                        processor.accumulated_reasoning,
                        None,
                        finish_reason=finish_event.finish_reason,
                        raw_text=synthetic_raw,
                        answer_started=stream_answer_started,
                        reasoning_is_case4=reasoning_is_case4_stream,
                        reasoning_parser=processor.reasoning_parser,
                        matched_stop=_effective_matched_stop,
                        prompt_thinking_active=prompt_thinking_active_stream,
                        implicit_reasoning_until_close=bool(
                            getattr(
                                processor.reasoning_parser,
                                "implicit_reasoning_until_close",
                                False,
                            )
                        ),
                    )
                # The helper returns the rescued reasoning ONLY when
                # all four predicates pass (empty/whitespace content,
                # no tool calls, non-empty/non-whitespace reasoning).
                # Otherwise it returns the original input — for our
                # pass it returns ``terminal_content or None``. We
                # only want to overwrite when the helper actually
                # promoted reasoning to content, i.e. the returned
                # value differs from what we passed in.
                if rescued_content and rescued_content != (terminal_content or None):
                    terminal_content = rescued_content
                    logger.info(
                        "[SSE-RESCUE-#569] terminal chunk content empty + no "
                        "tool calls; surfacing %d-char reasoning trace as "
                        "content",
                        len(terminal_content),
                    )
            if (
                not visible_content_streamed
                and not (terminal_content or "").strip()
                and not has_any_tool_calls
                and not structured_output_requested
                and rejected_only_tool_call
            ):
                from ..tool_parsers.qwen3coder_tool_parser import (
                    UNAVAILABLE_TOOL_NOTICE,
                )

                terminal_content = UNAVAILABLE_TOOL_NOTICE
            final_chunk = ChatCompletionChunk(
                id=response_id,
                created=_sse_created,
                model=_resolve_model_name(request.model),
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(
                            content=terminal_content or None,
                            reasoning_content=finish_event.reasoning,
                            tool_calls=(
                                fallback_tool_calls if fallback_tool_calls else None
                            ),
                        ),
                        finish_reason=(
                            "tool_calls"
                            if fallback_tool_calls
                            and finish_event.finish_reason != "length"
                            else finish_event.finish_reason
                        ),
                        logprobs=_with_held_logprobs(
                            _build_chunk_logprobs(finish_output)
                        ),
                    )
                ],
                # See "Usage placement" note on the tool_call branch
                # (D-SSE-USAGE). When ``include_usage`` is false / unset
                # the field is omitted from this terminal chunk; the
                # dedicated trailing usage chunk is suppressed too.
                usage=None,
                metrics=_build_response_metrics(finish_output),
            )
            yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
        elif fallback_tool_calls or finalize_content:
            # Defensive: stream ended without a "finish" event but
            # finalize() produced either recovered tool calls or
            # released held content (shouldn't normally happen —
            # process_chunk emits finish on output.finished).
            #
            # Only emit material that has NOT already been streamed:
            # ``finalize_content`` (released prefix-held tail) and
            # ``fallback_tool_calls`` (cross-format recovered calls).
            # Do NOT include ``processor.accumulated_text`` /
            # ``accumulated_reasoning`` — both were already written
            # to the wire as per-delta chunks during the loop, so
            # replaying them would duplicate the whole response
            # (raised in Codex re-review). The original round-6 fix
            # in the postprocessor makes this branch unreachable
            # in the common case, but defense-in-depth: keep this
            # synthetic chunk additive only.
            tool_chunk = ChatCompletionChunk(
                id=response_id,
                created=_sse_created,
                model=_resolve_model_name(request.model),
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(
                            content=(
                                None
                                if _forced_terminal_content_consumed
                                else finalize_content or None
                            ),
                            reasoning_content=None,
                            tool_calls=fallback_tool_calls or None,
                        ),
                        finish_reason=("tool_calls" if fallback_tool_calls else "stop"),
                    )
                ],
            )
            _fb_sse = f"data: {tool_chunk.model_dump_json(exclude_none=True)}\n\n"
            logger.info(f"[SSE-FALLBACK-TC] {_fb_sse.strip()[:300]}")
            yield _fb_sse
        elif not inline_terminal_finish_emitted:
            # R11-A / R11-V2 invariant guard: every closed SSE stream
            # MUST emit exactly one terminal chunk carrying a
            # ``finish_reason`` BEFORE ``[DONE]``. Pre-fix, 4/10 streams
            # in some Qwen3 + ``tool_choice="required"`` batches reached
            # ``[DONE]`` with no finish_reason chunk at all when the
            # engine ended without surfacing ``output.finished=True`` on
            # any chunk AND ``finalize()`` produced no recovered tool
            # calls / held content. Spec-compliant clients (LangChain,
            # OpenAI Python SDK, AI SDK) stall waiting for the terminal
            # marker. Synthesize a ``finish_reason="stop"`` chunk here
            # so the wire envelope is always well-formed — the
            # accumulated content / reasoning has already been streamed
            # as per-delta chunks during the loop, so this synthetic
            # chunk is structurally additive only.
            #
            # Codex r1 HIGH #1 gate: only fire when the loop did NOT
            # already emit a tool_call chunk carrying an inline
            # ``finish_reason`` (the postprocessor stamps it on the
            # final tool_call event for the last engine chunk). Without
            # the latch, a valid final-chunk tool call would produce
            # TWO terminal chunks — first ``finish_reason="tool_calls"``
            # on the tool_call chunk, then ``finish_reason="stop"`` from
            # this synthetic — violating the "exactly one finish_reason"
            # invariant the rest of this PR pins.
            synthetic_finish = ChatCompletionChunk(
                id=response_id,
                created=_sse_created,
                model=_resolve_model_name(request.model),
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(),
                        finish_reason="stop",
                    )
                ],
            )
            logger.warning(
                "[SSE-MISSING-FINISH-R11V2] engine stream ended without "
                "emitting a finish event AND finalize() produced no "
                "recovered material; synthesizing finish_reason=stop "
                "terminal chunk so the wire envelope is well-formed"
            )
            yield f"data: {synthetic_finish.model_dump_json(exclude_none=True)}\n\n"

        # Log throughput
        elapsed = time.perf_counter() - start_time
        tokens_per_sec = completion_tokens / elapsed if elapsed > 0 else 0
        logger.info(
            f"Chat completion (stream): {completion_tokens} tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"
        )

        # Send final chunk with usage if requested. Mirror non-streaming
        # shape by populating completion_tokens_details.reasoning_tokens
        # when the postprocessor saw a reasoning split — v0.6.63
        # onboarding sweep finding #5 (streaming previously dropped this
        # field even when non-streaming had it).
        if include_usage:
            # Build a synthetic GenerationOutput-shaped namespace so
            # _build_usage can compute the reasoning_tokens breakdown.
            class _UsageOutput:
                pass

            _u = _UsageOutput()
            _u.prompt_tokens = prompt_tokens
            _u.completion_tokens = completion_tokens
            _u.cached_tokens = cached_tokens
            # ``text`` carries the accumulated content (NOT reasoning) so
            # ``_build_usage`` can split ``completion_tokens`` between
            # reasoning and content by character ratio. Without this,
            # streaming usage chunks attribute 100% of the budget to
            # reasoning when ``len(reasoning)//4 >= completion_tokens``
            # (same root cause as the non-stream bug surfaced by the
            # v0.6.66 hybrid onboarding sweep on qwen3.6-27b-8bit).
            _u.text = processor.accumulated_text or ""
            usage_chunk = ChatCompletionChunk(
                id=response_id,
                created=_sse_created,
                model=_resolve_model_name(request.model),
                choices=[],
                usage=_build_usage(
                    _u,
                    processor.accumulated_reasoning or None,
                ),
            )
            yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"

        yield "data: [DONE]\n\n"

        if _ok_outcome is not None:
            _ok_outcome[:] = [True]
        else:
            from rapid_mlx.telemetry import inference as _telemetry_inference

            _telemetry_inference.emit_completed_request(
                model=served_telemetry_id or "<custom>",
                endpoint="/v1/chat/completions",
                caller_agent=caller_agent,
                caller_client=caller_client,
                result="ok",
            )

    finally:
        if admission_task is not None and not admission_task.done():
            admission_task.cancel()
            try:
                await admission_task
            except asyncio.CancelledError:
                pass
        if first_engine_output_task is not None and not first_engine_output_task.done():
            first_engine_output_task.cancel()
            try:
                await first_engine_output_task
            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                pass
        if cfg.gc_control and gc_was_enabled:
            gc.enable()
            gc.collect()


async def stream_chat_completion_guided(
    engine,
    messages: list,
    request: ChatCompletionRequest,
    json_schema: dict,
    *,
    response_id: str | None = None,
    strict_mode: bool = False,
    caller_agent: str | None = None,
    caller_client: str | None = None,
    served_telemetry_id: str | None = None,
    **kwargs,
) -> AsyncIterator[str]:
    """Stream chat completion with json_schema constrained decoding.

    Runs ``engine.generate_with_schema`` (which produces a single buffered
    ``GenerationOutput`` — llguidance integration has no native streaming
    interface), then synthesizes an SSE stream from the buffered text.
    Pre-fix, ``stream=true`` requests with ``response_format: json_schema``
    silently bypassed ``GuidedGenerator`` because the stream branch of
    ``_create_chat_completion_impl`` went straight to ``engine.stream_chat``
    with no constraint hookup — the model would emit unconstrained tokens
    (e.g. a ```json ... ``` markdown fence around the JSON), defeating the
    user's intent (Gap #2, v0.6.60 onboarding sweep).

    On guided failure (exception from ``generate_with_schema``), delegates
    to the unconstrained ``stream_chat_completion`` helper to preserve
    request liveness — matches the non-streaming fallback semantics in
    ``_create_chat_completion_impl``. Clients in strict-mode use cases
    should validate the response against their schema regardless.
    """
    cfg = get_config()
    gc_was_enabled = gc.isenabled()
    if cfg.gc_control and gc_was_enabled:
        gc.disable()

    try:
        if response_id is None:
            response_id = _new_stream_request_id()
        start_time = time.perf_counter()

        include_usage = bool(
            request.stream_options and request.stream_options.include_usage
        )

        # Pre-compute SSE template parts (mirrors stream_chat_completion's
        # fast path so chunk encoding is identical for clients).
        _sse_created = int(time.time())
        _model_escaped = json.dumps(_resolve_model_name(request.model))
        _sse_prefix = (
            f'data: {{"id":"{response_id}","object":"chat.completion.chunk",'
            f'"created":{_sse_created},"model":{_model_escaped},'
            f'"choices":[{{"index":0,"delta":{{'
        )
        _sse_suffix = "}}]}\n\n"

        def _cancelled_terminal_events() -> tuple[str, str]:
            chunk = ChatCompletionChunk(
                id=response_id,
                created=_sse_created,
                model=_resolve_model_name(request.model),
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(),
                        finish_reason="cancelled",
                    )
                ],
            )
            return (
                f"data: {chunk.model_dump_json(exclude_none=True)}\n\n",
                "data: [DONE]\n\n",
            )

        def _model_replacement_terminal_events() -> tuple[str, str]:
            error_data = json.dumps(
                {
                    "error": {
                        "message": "Request cancelled by model replacement",
                        "type": "server_error",
                        "code": "model_replacement",
                    }
                }
            )
            return f"data: {error_data}\n\n", "data: [DONE]\n\n"

        def _record_model_replacement_failure() -> None:
            """Count server-side replacement; explicit client cancel is silent."""
            from rapid_mlx.telemetry import inference as _telemetry_inference

            _telemetry_inference.emit_completed_request(
                model=served_telemetry_id or "<custom>",
                endpoint="/v1/chat/completions",
                caller_agent=caller_agent,
                caller_client=caller_client,
                result="failed",
                error_class="model_replaced",
            )

        def _finish_guided_handoff() -> tuple[bool, object | None]:
            finish = getattr(engine, "finish_guided_handoff", None)
            if not callable(finish):
                return False, None
            outcome = finish(response_id)
            # Compatibility for lightweight engines implementing the earlier
            # bool-returning internal hook.
            if isinstance(outcome, bool):
                return outcome, None
            return bool(getattr(outcome, "cancelled", False)), getattr(
                outcome, "lifecycle_task", None
            )

        def _handoff_cancel_terminal_events(
            lifecycle_task: object | None,
        ) -> tuple[str, str]:
            exc = GuidedGenerationCancelledError(lifecycle_task=lifecycle_task)
            if _consume_guided_lifecycle_cancel(engine, exc):
                _record_model_replacement_failure()
                return _model_replacement_terminal_events()
            return _cancelled_terminal_events()

        # Run guided generation buffered. If it raises, fall through to
        # the unconstrained streaming helper — this preserves request
        # liveness (constraints best-effort, response always emitted)
        # and matches the non-streaming fallback semantics. We DO NOT
        # emit our own role chunk before the guided call, because on
        # fallback the unconstrained helper emits its own complete
        # SSE stream (role → content → DONE); a pre-emitted role would
        # produce a duplicate role chunk in the fallback path.
        #
        # ``raise_on_failure=True`` is critical: without it,
        # ``generate_with_schema`` silently falls back to
        # ``self.chat(...)`` on guided-engine failure and returns a
        # buffered unconstrained ``GenerationOutput``. From this
        # helper's POV that looks like a successful guided result and
        # we would emit one giant content chunk at the end. The admission
        # frame below deliberately carries no role or content; after it, a
        # successful guided result remains buffered and strict failures still
        # occur before any assistant content (codex Round 2 finding).
        # Codex r5 BLOCKING parity: prevent a kwargs collision with
        # the explicit ``raise_on_failure=True`` below. If ``kwargs``
        # ever contained ``raise_on_failure`` it would TypeError
        # ("got multiple values for keyword argument") before
        # constrained decoding ran, and the outer ``except Exception``
        # arm would mistranslate that operator-wiring bug as a
        # guided-generation failure (silent fallback to unconstrained
        # streaming, which IS the case strict callers cannot
        # tolerate). Sanitize so the strict caller OWNS the value.
        _guided_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in {"raise_on_failure", "request_id", "request_admitted_event"}
        }
        _guided_kwargs["retain_guided_request_on_failure"] = True
        request_admitted_event = _stream_admission_event()
        guided_task = asyncio.create_task(
            engine.generate_with_schema(
                messages=messages,
                json_schema=json_schema,
                raise_on_failure=True,
                request_id=response_id,
                request_admitted_event=request_admitted_event,
                **_guided_kwargs,
            )
        )
        admission_task = asyncio.create_task(request_admitted_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {guided_task, admission_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            # Production engines set the event immediately after registering
            # the public id. Compatibility stubs may finish without an event;
            # task completion is itself proof that no unaddressable live work
            # remains, so publishing the stable id is still safe.
            if guided_task in done and not admission_task.done():
                admission_task.cancel()

            # Publish the high-entropy identity before waiting for prefill or
            # constrained decode. Clients can now pass this exact id to the
            # existing /v1/requests/{id}/cancel endpoint.
            # Admission frame: publish only the stable id with an empty delta.
            # The role frame remains buffered until guided output has passed
            # strict validation, preserving the existing error-before-content
            # contract if decoding or post-validation later fails.
            yield f"{_sse_prefix}{_sse_suffix}"
            output = await guided_task
        except GuidedGenerationCancelledError as exc:
            if _consume_guided_lifecycle_cancel(engine, exc):
                _record_model_replacement_failure()
                for event in _model_replacement_terminal_events():
                    yield event
                return
            for event in _cancelled_terminal_events():
                yield event
            return
        except Exception as guided_err:
            if _is_preheader_admission_error(guided_err) or isinstance(
                guided_err, BackpressureError
            ):
                raise
            _context_error = (
                context_overflow_from_memory_error(engine, guided_err)
                or context_overflow_from_client_error(guided_err)
            ) or context_overflow_from_guided_limit(engine, guided_err)
            if _context_error is not None:
                yield (
                    "event: chat.completion.error\ndata: "
                    + json.dumps(_context_error.detail, separators=(",", ":"))
                    + "\n\n"
                )
                yield "data: [DONE]\n\n"
                return
            # Log only the schema's top-level shape, not the full body —
            # user-supplied schemas may embed PII (default values),
            # internal endpoint names, or be megabytes large. Keys +
            # required-list are enough to disambiguate the failure
            # without flooding ops logs or exposing payload contents.
            _schema_keys = (
                list(json_schema.keys()) if isinstance(json_schema, dict) else None
            )
            _required = (
                json_schema.get("required") if isinstance(json_schema, dict) else None
            )
            logger.debug(
                f"Problematic schema shape: keys={_schema_keys} required={_required}"
            )
            # Codex r6 BLOCKING: under strict=true the fallback to
            # unconstrained ``stream_chat_completion`` IS the H-06 hole
            # we're closing — clients asked for a contract and we
            # silently degraded to best-effort, just over SSE instead
            # of buffered. The post-decode validator below never runs
            # because we ``return`` from the fallback before reaching
            # it. Fix: when ``strict_mode`` is set, translate the
            # guided exception into the canonical SSE error envelope
            # (mirror of the post-decode shape) + DONE, and DO NOT
            # enter the unconstrained fallback.
            if strict_mode:
                was_cancelled, lifecycle_task = _finish_guided_handoff()
                if was_cancelled:
                    for event in _handoff_cancel_terminal_events(lifecycle_task):
                        yield event
                    return
                incr_strict_violation()
                logger.warning(
                    "Strict json_schema streaming guided generation "
                    "failed; refusing to fall back to unconstrained "
                    "streaming because strict=true: %s",
                    guided_err,
                )
                _err_envelope = {
                    "error": {
                        "message": (
                            "strict response_format could not be honored: "
                            "the constrained-decoding path raised "
                            f"{type(guided_err).__name__} before producing "
                            "any output. The server refuses to fall back "
                            "to unconstrained streaming because the client "
                            "asked for strict=true. Investigate the server "
                            "logs and the "
                            "rapid_mlx_response_format_strict_violations_total "
                            "metric."
                        ),
                        "type": "api_error",
                        "code": "strict_schema_violation",
                        "param": "response_format.json_schema",
                    }
                }
                from rapid_mlx.telemetry import inference as _telemetry_inference

                _telemetry_inference.emit_completed_request(
                    model=served_telemetry_id or "<custom>",
                    endpoint="/v1/chat/completions",
                    caller_agent=caller_agent,
                    caller_client=caller_client,
                    result="failed",
                    error_class="strict_schema_violation",
                )
                yield f"data: {json.dumps(_err_envelope)}\n\n"
                yield "data: [DONE]\n\n"
                return
            logger.warning(
                "Guided streaming generation failed, falling back to "
                f"unconstrained streaming: {guided_err}"
            )
            json_instruction = build_json_system_prompt(request.response_format)
            if json_instruction:
                messages = _inject_json_instruction(messages, json_instruction)
                logger.info(
                    "prompt augmented for response_format: guided decoding failed at runtime"
                )
                await asyncio.to_thread(
                    run_prompt_work,
                    engine,
                    enforce_context_length_for_messages,
                    engine,
                    messages,
                    request_prompt_tokens=kwargs.get("_prompt_tokens"),
                    max_tokens=kwargs.get("max_tokens"),
                    enable_thinking=kwargs.get("enable_thinking"),
                    chat_template_kwargs=kwargs.get("chat_template_kwargs"),
                )
            # Forward the pre-computed response_id + _sse_created so the
            # fallback stream's chunks share id/created with this outer
            # helper's would-be chunks. Without this, a client that
            # tracks the completion id across the guided→unconstrained
            # handoff sees two different ids/timestamps for what is
            # logically one request (DeepSeek pr_validate round 5).
            fallback_stream = cast(
                AsyncGenerator[str, None],
                stream_chat_completion(
                    engine,
                    messages,
                    request,
                    response_id=response_id,
                    created=_sse_created,
                    request_id=response_id,
                    caller_agent=caller_agent,
                    caller_client=caller_client,
                    served_telemetry_id=served_telemetry_id,
                    **kwargs,
                ),
            )
            handoff_finished = False
            try:
                async for chunk in fallback_stream:
                    if not handoff_finished:
                        # The fallback helper publishes its first chunk only
                        # after scheduler admission. Transfer ownership under
                        # the guided-registry lock before exposing that chunk.
                        was_cancelled, lifecycle_task = _finish_guided_handoff()
                        handoff_finished = True
                        if was_cancelled:
                            await engine.abort_request(response_id)
                            for event in _handoff_cancel_terminal_events(
                                lifecycle_task
                            ):
                                yield event
                            return
                    yield chunk
            finally:
                if not handoff_finished:
                    _finish_guided_handoff()
                await fallback_stream.aclose()
            return
        finally:
            if not admission_task.done():
                admission_task.cancel()
            if not guided_task.done():
                guided_task.cancel()

        _window_error = context_window_exhausted(
            engine,
            output.prompt_tokens,
            output.completion_tokens,
            output.finish_reason,
        )
        if _window_error is not None:
            yield (
                "event: chat.completion.error\ndata: "
                + json.dumps(_window_error.detail, separators=(",", ":"))
                + "\n\n"
            )
            yield "data: [DONE]\n\n"
            return

        content = output.text or ""

        # H-06 (codex r2): validate the buffered guided output BEFORE
        # emitting any SSE chunks for strict requests. The streaming
        # path here is a synthesized stream over a buffered output —
        # ``generate_with_schema`` returns a single GenerationOutput
        # rather than a token stream — so we still have a window to
        # convert a strict-contract violation into a clean error
        # SSE envelope instead of letting the schema-invalid bytes
        # reach the client.
        #
        # llguidance should make this unreachable; the violations
        # counter ticks regardless so operators see both the rate
        # AND the error response. We emit a single SSE error chunk
        # carrying the canonical OpenAI envelope, then DONE — clients
        # parsing the SSE stream see the error before any role/content
        # chunks land.
        if strict_mode and json_schema:
            ok, err = validate_output_against_schema(content, json_schema)
            if not ok:
                incr_strict_violation()
                logger.warning(
                    "Strict json_schema response failed post-decode "
                    "validation (streaming): %s",
                    err,
                )
                _err_envelope = {
                    "error": {
                        "message": (
                            "strict response_format violated: model output "
                            f"did not validate against the supplied schema ({err}). "
                            "This indicates the constrained-decoding path silently "
                            "degraded; investigate the server logs and the "
                            "rapid_mlx_response_format_strict_violations_total metric."
                        ),
                        "type": "api_error",
                        "code": "strict_schema_violation",
                        "param": "response_format.json_schema",
                    }
                }
                from rapid_mlx.telemetry import inference as _telemetry_inference

                _telemetry_inference.emit_completed_request(
                    model=served_telemetry_id or "<custom>",
                    endpoint="/v1/chat/completions",
                    caller_agent=caller_agent,
                    caller_client=caller_client,
                    result="failed",
                    error_class="strict_schema_violation",
                )
                yield f"data: {json.dumps(_err_envelope)}\n\n"
                yield "data: [DONE]\n\n"
                return

        # Success path: synthesize SSE stream from the buffered output.
        # First chunk with role.
        yield f'{_sse_prefix}"role":"assistant"{_sse_suffix}'

        if content:
            yield f'{_sse_prefix}"content":{json.dumps(content)}{_sse_suffix}'

        # ``output`` is the single buffered ``GenerationOutput`` from
        # ``engine.generate_with_schema`` (llguidance integration has no
        # native streaming interface — see this function's docstring).
        # Token counts are therefore read once and final; the main
        # ``stream_chat_completion`` path re-reads inside the stream
        # loop because the engine emits a sequence of GenerationOutputs
        # and the last one carries the authoritative counts.
        prompt_tokens = getattr(output, "prompt_tokens", 0) or 0
        completion_tokens = getattr(output, "completion_tokens", 0) or 0
        cached_tokens = getattr(output, "cached_tokens", 0) or 0
        # Pass the engine's finish_reason through directly. Matches the
        # convention in ``stream_chat_completion`` (line ~925:
        # ``finish_reason=event.finish_reason``), which never coerces a
        # falsy value. ``GenerationOutput.finish_reason`` defaults to
        # "stop" anyway, so the prior ``or "stop"`` was redundant and
        # would have silently rewritten any legitimately-None value the
        # engine emits (DeepSeek pr_validate round 3 finding).
        finish_reason = getattr(output, "finish_reason", None)

        # Final chunk with finish_reason. Usage placement
        # (OpenAI streaming spec, D-SSE-USAGE):
        #  - When ``stream_options.include_usage`` is True, usage MUST
        #    appear ONLY in the dedicated usage chunk below (this finish
        #    chunk carries ``null`` so it serializes consistently per
        #    spec; emitting it in both places had clients that
        #    aggregate usage double-count).
        #  - When False / unset, the field is omitted from EVERY chunk.
        #    The legacy behavior of attaching usage to the finish chunk
        #    when ``include_usage`` was unset was the D-SSE-USAGE bug:
        #    LangChain / AI-SDK / vercel-ai-stream parsers double-count
        #    token totals when usage appears on chunks the spec does
        #    not allow. Clients that want usage MUST opt in.
        finish_usage = None
        # ``created`` must be passed explicitly: the SSE prefix-style
        # chunks above already share ``_sse_created`` (computed once at
        # the top of the helper). ``ChatCompletionChunk.created`` has
        # ``default_factory=lambda: int(time.time())``, so a default
        # instantiation here would stamp a fresh timestamp on the finish
        # chunk and break the OpenAI streaming-spec invariant that all
        # chunks in one completion share a single ``created`` value
        # (DeepSeek pr_validate round 2 finding).
        finish_chunk = ChatCompletionChunk(
            id=response_id,
            created=_sse_created,
            model=_resolve_model_name(request.model),
            choices=[
                ChatCompletionChunkChoice(
                    delta=ChatCompletionChunkDelta(),
                    finish_reason=finish_reason,
                )
            ],
            usage=finish_usage,
            metrics=_build_response_metrics(output),
        )
        yield f"data: {finish_chunk.model_dump_json(exclude_none=True)}\n\n"

        elapsed = time.perf_counter() - start_time
        tokens_per_sec = completion_tokens / elapsed if elapsed > 0 else 0
        logger.info(
            f"Chat completion (guided stream): {completion_tokens} tokens "
            f"in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"
        )

        if include_usage:
            usage_chunk = ChatCompletionChunk(
                id=response_id,
                created=_sse_created,
                model=_resolve_model_name(request.model),
                choices=[],
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    prompt_tokens_details=(
                        PromptTokensDetails(cached_tokens=cached_tokens)
                        if cached_tokens
                        else None
                    ),
                ),
            )
            yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"

        yield "data: [DONE]\n\n"
        from rapid_mlx.telemetry import inference as _telemetry_inference

        _telemetry_inference.emit_completed_request(
            model=served_telemetry_id or "<custom>",
            endpoint="/v1/chat/completions",
            caller_agent=caller_agent,
            caller_client=caller_client,
            result="ok",
        )
    finally:
        if cfg.gc_control and gc_was_enabled:
            gc.enable()
            gc.collect()


async def stream_chat_completion_strict_postgen(
    engine,
    messages: list,
    request: ChatCompletionRequest,
    json_schema: dict,
    *,
    response_id: str | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
    served_telemetry_id: str | None = None,
    **kwargs,
) -> AsyncIterator[str]:
    """R12-4 — streaming variant of post-generate strict enforcement.

    Streams the unconstrained chat completion as ``stream_chat_completion``
    would, but buffers the per-delta content deltas client-side. After
    the upstream stream emits ``[DONE]`` we run the same
    :func:`validate_and_envelope` check used by the non-streaming
    path. On failure we synthesize ONE extra terminal chunk carrying
    ``finish_reason="json_schema_violation"`` plus a non-content
    ``error`` event before re-emitting ``[DONE]``.

    The asymmetry vs. the non-streaming path is intentional:
    streaming clients have already received the content tokens so a
    silent in-place 422 is impossible (the wire is already open).
    Surfacing the violation as an extra finish_reason value lets
    spec-aware clients distinguish "the server detected a strict
    contract breach" from a normal ``stop`` finish, while
    spec-unaware clients still see the content they need to retry
    against. The repair retry is deliberately NOT run here — re-
    prompting after a stream is in flight would require either
    closing the wire (defeating SSE) or attributing the retry tokens
    to the first stream's ``response_id`` (defeating the client's
    ability to distinguish them).

    Buffering rule: we accumulate the ``content`` deltas from each
    SSE chunk's ``choices[0].delta.content`` field, IGNORING
    ``reasoning_content`` (which is not part of the user-visible
    JSON the schema is supposed to constrain). If a future chunk
    format adds a different content surface we'll need to extend the
    accumulator — the buffer payload is small (one JSON object) so
    the memory cost of "buffer the whole stream" is trivial.
    """
    # Generate a stable response_id so the failure chunk we append at
    # the end shares the id with the upstream stream's content chunks
    # — clients group by id, so a fresh uuid here would surface as a
    # second un-associated completion.
    if response_id is None:
        response_id = _new_stream_request_id()
    created = int(time.time())
    model_name = _resolve_model_name(request.model)

    buffered_content: list[str] = []
    buffered_content_bytes = 0
    # Codex r8 #2: bound the validation buffer. A misbehaving or
    # adversarial generation (forced-loop, jailbroken, model decode
    # bug) can stream content deltas indefinitely; pre-fix we'd
    # accumulate every byte until the upstream gave up, which
    # erased streaming's bounded-memory property and could OOM the
    # server on a single request. The cap defaults to 2 MiB — well
    # above any realistic strict-JSON payload (the largest strict
    # schemas in our pydantic-ai corpus marshal to ~50 KiB) but
    # comfortably below per-request memory limits operators expect
    # streaming to honor. Override via
    # ``RAPID_MLX_STRICT_BUFFER_BYTES`` for unusual workloads.
    #
    # Codex r12 #1 (design decision, documented for future passes):
    # the wrapper streams incremental content deltas to the client
    # as they arrive, then validates the FULL content at end of
    # stream. On overflow we drop the offending chunk (codex r10 #1)
    # and surface the structured ``buffer_overflow`` envelope —
    # prior chunks already on the wire are NOT recalled, because
    # streaming clients consume incrementally by definition (the
    # whole point of SSE is to deliver bytes as they arrive). An
    # "all-or-error" design would require buffering the entire
    # response before yielding the first byte, which:
    #   (a) defeats the user-facing latency benefit of streaming
    #       (which is THE reason clients opt into it);
    #   (b) doesn't actually help — a client building UI from
    #       partial deltas already has to handle interrupted
    #       streams (cancellation, timeouts, etc.); the strict
    #       contract is enforced by the ``finish_reason=
    #       json_schema_violation`` chunk that follows, NOT by
    #       withholding bytes.
    # Clients that need atomic validation use the non-streaming
    # path (``stream=false``) which IS all-or-error.
    #
    # Codex r10 NIT #1: clamp the configured cap to an upper bound.
    # A bad operator value (typo, misunderstanding of bytes vs
    # gigabytes) could silently disable the memory-safety guarantee
    # by setting an enormous cap. 64 MiB is the documented maximum:
    # any single response that legitimately needs more than 64 MiB
    # of JSON content is almost certainly a workload bug, not a
    # legitimate strict-mode use case. Values above the bound are
    # clamped DOWN to the bound with an operator-facing warning.
    _BUFFER_CAP_HARD_MAX = 64 * 1024 * 1024
    _BUFFER_CAP_DEFAULT = 2 * 1024 * 1024
    try:
        _buffer_cap = int(
            os.environ.get("RAPID_MLX_STRICT_BUFFER_BYTES", str(_BUFFER_CAP_DEFAULT))
        )
        if _buffer_cap <= 0:
            _buffer_cap = _BUFFER_CAP_DEFAULT
        elif _buffer_cap > _BUFFER_CAP_HARD_MAX:
            # Operator-facing warning — keep the env-var name OUT of
            # the literal log format so the no-out-of-band-routing
            # AST scan doesn't flag the whole format string as a
            # routing-shape constant. We pass the name in as a
            # parameter instead.
            logger.warning(
                "%s=%d exceeds hard maximum %d; clamping to %d to preserve "
                "memory-safety guarantee. If you need a larger cap, file an "
                "issue rather than raising the hard limit.",
                "RAPID_MLX_STRICT_BUFFER_BYTES",
                _buffer_cap,
                _BUFFER_CAP_HARD_MAX,
                _BUFFER_CAP_HARD_MAX,
            )
            _buffer_cap = _BUFFER_CAP_HARD_MAX
    except (TypeError, ValueError):
        _buffer_cap = _BUFFER_CAP_DEFAULT
    # Codex r2 #1: we MUST NOT forward the upstream stream's terminal
    # chunk (the one carrying ``finish_reason``) until we know whether
    # validation passed. Spec-compliant clients finalize on the first
    # finish_reason they see — if we let the upstream ``stop`` through
    # before our ``json_schema_violation`` chunk, the client treats
    # the response as a successful stop and never sees the violation.
    # Strategy: buffer the LAST chunk that carries a finish_reason
    # (and any usage chunk that follows it). After validation we
    # either emit the buffered terminal chunk (if valid) or REPLACE
    # it with our ``json_schema_violation`` chunk (if invalid).
    held_terminal_chunks: list[str] = []
    held_usage_chunk: str | None = None
    # Codex r7 #1: track whether validation+emission ran. The
    # try/finally below emits ``[DONE]`` unconditionally on the way
    # out — but if the upstream ``async for`` raised mid-stream we
    # must ALSO surface a structured ``upstream_stream_error`` event
    # before ``[DONE]`` so clients see WHY the stream ended early
    # (not just a silent close).
    upstream_raised: BaseException | None = None
    validation_emitted = False
    buffer_overflow = False
    # Codex r8 #1: flag set in the cancellation arm so the finally
    # block skips its own yields (which would themselves raise into
    # a closed pipe and mask the original cancellation).
    cancelled = False

    # Codex r13 #1: keep an explicit handle on the upstream async
    # generator so we can ``aclose()`` it on buffer overflow. Pre-
    # fix the wrapper used ``async for`` with no handle, so on
    # ``break`` the upstream generator was left dangling — the
    # engine kept generating tokens for a request the wrapper had
    # already given up on (wasted compute, held slot). With a
    # handle we explicitly close the generator on overflow so the
    # engine cleanup runs synchronously with the wrapper's
    # decision to bail.
    # The upstream stream hands its clean-end ``ok`` to us: only after
    # validation do we know whether this request succeeded.
    upstream_ok: list[bool] = [False]

    def _count_outcome(error_class: str | None) -> None:
        from rapid_mlx.telemetry import inference as _telemetry_inference

        if error_class is None:
            _telemetry_inference.emit_completed_request(
                model=served_telemetry_id or "<custom>",
                endpoint="/v1/chat/completions",
                caller_agent=caller_agent,
                caller_client=caller_client,
                result="ok",
            )
            return
        _telemetry_inference.emit_completed_request(
            model=served_telemetry_id or "<custom>",
            endpoint="/v1/chat/completions",
            caller_agent=caller_agent,
            caller_client=caller_client,
            result="failed",
            error_class=error_class,
        )

    upstream_agen = stream_chat_completion(
        engine,
        messages,
        request,
        response_id=response_id,
        created=created,
        caller_agent=caller_agent,
        caller_client=caller_client,
        served_telemetry_id=served_telemetry_id,
        _ok_outcome=upstream_ok,
        **kwargs,
    )
    try:
        async for chunk_text in upstream_agen:
            if chunk_text.startswith("event: chat.completion.error\n"):
                # The upstream already diagnosed a context failure. Keep its
                # terminal error instead of replacing it with a schema error.
                validation_emitted = True
                yield chunk_text
                await cast(AsyncGenerator[str, None], upstream_agen).aclose()
                return
            # Swallow the upstream [DONE] sentinel — we emit our own
            # [DONE] at the END of validation (codex r6 #1,
            # unconditional) so post-validation chunks land BEFORE the
            # terminal marker the spec requires last.
            if chunk_text.strip() == "data: [DONE]":
                continue
            is_terminal = False
            is_usage_chunk = False
            # Snoop content deltas + detect terminal finish_reason
            # chunks without disturbing the byte stream.
            if chunk_text.startswith("data: "):
                payload = chunk_text[len("data: ") :].strip()
                try:
                    parsed = json.loads(payload)
                except (json.JSONDecodeError, TypeError, ValueError):
                    parsed = None
                if isinstance(parsed, dict):
                    choices = parsed.get("choices") or []
                    for ch in choices:
                        if not isinstance(ch, dict):
                            continue
                        delta = ch.get("delta") or {}
                        if isinstance(delta, dict):
                            # Codex r11 #2: the JSON-schema strict
                            # contract applies to the user-visible
                            # response content — the ``delta.content``
                            # surface. We deliberately do NOT
                            # accumulate ``delta.reasoning_content``
                            # (a separate thinking-channel surface
                            # that is NOT included in the schema's
                            # scope) or ``delta.tool_calls``. Strict tool
                            # requests use the separate buffered path, so
                            # tool deltas cannot reach this helper. Any future
                            # delta surface that carries user-visible
                            # text MUST be added here, OR the route
                            # gate must reject strict mode for that
                            # surface, otherwise strict mode would
                            # over-trigger ``json_schema_violation``
                            # on a request that emitted valid JSON
                            # through a non-content channel.
                            c = delta.get("content")
                            if isinstance(c, str):
                                # Codex r8 #2 + r9 #1: enforce the
                                # buffer cap in BYTES (UTF-8 encoded),
                                # not characters. Pre-fix used
                                # ``len(c)`` which counts Python code
                                # points; multi-byte content (CJK,
                                # emoji, accented Latin-1+ scripts)
                                # can blow past a byte budget by 2-4x
                                # before the cap engages, defeating
                                # the memory-safety guarantee.
                                # Encoding once per delta is O(N) on
                                # a typically-short delta and the
                                # encoded bytes are discarded
                                # immediately (we still buffer the
                                # original str so the validator
                                # receives correct UTF-8 round-tripped
                                # content). When exceeded we stop
                                # accumulating AND break out of the
                                # upstream loop — the finally block
                                # surfaces a structured
                                # ``buffer_overflow`` error so the
                                # client sees WHY validation was
                                # abandoned, instead of either
                                # silently truncating (data
                                # corruption) or OOMing the server.
                                c_byte_len = len(c.encode("utf-8"))
                                if buffered_content_bytes + c_byte_len > _buffer_cap:
                                    buffer_overflow = True
                                else:
                                    buffered_content.append(c)
                                    buffered_content_bytes += c_byte_len
                        if ch.get("finish_reason"):
                            is_terminal = True
                    # A usage-only chunk has no choices (or empty
                    # choices) AND carries a ``usage`` field — the
                    # upstream ``stream_chat_completion`` emits one
                    # after the terminal chunk when
                    # ``stream_options.include_usage`` is set. We
                    # hold it alongside the terminal chunk so the
                    # terminal-replacement logic doesn't drop usage.
                    if not choices and parsed.get("usage") is not None:
                        is_usage_chunk = True
            # Codex r10 #1: if the buffer cap was hit, DROP the
            # overflowing chunk before forwarding it. Pre-fix the
            # ``yield chunk_text`` ran BEFORE the break check, so a
            # client would receive bytes the server had deliberately
            # excluded from validation (and then receive the
            # ``buffer_overflow`` envelope claiming the buffer was
            # capped). That's a half-truth — the validator skipped
            # the content but the wire still delivered it. Now the
            # break happens BEFORE the forward, so the cap is honored
            # end-to-end: bytes that didn't reach the buffer don't
            # reach the client either.
            if buffer_overflow:
                # Held terminal/usage chunks haven't been emitted yet
                # — leave them on the floor too. The overflow envelope
                # in the post-loop block emits its own
                # finish_reason=json_schema_violation, so a held
                # ``finish_reason=stop`` chunk would conflict.
                # Codex r13 #1 + r14 #1: break out of the loop FIRST;
                # the ``aclose()`` call happens AFTER we exit the
                # ``async for`` block (see the post-loop aclose
                # block below). Calling ``aclose()`` from INSIDE the
                # active ``async for`` raises
                # ``RuntimeError: aclose(): asynchronous generator
                # is already running`` for real (non-mock) async
                # generators — the generator is mid-``__anext__``
                # from the wrapper's perspective. Exiting the loop
                # first releases the iteration handle so aclose()
                # can run cleanly.
                break
            if is_terminal:
                held_terminal_chunks.append(chunk_text)
                continue
            if is_usage_chunk:
                held_usage_chunk = chunk_text
                continue
            yield chunk_text

        # Codex r14 #1: after exiting the ``async for`` block we are
        # NO LONGER inside the generator's iteration, so it is safe
        # to ``aclose()`` it. On the happy path (loop exhausted
        # normally) aclose is a no-op. On the overflow break path
        # aclose propagates ``GeneratorExit`` into the upstream
        # generator so the engine's per-request cleanup runs
        # synchronously and we don't leave a zombie generation
        # task consuming compute. We do this for BOTH paths so
        # the resource-management story is uniform; on the
        # already-exhausted path the second-order cost is trivial.
        if buffer_overflow:
            try:
                await upstream_agen.aclose()
            except (asyncio.CancelledError, GeneratorExit):
                # Documented "successful close" shape — the
                # upstream generator unwound via the cancellation
                # signal we sent it.
                pass
            except Exception:  # noqa: BLE001
                # Any other exception during upstream cleanup is
                # worse than leaving the engine to its natural
                # terminus; log + continue so we still deliver the
                # buffer_overflow envelope to the client.
                logger.warning(
                    "R12-4 upstream aclose() raised during buffer overflow cleanup",
                    exc_info=True,
                )

        # Codex r8 #2: if the buffer cap fired, skip validation and
        # treat the truncated content as a violation. Validating a
        # truncated payload would frequently produce a misleading
        # ``invalid_json`` error (the truncation point can fall
        # mid-string / mid-object) — surfacing the overflow as its
        # own ``buffer_overflow`` code is more actionable for the
        # operator who needs to either raise the cap or fix the
        # runaway model.
        if buffer_overflow:
            incr_strict_violation()
            # Codex r13 NIT: include both the current cap AND the
            # documented hard maximum so the operator's guidance
            # ("raise the cap") is bounded — if they're already at
            # the hard max, the message tells them to investigate
            # the runaway generation instead of futilely raising
            # the env var.
            if _buffer_cap >= _BUFFER_CAP_HARD_MAX:
                cap_guidance = (
                    f"current cap ({_buffer_cap} bytes) is at the hard maximum "
                    f"({_BUFFER_CAP_HARD_MAX} bytes); investigate the runaway "
                    "generation rather than raising the cap further."
                )
            else:
                cap_guidance = (
                    f"raise RAPID_MLX_STRICT_BUFFER_BYTES (current: "
                    f"{_buffer_cap} bytes, hard maximum: "
                    f"{_BUFFER_CAP_HARD_MAX} bytes) or investigate a "
                    "runaway generation."
                )
            overflow_envelope = build_violation_envelope(
                {
                    "reason": "buffer_overflow",
                    "message": (
                        f"strict json_schema content buffer exceeded "
                        f"{_buffer_cap} bytes; abandoned validation. "
                        f"{cap_guidance}"
                    ),
                },
                attempts=1,
            )
            violation_chunk = ChatCompletionChunk(
                id=response_id,
                created=created,
                model=model_name,
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(),
                        finish_reason="json_schema_violation",
                    )
                ],
            )
            yield (
                "data: " + violation_chunk.model_dump_json(exclude_none=True) + "\n\n"
            )
            error_event = {
                "id": response_id,
                "object": "chat.completion.error",
                "created": created,
                "model": model_name,
                **overflow_envelope,
            }
            error_payload = json.dumps(error_event, separators=(",", ":"))
            yield ("event: chat.completion.error\n" + "data: " + error_payload + "\n\n")
            if held_usage_chunk is not None:
                yield held_usage_chunk
            logger.warning(
                "R12-4 strict json_schema streaming buffer overflow at %d bytes",
                _buffer_cap,
            )
            _count_outcome("strict_schema_violation")
            validation_emitted = True
            return

        # Stream completed normally — run validation. We do NOT
        # incr_strict_violation() on the happy path; only when we
        # surface the failure event.
        full_content = "".join(buffered_content)
        ok, failure_details = validate_and_envelope(full_content, json_schema)
        if ok:
            # Validation passed — release the held terminal + usage
            # chunks in their original order. The client sees a normal
            # stream.
            for terminal in held_terminal_chunks:
                yield terminal
            if held_usage_chunk is not None:
                yield held_usage_chunk
            if upstream_ok[0]:
                _count_outcome(None)
        else:
            incr_strict_violation()
            if upstream_ok[0]:
                # Only a stream that ran to its clean end is judged; one the
                # client abandoned was never going to validate.
                _count_outcome("strict_schema_violation")
            envelope = build_violation_envelope(
                failure_details or {"reason": "schema_violation"},
                attempts=1,
            )
            # Codex r2 #1: DROP the held upstream terminal chunk(s); a
            # client finalizing on the first ``finish_reason`` would
            # otherwise treat ``stop`` as the verdict and miss the
            # violation. The R12-4 contract: the FIRST finish_reason a
            # strict-streaming client sees on a violating response
            # MUST be ``json_schema_violation``.
            violation_chunk = ChatCompletionChunk(
                id=response_id,
                created=created,
                model=model_name,
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(),
                        finish_reason="json_schema_violation",
                    )
                ],
            )
            yield (
                "data: " + violation_chunk.model_dump_json(exclude_none=True) + "\n\n"
            )
            # Codex r5 #1: emit ONE error frame, not two. A previous
            # iteration (codex r2) split the envelope into a named
            # SSE event (``event: chat.completion.error\ndata: ...``)
            # AND a plain ``data: ...`` line carrying the same
            # payload. The double-emit is harmful: a client that
            # consumes both named SSE events AND plain ``data:``
            # lines (EventSource subclasses, custom dispatchers)
            # handles the same terminal error twice, producing
            # double-billing in observability and potentially
            # duplicate user-facing toasts. We pick the named form:
            # per SSE spec, ``event: chat.completion.error\ndata:
            # <json>`` is parsed as ONE message event by EventSource
            # (dispatched to the ``chat.completion.error`` listener)
            # AND as ONE ``data:`` line by plain-line consumers
            # (OpenAI Python SDK, curl, AI SDK), who ignore the
            # unknown ``event:`` field. Both client classes receive
            # the envelope exactly once.
            error_event = {
                "id": response_id,
                "object": "chat.completion.error",
                "created": created,
                "model": model_name,
                **envelope,
            }
            # Compact JSON encoding (no spaces) matches the SSE chunk
            # encoding used elsewhere in this module.
            error_payload = json.dumps(error_event, separators=(",", ":"))
            yield ("event: chat.completion.error\n" + "data: " + error_payload + "\n\n")
            # Codex r6 #2: preserve usage accounting on a failed
            # strict generation. Requests with
            # ``stream_options.include_usage`` already consumed
            # generation tokens before the validation verdict landed;
            # dropping the usage chunk on failure would leave billing
            # / observability clients blind to those tokens. The
            # terminal ``finish_reason=json_schema_violation`` chunk
            # has already been emitted ABOVE this point, so the
            # usage-only chunk that follows is unambiguously trailing
            # metadata (mirrors the OpenAI streaming spec, where the
            # final usage chunk arrives AFTER the terminal
            # finish_reason chunk). Pass the held usage chunk through
            # verbatim so consumers reconcile billing against the same
            # numbers they would have seen on a successful turn.
            if held_usage_chunk is not None:
                yield held_usage_chunk
            logger.warning(
                "R12-4 strict json_schema streaming validation failed: %s",
                (failure_details or {}).get("message"),
            )
        validation_emitted = True
    except (asyncio.CancelledError, GeneratorExit):
        # Codex r8 #1: client-disconnect / cooperative cancellation
        # paths arrive as ``asyncio.CancelledError`` (FastAPI /
        # uvicorn cancel the request task when the client TCP socket
        # closes) and ``GeneratorExit`` (when the consumer of THIS
        # async generator calls ``aclose()``). Suppressing them would
        # keep the upstream generation task running long enough to
        # emit our trailing error frame + ``[DONE]``, which:
        #   (a) defeats the disconnect mechanism — the engine keeps
        #       generating tokens for a client who is gone, wasting
        #       compute and prolonging the slot until the natural
        #       terminus;
        #   (b) tries to yield bytes into a closed pipe, raising
        #       again from inside ``finally`` (BrokenPipeError /
        #       RuntimeError "generator closed") and masking the
        #       original cancellation.
        # We set ``cancelled`` so the finally block skips its own
        # yields (which would themselves raise into the dead pipe)
        # and re-raises to propagate cancellation up the stack. The
        # caller's ``StreamingResponse`` framing handles the rest.
        cancelled = True
        raise
    except Exception as exc:  # noqa: BLE001
        if _is_preheader_admission_error(exc) or isinstance(exc, BackpressureError):
            cancelled = True
            raise
        # Codex r7 #1 + r8 #1: ordinary upstream generation
        # exceptions (engine raises, runtime errors, etc.) — distinct
        # from cancellation. Without this catch, the exception would
        # propagate past the function epilogue and the promised
        # unconditional ``[DONE]`` at the bottom would NEVER be
        # emitted (Python's generator close semantics propagate the
        # exception past the function epilogue), and clients see a
        # truncated stream with no terminal sentinel. We capture the
        # exception, surface a structured ``upstream_stream_error``
        # event, then drop into the finally block to emit ``[DONE]``.
        # We do NOT re-raise after the finally — by the time the SSE
        # stream is in flight there is no other surface for the
        # error, and the wire envelope is already 200/event-stream.
        upstream_raised = exc
        logger.warning(
            "R12-4 strict streaming upstream generator raised: %s: %s",
            type(exc).__name__,
            exc,
        )
    finally:
        # Codex r8 #1: skip the entire finally body on cancellation —
        # the consumer pipe is dead, our yields would raise into it
        # and mask the original CancelledError. The caller's
        # StreamingResponse machinery handles the disconnect from
        # here.
        if not cancelled:
            # Codex r7 #1: if the upstream raised, emit the error
            # envelope BEFORE [DONE]. Structurally identical to a
            # schema-violation event — distinct ``code`` so clients
            # can branch, same envelope shape so handler code is
            # reusable.
            if upstream_raised is not None and not validation_emitted:
                context_error = context_overflow_from_memory_error(
                    engine, upstream_raised
                ) or context_overflow_from_client_error(upstream_raised)
                # Codex r12 #2: do NOT leak ``str(upstream_raised)``
                # into the client-visible SSE payload. Exception
                # messages from the inference stack can include
                # file paths, internal type details, environment
                # values, etc. — info-leak shapes a malicious
                # client can probe. Wire ONLY the exception_type
                # (a coarse, public, contract-style identifier) and
                # the response_id (so operators can correlate the
                # client report with the full server-side log
                # entry). The full ``str(exc)`` was already logged
                # in the except arm above for server-side
                # diagnostics — that's where operators look.
                upstream_envelope = (
                    {"error": context_error.error_payload}
                    if context_error is not None
                    else {
                        "error": {
                            "type": "upstream_error",
                            "code": "strict_stream_upstream_error",
                            "message": (
                                "strict json_schema streaming generation "
                                "aborted before validation. See server logs "
                                f"for response_id={response_id}."
                            ),
                            "param": "response_format.json_schema",
                            "details": {
                                "exception_type": type(upstream_raised).__name__,
                                "response_id": response_id,
                            },
                        }
                    }
                )
                err_obj = {
                    "id": response_id,
                    "object": "chat.completion.error",
                    "created": created,
                    "model": model_name,
                    **upstream_envelope,
                }
                try:
                    err_payload = json.dumps(err_obj, separators=(",", ":"))
                    yield (
                        "event: chat.completion.error\n"
                        + "data: "
                        + err_payload
                        + "\n\n"
                    )
                except (TypeError, ValueError):
                    # JSON encoding can't reasonably fail here; if it
                    # did we still need to close the stream — fall
                    # through to [DONE].
                    pass
            # Codex r6 #1 + r7 #1: ALWAYS emit ``[DONE]`` on the
            # non-cancelled exit. Spec wire envelope MUST close with
            # ``[DONE]`` so clients don't hang.
            yield "data: [DONE]\n\n"
