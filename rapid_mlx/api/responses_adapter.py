# SPDX-License-Identifier: Apache-2.0
"""
Adapter for converting between OpenAI Responses API and OpenAI Chat
Completions API.

Handles translation of:
- Requests: Responses (with polymorphic ``input`` items) → Chat
- Responses: Chat → Responses ``output[]`` (message + function_call items)

This is a stateless conversion — the route layer enforces statelessness
by 400'ing when ``previous_response_id`` is set. Codex CLI never sends
that field (openai/codex#3841), so the resulting shim covers the real
hot path despite the simplification.
"""

import json
import uuid

from fastapi import HTTPException

from .models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Message,
    ResponseFormat,
    ResponseFormatJsonSchema,
    ToolDefinition,
)
from .responses_models import (
    ResponsesInputItem,
    ResponsesOutputContent,
    ResponsesOutputItem,
    ResponsesRequest,
    ResponsesResponse,
    ResponsesUsage,
)
from .utils import normalize_responses_content_part

# Yuki F13 (0.8.5 dogfood) — allowlist of tool types accepted by the
# /v1/responses lane. Single source of truth: route, adapter, and tests
# all consult this set so the contract can't drift per-call site.
#
#   ``function``          — the standard local-model tool surface
#   ``computer_20251022`` — OpenAI Computer-Use tool input shape
#                           (Ana C-06); routed to UI-TARS when the
#                           loaded model is UI-TARS, otherwise this
#                           route accepts the type but the request
#                           will surface a 400 when the model can't
#                           fulfil it.
#
# Anything else (``web_search``, ``file_search``, ``code_interpreter``,
# ``image_generation``, …) is rejected with a 400 listing the supported
# types — silent acceptance was the pre-0.8.5 behaviour and led to
# clients believing their tool was being invoked (Yuki F13).
SUPPORTED_RESPONSES_TOOL_TYPES: frozenset[str] = frozenset(
    {
        "function",
        "computer_20251022",
    }
)


# r7-A R7-M6 — tool-type alias map. The OpenAI Python SDK and the
# Responses API documentation use ``computer_use_preview`` as the
# default Computer-Use tool type, while the public Computer-Use docs
# (Ana C-06) introduced the ``computer_20251022`` dated-spec name.
# Both refer to the same input shape — accept ``computer_use_preview``
# as a synonym at the validation boundary so OpenAI-SDK clients work
# out of the box without forcing them to override the SDK default.
# Canonicalisation lives at ``_canonicalize_tool_type``; the rest of
# the adapter only sees the canonical name.
_RESPONSES_TOOL_TYPE_ALIASES: dict[str, str] = {
    "computer_use_preview": "computer_20251022",
}


def _canonicalize_tool_type(ttype: str | None) -> str | None:
    """Map known alias tool-type names to the canonical spec name.

    Returns the canonical name when ``ttype`` is in the alias map,
    or ``ttype`` unchanged otherwise (including ``None``). Used by
    both the type-allowlist gate and the Computer-Use detector so the
    alias is honoured consistently across the lane.
    """
    if not ttype:
        return ttype
    return _RESPONSES_TOOL_TYPE_ALIASES.get(ttype, ttype)


def _raise_unsupported_tool_type(
    tool_type: str,
    *,
    telemetry_model: str | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
) -> None:
    """Single source of truth for the F13 envelope (Yuki R1 0.8.5 dogfood).

    Raised by the adapter when an incoming tool entry has a ``type``
    that is not in :data:`SUPPORTED_RESPONSES_TOOL_TYPES` (after alias
    normalisation — see :data:`_RESPONSES_TOOL_TYPE_ALIASES`). Routes
    that want to short-circuit before the adapter runs (e.g. SSE
    prelude has already started) call :func:`validate_responses_tool_types`
    directly.
    """
    supported = sorted(SUPPORTED_RESPONSES_TOOL_TYPES)
    aliases = sorted(_RESPONSES_TOOL_TYPE_ALIASES)
    from rapid_mlx.telemetry.inference import emit_capability_rejected

    emit_capability_rejected(
        "tool_type_unsupported",
        model=telemetry_model,
        caller_agent=caller_agent,
        caller_client=caller_client,
    )
    raise HTTPException(
        status_code=400,
        detail={
            "error": {
                "message": (
                    f"Tool type {tool_type!r} is not supported by this "
                    f"server. Supported types: {supported} "
                    f"(aliases: {aliases}). "
                    "``computer_20251022`` requires a UI-TARS model to "
                    "be loaded (other vision+tool-calling models may "
                    "not fulfil the request)."
                ),
                "type": "invalid_request_error",
                "code": "unsupported_tool_type",
                "param": "tools",
            }
        },
    )


def _flatten_tool_name(entry: dict) -> str | None:
    """Resolve a function tool's bare name for the #2114 re-attachment
    mapping, tolerating malformed client input.

    Prefers the Responses-shape top-level ``name``, falling back to the
    Chat-Completions nested ``function.name``. Returns ``None`` unless the
    resolved value is a non-empty ``str``. Malformed client input — a
    non-dict ``function`` value (``"function": "lookup"``) or a non-string
    ``name`` (``"name": []``) — must NOT raise here: an ``AttributeError``
    or an unhashable-key ``TypeError`` during normalization would turn a
    bad request into a 500 instead of leaving it for
    ``validate_responses_tool_types`` to reject with the proper 400
    envelope.
    """
    name = entry.get("name")
    if isinstance(name, str) and name:
        return name
    fn = entry.get("function")
    if isinstance(fn, dict):
        fn_name = fn.get("name")
        if isinstance(fn_name, str) and fn_name:
            return fn_name
    return None


def normalize_responses_tool_types(tools: list[dict] | None) -> dict[str, str]:
    """Rewrite alias tool-type names to the canonical spec name in-place.

    The route calls this BEFORE :func:`validate_responses_tool_types`
    so a request that submitted ``type:"computer_use_preview"`` is
    canonicalised to ``type:"computer_20251022"`` everywhere the rest
    of the adapter inspects ``tools[i].type``. Idempotent — calling
    twice is a no-op (the canonical name is not in the alias map).

    Non-dict entries and entries without a ``type`` field are
    untouched; the validation pass owns the rejection envelope.

    Codex 0.137 compat: Codex groups its function tools under one or
    more ``{"type":"namespace","name":...,"tools":[{type:function,...}]}``
    entries (e.g. the ``multi_agent_v1`` group) and also submits hosted
    tools (``web_search``) the local engine cannot execute. Flatten each
    namespace into its contained function tools and drop the hosted tools
    we can't serve, so the allowlist gate in
    :func:`validate_responses_tool_types` accepts the request instead of
    400-ing on ``type:"namespace"``.

    F13 trade-off: the drop-hosted step is gated on the ORIGINAL request
    containing a ``namespace`` entry — Codex's fingerprint. A direct-user
    request with EITHER ``[{"type":"web_search"}]`` (hosted-only, Yuki
    F13's canonical shape) OR ``[{"type":"function",...},{"type":
    "web_search"}]`` (function + genuinely-requested hosted) does NOT
    trigger drop-hosted, so validate 400s and the caller learns the
    hosted tool won't run. This preserves F13's "don't silently accept
    a tool that will never run" contract for direct-user shapes. Codex
    CLI's real request always carries at least one ``namespace`` group
    (``multi_agent_v1``), so the fingerprint reliably identifies its
    ambient hosted noise.

    Namespace shape gating: a ``namespace`` entry is flattened into its
    function children ONLY when ``tools`` is a NON-EMPTY LIST and EVERY
    child is a dict whose canonical ``type`` is ``function``. Empty /
    non-list / mixed-child / non-function-child shapes are left in
    place so the allowlist gate returns a controlled 400 instead of
    silently collapsing to an empty tools array. This avoids three
    edge holes: (a) ``{"type":"namespace","tools":[]}`` + hosted →
    tools=[] after normalize (silent zero-tool 200), (b)
    ``{"type":"namespace","tools":["bad-string"]}`` → non-dict children
    silently discarded instead of surfacing the bad shape, and (c)
    ``{"type":"namespace","tools":[{"type":"web_search"}]}`` → hosted
    child flattens out and then the codex-fingerprint drop-hosted step
    removes it too, so the invalid request becomes an empty success.
    Codex's real ``multi_agent_v1`` group only ever contains function
    tools, so this stricter contract matches its actual wire format.

    Namespace re-attachment mapping (issue #2114): flattening discards
    the namespace identity, but Codex needs the originating namespace to
    route the model's ``function_call`` back to the right MCP server
    (``mcp__example.lookup`` vs a bare ``lookup``). This function returns
    a ``{function_name: namespace}`` mapping built from the ORIGINAL
    request (before flattening erases it) so the output builders
    (:func:`_build_tool_call_output_item` on the non-stream path and the
    inlined streaming emitter in ``routes/responses.py``) can re-attach a
    ``namespace`` field to each emitted ``function_call`` item. Only the
    namespaces that actually get flattened contribute entries — a
    malformed / preserved ``namespace`` entry never reaches the model, so
    its children are excluded.

    Collision handling: MCP tool names are unique only WITHIN one server,
    so two namespaces may both legally contain ``lookup``. A bare name is
    included in the mapping ONLY when it resolves to exactly ONE
    namespace. If the same bare name appears under >1 namespace, OR under
    both a namespace AND a top-level (namespace-less) function tool, the
    origin is genuinely ambiguous — we cannot know which server the model
    meant, so the name is OMITTED from the mapping and NO ``namespace``
    is attached to its ``function_call``. This never mis-routes: an
    ambiguous name degrades to the pre-#2114 unqualified shape rather than
    silently picking the wrong server. A namespace entry with a missing /
    empty ``name`` likewise contributes an unattributable occurrence,
    so its children are never attached.
    """
    if not tools:
        return {}
    # Hosted tool types the local engine cannot run; Codex includes some
    # of these by default. Drop them rather than 400 the whole request —
    # BUT only when the original request carries a ``namespace`` entry
    # (Codex's fingerprint — see F13 trade-off in the docstring).
    _drop_hosted = {
        "web_search",
        "web_search_preview",
        "file_search",
        "code_interpreter",
        "image_generation",
    }

    # Detect Codex fingerprint BEFORE flattening. The presence of a
    # ``namespace`` entry (any shape) in the original request identifies
    # Codex's ambient hosted-noise pattern — direct-user requests never
    # contain ``namespace`` because it's not a public tool type in the
    # OpenAI Responses spec, only in Codex's internal wire format.
    codex_fingerprint = any(
        isinstance(t, dict) and t.get("type") == "namespace" for t in tools
    )

    # Pass 1 — flatten namespaces. Preserve malformed / empty / mixed-
    # child shapes so validate can 400 them instead of silently
    # discarding. Only flatten a namespace when EVERY child is a dict
    # with canonical ``type == "function"`` — otherwise a hosted-typed
    # child would silently flow through the drop-hosted step below and
    # collapse the tools list.
    # Track, per bare function name, the set of origins it flattened from
    # (issue #2114). A real namespace name contributes that name; a
    # top-level (namespace-less) function tool contributes ``None``. A
    # name with exactly one distinct, non-``None`` origin is unambiguously
    # attributable; anything else is a collision and is dropped below.
    ns_occurrences: dict[str, set[str | None]] = {}

    flattened: list = []
    for t in tools:
        if isinstance(t, dict) and t.get("type") == "namespace":
            sub_tools = t.get("tools")
            if (
                isinstance(sub_tools, list)
                and sub_tools
                and all(
                    isinstance(sub, dict)
                    and _canonicalize_tool_type(sub.get("type")) == "function"
                    for sub in sub_tools
                )
            ):
                ns_raw = t.get("name")
                ns_key = ns_raw if isinstance(ns_raw, str) and ns_raw else None
                for sub in sub_tools:
                    sub_name = _flatten_tool_name(sub)
                    if sub_name:
                        ns_occurrences.setdefault(sub_name, set()).add(ns_key)
                flattened.extend(sub_tools)
                continue
            # Malformed / empty / non-function-child namespace → leave
            # for validate.
            flattened.append(t)
            continue
        flattened.append(t)
        # A top-level (namespace-less) function tool sharing a bare name
        # with a namespaced tool makes that name ambiguous — record a
        # ``None`` origin so the resolver below refuses to attach.
        if isinstance(t, dict) and _canonicalize_tool_type(t.get("type")) == "function":
            top_name = _flatten_tool_name(t)
            if top_name:
                ns_occurrences.setdefault(top_name, set()).add(None)

    # Pass 2 — drop hosted noise ONLY when the request is Codex-shaped.
    # A direct-user request with ``[function, web_search]`` or
    # ``[web_search]`` alone does NOT trigger drop-hosted, so validate
    # still 400s and the caller learns their hosted tool won't run.
    if codex_fingerprint:
        flattened = [
            t
            for t in flattened
            if not (
                isinstance(t, dict)
                and _canonicalize_tool_type(t.get("type")) in _drop_hosted
            )
        ]

    tools[:] = flattened
    for t in tools:
        if not isinstance(t, dict):
            continue
        ttype = t.get("type")
        if not ttype:
            continue
        canonical = _canonicalize_tool_type(ttype)
        if canonical != ttype:
            t["type"] = canonical

    # Resolve the re-attachment mapping: keep only names with exactly ONE
    # distinct, non-``None`` origin (issue #2114). Collisions (>1
    # namespace, or namespace + top-level) resolve to no attachment.
    return {
        name: next(iter(origins))
        for name, origins in ns_occurrences.items()
        if len(origins) == 1 and next(iter(origins)) is not None
    }


def validate_responses_tool_types(
    tools: list[dict] | None,
    *,
    telemetry_model: str | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
) -> None:
    """Raise 400 if any ``tools[i].type`` falls outside the allowlist.

    The route calls this before its other semantic validators, using the
    server's pre-resolved served identity so telemetry gains model context
    without changing HTTP validation ordering.

    Alias-aware: ``tools[i].type`` is checked AFTER the alias map is
    applied (see :func:`_canonicalize_tool_type`), so OpenAI-SDK
    clients sending ``computer_use_preview`` (the SDK default) are
    accepted as if they had sent ``computer_20251022``.
    """
    if not tools:
        return
    for t in tools:
        if not isinstance(t, dict):
            continue
        ttype = t.get("type")
        canonical = _canonicalize_tool_type(ttype)
        if canonical and canonical not in SUPPORTED_RESPONSES_TOOL_TYPES:
            _raise_unsupported_tool_type(
                ttype,
                telemetry_model=telemetry_model,
                caller_agent=caller_agent,
                caller_client=caller_client,
            )


def _is_computer_use_tool(tool: dict) -> bool:
    """True iff the tool entry is the OpenAI Computer-Use shape.

    Documented input shape (Ana C-06):
        {"type":"computer_20251022","name":"computer",
         "display_width":1280,"display_height":800,"environment":"linux"}

    Only the ``type`` is load-bearing; ``name``, ``display_*``, and
    ``environment`` are passed through as part of the converted
    function-tool's parameters so a Computer-Use-aware model (UI-TARS)
    sees the screen geometry hints.

    Alias-aware: accepts ``computer_use_preview`` as a synonym of the
    canonical spec name (r7-A R7-M6).
    """
    if not isinstance(tool, dict):
        return False
    return _canonicalize_tool_type(tool.get("type")) == "computer_20251022"


def request_uses_computer_use(request: ResponsesRequest) -> bool:
    """True iff any submitted tool has ``type == "computer_20251022"``.

    Surfaces to the route + adapter so we know when to translate
    ``function_call`` items with ``name=="computer"`` into the
    Computer-Use ``computer_call`` output-item shape (Ana C-06).
    """
    return bool(request.tools) and any(_is_computer_use_tool(t) for t in request.tools)


def validate_responses_tool_choice(
    tool_choice: str | dict | None, tools: list[dict] | None
) -> None:
    """Reject malformed tool_choice up-front (Yuki F6 0.8.5 dogfood).

    The chat-completions lane gates ``tool_choice`` at the prompt
    rendering layer (``routes/chat.py``); /v1/responses skipped this
    check, so ``tool_choice="required"`` and the named-function form
    silently degraded to ``auto``. Mirror the chat-route gate here so
    the contract is enforced at the SAME point in the request
    lifecycle on both surfaces.

    Validation rules:
      * ``"required"`` requires a non-empty ``tools`` array (otherwise
        the model has nothing to choose from).
      * ``{type:"function","name":X}`` requires a tool named ``X`` in
        ``tools``.
      * ``"auto"`` / ``"none"`` / object-without-name pass through.
    """
    if tool_choice is None:
        return
    if isinstance(tool_choice, str):
        if tool_choice == "required" and not tools:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            "tool_choice='required' but the request has "
                            "no 'tools' array — the model has nothing to "
                            "choose from. Either drop tool_choice or "
                            "add at least one tool definition."
                        ),
                        "type": "invalid_request_error",
                        "code": "tool_choice_required_without_tools",
                        "param": "tool_choice",
                    }
                },
            )
        return
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function":
            target = tool_choice.get("name") or (
                (tool_choice.get("function") or {}).get("name")
            )
            if not target:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": {
                            "message": (
                                "tool_choice.type='function' requires a "
                                "non-empty 'name' field."
                            ),
                            "type": "invalid_request_error",
                            "code": "tool_choice_missing_name",
                            "param": "tool_choice.name",
                        }
                    },
                )
            tool_names = _submitted_tool_names(tools)
            if target not in tool_names:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": {
                            "message": (
                                f"tool_choice references function "
                                f"{target!r} which is not present in the "
                                "'tools' array. Add the tool definition "
                                "or pick one of the submitted names."
                            ),
                            "type": "invalid_request_error",
                            "code": "tool_choice_unknown_function",
                            "param": "tool_choice.name",
                        }
                    },
                )


def _submitted_tool_names(tools: list[dict] | None) -> set[str]:
    """Extract the set of tool names from the Responses-flat ``tools``
    list. ``computer_20251022`` always maps to ``"computer"`` (see
    ``_convert_tools``), so include that synthetic name too.
    """
    names: set[str] = set()
    if not tools:
        return names
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function":
            n = t.get("name") or (t.get("function") or {}).get("name")
            if n:
                names.add(n)
        elif t.get("type") == "computer_20251022":
            # Force canonical name to match the ``_convert_tools``
            # contract — see Codex r2 BLOCKING fix in that function.
            names.add("computer")
    return names


def _resolve_reasoning_effort(request: ResponsesRequest) -> str | None:
    """Collapse the two Responses-spec effort surfaces into the single
    chat-shape ``reasoning_effort`` string that
    ``service.helpers.maybe_apply_reasoning_effort`` reads (#448).

    Precedence (first wins):
      1. top-level ``reasoning_effort`` (chat-completions shape some SDKs
         reuse on this surface — closed-set validated at the schema layer).
      2. native ``reasoning={"effort": ...}`` dict (the canonical Responses
         shape). Only a non-null string counts; ``{"effort": null}`` /
         ``{"summary": "auto"}`` carry no effort signal.
      3. ``None`` — no effort signalled.

    Both surfaces already passed the ResponsesRequest ``_validate_reasoning_
    effort_*`` validators, so no re-validation is needed here.
    """
    if request.reasoning_effort is not None:
        return request.reasoning_effort
    reasoning = request.reasoning
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort:
            return effort
    return None


def responses_to_openai(
    request: ResponsesRequest,
    *,
    preserve_developer_role: bool = False,
    telemetry_model: str | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
) -> ChatCompletionRequest:
    """
    Convert a Responses-API request to an OpenAI Chat Completions request.

    Translation rules:
    - ``instructions`` → system message (prepended)
    - ``input`` (bare string) → single user message
    - ``input[]`` items:
        - ``message`` → assistant or user message (joined text content)
        - ``function_call`` → assistant message with ``tool_calls``
        - ``function_call_output`` → tool-role message with ``tool_call_id``;
          images in it follow in a user message after the run of tool replies
        - ``reasoning`` → dropped (encrypted blobs we can't replay)
    - ``tools`` (Responses-flat) → Chat-nested ``{type, function:{name, ...}}``
    - ``text.format`` (JSON-schema output) → ``response_format``
    - ``max_output_tokens`` → ``max_tokens``
    - ``parallel_tool_calls`` / ``tool_choice`` (string form) carried through
    """
    messages: list[Message] = []

    if request.instructions:
        messages.append(Message(role="system", content=request.instructions))

    if isinstance(request.input, str):
        messages.append(Message(role="user", content=request.input))
    else:
        # Images returned by tools wait here until the run of tool replies
        # ends, so parallel replies stay adjacent to their tool calls.
        # System messages do not end the run: they are hoisted below.
        tool_image_parts: list[dict] = []
        for item in request.input:
            if item.type == "function_call_output":
                tool_message, image_parts = _function_call_output_to_chat(item)
                messages.append(tool_message)
                tool_image_parts.extend(image_parts)
                continue
            converted = _convert_input_item(
                item,
                preserve_developer_role=preserve_developer_role,
                telemetry_model=telemetry_model,
                caller_agent=caller_agent,
                caller_client=caller_client,
            )
            if tool_image_parts and any(m.role != "system" for m in converted):
                messages.append(Message(role="user", content=tool_image_parts))
                tool_image_parts = []
            messages.extend(converted)
        if tool_image_parts:
            messages.append(Message(role="user", content=tool_image_parts))

    # Codex 0.136.0 sends BOTH `instructions` (the big system prompt)
    # AND `developer`-role items interleaved with the user turns.
    # After role mapping both become `system`. Qwen / Llama / Gemma
    # chat templates require:
    #   - at most ONE system message
    #   - at position 0
    # …otherwise `raise_exception('System message must be at the
    # beginning.')` fires mid-stream and Codex sees "stream
    # disconnected before completion".
    #
    # Concatenate every system message into a single one at index 0,
    # preserving their relative order so the per-turn `developer`
    # instructions sit *after* `instructions` (where Codex puts them
    # semantically — the per-turn directive refines the base system
    # prompt).
    if not preserve_developer_role:
        messages = _merge_system_messages(messages)

    tools = _convert_tools(
        request.tools,
        telemetry_model=telemetry_model,
        caller_agent=caller_agent,
        caller_client=caller_client,
    )
    tool_choice = _convert_tool_choice(request.tool_choice)
    # R14 task #293: ``text.format`` is the canonical Responses-spec
    # shape for structured output and wins when both are set; the
    # chat-style ``response_format`` field is the migration shim for
    # SDK clients that re-use the same payload across chat / responses
    # (openai-python, langchain, instructor, ell, llama-index).
    # Pre-fix, ``response_format`` was undeclared on ResponsesRequest
    # so Pydantic silently dropped it and the engine ran unconstrained
    # — the silent-correctness hazard the r5-E sweep exists to close.
    response_format = _convert_text_format(request.text)
    if response_format is None and request.response_format is not None:
        response_format = request.response_format

    return ChatCompletionRequest(
        model=request.model,
        messages=messages,
        # Mirror Anthropic adapter: forward None so the server-side
        # sampling cascade (request > CLI > alias > generation_config >
        # fallback) can fire. Hard-coding here would short-circuit it
        # at the first layer and rob Responses-compat clients of the
        # model author's curated defaults.
        temperature=request.temperature,
        top_p=request.top_p,
        cache_persist=request.cache_persist,
        # r6-A R6-H8: forward ``top_k`` so the Responses lane honours the
        # request-time sampling override. The schema-layer
        # ``_validate_nonnegative_int`` cap already 400'd pathological
        # values upstream; here we just thread the validated value
        # through to the sampler kwargs (matching ``seed`` /
        # ``reasoning_max_tokens`` parity).
        top_k=request.top_k,
        max_tokens=request.max_output_tokens,
        stream=request.stream,
        tools=tools,
        tool_choice=tool_choice,
        parallel_tool_calls=request.parallel_tool_calls,
        response_format=response_format,
        # Forward the per-request reasoning cap so the same enforcement
        # path used by /v1/chat/completions and /v1/messages applies on
        # /v1/responses (upstream vLLM PR #20859 backport).
        reasoning_max_tokens=request.reasoning_max_tokens,
        # #448 — forward ``reasoning_effort`` so the route-layer
        # ``maybe_apply_reasoning_effort`` translation fires on
        # /v1/responses too. The Responses spec expresses effort two
        # ways (top-level ``reasoning_effort`` OR nested
        # ``reasoning={"effort": ...}``); ``_resolve_reasoning_effort``
        # collapses them to the single chat-shape field the helper reads.
        # Without this the materialized ChatCompletionRequest carried
        # None and the translation silently no-op'd on this surface.
        reasoning_effort=_resolve_reasoning_effort(request),
        # H-11: forward the per-request seed so the Responses surface
        # honours determinism the same way /v1/chat/completions does.
        # Without this, the seed declared on ResponsesRequest would
        # parse, validate, and stop here — the ChatCompletionRequest
        # the rest of the pipeline reads would carry None.
        seed=request.seed,
        # R12-M2 (Mira r12 / finding R-1) — forward the two
        # thinking-control knobs so ``_resolve_enable_thinking``
        # (which the rest of the /v1/responses pipeline calls on the
        # materialized ``ChatCompletionRequest``) sees the client's
        # explicit choice. Without these the Responses surface had
        # no way to opt thinking models out of pre-injecting
        # ``<think>``, which made strict json_schema unusable on
        # thinking models (every request 422'd with
        # ``reason:"invalid_json"`` because the model exhausted the
        # token budget inside ``<think>`` before emitting JSON).
        chat_template_kwargs=request.chat_template_kwargs,
        enable_thinking=request.enable_thinking,
    )


def _to_text(value):
    """Coerce a ``Message.content`` of any supported shape to plain text.

    Defensive coercion: today every system message reaches the callers
    with string content (``_message_item_to_chat`` joins structured
    content parts), but a future path or a hand-crafted
    ``ChatCompletionRequest`` mutation could leave a list / dict there,
    and ``"\\n\\n".join([list, list])`` would raise ``TypeError``.
    """
    if isinstance(value, str):
        return value
    if hasattr(value, "model_dump"):
        value = value.model_dump(exclude_none=True)
    if isinstance(value, dict):
        return value.get("text") or ""
    if isinstance(value, list):
        return "\n".join(_to_text(v) for v in value)
    return ""


def _merge_system_messages(
    messages: list[Message], *, relocate_mid_conversation: bool = False
) -> list[Message]:
    """Collapse all system messages into one at index 0.

    ``relocate_mid_conversation`` opts into keeping MID-CONVERSATION
    system messages at their original position (folded into the next
    user turn) instead of hoisting them, which is what preserves the
    prefix cache. It is OFF by default and enabled only on the Anthropic
    lane. See :func:`_relocate_mid_conversation_systems` for why the two
    lanes differ: Codex sends ``developer`` items as durable instructions
    that must keep system authority, while Anthropic's mid-conversation
    system messages are ephemeral reminders by design.

    Codex 0.136.0 sends BOTH ``instructions`` (the big system prompt)
    AND ``developer``-role items interleaved with user turns. After role
    mapping both become ``system``. Qwen / Llama / Gemma chat templates
    require at most ONE system message at position 0 — otherwise
    ``raise_exception('System message must be at the beginning.')``
    fires mid-stream and Codex sees "stream disconnected".

    Defensive coercion: today every system message reaches this point
    with a string content (``_message_item_to_chat`` joins structured
    content parts), so the join would be safe for current callers. The
    explicit ``_to_text`` guard defends against future paths or hand-
    crafted ``ChatCompletionRequest`` mutations that leave a list / dict
    in ``content`` — without it, ``"\\n\\n".join([list, list])`` would
    raise ``TypeError: sequence item 0: expected str instance, list
    found`` mid-conversion.
    """

    # Branch on role presence, not on whether the merged text is truthy.
    # An empty / unsupported-shape `developer` item still appears as a
    # system-role message after `_message_item_to_chat`, so leaving the
    # list untouched when `system_texts` is empty would let a non-leading
    # system message reach Qwen / Llama / Gemma — the exact template
    # failure this function exists to prevent (raised in Codex review).
    has_system = any(m.role == "system" for m in messages)
    if not has_system:
        return messages

    # Index of the first non-system message. Everything at or before it is
    # "leading" and keeps the historical treatment; anything after it is a
    # MID-CONVERSATION system message and is handled below.
    first_body = next(
        (i for i, m in enumerate(messages) if m.role != "system"), len(messages)
    )
    only_leading = not any(m.role == "system" for m in messages[first_body:])

    if relocate_mid_conversation and not only_leading:
        messages = _relocate_mid_conversation_systems(messages, first_body)

    system_texts = [
        t for t in (_to_text(m.content) for m in messages if m.role == "system") if t
    ]
    non_system = [m for m in messages if m.role != "system"]
    if not system_texts:
        # System messages existed but contributed no usable text. Drop
        # them entirely rather than emit an empty system message, which
        # some templates also reject.
        return non_system
    merged = Message(role="system", content="\n\n".join(system_texts))
    return [merged] + non_system


#: Wrapper for a relocated mid-conversation system message. Claude Code uses
#: this exact tag for the reminders it injects into user turns upstream, so
#: models already read it as "an instruction, not something the human typed".
_MID_SYSTEM_OPEN = "<system-reminder>"
_MID_SYSTEM_CLOSE = "</system-reminder>"


def _relocate_mid_conversation_systems(
    messages: list[Message], first_body: int
) -> list[Message]:
    """Fold mid-conversation system messages into the NEXT user turn.

    Hoisting them into the leading system block (the historical
    behaviour) destroys the prefix cache. Measured on qwen3.6-35b, three
    renderings differing only in WHERE one nudge sits::

        A  no nudge                  input_tokens = 775
        B  nudge mid-array           input_tokens = 803
        C  nudge appended to system  input_tokens = 803   <- B == C

    B and C render identically, i.e. the mid-array message really was
    hoisted to the front. The front of the prompt therefore GROWS every
    time one arrives and everything behind it shifts, so the cache is
    invalidated at the system/first-user boundary. Measured cost: a warm
    prefix of 760 reused tokens dropped to 0 after a single injected
    system message, and stayed at 0 for every subsequent turn.

    This is not a rare shape. Claude Code injects a ``role: "system"``
    message into ``messages`` routinely — the "task tools haven't been
    used recently" nudge, the "date has changed" notice, and entering or
    leaving plan mode — always at the END of the array, right before the
    new user turn. Every one of those was a full re-prefill.

    Folding into the FOLLOWING user turn keeps the text at its true
    position, so everything before it is byte-identical to the previous
    request and stays cached. The trailing user turn is new on this
    request anyway, so nothing that was cacheable is disturbed.

    ALL-OR-NOTHING (codex r1 BLOCKING). If ANY mid-conversation system
    message has no following user turn to fold into, this returns
    ``messages`` untouched so the caller hoists every one of them, the
    historical way. Mixing the two strategies in one request inverts
    instruction order::

        system: base
        user:   ...
        system: enter plan mode      -> folded into the next user turn
        user:   plan this
        system: exit plan mode       -> no following user turn, hoisted

    The hoisted "exit plan mode" would land at the FRONT, ahead of the
    folded "enter plan mode" that came before it — the newest
    instruction rendered as the oldest, so the model could stay in plan
    mode after being told to leave. Losing the cache benefit on that
    request is the cheaper failure.

    CONTENT SHAPE IS PRESERVED (codex r1 BLOCKING). The target user
    message is rebuilt with ``model_copy`` and, when its content is a
    list of blocks, the reminder is inserted as a leading text part
    rather than flattening the list — otherwise an ``input_image`` /
    video / audio block on that turn would be silently dropped and an
    MLLM would answer without the image it was given.
    """
    # Relocate ONLY when every mid-conversation system message is
    # immediately followed (modulo other system messages) by a USER turn.
    # Otherwise bail and let the caller hoist them all.
    #
    # Two hazards this closes, both found in review:
    #
    #  * Mixing relocation and hoisting inverts instruction order — see
    #    ALL-OR-NOTHING in the docstring.
    #  * A system message sitting before an ASSISTANT turn GOVERNED that
    #    turn when the reply was generated. Carrying it forward to the
    #    next user turn renders it AFTER the reply it was meant to
    #    constrain, silently rewriting the history's meaning::
    #
    #        user:      t0
    #        system:    <governs the next reply>
    #        assistant: <reply>          <- generated under that system msg
    #        user:      t1
    #
    #    Claude Code's nudges are always immediately before the new user
    #    turn, so requiring that shape costs nothing on the path this
    #    optimisation exists for.
    tail = messages[first_body:]
    for i, msg in enumerate(tail):
        if msg.role != "system":
            continue
        nxt = next((m for m in tail[i + 1 :] if m.role != "system"), None)
        if nxt is None or nxt.role != "user":
            return messages

    out: list[Message] = list(messages[:first_body])
    pending: list[str] = []

    for msg in tail:
        if msg.role == "system":
            text = _to_text(msg.content)
            if text:
                pending.append(text)
            continue
        if pending and msg.role == "user":
            reminder = "\n".join(
                f"{_MID_SYSTEM_OPEN}\n{t}\n{_MID_SYSTEM_CLOSE}" for t in pending
            )
            out.append(_prepend_text_to_message(msg, reminder))
            pending = []
            continue
        out.append(msg)

    return out


def _prepend_text_to_message(msg: Message, prefix: str) -> Message:
    """Return a copy of ``msg`` with ``prefix`` inserted before its content.

    Preserves the content SHAPE: a string stays a string, a list of
    content blocks stays a list with one extra text block at the front,
    and every other field on the message is carried over via
    ``model_copy`` rather than reconstructed.
    """
    content = msg.content
    if isinstance(content, list):
        return msg.model_copy(
            update={"content": [{"type": "text", "text": prefix}, *content]}
        )
    body = _to_text(content)
    return msg.model_copy(update={"content": f"{prefix}\n\n{body}" if body else prefix})


def openai_to_responses(
    response: ChatCompletionResponse,
    model: str,
    request: ResponsesRequest,
    created_at: int,
    namespace_by_tool: dict[str, str] | None = None,
) -> ResponsesResponse:
    """
    Convert an OpenAI Chat Completions response to a Responses-API
    response shape.

    The ``output`` array is built in OpenAI Responses spec order:
        1. ``reasoning`` (when the model produced reasoning content)
        2. ``message`` (assistant text reply)
        3. ``function_call`` / ``computer_call`` (one per tool call)

    Yuki F4 / R10 (0.8.5 dogfood): the prior shim dropped
    ``message.reasoning_content`` entirely even though the
    chat-completions lane returned it for the SAME model + prompt. The
    top-level ``reasoning`` item closes the cross-lane parity gap so a
    Responses-API client walking ``output[i].type == "reasoning"`` finds
    the model's chain-of-thought summary.

    Ana C-06 (0.8.5 dogfood): when the request supplied
    ``tools=[{"type":"computer_20251022",...}]`` and the parser surfaced
    a ``function.name == "computer"`` call, emit a ``computer_call``
    item instead of ``function_call`` so the OpenAI Computer-Use SDK
    contract is honoured.

    ``namespace_by_tool`` (issue #2114) is the ``{function_name:
    namespace}`` mapping returned by
    :func:`normalize_responses_tool_types`; it is threaded to
    :func:`_build_tool_call_output_item` so each emitted ``function_call``
    re-attaches the MCP namespace Codex needs for routing.
    """
    output: list[ResponsesOutputItem] = []
    choice = response.choices[0] if response.choices else None

    uses_computer_use = request_uses_computer_use(request)

    if choice:
        # Yuki F4 / R10: emit ``reasoning`` BEFORE ``message`` so
        # walkers that consume ``output[]`` in order see the
        # spec-compliant sequence.
        reasoning_text = getattr(choice.message, "reasoning_content", None) or ""
        if reasoning_text:
            # R11-B codex r6 BLOCKING: scope reasoning ``incomplete``
            # to "mid-think cutoff" — finish_reason="length" AND no
            # downstream output (neither message body nor tool_calls).
            # Pre-fix this branch only checked ``message.content``,
            # missing the closed-``</think>`` + tool_call shape where
            # reasoning IS completed (the model left the thinking
            # block to reach the tool emit) and only the tool args
            # were truncated. The streaming surface already lands at
            # the wider check (``downstream_output_seen`` covers
            # text OR tool_calls) — this brings the non-stream
            # surface into parity.
            #
            downstream_output_seen = bool(
                (choice.message.content or "").strip() or choice.message.tool_calls
            )
            reasoning_item_status = (
                "incomplete"
                if (choice.finish_reason == "length" and not downstream_output_seen)
                else "completed"
            )
            output.append(
                _build_reasoning_output_item(
                    reasoning_text, status=reasoning_item_status
                )
            )

        text = choice.message.content or ""
        # D-MISSING-CONTENT-KEY (r12-7): emit the assistant message
        # item whenever the turn produced ANY visible text-side signal
        # (non-empty content) OR there is NO other structured output
        # (no reasoning, no tool_calls) representing the assistant's
        # reply. The empty-completion + ``finish_reason=stop`` case
        # (granite4-h-micro repro) lands here: pre-fix the entire
        # ``output`` array was empty so /v1/responses callers walking
        # ``output[i].content[0].text`` crashed on an out-of-bounds
        # index; post-fix a single ``message`` item with
        # ``content:[{type:"output_text",text:""}]`` is emitted so the
        # canonical shape walker stays addressable.
        #
        # Reasoning-only turns (closed thought → no answer) keep their
        # OpenAI-spec shape: only the ``reasoning`` item is emitted,
        # no empty message item. Tool-call-only turns likewise keep
        # their ``function_call``/``computer_call`` items as the
        # primary signal — the empty message item is only added when
        # NEITHER reasoning NOR tool_calls represent the assistant's
        # reply.
        has_tool_calls = bool(choice.message.tool_calls)
        has_reasoning = bool(reasoning_text)
        emit_message_item = bool(text) or not (has_tool_calls or has_reasoning)
        if emit_message_item:
            output.append(
                ResponsesOutputItem(
                    type="message",
                    id=f"msg_{uuid.uuid4().hex[:24]}",
                    role="assistant",
                    status="completed",
                    content=[
                        ResponsesOutputContent(type="output_text", text=text),
                    ],
                )
            )

        for tc in choice.message.tool_calls or []:
            output.append(
                _build_tool_call_output_item(tc, uses_computer_use, namespace_by_tool)
            )

    status = _convert_status(choice.finish_reason if choice else None)

    usage = _build_responses_usage(response)

    # R11-B (R11-M-F1): mirror the streaming surface — when the engine
    # cut off mid-generation under ``max_output_tokens``, surface a
    # structured ``incomplete_details.reason="max_output_tokens"`` block
    # alongside ``status="incomplete"`` so SDK consumers can distinguish
    # a budget-exhaust truncation from a stop-sequence / EOS completion.
    # Pre-R11 the non-stream path emitted ``status="incomplete"`` only.
    incomplete_details: dict | None = None
    if status == "incomplete":
        incomplete_details = {"reason": "max_output_tokens"}

    return ResponsesResponse(
        created_at=created_at,
        model=model,
        status=status,
        output=output,
        usage=usage,
        metrics=response.metrics,
        parallel_tool_calls=bool(request.parallel_tool_calls),
        tool_choice=request.tool_choice or "auto",
        tools=request.tools or [],
        metadata=request.metadata,
        instructions=request.instructions,
        # Yuki R6 / R7: echo truncation + service_tier on the envelope.
        # Truncation is a no-op at the engine level (see ResponsesRequest
        # docstring) but is echoed so migrating clients see the field
        # round-trip. ``service_tier`` is echoed as the requested value.
        truncation=request.truncation,
        service_tier=request.service_tier,
        incomplete_details=incomplete_details,
    )


def _build_reasoning_output_item(
    reasoning_text: str, *, status: str = "completed"
) -> ResponsesOutputItem:
    """Build the top-level ``reasoning`` output item (Yuki F4 / R10).

    Spec shape (OpenAI Responses):
        {"type":"reasoning","id":"rs_<hex>",
         "summary":[{"type":"summary_text","text":"..."}]}

    rapid-mlx does not run a separate summarization model — the
    ``summary_text`` carries the raw reasoning chain-of-thought
    verbatim. Large reasoning blobs are chunk-capped at the engine
    level via ``reasoning_max_tokens`` (upstream vLLM PR #20859),
    which already runs upstream of this adapter call.

    R11-B (R11-M-F1): ``status`` is parameterised so callers can flag a
    mid-think ``max_output_tokens`` cutoff as ``"incomplete"``. Defaults
    to ``"completed"`` for the common case.
    """
    return ResponsesOutputItem(
        type="reasoning",
        id=f"rs_{uuid.uuid4().hex[:24]}",
        status=status,
        summary=[{"type": "summary_text", "text": reasoning_text}],
    )


def _build_tool_call_output_item(
    tool_call,
    uses_computer_use: bool,
    namespace_by_tool: dict[str, str] | None = None,
) -> ResponsesOutputItem:
    """Translate one OpenAI ``ToolCall`` to a Responses-API output item.

    When the request used Computer-Use AND the tool call's function
    name is ``"computer"`` (the canonical UI-TARS function name —
    every emitted UI-TARS tool_call uses that name), emit a
    ``computer_call`` envelope per Ana C-06. The ``action`` field is
    parsed from the JSON arguments string and surfaced in the
    OpenAI-documented shape ``{"type": <verb>, ...kwargs}``.

    ``namespace_by_tool`` (issue #2114) is the ``{function_name:
    namespace}`` mapping returned by
    :func:`normalize_responses_tool_types`. When the emitted tool call's
    bare name is present, its originating MCP namespace is re-attached so
    Codex can route the ``function_call`` to the right server. Names not
    in the map (direct tools, or ambiguous collisions) leave ``namespace``
    at ``None``, which ``model_dump_json(exclude_none=True)`` omits.
    """
    if uses_computer_use and (tool_call.function.name or "") == "computer":
        action = _parse_computer_action(tool_call.function.arguments or "")
        return ResponsesOutputItem(
            type="computer_call",
            id=f"cu_{uuid.uuid4().hex[:24]}",
            call_id=tool_call.id,
            status="completed",
            action=action,
            pending_safety_checks=[],
        )
    return ResponsesOutputItem(
        type="function_call",
        id=f"fc_{uuid.uuid4().hex[:24]}",
        call_id=tool_call.id,
        name=tool_call.function.name,
        arguments=tool_call.function.arguments or "",
        status="completed",
        namespace=(namespace_by_tool or {}).get(tool_call.function.name or ""),
    )


def _parse_computer_action(arguments: str) -> dict:
    """Translate the UI-TARS canonical JSON arguments to a Responses
    ``computer_call.action`` envelope.

    UI-TARS parser emits arguments like::

        {"action": "click", "start_box": [128, 128]}

    The OpenAI Computer-Use spec uses ``type`` for the verb instead
    of ``action``. Map ``action`` → ``type`` and pass through the
    remaining kwargs verbatim so a downstream Computer-Use runtime
    can dispatch on ``action.type``.

    Defensive: invalid JSON, non-dict arguments, AND empty / missing
    arguments all degrade to a ``{"type": "unknown", "raw": "..."}``
    envelope. Returning ``{}`` would produce a ``computer_call.action``
    without a ``type`` field — harder for SDK dispatchers than the
    sentinel shape (codex r1 NIT on PR #817).
    """
    if not arguments:
        return {"type": "unknown", "raw": arguments}
    try:
        parsed = json.loads(arguments)
    except (ValueError, TypeError):
        return {"type": "unknown", "raw": arguments}
    if not isinstance(parsed, dict):
        return {"type": "unknown", "raw": arguments}
    out = dict(parsed)
    if "action" in out and "type" not in out:
        out["type"] = out.pop("action")
    # Even with valid JSON, a missing verb is still ambiguous — fall
    # back to the sentinel so the dispatcher can detect the gap.
    if "type" not in out:
        return {"type": "unknown", "raw": arguments}
    # R6-M2: OpenAI's Responses Computer-Use spec uses ``coordinate``
    # for the single-point verbs and ``path=[{"x":x,"y":y}, ...]`` for
    # ``drag`` (two-point). The UI-TARS parser emits the canonical
    # ``point`` / ``start_point`` / ``end_point`` keys (PR #812
    # contract — chat-completions OpenAI lane stays on those for
    # bytes-faithfulness with downstream OpenAI tool_call shape). The
    # Responses-lane translator folds the point-pair into the spec
    # ``path`` array shape. Anthropic's lane uses a different drag
    # shape (``start_coordinate`` + ``coordinate``); the per-lane
    # translators live next to the parser so the two adapters can't
    # drift.
    from ..tool_parsers.ui_tars_tool_parser import (
        translate_to_responses_spec_keys,
    )

    return translate_to_responses_spec_keys(out)


# ---------------------------------------------------------------------------
# Internal: input-item conversion
# ---------------------------------------------------------------------------


def _convert_input_item(
    item: ResponsesInputItem,
    *,
    preserve_developer_role: bool = False,
    telemetry_model: str | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
) -> list[Message]:
    """Translate one Responses-API input item to 0+ Chat messages."""
    if item.type == "message":
        return [
            _message_item_to_chat(
                item,
                preserve_developer_role=preserve_developer_role,
                telemetry_model=telemetry_model,
                caller_agent=caller_agent,
                caller_client=caller_client,
            )
        ]
    if item.type == "function_call":
        return [_function_call_to_chat(item)]
    if item.type == "reasoning":
        # The encrypted_content payload is opaque to non-OpenAI backends;
        # dropping reasoning items is the documented fallback. Codex
        # tolerates the absence — it doesn't re-display them anyway.
        return []
    # Unknown item types (local_shell_call, tool_search_call, etc.) are
    # OpenAI-side features Codex won't send to a third-party backend.
    # Silently drop them rather than 400 — defensive against future
    # additions on the OpenAI side.
    return []


_RESPONSES_TO_CHAT_ROLE = {
    # Responses-API "developer" is the new high-priority instruction role
    # (Codex CLI uses it for the system prompt). Qwen / Llama chat
    # templates only know system/user/assistant/tool, so the unmapped
    # "developer" raises `jinja2.TemplateError: Unexpected message role.`
    # mid-stream — visible to Codex as "stream disconnected".
    "developer": "system",
    "system": "system",
    "user": "user",
    "assistant": "assistant",
    "tool": "tool",
}


def _message_item_to_chat(
    item: ResponsesInputItem,
    *,
    preserve_developer_role: bool = False,
    telemetry_model: str | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
) -> Message:
    raw_role = item.role or "user"
    role = (
        "developer"
        if preserve_developer_role and raw_role == "developer"
        else _RESPONSES_TO_CHAT_ROLE.get(raw_role, raw_role)
    )
    content = item.content

    if isinstance(content, str):
        chat_content = (
            ""
            if content == ""
            else [
                normalize_responses_content_part(
                    {"type": "input_text", "text": content},
                    telemetry_model=telemetry_model,
                    caller_agent=caller_agent,
                    caller_client=caller_client,
                )
            ]
        )
    elif content is None:
        raise ValueError("Responses message content is required")
    else:
        parts = []
        for c in content:
            # input_text/output_text become Chat text parts; input_image
            # becomes Chat image_url. Unsupported or malformed blocks raise
            # here rather than producing an empty prompt.
            parts.append(
                normalize_responses_content_part(
                    c,
                    telemetry_model=telemetry_model,
                    caller_agent=caller_agent,
                    caller_client=caller_client,
                )
            )
        if not parts:
            raise ValueError("Responses message content must not be empty")
        chat_content = parts

    return Message(role=role, content=chat_content)


def _function_call_to_chat(item: ResponsesInputItem) -> Message:
    """Replay a prior assistant tool_call. ``call_id`` becomes the OpenAI
    tool_call_id, ``name`` + ``arguments`` populate the function payload.

    Arguments are kept as the original JSON string (the engine never
    re-parses tool_call arguments). Missing args fall back to ``{}``.
    """
    return Message(
        role="assistant",
        content="",
        tool_calls=[
            {
                "id": item.call_id or f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": item.name or "",
                    "arguments": item.arguments or "{}",
                },
            }
        ],
    )


def _is_tool_output_content(parts: list) -> bool:
    """Whether ``parts`` is a Responses content array of text and images.

    Any other list is the tool's own JSON and must stay JSON.
    """
    return bool(parts) and all(
        isinstance(part, dict)
        and (
            part.get("type") == "input_image"
            or (part.get("type") == "input_text" and isinstance(part.get("text"), str))
        )
        for part in parts
    )


def _function_call_output_to_chat(
    item: ResponsesInputItem,
) -> tuple[Message, list[dict]]:
    """Replay a tool result as a tool message plus any image content parts.

    A tool message is text-only, so images are returned separately for the
    caller to place in a user turn, labelled with the call they came from.
    Text parts are repeated there to keep captions next to their images.
    Other structured output is coerced to a JSON string.
    """
    out = item.output
    image_parts: list[dict] = []
    if isinstance(out, list) and _is_tool_output_content(out):
        text = "\n".join(part["text"] for part in out if part["type"] == "input_text")
        if any(part["type"] == "input_image" for part in out):
            image_parts.append(
                {
                    "type": "text",
                    "text": f"Images from function_call_output {item.call_id or ''}:",
                }
            )
            image_parts.extend(
                # Empty text is valid tool output but not a valid message part.
                normalize_responses_content_part(part)
                for part in out
                if part["type"] == "input_image" or part["text"]
            )
    elif isinstance(out, (dict, list)):
        text = json.dumps(out)
    elif out is None:
        text = ""
    else:
        text = str(out)
    return (
        Message(role="tool", content=text, tool_call_id=item.call_id or ""),
        image_parts,
    )


# ---------------------------------------------------------------------------
# Internal: tools, tool_choice, response_format
# ---------------------------------------------------------------------------


def _convert_tools(
    tools: list[dict] | None,
    *,
    telemetry_model: str | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
) -> list[ToolDefinition] | None:
    """Convert Responses-flat tool shape to Chat-nested.

    Responses: ``{type: "function", name, description, parameters}``
    Chat:      ``{type: "function", function: {name, description, parameters}}``

    Computer-Use (``computer_20251022``) is translated to a synthetic
    ``function`` tool named ``"computer"`` so the UI-TARS tool parser
    (which always emits ``function.name == "computer"``) sees a matching
    entry in the request. The original ``display_width`` /
    ``display_height`` / ``environment`` hints are placed in the
    function parameters' ``properties`` so they reach the chat template
    and the model can ground its actions to the actual screen geometry
    instead of guessing 0-1000 normalized coords.

    Other non-function tool types (web_search, image_generation,
    code_interpreter, file_search, …) trigger the F13 400 envelope
    — silent acceptance was the pre-0.8.5 behaviour and led migrating
    clients to believe their tool was being invoked.
    """
    if not tools:
        return None
    converted: list[ToolDefinition] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        ttype = t.get("type")
        if ttype == "function":
            # OpenAI's Responses-flat shape sometimes nests parameters under
            # ``parameters`` and sometimes alongside a ``strict`` flag; we
            # carry both through verbatim — engine layer expects nested.
            name = t.get("name") or t.get("function", {}).get("name", "")
            if not name:
                continue
            converted.append(
                ToolDefinition(
                    type="function",
                    function={
                        "name": name,
                        "description": t.get("description")
                        or t.get("function", {}).get("description", ""),
                        "parameters": t.get("parameters")
                        or t.get("function", {}).get("parameters")
                        or {"type": "object", "properties": {}},
                    },
                )
            )
        elif ttype == "computer_20251022":
            # Ana C-06: translate Computer-Use to the canonical
            # ``computer`` function tool. The UI-TARS tool parser ALWAYS
            # emits ``function.name == "computer"`` regardless of which
            # ``name`` field the caller supplied. We force the canonical
            # name here so the post-parse ``computer_call`` translation
            # in ``_build_tool_call_output_item`` (which keys off
            # ``function.name == "computer"``) lights up — even when
            # the caller submitted e.g. ``{type:"computer_20251022",
            # name:"screen"}``. Codex r2 BLOCKING (PR #817): keying the
            # downstream check on the original ``type`` instead of the
            # function name would require threading the tool-type
            # metadata through the engine surface; forcing the name at
            # the boundary is simpler and keeps the parser → adapter
            # contract intact. Screen geometry hints stay in the
            # parameters so the chat template / system prompt can
            # ground the model.
            geometry: dict = {
                "type": "object",
                "properties": {
                    "display_width": {"type": "integer"},
                    "display_height": {"type": "integer"},
                    "environment": {"type": "string"},
                },
                "_computer_use": {
                    "display_width": t.get("display_width"),
                    "display_height": t.get("display_height"),
                    "environment": t.get("environment"),
                },
            }
            converted.append(
                ToolDefinition(
                    type="function",
                    function={
                        # NB: hard-coded ``"computer"`` — see comment above.
                        "name": "computer",
                        "description": "Computer-Use (UI-TARS) GUI action tool",
                        "parameters": geometry,
                    },
                )
            )
        else:
            # Anything outside the allowlist — surface the F13 envelope.
            # The route-level ``validate_responses_tool_types`` normally
            # fires before we reach here, but keep this as defense-in-
            # depth so a future bypass still 400s instead of silently
            # dropping the tool entry.
            _raise_unsupported_tool_type(
                ttype or "<missing>",
                telemetry_model=telemetry_model,
                caller_agent=caller_agent,
                caller_client=caller_client,
            )
    return converted or None


def _convert_tool_choice(tool_choice: str | dict | None) -> str | dict | None:
    """Carry through string tool_choice; convert object shape to OpenAI's.

    Responses string values: ``"auto"`` | ``"none"`` | ``"required"`` —
    the same set OpenAI Chat expects, so they pass straight through.

    Object form on Responses is ``{type: "function", name: "..."}``;
    OpenAI Chat wants ``{type: "function", function: {name: "..."}}``.
    """
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return tool_choice
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and "name" in tool_choice:
            return {
                "type": "function",
                "function": {"name": tool_choice["name"]},
            }
    return None


def _convert_text_format(text: dict | None) -> ResponseFormat | None:
    """Map Responses ``text.format`` → Chat ``response_format``.

    ``text.format.type`` values:
    - ``"text"`` (default) → no response_format needed; return None
    - ``"json_schema"`` → ResponseFormat with the embedded schema
    - ``"json_object"`` → ResponseFormat type=json_object

    Anything else is silently passed through as None — the engine then
    runs unconstrained, matching what Codex would have got from OpenAI
    if it asked for an unsupported format type.
    """
    if not text:
        return None
    fmt = text.get("format")
    if not isinstance(fmt, dict):
        return None
    ftype = fmt.get("type")
    if ftype == "json_object":
        return ResponseFormat(type="json_object")
    if ftype == "json_schema":
        schema = fmt.get("schema") or fmt.get("json_schema")
        name = fmt.get("name") or "response"
        if not isinstance(schema, dict):
            return None
        return ResponseFormat(
            type="json_schema",
            json_schema=ResponseFormatJsonSchema(
                name=name,
                description=fmt.get("description"),
                schema=schema,
                strict=bool(fmt.get("strict", False)),
            ),
        )
    return None


# ---------------------------------------------------------------------------
# Internal: response building
# ---------------------------------------------------------------------------


def _convert_status(openai_finish_reason: str | None) -> str:
    """Map OpenAI ``finish_reason`` to Responses ``status``.

    ``"length"`` is the one Codex CLI reads specially — it surfaces as a
    follow-up prompt to extend. Engine cancellations become ``"failed"``;
    the rest are folded into ``"completed"``.
    """
    if openai_finish_reason == "cancelled":
        return "failed"
    if openai_finish_reason == "length":
        return "incomplete"
    return "completed"


def _build_responses_usage(response: ChatCompletionResponse) -> ResponsesUsage:
    if not response.usage:
        return ResponsesUsage()
    prompt = response.usage.prompt_tokens
    completion = response.usage.completion_tokens
    cached = 0
    if response.usage.prompt_tokens_details is not None:
        cached = response.usage.prompt_tokens_details.cached_tokens or 0
    # #591 P2 (item 6): floor-clamp before the upper clamp. A buggy engine
    # that surfaces a negative ``cached_tokens`` (uninitialized counter,
    # delta-arithmetic gone wrong) would otherwise pass through unchanged
    # and emit ``input_tokens_details.cached_tokens=-N`` on the wire,
    # which OpenAI clients (Codex CLI, openai-python) treat as a parse
    # error. ``max(0, ...)`` returns 0 — semantically equivalent to
    # "no cache hit info" and matches the absent-details shape below.
    cached = max(0, min(cached, prompt))
    reasoning = 0
    if response.usage.completion_tokens_details is not None:
        reasoning = response.usage.completion_tokens_details.reasoning_tokens or 0
    return ResponsesUsage(
        input_tokens=prompt,
        output_tokens=completion,
        total_tokens=prompt + completion,
        input_tokens_details={
            "cached_tokens": cached,
            "cache_write_tokens": 0,
        },
        output_tokens_details={"reasoning_tokens": reasoning},
    )
