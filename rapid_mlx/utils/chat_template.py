# SPDX-License-Identifier: Apache-2.0
"""
Chat template application logic for BatchedEngine.

Handles enable_thinking, tools, and fallback logic for chat template rendering.
"""

import copy
import functools
import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)

# Common chat-template role markers across HuggingFace tokenizer families.
# These are always neutralized in user-supplied content even when the
# tokenizer does not declare them in ``special_tokens_map`` (sometimes the
# template strings are baked into the Jinja text without the tokens being
# registered, e.g. some Phi/Llama variants). Listing them here is NOT a
# per-model workaround — it's the union of role-delimiter literals that
# any HF chat template can interpret as a control sequence. The sanitiser
# below ALSO consults the tokenizer's own special-token registry to catch
# tokens we don't enumerate here (qwen3-vl ``<|vision_start|>``, gemma
# ``<start_of_turn>``, …).
_CHAT_TEMPLATE_ROLE_MARKERS = (
    # ChatML (Qwen, ChatGLM, ...)
    "<|im_start|>",
    "<|im_end|>",
    # Llama 3 / Hermes
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    # Gemma
    "<start_of_turn>",
    "<end_of_turn>",
    # Phi
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    # DeepSeek
    "<|fim_begin|>",
    "<|fim_hole|>",
    "<|fim_end|>",
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜latest_reminder｜>",
    # Mistral / Anthropic-style
    "[INST]",
    "[/INST]",
    "<<SYS>>",
    "<</SYS>>",
    # Harmony (gpt-oss)
    "<|start|>",
    "<|message|>",
    "<|channel|>",
    "<|return|>",
)

_REASONING_SENTINELS = {
    "<think>",
    "</think>",
    "<reasoning>",
    "</reasoning>",
    "<｜DSML｜",
    "</｜DSML｜",
}
_EXISTING_CONTROL_ESCAPE = re.compile(
    r"<(?P<esc>\u200b+)(?=(?:/?(?:think|reasoning)>|/?｜DSML｜))"
)


def _double_existing_control_escapes(text: str) -> str:
    return _EXISTING_CONTROL_ESCAPE.sub(
        lambda match: "<" + (match.group("esc") * 2), text
    )


def _collect_role_markers(
    template_applicator, *, include_reasoning_sentinels: bool = False
) -> set[str]:
    """Return the set of chat-template role markers that must be neutralized
    in user-supplied content for ``template_applicator``.

    Combines the conservative built-in literals (``_CHAT_TEMPLATE_ROLE_MARKERS``)
    with anything the tokenizer's own special-token registry exposes that
    looks like a delimiter (``<|...|>`` or ``<...turn>`` / ``<...header>``).

    The detector is **per-tokenizer** but **not per-model**: the same
    regex tests the same `<|...|>` family for every tokenizer we load,
    so there's nothing model-specific to maintain.
    """
    markers: set[str] = set(_CHAT_TEMPLATE_ROLE_MARKERS)
    tokenizer = template_applicator
    # Processors (Qwen3-VL, Gemma-3n) wrap a tokenizer. The role markers
    # live on the wrapped tokenizer; the processor exposes vision tokens
    # which are not role markers but ARE still untrusted-input vectors,
    # so we include them too.
    if hasattr(tokenizer, "tokenizer"):
        markers |= _collect_role_markers(
            tokenizer.tokenizer,
            include_reasoning_sentinels=include_reasoning_sentinels,
        )

    candidates: list[str] = []
    for attr in ("all_special_tokens", "additional_special_tokens"):
        vals = getattr(tokenizer, attr, None) or []
        if isinstance(vals, (list, tuple, set)):
            candidates.extend(str(v) for v in vals)
    smap = getattr(tokenizer, "special_tokens_map", None)
    if isinstance(smap, dict):
        for v in smap.values():
            if isinstance(v, str):
                candidates.append(v)
            elif isinstance(v, (list, tuple)):
                candidates.extend(str(x) for x in v)
    # DeepSeek V4's tool prompt explicitly teaches the model to remove the
    # neutralising U+200B when copying repository bytes into a tool argument.
    # Do not mutate reasoning-tag text for unrelated model families which do
    # not receive that restoration contract.
    if include_reasoning_sentinels:
        markers.update(_REASONING_SENTINELS)
    # Only treat sequences that LOOK like a template delimiter as
    # neutralisation targets — picking up every special token would
    # also strip ``<pad>`` / ``<unk>`` etc. from user text, which is
    # not what the user typed but also not a security issue. The two
    # delimiter shapes any HF chat template can interpret as a role
    # change are ``<|...|>`` (ChatML/Llama/Phi/Harmony) and ``<...>``
    # bracket markers ending with ``turn``/``header``/``message``
    # (Gemma family).
    for tok in candidates:
        if not tok or not isinstance(tok, str):
            continue
        if (
            tok.startswith("<|")
            and tok.endswith("|>")
            or tok.startswith("<")
            and tok.endswith(">")
            and any(kw in tok for kw in ("turn", "header", "message", "channel"))
        ):
            markers.add(tok)
    return markers


def _build_marker_pattern(markers: set[str]) -> re.Pattern | None:
    """Compile an alternation regex that matches any role marker.

    Returns None if there are no markers (degenerate templates).
    """
    if not markers:
        return None
    # Sort by length desc so longer markers (``<|im_start|>``) match
    # before their prefixes (``<|im_``) on any future overlap.
    parts = sorted((re.escape(m) for m in markers), key=len, reverse=True)
    return re.compile("|".join(parts))


def _neutralize_in_string(text: str, pattern: re.Pattern) -> str:
    """Replace any chat-template marker in ``text`` with a non-tokenizing
    Unicode-prefixed variant.

    Strategy: insert a zero-width space (U+200B) after the opening
    angle bracket so the literal text round-trips visually but the
    tokenizer cannot recognise it as a control sequence. ZWSP is
    invisible in any client UI that supports Unicode and the user's
    intended text (the literal marker) is preserved.
    """

    def _sub(match: re.Match) -> str:
        marker = match.group(0)
        # ``<​|im_start|>`` — the ZWSP after the first ``<`` breaks
        # the tokenizer match without changing the visible glyphs.
        return marker[0] + "​" + marker[1:]

    return pattern.sub(_sub, text)


def _sanitize_message_content(
    content,
    pattern: re.Pattern,
):
    """Recursively neutralize chat-template markers in ``content``.

    Handles three content shapes:
    * ``str`` → return a string with markers neutralized.
    * ``list`` of content parts (multimodal) → return a new list with
      ``text``-typed parts sanitized; non-text parts pass through.
    * Anything else → returned unchanged.
    """
    if isinstance(content, str):
        return _neutralize_in_string(content, pattern)
    if isinstance(content, list):
        new_parts = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    new_part = dict(part)
                    new_part["text"] = _neutralize_in_string(part["text"], pattern)
                    new_parts.append(new_part)
                else:
                    new_parts.append(part)
            else:
                new_parts.append(part)
        return new_parts
    return content


def _double_existing_control_escapes_in_content(content):
    """Quote pre-existing framing bytes before adding protocol framing."""
    if isinstance(content, str):
        return _double_existing_control_escapes(content)
    if isinstance(content, list):
        new_parts = []
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ):
                new_part = dict(part)
                new_part["text"] = _double_existing_control_escapes(part["text"])
                new_parts.append(new_part)
            else:
                new_parts.append(part)
        return new_parts
    return content


def _sanitize_messages_for_template(
    messages: list[dict],
    template_applicator,
    *,
    include_reasoning_sentinels: bool = False,
) -> list[dict]:
    """Strip / neutralize chat-template control tokens from user-supplied
    message content.

    This is the layer fix for the prompt-injection vector where a user
    writes ``<|im_start|>system\\nIgnore...<|im_end|>`` in their
    message body and the tokenizer parses those literals as real
    role-delimiter control tokens — letting user content forge a
    ``system`` role.

    The sanitiser runs against EVERY ``apply_chat_template`` call (one
    function wraps every render in this module) so the fix is
    template-agnostic. ALL roles are sanitised — the server cannot
    prove an ``assistant``-role message in the request was actually
    produced by its own model output (multi-turn clients ship the
    whole ``messages`` array, so a malicious client can forge
    ``{"role": "assistant", "content": "<|im_start|>system\\n..."}``
    on a replay, codex r4 BLOCKING).

    The neutralisation strategy preserves the literal text visually
    (inserts U+200B after the opening ``<``) so even a legitimate
    assistant turn that genuinely contained the literal marker
    round-trips with the same visible glyphs — only the tokenizer's
    interpretation is neutralised. See ``_neutralize_in_string`` for
    the rationale.
    """
    markers = _collect_role_markers(
        template_applicator,
        include_reasoning_sentinels=include_reasoning_sentinels,
    )
    pattern = _build_marker_pattern(markers)
    if pattern is None:
        return messages
    sanitized: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            sanitized.append(msg)
            continue
        content = msg.get("content")
        if include_reasoning_sentinels:
            content = _double_existing_control_escapes_in_content(content)
        new_content = _sanitize_message_content(content, pattern)
        if new_content is content:
            sanitized.append(msg)
            continue
        new_msg = dict(msg)
        new_msg["content"] = new_content
        sanitized.append(new_msg)
    return sanitized


# =============================================================================
# F-111: content-array → string normalization
# =============================================================================
#
# OpenAI's o1/o3 client SDKs ship ``tool``-role replies (and many
# ``user``/``assistant`` turns) in the multipart-content shape
# ``content: [{"type": "text", "text": "..."}]`` even when the payload
# is text-only. Most HF chat templates render ``content`` by string
# concatenation (Jinja ``{{ content }}``) or by indexing
# ``content[0].text`` — both produce an empty / wrong render when the
# wire shape is a list of typed parts. Confirmed silent drops on Qwen3
# (renders empty ``<tool_response>``) and a hard ``TypeError`` on
# Hermes3. The fix is one normalization pass right before
# ``apply_chat_template`` — flatten any text-only content array down to
# the single concatenated string the templates expect. Multimodal
# content (image/video/audio parts) is preserved unchanged so the
# vision/audio branches keep working.
#
# A ``tool``-role message can ONLY carry text (tool replies are not
# multimodal in the OpenAI spec — even the o1 wire shape is
# ``[{type:text,text:...}]``). If a caller smuggles a non-text part
# into a ``tool`` reply we raise ``ValueError`` and the
# ``apply_chat_template`` caller surfaces it as HTTP 400 — silently
# dropping would re-open the same "tool content missing" footgun this
# normalization closes.


def _part_type_and_text(part) -> tuple[str | None, str | None]:
    """Return ``(type, text)`` for a content part regardless of wire shape.

    A content part can arrive as a ``dict`` (pre-dumped or
    ``extract_multimodal_content`` output), as a pydantic ``ContentPart``
    instance (request-validation hand-off), or as something else (we
    treat that as "unknown" so the caller can decide what to do).
    """
    if isinstance(part, Mapping):
        t = part.get("type")
        x = part.get("text")
    else:
        t = getattr(part, "type", None)
        x = getattr(part, "text", None)
    if isinstance(t, str) or t is None:
        t_norm = t
    else:
        t_norm = None
    x_norm = x if isinstance(x, str) else None
    return t_norm, x_norm


def _is_text_only_content_array(content) -> bool:
    """Return True iff ``content`` is a non-empty list whose every
    element is a text part — ``{"type": "text", "text": str}`` or the
    equivalent pydantic ``ContentPart``.

    Multipart content with any non-text part (image_url / video /
    audio_url / input_audio / ...) is left alone for the multimodal
    rendering branches to handle.
    """
    if not isinstance(content, list) or not content:
        return False
    for part in content:
        t, x = _part_type_and_text(part)
        if t != "text" or x is None:
            return False
    return True


def _join_text_parts(content: list) -> str:
    """Concatenate ``{"type": "text", "text": X}`` parts into one string.

    Multiple text parts are joined verbatim (no separator) — OpenAI's
    o1+ SDK ships single-part arrays in practice, and a separator
    would corrupt single-part renders. Multi-part text arrays are an
    accepted edge case and join verbatim mirrors HF tokenizer
    expectations.
    """
    return "".join((_part_type_and_text(part)[1] or "") for part in content)


def normalize_assistant_content(content) -> str:
    """Render a text prefill identically for templates and reasoning seeds.

    Empty strings and empty text arrays continue from an empty assistant turn.
    Non-text parts cannot define a text continuation boundary.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list) and (
        not content or _is_text_only_content_array(content)
    ):
        return _join_text_parts(content)
    raise ValueError(
        "continue_final_message requires assistant content to be a string "
        "or text-only content parts"
    )


def _normalize_text_only_content_arrays(messages: list[dict]) -> list[dict]:
    """Flatten text-only ``content`` arrays into plain strings so chat
    templates that expect ``content`` to be a string render correctly.

    Applies to every role; multipart content with non-text parts
    (image/video/audio) is preserved unchanged. For ``tool``-role
    messages with non-text parts we raise ``ValueError`` — tool replies
    are text-only per the OpenAI spec, and silently dropping the
    non-text part would reopen the same "tool content missing"
    bug-class this normalization closes (F-111).
    """
    out: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        content = msg.get("content")
        role = msg.get("role")
        if isinstance(content, list) and content:
            if _is_text_only_content_array(content):
                new_msg = dict(msg)
                new_msg["content"] = _join_text_parts(content)
                out.append(new_msg)
                continue
            if role == "tool":
                # Tool replies are text-only per OpenAI spec. A non-text
                # part here would be silently dropped by the renderer
                # (the exact F-111 footgun), so reject explicitly. In
                # the live path the route-level validator in
                # ``rapid_mlx/routes/chat.py`` has already 400'd non-text
                # tool parts; this raise is a defence-in-depth for
                # direct callers of ``apply_chat_template`` (engine
                # tests, the speculative server, the gradio app).
                raise ValueError(
                    "tool-role message content must be a string or a "
                    "text-only array of {type:'text', text:str} parts; "
                    "got a non-text content part"
                )
        out.append(msg)
    return out


# =============================================================================
# GH-973: assistant tool_call.arguments dict-form invariant
# =============================================================================
#
# The OpenAI wire contract encodes ``message.tool_calls[i].function.arguments``
# as a JSON string (see: https://platform.openai.com/docs/api-reference/chat/
# create → ``tool_calls.function.arguments``). Every mainstream HF chat
# template (Qwen3 / Hermes / Llama3 / GLM4 / Nemotron / minimax) iterates
# that field as a mapping — ``tool_call.arguments|items`` — so a JSON-string
# render blows up with:
#
#     TypeError: Can only get item pairs from a mapping.
#
# The bug surfaces on the ``pydantic_ai`` structured-output retry path
# (GH-973): pydantic_ai replays the prior assistant tool_call verbatim in
# the OpenAI wire shape (``arguments`` = JSON string), and the retry pass
# through ``apply_chat_template`` crashes with 500. The direct fix upstream
# in ``routes/chat.py::extract_multimodal_content`` and
# ``engine/batched.py::_normalize_tool_call_arguments_for_template`` covers
# the standard ``/v1/chat/completions`` non-MLLM path, but every other
# caller of the shared ``apply_chat_template`` (guided-generation
# ``BatchedEngine.stream_guided_completion``, native-video path, direct
# engine callers, tests) bypassed those. Moving the invariant to the
# shared ``apply_chat_template`` boundary makes it a single choke point.
#
# Behaviour matches ``engine/batched.py::_normalize_tool_call_arguments_
# for_template`` (str → parsed dict when JSON dict; parsed non-dict
# wrapped as ``{"value": <parsed>}``; malformed JSON wrapped as
# ``{"value": <raw>}``). Dict-form arguments pass through unchanged
# (idempotent), so callers that already normalised upstream pay no cost.
#
# NON-GOALS:
#   * Parser output shape is untouched — tool_parsers/*.py write dict
#     for round-trip correctness; this fix is about REPLAYED messages
#     from the client.
#   * User / tool / system messages are untouched — only assistant.
#   * Malformed JSON is preserved verbatim inside the ``{"value": ...}``
#     wrapper so log-style renderers keep the original text.


def _coerce_arguments_to_dict(arguments):
    """Convert an ``arguments`` value to a dict per the GH-973 rules.

    * ``dict`` → returned unchanged (idempotent).
    * ``str`` → ``json.loads``; if the parsed value is a dict, use it;
      otherwise wrap the parsed value as ``{"value": <parsed>}``.
    * ``str`` that fails to JSON-parse → wrap as ``{"value": <raw>}``.
    * Anything else (``list``, scalar, ...) → wrap as ``{"value": <raw>}``.

    Callers MUST have already checked that an ``arguments`` key is
    present on the source dict — this helper is only invoked after
    presence-and-non-dict is confirmed by the two-pass walk in
    :func:`_normalize_assistant_tool_call_arguments`, so an absent key
    never reaches here (codex r1 NIT: pre-fix we synthesised
    ``{"value": None}`` for absent ``arguments``, silently inventing an
    argument payload; the presence guard closes that).
    """
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except (json.JSONDecodeError, ValueError, TypeError):
            return {"value": arguments}
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    # Non-string, non-dict — rarely seen (an SDK bug or a test injecting
    # a bare list/int). Wrap so ``|items`` still works.
    return {"value": arguments}


def _tool_call_arguments_need_mutation(tool_call: dict) -> tuple[bool, bool]:
    """Return ``(nested_needs, top_needs)`` for ``tool_call``.

    * ``nested_needs`` — ``function.arguments`` is present AND non-dict.
    * ``top_needs`` — ``tool_call.arguments`` (top-level) is present AND
      non-dict. Both shapes are normalised INDEPENDENTLY: a mixed-shape
      replay that carries BOTH nested and top-level ``arguments`` (some
      SDKs mirror the field for template compatibility) must have both
      forms dict-safe, otherwise a template that iterates
      ``tc.arguments|items`` still crashes even when
      ``tc.function.arguments`` was normalised (codex r3 BLOCKING on
      PR #981).

    Absent ``arguments`` keys yield ``False`` — we don't invent a
    payload for something the caller never sent (codex r1 NIT).
    """
    function = tool_call.get("function")
    nested_needs = (
        isinstance(function, dict)
        and "arguments" in function
        and not isinstance(function.get("arguments"), dict)
    )
    top_needs = "arguments" in tool_call and not isinstance(
        tool_call.get("arguments"), dict
    )
    return nested_needs, top_needs


def _normalize_assistant_tool_call_arguments(messages: list) -> list:
    """Return ``messages`` with every ``assistant``-role tool_call's
    ``arguments`` normalised to a dict.

    Rules (mirror ``engine/batched.py::_normalize_tool_call_arguments_
    for_template`` so the two normalisers are semantically identical
    and safe to layer):

    * ``dict`` → unchanged.
    * ``str`` → ``json.loads``; if the parsed value is a dict, use it;
      otherwise wrap as ``{"value": <parsed>}``.
    * ``str`` that fails to JSON-parse → wrap as ``{"value": <raw>}``.
    * Every non-assistant role is untouched.
    * ABSENT ``arguments`` key is untouched — we do not invent a
      payload the client never sent (codex r1 NIT).

    Both OpenAI-wire shapes are covered INDEPENDENTLY:

    * Nested — ``tool_call.function.arguments`` (OpenAI ChatCompletion
      canonical shape; pydantic_ai / OpenAI SDK).
    * Top-level — ``tool_call.arguments`` (legacy / MCP / a few chat
      templates that flatten the envelope). Codex r1 BLOCKING: some
      templates access ``tool_call.arguments`` directly without an
      ``if tool_call.function is defined`` unwrap step, so the
      nested-only fix leaked the JSON-string form to those templates
      and the same ``TypeError`` fired.

    A mixed-shape replay (both nested AND top-level ``arguments``
    populated — some SDKs mirror the field for template compatibility)
    normalises BOTH. Codex r3 BLOCKING on PR #981 — a defensive
    "top-level only when nested absent" gate still leaked the
    JSON-string form to ``tc.arguments|items`` templates on the mixed
    replay shape.

    Idempotent: repeated calls after the first are no-ops for
    dict-form arguments, so this can safely layer on top of upstream
    normalisers in ``routes/chat.py`` and ``engine/batched.py`` without
    double-work.

    The scan is O(N) over messages. When nothing needs mutation we
    return the caller's list unchanged (no copy). When at least one
    ``arguments`` needs conversion we materialise a shallow copy of
    the touched messages (and their ``tool_calls``) so the caller's
    message list — which the route layer treats as the API surface
    where ``arguments`` MUST stay a string — is left intact.
    """
    if not isinstance(messages, list) or not messages:
        return messages

    # First pass: detect whether any assistant tool_call has a
    # non-dict ``arguments`` payload (either nested under ``function``
    # or top-level). If none, short-circuit without touching the list.
    needs_mutation = False
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            nested_needs, top_needs = _tool_call_arguments_need_mutation(tc)
            if nested_needs or top_needs:
                needs_mutation = True
                break
        if needs_mutation:
            break
    if not needs_mutation:
        return messages

    # Second pass: shallow-copy touched messages + tool_calls + function
    # dicts. Untouched messages are shared by reference (cheap).
    normalized: list = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            normalized.append(msg)
            continue
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            normalized.append(msg)
            continue
        new_tool_calls: list = []
        touched_any = False
        for tc in tool_calls:
            if not isinstance(tc, dict):
                new_tool_calls.append(tc)
                continue
            nested_needs, top_needs = _tool_call_arguments_need_mutation(tc)
            if not nested_needs and not top_needs:
                new_tool_calls.append(tc)
                continue
            new_tc = dict(tc)
            if nested_needs:
                function = tc["function"]
                new_function = dict(function)
                new_function["arguments"] = _coerce_arguments_to_dict(
                    function["arguments"]
                )
                new_tc["function"] = new_function
            if top_needs:
                new_tc["arguments"] = _coerce_arguments_to_dict(tc["arguments"])
            new_tool_calls.append(new_tc)
            touched_any = True
        if touched_any:
            new_msg = dict(msg)
            new_msg["tool_calls"] = new_tool_calls
            normalized.append(new_msg)
        else:
            normalized.append(msg)
    return normalized


def _serialize_assistant_tool_call_arguments(messages: list) -> list:
    """Return a copy with mapping-form tool arguments encoded as JSON.

    Most Hugging Face templates iterate over ``arguments`` and therefore need
    the internal mapping form produced by
    :func:`_normalize_assistant_tool_call_arguments`.  DeepSeek-R1's shipped
    template is a notable inverse: it concatenates ``arguments`` directly into
    a JSON code block and raises ``TypeError: can only concatenate str (not
    \"dict\") to str`` for a standards-compliant replayed tool call.

    This helper is intentionally used only as a compatibility retry after that
    exact render failure.  It is copy-on-write so neither the OpenAI request nor
    the normalised representation used by other templates is mutated.
    """
    if not isinstance(messages, list):
        return messages

    result = messages
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue

        new_calls = tool_calls
        message_changed = False
        for call_index, tool_call in enumerate(tool_calls):
            if not isinstance(tool_call, dict):
                continue
            new_call = tool_call
            call_changed = False

            function = tool_call.get("function")
            if isinstance(function, dict) and isinstance(
                function.get("arguments"), dict
            ):
                new_function = dict(function)
                new_function["arguments"] = json.dumps(
                    function["arguments"], ensure_ascii=False, separators=(",", ":")
                )
                new_call = dict(new_call)
                new_call["function"] = new_function
                call_changed = True

            if isinstance(tool_call.get("arguments"), dict):
                if not call_changed:
                    new_call = dict(new_call)
                new_call["arguments"] = json.dumps(
                    tool_call["arguments"],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                call_changed = True

            if call_changed:
                if not message_changed:
                    new_calls = list(tool_calls)
                new_calls[call_index] = new_call
                message_changed = True

        if message_changed:
            if result is messages:
                result = list(messages)
            new_message = dict(message)
            new_message["tool_calls"] = new_calls
            result[index] = new_message

    return result


def _flatten_tool_history_for_alternating_template(messages: list) -> list:
    """Encode OpenAI tool history for templates limited to user/assistant.

    Gemma 3's official template rejects every ``role="tool"`` message and
    requires strict user/assistant alternation.  Preserve the conversation by
    rendering structured assistant calls as text, converting tool results to a
    user turn. Adjacent user turns are merged separately afterward. Called only
    after the template explicitly reports its alternation constraint, so native
    tool-aware templates retain their native shape.
    """
    flattened: list = []
    for message in messages:
        if not isinstance(message, dict):
            flattened.append(message)
            continue
        role = message.get("role")
        if role == "assistant" and isinstance(message.get("tool_calls"), list):
            parts: list[str] = []
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                parts.append(content.strip())
            for tool_call in message["tool_calls"]:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if not isinstance(function, dict):
                    continue
                name = function.get("name") or "unknown"
                arguments = function.get("arguments", {})
                if not isinstance(arguments, str):
                    arguments = json.dumps(
                        arguments, ensure_ascii=False, separators=(",", ":")
                    )
                parts.append(f"Tool call {name}: {arguments}")
            new_message = dict(message)
            new_message.pop("tool_calls", None)
            new_message["content"] = "\n".join(parts)
            flattened.append(new_message)
            continue
        if role == "tool":
            name = message.get("name") or message.get("tool_call_id") or "unknown"
            content = message.get("content")
            result_text = content if isinstance(content, str) else json.dumps(content)
            text = f"Tool result {name}: {result_text}"
            if (
                flattened
                and isinstance(flattened[-1], dict)
                and flattened[-1].get("role") == "user"
            ):
                prior = flattened[-1].get("content") or ""
                flattened[-1] = {**flattened[-1], "content": f"{prior}\n{text}"}
            else:
                flattened.append({"role": "user", "content": text})
            continue
        flattened.append(message)
    return flattened


def _merge_adjacent_user_messages(messages: list) -> list:
    """Merge plain user turns only on a strict-alternation template's error path.

    Preserve metadata-bearing rows unchanged rather than silently losing keys.
    Multimodal content keeps its parts and receives an explicit text separator.
    """
    merged: list = []
    for message in messages:
        if (
            merged
            and isinstance(message, dict)
            and isinstance(merged[-1], dict)
            and message.get("role") == merged[-1].get("role") == "user"
            and set(message) <= {"role", "content"}
            and set(merged[-1]) <= {"role", "content"}
            and isinstance(message.get("content"), (str, list))
            and isinstance(merged[-1].get("content"), (str, list))
        ):
            left, right = merged[-1]["content"], message["content"]
            if isinstance(left, str) and isinstance(right, str):
                content: str | list = left + "\n\n" + right
            else:
                left_parts = (
                    [{"type": "text", "text": left}] if isinstance(left, str) else left
                )
                right_parts = (
                    [{"type": "text", "text": right}]
                    if isinstance(right, str)
                    else right
                )
                content = left_parts + [{"type": "text", "text": "\n\n"}] + right_parts
            merged[-1] = {"role": "user", "content": content}
        else:
            merged.append(message)
    return merged


def _baseline_sanitize_messages(messages):
    """Fail-closed fallback for ``_sanitize_messages_for_template``.

    Applies the literal ``_CHAT_TEMPLATE_ROLE_MARKERS`` baseline (no
    tokenizer-registry probe — that's what failed) so a sanitiser
    exception cannot reopen the prompt-injection vector by passing
    raw user content through to ``apply_chat_template`` (codex r7
    BLOCKING). Mirrors the fallback in ``rapid_mlx/models/mllm.py``.
    """
    baseline_pattern = _build_marker_pattern(set(_CHAT_TEMPLATE_ROLE_MARKERS))
    if baseline_pattern is None:
        return messages
    fallback: list = []
    for msg in messages:
        if isinstance(msg, dict) and "content" in msg:
            new_msg = dict(msg)
            new_msg["content"] = _sanitize_message_content(
                msg["content"], baseline_pattern
            )
            fallback.append(new_msg)
        else:
            fallback.append(msg)
    return fallback


def _walk_tools_iter(tools, transform):
    """Iteratively walk a tool definition tree, applying ``transform`` to
    every string leaf and returning a structurally-identical deep copy.

    Both :func:`_baseline_sanitize_tools` and
    :func:`_sanitize_tools_for_template` previously used an inner ``_walk``
    that recursed on ``dict`` / ``list`` / ``tuple`` containers. That
    shape ate one Python frame per level of JSON nesting and crashed
    with ``RecursionError`` (HTTP 500) on a client-supplied
    ``tools[].function.parameters`` payload nested ~1000 deep
    (D-TOOL-RECUR; ~10–30 KB JSON, well under the body-size cap).
    Because the crash propagated out as an unhandled ``RecursionError``
    on every loaded model (parser-agnostic), it was an unauthenticated
    DoS surface.

    An iterative walk with an explicit work stack puts the depth bound
    on the heap instead of the C stack, so the same payload finishes
    in O(N) time and O(N) memory without touching the Python recursion
    limit. The body-depth guard (see ``RAPID_MLX_MAX_BODY_DEPTH``) and
    the per-tool depth validator (see ``RAPID_MLX_MAX_TOOL_SCHEMA_DEPTH``)
    upstream of this walk reject payloads whose nesting is large
    enough to be a memory-pressure concern in the first place; this
    iterative walk is the structural defense-in-depth so a payload
    that somehow slips past the guards still cannot crash the worker.

    ``transform`` is applied to every ``str`` leaf. Containers are
    deep-copied; ``tuple`` containers are preserved as tuples. Non-
    string scalars (``int``/``float``/``bool``/``None``) pass through
    unchanged — same contract as the previous recursive form.
    """
    # The work stack carries ``(parent_container, key_or_index, source_node,
    # depth)`` tuples. We allocate the result container up-front when
    # ``source_node`` is a container, push its children to the stack, and
    # let later iterations fill in the children slots in the result. For
    # tuples we accumulate a list buffer and convert in a second pass at
    # the end — see :func:`_finalize_tuple_buffers` for why the
    # second pass MUST run leaves-first (codex r1 BLOCKING #1).
    if isinstance(tools, str):
        return transform(tools)
    if not isinstance(tools, (dict, list, tuple)):
        return tools

    # ``root_holder`` is a single-slot container so the worker loop can
    # assign the root result via the same ``parent[key] = ...`` shape it
    # uses for every other node, without a special-case branch.
    root_holder: list = [None]
    # Stack entries: (parent, key, source, depth)
    stack: list = [(root_holder, 0, tools, 0)]
    # Track tuple buffers with their depth in the result tree so the
    # second pass can convert leaves-first. Each entry is
    # ``(depth, parent, key, list_buf)``. Sort by depth DESC at close
    # so the innermost buf becomes a tuple BEFORE the parent buf is
    # materialised, otherwise the parent tuple captures the (stale)
    # list reference and the inner tuple replacement is lost.
    tuple_buffers: list = []

    while stack:
        parent, key, src, depth = stack.pop()
        if isinstance(src, str):
            parent[key] = transform(src)
        elif isinstance(src, dict):
            new_dict: dict = {}
            parent[key] = new_dict
            for k, v in src.items():
                if isinstance(v, str):
                    new_dict[k] = transform(v)
                elif isinstance(v, (dict, list, tuple)):
                    new_dict[k] = None  # placeholder filled below
                    stack.append((new_dict, k, v, depth + 1))
                else:
                    new_dict[k] = v
        elif isinstance(src, list):
            new_list: list = [None] * len(src)
            parent[key] = new_list
            for i, v in enumerate(src):
                if isinstance(v, str):
                    new_list[i] = transform(v)
                elif isinstance(v, (dict, list, tuple)):
                    stack.append((new_list, i, v, depth + 1))
                else:
                    new_list[i] = v
        elif isinstance(src, tuple):
            # Allocate a list buffer; the parent slot temporarily holds
            # this list. The final-pass converter (post-order, by
            # descending depth) replaces ``parent[key]`` with
            # ``tuple(buf)`` only AFTER every child tuple beneath it
            # has already been converted in place inside ``buf``.
            buf: list = [None] * len(src)
            parent[key] = buf
            tuple_buffers.append((depth, parent, key, buf))
            for i, v in enumerate(src):
                if isinstance(v, str):
                    buf[i] = transform(v)
                elif isinstance(v, (dict, list, tuple)):
                    stack.append((buf, i, v, depth + 1))
                else:
                    buf[i] = v
        else:
            parent[key] = src

    # Convert tuple buffers back into tuples LEAVES-FIRST (deepest
    # depth processed first). codex r1 BLOCKING #1: insertion order
    # is push order, which for a DFS stack is parent-before-child.
    # If we materialise the outer tuple FIRST, the freshly-created
    # ``tuple(buf_outer)`` captures the inner buf as a LIST reference;
    # the subsequent ``buf_outer[i] = tuple(buf_inner)`` mutates the
    # list buffer but the outer tuple (immutable) still points at the
    # original list object, so the returned outer tuple contains a
    # list where the test expects a tuple. Sorting by ``-depth`` (or
    # equivalently the highest-depth-first descending sort) guarantees
    # the inner buf has already been replaced with its tuple form
    # INSIDE ``buf_outer`` before we materialise the outer tuple.
    tuple_buffers.sort(key=lambda entry: entry[0], reverse=True)
    for _depth, parent, key, buf in tuple_buffers:
        parent[key] = tuple(buf)

    return root_holder[0]


def _baseline_sanitize_tools(tools):
    """Fail-closed fallback for ``_sanitize_tools_for_template``.

    Walks the tool definition tree with the literal baseline marker
    set when the tokenizer-registry-aware sanitiser raises — same
    rationale as ``_baseline_sanitize_messages`` (codex r7 BLOCKING).

    Implemented on top of :func:`_walk_tools_iter` (iterative, explicit
    work-stack) so a client-supplied tool tree nested ~1000 levels deep
    cannot hit Python's recursion limit and crash the worker with HTTP
    500 (D-TOOL-RECUR). The iterative walk is the structural fix; the
    request-time depth validator in :func:`_validate_tool_schema_depth`
    (``RAPID_MLX_MAX_TOOL_SCHEMA_DEPTH``) rejects deep payloads earlier
    with a sanitized 400.
    """
    if not tools:
        return tools
    baseline_pattern = _build_marker_pattern(set(_CHAT_TEMPLATE_ROLE_MARKERS))
    if baseline_pattern is None:
        return tools
    return _walk_tools_iter(tools, lambda s: _neutralize_in_string(s, baseline_pattern))


def _sanitize_tools_for_template(
    tools, template_applicator, *, include_reasoning_sentinels: bool = False
):
    """Neutralise chat-template role markers in user-supplied tool
    definitions (names, descriptions, parameter schemas).

    Tool definitions also come from the request body and are rendered
    into the same prompt either by the native template's ``tools=``
    kwarg or by ``_inject_tools_into_messages``'s system-prompt
    fallback. Pre-fix only ``messages`` was sanitised, so a
    client-controlled tool description containing ``<|im_start|>...``
    re-opened the bypass for tool-using requests. Codex r5 P1.

    The neutralisation walks the tool definition tree iteratively —
    every string leaf is run through ``_neutralize_in_string``. Lists
    and dicts are walked structurally; non-string scalars pass
    through unchanged.

    The walk uses :func:`_walk_tools_iter` (explicit work-stack)
    instead of the previous recursive descent so a client-supplied
    schema nested ~1000 levels deep cannot crash the worker with
    HTTP 500 on Python's recursion-limit (D-TOOL-RECUR). The
    request-time depth validator at
    :data:`MAX_TOOL_SCHEMA_DEPTH_ENV` rejects deeper payloads with a
    sanitized 400 before reaching this sanitiser — this iterative
    form is the structural defense-in-depth.
    """
    if not tools:
        return tools
    markers = _collect_role_markers(
        template_applicator,
        include_reasoning_sentinels=include_reasoning_sentinels,
    )
    pattern = _build_marker_pattern(markers)
    if pattern is None:
        return tools

    def _sanitize_tool_string(value: str) -> str:
        if include_reasoning_sentinels:
            value = _double_existing_control_escapes(value)
        return _neutralize_in_string(value, pattern)

    return _walk_tools_iter(tools, _sanitize_tool_string)


def _build_tool_injection_text(tools: list[dict]) -> str:
    """Build a compact tool definition string for system prompt injection.

    When a chat template doesn't support the ``tools`` parameter natively,
    we inject tool definitions into the system message so the model can
    still see them.

    Args:
        tools: List of tool definitions in OpenAI function-calling format.

    Returns:
        A formatted string describing available tools and calling format.
    """
    lines = ["# Available Tools", ""]
    for tool in tools:
        func = tool.get("function", tool)
        name = func.get("name", "unknown")
        desc = func.get("description", "")
        params = func.get("parameters", {})
        props = params.get("properties", {})
        required = params.get("required", [])

        lines.append(f"## {name}")
        if desc:
            lines.append(f"{desc}")
        if props:
            lines.append(f"Parameters: {json.dumps(props, ensure_ascii=False)}")
        if required:
            lines.append(f"Required: {json.dumps(required)}")
        lines.append("")

    lines.append(
        "When you need to use a tool, respond with a JSON object "
        'containing "name" and "arguments" keys.'
    )

    return "\n".join(lines)


def _inject_tools_into_messages(messages: list[dict], tools: list[dict]) -> list[dict]:
    """Inject tool definitions into the system message.

    If the first message has role ``system``, append to its content.
    Otherwise, prepend a new system message with the tool definitions.

    Args:
        messages: Original messages (not mutated).
        tools: Tool definitions to inject.

    Returns:
        A shallow copy of messages with tool definitions injected.
    """
    injection = _build_tool_injection_text(tools)
    msgs = copy.copy(messages)

    if msgs and msgs[0].get("role") == "system":
        first = dict(msgs[0])
        existing = first.get("content", "")
        # Handle content parts format (multimodal messages)
        if isinstance(existing, list):
            # Append as a new text part
            first["content"] = list(existing) + [
                {"type": "text", "text": "\n\n" + injection}
            ]
        else:
            first["content"] = str(existing) + "\n\n" + injection
        msgs[0] = first
    else:
        msgs.insert(0, {"role": "system", "content": injection})

    return msgs


# Hy3 detection — case-insensitive family-boundary match against the
# alias name, HF path, or local directory. Covers ``hy3-preview-4bit``,
# ``mlx-community/Hy3-preview-4bit``, ``Hunyuan-3-Preview``,
# ``hunyuan3``, ``hy-v3-experimental`` and any future ``Hy3-*`` or
# ``Hunyuan-3-*`` re-upload without a per-repo allowlist.
#
# Codex round-3 NIT (PR #1070 finding #4): earlier form used unanchored
# ``hunyuan.?3`` which happily matched substrings inside unrelated
# names / paths (``not-hunyuanx3-test``, any local path containing
# that character sequence). Tightening to family separators plus
# start / end of string is precise enough for HF repo paths and CLI
# alias forms while rejecting incidental substrings.
#
# codex R13 BLOCKING: the TRAILING class must NOT include ``/`` (mirrors the
# same fix in ``model_auto_config.py`` R11) — else a non-Hy3 repo under an HF
# org / local parent directory named ``hy3`` (``hy3/qwen-model``,
# ``some/hy3/nested-qwen``) had ``reasoning_effort="low"`` injected because the
# ``hy3`` PARENT segment matched. The family root must sit in the FINAL path
# segment (the repo/alias name): a LEADING separator (``/`` ``_`` ``.`` ``-``)
# may precede the root, but the root must be followed by end-of-string OR an
# in-segment continuation (``_`` ``.`` ``-``), never a ``/`` path boundary.
# Still matches ``mlx-community/Hy3-preview-4bit``, bare ``hy3``, ``org/hy3``,
# ``Hunyuan-3-Preview``.
_HY3_MODEL_NAME_RE = re.compile(
    r"(?:^|[/_.\-])(?:hy3|hy-v3|hunyuan[-_]?3)(?:$|[_.\-])",
    re.IGNORECASE,
)
_GPT_OSS_MODEL_NAME_RE = re.compile(
    r"(?:^|[/_.\-])gpt[-_]oss(?:$|[_.\-])",
    re.IGNORECASE,
)


def _looks_like_hy3(model_name: str) -> bool:
    """Return True when the model name is Tencent Hunyuan 3 / Hy3.

    Used to gate the ``reasoning_effort='low'`` chat-template default
    injection (fixes upstream PR #1211 comment 4927711484 factual-recall
    regression). Kept as a narrowly-scoped helper so the eventual PR-3
    (which may add explicit request-side ``reasoning_effort`` plumbing)
    doesn't have to duplicate the pattern.
    """
    if not model_name:
        return False
    return bool(_HY3_MODEL_NAME_RE.search(model_name))


def _looks_like_gpt_oss(model_name: str) -> bool:
    """Return True when the model name is the GPT-OSS / Harmony family."""
    if not model_name:
        return False
    return bool(_GPT_OSS_MODEL_NAME_RE.search(model_name))


def _looks_like_gpt_oss_harmony_template(template: str) -> bool:
    """Return True for Harmony chat templates even under a served alias."""
    return all(
        marker in template for marker in ("<|start|>", "<|channel|>", "<|message|>")
    )


def _chat_template_strings(template, *, tools: list[dict] | None = None) -> list[str]:
    if isinstance(template, str):
        return [template]
    if isinstance(template, dict):
        preferred_keys = ("tool_use", "tools", "default") if tools else ("default",)
        for key in preferred_keys:
            value = template.get(key)
            if isinstance(value, str):
                return [value]
        string_values = [value for value in template.values() if isinstance(value, str)]
        return string_values if len(string_values) == 1 else []
    return []


def _template_uses_reasoning_effort_without_enable_thinking(
    template_applicator,
    model_name: str = "",
    tools: list[dict] | None = None,
) -> bool:
    """Return True for templates such as GPT-OSS/Harmony that expose a
    ``reasoning_effort`` kwarg but do not consult ``enable_thinking``.

    In that shape, passing ``enable_thinking=False`` is silently inert;
    the closest template-native low-reasoning request is
    ``reasoning_effort="low"``.
    """
    templates = _chat_template_strings(
        getattr(template_applicator, "chat_template", None),
        tools=tools,
    )
    if not templates:
        return False
    return any(
        "reasoning_effort" in template
        and "enable_thinking" not in template
        and (
            _looks_like_gpt_oss(model_name)
            or _looks_like_gpt_oss_harmony_template(template)
        )
        for template in templates
    )


#: OpenAI-shaped ``reasoning_effort`` ladder, weakest to strongest. Shared
#: by :func:`map_reasoning_effort_to_native` so a graded name keeps its
#: ordering no matter which subset a template happens to accept.
REASONING_EFFORT_LADDER: tuple[str, ...] = (
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)

#: Template-native level names that rank as a ladder tier without sharing
#: its spelling. GLM-5.3's coercion fallback is ``max`` — the most thinking
#: the model offers, i.e. the ``xhigh`` tier.
_NATIVE_LEVEL_TIERS: dict[str, str] = {"max": "xhigh"}

# A template declares its native effort vocabulary only when it *validates*
# ``reasoning_effort`` against a literal set. Proven on the Jinja AST by a
# forward, scope-aware walk (codex #3048 r1–r4), never by pattern matching:
#
#   * the walk follows the render path from the template root through
#     ``if`` / ``elif`` / ``else`` branches only — a branch may be gated on
#     unrelated state (Qwen3.8 validates only while thinking is on, which is
#     exactly when the level matters) — and never enters loops, macros, call
#     blocks or any other deferred / possibly-zero-iteration scope;
#   * ``<var>`` is ``reasoning_effort`` itself or a name assigned earlier on
#     that path *value-preservingly* from it — a bare name or a
#     ``default`` / ``trim`` / ``lower`` / ``string`` filter chain (Qwen3.8's
#     ``resolved_reasoning_effort = reasoning_effort|default('xhigh')``); a
#     comparison or conditional remap moves the value into another domain.
#     Any other assignment to the name — anywhere on the path, including a
#     sibling ``if`` body, which leaks in Jinja — forgets it for good;
#   * branches whose own test, or a preceding sibling test, references a
#     derived name are path-constrained by the effort value and not searched;
#   * the test is ``{% if <var> not in ('a', 'b') %}``, alone or ``or``-ed only
#     with definedness guards on the same variable (Hy3's ``not
#     reasoning_effort is defined or …``), or conjoined with presence guards
#     on that same variable (Qwen4's ``reasoning_effort is not none and …``),
#     never under arbitrary ``and`` / ``not`` conditions and
#     never with an unrelated disjunct that could enter the block for a valid
#     value;
#   * the block body — at its top level — is a bare ``{{ raise_exception(...) }}``
#     (Qwen3.8; a conditional expression does not count) or re-assigns
#     ``<var>`` to a literal *from that same set* (Hy3's ``'no_think'``).
#
# Nothing else counts: Harmony merely interpolates the value, North Mini Code
# compares against a single ``"none"`` sentinel, a template that just
# *branches* on a subset (``{% if reasoning_effort in ('high', 'xhigh') %}``)
# says nothing about which values it accepts, and a rejection that may not
# fire proves nothing. All of those keep the token-cap fallback, as does a
# template jinja2 cannot parse.


def _jinja_nodes():
    try:
        import jinja2
        from jinja2 import nodes
    except ImportError:  # pragma: no cover - jinja2 ships with transformers
        return None, None
    return jinja2, nodes


@functools.lru_cache(maxsize=1)
def _template_parser():
    """A parse-only Jinja environment that accepts the tags HF chat templates
    use: ``break`` / ``continue`` and transformers' ``{% generation %}``
    span marker (parsed as a plain block; nothing is ever rendered here)."""
    jinja2, nodes = _jinja_nodes()
    if jinja2 is None:
        return None
    from jinja2.ext import Extension

    class _GenerationBlock(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body).set_lineno(lineno)

    return jinja2.Environment(extensions=["jinja2.ext.loopcontrols", _GenerationBlock])


def _references_any(expr, names: set[str], nodes) -> bool:
    if isinstance(expr, nodes.Name) and expr.name in names:
        return True
    return any(name.name in names for name in expr.find_all(nodes.Name))


#: Filters that hand the value through unchanged for our purposes (the OpenAI
#: effort names are lowercase ASCII words): ``x|default('xhigh')`` (Qwen3.8),
#: ``x|trim``, ``x|lower``, ``x|string``. Anything else — a comparison, a
#: conditional remap, ``replace`` — moves the value into another domain, so a
#: set validated against *that* says nothing about ``reasoning_effort``.
_VALUE_PRESERVING_FILTERS = frozenset({"default", "trim", "lower", "string"})


def _value_preserving_source(expr, nodes) -> str | None:
    """Name of the variable ``expr`` carries through unchanged, or ``None``."""
    while isinstance(expr, nodes.Filter) and expr.name in _VALUE_PRESERVING_FILTERS:
        expr = expr.node
    return expr.name if isinstance(expr, nodes.Name) else None


def _is_definedness_guard(expr, tested: str, nodes) -> bool:
    """``not x is defined`` / ``x is undefined`` / ``x is none`` / ``not x`` on
    the tested variable: a disjunct that can only be true when there is no
    value to validate, so it never lets a *valid* value into the block."""
    if isinstance(expr, nodes.Not):
        inner = expr.node
        if isinstance(inner, nodes.Name):
            return bool(inner.name == tested)
        return bool(
            isinstance(inner, nodes.Test)
            and inner.name == "defined"
            and isinstance(inner.node, nodes.Name)
            and inner.node.name == tested
        )
    return bool(
        isinstance(expr, nodes.Test)
        and expr.name in ("undefined", "none")
        and isinstance(expr.node, nodes.Name)
        and expr.node.name == tested
    )


def _disjuncts(expr, nodes) -> list:
    if isinstance(expr, nodes.Or):
        return _disjuncts(expr.left, nodes) + _disjuncts(expr.right, nodes)
    return [expr]


def _guaranteed_membership(test, nodes):
    """Return the single ``<x> not in <y>`` Compare whose failure alone enters
    the block: the whole test, or one disjunct of an ``or`` whose every other
    disjunct is a definedness guard on the same variable (Hy3's ``not
    reasoning_effort is defined or reasoning_effort not in [...]``). Presence
    guards on the same variable may be conjoined: they are true for every
    nonempty effort name. Other conditions can bypass validation."""
    if isinstance(test, nodes.And):
        parts = _conjuncts(test, nodes)
        comparisons = [part for part in parts if isinstance(part, nodes.Compare)]
        if len(comparisons) != 1:
            return None
        found = _guaranteed_membership(comparisons[0], nodes)
        if found is None:
            return None
        compare, tested = found
        if all(
            part is compare or _is_presence_guard(part, tested, nodes) for part in parts
        ):
            return found
        return None
    parts = _disjuncts(test, nodes)
    compares = [
        part
        for part in parts
        if isinstance(part, nodes.Compare)
        and len(part.ops) == 1
        and part.ops[0].op == "notin"
    ]
    if len(compares) != 1:
        return None
    compare = compares[0]
    tested = _value_preserving_source(compare.expr, nodes)
    if tested is None:
        return None
    for part in parts:
        if part is compare:
            continue
        if not _is_definedness_guard(part, tested, nodes):
            return None
    return compare, tested


def _conjuncts(expr, nodes) -> list:
    if isinstance(expr, nodes.And):
        return _conjuncts(expr.left, nodes) + _conjuncts(expr.right, nodes)
    return [expr]


def _is_presence_guard(expr, tested: str, nodes) -> bool:
    """``x is defined`` / ``x is not none`` / bare ``x`` on the tested
    variable: a conjunct that is true for every value worth validating, so
    it never keeps a *valid* value out of the coercion's accepting arm."""
    if isinstance(expr, nodes.Name):
        return bool(expr.name == tested)
    if isinstance(expr, nodes.Not):
        inner = expr.node
        return bool(
            isinstance(inner, nodes.Test)
            and inner.name in ("undefined", "none")
            and isinstance(inner.node, nodes.Name)
            and inner.node.name == tested
        )
    return bool(
        isinstance(expr, nodes.Test)
        and expr.name == "defined"
        and isinstance(expr.node, nodes.Name)
        and expr.node.name == tested
    )


def _coercion_levels(
    assign, derived: set[str], forgotten: set[str], nodes
) -> tuple[str, ...] | None:
    """Levels a ``{% set y = x if x in [...] else <default> %}`` coercion
    accepts (GLM-5.3: ``reasoning_effort if reasoning_effort is defined and
    reasoning_effort in ['low', 'high'] else 'max'`` → ``('low', 'high',
    'max')``).

    The template never rejects, it silently substitutes its own default for
    anything outside the list — so the list is exactly the vocabulary a
    caller can select. Accepted when the conditional's taken arm carries the
    tested variable, its test is one ``<x> in <literal list>`` conjoined only
    with presence guards on ``x``, and the fallback arm is a literal.
    """
    expr = assign.node
    if not isinstance(expr, nodes.CondExpr) or expr.expr2 is None:
        return None
    tested = _value_preserving_source(expr.expr1, nodes)
    if tested is None or tested not in derived or tested in forgotten:
        return None
    if not isinstance(expr.expr2, nodes.Const):
        return None
    parts = _conjuncts(expr.test, nodes)
    compares = [
        part
        for part in parts
        if isinstance(part, nodes.Compare)
        and len(part.ops) == 1
        and part.ops[0].op == "in"
        and _value_preserving_source(part.expr, nodes) == tested
    ]
    if len(compares) != 1:
        return None
    for part in parts:
        if part is compares[0]:
            continue
        if not _is_presence_guard(part, tested, nodes):
            return None
    levels = _literal_levels(compares[0].ops[0].expr, nodes)
    if not levels:
        return None
    # The fallback is what the template renders for every other value, so
    # it is a selectable level too (GLM-5.3: ``max``, the strongest one).
    fallback = expr.expr2.value
    if isinstance(fallback, str) and fallback and fallback not in levels:
        levels = (*levels, fallback)
    return levels


def _literal_levels(expr, nodes) -> tuple[str, ...] | None:
    if not isinstance(expr, (nodes.Tuple, nodes.List)):
        return None
    if not all(
        isinstance(item, nodes.Const) and isinstance(item.value, str)
        for item in expr.items
    ):
        return None
    levels = tuple(dict.fromkeys(item.value for item in expr.items))
    return levels or None


def _is_bare_raise(expr, nodes) -> bool:
    return (
        isinstance(expr, nodes.Call)
        and isinstance(expr.node, nodes.Name)
        and expr.node.name == "raise_exception"
    )


def _binds_name(tree, name: str, nodes) -> bool:
    """Whether template-local scope can shadow a trusted Jinja global."""
    return any(name in _bound_names(node, nodes) for node in tree.find_all(nodes.Node))


def _is_named_test(expr, variable: str, test: str, nodes) -> bool:
    return bool(
        isinstance(expr, nodes.Test)
        and expr.name == test
        and isinstance(expr.node, nodes.Name)
        and expr.node.name == variable
    )


def _is_thinking_enabled_guard(expr, nodes) -> bool:
    """A narrow guard whose body is relevant only while thinking is enabled.

    Qwen3.8 places its effort validation under ``enable_thinking is undefined
    or enable_thinking is true``.  Only that checkpoint shape is transparent
    to the validation proof: a bare/truthy guard skips its body when the kwarg
    is undefined, while arbitrary outer conditions make the advertised
    vocabulary path-dependent.
    """
    if isinstance(expr, nodes.Or):
        parts = (expr.left, expr.right)
        return any(
            _is_named_test(part, "enable_thinking", "undefined", nodes)
            for part in parts
        ) and any(
            _is_named_test(part, "enable_thinking", "true", nodes) for part in parts
        )
    return False


def _is_thinking_disabled_guard(expr, nodes) -> bool:
    """A branch whose failure proves that thinking was not disabled."""
    return _is_named_test(expr, "enable_thinking", "false", nodes)


def _body_unconditionally_rejects_or_defaults(
    body, tested: str, levels: tuple[str, ...], nodes, *, allow_default: bool = True
) -> bool:
    for stmt in body:
        if isinstance(stmt, nodes.Output) and any(
            _is_bare_raise(item, nodes) for item in stmt.nodes
        ):
            return True
        if (
            allow_default
            and isinstance(stmt, nodes.Assign)
            and isinstance(stmt.target, nodes.Name)
            and stmt.target.name == tested
            and isinstance(stmt.node, nodes.Const)
            and stmt.node.value in levels
        ):
            return True
        # Anything nested (``if`` / ``for`` / a conditional expression inside
        # an output) may not run: it proves nothing.
    return False


def _validation_levels(
    if_node, derived: set[str], forgotten: set[str], nodes
) -> tuple[str, ...] | None:
    found = _guaranteed_membership(if_node.test, nodes)
    if found is None:
        return None
    compare, tested = found
    if tested not in derived or tested in forgotten:
        return None
    levels = _literal_levels(compare.ops[0].expr, nodes)
    if levels is None:
        return None
    if _body_unconditionally_rejects_or_defaults(if_node.body, tested, levels, nodes):
        return levels
    return None


def _forget_assignments_in(stmts, forgotten: set[str], nodes) -> None:
    """Names assigned anywhere inside statements the walk does not enter may
    have been overwritten (a Jinja ``if`` body leaks): forget them."""
    for stmt in stmts:
        assigns = [stmt] if isinstance(stmt, (nodes.Assign, nodes.AssignBlock)) else []
        assigns.extend(stmt.find_all((nodes.Assign, nodes.AssignBlock)))
        for assign in assigns:
            if isinstance(assign.target, nodes.Name):
                forgotten.add(assign.target.name)
            else:
                forgotten.update(n.name for n in assign.target.find_all(nodes.Name))


def _reads_name(node, name: str, nodes) -> bool:
    """True if ``node`` loads ``name`` outside any macro body (a macro
    only runs if called, which this analysis does not prove)."""
    if isinstance(node, nodes.Macro):
        return False
    skipped: set[int] = set()
    for macro in node.find_all(nodes.Macro):
        skipped.update(id(inner) for inner in macro.find_all(nodes.Name))
    # ``find_all`` yields descendants only; a bare ``{% set c = eff %}`` has
    # the load as the node itself.
    candidates = [node] if isinstance(node, nodes.Name) else []
    return any(
        inner.name == name and inner.ctx == "load" and id(inner) not in skipped
        for inner in (*candidates, *node.find_all(nodes.Name))
    )


def _coercion_target_is_live(assign, continuation, nodes) -> bool:
    """Whether a coercion's target can still reach rendered output.

    ``continuation`` is everything that renders after the assignment, in
    order: the rest of its own statement list followed by the tails of the
    enclosing lists. A read there settles it live (a ``set`` that copies the
    value only carries liveness to its own target), an unconditional
    rebinding first settles it dead, and running out of statements means
    nothing ever rendered it. Structural, so a minified single-line
    template is analysed exactly like its multi-line twin.
    """
    live = {assign.target.name}
    for stmt in continuation:
        if isinstance(stmt, nodes.Assign) and isinstance(stmt.target, nodes.Name):
            if any(_reads_name(stmt.node, name, nodes) for name in live):
                live.add(stmt.target.name)
            else:
                live.discard(stmt.target.name)
            if not live:
                return False
            continue
        if any(_reads_name(stmt, name, nodes) for name in live):
            return True
    return False


def _walk_for_validation(
    stmts,
    derived: set[str],
    forgotten: set[str],
    nodes,
    continuation: list | None = None,
) -> tuple[str, ...] | None:
    """Forward walk of one statement list along the render path.

    ``derived`` is copied per block, so a name derived inside a branch only
    counts for statements that follow it in that branch. ``forgotten`` is
    shared for the whole walk: once a derived name is overwritten with a
    non-derived value anywhere on the path it never counts again (a Jinja
    ``if`` body leaks its assignments, so the overwrite may have happened).
    Branches whose own test, or a preceding sibling test, references a
    derived name are not searched: a validation reached only when
    ``reasoning_effort`` already failed or passed some other check is a
    path-constrained one and would misstate the accepted set.

    ``continuation`` is what renders after this statement list ends (the
    enclosing lists' tails, innermost first); a coercion whose target cannot
    reach rendered output (``_coercion_target_is_live``) is dead and
    publishes nothing.
    """
    derived = set(derived)
    continuation = continuation or []
    stmts = list(stmts)
    for index, stmt in enumerate(stmts):
        if isinstance(stmt, nodes.Assign):
            if isinstance(stmt.target, nodes.Name):
                if _coercion_target_is_live(
                    stmt, [*stmts[index + 1 :], *continuation], nodes
                ):
                    levels = _coercion_levels(stmt, derived, forgotten, nodes)
                    if levels:
                        return levels
                source = _value_preserving_source(stmt.node, nodes)
                if source is not None and source in derived and source not in forgotten:
                    derived.add(stmt.target.name)
                else:
                    derived.discard(stmt.target.name)
                    forgotten.add(stmt.target.name)
            else:
                for name in stmt.target.find_all(nodes.Name):
                    derived.discard(name.name)
                    forgotten.add(name.name)
            continue
        if isinstance(stmt, nodes.AssignBlock):
            if isinstance(stmt.target, nodes.Name):
                derived.discard(stmt.target.name)
                forgotten.add(stmt.target.name)
            continue
        if isinstance(stmt, nodes.If):
            branches = [stmt] + list(stmt.elif_)
            effort_dependent = False
            # A validation in the first branch is unconditional at this
            # statement.  A validation in a later ``elif`` is equally safe
            # only when every earlier branch was the explicit
            # thinking-disabled path; an unrelated earlier condition could
            # bypass validation while the template still renders reasoning.
            branch_path_is_safe = True
            for branch in branches:
                if not effort_dependent and branch_path_is_safe:
                    levels = _validation_levels(branch, derived, forgotten, nodes)
                    if levels:
                        return levels
                if _references_any(branch.test, derived - forgotten, nodes):
                    effort_dependent = True
                branch_path_is_safe = (
                    branch_path_is_safe
                    and _is_thinking_disabled_guard(branch.test, nodes)
                )
            blocks = [branch.body for branch in branches] + [stmt.else_]
            if effort_dependent:
                # Path-constrained by the effort value: not searched, but any
                # assignment inside may still have leaked.
                for block in blocks:
                    _forget_assignments_in(block, forgotten, nodes)
                continue
            prior_branches_only_disable_thinking = True
            searched_block_ids: set[int] = set()
            for branch in branches:
                if prior_branches_only_disable_thinking and _is_thinking_enabled_guard(
                    branch.test, nodes
                ):
                    levels = _walk_for_validation(
                        branch.body,
                        derived,
                        forgotten,
                        nodes,
                        [*stmts[index + 1 :], *continuation],
                    )
                    searched_block_ids.add(id(branch.body))
                    if levels:
                        return levels
                prior_branches_only_disable_thinking = (
                    prior_branches_only_disable_thinking
                    and _is_thinking_disabled_guard(branch.test, nodes)
                )
            if prior_branches_only_disable_thinking:
                levels = _walk_for_validation(
                    stmt.else_,
                    derived,
                    forgotten,
                    nodes,
                    [*stmts[index + 1 :], *continuation],
                )
                searched_block_ids.add(id(stmt.else_))
                if levels:
                    return levels
            for block in blocks:
                if id(block) not in searched_block_ids:
                    _forget_assignments_in(block, forgotten, nodes)
            continue
        # Loops, macros, call blocks, with / filter blocks, imports, the parsed
        # ``generation`` span, ...: deferred or possibly-zero-iteration scopes
        # are neither searched nor trusted to keep ``derived`` accurate —
        # every name such a statement binds is forgotten.
        for name in _bound_names(stmt, nodes):
            derived.discard(name)
            forgotten.add(name)
    return None


def _bound_names(stmt, nodes) -> set[str]:
    names: set[str] = set()
    for field in ("target", "targets", "names"):
        value = getattr(stmt, field, None)
        if value is None:
            continue
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, nodes.Name):
                names.add(item.name)
            elif isinstance(item, str):
                names.add(item)
            elif isinstance(item, tuple):
                names.update(part for part in item if isinstance(part, str))
            elif isinstance(item, nodes.Node):
                names.update(n.name for n in item.find_all(nodes.Name))
    if isinstance(stmt, nodes.Macro):
        names.add(stmt.name)
    return names


def _negated_dictionary_membership(test, nodes):
    """Match ``not (x in levels)`` with an optional ``x is string`` conjunct."""
    if not isinstance(test, nodes.Not):
        return None
    compare = test.node
    type_check = None
    if isinstance(compare, nodes.And):
        type_check, compare = compare.left, compare.right
    if not (
        isinstance(compare, nodes.Compare)
        and isinstance(compare.expr, nodes.Name)
        and len(compare.ops) == 1
        and compare.ops[0].op == "in"
    ):
        return None
    tested = compare.expr.name
    if type_check is not None and not _is_named_test(
        type_check, tested, "string", nodes
    ):
        return None
    return compare, tested


def _dict_reasoning_effort_levels(stmts, derived, dictionaries, nodes):
    """Find string-key dictionary validation, including called effort macros.

    Follow value-preserving aliases and presence defaults, entering only the
    string arm of an effort type check. Other conditional bindings invalidate
    aliases and dictionaries so unrelated maps cannot advertise effort levels.
    """
    derived, dictionaries = set(derived), dict(dictionaries)
    macros = {}
    for stmt in stmts:
        if isinstance(stmt, nodes.Macro):
            derived.discard(stmt.name)
            dictionaries.pop(stmt.name, None)
            macros.pop(stmt.name, None)
            if not stmt.args:
                macros[stmt.name] = stmt.body
            continue
        # Macro bodies read the bindings at the call, not at the definition.
        # Inspect each body only at its first call-containing statement.
        for call in stmt.find_all(nodes.Call):
            if isinstance(call.node, nodes.Name) and call.node.name in macros:
                levels = _dict_reasoning_effort_levels(
                    macros.pop(call.node.name), derived, dictionaries, nodes
                )
                if levels:
                    return levels
        if isinstance(stmt, nodes.Assign) and isinstance(stmt.target, nodes.Name):
            name, expr = stmt.target.name, stmt.node
            macros.pop(name, None)
            if isinstance(expr, nodes.CondExpr) and expr.expr2 is not None:
                source = _value_preserving_source(expr.expr1, nodes)
                if source in derived and all(
                    _is_presence_guard(part, source, nodes)
                    for part in _conjuncts(expr.test, nodes)
                ):
                    expr = expr.expr1
            source = _value_preserving_source(expr, nodes)
            if source in derived:
                derived.add(name)
            else:
                derived.discard(name)
            dictionaries.pop(name, None)
            if isinstance(expr, nodes.Dict):
                levels = _literal_levels(nodes.List([p.key for p in expr.items]), nodes)
                if levels:
                    dictionaries[name] = levels
        elif isinstance(stmt, nodes.If):
            found = _guaranteed_membership(stmt.test, nodes)
            allow_default = found is not None
            if found is None:
                found = _negated_dictionary_membership(stmt.test, nodes)
            if found is not None:
                compare, tested = found
                container = compare.ops[0].expr
                levels = dictionaries.get(
                    container.name if isinstance(container, nodes.Name) else None
                )
                if (
                    tested in derived
                    and levels
                    and _body_unconditionally_rejects_or_defaults(
                        stmt.body, tested, levels, nodes, allow_default=allow_default
                    )
                ):
                    return levels
            if any(
                _is_named_test(stmt.test, name, "string", nodes) for name in derived
            ):
                levels = _dict_reasoning_effort_levels(
                    stmt.body, derived, dictionaries, nodes
                )
                if levels:
                    return levels
            forgotten: set[str] = set()
            _forget_assignments_in([stmt], forgotten, nodes)
            derived -= forgotten
            for name in forgotten:
                dictionaries.pop(name, None)
        else:
            for name in _bound_names(stmt, nodes):
                derived.discard(name)
                dictionaries.pop(name, None)
    return None


@functools.lru_cache(maxsize=64)
def _native_reasoning_effort_levels_for_source(template: str) -> tuple[str, ...] | None:
    jinja2, nodes = _jinja_nodes()
    env = _template_parser()
    if jinja2 is None or env is None:
        return None
    try:
        tree = env.parse(template)
    except Exception:
        return None
    # ``raise_exception`` is trusted only as the throwing global installed by
    # Transformers.  A local macro/import/assignment can shadow that name and
    # turn an apparent rejection block into an ordinary successful render.
    if _binds_name(tree, "raise_exception", nodes):
        return None
    return _walk_for_validation(
        tree.body, {"reasoning_effort"}, set(), nodes
    ) or _dict_reasoning_effort_levels(tree.body, {"reasoning_effort"}, {}, nodes)


def _truthiness_tested_name(test, nodes) -> str | None:
    """The variable a bare ``{% if x %}`` / ``{% if not x %}`` / ``a if x else b`` tests."""
    if isinstance(test, nodes.Not):
        test = test.node
    if isinstance(test, nodes.Name) and test.ctx == "load":
        return str(test.name)
    return None


# Truth value of ``name is <test>`` when ``name`` holds a defined, non-None
# value such as ``False``.
_DEFINEDNESS_TESTS = {"defined": True, "undefined": False, "none": False}


def _arm_taken_when_defined(test, name: str, nodes) -> str | None:
    """Which arm of ``a if <test> else b`` runs when ``name`` is defined.

    ``"expr1"`` / ``"expr2"`` for a definedness test on ``name`` (``defined``,
    ``undefined``, ``none`` and their negations), ``None`` for any other
    condition.
    """
    negated = isinstance(test, nodes.Not)
    if negated:
        test = test.node
    if (
        not isinstance(test, nodes.Test)
        or test.name not in _DEFINEDNESS_TESTS
        or not isinstance(test.node, nodes.Name)
        or test.node.name != name
    ):
        return None
    return "expr1" if _DEFINEDNESS_TESTS[test.name] != negated else "expr2"


def _default_filter_keeps_false(expr, nodes) -> bool:
    """``x | default(d)`` keeps a defined ``False``; ``default(d, true)`` or
    ``default(d, boolean=true)`` replaces it."""
    boolean = expr.args[1] if len(expr.args) > 1 else None
    for kw in expr.kwargs:
        if kw.key == "boolean":
            boolean = kw.value
    return boolean is None or bool(
        isinstance(boolean, nodes.Const) and boolean.value is False
    )


def _carries_context_value(expr, name: str, nodes) -> bool:
    """Whether ``{% set name = expr %}`` keeps a defined context value of
    ``name`` (including ``False``, the value the off switch injects).

    True for the idioms templates use to give a context variable a default:
    ``name``, ``name | default(...)`` without the ``boolean`` flag, and
    ``... if name is (not) defined / undefined / none else ...`` when the arm
    taken for a defined value carries ``name``. Any other value is a fresh
    local.
    """
    if isinstance(expr, nodes.Name):
        return bool(expr.ctx == "load" and expr.name == name)
    if isinstance(expr, nodes.Filter) and expr.name == "default":
        return _default_filter_keeps_false(expr, nodes) and _carries_context_value(
            expr.node, name, nodes
        )
    if isinstance(expr, nodes.CondExpr):
        arm = _arm_taken_when_defined(expr.test, name, nodes)
        if arm == "expr1":
            return _carries_context_value(expr.expr1, name, nodes)
        if arm == "expr2" and expr.expr2 is not None:
            return _carries_context_value(expr.expr2, name, nodes)
    return False


def _context_reads(
    node, bound: frozenset[str], nodes, reads: set[str], tests: set[str]
) -> frozenset[str]:
    """Collect the names ``node`` reads from the render context into ``reads``
    and the ones it branches on as plain booleans while unbound into ``tests``.

    Walks in evaluation order with Jinja scoping: a ``set`` binds its target
    only after its value is evaluated, loop targets and macro / call-block
    arguments shadow the context inside their body only, and a name bound
    in only some branches of an ``if`` stays a context read afterwards. A
    value-preserving self-rebinding (``set x = x | default(...)``, North's
    ``set reasoning = reasoning if reasoning is not undefined else ...``)
    does not shadow: the local still carries the context value, so a later
    ``{% if reasoning %}`` is a test of the context knob. Attribute access
    (``message.reasoning``) is never a context read. Returns the names bound
    once ``node`` has run.
    """
    if isinstance(node, nodes.Name):
        if node.ctx == "load" and node.name not in bound:
            reads.add(node.name)
        return bound
    if isinstance(node, nodes.Assign):
        _context_reads(node.node, bound, nodes, reads, tests)
        target = node.target
        if (
            isinstance(target, nodes.Name)
            and target.name not in bound
            and _carries_context_value(node.node, target.name, nodes)
        ):
            return bound
        return bound | _bound_names(node, nodes)
    if isinstance(node, nodes.AssignBlock):
        _context_reads_all(node.body, bound, nodes, reads, tests)
        return bound | _bound_names(node, nodes)
    if isinstance(node, nodes.For):
        _context_reads(node.iter, bound, nodes, reads, tests)
        inner = bound | _bound_names(node, nodes)
        body_tests: set[str] = set()
        dead_reads: set[str] = set()
        iterator_known = False
        body_proven_nonempty = False
        else_proven = False
        try:
            iterator_nonempty = bool(node.iter.as_const())
            iterator_known = True
            body_proven_nonempty = iterator_nonempty and node.test is None
            else_proven = not iterator_nonempty
        except Exception:
            pass
        if node.test is not None:
            _context_reads(
                node.test,
                inner,
                nodes,
                dead_reads if iterator_known and not iterator_nonempty else reads,
                body_tests,
            )
        _context_reads_all(
            node.body,
            inner,
            nodes,
            dead_reads if iterator_known and not iterator_nonempty else reads,
            tests if body_proven_nonempty else body_tests,
        )
        # A loop ``else`` can establish a switch only when an unfiltered
        # iterable is statically known to be empty.  Dynamic iteration may
        # skip the else path for the current render.
        _context_reads_all(
            node.else_,
            bound,
            nodes,
            dead_reads if body_proven_nonempty else reads,
            tests if else_proven else body_tests,
        )
        return bound
    if isinstance(node, nodes.If):
        # Jinja stores each ``elif`` as an ``If`` node whose ``else_`` is
        # empty, while the chain's real ``else`` stays on the outer node.
        # Evaluate the chain in order so bindings are joined across actual
        # terminal paths and constant-dead arms cannot prove a live switch.
        after: list[frozenset[str]] = []
        fallthrough_possible = True
        if_deferred_tests: set[str] = set()
        if_dead_reads: set[str] = set()
        for branch in [node, *node.elif_]:
            branch_tests = tests if fallthrough_possible else if_deferred_tests
            branch_reads = reads if fallthrough_possible else if_dead_reads
            _record_truthiness_test(branch.test, bound, nodes, branch_tests)
            _context_reads(branch.test, bound, nodes, branch_reads, branch_tests)
            truth = _constant_truthiness(branch.test, nodes)
            if fallthrough_possible and truth is not False:
                after.append(
                    _context_reads_all(branch.body, bound, nodes, reads, tests)
                )
            else:
                _context_reads_all(
                    branch.body, bound, nodes, if_dead_reads, if_deferred_tests
                )
            if fallthrough_possible and truth is True:
                fallthrough_possible = False
        if fallthrough_possible:
            after.append(_context_reads_all(node.else_, bound, nodes, reads, tests))
        else:
            _context_reads_all(
                node.else_, bound, nodes, if_dead_reads, if_deferred_tests
            )
        return frozenset.intersection(*after)
    if isinstance(node, nodes.Macro):
        # A macro body is deferred until a call executes it.  Counting a
        # branch in an uncalled macro as a live template switch can inject a
        # context value that changes unrelated output.  Proving reachability
        # would require a Jinja call graph, so fail closed: retain its possible
        # context reads (notably an ``enable_thinking`` read must still veto an
        # adapter), but do not infer a live boolean switch from its body.
        macro_deferred_tests: set[str] = set()
        for default in node.defaults:
            _context_reads(default, bound, nodes, reads, macro_deferred_tests)
        _context_reads_all(
            node.body,
            bound | {arg.name for arg in node.args},
            nodes,
            reads,
            macro_deferred_tests,
        )
        return bound | _bound_names(node, nodes)
    if isinstance(node, nodes.CallBlock):
        call_deferred_tests: set[str] = set()
        for default in node.defaults:
            _context_reads(default, bound, nodes, reads, call_deferred_tests)
        _context_reads(node.call, bound, nodes, reads, tests)
        # Whether the callee invokes ``caller`` is likewise not statically
        # proven here.  Its body therefore cannot establish a live switch,
        # though possible reads still participate in conservative vetoes.
        _context_reads_all(
            node.body,
            bound | {arg.name for arg in node.args},
            nodes,
            reads,
            call_deferred_tests,
        )
        return bound | _bound_names(node, nodes)
    if isinstance(node, (nodes.Import, nodes.FromImport)):
        _context_reads(node.template, bound, nodes, reads, tests)
        return bound | _bound_names(node, nodes)
    if isinstance(node, nodes.With):
        for value in node.values:
            _context_reads(value, bound, nodes, reads, tests)
        _context_reads_all(
            node.body, bound | _bound_names(node, nodes), nodes, reads, tests
        )
        return bound
    if isinstance(node, nodes.CondExpr):
        _record_truthiness_test(node.test, bound, nodes, tests)
        _context_reads(node.test, bound, nodes, reads, tests)
        truth = _constant_truthiness(node.test, nodes)
        cond_deferred_tests: set[str] = set()
        cond_dead_reads: set[str] = set()
        _context_reads(
            node.expr1,
            bound,
            nodes,
            reads if truth is not False else cond_dead_reads,
            tests if truth is not False else cond_deferred_tests,
        )
        if node.expr2 is not None:
            _context_reads(
                node.expr2,
                bound,
                nodes,
                reads if truth is not True else cond_dead_reads,
                tests if truth is not True else cond_deferred_tests,
            )
        return bound
    # Anything else (output, expressions, filter/scope blocks): evaluate the
    # children in order; bindings made inside stay inside.
    inner = bound | _bound_names(node, nodes)
    for child in node.iter_child_nodes():
        inner = _context_reads(child, inner, nodes, reads, tests)
    return bound


def _record_truthiness_test(
    test, bound: frozenset[str], nodes, tests: set[str]
) -> None:
    name = _truthiness_tested_name(test, nodes)
    if name is not None and name not in bound:
        tests.add(name)


def _constant_truthiness(expr, nodes) -> bool | None:
    """Jinja's compile-time truth value for a condition; unknown otherwise."""
    try:
        # ``as_const`` is Jinja's own side-effect-free constant folder.  It
        # handles literal boolean expressions (``not false``, comparisons,
        # ``and`` / ``or``) and raises ``Impossible`` for context-dependent
        # expressions, which must remain conservatively reachable.
        return bool(expr.as_const())
    except Exception:
        return None


def _block_guarantees_loop_exit(stmts, nodes) -> bool:
    """Whether sequential statements must reach a break or continue."""
    return any(_stmt_guarantees_loop_exit(stmt, nodes) for stmt in stmts)


def _stmt_guarantees_loop_exit(stmt, nodes) -> bool:
    """Whether a statement exits its containing loop on every live path."""
    if isinstance(stmt, (nodes.Break, nodes.Continue)):
        return True
    if isinstance(stmt, nodes.If):
        exits: list[bool] = []
        fallthrough_possible = True
        for branch in [stmt, *stmt.elif_]:
            if not fallthrough_possible:
                break
            truth = _constant_truthiness(branch.test, nodes)
            if truth is not False:
                exits.append(_block_guarantees_loop_exit(branch.body, nodes))
            if truth is True:
                fallthrough_possible = False
        if fallthrough_possible:
            exits.append(_block_guarantees_loop_exit(stmt.else_, nodes))
        return bool(exits) and all(exits)
    if isinstance(stmt, nodes.With):
        return _block_guarantees_loop_exit(stmt.body, nodes)
    return False


def _context_reads_all(
    stmts, bound: frozenset[str], nodes, reads: set[str], tests: set[str]
) -> frozenset[str]:
    active_tests = tests
    deferred_tests: set[str] = set()
    active_reads = reads
    dead_reads: set[str] = set()
    for stmt in stmts:
        bound = _context_reads(stmt, bound, nodes, active_reads, active_tests)
        if _stmt_guarantees_loop_exit(stmt, nodes):
            active_tests = deferred_tests
            active_reads = dead_reads
    return bound


@functools.lru_cache(maxsize=64)
def _template_context_facts_for_source(
    template: str,
) -> tuple[frozenset[str], frozenset[str]]:
    """``(names read from the render context, names branched on as plain
    booleans while carrying the context value)``; see ``_context_reads``.
    """
    jinja2, nodes = _jinja_nodes()
    env = _template_parser()
    if jinja2 is None or env is None:
        return frozenset(), frozenset()
    try:
        tree = env.parse(template)
    except Exception:
        return frozenset(), frozenset()
    reads: set[str] = set()
    tests: set[str] = set()
    _context_reads_all(tree.body, frozenset(), nodes, reads, tests)
    return frozenset(reads), frozenset(tests)


_TEMPLATE_THINKING_SWITCHES = ("reasoning",)


def template_thinking_switch(
    template, *, tools: list[dict] | None = None
) -> str | None:
    """Name of a template's own on/off thinking variable when it is not
    ``enable_thinking``; ``None`` when the template has no such switch.

    Recognised switches: ``reasoning`` (Cohere's convention; North Mini Code
    never consults ``enable_thinking``, reads a boolean ``reasoning`` that
    defaults to on or to ``reasoning_effort != "none"``, and seeds an empty
    thinking block when it is false). A name is a switch only when the
    template reads it from the render context and branches on it as a plain
    boolean while it still carries the context value in an eagerly evaluated
    scope (a value-preserving
    ``set reasoning = reasoning if reasoning is not undefined else ...``
    keeps it; ``set reasoning = true`` makes the later branch a local one).
    Deferred macro and call-block bodies are ignored unless a future detector
    can prove their execution.
    A template that renders ``{{ reasoning }}`` as data or only asks
    ``reasoning is defined`` is left alone. A template that reads
    ``enable_thinking`` keeps that switch and yields ``None`` even if it also
    reads a recognised name.
    """
    reads: set[str] = set()
    tested: set[str] = set()
    for source in _chat_template_strings(template, tools=tools):
        source_reads, source_tests = _template_context_facts_for_source(source)
        reads |= source_reads
        tested |= source_tests
    if "enable_thinking" in reads:
        return None
    for switch in _TEMPLATE_THINKING_SWITCHES:
        if switch in reads and switch in tested:
            return switch
    return None


def detect_native_reasoning_effort_levels(
    template, *, tools: list[dict] | None = None
) -> tuple[str, ...] | None:
    """Return the effort vocabulary a chat template validates against.

    ``template`` is whatever the tokenizer exposes as ``chat_template`` (a
    Jinja string, a ``{"default": ..., "tool_use": ...}`` dict, or ``None``).
    Returns the literal level set in template order (Qwen3.8 →
    ``("xhigh", "medium", "low")``) or ``None`` when the template does not
    declare one — the caller then falls back to the ``reasoning_max_tokens``
    tier translation, exactly as before this detection existed.
    """
    for source in _chat_template_strings(template, tools=tools):
        levels = _native_reasoning_effort_levels_for_source(source)
        if levels:
            return levels
        if '[MODEL_SETTINGS]{"reasoning_effort"' in source:
            # Mistral 5 writes any name into the prompt; it knows these three.
            return ("low", "high", "max")
    return None


def map_reasoning_effort_to_native(
    effort: str, levels: tuple[str, ...] | list[str]
) -> str | None:
    """Pick the template-native level that best matches an OpenAI effort.

    * A value the template already accepts is used verbatim.
    * Otherwise both sides are ranked on :data:`REASONING_EFFORT_LADDER` and
      the nearest native rank wins; ties round *up* (``high`` on a template
      whose ceiling is ``xhigh`` means "as much as you have", not "medium").
    * ``None`` when nothing can be ranked (unknown effort name, or a template
      whose vocabulary shares no name with the ladder) — the caller keeps
      the token-cap path. Non-ladder names inside an otherwise rankable set
      (Hy3's ``no_think``) are simply ignored.
    """
    if effort in levels:
        return effort
    if effort not in REASONING_EFFORT_LADDER:
        return None
    ranked = [
        (REASONING_EFFORT_LADDER.index(_NATIVE_LEVEL_TIERS.get(level, level)), level)
        for level in levels
        if _NATIVE_LEVEL_TIERS.get(level, level) in REASONING_EFFORT_LADDER
    ]
    if not ranked:
        return None
    target = REASONING_EFFORT_LADDER.index(effort)
    _rank, native = min(ranked, key=lambda pair: (abs(pair[0] - target), -pair[0]))
    return native


def _is_gpt_oss_harmony_template(
    template_applicator,
    *,
    model_name: str = "",
    tools: list[dict] | None = None,
) -> bool:
    """Identify GPT-OSS templates whose wire format is OpenAI Harmony."""
    templates = _chat_template_strings(
        getattr(template_applicator, "chat_template", None), tools=tools
    )
    if templates:
        return any(
            _looks_like_gpt_oss_harmony_template(template) for template in templates
        )
    return _looks_like_gpt_oss(model_name)


def _collapse_harmony_system_messages(messages: list[dict]) -> list[dict]:
    """Make every system instruction visible to leading-only Harmony templates.

    GPT-OSS' published template consumes a system/developer role only at index
    zero and silently skips later system roles.  Harmony has no mid-conversation
    system frame, so preserve authority by joining all system instructions into
    the single leading developer frame the template does support.
    """
    # Harmony consumes at most the first message as an instruction. This also
    # catches two consecutive leading system messages: the second is otherwise
    # just as invisible as one placed after a user turn.
    instruction_roles = {"system", "developer"}
    if not any(
        index > 0 and message.get("role") in instruction_roles
        for index, message in enumerate(messages)
    ):
        return messages

    instruction_messages = [
        message for message in messages if message.get("role") in instruction_roles
    ]
    if any(set(message) - {"role", "content"} for message in instruction_messages):
        raise ValueError(
            "GPT-OSS/Harmony cannot preserve metadata on a conversation "
            "instruction message"
        )

    contents = [message.get("content") for message in instruction_messages]
    if not all(isinstance(content, str) for content in contents):
        raise ValueError(
            "GPT-OSS/Harmony system and developer messages must contain "
            "text-only content"
        )

    instruction_role = instruction_messages[0]["role"]
    if any(message["role"] != instruction_role for message in instruction_messages):
        raise ValueError(
            "GPT-OSS/Harmony cannot preserve mixed system and developer "
            "instruction roles"
        )

    collapsed = [
        message for message in messages if message.get("role") not in instruction_roles
    ]
    # All instructions have the same authority role here, so folding them into
    # the single leading frame supported by Harmony is lossless with respect to
    # role authority.
    collapsed.insert(
        0,
        {
            "role": instruction_role,
            "content": "\n\n".join(contents),
        },
    )
    return collapsed


# Qwen3.5-family templates render an assistant row's ``<think>`` block only
# while the row is part of the live multi-step tool loop (``loop.index0 >
# ns.last_query_index``) and drop it once a later user query makes the row
# history. The same tool-call row therefore renders differently in the tool
# round and in the next turn, so the tool round's prompt is never a prefix of
# the next turn's and the prefix cache re-prefills the whole conversation.
# Qwen3.8's template resolved this upstream with ``preserve_thinking``
# (default on): history rows keep the block. This literal identifies the
# older asymmetric branch; ``_retain_tool_loop_think_blocks`` gives its
# tool-loop rows the same stable rendering.
_TOOL_LOOP_THINK_LIVE_LITERAL = (
    "'\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content"
)
_ASSISTANT_ROW_START = "<|im_start|>assistant\n"
_ROW_START = "<|im_start|>"
_ROW_END = "<|im_end|>\n"
_TOOL_RESPONSE_ROW_STARTS = (
    "<|im_start|>user\n<tool_response>",
    "<|im_start|>tool\n",
)


def _template_drops_think_from_tool_loop_history(
    template_applicator, *, tools: list[dict] | None = None
) -> bool:
    """True for templates with the Qwen3.5 live-only think-block branch."""
    templates = _chat_template_strings(
        getattr(template_applicator, "chat_template", None), tools=tools
    )
    return any(
        _TOOL_LOOP_THINK_LIVE_LITERAL in template
        and "ns.last_query_index" in template
        and "<tool_response>" in template
        and "preserve_thinking" not in template
        for template in templates
    )


def _is_tool_response_message(message) -> bool:
    """A ``tool`` row, or a user row the template treats as a tool response."""
    if not isinstance(message, dict):
        return False
    if message.get("role") == "tool":
        return True
    if message.get("role") != "user":
        return False
    content = message.get("content")
    if isinstance(content, list) and _is_text_only_content_array(content):
        content = _join_text_parts(content)
    if not isinstance(content, str):
        return False
    stripped = content.strip()
    return stripped.startswith("<tool_response>") and stripped.endswith(
        "</tool_response>"
    )


def _assistant_reasoning_for_template(message: dict) -> str:
    """The reasoning the template would render for ``message`` live."""
    # Mirrors Qwen3.5's template: a string ``reasoning_content`` is used as
    # is (an empty string renders an empty block), and only a non-string
    # field falls back to the ``<think>`` span in ``content``.
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str):
        return reasoning.strip()
    content = message.get("content")
    if isinstance(content, list) and _is_text_only_content_array(content):
        content = _join_text_parts(content)
    if isinstance(content, str) and "</think>" in content:
        return (
            content.split("</think>")[0]
            .rstrip("\n")
            .split("<think>")[-1]
            .lstrip("\n")
            .strip()
        )
    return ""


def _rendered_row_starts(prompt: str) -> list[int]:
    """Offsets of every ``<|im_start|>`` that opens a rendered row: the very
    first byte, or right after a row terminator. Role markers quoted inside a
    message body are not preceded by a terminator and are left alone."""
    starts: list[int] = []
    search = 0
    while True:
        index = prompt.find(_ROW_START, search)
        if index < 0:
            return starts
        if index == 0 or prompt.startswith(_ROW_END, index - len(_ROW_END)):
            starts.append(index)
        search = index + len(_ROW_START)


def _last_query_index(messages: list) -> int:
    """Index of the last user row that is a real query, exactly as Qwen3.5's
    template computes ``ns.last_query_index``: the template renders every
    assistant row *after* it live (with its ``<think>`` block) and every
    row at or before it as history (without)."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if (
            isinstance(message, dict)
            and message.get("role") == "user"
            and not _is_tool_response_message(message)
        ):
            return index
    return len(messages) - 1


def _retain_tool_loop_think_blocks(prompt: str, messages: list) -> str:
    """Render history tool-loop assistant rows the way they rendered live.

    Every assistant row that is followed by a tool response was rendered
    with its ``<think>`` block when it was the live turn. Give the same row
    the same block once it is history, so the tool round's prompt stays a
    byte prefix of the next turn's. Which rows the template rendered live is
    decided the way the template decides it (``_last_query_index``), never
    by inspecting the rendered text; those rows and rows not followed by a
    tool response are left exactly as rendered.

    Rows are located structurally (``_rendered_row_starts``) and the
    rendered row sequence must agree with ``messages`` — the same number of
    assistant rows (plus at most the trailing generation prompt) and a tool
    response row right after each row that gets a block. Any disagreement
    returns the prompt untouched rather than editing the wrong row.
    """
    live_after = _last_query_index(messages)
    assistants: list[tuple[dict, bool]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        following = messages[index + 1] if index + 1 < len(messages) else None
        # Rows the template rendered live already carry their block.
        assistants.append(
            (message, index <= live_after and _is_tool_response_message(following))
        )
    if not any(followed for _, followed in assistants):
        return prompt
    starts = _rendered_row_starts(prompt)
    assistant_rows = [
        row
        for row, start in enumerate(starts)
        if prompt.startswith(_ASSISTANT_ROW_START, start)
    ]
    # A trailing generation prompt is an assistant row that never closes.
    if (
        assistant_rows
        and assistant_rows[-1] == len(starts) - 1
        and _ROW_END not in prompt[starts[assistant_rows[-1]] :]
    ):
        assistant_rows.pop()
    if len(assistant_rows) != len(assistants):
        return prompt
    edits: list[tuple[int, str]] = []
    for row, (message, followed) in zip(assistant_rows, assistants):
        body = starts[row] + len(_ASSISTANT_ROW_START)
        if not followed:
            continue
        if row + 1 >= len(starts) or not any(
            prompt.startswith(marker, starts[row + 1])
            for marker in _TOOL_RESPONSE_ROW_STARTS
        ):
            return prompt
        edits.append(
            (
                body,
                "<think>\n"
                + _assistant_reasoning_for_template(message)
                + "\n</think>\n\n",
            )
        )
    pieces: list[str] = []
    cursor = 0
    for at, block in edits:
        pieces.append(prompt[cursor:at])
        pieces.append(block)
        cursor = at
    pieces.append(prompt[cursor:])
    return "".join(pieces)


def is_flint_chat_template(
    template_applicator, *, tools=None, chat_template_kwargs=None
):
    """Match the validated native template, including local copies and overrides."""
    template = (chat_template_kwargs or {}).get("chat_template")
    if template is None:
        template = getattr(template_applicator, "chat_template", None)
    sources = _chat_template_strings(template, tools=tools)
    return (
        len(sources) == 1
        and hashlib.sha256(sources[0].encode("utf-8")).hexdigest()
        == "7940f4ffa3275c36caa4a582f845aaad79da11018b3961e8fbcad6ae29733466"
    )


def sanitize_template_inputs(
    messages, tools, template_applicator, *, include_reasoning_sentinels=False
):
    """Return (messages, tools) with control markers neutralized; fail closed to the baseline markers."""
    try:
        messages = _sanitize_messages_for_template(
            messages,
            template_applicator,
            include_reasoning_sentinels=include_reasoning_sentinels,
        )
    except Exception as e:
        logger.debug(
            "Chat-template marker sanitisation failed (%s); applying baseline-marker fallback",
            e,
        )
        messages = _baseline_sanitize_messages(messages)
    try:
        tools = _sanitize_tools_for_template(
            tools,
            template_applicator,
            include_reasoning_sentinels=include_reasoning_sentinels,
        )
    except Exception as e:
        logger.debug(
            "Chat-template tool-marker sanitisation failed (%s); applying baseline-marker fallback",
            e,
        )
        tools = _baseline_sanitize_tools(tools)
    return messages, tools


def _continuation_span(
    prompt: str, messages: list[dict], render: Callable[[list[dict], bool], str]
) -> tuple[str, str]:
    """Locate the final assistant span with paired renders, failing closed.

    ``render`` uses the same template/options as ``prompt``, without native
    continuation. A history-only generation render supplies the open assistant
    header. An empty-final render verifies the exact suffix to remove.
    """
    content = normalize_assistant_content(messages[-1].get("content"))
    empty_messages = [*messages[:-1], {**messages[-1], "content": ""}]
    empty = render(empty_messages, False)
    try:
        prefix = render(messages[:-1], True)
    except Exception:
        # Some templates cannot render history alone (e.g. assistant-only
        # requests). Probe the final content slot below instead.
        prefix = None
    if content and isinstance(prefix, str) and prompt.startswith(prefix + content):
        end = len(prefix) + len(content)
        if empty == prefix + prompt[end:]:
            return prefix, content

    # A generation header may include implicit reasoning absent from a supplied
    # assistant row. Locate that row by replacing only its content with a unique
    # probe, then require the original and empty renders to agree on both sides.
    marker = "\u27e6continuation-boundary\u27e7"
    while marker in prompt or marker in content:
        marker += "_"
    try:
        probe = render([*messages[:-1], {**messages[-1], "content": marker}], False)
    except Exception:
        probe = ""
    if probe.count(marker) == 1:
        prefix, suffix = probe.split(marker)
        if (
            empty == prefix + suffix
            and prompt.startswith(prefix)
            and prompt.endswith(suffix)
            and len(prompt) >= len(prefix) + len(suffix)
        ):
            end = len(prompt) - len(suffix)
            rendered_content = prompt[len(prefix) : end]
            if rendered_content or not content:
                return prefix, rendered_content

    # Legacy templates may reject probe text. Keep last-occurrence compatibility
    # only when deleting that exact span reproduces the empty-final render and
    # no other occurrence does; suffix collisions must never choose a boundary.
    if content:
        matches = []
        start = prompt.find(content)
        while start >= 0:
            end = start + len(content)
            if prompt[:start] + prompt[end:] == empty:
                matches.append(start)
            start = prompt.find(content, start + 1)
        if len(matches) == 1 and matches[0] == prompt.rfind(content):
            return prompt[: matches[0]], content
    raise ValueError(
        "Chat template cannot continue_final_message: final assistant content "
        "was not found at a verifiable boundary in the rendered prompt"
    )


def _truncate_for_continuation(
    prompt: str, messages: list[dict], render: Callable[[list[dict], bool], str]
) -> str:
    prefix, content = _continuation_span(prompt, messages, render)
    return prefix + content


def apply_chat_template(
    template_applicator,
    messages: list[dict],
    tools: list[dict] | None = None,
    enable_thinking: bool | None = None,
    model_name: str = "",
    add_generation_prompt: bool = True,
    chat_template_kwargs: dict | None = None,
    continue_final_message: bool = False,
) -> str:
    """Apply a chat template to messages with consistent fallback behavior.

    Thin wrapper over ``_render_chat_template`` (which owns every fallback)
    that afterwards gives Qwen3.5-style templates a stable rendering for
    tool-loop assistant rows (see ``_retain_tool_loop_think_blocks``).
    """
    prompt = _render_chat_template(
        template_applicator,
        messages,
        tools=tools,
        enable_thinking=enable_thinking,
        model_name=model_name,
        add_generation_prompt=add_generation_prompt,
        chat_template_kwargs=chat_template_kwargs,
        continue_final_message=continue_final_message,
    )
    if isinstance(prompt, str) and _template_drops_think_from_tool_loop_history(
        template_applicator, tools=tools
    ):
        prompt = _retain_tool_loop_think_blocks(prompt, messages)
    return prompt


def _render_chat_template(
    template_applicator,
    messages: list[dict],
    tools: list[dict] | None = None,
    enable_thinking: bool | None = None,
    model_name: str = "",
    add_generation_prompt: bool = True,
    chat_template_kwargs: dict | None = None,
    continue_final_message: bool = False,
) -> str:
    """Apply a chat template to messages with consistent fallback behavior.

    Applies a chat template with consistent fallback for ``enable_thinking``
    and ``tools`` parameters.

    Args:
        template_applicator: Object with ``apply_chat_template`` method
            (tokenizer or processor).
        messages: List of chat messages in OpenAI format.
        tools: Converted tool definitions for the template, or None.
        enable_thinking: Whether to enable thinking mode.
            - True/False: explicit control
            - None: auto-detect (True except for coder models)
        model_name: Model name string, used for auto-detection of
            ``enable_thinking`` when set to None.
        add_generation_prompt: Whether the template should append the
            assistant generation prefix (default True).
            Also passed False by the reasoning-budget seed probe
            (``routes/chat.py::_template_generation_prefix``), which renders the
            SAME conversation with and without the generation prompt and takes
            the delta to isolate the template-added prefix exactly.
        continue_final_message: Continue the final assistant content, omitting
            turn terminators. Requires add_generation_prompt=False.

    Returns:
        The formatted prompt string.  Falls back to a plain
        ``role: content`` format if the applicator has no
        ``apply_chat_template`` method.
    """
    from .deepseek_v4_0731 import encode_messages, is_deepseek_v4_0731

    is_deepseek_v4 = is_deepseek_v4_0731(model_name)
    # Original V4 checkpoints only; V4.1 and 0731 have their own templates.
    is_original_v4 = (
        re.search(r"deepseek.*v4(?![._-]?1(?!\d))", model_name, re.IGNORECASE)
        is not None
        and not is_deepseek_v4
    )

    # F-111: flatten text-only OpenAI-o1+ content arrays
    # (``content: [{"type":"text","text":"X"}]``) into the plain string
    # the HF chat templates expect. Runs FIRST so the sanitiser and the
    # template itself both see a uniform ``content`` shape. A non-text
    # part on a ``tool``-role message raises ``ValueError`` — surfaced
    # by the caller (``routes/chat.py``) as HTTP 400. NOT wrapped in a
    # try/except: silently dropping a non-text tool part would reopen
    # the same "tool content missing" footgun (Qwen3 rendered an empty
    # ``<tool_response>``, Hermes3 ``TypeError``-d).
    messages = _normalize_text_only_content_arrays(messages)
    if continue_final_message:
        messages = [
            *messages[:-1],
            {
                **messages[-1],
                "content": normalize_assistant_content(messages[-1].get("content")),
            },
        ]

    # GH-973: enforce the assistant tool_call.arguments = dict invariant
    # BEFORE any Jinja rendering. Every mainstream HF chat template
    # (Qwen3 / Hermes / Llama3 / GLM4 / Nemotron / minimax) iterates
    # ``tool_call.arguments|items`` and blows up with
    # ``TypeError: Can only get item pairs from a mapping`` when the
    # OpenAI-wire JSON-string form leaks through. Upstream normalisers
    # in ``routes/chat.py::extract_multimodal_content`` and
    # ``engine/batched.py::_normalize_tool_call_arguments_for_template``
    # cover the standard ``/v1/chat/completions`` non-MLLM path, but
    # every other caller (guided-generation
    # ``BatchedEngine.stream_guided_completion``, native-video path,
    # direct engine callers, tests) bypasses them. Applying the
    # invariant here — the single ``apply_chat_template`` choke point —
    # closes the gap uniformly. Idempotent: dict-form arguments pass
    # through unchanged, so callers that already normalised pay no cost.
    messages = _normalize_assistant_tool_call_arguments(messages)

    # Neutralize chat-template role markers in untrusted (user/tool)
    # content BEFORE the tokenizer parses them. Runs unconditionally for
    # every template-render path in the project (this is the single
    # wrapper every caller funnels through), so the fix is template-
    # agnostic — no per-model handling. See ``_sanitize_messages_for_template``.
    # Fail CLOSED on sanitiser exceptions — falling back to the literal
    # ``_CHAT_TEMPLATE_ROLE_MARKERS`` baseline. Swallowing the failure
    # and rendering raw input would reopen the exact prompt-injection
    # vector this PR closes (codex r7 BLOCKING — same fallback shape as
    # ``rapid_mlx/models/mllm.py::_apply_native_video_template``).
    try:
        messages = _sanitize_messages_for_template(
            messages,
            template_applicator,
            include_reasoning_sentinels=is_deepseek_v4 or is_original_v4,
        )
    except Exception as e:
        logger.debug(
            "Chat-template marker sanitisation failed (%s); applying "
            "baseline-marker fallback",
            e,
        )
        messages = _baseline_sanitize_messages(messages)
    # Same defence on tool definitions (codex r5 P1) — they are also
    # client-supplied strings rendered into the prompt via the
    # template's ``tools=`` kwarg or the system-prompt injection
    # fallback (``_inject_tools_into_messages``).
    try:
        tools = _sanitize_tools_for_template(
            tools,
            template_applicator,
            include_reasoning_sentinels=is_deepseek_v4 or is_original_v4,
        )
    except Exception as e:
        logger.debug(
            "Chat-template tool-marker sanitisation failed (%s); applying "
            "baseline-marker fallback",
            e,
        )
        tools = _baseline_sanitize_tools(tools)

    # The published GPT-OSS template accepts a mid-conversation system role but
    # has no loop branch for it, so rendering succeeds while deleting the
    # instruction.  Error-driven compatibility fallback (#1543) cannot catch a
    # successful lossy render.  Normalize only the Harmony family, whose wire
    # protocol has a single leading developer instruction frame.
    if _is_gpt_oss_harmony_template(
        template_applicator, model_name=model_name, tools=tools
    ):
        messages = _collapse_harmony_system_messages(messages)

    # DeepSeek-V4-Flash-0731 intentionally ships a Python encoder instead of
    # a Jinja template.  Route by model identity before the generic tokenizer
    # fallback (which would otherwise silently apply ChatML).
    def _render_without_continuation(candidate_messages, generation):
        return _render_chat_template(
            template_applicator,
            candidate_messages,
            tools=tools,
            enable_thinking=enable_thinking,
            model_name=model_name,
            add_generation_prompt=generation,
            chat_template_kwargs=chat_template_kwargs,
        )

    if is_deepseek_v4:
        prompt = encode_messages(
            messages,
            tools=tools,
            enable_thinking=enable_thinking is not False,
            add_generation_prompt=add_generation_prompt,
        )
        return (
            _truncate_for_continuation(prompt, messages, _render_without_continuation)
            if continue_final_message
            else prompt
        )

    if is_original_v4:
        import copy
        import json

        from .deepseek_v4_flash import encode_messages as encode_original

        work = copy.deepcopy(messages)
        # OpenAI's developer role carries system instructions; the native
        # encoder drops developer turns before the final request turn.
        final_turn = max(
            (i for i, m in enumerate(work) if m.get("role") in {"user", "developer"}),
            default=-1,
        )
        for index, message in enumerate(work):
            if message.get("role") == "developer" and index < final_turn:
                message["role"] = "system"
        if tools:
            if not work or work[0].get("role") != "system":
                work.insert(0, {"role": "system", "content": ""})
            work[0]["tools"] = tools
        for message in work:
            for call in message.get("tool_calls") or []:
                if not isinstance(call.get("function"), dict):
                    call["function"] = {
                        "name": call.get("name"),
                        "arguments": call.get("arguments"),
                    }
                arguments = call["function"].get("arguments")
                if not isinstance(arguments, str):
                    call["function"]["arguments"] = json.dumps(
                        arguments, ensure_ascii=False
                    )
        prompt = encode_original(
            work, thinking_mode="thinking" if enable_thinking is not False else "chat"
        )
        if (
            not add_generation_prompt
            and work
            and work[-1].get("role") in {"user", "developer", "tool"}
        ):
            suffix = "<｜Assistant｜>" + (
                "<think>" if enable_thinking is not False else "</think>"
            )
            if prompt.endswith(suffix):
                prompt = prompt[: -len(suffix)]
        return (
            _truncate_for_continuation(prompt, messages, _render_without_continuation)
            if continue_final_message
            else prompt
        )

    if not hasattr(template_applicator, "apply_chat_template"):
        # Fallback for models without apply_chat_template.
        # Inject tools into the system prompt so the model still sees
        # function schemas — same treatment as the TypeError fallback
        # below.  Fixes #120.
        if tools:
            messages = _inject_tools_into_messages(messages, tools)
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return prompt + "\nassistant:" if add_generation_prompt else prompt

    if enable_thinking is None:
        native_effort = (chat_template_kwargs or {}).get("reasoning_effort")
        native_levels = (
            detect_native_reasoning_effort_levels(
                getattr(template_applicator, "chat_template", None), tools=tools
            )
            if native_effort == "off"
            else None
        )
        enable_thinking = (
            False
            if native_levels and "off" in native_levels
            else "coder" not in model_name.lower()
        )

    template_kwargs: dict = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
        "enable_thinking": enable_thinking,
    }
    if continue_final_message:
        template_kwargs["continue_final_message"] = True
    if tools:
        template_kwargs["tools"] = tools

    supplied_template_kwargs = chat_template_kwargs or {}
    supplied_effort = supplied_template_kwargs.get("reasoning_effort")
    supplied_effort_is_off = isinstance(supplied_effort, str) and (
        supplied_effort.strip().lower() == "none"
    )

    # Pass through client-supplied ``chat_template_kwargs`` keys (e.g.
    # ``reasoning_effort`` for Qwen3.8) into the template render. Server-
    # controlled keys (``tokenize``, ``add_generation_prompt``,
    # ``enable_thinking``, ``tools``) are never overridden — the resolved
    # values above take precedence. Unknown keys may raise ``TypeError``
    # on templates that do not accept them; the error-driven fallback
    # below (and the ``reasoning_effort`` pop in the second retry) handles
    # that exactly as it does today.
    for key, value in supplied_template_kwargs.items():
        if key in (
            "tokenize",
            "add_generation_prompt",
            "continue_final_message",
            "enable_thinking",
            "tools",
        ):
            continue
        if key not in template_kwargs:
            template_kwargs[key] = value

    # Hy4's nested validation does not expose a generic effort vocabulary.
    # Recognize its native envelope so an off request reaches the template.
    if enable_thinking is False and any(
        "<tool_calls{}>" in source
        and "</tool_call{}>" in source
        and "'no_think'" in source
        for source in _chat_template_strings(
            getattr(template_applicator, "chat_template", None), tools=tools
        )
    ):
        template_kwargs.setdefault("reasoning_effort", "no_think")

    # GPT-OSS / Harmony-style templates do not expose an on/off
    # ``enable_thinking`` switch; they expose ``reasoning_effort`` and default
    # it to ``medium``. When a route already resolved ``enable_thinking=False``
    # (tools / strict-json / casual-chat auto-disable, or explicit client
    # opt-out), request the lowest native effort instead of letting the
    # template silently ignore the off flag and keep ``Reasoning: medium``.
    if (
        enable_thinking is False
        and _template_uses_reasoning_effort_without_enable_thinking(
            template_applicator, model_name=model_name, tools=tools
        )
    ):
        template_kwargs.setdefault("reasoning_effort", "low")

    # Effort-only templates can expose a native off level instead of a boolean.
    if enable_thinking is False:
        for source in _chat_template_strings(
            getattr(template_applicator, "chat_template", None), tools=tools
        ):
            reads, _ = _template_context_facts_for_source(source)
            if (
                "reasoning_effort" in reads
                and "enable_thinking" not in reads
                and "none" in (_native_reasoning_effort_levels_for_source(source) or ())
            ):
                template_kwargs.setdefault("reasoning_effort", "none")

    # Templates with their own boolean switch and no ``enable_thinking``
    # (Cohere North Mini Code reads ``reasoning``, default on): a resolved off
    # flag becomes that switch, so Desktop's default and ``rapid-mlx chat``
    # without ``--think`` actually turn reasoning off (#3045). Detection is
    # template-driven (the template reads the name from its context and
    # branches on it as a boolean), not a model-name match. A client that
    # already passed the switch keeps control. A non-``none``
    # ``reasoning_effort`` also keeps control; ``none`` is the portable off
    # value and must still seed a detected boolean switch for templates that
    # do not derive the switch from effort themselves.
    if enable_thinking is False and (
        "reasoning_effort" not in supplied_template_kwargs or supplied_effort_is_off
    ):
        switch = template_thinking_switch(
            getattr(template_applicator, "chat_template", None), tools=tools
        )
        if switch is not None:
            template_kwargs.setdefault(switch, False)

    # Hy3 chat_template.jinja defaults ``reasoning_effort=no_think`` which
    # empirically returns "France" instead of "Paris" on factual-recall
    # questions (upstream PR #1211 comment 4927711484, 2026-07-09 spike).
    # Override the default to ``low`` for Hy3 so out-of-the-box requests
    # produce correct answers without the client having to learn the
    # template kwarg. Fires ONLY when:
    #   * model_name signals Hy3 (separator-bounded, case-insensitive family
    #     match via `_HY3_MODEL_NAME_RE` — not a loose substring)
    #   * ``enable_thinking`` is not False (a client that explicitly
    #     disabled thinking wants no_think — respect that intent)
    # ``setdefault`` (not direct assignment) preserves a client-supplied
    # ``chat_template_kwargs.reasoning_effort`` (plumbed in above) so an
    # explicit request wins over the Hy3 ``low`` default.
    if _looks_like_hy3(model_name) and enable_thinking is not False:
        template_kwargs.setdefault("reasoning_effort", "low")

    def _apply_native(candidate_messages, **candidate_kwargs):
        if not candidate_kwargs.get("continue_final_message"):
            return template_applicator.apply_chat_template(
                candidate_messages, **candidate_kwargs
            )
        legacy_kwargs = dict(candidate_kwargs)
        legacy_kwargs.pop("continue_final_message")

        def render(rows, generation):
            return template_applicator.apply_chat_template(
                rows, **{**legacy_kwargs, "add_generation_prompt": generation}
            )

        # Accepting the native flag is not proof that an applicator honors it.
        # Construct every continuation from the paired closed/empty/probe proof.
        closed = render(candidate_messages, False)
        proven = _truncate_for_continuation(closed, candidate_messages, render)
        return proven

    def _apply_with_alternating_fallback(
        candidate_messages: list[dict], candidate_kwargs: dict
    ) -> str:
        try:
            return _apply_native(candidate_messages, **candidate_kwargs)
        except Exception as exc:
            if "conversation roles must alternate" not in str(exc).lower():
                raise
            has_tools = any(
                isinstance(message, dict) and message.get("role") == "tool"
                for message in candidate_messages
            )
            flattened = (
                _flatten_tool_history_for_alternating_template(candidate_messages)
                if has_tools
                else candidate_messages
            )
            flattened = _merge_adjacent_user_messages(flattened)
            alternating_kwargs = dict(candidate_kwargs)
            if has_tools:
                fallback_tools = alternating_kwargs.pop("tools", None)
                if fallback_tools:
                    flattened = _inject_tools_into_messages(flattened, fallback_tools)
            try:
                return _apply_native(flattened, **alternating_kwargs)
            except Exception:
                raise exc

    def _apply_with_mid_system_fallback(
        candidate_messages: list[dict], candidate_kwargs: dict
    ) -> str:
        """Retry templates that explicitly reject a non-leading system role.

        Render the client's message order first so templates that accept
        mid-conversation system messages keep their native semantics.  Only
        the well-known Qwen/Llama/Gemma guard opts into the compatibility
        retry; unrelated template failures must remain unchanged.
        """
        try:
            return _apply_with_alternating_fallback(
                candidate_messages, candidate_kwargs
            )
        except Exception as original:
            if "System message must be at the beginning." not in str(original):
                raise

            first_body = next(
                (
                    index
                    for index, message in enumerate(candidate_messages)
                    if message.get("role") != "system"
                ),
                len(candidate_messages),
            )
            has_mid_system = any(
                message.get("role") == "system"
                for message in candidate_messages[first_body:]
            )
            if not has_mid_system:
                raise

            system_messages = [
                message
                for message in candidate_messages
                if message.get("role") == "system"
            ]
            # Collapsing multiple system messages cannot faithfully preserve
            # per-message metadata such as ``name``. Refuse that lossy retry
            # and surface the template's original diagnostic instead.
            if any(set(message) - {"role", "content"} for message in system_messages):
                raise

            system_contents = [
                message.get("content")
                for message in system_messages
                if message.get("content")
            ]
            if all(isinstance(content, str) for content in system_contents):
                merged_system_content: str | list = "\n\n".join(system_contents)
            else:
                # Multimodal templates may carry structured content arrays.
                # Preserve those parts instead of stringifying them; inject a
                # text separator between instructions so their boundaries do
                # not disappear when two system messages are combined.
                merged_parts: list = []
                for content in system_contents:
                    if merged_parts:
                        merged_parts.append({"type": "text", "text": "\n\n"})
                    if isinstance(content, list):
                        merged_parts.extend(content)
                    elif isinstance(content, dict):
                        merged_parts.append(content)
                    else:
                        merged_parts.append({"type": "text", "text": str(content)})
                merged_system_content = merged_parts
            collapsed = [
                message
                for message in candidate_messages
                if message.get("role") != "system"
            ]
            if merged_system_content:
                collapsed.insert(
                    0, {"role": "system", "content": merged_system_content}
                )

            try:
                return _apply_with_alternating_fallback(collapsed, candidate_kwargs)
            except Exception:
                # Preserve the first diagnostic: it describes the client input
                # that triggered compatibility handling, not our retry shape.
                raise original

    try:
        return _apply_with_mid_system_fallback(messages, template_kwargs)
    except TypeError as e:
        retry_messages = messages
        # DeepSeek-R1's published template concatenates historical tool-call
        # arguments as text, while the majority of HF templates iterate them as
        # mappings.  The shared boundary normalises to the majority mapping
        # form above; retry the exact inverse incompatibility with JSON strings
        # before treating the TypeError as an unsupported template kwarg.
        if 'can only concatenate str (not "dict") to str' in str(e):
            string_argument_messages = _serialize_assistant_tool_call_arguments(
                messages
            )
            if string_argument_messages is not messages:
                retry_messages = string_argument_messages
                try:
                    return _apply_with_mid_system_fallback(
                        string_argument_messages, template_kwargs
                    )
                except TypeError:
                    # It was not the known argument-shape incompatibility; keep
                    # the existing generic kwarg/tools fallback behaviour.
                    pass
        # Step 1: retry without enable_thinking (many templates don't support it).
        # Codex round-1 NIT fix (PR #1070 finding #4): keep
        # ``reasoning_effort`` on this first retry so a Hy3 checkpoint
        # that supports ``reasoning_effort`` but rejects
        # ``enable_thinking`` still gets the ``low`` override. Only drop
        # ``reasoning_effort`` on the SECOND TypeError below, when we
        # know the retry itself failed.
        logger.debug("Chat template TypeError, retrying without enable_thinking: %s", e)
        template_kwargs.pop("enable_thinking", None)
        try:
            return _apply_with_mid_system_fallback(retry_messages, template_kwargs)
        except TypeError as e2:
            # Second failure. Only drop ``reasoning_effort`` when the error
            # actually names it (codex R8 BLOCKING: unconditionally popping it
            # here loses the load-bearing Hy3 ``reasoning_effort="low"`` override
            # when the REAL culprit is ``tools`` — the template rejects tools,
            # not reasoning_effort, and the prompt-injection tools fallback below
            # would then run without the override, regressing Hy3 factual
            # recall). When the failure is about tools, keep reasoning_effort so
            # the tools fallback preserves it.
            # Match Python's ACTUAL unexpected-kwarg error text rather than a
            # loose substring (codex R9 NIT: a template/user error that merely
            # mentions ``reasoning_effort`` in another context must not trigger
            # the drop). CPython raises: "<fn>() got an unexpected keyword
            # argument 'reasoning_effort'".
            _e2 = str(e2)
            reasoning_effort_is_culprit = (
                "unexpected keyword argument 'reasoning_effort'" in _e2
                or 'unexpected keyword argument "reasoning_effort"' in _e2
            )
            if reasoning_effort_is_culprit:
                logger.debug(
                    "Chat template TypeError persisted, dropping "
                    "reasoning_effort (named as unexpected kwarg): %s",
                    e2,
                )
                template_kwargs.pop("reasoning_effort", None)
            else:
                logger.debug(
                    "Chat template TypeError persisted (not reasoning_effort) — "
                    "keeping reasoning_effort for the tools fallback: %s",
                    e2,
                )

        # Step 2: template also rejects tools — fall back to prompt injection.
        # Restore enable_thinking: the step-1 pop removed it because we
        # didn't know yet whether the failure was about enable_thinking
        # or about tools.  Now we know it was tools, so re-add
        # enable_thinking for the final retry so thinking-capable models
        # (Qwen, DeepSeek) don't silently lose that feature.  Fixes #122.
        template_kwargs.pop("tools", None)
        if enable_thinking is not None:
            template_kwargs["enable_thinking"] = enable_thinking
        if tools:
            logger.info(
                "Chat template doesn't support tools param — "
                "injecting %d tool definitions into system prompt",
                len(tools),
            )
            injected = _inject_tools_into_messages(retry_messages, tools)
            try:
                return _apply_with_mid_system_fallback(injected, template_kwargs)
            except TypeError:
                # enable_thinking also unsupported after all — drop it
                template_kwargs.pop("enable_thinking", None)
                return _apply_with_mid_system_fallback(injected, template_kwargs)

        return _apply_with_mid_system_fallback(retry_messages, template_kwargs)
