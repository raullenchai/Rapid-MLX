# SPDX-License-Identifier: Apache-2.0
"""
Tests for Responses-API-to-Chat-Completions adapter.

Pure-logic tests for rapid_mlx/api/responses_adapter.py — no MLX
dependency. Mirrors the test shape of test_anthropic_adapter.py.
"""

import json

import pytest
from pydantic import ValidationError

from rapid_mlx.api.models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionResponse,
    FunctionCall,
    Message,
    PromptTokensDetails,
    ToolCall,
    Usage,
)
from rapid_mlx.api.responses_adapter import (
    _build_tool_call_output_item,
    _convert_status,
    _convert_text_format,
    _convert_tool_choice,
    _convert_tools,
    _merge_system_messages,
    normalize_responses_tool_types,
    openai_to_responses,
    responses_to_openai,
    validate_responses_tool_types,
)
from rapid_mlx.api.responses_models import (
    ResponsesContentItem,
    ResponsesInputItem,
    ResponsesRequest,
)

# ---------------------------------------------------------------------------
# Status mapping
# ---------------------------------------------------------------------------


class TestResponsesMaxTokensAlias:
    @pytest.mark.parametrize(
        "budgets, expected",
        [
            ({"max_tokens": 4}, 4),
            ({"max_tokens": 4, "max_output_tokens": 4}, 4),
            ({"max_tokens": 4, "max_output_tokens": None}, 4),
            ({"max_tokens": None, "max_output_tokens": 4}, 4),
            ({"max_tokens": None}, None),
            ({"max_output_tokens": 4}, 4),
            ({}, None),
        ],
    )
    def test_max_tokens_alias_normalized(self, budgets, expected):
        request = ResponsesRequest(model="test-model", input="hi", **budgets)
        assert request.max_output_tokens == expected

    def test_max_tokens_alias_conflict(self):
        with pytest.raises(
            ValidationError,
            match="Cannot specify both max_tokens and max_output_tokens with "
            "different values; use max_output_tokens only.",
        ):
            ResponsesRequest(
                model="test-model", input="hi", max_tokens=4, max_output_tokens=5
            )

    @pytest.mark.parametrize("bad_value", [0, -1, True, "4"])
    def test_max_tokens_alias_invalid(self, bad_value):
        with pytest.raises(ValidationError) as exc_info:
            ResponsesRequest(model="test-model", input="hi", max_tokens=bad_value)
        assert exc_info.value.errors()[0]["loc"] == ("max_tokens",)

    def test_max_tokens_alias_forwarded_to_chat(self):
        request = ResponsesRequest(model="test-model", input="hi", max_tokens=4)
        assert responses_to_openai(request).max_tokens == 4


class TestConvertStatus:
    def test_cancelled_to_failed(self):
        assert _convert_status("cancelled") == "failed"

    def test_length_to_incomplete(self):
        assert _convert_status("length") == "incomplete"

    def test_stop_to_completed(self):
        assert _convert_status("stop") == "completed"

    def test_tool_calls_to_completed(self):
        assert _convert_status("tool_calls") == "completed"

    def test_none_to_completed(self):
        assert _convert_status(None) == "completed"


# ---------------------------------------------------------------------------
# Tool conversion (Responses-flat → Chat-nested)
# ---------------------------------------------------------------------------


class TestConvertTools:
    def test_none_returns_none(self):
        assert _convert_tools(None) is None

    def test_empty_list_returns_none(self):
        assert _convert_tools([]) is None

    def test_function_tool_flat_to_nested(self):
        tools = _convert_tools(
            [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ]
        )
        assert tools is not None and len(tools) == 1
        td = tools[0]
        assert td.type == "function"
        assert td.function["name"] == "get_weather"
        assert td.function["description"] == "Get weather"
        assert td.function["parameters"]["properties"] == {"city": {"type": "string"}}

    def test_unsupported_tool_types_raise_400(self):
        """Yuki F13 (0.8.5 dogfood): unsupported tool types now raise a
        clean 400 instead of silently dropping. The chat/anthropic lanes
        already 400; the /v1/responses lane now matches.
        """
        from fastapi import HTTPException

        for unsupported in ("web_search", "code_interpreter", "image_generation"):
            with pytest.raises(HTTPException) as exc_info:
                _convert_tools(
                    [
                        {"type": "function", "name": "real_one"},
                        {"type": unsupported},
                    ]
                )
            assert exc_info.value.status_code == 400
            assert "unsupported_tool_type" in str(exc_info.value.detail)

    def test_drops_function_without_name(self):
        tools = _convert_tools([{"type": "function", "description": "no name"}])
        assert tools is None

    def test_missing_parameters_defaults_to_empty_object_schema(self):
        tools = _convert_tools([{"type": "function", "name": "minimal"}])
        assert tools is not None and len(tools) == 1
        assert tools[0].function["parameters"] == {"type": "object", "properties": {}}


class TestNormalizeResponsesToolTypes:
    """Codex 0.137 compat: ``normalize_responses_tool_types`` flattens
    ``type:"namespace"`` tool groups into their contained function tools
    and drops hosted tools the local engine cannot run, so the allowlist
    gate accepts a real Codex tools array instead of 400-ing on
    ``type:"namespace"``.
    """

    def test_flattens_namespace_into_function_tools(self):
        tools = [
            {"type": "function", "name": "shell"},
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "tools": [
                    {"type": "function", "name": "spawn_agent"},
                    {"type": "function", "name": "close_agent"},
                ],
            },
        ]
        normalize_responses_tool_types(tools)
        assert [t.get("type") for t in tools] == ["function", "function", "function"]
        assert [t["name"] for t in tools] == ["shell", "spawn_agent", "close_agent"]

    def test_drops_hosted_tools_when_codex_namespace_present(self):
        """Hosted tools are dropped ONLY when the request carries a
        ``namespace`` entry (Codex's fingerprint). Codex 0.137's real
        shape has 8 function + 1 namespace + 1 web_search; the namespace
        triggers the drop-hosted step so web_search / file_search are
        removed without 400-ing the whole request.
        """
        tools = [
            {"type": "function", "name": "shell"},
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "tools": [{"type": "function", "name": "spawn_agent"}],
            },
            {"type": "web_search"},
            {"type": "file_search"},
        ]
        normalize_responses_tool_types(tools)
        assert [t.get("type") for t in tools] == ["function", "function"]
        assert [t["name"] for t in tools] == ["shell", "spawn_agent"]

    def test_codex_shape_passes_validation(self):
        tools = [
            {"type": "function", "name": "exec_command"},
            {"type": "web_search"},
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "tools": [{"type": "function", "name": "spawn_agent"}],
            },
        ]
        normalize_responses_tool_types(tools)
        validate_responses_tool_types(tools)  # must not raise
        assert all(t["type"] == "function" for t in tools)
        assert {t["name"] for t in tools} == {"exec_command", "spawn_agent"}

    def test_noop_canonicalises_without_dropping_supported(self):
        tools = [
            {"type": "function", "name": "a"},
            {"type": "computer_use_preview"},
        ]
        normalize_responses_tool_types(tools)
        assert [t["type"] for t in tools] == ["function", "computer_20251022"]

    def test_hosted_only_preserves_f13_400_path(self):
        """F13 trade-off: hosted-only requests must NOT silent-drop —
        the direct-user case (no namespace fingerprint, caller genuinely
        asked for a hosted tool that will never run) still falls through
        to ``validate_responses_tool_types`` which raises 400. Silent-drop
        only fires when the request carries a ``namespace`` entry (Codex
        fingerprint).
        """
        # Hosted-only — must remain intact so validate raises 400.
        tools = [{"type": "web_search"}, {"type": "file_search"}]
        normalize_responses_tool_types(tools)
        assert [t.get("type") for t in tools] == ["web_search", "file_search"]
        # And validate does raise the 400 shape.
        with pytest.raises(Exception) as exc_info:
            validate_responses_tool_types(tools)
        assert "unsupported_tool_type" in str(exc_info.value)

    def test_mixed_direct_user_hosted_preserved_for_f13(self):
        """F13 trade-off round 2: a direct-user request with function AND
        hosted tools but NO namespace fingerprint (e.g. ``[function,
        web_search]``) must ALSO preserve the hosted entry so validate
        400s. The user genuinely asked for web_search alongside their
        function; silently dropping it would revive the exact pre-F13
        confusion (200 with tool that never runs). Only the presence of
        a namespace group tells us the request is Codex-shaped ambient
        noise vs a direct user request.
        """
        tools = [
            {"type": "function", "name": "shell"},
            {"type": "web_search"},
        ]
        normalize_responses_tool_types(tools)
        # No namespace → no drop → both entries preserved.
        assert [t.get("type") for t in tools] == ["function", "web_search"]
        # Validate raises 400 on web_search.
        with pytest.raises(Exception) as exc_info:
            validate_responses_tool_types(tools)
        assert "unsupported_tool_type" in str(exc_info.value)
        assert "web_search" in str(exc_info.value)

    def test_namespace_flatten_triggers_hosted_drop(self):
        """A namespace containing function tools counts as "has function"
        for the drop-hosted gate — so ``[namespace, web_search]`` drops the
        web_search after flattening the namespace's function children.
        """
        tools = [
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "tools": [{"type": "function", "name": "spawn_agent"}],
            },
            {"type": "web_search"},
        ]
        normalize_responses_tool_types(tools)
        assert [t.get("type") for t in tools] == ["function"]
        assert tools[0]["name"] == "spawn_agent"

    def test_malformed_namespace_falls_through_to_validate(self):
        """Malformed ``namespace`` entries with a non-list ``tools`` field
        (e.g. ``"tools": 1``, ``"tools": {"..."}``, missing ``tools``) MUST
        NOT raise TypeError — they fall through untouched so
        ``validate_responses_tool_types`` returns a controlled 400 instead
        of leaking a server error. Codex adversarial review flagged the
        original ``for sub in t.get("tools") or []`` as unsafe.
        """
        for bad in [
            {"type": "namespace", "name": "x", "tools": 1},
            {"type": "namespace", "name": "x", "tools": "not-a-list"},
            {"type": "namespace", "name": "x", "tools": {"k": "v"}},
            {"type": "namespace", "name": "x"},  # missing tools
        ]:
            tools = [{"type": "function", "name": "f"}, dict(bad)]
            # Must not raise TypeError.
            normalize_responses_tool_types(tools)
            # Malformed namespace passes through untouched; validate
            # will 400 on the ``namespace`` type.
            assert any(t.get("type") == "namespace" for t in tools)
            # Explicitly prove the controlled 400 path fires.
            with pytest.raises(Exception) as exc_info:
                validate_responses_tool_types(tools)
            assert "unsupported_tool_type" in str(exc_info.value)

    def test_empty_namespace_with_hosted_does_not_silently_collapse(self):
        """Codex review round-2 case: an empty ``namespace`` (``tools=[]``)
        paired with a hosted tool must NOT normalize to ``[]``. Under the
        namespace-fingerprint gate the hosted tool IS dropped (namespace
        is present, so codex_fingerprint=True), but the empty namespace
        is preserved for validation and 400s on ``type:namespace``. Zero
        silent-success.
        """
        tools = [
            {"type": "namespace", "name": "x", "tools": []},
            {"type": "web_search"},
        ]
        normalize_responses_tool_types(tools)
        # Namespace fingerprint present → web_search dropped.
        # Empty namespace preserved for validate → 400 on `namespace`.
        assert any(t.get("type") == "namespace" for t in tools)
        # Validate raises 400 on the namespace (not silent success).
        with pytest.raises(Exception) as exc_info:
            validate_responses_tool_types(tools)
        assert "unsupported_tool_type" in str(exc_info.value)

    def test_namespace_with_nondict_children_falls_through(self):
        """Codex review round-2 case: ``{"type":"namespace","tools":["bad"]}``
        must NOT silently discard the non-dict child — the whole namespace
        entry is preserved so validate can 400 it. Otherwise a caller with
        a typo (list of strings instead of list of dicts) would see their
        namespace erased and get an ambiguous downstream error.
        """
        tools = [
            {"type": "function", "name": "f"},
            {"type": "namespace", "name": "x", "tools": ["bad-string-child"]},
        ]
        normalize_responses_tool_types(tools)
        # Namespace with non-dict children preserved for validate. No
        # silent flatten.
        types = [t.get("type") for t in tools]
        assert "namespace" in types
        assert "function" in types

    def test_namespace_with_hosted_child_falls_through(self):
        """Codex review round-4 case: ``{"type":"namespace","tools":
        [{"type":"web_search"}]}`` must NOT be flattened. If the namespace
        contains a hosted-typed child, the child would flow into the
        codex-fingerprint drop-hosted pass and get removed silently, so
        an invalid request (hosted tool wrapped in namespace) would
        become an empty success. Fix: only flatten when EVERY child is
        canonical ``type:function``; anything else preserves the
        namespace for validate 400.
        """
        tools = [
            {
                "type": "namespace",
                "name": "x",
                "tools": [{"type": "web_search"}],
            },
        ]
        normalize_responses_tool_types(tools)
        # Namespace with a hosted-typed child preserved for validate.
        # No silent flatten-then-drop.
        assert [t.get("type") for t in tools] == ["namespace"]
        with pytest.raises(Exception) as exc_info:
            validate_responses_tool_types(tools)
        assert "unsupported_tool_type" in str(exc_info.value)

    def test_namespace_with_mixed_children_falls_through(self):
        """Round-4 companion case: a namespace with one function child
        and one hosted child (mixed) must ALSO fall through. Otherwise
        the function child would flatten out and the hosted child would
        be silently dropped by the fingerprint step. Only all-function
        namespaces get flattened.
        """
        tools = [
            {
                "type": "namespace",
                "name": "x",
                "tools": [
                    {"type": "function", "name": "f"},
                    {"type": "file_search"},
                ],
            },
        ]
        normalize_responses_tool_types(tools)
        assert [t.get("type") for t in tools] == ["namespace"]
        with pytest.raises(Exception) as exc_info:
            validate_responses_tool_types(tools)
        assert "unsupported_tool_type" in str(exc_info.value)


class TestNamespaceReattachmentMapping:
    """Issue #2114: ``normalize_responses_tool_types`` returns a
    ``{function_name: namespace}`` mapping so the flattened function tools
    can carry their originating MCP namespace back to Codex for routing.
    Flattening otherwise discards the namespace identity, leaving the
    model's ``function_call`` unqualified (``lookup`` instead of
    ``mcp__example.lookup``).
    """

    def test_single_namespace_returns_mapping(self):
        tools = [
            {
                "type": "namespace",
                "name": "mcp__example",
                "tools": [{"type": "function", "name": "lookup"}],
            },
        ]
        mapping = normalize_responses_tool_types(tools)
        assert mapping == {"lookup": "mcp__example"}
        # Flatten still happened.
        assert [t["type"] for t in tools] == ["function"]
        assert tools[0]["name"] == "lookup"

    def test_multiple_children_all_mapped(self):
        tools = [
            {
                "type": "namespace",
                "name": "mcp__example",
                "tools": [
                    {"type": "function", "name": "lookup"},
                    {"type": "function", "name": "search"},
                ],
            },
        ]
        mapping = normalize_responses_tool_types(tools)
        assert mapping == {"lookup": "mcp__example", "search": "mcp__example"}

    def test_collision_two_namespaces_same_name_omitted(self):
        """MCP tool names are unique only WITHIN one server — two
        namespaces may both legally contain ``lookup``. A naive
        name→namespace dict would silently pick one server. The mapping
        OMITS the ambiguous name entirely so no misrouting occurs; the
        emitted ``function_call`` degrades to the pre-#2114 unqualified
        shape rather than routing to the wrong server.
        """
        tools = [
            {
                "type": "namespace",
                "name": "mcp__alpha",
                "tools": [{"type": "function", "name": "lookup"}],
            },
            {
                "type": "namespace",
                "name": "mcp__beta",
                "tools": [{"type": "function", "name": "lookup"}],
            },
        ]
        mapping = normalize_responses_tool_types(tools)
        # ``lookup`` is ambiguous → omitted (documented decision).
        assert "lookup" not in mapping
        assert mapping == {}
        # Both namespaces still flattened — the request is not rejected.
        assert [t["type"] for t in tools] == ["function", "function"]

    def test_collision_partial_only_ambiguous_name_omitted(self):
        """A collision on one name must not poison the sibling names. Two
        namespaces share ``lookup`` but each has a unique second tool —
        those unique names remain unambiguously attributable.
        """
        tools = [
            {
                "type": "namespace",
                "name": "mcp__alpha",
                "tools": [
                    {"type": "function", "name": "lookup"},
                    {"type": "function", "name": "alpha_only"},
                ],
            },
            {
                "type": "namespace",
                "name": "mcp__beta",
                "tools": [
                    {"type": "function", "name": "lookup"},
                    {"type": "function", "name": "beta_only"},
                ],
            },
        ]
        mapping = normalize_responses_tool_types(tools)
        assert mapping == {
            "alpha_only": "mcp__alpha",
            "beta_only": "mcp__beta",
        }
        assert "lookup" not in mapping

    def test_top_level_and_namespace_collision_omitted(self):
        """A bare name shared by a top-level (namespace-less) function AND
        a namespaced function is ambiguous — we cannot tell which the
        model meant, so it is omitted.
        """
        tools = [
            {"type": "function", "name": "lookup"},
            {
                "type": "namespace",
                "name": "mcp__example",
                "tools": [{"type": "function", "name": "lookup"}],
            },
        ]
        mapping = normalize_responses_tool_types(tools)
        assert mapping == {}

    def test_direct_tool_absent_from_mapping(self):
        """A direct (non-namespace) function tool contributes NO namespace
        — regression guard for shape (c): direct-user requests must never
        gain a spurious ``namespace``.
        """
        tools = [{"type": "function", "name": "lookup"}]
        mapping = normalize_responses_tool_types(tools)
        assert mapping == {}

    def test_nameless_namespace_not_attributable(self):
        """A namespace with a missing/empty ``name`` yields an
        unattributable origin — its children are never attached.
        """
        tools = [
            {
                "type": "namespace",
                "tools": [{"type": "function", "name": "lookup"}],
            },
        ]
        mapping = normalize_responses_tool_types(tools)
        assert mapping == {}
        # Still flattened (the shape is valid, only the name is absent).
        assert [t["type"] for t in tools] == ["function"]

    def test_empty_tools_returns_empty_mapping(self):
        assert normalize_responses_tool_types(None) == {}
        assert normalize_responses_tool_types([]) == {}

    def test_non_dict_function_child_does_not_raise(self):
        """A namespaced child whose ``function`` is a truthy non-dict
        (``"function": "lookup"``) must NOT raise AttributeError during
        mapping-build — it degrades to no attachment and is left for
        validation, not a 500."""
        tools = [
            {
                "type": "namespace",
                "name": "mcp__example",
                "tools": [{"type": "function", "function": "lookup"}],
            },
        ]
        # No exception; the child has no resolvable name → omitted.
        mapping = normalize_responses_tool_types(tools)
        assert mapping == {}

    def test_non_string_name_does_not_raise(self):
        """A non-string ``name`` (``[]``) must not be used as a dict key
        (unhashable → TypeError → 500). It is unresolvable → omitted,
        leaving the bad shape for validation."""
        # Namespaced child with a list name.
        ns_tools = [
            {
                "type": "namespace",
                "name": "mcp__example",
                "tools": [{"type": "function", "name": []}],
            },
        ]
        assert normalize_responses_tool_types(ns_tools) == {}
        # Top-level function tool with a list name.
        top_tools = [{"type": "function", "name": {"bad": "shape"}}]
        assert normalize_responses_tool_types(top_tools) == {}


class TestNamespaceOnFunctionCallItem:
    """Issue #2114: the built ``function_call`` output item carries the
    re-attached namespace, and serialization omits it when absent.
    """

    def _tool_call(self, name="lookup", args='{"q":"ping"}'):
        return ToolCall(
            id="call_abc",
            type="function",
            function=FunctionCall(name=name, arguments=args),
        )

    def test_build_item_attaches_namespace(self):
        item = _build_tool_call_output_item(
            self._tool_call(),
            uses_computer_use=False,
            namespace_by_tool={"lookup": "mcp__example"},
        )
        assert item.type == "function_call"
        assert item.namespace == "mcp__example"
        # exclude_none serialization surfaces it.
        dumped = json.loads(item.model_dump_json(exclude_none=True))
        assert dumped["namespace"] == "mcp__example"
        assert dumped["name"] == "lookup"

    def test_build_item_no_namespace_when_mapping_absent(self):
        """Direct request (no mapping) — regression shape (c): NO
        ``namespace`` field on the wire.
        """
        item = _build_tool_call_output_item(
            self._tool_call(),
            uses_computer_use=False,
            namespace_by_tool=None,
        )
        assert item.namespace is None
        dumped = json.loads(item.model_dump_json(exclude_none=True))
        assert "namespace" not in dumped

    def test_build_item_no_namespace_for_ambiguous_name(self):
        """A collision-omitted name is simply absent from the mapping, so
        ``.get`` returns None and no namespace is attached.
        """
        item = _build_tool_call_output_item(
            self._tool_call(name="lookup"),
            uses_computer_use=False,
            namespace_by_tool={"search": "mcp__other"},  # lookup omitted
        )
        assert item.namespace is None

    def test_nonstream_openai_to_responses_attaches_namespace(self):
        """End-to-end non-streaming path: ``openai_to_responses`` threads
        the mapping into the ``function_call`` output item, and the JSON
        envelope carries ``namespace``.
        """
        response = ChatCompletionResponse(
            id="cmpl_x",
            model="test-model",
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=AssistantMessage(
                        content=None,
                        tool_calls=[self._tool_call()],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=Usage(
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
            ),
        )
        request = ResponsesRequest(model="test-model", input="hi")
        result = openai_to_responses(
            response,
            model="test-model",
            request=request,
            created_at=0,
            namespace_by_tool={"lookup": "mcp__example"},
        )
        fc = [it for it in result.output if it.type == "function_call"]
        assert len(fc) == 1
        assert fc[0].namespace == "mcp__example"
        envelope = json.loads(result.model_dump_json(exclude_none=True))
        emitted = [o for o in envelope["output"] if o["type"] == "function_call"][0]
        assert emitted["namespace"] == "mcp__example"

    def test_nonstream_no_namespace_without_mapping(self):
        """Regression shape (c): non-streaming direct request emits NO
        ``namespace`` field.
        """
        response = ChatCompletionResponse(
            id="cmpl_x",
            model="test-model",
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=AssistantMessage(
                        content=None,
                        tool_calls=[self._tool_call()],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=Usage(
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
            ),
        )
        request = ResponsesRequest(model="test-model", input="hi")
        result = openai_to_responses(
            response, model="test-model", request=request, created_at=0
        )
        envelope = json.loads(result.model_dump_json(exclude_none=True))
        emitted = [o for o in envelope["output"] if o["type"] == "function_call"][0]
        assert "namespace" not in emitted


# ---------------------------------------------------------------------------
# Tool-choice
# ---------------------------------------------------------------------------


class TestConvertToolChoice:
    def test_none(self):
        assert _convert_tool_choice(None) is None

    def test_strings_pass_through(self):
        assert _convert_tool_choice("auto") == "auto"
        assert _convert_tool_choice("none") == "none"
        assert _convert_tool_choice("required") == "required"

    def test_function_object_renested(self):
        result = _convert_tool_choice({"type": "function", "name": "do_thing"})
        assert result == {"type": "function", "function": {"name": "do_thing"}}

    def test_unknown_object_returns_none(self):
        assert _convert_tool_choice({"type": "wat"}) is None


# ---------------------------------------------------------------------------
# text.format → response_format
# ---------------------------------------------------------------------------


class TestConvertTextFormat:
    def test_none_input(self):
        assert _convert_text_format(None) is None

    def test_no_format_key(self):
        assert _convert_text_format({"verbosity": "medium"}) is None

    def test_text_type_returns_none(self):
        # We don't need response_format for plain text output.
        assert _convert_text_format({"format": {"type": "text"}}) is None

    def test_json_object(self):
        result = _convert_text_format({"format": {"type": "json_object"}})
        assert result is not None
        assert result.type == "json_object"

    def test_json_schema_plumbed_through(self):
        result = _convert_text_format(
            {
                "format": {
                    "type": "json_schema",
                    "name": "Movie",
                    "description": "A movie",
                    "schema": {
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                    },
                    "strict": True,
                }
            }
        )
        assert result is not None
        assert result.type == "json_schema"
        assert result.json_schema is not None
        assert result.json_schema.name == "Movie"
        assert result.json_schema.description == "A movie"
        assert result.json_schema.schema_["properties"] == {"title": {"type": "string"}}
        assert result.json_schema.strict is True

    def test_json_schema_missing_schema_returns_none(self):
        result = _convert_text_format(
            {"format": {"type": "json_schema", "name": "Bad"}}
        )
        assert result is None


# ---------------------------------------------------------------------------
# responses_to_openai — full request shape
# ---------------------------------------------------------------------------


_IMAGE_A = "data:image/png;base64,YQ=="
_IMAGE_B = "data:image/png;base64,Yg=="


def _tool_output(call_id, output):
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def _tool_history(*items):
    request = ResponsesRequest(model="gpt-5", input=list(items))
    return responses_to_openai(request).messages


def _parts(message):
    """Text and image URLs of a multimodal message, in order."""
    return [
        part.text if part.type == "text" else part.image_url.url
        for part in message.content
    ]


class TestResponsesToOpenai:
    def test_bare_string_input_becomes_user_message(self):
        req = ResponsesRequest(model="gpt-5", input="Hello world")
        chat = responses_to_openai(req)
        assert len(chat.messages) == 1
        assert chat.messages[0].role == "user"
        assert chat.messages[0].content == "Hello world"

    def test_instructions_prepended_as_system(self):
        req = ResponsesRequest(
            model="gpt-5",
            instructions="You are helpful.",
            input="Hi",
        )
        chat = responses_to_openai(req)
        assert chat.messages[0].role == "system"
        assert chat.messages[0].content == "You are helpful."
        assert chat.messages[1].role == "user"
        assert chat.messages[1].content == "Hi"

    def test_developer_role_maps_to_system(self):
        # Codex CLI 0.136.0 uses Responses-API "developer" role for the
        # system-priority instruction channel. Open-weight chat templates
        # (Qwen, Llama, Gemma) only know system/user/assistant/tool —
        # passing "developer" through verbatim raises
        # `jinja2.TemplateError: Unexpected message role.` mid-stream
        # and Codex sees "stream disconnected".
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="developer",
                    content="Always reply in JSON.",
                ),
            ],
        )
        chat = responses_to_openai(req)
        assert chat.messages[0].role == "system"
        assert chat.messages[0].content == "Always reply in JSON."

    def test_developer_role_can_be_preserved_for_native_encoder(self):
        req = ResponsesRequest(
            model="deepseek-v4-flash-0731",
            instructions="Stable base instructions.",
            input=[
                ResponsesInputItem(type="message", role="user", content="First"),
                ResponsesInputItem(
                    type="message",
                    role="developer",
                    content="Per-turn plugin instructions.",
                ),
            ],
        )
        chat = responses_to_openai(req, preserve_developer_role=True)
        assert [message.role for message in chat.messages] == [
            "system",
            "user",
            "developer",
        ]
        assert chat.messages[0].content == "Stable base instructions."
        assert chat.messages[2].content[0].text == "Per-turn plugin instructions."

    def test_developer_role_with_structured_content_does_not_raise(self):
        # Defensive: today every system message reaches the merge step
        # with a string content (`_message_item_to_chat` joins parts).
        # codex_review flagged that a mutated path could leave a list in
        # `Message.content` and `"\n\n".join([list, list])` would raise
        # `TypeError: sequence item 0: expected str instance, list found`.
        # The adapter must coerce defensively rather than crash.
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="developer",
                    content=[
                        ResponsesContentItem(type="input_text", text="part one"),
                        ResponsesContentItem(type="input_text", text="part two"),
                    ],
                ),
                ResponsesInputItem(type="message", role="user", content="hi"),
            ],
        )
        # Must not raise.
        chat = responses_to_openai(req)
        assert chat.messages[0].role == "system"
        assert "part one" in chat.messages[0].content
        assert "part two" in chat.messages[0].content

    def test_input_image_is_preserved_as_chat_multimodal_content(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content=[
                        ResponsesContentItem(type="input_text", text="Describe this"),
                        ResponsesContentItem(
                            type="input_image",
                            image_url="data:image/png;base64,abc",
                        ),
                    ],
                ),
            ],
        )
        chat = responses_to_openai(req)

        assert len(chat.messages) == 1
        content = chat.messages[0].content
        assert isinstance(content, list)
        assert content[0].type == "text"
        assert content[0].text == "Describe this"
        assert content[1].type == "image_url"
        assert content[1].image_url.url == "data:image/png;base64,abc"

    def test_input_image_preserves_image_url_options(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem.model_construct(
                    type="message",
                    role="user",
                    content=[
                        {
                            "type": "input_image",
                            "image_url": {
                                "url": "data:image/png;base64,abc",
                                "detail": "high",
                                "unexpected": "ignored",
                            },
                        },
                    ],
                )
            ],
        )

        chat = responses_to_openai(req)

        image_url = chat.messages[0].content[0].image_url
        assert image_url.url == "data:image/png;base64,abc"
        assert image_url.detail == "high"
        assert not hasattr(image_url, "unexpected")

    def test_malformed_responses_content_block_does_not_become_empty_prompt(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content=[ResponsesContentItem(type="input_image")],
                ),
            ],
        )

        with pytest.raises(ValueError, match="input_image.image_url"):
            responses_to_openai(req)

    def test_input_audio_content_block_rejected_on_responses_path(self):
        req = ResponsesRequest.model_construct(
            model="gpt-5",
            input=[
                ResponsesInputItem.model_construct(
                    type="message",
                    role="user",
                    content=[
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "AAAA", "format": "wav"},
                        }
                    ],
                )
            ],
        )

        with pytest.raises(ValueError, match="input_audio content blocks"):
            responses_to_openai(req)

    @pytest.mark.parametrize(
        ("content", "match"),
        [
            (None, "Responses message content is required"),
            ([], "Responses message content must not be empty"),
        ],
    )
    def test_empty_message_content_does_not_become_empty_prompt(self, content, match):
        req = ResponsesRequest.model_construct(
            model="gpt-5",
            input=[
                ResponsesInputItem.model_construct(
                    type="message",
                    role="user",
                    content=content,
                )
            ],
        )

        with pytest.raises(ValueError, match=match):
            responses_to_openai(req)

    def test_empty_string_message_content_is_preserved(self):
        req = ResponsesRequest.model_construct(
            model="gpt-5",
            input=[
                ResponsesInputItem.model_construct(
                    type="message",
                    role="user",
                    content="",
                )
            ],
        )

        chat = responses_to_openai(req)

        assert chat.messages[0].role == "user"
        assert chat.messages[0].content == ""

    @pytest.mark.parametrize(
        ("content_item", "match"),
        [
            (ResponsesContentItem(type="input_text"), "input_text.text is required"),
            (
                ResponsesContentItem(type="input_text", text=""),
                "input_text.text must be a non-empty string",
            ),
            (ResponsesContentItem(type="output_text"), "output_text.text is required"),
        ],
    )
    def test_malformed_text_content_block_does_not_become_empty_prompt(
        self, content_item, match
    ):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content=[content_item],
                ),
            ],
        )

        with pytest.raises(ValueError, match=match):
            responses_to_openai(req)

    def test_merge_system_messages_defends_list_content(self):
        # Directly exercise the defensive `_to_text(list)` path that the
        # public `responses_to_openai` flow cannot reach today (because
        # `_message_item_to_chat` joins parts to a string before merge).
        # Use `model_construct` to bypass pydantic validation and pass a
        # raw list / dict through — without `_to_text` this would crash
        # with `TypeError: sequence item 0: expected str instance, list
        # found` once a future code path leaves `Message.content` un-
        # coerced. raised in Codex review: cover the path directly.
        msgs = [
            Message.model_construct(
                role="system",
                content=[{"text": "alpha"}, {"text": "beta"}],
            ),
            Message.model_construct(
                role="system",
                content={"text": "gamma"},
            ),
            Message(role="user", content="hi"),
        ]
        merged = _merge_system_messages(msgs)
        assert sum(1 for m in merged if m.role == "system") == 1
        assert merged[0].role == "system"
        assert merged[0].content == "alpha\nbeta\n\ngamma"
        assert merged[1].role == "user"

    def test_merge_system_messages_drops_empty_system_after_user(self):
        # raised in Codex review regression: a `developer` item with
        # empty content reaches the merge step as `Message(role="system",
        # content="")`. Old logic branched on whether the merged text
        # was truthy and returned `messages` unchanged when it wasn't —
        # leaving the empty system message at index 1 to trip Qwen's
        # `System message must be at the beginning.` check.
        msgs = [
            Message(role="user", content="hi"),
            Message(role="system", content=""),
        ]
        merged = _merge_system_messages(msgs)
        # No system message survives — and the user message remains.
        assert all(m.role != "system" for m in merged)
        assert any(m.role == "user" and m.content == "hi" for m in merged)

    def test_merge_system_messages_drops_empty_system_only(self):
        # When the ONLY system messages are empty, drop them entirely
        # rather than emit `Message(role="system", content="")` — some
        # templates also reject that.
        msgs = [
            Message(role="system", content=""),
            Message(role="user", content="hi"),
        ]
        merged = _merge_system_messages(msgs)
        assert merged == [Message(role="user", content="hi")]

    def test_merge_system_messages_unknown_shape_does_not_raise(self):
        # `_to_text` returns "" for anything that isn't str / dict / list,
        # so a lone unknown-shape system message yields empty
        # `system_texts` and the message is dropped (same path as the
        # empty-content case — keeping it would leave a non-leading or
        # empty system message that some templates reject). Defends
        # against future content shapes (e.g. int, custom object)
        # without raising.
        msgs = [
            Message.model_construct(role="system", content=12345),
            Message(role="user", content="hi"),
        ]
        # Must not raise.
        merged = _merge_system_messages(msgs)
        assert all(m.role != "system" for m in merged)
        assert merged[0].role == "user"

    def test_multiple_systems_merge_to_single_at_index_0(self):
        # Codex sends BOTH `instructions` (which becomes system) AND a
        # mid-conversation `developer`-role item (which we map to system).
        # Qwen / Llama / Gemma templates require exactly ONE system message
        # at index 0 — otherwise the template raises
        # `System message must be at the beginning.` mid-stream and Codex
        # sees "stream disconnected".
        req = ResponsesRequest(
            model="gpt-5",
            instructions="You are the base agent.",
            input=[
                ResponsesInputItem(type="message", role="user", content="Hi"),
                ResponsesInputItem(
                    type="message", role="developer", content="Be terse."
                ),
            ],
        )
        chat = responses_to_openai(req)
        # Exactly one system message at index 0, preserving order.
        assert sum(1 for m in chat.messages if m.role == "system") == 1
        assert chat.messages[0].role == "system"
        assert chat.messages[0].content == ("You are the base agent.\n\nBe terse.")
        # All other messages preserved in order.
        assert chat.messages[1].role == "user"
        assert chat.messages[1].content[0].type == "text"
        assert chat.messages[1].content[0].text == "Hi"

    def test_message_input_item(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content=[ResponsesContentItem(type="input_text", text="Hello")],
                ),
            ],
        )
        chat = responses_to_openai(req)
        assert len(chat.messages) == 1
        assert chat.messages[0].role == "user"
        assert chat.messages[0].content[0].type == "text"
        assert chat.messages[0].content[0].text == "Hello"

    def test_message_input_item_string_content_uses_text_part_validation(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content="Hello",
                ),
            ],
        )
        chat = responses_to_openai(req)
        assert len(chat.messages) == 1
        assert chat.messages[0].role == "user"
        assert chat.messages[0].content[0].type == "text"
        assert chat.messages[0].content[0].text == "Hello"

    def test_message_input_joins_multiple_text_parts(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content=[
                        ResponsesContentItem(type="input_text", text="line one"),
                        ResponsesContentItem(type="input_text", text="line two"),
                    ],
                ),
            ],
        )
        chat = responses_to_openai(req)
        assert [part.text for part in chat.messages[0].content] == [
            "line one",
            "line two",
        ]

    def test_output_text_content_replays_assistant(self):
        # Codex echoes prior assistant turns as type=message role=assistant
        # with content=[{type:"output_text", text:"..."}].
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="assistant",
                    content=[
                        ResponsesContentItem(type="output_text", text="prior reply")
                    ],
                ),
            ],
        )
        chat = responses_to_openai(req)
        assert chat.messages[0].role == "assistant"
        assert chat.messages[0].content[0].type == "text"
        assert chat.messages[0].content[0].text == "prior reply"

    def test_function_call_input_item_becomes_assistant_with_tool_calls(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="function_call",
                    call_id="call_42",
                    name="run_query",
                    arguments='{"q":"weather"}',
                ),
            ],
        )
        chat = responses_to_openai(req)
        msg = chat.messages[0]
        assert msg.role == "assistant"
        assert msg.tool_calls is not None and len(msg.tool_calls) == 1
        tc = msg.tool_calls[0]
        assert tc["id"] == "call_42"
        assert tc["function"]["name"] == "run_query"
        assert tc["function"]["arguments"] == '{"q":"weather"}'

    def test_function_call_output_with_string_becomes_tool_message(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="function_call_output",
                    call_id="call_42",
                    output="sunny, 72F",
                ),
            ],
        )
        chat = responses_to_openai(req)
        msg = chat.messages[0]
        assert msg.role == "tool"
        assert msg.content == "sunny, 72F"
        assert msg.tool_call_id == "call_42"

    def test_function_call_output_with_dict_serialized_to_json(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="function_call_output",
                    call_id="call_99",
                    output={"city": "SF", "temp_f": 64},
                ),
            ],
        )
        chat = responses_to_openai(req)
        # Tool message content must be JSON when the original was structured.
        assert json.loads(chat.messages[0].content) == {"city": "SF", "temp_f": 64}

    @pytest.mark.parametrize(
        "output",
        [
            [],
            [1, 2],
            ["a", "b"],
            [{"type": "weather", "temp_f": 64}],
            # Not a content part: ``text`` is missing or not a string.
            [{"type": "input_text"}],
            [{"type": "input_text", "text": 5}],
            # A content part next to a plain JSON value.
            [{"type": "input_text", "text": "a"}, 1],
        ],
    )
    def test_function_call_output_with_plain_list_serialized_to_json(self, output):
        messages = _tool_history(_tool_output("call_1", output))
        assert [m.role for m in messages] == ["tool"]
        assert json.loads(messages[0].content) == output

    @pytest.mark.parametrize(
        ("texts", "expected"),
        [(["北京 ☀️"], "北京 ☀️"), (["a", "", "b"], "a\n\nb"), ([""], "")],
    )
    def test_function_call_output_text_parts_become_plain_text(self, texts, expected):
        output = [{"type": "input_text", "text": text} for text in texts]
        messages = _tool_history(_tool_output("call_1", output))
        assert [(m.role, m.content) for m in messages] == [("tool", expected)]

    def test_function_call_output_image_moves_to_labelled_user_message(self):
        messages = _tool_history(
            _tool_output(
                "call_1",
                [
                    {"type": "input_text", "text": "before"},
                    {"type": "input_image", "image_url": _IMAGE_A, "detail": "high"},
                    {"type": "input_text", "text": ""},
                    {"type": "input_text", "text": "after"},
                ],
            )
        )
        assert [m.role for m in messages] == ["tool", "user"]
        assert messages[0].tool_call_id == "call_1"
        assert messages[0].content == "before\n\nafter"
        assert _parts(messages[1]) == [
            "Images from function_call_output call_1:",
            "before",
            _IMAGE_A,
            "after",
        ]

    @pytest.mark.parametrize(
        "between",
        [
            [],
            [{"type": "reasoning", "encrypted_content": "opaque"}],
            [{"type": "message", "role": "developer", "content": "Be brief"}],
        ],
    )
    def test_parallel_tool_replies_stay_adjacent_when_they_return_images(self, between):
        messages = _tool_history(
            _tool_output("call_1", [{"type": "input_image", "image_url": _IMAGE_A}]),
            *between,
            _tool_output("call_2", "plain"),
            _tool_output("call_3", [{"type": "input_image", "image_url": _IMAGE_B}]),
            {"type": "message", "role": "assistant", "content": "Two images."},
            {"type": "message", "role": "user", "content": "Thanks"},
        )
        messages = [m for m in messages if m.role != "system"]
        assert [m.role for m in messages] == [
            "tool",
            "tool",
            "tool",
            "user",
            "assistant",
            "user",
        ]
        assert _parts(messages[3]) == [
            "Images from function_call_output call_1:",
            _IMAGE_A,
            "Images from function_call_output call_3:",
            _IMAGE_B,
        ]

    def test_images_from_separate_tool_turns_stay_in_their_own_turn(self):
        call = {"type": "function_call", "name": "view_image", "arguments": "{}"}
        messages = _tool_history(
            {**call, "call_id": "call_1"},
            _tool_output("call_1", [{"type": "input_image", "image_url": _IMAGE_A}]),
            {**call, "call_id": "call_2"},
            _tool_output("call_2", [{"type": "input_image", "image_url": _IMAGE_B}]),
        )
        assert [m.role for m in messages] == ["assistant", "tool", "user"] * 2
        assert _parts(messages[2])[1:] == [_IMAGE_A]
        assert _parts(messages[5])[1:] == [_IMAGE_B]

    def test_function_call_output_image_without_url_is_rejected(self):
        with pytest.raises(ValueError, match="input_image.image_url"):
            _tool_history(_tool_output("call_1", [{"type": "input_image"}]))

    def test_reasoning_items_dropped(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(
                    type="reasoning",
                    encrypted_content="opaque-blob-from-openai",
                ),
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content=[ResponsesContentItem(type="input_text", text="Hi")],
                ),
            ],
        )
        chat = responses_to_openai(req)
        assert len(chat.messages) == 1
        assert chat.messages[0].content[0].text == "Hi"

    def test_unknown_item_types_silently_dropped(self):
        req = ResponsesRequest(
            model="gpt-5",
            input=[
                ResponsesInputItem(type="local_shell_call"),
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content=[ResponsesContentItem(type="input_text", text="Hi")],
                ),
            ],
        )
        chat = responses_to_openai(req)
        assert len(chat.messages) == 1
        assert chat.messages[0].content[0].text == "Hi"

    def test_sampling_fields_forwarded(self):
        req = ResponsesRequest(
            model="gpt-5",
            input="x",
            temperature=0.42,
            top_p=0.93,
            max_output_tokens=128,
            parallel_tool_calls=False,
            stream=True,
        )
        chat = responses_to_openai(req)
        assert chat.temperature == 0.42
        assert chat.top_p == 0.93
        assert chat.max_tokens == 128
        assert chat.parallel_tool_calls is False
        assert chat.stream is True

    def test_temperature_omitted_passes_none(self):
        # The cascade in service/helpers needs to see None so it can
        # fall through to alias defaults — same contract as Anthropic.
        req = ResponsesRequest(model="gpt-5", input="x")
        chat = responses_to_openai(req)
        assert chat.temperature is None
        assert chat.top_p is None

    def test_tools_forwarded(self):
        req = ResponsesRequest(
            model="gpt-5",
            input="x",
            tools=[
                {
                    "type": "function",
                    "name": "search",
                    "description": "Search",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        )
        chat = responses_to_openai(req)
        assert chat.tools is not None and len(chat.tools) == 1
        assert chat.tools[0].function["name"] == "search"

    def test_text_format_to_response_format(self):
        req = ResponsesRequest(
            model="gpt-5",
            input="x",
            text={
                "format": {
                    "type": "json_schema",
                    "name": "P",
                    "schema": {"type": "object"},
                }
            },
        )
        chat = responses_to_openai(req)
        assert chat.response_format is not None
        assert chat.response_format.type == "json_schema"

    # ------------------------------------------------------------------
    # R14 task #293 — chat-style response_format migration shim
    # ------------------------------------------------------------------

    def test_chat_style_response_format_json_schema_strict_plumbed(self):
        """Chat-style ``response_format`` with strict json_schema is
        forwarded onto the materialized ``ChatCompletionRequest`` so the
        engine's guided-decoding gate fires identically to
        /v1/chat/completions. Pre-fix, ResponsesRequest silently dropped
        the field and the engine ran unconstrained.
        """
        req = ResponsesRequest(
            model="gpt-5",
            input="give me a movie",
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "Movie",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                        "required": ["title"],
                    },
                },
            },
        )
        chat = responses_to_openai(req)
        assert chat.response_format is not None
        assert chat.response_format.type == "json_schema"
        assert chat.response_format.json_schema is not None
        assert chat.response_format.json_schema.name == "Movie"
        assert chat.response_format.json_schema.strict is True
        assert chat.response_format.json_schema.schema_ == {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        }

    def test_chat_style_response_format_json_object_plumbed(self):
        """``response_format={"type":"json_object"}`` (JSON mode, no
        schema) is also forwarded — same migration shim coverage."""
        req = ResponsesRequest(
            model="gpt-5",
            input="x",
            response_format={"type": "json_object"},
        )
        chat = responses_to_openai(req)
        assert chat.response_format is not None
        assert chat.response_format.type == "json_object"

    def test_chat_style_response_format_text_type_is_inert(self):
        """``type=text`` is the no-structure default and should not
        block the engine from sampling normally — it forwards as-is
        and the route's strict gate (is_strict_json_schema) returns
        False, so the unconstrained path runs."""
        req = ResponsesRequest(
            model="gpt-5",
            input="x",
            response_format={"type": "text"},
        )
        chat = responses_to_openai(req)
        # The field is forwarded but ``type=text`` is functionally a
        # no-op — is_strict_json_schema returns False, the route's
        # strict gate skips, and the engine runs unconstrained.
        assert chat.response_format is not None
        assert chat.response_format.type == "text"

    def test_text_format_wins_over_response_format(self):
        """When BOTH ``text.format`` and chat-style ``response_format``
        are set, the canonical Responses-spec ``text.format`` wins.
        This mirrors OpenAI cloud behaviour — clients that mix both
        shapes get the spec-canonical answer."""
        req = ResponsesRequest(
            model="gpt-5",
            input="x",
            text={
                "format": {
                    "type": "json_schema",
                    "name": "FromText",
                    "schema": {"type": "object"},
                }
            },
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "FromResponseFormat",
                    "strict": True,
                    "schema": {"type": "object"},
                },
            },
        )
        chat = responses_to_openai(req)
        assert chat.response_format is not None
        assert chat.response_format.json_schema is not None
        assert chat.response_format.json_schema.name == "FromText"

    def test_response_format_absent_keeps_engine_unconstrained(self):
        """Sanity: no response_format and no text.format → the
        materialized ChatCompletionRequest carries None and the engine
        samples freely. Pinning this in case the shim's None-fallback
        ever flips."""
        req = ResponsesRequest(model="gpt-5", input="x")
        chat = responses_to_openai(req)
        assert chat.response_format is None

    def test_chat_style_response_format_strict_must_be_bool(self):
        """The shared ``_validate_response_format_raw`` rejects
        ``strict:"true"`` (string) on this surface too — parity with
        chat / completions / messages. Pre-fix the field was undeclared
        so the validator never ran and the string truthy-but-not-bool
        silently passed."""
        with pytest.raises(Exception) as exc_info:
            ResponsesRequest(
                model="gpt-5",
                input="x",
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "X",
                        "strict": "true",  # string, not bool
                        "schema": {"type": "object"},
                    },
                },
            )
        assert "strict" in str(exc_info.value).lower()

    def test_chat_style_response_format_empty_schema_rejected(self):
        """Empty ``json_schema.schema={}`` is rejected at parse time
        on this surface (same gate as chat / completions / messages).
        Closes the F-103 silent-200 hazard for the Responses surface."""
        with pytest.raises(Exception) as exc_info:
            ResponsesRequest(
                model="gpt-5",
                input="x",
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "X",
                        "strict": True,
                        "schema": {},
                    },
                },
            )
        assert "schema" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# openai_to_responses — full response shape
# ---------------------------------------------------------------------------


def _chat_response(
    *,
    text: str | None = "",
    tool_calls: list[ToolCall] | None = None,
    reasoning_content: str | None = None,
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    cached: int = 0,
) -> ChatCompletionResponse:
    usage = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    if cached:
        usage.prompt_tokens_details = PromptTokensDetails(cached_tokens=cached)
    return ChatCompletionResponse(
        model="test-model",
        choices=[
            ChatCompletionChoice(
                message=AssistantMessage(
                    content=text,
                    tool_calls=tool_calls,
                    reasoning_content=reasoning_content,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def _bare_request() -> ResponsesRequest:
    return ResponsesRequest(model="gpt-5", input="x")


class TestOpenaiToResponses:
    def test_text_only_output(self):
        chat_resp = _chat_response(text="Hello!")
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert len(resp.output) == 1
        item = resp.output[0]
        assert item.type == "message"
        assert item.role == "assistant"
        assert item.content is not None and len(item.content) == 1
        assert item.content[0].type == "output_text"
        assert item.content[0].text == "Hello!"
        assert resp.status == "completed"

    def test_empty_text_omits_message_item(self):
        # A pure-tool-call turn should NOT emit a phantom empty message
        # item — that's what the public Responses API does.
        chat_resp = _chat_response(
            text=None,
            tool_calls=[
                ToolCall(
                    id="call_x",
                    function=FunctionCall(name="run", arguments='{"a":1}'),
                )
            ],
            finish_reason="tool_calls",
        )
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert len(resp.output) == 1
        assert resp.output[0].type == "function_call"

    def test_empty_stop_emits_empty_message_item(self):
        """D-MISSING-CONTENT-KEY (r12-7): an empty completion +
        ``finish_reason="stop"`` (granite4-h-micro repro: "Reply with
        only the letter A." + ``max_tokens=3``, model emits nothing
        visible) MUST still surface a well-formed ``message`` item with
        ``content: [{type:"output_text", text:""}]`` so /v1/responses
        callers walking ``output[i].content[0].text`` keep their happy
        path. Pre-fix the ``output`` array was empty and clients
        crashed with IndexError / KeyError."""
        chat_resp = _chat_response(text=None, finish_reason="stop")
        resp = openai_to_responses(
            chat_resp,
            model="granite4-h-micro-4bit",
            request=_bare_request(),
            created_at=0,
        )
        assert len(resp.output) == 1, (
            "D-MISSING-CONTENT-KEY: empty stop must surface an assistant "
            "message item, not an empty output array."
        )
        item = resp.output[0]
        assert item.type == "message"
        assert item.role == "assistant"
        assert item.content is not None and len(item.content) == 1
        assert item.content[0].type == "output_text"
        assert item.content[0].text == ""

    def test_reasoning_only_does_not_emit_empty_message_item(self):
        """D-MISSING-CONTENT-KEY (r12-7): a reasoning-only turn (closed
        thought block, no answer text) keeps the OpenAI-spec shape —
        only the ``reasoning`` item is emitted; no empty message item
        is synthesized. The reasoning item itself represents the
        assistant's structured signal for this turn."""
        chat_resp = _chat_response(
            text=None,
            reasoning_content="Let me think... 17 * 23 =",
            finish_reason="stop",
        )
        resp = openai_to_responses(
            chat_resp, model="reasoning-model", request=_bare_request(), created_at=0
        )
        types = [item.type for item in resp.output]
        # Only reasoning, no synthesized empty message item.
        assert types == ["reasoning"], (
            "D-MISSING-CONTENT-KEY: reasoning-only turn must NOT "
            f"synthesize an empty message item; got output types {types!r}."
        )

    def test_text_then_tool_call_ordering(self):
        chat_resp = _chat_response(
            text="Looking that up...",
            tool_calls=[
                ToolCall(
                    id="call_a",
                    function=FunctionCall(name="search", arguments='{"q":"x"}'),
                )
            ],
            finish_reason="tool_calls",
        )
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert len(resp.output) == 2
        # message must come before any function_call — Codex CLI
        # depends on this ordering when re-rendering turns.
        assert resp.output[0].type == "message"
        assert resp.output[1].type == "function_call"
        assert resp.output[1].name == "search"
        assert resp.output[1].arguments == '{"q":"x"}'
        assert resp.output[1].call_id == "call_a"

    def test_length_finish_reason_marks_incomplete(self):
        chat_resp = _chat_response(text="cut off here", finish_reason="length")
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert resp.status == "incomplete"

    def test_usage_block_populated(self):
        chat_resp = _chat_response(
            text="hi", prompt_tokens=100, completion_tokens=50, cached=30
        )
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert resp.usage.input_tokens == 100
        assert resp.usage.output_tokens == 50
        assert resp.usage.total_tokens == 150
        assert resp.usage.input_tokens_details == {
            "cached_tokens": 30,
            "cache_write_tokens": 0,
        }

    def test_usage_block_populated_without_cache(self):
        chat_resp = _chat_response(
            text="hi", prompt_tokens=100, completion_tokens=50, cached=0
        )
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert resp.usage.input_tokens_details == {
            "cached_tokens": 0,
            "cache_write_tokens": 0,
        }
        assert resp.usage.output_tokens_details == {"reasoning_tokens": 0}

    def test_cached_tokens_clamped_to_prompt(self):
        # Defensive against an over-reported cache count — same clamp
        # the Anthropic adapter does.
        chat_resp = _chat_response(
            text="hi", prompt_tokens=10, completion_tokens=5, cached=999
        )
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert resp.usage.input_tokens_details == {
            "cached_tokens": 10,
            "cache_write_tokens": 0,
        }

    def test_request_metadata_echoed(self):
        req = ResponsesRequest(
            model="gpt-5",
            input="x",
            metadata={"trace_id": "abc"},
            instructions="be brief",
        )
        resp = openai_to_responses(
            _chat_response(text="hi"), model="m", request=req, created_at=42
        )
        assert resp.created_at == 42
        assert resp.metadata == {"trace_id": "abc"}
        assert resp.instructions == "be brief"


class TestReasoningStatusUnderLengthStop:
    """Adapter-boundary pins for the reasoning item status on a length
    stop: empty content keeps reasoning ``incomplete`` (#5295), while real
    content or a tool call after the reasoning marks it ``completed``.
    """

    def _chat_response_with_reasoning(
        self,
        *,
        text: str | None,
        reasoning_text: str,
        finish_reason: str,
        tool_calls: list[ToolCall] | None = None,
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            model="test-model",
            choices=[
                ChatCompletionChoice(
                    message=AssistantMessage(
                        content=text,
                        reasoning_content=reasoning_text,
                        tool_calls=tool_calls,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    def test_empty_content_keeps_reasoning_incomplete_on_length(self):
        chat_resp = self._chat_response_with_reasoning(
            text=None,
            reasoning_text="Hmm, let me think about this carefully...",
            finish_reason="length",
        )
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert [item.type for item in resp.output] == ["reasoning"]
        assert resp.output[0].status == "incomplete"
        assert resp.status == "incomplete"

    def test_real_downstream_content_still_marks_reasoning_completed(self):
        chat_resp = self._chat_response_with_reasoning(
            text="Here is the actual answer to your question.",
            reasoning_text="Hmm, let me think about this carefully...",
            finish_reason="length",
        )
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert len(resp.output) >= 1
        assert resp.output[0].type == "reasoning"
        assert resp.output[0].status == "completed", (
            "Real model content IS downstream output — "
            "reasoning has closed and the cutoff scope shrinks to the "
            "message body, so reasoning_item_status must be 'completed'."
        )

    def test_tool_call_after_thinking_still_marks_reasoning_completed(self):
        chat_resp = self._chat_response_with_reasoning(
            text=None,
            reasoning_text="Hmm, I should call the search tool.",
            finish_reason="length",
            tool_calls=[
                ToolCall(
                    id="call_sentinel_regression",
                    function=FunctionCall(name="search", arguments='{"q":"x"}'),
                )
            ],
        )
        resp = openai_to_responses(
            chat_resp, model="test-model", request=_bare_request(), created_at=0
        )
        assert len(resp.output) >= 1
        assert resp.output[0].type == "reasoning"
        assert resp.output[0].status == "completed", (
            "Closed-</think> + tool_call shape: reasoning IS complete, "
            "only tool args were truncated."
        )


# ---------------------------------------------------------------------------
# Round-trip — request → chat → response keeps Codex's invariants
# ---------------------------------------------------------------------------


class TestRoundTrip:
    def test_full_codex_turn_roundtrip(self):
        """A realistic Codex CLI turn: system instructions + replayed
        user turn + replayed function_call + replayed function_call_output,
        followed by a new user message. The adapter must produce 5 chat
        messages in the right order with the right tool_call_id wiring."""
        req = ResponsesRequest(
            model="gpt-5-codex",
            instructions="You are Codex.",
            input=[
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content=[ResponsesContentItem(type="input_text", text="ls -la")],
                ),
                ResponsesInputItem(
                    type="function_call",
                    call_id="call_1",
                    name="run_shell",
                    arguments='{"cmd":"ls -la"}',
                ),
                ResponsesInputItem(
                    type="function_call_output",
                    call_id="call_1",
                    output="total 8\\ndrwxr-xr-x ...",
                ),
                ResponsesInputItem(
                    type="message",
                    role="user",
                    content=[
                        ResponsesContentItem(
                            type="input_text", text="now show the README"
                        )
                    ],
                ),
            ],
            tools=[
                {
                    "type": "function",
                    "name": "run_shell",
                    "description": "Run a shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                }
            ],
            stream=True,
        )
        chat = responses_to_openai(req)
        # 1 system + 1 user + 1 assistant (with tool_calls) + 1 tool + 1 user
        assert [m.role for m in chat.messages] == [
            "system",
            "user",
            "assistant",
            "tool",
            "user",
        ]
        # Tool wiring: tool message must reference call_1.
        assert chat.messages[3].tool_call_id == "call_1"
        # Assistant tool_call must carry call_1 + the original args string.
        tc = chat.messages[2].tool_calls[0]
        assert tc["id"] == "call_1"
        assert tc["function"]["arguments"] == '{"cmd":"ls -la"}'
        # Tool was forwarded.
        assert chat.tools is not None
        assert chat.tools[0].function["name"] == "run_shell"
