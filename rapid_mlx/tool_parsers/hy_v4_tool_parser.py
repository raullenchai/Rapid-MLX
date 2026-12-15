# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4 structural tool extraction and schema-directed argument decoding.

The wire format has no escape for a literal closing marker inside an argument
value. A literal ``</arg_value>`` (or its checkpoint-suffixed form) terminates
the value in both streaming and non-streaming extraction, even inside JSON quotes.
"""

from __future__ import annotations

import ast
import copy
import json
import logging
import uuid
from collections.abc import Sequence
from typing import Any, TypedDict
from urllib.parse import unquote

import regex as re

from .abstract_tool_parser import (
    ExtractedToolCallInformation,
    ToolParser,
    ToolParserManager,
)

logger = logging.getLogger(__name__)


def partial_tag_overlap(text: str, tag: str) -> int:
    return next(
        (
            n
            for n in range(min(len(text), len(tag) - 1), 0, -1)
            if text.endswith(tag[:n])
        ),
        0,
    )


class ToolSchema(TypedDict):
    """A tool as seen by this parser (built by the wrapper from `request.tools`)."""

    name: str
    parameters: dict[str, Any] | None  # JSON Schema, or None


class ToolCallDict(TypedDict):
    """One extracted tool call. `arguments` is a JSON-encoded string."""

    name: str
    arguments: str


class ExtractResult(TypedDict):
    """Return of `extract_tool_calls` (non-streaming)."""

    tools_called: bool
    content: str | None
    tool_calls: list[ToolCallDict]


class StreamToolCall(TypedDict):
    """One streaming tool-call delta.

    `new` is True only on the chunk that first emits this tool's name -- the
    wrapper mints an id + sets type on that chunk only. `arguments` is the
    incremental JSON diff (or None).
    """

    index: int
    new: bool
    name: str | None
    arguments: str | None


class StreamDelta(TypedDict):
    """Return of `extract_tool_calls_streaming`.

    A single engine delta can carry content plus every tool call that was
    drained from the buffer (batched decode), so `tool_calls` is not limited
    to one entry.
    """

    content: str | None
    tool_calls: list[StreamToolCall]


# NOTE: mirrored in ``serving.reasoning.hy_v4_reasoning_parser`` (same pattern as
# ``gemma4_utils``) so neither package depends on the other.
def detect_token_suffix(tokenizer: Any) -> str:
    """Detect the per-checkpoint suffix used by Hunyuan structural tokens.

    Args:
        tokenizer: Tokenizer of the served checkpoint.

    Returns:
        The suffix including its leading colon (e.g. `":6124c78e"`), or `""`
        when the checkpoint uses unsuffixed tokens.

    Raises:
        RuntimeError: The tokenizer declares the structural tokens through
            `model_specific_special_tokens`, which transformers 5 no longer
            round-trips, or has incomplete/inconsistent structural suffixes.

    """
    init_kwargs = getattr(tokenizer, "init_kwargs", None) or {}
    think_begin_as_special = init_kwargs.get("model_specific_special_tokens", {}).get(
        "think_begin_token", ""
    )
    if think_begin_as_special:
        raise RuntimeError(
            "This checkpoint declares HYV4 structural tokens (think_begin_token"
            "/toolcalls_begin_token/argkey_begin_token) in "
            "tokenizer_config.json, which transformers 5 no longer supports. "
            "Remove those fields and keep the tokens in the tokenizer's own "
            "token definitions so the suffix can be read from the vocab."
        )

    structural_token_re = re.compile(
        r"<(/?(?:think|tool_calls|tool_call|arg_key|arg_value))(:[^\s>]+)?>"
    )
    suffixes = set()
    names = set()
    for token in tokenizer.get_vocab():
        match = structural_token_re.fullmatch(token)
        if match:
            names.add(match.group(1))
            suffixes.add(match.group(2) or "")
    required = {
        close + name
        for name in ("think", "tool_calls", "tool_call", "arg_key", "arg_value")
        for close in ("", "/")
    }
    if len(suffixes) > 1 or (names and names != required):
        raise RuntimeError("HYV4 structural tokens must share exactly one suffix")
    return next(iter(suffixes), "")


# =============================================================================
# Argument-value parsing utilities (stateless, pure functions)
#
# These map the model's raw ``<arg_value>`` text to typed Python values using
# the tool's JSON Schema. They do not touch any parser state, so they live at
# module level instead of tangling up HYV4ToolExtractor.
# =============================================================================

_TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "text": "string",
    "varchar": "string",
    "char": "string",
    "enum": "string",
    "bool": "boolean",
    "binary": "boolean",
    "int": "integer",
    "float": "number",
    "double": "number",
    "list": "array",
    "dict": "object",
    "map": "object",
}

# Prefix-based wildcard matching for non-standard type names.
# Following the same approach as qwen3coder_tool_parser._convert_param_value
# which uses param_type.startswith("int"), startswith("uint"), etc.
_INTEGER_PREFIXES: tuple[str, ...] = ("int", "uint", "long", "short", "unsigned")
_NUMBER_PREFIXES: tuple[str, ...] = ("num", "float")
_SCHEMA_TYPE_KEYS: tuple[str, ...] = ("type", "anyOf", "oneOf")
_MAX_REF_HOPS = 3
_MAX_ANCHOR_DEPTH = 8


def _normalize_type(raw_type: str) -> str:
    """Map non-standard type aliases to JSON Schema standard names.

    First performs exact lookup in _TYPE_ALIASES. On miss, falls back to
    prefix-based matching using startswith()
      - int*/uint*/long*/short*/unsigned* → "integer"
      - num*/float* → "number"
    """
    lower = raw_type.lower()
    exact = _TYPE_ALIASES.get(lower)
    if exact is not None:
        return exact
    if any(lower.startswith(p) for p in _INTEGER_PREFIXES):
        return "integer"
    if any(lower.startswith(p) for p in _NUMBER_PREFIXES):
        return "number"
    return lower


def _is_ref_type(schema: Any) -> bool:
    """Return whether a schema expresses its type only through `$ref`."""
    return (
        isinstance(schema, dict)
        and isinstance(schema.get("$ref"), str)
        and not any(schema.get(key) for key in _SCHEMA_TYPE_KEYS)
    )


def _resolve_json_pointer(root_schema: Any, pointer: str) -> Any:
    """Resolve a local JSON Pointer against the parameter schema."""
    if pointer == "":
        return root_schema
    if not pointer.startswith("/"):
        return None

    target = root_schema
    for raw_token in pointer[1:].split("/"):
        token = unquote(raw_token).replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict):
            if token not in target:
                return None
            target = target[token]
        elif isinstance(target, list):
            if not token.isdigit() or int(token) >= len(target):
                return None
            target = target[int(token)]
        else:
            return None
    return target


def _find_schema_anchor(
    root_schema: Any,
    anchor: str,
) -> dict[str, Any] | None:
    """Find a local JSON Schema anchor with bounded traversal."""
    stack: list[tuple[Any, int]] = [(root_schema, 0)]
    visited: set[int] = set()
    while stack:
        node, depth = stack.pop()
        if depth > _MAX_ANCHOR_DEPTH or id(node) in visited:
            continue
        visited.add(id(node))
        if isinstance(node, dict):
            if node.get("$anchor") == anchor:
                return node
            children = list(node.values())
        elif isinstance(node, list):
            children = node
        else:
            continue
        stack.extend((child, depth + 1) for child in children)
    return None


def _resolve_local_schema_ref(
    root_schema: dict[str, Any],
    ref: str,
) -> dict[str, Any] | None:
    """Resolve a same-document pointer, root reference, or anchor."""
    base, separator, fragment = ref.partition("#")
    # Never fetch external schema documents from the parsing path.
    if not separator or base:
        return None
    if fragment == "" or fragment.startswith("/"):
        target = _resolve_json_pointer(root_schema, fragment)
    else:
        target = _find_schema_anchor(root_schema, unquote(fragment))
    return target if isinstance(target, dict) else None


def _resolve_ref_type(
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    seen_refs: frozenset[str] = frozenset(),
    ref_hops: int = 0,
) -> dict[str, Any]:
    """Resolve a reference to type information, without mutating the schema."""
    ref = schema.get("$ref")
    if not isinstance(ref, str):
        return {}
    if ref in seen_refs:
        logger.warning("Cyclic JSON Schema $ref '%s'; treating it as untyped.", ref)
        return {}
    if ref_hops >= _MAX_REF_HOPS:
        logger.warning(
            "JSON Schema $ref chain exceeded %d hops at '%s'; treating it as untyped.",
            _MAX_REF_HOPS,
            ref,
        )
        return {}

    target = _resolve_local_schema_ref(root_schema, ref)
    if target is None:
        logger.warning(
            "Could not resolve local JSON Schema $ref '%s'; treating it as untyped.",
            ref,
        )
        return {}

    type_schema = {
        key: copy.deepcopy(target[key]) for key in _SCHEMA_TYPE_KEYS if target.get(key)
    }
    if type_schema:
        return (
            _resolve_union_ref_types(
                type_schema, root_schema, seen_refs | {ref}, ref_hops + 1
            )
            or type_schema
        )
    if _is_ref_type(target):
        return _resolve_ref_type(target, root_schema, seen_refs | {ref}, ref_hops + 1)
    return {}


def _resolve_union_ref_types(
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    seen_refs: frozenset[str] = frozenset(),
    ref_hops: int = 0,
) -> dict[str, Any] | None:
    """Resolve reference-only branches of `anyOf` and `oneOf`."""
    resolved_schema: dict[str, Any] | None = None
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if not isinstance(branches, list):
            continue
        if not any(_is_ref_type(branch) for branch in branches):
            continue
        if resolved_schema is None:
            resolved_schema = copy.deepcopy(schema)
        for index, branch in enumerate(resolved_schema[union_key]):
            if not _is_ref_type(branch):
                continue
            resolved_branch = _resolve_ref_type(
                branch, root_schema, seen_refs, ref_hops
            )
            if resolved_branch:
                resolved_schema[union_key][index] = resolved_branch
    return resolved_schema


def _get_arg_schema(
    function_name: str,
    arg_key: str,
    tools: list[ToolSchema] | None,
) -> dict[str, Any]:
    """Look up an argument and resolve its local schema type references."""
    if tools is None:
        return {}
    for tool in tools:
        if tool.get("name") != function_name:
            continue
        parameters = tool.get("parameters")
        if not isinstance(parameters, dict):
            return {}
        properties = parameters.get("properties")
        if not isinstance(properties, dict):
            return {}
        arg_schema = properties.get(arg_key, {})
        if not isinstance(arg_schema, dict):
            return {}
        try:
            if _is_ref_type(arg_schema):
                return _resolve_ref_type(arg_schema, parameters) or arg_schema
            return _resolve_union_ref_types(arg_schema, parameters) or arg_schema
        except Exception as exc:
            logger.warning(
                "Failed to resolve the schema type for argument '%s' (%s: %s); "
                "treating it as untyped.",
                arg_key,
                type(exc).__name__,
                exc,
            )
            return {}
    logger.warning("No tool named '%s'.", function_name)
    return {}


def _get_schema_options(arg_schema: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize any property schema into a list of sub-schemas.
    - has type (single type) → return [arg_schema]
    - anyOf / oneOf → recursively expand union branches
    - fallback → [{"type": "string"}]

    Note: single `type` has the highest priority. Boolean schemas (`true`/
    `false`) and other non-object branches carry no type and fall back too.
    """
    if not isinstance(arg_schema, dict):
        return [{"type": "string"}]
    if "type" in arg_schema:
        type_val = arg_schema["type"]
        # JSON Schema allows "type" to be an array to represent union types,
        # e.g. "type": ["string", "object"].
        # Expand it into an anyOf-equivalent format:
        #   [{"type": "string"}, {"type": "object"}]
        # so that _get_types / _parse_value can handle it uniformly later.
        if isinstance(type_val, list):
            return [{"type": t} for t in type_val]
        return [arg_schema]
    for union_key in ("anyOf", "oneOf"):
        if union_key in arg_schema and isinstance(arg_schema[union_key], list):
            # A resolved reference may itself expose a union or type array.
            return [
                option
                for branch in arg_schema[union_key]
                for option in _get_schema_options(branch)
            ]

    return [{"type": "string"}]


def _get_types(arg_schema: dict[str, Any]) -> set[str]:
    """Extract normalized, non-null type set from a property schema."""
    schemas = _get_schema_options(arg_schema)
    return {_normalize_type(s.get("type", "string")) for s in schemas} - {"null"}


def _allows_null(arg_schema: dict[str, Any]) -> bool:
    """Return whether the property schema admits a null value."""
    return any(
        _normalize_type(schema.get("type", "string")) == "null"
        for schema in _get_schema_options(arg_schema)
    )


def _is_only_string_type(
    function_name: str,
    arg_key: str,
    tools: list[ToolSchema] | None,
) -> bool:
    """Stream partial values only for non-nullable pure strings.

    A quoted prefix cannot grow into an unquoted null, array, or object.
    """
    arg_schema = _get_arg_schema(function_name, arg_key, tools)
    return _get_types(arg_schema) == {"string"} and not _allows_null(arg_schema)


def _try_parse_bool(value: str) -> bool | None:
    """Try to parse a string as bool; return None on failure."""
    lower = value.lower()
    if lower == "true":
        return True
    elif lower == "false":
        return False
    return None


def _try_parse_int(value: str) -> int | None:
    """Try to parse a string as int; return None on failure."""
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _try_parse_wildcard_number(value: str) -> int | float | None:
    """Try to parse a string as a number (int or float).

    Decision rule: if the string contains '.' or 'e'/'E' (scientific notation),
    parse as float; otherwise parse as int.

    Examples: "5" → 5, "5.0" → 5.0, "1e3" → 1000.0, "-3" → -3.
    Return None on failure.
    """
    try:
        if "." in value or "e" in value or "E" in value:
            return float(value)
        return int(value)
    except (ValueError, TypeError):
        return None


def _deserialize(value: str) -> Any:
    """Deserialize a string value using json.loads then ast.literal_eval."""

    def is_json_value(parsed):
        if isinstance(parsed, dict):
            return all(
                isinstance(key, str) and is_json_value(item)
                for key, item in parsed.items()
            )
        if isinstance(parsed, list):
            return all(is_json_value(item) for item in parsed)
        return parsed is None or isinstance(parsed, (str, int, float, bool))

    try:
        return json.loads(value)
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(value)
        if is_json_value(parsed):
            json.dumps(parsed, allow_nan=False)
            return parsed
    except Exception:
        pass
    return value


def _parse_value(
    value: str,
    function_name: str,
    arg_key: str,
    tools: list[ToolSchema] | None,
) -> Any:
    """Unified argument value parser with anyOf/oneOf support.

    Fallthrough chain:
        null → bool → int → number(wildcard_number)
        → json.loads for array/object → string → _deserialize

    Malformed object/array values fall back to literal decoding or raw text;
    schema validation is left to the tool consumer.
    """
    arg_schema = _get_arg_schema(function_name, arg_key, tools)
    types = _get_types(arg_schema)
    if value == "null" and _allows_null(arg_schema):
        return None

    # 1. Try bool
    if "boolean" in types:
        result_bool = _try_parse_bool(value)
        if result_bool is not None:
            return result_bool

    # 2. Try int
    if "integer" in types:
        result_int = _try_parse_int(value)
        if result_int is not None:
            return result_int

    # 3. Try number (wildcard_number: int if no '.'/e/E, float otherwise)
    if "number" in types:
        result_number = _try_parse_wildcard_number(value)
        if result_number is not None:
            return result_number

    # 4. Try json.loads (covers array/object and other unlisted types)
    if types - {"string", "boolean", "integer", "number"}:
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            pass

    # 5. String fallback
    if "string" in types:
        return value

    # 6. Final fallback
    return _deserialize(value)


# =============================================================================
# Stateful tool-call parser
# =============================================================================


class HYV4ToolExtractor:
    """Pure tool-call parsing logic for HYV4. Returns plain dicts; no serving types.

    Holds only parser state: the structural token strings/ids, the compiled
    regexes, and the streaming incremental state. Stateless argument parsing is
    delegated to the module-level utilities above.

    Streaming has two entry paths sharing one incremental argument parser,
    selected by the `guided` flag of `extract_tool_calls_streaming`:
    normal / auto tool choice detects markers on atomic token ids so ordinary
    `<` in content is never withheld, while structural-tag guided decoding
    detects them on the string level because the grammar may split a marker
    across sub-word tokens.
    """

    def __init__(self, vocab: dict[str, int], token_suffix: str, strict: bool):
        self._strict = strict
        self._guided_content_len = 0
        self._bare_tool_call = False

        # Kept so the wrapper can build a matching structural tag for
        # constrained decoding without re-scanning the tokenizer vocab.
        self.token_suffix: str = token_suffix

        # Running state read by the serving serving layer (mirrored by the wrapper).
        self.prev_tool_call_arr: list[dict] = []
        self.current_tool_id: int = -1
        self.streamed_args_for_tool: list[str] = []

        # Streaming state: send tool name first, then return arguments at once
        self._streaming_tool_name: str | None = None  # tool name being streamed

        # State fields for incremental argument streaming
        self._completed_args: dict = {}  # closed {key: parsed_value}
        # Keep duplicate occurrences so streamed JSON prefixes remain stable.
        self._completed_arg_pairs: list[tuple[str, Any]] = []
        self._current_arg_key: str | None = None  # key being collected
        self._current_arg_is_string: bool = False  # is current arg pure string?
        self._streamed_json_len: int = 0  # bytes of JSON already sent

        self.tool_calls_start_token: str = f"<tool_calls{token_suffix}>"
        self.tool_calls_end_token: str = f"</tool_calls{token_suffix}>"

        self.tool_call_start_token: str = f"<tool_call{token_suffix}>"
        self.tool_call_end_token: str = f"</tool_call{token_suffix}>"

        self.arg_key_start_token: str = f"<arg_key{token_suffix}>"
        self.arg_key_end_token: str = f"</arg_key{token_suffix}>"

        self.arg_value_start_token: str = f"<arg_value{token_suffix}>"
        self.arg_value_end_token: str = f"</arg_value{token_suffix}>"

        logger.debug(
            "HYV4ToolExtractor structural tokens: %s ... %s, suffix=%r, strict=%s",
            self.tool_calls_start_token,
            self.tool_calls_end_token,
            token_suffix,
            strict,
        )

        # The suffix comes from the tokenizer vocab, so it must not be treated
        # as a pattern.
        self.tool_call_regex = re.compile(
            rf"{re.escape(self.tool_call_start_token)}(.*?)"
            rf"{re.escape(self.tool_call_end_token)}",
            re.DOTALL,
        )

        self.func_args_regex = re.compile(
            rf"{re.escape(self.arg_key_start_token)}(.*?)"
            rf"{re.escape(self.arg_key_end_token)}"
            rf"{re.escape(self.arg_value_start_token)}(.*?)"
            rf"{re.escape(self.arg_value_end_token)}",
            re.DOTALL,
        )

        self.tool_calls_start_token_id = vocab.get(self.tool_calls_start_token)
        self.tool_calls_end_token_id = vocab.get(self.tool_calls_end_token)

        self.tool_call_start_token_id = vocab.get(self.tool_call_start_token)
        self.tool_call_end_token_id = vocab.get(self.tool_call_end_token)
        self._buffer = ""

        if (
            self.tool_calls_start_token_id is None
            or self.tool_calls_end_token_id is None
        ):
            raise RuntimeError(
                "HYV4 tool extractor could not locate tool call "
                "start/end tokens in the tokenizer!"
            )

    def _extract_tool_calls(
        self,
        model_output: str,
        tools: list[ToolSchema] | None,
    ) -> list[ToolCallDict]:
        try:
            tool_calls: list[ToolCallDict] = []
            function_calls = self.tool_call_regex.findall(model_output)
            for tool_call_body in function_calls:
                arg_start = tool_call_body.find(self.arg_key_start_token)
                if arg_start == -1:
                    function_name = tool_call_body.strip()
                    function_args = ""
                else:
                    function_name = tool_call_body[:arg_start].strip()
                    function_args = tool_call_body[arg_start:].strip()

                arg_pairs = self.func_args_regex.findall(function_args)
                arg_dict = {}
                for key, value in arg_pairs:
                    arg_dict[key] = _parse_value(value, function_name, key, tools)
                tool_calls.append(
                    ToolCallDict(
                        name=function_name,
                        arguments=json.dumps(arg_dict, ensure_ascii=False),
                    )
                )
            return tool_calls
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return []

    def _extract_tool_calls_strict(
        self,
        model_output: str,
        tools: list[ToolSchema] | None,
    ) -> list[ToolCallDict]:
        start_idx = model_output.find(self.tool_calls_start_token)
        if start_idx == -1 or self.tool_calls_end_token in model_output[:start_idx]:
            raise ValueError("Malformed tool block wrapper.")

        tool_calls: list[ToolCallDict] = []
        remaining = model_output[start_idx:]
        while remaining:
            if not remaining.startswith(self.tool_calls_start_token):
                raise ValueError("Unparsed tool block payload remains.")
            body_start = len(self.tool_calls_start_token)
            end_idx = remaining.find(self.tool_calls_end_token, body_start)
            if end_idx == -1:
                raise ValueError("Malformed tool block wrapper.")
            block = remaining[body_start:end_idx]
            if self.tool_calls_start_token in block:
                raise ValueError("Malformed tool block wrapper.")
            tool_calls.extend(self._extract_tool_block_strict(block, tools))
            remaining = remaining[end_idx + len(self.tool_calls_end_token) :].strip()
        return tool_calls

    def _extract_tool_block_strict(
        self, tool_block: str, tools: list[ToolSchema] | None
    ) -> list[ToolCallDict]:
        if tool_block.count(self.tool_call_start_token) != tool_block.count(
            self.tool_call_end_token
        ):
            raise ValueError("Malformed tool_call wrapper count.")

        tool_calls: list[ToolCallDict] = []
        function_calls = self.tool_call_regex.findall(tool_block)
        if self.tool_call_regex.sub("", tool_block).strip():
            raise ValueError("Unparsed tool call payload remains.")
        for tool_call_body in function_calls:
            arg_start = tool_call_body.find(self.arg_key_start_token)
            if arg_start == -1:
                function_name = tool_call_body.strip()
                function_args = ""
            else:
                function_name = tool_call_body[:arg_start].strip()
                function_args = tool_call_body[arg_start:].strip()

            if not function_name:
                raise ValueError("Empty function name in tool call.")

            if function_args.count(self.arg_key_start_token) != function_args.count(
                self.arg_key_end_token
            ) or function_args.count(self.arg_value_start_token) != function_args.count(
                self.arg_value_end_token
            ):
                raise ValueError("Malformed argument tag count.")

            arg_pairs = self.func_args_regex.findall(function_args)
            remainder = self.func_args_regex.sub("", function_args)
            if remainder.strip():
                raise ValueError("Unparsed argument payload remains.")

            arg_dict = {}
            for key, value in arg_pairs:
                arg_dict[key] = _parse_value(value, function_name, key, tools)

            tool_calls.append(
                ToolCallDict(
                    name=function_name,
                    arguments=json.dumps(arg_dict, ensure_ascii=False),
                )
            )

        if not tool_calls:
            raise ValueError("No valid tool calls extracted.")

        return tool_calls

    def extract_tool_calls(
        self,
        model_output: str,
        tools: list[ToolSchema] | None,
    ) -> ExtractResult:
        start = model_output.find(self.tool_calls_start_token)
        bare_start = model_output.find(self.tool_call_start_token)
        bare_tool_call = bare_start != -1 and (start == -1 or bare_start < start)
        parse_output = model_output
        if bare_tool_call:
            start = bare_start
            # Recover only the outer envelope; validate the inner tags as usual.
            parse_output = self.tool_calls_start_token + model_output[start:]
            if self.tool_calls_end_token not in parse_output:
                parse_output += self.tool_calls_end_token
        elif start == -1:
            return ExtractResult(
                tools_called=False, content=model_output, tool_calls=[]
            )

        try:
            if self._strict:
                tool_calls = self._extract_tool_calls_strict(parse_output, tools)
            else:
                tool_calls = self._extract_tool_calls(parse_output, tools)
            if not tool_calls:
                raise ValueError("No valid tool calls extracted.")

            content = model_output[:start]
            return ExtractResult(
                tools_called=True,
                content=content if content else None,
                tool_calls=tool_calls,
            )
        except Exception:
            logger.warning(
                "HYV4ToolExtractor detected malformed tool output; "
                "falling back to raw content."
            )
            return ExtractResult(
                tools_called=False,
                content=model_output,
                tool_calls=[],
            )

    def _reset_streaming_tool_state(self):
        """Reset the streaming state for a single tool call."""
        self._streaming_tool_name = None
        self._completed_args = {}
        self._completed_arg_pairs = []
        self._current_arg_key = None
        self._current_arg_is_string = False
        self._streamed_json_len = 0

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        tools: list[ToolSchema] | None,
        *,
        guided: bool = False,
    ) -> StreamDelta | None:
        """Consume one engine delta and emit content / tool-call deltas.

        Two entry paths share the same incremental argument parser:
        - `guided=False` (normal / auto tool choice): the structural markers
          arrive as atomic tokenizer tokens, so detection is done on token ids
          and ordinary `<` in model content is never withheld.
        - `guided=True` (structural-tag constrained decoding): the grammar
          only constrains strings, so `<tool_calls...>` may be split across
          sub-word tokens and must be detected on the string level.

        Args:
            previous_text: Text decoded before this delta.
            current_text: Full text decoded so far.
            delta_text: Text decoded in this delta.
            previous_token_ids: Token ids before this delta.
            current_token_ids: Token ids decoded so far.
            delta_token_ids: Token ids in this delta.
            tools: Plain tool schemas used for argument typing.
            guided: Whether guided decoding may split markers into sub-word
                tokens.

        Returns:
            A streaming delta carrying content and/or the tool calls drained
            from the buffer, or None when nothing can be emitted yet.

        """
        content_delta: str | None = None
        tool_calls: list[StreamToolCall] = []

        if guided:
            # Structural-tag decoding may split either start marker across tokens.
            marker = self.tool_calls_start_token
            marker_pos = current_text.find(marker)
            bare_pos = current_text.find(self.tool_call_start_token)
            bare_tool_call = bare_pos != -1 and (
                marker_pos == -1 or bare_pos < marker_pos
            )
            if bare_tool_call:
                self._bare_tool_call = True
                marker = self.tool_call_start_token
                marker_pos = bare_pos

            if marker_pos == -1:
                hold = max(
                    partial_tag_overlap(current_text, start_marker)
                    for start_marker in (
                        self.tool_calls_start_token,
                        self.tool_call_start_token,
                    )
                )
                safe_end = len(current_text) - hold
                # Release withheld text once it no longer matches a marker.
                content = current_text[self._guided_content_len : safe_end]
                self._guided_content_len = safe_end
                return StreamDelta(
                    content=content if content else None,
                    tool_calls=[],
                )

            content = current_text[self._guided_content_len : marker_pos]
            self._guided_content_len = marker_pos
            payload_start = marker_pos if bare_tool_call else marker_pos + len(marker)
            prev_payload_len = max(len(previous_text) - payload_start, 0)
            if bare_tool_call and len(previous_text) < marker_pos + len(marker):
                # Include the complete bare marker, not only its newest suffix.
                prev_payload_len = 0
            new_payload = current_text[payload_start + prev_payload_len :]
            self._buffer += new_payload

            if content:
                content_delta = content
        else:
            # Atomic-token path: normal / auto generation emits the HYV4
            # structural markers as single tokenizer tokens. Pass ordinary
            # content through exactly as decoded, including comparison
            # operators such as ``<``.
            if (
                self.current_tool_id < 0
                and self.tool_calls_start_token_id not in current_token_ids
                and self.tool_call_start_token_id not in current_token_ids
            ):
                return StreamDelta(content=delta_text, tool_calls=[])

            if (
                self.current_tool_id < 0
                and self.tool_call_start_token_id not in previous_token_ids
                and self.tool_call_start_token in delta_text
            ):
                outer_pos = current_text.find(self.tool_calls_start_token)
                inner_pos = current_text.find(self.tool_call_start_token)
                self._bare_tool_call = outer_pos == -1 or inner_pos < outer_pos

            if self._bare_tool_call:
                if self.tool_call_start_token_id not in previous_token_ids:
                    before, marker, rest = delta_text.partition(
                        self.tool_call_start_token
                    )
                    self._buffer += marker + rest
                    if before:
                        content_delta = before
                else:
                    self._buffer += delta_text
            elif self.tool_calls_start_token in delta_text:
                before, _, rest = delta_text.partition(self.tool_calls_start_token)
                self._buffer += rest
                if before:
                    content_delta = before
            else:
                self._buffer += delta_text

        # Drain every complete tool call that is already buffered so a single
        # engine delta can carry content + N tool calls (batched decode).
        while True:
            cur_text = self._buffer

            # Skip outer separators between calls, including batched envelopes.
            if self._streaming_tool_name is None:
                cur_text = cur_text.lstrip()
                while cur_text.startswith(
                    (self.tool_calls_start_token, self.tool_calls_end_token)
                ):
                    cur_text = cur_text[cur_text.index(">") + 1 :].lstrip()
                self._buffer = cur_text
            start_idx = cur_text.find(self.tool_call_start_token)
            if start_idx == -1 and self._streaming_tool_name is None:
                # Preserve malformed trailing text as content rather than dropping
                # it. Retain split structural markers until the next delta.
                keep = max(
                    partial_tag_overlap(cur_text, marker)
                    for marker in (
                        self.tool_call_start_token,
                        self.tool_calls_start_token,
                        self.tool_calls_end_token,
                    )
                )
                safe_end = len(cur_text) - keep
                if cur_text[:safe_end]:
                    content_delta = (content_delta or "") + cur_text[:safe_end]
                self._buffer = cur_text[safe_end:]
                break

            # === Phase 1: Detect tool name (send when first arg_key is seen) =
            # ``name_new`` mirrors the old ``name_delta is not None``: it marks
            # the chunk that first emits this tool's name, which is the only
            # chunk the wrapper mints an id + type for.
            name_new = False
            pending_name: str | None = None
            if self._streaming_tool_name is None:
                end_idx = cur_text.find(self.tool_call_end_token, start_idx)
                # A later call's arguments must not delimit this call's name.
                arg_idx = cur_text.find(
                    self.arg_key_start_token,
                    start_idx,
                    end_idx if end_idx != -1 else len(cur_text),
                )
                if arg_idx == -1 and end_idx == -1:
                    # tool name not yet complete; keep buffering from
                    # tool_call_start
                    self._buffer = cur_text[start_idx:]
                    break

                name_start = start_idx + len(self.tool_call_start_token)
                name_end = arg_idx if arg_idx != -1 else end_idx

                tool_name = cur_text[name_start:name_end].strip()
                self._streaming_tool_name = tool_name

                if arg_idx != -1:
                    self._buffer = cur_text[arg_idx:]
                else:
                    self._buffer = cur_text[end_idx:]

                # Increment tool_id and mark that a name chunk should be emitted
                self.current_tool_id += 1
                name_new = True
                pending_name = tool_name

                # Check if buffer already has complete arguments
                # (all-in-one-delta); otherwise only the name is ready now.
                if self.tool_call_end_token not in self._buffer:
                    tool_calls.append(
                        StreamToolCall(
                            index=self.current_tool_id,
                            new=True,
                            name=tool_name,
                            arguments=None,
                        )
                    )
                    break
                # Buffer already has a complete tool call; fall through to
                # phase 2 below.

            # === Phase 2: Incremental argument streaming ===
            result = self._extract_streaming_incremental(name_new, pending_name, tools)
            if result:
                tool_calls.extend(result["tool_calls"])

            # Continue only after the current tool call has completed, so the
            # next iteration can drain separators, further calls, or raw content.
            # A literal ``<tool_call>`` may legitimately appear inside an open
            # string argument; in that case the current tool name is still set
            # and the buffer has not been consumed, so continuing would spin on
            # the same buffer forever.
            if self._streaming_tool_name is None:
                continue
            break

        if content_delta is not None or tool_calls:
            return StreamDelta(content=content_delta, tool_calls=tool_calls)
        return None

    def _make_args_delta(self, argument_diff: str) -> StreamDelta:
        """Build an args-only streaming delta (no id/type -> new=False)."""
        return StreamDelta(
            content=None,
            tool_calls=[
                StreamToolCall(
                    index=self.current_tool_id,
                    new=False,
                    name=None,
                    arguments=argument_diff,
                )
            ],
        )

    def _extract_streaming_incremental(
        self,
        name_new: bool,
        pending_name: str | None,
        tools: list[ToolSchema] | None,
    ) -> StreamDelta | None:
        """Incremental phase-2: scan tags in buffer, emit JSON diffs.

        Strategy:
        - Track completed args and emit each one as a JSON fragment.
        - For string-typed args, stream the value character-by-character.
        - Withhold the closing `}` until `</tool_call>` is seen.

        We build JSON manually via fragments rather than using json.dumps
        with a cursor, because json.dumps of partial-vs-full string values
        produces incompatible prefixes (e.g. `""}` vs `"Hello"}`).
        """
        buf = self._buffer
        is_complete = self.tool_call_end_token in buf

        if is_complete:
            end_idx = buf.find(self.tool_call_end_token)
            args_text = buf[:end_idx]
            remaining = buf[end_idx + len(self.tool_call_end_token) :]
        else:
            args_text = buf
            remaining = ""

        # --- scan all fully closed kv pairs ---
        arg_pairs = self.func_args_regex.findall(args_text)
        for key, value in arg_pairs[len(self._completed_arg_pairs) :]:
            # Property names are exact schema keys, including whitespace.
            parsed_value = _parse_value(
                value, self._streaming_tool_name or "", key, tools
            )
            self._completed_arg_pairs.append((key, parsed_value))
            self._completed_args[key] = parsed_value

        # --- detect partial (unclosed) kv at the tail ---
        last_closed_end = 0
        for m in self.func_args_regex.finditer(args_text):
            last_closed_end = m.end()
        tail = args_text[last_closed_end:]

        partial_key: str | None = None
        partial_value: str | None = None

        ak_start = tail.find(self.arg_key_start_token)
        if ak_start != -1:
            ak_end = tail.find(
                self.arg_key_end_token,
                ak_start + len(self.arg_key_start_token),
            )
            if ak_end != -1:
                partial_key = tail[ak_start + len(self.arg_key_start_token) : ak_end]
                self._current_arg_key = partial_key
                self._current_arg_is_string = _is_only_string_type(
                    self._streaming_tool_name or "",
                    partial_key,
                    tools,
                )

                av_start = tail.find(self.arg_value_start_token, ak_end)
                if av_start != -1:
                    val_content_start = av_start + len(self.arg_value_start_token)
                    if self._current_arg_is_string:
                        raw_value = tail[val_content_start:]
                        # Guided decoding can split ``</arg_value>`` across
                        # deltas; hold back a partial closing tag so it is not
                        # streamed as part of the value.
                        keep = len(raw_value) - partial_tag_overlap(
                            raw_value, self.arg_value_end_token
                        )
                        partial_value = raw_value[:keep]
            else:
                # key not yet closed
                self._current_arg_key = None
                self._current_arg_is_string = False

        # --- build the current JSON snapshot as a string ---
        # We construct JSON manually so we can precisely control
        # what gets sent incrementally.
        snapshot_parts: list[str] = []
        for k, v in self._completed_arg_pairs:
            k_json = json.dumps(k, ensure_ascii=False)
            v_json = json.dumps(v, ensure_ascii=False)
            snapshot_parts.append(f"{k_json}: {v_json}")

        if partial_key is not None and partial_value is not None:
            k_json = json.dumps(partial_key, ensure_ascii=False)
            # For string partial value, we build the JSON string
            # WITHOUT the closing quote, so the prefix stays stable
            # as the value grows.  The closing `"` and `}` will be
            # sent when the value or tool_call closes.
            escaped_val = json.dumps(partial_value, ensure_ascii=False)[1:-1]
            # Note: no closing " here - it's appended only on close
            snapshot_parts.append(f'{k_json}: "{escaped_val}')

        snapshot = "{" + ", ".join(snapshot_parts) + "}"

        # --- compute diff ---
        argument_diff: str | None = None

        if is_complete:
            # Tool call finished - send everything remaining.
            # Preserve duplicate occurrences; JSON consumers use the last value.
            final_args = dict(self._completed_args)
            final_json = (
                "{"
                + ", ".join(
                    f"{json.dumps(k, ensure_ascii=False)}: "
                    f"{json.dumps(v, ensure_ascii=False)}"
                    for k, v in self._completed_arg_pairs
                )
                + "}"
            )
            if self._streamed_json_len < len(final_json):
                argument_diff = final_json[self._streamed_json_len :]
            self._streamed_json_len = len(final_json)

            # Record into prev_tool_call_arr
            self.prev_tool_call_arr.append(
                {
                    "name": self._streaming_tool_name,
                    "arguments": final_args,
                }
            )
            self.streamed_args_for_tool.append(final_json)

            self._reset_streaming_tool_state()
            self._buffer = remaining
        else:
            # Still in progress - withhold the tail.
            # For open strings: snapshot ends with ...partial_val}
            #   we withhold "}" (1 char) - the missing closing " will
            #   be sent when the value closes.
            # For no open string: snapshot ends with ...value"}
            #   we withhold "}" (1 char).
            end = len(snapshot) - 1  # exclude trailing "}"
            if end > self._streamed_json_len:
                argument_diff = snapshot[self._streamed_json_len : end]
                self._streamed_json_len = end

        # --- construct return dict ---
        if name_new and argument_diff:
            return StreamDelta(
                content=None,
                tool_calls=[
                    StreamToolCall(
                        index=self.current_tool_id,
                        new=True,
                        name=pending_name,
                        arguments=argument_diff,
                    )
                ],
            )
        elif name_new:
            return StreamDelta(
                content=None,
                tool_calls=[
                    StreamToolCall(
                        index=self.current_tool_id,
                        new=True,
                        name=pending_name,
                        arguments=None,
                    )
                ],
            )
        elif argument_diff:
            return self._make_args_delta(argument_diff)
        else:
            return None


class HyV4ToolParser(ToolParser):
    SUPPORTS_NATIVE_TOOL_FORMAT = True
    EXPECTED_WIRE_FORMATS = ("hy4_native",)

    def __init__(self, tokenizer=None):
        super().__init__(tokenizer)
        self._suffix = (
            detect_token_suffix(tokenizer) if tokenizer is not None else ":opensource"
        )
        self._vocab = (
            tokenizer.get_vocab()
            if tokenizer is not None
            else {
                f"<{close}{name}{self._suffix}>": i
                for i, (name, close) in enumerate(
                    (name, close)
                    for name in ("tool_calls", "tool_call", "arg_key", "arg_value")
                    for close in ("", "/")
                )
            }
        )
        self.reset()

    def reset(self):
        super().reset()
        self._extractor = HYV4ToolExtractor(self._vocab, self._suffix, strict=True)
        self._content_cursor_initialized = False
        self._mirror()

    def _mirror(self):
        self.prev_tool_call_arr = self._extractor.prev_tool_call_arr
        self.current_tool_id = self._extractor.current_tool_id
        self.streamed_args_for_tool = self._extractor.streamed_args_for_tool

    @staticmethod
    def _tools(request):
        tools = (request or {}).get("tools")
        return [t.get("function", t) for t in tools] if tools else None

    def flush_held_content(self, full_text):
        ex = self._extractor
        if (
            ex.tool_calls_start_token in full_text
            or ex.tool_call_start_token in full_text
        ):
            if ex.current_tool_id >= 0 and ex._streaming_tool_name is None:
                held = ex._buffer
                ex._buffer = ""
                return held
            return ""
        held = full_text[ex._guided_content_len :]
        ex._guided_content_len = len(full_text)
        return held

    def extract_tool_calls(self, model_output, request=None):
        result = self._extractor.extract_tool_calls(model_output, self._tools(request))
        self._mirror()
        result["tool_calls"] = [
            {**call, "id": "call_" + uuid.uuid4().hex[:8], "type": "function"}
            for call in result["tool_calls"]
        ]
        return ExtractedToolCallInformation(**result)

    def extract_tool_calls_streaming(
        self,
        previous_text,
        current_text,
        delta_text,
        previous_token_ids=None,
        current_token_ids=None,
        delta_token_ids=None,
        request=None,
    ):
        # Text deltas may split structural tokens; use the reference string path.
        if not self._content_cursor_initialized:
            # Plain previous text may bypass the parser in the postprocessor.
            # Match the Hy3 cursor contract, retaining any partial opener.
            markers = (
                self._extractor.tool_calls_start_token,
                self._extractor.tool_call_start_token,
            )
            hold = max(partial_tag_overlap(previous_text, marker) for marker in markers)
            self._extractor._guided_content_len = len(previous_text) - hold
            self._content_cursor_initialized = True
        result = self._extractor.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids or [],
            current_token_ids or [],
            delta_token_ids or [],
            self._tools(request),
            guided=True,
        )
        self._mirror()
        if result is None:
            return None
        output = {}
        if result["content"]:
            output["content"] = result["content"]
        calls = []
        for call in result["tool_calls"]:
            function = {
                k: call[k] for k in ("name", "arguments") if call[k] is not None
            }
            delta = {"index": call["index"], "function": function}
            if call["new"]:
                delta.update(id="call_" + uuid.uuid4().hex[:8], type="function")
            calls.append(delta)
        if calls:
            output["tool_calls"] = calls
        return output or None


ToolParserManager.register_module("hy_v4", HyV4ToolParser)
