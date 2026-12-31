# SPDX-License-Identifier: Apache-2.0
"""
Abstract tool parser base class and manager for rapid-mlx.

Inspired by vLLM's tool parser architecture but simplified for MLX backend.
"""

import importlib
import json
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Container, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from transformers import PreTrainedTokenizerBase

# Pattern to match and strip think tags
# Handles two cases:
# 1. Full tags: <think>...</think>
# 2. Only closing tag: ...content before...</think> (when <think> is in prompt)
THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)
IMPLICIT_THINK_PATTERN = re.compile(r"^.*?</think>", re.DOTALL)

# General fallback: model outputs tool calls as text instead of structured format.
# Common degradation at low quantization after multiple tool rounds.
# Variant 1: [Calling tool="name" param1="val1" param2="val2"]
TEXT_TOOL_CALL_KV_PATTERN = re.compile(
    r'\[Calling\s+tool="([^"]+)"((?:\s+\w+="(?:[^"\\]|\\.)*")*)\s*\]'
)
TEXT_TOOL_CALL_KV_PARAM = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
# Variant 2: [Calling tool: name(json_args)]  or  [Calling tool: name({...})]
TEXT_TOOL_CALL_FN_PATTERN = re.compile(r"\[Calling\s+tool:\s*(\w+)\((\{.*?\})\)\s*\]")
# Combined check for either variant
TEXT_TOOL_CALL_ANY = re.compile(r"\[Calling\s+tool[=:]")


def declared_parameter_names(
    tool_name: str | None, request: dict[str, Any] | None
) -> set[str] | None:
    """Parameter names the request declared for ``tool_name``, or None.

    Passed to ``rapid_mlx.tool_call_scan`` so a literal ``<parameter=…>``
    inside a value cannot be mistaken for the next parameter. The ordering
    ``value </parameter> text <parameter=fake>`` is genuinely ambiguous on
    the wire — a closer really does sit between the two openers — and only
    the schema distinguishes it from two real parameters.

    ``None`` (no tools, unknown tool, no properties) leaves the scanner on
    its position-only rules, which is the pre-existing behaviour.
    """
    if not tool_name or not isinstance(request, dict):
        return None
    for tool in request.get("tools") or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name") == tool_name:
            props = (fn.get("parameters") or {}).get("properties")
            if isinstance(props, dict) and props:
                return set(props)
    return None


def _accepts_only_strings(schema: Any) -> bool:
    """Whether ``schema`` accepts strings and nothing else, ``null`` aside.

    Covers ``{"type": "string"}``, ``{"type": ["string", "null"]}``, the
    ``anyOf`` that Pydantic writes for ``Optional[str]``, and an untyped enum
    of strings. A union with any other type, or a schema this cannot read
    (``$ref``, ``allOf``), is False: there the guessed type may be right.
    """

    def declared_types(node: Any) -> set[str] | None:
        if not isinstance(node, dict):
            return None
        declared = node.get("type")
        if isinstance(declared, str):
            return {declared}
        if isinstance(declared, list):
            return {item for item in declared if isinstance(item, str)}
        options = node.get("anyOf") or node.get("oneOf")
        if isinstance(options, list):
            found: set[str] = set()
            for option in options:
                types = declared_types(option)
                if types is None:
                    return None
                found |= types
            return found
        values = node.get("enum")
        if isinstance(values, list) and all(isinstance(v, str) for v in values):
            return {"string"}
        return None

    types = declared_types(schema)
    return types is not None and types - {"null"} == {"string"}


# What a parser needs from a set of names: whether it holds one.
ParameterNames = Container[str]


class _TextOnlyParameters(Container[str]):
    """The names in ``properties`` that accept only strings, checked on demand.

    Parsers ask once per parsed call, about the few names the call uses.
    Classifying the tool's whole schema each time made replies with many
    calls slow.
    """

    def __init__(self, properties: dict[str, Any]) -> None:
        self._properties = properties

    def __contains__(self, name: object) -> bool:
        return name in self._properties and _accepts_only_strings(
            self._properties[name]
        )


def string_parameter_names(
    tool_name: str | None, request: dict[str, Any] | None
) -> ParameterNames:
    """Parameters of ``tool_name`` that the request declared as text only.

    ``<parameter=id>4411</parameter>`` carries no type, so a parser has to
    guess one. For these names a guess other than a string is always wrong.
    """
    if not tool_name or not isinstance(request, dict):
        return set()
    for tool in request.get("tools") or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name") == tool_name:
            props = (fn.get("parameters") or {}).get("properties")
            if isinstance(props, dict):
                return _TextOnlyParameters(props)
    return set()


def keep_declared_string(
    raw: str, decoded: Any, name: str, string_names: ParameterNames
) -> Any:
    """``decoded``, or the model's own text when a string parameter was guessed
    to be a number, boolean, list or object.

    ``null`` keeps meaning "no value", as in the other parsers of this format.
    """
    if name in string_names and decoded is not None and not isinstance(decoded, str):
        return raw
    return decoded


@dataclass
class ExtractedToolCallInformation:
    """Information extracted from model output about tool calls."""

    tools_called: bool
    """Whether any tool calls were detected."""

    tool_calls: list[dict[str, Any]]
    """List of tool calls with 'name' and 'arguments' fields."""

    content: str | None = None
    """Any content that wasn't part of tool calls."""


# Canonical wire-format labels each ToolParser subclass declares it handles.
# Adding a new label here is a deliberate act — the audit script and the
# parity test (test_tool_call_streaming_parity.py) cross-reference these
# strings, so reusing existing labels keeps the surfaces aligned. Define
# new labels only when an actually-novel wire format is introduced.
#
# Canonical formats (and which parsers handle them):
#   tool_call_json        — <tool_call>{"name":...,"arguments":...}</tool_call>
#                           (Hermes, Qwen, Qwen3-Coder JSON variant)
#   tool_call_xml_body    — <tool_call><function=name><parameter=p>v</parameter>
#                           </function></tool_call>  (Qwen3.6, Nemotron, Hermes
#                           fallback, Qwen3-Coder XML variant)
#   function_bare         — <function=name>...</function>  without <tool_call>
#                           wrapper (Hermes BARE_FUNCTION_PATTERN)
#   raw_json              — bare {"name":...,"arguments":...} (Hermes fallback,
#                           xLAM, Llama JSON variant)
#   calling_tool_text     — [Calling tool="name" k="v"]  text fallback for
#                           low-quant degradation
#   pythonic_bracket      — [func_name(arg="value"), ...]  (Liquid LFM)
#   gemma4_native         — <|tool_call>call:name{k:v}<tool_call|>  (Gemma 4)
#   harmony_commentary    — <|channel|>commentary to=functions.X<|message|>
#                           {...}<|call|>  (GPT-OSS / Harmony)
#   mistral_tool_calls    — [TOOL_CALLS][{"name":...,"arguments":...}]
#   llama_python_tag      — <|python_tag|>{"name":..."parameters":...}
#   glm_named_tool_call   — <tool_call>name\n{json}</tool_call>  (GLM-4.5/4.7)
#   functionary_native    — <|from|>assistant<|recipient|>name<|content|>...
#   granite_native        — <|tool_call|>[{...}]  (Granite 3/4)
#   kimi_native           — <|tool_calls_section_begin|>...<|tool_calls_section_end|>
#   minimax_native        — <tool_calls>[...]</tool_calls>  (MiniMax M2/M2.5)
#   seed_oss_native       — Seed-OSS specific (TBD; placeholder)
#   deepseek_native       — DeepSeek V3 specific
#   deepseek_v31_native   — DeepSeek V3.1 / R1-0528 specific
#   deepseek_v4_dsml      — DeepSeek V4 0731 DSML invoke/parameter blocks
#   deepseek_v41_dsml     — DeepSeek V4.1 spaced DSML calls envelopes
#   qwen3_coder_xml_named — Qwen3-Coder XML variant with named function tags
#   function_xml_named    — <function><name>NAME</name><arguments>JSON
#                           </arguments></function>  VibeThinker auto-emit
#                           (F-042); distinct from ``function_bare`` which
#                           uses the inline ``<function=NAME>`` attribute form.
#   ui_tars_action        — Action: verb(kwargs)  UI-TARS GUI-agent action
#                           lines, normalized to ``computer`` tool_calls.
#   hy3_native            — <tool_call:opensource>NAME<tool_sep:opensource>
#                           {json}<end_of_tool_call:opensource>  Tencent
#                           Hunyuan 3. Suffix-tolerant (``:opensource``
#                           optional so future model revisions can drop /
#                           swap the label). Includes a defensive
#                           ``<tool_call>NAME</arg_value>`` malformed-close
#                           fallback for 4-bit numerical noise on the
#                           preview checkpoint.
#   minicpm_native        — <function name="NAME"><param name="KEY">VALUE
#                           </param></function>  (MiniCPM5 XML tool contract)
#   muse_atem             — <atem:function_calls><atem:invoke name="NAME">
#                           <atem:parameter name="K">V</atem:parameter>
#                           </atem:invoke></atem:function_calls> on
#                           recipient-routed channels (Meta Muse Glimmer)
#   k2_ifm                — <ifm|tool_calls><ifm|tool_call>NAME plus IFM
#                           argument key/type/value tags (K2 Horizon)
WIRE_FORMAT_LABELS: frozenset[str] = frozenset(
    {
        "tool_call_json",
        "tool_call_xml_body",
        "function_bare",
        "function_xml_named",
        "raw_json",
        "calling_tool_text",
        "pythonic_bracket",
        "gemma4_native",
        "harmony_commentary",
        "mistral_tool_calls",
        "llama_python_tag",
        "glm_named_tool_call",
        "functionary_native",
        "granite_native",
        "kimi_native",
        "minimax_native",
        "seed_oss_native",
        "deepseek_native",
        "deepseek_v31_native",
        "deepseek_v4_dsml",
        "deepseek_v41_dsml",
        "qwen3_coder_xml_named",
        "ui_tars_action",
        "hy3_native",
        "hy4_native",
        "minicpm_native",
        "muse_atem",
        "k2_ifm",
        "inkling_native",
    }
)


class ToolParser(ABC):
    """
    Abstract base class for tool call parsers.

    Each parser implementation handles a specific model's tool calling format.
    """

    # Class attribute to declare native format support.
    # Set to True in subclasses whose corresponding model chat templates
    # can handle role="tool" messages and tool_calls fields directly,
    # without needing conversion to text format.
    SUPPORTS_NATIVE_TOOL_FORMAT: bool = False

    # Declarative list of wire formats this parser handles. Every concrete
    # subclass MUST override this with at least one label from
    # ``WIRE_FORMAT_LABELS``. The structural test
    # ``tests/test_tool_parser_wire_formats.py::test_every_parser_declares_formats``
    # enforces this. Forcing function for the #425-class meta-fix: when a
    # new parser ships, the wire format(s) it handles MUST be documented
    # at the class level rather than buried in the regex patterns. This is
    # what makes the audit + parity matrices machine-checkable rather than
    # reading-the-source archeology.
    EXPECTED_WIRE_FORMATS: tuple[str, ...] = ()

    # Explicit opt-in marker for decoder-level grammar-constraint capability
    # (#558 / #1144). Grammar-CAPABLE means the parser overrides
    # ``structure_info`` to return a ``name -> StructureInfo`` wire triple.
    # hermes + qwen set this to ``True`` for DISCOVERABILITY (grep-able list of
    # grammar-capable families); it is NOT the sole source of truth —
    # ``supports_grammar`` also INFERS capability from the ``structure_info``
    # override, so an out-of-tree parser that overrides ``structure_info``
    # without knowing about this marker still gets grammar + #561 enforcement
    # (codex #1149: a marker-only gate would silently regress such parsers).
    SUPPORTS_GRAMMAR: bool = False

    @classmethod
    def supports_grammar(cls) -> bool:
        """Cheap class-level probe: is this parser grammar-CAPABLE (#558/#1144)?

        Returns ``True`` iff the parser can be decoder-constrained — i.e. it
        overrides ``structure_info`` to emit a wire triple (inferred
        structurally so no parser can silently regress by omitting a marker), OR
        it explicitly opts in via ``SUPPORTS_GRAMMAR``. A non-capable parser
        (the ABC default: no override, marker ``False``) always falls back to
        free-form-then-parse regardless of schema size, so an oversized schema
        for it must NOT be rejected with HTTP 400 (#1144) — it was never going
        to be constrained. The check needs neither instantiation nor a
        tokenizer (class-attribute + class-level function-identity comparison),
        so the synchronous route gate stays cheap.

        DELIBERATELY class-level (#1144 mandates a cheap probe, "DO NOT invent a
        heavy probe"): capability is a family/class property, NOT the per-request
        result of ``structure_info()``. A grammar-capable family whose
        ``structure_info()`` is tokenizer-GATED to ``None`` at runtime (e.g.
        hermes on a non-Qwen tokenizer where ``<tool_call>`` is multi-token) is
        still reported capable here, so an oversized schema for it keeps the #561
        HTTP 400 — the SAME behavior as before this change and exactly what #1144
        says to preserve for grammar-capable parsers (remedy:
        ``RAPID_MLX_CONSTRAIN_TOOLS=0``). Resolving the true runtime result would
        require instantiating the parser with the tokenizer on the event loop —
        the heavy probe #1144 forbids. Only NON-capable families change (#1144:
        oversized -> free-form instead of 400).

        Returns:
            True if this parser class supports grammar constraint.
        """
        if cls.SUPPORTS_GRAMMAR:
            return True
        # Structural inference: capable iff ``structure_info`` is overridden
        # from the ABC default (which returns ``None`` — free-form).
        return cls.structure_info is not ToolParser.structure_info

    # Whether this family's grammar-constrained wire (``structure_info``) is
    # SOUND on the AUTO tool_choice path (#558). The #558 builder is a "free
    # byte prefix + single-special-token TRIGGER" model: on ``auto`` the model
    # may emit zero calls by staying in the free prefix, and the trigger is what
    # commits it into a constrained tool call. That is sound ONLY when the
    # trigger token appears EXCLUSIVELY at the start of a tool call (e.g. hermes/
    # qwen ``<tool_call>``) — then plain text never contains it and auto's
    # zero-call invariant holds. A family whose only single-special-token
    # trigger is ALSO emitted by non-tool responses (harmony's ``<|channel|>``
    # precedes ``commentary``/``final``/``analysis`` alike) CANNOT express auto
    # zero-call: committing to the tool tag on that shared trigger would FORCE a
    # call, turning ``auto`` into ``required`` — the #1 regression #558 guards
    # against. Such a family sets this ``False`` so ``build_tool_grammar``
    # declines the auto path (free-form fallback, non-regressive) while still
    # constraining the explicit ``required``/named modes where a forced tool-call
    # structure is exactly what the caller asked for. Defaults ``True`` — every
    # existing single-special-token-trigger family (hermes/qwen) is unaffected.
    TOOL_GRAMMAR_AUTO_SAFE: bool = True

    # Request-local orchestration already separated reasoning from tool input.
    skip_reasoning_parsing: bool = False

    @classmethod
    def supports_native_format(cls) -> bool:
        """
        Check if this parser supports native tool message format.

        Native format means the parser's corresponding model chat template
        can handle:
        - role="tool" messages directly (not converted to role="user")
        - tool_calls field on assistant messages (not converted to text)

        Returns:
            True if native format is supported
        """
        return cls.SUPPORTS_NATIVE_TOOL_FORMAT

    @staticmethod
    def strip_think_tags(text: str) -> str:
        """
        Strip think tags from text.

        Handles two scenarios:
        1. Full tags: <think>...</think> in output
        2. Only closing tag: ...</think> when <think> was in prompt

        Used as fallback when no reasoning parser is configured but the model
        produces thinking tags. This prevents tool parsing failures with
        models that use thinking tags (e.g., Ring-Mini-Linear-2.0 with hermes).

        Args:
            text: Model output that may contain think tags

        Returns:
            Text with think tags removed
        """
        # First try to strip full tags
        result = THINK_TAG_PATTERN.sub("", text)

        # If no full tags found but </think> exists, strip implicit think
        # (when <think> was injected in the prompt)
        if result == text and "</think>" in text:
            result = IMPLICIT_THINK_PATTERN.sub("", text)

        return result.strip()

    def __init__(self, tokenizer: PreTrainedTokenizerBase | None = None):
        """
        Initialize the tool parser.

        Args:
            tokenizer: The tokenizer for the model (optional, some parsers need it)
        """
        self.model_tokenizer = tokenizer
        # State for streaming parsing
        self.current_tool_id: int = -1
        self.prev_tool_call_arr: list[dict] = []

    @cached_property
    def vocab(self) -> dict[str, int]:
        """Get the tokenizer vocabulary."""
        if self.model_tokenizer is None:
            return {}
        return self.model_tokenizer.get_vocab()

    @abstractmethod
    def extract_tool_calls(
        self, model_output: str, request: dict[str, Any] | None = None
    ) -> ExtractedToolCallInformation:
        """
        Extract tool calls from a complete model response.

        Args:
            model_output: The complete model output string
            request: Optional request context (for tool definitions, etc.)

        Returns:
            ExtractedToolCallInformation with parsed tool calls
        """
        raise NotImplementedError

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
        """
        Extract tool calls from streaming model output.

        Override this method for streaming support. Default implementation
        returns None (no streaming support).

        Args:
            previous_text: Text before this delta
            current_text: Complete text so far
            delta_text: New text in this chunk
            previous_token_ids: Token IDs before this delta
            current_token_ids: All token IDs so far
            delta_token_ids: New token IDs in this chunk
            request: Optional request context

        Returns:
            Delta message dict with content and/or tool_calls, or None
        """
        return None

    def has_pending_tool_call(self, text: str) -> bool:
        """Check if text contains incomplete tool call markup.

        Used as a fallback when streaming ends before the parser's closing
        tag arrives.  Subclasses should override for non-standard markers.
        """
        return "<tool_call>" in text or self.has_text_format_tool_call(text)

    @classmethod
    def strip_trailing_tool_envelope(
        cls, text: str, request: dict[str, Any] | None = None
    ) -> str:
        """Optionally hide an unfinished buffered call suffix; default no-op."""
        return text

    def flush_held_content(self, full_text: str) -> str:
        """Return any prefix-held content suffix to release at stream end.

        Streaming parsers that prefix-hold partial tool-call sentinels
        (e.g. ``<``, ``<|``, ``<func``...) can end the stream still
        holding bytes that turned out not to be sentinel openers. Those
        bytes are ordinary content but were never emitted via
        ``extract_tool_calls_streaming`` because the parser couldn't be
        sure no further matching char would arrive.

        Subclasses that prefix-hold MUST override this to return the
        held suffix of ``full_text`` (typically computed as
        ``full_text[len(_safe_content_prefix(full_text)):]``). The
        postprocessor calls this in ``finalize()`` when no tool calls
        fired and emits the result as a final content event so the
        last few characters of plain content aren't dropped (codex
        round-3 CRITICAL).

        Default returns empty string — parsers that don't prefix-hold
        have nothing held to release.
        """
        return ""

    # -----------------------------------------------------------------
    # Grammar-constrained tool calling (#558)
    # -----------------------------------------------------------------
    def structure_info(self):
        """Return a callable ``name -> StructureInfo`` for grammar constraint.

        Mirrors SGLang's ``BaseFormatDetector.structure_info`` contract. A
        parser that supports decoder-level grammar constraint overrides this
        to return a function mapping a concrete tool name to the
        ``(begin, end, trigger, sentinels)`` wire triple for THIS family
        (``rapid_mlx.api.tool_grammar.StructureInfo``). The grammar builder
        (``rapid_mlx.api.tool_grammar.build_tool_grammar``) assembles those
        triples into an llguidance grammar so every emitted tool call is
        structurally guaranteed to name a real tool whose ``arguments``
        satisfy that tool's JSON Schema in this family's wire format.

        Default returns ``None`` — the family is not yet grammar-constrained,
        so the caller falls back to today's free-form-then-parse behavior.
        This keeps the ABC change NON-BREAKING: existing parsers behave
        exactly as before until they opt in by overriding this method (the
        per-family overrides land in a follow-up PR, mirroring how SGLang
        rolls out ``structure_info`` detector-by-detector).

        Returns:
            A callable ``(tool_name: str) -> StructureInfo | None``, or
            ``None`` if this parser does not support grammar constraint.
        """
        return None

    # -----------------------------------------------------------------
    # General text-format tool call fallback
    # -----------------------------------------------------------------
    # Models at low quantization sometimes degrade after multiple tool
    # rounds and output tool calls as plain text instead of structured
    # format.  These methods detect and convert the common
    # [Calling tool="name" key="value" ...] pattern.

    @staticmethod
    def has_text_format_tool_call(text: str) -> bool:
        """Check if text contains a text-format tool call.

        Detects two common degradation patterns:
          [Calling tool="name" key="value" ...]
          [Calling tool: name({json})]
        """
        return TEXT_TOOL_CALL_ANY.search(text) is not None

    @staticmethod
    def extract_text_format_tool_calls(text: str) -> list[dict[str, Any]]:
        """Extract tool calls from text-format patterns.

        Handles two variants:
          Variant 1: [Calling tool="name" key="value" key2="value2"]
          Variant 2: [Calling tool: name({"key": "value"})]

        Returns list of dicts with 'id', 'name', 'arguments' keys.
        """
        tool_calls: list[dict[str, Any]] = []

        # Variant 1: key="value" pairs
        for match in TEXT_TOOL_CALL_KV_PATTERN.finditer(text):
            func_name = match.group(1)
            params_str = match.group(2)
            arguments: dict[str, Any] = {}
            for pm in TEXT_TOOL_CALL_KV_PARAM.finditer(params_str):
                key = pm.group(1)
                value = pm.group(2).replace('\\"', '"')
                try:
                    arguments[key] = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    arguments[key] = value
            if arguments:
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "name": func_name.strip(),
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    }
                )

        # Variant 2: name({json})
        for match in TEXT_TOOL_CALL_FN_PATTERN.finditer(text):
            func_name = match.group(1)
            json_str = match.group(2)
            try:
                arguments = json.loads(json_str)
                if isinstance(arguments, dict) and arguments:
                    tool_calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "name": func_name.strip(),
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        }
                    )
            except (json.JSONDecodeError, ValueError):
                pass

        return tool_calls

    # Parsers that consume rejected call markup report it to shared layers.
    _undeclared_dropped: int = 0

    def reset(self) -> None:
        """Reset parser state for a new request."""
        self.current_tool_id = -1
        self.prev_tool_call_arr = []
        self._undeclared_dropped = 0


class ToolParserManager:
    """
    Central registry for ToolParser implementations.

    Supports both eager and lazy registration of tool parsers.
    """

    tool_parsers: dict[str, type[ToolParser]] = {}
    lazy_parsers: dict[str, tuple[str, str]] = {}  # name -> (module_path, class_name)

    @classmethod
    def get_tool_parser(cls, name: str) -> type[ToolParser]:
        """
        Retrieve a registered ToolParser class by name.

        Args:
            name: Parser name (e.g., 'mistral', 'qwen', 'llama')

        Returns:
            The ToolParser class

        Raises:
            KeyError: If parser not found
        """
        if name in cls.tool_parsers:
            return cls.tool_parsers[name]

        if name in cls.lazy_parsers:
            return cls._load_lazy_parser(name)

        raise KeyError(
            f"Tool parser '{name}' not found. "
            f"Available parsers: {cls.list_registered()}"
        )

    @classmethod
    def _load_lazy_parser(cls, name: str) -> type[ToolParser]:
        """Import and register a lazily loaded parser."""
        module_path, class_name = cls.lazy_parsers[name]
        try:
            mod = importlib.import_module(module_path)
            parser_cls = getattr(mod, class_name)
            if not issubclass(parser_cls, ToolParser):
                raise TypeError(
                    f"{class_name} in {module_path} is not a ToolParser subclass."
                )
            cls.tool_parsers[name] = parser_cls
            return parser_cls
        except Exception as e:
            raise ImportError(
                f"Failed to import tool parser '{name}' from {module_path}: {e}"
            ) from e

    @classmethod
    def register_module(
        cls,
        name: str | list[str],
        module: type[ToolParser] | None = None,
        force: bool = True,
    ) -> type[ToolParser] | None:
        """
        Register a ToolParser class.

        Can be used as a decorator or direct call.

        Usage:
            @ToolParserManager.register_module("my_parser")
            class MyToolParser(ToolParser):
                ...

            # Or direct registration:
            ToolParserManager.register_module("my_parser", MyToolParser)
        """
        names = [name] if isinstance(name, str) else name

        if module is not None:
            # Direct registration
            if not issubclass(module, ToolParser):
                raise TypeError(
                    f"module must be subclass of ToolParser, got {type(module)}"
                )
            for n in names:
                if not force and n in cls.tool_parsers:
                    raise KeyError(f"Parser '{n}' is already registered")
                cls.tool_parsers[n] = module
            return module

        # Decorator usage
        def decorator(parser_cls: type[ToolParser]) -> type[ToolParser]:
            for n in names:
                if not force and n in cls.tool_parsers:
                    raise KeyError(f"Parser '{n}' is already registered")
                cls.tool_parsers[n] = parser_cls
            return parser_cls

        return decorator  # type: ignore

    @classmethod
    def register_lazy_module(cls, name: str, module_path: str, class_name: str) -> None:
        """
        Register a lazy module mapping for deferred loading.

        Args:
            name: Parser name to register
            module_path: Full module path (e.g., 'rapid_mlx.tool_parsers.mistral')
            class_name: Class name within the module
        """
        cls.lazy_parsers[name] = (module_path, class_name)

    @classmethod
    def list_registered(cls) -> list[str]:
        """Return names of all registered tool parsers."""
        return sorted(set(cls.tool_parsers.keys()) | set(cls.lazy_parsers.keys()))
