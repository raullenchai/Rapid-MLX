# SPDX-License-Identifier: Apache-2.0
"""
Reasoning parser module for rapid-mlx.

This module provides parsers for extracting reasoning/thinking content from
model outputs. Supports models like Qwen3, DeepSeek-R1, etc. that use special
tokens (e.g., <think>...</think>) to separate reasoning from final responses.

Usage:
    from rapid_mlx.reasoning import get_parser, list_parsers

    # Get a parser by name
    parser = get_parser("qwen3")()

    # Extract reasoning from complete output
    reasoning, content = parser.extract_reasoning(model_output)

    # For streaming
    parser.reset_state()
    for delta in stream:
        msg = parser.extract_reasoning_streaming(prev, curr, delta)
        if msg:
            # msg.reasoning and/or msg.content will be populated
            ...
"""

from .base import (
    DeltaMessage,
    ReasoningParser,
    finalize_streaming_compat,
    finalize_truncation,
    release_held_text,
)
from .think_parser import BaseThinkingReasoningParser

# Parser registry
_REASONING_PARSERS: dict[str, type[ReasoningParser]] = {}


def register_parser(name: str, parser_class: type[ReasoningParser]) -> None:
    """
    Register a reasoning parser.

    Args:
        name: Name to register the parser under (e.g., "qwen3").
        parser_class: The parser class to register.
    """
    _REASONING_PARSERS[name] = parser_class


def get_parser(name: str) -> type[ReasoningParser]:
    """
    Get a reasoning parser class by name.

    Args:
        name: Name of the parser (e.g., "qwen3", "deepseek_r1").

    Returns:
        The parser class (not an instance).

    Raises:
        KeyError: If parser name is not found.
    """
    if name not in _REASONING_PARSERS:
        available = list(_REASONING_PARSERS.keys())
        raise KeyError(
            f"Reasoning parser '{name}' not found. Available parsers: {available}"
        )
    return _REASONING_PARSERS[name]


def list_parsers() -> list[str]:
    """
    List available parser names.

    Returns:
        List of registered parser names.
    """
    return list(_REASONING_PARSERS.keys())


def _register_builtin_parsers():
    """Register built-in parsers."""
    from .cohere_command_parser import CohereCommand4ReasoningParser
    from .deepseek_r1_parser import (
        DeepSeekR1DistillReasoningParser,
        DeepSeekR1ReasoningParser,
        VibeThinkerReasoningParser,
    )
    from .deepseek_v4_parser import (
        DeepSeekV4ReasoningParser,
        DeepSeekV41ReasoningParser,
    )
    from .gemma4_parser import Gemma4ReasoningParser
    from .glm4_parser import Glm4ReasoningParser
    from .glm5_parser import Glm5ReasoningParser
    from .gpt_oss_parser import GptOssReasoningParser
    from .harmony_parser import HarmonyReasoningParser
    from .hy3_parser import Hy3ReasoningParser
    from .inkling_parser import InklingReasoningParser
    from .k2_horizon_parser import K2HorizonReasoningParser
    from .minimax_parser import MiniMaxReasoningParser
    from .mistral_parser import MistralReasoningParser
    from .muse_parser import MuseReasoningParser
    from .qwen3_parser import Qwen3ReasoningParser
    from .ui_tars_parser import UiTarsReasoningParser

    register_parser("inkling", InklingReasoningParser)
    register_parser("gemma4", Gemma4ReasoningParser)
    from .raon_1_parser import RaonReasoningParser

    register_parser("raon_1", RaonReasoningParser)
    register_parser("qwen3", Qwen3ReasoningParser)
    # ``hy_v3`` — Tencent Hunyuan 3 suffix-tolerant ``<think:opensource>``
    # variant of qwen3. Aliased as ``hy3`` for CLI convenience.
    register_parser("hy_v3", Hy3ReasoningParser)
    from .hy4_parser import HyV4ReasoningParser

    register_parser("hy_v4", HyV4ReasoningParser)
    register_parser("hy3", Hy3ReasoningParser)
    register_parser("k2_horizon", K2HorizonReasoningParser)
    register_parser("deepseek_r1", DeepSeekR1ReasoningParser)
    register_parser("deepseek_r1_distill", DeepSeekR1DistillReasoningParser)
    register_parser("deepseek_v4", DeepSeekV4ReasoningParser)
    register_parser("deepseek_v41", DeepSeekV41ReasoningParser)
    # ``vibethinker`` — DeepSeek-R1 variant with a 1024-char no-tag
    # threshold (vs. 64) to accommodate VibeThinker's preamble-before-
    # ``<think>`` shape. See ``VibeThinkerReasoningParser`` docstring
    # for the 2026-06-17 live-test rationale (codex r2 P2).
    register_parser("vibethinker", VibeThinkerReasoningParser)
    register_parser("glm4", Glm4ReasoningParser)
    register_parser("glm5", Glm5ReasoningParser)
    register_parser("gpt_oss", GptOssReasoningParser)
    register_parser("harmony", HarmonyReasoningParser)
    register_parser("minimax", MiniMaxReasoningParser)
    register_parser("mistral", MistralReasoningParser)
    # ``muse`` — Meta Muse Glimmer recipient-routed channels
    # (``to=self`` -> reasoning). Pairs with the ``muse`` tool parser.
    register_parser("muse", MuseReasoningParser)
    # ``ui_tars`` — UI-TARS Thought:/Reflection: preamble splitter (no
    # ``<think>`` tags; labels are literal). Auto-wired by the ``ui-tars*``
    # regex in ``model_auto_config`` and by the alias entries in
    # ``aliases.json``.
    register_parser("ui_tars", UiTarsReasoningParser)
    # Canonical protocol name plus the legacy model-facing alias retained for
    # callers that configured the short name while North support was new.
    register_parser("cohere_command4", CohereCommand4ReasoningParser)
    register_parser("north", CohereCommand4ReasoningParser)


# Register built-in parsers on module load
_register_builtin_parsers()


__all__ = [
    # Base classes
    "ReasoningParser",
    "DeltaMessage",
    "BaseThinkingReasoningParser",
    "finalize_streaming_compat",
    "release_held_text",
    # Registry functions
    "register_parser",
    "get_parser",
    "list_parsers",
    # r5-D shared finalize-on-truncation helper
    "finalize_truncation",
]
