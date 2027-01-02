"""Decider registry.

Specs:
  local                          offline heuristics (default, no network)
  openai:gpt-6-luna              OpenAI Decisions API
  gemini-decision[:<model>]      Google Gemini Decisions API (gemini-decision-2
                                 by default, or gemini-decision-1); also
                                 spelled gemini:gemini-decision-2
  structured:<provider spec>     JSON answers from any provider, e.g.
                                 structured:openrouter:google/gemini-2.5-flash
  jev[:<model>]                  TypeSafe Jev (optional)
  jev:openrouter:<model>         Jev through OpenRouter's Decisions API,
                                 e.g. jev:openrouter:typesafe/jev-1.14
  split:<done spec>|<other spec>  the done check (step_done) to one decider,
                                 every other question to another (optional)
  liquid[:<model>]               Liquid d1 decisions (optional, d1.2 by default;
                                 LIQUID_API_KEY)
  nemotron[:<model>]             NVIDIA Nemotron 3.5 Decision on your own
                                 vLLM or SGLang server (text only, no key)
"""

from __future__ import annotations

import importlib

from ..config import Config, ConfigError, split_spec
from ..providers import instantiate
from .base import Answer, Decider, Question

__all__ = ["get_decider", "Answer", "Decider", "Question", "DECIDERS"]

DECIDERS: dict[str, str] = {
    "local": "local",
    "heuristic": "local",
    "none": "local",
    "fake": "fake",
    "openai": "openai_decisions",
    "openai-decisions": "openai_decisions",
    "decisions": "openai_decisions",
    "gemini-decision": "gemini_decisions",
    # gemini:gemini-decision-2, spelled like openai:gpt-6-luna (public #1564, VIKSIT-GARG).
    "gemini": "gemini_decisions",
    "structured": "structured",
    "jev": "jev",
    "typesafe": "jev",
    "nemotron": "nemotron",
    "liquid": "liquid",
    "split": "split",
}


def get_decider(spec: str, config: Config | None = None) -> Decider:
    config = config or Config()
    kind, rest = split_spec(spec)
    mod_name = DECIDERS.get(kind)
    if mod_name is None:
        raise ConfigError(f"unknown decider {kind!r}; known: {', '.join(sorted(DECIDERS))}")
    try:
        module = importlib.import_module(f"{__name__}.{mod_name}")
    except ModuleNotFoundError as exc:
        raise ConfigError(f"decider {kind!r} is not available in this build ({exc.name})") from exc
    return instantiate(module, "Decider", rest, config)
