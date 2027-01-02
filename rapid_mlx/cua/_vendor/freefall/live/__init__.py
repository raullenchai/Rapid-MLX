"""Live mode: one always-on realtime session (voice + screen) that acts
through Freefall line commands. See the Live mode section of the README."""

from __future__ import annotations

import importlib

from ..config import split_spec
from .agent import LIVE_PROMPT, TOOLS, LiveAgent
from .base import PER_MINUTE, PRICES, LiveBackend, LiveEvent, Usage
from .resolve import Found, ProviderGrounder, Resolver, match_ax

__all__ = [
    "LIVE_PROMPT",
    "TOOLS",
    "LiveAgent",
    "LiveBackend",
    "LiveEvent",
    "Usage",
    "PRICES",
    "PER_MINUTE",
    "Found",
    "ProviderGrounder",
    "Resolver",
    "match_ax",
    "make_backend",
    "fallbacks",
    "DEFAULT_LIVE",
]

DEFAULT_LIVE = "gemini-live:gemini-live-1"
LIVE_VENDORS = {
    "gemini-live": "gemini",
    "gemini": "gemini",
    "gemini-duplex": "interactions",
    "openai-realtime": "openai",
    "realtime": "openai",
    "openai": "openai",
    "qwen": "qwen",
    "qwen-omni": "qwen",
    "dashscope": "qwen",
    "fake": "fake",
}


def make_backend(spec: str | None, config, *, speak: bool = False, **kw) -> LiveBackend:
    vendor, model = split_spec(spec or DEFAULT_LIVE)
    mod = LIVE_VENDORS.get(vendor)
    if mod is None:
        raise ValueError(f"unknown live provider {vendor!r}; known: {', '.join(sorted(LIVE_VENDORS))}")
    module = importlib.import_module(f"{__name__}.{mod}")
    # Only the OpenAI-compatible backends negotiate voice output on connect.
    if mod in ("openai", "qwen"):
        kw["speak"] = speak
    return module.create(model, config, **kw)


# When the chosen Live model cannot connect (quota, model not served), the
# brain tries the next one from the same company and protocol family. Never
# another company: the app named this one to the user before Live started.
FALLBACKS: dict[tuple[str, str], tuple[str, ...]] = {
    ("gemini", "gemini-live-1"): ("gemini-live:gemini-4-live",),
    ("interactions", "gemini-live-duplex-1"): ("gemini-live:gemini-live-1", "gemini-live:gemini-4-live"),
}


def fallbacks(spec: str | None) -> tuple[str, ...]:
    """Specs to try, in order, after `spec` fails to connect."""
    vendor, model = split_spec(spec or DEFAULT_LIVE)
    return FALLBACKS.get((LIVE_VENDORS.get(vendor, ""), model), ())
