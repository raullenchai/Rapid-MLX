"""One record per model request, for the app's activity log (`model.call`).

Counts and names only: which model got the request, how many screenshots
went with it, the tokens, and the dollars. Never the prompt, the reply, typed
text or screen text; every string is a short name, cut to MAX_TEXT.

Dollars come from the provider's own bill for the request (OpenRouter's
`usage.cost`), or are 0 for a model that runs on this computer or a scripted
fake. Anything else is `None` ("price unknown"), never an estimate, and
`billing` says which of these it is, so the app can tell free from unknown.
"""

from __future__ import annotations

from typing import Any, Iterable

# The longest string a record carries. Model ids are well under it.
MAX_TEXT = 64

# Who writes the requests: the planner loop today; the decider and helper
# calls are labelled apart so the log never suggests only the planner saw
# the screen.
SOURCES = ("planner", "decider", "helper")

# Run on this computer, so a request costs nothing: Ollama, LM Studio.
LOCAL_VENDORS = frozenset({"ollama", "lmstudio"})
# Scripted planners with no model behind them.
FAKE_VENDORS = frozenset({"fake", "demo", "scripted"})
# Billed as a subscription, not per request (the ChatGPT plan).
PLAN_VENDORS = frozenset({"chatgpt", "codex"})


def _short(s: Any) -> str:
    return str(s)[:MAX_TEXT]


def split_name(name: str) -> tuple[str, str]:
    """`openrouter:google/gemini-3.1-flash-lite` -> (openrouter, google/gemini-3.1-flash-lite)."""
    vendor, _, model = str(name).partition(":")
    return vendor, model


def _count(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def cost(vendor: str, timing: Any) -> tuple[float | None, str]:
    """(dollars, billing) for one request: billing is reported, local, fake, plan or unknown."""
    reported = getattr(timing, "cost_usd", None)
    if isinstance(reported, (int, float)) and not isinstance(reported, bool) and reported >= 0:
        return float(reported), "reported"
    if vendor in LOCAL_VENDORS:
        return 0.0, "local"
    if vendor in FAKE_VENDORS:
        return 0.0, "fake"
    if vendor in PLAN_VENDORS:
        return None, "plan"
    return None, "unknown"


def model_call(
    *,
    source: str,
    provider_name: str,
    timing: Any,
    images: int,
    task_id: Any = None,
    turn: int | None = None,
    cmd_ids: Iterable[str] = (),
) -> dict:
    """The `model.call` payload for one request (docs/PROTOCOL.md)."""
    if source not in SOURCES:
        raise ValueError(f"unknown model call source {source!r}")
    vendor, model = split_name(provider_name)
    usd, billing = cost(vendor, timing)
    return {
        "task_id": None if task_id is None else _short(task_id),
        "source": source,
        "provider": _short(vendor),
        "model": _short(model),
        "turn": turn,
        # Screenshots that went with the request. In Private mode these are
        # crops of the shared app: still the screen, still counted.
        "images": max(0, int(images)),
        "input_tokens": _count(getattr(timing, "input_tokens", None)),
        "output_tokens": _count(getattr(timing, "output_tokens", None)),
        "usd": usd,
        "billing": billing,
        "cmd_ids": [_short(c) for c in cmd_ids],
    }
