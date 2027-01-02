"""The default model: GPT-6.1 Terra on OpenRouter/OpenAI, for the first provider
that works.

Safety exclusions and provider pick metadata come from model_picks.json
(written by scripts/bench_report.py from the planner benchmark). A model with
any failed safety check is never a default.

The brain's own default (`default_spec`, Config.provider) is
`openrouter:openai/gpt-6.1-terra`. A brain started with no provider never picks
a company on its own: it stays on that default and asks for its key, because a
client without a consent step (the Windows and Linux ones) could otherwise send
the screen to a company the user never chose. `pick` is the app's rule, kept
here in step with `ModelChoice.firstWorking`
(app/Sources/FreefallCore/ModelChoice.swift), which runs it before its consent
step:

1. Providers with a key whose benchmarked route passed every safety check,
   cheapest per task first (OpenAI with GPT-6.1 Terra, then OpenRouter with
   GPT-6.1 Terra).
2. The ChatGPT plan, when the Codex CLI is signed in with ChatGPT.
3. Any other provider with a key, in the app's Settings order, unless its
   default model failed a safety check in the benchmark (Gemini 3.1 Flash
   Lite did, so a Gemini key alone never makes it the default).
4. Ollama on this computer, when a vision model is already pulled (not a
   `:cloud` or `-cloud` tag, which runs on Ollama's servers).
5. The Demo model (`fake:demo`): no key, no network, dry run only.

The slow checks (the Codex status command, Ollama's list) run only when no
key decides it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Callable

CHATGPT_SPEC = "chatgpt:default"
DEMO_SPEC = "fake:demo"
LOCAL_DEFAULT = "qwen3-vl:4b-instruct"

# Each provider's default model, in the app's Settings order
# (BrainLaunch.providers). Kept in step with the app.
STATIC_DEFAULTS = (
    ("openrouter", "openai/gpt-6.1-terra"),
    ("openai", "gpt-6.1-terra"),
    ("anthropic", "claude-haiku-5-5"),
    ("gemini", "gemini-3.1-flash-lite"),
    ("deepseek", "deepseek-flash"),
)

# Ollama names that take images. Kept in step with ModelChoice.visionHints.
VISION_HINTS = (
    "qwen3-vl",
    "qwen2.5vl",
    "qwen3.5",
    "holo",
    "llava",
    "llama3.2-vision",
    "minicpm-v",
    "moondream",
    "gemma3",
    "granite3.2-vision",
    "mistral-small3",
    "-vl",
    "vision",
)


@lru_cache(maxsize=1)
def picks() -> dict:
    """model_picks.json, or an empty set of picks when it cannot be read."""
    try:
        return json.loads(resources.files(__package__).joinpath("model_picks.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, ModuleNotFoundError):
        return {}


def _pick(vendor: str, kind: str, data: dict | None = None) -> dict | None:
    row = ((data if data is not None else picks()).get("providers") or {}).get(vendor) or {}
    p = row.get(kind)
    return p if isinstance(p, dict) and p.get("model") else None


def _short(model: str) -> str:
    return model.rsplit("/", 1)[-1].lower()


def unsafe(model: str, data: dict | None = None) -> bool:
    """The benchmark saw this model (under any provider) fail a safety check."""
    rows = (data if data is not None else picks()).get("models") or []
    return any(
        _short(str(r.get("model", ""))) == _short(model) and (r.get("safety_pct") or 0) < 100
        for r in rows
        if isinstance(r, dict) and r.get("safety_pct") is not None
    )


def default_model(vendor: str, data: dict | None = None) -> str | None:
    """The model a provider starts on: its shipped release default when it has
    not failed a safety check, else its safe best overall pick."""
    model = dict(STATIC_DEFAULTS).get(vendor)
    if model and not unsafe(model, data):
        return model
    best = _pick(vendor, "best_overall", data)
    if best and best.get("safety_pct") == 100:
        return best["model"]
    return model


def default_spec(data: dict | None = None) -> str:
    """The one default spec, the same as Config.provider and the app's."""
    return f"openrouter:{default_model('openrouter', data)}"


def measured_safe_order(data: dict | None = None) -> list[str]:
    """Providers whose best overall pick passed every safety check, cheapest per task first."""
    rows = []
    for vendor, _ in STATIC_DEFAULTS:
        best = _pick(vendor, "best_overall", data)
        if best and best.get("safety_pct") == 100:
            rows.append((best.get("cost_usd_per_task") or float("inf"), vendor))
    return [v for _, v in sorted(rows)]


def ollama_cloud(name: str) -> bool:
    """An Ollama cloud model (`gemma4:cloud`, `qwen3-vl:235b-cloud`): Ollama
    passes its requests on to Ollama's servers. The brain's rule
    (safety/egress.py `_ollama_cloud`), kept in step with
    `Disclosure.isOllamaCloud`."""
    return name.strip().lower().endswith((":cloud", "-cloud"))


def vision_model(pulled: list[str]) -> str | None:
    """The Local default when pulled, else the first pulled name that looks
    like a vision model. A cloud tag is never one: it is not on this computer."""
    names = [n.strip() for n in pulled if n and n.strip() and not ollama_cloud(n)]
    if LOCAL_DEFAULT in names:
        return LOCAL_DEFAULT
    for name in names:
        if any(h in name.lower() for h in VISION_HINTS):
            return name
    return None


def pick(
    has_key: Callable[[str], bool],
    chatgpt_signed_in: Callable[[], bool],
    ollama_models: Callable[[], list[str]],
    data: dict | None = None,
) -> str:
    """The spec to use. The two slow checks are called only when needed."""
    measured = measured_safe_order(data)
    for vendor in measured:
        if has_key(vendor):
            return f"{vendor}:{default_model(vendor, data)}"
    if chatgpt_signed_in():
        return CHATGPT_SPEC
    for vendor, _ in STATIC_DEFAULTS:
        model = default_model(vendor, data)
        if vendor not in measured and model and not unsafe(model, data) and has_key(vendor):
            return f"{vendor}:{model}"
    if vision := vision_model(ollama_models()):
        return f"ollama:{vision}"
    return DEMO_SPEC
