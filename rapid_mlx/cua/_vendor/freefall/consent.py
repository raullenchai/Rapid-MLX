"""First-run whole-screen sharing consent for the CLI (`freefall run`).

Before `freefall run` captures or sends any real screenshot to a model, the user sees
plainly that Freefall shares the whole screen (not just one page or window) and
must explicitly confirm to keep going. Acceptance is persisted per provider/model,
destination origin (for self-hosted servers), and consent scope in
`<data_dir>/cli-consent.json` so returning users are not nagged on every command
unless the provider, destination server, or scope changes.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

from .config import Config, _is_loopback, split_spec
from .private_dir import make_private_dir
from .safety.egress import SELF_HOSTED, _ollama_cloud, is_local
from .safety.terminal import ask_line

CONSENT_SCOPE = 2
CONSENT_FILE = "cli-consent.json"

PRIVATE_MODE_NOTE = (
    "Single-app Private mode is available in the Freefall app (Settings > Privacy); multi-app tasks need whole screen."
)
KEEP_GOING_PROMPT = "Share whole screen & keep going? [y/N] "

_VENDOR_LABELS: dict[str, str] = {
    "openrouter": "OpenRouter",
    "openai": "OpenAI",
    "openai-responses": "OpenAI",
    "chatgpt": "OpenAI",
    "codex": "OpenAI",
    "anthropic": "Anthropic",
    "gemini": "Google",
    "google": "Google",
    "gemini-computer-use": "Google",
    "deepseek": "DeepSeek",
    "vercel": "Vercel",
    "ollama": "Ollama",
    "lmstudio": "LM Studio",
    "vllm": "vLLM",
    "nemotron": "Nemotron",
    "openai-compatible": "OpenAI-compatible",
}


def _configured_base_url(cfg: Config, vendor: str) -> str:
    try:
        url = cfg.base_url(vendor)
    except ValueError:
        url = cfg.base_url_unchecked(vendor)
    if not url and vendor == "nemotron":
        return "http://127.0.0.1:8000/v1"
    return url


def _normalized_origin(cfg: Config, vendor: str) -> str:
    """Canonical destination tag for a self-hosted vendor: 'local' when loopback,
    otherwise the normalized scheme://host[:port][/path] with credentials stripped."""
    url = _configured_base_url(cfg, vendor).strip()
    if not url:
        return "unknown"
    parsed = urlsplit(url)
    host = parsed.hostname
    if host and _is_loopback(host):
        return "local"
    if host:
        scheme = (parsed.scheme or "http").lower()
        netloc = f"[{host}]" if ":" in host else host
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port is not None:
            netloc = f"{netloc}:{port}"
        path = parsed.path.rstrip("/")
        return f"{scheme}://{netloc}{path}"
    return f"unparsed:{url.lower()}"


def _remote_host(cfg: Config, vendor: str) -> str | None:
    """Hostname of a non-loopback self-hosted server, or None when loopback."""
    url = _configured_base_url(cfg, vendor).strip()
    if not url:
        return None
    host = urlsplit(url).hostname
    if host:
        return None if _is_loopback(host) else host
    return url


def _decider_is_local(spec: str, cfg: Config) -> bool:
    vendor, rest = split_spec(spec)
    if vendor == "split":
        halves = [h.strip() for h in rest.split("|") if h.strip()]
        return bool(halves) and all(is_local("decider", half, cfg) for half in halves)
    return is_local("decider", spec, cfg)


def _spec_consent_part(kind: str, spec: str, cfg: Config) -> str:
    raw = spec.strip().lower()
    vendor, rest = split_spec(raw)
    if kind == "decider" and vendor == "split":
        parts = [
            _spec_consent_part("decider", half, cfg)
            for half in (h.strip() for h in rest.split("|"))
            if half and not is_local("decider", half, cfg)
        ]
        return "split:" + "|".join(parts)
    if kind == "decider" and vendor == "structured":
        return f"structured:{_spec_consent_part('provider', rest, cfg)}"
    if vendor in SELF_HOSTED:
        origin = "ollama-cloud" if _ollama_cloud(raw) else _normalized_origin(cfg, vendor)
        return f"{raw}@{origin}"
    return raw


def provider_target(provider_spec: str, cfg: Config | None = None) -> str:
    """Human-readable `<provider / model>` label for consent and live status lines."""
    vendor, model = split_spec(provider_spec)
    label = _VENDOR_LABELS.get(vendor, vendor or "unknown")
    if _ollama_cloud(provider_spec):
        return f"Ollama's cloud / {model}" if model else "Ollama's cloud"
    if vendor in SELF_HOSTED and cfg is not None and not is_local("provider", provider_spec, cfg):
        host = _remote_host(cfg, vendor)
        server = f"the {label} server at {host}" if host else f"the {label} server"
        return f"{server} / {model}" if model else server
    if model:
        return f"{label} / {model}"
    return label


def consent_key(provider_spec: str, cfg: Config) -> str:
    """Canonical key stored in cli-consent.json for this provider/model setup."""
    key = _spec_consent_part("provider", provider_spec, cfg)
    if cfg.decider and not _decider_is_local(cfg.decider, cfg):
        decider_part = _spec_consent_part("decider", cfg.decider, cfg)
        return f"{key}|decider={decider_part}"
    return key


def whole_screen_disclosure(provider_spec: str, cfg: Config) -> str:
    """Plain whole-screen disclosure sentence naming the active provider/model."""
    target = provider_target(provider_spec, cfg)
    if is_local("provider", provider_spec, cfg):
        return (
            f"Freefall sees your whole screen — not just one page or window — "
            f"on this computer only ({target}) so it can work across apps."
        )
    return (
        f"Freefall sees your whole screen — not just one page or window — "
        f"and sends screenshots to {target} so it can work across apps."
    )


def live_sharing_line(provider_spec: str, cfg: Config) -> str:
    """Live indicator line printed by the CLI while whole-screen sharing is active."""
    return f"sharing: whole screen -> {provider_target(provider_spec, cfg)} (Esc twice or Ctrl+C to stop)"


def is_yes_answer(answer: str) -> bool:
    """True only for an explicit confirmation to keep going."""
    return answer.strip().lower() in {"y", "yes", "keep going"}


def consent_path(cfg: Config) -> Path:
    return Path(cfg.data_dir).expanduser() / CONSENT_FILE


def load_consent(path: Path) -> tuple[set[str] | None, int]:
    """Return `(accepted_keys, scope)`, or `(None, 0)` when missing or unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, 0
    if not isinstance(data, dict):
        return None, 0
    raw_accepted = data.get("accepted")
    raw_scope = data.get("scope", 1)
    if not isinstance(raw_accepted, list) or not all(isinstance(x, str) for x in raw_accepted):
        return None, 0
    if isinstance(raw_scope, bool) or not isinstance(raw_scope, int):
        return None, 0
    return set(raw_accepted), raw_scope


def save_consent(path: Path, accepted: set[str], scope: int = CONSENT_SCOPE) -> None:
    make_private_dir(path.parent)
    payload = json.dumps({"scope": scope, "accepted": sorted(accepted)}, indent=2) + "\n"
    path.write_text(payload, encoding="utf-8")
    if sys.platform != "win32":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def is_accepted(path: Path, key: str) -> bool:
    accepted, scope = load_consent(path)
    return accepted is not None and scope >= CONSENT_SCOPE and key in accepted


def ensure_whole_screen_consent(
    provider_spec: str,
    cfg: Config,
    *,
    accept: bool = False,
    ask: Callable[[str], str] | None = None,
    emit: Callable[[str], None] = print,
) -> tuple[bool, str]:
    """Ensure the user explicitly confirmed whole-screen sharing before capture starts.

    Returns `(allowed, source)` where `source` explains how the decision was made.
    Scripted `fake` providers send no screenshots and skip the prompt.
    """
    vendor, _ = split_spec(provider_spec)
    if vendor == "fake":
        return True, "scripted"

    path = consent_path(cfg)
    key = consent_key(provider_spec, cfg)
    accepted, scope = load_consent(path)
    if accepted is not None and scope >= CONSENT_SCOPE and key in accepted:
        return True, "already-accepted"

    prior = accepted if (accepted is not None and scope >= CONSENT_SCOPE) else set()

    if accept:
        updated = prior | {key}
        save_consent(path, updated, CONSENT_SCOPE)
        return True, "flag"

    emit(whole_screen_disclosure(provider_spec, cfg))
    emit(PRIVATE_MODE_NOTE)
    if accepted is not None:
        if scope < CONSENT_SCOPE:
            emit("Screen-sharing disclosure scope changed since you last agreed.")
        else:
            emit(f"Provider changed since you last agreed: {provider_target(provider_spec, cfg)} is new.")

    prompt_fn = ask or ask_line
    try:
        answer = prompt_fn(KEEP_GOING_PROMPT)
    except EOFError:
        emit(
            "aborted: whole-screen sharing needs confirmation in a terminal "
            "(or pass --accept-whole-screen); no screenshots were captured or sent."
        )
        return False, "no-terminal"
    except Exception as exc:
        emit(f"aborted: could not read confirmation ({exc}); no screenshots were captured or sent.")
        return False, "error"

    if not is_yes_answer(answer):
        emit("aborted: whole-screen sharing not confirmed; no screenshots were captured or sent.")
        return False, "declined"

    updated = prior | {key}
    save_consent(path, updated, CONSENT_SCOPE)
    return True, "prompt"
