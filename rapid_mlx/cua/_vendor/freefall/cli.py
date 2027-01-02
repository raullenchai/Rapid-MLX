"""freefall run | doctor | replay | bench | serve | mcp | update"""

from __future__ import annotations

import argparse
import asyncio
import errno
import json
import os
import shutil
import socket
import sys
import textwrap
import time
from contextlib import aclosing, suppress
from pathlib import Path
from typing import TextIO

from . import __version__, app_status
from .config import Config, ConfigError, gate_profile_notice, load_config, read_back_flags, split_spec
from .platforms import THIS_COMPUTER
from .redact import describe_error, redact

DEFAULT_PING_MODELS = {
    "openai": "openai:gpt-6-luna",
    "anthropic": "anthropic:claude-haiku-5-5",
    "gemini": "gemini:gemini-3.1-flash-lite",
    "openrouter": "openrouter:google/gemini-3.1-flash-lite",
    "deepseek": "deepseek:deepseek-flash",
}


# --------------------------------------------------------------------- helpers
# The narrowest terminal the report still reads on. Below this the wrap is
# tighter than a sentence, and a hanging indent costs more than it gives.
_REPORT_MIN_WIDTH = 24


def report_width() -> int:
    """How wide to print: COLUMNS when the shell sets it, the terminal's own
    width when it has one, 80 when there is nothing to ask (a pipe, a log)."""
    try:
        columns = shutil.get_terminal_size((80, 24)).columns
    except (OSError, ValueError):
        columns = 80
    return max(_REPORT_MIN_WIDTH, columns)


def report_lines(text: str, first: str = "", rest: str | None = None) -> list[str]:
    """`text` broken into lines that fit the terminal, with the continuation
    indented under `first`. A numbered fix keeps its number on the first line
    and its words under each other, instead of running back to the margin and
    losing the list on a narrow window."""
    width = report_width()
    if first.strip() and len(first) > width - 8:
        # The columns in front of the text are already wider than the window:
        # put the text under them instead of letting it hang off the edge.
        indent = "    "
        return [first.rstrip()] + textwrap.wrap(
            text,
            width=width,
            initial_indent=indent,
            subsequent_indent=indent,
            break_long_words=False,
            break_on_hyphens=False,
        )
    out = textwrap.wrap(
        text,
        width=width,
        initial_indent=first,
        subsequent_indent=rest if rest is not None else " " * len(first),
        break_long_words=False,
        break_on_hyphens=False,
    )
    return out or [first]


def print_report(text: str, first: str = "", rest: str | None = None) -> None:
    for line in report_lines(text, first, rest):
        print(line)


def _apply_key_envs(cfg: Config, pairs: list[str] | None) -> None:
    for pair in pairs or []:
        vendor, sep, env = pair.partition("=")
        if not sep or not env:
            raise SystemExit(f"--key-env expects VENDOR=ENV_NAME, got {pair!r}")
        cfg.set_key_env(vendor.strip().lower(), env.strip())


def _config_from_args(args) -> Config:
    overrides = {
        "provider": getattr(args, "provider", None),
        "escalate_model": getattr(args, "escalate_model", None),
        "planner_tools": getattr(args, "planner_tools", None),
        "decider": getattr(args, "decider", None),
        "max_turns": getattr(args, "max_turns", None),
        "fps": getattr(args, "fps", None),
        "display": getattr(args, "display", None),
        "stt": getattr(args, "stt", None),
        "stt_language": getattr(args, "stt_language", None),
        "voice_hangover": getattr(args, "voice_hangover", None),
        "runs_dir": getattr(args, "runs_dir", None),
        "pointer": getattr(args, "pointer", None),
    }
    extra = {"app_provider": args.app_provider} if getattr(args, "app_provider", None) else {}
    cfg = load_config(getattr(args, "config", None), overrides, **extra)
    from .audio.languages import normalize_language

    try:
        cfg.stt_language = normalize_language(cfg.stt_language)
    except ValueError as exc:
        if getattr(args, "stt_language", None) is None:
            raise ConfigError(f"stt_language (check FREEFALL_STT_LANGUAGE or the config file): {exc}") from None
        raise SystemExit(str(exc)) from None
    if getattr(args, "exclude_app", None):
        cfg.exclude_bundle_ids = list(cfg.exclude_bundle_ids) + list(args.exclude_app)
    _apply_key_envs(cfg, getattr(args, "key_env", None))
    return cfg


def _key_vendor(spec: str) -> str | None:
    """The vendor whose key a spec needs (None = no key needed)."""
    vendor, rest = split_spec(spec)
    if vendor in {
        "local",
        "heuristic",
        "none",
        "fake",
        "off",  # push to talk turned off (audio/stt.py OffSTT)
        "nemotron",
        "ollama",
        "lmstudio",
        "vllm",
        "openai-compatible",
        "whisper-local",
        "chatgpt",
        "codex",
        "parakeet",
        "canary",
        "whisper",
    }:
        return None
    if vendor == "structured":
        return _key_vendor(rest)
    if vendor == "split":
        # split:<done spec>|<other spec>: the first half that needs a key
        # names it here; _vendor_has_key checks both halves.
        return next((v for half in rest.split("|") if (v := _key_vendor(half))), None)
    if vendor in {"jev", "typesafe"} and rest.startswith("openrouter:"):
        return "openrouter"
    return {
        "openai-decisions": "openai",
        "decisions": "openai",
        "jev": "typesafe",
        "gemini-decision": "gemini",
        "claude": "anthropic",
        "google": "gemini",
        "gemini-live": "gemini",
        "gemini-duplex": "gemini",
        "gemini-computer-use": "gemini",
        "openai-responses": "openai",
        "openai-realtime": "openai",
        "realtime": "openai",
        "qwen": "dashscope",
        "qwen-omni": "dashscope",
    }.get(vendor, vendor)


def _key_vendors(spec: str) -> list[str]:
    """Every vendor whose key `spec` needs, in order, each once ([] = none).
    One for most specs; split:<done spec>|<other spec> needs each half's."""
    vendor, rest = split_spec(spec)
    if vendor == "split":
        out: list[str] = []
        for half in rest.split("|"):
            out += [v for v in _key_vendors(half) if v not in out]
        return out
    key_vendor = _key_vendor(spec)
    return [] if key_vendor is None else [key_vendor]


def _vendor_has_key(cfg: Config, spec: str) -> bool:
    return all(cfg.api_key(v) is not None for v in _key_vendors(spec))


def _missing_key_envs(cfg: Config, spec: str) -> list[str]:
    """The variable each key `spec` needs and lacks reads, each once."""
    envs: list[str] = []
    for vendor in _key_vendors(spec):
        if cfg.api_key(vendor) is None:
            env = (cfg.key_envs.get(vendor) or [KEY_ENV_FOR.get(vendor, "OPENAI_API_KEY")])[0]
            if env not in envs:
                envs.append(env)
    return envs


# ---------------------------------------------------------------------- doctor
def _perm_checks_windows() -> list[tuple[str, str, str]]:
    """Windows has no TCC-style permission prompts; report what applies."""
    rows = []
    try:
        import ctypes

        elevated = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        elevated = False
    try:
        import mss

        # The backend needs mss.MSS, but doctor must not open a capture session.
        available = callable(getattr(mss, "MSS", None))
    except Exception:
        available = False
    if available:
        rows.append(("Screen capture", "ok", "mss available (no permission prompt on Windows)"))
    else:
        rows.append(("Screen capture", "MISSING", "mss unavailable"))
    rows.append(
        (
            "Input injection",
            "ok" if elevated else "limited",
            "--live" + ("" if elevated else " (elevated targets need running as administrator)"),
        )
    )
    try:
        import sounddevice
    except ImportError:
        rows.append(("Microphone", "not checked", "--voice needs pip install 'freefall[voice]'"))
    except Exception:  # PortAudio missing or broken; doctor must still finish.
        rows.append(("Microphone", "unavailable", "--voice could not load PortAudio"))
    else:
        try:
            # Query the same format as mic_chunks without starting a recording.
            _call_with_timeout(
                lambda: sounddevice.check_input_settings(samplerate=16000, channels=1, dtype="int16"),
                _MIC_QUERY_TIMEOUT_S,
            )
        except TimeoutError:
            rows.append(
                (
                    "Microphone",
                    "unverified",
                    f"--voice: the default input did not answer the 16 kHz mono PCM16 query"
                    f" within {_MIC_QUERY_TIMEOUT_S:g} s (audio driver stuck?)",
                )
            )
        except Exception:
            rows.append(("Microphone", "unavailable", "--voice needs a default input supporting 16 kHz mono PCM16"))
        else:
            rows.append(("Microphone", "ok", "--voice (default input supports 16 kHz mono PCM16)"))
    return rows


# A stuck audio driver can block PortAudio's format query forever; doctor gives up after this.
_MIC_QUERY_TIMEOUT_S = 5.0


def _call_with_timeout(fn, timeout_s: float) -> None:
    """Run fn on a daemon thread; raise TimeoutError if it has not returned in time.

    A hung C call cannot be cancelled, so the thread is left behind; being a daemon,
    it does not keep the process alive. An exception raised by fn is re-raised here.
    """
    import threading

    done = threading.Event()
    failure: list[BaseException] = []

    def run() -> None:
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - handed back to the caller
            failure.append(exc)
        finally:
            done.set()

    threading.Thread(target=run, name="doctor-mic-query", daemon=True).start()
    if not done.wait(timeout_s):
        raise TimeoutError(f"no answer within {timeout_s:g} s")
    if failure:
        raise failure[0]


def _perm_checks_macos() -> list[tuple[str, str, str]]:
    rows = []
    try:
        import Quartz as Q

        rows.append(("Screen Recording", "ok" if Q.CGPreflightScreenCaptureAccess() else "MISSING", "capture"))
        rows.append(
            (
                "Input Monitoring",
                "ok" if Q.CGPreflightListenEventAccess() else "MISSING",
                "user-input interrupt, Esc x2",
            )
        )
        rows.append(("Post events", "ok" if Q.CGPreflightPostEventAccess() else "MISSING", "--live injection"))
    except Exception as exc:
        rows.append(("Quartz", f"ERROR {exc}", ""))
    from .act.ax import is_trusted

    rows.append(("Accessibility", "ok" if is_trusted() else "MISSING", "AX inspect, --live injection"))
    try:
        import AVFoundation as AV

        status = AV.AVCaptureDevice.authorizationStatusForMediaType_(AV.AVMediaTypeAudio)
        names = {0: "not asked yet", 1: "restricted", 2: "DENIED", 3: "ok"}
        rows.append(("Microphone", names.get(int(status), str(status)), "--voice"))
    except Exception as exc:
        rows.append(("Microphone", f"unknown ({type(exc).__name__})", "--voice"))
    return rows


def _perm_checks() -> list[tuple[str, str, str]]:
    if sys.platform == "win32":
        return _perm_checks_windows()
    return _perm_checks_macos()


def _ping_specs(cfg: Config) -> list[str]:
    from .providers import VENDORS

    # Match adapters, not keys: Gemini Live shares a key with the text adapter.
    selected, _ = split_spec(cfg.provider)
    specs = [
        cfg.provider if VENDORS.get(selected) == VENDORS[vendor] else default
        for vendor, default in DEFAULT_PING_MODELS.items()
        if cfg.api_key(vendor)
    ]
    # The gateway has no default model. Only ping the one the user selected.
    if selected == "vercel" and cfg.api_key(selected):
        specs.append(cfg.provider)
    return specs


# A ping waits this long for each piece of the reply, not the 60 s read
# timeout of a real request: a dead or stalled provider should fail doctor fast.
PING_TIMEOUT_S = 5.0


async def _ping(spec: str, cfg: Config) -> tuple[bool, str]:
    from .providers import get_provider
    from .providers.base import Message

    try:
        p = get_provider(spec, cfg)
        t0 = time.perf_counter()
        first = None
        text = ""
        # Some servers charge hidden reasoning against the same output limit.
        budget = 512
        chunks = aiter(p.stream([Message("user", "Reply with the single word: ok")], max_tokens=budget))
        try:
            while True:
                try:
                    # asyncio.timeout, not wait_for (tests/test_no_wait_for.py).
                    async with asyncio.timeout(PING_TIMEOUT_S):
                        chunk = await anext(chunks)
                except StopAsyncIteration:
                    break
                if first is None:
                    first = (time.perf_counter() - t0) * 1000
                text += chunk
        except TimeoutError:
            return False, f"FAIL no answer within {PING_TIMEOUT_S:g} s"
        finally:
            # Close the provider's stream (and its HTTP response) whether it ended, failed or stalled.
            # Bounded too: a stream whose cleanup hangs must not hang doctor.
            close = getattr(chunks, "aclose", None)
            if close is not None:
                try:
                    async with asyncio.timeout(PING_TIMEOUT_S):
                        await close()
                except TimeoutError:
                    pass
        total = (time.perf_counter() - t0) * 1000
        if not text.strip():
            return False, f"FAIL no text returned within the {budget}-token ping limit"
        return True, f"ok  first token {first or 0:.0f} ms, total {total:.0f} ms, reply {text.strip()[:20]!r}"
    except Exception as exc:
        # Scrubbed before it is cut (describe_error): a URL token or key in the error never prints.
        return False, f"FAIL {describe_error(exc, 160)}"


def _is_loopback(url: str) -> bool:
    import ipaddress
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").strip().lower()
    if host in {"localhost", "::1"} or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


OLLAMA_MODEL_NOT_LISTED = " (configured model not listed)"


def _ollama_model_name(model: str) -> str:
    """Compare Ollama names with the same default host, namespace and tag."""
    model = model.lower().removeprefix("https://").removeprefix("http://")
    parts = model.rsplit("/", 2)
    if len(parts) == 1:
        parts.insert(0, "library")
    if len(parts) == 2:
        parts.insert(0, "registry.ollama.ai")
    if ":" not in parts[-1]:
        parts[-1] += ":latest"
    return "/".join(parts)


def _local_server_status(r, url: str, *, ollama_model: str = "") -> str:
    if r.status_code != 200:
        return f"HTTP {r.status_code} ({url})"
    try:
        payload = r.json()
    except Exception:
        return f"unexpected response ({url})"
    if not isinstance(payload, dict) or "data" not in payload:
        return f"unexpected response ({url})"
    data = payload["data"]
    if data is None:
        return f"reachable at {url} (0 models)"
    if not isinstance(data, list):
        return f"unexpected response ({url})"
    count = sum(1 for row in data if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"].strip())
    status = f"reachable at {url} ({count} models)"
    if ollama_model and data and all(isinstance(item, dict) and isinstance(item.get("id"), str) for item in data):
        if _ollama_model_name(ollama_model) not in {_ollama_model_name(item["id"]) for item in data}:
            status += OLLAMA_MODEL_NOT_LISTED
    return status


async def _local_servers(cfg: Config, transport=None) -> list[tuple[str, str]]:
    import httpx

    out = []
    selected_vendor, selected_model = split_spec(cfg.provider)
    # Ollama may serve cloud models that do not appear in the local list.
    tag = selected_model.rsplit("/", 1)[-1].partition(":")[2].lower()
    local_ollama_model = selected_model if tag != "cloud" and not tag.endswith("-cloud") else ""
    # Loopback servers skip HTTP(S)_PROXY: a proxy cannot reach this Mac's localhost.
    # A closed local port still fails in 0.5 s, but a running server gets 5 s
    # to send its model list: Ollama with ~200 models takes over 2 s (public
    # #1838). A configured remote address keeps the 0.5 s limit.
    local_timeout = httpx.Timeout(5.0, connect=0.5)
    async with (
        httpx.AsyncClient(timeout=local_timeout, trust_env=False, transport=transport) as local_c,
        httpx.AsyncClient(timeout=0.5, transport=transport) as remote_c,
    ):
        for vendor in ("ollama", "lmstudio", "vllm"):
            try:
                url = cfg.base_url(vendor)
            except ValueError as exc:
                out.append((vendor, f"misconfigured: {exc}"))
                continue
            loopback = _is_loopback(url)
            c = local_c if loopback else remote_c
            model = local_ollama_model if loopback and vendor == selected_vendor == "ollama" else ""
            # A gateway that asks for a key (public #1283): the vendor's own key,
            # to that vendor's configured address only.
            key = cfg.api_key(vendor)
            headers = {"authorization": f"Bearer {key}"} if key else None
            try:
                r = await c.get(f"{url}/models", headers=headers)
                out.append((vendor, _local_server_status(r, url, ollama_model=model)))
            except Exception:
                out.append((vendor, f"not running ({url})"))
    return out


LOCAL_SERVERS = {
    "ollama": ("Ollama", "ollama serve"),
    "lmstudio": ("LM Studio", "start the server in LM Studio"),
    "vllm": ("vLLM", "vllm serve <model>"),
}


def _local_up(local: list[tuple[str, str]]) -> set[str]:
    """Local servers that answered with at least one model: a server with none cannot run a turn."""
    return {v for v, s in local if s.startswith("reachable") and not s.endswith("(0 models)")}


KEY_ENV_FOR = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "vercel": "AI_GATEWAY_API_KEY",
}

# Freefall.app: provider names in Settings -> brain vendor. Keys live in the
# login Keychain (service ai.freefall.app, account = env var name) and reach
# only the brain the app starts, as that process's environment.
APP_ID = "ai.freefall.app"
APP_PROVIDERS = {
    "openrouter": "openrouter",
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "gemini",
    "deepseek": "deepseek",
    "vercel": "vercel",
    "vercel ai gateway": "vercel",
    "local": "ollama",
    "demo": "fake",
}
# Set by Freefall.app on the brain it starts: the key env var names it supplied
# from the Keychain (names only, never values). Present = the app started us.
APP_KEYS_ENV = "FREEFALL_APP_KEYS"


def app_keychain_service() -> str:
    return os.environ.get("FREEFALL_KEYCHAIN_SERVICE") or APP_ID


def _run_quiet(argv: list[str]):
    import subprocess

    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None


def app_selection(run=_run_quiet) -> tuple[str | None, bool | None]:
    """(provider picked in Freefall.app, is its key saved in the Keychain).

    Reads the app's settings and asks the Keychain whether an item exists
    (`security find-generic-password` without -g/-w: attributes only, the key
    is never read or printed, and there is no prompt)."""
    r = run(["/usr/bin/defaults", "read", APP_ID, "provider"])
    if r is None or r.returncode != 0 or not r.stdout.strip():
        return None, None
    name = r.stdout.strip()
    account = KEY_ENV_FOR.get(APP_PROVIDERS.get(name.lower(), ""))
    if account is None:
        return name, None
    k = run(["/usr/bin/security", "find-generic-password", "-s", app_keychain_service(), "-a", account])
    return name, (None if k is None else k.returncode == 0)


def selected_key_report(cfg: Config, app_provider: str | None, app_key_saved: bool | None) -> list[str]:
    """Plain words: the selected model, and whether its key is available. Never a key value."""
    lines = []
    key_vendor = _key_vendor(cfg.provider)
    if key_vendor is None:
        lines.append(f"Selected model: {cfg.provider} (needs no key)")
    else:
        env = " or ".join(cfg.key_envs.get(key_vendor, [])) or f"a {key_vendor} key"
        src = cfg.api_key_source(key_vendor)
        lines.append(
            f"Selected model: {cfg.provider}. Its key {env} is available here (from ${src})."
            if src
            else f"Selected model: {cfg.provider}. FAIL: its key {env} is NOT set in this terminal, so every "
            "request to a brain started here fails."
        )
    if app_provider:
        account = KEY_ENV_FOR.get(APP_PROVIDERS.get(app_provider.lower(), ""))
        if account is None:
            lines.append(f"Freefall.app uses {app_provider}, which needs no key.")
        elif app_key_saved:
            lines.append(
                f"Freefall.app uses {app_provider}. Its key {account} is saved in the Keychain and goes "
                "only to the brain the app starts. A brain you start here reads this terminal instead."
            )
        elif app_key_saved is False:
            lines.append(
                f"FAIL: Freefall.app uses {app_provider}, but no {account} is saved in the app yet, so every "
                "request in the app fails. Paste it in Freefall > Settings > Models."
            )
        else:
            lines.append(f"Freefall.app uses {app_provider}; could not check the Keychain for {account}.")
    return lines


PERM_PANES = {
    "Screen Recording": (
        "Privacy_ScreenCapture",
        "Screen & System Audio Recording",
        "Freefall cannot see the screen, so the model gets no frames.",
    ),
    "Accessibility": ("Privacy_Accessibility", "Accessibility", "Freefall cannot press buttons or type in live mode."),
    "Input Monitoring": (
        "Privacy_ListenEvent",
        "Input Monitoring",
        "Esc twice (the stop key) and stop-on-touch do not work.",
    ),
    "Post events": ("Privacy_Accessibility", "Accessibility", "live mode cannot post clicks or keys."),
}


def _pane_label(label: str, mac: tuple[int, int] | None) -> str:
    """The page System Settings shows for `label` on this macOS. On 27.0 to
    27.2 there is no Privacy & Security > Accessibility row: the switch is
    under Device Control and Data Access (public #1582, #1595)."""
    if label == "Accessibility" and app_status.opens_device_control(mac):
        return app_status.DEVICE_CONTROL_PAGE
    return label


def _host_app() -> str:
    """Plain name of the app that owns this terminal's permissions."""
    term = os.environ.get("TERM_PROGRAM", "")
    return {
        "Apple_Terminal": "Terminal",
        "iTerm.app": "iTerm",
        "vscode": "Visual Studio Code (or Cursor)",
        "WezTerm": "WezTerm",
        "ghostty": "Ghostty",
        "WarpTerminal": "Warp",
    }.get(term, term or "your terminal app")


def doctor_fixes(
    perms: list[tuple[str, str, str]],
    key_vendors: set[str],
    local_up: set[str],
    cfg: Config,
    host_app: str = "your terminal app",
    app: tuple[str | None, bool | None] = (None, None),
    app_installed: bool = False,
    mac: tuple[int, int] | None = None,
) -> list[str]:
    """Plain-word fixes for what `doctor` found. Empty list = nothing to fix.

    `app` is app_selection(): the provider picked in Freefall.app and whether
    its key is saved. A keyed provider with no key fails every request, so it
    is always a fix, never "All good".

    `app_installed`: Freefall.app is on this Mac. The terminal's permissions
    are then not fixes (they only matter for `freefall run` in this terminal, and
    turning them on does nothing for the app); see terminal_permission_fixes.

    `mac` is the macOS (major, minor) that picks the Settings page names;
    None means this Mac's own."""
    fixes: list[str] = [] if app_installed else terminal_permission_fixes(perms, host_app, mac)
    _model_fixes(fixes, key_vendors, local_up, cfg, app)
    return fixes


CLI_TRY = 'freefall run --text "open the Downloads folder"'


def all_good_line(has_app: bool, terminal_ready: bool) -> str:
    """What to try when nothing needs fixing. With Freefall.app installed the
    terminal's grants are notes, not fixes, so `freefall run` is suggested only
    when this terminal has them: otherwise it fails here and sends people
    back to granting the terminal."""
    if not has_app:
        return f"All good. Try a safe dry run: {CLI_TRY}"
    line = "All good. Try a request in Freefall.app: hold the talk shortcut, or click its menu bar icon and type."
    if terminal_ready:
        line += f" From this terminal: {CLI_TRY}"
    return line


def terminal_permission_fixes(
    perms: list[tuple[str, str, str]], host_app: str, mac: tuple[int, int] | None = None
) -> list[str]:
    """Fixes for the permissions of the app that runs this terminal."""
    fixes: list[str] = []
    mac = mac or app_status.mac_version()
    for name, status, _why in perms:
        if name == "Screen capture" and status == "MISSING":
            fixes.append(
                "Windows screen capture needs mss. Reinstall Freefall's dependencies in this Python environment."
            )
            continue
        if name == "Microphone":
            if status == "DENIED":
                fixes.append(
                    f"Microphone is blocked for {host_app}. Only needed for --voice. Turn it on in "
                    "System Settings > Privacy & Security > Microphone, then restart the app."
                )
            continue
        if status == "ok" or name not in PERM_PANES:
            continue
        pane, label, effect = PERM_PANES[name]
        label = _pane_label(label, mac)
        fixes.append(
            f"{name} is off, so {effect} Open System Settings > Privacy & Security > {label}, turn on "
            f"{host_app}, then quit and reopen it. Shortcut: "
            f"open 'x-apple.systempreferences:com.apple.preference.security?{pane}'"
        )
    return fixes


def _model_fixes(
    fixes: list[str],
    key_vendors: set[str],
    local_up: set[str],
    cfg: Config,
    app: tuple[str | None, bool | None],
) -> None:
    vendor, _ = split_spec(cfg.provider)
    usable = bool(key_vendors) or bool(local_up)
    if not usable and sys.platform == "win32":
        fixes.append(
            "No model is reachable. Set $env:OPENROUTER_API_KEY in PowerShell, start Ollama, or use your "
            "ChatGPT plan: install the Codex CLI, run codex login, then --provider chatgpt:. "
            "For an offline demo run freefall run --provider fake:demo --text hi"
        )
    elif not usable:
        fixes.append(
            "No model is reachable: no API key in the environment and no local server running. Pick one: "
            "export OPENROUTER_API_KEY=... (one key, many models), start Ollama (ollama serve), or "
            "use your ChatGPT plan: install the Codex CLI, run codex login, then --provider chatgpt:. "
            "Using the app instead? Paste the key in Freefall.app > Settings > Models; the app hands it "
            "only to the brain it starts, not to this terminal. To try it with no model at all: "
            "freefall run --provider fake:demo --text hi"
        )
    elif not _vendor_has_key(cfg, cfg.provider):
        # The key's vendor, not the spec's: claude:... and openai-responses:...
        # need the Anthropic and OpenAI keys the app's providers use.
        key_vendor = _key_vendor(cfg.provider) or vendor
        env = KEY_ENV_FOR.get(key_vendor, f"the {key_vendor} key")
        alt = next((DEFAULT_PING_MODELS[v] for v in DEFAULT_PING_MODELS if v in key_vendors), None)
        hint = f", or use a model you have a key for: --provider {alt}" if alt else ""
        fix = f"The configured model {cfg.provider} needs {env}, which is not set. Set {env} in your environment{hint}."
        app_name = app[0]
        if app_name and APP_PROVIDERS.get(app_name.lower()) != key_vendor:
            fix += f" This is only for a brain you start in this terminal: Freefall.app uses {app_name}."
        fixes.append(fix)
    elif vendor in LOCAL_SERVERS and vendor not in local_up:
        name, start = LOCAL_SERVERS[vendor]
        try:
            where = f" at {cfg.base_url(vendor)}"
        except ValueError:
            where = ""
        alt = next((f"--provider {v}:<model>" for v in LOCAL_SERVERS if v in local_up), None)
        alt = alt or next(
            (f"--provider {DEFAULT_PING_MODELS[v]}" for v in DEFAULT_PING_MODELS if v in key_vendors), None
        )
        hint = f", or use a model that is ready: {alt}" if alt else ""
        fixes.append(
            f"The configured model {cfg.provider} runs on {name}, which is not serving any model{where}. "
            f"Start it ({start}) and load a model{hint}."
        )
    app_name, app_key_saved = app
    app_account = KEY_ENV_FOR.get(APP_PROVIDERS.get((app_name or "").lower(), ""))
    if app_name and app_account and app_key_saved is False:
        fixes.append(
            f"Freefall.app uses {app_name}, which needs {app_account}, but none is saved in the app, so "
            f"every request in the app fails. Paste the key in Freefall > Settings > Models, or pick "
            "Local there to use Ollama on this Mac with no key."
        )


def doctor_notes(cfg: Config) -> list[str]:
    """Things that work but could be better. Not problems."""
    notes = []
    if not _vendor_has_key(cfg, cfg.decider):
        # The variables this checker reads (GEMINI_API_KEY for gemini-decision;
        # each missing half's for split:).
        env = " and ".join(_missing_key_envs(cfg, cfg.decider))
        notes.append(
            f"The safety checker {cfg.decider} has no key, so Freefall uses the offline 'local' checker. "
            f"That works; set {env} for a smarter one."
        )
    return notes


def pointer_check(cfg: Config, probe=None) -> tuple[str, str | None]:
    """(status line, fix or None) for the pointer lane. Sends no frames."""
    if not cfg.pointer or cfg.pointer.strip().lower() in ("off", "none"):
        return "off (optional: FREEFALL_POINTER=dexter and FREEFALL_DEXTER_URL=ws://host:port/ws)", None
    from .point import PointerError, pointer_url
    from .point.dexter import cleartext_remote
    from .point.dexter import probe as dexter_probe

    try:
        url = pointer_url(cfg.pointer, cfg)
    except PointerError as exc:
        return f"MISCONFIGURED: {exc}", f"The pointer lane is on but {exc}."
    try:
        status = asyncio.run((probe or dexter_probe)(url, cfg.api_key("dexter")))
    except PointerError as exc:
        return f"NOT REACHABLE: {exc}", (
            f"The pointer lane is on but no dexter-server answers at {url}. Start one (on a Mac: "
            "dexter-server serve --host 127.0.0.1 --port 8770 --device mlx), fix FREEFALL_DEXTER_URL, "
            "or unset FREEFALL_POINTER."
        )
    line = f"{url} ok, {status}"
    if cleartext_remote(url):
        line += " (WARNING: ws:// to another host sends app frames unencrypted; use wss:// or an SSH tunnel)"
    return line + ". Frames flow only from a client with a target app.", None


LOCAL_STT_START = (
    "whisper-server --host 127.0.0.1 --port 8178 --inference-path /v1/audio/transcriptions -l auto -m <model.bin>"
)


def _voice_language_report(cfg: Config) -> tuple[str, str | None] | None:
    """(what the on-device model really transcribes in, advice or None), or
    None when it uses the configured language or detects it. Auto needs no advice."""
    from .audio import local_speech
    from .audio.languages import language_name

    fallback = local_speech.language_fallback(cfg.stt, cfg.stt_language)
    if fallback is None:
        return None
    requested = language_name(cfg.stt_language)
    selected = (
        f"{language_name(fallback)} ({fallback})"
        if fallback
        else "the speech helper's fixed default (exact language unavailable)"
    )
    if not requested:
        return f"Auto mode would use {selected}. This model does not detect the language from audio.", None
    warning = (
        f"{cfg.stt} cannot use {requested} for transcription. "
        f"It would use {selected} on this device. The planner keeps the {requested} hint."
    )
    choices = ", ".join(local_speech.MODELS[cfg.stt].languages)
    advice = f"Choose a supported --stt-language ({choices}). For automatic detection on this device, "
    for spec in ("whisper:small", "whisper:turbo"):
        if spec not in local_speech.MODELS:
            continue
        problem = local_speech.problem(spec)
        if problem in (local_speech.UNSUPPORTED, local_speech.NO_RUNTIME):
            return warning, f"Once local speech is available, choose a supported --stt-language ({choices})."
        if problem is None:
            return warning, advice + f"try --stt {spec}."
    return warning, advice + "run freefall speech-model install whisper:small, then use --stt whisper:small."


def voice_check(cfg: Config, probe=None) -> tuple[str, str | None]:
    """(status line, fix or None) for speech-to-text. Sends no audio."""
    from .audio import local_speech
    from .audio.stt import LOCAL_VENDOR, language_name, probe_local, safe_url

    vendor, _ = split_spec(cfg.stt)
    lang = f", language {language_name(cfg.stt_language) or 'auto'}"
    if vendor == "fake":
        return f"{cfg.stt} (scripted, no audio is sent anywhere){lang}", None
    if vendor == "off":
        # Not a problem to fix: typing works, and no audio goes anywhere.
        return (
            "off (your model runs on this computer; pick a speech model here with --stt parakeet:v3 "
            "or Settings > Voice, or set stt to choose a hosted one)",
            None,
        )
    if local_speech.is_local(cfg.stt):
        # Built-in on-device model: check the runtime and the weights, nothing is sent.
        issue = local_speech.problem(cfg.stt)
        status = "ready" if issue is None else "not ready"
        if report := _voice_language_report(cfg):
            description, advice = report
            if advice:
                fix = f"{issue.rstrip('.')}. {advice}" if issue else advice
                return f"{cfg.stt}, audio stays on this device: {status}. {description}", fix
            lang = f". {description}"
        return f"{cfg.stt}, audio stays on this device: {status}{lang}", issue
    if vendor != LOCAL_VENDOR:
        try:
            url = cfg.base_url(vendor)
        except ValueError as exc:
            # check_base_url refuses user:pass@ and bad URLs; its message never echoes the URL.
            env = f"FREEFALL_{vendor.upper().replace('-', '_')}_BASE_URL"
            return f"{cfg.stt}, MISCONFIGURED: {redact(str(exc))}{lang}", (
                f"The speech-to-text URL for {vendor} is not usable ({redact(str(exc))}). Fix {env} or the "
                f"base_urls entry: no user name or password in the URL; put the key in its key variable instead."
            )
        # safe_url: no user name, query or fragment, so a ?token= never reaches the terminal.
        where = "sent to " + (safe_url(url) if url else vendor)
        key = _key_vendor(cfg.stt)
        missing = key is not None and cfg.api_key(key) is None
        line = f"{cfg.stt}, audio is {where}{lang}" + (" (key missing)" if missing else "")
        fix = None
        if missing:
            fix = (
                f"Voice uses {cfg.stt}, which needs {KEY_ENV_FOR.get(key, 'a ' + key + ' key')}. Set it, or keep "
                f"the voice on {THIS_COMPUTER} with a local Whisper server: --stt whisper-local (README: Voice that stays on your Mac)."
            )
        return line, fix
    raw = cfg.base_url_unchecked(LOCAL_VENDOR)
    status = redact(asyncio.run((probe or probe_local)(raw)))
    base = safe_url(raw)
    line = f"{cfg.stt}, audio stays on {THIS_COMPUTER}: {status}{lang}"
    if status.startswith("answers"):
        return line, None
    if status.startswith("REFUSED"):
        return line, (
            f"The local speech-to-text URL is not on {THIS_COMPUTER} ({base}). Set "
            "FREEFALL_WHISPER_LOCAL_BASE_URL=http://127.0.0.1:8178/v1."
        )
    return line, (
        f"Voice is set to stay on {THIS_COMPUTER}, but no local Whisper server answers at {base}. "
        f"Start one (README: Voice that stays on your Mac): {LOCAL_STT_START}"
    )


def chatgpt_plan_check(cfg: Config, find=None, status=None, refusals=None, env=None) -> tuple[str, str | None]:
    """(status line, fix or None) for "Use my ChatGPT plan". Runs only
    `codex login status` and reports its category: never a token, never the
    CLI's own output, and Codex's credential files are never opened. A Codex
    the lookup refused is named with the reason, not hidden as "not found"
    (public #3567)."""
    from .providers import chatgpt

    codex = (find or chatgpt.find_codex)(cfg)
    selected = split_spec(cfg.provider)[0] in ("chatgpt", "codex")
    if not codex:
        if chatgpt.ownership_issue():
            line = "Codex CLI lookup skipped (file ownership checks unavailable on this platform)"
            fix = "Freefall cannot verify Codex CLI file ownership. Choose another provider."
            return line, fix if selected else None
        refused = (refusals or chatgpt.codex_refusals)(cfg)
        if refused:
            line = "Codex CLI found but not used: " + "; ".join(refused)
            if sys.platform == "win32":
                who = "you, SYSTEM or Administrators"
                install = (
                    "only you, SYSTEM and Administrators can change it (npm i -g "
                    "@openai/codex in your own profile, or the Codex installer)"
                )
            else:
                who = "you or root"
                install = "only you or root can change it (for example, npm i -g @openai/codex)"
            fix = (
                f"Freefall runs only a Codex CLI it can check that nobody but {who} can change: "
                + "; ".join(refused)
                + f". Install Codex where {install}, or have the other account's entry "
                "taken off that folder's permissions. codex_bin / FREEFALL_CODEX_BIN gets the same check."
            )
            return line, fix if selected else None
        return (
            "Codex CLI not found (optional: lets Freefall use your ChatGPT plan, provider chatgpt:)",
            chatgpt.INSTALL_HINT if selected else None,
        )
    state = (status or chatgpt.login_status)(codex)
    words = {
        "chatgpt": "signed in with ChatGPT",
        "api-key": "signed in with an API key (not a ChatGPT plan)",
        "signed-out": "not signed in",
        "unknown": "sign-in state unknown",
    }[state]
    line = f"Codex CLI at {codex}, {words}" + ("; selected" if selected else "; use it with --provider chatgpt:")
    fix = None
    if selected and state in ("signed-out", "unknown"):
        fix = f"The ChatGPT plan is selected but the Codex CLI is {words}. {chatgpt.sign_in_hint(codex, env)}"
    return line, fix


def agent_accounts_check(detect=None) -> list[str]:
    """`codex login status`, `claude auth status` and `agy login --status`, at
    once, each with a deadline; categories only, no credential file opened."""
    from . import accounts

    return accounts.summary((detect or accounts.detect)())


def _port_open(host: str, port: int) -> bool:
    import socket

    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def cmd_doctor(args) -> int:
    cfg = _config_from_args(args)
    print(f"freefall {__version__} doctor\n")
    print_report(f"Permissions of {_host_app()}, the app that runs this terminal (only for freefall run here):")
    perms = _perm_checks()
    for name, status, why in perms:
        print_report(why, first=f"  {name:<17} {status:<14} ", rest=" " * 32)
    app_lines, app_fixes, has_app = ([], [], False) if sys.platform != "darwin" else app_status.check()
    if app_lines:
        print()
        for line in app_lines:
            lead = line[: len(line) - len(line.lstrip())]
            print_report(line.lstrip(), first=lead, rest=lead + "    ")
    try:
        from .capture.displays import cursor_position, list_displays

        print("\nDisplays:")
        unit = "px" if sys.platform == "win32" else "pt"
        for d in list_displays():
            main = " main" if d.is_main else ""
            print(
                f"  id {d.display_id}{main}: origin ({d.x:.0f},{d.y:.0f}) {d.width_pt:.0f}x{d.height_pt:.0f} {unit} @{d.scale:g}x"
            )
        cx, cy = cursor_position()
        print(f"  cursor at ({cx:.0f},{cy:.0f})")
    except Exception as exc:
        print(f"\nDisplays: error {exc}")
    print()
    print_report("Provider keys (env var names only, values never printed):")
    for vendor in (
        "openai",
        "anthropic",
        "gemini",
        "openrouter",
        "deepseek",
        "vercel",
        "openai-compatible",
        "typesafe",
        "deepgram",
    ):
        src = cfg.api_key_source(vendor)
        status = f"found in ${src}" if src else "missing (" + " | ".join(cfg.key_envs.get(vendor, [])) + ")"
        print_report(status, first=f"  {vendor:<18} ", rest=" " * 20)
    print("\nLocal OpenAI-compatible servers:")
    local = asyncio.run(_local_servers(cfg))
    for vendor, status in local:
        print_report(status, first=f"  {vendor:<18} ", rest=" " * 20)
    from .datadir import report as data_folder_report

    for line in data_folder_report(cfg.data_dir):
        if line.startswith("\n"):
            print()
        if line.startswith("  "):
            # A store row: its columns stay, its last words wrap under them.
            print_report(line.strip(), first="  ", rest="    ")
        else:
            print_report(line.strip(), rest="  ")
    print()
    print_report(f"Configured: provider={cfg.provider} decider={cfg.decider} stt={cfg.stt}", rest="  ")
    selection = (None, None) if sys.platform == "win32" else app_selection()
    for line in selected_key_report(cfg, *selection):
        print_report(line, rest="  ")
    brain_up = _port_open("127.0.0.1", 8765)
    if sys.platform == "win32":
        how = "start with freefall serve"
    else:
        how = "Freefall.app starts one by itself; by hand: freefall serve"
    print_report("Brain on 127.0.0.1:8765: " + ("running" if brain_up else f"not running ({how})"), rest="  ")
    failed_pings = []
    if args.ping:
        print("\nPing (tiny text requests, provider charges may apply):")
        specs = args.ping_spec or _ping_specs(cfg)
        for spec in specs:
            ok, message = asyncio.run(_ping(spec, cfg))
            print(f"  {spec:<40} {message}")
            if not ok:
                failed_pings.append(spec)
    point_line, point_fix = pointer_check(cfg)
    print_report(f"Pointer lane: {point_line}", rest="  ")
    voice_line, voice_fix = voice_check(cfg)
    print_report(f"Voice (speech-to-text): {voice_line}", rest="  ")
    plan_line, plan_fix = chatgpt_plan_check(cfg)
    print_report(f"ChatGPT plan: {plan_line}", rest="  ")
    print_report(f"Agent CLIs signed in on {THIS_COMPUTER} (their own status command only):")
    for line in agent_accounts_check():
        print_report(line, first="  ", rest="    ")
    keys = {v for v in KEY_ENV_FOR if cfg.api_key(v)}
    up = _local_up(local)
    if "signed in with ChatGPT" in plan_line:
        up.add("chatgpt")  # the user's ChatGPT plan is a usable model with no key
    fixes = app_fixes + doctor_fixes(perms, keys, up, cfg, _host_app(), selection, app_installed=has_app)
    if has_app:
        # Not fixes: turning these on helps only `freefall run` in this terminal, never Freefall.app.
        for fix in terminal_permission_fixes(perms, _host_app()):
            print(f"\nNote (only for freefall run in this terminal, Freefall.app does not need it): {fix}")
    if failed_pings:
        fixes.append(f"Check the ping results above for {', '.join(failed_pings)}. Verify the model name and access.")
    if dict(local).get("ollama", "").endswith(OLLAMA_MODEL_NOT_LISTED):
        fixes.append(
            f"Ollama did not list the configured model {cfg.provider}. "
            "Run ollama list to check the name and tag. Select a listed model or pull the one you want."
        )
    if point_fix:
        fixes.append(point_fix)
    if voice_fix:
        fixes.append(voice_fix)
    if plan_fix:
        fixes.append(plan_fix)
    for note in doctor_notes(cfg):
        print()
        print_report(f"Note: {note}", rest="  ")
    if not fixes:
        print("\n" + all_good_line(has_app, terminal_ready=not terminal_permission_fixes(perms, _host_app())))
    else:
        print(f"\nTo fix ({len(fixes)}):")
        for i, fix in enumerate(fixes, 1):
            print_report(fix, first=f"  {i}. ")
    return 0


# ------------------------------------------------------------------------- run
def watch_user_input(brain, executor, loop):
    """Connect the CLI input monitor to the brain. Returns the monitor's
    on_user_input hook: each event goes to brain.interrupt on the loop. A
    type line stops only on a takeover the brain did not ignore (not on the
    keys that answer a terminal confirmation, which the raw monitor count
    would include)."""
    executor.user_event_count = lambda: brain.takeovers

    def on_user_input(kind, keycode=None, at=None):
        # `at`: when the monitor saw the key (UserInputMonitor.handle), else
        # now, on the monitor's thread. The loop may be busy and handle it
        # much later (Brain._answers_prompt).
        loop.call_soon_threadsafe(brain.interrupt, f"user {kind}", keycode, time.monotonic() if at is None else at)

    return on_user_input


async def _run_async(args, cfg: Config) -> int:
    from .act.backend import make_input_backend
    from .act.executor import Executor
    from .brain import Brain, BrainConfig, Printer, RunResult, timing_table
    from .capture.backends import make_backend
    from .capture.capturer import Capturer
    from .capture.displays import cursor_position, pick_display
    from .capture.gate import ChangeGate
    from .capture.ring import FrameRing
    from .clock import SessionClock
    from .consent import ensure_whole_screen_consent, live_sharing_line
    from .decide import get_decider
    from .providers import get_provider
    from .providers._http import aclose_all
    from .safety import KillSwitch, SafetyGate, terminal_confirm
    from .safety.acting import held
    from .tasks import Task, TaskStore, queue
    from .telemetry import Telemetry

    live = bool(args.live)
    clock = SessionClock()
    out = Printer(clock)
    tele = Telemetry(cfg.runs_dir, clock)
    mode = "LIVE" if live else "dry-run (nothing is injected)"
    out(f"freefall {__version__} | mode={mode} | session {tele.session_id}")
    if notice := gate_profile_notice(cfg):
        out(notice)

    provider = get_provider(cfg.provider, cfg)
    for note in cfg.kept_local:
        out(f"note: {note}")
    decider_spec = cfg.decider
    if not _vendor_has_key(cfg, decider_spec):
        out(f"decider {decider_spec}: key missing, using offline 'local' decider")
        decider_spec = "local"
    decider = get_decider(decider_spec, cfg)
    out(f"provider={provider.name} decider={getattr(decider, 'name', decider_spec)}")
    consent_ok, _ = ensure_whole_screen_consent(
        provider.name,
        cfg,
        accept=bool(getattr(args, "accept_whole_screen", False)),
        emit=out,
    )
    if not consent_ok:
        await aclose_all()
        tele.close()
        return 2
    if split_spec(provider.name)[0] != "fake":
        out(live_sharing_line(provider.name, cfg))
    tele.event(
        "session",
        version=__version__,
        live=live,
        provider=provider.name,
        decider=decider_spec,
        config={k: v for k, v in cfg.public_dict().items() if k not in {"key_envs", "base_urls"}},
    )

    try:
        display = pick_display(cfg.display)
        backend = make_backend(args.capture_backend, cfg.exclude_bundle_ids)
    except Exception as exc:
        out(f"capture unavailable: {exc}")
        tele.close()
        return 2
    killswitch = KillSwitch()
    exec_backend = make_input_backend(live)
    executor = Executor(exec_backend, clock, killswitch, live=live)
    call_soon = asyncio.get_running_loop().call_soon_threadsafe

    def capture_lost() -> None:
        # Block new input immediately. Release held input on the planner
        # thread even if the model never sends another token.
        killswitch.trigger("screen capture failed")
        call_soon(executor.release_all)

    ring = FrameRing(cfg.ring_size)
    capturer = Capturer(
        backend,
        display,
        clock,
        ring,
        fps=cfg.fps,
        max_edge=cfg.max_edge,
        jpeg_quality=cfg.jpeg_quality,
        gate=ChangeGate(cfg.change_threshold, cfg.heartbeat_s),
        on_capture_lost=capture_lost,
    )
    unit = "px" if sys.platform == "win32" else "pt"
    out(
        f"capture: {backend.name} display {display.display_id} {display.width_pt:.0f}x{display.height_pt:.0f} {unit} "
        f"@{display.scale:g}x, <= {cfg.max_edge} px, {cfg.fps:g} fps max, change-gated"
    )
    capturer.start()

    def new_gate() -> SafetyGate:
        return SafetyGate(
            decider,
            threshold=cfg.risk_threshold,
            timeout_s=cfg.risk_timeout_s,
            mode=cfg.risk_check,
            confirm=terminal_confirm,
            live=live,
            confirmations=cfg.confirmations and not getattr(args, "no_confirm", False),
            fast_path=cfg.risk_fast_path,
            profile=cfg.gate_profile,
        )

    tasks = TaskStore(Path(cfg.data_dir) / "tasks.sqlite", session=tele.session_id)
    from .act.ax import element_chain
    from .act.focus import make_front_app

    # Per-step verify defaults to on for this Mac only (the env or file can set it).
    read_back = read_back_flags(cfg, "macos" if sys.platform == "darwin" else None)

    def new_brain() -> Brain:
        # One brain and one safety gate per task of a task list, as the app
        # session does: what one task was allowed never counts for the next,
        # and each task is checked exactly as a single task is. What it sent
        # does count (carry_sends in run_one below).
        return Brain(
            provider=provider,
            escalation_provider=get_provider(cfg.escalate_model, cfg) if cfg.escalate_model else None,
            decider=decider,
            ring=ring,
            executor=executor,
            gate=new_gate(),
            clock=clock,
            telemetry=tele,
            tasks=tasks,
            killswitch=killswitch,
            printer=out,
            cursor=cursor_position,
            ax_chain=None if sys.platform == "win32" else element_chain,
            # Keyboard lines after a terminal confirmation go back to the target
            # app first (issue #236). Live only: dry-run never asks.
            front_app=make_front_app() if live else None,
            config=BrainConfig(
                planner_tools=cfg.planner_tools,
                max_turns=cfg.turns_for("drive" if live else "dry-run"),
                max_seconds=cfg.max_seconds,
                max_tokens=cfg.max_tokens,
                frames_per_turn=cfg.frames_per_turn,
                app_response_timeout_s=cfg.app_response_timeout_s,
                coordinate_space=cfg.coordinate_space,
                language=cfg.stt_language,
                dry_run=not live,
                # The CLI previews draw lines in a dry run but has no overlay to show them live.
                draw=not live,
                show_events=not args.quiet,
                named_press=getattr(cfg, "named_press", True),
                read_back=read_back[0],
                read_back_stop_on_change=read_back[1],
            ),
        )

    brain = new_brain()
    current = _Current(brain)  # the input monitor reaches the task running now

    monitor = None
    if not args.no_tap:
        from .act.interrupt import UserInputMonitor

        loop = asyncio.get_running_loop()
        on_user_input = watch_user_input(current, executor, loop)
        monitor = UserInputMonitor(
            killswitch,
            on_user_input=on_user_input if live else None,
            on_kill=lambda: loop.call_soon_threadsafe(out, "KILL SWITCH: Esc x2, stopping"),
        ).start()
        brain.user_idle = monitor.idle_for
        if monitor.error:
            out(f"warning: {monitor.error}; Esc x2 and user-input interruption are OFF")
            if live:
                out("refusing --live without the input monitor")
                monitor.stop()
                tasks.close()
                tele.close()
                await aclose_all()
                capturer.stop()
                return 2
        else:
            out(
                "input tap on: Esc twice within 1 s stops everything"
                + ("; your input pauses the agent" if live else "")
            )

    texts = _task_texts(args)
    task_text = texts[0] if len(texts) == 1 else "\n".join(texts)
    voice_task = None
    try:
        try:
            listed = queue.from_texts(texts)
        except ValueError as exc:
            out(f"{exc}; nothing was run")
            return 2
        if args.voice or args.voice_file:
            from .audio.voice import TranscriptionFailed, VoiceDecisionFailed

            try:
                task_text = await _voice_start(args, cfg, decider, brain, out)
            except TranscriptionFailed as exc:
                out(
                    f"speech-to-text failed: {describe_error(exc, with_type=False)}; check the speech-to-text service, its key and the network. Nothing to do"
                )
                return 3
            except VoiceDecisionFailed:
                out(
                    "voice decision failed. Speech was transcribed, but the model could not tell "
                    "whether you were addressing Freefall. Check --decider and try again."
                )
                return 3
            except Exception as exc:
                out(f"voice input unavailable: {describe_error(exc, with_type=False)}")
                return 2
            if task_text is None:
                out("no utterance addressed to the agent; nothing to do")
                return 1
            voice_task = brain._voice_task  # type: ignore[attr-defined]
            listed = queue.TaskList([task_text])  # a spoken request is one task (its follow-ups go to this brain)
        if not task_text:
            out("nothing to do: pass --text or --voice/--voice-file")
            return 2
        if not listed.items:
            out(queue.ALL_CHECKED)
            return 2
        if listed.checked:
            out(f"already checked, not run: {'; '.join(listed.checked)}")
        n = len(listed.items)
        if n > 1:
            out(
                f"task list: {n} tasks, one after another"
                + ("; the next one starts even if one fails" if listed.keep_going else "; a failed task stops the list")
            )
        results = []

        async def run_one(i: int, text: str) -> str:
            nonlocal brain
            if i:
                earlier, brain = brain, new_brain()
                # What the tasks before it sent counts as sent: the planner
                # asks before sending again (public #95), as within one task.
                brain.carry_sends(earlier)
                brain.user_idle = monitor.idle_for if monitor else None
                current.brain = brain
            request: Task | None = None

            def register() -> None:
                nonlocal request
                # A request that stopped on max_turns stayed active, the next run
                # queued it, and every later prompt listed each earlier attempt
                # (public #3034). Both the request's own row and those closes are
                # written under the acting lock (Brain.run), so a run refused
                # because another one acts has touched nothing.
                # A dry-run takes no lock, so a task another run acts on now is not
                # an earlier attempt.
                stale = tasks.unfinished(text) if live or not held() else []
                for old in stale:
                    tasks.done(old.id, reason="superseded by a re-run")
                # The database outlives this process. A new request owns its notes,
                # even if a previous command left an unfinished task active.
                request = tasks.add(text, activate=True)
                brain.note_task_id = request.id
                out(f"task {i + 1}/{n}: {text}" if n > 1 else f"task: {text}")
                if stale:
                    out(f"earlier unfinished tasks with this title closed: {', '.join(f'#{t.id}' for t in stale)}")

            brain.typed_task = not (args.voice or args.voice_file)
            result = await brain.run(text, under_lock=register)
            results.append(result)
            # The planner can activate another task or finish this one explicitly.
            assert request is not None  # register() ran before the first turn
            if result.status == "done" and (record := tasks.get(request.id)) and record.status != "done":
                tasks.done(request.id)
            if n > 1:
                _print_result(out, result)
            # Dry-run cannot verify a done: it counts as done for the list, as for the exit code.
            return "done" if result.status == "unverified" and not live else result.status

        ended = await queue.run_list(listed, run_one, stopped=lambda: killswitch.stopped)
        result = results[-1] if results else RunResult("stopped", summary=killswitch.reason or "stopped")
    except KeyboardInterrupt:
        killswitch.trigger("Ctrl+C")
        raise
    finally:
        released = executor.release_all()
        if released:
            out(f"released held input: {' '.join(e.describe() for e in released)}")
        if executor.release_errors:
            out(f"failed to release held input: {'; '.join(executor.release_errors)}")
        capturer.stop()
        if monitor:
            monitor.stop()
        if voice_task:
            voice_task.cancel()
        await aclose_all()

    if n > 1:
        out(queue.report(ended, n))
    else:
        _print_result(out, result)
    print(
        "\nPer-action clocks (ms): obs=observation net=transport inf=inference line=writing the line "
        "disp=dispatch app=app response fb=feedback"
    )
    print(timing_table([t for r in results for t in r.timings]))
    cs = capturer.stats
    print(
        f"\ncapture: {cs['grabs']} grabs, {cs['kept']} kept by change gate, last grab {cs['grab_ms']} ms, "
        f"encode {cs['encode_ms']} ms" + (f", errors {cs['errors']} ({capturer.last_error})" if cs["errors"] else "")
    )
    print(f"log: {tele.path}")
    tele.close()
    tasks.close()
    ok = {"done", "asked", "max_turns"} | ({"unverified"} if not live else set())  # dry-run cannot verify
    if n > 1:
        # Every task of the list ran and ended well (a question for the user ends the list early).
        return 0 if not ended.not_run and all(r.status in ok for r in results) else 1
    return 0 if result.status in ok else 1


def _task_texts(args) -> list[str]:
    """`--text` once per task (a task list), or one text."""
    text = getattr(args, "text", None)
    texts = text if isinstance(text, list) else [text] if text else []
    return [t for t in texts if t and t.strip()]


def _print_result(out, result) -> None:
    if result.status == "unverified":
        out(
            f"result: unverified after {result.turns} turn(s), {result.commands} command(s); "
            f"model claimed: {result.summary}"
        )
        out(f"  why: {result.error}")
    else:
        out(
            f"result: {result.status} after {result.turns} turn(s), {result.commands} command(s)"
            + (f": {result.summary}" if result.summary else "")
            + (f" [{result.error}]" if result.error else "")
        )


class _TextAction(argparse.Action):
    """`--text`: one task is the text as given (a str, as before); given again,
    the tasks of a task list (a list, in order)."""

    def __call__(self, parser, namespace, values, option_string=None):
        before = getattr(namespace, self.dest, None)
        if before is None:
            setattr(namespace, self.dest, values)
        else:
            setattr(namespace, self.dest, (before if isinstance(before, list) else [before]) + [values])


class _Current:
    """The brain of the task running now: a task list runs a fresh brain per
    task, and the input monitor (Esc twice, a takeover) reaches that one."""

    def __init__(self, brain):
        self.brain = brain

    def interrupt(self, *args):
        return self.brain.interrupt(*args)

    @property
    def takeovers(self) -> int:
        return self.brain.takeovers


def _hangover_per_s_ms(cfg: Config) -> float:
    """voice_hangover = "fixed" restores the old 500 ms end of speech."""
    from .audio.voice import VoicePipeline

    return 0.0 if getattr(cfg, "voice_hangover", "adaptive") == "fixed" else VoicePipeline.hangover_per_s_ms


async def _voice_start(args, cfg: Config, decider, brain, out):
    """Start the voice pipeline; return the first utterance addressed to us
    (possibly a partial, before the user finished speaking)."""
    from .audio import VoicePipeline, make_stt, mic_chunks, wav_chunks
    from .audio.stt import missing_key, setting_detail
    from .audio.voice import TranscriptionFailed, VoiceDecisionFailed
    from .audio.early import early_enabled

    if split_spec(cfg.stt)[0] == "off":
        # public #1220: refuse before recording anything.
        raise SystemExit(
            f"speech-to-text: your model {cfg.provider} runs on this computer, so voice is not sent to a hosted "
            "service. Pass --stt with a speech model on this computer (parakeet:v3) or the hosted one you want."
        )
    try:
        stt = make_stt(cfg.stt, cfg)
    except ValueError as exc:  # unknown spec, or a local STT URL that is not loopback
        # Never the URL's user name, password, query or a key (setting_detail).
        raw_url = cfg.base_url_unchecked(split_spec(cfg.stt)[0])
        raise SystemExit(f"speech-to-text: {setting_detail(str(exc), raw_url)}") from None
    if missing_key(stt):
        # Listening without a key turns every utterance into a failure that a
        # live microphone never reports: refuse before recording anything.
        vendor = split_spec(stt.name)[0]
        raise SystemExit(
            f"No key for speech to text {stt.name}, so nothing was recorded. Set "
            f"{KEY_ENV_FOR.get(vendor, 'an API key for ' + vendor)}, pick another --stt, or run freefall doctor."
        )
    first: asyncio.Future = asyncio.get_running_loop().create_future()

    def on_intent(text: str) -> None:
        out(f"voice intent: {text!r}")
        brain.task_from_partial = True
        if not first.done():
            first.set_result(text)

    def on_final(text: str) -> None:
        out(f"voice final: {text!r}")
        # The words joined after a pause, when any: the brain asks before an
        # act only they named (loop.add_utterance).
        if pipe.joined is not None:
            brain.add_utterance(text, joined=pipe.joined)
        else:
            brain.add_utterance(text)

    pipe = VoicePipeline(
        stt,
        decider,
        partial_every_s=cfg.partial_every_s,
        on_intent=on_intent,
        on_final=on_final,
        early=early_enabled(cfg),
        hangover_per_s_ms=_hangover_per_s_ms(cfg),
    )
    source = wav_chunks(args.voice_file, realtime=True) if args.voice_file else mic_chunks()
    out(f"voice: {'file ' + args.voice_file if args.voice_file else 'microphone'} -> VAD -> {stt.name}")

    async def mic_with_feedback():
        # A microphone has no end of file. Report each kind of final failure
        # once while waiting for the first request, then let the user retry.
        warned_stt = warned_decision = False
        async for chunk in source:
            yield chunk
            if first.done():
                continue
            if not warned_stt and pipe.stt_failures:
                out(f"speech-to-text failed ({pipe.stt_failures[-1]}). Check --stt. Still listening.")
                warned_stt = True
            if not warned_decision and pipe.had_final_decision_failure:
                out(
                    "voice decision failed. Freefall could not tell if you were addressing it. "
                    "Check --decider. Still listening."
                )
                warned_decision = True

    async def run_pipe() -> None:
        try:
            async with aclosing(source):
                await pipe.run(source if args.voice_file else mic_with_feedback())
        except asyncio.CancelledError:
            first.cancel()
            raise
        except Exception as exc:
            if not first.done():
                first.set_exception(exc)
            elif not first.cancelled():
                out(f"voice input stopped: {describe_error(exc, with_type=False)}")
        else:
            if not first.done():
                if pipe.stt_failures:
                    # Speech was heard and could not be transcribed: not the
                    # same as silence (public issue #166).
                    n, reasons = len(pipe.stt_failures), ", ".join(dict.fromkeys(pipe.stt_failures))
                    first.set_exception(
                        TranscriptionFailed(
                            f"{stt.name} could not transcribe {n} utterance{'s' if n > 1 else ''} ({reasons})"
                        )
                    )
                elif pipe.had_final_decision_failure:
                    first.set_exception(VoiceDecisionFailed())
                else:
                    first.set_result(None)

    worker = asyncio.create_task(run_pipe())
    brain._voice_task = worker  # type: ignore[attr-defined]
    try:
        return await first
    except asyncio.CancelledError:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        raise


def cmd_run(args) -> int:
    from .typed_text import scrub_console

    # Output is often kept (a redirect, a terminal's scrollback file): a typed
    # value prints as its length and kind only, like in the run log.
    scrub_console()
    cfg = _config_from_args(args)
    # A blank path is falsy below and would quietly fall back to the mic or --text.
    if args.voice_file is not None and not args.voice_file.strip():
        print("error: --voice-file requires a nonblank WAV path", file=sys.stderr)
        return 2
    if args.voice or args.voice_file:
        from .audio import local_speech

        if local_speech.is_local(cfg.stt) and (why := local_speech.problem(cfg.stt)):
            print(f"error: {why}", file=sys.stderr)
            return 2
        if cfg.stt_language and (report := _voice_language_report(cfg)) and report[1]:
            print(*report, file=sys.stderr)
    if args.live:
        if split_spec(cfg.provider)[0] == "fake":
            print(
                f"refusing --live: {cfg.provider} is a scripted model that does not look at the screen, "
                "so it runs in dry-run only. Pick a real model for --live."
            )
            return 2
        if sys.platform == "win32" and args.no_tap:
            print("Windows live input requires the Esc and user-input hooks. Remove --no-tap.")
            return 2
    # Before the live confirmation and before capture starts.
    if not (args.voice or args.voice_file or _task_texts(args)):
        print("nothing to do: pass --text or --voice/--voice-file")
        return 2
    from .tasks.queue import MAX_ITEMS

    if len(_task_texts(args)) > MAX_ITEMS:
        print(f"a task list has at most {MAX_ITEMS} tasks; nothing was run")
        return 2
    if args.live:
        cfg.dry_run = False
        if not args.yes_live:
            print("LIVE mode moves your mouse and types on this computer. Esc twice stops it.")
            from .safety.terminal import ask_line

            try:
                answer = ask_line("Type 'live' to continue: ")
            except EOFError:
                print("aborted: no terminal to type the confirmation in; use --yes-live to skip it")
                return 2
            except Exception as exc:  # the flush failed: never read keys typed earlier
                print(f"aborted: could not clear the keys typed before the prompt ({exc})")
                return 2
            if answer.strip() != "live":
                print("aborted")
                return 2
    from .safety.acting import AgentActing

    try:
        return asyncio.run(_run_async(args, cfg))
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C); held keys released")
        return 130
    except AgentActing as exc:
        print(f"refusing --live: {exc}", file=sys.stderr)
        return 2


# ---------------------------------------------------------------------- replay
def cmd_replay(args) -> int:
    # Explicit logs remain readable even when the current config is broken.
    if args.run is None:
        args.run = load_config().runs_dir

    from .clock import ActionTiming, timing_header
    from .telemetry import RunRecordError, iter_run

    def emit(text: str, *, file: TextIO = sys.stdout) -> None:
        # Redirected Windows streams may use a code page that can't represent the log.
        try:
            print(text, file=file)
        except UnicodeEncodeError:
            safe = text.encode(file.encoding, errors="backslashreplace").decode(file.encoding)
            print(safe, file=file)

    path = Path(args.run)
    if path.exists() and not path.is_dir() and not path.is_file():
        emit(f"cannot replay {path}: not a regular file", file=sys.stderr)
        return 1
    if path.is_dir():
        latest = max(
            (entry for entry in path.glob("*.jsonl") if entry.is_file()),
            key=lambda entry: (entry.stat().st_mtime_ns, entry.name),
            default=None,
        )
        if latest is None:
            emit(f"no runs in {path}")
            return 1
        path = latest
    events = []
    timings = []
    seen = False
    incomplete = False
    try:
        for event in iter_run(path):
            # Only retain printable rows. A corrupt later record must still suppress output.
            seen = True
            kind = event["type"]
            if kind == "session":
                events.append(
                    f"session: provider={event.get('provider')} decider={event.get('decider')} live={event.get('live')}"
                )
            elif kind == "turn":
                events.append(f"[{event['t']:7.3f}] turn {event['turn']} frame #{event['frame_seq']}")
            elif kind == "turn_done":
                events.extend(f"           | {line}" for line in (event.get("text") or "").splitlines() if line.strip())
            elif kind == "timing":
                timings.append(ActionTiming(**{k: event.get(k) for k in ActionTiming.__dataclass_fields__}).table_row())
            elif kind == "run_done":
                events.append(f"[{event['t']:7.3f}] {event['status']}: {event.get('summary', '')}")
    except RunRecordError as exc:
        if not exc.unterminated or not seen:
            emit(f"cannot replay {path}: {exc}", file=sys.stderr)
            return 1
        incomplete = True
        emit(
            f"warning: {path}: {exc} at the end of the log; showing complete records only",
            file=sys.stderr,
        )
    except OSError as exc:
        emit(f"cannot replay {path}: {exc.strerror}", file=sys.stderr)
        return 1
    emit(f"replay {path}")
    for line in events:
        emit(line)
    if timings:
        emit("\n" + timing_header())
        for row in timings:
            emit(row)
    return 1 if incomplete else 0


# ----------------------------------------------------------------------- bench
def cmd_bench(args) -> int:
    if args.target == "live" and sys.platform == "win32":
        print("bench live requires the macOS app", file=sys.stderr)
        return 2
    if args.target == "live":
        from .bench_live import bench_live

        cfg = _config_from_args(args)
        try:
            return asyncio.run(bench_live(args, cfg))
        except KeyboardInterrupt:
            return 130
    from .capture.backends import make_backend
    from .capture.displays import pick_display
    from .capture.gate import encode_jpeg

    cfg = _config_from_args(args)
    try:
        display = pick_display(cfg.display)
        backend = make_backend(args.capture_backend, cfg.exclude_bundle_ids)
    except Exception as exc:
        print(f"capture unavailable: {exc}", file=sys.stderr)
        return 2
    grabs, encs, sizes = [], [], []
    for _ in range(args.n):
        t0 = time.perf_counter()
        img = backend.grab(display, cfg.max_edge)
        t1 = time.perf_counter()
        jpeg = encode_jpeg(img, cfg.jpeg_quality)
        t2 = time.perf_counter()
        grabs.append((t1 - t0) * 1000)
        encs.append((t2 - t1) * 1000)
        sizes.append(len(jpeg))
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    print(
        f"capture {backend.name}: {img.width}x{img.height}, grab median {med(grabs):.1f} ms, "
        f"jpeg q{cfg.jpeg_quality} median {med(encs):.1f} ms, {med(sizes) // 1024} KB"
    )
    if args.provider:
        for _ in range(args.provider_n):
            _, message = asyncio.run(_ping(args.provider, cfg))
            print(f"{args.provider}: {message}")
    return 0


# ---------------------------------------------------------------------- models
def cmd_models(args) -> int:
    """Public model list of OpenRouter or Vercel AI Gateway, no key sent."""
    from . import catalog

    cfg = _config_from_args(args)
    try:
        cat = catalog.load(args.catalog_vendor, cfg, refresh=args.refresh)
    except (catalog.CatalogError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    models = cat.filtered(vision=args.vision, tools=args.tools)
    if args.json:
        print(json.dumps(catalog.to_json(cat, models), indent=1))
        return 0
    wants = " and ".join(w for w, on in (("take images", args.vision), ("call tools", args.tools)) if on)
    print(
        f"{cat.vendor} models{' that ' + wants if wants else ''}: {len(models)} of {len(cat.models)} "
        f"(catalog from {cat.date}, {cat.source})"
    )
    for m in models:
        mark = "  tested with Freefall" if m.tested else ""
        caps = ",".join(c for c, on in (("images", m.vision), ("tools", m.tools)) if on) or "-"
        print(f"  {cat.vendor}:{m.id:<48} {caps:<13}{mark}")
    if not args.vision or not args.tools:
        print(f"Freefall needs both: freefall models --provider {cat.vendor} --vision --tools")
    return 0


# ------------------------------------------------------------------------ main
STT_LANGUAGE_HELP = (
    "spoken language as an ISO 639-1 code (es, fr, de, pt-BR, ar, hi, zh, ja, ko, ru ...) "
    "or auto (default): sent to speech-to-text and named in the planner prompt"
)


class _ExactArgs(argparse.ArgumentParser):
    """No flag abbreviations: `--yes` is not `--yes-live` and `--no-c` is not
    `--no-confirm` (public #63: a shortened flag could turn a run's checks off
    past a rule that looks for the full name). Subcommands inherit it, since
    argparse builds them from the parent's class."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    p = _ExactArgs(
        prog="freefall",
        description="Voice-and-screen computer-use agent for macOS and Windows",
    )
    p.add_argument("--version", action="version", version=f"freefall {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--config", help="TOML config path")
        sp.add_argument(
            "--key-env",
            action="append",
            metavar="VENDOR=ENV",
            help="read VENDOR's key from env var ENV (e.g. anthropic=MY_CLAUDE_KEY)",
        )
        sp.add_argument("--display", type=int, help="0 = display under cursor (default), N = Nth display")
        sp.add_argument(
            "--exclude-app", action="append", metavar="BUNDLE_ID", help="hide an app from capture (macOS only)"
        )
        sp.add_argument("--capture-backend", default="auto", choices=["auto", "sck", "mss"])

    def planner_options(sp):
        sp.add_argument(
            "--escalate-model", help="Optional vendor:model for stuck turns (up to three in a row, five per task)"
        )
        sp.add_argument("--planner-tools", choices=("auto", "on", "off"), help="Native planner calls (default off)")
        sp.add_argument("--provider", "--model", help="vendor:model, e.g. openrouter:openai/gpt-6.1-terra")

    r = sub.add_parser("run", help="run the agent loop")
    common(r)
    planner_options(r)
    r.add_argument(
        "--decider",
        help="local | openai:gpt-6-luna | gemini-decision[:gemini-decision-2] | structured:<provider> | jev | nemotron",
    )
    r.add_argument(
        "--text",
        action=_TextAction,
        help="task text; give it once per task for a task list, run one after another",
    )
    r.add_argument("--voice", action="store_true", help="listen on the microphone")
    r.add_argument("--voice-file", help="use a 16-bit WAV file as the microphone")
    r.add_argument(
        "--stt",
        help="speech-to-text spec, e.g. openai:gpt-4o-mini-transcribe, deepseek:asr, or parakeet:v3 or "
        f"whisper-local to keep the audio on {THIS_COMPUTER} (setup: the README section Voice that stays on your Mac)",
    )
    r.add_argument("--stt-language", metavar="CODE", help=STT_LANGUAGE_HELP)
    r.add_argument(
        "--voice-hangover",
        choices=("adaptive", "fixed"),
        help="--voice end of speech: adaptive (default; waits longer after longer speech, up to 2.5 s) or fixed "
        "(500 ms of silence, as before)",
    )
    mode = r.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="print commands, inject nothing (default)")
    mode.add_argument("--live", action="store_true", help="inject real input")
    r.add_argument("--yes-live", action="store_true", help="skip the interactive live-mode confirmation")
    r.add_argument(
        "--accept-whole-screen",
        action="store_true",
        help="confirm whole-screen sharing non-interactively (persists consent for this provider/model)",
    )
    r.add_argument("--max-turns", type=int, help="turn limit (default: 10 with --live, 6 in dry-run)")
    r.add_argument("--fps", type=float)
    r.add_argument("--runs-dir")
    r.add_argument("--no-tap", action="store_true", help="disable the input monitor (dry-run only on Windows)")
    r.add_argument(
        "--no-confirm", action="store_true", help="never ask before sending, deleting, paying or entering credentials"
    )
    r.add_argument("--quiet", action="store_true", help="hide mapped OS events")
    r.set_defaults(func=cmd_run)

    d = sub.add_parser("doctor", help="check permissions, keys and providers")
    common(d)
    d.add_argument("--ping", action="store_true", help="send a tiny request to each provider with a key")
    d.add_argument("--ping-spec", action="append", help="provider spec to ping (repeatable)")
    d.add_argument("--stt", help="check this speech-to-text spec instead of the configured one (e.g. whisper-local)")
    d.add_argument("--stt-language", metavar="CODE", help=STT_LANGUAGE_HELP)
    d.set_defaults(func=cmd_doctor)

    m = sub.add_parser("models", help="list a provider's public models (OpenRouter, Vercel AI Gateway); no key is sent")
    m.add_argument("--config", help="TOML config path")
    m.add_argument("--provider", dest="catalog_vendor", required=True, choices=["openrouter", "vercel"])
    m.add_argument("--vision", action="store_true", help="only models that take images")
    m.add_argument("--tools", action="store_true", help="only models that call tools")
    m.add_argument("--json", action="store_true", help="machine-readable output (for the app's model picker)")
    m.add_argument("--refresh", action="store_true", help="fetch now instead of using the cache (24 h)")
    m.set_defaults(func=cmd_models)

    rp = sub.add_parser("replay", help="print a recorded run (JSONL) with its timing table")
    rp.add_argument("run", nargs="?", help="run file or directory (default: latest log in the configured runs_dir)")
    rp.set_defaults(func=cmd_replay)

    b = sub.add_parser("bench", help="measure capture and provider latency, or Live mode vs the planner (bench live)")
    common(b)
    b.add_argument("target", nargs="?", default="capture", choices=["capture", "live"])
    b.add_argument("-n", type=int, default=10)
    b.add_argument("--provider", help="also ping this provider")
    b.add_argument("--provider-n", type=int, default=3)
    lb = b.add_argument_group("bench live (FixtureApp, background mode, scripted WAV request)")
    lb.add_argument("--runs", type=int, default=10)
    lb.add_argument("--modes", default="live,planner", help="comma list: live, planner")
    lb.add_argument(
        "--clients",
        default="headless",
        help="comma list: headless, overlay (the client with the companion overlay the app shows)",
    )
    lb.add_argument("--live-provider", default="gemini-live:gemini-live-1")
    lb.add_argument(
        "--planner", default="gemini-computer-use:gemini-3.5-flash-lite", help="provider for the planner loop"
    )
    lb.add_argument("--decider", help="decider for the safety gate and check (default from config)")
    lb.add_argument("--stt", help="speech-to-text for the planner path")
    lb.add_argument("--freefall", help="path to the native client (default app/build/freefall-client)")
    lb.add_argument("--fixture", help="path to FixtureApp.app (default app/build/FixtureApp.app)")
    lb.add_argument("--wav", help="request WAV (16-bit mono); default: generated with `say`")
    lb.add_argument("--timeout", type=float, default=40.0, help="seconds per run")
    lb.add_argument("--pause", type=float, default=2.0, help="seconds between runs")
    lb.add_argument("--out-dir", help="logs and results.json (default: a temp dir)")
    lb.add_argument("--json", help="also copy results.json here")
    b.set_defaults(func=cmd_bench)
    serve = sub.add_parser("serve", help="listen for v1 app sessions")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a non-loopback --host on a trusted network. Needs FREEFALL_MCP_TOKEN (32+ printable ASCII "
        "characters): every client must send it as Authorization: Bearer <token> "
        "(FREEFALL_ALLOW_REMOTE_WS=1 in the environment does the same as this flag). Freefall's own clients do "
        "not send the token yet, so reach a remote brain through an SSH tunnel to its loopback port",
    )
    serve.add_argument("--port", type=int, default=8765)
    planner_options(serve)
    for key in ("decider", "stt", "config"):
        serve.add_argument("--" + key)
    serve.add_argument(
        "--app-provider",
        metavar="SPEC",
        help="the app's model choice: used unless the config file or the environment sets provider",
    )
    serve.add_argument("--stt-language", metavar="CODE", help=STT_LANGUAGE_HELP)
    serve.add_argument("--runs-dir", help="write a JSONL timing log per app session here (local only)")
    serve.add_argument("--pointer", help="pointer lane for `point` lines: dexter or dexter:ws://host:port/ws")
    serve.add_argument(
        "--only-named-hosted",
        action="store_true",
        help="use a hosted safety checker or speech-to-text only when you named it (config file, "
        "FREEFALL_DECIDER / FREEFALL_STT or --decider / --stt), never just because its key is set",
    )
    serve.set_defaults(func=cmd_serve)
    speech = sub.add_parser("speech-model", help="on-device speech-to-text: download, check or remove the model")
    speech.add_argument("action", choices=["install", "status", "remove"])
    speech.add_argument(
        "model",
        nargs="?",
        default="parakeet:v3",
        choices=["parakeet:v3", "canary:180m-flash", "whisper:small", "whisper:turbo"],
    )
    speech.set_defaults(func=cmd_speech_model)
    mcp = sub.add_parser("mcp", help="expose local brain tools over stdio or HTTP")
    mcp.add_argument("--http", metavar="127.0.0.1:8766")
    mcp.set_defaults(func=cmd_mcp)
    from .update import add_parser as add_update_parser

    add_update_parser(sub)  # freefall update check|download (design: src/freefall/update.py)

    notes = sub.add_parser("notes", help="per-app notes: instructions the model follows in one app only")
    notes.add_argument("--config", help="TOML config path")
    notes.add_argument("--json", action="store_true", help="one JSON object (Freefall.app reads it)")
    nsub = notes.add_subparsers(dest="notes_cmd")
    nsub.add_parser("list", help="show every app's notes (the default)")
    na = nsub.add_parser("add", help='add a note for an app: freefall notes add Mail "Sign emails with Best, Sam"')
    na.add_argument("app")
    na.add_argument("text")
    nr = nsub.add_parser("remove", help="forget every note for an app")
    nr.add_argument("app")
    nsub.add_parser("clear", help="forget all notes for all apps")
    notes.set_defaults(func=cmd_notes)
    return p


def _running_apps() -> list[tuple[str, str]]:
    """(bundle file name, name macOS shows) for each running app; empty off
    macOS or without AppKit."""
    if sys.platform != "darwin":
        return []
    try:
        from AppKit import NSWorkspace
    except Exception:
        return []
    out = []
    for running in NSWorkspace.sharedWorkspace().runningApplications():
        shown, url = running.localizedName(), running.bundleURL()
        if shown and url is not None:
            out.append((str(url.lastPathComponent()), str(shown)))
    return out


def cmd_notes(args) -> int:
    from .app_notes import MAX_APPS, MAX_CHARS, MAX_LINES, AppNotes, AppNotesError, shown_name_hint

    try:
        cfg = _config_from_args(args)
    except ConfigError as exc:
        if not getattr(args, "json", False):
            raise
        # Freefall.app shows this line in Settings instead of a silent failure.
        message = f"The brain's config file has an error, so notes cannot be read or changed until it is fixed: {exc}"
        print(json.dumps({"ok": False, "error": message, "app": None, "apps": {}, "enabled": True}))
        return 2
    store = AppNotes.in_data_dir(cfg.data_dir)
    if getattr(args, "json", False):
        return _notes_json(args, cfg, store)
    try:
        match args.notes_cmd or "list":
            case "add":
                app, lines = store.add(args.app, args.text)
                print(f"{app}: {len(lines)} of {MAX_LINES} notes")
                if shown := shown_name_hint(app, _running_apps()):
                    print(
                        f'note: macOS shows this app as "{shown}" here, and notes are matched by that name, '
                        f'so these will not be used. Add them under it: freefall notes add "{shown}" "..."',
                        file=sys.stderr,
                    )
            case "remove":
                app = store.remove(args.app)
                if app is None:
                    print(f"no notes for {args.app.strip()}")
                    return 1
                print(f"removed the notes for {app}")
            case "clear":
                store.clear()
                print("removed all app notes")
            case _:
                notes = store.all()
                if not notes:
                    print('no app notes yet: freefall notes add <App> "<note>"')
                for app, lines in notes.items():
                    print(f"{app}:")
                    for line in lines:
                        print(f"  - {line}")
                print(
                    f"(up to {MAX_APPS} apps, {MAX_LINES} notes each, {MAX_CHARS} characters per note; "
                    f"stored in {store.path})"
                )
                if not cfg.app_notes:
                    print("note: app_notes is off in the config, so these are not sent to the model")
    except AppNotesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _notes_json(args, cfg, store) -> int:
    """One JSON object for Freefall.app (Settings > Privacy): the outcome, the
    app name the notes are stored under, every app's notes, and whether notes
    are sent at all. Exit 0 when the action worked. ASCII only (\\u escapes,
    which Swift decodes): the output survives any locale's stdout encoding."""
    from .app_notes import AppNotesError

    out = {"ok": True, "error": None, "app": None, "apps": {}, "enabled": bool(cfg.app_notes)}
    try:
        match args.notes_cmd or "list":
            case "add":
                out["app"], _ = store.add(args.app, args.text)
            case "remove":
                out["app"] = store.remove(args.app)
                if out["app"] is None:
                    out.update(ok=False, error=f"no notes for {args.app.strip()}")
            case "clear":
                store.clear()
    except AppNotesError as exc:
        out.update(ok=False, error=str(exc))
    try:
        out["apps"] = store.all()  # what is stored now, also after a refused change
    except AppNotesError as exc:
        out.update(ok=False, error=out["error"] or str(exc))
    print(json.dumps(out, ensure_ascii=True))
    return 0 if out["ok"] else 1


# Speech-to-text a planner's own key can pay for, used by an app-started
# brain when the configured one (OpenAI by default) has no key.
PLANNER_STT = {"deepseek": "deepseek:asr", "gemini": "gemini:gemini-3.5-flash-lite"}


def serve_notes(cfg: Config) -> list[str]:
    """Adjust cfg for an unattended brain and say what changed, in plain words."""
    notes = list(cfg.kept_local)  # public #1220, applied by load_config
    if not _vendor_has_key(cfg, cfg.decider):
        notes.append(f"safety checker {cfg.decider} has no key, using the offline 'local' checker")
        cfg.decider = "local"
    own_stt = PLANNER_STT.get(_key_vendor(cfg.provider) or "")
    if own_stt and not _vendor_has_key(cfg, cfg.stt) and _vendor_has_key(cfg, cfg.provider):
        # Only the planner's own company: it already gets the screen, so
        # voice never goes to a company the app did not name.
        notes.append(f"speech-to-text {cfg.stt} has no key, using {own_stt}")
        cfg.stt = own_stt
    if not _vendor_has_key(cfg, cfg.stt):
        # As the checker above: a speech-to-text without its key is never
        # reported in session.created as a company the app must name (public
        # #1250), and push to talk says to pick a speech model instead.
        notes.append(
            f"speech-to-text {cfg.stt} has no key, so push to talk is off until you pick a speech model "
            "on this computer or give it its key"
        )
        cfg.stt = "off"
    from_app = os.environ.get(APP_KEYS_ENV)
    key_vendor = _key_vendor(cfg.provider)
    from .providers import spec_problem

    if why := spec_problem(cfg.provider):
        # public #2487: said at start, not as a bad_event on the first request.
        notes.append(f"{why}: every request will fail until you name one, then restart this brain")
    elif not _vendor_has_key(cfg, cfg.provider):
        env = KEY_ENV_FOR.get(key_vendor or "", f"a {key_vendor} key")
        if from_app is not None:
            notes.append(
                f"model {cfg.provider} needs {env}, which is not saved in Freefall.app: tasks will fail "
                "until you paste it in Settings > Models or pick another model"
            )
        elif sys.platform == "win32":
            notes.append(
                f"model {cfg.provider} needs {env}, which is not set. Tasks will fail until you add "
                f"{env} to your user environment variables and restart both the brain and Freefall, "
                "or pick another model."
            )
        else:
            note = (
                f"model {cfg.provider} needs {env}, which is not set: tasks will fail until you export "
                f"{env}=... before starting this brain, or pick another model."
            )
            if sys.platform == "darwin":
                note += " Keys saved in Freefall.app reach only the brain the app starts"
            notes.append(note)
    elif key_vendor is not None:
        src = cfg.api_key_source(key_vendor)
        supplied = set(filter(None, (from_app or "").split(",")))
        where = "from Freefall.app (Keychain)" if src in supplied else "from this environment"
        notes.append(f"model {cfg.provider} uses {src}, {where}")
    from .audio.languages import language_name
    from .audio.local_speech import LOCAL_VENDOR

    if split_spec(cfg.stt)[0] == LOCAL_VENDOR:
        from .audio.stt import LocalURLError, loopback_url, safe_url, setting_detail

        try:
            notes.append(
                f"speech-to-text {cfg.stt} at {safe_url(loopback_url(cfg.base_url_unchecked(LOCAL_VENDOR)))}: "
                f"audio stays on {THIS_COMPUTER}"
            )
        except LocalURLError as exc:
            reason = setting_detail(str(exc), cfg.base_url_unchecked(LOCAL_VENDOR))
            notes.append(f"speech-to-text {cfg.stt} is refused: {reason}")
    if report := _voice_language_report(cfg):
        description, advice = report
        notes.append(f"{description} {advice}" if advice else f"{cfg.stt} is selected. {description}")
    elif spoken := language_name(cfg.stt_language):
        notes.append(f"spoken language: {spoken} ({cfg.stt_language})")
    return notes


def interpreter_line(executable: str | None = None, prefix: str | None = None, base_prefix: str | None = None) -> str:
    """One startup line naming the Python that runs this brain, so a log shows
    whether the app used its bundled runtime, a venv, or another Python."""
    import platform

    exe = executable or sys.executable
    prefix = prefix or sys.prefix
    base_prefix = base_prefix or sys.base_prefix
    p = Path(prefix)
    if p.name == "python" and p.parent.name == "brain":
        # The macOS app ships a manifest beside its brain; the Windows MSI
        # ships the same brain/python layout without one (#1048).
        origin = "bundled in Freefall.app" if (p.parent / "manifest.json").exists() else "bundled"
    elif prefix != base_prefix:
        origin = f"venv {prefix}"
    elif p.name == "python" and (p.parent / "AppRun").is_file() and (p.parent / "usr/bin/freefall-linux").is_file():
        origin = "bundled in Freefall AppImage"
    else:
        origin = "not bundled"
    return f"brain python: {exe} (Python {platform.python_version()}, {origin})"


def exit_with_app(stdin=None) -> None:
    """Freefall.app keeps our stdin open; when the app goes away (even a crash
    or force quit) stdin closes and the brain it started exits with it, so a
    stale brain with old keys never outlives the app. The SIGTERM runs the
    normal shutdown (run_until_terminated), with its hard stop."""
    import signal
    import threading

    if stdin is not None:
        read = stdin.read
    else:
        # os.read, not sys.stdin.buffer: a thread blocked in the buffered
        # reader aborts the interpreter at exit (_enter_buffered_busy) once
        # the brain shuts down cleanly.
        fd = sys.stdin.fileno()

        def read(n):
            return os.read(fd, n)

    def watch():
        try:
            while read(4096):
                pass
        except (OSError, ValueError):
            pass
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, name="exit-with-app", daemon=True).start()


SHUTDOWN_GRACE_S = 5.0  # a brain whose shutdown hangs is stopped hard after this


def run_until_terminated(main, *, grace=SHUTDOWN_GRACE_S, hard_stop=None) -> bool:
    """asyncio.run(main()), where a SIGTERM shuts down like Ctrl+C (public
    #1931): the main task is cancelled, so serve's finally blocks and every
    Session.close run (held input let go, the task store and logs closed).
    The app quits or restarts its brain with SIGTERM; before, the default
    action killed it at once and none of that ran.

    A second SIGTERM kills at once (the default action is back), and a
    shutdown still running after `grace` seconds ends with `hard_stop`
    (os._exit(143)), so a stuck brain never outlives the app. Returns True
    when a SIGTERM ended the run. Windows has no loop signal handlers: there
    it is plain asyncio.run."""
    import signal
    import threading

    stop = hard_stop or (lambda: os._exit(143))
    ended_by_term = False

    async def runner():
        nonlocal ended_by_term
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()

        def on_term():
            nonlocal ended_by_term
            ended_by_term = True
            loop.remove_signal_handler(signal.SIGTERM)  # a second one kills at once
            timer = threading.Timer(grace, stop)
            timer.daemon = True
            timer.start()
            print("brain: SIGTERM, shutting down", flush=True)
            task.cancel()

        with suppress(NotImplementedError, RuntimeError, ValueError, AttributeError):
            loop.add_signal_handler(signal.SIGTERM, on_term)
        try:
            return await main()
        except asyncio.CancelledError:
            if ended_by_term:
                return None
            raise
        finally:
            with suppress(NotImplementedError, RuntimeError, ValueError, AttributeError):
                loop.remove_signal_handler(signal.SIGTERM)

    asyncio.run(runner())
    return ended_by_term


def cmd_serve(args):
    from .server import bind_address, check_serve_host, serve
    from .typed_text import scrub_console

    allow_remote = bool(getattr(args, "allow_remote", False))
    try:
        remote_warning = check_serve_host(args.host, args.port, allow_remote)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # The app keeps this process's output as brain.log: a typed value in any
    # line (an error, a traceback) prints as its length and kind only.
    scrub_console()
    cfg = _config_from_args(args)
    if getattr(args, "runs_dir", None):
        cfg.log_sessions = True
    if getattr(args, "only_named_hosted", False):
        from .safety.egress import keep_unnamed_local

        cfg.kept_local += keep_unnamed_local(cfg, "this brain sends data only to hosted services you named")
    print(interpreter_line(), flush=True)
    if cfg.provider_note:
        print(f"note: {cfg.provider_note}", flush=True)
    for note in serve_notes(cfg):
        print(f"note: {note}", flush=True)
    if os.environ.get("FREEFALL_EXIT_WITH_APP") == "1":
        exit_with_app()
    from .audio import local_speech

    if local_speech.is_local(cfg.stt):
        if why := local_speech.problem(cfg.stt):
            print(f"note: push to talk will not work yet. {why}", flush=True)
        local_speech.preload(cfg.stt)
    if cfg.pointer and cfg.pointer.strip().lower() not in ("off", "none"):
        from .point import PointerError, pointer_url

        try:
            print(
                f"pointer lane: {cfg.pointer} at {pointer_url(cfg.pointer, cfg)} "
                "(used only by clients with a target app)",
                flush=True,
            )
        except PointerError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    # A port outside 0-65535 reaches bind() as an OverflowError traceback, and
    # a host that cannot be resolved reaches it as socket.gaierror: both are
    # values the user typed, so say which one is wrong instead of crashing.
    if not 0 <= args.port <= 65535:
        print(f"error: port must be 0-65535, got {args.port}", file=sys.stderr)
        return 2

    if remote_warning:
        print(f"warning: {remote_warning}", file=sys.stderr, flush=True)
    if notice := gate_profile_notice(cfg):
        print(notice, file=sys.stderr, flush=True)  # only off main: main's output is unchanged

    def listening():
        # Printed only once the port is bound: a port already in use used to
        # print "listening" first and the error after it (#1048).
        print(
            f"brain listening on ws://{bind_address(args.host, args.port)}/v1/session "
            f"(provider={cfg.provider} decider={cfg.decider})",
            flush=True,
        )

    try:
        run_until_terminated(
            lambda: serve(args.host, args.port, cfg, on_listening=listening, allow_remote=allow_remote)
        )
    except OSError as exc:
        # 48 on macOS, 98 on Linux; Windows sockets report WSAEADDRINUSE (10048).
        if exc.errno in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", None)):
            check = f"netstat -ano | findstr :{args.port}" if sys.platform == "win32" else f"lsof -i :{args.port}"
            print(
                f"error: port {args.port} is in use by another program (another brain, or an app such as "
                f"Docker Desktop; check with: {check}). Start the brain with --port {args.port + 1} "
                "and point the client at the same port.",
                file=sys.stderr,
            )
            return 2
        if isinstance(exc, socket.gaierror):
            print(f"error: cannot listen on {args.host}:{args.port}: {exc.strerror or exc}", file=sys.stderr)
            return 2
        raise
    except KeyboardInterrupt:
        return 0


def cmd_speech_model(args):
    """Short lines Freefall.app reads. status: "unavailable" (wrong Python), or
    "needs-runtime" if the local-stt extra is missing, then "<spec>
    ready|missing" per model. install: "progress 0.42" lines, then "ready"
    or "error <why>". The local-stt extra ships with the brain; nothing here
    installs Python packages."""
    import signal
    import threading

    from .audio import local_speech

    if args.action == "remove":
        try:
            local_speech.remove(args.model)
        except local_speech.LocalSpeechError as exc:
            print(f"error {exc}", flush=True)
            return 1
        print("missing", flush=True)
        return 0
    runtime = local_speech.runtime_available()
    if args.action == "status":
        if not local_speech.python_supported():
            print("unavailable", flush=True)
            print(local_speech.UNSUPPORTED, file=sys.stderr)
            return 0
        if not runtime:
            print("needs-runtime", flush=True)
        for spec in local_speech.MODELS:
            print(spec, "ready" if runtime and local_speech.installed(spec) else "missing", flush=True)
        return 0
    # Cancel in the app is a SIGTERM: exit through the cleanup, which deletes
    # the partial file.
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    shown = -1

    def progress(p):
        nonlocal shown
        if int(p * 100) > shown:
            shown = int(p * 100)
            print(f"progress {p:.2f}", flush=True)

    try:
        if not local_speech.python_supported():
            raise local_speech.LocalSpeechError(local_speech.UNSUPPORTED)
        if not runtime:
            raise local_speech.LocalSpeechError(local_speech.NO_RUNTIME)
        local_speech.install(args.model, progress)
    except local_speech.LocalSpeechError as exc:
        print(f"error {exc}", flush=True)
        return 1
    print("ready", flush=True)
    return 0


def cmd_mcp(args):
    from .mcp import run

    run(args.http)


def main(argv: list[str] | None = None) -> int:
    from .redact import install_output_redaction

    # No key reaches the terminal or the app's brain log, from any code path:
    # prints, errors, warnings, log records and uncaught tracebacks alike.
    install_output_redaction()
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
