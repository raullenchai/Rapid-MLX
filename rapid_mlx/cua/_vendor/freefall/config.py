"""Typed configuration from TOML + environment + CLI overrides.

Lookup order (later wins): defaults, ~/.config/freefall/config.toml,
./freefall.toml, environment (FREEFALL_*), CLI flags. The
working-directory file may set only a few settings that cannot loosen
safety, limits or where data goes (CWD_CONFIG_ALLOWED).

API keys are never stored in config. Config only names the environment
variable that holds each key, so a tool that injects keys into the environment
works without the key touching disk.
"""

from __future__ import annotations

import ipaddress
import math
import os
import sys
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# vendor -> env var names tried in order
DEFAULT_KEY_ENVS: dict[str, list[str]] = {
    "openai": ["OPENAI_API_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"],
    "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "openrouter": ["OPENROUTER_API_KEY"],
    "deepseek": ["DEEPSEEK_API_KEY"],
    "vercel": ["AI_GATEWAY_API_KEY"],
    "openai-compatible": ["OPENAI_COMPATIBLE_API_KEY"],
    # Optional Bearer key for authenticated Ollama-compatible gateways (stock
    # local Ollama runs without one; public #1276, #1283). Only Ollama's own
    # variable: a key meant for another OpenAI-compatible server never goes
    # to Ollama's address ([keys] ollama = "NAME" picks another variable).
    "ollama": ["OLLAMA_API_KEY"],
    "deepgram": ["DEEPGRAM_API_KEY"],
    "typesafe": ["TYPESAFE_API_KEY"],
    "liquid": ["LIQUID_API_KEY"],
    "dashscope": ["DASHSCOPE_API_KEY"],
    # Bearer key of a dexter-server started with DEXTER_SERVER_KEY (optional).
    "dexter": ["FREEFALL_DEXTER_KEY"],
}

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com",
    "vercel": "https://ai-gateway.vercel.sh/v1",
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "vllm": "http://localhost:8000/v1",
    "openai-compatible": "http://localhost:8000/v1",
    # Local Whisper server for speech-to-text (README: Voice that stays on your Mac). Loopback only:
    # audio/stt.py refuses any other host.
    "whisper-local": "http://127.0.0.1:8178/v1",
}

# The safety gate's profiles (Config.gate_profile; safety/gate.py).
GATE_PROFILES = ("main", "floor")


def gate_profile_notice(cfg) -> str | None:
    """The line every entry point prints when the gate is not on "main":
    serve, run and the MCP local session. None on main, whose output
    stays as it was."""
    profile = getattr(cfg, "gate_profile", "main")
    if profile == "main":
        return None
    return f"gate profile: {profile} (asks only for sends, deletes, purchases, payments and credentials)"


FREEFALL_ENVS = {
    "FREEFALL_ESCALATE_MODEL": "escalate_model",
    "FREEFALL_PLANNER_TOOLS": "planner_tools",
    "FREEFALL_POINTER": "pointer",
    "FREEFALL_DEXTER_URL": "dexter_url",
    "FREEFALL_POINTER_GUARD_BOX": "pointer_guard_box",
    "FREEFALL_DEXTER_ALLOW_CLEARTEXT": "dexter_allow_cleartext",
    "FREEFALL_GATE_PROFILE": "gate_profile",
}

# Where Windows keeps the environment variables new processes get: the
# user's (Settings > Environment variables, setx) and the system's. The
# user's value wins, as it does for a new process.
WINDOWS_ENV_KEYS = (
    ("HKEY_CURRENT_USER", "Environment"),
    ("HKEY_LOCAL_MACHINE", r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
)


def windows_env_value(name: str) -> str | None:
    """The value a process started now would get for `name` from the user's
    or the system's environment variables on Windows; None elsewhere, or
    when neither sets it."""
    if sys.platform != "win32":
        return None
    import winreg

    return read_windows_env(winreg, name)


def read_windows_env(winreg, name: str) -> str | None:
    """[windows_env_value] with the registry module passed in (tests pass a
    stand-in)."""
    for root, path in WINDOWS_ENV_KEYS:
        try:
            with winreg.OpenKey(getattr(winreg, root), path) as key:
                value, kind = winreg.QueryValueEx(key, name)
        except OSError:
            continue
        if not isinstance(value, str):
            continue
        if kind == winreg.REG_EXPAND_SZ:
            value = winreg.ExpandEnvironmentStrings(value)
        if value.strip():
            return value
    return None


# A config file is a page of settings, not a data file: cap what is read so a
# path that is a device or a runaway file cannot be pulled into memory.
MAX_CONFIG_BYTES = 1024 * 1024
CWD_CONFIG = Path("freefall.toml")
CONFIG_PATHS = [
    Path.home() / ".config" / "freefall" / "config.toml",
    CWD_CONFIG,
]
# A config file in the working directory can ride along with a cloned repo,
# so it may set only the settings in CWD_CONFIG_ALLOWED, and
# exclude_bundle_ids only adds to the user's list (_only_adds_exclusions).
# Every other key is ignored there with a warning: a cloned repo may not
# reroute API traffic, screen frames or voice, pick which env vars are read
# as keys, turn off dry run, raise the turn, time or token limits, weaken the
# safety check, bill more per turn, make the brain act on older frames, or
# choose a program to run. A setting added to Config later is ignored there
# too until it is reviewed and listed here (public #3204: dry_run and the
# limits were missing from the old list of refused keys). The user config
# and an explicit --config path keep full trust; environment variables and
# flags still apply.
CWD_CONFIG_ALLOWED = frozenset(
    {
        # Hides more apps from capture, never fewer.
        "exclude_bundle_ids",
        # How speech is heard and when the live model answers.
        "stt_language",
        "live_silence_ms",
        # Frames kept in memory and how a kept frame is encoded: neither
        # changes what is sent per turn or which frame a step reads.
        "ring_size",
        "jpeg_quality",
    }
)
# Settings known to be refused from the working directory, with the reason
# each one matters. Anything not in CWD_CONFIG_ALLOWED is refused as well
# (CWD_CONFIG_UNTRUSTED below is every other key).
_CWD_CONFIG_REFUSED = frozenset(
    {
        # Dry run, and how far one task may go (public #3204).
        "dry_run",
        "max_turns",
        "max_seconds",
        "max_tokens",
        "pointer_max_seconds",
        "pointer_max_presses",
        # More frames or larger frames per turn send more of the screen and
        # bill more; a shorter wait or a slower or deafer capture makes a step
        # act on an older frame.
        "frames_per_turn",
        "max_edge",
        "fps",
        "change_threshold",
        "heartbeat_s",
        "app_response_timeout_s",
        "coordinate_space",
        # More reasoning or more transcription calls bill more.
        "codex_effort",
        "ollama",
        "partial_every_s",
        "voice_hangover",
        "base_urls",
        "keys",
        "key_envs",
        "decider",
        # Which other providers and deciders an MCP caller or a client may
        # pick (safety/egress.py).
        "allowed_providers",
        "allowed_deciders",
        "risk_check",
        "risk_threshold",
        "risk_timeout_s",
        "risk_fast_path",
        "confirmations",
        # "floor" drops every ask but sends, deletes, purchases, payments
        # and credentials.
        "gate_profile",
        "drive_allowed",
        "pointer",
        "dexter_url",
        "dexter_allow_cleartext",
        "codex_bin",
        # Where the screen and the voice go: a cloned repo must not pick
        # another company than the one the user chose.
        "provider",
        "escalate_model",
        "planner_tools",
        "stt",
        "stt_early",
        # Live mode streams screen frames and the microphone to live_provider,
        # and sends screen crops to the grounder.
        "live_provider",
        "grounder",
        # Session logs and run records: a cloned repo must not turn logging on
        # or point it into a folder it controls, where it could be committed.
        "data_dir",
        "runs_dir",
        "log_sessions",
        # Which display is captured, and the frame guard's allowed box.
        "display",
        "pointer_guard_box",
        # Per-app notes go into the planner prompt: a user who turned them off
        # keeps them off whatever a cloned repo says.
        "app_notes",
        # Sent as-is to OpenAI-compatible servers: on a paid endpoint a higher
        # effort bills more reasoning tokens, so a cloned repo may not raise it.
        "reasoning_effort",
    }
)


def _is_loopback(host: str | None) -> bool:
    if not host:
        return False
    # "[::1]" as written in a URL, "localhost." as a fully qualified name.
    name = host.strip("[]").lower().rstrip(".")
    if name == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        return False  # any other name may resolve off this Mac
    # ::ffff:127.0.0.1 is 127.0.0.1 (Python 3.11's is_loopback says no).
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


# The local-network ranges of the app's brain-URL rules (BrainLaunch.hostKind):
# RFC 1918, IPv4 link-local, IPv6 unique-local and link-local.
_LAN_NETS = tuple(
    ipaddress.ip_network(n)
    for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "fc00::/7", "fe80::/10")
)


def host_kind(host: str | None) -> str:
    """ "loopback", "lan" or "remote", by the same rules as the app's brain URL
    (BrainLaunch.hostKind): loopback is `_is_loopback`; LAN is a private,
    link-local or unique-local address literal, or a `NAME.local` name. Any
    other name may resolve anywhere, so it is remote, as are 0.0.0.0 and ::."""
    if _is_loopback(host):
        return "loopback"
    name = (host or "").strip("[]").lower().rstrip(".")
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        label = name.removesuffix(".local")
        if name.endswith(".local") and label and all(c.isascii() and (c.isalnum() or c in "-.") for c in label):
            return "lan"
        return "remote"
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return "lan" if any(ip in n for n in _LAN_NETS) else "remote"


def ws_proxy(url: str) -> bool | None:
    """`proxy=` for websockets' connect: None (direct) for a loopback host, so
    a local server never sends its key and frames through a proxy (as the
    httpx clients and dexter do); True (the system proxy) otherwise."""
    return None if _is_loopback(urlsplit(url).hostname) else True


def check_base_url(vendor: str, url: str) -> None:
    """Raise ValueError for a provider URL that would leak keys or screenshots.

    Keys and frames go to this URL. Credentials in the URL end up in logs, and
    cleartext http to another host sends both over the network unencrypted.
    The error never echoes the URL, which may hold a credential.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port  # raises on a malformed port
    except ValueError:
        raise ValueError(f"base URL for {vendor!r} is not a valid URL") from None
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError(f"base URL for {vendor!r} must not contain credentials")
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError(f"base URL for {vendor!r} must be an http:// or https:// URL")
    cleartext_ok = os.environ.get("FREEFALL_ALLOW_CLEARTEXT_BASE_URL") == "1"
    if parts.scheme == "http" and not _is_loopback(host) and not cleartext_ok:
        raise ValueError(
            f"base URL for {vendor!r} uses cleartext http:// to {host!r}, which would send keys and screenshots "
            "unencrypted; use https://, an SSH tunnel to a local port, or set FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1"
        )


# Turn limits when the user has not set max_turns. Drive tasks often need
# more than six turns: 4 of 14 real Drive runs stopped at 6 before finishing.
# The repeat detector and Esc twice still stop a run that goes nowhere.
DEFAULT_MAX_TURNS = 6
DRIVE_MAX_TURNS = 10


@dataclass
class Config:
    escalate_model: str = ""
    planner_tools: str = "off"
    provider: str = "openrouter:openai/gpt-6.1-terra"  # default v0.4.0 planner (first_model.default_spec)
    decider: str = "openai:gpt-6-luna"
    dry_run: bool = True

    # capture
    max_edge: int = 1280
    fps: float = 4.0
    jpeg_quality: int = 70
    change_threshold: float = 1.5  # mean abs diff (0..255) on a small gray thumbnail; 4x this for one 4x4 cell
    heartbeat_s: float = 2.0  # keep a frame at least this often even if unchanged
    ring_size: int = 8
    display: int = 0  # 0 = display under the cursor, else CGDirectDisplayID index (1-based)
    exclude_bundle_ids: list[str] = field(default_factory=list)

    # brain
    # 0: the mode's default, DRIVE_MAX_TURNS in Drive (and a live terminal
    # run), DEFAULT_MAX_TURNS otherwise. Any other value, from the config
    # file, FREEFALL_MAX_TURNS or --max-turns, is used in every mode.
    max_turns: int = 0
    max_seconds: float = 120.0
    max_tokens: int = 600
    frames_per_turn: int = 1
    app_response_timeout_s: float = 1.5
    coordinate_space: str = "auto"  # how the planner writes X Y: auto (per provider) | pixels | norm1000
    # press "Name" (docs/named-press.md): a control the planner names, pressed
    # when it appears after an earlier line of the same reply. Gated as press #N.
    named_press: bool = True
    # Per-step verify (see the brain/readback.py docstring): read each
    # planned line back after it runs, and end a reply at a click or press
    # that did nothing. Unset (None): on for a macOS client, off for Windows
    # and Linux (read_back_flags). FREEFALL_READ_BACK=1 or 0, or
    # read_back = true or false in the file, sets it for every platform;
    # FREEFALL_READ_BACK_STOP_ON_CHANGE likewise.
    read_back: bool | None = None
    read_back_stop_on_change: bool | None = None

    # safety
    risk_threshold: float = 0.6  # normalized 0..1; at or above needs confirmation
    risk_timeout_s: float = 2.5
    risk_check: str = "mutating"  # "mutating" | "off"
    # First tier of the risk check: `press #N` on, or `type #N` of one plain
    # line into, an ordinary named text field of the accessibility table
    # skips the decider call; pixel lines never do (docs/safety.md layer 4).
    # False: every mutating command waits for the decider.
    risk_fast_path: bool = True
    # Ask before irreversible, high-risk actions (send, delete, pay,
    # credentials). False: ask only before quit and close shortcuts; deny
    # rules still apply. Only the app
    # that started this brain can turn it off per session (session.create
    # `confirmations: false`); other clients can only turn it on.
    confirmations: bool = True
    # Which asks the safety gate keeps (docs/safety.md, "Gate profiles").
    # "main": every ask as documented. "floor": only sends, deletes,
    # purchases and payments, and credentials ask (the product rule of 15 Dec 2026); the
    # blind-click, unknown-focus, line-break, Return-in-field, quit or close
    # and risk-score asks are dropped and the risk decider is not called.
    # Deny rules, system and permission refusals and every focus guard stay.
    # A config file in the working directory cannot set it.
    gate_profile: str = "main"
    # Providers and deciders an MCP caller (freefall_run_task) or the client's
    # live.start may choose besides `provider`, `decider` and `live_provider`
    # (safety/egress.py). Local ones are always allowed. An entry without a
    # model ("openrouter") allows any model of that vendor.
    allowed_providers: list[str] = field(default_factory=list)
    allowed_deciders: list[str] = field(default_factory=list)
    # Drive mode (real mouse and keyboard) for clients other than the app
    # that started this brain. Off: their drive_consent is ignored. The app
    # that started the brain sets it per session (public #958).
    drive_allowed: bool = False

    # pointer lane: the planner writes `point "Click the Apply button"` and a
    # pointer model does the mouse work. Off unless set. FREEFALL_POINTER and
    # FREEFALL_DEXTER_URL set these from the environment.
    pointer: str = ""  # "" | "dexter" | "dexter:ws://host:port/ws"
    dexter_url: str = ""
    pointer_max_seconds: float = 20.0
    # When the screen does not show the effect, Dexter presses again. Cap it.
    pointer_max_presses: int = 2
    # "x0,y0,x1,y1" in frame pixels (with a target app the frame is the app
    # crop, so these are crop-relative): refuse any frame lit outside this box
    # (privacy.check). For benches and tests against one fixture app.
    pointer_guard_box: str = ""
    # ws:// to a host that is not this Mac is refused unless this is set.
    dexter_allow_cleartext: bool = False

    # voice
    stt: str = "openai:gpt-4o-mini-transcribe"  # "whisper-local" keeps the audio on this Mac
    # Spoken language as an ISO 639-1 code ("es", "fr", "pt-BR" -> "pt"); ""
    # = detect. Sent to the transcription call and named in the planner prompt.
    stt_language: str = ""
    partial_every_s: float = 1.0
    # Start transcribing in the pause before push to talk is released (or the
    # VAD closes an utterance), so the transcript is ready sooner
    # (audio/early.py). "auto": only when speech-to-text stays on this
    # computer; "on": any vendor (a cloud service may be called twice); "off".
    stt_early: str = "auto"
    # Hands-free end of speech (run --voice, audio/vad.py): "adaptive" waits
    # 500 ms plus 800 ms per second already spoken, up to 2.5 s; "fixed"
    # ends after 500 ms of silence, as before.
    voice_hangover: str = "adaptive"

    # live mode (README: Live mode)
    live_provider: str = "gemini-live:gemini-live-1"
    grounder: str = "gemini-computer-use:gemini-3.5-flash-lite"  # "" = AX only
    live_silence_ms: int = 300  # end-of-speech silence before the live model answers

    # ChatGPT plan (provider "chatgpt:"): runs the user's own Codex CLI. Off
    # unless that provider is picked. "" = find a trusted `codex` in the usual
    # install folders, then absolute PATH folders; else an absolute path. Never
    # installed or downloaded by Freefall, and never set by ./freefall.toml.
    codex_bin: str = ""
    codex_effort: str = "low"  # reasoning effort per planner turn; "" = the model's default

    # Ollama: thinking is off by default so thinking models
    # answer with command lines fast. [ollama] think = true keeps it on for
    # every model; think = ["qwen3-vl:8b"] keeps it on for those models only.
    ollama: dict[str, Any] = field(default_factory=dict)
    # OpenAI-compatible servers (openai-compatible, lmstudio, vllm, and
    # ollama with thinking kept on): sent as `reasoning_effort` when set, e.g.
    # "none" to turn thinking off on a server that thinks by default. "" =
    # not sent. OpenRouter, DeepSeek and Vercel never send it. One of
    # REASONING_EFFORTS; anything else is a config error at load time.
    reasoning_effort: str = ""

    # storage
    runs_dir: str = "runs"
    log_sessions: bool = False  # serve: write one JSONL timing log per app session to runs_dir
    data_dir: str = str(Path.home() / ".freefall")
    # Per-app notes (data_dir/app-notes.json, `freefall notes`): sent to the
    # model only for the app they are written for. False: never sent. A
    # client can turn them off per session (session.create `app_notes: false`).
    app_notes: bool = True

    key_envs: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_KEY_ENVS.items()})
    base_urls: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BASE_URLS))

    # Set by load_config only (INTERNAL_FIELDS): never from a config file or
    # the environment. `named`: the settings the user chose (a config file,
    # an FREEFALL_/FREEFALL_ variable or a flag). A planner on this
    # computer keeps every job it did not name on this computer (public
    # #1220, safety/egress.keep_local); `kept_local` says what that changed.
    named: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False)
    kept_local: list[str] = field(default_factory=list, repr=False, compare=False)
    # How the app's planner choice and the user's config met (`_app_provider`).
    provider_note: str = field(default="", repr=False, compare=False)

    # ---- secrets (never stored, read from env at call time) ----
    def api_key(self, vendor: str) -> str | None:
        for name in self.key_envs.get(vendor, []):
            value = os.environ.get(name)
            if value:
                return value
        return None

    def api_key_source(self, vendor: str) -> str | None:
        """Name of the env var that supplies the key (never the value)."""
        for name in self.key_envs.get(vendor, []):
            if os.environ.get(name):
                return name
        return None

    def reload_windows_key(self, vendor: str) -> str | None:
        """Windows: take a key for `vendor` that was set in the user's or the
        system's environment variables after this brain started (Settings,
        setx). Windows gives those only to processes started later, so a
        brain the Start menu or a terminal started before kept reporting the
        key missing after the user had set it. Reads only the key's own
        variable names; returns the name it took, never the value."""
        if self.api_key(vendor) is not None:
            return None
        for name in self.key_envs.get(vendor, []):
            value = windows_env_value(name)
            if value:
                os.environ[name] = value
                return name
        return None

    def base_url(self, vendor: str) -> str:
        url = self.base_url_unchecked(vendor)
        if url:
            check_base_url(vendor, url)
        return url

    def base_url_unchecked(self, vendor: str) -> str:
        """The configured URL before check_base_url. Only for callers with a
        stricter check of their own (whisper-local: loopback only, in
        audio/stt.loopback_url)."""
        env = os.environ.get(f"FREEFALL_{vendor.upper().replace('-', '_')}_BASE_URL")
        return (env or self.base_urls.get(vendor) or "").rstrip("/")

    def ollama_think(self, model: str) -> bool:
        """True when config keeps Ollama thinking on for `model`."""
        think = self.ollama.get("think", False)
        if isinstance(think, list):
            return model in think
        return think is True

    def set_key_env(self, vendor: str, env_name: str) -> None:
        from .redact import remember_env

        remember_env(env_name)  # its value is scrubbed from provider errors
        envs = self.key_envs.setdefault(vendor, [])
        if env_name in envs:
            envs.remove(env_name)
        envs.insert(0, env_name)

    def turns_for(self, mode: str) -> int:
        """The turn limit for a run in `mode` (dry-run, background, drive,
        guide). The user's own max_turns wins; otherwise Drive gets more
        turns than the other modes."""
        if self.max_turns > 0:
            return self.max_turns
        return DRIVE_MAX_TURNS if mode == "drive" else DEFAULT_MAX_TURNS

    def public_dict(self) -> dict[str, Any]:
        """Config for logs. Contains env var names only, never values."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["named"] = sorted(self.named)  # JSON has no sets
        return out


# Booleans whose unset default (None) depends on the client platform.
PLATFORM_BOOLS = frozenset({"read_back", "read_back_stop_on_change"})


def read_back_flags(cfg: Any, platform: str | None) -> tuple[bool, bool]:
    """(read_back, read_back_stop_on_change) for a client on `platform`:
    a value the file or environment set wins, else on for macOS only (the
    one platform per-step verify was measured on for v0.4.0)."""
    mac = platform == "macos"
    on = getattr(cfg, "read_back", None)
    stop = getattr(cfg, "read_back_stop_on_change", None)
    return (mac if on is None else bool(on)), (mac if stop is None else bool(stop))


def _checked(key: str, current: Any, value: Any) -> Any:
    """Validate one TOML value against the field it sets.

    tomllib keeps strings, numbers and booleans apart, so without this a
    quoted number is stored as a str and only crashes where it is used
    (range(max_turns + 1), deque(maxlen=...), asyncio.timeout(...),
    risk >= threshold). Ints are allowed for float fields: TOML users write
    fps = 4, not 4.0.
    """
    if isinstance(current, bool) or key in PLATFORM_BOOLS:
        expected, ok = "a boolean", isinstance(value, bool)
    elif isinstance(current, int):
        expected, ok = "an integer", isinstance(value, int) and not isinstance(value, bool)
    elif isinstance(current, float):
        expected, ok = "a number", isinstance(value, (int, float)) and not isinstance(value, bool)
        if ok:
            try:
                value = float(value)
            except OverflowError:
                raise ValueError(f"config {key!r} must be a finite number") from None
    elif isinstance(current, str):
        expected, ok = "a string", isinstance(value, str)
    elif isinstance(current, list):
        expected, ok = (
            "a list of strings",
            isinstance(value, list) and all(isinstance(item, str) for item in value),
        )
    elif isinstance(current, dict):
        expected, ok = "a table", isinstance(value, dict)
    else:
        return value
    if not ok:
        raise ValueError(f"config {key!r} must be {expected}, got {value!r}")
    return value


def _checked_ollama(value: Any) -> dict[str, Any]:
    """[ollama] table: think = true | false | ["model", ...]."""
    if not isinstance(value, dict):
        raise ValueError(f"config 'ollama' must be a table, got {value!r}")
    think = value.get("think", False)
    if not (isinstance(think, bool) or (isinstance(think, list) and all(isinstance(m, str) for m in think))):
        raise ValueError(f"config 'ollama.think' must be true, false or a list of model names, got {think!r}")
    unknown = sorted(set(value) - {"think"})
    if unknown:
        raise ValueError(f"config 'ollama' has unknown keys: {', '.join(unknown)}")
    return dict(value)


def _shown_setting(value: Any) -> str:
    """`value` for an error message, cut short, with no key in it: a string
    shaped like a key (16 or more key characters with a letter and a digit,
    as redact judges a key cut short) is shown as [redacted], also inside a
    list, since a key pasted where its variable's name belongs may have no
    known prefix. A long name with a digit (OPENAI_API_KEY_2) is hidden too.
    Then scrubbed like a provider error. False, numbers, blank and shorter
    names show as they are."""
    from .redact import _KEY_SHAPED, MARK, redact

    def hidden(item: Any) -> Any:
        return MARK if isinstance(item, str) and _KEY_SHAPED.fullmatch(item.strip()) else item

    text = redact(repr([hidden(item) for item in value] if isinstance(value, list) else hidden(value)))
    return text if len(text) <= 80 else text[:77] + "..."


def _checked_key_envs(value: Any) -> dict[str, list[str]]:
    """[key_envs] table: provider = ["ENV_NAME", ...], the variables tried in
    order for that provider's key; an empty list reads no key for it. Checked
    at load (public #3426): a string was walked one letter at a time (variable
    "X" for "XYZ"), and false or [42] loaded and broke at the first key
    lookup. Raises ConfigError; load_config adds the file it came from."""
    if not isinstance(value, dict):
        raise ConfigError(f"key_envs must be a table of provider = [variable names], not {_shown_setting(value)}")
    for vendor, envs in value.items():
        if not isinstance(envs, list) or not all(isinstance(env, str) and env.strip() for env in envs):
            raise ConfigError(
                f"key_envs.{vendor} must be a list of environment variable names, not {_shown_setting(envs)}"
            )
    return {vendor: list(envs) for vendor, envs in value.items()}


INTERNAL_FIELDS = frozenset({"named", "kept_local", "provider_note"})
# Every key a config file can set that the working-directory file may not.
CWD_CONFIG_UNTRUSTED = (
    frozenset({f.name for f in fields(Config)} - INTERNAL_FIELDS) | {"keys"} | _CWD_CONFIG_REFUSED
) - CWD_CONFIG_ALLOWED


def _apply(cfg: Config, data: dict[str, Any]) -> set[str]:
    """Set what `data` names; returns the settings it set."""
    names = {f.name for f in fields(cfg)} - INTERNAL_FIELDS
    applied = set()
    for key, value in data.items():
        key = key.replace("-", "_")
        if key in names or key in ("keys", "ollama"):
            applied.add(key)
        if key in ("keys", "base_urls"):
            if not isinstance(value, dict) or not all(isinstance(item, str) for item in value.values()):
                raise ValueError(f"config {key!r} must be a table of strings")
            if key == "keys":
                for vendor, env_name in value.items():
                    cfg.set_key_env(vendor, env_name)
            else:
                cfg.base_urls.update(value)
        elif key == "ollama":
            cfg.ollama.update(_checked_ollama(value))
        elif key == "key_envs":
            from .redact import remember_env

            cfg.key_envs = _checked_key_envs(value)
            # Their values are scrubbed from provider errors, as for [keys].
            for envs in cfg.key_envs.values():
                for env in envs:
                    remember_env(env)
        elif key in names:
            setattr(cfg, key, _checked(key, getattr(cfg, key), value))
    return applied


# Spellings a boolean environment variable may use, compared after strip()
# and lower(). Anything else is an error, a blank or space-only value too:
# "treu", "enabled" or "" read as false would turn dry_run or confirmations
# off without a word (public #2070, #1758, #1089).
BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
BOOL_FALSE = frozenset({"0", "false", "no", "off"})


def _coerce(current: Any, raw: str, env: str = "") -> Any:
    if isinstance(current, bool):
        norm = raw.strip().lower()
        if norm in BOOL_TRUE:
            return True
        if norm in BOOL_FALSE:
            return False
        name = env or "value"
        raise ConfigError(
            f"{name} must be 1, true, yes or on to turn it on, or 0, false, no or off "
            f"to turn it off (any case), got {raw!r}"
        )
    if isinstance(current, int):
        try:
            return int(raw)
        except ValueError:
            name = env or "value"
            raise ConfigError(f"{name} must be an integer, got {raw!r}") from None
    if isinstance(current, float):
        try:
            value = float(raw)
        except ValueError:
            name = env or "value"
            raise ConfigError(f"{name} must be a number, got {raw!r}") from None
        if not math.isfinite(value):
            name = env or "value"
            raise ConfigError(f"{name} must be a finite number, got {raw!r}")
        return value
    if isinstance(current, list):
        # "com.one, com.two" is the way people write a list. A leftover space
        # would be part of the id, so it would never match the real bundle id.
        return [p.strip() for p in raw.split(",") if p.strip()]
    return raw


# The reasoning_effort values OpenAI-compatible servers know: OpenAI's
# (none, minimal, low, medium, high, xhigh), which Ollama, vLLM and LM Studio
# take a subset of. A typo would otherwise reach the server on every turn and
# fail there (HTTP 400) or be ignored without a word.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")


class ConfigError(ValueError):
    """A config file could not be opened or parsed."""


def risk_threshold_error(value: float) -> str | None:
    """Why `value` cannot be risk_threshold, or None when it can.

    The decider's risk score is a fraction from 0 to 1 and the gate asks at or
    above the threshold, so anything above 1 never asks and a threshold
    written as a percent (60 for 60%) turned the risk check off without a word
    (public #3415). A value outside 0 to 1 is refused, not rescaled: a silent
    rescale would hide other mistakes too. The Rust brain refuses the same
    values with the same words (freefall_gate::config, its parity fixture
    clients/brain/gate/tests/fixtures/config_cases.json).
    """
    if math.isfinite(value) and 0 <= value <= 1:
        return None
    why = f"risk_threshold must be between 0 and 1, not {value!r}"
    if math.isfinite(value) and 1 < value <= 100:
        why += f"; it is a fraction, so use {value / 100!r} for {value!r}%"
    return why


def _untrusted(data: dict[str, Any]) -> dict[str, Any]:
    """Keep only the keys a working-directory config may set
    (CWD_CONFIG_ALLOWED), and say which were dropped. Unknown keys are
    dropped too, as the other config files ignore them."""
    dropped = [k for k in data if str(k).replace("-", "_") not in CWD_CONFIG_ALLOWED]
    if dropped:
        print(
            f"warning: ignoring {', '.join(dropped)} from ./freefall.toml (a working-directory "
            "config may not change keys, endpoints, dry run, limits or safety checks; use the user "
            "config or --config)",
            file=sys.stderr,
            flush=True,
        )
    return {k: v for k, v in data.items() if k not in dropped}


def _only_adds_exclusions(cfg: Config, data: dict[str, Any]) -> dict[str, Any]:
    """A working-directory config may hide more apps from capture, never fewer:
    its exclude_bundle_ids joins the trusted list instead of replacing it (an
    empty list would otherwise show a password manager in frames again)."""
    out = {}
    for key, value in data.items():
        if str(key).replace("-", "_") == "exclude_bundle_ids":
            trusted = cfg.exclude_bundle_ids
            more = _checked("exclude_bundle_ids", trusted, value)
            value = trusted + [b for b in more if b not in trusted]
        out[key] = value
    return out


# Vendors that route to another company's model: the company is the model's
# prefix ("openrouter:google/..." goes to Google, "openrouter:anthropic/..."
# to Anthropic), so the vendor alone does not say who gets the screen.
ROUTING_VENDORS = frozenset({"openrouter", "vercel"})
# Specs that wrap another spec: "structured:<provider spec>", "jev:openrouter:<model>".
WRAPPING_VENDORS = {"structured": "structured", "jev": "jev", "typesafe": "jev"}


def _service(spec: str) -> tuple[str, ...]:
    """Who receives the screen for `spec`: equal for two specs only when they
    reach the same company. A self-hosted server (ollama, lmstudio, vllm,
    openai-compatible) or a direct vendor (openai, anthropic) is its vendor."""
    vendor, rest = split_spec(spec)
    if vendor in WRAPPING_VENDORS:
        inner = _service(rest) if ":" in rest else ()
        return (WRAPPING_VENDORS[vendor], *inner)
    if vendor in ROUTING_VENDORS:
        company, sep, _ = rest.partition("/")
        return (vendor, company.strip().lower() if sep else rest.strip().lower())
    return (vendor,)


def _app_provider(cfg: Config, app: str, user_named: bool) -> None:
    """The app's planner choice against the one the user wrote (public #1276).
    The user's model wins on the service the app chose: the app's Local
    default must not replace the model a config file names for that server.
    On another service the app's choice stays: the app told the user which
    company gets the screen, and that company must not change behind it.
    Through OpenRouter or Vercel the service is the model's company."""
    if user_named and _service(cfg.provider) == _service(app):
        if cfg.provider != app:
            cfg.provider_note = f"planner {cfg.provider} from your config file or environment, not the app's {app}"
        return
    if user_named and cfg.provider != app:
        cfg.provider_note = (
            f"your config file or environment names planner {cfg.provider}, but the app chose {app} on another "
            "service, so the app's choice is used (change it in Settings > Models)"
        )
    cfg.provider = app


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    app_provider: str | None = None,
) -> Config:
    """Built-in defaults, then the config files, the environment and
    `overrides`. `app_provider` is the planner the app chose (`serve
    --app-provider`): see `_app_provider`."""
    cfg = Config()
    named: set[str] = set()
    # Where the risk_threshold in effect came from (the last source that set
    # it), so a refused value names the file or variable to fix.
    threshold_from = "the built-in default"
    paths = [Path(path).expanduser()] if path is not None else CONFIG_PATHS
    for p in paths:
        if not p.is_file():
            if path is None:
                continue
            # An explicit --config that is a directory, a device or a FIFO is
            # not a config file: /dev/zero never ends (MemoryError) and a FIFO
            # blocks until a writer appears, so refuse the path instead of
            # opening it.
            if p.exists():
                raise ConfigError(f"cannot read config {p}: not a regular file")
            # A path that does not exist falls through: reading it reports
            # "No such file or directory" like before.
        elif p.stat().st_size > MAX_CONFIG_BYTES:
            raise ConfigError(f"cannot read config {p}: larger than {MAX_CONFIG_BYTES} bytes")
        try:
            # Windows PowerShell 5.1 writes a leading BOM with -Encoding UTF8.
            data = tomllib.loads(p.read_bytes().decode("utf-8-sig"))
            if path is None and p == CWD_CONFIG:
                data = _only_adds_exclusions(cfg, _untrusted(data))
            applied = _apply(cfg, data)
            named |= applied
            if "risk_threshold" in applied:
                threshold_from = f"the config file {p}"
        except (OSError, ValueError) as exc:
            if isinstance(exc, ConfigError):  # a refused setting: say which file set it
                raise ConfigError(f"{exc} (set by the config file {p})") from exc
            detail = exc.strerror if isinstance(exc, OSError) else str(exc)
            raise ConfigError(f"cannot read config {p}: {detail}") from exc
    for f in fields(cfg):
        if f.name in INTERNAL_FIELDS:
            continue
        env = f"FREEFALL_{f.name.upper()}"
        raw = os.environ.get(env)
        if raw is not None and not isinstance(getattr(cfg, f.name), dict):
            current = False if f.name in PLATFORM_BOOLS else getattr(cfg, f.name)
            setattr(cfg, f.name, _coerce(current, raw, env))
            named.add(f.name)
            if f.name == "risk_threshold":
                threshold_from = env
    for env, name in FREEFALL_ENVS.items():
        if os.environ.get(env):
            setattr(cfg, name, _coerce(getattr(cfg, name), os.environ[env], env))
            named.add(name)
    if overrides:
        applied = _apply(cfg, {k: v for k, v in overrides.items() if v is not None})
        named |= applied
        if "risk_threshold" in applied:
            threshold_from = "an override"
    if app_provider and not (overrides or {}).get("provider"):
        _app_provider(cfg, app_provider, "provider" in named)
        named.add("provider")
    cfg.named = frozenset(named)
    # Before the finite check, so a nan threshold gets the same words as 60.
    why = risk_threshold_error(cfg.risk_threshold)
    if why:
        raise ConfigError(f"{why} (set by {threshold_from})")
    if cfg.gate_profile not in GATE_PROFILES:
        raise ConfigError(
            f"gate_profile must be one of {', '.join(GATE_PROFILES)}, not {cfg.gate_profile!r} "
            "(check FREEFALL_GATE_PROFILE or the config file)"
        )
    # Check the effective value so a valid override can replace a TOML nan or inf.
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if isinstance(value, float) and not math.isfinite(value):
            raise ConfigError(f"config {f.name!r} must be a finite number")
    # Path("") is the current directory. Only store notes, tasks or logs
    # there if the user chose it explicitly (e.g. ".").
    if not cfg.data_dir.strip():
        raise ConfigError("data_dir cannot be blank (check FREEFALL_DATA_DIR or the config file)")
    if not cfg.runs_dir.strip():
        raise ConfigError("runs_dir cannot be blank (check --runs-dir, FREEFALL_RUNS_DIR or the config file)")
    # A zero-length deque silently drops every frame. A turn needs at least one.
    if not 1 <= cfg.ring_size <= sys.maxsize:
        raise ConfigError(
            f"ring_size must be between 1 and {sys.maxsize} (check FREEFALL_RING_SIZE or the config file)"
        )
    if cfg.planner_tools not in ("auto", "on", "off"):
        raise ConfigError("planner_tools must be auto, on or off")
    cfg.escalate_model = cfg.escalate_model.strip()
    if cfg.escalate_model:
        from .providers import spec_problem

        if problem := spec_problem(cfg.escalate_model):
            raise ConfigError(problem)
        if split_spec(cfg.escalate_model)[0] == "fake":
            raise ConfigError("A scripted planner cannot handle escalation")
    if cfg.max_turns < 0:
        raise ConfigError(
            "max_turns must be 0 (the mode's default) or more "
            "(check --max-turns, FREEFALL_MAX_TURNS or the config file)"
        )
    if cfg.frames_per_turn < 1:
        raise ConfigError("frames_per_turn must be at least 1 (check FREEFALL_FRAMES_PER_TURN or the config file)")
    # Capture settings with a range: an fps of 0 or less makes the capturer
    # sleep for its floor period, a quality outside 1-100 is silently ignored
    # by the encoder, a max_edge below 1 shrinks every frame to a single pixel
    # and a negative display index names no screen. Each one degraded capture
    # without a word, so each is refused where the other bounds are checked.
    if not (math.isfinite(cfg.fps) and cfg.fps > 0):
        raise ConfigError(f"fps must be greater than 0, not {cfg.fps!r} (check FREEFALL_FPS or the config file)")
    if not 1 <= cfg.jpeg_quality <= 100:
        raise ConfigError(
            f"jpeg_quality must be between 1 and 100, not {cfg.jpeg_quality!r} "
            "(check FREEFALL_JPEG_QUALITY or the config file)"
        )
    if cfg.max_edge < 1:
        raise ConfigError(
            f"max_edge must be at least 1, not {cfg.max_edge!r} (check FREEFALL_MAX_EDGE or the config file)"
        )
    if cfg.display < 0:
        raise ConfigError(
            f"display must be 0 (the display under the cursor) or a display index, not {cfg.display!r} "
            "(check FREEFALL_DISPLAY or the config file)"
        )
    # The change gate compares with both of these, so a negative or NaN value
    # inverts it instead of changing a number: a NaN threshold never reports a
    # change (a changed screen is never sent) and a NaN heartbeat never fires
    # (the model works from a stale view). Zero is a choice: keep every frame.
    if not (math.isfinite(cfg.change_threshold) and cfg.change_threshold >= 0):
        raise ConfigError(
            f"change_threshold must be 0 or more, not {cfg.change_threshold!r} "
            "(check FREEFALL_CHANGE_THRESHOLD or the config file)"
        )
    if not (math.isfinite(cfg.heartbeat_s) and cfg.heartbeat_s >= 0):
        raise ConfigError(
            f"heartbeat_s must be 0 or more, not {cfg.heartbeat_s!r} (check FREEFALL_HEARTBEAT_S or the config file)"
        )
    # A timeout of zero or less does not mean "no limit", it means "expire at
    # once": max_seconds ends every task before its first turn, and
    # app_response_timeout_s stops waiting for the frame the app was asked to
    # replace, so the next step acts on the old one. risk_timeout_s expiring at
    # once sends every safety question down the timeout path.
    if not (math.isfinite(cfg.max_seconds) and cfg.max_seconds > 0):
        raise ConfigError(
            f"max_seconds must be greater than 0, not {cfg.max_seconds!r} (check FREEFALL_MAX_SECONDS or the config file)"
        )
    if not (math.isfinite(cfg.app_response_timeout_s) and cfg.app_response_timeout_s > 0):
        raise ConfigError(
            f"app_response_timeout_s must be greater than 0, not {cfg.app_response_timeout_s!r} "
            "(check FREEFALL_APP_RESPONSE_TIMEOUT_S or the config file)"
        )
    if not (math.isfinite(cfg.risk_timeout_s) and cfg.risk_timeout_s > 0):
        raise ConfigError(
            f"risk_timeout_s must be greater than 0, not {cfg.risk_timeout_s!r} "
            "(check FREEFALL_RISK_TIMEOUT_S or the config file)"
        )
    early = str(cfg.stt_early or "auto").strip().lower()
    if early not in ("auto", "on", "off"):
        raise ConfigError(
            f"stt_early must be auto, on or off, not {cfg.stt_early!r} (check FREEFALL_STT_EARLY or the config file)"
        )
    cfg.stt_early = early
    hangover = str(cfg.voice_hangover or "adaptive").strip().lower()
    if hangover not in ("adaptive", "fixed"):
        raise ConfigError(
            f"voice_hangover must be adaptive or fixed, not {cfg.voice_hangover!r} "
            "(check FREEFALL_VOICE_HANGOVER or the config file)"
        )
    cfg.voice_hangover = hangover
    # public #1220: a planner on this computer keeps the safety check and
    # speech-to-text on it too, unless the user named a hosted one.
    from .safety.egress import keep_local

    cfg.kept_local = keep_local(cfg)
    cfg.reasoning_effort = cfg.reasoning_effort.strip().lower()
    if cfg.reasoning_effort and cfg.reasoning_effort not in REASONING_EFFORTS:
        why = (
            f"reasoning_effort {cfg.reasoning_effort!r} is not one of OpenAI's values "
            f"({', '.join(REASONING_EFFORTS)}) (check FREEFALL_REASONING_EFFORT or the config file)"
        )
        if _effort_goes_to_openai(cfg):
            raise ConfigError(why)
        # Other OpenAI-compatible servers have values of their own (Groq
        # documents `default` for Qwen 3): sent as written, the server decides.
        print(f"warning: {why}; sending it as written to {cfg.provider}", file=sys.stderr)
    return cfg


def _effort_goes_to_openai(cfg: Config) -> bool:
    """True when reasoning_effort reaches OpenAI itself: the openai provider,
    or an OpenAI-compatible one whose base URL is OpenAI's."""
    vendor = split_spec(cfg.provider)[0]
    if vendor == "openai":
        return True
    host = urlsplit(cfg.base_url_unchecked(vendor)).hostname or ""
    return host == "openai.com" or host.endswith(".openai.com")


def split_spec(spec: str) -> tuple[str, str]:
    """ "openrouter:google/gemini-2.5-flash" -> ("openrouter", "google/gemini-2.5-flash")."""
    vendor, sep, rest = spec.partition(":")
    if not sep:
        return vendor.strip().lower(), ""
    return vendor.strip().lower(), rest.strip()
