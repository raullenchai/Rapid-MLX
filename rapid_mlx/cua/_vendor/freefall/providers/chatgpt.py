"""ChatGPT plan provider: plans through the user's own Codex CLI.

`chatgpt:` runs the Codex CLI the user already installed and signed in with
(`codex login`), in app-server mode over stdio (JSON-RPC, one JSON object per
line). People with a ChatGPT plan can then run Freefall without an API key.

What Freefall does and does not do here:

- It finds `codex` in the usual install folders, then absolute PATH folders
  (never empty, relative or current-folder entries), or takes an absolute
  `codex_bin` / FREEFALL_CODEX_BIN. The file and its folder must be owned by
  root or the user and not writable by others. It never installs or downloads
  it, and every Codex command runs with that one path, a trimmed environment
  (no API keys) and the home or an empty folder as working folder.
- It never reads, copies or forwards the user's Codex credentials. It only
  runs the CLI, which signs in by itself; sign-in state comes from the
  protocol's `account/read` (account type and plan, no token) or from
  `codex login status`, whose output is classified and never printed.
- Codex runs locked down: the shell, apps, plugins, browser, computer use,
  image tools, sub-agents and web search are off, every configured MCP server
  is disabled for this process (the list must be read in full, and the running
  app-server must then report no MCP server on, or the provider stops), the sandbox is read-only, approvals are never
  granted, threads are ephemeral (not saved) and the working directory is an
  empty folder. The model gets exactly one tool, `freefall_commands`, which
  hands Freefall command lines back.
- Lines from that tool are yielded as plain text, so they go through the same
  LineParser, safety gate and mode (dry-run, background, drive) as every other
  provider. If Codex starts any other tool, the turn is interrupted and the
  step fails closed.

Each `stream()` call is one ephemeral thread with one turn: the brain sends a
fresh system prompt and context every turn, so no history is kept in Codex.
One app-server process is shared per event loop and binary.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import platform
import re
import shlex
import struct
import subprocess
import sys
import time
from collections import deque
from glob import glob
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence

from .. import __version__
from ..commands import MAX_TYPE_CHARS
from . import winacl
from .base import Delta, Frame, Message, ProviderError, StreamTiming, ToolSpec

TOOL_NAME = "freefall_commands"
MAX_LINES_PER_CALL = 24
# Room for a full-length `type`: one escape per character of its text, plus
# the verb, an element id, the quotes and a list number. The parser enforces
# each verb's own text limit.
MAX_LINE_CHARS = 2 * MAX_TYPE_CHARS + 32

TOOL_DESCRIPTION = (
    "Hand Freefall the next command lines to run on the user's Mac. Each string is one command in the "
    'Freefall grammar from your instructions (for example: press cmd+t, click 412 230, type "hello", '
    'done "summary"). Freefall checks every line with its safety gate before anything happens.'
)
TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "name": TOOL_NAME,
    "description": TOOL_DESCRIPTION,
    "inputSchema": {
        "type": "object",
        "properties": {
            "lines": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": MAX_LINES_PER_CALL,
                "description": "Command lines, in order, one command per string.",
            }
        },
        "required": ["lines"],
        "additionalProperties": False,
    },
}

TOOL_PREAMBLE = (
    "You are running inside Freefall through the Codex CLI. You have exactly one tool, "
    f"{TOOL_NAME}. Deliver this turn's command lines by calling {TOOL_NAME} once with all of them, "
    "then end your turn. Do not write the commands as chat text and do not use any other tool.\n\n"
)

# Codex features turned off for the Freefall process, when this Codex version
# has them (an unknown `--disable` name makes Codex refuse to start).
DISABLE_FEATURES = (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "in_app_browser",
    "image_generation",
    "view_image",
    "multi_agent",
    "multi_agent_v2",
    "memories",
    "hooks",
    "goals",
    "sleep_tool",
    "tool_suggest",
    "web_search_request",
    "web_search_cached",
    "standalone_web_search",
    "skill_mcp_dependency_install",
    "request_permissions_tool",
)
# Fail closed: refuse to run a Codex that cannot turn these off.
REQUIRED_DISABLED = ("shell_tool",)
# Thread items a Freefall turn may contain. Anything else means Codex used a
# tool it should not have: the turn is interrupted and the step fails.
ALLOWED_ITEMS = {"userMessage", "agentMessage", "reasoning", "plan", "dynamicToolCall", "contextCompaction"}
_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")
_V1_APPROVALS = {"execCommandApproval", "applyPatchApproval"}
_V2_APPROVALS = {"item/commandExecution/requestApproval", "item/fileChange/requestApproval"}

SIGN_IN_HINT = "Run `codex login` in Terminal and choose Sign in with ChatGPT."
INSTALL_HINT = (
    "Freefall could not find a trusted Codex CLI. Install it yourself (see developers.openai.com/codex), "
    "run `codex login`, or set codex_bin / FREEFALL_CODEX_BIN to its absolute path."
)
MODEL_NOT_ON_PLAN = re.compile(r"model_not_found|model is not supported|model[^.]{0,80}does not exist", re.I)


def codex_error(prefix: str, err: Any, model: str | None) -> str:
    """Codex's error in plain words. Codex often passes the API's JSON body
    on as its message; the readable part is the inner message, which a
    200-character cut of the raw JSON can lose. A model the ChatGPT plan does
    not offer gets a next step: `model` is the name Freefall asked for, "" when
    it asked for none (Codex then uses the model from its own settings), and
    None when the caller does not know."""
    raw = str((err.get("message") if isinstance(err, dict) else None) or "unknown")
    text, code = raw, ""
    start = raw.find("{")
    if start >= 0:
        try:
            body, _ = json.JSONDecoder().raw_decode(raw[start:])
        except ValueError:
            body = None
        inner = body.get("error") if isinstance(body, dict) else None
        inner = inner if isinstance(inner, dict) else body if isinstance(body, dict) else {}
        if isinstance(inner.get("message"), str) and inner["message"].strip():
            text = (raw[:start].strip(" :") + ": " if raw[:start].strip(" :") else "") + inner["message"].strip()
            code = str(inner.get("code") or "")
    out = f"{prefix}: {text[:300]}"
    if code == "model_not_found" or MODEL_NOT_ON_PLAN.search(raw):
        if model:
            out += f' Freefall asked Codex for "{model[:80]}". Set the model to "default" so Codex picks one your ChatGPT plan includes.'
        elif model == "":
            out += (
                ' Freefall asked for no model, so Codex used the model in its own settings (the "model" line in'
                " config.toml). Remove that line or set a model your ChatGPT plan includes."
            )
        else:
            out += ' Set the model to "default", and check the "model" line in the Codex config.toml file.'
    return out


# ------------------------------------------------------------------ finding the CLI
# Groups whose members can already act as root (macOS): a folder they may write
# to is as trusted as a root-owned one. Homebrew's /opt/homebrew/bin is admin-writable.
_TRUSTED_GIDS = {0, 80}  # wheel, admin
_POSIX_SYSTEM_PATH = ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]
# The Codex app bundled with the ChatGPT desktop app (public #2124).
_CHATGPT_APP_CODEX = "Applications/ChatGPT" + ".app/Contents/Resources/codex-cli/bin"
# What a Windows command may be: PATHEXT's executable kinds, never a script
# a file association would open.
_WIN_EXTS = (".exe", ".cmd", ".bat")
_NPM_CODEX = "@openai/codex"


def _windows() -> bool:
    return sys.platform == "win32"


def _system_path() -> list[str]:
    if _windows():
        root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        return [os.path.join(root, "System32"), root]
    return _POSIX_SYSTEM_PATH


def _newest_first(pattern: str) -> list[str]:
    """Folders matching `pattern`, most recently changed first (versioned installs)."""

    def mtime(p: str) -> float:
        try:
            return os.path.getmtime(p)
        except OSError:
            return 0.0

    return sorted(glob(pattern), key=mtime, reverse=True)


def _candidate_dirs(home: Path) -> list[str]:
    """Where `codex` usually lives. Searched before PATH, so an earlier PATH
    folder cannot shadow a normal install."""
    if _windows():
        # %LOCALAPPDATA%\OpenAI\Codex\bin\<version>\codex.exe (the Codex
        # installer, public #282) and npm's %APPDATA%\npm\codex.cmd.
        local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local")
        roaming = Path(os.environ.get("APPDATA") or home / "AppData/Roaming")
        codex_bin = local / "OpenAI/Codex/bin"
        return [
            *_newest_first(str(codex_bin / "*")),
            str(codex_bin),
            str(roaming / "npm"),
            str(home / ".local/bin"),
            str(home / ".cargo/bin"),
        ]
    dirs = [
        str(home / ".local/bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
        str(home / ".npm-global/bin"),
        str(home / ".bun/bin"),
        str(home / ".volta/bin"),
        str(home / ".cargo/bin"),
    ]
    dirs += sorted(glob(str(home / ".nvm/versions/node/*/bin")), reverse=True)
    # Last: a broken npm Codex earlier is skipped (find_codex runs --version).
    dirs += ["/" + _CHATGPT_APP_CODEX, str(home / _CHATGPT_APP_CODEX)]
    return dirs


def ownership_issue() -> str | None:
    """Why no CLI can be trusted on this computer, or None. Windows answers
    from file security descriptors (winacl), POSIX from owners and modes."""
    if _windows():
        if winacl.current_user() is None:
            return (
                "Freefall could not read this Windows account's identity, so it cannot check who owns "
                "the Codex CLI. Choose another provider."
            )
        return None
    if not hasattr(os, "getuid"):
        return (
            "Freefall could not find a trusted Codex CLI because file ownership checks "
            "are unavailable on this platform. Choose another provider."
        )
    return None


def _private_group(gid: int) -> bool:
    """`gid` is this user's own private group: their primary group, named after
    them, with no member and no other account using it as its primary group.
    Debian and Ubuntu give every user one and a umask of 002, so files they
    make are group-writable, yet nobody else can write through that group."""
    import grp
    import pwd

    try:
        me = pwd.getpwuid(os.getuid())
        group = grp.getgrgid(gid)
    except KeyError:
        return False
    if gid != me.pw_gid or group.gr_name != me.pw_name or group.gr_mem:
        return False
    # gr_mem never lists who has the group as primary: every account is
    # read, which is only the whole list when accounts are local.
    if not _local_accounts_only():
        return False
    return all(p.pw_gid != gid or p.pw_uid == me.pw_uid for p in pwd.getpwall())


_LOCAL_SOURCES = {"files", "compat", "systemd"}


def _local_accounts_only(conf: str = "/etc/nsswitch.conf") -> bool:
    """Whether every account comes from this machine (nsswitch's passwd line
    names only files, compat or systemd), so pwd.getpwall() sees them all.
    LDAP, SSSD, NIS or winbind may list only part, so the answer is no; so
    is a machine with no nsswitch.conf (macOS)."""
    try:
        with open(conf, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return False
    for line in lines:
        key, _, rest = line.partition("#")[0].partition(":")
        if key.strip() == "passwd":
            sources = re.sub(r"\[[^]]*\]", " ", rest).split()
            return bool(sources) and set(sources) <= _LOCAL_SOURCES
    return False


_ACL_USER, _ACL_GROUP, _ACL_MASK = 0x02, 0x08, 0x10


def _acl_lets_others_write(path: Path) -> bool:
    """A POSIX ACL (system.posix_acl_access, Linux) that gives another user,
    or a group that is not trusted, write: st_mode does not show those."""
    try:
        data = os.getxattr(path, "system.posix_acl_access")
    except (OSError, AttributeError):
        return False  # no ACL beyond the mode bits, or no xattrs (macOS)
    entries = [
        (
            int.from_bytes(data[i : i + 2], "little"),
            int.from_bytes(data[i + 2 : i + 4], "little"),
            int.from_bytes(data[i + 4 : i + 8], "little"),
        )
        for i in range(4, len(data) - 7, 8)
    ]
    mask = next((perm for tag, perm, _ in entries if tag == _ACL_MASK), 0o7)
    for tag, perm, who in entries:
        if not perm & mask & 0o2:
            continue
        if tag == _ACL_USER and who != os.getuid():
            return True
        if tag == _ACL_GROUP and who not in _TRUSTED_GIDS and not _private_group(who):
            return True
    return False


def _safe_owner(path: Path) -> bool:
    """Owned by root or this user, not writable by others, and not writable by a
    group unless it is wheel/admin or (for this user's own files) their private group."""
    return _owner_refusal(path) is None


def _owner_refusal(path: Path) -> str | None:
    """Why `_safe_owner` says no, naming `path` ("C:\\tools lets Users change
    it"), or None when it says yes. One rule for both: the lookup trusts
    exactly what this does not refuse, and doctor shows the refusal."""
    if ownership_issue():
        return f"Freefall cannot check who owns {path}"
    if _windows():
        acl = winacl.read(str(path))
        user = winacl.current_user()
        if acl is None or user is None:
            return f"Freefall cannot read who may change {path}"
        why = winacl.refusal(acl[0], acl[1], user, folder=path.is_dir())
        return f"{path} {why}" if why else None
    try:
        st = path.stat()
    except OSError:
        return f"Freefall cannot read {path}"
    if st.st_uid not in (0, os.getuid()):
        return f"{path} is owned by another account (uid {st.st_uid}), not by you or root"
    if st.st_mode & 0o002:
        return f"{path} lets every account change it"
    if _acl_lets_others_write(path):
        return f"{path} has an access list entry that lets another account change it"
    if not (st.st_mode & 0o020) or st.st_gid in _TRUSTED_GIDS:
        return None
    if st.st_uid == os.getuid() and _private_group(st.st_gid):
        return None
    return f"{path} lets its group (gid {st.st_gid}) change it"


# A Store app's execution alias in %LOCALAPPDATA%\Microsoft\WindowsApps: a
# reparse point that only CreateProcess follows, so resolving it fails.
APPEXECLINK = 0x8000001B


def _reparse_tag(p: Path) -> int:
    try:
        return getattr(os.lstat(p), "st_reparse_tag", 0)
    except OSError:
        return 0


def appexeclink_target(data: bytes | None) -> str | None:
    """The program an execution alias starts, from its reparse data, or None.
    Layout: tag (u32), data length (u16), reserved (u16), version (u32, 3),
    then NUL-terminated UTF-16 strings: package family name, app user model
    ID, the program's absolute path, the app type."""
    if not data or len(data) < 12:
        return None
    tag, length = struct.unpack_from("<IH", data)
    if tag != APPEXECLINK or struct.unpack_from("<I", data, 8)[0] != 3:
        return None
    if length < 4 or 8 + length > len(data):
        return None
    try:
        parts = data[12 : 8 + length].decode("utf-16-le").split("\0")
    except UnicodeDecodeError:
        return None
    target = parts[2] if len(parts) > 3 else ""
    return target if target and os.path.isabs(target) else None


def trusted_executable(path: str | Path) -> str | None:
    """`path` itself (absolute, unresolved) when it is an executable file that
    nobody but root, admins or this user can replace: the file, its folder,
    and the file and folder a symlink points to. A Store execution alias is
    trusted only when the alias, its folder and the program it starts pass
    the same check. Else None."""
    return _executable_check(path)[0]


def executable_refusal(path: str | Path) -> str | None:
    """Why `trusted_executable` refuses `path`, in words for doctor, or None."""
    return _executable_check(path)[1]


def _executable_check(path: str | Path) -> tuple[str | None, str | None]:
    """(trusted path, None) or (None, why not)."""
    p = Path(path)
    if not p.is_absolute():
        return None, f"{p} is not an absolute path"
    if _windows() and p.suffix.lower() not in _WIN_EXTS:
        return None, f"{p} is not a program (.exe, .cmd or .bat)"
    if _windows() and _reparse_tag(p) == APPEXECLINK:
        return _alias_check(p)
    try:
        real = p.resolve(strict=True)
    except (OSError, RuntimeError) as e:
        return None, f"{p} cannot be opened ({getattr(e, 'strerror', None) or e})"
    if not real.is_file() or not os.access(real, os.X_OK):
        return None, f"{real} is not an executable file"
    checked = {p.parent, real, real.parent}
    programs: list[Path] = []
    if _windows() and real.suffix.lower() == ".cmd":
        folders, programs, complete = _npm_codex_parts(real.parent)
        if not complete:
            return None, (
                f"{p} is npm's Codex launcher, but the @openai/codex-win32-{_win_arch()} package with its "
                f"codex.exe is not installed beside it (reinstall: npm i -g @openai/codex)"
            )
        checked |= folders
    for x in sorted(checked):
        why = _owner_refusal(x)
        if why:
            return None, why
    for program in programs:
        why = executable_refusal(program)
        if why:
            return None, why
    return str(p), None


def _alias_check(alias: Path) -> tuple[str | None, str | None]:
    """A Store execution alias: the alias file and its folder (whoever can
    change them picks the program), then the program it names, with the
    same check as any other program. An alias to another alias is refused."""
    target = appexeclink_target(winacl.reparse_data(str(alias)))
    if target is None:
        return None, (
            f"{alias} is a Windows Store app alias, and Freefall could not read which program it starts; "
            "set codex_bin or FREEFALL_CODEX_BIN to that program's own path"
        )
    for x in (alias.parent, alias):
        why = _owner_refusal(x)
        if why:
            return None, why
    program = Path(target)
    if _reparse_tag(program) == APPEXECLINK:
        return None, f"{alias} is a Windows Store app alias for another alias ({program})"
    why = executable_refusal(program)
    if why:
        return None, f"{alias} is a Windows Store app alias for {program}, and {why}"
    return str(alias), None


def _win_arch() -> str:
    """The @openai/codex-win32-<arch> package this Windows machine needs."""
    return "arm64" if platform.machine().upper() in ("ARM64", "AARCH64") else "x64"


def _npm_codex_parts(npm: Path) -> tuple[set[Path], list[Path], bool]:
    """What npm's codex.cmd in `npm` runs, as (files and folders to trust,
    programs to trust, complete): the node.exe beside it when there is one
    (else node comes from the trusted PATH), node_modules\\@openai\\codex\\bin\\codex.js,
    and the native programs codex.js starts from the package's vendor folder
    or its @openai/codex-win32-* package (nested or hoisted). Whoever can
    change any of them changes what runs.

    codex.js finds its platform package with require.resolve, which walks
    every node_modules folder above it, up to C:\\node_modules that any
    signed-in account can create. So with codex.js present the install is
    complete only when this machine's package, with a codex.exe, sits nested
    or hoisted (found before any folder further up), and every node_modules
    folder on the way up must be trusted too."""
    modules = npm / "node_modules"
    pkg = modules / _NPM_CODEX
    script = pkg / "bin" / "codex.js"
    paths = {modules, modules / "@openai", pkg, pkg / "bin", script}
    vendors = [pkg / "vendor"]
    native_codex: list[Path] = []
    for parent in (pkg / "node_modules" / "@openai", modules / "@openai"):
        for native in sorted(parent.glob("codex-win32-*")) if parent.is_dir() else []:
            paths.add(native)
            vendors.append(native / "vendor")
            if native.name == f"codex-win32-{_win_arch()}":
                native_codex += sorted((native / "vendor").glob("**/codex.exe"))
    programs = [npm / "node.exe"] if (npm / "node.exe").exists() else []
    for vendor in vendors:
        if vendor.is_dir():
            paths.add(vendor)
            programs += sorted(vendor.glob("**/*.exe"))
    complete = True
    if script.exists():
        complete = bool(native_codex)
        # Every node_modules folder Node's lookup passes on its way up.
        for folder in script.parent.parents:
            paths.add(folder / "node_modules")
    return {x for x in paths if x.exists()}, programs, complete


def _path_dirs(env: dict[str, str]) -> list[str]:
    """PATH folders that may be searched: absolute only, never empty, relative or the current folder."""
    try:
        cwd = os.path.realpath(os.getcwd())
    except OSError:
        cwd = None
    out = []
    for entry in env.get("PATH", "").split(os.pathsep):
        if not entry or not os.path.isabs(entry) or os.path.realpath(entry) == cwd:
            continue
        out.append(entry)
    return out


def _codex_names(env: dict[str, str]) -> list[str]:
    """The file names a Codex CLI may have: `codex`, or on Windows codex
    with each executable kind PATHEXT lists, in its order (codex.exe from the
    Codex installer, codex.cmd from npm)."""
    if not _windows():
        return ["codex"]
    pathext = [e.strip().lower() for e in (env.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD").split(";")]
    return [f"codex{e}" for e in dict.fromkeys(pathext) if e in _WIN_EXTS]


PROBE_BUDGET = 5.0  # seconds find_codex may spend running `codex --version`, in all
_FAILED_PROBE_TTL = 60.0
_probes: dict[tuple[str, int, int], tuple[bool, float]] = {}


def answers_version(codex: str, timeout: float = PROBE_BUDGET, run: Callable[..., Any] | None = None) -> bool:
    """Whether a found Codex runs at all: `codex --version` exits 0. A broken
    npm install (its native binary missing) exits 1 on every command and
    would hide a working Codex later in the search (public #2124).

    find_codex runs on every planning request, so the answer is kept per
    file (its real path, change time and size): a working Codex is run once
    per process, a failing one again after a minute."""
    try:
        st = os.stat(codex)
    except OSError:
        return False
    key = (os.path.normcase(os.path.realpath(codex)), st.st_mtime_ns, st.st_size)
    now = time.monotonic()
    kept = _probes.get(key)
    if kept and (kept[0] or now - kept[1] < _FAILED_PROBE_TTL):
        return kept[0]
    r = (run or _run)([codex, "--version"], timeout=timeout)
    ok = r is not None and r.returncode == 0
    _probes[key] = (ok, now)
    return ok


def find_codex(
    config: Any = None,
    env: dict[str, str] | None = None,
    home: Path | None = None,
    works: Callable[[str, float], bool] = answers_version,
) -> str | None:
    """Absolute path to the user's Codex CLI, or None. Never installs.

    An explicit `codex_bin` / FREEFALL_CODEX_BIN must be an absolute path to
    a trusted executable, and nothing else is tried. Otherwise the usual install
    folders come first, then absolute PATH folders (empty, relative and
    current-folder entries are skipped). Every candidate must pass
    `trusted_executable`. When the search finds more than one, the first
    that passes `works` (`codex --version`, trimmed environment) wins, so a
    broken install earlier in the search does not hide a working one; one
    install, or an explicit choice, is never run here. Callers keep the
    returned path and use it for every Codex command they run."""
    if ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (getattr(config, "codex_bin", "") or env.get("FREEFALL_CODEX_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    found: list[str] = []
    real: set[str] = set()
    names = _codex_names(env)
    for folder in [*_candidate_dirs(home or Path.home()), *_path_dirs(env)]:
        if folder in seen or not _safe_owner(Path(folder)):
            continue
        seen.add(folder)
        for name in names:
            exe = trusted_executable(os.path.join(folder, name))
            # One install reached twice (a symlink, a PATH folder in other
            # letter case) is one install, not a reason to run it.
            same = exe and os.path.normcase(os.path.realpath(exe))
            if exe and same not in real:
                real.add(same)
                found.append(exe)
    if len(found) <= 1:
        return found[0] if found else None
    # Several installs: the first that runs, else the first (its own error
    # then tells the user what is wrong with it). All probes share one budget.
    end = time.monotonic() + PROBE_BUDGET
    for exe in found:
        left = end - time.monotonic()
        if left <= 0:
            break
        if works(exe, left):
            return exe
    return found[0]


def codex_refusals(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> list[str]:
    """For doctor, when find_codex finds nothing: each Codex file the same
    search saw and refused, with the reason (the folder or file another
    account may change, a Store alias it could not follow). Runs nothing and
    trusts nothing: the rules are find_codex's own."""
    if ownership_issue():
        return []
    env = os.environ if env is None else env
    explicit = (getattr(config, "codex_bin", "") or env.get("FREEFALL_CODEX_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        if not os.path.isabs(p):
            return [f"codex_bin / FREEFALL_CODEX_BIN is {explicit!r}, which is not an absolute path"]
        if not os.path.lexists(p):
            return [f"codex_bin / FREEFALL_CODEX_BIN names {p}, which does not exist"]
        why = executable_refusal(p)
        return [f"{p} is not used: {why}"] if why else []
    out: list[str] = []
    seen: set[str] = set()
    names = _codex_names(env)
    for folder in [*_candidate_dirs(home or Path.home()), *_path_dirs(env)]:
        if folder in seen:
            continue
        seen.add(folder)
        here = [os.path.join(folder, n) for n in names if os.path.lexists(os.path.join(folder, n))]
        if not here:
            continue
        why = _owner_refusal(Path(folder))
        if why:
            out.append(f"{here[0]} is not used: {why}")
            continue
        for exe in here:
            why = executable_refusal(exe)
            if why:
                out.append(f"{exe} is not used: {why}")
    return out


def _on_path(codex: str, env: dict[str, str]) -> bool:
    """Whether typing `codex` in a new terminal reaches this file's folder."""
    folder = os.path.normcase(os.path.normpath(os.path.dirname(codex)))
    return any(
        os.path.normcase(os.path.normpath(entry)) == folder for entry in env.get("PATH", "").split(os.pathsep) if entry
    )


def sign_in_hint(codex: str, env: dict[str, str] | None = None) -> str:
    """How to sign in to the Codex CLI at `codex`. `codex login` only works
    when its folder is on PATH: npm's %APPDATA%\\npm is put on the PATH of
    whoever installed Node.js, so another Windows account finds codex.cmd
    there yet cannot type `codex` (public #3567). Then the full path."""
    env = os.environ if env is None else env
    if _on_path(codex, env):
        return SIGN_IN_HINT
    folder = os.path.dirname(codex)
    if _windows():
        how = f'& "{codex}" login in PowerShell (or "{codex}" login in Command Prompt)'
    else:
        how = f"{shlex.quote(codex)} login in Terminal"
    return f"Run {how} and choose Sign in with ChatGPT: {folder} is not on your PATH, so `codex` alone is not found."


# Environment the Codex CLI gets: what it needs to run and reach the network,
# never the brain's API keys (OPENAI_API_KEY and friends) or anything else.
_ENV_KEEP = {
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "LANG",
    "TERM",
    "CODEX_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "https_proxy",
    "http_proxy",
    "no_proxy",
    "all_proxy",
    "__CF_USER_TEXT_ENCODING",
}
# What a Windows command needs to start (cmd.exe for an npm codex.cmd, the
# Windows folders, the user's profile folders); still no keys.
_WIN_ENV_KEEP = {
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "SYSTEMDRIVE",
    "USERPROFILE",
    "USERNAME",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "TEMP",
    "TMP",
    "HOMEDRIVE",
    "HOMEPATH",
}


def child_env(codex: str, env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    """A trimmed environment for Codex. PATH holds only trusted folders: where
    `codex` was found, where it really lives (an npm install runs
    `#!/usr/bin/env node`), the usual install folders and the system ones."""
    env = os.environ if env is None else env
    keep = _ENV_KEEP | (_WIN_ENV_KEEP if _windows() else set())
    out = {k: v for k, v in env.items() if (k.upper() if _windows() else k) in keep or k.startswith("LC_")}
    folders = [
        os.path.dirname(codex),
        os.path.dirname(os.path.realpath(codex)),
        *_candidate_dirs(home or Path.home()),
        *_system_path(),
    ]
    if _windows():
        # npm's codex.cmd runs node.exe from PATH when it has none beside it.
        folders.append(os.path.join(env.get("PROGRAMFILES") or r"C:\Program Files", "nodejs"))
    path: list[str] = []
    for f in folders:
        if f not in path and os.path.isdir(f) and _safe_owner(Path(f)):
            path.append(f)
    out["PATH"] = os.pathsep.join(path)
    return out


def kill_pid_tree(pid: int, sig: int = 9) -> None:
    """Stop process `pid` and what it started. POSIX: its process group with
    `sig` (start it with start_new_session=True, so the group is its own).
    Windows: taskkill /T, since npm's codex.cmd is a cmd.exe whose node.exe
    and codex.exe would keep running and keep the pipes open. Never raises."""
    try:
        if _windows():
            root = os.environ.get("SYSTEMROOT", r"C:\Windows")
            subprocess.run(
                [os.path.join(root, "System32", "taskkill.exe"), "/F", "/T", "/PID", str(pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        elif hasattr(os, "killpg"):
            os.killpg(pid, sig)
    except Exception:  # noqa: BLE001  (cleanup never raises)
        pass


def kill_tree(p: Any) -> None:
    """kill_pid_tree for a subprocess.Popen or asyncio process, then the process itself."""
    kill_pid_tree(p.pid)
    try:
        p.kill()
    except OSError:
        pass


def _run(argv: list[str], timeout: float = 15) -> subprocess.CompletedProcess | None:
    """Run a Codex CLI command: trimmed environment, home folder as the working
    folder (no project config from wherever the brain was started). None when
    it could not start or ran past `timeout` (then it and its children are stopped)."""
    try:
        p = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # Codex writes UTF-8; the code page (cp936 and others) would raise
            # in the reader thread on its first non-ASCII byte (public #2334).
            encoding="utf-8",
            errors="replace",
            env=child_env(argv[0]),
            cwd=str(Path.home()),
            start_new_session=not _windows(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(p)
        try:
            p.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        return None
    return subprocess.CompletedProcess(argv, p.returncode, out, err)


def login_status(codex: str, run: Callable[..., Any] = _run) -> str:
    """ "chatgpt", "api-key", "signed-out" or "unknown". Runs `codex login status`
    and classifies its words; the output itself is never returned or printed."""
    r = run([codex, "login", "status"])
    if r is None:
        return "unknown"
    text = f"{r.stdout or ''}\n{r.stderr or ''}".lower()
    if r.returncode != 0 or "not logged in" in text:
        return "signed-out"
    if "chatgpt" in text:
        return "chatgpt"
    if "api key" in text:
        return "api-key"
    return "unknown"


def available_features(codex: str, run: Callable[..., Any] = _run) -> set[str]:
    r = run([codex, "features", "list"])
    if r is None or r.returncode != 0:
        return set()
    return {line.split()[0] for line in r.stdout.splitlines() if line.strip()}


MCP_LIST_FAILED = "could not list Codex MCP servers, so Freefall cannot turn them off"


def mcp_server_names(codex: str, run: Callable[..., Any] = _run, flags: Sequence[str] = ()) -> list[str] | None:
    """Names of every MCP server in the user's Codex config (only the names are
    kept), or None when the list cannot be read completely. `flags` are the
    app-server's `--disable` flags: with plugins off, plugin servers are gone,
    and an override for a server Codex does not have makes it refuse to start."""
    r = run([codex, *flags, "mcp", "list", "--json"])
    if r is None or r.returncode != 0:
        return None
    try:
        data = json.loads(r.stdout)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, list):
        return None
    names = []
    for s in data:
        if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not s["name"]:
            return None  # an entry we cannot name is a server we cannot turn off
        names.append(s["name"])
    return names


def launch_argv(codex: str, run: Callable[..., Any] = _run) -> list[str]:
    """The locked-down `codex app-server` command line. Raises ProviderError when
    this Codex cannot be locked down (fail closed)."""
    features = available_features(codex, run)
    missing = [f for f in REQUIRED_DISABLED if f not in features]
    if missing:
        raise ProviderError(
            f"this Codex CLI cannot turn off {', '.join(missing)}, so Freefall will not run it. "
            "Update Codex (`codex --version`) and try again."
        )
    flags = [x for f in DISABLE_FEATURES if f in features for x in ("--disable", f)]
    names = mcp_server_names(codex, run, flags)
    if names is None:
        raise ProviderError(MCP_LIST_FAILED)
    argv = [codex, "app-server", *flags, "-c", 'web_search="disabled"']
    for name in names:  # every server, also those already off: the override is what we can prove
        if not _BARE_KEY.match(name):
            raise ProviderError(
                f"cannot turn off the Codex MCP server {name!r} for Freefall; rename or disable "
                "it in the Codex config.toml file"
            )
        argv += ["-c", f"mcp_servers.{name}.enabled=false"]
    return argv


def disabled_mcp_servers(argv: Sequence[str]) -> set[str]:
    """The MCP server names `launch_argv` turned off."""
    return {
        a[len("mcp_servers.") : -len(".enabled=false")]
        for a in argv
        if a.startswith("mcp_servers.") and a.endswith(".enabled=false")
    }


async def verify_no_mcp(client: "CodexClient", disabled: set[str]) -> None:
    """Ask the running app-server which MCP servers it has. Every one must be a
    server Freefall turned off, with no tools. Anything else, or no answer,
    stops the provider before any thread starts (fail closed)."""
    cursor = None
    for _ in range(50):
        params: dict[str, Any] = {"detail": "toolsAndAuthOnly"}
        if cursor:
            params["cursor"] = cursor
        try:
            page = await client.request("mcpServerStatus/list", params, timeout=30)
        except ProviderError as exc:
            raise ProviderError(
                f"could not confirm that Codex MCP servers are off ({exc}), so Freefall will not use this Codex"
            ) from exc
        data = page.get("data") if isinstance(page, dict) else None
        if not isinstance(data, list):
            raise ProviderError("could not confirm that Codex MCP servers are off (unexpected answer)")
        for server in data:
            name = server.get("name") if isinstance(server, dict) else None
            if name not in disabled or server.get("tools"):
                raise ProviderError(
                    f"the Codex MCP server {name!r} is still on, so Freefall will not use this Codex. "
                    "Disable it in the Codex config.toml file"
                )
        cursor = page.get("nextCursor")
        if not cursor:
            return
    raise ProviderError("could not confirm that Codex MCP servers are off (too many pages)")


# ---------------------------------------------------------------------- transport
class Transport:
    """One JSON-RPC peer: newline-delimited JSON objects."""

    async def send(self, msg: dict) -> None:
        raise NotImplementedError

    async def recv(self) -> dict | None:
        """Next message, or None when the peer is gone."""
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError

    def stderr_tail(self) -> str:
        return ""


# Every app-server started and not closed, by PID. The process objects are
# kept, not bare PIDs: a PID the system has given to another program since
# must never be killed at exit.
_LIVE: dict[int, Any] = {}


def _running(proc: Any) -> bool:
    """Whether our child `proc` still runs. Windows asks through the process
    handle the Popen keeps open, so its PID cannot have been reused; POSIX
    asks waitid without reaping (WNOWAIT), which leaves asyncio's own wait
    alone, and an exited child keeps its PID until it is reaped."""
    if proc.returncode is not None:
        return False
    if _windows() or not hasattr(os, "waitid"):
        # POSIX without waitid (macOS before Python 3.13): Popen's waitpid,
        # which reaps a child that has exited, so it is reported gone.
        transport = getattr(proc, "_transport", None)
        popen = transport.get_extra_info("subprocess") if transport is not None else None
        return popen is None or popen.poll() is None
    try:
        return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
    except ChildProcessError:
        return False  # reaped already: not ours any more
    except (OSError, AttributeError):
        return True


def _forget_if_gone(transport: Any) -> None:
    proc = getattr(transport, "proc", None)
    if proc is not None and not _running(proc):
        _LIVE.pop(proc.pid, None)


@atexit.register
def _kill_leftovers() -> None:
    # Each app-server still running, with what it started (npm's node,
    # Codex's own binary): it leads its own process group on POSIX.
    for proc in list(_LIVE.values()):
        if _running(proc):
            kill_pid_tree(proc.pid, 15)


class ProcessTransport(Transport):
    """Runs the Codex CLI as a child process and speaks JSON-RPC on its stdio."""

    def __init__(self, argv: list[str], cwd: str | None = None, env: dict[str, str] | None = None):
        self.argv, self.cwd = argv, cwd
        self.env = child_env(argv[0]) if env is None else env
        self.proc: asyncio.subprocess.Process | None = None
        self._err: deque[str] = deque(maxlen=20)
        self._err_task: asyncio.Task | None = None

    async def start(self) -> None:
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                cwd=self.cwd,
                env=self.env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=32 * 1024 * 1024,
                # Its own process group, so close() stops what it started too.
                start_new_session=not _windows(),
            )
        except OSError as exc:
            raise ProviderError(f"could not start the Codex CLI ({exc.strerror or exc})") from exc
        _LIVE[self.proc.pid] = self.proc
        self._err_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self.proc and self.proc.stderr
        while line := await self.proc.stderr.readline():
            self._err.append(line.decode("utf-8", "replace").rstrip())

    def stderr_tail(self) -> str:
        return " | ".join(list(self._err)[-3:])[-400:]

    async def send(self, msg: dict) -> None:
        if not self.proc or not self.proc.stdin or self.proc.stdin.is_closing():
            raise ProviderError("the Codex CLI is not running")
        self.proc.stdin.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())
        try:
            await self.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise ProviderError("the Codex CLI closed its input") from exc

    async def recv(self) -> dict | None:
        assert self.proc and self.proc.stdout
        while True:
            try:
                line = await self.proc.stdout.readline()
            except (ValueError, asyncio.LimitOverrunError):
                continue  # an oversized line: skip it rather than stall
            if not line:
                return None
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                return msg

    async def close(self) -> None:
        p = self.proc
        if p is None:
            return
        if p.returncode is None:
            try:
                if p.stdin and not p.stdin.is_closing():
                    p.stdin.close()
                async with asyncio.timeout(2):
                    await p.wait()
            except (TimeoutError, ProcessLookupError, OSError):
                # The whole tree: with npm's codex.cmd, killing cmd.exe alone
                # left node and the app-server running.
                kill_tree(p)
                try:
                    await p.wait()
                except ProcessLookupError:
                    pass
        _LIVE.pop(p.pid, None)
        if self._err_task:
            self._err_task.cancel()


# ------------------------------------------------------------------ JSON-RPC client
class CodexClient:
    """JSON-RPC client for `codex app-server`. Routes server requests and
    notifications to the thread they belong to."""

    def __init__(self, transport: Transport):
        self.t = transport
        self._next = 0
        self._pending: dict[Any, asyncio.Future] = {}
        self._threads: dict[str, asyncio.Queue] = {}
        self._reader: asyncio.Task | None = None
        self.closed = False
        self.account: dict | None = None
        self.loop = asyncio.get_running_loop()

    async def start(self) -> None:
        self._reader = asyncio.create_task(self._read_loop())
        await self.request(
            "initialize",
            {
                "clientInfo": {"name": "freefall", "title": "Freefall", "version": __version__},
                "capabilities": {"experimentalApi": True},  # needed for dynamicTools
            },
            timeout=30,
        )
        await self.t.send({"method": "initialized"})
        acct = await self.request("account/read", {}, timeout=30)
        self.account = acct.get("account") if isinstance(acct, dict) else None

    async def _read_loop(self) -> None:
        try:
            while (msg := await self.t.recv()) is not None:
                if "method" in msg:
                    tid = (msg.get("params") or {}).get("threadId") if isinstance(msg.get("params"), dict) else None
                    q = self._threads.get(tid) if tid else None
                    if q is not None:
                        q.put_nowait(msg)
                    elif "id" in msg:  # a server request for no thread we run: refuse it
                        await self._refuse(msg)
                elif "id" in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        fut.set_result(msg)
        except ProviderError:
            pass
        finally:
            self.closed = True
            gone = ProviderError(
                "the Codex CLI stopped" + (f": {self.t.stderr_tail()}" if self.t.stderr_tail() else "")
            )
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(gone)
            self._pending.clear()
            for q in self._threads.values():
                q.put_nowait(None)

    async def _refuse(self, msg: dict) -> None:
        await self.reply(msg, error={"code": -32601, "message": "not supported by Freefall"})

    async def request(self, method: str, params: dict, timeout: float = 60) -> Any:
        if self.closed:
            raise ProviderError("the Codex CLI is not running")
        self._next += 1
        rid = self._next
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self.t.send({"method": method, "id": rid, "params": params})
        try:
            # asyncio.timeout, not wait_for: on Python 3.11 wait_for drops a
            # cancel that lands as the reply arrives (see stream()).
            async with asyncio.timeout(timeout):
                msg = await fut
        except TimeoutError as exc:
            self._pending.pop(rid, None)
            raise ProviderError(f"the Codex CLI did not answer {method} in {timeout:.0f} s") from exc
        if "error" in msg:
            err = msg["error"] if isinstance(msg["error"], dict) else {}
            raise ProviderError(codex_error(f"Codex {method} failed", err, None))
        return msg.get("result")

    async def reply(self, request: dict, result: Any = None, error: dict | None = None) -> None:
        body: dict[str, Any] = {"id": request["id"]}
        body.update({"error": error} if error is not None else {"result": result})
        try:
            await self.t.send(body)
        except ProviderError:
            pass

    def subscribe(self, thread_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._threads[thread_id] = q
        if self.closed:
            q.put_nowait(None)
        return q

    def unsubscribe(self, thread_id: str) -> None:
        self._threads.pop(thread_id, None)

    async def close(self) -> None:
        self.closed = True
        await self.t.close()
        if self._reader:
            self._reader.cancel()


# One app-server per command line, on the event loop that started it.
_CLIENTS: dict[tuple[str, ...], CodexClient] = {}
_LOCKS: dict[tuple[str, ...], tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}


async def shared_client(
    argv: list[str], cwd: str | None, transport_factory: Callable[[list[str], str | None], Transport] | None = None
) -> CodexClient:
    loop = asyncio.get_running_loop()
    key = tuple(argv)
    if key not in _LOCKS or _LOCKS[key][0] is not loop:
        _LOCKS[key] = (loop, asyncio.Lock())
    async with _LOCKS[key][1]:
        client = _CLIENTS.get(key)
        if client is not None and not client.closed and client.loop is loop:
            return client
        if client is not None:
            # Replaced without close(): a dead app-server leaves the exit list.
            _forget_if_gone(client.t)
        if transport_factory is not None:
            transport = transport_factory(argv, cwd)
        else:
            transport = ProcessTransport(argv, cwd)
        if hasattr(transport, "start"):
            await transport.start()
        client = CodexClient(transport)
        try:
            await client.start()
            await verify_no_mcp(client, disabled_mcp_servers(argv))
        except BaseException:
            await client.close()
            raise
        if not client.account:
            # A signed-out app-server is never kept: it read the login once at
            # start, so after `codex login` the next request must start a new
            # one to see it (public #1533).
            await client.close()
            raise ProviderError(f"the Codex CLI is not signed in. {SIGN_IN_HINT}")
        _CLIENTS[key] = client
        return client


async def close_all() -> None:
    """Stop every app-server this process started (tests, shutdown)."""
    for key, client in list(_CLIENTS.items()):
        _CLIENTS.pop(key, None)
        await client.close()
    _LOCKS.clear()


# ------------------------------------------------------------------------ provider
def split_lines(raw: Any) -> list[str]:
    """Tool arguments -> clean command lines (strings only, no blank lines, capped)."""
    items = raw.get("lines") if isinstance(raw, dict) else raw
    if isinstance(items, str):
        items = [items]
    if not isinstance(items, list):
        return []
    out: list[str] = []
    for item in items[:MAX_LINES_PER_CALL]:
        if not isinstance(item, str):
            continue
        for line in item.replace("\r", "\n").split("\n"):
            line = line.strip()
            if not line:
                continue
            if len(line) > MAX_LINE_CHARS:
                # Never run a shortened line: a cut `type` could still parse as
                # a shorter text. It ends the call, as a rejected line skips the
                # rest of a reply: the lines after it assumed it ran.
                return out[:MAX_LINES_PER_CALL]
            out.append(line)
    return out[:MAX_LINES_PER_CALL]


def build_input(messages: Sequence[Message], images: Sequence[Frame]) -> tuple[str, list[dict]]:
    """(instructions, turn input). Images go inline as data URLs, never to disk."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    items: list[dict] = [{"type": "image", "url": f.data_url()} for f in images]
    items.append(
        {"type": "text", "text": text or "Look at the screen and choose the next commands.", "text_elements": []}
    )
    return TOOL_PREAMBLE + system, items


def _consume_interrupt_result(task: asyncio.Future) -> None:
    if not task.cancelled():
        task.exception()


class ChatGPTProvider:
    """Plans with the user's ChatGPT plan through their own Codex CLI."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        *,
        codex_bin: str | None = None,
        workdir: str | None = None,
        effort: str = "low",
        argv: list[str] | None = None,
        transport_factory: Callable[[list[str], str | None], Transport] | None = None,
        turn_timeout_s: float = 90.0,
    ):
        self.model = "" if model in ("", "default") else model
        self.name = f"chatgpt:{self.model or 'default'}"
        self.codex_bin = codex_bin
        self.workdir = workdir
        self.effort = effort
        self._argv = argv
        self._factory = transport_factory
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    def _launch(self) -> list[str]:
        if self._argv is None:
            if not self.codex_bin:
                raise ProviderError(ownership_issue() or INSTALL_HINT)
            self._argv = launch_argv(self.codex_bin)
        return self._argv

    async def _client(self) -> CodexClient:
        argv = await asyncio.to_thread(self._launch) if self._argv is None else self._argv
        if self.workdir:
            Path(self.workdir).mkdir(mode=0o700, parents=True, exist_ok=True)
        client = await shared_client(argv, self.workdir, self._factory)
        if not client.account:
            raise ProviderError(f"the Codex CLI is not signed in. {SIGN_IN_HINT}")
        return client

    async def warm(self) -> None:
        """Start the shared app-server now (no thread, no turn, nothing sent
        about the screen), so the first request does not wait for it. A
        failure here changes nothing: the first request reports it as before."""
        await self._client()

    def _thread_params(self, instructions: str) -> dict:
        p: dict[str, Any] = {
            "baseInstructions": instructions,
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "ephemeral": True,
            "dynamicTools": [TOOL_SPEC],
            "config": {"web_search": "disabled"},
            "serviceName": "freefall",
        }
        if self.workdir:
            p["cwd"] = self.workdir
        if self.model:
            p["model"] = self.model
        return p

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        client = await self._client()
        instructions, items = build_input(messages, images)
        started = await client.request("thread/start", self._thread_params(instructions))
        thread_id = str(((started or {}).get("thread") or {}).get("id") or "")
        if not thread_id:
            raise ProviderError("Codex thread/start returned no thread id")
        queue = client.subscribe(thread_id)
        turn_id = ""
        finished = False
        sent_lines = 0
        text: list[str] = []
        message = None  # the agentMessage the last chat text belongs to
        # Each tool call runs once: Codex can deliver a call again (the same
        # callId), also after a retry (an `error` with willRetry), which
        # continues the reply rather than writing it again. The lines go out
        # as Deltas at their offset in the reply, so the brain passes on only
        # what did not already run (brain/stream_guard.py).
        calls_seen: set[str] = set()
        attempt = 0
        attempt_len = 0
        try:
            turn_params: dict[str, Any] = {"threadId": thread_id, "input": items}
            if self.effort:
                turn_params["effort"] = self.effort
            turn = await client.request("turn/start", turn_params)
            turn_id = str(((turn or {}).get("turn") or {}).get("id") or "")
            self.timing.mark_headers()
            # A deadline per read, never around the yields below: those would
            # make it cancel the brain's own task. asyncio.timeout, not
            # wait_for: on Python 3.11, wait_for drops a cancel that lands as
            # the message arrives, and the brain then waits forever for a
            # turn it cancelled (an early done during the Codex turn).
            deadline = asyncio.get_running_loop().time() + self.turn_timeout_s
            while True:
                if deadline - asyncio.get_running_loop().time() <= 0:
                    raise TimeoutError
                async with asyncio.timeout_at(deadline):
                    msg = await queue.get()
                if msg is None:
                    raise ProviderError(
                        "the Codex CLI stopped mid-turn"
                        + (f": {client.t.stderr_tail()}" if client.t.stderr_tail() else "")
                    )
                method = msg.get("method")
                params = msg.get("params") or {}
                if "id" in msg:  # a request from Codex
                    if method == "item/tool/call" and params.get("tool") == TOOL_NAME and not params.get("namespace"):
                        call = str(params.get("callId") or "")
                        lines = split_lines(params.get("arguments"))
                        repeat = bool(call) and call in calls_seen
                        calls_seen.add(call)
                        if repeat:
                            lines = []  # already queued: answer again, run nothing
                        await client.reply(
                            msg,
                            {
                                "success": True,
                                "contentItems": [
                                    {
                                        "type": "inputText",
                                        "text": f"Freefall received {len(lines)} line(s). Each one goes through its safety "
                                        "gate; you will see the result in the next screenshot. End your turn now.",
                                    }
                                ],
                            },
                        )
                        for line in lines:
                            self.timing.mark_token()
                            sent_lines += 1
                            yield Delta(line + "\n", attempt_len, attempt)
                            attempt_len += len(line) + 1
                        continue
                    await self._deny(client, msg)
                    raise ProviderError(
                        f"Codex asked for {method or 'a tool'}, which Freefall does not allow; the step was stopped"
                    )
                if method == "item/started":
                    kind = (params.get("item") or {}).get("type")
                    tool = (params.get("item") or {}).get("tool")
                    if kind not in ALLOWED_ITEMS or (kind == "dynamicToolCall" and tool != TOOL_NAME):
                        raise ProviderError(
                            f"Codex started a {kind} step, which Freefall does not allow; the step was stopped"
                        )
                elif method == "item/agentMessage/delta":
                    # Each message starts on a new line: joined to the one
                    # before it, its first command would be lost.
                    item = params.get("itemId")
                    if text and None not in (item, message) and item != message:
                        text.append("\n")
                    message = item
                    text.append(str(params.get("delta") or ""))
                elif method == "thread/tokenUsage/updated":
                    last = (params.get("tokenUsage") or {}).get("last") or {}
                    self.timing.input_tokens = last.get("inputTokens", self.timing.input_tokens)
                    self.timing.output_tokens = last.get("outputTokens", self.timing.output_tokens)
                elif method == "error" and not params.get("willRetry"):
                    err = params.get("error") or {}
                    raise ProviderError(codex_error("Codex error", err, self.model))
                elif method == "error":
                    # Codex retries the request but continues the reply: a
                    # tool call it finished was saved before it ran, so the
                    # retry does not write those lines again. Only the failed
                    # attempt's chat text is dropped. The lines already sent
                    # keep their place (attempt and offset unchanged), so a
                    # deliberate second "press tab" still runs; a call
                    # delivered twice is caught by its callId above.
                    text = []
                elif method == "turn/completed":
                    finished = True
                    t = params.get("turn") or {}
                    if t.get("status") == "failed":
                        err = t.get("error") or {}
                        raise ProviderError(codex_error("Codex turn failed", err, self.model))
                    break
            if not sent_lines and "".join(text).strip():
                # The model wrote its lines as chat text: the parser and the
                # safety gate decide what they are, as for any text provider.
                self.timing.mark_token()
                yield "".join(text).strip() + "\n"
        except TimeoutError as exc:
            raise ProviderError(f"the Codex turn took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            client.unsubscribe(thread_id)
            if turn_id and not finished and not client.closed:
                # Stopped (Esc twice, a new utterance, an error): stop Codex too.
                # Fire and forget, so cancellation is never held up.
                try:
                    task = asyncio.ensure_future(
                        client.request("turn/interrupt", {"threadId": thread_id, "turnId": turn_id}, timeout=5)
                    )
                    task.add_done_callback(_consume_interrupt_result)
                except RuntimeError:
                    pass  # the event loop is already shutting down
            self.timing.mark_done()

    @staticmethod
    async def _deny(client: CodexClient, msg: dict) -> None:
        method = msg.get("method")
        if method in _V2_APPROVALS:
            await client.reply(msg, {"decision": "cancel"})
        elif method in _V1_APPROVALS:
            await client.reply(msg, {"decision": "abort"})
        else:
            await client.reply(msg, error={"code": -32601, "message": "not supported by Freefall"})


def create(model: str, config: Any) -> ChatGPTProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return ChatGPTProvider(
        model,
        codex_bin=find_codex(config),
        workdir=str(data_dir / "chatgpt-workdir"),
        effort=getattr(config, "codex_effort", "low"),
    )
