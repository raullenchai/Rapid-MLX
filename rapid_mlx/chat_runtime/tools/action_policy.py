# SPDX-License-Identifier: Apache-2.0
"""Deterministic approval heuristics, not an OS sandbox."""

from __future__ import annotations

import ast
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from ..path_policy import resolve_candidate
from ..path_policy import sensitive as secret_path
from .read_only import is_read_only


@dataclass(frozen=True)
class Policy:
    prompt: bool = False
    risk: str = "file"
    reason: str = "Workspace file change with an undo checkpoint."
    allow_conversation: bool = True


def actions_enabled():
    return os.environ.get("RAPID_MLX_CHAT_ACTION_TOOLS", "1").lower() not in {
        "0",
        "false",
        "off",
    }


def resolve_path(workspace, path):
    return resolve_candidate(workspace, path)[2]


def runs_later(target):
    """Startup items, editor tasks, hooks and the like live in these places."""
    # The whole path: the workspace itself may be a settings folder.
    if any(part.startswith(".") for part in target.parts):
        return True
    home = Path.home().resolve()
    # Compare without case: the default Mac file system ignores it.
    parts = [part.casefold() for part in target.parts]
    return any(
        parts[: len(home.parts) + 1]
        == [*(part.casefold() for part in home.parts), folder]
        for folder in ("library", "applications", "bin")
    )


def file_policy(workspace, path):
    root, candidate, target = resolve_candidate(workspace, path)
    if secret_path(candidate) or secret_path(target):
        return Policy(
            True,
            "secret",
            "Secrets-like file paths are denied.",
            False,
        )
    if not target.is_relative_to(root):
        return Policy(
            True,
            "outside_workspace",
            "File is outside this conversation's workspace.",
            False,
        )
    if any(
        p in {".git", ".bashrc", ".zshrc", ".profile", ".bash_profile", ".zprofile"}
        for p in target.parts
    ):
        return Policy(
            True, "dangerous", "Repository metadata or shell startup file.", False
        )
    if runs_later(target):
        return Policy(
            True,
            "dangerous",
            "Hidden or system folder; files here can run later without asking.",
            False,
        )
    return Policy()


# Independently authored patterns. Broad matches deliberately prefer a prompt
# when shell text is ambiguous. No auxiliary model decides authorization.
RULES = (
    (r"\b(?:rm|rmdir)\b", "File or directory deletion"),
    (r"\b(?:sudo|doas|su)\b", "Privilege escalation"),
    (
        r"\bgit\b[^\n;]*\b(?:push|reset|clean|checkout|restore)\b",
        "Git remote or destructive worktree operation",
    ),
    (r"\b(?:chmod|chown|chgrp)\b", "Permission or ownership change"),
    (
        r"\b(?:mkfs\w*|fdisk|diskutil|dd|mount|umount|shutdown|reboot|halt|launchctl|systemctl)\b",
        "Disk or system mutation",
    ),
    (r"\b(?:kill|pkill|killall)\b", "Process termination"),
    (
        r"\bfind\b[^\n]*-(?:delete|exec|execdir)\b",
        "Find can delete files or execute programs",
    ),
    (
        r"\b(?:curl|wget)\b[^\n]*\|[^\n]*\b(?:sh|bash|zsh|python\d*)\b",
        "Remote code execution",
    ),
    (
        r"\b(?:eval|exec|source)\b|\b(?:sh|bash|zsh|dash|perl|ruby|node)\s+.*",
        "Indirect code execution",
    ),
    (
        r"\b(?:pip\d*|npm|brew|apt|apt-get|yum)\b.*\b(?:install|uninstall|remove|upgrade)\b",
        "Package installation or removal",
    ),
    (
        r"\b(?:drop\s+(?:table|database)|truncate\s+|delete\s+from)\b",
        "Database mutation",
    ),
    (
        r"169\.254\.169\.254|metadata\.google\.internal|100\.100\.100\.200|fd00:ec2::254",
        "Cloud credential endpoint",
    ),
    (
        r"\b(?:rmtree|unlink|rmdir|remove|system|popen|subprocess|killpg|chmod|chown)\b",
        "Code may delete, spawn processes, or change system state",
    ),
    (
        r"\b(?:socket|requests|httpx|http|aiohttp|urllib3?|ftplib|smtplib|paramiko|websockets)\b",
        "Code network access",
    ),
    (
        r"\b(?:eval|exec|compile|__import__|getattr)\s*\(|\b(?:base64|b64decode|ctypes|importlib)\b",
        "Dynamic or obfuscated execution",
    ),
    (r"(?:\$\(|`|\$\{|\$[A-Za-z_]|<\(|>\()", "Dynamic shell expansion"),
    (
        r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]",
        "Invisible command characters",
    ),
)
COMPILED_RULES = [
    (re.compile(pattern, re.I | re.S), reason) for pattern, reason in RULES
]

NETWORK_CLIENTS = {
    "curl",
    "wget",
    "nc",
    "ncat",
    "netcat",
    "socat",
    "ssh",
    "scp",
    "sftp",
    "rsync",
    "ftp",
    "http",
    "https",
}


SHELL_OPERATOR_CHARS = ";&|<>()\n"
# Multi-character shell operators, longest first; anything else is one char.
SHELL_OPERATORS = sorted(
    ["&&", "||", ";;", "|&", ">>", "<<<", "<<", ">&", "<&", "&>>", "&>", ">|", "<>"],
    key=len,
    reverse=True,
)


def shell_words(text):
    """Split POSIX shell text into (word, is_operator) pairs.

    Unlike shlex, this keeps whether punctuation was unquoted, so a quoted or
    escaped ``;`` is an argument rather than a command separator. Command
    substitution needs no handling here: the dynamic expansion rule prompts.
    """

    words = []
    word = []
    started = False
    quote = None
    index = 0

    def flush():
        nonlocal started
        if started:
            words.append(("".join(word), False))
        word.clear()
        started = False

    while index < len(text):
        char = text[index]
        if quote == "'":
            if char == "'":
                quote = None
            else:
                word.append(char)
        elif quote == '"':
            if char == '"':
                quote = None
            elif char == "\\" and text[index + 1 : index + 2] in {'"', "\\", "$", "`"}:
                index += 1
                word.append(text[index])
            else:
                word.append(char)
        elif char == "\\":
            if index + 1 >= len(text):
                raise ValueError("trailing escape")
            index += 1
            word.append(text[index])
            started = True
        elif char in "'\"":
            quote = char
            started = True
        elif char in " \t\r":
            flush()
        elif char == "#" and not started:
            while index < len(text) and text[index] != "\n":
                index += 1
            continue
        elif char in SHELL_OPERATOR_CHARS:
            flush()
            end = index + next(
                (len(op) for op in SHELL_OPERATORS if text.startswith(op, index)), 1
            )
            words.append((text[index:end], True))
            index = end
            continue
        else:
            word.append(char)
            started = True
        index += 1
    if quote:
        raise ValueError("unterminated quote")
    flush()
    return words


def strip_workspace_cd(text, workspace):
    """Ignore one leading, literal no-op cd for policy inspection only."""
    # Match raw text, before normalization or quote removal can hide expansion.
    # Deliberately accept only unquoted ASCII path characters, no options,
    # redirections, expansions, escapes, or additional cd operands.
    prefix = re.match(
        r"\A[ \t]*cd[ \t]+([A-Za-z0-9_./:@%+=,-]+)[ \t]*(?:&&|;(?![;&]))",
        text,
    )
    if not prefix:
        return text
    target = prefix[1]
    # The runner uses /bin/sh with cwd=workspace. Dot-relative paths bypass
    # CDPATH (which owners can opt into the terminal environment); bare relative
    # names do not.
    if not target.startswith(("/", "./", "../")) and target not in {".", ".."}:
        return text
    if not text[prefix.end() :].strip():
        return text
    try:
        root, candidate, _ = resolve_candidate(workspace, target)
        if candidate.resolve(strict=True) != root:
            return text
        # /bin/sh's logical cd removes .. before following symlinks; require
        # that interpretation to reach the root too.
        if Path(os.path.normpath(candidate)).resolve(strict=True) != root:
            return text
    except (OSError, RuntimeError, ValueError):
        return text
    # Do not recurse: another cd in the remainder retains the existing gate.
    return text[prefix.end() :]


def scan_code(text, workspace, *, python=False):
    if len(text.encode()) > 65536:
        return "Code exceeds the inspection limit"
    if not python:
        if re.search(r"[\x00-\x08\x0b-\x1f\x7f]", text):
            return "Invisible command characters"
        text = strip_workspace_cd(text, workspace)
    normalized = unicodedata.normalize("NFKC", text).replace("\\\n", "")
    if not python:
        # Discarding stdout/stderr is not an outside-workspace file mutation.
        normalized = re.sub(
            r"(?<![\w])(?:[012])?>>?\s*/dev/null(?=[\s;&|]|$)", "", normalized
        )
    for pattern, reason in COMPILED_RULES:
        if pattern.search(normalized):
            return reason
    if python:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return "Python could not be inspected"
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if secret_path(value):
                    return "Secrets-like path or credential access"
                if "\n" not in value and "\x00" not in value:
                    try:
                        if secret_path(resolve_path(workspace, value)):
                            return "Secrets-like path or credential access"
                    except (OSError, ValueError):
                        return "Code path could not be inspected"
                if (
                    value == ".." or value.startswith(("/", "~", "../")) or "/" in value
                ) and "\n" not in value:
                    try:
                        if not resolve_path(workspace, value).is_relative_to(
                            Path(workspace)
                        ):
                            return "Code references a path outside the workspace"
                    except (OSError, ValueError):
                        return "Code path could not be inspected"
        return None
    try:
        words = shell_words(normalized)
    except ValueError:
        return "Shell quoting could not be inspected"
    tokens = [token for token, _ in words]
    operators = [operator for _, operator in words]

    def starts_command(index):
        return index == 0 or (
            operators[index - 1]
            and all(char in ";&|()\n" for char in tokens[index - 1])
        )

    def is_lookup(index):
        previous = tokens[index - 1] if index else ""
        if previous in {"which", "type"}:
            return starts_command(index - 1)
        return (
            previous in {"-v", "-V"}
            and index >= 2
            and tokens[index - 2] == "command"
            and starts_command(index - 2)
        )

    # Backstop for shell forms the command-position walk below cannot model
    # (compound commands, exec, sudo, env options, option terminators).
    # Quoting does not stop a shell from running a name, so any client name
    # needs approval unless it is the operand of a lookup that starts a command.
    for index, (token, operator) in enumerate(words):
        if (
            not operator
            and Path(token).name.lower() in NETWORK_CLIENTS
            and not is_lookup(index)
        ):
            return "Network client"
    command_start = True
    wrapper = None
    skip_operand = False
    for index, token in enumerate(tokens):
        if operators[index] and all(char in ";&|()\n" for char in token):
            command_start = True
            wrapper = None
            skip_operand = False
        elif command_start:
            if (
                token.isdigit()
                and index + 1 < len(tokens)
                and operators[index + 1]
                and tokens[index + 1][0] in "<>"
            ):
                return "Shell redirection before command"
            if (
                operators[index]
                and all(char in "<>&|" for char in token)
                and ("<" in token or ">" in token)
            ):
                return "Shell redirection before command"
            if skip_operand:
                skip_operand = False
                continue
            if wrapper == "command" and token in {"-v", "-V"}:
                command_start = False
                continue
            # A glob or brace pattern in command position expands to a name
            # the checks here never see (c[u]rl, {c,}url).
            if (
                token not in {"[", "[["}
                and not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*\+?=.*", token)
                and re.search(r"[*?[]|\{.*(?:,|\.\.).*\}", token)
            ):
                return "Dynamic shell expansion"
            name = Path(token).name.lower()
            if wrapper and token.startswith(("-S", "--split-string")):
                return "Indirect command execution"
            if wrapper and token.startswith("-"):
                if wrapper == "env":
                    if token in {"-u", "--unset", "-C", "--chdir", "-a", "--argv0"}:
                        skip_operand = True
                    elif token not in {
                        "--",
                        "-i",
                        "--ignore-environment",
                        "-0",
                        "--null",
                    } and not token.startswith(
                        ("-u", "-C", "-a", "--unset=", "--chdir=", "--argv0=")
                    ):
                        return "Indirect command execution"
                continue
            if name in {
                "xargs",
                "timeout",
                "nice",
                "nohup",
                "stdbuf",
                "time",
                "builtin",
                "coproc",
                "function",
                "setsid",
                "chroot",
                "chrt",
                "taskset",
                "runuser",
                "strace",
            }:
                return "Indirect command execution"
            if name in {"env", "command", "busybox", "toybox"}:
                wrapper = name
            elif token in {
                "if",
                "then",
                "else",
                "elif",
                "while",
                "until",
                "do",
                "!",
                "{",
            }:
                continue
            elif not (
                token.startswith("-")
                or re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*\+?=.*", token)
            ):
                command_start = False
    for token in tokens:
        if secret_path(token):
            return "Secrets-like path or credential access"
        try:
            if secret_path(resolve_path(workspace, token)):
                return "Secrets-like path or credential access"
        except (OSError, RuntimeError, ValueError):
            return "Command path could not be inspected"
    # Scan normalized shell words as well (r'm' / escaped spellings).
    words = " ".join(tokens).replace("\\", "")
    for pattern, reason in COMPILED_RULES:
        if pattern.search(words):
            return reason
    if re.search(r"(?:^|[;&|\n])\s*(?:cd|pushd)\b", normalized):
        return "Command changes the workspace directory"
    # Resolve every path token for commands with writes, not only redirections.
    writes = re.search(
        r"(?:>|\b(?:tee|cp|mv|install|touch|mkdir|truncate|sed|perl)\b)", normalized
    )
    if writes:
        for token in re.findall(r"(?:[^\s'\"<>;&|]+)", normalized):
            if token.startswith(("/", "~", "../")) or "/../" in token:
                if not resolve_path(workspace, token).is_relative_to(Path(workspace)):
                    return "Command may write outside the workspace"
        for token in tokens:
            if not token.startswith("-") and file_policy(workspace, token).risk in {
                "secret",
                "dangerous",
            }:
                return "Command may change a protected path"
        # Relative symlinks also cross the boundary.
        for token in tokens:
            if (
                token
                and not token.startswith("-")
                and not resolve_path(workspace, token).is_relative_to(Path(workspace))
            ):
                return "Command may write through a path outside the workspace"
    if tokens and re.fullmatch(r"python(?:3(?:\.\d+)?)?", Path(tokens[0]).name):
        if "-c" in tokens:
            index = tokens.index("-c")
            return (
                scan_code(tokens[index + 1], workspace, python=True)
                if index + 1 < len(tokens)
                else "Missing Python code"
            )
        scripts = [t for t in tokens[1:] if t.endswith(".py")]
        if scripts:
            path = resolve_path(workspace, scripts[0])
            if not path.is_relative_to(Path(workspace)) or secret_path(path):
                return "Python script is outside the workspace or protected"
            try:
                if path.stat().st_size > 65536:
                    return "Python script exceeds the inspection limit"
                return scan_code(path.read_text(), workspace, python=True)
            except (OSError, UnicodeError):
                return "Python script could not be inspected"
    return None


def execution_policy(text, workspace, *, python=False):
    reason = scan_code(text, workspace, python=python)
    if reason:
        return Policy(
            True, "dangerous", reason + "; approval is required every time.", False
        )
    if not python and is_read_only(strip_workspace_cd(text, workspace)):
        return Policy(False, "execution", "Reads only.")
    return Policy(
        True,
        "execution",
        "Runs code on this Mac with your account's access.",
    )


def configured_policy(policy):
    if os.environ.get("RAPID_MLX_CHAT_APPROVALS", "").lower() == "always":
        return Policy(
            True,
            policy.risk,
            "All side-effect calls require approval. " + policy.reason,
            False,
        )
    return policy
