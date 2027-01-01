# SPDX-License-Identifier: Apache-2.0
"""Recognise shell commands that only read, so that they need no approval.

The pattern checks in ``action_policy`` name what is known to be dangerous, and
no such list is complete: a build tool or a script can do anything. Commands
therefore run unasked only when every part of them is on the list below.
Everything that is not recognised here asks first. Ambiguity means "ask".
"""

from __future__ import annotations

import re

# Programs without an option that writes a file or starts another program.
# fmt: off
PLAIN = frozenset({
    "[", "basename", "cat", "cmp", "cut", "date", "df", "diff", "dirname", "du",
    "echo", "egrep", "false", "fgrep", "grep", "head", "jq", "ls", "md5", "nl", "od",
    "printf", "pwd", "readlink", "realpath", "shasum", "stat", "tail", "test", "tr",
    "true", "type", "uname", "wc", "which", "whoami",
})
# These create names but never replace content. ``action_policy`` has already
# refused protected paths and paths outside the workspace.
CREATE = frozenset({"mkdir", "touch"})

GIT_READ = frozenset({
    "blame", "describe", "diff", "log", "ls-files", "rev-parse", "shortlog", "show",
    "status",
})
FIND_PATTERNS = frozenset({
    "-name", "-iname", "-path", "-ipath", "-wholename", "-iwholename", "-regex",
    "-iregex",
})
# fmt: on
FIND_ACTIONS = re.compile(r"-(?:exec|ok|delete|fprint|fls)")
SORT_OPTION = re.compile(r"-[bdfghiMnRrsuVz]*(?:[kt].*)?")


def _expands(arguments):
    """An unquoted brace or leading glob could turn into an option unseen."""
    return any("{" in word or word[:1] in {"*", "?", "["} for word in arguments)


def _git(arguments):
    # Git accepts shortened long options, so --o and --e stand for --output,
    # --ext-diff and the like.
    return (
        bool(arguments)
        and arguments[0] in GIT_READ
        and not _expands(arguments)
        and not any(a.startswith(("--o", "--e", "--te")) for a in arguments)
    )


def _find(arguments):
    checked = [
        word
        for previous, word in zip(["", *arguments], arguments, strict=False)
        if previous not in FIND_PATTERNS
    ]
    return not _expands(checked) and not any(
        FIND_ACTIONS.match(word) for word in arguments
    )


def _sort(arguments):
    return not _expands(arguments) and all(
        SORT_OPTION.fullmatch(word) for word in arguments if word.startswith("-")
    )


def _uniq(arguments):
    # A second operand is an output file.
    return not _expands(arguments) and all(word.startswith("-") for word in arguments)


def _rg(arguments):
    return not _expands(arguments) and not any(
        word.startswith(("--pre", "--hostname-bin")) for word in arguments
    )


def _command(arguments):
    return arguments[:1] in (["-v"], ["-V"])


CHECKED = {
    "command": _command,
    "find": _find,
    "git": _git,
    "rg": _rg,
    "sort": _sort,
    "uniq": _uniq,
}


def _reads_only(words):
    if not words:
        return True
    program, arguments = words[0], words[1:]
    for folder in ("/bin/", "/usr/bin/"):
        program = program.removeprefix(folder)
    if program in PLAIN or program in CREATE:
        return True
    return program in CHECKED and CHECKED[program](arguments)


def is_read_only(words):
    """Whether *words*, pairs of (word, is_operator), can run without asking."""
    command = []
    index = 0
    while index < len(words):
        word, operator = words[index]
        following = words[index + 1] if index + 1 < len(words) else ("", True)
        if not operator:
            command.append(word)
        elif word in {";", "&", "&&", "|", "||", "\n"}:
            if not _reads_only(command):
                return False
            command = []
        elif (word in {">", ">>", "&>"} and following == ("/dev/null", False)) or (
            word == ">&" and following in {("1", False), ("2", False)}
        ):
            index += 1
        else:
            return False
        index += 1
    return _reads_only(command)
