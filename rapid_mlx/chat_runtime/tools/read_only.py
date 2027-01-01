# SPDX-License-Identifier: Apache-2.0
"""Recognise shell commands that only read, so that they need no approval.

The pattern checks in ``action_policy`` name what is known to be dangerous, and
no such list is complete: a build tool or a script can do anything. Commands
therefore run unasked only when this module recognises every part of them.

It does not try to understand the shell. It accepts a small, unambiguous subset
of its syntax, in which a word means the same to us and to any shell, and asks
about everything else: escapes, ``$``, comments, braces, control characters.
"""

from __future__ import annotations

import re

# Programs without an option that writes a file or starts another program.
# fmt: off
PLAIN = frozenset({
    "[", "basename", "cat", "cmp", "cut", "date", "df", "diff", "dirname", "du",
    "echo", "egrep", "false", "fgrep", "grep", "head", "jq", "ls", "md5", "nl", "od",
    "pwd", "readlink", "realpath", "shasum", "stat", "tail", "test", "tr", "true",
    "type", "uname", "wc", "which", "whoami",
    # These two create names but never replace content. ``action_policy`` has
    # already refused protected paths and paths outside the workspace.
    "mkdir", "touch",
})
# fmt: on
# Git is not here: a repository's own configuration can name programs that
# even ``git status`` runs. Nor is ``printf``: the shell's own one can assign to
# a variable such as PATH (``printf 'x%n' PATH``).

_SAFE = r"A-Za-z0-9_./:@%+=,^~\-"
TOKEN = re.compile(
    rf"""
    (?P<space>[ \t]+)
  | (?P<quiet>(?:[12]?>>?[ ]?|&>[ ]?)/dev/null(?=[ \t\n;&|]|$)|2>&1(?=[ \t\n;&|]|$))
  | (?P<separator>&&|\|\||[;&|\n])
  | (?P<word>(?:[{_SAFE}*?\[\]]|'[^'\x00-\x1f\x7f]*'|"[^"$`\\\x00-\x1f\x7f]*")+)
    """,
    re.VERBOSE,
)
QUOTED = re.compile(r"'([^']*)'|\"([^\"]*)\"")
# A file name can look like an option, so a wildcard could turn into one.
WILDCARD = re.compile(r"[*?\[]")

FIND_ACTIONS = re.compile(r"-(?:exec|ok|delete|fprint|fls)")
SORT_OPTION = re.compile(r"-[bdfghiMnRrsuVz]*(?:[kt].*)?")


def _options(arguments):
    return [word for word in arguments if word.startswith("-")]


# Programs that only read unless an option says otherwise.
CHECKED = {
    "command": lambda a: a[:1] in (["-v"], ["-V"]),
    "find": lambda a: not any(FIND_ACTIONS.match(word) for word in a),
    "rg": lambda a: not any(w.startswith(("--pre", "--hostname-bin")) for w in a),
    "sort": lambda a: all(SORT_OPTION.fullmatch(word) for word in _options(a)),
    # An operand could be the output file.
    "uniq": lambda a: all(re.fullmatch(r"-[cdiu]+", word) for word in a),
}


def _commands(text):
    """Split into commands of (word, has_wildcard), or None if not recognised."""
    commands = [[]]
    position = 0
    while position < len(text):
        match = TOKEN.match(text, position)
        if match is None:
            return None
        kind, token = match.lastgroup, match[0]
        position = match.end()
        if kind == "separator":
            commands.append([])
        elif kind == "word":
            bare = QUOTED.sub("", token)
            word = QUOTED.sub(lambda m: m[1] if m[1] is not None else m[2], token)
            commands[-1].append((word, bool(WILDCARD.search(bare))))
    return commands


def _reads_only(command):
    if not command:
        return True
    words = [word for word, _ in command]
    program, arguments = words[0], words[1:]
    for folder in ("/bin/", "/usr/bin/"):
        program = program.removeprefix(folder)
    if program in PLAIN:
        return True
    return (
        program in CHECKED
        and not any(wildcard for _, wildcard in command)
        and CHECKED[program](arguments)
    )


def is_read_only(text):
    """Whether the shell command *text* can run without asking."""
    commands = _commands(text)
    return commands is not None and all(map(_reads_only, commands))
