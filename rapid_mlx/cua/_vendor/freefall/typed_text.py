"""Typed text never reaches a file or a log: only its length and a kind.

The brain types values for the running task (a search, a reply, a password
after the user said yes, a card number) and keeps them in memory while it
needs them. Every log goes through `scrub` first: the run logs
(runs/*.jsonl), task notes written to tasks.sqlite, and the brain's console
output, which the app keeps as brain.log. Task titles are the user's own
requests and are never scrubbed: a task is re-run from its title. `scrub`
replaces

1. the text of every type line in a string, quoted (`type "..."`,
   `type #N "..."`, `write "..."`) anywhere, unquoted (`type x`,
   `type: x`) where a command line stands, also a line that was refused, and
2. every value this brain typed or was asked to type (the parser and the
   instant commands call `remember`), wherever it appears: a done summary,
   an error, a decider's reason,

with `[typed 12 chars: text]`. The kind is `password` for a password field,
`credential` for a line the credentials rule asked about, `payment` for one
the payments rule asked about, `card number` for 13 to 19 digits that pass
the card checksum, and `text` otherwise. The values are held in this
process's memory only, the newest `MAX_VALUES`, and are never written.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any, TextIO

MAX_VALUES = 512
# Values shorter than this are scrubbed only inside type lines: a two-letter
# value ("ok", "42") would also scrub every ordinary word or number like it.
MIN_VALUE_CHARS = 3
# Values shorter than this are scrubbed only as a whole word, so a typed
# "done" does not eat the middle of "undone". Longer ones go wherever they are.
WORD_ONLY_BELOW = 6
KINDS = ("text", "payment", "credential", "password", "card number")  # weakest first

_lock = threading.Lock()
_values: OrderedDict[str, str] = OrderedDict()
_pattern: re.Pattern[str] | None = None
_form_meta: dict[str, tuple[int, str]] = {}

_QUOTES = {'"': '"', "'": "'", "“": "”", "”": "”", "‘": "’", "’": "’", "`": "`"}
# type / write, an optional element id, a space or a colon, then a quote.
# The space or colon keeps a JSON key ("type": "object") out.
_TYPE_START = re.compile(r"""\b(type|write)(\s*#\s*\d+)?(?:\s+|\s*:\s*)(["'“”‘’`])""", re.I)
# The unquoted forms the parser also takes (`type hunter2`, `type: hunter2`,
# `type #3 hunter2`), lowercase like a command, where a command line stands:
# at the start of a line (after bullets), after ": " (a summary, an error) or
# after two spaces (a printed command, a table column).
_TYPE_BARE = re.compile(
    r"""(?:^|(?<=: )|(?<=  ))([\s>*`-]*)(type|write)(\s*#\s*\d+)?(?:\s*:\s*|\s+)(?![\[#"'“”‘’`])([^\r\n]+)""", re.M
)
_PLACEHOLDER = re.compile(r"\[typed \d+ chars?: [a-z ]+\]")
_LINE_SPLIT = re.compile(r"[^\r\n]+(?:\r\n|\n|\r)?|(?:\r\n|\n|\r)")
# Known Freefall confirmation and log suffixes that can follow a quoted
# `type` line and themselves contain quoted element names (e.g. `field "Card number"`).
_FREEFALL_SUFFIXES = (
    " (always asks:",
    " (ok)",
    " (ok,",
    " (denied:",
    " (error:",
    " (refused:",
    " (skipped:",
    " (not drawn:",
    " (the focused element",
    " (password field",
    " (target is ",
    ' (field "',
    ' (textfield "',
    ' (textarea "',
    ' (searchfield "',
    ' (combobox "',
    ' (password "',
    ' (button "',
    ' (link "',
    ' (menuitem "',
    ' (cell "',
    ' (row "',
    ' (tab "',
    ' (checkbox "',
    ' (radio "',
    ' (slider "',
    ' (document "',
    ' (terminal "',
    ' (text "',
    ' (image "',
)
_COMMAND_SEPS = frozenset({";", ",", ":", "then", "and", "|"})


def kind_of(value: str, hint: str = "text") -> str:
    """The kind a placeholder names: a card number by its shape, else `hint`."""
    digits = re.sub(r"[\s-]", "", value)
    if 13 <= len(digits) <= 19 and digits.isdigit() and _luhn(digits):
        return "card number"
    return hint if hint in KINDS else "text"


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def placeholder(value: str, kind: str | None = None) -> str:
    """`[typed 12 chars: text]`: what is kept of a typed value."""
    n = len(value)
    return f"[typed {n} char{'' if n == 1 else 's'}: {kind or _known_kind(value)}]"


def _known_kind(value: str) -> str:
    with _lock:
        hint = _values.get(value, "text")
    return kind_of(value, hint)


def remember(value: Any, kind: str = "text") -> None:
    """Scrub `value` from everything written from now on. A stronger kind
    (a password) replaces a weaker one (text) for the same value."""
    global _pattern, _form_meta
    if not isinstance(value, str) or not value:
        return
    kind = kind if kind in KINDS else "text"
    with _lock:
        old = _values.pop(value, None)
        if old is not None and KINDS.index(old) > KINDS.index(kind):
            kind = old
        _values[value] = kind
        while len(_values) > MAX_VALUES:
            _values.popitem(last=False)
        _pattern = None
        _form_meta = {}


def holds_password(text: str) -> bool:
    """`text` holds a value this brain typed into a password field (kind
    `password`), found as `scrub` finds it: a value shorter than
    WORD_ONLY_BELOW only as a whole word."""
    if not isinstance(text, str) or not text:
        return False
    with _lock:
        values = [v for v, k in _values.items() if k == "password" and len(v) >= MIN_VALUE_CHARS]
    for v in values:
        if len(v) < WORD_ONLY_BELOW:
            if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", text):
                return True
        elif v in text:
            return True
    return False


def forget_all() -> None:
    """Drop every remembered value (tests)."""
    global _pattern, _form_meta
    with _lock:
        _values.clear()
        _pattern = None
        _form_meta = {}


def _escaped_forms(value: str) -> tuple[str, ...]:
    """JSON/command-escaped forms of `value` when they differ from `value`:
    as commands.quote writes it (`_escaped`) and as json.dumps does, with and
    without ASCII escapes."""
    if value.isascii() and value.isprintable() and "\\" not in value and '"' not in value:
        return ()
    forms: list[str] = []
    if (esc := _escaped(value)) != value:
        forms.append(esc)
    for ensure_ascii in (False, True):
        esc = json.dumps(value, ensure_ascii=ensure_ascii)[1:-1]
        if esc != value and esc not in forms:
            forms.append(esc)
    return tuple(forms)


def _unescape_quoted(body: str, quote: str) -> str:
    """Unescape the escapes `commands._unquote` reads so lengths and remembered
    kinds match the typed value. A backtick value keeps its backslashes."""
    return body if quote == "`" or "\\" not in body else _unescape(body)


def _value_pattern() -> tuple[re.Pattern[str], dict[str, tuple[int, str]]]:
    global _pattern, _form_meta
    with _lock:
        if _pattern is None:
            meta: dict[str, tuple[int, str]] = {}
            word_only: dict[str, bool] = {}
            for v, hint in _values.items():
                if len(v) < MIN_VALUE_CHARS:
                    continue
                entry = (len(v), kind_of(v, hint))
                short = len(v) < WORD_ONLY_BELOW
                meta[v] = entry
                word_only[v] = short
                for esc in _escaped_forms(v):
                    if esc not in meta:
                        meta[esc] = entry
                        word_only[esc] = short
            parts = []
            # Longest first, so a value that holds a shorter one is replaced whole.
            for form in sorted(meta, key=len, reverse=True):
                e = re.escape(form)
                parts.append(rf"(?<!\w){e}(?!\w)" if word_only[form] else e)
            _pattern = re.compile("|".join(parts)) if parts else re.compile(r"(?!)")
            _form_meta = meta
        return _pattern, _form_meta


def _unescaped_quotes(line: str, start: int, end: int, close: str, escapes: bool) -> list[int]:
    qs: list[int] = []
    j = start
    while j < end:
        if escapes and line[j] == "\\" and j + 1 < end:
            j += 2
            continue
        if line[j] == close:
            qs.append(j)
        j += 1
    return qs


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _is_command_sep(between: str) -> bool:
    return between.strip() in _COMMAND_SEPS


def _is_freefall_suffix(tail: str, has_later: bool) -> bool:
    """True when `tail` is one balanced Freefall parenthesized suffix (e.g.
    ` (always asks: payment: field "Card number")` or ` (ok)`), optionally
    followed by a command separator when another quoted `type`/`write` follows."""
    if not tail.startswith(_FREEFALL_SUFFIXES):
        return False
    depth = 0
    in_dq = False
    i = 1  # tail[0] == " ", tail[1] == "("
    n = len(tail)
    close_paren = -1
    while i < n:
        ch = tail[i]
        if in_dq:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_dq = False
        elif ch == '"':
            in_dq = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_paren = i
                break
        i += 1
    if close_paren < 0 or in_dq:
        return False
    after = tail[close_paren + 1 :]
    return _is_command_sep(after) if has_later else not after.strip()


def _strongest_kind(values: Iterable[str]) -> str:
    return max((_known_kind(v) for v in values), key=KINDS.index, default="text")


# A hidden span of a line: where its verb starts, the verb and its `#N` as
# printed, where the value starts and ends, where the text after it starts,
# and the value's opening quote (None: unquoted, read as it stands).
_Span = tuple[int, str, int, int, int, str | None]


def _value_of(body: str, span: _Span) -> str:
    _, _, start, end, _, quote = span
    return body[start:end] if quote is None else _unescape_quoted(body[start:end], quote)


def _bare_spans(body: str, end_idx: int, spans: list[_Span]) -> list[_Span]:
    """Where `_TYPE_BARE` hides text once `spans` are replaced the way a
    quoted type line is printed (`type [typed N chars: kind]`): the unquoted
    pass then reads the rest of a line as a value (`: type: “x` reads ` “x`)."""
    out: list[str] = []
    # (output start, original start, replaced): an output index maps back
    # into its piece, or to the start of a replaced span.
    pieces: list[tuple[int, int, bool]] = []
    pos = n = 0
    for at, verb_el, _start, _end, tail, _quote in spans:
        pieces.append((n, pos, False))
        out.append(body[pos:at])
        n += at - pos
        text = f"{verb_el} [typed 0 chars: text]"
        pieces.append((n, at, True))
        out.append(text)
        n += len(text)
        pos = tail
    pieces.append((n, pos, False))
    out.append(body[pos:end_idx])
    printed = "".join(out)

    def back(i: int) -> int:
        o_start, orig, replaced = [p for p in pieces if p[0] <= i][-1]
        return orig if replaced else orig + i - o_start

    return [
        (back(bm.start(2)), bm.group(2) + (bm.group(3) or ""), back(bm.start(4)), end_idx, end_idx, None)
        for bm in _TYPE_BARE.finditer(printed)
    ]


def _scrub_quoted_line(line: str) -> str:
    body = line.rstrip("\r\n")
    ending = line[len(body) :]
    end_idx = len(body)
    found = [
        (m.start(), m.group(1) + (m.group(2) or ""), m.end(), val_end, tail, m.group(3))
        for m, val_end, tail in _quoted_spans(body, end_idx)
    ]
    if not found:
        return line
    printed = [s for s in found if not _PLACEHOLDER.fullmatch(_value_of(body, s).strip())]
    # Each value is hidden at least to the last closing quote on the line, as
    # the parser reads a command line (`type "a" (ok); type "b"` types
    # `a" (ok); type "b`); for the first type start that is the whole quoted
    # span the last-quote rule hides. The escape-aware split only measures
    # the values inside it and finds later type lines after it.
    # Each span with the value the split read, which names its kind.
    spans: list[tuple[_Span, str]] = []
    for s in found:
        at, verb_el, start, val_end, tail, quote = s
        last = body.rfind(_QUOTES.get(quote, quote), start, end_idx)
        if last + 1 > tail:
            val_end, tail = last, last + 1
        spans.append(((at, verb_el, start, val_end, tail, quote), _value_of(body, s)))
    # The last-quote rule's own span: the first type start to the last
    # closing quote on the line (to the line's end without one).
    at, verb_el, start, _, _, quote = found[0]
    last = body.rfind(_QUOTES.get(quote, quote), start, end_idx)
    first = (at, verb_el, start, last, last + 1, quote) if last >= 0 else (at, verb_el, start, end_idx, end_idx, quote)
    main_printed = [] if _PLACEHOLDER.fullmatch(body[start : first[3]].strip()) else [first]
    # The unquoted pass reads the printed line again; whatever it would hide
    # after the last-quote rule's span or after the split's spans stays hidden.
    spans += [
        (b, _value_of(body, b)) for b in _bare_spans(body, end_idx, main_printed) + _bare_spans(body, end_idx, printed)
    ]
    spans.sort(key=lambda sv: (sv[0][0], sv[0][5] is None))
    groups: list[tuple[_Span, int, int, list[str]]] = []
    for s, value in spans:
        if groups and s[0] < groups[-1][2]:
            g, g_end, g_tail, values = groups[-1]
            if s[4] > g_tail:
                g_end, g_tail = s[3], s[4]
            groups[-1] = (g, g_end, g_tail, [*values, value])
        else:
            groups.append((s, s[3], s[4], [value]))
    out: list[str] = []
    pos = 0
    for g, g_end, g_tail, values in groups:
        at, verb_el, start, _, _, quote = g
        out.append(body[pos:at])
        value = _value_of(body, (at, verb_el, start, max(start, g_end), g_tail, quote))
        if _PLACEHOLDER.fullmatch(value.strip()):
            out.append(body[at:g_tail])
        else:
            out.append(f"{verb_el} {placeholder(value, _strongest_kind([value, *values]))}")
        pos = g_tail
    out.append(body[pos:])
    out.append(ending)
    return "".join(out)


def _quoted_spans(body: str, end_idx: int) -> list[tuple[re.Match[str], int, int]]:
    """Each quoted type start on the line with where its value ends and where
    the text after it starts, read escape-aware (`\\"` does not close)."""
    spans: list[tuple[re.Match[str], int, int]] = []
    pos = 0
    next_match = _TYPE_START.search(body, pos)
    while next_match is not None:
        m = next_match
        quote = m.group(3)
        close = _QUOTES.get(quote, quote)
        escapes = quote != "`"
        start = m.end()
        all_qs = _unescaped_quotes(body, start, end_idx, close, escapes)
        if not all_qs:
            raw_val = body[start:end_idx]
            tail_start = end_idx
            next_match = None
        else:
            q0 = all_qs[0]
            if len(all_qs) == 1:
                if q0 + 1 >= end_idx or not _is_word_char(body[q0 + 1]):
                    raw_val, tail_start = body[start:q0], q0 + 1
                else:
                    # Mid-word unescaped quote with no closing quote after it
                    # (e.g. `type "Tr0ub4"dor`): fail closed so nothing leaks.
                    raw_val, tail_start = body[start:end_idx], end_idx
            else:
                later = _TYPE_START.search(body, q0 + 1)
                has_later = later is not None
                limit = later.start() if later is not None else end_idx
                rest_qs_empty = not any(q < limit for q in all_qs[1:])
                after_q0 = next((q for q in all_qs[1:] if q >= limit), None)
                later_owns_quotes = after_q0 is None or any(
                    tm.end() - 1 == after_q0 for tm in _TYPE_START.finditer(body, limit, after_q0 + 1)
                )
                tail_slice = body[q0 + 1 : limit]
                can_stop = later_owns_quotes and (
                    _is_freefall_suffix(tail_slice, has_later)
                    or (has_later and rest_qs_empty and _is_command_sep(tail_slice))
                )
                if can_stop:
                    # A balanced Freefall suffix (possibly quoting a field name) or a
                    # clean command separator before a later `type`/`write`: stop at
                    # the first closing quote.
                    raw_val, tail_start = body[start:q0], q0 + 1
                else:
                    # Unescaped inner quotes (e.g. `type "alice", "Tr0ub4dor&3"` or
                    # `type "The "big" hunter2: type "yes" ok"`): fail closed to the
                    # last quote on the line so nothing inside leaks.
                    close_pos = all_qs[-1]
                    raw_val, tail_start = body[start:close_pos], close_pos + 1
            next_match = _TYPE_START.search(body, tail_start)
        spans.append((m, start + len(raw_val), tail_start))
    return spans


def scrub(text: Any) -> Any:
    """`text` with every typed value replaced by its placeholder. Anything
    that is not a string comes back as it is."""
    if not isinstance(text, str) or not text:
        return text
    out = "".join(_scrub_quoted_line(m.group(0)) for m in _LINE_SPLIT.finditer(text))
    out = _TYPE_BARE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3) or ''} {placeholder(m.group(4))}", out)
    pattern, form_meta = _value_pattern()
    if pattern.pattern != "(?!)":

        def _replace(m: re.Match[str]) -> str:
            matched = m.group(0)
            info = form_meta.get(matched)
            if info is not None:
                n, kind = info
                return f"[typed {n} char{'' if n == 1 else 's'}: {kind}]"
            return placeholder(matched)

        out = pattern.sub(_replace, out)
    return out


SECRET_KINDS = frozenset(KINDS) - {"text"}


def _secret_kind(value: str) -> str | None:
    """The value's kind when it is a secret (a password, a credential, a
    payment value, a card number by its shape), else None."""
    kind = _known_kind(value)
    return kind if kind in SECRET_KINDS else None


# A quoted type value up to its own closing quote, read with the escapes
# commands.quote writes (\" \\ \n \t): several type lines joined on one line
# ("Recent: type "a" (ok); type "b" (ok)") are each found, and a value that
# holds a quote or a backslash is read whole.
_TYPE_QUOTED = re.compile(
    r"""\b(type|write)(\s*#\s*\d+)?(?:\s+|\s*:\s*)"""
    r"""(?:"((?:[^"\\\r\n]|\\.)*)"|'((?:[^'\\\r\n]|\\.)*)'|“([^”\r\n]*)”|`([^`\r\n]*)`)""",
    re.I,
)
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}


def _unescape(value: str) -> str:
    """A quoted value as the parser reads it (commands._unquote)."""
    out, i = [], 0
    while i < len(value):
        if value[i] == "\\" and i + 1 < len(value):
            out.append(_ESCAPES.get(value[i + 1], "\\" + value[i + 1]))
            i += 2
            continue
        out.append(value[i])
        i += 1
    return "".join(out)


def _escaped(value: str) -> str:
    """The value as it stands inside a quoted line (commands.quote without its quotes)."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")


def _secret_line(m: re.Match[str]) -> str:
    verb, el = m.group(1), m.group(2) or ""
    raw = next(v for v in m.groups()[2:] if v is not None)
    value = _unescape(raw) if m.group(3) is not None or m.group(4) is not None else raw
    if _PLACEHOLDER.fullmatch(value.strip()) or (kind := _secret_kind(value) or _secret_kind(raw)) is None:
        return m.group(0)
    return f"{verb}{el} {placeholder(value, kind)}"


def _anywhere(value: str) -> bool:
    """Replaced wherever it stands (pass 2): long enough not to eat ordinary
    words and numbers. A short value or a short all-digit one (a CVV 737, a
    PIN) is replaced only as a type line's value: anywhere else it would
    also replace the 737 of "click 737 412" and move the decider's target."""
    if len(value) < MIN_VALUE_CHARS:
        return False
    return not (value.isdigit() and len(value) < WORD_ONLY_BELOW)


def scrub_secrets(text: Any) -> Any:
    """`text` with only the typed secrets replaced by their placeholders:
    1. the value of a quoted type line whose kind is a secret (SECRET_KINDS),
       escapes read as the parser reads them;
    2. a remembered secret right after a bare type verb (`type 737`);
    3. every remembered secret long enough (`_anywhere`) wherever it appears,
       as typed and as quoted or JSON-escaped (`_escaped_forms`), in a
       status or an error.
    Plain typed text stays, so a check that reads the lines that ran (the
    done check, decide/base.lines_that_ran_text) still sees what was typed
    into a search box or a note, while a password never leaves the brain."""
    if not isinstance(text, str) or not text:
        return text
    out = _TYPE_QUOTED.sub(_secret_line, text)
    with _lock:
        secrets = [(v, kind_of(v, k)) for v, k in _values.items()]
    secrets = sorted(((v, k) for v, k in secrets if k in SECRET_KINDS), key=lambda vk: len(vk[0]), reverse=True)
    for value, kind in secrets:
        mark = placeholder(value, kind)
        bare = rf"\b(type|write)(\s*#\s*\d+)?(\s+|\s*:\s*){re.escape(value)}(?=$|[\s),;])"
        out = re.sub(bare, lambda m, mark=mark: f"{m.group(1)}{m.group(2) or ''} {mark}", out, flags=re.I)
        if _anywhere(value):
            for form in dict.fromkeys((value, *_escaped_forms(value))):
                e = re.escape(form)
                out = re.sub(rf"(?<!\w){e}(?!\w)" if len(form) < WORD_ONLY_BELOW else e, mark, out)
    return out


class ScrubbedStream:
    """A text stream that scrubs what is written to it, then passes it on."""

    def __init__(self, inner: TextIO):
        self._inner = inner

    def write(self, s: str) -> int:
        self._inner.write(scrub(s))
        return len(s)

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def scrub_console() -> None:
    """Scrub everything this process prints on stdout and stderr (the brain
    the app starts: its output is brain.log). Safe to call twice."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is not None and not isinstance(stream, ScrubbedStream):
            setattr(sys, name, ScrubbedStream(stream))


def scrub_obj(obj: Any, keep: frozenset[str] = frozenset()) -> Any:
    """`scrub` on every string in nested dicts, lists and tuples. Dict keys
    and the values of the keys in `keep` stay as they are."""
    if isinstance(obj, str):
        return scrub(obj)
    if isinstance(obj, dict):
        return {k: (v if k in keep else scrub_obj(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_obj(v) for v in obj]
    return obj
