"""Notes takes a note's first line as its title (its name in the list and
for AppleScript). multi-005 (test runs), "copy the first headline
... into a new note called Headline": the planner pasted or typed the
headline as the note's first line, so the note was named after the
headline, then saw "the wrong text" in the list, selected all over it and
stopped. Another test run typed the headline into one new note and the title into
a second one, so no note had both. The first turn whose table is Notes'
gets this note when the task names the note it wants."""

from __future__ import annotations

import re

from . import app_is

# "a note called Headline", "a note named 'Packing list'", "a note titled
# Ideas with ...". A quoted name runs to its closing quote; a bare one is at
# most four words and stops at a comma, a full stop or a joining word.
_CALLED = re.compile(
    r"\bnote\s+(?:called|named|titled|with\s+the\s+title)\s+"
    r"(?:[\"“'‘](?P<quoted>[^\"”'’\n]{1,80})[\"”'’]|(?P<bare>[^\s,.;:!?\"“”'‘’]+(?:\s+[^\s,.;:!?\"“”'‘’]+){0,3}))",
    re.I,
)
_STOP = re.compile(r"\s+(?:and|with|that|saying|containing|listing|holding|in|on|for|to|then|from|about)\b.*$", re.I)

NOTE = (
    'Notes: a note\'s first line is its title, the name the task gives it. For the note called "{name}", '
    'write that name first (type "{name}\\n"), then paste or type the rest on the next line. Never paste the '
    "text first, and never select all to fix the title: put the cursor at the very start instead. Title and "
    "text go in one new note: never make a second note for either. Once both are in, write done."
)


def asked_name(task: str) -> str | None:
    """The name a task gives the note it asks for, or None."""
    m = _CALLED.search(task or "")
    if m is None:
        return None
    if m.group("quoted"):
        name = m.group("quoted")
    else:
        name = _STOP.sub("", m.group("bare"))
    name = " ".join(name.split())
    return name or None


def tip(task: str, table, lines: list) -> str | None:
    if not app_is(table, "Notes"):
        return None
    name = asked_name(task)
    return NOTE.format(name=name) if name else None
