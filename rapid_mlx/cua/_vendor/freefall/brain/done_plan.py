"""An early done the planner's own words say is too soon.

step_done alone can end a task without another planner turn (the early done
in Brain.run). It must not when the planner's latest words name a step it
has not run yet: it will confirm or check the result by looking again, or a
value is not set as asked yet. The early done is not taken; the planner's
turn, already started on the same frame, runs, and a done it writes is
judged as before.

The latest words are the prose of the last reply, or, when that reply was
lines only, of the one just before it: a reply of bare lines carries on the
plan written one turn earlier. Older prose does not count.

A check done by a line of the same sentence ("I'll confirm by pressing
Return", "I'll confirm the To field and save") is a step that ran, and a
correction of typed text ("I need to fix the subject", then the retype) is
done by the reply's own lines: neither counts.

Seen in recorded runs: "I'll confirm via the accessibility list" (the event
sat on the wrong day), "the duration needs to be 30 minutes, so I'll open the
time button to adjust" and "I need to set it to Home" (an event whose title
still held the length). It never asks the user and never adds a done.
"""

from __future__ import annotations

import re

LOOK_BACK = 2  # replies read, newest first: the last one, or the one before when it had no prose

# A look the planner means to take on the next screen before it is done.
_CHECK = re.compile(
    r"\b(?:i['‘’]?ll|i\s+will|let\s+me|i\s+(?:want|need)\s+to|need\s+to|then|first)\s+"
    r"(?:now\s+|also\s+|first\s+)?"
    r"(?:confirm|verify|double[- ]check|make\s+sure|check\s+(?:that|whether|if|it|again|the\s+result))\b"
    r"|\bbefore\s+(?:finishing|i\s+finish|writing\s+done|i\s+write\s+done|calling\s+it\s+done)\b",
    re.IGNORECASE,
)
# The check is itself an action in the same sentence: it ran with the reply.
_BY_ACTION = re.compile(
    r"\bby\s+\w+ing\b|\b(?:press|click|type|save|select|open|retype|close|choose|switch)\b", re.IGNORECASE
)
# Something on screen that the planner says is not as asked yet.
_NOT_YET = re.compile(
    r"\bnot\s+(?:yet|been)\s+(?:confirmed|saved|created|set|added|applied|done)\b"
    r"|\bstill\s+(?:being\s+\w+|needs?\s+to|has\s+to|to\s+be)\b"
    r"|\b(?:needs?|has|have)\s+to\s+be\s+(?:set|changed|\d)"
    r"|\bi\s+(?:still\s+)?need\s+to\s+(?:set|change|adjust|update|select|choose|pick)\b"
    r"|\bso\s+i['‘’]?ll\s+\w+(?:\s+\w+){0,6}\s+to\s+(?:adjust|change|set)\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")


def latest_words(replies: list[list[str]]) -> list[str]:
    """The prose that states the plan in force: the last reply's, or the one
    before it when the last reply was lines only. `replies`: the prose of
    each planner reply of this task, oldest first."""
    for prose in reversed(replies[-LOOK_BACK:]):
        if any(p.strip() for p in prose):
            return prose
    return []


def _looks_again(sentence: str) -> bool:
    return bool(_CHECK.search(sentence)) and not _BY_ACTION.search(sentence[_CHECK.search(sentence).start() :])


def pending_step(replies: list[list[str]]) -> str | None:
    """Why step_done may not end the task now: the planner's latest words
    name a step it has not run. None when they do not, or there are none."""
    # The reason names the kind of words, never quotes them: prose can hold
    # text the user typed.
    sentences = [s for t in latest_words(replies) for s in _SENTENCE.split(t) if s.strip()]
    if any(_looks_again(s) for s in sentences):
        return "the planner's last words say it will check the result first"
    if any(_NOT_YET.search(s) for s in sentences):
        return "the planner's last words say a part is not done yet"
    return None
