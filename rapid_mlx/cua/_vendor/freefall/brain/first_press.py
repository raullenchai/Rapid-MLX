"""The first press of a task, guessed while the planner writes its reply.

The planner still writes every line, and only its lines run. While it
thinks, the brain guesses which element its first press lands on: the one
pressable element of the turn's table whose name shares the most words with
the request. The safety gate asks that line's risk question at once
(SafetyGate.prefetch_risk). When the planner's line is that exact line on
the same frame, the gate takes the answer it already has instead of asking
again; any other line is checked as before. So nothing runs, and nothing
asks, differently: the risk answer is only ready sooner. No model is called
for the guess.
"""

from __future__ import annotations

import re

from ..commands import element_name

MAX_CANDIDATES = 24
# Roles a `press #N` presses. A text field only takes focus, which the gate's
# fast path allows without a risk question.
PRESSABLE = {
    "AXButton",
    "AXCheckBox",
    "AXRadioButton",
    "AXMenuItem",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXDisclosureTriangle",
    "AXTab",
    "AXCell",
    "AXRow",
    "button",
    "link",
    "tab",
    "menuitem",
    "cell",
    "row",
    "checkbox",
    "radio",
}
_WORD = re.compile(r"\w+")
_STOP = {"a", "an", "the", "to", "of", "in", "on", "for", "and", "or", "my", "this", "that", "it", "is", "be"}


def candidates(table) -> list[tuple[int, dict]]:
    """Pressable, enabled, named elements of `table`, in table order (the
    open menu or dialog comes first), at most MAX_CANDIDATES."""
    out = []
    for n, el in table.elements.items():
        if el.get("role") in PRESSABLE and el.get("enabled") is not False and element_name(el):
            out.append((n, el))
            if len(out) == MAX_CANDIDATES:
                break
    return out


def words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def guess(task: str, cands: list[tuple[int, dict]]) -> int | None:
    """The one candidate whose name shares the most words with the request,
    or None when none shares a word or two share as many."""
    said = words(task)
    scored = sorted(((len(said & words(element_name(el))), n) for n, el in cands), reverse=True)
    if not scored or scored[0][0] == 0 or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return scored[0][1]
