"""A reply's or forward's Subject field is not for the message.

mail-004 (a test run, "reply to Bob's kickoff email saying I'll be there,
and send it"): after Reply, the planner wrote focus #27 and type #27 with
the reply's text; #27 was Mail's Subject field holding "Re: Project
kickoff", so the subject became the reply text, it sent, and wrote done.
The read-back read the text back as typed, so nothing caught the field.

Two checks, both only ever tighter:
- a type line whose text would go into the Subject field of a reply or
  forward compose window (its subject starts with Re:, Fwd: and the like),
  in a task that names no subject, is refused before it runs (kept_subject,
  typing_into);
- a done after a send is refused when typed text of this task went into
  such a Subject field (typed_into_subject).
"""

from __future__ import annotations

import re

SUBJECT_TITLE = "Mail.subjectField"
# Reply and forward prefixes Mail and other clients put on a subject.
_PREFIX = re.compile(r"^\s*(?:re|fwd?|aw|wg|tr|sv|vs|rv|antw)\s*:", re.I)
_TASK_SUBJECT = re.compile(r"\bsubject\b|\bbetreff\b|\bobjet\b|\basunto\b|\boggetto\b", re.I)
_TEXT_ROLES = frozenset({"AXTextField", "textfield", "AXTextArea", "textarea"})
# Lines after which the keyboard focus may be somewhere else.
_MOVERS = frozenset({"click", "double", "el_press", "el_focus", "press", "open", "drag"})
_KEEP_FOCUS = ({"cmd", "a"}, {"ctrl", "a"})

REFUSED = (
    "{line} was not run: #{n} is the Subject field of this reply, which already holds its subject, and the "
    "task names no subject to change. Type the message into the message body instead: {how}."
)
DONE_REFUSED = (
    "You wrote done, but text typed in this task went into the Subject field of the reply (#{n}), which the "
    "task did not ask to change, so the message went out with that subject. Do not write done; tell the user "
    "what was sent."
)


def is_subject(el: dict | None) -> bool:
    if not isinstance(el, dict) or el.get("role") not in _TEXT_ROLES:
        return False
    # The client names Mail's Subject field by its AX identifier ("id"); a
    # table read another way may carry it as the title.
    if SUBJECT_TITLE in (el.get("id"), el.get("title"), el.get("label")):
        return True
    name = " ".join(str(el.get("title") or el.get("label") or "").split())
    return name.casefold().rstrip(":") == "subject"


def kept_subject(el: dict | None, task: str) -> bool:
    """`el` is the Subject field of a reply or forward compose window, and
    the task names no subject."""
    if not is_subject(el) or _TASK_SUBJECT.search(task or ""):
        return False
    value = el.get("value")
    return isinstance(value, str) and bool(_PREFIX.match(value))


def _focused_after(lines: list) -> dict | None:
    """The element the last focus-moving line of `lines` put the keyboard
    focus in, when that line named one (focus #N, press #N, type #N); None
    after any other focus-moving line or when none ran."""
    for r in reversed(lines):
        if not getattr(r, "ok", False):
            continue
        if r.verb in ("el_focus", "el_press", "el_type"):
            return r.element
        if r.verb == "press" and set(r.keys) in _KEEP_FOCUS:
            continue  # select all keeps the focus where it was
        if r.verb in _MOVERS:
            return None
    return None


def typing_into(verb: str, element: dict | None, lines: list) -> dict | None:
    """The field a type line goes into, when the brain can tell: its own
    element for type #N, else the element the last focus-moving line of the
    task named."""
    if verb == "el_type":
        return element
    if verb == "type":
        return _focused_after(lines)
    return None


def typed_into_subject(lines: list, task: str) -> dict | None:
    """The Subject field typed text of this task went into, when it was a
    reply's or forward's kept subject (kept_subject); None otherwise."""
    for i, r in enumerate(lines):
        if not getattr(r, "ok", False) or r.verb not in ("type", "el_type") or not str(r.text or "").strip():
            continue
        el = typing_into(r.verb, r.element, lines[:i])
        if kept_subject(el, task):
            return el
    return None
