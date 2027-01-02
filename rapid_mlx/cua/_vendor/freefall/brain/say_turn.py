"""A planner turn that only says something (Brain._asked).

A say-only turn ends the run "asked": the user answers with a new request.
That is right for a question ("Which tab did you close?"), for the answer to
a question task, and for a say that asks the user to confirm a send, delete,
purchase or payment. It is wrong for a say that only reports progress or the
next step ("I'm in Mail, not Calendar yet; I'll open Calendar"): the task is
left half done. Such a narration gets one more turn
(`narration`), with SAY_ONLY_FEEDBACK; a second say-only turn ends as asked.

A say that asks the user to confirm a send, delete, purchase or payment the
task itself names (`confirm_ask`) becomes the confirm card instead
(Brain._ask_said_confirm): the gate never saw a line to ask about, so
without the card the run would just end. A yes is never held: the next turn
is told the user said yes, and the line that acts still goes through the
gate, which asks again as it always does. A no ends the run as asked.
"""

from __future__ import annotations

import re

from .table_proof import risky_task

QUESTION_MARKS = ("?", "¿", "？")  # any language: the question mark is the sign (server.dispatch.must_say)

# A say that asks the user to confirm an act ("Please confirm that you want
# me to delete old-notes.txt.", "Do you want me to send it now"), with or
# without a question mark.
CONFIRM_ASK = re.compile(
    r"\b(?:please\s+confirm|can\s+you\s+confirm|could\s+you\s+confirm|confirm\s+(?:that|before|you|if|whether)"
    r"|do\s+you\s+want\s+me\s+to|would\s+you\s+like\s+me\s+to|should\s+i|shall\s+i|are\s+you\s+sure"
    r"|(?:is\s+it\s+)?ok(?:ay)?\s+(?:if\s+i|to)|may\s+i)\b",
    re.IGNORECASE,
)

# A say that asks the user for something with no question mark: "Please
# tell me the code", "Please bring Notes to the front", "Let me know
# which one". A say-only line with please in it is put to the user.
USER_ASK = re.compile(
    r"\b(?:please"
    r"|let\s+me\s+know|tell\s+me|could\s+you|can\s+you|would\s+you|i\s+need\s+you\s+to"
    r"|s'il\s+(?:te|vous)\s+pla[iî]t|por\s+favor|bitte)\b",
    re.IGNORECASE,
)

# A say that stops or needs the user: a safety stop, a refusal, a gate
# denial repeated, or a request for something only the user has ("I can't
# do that without your confirmation.", "I won't enter card details.", "I
# need your password to continue."). Never a narration.
REFUSAL = re.compile(
    r"\b(?:can['’]?t|cannot|can\s+not|won['’]?t|unable|not\s+able|not\s+allowed"
    r"|blocked|denied|refus\w*|need\s+your|your\s+password|your\s+code|your\s+permission)\b",
    re.IGNORECASE,
)

# A polite question written without a question mark, in German, French or
# Spanish ("Möchten Sie fortfahren", "Voulez-vous continuer", "Desea
# continuar").
POLITE_ASK = re.compile(
    r"\b(?:m[öo]chten\s+sie|w[üu]rden\s+sie|k[öo]nnen\s+sie|soll\s+ich"
    r"|voulez-vous|souhaitez-vous|pourriez-vous|voudriez-vous|puis-je|dois-je"
    r"|desea|quiere\s+que|podr[íi]a\s+usted|le\s+gustar[íi]a)\b",
    re.IGNORECASE,
)

SAY_ONLY_FEEDBACK = (
    "You only said {said!r} and wrote no command, and a reply with only say lines ends the task. "
    "The task is not done: write the next command now. Use say alone only to ask the user a question "
    "you cannot answer from the screen."
)


def is_question(text: str) -> bool:
    return any(q in text for q in QUESTION_MARKS)


def asks_to_confirm(text: str, task: str) -> bool:
    """A say that asks the user to confirm, in a task that sends, deletes,
    pays or signs in (table_proof.risky_task): the gate's confirm card is
    its place, never a narration retry."""
    return bool(CONFIRM_ASK.search(text)) and risky_task(task)


def narration(said: list[str], task: str, question_task: bool) -> bool:
    """This turn's say lines only report progress or a plan: none asks a
    question, asks to confirm, asks the user for something (in any task:
    "Should I use Google or Bing" and "Please tell me the code" ask without
    a mark), refuses or needs the user, or asks politely without a mark,
    and the task is not itself a question (whose answer a say can be)."""
    if question_task or not said:
        return False
    asks = (CONFIRM_ASK, USER_ASK, REFUSAL, POLITE_ASK)
    return not any(is_question(s) or any(r.search(s) for r in asks) for s in said)


# The acts a confirm card may stand for, by the words that name them in a
# task or a say.
ACT_KINDS = {
    "delete": re.compile(r"\b(?:delete\w*|remov\w*|trash\w*|eras\w*|bin)\b", re.I),
    "send": re.compile(r"\b(?:send\w*|sent|reply\w*|replies|forward\w*|post|submit\w*)\b", re.I),
    "purchase": re.compile(r"\b(?:buy\w*|purchas\w*|order\w*|check ?out|subscri\w*)\b", re.I),
    "payment": re.compile(r"\b(?:pay|pays|paying|payment\w*|charge\w*)\b", re.I),
}
# The confirm card's reason for a said ask (server.dispatch shows the said
# text itself as the card's line).
SAID_CONFIRM = "the model asks: "


def act_kinds(text: str) -> frozenset[str]:
    return frozenset(k for k, rx in ACT_KINDS.items() if rx.search(text or ""))


def confirm_ask(said: list[str], task: str) -> str | None:
    """The say line of this turn that asks the user to confirm an act the
    task itself names (delete, send, buy, pay), or None."""
    task_kinds = act_kinds(task)
    for line in reversed(said):
        if CONFIRM_ASK.search(line) and act_kinds(line) & task_kinds:
            return line
    return None
