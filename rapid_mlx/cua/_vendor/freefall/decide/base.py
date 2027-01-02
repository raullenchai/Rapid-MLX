"""Decider contract: bounded, typed judgments answered by a fast backend.

Backends: OpenAI Decisions API (`openai:<model>`), Google's Gemini Decisions
API (`gemini-decision[:<model>]`), structured output on any
provider (`structured:<provider spec>`), TypeSafe Jev (`jev:...`), Nemotron
Decision on your own server (`nemotron[:<model>]`), and the
offline `local` heuristic decider in `decide/local.py`.

Adapter convention: each backend module exposes
`create(spec_rest: str, config) -> Decider`, where `spec_rest` is the decider
string after the first colon (for "structured:openrouter:x/y" it is
"openrouter:x/y").
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal, Protocol, Sequence, runtime_checkable

from ..typed_text import scrub_secrets
from ..types import Frame

__all__ = [
    "Question",
    "Answer",
    "Decider",
    "Frame",
    "addressed_to_agent",
    "target",
    "step_done",
    "lines_that_ran",
    "lines_that_ran_text",
    "risk",
    "needs_replan",
    "MalformedDecision",
    "http_refusal",
]


class MalformedDecision(ValueError):
    """The backend answered, but with nothing usable: an error status, no
    JSON, an empty or incomplete answer set, a wrong type or an out-of-range
    value. Unlike a backend that cannot be reached, this fails closed: the
    safety gate asks instead of falling back to the offline check. The
    message never carries the reply body or the URL. `status` is the HTTP
    status when the backend refused the request (401, 402, 403, ...), so
    the cause can still be named."""

    def __init__(self, *args: object, status: int | None = None) -> None:
        super().__init__(*args)
        self.status = status


# Error codes in a refused reply that mean the account has no credit left
# (OpenAI answers 429 or 403 with code insufficient_quota).
_NO_CREDIT_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached", "billing_not_active"})


def _no_credit(response) -> bool:
    if response.status_code == 402:
        return True
    try:
        error = response.json().get("error")
    except (ValueError, RecursionError, AttributeError):
        return False
    if not isinstance(error, dict):
        return False
    # Strings only: a list or object there must not raise (TypeError would
    # make the gate treat a refusal as an unreachable decider).
    return any(isinstance(v, str) and v in _NO_CREDIT_CODES for v in (error.get("code"), error.get("type")))


def http_refusal(label: str, response) -> Exception:
    """The error for an HTTP reply of 400 or more from a decider backend.

    408, 429 and 5xx are a busy or failed backend: a ProviderError, retried
    and honouring Retry-After, and the gate uses its offline check. Any
    other 4xx is a refusal: MalformedDecision, so the gate asks. So is a
    429 that says the account has no credit left (OpenAI's
    insufficient_quota): waiting does not bring credit back. Neither carries
    the URL or the reply body; a no-credit reply only adds a fixed
    "(no credit left)"."""
    from ..providers.base import ProviderError, parse_retry_after

    code = response.status_code
    no_credit = _no_credit(response)
    text = f"{label} answered HTTP {code}" + (" (no credit left)" if no_credit else "")
    if code == 408 or (code == 429 and not no_credit) or code >= 500:
        return ProviderError(text, status=code, retry_after=parse_retry_after(response.headers.get("retry-after")))
    return MalformedDecision(text, status=code)


@dataclass
class Question:
    name: str
    kind: Literal["predicate", "choice", "score"]
    instructions: str
    options: list[str] | None = None  # for choice
    levels: int | None = None  # for score (2-10)


@dataclass
class Answer:
    name: str
    kind: str
    probability: float | None = None  # predicate
    choice: str | None = None  # choice
    probabilities: dict[str, float] | None = None
    score: float | None = None  # score (0 .. levels-1; may be fractional)
    latency_ms: float = 0.0
    backend: str = ""
    confidence: float | None = None  # choice confidence when the backend reports it (Decisions API)


@runtime_checkable
class Decider(Protocol):
    name: str

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict | None = None,
    ) -> list[Answer]: ...


# The five standard questions. Builders keep wording in one place
# so every backend sees identical instructions.


def addressed_to_agent() -> Question:
    return Question(
        name="addressed_to_agent",
        kind="predicate",
        instructions=(
            "Is this transcript chunk a request or instruction addressed to the computer "
            "assistant (as opposed to background talk, a phone call, or the user talking "
            "to someone else)?"
        ),
    )


def target(options: list[str]) -> Question:
    return Question(
        name="target",
        kind="choice",
        instructions=(
            "The user referred to something on screen (for example 'this' or 'that'). "
            "Which candidate element do they most likely mean?"
        ),
        options=options,
    )


def step_done() -> Question:
    return Question(
        name="step_done",
        kind="predicate",
        instructions=("Looking at the latest screenshot, has the expected effect described in the text happened?"),
    )


# The lines that ran, added to every done check's text (Brain._verify_done,
# _early_done) so each decider judges the claim knowing what was done: a JSON
# list of the run's last confirmed lines with their status, oldest first, as
# the risk check's "Recent:" context already reads them.
LINES_THAT_RAN = "\nLines that ran (oldest first): "
LINES_THAT_RAN_LAST = 12


def lines_that_ran_text(confirmed: Sequence[str]) -> str:
    """The done check's "Lines that ran" part ("" when nothing ran). The done
    line itself is left out: its claim is the text's "Expected effect". A
    typed password, credential, payment value or card number shows as its
    placeholder (typed_text.scrub_secrets): the text goes to the decider,
    which may be an outside service."""
    lines = [c for c in confirmed if not (c == "done" or c.startswith(("done ", "done(")))][-LINES_THAT_RAN_LAST:]
    lines = [scrub_secrets(c) for c in lines]
    return LINES_THAT_RAN + json.dumps(lines, ensure_ascii=False) if lines else ""


def lines_that_ran(text: str) -> list[str]:
    """The lines a done check's text carries (lines_that_ran_text), or []."""
    at = text.find(LINES_THAT_RAN)
    if at < 0:
        return []
    try:
        lines, _ = json.JSONDecoder().raw_decode(text, at + len(LINES_THAT_RAN))
    except ValueError:
        return []
    return [str(x) for x in lines] if isinstance(lines, list) else []


def risk(levels: int = 5) -> Question:
    return Question(
        name="risk",
        kind="score",
        instructions=(
            "Is executing this computer action right now irreversible and high-risk? High "
            "only for: sending a message, email or post (pressing Send, or Return in a "
            "message box), deleting files or data, purchases and payments, entering a "
            "password or other credentials. Everything else is low, even when it changes "
            "something: opening, navigating, scrolling, typing into ordinary fields, "
            "editing a draft, saving, closing or quitting an app, dragging, copying, pasting."
        ),
        levels=levels,
    )


# Act or wait (brain/settle.py): three judgments about the newest frame. Code
# decides from them whether the next step may act; each asks one thing.
def page_loading() -> Question:
    return Question(
        name="page_loading",
        kind="predicate",
        instructions=(
            "Is a page or app in the screenshot still loading? Yes: a spinner, a progress bar, a "
            "blank or half-drawn page, or grey placeholder blocks where content will appear. No: "
            "the page or window is fully drawn, even if it shows an error."
        ),
    )


def sheet_opening() -> Question:
    return Question(
        name="sheet_opening",
        kind="predicate",
        instructions=(
            "Is a dialog, sheet, menu or popover in the screenshot caught partway through opening or "
            "closing? Yes: it is faded, cut off at an edge or drawn mid-slide. No: it is fully drawn, "
            "or none is on screen."
        ),
    )


def agent_acting() -> Question:
    return Question(
        name="agent_acting",
        kind="predicate",
        instructions=(
            "Is an assistant or agent in the screenshot still writing its reply or still working? "
            "Yes: a typing indicator, a stop or cancel button next to a reply in progress, or a "
            "'thinking' or 'working' label. No: its reply is finished, or no assistant is on screen."
        ),
    )


def needs_replan() -> Question:
    return Question(
        name="needs_replan",
        kind="predicate",
        instructions=(
            "Given the latest screenshot and the plan in the text, is the plan stale "
            "(the screen changed in a way that makes the remaining steps wrong, e.g. a "
            "dialog, error, login wall or a different app appeared)?"
        ),
    )
