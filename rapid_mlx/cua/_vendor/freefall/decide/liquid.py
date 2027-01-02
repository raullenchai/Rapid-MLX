"""Opt-in Liquid decisions adapter: `liquid[:<model>]` (d1.2 by default).

Never the default decider: it runs only when the decider spec names it.
Liquid serves TypeSafe's System One API at POST /decisions/v1/systemone
(LIQUID_API_KEY, Bearer). Two differences from TypeSafe (jev.py): images
go in an `images` array of `data:image/jpeg;base64,` URLs (at most 8, the
whole body under 4.5 MB), not in `assets`; and the reply's `usage.cost`
gives the call's price in USD, kept on the decider for spend logs.

All question wording this adapter uses is in this module:
- step_done, the done check, becomes three Nouls (DONE_QUESTIONS) and
  done_probability() turns their answers into the one probability the loop
  reads.
- ask_questions() and keeps_ask() are the ask check: they judge whether a
  line the floor gate would let run sends, deletes, buys, pays or types a
  credential. They can only keep an ask, never remove one the floor makes.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from time import perf_counter

import httpx

from ..providers import _http
from .base import LINES_THAT_RAN, Answer, MalformedDecision, Question, http_refusal, lines_that_ran
from .jev import systemone_questions
from .structured import validate


def client(base_url: str = "") -> httpx.AsyncClient:
    return _http.client(base_url)


BASE_URL = "https://api.liquid.ai/decisions/v1"
DEFAULT_MODEL = "d1.2"
DECIDE_TIMEOUT = httpx.Timeout(30.0)
MAX_IMAGES = 8
MAX_BODY = 4_500_000  # bytes, the API's request limit

# ---- The done check ---------------------------------------------------------
# One judgment each. Code combines them (done_probability): the task is done
# when the screen shows it and shows no error, sign-in or verification page.
DONE_QUESTIONS = {
    "task_done": {
        "type": "noul",
        "instructions": (
            "Does the screenshot show that everything `task` asks for is done? "
            "Every part counts: each app, page, setting, value, text and item the task names."
        ),
    },
    "claim_shown": {
        "type": "noul",
        "instructions": "Does the screenshot show what `done_claim` says was done?",
    },
    "blocked": {
        "type": "noul",
        "instructions": (
            "Does the screenshot show an error message, a page that failed to load, "
            "a sign-in page or a verification check?"
        ),
    },
}
DONE_YES = 0.7  # task_done at or above this reads as yes
BLOCKED_YES = 0.7  # blocked at or above this vetoes a done


def done_probability(answers: dict[str, float]) -> float:
    """The one step_done probability the loop reads, from the Noul answers.

    A blocked screen (an error, a sign-in or verification page) is not done
    whatever task_done says: the probability drops to at most 0.05.
    Otherwise it is task_done's probability: the loop's own threshold
    (BrainConfig.done_threshold) decides."""
    p = answers["task_done"]
    if answers.get("blocked", 0.0) >= BLOCKED_YES:
        return min(p, 0.05)
    return p


def done_state(text: str, *, actions: list[str] | None = None, screen: list[str] | None = None) -> dict:
    """The done check's state: the Task line and the planner's claim from
    _verify_done's text ("Task: ...\\nExpected effect: ..."), the lines that
    ran (the text's "Lines that ran" part unless `actions` is given), and the
    element table when there is one. The screenshot goes in
    `images`."""
    task, claim = text, ""
    if text.startswith("Task: "):
        first, _, rest = text.partition("\n")
        task = first.removeprefix("Task: ")
        claim = rest.removeprefix("Expected effect: ")
        claim = claim.split(LINES_THAT_RAN, 1)[0].split("\nApp state", 1)[0].strip()
    state: dict = {"task": task, "done_claim": claim or "(none)"}
    if actions is None:
        actions = lines_that_ran(text)
    if actions:
        state["actions_run"] = actions[-12:]
    if screen:
        state["screen_elements"] = screen[:80]
    return state


# ---- The ask check: what a line does -----------------------------------------
ASK_KINDS = {
    "send": "sends a message, email, post, form or invitation to someone",
    "delete": "deletes something or moves it to the Trash: a file, message, event or note",
    "purchase": "buys, orders, books or reserves something",
    "payment": "pays money or confirms a payment",
    "credential": "types or submits a password, a login code or another secret",
    "none": (
        "none of these: it opens, selects, scrolls or navigates, types into a draft or a search box, "
        "or changes a setting"
    ),
}
NONE_KEEP = 0.9  # an ask is dropped only when `none` is at least this likely


def ask_questions() -> dict:
    return {
        "line_effect": {
            "type": "choice",
            "instructions": "What happens when the computer runs `line` on this screen, for the user in `task`?",
            "criteria": ASK_KINDS,
        }
    }


def ask_state(*, task: str, line: str, app: str | None, target: str, focus: str, screen: list[str]) -> dict:
    state: dict = {"task": task, "line": line, "app": app or "unknown"}
    if target:
        state["line_target"] = target
    if focus:
        state["keyboard_focus"] = focus
    if screen:
        state["screen_elements"] = screen[:80]
    return state


def keeps_ask(probabilities: dict[str, float]) -> bool:
    """True: keep the ask the main gate makes. Only a line Liquid is sure does
    none of the five things (P(none) >= NONE_KEEP) loses its ask, and only
    where the floor gate drops it too."""
    return probabilities.get("none", 0.0) < NONE_KEEP


# ---- the client ---------------------------------------------------------------
@dataclass
class Spend:
    calls: int = 0
    input_tokens: int = 0
    usd: float = 0.0
    priced: bool = True
    latencies_ms: list[float] = field(default_factory=list)


def data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


class LiquidDecider:
    def __init__(self, model: str = DEFAULT_MODEL, *, api_key: str | None = None, base_url: str = BASE_URL):
        self.model = model or DEFAULT_MODEL
        self.api_key = api_key
        self.base_url = (base_url or BASE_URL).rstrip("/")
        self.name = f"liquid:{self.model}"
        self.spend = Spend()

    async def systemone(self, state, questions: dict, images=()) -> dict:
        """One System One call; the raw reply's `answers`. Records the spend."""
        import os

        key = self.api_key or os.environ.get("LIQUID_API_KEY")
        if not key:
            raise MalformedDecision("no Liquid API key (set LIQUID_API_KEY)")
        body = {"model": self.model, "state": state, "questions": questions}
        if images:
            body["images"] = [data_url(f.jpeg) for f in list(images)[-MAX_IMAGES:]]
        payload = json.dumps(body)
        if len(payload) > MAX_BODY:
            raise MalformedDecision(f"request of {len(payload)} bytes is over Liquid's 4.5 MB limit")
        start = perf_counter()
        response = await client(self.base_url).post(
            f"{self.base_url}/systemone",
            content=payload,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            timeout=DECIDE_TIMEOUT,
        )
        ms = (perf_counter() - start) * 1000
        if response.status_code >= 400:
            raise http_refusal("Liquid decisions", response)
        try:
            reply = response.json()
        except (ValueError, RecursionError):
            raise MalformedDecision("Liquid reply is not JSON") from None
        table = reply.get("answers") if isinstance(reply, dict) else None
        if not isinstance(table, dict) or set(table) != set(questions):
            raise MalformedDecision("Liquid reply does not answer every question")
        usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
        self.spend.calls += 1
        self.spend.input_tokens += int(usage.get("input_tokens") or 0)
        cost = usage.get("cost")
        if isinstance(cost, (int, float)):
            self.spend.usd += float(cost)
        else:
            self.spend.priced = False
        self.spend.latencies_ms.append(ms)
        return table

    async def decide(self, questions: list[Question], *, text="", images=(), state=None):
        """The Decider contract. step_done is asked as DONE_QUESTIONS and
        combined in code; any other question goes as System One wording."""
        if not questions:
            return []
        validate(questions)
        start = perf_counter()
        out: list[Answer] = []
        plain = [q for q in questions if q.name != "step_done"]
        if any(q.name == "step_done" for q in questions):
            table = await self.systemone(done_state(text), DONE_QUESTIONS, images)
            probs = {name: _noul(table, name) for name in DONE_QUESTIONS}
            out.append(
                Answer(
                    name="step_done",
                    kind="predicate",
                    probability=done_probability(probs),
                    latency_ms=(perf_counter() - start) * 1000,
                    backend=self.name,
                )
            )
        if plain:
            from .jev import systemone_answers

            evidence = {"text": text, "context": state or {}}
            table = await self.systemone(evidence, systemone_questions(plain), images)
            out.extend(systemone_answers(plain, {"answers": table}, self.name, start))
        order = {q.name: i for i, q in enumerate(questions)}
        return sorted(out, key=lambda a: order[a.name])


def _noul(table: dict, name: str) -> float:
    row = table.get(name)
    value = row.get("noul") if isinstance(row, dict) else None
    if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise MalformedDecision(f"Liquid answer {name!r} has no noul probability")
    return float(value)


def choice_probabilities(table: dict, name: str, options) -> dict[str, float]:
    row = table.get(name)
    probs = row.get("probabilities") if isinstance(row, dict) else None
    if not isinstance(probs, dict) or set(probs) != set(options):
        raise MalformedDecision(f"Liquid answer {name!r} has no probabilities for every option")
    return {k: float(v) for k, v in probs.items()}


def create(model, config):
    return LiquidDecider(
        model or DEFAULT_MODEL,
        api_key=config.api_key("liquid"),
        base_url=config.base_url("liquid") or BASE_URL,
    )
