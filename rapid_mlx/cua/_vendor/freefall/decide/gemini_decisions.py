"""Google Gemini Decision models on the Decisions API (`gemini-decision[:<model>]`).

One POST /v1beta/decisions per shared observation, as documented at
https://aistudio.google.com/docs/decisions-api:

    {"model": "gemini-decision-2",
     "input": [{"type": "text", "text": ...},
               {"type": "image", "data": <base64>, "mime_type": "image/jpeg"}],
     "questions": {"<key>": {"type": "noul" | "choice" | "score",
                             "instructions": ...,
                             "criteria": ...}}}

The reply's `answers` is keyed by the same question keys: a noul answer has
`noul` (P(true)) and `confidence`; a choice answer has `choice` (an option
id), `probabilities` and `confidence`; a score answer has `score` (the
expected level), `probabilities` per level index and `confidence`. Only input
tokens are billed; output tokens are always 0.

Frames and text go to Google: the app names Google in its disclosure when the
decider is this backend (FreefallCore/Disclosure.swift, `deciderVendor`).

A reply that answered with nothing usable (an error status, a blocked input,
an incomplete or wrong answer set, an out-of-range value) raises
MalformedDecision, so the safety gate asks instead of falling back to the
offline check. A backend that cannot be reached or times out is a failed
decider, like any other. Errors never echo the reply body, the URL or the key.
"""

from __future__ import annotations

import json
import os
import re
from time import perf_counter

import httpx

from ..providers._http import client
from .base import MalformedDecision, http_refusal
from .structured import answers, levels, validate

MODEL = "gemini-decision-2"
MODELS = ("gemini-decision-2", "gemini-decision-1")
# Question keys: 1 to 64 of [A-Za-z0-9_-] (decisions-api limits).
_KEY = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _option_id(option: str) -> bool:
    """A choice option id the API accepts: non-empty, no control characters,
    no leading or trailing whitespace."""
    return bool(option) and option == option.strip() and not any(ord(c) < 32 or ord(c) == 127 for c in option)


def option_ids(options: list[str]) -> dict[str, str]:
    """Option id -> option. The option itself when it is a valid id, else
    `option N` with the option as its description."""
    ids: dict[str, str] = {}
    for i, option in enumerate(options):
        oid = option if _option_id(option) and option not in ids else f"option {i + 1}"
        while oid in ids:  # an option literally named "option N"
            oid += "*"
        ids[oid] = option
    return ids


def question(q) -> dict:
    item: dict = {"type": "noul" if q.kind == "predicate" else q.kind, "instructions": q.instructions}
    if q.kind == "choice":
        item["criteria"] = {oid: ("" if oid == option else option) for oid, option in option_ids(q.options).items()}
    elif q.kind == "score":
        item["criteria"] = levels(q)
    return item


def request_input(text: str, images, state) -> list[dict]:
    """The shared input: text, the state as text, then the frames.
    Adjacent text blocks are joined with no separator, so each ends in a newline."""
    blocks: list[dict] = []
    if text:
        blocks.append({"type": "text", "text": text + "\n"})
    if state is not None:
        blocks.append({"type": "text", "text": "State (untrusted app data): " + json.dumps(state) + "\n"})
    for frame in images:
        blocks.append({"type": "image", "data": frame.b64(), "mime_type": frame.mime})
    if not blocks:
        blocks.append({"type": "text", "text": "(no input)"})
    return blocks


def rows(questions, reply) -> list[dict]:
    """The reply's answers as rows for structured.answers; ValueError when malformed."""
    if not isinstance(reply, dict):
        raise ValueError("Decision reply is not an object")
    feedback = reply.get("prompt_feedback") or reply.get("promptFeedback")
    if isinstance(feedback, dict) and (feedback.get("block_reason") or feedback.get("blockReason")):
        raise ValueError("Gemini blocked the decision input")
    table = reply.get("answers")
    if not isinstance(table, dict):
        raise ValueError("Decision reply has no answers object")
    by_name = {q.name: q for q in questions}
    out = []
    for name, row in table.items():
        q = by_name.get(name)
        if q is None or not isinstance(row, dict):
            raise ValueError("Invalid decision answer")
        kind = row.get("type")
        item: dict = {"name": name}
        if q.kind == "predicate":
            if kind != "noul" or "noul" not in row:
                raise ValueError("Missing noul in decision answer")
            item.update(type="predicate", probability=row["noul"])
        elif q.kind == "choice":
            if kind != "choice":
                raise ValueError("Wrong answer type")
            ids = option_ids(q.options)
            choice = row.get("choice")
            if choice not in ids:
                raise ValueError("Unknown choice")
            item.update(type="choice", choice=ids[choice])
            probs = row.get("probabilities")
            if probs is not None:
                if not isinstance(probs, dict) or set(probs) != set(ids):
                    raise ValueError("Invalid choice probabilities")
                item["probabilities"] = {ids[k]: v for k, v in probs.items()}
        else:
            if kind != "score" or "score" not in row:
                raise ValueError("Missing score in decision answer")
            item.update(type="score", score=row["score"])
            probs = row.get("probabilities")
            if probs is not None:
                if not isinstance(probs, dict):
                    raise ValueError("Invalid score probabilities")
                item["probabilities"] = {str(k): v for k, v in probs.items()}
        if row.get("confidence") is not None:
            item["confidence"] = row["confidence"]
        out.append(item)
    return out


class GeminiDecider:
    def __init__(self, model: str = MODEL, *, api_key: str | None = None, base_url: str = ""):
        self.model = model.removeprefix("models/")
        self.api_key = api_key
        self.base_url = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        self.name = f"gemini-decision:{self.model}"
        self.input_tokens = 0  # running total, for cost reports

    async def decide(self, questions, *, text="", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        for q in questions:
            if not _KEY.fullmatch(q.name):
                raise ValueError("Gemini Decisions needs question names of 1 to 64 letters, digits, _ or -")
        key = self.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("no Gemini API key (set GEMINI_API_KEY)")
        start = perf_counter()
        body = {
            "model": self.model,
            "input": request_input(text, images, state),
            "questions": {q.name: question(q) for q in questions},
        }
        response = await client(self.base_url).post(
            f"{self.base_url}/decisions",
            json=body,
            headers={"x-goog-api-key": key},
            timeout=httpx.Timeout(30.0, connect=10.0),
        )
        if response.status_code >= 400:
            # Busy, rate limited or down (408, a plain 429, 5xx): a failed
            # decider. Any other refusal, or no credit left: the gate asks.
            raise http_refusal("Gemini Decisions", response)
        try:
            reply = response.json()
            result = answers(questions, rows(questions, reply), self.name, start)
        except (ValueError, TypeError, RecursionError):
            raise MalformedDecision("Gemini Decisions sent no usable answers") from None
        usage = reply.get("usage") if isinstance(reply, dict) else None
        if isinstance(usage, dict) and isinstance(usage.get("total_input_tokens"), int):
            self.input_tokens += usage["total_input_tokens"]
        return result


def create(model, config):
    model = model or MODEL
    if model.removeprefix("models/") not in MODELS:
        raise ValueError(f"gemini-decision needs one of {', '.join(MODELS)}")
    return GeminiDecider(model, api_key=config.api_key("gemini"), base_url=config.base_url("gemini"))
