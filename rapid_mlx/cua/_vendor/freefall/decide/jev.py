"""Opt-in TypeSafe System One adapter. No network access until decide().

Talks to TypeSafe directly (`jev[:<model>]`, POST /systemone) or to the same
model through OpenRouter's Decisions API (`jev:openrouter:typesafe/jev-1.14`,
POST /decisions), so one OpenRouter key covers planner and decider.
"""

import base64
import json
import os
from time import perf_counter
from uuid import uuid4

import httpx

from ..providers._http import client
from .base import MalformedDecision, http_refusal
from .structured import answers, levels, validate

DECIDE_TIMEOUT = httpx.Timeout(30.0)  # as before, for every phase of the call


def systemone_questions(questions):
    items = {}
    for q in questions:
        item = {"instructions": q.instructions, "type": q.kind}
        if q.kind == "predicate":
            item["type"] = "noul"
        elif q.kind == "choice":
            item["criteria"] = {option: option for option in q.options}
        else:
            item["criteria"] = levels(q)
        items[q.name] = item
    return items


def systemone_answers(questions, reply, backend, start):
    """Answers from a System One reply; MalformedDecision when it is malformed."""
    table = reply.get("answers") if isinstance(reply, dict) else None
    if not isinstance(table, dict):
        raise MalformedDecision("System One reply has no answers object")
    rows = []
    for name, row in table.items():
        if not isinstance(row, dict):
            raise MalformedDecision("Invalid decision answer")
        if row.get("type") == "noul":
            if "noul" not in row:
                raise MalformedDecision("Missing noul in decision answer")
            row = {"type": "predicate", "probability": row["noul"]}
        rows.append(dict(row, name=name))
    return answers(questions, rows, backend, start)


class JevDecider:
    def __init__(self, model="jev-latest", *, api_key=None, base_url="https://api.typesafe.ai/v1", openrouter=False):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        # OpenRouter serves Jev as "typesafe/jev-x.y" on POST /decisions.
        self.openrouter = openrouter
        self.name = f"openrouter:{model}" if openrouter else f"typesafe:{model}"

    async def decide(self, questions, *, text="", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        key = self.api_key or os.environ["OPENROUTER_API_KEY" if self.openrouter else "TYPESAFE_API_KEY"]
        start = perf_counter()
        evidence = {"text": text, "context": state or {}}
        body = {"model": self.model, "state": evidence, "questions": systemone_questions(questions)}
        path = "systemone"
        if self.openrouter:
            # OpenRouter takes inline image parts in a `state` array.
            path = "decisions"
            body["state"] = [json.dumps(evidence)] + [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f.jpeg).decode("ascii")},
                }
                for f in images
            ]
        elif images:
            assets = {
                str(uuid4()): {
                    "type": "image",
                    "format": "jpg",
                    "data_base64": base64.b64encode(f.jpeg).decode("ascii"),
                }
                for f in images
            }
            evidence["frames"] = list(assets)
            body["assets"] = assets
        headers = {"Authorization": f"Bearer {key}"}
        if images and not self.openrouter:
            headers["TypeSafe-Danger-Zone-Images"] = "true"
        # The pooled client of this base URL, so each decision after the
        # first (or after the session's warm-up) skips a new TLS setup.
        response = await client(self.base_url).post(
            f"{self.base_url}/{path}", json=body, headers=headers, timeout=DECIDE_TIMEOUT
        )
        label = "OpenRouter Decisions" if self.openrouter else "System One"
        if response.status_code >= 400:
            raise http_refusal(label, response)
        try:
            reply = response.json()
        except (ValueError, RecursionError):
            raise MalformedDecision("System One reply is not JSON") from None
        return systemone_answers(questions, reply, self.name, start)


def create(model, config):
    if model and model.startswith("openrouter:"):
        # jev:openrouter:typesafe/jev-1.14 -> OpenRouter Decisions API
        return JevDecider(
            model.split(":", 1)[1],
            api_key=config.api_key("openrouter"),
            base_url=config.base_url("openrouter") or "https://openrouter.ai/api/v1",
            openrouter=True,
        )
    return JevDecider(
        model or "jev-latest",
        api_key=config.api_key("typesafe"),
        base_url=config.base_url("typesafe") or "https://api.typesafe.ai/v1",
    )
