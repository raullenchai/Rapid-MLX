"""One Decisions request per shared observation."""

import os
from time import perf_counter

import httpx

from ..providers._http import client
from ..providers.openai_responses import image_part
from .base import MalformedDecision, http_refusal
from .structured import answers, levels, validate


def question(q):
    item = {"name": q.name, "type": q.kind, "instructions": q.instructions}
    if q.kind == "choice":
        item["choices"] = [{"value": option} for option in q.options]
    elif q.kind == "score":
        item["levels"] = [{"label": str(i), "description": label} for i, label in enumerate(levels(q))]
    return item


class OpenAIDecisions:
    name = "openai:gpt-6-luna"

    def __init__(self, *, api_key=None, base_url="https://api.openai.com/v1"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    async def decide(self, questions, *, text="", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        start = perf_counter()
        parts = [{"type": "input_text", "text": text}] if text else []
        if state is not None:
            parts.append({"type": "input_json", "data": state})
        parts.extend(image_part(frame) for frame in images)
        body = {
            "model": "gpt-6-luna",
            "input": [{"role": "user", "content": parts}],
            "questions": [question(q) for q in questions],
        }
        key = self.api_key or os.environ["OPENAI_API_KEY"]
        # Pooled per base URL: risk, step_done and replan questions reuse one
        # warm TLS connection instead of a fresh handshake per call.
        response = await client(self.base_url).post(
            f"{self.base_url}/decisions",
            json=body,
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(30.0, connect=10.0),
        )
        if response.status_code >= 400:
            raise http_refusal("OpenAI Decisions", response)
        # A 200 with a body that is not an answers object is the backend
        # answering with nothing usable, not the backend being unreachable:
        # MalformedDecision makes the safety gate ask instead of dropping to
        # the offline check on a reply it could not read.
        try:
            reply = response.json()
        except (ValueError, RecursionError):
            raise MalformedDecision("Decisions reply is not JSON") from None
        if not isinstance(reply, dict) or "answers" not in reply:
            raise MalformedDecision("Decisions reply is not an answers object")
        return answers(questions, reply["answers"], self.name, start)


def create(model, config):
    if model and model != "gpt-6-luna":
        raise ValueError("Decisions requires gpt-6-luna")
    return OpenAIDecisions(
        api_key=config.api_key("openai"),
        base_url=config.base_url("openai") or "https://api.openai.com/v1",
    )
