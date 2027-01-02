"""Scripted decider for tests: answers come from a dict, calls are recorded."""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

from ..types import Frame
from .base import Answer, Question


class FakeDecider:
    name = "fake"

    def __init__(self, answers: dict[str, Any] | None = None, delay_s: float = 0.0):
        # name -> probability (predicate) | choice str (choice) | score float (score)
        self.answers = answers or {}
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []

    async def decide(
        self, questions: list[Question], *, text: str = "", images: Sequence[Frame] = (), state: dict | None = None
    ) -> list[Answer]:
        self.calls.append({"questions": [q.name for q in questions], "text": text, "images": len(images)})
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        out = []
        for q in questions:
            v = self.answers.get(q.name)
            if v is None and q.name.startswith("step_done_part_"):
                v = self.answers.get("step_done")  # a part of the task: as the whole, unless set apart
            a = Answer(q.name, q.kind, backend=self.name)
            if q.kind == "predicate":
                a.probability = 0.5 if v is None else float(v)
            elif q.kind == "choice":
                a.choice = v if v is not None else (q.options or [None])[0]
            else:
                a.score = 0.0 if v is None else float(v)
            out.append(a)
        return out


def create(spec_rest: str, config) -> FakeDecider:
    """Offline benchmarks can set FREEFALL_FAKE_ANSWERS (JSON, question
    name -> answer) and FREEFALL_FAKE_DECIDE_MS (simulated latency)."""
    import json
    import os

    answers = json.loads(os.environ.get("FREEFALL_FAKE_ANSWERS") or "{}")
    delay = float(os.environ.get("FREEFALL_FAKE_DECIDE_MS") or 0) / 1000
    return FakeDecider(answers, delay_s=delay)
