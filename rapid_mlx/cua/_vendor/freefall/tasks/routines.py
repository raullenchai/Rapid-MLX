"""Portable steps from an acknowledged task. Never serialize a raw command or AX value."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..commands import MUTATING, Command, command_element, element_dialog, element_name, parse_line, quote
from ..decide.local import readings
from ..elements import ACTIONABLE, ElementTable
from ..redact import redact
from ..safety.gate import SENSITIVE_FIELD, SafetyGate, fast_name_ok

MAX_STEPS = 40

DIALOG_ANSWER = re.compile(
    r"^(ok|okay|yes|no|cancel|continue|allow|accept|confirm|apply|replace|overwrite|retry|ignore|abort|close|done)\W*$",
    re.I,
)


def _blind_dialog(el: dict) -> bool:
    return not str(el.get("role", "")).startswith("AX") and bool(DIALOG_ANSWER.match(element_name(el)))


class RoutineError(ValueError):
    """A routine this build cannot replay, naming the entry and the reason.

    A ValueError, as before, so a caller that already refuses one still does;
    the message says which routine and which part of it.
    """


def _public_line(value: Any, limit: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and bool(value.strip())
        and value.isprintable()
        and redact(value) == value
    )


def _search_field(el: dict) -> bool:
    # Unknown focus, a dialog, or a credential-like alias rules out recording
    # the whole task, including its request. Check again against the live field.
    return SafetyGate.fast_field(el) and (el["role"] == "AXSearchField" or "search" in element_name(el).casefold())


def _word(request: str, index: int | None) -> str:
    words = request.split()
    if type(index) is not int or not 1 <= index <= len(words):
        raise ValueError("invalid routine word")
    word = words[index - 1]
    if len(word) > 40 or not word.isalpha() or not fast_name_ok(word):
        raise ValueError("not a plain search term")
    return word


def _valid_goal(request: str, target: str) -> bool:
    return (
        _public_line(request, 512)
        and _public_line(target, 256)
        and not any(SENSITIVE_FIELD.search(r) for r in readings(request))
    )


@dataclass(frozen=True)
class Step:
    action: str
    role: str = ""
    label: str = ""
    word: int | None = None

    def payload(self) -> dict:
        if self.action == "plan" and not self.role:
            return {"action": "plan"}
        result: dict[str, Any] = dict(action=self.action, role=self.role, label=self.label)
        if self.word is not None:
            result["word"] = self.word
        return result

    @classmethod
    def read(cls, data: dict, request: str, where: str = "routine step") -> Step:
        if data == {"action": "plan"}:
            return cls("plan")
        if not isinstance(data, dict):
            raise RoutineError(f"{where}: expected an object, not {type(data).__name__}")
        action, role, label = data.get("action"), data.get("role"), data.get("label")
        if action not in ("press", "focus", "type", "plan"):
            raise RoutineError(f"{where}: unknown action {action!r}; a step is press, focus, type or plan")
        if not isinstance(role, str) or role not in ACTIONABLE:
            raise RoutineError(f"{where}: role {role!r} is not one a routine can replay")
        if not _public_line(label, 200):
            raise RoutineError(f"{where}: the label must be 1-200 printable characters with nothing secret in it")
        step = cls(action, role, label, data.get("word"))
        if action == "type":
            if not _search_field({"role": role, "title": label}):
                raise RoutineError(f"{where}: {label!r} is not a search field, so a typed word cannot be replayed")
            try:
                _word(request, step.word)
            except ValueError as exc:
                raise RoutineError(f"{where}: {exc}") from None
        elif "word" in data:
            raise RoutineError(f"{where}: only a type step carries a word")
        if data != step.payload():
            extra = sorted(set(data) - set(step.payload()))
            detail = (
                f"unexpected field {', '.join(map(repr, extra))}" if extra else "the step does not say what it does"
            )
            raise RoutineError(f"{where}: {detail}")
        return step

    def resolve(self, table: ElementTable, request: str) -> Command | None:
        """Rebuild an element command for exactly one enabled target in this frame."""
        if self.action == "plan" or table.truncated:
            return None
        matches = [
            (n, el) for n, el in table.elements.items() if el["role"] == self.role and element_name(el) == self.label
        ]
        if len(matches) != 1:
            return None
        n, el = matches[0]
        if el.get("enabled") is False or element_dialog(el) or _blind_dialog(el):
            return None
        line = f"{self.action} #{n}"
        if self.action == "type":
            if not _search_field(el):
                return None
            line += " " + quote(_word(request, self.word))
        cmd = parse_line(line, width=table.width, height=table.height, elements=table)
        return cmd if isinstance(cmd, Command) else None


@dataclass(frozen=True)
class Routine:
    request: str
    target: str
    steps: tuple[Step, ...]

    def payload(self) -> dict:
        return dict(request=self.request, target=self.target, steps=[step.payload() for step in self.steps])

    @classmethod
    def read(cls, data: dict, where: str = "routine") -> Routine:
        if not isinstance(data, dict) or set(data) != {"request", "target", "steps"}:
            raise RoutineError(f"{where}: a plan holds exactly request, target and steps")
        request, target, steps = data["request"], data["target"], data["steps"]
        if not _public_line(request, 512):
            raise RoutineError(f"{where}: the request must be 1-512 printable characters with nothing secret in it")
        if any(SENSITIVE_FIELD.search(r) for r in readings(request)):
            raise RoutineError(f"{where}: the request reads like it holds a secret, so it is never saved")
        if not _public_line(target, 256):
            raise RoutineError(f"{where}: the target must be 1-256 printable characters with nothing secret in it")
        if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
            raise RoutineError(f"{where}: a plan needs 1-{MAX_STEPS} steps")
        return cls(
            request,
            target,
            tuple(Step.read(step, request, where=f"{where} step {k}") for k, step in enumerate(steps, 1)),
        )


@dataclass
class Recording:
    request: str
    target: str
    steps: list[Step] = field(default_factory=list)
    eligible: bool = True

    def acknowledge(self, cmd: Command, hit: dict | None = None) -> None:
        if not self.eligible or cmd.verb not in MUTATING:
            return
        if len(self.steps) >= MAX_STEPS or cmd.verb == "type" or "dictation_id" in cmd.args:
            self.eligible = False  # do not save a partial task or typing into unknown focus
            return
        el = command_element(cmd)
        action = cmd.verb.removeprefix("el_") if el else "plan"
        if hit is not None:
            el = hit
        if cmd.verb == "click" and cmd.args["button"] == "left" and cmd.args["count"] == 1:
            el, action = hit, "press"
        word = None
        if cmd.verb == "el_type":
            # Refer to a word the user supplied. Never copy the model's typed text.
            try:
                if not el or not _search_field(el):
                    self.eligible = False
                    return
                word = self.request.split().index(cmd.args["text"]) + 1
                _word(self.request, word)
            except ValueError:
                self.eligible = False
                return
        if not el or el["role"] not in ACTIONABLE or not element_name(el) or element_dialog(el) or _blind_dialog(el):
            self.steps.append(Step("plan"))  # never reuse bare coordinates or key sequences
        else:
            self.steps.append(Step(action, el["role"], element_name(el), word))

    def candidate(self, status: str) -> Routine | None:
        if status != "done" or not self.eligible or not self.steps or not _valid_goal(self.request, self.target):
            return None
        if not all(_public_line(s.label, 200) for s in self.steps if s.role):
            return None
        return Routine(self.request, self.target, tuple(self.steps))
