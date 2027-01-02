"""One complete native function call becomes one reply to the line parser."""

import json

from .base import ProviderError, ToolSpec

MAX_STEPS = 8
TOOLS = (
    ToolSpec(
        "act_batch",
        "Run ordered Freefall command lines on this view. Stop before a new window or dialog. Use finish separately.",
        {
            "type": "object",
            "properties": {
                "steps": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_STEPS},
                "rationale": {"type": "string"},
            },
            "required": ["steps"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        "finish",
        "Submit the answer for the usual completion checks.",
        {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    ),
)
INSTRUCTION = (
    "\nOutput format for this turn: call exactly one tool. Put each command line in its own act_batch "
    "step. Replace done with a separate finish call. Never include commands in free text."
)


def has_planner_tools(tools) -> bool:
    """Only the complete planner contract changes how streamed text is handled."""
    return bool(tools) and tuple(tools) == TOOLS


def enabled(provider, mode: str, escalated: bool) -> bool:
    if mode == "off":
        return False
    if not getattr(provider, "planner_tools", False):
        if mode == "on":
            raise ProviderError("This planner does not support native batch tools")
        return False
    model = getattr(provider, "model", "").lower()
    return (
        mode == "on"
        or escalated
        or getattr(provider, "reasoning_required", False)
        or any(tag in model for tag in ("reasoning", "thinking", "opus"))
    )


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError
    return result


class Batch(str):
    """Only decoded function arguments may enter a native planner turn."""


class Finish(Batch):
    """Distinguish a finish call from an embedded done line."""


def commands(calls: list[tuple], complete: bool) -> str:
    """Never release a partial call or a prefix of a multi-call response."""
    invalid = ProviderError("Expected one complete, valid planner tool call")
    if not complete or len(calls) != 1:
        raise invalid
    name, args = calls[0]
    if isinstance(args, str):
        try:
            args = json.loads(args, object_pairs_hook=_unique)
        except (ValueError, RecursionError):
            raise invalid from None
    if not isinstance(args, dict):
        raise invalid
    if name == "finish" and set(args) == {"answer"}:
        answer = args["answer"]
        if isinstance(answer, str) and answer.strip():
            return Finish("done " + json.dumps(answer, ensure_ascii=False) + "\n")
    if name == "act_batch" and not args.keys() - {"steps", "rationale"}:
        steps = args.get("steps")
        if (
            isinstance(steps, list)
            and 1 <= len(steps) <= MAX_STEPS
            and isinstance(args.get("rationale", ""), str)
            and all(isinstance(s, str) and s.strip() and s.splitlines() == [s] for s in steps)
        ):
            return Batch("\n".join(steps) + "\n")
    raise invalid
