"""CPU-only prompt adapter for the Flash 1214 HTTP lane."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import HTTPException

from rapid_mlx.utils.deepseek_v41_1214 import (
    THINK,
    Control,
    render_messages,
    tokenize_prompt,
)

if TYPE_CHECKING:
    from rapid_mlx.speculative.dflash.server import PreparedPrompt

MAX_INPUT_TOKENS = 8192


def _prompt_tools(request, messages: list[dict]) -> list[dict]:
    tools = [tool.model_dump() for tool in request.tools or []]
    choice = request.tool_choice
    if choice == "none":
        # Keep the original declarations on the request so response parsing
        # can suppress any unsolicited DSML without leaking it into content.
        return []
    if any(tool["type"] != "function" for tool in tools):
        raise HTTPException(
            status_code=400, detail="Flash 1214 supports function tools only"
        )
    if choice in (None, "auto"):
        return tools

    from rapid_mlx.service.helpers import (
        _append_tool_use_suffix,
        _TOOL_USE_REQUIRED_SUFFIX,
        _tool_use_required_named_suffix,
    )

    if choice == "required":
        suffix = _TOOL_USE_REQUIRED_SUFFIX
    elif isinstance(choice, dict) and choice.get("type") == "function":
        function = choice.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        tools = [tool for tool in tools if tool["function"]["name"] == name]
        if not isinstance(name, str) or not tools:
            raise HTTPException(
                status_code=400,
                detail="Named tool_choice must match a declared function",
            )
        suffix = _tool_use_required_named_suffix(name)
    else:
        raise HTTPException(status_code=400, detail="Invalid tool_choice")

    for message in messages:
        if message["role"] == "system":
            message["content"] = _append_tool_use_suffix(message["content"], suffix)
            break
    else:
        messages.insert(0, {"role": "system", "content": suffix.strip()})
    return tools


def render_prompt(
    processor, _model, request, *, enable_thinking=True
) -> PreparedPrompt:
    from rapid_mlx.speculative.dflash.server import PreparedPrompt

    messages = [
        {**message.model_dump(), "reasoning_content": message.reasoning_content}
        for message in request.messages
    ]
    tools = _prompt_tools(request, messages)
    try:
        pieces = render_messages(messages, tools=tools, enable_thinking=enable_thinking)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (KeyError, TypeError, AttributeError) as exc:
        raise HTTPException(
            status_code=400, detail="Invalid assistant tool call history"
        ) from exc
    ids = tokenize_prompt(pieces, processor)
    if len(ids) > MAX_INPUT_TOKENS:
        raise HTTPException(
            status_code=400,
            detail=f"DeepSeek V4.1 Flash 1214 supports at most {MAX_INPUT_TOKENS} input tokens",
        )
    return PreparedPrompt(ids, prompt_thinking_active=pieces[-1] == Control(THINK))


def app_options(
    reasoning_parser_name: str | None, tool_call_parser: str | None
) -> dict:
    return {
        "default_enable_thinking": bool(reasoning_parser_name),
        "render_prompt_fn": render_prompt,
        "tool_call_parser": tool_call_parser,
        "full_tool_choice": True,
    }
