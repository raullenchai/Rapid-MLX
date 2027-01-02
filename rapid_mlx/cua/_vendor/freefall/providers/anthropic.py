"""Anthropic Messages API (streaming SSE) over httpx."""

from __future__ import annotations

import re
from typing import AsyncIterator, Sequence

from .planner_tools import commands, has_planner_tools
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

API_VERSION = "2023-06-01"

# Claude counts thinking against max_tokens, and Claude 5 models think unless
# told not to (some of them cannot turn it off at all). At the planner's 600
# tokens a turn that thinks longer ends with no command (public #2971). The
# same room thinking Gemini and reasoning OpenRouter turns get, on top of the
# caller's own max_tokens; room a reply does not use costs nothing. Never above
# the Claude 5 output cap, which the server would refuse.
THINKING_HEADROOM = 2048
MAX_OUTPUT_CAP = 128000
MAX_CACHE_BREAKPOINTS = 4
EPHEMERAL_CACHE = {"type": "ephemeral"}
CLAUDE_GENERATION = re.compile(r"claude-(?:[a-z]+-)?(\d+)")  # claude-haiku-5-5, claude-3-5-haiku-20241022


def output_budget(model: str, max_tokens: int) -> int:
    """max_tokens for a reply of `max_tokens` visible tokens. Claude 4 and
    older think only when asked, which Freefall never does, and a model that
    is not Claude (behind a compatible server) may have a lower output cap:
    both get what the caller asked for. A Claude name we cannot read gets the
    room."""
    if "claude" not in model:
        return max_tokens
    m = CLAUDE_GENERATION.search(model)
    if m and int(m.group(1)) < 5:
        return max_tokens
    return max(max_tokens, min(max_tokens + THINKING_HEADROOM, MAX_OUTPUT_CAP))


def _mark_cache_block(blocks: list[dict], breakpoints: int) -> int:
    """Attach an ephemeral cache_control breakpoint to the last non-empty block
    without exceeding Anthropic's MAX_CACHE_BREAKPOINTS limit."""
    if breakpoints >= MAX_CACHE_BREAKPOINTS:
        return breakpoints
    for block in reversed(blocks):
        if block.get("type") == "text" and not block.get("text"):
            continue
        if "cache_control" not in block:
            block["cache_control"] = dict(EPHEMERAL_CACHE)
            return breakpoints + 1
        return breakpoints
    return breakpoints


def build_payload(model: str, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    convo: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue
        convo.append({"role": m.role, "content": [{"type": "text", "text": m.content}]})
    if images:
        if not convo or convo[-1]["role"] != "user":
            convo.append({"role": "user", "content": []})
        blocks = [
            {"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images
        ]
        # Images before the text of the last user turn, as Anthropic recommends.
        convo[-1]["content"] = blocks + convo[-1]["content"]
    breakpoints = 0
    payload: dict = {"model": model, "max_tokens": output_budget(model, max_tokens), "messages": convo, "stream": True}
    if system:
        system_blocks = [{"type": "text", "text": system}]
        breakpoints = _mark_cache_block(system_blocks, breakpoints)
        payload["system"] = system_blocks
    user_indices = [i for i, msg in enumerate(convo) if msg.get("role") == "user"]
    if len(user_indices) >= 2:
        penultimate = convo[user_indices[-2]]["content"]
        breakpoints = _mark_cache_block(penultimate, breakpoints)
    return payload


class AnthropicProvider:
    planner_tools = True
    supports_images = True
    supports_audio_in = False

    def __init__(self, model: str, api_key: str | None, base_url: str):
        self.model = model
        self.name = f"anthropic:{model}"
        self._key = api_key
        self.base_url = base_url
        self.timing = StreamTiming()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self._key:
            raise ProviderError("no Anthropic API key (set ANTHROPIC_API_KEY)")
        self.timing = StreamTiming()
        headers = {"x-api-key": self._key, "anthropic-version": API_VERSION, "content-type": "application/json"}
        payload = build_payload(self.model, messages, images, max_tokens)
        calls = []
        partial = ""
        active = None
        finished = False
        planner = has_planner_tools(tools)
        if tools:
            payload["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools
            ]
        if planner:
            payload["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        async for ev in sse_json(
            f"{self.base_url}/messages",
            headers=headers,
            payload=payload,
            timing=self.timing,
            base_url=self.base_url,
            model_spec=self.name,
            last=lambda ev: ev.get("type") == "message_stop",
        ):
            kind = ev.get("type")
            if planner and kind == "content_block_start":
                block = ev.get("content_block", {})
                if block.get("type") == "tool_use":
                    if active is not None:
                        raise ProviderError("Overlapping planner calls")
                    active = (ev.get("index"), block)
                    partial = ""
            elif planner and kind == "content_block_stop" and active is not None:
                index, block = active
                if ev.get("index") != index:
                    raise ProviderError("Mismatched planner call")
                calls.append((block.get("name"), partial or block.get("input")))
                active = None
            elif kind == "content_block_delta":
                delta = ev.get("delta")
                if not isinstance(delta, dict):
                    raise ProviderError("Anthropic sent an invalid content block delta")
                if planner:
                    if delta.get("type") == "input_json_delta":
                        if active is None or active[0] != ev.get("index"):
                            raise ProviderError("Unexpected planner arguments")
                        partial += delta["partial_json"]
                        self.timing.mark_token()
                    continue
                if delta.get("type") != "text_delta":
                    continue
                text = delta.get("text")
                if not isinstance(text, str):
                    raise ProviderError("Anthropic sent an invalid content block delta")
                if text:
                    self.timing.mark_token()
                    yield text
            elif kind == "message_start":
                usage = ev.get("message", {}).get("usage", {})
                self.timing.input_tokens = usage.get("input_tokens")
                cached = usage.get("cache_read_input_tokens")
                if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
                    self.timing.cached_tokens = cached
                created = usage.get("cache_creation_input_tokens")
                if isinstance(created, int) and not isinstance(created, bool) and created >= 0:
                    self.timing.cache_creation_tokens = created
            elif kind == "message_delta":
                finished = (ev.get("delta") or {}).get("stop_reason") == "tool_use"
                usage = ev.get("usage", {})
                self.timing.output_tokens = usage.get("output_tokens")
                cached = usage.get("cache_read_input_tokens")
                if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
                    self.timing.cached_tokens = cached
                if (ev.get("delta") or {}).get("stop_reason") == "max_tokens":
                    self.timing.truncated = True
            elif kind == "error":
                raise ProviderError(f"Anthropic error: {ev.get('error', {}).get('type', 'unknown')}")
            elif kind == "message_stop":
                self.timing.mark_done()
                if planner:
                    yield commands(calls, finished and active is None and not self.timing.truncated)
                return
        raise ProviderError("Anthropic stream ended before message_stop")


def create(model: str, config) -> AnthropicProvider:
    return AnthropicProvider(model, config.api_key("anthropic"), config.base_url("anthropic"))
