"""Vercel AI Gateway: one key (AI_GATEWAY_API_KEY), models from many labs.

Spec `vercel:<provider/model>`, e.g. `vercel:google/gemini-3.1-flash-lite`.
The gateway speaks OpenAI Chat Completions at https://ai-gateway.vercel.sh/v1,
so frames travel as `image_url` parts. There is no default model yet: the
spec must name one (`freefall models --provider vercel --vision --tools` lists the
models that take images and call tools).

Freefall drives models with command lines (the brain grammar). When the brain passes
tools, they are sent as OpenAI function tools, and a streamed tool call comes
back as one command line (`click 120 340`), so it goes through the same parser
and safety gate as text.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Sequence

from ..commands import quote
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .openai_compatible import OpenAICompatibleProvider, stream_error_text

BASE_URL = "https://ai-gateway.vercel.sh/v1"
KEY_ENV = "AI_GATEWAY_API_KEY"
# Tool arguments that already hold a whole command line.
_LINE_ARGS = ("line", "command")


def _arg(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (int, float)):
        return str(value)
    return quote(str(value))


def tool_call_line(name: str, arguments: str, tools: Sequence[ToolSpec] = ()) -> str:
    """One command line for a function call: the verb, then its arguments in
    the order the tool declares them (numbers bare, text quoted)."""
    name = name.strip()
    try:
        args = json.loads(arguments) if arguments.strip() else {}
    except json.JSONDecodeError:
        args = {}
    if not isinstance(args, dict):
        args = {}
    for key in _LINE_ARGS:
        if isinstance(args.get(key), str) and len(args) == 1:
            return args[key].strip()
    spec = next((t for t in tools if t.name == name), None)
    order = list((spec.parameters.get("properties") or {}) if spec else ())
    order += [k for k in args if k not in order]
    parts = [name] + [_arg(args[k]) for k in order if k in args and args[k] is not None]
    return " ".join(parts)


class VercelProvider(OpenAICompatibleProvider):
    vendor = "vercel"

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError(f"no Vercel AI Gateway key (set {KEY_ENV})")
        return super().headers()

    def request(
        self, messages: list[Message], images: Sequence[Frame], tools: Sequence[ToolSpec], max_tokens: int
    ) -> dict:
        p = self.payload(messages, images, max_tokens)
        if tools:
            p["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters or {"type": "object", "properties": {}},
                    },
                }
                for t in tools
            ]
            p["tool_choice"] = "auto"
        return p

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError("no base URL for vercel")
        self.timing = StreamTiming()
        calls: dict[int, dict[str, str]] = {}  # index -> {"name", "arguments"}
        async for ev in sse_json(
            f"{self.base_url}/chat/completions",
            headers=self.headers(),
            payload=self.request(messages, images, tools, max_tokens),
            timing=self.timing,
            base_url=self.base_url,
            model_spec=self.name,
        ):
            if "error" in ev:
                raise ProviderError(f"vercel error: {stream_error_text(ev['error'])}")
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content")
                if text:
                    self.timing.mark_token()
                    yield text
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(int(tc.get("index", len(calls))), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                if choice.get("finish_reason") == "length":
                    self.timing.truncated = True
            usage = ev.get("usage")
            if usage:
                self.timing.input_tokens = usage.get("prompt_tokens")
                self.timing.output_tokens = usage.get("completion_tokens")
                details = usage.get("prompt_tokens_details")
                cached = details.get("cached_tokens") if isinstance(details, dict) else None
                if cached is None:
                    cached = usage.get("cache_read_input_tokens")
                if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
                    self.timing.cached_tokens = cached
        for _, call in sorted(calls.items()):
            if call["name"]:
                self.timing.mark_token()
                yield "\n" + tool_call_line(call["name"], call["arguments"], tools) + "\n"
        self.timing.mark_done()


def create(model: str, config) -> VercelProvider:
    return VercelProvider(model, config.api_key("vercel"), config.base_url("vercel") or BASE_URL)
