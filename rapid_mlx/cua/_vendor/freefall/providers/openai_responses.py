"""Stream text commands from the OpenAI Responses SSE endpoint."""

import base64
import json
import os
from dataclasses import asdict

import httpx

from .planner_tools import commands, has_planner_tools
from . import _http
from ._http import _safe_error_text
from .base import Frame, Message, ProviderError, StreamTiming, parse_retry_after, prompt_cache_key


def image_part(frame: Frame):
    data = base64.b64encode(frame.jpeg).decode("ascii")
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + data}


def inputs(messages, images):
    items = [{"role": m.role, "content": m.content} for m in messages]
    if images:
        if not items or items[-1]["role"] != "user":
            items.append({"role": "user", "content": ""})
        text = items[-1]["content"]
        parts = [{"type": "input_text", "text": text}] if text else []
        items[-1]["content"] = parts + [image_part(f) for f in images]
    return items


class OpenAIResponses:
    planner_tools = True
    supports_images = True
    supports_audio_in = False

    def __init__(
        self,
        model="gpt-6-luna",
        *,
        api_key=None,
        base_url="https://api.openai.com/v1",
        cache_key=None,
    ):
        self.model = model
        self.name = f"openai:{model}"
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.prompt_cache_key = prompt_cache_key(cache_key)

    def set_cache_key(self, seed: str | None) -> None:
        self.prompt_cache_key = prompt_cache_key(seed)

    async def stream(self, messages: list[Message], *, images=(), tools=(), max_tokens=800):
        self.timing = StreamTiming()
        body = {
            "model": self.model,
            "input": inputs(messages, images),
            "stream": True,
            "store": False,
            "max_output_tokens": max_tokens,
            "prompt_cache_key": self.prompt_cache_key,
        }
        planner = has_planner_tools(tools)
        if tools:
            body["tools"] = [{"type": "function", **asdict(t)} for t in tools]
        if planner:
            for tool in body["tools"]:
                tool["strict"] = False
            body.update(tool_choice="required", parallel_tool_calls=False)
        key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ProviderError("no OpenAI API key (set OPENAI_API_KEY)")
        # The pooled client of this base URL: the connection of the last turn
        # (or the session's warm-up) is reused instead of a new TLS setup.
        c = _http.client(self.base_url)
        request = c.build_request(
            "POST", f"{self.base_url}/responses", headers={"Authorization": f"Bearer {key}"}, json=body
        )
        try:
            response = await c.send(request, stream=True)
        except httpx.HTTPError as exc:
            # Only the exception type: its text carries the endpoint URL.
            raise ProviderError(f"OpenAI Responses: {type(exc).__name__}") from None
        handed_off = False
        try:
            self.timing.mark_headers()
            host = httpx.URL(self.base_url).host
            if not response.is_success:
                # The body says why (invalid_api_key, model_not_found,
                # rate_limit_exceeded); keys are scrubbed from it.
                reason = _safe_error_text(await response.aread(), limit=200)
                raise ProviderError(
                    f"HTTP {response.status_code} from {host}" + (f": {reason}" if reason else ""),
                    status=response.status_code,
                    retry_after=parse_retry_after(response.headers.get("retry-after")),
                )
            saw_event = False
            message = None  # which output message the last text was in
            line_open = False  # that text did not end its line
            lines = response.aiter_lines()
            async for line in lines:
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    if planner:
                        raise ProviderError("Missing completed tool response")
                    self.timing.mark_done()
                    handed_off = True
                    _http.finish_later(response, lines)  # the connection goes back to the pool
                    return
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    raise ProviderError(f"{host} sent a reply that is not valid JSON") from None
                saw_event = True
                kind = event.get("type") if isinstance(event, dict) else None
                if not isinstance(kind, str):
                    raise ProviderError(f"{host} sent a stream event with no type")
                if planner and kind == "response.function_call_arguments.delta":
                    self.timing.mark_token()
                elif kind == "response.output_text.delta" and not planner:
                    delta = event.get("delta")
                    if not isinstance(delta, str):
                        raise ProviderError(f"{host} sent a text delta that is not text")
                    # A reply can hold several messages (commentary, then the
                    # commands). They are separate texts: without a line break
                    # the first command joins the sentence before it and is lost.
                    # output_index first: some compatible servers change item_id
                    # within one message. Unknown is never a new message.
                    index = event.get("output_index")
                    part = event.get("item_id") if index is None else index
                    if line_open and None not in (part, message) and part != message:
                        delta = "\n" + delta
                    message = part
                    if delta:
                        line_open = not delta.endswith("\n")
                    self.timing.mark_token()
                    yield delta
                elif kind == "response.completed":
                    done = event.get("response")
                    if not isinstance(done, dict):
                        raise ProviderError(f"{host} sent a completed event with no response object")
                    self.timing.mark_done()
                    usage = done.get("usage")
                    usage = usage if isinstance(usage, dict) else {}
                    self.timing.input_tokens = usage.get("input_tokens")
                    self.timing.output_tokens = usage.get("output_tokens")
                    details = usage.get("input_tokens_details")
                    cached = details.get("cached_tokens") if isinstance(details, dict) else None
                    if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
                        self.timing.cached_tokens = cached
                    handed_off = True
                    _http.finish_later(response, lines)  # the connection goes back to the pool
                    if planner:
                        calls = [
                            (item.get("name"), item.get("arguments"))
                            for item in done.get("output", [])
                            if item.get("type") == "function_call"
                        ]
                        yield commands(calls, done.get("status", "completed") == "completed")
                    return
                elif kind in (
                    "error",
                    "response.failed",
                    "response.incomplete",
                    "response.refusal.done",
                ):
                    raise ProviderError(f"OpenAI Responses: {kind}" + _event_reason(event))
            if not saw_event:
                kind = response.headers.get("content-type", "").split(";")[0] or "no content type"
                raise ProviderError(f"{host} sent no stream events (reply type {kind})")
            raise ProviderError("Responses stream ended prematurely")
        except httpx.HTTPError as exc:
            raise ProviderError(f"OpenAI Responses: {type(exc).__name__}") from None
        finally:
            if not handed_off:
                await response.aclose()


def _event_reason(event: dict) -> str:
    """Return a scrubbed reason for a failed stream, or an empty string."""
    err = event.get("error")
    if not isinstance(err, dict):
        response = event.get("response")
        err = response.get("error") or response.get("incomplete_details") if isinstance(response, dict) else None
    if not isinstance(err, dict) and event.get("type") == "error":
        # Responses puts these fields on the event itself. Never echo the whole event.
        message = event.get("message")
        code = event.get("code")
        if isinstance(message, str) and message.strip():
            err = {"message": message, "code": code}
        elif isinstance(code, str) and code.strip():
            err = {"message": code}
    if not isinstance(err, dict):
        return ""
    text = _safe_error_text(json.dumps({"error": err}).encode(), limit=200)
    return f": {text}" if text else ""


def create(model, config):
    return OpenAIResponses(
        model,
        api_key=config.api_key("openai"),
        base_url=config.base_url("openai") or "https://api.openai.com/v1",
    )
