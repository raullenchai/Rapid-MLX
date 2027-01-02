"""OpenAI Realtime backend for the always-on session (gpt-realtime-2.1).

One persistent WebSocket with server VAD (barge-in cancels the reply), audio
in at 24 kHz, screen frames as still `input_image` conversation items, and
function calling. Realtime has no video input, so every frame is a separate
image item that stays in the context: we send changed regions when they are
small and delete old image items so the 128K context does not fill up.
"""

from __future__ import annotations

import asyncio
import base64
import json
import ssl
import time
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urlencode

import certifi
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import ws_proxy
from ..providers.base import ProviderError
from ..types import Frame, ToolSpec
from .base import LiveEvent, Usage
from .echo import PlaybackMatch


def usage_from(u: dict[str, Any]) -> Usage:
    i = u.get("input_token_details") or {}
    o = u.get("output_token_details") or {}
    out = Usage(
        in_text=int(i.get("text_tokens") or 0),
        in_audio=int(i.get("audio_tokens") or 0),
        in_image=int(i.get("image_tokens") or 0),
        out_text=int(o.get("text_tokens") or 0),
        out_audio=int(o.get("audio_tokens") or 0),
    )
    if not i and u.get("input_tokens"):
        out.in_text = int(u["input_tokens"])
    if not o and u.get("output_tokens"):
        out.out_text = int(u["output_tokens"])
    return out


def _item(ev: dict[str, Any]) -> dict[str, Any]:
    """The conversation item a speech or transcript event names, if any."""
    item = ev.get("item_id")
    return {"item_id": item} if isinstance(item, str) and item else {}


def _completed_caption(response: dict, part: tuple[str, int, int] | None, speak: bool) -> str:
    """Use only an unambiguous assistant part from the successful reply."""
    output = response.get("output")
    if response.get("status") != "completed" or not isinstance(output, list):
        return ""
    expected = "output_audio" if speak else "output_text"
    caption = ""
    for i, item in enumerate(output):
        if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
            continue
        content = item.get("content")
        if item.get("status") != "completed" or not isinstance(content, list):
            continue
        for j, entry in enumerate(content):
            if not isinstance(entry, dict) or entry.get("type") != expected:
                continue
            if part is not None and part != (item.get("id"), i, j):
                continue
            text = entry.get("transcript" if speak else "text")
            if caption or not isinstance(text, str) or not text.strip():
                return ""
            caption = text
    return caption


class OpenAIRealtimeBackend:
    max_fps = 0.5  # every image is a separate item billed on each reply
    # For about 2 s after an act, changed frames (mostly small crops) go out
    # faster so the model sees the result; keep_images bounds what stays billed.
    burst_fps = 2.5
    audio_rate = 24_000
    prefers_crops = True
    keep_images = 2
    vendor = "openai"
    function_call_event = "response.output_item.done"

    @property
    def late_user_transcripts(self) -> bool:
        """The final user transcript comes on its own schedule, often after
        the reply's tool calls (LiveAgent holds those calls for it while the
        speech may be an echo). Only when input transcription is on: with
        none, no final transcript would ever end the hold."""
        return bool(self.transcribe)

    def __init__(
        self,
        model: str = "gpt-realtime-2.1",
        *,
        api_key: str | None,
        base_url: str = "https://api.openai.com/v1",
        silence_ms: int = 300,
        speak: bool = False,
        transcribe: str | None = "gpt-4o-mini-transcribe",
    ):
        if not api_key:
            raise ProviderError(f"no {self.vendor} API key")
        self.model = model
        self.name = f"{self.vendor}-realtime:{model}"
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.silence_ms = silence_ms
        self.speak = speak
        self.transcribe = transcribe
        self._ws = None
        self._cm = None
        self._lock = asyncio.Lock()
        self._images: list[str] = []
        self._crops_since_full = 0
        self._seq = 0
        self.frames_sent = 0
        self.reconnects = 0
        self._playback = PlaybackMatch() if speak and self.vendor == "openai" else None

    def url(self) -> str:
        return self.base_url.replace("https://", "wss://", 1) + "/realtime?" + urlencode({"model": self.model})

    def session_update(self, system: str, tools: Sequence[ToolSpec]) -> dict:
        audio_in: dict[str, Any] = {
            "format": {"type": "audio/pcm", "rate": 24000},
            "turn_detection": {
                "type": "server_vad",
                "silence_duration_ms": self.silence_ms,
                "create_response": True,
                "interrupt_response": True,
            },
        }
        if self.speak:
            # The server's own speech threshold (0.5) is kept: a higher one
            # also misses a soft "stop" said over the reply.
            audio_in["noise_reduction"] = {"type": "far_field"}
        if self.transcribe:
            audio_in["transcription"] = {"model": self.transcribe}
        session: dict[str, Any] = {
            "type": "realtime",
            "instructions": system,
            "output_modalities": ["audio"] if self.speak else ["text"],
            "audio": {"input": audio_in},
            "tools": [
                {"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}
                for t in tools
            ],
            "tool_choice": "auto",
        }
        return {"type": "session.update", "session": session}

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        url = self.url()
        self._cm = connect(
            url,
            ssl=ssl.create_default_context(cafile=certifi.where()),
            additional_headers={"Authorization": f"Bearer {self._key}"},
            max_size=16 << 20,
            proxy=ws_proxy(url),
        )
        self._ws = await self._cm.__aenter__()
        await self._send(self.session_update(system, tools))
        self._images.clear()
        self._crops_since_full = 0
        self.prefers_crops = False  # no full screen in the new conversation yet

    async def _send(self, payload: dict) -> None:
        if self._ws is None:
            raise ProviderError("Realtime WebSocket is not connected")
        async with self._lock:
            await self._ws.send(json.dumps(payload))

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        from .base import resample_pcm16

        audio = resample_pcm16(pcm, rate, 24000)
        if self._playback is not None:
            audio = self._playback.filter(audio, time.monotonic())
        await self._send({"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode()})

    def image_content(self, frame: Frame) -> dict:
        return {"type": "input_image", "image_url": f"data:{frame.mime};base64,{frame.b64()}"}

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        crop = "crop" in frame.meta
        if crop and (not self._images or not self.prefers_crops):
            return False
        self._seq += 1
        item_id = f"img_{self._seq:06d}"
        content = [self.image_content(frame)]
        if note:
            content.insert(0, {"type": "input_text", "text": note})
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {"id": item_id, "type": "message", "role": "user", "content": content},
            }
        )
        # Crops are relative to the previous update. Keep the whole chain
        # from its full screen, then replace it with a fresh full screen.
        rebase = self._crops_since_full > 0 and not crop
        while self._images and (rebase or len(self._images) >= self.keep_images):
            index = -1 if rebase else 0  # retire dependent crops before their base
            await self._send({"type": "conversation.item.delete", "item_id": self._images[index]})
            self._images.pop(index)
        self._images.append(item_id)
        self._crops_since_full = self._crops_since_full + 1 if crop else 0
        self.prefers_crops = self._crops_since_full + 1 < self.keep_images
        self.frames_sent += 1
        return True

    async def send_text(self, text: str) -> None:
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
            }
        )
        await self._send({"type": "response.create"})

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": json.dumps(result)},
            }
        )
        # A stopped tool must not start another spoken turn during teardown.
        if result.get("cancelled") is not True:
            await self._send({"type": "response.create"})

    async def events(self) -> AsyncIterator[LiveEvent]:
        response_id: str | None = None
        part: tuple[str, int, int] | None = None
        ambiguous = False
        expected = "response.output_audio_transcript" if self.speak else "response.output_text"
        while True:
            try:
                ev = json.loads(await self._ws.recv())
            except ConnectionClosed as exc:
                yield LiveEvent("error", text=f"closed ({exc.code})")
                yield LiveEvent("closed")
                return
            kind = ev.get("type", "")
            if kind == "response.created":
                new_id = (ev.get("response") or {}).get("id")
                if response_id and new_id and response_id != new_id:
                    # A new reply superseded the previous one before its done event.
                    yield LiveEvent("interrupted")
                response_id = new_id
                part = None
                ambiguous = False
            elif kind in (
                "response.output_text.delta",
                "response.output_audio_transcript.delta",
                "response.output_text.done",
                "response.output_audio_transcript.done",
            ):
                if response_id and ev.get("response_id") and ev["response_id"] != response_id:
                    continue
                if response_id:
                    item, i, j = ev.get("item_id"), ev.get("output_index"), ev.get("content_index")
                    if ev.get("response_id") != response_id or not kind.startswith(expected + "."):
                        ambiguous = True
                    elif not isinstance(item, str) or not item or type(i) is not int or type(j) is not int:
                        ambiguous = True
                    elif part is not None and part != (item, i, j):
                        ambiguous = True
                    else:
                        part = (item, i, j)
                if kind.endswith(".delta"):
                    yield LiveEvent("transcript_out", text=ev.get("delta", ""))
            elif kind == "response.output_audio.delta":
                audio = base64.b64decode(ev.get("delta", ""))
                if self._playback is not None:
                    self._playback.append(audio, time.monotonic())
                yield LiveEvent("audio_out", audio=audio)
            elif kind == "conversation.item.input_audio_transcription.delta":
                yield LiveEvent("transcript_in", text=ev.get("delta", ""))
            elif kind == "conversation.item.input_audio_transcription.completed":
                yield LiveEvent("transcript_in", text=ev.get("transcript", ""), final=True, args=_item(ev))
            elif kind == "conversation.item.input_audio_transcription.failed":
                # No transcript is coming for this speech: a call held for it is refused.
                yield LiveEvent("transcript_failed", args=_item(ev))
            elif kind == "input_audio_buffer.speech_started":
                # The item id ties this speech to its transcript (LiveAgent's verdict wait).
                yield LiveEvent("activity", active=True, args=_item(ev))
            elif kind == "input_audio_buffer.speech_stopped":
                yield LiveEvent("activity", active=False)
            elif kind == self.function_call_event:
                if kind == "response.output_item.done":
                    # The argument stream can end even when the call is interrupted.
                    ev = ev.get("item") or {}
                    if ev.get("type") != "function_call" or ev.get("status") != "completed":
                        continue
                try:
                    args = json.loads(ev.get("arguments") or "{}")
                except ValueError:
                    args = {"_raw": ev.get("arguments")}
                yield LiveEvent("tool_call", call_id=ev.get("call_id", ""), name=ev.get("name", ""), args=args)
            elif kind == "response.done":
                resp = ev.get("response") or {}
                # A done event without an id still ends the active reply.
                stale = bool(response_id and resp.get("id") and resp["id"] != response_id)
                if not stale and resp.get("status") == "cancelled":
                    if self._playback is not None:
                        self._playback.clear()
                    yield LiveEvent("interrupted")
                if resp.get("usage"):
                    yield LiveEvent("usage", usage=usage_from(resp["usage"]))
                if stale:
                    continue  # count its usage without ending the active reply
                caption = ""
                if response_id and not ambiguous:
                    caption = _completed_caption(resp, part, self.speak)
                response_id = None
                yield LiveEvent("turn_complete", text=caption)
            elif kind == "error":
                err = ev.get("error") or {}
                yield LiveEvent("error", text=str(err.get("code") or err.get("message") or "error"))

    async def close(self) -> None:
        if self._playback is not None:
            self._playback.clear()
        cm, self._cm, self._ws = self._cm, None, None
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass


def create(model: str, config, **kw) -> OpenAIRealtimeBackend:
    return OpenAIRealtimeBackend(
        model or "gpt-realtime-2.1",
        api_key=config.api_key("openai"),
        base_url=config.base_url("openai") or "https://api.openai.com/v1",
        **kw,
    )
