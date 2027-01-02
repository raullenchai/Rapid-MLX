"""Gemini Live Interactions backend: full-duplex voice (gemini-live-duplex-1).

`gemini-live-duplex-1` listens while it talks: it takes the user's voice and
the screen at the same time as it speaks, yields when the user talks over it,
ignores backchannels ("mm-hm"), and calls tools from a background reasoning
model while the voice keeps going ("opening Safari..."). It runs only on the
Live Interactions API, not on BidiGenerateContent:

    wss://generativelanguage.googleapis.com/v1beta/interactions/live
    -> interaction.create {model, store: false, system_instruction, tools, generation_config}
    <- interaction.created {interaction_id}
    -> input.audio.append {data}            16 kHz PCM16, without a break
    -> input.video.append {data, mime_type} JPEG, at most 1 fps
    <- output.audio.append {data}           24 kHz PCM16, ahead of real time
    <- output.transcript.start/delta/stop   {source: user|model, text}
    <- function_call {call_id, name, arguments}
    -> function_result {call_id, name, result, is_error}
    <- interaction.requires_reconnection    -> reconnect with interaction.connect {id}

Facts from the model's docs that shape this file:
- The audio stream must never stop: silence is sent as zero PCM (every 100 ms
  here) whenever the mic sends nothing, or inference stalls and the session
  ends after 60 s idle.
- There is no `interrupted` event and no tool-call cancellation. The user's
  transcript starting is the barge-in: LiveAgent (`full_duplex`) then tells
  the client to drop the agent's queued voice and stops running tool calls,
  and a whole utterance that is a stop word stops the session's work.
- No mid-session text turns: `send_text` cannot reach the model.
- `gemini-live-1` uses the same protocol and does accept text turns and emit
  `output.interrupted`; both are handled.
"""

from __future__ import annotations

import asyncio
import base64
import json
import ssl
import time
from io import BytesIO
from typing import Any, AsyncIterator, Callable, Sequence

import certifi
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import ws_proxy
from ..providers.base import ProviderError
from ..redact import redact
from ..types import Frame, ToolSpec
from .base import LiveEvent, Usage, resample_pcm16

DEFAULT_MODEL = "gemini-live-duplex-1"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
IN_RATE = 16_000
OUT_RATE = 24_000
KEEPALIVE_S = 0.1  # zero PCM every 100 ms while the mic sends nothing
MAX_EDGE = 1280  # screen frames: at most 1280 px on the longest edge
TEXT_TURN_MODELS = ("gemini-live-1",)  # duplex models take no text turns


def ws_url(base_url: str) -> str:
    base = (base_url or DEFAULT_BASE_URL).rstrip("/")
    if base.startswith(("ws://", "wss://")) and base.endswith("/interactions/live"):
        return base
    scheme, rest = base.split("://", 1) if "://" in base else ("https", base)
    host, _, path = rest.partition("/")
    version = next((p for p in path.split("/") if p.startswith("v")), "v1beta")
    return f"{'ws' if scheme in ('http', 'ws') else 'wss'}://{host}/{version}/interactions/live"


def create_event(
    model: str, system: str, tools: Sequence[ToolSpec], *, thinking: str | None, voice: str | None
) -> dict:
    gen: dict[str, Any] = {"audio_config": {"input_stream": f"audio/pcm;rate={IN_RATE}"}}
    if thinking:
        gen["thinking_level"] = thinking
    if voice:
        gen["speech_config"] = [{"voice": voice}]
    ev: dict[str, Any] = {
        "event_type": "interaction.create",
        "model": model,
        "store": False,  # required: nothing is kept after the session
        "generation_config": gen,
    }
    if system:
        ev["system_instruction"] = system
    if tools:
        ev["tools"] = [
            {"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}
            for t in tools
        ]
    return ev


def fit_frame(frame: Frame, max_edge: int = MAX_EDGE) -> bytes:
    """The frame's JPEG, scaled down when its longest edge passes `max_edge`."""
    if max(frame.width, frame.height) <= max_edge:
        return frame.jpeg
    from PIL import Image

    with Image.open(BytesIO(frame.jpeg)) as im:
        im = im.convert("RGB")
        im.thumbnail((max_edge, max_edge))
        buf = BytesIO()
        im.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def usage_from(u: dict[str, Any]) -> Usage:
    """Cumulative usage on `interaction.status_update`. Duplex bills by
    session minute; token counts (thinking) are kept when the server sends them."""
    out = Usage()
    out.in_text = int(u.get("input_tokens") or u.get("total_input_tokens") or 0)
    out.out_text = int(u.get("output_tokens") or u.get("total_output_tokens") or 0)
    return out


class GeminiInteractionsBackend:
    max_fps = 1.0
    audio_rate = IN_RATE
    prefers_crops = False  # frames are a video stream: keep them whole

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        thinking: str | None = "low",
        voice: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        connector=connect,
    ):
        if not api_key:
            raise ProviderError("no Gemini API key (set GEMINI_API_KEY)")
        self.model = model.removeprefix("models/")
        self.name = f"gemini-duplex:{self.model}"
        self._key = api_key
        self.url = ws_url(base_url)
        self.thinking = thinking
        self.voice = voice
        self._clock = clock
        self._connect = connector
        self._cm = None
        self._ws = None
        self._lock = asyncio.Lock()
        self._keepalive: asyncio.Task | None = None
        self._last_audio = -1e9
        self._closed = False
        self._paused = False
        self._system = ""
        self._tools: tuple[ToolSpec, ...] = ()
        self.interaction_id: str | None = None
        self.reconnects = 0
        self.frames_sent = 0
        self.dropped_text = 0
        self.last_send_at: float | None = None
        self._pending: list[dict] = []
        self._usage_seen = Usage()
        self._said: dict[str, str] = {}  # user text so far, per transcript

    @property
    def text_turns(self) -> bool:
        return self.model.startswith(TEXT_TURN_MODELS)

    @property
    def full_duplex(self) -> bool:
        """The model keeps listening while it talks and sends no `interrupted`
        (gemini-live-1 on this protocol does send it)."""
        return not self.text_turns

    @property
    def idle_s(self) -> float:
        return 0.0  # the keepalive never lets the session go idle

    @property
    def paused(self) -> bool:
        """True while the Live stream valve is closed (idle or safety pause)."""
        return self._paused

    async def set_paused(self, paused: bool) -> None:
        """Pause or resume media egress and zero-PCM keepalive."""
        self._paused = bool(paused)
        if not self._paused:
            self._last_audio = self._clock()

    async def _open(self) -> None:
        ctx = ssl.create_default_context(cafile=certifi.where()) if self.url.startswith("wss://") else None
        self._cm = self._connect(
            self.url,
            ssl=ctx,
            additional_headers={"x-goog-api-key": self._key},
            max_size=16 << 20,
            proxy=ws_proxy(self.url),
        )
        self._ws = await self._cm.__aenter__()

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        self._system, self._tools = system, tuple(tools)
        self._closed = False
        await self._open()
        try:
            await self._send(create_event(self.model, system, tools, thinking=self.thinking, voice=self.voice))
            await self._await_created()
        except BaseException:
            await self.close()
            raise
        self._keepalive = asyncio.create_task(self._keep_alive())

    async def _await_created(self, timeout: float = 30.0) -> None:
        async with asyncio.timeout(timeout):
            while True:
                try:
                    raw = await self._ws.recv()
                except ConnectionClosed as exc:
                    raise self._closed_error(exc) from None
                for ev in self._decode(raw):
                    kind = ev.get("event_type")
                    if kind == "error":
                        raise ProviderError(f"Gemini Live setup error: {self._error_text(ev)}")
                    if kind in ("interaction.created", "interaction.connected"):
                        self.interaction_id = ev.get("interaction_id") or self.interaction_id
                        return
                    self._pending.append(ev)  # early output, delivered by events()

    async def _reconnect(self) -> bool:
        """Server drained the stream leg: attach again to the same interaction."""
        if not self.interaction_id or self._closed:
            return False
        old, self._cm, self._ws = self._cm, None, None
        if old is not None:
            try:
                await old.__aexit__(None, None, None)
            except Exception:
                pass
        try:
            await self._open()
            await self._send({"event_type": "interaction.connect", "id": self.interaction_id})
            await self._await_created()
        except Exception:
            return False
        self.reconnects += 1
        return True

    def _closed_error(self, exc: ConnectionClosed) -> ProviderError:
        close = exc.rcvd or exc.sent
        code = close.code if close is not None else 1006
        reason = redact((close.reason or "").strip(), (self._key,)) if close is not None else ""
        return ProviderError(f"Gemini Live WebSocket closed (code={code}{', reason=' + reason if reason else ''})")

    def _error_text(self, ev: dict) -> str:
        err = ev.get("error") or {}
        text = str(err.get("code") or "") + (": " + str(err.get("message")) if err.get("message") else "")
        return redact(text.strip(": ") or "error", (self._key,))[:300]

    @staticmethod
    def _decode(raw) -> list[dict]:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        events = data.get("events") if isinstance(data, dict) and isinstance(data.get("events"), list) else [data]
        return [e for e in events if isinstance(e, dict)]

    async def _send(self, payload: dict) -> None:
        if self._ws is None:
            if self._closed:
                raise ProviderError("Gemini Live WebSocket is not connected")
            for _ in range(50):  # a reconnect is in progress
                await asyncio.sleep(0.1)
                if self._ws is not None or self._closed:
                    break
            if self._ws is None:
                raise ProviderError("Gemini Live WebSocket is not connected")
        async with self._lock:
            await self._ws.send(json.dumps(payload, separators=(",", ":")))
        self.last_send_at = self._clock()

    async def _keep_alive(self) -> None:
        silence = base64.b64encode(bytes(int(IN_RATE * KEEPALIVE_S) * 2)).decode()
        while not self._closed:
            await asyncio.sleep(KEEPALIVE_S)
            if not self._paused and self._clock() - self._last_audio >= KEEPALIVE_S and self._ws is not None:
                try:
                    await self._send({"event_type": "input.audio.append", "data": silence})
                except Exception:
                    pass

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if not pcm or self._paused:
            return
        self._last_audio = self._clock()
        data = base64.b64encode(resample_pcm16(pcm, rate, IN_RATE)).decode()
        await self._send({"event_type": "input.audio.append", "data": data})

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        if self._paused:
            return False
        jpeg = fit_frame(frame)
        await self._send(
            {
                "event_type": "input.video.append",
                "mime_type": "image/jpeg",
                "stream_id": "screen",
                "data": base64.b64encode(jpeg).decode(),
            }
        )
        self.frames_sent += 1
        return True

    async def send_text(self, text: str) -> None:
        if not text:
            return
        if not self.text_turns:
            # The duplex model takes no text turns; a delegated job's end
            # note is shown on screen by the agent instead.
            self.dropped_text += 1
            return
        await self._send({"event_type": "input", "content": [{"type": "text", "text": text}]})

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        ev: dict[str, Any] = {"event_type": "function_result", "call_id": call_id, "name": name, "result": result}
        if result.get("ok") is False:
            ev["is_error"] = True
        await self._send(ev)

    async def events(self) -> AsyncIterator[LiveEvent]:
        sources: dict[str, str] = {}
        while True:
            if self._pending:
                batch, self._pending = self._pending, []
            else:
                ws = self._ws
                if ws is None:
                    yield LiveEvent("closed")
                    return
                try:
                    raw = await ws.recv()
                except ConnectionClosed as exc:
                    if not self._closed and await self._reconnect():
                        continue
                    if not self._closed:
                        yield LiveEvent("error", text=str(self._closed_error(exc)))
                    yield LiveEvent("closed")
                    return
                batch = self._decode(raw)
            for ev in batch:
                for out in self._map(ev, sources):
                    yield out
                    if out.kind == "closed":
                        return

    def _map(self, ev: dict, sources: dict[str, str]) -> list[LiveEvent]:
        kind = ev.get("event_type", "")
        if kind == "output.audio.append":
            data = ev.get("data")
            return [LiveEvent("audio_out", audio=base64.b64decode(data))] if data else []
        if kind == "function_call":
            args = ev.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"_raw": args}
            return [
                LiveEvent(
                    "tool_call",
                    call_id=str(ev.get("call_id") or ev.get("id") or ""),
                    name=ev.get("name", ""),
                    args=args or {},
                )
            ]
        if kind == "step.start":
            step = ev.get("step") or {}
            if step.get("type") == "function_call":
                return [
                    LiveEvent(
                        "tool_call",
                        call_id=str(step.get("id", "")),
                        name=step.get("name", ""),
                        args=step.get("arguments") or {},
                    )
                ]
            return []
        if kind == "output.transcript.start":
            tid, src = str(ev.get("transcript_id", "")), ev.get("source", "")
            sources[tid] = src
            return [LiveEvent("activity", active=True)] if src == "user" else []
        if kind == "output.transcript.delta":
            if ev.get("transcription_type") == "interim":
                return []
            tid = str(ev.get("transcript_id", ""))
            src = ev.get("source") or sources.get(tid, "")
            text = ev.get("text") or ""
            if not text:
                return []
            if src == "user":
                self._said[tid] = self._said.get(tid, "") + text
                return [LiveEvent("transcript_in", text=text)]
            return [LiveEvent("transcript_out", text=text)]
        if kind == "output.transcript.stop":
            tid = str(ev.get("transcript_id", ""))
            src = sources.pop(tid, ev.get("source", ""))
            if src == "user":
                # The final transcript is the whole utterance, never empty:
                # the agent replaces what it has with a final one.
                said = self._said.pop(tid, "")
                final = [LiveEvent("transcript_in", text=said, final=True)] if said else []
                return [*final, LiveEvent("activity", active=False)]
            return [LiveEvent("turn_complete")]
        if kind == "output.interrupted":  # gemini-live-1 only
            return [LiveEvent("interrupted")]
        if kind in ("interaction.status_update", "interaction.completed"):
            u = ev.get("usage")
            out = [LiveEvent("usage", usage=self._delta(usage_from(u)))] if isinstance(u, dict) else []
            if kind == "interaction.completed":
                out.append(LiveEvent("closed"))
            return out
        if kind in ("interaction.cancelled", "interaction.canceled"):
            return [LiveEvent("closed")]
        if kind == "error":
            return [LiveEvent("error", text=self._error_text(ev))]
        return []

    def _delta(self, total: Usage) -> Usage:
        """Status updates carry cumulative usage; the agent sums deltas."""
        d = Usage()
        for k in total.__dataclass_fields__:
            v = max(0, getattr(total, k) - getattr(self._usage_seen, k))
            setattr(d, k, v)
        self._usage_seen = total
        return d

    async def close(self) -> None:
        self._closed = True
        if self._keepalive is not None:
            self._keepalive.cancel()
            await asyncio.gather(self._keepalive, return_exceptions=True)
            self._keepalive = None
        if self._ws is not None:
            try:
                async with asyncio.timeout(2):
                    await self._ws.send(json.dumps({"event_type": "interaction.complete"}))
            except Exception:
                pass
        cm, self._cm, self._ws = self._cm, None, None
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass


def create(model: str, config, **kw) -> GeminiInteractionsBackend:
    kw.pop("silence_ms", None)  # automatic duplex turn-taking: no VAD knobs
    kw.pop("speak", None)  # the model always answers by voice
    return GeminiInteractionsBackend(
        model or DEFAULT_MODEL,
        api_key=config.api_key("gemini"),
        base_url=config.base_url("gemini") or DEFAULT_BASE_URL,
        **kw,
    )
