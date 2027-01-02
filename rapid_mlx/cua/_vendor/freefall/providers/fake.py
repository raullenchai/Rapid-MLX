"""Scripted provider for tests and offline demos: streams canned text in
small chunks with optional delays, like a real model."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, Sequence

from .base import Delta, Frame, Message, StreamTiming, ToolSpec

DEFAULT_SCRIPT = 'open "Safari"\nwait 500\ndone "opened Safari (scripted)"\n'


def _demo_script(frame: Frame | None = None) -> str:
    """Keep the original demo target when it fits, otherwise use the screenshot center."""
    x, y = 640, 360
    if frame is not None and (x >= frame.width or y >= frame.height):
        x, y = frame.width // 2, frame.height // 2
    return (
        'say "This is a dry run. I plan every click and key, and post nothing."\n'
        f"move {x} {y}\n"
        f"click {x} {y}\n"
        'type "hello from Freefall"\n'
        'done "dry run finished, nothing was sent to your apps"\n'
    )


DEMO_SCRIPT = _demo_script()
SCRIPTS = {"demo": DEMO_SCRIPT}


def unreliable(text: str, chunk: int, seed: int, restart_after: int | None = None) -> list[Delta]:
    """`text` cut into `Delta` chunks the way a bad transport hands them over:
    about one chunk in four delivered twice, neighbours swapped, a late copy
    of an early chunk, and with `restart_after` the reply started over from
    the top (attempt 1) after that many chunks, like a reconnect or a retried
    turn. Seeded, so a test sees the same order every run."""
    import random

    rng = random.Random(seed)
    parts = [Delta(text[i : i + chunk], i) for i in range(0, len(text), chunk)]
    out: list[Delta] = []
    for p in parts:
        out.append(p)
        if rng.random() < 0.25:
            out.append(Delta(str(p), p.offset, p.attempt))
    for i in range(0, len(out) - 1, 3):
        if rng.random() < 0.5:
            out[i], out[i + 1] = out[i + 1], out[i]
    if len(parts) > 2:
        early = parts[rng.randrange(len(parts) // 2)]
        out.insert(len(out) - 1, Delta(str(early), early.offset, early.attempt))
    if restart_after is not None:
        again = [Delta(str(p), p.offset, 1) for p in parts]
        out = out[:restart_after] + again
    return out


class FakeProvider:
    supports_images = True
    supports_audio_in = False

    def __init__(
        self,
        model: str = "",
        script: str | list[str] | None = None,
        chunk: int = 7,
        delay_s: float = 0.0,
        first_token_s: float = 0.0,
        unreliable_seed: int | None = None,
        restart_after: int | None = None,
    ):
        # unreliable_seed: deliver the reply through `unreliable()` (repeated,
        # reordered and late chunks; with restart_after, started over too).
        self.unreliable_seed = unreliable_seed
        self.restart_after = restart_after
        self.model = model or "scripted"
        self.name = f"fake:{self.model}"
        self.scripts = [script] if isinstance(script, str) else list(script or [DEFAULT_SCRIPT])
        self.chunk = chunk
        self.delay_s = delay_s
        self.first_token_s = first_token_s  # simulated prefill: request -> headers and first token
        self.calls: list[dict] = []
        self.timing = StreamTiming()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        self.calls.append({"messages": messages, "images": len(images)})
        idx = min(len(self.calls) - 1, len(self.scripts) - 1)
        text = self.scripts[idx]
        if self.model == "demo" and text == DEMO_SCRIPT and images:
            # The size comes from the last image sent. That is the screenshot
            # on the demo's first turn; after an inspect it would be the zoom
            # crop, so the fallback point is the crop's centre, not the screen's.
            text = _demo_script(images[-1])
        if self.first_token_s:
            await asyncio.sleep(self.first_token_s)
        self.timing.mark_headers()
        if self.unreliable_seed is not None:
            seed = self.unreliable_seed + len(self.calls) - 1
            pieces: list[str] = list(unreliable(text, self.chunk, seed, self.restart_after))
        else:
            pieces = [text[i : i + self.chunk] for i in range(0, len(text), self.chunk)]
        for piece in pieces:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            self.timing.mark_token()
            yield piece
        self.timing.mark_done()


def create(model: str, config) -> FakeProvider:
    """`fake:demo` plays the first-run dry run. Offline benchmarks can script replies without code:
    FREEFALL_FAKE_SCRIPT_FILE names a text file with one reply per turn,
    separated by a line `---` (the last reply repeats; read when the provider
    is created, so once per task), FREEFALL_FAKE_TTFT_MS simulates the
    model's time to first token and FREEFALL_FAKE_CHUNK_MS the gap between
    streamed chunks. FREEFALL_FAKE_UNRELIABLE=<seed> delivers each reply
    with repeated, reordered and late chunks (`unreliable()`)."""
    import os
    from pathlib import Path

    path = os.environ.get("FREEFALL_FAKE_SCRIPT_FILE")
    raw = ""
    if path:
        try:
            raw = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"FREEFALL_FAKE_SCRIPT_FILE: cannot read {path} ({exc.strerror or exc})") from exc
        except UnicodeDecodeError as exc:
            raise ValueError(f"FREEFALL_FAKE_SCRIPT_FILE: {path} is not UTF-8 text") from exc
    script = [part.strip("\n") + "\n" for part in raw.split("\n---\n")] if raw.strip() else None
    seed = os.environ.get("FREEFALL_FAKE_UNRELIABLE")  # a seed: repeat and reorder chunks
    return FakeProvider(
        model,
        SCRIPTS.get(model) or script,
        delay_s=float(os.environ.get("FREEFALL_FAKE_CHUNK_MS") or 0) / 1000,
        first_token_s=float(os.environ.get("FREEFALL_FAKE_TTFT_MS") or 0) / 1000,
        unreliable_seed=int(seed) if seed and seed.strip().isdigit() else None,
    )
