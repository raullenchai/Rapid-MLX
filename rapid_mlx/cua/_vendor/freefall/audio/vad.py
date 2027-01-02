"""Energy VAD with adaptive noise floor and hangover. Pure Python.

The utterance ends after `hangover_ms` of silence. A steady sound below the
speech level (a fan or a hum close to the mic) is not silence to an energy
gate, so on its own it would keep the utterance open until it stops or
`max_utterance_s`. Noise escape: once the sound after the speech has stayed
at least `noise_escape_db` under its loudest part and within
`noise_steady_db` of one level for `noise_escape_ms`, the utterance ends
anyway. Speech rises and falls by more than that from syllable to syllable,
so it is never taken for that noise.
A shorter hangover was measured and dropped: below 500 ms it cut off words
said after a short pause (docs/benchmarks.md, end-of-speech replay).
"""

from __future__ import annotations

import array
import math
from collections.abc import Callable
from dataclasses import dataclass, field


def rms_dbfs(pcm: bytes) -> float:
    s = array.array("h")
    s.frombytes(pcm[: len(pcm) // 2 * 2])
    if not s:
        return -120.0
    acc = sum(x * x for x in s) / len(s)
    if acc <= 0:
        return -120.0
    return 20 * math.log10(math.sqrt(acc) / 32768.0)


@dataclass
class VADEvent:
    kind: str  # start | speech | end
    pcm: bytes = b""  # whole utterance so far (speech) or final (end)
    t: float = 0.0  # seconds since stream start
    # speech and end: byte offsets in pcm where speech resumed after
    # hangover_ms or more of silence (the adaptive wait kept listening): the pause-separated
    # segments, so a caller can judge each one (audio/voice.py).
    breaks: tuple[int, ...] = ()


@dataclass
class EnergyVAD:
    rate: int = 16000
    margin_db: float = 12.0  # above the noise floor
    min_db: float = -45.0  # absolute floor for speech
    start_ms: int = 90  # speech needed to open
    hangover_ms: int = 500  # silence needed to close
    noise_escape_ms: int = 750  # steady noise this long after speech closes too (0: off)
    noise_escape_db: float = 10.0  # at least this far below the loudest speech
    noise_steady_db: float = 6.0  # and within this range of levels the whole time
    max_utterance_s: float = 20.0
    noise_db: float = -60.0
    # Adaptive hangover (0: off): the silence needed grows by this many ms
    # per second already spoken in the utterance, up to max_hangover_ms. A
    # one-word command ends soon after hangover_ms; a long request, where
    # people pause between phrases, waits longer (audio/voice.py: 800).
    hangover_per_s_ms: float = 0.0
    max_hangover_ms: int = 2500
    # Semantic end check (None: off): called with the utterance so far once
    # hangover_ms of silence has passed, until it answers. False (the
    # transcript stops mid-way) waits for more speech or max_hangover_ms of
    # silence. True ends a request of at most end_check_short_s seconds at
    # once; a longer one keeps the adaptive wait, since people reading or
    # thinking aloud pause between whole sentences too. None: not known yet.
    end_check: Callable[[bytes], bool | None] | None = None
    end_check_short_s: float = 3.0
    _verdict: bool | None = None  # end_check's answer for this run of silence
    _pre_bytes: int = 0  # pre-roll at the start of _buf
    _breaks: list = field(default_factory=list)  # see VADEvent.breaks
    _voiced_samples: int = 0
    _silent_samples: int = 0
    _steady_samples: int = 0  # how long the sound has been steady and quiet
    _steady_lo: float = 0.0  # the range of levels in that run
    _steady_hi: float = 0.0
    _peak_db: float = -120.0  # loudest chunk of this utterance
    _active: bool = False
    _buf: bytearray = field(default_factory=bytearray)
    _pre: list[bytes] = field(default_factory=list)
    _total_samples: int = 0

    @property
    def _t(self) -> float:
        return self._total_samples / self.rate

    def feed(self, pcm: bytes, *, emit_speech: bool = True) -> list[VADEvent]:
        """Process every sample. Callers can skip the growing speech snapshot between partials."""
        # Count PCM16 samples so fractional milliseconds survive across chunks.
        if not pcm:
            return []
        samples = len(pcm) // 2
        self._total_samples += samples
        db = rms_dbfs(pcm)
        voiced = db > max(self.min_db, self.noise_db + self.margin_db)
        if not voiced and not self._active:
            self.noise_db = 0.95 * self.noise_db + 0.05 * db
        out: list[VADEvent] = []
        if not self._active:
            self._pre = (self._pre + [pcm])[-10:]
            self._voiced_samples = self._voiced_samples + samples if voiced else 0
            self._peak_db = max(self._peak_db, db) if voiced else -120.0
            if self._voiced_samples * 1000 >= self.start_ms * self.rate:
                self._active = True
                self._silent_samples = 0
                self._steady_samples = 0
                self._buf = bytearray(b"".join(self._pre))
                self._pre_bytes = len(self._buf)
                self._breaks = []
                out.append(VADEvent("start", t=self._t))
            return out
        self._buf.extend(pcm)
        if voiced:
            self._peak_db = max(self._peak_db, db)
        if voiced and self._silent_samples * 1000 >= self.hangover_ms * self.rate:
            self._breaks.append(len(self._buf) - len(pcm))
        self._silent_samples = 0 if voiced else self._silent_samples + samples
        self._steady(db, voiced, samples)
        if emit_speech:
            out.append(VADEvent("speech", bytes(self._buf), self._t, tuple(self._breaks)))
        escaped = self.noise_escape_ms > 0 and self._steady_samples * 1000 >= self.noise_escape_ms * self.rate
        if escaped:
            # That steady sound is the room now: the next request has to rise
            # above it, and the noise alone opens nothing.
            self.noise_db = max(self.noise_db, self._steady_hi)
        if voiced:
            self._verdict = None
        if escaped or len(self._buf) / 2 / self.rate >= self.max_utterance_s or self._silence_done():
            out.append(VADEvent("end", bytes(self._buf), self._t, tuple(self._breaks)))
            self._breaks = []
            self._active = False
            self._verdict = None
            self._voiced_samples = 0
            self._peak_db = -120.0
            self._buf = bytearray()
            self._pre = []
        return out

    def _silence_done(self) -> bool:
        """Has this run of silence ended the utterance?"""
        silent_ms = self._silent_samples * 1000 / self.rate
        if silent_ms >= max(self.max_hangover_ms, self.hangover_ms):
            return True
        if silent_ms < self.hangover_ms:
            return False
        # Since the utterance opened (its pre-roll aside), this silence aside.
        spoken_s = max(0.0, (len(self._buf) - self._pre_bytes) / 2 / self.rate - silent_ms / 1000)
        if self.end_check is not None:
            if self._verdict is None:
                self._verdict = self.end_check(bytes(self._buf))
            if self._verdict is False:
                return False  # unfinished: wait for more speech or max_hangover_ms
            if self._verdict is True and spoken_s <= self.end_check_short_s:
                return True  # a short request that reads finished ends now
        need = self.hangover_ms
        if self.hangover_per_s_ms > 0:
            need = min(
                max(self.max_hangover_ms, self.hangover_ms), self.hangover_ms + self.hangover_per_s_ms * spoken_s
            )
        return silent_ms >= need

    def utterance(self) -> bytes:
        """The open utterance so far (pre-roll included), or b"" between utterances."""
        return bytes(self._buf) if self._active else b""

    def _steady(self, db: float, voiced: bool, samples: int) -> None:
        """Track the run of quiet, steady sound (see the module doc). Silence
        neither extends nor breaks it: the hangover handles silence."""
        if not voiced:
            return
        if db > self._peak_db - self.noise_escape_db:
            self._steady_samples = 0  # speech-loud: not noise
            return
        lo, hi = min(self._steady_lo, db), max(self._steady_hi, db)
        if self._steady_samples and hi - lo <= self.noise_steady_db:
            self._steady_lo, self._steady_hi = lo, hi
            self._steady_samples += samples
        else:  # the first quiet chunk, or the level moved: a new run starts here
            self._steady_lo = self._steady_hi = db
            self._steady_samples = samples

    def flush(self) -> list[VADEvent]:
        if self._active and self._buf:
            self._active = False
            pcm, self._buf = bytes(self._buf), bytearray()
            breaks, self._breaks = tuple(self._breaks), []
            return [VADEvent("end", pcm, self._t, breaks)]
        return []
