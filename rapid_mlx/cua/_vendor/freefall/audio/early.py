"""Early transcription: start speech-to-text in the pause at the end of a
request, before the recording ends.

People stop talking a few hundred milliseconds before they let go of the talk
keys (push to talk) and the VAD waits `hangover_ms` of silence before it
closes an utterance (continuous voice). Both waits used to come before any
transcription started. Here, once the speaker has been quiet for `pause_ms`,
what was said so far is transcribed at once. When the recording then ends
with nothing but quiet audio after that point, that transcript is the
answer, so the release or hangover no longer adds a whole transcription to
the wait. If the speaker talks again, the early transcript is thrown away and
the recording is transcribed in full as before.

Talking again is judged more strictly than speech is found: once the pause
has started a run, any sound more than `after_margin_db` above the noise
floor, or above the level the full recording counts as sound
(utterance.SILENCE_DBFS), drops it. A quiet last word ("... and close it",
said lower than the rest, over a fan) is below the voice threshold but is
still part of the request, so only quiet as low as the room keeps the early
transcript. The pause itself is timed on that same quiet.

Only the decision of when to start is new: the same STT object transcribes
the same audio (minus trailing quiet), so the result goes through the same
cleaning, stop-word and safety handling as any other transcript.

`stt_early` in the config: "auto" (default) only for speech-to-text that
stays on this computer (an on-device model or the loopback Whisper server),
where a discarded early run costs nothing but CPU; "on" for any vendor (a
cloud service may then be called twice for one request); "off" never.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .stt import STT, voice_stays_local
from .utterance import SILENCE_DBFS
from .vad import rms_dbfs

MODES = ("auto", "on", "off")
DIGITAL_SILENCE_DB = -100.0  # zeros from a mic starting up: not the room
WINDOW_MS = 30


def check_mode(value) -> str:
    """The stt_early setting, normalized; ValueError with the choices when it is not one."""
    mode = str(value or "auto").strip().lower()
    if mode not in MODES:
        raise ValueError(f"stt_early must be one of {', '.join(MODES)} (got {value!r})")
    return mode


def early_enabled(config) -> bool:
    """Whether `config` asks for early transcription with its speech-to-text."""
    mode = check_mode(getattr(config, "stt_early", "auto"))
    if mode == "off":
        return False
    if mode == "on":
        return True
    try:
        return voice_stays_local(config)
    except Exception:
        return False


@dataclass
class EarlyStats:
    started: int = 0  # early transcriptions begun
    used: int = 0  # ... whose transcript became the answer
    discarded: int = 0  # ... dropped because the speaker went on
    wait_ms: float = 0.0  # last use: how long the end of the recording still waited for the early transcript


@dataclass
class EarlyTranscriber:
    """Watches one recording as it arrives and transcribes it early.

    feed(chunk, audio) after appending `chunk` to `audio` (the whole recording
    so far); take() when the recording ends: the transcript, or None when the
    caller should transcribe the whole recording itself.
    """

    stt: STT
    rate: int
    pause_ms: int = 250
    margin_db: float = 12.0  # above the noise floor counts as voice
    min_db: float = -45.0  # absolute floor for voice
    after_margin_db: float = 6.0  # quiet is at most this far above the floor ...
    after_min_db: float = SILENCE_DBFS + 3.0  # ... or at most this loud
    noise_db: float = -60.0
    stats: EarlyStats = field(default_factory=EarlyStats)
    _heard: bool = False
    _silent: int = 0  # samples of quiet since the last voiced window
    _snap_noise_db: float | None = None  # room level at the last snapshot
    _valid: bool = False  # only quiet audio arrived after the snapshot
    _task: asyncio.Task | None = None
    _rest: bytes = b""  # an incomplete window carried to the next chunk
    # Room learning, off by default (room_lead_ms = 0: push to talk and run
    # --voice, whose VAD passes its own noise level, keep the floor above).
    # A fan already on when recording starts is louder than min_db in every
    # window, so the floor never learns it from quiet windows. With
    # room_lead_ms > 0 the room is what the microphone hears first: when the
    # first room_lead_ms are steady (within room_steady_db) and something at
    # least room_below_db louder comes after them (speech over the fan),
    # their lowest level becomes the floor. Measured, not used: on recorded
    # speech with a fan its transcript was used in 6 of 16 clips (0 with
    # it off), with no early trigger; it can take steady soft speech for the
    # room, so it stays off (README: Voice that stays on your Mac).
    room_lead_ms: int = 0
    room_steady_db: float = 6.0
    room_below_db: float = 10.0
    room_pause_factor: float = 2.0
    room_max_db: float = -30.0  # louder than this and steady: a voice, not a room
    _lead: list = field(default_factory=list)  # levels of the first windows
    _lead_db: float | None = None  # a steady lead's lowest level, until confirmed
    _room_db: float | None = None

    @property
    def floor_db(self) -> float:
        return self.noise_db if self._room_db is None else max(self.noise_db, self._room_db)

    def _pause_needed_ms(self) -> float:
        """Over a learned room (a fan), a soft end of a word can sit under the
        noise and pass for quiet: the pause must last room_pause_factor longer."""
        return self.pause_ms * (self.room_pause_factor if self._room_db is not None else 1)

    def _learn_room(self, db: float) -> None:
        if self.room_lead_ms <= 0 or self._room_db is not None or db <= DIGITAL_SILENCE_DB:
            return  # learned, or zeros from a microphone starting up
        if self._lead_db is None:
            if len(self._lead) * WINDOW_MS >= self.room_lead_ms:
                return  # the lead was not steady: nothing to learn
            self._lead.append(db)
            steady = max(self._lead) - min(self._lead) <= self.room_steady_db
            # Only a room louder than min_db: a quieter one the floor already learns.
            loud_room = self.min_db < min(self._lead) <= self.room_max_db
            if len(self._lead) * WINDOW_MS >= self.room_lead_ms and steady and loud_room:
                self._lead_db = min(self._lead)
            return
        if db >= self._lead_db + self.room_below_db:
            self._room_db = self._lead_db

    @property
    def _window_bytes(self) -> int:
        return max(2, int(self.rate * WINDOW_MS / 1000) * 2)

    def _level(self, window: bytes) -> str:
        """ "voice", "sound" (under the voice threshold, above the room) or "quiet"."""
        db = rms_dbfs(window)
        self._learn_room(db)
        floor = self.floor_db
        if db > max(self.min_db, floor + self.margin_db):
            return "voice"
        sound = db > max(self.after_min_db, floor + self.after_margin_db)
        # Before any voice the floor follows the room freely (a fan that was
        # already on). After it, only quiet moves it.
        if not self._heard or not sound:
            self.noise_db = 0.95 * self.noise_db + 0.05 * db
            if self._snap_noise_db is not None:
                # A word that grows louder can lift the floor one quiet window
                # at a time. Keep the cap even after a discard so the rest of
                # the word cannot be mistaken for another pause.
                self.noise_db = min(self.noise_db, self._snap_noise_db)
        return "sound" if sound else "quiet"

    def feed(self, chunk: bytes, audio: bytes | bytearray | Callable[[], bytes]) -> None:
        """`audio` is the recording so far, or a function returning it: it is
        copied only when an early run starts."""
        data = self._rest + chunk
        step = self._window_bytes
        whole = len(data) - len(data) % step
        self._rest = data[whole:]
        for i in range(0, whole, step):
            level = self._level(data[i : i + step])
            if level == "quiet" or (level == "sound" and not self._heard):
                self._silent += step // 2
                continue
            if level == "voice":
                self._heard = True
            self._silent = 0
            if self._valid:
                # They went on talking, maybe softly: the early transcript is
                # incomplete.
                self._valid = False
                self.stats.discarded += 1
        if (
            self._heard
            and self._silent * 1000 >= self._pause_needed_ms() * self.rate
            and not self._valid
            and (self._task is None or self._task.done())
        ):
            self._start(audio() if callable(audio) else bytes(audio))

    def _start(self, pcm: bytes) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # no event loop: the caller transcribes at the end as before
        self._snap_noise_db = self.floor_db
        self._valid = True
        self.stats.started += 1
        self._task = loop.create_task(self.stt.transcribe(pcm, self.rate))
        # The incomplete window carried so far is part of the snapshot: from
        # here on, only audio that arrives after it is judged against the run.
        self._rest = b""

    async def take(self) -> str | None:
        """The early transcript when it covers everything that was said, else None.

        None also when the early run failed: the caller then transcribes the
        whole recording, which reports any error the usual way."""
        task, valid = self._task, self._valid
        self._task, self._valid, self._snap_noise_db = None, False, None
        if task is None:
            return None
        if not valid:
            # Superseded. A local model cannot be interrupted mid-run (it holds
            # one lock), so the full transcription simply queues behind it.
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return None
        if self._rest and self._level(self._rest) != "quiet":
            # The recording ends with an incomplete window feed() never judged.
            # If it carries speech, the snapshot misses it: the early transcript
            # is dropped, and the caller transcribes everything, unpadded.
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.stats.discarded += 1
            return None
        t0 = time.perf_counter()
        try:
            text = await task
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        if not (text or "").strip():
            return None
        self.stats.used += 1
        self.stats.wait_ms = (time.perf_counter() - t0) * 1000
        return text

    def cancel(self) -> None:
        """Drop any early run (the recording was discarded)."""
        task = self._task
        if task is not None:
            if task.done():
                if not task.cancelled():
                    task.exception()  # retrieved: no "never retrieved" warning for a failed run
            else:
                task.cancel()
        self._task, self._valid, self._snap_noise_db = None, False, None
