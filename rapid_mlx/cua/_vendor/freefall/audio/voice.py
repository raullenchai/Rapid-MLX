"""Voice pipeline: audio chunks -> VAD -> partial + final STT ->
`addressed_to_agent` decision -> utterance callbacks.

Acting before the utterance ends: while speech is ongoing we transcribe the
audio so far every `partial_every_s`. When a partial is judged both complete
and addressed to the agent with each probability >= `act_threshold`,
`on_intent(partial)` fires. The final transcript is delivered later through
`on_final` so the brain can correct course.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable

from ..decide import base as dq
from ..decide.base import Decider
from ..decide.structured import number as decision_number
from .early import EarlyTranscriber
from .stt import STT
from .utterance import clean_transcript
from .vad import EnergyVAD

INTENT_COMPLETE = dq.Question(
    name="intent_complete",
    kind="predicate",
    instructions=(
        "This is a partial live transcript; the speaker may still be talking. Does it "
        "already contain a complete, actionable request (what to do and on what), so an "
        "assistant could start acting now without waiting for the rest?"
    ),
)


@dataclass
class VoiceEvent:
    kind: str  # partial | intent | final | ignored | stt_error
    text: str
    t: float  # seconds since pipeline start
    probability: float | None = None
    stt_ms: float = 0.0
    decide_ms: float = 0.0


class TranscriptionFailed(RuntimeError):
    """Speech was heard but could not be transcribed: not the same as silence
    or speech meant for someone else (public issue #166)."""


class VoiceDecisionFailed(RuntimeError):
    """The decider could not judge a final transcript and no request was accepted."""


def stt_failure_reason(exc: BaseException) -> str:
    """A short reason for a failed transcription: a status code or the kind of
    failure, never the provider's response text."""
    import httpx

    if isinstance(exc, httpx.TimeoutException):
        return "timed out"
    if isinstance(exc, httpx.ConnectError):
        return "no server answered"
    if isinstance(exc, httpx.TransportError):
        return "network error"
    text = str(exc)
    if m := re.search(r"\bHTTP (\d{3})\b", text):
        return f"HTTP {m.group(1)}"
    if "no API key" in text:
        return "no API key"
    return type(exc).__name__


# A segment after a pause that starts as a correction or a next step of the
# request ("No, the second one.", "then press Search.") is most likely the
# user's own: it still gets the continuation check, but is dropped only under
# KEEP_WORD_KEEP_FROM, so a TV line such as "then send it to everyone" after
# "Open my mail" does not join the request unjudged. "and" alone is not on
# the list: a TV says it too ("And the Lakers take the lead").
KEEP_AFTER_REQUEST = re.compile(
    r"(?i)^\W*(no|nope|not that|not this|the other|the second|wait|actually|then|and then|"
    r"non|pas (ça|ca|celui|celle|cela)|l'autre|l’autre|le deuxième|la deuxième|le second|la seconde|attends|"
    r"en fait|puis|et puis|ensuite)\b"
)
# The continuation check drops a segment only when it is fairly sure the words
# are someone else's: under completion first, the user's own words count more
# than some background speech. Measured: own continuations scored 0.55 at the
# lowest, and 5 more of 330 unrelated lines pass at 0.3 than at 0.5.
CONTINUE_KEEP_FROM = 0.3
KEEP_WORD_KEEP_FROM = 0.1
# Answers asked at once for each continuation; the highest counts (_continues).
CONTINUE_SAMPLES = 2

# Words heard after a pause, judged together with the request they follow
# (VoicePipeline._addressed_segments). Measured with gpt-6-luna: 0 of 30 own
# second phrases dropped, 290 of 330 unrelated room lines dropped.
CONTINUES_REQUEST = dq.Question(
    name="continues_request",
    kind="predicate",
    instructions=(
        "The user just said a request to the computer assistant. After a pause, more speech was "
        "heard. Is that speech the same user continuing, completing or correcting their request "
        "to the computer (as opposed to another person, a TV, a phone call, or the user now "
        "talking to someone else)?"
    ),
)


@dataclass
class VoicePipeline:
    stt: STT
    decider: Decider | None
    partial_every_s: float = 1.0
    act_threshold: float = 0.7
    min_words_for_intent: int = 4
    # Transcribe the final in the VAD's hangover pause (audio/early.py).
    early: bool = False
    # Adaptive end of speech (audio/vad.py): 500 ms of silence ends a short
    # request; each second already spoken adds hangover_per_s_ms, up to
    # max_hangover_ms. People reading or thinking aloud pause between phrases
    # for longer than 500 ms: on recorded speech a fixed 500 ms cut 8 of 16
    # requests before their end, this cut none (README: Voice that stays on your Mac).
    hangover_per_s_ms: float = 800.0
    max_hangover_ms: int = 2500
    # Room learning in the early run (audio/early.py); 0: off, since the VAD
    # passes its own noise level and steady soft speech must never become
    # the room.
    early_room_lead_ms: int = 0
    events: list[VoiceEvent] = field(default_factory=list)
    # Reasons of the final transcriptions that failed (stt_failure_reason).
    stt_failures: list[str] = field(default_factory=list)
    had_final_decision_failure: bool = field(default=False, init=False)
    # The last final's (first segment, words joined to it after a pause), or
    # None when nothing was joined: the brain asks before an act only the
    # joined words named (loop.add_utterance).
    joined: tuple[str, str] | None = field(default=None, init=False)
    on_intent: Callable[[str], Awaitable[None] | None] | None = None
    on_final: Callable[[str], Awaitable[None] | None] | None = None

    async def _addressed(self, text: str, partial: bool = False) -> tuple[float | None, float]:
        """P(addressed to agent). For partials, batch `intent_complete` in the
        same call and return the smaller of the two probabilities, so we only
        act early once the request itself is already clear."""
        if self.decider is None:
            return 1.0, 0.0
        questions = [dq.addressed_to_agent()]
        if partial:
            questions.append(INTENT_COMPLETE)
        return await self._ask(questions, text)

    async def _continues(self, request: str, added: str) -> tuple[float | None, float]:
        """P(the words heard after a pause continue the request): the highest
        of CONTINUE_SAMPLES answers asked at once (None only when all fail).
        One sampled answer is noisy: "A little more." after "Turn the volume
        down." scored 0.3 once in 6 calls and 0.9 or more in the others."""
        if self.decider is None:
            return 1.0, 0.0
        text = f"Request: {request}\nHeard after a pause: {added}"
        answers = await asyncio.gather(*(self._ask([CONTINUES_REQUEST], text) for _ in range(CONTINUE_SAMPLES)))
        ps = [p for p, _ in answers if p is not None]
        return (max(ps) if ps else None), max(ms for _, ms in answers)

    async def _ask(self, questions: list[dq.Question], text: str) -> tuple[float | None, float]:
        """The smallest probability of the predicates; None on a failure."""
        expected = {(q.name, q.kind) for q in questions}
        t0 = time.perf_counter()
        try:
            async with asyncio.timeout(5.0):
                answers = await self.decider.decide(questions, text=text)
            # An early intent skips the final address check. Require every judgment exactly once.
            received = {(a.name, a.kind) for a in answers}
            probability = None
            if len(answers) == len(expected) and received == expected:
                probability = min(decision_number(a.probability) for a in answers)
        except Exception:
            probability = None
        return probability, (time.perf_counter() - t0) * 1000

    async def _emit(self, cb, text: str) -> None:
        if cb is None:
            return
        r = cb(text)
        if asyncio.iscoroutine(r):
            await r

    async def run(self, chunks: AsyncIterator[tuple[bytes, int]]) -> list[VoiceEvent]:
        start = time.monotonic()
        vad: EnergyVAD | None = None
        last_partial = 0.0
        self.had_final_decision_failure = False
        self._fired = False
        pending: asyncio.Task | None = None
        pending_fired = False
        accept_partials = False
        early: EarlyTranscriber | None = None

        async def partial(pcm: bytes, rate: int, breaks: tuple[int, ...] = ()) -> None:
            nonlocal pending_fired
            t0 = time.perf_counter()
            try:
                text = clean_transcript(await self.stt.transcribe(pcm, rate))
            except Exception:
                return
            if not accept_partials:
                return
            stt_ms = (time.perf_counter() - t0) * 1000
            ev = VoiceEvent("partial", text, time.monotonic() - start, stt_ms=stt_ms)
            self.events.append(ev)
            # A snapshot across a pause may hold another speaker's words: it
            # never fires, so the final judges each segment (_addressed_segments).
            if self._fired or breaks or len(text.split()) < self.min_words_for_intent:
                return
            p, dms = await self._addressed(text, partial=True)
            if accept_partials and p is not None and p >= self.act_threshold and not self._fired:
                self._fired = True
                self._fired_bytes, self._fired_text = len(pcm), text
                pending_fired = True
                self.events.append(VoiceEvent("intent", text, time.monotonic() - start, p, stt_ms, dms))
                await self._emit(self.on_intent, text)

        async def finish_utterance(pcm: bytes, rate: int, breaks: tuple[int, ...] = ()) -> None:
            nonlocal pending, accept_partials, early
            # A recognizer or decider may still return a result when cancelled.
            accept_partials = False
            # Stop unpublished partials. An intent callback that already
            # started may need the final transcript before it can return.
            if pending is not None and not pending_fired:
                if pending.done():
                    await pending
                else:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                pending = None
            current, early = early, None
            await self._final(pcm, rate, start, current, breaks)
            self._fired = False

        try:
            async for pcm, rate in chunks:
                if vad is None:
                    vad = EnergyVAD(
                        rate=rate, hangover_per_s_ms=self.hangover_per_s_ms, max_hangover_ms=self.max_hangover_ms
                    )
                # Copy the utterance so far only when we can submit it.
                partial_due = (
                    accept_partials
                    and (pending is None or pending.done())
                    and time.monotonic() - last_partial >= self.partial_every_s
                )
                fed = False
                for ev in vad.feed(pcm, emit_speech=partial_due):
                    if ev.kind == "start":
                        if self.early:
                            # Starts from the floor the VAD has learned, so a
                            # fan heard before the request is not taken for voice.
                            early = EarlyTranscriber(
                                self.stt, rate, noise_db=vad.noise_db, room_lead_ms=self.early_room_lead_ms
                            )
                        fed = True  # this chunk is the VAD's pre-roll, not the pause
                        accept_partials = True
                        last_partial = time.monotonic()
                        self._fired = False
                    elif ev.kind == "speech":
                        if early is not None and not fed:
                            early.feed(pcm, ev.pcm)
                            fed = True
                        last_partial = time.monotonic()
                        pending_fired = False
                        pending = asyncio.create_task(partial(ev.pcm, rate, ev.breaks))
                    elif ev.kind == "end":
                        if early is not None and not fed:
                            early.feed(pcm, ev.pcm)
                            fed = True
                        await finish_utterance(ev.pcm, rate, ev.breaks)
                if early is not None and not fed:
                    # No speech snapshot this chunk (none is copied between
                    # partials): the early run copies the utterance only when
                    # it starts.
                    early.feed(pcm, vad.utterance)
            if vad is not None:
                for ev in vad.flush():
                    await finish_utterance(ev.pcm, rate, ev.breaks)
            if pending is not None:
                await pending
            return self.events
        finally:
            accept_partials = False
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            if early is not None:
                early.cancel()

    async def _addressed_segments(
        self, pcm: bytes, rate: int, breaks: tuple[int, ...], fired: bool
    ) -> tuple[str, float, bool]:
        """The adaptive end keeps an utterance open across pauses of
        hangover_ms or more, so a TV or another person talking soon after the
        user can land in it. Until a request is kept (a fired partial's words,
        or a segment judged addressed alone), each segment is judged alone.
        After it, each segment is judged as a continuation of the request
        (CONTINUES_REQUEST, both texts in one question): judged alone, a
        user's own "named draft" after "Delete the file" reads as not
        addressed (17 of 30 own second phrases dropped, the README section Voice that stays on your Mac). A
        correction or a next step ("No, the second one.", "then press
        Search.") is dropped only under KEEP_WORD_KEEP_FROM, any other
        continuation under CONTINUE_KEEP_FROM.

        Every transcription and every judgment runs at once, so a pause adds
        about one decider call after the end of speech. Later segments are
        judged alone and as a continuation of all the words before them; the
        walk below picks the answer that applies. Returns the kept words (""
        when none), the decide ms, and whether a judgment failed in this
        utterance."""
        cuts = [0, *breaks, len(pcm)]
        segments = [pcm[a:b] for a, b in zip(cuts, cuts[1:]) if b > a]
        first_added = 0
        if fired:
            # The fired partial heard everything before the first break after it.
            first_added = 1 + sum(1 for b in breaks if b < self._fired_bytes)
            segments = [b"".join(segments[:first_added]), *segments[first_added:]]
        texts = [clean_transcript(t) for t in await asyncio.gather(*(self.stt.transcribe(s, rate) for s in segments))]
        head = None
        if fired:
            head = texts.pop(0) or self._fired_text
        texts = [t for t in texts if t]
        before = [head] if head else []

        async def judge(i: int, text: str):
            alone = cont = None
            earlier = before + texts[:i]
            try:
                if not earlier or not fired:
                    alone = asyncio.create_task(self._addressed(text))
                if earlier:
                    cont = asyncio.create_task(self._continues(" ".join(earlier), text))
                return (await alone if alone else None), (await cont if cont else None)
            finally:
                # A stop cancels this judgment: its decider calls stop too.
                for task in (alone, cont):
                    if task is not None and not task.done():
                        task.cancel()

        t0 = time.perf_counter()
        answers = await asyncio.gather(*(judge(i, t) for i, t in enumerate(texts)))
        decide_ms = (time.perf_counter() - t0) * 1000
        kept, failed = list(before), False
        for text, (alone, cont) in zip(texts, answers):
            if not kept:
                p = alone[0]
                if p is None:
                    # Fail closed: words nobody judged addressed never start a task.
                    failed = self.had_final_decision_failure = True
                elif p >= 0.5:
                    kept.append(text)
            elif cont[0] is None:
                # The user's own words matter more than some background
                # speech: a failed continuation check keeps the segment.
                failed = self.had_final_decision_failure = True
                kept.append(text)
            elif cont[0] >= (KEEP_WORD_KEEP_FROM if KEEP_AFTER_REQUEST.match(text) else CONTINUE_KEEP_FROM):
                kept.append(text)
        if len(kept) > 1:
            self.joined = (kept[0], " ".join(kept[1:]))
        return " ".join(kept), decide_ms, failed

    async def _final(
        self,
        pcm: bytes,
        rate: int,
        start: float,
        early: EarlyTranscriber | None = None,
        breaks: tuple[int, ...] = (),
    ) -> None:
        t0 = time.perf_counter()
        fired = self._fired
        self.joined = None
        # Pauses inside the utterance, after the fired partial when one fired.
        breaks = tuple(b for b in breaks if not fired or b >= self._fired_bytes) if self.decider is not None else ()
        try:
            text = await early.take() if early is not None else None
            if text is None:
                text = await self.stt.transcribe(pcm, rate)
            text = clean_transcript(text)
            stt_ms = (time.perf_counter() - t0) * 1000
            if not text:
                return
            # The whole text gates, as without pauses: background speech (a
            # read book, a TV) whose one question would read as addressed on
            # its own is ignored as a whole (README: Voice that stays on your Mac). The segments are
            # judged at the same time, so the gate adds no wait.
            segments = asyncio.create_task(self._addressed_segments(pcm, rate, breaks, fired)) if breaks else None
            try:
                p, dms = (1.0, 0.0) if fired else await self._addressed(text)
            except BaseException:
                if segments is not None:
                    segments.cancel()
                raise
            judged = None
            if segments is not None:
                if p is not None and p >= 0.5:
                    judged = await segments
                else:
                    segments.cancel()
                    await asyncio.gather(segments, return_exceptions=True)
        except Exception as exc:
            reason = stt_failure_reason(exc)
            self.stt_failures.append(reason)
            self.events.append(VoiceEvent("stt_error", reason, time.monotonic() - start))
            return
        if judged is not None:
            # This utterance's failure only: the session flag (read by the
            # CLI) also holds earlier ones.
            kept, segment_ms, failed = judged
            dms += segment_ms
            if kept:
                text, p = kept, 1.0
            else:
                p = None if failed else 0.0
        # p is None only when a configured decider failed or gave no answer:
        # fail closed, so speech nobody judged as addressed never starts a task.
        if p is None:
            self.had_final_decision_failure = True
        kind = "final" if (p is not None and p >= 0.5) else "ignored"
        self.events.append(VoiceEvent(kind, text, time.monotonic() - start, p, stt_ms, dms))
        if kind == "final":
            if not self._fired:
                self._fired = True
                await self._emit(self.on_intent, text)
            await self._emit(self.on_final, text)
