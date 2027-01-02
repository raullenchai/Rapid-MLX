"""Conservative echo matching for Live: playback audio (OpenAI) and transcripts."""

from __future__ import annotations

import math
import operator
import re
import sys
from array import array

from ..audio.utterance import _STOP_WORDS, _norm, clean_transcript

_RATE = 24000
_STRIDE = 8  # 3 kHz after averaging. Keep the search small on the audio path.
_LAG = 0.4  # delivery to the client, output buffering and room echo
# A packet is zeroed only when what is left after removing the echo is at
# most 2% of its energy (about 17 dB down). A user's voice 6 to 10 dB under
# the echo leaves 9 to 20% and goes through, so a soft "stop" still interrupts.
_RESIDUAL = 0.02


def _samples(pcm: bytes | bytearray) -> array:
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def _downsample(pcm: bytes | bytearray) -> list[int]:
    samples = _samples(pcm)
    return [sum(samples[i : i + _STRIDE]) for i in range(0, len(samples) - _STRIDE + 1, _STRIDE)]


def _dot(a: list[int], b: list[int]) -> int:
    if sys.version_info >= (3, 12):
        return math.sumprod(a, b)
    return sum(map(operator.mul, a, b))


class PlaybackMatch:
    """Match mic chunks against recent PCM16 playback without muting barge-in.

    Audio can arrive faster than it plays. Track the expected playout end,
    keeping a bounded reference for the queued reply plus the acoustic delay.
    Never retain the user's mic audio.
    """

    def __init__(self) -> None:
        self.reference = bytearray()
        self.end = 0.0
        self.delay: int | None = None

    def clear(self) -> None:
        self.reference.clear()
        self.end = 0.0
        self.delay = None

    def append(self, pcm: bytes, now: float) -> None:
        if not pcm or len(pcm) % 2:
            return
        if now > self.end + _LAG:
            self.clear()
        self.end = max(now, self.end) + len(pcm) / (2 * _RATE)
        self.reference.extend(pcm)
        # Keep at most 12 s (576 KB), even if delivery outruns playback.
        del self.reference[: -12 * 2 * _RATE]

    def filter(self, pcm: bytes, now: float) -> bytes:
        if now > self.end + _LAG:
            self.clear()
        # The app sends 20–40 ms. Pass short tails and unexpected packets through.
        if not self.reference or not 960 <= len(pcm) <= 1920 or len(pcm) % 2:
            return pcm
        end = len(self.reference) - round(max(0.0, self.end - now) * _RATE) * 2
        if end < len(pcm):
            return pcm
        start = max(0, end - len(pcm) - int(_LAG * _RATE) * 2)
        mic = _downsample(pcm)
        power = _dot(mic, mic)
        if not power:
            return pcm
        ref = _downsample(self.reference[start:end])
        n = len(mic)
        energy = _dot(ref[:n], ref[:n])
        # Predict where this packet would land with zero device latency.
        expected = round((now - self.end) * _RATE) + (len(self.reference) - len(pcm)) // 2
        best = 0.76**2
        offset = None
        for i in range(len(ref) - n + 1):
            if i:
                energy += ref[i + n - 1] ** 2 - ref[i - 1] ** 2
            if energy > power:
                score = _dot(mic, ref[i : i + n]) ** 2 / (power * energy)
                candidate = start // 2 + i * _STRIDE
                if self.delay is not None and abs(expected - candidate - self.delay) < _RATE // 40:
                    score *= 1.08
                if score > best:
                    best = score
                    offset = candidate
        if offset is None:
            self.delay = None
            return pcm

        # A similar pitch alone isn't enough. Check the original samples,
        # relaxing the match only for consecutive chunks at the same delay.
        delay = expected - offset
        aligned = self.delay is not None and abs(delay - self.delay) < _RATE // 40
        self.delay = delay if best >= 0.85**2 else None
        threshold = 0.92 if aligned else 0.98
        raw = _samples(pcm).tolist()
        target = _dot(raw, raw)
        first = max(0, offset - _STRIDE // 2)
        last = offset + _STRIDE // 2
        reference = _samples(self.reference[first * 2 : last * 2 + len(pcm)]).tolist()
        for i in range(len(reference) - len(raw) + 1):
            part = reference[i : i + len(raw)]
            strength = _dot(part, part)
            if strength <= target:
                continue
            fit = _dot(raw, part) ** 2
            # Correlated is not enough: a soft "stop" under a loud echo still
            # correlates. Zero the packet only when nearly nothing is left
            # once the echo (the best-scaled playback) is taken out of it.
            residual = target - fit / strength
            if fit >= threshold**2 * strength * target and residual <= _RESIDUAL * target:
                return bytes(len(pcm))
        return pcm


# A transcript is Freefall's own words coming back only when it is long and
# made almost entirely of something Freefall said moments ago. Short or loose
# matches stay with the user: "open the Downloads folder" after Freefall asked
# "Should I open the Downloads folder?" is a request, not an echo.
_ECHO_WINDOW_S = 10.0
_ECHO_MIN_WORDS = 6  # or the whole reply, when it is shorter (but never under 4)
_ECHO_FLOOR_WORDS = 4
_TAIL_FLOOR_WORDS = 2  # a held tail (TranscriptEcho.verdict) under the floor: all its words matched
_ECHO_COVER = 0.8
_ECHO_KEEP = 8  # replies remembered
_ECHO_MAX_WORDS = 400
# Scripts written without spaces: one token per character.
_NO_SPACE = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_TOKENS = re.compile(f"[{_NO_SPACE}]|[^\\s{_NO_SPACE}]+")


def _words(text: str) -> list[str]:
    return _TOKENS.findall(_norm(clean_transcript(text)))[:_ECHO_MAX_WORDS]


def word_count(text: str) -> int:
    """Words in a transcript as the echo check counts them (noise tags left
    out; scripts without spaces by character)."""
    return len(_words(text))


# Speech to text hears Freefall's "I scrolled ... and clicked" as "Scroll ...
# and click": compare stems, with tense, plural and person set aside.
_PERSON = {"i": "_p", "you": "_p", "we": "_p", "me": "_p", "us": "_p", "my": "_pp", "your": "_pp", "our": "_pp"}
_DOUBLE = re.compile(r"([b-df-hj-np-tv-z])\1$")
# A user answering Freefall's offer starts with one of these; Freefall's own
# reply rarely does. "Yes, scroll to the bottom..." after "Should I scroll to
# the bottom...?" is the user.
_ANSWERS = {"yes", "yeah", "yep", "ok", "okay", "sure", "please", "no", "nope", "oui", "si", "sí", "ja", "نعم"}


def _stem(w: str) -> str:
    if w in _PERSON:
        return _PERSON[w]
    if w.endswith("'s"):
        w = w[:-2]
    if not w.isascii() or len(w) <= 3:
        return w
    for suffix, keep in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("s", "")):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3 and not w.endswith("ss"):
            w = w[: len(w) - len(suffix)] + keep
            break
    w = _DOUBLE.sub(r"\1", w)  # stopped -> stopp -> stop
    # A final e goes on both sides: saved/save -> sav, files/file -> fil.
    return w[:-1] if len(w) > 3 and w.endswith("e") else w


def _says_stop(words: list[str]) -> bool:
    if any(w in _STOP_WORDS for w in words):
        return True
    joined = "".join(words)  # CJK stop words come in as single characters
    return any(f"{a} {b}" in _STOP_WORDS for a, b in zip(words, words[1:])) or any(
        w in joined for w in _STOP_WORDS if len(w) > 1 and re.fullmatch(f"[{_NO_SPACE}]+", w)
    )


def _common(a: list[str], b: list[str]) -> list[int]:
    """The positions in `b` of a longest common subsequence of two word lists."""
    rows = [[0] * (len(b) + 1)]
    for x in a:
        prev, cur = rows[-1], [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        rows.append(cur)
    i, j, hits = len(a), len(b), []
    while i and j:
        if a[i - 1] == b[j - 1]:
            hits.append(j - 1)
            i, j = i - 1, j - 1
        elif rows[i - 1][j] >= rows[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return hits[::-1]


# A sentence ends at . ? ! before a space or the end ("report.pdf" and "9.30"
# stay whole), or at their full-width forms; a question ends at ? or ？.
_SENTENCE = re.compile(r".+?(?:[.?!]+(?=\s|$)|[。？！]+|$)", re.S)


class _Said:
    """One remembered reply: its stems, its sentences, and which of them ask.

    `played`: its voice went to the client (speak on, audio sent), so it
    could come back through a microphone. A barge-in shows nothing: the
    speech that cut the reply is the transcript being judged, and it may
    be the reply's own echo."""

    def __init__(self, text: str, played: bool = True) -> None:
        self.played = played
        self.stems: list[str] = []
        self.sentences: list[tuple[int, int, bool]] = []  # start, end, a question
        for part in _SENTENCE.findall(text):
            stems = [_stem(w) for w in _words(part)][: _ECHO_MAX_WORDS - len(self.stems)]
            if stems:
                asks = part.rstrip().endswith(("?", "？"))
                self.sentences.append((len(self.stems), len(self.stems) + len(stems), asks))
            self.stems.extend(stems)
        # The last word of this reply heard back after its first words were:
        # the rest of it, heard next as an utterance of its own (a pause split
        # it), is still the reply.
        self.heard_to: int | None = None

    def _sentence(self, i: int) -> tuple[int, int, bool]:
        return next(s for s in self.sentences if s[0] <= i < s[1])

    def _leads(self, hits: list[int]) -> bool:
        taken = set(hits)
        return any(start in taken or start + 1 in taken for start, _, _ in {self._sentence(h) for h in hits})

    def _skips_option(self, i: int, taken: set[int]) -> bool:
        """Word `i` is an "or" left out together with at least one word next to
        it: a side of the choice dropped ("Anna or to"), not only the "or",
        which speech to text often loses from the question coming back."""
        if self.stems[i] != "or" or i in taken:
            return False
        lo = hi = i
        while lo - 1 >= 0 and lo - 1 not in taken:
            lo -= 1
        while hi + 1 < len(self.stems) and hi + 1 not in taken:
            hi += 1
        return hi > lo

    def hear(self, hits: list[int]) -> str | None:
        """`answered`, then remember how far a reply heard from its start got."""
        answer = self.answered(hits)
        if hits and self._leads(hits):
            self.heard_to = hits[-1]
        return answer

    def answered(self, hits: list[int]) -> str | None:
        """How the words heard read as the user answering this reply's question.

        A user who answers picks words out of the question: one side of an
        "or" ("reply to Ben about the meeting on Friday" after "Should I
        reply to Anna or to Ben about the meeting on Friday?"), or the
        question without its first words ("open the Downloads folder and
        sort it by date" after "Should I open the Downloads folder and sort
        it by date?"). The question coming back keeps its first words
        ("Should I", "I can") and every option. So when the reply asked
        something and the sentences the words come from lost their first two
        words, and the words do not go on from where the reply heard back
        from its start stopped:

        - "or": they skip an "or" between the words they cover (English
          only). Only the user picks a side.
        - "tail": they are all the question's own words. That is also what
          the question sounds like coming back with its first words cut, so
          it is the user only when the reply could not have come back
          (`TranscriptEcho.verdict`).

        None: the reply coming back, or no answer to a question.
        """
        if not hits or not any(asks for _, _, asks in self.sentences):
            return None
        if self._leads(hits):
            return None  # "Should I ..." heard: the reply coming back
        if self.heard_to is not None and hits[0] > self.heard_to:
            return None  # the rest of "Should I delete the old invoices" ...
        taken = set(hits)
        if any(self._skips_option(i, taken) for i in range(hits[0], hits[-1])):
            return "or"
        if all(self._sentence(h)[2] for h in hits):
            return "tail"
        return None


class TranscriptEcho:
    """Drops a user transcript that is Freefall's own recent words.

    `note` takes what Freefall said or showed (a Live reply, a say line) and
    anything else known to be playing; `verdict` answers for a final user
    transcript. An utterance with a stop word in it is never an echo, so a
    spoken "stop" always reaches the agent. Pure and clock-injected.
    """

    def __init__(self, window: float = _ECHO_WINDOW_S) -> None:
        self.window = window
        self.recent: list[tuple[float, _Said]] = []

    def clear(self) -> None:
        self.recent.clear()

    def note(self, text: str, now: float, played: bool = True) -> None:
        """Remember `text` as Freefall's own words. `played`: its voice was
        sent to the client (see `_Said`). The default assumes the worst: it
        played."""
        said = _Said(text, played=played)
        if len(said.stems) >= _ECHO_FLOOR_WORDS:
            self.recent.append((now, said))
            del self.recent[:-_ECHO_KEEP]

    def verdict(self, text: str, now: float) -> str:
        """What a final user transcript is. "echo": Freefall's own words coming back; not shown as the user,
        tool calls refused. "tail": words that are all a question Freefall
        just played, its first words lost; shown as the user, but its tool
        calls stay refused, since that is also how the question sounds coming
        back cut. Only a reply whose voice played and that the user did not
        talk over gives "tail": with speak off nothing could come back.
        "user": anything else."""
        self.recent = [(t, w) for t, w in self.recent if now - t <= self.window]
        words = _words(text)
        # The stop check reads the words as heard: "stopped" is not a stop.
        if not words or _says_stop(words):
            return "user"
        heard = [_stem(w) for w in words]
        verdict = "user"
        for _, reply in self.recent:
            said = reply.stems
            if words[0] in _ANSWERS and said[0] != _stem(words[0]):
                continue  # an answer to this reply, not the reply
            need = max(_ECHO_FLOOR_WORDS, min(_ECHO_MIN_WORDS, len(said)))
            hits = _common(heard, said)
            # Every reply hears it, also a short "Should I delete": the rest
            # of that question may come next.
            answer = reply.hear(hits)
            if len(hits) < _ECHO_COVER * len(heard):
                continue
            if answer is None and len(words) >= _ECHO_FLOOR_WORDS and len(hits) >= need:
                verdict = "echo"
            # A tail is held under the echo floor and size too, from 2 words
            # that are all the question's: "delete them" is a whole echo of
            # "Should I delete them?" cut at the front.
            elif (
                answer == "tail"
                and reply.played
                and verdict == "user"
                and (len(words) >= _ECHO_FLOOR_WORDS or _TAIL_FLOOR_WORDS <= len(words) == len(hits))
            ):
                verdict = "tail"
        return verdict

    def is_echo(self, text: str, now: float) -> bool:
        return self.verdict(text, now) == "echo"
