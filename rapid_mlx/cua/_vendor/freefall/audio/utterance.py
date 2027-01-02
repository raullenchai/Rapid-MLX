"""What a push-to-talk recording asks for, before anything is planned.

  heard_speech(pcm, rate)   False for silence: nothing is transcribed (or sent
                            to a cloud speech service) for a recording without
                            a single loud enough moment
  clean_transcript(text)    drops the non-speech tags speech-to-text writes for
                            noise ("[BLANK_AUDIO]", "(coughing)", "[gunshot]", "♪")
  is_stop(text)             True when the whole utterance is a stop word
                            ("stop", "arrête", "توقف" ...): the session stops
                            the running task instead of starting a new one

Stop words are whole utterances only, so "stop the timer" stays a task.
"""

from __future__ import annotations

import re
import unicodedata

from .vad import rms_dbfs

# Quieter than this in every 30 ms window: digital or near silence. Far below
# speech from any microphone (about -40 to -15 dBFS), so a quiet speaker
# still gets through; a noisy room does too and is left to the transcript check.
SILENCE_DBFS = -55.0
_WINDOW_S = 0.03


def heard_speech(pcm: bytes, rate: int) -> bool:
    step = max(2, int(rate * _WINDOW_S) * 2)
    return any(rms_dbfs(pcm[i : i + step]) > SILENCE_DBFS for i in range(0, len(pcm), step))


# A recognizer writes what it did not hear as words in brackets: [BLANK_AUDIO],
# [ Silence ], (coughs), (upbeat music), *laughs*, ♪ ... ♪, and the fullwidth
# brackets Japanese and Chinese engines use.
_TAGS = re.compile(r"\[[^\]]*\]|\([^)]*\)|（[^）]*）|［[^］]*］|【[^】]*】|\*[^*]*\*|[♪♫]+")

# The words those annotations are made of. Everything else in brackets is
# something the user said: "search for (2024) revenue" and "translate (hello)"
# used to lose the bracketed part, which changes the request the planner gets.
# A group is dropped only when it names non-speech, and a group with a digit
# ("(2)", "(2024)") is kept whatever else it says. Anything this list does not
# know is kept: an annotation the planner reads is noise it can ignore, a word
# dropped here is a word the user said.
_TAG_WORDS = frozenset(
    {
        "blank",
        "audio",
        "silence",
        "silent",
        "pause",
        "noise",
        "noises",
        "music",
        "laughs",
        "laughing",
        "laughter",
        "cough",
        "coughs",
        "coughing",
        "sigh",
        "sighs",
        "sighing",
        "applause",
        "clapping",
        "claps",
        "beep",
        "beeps",
        "static",
        "gunshot",
        "gunshots",
        "rustling",
        "shuffling",
        "unintelligible",
        "inaudible",
        "indistinct",
        "mumbling",
        "humming",
        "singing",
        "breathing",
        "typing",
        "ringing",
        "barking",
        # the fullwidth forms (the same tags in Japanese and Chinese engines)
        "音楽",
        "雑音",
        "拍手",
        "無音",
        "咳",
        "笑い",
    }
)
_WORD = re.compile(r"[^\W_]+")  # a word, and BLANK_AUDIO as two


def _drop_tag(m: re.Match) -> str:
    """What a bracketed group becomes: " " when it is an annotation, else itself."""
    text = m.group(0)
    words = _WORD.findall(text)
    if not words or any(ch.isdigit() for ch in text):
        return " " if not words else text
    return " " if any(w.lower() in _TAG_WORDS for w in words) else text


def clean_transcript(text: str) -> str:
    """The spoken words only; "" when the transcript holds nothing but noise tags.

    Whether there is speech at all is decided with every bracketed group
    removed, as before: "(chuckles)", "[SOUND]" or "(2)" alone is not a
    request, whatever the group says. Only when there are spoken words outside
    the groups are the dictated groups kept beside them ("translate (hello)").
    """
    text = text or ""
    if not any(unicodedata.category(ch)[0] in "LN" for ch in _TAGS.sub(" ", text)):
        return ""
    return " ".join(_TAGS.sub(_drop_tag, text).split())


def _norm(text: str) -> str:
    """Lower case, no punctuation except ' and -, no combining marks (Arabic
    short vowels, decomposed accents), single spaces."""
    s = unicodedata.normalize("NFD", text.replace("’", "'").lower())
    s = "".join(
        " " if unicodedata.category(ch)[0] == "P" and ch not in "'-" else ch
        for ch in s
        if unicodedata.category(ch) != "Mn"
    )
    return " ".join(s.split()).strip(" '-")


_STOP_WORDS = {
    # English
    "stop",
    "stop it",
    "stop now",
    "stop that",
    "stop stop",
    "cancel",
    "cancel that",
    "cancel it",
    "abort",
    "halt",
    "never mind",
    "nevermind",
    "freeze",
    # French
    "arrête",
    "arrete",
    "arrêtez",
    "arretez",
    "arrête-toi",
    "arrête toi",
    "arrête ça",
    "stoppe",
    "annule",
    "annuler",
    # Spanish, Portuguese
    "para",
    "pare",
    "detente",
    "alto",
    "cancela",
    "basta",
    "parar",
    # German
    "stopp",
    "abbrechen",
    "aufhören",
    "hör auf",
    # Arabic (with and without the article and hamza forms)
    "توقف",
    "وقف",
    "قف",
    "أوقف",
    "اوقف",
    "كفى",
    "إلغاء",
    "الغاء",
    "ألغ",
    "الغ",
    # Hindi, Chinese, Japanese, Korean
    "रुको",
    "बंद करो",
    "रुक जाओ",
    "停",
    "停止",
    "停下",
    "别动",
    "取消",
    "止めて",
    "やめて",
    "ストップ",
    "止まれ",
    "멈춰",
    "그만",
    "정지",
    # Czech ("Prestan" without the accents matches too: _norm drops them)
    "zastav",
    "zastav se",
    "přestaň",
    # Russian
    "стоп",
    "остановись",
    "хватит",
    "отмена",
}
_STOP_WORDS = {_norm(w) for w in _STOP_WORDS}
_POLITE = r"hey|ok|okay|please|freefall|s'il te plait|por favor|bitte|من فضلك"
_LEAD = re.compile(rf"^(?:(?:{_POLITE})\s+)+")
_TRAIL = re.compile(rf"(?:\s+(?:{_POLITE}))+$")

# The ASCII-only brackets the stop check removed before the fullwidth ones were
# added to _TAGS. A fullwidth group such as "（停止）" or "【停止】" is a stop under
# this clean, and a stop must never be lost by a wider tag list.
_ASCII_TAGS = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫]+")


def _ascii_clean(text: str) -> str:
    words = _ASCII_TAGS.sub(" ", text or "")
    if not any(unicodedata.category(ch)[0] in "LN" for ch in words):
        return ""
    return " ".join(words.split())


def _is_stop_words(cleaned: str) -> bool:
    s = _norm(cleaned)
    s = _TRAIL.sub("", _LEAD.sub("", s)).strip()
    if s in _STOP_WORDS:
        return True
    # "stop, stop" / "arrête arrête"
    parts = s.split()
    return len(parts) in (2, 3) and len(set(parts)) == 1 and parts[0] in _STOP_WORDS


def is_stop(text: str) -> bool:
    # Every bracketed group is removed before matching, dictated or not:
    # "(clears throat) Stop." and "stop (2)" are a stop, and a running task
    # must not go on acting after the person said it. The text is also checked
    # with only ASCII brackets removed, so a fullwidth "（停止）" still stops.
    return _is_stop_words(_TAGS.sub(" ", clean_transcript(text))) or _is_stop_words(_ascii_clean(text))
