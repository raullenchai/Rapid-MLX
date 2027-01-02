"""Does a transcript read like a finished request? The hands-free semantic end check.

After the VAD's hangover (audio/vad.py, `end_check`), the transcript of the
utterance so far decides whether to end it: people reading or thinking pause
inside a sentence for longer than the hangover, and a recognizer marks where
they are. A text that ends in a comma, a colon, an ellipsis or a word that
only leads into more ("and", "the", "to"; "et", "de", "pour" ...) is not
finished, so listening goes on until more speech or the longest wait.
Anything else is finished, including a text with no punctuation at all (some
recognizers write none): a plain command keeps its fast end.
"""

from __future__ import annotations

import unicodedata

from .utterance import clean_transcript

LEAD_INS = {
    "en": frozenset(
        "a an and the to then of for in on into at with from by or but so if that this my your as than".split()
    ),
    "fr": frozenset(
        "et de du des le la les l' d' un une à au aux pour que qui qu' en dans sur avec mais ou puis par sans "
        "ce cette ces mon ma mes ton ta tes son sa ses leur leurs comme car donc".split()
    ),
}
_OPEN = (",", ";", ":", "...", "…", "-", "—", "–")
_CLOSE = ".!?。！？"


def _last_word(text: str) -> str:
    word = text.split()[-1].lower() if text.split() else ""
    word = word.replace("’", "'")
    if "'" in word and not word.endswith("'"):
        return word.split("'")[0] + "'"  # "l'école" leads in like "l'"
    return "".join(ch for ch in word if ch.isalnum() or ch == "'")


def looks_finished(text: str, lang: str = "") -> bool:
    """True when `text` ends like a finished request; False when it stops mid-way."""
    text = unicodedata.normalize("NFC", clean_transcript(text or "")).strip()
    if not text:
        return False
    if text.endswith(_OPEN):
        return False
    words = LEAD_INS.get((lang or "en")[:2], LEAD_INS["en"]) | LEAD_INS["en"]
    return _last_word(text.rstrip(_CLOSE).strip()) not in words
