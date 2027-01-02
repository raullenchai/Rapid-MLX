"""Why the online decider failed, as a class a person can act on.

When the risk decider fails (a key with no credit left, a refused key, no
network, a timeout), the safety gate scores the line with its local check
instead (safety/gate.py `_ask_risk`). That changes what the user gets, so
Freefall says so, once per session, in plain words (server/session.py
`decider_unavailable`), and the run log and timing record carry the class
(`decider_fallback`). Only the class is ever shown or logged: never the key,
the provider's name or its raw error text.

A refused reply is different: a 4xx other than 408 or a plain 429
(decide/base.py `http_refusal`: a refused key, 401 or 403; no credit left,
402 or a 429 with insufficient_quota) is a MalformedDecision with its HTTP
status, and the gate asks before each action instead of falling back.
`refusal_class` names its cause from that status and `ask_notice` is its
line, also once per session (server/session.py `decider_refused`).
"""

from __future__ import annotations

import asyncio

CREDIT, SIGN_IN, NETWORK, TIMEOUT, SERVICE, OTHER = "credit", "sign-in", "network", "timeout", "service", "other"
# A healthy run still has a few timeouts (one slow answer); every other
# class means the online check is not working for this session.
STEADY = frozenset({TIMEOUT})

# Words in a refused reply that mean the account is out of money, whatever the status.
_CREDIT_WORDS = ("insufficient_quota", "insufficient quota", "quota", "credit", "billing", "payment required")
_SIGN_IN_WORDS = ("api key", "api_key", "unauthorized", "invalid key", "incorrect api key", "authentication")

_WHY = {
    CREDIT: "its account has no credit left",
    SIGN_IN: "its sign-in was refused",
    NETWORK: "it could not be reached",
    TIMEOUT: "it did not answer in time",
    SERVICE: "its service is failing",
    OTHER: "it failed",
}


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    response = getattr(exc, "response", None)  # httpx.HTTPStatusError
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _text(exc: BaseException) -> str:
    try:
        return str(exc).lower()
    except Exception:  # noqa: BLE001 - an exception whose own text fails: no words, the class still comes
        return ""


def failure_class(exc: BaseException) -> str:
    """credit, sign-in, network, timeout, service or other, from the exception alone."""
    import httpx

    status = _status(exc)
    text = _text(exc)
    try:  # httpx.HTTPStatusError: the reply body says insufficient_quota
        body = getattr(getattr(exc, "response", None), "text", "")
    except Exception:  # noqa: BLE001 - a streamed reply not read yet
        body = ""
    if isinstance(body, str):
        text += " " + body[:2000].lower()
    if status == 402 or (status in (403, 429) and any(w in text for w in _CREDIT_WORDS)):
        return CREDIT
    if status in (401, 403) or (status is None and any(w in text for w in _SIGN_IN_WORDS)):
        return SIGN_IN
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
        return TIMEOUT
    if isinstance(exc, (httpx.TransportError, ConnectionError, OSError)):
        return NETWORK
    if status is not None and (status == 429 or status >= 500):
        return SERVICE
    return OTHER


def refusal_class(exc: BaseException) -> str | None:
    """credit, sign-in or other for a decider that refused the request (a
    MalformedDecision with an HTTP status, decide/base.py `http_refusal`);
    None for a reply that came back but could not be read (no status)."""
    status = _status(exc)
    if status is None or status < 400:
        return None
    if status == 402 or "no credit left" in _text(exc):
        return CREDIT
    if status in (401, 403):
        return SIGN_IN
    return OTHER


_ASK = {
    CREDIT: "The online safety check's account has no credit left",
    SIGN_IN: "The online safety check refused its key",
    OTHER: "The online safety check refused the request",
}


def ask_notice(cls: str) -> str:
    """The one line the user sees, the first time the decider refuses in a
    session: the gate now asks before each action."""
    return f"{_ASK.get(cls, _ASK[OTHER])}, so Freefall asks before each action."


def notice(cls: str) -> str:
    """The one line the user sees, the first time the decider fails in a session."""
    return (
        f"The online safety check is unavailable ({_WHY.get(cls, _WHY[OTHER])}), "
        "so Freefall is using its local safety check instead."
    )
