"""Cloud turns: one fixed service, a key per turn, and only tools that stay off this Mac."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

import httpx
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

CLOUD_DOMAIN = "quicksilverpro.io"


def cloud_url(value: str) -> str | None:
    """Normalize the service's address, or ``None`` for anything that is not it."""
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        return None
    host = url.hostname or ""
    if (
        url.scheme != "https"
        or not (host == CLOUD_DOMAIN or host.endswith("." + CLOUD_DOMAIN))
        or port not in (None, 443)
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or url.path.rstrip("/") != "/v1"
    ):
        return None
    return f"https://{host}/v1"


def is_cloud(value: str) -> bool:
    return cloud_url(value) is not None


def cloud_http_client() -> httpx.AsyncClient:
    async def anonymous(request: httpx.Request) -> None:
        # The SDK describes this computer in headers the service has no use for.
        for name in [n for n in request.headers if n.startswith("x-stainless-")]:
            del request.headers[name]

    # The system proxy is used, as by the rest of the app: some networks reach
    # the service no other way, and TLS still ends at the service.
    return httpx.AsyncClient(
        timeout=httpx.Timeout(180, connect=10),
        follow_redirects=False,
        event_hooks={"request": [anonymous]},
    )


def _service_code(error: BaseException) -> str | None:
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        nested = body.get("error")
        code = (nested if isinstance(nested, dict) else body).get("code")
        if isinstance(code, str):
            return code
    return None


def local_error_code(error: BaseException) -> str | None:
    """Name a model server's failure, so a client can say what would help."""
    code = _service_code(error)
    if code and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
        return code
    if isinstance(error, httpx.HTTPError) or (
        isinstance(error, ModelAPIError) and not isinstance(error, ModelHTTPError)
    ):
        return "model_unreachable"
    return None


def cloud_error_code(error: BaseException) -> str | None:
    """Say what the person can do about a failed cloud request.

    ``None`` means the failure did not come from the service.
    """
    if isinstance(error, httpx.HTTPError):
        return "cloud_unavailable"
    if not isinstance(error, ModelAPIError):
        return None
    status = error.status_code if isinstance(error, ModelHTTPError) else 0
    code = _service_code(error)
    if code == "model_not_unlocked":
        return "cloud_needs_added_credit"
    if status == 402 or code == "insufficient_quota":
        return "cloud_out_of_credit"
    if status == 401 or code in {"invalid_api_key", "model_not_allowed_for_key"}:
        # Inside an answer a new key cannot continue it.
        return "cloud_unavailable" if error.in_stream else "cloud_key_rejected"
    if status == 429 or code in {"rate_limit_exceeded", "model_at_capacity"}:
        return "cloud_busy"
    if code == "model_not_found":
        return "cloud_model_unavailable"
    if status == 0 or status >= 500:
        return "cloud_unavailable"
    return "cloud_refused"
