# SPDX-License-Identifier: Apache-2.0
"""Local HTTP server boundaries against drive-by browser access and rebinding."""

from __future__ import annotations

import logging
import os
import re
from urllib.parse import urlsplit

from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .lan_inference import is_loopback_peer

_configured_hosts: list[str] | None = None


DEFAULT_TRUSTED_HOSTS = ("localhost", "127.0.0.1", "[::1]", "*.localhost")
# Closed set of URL hostname spellings; do not expand via DNS or IP ranges.
_LOOPBACK_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")

_EXTENSION_UUID_HOST = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
EXTENSION_ORIGIN_PATTERNS = {
    "chrome-extension://*": r"chrome-extension://[a-p]{32}",
    "moz-extension://*": f"moz-extension://{_EXTENSION_UUID_HOST}",
    "safari-web-extension://*": f"safari-web-extension://{_EXTENSION_UUID_HOST}",
}


def extension_origin_regex(origins: list[str]) -> str | None:
    """Compile only supported scheme wildcards, never operator-supplied regex."""
    patterns = [
        pattern
        for entry, pattern in EXTENSION_ORIGIN_PATTERNS.items()
        if entry in origins
    ]
    return "(?:" + "|".join(patterns) + ")" if patterns else None


def resolve_trusted_hosts(cli_hosts: list[str] | None = None) -> list[str]:
    """Extend the loopback defaults with CLI hosts, or env hosts if CLI is absent."""
    entries = (
        cli_hosts
        if cli_hosts is not None
        else [os.environ.get("RAPID_MLX_TRUSTED_HOSTS", "")]
    )
    hosts = [
        part.strip().lower()
        for entry in entries
        for part in entry.split(",")
        if part.strip()
    ]
    return list(dict.fromkeys((*DEFAULT_TRUSTED_HOSTS, *hosts)))


def _authority(value: str, scheme: str) -> tuple[str, int] | None:
    """Parse an HTTP authority without confusing IPv6 colons with the port."""
    try:
        if (
            not value
            or any(c in value for c in "/\\?#@,")
            or any(ord(c) <= 32 or ord(c) == 127 for c in value)
        ):
            return None
        if value.startswith("["):
            closing = value.find("]")
            if closing < 0:
                return None
            suffix = value[closing + 1 :]
            if suffix and (
                not suffix.startswith(":")
                or not suffix[1:].isascii()
                or not suffix[1:].isdigit()
            ):
                return None
        elif ":" in value:
            if (
                value.count(":") != 1
                or not value.rsplit(":", 1)[1].isascii()
                or not value.rsplit(":", 1)[1].isdigit()
            ):
                return None
        parsed = urlsplit(f"{scheme}://{value}")
        if parsed.hostname is None:
            return None
        return parsed.hostname.lower(), (
            parsed.port
            if parsed.port is not None
            else (443 if scheme == "https" else 80)
        )
    except ValueError:
        return None


class BrowserSecurityMiddleware:
    """Reject untrusted Hosts and foreign Origins that are not listed before dispatch.

    Host policy applies even to probes and preflights; authenticated LAN mode
    exempts non-loopback peers from hostname matching. Origin checking additionally
    prevents simple cross-origin POSTs from mutating state without a preflight.
    Native clients omit Origin; same-origin browser clients remain supported.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        hosts: list[str] | None = None,
        deny_cross_origin: bool = False,
        allowed_origins: list[str] | None = None,
    ) -> None:
        self.app = app
        self.hosts = hosts
        self.deny_cross_origin = deny_cross_origin
        self.allowed_origins = frozenset(allowed_origins or ())
        self.allowed_origin_regex = extension_origin_regex(allowed_origins or [])
        self.lan_inference_only = os.environ.get("RAPID_MLX_LAN_INFERENCE_ONLY") == "1"

    def _leave_to_cors(self, scope: Scope, origins: list[str]) -> bool:
        """Whether the CORS middleware behind this one should decide."""
        if not self.allowed_origins:
            return False
        # A preflight runs no route; CORS answers it without granting access.
        if scope.get("method") == "OPTIONS" and any(
            k.lower() == b"access-control-request-method"
            for k, _ in scope.get("headers", [])
        ):
            return True
        return len(origins) == 1 and (
            origins[0] in self.allowed_origins
            or (
                self.allowed_origin_regex is not None
                and re.fullmatch(self.allowed_origin_regex, origins[0]) is not None
            )
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        # No route has control characters in its path, but some router versions
        # match "/path\n" as "/path" while path-based guards compare exactly.
        if _CONTROL_CHARACTERS.search(scope.get("path") or ""):
            await self._refuse(scope, receive, send, 400, "Invalid request path")
            return
        headers = scope.get("headers", [])
        host_values = [v.decode("latin-1") for k, v in headers if k.lower() == b"host"]
        raw_scheme = scope.get("scheme") or "http"
        scheme = {"ws": "http", "wss": "https"}.get(raw_scheme, raw_scheme)
        authority = (
            _authority(host_values[0], scheme) if len(host_values) == 1 else None
        )
        allowed = authority is not None
        # Remote LAN requests are guarded by mandatory auth and the inference
        # allowlist. Local peers still need Host checks against DNS rebinding,
        # including when the operator supplies an explicit host policy.
        remote_lan = self.lan_inference_only and not is_loopback_peer(
            scope.get("client")
        )
        if authority is not None and self.hosts is not None and not remote_lan:
            hostname = authority[0]
            allowed = any(
                pattern == "*"
                or hostname == pattern.strip("[]")
                or (pattern.startswith("*.") and hostname.endswith(pattern[1:]))
                for pattern in self.hosts
            )
        status = 400 if not allowed else None
        if allowed and self.deny_cross_origin:
            origins = [
                v.decode("latin-1") for k, v in headers if k.lower() == b"origin"
            ]
            if origins and not self._leave_to_cors(scope, origins):
                origin = origins[0]
                prefix = f"{scheme}://"
                origin_authority = (
                    _authority(origin[len(prefix) :], scheme)
                    if origin.startswith(prefix)
                    else None
                )
                if (
                    len(origins) != 1
                    or not origin.startswith(prefix)
                    or (
                        origin_authority != authority
                        and not (
                            origin_authority is not None
                            and authority is not None
                            and authority[0] in _LOOPBACK_HOSTNAMES
                            and origin_authority[0] in _LOOPBACK_HOSTNAMES
                            and origin_authority[1] == authority[1]
                        )
                    )
                ):
                    status = 403
        if status is not None:
            message = "Cross-origin requests disabled"
            if self.allowed_origins:
                message = "Origin is not listed in --cors-origins"
            if status == 400:
                hostname = "<invalid>"
                if authority is not None:
                    candidate = authority[0]
                    if len(candidate) <= 253 and (
                        re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9.])?", candidate)
                        or re.fullmatch(r"[0-9a-f:]+", candidate)
                    ):
                        hostname = candidate
                message = (
                    f"Invalid host header: {hostname}. "
                    "Configure --trusted-hosts <name> to allow this hostname."
                )
                logging.getLogger(__name__).warning(message)
            await self._refuse(scope, receive, send, status, message)
            return
        await self.app(scope, receive, send)

    @staticmethod
    async def _refuse(
        scope: Scope, receive: Receive, send: Send, status: int, message: str
    ) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await PlainTextResponse(message, status_code=status)(scope, receive, send)


def install_browser_security(
    app, *, origins: list[str], hosts: list[str] | None = None
) -> None:
    app.add_middleware(
        BrowserSecurityMiddleware,
        hosts=(
            resolve_trusted_hosts(hosts)
            if hosts is not None
            else (_configured_hosts or resolve_trusted_hosts())
        ),
        deny_cross_origin="*" not in origins,
        allowed_origins=origins,
    )
