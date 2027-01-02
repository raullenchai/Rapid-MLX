"""Scrub credentials from text before it is shown or logged.

Provider gateways sometimes echo the request back in an error: the key in a
`?key=` query, an `Authorization: Bearer ...` header, or the raw key in a
message. `redact` replaces every configured key value (the env vars the brain
reads keys from) and common token shapes with `[redacted]`, and keeps the rest
(status codes, error types, plain messages) so errors stay useful.
"""

from __future__ import annotations

import io
import logging
import os
import re
import sys
from typing import Any, TextIO

MARK = "[redacted]"

# Env var names that hold keys, beyond the defaults in config.DEFAULT_KEY_ENVS.
# Config.set_key_env adds names chosen with --key-env or a config file.
_extra_envs: set[str] = set()
_SECRET_SUFFIXES = ("_API_KEY", "_KEY", "_TOKEN", "_SECRET")
_MIN_SECRET_LEN = 8  # shorter values are not keys and would scrub ordinary words

# Auth schemes beyond Bearer/Basic (compat gateways echo these back): after
# `Authorization:` the token is the word AFTER the scheme, not the scheme itself.
_AUTH_SCHEMES = (
    r"(?:Token|ApiKey|API-Key|OAuth|Digest|Negotiate|Hawk|Mutual|HOBA"
    r"|MAC|HMAC|AWS4-HMAC-SHA256|SCRAM-SHA-[0-9]+)"
)
# redact() looks at this much of a text and drops the rest: errors are cut to
# a few hundred characters by every caller, and a provider's whole error body
# must not cost the brain seconds.
MAX_SCAN = 64 * 1024
_TOKEN = re.compile(r"\S+")


def _scrub_url_credentials(match: re.Match[str]) -> str:
    """user:password@ in a URL (a proxy URL in a connection error). The
    password may hold "/" or "@", so scrub from the first :// to the last "@"
    of the whitespace-free token; the host and port after it stay readable.
    find/rfind keep this linear (the regex ://\\S*@ was quadratic)."""
    token = match.group(0)
    start = token.find("://")
    if start < 0:
        return token
    at = token.rfind("@")
    if at < start + 3:
        return token
    return token[:start] + "://" + MARK + token[at:]


# A quote around a header name or its value: JSON writes `"`, a Python dict
# repr (an httpx or requests error quoting the headers it sent) writes `'`.
_Q = "[\"']?"

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Authorization: Bearer <token>, Basic <token>
    (re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=\-]{6,}", re.I), r"\1 " + MARK),
    # Authorization: <scheme> <token> — scrub the token, keep the scheme word, so
    # the value pattern below cannot eat the scheme and leave the token plain.
    (
        re.compile(r"(authorization" + _Q + r"\s*[:=]\s*" + _Q + _AUTH_SCHEMES + r"\s+)[^\s\"',;&}]{6,}", re.I),
        r"\1" + MARK,
    ),
    # Authorization: a scheme not listed above. An unknown scheme cannot be
    # told apart from the token, so nothing of the value survives (checking
    # only the first word let a long scheme be eaten and its token stay).
    (
        re.compile(
            r"(authorization" + _Q + r"\s*[:=]\s*" + _Q + ")"
            # The quote in the lookahead: without it the match backs off the
            # opening quote and scrubs the space before a known scheme.
            r"(?!\s*" + _Q + r"\s*(?:(?:Bearer|Basic)|" + _AUTH_SCHEMES + r")\b)[^\r\n\"']+",
            re.I,
        ),
        r"\1" + MARK,
    ),
    # ?key=... &api_key=... &access_token=..., and the signature of a signed
    # URL (?sig=... in Azure SAS, X-Amz-Signature / X-Goog-Signature): anyone
    # holding a signed URL can use it until it expires.
    (
        re.compile(
            r"([?&;](?:key|api[_-]?key|apikey|access[_-]?token|token|secret|sig|signature"
            r"|x-amz-signature|x-amz-security-token|x-amz-credential|x-goog-signature|x-goog-credential)=)"
            r"[^&\s\"'<>]+",
            re.I,
        ),
        r"\1" + MARK,
    ),
    # api-key: ..., x-api-key=..., "api_key": "...", Authorization: <raw token>
    (
        re.compile(
            r"((?:x-goog-api-key|x-api-key|api[_-]?key|access[_-]?token|authorization)" + _Q + r"\s*[:=]\s*" + _Q + ")"
            r"(?!Bearer\b|Basic\b|" + _AUTH_SCHEMES + r"\b)[^\s\"',;&}]{6,}",
            re.I,
        ),
        r"\1" + MARK,
    ),
    # Signature=... outside a query (AWS SigV4 "Authorization: ... Signature=<hex>"
    # quoted in a message), and Azure connection-string secrets: AccountKey=,
    # SharedAccessKey=, SharedAccessSignature=. Base64 values hold "/", "+" and
    # "=", so the value runs to the next separator, not the next non-word.
    (
        re.compile(
            # "=", or ":" after a quoted name (a dict repr or JSON key): a bare
            # "signature: expected ..." is a sentence, not a secret.
            r"(\b(?:signature|accountkey|sharedaccesskey|sharedaccesssignature)"
            r"(?:" + _Q + r"\s*=|[\"']\s*:)\s*" + _Q + r")[^\s\"',;&}]{6,}",
            re.I,
        ),
        r"\1" + MARK,
    ),
    # OpenAI, OpenRouter, Anthropic, DashScope style: sk-..., sk-or-v1-..., sk-ant-...
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), MARK),
    # Slack tokens: xoxb- (bot), xoxp- (user), xoxa-, xoxo-, xoxs-, xoxr-
    (re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{8,}"), MARK),
    # Vercel AI Gateway keys
    (re.compile(r"\bvck_[A-Za-z0-9_\-]{16,}"), MARK),
    # Google API keys
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), MARK),
    # JWTs: three base64url segments, the first carrying the {"alg"... header (eyJ...)
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}"), MARK),
    # Tokens a tool or connector error can quote, each told apart by its vendor
    # prefix and a long body; a bare prefix ("npm", "pypi-server") stays. Every
    # pattern is a literal then one character class, so matching stays linear.
    # GitHub: ghp_ (classic PAT), gho_ (OAuth), ghu_, ghs_, ghr_; github_pat_ (fine-grained)
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}"), MARK),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}"), MARK),
    # Google OAuth client secrets
    (re.compile(r"\bGOCSPX-[A-Za-z0-9_\-]{24,}"), MARK),
    # AWS access key ids: AKIA (long-lived), ASIA (temporary, STS)
    (re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), MARK),
    # GitLab personal access tokens
    (re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}"), MARK),
    # npm access tokens
    (re.compile(r"\bnpm_[A-Za-z0-9]{36,}"), MARK),
    # PyPI API tokens (a macaroon, well over a hundred characters)
    (re.compile(r"\bpypi-[A-Za-z0-9_\-]{40,}"), MARK),
    # Docker Hub personal and organization access tokens
    (re.compile(r"\bdckr_(?:pat|oat)_[A-Za-z0-9_\-]{24,}"), MARK),
]


def remember_env(name: str) -> None:
    """Treat env var `name` as holding a secret from now on."""
    if name:
        _extra_envs.add(name)


def _secret_env_names() -> set[str]:
    from .config import DEFAULT_KEY_ENVS

    names = {n for envs in DEFAULT_KEY_ENVS.values() for n in envs} | _extra_envs
    names |= {k for k in os.environ if k.upper().endswith(_SECRET_SUFFIXES)}
    return names


def configured_secrets() -> list[str]:
    """Values of every key env var that is set, longest first.

    A pasted key often carries a stray space or newline. Errors show such a
    value escaped (`b' AQ...\\n'`), where the raw value no longer matches, so
    the trimmed value is scrubbed too. A key quoted in a URL is percent-encoded
    (`+`, `/`, `=` in a base64 key), so that form is scrubbed as well."""
    from urllib.parse import quote

    values: set[str] = set()
    for name in _secret_env_names():
        value = os.environ.get(name, "")
        for v in (value, value.strip()):
            values.add(v)
            values.add(quote(v, safe=""))
    return sorted((v for v in values if len(v) >= _MIN_SECRET_LEN), key=len, reverse=True)


def proxy_passwords() -> list[str]:
    """Passwords in the proxies this process would use (the *_PROXY env vars,
    else the macOS system setting), raw and percent-decoded, so an error that
    quotes one outside a URL is still scrubbed."""
    import urllib.request
    from urllib.parse import unquote, urlsplit

    try:
        proxies = urllib.request.getproxies()
    except Exception:
        return []
    out: set[str] = set()
    for url in proxies.values():
        try:
            password = urlsplit(url if "://" in url else f"//{url}").password
        except ValueError:
            continue
        if password:
            out |= {password, unquote(password)}
    return sorted(out)


def _secret_values(extra: tuple[str, ...] | list[str] = ()) -> list[str]:
    # Longest first across ALL sources: replacing a short prefix value first
    # would leave the tail of a longer secret it prefixes visible.
    candidates = (*proxy_passwords(), *extra)
    return sorted(
        {*configured_secrets(), *(v for v in candidates if v and len(v) >= _MIN_SECRET_LEN)}, key=len, reverse=True
    )


# A key cut short: at least this many of its first (or last) characters.
_CUT_LEN = 12
_KEY_SHAPED = re.compile(r"(?=.*[0-9])(?=.*[A-Za-z])[A-Za-z0-9._~+/=\-]{16,}")


def _scrub_cut(text: str, value: str) -> str:
    """A secret cut short by a caller that truncated before scrubbing: its
    first (or last) _CUT_LEN characters and as many more as match. Only for
    key-shaped values, so a path in a *_KEY variable does not scrub every
    path that shares its first characters."""
    n = _CUT_LEN
    head, tail = value[:n], value[-n:]
    i = text.find(head)
    while i >= 0:
        j = i + n
        while j < len(text) and j - i < len(value) and text[j] == value[j - i]:
            j += 1
        text = text[:i] + MARK + text[j:]
        i = text.find(head, i + len(MARK))
    i = text.find(tail)
    while i >= 0:
        j = i  # start of the run that matches the end of `value`
        k = len(value) - n - 1
        while j > 0 and k >= 0 and text[j - 1] == value[k]:
            j, k = j - 1, k - 1
        text = text[:j] + MARK + text[i + n :]
        i = text.find(tail, j + len(MARK))
    return text


def _scrub(text: str, values: list[str], *, keep_tail: bool = False, lowered: list[str] | None = None) -> str:
    """`lowered`: `values` lowercased, when the caller scrubs many strings
    with the same values."""
    if not text:
        return text
    rest = ""
    if len(text) > MAX_SCAN:
        text, rest = text[:MAX_SCAN], (text[MAX_SCAN:] if keep_tail else "")
    # Any case: a spec or name is often lowercased before it is quoted back
    # (`unknown provider vendor 'aq.zq7...'`). Each text is lowercased once,
    # and again only after a replacement: a long tail (a screenshot in a run
    # log record) is not lowercased once per secret.
    folded = text.lower()
    rest_folded = rest.lower() if rest else ""
    for value, low in zip(values, lowered if lowered is not None else [v.lower() for v in values]):
        if low in folded:
            text = re.sub(re.escape(value), MARK, text, flags=re.I)
            folded = text.lower()
        if rest and low in rest_folded:
            rest = re.sub(re.escape(value), MARK, rest, flags=re.I)
            rest_folded = rest.lower()
    for value in values:
        if (value[:_CUT_LEN] in text or value[-_CUT_LEN:] in text) and _KEY_SHAPED.fullmatch(value):
            text = _scrub_cut(text, value)
    if "://" in text:
        text = _TOKEN.sub(_scrub_url_credentials, text)
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    return text + rest


def redact(text: str, extra: tuple[str, ...] | list[str] = ()) -> str:
    """`text` with configured key values (in any case, trimmed,
    percent-encoded or cut short), the passwords of the proxies in use,
    `extra` values, URL credentials and token shapes scrubbed. Only the first
    MAX_SCAN characters are kept."""
    if not text:
        return text
    return _scrub(text, _secret_values(extra))


def redact_value(value: Any, extra: tuple[str, ...] | list[str] = ()) -> Any:
    """`value` (a JSON-like dict, list or string) with every string in it,
    keys included, scrubbed like `redact`. Nothing is cut: a string longer
    than MAX_SCAN keeps its tail, where only the configured values are
    replaced. For records written to the run log, the task history and the
    client: scrubbing each string, not the dumped JSON, keeps the JSON valid
    and matches a key however JSON would escape it."""
    # The secret values are read once per call, and only when there is a
    # string to scrub: reading them looks up the proxy settings.
    found: list[tuple[list[str], list[str]]] = []

    def scrub(s: str) -> str:
        if not s:
            return s
        if not found:
            values = _secret_values(extra)
            found.append((values, [v.lower() for v in values]))
        values, lowered = found[0]
        return _scrub(s, values, keep_tail=True, lowered=lowered)

    def walk(v: Any) -> Any:
        if isinstance(v, str):
            return scrub(v)
        if isinstance(v, dict):
            return {walk(k) if isinstance(k, str) else k: walk(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [walk(x) for x in v]
        if isinstance(v, BaseException):
            return scrub(f"{type(v).__name__}: {v}")
        return v

    return walk(value)


class RedactingStream(io.TextIOBase):
    """A text stream (stdout, stderr) that scrubs every write: prints, the
    CLI's output, warnings and tracebacks of uncaught exceptions included.
    `buffer` and the rest are the wrapped stream's, so binary protocols
    (the MCP stdio server) pass through untouched."""

    def __init__(self, stream: TextIO):
        self._stream = stream

    def write(self, s: str) -> int:
        self._stream.write(redact_value(s) if s else s)
        return len(s)

    def flush(self) -> None:
        if not getattr(self._stream, "closed", False):
            self._stream.flush()

    def close(self) -> None:
        """Leaves the wrapped stream open: it is not ours (a test harness
        swaps and closes stdout under us)."""

    def isatty(self) -> bool:
        return self._stream.isatty()

    def fileno(self) -> int:
        return self._stream.fileno()

    def writable(self) -> bool:
        return True

    @property
    def encoding(self):  # type: ignore[override]
        return getattr(self._stream, "encoding", "utf-8")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class RedactingFilter(logging.Filter):
    """Scrubs a log record's message and traceback before any handler
    formats it."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            msg = str(record.msg)
        record.msg, record.args = redact_value(msg), ()
        if record.exc_info and record.exc_info[1] is not None:
            import traceback

            # exc_info stays for filters that look at the exception; handlers
            # print exc_text when it is set instead of formatting it again.
            record.exc_text = redact_value("".join(traceback.format_exception(*record.exc_info)).rstrip("\n"))
        if record.stack_info:
            record.stack_info = redact_value(record.stack_info)
        return True


def install_output_redaction() -> None:
    """Scrub everything this process prints or logs: wrap stdout and stderr
    and put a RedactingFilter on every record (a logger's own handler is
    reached through the record factory)."""
    if not isinstance(sys.stdout, RedactingStream) and sys.stdout is not None:
        sys.stdout = RedactingStream(sys.stdout)  # type: ignore[assignment]
    if not isinstance(sys.stderr, RedactingStream) and sys.stderr is not None:
        sys.stderr = RedactingStream(sys.stderr)  # type: ignore[assignment]
    factory = logging.getLogRecordFactory()
    if getattr(factory, "_redacting", False):
        return
    scrub = RedactingFilter()

    def make_record(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = factory(*args, **kwargs)
        scrub.filter(record)
        return record

    make_record._redacting = True  # type: ignore[attr-defined]
    logging.setLogRecordFactory(make_record)


def describe_error(exc: BaseException, limit: int = 300, *, with_type: bool = True) -> str:
    """`Type: message` of any exception, scrubbed, then cut to `limit`.

    Not only ProviderError: the HTTP stack raises its own errors (an illegal
    header value quotes the key itself) before a request is even sent.
    Scrubbing happens before cutting, so a key cut in half cannot slip past."""
    text = f"{type(exc).__name__}: {exc}" if with_type else str(exc)
    return redact(text)[:limit]


# A run of key characters, or one with a "****" mask in it (a server echoing
# part of a key: "gsk_ab12****************wxyz"). "+", "/" and "=" belong to
# the run too: a base64 secret (an Azure AccountKey, an AWS secret key) must be
# scrubbed whole, not in pieces around each "/" with half of it left visible.
_KEYISH_RUN = re.compile(r"(?<![A-Za-z0-9_\-*+/=])[A-Za-z0-9_\-*+/=]{12,}(?![A-Za-z0-9_\-*+/=])")
_LONG_PIECE = 16  # a key's random part; model ids, UUIDs and dates split shorter
_BASE64_MIN = 20  # alphanumerics in a base64 secret (AWS: 40, Azure AccountKey: 86)

# Ids a user quotes to a provider's support: never secrets, always kept.
# OpenAI and Anthropic request ids (req_...), OpenRouter generation ids (gen-...).
_SUPPORT_ID = re.compile(r"(?:req_|gen-)[A-Za-z0-9]", re.I)
# A value right after one of these labels is a request or trace id (cf-ray
# "8f1a2b3c4d5e6f70-CDG", a 32-hex trace id), however random it looks.
_ID_LABEL = re.compile(
    r"\b(?:request[\s_-]?id|cf[\s_-]?ray|trace[\s_-]?id|trace|correlation[\s_-]?id)"
    r"[\"']?\s*(?:[:=]|is)?\s*[\"'`(]?\s*$",
    re.I,
)


def _looks_random(piece: str) -> bool:
    """A piece of a token (between "-", "_" and "*") that looks like the random
    part of a key: long, letters and digits mixed, many distinct characters.
    Words, numbers, dates, UUID groups and model-id parts never are."""
    if len(piece) < _LONG_PIECE:
        return False
    digits = sum(c.isdigit() for c in piece)
    letters = sum(c.isalpha() for c in piece)
    return digits >= 2 and letters >= 2 and len(set(piece)) >= 10


def _looks_base64(run: str) -> bool:
    """A run with "+", "/" or "=" that reads as one base64 secret: its letters
    and digits together look random, and the kind of character (lower, upper,
    digit) changes often, as it does in random base64 (about every other
    character) and not in a path of words ("/v1beta/models/gemini-2/x")."""
    compact = "".join(c for c in run if c.isalnum())
    if len(compact) < _BASE64_MIN or not _looks_random(compact):
        return False
    kinds = ["d" if c.isdigit() else "u" if c.isupper() else "l" for c in compact]
    switches = sum(a != b for a, b in zip(kinds, kinds[1:]))
    return switches >= 0.3 * len(compact)


def _is_support_id(match: re.Match[str]) -> bool:
    run = match.group(0)
    if _SUPPORT_ID.match(run):
        return True
    before = match.string[max(0, match.start() - 40) : match.start()]
    return bool(_ID_LABEL.search(before))


def _scrub_keyish(match: re.Match[str]) -> str:
    run = match.group(0)
    if _is_support_id(match):
        return run
    if "****" in run and re.search(r"[A-Za-z0-9]", run):
        return MARK  # a masked key: what is left of it still identifies it
    if any(_looks_random(p) for p in re.split(r"[-_*+/=]", run)):
        return MARK
    if any(c in run for c in "+/=") and _looks_base64(run):
        return MARK
    return run


def scrub_long_tokens(text: str) -> str:
    """`text` with key-like tokens of no known shape scrubbed: a run of
    letters, digits, "-" and "_" holding a long random-looking piece, a base64
    secret (with "+", "/" or "="), or a key with a "****" mask. Request and
    trace ids a user needs for support (req_..., gen-..., the value after
    "request id", "cf-ray" or "trace id") are kept. For text a provider wrote about a failed call, where a
    key the patterns in `redact` do not know may be echoed whole or in part;
    words, paths, hosts, model ids and UUIDs are left as they are."""
    if not text:
        return text
    return _KEYISH_RUN.sub(_scrub_keyish, text[:MAX_SCAN])


def redact_provider_text(text: str, extra: tuple[str, ...] | list[str] = ()) -> str:
    """`redact`, then `scrub_long_tokens`: for a provider's error message."""
    return scrub_long_tokens(redact(text, extra))


# A URL runs to the next space or quote. Parentheses belong to it ("/v1/x(y)"
# is one path) except the closing ones it did not open, which close the text
# around it: "(see https://h/x)" keeps its ")".
_URL = re.compile(r"\b[A-Za-z][A-Za-z0-9+.\-]*://[^\s'\"<>]+")


def _url_end(url: str) -> int:
    """Where `url` (as _URL matched it) really ends: at a ")" that closes a
    parenthesis opened before the URL, at a "(" the URL never closes (it
    starts the text after the URL: "https://h/v1(retry 2)"), at a "(" or
    ")" in the host, and before trailing sentence punctuation."""
    end = len(url)
    # A host never holds "(" or ")": "https://h:8443(proxy)" ends at the "(".
    host_start = url.find("://") + 3
    host_end = min((j for j in (url.find(c, host_start) for c in "/?#") if j >= 0), default=end)
    paren = min((j for j in (url.find(c, host_start, host_end) for c in "()") if j >= 0), default=-1)
    if paren >= 0:
        end = paren
    open_at: list[int] = []
    for i, ch in enumerate(url[:end]):
        if ch == "(":
            open_at.append(i)
        elif ch == ")":
            if open_at:
                open_at.pop()
            else:  # closes a "(" before the URL: the URL ends here
                end = i
                break
    if open_at and open_at[0] < end:
        end = open_at[0]
    while end and url[end - 1] in ".,;:!?":
        end -= 1
    return end


def _url_origin(match: re.Match[str]) -> str:
    """A URL cut to scheme://host[:port]: no user, password, path or query.
    Text after the URL's real end (a ")" it did not open) is kept as is."""
    from urllib.parse import urlsplit

    whole = match.group(0)
    end = _url_end(whole)
    url, tail = whole[:end], whole[end:]
    if tail:
        # The tail is outside the URL but may hold another one after a ")".
        tail = _URL.sub(_url_origin, tail) if "://" in tail else tail
    scheme_end = url.find("://")
    at = url.rfind("@")
    if at > scheme_end:  # user:password@ (already scrubbed by redact) is dropped
        url = url[: scheme_end + 3] + url[at + 1 :]
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return "[url]" + tail
    if not host:
        return "[url]" + tail
    rest = "/…" if parts.path.strip("/") or parts.query or parts.fragment else ""
    return f"{parts.scheme}://{host}{f':{port}' if port else ''}{rest}{tail}"


def error_text(exc: BaseException, limit: int = 300) -> str:
    """One line that names what went wrong in `exc`, safe to show and log.

    Keys, proxy passwords and token shapes are scrubbed (`redact`) before the
    text is cut, so a key is never left half visible at the limit; every URL is
    cut to its scheme and host, so a path or query that carries a key never
    shows; a network error that names no host gets the host it was talking to;
    a reply that was not JSON says so. Line breaks become spaces."""
    name = type(exc).__name__
    detail = str(exc).strip()
    if name == "JSONDecodeError":
        detail = f"the reply was not valid JSON ({detail})"
    try:  # httpx errors carry the request; .request raises when it has none
        request = getattr(exc, "request", None)
    except RuntimeError:
        request = None
    url = getattr(request, "url", None)
    host = getattr(url, "host", None) if url is not None else None
    # A ProviderError's message is written to be shown as is.
    text = detail if name == "ProviderError" and detail else f"{name}: {detail}" if detail else name
    if host and host not in detail:
        text += f" ({host})"
    text = _URL.sub(_url_origin, redact(text))
    return " ".join(text.split())[:limit]


def safe_error(exc: BaseException, limit: int = 300) -> str:
    """`Type: message` of an error whose text came from elsewhere (a
    provider call made by the decider), safe to print and log: `error_text`
    (known key shapes scrubbed, every URL cut to its host), then key-like
    tokens of no known shape scrubbed, all before the cut so no piece of a
    key is left at the limit."""
    name = type(exc).__name__
    text = scrub_long_tokens(error_text(exc, limit=MAX_SCAN))
    if text != name and not text.startswith(name + ":"):
        text = f"{name}: {text}"  # a ProviderError's text carries no type
    return text[:limit]
