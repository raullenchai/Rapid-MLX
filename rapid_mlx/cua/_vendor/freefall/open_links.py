"""URL rules for open. No DNS, network calls or application lookup."""

from __future__ import annotations

import re
from urllib.parse import unquote, urlsplit

from .tlds import TLDS

SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
# \\server\share and //server/share (looking at one sends the user's Windows
# credentials to that server), and the device forms \\?\ and \\.\
_NETWORK_OR_DEVICE = re.compile(r"^[\\/]{2}")
# Programs, scripts, installers and shortcuts in a ~ path. open shows a
# folder or starts an app by name; it never runs a file. Windows drops
# trailing dots and spaces, so "setup.exe." is setup.exe.
_PROGRAM = re.compile(
    r"\.(?:exe|bat|cmd|ps1|lnk|msi|msp|com|scr|pif|vbs|vbe|js|jse|wsf|wsh|hta|cpl|msc|reg|url|appref-ms)[. ]*$",
    re.I | re.ASCII,
)
# Never infer a web address from an absolute path or an application suffix.
_DOMAIN = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", re.I | re.ASCII)
APP_NAMES_LIKE_HOSTS = frozenset({"zoom.us", "draw.io", "battle.net"})
# Real top-level domains that are mostly file extensions. A planner may read
# "invoice.zip", "main.py" or "main.tf" off the screen: a name of one dot with
# one of these stays a name, never a site someone else owns. A host with more
# labels ("news.example.py") is still a site. Endings that are mostly sites
# (.ai, .in, .pro, .st, .tk, .ac, .cr: "claude.ai") are not here; a name with
# one of them stays a file only with a file app in front (FILE_APPS).
FILE_LIKE_TLDS = frozenset(
    {"am", "bz", "cc", "java", "mk", "ml", "mm", "mov", "pl", "pm", "ps", "py", "rs", "sc", "sh", "so", "tf", "zip"}
)
# Apps in front that make a one-dot name a file ("logo.ai" in Finder).
FILE_APPS = frozenset(
    {
        "finder", "xcode", "visual studio code", "code", "cursor", "windsurf", "zed", "nova", "bbedit",
        "sublime text", "textedit", "file explorer", "explorer", "files", "nautilus", "dolphin",
    }
)  # fmt: skip
MAX_LINK_CHARS = 200  # the Mac app's limit for a link (OpenTarget.linkURL)
REFUSED = "open_scheme_refused: use an HTTP or HTTPS link or a mailto draft"
PATH_REFUSED = "open_path_refused: open a folder on this computer, not a program, a network share or a device"
INVALID = "open_invalid_url: check the address and encode spaces as %20"


def instant_link(name: str) -> str | None:
    """Recognize explicit schemes even when invalid, so the planner never retries them.

    A bare name becomes an https link only when it parses as a host whose
    top-level domain is real (IANA root zone): "budget.csv" or "Notes" stay
    names for the client to resolve as an app or folder.
    """
    host = re.split(r"[/#?]", name, maxsplit=1)[0]
    domain, _, port = host.partition(":")
    # Preserve bundle identifiers and common local names such as Notes.app.
    local = domain.lower().startswith(("com.", "org.", "net.", "io.")) and domain.count(".") >= 2
    local |= domain.lower().endswith((".app", ".exe", ".txt", ".md", ".pdf", ".docx", ".xlsx"))
    # Apps whose own name is a host: zoom.us.app is the Zoom app.
    local |= domain.lower() in APP_NAMES_LIKE_HOSTS
    real = domain.rpartition(".")[2].lower() in TLDS
    if not local and real and _DOMAIN.fullmatch(domain) and (not port or port.isdecimal()):
        return "https://" + name
    if SCHEME.match(name):
        return name
    return None


def planner_link(name: str, front: str | None = None) -> str | None:
    """The https link a planner's `open "name"` means, else None.

    The planner wrote `open "youtube.com"` and the client looked it up as an
    app. Same rule as the instant path, and only a link the
    client takes is returned. A name of one dot is a file, not a site, when
    its ending is a file extension (FILE_LIKE_TLDS) or a file app is in
    front (`front`, FILE_APPS). A path or a ~ name is never a link here.
    """
    name = name.strip()
    link = instant_link(name)
    if not link or not link.startswith("https://") or link == name:
        return None
    host = re.split(r"[/#?]", name, maxsplit=1)[0].partition(":")[0]
    if host.count(".") == 1:
        if host.rpartition(".")[2].lower() in FILE_LIKE_TLDS:
            return None  # "main.tf", "invoice.zip"
        if front and front.strip().casefold() in FILE_APPS:
            return None  # "logo.ai" with Finder in front
    if len(link) > MAX_LINK_CHARS or link_error(link):
        return None
    return link


def link_error(name: str) -> str | None:
    """Plain app and folder names are resolved by the client as before."""
    name = name.strip()
    if _NETWORK_OR_DEVICE.match(name):
        return PATH_REFUSED
    # A ~ path goes to the client, which opens it only when it is an
    # existing folder; here it is never a program. A Windows drive path
    # ("C:\x", "C:/x") stays an unknown scheme below until a client can
    # check that it is a folder.
    if name == "~" or name.startswith(("~/", "~\\")):
        return PATH_REFUSED if _PROGRAM.search(name) else None
    if not SCHEME.match(name):
        return None
    if name.partition(":")[0].lower() not in {"http", "https", "mailto"}:
        return REFUSED
    if re.search(r'[\s\\"<>]|%(?![0-9a-fA-F]{2})', name) or not unquote(name).isprintable():
        return INVALID
    try:
        url = urlsplit(name)
        if url.scheme == "mailto":
            # Only ordinary draft fields. Never allow arbitrary mail-client options.
            if name[7:].startswith("//") or "#" in name or not re.fullmatch(r"[^@/:,;?&%]+@[\w.-]+", url.path):
                return INVALID
            if url.query and any(
                field.partition("=")[0].lower() not in {"subject", "body"} or "=" not in field
                for field in url.query.split("&")
            ):
                return INVALID
        elif not url.hostname or "@" in url.netloc or "%" in url.netloc or url.port == 0 or url.netloc.endswith(":"):
            return INVALID
    except ValueError:
        return INVALID
    return None
