# SPDX-License-Identifier: Apache-2.0
"""Read-only web management dashboard.

Serves a single-page dashboard at ``/admin`` that renders the server's
existing read-only management endpoints (``/v1/status``, ``/v1/models``,
``/v1/models/residency``, ``/v1/runtime/config``) in a browser. It is a
viewer only: no settings writes, model load/unload, download, or cache
mutation is exposed here.

Design choices
--------------
* Plain HTML/CSS/JS with no build step and no new dependencies. The script
  polls the same-origin ``/v1/*`` endpoints the browser already has access
  to, so the dashboard works without a separate control-plane process.
* No ``StaticFiles`` mount / ``app.mount``: the router owns the ``/admin``
  namespace, so registration is a single ``include_router`` call and cannot
  shadow another route.
* The HTML shell is unauthenticated so a browser can load it before any key
  is entered. The script attaches ``X-API-Key`` from ``localStorage``, so it
  works against both open and ``--api-key``-gated servers.
"""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, Response

_STATIC_DIR = Path(__file__).parent / "static"

router = APIRouter()


def _read_static(name: str) -> str:
    return (_STATIC_DIR / name).read_text(encoding="utf-8")


@router.get("/admin", include_in_schema=False)
async def dashboard_index() -> HTMLResponse:
    """Serve the dashboard shell."""
    return HTMLResponse(_read_static("index.html"))


@router.get("/admin/static/dashboard.css", include_in_schema=False)
async def dashboard_css() -> Response:
    """Serve the dashboard stylesheet."""
    return Response(_read_static("dashboard.css"), media_type="text/css")


@router.get("/admin/static/dashboard.js", include_in_schema=False)
async def dashboard_js() -> Response:
    """Serve the dashboard script."""
    return Response(_read_static("dashboard.js"), media_type="application/javascript")
