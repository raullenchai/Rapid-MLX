# SPDX-License-Identifier: Apache-2.0
"""Read-only web management dashboard.

Serves a single-page dashboard at ``/admin`` that renders the server's
existing read-only management endpoints (``/v1/status``, ``/v1/models``,
``/v1/models/residency``, ``/v1/runtime/config``) in a browser. It is a
viewer only: no settings writes, model load/unload, download, or cache
mutation is exposed here.

The router is opt-in: ``rapid_mlx.server`` attaches it only when the
server is started with ``--admin``. Without the flag, ``/admin`` answers
the stock 404 and nothing about a running server changes.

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

from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

_STATIC_DIR = Path(__file__).parent / "static"

router = APIRouter()

# App-local sentinel marking that :func:`register_dashboard_router` has
# already attached its router. A dedicated attribute (rather than scanning
# the route table for a "/admin" prefix) keeps the check honest when an
# operator has mounted their own /admin probe before the gate fires.
_DASHBOARD_REGISTRATION_SENTINEL = "_rapid_mlx_dashboard_routes_registered"


def register_dashboard_router(app, enabled: Callable[[], bool]) -> bool:
    """Idempotently attach the dashboard router to ``app``.

    ``enabled`` is asked on every request. The server passes it in because
    ``python -m rapid_mlx.server`` runs that module as ``__main__``: importing
    ``rapid_mlx.server`` from here would read a second copy of its flag.

    Returns True if the router was attached on this call, False if it
    was already attached.
    """
    if getattr(app, _DASHBOARD_REGISTRATION_SENTINEL, False):
        return False
    app.state.dashboard_enabled = enabled
    app.include_router(router)
    setattr(app, _DASHBOARD_REGISTRATION_SENTINEL, True)
    return True


def _read_static(name: str) -> str:
    return (_STATIC_DIR / name).read_text(encoding="utf-8")


@router.get("/admin", include_in_schema=False)
async def dashboard_index(request: Request) -> HTMLResponse:
    """Serve the dashboard shell.

    A single self-contained page: its styles and script are inline, so
    the dashboard needs no other assets and no second request to render.

    The handler follows the ``--admin`` flag at request time, not just at
    router registration: once the router is attached it stays on the
    shared app, so a second serve without the flag must still answer 404.
    """
    if not request.app.state.dashboard_enabled():
        raise HTTPException(status_code=404)
    return HTMLResponse(_read_static("index.html"))
