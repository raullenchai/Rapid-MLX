# SPDX-License-Identifier: Apache-2.0
"""Web management dashboard route tests.

The dashboard router is dependency-light (it only serves three static files),
so these tests exercise it in isolation with a bare FastAPI app rather than
the full server. That keeps the suite runnable without Apple Silicon / MLX:
importing ``rapid_mlx.web.dashboard`` must not pull in the engine.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rapid_mlx.web.dashboard import router


def _make_client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_admin_serves_html_shell():
    client = _make_client()
    r = client.get("/admin")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    # The shell must reference the same-origin /v1 endpoints the script polls.
    assert "Rapid-MLX" in r.text
    assert "/admin/static/dashboard.js" in r.text


def test_admin_serves_css():
    client = _make_client()
    r = client.get("/admin/static/dashboard.css")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/css")
    assert ":root" in r.text


def test_admin_serves_js():
    client = _make_client()
    r = client.get("/admin/static/dashboard.js")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/javascript")
    # Same-origin endpoint (no /api proxy prefix) — the browser reads the
    # server's own management API directly.
    assert "/v1/status" in r.text
    assert "/v1/models/residency" in r.text
    assert "/v1/runtime/config" in r.text
