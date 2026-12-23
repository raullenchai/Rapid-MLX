# SPDX-License-Identifier: Apache-2.0
"""Web management dashboard route tests.

The dashboard router is dependency-light (it only serves one static
file), so these tests exercise it in isolation with a bare FastAPI app
rather than the full server. That keeps the suite runnable without
Apple Silicon / MLX: importing ``rapid_mlx.web.dashboard`` must not pull
in the engine.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rapid_mlx.web.dashboard import register_dashboard_router, router


def _make_client(monkeypatch=None) -> TestClient:
    if monkeypatch is not None:
        # The handler gates on server._dashboard_enabled at request time.
        import rapid_mlx.server as server

        monkeypatch.setattr(server, "_dashboard_enabled", True)
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_admin_serves_self_contained_page(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.get("/admin")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    # One self-contained page: inline styles and script, no separate
    # stylesheet or script asset to fetch.
    assert "Rapid-MLX" in r.text
    assert "<link" not in r.text
    assert "<script src=" not in r.text
    assert "<style>" in r.text
    # Overview and Models only — Engine and Config tabs are out.
    assert 'data-tab="overview"' in r.text
    assert 'data-tab="models"' in r.text
    assert 'data-tab="engine"' not in r.text
    assert 'data-tab="config"' not in r.text


def test_admin_page_polls_management_endpoints(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.get("/admin")
    # Same-origin endpoint (no /api proxy prefix) — the browser reads the
    # server's own management API directly.
    assert "/v1/status" in r.text
    assert "/v1/models/residency" in r.text
    assert "/v1/models" in r.text
    # The Config tab is gone, so the page no longer polls runtime config.
    assert "/v1/runtime/config" not in r.text


def test_dashboard_router_registers_idempotently(monkeypatch):
    import rapid_mlx.server as server

    monkeypatch.setattr(server, "_dashboard_enabled", True)
    app = FastAPI()
    assert register_dashboard_router(app) is True
    assert register_dashboard_router(app) is False
    assert TestClient(app).get("/admin").status_code == 200


def test_admin_follows_flag_on_off_on(monkeypatch):
    import rapid_mlx.server as server

    app = FastAPI()
    assert register_dashboard_router(app) is True
    client = TestClient(app)
    # The router stays attached; the handler must follow the flag.
    monkeypatch.setattr(server, "_dashboard_enabled", True)
    assert client.get("/admin").status_code == 200
    monkeypatch.setattr(server, "_dashboard_enabled", False)
    assert client.get("/admin").status_code == 404
    monkeypatch.setattr(server, "_dashboard_enabled", True)
    assert client.get("/admin").status_code == 200


def test_dashboard_flag_defaults_off(monkeypatch):
    import rapid_mlx.server as server

    monkeypatch.setattr(server, "_dashboard_enabled", False)
    assert server.register_dashboard_router_if_enabled() is False


def test_dashboard_flag_enables_registration(monkeypatch):
    import rapid_mlx.server as server

    monkeypatch.setattr(server, "_dashboard_enabled", True)
    assert server.register_dashboard_router_if_enabled() is True
    assert TestClient(server.app).get("/admin").status_code == 200
