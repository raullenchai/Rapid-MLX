# SPDX-License-Identifier: Apache-2.0
"""Web management dashboard route tests.

The dashboard router is dependency-light (it only serves one static
file), so these tests exercise it in isolation with a bare FastAPI app
rather than the full server. That keeps the suite runnable without
Apple Silicon / MLX: importing ``rapid_mlx.web.dashboard`` must not pull
in the engine.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rapid_mlx.web.dashboard import register_dashboard_router


def _make_client() -> TestClient:
    app = FastAPI()
    register_dashboard_router(app, lambda: True)
    return TestClient(app)


def test_admin_serves_self_contained_page():
    client = _make_client()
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


def test_admin_page_polls_management_endpoints():
    client = _make_client()
    r = client.get("/admin")
    # Same-origin endpoint (no /api proxy prefix) — the browser reads the
    # server's own management API directly.
    assert "/v1/status" in r.text
    assert "/v1/models/residency" in r.text
    assert "/v1/models" in r.text
    # The Config tab is gone, so the page no longer polls runtime config.
    assert "/v1/runtime/config" not in r.text


def test_dashboard_router_registers_idempotently():
    app = FastAPI()
    assert register_dashboard_router(app, lambda: True) is True
    assert register_dashboard_router(app, lambda: True) is False
    assert TestClient(app).get("/admin").status_code == 200


def test_admin_follows_flag_on_off_on():
    app = FastAPI()
    flag = {"on": True}
    assert register_dashboard_router(app, lambda: flag["on"]) is True
    client = TestClient(app)
    # The router stays attached; the handler must follow the flag.
    assert client.get("/admin").status_code == 200
    flag["on"] = False
    assert client.get("/admin").status_code == 404
    flag["on"] = True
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


def test_flag_is_read_from_the_module_that_registered(monkeypatch):
    """``python -m rapid_mlx.server`` sets the flag on ``__main__``, not on an
    imported ``rapid_mlx.server``, so the page must not look there."""
    import rapid_mlx.server as server

    monkeypatch.setattr(server, "_dashboard_enabled", False)
    app = FastAPI()
    register_dashboard_router(app, lambda: True)
    assert TestClient(app).get("/admin").status_code == 200


@pytest.mark.parametrize("admin", [True, False])
def test_servers_without_a_chat_model_honor_admin(monkeypatch, admin):
    from types import SimpleNamespace

    import rapid_mlx.server as server
    from rapid_mlx import cli

    monkeypatch.setattr(server, "app", FastAPI())
    for name in (
        "_dashboard_enabled",
        "_api_key",
        "_default_timeout",
        "_max_request_bytes",
        "_body_receive_timeout",
    ):
        monkeypatch.setattr(server, name, getattr(server, name, None), raising=False)
    monkeypatch.setattr(server, "configure_cors_from_env", lambda *args: None)
    monkeypatch.setattr(server, "configure_trusted_hosts", lambda *args: None)
    args = SimpleNamespace(
        admin=admin,
        api_key=None,
        timeout=300,
        max_request_bytes=None,
        cors_origins=None,
        trusted_hosts=None,
        rate_limit=0,
    )
    cli._configure_engineless_server_security(args, server)
    status = TestClient(server.app).get("/admin").status_code
    assert status == (200 if admin else 404)
