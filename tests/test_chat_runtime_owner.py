# SPDX-License-Identifier: Apache-2.0
import asyncio
import concurrent.futures
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import psutil
import pytest

from rapid_mlx.chat_runtime import SCHEMA_VERSION
from rapid_mlx.chat_runtime.owner import (
    CAPABILITIES,
    FORMAT_VERSION,
    WIRE_VERSION,
    ClientLeases,
    discover,
    discover_or_start,
    profile_directory,
)
from rapid_mlx.headless_service.config import atomic_write


def test_desktop_discovery_versions_match_owner():
    swift = (
        Path(__file__).parents[1]
        / "apps/rapid-mac/Sources/Rapid/Chat/ChatOwnerConnection.swift"
    ).read_text(encoding="utf-8")
    discovery = swift[swift.index("struct ChatOwnerDiscovery") :]
    versions = {
        name: int(re.search(rf"static let {name} = (\d+)", discovery).group(1))
        for name in ("formatVersion", "wireVersion", "schemaVersion")
    }
    assert versions == {
        "formatVersion": FORMAT_VERSION,
        "wireVersion": WIRE_VERSION,
        "schemaVersion": SCHEMA_VERSION,
    }


def stop_owned(owner):
    process = psutil.Process(owner["pid"])
    assert abs(process.create_time() - owner["process_start_time"]) < 0.01
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=8)
    except psutil.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def test_two_clients_one_owner_stale_discovery_and_permissions(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(tmp_path))
    monkeypatch.setenv("RAPID_MLX_CHAT_IDLE_SECONDS", "60")
    profile = "race"
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        owners = list(pool.map(lambda _: discover_or_start(profile), range(2)))
    first = owners[0]
    try:
        from rapid_mlx.chat_runtime.store import Store

        assert len({owner["pid"] for owner in owners}) == 1
        assert first["schema_version"] == Store.schema_version == 5
        run = profile_directory(profile) / "run"
        assert stat.S_IMODE(run.stat().st_mode) == 0o700
        assert stat.S_IMODE((run / "discovery.json").stat().st_mode) == 0o600
        credential = run / first["credential_file"]
        assert stat.S_IMODE(credential.stat().st_mode) == 0o600
        assert "token" not in json.loads((run / "discovery.json").read_text())
        with httpx.Client(trust_env=False) as client:
            response = client.get(first["endpoint"] + "/v1/rapid/chat/capabilities")
            assert response.status_code == 401
            response = client.get(
                first["endpoint"] + "/v1/rapid/chat/capabilities",
                headers={"Authorization": "Bearer " + first["token"]},
            )
            assert response.json()["schema_version"] == first["schema_version"]
            assert "application/pdf" in response.json()["capabilities"]["attachments"]
        credential.chmod(0o644)
        with pytest.raises(RuntimeError, match="private"):
            discover(profile)
        credential.chmod(0o600)
        assert discover(profile)["owner_epoch"] == first["owner_epoch"]
    finally:
        stop_owned(first)
    # A stale record points to THIS process. Discovery must never signal it.
    stale = {key: value for key, value in first.items() if key != "token"}
    stale.update(pid=os.getpid(), process_start_time=psutil.Process().create_time())
    atomic_write(run / stale["credential_file"], b"stale-test-credential")
    atomic_write(run / "discovery.json", json.dumps(stale).encode())
    second = discover_or_start(profile)
    try:
        assert second["owner_epoch"] != first["owner_epoch"]
        assert bool(second["token"] != first["token"])
        assert psutil.pid_exists(os.getpid())
        assert second["store_uuid"] == first["store_uuid"]
    finally:
        stop_owned(second)


def test_newer_build_replaces_an_idle_older_owner(tmp_path, monkeypatch):
    import rapid_mlx

    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(tmp_path))
    monkeypatch.setenv("RAPID_MLX_CHAT_IDLE_SECONDS", "60")
    first = second = discover_or_start("update")
    record = tmp_path / "update/run/discovery.json"
    try:
        # A client that stays attached must not pin the old version.
        httpx.post(
            first["endpoint"] + "/v1/rapid/chat/clients",
            json={"client_id": "old-app"},
            headers={"Authorization": "Bearer " + first["token"]},
            trust_env=False,
        ).raise_for_status()
        # An older or unknown build never replaces a newer one.
        for version in (rapid_mlx.__version__, "0.dev0", "unknown"):
            monkeypatch.setattr(rapid_mlx, "__version__", version)
            assert discover_or_start("update")["pid"] == first["pid"]
        monkeypatch.setattr(rapid_mlx, "__version__", "999.0")
        # Owners from before this handover cannot be asked.
        known = json.loads(record.read_text())
        old = {**known, "capabilities": {"turn_tools_v1": True}}
        atomic_write(record, json.dumps(old).encode())
        assert discover_or_start("update")["pid"] == first["pid"]
        # A stale record never reaches the process that now has the address.
        stale = {**known, "process_start_time": 1.0}
        atomic_write(record, json.dumps(stale).encode())
        _retire("update")
        assert psutil.Process(first["pid"]).is_running()
        atomic_write(record, json.dumps(known).encode())
        second = discover_or_start("update")
        assert second["owner_epoch"] != first["owner_epoch"]
        assert second["store_uuid"] == first["store_uuid"]
        with pytest.raises(httpx.ConnectError):
            httpx.get(first["endpoint"], trust_env=False)
    finally:
        stop_owned(second)


def _retire(profile):
    from rapid_mlx.chat_runtime import owner

    run = profile_directory(profile) / "run"
    with open(run / "owner.lock", "r+") as lifetime:
        owner._retire_older(run, lifetime.fileno(), time.monotonic() + 1)


async def test_asking_an_owner_to_retire_ends_its_server(tmp_path, monkeypatch):
    from rapid_mlx.chat_runtime import owner

    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(tmp_path / "chat"))
    running = asyncio.create_task(owner.run_owner("default"))
    run = profile_directory("default") / "run"
    while not (run / "discovery.json").exists():
        assert not running.done(), running.exception()
        await asyncio.sleep(0.01)
    found = json.loads((run / "discovery.json").read_text())
    token = (run / found["credential_file"]).read_text()
    async with httpx.AsyncClient(trust_env=False) as client:
        answer = await client.post(
            found["endpoint"] + "/v1/rapid/chat/retire",
            headers={"Authorization": "Bearer " + token},
        )
    assert answer.is_success
    await asyncio.wait_for(running, 10)
    assert not (run / "discovery.json").exists()


def test_owner_does_not_retire_while_it_is_working():
    from fastapi.testclient import TestClient

    from rapid_mlx.chat_runtime.api import PREFIX, create_app

    runtime = SimpleNamespace(active_turns=1)
    stopped = []
    app = create_app(
        SimpleNamespace(schema_version=SCHEMA_VERSION, store_uuid="test-store"),
        runtime,
        "test-token",
        stop=lambda: stopped.append(True),
    )
    client = TestClient(app, headers={"Authorization": "Bearer test-token"})
    assert client.post(PREFIX + "/retire").status_code == 409
    assert client.get(PREFIX + "/capabilities").status_code == 200
    assert not stopped
    runtime.active_turns = 0
    assert client.post(PREFIX + "/retire").status_code == 204
    assert stopped == [True]
    # Nothing may start once it has agreed to go.
    assert client.get(PREFIX + "/capabilities").status_code == 401


def test_a_busy_older_owner_keeps_serving(tmp_path, monkeypatch):
    from rapid_mlx.chat_runtime import owner

    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(tmp_path))
    monkeypatch.setattr(owner, "_is_older", lambda build: True)
    run = tmp_path / "busy/run"
    run.mkdir(parents=True, mode=0o700)
    epoch = "6a2bd1a4-7cf1-4b60-9f0f-0b9c0c1a6c11"
    me = psutil.Process()
    atomic_write(run / f"bearer-{epoch}", b"token")
    atomic_write(run / "owner.lock", b"")
    record = {
        "owner_epoch": epoch,
        "credential_file": f"bearer-{epoch}",
        "endpoint": "http://127.0.0.1:1",
        "pid": me.pid,
        "process_start_time": me.create_time(),
        "capabilities": {"retire_v1": True},
        "build_version": "1.0",
    }
    atomic_write(run / "discovery.json", json.dumps(record).encode())
    _retire("busy")  # Nothing listens there.
    busy = httpx.MockTransport(lambda request: httpx.Response(409))
    client = httpx.Client
    monkeypatch.setattr(
        owner.httpx, "Client", lambda **kwargs: client(transport=busy, **kwargs)
    )
    _retire("busy")
    assert (run / "discovery.json").exists()


def test_owner_idle_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(tmp_path))
    monkeypatch.setenv("RAPID_MLX_CHAT_IDLE_SECONDS", "0.7")
    owner = discover_or_start("idle")
    process = psutil.Process(owner["pid"])
    headers = {"Authorization": "Bearer " + owner["token"]}
    try:
        with httpx.Client(
            base_url=owner["endpoint"], headers=headers, trust_env=False
        ) as client:
            assert (
                client.post(
                    "/v1/rapid/chat/clients", json={"client_id": "test"}
                ).status_code
                == 200
            )
            time.sleep(0.9)
            assert process.is_running()
            # An open invalidation feed must not pin an expired/detached owner
            # in Uvicorn's graceful request drain forever.
            with client.stream("GET", "/v1/rapid/chat/changes") as feed:
                assert next(feed.iter_lines()).startswith(":")
                assert client.delete("/v1/rapid/chat/clients/test").status_code == 204
                process.wait(timeout=6)
        assert not (profile_directory("idle") / "run/discovery.json").exists()
    finally:
        if process.is_running():
            stop_owned(owner)


def _temporary_owner(tmp_path, monkeypatch):
    app = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(tmp_path / "chat"))
    monkeypatch.setenv("RAPID_MLX_CHAT_TEMPORARY_FOR", str(app.pid))
    # Only the app and its directory decide, however long nobody asks anything.
    monkeypatch.setenv("RAPID_MLX_CHAT_IDLE_SECONDS", "0.1")
    (tmp_path / "chat").mkdir(mode=0o700)
    return app, discover_or_start()


@pytest.mark.parametrize("ending", ["closed", "app_gone"])
def test_temporary_owner_keeps_nothing_and_ends_with_its_chat(
    tmp_path, monkeypatch, ending
):
    app, owner = _temporary_owner(tmp_path, monkeypatch)
    process = psutil.Process(owner["pid"])
    try:
        with httpx.Client(
            base_url=owner["endpoint"] + "/v1/rapid/chat",
            headers={"Authorization": "Bearer " + owner["token"]},
            trust_env=False,
        ) as client:
            chat = client.post("/conversations", json={}).json()["id"]
            uploaded = client.post(
                f"/conversations/{chat}/attachments",
                params={"name": "private.txt"},
                content=b"private words",
            )
            assert uploaded.is_success
        time.sleep(0.5)
        assert process.is_running()
        kept = {
            path.name.split("-")[0]
            for path in tmp_path.rglob("*")
            if path.is_file() and path.name != "startup.lock"
        }
        assert kept == {"owner.lock", "discovery.json", "bearer"}
        if ending == "closed":
            shutil.rmtree(tmp_path / "chat")
        else:
            app.communicate(b"\n")
        process.wait(timeout=10)
        assert (tmp_path / "chat").exists() == (ending == "app_gone")
    finally:
        if process.is_running():
            stop_owned(owner)
        app.kill()
        app.wait()


async def test_owner_stops_once_its_temporary_chat_is_deleted(tmp_path, monkeypatch):
    from rapid_mlx.chat_runtime import owner

    home = tmp_path / "chat"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(home))
    monkeypatch.setenv("RAPID_MLX_CHAT_TEMPORARY_FOR", str(os.getpid()))
    monkeypatch.setenv("RAPID_MLX_CHAT_IDLE_SECONDS", "0.1")
    running = asyncio.create_task(owner.run_owner("default"))
    while not list(home.rglob("discovery.json")):
        assert not running.done(), running.exception()
        await asyncio.sleep(0.01)
    shutil.rmtree(home)
    await asyncio.wait_for(running, 10)
    assert not home.exists()


def test_closed_temporary_chat_does_not_get_its_directory_back(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(tmp_path / "chat"))
    monkeypatch.setenv("RAPID_MLX_CHAT_TEMPORARY_FOR", str(os.getpid()))
    with pytest.raises(FileNotFoundError):
        discover_or_start()
    assert not (tmp_path / "chat").exists()
    monkeypatch.setenv("RAPID_MLX_CHAT_TEMPORARY_FOR", "not-a-process")
    with pytest.raises(RuntimeError, match="is gone"):
        discover_or_start()


async def test_temporary_chat_closed_during_startup_stays_gone(tmp_path, monkeypatch):
    from rapid_mlx.chat_runtime import owner
    from rapid_mlx.chat_runtime.store import Store

    home = tmp_path / "chat"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(home))
    monkeypatch.setenv("RAPID_MLX_CHAT_TEMPORARY_FOR", str(os.getpid()))
    opened = Store.open

    async def open_then_close_the_chat(*args, **options):
        store = await opened(*args, **options)
        shutil.rmtree(home)
        return store

    monkeypatch.setattr(Store, "open", open_then_close_the_chat)
    with pytest.raises(FileNotFoundError):
        await owner.run_owner("default")
    assert not home.exists()


def test_looking_for_an_owner_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(tmp_path / "chat"))
    # As when the chat closes right after its directory was seen.
    monkeypatch.setattr("pathlib.Path.exists", lambda self, **_: True)
    assert discover() is None
    assert list(tmp_path.iterdir()) == []


def test_ensure_bootstrap_is_credential_silent(tmp_path):
    environment = {
        **os.environ,
        "RAPID_MLX_CHAT_HOME": str(tmp_path),
        "RAPID_MLX_CHAT_IDLE_SECONDS": "60",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rapid_mlx.chat_runtime.owner",
            "--profile",
            "ensure-test",
            "--ensure",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    run = tmp_path / "ensure-test" / "run"
    record = json.loads((run / "discovery.json").read_text())
    token = (run / record["credential_file"]).read_text().strip()
    assert token and token not in result.stderr
    try:
        again = subprocess.run(
            result.args, env=environment, capture_output=True, text=True, timeout=25
        )
        assert again.returncode == 0, again.stderr
        assert again.stdout == "" and token not in again.stderr
        assert (
            json.loads((run / "discovery.json").read_text())["owner_epoch"]
            == record["owner_epoch"]
        )
    finally:
        stop_owned({**record, "token": token})


def test_ensure_failure_is_silent_and_nonzero(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rapid_mlx.chat_runtime.owner",
            "--profile",
            "../invalid",
            "--ensure",
        ],
        env={**os.environ, "RAPID_MLX_CHAT_HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.strip() == "Chat owner unavailable: ValueError"


def test_lease_expiry_active_work_and_detach(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    leases = ClientLeases(ttl=10)
    leases.attach("client")
    clock[0] = 11
    assert not leases.idle(5, False)
    clock[0] = 17
    assert leases.idle(5, False)
    assert not leases.idle(5, True)
    leases.attach("again")
    leases.detach("again")
    clock[0] = 23
    assert leases.idle(5, False)
    assert CAPABILITIES["side_effect_tools"] is True


def test_idle_clock_starts_when_owner_is_published(monkeypatch):
    from rapid_mlx.chat_runtime import owner

    clock = [0.0]
    monkeypatch.setattr(owner, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    leases = ClientLeases()
    clock[0] = 1.0  # Recovery/publication took longer than the idle timeout.
    assert leases.idle(0.3, False)
    leases.touch()
    assert not leases.idle(0.3, False)
    assert not leases.clients
    clock[0] = 1.4
    assert leases.idle(0.3, False)


async def test_owner_resets_idle_after_recovery_before_serving(tmp_path, monkeypatch):
    import uvicorn

    from rapid_mlx.chat_runtime import owner, runtime
    from rapid_mlx.chat_runtime.store import Store

    clock = [0.0]
    monkeypatch.setattr(owner, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    # Construct on the same fake clock used by recovery and publication.
    leases = ClientLeases()
    monkeypatch.setattr(owner, "ClientLeases", lambda: leases)
    monkeypatch.setenv("RAPID_MLX_CHAT_HOME", str(tmp_path))
    monkeypatch.setenv("RAPID_MLX_CHAT_IDLE_SECONDS", "0.3")

    async def recover():
        clock[0] = 1.0

    async def close():
        pass

    async def open_store(_directory, **_options):
        return SimpleNamespace(
            store_uuid="test-store", recover_interrupted=recover, close=close
        )

    monkeypatch.setattr(Store, "open", open_store)
    monkeypatch.setattr(
        runtime, "Runtime", lambda store: SimpleNamespace(active_turns={}, close=close)
    )
    served = []

    class Server:
        should_exit = False

        def __init__(self, config):
            pass

        async def serve(self, *, sockets):
            assert (tmp_path / "slow-start/run/discovery.json").exists()
            assert clock[0] == 1.0
            assert not leases.idle(0.3, False)
            served.append(True)

    monkeypatch.setattr(uvicorn, "Server", Server)
    await owner.run_owner("slow-start")
    assert served == [True]
    assert not (tmp_path / "slow-start/run/discovery.json").exists()


@pytest.mark.parametrize(
    "authorization,status,remains_idle",
    [("Bearer test-token", 200, False), ("", 401, True), ("Bearer wrong", 401, True)],
)
def test_only_authenticated_requests_reset_idle(
    monkeypatch, authorization, status, remains_idle
):
    from fastapi.testclient import TestClient

    from rapid_mlx.chat_runtime import owner
    from rapid_mlx.chat_runtime.api import PREFIX, create_app

    clock = [0.0]
    # Patch only the leases' clock, leaving TestClient's event loop clock alone.
    monkeypatch.setattr(owner, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    leases = ClientLeases()
    app = create_app(
        SimpleNamespace(schema_version=SCHEMA_VERSION, store_uuid="test-store"),
        SimpleNamespace(),
        "test-token",
        leases=leases,
    )
    with TestClient(app) as client:
        clock[0] = 1.0
        assert leases.idle(0.3, False)
        response = client.get(
            PREFIX + "/capabilities", headers={"Authorization": authorization}
        )
        assert response.status_code == status
        assert leases.idle(0.3, False) is remains_idle
        assert not leases.clients  # Discovery counts even before POST /clients.
        clock[0] = 1.4
        assert leases.idle(0.3, False)


@pytest.mark.parametrize("profile", ["../other", "a/b", "", ".hidden", "a" * 65])
def test_profile_rejects_path_traversal(profile):
    with pytest.raises(ValueError):
        profile_directory(profile)
