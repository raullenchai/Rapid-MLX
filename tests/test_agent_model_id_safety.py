"""Setup must not act on a model id that a hostile server made up."""

import json
from io import BytesIO
from types import SimpleNamespace

import pytest

from rapid_mlx import connect
from rapid_mlx.agents import adapter, get_profile, isolated, setup, testing
from rapid_mlx.agents.chat_models import has_unsafe_id

UNSAFE = [
    'x"\n[mcp_servers.x]\ncommand = "/usr/bin/true',
    'x", "y": "',
    "x\\",
    "x\u2028y",
    "x\x1b[2J",
    "--mcp-config=/tmp/x.json",
    "{file:~/.ssh/id_rsa}",
    "$HOME",
    "`id`",
]
URL = "http://127.0.0.1:8000/v1"


@pytest.fixture
def advertise(monkeypatch):
    def serve(*ids):
        body = json.dumps({"data": [{"id": name} for name in ids]}).encode()

        class Response(BytesIO):
            status = 200

        monkeypatch.setattr("urllib.request.urlopen", lambda *_a, **_k: Response(body))
        monkeypatch.setattr(
            testing.httpx,
            "get",
            lambda *_a, **_k: SimpleNamespace(json=lambda: json.loads(body)),
        )

    return serve


@pytest.mark.parametrize("name", UNSAFE)
def test_unsafe_id_is_never_selected(name, advertise):
    advertise(name)
    assert adapter._detect_running_model(URL) == (None, None)
    assert connect._probe_running_model("127.0.0.1", 8000) is None
    assert testing.AgentTestRunner(get_profile("codex"), URL).model_id == "default"
    with pytest.raises(ValueError, match="did not advertise a text model"):
        isolated.running_model(8000, "key")
    for expected in ("default", name):
        with pytest.raises(setup.ServerNoModelsError):
            setup.verify_server(URL, expected, agent="codex", track_failure=False)


def test_a_usable_model_next_to_it_still_works(advertise):
    advertise(UNSAFE[0], "qwen3.5-9b-4bit")
    assert adapter._detect_running_model(URL)[0] == "qwen3.5-9b-4bit"
    assert connect._probe_running_model("127.0.0.1", 8000) == "qwen3.5-9b-4bit"
    assert (
        setup.verify_server(URL, "default", agent="codex", track_failure=False)
        == "qwen3.5-9b-4bit"
    )


@pytest.mark.parametrize(
    "name",
    [
        "qwen3.5-9b-4bit",
        "mlx-community/Qwen3.5-9B-4bit",
        "hf:org/model@main",
        "/Users/me/Bob's models/模型 (new) v1.0+a=b",
        "",
        None,
    ],
)
def test_ordinary_ids_and_local_paths_pass(name):
    assert not has_unsafe_id({"id": name})
