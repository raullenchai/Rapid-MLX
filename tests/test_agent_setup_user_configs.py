import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rapid_mlx.agents import get_profile
from rapid_mlx.agents.adapter import setup_agent_config
from rapid_mlx.agents.setup import apply_setup_plan, build_setup_plan
from rapid_mlx.launch import continue_dev

pytestmark = pytest.mark.usefixtures("agent_setup_host")
FIXTURES = Path(__file__).parent / "fixtures/agent_configs"
BASE_URL = "http://localhost:8000/v1"


def _install_fixture(path, filename):
    raw = (FIXTURES / filename).read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def _assert_backup(path, original):
    (backup,) = path.parent.glob(f"{path.name}.bak.*")
    assert backup.read_bytes() == original


def test_opencode_merges_active_global_jsonc(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENCODE_CONFIG", raising=False)
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    path = tmp_path / "xdg/opencode/opencode.jsonc"
    original = _install_fixture(path, "opencode_user.jsonc")
    sibling = path.with_suffix(".json")
    sibling.write_text('{"model":"office/office-chat"}')
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    project_config = project / path.name
    project_config.write_text('{"model":"office/office-chat"}')

    profile = get_profile("opencode")
    setup_agent_config(profile, BASE_URL, "local", "1.18.35")
    result = json.loads(path.read_text())
    assert result["$schema"] == "./opencode-schema.json"
    assert result["instructions"] == ["./AGENTS.md"]
    assert (
        result["provider"]["office"]["options"]["baseURL"]
        == "https://gateway.example/v1"
    )
    assert result["provider"]["rapid-mlx"]["options"]["baseURL"] == BASE_URL
    assert (
        sibling.read_bytes()
        == project_config.read_bytes()
        == b'{"model":"office/office-chat"}'
    )
    _assert_backup(path, original)
    assert "Already configured" in setup_agent_config(
        profile, BASE_URL, "local", "1.18.35"
    )
    _assert_backup(path, original)


def test_pi_merges_commented_provider_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    path = tmp_path / "models.json"
    original = _install_fixture(path, "pi_user.json")

    plan = build_setup_plan("pi", BASE_URL, "local", context_length=32768)
    assert "OFFICE_KEY" not in plan.diff()
    apply_setup_plan(plan)
    result = json.loads(path.read_text())
    assert result["$schema"] == "./pi-models.schema.json"
    assert result["providers"]["office"]["apiKey"] == "OFFICE_KEY"
    rapid = result["providers"]["rapid-mlx"]
    assert rapid["compat"] == {"supportsStore": False}
    assert [model["id"] for model in rapid["models"]] == ["other-local", "local"]
    _assert_backup(path, original)


def test_continue_migrates_commented_legacy_json(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTINUE_GLOBAL_DIR", str(tmp_path))
    legacy = tmp_path / "config.json"
    original = _install_fixture(legacy, "continue_user.jsonc")

    path = apply_setup_plan(build_setup_plan("continue", BASE_URL, "local"))
    result = continue_dev.load_yaml_config(path)
    rapid, office = result["models"]
    assert rapid["name"] == "rapid-mlx"
    assert office["name"] == "Office Chat"
    assert office["requestOptions"] == {"headers": {"X-Client": "Continue"}}
    assert result["rules"] == ["Follow the repository conventions."]
    assert legacy.read_bytes() == original
    _assert_backup(legacy, original)


def test_continue_rejects_wrong_models_shape(tmp_path, monkeypatch, capsys):
    from rapid_mlx.cli import agents_command

    monkeypatch.setenv("CONTINUE_GLOBAL_DIR", str(tmp_path))
    path = tmp_path / "config.yaml"
    raw = "schema: v1\nmodels:\n  uses: team/model\n"
    path.write_text(raw)

    args = SimpleNamespace(
        agent_name="continue",
        base_url=BASE_URL,
        test=False,
        setup=True,
        model="local",
        agent_version=None,
        dry_run=False,
        yes=True,
        no_check=True,
    )
    with (
        pytest.raises(SystemExit) as failure,
        patch("rapid_mlx.agents.setup.track_agent_configure_failed") as track,
    ):
        agents_command(args)
    assert failure.value.code == 1
    track.assert_called_once_with("config_incompatible", "continue")
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert f"{path} models must contain a list" in lines[0]
    assert path.read_text() == raw


def test_continue_yaml_with_null_models_is_treated_as_empty(tmp_path):
    from rapid_mlx.launch import continue_dev

    path = tmp_path / "config.yaml"
    path.write_text("name: mine\nmodels:\n  # - name: old\n")
    data = continue_dev.load_yaml_config(path)
    continue_dev._validate_models(path, data)
