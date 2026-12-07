"""Regression fixtures for current agent config formats (#6090)."""

import json
from unittest.mock import patch

import pytest
import yaml

from rapid_mlx.agents import get_profile
from rapid_mlx.agents.adapter import setup_agent_config
from rapid_mlx.agents.setup import apply_setup_plan, build_setup_plan

URL = "http://127.0.0.1:8153/v1"
MODEL = "local-test"
PI_PATH = ".pi/agent/models.json"
YAML_PATH = ".continue/config.yaml"
LEGACY_PATH = ".continue/config.json"
OPEN = """{
  // Keep this remote provider.
  "$schema": "https://opencode.ai/config.json",
  "provider": {"openai": {"options": {"baseURL": "https://example.invalid/v1"}}},
  "model": "openai/gpt-5",
  "watcher": /* Ignore build outputs. */ {"ignore": ["coverage/**",]},
  "descriptionFromNewerVersion": "literal // /* */ ,} and \\"quote\\"",
}
"""
PI = """{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {"openai": {"modelOverrides": {"gpt-5": {"name": "Work"}}}}
}
"""
CONTINUE = """# Work assistant.
name: Work
version: 1.0.0
schema: v1
models:
  - uses: example/shared-model
rules:
  - uses: example/shared-rules
mcpServers:
  - uses: example/shared-tools
"""
LEGACY = """{
  // Keep the existing chat model during migration.
  "models": [{"title": "Work", "provider": "openai", "model": "gpt-5",}],
}
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / ".pi/agent"))
    monkeypatch.setenv("CONTINUE_GLOBAL_DIR", str(tmp_path / ".continue"))
    monkeypatch.delenv("RAPID_MLX_API_KEY", raising=False)
    return tmp_path


@pytest.mark.parametrize(
    "location",
    [
        ".config/opencode/opencode.json",
        ".config/opencode/opencode.jsonc",
        "xdg/opencode/opencode.jsonc",
        "project/opencode.json",
        "project/.opencode/opencode.jsonc",
    ],
)
def test_opencode_merges_existing_jsonc_at_effective_location(
    home, monkeypatch, location
):
    cfg = home / location
    cfg.parent.mkdir(parents=True)
    cfg.write_text(OPEN)
    nested = home / "project/subdirectory"
    nested.mkdir(parents=True, exist_ok=True)
    if location.startswith("xdg/"):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "xdg"))
    if location.endswith("opencode.jsonc"):
        cfg.with_suffix(".json").write_text('{"model":"lower-priority"}')
    profile = get_profile("opencode")
    args = (profile, URL, MODEL, "2.0.26")
    preview = setup_agent_config(*args, project_dir=nested, dry_run=True)
    assert str(cfg) in preview and cfg.read_text() == OPEN
    setup_agent_config(*args, project_dir=nested)
    written = json.loads(cfg.read_bytes())
    assert written["model"] == "rapid-mlx/" + MODEL
    assert (
        written["provider"]["openai"]["options"]["baseURL"]
        == "https://example.invalid/v1"
    )
    assert written["watcher"] == {"ignore": ["coverage/**"]}
    assert written["descriptionFromNewerVersion"] == 'literal // /* */ ,} and "quote"'
    assert written["$schema"] == "https://opencode.ai/config.json"
    (backup,) = cfg.parent.glob(cfg.name + ".bak.*")
    assert backup.read_text() == OPEN
    assert setup_agent_config(*args, project_dir=nested).startswith(
        "Already configured"
    )
    if cfg.suffix == ".jsonc":
        assert cfg.with_suffix(".json").read_text() == '{"model":"lower-priority"}'


def test_continue_legacy_jsonc_migrates_without_editing_source(home):
    source = home / LEGACY_PATH
    source.parent.mkdir()
    source.write_text(LEGACY)
    plan = build_setup_plan("continue", URL, MODEL)
    assert apply_setup_plan(plan) == source.with_suffix(".yaml")
    assert source.read_text() == LEGACY
    assert [
        item["name"] for item in yaml.safe_load(plan.path.read_text())["models"]
    ] == ["rapid-mlx", "Work"]


@pytest.mark.parametrize(
    "agent, relative, content",
    [
        ("opencode", ".config/opencode/opencode.jsonc", OPEN),
        ("pi", PI_PATH, PI),
        ("continue", YAML_PATH, CONTINUE),
        ("continue", YAML_PATH, "# Empty assistant\n"),
    ],
)
def test_existing_config_symlink_backup_and_read_only(home, agent, relative, content):
    path = home / relative
    path.parent.mkdir(parents=True)
    target = home / "shared"
    target.write_text(content)
    path.symlink_to(target)
    settings = path.with_name("settings.json")
    settings.write_text(
        '{"defaultProvider":"openai","modelThinkingLevels":{"openai/gpt-5":"high"}}'
    )
    saved_settings = settings.read_bytes()

    def setup():
        if agent == "opencode":
            return setup_agent_config(get_profile(agent), URL, MODEL, "2.0.26")
        return apply_setup_plan(
            build_setup_plan(agent, URL, MODEL, context_length=32768)
        )

    target.chmod(0o444)
    if agent == "opencode":
        assert "read-only" in setup()
    else:
        with pytest.raises(PermissionError, match="read-only"):
            setup()
    assert target.read_text() == content and path.is_symlink()
    assert not list(home.glob("shared.bak.*"))

    target.chmod(0o600)
    setup()
    assert path.is_symlink()
    (backup,) = home.glob("shared.bak.*")
    assert backup.read_text() == content
    assert settings.read_bytes() == saved_settings
    if agent == "pi":
        assert (
            json.loads(target.read_bytes())["providers"]["openai"]
            == json.loads(PI)["providers"]["openai"]
        )
    if agent == "continue" and content == CONTINUE:
        existing = yaml.safe_load(CONTINUE)
        written = yaml.safe_load(target.read_bytes())
        assert written["models"][1:] == existing["models"]
        for key in ("rules", "mcpServers"):
            assert written[key] == existing[key]


@pytest.mark.parametrize(
    "agent,filename,content,reason",
    [
        ("pi", PI_PATH, '{"providers":[]}', "providers"),
        ("pi", PI_PATH, '{"providers":{"rapid-mlx":[]}}', "providers.rapid-mlx"),
        ("pi", PI_PATH, '{"providers":{"rapid-mlx":{"models":{}}}}', "models"),
        ("continue", YAML_PATH, "models: {uses: example/model}", "YAML list"),
        ("continue", YAML_PATH, "- uses: example/model", "YAML mapping"),
        ("continue", LEGACY_PATH, "[]", "JSON object"),
        ("continue", LEGACY_PATH, "{broken", "valid JSONC"),
    ],
)
def test_unmergeable_config_identifies_file_and_repair(
    home, agent, filename, content, reason
):
    path = home / filename
    path.parent.mkdir(parents=True)
    path.write_text(content)
    with pytest.raises(ValueError) as error:
        build_setup_plan(agent, URL, MODEL, context_length=32768)
    assert all(
        part in str(error.value) for part in (str(path), reason, "rerun --setup")
    )
    assert path.read_text() == content


def test_open_code_reports_an_edit_during_setup(home):
    path = home / ".config/opencode/opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text(OPEN)

    def edit(*args, **kwargs):
        path.write_text('{"model":"new-user-choice"}')
        return "{}"

    with patch("rapid_mlx.agents.adapter._merge_file_config", side_effect=edit):
        message = setup_agent_config(get_profile("opencode"), URL, MODEL, "2.0.26")
    assert str(path) in message and "changed during setup" in message
    assert json.loads(path.read_bytes())["model"] == "new-user-choice"


def test_continue_yaml_becoming_invalid_after_preview(home):
    plan = build_setup_plan("continue", URL, MODEL)
    plan.path.parent.mkdir()
    plan.path.write_text("models: [broken")
    with pytest.raises(RuntimeError, match="changed after preview"):
        apply_setup_plan(plan)
