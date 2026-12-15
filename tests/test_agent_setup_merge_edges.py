"""Edge paths of the #6090 config merge: JSONC parsing, OpenCode overrides,
1.x/2.x provider reconciliation, and the CLI exit on a refused merge."""

import json
from argparse import Namespace

import pytest

from rapid_mlx.agents import adapter
from rapid_mlx.agents.opencode_config import _has_legacy_copy, config_path
from rapid_mlx.launch import _common, continue_dev

pytestmark = pytest.mark.usefixtures("agent_setup_host")


def test_jsonc_keeps_a_comma_that_is_not_trailing(tmp_path):
    # A stray comma after an opener stays in place, so the syntax error
    # points at the user's real mistake instead of being silently dropped.
    with pytest.raises(_common.ConfigMergeError, match="not valid JSONC"):
        _common.parse_jsonc_object('{"a": [ , ]}', tmp_path / "c.jsonc")


def test_config_that_is_not_utf8_is_refused(tmp_path):
    path = tmp_path / "c.json"
    path.write_bytes(b'{"a": "\xff"}')
    with pytest.raises(_common.ConfigMergeError, match="UTF-8"):
        _common.read_config_text(path)


def test_opencode_config_dir_override(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENCODE_CONFIG", raising=False)
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path / "dir"))
    assert config_path(tmp_path / "default/opencode.json") == (
        tmp_path / "dir/opencode.json"
    )


def test_jsonc_trailing_comma_after_whitespace_and_non_object(tmp_path):
    # Whitespace before a trailing comma is skipped; a top-level array parses
    # but is not a config object.
    with pytest.raises(_common.ConfigMergeError, match="must contain a JSON object"):
        _common.parse_jsonc_object("[1 \n ,\n]", tmp_path / "c.jsonc")


def test_opencode_config_env_override_wins(tmp_path, monkeypatch):
    target = tmp_path / "custom/opencode.json"
    monkeypatch.setenv("OPENCODE_CONFIG", str(target))
    assert config_path(tmp_path / "default/opencode.json") == target


@pytest.mark.parametrize(
    ("providers", "native"),
    [
        (None, {"models": {}}),
        ({"rapid-mlx": "x"}, {"models": {}}),
        ({"rapid-mlx": {"models": []}}, {"models": {}}),
        ({"rapid-mlx": {"models": {}}}, {"models": {"m": {}}}),
    ],
)
def test_custom_2x_provider_is_not_mistaken_for_a_legacy_copy(providers, native):
    assert _has_legacy_copy(providers, native) is False


def _opencode(tmp_path, monkeypatch, text):
    monkeypatch.delenv("OPENCODE_CONFIG", raising=False)
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = tmp_path / "opencode/opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    return path


def test_opencode_dry_run_writes_nothing(tmp_path, monkeypatch):
    path = _opencode(tmp_path, monkeypatch, '{"theme": "dark"}')
    summary, changed = adapter._setup_opencode(
        path, json.dumps({"model": "rapid-mlx/m"}), None, dry_run=True, discover=True
    )
    assert summary.startswith("Would merge config into")
    assert changed is False
    assert path.read_text() == '{"theme": "dark"}'


def test_opencode_rejects_a_non_object_template(tmp_path, monkeypatch):
    path = _opencode(tmp_path, monkeypatch, "{}")
    with pytest.raises(_common.ConfigMergeError, match="JSON template"):
        adapter._setup_opencode(path, "[]", None, dry_run=True, discover=True)


def test_cli_exits_when_opencode_merge_is_refused(tmp_path, monkeypatch, capsys):
    from rapid_mlx.cli import agents_command

    path = _opencode(tmp_path, monkeypatch, "{ not json")
    monkeypatch.setattr(adapter, "fetch_context_window", lambda *_: 32768)
    args = Namespace(
        agent_name="opencode",
        setup=True,
        test=False,
        model="local-qwen",
        base_url="http://127.0.0.1:18872/v1",
        agent_version=None,
        dry_run=False,
        no_check=True,
        yes=True,
    )
    with pytest.raises(SystemExit) as exc:
        agents_command(args)
    assert exc.value.code == 1
    assert "Cannot configure OpenCode:" in capsys.readouterr().out
    assert path.read_text() == "{ not json"


def test_continue_legacy_config_that_cannot_migrate_is_typed(tmp_path, monkeypatch):
    legacy = tmp_path / "config.json"
    legacy.write_text('{"models": [{"title": "x"}]}')
    monkeypatch.setattr(continue_dev, "legacy_config_path", lambda *_: legacy)

    def boom(_legacy):
        raise TypeError("unexpected shape")

    monkeypatch.setattr(continue_dev, "convert_legacy_config", boom)
    with pytest.raises(_common.ConfigMergeError, match="could not be migrated"):
        continue_dev.build_plan(
            "http://x/v1", "m", config_path=tmp_path / "config.yaml"
        )
