# SPDX-License-Identifier: Apache-2.0
"""A local checkpoint inherits catalog parsers via its config.json (#6117)."""

import json

import pytest

from rapid_mlx import model_auto_config as mac
from rapid_mlx.model_auto_config import detect_model_config


def _model_dir(tmp_path, name, config):
    path = tmp_path / name
    path.mkdir()
    if config is not None:
        (path / "config.json").write_text(json.dumps(config))
    return str(path)


def _parsers(path):
    cfg = detect_model_config(path)
    return None if cfg is None else (cfg.tool_call_parser, cfg.reasoning_parser)


def test_unambiguous_architecture_gets_catalog_parsers(tmp_path):
    path = _model_dir(tmp_path, "MyWeights", {"model_type": "minicpm5_moe"})
    assert _parsers(path) == ("minicpm", "qwen3")


def test_hermes_parent_does_not_beat_architecture(tmp_path):
    parent = tmp_path / ".hermes" / "models"
    parent.mkdir(parents=True)
    path = _model_dir(parent, "MyWeights", {"model_type": "minicpm5_moe"})
    assert _parsers(path) == ("minicpm", "qwen3")


@pytest.mark.parametrize("model_type", ["qwen3_5", "gemma3", "not_in_catalog"])
def test_ambiguous_or_unknown_architecture_changes_nothing(tmp_path, model_type):
    path = _model_dir(tmp_path, "MyWeights", {"model_type": model_type})
    cfg = detect_model_config(path)
    assert cfg is None or (cfg.tool_call_parser, cfg.reasoning_parser) == (None, None)


def test_name_family_match_is_unchanged(tmp_path):
    path = _model_dir(tmp_path, "Hermes-3-8B", {"model_type": "minicpm5_moe"})
    assert _parsers(path)[0] == "hermes"


def test_no_config_json_behaves_as_before(tmp_path):
    assert detect_model_config(_model_dir(tmp_path, "MyWeights", None)) is None


def test_catalog_table_skips_disagreeing_architectures():
    table = mac._catalog_parsers_by_model_type()
    assert table["minicpm5_moe"] == ("minicpm", "qwen3")
    assert "qwen3_5" not in table and "gemma3n" not in table


def test_model_type_match_ignores_letter_case(tmp_path):
    path = _model_dir(tmp_path, "MyWeights", {"model_type": "MiniCPM5_MoE"})
    assert _parsers(path) == ("minicpm", "qwen3")


def test_non_string_model_type_changes_nothing(tmp_path):
    path = _model_dir(tmp_path, "MyWeights", {"model_type": 5})
    assert mac._catalog_parsers_for_checkpoint(path) is None


def test_metadata_fields_survive_when_parsers_are_inherited(tmp_path, monkeypatch):
    path = _model_dir(tmp_path, "MyWeights", {"model_type": "minicpm5_moe"})
    monkeypatch.setattr(
        mac,
        "_detect_metadata_config",
        lambda *a, **k: mac.ModelConfig(is_hybrid=True, is_hybrid_explicit=True),
    )
    cfg = detect_model_config(path)
    assert (cfg.tool_call_parser, cfg.reasoning_parser) == ("minicpm", "qwen3")
    assert cfg.is_hybrid and cfg.is_hybrid_explicit
