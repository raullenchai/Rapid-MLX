"""Issue #6132: a checkpoint whose tokenizer lives in repository code must say so."""

from __future__ import annotations

import json

import pytest

from rapid_mlx.utils import tokenizer


@pytest.fixture(autouse=True)
def _no_ambient_consent(monkeypatch):
    monkeypatch.delenv("RAPID_MLX_TRUST_REMOTE_CODE", raising=False)


def _checkpoint(tmp_path, tokenizer_config):
    if tokenizer_config is not None:
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps(tokenizer_config), encoding="utf-8"
        )
    return tmp_path


def test_repository_code_tokenizer_names_cause_and_next_step(tmp_path):
    path = _checkpoint(
        tmp_path, {"auto_map": {"AutoTokenizer": ["tokenization_x.XTokenizer", None]}}
    )
    message = tokenizer._missing_tokenizer_json_message(path, None)
    assert message.startswith(f"No tokenizer.json found in {path}")
    assert "repository code is not run unless you opt in" in message
    assert "RAPID_MLX_TRUST_REMOTE_CODE=1" in message
    assert "tokenizer_config.json" in message


@pytest.mark.parametrize("tokenizer_config", [None, {}, {"auto_map": {}}, []])
def test_plain_checkpoint_keeps_the_short_message(tmp_path, tokenizer_config):
    path = _checkpoint(tmp_path, tokenizer_config)
    assert (
        tokenizer._missing_tokenizer_json_message(path, None)
        == f"No tokenizer.json found in {path}"
    )


def test_no_opt_in_hint_when_repository_code_is_already_allowed(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path, {"auto_map": {"AutoTokenizer": ["t.T", None]}})
    short = f"No tokenizer.json found in {path}"
    assert tokenizer._missing_tokenizer_json_message(path, True) == short
    monkeypatch.setenv("RAPID_MLX_TRUST_REMOTE_CODE", "1")
    assert tokenizer._missing_tokenizer_json_message(path, None) == short


def test_unreadable_tokenizer_config_never_masks_the_missing_file(
    tmp_path, monkeypatch
):
    def broken(_path):
        raise OSError("unreadable")

    monkeypatch.setattr(tokenizer, "_read_tokenizer_config_json", broken)
    assert (
        tokenizer._missing_tokenizer_json_message(tmp_path, None)
        == f"No tokenizer.json found in {tmp_path}"
    )


def test_loader_raises_the_guided_message(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "synthetic"}), encoding="utf-8"
    )
    _checkpoint(tmp_path, {"auto_map": {"AutoTokenizer": ["t.T", None]}})
    utils = ModuleType("mlx_lm.utils")
    utils.load_model = Mock(return_value=(object(), {}))
    mlx_lm = ModuleType("mlx_lm")
    mlx_lm.utils = utils
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", utils)
    fp8 = ModuleType("rapid_mlx.fp8_repack")
    fp8.is_fp8_block_checkpoint = Mock(return_value=False)
    fp8.load_fp8_model_online = Mock()
    monkeypatch.setitem(sys.modules, "rapid_mlx.fp8_repack", fp8)
    monkeypatch.setattr(tokenizer, "_register_vendored_archs", lambda: None)
    monkeypatch.setattr(
        tokenizer, "_deepseek_v4_quantization_override", lambda *_a, **_k: None
    )
    monkeypatch.setattr(tokenizer, "_uses_rapid_owned_runtime", lambda _path: False)

    with pytest.raises(ValueError, match="RAPID_MLX_TRUST_REMOTE_CODE=1"):
        tokenizer._load_with_tokenizer_fallback(str(tmp_path))
