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
