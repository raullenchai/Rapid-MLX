# SPDX-License-Identifier: Apache-2.0
"""Family fallback must not be chosen by ancestor directories of a path."""

import pytest

from rapid_mlx import model_auto_config as mac
from rapid_mlx.model_auto_config import _family_match_path, detect_model_config

SHA = "a" * 40
NEUTRAL = "MiniCPM5-15B-A2.5B-MLX"


@pytest.fixture(autouse=True)
def _no_metadata(monkeypatch):
    monkeypatch.setattr(mac, "read_model_metadata", lambda *_a, **_k: None)


def _parser(path):
    cfg = detect_model_config(path)
    return None if cfg is None else cfg.tool_call_parser


def test_hermes_ancestor_does_not_choose_family():
    hidden = detect_model_config(f"/Users/x/.hermes/models/{NEUTRAL}")
    plain = detect_model_config(f"/Users/x/models/{NEUTRAL}")
    assert hidden == plain
    assert (hidden.tool_call_parser if hidden else None) != "hermes"


@pytest.mark.parametrize(
    "word", ["hermes", "llama", "gemma", "qwen3", "deepseek", "phi-4"]
)
def test_grandparent_never_matters(word):
    base = detect_model_config(f"/Users/x/models/{NEUTRAL}")
    assert detect_model_config(f"/Users/x/{word}/models/{NEUTRAL}") == base
    assert detect_model_config(f"/{word}/a/b/{NEUTRAL}") == base


def test_immediate_parent_still_works():
    assert _parser("/models/gemma-3/4bit") == _parser("gemma-3/4bit")
    assert detect_model_config("/models/gemma-3/4bit") is not None
    assert _parser("/x/NousResearch/Hermes-3-Llama-3.1-8B") == "hermes"


def test_hf_cache_layout_matches_repo_id():
    repo = "NousResearch/Hermes-3-Llama-3.1-8B"
    cache = f"/h/hub/models--NousResearch--Hermes-3-Llama-3.1-8B/snapshots/{SHA}"
    assert detect_model_config(cache) == detect_model_config(repo)
    assert _parser(cache) == "hermes"


def test_hf_cache_under_hermes_dir_is_not_hermes():
    p = f"/Users/x/.hermes/hf/hub/models--org--Neutral-Model/snapshots/{SHA}"
    assert _parser(p) != "hermes"
    assert detect_model_config(p) == detect_model_config("/Users/x/Neutral-Model")


@pytest.mark.parametrize(
    "ident",
    ["NousResearch/Hermes-3-Llama-3.1-8B", "google/gemma-3-4b-it", "hermes-foo"],
)
def test_repo_ids_and_aliases_use_full_string(ident):
    assert _family_match_path(ident) == ident


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/a/b/c/Model", "c/Model"),
        ("~/Model", "~/Model"),
        ("./org/Model/", "org/Model"),
        ("../Model", "../Model"),
        ("/Model", "Model"),
        ("/", "/"),
        ("/h/models--org--Name/snapshots/" + SHA, "org/Name"),
        ("models--org--Name/snapshots/" + SHA, "org/Name"),
        ("/h/models--Name", "h/models--Name"),
        ("/h/x/Name/snapshots/" + SHA, "x/Name"),
        ("snapshots/" + SHA, "snapshots/" + SHA),
    ],
)
def test_scoped_string_shapes(path, expected):
    assert _family_match_path(path) == expected


@pytest.mark.parametrize("tail", ["4bit", "mlx/8bit"])
def test_hf_cache_variant_subfolder_keeps_the_repo_family(tail):
    cache = f"/h/hub/models--org--Llama-3-8B/snapshots/{SHA}/{tail}"
    assert _family_match_path(cache) == f"org/Llama-3-8B/{tail.rsplit('/', 1)[-1]}"
    assert _parser(cache) == _parser("org/Llama-3-8B")
    assert detect_model_config(cache) is not None


def test_hf_cache_refs_tail_and_hidden_ancestor():
    assert _family_match_path("/h/hub/models--org--Llama-3-8B/refs/main") == (
        "org/Llama-3-8B/main"
    )
    hidden = f"/Users/x/.hermes/hub/models--org--Neutral/snapshots/{SHA}/4bit"
    assert _family_match_path(hidden) == "org/Neutral/4bit"
    assert _parser(hidden) != "hermes"
