# SPDX-License-Identifier: Apache-2.0
"""Every mlx-vlm chat model must accept the call the batch generator makes."""

import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
pytest.importorskip("mlx_vlm.models", exc_type=ImportError)
pytestmark = pytest.mark.requires_mlx

from rapid_mlx.patches.vision_optional_mask import make_mask_optional  # noqa: E402

# Runs in its own process: importing every family needs the real libraries, and
# other tests replace them with stubs.
_CHECK_EVERY_FAMILY = """
import importlib, inspect, json, pkgutil
import mlx_vlm.models
from rapid_mlx.patches.vision_optional_mask import make_mask_optional

checked, refused = [], []
for info in pkgutil.iter_modules(mlx_vlm.models.__path__):
    try:
        module = importlib.import_module(f"mlx_vlm.models.{info.name}")
    except ImportError:  # a family with an optional dependency
        continue
    model = getattr(module, "Model", None)
    parameters = list(inspect.signature(model.__call__).parameters) if model else []
    # Only models that generate from token ids; the rest detect or segment.
    if parameters[1:2] != ["input_ids"] or "cache" not in parameters:
        continue
    checked.append(info.name)
    make_mask_optional(dict.__new__(model))  # no weights needed
    try:
        inspect.signature(model.__call__).bind(
            None, "ids", cache=None, pixel_values=None
        )
    except TypeError as error:
        refused.append(f"{info.name}: {error}")
print(json.dumps([checked, refused]))
"""


def test_every_chat_family_accepts_a_call_without_a_mask():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_EVERY_FAMILY],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    checked, refused = json.loads(result.stdout.splitlines()[-1])
    assert {"mistral3", "lfm2_vl", "llava", "qwen3_vl"} <= set(checked)
    assert refused == []


def test_only_a_trailing_required_mask_gains_a_default():
    class Required:
        def __call__(self, input_ids, pixel_values, mask, cache=None, **kwargs):
            return mask, cache

    class Optional:
        def __call__(self, input_ids, mask=7, cache=None):
            return mask

    class Followed:
        def __call__(self, input_ids, mask, grid, cache=None):
            return mask

    model = Required()
    assert make_mask_optional(model) is True
    assert make_mask_optional(model) is False
    assert model("ids", None) == (None, None)
    assert model("ids", None, 3, cache=4) == (3, 4)
    assert make_mask_optional(Optional()) is False
    assert Optional()("ids") == 7
    assert make_mask_optional(Followed()) is False
    assert make_mask_optional(SimpleNamespace()) is False


def test_mistral3_without_a_mask_matches_the_full_causal_answer():
    config = importlib.import_module("mlx_vlm.models.mistral3.config")
    module = importlib.import_module("mlx_vlm.models.mistral3.mistral3")
    language = importlib.import_module("mlx_vlm.models.mistral3.language")
    wanted = {
        "model_type": "ministral3",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 200,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 1e4,
            "original_max_position_embeddings": 4096,
            "llama_4_scaling_beta": 0.0,
        },
    }
    known = inspect.signature(config.TextConfig).parameters
    text = config.TextConfig(**{k: v for k, v in wanted.items() if k in known})
    model = dict.__new__(module.Model)
    module.nn.Module.__init__(model)
    mx.random.seed(1)
    model.language_model = language.LanguageModel(text)
    mx.eval(model.parameters())
    make_mask_optional(model)

    ids = mx.array([[5, 6, 7, 8, 9]])
    whole = model(ids, cache=None, pixel_values=None).logits
    prefix = model(ids[:, :3], cache=None, pixel_values=None).logits
    assert mx.allclose(whole[:, :3], prefix, atol=1e-4).item()
