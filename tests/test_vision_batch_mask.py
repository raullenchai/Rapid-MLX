# SPDX-License-Identifier: Apache-2.0
"""Vision-model sessions of unequal length must not change each other's answer."""

import importlib
import inspect
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
pytest.importorskip("mlx_vlm", exc_type=ImportError)
pytestmark = pytest.mark.requires_mlx

from mlx_vlm.models.cache import (
    ArraysCache,
    BatchKVCache,
    KVCache,
    make_prompt_cache,
)  # noqa: E402

from rapid_mlx.patches import vision_batch_mask as patch  # noqa: E402

PROMPTS = ([5, 6, 7, 8], list(range(10, 40)), [9, 4, 3, 2, 1, 7])
NEXT = ([11], [12], [13])


def _tiny(family):
    config = importlib.import_module(f"mlx_vlm.models.{family}.config")
    language = importlib.import_module(f"mlx_vlm.models.{family}.language")
    qwen = family.startswith("qwen")
    wanted = {
        "model_type": family if qwen else "llama",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 200,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e4,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]} if qwen else None,
    }
    known = inspect.signature(config.TextConfig).parameters
    text = config.TextConfig(**{k: v for k, v in wanted.items() if k in known})
    whole = SimpleNamespace(
        text_config=text,
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=190,
        video_token_id=191,
        vision_start_token_id=192,
    )
    mx.random.seed(1)
    model = language.LanguageModel(*([text, whole] if qwen else [text]))
    mx.eval(model.parameters())
    return model


def _start(model, rows):
    """Text positions for a new forward, as the vision scheduler sets them."""
    if hasattr(model, "_position_ids"):
        model._position_ids = None
        model._rope_deltas = mx.zeros((rows, 1), dtype=mx.int32)


def _read(model, prompt):
    _start(model, 1)
    cache = make_prompt_cache(model)
    model(mx.array([prompt]), cache=cache)
    return cache


def _step(model, tokens, cache):
    return model(mx.array(tokens), cache=cache).logits[:, -1]


@pytest.mark.parametrize(
    "family,fused_positions",
    [
        ("qwen2_vl", True),
        ("qwen2_vl", False),
        ("qwen2_5_vl", True),
        ("llava", True),
        ("idefics3", True),
    ],
)
def test_batched_sessions_match_single_sessions(family, fused_positions):
    model = _tiny(family)
    if not fused_positions:
        for layer in model.model.layers:
            layer.self_attn.rotary_emb.fused_apply = False
    patch.install_vision_batch_mask(family)

    alone = []
    for prompt, token in zip(PROMPTS, NEXT, strict=True):
        cache = _read(model, prompt)
        _start(model, 1)
        alone.append(mx.stack([_step(model, [token], cache)[0] for _ in range(3)]))

    layers = zip(*[_read(model, prompt) for prompt in PROMPTS], strict=True)
    cache = [KVCache.merge(list(rows)) for rows in layers]
    _start(model, len(PROMPTS))
    together = mx.stack([_step(model, NEXT, cache) for _ in range(3)], axis=1)

    assert mx.allclose(mx.stack(alone), together, atol=1e-4).item()


def test_single_sessions_keep_the_released_mask():
    from mlx_vlm.models import base

    patch.install_vision_batch_mask()
    cache = [KVCache(), KVCache()]
    assert base.create_attention_mask(mx.zeros((1, 1, 8)), cache) is None
    assert base.create_attention_mask(mx.zeros((1, 3, 8)), cache) == "causal"


def test_mixed_layer_caches_use_the_attention_cache():
    from mlx_vlm.models import base

    patch.install_vision_batch_mask()
    padded = BatchKVCache([2, 0])
    padded.update_and_fetch(mx.zeros((2, 1, 3, 8)), mx.zeros((2, 1, 3, 8)))
    mask = base.create_attention_mask(
        mx.zeros((2, 1, 8)), [None, ArraysCache(2), padded]
    )
    assert mask[:, 0, 0].tolist() == [[False, False, True, True], [True] * 4]
    state_only = [None, ArraysCache(2)]
    assert base.create_attention_mask(mx.zeros((2, 1, 8)), state_only) is None


def test_patch_is_idempotent_and_yields_to_a_fixed_release():
    from mlx_vlm.models import base

    language = importlib.import_module("mlx_vlm.models.qwen2_vl.language")
    patch.install_vision_batch_mask("qwen2_vl")
    before = base.create_attention_mask, language.Attention.__call__
    patch.install_vision_batch_mask("qwen2_vl")
    assert (base.create_attention_mask, language.Attention.__call__) == before
    assert language.create_attention_mask is base.create_attention_mask
    # Checks that compare against the released source must still find it.
    assert base.create_attention_mask.__module__ == base.__name__
    assert "_first_padded" not in inspect.getsource(base.create_attention_mask)

    class Attention:
        def __call__(self, keys, mask, cache):
            keys = cache.update_and_fetch(keys)
            return keys, mask[..., : keys.shape[-2]]

    released = Attention.__call__
    assert patch._patch_early_cut(SimpleNamespace(Attention=Attention)) is False
    assert Attention.__call__ is released


def test_an_install_without_sources_still_loads(monkeypatch, caplog):
    class Attention:
        def __call__(self):
            """Stands in for a class whose source file is gone."""

    def no_source(_):
        raise OSError("could not get source code")

    monkeypatch.setattr(inspect, "getsource", no_source)
    released = Attention.__call__
    language = SimpleNamespace(__name__="qwen2_vl.language", Attention=Attention)
    assert patch._patch_early_cut(language) is False
    assert Attention.__call__ is released
    assert "no mlx-vlm source for qwen2_vl.language" in caplog.text


def test_nothing_is_imported_when_the_library_is_not_loaded(monkeypatch):
    import sys

    for name in ("base", "qwen2_vl.language"):
        monkeypatch.delitem(sys.modules, f"mlx_vlm.models.{name}", raising=False)
    patch.install_vision_batch_mask("qwen2_vl")
    assert "mlx_vlm.models.base" not in sys.modules
