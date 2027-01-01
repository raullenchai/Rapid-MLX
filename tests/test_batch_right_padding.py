# SPDX-License-Identifier: Apache-2.0
"""Sessions read side by side must not keep each other's padding.

A prompt chunk of a batch is padded on the right to the longest row. The
Qwen3.5 language module replaces the caches it is given when rows already hold
unequal lengths, and the padding then stayed in the saved conversation.
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")
pytestmark = [
    pytest.mark.requires_mlx,
    pytest.mark.usefixtures("preserve_mlx_generation_streams"),
]

from rapid_mlx import memory_cache
from rapid_mlx.engine.batched import SharedTextModel
from rapid_mlx.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig


@pytest.fixture(scope="module")
def model():
    from mlx_vlm.models.qwen3_5.config import ModelConfig, TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel

    mx.random.seed(0)
    text = TextConfig(
        model_type="qwen3_5_text",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        rms_norm_eps=1e-6,
        vocab_size=128,
        max_position_embeddings=512,
    )
    language = LanguageModel(
        text, ModelConfig(text_config=text, vision_config=None, model_type="qwen3_5")
    )
    mx.eval(language.parameters())
    return SharedTextModel(language)


def _read(model, tokens):
    cache = model.make_cache()
    model(mx.array([tokens]), cache=cache)
    mx.eval([c.state for c in cache])
    return cache


@pytest.mark.parametrize("step", [64, 8])  # one forward, and several
def test_rows_match_sessions_read_alone(model, step):
    import importlib

    generate = importlib.import_module("mlx_lm.generate")
    heads = [list(range(1, 31)), list(range(40, 52))]
    chunks = [[60, 61, 62], list(range(70, 90))]
    batch = generate.PromptProcessingBatch(
        model,
        uids=[0, 1],
        caches=[_read(model, head) for head in heads],
        tokens=[list(head) for head in heads],
        prefill_step_size=step,
    )
    batch.prompt(chunks)

    for row, (head, chunk) in enumerate(zip(heads, chunks)):
        alone = _read(model, head)
        model(mx.array([chunk]), cache=alone)
        together = batch.extract_cache(row)
        assert [getattr(c, "offset", None) for c in together] == [
            getattr(c, "offset", None) for c in alone
        ]
        for got, want in zip(together, alone):
            for a, b in zip(got.state, want.state):
                if hasattr(want, "offset"):
                    a, b = (x[..., : want.offset, :] for x in (a, b))
                assert mx.allclose(a, b, atol=1e-4).item()


def test_a_cache_longer_than_its_tokens_is_not_kept(model):
    store = MemoryAwarePrefixCache(
        model, MemoryCacheConfig(max_memory_mb=64, hybrid_reuse_max_entries=4)
    )
    cache = _read(model, list(range(1, 21)))
    assert store.store(list(range(1, 11)), cache) is False
    assert store.store(list(range(1, 21)), cache) is True


def test_a_saved_cache_of_the_wrong_length_is_rejected(model, monkeypatch):
    """Also when the first layer is recurrent and has no length."""
    cache = _read(model, list(range(1, 21)))
    assert not hasattr(cache[0], "offset")
    monkeypatch.setattr(memory_cache, "_load_prompt_cache_compat", lambda _: cache)
    assert memory_cache._load_persisted_entry("entry", 20, False) is cache
    with pytest.raises(ValueError, match=r"offset \(20\) != tokens length \(10\)"):
        memory_cache._load_persisted_entry("entry", 10, False)
