# SPDX-License-Identifier: Apache-2.0
"""PLE decode preserves outputs and recurrent state across speculation."""

import numpy as np
import pytest

pytestmark = pytest.mark.requires_mlx
mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from rapid_mlx.models import qwen4_exp as qwen  # noqa: E402
from rapid_mlx.models.qwen4_exp_cache import Qwen4ExpStateCache  # noqa: E402
from tests.test_qwen4_exp_vendored import _ple_args  # noqa: E402


class StockNGram(qwen.NGramEmbedding):
    def compute_ids(self, input_ids, cache=None, *, record_rollback=False):
        # The original history update and hash calculation, without compilation
        # across the state update. Rollback still uses the production path.
        if record_rollback or cache is None or cache[3] is None:
            return super().compute_ids(
                input_ids, cache, record_rollback=record_rollback
            )
        history = mx.concatenate([cache[3], input_ids.astype(mx.int64)], axis=1)
        cache[3] = mx.contiguous(history[:, -self.context_len :])
        return qwen._ngram_ids(
            history,
            self.layer_multipliers,
            self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets,
            self.eos_token_ids,
            self.ngram_size,
            self.heads_per_ngram,
        )


@pytest.fixture(params=["quantized", "float32", "bfloat16"])
def layers(request):
    dtype = mx.float32 if request.param == "float32" else mx.bfloat16
    args = _ple_args(
        hidden_size=64,
        hc_count=4,
        ngram_size=3,
        heads_per_ngram=8,
        ple_embed_dim=512,
        split_ngram_parts=16,
        make_ngram_vocab_size_divisible_by=16,
    )
    mx.random.seed(17)
    reference = qwen.PLELayer(args, ple_layer_index=0)
    reference.apply(
        lambda p: (
            mx.random.normal(p.shape).astype(dtype) * 0.1
            if mx.issubdtype(p.dtype, mx.floating)
            else p
        )
    )
    for norm in (reference.norm_key, reference.norm_query, reference.norm_conv):
        norm.set_fast_rmsnorm_mode("stock")
    if request.param == "quantized":
        nn.quantize(reference.ple_embedding.ngram_embedding, group_size=32, bits=4)
        reference.key_proj = reference.key_proj.to_quantized(group_size=64, bits=4)
        reference.value_proj = reference.value_proj.to_quantized(group_size=64, bits=4)
    import copy

    packed = copy.deepcopy(reference)
    clean = copy.deepcopy(reference)
    for layer in (reference, clean):
        layer.ple_embedding.__class__ = StockNGram
    assert packed.ple_embedding.pack_column_tables()
    return reference, packed, clean, dtype


def assert_same(actual, expected, cache, reference_cache):
    assert actual.dtype == expected.dtype
    assert mx.array_equal(actual, expected).item()
    for slot in (2, 3):
        assert cache[slot].dtype == reference_cache[slot].dtype
        assert mx.array_equal(cache[slot], reference_cache[slot]).item()


def step(layers, caches, tokens, hidden, **kwargs):
    outputs = [
        layer(hidden, tokens, cache, **kwargs) for layer, cache in zip(layers, caches)
    ]
    mx.eval(outputs, [cache.state for cache in caches])
    for output, cache in zip(outputs[1:], caches[1:]):
        assert_same(output, outputs[0], cache, caches[0])
    return outputs


def inputs(tokens, dtype):
    ids = mx.array([tokens])
    return ids, mx.random.normal((1, len(tokens), 256)).astype(dtype)


def prefill_decode(layers, caches, dtype):
    step(layers, caches, *inputs([1, 2, 31, 4, 5], dtype))
    for token in [6, 7, 31, 8, 9, 10]:
        step(layers, caches, *inputs([token], dtype))


def test_prefill_and_six_decode_steps(layers):
    reference, packed, _, dtype = layers
    prefill_decode(
        [reference, packed], [Qwen4ExpStateCache(4) for _ in range(2)], dtype
    )


def test_verify_rollback_matches_clean_history(layers):
    reference, packed, clean, dtype = layers
    caches = [Qwen4ExpStateCache(4) for _ in range(3)]
    prefill_decode([reference, packed, clean], caches, dtype)
    tokens, hidden = inputs([11, 31, 12, 13], dtype)
    verified = step(
        [reference, packed], caches[:2], tokens, hidden, record_rollback=True
    )
    accepted = clean(hidden[:, :2], tokens[:, :2], caches[2])
    for output, cache in zip(verified, caches[:2]):
        for slot in (0, 1):
            cache.record_slot_snapshots(
                slot, [mx.zeros((1, 1)) for _ in range(3)], finalize=slot == 1
            )
        cache.restore_rollback(n_to_drop=2, verify_size=4)
        assert_same(output[:, :2], accepted, cache, caches[2])
    for token in [14, 15, 16]:
        step([reference, packed, clean], caches, *inputs([token], dtype))


@pytest.mark.parametrize("fallback", ["rollback", "lengths", "missing_state"])
def test_compute_ids_fallbacks(layers, fallback, monkeypatch):
    reference, packed, _, _ = layers
    embeddings = [layer.ple_embedding for layer in (reference, packed)]
    caches = [Qwen4ExpStateCache(4) for _ in range(2)]
    for embedding, cache in zip(embeddings, caches):
        embedding.compute_ids(mx.array([[1, 31, 2]]), cache)
        if fallback == "lengths":
            cache.lengths = mx.array([1])
        elif fallback == "missing_state":
            cache[3] = None

    def forbidden(*args, **kwargs):
        pytest.fail("compiled IDs must not run for this fallback")

    monkeypatch.setattr(qwen, "_ngram_ids_and_state", forbidden)
    # Call the stock implementation directly to include its lengths handling.
    expected = qwen.NGramEmbedding.compute_ids(
        embeddings[0],
        mx.array([[3, 31, 4]]),
        caches[0],
        record_rollback=fallback == "rollback",
    )
    actual = embeddings[1].compute_ids(
        mx.array([[3, 31, 4]]), caches[1], record_rollback=fallback == "rollback"
    )
    assert mx.array_equal(actual, expected).item()
    assert mx.array_equal(caches[1][3], caches[0][3]).item()


@pytest.mark.parametrize("shape", [(0, 3, 16), (2, 0, 16), (2, 3, 16)])
def test_lookup_shapes(layers, shape):
    reference, packed, _, _ = layers
    emb = packed.ple_embedding
    rng = np.random.default_rng(1)
    starts = emb.ngram_heads_offsets.tolist()
    sizes = emb.ngram_heads_vocab_sizes.tolist()
    ids = mx.array(
        np.stack(
            [rng.integers(s, s + n, size=shape[:-1]) for s, n in zip(starts, sizes)],
            axis=-1,
        )
    )
    table = emb.ngram_embedding
    actual = table(ids)
    if not ids.size:
        assert actual.shape == (*shape, 32)
        assert actual.size == 0
    else:
        expected = reference.ple_embedding.ngram_embedding(ids)
        assert actual.shape == expected.shape
        assert mx.array_equal(actual, expected).item()
        saved = table._column_metal_cache
        assert mx.array_equal(table(ids.astype(mx.int32)), expected).item()
        assert table._column_metal_cache is saved


def test_leading_alias_retains_address():
    array = mx.arange(256, dtype=mx.float32).reshape(32, 8)
    mx.eval(array)
    view = qwen._leading_row_alias(array)
    assert view.size >= 8
    assert memoryview(view).c_contiguous
    assert (
        np.frombuffer(memoryview(view), dtype=np.uint8).ctypes.data
        == np.frombuffer(memoryview(array), dtype=np.uint8).ctypes.data
    )
    small = mx.ones((1, 4))
    assert qwen._leading_row_alias(small) is small


def test_cpu_lookup_fallback(layers, monkeypatch):
    reference, packed, _, _ = layers
    tokens = mx.array([[1, 31, 2]])
    ids = reference.ple_embedding.compute_ids(tokens)

    def forbidden(*args, **kwargs):
        pytest.fail("CPU lookup must not build a Metal kernel")

    monkeypatch.setattr(qwen, "_ple_quant_column_gather_kernel", forbidden)
    monkeypatch.setattr(qwen, "_ple_dense_column_gather_kernel", forbidden)
    device = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        expected = reference.ple_embedding.ngram_embedding(ids)
        actual = packed.ple_embedding.ngram_embedding(ids)
        assert mx.array_equal(actual, expected).item()
    finally:
        mx.set_default_device(device)


@pytest.mark.parametrize("quantized", [False, True])
def test_tiny_column_tables(quantized):
    import copy

    # Quantized scales/biases and dense weights have six elements, so Metal
    # may bind them in constant address space instead of device address space.
    reference = qwen.ShardedEmbedding(6, 64 if quantized else 2, 2)
    if quantized:
        nn.quantize(reference, group_size=32, bits=4)
    packed = copy.deepcopy(reference)
    assert packed.pack_columns([(0, 3), (3, 6)])
    leaf = "scales" if quantized else "weight"
    assert all(table[leaf].size == 6 for table in packed.column_tables)
    ids = mx.array([[0, 5], [2, 3]], dtype=mx.int64)
    expected = reference(ids)
    actual = packed(ids)
    assert actual.shape == expected.shape
    assert mx.array_equal(actual, expected).item()
    assert packed._column_metal_cache is not None


def test_column_cache_rebuilds_after_table_tensor_swap():
    reference = qwen.ShardedEmbedding(6, 2, 2)
    packed = qwen.ShardedEmbedding(6, 2, 2)
    packed.update(reference.parameters())
    assert packed.pack_columns([(0, 3), (3, 6)])
    ids = mx.array([[0, 5], [2, 3]], dtype=mx.int64)
    assert mx.array_equal(packed(ids), reference(ids)).item()
    saved = packed._column_metal_cache
    assert saved is not None

    # Replace a packed tensor in place (same table list): the cached aliases
    # must not keep serving the old weights.
    table = packed.column_tables[0]
    table["weight"] = table["weight"] + 1
    actual = packed(ids)
    assert packed._column_metal_cache is not saved
    device = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        expected = packed(ids)
    finally:
        mx.set_default_device(device)
    assert not mx.array_equal(actual, reference(ids)).item()
    assert mx.array_equal(actual, expected).item()
