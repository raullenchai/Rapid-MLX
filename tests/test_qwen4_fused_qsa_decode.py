# SPDX-License-Identifier: Apache-2.0
"""Random-weight decode parity across QSA compression and budget boundaries."""

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from rapid_mlx.kernels import qwen4_fused_qsa_decode as fused
from rapid_mlx.models import qwen4_exp as q4
from rapid_mlx.models.qwen4_exp_cache import QSAIndexCache, Qwen4MTPIndexCache

pytestmark = [
    pytest.mark.requires_mlx,
    pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal"),
]
SWITCH = "RAPID_MLX_QWEN4_FUSED_QSA_DECODE"


def attention(
    large=False, dtype=mx.bfloat16, quantized=False, norm_dtype=mx.float32, budget=128
):
    qh, d, ih, idim = (16, 256, 4, 128) if large else (4, 64, 2, 64)
    args = q4.TextModelArgs(
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=qh,
        num_key_value_heads=2,
        head_dim=d,
        rope_parameters={"partial_rotary_factor": 64 / d},
        indexer_n_heads=ih,
        indexer_kv_heads=1,
        indexer_head_dim=idim,
        indexer_budget=budget,
        indexer_compress_ratio=4,
        layer_types=["full_attention"],
    )
    mx.random.seed(19)
    attn = q4.QSAAttention(args)
    attn.set_dtype(dtype)
    if quantized:
        nn.quantize(attn, group_size=64, bits=4)
    for norm in (
        attn.q_norm,
        attn.k_norm,
        attn.indexer.q_layernorm,
        attn.indexer.k_layernorm,
    ):
        norm.weight = (mx.random.normal(norm.weight.shape) * 0.05).astype(norm_dtype)
        norm.fast_rmsnorm_mode = "stock"
    attn.eval()
    mx.eval(attn.parameters())
    return attn


def inputs(length=1, batch=1, dtype=mx.bfloat16):
    return (
        mx.random.normal((batch, length, 128), key=mx.random.key(length + batch)) * 0.3
    ).astype(dtype)


def caches():
    index = QSAIndexCache(4)
    index.step = 3  # Exercise compressed bank growth during decode.
    return [KVCache(), index]


def close(a, b):
    mx.eval(a, b)
    tol = 0.008 if a.dtype == mx.bfloat16 else 0.001
    assert mx.allclose(
        a.astype(mx.float32), b.astype(mx.float32), atol=tol, rtol=tol
    ).item(), mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()


def compare_caches(left, right):
    close(left[0].keys, right[0].keys)
    close(left[0].values, right[0].values)
    close(left[1].raw_ring, right[1].raw_ring)
    close(left[1].compressed_keys, right[1].compressed_keys)
    assert left[0].offset == right[0].offset
    assert left[1]._offsets == right[1]._offsets
    assert left[1]._compressed_counts == right[1]._compressed_counts


@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize(
    "dtype,quantized,norm_dtype",
    [
        (mx.bfloat16, True, mx.float32),
        (mx.bfloat16, True, mx.bfloat16),
        (mx.bfloat16, False, mx.bfloat16),
        (mx.float16, False, mx.float16),
    ],
)
def test_prefill_decode_parity(monkeypatch, large, dtype, quantized, norm_dtype):
    attn = attention(large, dtype, quantized, norm_dtype)
    stock, fast = caches(), caches()
    before = [name for name, _ in tree_flatten(attn.parameters())]
    modules = [name for name, _ in attn.named_modules()]
    for step in range(13):
        x = inputs(8 if step == 0 else 1, dtype=dtype) + mx.array(step * 0.01, dtype)
        monkeypatch.setenv(SWITCH, "0")
        expected = attn(x, cache=stock)
        mx.eval(expected, stock[0].state, stock[1].state)
        monkeypatch.setenv(SWITCH, "1")
        actual = attn(x, cache=fast)
        close(actual, expected)
        compare_caches(stock, fast)
    assert attn.fused_qsa_decode_calls == 12
    assert before == [name for name, _ in tree_flatten(attn.parameters())]
    assert modules == [name for name, _ in attn.named_modules()]
    assert "_rapid_qsa_decode_plan" not in attn
    # Prefill still uses exactly the original projection parameters after rebinding.
    monkeypatch.setenv(SWITCH, "0")
    more = inputs(8, dtype=dtype)
    close(attn(more, cache=stock), attn(more, cache=fast))
    compare_caches(stock, fast)


def test_sparse_budget_transition(monkeypatch):
    attn = attention(budget=12)
    stock, fast = caches(), caches()
    for step in range(13):
        x = inputs(8 if step == 0 else 1) + mx.array(step * 0.01, mx.bfloat16)
        monkeypatch.setenv(SWITCH, "0")
        expected = attn(x, cache=stock)
        mx.eval(expected)
        monkeypatch.setenv(SWITCH, "1")
        actual = attn(x, cache=fast)
        close(actual, expected)
        compare_caches(stock, fast)
        assert attn.fused_qsa_decode_calls == step
    assert attn.fused_qsa_decode_fallback_reasons == {}


@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("norm_dtype", [mx.float32, mx.bfloat16])
def test_sparse_decode_parity(monkeypatch, large, dtype, quantized, norm_dtype):
    attn = attention(large, dtype, quantized, norm_dtype, budget=8)
    stock, fast = caches(), caches()
    for step in range(13):
        x = inputs(12 if step == 0 else 1, dtype=dtype) + mx.array(step * 0.01, dtype)
        monkeypatch.setenv(SWITCH, "0")
        expected = attn(x, cache=stock)
        mx.eval(expected, stock[0].state, stock[1].state)
        monkeypatch.setenv(SWITCH, "1")
        close(attn(x, cache=fast), expected)
        compare_caches(stock, fast)
    assert attn.fused_qsa_decode_calls == 12
    assert attn.fused_qsa_decode_fallback_reasons == {}


@pytest.mark.parametrize(
    "case,reason",
    [
        ("sparse_stage1", "sparse_opt_in"),
        ("sparse_splitk", "sparse_opt_in"),
        ("sparse_block", "sparse_opt_in"),
        ("sparse_padding", "index_cache"),
        ("sparse_offset", "offset"),
        ("sparse_physical_offset", "offset"),
        ("sparse_norm", "norm"),
        ("sparse_heads", "geometry"),
        ("sparse_topk", "geometry"),
        ("sparse_budget", "geometry"),
        ("disabled", "disabled"),
        ("batch", "input"),
        ("length", "input"),
        ("mask", "mask_or_rollback"),
        ("rollback", "mask_or_rollback"),
        ("norm", "norm"),
        ("quantized_cache", "cache"),
        ("padding", "index_cache"),
        ("valid_until", "index_cache"),
        ("journaling", "index_cache"),
        ("geometry", "geometry"),
        ("training", "device_or_training"),
        ("kv_offset", "offset"),
        ("raw_ring", "raw_ring"),
        ("inv_freq", "inv_freq"),
        ("index_offset", "offset"),
        ("compressed_cache", "compressed_cache"),
        ("projection", "projection"),
    ],
)
def test_declines_without_cache_mutation(monkeypatch, case, reason):
    monkeypatch.setenv(SWITCH, "1")
    attn = attention(budget=4 if case.startswith("sparse_") else 128)
    cache = caches()
    mx.eval(attn(inputs(8), cache=cache))
    x, kwargs = inputs(), {}
    if case in ("sparse_stage1", "sparse_splitk", "sparse_block"):
        env = {
            "sparse_stage1": "RAPID_MLX_QSA_STAGE1",
            "sparse_splitk": "RAPID_MLX_QSA_INDEXED_SPLITK",
            "sparse_block": "RAPID_MLX_QSA_BLOCK_SPARSE",
        }[case]
        monkeypatch.setenv(env, "1")
    elif case == "sparse_padding":
        cache[1].left_padding = mx.array([0], mx.int32)
    elif case == "sparse_offset":
        cache[1]._offsets[0] += 1
    elif case == "sparse_physical_offset":
        cache[0].offset += 1
        cache[1]._offsets[0] += 1
        cache[0]._idx = 8
    elif case == "sparse_norm":
        attn.indexer.q_layernorm.fast_rmsnorm_mode = "fast_fp32"
    elif case == "sparse_heads":
        attn.indexer.num_heads = 0
    elif case == "sparse_topk":
        attn.indexer.block_topk = 0
    elif case == "sparse_budget":
        attn.indexer.token_budget += 1
    elif case == "disabled":
        monkeypatch.setenv(SWITCH, "0")
    elif case == "batch":
        x = inputs(batch=2)
    elif case == "length":
        x = inputs(2)
    elif case == "mask":
        kwargs["mask"] = "causal"
    elif case == "rollback":
        kwargs["record_rollback"] = True
    elif case == "norm":
        attn.q_norm.fast_rmsnorm_mode = "fast_fp32"
    elif case == "quantized_cache":
        cache[0] = QuantizedKVCache(group_size=64, bits=4)
    elif case == "padding":
        cache[1]._pending_left_padding[0] = 1
    elif case == "valid_until":
        cache[1]._valid_until = [8]
    elif case == "journaling":
        cache[1].journals_every_update = True
    elif case == "geometry":
        attn.rotary_dim = 32
    elif case == "training":
        attn.train()
    elif case == "kv_offset":
        cache[0].offset = mx.array(cache[0].offset)
    elif case == "raw_ring":
        cache[1].raw_ring = cache[1].raw_ring.astype(mx.float16)
    elif case == "inv_freq":
        kwargs["inv_freq"] = mx.zeros((1,), mx.float32)
    elif case == "index_offset":
        cache[1]._offsets = [-1]
    elif case == "compressed_cache":
        cache[1].compressed_keys = cache[1].compressed_keys.astype(mx.float16)
    elif case == "projection":
        monkeypatch.setattr(fused, "_qkvi_plan", lambda *a: None)
    keys, values = cache[0].keys, cache[0].values
    compressed = cache[1].compressed_keys
    offset = cache[0].offset
    ring = cache[1].raw_ring
    counts = list(cache[1]._compressed_counts)
    kwargs.setdefault(
        "inv_freq",
        q4._qwen4_inverse_frequency(attn.rotary_dim, attn.indexer.rope_theta),
    )
    offsets = list(cache[1]._offsets)
    out, actual_reason = fused.fused_qsa_decode_forward(attn, x, *cache, **kwargs)
    assert out is None and actual_reason == reason
    assert cache[0].keys is keys and cache[0].values is values
    assert cache[1].compressed_keys is compressed
    assert cache[0].offset is offset
    assert cache[1].raw_ring is ring
    assert cache[1]._offsets == offsets
    assert cache[1]._compressed_counts == counts


@pytest.mark.parametrize("quantized", [False, True])
def test_plan_invalidation_and_declined_probe(monkeypatch, quantized):
    attn = attention(quantized=quantized)
    first = fused._qkvi_plan(attn, mx.bfloat16)
    assert first is not None
    assert fused._qkvi_plan(attn, mx.bfloat16) is first
    attn.q_proj.weight = attn.q_proj.weight + mx.ones_like(attn.q_proj.weight)
    second = fused._qkvi_plan(attn, mx.bfloat16)
    assert second is not None and second is not first
    x = inputs()
    expected = mx.concatenate(
        [
            p(x)
            for p in (attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj)
        ],
        axis=-1,
    )
    assert mx.array_equal(second(x).view(mx.uint16), expected.view(mx.uint16)).item()
    original = attn.k_proj.weight
    monkeypatch.setattr(mx, "array_equal", lambda *a: mx.array(False))
    attn.k_proj.weight = original + mx.zeros_like(original)
    replaced = attn.k_proj.weight
    assert fused._qkvi_plan(attn, mx.bfloat16) is None
    assert attn.k_proj.weight is replaced
    monkeypatch.setattr(
        mx, "concatenate", lambda *a, **kw: pytest.fail("re-probed declined refs")
    )
    assert fused._qkvi_plan(attn, mx.bfloat16) is None


@pytest.mark.parametrize(
    "batch,length,disabled", [(2, 1, False), (1, 2, False), (1, 1, True)]
)
def test_dispatch_bypass(monkeypatch, batch, length, disabled):
    attn = attention()
    monkeypatch.setenv(SWITCH, "0" if disabled else "1")
    monkeypatch.setattr(
        q4,
        "fused_qsa_decode_forward",
        lambda *a, **kw: pytest.fail("entered fused path"),
    )
    cache = (
        [KVCache(), QSAIndexCache(4, left_padding=[0] * batch)]
        if batch > 1
        else caches()
    )
    mx.eval(attn(inputs(length, batch), cache=cache))
    assert attn.fused_qsa_decode_calls == attn.fused_qsa_decode_fallbacks == 0


@pytest.mark.parametrize("case", ["mask", "rollback", "norm", "quantized_cache"])
def test_stock_fallback_parity(monkeypatch, case):
    attn = attention()
    stock, fast = caches(), caches()
    if case == "quantized_cache":
        stock[0] = QuantizedKVCache(group_size=64, bits=4)
        fast[0] = QuantizedKVCache(group_size=64, bits=4)
    for cache in (stock, fast):
        mx.eval(attn(inputs(8), cache=cache))
    kwargs = {}
    if case == "mask":
        kwargs["mask"] = "causal"
    elif case == "rollback":
        kwargs["record_rollback"] = True
    elif case == "norm":
        attn.q_norm.fast_rmsnorm_mode = "fast_fp32"
    monkeypatch.setenv(SWITCH, "0")
    expected = attn(inputs(), cache=stock, **kwargs)
    mx.eval(expected)
    monkeypatch.setenv(SWITCH, "1")
    actual = attn(inputs(), cache=fast, **kwargs)
    close(actual, expected)
    assert attn.fused_qsa_decode_calls == 0
    assert attn.fused_qsa_decode_fallbacks == 1
    for (_, a), (_, b) in zip(
        tree_flatten(stock[0].state), tree_flatten(fast[0].state)
    ):
        assert mx.array_equal(a, b).item()
    close(stock[1].raw_ring, fast[1].raw_ring)
    close(stock[1].compressed_keys, fast[1].compressed_keys)
    if case == "rollback":
        for (_, a), (_, b) in zip(
            tree_flatten(stock[1].rollback_state), tree_flatten(fast[1].rollback_state)
        ):
            if isinstance(a, mx.array):
                close(a, b)
            else:
                assert a == b


@pytest.mark.parametrize("quantized", [False, True])
def test_rebinding_preserves_prefill_projections(quantized):
    attn = attention(quantized=quantized)
    parts = (attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj)
    x = inputs(8)
    expected = [p(x) for p in parts]
    mx.eval(expected)
    assert fused._qkvi_plan(attn, x.dtype) is not None
    for p, before in zip(parts, expected):
        assert mx.array_equal(p(x).view(mx.uint16), before.view(mx.uint16)).item()


@pytest.mark.parametrize("change", ["bias", "mixed", "probe_error"])
def test_ineligible_plan_is_cached(monkeypatch, change):
    attn = attention()
    if change == "bias":
        attn.q_proj.bias = mx.zeros((attn.q_proj.weight.shape[0],), mx.bfloat16)
    elif change == "mixed":
        attn.q_proj = nn.QuantizedLinear.from_linear(attn.q_proj, group_size=64, bits=4)
    else:

        def fail(self, x):
            raise RuntimeError("projection probe unavailable")

        monkeypatch.setattr(fused._Plan, "__call__", fail)
    weights = [
        p.weight
        for p in (attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj)
    ]
    assert fused._qkvi_plan(attn, mx.bfloat16) is None
    monkeypatch.setattr(
        mx, "concatenate", lambda *a, **kw: pytest.fail("re-probed declined refs")
    )
    assert fused._qkvi_plan(attn, mx.bfloat16) is None
    assert all(
        p.weight is w
        for p, w in zip(
            (attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj), weights
        )
    )


def test_first_compression_allocates_bank(monkeypatch):
    """A short prompt reaches its first compressed row during fused decode."""
    attn = attention()
    stock, fast = caches(), caches()
    for step in range(4):
        x = inputs(2 if step == 0 else 1) + mx.array(step * 0.01, mx.bfloat16)
        monkeypatch.setenv(SWITCH, "0")
        expected = attn(x, cache=stock)
        mx.eval(expected)
        monkeypatch.setenv(SWITCH, "1")
        close(attn(x, cache=fast), expected)
        if step == 0:
            assert fast[1].compressed_keys is None
    assert attn.fused_qsa_decode_calls == 3
    compare_caches(stock, fast)


def test_mtp_head_cache_stays_trimmable_across_decode_steps(monkeypatch):
    """1.1.6 regression: the kernel bypassed the head's undo journal.

    Each single-token step on the MTP head's index cache must go through
    ``update`` so the cache can still trim back to the committed boundary.
    """
    monkeypatch.setenv(SWITCH, "1")
    attn = attention()
    cache = [KVCache(), Qwen4MTPIndexCache(4)]
    mx.eval(attn(inputs(8), cache=cache))
    for _ in range(6):
        mx.eval(attn(inputs(), cache=cache))
        assert cache[1].can_trim(1)
    assert attn.fused_qsa_decode_calls == 0
    assert attn.fused_qsa_decode_fallback_reasons == {"index_cache": 6}
    before = cache[1]._offsets[0]
    cache[1].trim(1)
    assert cache[1]._offsets[0] == before - 1
