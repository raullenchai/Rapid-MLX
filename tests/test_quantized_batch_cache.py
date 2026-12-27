"""Numerical-equivalence tests for QuantizedBatchKVCache (#1197).

Strategy
--------
``QuantizedBatchKVCache`` stores quantized KV and returns packed triples to the
fused quantized-attention dispatcher, so three invariants are checked:

1. **Bookkeeping is bit-exact vs BatchKVCache.** ``offset`` / ``left_padding`` /
   ``_idx`` / ``make_mask`` / ``nbytes>`` structure never touch quantization, so
   they must match mlx-lm's ``BatchKVCache`` exactly under the same op sequence.

2. **KV content equals a per-chunk quantize round-trip.** Because the sequence
   axis is 1:1 with tokens in the packed tensor, the value returned for a written
   chunk is exactly ``dequantize(quantize(chunk))`` — deterministic, so the
   comparison is bit-exact (max-abs-diff == 0), not merely "close".

3. **Model attention takes the fused packed path.** The public attention
   dispatcher sees the cache's ``bits``/``group_size`` metadata and invokes
   quantized SDPA without materializing the full BF16 history.
"""

import sys

import pytest

pytest.importorskip("mlx")
pytestmark = pytest.mark.requires_mlx


import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache

import rapid_mlx.quantized_batch_cache as qbc
from rapid_mlx.quantized_batch_cache import (
    QuantizedBatchKVCache,
    _dequantize,
    _QuantizableKVCache,
    _quantize,
)

GS = 64
BITS = 8
H = 2
D = 64


def _kv(b, n, seed):
    mx.random.seed(seed)
    k = mx.random.normal((b, H, n, D)).astype(mx.bfloat16)
    v = mx.random.normal((b, H, n, D)).astype(mx.bfloat16)
    return k, v


def _qrt(x, gs=GS, bits=BITS):
    """Reference: what a quantize->dequantize round-trip yields for x."""
    return _dequantize(_quantize(x, gs, bits), gs, bits)


def _max_abs(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


def _deq(cache, triple):
    """Dequantize an update_and_fetch return (quantized triples, #1751)."""
    return _dequantize(list(triple), cache._q_group_size, cache._q_bits)


def test_supported_cache_types_without_optional_vision_runtime(monkeypatch):
    """The base install keeps mlx-lm and vendored cache support without mlx-vlm.

    The vendored cache classes ship with the repo, so they remain qualified
    even when the optional ``mlx_vlm`` distribution is absent; its upstream
    namespace is the only one that drops out.
    """
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    from rapid_mlx.models.mlx_vlm_vendored.cache import (
        KVCache as VendoredKVCache,
    )
    from rapid_mlx.models.mlx_vlm_vendored.cache import (
        RotatingKVCache as VendoredRotatingKVCache,
    )
    from rapid_mlx.quantized_batch_cache import supported_kv_cache_types

    monkeypatch.setitem(sys.modules, "mlx_vlm.models.cache", None)
    plain, rotating = supported_kv_cache_types()

    assert plain == (KVCache, VendoredKVCache)
    assert rotating == (RotatingKVCache, VendoredRotatingKVCache)


def _ref_attention_fp32(queries, k, v, mask):
    """Hand-composed fp32 GQA attention with an explicitly aligned mask.

    ``mask`` is the rank-4 batched mask ``[B, 1, L, S]``; alignment against
    the GQA-expanded scores is done here the *correct* way so the fused
    path can be compared against unambiguous semantics."""
    q32 = queries.astype(mx.float32)
    k32 = k.astype(mx.float32)
    v32 = v.astype(mx.float32)
    B, n_q, L, Dh = q32.shape
    n_kv = k32.shape[1]
    rep_ = n_q // n_kv
    q32 = q32.reshape(B, n_kv, rep_, L, Dh)
    scores = q32 @ mx.expand_dims(k32, 2).swapaxes(-1, -2)
    scores = mx.where(mask[:, None], scores, mx.finfo(mx.float32).min)
    probs = mx.softmax(scores, axis=-1, precise=True)
    out = probs @ mx.expand_dims(v32, 2)
    return out.reshape(B, n_q, L, Dh)


# --- update_and_fetch --------------------------------------------------------


def test_single_update_matches_quant_roundtrip():
    B, n = 3, 40
    k, v = _kv(B, n, 0)
    q = QuantizedBatchKVCache([0, 0, 0], GS, BITS)
    qk, qv = q.update_and_fetch(k, v)
    # Fused read (#1751): returns are the quantized triples.
    assert isinstance(qk, tuple) and len(qk) == 3
    ok, ov = _deq(q, qk), _deq(q, qv)
    assert ok.shape == (B, H, n, D)
    assert _max_abs(ok, _qrt(k)) == 0.0
    assert _max_abs(ov, _qrt(v)) == 0.0


def test_multi_chunk_crosses_capacity_growth():
    # step=256; write chunks that force a capacity grow + partial-step trim path.
    B = 2
    q = QuantizedBatchKVCache([0, 0], GS, BITS)
    ref_k_chunks, ref_v_chunks = [], []
    total = 0
    for i, n in enumerate([100, 200, 50, 300]):  # crosses 256 boundary
        k, v = _kv(B, n, 10 + i)
        qk, qv = q.update_and_fetch(k, v)
        ok, ov = _deq(q, qk), _deq(q, qv)
        ref_k_chunks.append(_qrt(k))
        ref_v_chunks.append(_qrt(v))
        total += n
        assert q.size() == total
        assert ok.shape == (B, H, total, D)
        # full-history dequant equals concat of per-chunk round-trips
        assert _max_abs(ok, mx.concatenate(ref_k_chunks, axis=2)) == 0.0
        assert _max_abs(ov, mx.concatenate(ref_v_chunks, axis=2)) == 0.0


def test_offset_and_idx_match_batchkvcache():
    B = 3
    lp = [2, 0, 5]
    q = QuantizedBatchKVCache(lp, GS, BITS)
    b = BatchKVCache(lp)
    for i, n in enumerate([30, 30]):
        k, v = _kv(B, n, 100 + i)
        q.update_and_fetch(k, v)
        b.update_and_fetch(k, v)
    assert q._idx == b._idx
    assert mx.array_equal(q.offset, b.offset)
    assert mx.array_equal(q.left_padding, b.left_padding)


# --- make_mask (must be bit-exact; no quantization involved) ------------------


def test_make_mask_matches_batchkvcache():
    B = 3
    lp = [1, 4, 0]
    q = QuantizedBatchKVCache(lp, GS, BITS)
    b = BatchKVCache(lp)
    k, v = _kv(B, 20, 7)
    q.update_and_fetch(k, v)
    b.update_and_fetch(k, v)
    mq = q.make_mask(1)
    mb = b.make_mask(1)
    assert mq.shape == mb.shape
    assert mx.array_equal(mq, mb)


def test_make_mask_is_symbolic_only_for_an_unpadded_multi_row_block():
    k, v = _kv(2, 20, 7)
    plain = QuantizedBatchKVCache([0, 0], GS, BITS)
    plain.update_and_fetch(k, v)
    reference = BatchKVCache([0, 0])
    reference.update_and_fetch(k, v)

    assert plain.make_mask(6) == "causal"
    assert plain.make_mask(6, window_size=None) == "causal"
    # Decode, an explicit array request, a window and padding keep the array.
    for kwargs in (
        {"n": 1},
        {"n": 6, "return_array": True},
        {"n": 6, "window_size": 4},
    ):
        n = kwargs.pop("n")
        assert mx.array_equal(
            plain.make_mask(n, **kwargs), reference.make_mask(n, **kwargs)
        )
    padded = QuantizedBatchKVCache([0, 3], GS, BITS)
    padded.update_and_fetch(k, v)
    assert isinstance(padded.make_mask(6), mx.array)
    pending = QuantizedBatchKVCache([0, 0], GS, BITS)
    pending.prepare(right_padding=[0, 2])
    assert isinstance(pending.make_mask(6), mx.array)


def test_symbolic_mask_selects_the_rows_the_array_mask_does():
    k, v = _kv(1, 20, 7)
    cache = QuantizedBatchKVCache([0], GS, BITS)
    cache.update_and_fetch(k, v)
    array = cache.make_mask(6, return_array=True)
    assert cache.make_mask(6) == "causal"
    expected = mx.arange(20, 26)[:, None] >= mx.arange(26)[None]
    assert mx.array_equal(mx.broadcast_to(array, (1, 1, 6, 26))[0, 0], expected)


# --- prepare with left padding ----------------------------------------------


def test_prepare_left_padding_matches():
    q = QuantizedBatchKVCache([0, 0], GS, BITS)
    b = BatchKVCache([0, 0])
    q.prepare(left_padding=[3, 1])
    b.prepare(left_padding=[3, 1])
    assert mx.array_equal(q.offset, b.offset)
    assert mx.array_equal(q.left_padding, b.left_padding)


def test_prepare_left_padding_on_nonempty_raises():
    q = QuantizedBatchKVCache([0], GS, BITS)
    q.update_and_fetch(*_kv(1, 5, 1))
    with pytest.raises(ValueError):
        q.prepare(left_padding=[1])


# --- trim --------------------------------------------------------------------


def test_trim_matches_batchkvcache():
    B = 2
    q = QuantizedBatchKVCache([0, 0], GS, BITS)
    b = BatchKVCache([0, 0])
    k, v = _kv(B, 50, 3)
    q.update_and_fetch(k, v)
    b.update_and_fetch(k, v)
    assert q.trim(10) == b.trim(10)
    assert q._idx == b._idx
    assert mx.array_equal(q.offset, b.offset)


# --- filter (row select + left-shift) ---------------------------------------


def test_filter_matches_batchkvcache():
    B = 4
    lp = [0, 3, 1, 2]
    q = QuantizedBatchKVCache(lp, GS, BITS)
    b = BatchKVCache(lp)
    k, v = _kv(B, 25, 9)
    qk_full, _ = q.update_and_fetch(k, v)
    b.update_and_fetch(k, v)

    keep = [0, 2]
    q.filter(keep)
    b.filter(keep)

    assert q._idx == b._idx
    assert mx.array_equal(q.offset, b.offset)
    assert mx.array_equal(q.left_padding, b.left_padding)
    # Content check: the dequantized kept rows must equal the bf16 BatchKVCache's
    # kept rows put through the same quant round-trip — proves filter() selected
    # the RIGHT rows and preserved their KV, not merely the batch dimension.
    qk_kept = _dequantize(q._slice_seq(q.keys, q._idx), GS, BITS)
    assert qk_kept.shape[0] == 2
    ref_k = _qrt(b.keys[..., : b._idx, :])
    ref_v = _qrt(b.values[..., : b._idx, :])
    assert _max_abs(qk_kept, ref_k) == 0.0
    qv_kept = _dequantize(q._slice_seq(q.values, q._idx), GS, BITS)
    assert _max_abs(qv_kept, ref_v) == 0.0


# --- extend ------------------------------------------------------------------


def test_extend_matches_batchkvcache_bookkeeping():
    qa = QuantizedBatchKVCache([0, 0], GS, BITS)
    qb = QuantizedBatchKVCache([0], GS, BITS)
    ba = BatchKVCache([0, 0])
    bb = BatchKVCache([0])

    ka, va = _kv(2, 40, 11)
    kb, vb = _kv(1, 25, 12)
    qa.update_and_fetch(ka, va)
    qb.update_and_fetch(kb, vb)
    ba.update_and_fetch(ka, va)
    bb.update_and_fetch(kb, vb)

    qa.extend(qb)
    ba.extend(bb)

    assert qa._idx == ba._idx
    assert mx.array_equal(qa.offset, ba.offset)
    assert mx.array_equal(qa.left_padding, ba.left_padding)
    assert qa.keys[0].shape[0] == 3  # batch grew to 3 rows


def test_extend_both_empty():
    qa = QuantizedBatchKVCache([1, 2], GS, BITS)
    qb = QuantizedBatchKVCache([0], GS, BITS)
    qa.extend(qb)
    assert qa.offset.shape[0] == 3
    assert qa.left_padding.shape[0] == 3
    assert qa.keys is None


# --- merge (single-seq -> batch) --------------------------------------------


def _seq_cache(n, seed):
    from mlx_lm.models.cache import KVCache

    c = KVCache()
    k, v = _kv(1, n, seed)
    c.update_and_fetch(k, v)
    return c


def test_merge_bookkeeping_matches_batchkvcache():
    caches_q = [_seq_cache(10, 1), _seq_cache(30, 2), _seq_cache(20, 3)]
    caches_b = [_seq_cache(10, 1), _seq_cache(30, 2), _seq_cache(20, 3)]
    q = QuantizedBatchKVCache.merge(caches_q, GS, BITS)
    b = BatchKVCache.merge(caches_b)
    assert q.size() == b.size()
    assert mx.array_equal(q.offset, b.offset)
    assert mx.array_equal(q.left_padding, b.left_padding)


def test_merge_empty_returns_quantized():
    from mlx_lm.models.cache import KVCache

    q = QuantizedBatchKVCache.merge([KVCache(), KVCache()], GS, BITS)
    assert isinstance(q, QuantizedBatchKVCache)
    assert q.empty()
    # subsequent update quantizes from token 0
    q.update_and_fetch(*_kv(2, 5, 1))
    assert not q.empty()


# --- extract -----------------------------------------------------------------


def test_extract_row_roundtrips():
    B = 3
    lp = [0, 2, 1]
    q = QuantizedBatchKVCache(lp, GS, BITS)
    q.update_and_fetch(*_kv(B, 15, 5))
    idx, pad = 1, lp[1]
    single = q.extract(idx)
    assert single.keys.shape[0] == 1
    assert single.offset == single.keys.shape[2]
    # Content: extract must return the dequantized stored row `idx`, sliced past
    # its left padding — proves it picked the RIGHT row and real (non-zero) KV,
    # not just a correctly-shaped tensor.
    exp_k = _dequantize([m[idx : idx + 1] for m in q.keys], GS, BITS)[
        :, :, pad : q._idx, :
    ]
    exp_v = _dequantize([m[idx : idx + 1] for m in q.values], GS, BITS)[
        :, :, pad : q._idx, :
    ]
    assert single.keys.shape[2] == q._idx - pad
    assert _max_abs(single.keys, exp_k) == 0.0
    assert _max_abs(single.values, exp_v) == 0.0
    assert float(mx.max(mx.abs(single.keys.astype(mx.float32)))) > 0.0  # not zeros


def test_extract_empty_cache_returns_empty_kvcache():
    # codex #2: a request cancelled before its first write reaches extract() on
    # the empty cache merge() produced (keys is None). Must return an empty
    # KVCache, not raise TypeError iterating None.
    from mlx_lm.models.cache import KVCache

    q = QuantizedBatchKVCache.merge([KVCache(), KVCache()], GS, BITS)
    assert q.keys is None
    single = q.extract(0)
    assert isinstance(single, KVCache)
    assert single.keys is None and single.values is None


# --- empty-cache / dtype / fallback edge cases (pr_validate codex review) ----


def test_empty_cache_state_is_none_pair():
    # BLOCKING: reconstruction dequantizes state[0]; an empty cache MUST expose
    # (None, None, ...) so the scheduler restores an empty KVCache instead of
    # dequantizing None.
    from mlx_lm.models.cache import KVCache

    q = QuantizedBatchKVCache.merge([KVCache(), KVCache()], GS, BITS)
    k, v, off, lp = q.state
    assert k is None and v is None


def test_scheduler_reconstructs_empty_quantized_cache():
    # BLOCKING (end-to-end): the scheduler's reconstruction branch must restore
    # an empty QuantizedBatchKVCache snapshot to an empty KVCache without
    # dequantizing None.
    from mlx_lm.models.cache import KVCache

    from rapid_mlx.scheduler import Scheduler

    q = QuantizedBatchKVCache([0], GS, BITS)  # empty, never written
    layer_state = {
        "state": q.state,  # (None, None, offset, left_padding)
        "meta_state": q.meta_state,
        "class_ref": QuantizedBatchKVCache,
    }
    sched = Scheduler.__new__(Scheduler)
    out = sched._reconstruct_cache_from_states([layer_state])
    assert out is not None
    assert isinstance(out[0], KVCache)
    assert out[0].keys is None
    assert out[0].offset == 0


def test_finalize_on_empty_cache_no_write():
    # NIT: prepare(right_padding=...) then finalize() with no write must settle
    # padding bookkeeping without iterating None storage.
    q = QuantizedBatchKVCache([0, 0], GS, BITS)
    q.prepare(right_padding=[1, 0])
    q.finalize()  # must not raise
    assert q.keys is None
    assert q._right_padding is None


def test_merge_falls_back_to_bf16_on_incompatible_dims():
    # NIT: head_dim=80 admits no supported group size -> merge must degrade to a
    # plain BatchKVCache instead of raising on the first write.
    from mlx_lm.generate import BatchKVCache as _BatchKVCache
    from mlx_lm.models.cache import KVCache

    def _seq(dim, n, seed):
        c = KVCache()
        mx.random.seed(seed)
        x = mx.random.normal((1, H, n, dim)).astype(mx.bfloat16)
        c.update_and_fetch(x, x)
        return c

    merged = QuantizedBatchKVCache.merge([_seq(80, 6, 1), _seq(80, 4, 2)], GS, BITS)
    assert isinstance(merged, _BatchKVCache)
    assert not isinstance(merged, QuantizedBatchKVCache)


def test_merge_preserves_distinct_key_value_dtypes():
    # NIT: keys/values may carry different dtypes (MLA-like); merge must not cast
    # values to the key dtype.
    from mlx_lm.models.cache import KVCache

    def _seq(kd, vd, kdt, vdt, n, seed):
        c = KVCache()
        mx.random.seed(seed)
        c.keys = mx.random.normal((1, H, n, kd)).astype(kdt)
        c.values = mx.random.normal((1, H, n, vd)).astype(vdt)
        c.offset = n
        return c

    # keys bf16, values float16 — both head_dim 64 (quantizes cleanly).
    merged = QuantizedBatchKVCache.merge(
        [_seq(64, 64, mx.bfloat16, mx.float16, 5, 1)], GS, BITS
    )
    # scales carry the source dtype; values scales must stay float16, keys bfloat16
    assert merged.keys[1].dtype == mx.bfloat16
    assert merged.values[1].dtype == mx.float16


# --- state round-trip --------------------------------------------------------


def test_state_roundtrip_preserves_content():
    B = 2
    q = QuantizedBatchKVCache([0, 0], GS, BITS)
    k, v = _kv(B, 20, 6)
    qk, _qv = q.update_and_fetch(k, v)
    out_k = _deq(q, qk)
    st = q.state

    q2 = QuantizedBatchKVCache([0, 0], GS, BITS)
    q2.state = st
    q2.meta_state = q.meta_state
    assert q2._idx == q._idx
    out_k2 = _dequantize(q2._slice_seq(q2.keys, q2._idx), GS, BITS)
    assert _max_abs(out_k, out_k2) == 0.0


# --- nbytes ------------------------------------------------------------------


@pytest.mark.parametrize("bits,ratio", [(8, 0.6), (4, 0.35)])
def test_nbytes_smaller_than_bf16(bits, ratio):
    B, n = 2, 512
    q = QuantizedBatchKVCache([0, 0], GS, bits)
    b = BatchKVCache([0, 0])
    k, v = _kv(B, n, 4)
    q.update_and_fetch(k, v)
    b.update_and_fetch(k, v)
    # quantized resident footprint must be well below bf16
    assert q.nbytes < b.nbytes * ratio


# --- _QuantizableKVCache wiring ---------------------------------------------


def test_quantizable_kvcache_merge_builds_quantized_batch():
    a = _QuantizableKVCache(GS, BITS)
    b = _QuantizableKVCache(GS, BITS)
    a.update_and_fetch(*_kv(1, 10, 1))
    b.update_and_fetch(*_kv(1, 20, 2))
    merged = _QuantizableKVCache.merge([a, b])
    assert isinstance(merged, QuantizedBatchKVCache)
    assert merged.size() == 20
    assert merged._q_group_size == GS and merged._q_bits == BITS


def test_quantizable_kvcache_empty_merge():
    a = _QuantizableKVCache(GS, BITS)
    b = _QuantizableKVCache(GS, BITS)
    merged = _QuantizableKVCache.merge([a, b])
    assert isinstance(merged, QuantizedBatchKVCache)
    assert merged.empty()


# --- packed hand-over (#6162) -------------------------------------------------


def _stored_layer(n, seed, bits=4):
    """A prefix-cache layer as ``_quantize_cache`` stores it."""
    from mlx_lm.models.cache import KVCache

    plain = KVCache()
    plain.keys, plain.values = _kv(1, n, seed)
    plain.offset = n
    return plain.to_quantized(group_size=GS, bits=bits)


def test_packed_layer_becomes_the_live_cache_without_requantizing():
    from rapid_mlx.quantized_batch_cache import _PackedKVCache

    stored = _stored_layer(10, 1)
    merged = _PackedKVCache.merge([_PackedKVCache.adopt(stored)])

    assert isinstance(merged, QuantizedBatchKVCache)
    assert merged.size() == 10 and merged.offset.tolist() == [10]
    assert (merged.group_size, merged.bits) == (GS, 4)
    for live, kept in zip(merged.keys + merged.values, [*stored.keys, *stored.values]):
        assert mx.array_equal(live, kept)

    # The adopted prefix stays intact while the live cache grows past it.
    keys, _ = merged.update_and_fetch(*_kv(1, 3, 2))
    assert merged.size() == 13
    assert mx.array_equal(keys[0][..., :10, :], stored.keys[0])


def test_packed_layer_trimmed_before_insertion_drops_the_tail():
    from rapid_mlx.quantized_batch_cache import _PackedKVCache

    stored = _stored_layer(10, 1)
    packed = _PackedKVCache.adopt(stored)
    assert packed.size() == 10
    assert packed.is_trimmable() and packed.trim(1) == 1
    assert packed.size() == 9

    merged = _PackedKVCache.merge([packed])

    assert merged.size() == 9 and merged._capacity() == 9
    assert mx.array_equal(merged.keys[0], stored.keys[0][..., :9, :])


def _restored_row(n, seed, bits=4):
    """A normal prefix hit: full precision, quantized when the batch merges."""
    row = _QuantizableKVCache(GS, bits)
    row.keys, row.values = _kv(1, n, seed)
    row.offset = n
    return row


@pytest.mark.parametrize("packed_first", [True, False])
@pytest.mark.parametrize("other", ["packed", "restored", "fresh"])
def test_packed_row_sharing_a_batch_keeps_its_prefix(packed_first, other):
    # The merge is driven by whichever row comes first, so a packed row has to
    # survive next to every kind of row in either position.
    from mlx_lm.generate import _merge_caches

    from rapid_mlx.quantized_batch_cache import _PackedKVCache

    stored = _stored_layer(6, 1)
    packed = _PackedKVCache.adopt(stored)
    companion = {
        "packed": lambda: _PackedKVCache.adopt(_stored_layer(4, 2)),
        "restored": lambda: _restored_row(4, 2),
        "fresh": lambda: _QuantizableKVCache(GS, 4),
    }[other]()
    rows = [packed, companion] if packed_first else [companion, packed]

    (merged,) = _merge_caches([[row] for row in rows])

    assert isinstance(merged, QuantizedBatchKVCache)
    assert merged.size() == 6 and merged.bits == 4
    row = 0 if packed_first else 1
    assert merged.left_padding.tolist()[row] == 0
    kept = _dequantize([m[row : row + 1] for m in merged.keys], GS, 4)
    assert _max_abs(kept, _dequantize(list(stored.keys), GS, 4)) < 0.2


def test_empty_packed_row_merges_to_an_empty_batch():
    from rapid_mlx.quantized_batch_cache import _PackedKVCache

    empty = _PackedKVCache.merge([_PackedKVCache(GS, 4)])

    assert isinstance(empty, QuantizedBatchKVCache) and empty.empty()


def test_packed_handover_compatible_requires_the_live_format_on_every_layer():
    from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache

    from rapid_mlx.quantized_batch_cache import packed_handover_compatible

    recurrent = ArraysCache(size=2)
    plain = KVCache()
    plain.keys, plain.values = _kv(1, 4, 3)

    assert packed_handover_compatible([_stored_layer(4, 1), recurrent], GS, 4)
    assert not packed_handover_compatible([_stored_layer(4, 1)], GS, 8)
    assert not packed_handover_compatible([_stored_layer(4, 1)], 32, 4)
    assert not packed_handover_compatible([_stored_layer(4, 1), plain], GS, 4)
    assert not packed_handover_compatible([QuantizedKVCache(GS, 4)], GS, 4)
    # Nothing packed at all: there is no quantized state to hand over.
    assert not packed_handover_compatible([recurrent], GS, 4)


def test_normalize_adopts_matching_packed_layers_and_expands_the_rest():
    from rapid_mlx.quantized_batch_cache import (
        _PackedKVCache,
        normalize_caches_for_quantization,
    )

    matching, other = _stored_layer(4, 1), _stored_layer(4, 2, bits=8)
    out = normalize_caches_for_quantization([matching, other], GS, 4)

    assert type(out[0]) is _PackedKVCache and out[0].keys is matching.keys
    assert type(out[1]) is _QuantizableKVCache
    assert (out[1].q_group_size, out[1].q_bits) == (GS, 4)
    assert out[1].offset == 4 and out[1].keys.shape == (1, H, 4, D)
    assert _max_abs(out[1].keys, _dequantize(list(other.keys), GS, 8)) == 0.0


# --- install wiring ----------------------------------------------------------


def test_install_wraps_only_kvcache_layers():
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    from rapid_mlx.quantized_batch_cache import install_quantized_batch_cache

    class _FakeBG:
        def _make_new_cache(self):
            return [KVCache(), RotatingKVCache(max_size=64), KVCache()]

    bg = _FakeBG()
    install_quantized_batch_cache(bg, group_size=64, bits=4)
    caches = bg._make_new_cache()
    assert isinstance(caches[0], _QuantizableKVCache)
    assert isinstance(caches[2], _QuantizableKVCache)
    assert caches[0].q_bits == 4 and caches[0].q_group_size == 64
    # sliding-window layer left as-is (quantized batched rotating is NYI upstream)
    assert type(caches[1]).__name__ == "RotatingKVCache"


# --- BLOCKING fixes: head_dim/group_size compatibility ----------------------


def test_supported_group_size():
    from rapid_mlx.quantized_batch_cache import supported_group_size

    assert supported_group_size(64, 64) == 64
    assert supported_group_size(128, 64) == 64
    assert supported_group_size(96, 64) == 32  # 96 not div by 64, is by 32
    assert supported_group_size(96, 128) == 32
    assert supported_group_size(128, 128) == 128
    assert supported_group_size(80, 64) is None  # 80 not div by 32/64/128
    assert supported_group_size(40, 128) is None
    # Never exceeds the requested size: head_dim=128 with requested=96 resolves
    # DOWN to 64, not up to 128 — the KV-quant gate (scripts/kv_quant_quality_
    # gate.py, #1294) reuses this so it measures the SAME config serving runs.
    assert supported_group_size(128, 96) == 64


def test_probe_head_dim():
    from rapid_mlx.quantized_batch_cache import probe_head_dim

    class _Args:
        head_dim = 128

    class _M:
        args = _Args()

    assert probe_head_dim(_M()) == 128

    class _Args2:
        hidden_size = 2048
        num_attention_heads = 32

    class _M2:
        args = _Args2()

    assert probe_head_dim(_M2()) == 64
    assert probe_head_dim(object()) is None

    # Multimodal wrapper (VLM): the language model's head_dim lives on a nested
    # `language_model.args`, not the top-level `model.args`. Must descend so the
    # live KV cache is not spuriously disabled (#1199 follow-up).
    class _TextArgs:
        head_dim = 256

    class _LM:
        args = _TextArgs()

    class _VLM:
        args = object()  # top-level args carry NO attention dims
        language_model = _LM()

    assert probe_head_dim(_VLM()) == 256

    # Alternative nesting: dims exposed via `args.text_config` sub-config.
    class _TopArgsWithTextConfig:
        text_config = _TextArgs()

    class _VLM2:
        args = _TopArgsWithTextConfig()

    assert probe_head_dim(_VLM2()) == 256

    # Mixed: top-level args expose MISLEADING vision/composite dims
    # (hidden_size // num_attention_heads = 64) while the authoritative language
    # head_dim is 256. The nested language config must win — preferring the
    # top-level fallback here would mis-size the live cache (#1208).
    class _VisionishTop:
        hidden_size = 1024
        num_attention_heads = 16  # -> 64, the WRONG (non-language) head dim

    class _VLM3:
        args = _VisionishTop()
        language_model = _LM()  # language head_dim = 256

    assert probe_head_dim(_VLM3()) == 256

    # VLM whose nested language config is UNPROBEABLE must fail safe to None,
    # NOT fall back to the misleading top-level vision/composite dims (#1208
    # codex): a wrong head dim would mis-size the live cache instead of a clean
    # bf16 fallback.
    class _UnprobeableArgs:
        pass  # no head_dim, no hidden_size/num_attention_heads

    class _UnprobeableLM:
        args = _UnprobeableArgs()

    class _VLM4:
        args = _VisionishTop()  # -> 64 if wrongly trusted
        language_model = _UnprobeableLM()

    assert probe_head_dim(_VLM4()) is None

    # VLM signalled by `language_model` presence even when the submodule exposes
    # no `.args` at all: the presence of the submodule is the multimodal signal,
    # so we must still refuse the top-level vision dims and fail safe (#1208).
    class _NoArgsLM:
        pass  # language_model submodule with no `.args`

    class _VLM5:
        args = _VisionishTop()
        language_model = _NoArgsLM()

    assert probe_head_dim(_VLM5()) is None


def test_update_adjusts_group_size_for_head_dim_96():
    # head_dim=96 is not divisible by 64 but is by 32 — must auto-adjust, not crash
    q = QuantizedBatchKVCache([0], group_size=64, bits=8)
    k = mx.random.normal((1, H, 10, 96)).astype(mx.bfloat16)
    qk, _qv = q.update_and_fetch(k, k)
    ok = _deq(q, qk)
    assert q._q_group_size == 32
    assert ok.shape == (1, H, 10, 96)
    assert _max_abs(ok, _dequantize(_quantize(k, 32, 8), 32, 8)) == 0.0


def test_update_raises_on_incompatible_head_dim():
    # head_dim=80 is divisible by no supported group size -> clear error
    q = QuantizedBatchKVCache([0], group_size=64, bits=8)
    k = mx.random.normal((1, H, 10, 80)).astype(mx.bfloat16)
    with pytest.raises(ValueError, match="group_size"):
        q.update_and_fetch(k, k)


def test_merge_adjusts_group_size_for_head_dim_96():
    from mlx_lm.models.cache import KVCache

    c = KVCache()
    k = mx.random.normal((1, H, 12, 96)).astype(mx.bfloat16)
    c.update_and_fetch(k, k)
    merged = QuantizedBatchKVCache.merge([c], group_size=64, bits=8)
    assert merged._q_group_size == 32  # coerced 64 -> 32 for head_dim=96


# --- BLOCKING fix: prefix-cache HIT normalization ---------------------------


def test_normalize_preserves_content_and_type():
    from mlx_lm.models.cache import RotatingKVCache

    from rapid_mlx.quantized_batch_cache import normalize_caches_for_quantization

    restored = _seq_cache(20, 1)
    norm = normalize_caches_for_quantization(
        [restored, RotatingKVCache(max_size=64)], GS, BITS
    )
    assert isinstance(norm[0], _QuantizableKVCache)
    assert norm[0].q_group_size == GS and norm[0].q_bits == BITS
    assert norm[0].offset == restored.offset  # content preserved
    assert type(norm[1]).__name__ == "RotatingKVCache"  # non-KVCache untouched


def test_prefix_hit_merges_to_quantized_like_miss():
    # A normalized prefix-cache HIT must merge into QuantizedBatchKVCache (same
    # type as a MISS), so mlx-lm never mixes bf16 and quantized batches (#1197).
    from rapid_mlx.quantized_batch_cache import normalize_caches_for_quantization

    hit = normalize_caches_for_quantization([_seq_cache(20, 1)], GS, BITS)
    merged_hit = hit[0].merge([hit[0]])
    assert isinstance(merged_hit, QuantizedBatchKVCache)
    assert merged_hit.size() == 20

    miss = _QuantizableKVCache(GS, BITS)
    merged_miss = _QuantizableKVCache.merge([miss])
    assert isinstance(merged_miss, QuantizedBatchKVCache)

    # both are the same type -> extend is safe (no bf16-vs-quantized crash)
    merged_hit.extend(merged_miss)
    assert merged_hit.size() == 20


# --- MAJOR fix: CacheList (hybrid models) recursion -------------------------


def _has_cachelist():
    try:
        from mlx_lm.models.cache import CacheList  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _has_cachelist(), reason="mlx-lm has no CacheList")
def test_install_leaves_cachelist_untouched():
    # CacheList (DeepSeek-V3.2 / LongCat / Baichuan-M1 / Falcon-H1) must pass
    # through as-is: these models touch cache.keys directly in their forward
    # pass (e.g. mx.depends(cache[0].keys, ...)), which assumes a raw array, not
    # a quantized triple. Only the top-level exact KVCache layer is swapped.
    from mlx_lm.models.cache import CacheList, KVCache

    from rapid_mlx.quantized_batch_cache import install_quantized_batch_cache

    class _FakeBG:
        def _make_new_cache(self):
            return [CacheList(KVCache(), KVCache()), KVCache()]

    bg = _FakeBG()
    install_quantized_batch_cache(bg, group_size=64, bits=8)
    layers = bg._make_new_cache()
    assert isinstance(layers[0], CacheList)  # left untouched (bf16)
    assert all(type(c) is KVCache for c in layers[0].caches)  # inner NOT wrapped
    assert isinstance(layers[1], _QuantizableKVCache)  # plain KVCache swapped


@pytest.mark.skipif(not _has_cachelist(), reason="mlx-lm has no CacheList")
def test_normalize_leaves_cachelist_untouched():
    from mlx_lm.models.cache import CacheList, KVCache

    from rapid_mlx.quantized_batch_cache import normalize_caches_for_quantization

    restored = _seq_cache(15, 1)
    cl = CacheList(_seq_cache(15, 2), _seq_cache(15, 3))
    out = normalize_caches_for_quantization([restored, cl], GS, BITS)
    assert isinstance(out[0], _QuantizableKVCache)  # plain KVCache normalized
    assert isinstance(out[1], CacheList)  # CacheList left untouched (bf16)
    assert all(type(c) is KVCache for c in out[1].caches)


# --- head_dim resolution: one group size, shared by both caches --------------


def test_probe_kv_head_dims():
    from rapid_mlx.quantized_batch_cache import probe_kv_head_dims

    class _Args:
        head_dim = 128

    class _M:
        args = _Args()

    assert probe_kv_head_dims(_M()) == (128, 128)

    # Distinct value head dim (v_head_dim) must be probed independently.
    class _ArgsV:
        head_dim = 128
        v_head_dim = 96

    class _MV:
        args = _ArgsV()

    assert probe_kv_head_dims(_MV()) == (128, 96)

    # hidden_size/num_heads fallback for K, V defaults to K.
    class _Args2:
        hidden_size = 2048
        num_attention_heads = 32

    class _M2:
        args = _Args2()

    assert probe_kv_head_dims(_M2()) == (64, 64)

    # Multimodal wrapper: both key AND value head dims resolve from the nested
    # `language_model.args`, not the top-level args (#1199 follow-up).
    class _TextArgsV:
        head_dim = 256
        v_head_dim = 128

    class _LMV:
        args = _TextArgsV()

    class _VLMV:
        args = object()
        language_model = _LMV()

    assert probe_kv_head_dims(_VLMV()) == (256, 128)

    # Mixed: misleading top-level dims must NOT win over the nested language
    # config, and v_head_dim is read from the SAME (nested) args (#1208).
    class _VisionishTopV:
        head_dim = 64  # wrong (non-language) dim; must be ignored
        v_head_dim = 64

    class _VLMV2:
        args = _VisionishTopV()
        language_model = _LMV()  # language head_dim=256, v_head_dim=128

    assert probe_kv_head_dims(_VLMV2()) == (256, 128)

    # Unknown -> (None, None).
    assert probe_kv_head_dims(object()) == (None, None)


def test_resolve_kv_quantization():
    from rapid_mlx.quantized_batch_cache import resolve_kv_quantization

    # Compatible after coercion (96 -> 32): live enabled, gs=32.
    assert resolve_kv_quantization(96, 96, 64) == (32, False)
    # Already compatible: unchanged.
    assert resolve_kv_quantization(128, 128, 64) == (64, False)
    # Asymmetric K/V dims: gs must divide BOTH (128 ok at 64, 96 forces 32).
    assert resolve_kv_quantization(128, 96, 64) == (32, False)
    # No supported size divides both (80): live disabled (retained self-coerces).
    assert resolve_kv_quantization(80, 80, 64) == (64, True)
    # Probe failure: live disabled.
    assert resolve_kv_quantization(None, None, 64) == (64, True)
    assert resolve_kv_quantization(128, None, 64) == (64, True)


def test_scheduler_wires_resolved_group_size_to_live_hook():
    # End-to-end wiring: a head_dim=96 model must drive the coerced group size
    # (32) into the live install params and leave the retained cache at its
    # configured size (self-coerced later). Exercises
    # Scheduler._init_kv_quantization directly, so deleting the wiring turns red.
    from rapid_mlx.memory_cache import MemoryCacheConfig
    from rapid_mlx.scheduler import Scheduler

    class _Args:
        head_dim = 96

    class _Model:
        args = _Args()

    class _Cfg:
        kv_cache_quantization = True
        kv_cache_quantization_bits = 8
        kv_cache_quantization_group_size = 64
        kv_cache_turboquant = None

    sched = Scheduler.__new__(Scheduler)
    sched.config = _Cfg()
    sched._init_kv_quantization(_Model())

    # Live hook: coerced to 32 and the install gate is open.
    assert sched._kv_quant_group_size == 32
    assert sched._kv_quant_live_disabled is False
    live_on = (
        sched.config.kv_cache_quantization
        and not sched.config.kv_cache_turboquant
        and not sched._kv_quant_live_disabled
    )
    assert live_on is True

    # Retained cache: MemoryCacheConfig keeps quant on and the CONFIGURED gs (64);
    # per-layer coercion happens in _quantize_cache, not here.
    mcc = MemoryCacheConfig(
        kv_quantize=sched.config.kv_cache_quantization,
        kv_bits=sched.config.kv_cache_quantization_bits,
        kv_group_size=sched.config.kv_cache_quantization_group_size,
    )
    assert mcc.kv_quantize is True
    assert mcc.kv_group_size == 64


def test_scheduler_probe_failure_disables_live_only():
    # An unprobeable model disables only the LIVE cache; the retained cache is
    # never gated by the config-level probe (it self-coerces at quantize time).
    from rapid_mlx.scheduler import Scheduler

    class _Cfg:
        kv_cache_quantization = True
        kv_cache_quantization_bits = 8
        kv_cache_quantization_group_size = 64
        kv_cache_turboquant = None

    sched = Scheduler.__new__(Scheduler)
    sched.config = _Cfg()
    sched._init_kv_quantization(object())  # unprobeable model

    assert sched._kv_quant_live_disabled is True
    assert sched._kv_quant_group_size == 64  # unchanged


def test_live_install_gate_fails_closed_when_init_bypassed():
    # codex pr_validate BLOCKING: some unit/serve paths build a Scheduler via
    # __new__ (bypassing __init__ -> _init_kv_quantization), leaving the resolve
    # attributes absent. The live-install gate MUST fail CLOSED: a missing
    # _kv_quant_live_disabled has to read as "disabled" so an unprobed,
    # possibly-incompatible head dim never installs a quantized live cache that
    # would crash on first write. The gate defaults the flag to True.
    from rapid_mlx.scheduler import Scheduler

    class _Cfg:  # quantization requested, but the probe never ran
        kv_cache_quantization = True
        kv_cache_quantization_bits = 8
        kv_cache_quantization_group_size = 64
        kv_cache_turboquant = None

    sched = Scheduler.__new__(Scheduler)
    sched.config = _Cfg()
    # NOTE: _init_kv_quantization() deliberately NOT called.
    assert not hasattr(sched, "_kv_quant_live_disabled")

    # Replicate the real install gate (scheduler.py ~2568). The missing-attr
    # default MUST be True so the gate is closed.
    live_on = (
        getattr(sched.config, "kv_cache_quantization", False)
        and not getattr(sched.config, "kv_cache_turboquant", None)
        and not getattr(sched, "_kv_quant_live_disabled", True)
    )
    assert live_on is False


def test_scheduler_mla_probe_disables_live_but_retained_still_quantizes():
    # codex MAJOR: DeepSeek-V3 (MLA) probes to (56, 128) via hidden_size/heads +
    # v_head_dim, which resolves incompatible — so the LIVE cache is (conserv-
    # atively) bf16. But the retained cache MUST still quantize: its real cached
    # dims are kv_lora_rank=512 / qk_rope=64, both group-size-64 compatible, and
    # _quantize_cache coerces against those, NOT the config head dims.
    from mlx_lm.models.cache import KVCache

    from rapid_mlx.memory_cache import _quantize_cache
    from rapid_mlx.scheduler import Scheduler

    class _Args:  # DeepSeek-V3-0324 shape
        hidden_size = 7168
        num_attention_heads = 128
        v_head_dim = 128

    class _Model:
        args = _Args()

    class _Cfg:
        kv_cache_quantization = True
        kv_cache_quantization_bits = 8
        kv_cache_quantization_group_size = 64
        kv_cache_turboquant = None

    sched = Scheduler.__new__(Scheduler)
    sched.config = _Cfg()
    sched._init_kv_quantization(_Model())
    assert sched._kv_quant_live_disabled is True  # live conservatively bf16

    # Retained: build the MLA-shaped KVCache and quantize it with the configured
    # gs=64. It must NOT stay bf16 (the pre-fix regression) — 512 and 64 both
    # quantize at 64.
    kv = KVCache()
    klat = mx.random.normal((1, 1, 12, 512)).astype(mx.bfloat16)  # kv_latent
    kpe = mx.random.normal((1, 1, 12, 64)).astype(mx.bfloat16)  # k_pe
    kv.update_and_fetch(klat, kpe)
    out = _quantize_cache([kv], bits=8, group_size=64)
    assert type(out[0]).__name__ == "QuantizedKVCache"
    assert out[0].group_size == 64


def test_quantize_cache_coerces_and_skips_per_layer():
    # _quantize_cache resolves the group size against each layer's REAL dims:
    # head_dim=96 -> 32, head_dim=128 -> 64, head_dim=80 -> keep bf16 (no crash).
    from mlx_lm.models.cache import KVCache

    from rapid_mlx.memory_cache import _quantize_cache

    def _layer(dim):
        c = KVCache()
        x = mx.random.normal((1, 2, 8, dim)).astype(mx.bfloat16)
        c.update_and_fetch(x, x)
        return c

    out = _quantize_cache([_layer(96), _layer(128), _layer(80)], bits=8, group_size=64)
    mx.eval([m for layer in out if layer.keys is not None for m in layer.keys])
    assert type(out[0]).__name__ == "QuantizedKVCache" and out[0].group_size == 32
    assert type(out[1]).__name__ == "QuantizedKVCache" and out[1].group_size == 64
    assert type(out[2]).__name__ == "KVCache"  # head_dim=80: kept bf16, no crash


# --- extend quant-param safety (codex review) -------------------------------


def test_extend_empty_adopts_other_quant_params():
    # An empty cache carries its construction-time default; extending it with a
    # populated cache must adopt the populated params so the triples dequantize
    # with the right group_size/bits.
    empty = QuantizedBatchKVCache([0], group_size=64, bits=8)
    pop = QuantizedBatchKVCache([0], group_size=32, bits=4)
    pop.update_and_fetch(*_kv(1, 10, 1))
    empty.extend(pop)
    assert empty._q_group_size == 32 and empty._q_bits == 4


def test_extend_mismatched_params_raises():
    a = QuantizedBatchKVCache([0], group_size=64, bits=8)
    a.update_and_fetch(*_kv(1, 10, 1))
    b = QuantizedBatchKVCache([0], group_size=32, bits=4)
    b.update_and_fetch(*_kv(1, 10, 2))
    with pytest.raises(ValueError, match="mismatched quantization"):
        a.extend(b)


# --- fused read path (#1751) --------------------------------------------------


def test_cache_exposes_quantized_dispatch_attrs():
    """``hasattr(cache, "bits")`` is mlx-lm's fused-SDPA dispatch predicate;
    the attrs must mirror the effective quantization params."""
    q = QuantizedBatchKVCache([0], group_size=64, bits=4)
    assert q.bits == 4
    assert q.group_size == 64
    k = mx.random.normal((1, H, 10, 96)).astype(mx.bfloat16)
    q.update_and_fetch(k, k)
    # group size auto-adjusted for head_dim=96 must show through the attr
    assert q.group_size == 32


def test_public_attention_dispatch_consumes_packed_cache(monkeypatch):
    """The model-facing dispatcher must select quantized SDPA for this cache."""
    import mlx_lm.models.base as mlx_base

    q = QuantizedBatchKVCache([0], group_size=32, bits=8)
    keys = mx.random.normal((1, 2, 8, 64)).astype(mx.bfloat16)
    values = mx.random.normal((1, 2, 8, 64)).astype(mx.bfloat16)
    packed_keys, packed_values = q.update_and_fetch(keys, values)
    queries = mx.random.normal((1, 2, 1, 64)).astype(mx.bfloat16)

    original = mlx_base.quantized_scaled_dot_product_attention
    calls = []

    def _recording_quantized_attention(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        mlx_base,
        "quantized_scaled_dot_product_attention",
        _recording_quantized_attention,
    )
    output = mlx_base.scaled_dot_product_attention(
        queries,
        packed_keys,
        packed_values,
        cache=q,
        scale=1.0,
        mask=None,
    )
    mx.eval(output)

    assert calls
    assert calls[0][0][1] is packed_keys
    assert calls[0][0][2] is packed_values
    assert calls[0][1]["group_size"] == q.group_size
    assert calls[0][1]["bits"] == q.bits
    assert output.shape == queries.shape


def test_fused_qsdpa_matches_dequant_reference_batched_gqa():
    """Patched quantized SDPA on the triples must match full-precision
    attention on the dequantized KV for B>1 + GQA + left-padded mask.

    This is the mask-rank regression test: without the ``mask[:, None]``
    fix the rank-4 batched mask broadcasts against the GQA repeat axis
    and the outputs diverge by O(1), not O(quant-error).
    """
    from rapid_mlx.quantized_batch_cache import (
        _install_batched_mask_safe_quantized_sdpa,
    )

    _install_batched_mask_safe_quantized_sdpa()
    import mlx_lm.models.base as mlx_base

    mx.random.seed(1751)  # deterministic thresholds (codex r1 BLOCKING #2)
    B, n_kv, n_q, S, Dh = 2, 2, 4, 24, 64
    lp = [3, 0]
    q = QuantizedBatchKVCache(lp, group_size=32, bits=8)
    k = mx.random.normal((B, n_kv, S, Dh)).astype(mx.bfloat16)
    v = mx.random.normal((B, n_kv, S, Dh)).astype(mx.bfloat16)
    q.update_and_fetch(k, v)

    # Real decode-step ordering: the mask is built BEFORE the step's
    # update (covers S+1 keys), attention runs on the post-update cache.
    mask = q.make_mask(1)
    assert mask.ndim == 4  # the shape class the patch exists for
    k1 = mx.random.normal((B, n_kv, 1, Dh)).astype(mx.bfloat16)
    v1 = mx.random.normal((B, n_kv, 1, Dh)).astype(mx.bfloat16)
    qk, qv = q.update_and_fetch(k1, v1)

    queries = mx.random.normal((B, n_q, 1, Dh)).astype(mx.bfloat16)

    out = mlx_base.quantized_scaled_dot_product_attention(
        queries,
        qk,
        qv,
        scale=1.0,
        mask=mask,
        group_size=q.group_size,
        bits=q.bits,
    )
    ref = _ref_attention_fp32(queries, _deq(q, qk), _deq(q, qv), mask)
    err = _max_abs(out, ref)
    assert err < 5e-2, f"fused vs fp32 reference diverged: {err}"

    # Negative control — the misalignment the patch exists to prevent
    # (mask batch axis pairing with the GQA repeat axis) must move the
    # output by far more than numeric noise, or this test could not
    # catch a regression to the stock broadcast.
    bad = _ref_attention_fp32(queries, _deq(q, qk), _deq(q, qv), mask[:, 0][None])
    assert _max_abs(bad, ref) > 0.2


def test_mask_patch_is_superset_for_stock_shapes():
    """The mask-rank patch must be a no-op for the shapes mlx-lm's own
    QuantizedKVCache path produces (rank-2 causal slice, B=1)."""
    from rapid_mlx.quantized_batch_cache import (
        _install_batched_mask_safe_quantized_sdpa,
    )

    _install_batched_mask_safe_quantized_sdpa()
    import mlx_lm.models.base as mlx_base

    mx.random.seed(1751)
    n_kv, n_q, S, Dh = 2, 4, 16, 64
    k = mx.random.normal((1, n_kv, S, Dh)).astype(mx.bfloat16)
    v = mx.random.normal((1, n_kv, S, Dh)).astype(mx.bfloat16)
    qk = tuple(_quantize(k, 32, 8))
    qv = tuple(_quantize(v, 32, 8))
    queries = mx.random.normal((1, n_q, 1, Dh)).astype(mx.bfloat16)
    # rank-2 mask: one query row attending everywhere (stock shape class)
    mask = mx.ones((1, S), dtype=mx.bool_)
    assert mask.shape[-1] == qk[0].shape[-2]
    out = mlx_base.quantized_scaled_dot_product_attention(
        queries, qk, qv, scale=1.0, mask=mask, group_size=32, bits=8
    )
    ref = _ref_attention_fp32(
        queries,
        _dequantize(list(qk), 32, 8),
        _dequantize(list(qv), 32, 8),
        mask[None, None] * mx.ones((1, 1, 1, S), dtype=mx.bool_),
    )
    assert _max_abs(out, ref) < 5e-2


def test_install_wires_the_mask_patch(monkeypatch):
    """install_quantized_batch_cache() must itself install the mask-rank
    patch — the equivalence tests above invoke the patch function
    directly, so without this check the install hook could silently stop
    wiring it and production would regress while tests stay green
    (codex r4 blocking #2)."""
    import mlx_lm.models.base as mlx_base

    from rapid_mlx.quantized_batch_cache import install_quantized_batch_cache

    # Reset the idempotence marker so this test observes the wiring
    # regardless of which test ran first.
    monkeypatch.setattr(
        mlx_base, "_rapid_batched_mask_safe_qsdpa", False, raising=False
    )

    class _FakeBG:
        def _make_new_cache(self):
            return []

    assert install_quantized_batch_cache(_FakeBG()) is True
    assert getattr(mlx_base, "_rapid_batched_mask_safe_qsdpa", False) is True


# ---------------------------------------------------------------------------
# #6118: long query blocks are attended in row slices
# ---------------------------------------------------------------------------


def _sliced_attention_case(mask_kind, batch=1, n_q=8, n_kv=2, rows=40, ctx=120, dim=64):
    import rapid_mlx.quantized_batch_cache as qbc

    mx.random.seed(6118)
    queries = mx.random.normal((batch, n_q, rows, dim)).astype(mx.bfloat16)
    keys = mx.random.normal((batch, n_kv, ctx, dim)).astype(mx.bfloat16)
    values = mx.random.normal((batch, n_kv, ctx, dim)).astype(mx.bfloat16)
    q_keys = tuple(mx.quantize(keys, group_size=64, bits=8))
    q_values = tuple(mx.quantize(values, group_size=64, bits=8))
    causal = mx.arange(ctx - rows, ctx)[:, None] >= mx.arange(ctx)[None]
    mask = {
        "causal": "causal",
        "bool": causal,
        "additive": mx.where(causal, 0.0, -1e9).astype(mx.bfloat16),
        "batched": mx.broadcast_to(causal[None, None], (batch, 1, rows, ctx)),
        "one_row": causal[-1:],
        "none": None,
    }[mask_kind]
    return qbc, queries, q_keys, q_values, mask, dim**-0.5


@pytest.mark.parametrize(
    "mask_kind", ["causal", "bool", "additive", "batched", "one_row", "none"]
)
def test_sliced_quantized_attention_matches_unsliced(monkeypatch, mask_kind):
    """Slicing the query rows changes memory, not the attention result."""
    import mlx_lm.models.base as mlx_base

    B = 2 if mask_kind == "batched" else 1
    qbc, queries, q_keys, q_values, mask, scale = _sliced_attention_case(mask_kind, B)
    qbc._install_batched_mask_safe_quantized_sdpa()
    attend = mlx_base.quantized_scaled_dot_product_attention

    def run():
        # The stock kernel scales ``queries`` in place; give each call its own.
        return attend(
            queries + 0, q_keys, q_values, scale=scale, mask=mask, group_size=64, bits=8
        )

    # Both runs stay on the stock path; the dense prefill path has its own tests.
    monkeypatch.setattr(qbc, "_dense_prefill_fits", lambda *args: False)
    monkeypatch.setattr(qbc, "_SCORE_ELEMENTS_PER_BLOCK", 2**62)
    whole = run()
    monkeypatch.setattr(qbc, "_SCORE_ELEMENTS_PER_BLOCK", 1)  # the 16-row floor
    sliced = run()
    mx.eval(whole, sliced)

    assert sliced.shape == whole.shape
    # Row slices take a different matmul width, so allow bf16 rounding only.
    diff = mx.abs(whole.astype(mx.float32) - sliced.astype(mx.float32))
    # A mask misaligned by one row differs by more than 0.1.
    assert mx.max(diff).item() < 0.05


@pytest.mark.parametrize("n_q,n_kv", [(8, 2), (4, 4)])
def test_sliced_quantized_attention_with_left_padded_batch(monkeypatch, n_q, n_kv):
    """Per-row padding masks keep their batch and query rows when sliced."""
    import mlx_lm.models.base as mlx_base

    import rapid_mlx.quantized_batch_cache as qbc

    qbc._install_batched_mask_safe_quantized_sdpa()
    mx.random.seed(6118)
    rows, ctx, dim = 40, 40, 64
    cache = QuantizedBatchKVCache([5, 0, 11], group_size=64, bits=8)
    keys = mx.random.normal((3, n_kv, ctx, dim)).astype(mx.bfloat16)
    values = mx.random.normal((3, n_kv, ctx, dim)).astype(mx.bfloat16)
    mask = cache.make_mask(rows)
    q_keys, q_values = cache.update_and_fetch(keys, values)
    queries = mx.random.normal((3, n_q, rows, dim)).astype(mx.bfloat16)
    assert mask.shape == (3, 1, rows, ctx)

    def run():
        return mlx_base.quantized_scaled_dot_product_attention(
            queries + 0, q_keys, q_values, scale=dim**-0.5, mask=mask, group_size=64
        )

    # Both runs stay on the stock path; the dense prefill path has its own tests.
    monkeypatch.setattr(qbc, "_dense_prefill_fits", lambda *args: False)
    monkeypatch.setattr(qbc, "_SCORE_ELEMENTS_PER_BLOCK", 2**62)
    whole = run()
    monkeypatch.setattr(qbc, "_SCORE_ELEMENTS_PER_BLOCK", 1)
    sliced = run()
    mx.eval(whole, sliced)
    # Compare only rows that attend to something: a fully padded query row is
    # a uniform average over masked keys in both runs.
    diff = mx.abs(whole.astype(mx.float32) - sliced.astype(mx.float32))
    assert mx.max(diff).item() < 0.05


def test_score_rows_per_block_shrinks_with_context_and_heads(monkeypatch):
    import rapid_mlx.quantized_batch_cache as qbc

    monkeypatch.setattr(qbc, "_SCORE_ELEMENTS_PER_BLOCK", 2**20)

    def rows(batch, heads, context):
        queries = mx.zeros((batch, heads, 4, 8))
        return qbc._score_rows_per_block(queries, (mx.zeros((batch, 2, context, 8)),))

    assert rows(1, 8, 1024) == 128
    assert rows(1, 32, 1024) == 32
    assert rows(2, 32, 1024) == 16
    # Very long contexts stop at the floor rather than slicing row by row.
    assert rows(1, 32, 1_000_000) == qbc._MIN_SCORE_ROWS


def test_short_query_blocks_take_one_stock_call(monkeypatch):
    """Decode steps and short chunks must not pay for slicing."""
    import mlx_lm.models.base as mlx_base

    qbc, queries, q_keys, q_values, mask, scale = _sliced_attention_case(
        "causal", rows=8
    )
    monkeypatch.setattr(mlx_base, "_rapid_batched_mask_safe_qsdpa", False)
    calls = []
    stock = mlx_base.quantized_scaled_dot_product_attention

    def counting(*args, **kwargs):
        calls.append(args[0].shape[-2])
        return stock(*args, **kwargs)

    monkeypatch.setattr(mlx_base, "quantized_scaled_dot_product_attention", counting)
    qbc._install_batched_mask_safe_quantized_sdpa()
    monkeypatch.setattr(qbc, "_SCORE_ELEMENTS_PER_BLOCK", 1)
    out = mlx_base.quantized_scaled_dot_product_attention(
        queries, q_keys, q_values, scale=scale, mask=mask, group_size=64, bits=8
    )
    mx.eval(out)
    assert calls == [8]


# -- prefill blocks attend dequantized K/V (#6224) ----------------------------


@pytest.fixture
def attention_paths(monkeypatch):
    """The patched attention plus a log of which implementation each call hit."""
    import mlx_lm.models.base as mlx_base

    calls = []
    monkeypatch.setattr(
        mlx_base, "_rapid_batched_mask_safe_qsdpa", False, raising=False
    )
    stock = mlx_base.quantized_scaled_dot_product_attention
    dense = mx.fast.scaled_dot_product_attention

    def counting_stock(queries, *args, **kwargs):
        calls.append(("stock", queries.shape[-2]))
        return stock(queries, *args, **kwargs)

    def counting_dense(queries, *args, **kwargs):
        calls.append(("dense", queries.shape[-2]))
        # The dense budget holds only without a score tensor (see below).
        assert kwargs.get("force_fused") is True
        return dense(queries, *args, **kwargs)

    monkeypatch.setattr(
        mlx_base, "quantized_scaled_dot_product_attention", counting_stock
    )
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", counting_dense)
    qbc._install_batched_mask_safe_quantized_sdpa()
    return mlx_base.quantized_scaled_dot_product_attention, calls


def _prefill_case(mask_kind, n_q, n_kv, bits, group_size, rows=40, ctx=120, dim=64):
    """float32 throughout, so the two paths differ by rounding far below bf16's."""
    mx.random.seed(6224)
    batch = 3 if mask_kind == "padded" else 1
    cache = QuantizedBatchKVCache([5, 0, 11][:batch], group_size=group_size, bits=bits)
    # History, then the block under test: the fetched K/V are prefix views.
    for n in (ctx - rows, rows):
        keys = mx.random.normal((batch, n_kv, n, dim))
        values = mx.random.normal((batch, n_kv, n, dim))
        q_keys, q_values = cache.update_and_fetch(keys, values)
    causal = mx.arange(ctx - rows, ctx)[:, None] >= mx.arange(ctx)[None]
    left = mx.arange(ctx)[None] >= mx.array([5, 0, 11])[:, None]
    mask = {
        "none": None,
        "causal": "causal",
        "bool": causal,
        "additive": mx.where(causal, 0.0, -1e9),
        "one_row": causal[-1:],
        "padded": causal[None, None] & left[:, None, None],
        "grouped": mx.broadcast_to(causal, (n_kv, n_q // n_kv, rows, ctx)),
    }[mask_kind]
    queries = mx.random.normal((batch, n_q, rows, dim))
    return queries, q_keys, q_values, mask, dim**-0.5


# Dense-path expectations only hold where the production gate opens it; the
# supported floor (MLX 0.32.4) keeps the sliced path, which
# ``test_older_runtimes_keep_the_sliced_path`` covers on every runtime.
_needs_dense_runtime = pytest.mark.skipif(
    not qbc._prefix_views_readable(),
    reason="this MLX runtime does not pass the prefix-view probe",
)


@_needs_dense_runtime
@pytest.mark.parametrize("n_q,n_kv", [(8, 2), (4, 4)])
@pytest.mark.parametrize("bits,group_size", [(8, 64), (4, 32)])
@pytest.mark.parametrize(
    "mask_kind", ["none", "causal", "bool", "additive", "one_row", "padded"]
)
def test_dense_prefill_attention_matches_the_sliced_path(
    monkeypatch, attention_paths, n_q, n_kv, bits, group_size, mask_kind
):
    attend, calls = attention_paths
    queries, q_keys, q_values, mask, scale = _prefill_case(
        mask_kind, n_q, n_kv, bits, group_size
    )

    def run():
        return attend(
            queries + 0,
            q_keys,
            q_values,
            scale=scale,
            mask=mask,
            group_size=group_size,
            bits=bits,
        )

    dense = run()
    assert calls == [("dense", 40)]
    # Over budget: the same block goes back to the stock path, in slices.
    calls.clear()
    monkeypatch.setattr(qbc, "_SCORE_ELEMENTS_PER_BLOCK", 1)
    sliced = run()
    assert calls == [("stock", 16), ("stock", 16), ("stock", 8)]

    diff = mx.abs(dense - sliced)
    if mask_kind == "padded":
        # A query row inside the left padding attends to nothing and is never
        # read back; the two paths fill it differently, as the unquantized
        # cache's attention does.
        diff = diff * mask.any(axis=-1, keepdims=True)
        assert not mx.isnan(dense).any().item()
    # A mask misaligned by one row, or by a head, differs by more than 0.1.
    assert mx.max(diff).item() < 1e-4


def test_mask_laid_out_for_grouped_scores_stays_on_the_stock_path(attention_paths):
    """``[n_kv_heads, n_repeats, L, S]`` only lines up with the stock scores."""
    attend, calls = attention_paths
    queries, q_keys, q_values, mask, scale = _prefill_case("grouped", 8, 2, 8, 64)
    out = attend(queries, q_keys, q_values, scale=scale, mask=mask)
    assert calls == [("stock", 40)]
    assert out.shape == (1, 8, 40, 64)


@pytest.mark.parametrize("rows", [1, 8])
def test_decode_sized_blocks_never_take_the_dense_path(attention_paths, rows):
    attend, calls = attention_paths
    queries, q_keys, q_values, mask, scale = _prefill_case(
        "causal", 8, 2, 8, 64, rows=rows
    )
    mx.eval(attend(queries, q_keys, q_values, scale=scale, mask=mask))
    assert calls == [("stock", rows)]


@pytest.mark.parametrize("error", [ValueError, TypeError])
def test_block_without_a_fused_kernel_goes_back_to_the_sliced_path(
    monkeypatch, attention_paths, error
):
    """No fused kernel means a score tensor the dense budget never counted."""
    attend, calls = attention_paths
    queries, q_keys, q_values, mask, scale = _prefill_case("causal", 8, 2, 8, 64)
    monkeypatch.setattr(qbc, "_prefix_views_readable", lambda: True)

    def no_fused_kernel(*_args, **kwargs):
        calls.append(("refused", kwargs.get("force_fused")))
        raise error("no fused kernel is available")

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", no_fused_kernel)
    out = attend(queries, q_keys, q_values, scale=scale, mask=mask)
    # Earlier installs in this process may still wrap the stock function, and
    # each of those layers is refused in turn before the sliced path runs.
    assert calls.count(("stock", 40)) == 1
    assert set(calls) == {("refused", True), ("stock", 40)}
    assert out.shape == (1, 8, 40, 64)


@_needs_dense_runtime
def test_mask_dtype_wider_than_the_queries_still_attends(attention_paths):
    """bf16 Q/K/V with a float32 additive mask worked before the dense path."""
    attend, calls = attention_paths
    mx.random.seed(6224)
    rows, ctx, dim = 40, 120, 64
    queries = mx.random.normal((1, 8, rows, dim)).astype(mx.bfloat16)
    packed = [
        tuple(
            mx.quantize(
                mx.random.normal((1, 2, ctx, dim)).astype(mx.bfloat16),
                group_size=64,
                bits=8,
            )
        )
        for _ in range(2)
    ]
    causal = mx.arange(ctx - rows, ctx)[:, None] >= mx.arange(ctx)[None]
    mask = mx.where(causal, 0.0, -1e9)
    assert mask.dtype == mx.float32
    out = attend(queries, *packed, scale=dim**-0.5, mask=mask)
    mx.eval(out)
    # Dense attention refuses the wider mask; the stock path promotes it.
    # (Earlier installs may wrap the stock function and be refused after it.)
    assert calls[0] == ("dense", rows)
    assert calls.count(("stock", rows)) == 1
    with pytest.raises(ValueError, match="Mask type"):
        mx.fast.scaled_dot_product_attention(
            queries,
            *(mx.dequantize(*t, group_size=64, bits=8) for t in packed),
            scale=dim**-0.5,
            mask=mask,
            force_fused=True,
        )
    assert not mx.isnan(out.astype(mx.float32)).any().item()


@_needs_dense_runtime
def test_dense_prefill_budget_counts_both_dequantized_histories():
    queries = mx.zeros((2, 8, 9, 64))
    q_keys = tuple(mx.quantize(mx.zeros((2, 2, 100, 64)), group_size=32, bits=4))
    q_values = tuple(mx.quantize(mx.zeros((2, 2, 100, 128)), group_size=32, bits=4))
    dense_elements = 2 * 2 * 100 * (64 + 128)

    def fits(budget, block=queries):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(qbc, "_SCORE_ELEMENTS_PER_BLOCK", budget)
            return qbc._dense_prefill_fits(block, q_keys, q_values, 32)

    assert fits(dense_elements) is True
    assert fits(dense_elements - 1) is False
    assert fits(2**62, queries[..., :8, :]) is False


def test_older_runtimes_keep_the_sliced_path(monkeypatch, attention_paths):
    attend, calls = attention_paths
    queries, q_keys, q_values, mask, scale = _prefill_case("causal", 8, 2, 8, 64)
    monkeypatch.setattr(qbc, "_prefix_views_readable", lambda: False)
    assert qbc._dense_prefill_fits(queries, q_keys, q_values, 64) is False
    attend(queries, q_keys, q_values, scale=scale, mask=mask)
    assert calls and all(kind != "dense" for kind, _ in calls)


# -- prefix views handed to attention (#6118) ---------------------------------


@pytest.fixture
def prefix_view_gate():
    """Reset the cached runtime probe around a test that changes its inputs."""
    qbc._prefix_views_readable.cache_clear()
    yield qbc._prefix_views_readable
    qbc._prefix_views_readable.cache_clear()


def test_runtime_reads_packed_prefix_views(prefix_view_gate):
    # The supported MLX floor for this path; a False here means every decode
    # step is copying each layer's packed history again.
    if qbc._mlx_release() < qbc._PREFIX_VIEW_MIN_MLX:  # pragma: no cover
        pytest.skip("runtime below the verified MLX release")
    assert prefix_view_gate() is True


@pytest.mark.parametrize("release", [(0, 32, 4), ()])
def test_older_or_unknown_runtime_keeps_the_contiguous_copy(
    monkeypatch, prefix_view_gate, release
):
    monkeypatch.setattr(qbc, "_mlx_release", lambda: release)
    assert prefix_view_gate() is False

    copied = []
    original = QuantizedBatchKVCache._slice_seq

    def spy(self, triple, upto):
        copied.append(upto)
        return original(self, triple, upto)

    monkeypatch.setattr(QuantizedBatchKVCache, "_slice_seq", spy)
    cache = QuantizedBatchKVCache([0], group_size=GS, bits=BITS)
    k, v = _kv(1, 5, 0)
    cache.update_and_fetch(k, v)
    assert copied == [5, 5]


def test_unparseable_mlx_version_is_unknown(monkeypatch):
    monkeypatch.setattr(qbc.mx, "__version__", "0.32.dev", raising=False)
    assert qbc._mlx_release() == ()


def test_probe_mismatch_keeps_the_contiguous_copy(monkeypatch, prefix_view_gate):
    monkeypatch.setattr(qbc.mx, "array_equal", lambda a, b: mx.array(False))
    assert prefix_view_gate() is False


def test_probe_failure_keeps_the_contiguous_copy(monkeypatch, prefix_view_gate):
    def boom(*args, **kwargs):
        raise RuntimeError("no quantized matmul")

    monkeypatch.setattr(qbc.mx, "quantized_matmul", boom)
    assert prefix_view_gate() is False


@pytest.mark.parametrize("bits,group_size", [(8, 64), (4, 32)])
@pytest.mark.parametrize("batch,heads,dim", [(1, 2, 128), (1, 8, 64), (2, 4, 256)])
def test_attention_over_prefix_views_matches_contiguous_copies(
    prefix_view_gate, bits, group_size, batch, heads, dim
):
    """Decode-shaped appends: reserved capacity sits between the heads."""
    from mlx_lm.models.base import scaled_dot_product_attention

    if not prefix_view_gate():  # pragma: no cover
        pytest.skip("runtime below the verified MLX release")
    mx.random.seed(11)
    cache = QuantizedBatchKVCache([0] * batch, group_size=group_size, bits=bits)
    # Prefill, decode steps, a prefill chunk that grows the storage, a decode step.
    shapes = [300, 1, 1, 300, 1]
    capacities = set()
    for n in shapes:
        k = mx.random.normal((batch, heads, n, dim)).astype(mx.bfloat16)
        v = mx.random.normal((batch, heads, n, dim)).astype(mx.bfloat16)
        q_keys, q_values = cache.update_and_fetch(k, v)
        assert cache._idx < cache._capacity()  # the prefix is a strided view
        capacities.add(cache._capacity())
        # One query row for a decode step, a block of rows for a prefill chunk.
        rows = 1 if n == 1 else 64
        queries = mx.random.normal((batch, heads * 2, rows, dim)).astype(mx.bfloat16)
        copies = [tuple(mx.contiguous(m) for m in t) for t in (q_keys, q_values)]
        for a, b in zip(q_keys + q_values, copies[0] + copies[1]):
            assert a.shape == b.shape and bool(mx.array_equal(a, b).item())
        # The stock quantized attention scales its queries in place, so each
        # call gets its own array.
        got = scaled_dot_product_attention(
            queries + 0, q_keys, q_values, cache, scale=dim**-0.5, mask=None
        )
        want = scaled_dot_product_attention(
            queries + 0, copies[0], copies[1], cache, scale=dim**-0.5, mask=None
        )
        assert _max_abs(got, want) == 0.0
    assert len(capacities) == 2
