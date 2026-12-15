# SPDX-License-Identifier: Apache-2.0
"""Synthetic lifecycle regressions for Qwen4 singleton cache admission."""

import importlib

import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.requires_mlx

from mlx_lm.models.cache import BatchKVCache, CacheList, KVCache

from rapid_mlx.models.qwen4_exp_cache import (
    QSAIndexCache,
    Qwen4ExpStateCache,
    Qwen4MTPIndexCache,
)
from rapid_mlx.singleton_cache_fastpath import (
    _is_singleton_passthrough_layer,
    install_singleton_cache_fastpath,
)


@pytest.fixture(scope="module", autouse=True)
def installed():
    gen = importlib.import_module("mlx_lm.generate")
    saved = (
        gen._merge_caches,
        gen._extend_cache,
        getattr(gen, "_rapid_singleton_cache_fastpath", False),
    )
    orig_merge = gen._merge_caches
    assert install_singleton_cache_fastpath() is True
    try:
        yield gen, orig_merge
    finally:
        gen._merge_caches, gen._extend_cache = saved[:2]
        gen._rapid_singleton_cache_fastpath = saved[2]


def _request(tokens=9, seed=1):
    kv = KVCache()
    keys = mx.arange(2 * tokens * 4, dtype=mx.float32).reshape(1, 2, tokens, 4)
    kv.update_and_fetch(keys + seed, keys + seed + 100)
    qsa = QSAIndexCache(compress_ratio=4)
    raw = mx.arange(tokens * 4, dtype=mx.float32).reshape(1, tokens, 4)
    qsa.update(raw + seed, lambda group, position: group + position)
    state = Qwen4ExpStateCache(size=4)
    for slot in range(4):
        state[slot] = mx.arange(8, dtype=mx.float32).reshape(1, 2, 4) + seed + slot
    return [CacheList(kv, qsa), state]


def _equal(actual, expected):
    if expected is None:
        assert actual is None
    else:
        assert actual is not None
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert mx.array_equal(actual, expected).item()


def _batch_equal(actual, expected):
    kv, qsa = actual[0].caches
    ref_kv, ref_qsa = expected[0].caches
    assert type(kv) is type(ref_kv) is BatchKVCache
    for name in ("keys", "values", "offset", "left_padding"):
        _equal(getattr(kv, name), getattr(ref_kv, name))
    assert type(qsa) is type(ref_qsa) is QSAIndexCache
    for name in ("raw_ring", "compressed_keys", "left_padding"):
        _equal(getattr(qsa, name), getattr(ref_qsa, name))
    assert qsa._offsets == ref_qsa._offsets
    assert qsa._compressed_counts == ref_qsa._compressed_counts
    state, ref_state = actual[1], expected[1]
    assert type(state) is type(ref_state) is Qwen4ExpStateCache
    assert len(state.cache) == len(ref_state.cache) == 4
    for item, reference in zip(state.cache, ref_state.cache):
        _equal(item, reference)
    _equal(state.left_padding, ref_state.left_padding)
    _equal(state.lengths, ref_state.lengths)


def _request_equal(actual, expected):
    kv, qsa = actual[0].caches
    ref_kv, ref_qsa = expected[0].caches
    assert type(kv) is KVCache
    assert kv.offset == ref_kv.offset
    for item, reference in zip(kv.state, ref_kv.state):
        _equal(item, reference)
    assert type(qsa) is QSAIndexCache
    assert qsa.offset == ref_qsa.offset
    assert qsa._compressed_counts == ref_qsa._compressed_counts
    _equal(qsa.raw_ring, ref_qsa.raw_ring)
    _equal(qsa.compressed_keys, ref_qsa.state[1])
    assert type(actual[1]) is Qwen4ExpStateCache
    assert len(actual[1].cache) == 4
    for item, reference in zip(actual[1].cache, expected[1].cache):
        _equal(item, reference)


def _mutate(layers):
    kv, qsa = layers[0].caches
    kv.keys[:] = -11
    kv.values[:] = -12
    qsa.raw_ring[:] = -13
    qsa.compressed_keys[:] = -14
    for item in layers[1].cache:
        item[:] = -15


@pytest.mark.parametrize("size", [2, 4])
def test_passthrough_gate(size):
    assert _is_singleton_passthrough_layer(Qwen4ExpStateCache(size))
    assert _is_singleton_passthrough_layer(QSAIndexCache(4))
    assert _is_singleton_passthrough_layer(CacheList(KVCache(), QSAIndexCache(4)))
    assert not _is_singleton_passthrough_layer(Qwen4MTPIndexCache(4))
    assert not _is_singleton_passthrough_layer(
        CacheList(KVCache(), Qwen4MTPIndexCache(4))
    )


def test_admission_detaches_and_empty_extend_reuses_owned_layers(installed):
    gen, _ = installed
    raw = _request()
    admitted = gen._merge_caches([raw])
    kv, qsa = admitted[0].caches
    assert type(kv) is KVCache
    assert type(qsa) is QSAIndexCache
    assert type(admitted[1]) is Qwen4ExpStateCache
    assert qsa.left_padding is None
    assert admitted[1].left_padding is None
    for live, loan in zip((kv, qsa, admitted[1]), (*raw[0].caches, raw[1])):
        assert live is not loan
        for item, reference in zip(live.state, loan.state):
            assert item is not reference
    reused = gen._extend_cache([], admitted)
    assert all(a is b for a, b in zip(reused, admitted))
    _mutate(admitted)
    # Extract trims capacity before comparing the original loan's logical state.
    _request_equal([layer.extract(0) for layer in gen._merge_caches([raw])], _request())


@pytest.mark.parametrize("lengths", [(9, 5), (5, 9)])
def test_join_matches_stock_merge_and_clears_rollback(installed, lengths):
    gen, orig_merge = installed
    raw_first, raw_second = _request(lengths[0]), _request(lengths[1], seed=50)
    first, second = gen._merge_caches([raw_first]), gen._merge_caches([raw_second])
    qsa = first[0].caches[1]
    qsa.rollback_state = [([9], [2], [0], qsa.raw_ring)]
    first[1].rollback_state = [list(first[1].cache)]
    first[1]._rollback_slots = {0: [first[1][0]]}
    joined = gen._extend_cache(first, second)
    _batch_equal(joined, orig_merge([raw_first, raw_second]))
    assert joined[0].caches[1].rollback_state is None
    assert joined[1].rollback_state is None
    assert joined[1]._rollback_slots is None


def test_empty_state_join_retains_rows_for_third_request(installed):
    gen, orig_merge = installed
    first = gen._merge_caches([[Qwen4ExpStateCache(4)]])
    second = gen._merge_caches([[Qwen4ExpStateCache(4)]])
    joined = gen._extend_cache(first, second)[0]
    stock = orig_merge([[Qwen4ExpStateCache(4)], [Qwen4ExpStateCache(4)]])[0]
    assert joined.batch_size == stock.batch_size == 2
    assert joined.cache == stock.cache == [None] * 4
    _equal(joined.left_padding, stock.left_padding)
    assert joined.left_padding.tolist() == [0, 0]
    populated = _request()[1]
    joined = gen._extend_cache([joined], gen._merge_caches([[populated]]))[0]
    assert joined.batch_size == 3
    for item, reference in zip(joined.cache, populated.cache):
        _equal(item[:2], mx.zeros((2, *reference.shape[1:]), dtype=reference.dtype))
        _equal(item[2:3], reference)


@pytest.mark.parametrize("empty_first", [True, False])
def test_empty_and_populated_composite_match_stock(installed, empty_first):
    gen, orig_merge = installed
    empty = [CacheList(KVCache(), QSAIndexCache(4)), Qwen4ExpStateCache(4)]
    raw = [empty, _request(5)] if empty_first else [_request(5), empty]
    joined = gen._extend_cache(*(gen._merge_caches([request]) for request in raw))
    _batch_equal(joined, orig_merge(raw))


def test_singleton_extract_filter_and_independence(installed):
    gen, _ = installed
    raw = _request()
    admitted = gen._merge_caches([raw])
    extracted = [layer.extract(0) for layer in admitted]
    _request_equal(extracted, raw)
    for layer in admitted:
        layer.filter([0])
    _request_equal([layer.extract(0) for layer in admitted], raw)
    _mutate(admitted)
    _request_equal(extracted, raw)


@pytest.mark.parametrize("keep", [[1], mx.array([0])])
def test_batched_extract_and_filter_round_trip(installed, keep):
    gen, _ = installed
    raw = [_request(9), _request(5, seed=50)]
    joined = gen._extend_cache(*(gen._merge_caches([request]) for request in raw))
    extracted = [[layer.extract(index) for layer in joined] for index in range(2)]
    for result, reference in zip(extracted, raw):
        _request_equal(result, reference)
    for layer in joined:
        layer.filter(keep)
    index = int(keep[0])
    _request_equal([layer.extract(0) for layer in joined], raw[index])
    _mutate(joined)
    for result, reference in zip(extracted, raw):
        _request_equal(result, reference)
