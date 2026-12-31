# SPDX-License-Identifier: Apache-2.0
"""A saved prefix-cache entry must not keep the batch it was cut from alive (#6288)."""

import gc

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_lm.models.cache import (  # noqa: E402
    ArraysCache,
    BatchKVCache,
    CacheList,
    KVCache,
)

from rapid_mlx.memory_cache import (  # noqa: E402
    MemoryAwarePrefixCache,
    MemoryCacheConfig,
    _settle_cache,
)

pytestmark = pytest.mark.requires_mlx

ROWS, TOKENS = 8, 512


def _kv_batch() -> BatchKVCache:
    batch = BatchKVCache([0] * ROWS)
    kv = mx.random.normal((ROWS, 4, TOKENS, 64))
    batch.update_and_fetch(kv, kv + 1)
    mx.eval(batch.keys, batch.values)
    return batch


def _recurrent_batch() -> ArraysCache:
    batch = ArraysCache(1)
    batch[0] = mx.random.normal((ROWS, 16, 64))
    mx.eval(batch[0])
    return batch


def _dense() -> list:
    return [_kv_batch()]


def _hybrid() -> list:
    return [_kv_batch(), _recurrent_batch()]


def _nested() -> list:
    return [CacheList(_kv_batch(), _recurrent_batch())]


def _active_memory() -> int:
    gc.collect()
    mx.clear_cache()
    return mx.get_active_memory()


@pytest.mark.parametrize("quantize", [False, True])
@pytest.mark.parametrize("make_batch", [_dense, _hybrid, _nested])
def test_saved_entry_holds_only_its_own_row(make_batch, quantize):
    store = MemoryAwarePrefixCache(
        model=object(),
        config=MemoryCacheConfig(
            max_memory_mb=512, kv_quantize=quantize, hybrid_reuse_max_entries=4
        ),
    )
    before = _active_memory()
    batch = make_batch()
    batch_bytes = _active_memory() - before
    row = [layer.extract(3) for layer in batch]

    assert store.store(list(range(TOKENS)), row)
    del batch, row

    held = _active_memory() - before
    charged = store._current_memory
    assert charged < batch_bytes / 4
    assert held < charged * 1.25


def test_saved_entry_is_still_the_same_cache():
    batch = _kv_batch()
    expected = mx.array(batch.keys[3:4, :, :TOKENS])
    store = MemoryAwarePrefixCache(
        model=object(), config=MemoryCacheConfig(max_memory_mb=512)
    )
    tokens = list(range(TOKENS))
    assert store.store(tokens, [batch.extract(3)])

    cached, remaining = store.fetch(tokens + [7])

    assert remaining == [7]
    assert isinstance(cached[0], KVCache)
    assert mx.array_equal(cached[0].keys[:, :, :TOKENS], expected)


def test_a_layer_without_readable_state_is_skipped():
    class Unfilled:
        @property
        def state(self):
            raise TypeError("nothing stored yet")

    lazy = KVCache()
    lazy.update_and_fetch(mx.ones((1, 1, 4, 8)), mx.ones((1, 1, 4, 8)))
    _settle_cache([Unfilled(), lazy])
    _settle_cache([Unfilled()])
    assert lazy.offset == 4
