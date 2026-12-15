# SPDX-License-Identifier: Apache-2.0
"""Per-head PLE tables give bit-identical lookups without a host sync."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

pytestmark = pytest.mark.requires_mlx

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from rapid_mlx.models import qwen4_exp  # noqa: E402
from rapid_mlx.models.qwen4_exp import (  # noqa: E402
    Model,
    ModelArgs,
    ShardedEmbedding,
)

# Columns cross shard boundaries (4 rows per shard) and skip padding rows.
RANGES = [(0, 5), (5, 11), (11, 14)]


def _ids(rng, rows=6):
    return mx.array(
        np.stack([rng.integers(lo, hi, size=rows) for lo, hi in RANGES], axis=-1)[None]
    )


@pytest.mark.parametrize("quantized", [False, True])
def test_packed_columns_match_sharded_lookup(quantized):
    rng = np.random.default_rng(0)
    dims = 64
    table = ShardedEmbedding(num_embeddings=16, dims=dims, parts=4)
    for shard in table.shards:
        shard.weight = mx.array(rng.standard_normal((4, dims)).astype(np.float32))
    if quantized:
        nn.quantize(table, group_size=32, bits=4)
    ids = _ids(rng)
    expected = table(ids)
    assert table.pack_columns(RANGES) is True
    assert table.shards == []
    actual = table(ids)
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(np.array(actual), np.array(expected))
    assert table.pack_columns(RANGES) is False  # idempotent


@pytest.mark.parametrize("ranges", [[], [(0, 5), (4, 8)], [(0, 17)], [(3, 3)]], ids=str)
def test_invalid_ranges_keep_shards(ranges):
    table = ShardedEmbedding(num_embeddings=16, dims=4, parts=4)
    assert table.pack_columns(ranges) is False
    assert len(table.shards) == 4


def _fail_concatenate_on_call(monkeypatch, failing_call):
    real = mx.concatenate
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == failing_call:
            raise MemoryError("simulated allocation failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(mx, "concatenate", flaky)


def test_failure_before_release_keeps_shards(monkeypatch):
    table = ShardedEmbedding(num_embeddings=16, dims=4, parts=4)
    _fail_concatenate_on_call(monkeypatch, 1)
    with pytest.raises(MemoryError):
        table.pack_columns(RANGES)
    assert len(table.shards) == 4
    assert getattr(table, "column_tables", None) is None


def test_failure_after_release_raises_clear_error(monkeypatch):
    table = ShardedEmbedding(num_embeddings=16, dims=4, parts=4)
    # One concatenate per leaf per column; the first column releases shard 0.
    _fail_concatenate_on_call(monkeypatch, 2)
    with pytest.raises(RuntimeError, match="RAPID_MLX_QWEN4_PLE_COLUMNS=0"):
        table.pack_columns(RANGES)
    assert getattr(table, "column_tables", None) is None


def _ple_model():
    from tests.test_qwen4_exp_vendored import _ple_args

    return Model(ModelArgs(model_type="qwen4_moe", text_config=asdict(_ple_args())))


def test_installer_keeps_model_logits_identical(monkeypatch):
    monkeypatch.delenv("RAPID_MLX_QWEN4_PLE_COLUMNS", raising=False)
    mx.random.seed(0)
    model = _ple_model()
    mx.eval(model.parameters())
    tokens = mx.array([[1, 2, 3, 31, 4, 5]])
    expected = model(tokens)
    assert qwen4_exp.install_qwen4_ple_column_tables(model) == 1
    actual = model(tokens)
    np.testing.assert_array_equal(np.array(actual), np.array(expected))


def test_installer_opt_out(monkeypatch):
    monkeypatch.setenv("RAPID_MLX_QWEN4_PLE_COLUMNS", "0")
    model = _ple_model()
    assert qwen4_exp.install_qwen4_ple_column_tables(model) == 0
    assert len(model.layers[0].ple.ple_embedding.ngram_embedding.shards) == 4


def _mixed_quantization(table):
    nn.quantize(table, group_size=32, bits=4)
    table.shards[1] = nn.QuantizedEmbedding(4, 64, group_size=32, bits=8)


def _mixed_types(table):
    table.shards[1] = nn.QuantizedEmbedding(4, 64, group_size=32, bits=4)


def _unsupported_type(table):
    table.shards[0] = nn.Linear(64, 4)


@pytest.mark.parametrize(
    "mutate", [_mixed_quantization, _mixed_types, _unsupported_type]
)
def test_unsupported_shard_layouts_keep_shards(mutate):
    table = ShardedEmbedding(num_embeddings=16, dims=64, parts=4)
    mutate(table)
    assert table.pack_columns(RANGES) is False
    assert len(table.shards) == 4


def test_column_count_mismatch_is_rejected():
    table = ShardedEmbedding(num_embeddings=16, dims=4, parts=4)
    assert table.pack_columns(RANGES) is True
    with pytest.raises(ValueError, match="do not match"):
        table(mx.zeros((1, 2, 2), dtype=mx.int32))


def test_non_sharded_table_is_left_alone(monkeypatch):
    monkeypatch.delenv("RAPID_MLX_QWEN4_PLE_COLUMNS", raising=False)
    model = _ple_model()
    ple_embedding = model.layers[0].ple.ple_embedding
    ple_embedding.ngram_embedding = nn.Embedding(4, 4)
    assert ple_embedding.pack_column_tables() is False
    assert qwen4_exp.install_qwen4_ple_column_tables(model) == 0
