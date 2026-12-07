"""CPU parity and dispatch ordering for asynchronous SSD PLE gathers."""

import copy
from concurrent.futures import Future
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytestmark = pytest.mark.requires_mlx
mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from rapid_mlx.models import qwen4_ple_offload as offload
from rapid_mlx.models.qwen4_exp import DecoderLayer, Model, ModelArgs, ShardedEmbedding


@pytest.fixture(autouse=True)
def cpu_only():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


def disk_table(tmp_path, resident):
    tensors, ranges = {}, []
    start = 0
    for i, shard in enumerate(resident.shards):
        prefix = f"shard{i}"
        for leaf in ("weight", "scales", "biases"):
            value = getattr(shard, leaf, None)
            if value is None:
                continue
            data = np.asarray(value)
            path = tmp_path / f"{prefix}.{leaf}.bin"
            data.tofile(path)
            tensors[f"{prefix}.{leaf}"] = (
                str(path),
                0,
                data.shape,
                data.dtype,
                data.nbytes,
            )
        end = start + shard.weight.shape[0]
        ranges.append((prefix, start, end))
        start = end
    shard = resident.shards[0]
    dims = getattr(shard, "dims", shard.weight.shape[1])
    return offload.MemmapPLEEmbedding(tensors, ranges, dims)


def equal(a, b):
    if isinstance(a, mx.array):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert mx.array_equal(a, b).item()
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("quantized", [False, True])
def test_singleton_gather_matches_general_path(tmp_path, quantized):
    mx.random.seed(4)
    resident = ShardedEmbedding(384, 64, 3)
    if quantized:
        nn.quantize(resident, group_size=32, bits=4)
    table = disk_table(tmp_path, resident)
    unique = np.unique
    try:
        for values in ([0, 128, 256], [127, 255, 383]):
            ids = mx.array(values).reshape(1, 1, 3)
            general = table.prefetch(ids.reshape(3))
            with patch.object(np, "unique", side_effect=AssertionError("sorted")):
                direct = table.prefetch(ids)
            assert direct[2] is None  # Rows are already in output order.
            for actual, expected in zip(direct[1], general[1]):
                if expected is None:
                    assert actual is None
                else:
                    assert actual.dtype == expected.dtype
                    assert actual.tobytes() == expected.tobytes()
            actual = np.asarray(table.finish_prefetch(direct))
            expected = np.asarray(table.finish_prefetch(general))
            assert actual.shape == (1, 1, 3, 64)
            assert actual.dtype == expected.dtype
            assert actual.tobytes() == expected.tobytes()

        with (
            patch.object(np, "unique", wraps=unique) as sort,
            patch.object(
                type(table), "_advise_rows", side_effect=AssertionError("hinted")
            ),
        ):
            for ids in (
                mx.array([256, 0, 0]).reshape(1, 1, 3),  # Segment guard miss.
                mx.array([0, 128, 256]).reshape(3, 1, 1),  # Batch > 1.
                mx.array([0, 128, 256]).reshape(1, 3, 1),  # Prefill.
                mx.array([[[0, 128]]]),  # Head count differs from shard count.
            ):
                equal(table(ids), resident(ids))
            assert sort.call_count == 4
    finally:
        table.close()


@pytest.mark.parametrize("fail", [False, True])
def test_singleton_row_advice(tmp_path, monkeypatch, fail):
    page = offload.mmap.PAGESIZE
    row_bytes = 2 * page
    dims = row_bytes // 4
    offset = page - 4
    path = tmp_path / "wide.bin"
    rows = np.arange(2 * dims, dtype=np.float32).reshape(2, dims)
    path.write_bytes(bytes(offset) + rows.tobytes())
    tensors = {"a.weight": (str(path), offset, rows.shape, rows.dtype, rows.nbytes)}
    monkeypatch.setattr(offload, "_WILLNEED", 1)
    table = offload.MemmapPLEEmbedding(tensors, [("a", 0, 2)], dims)
    try:
        (((mapping, start, size),),) = table._row_advice
        proxy = MagicMock()
        proxy.__len__.return_value = len(mapping)
        if fail:
            proxy.madvise.side_effect = OSError("unsupported hint")
        table._row_advice = [((proxy, start, size),)]
        equal(table(mx.array([[[1]]])), mx.array(rows[1:]).reshape(1, 1, 1, dims))
        proxy.madvise.assert_called_once_with(1, 2 * page, 3 * page - 4)
        proxy.madvise.reset_mock()
        monkeypatch.setattr(offload, "_WILLNEED", None)
        equal(table(mx.array([[[0]]])), mx.array(rows[:1]).reshape(1, 1, 1, dims))
        proxy.madvise.assert_not_called()
    finally:
        table.close()


def test_singleton_read_ahead_tracks_recent_rows_and_page_ins(tmp_path, monkeypatch):
    table = disk_table(tmp_path, ShardedEmbedding(384, 64, 3))
    usage = SimpleNamespace(ru_majflt=0)
    monkeypatch.setattr(offload, "_WILLNEED", 1)
    monkeypatch.setattr(offload, "getrusage", lambda _: usage, raising=False)
    monkeypatch.setattr(offload, "_RECENT_SINGLETON_ROWS", 2, raising=False)
    a, b, c = (mx.array([[[i, i + 128, i + 256]]]) for i in range(3))
    try:
        with patch.object(type(table), "_advise_rows") as advise:
            for ids, expected in [(a, 1), (a, 1), (b, 2), (a, 2)]:
                table.prefetch(ids)
                assert advise.call_count == expected
            usage.ru_majflt += 1
            for ids, expected in [(a, 3), (a, 3), (b, 4), (c, 5), (a, 6)]:
                table.prefetch(ids)
                assert advise.call_count == expected
    finally:
        table.close()


@pytest.mark.parametrize("quantized", [False, True])
def test_gather_paths(tmp_path, quantized):
    mx.random.seed(4)
    resident = ShardedEmbedding(384, 64, 3)
    if quantized:
        nn.quantize(resident, group_size=32, bits=4)
    table = disk_table(tmp_path, resident)
    try:
        # Reordered duplicates spanning two shards; leave the third untouched.
        ids = mx.array([list(range(200, -1, -1)) + [3, 130, 3]])
        handle = table.prefetch(ids)
        assert handle[3] and all(isinstance(f, Future) for f in handle[3])
        pool = table._pool
        assert table._get_pool() is pool
        equal(table.finish_prefetch(handle), resident(ids))
        equal(table(ids), resident(ids))
        for values in ([7, 2, 7], list(range(32))):
            ids = mx.array([values])
            handle = table.prefetch(ids)
            assert handle[3] == ()
            equal(table.finish_prefetch(handle), resident(ids))
        empty = table(mx.array([], dtype=mx.int32).reshape(2, 0))
        assert empty.shape == (2, 0, 64) and empty.dtype == mx.float32
        for bad in (-1, table.total_rows):
            with pytest.raises(IndexError, match="PLE row index out of bounds"):
                table.prefetch(mx.array([bad]))
    finally:
        table.close()
    assert table._pool is None
    with pytest.raises(RuntimeError, match="shutdown"):
        pool.submit(lambda: None)
    table.close()
    with pytest.raises(RuntimeError, match="MemmapPLEEmbedding is closed"):
        table.prefetch(mx.array([0]))


def test_close_waits_for_workers_before_unmapping(tmp_path, monkeypatch):
    resident = ShardedEmbedding(128, 64, 1)
    table = disk_table(tmp_path, resident)
    entered, release, shutdown = Event(), Event(), Event()
    original = offload._copy_slice

    def blocked(*args):
        entered.set()
        assert release.wait(10)
        assert table._segments and all(
            not mm._mmap.closed for mm in table._mmaps.values()
        )
        original(*args)

    monkeypatch.setattr(offload, "_copy_slice", blocked)
    handle = table.prefetch(mx.arange(64))
    assert entered.wait(10)
    pool = table._pool
    original_shutdown = pool.shutdown

    def shutting_down(*args, **kwargs):
        shutdown.set()
        return original_shutdown(*args, **kwargs)

    monkeypatch.setattr(pool, "shutdown", shutting_down)
    closer = Thread(target=table.close)
    closer.start()
    try:
        assert shutdown.wait(10)
        assert closer.is_alive()
    finally:
        release.set()
        closer.join(10)
    assert not closer.is_alive() and table._pool is None
    equal(table.finish_prefetch(handle), resident(mx.arange(64)))
    assert not table._segments and not table._mmaps


@pytest.fixture
def model_pair(tmp_path):
    config = dict(
        model_type="qwen4_moe",
        hidden_size=64,
        num_hidden_layers=3,
        vocab_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_count=4,
        hc_lowrank=8,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=4,
        indexer_compress_ratio=2,
        ple_layer_ids=[2],
        ple_embed_dim=256,
        ngram_size=3,
        heads_per_ngram=2,
        split_ngram_parts=4,
        ngram_vocab_size_base=257,
        make_ngram_vocab_size_divisible_by=4,
        eos_token_id=127,
    )
    mx.random.seed(7)
    resident = Model(ModelArgs.from_dict(config))
    resident.eval()
    mx.eval(resident.parameters())
    disk = copy.deepcopy(resident)
    embedding = disk.layers[1].ple.ple_embedding
    table = disk_table(tmp_path, embedding.ngram_embedding)
    embedding.ngram_embedding = table
    try:
        yield resident, disk, table
    finally:
        table.close()


@pytest.mark.parametrize(
    "scenario", ["prefill", "decode", "padded", "rollback", "training"]
)
def test_model_parity_and_overlap(model_pair, monkeypatch, scenario):
    resident, disk, table = model_pair
    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "0")
    caches = [model.make_cache() for model in (resident, disk)]
    if scenario in ("decode", "rollback"):
        for model, cache in zip((resident, disk), caches):
            mx.eval(model(mx.array([[1, 2, 3]]), cache=cache))
    if scenario == "training":
        resident.train()
        disk.train()
    tokens = mx.arange(64)[None, :]
    if scenario == "decode":
        tokens = mx.array([[7]])
    elif scenario == "padded":
        from mlx_lm.generate import _merge_caches

        tokens = mx.stack(
            [mx.arange(64), mx.concatenate([mx.arange(37), mx.zeros(27, mx.int32)])]
        )
        caches = [
            _merge_caches([model.make_cache(), model.make_cache()])
            for model in (resident, disk)
        ]
        for cache in caches:
            for layer_cache in cache:
                layer_cache.prepare(lengths=[64, 37], right_padding=[0, 27])
    kwargs = {"n_confirmed": 1, "return_hidden": True} if scenario == "rollback" else {}
    expected = resident(tokens, cache=caches[0], **kwargs)
    mx.eval(expected)
    events = []
    prefetch, finish, async_eval = table.prefetch, table.finish_prefetch, mx.async_eval

    def begin(ids):
        events.append("prefetch")
        handle = prefetch(ids)
        if scenario != "decode":
            assert len(np.unique(np.asarray(ids))) > 32 and handle[3]
        return handle

    def end(handle):
        events.append("finish")
        return finish(handle)

    def dispatch(*args):
        events.append("async")
        return async_eval(*args)

    layer_call = DecoderLayer.__call__

    def run_layer(layer, *args, **kwargs):
        index = next(i for i, candidate in enumerate(disk.layers) if candidate is layer)
        events.append(f"layer{index}")
        return layer_call(layer, *args, **kwargs)

    # __call__ also uses the gather API; distinguish it from early model prefetch.
    with (
        patch.object(type(table), "prefetch", lambda self, ids: begin(ids)),
        patch.object(type(table), "finish_prefetch", lambda self, handle: end(handle)),
        patch.object(mx, "async_eval", dispatch),
        patch.object(DecoderLayer, "__call__", run_layer),
    ):
        actual = disk(tokens, cache=caches[1], **kwargs)
        mx.eval(actual)
    equal(actual, expected)
    equal([c.state for c in caches[0]], [c.state for c in caches[1]])
    if scenario in ("decode", "training"):
        assert events == ["layer0", "layer1", "prefetch", "finish", "layer2"]
    else:
        assert events == ["prefetch", "layer0", "async", "finish", "layer1", "layer2"]
    if scenario == "rollback":
        for cache in caches:
            for layer_cache in cache:
                if hasattr(layer_cache, "restore_rollback"):
                    layer_cache.restore_rollback(1, tokens.shape[1])
                else:
                    layer_cache.trim(tokens.shape[1] - 1)
        equal([c.state for c in caches[0]], [c.state for c in caches[1]])
