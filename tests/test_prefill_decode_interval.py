"""Decode rounds between prompt chunks, on the real mlx-lm batch generator."""

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_lm")
pytestmark = pytest.mark.requires_mlx

import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.llama import Model, ModelArgs

from rapid_mlx.scheduler import Scheduler


@pytest.fixture(scope="module")
def model():
    mx.random.seed(0)
    return Model(
        ModelArgs(
            model_type="llama",
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=64,
        )
    )


def _scheduler(model, interval):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(prefill_decode_interval=interval)
    scheduler._decode_rounds_before_prefill = 0
    scheduler.batch_generator = BatchGenerator(
        model, max_tokens=200, prefill_step_size=8, completion_batch_size=8
    )
    return scheduler


def _run(model, interval, steps=80):
    """Per step: did a chunk run, and which rows produced a token."""
    scheduler = _scheduler(model, interval)
    bg = scheduler.batch_generator
    (writer,) = bg.insert([[1, 2, 3]])
    while not len(bg._generation_batch):
        scheduler._next_with_decode_interval()
    (reader,) = bg.insert([[(i % 60) + 1 for i in range(41)]])
    log, tokens = [], {writer: [], reader: []}
    for _ in range(steps):
        before = bg._prompt_tokens_counter
        _, generated = scheduler._next_with_decode_interval()
        for response in generated:
            tokens[response.uid].append(response.token)
        log.append((bg._prompt_tokens_counter > before, {r.uid for r in generated}))
    return scheduler, log, tokens, writer, reader


def test_decode_runs_the_interval_between_chunks(model):
    _, log, _, writer, reader = _run(model, 3)
    chunks = [i for i, (chunk, _) in enumerate(log) if chunk]
    assert len(chunks) == 5  # 40 prompt tokens before the last, 8 per chunk
    assert {b - a for a, b in zip(chunks, chunks[1:])} == {4}
    assert all(writer in uids for _, uids in log)
    # The reader's last chunk is followed at once by its first token.
    first = next(i for i, (_, uids) in enumerate(log) if reader in uids)
    assert first - chunks[-1] <= 2


def test_zero_interval_keeps_one_decode_step_per_chunk(model):
    _, log, _, _, _ = _run(model, 0)
    chunks = [i for i, (chunk, _) in enumerate(log) if chunk]
    assert {b - a for a, b in zip(chunks, chunks[1:])} == {1}


def test_interval_does_not_change_tokens(model):
    _, _, with_interval, writer, reader = _run(model, 3)
    _, _, without, writer0, reader0 = _run(model, 0)
    for a, b in ((writer, writer0), (reader, reader0)):
        n = min(len(with_interval[a]), len(without[b]))
        assert n > 20
        assert with_interval[a][:n] == without[b][:n]


def test_capacity_is_restored_and_prefill_alone_is_not_held(model):
    scheduler, *_ = _run(model, 3)
    assert scheduler.batch_generator.completion_batch_size == 8
    alone = _scheduler(model, 3)
    bg = alone.batch_generator
    bg.insert([[(i % 60) + 1 for i in range(41)]])
    for _ in range(5):
        before = bg._prompt_tokens_counter
        alone._next_with_decode_interval()
        assert bg._prompt_tokens_counter > before
