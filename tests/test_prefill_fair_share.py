"""Time shared between reading and writing sessions, on the real mlx-lm batch generator."""

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_lm")
pytestmark = pytest.mark.requires_mlx

import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.llama import Model, ModelArgs

from rapid_mlx import scheduler as scheduler_module
from rapid_mlx.fair_share import FairShare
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


def _scheduler(model, target_ms):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(decode_stall_target_ms=target_ms)
    scheduler._fair_share = FairShare()
    scheduler.running, scheduler.waiting = {}, []
    scheduler.batch_generator = BatchGenerator(
        model, max_tokens=200, prefill_step_size=8, completion_batch_size=8
    )
    return scheduler


def _run(model, target_ms, monkeypatch, steps=80, share=None):
    """Per step: did a chunk run, and which rows produced a token."""
    scheduler = _scheduler(model, target_ms)
    if share is not None:
        monkeypatch.setattr(scheduler_module, "decode_share", lambda *_: share)
    bg = scheduler.batch_generator
    (writer,) = bg.insert([[1, 2, 3]])
    while not len(bg._generation_batch):
        scheduler._next_with_fair_share()
    (reader,) = bg.insert([[(i % 60) + 1 for i in range(41)]])
    log, tokens = [], {writer: [], reader: []}
    for _ in range(steps):
        before = bg._prompt_tokens_counter
        _, generated = scheduler._next_with_fair_share()
        for response in generated:
            tokens[response.uid].append(response.token)
        log.append((bg._prompt_tokens_counter > before, {r.uid for r in generated}))
    return scheduler, log, tokens, writer, reader


def test_writer_decodes_alone_until_it_had_its_share(model, monkeypatch):
    # A share too large to be paid off keeps decode alone after one chunk.
    _, log, _, writer, reader = _run(model, 250, monkeypatch, share=1e9)
    assert sum(chunk for chunk, _ in log) == 1
    assert all(writer in uids for _, uids in log)
    # A tiny share: one round pays for more than one chunk, and that is carried.
    _, log, _, writer, reader = _run(model, 250, monkeypatch, share=1e-9)
    chunks = [i for i, (chunk, _) in enumerate(log) if chunk]
    assert len(chunks) == 5  # 40 prompt tokens before the last, 8 per chunk
    assert [b - a for a, b in zip(chunks, chunks[1:])] == [2, 1, 1, 1]
    # The reader's last chunk is followed at once by its first token.
    first = next(i for i, (_, uids) in enumerate(log) if reader in uids)
    assert first - chunks[-1] <= 2


def test_zero_target_keeps_one_decode_step_per_chunk(model, monkeypatch):
    _, log, _, _, _ = _run(model, 0, monkeypatch)
    chunks = [i for i, (chunk, _) in enumerate(log) if chunk]
    assert {b - a for a, b in zip(chunks, chunks[1:])} == {1}


def test_sharing_does_not_change_tokens(model, monkeypatch):
    _, _, shared, writer, reader = _run(model, 250, monkeypatch, share=1e-9)
    _, _, plain, writer0, reader0 = _run(model, 0, monkeypatch)
    for a, b in ((writer, writer0), (reader, reader0)):
        n = min(len(shared[a]), len(plain[b]))
        assert n > 20
        assert shared[a][:n] == plain[b][:n]


def test_capacity_is_restored_and_prefill_alone_is_not_held(model, monkeypatch):
    scheduler, *_ = _run(model, 250, monkeypatch)
    assert scheduler.batch_generator.completion_batch_size == 8
    alone = _scheduler(model, 250)
    bg = alone.batch_generator
    bg.insert([[(i % 60) + 1 for i in range(41)]])
    for _ in range(5):
        before = bg._prompt_tokens_counter
        alone._next_with_fair_share()
        assert bg._prompt_tokens_counter > before
