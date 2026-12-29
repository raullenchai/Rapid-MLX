"""How time is split between writing and reading sessions, without a model.

Token-level behaviour is in ``tests/test_prefill_fair_share.py``.
"""

from types import SimpleNamespace

import pytest

from rapid_mlx import scheduler as scheduler_module
from rapid_mlx.fair_share import FairShare
from rapid_mlx.scheduler import Scheduler


def _stub(target_ms=250, **changes):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(decode_stall_target_ms=target_ms)
    scheduler.running, scheduler.waiting = {}, []
    scheduler._fair_share = FairShare()
    scheduler._fair_share.owed_s = 0.02
    bg = SimpleNamespace(
        _generation_batch=[1],
        _currently_processing=[[[[1, 2]], 0, 2]],
        _prompt_tokens_counter=0,
        _prompt_time_counter=0.0,
        completion_batch_size=8,
    )
    vars(bg).update(changes)
    scheduler.batch_generator = bg
    return scheduler, bg


@pytest.mark.parametrize(
    "changes",
    [
        {"_generation_batch": []},
        {"_mtp_vendored_admission_owner": 7},
        {"_currently_processing": [[[[1]], 1, 2]]},
    ],
)
def test_hold_ends_when_there_is_nothing_to_protect(changes):
    scheduler, bg = _stub(**changes)
    assert scheduler._defer_prefill_for_decode(bg) is False
    assert scheduler._fair_share.owed_s == 0


@pytest.mark.parametrize(
    ("writing", "reading", "rounds"),
    # A 100 ms chunk, then 10 ms decode rounds: every session gets equal time.
    [(1, 1, 10), (1, 2, 5), (3, 1, 30), (16, 1, 40), (1, 16, 3)],
)
def test_writers_get_one_equal_share_of_time_each(
    monkeypatch, writing, reading, rounds
):
    scheduler, bg = _stub(_generation_batch=[1] * writing)
    scheduler._fair_share.settle()
    scheduler.waiting = [object()] * reading
    clock, chunks = [0.0], []
    monkeypatch.setattr(
        scheduler_module, "time", SimpleNamespace(perf_counter=lambda: clock[0])
    )

    def step():
        if bg.completion_batch_size:
            chunks.append(True)
            bg._prompt_tokens_counter += 100
            bg._prompt_time_counter += 0.1
            clock[0] += 0.1
        else:
            chunks.append(False)
            clock[0] += 0.01

    bg.next = step
    for _ in range(100):
        scheduler._next_with_fair_share()
    at = [i for i, chunk in enumerate(chunks) if chunk]
    assert at[0] == 0
    assert all(abs(b - a - 1 - rounds) <= 1 for a, b in zip(at, at[1:]))
    assert bg.completion_batch_size == 8


def test_zero_target_never_holds_a_chunk():
    scheduler, bg = _stub(target_ms=0)
    seen = []
    bg.next = lambda: seen.append(bg.completion_batch_size)
    scheduler._next_with_fair_share()
    assert seen == [8]


def test_capacity_set_by_the_mtp_lock_survives_a_held_call():
    scheduler, bg = _stub()

    def locked_next():
        assert bg.completion_batch_size == 0
        bg.completion_batch_size = 1
        return [], []

    bg.next = locked_next
    scheduler._next_with_fair_share()
    assert bg.completion_batch_size == 1
