"""When prompt chunks are held back for live decode, without a real model.

Token-level behaviour is in ``tests/test_prefill_decode_interval.py``.
"""

from types import SimpleNamespace

import pytest

from rapid_mlx.scheduler import Scheduler, SchedulerConfig


def _stub(**changes):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._decode_rounds_before_prefill = 2
    bg = SimpleNamespace(
        _generation_batch=[1], _currently_processing=[[[[1, 2]], 0, 2]]
    )
    vars(bg).update(changes)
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
    assert scheduler._decode_rounds_before_prefill == 0


def test_held_call_only_decodes_and_restores_the_capacity():
    scheduler, bg = _stub(completion_batch_size=8)
    scheduler.config = SimpleNamespace(prefill_decode_interval=2)
    seen = []
    bg.next = lambda: seen.append(bg.completion_batch_size)
    scheduler.batch_generator = bg
    for _ in range(3):
        scheduler._next_with_decode_interval()
    assert seen == [0, 0, 8]
    assert bg.completion_batch_size == 8


def test_capacity_set_by_the_mtp_lock_survives_a_held_call():
    scheduler, bg = _stub(completion_batch_size=8)
    scheduler.config = SimpleNamespace(prefill_decode_interval=2)

    def locked_next():
        assert bg.completion_batch_size == 0
        bg.completion_batch_size = 1
        return [], []

    bg.next = locked_next
    scheduler.batch_generator = bg
    scheduler._next_with_decode_interval()
    assert bg.completion_batch_size == 1


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_config_rejects_invalid_interval(value):
    with pytest.raises(ValueError):
        SchedulerConfig(prefill_decode_interval=value)
