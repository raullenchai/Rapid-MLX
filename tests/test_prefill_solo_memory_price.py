# SPDX-License-Identifier: Apache-2.0
"""A long prompt is priced from what a whole prefill of its size really used.

Bytes per chunk token measured on a small chunk include its fixed cost. Scaled
to a full chunk they charged about twice the real peak, so a 48 GB Mac ran
long sessions one at a time although they fit together.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("mlx")
pytestmark = pytest.mark.requires_mlx

from rapid_mlx import scheduler as scheduler_module
from rapid_mlx.scheduler import _PREFILL_SHAPE_SAMPLES_MAX
from tests.test_metal_cap_enforcement import _make_request, _make_scheduler

GB = 10**9
BETA = 12 * 4 * 8


@pytest.fixture
def sched():
    s = _make_scheduler()
    s.config.prefill_step_size = 2048
    s._resolve_kv_bytes_per_token = lambda: 20480
    s._prefill_attention_beta = BETA
    # A 384-token step that used 0.69 GB, as measured on a 35B hybrid.
    s._prefill_workspace_per_chunk = 0.69 * GB / 384
    s._prefill_workspace_high_water = 0.0
    s._prefill_workspace_max_context = 8128
    s._prefill_workspace_calibrated = True
    return s


def price(s, tokens, cached=0):
    request = _make_request(tokens=tokens)
    request.cached_tokens = cached
    return s._prefill_workspace_bytes(request, solo=True)


def test_completed_long_prefill_replaces_the_scaled_small_chunk(sched):
    assert price(sched, 8128) > 4.5 * GB
    sched._record_prefill_shape(2048, 8128, int(2.52 * GB))
    assert price(sched, 8128) == int(2.52 * GB * 1.25)
    # Several rows at once keep the old, padded price.
    assert sched._prefill_workspace_bytes(_make_request(tokens=8128)) > 4.5 * GB


@pytest.mark.parametrize("chunk", [288, 1945, 2047])
def test_smaller_chunk_is_scaled_up_to_a_full_one(sched, chunk):
    peak = int(0.6 * GB)
    sched._record_prefill_shape(chunk, 8128, peak)
    assert price(sched, 8128) == min(
        int(peak * (2048 / chunk) * 1.25),
        int(2048 * (0.69 * GB / 384) * 1.25),
    )


def test_no_evidence_keeps_the_scaled_price(sched):
    assert sched._measured_solo_workspace(2048, 8128, BETA) is None


def test_longer_prompt_pays_the_attention_bound_beyond_the_evidence(sched):
    sched._record_prefill_shape(2048, 8128, int(2.52 * GB))
    extra = BETA * 2048 * 500
    assert price(sched, 8628) == int((int(2.52 * GB) + extra) * 1.25)


def test_price_never_drops_below_a_smaller_measured_shape(sched):
    sched._prefill_workspace_per_chunk = 10 * GB / 2048
    for order in ((0, 1, 2), (2, 1, 0), (1, 2, 0)):
        shapes = [
            (2048, 4096, 3 * GB),
            (2048, 8192, 1 * GB),  # lucky low reading
            (1024, 6000, 2 * GB),
        ]
        sched._prefill_shape_samples = []
        for index in order:
            sched._record_prefill_shape(*shapes[index])
        prices = [price(sched, n) for n in (4096, 6000, 8192)]
        assert prices == sorted(prices)
        assert prices[0] >= 3 * GB * 1.25
    # A larger chunk at a short context does not hide a smaller, longer one.
    sched._prefill_shape_samples = [(2048, 1000, GB), (1024, 9000, 9 * GB)]
    assert price(sched, 9000) >= 9 * GB * 1.25


def test_repeated_low_samples_keep_the_highest_peak(sched):
    sched._record_prefill_shape(2048, 8128, 3 * GB)
    sched._record_prefill_shape(2048, 8128, 1 * GB)
    assert sched._prefill_shape_samples == [(2048, 8128, 3 * GB)]


def test_evidence_is_bounded_and_keeps_the_longest_prompts(sched):
    for n in range(1, 100):
        sched._record_prefill_shape(2048, n * 1000, n)
    assert len(sched._prefill_shape_samples) == _PREFILL_SHAPE_SAMPLES_MAX
    assert sched._prefill_shape_samples[-1] == (2048, 99_000, 99)


def run_step(s, rows, peak, intact=True):
    with (
        patch.object(scheduler_module.mx, "get_peak_memory", return_value=peak),
        patch.object(scheduler_module, "sample_window_intact", return_value=intact),
    ):
        s._finish_prefill_memory_sample((0, rows, 1))


def test_steps_covered_by_a_later_one_are_folded_into_it(sched):
    request = _make_request(tokens=8128)
    run_step(sched, [(request, 2048, 2048)], 3 * GB)
    run_step(sched, [(request, 2048, 6144)], 2 * GB)
    run_step(sched, [(request, 1984, 8128)], 1 * GB)
    assert request._prefill_memory_shapes == [
        (2048, 6144, 3 * GB),
        (1984, 8128, 1 * GB),
    ]


def test_a_large_early_chunk_is_not_evidence_at_the_long_context(sched):
    """2048-token chunks early and 256-token ones late never measured
    2048 tokens at the full context, so that must not be priced as known."""
    request = _make_request(tokens=8128)
    run_step(sched, [(request, 2048, 2048)], 2 * GB)
    run_step(sched, [(request, 256, 8128)], 1 * GB)
    for shape in request._prefill_memory_shapes:
        sched._record_prefill_shape(*shape)
    sched._prefill_workspace_per_chunk = 100 * GB / 2048
    extra = BETA * 2048 * (8128 - 2048)
    assert price(sched, 8128) == int((2 * GB + extra) * 1.25)


@pytest.mark.parametrize("broken", ["shared", "race"])
def test_a_step_without_its_own_measurement_is_not_evidence(sched, broken):
    request, other = _make_request(tokens=8128), _make_request(rid="b", tokens=8128)
    if broken == "shared":
        run_step(sched, [(request, 2048, 2048), (other, 2048, 2048)], 4 * GB)
    else:
        run_step(sched, [(request, 2048, 2048)], 4 * GB, intact=False)
    assert request._prefill_memory_shapes == []


@pytest.mark.parametrize(
    ("finish_reason", "shape", "recorded"),
    [
        (None, [(2048, 8128, 7)], [(2048, 8128, 7)]),
        (None, [], []),
        ("abort", [(2048, 8128, 7)], []),
    ],
)
def test_only_a_first_token_commits_the_evidence(sched, finish_reason, shape, recorded):
    request = _make_request(tokens=4)
    request._prefill_memory_sampled = True
    request._prefill_memory_shapes = shape
    sched.running[request.request_id] = request
    sched.uid_to_request_id[1] = request.request_id
    response = SimpleNamespace(
        uid=1, token=5, finish_reason=finish_reason, logprobs=None, prompt_cache=None
    )
    sched._process_batch_responses([response])
    assert getattr(sched, "_prefill_shape_samples", []) == recorded


def test_measured_price_lets_a_long_prompt_join_a_running_session(sched):
    """48 GB Mac, 31.8 GB active: the join fits, but the old price refused it."""
    writer = _make_request(rid="writer", tokens=100)
    sched.running["writer"] = writer
    sched._resolve_metal_cap_bytes = lambda: int(36.18 * GB)
    sched._current_metal_active_bytes = lambda: int(31.77 * GB)
    sched._resolve_kv_fixed_baseline_bytes = lambda: 0
    sched._estimate_request_kv_bytes = lambda r, **kwargs: int(0.24 * GB)
    sched._kv_sliding_slot_bytes = sched._kv_sliding_window = 0
    joiner = _make_request(rid="joiner", tokens=8128)
    assert not sched._prefill_cohort_fits(joiner)
    sched._record_prefill_shape(2048, 8128, int(2.52 * GB))
    assert sched._prefill_cohort_fits(joiner)
    sched._current_metal_active_bytes = lambda: int(33.5 * GB)
    assert not sched._prefill_cohort_fits(joiner)
