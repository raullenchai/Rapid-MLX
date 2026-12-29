# SPDX-License-Identifier: Apache-2.0
"""Scope-locked tests for contention-aware prompt-slot admission."""

import sys
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("mlx")
pytestmark = pytest.mark.requires_mlx

from rapid_mlx import server
from rapid_mlx.cli import build_parser
from rapid_mlx.request import Request, RequestStatus, SamplingParams
from rapid_mlx.scheduler import Scheduler, SchedulerConfig
from tests.test_adaptive_prefill import _scheduler as _prefill_scheduler


def _request(request_id: str, tail: int, *, stop_ids=()) -> Request:
    request = Request(
        request_id=request_id,
        prompt=request_id,
        sampling_params=SamplingParams(stop_token_ids=list(stop_ids)),
    )
    request.prompt_token_ids = list(range(max(tail, 1)))
    request.remaining_tokens = list(range(tail))
    return request


def _selector(*requests: Request, max_deferrals: int = 8) -> Scheduler:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SchedulerConfig(
        scheduling_policy="shortest_validated_tail",
        scheduling_max_deferrals=max_deferrals,
    )
    scheduler.waiting = deque(requests)
    scheduler.running = {}
    scheduler.batch_generator = None
    scheduler._resolve_metal_cap_bytes = lambda: 0
    scheduler._current_sampler_params = None
    scheduler._admission_prefill_uids = set()
    scheduler.num_admission_deferrals = 0
    scheduler.num_admission_forced_grants = 0
    return scheduler


def test_default_policy_preserves_fcfs_and_validates_opt_in():
    assert SchedulerConfig().scheduling_policy == "fcfs"
    assert SchedulerConfig().scheduling_max_deferrals == 8
    with pytest.raises(ValueError, match="scheduling_policy"):
        SchedulerConfig(scheduling_policy="shortest_prompt")
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="scheduling_max_deferrals"):
            SchedulerConfig(scheduling_max_deferrals=invalid)


def test_shortest_validated_tail_wins_and_ties_remain_fifo():
    long = _request("long", 4096)
    short_first = _request("short-first", 8)
    short_second = _request("short-second", 8)
    scheduler = _selector(long, short_first, short_second)

    selected, forced = scheduler._select_waiting_request()
    assert selected is short_first
    assert not forced
    assert list(scheduler.waiting) == [long, short_first, short_second]
    scheduler._commit_waiting_selection(selected, forced)
    assert list(scheduler.waiting) == [long, short_second]
    assert long._admission_deferrals == 1
    assert short_second._admission_deferrals == 1


def test_incompatible_head_does_not_block_or_accrue_deferrals():
    incompatible = _request("incompatible", 1, stop_ids=(9,))
    compatible = _request("compatible", 20, stop_ids=(7,))
    scheduler = _selector(incompatible, compatible)
    scheduler.batch_generator = object()
    scheduler.running = {"live": object()}
    scheduler._current_sampler_params = (frozenset({7}), False)

    selected, forced = scheduler._select_waiting_request()
    assert selected is compatible
    scheduler._commit_waiting_selection(selected, forced)
    assert list(scheduler.waiting) == [incompatible]
    assert incompatible._admission_deferrals == 0


def test_max_deferrals_forces_oldest_compatible_request():
    old_long = _request("old-long", 4096)
    old_long._admission_deferrals = 2
    new_short = _request("new-short", 1)
    scheduler = _selector(old_long, new_short, max_deferrals=2)

    selected, forced = scheduler._select_waiting_request()
    assert selected is old_long
    assert forced
    scheduler._commit_waiting_selection(selected, forced)
    assert scheduler.num_admission_forced_grants == 1
    assert list(scheduler.waiting) == [new_short]


def test_cost_probe_does_not_mutate_invalid_cache_fallback():
    request = _request("invalid-cache", 0)
    request.prompt_token_ids = list(range(12))
    request.prompt_cache = []
    scheduler = _selector(request)

    assert scheduler._validated_prompt_tail_cost(request) == 12
    assert request.prompt_cache == []
    assert request.remaining_tokens == []


def test_cost_probe_rejects_stale_tail_and_accepts_current_prompt_suffix():
    request = _request("cache-hit", 100)
    request.prompt_cache = object()
    request.cached_tokens = 98
    request.remaining_tokens = [98, 99]
    scheduler = _selector(request)

    assert scheduler._validated_prompt_tail_cost(request) == 2
    request.remaining_tokens = [7, 8]
    assert scheduler._validated_prompt_tail_cost(request) == 100
    request.remaining_tokens = [98, 99]
    request.prompt_cache = SimpleNamespace(offset=97)
    assert scheduler._validated_prompt_tail_cost(request) == 100
    request.prompt_cache = SimpleNamespace(offset=-1)
    assert scheduler._validated_prompt_tail_cost(request) == 100
    request.prompt_cache = SimpleNamespace(offset="corrupt")
    assert scheduler._validated_prompt_tail_cost(request) == 100
    request.prompt_cache = SimpleNamespace(offset=True)
    assert scheduler._validated_prompt_tail_cost(request) == 100
    request.prompt_cache = SimpleNamespace(offset=98.9)
    assert scheduler._validated_prompt_tail_cost(request) == 100


def test_cost_probe_observes_nested_cache_offsets_without_mutation():
    cache = SimpleNamespace(
        caches=[SimpleNamespace(offset=2), [SimpleNamespace(offset=2)]]
    )

    assert Scheduler._observable_prompt_cache_offsets(cache) == ((2, 2), True)


def test_exact_cache_match_uses_trim_probe_and_safely_falls_back(monkeypatch):
    request = _request("exact-cache", 0)
    request.prompt_token_ids = [0, 1, 2]
    request.cached_tokens = 3
    request.prompt_cache = SimpleNamespace(offset=3)
    scheduler = _selector(request)
    scheduler._validate_cache = lambda _cache: True

    import mlx_lm.models.cache as cache_module

    monkeypatch.setattr(cache_module, "can_trim_prompt_cache", lambda _cache: True)
    assert scheduler._validated_prompt_tail_cost(request) == 1

    monkeypatch.setattr(cache_module, "can_trim_prompt_cache", lambda _cache: False)
    assert scheduler._validated_prompt_tail_cost(request) == 3

    def fail_trim(_cache):
        raise RuntimeError("unsupported cache")

    monkeypatch.setattr(cache_module, "can_trim_prompt_cache", fail_trim)
    assert scheduler._validated_prompt_tail_cost(request) == 3


def test_selection_is_read_only_until_admission_commit():
    old = _request("old", 100)
    old._admission_deferrals = 3
    short = _request("short", 1)
    scheduler = _selector(old, short)

    selected, forced = scheduler._select_waiting_request()

    assert selected is short and not forced
    assert list(scheduler.waiting) == [old, short]
    assert old._admission_deferrals == 3


def test_selection_returns_none_when_live_generator_is_incompatible():
    request = _request("incompatible", 1, stop_ids=(9,))
    scheduler = _selector(request)
    scheduler.batch_generator = object()
    scheduler.running = {"live": object()}
    scheduler._current_sampler_params = (frozenset({7}), False)

    assert scheduler._select_waiting_request() is None
    assert scheduler._schedule_waiting() == []
    assert list(scheduler.waiting) == [request]


@pytest.mark.parametrize("generator_ready", [False, True])
@pytest.mark.parametrize("policy", ["shortest_validated_tail", "fcfs"])
def test_admission_failure_preserves_queue_and_deferrals(generator_ready, policy):
    request = _request("retry", 1)
    request._admission_deferrals = 2
    scheduler = _selector(request)
    scheduler.config.scheduling_policy = policy
    scheduler._ensure_batch_generator = lambda _params: generator_ready
    if generator_ready:
        scheduler.batch_generator = None

    assert scheduler._schedule_waiting() == []
    assert list(scheduler.waiting) == [request]
    assert request._admission_deferrals == 2


def test_policy_grants_only_real_prompt_and_completion_headroom():
    scheduler = _selector()
    scheduler.config.prefill_batch_size = 2
    scheduler.config.completion_batch_size = 4
    scheduler.config.max_num_seqs = 9
    scheduler.running = {"a": object(), "b": object(), "c": object()}
    scheduler._admission_prefill_uids = {11}

    assert scheduler._shortest_tail_admission_capacity() == 1
    scheduler._admission_prefill_uids.add(12)
    assert scheduler._shortest_tail_admission_capacity() == 0

    scheduler.running = {"a": object()}
    scheduler._admission_prefill_uids.clear()
    scheduler.config.prefill_batch_size = 4
    scheduler.config.completion_batch_size = 2
    assert scheduler._shortest_tail_admission_capacity() == 1


def test_prompt_promotion_reopens_exactly_one_slot():
    scheduler = _selector()
    scheduler._admission_prefill_uids = {11, 12}
    scheduler._record_prompt_promotions(
        [
            SimpleNamespace(uid=11, end_of_prompt=True),
            SimpleNamespace(uid=12, end_of_prompt=False),
        ]
    )
    assert scheduler._admission_prefill_uids == {12}


def test_opt_in_keeps_excess_prompts_out_of_generator_but_fcfs_is_unchanged():
    def run(policy: str):
        scheduler = Scheduler(
            model=object(),
            tokenizer=SimpleNamespace(
                encode=lambda value: value,
                decode=lambda value: str(value),
                eos_token_id=0,
                eos_token_ids={0},
            ),
            config=SchedulerConfig(
                max_num_seqs=3,
                prefill_batch_size=1,
                completion_batch_size=3,
                enable_prefix_cache=False,
                scheduling_policy=policy,
            ),
        )
        scheduler.batch_generator = SimpleNamespace(
            insert=lambda *args, **kwargs: [100 + len(scheduler.running)]
        )
        scheduler._current_sampler_params = (frozenset(), False)
        for request in (
            _request("long", 100),
            _request("short", 2),
            _request("medium", 20),
        ):
            scheduler.requests[request.request_id] = request
            scheduler.waiting.append(request)
        return scheduler, scheduler._schedule_waiting()

    shortest, scheduled = run("shortest_validated_tail")
    assert [request.request_id for request in scheduled] == ["short"]
    assert [request.request_id for request in shortest.waiting] == ["long", "medium"]

    fcfs, scheduled = run("fcfs")
    assert [request.request_id for request in scheduled] == ["long", "short", "medium"]
    assert not fcfs.waiting


def test_empty_uid_insert_preserves_opt_in_request_without_spinning():
    scheduler = Scheduler(
        model=object(),
        tokenizer=SimpleNamespace(
            encode=lambda value: value,
            decode=lambda value: str(value),
            eos_token_id=0,
            eos_token_ids={0},
        ),
        config=SchedulerConfig(
            enable_prefix_cache=False,
            scheduling_policy="shortest_validated_tail",
        ),
    )
    scheduler.batch_generator = SimpleNamespace(insert=lambda *args, **kwargs: [])
    scheduler._current_sampler_params = (frozenset(), False)
    request = _request("retry-empty-uid", 1)
    scheduler.requests[request.request_id] = request
    scheduler.waiting.append(request)

    assert scheduler._schedule_waiting() == []
    assert list(scheduler.waiting) == [request]
    assert request._admission_deferrals == 0


def test_legacy_flat_response_runtime_falls_back_to_fcfs_without_sticking_slots():
    scheduler = Scheduler(
        MagicMock(),
        SimpleNamespace(
            encode=lambda value: value,
            decode=lambda value: str(value),
            eos_token_id=0,
            eos_token_ids={0},
        ),
        SchedulerConfig(
            enable_prefix_cache=False,
            scheduling_policy="shortest_validated_tail",
        ),
    )
    request = _request("live", 1)
    request.status = RequestStatus.RUNNING
    scheduler.requests = {request.request_id: request}
    scheduler.running = {request.request_id: request}
    scheduler.batch_generator = SimpleNamespace(
        next=lambda: [],
        _generation_batch=None,
        _prompt_batch=None,
        _currently_processing=(),
        _unprocessed_sequences=(),
    )
    scheduler._admission_prefill_uids = {11}

    scheduler.step()

    assert scheduler._shortest_tail_runtime_supported is False
    assert not scheduler._admission_prefill_uids
    stats = scheduler.get_stats()
    assert stats["configured_scheduling_policy"] == "shortest_validated_tail"
    assert stats["scheduling_policy"] == "fcfs"


def test_tuple_response_records_prompt_promotion_and_runtime_support():
    scheduler = Scheduler(
        MagicMock(),
        SimpleNamespace(
            encode=lambda value: value,
            decode=lambda value: str(value),
            eos_token_id=0,
            eos_token_ids={0},
        ),
        SchedulerConfig(
            enable_prefix_cache=False,
            scheduling_policy="shortest_validated_tail",
        ),
    )
    request = _request("live", 1)
    request.status = RequestStatus.RUNNING
    scheduler.requests = {request.request_id: request}
    scheduler.running = {request.request_id: request}
    scheduler.batch_generator = SimpleNamespace(
        next=lambda: ([SimpleNamespace(uid=11, end_of_prompt=True)], []),
        _generation_batch=None,
        _prompt_batch=None,
        _currently_processing=(),
        _unprocessed_sequences=(),
    )
    scheduler._admission_prefill_uids = {11}

    scheduler.step()

    assert scheduler._shortest_tail_runtime_supported is True
    assert not scheduler._admission_prefill_uids


def test_admission_mirror_is_cleared_on_generator_close_and_uid_forget():
    scheduler = Scheduler(
        MagicMock(),
        SimpleNamespace(eos_token_id=0, eos_token_ids={0}),
        SchedulerConfig(enable_prefix_cache=False),
    )
    scheduler._admission_prefill_uids = {7, 8}
    scheduler._close_batch_generator()
    assert not scheduler._admission_prefill_uids

    scheduler._admission_prefill_uids = {7}
    scheduler._forget_uid_grammar(7)
    assert not scheduler._admission_prefill_uids


def test_runtime_fallback_is_idempotent_and_ignored_for_fcfs():
    scheduler = _selector()
    scheduler._shortest_tail_runtime_supported = False
    scheduler._fallback_from_unobservable_prompt_runtime()
    assert scheduler._shortest_tail_runtime_supported is False

    scheduler.config.scheduling_policy = "fcfs"
    scheduler._shortest_tail_runtime_supported = None
    scheduler._fallback_from_unobservable_prompt_runtime()
    assert scheduler._shortest_tail_runtime_supported is None


def test_serve_cli_exposes_policy_and_starvation_bound():
    args = build_parser().parse_args(
        [
            "serve",
            "model",
            "--scheduling-policy",
            "shortest_validated_tail",
            "--scheduling-max-deferrals",
            "3",
        ]
    )
    assert args.scheduling_policy == "shortest_validated_tail"
    assert args.scheduling_max_deferrals == 3


def test_standalone_server_parser_registers_admission_flags(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["rapid_mlx.server", "--scheduling-policy", "invalid"],
    )

    with pytest.raises(SystemExit) as exc:
        server.main()

    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


# --- Decode-stall bound while another prompt prefills ----------------------


def _contended(scheduler, *, decoding=1, processed=0, samples=()):
    bg = scheduler.batch_generator
    bg._generation_batch = [object()] * decoding
    bg._currently_processing[0][1] = processed
    bg.prefill_batch_size = 8
    scheduler._prefill_cost_samples = deque(((128, c) for c in samples), maxlen=4)
    scheduler._decode_stall_chunk_size = None
    scheduler._decode_stall_bounded_chunks = 0
    scheduler.waiting, scheduler.running = deque(), {}
    return scheduler


def test_decode_stall_bound_is_idle_without_a_decoding_row():
    scheduler = _contended(_prefill_scheduler(prompt_tokens=16_000), decoding=0)
    scheduler._prefill_cost_samples.append((128, 0.003))
    assert scheduler._apply_adaptive_prefill_size() == 2048
    assert scheduler._decode_stall_bounded_chunks == 0


def test_decode_stall_bound_sizes_chunk_from_the_median_recent_cost():
    # 500 ms at 3.6 ms per row-token is 138 tokens: four whole 32-row tiles.
    # One slow chunk among them changes nothing.
    scheduler = _contended(
        _prefill_scheduler(prompt_tokens=16_000), samples=(0.0036, 0.009, 0.0036)
    )
    scheduler.config.decode_stall_target_ms = 500
    assert scheduler._apply_adaptive_prefill_size() == 128
    assert scheduler.batch_generator.prefill_step_size == 128
    assert scheduler.batch_generator._prompt_batch.prefill_step_size == 128
    assert scheduler._decode_stall_bounded_chunks == 1
    # The memory policy's own record is untouched, so the bound releases.
    assert scheduler._last_adaptive_prefill_size == 2048
    scheduler.batch_generator._generation_batch = []
    assert scheduler._apply_adaptive_prefill_size() == 2048
    assert scheduler._decode_stall_chunk_size is None


def test_decode_stall_bound_divides_budget_across_prefilling_rows():
    scheduler = _contended(_prefill_scheduler(prompt_tokens=16_000), samples=(0.001,))
    scheduler.batch_generator._currently_processing.append([[[0]], 0, 16_000])
    scheduler.config.decode_stall_target_ms = 500
    # 250 tokens a row: nine equal parts of the grid, in whole tiles.
    assert scheduler._apply_adaptive_prefill_size() == 256


def test_decode_stall_bound_respects_floor_and_cold_start():
    slow = _contended(_prefill_scheduler(prompt_tokens=16_000), samples=(0.1,))
    assert slow._apply_adaptive_prefill_size() == 64
    cold = _contended(_prefill_scheduler(prompt_tokens=16_000))
    assert cold._apply_adaptive_prefill_size() == 256


def test_decode_stall_bound_keeps_chunks_on_the_configured_grid():
    scheduler = _contended(
        _prefill_scheduler(prompt_tokens=16_000), processed=2048 - 40, samples=(0.0036,)
    )
    assert scheduler._apply_adaptive_prefill_size() == 40


def test_decode_stall_bound_ignores_what_a_short_prompt_cost():
    # 100 tokens at 3 ms each say nothing about 1,000 tokens at 0.5 ms each.
    scheduler = _contended(_prefill_scheduler(prompt_tokens=16_000))
    scheduler._prefill_cost_samples.extend([(1000, 0.0005), (100, 0.003)])
    scheduler.config.decode_stall_target_ms = 400
    row = scheduler.batch_generator._currently_processing[0]
    sizes = []
    while row[1] < 4096:
        sizes.append(scheduler._apply_adaptive_prefill_size())
        row[1] += sizes[-1]
    # 800 tokens fit the target; a grid step is three equal parts, not 800,
    # 800 and a remainder that costs a whole forward too.
    assert sizes == [704, 672, 672] * 2


@pytest.mark.parametrize("cost", [0.0002 * 1.07**i for i in range(60)])
@pytest.mark.parametrize("step", [512, 1024, 2048])
def test_decode_stall_bound_stays_near_the_target(cost, step):
    scheduler = _contended(_prefill_scheduler(prompt_tokens=16_000), samples=(cost,))
    scheduler.config.decode_stall_target_ms = 500
    chunk = scheduler._bound_prefill_chunk_for_decode(step)
    fits = max(64, 0.5 / cost // 32 * 32)
    assert chunk <= max(fits * 1.25, fits + 32)
    # Never far below it either, unless the step itself is close.
    assert chunk == step or chunk >= min(fits, step) / 2


def test_decode_stall_bound_keeps_every_row_on_the_grid():
    scheduler = _contended(
        _prefill_scheduler(prompt_tokens=16_000), processed=2048 - 40, samples=(0.0036,)
    )
    rows = scheduler.batch_generator._currently_processing
    rows.append([[[0]], 100, 16_000])
    visited = [{row[1]} for row in rows]
    for _ in range(200):
        chunk = scheduler._apply_adaptive_prefill_size()
        for row, seen in zip(rows, visited):
            row[1] += chunk
            seen.add(row[1])
    # Rows at different offsets each end a chunk on every grid position.
    for row, seen in zip(rows, visited):
        assert row[1] > 3 * 2048
        assert {2048, 4096, 6144} <= seen


def test_decode_stall_bound_keeps_a_newly_admitted_row_on_the_grid():
    scheduler = _contended(
        _prefill_scheduler(prompt_tokens=16_000), processed=2048 - 40, samples=(0.0036,)
    )
    bg = scheduler.batch_generator
    bg._unprocessed_sequences = [(0,)]
    # mlx-lm admits a queued row at progress 0 in the same dispatch.
    chunk = scheduler._apply_adaptive_prefill_size()
    admitted = [[[0]], 0, 16_000]
    assert 0 < chunk <= 2048 - admitted[1]
    bg._currently_processing.append(admitted)
    bg._unprocessed_sequences = []
    visited = {0}
    for row in bg._currently_processing:
        row[1] += chunk
    for _ in range(200):
        chunk = scheduler._apply_adaptive_prefill_size()
        for row in bg._currently_processing:
            row[1] += chunk
        visited.add(admitted[1])
    assert {2048, 4096} <= visited


def test_decode_stall_bound_tolerates_an_unreachable_target():
    scheduler = _contended(_prefill_scheduler(prompt_tokens=16_000), samples=(1e-9,))
    scheduler.config.decode_stall_target_ms = 1e308
    assert scheduler._apply_adaptive_prefill_size() == 2048


def test_decode_stall_bound_disabled_by_zero_target():
    scheduler = _contended(_prefill_scheduler(prompt_tokens=16_000), samples=(0.0036,))
    scheduler.config.decode_stall_target_ms = 0
    assert scheduler._apply_adaptive_prefill_size() == 2048


def test_prefill_cost_sample_ignores_tiny_chunks():
    scheduler = _contended(_prefill_scheduler(prompt_tokens=16_000))
    bg = scheduler.batch_generator
    bg._prompt_tokens_counter, bg._prompt_time_counter = 0, 0.0
    before = scheduler._prefill_cost_probe()
    bg._prompt_tokens_counter, bg._prompt_time_counter = 8, 0.08
    scheduler._record_prefill_cost(before)
    assert not scheduler._prefill_cost_samples
    before = scheduler._prefill_cost_probe()
    bg._prompt_tokens_counter, bg._prompt_time_counter = 136, 0.48
    scheduler._record_prefill_cost(before)
    assert list(scheduler._prefill_cost_samples) == [(128, pytest.approx(0.4 / 128))]


def test_decode_stall_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        SchedulerConfig(decode_stall_target_ms=-1)
    with pytest.raises(ValueError):
        SchedulerConfig(decode_stall_min_chunk_size=0)


def test_decode_stall_bound_applies_with_the_pressure_policy_disabled():
    scheduler = _contended(_prefill_scheduler(prompt_tokens=16_000), samples=[0.001])
    scheduler.config.adaptive_prefill = False
    scheduler.config.decode_stall_target_ms = 500
    dispatched = scheduler._apply_adaptive_prefill_size()
    assert dispatched == 512  # four equal parts of 2048 are nearest to 500
    bg = scheduler.batch_generator
    assert bg.prefill_step_size == dispatched
    assert bg._prompt_batch.prefill_step_size == dispatched
    assert scheduler._last_adaptive_prefill_size == 2048


def test_decode_stall_bound_skips_rows_it_cannot_read():
    scheduler = _contended(_prefill_scheduler(prompt_tokens=16_000), samples=[0.001])
    scheduler.config.decode_stall_target_ms = 500
    bg = scheduler.batch_generator
    bg._currently_processing = [[[list(range(1))]], [[list(range(1))], 0, 16_000]]
    assert scheduler._bound_prefill_chunk_for_decode(2048) == 256
    bg._generation_batch = 3
    assert scheduler._bound_prefill_chunk_for_decode(2048) == 2048


# GPU-hold bound for long-context prefill (#6248).


def _armed(**kwargs):
    scheduler = _prefill_scheduler(**kwargs)
    scheduler._prefill_hold_armed = True
    return scheduler


def _timed(scheduler, *, cost, context):
    scheduler._prefill_hold_sample = (cost, context)
    return scheduler


def test_gpu_hold_bound_halves_a_slow_long_context_chunk():
    # 2.9 ms per token at ~117k context: a 2048-token chunk would hold the
    # GPU for about six seconds, 256 tokens for well under one.
    scheduler = _timed(_armed(prompt_tokens=117_049), cost=0.0029, context=117_049)
    assert scheduler._apply_adaptive_prefill_size() == 256
    assert scheduler.batch_generator._prompt_batch.prefill_step_size == 256
    # The memory-selected size is untouched, so the bound is not sticky.
    assert scheduler._last_adaptive_prefill_size == 2048
    _timed(scheduler, cost=0.0009, context=117_049)
    assert scheduler._apply_adaptive_prefill_size() == 1024


def test_gpu_hold_bound_leaves_fast_chunks_and_short_prompts_alone():
    fast = _timed(_armed(prompt_tokens=117_049), cost=0.0004, context=117_049)
    assert fast._apply_adaptive_prefill_size() == 2048
    short = _timed(_armed(prompt_tokens=8_000), cost=0.0029, context=8_000)
    assert short._apply_adaptive_prefill_size() == 2048
    assert short._prefill_hold_chunk_size is None


def test_gpu_hold_bound_scales_a_short_prompt_sample_to_the_long_one():
    # 0.2 ms per token on a 10k prompt predicts 2 ms per token at 100k.
    scheduler = _timed(_armed(prompt_tokens=100_000), cost=0.0002, context=10_000)
    assert scheduler._apply_adaptive_prefill_size() == 256
    # A sample from a longer prompt is never scaled down.
    _timed(scheduler, cost=0.0004, context=200_000)
    assert scheduler._apply_adaptive_prefill_size() == 2048


def test_gpu_hold_bound_starts_small_before_any_chunk_is_timed():
    scheduler = _armed(prompt_tokens=100_000)
    assert scheduler._apply_adaptive_prefill_size() == 512


def test_gpu_hold_bound_shares_the_target_between_prefilling_rows():
    scheduler = _timed(_armed(prompt_tokens=100_000), cost=0.0006, context=100_000)
    assert scheduler._apply_adaptive_prefill_size() == 1024
    scheduler.batch_generator._currently_processing.append(
        [[list(range(1))], 0, 100_000]
    )
    assert scheduler._apply_adaptive_prefill_size() == 512
    # Rows about to be admitted from the queue share the same forward.
    bg = scheduler.batch_generator
    bg._unprocessed_sequences = [(7, [[1]], None, None, []), (8, [[1]], None, None, [])]
    bg.prefill_batch_size = 4
    assert scheduler._apply_adaptive_prefill_size() == 256


def test_gpu_hold_bound_only_takes_exact_halves_of_the_chunk():
    scheduler = _timed(_armed(prompt_tokens=100_000), cost=1.0, context=100_000)
    scheduler.config.prefill_step_size = 1536
    scheduler._last_adaptive_prefill_size = 1536
    assert scheduler._apply_adaptive_prefill_size() == 384


def test_gpu_hold_bound_stops_at_the_configured_grid_when_growing_back():
    scheduler = _timed(_armed(prompt_tokens=100_000), cost=0.0001, context=100_000)
    scheduler.batch_generator._currently_processing = [
        [[list(range(1))], 1536, 100_000],
        ["malformed"],
    ]
    assert scheduler._apply_adaptive_prefill_size() == 512


def test_gpu_hold_bound_respects_floor_memory_policy_and_off_switch():
    scheduler = _timed(_armed(prompt_tokens=100_000), cost=1.0, context=100_000)
    assert scheduler._apply_adaptive_prefill_size() == 256
    # Memory pressure already chose the floor: nothing left to halve.
    pressured = _timed(
        _armed(prompt_tokens=100_000, active=90_000), cost=1.0, context=100_000
    )
    assert pressured._apply_adaptive_prefill_size() == 256
    scheduler.config.prefill_gpu_hold_target_ms = 0
    assert scheduler._apply_adaptive_prefill_size() == 2048


def test_timed_chunk_records_cost_with_its_prompt_length():
    scheduler = _armed(prompt_tokens=100_000)
    scheduler._apply_adaptive_prefill_size()
    bg = scheduler.batch_generator
    bg._prompt_tokens_counter, bg._prompt_time_counter = 0, 0.0
    before = scheduler._prefill_cost_probe()
    bg._prompt_tokens_counter, bg._prompt_time_counter = 512, 1.024
    scheduler._record_prefill_cost(before)
    assert scheduler._prefill_hold_sample == (pytest.approx(0.002), 100_000)


@pytest.mark.parametrize("value", [-1, float("nan"), True, "1000"])
def test_gpu_hold_target_is_validated(value):
    with pytest.raises(ValueError, match="prefill_gpu_hold_target_ms"):
        SchedulerConfig(prefill_gpu_hold_target_ms=value)


def test_gpu_hold_bound_is_idle_until_the_gpu_stop_is_seen():
    scheduler = _timed(
        _prefill_scheduler(prompt_tokens=117_049), cost=0.0029, context=117_049
    )
    assert scheduler._apply_adaptive_prefill_size() == 2048
    scheduler._arm_prefill_gpu_hold(RuntimeError("[METAL] out of memory"))
    assert scheduler._apply_adaptive_prefill_size() == 2048
    error = RuntimeError(
        "[METAL] Command buffer execution failed: Impacting Interactivity "
        "(0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)."
    )
    scheduler._arm_prefill_gpu_hold(error)
    scheduler._arm_prefill_gpu_hold(error)
    assert scheduler._prefill_hold_armed is True
    assert scheduler._apply_adaptive_prefill_size() == 256
