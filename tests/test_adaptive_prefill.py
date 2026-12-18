"""Long-context adaptive prefill policy regression tests."""

import pytest

pytest.importorskip("mlx")
pytestmark = pytest.mark.requires_mlx


from types import SimpleNamespace

from rapid_mlx.scheduler import Scheduler, SchedulerConfig


def _scheduler(*, prompt_tokens=100_000, active=0, rss=0, cap=100_000):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SchedulerConfig(
        prefill_step_size=2048,
        adaptive_prefill=True,
        adaptive_prefill_min_tokens=32_768,
        adaptive_prefill_min_chunk_size=256,
    )
    scheduler.batch_generator = SimpleNamespace(
        prefill_step_size=2048,
        _prompt_batch=SimpleNamespace(prefill_step_size=2048, tokens=[[]]),
        _currently_processing=[[[list(range(1))], 0, prompt_tokens]],
        _unprocessed_sequences=[],
    )
    scheduler._resolve_metal_cap_bytes = lambda: cap
    scheduler._current_metal_active_bytes = lambda: active
    scheduler._current_process_resident_bytes = lambda: rss
    scheduler._last_adaptive_prefill_size = 2048
    scheduler._adaptive_prefill_protected_chunks = 0
    scheduler._adaptive_prefill_reduced_chunks = 0
    scheduler.running = {}
    return scheduler


def _armed(**kwargs):
    scheduler = _scheduler(**kwargs)
    scheduler._prefill_hold_armed = True
    return scheduler


def test_short_prefill_keeps_configured_chunk():
    scheduler = _scheduler(prompt_tokens=8_000, active=95_000)
    assert scheduler._select_adaptive_prefill_size() == 2048


def test_long_prefill_tightens_at_pressure_bands():
    assert _scheduler(active=69_000)._select_adaptive_prefill_size() == 2048
    assert _scheduler(active=70_000)._select_adaptive_prefill_size() == 1024
    assert _scheduler(active=80_000)._select_adaptive_prefill_size() == 512
    assert _scheduler(active=88_000)._select_adaptive_prefill_size() == 256


def test_process_footprint_wins_over_mlx_active():
    scheduler = _scheduler(active=50_000, rss=85_000)
    assert scheduler._select_adaptive_prefill_size() == 512


def test_cached_offset_counts_toward_long_context_guard():
    scheduler = _scheduler(prompt_tokens=2_000, active=75_000)
    scheduler.batch_generator._prompt_batch.tokens = [[0] * 100_000]
    assert scheduler._active_prefill_token_count() == 102_000
    assert scheduler._select_adaptive_prefill_size() == 1024


def test_running_request_supplies_full_offset_when_mlx_only_exposes_suffix():
    scheduler = _scheduler(prompt_tokens=16_000, active=75_000)
    scheduler.running = {
        "request": SimpleNamespace(model_prompt_tokens=96_000, num_prompt_tokens=96_000)
    }
    assert scheduler._active_prefill_token_count() == 96_000
    assert scheduler._select_adaptive_prefill_size() == 1024


def test_processed_prompt_tokens_are_not_double_counted():
    scheduler = _scheduler(prompt_tokens=64_000, active=75_000)
    scheduler.batch_generator._prompt_batch.tokens = [[0] * 1_024]
    scheduler.batch_generator._currently_processing[0][1] = 1_024
    assert scheduler._active_prefill_token_count() == 64_000


def test_active_prefill_only_downshifts_until_prompt_completes():
    scheduler = _scheduler(active=85_000)
    assert scheduler._apply_adaptive_prefill_size() == 512
    scheduler._current_metal_active_bytes = lambda: 65_000
    scheduler._current_process_resident_bytes = lambda: 65_000
    assert scheduler._apply_adaptive_prefill_size() == 512


def test_policy_never_grows_operator_chunk_or_crosses_floor():
    scheduler = _scheduler(active=99_000)
    scheduler.config.prefill_step_size = 128
    scheduler.config.adaptive_prefill_min_chunk_size = 256
    assert scheduler._select_adaptive_prefill_size() == 128


def test_apply_updates_future_and_in_progress_prompt_batches():
    scheduler = _scheduler(active=82_000)
    selected = scheduler._apply_adaptive_prefill_size()
    assert selected == 512
    assert scheduler.batch_generator.prefill_step_size == 512
    assert scheduler.batch_generator._prompt_batch.prefill_step_size == 512
    assert scheduler._adaptive_prefill_protected_chunks == 1
    assert scheduler._adaptive_prefill_reduced_chunks == 1


def test_disabled_policy_is_exact_noop():
    scheduler = _scheduler(active=99_000)
    scheduler._last_adaptive_prefill_size = 256
    scheduler.batch_generator.prefill_step_size = 256
    scheduler.batch_generator._prompt_batch.prefill_step_size = 256
    scheduler.config.adaptive_prefill = False
    assert scheduler._select_adaptive_prefill_size() == 2048
    assert scheduler._apply_adaptive_prefill_size() == 2048
    assert scheduler.batch_generator.prefill_step_size == 2048
    assert scheduler.batch_generator._prompt_batch.prefill_step_size == 2048
    assert scheduler._adaptive_prefill_protected_chunks == 0


def test_zero_minimum_threshold_restores_on_idle():
    scheduler = _scheduler(active=82_000)
    scheduler.config.adaptive_prefill_min_tokens = 0
    assert scheduler._apply_adaptive_prefill_size() == 512
    scheduler.batch_generator._currently_processing = []
    scheduler.batch_generator._prompt_batch.tokens = []
    assert scheduler._apply_adaptive_prefill_size() == 2048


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
    scheduler = _timed(_scheduler(prompt_tokens=117_049), cost=0.0029, context=117_049)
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
