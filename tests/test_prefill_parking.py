# SPDX-License-Identifier: Apache-2.0
"""A long prompt that is being read steps aside for a short or interactive one."""

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_lm")
pytestmark = pytest.mark.requires_mlx

import mlx.core as mx
from mlx_lm.models.llama import Model, ModelArgs

from rapid_mlx.prefill_parking import (
    park_prefill,
    parked_rows,
    resume_prefill,
    split_unread_segment,
)
from rapid_mlx.request import Request, SamplingParams
from rapid_mlx.scheduler import Scheduler, SchedulerConfig

STEP = 64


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


def _tokenizer():
    return SimpleNamespace(
        encode=lambda text, **_: [1],
        decode=lambda ids, **_: "x" * len(ids),
        eos_token_id=None,
        eos_token_ids=set(),
        all_special_ids=[],
        get_vocab=lambda: {},
        name_or_path="tiny",
    )


def _scheduler(model, **config):
    return Scheduler(
        model,
        _tokenizer(),
        SchedulerConfig(
            prefill_step_size=STEP,
            adaptive_prefill=False,
            decode_stall_target_ms=0,
            shared_prefix_wait_tokens=config.pop("shared_prefix_wait_tokens", 0),
            **config,
        ),
    )


def _tokens(n, seed=0):
    return [(i * 7 + seed * 13 + i // 50) % 60 + 1 for i in range(n)]


def _add(scheduler, name, tokens, priority="interactive", out=6):
    request = Request(
        name,
        list(tokens),
        SamplingParams(max_tokens=out, temperature=0.0, ignore_eos=True),
        serve_priority=priority,
    )
    scheduler.add_request(request)
    return request


def _run(scheduler, limit=600):
    order, tokens = [], {}
    for _ in range(limit):
        for item in scheduler.step().outputs:
            if item.new_token_ids and item.request_id not in tokens:
                order.append(item.request_id)
            tokens.setdefault(item.request_id, []).extend(item.new_token_ids)
        if not scheduler.has_requests():
            return order, tokens
    raise AssertionError("requests did not finish")


def test_short_request_does_not_wait_for_a_long_read(model):
    scheduler = _scheduler(model)
    long = _add(scheduler, "long", _tokens(STEP * 20))
    for _ in range(3):
        scheduler.step()
    _add(scheduler, "short", _tokens(20, 1), out=40)
    scheduler.step()
    info = {r["request_id"]: r for r in scheduler.get_running_requests_info()}
    assert info["long"]["phase"] == "paused"
    assert info["long"]["wait_reason"] == "reading"
    assert 0 < info["long"]["prompt_progress"] < 0.5
    order, tokens = _run(scheduler)
    assert order == ["short", "long"]
    assert not long._read_paused

    # Setting the read aside changes no token of either answer.
    for name, prompt in (("long", _tokens(STEP * 20)), ("short", _tokens(20, 1))):
        alone = _scheduler(model)
        _add(alone, name, prompt, out=len(tokens[name]))
        assert _run(alone)[1][name] == tokens[name]


def test_long_reads_run_one_after_the_other_shortest_first(model):
    scheduler = _scheduler(model)
    for name, chunks in (("c", 12), ("b", 8), ("a", 4)):
        _add(scheduler, name, _tokens(STEP * chunks, chunks))
    scheduler.step()
    waiting = {r["request_id"]: r for r in scheduler.get_running_requests_info()}
    assert waiting["b"]["wait_reason"] == "reading"
    assert _run(scheduler)[0] == ["a", "b", "c"]


def test_interactive_read_goes_before_a_shorter_background_one(model):
    scheduler = _scheduler(model)
    _add(scheduler, "bg", _tokens(STEP * 6), priority="background")
    scheduler.step()
    _add(scheduler, "bg2", _tokens(STEP * 2, 3), priority="background")
    _add(scheduler, "fg", _tokens(STEP * 5, 1))
    assert _run(scheduler)[0][0] == "fg"


def test_background_never_passes_an_interactive_read(model):
    scheduler = _scheduler(model)
    _add(scheduler, "fg", _tokens(STEP * 10))
    scheduler.step()
    _add(scheduler, "bg", _tokens(10, 1), priority="background")
    assert _run(scheduler)[0] == ["fg", "bg"]


def test_a_read_is_passed_only_so_often(model):
    scheduler = _scheduler(model)
    _add(scheduler, "long", _tokens(STEP * 6))
    scheduler.step()
    done = []
    for i in range(12):
        _add(scheduler, f"s{i}", _tokens(STEP * 3, i + 1), out=2)
    done = _run(scheduler)[0]
    # Three-chunk prompts may take the long prompt's own six chunks.
    assert done.index("long") == 2


def test_short_prompts_keep_arrival_order_and_read_together(model):
    scheduler = _scheduler(model)
    for i, size in enumerate((50, 10, 30)):
        _add(scheduler, f"r{i}", _tokens(size, i))
    scheduler.step()
    assert (
        len(scheduler._prefill_memory_rows())
        + len(scheduler.batch_generator._generation_batch)
        == 3
    )
    assert _run(scheduler)[0] == ["r0", "r1", "r2"]


def test_aborting_a_paused_read_frees_it(model):
    scheduler = _scheduler(model)
    _add(scheduler, "long", _tokens(STEP * 20))
    scheduler.step()
    _add(scheduler, "short", _tokens(20, 1), out=20)
    scheduler.step()
    bg = scheduler.batch_generator
    assert len(parked_rows(bg)) == 1
    scheduler.abort_request("long")
    order, _ = _run(scheduler)
    assert order == ["short"]
    assert parked_rows(bg) == []


def test_no_room_keeps_the_running_read(model):
    scheduler = _scheduler(model)
    _add(scheduler, "long", _tokens(STEP * 6))
    scheduler.step()
    _add(scheduler, "short", _tokens(20, 1))
    scheduler._resolve_metal_cap_bytes = lambda: 1
    scheduler.step()
    info = {r["request_id"]: r for r in scheduler.get_running_requests_info()}
    assert info["long"]["phase"] == "prefill"
    assert info["short"]["wait_reason"] == "memory"


def test_shared_opening_is_read_once(model):
    scheduler = _scheduler(
        model, shared_prefix_wait_tokens=STEP, enable_prefix_cache=True
    )
    opening = _tokens(STEP * 8)
    lead = _add(scheduler, "a", opening + _tokens(STEP * 6, 1))
    scheduler.step()
    others = [
        _add(scheduler, name, opening + _tokens(30, seed))
        for name, seed in (("b", 2), ("c", 3))
    ]
    scheduler.step()
    waiting = {r["request_id"]: r for r in scheduler.get_running_requests_info()}
    assert waiting["b"]["wait_reason"] == "shared_prompt"
    order, _ = _run(scheduler)
    # They resume where the opening ends, before the first one is done.
    assert order == ["b", "c", "a"]
    assert lead.cached_tokens == 0
    assert all(r.cached_tokens >= STEP * 8 - 32 for r in others)


def test_batch_level_parking_and_split(model):
    scheduler = _scheduler(model)
    request = _add(scheduler, "long", _tokens(STEP * 4))
    scheduler.step()
    bg, uid = scheduler.batch_generator, request.batch_uid
    assert not split_unread_segment(bg, uid, STEP)  # already read
    assert split_unread_segment(bg, uid, STEP * 2 + 5)
    assert split_unread_segment(bg, uid, STEP * 2 + 5)  # already a boundary
    assert not split_unread_segment(bg, uid + 9, STEP * 2)
    assert not split_unread_segment(bg, uid, STEP * 9)
    park_prefill(bg)
    assert parked_rows(bg) == [(uid, STEP)]
    bg.remove([uid + 9])
    resume_prefill(bg, uid + 9)
    assert parked_rows(bg) == [(uid, STEP)]
    resume_prefill(bg, uid)
    assert parked_rows(bg) == [] and bg._prompt_batch.uids == [uid]
