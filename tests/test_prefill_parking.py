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


@pytest.fixture(scope="module")
def mtp_model():
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

    from rapid_mlx.spec_decode.mtp.qwen3_5_inject import inject_mtp_support

    mx.random.seed(0)
    args = TextModelArgs(
        model_type="qwen3_5",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=64,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
        attention_bias=False,
        head_dim=16,
        full_attention_interval=2,
        num_experts=0,
        num_experts_per_tok=0,
        decoder_sparse_step=0,
        shared_expert_intermediate_size=0,
        moe_intermediate_size=0,
        norm_topk_prob=True,
    )
    object.__setattr__(args, "mtp_num_hidden_layers", 1)
    model = TextModel(args)
    assert inject_mtp_support(model, allow_random_init=True)
    return model


LANES = {
    "mtp": {"spec_decode": "mtp", "mtp_model_type": "qwen3_5"},
    "suffix": {"spec_decode": "suffix"},
    "quantized": {"kv_cache_quantization": True},
}


@pytest.mark.parametrize("lane", LANES)
def test_every_lane_lets_a_short_prompt_pass_a_long_read(lane, model, request):
    """A session writes, a long prompt is read, a question arrives (#6309)."""
    if lane == "mtp":
        model = request.getfixturevalue("mtp_model")
    prompts = {
        "writer": (_tokens(30, 2), 60),
        "long": (_tokens(STEP * 20), 12),
        "short": (_tokens(20, 1), 24),
    }
    scheduler = _scheduler(model, **LANES[lane])
    _add(scheduler, "writer", prompts["writer"][0], out=prompts["writer"][1])
    seen = {}

    def step(times):
        for _ in range(times):
            for item in scheduler.step().outputs:
                seen.setdefault(item.request_id, []).extend(item.new_token_ids)

    step(5)
    _add(scheduler, "long", prompts["long"][0], out=prompts["long"][1])
    step(4)
    if lane == "mtp":
        assert scheduler.spec_decode_runtime_method == "mtp"
        assert scheduler.batch_generator._mtp_vendored_stats["vendored_steps"] > 0
    _add(scheduler, "short", prompts["short"][0], out=prompts["short"][1])
    step(4)
    assert "short" in seen and "long" not in seen
    _, rest = _run(scheduler)
    for name, tokens in rest.items():
        seen.setdefault(name, []).extend(tokens)

    # Nobody's answer depends on who else was there.
    for name, (prompt, out) in prompts.items():
        alone = _scheduler(model, **LANES[lane])
        _add(alone, name, prompt, out=out)
        assert _run(alone)[1][name] == seen[name], name


@pytest.mark.parametrize("lane", LANES)
def test_every_lane_frees_a_paused_read_on_abort(lane, model, request):
    if lane == "mtp":
        model = request.getfixturevalue("mtp_model")
    scheduler = _scheduler(model, **LANES[lane])
    _add(scheduler, "long", _tokens(STEP * 20))
    for _ in range(3):
        scheduler.step()
    _add(scheduler, "short", _tokens(20, 1), out=20)
    scheduler.step()
    assert parked_rows(scheduler.batch_generator)
    # Speculative decoding keeps a reference to this batch, so dropping it from
    # the list is not enough to give its memory back.
    ((paused, _),) = scheduler.batch_generator._parked_prefills
    assert paused.prompt_cache
    scheduler.abort_request("long")
    order, _ = _run(scheduler)
    assert order == ["short"]
    assert not parked_rows(scheduler.batch_generator)
    assert not paused.prompt_cache


def test_mtp_stays_off_while_a_read_is_paused(mtp_model):
    """The verifier takes the batch for itself, which would lock a paused
    prompt out; it starts once that prompt is done."""
    scheduler = _scheduler(mtp_model, **LANES["mtp"])
    _add(scheduler, "long", _tokens(STEP * 6), out=30)
    scheduler.step()
    _add(scheduler, "short", _tokens(20, 1), out=20)
    scheduler.step()
    bg = scheduler.batch_generator
    while parked_rows(bg):
        assert bg._mtp_vendored_admission_owner is None
        assert not bg._mtp_vendored_stats["vendored_steps"]
        scheduler.step()
    assert _run(scheduler)[0][-1] == "long"
    assert bg._mtp_vendored_stats["vendored_steps"] > 0


def test_long_reads_run_one_after_the_other_shortest_first(model):
    scheduler = _scheduler(model)
    for name, chunks in (("c", 24), ("b", 8), ("a", 2)):
        _add(scheduler, name, _tokens(STEP * chunks, chunks))
    scheduler.step()
    waiting = {r["request_id"]: r for r in scheduler.get_running_requests_info()}
    assert waiting["b"]["wait_reason"] == "reading"
    assert _run(scheduler)[0] == ["a", "b", "c"]


def test_similar_reads_keep_arrival_order(model):
    scheduler = _scheduler(model)
    for name, chunks in (("first", 9), ("second", 9), ("third", 8)):
        _add(scheduler, name, _tokens(STEP * chunks, chunks))
        scheduler.step()  # the clock moves while the one before is read
        scheduler.step()
    assert _run(scheduler)[0] == ["first", "second", "third"]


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


def test_prompts_that_keep_coming_cannot_starve_a_long_one(model):
    scheduler = _scheduler(model)
    _add(scheduler, "long", _tokens(STEP * 10))
    scheduler.step()
    done = []
    for i in range(60):
        if len(scheduler.waiting) < 2:
            _add(scheduler, f"s{i}", _tokens(STEP * 4, i + 1), out=2)
        for item in scheduler.step().outputs:
            if item.request_id not in done:
                done.append(item.request_id)
    # At most three others are read beside it, and in the time side-by-side
    # reading takes for its ten chunks each of those gets three prompts read.
    assert 0 < done.index("long") <= 9


def test_one_token_prompts_cannot_starve_a_long_one(model):
    scheduler = _scheduler(model)
    _add(scheduler, "long", _tokens(STEP * 2), out=2)
    scheduler.step()
    for i in range(STEP):
        _add(scheduler, f"s{i}", [i % 60 + 1], out=1)
        for item in scheduler.step().outputs:
            if item.request_id == "long":
                return
    raise AssertionError("the long prompt never finished")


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


def _tight(scheduler, room):
    """Fake memory: ``room`` free units, one unit of workspace per token."""
    evicted = []
    scheduler._resolve_metal_cap_bytes = lambda: 10_000
    scheduler._current_metal_active_bytes = lambda: 10_000 - room[0]
    scheduler._next_chunk_workspace = lambda request, done, step: step
    scheduler._prefill_unmaterialized_bytes = lambda request, done: 0
    scheduler._resolve_kv_bytes_per_token = lambda: 0
    scheduler._reclaim_prefix_cache_for_prefill = lambda request, cohort_need=None: (
        evicted.append(cohort_need) or 0
    )
    return evicted


def test_chunk_shrinks_before_a_kept_conversation_is_dropped(model):
    scheduler = _scheduler(model)
    scheduler.config.prefill_step_size = 2048
    scheduler.config.adaptive_prefill = True
    request = SimpleNamespace()
    room = [4096]
    evicted = _tight(scheduler, room)
    assert scheduler._solo_prefill_step(request, 0, 0)[0] == 2048
    room[0] = 1100
    assert scheduler._solo_prefill_step(request, 0, 0) == (1024, 1024)
    room[0] = 600
    assert scheduler._solo_prefill_step(request, 0, 50) == (512, 562)
    assert evicted == []
    room[0] = 300
    assert scheduler._solo_prefill_step(request, 0, 0)[0] == 256
    assert evicted == [512]
    # A fixed chunk is priced and read as configured.
    scheduler.config.adaptive_prefill = False
    assert scheduler._solo_prefill_step(request, 0, 0) == (2048, 2048)
    assert evicted == [512, 2048]


def test_read_waits_for_running_answers_when_no_chunk_fits(model):
    scheduler = _scheduler(model)
    _add(scheduler, "writer", _tokens(10), out=12)
    scheduler.step()
    reader = _add(scheduler, "reader", _tokens(STEP * 6, 1))
    scheduler.step()
    scheduler.step()
    _tight(scheduler, [STEP - 1])
    before = dict((r.request_id, n) for r, n in scheduler._prefill_memory_rows())
    scheduler.step()
    scheduler.step()
    assert scheduler._prefill_held_for_memory
    info = {r["request_id"]: r for r in scheduler.get_running_requests_info()}
    assert info["reader"]["wait_reason"] == "memory"
    assert (
        dict((r.request_id, n) for r, n in scheduler._prefill_memory_rows()) == before
    )
    # The last writer gone, the read continues: nothing else will free memory.
    assert _run(scheduler)[0][-1] == "reader"
    assert reader.num_output_tokens == 6
    assert not scheduler._prefill_held_for_memory


def test_next_chunk_is_priced_at_its_own_context(model):
    scheduler = _scheduler(model)
    request = Request("r", _tokens(STEP * 10), SamplingParams(max_tokens=1))
    request.prompt_token_ids = _tokens(STEP * 10)
    price = scheduler._next_chunk_workspace
    scheduler._prefill_workspace_prior = lambda: 1.0
    assert price(request, 0, STEP) == STEP * STEP
    assert price(request, STEP, STEP) == STEP * STEP * 2
    scheduler._prefill_workspace_prior = lambda: 0.0
    scheduler._prefill_workspace_per_chunk = 1000.0
    scheduler._prefill_workspace_max_context = STEP * 10
    cold = price(request, 0, STEP)
    request._prefill_memory_shapes = [(STEP, STEP * 10, 8000)]
    assert cold == 80_000 and price(request, 0, STEP) == 10_000
    scheduler._prefill_attention_beta = None
    scheduler._prefill_workspace_high_water = 20.0
    assert price(request, 0, STEP) == 20 * STEP * STEP
