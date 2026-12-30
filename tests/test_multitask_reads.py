# SPDX-License-Identifier: Apache-2.0
"""Which prompt is read next, checked on a fake generator with no tensors."""

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx")

from rapid_mlx import prefill_parking, top
from rapid_mlx.request import Request, SamplingParams
from tests.test_metal_cap_enforcement import _make_scheduler

STEP = 100


class Batch:
    model = fallback_sampler = None
    prefill_step_size = STEP

    def __init__(self, uids=()):
        self.uids = list(uids)

    @classmethod
    def empty(cls, model, sampler, *, prefill_step_size):
        return cls()

    def filter(self, keep):
        self.uids = [self.uids[i] for i in keep]


class Generator:
    def __init__(self):
        self._prompt_batch = Batch()
        self._currently_processing = []
        self._unprocessed_sequences = []
        self._generation_batch = []
        self.removed = []

    def remove(self, uids):
        self.removed += uids

    def read(self, uid, tokens, done=0):
        self._prompt_batch.uids.append(uid)
        self._currently_processing.append([[[0] * tokens], done, tokens])


@pytest.fixture
def bg():
    generator = Generator()
    prefill_parking.install_prefill_parking(generator)
    return generator


@pytest.fixture
def sched(bg):
    s = _make_scheduler()
    s.config.prefill_step_size = STEP
    s.batch_generator = bg
    s._resolve_metal_cap_bytes = lambda: 0
    s._fetch_memory_aware_prefix = lambda request: None
    s._prefill_tile_rows = lambda: 1
    return s


def req(s, name, tokens, uid=None, priority="interactive", prompt=None):
    """A request that joins now, on the scheduler's fair reading clock."""
    r = Request(
        name,
        prompt or [1] * tokens,
        SamplingParams(max_tokens=4),
        serve_priority=priority,
    )
    r.prompt_token_ids = list(r.prompt)
    r.num_prompt_tokens = len(r.prompt)
    r.batch_uid = uid
    r._read_start = s._fair_share.clock
    s._set_read_due(r)
    if uid is None:
        s.waiting.append(r)
    else:
        s.running[name] = r
        s.uid_to_request_id[uid] = name
    return r


def test_parking_keeps_rows_until_resumed_or_removed(bg):
    bg.read(1, 500, 100)
    bg.read(2, 400, 100)
    prefill_parking.park_prefill(bg)
    assert prefill_parking.parked_rows(bg) == [(1, 100), (2, 100)]
    assert bg._prompt_batch.uids == [] and bg._currently_processing == []
    bg.remove([1, 9])
    assert prefill_parking.parked_rows(bg) == [(2, 100)] and bg.removed == [9]
    bg.read(3, 50)
    prefill_parking.park_prefill(bg)
    bg.remove([3])
    prefill_parking.resume_prefill(bg, 77)
    assert bg._prompt_batch.uids == []
    prefill_parking.resume_prefill(bg, 2)
    assert bg._prompt_batch.uids == [2] and bg._parked_prefills == []
    assert prefill_parking.can_park_prefills(bg)
    assert not prefill_parking.can_park_prefills(object())


def test_split_unread_segment(bg):
    split = prefill_parking.split_unread_segment
    bg.read(1, 500, 100)
    assert split(bg, 1, 250)
    assert [len(x) for x in bg._currently_processing[0][0]] == [150, 350]
    assert split(bg, 1, 250)  # already ends there
    assert split(bg, 1, 400)  # in a later segment
    assert [len(x) for x in bg._currently_processing[0][0]] == [150, 150, 200]
    assert not split(bg, 1, 100)  # already read
    assert not split(bg, 1, 9999)  # past the end
    assert not split(bg, 8, 10)  # unknown
    bg._unprocessed_sequences.append((5, [[0] * 60]))
    assert split(bg, 5, 20)


def test_admission_pauses_orders_and_counts(sched, bg):
    long = req(sched, "long", 1000, uid=1)
    bg.read(1, 1000, 200)
    req(sched, "early", 5000)
    same = req(sched, "same", 1000)
    assert not sched._prefill_cohort_fits(same)
    assert same._wait_reason == "reading"
    short = req(sched, "short", 300)
    assert sched._prefill_cohort_fits(short)
    assert long._read_paused
    # Two long prompts are not read together; short ones are.
    sched.running["short"], short.batch_uid = short, 2
    bg.read(2, 300)
    assert not sched._prefill_cohort_fits(req(sched, "other", 250))
    bg._prompt_batch, bg._currently_processing = Batch(), []
    sched._resume_parked_prefill()
    assert bg._prompt_batch.uids == [1] and not long._read_paused
    # Fair reading would have finished it by now: not passed again.
    sched._fair_share.clock = 990
    assert not sched._prefill_cohort_fits(req(sched, "late", 20))


def test_short_prompts_cannot_hold_a_paused_one_back(sched, bg):
    req(sched, "paused", STEP * 5, uid=1)
    bg.read(1, STEP * 5, done=STEP)
    first = req(sched, "first", 50)
    assert sched._prefill_cohort_fits(first)
    sched.waiting.remove(first)
    first.batch_uid = 2
    sched.running["first"] = first
    sched.uid_to_request_id[2] = "first"
    bg.read(2, 50)
    # A queue of short ones never empties, but the clock moves on.
    assert sched._prefill_cohort_fits(req(sched, "second", 50))
    sched._fair_share.clock = STEP * 5
    late = req(sched, "late", 50)
    assert not sched._prefill_cohort_fits(late)
    assert late._wait_reason == "reading"


def test_prompts_read_together_are_not_paused(sched, bg):
    for uid in (1, 2):
        req(sched, f"r{uid}", 90, uid=uid)
        bg.read(uid, 90, done=20)
    late = req(sched, "late", 30)
    assert not sched._prefill_cohort_fits(late)
    assert late._wait_reason == "reading" and not bg._parked_prefills


def test_memory_can_refuse_either_way(sched, bg):
    sched._prefill_cohort_memory_fits = lambda request, set_aside=(): False
    assert not sched._prefill_cohort_fits(req(sched, "alone", 300))
    req(sched, "long", 1000, uid=1)
    bg.read(1, 1000, 200)
    assert not sched._prefill_cohort_fits(req(sched, "short", 20))
    assert bg._prompt_batch.uids == [1]
    sched.batch_generator = object()
    assert not sched._prefill_cohort_fits(req(sched, "plain", 20))


def test_read_order(sched):
    long, short = req(sched, "a", 900), req(sched, "b", 20)
    back = req(sched, "c", 200, priority="background")
    assert sorted([back, long, short], key=sched._read_order) == [short, long, back]
    assert not sched._may_read_before(back, [(long, 0)])
    assert sched._may_read_before(
        long, [(req(sched, "d", 5000, priority="background"), 0)]
    )
    # A later prompt of similar length waits its turn, a short one does not.
    sched._fair_share.clock = 200
    similar = req(sched, "e", 800)
    assert sorted([similar, long], key=sched._read_order) == [long, similar]
    assert not sched._may_read_before(similar, [(long, 0)])
    assert sched._may_read_before(req(sched, "f", 400), [(long, 0)])


def test_place_in_line_only_improves(sched):
    r = req(sched, "r", 1000)
    r.cached_tokens = 900
    sched._set_read_due(r)
    assert r._read_due == 100
    r.cached_tokens = 0  # lost with a failed batch: the place is kept
    sched._set_read_due(r)
    assert r._read_due == 100


def test_shared_opening_is_read_once(sched, bg):
    sched.config.shared_prefix_wait_tokens = 200
    opening = [2] * 600
    leader = req(sched, "leader", 0, uid=1, prompt=opening + [3] * 900)
    bg.read(1, 1500, 100)
    assert sched._share_prompt_state_at(leader, 600)
    assert leader.shared_prefix_snapshot_at == 600
    assert sched._share_prompt_state_at(leader, 700)
    assert not sched._share_prompt_state_at(req(sched, "x", 10, uid=9), 5)
    sched.batch_generator = None
    assert not sched._share_prompt_state_at(leader, 600)
    sched.batch_generator = bg

    follower = req(sched, "follower", 700)
    follower.prefix_wait_leader = "leader"
    follower.prefix_wait_snapshot = True
    sched.waiting = type(sched.waiting)([follower])
    sched._prefill_leader_for = lambda request: None
    assert sched._pop_waiting_for_admission() is None
    leader.shared_prefix_snapshot_at = 0
    assert sched._pop_waiting_for_admission() is follower
    assert follower.prefix_wait_done
    follower.prefix_wait_leader, follower.prefix_wait_done = None, False
    leader.shared_prefix_snapshot_at = 600
    sched.waiting = type(sched.waiting)([follower])
    sched._prefill_leader_for = lambda request: leader
    assert sched._pop_waiting_for_admission() is None
    assert follower.prefix_wait_snapshot


def _tight(s, room):
    evicted = []
    s._resolve_metal_cap_bytes = lambda: 10_000
    s._current_metal_active_bytes = lambda: 10_000 - room[0]
    s._next_chunk_workspace = lambda request, done, step: step
    s._prefill_unmaterialized_bytes = lambda request, done: 0
    s._resolve_kv_bytes_per_token = lambda: 0
    s._reclaim_prefix_cache_for_prefill = lambda request, cohort_need=None: (
        evicted.append(cohort_need) or 0
    )
    return evicted


def test_chunk_shrinks_before_a_kept_conversation_is_dropped(sched, bg):
    sched.config.prefill_step_size = 2048
    room = [4096]
    evicted = _tight(sched, room)
    r = req(sched, "r", 5000)
    assert sched._prefill_cohort_fits(r)
    assert sched._solo_prefill_step(r, 0, 0)[0] == 2048
    room[0] = 600
    assert sched._solo_prefill_step(r, 0, 50) == (512, 562)
    assert evicted == []
    room[0] = 300
    assert sched._solo_prefill_step(r, 0, 0)[0] == 256
    assert evicted == [512]
    # A fixed chunk is priced and read as configured.
    sched.config.adaptive_prefill = False
    assert sched._solo_prefill_step(r, 0, 0) == (2048, 2048)
    room[0] = 100
    req(sched, "writer", 10, uid=1)
    assert not sched._prefill_cohort_fits(r)
    assert r._wait_reason == "memory"


def test_admission_leaves_room_for_the_last_chunk(sched, bg):
    room = [0]
    evicted = _tight(sched, room)
    sched._next_chunk_workspace = lambda r, done, step: done + step
    parked = req(sched, "long", 5000, uid=1)
    bg.read(1, 5000, 100)
    r = req(sched, "r", 1000)
    # The paused prompt's last chunk is the largest one still to run.
    room[0] = 4999
    assert not sched._prefill_cohort_memory_fits(r, [(parked, 100)])
    assert evicted == [5000]
    room[0] = 5000
    assert sched._prefill_cohort_memory_fits(r, [(parked, 100)])
    # A short question never leaves another read running beside a paused one.
    room[0] = 100
    assert sched._prefill_cohort_memory_fits(req(sched, "short", 50), [(parked, 100)])


def test_short_questions_are_priced_at_the_length_of_the_row_beside_them(sched, bg):
    sched._resolve_kv_bytes_per_token = lambda: 1
    padding = sched._shared_block_padding_bytes
    short = req(sched, "short", 20)
    assert padding(short) == 0
    long = req(sched, "long", 5000, uid=1)
    long.cached_tokens = 4999
    assert padding(short) == 4980
    # Same length, same block: nothing extra.
    assert padding(req(sched, "alike", 5000)) == 0
    # Rows already decoding together have their padding in active memory.
    joined = req(sched, "joined", 100, uid=2)
    assert padding(short) == 4980 + 4900
    bg._generation_batch = Batch([1, 2])
    assert padding(short) == 4980
    assert padding() == 0
    # A longer prompt joining stretches every row that is there.
    assert padding(req(sched, "longer", 6000)) == 2 * 1000
    joined.output_token_ids = [0] * 50
    assert padding(short) == 4980


def test_a_cached_long_conversation_limits_how_many_short_ones_join(sched, bg):
    room = [12_000]
    evicted = _tight(sched, room)
    sched._resolve_kv_bytes_per_token = lambda: 1
    req(sched, "long", 5000, uid=1).cached_tokens = 4999
    bg._generation_batch = Batch([1])
    admitted = 0
    while sched._prefill_cohort_memory_fits(r := req(sched, f"s{admitted}", 20)):
        admitted += 1
        sched.running[r.request_id] = r
        r.batch_uid = 10 + admitted
    assert admitted == 2
    assert r._wait_reason == "memory"
    assert evicted
    # Without the long row the same questions all fit.
    del sched.running["long"]
    assert sched._prefill_cohort_memory_fits(r)


def test_dispatch_sizes_the_next_chunk_and_holds_what_cannot_fit(sched, bg):
    assert sched._dispatch_prefill_step() == 0  # no cap
    room = [5000]
    _tight(sched, room)
    assert sched._dispatch_prefill_step() == 0  # nothing to read
    reader = req(sched, "reader", 1000, uid=1)
    bg.read(1, 1000, 100)
    assert sched._dispatch_prefill_step() == STEP
    bg._generation_batch = [object()]
    sched._fair_share.owed_s = 0.1
    assert sched._dispatch_prefill_step() == 0
    sched._fair_share.owed_s = 0.0
    room[0] = 50
    sched._dispatch_prefill_step()
    assert sched._prefill_held_for_memory
    info = {r["request_id"]: r for r in sched.get_running_requests_info()}
    assert info["reader"]["wait_reason"] == "memory"
    bg._generation_batch = []
    sched._dispatch_prefill_step()
    assert not sched._prefill_held_for_memory

    sched._apply_adaptive_prefill_size()
    sched.config.adaptive_prefill = False
    sched._apply_adaptive_prefill_size()
    sched._record_prompt_progress(
        [SimpleNamespace(uid=1, progress=(250, 1000)), SimpleNamespace(uid=8)]
    )
    assert reader._prompt_tokens_read == 250


def test_next_chunk_is_priced_at_its_own_context(sched):
    r = req(sched, "r", 1000)
    price = sched._next_chunk_workspace
    sched._prefill_attention_beta = 0
    sched._prefill_workspace_prior = lambda: 1.0
    assert price(r, 0, STEP) == 100 * 100
    assert price(r, 100, STEP) == 100 * 200
    sched._prefill_workspace_prior = lambda: 0.0
    sched._prefill_workspace_per_chunk = 1000.0
    sched._prefill_workspace_max_context = 1000
    assert price(r, 0, STEP) == 125_000
    r._prefill_memory_shapes = [(100, 1000, 8000)]
    assert price(r, 0, STEP) == 10_000
    sched._prefill_attention_beta = None
    sched._prefill_workspace_high_water = 20.0
    assert price(r, 0, STEP) == 200_000


def test_top_shows_why_a_request_waits():
    def line(**request):
        snapshot = {
            "status": {"status": "generating", "requests": [request]},
            "metrics": {},
            "residency": {},
            "error": None,
            "residency_error": None,
            "metrics_error": None,
        }
        return top.render(snapshot, None, 8000)

    assert "paused 40%" in line(phase="paused", prompt_progress=0.4)
    assert "queued (waiting for memory)" in line(phase="queued", wait_reason="memory")
    assert "unknown" in line(phase="new")


def test_a_follower_waits_only_as_long_as_the_shared_part(sched, bg):
    sched.config.shared_prefix_wait_tokens = 200
    sched.memory_aware_cache = object()
    leader = req(sched, "leader", 0, uid=1, prompt=[2] * 600 + [3] * 5000)
    bg.read(1, 5600)
    follower = req(sched, "follower", 0, prompt=[2] * 600 + [4] * 50)
    assert sched._prefill_leader_for(follower) is leader
    assert leader.shared_prefix_snapshot_at == 600
    assert sched._prefill_leader_for(req(sched, "none", 0, prompt=[5] * 900)) is None
    # Without a snapshot the whole read has to be worth the wait.
    sched._share_prompt_state_at = lambda leader, shared: False
    assert sched._prefill_leader_for(follower) is None
    same = req(sched, "same", 0, prompt=[2] * 600 + [3] * 5000 + [4])
    assert sched._prefill_leader_for(same) is leader


def test_the_plain_lane_can_park(sched, monkeypatch):
    from rapid_mlx import scheduler as module

    made = Generator()
    monkeypatch.setattr(module, "BatchGenerator", lambda **_: made)
    sched.batch_generator = None
    sched._create_batch_generator(SamplingParams(max_tokens=4))
    assert prefill_parking.can_park_prefills(made)


def test_no_reclaim_before_admission_prices_the_prompt(sched):
    sched._resolve_metal_cap_bytes = lambda: 36_000
    sched.memory_aware_cache = SimpleNamespace(_entries={"k": 1}, _disk_tier=None)
    assert sched._reclaim_prefix_cache_for_prefill(None) == 0


def test_status_tells_reading_paused_and_waiting_apart(sched, bg):
    paused = req(sched, "paused", 40 * STEP, uid=1)
    req(sched, "reading", STEP, uid=2)
    req(sched, "waiting", STEP)
    paused._read_paused = True

    info = {r["request_id"]: r for r in sched.get_running_requests_info()}

    assert info["paused"]["phase"] == "paused"
    assert info["reading"]["phase"] == "prefill"
    assert info["waiting"]["wait_reason"] == "reading"


def test_memory_is_checked_once_after_a_conversation_is_kept(sched, monkeypatch):
    calls = []
    monkeypatch.setattr(
        sched, "evict_prefix_cache_under_pressure", lambda: calls.append(1)
    )
    sched._relieve_pressure_after_store()
    assert not calls
    sched._cleanup_finished({"gone"})
    sched._relieve_pressure_after_store()
    sched._relieve_pressure_after_store()
    assert calls == [1]

    def fail():
        raise RuntimeError("no memory info")

    monkeypatch.setattr(sched, "evict_prefix_cache_under_pressure", fail)
    sched._cleanup_finished({"gone"})
    sched._relieve_pressure_after_store()
