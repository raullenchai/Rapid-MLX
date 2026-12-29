"""The sharing rules, simulated over fast and slow Macs, models and arrivals.

Only the clock is simulated: every decision comes from ``FairShare``.
"""

import random
from dataclasses import dataclass, field
from itertools import product

import pytest

from rapid_mlx.fair_share import DECODE_SHARE, FairShare

TARGET_S = 0.5


@dataclass
class Session:
    arrives: float
    prompt: int
    writes: int = 400
    due: float | None = None
    done: int = 0
    tokens: list = field(default_factory=list)


def serve(sessions, *, round_s, token_s):
    """Run ``sessions``; returns [(decode?, seconds, writing, reading)]."""
    fair, now, log = FairShare(), 0.0, []
    while any(len(s.tokens) < s.writes for s in sessions):
        for s in sessions:
            if s.due is None and s.arrives <= now:
                s.due = fair.join(str(id(s)), fair.clock, s.prompt)
        here = [s for s in sessions if s.due is not None]
        reading = [s for s in here if s.done < s.prompt]
        writing = [s for s in here if s.done >= s.prompt and len(s.tokens) < s.writes]
        if not reading and not writing:
            now = min(s.arrives for s in sessions if s.due is None)
            continue
        if not reading or not writing:
            fair.settle()
        spent = 0.0
        if writing:
            # A bigger batch costs more per round, but far less than its size.
            spent = round_s * (1 + 0.3 * (len(writing) - 1))
            now += spent
            for s in writing:
                s.tokens.append(now)
            held = bool(reading) and fair.owed_s > 0
            log.append((True, spent, len(writing), len(reading)))
            if held:
                fair.wrote(spent)
            if held or not reading:
                continue
        s = min(reading, key=lambda s: s.due)
        limit = max(64, int(TARGET_S / token_s)) if writing else 2048
        chunk = min(limit, s.prompt - s.done)
        now += chunk * token_s
        s.done += chunk
        share = DECODE_SHARE if writing else 0.0
        fair.read(chunk, chunk * token_s, share, s.done >= s.prompt, spent)
        log.append((False, chunk * token_s, len(writing), len(reading)))
    return log


# From a small model on a large Mac to a large model on a small one.
SPEEDS = list(product((0.004, 0.012, 0.04, 0.1), (0.0002, 0.001, 0.004)))


@pytest.mark.parametrize(("round_s", "token_s"), SPEEDS)
@pytest.mark.parametrize("count", [2, 3, 4, 8])
@pytest.mark.parametrize("apart", [0.0, 1.5])
def test_every_session_keeps_moving_at_the_same_speed(round_s, token_s, count, apart):
    sessions = [Session(i * apart, 6000 + 150 * i) for i in range(count)]
    log = serve(sessions, round_s=round_s, token_s=token_s)

    # No writer ever waits longer than one chunk and the rounds around it.
    longest_round = round_s * (1 + 0.3 * (count - 1))
    pause = max(b - a for s in sessions for a, b in zip(s.tokens, s.tokens[1:]))
    assert pause <= max(TARGET_S, 64 * token_s) + 2 * longest_round

    # Sessions that write at the same time write the same number of tokens.
    for a, b in product(sessions, sessions):
        since, until = max(a.tokens[0], b.tokens[0]), min(a.tokens[-1], b.tokens[-1])
        written = [sum(since < t <= until for t in s.tokens) for s in (a, b)]
        assert written[0] == written[1]

    # Writers get a fifth of the time between them while any prompt is read.
    owed = sum(t * DECODE_SHARE for d, t, w, _ in log if not d and w)
    spent = sum(t for d, t, w, r in log if d and r)
    slack = 2 * longest_round * count + 4 * TARGET_S
    chunks = sum(1 for d, _, w, _ in log if not d and w)
    assert owed - slack <= spent <= owed + slack + chunks * longest_round


@pytest.mark.parametrize("writers", [1, 3, 8])
@pytest.mark.parametrize(("round_s", "token_s"), SPEEDS)
def test_a_long_prompt_is_read_almost_as_fast_as_alone(round_s, token_s, writers):
    """However many sessions write, reading beside them costs a quarter more."""
    sessions = [Session(0, 60, writes=20000) for _ in range(writers)]
    reader = Session(5, 16000, writes=1)
    serve([*sessions, reader], round_s=round_s, token_s=token_s)
    alone = reader.prompt * token_s
    one_round = round_s * (1 + 0.3 * writers)
    chunks = reader.prompt / max(64, int(TARGET_S / token_s)) + 1
    # A round is never cut short, so a slow Mac pays at least one per chunk.
    limit = alone + max(alone / 4, chunks * one_round) + 3 * one_round
    assert reader.tokens[0] - reader.arrives <= limit


def _arrivals(seed, count, spread):
    rng = random.Random(seed)
    return [
        (rng.uniform(0, spread), rng.choice((60, 900, 7000, 20000)))
        for _ in range(count)
    ]


@pytest.mark.parametrize(
    "arrivals",
    # A short prompt after one of two long ones was already read.
    [[(0, 20000), (0, 20000), (15, 100)]]
    + [
        _arrivals(seed, count, spread)
        for seed, count, spread in product(range(20), (2, 3, 4, 8), (4, 25))
    ],
)
def test_no_prompt_is_read_later_than_side_by_side(arrivals):
    """Fair queueing's bound: at worst one chunk after equal-speed reading."""
    sessions = [Session(at, prompt, writes=1) for at, prompt in arrivals]
    count, first = len(sessions), {}
    serve(sessions, round_s=0.0, token_s=0.0005)
    for i, s in enumerate(sessions):
        first[i] = s.tokens[0]

    left, now, tick = [float(s.prompt) for s in sessions], 0.0, 0.001
    side_by_side = {}
    while len(side_by_side) < count:
        active = [i for i, s in enumerate(sessions) if s.arrives <= now and left[i] > 0]
        now += tick
        for i in active:
            left[i] -= tick / 0.0005 / len(active)
            if left[i] <= 0:
                side_by_side[i] = now
    one_chunk = 2048 * 0.0005
    for i in range(count):
        assert first[i] <= side_by_side[i] + one_chunk + count * tick


def test_a_stream_of_short_prompts_cannot_hold_a_long_one_back():
    fair = FairShare()
    long = fair.join("long", fair.clock, 5000)
    passed = 0
    while fair.join("short", fair.clock, 100) < long and passed <= 3 * 5000:
        fair.read(100, 0.1, 1.0)
        passed += 100
    assert passed <= 2 * 5000


def test_a_session_that_gave_up_no_longer_slows_the_clock():
    fair = FairShare()
    fair.join("gone", 0, 5000)
    fair.join("here", 0, 5000)
    fair.read(100, 0.1, 1.0)
    fair.leave("gone")
    fair.read(100, 0.1, 1.0)
    assert fair.clock == 50 + 100


def test_the_round_before_a_chunk_is_charged_and_does_not_pile_up():
    fair = FairShare()
    fair.read(100, 0.4, 0.25, wrote_s=0.03)
    assert fair.owed_s == pytest.approx(0.07)
    fair.settle()
    for _ in range(50):  # a round that costs more than the chunk's credit
        fair.read(100, 0.4, 0.25, wrote_s=0.3)
        assert -0.5 <= fair.owed_s + 1e-9 < 0
    fair.read(100, 0.4, 0.25, wrote_s=0.01)
    assert fair.owed_s == pytest.approx(0.08)


def test_a_round_longer_than_the_one_beside_the_chunk_is_paid_back():
    fair, read, wrote = FairShare(), 0.0, 0.0
    for _ in range(200):
        fair.read(100, 0.4, 0.25, wrote_s=0.01)
        read, wrote = read + 0.4, wrote + 0.01
        while fair.owed_s > 0:
            fair.wrote(0.2)
            wrote += 0.2
    assert wrote / (read + wrote) == pytest.approx(0.2, abs=0.01)


def test_balance_is_carried_and_can_be_dropped():
    fair = FairShare()
    fair.read(100, 0.1, 1.0)
    fair.wrote(0.13)
    assert fair.owed_s == pytest.approx(-0.03)
    fair.wrote(1.0)  # held for another reason: not charged
    fair.read(100, 0.1, 1.0, wrote_s=0.05)
    assert fair.owed_s == pytest.approx(0.02)
    fair.settle()
    assert fair.owed_s == 0
