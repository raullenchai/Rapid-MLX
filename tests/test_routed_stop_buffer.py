# SPDX-License-Identifier: Apache-2.0
"""Stop buffering through the production routed chat stream, without weights."""

from types import SimpleNamespace

import pytest

from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.engine.routed_stop_buffer import RoutedStopBuffer
from rapid_mlx.output_router import Channel, RouterEvent
from rapid_mlx.reasoning.think_stop import ReasoningStopScope


@pytest.fixture
def stream():
    from rapid_mlx.engine.batched import BatchedEngine

    async def run(
        events,
        *,
        stops=("Question:",),
        interval=1,
        finish="stop",
        final_event=None,
        empty_terminal=False,
        scope=None,
        harmony=False,
        scheduler_text=None,
        fail_at=None,
        matched_stop=None,
    ):
        class Router:
            map = SimpleNamespace(format_tag="harmony" if harmony else "gemma4")

            def feed(self, token_id):
                if token_id == fail_at:
                    raise ValueError("broken router")
                return events[token_id]

            def finalize(self):
                return final_event

        engine = BatchedEngine("fake-model")
        engine._loaded = True
        engine._tokenizer = SimpleNamespace(get_vocab=lambda: {})
        engine._apply_chat_template = lambda *args, **kwargs: "prompt"
        engine._compute_prefix_boundary = lambda *args, **kwargs: 0
        engine._create_output_router = Router

        async def generate(**kwargs):
            for start in range(0, len(events), interval):
                ids = list(range(start, min(start + interval, len(events))))
                terminal = ids[-1] == len(events) - 1 and not empty_terminal
                yield GenerationOutput(
                    text="",
                    new_text=(
                        scheduler_text
                        if scheduler_text is not None
                        else "".join(events[i].text for i in ids if events[i])
                    ),
                    tokens=ids,
                    finished=terminal,
                    finish_reason=finish if terminal else None,
                    completion_tokens=ids[-1] + 1,
                    cached_tokens=7,
                    timing_metrics={"decode_s": 1} if terminal else None,
                )
            if empty_terminal:
                yield GenerationOutput(
                    text="",
                    new_text="scheduler-only tail",
                    finished=True,
                    finish_reason=finish,
                    completion_tokens=len(events),
                    cached_tokens=7,
                    timing_metrics={"decode_s": 1},
                )

        engine.stream_generate = generate
        outputs = [
            o
            async for o in engine.stream_chat(
                [{"role": "user", "content": "hi"}],
                stop=list(stops),
                reasoning_stop_scope=scope,
            )
        ]
        assert sum(o.finished for o in outputs) == 1
        assert outputs[-1].finished
        assert outputs[-1].finish_reason == ("stop" if matched_stop else finish)
        if matched_stop is not None:
            assert outputs[-1].matched_stop == matched_stop
        assert outputs[-1].completion_tokens == len(events)
        assert outputs[-1].timing_metrics == {"decode_s": 1}
        assert all(o.cached_tokens == 7 for o in outputs)
        return outputs

    return run


def event(text, channel=Channel.CONTENT, tool_call=None):
    return RouterEvent(channel, 123, text, tool_call)


def visible(outputs):
    return [(o.channel, o.new_text) for o in outputs if o.new_text or o.tool_calls]


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", [1, 2, 4])
@pytest.mark.parametrize("split", range(1, len("Question:")))
@pytest.mark.parametrize("finish", ["stop", "length"])
async def test_split_stop_and_everything_after_it_are_hidden(
    stream, interval, split, finish
):
    # Place the split exactly on a scheduler flush boundary at every interval.
    events = [event("answer ")] + [None] * (interval - 1)
    events += [event("Question:"[:split])] + [None] * (interval - 1)
    events += [event("Question:"[split:] + " tail"), event("later")]
    outputs = await stream(
        events, interval=interval, finish=finish, matched_stop="Question:"
    )
    assert "".join(o.new_text for o in outputs) == "answer "


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", [1, 2, 4])
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("empty_terminal", [False, True])
async def test_unmatched_prefix_released_once(stream, interval, finish, empty_terminal):
    outputs = await stream(
        [event("answer "), event("Q"), event("ue"), event("s"), None],
        interval=interval,
        finish=finish,
        empty_terminal=empty_terminal,
    )
    assert "".join(o.new_text for o in outputs) == "answer Ques"
    assert all(o.channel == "content" for o in outputs if o.new_text)


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_terminal", [False, True])
@pytest.mark.parametrize(
    "tail,expected", [("tion: tail", "answer "), ("t!", "answer Quest!")]
)
async def test_finalize_uses_the_same_buffer(stream, empty_terminal, tail, expected):
    outputs = await stream(
        [event("answer Ques")],
        final_event=event(tail),
        empty_terminal=empty_terminal,
    )
    assert "".join(o.new_text for o in outputs) == expected


@pytest.mark.asyncio
async def test_channel_boundaries_do_not_combine_or_reorder_prefixes(stream):
    outputs = await stream(
        [
            event("Ques", Channel.REASONING),
            event("tion:"),
            event("Ques", Channel.REASONING),
        ],
    )
    assert visible(outputs) == [
        ("reasoning", "Ques"),
        ("content", "tion:"),
        ("reasoning", "Ques"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("finalize", [False, True])
@pytest.mark.parametrize("structured", [False, True])
async def test_pending_text_precedes_unmodified_tool_payload(
    stream, finalize, structured
):
    payload = {"name": "f", "arguments": '{"text":"Question:"}'} if structured else None
    tool = event("Question: tool body", Channel.TOOL_CALL, payload)
    outputs = await stream(
        [event("Ques")] + ([] if finalize else [tool]),
        final_event=tool if finalize else None,
    )
    assert visible(outputs) == [("content", "Ques"), ("tool_call", tool.text)]
    tool_output = next(o for o in outputs if o.channel == "tool_call")
    assert tool_output.tool_calls == ([payload] if structured else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("harmony", [False, True])
async def test_initial_reasoning_is_excluded_by_existing_scope(stream, harmony):
    scope = None if harmony else ReasoningStopScope("<think>", "</think>", True)
    outputs = await stream(
        [
            event("Question:", Channel.REASONING),
            event("answer Ques"),
            event("tion: tail"),
        ],
        scope=scope,
        harmony=harmony,
    )
    assert visible(outputs) == [("reasoning", "Question:"), ("content", "answer ")]


@pytest.mark.asyncio
async def test_later_reasoning_stays_in_answer_scope(stream):
    outputs = await stream(
        [
            event("answer "),
            event("Ques", Channel.REASONING),
            event("tion:", Channel.REASONING),
        ],
        scope=ReasoningStopScope("<think>", "</think>", True),
    )
    assert visible(outputs) == [("content", "answer ")]


@pytest.mark.asyncio
async def test_router_text_is_authoritative_with_stops(stream):
    outputs = await stream(
        [event("answer "), event("Ques")],
        final_event=event("t!"),
        scheduler_text="unrelated scheduler bytes",
    )
    assert "".join(o.new_text for o in outputs) == "answer Quest!"


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", [1, 2, 4])
@pytest.mark.parametrize("stops", [(), ("",)])
async def test_no_stops_preserves_existing_text_sources_and_chunks(
    stream, interval, stops
):
    outputs = await stream(
        [event("router first"), event("router second")],
        stops=stops,
        interval=interval,
        scheduler_text="scheduler",
        final_event=event("finalized"),
    )
    expected = (
        ["scheduler", "scheduler", "finalized"]
        if interval == 1
        else ["router first", "router second", "finalized"]
    )
    assert [o.new_text for o in outputs] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("harmony", [False, True])
async def test_longest_suffix_among_overlapping_stop_prefixes(stream, harmony):
    outputs = await stream(
        [event("answer Q"), event("u"), event("est!")],
        stops=("Qux", "Question:", "Quest!"),
        harmony=harmony,
    )
    assert "".join(o.new_text for o in outputs) == "answer "
    # Both the shortest and longest viable suffixes remain hidden while live.
    assert [o.new_text for o in outputs[:-1]] == ["answer ", ""]


@pytest.mark.asyncio
async def test_unscoped_reasoning_stops_and_harmony_later_reasoning_does_not(stream):
    events = [event("answer "), event("Question:", Channel.REASONING)]
    unscoped = await stream(events)
    assert visible(unscoped) == [("content", "answer ")]
    harmony = await stream(events, harmony=True)
    assert visible(harmony) == [("content", "answer "), ("reasoning", "Question:")]


@pytest.mark.asyncio
@pytest.mark.parametrize("harmony", [False, True])
@pytest.mark.parametrize("interval", [1, 2])
@pytest.mark.parametrize(
    "chunks,expected",
    [
        (["answer Ques", "tion: tail", "later"], "answer "),
        (["answer Ques", "t! Ques", "tion: tail", "later"], "answer Quest! "),
        (["answer Question:", "tail", "later"], "answer "),
        (["answer ", "Ques", "tion: tail"], "answer "),
        (["answer Ques", "t!", "done"], "answer Quest!done"),
    ],
)
async def test_router_failure_keeps_enforcing_stops(
    stream, harmony, interval, chunks, expected
):
    events = [event(chunks[0])] + [None] * (interval - 1)
    events.extend(event(chunk) for chunk in chunks[1:])
    outputs = await stream(events, harmony=harmony, interval=interval, fail_at=interval)
    assert "".join(o.new_text for o in outputs) == expected
    # Fallback text keeps its unrouted channel for the legacy parsers.
    assert all(o.channel in ("content", None) for o in outputs)
    if "tion:" in "".join(chunks):
        assert outputs[-1].new_text == ""
        assert outputs[-1].tokens == []
        assert outputs[-1].logprobs is None
        assert outputs[-1].tool_calls is None


@pytest.mark.asyncio
async def test_router_failure_without_stops_preserves_raw_fallback(stream):
    outputs = await stream(
        [event("first"), event("second"), event("third")],
        stops=(),
        fail_at=1,
    )
    assert visible(outputs) == [
        ("content", "first"),
        (None, "second"),
        (None, "third"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("harmony", [False, True])
@pytest.mark.parametrize("stops", [("later", "STOP"), ("STOP", "STOP longer")])
async def test_earliest_stop_wins_regardless_of_list_order(stream, harmony, stops):
    outputs = await stream(
        [event("answer STOP longer and later")], stops=stops, harmony=harmony
    )
    assert "".join(o.new_text for o in outputs) == "answer "


def chunk(text, token, *, channel="content", finished=False, logprobs=None):
    return GenerationOutput(
        text="",
        new_text=text,
        tokens=[token],
        logprobs=logprobs,
        channel=channel,
        finished=finished,
        finish_reason="length" if finished else None,
    )


@pytest.mark.parametrize("release", ["mismatch", "finish", "channel", "explicit"])
@pytest.mark.parametrize("lp_shape", ["scalar", "list", "none"])
def test_held_metadata_follows_released_text_once(release, lp_shape):
    buffer = RoutedStopBuffer(["Question:"], harmony=False, answer_scoped=False)
    lps = [object(), object(), object(), object()]

    def lp(i):
        return (
            None if lp_shape == "none" else [lps[i]] if lp_shape == "list" else lps[i]
        )

    outputs = []
    for i, text in enumerate(["Q", "ue", "s"]):
        outputs.extend(buffer.feed(chunk(text, i, logprobs=lp(i))))
    assert all(
        o.new_text == "" and o.tokens == [] and o.logprobs is None for o in outputs
    )
    if release == "explicit":
        outputs.extend(buffer.release())
        assert buffer.release() == []
    else:
        outputs.extend(
            buffer.feed(
                chunk(
                    "t!" if release == "mismatch" else "",
                    3,
                    channel="tool_call" if release == "channel" else "content",
                    finished=release == "finish",
                    logprobs=lp(3),
                )
            )
        )
    content = [o for o in outputs if o.channel == "content" and o.new_text]
    assert "".join(o.new_text for o in content) == (
        "Quest!" if release == "mismatch" else "Ques"
    )
    expected_tokens = [0, 1, 2, 3] if release in ("mismatch", "finish") else [0, 1, 2]
    assert [t for o in content for t in o.tokens] == expected_tokens
    assert [p for o in content for p in (o.logprobs or [])] == (
        [] if lp_shape == "none" else lps[: len(expected_tokens)]
    )


def test_metadata_for_visible_text_is_neither_lost_nor_duplicated():
    buffer = RoutedStopBuffer(["Question:"], harmony=False, answer_scoped=False)
    first_lp, last_lp = object(), object()
    outputs = buffer.feed(chunk("answer Ques", 1, logprobs=[first_lp]))
    assert outputs[0].new_text == "answer "
    assert outputs[0].tokens == []
    assert outputs[0].logprobs is None
    outputs += buffer.feed(chunk("t!", 2, finished=True, logprobs=[last_lp]))
    assert "".join(o.new_text for o in outputs) == "answer Quest!"
    assert [t for o in outputs for t in o.tokens] == [1, 2]
    assert [p for o in outputs for p in (o.logprobs or [])] == [first_lp, last_lp]


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("terminal_at_stop", [False, True])
def test_stop_after_visible_text_discards_straddling_segment_metadata(
    held, terminal_at_stop
):
    buffer = RoutedStopBuffer(["Question:"], harmony=False, answer_scoped=False)
    visible_lp = object()
    outputs = buffer.feed(chunk("visible ", 0, logprobs=[visible_lp]))
    outputs += buffer.feed(
        chunk(
            "answer Ques" if held else "answer Question: tail",
            1,
            finished=terminal_at_stop and not held,
            logprobs=[object()],
        )
    )
    if held:
        outputs += buffer.feed(
            chunk("tion: tail", 2, finished=terminal_at_stop, logprobs=[object()])
        )
    if not terminal_at_stop:
        outputs += buffer.feed(chunk("later", 3, finished=True, logprobs=[object()]))
    assert "".join(o.new_text for o in outputs) == "visible answer "
    assert [t for o in outputs for t in o.tokens] == [0]
    assert [p for o in outputs for p in (o.logprobs or [])] == [visible_lp]
    assert outputs[-1].finished
    assert outputs[-1].finish_reason == "stop"
    assert outputs[-1].matched_stop == "Question:"
    assert buffer.release() == []


def test_released_segment_metadata_precedes_new_held_suffix():
    buffer = RoutedStopBuffer(["Question:"], harmony=False, answer_scoped=False)
    first_lp, next_lp, last_lp = object(), object(), object()
    outputs = buffer.feed(chunk("answer Ques", 0, logprobs=[first_lp]))
    assert outputs[0].tokens == []
    assert outputs[0].logprobs is None
    released = buffer.feed(chunk("t! Ques", 1, logprobs=[next_lp]))
    assert released[0].new_text == "Quest! "
    assert released[0].tokens == [0]
    assert released[0].logprobs == [first_lp]
    final = buffer.feed(chunk("t!", 2, finished=True, logprobs=[last_lp]))
    assert final[0].new_text == "Quest!"
    assert final[0].tokens == [1, 2]
    assert final[0].logprobs == [next_lp, last_lp]
    assert final[0].finish_reason == "length"
    assert final[0].matched_stop is None


def test_stop_discards_hidden_metadata_but_keeps_visible_metadata():
    buffer = RoutedStopBuffer(["Question:"], harmony=False, answer_scoped=False)
    visible_lp = object()
    outputs = buffer.feed(chunk("answer ", 0, logprobs=[visible_lp]))
    outputs += buffer.feed(chunk("Ques", 1, logprobs=[object()]))
    outputs += buffer.feed(chunk("tion: tail", 2, logprobs=[object()]))
    outputs += buffer.feed(chunk("later", 3, finished=True, logprobs=[object()]))
    assert "".join(o.new_text for o in outputs) == "answer "
    assert [t for o in outputs for t in o.tokens] == [0]
    assert [p for o in outputs for p in (o.logprobs or [])] == [visible_lp]


@pytest.mark.asyncio
@pytest.mark.parametrize("stops", [("STOP longer", "STOP"), ("STOP", "STOP longer")])
async def test_same_start_stops_report_the_shorter_match(stream, stops):
    outputs = await stream([event("answer STOP longer tail")], stops=stops)
    assert "".join(o.new_text for o in outputs) == "answer "
    assert outputs[-1].finish_reason == "stop"
    assert outputs[-1].matched_stop == "STOP"


def test_scalar_stop_is_one_string():
    from rapid_mlx.engine.routed_stop_buffer import RoutedStopBuffer

    buffer = RoutedStopBuffer("Question:", harmony=False, answer_scoped=False)
    assert buffer.stops == ("Question:",)
