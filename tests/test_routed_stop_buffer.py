# SPDX-License-Identifier: Apache-2.0
"""Stop buffering through the production routed chat stream, without weights."""

from types import SimpleNamespace

import pytest

from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.engine.batched import BatchedEngine
from rapid_mlx.output_router import Channel, RouterEvent
from rapid_mlx.reasoning.think_stop import ReasoningStopScope


@pytest.fixture
def stream():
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
    ):
        class Router:
            map = SimpleNamespace(format_tag="harmony" if harmony else "gemma4")

            def feed(self, token_id):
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
        assert outputs[-1].finish_reason == finish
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
    outputs = await stream(events, interval=interval, finish=finish)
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
