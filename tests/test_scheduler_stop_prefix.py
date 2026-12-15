# SPDX-License-Identifier: Apache-2.0
"""Exercise the production response method without importing the Metal runtime."""

import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from rapid_mlx import request as request_types
from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.output_collector import RequestStreamState
from rapid_mlx.reasoning.think_stop import ReasoningStopScope
from rapid_mlx.utils.decode import IncrementalDecoder


@pytest.fixture
def run():
    source = Path(__file__).parents[1] / "rapid_mlx/scheduler.py"
    method = next(
        n
        for n in ast.walk(ast.parse(source.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "_process_batch_responses"
    )
    namespace = dict(
        vars(request_types),
        __package__="rapid_mlx",
        logger=logging.getLogger(__name__),
        AgentRepetitionLogitsProcessor=type("UnusedProcessor", (), {}),
    )
    exec(compile(ast.Module([method], []), str(source), "exec"), namespace)

    def generate(
        chunks, stops, scope=None, finish=None, decoder=True, stop_holdback=True
    ):
        params = request_types.SamplingParams(
            stop=stops, reasoning_stop_scope=scope, stop_holdback=stop_holdback
        )
        request = request_types.Request("r", "prompt", params)
        decode = lambda ids, **kw: "".join(chunks[i] for i in ids)
        if decoder:
            request._decoder = IncrementalDecoder(SimpleNamespace(decode=decode))
        lane = MagicMock(
            running={"r": request},
            uid_to_request_id={0: "r"},
            _is_harmony_family=False,
            batch_generator=None,
        )
        lane.config.mtp_continuous_batching = False
        lane._decode_tokens = decode
        outputs = []
        for i in range(len(chunks)):
            response = SimpleNamespace(
                uid=0, token=i, logprobs=None, finish_reason=None
            )
            if i == len(chunks) - 1:
                response.finish_reason = finish
            outputs.extend(namespace[method.name](lane, [response])[0])
        return outputs

    return generate


@pytest.mark.parametrize(
    "scope", [None, ReasoningStopScope("<think>", "</think>", True)]
)
@pytest.mark.parametrize("split", range(1, len("Question:")))
@pytest.mark.parametrize("decoder", [True, False])
@pytest.mark.parametrize("finish", [None, "length"])
def test_stop_split_never_leaks_prefix(run, scope, split, decoder, finish):
    prefix = "thinking</think>"
    outputs = run(
        [prefix + "Question:"[:split], "Question:"[split:] + " tail"],
        ["Question:"],
        scope,
        finish,
        decoder,
    )
    assert outputs[0].new_text == prefix
    assert outputs[1].new_text == ""
    # A generator-reported length limit sticks without a reasoning scope
    # (existing contract); the completed stop is still never streamed.
    length_wins = finish == "length" and scope is None
    assert outputs[1].matched_stop == (None if length_wins else "Question:")
    assert outputs[1].finish_reason == ("length" if length_wins else "stop")
    assert outputs[1].output_text == "".join(o.new_text for o in outputs) == prefix


@pytest.mark.parametrize("stops", [[], ["Question:", "OK"]])
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize(
    "scope", [None, ReasoningStopScope("<think>", "</think>", True)]
)
def test_prefix_release_terminal_flush_and_no_stops(run, stops, finish, scope):
    chunks = ["answer Ques", "t! Qu", "e" if finish == "length" else ""]
    outputs = run(chunks, stops, scope, finish=finish)
    deltas = ["answer ", "Quest! ", "Qu" + chunks[-1]] if stops else chunks
    assert [o.new_text for o in outputs] == deltas
    assert outputs[-1].output_text == "".join(deltas)


@pytest.fixture
def buffered_stream():
    source = Path(__file__).parents[1] / "rapid_mlx/engine_core.py"
    method = next(
        n
        for n in ast.walk(ast.parse(source.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "_merge_stream_buffer"
    )
    method.decorator_list = []
    namespace = vars(request_types).copy()
    exec(compile(ast.Module([method], []), str(source), "exec"), namespace)

    async def stream(outputs, interval=1):
        state = RequestStreamState(stream_interval=interval)
        pending = None
        for output in outputs:
            pending = namespace[method.name](pending, output)
            if not state.should_send(output.completion_tokens, output.finished):
                continue
            state.mark_sent(output.completion_tokens)
            yield GenerationOutput(
                text=pending.output_text,
                new_text=pending.new_text,
                tokens=pending.new_token_ids,
                finished=pending.finished,
                finish_reason=pending.finish_reason,
                completion_tokens=pending.completion_tokens,
                matched_stop=pending.matched_stop,
                timing_metrics=pending.timing_metrics,
            )
            pending = None

    return stream


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("prefix", ["answer Ques", "Ques", "answer "])
async def test_terminal_stop_prefix_reaches_stream_client(
    run, buffered_stream, finish, prefix
):
    # stream_interval=1: the held suffix must survive an EOS-only response.
    chunks = [prefix, "<eos>" if finish == "stop" else "!"]
    outputs = run(chunks, ["Question:"], finish=finish)
    assert outputs[-1].new_text == (
        ("Ques" if prefix.endswith("Ques") else "")
        + ("!" if finish == "length" else "")
    )

    streamed = [output async for output in buffered_stream(outputs)]
    # Cumulative text is only filled on the terminal output, so no
    # intermediate GenerationOutput.text can expose a held stop prefix.
    assert all(o.text == "" for o in streamed if not o.finished)
    assert streamed[-1].text == prefix + ("!" if finish == "length" else "")
    assert "".join(o.new_text for o in streamed) == prefix + (
        "!" if finish == "length" else ""
    )
    assert sum(o.finished for o in streamed) == 1
    assert streamed[-1].finished
    assert streamed[-1].finish_reason == finish
    assert streamed[-1].completion_tokens == 2
    assert streamed[-1].timing_metrics == outputs[-1].timing_metrics


@pytest.mark.parametrize("decoder", [True, False])
@pytest.mark.parametrize(
    "scope", [None, ReasoningStopScope("<think>", "</think>", True)]
)
def test_disabled_holdback_releases_prefix_before_eos(run, decoder, scope):
    outputs = run(
        ["answer Ques", ""],
        ["Question:"],
        scope,
        finish="stop",
        decoder=decoder,
        stop_holdback=False,
    )
    assert [o.new_text for o in outputs] == ["answer Ques", ""]
    assert outputs[-1].output_text == "answer Ques"
    assert outputs[-1].finish_reason == "stop"
    assert outputs[-1].matched_stop is None


@pytest.mark.parametrize("decoder", [True, False])
@pytest.mark.parametrize("split", range(1, len("Question:")))
@pytest.mark.parametrize(
    "scope", [None, ReasoningStopScope("<think>", "</think>", True)]
)
@pytest.mark.parametrize("finish", [None, "length"])
def test_disabled_holdback_completed_stop_matches_main(
    run, decoder, split, scope, finish
):
    prefix = "thinking</think>answer " if scope is not None else "answer "
    stop = "Question:"
    outputs = run(
        [prefix + stop[:split], stop[split:] + " tail"],
        [stop],
        scope,
        finish=finish,
        decoder=decoder,
        stop_holdback=False,
    )
    # Main releases the partial prefix immediately; it cannot retract it.
    # An unscoped length terminal also skips main's completed-stop search.
    trimmed = finish is None or scope is not None
    assert [o.new_text for o in outputs] == [
        prefix + stop[:split],
        "" if trimmed else stop[split:] + " tail",
    ]
    assert outputs[-1].output_text == (prefix if trimmed else prefix + stop + " tail")
    assert outputs[-1].finish_reason == ("stop" if trimmed else "length")
    assert outputs[-1].matched_stop == (stop if trimmed else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("routed", [True, False])
@pytest.mark.parametrize("chat", [True, False])
async def test_batched_engine_disables_holdback_only_for_routed_streams(routed, chat):
    from rapid_mlx.engine.batched import BatchedEngine

    vocab = (
        {"<|channel>": 1, "<channel|>": 2, "<|tool_call>": 3, "<tool_call|>": 4}
        if routed
        else {}
    )
    engine = BatchedEngine("fake-model")
    engine._loaded = True
    engine._tokenizer = SimpleNamespace(
        get_vocab=lambda: vocab, decode=lambda ids, **kwargs: "answer Ques"
    )
    engine._apply_chat_template = lambda *args, **kwargs: "prompt"
    engine._compute_prefix_boundary = lambda *args, **kwargs: 0
    engine._ensure_generation_admission = lambda: ("admission", False)

    async def stream_outputs(request_id):
        yield request_types.RequestOutput(
            request_id=request_id,
            new_text="answer Ques",
            new_token_ids=[10],
            output_text="answer Ques",
            finished=True,
            finish_reason="stop",
        )

    async def add_request(**kwargs):
        kwargs["on_request_committed"]()
        return "r"

    core = SimpleNamespace(
        add_request=AsyncMock(side_effect=add_request),
        stream_outputs=stream_outputs,
    )
    engine._engine = core
    if chat:
        stream = engine.stream_chat(
            [{"role": "user", "content": "hi"}], stop=["Question:"]
        )
    else:
        stream = engine.stream_generate("prompt", stop=["Question:"])
    outputs = [output async for output in stream]
    assert outputs
    assert outputs[0].new_text == "answer Ques"
    assert outputs[0].channel == ("content" if chat and routed else None)
    params = core.add_request.call_args.kwargs["sampling_params"]
    assert params.stop == ["Question:"]
    assert params.stop_holdback is (not (chat and routed))


@pytest.mark.parametrize("decoder", [True, False])
@pytest.mark.parametrize("stop_in_answer", [False, True])
def test_scoped_holdback_does_not_repeat_reasoning_streamed_before_close(
    run, decoder, stop_in_answer
):
    # Reasoning chunks stream while the scope keeps stops inactive; the
    # emitted boundary must still advance so nothing is re-emitted later.
    chunks = ["reason Ques", "t more", "</think>", " answer Ques"]
    chunks.append("tion: tail" if stop_in_answer else "t!")
    outputs = run(
        chunks,
        ["Question:"],
        ReasoningStopScope("<think>", "</think>", True),
        finish=None if stop_in_answer else "length",
        decoder=decoder,
    )
    streamed = "".join(o.new_text for o in outputs)
    expected = "reason Quest more</think> answer " + (
        "" if stop_in_answer else "Quest!"
    )
    assert streamed == expected
