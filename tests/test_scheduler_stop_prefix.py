# SPDX-License-Identifier: Apache-2.0
"""Exercise the production response method without importing the Metal runtime."""

import ast
import logging
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rapid_mlx import request as request_types
from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.output_router import Channel, OutputRouter, TokenMap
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

    def generate(chunks, stops, scope=None, finish=None, decoder=True):
        params = request_types.SamplingParams(stop=stops, reasoning_stop_scope=scope)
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
    assert outputs[1].matched_stop == "Question:"
    assert outputs[1].finish_reason == "stop"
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
def stream_router():
    source = Path(__file__).parents[1] / "rapid_mlx/engine/batched.py"
    methods = {
        "_stream_with_output_router",
        "_make_routed_output",
        "_finalize_output_router",
        "_routed_finish_sentinel",
    }
    namespace = dict(
        AsyncIterator=AsyncIterator,
        GenerationOutput=GenerationOutput,
        OutputRouter=OutputRouter,
        Channel=Channel,
        replace=replace,
        logger=logging.getLogger(__name__),
        _channel_name=lambda channel: channel.name.lower(),
    )
    nodes = [
        n
        for n in ast.walk(ast.parse(source.read_text()))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in methods
    ]
    exec(compile(ast.Module(nodes, []), str(source), "exec"), namespace)
    engine = type("StreamingEngine", (), {m: namespace[m] for m in methods})()
    return engine._stream_with_output_router


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", [None, "content", "reasoning"])
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("prefix", ["answer Ques", "Ques", "answer "])
async def test_terminal_stop_prefix_reaches_stream_client(
    run, stream_router, channel, finish, prefix
):
    # stream_interval=1: the held suffix must survive an EOS-only response.
    chunks = [prefix, "<eos>" if finish == "stop" else "!"]
    outputs = run(chunks, ["Question:"], finish=finish)
    assert outputs[-1].new_text == (
        ("Ques" if prefix.endswith("Ques") else "")
        + ("!" if finish == "length" else "")
    )

    async def stream():
        for output in outputs:
            yield GenerationOutput(
                text=output.output_text,
                new_text=output.new_text,
                tokens=output.new_token_ids,
                finished=output.finished,
                finish_reason=output.finish_reason,
                completion_tokens=output.completion_tokens,
                timing_metrics=output.timing_metrics,
            )

    router = (
        OutputRouter(
            TokenMap(eos=1 if finish == "stop" else 99),
            SimpleNamespace(decode=lambda ids: "".join(chunks[i] for i in ids)),
        )
        if channel
        else None
    )
    if router is not None:
        router.seed_channel(channel)
    streamed = [output async for output in stream_router(stream(), router)]
    assert "".join(o.new_text for o in streamed) == prefix + (
        "!" if finish == "length" else ""
    )
    assert sum(o.finished for o in streamed) == 1
    assert streamed[-1].finished
    assert streamed[-1].finish_reason == finish
    assert streamed[-1].completion_tokens == 2
    assert streamed[-1].timing_metrics == outputs[-1].timing_metrics
    if channel:
        assert all(o.channel == channel for o in streamed if o.new_text)
        if finish == "stop":
            assert streamed[-1].tokens == []
