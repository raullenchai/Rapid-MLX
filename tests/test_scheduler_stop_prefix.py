# SPDX-License-Identifier: Apache-2.0
"""Exercise the production response method without importing the Metal runtime."""

import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rapid_mlx import request as request_types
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
