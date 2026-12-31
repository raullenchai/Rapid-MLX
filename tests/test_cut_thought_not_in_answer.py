# SPDX-License-Identifier: Apache-2.0
"""A thought cut by the token limit is not copied into the answer."""

import pytest

from rapid_mlx.api.utils import clean_output_text
from rapid_mlx.config import get_config, reset_config
from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.reasoning import get_parser
from rapid_mlx.service.helpers import _is_open_in_think
from tests.test_tool_call_finish_reason import ReplayEngine, client_for

THOUGHTS = {
    "muse": " to=self<|message|>why so",
    "inkling": "<|content_thinking|>why so",
    "k2_horizon": "why so",
    "cohere_command4": "<|START_THINKING|>why so",
    "qwen3": "<think>why so",
}


class _Engine(ReplayEngine):
    async def chat(self, messages, **kwargs):
        raw = "".join(self.deltas)
        return GenerationOutput(
            text=clean_output_text(raw),
            raw_text=raw,
            prompt_tokens=1,
            completion_tokens=9,
            finished=True,
            finish_reason=self.finish_reason,
        )


@pytest.fixture(autouse=True)
def _restore_config():
    yield
    reset_config()


def _ask(route, parser, raw, finish_reason):
    client = client_for(_Engine([raw], finish_reason))
    get_config().reasoning_parser_name = parser
    get_config().reasoning_parser = get_parser(parser)()
    body = client.post(
        route,
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 9,
        },
    ).json()
    if route.endswith("messages"):
        blocks = body["content"]
        return (
            "".join(b["text"] for b in blocks if b["type"] == "text"),
            "".join(b["thinking"] for b in blocks if b["type"] == "thinking"),
        )
    message = body["choices"][0]["message"]
    return message.get("content") or "", message.get("reasoning_content") or ""


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("parser", THOUGHTS)
def test_a_cut_thought_stays_out_of_the_answer(route, parser):
    answer, thought = _ask(route, parser, THOUGHTS[parser], "length")
    assert (answer.strip(), thought.strip()) == ("", "why so")


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/messages"])
def test_a_cut_muse_answer_is_kept(route):
    raw = THOUGHTS["muse"] + "<|eom|><|start|>assistant to=user<|message|>Because"
    assert _ask(route, "muse", raw, "length") == ("Because", "why so")


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/messages"])
def test_a_reply_the_model_ended_inside_a_thought_is_still_shown(route):
    assert _ask(route, "muse", THOUGHTS["muse"], "stop")[0] == "why so"


@pytest.mark.parametrize(
    ("text", "is_open"),
    [
        ("", False),
        ("plain", False),
        (" to=self<|message|>why", True),
        (" to=self<|message|>why<|eom|>", False),
        (" to=self<|message|>a<|eom|><|start|>assistant to=user<|message|>b", False),
        ("<|message|>b<|eom|><|start|>assistant to=self<|message|>a", True),
    ],
)
def test_muse_knows_when_a_thought_is_open(text, is_open):
    assert get_parser("muse")().is_open_in_think(text) is is_open


def test_a_parser_without_a_working_probe_is_never_open():
    class Broken:
        def is_open_in_think(self, text):
            raise ValueError(text)

    assert _is_open_in_think(object(), "why") is False
    assert _is_open_in_think(Broken(), "why") is False
