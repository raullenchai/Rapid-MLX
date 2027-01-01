"""Arguments a model invents for a tool that does not have them."""

import json

import pytest
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from rapid_mlx.chat_runtime.runtime import Runtime, TurnRequest
from rapid_mlx.chat_runtime.store import Store
from rapid_mlx.chat_runtime.tools.arguments import KnownArguments
from rapid_mlx.chat_runtime.tools.web import SearchResult, WebResult


class Web:
    def __init__(self):
        self.calls = []

    async def search(self, query):
        self.calls.append(query)
        return WebResult("", (SearchResult("Hit", "https://example.com/", "42"),))

    async def close(self):
        pass


@pytest.mark.parametrize(
    ("name", "args", "searched", "outcome"),
    [
        ("web_search", {"query": "q", "top_n": 5, "language": "zh"}, ["q"], "42"),
        ("glob", {"pattern": "*.md", "depth": 1}, [], "Extra inputs"),
    ],
)
async def test_only_web_tools_ignore_invented_arguments(
    tmp_path, name, args, searched, outcome
):
    store = await Store.open(tmp_path / "profile")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    conversation = await store.create_conversation(workspace=str(workspace))
    requests, web = [], Web()

    async def stream(messages, info):
        requests.append(messages)
        if len(requests) == 1:
            call = DeltaToolCall(
                name=name, json_args=json.dumps(args), tool_call_id="call"
            )
            yield {0: call}
        else:
            yield "Done."

    runtime = Runtime(store, model=FunctionModel(stream_function=stream), web_tools=web)
    try:
        await runtime.submit(
            TurnRequest(
                turn_id="invented",
                conversation_id=conversation["id"],
                branch_id=conversation["branch_id"],
                expected_revision=0,
                text="Look it up",
                inference_url="http://localhost:18800",
                model="fake",
            )
        )
        events = [e async for e in runtime.events("invented") if e]
        assert events[-1]["event"]["outcome"] == "completed", events[-1]
        assert web.calls == searched
        assert outcome in str(requests[1][-1].parts)
    finally:
        await runtime.close()
        await store.close()


def test_known_arguments_reach_the_tool_and_invented_ones_do_not():
    class Strict:
        def validate_json(self, input, **options):
            return json.loads(input), options

        def validate_python(self, input, **options):
            return input, options

    known = KnownArguments(Strict(), frozenset({"query"}))
    assert known.validate_json('{"query":"a","top_n":5}', allow_partial="off") == (
        {"query": "a"},
        {"allow_partial": "off"},
    )
    assert known.validate_python({"query": "a", "language": "zh"}) == (
        {"query": "a"},
        {},
    )
    assert known.validate_json("[1]") == ([1], {})
    with pytest.raises(ValueError):
        known.validate_json('{"query":')
