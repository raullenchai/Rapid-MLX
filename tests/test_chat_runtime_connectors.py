# SPDX-License-Identifier: Apache-2.0
"""Connector tools and the person's tool switches in the chat harness."""

import json

import httpx
import pytest
from pydantic import SecretStr
from pydantic_ai import ApprovalRequired
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from rapid_mlx.chat_runtime.model_client import ModelClients
from rapid_mlx.chat_runtime.runtime import _stays_local
from rapid_mlx.chat_runtime.tools import available_tools
from rapid_mlx.chat_runtime.tools.connectors import (
    MAX_PREVIEW_CHARS,
    Connector,
    ConnectorClient,
)
from tests.test_chat_runtime_actions import context, setup

LOCAL = "http://127.0.0.1:18800"
NOTES = {
    "name": "notes__add",
    "description": "Add a note",
    "server": "notes",
    "parameters": {
        "type": "object",
        "properties": {"text": {"type": "string"}, "ctx": {"type": "string"}},
    },
}


class Engine:
    """The engine's connector routes."""

    def __init__(self, tools=(NOTES,), reply=None, status=200):
        self.tools, self.status = list(tools), status
        self.reply = {"content": "added"} if reply is None else reply
        self.ran, self.keys, self.error = [], [], None

    def __call__(self, request):
        self.keys.append(request.headers["authorization"])
        if request.url.path == "/v1/mcp/tools":
            return httpx.Response(200, json={"tools": self.tools})
        assert request.url.path == "/v1/mcp/execute"
        if self.error:
            raise self.error
        self.ran.append(json.loads(request.content))
        return httpx.Response(self.status, json=self.reply)

    def clients(self):
        return ModelClients(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self))
        )

    def client(self):
        return self.clients().connectors(LOCAL, "key")


async def prepared(tmp_path, engine, *, approved=()):
    store, runtime, request, workspace = await setup(tmp_path)
    ctx = await context(store, runtime, request, workspace)
    ctx.deps.workspace = None
    ctx.deps.connector_client = engine.client()
    ctx.deps.connectors = await ctx.deps.connector_client.load(
        {"notes__add"}, set(approved)
    )
    return store, runtime, ctx


async def states(store, ctx):
    return [op["state"] for op in await store.list_operations(ctx.deps.conversation_id)]


async def test_only_requested_well_formed_tools_are_offered(monkeypatch):
    engine = Engine(
        [
            NOTES,
            {"name": "b__off", "parameters": {}},
            {"name": "a__none", "parameters": {}},
            {"name": "bad name"},
            {"name": "web_fetch"},
            {"name": 3},
            "junk",
        ]
    )
    client = engine.client()
    wanted = {"notes__add", "a__none", "bad name", "web_fetch", "gone__tool"}
    found = await client.load(wanted, {"a__none"})
    assert list(found) == ["a__none", "notes__add"]
    assert found["a__none"].parameters == {"type": "object", "properties": {}}
    assert not found["a__none"].policy.prompt and found["notes__add"].policy.prompt
    assert engine.keys == ["Bearer key"]
    assert await client.load(set(), set()) == {}
    engine.tools = []
    assert await client.load(wanted, set()) == {}
    monkeypatch.setenv("RAPID_MLX_CHAT_ACTION_TOOLS", "0")
    engine.tools = [NOTES]
    assert await client.load(wanted, set()) == {}


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404),
        httpx.Response(200, text="[]"),
        httpx.Response(200, text="{"),
        httpx.Response(200, json={"tools": "x"}),
        httpx.Response(200, content=b" " * (4 * 1024 * 1024 + 1)),
    ],
)
async def test_a_chat_goes_on_without_its_connectors(response):
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response))
    assert await ConnectorClient(http, LOCAL + "/v1", None).load({"x"}, set()) == {}


@pytest.mark.parametrize(
    "reply, expected",
    [
        ({"content": "ok"}, {"ok": True, "text": "ok"}),
        ({"content": [{"id": 1}]}, {"ok": True, "text": '[{"id": 1}]'}),
        ({"content": None}, {"ok": True, "text": "(the tool returned no content)"}),
        (
            {"is_error": True, "error_message": "no", "may_have_run": False},
            {"ok": False, "text": "no"},
        ),
    ],
)
async def test_replies(reply, expected):
    result = await Engine(reply=reply).client().run("notes__add", {})
    assert result == {**expected, "unknown": False}


async def test_only_a_call_that_may_have_run_is_unknown():
    for engine in (Engine(status=503), Engine(status=404), Engine()):
        if engine.status == 200:
            engine.error = httpx.ConnectError("down")
        assert not (await engine.client().run("notes__add", {}))["ok"]
    with pytest.raises(httpx.HTTPStatusError):
        await Engine(status=500).client().run("notes__add", {})
    engine = Engine()
    engine.error = httpx.ReadTimeout("slow")
    with pytest.raises(httpx.ReadTimeout):
        await engine.client().run("notes__add", {})


async def test_a_call_waits_for_the_person_and_runs_once(tmp_path):
    engine = Engine()
    store, runtime, ctx = await prepared(tmp_path, engine)
    # Long, but the person must be able to read all of it.
    args = {"text": "x" * 9000}
    with pytest.raises(ApprovalRequired):
        await runtime.actions.call(ctx, "notes__add", args)
    assert engine.ran == []
    (op,) = await store.list_operations(ctx.deps.conversation_id)
    assert op["risk"] == "connector" and json.loads(op["preview"]) == args
    assert "notes" in op["reason"] and not op["allow_conversation"]
    await runtime.actions.respond(op["id"], op["revision"], "allow")
    assert await runtime.actions.call(ctx, "notes__add", args) == "added"
    # The same call again reports what happened; it does not happen twice.
    assert await runtime.actions.call(ctx, "notes__add", args) == "added"
    assert engine.ran == [{"tool_name": "notes__add", "arguments": args}]
    assert await states(store, ctx) == ["succeeded"]
    await store.close()


async def test_what_a_connector_read_stays_on_this_mac(tmp_path):
    store, runtime, ctx = await prepared(tmp_path, Engine(), approved=["notes__add"])
    chat = await store.get_conversation(ctx.deps.conversation_id)
    chat["workspace"] = None
    await _stays_local(store, chat)
    await runtime.actions.call(ctx, "notes__add", {"text": "a"})
    with pytest.raises(ValueError, match="connector stays on this Mac"):
        await _stays_local(store, chat)
    await store.close()


async def test_an_approved_tool_asks_nothing(tmp_path):
    engine = Engine(
        reply={"is_error": True, "error_message": "full", "may_have_run": False}
    )
    store, runtime, ctx = await prepared(tmp_path, engine, approved=["notes__add"])
    assert await runtime.actions.call(ctx, "notes__add", {"text": "a"}) == "full"
    assert await states(store, ctx) == ["failed_known"]
    await store.close()


async def test_a_lost_answer_is_never_repeated(tmp_path):
    engine = Engine(status=500)
    store, runtime, ctx = await prepared(tmp_path, engine, approved=["notes__add"])
    assert "unknown" in await runtime.actions.call(ctx, "notes__add", {})
    assert "unknown" in await runtime.actions.call(ctx, "notes__add", {})
    assert len(engine.ran) == 1
    assert await states(store, ctx) == ["outcome_unknown"]
    await store.close()


async def test_arguments_too_long_to_show_are_not_run(tmp_path):
    engine = Engine()
    store, runtime, ctx = await prepared(tmp_path, engine)
    args = {"text": "x" * MAX_PREVIEW_CHARS}
    assert "not dispatched" in await runtime.actions.call(ctx, "notes__add", args)
    assert engine.ran == []
    await store.close()


async def run_turn(tmp_path, engine, **fields):
    """One turn whose model calls the connector if it is offered."""
    offered = []

    async def stream(messages, info):
        offered.append([tool.name for tool in info.function_tools])
        if len(offered) == 1 and "notes__add" in offered[0]:
            args = '{"text":"hi","ctx":"c"}'
            yield {0: DeltaToolCall("notes__add", args, tool_call_id="call-1")}
        else:
            yield "done"

    store, runtime, request, _ = await setup(
        tmp_path, FunctionModel(stream_function=stream)
    )
    runtime.clients = engine.clients()
    request = request.model_copy(update=fields)
    await runtime.submit(request)
    assert [event async for event in runtime.events(request.turn_id)]
    assert (await runtime.context_info(request))["used_tokens"] > 0
    turn = await store.get_turn(request.turn_id)
    await store.close()
    return offered, turn


async def test_a_turn_uses_a_connector(tmp_path):
    engine = Engine()
    names = ["notes__add"]
    offered, turn = await run_turn(
        tmp_path, engine, connector_tools=names, approved_connector_tools=names
    )
    assert turn["status"] == "completed"
    assert "notes__add" in offered[0] and len(offered) == 2
    assert engine.ran[0]["arguments"] == {"text": "hi", "ctx": "c"}


async def test_without_the_switch_the_engine_is_never_asked(tmp_path):
    engine = Engine()
    offered, _ = await run_turn(
        tmp_path, engine, disabled_tools=["web_search", "terminal"]
    )
    assert engine.keys == []
    assert not {"web_search", "terminal", "notes__add"} & set(offered[0])
    assert "web_fetch" in offered[0]


async def test_helpers_get_no_connector(tmp_path):
    engine = Engine()
    store, runtime, ctx = await prepared(tmp_path, engine)
    assert "notes__add" in available_tools(ctx.deps)
    reply = await runtime.delegation.run(ctx, "task", None, ["notes__add"])
    assert reply == "Unavailable helper tools: notes__add"
    await store.close()


def test_a_connector_says_who_it_belongs_to():
    assert "notes" in Connector("n__a", "notes", "", {}, False).policy.reason


@pytest.mark.parametrize("says", [{"may_have_run": True}, {}])
async def test_a_timed_out_tool_asks_before_it_runs_again(tmp_path, says):
    engine = Engine(reply={"is_error": True, "error_message": "timed out", **says})
    store, runtime, ctx = await prepared(tmp_path, engine, approved=["notes__add"])
    assert "may have run" in await runtime.actions.call(ctx, "notes__add", {})
    assert await states(store, ctx) == ["outcome_unknown"]
    ctx.tool_call_id = "second"
    with pytest.raises(ApprovalRequired):
        await runtime.actions.call(ctx, "notes__add", {})
    assert len(engine.ran) == 1
    await store.close()


async def test_a_turn_searches_with_the_chosen_service(tmp_path, monkeypatch):
    from rapid_mlx.chat_runtime.tools.web import WebTools

    chosen = []
    monkeypatch.setattr(
        WebTools, "choosing", lambda self, *args: chosen.append(args) or self
    )
    await run_turn(
        tmp_path,
        Engine(),
        web_search_provider="tavily",
        web_search_api_key=SecretStr("sk-SENTINEL-7"),
    )
    assert chosen[0] == ("tavily", "sk-SENTINEL-7")
    stored = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    assert b"SENTINEL" not in stored
