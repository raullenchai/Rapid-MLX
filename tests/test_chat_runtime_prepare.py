# SPDX-License-Identifier: Apache-2.0
"""A model that was just loaded reads what every chat begins with, once."""

import asyncio
import json

import httpx
import pytest

from rapid_mlx.chat_runtime.api import PREFIX
from rapid_mlx.chat_runtime.model_client import ModelClients
from rapid_mlx.chat_runtime.owner import CAPABILITIES
from tests.test_chat_runtime_actions import setup


class Server:
    """The local model server; holds answers back until told to go on."""

    def __init__(self):
        self.asked, self.go = [], asyncio.Event()
        self.go.set()

    async def __call__(self, request):
        if not request.url.path.endswith("/chat/completions"):
            return httpx.Response(404)  # token counting falls back to an estimate
        body = json.loads(request.content)
        self.asked.append(body)
        await self.go.wait()
        assert body["stream"]  # read the way a real answer is
        chunk = json.dumps(CHUNK)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {chunk}\n\ndata: [DONE]\n\n",
        )

    async def until(self, count):
        async with asyncio.timeout(10):
            while len(self.asked) < count:
                await asyncio.sleep(0.01)


CHUNK = {
    "id": "1",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "delta": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
async def chat(tmp_path):
    store, runtime, request, _ = await setup(tmp_path)
    server = Server()
    runtime.model_override = None
    runtime.clients = ModelClients(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(server))
    )
    row = await store.create_conversation()
    request = request.model_copy(
        update={
            "conversation_id": row["id"],
            "branch_id": row["branch_id"],
            "expected_revision": 0,
            "text": "What is a fjord?",
            "instructions": "Be brief.",
        }
    )
    yield store, runtime, request, server
    server.go.set()
    await runtime.close()
    await store.close()


def elsewhere(request):
    """What the app sends: there is no chat yet."""
    return request.model_copy(
        update={"conversation_id": "none", "branch_id": "none", "text": ""}
    )


async def finish(runtime, turn_id):
    async for _ in runtime.events(turn_id):
        pass


async def test_first_question_begins_with_what_was_read(chat):
    store, runtime, request, server = chat
    runtime.prepare(elsewhere(request))
    await runtime._opening[1]
    await runtime.submit(request)
    await finish(runtime, request.turn_id)
    ahead, asked = server.asked
    assert ahead["max_completion_tokens"] == 1
    assert ahead["messages"][0] == asked["messages"][0]
    assert "Be brief." in ahead["messages"][0]["content"]
    assert ahead["tools"] == asked["tools"]
    assert ahead["chat_template_kwargs"] == asked["chat_template_kwargs"]
    assert len(await store.branch_messages(request.branch_id)) == 2


async def test_question_waits_for_the_same_text(chat):
    _, runtime, request, server = chat
    server.go.clear()
    runtime.prepare(elsewhere(request))
    runtime.prepare(elsewhere(request))
    await server.until(1)
    await runtime.submit(request)
    await asyncio.sleep(0.05)
    assert len(server.asked) == 1
    server.go.set()
    await finish(runtime, request.turn_id)
    assert len(server.asked) == 2


async def test_a_server_that_never_finishes_does_not_hold_the_question(
    chat, monkeypatch
):
    _, runtime, request, server = chat
    monkeypatch.setattr("rapid_mlx.chat_runtime.runtime.OPENING_WAIT", 0.05)
    server.go.clear()
    runtime.prepare(elsewhere(request))
    await server.until(1)
    await runtime.submit(request)
    await server.until(2)
    assert runtime._opening[1].cancelled()
    server.go.set()
    await finish(runtime, request.turn_id)


async def test_other_settings_do_not_wait(chat):
    _, runtime, request, server = chat
    server.go.clear()
    runtime.prepare(elsewhere(request))
    await server.until(1)
    first = runtime._opening[1]
    await runtime.submit(request.model_copy(update={"thinking": True}))
    await server.until(2)
    assert first.cancelled()
    runtime.prepare(elsewhere(request))  # a turn is running: nothing to read ahead
    assert runtime._opening[1] is first
    server.go.set()
    await finish(runtime, request.turn_id)


async def test_newer_settings_replace_older_and_closing_stops(chat):
    _, runtime, request, server = chat
    server.go.clear()
    runtime.prepare(elsewhere(request))
    first = runtime._opening[1]
    await server.until(1)
    runtime.prepare(elsewhere(request).model_copy(update={"thinking": True}))
    await server.until(2)
    assert first.cancelled()
    await runtime.close()
    assert runtime._opening[1].cancelled()
    runtime.prepare(elsewhere(request))
    assert len(server.asked) == 2


async def test_cloud_turn_leaves_it_alone_and_a_failure_is_quiet(chat):
    _, runtime, request, server = chat
    cloud = request.model_copy(
        update={"inference_url": "https://api.quicksilverpro.io/v1"}
    )
    with pytest.raises(ValueError, match="this Mac"):
        runtime.prepare(cloud)
    server.asked = None  # every request now fails
    runtime.prepare(elsewhere(request))
    await runtime._opening[1]
    await runtime._opening_read(cloud)


async def test_route(chat):
    from rapid_mlx.chat_runtime.api import create_app

    store, runtime, request, server = chat
    assert CAPABILITIES["prepare_v1"] is True
    app = create_app(store=store, runtime=runtime, token="t")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://owner"
    ) as client:
        body = elsewhere(request).model_dump(mode="json", exclude_none=True)
        answer = await client.post(
            PREFIX + "/prepare", json=body, headers={"Authorization": "Bearer t"}
        )
    assert answer.status_code == 202
    await runtime._opening[1]
    assert len(server.asked) == 1
