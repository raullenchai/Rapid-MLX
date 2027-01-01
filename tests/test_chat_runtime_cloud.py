"""Cloud turns: where they go, what they carry, and how a refusal is reported."""

import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

from rapid_mlx.chat_runtime.cloud import (
    cloud_error_code,
    cloud_url,
    local_error_code,
)
from rapid_mlx.chat_runtime.model_client import ModelClients, turn_endpoint
from rapid_mlx.chat_runtime.runtime import Runtime, TurnRequest
from rapid_mlx.chat_runtime.store import Store

SERVICE = "https://api.quicksilverpro.io/v1"
KEY = "cloud-key-for-tests"


@pytest.mark.parametrize(
    "url",
    [
        "http://api.quicksilverpro.io/v1",
        "https://quicksilverpro.io.example.com/v1",
        "https://notquicksilverpro.io/v1",
        "https://api.quicksilverpro.io:8443/v1",
        "https://api.quicksilverpro.io:bad/v1",
        "https://user:pass@api.quicksilverpro.io/v1",
        "https://api.quicksilverpro.io/v1?next=x",
        "https://api.quicksilverpro.io/other",
    ],
)
def test_only_the_service_is_a_cloud_target(url):
    assert cloud_url(url) is None
    with pytest.raises(ValueError):
        turn_endpoint(url)


def test_cloud_target_is_normalized():
    assert turn_endpoint(SERVICE + "/") == SERVICE
    assert turn_endpoint("https://quicksilverpro.io:443/v1").startswith("https://quick")


def request_data(**changes):
    return {
        "turn_id": "turn",
        "conversation_id": "c",
        "branch_id": "b",
        "expected_revision": 0,
        "text": "hello",
        "inference_url": SERVICE,
        "inference_api_key": KEY,
        "model": "gpt-test",
        **changes,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"inference_api_key": None},
        {"local_search": {"folder_ids": ["f"]}},
        {"reasoning_effort": "LOW; x"},
    ],
)
def test_cloud_request_rules(changes):
    with pytest.raises(ValidationError):
        TurnRequest(**request_data(**changes))


def chunk(delta, finish=None):
    return {
        "id": "x",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-test",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def sse(*chunks):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=body
    )


def run_turn(tmp_path, handler, *, web=None, workspace=None, **changes):
    """One real turn against a stand-in service; returns terminal, request, rows."""

    async def scenario():
        store = await Store.open(tmp_path)
        conversation = await store.create_conversation(workspace=workspace)
        runtime = Runtime(store, web_tools=web, web_enabled=web is not None)
        await runtime.clients.close()
        runtime.clients = ModelClients(
            cloud_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        request = TurnRequest(
            **request_data(
                conversation_id=conversation["id"],
                branch_id=conversation["branch_id"],
                **changes,
            )
        )
        try:
            await runtime.submit(request)
            events = [e async for e in runtime.events("turn") if e]
            saved = await store.get_conversation(conversation["id"])
            return events, saved["messages"]
        finally:
            await runtime.close()
            await store.close()

    return asyncio.run(scenario())


class Web:
    async def search(self, query):
        from rapid_mlx.chat_runtime.tools.web import SearchResult, WebResult

        return WebResult("", (SearchResult("Result", "https://example.com/a", "42"),))

    async def close(self):
        pass


def test_cloud_turn_carries_only_what_the_service_takes(tmp_path):
    seen = []

    def handle(request):
        assert str(request.url) == SERVICE + "/chat/completions"
        assert request.headers["authorization"] == "Bearer " + KEY
        seen.append(json.loads(request.content))
        return sse(chunk({"role": "assistant", "content": "Hi."}), chunk({}, "stop"))

    events, messages = run_turn(
        tmp_path, handle, web=Web(), max_tokens=900, reasoning_effort="low"
    )
    assert events[-1]["event"]["outcome"] == "completed"
    assert [m["role"] for m in messages] == ["user", "assistant"]
    (body,) = seen
    assert body["max_tokens"] == 900
    assert body["reasoning_effort"] == "low"
    assert not {"chat_template_kwargs", "temperature", "max_completion_tokens"} & set(
        body
    )
    # No tool that reads this Mac, and no helpers that would ask at the same time.
    assert {t["function"]["name"] for t in body["tools"]} == {
        "web_search",
        "web_fetch",
        "weather",
    }


def test_chat_with_a_work_folder_never_goes_to_the_cloud(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    with pytest.raises(ValueError, match="stays on this Mac"):
        run_turn(
            tmp_path / "profile",
            lambda request: pytest.fail("must not be sent"),
            workspace=str(folder),
        )


@pytest.mark.parametrize("asked", [True, False])
def test_chat_about_a_folder_never_goes_to_the_cloud(tmp_path, asked):
    """Answers quote the folder's files, also after the folder was removed."""

    async def scenario():
        store = await Store.open(tmp_path / "profile")
        conversation = await store.create_conversation()
        ids = {
            "conversation_id": conversation["id"],
            "branch_id": conversation["branch_id"],
        }
        scope = {"folder_ids": ["f"]}
        if asked:
            earlier = TurnRequest(
                **request_data(
                    **ids,
                    turn_id="earlier",
                    inference_url="http://127.0.0.1:1/v1",
                    local_search=scope,
                )
            )
            await store.begin_turn(earlier.model_dump())
        else:
            await store.set_folder_scope(conversation["id"], scope)
        runtime = Runtime(store, web_enabled=False)
        try:
            with pytest.raises(ValueError, match="folder stays on this Mac"):
                await runtime.submit(TurnRequest(**request_data(**ids)))
        finally:
            await runtime.close()
            await store.close()

    asyncio.run(scenario())


def test_chat_with_attached_files_never_goes_to_the_cloud(tmp_path):
    async def scenario():
        store = await Store.open(tmp_path / "profile")
        chat = await store.create_conversation()
        await store.put_attachment(chat["id"], "notes.txt", b"private")
        runtime = Runtime(store, web_enabled=False)
        try:
            with pytest.raises(ValueError, match="attached files stays on this Mac"):
                await runtime.submit(
                    TurnRequest(
                        **request_data(
                            conversation_id=chat["id"], branch_id=chat["branch_id"]
                        )
                    )
                )
        finally:
            await runtime.close()
            await store.close()

    asyncio.run(scenario())


def test_brought_along_folder_answers_stay_local(tmp_path):
    """The mark counts on the turn that brings them and on every later one."""
    earlier = [
        {"role": "user", "text": "what does the contract say"},
        {"role": "assistant", "text": "it says 42", "local_only": True},
    ]

    async def scenario():
        store = await Store.open(tmp_path / "profile")
        conversation = await store.create_conversation()
        ids = {
            "conversation_id": conversation["id"],
            "branch_id": conversation["branch_id"],
        }
        runtime = Runtime(store, web_enabled=False)
        try:
            with pytest.raises(ValueError, match="folder stays on this Mac"):
                await runtime.submit(
                    TurnRequest(**request_data(**ids, earlier=earlier))
                )
            assert not await store.asked_folders(conversation["id"])
            local = TurnRequest(
                **request_data(
                    **ids,
                    turn_id="local",
                    inference_url="http://127.0.0.1:1/v1",
                    earlier=earlier,
                )
            )
            await store.begin_turn(local.model_dump())
            with pytest.raises(ValueError, match="folder stays on this Mac"):
                await runtime.submit(TurnRequest(**request_data(**ids)))
        finally:
            await runtime.close()
            await store.close()

    asyncio.run(scenario())


def test_compaction_cannot_send_it_either(tmp_path):
    async def scenario():
        store = await Store.open(tmp_path / "profile")
        folder = tmp_path / "work"
        folder.mkdir()
        conversation = await store.create_conversation(workspace=str(folder))
        runtime = Runtime(store, web_enabled=False)
        request = TurnRequest(
            **request_data(
                conversation_id=conversation["id"], branch_id=conversation["branch_id"]
            )
        )
        try:
            with pytest.raises(ValueError, match="stays on this Mac"):
                await runtime.context_info(request)
            with pytest.raises(ValueError, match="by itself"):
                await runtime.compact(request)
        finally:
            await runtime.close()
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (402, "insufficient_quota", "cloud_out_of_credit"),
        (403, "model_not_unlocked", "cloud_needs_added_credit"),
        (401, "invalid_api_key", "cloud_key_rejected"),
        (403, "model_not_allowed_for_key", "cloud_key_rejected"),
        (429, "rate_limit_exceeded", "cloud_busy"),
        (404, "model_not_found", "cloud_model_unavailable"),
        (503, "upstream", "cloud_unavailable"),
        (400, "bad_request", "cloud_refused"),
    ],
)
def test_refusal_leaves_the_question_waiting(tmp_path, status, code, expected):
    events, messages = run_turn(
        tmp_path,
        lambda request: httpx.Response(
            status, json={"error": {"code": code, "message": "no " + KEY}}
        ),
    )
    terminal = events[-1]["event"]
    assert terminal["outcome"] == "error"
    assert terminal["error_code"] == expected
    assert [m["role"] for m in messages] == ["user"]
    assert KEY not in json.dumps([events, messages])


def test_refusal_after_a_search_keeps_the_finished_work(tmp_path):
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) > 1:
            return httpx.Response(402, json={"error": {"code": "insufficient_quota"}})
        call = {
            "index": 0,
            "id": "call-1",
            "type": "function",
            "function": {"name": "web_search", "arguments": '{"query":"x"}'},
        }
        return sse(
            chunk({"role": "assistant", "content": None, "tool_calls": [call]}),
            chunk({}, "tool_calls"),
        )

    events, messages = run_turn(tmp_path, handle, web=Web())
    assert events[-1]["event"]["error_code"] == "cloud_out_of_credit"
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]


def test_offline_and_unrelated_errors():
    assert cloud_error_code(httpx.ConnectError("x")) == "cloud_unavailable"
    assert cloud_error_code(ValueError("x")) is None
    assert cloud_error_code(ModelAPIError("m", "lost")) == "cloud_unavailable"
    late = ModelHTTPError(401, "m", {"error": {"code": "invalid_api_key"}})
    late.in_stream = True
    assert cloud_error_code(late) == "cloud_unavailable"


@pytest.mark.parametrize(
    "error,expected",
    [
        (ModelAPIError("m", "lost"), "model_unreachable"),
        (httpx.ReadError("x"), "model_unreachable"),
        (
            ModelHTTPError(400, "m", {"error": {"code": "context_length_exceeded"}}),
            "context_length_exceeded",
        ),
        (ModelHTTPError(500, "m", {"error": {"code": "secret: abc"}}), None),
        (ModelHTTPError(500, "m", None), None),
        (ValueError("x"), None),
    ],
)
def test_a_model_on_this_mac_names_its_failure(error, expected):
    assert local_error_code(error) == expected


def test_image_support_is_asked_of_the_service():
    async def scenario():
        def handle(request):
            assert str(request.url) == SERVICE + "/models"
            return httpx.Response(
                200, json={"data": [{"id": "gpt-test", "capabilities": ["vision"]}]}
            )

        clients = ModelClients(
            cloud_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        )
        try:
            assert await clients.vision_capability(SERVICE, "gpt-test", KEY) is True
        finally:
            await clients.close()

    asyncio.run(scenario())


def test_requests_do_not_describe_this_computer():
    async def scenario():
        from rapid_mlx.chat_runtime.cloud import cloud_http_client

        client = cloud_http_client()
        request = client.build_request(
            "GET", SERVICE, headers={"X-Stainless-OS": "MacOS", "Accept": "a"}
        )
        for hook in client.event_hooks["request"]:
            await hook(request)
        assert "x-stainless-os" not in request.headers
        assert request.headers["accept"] == "a"
        await client.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("proxy", ["socks5://127.0.0.1:9", "nonsense://127.0.0.1:9"])
def test_a_proxy_setting_never_stops_the_local_models(monkeypatch, proxy):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALL_PROXY", proxy)
    monkeypatch.setenv("all_proxy", proxy)

    async def scenario():
        clients = ModelClients()
        assert clients.model("http://127.0.0.1:8000/v1", "local") is not None
        if proxy.startswith("socks5"):
            assert clients.model(SERVICE, "m", "k") is not None
        else:
            with pytest.raises(httpx.HTTPError) as error:
                clients.model(SERVICE, "m", "k")
            assert cloud_error_code(error.value) == "cloud_unavailable"
        await clients.close()

    asyncio.run(scenario())
