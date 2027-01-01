# SPDX-License-Identifier: Apache-2.0
"""The person sees an address before the model opens it, if they ask to."""

import httpx
import pytest
from pydantic_ai import ApprovalRequired

from rapid_mlx.chat_runtime.presentation import (
    ToolPresentation,
    permission_presentation,
)
from rapid_mlx.chat_runtime.tools import web_fetch
from rapid_mlx.chat_runtime.tools.page import direct_fetch
from rapid_mlx.chat_runtime.tools.web import (
    ProviderError,
    SearchResult,
    WebResult,
    WebTools,
)
from tests.test_chat_runtime_actions import context, setup

PAGE = "https://example.com/a?q=1"


class Web:
    def __init__(self):
        self.calls = []

    async def fetch(self, url, **options):
        self.calls.append((url, options))
        return WebResult("the page", sources=(SearchResult("Title", url, ""),))


async def asking(tmp_path, ask=True):
    store, runtime, request, workspace = await setup(tmp_path)
    ctx = await context(store, runtime, request, workspace)
    ctx.deps.web, ctx.deps.ask_before_fetch = Web(), ask
    return store, runtime, ctx


async def test_a_page_opens_once_after_the_person_agrees(tmp_path):
    store, runtime, ctx = await asking(tmp_path)
    with pytest.raises(ApprovalRequired):
        await web_fetch(ctx, PAGE)
    assert ctx.deps.web.calls == []
    (op,) = await store.list_operations(ctx.deps.conversation_id)
    assert (op["summary"], op["preview"], op["risk"]) == ("example.com", PAGE, "web")
    await runtime.actions.respond(op["id"], op["revision"], "allow")
    assert "the page" in await web_fetch(ctx, PAGE)
    assert ctx.deps.web.calls == [(PAGE, {"same_site": True})]
    assert ctx.deps.sources[PAGE]["source_id"] == "1"
    events = [row["event"] for row in await store.replay_events("turn")]
    kinds = [event["type"] for event in events]
    assert kinds.count("tool.started") == kinds.count("tool.result") == 1
    started = next(event for event in events if event["type"] == "tool.started")
    shown = ToolPresentation().event(
        started, {"summary": "example.com", "preview": PAGE}
    )
    assert shown["args"]["url"] == PAGE
    assert (shown["target"], shown["summary"]) == (
        "example.com",
        "Reading example.com…",
    )
    asked = next(event for event in events if event["type"] == "permission.request")
    assert permission_presentation(asked)["title"] == "Open this web page?"
    await store.close()


async def test_a_bad_address_is_refused_without_a_question(tmp_path):
    store, _, ctx = await asking(tmp_path)
    await web_fetch(ctx, "file:///etc/passwd")
    assert await store.list_operations(ctx.deps.conversation_id) == []
    await store.close()


async def test_without_the_setting_nothing_is_asked(tmp_path):
    store, _, ctx = await asking(tmp_path, ask=False)
    assert "the page" in await web_fetch(ctx, PAGE)
    assert ctx.deps.web.calls == [(PAGE, {})]
    await store.close()


@pytest.mark.parametrize(
    "start, target, stops",
    [
        (PAGE, "/b", False),
        (PAGE, "https://www.example.com/x", False),
        ("https://news.example.co.uk/a", "https://example.co.uk/x", False),
        ("https://news.example.com/a", "https://www.example.com/x", False),
        ("https://www.example.com/a", "https://au.news.example.com/x", False),
        ("https://example.co.uk/a", "https://b.co.uk/x", True),
        ("https://ann.example.com/a", "https://bob.example.com/x", True),
        ("https://example.com/a", "https://badexample.com/x", True),
        (PAGE, "https://b.test/x", True),
    ],
)
async def test_a_redirect_to_another_site_needs_its_own_question(
    monkeypatch, start, target, stops
):
    async def resolve(url):
        return httpx.URL(url), "93.184.216.34"

    monkeypatch.setattr("rapid_mlx.chat_runtime.tools.page.resolve_public", resolve)

    def page(request):
        if request.url.path == "/a":
            return httpx.Response(302, headers={"location": target})
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="moved")

    transport = httpx.MockTransport(page)
    if stops:
        with pytest.raises(ProviderError) as error:
            await direct_fetch(start, transport, same_site=True)
        assert target in error.value.error.message
    assert "moved" in (await direct_fetch(start, transport, not stops)).content


async def test_an_approved_page_is_opened_from_this_mac(monkeypatch):
    async def resolve(url):
        return httpx.URL(url), "93.184.216.34"

    monkeypatch.setattr("rapid_mlx.chat_runtime.tools.page.resolve_public", resolve)
    hosts = []

    def page(request):
        hosts.append(request.headers["host"])
        return httpx.Response(302, headers={"location": "https://b.test/x"})

    result = await WebTools(httpx.MockTransport(page), {}).fetch(PAGE, same_site=True)
    assert hosts == ["example.com"]
    assert result.error.code == "redirected"
