"""One model-facing result allowance across reads, web and local execution."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic_ai import ApprovalRequired
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from rapid_mlx.chat_runtime.runtime import Runtime, TurnRequest
from rapid_mlx.chat_runtime.store import Store
from rapid_mlx.chat_runtime.tools import (
    TurnDeps,
    bounded_result,
    turn_result_byte_limit,
)


async def test_parallel_results_share_exact_utf8_allowance_and_preserve_events():
    events = []

    async def emit(event):
        events.append(event)

    deps = TurnDeps(None, "c", frozenset(), emit, read_budget_bytes=50000)

    @bounded_result
    async def result(ctx):
        await asyncio.sleep(0)
        content = "é" * 5000
        await ctx.deps.emit({"type": "tool.result", "result": content})
        return content

    results = await asyncio.gather(
        *(result(SimpleNamespace(deps=deps)) for _ in range(3))
    )
    assert deps.result_bytes == sum(len(r.encode()) for r in results) <= 16000
    assert deps.result_budget_exhausted
    assert len(results[0].encode()) == 10000
    assert "budget reached" in results[1]
    assert results[2] == ""
    assert all(len(event["result"].encode()) == 10000 for event in events)
    # History compaction may replenish context room but not the turn allowance.
    deps.read_budget_bytes = 50000
    assert await result(SimpleNamespace(deps=deps)) == ""


async def test_approval_deferral_does_not_consume_result_budget():
    deps = TurnDeps(None, "c", frozenset(), None)

    @bounded_result
    async def deferred(ctx):
        raise ApprovalRequired()

    with pytest.raises(ApprovalRequired):
        await deferred(SimpleNamespace(deps=deps))
    assert deps.result_bytes == 0
    assert not deps.result_budget_exhausted


@pytest.mark.parametrize("tool", ["terminal", "read_file"])
async def test_runtime_output_cap_keeps_full_event_and_synthesizes(tmp_path, tool):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "large.txt").write_text(("x" * 99 + "\n") * 180)
    store = await Store.open(tmp_path / "profile")
    conversation = await store.create_conversation(workspace=str(workspace))
    requests = []
    # 32768-token window, 1024 reserved for the reply, 128 held back.
    limit = turn_result_byte_limit(32768 - 1024 - 128)

    async def stream(messages, info):
        requests.append(info)
        if info.function_tools:
            yield {
                index: DeltaToolCall(
                    name=tool,
                    json_args=(
                        '{"command":"cat large.txt"}'
                        if tool == "terminal"
                        else '{"path":"large.txt"}'
                    ),
                    tool_call_id=f"large-{len(requests)}-{index}",
                )
                for index in range(3)
            }
        else:
            results = [
                part.content
                for message in messages
                for part in message.parts
                if part.part_kind == "tool-return"
            ]
            assert results
            assert sum(len(r.encode()) for r in results) <= limit
            assert "No tools remain" in info.instructions
            yield "The result was large; here is the available evidence."

    runtime = Runtime(
        store, model=FunctionModel(stream_function=stream), web_enabled=False
    )
    request = TurnRequest(
        turn_id="bounded",
        conversation_id=conversation["id"],
        branch_id=conversation["branch_id"],
        expected_revision=0,
        text="Read the large file",
        inference_url="http://localhost:18800",
        model="fake",
        context_tokens=32768,
        max_tokens=1024,
    )
    try:
        await runtime.submit(request)
        events = [e async for e in runtime.events(request.turn_id) if e]
        assert events[-1]["event"]["outcome"] == "completed", events[-1]
        # Tool rounds continue until the allowance is spent, then one synthesis.
        assert len(requests) >= 2 and not requests[-1].function_tools
        assert all(info.function_tools for info in requests[:-1])
        results = [e["event"] for e in events if e["event"]["type"] == "tool.result"]
        if tool == "terminal":
            assert sum(len(result["result"].encode()) for result in results) > limit
        else:
            assert any("1|" in result["result"] for result in results)
        assert await store.replay_events(request.turn_id) == events
        assert any(
            "available evidence" in e["event"].get("text", "")
            for e in events
            if e["event"]["type"] == "text.delta"
        )
    finally:
        await runtime.close()
        await store.close()


@pytest.mark.parametrize(
    ("context_budget", "expected"),
    [
        (512, 16000),  # small windows keep the allowance they always had
        (8192, 16000),
        (31616, 47424),  # default 32,768-token window with a 1,024-token reply
        (98176, 147264),  # 131,072-token window
    ],
)
def test_turn_allowance_follows_the_context_window(context_budget, expected):
    assert turn_result_byte_limit(context_budget) == expected


async def test_routine_coding_turn_fits_the_default_window():
    # Reported turn: four file reads and five small patches, 13,270 bytes of
    # output in nine calls. With the fixed allowance the per-call overhead
    # alone ended it at about half of a 32,768-token window.
    limit = turn_result_byte_limit(31616)
    deps = TurnDeps(
        None, "c", frozenset(), None, read_budget_bytes=limit, result_byte_limit=limit
    )
    sizes = [3200] * 4 + [94] * 5
    assert sum(sizes) == 13270

    for size in sizes:

        async def call(ctx, size=size):
            return "x" * size

        result = await bounded_result(call, debit_context=True)(
            SimpleNamespace(deps=deps)
        )
        assert len(result) == size
    assert not deps.result_budget_exhausted
    assert deps.result_bytes == 13270 < deps.result_byte_limit
    # The turn loop stops asking for tools once 768 bytes or fewer remain.
    assert deps.read_budget_bytes == limit - 13270 - 9 * 256 > 768
