"""A turn can follow any message, which is all that edit, retry and switch need."""

import asyncio

import pytest
from pydantic import ValidationError
from pydantic_ai.messages import TextPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from rapid_mlx.chat_runtime.runtime import Runtime, TurnRequest
from rapid_mlx.chat_runtime.store import Conflict, Store


def chat(tmp_path, steps):
    """Run turns in order; each sees what the earlier ones returned."""
    heard = []

    async def answer(messages, info):
        lines = []
        for message in messages:
            for part in message.parts:
                if isinstance(part, UserPromptPart | TextPart):
                    lines.append(part.content)
        heard.append(lines)
        yield f"answer {len(heard)}"

    async def scenario():
        store = await Store.open(tmp_path)
        conversation = await store.create_conversation()
        runtime = Runtime(
            store, model=FunctionModel(stream_function=answer), web_enabled=False
        )
        turns = []
        try:
            for index, step in enumerate(steps):
                data = {
                    "turn_id": f"t{index}",
                    "conversation_id": conversation["id"],
                    "branch_id": conversation["branch_id"],
                    "expected_revision": 0,
                    "inference_url": "http://localhost:18800",
                    "model": "local",
                    **step(turns),
                }
                request = TurnRequest(**data)
                await runtime.submit(request)
                # A client that lost the reply sends the same request again.
                _, created = await runtime.submit(request)
                assert not created
                events = [
                    e["event"] async for e in runtime.events(data["turn_id"]) if e
                ]
                turns.append(
                    {
                        "user": events[0]["message_id"],
                        "branch": events[0]["branch_id"],
                        "final": events[-1]["final_message_id"],
                    }
                )
            saved = await store.get_conversation(conversation["id"])
            return turns, heard, saved
        finally:
            await runtime.close()
            await store.close()

    return asyncio.run(scenario())


def test_edit_retry_and_switch(tmp_path):
    turns, heard, saved = chat(
        tmp_path,
        [
            lambda t: {"text": "one", "from_message_id": ""},
            lambda t: {"text": "two", "from_message_id": t[0]["final"]},
            # Ask the first question again: nothing after it may be heard.
            lambda t: {"mode": "regenerate", "from_message_id": t[0]["user"]},
            # Edit it: a new start of the chat.
            lambda t: {"text": "ONE", "from_message_id": ""},
            # Go back to the first answer and continue from there.
            lambda t: {"text": "three", "from_message_id": t[1]["final"]},
        ],
    )
    assert heard == [
        ["one"],
        ["one", "answer 1", "two"],
        ["one"],
        ["ONE"],
        ["one", "answer 1", "two", "answer 2", "three"],
    ]
    # Continuing where a branch ends stays on it; anything else starts one.
    assert turns[1]["branch"] == turns[0]["branch"] == turns[4]["branch"]
    assert len({t["branch"] for t in turns}) == 3
    assert len(saved["branches"]) == 3
    assert turns[2]["user"] == turns[0]["user"]


def test_rows_the_owner_never_saw_come_along_once(tmp_path):
    earlier = [
        {"role": "user", "text": "old question"},
        {"role": "assistant", "text": "old answer"},
    ]
    turns, heard, saved = chat(
        tmp_path,
        [
            lambda t: {"text": "new", "from_message_id": "", "earlier": earlier},
            lambda t: {"text": "next", "from_message_id": t[0]["final"]},
        ],
    )
    assert heard[0] == ["old question", "old answer", "new"]
    assert heard[1] == ["old question", "old answer", "new", "answer 1", "next"]
    assert len(saved["messages"]) == 6


@pytest.mark.parametrize(
    "changes",
    [
        {"earlier": [{"role": "user", "text": " "}]},
        {"earlier": [{"role": "assistant", "text": "x", "attachment_ids": ["a"]}]},
        {"earlier": [{"role": "user", "text": "x"}], "mode": "regenerate"},
    ],
)
def test_earlier_rows_are_checked(changes):
    with pytest.raises(ValidationError):
        TurnRequest(
            turn_id="t",
            conversation_id="c",
            branch_id="b",
            expected_revision=0,
            inference_url="http://localhost:18800",
            model="local",
            text="x",
            **changes,
        )


@pytest.mark.parametrize(
    "step",
    [
        {"text": "x", "from_message_id": "missing"},
        {"mode": "regenerate", "from_message_id": ""},
    ],
)
def test_unknown_or_unanswerable_message_is_refused(tmp_path, step):
    with pytest.raises(ValueError):
        chat(tmp_path, [lambda t: {"text": "one"}, lambda t: step])


def test_without_it_a_stale_revision_still_conflicts(tmp_path):
    with pytest.raises(Conflict):
        chat(tmp_path, [lambda t: {"text": "one"}, lambda t: {"text": "two"}])


def test_earlier_row_cannot_name_an_unknown_attachment(tmp_path):
    earlier = [{"role": "user", "text": "see this", "attachment_ids": ["missing"]}]
    with pytest.raises(ValueError, match="attachment not found"):
        chat(
            tmp_path,
            [lambda t: {"text": "new", "from_message_id": "", "earlier": earlier}],
        )
