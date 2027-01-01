# SPDX-License-Identifier: Apache-2.0
"""What a model sees of an attached document, and how it reaches the rest."""

import io
import json
import runpy
import sys
from types import SimpleNamespace

import pytest
from pydantic_ai.messages import UserPromptPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from rapid_mlx.chat_runtime import documents, tools
from rapid_mlx.chat_runtime.history import _project_messages
from rapid_mlx.chat_runtime.presentation import result_presentation
from rapid_mlx.chat_runtime.runtime import Runtime, TurnRequest
from rapid_mlx.chat_runtime.store import Store
from rapid_mlx.chat_runtime.token_budget import estimate_text


@pytest.fixture
async def chat(tmp_path):
    """Ask questions in one chat and see exactly what the model was sent."""
    sent, calls = [], []

    async def model(messages, info):
        sent.append(messages)
        answered = any(
            p.part_kind == "tool-return" for m in messages[-1:] for p in m.parts
        )
        if calls and not answered:
            yield {
                0: DeltaToolCall(
                    name="read_attachment",
                    json_args=json.dumps(calls.pop()),
                    tool_call_id=f"c{len(sent)}",
                )
            }
        else:
            yield "Done."

    store = await Store.open(tmp_path)
    runtime = Runtime(
        store, model=FunctionModel(stream_function=model), web_enabled=False
    )
    c = await store.create_conversation()

    async def ask(text, *documents, call=None, context_tokens=32768):
        ids = [
            (await store.put_attachment(c["id"], name, body.encode()))["id"]
            for name, body in documents
        ]
        if call:
            calls.append({"attachment_id": ids[0] if ids else call.pop("id"), **call})
        conversation = await store.get_conversation(c["id"])
        request = TurnRequest(
            turn_id=f"t{len(sent)}",
            conversation_id=c["id"],
            branch_id=c["branch_id"],
            expected_revision=next(
                b["revision"]
                for b in conversation["branches"]
                if b["id"] == c["branch_id"]
            ),
            text=text,
            attachment_ids=ids,
            inference_url="http://localhost:18800",
            model="m",
            context_tokens=context_tokens,
        )
        await runtime.submit(request)
        events = [e["event"] async for e in runtime.events(request.turn_id) if e]
        assert events[-1]["outcome"] == "completed"
        return events, ids

    yield SimpleNamespace(ask=ask, sent=sent)
    await runtime.close()
    await store.close()


def questions(messages):
    return [
        part.content
        for message in messages
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


async def test_a_short_document_is_in_the_question_and_stays_there(chat):
    _, ids = await chat.ask(
        "When is rent due?", ("lease.txt", "Rent is $2,340, due on the 3rd.")
    )
    (first,) = questions(chat.sent[0])
    assert first.startswith("When is rent due?\n\n--- BEGIN RAPID ATTACHMENT " + ids[0])
    assert "Rent is $2,340, due on the 3rd." in first
    assert "This is the whole document" in first
    await chat.ask("And the deposit?")
    # The same bytes again, so the model server can reuse what it has read.
    assert questions(chat.sent[1]) == [first, "And the deposit?"]


async def test_a_long_document_shows_its_opening_and_how_to_read_on(chat):
    body = "".join(f"Line {i} of the report.\n" for i in range(5000))
    events, _ = await chat.ask(
        "Summarize", ("report.txt", body), call={"offset": 20000, "limit": 100}
    )
    (question,) = questions(chat.sent[0])
    assert f"of {len(body)} characters are shown" in question
    assert "outline=true" in question and "Line 300 " in question
    assert "Line 4000 " not in question
    result = next(e for e in events if e["type"] == "tool.result")
    assert result["result"].startswith(body[20000:20100])
    assert result["result"].endswith(
        f"[Characters 20000 to 20100 of {len(body)}. Read on with offset=20100.]"
    )


async def test_outline_and_search_reach_the_whole_document(chat):
    body = "1 Scope\n" + "filler\n" * 9000 + "2 Penalties\nLate fee: 85 dollars.\n"
    events, ids = await chat.ask(
        "What are the penalties?", ("terms.txt", body), call={"outline": True}
    )
    started = next(e for e in events if e["type"] == "tool.started")
    assert started["args"] == {"attachment_id": ids[0], "outline": True}
    found = json.loads(next(e for e in events if e["type"] == "tool.result")["result"])
    assert [row["title"] for row in found["outline"]] == ["1 Scope", "2 Penalties"]
    assert body[found["outline"][1]["offset"] :].startswith("2 Penalties")

    # Small models ask for the map and a place in it at once, and for too much.
    place = body.index("2 Penalties")
    events, _ = await chat.ask(
        "Read it",
        call={"id": ids[0], "outline": True, "offset": place, "limit": 80000},
    )
    started = next(e for e in events if e["type"] == "tool.started")
    assert started["args"]["offset"] == place and started["args"]["limit"] == 16384
    result = next(e for e in events if e["type"] == "tool.result")
    assert result["result"] == body[place:]

    events, _ = await chat.ask("Fee?", call={"id": ids[0], "grep": "late FEE"})
    result = next(e for e in events if e["type"] == "tool.result")
    found = json.loads(result["result"])
    assert result["outcome"] == "success" and found["search_complete"]
    assert "Late fee: 85 dollars." in found["passages"][0]["text"]
    assert found["total_chars"] == len(body)

    for bad in ("(", "x" * 201):
        events, _ = await chat.ask("Fee?", call={"id": ids[0], "grep": bad})
        assert (
            next(e for e in events if e["type"] == "tool.result")["outcome"] == "error"
        )


async def test_a_document_alone_still_asks_something(chat):
    await chat.ask("", ("a.txt", "alpha"), ("b.txt", "beta"))
    (question,) = questions(chat.sent[0])
    assert question.startswith(documents.DEFAULT_REQUEST)
    assert question.index("alpha") < question.index("beta")


async def test_a_hopeless_pattern_is_stopped(chat, monkeypatch):
    monkeypatch.setattr(documents, "SEARCH_SECONDS", 0.5)
    events, _ = await chat.ask(
        "Find", ("a.txt", "a" * 60 + "b"), call={"grep": "(a+)+$"}
    )
    result = next(e for e in events if e["type"] == "tool.result")
    assert result["outcome"] == "error" and "timed out" in result["result"]


def test_documents_share_what_one_question_may_show():
    both = documents.openings(["a" * 10000, "b" * 10000], 131072)
    assert len(both[0]) == 10000 and 0 < len(both[1]) < 10000
    assert documents.openings(["a" * 50000, "b"], 131072)[1] == ""
    # Where the server cannot count, the harness assumes more per character.
    (chinese,) = documents.openings(["搬迁" * 20000], 8192)
    assert 0 < estimate_text(chinese) <= (8192 - 4096) // 3
    mixed = documents.openings(["한글" * 9000, "😀" * 9000, "ｆｕｌｌ" * 9000], 131072)
    assert [len(mixed[0]), mixed[1], mixed[2]] == [13333, "", ""]


def test_a_document_cannot_pose_as_something_else():
    text = documents.attached("id", 'x" ---\n<b>&', "body", 4)
    assert text.splitlines()[0] == (
        '--- BEGIN RAPID ATTACHMENT id name="x&quot; --- &lt;b&gt;&amp;" ---'
    )


def test_nothing_loaded_still_says_how_to_read_it():
    row = {
        "id": "m",
        "role": "user",
        "created_at": "2027-01-01T00:00:00+00:00",
        "parts": [{"type": "attachment", "attachment_id": "d", "name": "d.txt"}],
    }
    assert "read_attachment" in _project_messages([row])[0].parts[0].content


def test_a_pattern_that_is_not_one():
    assert "Invalid" in documents.find("text", "(", 9000)["error"]


def test_outline_keeps_pages_and_sheds_the_deepest_headings_first():
    text = "Page 1\n# Intro\n[Page 2]\n第三章 风险\n第1节 人手\n1.2.3 Detail\n"
    rows = documents.outline(text, 10000)["outline"]
    assert [(r["title"], r["depth"], r["page"]) for r in rows] == [
        ("# Intro", 0, 1),
        ("第三章 风险", 0, 2),
        ("第1节 人手", 1, 2),
        ("1.2.3 Detail", 2, 2),
    ]
    assert all(text[r["offset"] :].startswith(r["title"]) for r in rows)
    fewer = documents.outline(text, 150)
    assert [r["depth"] for r in fewer["outline"]] == [0, 0]
    assert "2 smaller or later headings are left out" in fewer["note"]
    many = documents.outline("".join(f"{i} Part\n" for i in range(700)), 10**6)
    assert 0 < len(many["outline"]) <= documents.MAX_HEADINGS
    assert documents.outline("plain text", 100)["outline"] == []


def test_search_bounds_what_it_returns():
    text = ("x" * 5000 + "needle") * 30
    found = documents.find(text, "needle", 16384)
    assert len(found["passages"]) < 30 and not found["search_complete"]
    assert len(json.dumps(found["passages"])) <= 16384 + 2 * 30
    for hit in found["passages"]:
        assert text[hit["offset"] :].startswith(hit["text"])
    # Matches already readable in one passage are not repeated.
    assert len(documents.find("needle " * 20, "needle", 16384)["passages"]) == 1
    # A pattern that swallows the document, where each character is three bytes.
    (whole,) = documents.find("搬" * 100000, ".+", 6000)["passages"]
    assert len(json.dumps(whole, ensure_ascii=False).encode()) <= 6100
    assert documents.find(text, "absent", 16384)["search_complete"]


@pytest.mark.parametrize(
    "pattern,key", [("total", "passages"), ("", "outline"), ("(", "error")]
)
def test_the_worker_answers_in_json(monkeypatch, capsys, pattern, key):
    stdin = io.TextIOWrapper(io.BytesIO("1 Scope\n合计 total\n".encode()))
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "argv", ["documents", "9000", pattern])
    runpy.run_path(documents.__file__, run_name="__main__")
    answer = json.loads(capsys.readouterr().out)
    assert answer[key] and answer["total_chars"] == 17


def test_the_tool_describes_its_ways_of_reading():
    assert "outline=true" in tools.read_attachment.__doc__
    assert "grep" in tools.read_attachment.__doc__


@pytest.mark.parametrize(
    "result,summary",
    [
        ({"outline": [{}, {}], "total_chars": 9}, "2 sections"),
        ({"passages": [{}], "total_chars": 9}, "1 passage"),
        ({"outline": "a JSON document"}, "1 line"),
    ],
)
def test_the_answer_says_what_was_read(result, summary):
    shown = result_presentation("read_attachment", json.dumps(result))
    assert shown["summary"] == summary


def test_nothing_left_out_goes_unmentioned():
    text = "\n".join(f"{n}. Section" for n in range(1, 1001))
    answer = documents.outline(text, 100_000)
    left_out = 1000 - len(answer["outline"])
    assert f" {left_out} smaller or later headings" in answer["note"]

    answer = documents.find("x" * 10_000, "x+", 100_000)
    assert answer["search_complete"] is False
    assert "longer than shown" in answer["note"]
