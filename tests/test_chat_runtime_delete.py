"""Deleting a chat leaves nothing of it behind, and nothing else touched."""

import sqlite3
import uuid

import pytest

from rapid_mlx.chat_runtime.store import Store
from rapid_mlx.chat_runtime.store.erase import _GUARDS, _ROWS
from tests.test_chat_execution_metrics import METRICS

SECRET = "Marguerite-Delacroix-4417"


async def chat(store, word):
    """One finished turn that leaves a row in every table that can hold text."""
    c = await store.create_conversation()
    upload = await store.put_attachment(c["id"], f"{word}.txt", word.encode() * 9)
    shared = await store.put_attachment(c["id"], "shared.txt", b"kept by both")
    await store.set_folder_scope(c["id"], {"folder_ids": [word], "limit": 3})
    turn, _ = await store.begin_turn(
        {
            "v": 1,
            "turn_id": str(uuid.uuid4()),
            "conversation_id": c["id"],
            "branch_id": c["branch_id"],
            "expected_revision": 0,
            "text": f"Ask about {word}",
            "attachments": [upload["id"], shared["id"]],
            "model": "test",
            "inference_url": "http://127.0.0.1:18800",
        }
    )
    await store.append_event(
        turn["id"], {"type": "text.delta", "part_id": "p", "text": word}
    )
    await store.finish_turn(
        turn["id"],
        "completed",
        parts=[{"type": "text", "text": f"Answer about {word}"}],
        execution_metrics=METRICS,
    )

    def rest(db):
        marks = {"c": c["id"], "b": c["branch_id"], "t": turn["id"], "w": word}
        for statement in (
            "INSERT INTO operations VALUES('o-'||:w,:w,:b)",
            "INSERT INTO action_operations(id,conversation_id,branch_id,turn_id,call_id,"
            "tool,schema_revision,args_hash,risk,reason,summary,preview,"
            "allow_conversation,state,created_at,updated_at,expires_at) VALUES"
            "('a-'||:w,:c,:b,:t,'call','write_file',1,:w,'write',:w,:w,:w,0,"
            "'succeeded','','',0)",
            "INSERT INTO action_grants VALUES(:c,'write_file',1,:w,'a-'||:w)",
            "INSERT INTO action_checkpoints VALUES('a-'||:w,:w,:w,0,:w,NULL)",
            "INSERT INTO subruns(id,turn_id,call_id,title,task,tools,status,"
            "created_at,updated_at) VALUES('s-'||:w,:t,'call',:w,:w,'[]',"
            "'completed','','')",
            "INSERT INTO subrun_events VALUES('s-'||:w,1,:w)",
        ):
            db.execute(statement, marks)

    await store.writer.call(rest)
    return c


def counts(path):
    db = sqlite3.connect(path)
    try:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        tables = [
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        found = {
            t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables
        }
        guards = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'")
        }
        assert set(_GUARDS) <= guards
        return found
    finally:
        db.close()


def on_disk(directory, word):
    return [
        path.name
        for path in directory.rglob("*")
        if path.is_file() and word.encode() in path.read_bytes()
    ]


async def test_delete_removes_the_text_from_disk_at_once(tmp_path):
    store = await Store.open(tmp_path)
    await chat(store, "other")
    before = counts(store.path)
    doomed = await chat(store, SECRET)
    assert on_disk(tmp_path, SECRET)
    # Every table takes part, so a new one cannot be forgotten here.
    after = counts(store.path)
    assert all(after[t] > before[t] for t in after), (before, after)
    blobs = tmp_path / "blobs" / "sha256"
    (blobs / ".half-written").write_bytes(SECRET.encode())

    await store.delete_conversation(doomed["id"])

    # The store is still open: this does not wait for the app to quit.
    assert on_disk(tmp_path, SECRET) == []
    assert counts(store.path) == before
    assert len(list(blobs.iterdir())) == 2  # the other chat's and the shared one
    with pytest.raises(KeyError):
        await store.delete_conversation(doomed["id"])
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        await store.writer.call(lambda db: db.execute("DELETE FROM messages"))
    await store.close()


async def test_a_chat_an_earlier_version_only_hid_goes_at_the_next_start(tmp_path):
    store = await Store.open(tmp_path)
    await chat(store, "other")
    before = counts(store.path)
    hidden = await chat(store, SECRET)
    await store.writer.call(
        lambda db: db.execute(
            "UPDATE conversations SET deleted=1 WHERE id=?", (hidden["id"],)
        )
    )
    await store.close()

    store = await Store.open(tmp_path)
    assert len(await store.list_conversations()) == 1
    await store.close()
    assert counts(store.path) == before
    assert on_disk(tmp_path, SECRET) == []


async def test_a_failed_delete_changes_nothing(tmp_path, monkeypatch):
    store = await Store.open(tmp_path)
    kept = await chat(store, "kept")
    before = counts(store.path)
    monkeypatch.setattr(
        "rapid_mlx.chat_runtime.store.erase._ROWS", (*_ROWS[:-1], "DELETE FROM nowhere")
    )
    with pytest.raises(sqlite3.OperationalError):
        await store.delete_conversation(kept["id"])
    assert counts(store.path) == before
    assert (await store.get_conversation(kept["id"]))["id"] == kept["id"]
    await store.close()


async def test_a_temporary_chat_drops_its_files_from_memory(tmp_path):
    store = await Store.open(tmp_path / "chat", temporary=True)
    c = await store.create_conversation()
    await store.put_attachment(c["id"], "note.txt", SECRET.encode())
    assert store.blobs
    await store.delete_conversation(c["id"])
    assert store.blobs == {}
    await store.close()
