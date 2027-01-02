"""Deleting a conversation removes what it holds, in the database and on disk."""

from __future__ import annotations

import sqlite3
import time

# Tables in any order: foreign keys are checked when the transaction commits.
_TURNS = "(SELECT id FROM turns WHERE conversation_id=:id)"
_OPERATIONS = "(SELECT id FROM action_operations WHERE conversation_id=:id)"
_ROWS = (
    f"DELETE FROM subrun_events WHERE subrun_id IN (SELECT id FROM subruns WHERE turn_id IN {_TURNS})",
    f"DELETE FROM subruns WHERE turn_id IN {_TURNS}",
    f"DELETE FROM events WHERE turn_id IN {_TURNS}",
    "DELETE FROM metadata WHERE key IN"
    " (SELECT 'execution_turn:'||id FROM turns WHERE conversation_id=:id)"
    " OR key='folder-scope:'||:id",
    f"DELETE FROM action_checkpoints WHERE operation_id IN {_OPERATIONS}",
    "DELETE FROM action_grants WHERE conversation_id=:id",
    "DELETE FROM action_operations WHERE conversation_id=:id",
    "DELETE FROM operations WHERE branch_id IN (SELECT id FROM branches WHERE conversation_id=:id)",
    "DELETE FROM parts WHERE message_id IN (SELECT id FROM messages WHERE conversation_id=:id)",
    "DELETE FROM turns WHERE conversation_id=:id",
    "DELETE FROM branches WHERE conversation_id=:id",
    "DELETE FROM messages WHERE conversation_id=:id",
    "DELETE FROM attachments WHERE conversation_id=:id",
    "DELETE FROM conversations WHERE id=:id",
)
_GUARDS = ("immutable_message_delete", "immutable_part_delete")


def erase_conversation(db, conversation_id):
    """Remove every row of one conversation, inside the caller's transaction."""
    db.execute("PRAGMA defer_foreign_keys=ON")
    # Messages are protected from being deleted one by one. The guards come
    # back unchanged with the same commit that removes the whole conversation.
    guards = [
        db.execute(
            "SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?", (name,)
        ).fetchone()[0]
        for name in _GUARDS
    ]
    for name in _GUARDS:
        db.execute(f"DROP TRIGGER {name}")
    for statement in _ROWS:
        db.execute(statement, {"id": conversation_id})
    for guard in guards:
        db.execute(guard)


def erase_deleted(db, seconds=2.0):
    """Finish what earlier versions only marked as deleted.

    The owner is starting and the app is waiting for it, so whatever does not
    fit into this time is left for the next start.
    """
    deadline = time.monotonic() + seconds
    for (conversation_id,) in db.execute(
        "SELECT id FROM conversations WHERE deleted=1"
    ).fetchall():
        erase_conversation(db, conversation_id)
        if time.monotonic() >= deadline:
            break


def scrub(db):
    """Clear removed text out of the database file and its log at the start.

    Earlier versions did not overwrite what they removed, so a store they
    wrote is rewritten once. Without the disk space for that, the next start
    tries again.
    """
    if not db.execute("SELECT 1 FROM metadata WHERE key='scrubbed'").fetchone():
        try:
            db.execute("VACUUM")
            db.execute("INSERT INTO metadata VALUES('scrubbed','1')")
        except sqlite3.OperationalError:
            pass
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def sweep_blobs(db, directory, memory):
    """Remove stored files that no conversation refers to any more.

    Runs on the writer's thread, which also stores them, so a file is never
    removed between being written and being referred to.
    """
    used = {row[0] for row in db.execute("SELECT DISTINCT digest FROM attachments")}
    for digest in set(memory) - used:
        del memory[digest]
    if directory is not None:
        for path in directory.iterdir():
            if path.name not in used and path.is_file():
                path.unlink(missing_ok=True)
