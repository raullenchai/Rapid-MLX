"""Durable, profile-scoped conversation authority."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

from rapid_mlx.headless_service.config import atomic_write

from .. import SCHEMA_VERSION
from ..events import Event
from ..path_policy import workspace_path
from .erase import erase_conversation, erase_deleted, scrub, sweep_blobs
from .writer import Writer

MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024
# The wire models are also the persistence allowlist; never store provider extras.
EVENT_FIELDS = {
    model.model_fields["type"].default: tuple(
        field for field in model.model_fields if field != "type"
    )
    for model in get_args(get_args(Event)[0])
}


class ConflictError(ValueError):
    """A branch changed, is busy, or an operation ID was reused."""


Conflict = ConflictError


def uid():
    return str(uuid.uuid4())


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def clean_parts(parts):
    """Allowlist domain fields before they can reach SQLite or its WAL."""
    fields = {
        "text": ("text", "summary", "covers_through"),
        "tool_call": ("call_id", "name", "args"),
        "tool_result": ("call_id", "name", "result"),
        "attachment": ("attachment_id", "name"),
    }
    result = []
    for part in parts:
        kind = part.get("type")
        if kind in {"reasoning", "thinking", "reasoning.delta"}:
            continue
        if kind not in fields:
            raise ValueError("unsupported message part")
        result.append(
            {"type": kind, **{key: part[key] for key in fields[kind] if key in part}}
        )
    return result


def clean_usage(usage):
    return {
        key: max(0, int(usage.get(key, 0)))
        for key in ("input_tokens", "output_tokens", "requests")
    }


from .actions import ActionLedger
from .subruns import Subruns


class Store(ActionLedger, Subruns):
    schema_version = SCHEMA_VERSION

    def __init__(self, profile_dir, *, temporary=False):
        # A temporary chat's text and attachments stay in this process.
        self.temporary = temporary
        self.blobs: dict[str, bytes] = {}
        self.directory = Path(profile_dir)
        self.path = self.directory / "history.sqlite"
        self.blob_dir = self.directory / "blobs" / "sha256"
        self.store_uuid = ""
        self.writer = Writer(self._connect)

    @classmethod
    async def open(cls, profile_dir, *, temporary=False):
        store = cls(profile_dir, temporary=temporary)
        await store.writer.start()
        return store

    def _connect(self):
        if self.temporary:
            db = sqlite3.connect(":memory:", isolation_level=None)
            db.execute("PRAGMA temp_store=MEMORY")
        else:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.blob_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            db = sqlite3.connect(self.path, isolation_level=None, timeout=10)
            os.chmod(self.path, 0o600)
        db.row_factory = sqlite3.Row
        try:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise ValueError("chat store requires a newer Rapid version")
            if version not in (0, 4, SCHEMA_VERSION):
                raise ValueError(
                    "unsupported experimental chat store; use a new profile"
                )
            db.execute("PRAGMA foreign_keys=ON")
            # Deleted text is overwritten, not left in free pages.
            db.execute("PRAGMA secure_delete=ON")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA fullfsync=ON")
            db.execute("PRAGMA checkpoint_fullfsync=ON")
            if version == 0:
                schema = Path(__file__).parent / "migrations" / "schema.sql"
                db.executescript("BEGIN IMMEDIATE;\n" + schema.read_text())
                db.execute("INSERT INTO metadata VALUES('store_uuid',?)", (uid(),))
                db.execute("INSERT INTO metadata VALUES('catalog_revision','0')")
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                db.execute("COMMIT")
            if version == 4:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "ALTER TABLE attachments ADD COLUMN mime TEXT NOT NULL DEFAULT 'text/plain'"
                )
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                db.execute("COMMIT")
            self.store_uuid = db.execute(
                "SELECT value FROM metadata WHERE key='store_uuid'"
            ).fetchone()[0]
            db.execute("BEGIN IMMEDIATE")
            erase_deleted(db)
            db.execute("COMMIT")
            self._sweep(db)
            scrub(db)
            return db
        except BaseException:
            db.close()
            raise

    def _sweep(self, db):
        sweep_blobs(db, None if self.temporary else self.blob_dir, self.blobs)

    def _sweep_after_delete(self, db):
        self._sweep(db)
        self.writer.clear_log = True

    async def catalog_revision(self):
        return await self.writer.call(
            lambda db: int(
                db.execute(
                    "SELECT value FROM metadata WHERE key='catalog_revision'"
                ).fetchone()[0]
            )
        )

    @staticmethod
    def _changed(db):
        db.execute(
            "UPDATE metadata SET value=CAST(value AS INTEGER)+1 WHERE key='catalog_revision'"
        )

    async def close(self):
        await self.writer.close()

    @staticmethod
    def _live(db, conversation_id):
        row = db.execute(
            "SELECT * FROM conversations WHERE id=? AND deleted=0", (conversation_id,)
        ).fetchone()
        if row is None:
            raise KeyError("conversation not found")
        return dict(row)

    @classmethod
    def _branch(cls, db, branch_id):
        row = db.execute("SELECT * FROM branches WHERE id=?", (branch_id,)).fetchone()
        if row is None:
            raise KeyError("branch not found")
        cls._live(db, row["conversation_id"])
        return dict(row)

    @staticmethod
    def _turn(db, turn_id):
        row = db.execute("SELECT * FROM turns WHERE id=?", (turn_id,)).fetchone()
        if row is None:
            raise KeyError("turn not found")
        result = dict(row)
        result["user_message_id"] = result["input_id"]
        result["settings"] = json.loads(result["settings"])
        result["usage"] = json.loads(result["usage"])
        return result

    @staticmethod
    def _path(db, conversation_id, head_id):
        rows = db.execute(
            """WITH RECURSIVE chain AS (
            SELECT *,0 AS depth FROM messages WHERE conversation_id=? AND id=?
            UNION ALL SELECT m.*,c.depth+1 FROM messages m JOIN chain c ON m.id=c.parent_id
            WHERE c.depth<100000) SELECT * FROM chain ORDER BY depth DESC""",
            (conversation_id, head_id),
        ).fetchall()
        if rows and rows[0]["parent_id"] is not None:
            raise ValueError("history exceeds supported depth")
        result = []
        for row in rows:
            message = dict(row)
            message.pop("depth", None)
            message["parts"] = [
                json.loads(p[0])
                for p in db.execute(
                    "SELECT payload FROM parts WHERE message_id=? ORDER BY ordinal",
                    (message["id"],),
                )
            ]
            # Provenance belongs only to the completed answer, not every tool
            # round. Reuse the durable journal without changing schema v1.
            if (
                message["role"] == "assistant"
                and db.execute(
                    "SELECT 1 FROM turns WHERE id=? AND final_message_id=?",
                    (message["turn_id"], message["id"]),
                ).fetchone()
            ):
                sources = [
                    json.loads(source[0])
                    for source in db.execute(
                        "SELECT payload FROM events WHERE turn_id=? AND type='source' ORDER BY seq",
                        (message["turn_id"],),
                    )
                ]
                if sources:
                    message["sources"] = sources
            result.append(message)
        return result

    @staticmethod
    def _insert(db, conversation_id, parent_id, role, parts, turn_id=None):
        message_id = uid()
        parts = clean_parts(parts)
        for part in parts:
            if part["type"] == "attachment":
                if (
                    db.execute(
                        "SELECT 1 FROM attachments WHERE id=? AND conversation_id=?",
                        (part["attachment_id"], conversation_id),
                    ).fetchone()
                    is None
                ):
                    raise ValueError(
                        "attachment is not authorized for this conversation"
                    )
        db.execute(
            "INSERT INTO messages VALUES(?,?,?,?,?,?)",
            (message_id, conversation_id, parent_id, role, now(), turn_id),
        )
        for ordinal, part in enumerate(parts):
            db.execute(
                "INSERT INTO parts VALUES(?,?,?,?)",
                (message_id, ordinal, part["type"], encode(part)),
            )
        return message_id

    @staticmethod
    def _advance(db, branch_id, revision, head_id):
        changed = db.execute(
            "UPDATE branches SET head_id=?, revision=revision+1 WHERE id=? AND revision=?",
            (head_id, branch_id, revision),
        ).rowcount
        if changed != 1:
            raise Conflict("stale branch revision")

    @classmethod
    def _event(cls, db, turn_id, payload):
        cls._changed(db)
        kind = payload["type"]
        data = {key: value for key, value in payload.items() if key != "type"}
        if kind not in EVENT_FIELDS:
            raise ValueError("unknown event type")
        data = {key: data[key] for key in EVENT_FIELDS[kind] if key in data}
        durable = dict(data)
        if kind == "reasoning.delta":
            durable.update(text="", omitted=True)
        seq = db.execute(
            "SELECT COALESCE(MAX(seq),0)+1 FROM events WHERE turn_id=?", (turn_id,)
        ).fetchone()[0]
        db.execute(
            "INSERT INTO events VALUES(?,?,?,?)", (turn_id, seq, kind, encode(durable))
        )
        return {
            "wire_version": 1,
            "turn_id": turn_id,
            "seq": seq,
            "event": {"type": kind, **data},
        }

    async def create_conversation(self, title="New chat", workspace=None):
        workspace = workspace_path(workspace)

        def create(db):
            self._changed(db)
            cid, bid, timestamp = uid(), uid(), now()
            db.execute(
                "INSERT INTO conversations(id,created_at,updated_at,title,workspace) VALUES(?,?,?,?,?)",
                (cid, timestamp, timestamp, title[:200], workspace),
            )
            db.execute(
                "INSERT INTO branches(id,conversation_id,created_at) VALUES(?,?,?)",
                (bid, cid, timestamp),
            )
            return {
                **self._live(db, cid),
                "branch_id": bid,
                "branches": [self._branch(db, bid)],
                "messages": [],
            }

        return await self.writer.call(create)

    async def list_conversations(self):
        def summaries(db):
            rows = db.execute("""
                WITH RECURSIVE selected AS (
                    SELECT c.*, (SELECT id FROM branches b
                        WHERE b.conversation_id=c.id
                        ORDER BY created_at DESC,id DESC LIMIT 1) AS branch_id
                    FROM conversations c WHERE deleted=0
                ), path(conversation_id,id,parent_id,role) AS (
                    SELECT s.id,m.id,m.parent_id,m.role FROM selected s
                    JOIN branches b ON b.id=s.branch_id
                    JOIN messages m ON m.id=b.head_id
                    UNION ALL
                    SELECT p.conversation_id,m.id,m.parent_id,m.role FROM path p
                    JOIN messages m ON m.id=p.parent_id
                )
                SELECT s.*,
                    (SELECT count(*) FROM path p WHERE p.conversation_id=s.id
                        AND p.role IN ('user','assistant')) AS message_count,
                    (SELECT p.payload FROM messages m JOIN parts p ON p.message_id=m.id
                        WHERE m.conversation_id=s.id AND m.role='user' AND p.type='text'
                        ORDER BY m.created_at,m.id,p.ordinal LIMIT 1) AS first_text
                FROM selected s ORDER BY updated_at DESC,id
                """)
            result = []
            for row in rows:
                item = dict(row)
                first = item.pop("first_text")
                text = json.loads(first).get("text", "") if first else ""
                title = " ".join(text.split())
                item["display_title"] = (
                    title if len(title) <= 40 else title[:39] + "…"
                ) or item["title"]
                result.append(item)
            return result

        return await self.writer.call(summaries)

    async def get_conversation(self, conversation_id, branch_id=None):
        def get(db):
            result = self._live(db, conversation_id)
            branches = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM branches WHERE conversation_id=? ORDER BY created_at,id",
                    (conversation_id,),
                )
            ]
            branch = (
                next((b for b in branches if b["id"] == branch_id), None)
                if branch_id
                else branches[-1]
            )
            if branch is None:
                raise KeyError("branch not found")
            result.update(
                branches=branches,
                branch_id=branch["id"],
                messages=self._path(db, conversation_id, branch["head_id"]),
                uncertain_operations=[
                    dict(row)
                    for row in db.execute(
                        "SELECT id,tool,updated_at FROM action_operations WHERE conversation_id=? AND state='outcome_unknown' ORDER BY created_at",
                        (conversation_id,),
                    )
                ],
            )
            scope = db.execute(
                "SELECT value FROM metadata WHERE key=?",
                ("folder-scope:" + conversation_id,),
            ).fetchone()
            if scope is not None:
                result["local_search"] = json.loads(scope[0])
            return result

        return await self.writer.call(get)

    async def delete_conversation(self, conversation_id):
        def delete(db):
            self._live(db, conversation_id)
            if db.execute(
                "SELECT 1 FROM turns WHERE conversation_id=? AND status='running'",
                (conversation_id,),
            ).fetchone():
                raise Conflict("cancel active turns before deleting")
            self._changed(db)
            erase_conversation(db, conversation_id)

        await self.writer.call(delete)
        # Files go once the rows are durably gone. If this is interrupted, the
        # next start removes them.
        await self.writer.call(self._sweep_after_delete)

    async def get_branch(self, branch_id):
        return await self.writer.call(lambda db: self._branch(db, branch_id))

    async def branch_messages(self, branch_id):
        def get(db):
            branch = self._branch(db, branch_id)
            return self._path(db, branch["conversation_id"], branch["head_id"])

        return await self.writer.call(get)

    async def history(self, request):
        """What a turn follows: the message it names, or its branch."""

        def get(db):
            branch = self._branch(db, request.branch_id)
            head = branch["head_id"]
            if request.from_message_id is not None:
                head = request.from_message_id or None
            return self._path(db, request.conversation_id, head)

        return await self.writer.call(get)

    @staticmethod
    def _branch_at(db, branch, message_id):
        """The branch that ends at a message, started there if none does."""
        conversation_id = branch["conversation_id"]
        if (
            message_id is not None
            and db.execute(
                "SELECT 1 FROM messages WHERE id=? AND conversation_id=?",
                (message_id, conversation_id),
            ).fetchone()
            is None
        ):
            raise ValueError("message not found in this conversation")
        row = db.execute(
            "SELECT * FROM branches WHERE conversation_id=? AND head_id IS ?"
            " ORDER BY id=? DESC,created_at DESC,id LIMIT 1",
            (conversation_id, message_id, branch["id"]),
        ).fetchone()
        if row is None:
            branch_id = uid()
            db.execute(
                "INSERT INTO branches(id,conversation_id,head_id,created_at,fresh_approval) VALUES(?,?,?,?,1)",
                (branch_id, conversation_id, message_id, now()),
            )
            row = db.execute(
                "SELECT * FROM branches WHERE id=?", (branch_id,)
            ).fetchone()
        return dict(row)

    @staticmethod
    def _typed_parts(db, conversation_id, message):
        parts = [{"type": "text", "text": message.get("text", "")}]
        for aid in message.get("attachment_ids", []):
            attachment = db.execute(
                "SELECT * FROM attachments WHERE id=? AND conversation_id=?",
                (aid, conversation_id),
            ).fetchone()
            if attachment is None:
                raise ValueError("attachment not found")
            parts.append(
                {"type": "attachment", "attachment_id": aid, "name": attachment["name"]}
            )
        return parts

    async def begin_turn(self, request):
        # Only public request fields enter the hash. Credentials and arbitrary
        # provider metadata are intentionally outside the storage boundary.
        names = (
            "v",
            "turn_id",
            "conversation_id",
            "branch_id",
            "expected_revision",
            "text",
            "attachment_ids",
            "inference_url",
            "model",
            "thinking",
            "max_tokens",
            "temperature",
            "context_tokens",
            "mode",
            "workspace",
            "action_tools",
            "approvals",
            "local_search",
            "top_p",
            "repetition_penalty",
            "instructions",
            "reasoning_effort",
            "from_message_id",
            "earlier",
            "disabled_tools",
            "ask_before_fetch",
            "connector_tools",
            "approved_connector_tools",
        )
        clean = {key: request[key] for key in names if key in request}
        if clean.get("workspace") is not None:
            clean["workspace"] = workspace_path(clean["workspace"])
        else:
            # Keep v1 request hashes replayable after the additive migration.
            clean.pop("workspace", None)
        if clean.get("local_search") is None:
            clean.pop("local_search", None)  # Preserve existing v1 request hashes.
        for key in (
            "top_p",
            "repetition_penalty",
            "instructions",
            "reasoning_effort",
            "earlier",
            "disabled_tools",
            "ask_before_fetch",
            "connector_tools",
            "approved_connector_tools",
        ):
            if not clean.get(key):
                clean.pop(key, None)
        if clean.get("from_message_id") is None:
            clean.pop("from_message_id", None)
        digest = fingerprint(clean)

        def begin(db):
            old = db.execute(
                "SELECT request_hash FROM turns WHERE id=?", (clean["turn_id"],)
            ).fetchone()
            if old:
                if old[0] != digest:
                    raise Conflict("turn ID reused with a different request")
                return self._turn(db, clean["turn_id"]), False
            branch = self._branch(db, clean["branch_id"])
            if branch["conversation_id"] != clean["conversation_id"]:
                raise ValueError("branch belongs to another conversation")
            conversation = self._live(db, clean["conversation_id"])
            workspace = clean.get("workspace")
            if workspace is not None:
                if conversation["workspace"] not in (None, workspace):
                    raise Conflict("conversation workspace cannot change")
                db.execute(
                    "UPDATE conversations SET workspace=? WHERE id=?",
                    (workspace, clean["conversation_id"]),
                )
            revision = clean["expected_revision"]
            if "from_message_id" in clean:
                # The message itself says what the turn follows.
                branch = self._branch_at(db, branch, clean["from_message_id"] or None)
                revision = branch["revision"]
            if revision != branch["revision"]:
                raise Conflict("stale branch revision")
            if db.execute(
                "SELECT 1 FROM turns WHERE branch_id=? AND status='running'",
                (branch["id"],),
            ).fetchone():
                raise Conflict("branch already has an active turn")
            head = branch["head_id"]
            parent = head
            if clean.get("mode") == "regenerate":
                existing = db.execute(
                    "SELECT role,parent_id FROM messages WHERE id=?", (head,)
                ).fetchone()
                if existing is None or existing["role"] != "user":
                    raise ValueError("regeneration requires a branch at a user message")
                parent = existing["parent_id"]
            else:
                text = clean.get("text", "")
                if not text.strip() and not clean.get("attachment_ids"):
                    raise ValueError("empty prompt")
                for row in clean.get("earlier", []):
                    head = self._insert(
                        db,
                        branch["conversation_id"],
                        head,
                        row["role"],
                        self._typed_parts(db, branch["conversation_id"], row),
                    )
                parent = head
                parts = self._typed_parts(db, branch["conversation_id"], clean)
                head = self._insert(
                    db, branch["conversation_id"], head, "user", parts, clean["turn_id"]
                )
                self._advance(db, branch["id"], revision, head)
                revision += 1
            settings = {
                key: clean[key]
                for key in (
                    "inference_url",
                    "model",
                    "thinking",
                    "max_tokens",
                    "temperature",
                    "context_tokens",
                    "local_search",
                )
                if key in clean
            }
            if any(row.get("local_only") for row in clean.get("earlier", [])):
                settings["local_rows"] = True
            db.execute(
                "INSERT INTO turns(id,conversation_id,branch_id,input_id,revision,request_hash,status,settings,created_at) VALUES(?,?,?,?,?,?,'running',?,?)",
                (
                    clean["turn_id"],
                    branch["conversation_id"],
                    branch["id"],
                    head,
                    revision,
                    digest,
                    encode(settings),
                    now(),
                ),
            )
            self._event(
                db,
                clean["turn_id"],
                {
                    "type": "turn.started",
                    "message_id": head,
                    "parent_message_id": parent,
                    "branch_id": branch["id"],
                    "model": clean.get("model", ""),
                    "thinking": clean.get("thinking", False),
                },
            )
            db.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?",
                (now(), branch["conversation_id"]),
            )
            return self._turn(db, clean["turn_id"]), True

        return await self.writer.call(begin)

    async def get_turn(self, turn_id):
        def get(db):
            turn = self._turn(db, turn_id)
            self._live(db, turn["conversation_id"])
            return turn

        return await self.writer.call(get)

    async def append_event(self, turn_id, payload):
        if payload["type"] in {"turn.started", "turn.terminal"}:
            raise ValueError("lifecycle events require their atomic store operation")

        def append(db):
            if self._turn(db, turn_id)["status"] != "running":
                raise Conflict("turn already ended")
            return self._event(db, turn_id, payload)

        return await self.writer.call(
            append, immediate=payload["type"] not in {"text.delta", "reasoning.delta"}
        )

    async def replay_events(self, turn_id, after=0):
        def replay(db):
            turn = self._turn(db, turn_id)
            self._live(db, turn["conversation_id"])
            return [
                {
                    "wire_version": 1,
                    "turn_id": turn_id,
                    "seq": r["seq"],
                    "event": {"type": r["type"], **json.loads(r["payload"])},
                }
                for r in db.execute(
                    "SELECT * FROM events WHERE turn_id=? AND seq>? ORDER BY seq",
                    (turn_id, after),
                )
            ]

        return await self.writer.call(replay)

    def _finish(
        self,
        db,
        turn_id,
        outcome,
        parts,
        usage,
        error_code,
        messages,
        execution_metrics=None,
    ):
        turn = self._turn(db, turn_id)
        if turn["status"] != "running":
            row = db.execute(
                "SELECT * FROM events WHERE turn_id=? AND type='turn.terminal'",
                (turn_id,),
            ).fetchone()
            return {
                "wire_version": 1,
                "turn_id": turn_id,
                "seq": row["seq"],
                "event": {"type": row["type"], **json.loads(row["payload"])},
            }
        if outcome not in {"completed", "cancelled", "error"}:
            raise ValueError("invalid terminal outcome")
        final_id = None
        if outcome == "completed" or messages:
            sequence = (
                messages
                if messages is not None
                else [{"role": "assistant", "parts": parts}]
            )
            if (
                not sequence
                or sequence[-1]["role"] != "assistant"
                or not any(
                    p.get("type") == "text" and p.get("text", "").strip()
                    for p in sequence[-1]["parts"]
                )
            ):
                raise ValueError("completed turn requires nonempty final visible text")
            # Validate the whole tool round before admitting any immutable row.
            pending = {}
            seen = set()
            for message in sequence:
                for part in clean_parts(message["parts"]):
                    if part["type"] == "tool_call":
                        if message["role"] != "assistant" or part["call_id"] in seen:
                            raise ValueError("invalid or duplicate tool call")
                        seen.add(part["call_id"])
                        pending[part["call_id"]] = part["name"]
                    elif part["type"] == "tool_result":
                        if (
                            message["role"] != "tool"
                            or pending.pop(part["call_id"], None) != part["name"]
                        ):
                            raise ValueError("orphaned tool result")
                    elif message["role"] == "tool":
                        raise ValueError("tool messages require tool result parts")
            if pending:
                raise ValueError("incomplete tool round")
            branch = self._branch(db, turn["branch_id"])
            head = branch["head_id"]
            for message in sequence:
                if message["role"] not in {"assistant", "tool"}:
                    raise ValueError("only model output can complete a turn")
                head = self._insert(
                    db,
                    turn["conversation_id"],
                    head,
                    message["role"],
                    message["parts"],
                    turn_id,
                )
            final_id = head
            self._advance(db, turn["branch_id"], branch["revision"], head)
        if outcome == "completed" and final_id and execution_metrics is not None:
            from ..execution_metrics import GenerationMetrics

            metrics = GenerationMetrics.model_validate(execution_metrics).model_dump(
                exclude_none=True
            )
            db.execute(
                "INSERT OR REPLACE INTO metadata(key,value) VALUES(?,?)",
                (
                    "execution_turn:" + turn_id,
                    encode(
                        {"turn_id": turn_id, "message_id": final_id, "metrics": metrics}
                    ),
                ),
            )
        self._finish_subruns(db, turn_id, outcome)
        self._interrupt_operations(db, turn_id)
        usage = clean_usage(usage)
        db.execute(
            "UPDATE turns SET status=?,final_message_id=?,usage=?,error_code=? WHERE id=?",
            (outcome, final_id, encode(usage), error_code, turn_id),
        )
        db.execute(
            "UPDATE conversations SET updated_at=? WHERE id=?",
            (now(), turn["conversation_id"]),
        )
        return self._event(
            db,
            turn_id,
            {
                "type": "turn.terminal",
                "outcome": outcome,
                "final_message_id": final_id,
                "usage": usage,
                "error_code": error_code,
            },
        )

    async def save_summary(
        self, branch_id, text, covers_through, *, expected_revision=None, turn_id=None
    ):
        """Append an immutable checkpoint; retain the complete original branch path."""

        def save(db):
            branch = self._branch(db, branch_id)
            if (
                expected_revision is not None
                and branch["revision"] != expected_revision
            ):
                raise Conflict("stale branch revision")
            running = db.execute(
                "SELECT id FROM turns WHERE branch_id=? AND status='running'",
                (branch_id,),
            ).fetchone()
            if (running and running[0] != turn_id) or (turn_id and not running):
                raise Conflict("branch is busy")
            path = self._path(db, branch["conversation_id"], branch["head_id"])
            if covers_through not in {m["id"] for m in path}:
                raise ValueError("summary must cover a message on this branch")
            head = self._insert(
                db,
                branch["conversation_id"],
                branch["head_id"],
                "system",
                [
                    {
                        "type": "text",
                        "text": text,
                        "summary": True,
                        "covers_through": covers_through,
                    }
                ],
            )
            self._advance(db, branch_id, branch["revision"], head)
            if running:
                # Checkpoint is an owner-authorized branch advance; preserve the
                # action dispatch fence for the same still-running turn.
                db.execute(
                    "UPDATE turns SET revision=? WHERE id=?",
                    (branch["revision"] + 1, turn_id),
                )
            self._changed(db)
            return self._branch(db, branch_id)

        return await self.writer.call(save)

    async def finish_turn(
        self,
        turn_id,
        outcome,
        parts=None,
        usage=None,
        error_code=None,
        messages=None,
        execution_metrics=None,
    ):
        return await self.writer.call(
            lambda db: self._finish(
                db,
                turn_id,
                outcome,
                parts or [],
                usage or {},
                error_code,
                messages,
                execution_metrics,
            )
        )

    async def execution_metrics(self, conversation_id, turn_id):
        def read(db):
            self._live(db, conversation_id)
            turn = self._turn(db, turn_id)
            if turn["conversation_id"] != conversation_id:
                raise ValueError("turn does not belong to conversation")
            if turn["status"] != "completed":
                return None
            row = db.execute(
                "SELECT value FROM metadata WHERE key=?", ("execution_turn:" + turn_id,)
            ).fetchone()
            if row is None:
                return None
            saved = json.loads(row[0])
            return saved if saved["message_id"] == turn["final_message_id"] else None

        return await self.writer.call(read)

    async def recover_interrupted(self):
        def recover(db):
            self._interrupt_operations(db)
            turns = db.execute("SELECT id FROM turns WHERE status='running'").fetchall()
            return [
                self._finish(db, t[0], "error", [], {}, "owner_restarted", None)
                for t in turns
            ]

        return await self.writer.call(recover)

    async def edit(self, branch_id, message_id, text, operation_id):
        return await self._fork(
            branch_id, operation_id, message_id=message_id, text=text
        )

    async def regenerate(self, branch_id, operation_id):
        return await self._fork(branch_id, operation_id)

    async def _fork(self, branch_id, operation_id, message_id=None, text=None):
        digest = fingerprint([branch_id, message_id, text])

        def fork(db):
            old = db.execute(
                "SELECT * FROM operations WHERE id=?", (operation_id,)
            ).fetchone()
            if old:
                if old["request_hash"] != digest:
                    raise Conflict("operation ID reused with a different request")
                return self._branch(db, old["branch_id"])
            branch = self._branch(db, branch_id)
            path = self._path(db, branch["conversation_id"], branch["head_id"])
            target = (
                next((m for m in path if m["id"] == message_id), None)
                if message_id
                else next((m for m in reversed(path) if m["role"] == "user"), None)
            )
            if target is None or target["role"] != "user":
                raise ValueError("a user message on the selected branch is required")
            head = target["id"]
            if text is not None:
                if not text.strip():
                    raise ValueError("empty edit")
                parts = [{"type": "text", "text": text}] + [
                    p for p in target["parts"] if p["type"] == "attachment"
                ]
                head = self._insert(
                    db, branch["conversation_id"], target["parent_id"], "user", parts
                )
            self._changed(db)
            bid = uid()
            db.execute(
                "INSERT INTO branches(id,conversation_id,head_id,created_at,fresh_approval) VALUES(?,?,?,?,1)",
                (bid, branch["conversation_id"], head, now()),
            )
            db.execute(
                "INSERT INTO operations VALUES(?,?,?)", (operation_id, digest, bid)
            )
            return self._branch(db, bid)

        return await self.writer.call(fork)

    async def put_attachment(self, conversation_id, name, content, mime="text/plain"):
        if mime == "text/plain":
            if len(content) > MAX_ATTACHMENT_BYTES:
                raise ValueError("attachment exceeds 20 MiB")
            content.decode("utf-8", errors="strict")
            if b"\x00" in content:
                raise ValueError("attachment must be UTF-8 text")
        elif (
            mime not in {"image/png", "image/jpeg", "image/webp", "image/gif"}
            or len(content) > MAX_ATTACHMENT_BYTES
        ):
            raise ValueError("invalid image attachment")
        digest = hashlib.sha256(content).hexdigest()
        name = Path(name).name[:200] or "attachment.txt"

        return await self.writer.call(
            lambda db: self._put_attachment(
                db, conversation_id, name, content, mime, digest
            )
        )

    def _put_attachment(self, db, conversation_id, name, content, mime, digest):
        self._live(db, conversation_id)
        name = Path(name).name[:200] or "attachment.txt"
        target = self.blob_dir / digest
        if self.temporary:
            self.blobs[digest] = content
        elif not target.exists():
            atomic_write(target, content)
        attachment = {
            "id": uid(),
            "conversation_id": conversation_id,
            "digest": digest,
            "name": name,
            "size": len(content),
            "created_at": now(),
            "mime": mime,
        }
        db.execute(
            "INSERT INTO attachments VALUES(?,?,?,?,?,?,?)",
            tuple(attachment.values()),
        )
        return attachment

    async def save_grounding(self, turn_id, context):
        """Freeze one admitted catalogue and source receipts in the existing journal."""
        from ..folder_chat import source_title

        def save(db):
            turn = self._turn(db, turn_id)
            self._live(db, turn["conversation_id"])
            if turn["status"] != "running":
                raise Conflict("turn already ended")
            settings = turn["settings"]
            if "grounding" in settings:
                return settings["grounding"]
            saved = json.loads(encode(context))
            for source in saved["metadata"]["sources"]:
                content = source["text"].encode("utf-8")
                if len(content) > 16 * 1024 or b"\x00" in content:
                    raise ValueError("invalid grounded source")
                attachment = self._put_attachment(
                    db,
                    turn["conversation_id"],
                    source["title"],
                    content,
                    "text/plain",
                    hashlib.sha256(content).hexdigest(),
                )
                self._event(
                    db,
                    turn_id,
                    {
                        "type": "source",
                        "source_id": f"local-search:{turn_id}:{source['id']}",
                        "call_id": f"local-search:{turn_id}",
                        "title": source_title(source),
                        "attachment_id": attachment["id"],
                        "url": None,
                    },
                )
            settings["grounding"] = saved
            db.execute(
                "UPDATE turns SET settings=? WHERE id=?", (encode(settings), turn_id)
            )
            return saved

        return await self.writer.call(save)

    async def set_folder_scope(self, conversation_id, scope):
        """Conversation preferences reuse the existing owner metadata lifecycle."""

        def save(db):
            self._live(db, conversation_id)
            key = "folder-scope:" + conversation_id
            if scope is None:
                db.execute("DELETE FROM metadata WHERE key=?", (key,))
            else:
                db.execute(
                    "INSERT OR REPLACE INTO metadata(key,value) VALUES(?,?)",
                    (key, encode(scope)),
                )
            self._changed(db)

        await self.writer.call(save)

    async def asked_folders(self, conversation_id) -> bool:
        """Whether any answer here was ever written from selected folders."""

        def read(db):
            return (
                db.execute(
                    "SELECT 1 FROM turns WHERE conversation_id=? AND COALESCE(json_extract(settings,'$.local_search'),json_extract(settings,'$.local_rows')) IS NOT NULL LIMIT 1",
                    (conversation_id,),
                ).fetchone()
                is not None
            )

        return bool(await self.writer.call(read))

    async def used_connectors(self, conversation_id) -> bool:
        """Whether a connector was ever asked for something here."""

        def read(db):
            return (
                db.execute(
                    "SELECT 1 FROM action_operations WHERE conversation_id=? AND risk='connector' LIMIT 1",
                    (conversation_id,),
                ).fetchone()
                is not None
            )

        return bool(await self.writer.call(read))

    async def has_attachments(self, conversation_id) -> bool:
        """Whether a file was ever added here."""

        def read(db):
            return (
                db.execute(
                    "SELECT 1 FROM attachments WHERE conversation_id=? LIMIT 1",
                    (conversation_id,),
                ).fetchone()
                is not None
            )

        return bool(await self.writer.call(read))

    async def preview_attachment(self, conversation_id, attachment_id):
        """Bounded read of the saved excerpt, with the existing ownership check."""

        def read(db):
            self._live(db, conversation_id)
            row = db.execute(
                "SELECT * FROM attachments WHERE id=? AND conversation_id=?",
                (attachment_id, conversation_id),
            ).fetchone()
            if row is None:
                raise KeyError("attachment not authorized")
            if row["mime"] != "text/plain":
                raise ValueError("not a text snapshot")
            text = self._attachment_bytes(row).decode("utf-8")
            return {
                "id": row["id"],
                "name": row["name"],
                "text": text[:65536],
                "truncated": len(text) > 65536,
            }

        return await self.writer.call(read)

    async def read_attachment(
        self, conversation_id, attachment_id, offset=0, limit=16384
    ):
        if offset < 0 or not 1 <= limit <= 65536:
            raise ValueError("invalid attachment range")
        text = await self.attachment_text(conversation_id, attachment_id)
        return text[offset : offset + limit]

    async def attachment_text(self, conversation_id, attachment_id):
        def read(db):
            self._live(db, conversation_id)
            row = db.execute(
                "SELECT * FROM attachments WHERE id=? AND conversation_id=?",
                (attachment_id, conversation_id),
            ).fetchone()
            if row is None:
                raise KeyError("attachment not authorized")
            if row["mime"] != "text/plain":
                raise ValueError("image attachment cannot be read as text")
            return self._attachment_bytes(row).decode("utf-8")

        return await self.writer.call(read)

    def _attachment_bytes(self, row):
        content = (
            self.blobs[row["digest"]]
            if self.temporary
            else (self.blob_dir / row["digest"]).read_bytes()
        )
        if hashlib.sha256(content).hexdigest() != row["digest"]:
            raise ValueError("attachment integrity check failed")
        return content

    async def attachment_metadata(self, conversation_id, attachment_id):
        def read(db):
            self._live(db, conversation_id)
            row = db.execute(
                "SELECT mime, name FROM attachments WHERE id=? AND conversation_id=?",
                (attachment_id, conversation_id),
            ).fetchone()
            if row is None:
                raise KeyError("attachment not authorized")
            return row["mime"], row["name"]

        return await self.writer.call(read)

    async def read_attachment_bytes(self, conversation_id, attachment_id):
        def read(db):
            self._live(db, conversation_id)
            row = db.execute(
                "SELECT * FROM attachments WHERE id=? AND conversation_id=?",
                (attachment_id, conversation_id),
            ).fetchone()
            if row is None:
                raise KeyError("attachment not authorized")
            return row["mime"], self._attachment_bytes(row)

        return await self.writer.call(read)
