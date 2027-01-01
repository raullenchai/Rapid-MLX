"""Background turn ownership, model execution, and durable event publication."""

from __future__ import annotations

import asyncio
import locale
import logging
import os
import re
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import (
    IncompleteToolCall,
    ModelHTTPError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.tools import DeferredToolRequests
from pydantic_ai.usage import RunUsage, UsageLimits

from rapid_mlx.api.models import LocalSearchGroundingRequest

from .cloud import cloud_error_code, is_cloud, local_error_code
from .context import (
    ContextManager,
    ContextSynthesisUnavailableError,
    RuntimeNoticePart,
    context_event,
)
from .documents import openings
from .events import Envelope
from .execution_metrics import final_generation_metrics
from .history import _project_messages
from .model_client import ModelClients, turn_endpoint
from .presentation import ToolPresentation
from .tools import TurnDeps, available_tools, toolset, turn_result_byte_limit
from .tools.action_tools import ActionTools
from .tools.web import WebTools

logger = logging.getLogger(__name__)
_TRUNCATED_CALL = object()


class ImageCapabilityError(Exception):
    def __init__(self, code, message):
        self.code, self.message = code, message
        super().__init__(message)


class _SynthesisRequiredError(Exception):
    """Stop before inference when context preparation ends the tool phase."""


def _localized(text, zh, en):
    return zh if re.search(r"[\u3400-\u9fff]", text) else en


class _AttemptError(Exception):
    """Carry completed work out of an unsuccessful agent run without logging inputs."""

    def __init__(self, error, messages, usage):
        super().__init__(type(error).__name__)
        self.error, self.messages, self.usage = error, messages, usage


class EarlierMessage(BaseModel):
    """A row the client shows that the owner has not stored."""

    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    text: str = Field(default="", max_length=262144)
    attachment_ids: list[str] = Field(default_factory=list, max_length=32)
    # Written from files that stay on this Mac.
    local_only: bool = False

    @model_validator(mode="after")
    def not_empty(self):
        if not self.text.strip() and not self.attachment_ids:
            raise ValueError("an earlier message needs content")
        if self.role == "assistant" and self.attachment_ids:
            raise ValueError("only user messages carry attachments")
        return self


class TurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    v: Literal[1] = 1
    turn_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    conversation_id: str
    workspace: str | None = Field(default=None, max_length=4096)
    branch_id: str
    expected_revision: int = Field(ge=0)
    text: str = Field(default="", max_length=262144)
    attachment_ids: list[str] = Field(default_factory=list, max_length=32)
    inference_url: str
    model: str = Field(min_length=1, max_length=512)
    surface: Literal["desktop", "cli", "plain"] = "desktop"
    thinking: bool = False
    action_tools: bool = True
    approvals: Literal["default", "always"] = "default"
    # Built-in tools the person turned off.
    disabled_tools: list[str] = Field(default_factory=list, max_length=64)
    # Show the person each address before the model opens it.
    ask_before_fetch: bool = False
    # The search service chosen in Settings; its key is used once and not stored.
    web_search_provider: Literal["keenable", "parallel", "tavily", "brave"] | None = (
        None
    )
    web_search_api_key: SecretStr | None = Field(default=None, exclude=True)
    # Connector tools the person turned on, and those that need no question.
    connector_tools: list[str] = Field(default_factory=list, max_length=512)
    approved_connector_tools: list[str] = Field(default_factory=list, max_length=512)
    temperature: float = Field(default=0.7, ge=0, le=2, allow_inf_nan=False)
    top_p: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    repetition_penalty: float | None = Field(
        default=None, ge=0.5, le=2, allow_inf_nan=False
    )
    # What the user asked for in Settings, this chat, or saved memory.
    instructions: str = Field(default="", max_length=65536)
    # Cloud models only: the service names the effort each of them should use.
    reasoning_effort: str | None = Field(default=None, pattern=r"^[a-z]{1,16}$")
    max_tokens: int = Field(default=32768, ge=1, le=32768)
    context_tokens: int = Field(default=32768, ge=512, le=131072)
    mode: Literal["append", "regenerate"] = "append"
    # Follow this message instead of the end of the branch; "" is the start of
    # the chat. Editing, asking again and switching answers all come down to it.
    from_message_id: str | None = Field(default=None, max_length=80)
    # Rows between that message and this question which the owner never saw: a
    # chat begun before the harness, or the part of an answer that was stopped.
    earlier: list[EarlierMessage] = Field(default_factory=list, max_length=4096)
    inference_api_key: SecretStr | None = Field(default=None, exclude=True)
    local_search: LocalSearchGroundingRequest | None = None

    @model_validator(mode="after")
    def folder_qa(self):
        if self.earlier and self.mode == "regenerate":
            raise ValueError("a question asked again already has its history")
        if is_cloud(self.inference_url):
            if self.local_search is not None:
                raise ValueError("folder chat only runs on this Mac")
            if self.inference_api_key is None:
                raise ValueError("a cloud turn requires its key")
        if self.local_search is not None:
            if self.attachment_ids or (
                self.mode != "regenerate"
                and (not self.text.strip() or len(self.text) > 8192)
            ):
                raise ValueError(
                    "folder chat requires a text-only question of 1–8192 characters"
                )
        return self

    @field_validator("inference_url")
    @classmethod
    def local_endpoint(cls, value: str) -> str:
        return turn_endpoint(value)


# Re-exported for callers that share the chat identity.
from .prompts import BASE_INSTRUCTIONS as BASE_INSTRUCTIONS
from .prompts import FINAL_ANSWER_NOTE, build_instructions


def turn_clock(timestamp: datetime | None = None) -> str:
    """Local clock goes beside the user turn, after the stable system/tool prefix."""
    now = (timestamp or datetime.now().astimezone()).astimezone()
    zone: str | None = os.environ.get("TZ", "")
    if not zone:
        target = str(Path("/etc/localtime").resolve())
        zone = target.split("zoneinfo/")[-1] if "zoneinfo/" in target else now.tzname()
    language = locale.getlocale()[0] or "unknown"
    return (
        f"[Local time: {now:%A %Y-%m-%d %H:%M %Z} (UTC{now:%z}); "
        f"timezone: {zone}; locale: {language} (not a precise location).]"
    )


def _dated_history(messages):
    result = []
    for message in messages:
        parts = list(message.parts)
        for index, part in enumerate(parts):
            if isinstance(part, UserPromptPart):
                if isinstance(part.content, str):
                    content = f"{turn_clock(part.timestamp)}\n{part.content}"
                else:
                    content = [turn_clock(part.timestamp), *part.content]
                parts[index] = replace(part, content=content)
                break
        result.append(replace(message, parts=parts))
    return result


def latest_prompt(history):
    return next(
        (
            p.content
            if isinstance(p.content, str)
            else " ".join(item for item in p.content if isinstance(item, str))
            for m in reversed(history)
            for p in m.parts
            if isinstance(p, UserPromptPart)
        ),
        "",
    )


class BoundedHistory(AbstractCapability[TurnDeps]):
    async def before_model_request(self, ctx, request_context):
        if ctx.deps.prepare_context:
            had_tools = bool(request_context.model_request_parameters.function_tools)
            prepared = await ctx.deps.prepare_context(ctx, request_context)
            if (
                had_tools
                and ctx.deps.result_budget_exhausted
                and not prepared.model_request_parameters.function_tools
            ):
                # Context hooks run inside stream setup, after the outer budget
                # check. Start the summary agent before any generation with the
                # now-stale action instructions can occur.
                raise _SynthesisRequiredError()
            return prepared
        from .context import prepare_helper_context

        return await prepare_helper_context(ctx, request_context)


async def _stays_local(store, conversation: dict) -> None:
    """Refuse a chat whose history may quote files never sent anywhere."""
    if conversation["workspace"] is not None:
        raise ValueError("a chat with a work folder stays on this Mac")
    if conversation.get("local_search") or await store.asked_folders(
        conversation["id"]
    ):
        raise ValueError("a chat about a folder stays on this Mac")
    if await store.used_connectors(conversation["id"]):
        raise ValueError("a chat that used a connector stays on this Mac")
    # Documents are part of the prompt, so no tool call would show them leaving.
    if await store.has_attachments(conversation["id"]):
        raise ValueError("a chat with attached files stays on this Mac")


def _model_settings(request: TurnRequest) -> dict:
    """Sampling the client chose; an omitted knob keeps the server's default."""
    if is_cloud(request.inference_url):
        # Several cloud models refuse sampling knobs, so only send what the
        # service itself asked for.
        cloud: dict = {"max_tokens": request.max_tokens}
        if request.reasoning_effort:
            cloud["extra_body"] = {"reasoning_effort": request.reasoning_effort}
        return cloud
    extra: dict = {"chat_template_kwargs": {"enable_thinking": request.thinking}}
    if request.repetition_penalty is not None:
        extra["repetition_penalty"] = request.repetition_penalty
    settings: dict = {
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "extra_body": extra,
    }
    if request.top_p is not None:
        settings["top_p"] = request.top_p
    return settings


# Longer than a slow Mac needs for these few thousand tokens.
OPENING_WAIT = 30


def _opening(request: TurnRequest) -> tuple:
    """What decides the text and tools a new chat on this Mac begins with."""
    return (
        request.inference_url,
        request.model,
        request.surface,
        request.thinking,
        request.action_tools,
        frozenset(request.disabled_tools),
        frozenset(request.connector_tools),
        request.instructions.strip(),
        request.local_search is None,
    )


def chat_instructions(ctx: RunContext[TurnDeps]) -> str:
    return build_instructions(ctx.deps, available_tools(ctx.deps))


def synthesis_instructions(ctx: RunContext[TurnDeps]) -> str:
    instructions = build_instructions(ctx.deps, set(), synthesis=True)
    if ctx.deps.result_budget_exhausted:
        # Adapted summary request; see LICENSE-PROMPTS. Keep this in the system
        # instructions so the human's language remains the conversation language.
        instructions += (
            "\n\nYou've reached the tool budget for this turn. Please provide a final response "
            "summarizing what you've found and accomplished so far, without calling any more tools. "
            "Distinguish completed work, verified results, and what remains unfinished. "
            "Use the user's language."
        )
    return instructions


def chat_agent(instructions, *, tools=True):
    return Agent(
        deps_type=TurnDeps,
        instructions=instructions,
        toolsets=[toolset()] if tools else [],
        output_type=[str, DeferredToolRequests] if tools else str,
        capabilities=[BoundedHistory()],
        # A call is checked before its tool runs, so telling the model what was
        # wrong and letting it call again repeats no action. Small models often
        # invent an argument. Empty answers have their own recovery below.
        retries={"tools": 2, "output": 0},
    )


class Runtime:
    def __init__(
        self,
        store,
        *,
        model: Model | None = None,
        web_tools: WebTools | None = None,
        web_enabled: bool | None = None,
        usage_limits: UsageLimits | None = None,
    ):
        self.store = store
        self.actions = ActionTools(store)
        self.clients = ModelClients(
            cache_persist=not getattr(store, "temporary", False)
        )
        self.model_override = model
        # Parent turns have no default iteration/tool-count ceiling. Embedders
        # may supply a finite limit; result bytes and context remain bounded.
        self.usage_limits = usage_limits or UsageLimits(request_limit=None)
        from .delegation import DelegationManager

        self.delegation = DelegationManager(self)
        if web_enabled is None:
            web_enabled = os.environ.get(
                "RAPID_MLX_CHAT_WEB_TOOLS", "1"
            ).lower() not in {"0", "false", "off"}
        self.web_tools = (web_tools or WebTools()) if web_enabled else None
        self.agent = chat_agent(chat_instructions)
        self.synthesis_agent = chat_agent(synthesis_instructions, tools=False)
        # Folder history composes owner and source policies into one leading
        # system message; adding Agent instructions would create a second one.
        self.folder_agent = chat_agent(None, tools=False)
        self._presentations: dict[str, ToolPresentation] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._signals: dict[str, asyncio.Event] = {}
        # Transient reasoning can be observed live but is never replayed from disk.
        self._volatile: dict[str, dict[int, dict]] = {}
        self._submit_lock = asyncio.Lock()
        self._admissions: set[asyncio.Task] = set()
        self._cancellations: dict[str, asyncio.Task] = {}
        self._readers: dict[str, int] = {}
        self._opening: tuple[tuple, asyncio.Task] | None = None
        self._closed = False

    @property
    def active_turns(self) -> int:
        return (
            sum(not task.done() for task in self._tasks.values())
            + len(self._admissions)
            + len(self._cancellations)
            + len(self.actions.undo_tasks)
        )

    async def submit(self, request: TurnRequest) -> tuple[dict, bool]:
        if self._closed:
            raise RuntimeError("runtime_closed")
        # Admission outlives the HTTP request. Cancellation after the writer
        # commits must never leave a durable running turn without an owner.
        admission = asyncio.create_task(self._admit(request))
        self._admissions.add(admission)

        def admitted(task):
            self._admissions.discard(task)
            if not task.cancelled():
                task.exception()  # Observe detached conflicts without logging inputs.

        admission.add_done_callback(admitted)
        return await asyncio.shield(admission)

    async def _admit(self, request: TurnRequest) -> tuple[dict, bool]:
        async with self._submit_lock:
            if self._closed:
                raise RuntimeError("runtime_closed")
            try:
                await self.store.get_turn(request.turn_id)
            except KeyError:
                pass
            else:
                existing, created = await self.store.begin_turn(request.model_dump())
                return existing, created
            if is_cloud(request.inference_url):
                conversation = await self.store.get_conversation(
                    request.conversation_id
                )
                await _stays_local(self.store, conversation)
                if any(row.local_only for row in request.earlier):
                    raise ValueError("a chat about a folder stays on this Mac")
            if request.local_search is not None:
                from .folder_chat import text_history

                rows = await self.store.history(request)
                if request.mode == "regenerate":
                    latest = next(
                        (
                            index
                            for index in range(len(rows) - 1, -1, -1)
                            if rows[index]["role"] == "user"
                        ),
                        None,
                    )
                    if latest is not None:
                        rows = rows[: latest + 1]
                if request.mode != "regenerate":
                    rows = [
                        *rows,
                        {
                            "role": "user",
                            "parts": [{"type": "text", "text": request.text}],
                        },
                    ]
                text_history(rows)
            ids = request.attachment_ids
            if request.mode == "regenerate":
                rows = await self.store.history(request)
                # Regenerate replays the latest user message, even when the
                # branch ends with the assistant reply being replaced.
                replayed = next(
                    (row for row in reversed(rows) if row["role"] == "user"), None
                )
                ids = [
                    p["attachment_id"]
                    for p in (replayed or {"parts": []})["parts"]
                    if p["type"] == "attachment"
                ]
            images = []
            for aid in ids:
                mime, _ = await self.store.attachment_metadata(
                    request.conversation_id, aid
                )
                if mime.startswith("image/"):
                    images.append(aid)
            if images:
                capability = await self.clients.vision_capability(
                    request.inference_url,
                    request.model,
                    request.inference_api_key.get_secret_value()
                    if request.inference_api_key
                    else None,
                )
                if capability is not True:
                    if capability is False:
                        raise ImageCapabilityError(
                            "image_model_unsupported",
                            "The selected model can't read images. Choose a vision model or remove the image.",
                        )
                    raise ImageCapabilityError(
                        "image_capability_unknown",
                        "Could not determine whether the selected model can read images. Please retry.",
                    )
            turn, created = await self.store.begin_turn(request.model_dump())
            if created:
                request = request.model_copy(update={"branch_id": turn["branch_id"]})
                self._signals[request.turn_id] = asyncio.Event()
                self._volatile[request.turn_id] = {}
                task = asyncio.create_task(self._run(request, turn))
                self._tasks[request.turn_id] = task
                task.add_done_callback(
                    lambda done: self._turn_done(request.turn_id, done)
                )
            return turn, created

    def _release_turn(self, turn_id):
        task = self._tasks.get(turn_id)
        if not self._readers.get(turn_id) and (task is None or task.done()):
            self._signals.pop(turn_id, None)
            self._volatile.pop(turn_id, None)
            self._readers.pop(turn_id, None)
            self._presentations.pop(turn_id, None)

    def _turn_done(self, turn_id, task):
        self._tasks.pop(turn_id, None)
        signal = self._signals.get(turn_id)
        if signal:
            signal.set()
        if not task.cancelled():
            task.exception()
        self._release_turn(turn_id)

    async def _emit(self, turn_id: str, event: dict) -> dict:
        presenter = self._presentations.setdefault(turn_id, ToolPresentation())
        operation = None
        op_id = (
            event.get("args", {}).get("op_id")
            if event["type"] == "tool.started"
            else None
        )
        if op_id:
            operation = await self.store.get_operation(op_id)
        event = presenter.event(event, operation=operation)
        envelope: dict = await self.store.append_event(turn_id, event)
        # Validate before publication, including store-produced sequencing.
        Envelope.model_validate(envelope)
        if event["type"] == "reasoning.delta":
            volatile = self._volatile.setdefault(turn_id, {})
            # Bound volatile memory independently of the durable event journal.
            if len(volatile) >= 4096:
                volatile.pop(next(iter(volatile)))
            volatile[envelope["seq"]] = {**envelope, "event": event}
        self._signals.setdefault(turn_id, asyncio.Event()).set()
        return envelope

    async def events(self, turn_id: str, after_seq: int = 0):
        task = self._tasks.get(turn_id)
        live = task is not None and not task.done()
        self._readers[turn_id] = self._readers.get(turn_id, 0) + 1
        try:
            async for envelope in self._events(turn_id, after_seq, live):
                yield envelope
        finally:
            self._readers[turn_id] -= 1
            self._release_turn(turn_id)

    def _observed_event(self, turn_id, envelope, live):
        if live:
            return self._volatile.get(turn_id, {}).get(envelope["seq"], envelope)
        return envelope

    async def _events(self, turn_id, after_seq, live):
        signal = self._signals.setdefault(turn_id, asyncio.Event())
        while True:
            signal.clear()
            events = await self.store.replay_events(turn_id, after_seq)
            for envelope in events:
                after_seq = envelope["seq"]
                yield self._observed_event(turn_id, envelope, live)
                if envelope["event"]["type"] == "turn.terminal":
                    return
            turn = await self.store.get_turn(turn_id)
            if turn["status"] != "running":
                # A terminal may have committed between the replay and status reads.
                for envelope in await self.store.replay_events(turn_id, after_seq):
                    yield self._observed_event(turn_id, envelope, live)
                return
            try:
                await asyncio.wait_for(signal.wait(), 10)
            except asyncio.TimeoutError:
                yield None  # Transport heartbeat; never an event/cursor.

    async def cancel(self, turn_id: str):
        # Stop owns cleanup independently of the requesting connection. In
        # particular a second disconnected Stop must not interrupt stream close.
        operation = self._cancellations.get(turn_id)
        if operation is None:
            operation = asyncio.create_task(self._cancel(turn_id))
            self._cancellations[turn_id] = operation

            def finished(task):
                self._cancellations.pop(turn_id, None)
                if not task.cancelled():
                    task.exception()

            operation.add_done_callback(finished)
        return await asyncio.shield(operation)

    async def _cancel(self, turn_id: str):
        await self.store.get_turn(turn_id)
        task = self._tasks.get(turn_id)
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            # Cancellation can arrive before the task executes its first instruction.
            await self.store.finish_turn(turn_id, "cancelled")
            signal = self._signals.get(turn_id)
            if signal:
                signal.set()
        return await self.store.get_turn(turn_id)

    async def close(self):
        self._closed = True
        await asyncio.gather(*self._admissions, return_exceptions=True)
        await asyncio.gather(*self._cancellations.values(), return_exceptions=True)
        if self._opening is not None:
            self._opening[1].cancel()
            await asyncio.wait({self._opening[1]})
        active = dict(self._tasks)
        tasks = [task for task in active.values() if not task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for turn_id in active:
            await self.store.finish_turn(turn_id, "cancelled")
            signal = self._signals.get(turn_id)
            if signal:
                signal.set()
        await self.delegation.close()
        await self.actions.close()
        await self.clients.close()
        self._volatile.clear()

    def prepare(self, request: TurnRequest) -> None:
        """Let a model that was just loaded read what every chat begins with.

        The server keeps what it has read, so the first question then waits for
        its own words only. Nothing is stored: no chat exists yet.
        """
        if is_cloud(request.inference_url) or request.local_search is not None:
            raise ValueError("only a chat on this Mac can be prepared")
        opening = _opening(request)
        if self._closed or self.active_turns:
            return  # The turn that is running reads the same text.
        if self._opening is not None and not self._opening[1].done():
            if self._opening[0] == opening:
                return
            self._opening[1].cancel()
        self._opening = (opening, asyncio.create_task(self._read_opening(request)))

    async def _read_opening(self, request):
        try:
            manager = await self._context_manager(request, started=False)
            async with self.agent.run_stream(
                "Hi",
                deps=manager.deps,
                model=manager.model,
                model_settings={**_model_settings(request), "max_tokens": 1},
                usage_limits=UsageLimits(request_limit=1, tool_calls_limit=0),
            ) as reading:
                await reading.get_output()
        except Exception as error:
            # One token is often no answer at all; the text has been read.
            logger.debug("Chat opening: %s", type(error).__name__)

    async def _opening_read(self, request):
        """Wait for the same text instead of reading it twice at once."""
        if self._opening is None or is_cloud(request.inference_url):
            return
        opening, task = self._opening
        if opening == _opening(request):
            await asyncio.wait({task}, timeout=OPENING_WAIT)
        # Other text, or a server that never finished: the question goes ahead.
        task.cancel()

    async def _context_manager(self, request, *, running=False, started=True):
        rows, conversation = [], {"workspace": None}
        if started:
            rows = await self.store.branch_messages(request.branch_id)
            conversation = await self.store.get_conversation(
                request.conversation_id, request.branch_id
            )
        attachments = {}
        current_id = next(
            (row["id"] for row in reversed(rows) if row["role"] == "user"), None
        )
        for row in rows:
            texts = {}
            for part in row["parts"]:
                if part["type"] == "attachment":
                    aid = part["attachment_id"]
                    mime, _ = await self.store.attachment_metadata(
                        request.conversation_id, aid
                    )
                    if row["id"] == current_id and mime.startswith("image/"):
                        attachments[aid] = await self.store.read_attachment_bytes(
                            request.conversation_id, aid
                        )
                    elif mime.startswith("image/"):
                        attachments.setdefault(aid, (mime, None))
                    else:
                        texts[aid] = (
                            mime,
                            await self.store.attachment_text(
                                request.conversation_id, aid
                            ),
                        )
            shown = openings(
                [text for _, text in texts.values()], request.context_tokens
            )
            for (aid, (mime, text)), start in zip(texts.items(), shown, strict=True):
                attachments[aid] = (mime, (start, len(text)))
        # A cloud model gets no tool that reads or changes this Mac.
        cloud = is_cloud(request.inference_url)
        if cloud:
            await _stays_local(self.store, conversation)
        web = self.web_tools
        if web is not None and request.web_search_provider:
            web = web.choosing(
                request.web_search_provider,
                request.web_search_api_key.get_secret_value()
                if request.web_search_api_key
                else "",
            )
        deps = TurnDeps(
            self.store,
            request.conversation_id,
            frozenset(
                p["attachment_id"]
                for row in rows
                for p in row["parts"]
                if p["type"] == "attachment"
                and not attachments[p["attachment_id"]][0].startswith("image/")
            ),
            lambda event: self._emit(request.turn_id, event),
            workspace=None if cloud else conversation.get("workspace"),
            model=request.model,
            surface=request.surface,
            web=web,
            action_tools=request.action_tools and not cloud,
            # Helpers ask at the same time; the service reserves cost per request.
            delegation=None if cloud else self.delegation,
            turn_id=request.turn_id if running else "",
            actions=self.actions if running else None,
            approvals_always=request.approvals == "always",
            user_instructions=request.instructions.strip(),
            usage_limits=self.usage_limits,
            disabled_tools=frozenset(request.disabled_tools),
            ask_before_fetch=request.ask_before_fetch,
        )
        if request.connector_tools and not cloud and request.local_search is None:
            deps.connector_client = self.clients.connectors(
                request.inference_url,
                request.inference_api_key.get_secret_value()
                if request.inference_api_key
                else None,
            )
            deps.connectors = await deps.connector_client.load(
                set(request.connector_tools), set(request.approved_connector_tools)
            )
        model = self.model_override or self.clients.model(
            request.inference_url,
            request.model,
            (
                request.inference_api_key.get_secret_value()
                if request.inference_api_key
                else None
            ),
        )
        manager = ContextManager(self, request, deps, rows, model)
        manager.attachments = attachments
        return manager

    async def context_info(self, request):
        manager = await self._context_manager(request)
        # Build exactly the exposed function schema and dynamic instructions.
        from types import SimpleNamespace

        from pydantic_ai.models import ModelRequestParameters
        from pydantic_ai.tools import Tool

        from .tools import REGISTRY
        from .tools.connectors import connector_tools

        names = available_tools(manager.deps)
        definitions = [
            Tool(spec.function, name=spec.name).tool_def
            for spec in REGISTRY
            if spec.name in names
        ] + [tool.tool_def for tool in connector_tools(manager.deps)]
        parameters = ModelRequestParameters(function_tools=definitions)
        from pydantic_ai.messages import ModelRequest, SystemPromptPart

        history = [
            ModelRequest(
                parts=[
                    SystemPromptPart(
                        chat_instructions(SimpleNamespace(deps=manager.deps))
                    )
                ]
            )
        ] + _project_messages(
            manager.rows,
            current_id=next(
                (row["id"] for row in reversed(manager.rows) if row["role"] == "user"),
                None,
            ),
            attachments=manager.attachments,
        )
        measured = await manager.counter.measure(history, parameters)
        return context_event(measured, request.context_tokens)

    async def compact(self, request, instructions=""):
        if is_cloud(request.inference_url):
            # Two of these at once would both be paid for; turns compact on their own.
            raise ValueError("a cloud chat shortens its history by itself")
        manager = await self._context_manager(request)
        changed = await manager.checkpoint_older(manual=True, instructions=instructions)
        return {
            "context": await self.context_info(request),
            "notice": (
                "Context compacted — summary checkpoint saved."
                if changed
                else "Nothing to compact yet."
            ),
        }

    async def _run(self, request: TurnRequest, turn: dict):
        tid = request.turn_id
        usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}
        deps = None
        new_messages: list = []
        human_text = request.text

        def combined_usage():
            children = deps.child_usage if deps else {}
            return {key: value + children.get(key, 0) for key, value in usage.items()}

        try:
            manager = await self._context_manager(request, running=True)
            rows, deps, model = manager.rows, manager.deps, manager.model
            human_text = next(
                (
                    "\n".join(
                        part.get("text", "")
                        for part in row["parts"]
                        if part["type"] == "text"
                    )
                    for row in reversed(rows)
                    if row["role"] == "user"
                ),
                request.text,
            )
            current_id = next(
                (row["id"] for row in reversed(rows) if row["role"] == "user"), None
            )
            history = _project_messages(
                rows, current_id=current_id, attachments=manager.attachments
            )
            if request.local_search is not None:
                await self._run_folder(request, rows, deps, model, usage, human_text)
                return
            deps.context_budget = max(
                128,
                request.context_tokens
                - min(request.max_tokens, request.context_tokens // 4)
                - 128,
            )
            if self.web_tools is not None:
                history = _dated_history(history)
                if request.mode == "regenerate":
                    # Preserve the original user timestamp, but make the current
                    # answer date explicit when regenerating a dated question.
                    for message in reversed(history):
                        for index, part in enumerate(message.parts):
                            if isinstance(part, UserPromptPart):
                                notice = "\nAnswering now: " + turn_clock()
                                content = (
                                    part.content + notice
                                    if isinstance(part.content, str)
                                    else [*part.content, notice]
                                )
                                message.parts[index] = replace(part, content=content)
                                break
                        else:
                            continue
                        break
            # Output byte quotas follow the window size but are accounted
            # separately from token context.
            deps.result_byte_limit = turn_result_byte_limit(deps.context_budget)
            deps.read_budget_bytes = deps.result_byte_limit
            deps.prepare_context = manager.prepare
            deps.token_counter = manager.counter
            self._presentations[tid] = ToolPresentation(deps.workspace)
            settings = _model_settings(request)
            await self._opening_read(request)
            final = ""
            for attempt in range(3):
                # An exhausted turn gets one retry if its summary is empty.
                # Ordinary empty answers retain their single recovery attempt.
                if attempt == 2 and not deps.result_budget_exhausted:
                    break
                selected = self.agent if attempt == 0 else self.synthesis_agent
                summary_failed = False
                try:
                    final, messages, consumed = await self._attempt(
                        selected,
                        model,
                        history,
                        deps,
                        settings,
                        attempt,
                    )
                except _AttemptError as error:
                    if not attempt or not deps.result_budget_exhausted:
                        raise
                    # A summary transport failure cannot discard completed work
                    # or hide the exhausted budget. Cancellation still propagates.
                    logger.error(
                        "Chat work summary failed: %s", type(error.error).__name__
                    )
                    final, messages, consumed = "", error.messages, error.usage
                    summary_failed = True
                new_messages.extend(messages)
                history.extend(messages)
                for key in usage:
                    usage[key] += getattr(consumed, key, 0)
                if final.strip() or summary_failed:
                    break
            if deps.result_budget_exhausted and not (
                deps.web_lookups_spent and final.strip()
            ):
                notice = _localized(
                    human_text,
                    "\n\n本轮工具预算已用尽。可以说“继续”来继续未完成的工作。",
                    '\n\nThe tool budget for this turn is exhausted. Say "continue" to resume unfinished work.',
                )
                await deps.emit(
                    {"type": "text.delta", "part_id": "tool-budget", "text": notice}
                )
                if (
                    final.strip()
                    and new_messages
                    and isinstance(new_messages[-1], ModelResponse)
                ):
                    new_messages[-1] = replace(
                        new_messages[-1],
                        parts=[*new_messages[-1].parts, TextPart(notice)],
                    )
                    history[-1] = new_messages[-1]
                else:
                    message = ModelResponse(parts=[TextPart(notice)])
                    new_messages.append(message)
                    history.append(message)
            if not final.strip():
                fallback = _localized(
                    human_text,
                    (
                        "模型未能生成工作总结。已完成的操作和结果已保存。"
                        if deps.result_budget_exhausted
                        else "我无法根据现有信息确认完整答案。已执行的操作和结果已保存，请缩小问题范围后继续。"
                    ),
                    (
                        "The model could not produce a work summary. Completed actions and results are saved."
                        if deps.result_budget_exhausted
                        else "I couldn't verify an answer from the available evidence. Completed actions and results are saved; please try a narrower question."
                    ),
                )
                budget_recovery = (
                    deps.result_budget_exhausted
                    or deps.context_compacted
                    or any(
                        part.part_kind == "tool-return"
                        for message in new_messages
                        for part in message.parts
                    )
                )
                await deps.emit(
                    {"type": "text.delta", "part_id": "fallback", "text": fallback}
                )
                new_messages.append(ModelResponse(parts=[TextPart(fallback)]))
                await self.store.finish_turn(
                    tid,
                    "completed" if budget_recovery else "error",
                    messages=_durable_messages(new_messages),
                    usage=combined_usage(),
                    error_code=None if budget_recovery else "empty_final_answer",
                )
            else:
                await manager.report(history)
                await self._emit(tid, {"type": "usage", **combined_usage()})
                await self.store.finish_turn(
                    tid,
                    "completed",
                    messages=_durable_messages(new_messages),
                    usage=combined_usage(),
                    execution_metrics=final_generation_metrics(new_messages),
                )
        except asyncio.CancelledError:
            await self.delegation.cancel_turn(tid)
            # Agent/model context managers have already closed the HTTP stream.
            await self.store.finish_turn(tid, "cancelled", usage=combined_usage())
        except Exception as error:
            await self.delegation.cancel_turn(tid)
            if isinstance(error, _AttemptError):
                new_messages.extend(error.messages)
                for key in usage:
                    usage[key] += getattr(error.usage, key, 0)
                error = error.error
            # Exception messages may contain credentials, prompts, or reasoning.
            logger.error("Chat generation failed: %s", type(error).__name__)
            from .folder_chat import CHINESE_ERRORS, FolderChatError

            service_error = (
                cloud_error_code(error) if is_cloud(request.inference_url) else None
            )
            if service_error and not new_messages:
                # Nothing was answered: the question is still waiting, and the
                # client can send it again once the cause is fixed.
                await self.store.finish_turn(
                    tid, "error", usage=combined_usage(), error_code=service_error
                )
                return

            fallback = (
                _localized(
                    human_text,
                    CHINESE_ERRORS.get(
                        error.code, CHINESE_ERRORS["local_search_unavailable"]
                    ),
                    error.message,
                )
                if isinstance(error, FolderChatError)
                else _localized(
                    human_text,
                    "我未能完成这次回答。已完成的操作和已有回答已保存，请继续或重试。",
                    "I couldn't complete this answer. Completed actions and partial answers are saved; please continue or try again.",
                )
            )
            await self._emit(
                tid,
                {
                    "type": "text.delta",
                    "part_id": "fallback",
                    "text": fallback,
                },
            )
            new_messages.append(ModelResponse(parts=[TextPart(fallback)]))
            await self.store.finish_turn(
                tid,
                "error",
                messages=_durable_messages(new_messages),
                usage=combined_usage(),
                error_code=error.code
                if isinstance(error, FolderChatError)
                else service_error or local_error_code(error) or "generation_failed",
            )
        finally:
            await self.delegation.cancel_turn(tid)
            self.delegation.release_turn(tid)
            self.actions.release_turn(tid)
            self._signals.setdefault(tid, asyncio.Event()).set()

    async def _run_folder(self, request, rows, deps, model, usage, human_text):
        from rapid_mlx.local_search.grounding import ABSTENTION

        from .folder_chat import (
            FolderChatError,
            model_history,
            prepared_context,
            text_history,
        )
        from .token_budget import TokenCounter

        tid = request.turn_id
        saved = (await self.store.get_turn(tid))["settings"].get("grounding")
        if saved is None:
            messages = text_history(rows)
            result, folders = await self.clients.folder_results(
                request.inference_url,
                request.local_search,
                messages[-1].content,
                request.inference_api_key.get_secret_value()
                if request.inference_api_key
                else None,
            )
            saved = await self.store.save_grounding(
                tid, prepared_context(messages, result, folders, request.local_search)
            )
        self._signals.setdefault(tid, asyncio.Event()).set()
        metadata = saved["metadata"]
        if metadata["status"] == "no_matches":
            answer = _localized(
                human_text,
                "在所选文件夹的已索引内容中没有找到匹配的片段，无法根据此文件夹回答这个问题。",
                ABSTENTION,
            )
            if metadata["indexing"]:
                answer += _localized(
                    human_text,
                    "\n\n索引仍在建立中，部分文件尚未包含在搜索结果中。",
                    "\n\nIndexing is still in progress; some files are not searchable yet.",
                )
            await self._emit(
                tid,
                {
                    "type": "text.delta",
                    "part_id": "folder-no-matches",
                    "text": answer,
                },
            )
            await self.store.finish_turn(
                tid,
                "completed",
                messages=_durable_messages([ModelResponse(parts=[TextPart(answer)])]),
                usage=usage,
            )
            return
        # No tool execution or context-compaction path may reinterpret sources.
        deps.web = None
        deps.workspace = None
        deps.action_tools = False
        deps.connectors = {}
        deps.delegation = None
        deps.actions = None
        counter = TokenCounter(self.clients, request)
        budget = max(
            128,
            request.context_tokens
            - min(request.max_tokens, request.context_tokens // 4)
            - 128,
        )

        async def prepare(_ctx, context):
            if context.model_request_parameters.function_tools:
                raise FolderChatError(
                    "local_search_tools_forbidden", "Folder chat does not allow tools."
                )
            measured = await counter.measure(
                context.messages, context.model_request_parameters
            )
            if measured["estimated"]:
                raise FolderChatError(
                    "local_search_token_count_unavailable",
                    "Could not verify the folder context size. Update or reconnect to the local server, then retry.",
                )
            if measured["used_tokens"] > budget:
                raise FolderChatError(
                    "local_search_context_too_large",
                    "This folder chat exceeds its context budget. Start a new folder chat or ask a narrower question.",
                )
            notice = (
                "Keyword search" if metadata["mode"] == "keyword" else "Folder search"
            )
            if metadata["indexing"]:
                notice += " · indexing is still in progress"
            if metadata["truncated"]:
                notice += " · some sources did not fit"
            await self._emit(tid, context_event(measured, budget, notice=notice))
            return context

        deps.prepare_context = prepare
        deps.token_counter = counter
        history = model_history(saved, build_instructions(deps, set(), synthesis=True))
        final, messages, consumed = await self._attempt(
            self.folder_agent,
            model,
            history,
            deps,
            {
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
                "extra_body": {
                    "chat_template_kwargs": {"enable_thinking": request.thinking}
                },
            },
            0,
        )
        for key in usage:
            usage[key] += getattr(consumed, key, 0)
        if not final.strip():
            raise FolderChatError(
                "local_search_empty_answer",
                "The model returned no answer. Try a narrower question or another local model.",
            )
        await self._emit(tid, {"type": "usage", **usage})
        await self.store.finish_turn(
            tid,
            "completed",
            messages=_durable_messages(messages),
            usage=usage,
            execution_metrics=final_generation_metrics(messages),
        )

    async def _attempt(self, agent, model, history, deps, settings, attempt):
        history = _without_more_tools(history) if attempt else list(history)
        initial = len(history)
        usage = deps.run_usage if deps.run_usage is not None else RunUsage()
        deferred = None
        continuation = 0
        truncations = 0
        human_text = latest_prompt(history)
        while True:
            progress = []
            previous_snapshot = deps.snapshot

            async def snapshot(
                items,
                consumed,
                progress=progress,
                previous_snapshot=previous_snapshot,
                segment_start=len(history),
            ):
                progress[:] = items[segment_start:]
                if previous_snapshot:
                    await previous_snapshot(items, consumed)

            deps.snapshot = snapshot
            try:
                final, messages, _ = await self._segment(
                    agent,
                    model,
                    history,
                    deps,
                    settings,
                    attempt,
                    usage,
                    deferred,
                    continuation,
                )
            except Exception as error:
                if deps.subagent_id:
                    # Helpers already persist snapshots and classify their own
                    # quota/error outcomes using the original exception type.
                    raise
                raise _AttemptError(
                    error,
                    _completed_messages(
                        history[initial:] + progress, history[:initial]
                    ),
                    usage,
                ) from None
            finally:
                deps.snapshot = previous_snapshot
            history.extend(messages)
            if final is _TRUNCATED_CALL:
                truncations += 1
                request_limit = (
                    deps.usage_limits or UsageLimits(request_limit=None)
                ).request_limit
                budget_exhausted = (
                    request_limit is not None and usage.requests >= request_limit
                ) or deps.result_budget_exhausted
                exhausted = truncations > 4 or budget_exhausted
                notice = _localized(
                    human_text,
                    (
                        "工具调用因输出长度限制被截断，该次调用未执行。请缩小操作范围后继续。"
                        if exhausted
                        else "工具调用因输出长度限制被截断，该次调用未执行。正在重试。"
                    ),
                    (
                        "The tool call was truncated by the output limit and was not executed. Please continue with a smaller operation."
                        if exhausted
                        else "The tool call was truncated by the output limit and was not executed. Retrying."
                    ),
                )
                await deps.emit(
                    {
                        "type": "text.delta",
                        "part_id": f"truncation:{attempt}:{continuation}",
                        "text": notice,
                    }
                )
                if messages and isinstance(history[-1], ModelResponse):
                    history[-1] = replace(
                        history[-1], parts=[*history[-1].parts, TextPart(notice)]
                    )
                else:
                    history.append(ModelResponse(parts=[TextPart(notice)]))
                if budget_exhausted:
                    deps.result_budget_exhausted = True
                    return "", history[initial:], usage
                if exhausted:
                    return notice, history[initial:], usage
                history.append(
                    ModelRequest(
                        parts=[
                            RuntimeNoticePart(
                                _localized(
                                    human_text,
                                    "上次工具调用被截断，未执行。请重新发出完整且更短的调用；如有必要，将内容拆成较小的操作。此前已完成的操作无需重复。",
                                    "Your last tool call was truncated and was not executed. Retry with complete, shorter arguments; split the work into smaller operations if necessary. Do not repeat previously completed operations.",
                                )
                            )
                        ]
                    )
                )
                deferred = None
                continuation += 1
                continue
            if not isinstance(final, DeferredToolRequests):
                return final, history[initial:], usage
            try:
                deferred = await self.actions.deferred_results(final, deps)
            except Exception as error:
                if deps.subagent_id:
                    raise
                raise _AttemptError(
                    error,
                    _completed_messages(history[initial:], history[:initial]),
                    usage,
                ) from None
            continuation += 1

    async def _segment(
        self,
        agent,
        model,
        history,
        deps,
        settings,
        attempt,
        usage,
        deferred,
        continuation=0,
    ):
        round_no = 0
        pending_text = ""
        segment_id = f"{attempt}:{continuation}"
        async with agent.iter(
            # Synthesis instructions belong in the system configuration. An
            # English synthetic user turn would override the real user's language.
            user_prompt=None,
            message_history=history,
            deferred_tool_results=deferred,
            usage=usage,
            model=model,
            deps=deps,
            model_settings=settings,
            usage_limits=(
                UsageLimits(request_limit=1, tool_calls_limit=0)
                if attempt and not deps.subagent_id
                else deps.usage_limits or UsageLimits(request_limit=None)
            ),
        ) as run:
            try:
                async for node in run:
                    if deps.snapshot:
                        await deps.snapshot(run.all_messages(), run.usage)
                    if Agent.is_model_request_node(node):
                        pending_text = ""
                        cut_short = (
                            deps.result_budget_exhausted
                            or deps.result_bytes >= deps.result_byte_limit
                            or (round_no and deps.read_budget_bytes <= 768)
                        )
                        web_spent = deps.web is not None and deps.web_calls >= 4
                        if attempt == 0 and (cut_short or web_spent):
                            deps.web_lookups_spent = not cut_short
                            deps.result_budget_exhausted = True
                            new_messages = list(run.new_messages())
                            if not any(
                                message is node.request
                                for message in run.all_messages()
                            ):
                                new_messages.append(node.request)
                            return "", new_messages, run.usage
                        async with node.stream(run.ctx) as stream:
                            async for event in stream:
                                if event.event_kind == "part_start":
                                    kind = event.part.part_kind
                                    text = getattr(event.part, "content", "")
                                elif event.event_kind == "part_delta":
                                    kind = event.delta.part_delta_kind
                                    text = getattr(event.delta, "content_delta", "")
                                else:
                                    continue
                                if (
                                    kind in {"text", "thinking"}
                                    and text
                                    and attempt == 0
                                ):
                                    if kind == "text":
                                        pending_text += text
                                    await deps.emit(
                                        {
                                            "type": "text.delta"
                                            if kind == "text"
                                            else "reasoning.delta",
                                            "part_id": f"{segment_id}:{round_no}:{event.index}",
                                            "text": text,
                                        }
                                    )
                        response = stream.response
                        pending_text = ""
                        if deps.token_counter and self.model_override is None:
                            deps.token_counter.calibrate(response.usage.input_tokens)
                        round_no += 1
                        visible = "\n\n".join(
                            p.content for p in response.parts if p.part_kind == "text"
                        )
                        if attempt and re.search(
                            r"<(?:tool_call|function[=>]|invoke[ >])", visible, re.I
                        ):
                            # Reject tool-shaped summary text before length-stop
                            # display, and omit it from both durable and retry
                            # history. The bounded summary retry can then recover.
                            messages = list(run.new_messages())
                            if messages and isinstance(messages[-1], ModelResponse):
                                messages.pop()
                            return "", _completed_messages(messages, history), run.usage
                        if response.finish_reason == "length":
                            if response.tool_calls:
                                # Gate the entire response before dispatch, even valid
                                # JSON: a provider may have cut off further arguments/calls.
                                return (
                                    _TRUNCATED_CALL,
                                    _completed_messages(run.new_messages(), history),
                                    run.usage,
                                )
                            human_text = latest_prompt(history)
                            notice = _localized(
                                human_text,
                                "\n\n回答因输出长度限制被截断，请说“继续”。",
                                '\n\nThis answer was truncated by the output limit. Say "continue" to resume.',
                            )
                            await deps.emit(
                                {
                                    "type": "text.delta",
                                    "part_id": f"{segment_id}:{round_no}:truncated",
                                    "text": (visible if attempt else "") + notice,
                                }
                            )
                            messages = list(run.new_messages())
                            # Keep the visible fragment and notice in the same final
                            # response so final context accounting includes both.
                            messages[-1] = replace(
                                messages[-1],
                                parts=[*messages[-1].parts, TextPart(notice)],
                            )
                            return visible + notice, messages, run.usage
                        if (
                            attempt or deps.result_budget_exhausted
                        ) and response.tool_calls:
                            # A provider can ignore the disabled tool schema. Do not
                            # dispatch or persist its unexecuted synthesis calls.
                            return (
                                "",
                                _completed_messages(run.new_messages(), history),
                                run.usage,
                            )
                        if not response.tool_calls:
                            if not visible.strip():
                                # Avoid the harness's generic empty-output retry. The only
                                # recovery is our single tools-disabled synthesis attempt.
                                return "", run.new_messages(), run.usage
                            if attempt:
                                await deps.emit(
                                    {
                                        "type": "text.delta",
                                        "part_id": f"{segment_id}:{round_no}:answer",
                                        "text": visible,
                                    }
                                )
                result = run.result
                if result is None:
                    return "", run.new_messages(), run.usage
                return result.output, result.new_messages(), result.usage
            except IncompleteToolCall:
                pending_text = ""
                return (
                    _TRUNCATED_CALL,
                    _completed_messages(run.new_messages(), history),
                    run.usage,
                )
            except UnexpectedModelBehavior:
                if attempt or deps.subagent_id:
                    raise
                # The model kept calling a tool with arguments it does not take.
                # Nothing ran, so answer from what there is instead of failing.
                return (
                    "",
                    _completed_messages(run.new_messages(), history),
                    run.usage,
                )
            except (
                UsageLimitExceeded,
                ModelHTTPError,
                ContextSynthesisUnavailableError,
                _SynthesisRequiredError,
            ) as error:
                if deps.subagent_id and isinstance(error, UsageLimitExceeded):
                    raise
                if isinstance(error, ModelHTTPError) and not (
                    error.status_code == 400
                    and any(
                        word in str(error).lower()
                        for word in ("context", "max_tokens", "prompt too long")
                    )
                ):
                    raise
                deps.result_budget_exhausted = True
                deps.web_lookups_spent = False
                return (
                    "",
                    _completed_messages(run.new_messages(), history),
                    run.usage,
                )
            finally:
                if deps.snapshot:
                    messages = list(run.all_messages())
                    if pending_text:
                        messages.append(ModelResponse(parts=[TextPart(pending_text)]))
                    await deps.snapshot(messages, run.usage)


def _without_more_tools(history) -> list:
    """Say beside the last tool result that the answer is due.

    Small models keep asking for the tools they have just used, however the
    system instructions put it. Said in a result, it is not taken for the
    person's words, so the answer stays in their language. Never stored.
    """
    messages = list(history)
    if not messages or not isinstance(last := messages[-1], ModelRequest):
        return messages
    if not last.parts or not isinstance(result := last.parts[-1], ToolReturnPart):
        return messages
    content = f"{result.model_response_str()}\n\n{FINAL_ANSWER_NOTE}"
    messages[-1] = replace(
        last, parts=[*last.parts[:-1], replace(result, content=content)]
    )
    return messages


def _completed_messages(messages, prior_messages=()):
    """Retain only complete tool pairs when a generation/tool quota ends a segment."""
    calls = {
        p.tool_call_id
        for m in [*prior_messages, *messages]
        for p in m.parts
        if p.part_kind == "tool-call"
    }
    returns = {
        p.tool_call_id
        for m in messages
        for p in m.parts
        if p.part_kind == "tool-return"
    }
    paired = calls & returns
    result = []
    for message in messages:
        parts = [
            p
            for p in message.parts
            if p.part_kind not in {"tool-call", "tool-return"}
            or p.tool_call_id in paired
        ]
        if parts:
            result.append(replace(message, parts=parts))
    return result


def _durable_messages(messages) -> list[dict]:
    """Whitelist domain parts; reasoning and provider metadata never reach SQLite."""
    rows = []
    for message in messages:
        parts = []
        for part in message.parts:
            if part.part_kind == "text":
                parts.append({"type": "text", "text": part.content})
            elif part.part_kind == "tool-call":
                parts.append(
                    {
                        "type": "tool_call",
                        "call_id": part.tool_call_id,
                        "name": part.tool_name,
                        "args": part.args_as_dict(),
                    }
                )
            elif part.part_kind == "tool-return":
                parts.append(
                    {
                        "type": "tool_result",
                        "call_id": part.tool_call_id,
                        "name": part.tool_name,
                        "result": part.model_response_str(),
                    }
                )
        if parts:
            rows.append(
                {
                    "role": (
                        "assistant" if isinstance(message, ModelResponse) else "tool"
                    ),
                    "parts": parts,
                }
            )
    return rows
