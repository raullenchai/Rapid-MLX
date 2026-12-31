# SPDX-License-Identifier: Apache-2.0
"""Experimental TensorFold provider for Rapid's serial text HTTP server."""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import logging
import os
import queue
import secrets
import threading
import uuid
import weakref
from collections.abc import Generator
from contextlib import suppress
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

from rapid_mlx.request import RequestOutput

from ..prompt_tokenization import encode_prompt
from .request_policy import RequestRefused
from .tensorfold_qwen27 import TensorFoldQwen27Backend, validate_request

logger = logging.getLogger(__name__)

_MAX_CONCURRENT_REQUESTS = 1


class _StableIncrementalText:
    """Use MLX-LM's line-buffered decoder so emitted text needs no revision.

    Some tokenizers clean whitespace differently after the following token is
    known. Decoding the entire prefix and slicing it therefore corrupts SSE
    output when the newly decoded prefix is not string-prefix-stable. This is
    the same line-buffering contract used by Rapid's native scheduler.
    """

    def __init__(self, tokenizer: Any, lock: Any) -> None:
        self._lock = lock
        from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer

        if not hasattr(tokenizer, "clean_up_tokenization_spaces"):
            tokenizer.clean_up_tokenization_spaces = False
        self._decoder = NaiveStreamingDetokenizer(tokenizer)

    def extend(self, tokens: list[int]) -> str:
        with self._lock:
            for token in tokens:
                self._decoder.add_token(int(token))
            return str(self._decoder.text)

    def finalize(self) -> str:
        with self._lock:
            self._decoder.finalize()
            return str(self._decoder.text)


@dataclass(frozen=True)
class ProviderChunk:
    text: str
    token: int
    generation_tokens: int
    prompt_tokens: int


@dataclass(frozen=True)
class ProviderResult:
    text: str
    tokens: list[int]
    generation_tokens: int
    prompt_tokens: int


def _prompt_boundaries(
    app: Any,
    prompt_ids: list[int],
    messages: Any,
    enable_thinking: bool,
    tools: Any = None,
) -> tuple[int, tuple[int, ...]]:
    """Positions where TensorFold may keep resumable state for this prompt.

    Recurrent state cannot be truncated, so the runtime resumes a later
    request only from state it kept during an earlier prefill.  It keeps
    state at the end of the rendered history (everything before the
    generation suffix, which the next turn's prompt repeats) and around the
    end of a long system block shared across conversations.  A job submitted
    without these positions keeps nothing and every turn recomputes the whole
    prompt.  Both are measured against ``prompt_ids``; a rendering that does
    not prefix the prompt yields no position rather than a wrong one.
    """
    if not messages:
        return 0, ()
    tokenizer = app.tokenizer
    from rapid_mlx.utils.chat_template import sanitize_template_inputs

    messages, tools = sanitize_template_inputs(messages, tools, tokenizer)
    try:
        with app.tokenizer_lock:
            history = [
                int(token)
                for token in tokenizer.encode(
                    tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=False,
                        enable_thinking=enable_thinking,
                        **({"tools": tools} if tools else {}),
                    )
                )
            ]
        system_len = int(
            app.system_prefix_len(messages, tools, prompt_ids, thinking=enable_thinking)
        )
    except Exception:  # a template quirk costs reuse, never the request
        logger.debug("TensorFold prompt boundaries unavailable", exc_info=True)
        return 0, ()
    size = len(history)
    history_len = (
        size if 0 < size < len(prompt_ids) and prompt_ids[:size] == history else 0
    )
    shared = tuple(
        position
        for position in (system_len - 2048, system_len - 512, system_len)
        if system_len and 512 <= position < len(prompt_ids)
    )
    return history_len, shared


def _as_refusal(error: BaseException) -> BaseException:
    """Map the runtime's request refusals to a client error instead of a 500."""
    try:
        errors = importlib.import_module("tensorfold.server.errors")
    except ImportError:
        return error
    request_error = getattr(errors, "RequestError", None)
    if request_error is None or not isinstance(error, request_error):
        return error
    capacity_error = getattr(errors, "CapacityError", None)
    refusal = RequestRefused(str(error))
    if capacity_error is not None and isinstance(error, capacity_error):
        refusal.status_code = 503
    refusal.__cause__ = error
    return refusal


class TensorFoldRequestProvider:
    """Map one TensorFold ``ChatJob`` onto Rapid request/output objects.

    TensorFold owns scheduling and cache state.  This boundary observes its
    token chunks before decoding, which avoids reconstructing token IDs from
    text and gives qualification runs an exact token sequence to hash.
    """

    def __init__(
        self,
        backend: TensorFoldQwen27Backend,
        *,
        audit_path: str | None = None,
        sampling_defaults: dict[str, float | int] | None = None,
    ) -> None:
        self.backend = backend
        self._sampling_defaults = dict(sampling_defaults or {})
        self._audit_path = audit_path
        self._audit_lock = threading.Lock()
        self._results = threading.local()

    @property
    def last_token_ids(self) -> list[int]:
        """Thread-local qualification diagnostics; never used to build a reply."""
        return getattr(self._results, "tokens", [])

    @last_token_ids.setter
    def last_token_ids(self, value: list[int]) -> None:
        self._results.tokens = value

    @property
    def last_outputs(self) -> list[RequestOutput]:
        return getattr(self._results, "outputs", [])

    @last_outputs.setter
    def last_outputs(self, value: list[RequestOutput]) -> None:
        self._results.outputs = value

    def _outputs(
        self, prompt: str, **kwargs: Any
    ) -> Generator[RequestOutput, None, None]:
        return self._track_iterator(self._job_outputs(prompt, **kwargs))

    def _track_iterator(
        self, iterator: Generator[Any, None, None]
    ) -> Generator[Any, None, None]:
        def tracked() -> Generator[Any, None, None]:
            try:
                yield  # Prime cleanup without pulling the inner iterator.
                # Own close explicitly; yield-from would also close the inner.
                for item in iterator:
                    yield item
            finally:
                try:
                    iterator.close()
                finally:
                    with self.backend._lock:
                        self.backend._provider_iterators.discard(wrapper)

        wrapper = tracked()
        with self.backend._lock:
            if self.backend._closed:
                raise RuntimeError("TensorFold backend is closed")
            next(wrapper)
            self.backend._provider_iterators.add(wrapper)
        return wrapper

    def _job_outputs(
        self, prompt: str, **kwargs: Any
    ) -> Generator[RequestOutput, None, None]:
        from tensorfold.engine.lane_engine import SuffixLookupProposer
        from tensorfold.server.cancellation import Cancellation
        from tensorfold.server.scheduler import ChatJob
        from tensorfold.server.stopping import StopPolicy

        cancel_event = kwargs.pop("cancel_event", None)
        app = self.backend._app
        if app is None:
            raise RuntimeError("TensorFold backend is closed")
        tokenizer = app.tokenizer
        supplied_ids = kwargs.get("prompt_token_ids")
        if supplied_ids is None:
            with app.tokenizer_lock:
                prompt_ids = [int(x) for x in encode_prompt(tokenizer, prompt)]
        else:
            prompt_ids = supplied_ids
        ignore_eos = bool(kwargs.get("ignore_eos", False))
        fields = {
            key: kwargs[key]
            for key in ("top_p", "top_k", "min_p", "seed", "stop")
            if kwargs.get(key) is not None
        }
        temperature = float(kwargs.get("temperature", 0.0))
        # The runtime resolves sampling from this mapping alone and treats a
        # missing temperature as greedy, so the request's value must be in it.
        # Truncation the request leaves out comes from the model's own
        # defaults; untruncated sampling at high temperature reads as noise.
        sampling_fields = {
            **self._sampling_defaults,
            **fields,
            "temperature": temperature,
        }
        if temperature > 0 and "seed" not in sampling_fields:
            # Without a seed the runtime derives one from the prompt, which
            # makes regenerating the same message return the same text.
            sampling_fields["seed"] = secrets.randbelow(2**31)
        validate_request(
            sampling={k: v for k, v in sampling_fields.items() if k != "stop"}
        )
        stops = StopPolicy(fields, tokenizer, app.tokenizer_lock, app.stop_ids)
        cancellation = Cancellation()
        request_id = f"rapid-{uuid.uuid4().hex[:12]}"
        history_len, shared_prefix_lens = _prompt_boundaries(
            app,
            prompt_ids,
            None if supplied_ids is not None else kwargs.get("messages"),
            bool(kwargs.get("enable_thinking", False)),
            kwargs.get("tools"),
        )
        job = ChatJob(
            job_id=request_id,
            prompt_ids=prompt_ids,
            history_len=history_len,
            shared_prefix_lens=shared_prefix_lens,
            max_tokens=max(1, int(kwargs.get("max_tokens", 1))),
            temperature=temperature,
            sampling=app._resolve_sampling(sampling_fields, temperature, prompt_ids),
            drafts=True,
            ignore_eos=ignore_eos or stops.ignore_eos,
            stop_check=stops if stops.strings else None,
            cancellation=cancellation,
            proposer=SuffixLookupProposer(min_match=app.min_match),
        )
        thinking_budget = int(kwargs.get("thinking_budget") or 0)
        if thinking_budget > 0:
            job.think_close, job.think_end = app._think_close()
            job.think_budget = thinking_budget if job.think_end >= 0 else 0
        collected: list[int] = []
        decoded = ""
        incremental = _StableIncrementalText(tokenizer, app.tokenizer_lock)
        outputs: list[RequestOutput] = []
        registered = False
        submitted = False
        terminated = False
        try:
            # Registration and closing share one lock: close either sees this
            # cancellation or submission is refused before it starts.
            with self.backend._lock:
                if self.backend._closed:
                    raise RuntimeError("TensorFold backend is closed")
                self.backend._active[request_id] = cancellation
                registered = True
            self.backend._checkpoint_context[request_id] = (
                history_len,
                tuple(shared_prefix_lens),
            )
            # A cancelled output iterator can end before the scheduler starts
            # this job. Keep its immutable context while either owns the job.
            weakref.finalize(
                job, self.backend._checkpoint_context.pop, request_id, None
            )
            app.scheduler.submit(job)
            submitted = True
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancellation.cancel()
                cancellation.check()
                try:
                    chunk = job.chunks.get(timeout=0.05)
                except queue.Empty:
                    cancellation.check()
                    continue
                if chunk is None:
                    terminated = True
                    break
                chunk_tokens = [int(token) for token in chunk]
                fresh: list[int] = []
                for token in chunk_tokens:
                    if not ignore_eos and token in stops.eos_ids:
                        break
                    fresh.append(token)
                current = stops.visible(incremental.extend(fresh), partial=True)
                if not current.startswith(decoded):
                    raise RuntimeError(
                        "TensorFold streaming decoder produced a non-monotonic prefix"
                    )
                delta = current[len(decoded) :]
                delta_index = len(fresh) - 1
                for index, token in enumerate(chunk_tokens):
                    collected.append(token)
                    token_delta = delta if index == delta_index else ""
                    if token_delta:
                        decoded = current
                    output = RequestOutput(
                        request_id=request_id,
                        new_token_ids=[token],
                        new_text=token_delta,
                        output_token_ids=list(collected),
                        output_text=decoded,
                        prompt_tokens=len(prompt_ids),
                        completion_tokens=len(collected),
                    )
                    outputs.append(output)
                    yield output
            if job.error is not None:
                raise _as_refusal(job.error)
            # Flush text held while it could still be a partial stop string and
            # verify that the streamed surface exactly reconstructs the final
            # batch decode. SSE cannot retract bytes, so fail closed if a future
            # tokenizer violates the contextual decoder contract.
            incremental.finalize()
            content_ids = list(collected)
            while not ignore_eos and content_ids and content_ids[-1] in stops.eos_ids:
                content_ids.pop()
            with app.tokenizer_lock:
                final_text = stops.visible(tokenizer.decode(content_ids))
            if not final_text.startswith(decoded):
                raise RuntimeError(
                    "TensorFold streamed text does not match final tokenizer decode"
                )
            if final_delta := final_text[len(decoded) :]:
                decoded = final_text
                output = RequestOutput(
                    request_id=request_id,
                    new_token_ids=[],
                    new_text=final_delta,
                    output_token_ids=list(collected),
                    output_text=decoded,
                    prompt_tokens=len(prompt_ids),
                    completion_tokens=len(collected),
                )
                outputs.append(output)
                yield output
            finish = job.stream.finish_reason if job.stream is not None else "length"
            terminal = RequestOutput(
                request_id=request_id,
                output_token_ids=list(collected),
                output_text=decoded,
                finished=True,
                finish_reason=finish,
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(collected),
                cached_tokens=int(job.cached_tokens),
            )
            outputs.append(terminal)
        finally:
            if not submitted or terminated:
                self.backend._checkpoint_context.pop(request_id, None)
            cancellation.cancel()
            if registered:
                with self.backend._lock:
                    self.backend._active.pop(request_id, None)
            self.last_token_ids = list(collected)
            self.last_outputs = outputs
            if self._audit_path:
                encoded = ",".join(str(token) for token in collected).encode()
                record = {
                    "request_id": request_id,
                    "request_sha256": hashlib.sha256(
                        json.dumps(kwargs.get("messages"), sort_keys=True).encode()
                    ).hexdigest(),
                    "token_ids": collected,
                    "prompt_tokens": len(prompt_ids),
                    "cached_tokens": int(job.cached_tokens),
                    "token_sha256": hashlib.sha256(encoded).hexdigest(),
                }
                with (
                    self._audit_lock,
                    open(self._audit_path, "a", encoding="utf-8") as handle,
                ):
                    handle.write(json.dumps(record, separators=(",", ":")) + "\n")

    def stream_generate(
        self, _model: Any, _processor: Any, prompt: str, **kwargs: Any
    ) -> Generator[ProviderChunk, None, None]:
        return self._track_iterator(self._stream_chunks(prompt, **kwargs))

    def _stream_chunks(
        self, prompt: str, **kwargs: Any
    ) -> Generator[ProviderChunk, None, None]:
        iterator = self._outputs(prompt, **kwargs)
        try:
            for output in iterator:
                if output.finished:
                    continue
                yield ProviderChunk(
                    text=output.new_text,
                    token=(output.new_token_ids[0] if output.new_token_ids else -1),
                    generation_tokens=output.completion_tokens,
                    prompt_tokens=output.prompt_tokens,
                )
        finally:
            iterator.close()

    def generate(
        self, _model: Any, _processor: Any, prompt: str, **kwargs: Any
    ) -> ProviderResult:
        cancel_event = kwargs.pop("cancel_event", None)
        text = ""
        prompt_tokens = 0
        tokens: list[int] = []
        for output in self._outputs(prompt, **kwargs, cancel_event=cancel_event):
            text = output.output_text
            prompt_tokens = output.prompt_tokens
            tokens = output.output_token_ids
        return ProviderResult(text, list(tokens), len(tokens), prompt_tokens)


def validate_http_request(
    request: Any,
    *,
    supports_reasoning_budget: bool = False,
    pool_worker: bool = False,
    supports_tools: bool = True,
) -> None:
    from fastapi import HTTPException

    # A valid model request can exceed this worker's qualified capabilities.
    # QuickSilver retries 5xx responses on a compatible provider; returning 400
    # incorrectly turns that capacity miss into a terminal customer error.
    unsupported_status = 503 if pool_worker else 400

    try:
        validate_request(
            tools=getattr(request, "tools", None),
            supports_tools=supports_tools,
            response_format=getattr(request, "response_format", None),
        )
    except ValueError as exc:
        raise HTTPException(status_code=unsupported_status, detail=str(exc)) from exc
    if any(
        not isinstance(getattr(message, "content", None), str)
        and not (
            supports_tools
            and getattr(message, "role", None) == "assistant"
            and getattr(message, "content", None) is None
            and getattr(message, "tool_calls", None)
        )
        for message in request.messages
    ):
        raise HTTPException(
            status_code=unsupported_status,
            detail="TensorFold profiles support text message content only",
        )
    # OpenAI-compatible clients commonly serialize neutral penalty values
    # instead of omitting them. TensorFold does not implement these
    # processors, but accepting their mathematical identities is equivalent
    # to omission and avoids rejecting an otherwise ordinary Desktop turn.
    # Any value that would change logits remains an explicit 400.
    unsupported = []
    neutral_penalties = {
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "dry_multiplier": 0.0,
    }
    for name, neutral in neutral_penalties.items():
        value = getattr(request, name, None)
        if value is not None and value != neutral:
            unsupported.append(name)

    # Rapid's shared prompt renderer supports the one boolean thinking switch.
    # Keep every other template kwarg fail-closed because TensorFold has not
    # qualified those semantics.
    template_kwargs = getattr(request, "chat_template_kwargs", None)
    if template_kwargs not in (None, {}):
        if not (
            isinstance(template_kwargs, dict)
            and set(template_kwargs) == {"enable_thinking"}
            and isinstance(template_kwargs["enable_thinking"], bool)
        ):
            unsupported.append("chat_template_kwargs")

    unsupported.extend(
        name
        for name in (
            "logit_bias",
            "top_logprobs",
            "video_fps",
            "video_max_frames",
            "reasoning_effort",
            "parallel_tool_calls",
        )
        if getattr(request, name, None) not in (None, {})
    )
    tool_choice = getattr(request, "tool_choice", None)
    if tool_choice is not None and not (supports_tools and tool_choice == "auto"):
        unsupported.append("tool_choice")
    if (
        not supports_reasoning_budget
        and getattr(request, "reasoning_max_tokens", None) is not None
    ):
        unsupported.append("reasoning_max_tokens")
    if unsupported:
        raise HTTPException(
            status_code=unsupported_status,
            detail="TensorFold profile does not support: " + ", ".join(unsupported),
        )


def generation_kwargs(
    *, max_tokens: int, temperature: float, top_p: float, request: Any
) -> dict[str, Any]:
    kwargs = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        # The shared app fills an omitted top_p with 1.0, which would mask the
        # model's default; forward only what the request itself set.
        "top_p": top_p if getattr(request, "top_p", None) is not None else None,
        "top_k": getattr(request, "top_k", None),
        "min_p": getattr(request, "min_p", None),
        "seed": getattr(request, "seed", None),
        "stop": getattr(request, "stop", None),
        # The provider renders these again without the generation suffix to
        # find where this prompt's reusable history ends.
        "messages": _request_messages(request),
    }
    if getattr(request, "tools", None):
        from rapid_mlx.api.tool_calling import convert_tools_for_template

        kwargs["tools"] = convert_tools_for_template(request.tools)
    if (budget := getattr(request, "reasoning_max_tokens", None)) is not None:
        kwargs["thinking_budget"] = budget
    return kwargs


def _request_messages(request: Any) -> list[dict[str, Any]]:
    messages = []
    for message in getattr(request, "messages", None) or ():
        data = message.model_dump(exclude_none=True)
        if getattr(message, "role", None) == "assistant" and message.content is None:
            data["content"] = None
        messages.append(data)
    # Templates read assistant ``tool_calls`` arguments as a mapping; the
    # OpenAI wire sends a JSON string. Same normalisation as the main lane.
    from rapid_mlx.utils.chat_template import _normalize_assistant_tool_call_arguments

    return _normalize_assistant_tool_call_arguments(messages)


def _model_sampling_defaults(model_path: str) -> dict[str, float | int]:
    """Truncation defaults the model ships; temperature stays the request's."""
    from rapid_mlx.utils.generation_config import load_generation_config_sampling

    shipped = load_generation_config_sampling(model_path)
    return {k: shipped[k] for k in ("top_p", "top_k", "min_p") if k in shipped}


def render_prompt(
    processor: Any, _model: Any, request: Any, *, enable_thinking: bool, **_ignored: Any
) -> str:
    messages = _request_messages(request)
    template_kwargs = {}
    if getattr(request, "tools", None):
        from rapid_mlx.api.tool_calling import convert_tools_for_template

        template_kwargs["tools"] = convert_tools_for_template(request.tools)
    from rapid_mlx.utils.chat_template import sanitize_template_inputs

    messages, tools = sanitize_template_inputs(
        messages, template_kwargs.get("tools"), processor
    )
    if "tools" in template_kwargs:
        template_kwargs["tools"] = tools
    return cast(
        str,
        processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            **template_kwargs,
        ),
    )


def load_tensorfold_backend(
    *,
    main_model_repo,
    drafter_repo,
    served_model_name,
    default_max_tokens,
    enable_prefix_cache=True,
    tensorfold_lanes=None,
    backend_class=TensorFoldQwen27Backend,
    profile_id="qwen3.8-27b-tensorfold",
    **_ignored,
):
    from .tensorfold_concurrency import request_lanes

    lanes = request_lanes(profile_id, tensorfold_lanes)
    backend = backend_class.load(
        main_model_repo,
        drafter_repo,
        served_name=served_model_name,
        max_tokens=default_max_tokens,
        enable_prefix_cache=enable_prefix_cache,
        **({"lanes": lanes} if lanes > 1 else {}),
    )
    # Qualification-only token evidence. Unset by default so production
    # requests never persist generated token IDs.
    try:
        provider = TensorFoldRequestProvider(
            backend,
            audit_path=os.environ.get("RAPID_MLX_TENSORFOLD_AUDIT_PATH"),
            sampling_defaults=_model_sampling_defaults(main_model_repo),
        )
    except BaseException:
        with suppress(BaseException):
            backend.close()
        raise
    return backend, provider


def run_tensorfold_qwen27_server(
    *,
    main_model_repo: str,
    main_model_revision: str | None,
    drafter_repo: str,
    drafter_revision: str | None,
    host: str,
    port: int,
    port_explicit: bool | None,
    served_model_name: str,
    default_max_tokens: int,
    cors_origins: list[str],
    uvicorn_log_level: str,
    no_thinking: bool = False,
    api_key: str | None = None,
    rate_limit: int = 0,
    max_request_bytes: int = 8 * 1024 * 1024,
    body_receive_timeout_seconds: float = 15.0,
    default_timeout: float = 1800.0,
    max_concurrent_requests: int = 256,
    cors_policy: Any | None = None,
    tool_call_parser: str | None = None,
    reasoning_parser_name: str | None = "qwen3",
    default_reasoning_effort: str | None = None,
    enable_prefix_cache: bool = True,
    tensorfold_lanes: int | None = None,
    backend_class: Any = TensorFoldQwen27Backend,
    profile_id: str = "qwen3.8-27b-tensorfold",
    backend_label: str = "TensorFold Qwen3.8-27B",
    method: str = "dflash",
    algorithm: str = "dflash2",
    fallback_model: str = "qwen3.8-27b-4bit",
    min_memory_gb: int = 48,
    runtime_extra: str = "tensorfold-qwen27",
    target_repository: str = "Vontra/Qwen3.8-27B-MLX-4bit",
    target_revision: str = "70ae7fac63274ff2eac54152031433374cb80f2f",
    paired_repository: str | None = "z-lab/Qwen3.8-27B-DFlash2",
    paired_revision: str | None = "50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
    supports_reasoning_budget: bool = False,
    **_ignored: Any,
) -> None:
    """Load the pinned profile; concurrency requires an explicit qualified opt-in.

    Injected backend classes must implement the ``TensorFoldQwen27Backend.load``
    keyword contract, including ``enable_prefix_cache``.
    """
    if main_model_revision is not None or drafter_revision is not None:
        raise RuntimeError("tensorfold backend requires pinned local snapshot paths")
    supports_tools = profile_id == "qwen3.8-27b-tensorfold"
    if tool_call_parser is not None and not supports_tools:
        raise RuntimeError("tensorfold backend does not support tool parsing")
    backend, provider = load_tensorfold_backend(
        main_model_repo=main_model_repo,
        drafter_repo=drafter_repo,
        served_model_name=served_model_name,
        default_max_tokens=default_max_tokens,
        enable_prefix_cache=enable_prefix_cache,
        tensorfold_lanes=tensorfold_lanes,
        backend_class=backend_class,
        profile_id=profile_id,
    )
    from .tensorfold_concurrency import request_lanes

    lanes = request_lanes(profile_id, tensorfold_lanes)
    from rapid_mlx.api.models import ModelInfo, SpeculativeDecodingInfo
    from rapid_mlx.speculative.dflash.server import _build_app

    execution_policy = None
    if lanes > 1:
        from rapid_mlx.speculative.dflash.server import BackendExecutionPolicy

        execution_policy = BackendExecutionPolicy(lanes, backend._executor)

    speculative_info = SpeculativeDecodingInfo(
        configured=True,
        method=method,
        runtime_state="active",
        backend="tensorfold",
        unsupported_features=([] if supports_tools else ["tools"])
        + ["media", "grammar"],
    )
    model_info = ModelInfo(
        id=served_model_name,
        capabilities=[
            "text",
            *(["tools"] if supports_tools and tool_call_parser else []),
            "experimental",
        ],
        tool_call_parser=tool_call_parser
        if supports_tools and tool_call_parser
        else None,
        reasoning_parser=reasoning_parser_name,
        speculative_decoding=speculative_info,
        fallback_model=fallback_model,
        min_memory_gb=min_memory_gb,
    )

    app = _build_app(
        model=None,
        processor=backend._app.tokenizer,
        runtime=SimpleNamespace(
            algorithm=algorithm,
            drafter_repo=paired_repository,
            target_revision=target_revision,
            drafter_revision=paired_revision,
        ),
        served_model_name=served_model_name,
        default_max_tokens=default_max_tokens,
        cors_origins=cors_origins,
        no_thinking=no_thinking,
        api_key=api_key,
        rate_limit=rate_limit,
        max_request_bytes=max_request_bytes,
        body_receive_timeout_seconds=body_receive_timeout_seconds,
        default_timeout=default_timeout,
        # Admission and execution capacity must agree with the runtime lanes.
        # With the opt-in unset, keep the existing serial HTTP policy.
        max_concurrent_requests=lanes,
        execution_policy=execution_policy,
        cors_policy=cors_policy,
        tool_call_parser=tool_call_parser,
        reasoning_parser_name=reasoning_parser_name,
        default_reasoning_effort=default_reasoning_effort,
        stream_generate_fn=provider.stream_generate,
        generate_fn=provider.generate,
        render_prompt_fn=render_prompt,
        generation_kwargs_fn=generation_kwargs,
        generation_kwargs_with_request=True,
        generate_fn_accepts_cancel_event=True,
        validate_request_fn=functools.partial(
            validate_http_request,
            supports_reasoning_budget=supports_reasoning_budget,
            supports_tools=supports_tools,
            pool_worker=os.environ.get("RAPID_MLX_QUICKSILVER_POOL") == "1",
        ),
        backend_name=backend_label,
        # Refuse prompts past the model window before prefill.
        enforce_model_window=True,
        speculative_info=speculative_info,
        model_info=model_info,
        runtime_status_extra={
            "profile": {
                "id": profile_id,
                "mode": "accelerated",
                "fallback_mode": "normal",
                "compatibility": {
                    "state": "ready",
                    "reason": None,
                    "action": None,
                },
                "runtime": {
                    "extra": runtime_extra,
                    "installed": True,
                },
                "models": {
                    "target": {
                        "repository": target_repository,
                        "revision": target_revision,
                        "ready": True,
                    },
                    **(
                        {
                            "drafter": {
                                "repository": paired_repository,
                                "revision": paired_revision,
                                "ready": True,
                            }
                        }
                        if paired_repository is not None
                        else {}
                    ),
                },
                "capabilities": {
                    "text_chat": True,
                    "streaming": True,
                    "tools": supports_tools,
                    "media": False,
                    "grammar": False,
                    "max_concurrency": lanes,
                },
            }
        },
    )

    @app.on_event("shutdown")
    def _close_backend() -> None:
        backend.close()

    from rapid_mlx._uvicorn import run_uvicorn

    run_uvicorn(
        app,
        host=host,
        port=port,
        log_level=uvicorn_log_level,
        timeout_keep_alive=30,
        port_explicit=port_explicit,
    )
