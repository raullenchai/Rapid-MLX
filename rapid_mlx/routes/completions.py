# SPDX-License-Identifier: Apache-2.0
"""Text completion endpoints — /v1/completions."""

import asyncio
import inspect
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from functools import partial

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from ..api.models import (
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    LegacyCompletionLogProbs,
    PromptTokensDetails,
    Usage,
)
from ..api.protocol_mapping import is_cancellation_finish_reason
from ..api.utils import extract_json_from_response
from ..config import get_config
from ..middleware.auth import check_rate_limit, verify_api_key
from ..service.helpers import (
    SSE_RESPONSE_HEADERS,
    _admission_aware_stream,
    _build_response_metrics,
    _check_admission_or_503,
    _disconnect_guard,
    _extract_streaming_token_logprobs,
    _merge_response_metrics,
    _OwnedStreamingResponse,
    _preflight_stream,
    _raise_lifecycle_cancel_or_reraise,
    _release_admission_unless_committed,
    _release_route_ownership,
    _resolve_max_tokens,
    _resolve_model_name,
    _resolve_temperature,
    _resolve_top_p,
    _stream_admission_event,
    _validate_model_name,
    _wait_with_disconnect,
    build_extended_sampling_kwargs,
    context_overflow_from_memory_error,
    dry_sampling_kwargs,
    enforce_context_length_for_prompt,
    ensure_engine_ready,
    get_engine,
    get_usage,
    prompt_compression_headers,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _engine_supports_completion_logprobs(engine) -> bool:
    structural_support = getattr(engine, "tokenizer", None) is not None and callable(
        getattr(engine, "stream_generate", None)
    )
    capability = getattr(engine, "supports_completion_logprobs", None)
    if capability is not None:
        if callable(capability):
            try:
                value = capability()
            except Exception as exc:
                logger.debug(
                    "supports_completion_logprobs capability probe failed: %s",
                    exc,
                )
                return False
            if inspect.isawaitable(value):
                close = getattr(value, "close", None)
                if callable(close):
                    close()
                return False
            return value if isinstance(value, bool) else False
        return capability if isinstance(capability, bool) else False
    return structural_support


def _require_prompt_logprobs(
    engine, *, caller_agent=None, caller_client=None, model=None
):
    if getattr(engine, "supports_prompt_logprobs", False) is not True:
        from rapid_mlx.telemetry.inference import (
            emit_capability_rejected,
            model_type_token,
        )

        emit_capability_rejected(
            "logprobs_unsupported",
            model_type=model_type_token(engine),
            model=model,
            caller_agent=caller_agent,
            caller_client=caller_client,
        )
        raise HTTPException(
            status_code=400,
            detail="echo with logprobs requires an engine supporting prompt logprobs; "
            "this engine or decoding mode cannot score prompt tokens.",
        )


def install_unsupported_completions(app, *, dependencies=None):
    """Give scoring clients a capability error on chat-only server modes."""
    app.state.supports_prompt_logprobs = False

    async def unsupported_completion(request: CompletionRequest, raw_request: Request):
        if request.echo and request.logprobs is not None:
            from rapid_mlx.telemetry.inference import request_caller_headers

            agent, client = request_caller_headers(raw_request)
            _require_prompt_logprobs(
                app.state, caller_agent=agent, caller_client=client
            )
        raise HTTPException(
            status_code=404, detail="Legacy completions are unavailable in this mode."
        )

    app.add_api_route(
        "/v1/completions",
        unsupported_completion,
        methods=["POST"],
        dependencies=dependencies or [],
    )


async def _json_object_grammar_kwargs(engine, request) -> dict:
    """Object-root constraint for ``response_format`` ``json_object`` (#6187).

    One processor per generated prompt, since it tracks that reply's state.
    Best effort: an empty dict means generate unconstrained, as before.
    """
    rf = request.response_format
    rf_type = rf.get("type") if isinstance(rf, dict) else getattr(rf, "type", None)
    if rf_type != "json_object" or request.echo or request.logprobs is not None:
        return {}
    from ..api.guided import build_json_object_logits_processor

    try:
        processor = await asyncio.to_thread(
            build_json_object_logits_processor, getattr(engine, "tokenizer", None)
        )
    except Exception:
        logger.warning("json_object constraint unavailable", exc_info=True)
        return {}
    return {} if processor is None else {"grammar_logits_processor": processor}


def _completion_engine_stream(engine, scoring, **kwargs):
    if scoring is not None:
        kwargs["_prompt_logprobs"] = scoring
    return engine.stream_generate(**kwargs)


async def _stream_completion_prompts(engine, prompts, request, **kwargs):
    completion_id = f"cmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())
    usage = None
    for index, prompt in enumerate(prompts):
        async with aclosing(
            stream_completion(engine, prompt, request, **kwargs)
        ) as stream:
            async for event in stream:
                if event.strip() == "data: [DONE]":
                    continue
                if not event.startswith("data: "):
                    yield event
                    continue
                data = json.loads(event.removeprefix("data: "))
                data["id"], data["created"] = completion_id, created
                if data.get("usage") is not None and not data.get("choices"):
                    if usage is None:
                        usage = data
                    else:
                        for key in (
                            "prompt_tokens",
                            "completion_tokens",
                            "total_tokens",
                        ):
                            usage["usage"][key] += data["usage"][key]
                    continue
                for choice in data.get("choices", []):
                    choice["index"] = index
                yield f"data: {json.dumps(data)}\n\n"
    if usage is not None:
        yield f"data: {json.dumps(usage)}\n\n"
    yield "data: [DONE]\n\n"


@router.post(
    "/v1/completions",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def create_completion(request: CompletionRequest, raw_request: Request):
    """Create a text completion."""
    from rapid_mlx.telemetry import inference as _telemetry_inference

    _caller_agent, _caller_client = _telemetry_inference.request_caller_headers(
        raw_request
    )
    _validate_model_name(request.model)
    if request.suffix:
        from rapid_mlx.telemetry.inference import emit_capability_rejected

        emit_capability_rejected(
            "fim_suffix_unsupported",
            caller_agent=_caller_agent,
            caller_client=_caller_client,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "FIM (fill-in-the-middle) 'suffix' is not supported by this "
                "server. Use the chat completions API or omit 'suffix'."
            ),
        )
    # F-152: legacy completions params that have NO implementation on
    # Rapid-MLX must fail loudly instead of returning 200 with a single
    # completion (the silent-compat lie SDKs port broken from). The
    # canonical chat-completions handler already rejects ``n > 1``;
    # mirror that here and extend to ``best_of`` (a top-k rerank knob
    # we don't implement at all). ``n == 1`` and ``best_of == 1`` are
    # the OpenAI defaults — accept them silently so well-behaved
    # clients passing the documented default don't see a 400.
    if request.n is not None and request.n > 1:
        from rapid_mlx.telemetry.inference import emit_capability_rejected

        emit_capability_rejected(
            "multi_sample_unsupported",
            caller_agent=_caller_agent,
            caller_client=_caller_client,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "n > 1 is not supported on /v1/completions. Rapid-MLX "
                "generates one completion per request — send "
                "individual requests if you need multiple samples."
            ),
        )
    if request.best_of is not None and request.best_of > 1:
        from rapid_mlx.telemetry.inference import emit_capability_rejected

        emit_capability_rejected(
            "multi_sample_unsupported",
            caller_agent=_caller_agent,
            caller_client=_caller_client,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "best_of > 1 is not supported on /v1/completions. "
                "Rapid-MLX has no server-side reranker — send "
                "individual requests and rerank client-side."
            ),
        )
    # F-153: ``logprobs`` on legacy completions is an INTEGER (top-k
    # count, 0..5 per OpenAI spec). The pydantic ``mode="before"``
    # validator on ``CompletionRequest`` already rejects the
    # chat-shape ``bool`` form with a 422; here we enforce the spec
    # range with a 400 so ``logprobs=20`` (chat-shape ``top_logprobs``
    # ceiling) doesn't slip through and DoS the server with
    # top-of-vocab work.
    if request.logprobs is not None and (request.logprobs < 0 or request.logprobs > 5):
        raise HTTPException(
            status_code=400,
            detail=(
                "logprobs must be between 0 and 5 on /v1/completions "
                "(OpenAI legacy spec)."
            ),
        )
    # R10-H4 follow-up (codex r1 MED #4 / #5): ``response_format``
    # (json_object / json_schema) cleanup strips markdown fences and
    # the legacy "Just the JSON.\n…" preamble from the wire text. But
    # ``logprobs`` on the same request is a per-generated-token cursor
    # that's byte-aligned to the EMITTED text (we pin ``text =
    # "".join(tokens_arr)`` post-decode so ``text_offset`` stays
    # spec-correct). The two contracts are incompatible: a fence-stripped
    # ``text`` no longer matches the per-token concatenation, so either
    #   (a) ``text_offset`` mis-aligns against ``text`` (silent
    #       corruption — the original codex finding),
    #   (b) ``text`` is rebuilt from the raw tokens (undoing the strip —
    #       what the pre-fix non-stream branch did), OR
    #   (c) the streaming branch silently skips JSON cleanup when
    #       logprobs is requested (the pre-fix streaming branch).
    # None of those are spec-correct. Reject the combination with a 400
    # so callers pick exactly one knob per request.
    if request.response_format is not None and request.logprobs is not None:
        rf_type = (
            getattr(request.response_format, "type", None)
            if not isinstance(request.response_format, dict)
            else request.response_format.get("type")
        )
        if rf_type in ("json_object", "json_schema"):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            "response_format=json_object is not supported "
                            "with logprobs on /v1/completions: the fence/"
                            "preamble strip rewrites the wire text, which "
                            "would mis-align text_offset against the per-"
                            "token cursor. Send response_format and "
                            "logprobs in separate requests."
                        ),
                        "type": "invalid_request_error",
                        "code": "unsupported_combination",
                        "param": "response_format",
                    }
                },
            )
    # R10-J round-3 (codex r3 MED #4): ``response_format=json_object``
    # / ``json_schema`` combined with ``echo=true`` is a contradiction.
    # The finalize-time fence-strip only runs when ``not request.echo``
    # (lines L491 / L693) — by design, since the prompt prefix is NOT
    # JSON and stripping fences out of it would corrupt the echoed
    # text. But that means the request is accepted as "yes, JSON
    # cleanup will run" and then silently returns prompt-prefixed
    # fenced text, breaking the structured-output contract callers
    # explicitly opted into. Reject the combination with a 400 so
    # they pick exactly one knob per request (same pattern as the
    # response_format + logprobs reject below).
    if request.response_format is not None and request.echo:
        rf_type = (
            getattr(request.response_format, "type", None)
            if not isinstance(request.response_format, dict)
            else request.response_format.get("type")
        )
        if rf_type in ("json_object", "json_schema"):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            "response_format is not supported with "
                            "echo=true on /v1/completions: echo returns "
                            "the prompt prefix verbatim and JSON "
                            "cleanup cannot run on prompt text. Send "
                            "response_format and echo in separate "
                            "requests."
                        ),
                        "type": "invalid_request_error",
                        "code": "unsupported_combination",
                        "param": "response_format",
                    }
                },
            )
    # R10-J (codex r10-G/H r2 HIGH #1): ``response_format={"type":
    # "json_schema"}`` on the legacy ``/v1/completions`` lane is NOT
    # actually enforced. The route only post-strips fences via
    # ``extract_json_from_response`` (R10-H4); it does NOT route through
    # guided generation (``extract_json_schema_for_guided``) and does
    # NOT validate the output against the schema. A caller setting
    # ``json_schema.strict=true`` therefore gets HTTP 200 with
    # schema-INVALID text — the silent ``strict=true`` violation class
    # the chat lane already 400s on (see ``routes/chat.py`` r3
    # BLOCKING #2 + ``is_strict_json_schema`` enforcement).
    #
    # Wiring guided generation through the legacy completions lane is
    # a separate refactor (the lane never had FSM constraints; chat
    # owns the strict path). The conservative, spec-correct fix is to
    # reject ``json_schema`` here with a 400 that points callers at
    # the chat lane. ``json_object`` keeps working — it has no schema
    # to validate, the fence-strip is sufficient — so this is a
    # surgical close of the strict-schema gap only.
    if request.response_format is not None and request.logprobs is None:
        rf_type = (
            getattr(request.response_format, "type", None)
            if not isinstance(request.response_format, dict)
            else request.response_format.get("type")
        )
        if rf_type == "json_schema":
            from rapid_mlx.telemetry.inference import emit_capability_rejected

            emit_capability_rejected(
                "structured_output_unsupported",
                reject_reason="format_type_unsupported",
                caller_agent=_caller_agent,
                caller_client=_caller_client,
            )
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            "response_format=json_schema is not supported "
                            "on the legacy /v1/completions lane: this "
                            "route does not route through guided "
                            "generation and cannot enforce strict=true "
                            "schema validation. Use /v1/chat/completions "
                            "for json_schema (it owns the strict path), "
                            "or send response_format=json_object on "
                            "/v1/completions if loose JSON is acceptable."
                        ),
                        "type": "invalid_request_error",
                        "code": "unsupported_response_format",
                        "param": "response_format",
                    }
                },
            )
    # R15 task #310: streaming + list-prompt is silently broken —
    # the streaming branch below only ever calls the engine with
    # ``prompts[0]`` (line 357-ish), so a client sending
    # ``{"prompt":["a","b","c"], "stream": true}`` would only see
    # SSE chunks for the FIRST prompt while the non-streaming path
    # returns N completions. Reject with a clear 400 so callers
    # send one request per prompt rather than silently dropping
    # data. Single-prompt streaming (``prompt:"a"``) keeps working;
    # list-prompt non-streaming (``stream:false``) keeps working.
    if (
        request.stream
        and isinstance(request.prompt, list)
        and len(request.prompt) > 1
        and not (request.echo and request.logprobs is not None)
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": (
                        "stream=true with a prompt array is not "
                        "supported on /v1/completions: send one request "
                        "per prompt. Set stream=false to receive all "
                        "completions in a single non-streamed response."
                    ),
                    "type": "invalid_request_error",
                    "code": "unsupported_combination",
                    "param": "stream",
                }
            },
        )
    engine = get_engine(request.model)
    # Capture the model identity with the engine for the v2 inference event;
    # resolving it at completion could observe a mid-request model swap.
    from rapid_mlx.telemetry.model_id import engine_telemetry_id

    _served_telemetry_id = engine_telemetry_id(engine)
    await ensure_engine_ready(engine)

    # Pre-flight admission gate (C4). Reservation is released by the
    # ``finally`` block below; on the streaming path we flip
    # ``_admission_committed`` to True so ``_disconnect_guard`` owns
    # the release once the SSE generator closes. Closes the codex R3
    # leak where any HTTPException between this call and the
    # streaming/non-streaming helper pinned the slot until restart.
    _admission_committed = False
    _admission_acquired = False
    try:
        _check_admission_or_503(engine)
        _admission_acquired = True
        # Handle single prompt or list of prompts
        prompts = (
            request.prompt if isinstance(request.prompt, list) else [request.prompt]
        )

        # --- Detailed request logging ---
        # R-05 (PyPI 0.8.6 dogfood, liang-r2 L2-001): INFO-level logs
        # MUST NOT carry user prompt content. Pre-fix this line emitted
        # ``prompt_preview="my secret password is hunter2"`` straight to
        # the INFO stream — anyone with log-aggregator read access could
        # harvest credentials. The chat / anthropic / responses lanes
        # already split metadata (counts) at INFO and the content
        # preview at DEBUG; legacy completions just skipped the parity.
        # Match the chat lane: INFO carries counts only, DEBUG carries
        # a 300-char preview behind the operator-controlled log-level
        # dial. (Server's default level is INFO, so the preview no
        # longer reaches production log aggregators without an explicit
        # opt-in.)
        n_prompts = len(prompts)
        prompt_len = sum(len(p) for p in prompts)
        logger.info(
            f"[REQUEST] POST /v1/completions stream={request.stream} "
            f"model={request.model!r} max_tokens={request.max_tokens} "
            f"temp={request.temperature} n_prompts={n_prompts} "
            f"prompt_chars={prompt_len}"
        )
        prompt_preview = prompts[0][:300] if prompts else "(empty)"
        logger.debug(f"[REQUEST] prompt preview: {prompt_preview!r}")

        # Context-length pre-check — same DoS gate the chat/anthropic/
        # responses routes enforce. Raw-prompt API skips chat templating
        # but the prompt-token budget still applies. Iterate the list
        # form because each entry hits prefill independently. See
        # ``service/helpers.py::enforce_context_length_for_prompt``.
        _resolved_max = _resolve_max_tokens(request.max_tokens)
        for _p in prompts:
            _clamped_max = enforce_context_length_for_prompt(
                engine,
                _p,
                max_tokens=_resolved_max,
                telemetry_model=_served_telemetry_id,
                caller_agent=_caller_agent,
                caller_client=_caller_client,
            )
            if _clamped_max is not None:
                _resolved_max = _clamped_max
        request.max_tokens = _resolved_max

        # Codex r2/r3 BLOCKING: engine capability guard for ``logprobs``
        # applies to BOTH streaming and non-streaming paths. Without
        # this check on the streaming branch, the AttributeError fires
        # inside the SSE generator (already-committed
        # ``StreamingResponse``) and clients see an EventSource that
        # disconnects after the first chunk instead of a controlled
        # 501. Lift to the top so both branches are covered.
        _want_logprobs = request.logprobs is not None
        if request.echo and _want_logprobs:
            _require_prompt_logprobs(
                engine,
                caller_agent=_caller_agent,
                caller_client=_caller_client,
                model=_served_telemetry_id,
            )
        if _want_logprobs and not _engine_supports_completion_logprobs(engine):
            from rapid_mlx.telemetry.inference import (
                emit_capability_rejected,
                model_type_token,
            )

            emit_capability_rejected(
                "logprobs_unsupported",
                model_type=model_type_token(engine),
                model=_served_telemetry_id,
                caller_agent=_caller_agent,
                caller_client=_caller_client,
            )
            raise HTTPException(
                status_code=501,
                detail=(
                    "logprobs requested but this engine does not expose "
                    "the streaming logprobs extraction path "
                    "(``stream_generate`` + ``tokenizer``). Reissue "
                    "without ``logprobs`` or use a model that supports "
                    "per-token distributions."
                ),
            )

        if request.echo and _want_logprobs:
            from ..prompt_logprobs import prompt_token_spans

            # Validate every list entry before committing any SSE headers or
            # starting generation, including a failure after a valid prompt.
            def validate_prompt_offsets():
                for prompt in prompts:
                    prompt_token_spans(
                        prompt, engine.tokenizer, engine.tokenizer.encode(prompt)
                    )

            try:
                await asyncio.to_thread(validate_prompt_offsets)
            except ValueError as exc:
                from rapid_mlx.telemetry.inference import (
                    emit_capability_rejected,
                    model_type_token,
                )

                emit_capability_rejected(
                    "logprobs_unsupported",
                    model_type=model_type_token(engine),
                    model=_served_telemetry_id,
                    caller_agent=_caller_agent,
                    caller_client=_caller_client,
                )
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        mongrel_kv_kwargs: dict = {}
        if (
            request.mongrel_kv is not None
            or request.mongrel_kv_page is not None
            or request.mongrel_kv_pos_offset is not None
        ):
            from ..mongrelkv import prepare_route_mongrel_kv_kwargs

            if len(prompts) != 1:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV injection supports a single prompt per /v1/completions request",
                )
            _comp_tok_count = (
                len(engine.tokenizer.encode(prompts[0]))
                if hasattr(engine, "tokenizer") and engine.tokenizer is not None
                else None
            )
            mongrel_kv_kwargs = prepare_route_mongrel_kv_kwargs(
                request,
                engine,
                cfg=get_config(),
                model_key=_served_telemetry_id or request.model,
                num_prompt_tokens=_comp_tok_count,
                is_completions=True,
            )
            _mk_comp_prep = mongrel_kv_kwargs.get("mongrel_kv")
            if _mk_comp_prep is not None and _comp_tok_count is not None:
                from ..mongrelkv import prepared_mongrel_kv_injected_tokens
                from ..service.helpers import enforce_context_length

                _mk_comp_inj = prepared_mongrel_kv_injected_tokens(_mk_comp_prep)
                if _mk_comp_inj > 0:
                    _clamped_comp = enforce_context_length(
                        engine,
                        _comp_tok_count + _mk_comp_inj,
                        max_tokens=request.max_tokens,
                        telemetry_model=_served_telemetry_id,
                        caller_agent=_caller_agent,
                        caller_client=_caller_client,
                    )
                    if _clamped_comp is not None:
                        request.max_tokens = _clamped_comp

        if request.stream:
            # C-01 force-abort: holder list the engine populates with
            # the admitted scheduler request id; the disconnect_guard
            # reads it and force-calls scheduler.abort_request on
            # client disconnect (closes the Astrid r3 hang where the
            # generator-close cascade alone left ~6144 tokens of
            # runaway generation eating GPU after the client RST'd).
            _completion_rid_holder: list[str | None] = [None]
            _admitted_stream = await _preflight_stream(
                (
                    partial(stream_completion, engine, prompts[0], request)
                    if len(prompts) == 1
                    else partial(_stream_completion_prompts, engine, prompts, request)
                )(
                    request_id_holder=_completion_rid_holder,
                    served_telemetry_id=_served_telemetry_id,
                    mongrel_kv_kwargs=mongrel_kv_kwargs or None,
                    caller_agent=raw_request.headers.get("user-agent")
                    if raw_request is not None
                    else None,
                    caller_client=raw_request.headers.get("x-rapid-client")
                    if raw_request is not None
                    else None,
                ),
                raw_request,
                engine=engine,
                request_id_holder=_completion_rid_holder,
                timeout=request.timeout,
            )
            _admission_committed = True
            return _OwnedStreamingResponse(
                _disconnect_guard(
                    _admitted_stream,
                    raw_request,
                    engine=engine,
                    request_id_holder=_completion_rid_holder,
                ),
                media_type="text/event-stream",
                headers=SSE_RESPONSE_HEADERS,
            )

        # Non-streaming response with timing and timeout
        start_time = time.perf_counter()
        timeout = request.timeout or get_config().default_timeout
        choices = []
        total_completion_tokens = 0
        total_prompt_tokens = 0
        total_cached_tokens = 0
        completed_outputs = []

        extended_kwargs = build_extended_sampling_kwargs(request)
        if mongrel_kv_kwargs:
            extended_kwargs.update(mongrel_kv_kwargs)
        extended_kwargs.update(dry_sampling_kwargs(engine, request))

        # F-152/F-153: ``logprobs`` is an integer (top-k count). When
        # non-None we route through ``stream_generate`` to accumulate
        # per-token distributions chunk by chunk (the same pattern
        # ``routes/chat.py`` uses for ``logprobs=true, top_logprobs=K``
        # — the non-streaming ``generate`` path doesn't surface the
        # per-step ``mx.array`` distributions a top-k logprobs payload
        # needs). ``logprobs=0`` is a valid OpenAI request that asks
        # for the sampled-token logprob WITHOUT alternatives — we
        # still need ``_extract_streaming_token_logprobs`` to surface
        # the sampled probability, but pass ``effective_top_k=1`` to
        # avoid the ``argpartition(-0)[-0:]``-returns-full-vocab
        # pre-existing footgun in ``_extract_token_logprob`` (chat
        # route side-steps this by gating ``logprobs && top_logprobs``;
        # we have to handle ``top_k=0`` explicitly). The resulting
        # ``top_logprobs`` dict is stripped to ``{}`` below so the
        # response shape stays spec-correct.
        want_logprobs = request.logprobs is not None
        top_k_logprobs = request.logprobs or 0
        effective_top_k = max(1, top_k_logprobs)

        # Engine capability guard for ``logprobs`` is enforced earlier
        # (top of the route, covers both streaming + non-streaming).

        for i, prompt in enumerate(prompts):
            scoring = None
            if request.echo and want_logprobs:
                from ..prompt_logprobs import PromptLogprobs

                scoring = PromptLogprobs(top_k_logprobs)
            token_logprobs_list = []
            if want_logprobs:
                # Accumulate streaming chunks; the engine emits one
                # GenerationOutput per generated token (or per flush
                # under ``stream_interval > 1`` — the helper's per-step
                # iteration handles both shapes; see
                # ``service/helpers.py::_extract_streaming_token_logprobs``).
                output = None
                _accum_text_parts: list[str] = []
                _stream_yielded = False
                stream_iter = (
                    engine.stream_generate
                    if scoring is None
                    else partial(_completion_engine_stream, engine, scoring)
                )(
                    prompt=prompt,
                    max_tokens=_resolve_max_tokens(request.max_tokens),
                    temperature=_resolve_temperature(request.temperature),
                    top_p=_resolve_top_p(request.top_p),
                    stop=request.stop_sequences(),
                    **extended_kwargs,
                )

                async def _drain_stream(it=stream_iter):
                    nonlocal output, _stream_yielded
                    async for chunk in it:
                        _stream_yielded = True
                        output = chunk
                        # B023 is a false positive here: the closure is
                        # invoked synchronously inside the same loop
                        # iteration via ``await _wait_with_disconnect``
                        # below, so ``_accum_text_parts`` /
                        # ``token_logprobs_list`` always reference the
                        # current iteration's bindings. Suppress so the
                        # ruff baseline stays clean.
                        _accum_text_parts.append(chunk.new_text or "")  # noqa: B023
                        token_logprobs_list.extend(  # noqa: B023
                            _extract_streaming_token_logprobs(
                                chunk, engine.tokenizer, effective_top_k
                            )
                        )
                    return output

                output = await _wait_with_disconnect(
                    _drain_stream(), raw_request, timeout=timeout
                )
                # Codex r2/r3 BLOCKING: ``_wait_with_disconnect``
                # returns ``None`` on client disconnect, on timeout,
                # OR when ``_drain_stream`` exits cleanly without
                # yielding any chunks. Disambiguate three cases:
                #   1. ``_stream_yielded`` — at least one chunk
                #      reached us; bailing now is a mid-flight
                #      disconnect or timeout → 499.
                #   2. ``await raw_request.is_disconnected()`` — the
                #      client closed BEFORE the first chunk; also
                #      499. (Codex r3 BLOCKING #2: without this
                #      check, a disconnect-before-first-token was
                #      misclassified as a successful empty
                #      completion.)
                #   3. Otherwise — engine genuinely returned an empty
                #      stream; synthesize an empty ``GenerationOutput``
                #      so the response matches OpenAI's empty-
                #      completion shape.
                if output is None:
                    if _stream_yielded:
                        return Response(status_code=499)
                    try:
                        client_gone = await raw_request.is_disconnected()
                    except Exception:
                        client_gone = False
                    if client_gone:
                        return Response(status_code=499)
                    from ..engine.base import GenerationOutput

                    output = GenerationOutput(
                        text="",
                        finish_reason="stop",
                        prompt_tokens=0,
                        completion_tokens=0,
                    )
                # The stream's last chunk carries the aggregate text on
                # the LLM engine path (it's accumulated by
                # ``RequestOutput.output_text``), but the MLLM
                # scheduler historically populated only the per-chunk
                # ``new_text`` — fold the accumulated parts to cover
                # both paths.
                final_text = output.text or "".join(_accum_text_parts)
            else:
                output = await _wait_with_disconnect(
                    engine.generate(
                        prompt=prompt,
                        max_tokens=_resolve_max_tokens(request.max_tokens),
                        temperature=_resolve_temperature(request.temperature),
                        top_p=_resolve_top_p(request.top_p),
                        stop=request.stop_sequences(),
                        **extended_kwargs,
                        **await _json_object_grammar_kwargs(engine, request),
                    ),
                    raw_request,
                    timeout=timeout,
                )
                if output is None:
                    return Response(status_code=499)  # Client closed request
                final_text = output.text

            # F-152: ``echo:true`` prepends the prompt to the response
            # text (legacy OpenAI behaviour — used by eval harnesses
            # like ``lm-evaluation-harness`` to score prompt-conditioned
            # token log-probs). Cheap to implement (just a string
            # concat); without it the silent-drop pre-fix made every
            # eval that depends on the prompt prefix score garbage.
            if request.echo:
                final_text = prompt + final_text

            # R10-H4 (R9-H2 carry) — chat-lane parity for
            # ``response_format=json_object`` / ``json_schema`` on the
            # sync ``/v1/completions`` path. Pre-fix the field was
            # silently dropped (PR #844 wired the streaming fence-strip
            # only on /v1/chat/completions); vlad r10-R1 + bo r10-R1
            # confirmed the leak with markdown ``` ```json `` fences in
            # the ``text`` reply. The chat lane peels the wrapper via
            # ``extract_json_from_response`` at finalize time; mirror
            # that here BEFORE the legacy-logprobs alignment block so
            # the ``text_offset`` cursor lines up against the wire-
            # canonical (post-fence-strip) ``text`` field. Echo
            # responses are passed through unchanged because the prompt
            # prefix is NOT JSON.
            if request.response_format and final_text and not request.echo:
                rf_type = (
                    getattr(request.response_format, "type", None)
                    if not isinstance(request.response_format, dict)
                    else request.response_format.get("type")
                )
                if rf_type in ("json_object", "json_schema"):
                    final_text = extract_json_from_response(final_text)

            # Build the legacy logprobs payload per OpenAI spec: four
            # parallel arrays keyed positionally per generated token.
            #
            # Codex r2 BLOCKING #3: ``text_offset`` is documented as
            # offsets into ``choices[0].text``. We compute offsets
            # cumulatively from ``len(decoded_token)`` so they
            # ALWAYS align with ``"".join(tokens_arr)``. When
            # ``output.text`` differs from that concatenation
            # (whitespace normalization in ``clean_output_text``,
            # tokenizer-side cleanup) the spec-correct move is to
            # surface the token-concatenated text as ``text`` so
            # ``text_offset`` is byte-exact against the field it
            # references. Falls back to ``output.text`` only when no
            # token entries were captured (empty stream / engine
            # quirk).
            choice_logprobs = None
            if want_logprobs:
                tokens_arr: list[str] = []
                token_lps: list[float | None] = []
                top_lps: list[dict[str, float] | None] = []
                text_offset: list[int] = []
                offset = 0
                if scoring is not None:
                    from ..prompt_logprobs import legacy_prompt_logprobs

                    prefix = await asyncio.to_thread(
                        legacy_prompt_logprobs, prompt, engine.tokenizer, scoring
                    )
                    tokens_arr.extend(prefix["tokens"])
                    token_lps.extend(prefix["token_logprobs"])
                    top_lps.extend(prefix["top_logprobs"])
                    text_offset.extend(prefix["text_offset"])
                    offset = len(prompt)
                for entry in token_logprobs_list:
                    tokens_arr.append(entry.token)
                    token_lps.append(entry.logprob)
                    # ``logprobs=0`` per OpenAI spec asks for the
                    # sampled-token logprob WITHOUT any alternatives.
                    # ``effective_top_k=1`` above means
                    # ``entry.top_logprobs`` carries a single-element
                    # list; strip it so the response shape matches
                    # what a real OpenAI call returns (``{}``).
                    if top_k_logprobs == 0:
                        top_lps.append({})
                    else:
                        top_lps.append(
                            {tl.token: tl.logprob for tl in (entry.top_logprobs or [])}
                        )
                    text_offset.append(offset)
                    offset += len(entry.token)
                choice_logprobs = LegacyCompletionLogProbs(
                    tokens=tokens_arr,
                    token_logprobs=token_lps,
                    top_logprobs=top_lps,
                    text_offset=text_offset,
                )
                # Pin ``final_text`` to the token concatenation so
                # ``text_offset`` is byte-exact. Skip when no tokens
                # were captured (e.g. engine quirk that yielded
                # ``new_text`` without ``new_token_ids``) — keep the
                # accumulated raw text in that case.
                if tokens_arr:
                    final_text = "".join(tokens_arr)

            choices.append(
                CompletionChoice(
                    index=i,
                    text=final_text,
                    finish_reason=output.finish_reason,
                    logprobs=choice_logprobs,
                )
            )
            completed_outputs.append(output)
            total_completion_tokens += output.completion_tokens
            total_prompt_tokens += (
                output.prompt_tokens if hasattr(output, "prompt_tokens") else 0
            )
            total_cached_tokens += getattr(output, "cached_tokens", 0) or 0

        if is_cancellation_finish_reason(output.finish_reason):
            return Response(status_code=499)

        elapsed = time.perf_counter() - start_time
        tokens_per_sec = total_completion_tokens / elapsed if elapsed > 0 else 0
        logger.info(
            f"Completion: {total_prompt_tokens} prompt + {total_completion_tokens} completion tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"
        )

        comp_response = CompletionResponse(
            model=_resolve_model_name(request.model),
            choices=choices,
            usage=Usage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
                prompt_tokens_details=(
                    PromptTokensDetails(cached_tokens=total_cached_tokens)
                    if total_cached_tokens
                    else None
                ),
            ),
            metrics=_merge_response_metrics(completed_outputs),
        )
        response = Response(
            content=comp_response.model_dump_json(exclude_none=True),
            media_type="application/json",
            # #4092: announce a PFlash-compressed prompt.
            headers=prompt_compression_headers(comp_response.metrics) or None,
        )
        from rapid_mlx.telemetry import inference as _telemetry_inference

        caller_agent, caller_client = _telemetry_inference.request_caller_headers(
            raw_request
        )
        _telemetry_inference.emit_completed_request(
            model=_served_telemetry_id or "<custom>",
            endpoint="/v1/completions",
            caller_agent=caller_agent,
            caller_client=caller_client,
            result="ok",
        )
        return response
    except asyncio.CancelledError as exc:
        _raise_lifecycle_cancel_or_reraise(engine, exc)
    except HTTPException:
        raise
    except Exception as exc:
        from rapid_mlx.telemetry import inference as _telemetry_inference

        _telemetry_inference.emit_completed_request(
            model=_served_telemetry_id or "<custom>",
            endpoint="/v1/completions",
            caller_agent=(
                raw_request.headers.get("user-agent")
                if raw_request is not None
                else None
            ),
            caller_client=(
                raw_request.headers.get("x-rapid-client")
                if raw_request is not None
                else None
            ),
            result="failed",
            error_class=_telemetry_inference.classify_inference_failure(exc),
        )
        from ..request import (
            InferenceAbortedError,
            inference_aborted_http_exception,
        )

        _memory_error = context_overflow_from_memory_error(engine, exc)
        if _memory_error is not None:
            raise _memory_error from exc
        if isinstance(exc, InferenceAbortedError):
            raise inference_aborted_http_exception(exc) from exc
        raise
    finally:
        _release_route_ownership(
            engine,
            admission_acquired=_admission_acquired,
            committed=_admission_committed,
            release_admission=_release_admission_unless_committed,
        )


async def stream_completion(
    engine,
    prompt: str,
    request: CompletionRequest,
    *,
    request_id_holder: list | None = None,
    caller_agent: str | None = None,
    caller_client: str | None = None,
    served_telemetry_id: str | None = None,
    mongrel_kv_kwargs: dict | None = None,
) -> AsyncIterator[str]:
    """Stream completion response.

    Args:
        request_id_holder: C-01 force-abort plumbing. When provided,
            forwarded as a kwarg to ``engine.stream_generate`` so the
            engine writes the admitted scheduler request id into
            ``holder[0]``. The route's ``_disconnect_guard`` reads the
            same holder to force-call ``scheduler.abort_request`` on
            client disconnect. ``None`` (default) is a no-op.
    """
    extended_kwargs = build_extended_sampling_kwargs(request)
    extended_kwargs.update(dry_sampling_kwargs(engine, request))
    # C-01: pass the holder through so the engine can publish the
    # scheduler request id without changing every engine signature.
    if request_id_holder is not None:
        extended_kwargs["request_id_holder"] = request_id_holder
    if mongrel_kv_kwargs:
        extended_kwargs.update(mongrel_kv_kwargs)
    extended_kwargs.update(await _json_object_grammar_kwargs(engine, request))

    # F-152: ``echo`` on the streaming path emits the prompt as the
    # FIRST SSE chunk, then continues with generated tokens. Without
    # this initial chunk, the streaming branch ignored ``echo`` even
    # after the non-streaming branch was fixed — a silent split-brain
    # SDK clients would discover only at runtime.
    model_name = _resolve_model_name(request.model)
    # F-154: every SSE chunk in a single streamed completion shares
    # one ``cmpl-XXXX`` id (per OpenAI legacy /v1/completions spec).
    # Pre-fix this branch minted a fresh id at every yield point —
    # client-side aggregators that key on ``id`` to correlate chunks
    # to a request treated each chunk as a separate response, making
    # cross-chunk assembly impossible. ``/v1/chat/completions``
    # already shares one ``chatcmpl-XXXX`` across all chunks; this
    # change brings the legacy route to parity. ``created`` is also
    # captured once so all chunks report the same start timestamp.
    completion_id = f"cmpl-{uuid.uuid4().hex[:8]}"
    created_ts = int(time.time())
    scoring = None
    if request.echo and request.logprobs is not None:
        from ..prompt_logprobs import PromptLogprobs

        scoring = PromptLogprobs(request.logprobs)
    if request.echo and scoring is None:
        echo_data = {
            "id": completion_id,
            "object": "text_completion",
            "created": created_ts,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "text": prompt,
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(echo_data)}\n\n"

    # F-152: ``logprobs`` on streaming surfaces per-chunk top-k
    # alternatives in the spec-correct legacy shape (four parallel
    # arrays). Each SSE chunk represents one (or a few) generated
    # tokens; emit a fresh ``logprobs`` object per chunk keyed to
    # those token(s) only. Cumulative ``text_offset`` is preserved
    # across chunks so client-side accumulators can concat directly.
    want_logprobs = request.logprobs is not None
    top_k_logprobs = request.logprobs or 0
    effective_top_k = max(1, top_k_logprobs)  # see non-stream branch
    text_offset_cursor = len(prompt) if scoring is not None else 0

    # D-SSE-USAGE: capture the engine-reported usage from the final
    # ``GenerationOutput`` so the dedicated trailing usage chunk (only
    # emitted when ``stream_options.include_usage=true``) can read it
    # AFTER the per-token loop has finished. Pre-fix this code attached
    # usage to the finish chunk unconditionally — see comment further
    # down at the chunk-build site.
    _final_usage = None
    _final_metrics = None

    # R10-H4 (R9-H2 carry) — chat-lane parity for json-mode streaming.
    # Pre-fix the streaming path emitted raw tokens that decoded as
    # ``Just the JSON.\nAnswer:\n{"answer":42}\n\n```json\n{"answer":42}\n``` ``
    # joined on the wire (vlad r10-R1 + bo r10-R1). The chat lane runs
    # a full state-machine fence-strip in ``StreamingPostProcessor``;
    # the legacy completions surface uses a simpler model — buffer the
    # text chunks AND run ``extract_json_from_response`` at finalize,
    # emitting one consolidated content delta + the finish marker.
    # Trade-off: clients lose per-token streaming granularity in
    # json-mode (acceptable; structured-output clients don't pipeline
    # partial JSON anyway), but they ALSO never see the markdown
    # wrapper that the non-stream path strips. Echo / logprobs flows
    # bypass this scrub: echo prepends the raw prompt (not JSON), and
    # legacy logprobs needs per-chunk text alignment with the tokens
    # array — both are incompatible with the post-hoc fence-strip.
    # ``want_logprobs`` is left in the gate as defense-in-depth: the
    # route-entry validator already 400s ``response_format + logprobs``,
    # so this branch is unreachable on the wire. Keep it so a future
    # refactor that loosens the upstream gate doesn't silently re-open
    # the streaming bypass codex r1 MED #5 originally flagged.
    _json_mode = False
    if request.response_format and not request.echo and not want_logprobs:
        rf_type = (
            getattr(request.response_format, "type", None)
            if not isinstance(request.response_format, dict)
            else request.response_format.get("type")
        )
        _json_mode = rf_type in ("json_object", "json_schema")
    _buffered_text = ""
    _buffered_finish_reason: str | None = None

    from rapid_mlx.telemetry import inference as _telemetry_inference

    extended_kwargs["request_admitted_event"] = _stream_admission_event()
    _generation_stream = _telemetry_inference.emit_failed_on_stream_error(
        (
            engine.stream_generate
            if scoring is None
            else partial(_completion_engine_stream, engine, scoring)
        )(
            prompt=prompt,
            max_tokens=_resolve_max_tokens(request.max_tokens),
            temperature=_resolve_temperature(request.temperature),
            top_p=_resolve_top_p(request.top_p),
            stop=request.stop_sequences(),
            **extended_kwargs,
        ),
        model=served_telemetry_id or "<custom>",
        endpoint="/v1/completions",
        caller_agent=caller_agent,
        caller_client=caller_client,
    )
    async for output in _admission_aware_stream(_generation_stream):
        if scoring is not None:
            from ..prompt_logprobs import legacy_prompt_logprobs

            prefix = await asyncio.to_thread(
                legacy_prompt_logprobs, prompt, engine.tokenizer, scoring
            )
            echo_data = {
                "id": completion_id,
                "object": "text_completion",
                "created": created_ts,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": prompt,
                        "finish_reason": None,
                        "logprobs": prefix,
                    }
                ],
            }
            yield f"data: {json.dumps(echo_data)}\n\n"
            scoring = None
        if _json_mode:
            # Buffer the text and finish_reason; emit at stream end.
            _buffered_text += output.new_text or ""
            if output.finished:
                _final_usage = get_usage(output)
                _final_metrics = _build_response_metrics(output)
                _buffered_finish_reason = output.finish_reason
            continue
        if output.finished and is_cancellation_finish_reason(output.finish_reason):
            return
        choice = {
            "index": 0,
            "text": output.new_text,
            "finish_reason": output.finish_reason if output.finished else None,
        }
        if want_logprobs:
            entries = _extract_streaming_token_logprobs(
                output, engine.tokenizer, effective_top_k
            )
            if entries:
                tokens_arr = []
                token_lps = []
                top_lps: list[dict[str, float]] = []
                text_offsets = []
                for entry in entries:
                    tokens_arr.append(entry.token)
                    token_lps.append(entry.logprob)
                    if top_k_logprobs == 0:
                        top_lps.append({})
                    else:
                        top_lps.append(
                            {tl.token: tl.logprob for tl in (entry.top_logprobs or [])}
                        )
                    text_offsets.append(text_offset_cursor)
                    text_offset_cursor += len(entry.token)
                choice["logprobs"] = {
                    "tokens": tokens_arr,
                    "token_logprobs": token_lps,
                    "top_logprobs": top_lps,
                    "text_offset": text_offsets,
                }
                # Codex r3 BLOCKING #3: pin chunk ``text`` to the
                # token concatenation so ``text_offset`` is byte-
                # exact against the field it references (matches the
                # non-streaming path's alignment fix). Without this
                # rebind, ``output.new_text`` may differ from
                # ``"".join(tokens_arr)`` after tokenizer cleanup
                # or whitespace normalization, and clients that
                # slice ``chunk.text[offset:offset+len(token)]``
                # would read garbage.
                choice["text"] = "".join(tokens_arr)
        # F-154: reuse ``completion_id`` / ``created_ts`` minted once
        # above so every chunk shares the same id+timestamp — matches
        # the OpenAI legacy /v1/completions spec and brings parity with
        # the ``/v1/chat/completions`` SSE path.
        data = {
            "id": completion_id,
            "object": "text_completion",
            "created": created_ts,
            "model": model_name,
            "choices": [choice],
        }
        # D-SSE-USAGE: capture usage from the engine but DO NOT attach
        # it to this finish chunk — the OpenAI streaming spec says
        # ``usage`` is opt-in via ``stream_options.include_usage=true``
        # and, when opted in, MUST appear ONLY on a dedicated trailing
        # chunk with empty ``choices``. Pre-fix this branch ALWAYS
        # attached usage to the finish chunk, double-counting on
        # aggregating clients (LangChain / AI-SDK / vercel-ai-stream).
        if output.finished:
            _final_usage = get_usage(output)
            _final_metrics = _build_response_metrics(output)
            if _final_metrics is not None:
                data["metrics"] = _final_metrics.model_dump(exclude_none=True)
        yield f"data: {json.dumps(data)}\n\n"

    # R10-H4: json-mode buffered emit. Run ``extract_json_from_response``
    # on the assembled text (mirrors the non-stream sync path), then
    # ship a single consolidated text delta followed by a finish
    # marker. The chat lane's streaming state-machine variant is
    # overkill here — legacy completions has no reasoning/tool channel
    # and clients consuming json-mode don't expect partial-JSON
    # streaming anyway.
    if _json_mode:
        if is_cancellation_finish_reason(_buffered_finish_reason):
            return
        cleaned = extract_json_from_response(_buffered_text) if _buffered_text else ""
        # Emit content + finish in a single chunk for symmetry with
        # the non-stream sync path; if the buffer is empty (model
        # produced no output), still emit a finish-only chunk so the
        # client sees the terminal marker.
        final_choice = {
            "index": 0,
            "text": cleaned,
            "finish_reason": _buffered_finish_reason or "stop",
        }
        final_data = {
            "id": completion_id,
            "object": "text_completion",
            "created": created_ts,
            "model": model_name,
            "choices": [final_choice],
        }
        if _final_metrics is not None:
            final_data["metrics"] = _final_metrics.model_dump(exclude_none=True)
        yield f"data: {json.dumps(final_data)}\n\n"

    # Dedicated trailing usage chunk (OpenAI spec — empty ``choices``,
    # populated ``usage``). Only emitted when the caller opted in via
    # ``stream_options.include_usage=true``; otherwise the field is
    # omitted from the wire entirely. Mirrors the trailing usage chunk
    # on ``/v1/chat/completions`` so SDK shape is identical across
    # both endpoints.
    if (
        _final_usage is not None
        and request.stream_options is not None
        and request.stream_options.include_usage
    ):
        usage_data = {
            "id": completion_id,
            "object": "text_completion",
            "created": created_ts,
            "model": model_name,
            "choices": [],
            "usage": _final_usage.model_dump(exclude_none=True),
        }
        yield f"data: {json.dumps(usage_data)}\n\n"

    yield "data: [DONE]\n\n"

    from rapid_mlx.telemetry import inference as _telemetry_inference

    _telemetry_inference.emit_completed_request(
        model=served_telemetry_id or "<custom>",
        endpoint="/v1/completions",
        caller_agent=caller_agent,
        caller_client=caller_client,
        result="ok",
    )
