# SPDX-License-Identifier: Apache-2.0
"""Embeddings endpoint."""

import asyncio
import base64
import json
import logging
import math
import time
from typing import cast

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from ..api.models import (
    EmbeddingRequest,
    EmbeddingResponse,
)
from ..config import get_config
from ..middleware.auth import check_rate_limit, verify_api_key
from ._mlx_worker import RetrievalWorkerBusyError, run_on_mlx_worker

try:  # optional: ~11x faster than json.dumps on a large float payload
    import orjson as _orjson
except ImportError:  # pragma: no cover - falls back to the stdlib encoder below
    _orjson = None


def _float32_rows(vectors) -> np.ndarray:
    """One contiguous float32 view of an embedding batch.

    Preserves the failure semantics `json.dumps(..., allow_nan=False)` had: a
    non-finite value is an error, never the `null` orjson would write and
    never a silent NaN handed to a vector store.
    """
    rows = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(rows).all():
        raise ValueError("Out of range float values are not JSON compliant")
    return rows


logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/v1/embeddings",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
    response_model=EmbeddingResponse,
)
async def create_embeddings(
    request: EmbeddingRequest, raw_request: Request
) -> Response:
    """Create embeddings for the given input text(s)."""
    from ..embedding import (
        EMBEDDINGS_EXTRA_HTTP_INSTALL_HINT,
        EmbeddingInputTooLongError,
        EmbeddingUnsupportedMediaError,
    )
    from ..server import load_embedding_model

    cfg = get_config()
    max_inputs = getattr(cfg, "embedding_max_inputs", 2048)
    raw_input = request.input
    input_count = (
        len(raw_input)
        if isinstance(raw_input, list)
        and raw_input
        and not isinstance(raw_input[0], int)
        else 1
    )
    if max_inputs > 0 and input_count > max_inputs:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": f"Too many inputs: {input_count} exceeds this server's "
                    f"limit of {max_inputs} (--embedding-max-inputs). "
                    "Split the request into smaller batches.",
                    "type": "invalid_request_error",
                    "code": "too_many_inputs",
                    "param": "input",
                }
            },
        )
    from rapid_mlx.telemetry import inference as _telemetry_inference

    caller_agent, caller_client = _telemetry_inference.request_caller_headers(
        raw_request
    )
    # Bridge: fall back to server globals if config not yet synced
    if cfg.embedding_engine is None:
        from ..server import _embedding_engine

        cfg.embedding_engine = _embedding_engine
    if cfg.embedding_model_locked is None:
        from ..server import _embedding_model_locked

        if _embedding_model_locked is not None:
            cfg.embedding_model_locked = _embedding_model_locked

    # H-09 guard: when the server was started WITHOUT --embedding-model,
    # the route used to call ``load_embedding_model(request.model)`` and
    # — if ``mlx_embeddings.load()`` happened to succeed on the chat-
    # model repo — return a 200 with the chat model's pooled hidden
    # states as if they were embeddings. Silent-wrong: callers stuff
    # the garbage vector into a vector store and only notice weeks
    # later when retrieval quality cratered. Fail loud instead.
    #
    # R11-G: status flipped 400 → 503 so the wire signal matches
    # "server isn't capable of fulfilling this kind of request right
    # now" — a missing ``--embedding-model`` is a configuration / boot
    # gap, not a bad client payload. 503 is also what LangChain /
    # LlamaIndex retry policies recognise as "transient infra issue,
    # back off and retry" — a 400 would look like a permanently-bad
    # request and the client would surface a misleading user-side error.
    # The structured envelope carries ``code: "no_embedding_model"`` so
    # downstream clients can branch on the machine-readable code
    # instead of substring-matching the message. The install hint is
    # preserved verbatim — base installs without the ``[embeddings]``
    # extra get the same actionable line the CLI probe (H-08) prints.
    if cfg.embedding_model_locked is None:
        from rapid_mlx.telemetry.inference import emit_capability_rejected

        emit_capability_rejected(
            "embeddings_unavailable",
            caller_agent=caller_agent,
            caller_client=caller_client,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "error": {
                    "message": (
                        "No embedding model loaded. Restart the server "
                        "with --embedding-model <hf-id> to enable "
                        "/v1/embeddings. " + EMBEDDINGS_EXTRA_HTTP_INSTALL_HINT
                    ),
                    "type": "invalid_request_error",
                    "code": "no_embedding_model",
                    "param": None,
                }
            },
        )

    try:
        # R-03 / R-04: route the user-supplied ``model`` field through
        # the same alias/sentinel resolver every other request handler
        # uses. Pre-fix the route did a byte-equality match against
        # ``cfg.embedding_model_locked`` (the resolved HF path), so:
        #
        # * ``model="default"`` (the OpenAI-spec placeholder LangChain /
        #   LlamaIndex / openai-python default to when the caller hasn't
        #   picked a specific model id) was rejected with a misleading
        #   "restart the server" 400.
        # * The short alias the user CLI-passed (and that ``/v1/models``
        #   advertised pre-#805's HF-id reshape) was also rejected even
        #   though it resolves to the locked id.
        #
        # The resolver returns the locked id verbatim on hit (or None on
        # miss). The wire ``model`` echoed back stays the locked id so
        # the response shape matches ``/v1/models`` for cache-key
        # consistency on the client side.
        from ..service.helpers import (
            _find_lone_surrogate,
            _resolve_request_alias_or_default,
        )

        resolved = _resolve_request_alias_or_default(
            request.model, cfg.embedding_model_locked
        )
        if resolved is None:
            from rapid_mlx.telemetry.inference import emit_capability_rejected

            emit_capability_rejected(
                "embeddings_unavailable",
                model_type="embedding",
                model=cfg.embedding_model_locked,
                caller_agent=caller_agent,
                caller_client=caller_client,
            )
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            f"Embedding model '{request.model}' is not available. "
                            f"This server was started with --embedding-model "
                            f"{cfg.embedding_model_locked}. Only "
                            f"'{cfg.embedding_model_locked}' can be used for "
                            f"embeddings. Restart the server with a different "
                            f"--embedding-model to use '{request.model}'."
                        ),
                        "type": "invalid_request_error",
                        "code": "model_not_found",
                        "param": "model",
                    }
                },
            )
        model_name = resolved

        load_embedding_model(model_name, lock=False, reuse_existing=True)

        # OpenAI spec supports 4 input shapes (see EmbeddingRequest):
        #   str                — single text
        #   list[str]          — batch of texts
        #   list[int]          — single pre-tokenized
        #   list[list[int]]    — batch of pre-tokenized
        # The int forms must NOT go through the str path: ``str(101)``
        # is a different embedding from token id 101.
        raw_input = request.input
        token_batches: list[list[int]] | None = None
        texts: list[str] | None = None
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list) and not raw_input:
            raise HTTPException(status_code=400, detail="Input must not be empty")
        # mypy cannot narrow list element types through all(isinstance(...)).
        elif isinstance(raw_input, list) and all(isinstance(x, str) for x in raw_input):
            texts = cast(list[str], raw_input)
        elif isinstance(raw_input, list) and all(isinstance(x, int) for x in raw_input):
            token_batches = [list(cast(list[int], raw_input))]
        elif isinstance(raw_input, list) and all(
            isinstance(x, list) and all(isinstance(t, int) for t in x)
            for x in raw_input
        ):
            token_batches = [list(cast(list[int], x)) for x in raw_input]
        else:
            raise HTTPException(
                status_code=400,
                detail=("input must be str, list[str], list[int], or list[list[int]]"),
            )

        if texts is not None:
            for i, text in enumerate(texts):
                offset = _find_lone_surrogate(text)
                if offset is not None:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Invalid unicode in input[{i}]: lone surrogate "
                            f"codepoint U+{ord(text[offset]):04X} at offset "
                            f"{offset} (surrogates must appear as paired "
                            "high/low to encode an astral codepoint)."
                        ),
                    )

        # Reject empty token sequences. ``[[]]`` would produce a
        # zero-width tensor; ``[[1, 2], []]`` produces a row whose
        # attention mask is all zeros (mlx-embeddings would either
        # NaN or return a meaningless zero vector depending on the
        # pooling head). Better to 400 with a clear message than
        # ship garbage embeddings to a vector store.
        if token_batches is not None and any(len(b) == 0 for b in token_batches):
            raise HTTPException(
                status_code=400,
                detail="input must not contain empty token sequences",
            )

        if request.dimensions is not None and request.dimensions < 1:
            raise HTTPException(
                status_code=400,
                detail="dimensions must be a positive integer",
            )

        start_time = time.perf_counter()
        # Report the tokens actually embedded — capped at the engine's
        # resolved effective limit rather than a hardcoded 512 (issue #1381).
        eff_limit = getattr(cfg.embedding_engine, "effective_max_length", None)
        if not isinstance(eff_limit, int) or eff_limit <= 0:
            eff_limit = 512
        try:
            if token_batches is not None:
                prompt_tokens = sum(min(len(b), eff_limit) for b in token_batches)
                embeddings = await run_on_mlx_worker(
                    cfg.embedding_engine.embed_tokens, token_batches
                )
                n_inputs = len(token_batches)
            else:
                assert texts is not None
                embedding_engine = cfg.embedding_engine

                def count_and_embed():
                    return (
                        embedding_engine.count_tokens(texts),
                        embedding_engine.embed(texts),
                    )

                prompt_tokens, embeddings = await run_on_mlx_worker(count_and_embed)
                n_inputs = len(texts)
        except EmbeddingUnsupportedMediaError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": str(exc),
                        "type": "invalid_request_error",
                        "code": "unsupported_embedding_modality",
                        "param": "input",
                    }
                },
            ) from exc
        except EmbeddingInputTooLongError as exc:
            # overflow_policy == "error": reject with the observed/allowed
            # token counts so the caller can react instead of silently
            # indexing a truncated vector.
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            f"Input {exc.index} has {exc.observed_tokens} tokens, "
                            f"which exceeds the embedding model's configured max "
                            f"input length of {exc.allowed_tokens}. Shorten the "
                            f"input, or restart the server with a higher "
                            f"--embedding-max-length (or "
                            f"--embedding-overflow-policy truncate)."
                        ),
                        "type": "invalid_request_error",
                        "code": "input_too_long",
                        "param": "input",
                    }
                },
            )
        elapsed = time.perf_counter() - start_time
        logger.info(
            f"Embeddings: {n_inputs} inputs, {prompt_tokens} tokens in {elapsed:.2f}s"
        )

        def build_response(embeddings) -> Response:
            # Optional truncation (OpenAI MRL semantics). Sliced post-embed
            # because mlx-embeddings doesn't expose a native dim parameter,
            # then L2-renormalized so the resulting vector is still a valid
            # unit-norm embedding for cosine similarity (matches OpenAI
            # cookbook recommendation for text-embedding-3-large).
            if request.dimensions is not None:
                full_dim = len(list(embeddings[0]))
                if request.dimensions > full_dim:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"dimensions={request.dimensions} exceeds the "
                            f"model's native embedding size of {full_dim}"
                        ),
                    )

                truncated: list[list[float]] = []
                for vec in embeddings:
                    sliced = list(vec)[: request.dimensions]
                    norm = math.sqrt(sum(x * x for x in sliced))
                    if norm > 0:
                        sliced = [x / norm for x in sliced]
                    truncated.append(sliced)
                embeddings = truncated

            # encoding_format=base64 per OpenAI spec: float32 little-endian bytes,
            # base64-encoded as ASCII. Saves ~2-4x bandwidth on large batches and is
            # the default for several OpenAI client SDKs.
            if request.encoding_format == "base64":
                # One memcpy per row, instead of struct.pack with 768 unpacked args.
                rows = _float32_rows(embeddings)
                data: list[dict] = [
                    {
                        "object": "embedding",
                        "index": i,
                        "embedding": base64.b64encode(row.tobytes()).decode("ascii"),
                    }
                    for i, row in enumerate(rows)
                ]
            elif _orjson is not None:
                # A float32 view means the encoder writes each value at the precision
                # it actually has - these floats came out of float32 activations -
                # instead of a 17-digit float64 repr. Faster to build, ~45% smaller on
                # the wire, and bit-identical to before once parsed back as float32.
                rows = _float32_rows(embeddings)
                data = [
                    {"object": "embedding", "index": i, "embedding": row}
                    for i, row in enumerate(rows)
                ]
            else:
                # The stdlib encoder formats every float through CPython's repr either
                # way, so a numpy view would buy it nothing; keep plain lists here and
                # still skip the pydantic round-trip.
                data = [
                    {"object": "embedding", "index": i, "embedding": list(vec)}
                    for i, vec in enumerate(embeddings)
                ]

            # Serialize once and return the bytes. The old path built one EmbeddingData
            # model per row, wrapped them in EmbeddingResponse, called
            # model_dump(mode="json") and then let JSONResponse encode that: three more
            # walks over every vector after the encoder was done. On a 256x768 float
            # batch the response alone measured ~41 ms against a ~117 ms forward pass -
            # a third of the request, which is what kept /v1/embeddings well below the
            # encoder's throughput.
            #
            # orjson writes the same payload in ~3 ms. Field order still matches
            # starlette's JSONResponse.render, and the route keeps
            # response_model=EmbeddingResponse for the OpenAPI schema.
            payload = {
                "object": "list",
                "data": data,
                "model": model_name,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "total_tokens": prompt_tokens,
                },
            }
            if _orjson is not None:
                body = _orjson.dumps(payload, option=_orjson.OPT_SERIALIZE_NUMPY)
            else:
                body = json.dumps(
                    payload,
                    ensure_ascii=False,
                    allow_nan=False,
                    indent=None,
                    separators=(",", ":"),
                ).encode("utf-8")
            return Response(body, media_type="application/json")

        # Rendering a large batch as JSON takes long enough to stall other requests.
        json_response = await asyncio.to_thread(build_response, embeddings)
        from rapid_mlx.telemetry.model_id import engine_telemetry_id

        _telemetry_inference.emit_completed_request(
            model=engine_telemetry_id(cfg.embedding_engine),
            endpoint="/v1/embeddings",
            caller_agent=caller_agent,
            caller_client=caller_client,
            result="ok",
        )
        return json_response

    except ImportError:
        from rapid_mlx.telemetry.inference import emit_capability_rejected
        from rapid_mlx.telemetry.model_id import engine_telemetry_id

        emit_capability_rejected(
            "runtime_extra_missing",
            model_type="embedding",
            model=engine_telemetry_id(cfg.embedding_engine),
            caller_agent=caller_agent,
            caller_client=caller_client,
        )
        from rapid_mlx.runtime.optional_runtime import optional_extra_install_hint

        raise HTTPException(
            status_code=503,
            detail=(
                "mlx-embeddings not installed. "
                + optional_extra_install_hint("embeddings", include_paths=False)
            ),
        )
    except RetrievalWorkerBusyError as exc:
        raise HTTPException(
            status_code=503,
            headers={"Retry-After": "1"},
            detail={
                "error": {
                    "message": "Retrieval worker queue is full. Retry shortly.",
                    "type": "server_error",
                    "code": "server_busy",
                    "param": None,
                }
            },
        ) from exc
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
