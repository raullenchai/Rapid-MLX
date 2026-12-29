# SPDX-License-Identifier: Apache-2.0
"""
Request management for rapid-mlx continuous batching.

This module provides Request and RequestStatus classes adapted from vLLM's
request management system, simplified for MLX backend.
"""

import enum
import errno
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from .errors import MemoryContextExceededError, MetalMemoryBackpressureError

if TYPE_CHECKING:
    from fastapi import HTTPException

    from .paged_cache import BlockTable


class RequestStatus(enum.IntEnum):
    """Status of a request in the scheduling system."""

    # Request is waiting to be scheduled
    WAITING = enum.auto()
    # Request is currently being processed (generating tokens)
    RUNNING = enum.auto()
    # Request was preempted and needs to be resumed
    PREEMPTED = enum.auto()
    # Request finished successfully (hit stop token)
    FINISHED_STOPPED = enum.auto()
    # Request finished due to max_tokens limit
    FINISHED_LENGTH_CAPPED = enum.auto()
    # Request was aborted by user
    FINISHED_ABORTED = enum.auto()
    # Request was cancelled before or during inference. This is distinct
    # from a genuine max-token truncation and must not leak as "length".
    FINISHED_CANCELLED = enum.auto()

    @staticmethod
    def is_finished(status: "RequestStatus") -> bool:
        """Check if the status indicates a finished request."""
        return status > RequestStatus.PREEMPTED

    @staticmethod
    def get_finish_reason(status: "RequestStatus") -> str | None:
        """Get the finish reason string for a finished status."""
        if status == RequestStatus.FINISHED_STOPPED:
            return "stop"
        elif status == RequestStatus.FINISHED_LENGTH_CAPPED:
            return "length"
        elif status == RequestStatus.FINISHED_ABORTED:
            return "abort"
        elif status == RequestStatus.FINISHED_CANCELLED:
            return "cancelled"
        return None


@dataclass
class SamplingParams:
    """Sampling parameters for text generation."""

    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0  # 0 means disabled
    min_p: float = 0.0
    # Penalty knobs (#355) — applied via mlx-lm make_logits_processors().
    # `repetition_penalty` is the legacy multiplicative variant used by mlx-lm
    # (1.0 = disabled). `presence_penalty` and `frequency_penalty` are the
    # additive variants from the OpenAI API (0.0 = disabled).
    #
    # Visibility window: `presence_penalty` and `frequency_penalty` cover
    # the last 4096 generated tokens — wide enough to behave like
    # whole-response anti-repetition on realistic chat lengths and matches
    # the OpenAI spec intent (#470). Generations longer than 4096 tokens
    # see a sliding window over the most recent 4096. In contrast,
    # `repetition_penalty` uses mlx-lm's default 20-token rolling window
    # (multiplicative semantics, distinct from OpenAI-spec penalties). Set
    # `repetition_penalty` only when you specifically want a tight
    # rolling-window effect; use `presence_penalty` / `frequency_penalty`
    # for chat-length anti-repetition.
    repetition_penalty: float = 1.0
    # Window (tokens) for ``repetition_penalty``: ``None`` keeps mlx-lm's
    # 20-token default, 0 covers the whole context (SillyTavern's
    # ``repetition_penalty_range``).
    repetition_context_size: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop: list[str] | None = None
    stop_token_ids: list[int] | None = None
    # Suppress the model's own EOS / chat-terminator tokens so generation
    # always runs to ``max_tokens``. Matches llama.cpp ``llama-bench
    # --no-eos`` and vLLM's ``ignore_eos`` semantics — the same standardized
    # name across the ecosystem. User-supplied ``stop_token_ids`` and
    # string ``stop`` sequences are still honoured (those are caller
    # intent, not model intent), so a probe that wants "exactly N tokens
    # of decode work, regardless of what the model thinks" gets it.
    #
    # Why this exists: community-bench's ``tg512`` contract requires every
    # round to generate exactly 512 tokens for cross-machine comparability.
    # Without this flag, a model that emits EOS at token 88 on the
    # synthetic random-token prompt aborts the round and the bench
    # fails — exactly the failure dineshdb hit in issue #567 on
    # qwen3.5-9b-4bit. The guard in ``community_bench/runner.py`` is
    # correct (don't publish wrong numbers), but without ``ignore_eos``
    # there's no way to satisfy it on models that early-stop.
    ignore_eos: bool = False
    # H-11: per-request PRNG seed. When set, the scheduler builds a
    # fresh per-request sampler closure that maintains its own
    # ``mx.random.key(seed)`` state and splits it per step, so two
    # requests with the same ``(seed, temperature, top_p, prompt)`` pair
    # produce the same token stream. ``None`` (default) preserves the
    # pre-fix behaviour — the global ``mx.random.state`` advances
    # naturally and the per-request sampler caches by sampling-param
    # tuple (no per-call key threading). Range matches the OpenAI wire
    # surface declared on ``ChatCompletionRequest.seed`` /
    # ``CompletionRequest.seed``; out-of-range values are rejected at
    # the API layer with a 422 before they reach SamplingParams.
    seed: int | None = None
    # Where user ``stop`` strings may match for a ``<think>``-style
    # reasoning model: a ``reasoning.think_stop.ReasoningStopScope`` set by
    # the route layer, or ``None`` for the raw-stream match. With a scope,
    # a stop the model writes while reasoning does not end the request;
    # only the answer after the reasoning close is searched.
    reasoning_stop_scope: Any | None = None

    # Request-local scoring result, populated on the MLX worker during prefill.
    prompt_logprobs: Any | None = None

    # Internal: token-routed streams retain immediate stop-prefix emission.
    stop_holdback: bool = True

    # Retain RAM reuse, but exclude request-derived entries from disk writes.
    cache_persist: bool = True

    def __post_init__(self):
        if self.stop is None:
            self.stop = []
        if self.stop_token_ids is None:
            self.stop_token_ids = []


@dataclass
class Request:
    """
    Represents a single inference request in the scheduling system.

    Adapted from vLLM's Request class with simplifications for MLX backend.

    Attributes:
        request_id: Unique identifier for this request
        prompt: The input prompt (string or token ids)
        prompt_token_ids: Tokenized prompt
        sampling_params: Parameters for generation
        arrival_time: When the request was received
        status: Current status of the request
        num_prompt_tokens: Number of tokens in the prompt
        num_computed_tokens: Number of tokens processed so far
        output_token_ids: Generated token ids
        output_text: Generated text (decoded)
    """

    request_id: str
    prompt: str | list[int]
    sampling_params: SamplingParams
    arrival_time: float = field(default_factory=time.time)
    priority: int = 0  # Lower is higher priority

    # Set after tokenization
    prompt_token_ids: list[int] | None = None
    # Logical client prompt length used for accounting (usage, billing).
    # Stays uncompressed even when PFlash replaces prompt_token_ids with a
    # shorter model input — see model_prompt_tokens for the post-transform
    # count that actually drives the prefill workload.
    num_prompt_tokens: int = 0
    # Actual tokens the model prefills after prompt transforms. Equals
    # num_prompt_tokens when PFlash does not engage.
    model_prompt_tokens: int = 0

    # Generation state
    status: RequestStatus = RequestStatus.WAITING
    num_computed_tokens: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    output_text: str = ""
    # Text already streamed while a stop-prefix holdback is active.
    stop_text_len: int | None = None
    # Terminal metrics idempotency belongs to this request lifetime, not a
    # bounded global ID cache that can forget delayed duplicate delivery.
    _performance_recorded: bool = field(default=False, init=False, repr=False)

    # For BatchGenerator integration
    batch_uid: int | None = None  # UID assigned by BatchGenerator

    # Private scoring progress across scheduler steps; never shared as a prefix.
    _prompt_scoring_state: Any | None = field(default=None, init=False, repr=False)

    # Prefix cache fields
    prompt_cache: list[Any] | None = None  # Cached KV state from prefix cache
    # KV state extracted at completion, retained until cache publication/cleanup.
    _extracted_cache: list[Any] | None = field(default=None, init=False, repr=False)
    cached_tokens: int = 0  # Number of tokens retrieved from cache
    remaining_tokens: list[int] | None = None  # Tokens still needing processing
    prefix_boundary: int = 0  # Token count for shared prefix (messages[:-1])
    exact_prefix_boundary: bool = False  # Primed system+tools edge must not move
    # Absolute prompt position where the prefill stores a snapshot because the
    # prompt shares that span with a stored entry it could not resume from.
    shared_prefix_snapshot_at: int = 0

    # Routing hints used by PFlash to decide whether to compress (#287).
    has_tools: bool = False
    requires_prompt_integrity: bool = False
    lifecycle_admission_token: str | None = None
    mongrel_kv: Any = None
    mongrel_kv_cache_salt: str | None = None

    # Grammar-constrained tool calling (#558). Optional per-request logits
    # processor that masks decoding to a tool-call grammar. Set by the chat
    # route when ``tools`` + ``tool_choice in {required, named}`` and the
    # family's parser declares a ``structure_info``. ``None`` -> today's
    # free-form-then-parse behavior (non-breaking default).
    grammar_logits_processor: Any | None = None

    # Generation-time thinking-token budget (force-close ``</think>``). Optional
    # per-request logits processor set by the chat route when
    # ``reasoning_max_tokens`` is set, thinking is enabled, and the model's
    # ``</think>`` resolves to a single token. Runs as a per-step logits
    # processor (same slot mechanics as ``grammar_logits_processor``), forcing
    # the model to close its ``<think>`` block once the budget is spent. ``None``
    # -> the post-hoc reasoning cap in the postprocessor owns the request.
    reasoning_budget_logits_processor: Any | None = None

    # Structural-token suppression for requests that must not re-enter a
    # parser state after the prompt has explicitly closed it.
    suppressed_tokens_logits_processor: Any | None = None

    # DRY repetition penalty settings (``rapid_mlx.sampling_dry``), set by the
    # OpenAI routes when ``dry_multiplier > 0``. The scheduler binds them to
    # this request's prompt + committed output at admission.
    dry_logits_processor: Any | None = None

    # Exact processors admitted to MTP for this request: standard history-only
    # penalties plus any processor with an engine-owned speculative transaction
    # contract. The handoff accepts a row only when every live object is
    # identical to this tuple; grammar, reasoning, suppression, tool-bias, and
    # arbitrary custom processors therefore fail closed. Populated by Scheduler
    # at batch admission.
    _mtp_safe_logits_processors: tuple[Any, ...] = field(
        default_factory=tuple, init=False, repr=False
    )

    # Detached target/draft cache and seed-hidden sidecar owned by the
    # continuous MTP transaction.  This is explicit request state rather than
    # a scheduler-added dynamic attribute so APC handoff and cancellation can
    # share one typed lifecycle boundary.  ``init=False`` preserves every
    # positional Request constructor used by existing clients.
    _continuous_mtp_state: Any | None = field(default=None, init=False, repr=False)
    # Request-owned speculative acceptance counter. The MTP installers create
    # it lazily only after this request enters a verifier path; the process
    # counter remains the separate Prometheus lifetime. Keeping this state on
    # the Request prevents concurrent generations from contaminating response
    # telemetry through global before/after snapshots.
    _mtp_accept_counter: Any | None = field(default=None, init=False, repr=False)

    # PFlash prompt compression state. When pflash_metadata["compressed"]
    # is True, prompt_token_ids is the compressed list and
    # original_prompt_token_ids holds the pre-compression sequence so
    # downstream accounting paths can still report client-visible counts.
    original_prompt_token_ids: list[int] | None = None
    pflash_metadata: dict[str, Any] | None = None

    # Paged cache fields (for BlockAwarePrefixCache)
    block_table: Optional["BlockTable"] = None  # Block table for paged cache
    shared_prefix_blocks: int = 0  # Number of shared prefix blocks

    # Shared-prefix wait (scheduler admission): the running request whose
    # prompt state this one is held for, and whether it already waited once.
    prefix_wait_leader: str | None = None
    prefix_wait_done: bool = False
    # The leader stores its state where the shared part ends; stop waiting then.
    prefix_wait_snapshot: bool = False
    # Admission decided this request takes its cached prefix entry over
    # instead of copying it; cleared when the hand-over is attempted.
    take_prefix_entry: bool = False
    # Tokens of prefix state this request holds from such a hand-over.
    taken_prefix_tokens: int = 0

    # Multimodal content (images, video) - raw inputs
    images: list[Any] | None = None
    videos: list[Any] | None = None

    # Processed multimodal inputs for VLM batching
    pixel_values: Any | None = None  # Processed image tensors (mx.array)
    image_grid_thw: Any | None = None  # Grid info for Qwen-VL models
    attention_mask: Any | None = None  # Attention mask for multimodal input
    multimodal_kwargs: dict[str, Any] | None = None  # Model-specific kwargs
    is_multimodal: bool = False  # Flag indicating this is a multimodal request

    # Metadata
    finish_reason: str | None = None
    first_token_time: float | None = None  # Time when first output token was generated
    cache_hit_type: str | None = (
        None  # Type of cache hit: exact/prefix/supersequence/lcp/miss
    )

    # Opt-in scheduler-local starvation accounting. ``init=False`` keeps the
    # public and positional Request constructor unchanged.
    _admission_deferrals: int = field(default=0, init=False, repr=False)
    # Set while a prefill memory-calibration sample covers this request.
    _prefill_memory_sampled: bool = field(default=False, init=False, repr=False)
    # Measured (chunk, context, bytes) prompt steps this request ran alone.
    # Steps covered by a later one are folded into it.
    _prefill_memory_shapes: list[tuple[int, int, int]] = field(
        default_factory=list, init=False, repr=False
    )

    # Monotonic twins of ``arrival_time``/``first_token_time`` for the
    # per-request timing snapshot, so a wall-clock step during generation
    # cannot skew or drop the reported durations. ``init=False`` keeps the
    # public and positional Request constructor unchanged.
    _arrival_monotonic: float = field(
        default_factory=time.monotonic, init=False, repr=False
    )
    # Memory that loading this prompt's state from disk waits for.
    _restore_needs_bytes: int = field(default=0, init=False, repr=False)
    # Where the fair reading clock stood when this request joined the queue.
    _read_start: float = field(default=0.0, init=False, repr=False)
    # Where that clock will stand when its prompt should have been read.
    _read_due: float = field(default=float("inf"), init=False, repr=False)
    # Shown by the status route: tokens read, set aside, and why it waits.
    _prompt_tokens_read: int = field(default=0, init=False, repr=False)
    _read_paused: bool = field(default=False, init=False, repr=False)
    _wait_reason: str | None = field(default=None, init=False, repr=False)
    _first_token_monotonic: float | None = field(default=None, init=False, repr=False)
    serve_priority: str = "interactive"

    @property
    def num_output_tokens(self) -> int:
        """Number of output tokens generated so far."""
        return len(self.output_token_ids)

    @property
    def num_tokens(self) -> int:
        """Total number of tokens (prompt + output)."""
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def max_tokens(self) -> int:
        """Maximum output tokens for this request."""
        return self.sampling_params.max_tokens

    def is_finished(self) -> bool:
        """Check if request has finished."""
        return RequestStatus.is_finished(self.status)

    def get_finish_reason(self) -> str | None:
        """Get the finish reason if finished."""
        if self.finish_reason:
            return self.finish_reason
        return RequestStatus.get_finish_reason(self.status)

    def append_output_token(self, token_id: int) -> None:
        """Append a generated token to the output."""
        self.output_token_ids.append(token_id)
        self.num_computed_tokens += 1

    def set_finished(self, status: RequestStatus, reason: str | None = None) -> None:
        """Mark the request as finished."""
        self.status = status
        self.finish_reason = reason or RequestStatus.get_finish_reason(status)

    def __lt__(self, other: "Request") -> bool:
        """Compare requests for priority queue ordering."""
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.arrival_time < other.arrival_time

    def __hash__(self) -> int:
        return hash(self.request_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Request):
            return False
        return self.request_id == other.request_id


class InferenceAbortedError(RuntimeError):
    """Raised when the engine aborts an in-flight request due to a runtime
    failure (e.g. a Metal command-buffer error caught in the engine loop).

    Distinguished from generic ``RuntimeError`` so HTTP handlers can map it
    to a 503 instead of a 500 — the server may still be healthy enough to
    handle a retry against a smaller request.
    """

    def __init__(
        self,
        message: str,
        *,
        error_kind: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        super().__init__(message)
        self.error_kind = error_kind
        # Preserve counts across the runtime boundary for memory-window errors.
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


# Stable, client-safe error codes for engine-loop aborts. These are the
# ONLY signal that crosses the sanitisation boundary (see
# ``MLLMScheduler._fail_all_inflight``): a fixed category slug, never the raw
# exception text (which can hold filesystem paths, prompt fragments, or model
# internals). The HTTP layer renders them as an OpenAI-shaped ``error.code``
# and the Desktop GUI maps that code to a curated, faithful failure card. Add
# a new slug here (and to the GUI's ``codeToKind`` table) to make a new major
# error category reflect faithfully to the client.
ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY = "insufficient_memory"
ENGINE_ABORT_CODE_ENGINE_ABORTED = "engine_aborted"
# macOS stopped the request's GPU work because it held the GPU too long while
# a display needed it (#6248). Retrying is expected to work: the scheduler
# prefills long prompts in smaller steps once it has seen this.
ENGINE_ABORT_CODE_GPU_INTERRUPTED = "gpu_interrupted"

# The full set of engine-abort codes, so callers can test membership without
# re-listing the literals (the MLLM stream dispatch and the route mapper both
# key on this).
ENGINE_ABORT_CODES = frozenset(
    {
        ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY,
        ENGINE_ABORT_CODE_ENGINE_ABORTED,
        ENGINE_ABORT_CODE_GPU_INTERRUPTED,
    }
)

# Lower-cased marker of the Metal command-buffer status for that stop
# (``kIOGPUCommandBufferCallbackErrorImpactingInteractivity``).
GPU_HOLD_ABORT_SIGNAL = "impactinginteractivity"

# Lower-cased substrings that identify a unified-memory / Metal allocation
# failure. Matched against ``type(exc).__name__: str(exc)`` INSIDE the engine
# trust boundary — the raw text is inspected to pick a code but is NEVER
# returned to the client. Kept deliberately specific (allocation-failure
# wording) so a merely memory-adjacent message doesn't get mislabelled OOM.
_MEMORY_ABORT_SIGNALS = (
    "out of memory",
    # Metal's command-buffer OOM status is one camel-cased token with no
    # spaces (``kIOGPUCommandBufferCallbackErrorOutOfMemory``), so match the
    # collapsed form too — the spaced variant above would miss it.
    "outofmemory",
    "insufficient memory",
    "unable to allocate",
    "failed to allocate",
    # nanobind's allocator emits this exact diagnostic prefix at
    # ``src/nb_internals.h:1097``.
    "scoped_pymalloc(): could not allocate",
    "attempting to allocate",
    "maximum allowed buffer",
    "metal::malloc",
    "memory pressure",
    "jetsam",
    # POSIX ``ENOMEM`` strerror -- surfaces as ``OSError(12, ...)`` on an mmap
    # or host allocation failure while loading weights, and inside wrapped
    # messages where the errno itself is no longer reachable.
    "cannot allocate memory",
)


def classify_engine_abort(exc: object) -> str:
    """Classify an engine-loop abort into a stable, client-safe code.

    Returns :data:`ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY` when the underlying
    failure is a unified-memory / Metal allocation error, else
    :data:`ENGINE_ABORT_CODE_ENGINE_ABORTED`. The raw ``exc`` text is inspected
    here (inside the trust boundary), but only the returned category slug is
    ever allowed to reach the client — the caller must not forward ``str(exc)``.
    """
    # Canonical host-memory exhaustion carries no allocation-failure *wording*
    # to match on, so recognise it by type/errno before the text fallback. A
    # bare ``MemoryError`` (host RAM exhausted materialising weights) and a
    # POSIX ``OSError(ENOMEM)`` (an mmap/allocation failure while loading) are
    # both genuine memory shortfalls that must map to ``insufficient_memory``
    # -- the right Desktop card plus ``Retry-After`` -- rather than falling
    # through to the generic ``engine_aborted``/``model_load_failed`` bucket.
    if isinstance(exc, MemoryError):
        return ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY
    if isinstance(exc, OSError) and exc.errno == errno.ENOMEM:
        return ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(signal in text for signal in _MEMORY_ABORT_SIGNALS):
        return ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY
    if GPU_HOLD_ABORT_SIGNAL in text:
        return ENGINE_ABORT_CODE_GPU_INTERRUPTED
    return ENGINE_ABORT_CODE_ENGINE_ABORTED


# Additional stable, client-safe error codes emitted OUTSIDE the engine-loop
# abort path. Kept separate from ``ENGINE_ABORT_CODES`` so the abort
# classifier's membership test is unaffected. Each must have a matching case in
# the Desktop GUI's ``kind(forEngineCode:)`` table so the category reflects
# faithfully rather than collapsing to the generic "couldn't finish" card.
MODEL_REPLACEMENT_CODE = "model_replacement"
MODEL_LOAD_FAILED_CODE = "model_load_failed"


def lifecycle_cancel_error_payload() -> dict:
    """OpenAI-shaped ``error`` for a cooperative cancellation caused by the
    primary model being replaced under a running request -- NOT an engine fault.

    Single source of truth shared by every lane that can surface a model
    replacement: the mid-stream terminal SSE frame and the pre-commit HTTP 503
    (:func:`inference_aborted_error_payload`, via ``error_kind="lifecycle"``)
    AND the route-level ``asyncio.CancelledError`` translation
    (``_raise_lifecycle_cancel_or_reraise``). Before this was factored out the
    CancelledError lane raised a bare-string 503 with NO code while the abort
    lane emitted ``model_replacement`` -- the same event reached clients in two
    shapes. Fixed message; never ``str(exc)``.
    """
    return {
        "message": "Request cancelled by model replacement",
        "type": "server_error",
        "code": MODEL_REPLACEMENT_CODE,
        "param": None,
    }


def model_load_error_payload(exc: BaseException, *, model_ref: object = None) -> dict:
    """OpenAI-shaped ``error`` for a model that failed to LOAD (demand-load or
    startup), classified into a stable, client-safe code.

    A unified-memory / Metal allocation failure at load time is the SAME
    user-facing situation as a generation-time OOM -- the machine cannot fit
    the model -- so it carries ``insufficient_memory`` and the GUI shows the
    memory card. Every other load failure (missing/corrupt files, unsupported
    config) carries ``model_load_failed``. The raw ``exc`` text is inspected
    inside the trust boundary to pick the code but is NEVER returned; the
    ``message`` is a fixed safe string per code.
    """
    if classify_engine_abort(exc) == ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY:
        try:
            from .recommendations import memory_tier_recommendation

            alias = (
                memory_tier_recommendation(exclude=model_ref)
                if isinstance(model_ref, str) and model_ref
                else None
            )
        except Exception:
            alias = None
        remedy = (
            f"Free up memory or try a smaller model such as `{alias}`."
            if alias
            else "Free up memory or choose a smaller model."
        )
        return {
            "message": f"The model ran out of memory while loading. {remedy}",
            "type": "server_error",
            "code": ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY,
            "param": None,
        }
    from .local_model_path import local_model_failure_message

    local_message = local_model_failure_message(model_ref, exc)
    if local_message is not None:
        return {
            "message": local_message,
            "type": "server_error",
            "code": MODEL_LOAD_FAILED_CODE,
            "param": None,
        }
    return {
        "message": (
            "The model failed to load. Check the model files or choose another model."
        ),
        "type": "server_error",
        "code": MODEL_LOAD_FAILED_CODE,
        "param": None,
    }


def inference_aborted_error_code(exc: BaseException) -> str:
    """Return the stable category of an engine-loop abort.

    One of :data:`MODEL_REPLACEMENT_CODE` (``error_kind="lifecycle"``),
    :data:`ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY` or
    :data:`ENGINE_ABORT_CODE_ENGINE_ABORTED`. The category is carried on
    :attr:`InferenceAbortedError.error_kind` for lanes that pre-classify, else
    re-derived via :func:`classify_engine_abort`. Shared by the client error
    payload below and the telemetry failure classifier so both always agree.
    """
    kind = getattr(exc, "error_kind", None)
    if kind == "lifecycle":
        return MODEL_REPLACEMENT_CODE
    if isinstance(kind, str) and kind in ENGINE_ABORT_CODES:
        return kind
    return classify_engine_abort(exc)


def inference_aborted_http_exception(exc: BaseException) -> "HTTPException":
    """Map an engine abort to a sanitized HTTP response."""
    from fastapi import HTTPException

    payload = inference_aborted_error_payload(exc)
    headers = (
        {"x-should-retry": "false"}
        if payload["code"] == ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY
        else None
    )
    return HTTPException(status_code=503, detail={"error": payload}, headers=headers)


def is_chat_template_error(exc: BaseException) -> bool:
    """True when a chat/prompt build failure is a chat-template error.

    The single predicate behind every route's ``Chat template error`` 400
    mapping and the telemetry ``template_error`` class. Reads the exception
    text inside the trust boundary; callers decide what (if anything) to echo.
    """
    err_msg = str(exc).lower()
    return (
        "TemplateError" in type(exc).__name__
        or "template" in err_msg
        or ("user" in err_msg and "found" in err_msg)
    )


def is_media_input_error(exc: BaseException) -> bool:
    """True for an image/video fetch or decode failure (routes map it to 400).

    ``multimodal_processor`` and ``models/mllm.py:_prepare_images`` raise these
    with a ``Failed to process image|video`` prefix (#457).
    """
    err_msg = str(exc)
    return "Failed to process image" in err_msg or "Failed to process video" in err_msg


def is_batch_cap_error(exc: BaseException) -> bool:
    """True when vision + text tokens exceed the MLLM per-batch cap (#682).

    Raised by ``mllm_batch_generator._process_prompts``; routes map it to 400.
    """
    return "exceeds the per-batch cap" in str(exc)


def inference_aborted_error_payload(exc: BaseException) -> dict:
    """Build the OpenAI-shaped ``error`` object for an engine-loop abort.

    Single source of truth (#3564) shared by the HTTP 503 envelope (the
    non-streaming route and the stream preflight) and the terminal SSE error
    frame emitted mid-stream once the streaming response has already committed
    its headers. The stable category is carried on
    :attr:`InferenceAbortedError.error_kind` for lanes that pre-classify, else
    re-derived from the message via :func:`classify_engine_abort`. The
    user-facing ``message`` is a fixed, safe string per code -- never
    ``str(exc)`` -- so no engine internals (paths, prompt fragments) leak.
    """
    code = inference_aborted_error_code(exc)
    if code == MODEL_REPLACEMENT_CODE:
        # A cooperative cancellation (the primary model was replaced under a
        # running request), NOT an engine fault. Mirror the terminal SSE frame
        # ``_disconnect_guard`` emits post-commit so the pre-commit HTTP 503 and
        # the mid-stream SSE frame agree for the SAME event (#3564) — otherwise
        # a model replacement reads as a transient crash with a misleading
        # "please try again".
        return lifecycle_cancel_error_payload()
    if code == ENGINE_ABORT_CODE_INSUFFICIENT_MEMORY:
        message = (
            "The model ran out of memory processing this request. Shorten the prompt, "
            "send fewer or smaller images, free up memory, or choose a smaller model."
        )
    elif code == ENGINE_ABORT_CODE_GPU_INTERRUPTED:
        message = (
            "macOS stopped this request because it kept the GPU busy too long "
            "while the display needed it. Long prompts are now processed in "
            "smaller steps, so please try again."
        )
    else:
        message = (
            "Inference was interrupted by a transient engine error. Please try again."
        )
    return {
        "message": message,
        "type": "server_error",
        "code": code,
        "param": None,
    }


class ClientRequestError(ValueError):
    """A request rejection whose message is explicitly safe for clients.

    This is a trust-boundary type, not a generic validation alias. Only code
    that constructs a bounded, actionable diagnostic may raise it. Streaming
    guards use the type — never message substrings — to decide whether an
    exception may cross the F-131 sanitisation boundary.
    """


@dataclass
class RequestOutput:
    """
    Output for a single request after a generation step.

    This is returned by the engine to communicate results back to the API layer.
    """

    request_id: str
    # New tokens generated in this step
    new_token_ids: list[int] = field(default_factory=list)
    new_text: str = ""
    # Cumulative output
    output_token_ids: list[int] = field(default_factory=list)
    output_text: str = ""
    # Status
    finished: bool = False
    finish_reason: str | None = None
    # Timing
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Per-token log-probabilities (mx.array of shape [vocab_size] for current token)
    logprobs: Any = None
    # Set when the engine aborts the request before completion (e.g. Metal
    # runtime error caught in the engine loop). HTTP layer converts this to
    # 503. A known MemoryContextExceededError retains its counts for HTTP 400.
    # Plain finish reasons (stop / length / etc.) leave this as None.
    error: str | MemoryContextExceededError | MetalMemoryBackpressureError | None = None
    # Number of prompt tokens served from the prefix cache for this
    # request. Mirrors ``Request.cached_tokens`` (set by the scheduler
    # during prefix-cache lookup) so the engine and API layers don't
    # need to reach back into the live ``Request`` to report cache
    # effectiveness. Appended at the end of the dataclass so positional
    # constructor args for the pre-existing fields keep their indices.
    cached_tokens: int = 0
    # H-03: when a user-supplied ``stop`` string fired (vs an EOS token
    # or ``max_tokens`` cap), the scheduler records the matched string
    # here so route adapters can surface the precise reason. The
    # Anthropic ``/v1/messages`` surface maps this onto
    # ``stop_reason="stop_sequence"`` + ``stop_sequence: <str>`` per the
    # public Anthropic spec; OpenAI ``/v1/completions`` and
    # ``/v1/chat/completions`` keep ``finish_reason="stop"`` (a single
    # bucket for both EOS and stop-string per OpenAI's wire spec), so
    # the field is harmless to ignore for the OpenAI surface. ``None``
    # means "no user stop matched" — ``finish_reason`` was set by EOS,
    # length cap, or never fired. Appended at the end of the dataclass
    # so positional constructor args for the pre-existing fields keep
    # their indices.
    matched_stop: str | None = None
    # Distinguishes WHY the request aborted, when ``error`` is set.
    # ``invalid_request`` means the scheduler caught an explicit
    # ``ClientRequestError`` whose bounded message is safe to expose through
    # the route; it must never be inferred from arbitrary exception text.
    # The engine
    # raises InferenceAbortedError (→ HTTP 503) for genuine mid-flight failures
    # (Metal runtime errors, engine-loop crashes) where the partial output may
    # be corrupt. A repetition-guard hard-stop is different: the scheduler
    # deliberately terminated a runaway exact-token loop on a guarded request,
    # and the partial output up to that point is VALID. Those set
    # ``error_kind="repetition"`` so the engine returns 200 + partial (with
    # ``finish_reason`` remapped to a spec-valid value) instead of raising 503 —
    # which would discard the partial AND invite the agent to blindly retry the
    # identical prompt straight back into the same loop. ``None`` (or any value
    # other than ``"repetition"``) keeps the legacy raise→503 path. Appended at
    # the end of the dataclass so positional constructor args for the pre-existing
    # fields keep their indices.
    error_kind: str | None = None
    # Per-request speculative-decoding metrics, populated only on the terminal
    # output and only when at least one MTP verify call ran. Appended last to
    # preserve positional compatibility for downstream RequestOutput callers.
    spec_decode_metrics: dict[str, int | list[int]] | None = None
    # PFlash compression applied to this request's prompt (#4092):
    # ``{"original_tokens": N, "kept_tokens": M}`` on the terminal output
    # when compression actually dropped tokens, else ``None``. Appended
    # last to preserve positional compatibility.
    prompt_compression: dict[str, int] | None = None
    # Frozen scheduler timings for a successful terminal text generation.
    # Appended after prompt_compression to preserve its positional index.
    timing_metrics: dict[str, float] | None = None
    # Appended for positional compatibility; successful terminal output only.
    execution_reference: dict | None = None

    @property
    def usage(self) -> dict[str, int]:
        """Return usage statistics compatible with OpenAI API.

        ``cached_tokens`` is intentionally NOT exposed here. The OpenAI
        spec nests it under ``prompt_tokens_details.cached_tokens`` on
        the response ``usage`` object — surfacing it as a top-level
        sibling of ``prompt_tokens`` here would create a non-spec key
        that any caller serialising this dict directly would leak.
        Production code constructs ``Usage`` via ``service.helpers.
        _build_usage`` (which reads ``cached_tokens`` from the
        ``RequestOutput`` dataclass field above), keeping the
        wire-shape spec-compliant.
        """
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }
