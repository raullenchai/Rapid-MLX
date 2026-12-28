# SPDX-License-Identifier: Apache-2.0
"""
MLLM Scheduler for multimodal continuous batching.

This scheduler handles Multimodal Language Model requests with continuous
batching support, following the same architecture as the LLM scheduler.

Key features:
- Batch processing of multiple MLLM requests
- Vision embedding caching for repeated images
- Step-based generation loop (like LLM scheduler)
- Support for both streaming and non-streaming generation

Architecture:
1. Requests arrive via add_request() -> waiting queue
2. Scheduler moves requests from waiting to running (via MLLMBatchGenerator)
3. step() method generates one token for ALL running requests
4. Finished requests are removed and outputs returned
"""

import asyncio
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

# MUST install the MLX hardware-compat shim BEFORE any `from mlx_lm.*` import.
# `mlx_lm/__init__.py` re-exports from `mlx_lm.generate`, which captures
# `mx.new_thread_local_stream(mx.default_device())` at module-import time; on
# M5 single-stream GPUs that stream is unusable (#404). The shim is
# idempotent and a no-op on hardware where the original API works.
from . import _mlx_compat as _mlx_compat

_mlx_compat.install()

from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer  # noqa: E402

from .errors import (  # noqa: E402
    MemoryContextExceededError,
    MetalMemoryBackpressureError,
)
from .memory_peak import cumulative_peak_bytes  # noqa: E402
from .mllm_batch_generator import (  # noqa: E402
    MLLMBatchGenerator,
    MLLMBatchRequest,
    MLLMBatchResponse,
)
from .mllm_cache import MLLMCacheManager  # noqa: E402
from .multimodal_processor import MultimodalProcessor  # noqa: E402
from .repetition_guard import detect_repeated_token_suffix  # noqa: E402
from .request import (  # noqa: E402
    ENGINE_ABORT_CODE_ENGINE_ABORTED,
    ENGINE_ABORT_CODES,
    ClientRequestError,
    RequestOutput,
    RequestStatus,
    SamplingParams,
    classify_engine_abort,
)
from .runtime.model_performance import get_model_performance_ledger  # noqa: E402

logger = logging.getLogger(__name__)


def collect_mllm_stop_tokens(processor: Any, model_config: Any = None) -> set[int]:
    """Collect the complete stop-token union used by the MLLM lane.

    Keep benchmark and serving callers on one contract.  In particular, the
    processor tokenizer's primary EOS is not sufficient for wrappers that
    expose multiple EOS ids or for architectures whose resolved EOS lives on
    the model config.
    """
    from .utils.tokenizer import RAPID_EXTRA_EOS_ATTR

    stop_tokens: set[int] = set()
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    wrapper_ids = getattr(tokenizer, "_eos_token_ids", None)
    if wrapper_ids:
        stop_tokens.update(wrapper_ids)

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_token_id, list):
        stop_tokens.update(eos_token_id)
    elif isinstance(eos_token_id, int) and not isinstance(eos_token_id, bool):
        stop_tokens.add(eos_token_id)

    eos_token_ids = getattr(tokenizer, "eos_token_ids", None)
    if isinstance(eos_token_ids, (list, set, tuple)):
        stop_tokens.update(
            item
            for item in eos_token_ids
            if isinstance(item, int) and not isinstance(item, bool)
        )
    elif isinstance(eos_token_ids, int) and not isinstance(eos_token_ids, bool):
        stop_tokens.add(eos_token_ids)

    extras = getattr(tokenizer, RAPID_EXTRA_EOS_ATTR, None)
    if extras:
        stop_tokens.update(extras)

    def _config_value(config: Any, name: str) -> Any:
        if isinstance(config, dict):
            return config.get(name)
        return getattr(config, name, None)

    def _add_ids(value: Any) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, int):
            stop_tokens.add(value)
        elif isinstance(value, (list, set, tuple)):
            stop_tokens.update(
                item
                for item in value
                if isinstance(item, int) and not isinstance(item, bool)
            )

    _add_ids(_config_value(model_config, "eos_token_id"))
    text_config = _config_value(model_config, "text_config")
    _add_ids(_config_value(text_config, "eos_token_id"))
    return stop_tokens


@dataclass
class MLLMSchedulerConfig:
    """Configuration for MLLM scheduler."""

    # Maximum concurrent MLLM requests in the batch
    max_num_seqs: int = 16
    # Prefill batch size (all queued requests are prefilled together)
    prefill_batch_size: int = 16
    # Completion batch size
    completion_batch_size: int = 16
    # Language-model prefill chunk. ``BatchedEngine._start_mllm`` applies a
    # compatibility bump to the direct MLLM default, while measured model
    # profiles may select a smaller value.
    prefill_step_size: int = 8192
    # Vision-bearing prompts cannot always be chunked because image features
    # must remain aligned with their placeholder tokens. Keep their admission
    # budget independent from the language-model prefill chunk so a measured
    # small chunk (for example Gemma 4 at 512) does not reject normal images.
    vision_prefill_token_budget: int | None = None
    # Optional image-resolution bounds forwarded to dynamic-resolution
    # processors (Qwen2.5/3-VL). Zero leaves model defaults unchanged.
    vision_min_pixels: int = 0
    vision_max_pixels: int = 0
    # Enable vision embedding cache
    enable_vision_cache: bool = True
    # Maximum cache entries
    vision_cache_size: int = 100
    # Default max tokens
    default_max_tokens: int = 256
    # Admission control: hard cap on concurrent in-flight MLLM
    # requests (queued + running). Matches the LLM scheduler
    # convention so ``max_concurrent_requests`` is uniform across
    # both engines. Default 256 provides queue depth on top of
    # ``max_num_seqs`` (waiting requests cost only the tokenised
    # prompt, not KV state). Operators who want admission tied to
    # ``max_num_seqs`` pass ``--max-concurrent-requests`` explicitly.
    max_concurrent_requests: int = 256
    # Correctness-first compatibility lane for hybrid language backbones.
    # This may only be enabled together with all three batch limits set to 1.
    allow_arrays_cache: bool = False
    # Reuse language prefixes inside the MLLM lane via mlx-vlm APC.
    enable_prefix_cache: bool = True
    # Singleton no-rebatch fast path (default ``"auto"``): skip the
    # per-request cache merge for structural B=1 batches whose leaves
    # qualify under the generator's eligibility contract. ``"off"`` is the
    # operator rollback that always takes the legacy merge/rebatch path.
    mllm_singleton_fastpath: str = "auto"

    # Prior-turn media boundary store/lookup (default ``"auto"``); ``"off"``
    # disables both directions and keeps the cold image path.
    mllm_media_prefix_cache: str = "auto"

    # Release reusable KV state after this many idle seconds, keeping the
    # weights loaded. ``None`` defers to RAPID_MLX_IDLE_CACHE_CLEAR_SECONDS;
    # 0 disables it. Same contract as the text engine's setting.
    idle_cache_clear_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.mllm_singleton_fastpath not in ("auto", "off"):
            raise ValueError(
                "mllm_singleton_fastpath must be 'auto' or 'off', "
                f"got {self.mllm_singleton_fastpath!r}"
            )
        if self.mllm_media_prefix_cache not in ("auto", "off"):
            raise ValueError(
                "mllm_media_prefix_cache must be 'auto' or 'off', "
                f"got {self.mllm_media_prefix_cache!r}"
            )
        if self.vision_prefill_token_budget is None:
            self.vision_prefill_token_budget = self.prefill_step_size
        elif self.vision_prefill_token_budget <= 0:
            raise ValueError("vision_prefill_token_budget must be positive")
        if self.vision_min_pixels < 0 or self.vision_max_pixels < 0:
            raise ValueError("vision pixel bounds must be non-negative")
        if (
            self.vision_min_pixels
            and self.vision_max_pixels
            and self.vision_min_pixels > self.vision_max_pixels
        ):
            raise ValueError("vision_min_pixels must not exceed vision_max_pixels")
        if self.allow_arrays_cache and (
            self.max_num_seqs != 1
            or self.prefill_batch_size != 1
            or self.completion_batch_size != 1
        ):
            raise ValueError(
                "ArraysCache MLLM compatibility requires max_num_seqs, "
                "prefill_batch_size, and completion_batch_size to all be 1"
            )


@dataclass
class MLLMRequest:
    """
    Extended request for MLLM processing.

    Includes all multimodal data needed for generation.
    """

    request_id: str
    prompt: str | list[int]
    images: list[str] | None = None
    videos: list[str] | None = None
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    stop: list[str] = field(default_factory=list)  # Text-based stop sequences
    video_fps: float | None = None
    video_max_frames: int | None = None
    arrival_time: float = field(default_factory=time.time)
    first_token_time: float | None = None
    _performance_recorded: bool = field(default=False, init=False, repr=False)

    # Batch generator UID (assigned when scheduled)
    batch_uid: int | None = None

    # Status tracking
    status: RequestStatus = RequestStatus.WAITING
    output_text: str = ""
    output_tokens: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    stop_tail: str = ""
    stop_text: str = ""
    stop_text_len: int = 0

    # Token counts
    num_prompt_tokens: int = 0
    num_output_tokens: int = 0
    cached_tokens: int = 0
    prefix_boundary: int = 0
    lifecycle_admission_token: str | None = None
    logits_processors: list[Callable] = field(default_factory=list)


def _find_stop_match_in_new_window(
    text: str, new_text_start_len: int, stop_params: list[str]
) -> tuple[int, str] | None:
    """Find stops that overlap the newly searchable suffix of ``text``."""
    if not stop_params:
        return None
    max_stop_len = max(len(s) for s in stop_params)
    keep = max(0, max_stop_len - 1)
    window_base = max(0, new_text_start_len - keep)
    stop_window = text[window_base:]
    match: tuple[int, str] | None = None
    for stop_str in stop_params:
        if not stop_str:
            continue
        search_from = max(0, new_text_start_len - window_base - len(stop_str) + 1)
        local_idx = stop_window.find(stop_str, search_from)
        if local_idx != -1:
            global_idx = window_base + local_idx
            if match is None or global_idx < match[0]:
                match = (global_idx, stop_str)
    return match


@dataclass
class MLLMSchedulerOutput:
    """
    Output from a scheduling step.

    Contains information about what was scheduled and results.
    """

    # Requests scheduled in this step
    scheduled_request_ids: list[str] = field(default_factory=list)
    # Total tokens scheduled
    num_scheduled_tokens: int = 0
    # Requests that finished in this step
    finished_request_ids: set[str] = field(default_factory=set)
    # Request outputs (tokens generated)
    outputs: list[RequestOutput] = field(default_factory=list)
    # Whether any work was done
    has_work: bool = False


class MLLMScheduler:
    """
    Scheduler for Vision Language Model requests with continuous batching.

    This scheduler manages the lifecycle of MLLM requests using the
    MLLMBatchGenerator for efficient batch processing:

    1. Requests arrive and are added to the waiting queue
    2. Scheduler moves requests from waiting to running (via batch generator)
    3. step() generates one token for ALL running requests simultaneously
    4. Finished requests are removed and outputs returned

    Example:
        >>> scheduler = MLLMScheduler(model, processor, config)
        >>> # Add requests
        >>> request_id = scheduler.add_request(
        ...     prompt="What's in this image?",
        ...     images=["photo.jpg"]
        ... )
        >>> # Run generation loop
        >>> while scheduler.has_requests():
        ...     output = scheduler.step()
        ...     for req_output in output.outputs:
        ...         if req_output.finished:
        ...             print(f"Finished: {req_output.output_text}")

    For async usage with streaming:
        >>> await scheduler.start()
        >>> request_id = await scheduler.add_request_async(...)
        >>> async for output in scheduler.stream_outputs(request_id):
        ...     print(output.new_text, end="")
    """

    # Defaults for the idle KV release; ``__init__`` resolves the real setting.
    _idle_cache_clear_seconds: float = 0.0
    _idle_cache_clear_armed: bool = True
    _last_request_activity: float = 0.0

    # Work currently on the step executor; shutdown drains it.
    _inflight_step_cf: concurrent.futures.Future | None = None

    def __init__(
        self,
        model: Any,
        processor: Any,
        config: MLLMSchedulerConfig | None = None,
        step_executor: Any | None = None,
        model_name: str | None = None,
    ):
        """
        Initialize MLLM scheduler.

        Args:
            model: The VLM model
            processor: The VLM processor
            config: Scheduler configuration
            step_executor: Optional pre-created single-thread ThreadPoolExecutor
                that owns the ``mllm-step`` worker. The model MUST have been
                loaded on this executor — under mlx-lm 0.31.3+, every later
                ``mx.eval`` against the model weights has to come from the
                same thread that created them. If ``None``, a fresh executor
                is created in ``_process_loop`` (the caller-loaded model will
                then crash with ``Stream(gpu, N) in current thread``).
        """
        self.model = model
        self.processor = processor
        self.config = config or MLLMSchedulerConfig()
        self._injected_step_executor = step_executor
        self.cooperative_prefill = False

        # Get model config
        self.model_config = getattr(model, "config", None)

        # Multimodal processor for input preparation
        self.mm_processor = MultimodalProcessor(
            model=model,
            processor=processor,
            config=self.model_config,
        )

        # Vision cache for repeated images
        self.vision_cache: MLLMCacheManager | None = None
        if self.config.enable_vision_cache:
            self.vision_cache = MLLMCacheManager(
                max_entries=self.config.vision_cache_size
            )

        # Get stop tokens from tokenizer
        self.stop_tokens = self._get_stop_tokens()

        # #1049 — harmony family gate for channel-scoped user stops.
        # See ``Scheduler.__init__`` for the full rationale. VLM
        # harmony models are unusual today (gpt-oss is text-only) but
        # the guardrail belongs on both scheduler paths in parity so a
        # future harmony-VLM has the same protection.
        from .reasoning.harmony_stop import is_harmony_family_tokenizer

        _tok_for_gate = (
            self.processor.tokenizer
            if hasattr(self.processor, "tokenizer")
            else self.processor
        )
        self._is_harmony_family = is_harmony_family_tokenizer(_tok_for_gate)

        # Batch generator (created lazily)
        self.batch_generator: MLLMBatchGenerator | None = None

        # Request management - following vLLM's design
        self.waiting: deque[MLLMRequest] = deque()  # Waiting queue (FCFS)
        self.running: dict[str, MLLMRequest] = {}  # Running requests by ID
        # Transition-owned queue-depth evidence. Unlike event-loop polling,
        # these counters cannot miss a short-lived admission while Metal work
        # blocks the observer. They are also useful in operational stats.
        self._max_num_waiting_observed = 0
        self._max_num_running_observed = 0
        self._observed_running_with_waiter = False
        self.requests: dict[str, MLLMRequest] = {}  # All requests by ID
        self._generation_paused = False
        self._paused_add_allowance = 0
        self._paused_admission_tokens: set[str] = set()
        self.finished_req_ids: set[str] = set()  # Recently finished

        # Mapping between our request IDs and BatchGenerator UIDs
        self.request_id_to_uid: dict[str, int] = {}
        self.uid_to_request_id: dict[int, str] = {}

        # Per-request streaming detokenizers for UTF-8-safe incremental decode
        self._detokenizer_pool: dict[str, Any] = {}

        # Output queues for async streaming
        self.output_queues: dict[str, asyncio.Queue] = {}

        # Thread-safe set for deferred aborts (event loop → executor thread).
        # CPython GIL guarantees set.add() and set.pop() are atomic.
        self._pending_abort_ids: set[str] = set()
        # M-01 codex r2 BLOCKING #2: lifetime de-dup ledger for the
        # total cancellation counter. Mirror of
        # ``Scheduler._cancelled_request_ids`` — see that comment for
        # the rationale (TL;DR: ``_pending_abort_ids`` drains every
        # step so it's the wrong ledger to dedupe a lifetime counter
        # against).
        self._cancelled_request_ids: set[str] = set()
        # M-01: once-per-request guard for the disconnect-cause
        # sub-counter. Mirrors ``Scheduler._disconnect_abort_ids`` —
        # the helper-layer ``_force_abort_request`` may fire two or
        # three times per disconnect (disconnect branch + GeneratorExit
        # branch + finally belt-and-suspenders) so the sub-counter
        # needs its own de-dup set instead of leaning on
        # ``_pending_abort_ids`` which drains every step.
        self._disconnect_abort_ids: set[str] = set()
        # M-01 codex r1 BLOCKING #4/#5: same atomicity rationale as
        # ``Scheduler._cancel_counter_lock`` — the check-add-increment
        # for both the total and via_disconnect counters must be
        # serialized across threads. MLLM-active engines reach this
        # path from the same disconnect_guard multi-branch fire AND
        # the explicit cancel route, so the concurrency surface is
        # identical.
        self._cancel_counter_lock = threading.Lock()
        # Aborted request IDs that need queue signaling (executor → event loop).
        self._aborted_queue_ids: set[str] = set()
        self._abort_error_kinds: dict[str, str] = {}

        # Optional idle release of reusable KV state (see MLLMSchedulerConfig).
        idle_clear = self.config.idle_cache_clear_seconds
        if idle_clear is None:
            from .engine_core import _env_float

            idle_clear = _env_float("RAPID_MLX_IDLE_CACHE_CLEAR_SECONDS", 0.0)
        self._idle_cache_clear_seconds = max(0.0, float(idle_clear))
        self._last_request_activity = time.monotonic()

        # Async processing control
        self._running = False
        self._processing_task: asyncio.Task | None = None
        self._step_executor = None  # ThreadPoolExecutor, created in _process_loop

        # Event-driven wake for the idle scheduler loop. When there are no
        # requests to process, ``_process_loop`` waits on this Event instead of
        # polling with a fixed 10ms sleep, so a freshly-arrived request is
        # picked up in microseconds rather than after up to a full poll tick.
        # ``add_request`` sets it right after appending to ``self.waiting``;
        # both run on the server event-loop thread, so the set/wait pair is
        # single-loop and race-free. A bounded ``wait_for`` timeout in the loop
        # is retained purely as a belt-and-suspenders liveness floor — a missed
        # wake can never wedge the loop for longer than one tick. Created here
        # (not bound to a loop until first awaited, per asyncio semantics) so it
        # exists before ``start()``.
        self._new_request_event = asyncio.Event()

        # Memory management: periodic mx.clear_cache() to free Metal buffer pool
        self._step_count = 0
        self._clear_cache_interval = 32

        # Statistics
        self.num_requests_processed = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        # M-01: cancellation observability — mirror of the text-path
        # scheduler counters so /metrics renders a stable series on
        # MLLM-active engines. See ``Scheduler.__init__`` for the full
        # rationale. Observability only — abort semantics unchanged.
        self.num_requests_cancelled = 0
        self.num_requests_cancelled_via_disconnect = 0
        # Exact-token repetition protection is a scheduler lifecycle policy,
        # not a tool-calling feature. Keep the same terminal counter as the
        # text scheduler so metrics remain lane-independent.
        self.num_repetition_loop_stops = 0
        # The MLLM lane currently has no preventative logits intervention;
        # publish the common zero-valued series rather than making metrics
        # consumers infer lane support from a missing key.
        self.num_repetition_loop_breaks = 0
        self.performance = get_model_performance_ledger(model_name)

    def _request_timings(
        self, request: MLLMRequest
    ) -> tuple[float | None, float | None]:
        """Return TTFT and inverse-TPOT decode speed for a terminal request."""
        if request.first_token_time is None or request.num_output_tokens == 0:
            return None, None
        ttft = max(0.0, request.first_token_time - request.arrival_time)
        decode_rate = None
        if request.num_output_tokens >= 2:
            elapsed = time.time() - request.first_token_time
            if elapsed > 0:
                decode_rate = (request.num_output_tokens - 1) / elapsed
        return ttft, decode_rate

    def _record_terminal_performance(self, request: MLLMRequest, outcome: str) -> None:
        """Record one MLLM request lifetime without changing its lifecycle."""
        try:
            ttft, decode_rate = self._request_timings(request)
            self.performance.record_request_performance(
                request,
                outcome,
                ttft_seconds=ttft,
                decode_tokens_per_second=decode_rate,
            )
        except Exception:
            logger.debug(
                "Failed to record MLLM performance for %s",
                getattr(request, "request_id", "<unknown>"),
            )

    def _match_user_stop(
        self,
        text: str,
        new_text_start_len: int,
        stop_params: list[str],
        reasoning_stop_scope: Any | None = None,
        *,
        terminal: bool = False,
    ) -> tuple[int, str] | None:
        """Rolling user-stop matcher with harmony channel scoping.

        Non-harmony models: delegate to the module-level
        ``_find_stop_match_in_new_window`` — same rolling-window shape
        as before this method existed. Harmony (gpt-oss) models scope
        the match to the ``<|channel|>final<|message|>`` body region
        only; the analysis-channel CoT is stop-agnostic (#1049).
        ``<think>``-style reasoning models with a ``reasoning_stop_scope``
        scope it to the answer after the reasoning close marker.

        Returns ``(idx, stop_str)`` for the earliest matching stop, or
        ``None`` if no stop is present in the searchable window. The
        tuple shape matches the pre-#1049 ``_find_stop_match_in_new_window``
        return so callers don't need to change.
        """
        span: tuple[int, int] | None
        if not self._is_harmony_family:
            if reasoning_stop_scope is None:
                return _find_stop_match_in_new_window(
                    text, new_text_start_len, stop_params
                )
            from .reasoning.think_stop import answer_start

            start = answer_start(text, reasoning_stop_scope, terminal=terminal)
            if start is None:
                # Still reasoning — user stops cannot fire.
                return None
            span = (start, len(text))
        else:
            from .reasoning.harmony_stop import find_harmony_final_span

            span = find_harmony_final_span(text)
        if span is None:
            # Not yet in the final channel — user stops cannot fire.
            return None
        body_start, body_end = span
        if body_start >= body_end:
            return None
        # Restrict the rolling matcher to the final-channel body. The
        # ``new_text_start_len`` offset is anchored to the full ``text``
        # buffer, so if the matcher's window would extend into the
        # analysis-channel region we clamp it to ``body_start``. That
        # keeps the rolling-window optimization (max_stop_len - 1 keep
        # bytes) intact within the final-channel span while ensuring
        # analysis-channel CoT can never trigger a match.
        body_text = text[body_start:body_end]
        body_new_start = max(0, new_text_start_len - body_start)
        # Cap the new-start to the body length so the matcher's
        # ``search_from`` computation stays inside ``body_text``.
        body_new_start = min(body_new_start, len(body_text))
        match = _find_stop_match_in_new_window(body_text, body_new_start, stop_params)
        if match is None:
            return None
        local_idx, stop_str = match
        return (body_start + local_idx, stop_str)

    def _get_stop_tokens(self) -> set[int]:
        """Get stop token IDs from tokenizer.

        Mirrors ``Scheduler._get_stop_tokens`` — see that docstring
        for the rationale behind the tokenizer sources.  Multimodal
        loaders also expose the resolved model EOS on ``model.config``;
        that value can differ from the processor tokenizer's primary EOS
        (Qwen3.5 is one such checkpoint), so it must participate in the
        same union used by the batch generator.
        """
        return collect_mllm_stop_tokens(
            self.processor, getattr(self, "model_config", None)
        )

    def _ensure_batch_generator(self) -> None:
        """Ensure batch generator exists."""
        if self.batch_generator is None:
            from mlx_lm.sample_utils import make_sampler

            # Default sampler (can be overridden per-request in future)
            sampler = make_sampler(temp=0.7, top_p=0.9)
            vision_prefill_token_budget = self.config.vision_prefill_token_budget
            assert vision_prefill_token_budget is not None

            self.batch_generator = MLLMBatchGenerator(
                model=self.model,
                processor=self.processor,
                mm_processor=self.mm_processor,
                max_tokens=self.config.default_max_tokens,
                stop_tokens=self.stop_tokens,
                sampler=sampler,
                prefill_batch_size=self.config.prefill_batch_size,
                completion_batch_size=self.config.completion_batch_size,
                allow_arrays_cache=self.config.allow_arrays_cache,
                prefill_step_size=self.config.prefill_step_size,
                vision_prefill_token_budget=vision_prefill_token_budget,
                vision_min_pixels=self.config.vision_min_pixels,
                vision_max_pixels=self.config.vision_max_pixels,
                enable_prefix_cache=self.config.enable_prefix_cache,
                singleton_fastpath=self.config.mllm_singleton_fastpath,
                media_prefix_cache=self.config.mllm_media_prefix_cache,
                structural_singleton=(
                    self.config.max_num_seqs == 1
                    and self.config.prefill_batch_size == 1
                    and self.config.completion_batch_size == 1
                ),
            )
            self.batch_generator.cooperative_prefill = self.cooperative_prefill
            self.batch_generator._prefill_memory_guard = getattr(
                self, "_prefill_memory_guard", None
            )

    # ========== Sync API (step-based) ==========

    def add_request(
        self,
        prompt: str | list[int],
        images: list[str] | None = None,
        videos: list[str] | None = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
        video_fps: float | None = None,
        video_max_frames: int | None = None,
        request_id: str | None = None,
        **kwargs,
    ) -> str:
        """
        Add a multimodal request to the scheduler (sync version).

        Args:
            prompt: Text prompt (should be formatted with chat template)
            images: List of image inputs (paths, URLs, base64)
            videos: List of video inputs
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            stop: Text-based stop sequences
            video_fps: FPS for video frame extraction
            video_max_frames: Max frames to extract from video
            request_id: Optional custom request ID
            **kwargs: Additional generation parameters

        Returns:
            Request ID for tracking
        """
        with self._request_state_lock():
            if getattr(self, "_generation_paused", False):
                from .scheduler import BackpressureError

                allowed: set[str] = getattr(self, "_paused_admission_tokens", set())
                token = kwargs.get("lifecycle_admission_token")
                if token not in allowed:
                    raise BackpressureError(
                        "generation is paused for a model lifecycle operation"
                    )
        if request_id is None:
            request_id = str(uuid.uuid4())

        # Admission control: same gate as the LLM scheduler so MLLM
        # paths can't bypass the cap by going through this code path.
        cap = getattr(self.config, "max_concurrent_requests", None)
        if cap is not None and cap > 0 and len(self.requests) >= cap:
            from .scheduler import BackpressureError

            raise BackpressureError(
                f"max_concurrent_requests={cap} reached "
                f"(currently {len(self.requests)} in-flight)"
            )

        # OpenAI-spec penalty passthrough (#512). Pop with the same defaults
        # ``SamplingParams`` uses so the MLLM path matches the LLM path's
        # "absence == neutral" contract. Callers that never set these keys
        # (every non-OpenAI MLLM caller pre-#512) get the no-op fast path
        # inside ``_maybe_apply_penalty_processors``.
        #
        # Default only on ``None`` (not falsy numeric values) — the API
        # schema accepts ``repetition_penalty=0.0`` (a legitimate, if
        # extreme, value) and the LLM path preserves it on the
        # ``SamplingParams``; collapsing via ``or 1.0`` would silently
        # rewrite that to neutral (codex r1 MAJOR #2).
        def _pop_penalty(name: str, neutral: float) -> float:
            raw = kwargs.pop(name, None)
            return neutral if raw is None else float(raw)

        repetition_penalty = _pop_penalty("repetition_penalty", 1.0)
        presence_penalty = _pop_penalty("presence_penalty", 0.0)
        frequency_penalty = _pop_penalty("frequency_penalty", 0.0)
        logits_processors = list(kwargs.pop("logits_processors", ()) or ())
        sampling_params = SamplingParams(
            cache_persist=kwargs.pop("cache_persist", True),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=int(kwargs.pop("top_k", 0) or 0),
            min_p=float(kwargs.pop("min_p", 0.0) or 0.0),
            repetition_penalty=repetition_penalty,
            repetition_context_size=kwargs.pop("repetition_context_size", None),
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            ignore_eos=bool(kwargs.pop("ignore_eos", False)),
            seed=kwargs.pop("seed", None),
            reasoning_stop_scope=kwargs.pop("reasoning_stop_scope", None),
        )

        request = MLLMRequest(
            request_id=request_id,
            prompt=prompt,
            images=images,
            videos=videos,
            sampling_params=sampling_params,
            stop=stop or [],
            video_fps=video_fps,
            video_max_frames=video_max_frames,
            lifecycle_admission_token=kwargs.pop("lifecycle_admission_token", None),
            logits_processors=logits_processors,
            prefix_boundary=int(kwargs.pop("prefix_boundary", 0) or 0),
        )

        # D-M01-2X (0.8.2 dogfood, codex r10 BLOCKING follow-up):
        # mirror the text-path ``Scheduler.add_request`` ledger
        # clear, gated on the same critical section as the
        # ``self.requests[...] = request`` commit. Earlier clears
        # would erase the prior lifetime's dedupe even when
        # ``SamplingParams(...)``, ``MLLMRequest(...)``, or any
        # other request-construction step subsequently raised —
        # re-opening the double-count window for the OLD
        # lifetime should a late ``abort_request`` arrive between
        # the failed admit and the next successful one. The
        # ledgers are otherwise lifetime-persistent across the
        # abort+cleanup window; see
        # ``Scheduler.remove_finished_request`` docstring for the
        # multi-branch race repro the persistence plugs.
        self._commit_request(request)
        # Wake the idle scheduler loop immediately (see ``_new_request_event``)
        # instead of letting it sleep out its poll tick. Safe from here: both
        # request collections were published atomically above.
        new_request_event = getattr(self, "_new_request_event", None)
        if new_request_event is not None:
            new_request_event.set()

        logger.debug(
            f"Added MLLM request {request_id}: "
            f"{len(images or [])} images, {len(videos or [])} videos"
        )

        return request_id

    def _commit_request(self, request: MLLMRequest) -> None:
        """Atomically publish a request to lifecycle truth and the run queue."""

        with self._request_state_lock():
            if request.request_id in self.requests:
                raise ValueError(f"Request {request.request_id} already exists")
            if getattr(self, "_generation_paused", False):
                from .scheduler import BackpressureError

                commit_tokens: set[str] = getattr(
                    self, "_paused_admission_tokens", set()
                )
                token = request.lifecycle_admission_token
                if token is None or token not in commit_tokens:
                    raise BackpressureError(
                        "generation is paused for a model lifecycle operation"
                    )
                commit_tokens.remove(token)
            self._cancelled_request_ids.discard(request.request_id)
            self._disconnect_abort_ids.discard(request.request_id)
            self.requests[request.request_id] = request
            self.waiting.append(request)
            self._record_queue_depth_observation()

    def _record_queue_depth_observation(self) -> None:
        """Record queue depth at the exact lifecycle transition."""

        # Several lifecycle/error tests intentionally construct a defensive
        # partial scheduler with ``__new__``. Keep instrumentation inert for
        # that supported shape instead of changing request publication.
        waiting = len(getattr(self, "waiting", ()))
        running = len(getattr(self, "running", {}))
        self._max_num_waiting_observed = max(
            getattr(self, "_max_num_waiting_observed", 0), waiting
        )
        self._max_num_running_observed = max(
            getattr(self, "_max_num_running_observed", 0), running
        )
        self._observed_running_with_waiter = bool(
            getattr(self, "_observed_running_with_waiter", False)
            or (running > 0 and waiting > 0)
        )

    def set_generation_paused(self, paused: bool, *, add_allowance: int = 0) -> None:
        """Close or reopen scheduler admission for model replacement."""

        with self._request_state_lock():
            self._generation_paused = bool(paused)
            self._paused_add_allowance = max(0, int(add_allowance)) if paused else 0
            self._paused_admission_tokens = set()

    def pause_generation_admission(self, admission_tokens: set[str], mode: str) -> None:
        """Close admission and preserve only pre-pause route reservations."""

        with self._request_state_lock():
            self._generation_paused = True
            owned = {
                request.lifecycle_admission_token
                for request in self.requests.values()
                if request.lifecycle_admission_token is not None
            }
            pending = set(admission_tokens) - owned
            self._paused_admission_tokens = pending if mode == "wait" else set()
            self._paused_add_allowance = len(self._paused_admission_tokens)

    def request_ids_snapshot(self) -> tuple[str, ...]:
        """Return a lock-protected snapshot of queued and running IDs."""

        with self._request_state_lock():
            return tuple(self.requests)

    def _request_state_lock(self):
        """Return the request lock, including for minimal test doubles."""

        lock = getattr(self, "_cancel_counter_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._cancel_counter_lock = lock
        return lock

    def abort_request(self, request_id: str, *, error_kind: str | None = None) -> bool:
        """
        Queue request for abort.  Thread-safe (called from event loop).

        The actual abort is deferred to the executor thread (inside
        ``_step_no_queue``) to avoid racing with in-flight GPU work
        and shared scheduler state mutations.

        Args:
            request_id: The request ID to abort

        Returns:
            True when an active/queued request was enqueued for abort, False
            when ``request_id`` is unknown to this scheduler. F-151
            hardening: previously this method returned True unconditionally,
            so the route layer would respond ``{"cancelled": true}`` for any
            attacker-supplied string. The route uses the False return as the
            404 signal.
        """
        # Match the text scheduler's notion of "known": currently admitted
        # (``requests``), in a live batch (``request_id_to_uid``), currently
        # running, or already pending abort (idempotent double-cancel). We
        # do NOT count ``finished_req_ids`` — the route contract is
        # "404 when already finished".
        # M-01 codex r1 BLOCKING #4 + r2 BLOCKING #2 + r6 BLOCKING #2:
        # membership check AND check-add-increment serialized under
        # the same lock to close the stale-admission race against
        # ``_do_abort_request`` clearing the dedupe ledgers. See
        # ``Scheduler.abort_request`` for the full rationale.
        with self._cancel_counter_lock:
            if not (
                request_id in self.requests
                or request_id in self.request_id_to_uid
                or request_id in self.running
                or request_id in self._pending_abort_ids
            ):
                logger.debug("Rejected abort for unknown MLLM request_id")
                return False
            already_counted = request_id in self._cancelled_request_ids
            self._cancelled_request_ids.add(request_id)
            self._pending_abort_ids.add(request_id)
            if error_kind is not None:
                abort_error_kinds = getattr(self, "_abort_error_kinds", None)
                if abort_error_kinds is None:
                    abort_error_kinds = {}
                    self._abort_error_kinds = abort_error_kinds
                abort_error_kinds[request_id] = error_kind
            if not already_counted:
                self.num_requests_cancelled += 1
        logger.debug(f"Enqueued abort for request {request_id}")
        return True

    def record_disconnect_abort(self, request_id: str) -> None:
        """M-01: attribute a previously-accepted abort to client disconnect.

        Mirrors ``Scheduler.record_disconnect_abort`` so MLLM-active
        engines surface the same ``via_disconnect`` sub-counter on
        /metrics. See that method's docstring for the once-per-request
        semantics, lock-based atomicity contract (codex r1 BLOCKING
        #5), and thread-safety guarantees.

        Codex r7 NIT #3: gate on ``_cancelled_request_ids`` so the
        ``via_disconnect_total <= cancelled_total`` dashboard
        invariant holds by construction even on programmer error.
        """
        try:
            if not request_id:
                return
            with self._cancel_counter_lock:
                if request_id not in self._cancelled_request_ids:
                    return
                if request_id not in self._disconnect_abort_ids:
                    self._disconnect_abort_ids.add(request_id)
                    self.num_requests_cancelled_via_disconnect += 1
        except Exception:  # pragma: no cover - belt-and-suspenders
            pass

    def _process_pending_aborts(self) -> None:
        """Drain and execute pending abort requests.

        Must be called from the executor / step thread only.
        """
        while self._pending_abort_ids:
            request_id = self._pending_abort_ids.pop()
            self._do_abort_request(request_id)

    def _do_abort_request(self, request_id: str) -> None:
        """Actually abort a request.  Must run on the step thread."""
        request = self.requests.get(request_id)

        # Remove from waiting queue
        if request is not None and request.status == RequestStatus.WAITING:
            try:
                self.waiting.remove(request)
            except ValueError:
                pass

        # Remove from batch generator
        if request_id in self.request_id_to_uid:
            uid = self.request_id_to_uid[request_id]
            if self.batch_generator is not None:
                self.batch_generator.remove([uid])
            del self.uid_to_request_id[uid]
            del self.request_id_to_uid[request_id]

        if request_id in self.running:
            del self.running[request_id]

        # Credit in-flight tokens so dashboard metrics stay accurate
        # (without this, aborted requests' tokens vanish from /v1/status).
        # Same ``request is not None`` guard as below — late/duplicate
        # aborts arrive after self.requests.pop() and would otherwise
        # raise AttributeError on the dereference.
        if request is not None:
            self.total_prompt_tokens += request.num_prompt_tokens
            if request.num_output_tokens > 0:
                self.total_completion_tokens += request.num_output_tokens
            self._record_terminal_performance(request, "cancelled")

        # Mark as aborted
        if request is not None:
            request.status = RequestStatus.FINISHED_CANCELLED
        self.finished_req_ids.add(request_id)

        # D-M01-2X + D-M01-DEAD (0.8.2 dogfood): do NOT discard the
        # dedupe ledgers — keep them lifetime-persistent. Mirrors
        # the same fix applied to ``Scheduler.remove_finished_request``
        # in the text path. See that docstring for the full repro of
        # the disconnect_guard multi-branch fire race that wiping
        # these ledgers opens up. The MLLM path has the SAME race
        # surface (disconnect_guard fires from up to three branches,
        # each may invoke ``abort_request`` against the MLLM
        # scheduler) — so keeping the ledger persistent here is
        # required for the dashboard invariant
        # ``via_disconnect_total <= cancelled_total`` and the
        # "exactly one tick per abort" contract that three personas
        # independently observed broken on PyPI 0.8.2.
        with self._request_state_lock():
            self.requests.pop(request_id, None)
            self._detokenizer_pool.pop(request_id, None)
            # Do NOT write to output_queues here — this may run on the
            # executor thread where asyncio.Queue is not safe. Mark for
            # signaling on the event-loop thread while holding the same lock
            # reset() uses to clear the reason and delivery ledgers.
            self._aborted_queue_ids.add(request_id)

        logger.debug(f"Aborted request {request_id}")
        mx.clear_cache()

    def has_requests(self) -> bool:
        """Check if there are any pending or running requests."""
        return bool(self.waiting or self.running)

    def get_num_waiting(self) -> int:
        """Get number of waiting requests."""
        return len(self.waiting)

    def get_num_running(self) -> int:
        """Get number of running requests."""
        return len(self.running)

    def _schedule_waiting(self) -> list[MLLMRequest]:
        """
        Move requests from waiting queue to running.

        Returns:
            List of requests that were scheduled
        """
        self._ensure_batch_generator()

        scheduled = []
        batch_requests = []

        while self.waiting and len(self.running) < self.config.max_num_seqs:
            request = self.waiting.popleft()

            # Create batch request
            batch_req = MLLMBatchRequest(
                uid=-1,  # Will be assigned by batch generator
                request_id=request.request_id,
                prompt=request.prompt,
                images=request.images,
                videos=request.videos,
                cache_persist=getattr(request.sampling_params, "cache_persist", True),
                max_tokens=request.sampling_params.max_tokens,
                temperature=request.sampling_params.temperature,
                top_p=request.sampling_params.top_p,
                top_k=request.sampling_params.top_k,
                min_p=request.sampling_params.min_p,
                seed=request.sampling_params.seed,
                # OpenAI-spec penalty passthrough (#512). Default neutral
                # values are no-ops inside ``_maybe_apply_penalty_processors``.
                repetition_penalty=request.sampling_params.repetition_penalty,
                repetition_context_size=(
                    request.sampling_params.repetition_context_size
                ),
                presence_penalty=request.sampling_params.presence_penalty,
                frequency_penalty=request.sampling_params.frequency_penalty,
                logits_processors=request.logits_processors,
                ignore_eos=request.sampling_params.ignore_eos,
                prefix_boundary=request.prefix_boundary,
                video_fps=request.video_fps,
                video_max_frames=request.video_max_frames,
            )
            batch_requests.append(batch_req)

            request.status = RequestStatus.RUNNING
            self.running[request.request_id] = request
            self._record_queue_depth_observation()
            scheduled.append(request)

        # Insert into batch generator
        if batch_requests and self.batch_generator is not None:
            uids = self.batch_generator.insert(batch_requests)

            for uid, request in zip(uids, scheduled):
                self.request_id_to_uid[request.request_id] = uid
                self.uid_to_request_id[uid] = request.request_id
                request.batch_uid = uid

                logger.debug(f"Scheduled request {request.request_id} (uid={uid})")

        return scheduled

    def _process_batch_responses(
        self, responses: list[MLLMBatchResponse]
    ) -> tuple[list[RequestOutput], set[str]]:
        """
        Process responses from batch generator.

        Args:
            responses: List of MLLMBatchResponse objects

        Returns:
            Tuple of (outputs, finished_request_ids)
        """
        outputs = []
        finished_ids = set()
        terminal_performance_requests: list[MLLMRequest] = []

        tokenizer = (
            self.processor.tokenizer
            if hasattr(self.processor, "tokenizer")
            else self.processor
        )

        for response in responses:
            request_id = self.uid_to_request_id.get(response.uid)
            if request_id is None:
                continue

            request = self.running.get(request_id)
            if request is None:
                continue

            # Stamp prompt-token count on the request once the batch
            # generator has actually preprocessed the prompt (vision
            # encoding includes image-patch token expansion, so the
            # count can only be known AFTER ``_process_prompts``). Pre-
            # fix this field was never assigned, so MLLM responses always
            # reported ``usage.prompt_tokens=0``. The check is "only set
            # once" semantics: the first response carries the real count
            # and we memoise it on the ``MLLMRequest`` so every later
            # streaming chunk + the final response inherit it. ``> 0``
            # filters out the default-zero responses from corner cases
            # (text-only fallback that somehow lands here with no
            # preprocessing) so we don't overwrite a real count with 0.
            if request.num_prompt_tokens == 0:
                resp_pt = getattr(response, "prompt_tokens", 0) or 0
                if resp_pt > 0:
                    request.num_prompt_tokens = resp_pt
            if request.cached_tokens == 0:
                resp_cached = getattr(response, "cached_tokens", 0) or 0
                if (
                    isinstance(resp_cached, int)
                    and not isinstance(resp_cached, bool)
                    and resp_cached > 0
                ):
                    request.cached_tokens = int(resp_cached)

            token_is_control_stop_token = bool(
                getattr(response, "token_is_stop_token", False)
            )

            # Append generated content tokens to request state. Backend
            # EOS/control stop ids are scheduler control signals, not user
            # output, so they must not appear in output_token_ids either.
            if not token_is_control_stop_token:
                request.output_tokens.append(response.token)
            request.num_output_tokens = len(request.output_tokens)
            if request.num_output_tokens and request.first_token_time is None:
                request.first_token_time = time.time()

            finish_reason = response.finish_reason
            repetition_error: str | None = None
            if (
                finish_reason is None
                and not request.sampling_params.ignore_eos
                and request.num_output_tokens % 8 == 0
            ):
                repetition_match = detect_repeated_token_suffix(request.output_tokens)
                if repetition_match is not None:
                    finish_reason = "abort"
                    repetition_error = (
                        "Model generation aborted: exact repetition loop "
                        "detected "
                        f"(period_tokens={repetition_match.period_tokens}, "
                        f"repeats={repetition_match.repeats})"
                    )
                    self.num_repetition_loop_stops += 1
                    # The batch generator only retires rows for its own EOS or
                    # length finishes. This stop is scheduler-generated, so
                    # remove the row now; otherwise it keeps decoding after the
                    # public request has finished and recreates the Metal-handle
                    # exhaustion this guard is meant to prevent.
                    if self.batch_generator is None:
                        raise RuntimeError(
                            "MLLM repetition stop without a batch generator"
                        )
                    self.batch_generator.remove([response.uid])
                    logger.warning(
                        "Stopping multimodal request %s after exact token loop "
                        "(period_tokens=%d repeats=%d completion_tokens=%d)",
                        request_id,
                        repetition_match.period_tokens,
                        repetition_match.repeats,
                        request.num_output_tokens,
                    )

            # Decode the new token using streaming detokenizer (UTF-8 safe).
            # Backend EOS/control stop tokens are not decoded. Backend
            # responses that finish with normal text still detokenize so
            # the rolling matcher can keep visible text before a user stop.
            had_detok = request_id in self._detokenizer_pool
            if not had_detok:
                if hasattr(tokenizer, "detokenizer"):
                    detok = tokenizer.detokenizer
                else:
                    detok = NaiveStreamingDetokenizer(tokenizer)
                detok.reset()
                self._detokenizer_pool[request_id] = detok
            detok = self._detokenizer_pool[request_id]
            stop_params = [s for s in request.stop if s] if request.stop else []
            if token_is_control_stop_token:
                new_text = ""
            else:
                detok.add_token(response.token)
                new_text = detok.last_segment
            detok_finalized = False
            if finish_reason is not None and (
                stop_params or token_is_control_stop_token
            ):
                baseline_prefix = (
                    request.stop_text if request.stop_text else request.output_text
                )
                baseline_text = baseline_prefix + (
                    new_text if isinstance(new_text, str) else ""
                )
                detok.finalize()
                detok_finalized = True
                finalized_text = detok.text
                if isinstance(finalized_text, str) and finalized_text.startswith(
                    baseline_text
                ):
                    new_text = finalized_text[len(baseline_text) :]
                    if baseline_text:
                        new_text = baseline_text[len(baseline_prefix) :] + new_text
            if not isinstance(new_text, str):
                # Unit-test mocks may not implement the streaming
                # detokenizer contract. Production detokenizers
                # return str; this fallback keeps legacy tests and
                # defensive adapters on the same stop path.
                new_text = (
                    ""
                    if token_is_control_stop_token
                    else tokenizer.decode([response.token])
                )

            output_new_text = new_text
            output_output_text = ""
            output_finished = False
            output_finish_reason: str | None = None
            output_matched_stop: str | None = None

            stop_trimmed = False
            if (finish_reason != "stop" or new_text) and stop_params:
                if (
                    not had_detok
                    and request.stop_text_len == 0
                    and not request.stop_tail
                    and len(request.output_tokens) > 1
                ):
                    # Direct scheduler tests and defensive adapters can
                    # enter here with historical output_tokens but no
                    # streaming detokenizer state. Seed from a one-time
                    # full decode only for that no-detok legacy shape.
                    # If a detokenizer already exists, empty new_text means
                    # it is buffering partial bytes; offsets must wait for
                    # the detokenizer to emit text.
                    request.stop_text = tokenizer.decode(request.output_tokens[:-1])
                    request.stop_text_len = len(request.stop_text)
                    max_stop_len = max(len(s) for s in stop_params)
                    keep = max(0, max_stop_len - 1)
                    request.stop_tail = request.stop_text[-keep:] if keep else ""
                    request.output_text = request.stop_text
                    output_output_text = request.output_text
                prev_text_len = request.stop_text_len
                if stop_params and new_text:
                    max_stop_len = max(len(s) for s in stop_params)
                    keep = max(0, max_stop_len - 1)
                    previous_seen_len = len(request.stop_text)
                    streamed_so_far = request.stop_text + new_text
                    match = self._match_user_stop(
                        streamed_so_far,
                        previous_seen_len,
                        stop_params,
                        request.sampling_params.reasoning_stop_scope,
                        terminal=finish_reason is not None,
                    )
                    if match is not None:
                        idx, stop_str = match
                        finish_reason = "stop"
                        output_finish_reason = finish_reason
                        # H-03: pin WHICH user-supplied stop fired so
                        # the Anthropic adapter can surface
                        # ``stop_reason="stop_sequence"`` +
                        # ``stop_sequence: <str>`` per the public spec.
                        # Mirrors the text-scheduler companion change so
                        # MLLM-backed ``/v1/messages`` traffic gets the
                        # same surface as the text path.
                        output_matched_stop = stop_str
                        # Emit only the valid prefix before the stop marker
                        # in new_text so streaming clients don't lose content.
                        visible_text = streamed_so_far[:idx]
                        output_new_text = visible_text[prev_text_len:]
                        request.output_text = visible_text
                        output_output_text = visible_text
                        request.stop_text = streamed_so_far
                        request.stop_text_len = len(streamed_so_far)
                        request.stop_tail = ""
                        stop_trimmed = True
                    else:
                        request.stop_text = streamed_so_far
                        if finish_reason is not None:
                            safe_upto = len(request.stop_text)
                        else:
                            safe_upto = max(0, len(request.stop_text) - keep)
                        output_new_text = request.stop_text[
                            request.stop_text_len : safe_upto
                        ]
                        request.stop_text_len = safe_upto
                        request.stop_tail = (
                            (
                                ""
                                if finish_reason is not None
                                else request.stop_text[-keep:]
                            )
                            if keep
                            else ""
                        )
                        request.output_text = request.stop_text[:safe_upto]
                        output_output_text = request.output_text
                elif stop_params:
                    # ``new_text`` may be empty while the detokenizer is
                    # holding an incomplete byte sequence. Preserve the
                    # existing tail and wait for a real text segment.
                    pass
            else:
                if finish_reason != "stop" or new_text:
                    request.output_text += new_text
                    output_output_text = request.output_text
                else:
                    output_new_text = ""
                    output_output_text = request.output_text

            # Check if finished
            if finish_reason is not None:
                if (
                    not stop_trimmed
                    and stop_params
                    and request.stop_text
                    and request.stop_text_len < len(request.stop_text)
                ):
                    match = self._match_user_stop(
                        request.stop_text,
                        request.stop_text_len,
                        stop_params,
                        request.sampling_params.reasoning_stop_scope,
                        terminal=True,
                    )
                    if match is not None:
                        idx, stop_str = match
                        finish_reason = "stop"
                        output_finish_reason = finish_reason
                        visible_text = request.stop_text[:idx]
                        output_new_text = visible_text[
                            request.stop_text_len : len(visible_text)
                        ]
                        request.output_text = visible_text
                        output_output_text = visible_text
                        request.stop_text_len = len(request.stop_text)
                        request.stop_tail = ""
                        output_matched_stop = stop_str
                        stop_trimmed = True
                if (
                    not stop_trimmed
                    and stop_params
                    and request.stop_text
                    and request.stop_text_len < len(request.stop_text)
                ):
                    held_text = request.stop_text[request.stop_text_len :]
                    request.stop_text_len = len(request.stop_text)
                    output_new_text += held_text
                    request.output_text += held_text
                    output_output_text = request.output_text
                if finish_reason == "stop":
                    request.status = RequestStatus.FINISHED_STOPPED
                elif finish_reason == "length":
                    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
                elif finish_reason == "abort":
                    request.status = RequestStatus.FINISHED_ABORTED

                output_finished = True
                output_finish_reason = finish_reason
                finished_ids.add(request_id)

                # Use trimmed output if set by stop-string check, else
                # finalize streaming detokenizer for full output.
                # Use explicit flag instead of string truthiness — empty string
                # is a valid trimmed result (stop at position 0).
                if stop_trimmed or finish_reason == "stop":
                    output_output_text = request.output_text
                else:
                    detok = self._detokenizer_pool.get(request_id)
                    if detok is not None:
                        if not detok_finalized:
                            detok.finalize()
                        output_output_text = detok.text
                    else:
                        output_output_text = tokenizer.decode(request.output_tokens)
                    request.output_text = output_output_text
                request.finish_reason = finish_reason
                self._detokenizer_pool.pop(request_id, None)

                self.total_prompt_tokens += request.num_prompt_tokens
                self.total_completion_tokens += request.num_output_tokens
                self.num_requests_processed += 1
                terminal_performance_requests.append(request)

                logger.debug(
                    f"Request {request_id} finished: {finish_reason}, "
                    f"{request.num_output_tokens} tokens"
                )

            # output_token_ids is a live reference (not a defensive copy):
            # consumers read it synchronously; the per-decode list() was O(n).
            #
            # ``logprobs`` is wired through from the MLLMBatchResponse so a
            # ``logprobs=true, top_logprobs=K`` chat request gets the same
            # per-token data the text-only AR path produces. Pre-fix the
            # MLLM path silently dropped the field — every chunk reached
            # the route with ``logprobs=None`` and the OpenAI ``choices[0].
            # logprobs`` slot serialised as ``null``. The shape matches the
            # text path's ``RequestOutput.logprobs`` field exactly so the
            # downstream ``_extract_streaming_token_logprobs`` extractor
            # works unmodified for both paths.
            outputs.append(
                RequestOutput(
                    request_id=request_id,
                    new_token_ids=[]
                    if token_is_control_stop_token
                    else [response.token],
                    new_text=output_new_text,
                    output_token_ids=request.output_tokens,
                    output_text=output_output_text,
                    finished=output_finished,
                    finish_reason=output_finish_reason,
                    prompt_tokens=request.num_prompt_tokens,
                    completion_tokens=request.num_output_tokens,
                    cached_tokens=request.cached_tokens,
                    logprobs=getattr(response, "logprobs", None),
                    matched_stop=output_matched_stop,
                    error=repetition_error,
                    error_kind="repetition" if repetition_error is not None else None,
                )
            )

        # Commit outcomes only after the entire response batch has processed.
        # A later response can still fail decoding/finalization, in which case
        # the process loop converts every pending request to a failure.
        for request in terminal_performance_requests:
            self._record_terminal_performance(request, "succeeded")
        return outputs, finished_ids

    def _cleanup_finished(self, finished_ids: set[str]) -> None:
        """Clean up finished requests."""
        for request_id in finished_ids:
            # Remove from running
            if request_id in self.running:
                del self.running[request_id]

            # Remove UID mappings
            if request_id in self.request_id_to_uid:
                uid = self.request_id_to_uid[request_id]
                if uid in self.uid_to_request_id:
                    del self.uid_to_request_id[uid]
                del self.request_id_to_uid[request_id]

            # Track as finished
            self.finished_req_ids.add(request_id)
            with self._request_state_lock():
                self.requests.pop(request_id, None)

    def _step_no_queue(self) -> MLLMSchedulerOutput:
        """Execute one scheduling step WITHOUT queue distribution.

        This is the thread-safe core of ``step()``.  It performs all
        GPU/CPU-heavy work (scheduling, vision encoding, generation)
        but does NOT touch ``self.output_queues`` (which are
        ``asyncio.Queue`` instances and not thread-safe).

        Abort requests are deferred from the event loop thread and
        processed here at the start of each step, ensuring all shared
        state mutations happen on a single thread.

        Returns:
            MLLMSchedulerOutput with results of this step.
        """
        # Process deferred aborts FIRST (same thread as all other mutations)
        self._process_pending_aborts()

        output = MLLMSchedulerOutput()

        # Schedule waiting requests
        scheduled = self._schedule_waiting()
        output.scheduled_request_ids = [r.request_id for r in scheduled]
        output.num_scheduled_tokens = sum(r.num_prompt_tokens for r in scheduled)

        # Run generation step if we have running requests
        if self.batch_generator is not None and self.running:
            try:
                responses = self.batch_generator.next()
            except (
                ValueError,
                RuntimeError,
                MemoryContextExceededError,
                MetalMemoryBackpressureError,
            ) as e:
                # Fail the requests involved in this step instead of retrying forever.
                err_msg = str(e)
                get_step_uids = getattr(self.batch_generator, "failed_step_uids", None)
                step_uids = get_step_uids() if callable(get_step_uids) else None
                if not isinstance(step_uids, (frozenset, set)):
                    step_uids = None
                error_ids = (
                    {
                        rid
                        for rid in self.running
                        if self.request_id_to_uid.get(rid) in step_uids
                    }
                    if step_uids is not None
                    else set()
                ) or set(self.running.keys())
                failed_requests = [self.running[rid] for rid in error_ids]
                is_client_error = isinstance(e, ClientRequestError)
                # Do not collapse the only actionable copy of a backend
                # failure into the bounded client message below. Request IDs
                # are safe to log and let an operator correlate the traceback
                # with access logs without exposing prompts or local model
                # paths to API clients.
                if is_client_error:
                    logger.warning(
                        "MLLM batch rejected client input (requests=%s error=%s preserved=%d)",
                        sorted(error_ids),
                        err_msg,
                        len(self.running) - len(error_ids),
                    )
                else:
                    logger.exception(
                        "MLLM batch generation failed "
                        "(exception=%s requests=%s active_rows=%d waiting=%d preserved=%d)",
                        type(e).__name__,
                        sorted(error_ids),
                        len(
                            getattr(
                                getattr(self.batch_generator, "active_batch", None),
                                "uids",
                                (),
                            )
                        ),
                        len(self.waiting),
                        len(self.running) - len(error_ids),
                    )

                # Remove from batch generator BEFORE scheduler cleanup so
                # stale requests don't poison subsequent batches.
                if self.batch_generator is not None:
                    uids_to_remove = [
                        self.request_id_to_uid[rid]
                        for rid in error_ids
                        if rid in self.request_id_to_uid
                    ]
                    if uids_to_remove:
                        self.batch_generator.remove(uids_to_remove)

                # Differentiate CLIENT errors (image/video fetch failures,
                # oversized prompt) from SERVER errors (runtime crash).
                # Client errors get a non-None ``error`` field so
                # ``stream_outputs`` can raise — letting the route layer
                # convert to HTTP 400 instead of the previous silent
                # 200+empty-content+finish_reason=length pattern that
                # caused #457 (Anthropic SDK clients + curl saw a 200 OK
                # with no signal that the image fetch had failed) and
                # #682 (Desktop users sending 1920×1080 screenshots to a
                # VLM saw an empty assistant message + "Reached max_tokens
                # before any output" rendered by the client).
                #
                # An explicit type owns the public-message trust boundary.
                # Arbitrary RuntimeError/ValueError text may include caller
                # data or local paths that happen to match the old markers.
                error_kind = (
                    "invalid_request" if is_client_error else classify_engine_abort(e)
                )
                public_error = (
                    e
                    if isinstance(
                        e, (MemoryContextExceededError, MetalMemoryBackpressureError)
                    )
                    else err_msg
                    if is_client_error
                    else "MLLM inference ran out of memory processing the request"
                    if error_kind == "insufficient_memory"
                    else (
                        "MLLM inference was interrupted by a transient engine "
                        "error; retry the request"
                    )
                )
                # Create error outputs (queue delivery deferred to caller).
                for request_id in error_ids:
                    output.outputs.append(
                        RequestOutput(
                            request_id=request_id,
                            output_text="",
                            finished=True,
                            error=public_error,
                            error_kind=error_kind,
                            # Preserve the established terminal reason for
                            # internal aborts; the non-None error is what
                            # prevents routes from serializing fake success.
                            finish_reason="error" if is_client_error else "length",
                        )
                    )
                output.finished_request_ids = error_ids
                for request in failed_requests:
                    self._record_terminal_performance(request, "failed")
                self._cleanup_finished(error_ids)
                return output

            output.has_work = True

            if responses:
                outputs, finished_ids = self._process_batch_responses(responses)
                output.outputs = outputs
                output.finished_request_ids = finished_ids

                self._cleanup_finished(finished_ids)
                if finished_ids:
                    mx.clear_cache()

        # Adaptive periodic cache clear: scale inversely with concurrency
        # to prevent Metal buffer pool growth during long generations
        active_seqs = len(self.running)
        min_interval = max(4, self._clear_cache_interval // 4)
        effective_interval = max(
            min_interval, self._clear_cache_interval // max(1, active_seqs // 8)
        )

        self._step_count += 1
        if self._step_count % effective_interval == 0:
            mx.clear_cache()

        # Clear finished tracking for next step
        self.finished_req_ids = set()

        return output

    def _distribute_outputs(self, output: MLLMSchedulerOutput) -> None:
        """Push step outputs and abort signals to async queues.

        MUST be called on the event loop thread (asyncio.Queue is not
        thread-safe).
        """
        for req_output in output.outputs:
            queue = self.output_queues.get(req_output.request_id)
            if queue is not None:
                try:
                    queue.put_nowait(req_output)
                    if req_output.finished:
                        queue.put_nowait(None)  # Signal end
                except asyncio.QueueFull:
                    if req_output.finished:
                        # A terminal result must never be dropped behind stale
                        # deltas in a bounded/custom queue. Discard buffered
                        # partial output and reserve the available slot for the
                        # terminal object. ``stream_outputs`` stops (or raises
                        # on ``error``) after reading it, so the optional None
                        # sentinel is not required in this fallback path.
                        while not queue.empty():
                            try:
                                queue.get_nowait()
                            except asyncio.QueueEmpty:  # pragma: no cover - race
                                break
                        queue.put_nowait(req_output)

        # Signal queues for requests aborted during this step
        while True:
            with self._request_state_lock():
                if not self._aborted_queue_ids:
                    break
                request_id = self._aborted_queue_ids.pop()
                error_kind = getattr(self, "_abort_error_kinds", {}).pop(
                    request_id, None
                )
            queue = self.output_queues.get(request_id)
            if queue is not None:
                if error_kind != "lifecycle":
                    try:
                        queue.put_nowait(None)
                    except asyncio.QueueFull:
                        pass
                    continue
                try:
                    queue.put_nowait(
                        RequestOutput(
                            request_id=request_id,
                            finished=True,
                            finish_reason="cancelled",
                            error="Inference aborted by a cancellation request",
                            error_kind="lifecycle",
                        )
                    )
                except asyncio.QueueFull:
                    while not queue.empty():
                        try:
                            queue.get_nowait()
                        except asyncio.QueueEmpty:  # pragma: no cover - race
                            break
                    queue.put_nowait(
                        RequestOutput(
                            request_id=request_id,
                            finished=True,
                            finish_reason="cancelled",
                            error="Inference aborted by a cancellation request",
                            error_kind="lifecycle",
                        )
                    )

    def _fail_all_inflight(self, exc: Exception) -> MLLMSchedulerOutput:
        """Fail and detach every request after an unexpected step exception.

        A model/processor exception can escape before ``_step_no_queue`` has
        produced an output.  Retrying that same batch is both unsafe (the
        generator may already be partially mutated) and leaves every HTTP
        waiter blocked.  Reset the poisoned batch and return terminal outputs
        for event-loop-thread delivery instead.
        """
        # ``running`` is keyed by request ID (see ``_schedule_waiting``), not
        # by the generator UID.  Include it explicitly because a partially
        # failed scheduling step may have moved a request there before it was
        # committed to every other bookkeeping map.
        request_ids = set(self.requests) | set(self.running)
        request_ids.update(request.request_id for request in self.waiting)
        # A step can fail between generator admission and the scheduler-map
        # commit. Include both sides of the UID translation so even that
        # partially transitioned request gets its terminal queue signal.
        request_ids.update(self.request_id_to_uid)
        request_ids.update(self.uid_to_request_id.values())
        # An abort can be accepted after the request has otherwise been
        # detached. Its queue still needs a terminal signal before the pending
        # ledger is cleared below.
        request_ids.update(self._pending_abort_ids)
        # Third-party exceptions can contain paths, prompt fragments, or model
        # internals. The detailed traceback is logged by the caller; clients
        # receive only this stable retryable (HTTP 503) message.
        err_text = (
            "MLLM inference was interrupted by a transient engine error; "
            "retry the request"
        )
        # Classify the underlying failure into a stable, client-safe CATEGORY
        # code (OOM vs generic transient) while we still hold the real ``exc``.
        # The code — never the raw text — is what crosses to the route and on
        # to the GUI, so a Metal allocation failure surfaces as a memory-
        # specific failure card instead of the generic "couldn't finish"
        # (#3564). The code rides on ``error_kind``; ``stream_outputs`` keys on
        # it to raise ``InferenceAbortedError`` (see the dispatch below).
        err_kind = classify_engine_abort(exc)
        get_step_uids = getattr(self.batch_generator, "failed_step_uids", None)
        step_uids = get_step_uids() if callable(get_step_uids) else None
        if not isinstance(step_uids, (frozenset, set)):
            step_uids = None

        # Prefill can fail before the first response transfers expanded-media
        # counts to MLLMRequest. The generator still owns those prepared rows.
        token_counts = {}
        for rid in request_ids:
            request = self.requests.get(rid) or self.running.get(rid)
            token_counts[rid] = (
                request.num_prompt_tokens if request is not None else 0,
                request.num_output_tokens if request is not None else 0,
            )
        for row in getattr(self.batch_generator, "unprocessed_requests", ()):
            row_request_id = self.uid_to_request_id.get(row.uid)
            if row_request_id is not None and row_request_id in token_counts:
                prompt = row.num_prompt_tokens
                if not prompt and row.input_ids is not None:
                    prompt = int(row.input_ids.size)
                token_counts[row_request_id] = (
                    prompt,
                    token_counts[row_request_id][1],
                )

        output = MLLMSchedulerOutput(
            finished_request_ids=request_ids,
            outputs=[
                RequestOutput(
                    request_id=request_id,
                    output_text="",
                    finished=True,
                    # RequestOutput/OpenAI schemas do not admit an "error"
                    # finish reason. ``stream_outputs`` raises ``error``
                    # before yielding this object, so clients cannot mistake
                    # this compatibility literal for a successful truncation.
                    finish_reason="length",
                    error=err_text,
                    prompt_tokens=token_counts[request_id][0],
                    completion_tokens=token_counts[request_id][1],
                    error_kind=(
                        err_kind
                        if step_uids is None
                        or self.request_id_to_uid.get(request_id) in step_uids
                        else ENGINE_ABORT_CODE_ENGINE_ABORTED
                    ),
                )
                for request_id in request_ids
            ],
        )

        for request_id in request_ids:
            request = self.requests.get(request_id) or self.running.get(request_id)
            if request is not None:
                # Account while the pre-terminal status still distinguishes
                # queued requests (zero model work) from requests that reached
                # prefill.  Marking every request aborted first would charge a
                # waiting request's entire tokenized prompt to the model.
                self._record_terminal_performance(request, "failed")
                request.status = RequestStatus.FINISHED_ABORTED
        if self.batch_generator is not None:
            try:
                self.batch_generator.close()
            except Exception:
                logger.debug("Failed to close poisoned MLLM batch", exc_info=True)
            self.batch_generator = None
        self.waiting.clear()
        self.running.clear()
        with self._request_state_lock():
            self.requests.clear()
        self.request_id_to_uid.clear()
        self.uid_to_request_id.clear()
        self._detokenizer_pool.clear()
        self._pending_abort_ids.clear()
        # Do not clear ``_aborted_queue_ids`` here. ``_distribute_outputs``
        # runs immediately after this helper and must still signal requests
        # that completed an abort just before the fatal step exception.
        self.finished_req_ids.update(request_ids)
        return output

    def step(self) -> MLLMSchedulerOutput:
        """
        Execute one scheduling step (includes queue distribution).

        Convenience wrapper that calls ``_step_no_queue`` followed by
        ``_distribute_outputs``.  Safe to call from the event loop
        thread (the original sync API).

        Returns:
            MLLMSchedulerOutput with results of this step
        """
        output = self._step_no_queue()
        self._distribute_outputs(output)
        return output

    def get_request(self, request_id: str) -> MLLMRequest | None:
        """Get a request by ID."""
        return self.requests.get(request_id)

    def remove_finished_request(self, request_id: str) -> MLLMRequest | None:
        """Remove a finished request from tracking."""
        with self._request_state_lock():
            return self.requests.pop(request_id, None)

    # ========== Async API (for streaming) ==========

    async def start(self) -> None:
        """Start the async scheduler processing loop."""
        if self._running:
            return

        self._running = True
        self._processing_task = asyncio.create_task(self._process_loop())
        logger.info(
            f"MLLM Scheduler started with max_num_seqs={self.config.max_num_seqs}"
        )

    async def stop(self) -> None:
        """Stop the scheduler."""
        self._running = False
        if self._processing_task:
            self._processing_task.cancel()
            try:
                await self._processing_task
            except asyncio.CancelledError:
                pass

        if self.batch_generator is not None:
            self.batch_generator.close()
            self.batch_generator = None

        # Shut down the step executor to avoid leaking worker threads.
        # Only shut down if we own it — caller-supplied executors stay alive.
        if self._step_executor is not None:
            if getattr(self, "_owns_step_executor", True):
                self._step_executor.shutdown(wait=False)
            self._step_executor = None

        logger.info("MLLM Scheduler stopped")

    async def _clear_prefix_cache_if_idle(self) -> None:
        """Release reusable KV state once per idle spell, weights stay loaded."""
        idle_for = time.monotonic() - self._last_request_activity
        if (
            self._idle_cache_clear_seconds <= 0
            or not self._idle_cache_clear_armed
            or idle_for < self._idle_cache_clear_seconds
            or self._step_executor is None
        ):
            return
        self._idle_cache_clear_armed = False

        def clear() -> bool:
            # A request can arrive between the idle check and this worker turn.
            if self.has_requests():
                return False
            self._clear_prefix_cache_on_worker(reset_stats=False)
            mx.clear_cache()
            return True

        future = self._step_executor.submit(clear)
        self._inflight_step_cf = future
        try:
            cleared = await asyncio.wrap_future(future)
        except Exception as exc:
            logger.warning("[idle_cache_clear] failed: %r", exc)
            return
        finally:
            if future.done():
                self._inflight_step_cf = None
        if cleared:
            logger.info(
                "[idle_cache_clear] released vision-lane KV cache after %.1fs "
                "idle; model weights remain resident",
                idle_for,
            )

    async def _process_loop(self) -> None:
        """Main async processing loop.

        Every step (prefill *and* generation) runs on the dedicated
        ``mllm-step`` worker. mlx-lm 0.31.3+ tags every ``mx.array`` with
        the calling thread's default stream, and ``BatchGenerator`` keeps
        KV state across calls — splitting prefill (worker) and decode
        (loop thread) means the next ``batch_generator.next()`` from the
        loop thread crashes with "There is no Stream(gpu, N) in current
        thread". Same bug class as #170 / PR #173 / #174 / #182.

        Queue distribution always happens on the event loop thread to
        avoid thread-safety issues with asyncio.Queue.

        Thread safety note: ``add_request()`` mutates ``self.requests``
        (dict) and ``self.waiting`` (deque) from the event loop thread
        while ``_step_no_queue()`` reads/pops them on the executor
        thread.  Under CPython, ``dict.__setitem__`` and
        ``deque.append``/``deque.popleft`` are atomic (protected by
        the GIL), so these concurrent accesses are safe.  Abort
        requests are fully deferred via ``_pending_abort_ids`` to
        avoid compound mutations across threads.
        """
        import concurrent.futures

        # Reuse the executor that loaded the model (so step calls hit the
        # same thread the model arrays are tagged with). Only fall back to
        # a fresh executor when no caller-supplied executor exists — that
        # path will hit Stream(gpu, N) on the first batch_generator.next()
        # under mlx-lm 0.31.3+, but it preserves the legacy behavior for
        # any sync test/CLI code path that constructs MLLMScheduler directly.
        if self._injected_step_executor is not None:
            self._step_executor = self._injected_step_executor
            self._owns_step_executor = False
        else:
            self._step_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="mllm-step"
            )
            self._owns_step_executor = True
        loop = asyncio.get_running_loop()
        # The currently in-flight step ``concurrent.futures.Future``
        # (None when the loop is between steps). Lets the ``finally``
        # block wait on THIS specific future with a bounded timeout
        # instead of issuing a blocking ``shutdown(wait=True)`` second
        # join that no asyncio cancel can unblock (codex r3 BLOCKING #1).
        self._inflight_step_cf = None

        try:
            while self._running:
                try:
                    if self.has_requests():
                        self._idle_cache_clear_armed = True
                        # MEMORY guideline (knowledge/gotchas.md):
                        # "asyncio Future cancel does NOT stop executor
                        # thread — use ``executor.submit`` +
                        # ``cf.cancelled()`` gate, not ``run_in_executor``".
                        #
                        # The prior shape was
                        # ``await loop.run_in_executor(self._step_executor,
                        # self._step_no_queue)``. On loop cancellation
                        # (``self._running`` flipped or task cancelled
                        # during shutdown) the asyncio-side Future flipped
                        # to CANCELLED immediately but the executor thread
                        # kept running ``_step_no_queue`` against
                        # ``BatchGenerator`` state that the shutdown path
                        # then races to tear down — exactly the
                        # "Aborting orphaned MLLM request" / mllm-step
                        # zombie shape Ana flagged in the C-04 recon
                        # (R3 in /tmp/dogfood-085/c04-recon.md).
                        #
                        # Mirror the proven pattern from
                        # ``engine_core.py:855``: hold the underlying
                        # ``concurrent.futures.Future`` directly, await it
                        # via ``asyncio.wrap_future``, and gate any
                        # post-cancel cleanup on ``cf.cancelled()`` so we
                        # only ever consume an ``output`` that actually
                        # came back from the executor thread.
                        # Codex r8 BLOCKING #1: ``submit()`` itself can
                        # raise synchronously if the executor was
                        # already shut down (e.g. shutdown raced ahead
                        # of this call). Guard the submit so
                        # ``_inflight_step_cf`` is never left dangling
                        # and the scheduler loop breaks cleanly instead
                        # of retrying against a dead executor.
                        try:
                            cf = self._step_executor.submit(self._step_no_queue)
                        except RuntimeError as _submit_exc:
                            logger.warning(
                                "MLLM scheduler executor rejected new work "
                                "(%s); breaking step loop for clean shutdown",
                                _submit_exc,
                            )
                            self._inflight_step_cf = None
                            break
                        # Stash so the ``finally`` block can wait on
                        # THIS specific in-flight cf with a bounded
                        # timeout instead of starting an
                        # uncancellable ``shutdown(wait=True)`` second
                        # join (codex r3 BLOCKING #1). The reference is
                        # cleared on the success path below; the cancel
                        # path preserves it for the outer
                        # ``finally``-block drain; the non-cancel
                        # ``Exception`` path is handled by the explicit
                        # ``except Exception`` arm a few lines down
                        # which clears it before re-raising (codex r6
                        # BLOCKING #2).
                        self._inflight_step_cf = cf
                        try:
                            output = await asyncio.wrap_future(cf, loop=loop)
                        except asyncio.CancelledError:
                            # The asyncio side is cancelled; the executor
                            # may already be running (or completed).
                            # ``asyncio.wrap_future`` will have called
                            # ``cf.cancel()`` — succeeds only if the work
                            # had not started yet. If the work DID start,
                            # let it run to completion silently so it
                            # doesn't race the shutdown teardown of
                            # ``BatchGenerator``/``self._step_executor``.
                            # We deliberately do NOT call
                            # ``cf.result()`` here because the outer
                            # ``finally`` block will wait on
                            # ``self._inflight_step_cf`` with a
                            # bounded timeout (codex r3 BLOCKING #1
                            # follow-up) and then ``shutdown(wait=False,
                            # cancel_futures=True)`` the executor. The
                            # drain done-callback below logs any
                            # executor-side exception under DEBUG.
                            if not cf.cancelled():

                                def _drain_step_result(_future: Any) -> None:
                                    # Surface any executor-side
                                    # exception at DEBUG so silent
                                    # errors during shutdown still
                                    # leave a trail without spamming
                                    # the log on normal cancel.
                                    #
                                    # Codex r5 BLOCKING #1: catch
                                    # ``Exception`` (not
                                    # ``BaseException``). Letting
                                    # ``KeyboardInterrupt`` /
                                    # ``SystemExit`` / ``GeneratorExit``
                                    # propagate is the correct
                                    # behaviour during shutdown — the
                                    # callback runs on the executor
                                    # thread, where those exception
                                    # types signal interpreter-level
                                    # teardown that nothing in this
                                    # path should be swallowing.
                                    try:
                                        _future.result()
                                    except Exception as _exc:
                                        logger.debug(
                                            "MLLM step exception during"
                                            " cancellation drain: %r",
                                            _exc,
                                        )

                                cf.add_done_callback(_drain_step_result)
                            raise
                        except Exception:
                            # Codex r6 BLOCKING #2: a non-cancel
                            # ``Exception`` raised by ``_step_no_queue``
                            # (executor-side) propagates through
                            # ``wrap_future``. Clear ``_inflight_step_cf``
                            # before re-raising so the outer
                            # ``except Exception`` arm at the loop level
                            # (which logs + retries) doesn't leave a
                            # done()-but-still-recorded reference for
                            # the eventual ``finally`` block to chase.
                            # The cf is already done() at this point,
                            # so the outer-finally drain would no-op
                            # against it, but clearing here keeps the
                            # contract clean: ``_inflight_step_cf`` is
                            # non-None only when there's actually
                            # outstanding executor work that the
                            # shutdown path might need to drain.
                            self._inflight_step_cf = None
                            raise

                        # Successful step → clear the inflight reference
                        # so the ``finally`` block sees an empty slot
                        # once the loop has exited the
                        # ``has_requests()`` branch on this iteration.
                        self._inflight_step_cf = None
                        # Idle time counts from the end of the last step.
                        self._last_request_activity = time.monotonic()

                        # Distribute outputs to queues ON the event loop thread
                        # (asyncio.Queue is not thread-safe).
                        if output is not None:
                            self._distribute_outputs(output)

                        # Yield to other tasks
                        await asyncio.sleep(0)
                    else:
                        # Idle: block until ``add_request`` signals new work
                        # rather than polling on a fixed sleep. This removes
                        # the up-to-10ms first-token latency a cold request
                        # used to pay while the loop slept out its poll tick.
                        # The ``wait_for`` timeout is a liveness floor only — a
                        # missed wake can never wedge the loop beyond it — and
                        # ``clear()`` re-arms the Event for the next idle spell.
                        await self._clear_prefix_cache_if_idle()
                        try:
                            await asyncio.wait_for(
                                self._new_request_event.wait(), timeout=0.05
                            )
                        except asyncio.TimeoutError:
                            pass
                        self._new_request_event.clear()

                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.exception(
                        "Error in MLLM process loop; failing in-flight requests"
                    )
                    self._distribute_outputs(self._fail_all_inflight(e))
                    await asyncio.sleep(0)
        finally:
            cancel_to_reraise: asyncio.CancelledError | None = None
            if self._step_executor is not None:
                if getattr(self, "_owns_step_executor", True):
                    # Codex r1 BLOCKING #3 + codex r2/r3 BLOCKING follow-ups:
                    # bound the teardown WITHOUT relying on
                    # ``shutdown(wait=True)`` (an uncancellable blocking
                    # join that no asyncio timeout can stop). Instead
                    # wait on THIS step's specific ``cf`` via
                    # ``asyncio.wrap_future`` with a bounded timeout,
                    # then drop the executor reference with
                    # ``shutdown(wait=False)`` regardless of outcome:
                    #
                    #   * Happy path — the in-flight step (if any)
                    #     completes within ``_drain_secs``. ``cf``
                    #     finishes, ``BatchGenerator``/``scheduler``
                    #     state was mutated by the step EXACTLY ONCE,
                    #     and the subsequent ``shutdown(wait=False)``
                    #     only has the (empty) submit queue left to
                    #     drain. The "Aborting orphaned MLLM request"
                    #     race C-04 §3.R3 flagged is closed.
                    #   * Wedged path — the in-flight step is stuck
                    #     (Metal driver hang, etc.). The
                    #     ``asyncio.wait_for`` times out after
                    #     ``_drain_secs``, we log a WARNING, and the
                    #     follow-on ``shutdown(wait=False,
                    #     cancel_futures=True)`` releases the executor
                    #     reference. The worker thread is left to its
                    #     wedged state (we can't unwedge it from
                    #     Python), but lifespan shutdown makes
                    #     progress — exactly the bounded-shutdown
                    #     guarantee codex r3 BLOCKING #1 demanded.
                    #   * No in-flight step — the wait_for is a no-op
                    #     against an already-resolved (or never-set)
                    #     future.
                    _drain_secs = 5.0
                    inflight = self._inflight_step_cf
                    self._inflight_step_cf = None
                    # Codex r5 BLOCKING #2: split exception handling so
                    # ``asyncio.CancelledError`` propagates after we
                    # release the executor reference. A second-cancel
                    # storm (caller invoked ``stop()`` mid-shutdown
                    # and the lifespan task got cancelled again) MUST
                    # surface back to the caller — swallowing it leaves
                    # ``stop()`` blocked on the unfinished
                    # ``_processing_task``. ``cancel_to_reraise`` is
                    # declared at the top of the ``finally`` block so
                    # the re-raise sits outside the
                    # ``_owns_step_executor`` branch.
                    if (
                        inflight is not None
                        and not inflight.done()
                        and not inflight.cancelled()
                    ):
                        # Codex r8 BLOCKING #2: ``asyncio.wait_for``
                        # cancels the awaitable on timeout, and
                        # cancelling an ``asyncio.wrap_future``
                        # propagates ``cancel()`` to the underlying
                        # ``concurrent.futures.Future``. For a
                        # step that's queued-but-not-started, that
                        # cancel succeeds and discards the work —
                        # violating the surrounding comment's
                        # contract ("the step either finishes once
                        # or is abandoned only when wedged"). The
                        # observed silent-data-loss shape would be:
                        # a final scheduled step is queued; lifespan
                        # shutdown fires; the timeout cancels the
                        # CF; the step never runs; an inflight
                        # generation completes with truncated
                        # output because its kv-fetch never
                        # happened. ``asyncio.shield`` prevents the
                        # timeout's cancellation from propagating
                        # to the inner ``wrap_future`` — the
                        # awaitable is cancelled at the wait_for
                        # boundary but the wrapped CF is left
                        # alone. The shutdown still proceeds in
                        # bounded time (drain returns or
                        # TimeoutError fires), and the executor
                        # is torn down with ``wait=False`` below
                        # so the worker thread is released
                        # regardless.
                        wrapped = asyncio.wrap_future(inflight, loop=loop)
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(wrapped),
                                timeout=_drain_secs,
                            )
                        except TimeoutError:
                            # Wedged step — operator-visible WARNING.
                            logger.warning(
                                "MLLM step exceeded %.1fs drain budget"
                                " during shutdown; abandoning the"
                                " worker thread and proceeding with"
                                " non-blocking executor teardown",
                                _drain_secs,
                            )
                        except asyncio.CancelledError as exc:
                            # Re-raise AFTER releasing the executor
                            # reference below (the executor cleanup is
                            # non-blocking, so we can do it on the
                            # exit path without losing the cancel
                            # signal to the caller).
                            cancel_to_reraise = exc
                        except Exception as exc:
                            # Executor-side raise — log only; this
                            # path is best-effort observability and
                            # must not mask the real shutdown trigger.
                            logger.debug("MLLM step in-flight drain ended with %r", exc)
                    try:
                        self._step_executor.shutdown(wait=False, cancel_futures=True)
                    except Exception:  # pragma: no cover — defensive
                        logger.debug(
                            "MLLM step executor shutdown raised", exc_info=True
                        )
                self._step_executor = None
            if cancel_to_reraise is not None:
                # Surface the cancellation to whatever is awaiting
                # ``_processing_task`` (typically
                # ``MLLMScheduler.stop`` -> outer FastAPI lifespan).
                # We've already cleaned up the executor reference, so
                # the re-raise leaves no resource leak.
                raise cancel_to_reraise

    async def add_request_async(
        self,
        prompt: str | list[int],
        images: list[str] | None = None,
        videos: list[str] | None = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
        video_fps: float | None = None,
        video_max_frames: int | None = None,
        on_request_committed: Callable[[], None] | None = None,
        **kwargs,
    ) -> str:
        """
        Add a multimodal request (async version with output queue).

        Args:
            prompt: Text prompt
            images: List of image inputs
            videos: List of video inputs
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            stop: Text-based stop sequences
            video_fps: FPS for video frame extraction
            video_max_frames: Max frames to extract from video
            **kwargs: Additional parameters

        Returns:
            Request ID for tracking
        """
        request_id = self.add_request(
            prompt=prompt,
            images=images,
            videos=videos,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            video_fps=video_fps,
            video_max_frames=video_max_frames,
            **kwargs,
        )

        # Create output queue for streaming
        self.output_queues[request_id] = asyncio.Queue()
        if on_request_committed is not None:
            on_request_committed()

        return request_id

    async def stream_outputs(
        self,
        request_id: str,
    ) -> AsyncIterator[RequestOutput]:
        """
        Stream outputs for a request.

        Args:
            request_id: The request ID to stream

        Yields:
            RequestOutput objects as tokens are generated
        """
        output_queue = self.output_queues.get(request_id)
        if output_queue is None:
            return

        finished_normally = False
        try:
            while True:
                output = await output_queue.get()
                if output is None:
                    finished_normally = True
                    break
                if output.error:
                    # Surface scheduler-side client errors (image/video
                    # fetch failures, etc.) as exceptions so the route
                    # layer can map to a meaningful HTTP status (#457).
                    # Mark finished BEFORE raising so the finally block
                    # doesn't double-abort what's already cleaned up.
                    finished_normally = True
                    if isinstance(
                        output.error,
                        (MemoryContextExceededError, MetalMemoryBackpressureError),
                    ):
                        raise output.error
                    if output.error_kind == "repetition":
                        logger.warning(
                            "MLLM repetition-guard stop for %s; returning "
                            "partial output with finish_reason=length",
                            request_id,
                        )
                        output.finish_reason = "length"
                        output.error = None
                    elif (
                        output.error_kind == "lifecycle"
                        or output.error_kind in ENGINE_ABORT_CODES
                    ):
                        # "lifecycle" (cancellation) and the classified abort
                        # codes ("insufficient_memory" / "engine_aborted",
                        # #3564) all surface as InferenceAbortedError so the
                        # route can render a structured, faithful 503.
                        from .request import InferenceAbortedError

                        raise InferenceAbortedError(
                            output.error,
                            error_kind=output.error_kind,
                            prompt_tokens=output.prompt_tokens,
                            completion_tokens=output.completion_tokens,
                        )
                    elif output.error_kind == "invalid_request":
                        raise ClientRequestError(output.error)
                    else:
                        raise ValueError(output.error)
                # Mark terminal output before yielding it. A consumer of an
                # async generator may stop immediately after receiving the
                # final item, so code after ``yield`` is not guaranteed to
                # run. Marking it here prevents a successful request from
                # being misclassified and aborted as an orphan.
                if output.finished:
                    finished_normally = True
                yield output
                if output.finished:
                    break
        finally:
            if not finished_normally:
                logger.info(f"Aborting orphaned MLLM request {request_id}")
                self.abort_request(request_id)
            # Cleanup queue
            if request_id in self.output_queues:
                del self.output_queues[request_id]

    async def generate(
        self,
        prompt: str,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        **kwargs,
    ) -> RequestOutput:
        """
        Generate complete output for a request (non-streaming).

        Args:
            prompt: Text prompt
            images: Image inputs
            videos: Video inputs
            **kwargs: Generation parameters

        Returns:
            Final RequestOutput
        """
        request_id = await self.add_request_async(
            prompt=prompt,
            images=images,
            videos=videos,
            **kwargs,
        )

        # Collect all outputs
        final_output = None
        async for output in self.stream_outputs(request_id):
            final_output = output
            if output.finished:
                break

        if final_output is None:
            # Create empty output on error. finish_reason="length" keeps
            # the response OpenAI-spec-compliant; see scheduler.py rationale.
            final_output = RequestOutput(
                request_id=request_id,
                output_text="",
                finished=True,
                finish_reason="length",
            )

        # Cleanup
        with self._request_state_lock():
            self.requests.pop(request_id, None)

        return final_output

    # ========== Stats and utilities ==========

    def get_stats(self) -> dict[str, Any]:
        """Get scheduler statistics."""
        stats: dict[str, Any] = {
            # Abort ownership ends after the event-loop queue receives its
            # terminal object, not when the worker removes scheduler state.
            "num_waiting": len(self.waiting) + len(self._aborted_queue_ids),
            "num_running": len(self.running),
            "num_finished": len(self.finished_req_ids),
            "num_requests_processed": self.num_requests_processed,
            "max_num_waiting_observed": getattr(self, "_max_num_waiting_observed", 0),
            "max_num_running_observed": getattr(self, "_max_num_running_observed", 0),
            "observed_running_with_waiter": getattr(
                self, "_observed_running_with_waiter", False
            ),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            # M-01: cancellation observability — mirror of the text
            # scheduler stats so the same /metrics renderer surfaces a
            # flat-line zero on MLLM-active engines that never see an
            # abort. See ``Scheduler.get_stats`` for the full rationale.
            "num_requests_cancelled": self.num_requests_cancelled,
            "num_requests_cancelled_via_disconnect": (
                self.num_requests_cancelled_via_disconnect
            ),
            # A few lifecycle/error tests construct a scheduler with
            # ``__new__`` to exercise cleanup without loading a model. Keep
            # stats readable for that defensive partial-construction shape.
            "num_repetition_loop_stops": getattr(self, "num_repetition_loop_stops", 0),
            "num_repetition_loop_breaks": getattr(
                self, "num_repetition_loop_breaks", 0
            ),
            "model_performance": self.performance.snapshot().__dict__,
        }

        if self.batch_generator is not None:
            batch_stats = self.batch_generator.stats()
            stats["batch_generator"] = batch_stats.to_dict()
            # Add vision embedding cache stats from batch generator
            stats["vision_embedding_cache"] = (
                self.batch_generator.get_vision_cache_stats()
            )
            prefix_stats = self.batch_generator.get_prefix_cache_stats()
            if prefix_stats is not None:
                stats["prefix_cache"] = prefix_stats
            stats["media_prefix_cache"] = self.batch_generator.get_media_prefix_stats()

        if self.vision_cache:
            stats["vision_cache"] = self.vision_cache.get_stats()

        # Include Metal memory stats
        try:
            if mx.metal.is_available():
                stats["metal_active_memory_gb"] = round(mx.get_active_memory() / 1e9, 2)
                stats["metal_peak_memory_gb"] = round(cumulative_peak_bytes() / 1e9, 2)
                stats["metal_cache_memory_gb"] = round(mx.get_cache_memory() / 1e9, 2)
        except Exception:
            pass

        return stats

    def get_cache_stats(self) -> dict[str, Any] | None:
        """Return reusable language-prefix cache statistics."""
        if self.batch_generator is None:
            return None
        return self.batch_generator.get_prefix_cache_stats()

    def _clear_prefix_cache_on_worker(self, *, reset_stats: bool = True) -> bool:
        """Clear reusable language-prefix state on the MLX owner thread."""
        if self.has_requests():
            raise RuntimeError("cannot clear prefix cache while requests are active")
        if self.batch_generator is None:
            return False
        return self.batch_generator.clear_prefix_cache(reset_stats=reset_stats)

    def clear_prefix_cache(self, *, reset_stats: bool = True) -> bool:
        """Clear reusable language-prefix state in inference order.

        Prefix lookup/store runs on the single ``mllm-step`` executor. Queueing
        the administrative clear on that same executor prevents an in-flight
        prefill from restoring an entry after the endpoint reports success.
        Direct construction paths without an executor remain synchronous.
        """
        executor = self._step_executor or self._injected_step_executor
        if executor is None:
            return self._clear_prefix_cache_on_worker(reset_stats=reset_stats)
        future = executor.submit(
            self._clear_prefix_cache_on_worker, reset_stats=reset_stats
        )
        return bool(future.result())

    def save_prefix_cache_to_disk(self, cache_dir: str, should_abort=None) -> bool:
        """Serialize lifespan snapshots in inference order on the MLX owner thread."""
        if self.batch_generator is None:
            logger.info("[cache_persist] vision lane: no batch generator")
            return False
        save = self.batch_generator.save_exact_prefix_cache_to_disk
        executor = self._step_executor or self._injected_step_executor
        if executor is None:
            return save(cache_dir, should_abort)
        return bool(executor.submit(save, cache_dir, should_abort).result())

    def load_prefix_cache_from_disk(self, cache_dir: str) -> int:
        """Restore lifespan snapshots before subsequent inference steps.

        The batch generator is normally built lazily by the first scheduled
        request, which is after the startup restore runs; build it here on
        the owner thread so the restored entries have somewhere to live.
        """

        def load() -> int:
            self._ensure_batch_generator()
            assert self.batch_generator is not None
            return int(
                self.batch_generator.load_exact_prefix_cache_from_disk(cache_dir)
            )

        executor = self._step_executor or self._injected_step_executor
        if executor is None:
            return load()
        return int(executor.submit(load).result())

    def reset(self) -> None:
        """Reset the scheduler state."""
        # ``abort_request`` may only enqueue work when the step loop owns the
        # scheduler. Account every visible lifetime before any queue/map is
        # cleared; request-owned idempotency prevents a synchronous abort from
        # double-counting the same object.
        reset_requests = dict(self.requests)
        reset_requests.update(self.running)
        reset_requests.update({request.request_id: request for request in self.waiting})
        for request in reset_requests.values():
            self._record_terminal_performance(request, "cancelled")

        # Abort all requests
        for request_id in list(self.requests.keys()):
            self.abort_request(request_id)

        self.waiting.clear()
        self.running.clear()
        with self._request_state_lock():
            self.requests.clear()
            self._pending_abort_ids.clear()
            self._aborted_queue_ids.clear()
            self._abort_error_kinds.clear()
            self._cancelled_request_ids.clear()
            self._disconnect_abort_ids.clear()
        self.finished_req_ids.clear()
        self.request_id_to_uid.clear()
        self.uid_to_request_id.clear()
        self._detokenizer_pool.clear()
        # M-01 codex r2/r8: drop the cancellation lifetime ledgers
        # alongside the in-flight state. The Prometheus counters
        # themselves are NOT zeroed (lifetime-cumulative contract).
        # Codex r8 BLOCKING #1 ordering: clear AFTER the abort loop
        # so a concurrent ``record_disconnect_abort`` for an
        # in-flight request can't interleave inconsistently, AND
        # under the lock so the clear is atomic against any
        # concurrent abort-path mutation.
        if self.batch_generator is not None:
            self.batch_generator.close()
            self.batch_generator = None

        if self.vision_cache:
            self.vision_cache.clear()
