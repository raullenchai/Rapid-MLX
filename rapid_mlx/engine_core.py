# SPDX-License-Identifier: Apache-2.0
"""
Engine Core for rapid-mlx continuous batching.

This module provides the EngineCore class that coordinates:
- Model loading and management
- Request scheduling via Scheduler
- Async request processing
- Output streaming

The design follows vLLM's engine architecture adapted for MLX.
"""

import asyncio
import concurrent.futures
import copy
import logging
import math
import os
import sys
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from typing import Any, overload

import mlx.core as mx

from ._env import env_truthy
from .engine_startup_errors import startup_failure_boundary
from .errors import PagedCacheUnsupportedLayoutError
from .kv_cache_dtype import KVCacheQuantizationUnsupportedError
from .lattice.memory import memory_policy
from .lattice.scheduling import scheduling_value
from .middleware.activity import activity_tracker
from .middleware.priority import request_priority
from .model_registry import get_registry
from .output_collector import RequestOutputCollector, RequestStreamState
from .request import (
    InferenceAbortedError,
    Request,
    RequestOutput,
    SamplingParams,
    classify_engine_abort,
    inference_aborted_error_payload,
)
from .runtime.perf_workgroup import step_workgroup
from .scheduler import Scheduler, SchedulerConfig

logger = logging.getLogger(__name__)


def _init_mlx_step_thread() -> None:
    """Create the MLX worker thread's generation stream + default stream.

    Runs once when the executor spawns its single worker. Steps:

    1. Create a new stream on this thread. mlx-lm / mlx-vlm both hold a
       module-level ``generation_stream`` that was created on the import
       thread (the asyncio loop / main thread); operations queued onto
       that stream cannot be ``mx.eval``-ed from this worker thread —
       you get ``RuntimeError: There is no Stream(gpu, N) in current
       thread.`` (#170, follow-on to #161 / #167).
    2. Reassign the module-level ``generation_stream`` in BOTH
       ``mlx_lm.generate`` and ``mlx_vlm.generate`` (Gemma 4 etc. lives
       in the latter, and their ``with mx.stream(generation_stream)``
       blocks otherwise capture the import-thread stream).
    3. ``mx.set_default_stream(stream)`` — anything that allocates an
       ``mx.array`` without an explicit stream context (e.g.
       ``BatchRotatingKVCache.__init__`` doing ``mx.array(left_padding)``
       inside ``BatchGenerator._next()``'s prompt cache merge) also
       lands on a thread-local stream we can eval. ``set_default_stream``
       is process-wide, but the main thread no longer issues MLX work
       after warmup is routed here too (PR #173).
    """
    # mlx-lm 0.31.3+: generation_stream is `mx.new_thread_local_stream` bound
    # to the THREAD that created it. BatchGenerator captures
    # `self._stream = stream or generation_stream` at __init__, and any
    # captured ThreadLocalStream from the import thread fails to eval from
    # this worker (#170: "There is no Stream(gpu, 1) in current thread.").
    #
    # Adopt the worker thread's auto-default stream rather than creating a
    # NEW stream. MLX lazily creates a default stream per-thread on first
    # access — using that stream guarantees ad-hoc `mx.array(...)` calls
    # (which use the default stream when no `with mx.stream(...)` context
    # is active) and our `with mx.stream(stream)` overrides converge on the
    # same stream. Creating a new ThreadLocalStream and reassigning it can
    # leave the worker's TRUE default at a different index, so any path that
    # falls back to the default mid-flight ends up tagging arrays with one
    # stream while BatchGenerator evals against the other.
    stream = mx.default_stream(mx.default_device())

    for mod_name in ("mlx_lm.generate", "mlx_vlm.generate"):
        gen_mod = sys.modules.get(mod_name)
        if gen_mod is not None:
            gen_mod.generation_stream = stream

    logger.info(
        "MLX step thread initialized: stream=%s (worker default = generation_stream)",
        stream,
    )


@overload
def _env_float(name: str, default: float) -> float: ...


@overload
def _env_float(name: str, default: None) -> float | None: ...


def _env_float(name: str, default: float | None) -> float | None:
    """Parse a float env var, falling back to ``default`` on any garbage.

    Used by the admission-wave knobs, which are read inside the engine
    step loop's ``try`` — a raised ``ValueError`` there would be treated
    as a step failure and abort every in-flight request, turning a
    typo'd tuning var into an outage (codex review on the #115
    retirement PR).
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("ignoring non-numeric %s=%r (using %s)", name, raw, default)
        return default
    # inf/nan parse fine but would make asyncio.sleep(tick) never return,
    # hanging every fresh-wave first step (codex r2 NIT).
    if not math.isfinite(value):
        logger.warning("ignoring non-finite %s=%r (using %s)", name, raw, default)
        return default
    return value


def _resolve_hybrid_throttle(is_hybrid: bool) -> bool:
    """Whether to space hybrid-model admissions 200ms apart (#115).

    The throttle papered over ArraysCache corruption during simultaneous
    batch formation on the mlx-lm of April 2026. mlx-lm >= 0.30.6 ships
    native ArraysCache batch operations (our MambaCache patch is a no-op
    — see ``utils/mamba_cache.ensure_mamba_support``), and the corruption
    no longer reproduces (2026-08-12: 32/32 simultaneous-formation rounds
    clean on Qwen3.6-35B-A3B). Meanwhile the forced staggering admits
    concurrent requests at different scheduler steps, whose ragged
    per-row offsets keep mlx-lm's batched attention on the array-mask
    slow path for the batch's whole lifetime: −29% aggregate decode at
    B=8 (190 → 267.7 tok/s with the throttle off, #1861 investigation).

    Default OFF. ``RAPID_HYBRID_THROTTLE=1`` re-enables the old spacing
    as an emergency escape hatch for unsupported mlx-lm builds.
    """
    return is_hybrid and env_truthy("RAPID_HYBRID_THROTTLE")


@dataclass
class EngineConfig:
    """Configuration for the engine."""

    model_name: str = ""
    scheduler_config: SchedulerConfig | None = None
    # Housekeeping cadence when the scheduler is empty. The loop wakes
    # immediately on a new ``add_request`` via an asyncio Event; this
    # interval only bounds idle wake-ups for periodic checks. Bumped from
    # 1 ms (kHz polling) to 5 s (0.2 Hz) — see issue #265.
    step_interval: float = 5.0
    stream_interval: int = 1  # Tokens to batch before streaming (1=every token)
    gpu_memory_utilization: float = 0.90  # Fraction of device memory for allocation
    tool_logits_processor_factory: Any | None = None  # Factory for tool logits bias
    # NOTE: DFlash speculative decoding (issue #264) bypasses the
    # BatchedEngine entirely via a dedicated server module
    # (``rapid_mlx.speculative.dflash.server``). No engine-side fields
    # are needed today. If a future phase-2 brings DFlash inside
    # BatchedEngine for B>1 support, add the config fields back here
    # and wire them through ``EngineCore.__init__``.

    # ---- SOP §10 routing-override escape hatches ----
    # CLI surfaces these as --force-hybrid / --no-hybrid / etc. Applied
    # to ``self.model_config`` right after ``enrich_model_config()`` so
    # downstream Scheduler reads see the user's override. None (default)
    # means "respect auto-detection".
    force_hybrid: bool = False
    no_hybrid: bool = False
    force_spec_decode: bool = False
    no_spec_decode: bool = False
    # Registry identity used only for operator-facing profile diagnostics.
    # Keep this appended after every established field so positional callers
    # retain their historical constructor semantics.
    profile_name: str | None = None
    # Primary text engine only (#6098): if the retained prefix cache cannot
    # be set up, retry once without it instead of refusing to serve.
    prefix_cache_fallback: bool = False


def _resolve_model_identity(engine_config: Any, configured: str | None) -> str | None:
    """Which checkpoint this engine is serving, for the MTP controller key.

    The engine's own loaded checkpoint wins over ``configured``: a
    ``SchedulerConfig`` may be shared across engines, so a previously
    written name is stale rather than authoritative. ``configured`` is
    only a fallback for engines that carry no model identity at all.

    Idempotent — calling it again with the same engine yields the same
    answer, which is what makes reuse of a config object safe.
    """
    return (
        getattr(engine_config, "model_name", None)
        or getattr(engine_config, "model_path", None)
        or configured
        or None
    )


class EngineCore:
    """
    Core engine for rapid-mlx inference with continuous batching.

    This engine runs the generation loop and manages request lifecycle.
    It provides both sync and async interfaces for request handling.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: EngineConfig | None = None,
        engine_id: str | None = None,
        force_model_ownership: bool = True,
    ):
        """
        Initialize the engine.

        Args:
            model: The MLX model
            tokenizer: The tokenizer
            config: Engine configuration
            engine_id: Optional unique ID for this engine (auto-generated if None)
            force_model_ownership: If True (default), forcibly take model ownership
                                   from any existing engine. If False, raises
                                   ModelOwnershipError if model is in use.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or EngineConfig()
        self._engine_id = engine_id or str(uuid.uuid4())
        self._owns_model = False
        self._closed = False

        # Acquire model ownership
        registry = get_registry()
        registry.acquire(
            model=model,
            engine=self,
            engine_id=self._engine_id,
            force=force_model_ownership,
        )
        self._owns_model = True

        # Create scheduler
        scheduler_config = self.config.scheduler_config or SchedulerConfig()
        # The engine knows which checkpoint it loaded; the scheduler did
        # not, and its MTP depth-controller registry is process-global and
        # outlives a model swap. Without a name the registry key falls
        # back to the model's shape, so two same-shaped checkpoints share
        # one controller and one model's learned costs steer the other's
        # depth selection.
        #
        # Written to a COPY. A ``SchedulerConfig`` instance can be shared
        # across engines, and writing an inferred name back into it would
        # make that inference indistinguishable from an operator's
        # explicit setting on the next engine: a second, unnamed engine
        # would read the first engine's checkpoint name and be keyed as
        # the first model, inheriting its controller — the exact failure
        # this identity exists to prevent. Copying keeps the caller's
        # object pristine, so every engine resolves from the same starting
        # point.
        scheduler_config = copy.copy(scheduler_config)
        scheduler_config.model_name = _resolve_model_identity(
            self.config, scheduler_config.model_name
        )
        # D-METAL-CAP: propagate the engine-level ``gpu_memory_utilization``
        # to the scheduler so its admission gate can enforce the same cap
        # that ``mx.set_memory_limit`` only treats as a hint. Skip when the
        # caller already wired it explicitly to a non-zero value so unit
        # tests that craft a SchedulerConfig in isolation retain their
        # explicit setting.
        #
        # Codex round 3 NIT #3: narrow the exception filter to
        # ``AttributeError``/``TypeError`` — a bare ``except Exception``
        # would silently swallow ANY failure here (including a
        # ``RuntimeError`` from a frozen-dataclass subclass) and the
        # operator would be left with a disabled admission gate despite
        # the CLI flag being set. Logging at WARN gives an actionable
        # signal; the engine still starts so a malformed scheduler-
        # config layer can't take down the server.
        try:
            if (
                getattr(scheduler_config, "gpu_memory_utilization", 0.0) <= 0.0
                and getattr(self.config, "gpu_memory_utilization", 0.0) > 0.0
            ):
                scheduler_config.gpu_memory_utilization = (
                    self.config.gpu_memory_utilization
                )
        except (AttributeError, TypeError) as e:
            logger.warning(
                "[D-METAL-CAP] could not propagate gpu_memory_utilization "
                "into scheduler_config (%s); admission cap will stay "
                "disabled even though CLI flag is set",
                e,
            )

        def build_scheduler(config: SchedulerConfig) -> Scheduler:
            return Scheduler(
                model=model,
                tokenizer=tokenizer,
                config=config,
                tool_logits_processor_factory=self.config.tool_logits_processor_factory,
            )

        # Closed token for an optional startup step that was skipped.
        self.startup_fallback: str | None = None
        try:
            with startup_failure_boundary("cache_setup"):
                self.scheduler = build_scheduler(scheduler_config)
        except Exception as exc:
            # The retained prefix cache is an optimization (#6098): retry
            # once on the model's default cache. Explicit cache requests
            # that cannot be honored keep failing closed (#78, #2955).
            fallback = None
            # Invalid settings (ValueError/TypeError) are operator errors, not
            # an unavailable cache, and are never retried.
            if (
                self.config.prefix_cache_fallback
                and getattr(scheduler_config, "enable_prefix_cache", False)
                and not isinstance(
                    exc,
                    (
                        PagedCacheUnsupportedLayoutError,
                        KVCacheQuantizationUnsupportedError,
                        ValueError,
                        TypeError,
                    ),
                )
            ):
                try:
                    fallback = build_scheduler(
                        replace(scheduler_config, enable_prefix_cache=False)
                    )
                except Exception:
                    pass
            if fallback is None:
                raise
            self.scheduler = fallback
            self.startup_fallback = "cache_setup"
            logger.warning(
                "Cache setup failed (%s: %s); serving with the model's default "
                "cache, so prompts are not reused across requests.",
                type(exc).__name__,
                exc,
            )

        # Output collectors for low-latency streaming (vLLM pattern)
        self._output_collectors: dict[str, RequestOutputCollector] = {}
        self._stream_states: dict[str, RequestStreamState] = {}
        self._finished_events: dict[str, asyncio.Event] = {}
        # Per-request accumulator for stream_interval > 1: each step's
        # new_text/new_token_ids delta is merged here regardless of
        # should_send(); the buffer is flushed in one shot when should_send()
        # triggers, so no token deltas are dropped between sends.
        self._stream_buffers: dict[str, RequestOutput] = {}

        # Engine state
        self._running = False
        self._task: asyncio.Task | None = None
        self._start_time: float | None = None
        self._steps_executed = 0

        # Idle-wakeup signal: ``add_request`` sets this so the engine loop
        # can wait on it instead of polling at kHz when the scheduler is
        # empty. Lazy-created in ``_engine_loop`` because asyncio.Event
        # binds to the running loop. See issue #265.
        self._idle_event: asyncio.Event | None = None

        # Optional housekeeping clear for long-lived servers. This releases
        # reusable KV state after an idle period while keeping model weights
        # and the server process resident. An explicit config value wins over
        # the environment so ``0`` can disable a service-level default.
        configured_idle_clear = getattr(
            self.scheduler.config, "idle_cache_clear_seconds", None
        )
        if configured_idle_clear is None:
            configured_idle_clear = _env_float(
                "RAPID_MLX_IDLE_CACHE_CLEAR_SECONDS", 0.0
            )
        self._idle_cache_clear_seconds = max(0.0, float(configured_idle_clear))
        self._idle_cache_clear_armed = True
        self._last_request_activity = time.monotonic()
        self._idle_cache_clear_count = 0
        self._last_idle_cache_clear_at: float | None = None
        self._idle_cache_clear_error_logged = False

        # Admission-wave coalescing (#1861 conc investigation): counts
        # ``add_request`` submissions so ``_await_admission_wave`` can
        # detect a burst still landing. Event-loop thread only.
        self._admission_seq = 0

        # Single MLX worker thread that owns the per-thread generation_stream
        # (created on demand in start(); see _init_mlx_step_thread). All MLX
        # array operations that touch cached KV state must go through this
        # executor — the asyncio loop thread does not own a stream and will
        # raise "There is no Stream(gpu, N) in current thread."
        self._mlx_executor: concurrent.futures.ThreadPoolExecutor | None = None
        # True when we created the executor in ``start()`` and own its
        # lifecycle; False when the caller supplied an existing executor
        # (e.g. tests that load the model on the worker thread first to
        # avoid the cross-thread Stream(gpu, N) error). Caller-owned
        # executors are NOT shut down by ``stop()``.
        self._owns_executor: bool = False

        # Per-model capability profile. Runtime probe acts as the safety
        # net for unknown hybrid arches; regex-based defaults from
        # ``detect_model_config`` flow in via the engine config when the
        # model name is known.
        from .model_auto_config import (
            detect_model_config,
            enrich_model_config,
            format_profile_summary,
            format_profile_table,
            suffix_decoding_hint,
        )

        model_path = (
            getattr(self.config, "model_name", None)
            or getattr(self.config, "model_path", None)
            or getattr(model, "name_or_path", None)
        )
        # Guard against MagicMock / non-string sentinels coming from test
        # stubs and partially-loaded models.
        if not isinstance(model_path, str) or not model_path:
            model_path = None
        base_cfg = detect_model_config(model_path) if model_path else None
        self.model_config = enrich_model_config(base_cfg, model)

        # SOP §10: apply CLI routing-override escape hatches *after*
        # auto-detection/enrichment but *before* the scheduler reads
        # capability gates. Mutex pairs (force_X / no_X) are validated
        # at the CLI layer and re-validated here as a second line of
        # defense for programmatic callers. ModelConfig (now the frozen
        # unified ``ModelProfile``) rebinds via ``dataclasses.replace``
        # rather than in-place mutation; we only touch fields whose
        # override flag was explicitly set.
        if self.config.force_hybrid and self.config.no_hybrid:
            raise ValueError("force_hybrid and no_hybrid are mutually exclusive")
        if self.config.force_spec_decode and self.config.no_spec_decode:
            raise ValueError(
                "force_spec_decode and no_spec_decode are mutually exclusive"
            )
        if self.config.no_hybrid:
            self.model_config = replace(self.model_config, is_hybrid=False)
            logger.info("Routing override: is_hybrid forced False via --no-hybrid")
        elif self.config.force_hybrid:
            self.model_config = replace(self.model_config, is_hybrid=True)
            logger.info("Routing override: is_hybrid forced True via --force-hybrid")
        if self.config.no_spec_decode:
            self.model_config = replace(self.model_config, supports_spec_decode=False)
            logger.info(
                "Routing override: supports_spec_decode forced False via --no-spec-decode"
            )
        elif self.config.force_spec_decode:
            self.model_config = replace(self.model_config, supports_spec_decode=True)
            logger.info(
                "Routing override: supports_spec_decode forced True via --force-spec-decode"
            )

        # Plumb profile into Scheduler so spec-decode installs can consult
        # capability gates (e.g. ``supports_spec_decode``).
        self.scheduler.model_config = self.model_config
        self._hybrid_throttle = _resolve_hybrid_throttle(self.model_config.is_hybrid)
        self._hybrid_lock: asyncio.Lock | None = None  # lazy-init in event loop
        self._last_request_time = 0.0

        # Level 1 — always emit a one-line profile summary on engine init.
        # Level 2 — verbose ASCII capability table when explicitly requested
        # via env var ``RAPID_MLX_PROFILE_VERBOSE=1`` (or set on EngineConfig).
        display_path = self.config.profile_name or model_path or "(unknown)"
        display_model_config = self.model_config
        if self.config.profile_name and self.config.profile_name != model_path:
            # Alias-only facts (for example an external MTP sidecar) are lost
            # after the loader resolves an alias to its snapshot path. Restore
            # those facts for diagnostics only; scheduler policy continues to
            # use ``self.model_config`` derived from the loaded checkpoint.
            alias_cfg = detect_model_config(self.config.profile_name)
            if alias_cfg is not None:
                display_model_config = replace(
                    alias_cfg,
                    is_hybrid=self.model_config.is_hybrid,
                    supports_spec_decode=self.model_config.supports_spec_decode,
                )
        runtime_spec_decode = getattr(scheduler_config, "spec_decode", "none")
        # spec_decode == "none" is not proof of plain decode: the
        # SuffixDecoding lane leaves it "none" while decoding speculatively
        # (adversarial review round 2 on #3266). DDTree/DFlash run dedicated
        # single-user servers that never construct EngineCore, so Suffix is
        # the only such lane reachable here. Keyed on supports_spec_decode
        # too because that is the install gate (scheduler refuses to install
        # suffix for profiles with it False — including the --no-spec-decode
        # forced False above): claiming an active lane that nothing installs
        # would be its own registry-vs-reality lie (round 3 on #3266).
        suffix_active = bool(
            getattr(scheduler_config, "enable_suffix_decoding", False)
        ) and bool(self.model_config.supports_spec_decode)
        lane_active = (
            runtime_spec_decode
            if runtime_spec_decode != "none"
            else ("suffix" if suffix_active else None)
        )
        logger.info(
            format_profile_summary(
                display_path,
                display_model_config,
                runtime_spec_decode=lane_active,
            )
        )
        if env_truthy("RAPID_MLX_PROFILE_VERBOSE") or getattr(
            self.config, "verbose_profile", False
        ):
            # Reconcile the table with the runtime (adversarial review
            # rounds 1-2 on #3266): "off" is only claimed for the explicit
            # --no-spec-decode override with no other lane active;
            # otherwise an active method/lane name, or None to keep the
            # registry view.
            if (
                self.config.no_spec_decode
                and runtime_spec_decode == "none"
                and not suffix_active
            ):
                # Keyed on "no lane actually active" too: no_spec_decode
                # coexisting with an active scheduler lane is only
                # constructible programmatically (the CLI exits 2), and
                # the active lane is the truth then (round 2, #3266).
                table_runtime_spec = "off"
            elif lane_active is not None:
                table_runtime_spec = lane_active
            else:
                table_runtime_spec = None
            for line in format_profile_table(
                display_path,
                display_model_config,
                runtime_spec_decode=table_runtime_spec,
            ).splitlines():
                logger.info(line)

        # SuffixDecoding eligibility hint — silent for unknown/neutral tiers
        # so this only fires when the bench has data worth surfacing.
        hint = suffix_decoding_hint(self.model_config)
        if hint:
            logger.info(hint)

        logger.debug(f"Engine {self._engine_id} initialized")

    async def start(
        self, executor: concurrent.futures.ThreadPoolExecutor | None = None
    ) -> None:
        """Start the engine loop.

        Args:
            executor: Optional pre-existing single-thread executor (whose
                worker is the mlx-step thread that already loaded the model).
                Reusing the same worker keeps every MLX op — model weights,
                forward passes, cache state — bound to one thread, which is
                the only configuration that survives mlx-lm 0.31.3+
                ThreadLocalStream tagging (#170). When None, a fresh
                executor is created.
        """
        if self._running:
            return

        if executor is not None:
            self._mlx_executor = executor
            self._owns_executor = False
        else:
            self._mlx_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="mlx-step",
                initializer=_init_mlx_step_thread,
            )
            self._owns_executor = True
        self._running = True
        self._start_time = time.time()
        self._task = asyncio.create_task(self._engine_loop())
        logger.info("Engine started")

    def _clear_prefix_cache_on_worker(self, *, reset_stats: bool = False) -> bool:
        """Clear reusable KV state and flush MLX's allocator cache."""
        cleared = self.scheduler.clear_prefix_cache(reset_stats=reset_stats)
        mx.clear_cache()
        return cleared

    async def stop(self) -> None:
        """Stop the engine loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._mlx_executor is not None:
            # Tear down BatchGenerator on the worker thread that owns its
            # generation stream. Otherwise its __del__ runs at process exit
            # in some other thread and calls mx.synchronize on a stream
            # that no longer exists, raising
            # "There is no Stream(gpu, N) in current thread."
            try:
                self._run_on_step_thread(self.scheduler._close_batch_generator)
            except Exception as e:
                logger.debug(f"Error closing BatchGenerator on worker: {e}")
            if self._owns_executor:
                self._mlx_executor.shutdown(wait=True)
            self._mlx_executor = None
            self._owns_executor = False
        logger.info("Engine stopped")

    def _run_on_step_thread(self, func, *args, **kwargs):
        """Run `func` on the MLX worker thread and return its result.

        Use this for MLX operations called from the asyncio loop thread
        (or any other thread) that touch arrays whose backing stream lives
        on the worker — e.g. saving the prefix cache to disk on shutdown.

        Falls back to a direct call if the executor isn't available
        (engine not started or already stopped); the caller will see the
        same Stream(gpu, N) error it would have seen pre-fix.
        """
        executor = self._mlx_executor
        if executor is None:
            # No worker thread: callers in test/CLI paths run sync. In
            # production after start() this should never trigger; if it
            # does, the call is about to hit Stream(gpu, N) again — log
            # at debug so a future regression surfaces in diagnostics.
            logger.debug(
                "_run_on_step_thread: no executor, running %s inline",
                getattr(func, "__qualname__", func),
            )
            return func(*args, **kwargs)
        future = executor.submit(func, *args, **kwargs)
        return future.result()

    def is_running(self) -> bool:
        """Check if engine is running."""
        return self._running

    async def _await_admission_wave(self) -> None:
        """Hold the first step after idle so a co-arriving burst is
        admitted (and prefilled) as ONE aligned wave.

        Rows admitted at different scheduler steps carry ragged per-row
        offsets for the batch's whole lifetime, which keeps mlx-lm's
        batched attention on the array-mask slow path every decode step
        — measured on Qwen3.6-35B-A3B-4bit at B=8 (prompt 512/gen 256):
        staggered admission 256.8 agg tok/s vs one-wave 378.4 (+47%),
        next() p50 29.5ms vs 20.3ms (#1861 investigation).

        Runs on the event loop, NOT the mlx-step thread: ``add_request``
        submissions land on that executor, so a scheduler-side wait
        would deadlock against its own queue. Engages only when nothing
        is running (fresh wave — alignment achievable; mid-batch joins
        are ragged by definition and must not be delayed). The wait is
        tick-based and extends only while new submissions keep arriving.
        By default, it starts only with evidence of a burst. An explicit
        window can also hold a lone request. Ticks are
        awaited on the loop, so pending route handlers and executor-side
        ``scheduler.add_request`` tasks make progress during the hold,
        and submissions counted before the hold ends are admitted with
        the wave (their ``add_request`` executor tasks queue ahead of
        the step dispatch on the single-worker executor). Best-effort by
        construction: a submission that lands after the last quiet tick
        joins the NEXT wave — a timed coalescer cannot promise more.
        """
        # Runs every engine-loop iteration: bail out before resolving the knob.
        get_running = getattr(self.scheduler, "get_num_running", None)
        if get_running is None or get_running() != 0:
            return
        window_ms = _env_float("RAPID_ADMISSION_WINDOW_MS", None)
        if window_ms is None:
            waiting = getattr(self.scheduler, "get_num_waiting", lambda: 1)()
            # An admission can be queued on the step executor before it is
            # visible to the scheduler. Its finish event already exists.
            events = getattr(self, "_finished_events", {})
            if (
                waiting <= 1
                and (
                    len(events) <= 1
                    or sum(not event.is_set() for event in events.values()) <= 1
                )
                and activity_tracker.snapshot()["in_flight"] <= 1
            ):
                return
            window_ms = scheduling_value(
                "admission_window_ms",
                getattr(self, "model", None),
                batch=max(1, waiting),
                mode=(
                    "mtp"
                    if getattr(
                        getattr(self.scheduler, "config", None), "spec_decode", None
                    )
                    == "mtp"
                    else "plain"
                ),
            )
        tick_s = window_ms / 1e3
        if tick_s <= 0:
            return
        cap_s = _env_float("RAPID_ADMISSION_WINDOW_CAP_MS", 120.0) / 1e3
        deadline = time.monotonic() + cap_s
        start = seen = self._admission_seq
        ticks = 0
        while True:
            # Clamp each sleep to the time remaining so a tick larger
            # than the cap cannot overshoot it (pr_validate codex
            # BLOCKING: a huge finite RAPID_ADMISSION_WINDOW_MS would
            # otherwise hold the first step far past the advertised cap).
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(tick_s, remaining))
            ticks += 1
            cur = self._admission_seq
            if cur == seen:
                break
            seen = cur
        if seen > start:
            logger.debug(
                "[admission_window] coalesced %d extra submission(s) over %d tick(s)",
                seen - start,
                ticks,
            )

    def _coalesce_budget(self, active: int, memory_check_interval: int) -> int:
        """Steps the next dispatch may coalesce: scales with batch depth
        but never crosses the next memory-check boundary — otherwise a
        boundary crossed on the batch's first step would tolerate up to
        three extra Metal allocations before the pressure check fires
        (codex r4 on #1878). Worst case one dispatch in ``interval`` is
        truncated; the check keeps its exact pre-coalescing cadence.
        """
        depth = min(4, max(2, active // 2))
        to_boundary = memory_check_interval - (
            self._steps_executed % memory_check_interval
        )
        return min(depth, to_boundary)

    def _step_once(self):
        """Run one scheduler step on the mlx-step thread inside a workgroup
        interval; the engine loop dispatches it only when requests exist."""
        with step_workgroup.interval():
            return self.scheduler.step()

    def _step_coalesced(self, max_steps: int) -> tuple[list, Exception | None]:
        """Run up to ``max_steps`` scheduler steps on the mlx-step thread.

        Breaks early the moment a step finishes a request (its event must
        fire promptly), reports no work, or new requests are waiting for
        admission — so coalescing only ever batches the steady mid-stream
        decode ticks where the executor round-trip is pure overhead.

        Returns ``(outputs, error)``: a later step can raise AFTER
        earlier steps already advanced scheduler state, and those steps'
        outputs must still reach the collectors — dropping them loses
        tokens and leaves finish events unset (codex r1 on #1878). The
        caller delivers ``outputs`` first, then handles ``error`` with
        the same failure accounting as a single-step exception.

        The waiting-queue early exit only covers work already pending at
        dispatch time: an admission arriving MID-batch queues its
        ``add_request`` behind this very executor call, so
        ``get_num_waiting()`` cannot observe it — such a request waits
        at most the remaining coalesced steps (bounded by max_steps=4).
        """
        outs: list = []
        err: Exception | None = None
        for _ in range(max_steps):
            # Snapshot BEFORE stepping: step() itself admits waiting
            # requests into the batch, so a post-step check reads 0 for
            # exactly the request whose first output must not wait out
            # the rest of a coalesced batch (codex r3 on #1878).
            waiting_before = self.scheduler.get_num_waiting()
            try:
                with step_workgroup.interval():
                    out = self.scheduler.step()
            except Exception as exc:  # deliver partial outputs first;
                # process-control exceptions (SystemExit/KI) propagate
                # immediately (codex r4 NIT).
                err = exc
                break
            outs.append(out)
            if (
                out.finished_request_ids
                or not out.has_work
                or waiting_before > 0
                or self.scheduler.get_num_waiting() > 0
            ):
                break
        return outs, err

    def _run_pressure_evict_tick(self) -> None:
        """D-METAL-PFX: drive the scheduler pressure-eviction loop once.

        Extracted from ``_engine_loop`` so the codex round 2 BLOCKING
        behavioural test can drive the exact error-handling path
        without spinning up a full asyncio engine loop.

        Why this is its own helper:
        - Called every 16 steps from the asyncio engine loop's
          memory-pressure tick INDEPENDENTLY of the legacy
          ``active_mem > _memory_pressure_threshold`` gate. That
          gate is computed once at startup from
          ``gpu_memory_utilization + 0.05`` (capped at 0.99) and on a
          low cap like ``--gpu-memory-utilization 0.45`` it can sit
          ABOVE the scheduler's own ``metal_pressure_evict_fraction ×
          cap`` — gating on it would prevent D-METAL-PFX recovery on
          exactly the configuration the bug repro flagged (codex
          round 1 BLOCKING).
        - ``Scheduler.evict_prefix_cache_under_pressure`` is itself
          short-circuited when pressure is below its threshold AND
          when the cap is disabled (default ``gpu_memory_utilization
          = 0.0``), so calling this every 16 steps costs one
          ``mx.get_active_memory()`` and one dict lookup on
          configurations that don't need it.
        - Exceptions from the eviction path (codex round 2 BLOCKING
          #1: e.g. ``memory_aware_cache._evict_lru`` raising under a
          subtle lock-state bug) MUST surface in the engine log so
          operators can correlate a stalled D-METAL-PFX series with
          the underlying error. Rate-limited via the
          ``_pressure_evict_error_logged`` sentinel so a persistent
          failure doesn't flood at 16-step cadence.
        """
        try:
            self.scheduler.evict_prefix_cache_under_pressure()
            # ── Hermes patch: prefix-cache eviction is a no-op for
            # the block-aware (paged) cache variant — the paged cache
            # keeps KV tensor memory resident on FREE blocks. Drive
            # the paged manager's own pressure release so D-METAL-CAP
            # pressure actually drains instead of wedging (permanent
            # 503 until restart). Bounded sweep per tick so a single
            # tick cannot trash the whole prefix cache on a transient
            # spike.
            self.scheduler.release_paged_cache_blocks_under_pressure(max_blocks=32)
        except Exception as evict_exc:
            if not getattr(self, "_pressure_evict_error_logged", False):
                self._pressure_evict_error_logged = True
                logger.warning(
                    "[D-METAL-PFX] prefix-cache pressure "
                    "eviction raised; further failures "
                    "will be suppressed: %r",
                    evict_exc,
                )

    async def _engine_loop(self) -> None:
        """Main engine loop."""
        # The single mlx-step worker thread is created in start() so that
        # _run_on_step_thread() can also reach it from non-loop callers
        # (e.g. shutdown cache persistence). mlx-lm generation streams are
        # thread-local, and Qwen3.x RotatingKVCache keeps arrays tagged
        # with that stream across prefill and decode.
        _executor = self._mlx_executor
        loop = asyncio.get_running_loop()

        step_interval = self.config.step_interval
        stream_interval = self.config.stream_interval
        use_simple_streaming = stream_interval == 1

        # Bind the idle-wakeup event to the running loop (asyncio.Event must
        # be created on the loop it's awaited from).
        if self._idle_event is None:
            self._idle_event = asyncio.Event()

        # Emergency memory pressure threshold — dynamic based on gpu_memory_utilization.
        # Uses Metal's max recommended working set when available, falling back to
        # device memory. Applies a 5% gap above the soft limit (capped at 99%).
        _gpu_mem_util = self.config.gpu_memory_utilization
        _memory_policy = memory_policy()
        _memory_pressure_threshold = _memory_policy.pressure_threshold(
            _gpu_mem_util, lambda: mx.device_info()
        )
        # Check every 16 steps (was 64). Sustained-load Metal errors
        # correlate with creeping memory pressure; catching it 4× sooner
        # gives mx.clear_cache() a chance to defuse before the next
        # large allocation pushes us into a Metal-side OOM, which currently
        # propagates as an uncatchable abort (see GitHub #353 / mlx-lm#1015).
        _memory_check_interval = _memory_policy.memory_check_interval
        # Consecutive step() failures — once we hit the cap we sleep longer
        # between retries so a permanently-broken Metal state (e.g. real OOM
        # we can't recover from) stops flooding the log at 10 Hz. Resets
        # on the first successful step. See #353.
        _consecutive_step_failures = 0
        _STEP_FAILURE_BURST = 10

        # Codex round 6 BLOCKING #1: idle-state pressure-evict cadence.
        # The busy-step path runs eviction every ``_memory_check_interval``
        # steps. The idle path (no requests in flight) needs its own
        # wall-clock tick so prefix-cache slabs left behind by the LAST
        # request still drain — without it, an idle server stays stuck
        # at the old active-memory high-watermark and rejects every
        # new admit with D-METAL-CAP backpressure.
        _idle_pressure_evict_last = 0.0
        _idle_pressure_evict_interval_s = 5.0
        while self._running:
            try:
                if self.scheduler.has_requests():
                    # Fresh wave about to start → give a co-arriving burst
                    # a few ms to land so it prefills aligned (no-op when
                    # anything is already running).
                    await self._await_admission_wave()
                    # Re-check after the hold: a cancellation landing
                    # during the awaited window can drain the scheduler,
                    # and stepping an empty scheduler is wasted executor
                    # work (pr_validate codex r2).
                    if not self.scheduler.has_requests():
                        continue
                    # Step coalescing (bench-tuning 2026-08-12): at high
                    # aggregate token rates the per-step executor round-trip
                    # plus GIL contention with the stream tasks costs ~10ms
                    # per step (35B-A3B conc_8: in-process 375 agg tok/s vs
                    # 253 live). Deep batches run up to 4 steps per dispatch
                    # — _step_coalesced breaks early on finishes, pending
                    # admissions, or no-work so request lifecycle latency is
                    # unchanged; mid-stream tokens buffer at most ~3 extra
                    # steps.
                    # Defensive getattr: duck-typed scheduler stubs in the
                    # engine-loop tests predate this method; absent -> 0 ->
                    # no coalescing, i.e. the pre-coalescing behavior.
                    _active = getattr(self.scheduler, "get_num_running", lambda: 0)()
                    _step_exc: Exception | None = None
                    if _active >= 4:
                        step_outputs, _step_exc = await loop.run_in_executor(
                            _executor,
                            self._step_coalesced,
                            self._coalesce_budget(_active, _memory_check_interval),
                        )
                    else:
                        step_outputs = [
                            await loop.run_in_executor(_executor, self._step_once)
                        ]
                    self._steps_executed += len(step_outputs)
                    if step_outputs:
                        # Any successful step resets the streak — the
                        # pre-coalescing loop zeroed the counter on every
                        # OK step, so ok,ok,FAIL batches must not let
                        # non-consecutive failures accumulate into the
                        # fatal handler (codex r5 on #1878). A trailing
                        # _step_exc then counts as the FIRST failure of a
                        # new streak via the except path below.
                        _consecutive_step_failures = 0

                    # Emergency memory pressure check. With coalescing the
                    # counter can jump past an exact multiple, so fire when
                    # the interval boundary falls anywhere in this batch.
                    if self._steps_executed % _memory_check_interval < len(
                        step_outputs
                    ):
                        try:
                            active_mem = mx.get_active_memory()
                            if active_mem > _memory_pressure_threshold:
                                mx.clear_cache()
                                logger.warning(
                                    f"[Memory pressure] {active_mem / 1e9:.1f}GB > "
                                    f"{_memory_pressure_threshold / 1e9:.0f}GB threshold, "
                                    f"forced cache clear"
                                )
                        except Exception:
                            pass

                        # D-METAL-PFX: pressure-driven prefix-cache
                        # eviction must run INDEPENDENTLY of the legacy
                        # ``_memory_pressure_threshold`` gate above.
                        # See ``_run_pressure_evict_tick`` for the full
                        # rationale (codex round 1 BLOCKING + NIT).
                        # Codex round 6 BLOCKING #2: eviction touches
                        # cached MLX arrays + calls mx.clear_cache().
                        # MLX streams are thread-bound (mx.new_stream
                        # cross-thread crash gotcha), so dispatch onto
                        # the same single ``mlx-step`` worker that runs
                        # ``scheduler.step`` rather than executing on
                        # the asyncio thread.
                        if _executor is not None:
                            await loop.run_in_executor(
                                _executor, self._run_pressure_evict_tick
                            )
                        else:
                            self._run_pressure_evict_tick()

                    # Fast path: distribute outputs to collectors
                    for output in step_outputs:
                        outputs = output.outputs
                        if outputs:
                            collectors = self._output_collectors
                            states = self._stream_states
                            events = self._finished_events

                            for req_output in outputs:
                                rid = req_output.request_id
                                collector = collectors.get(rid)

                                if collector is not None:
                                    # Optimized: skip stream_interval check when interval=1
                                    if use_simple_streaming:
                                        collector.put(req_output)
                                    else:
                                        state = states.get(rid)
                                        # Merge this step's delta into the buffer so
                                        # tokens that fall between should_send() hits
                                        # are not silently discarded. new_text,
                                        # new_token_ids, and logprobs are all
                                        # per-step deltas (scheduler emits one
                                        # token's worth per step) and must
                                        # accumulate; cumulative status fields take
                                        # the latest value.
                                        buf = self._stream_buffers.get(rid)
                                        self._stream_buffers[rid] = (
                                            self._merge_stream_buffer(buf, req_output)
                                        )
                                        if state and state.should_send(
                                            req_output.completion_tokens,
                                            req_output.finished,
                                        ):
                                            flushed = self._stream_buffers.pop(rid)
                                            collector.put(flushed)
                                            state.mark_sent(
                                                req_output.completion_tokens
                                            )

                                if req_output.finished:
                                    self._last_request_activity = time.monotonic()
                                    event = events.get(rid)
                                    if event:
                                        event.set()

                            # Free Metal buffers after distributing finished outputs
                            if output.finished_request_ids:
                                mx.clear_cache()

                            # Always yield to prevent event loop starvation.
                            # Without this, orphaned requests (client disconnected but
                            # request still in scheduler) block the entire event loop,
                            # making the server unresponsive to all HTTP requests.
                            await asyncio.sleep(0)

                    # A later coalesced step may have failed AFTER the
                    # outputs above were produced — surface it only now
                    # that they are delivered, through the same failure
                    # accounting as a single-step exception.
                    if _step_exc is not None:
                        raise _step_exc
                else:
                    # No work — block until ``add_request`` sets the
                    # event, with a long fallback timeout for
                    # housekeeping (memory pressure, scheduler.deep_reset
                    # races, etc.). Drops idle CPU from kHz polling to
                    # essentially zero without adding any first-token
                    # latency for requests that arrive mid-idle.
                    try:
                        await asyncio.wait_for(
                            self._idle_event.wait(), timeout=step_interval
                        )
                    except asyncio.TimeoutError:
                        pass
                    self._idle_event.clear()

                    # Codex round 6 BLOCKING #1: drive a pressure-evict
                    # tick on the idle path so prefix-cache slabs from
                    # the last burst drain even when no new requests
                    # arrive. Without this, a fresh ``--gpu-memory-
                    # utilization 0.45`` server that just finished a
                    # 32k-prefill request stays at the high-watermark
                    # forever and rejects the NEXT admission with
                    # D-METAL-CAP backpressure — exactly the
                    # ``service stays stuck`` failure mode codex
                    # flagged in round 6.
                    now_mono = time.monotonic()
                    if (
                        now_mono - _idle_pressure_evict_last
                        >= _idle_pressure_evict_interval_s
                    ):
                        _idle_pressure_evict_last = now_mono
                        if _executor is not None:
                            try:
                                await loop.run_in_executor(
                                    _executor, self._run_pressure_evict_tick
                                )
                            except Exception:
                                # The helper already rate-limits its
                                # own WARNING. Don't let an evict
                                # failure crash the engine loop.
                                pass
                        else:
                            self._run_pressure_evict_tick()

                    # Optional full idle clear. Pressure eviction is
                    # incremental; this wall-clock supervisor releases the
                    # remaining reusable KV slabs while keeping model
                    # weights resident for the next request.
                    if (
                        self._idle_cache_clear_seconds > 0
                        and self._idle_cache_clear_armed
                        and not self.scheduler.has_requests()
                        and not self._output_collectors
                        and now_mono - self._last_request_activity
                        >= self._idle_cache_clear_seconds
                    ):
                        self._idle_cache_clear_armed = False
                        try:
                            if _executor is not None:
                                did_clear = await loop.run_in_executor(
                                    _executor, self._clear_prefix_cache_on_worker
                                )
                            else:
                                did_clear = self._clear_prefix_cache_on_worker()
                            self._idle_cache_clear_count += 1
                            self._last_idle_cache_clear_at = time.time()
                            logger.info(
                                "[idle_cache_clear] released prefix KV cache "
                                "after %.1fs idle (had_cache=%s); model weights "
                                "remain resident",
                                self._idle_cache_clear_seconds,
                                did_clear,
                            )
                        except Exception as clear_exc:
                            self._idle_cache_clear_armed = True
                            if not self._idle_cache_clear_error_logged:
                                self._idle_cache_clear_error_logged = True
                                logger.warning(
                                    "[idle_cache_clear] failed; will retry: %r",
                                    clear_exc,
                                )

            except asyncio.CancelledError:
                break
            except Exception as e:
                import traceback

                logger.error("Engine loop error: %s\n%s", e, traceback.format_exc())
                fail_step = getattr(self.scheduler, "fail_step", None)
                failed_outputs = None
                if callable(fail_step):
                    try:
                        # Batch/cache cleanup belongs to the same worker as step().
                        recovery = await loop.run_in_executor(_executor, fail_step, e)
                        failed_outputs = {
                            out.request_id: out for out in recovery.outputs
                        }
                    except Exception:
                        logger.exception("Engine step recovery failed")
                if failed_outputs is None:
                    # Missing or failed recovery cannot leave tracked clients waiting.
                    kind = classify_engine_abort(e)
                    message = inference_aborted_error_payload(
                        InferenceAbortedError("", error_kind=kind)
                    )["message"]
                    failed_outputs = {
                        rid: RequestOutput(
                            request_id=rid,
                            finished=True,
                            finish_reason="length",
                            error=message,
                            error_kind=kind,
                        )
                        for rid, event in self._finished_events.items()
                        if not event.is_set()
                    }
                    for rid in failed_outputs:
                        try:
                            self.scheduler.abort_request(rid)
                        except Exception:
                            logger.debug(
                                "Failed to enqueue scheduler abort for %s", rid
                            )
                    performance = getattr(self.scheduler, "performance", None)
                    if performance is not None:
                        for rid in failed_outputs:
                            try:
                                get_request = getattr(
                                    self.scheduler, "get_request", None
                                )
                                request = (
                                    get_request(rid)
                                    if get_request is not None
                                    else None
                                )
                                if request is not None:
                                    performance.record_failed_performance(request)
                            except Exception:  # pragma: no cover — defensive
                                logger.debug(
                                    "Failed to record engine failure for %s", rid
                                )
                for rid in failed_outputs:
                    collector = self._output_collectors.get(rid)
                    if collector is not None:
                        try:
                            self._stream_buffers.pop(rid, None)
                            collector.put(failed_outputs[rid])
                        except Exception:
                            pass
                    ev = self._finished_events.get(rid)
                    if ev is not None:
                        ev.set()

                # Slow the retry loop when failures persist — a stuck Metal
                # state would otherwise burn CPU + flood logs at ~10 Hz. After
                # a burst of failures, back off to 1 s between attempts.
                _consecutive_step_failures += 1
                backoff = (
                    1.0 if _consecutive_step_failures >= _STEP_FAILURE_BURST else 0.1
                )
                if _consecutive_step_failures == _STEP_FAILURE_BURST:
                    logger.warning(
                        f"Engine step has failed {_STEP_FAILURE_BURST} times in a row — "
                        "backing off retry cadence to 1 s. Investigate the underlying "
                        "Metal/scheduler error."
                    )
                await asyncio.sleep(backoff)

    async def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        prefix_boundary: int = 0,
        exact_prefix_boundary: bool = False,
        has_tools: bool = False,
        requires_prompt_integrity: bool = False,
        grammar_logits_processor: Any | None = None,
        reasoning_budget_logits_processor: Any | None = None,
        suppressed_tokens_logits_processor: Any | None = None,
        lifecycle_admission_token: str | None = None,
        on_request_committed: Callable[[], None] | None = None,
        dry_logits_processor: Any | None = None,
        on_prompt_prepared: Callable[[list[int] | None], None] | None = None,
        mongrel_kv: Any | None = None,
    ) -> str:
        """
        Add a request for processing.

        Args:
            prompt: Input prompt (string or token IDs)
            sampling_params: Generation parameters
            request_id: Optional custom request ID
            images: Optional images for multimodal
            videos: Optional videos for multimodal
            prefix_boundary: Token count for shared prefix (for cache)
            exact_prefix_boundary: Preserve that boundary without tile rounding
            has_tools: Whether the request includes tool definitions
                (used by PFlash to skip compression — #287)
            requires_prompt_integrity: Whether lossy prompt transforms
                (PFlash) must be skipped for this request

        Returns:
            The request ID
        """
        # Admission-wave signal: ``_await_admission_wave`` extends its
        # hold while this counter keeps moving (event-loop thread only —
        # both writer and reader run on the loop). getattr-guarded for
        # the ``__new__``-built stub engines in the zombie-KV tests.
        self._admission_seq = getattr(self, "_admission_seq", 0) + 1
        self._last_request_activity = time.monotonic()
        self._idle_cache_clear_armed = True

        if request_id is None:
            request_id = str(uuid.uuid4())

        if sampling_params is None:
            sampling_params = SamplingParams()

        if mongrel_kv is not None:
            sampling_params.cache_persist = False
            requires_prompt_integrity = True

        request = Request(
            request_id=request_id,
            serve_priority=request_priority.get(),
            prompt=prompt,
            sampling_params=sampling_params,
            images=images,
            videos=videos,
            prefix_boundary=prefix_boundary,
            exact_prefix_boundary=exact_prefix_boundary,
            has_tools=has_tools,
            requires_prompt_integrity=requires_prompt_integrity,
            grammar_logits_processor=grammar_logits_processor,
            reasoning_budget_logits_processor=reasoning_budget_logits_processor,
            suppressed_tokens_logits_processor=suppressed_tokens_logits_processor,
            dry_logits_processor=dry_logits_processor,
            lifecycle_admission_token=lifecycle_admission_token,
            mongrel_kv=mongrel_kv,
            mongrel_kv_cache_salt=getattr(mongrel_kv, "cache_salt", None),
        )

        # Throttle requests for hybrid models (GatedDeltaNet + Transformer).
        # Simultaneous batch formation with ArraysCache causes corruption
        # (all outputs become token 0).  A 200ms gap between inserts lets
        # the BatchGenerator fully absorb each request before the next arrives.
        # The first request needs a longer gap (500ms) to allow BatchGenerator
        # creation and Metal shader compilation to complete.
        if self._hybrid_throttle:
            if self._hybrid_lock is None:
                self._hybrid_lock = asyncio.Lock()
            loop = asyncio.get_running_loop()
            async with self._hybrid_lock:
                now = loop.time()
                elapsed = now - self._last_request_time
                gap = 0.5 if self._last_request_time == 0.0 else 0.2
                if elapsed < gap:
                    await asyncio.sleep(gap - elapsed)
                self._last_request_time = loop.time()

        # Setup output collector AFTER throttle so a cancelled sleep
        # doesn't leak per-request state.
        self._output_collectors[request_id] = RequestOutputCollector(aggregate=True)
        self._stream_states[request_id] = RequestStreamState(
            stream_interval=self.config.stream_interval
        )
        self._finished_events[request_id] = asyncio.Event()

        # Dispatch to the mlx-step worker so any MLX arrays allocated during
        # prefix cache lookup (memory_aware_cache.fetch deep-copies cached KV
        # state, paged_cache.reconstruct_cache materializes block tensors,
        # etc.) are tagged with the worker's default stream. Otherwise those
        # arrays carry the asyncio loop thread's stream and the next
        # batch_generator.next() raises "There is no Stream(gpu, N) in
        # current thread" inside `mx.eval([c.state for c in self.prompt_cache])`.
        # Complements the warmup/model-load fix in PR #173 / #174.
        #
        # F-012 (RST-mid-SSE zombie KV): a cancellation that lands while
        # we're awaiting the executor leaves the scheduler in a
        # genuinely unknown state — ``run_in_executor`` propagates
        # ``CancelledError`` to the awaiter but does NOT cancel the
        # blocking executor task, so ``scheduler.add_request(request)``
        # may already have run, may be mid-run, or may still be
        # waiting in the executor queue. Without protection the
        # cancellation chain unwinds the route, ``stream_outputs`` is
        # never entered, ``stream_outputs.finally`` never aborts, and
        # the executor-side ``add_request`` completes some
        # milliseconds later — leaving a request in the scheduler with
        # no awaiter. Under a 30-RST storm this happens 0-30 times per
        # storm; the orphaned requests then run to full ``max_tokens``
        # consuming KV cache until Metal OOM kills the process (the
        # upstream cause of F-010 and F-030).
        #
        # Fix (codex r1 P1): keep a reference to the underlying
        # ``concurrent.futures.Future`` from ``pool.submit`` and, if
        # the outer task is cancelled, register a done-callback that
        # cleans up AFTER the executor task actually returns. The
        # earlier ``asyncio.shield`` approach was incorrect — once
        # ``Task.cancel()`` propagates to the asyncio Future wrapper
        # returned by ``run_in_executor``, the wrapper is marked
        # CANCELLED immediately (``done() == True``) while the
        # executor thread continues running ``scheduler.add_request``
        # in the background, so the cleanup could fire BEFORE the
        # request actually landed in the scheduler — exactly the
        # zombie window we are trying to close.
        #
        # ``submit`` returns a ``concurrent.futures.Future`` whose
        # state is independent of asyncio cancellation. We wrap it
        # in ``asyncio.wrap_future`` for the happy-path await, and
        # on cancellation we hand the SCHEDULER-thread cleanup off
        # via ``cf.add_done_callback`` — guaranteed to fire once the
        # executor task actually completes. The callback runs on the
        # executor thread (NOT the asyncio thread), so we bounce the
        # asyncio-thread parts (collector dict mutation, idle-event
        # set) back via ``loop.call_soon_threadsafe`` to avoid mixing
        # writers on the per-request dicts.
        if self._mlx_executor is not None:
            loop = asyncio.get_running_loop()
            cf = self._mlx_executor.submit(self.scheduler.add_request, request)
            try:
                await asyncio.wrap_future(cf, loop=loop)
            except (asyncio.CancelledError, Exception):
                # Codex r2 P1 #1: catch the request-control exceptions
                # we own (cancellation and ordinary errors) but let
                # process-control ``BaseException``s
                # (``KeyboardInterrupt`` / ``SystemExit``) propagate
                # unaltered — we should NOT be mutating
                # scheduler/request state during a process shutdown
                # path. The cleanup invariants below assume the
                # executor is still running; under a SIGINT the
                # interpreter is tearing down and the right thing is
                # to bubble out cleanly.
                # The executor task may still be running. Hand
                # cleanup off to fire AFTER it completes (the abort
                # MUST land AFTER ``scheduler.add_request`` returns or
                # the abort id is consumed by ``_process_pending_aborts``
                # BEFORE the late-arriving request reaches the
                # scheduler — the zombie path).
                def _on_executor_done(_future: Any) -> None:
                    # Runs on the executor thread.
                    #
                    # Codex r3 P1 #1: ``asyncio.wrap_future`` propagates
                    # cancellation back to the underlying
                    # ``concurrent.futures.Future``. If the executor
                    # job had NOT started yet, ``cf.cancel()`` succeeds
                    # and ``scheduler.add_request`` never runs — in
                    # that case the request was never admitted and
                    # there is nothing to abort. Without this gate we
                    # would teardown a request that was never in the
                    # scheduler AND wake the engine for a no-op abort.
                    # Branch on ``cf.cancelled()`` so we only fire the
                    # abort + cleanup when the executor actually ran
                    # ``scheduler.add_request`` (success OR raise).
                    if _future.cancelled():
                        # Per-request collectors / events were already
                        # allocated; release them even though the
                        # scheduler never saw the request, so the
                        # dicts don't leak under a fast-cancel storm.
                        try:
                            loop.call_soon_threadsafe(
                                self._cleanup_request_safe, request_id
                            )
                        except RuntimeError:
                            self._cleanup_request_safe(request_id)
                        return
                    try:
                        self.scheduler.abort_request(request_id)
                    except Exception:
                        logger.warning(
                            "[add_request] abort_request raised during"
                            " executor-done cleanup for %s",
                            request_id,
                            exc_info=True,
                        )
                    # Bounce the asyncio-thread cleanup back onto the
                    # event loop so we don't race the dict writers
                    # in ``add_request`` (which all run on the
                    # asyncio thread normally).
                    try:
                        loop.call_soon_threadsafe(
                            self._cleanup_request_safe, request_id
                        )
                    except RuntimeError:
                        # Loop already closed (shutdown race) — fall
                        # back to a direct (best-effort) call so the
                        # dicts don't leak.
                        self._cleanup_request_safe(request_id)

                if cf.done():
                    # Executor already finished — run cleanup inline
                    # to preserve the ordering invariant (abort fires
                    # AFTER the request landed in the scheduler).
                    _on_executor_done(cf)
                else:
                    cf.add_done_callback(_on_executor_done)
                raise
        else:
            self.scheduler.add_request(request)

        if on_prompt_prepared is not None:
            try:
                on_prompt_prepared(request.prompt_token_ids)
            except Exception:
                # Admission already succeeded. Optional metadata cannot strand
                # the request or change generation's success/failure contract.
                logger.debug("Prompt metadata capture failed", exc_info=True)
        if on_request_committed is not None:
            on_request_committed()

        # Wake the engine loop if it's blocked on the idle event.
        # asyncio.Event.set() is loop-thread-safe when called from coros
        # running on the same loop (which add_request always is).
        if self._idle_event is not None:
            self._idle_event.set()

        return request_id

    async def abort_request(
        self, request_id: str, *, error_kind: str | None = None
    ) -> bool:
        """Abort work, preserving the caller-selected terminal semantics."""

        result = self.scheduler.abort_request(request_id)
        if result:
            event = self._finished_events.get(request_id)
            if event is not None and not event.is_set():
                collector = self._output_collectors.get(request_id)
                if collector is not None:
                    collector.put(
                        RequestOutput(
                            request_id=request_id,
                            finished=True,
                            finish_reason="cancelled",
                            error=(
                                "Inference aborted by a cancellation request"
                                if error_kind == "lifecycle"
                                else None
                            ),
                            error_kind=(
                                "lifecycle" if error_kind == "lifecycle" else None
                            ),
                        )
                    )
                event.set()
            if self._idle_event is not None:
                self._idle_event.set()
        return result

    def _cleanup_request(self, request_id: str) -> None:
        """Clean up request tracking."""
        collector = self._output_collectors.pop(request_id, None)
        if collector:
            collector.clear()
        self._stream_states.pop(request_id, None)
        self._stream_buffers.pop(request_id, None)
        self._finished_events.pop(request_id, None)
        self.scheduler.remove_finished_request(request_id)

    def _cleanup_request_safe(self, request_id: str) -> None:
        """``_cleanup_request`` + wake the engine idle event.

        Used by the F-012 cancellation-cleanup path: when
        ``add_request`` was cancelled mid-executor, the cleanup
        callback runs on the executor thread and bounces back here
        via ``loop.call_soon_threadsafe`` so the per-request dicts
        are mutated on the asyncio thread (single writer). Sets
        ``_idle_event`` so the engine loop wakes up to process the
        ``scheduler.abort_request`` we just enqueued — without this
        the abort id sits in ``_pending_abort_ids`` until the next
        natural ``step()``, which may be never if no other request
        is in flight.
        """
        try:
            self._cleanup_request(request_id)
        finally:
            if self._idle_event is not None:
                self._idle_event.set()

    @staticmethod
    def _merge_stream_buffer(
        buf: RequestOutput | None, req_output: RequestOutput
    ) -> RequestOutput:
        """Accumulate this step's delta into the stream buffer.

        Active when ``stream_interval > 1`` and the scheduler emits one
        token's worth of delta per step. ``new_text``, ``new_token_ids``,
        and ``logprobs`` are per-step deltas and must concat; cumulative
        status fields (``output_token_ids``, counts, finish state) take
        the latest value. Per-step ``logprobs`` (mx.array or None) is
        wrapped in a list so subsequent merges concat instead of
        overwriting — the flushed RequestOutput's ``logprobs`` ends up
        as ``list[mx.array]`` when stream_interval > 1.

        Pinned as a method so any new ``RequestOutput`` field must be
        threaded here too; tested in
        ``tests/test_server.py::TestEngineCoreStreamBufferMerge`` so a
        future addition that misses this path fails loud.
        """
        new_lp = [req_output.logprobs] if req_output.logprobs is not None else []
        prev_text = buf.new_text if buf else ""
        prev_tokens = buf.new_token_ids if buf else []
        prev_lp = (buf.logprobs if buf else None) or []
        return RequestOutput(
            request_id=req_output.request_id,
            new_token_ids=prev_tokens + req_output.new_token_ids,
            new_text=prev_text + req_output.new_text,
            output_token_ids=req_output.output_token_ids,
            output_text=req_output.output_text,
            finished=req_output.finished,
            finish_reason=req_output.finish_reason,
            prompt_tokens=req_output.prompt_tokens,
            completion_tokens=req_output.completion_tokens,
            cached_tokens=req_output.cached_tokens,
            logprobs=(prev_lp + new_lp) or None,
            error=req_output.error or (buf.error if buf is not None else None),
            # H-03: prefer the newer step's matched_stop (the scheduler
            # pins it exactly once on the chunk where the stop fires);
            # fall back to the existing buffer so a stop that fired on a
            # previous flush is not erased by a later step where the
            # field is None. ``buf`` may be None on the first step.
            matched_stop=(
                req_output.matched_stop
                or (buf.matched_stop if buf is not None else None)
            ),
            spec_decode_metrics=(
                req_output.spec_decode_metrics
                or (buf.spec_decode_metrics if buf is not None else None)
            ),
            prompt_compression=(
                req_output.prompt_compression
                or (buf.prompt_compression if buf is not None else None)
            ),
            timing_metrics=(
                req_output.timing_metrics
                or (buf.timing_metrics if buf is not None else None)
            ),
            execution_reference=(
                req_output.execution_reference
                or (buf.execution_reference if buf is not None else None)
            ),
        )

    async def stream_outputs(
        self,
        request_id: str,
        timeout: float | None = None,
    ) -> AsyncIterator[RequestOutput]:
        """
        Stream outputs for a request with low-latency non-blocking pattern.

        Uses the vLLM pattern: get_nowait() or await get()
        This avoids unnecessary task switches when output is available.

        Args:
            request_id: The request ID
            timeout: Optional timeout in seconds

        Yields:
            RequestOutput objects as tokens are generated
        """
        import time as _time

        _t0 = _time.monotonic()
        _token_count = 0

        collector = self._output_collectors.get(request_id)
        if collector is None:
            logger.warning(
                f"[stream_outputs] {request_id[:12]} no collector found, returning immediately"
            )
            return

        logger.info(f"[stream_outputs] {request_id[:12]} START waiting for tokens")

        finished_normally = False
        try:
            while True:
                try:
                    if timeout:
                        output = collector.get_nowait()
                        if output is None:
                            output = await asyncio.wait_for(
                                collector.get(), timeout=timeout
                            )
                    else:
                        output = collector.get_nowait() or await collector.get()

                    _token_count += 1
                    if _token_count == 1:
                        logger.info(
                            f"[stream_outputs] {request_id[:12]} first token after "
                            f"{_time.monotonic() - _t0:.1f}s"
                        )

                    # Engine loop sets ``error`` when it aborts a request mid-
                    # flight (e.g. Metal RuntimeError that propagated to Python).
                    # Raise so streaming HTTP handlers can map to 503 instead of
                    # silently yielding an empty terminal chunk (#353) — EXCEPT
                    # the repetition-guard hard-stop. That is a graceful, terminal
                    # stop whose partial output (already streamed) is valid, so
                    # remap its internal "abort" finish_reason to the spec-valid
                    # "length", clear the error, and fall through to the normal
                    # terminal-chunk path below (the scheduler already set
                    # ``output.finished=True``). This delivers a clean
                    # finish_reason=length chunk instead of a generic
                    # internal_error SSE frame.
                    if output.error:
                        if output.error_kind == "repetition":
                            logger.warning(
                                f"[stream_outputs] {request_id[:12]} "
                                f"repetition-guard stop; finishing stream with "
                                f"finish_reason=length ({_token_count} tokens)"
                            )
                            output.finish_reason = "length"
                            output.error = None
                        else:
                            from .request import InferenceAbortedError

                            logger.warning(
                                f"[stream_outputs] {request_id[:12]} engine aborted: {output.error}"
                            )
                            raise InferenceAbortedError(
                                str(output.error),
                                error_kind=output.error_kind,
                                prompt_tokens=output.prompt_tokens,
                                completion_tokens=output.completion_tokens,
                            )

                    yield output

                    if output.finished:
                        finished_normally = True
                        logger.info(
                            f"[stream_outputs] {request_id[:12]} finished normally, "
                            f"{_token_count} tokens in {_time.monotonic() - _t0:.1f}s"
                        )
                        break

                except asyncio.TimeoutError:
                    logger.warning(
                        f"[stream_outputs] {request_id[:12]} TIMEOUT after "
                        f"{_token_count} tokens, {_time.monotonic() - _t0:.1f}s"
                    )
                    break

        except (GeneratorExit, asyncio.CancelledError) as exc:
            logger.info(
                f"[stream_outputs] {request_id[:12]} {type(exc).__name__} after "
                f"{_token_count} tokens, {_time.monotonic() - _t0:.1f}s"
            )

        finally:
            if not finished_normally:
                logger.info(
                    f"[stream_outputs] {request_id[:12]} ABORTING orphaned request "
                    f"({_token_count} tokens generated in {_time.monotonic() - _t0:.1f}s)"
                )
                aborted = self.scheduler.abort_request(request_id)
                logger.info(
                    f"[stream_outputs] {request_id[:12]} abort_request returned {aborted}"
                )
            self._cleanup_request(request_id)
            logger.info(f"[stream_outputs] {request_id[:12]} cleanup done")

    async def generate(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        **kwargs,
    ) -> RequestOutput:
        """
        Generate a complete response (non-streaming).

        This method is optimized to avoid streaming overhead when
        you only need the final result.

        Args:
            prompt: Input prompt
            sampling_params: Generation parameters
            request_id: Optional request ID

        Returns:
            Final RequestOutput with complete text
        """
        request_id = await self.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            **kwargs,
        )

        # Wait for completion using event instead of streaming
        # This avoids the waiting_consumer tracking overhead
        event = self._finished_events.get(request_id)
        if event is None:
            raise RuntimeError(f"No event for request {request_id}")

        try:
            # Wait for the request to finish
            await event.wait()

            # Get the final output from collector
            collector = self._output_collectors.get(request_id)
            if collector is None:
                raise RuntimeError(f"No collector for request {request_id}")

            # Drain all outputs and get the last one
            final_output = None
            while True:
                output = collector.get_nowait()
                if output is None:
                    break
                final_output = output

            if final_output is None:
                raise RuntimeError(f"No output for request {request_id}")

            # Engine loop sets error= when it aborts the request (e.g. Metal
            # runtime error). Surface as InferenceAbortedError so the HTTP
            # layer maps to 503 (#353) — EXCEPT the repetition-guard hard-stop,
            # which is a deliberate, graceful termination whose partial output
            # is valid. For that case return the partial as a normal result
            # (finish_reason remapped from the internal "abort" to the spec-valid
            # "length" — the same precedent the engine loop uses for forced
            # terminations) so the agent gets 200 + the truncated text instead
            # of a 503 that discards it and invites an identical retry → re-loop.
            if final_output.error:
                if final_output.error_kind == "repetition":
                    logger.warning(
                        f"[generate] {request_id[:12]} repetition-guard stop; "
                        f"returning partial ({final_output.completion_tokens} "
                        f"tokens) as finish_reason=length instead of 503"
                    )
                    final_output.finish_reason = "length"
                    final_output.error = None
                    return final_output

                from .request import InferenceAbortedError

                raise InferenceAbortedError(
                    str(final_output.error),
                    error_kind=final_output.error_kind,
                    prompt_tokens=final_output.prompt_tokens,
                    completion_tokens=final_output.completion_tokens,
                )

            return final_output

        except (asyncio.CancelledError, GeneratorExit):
            logger.info(f"[generate] {request_id[:12]} CANCELLED, aborting request")
            self.scheduler.abort_request(request_id)
            raise

        finally:
            self._cleanup_request(request_id)

    def generate_batch_sync(
        self,
        prompts: list[str | list[int]],
        sampling_params: SamplingParams | None = None,
    ) -> list[RequestOutput]:
        """
        Generate responses synchronously for maximum throughput.

        This bypasses the async engine loop entirely, running the scheduler
        directly for optimal batching performance. Use this when you don't
        need streaming and want maximum throughput.

        Args:
            prompts: List of input prompts
            sampling_params: Generation parameters (same for all)

        Returns:
            List of RequestOutput in same order as prompts
        """
        import uuid as uuid_module

        from .middleware.priority import request_priority
        from .request import Request

        if sampling_params is None:
            sampling_params = SamplingParams()

        # Add all requests to scheduler
        request_ids = []
        for prompt in prompts:
            request_id = str(uuid_module.uuid4())
            request = Request(
                request_id=request_id,
                serve_priority=request_priority.get(),
                prompt=prompt,
                sampling_params=sampling_params,
            )
            self.scheduler.add_request(request)
            request_ids.append(request_id)

        # Process until all done - direct scheduler access, no async overhead
        results: dict[str, RequestOutput] = {}
        while self.scheduler.has_requests():
            output = self._step_once()
            for req_output in output.outputs:
                if req_output.finished:
                    results[req_output.request_id] = req_output

        # Cleanup
        for rid in request_ids:
            self.scheduler.remove_finished_request(rid)

        # Return in original order
        return [results[rid] for rid in request_ids]

    def get_stats(self) -> dict[str, Any]:
        """Get engine statistics."""
        scheduler_stats = self.scheduler.get_stats()
        uptime = time.time() - self._start_time if self._start_time else 0

        return {
            "running": self._running,
            "uptime_seconds": uptime,
            "steps_executed": self._steps_executed,
            "active_requests": len(self._output_collectors),
            "stream_interval": self.config.stream_interval,
            "idle_cache_clear": {
                "enabled": self._idle_cache_clear_seconds > 0,
                "seconds": self._idle_cache_clear_seconds,
                "clear_count": self._idle_cache_clear_count,
                "last_clear_at": self._last_idle_cache_clear_at,
            },
            "requests": self.scheduler.get_running_requests_info(),
            **scheduler_stats,
        }

    def get_cache_stats(self) -> dict[str, Any] | None:
        """Get prefix cache statistics."""
        return self.scheduler.get_cache_stats()

    def clear_prefix_cache(self, *, reset_stats: bool = True) -> bool:
        """Clear reusable prefix KV state on the MLX worker thread.

        The allocator cache is flushed with the reusable KV blocks, while
        model weights remain resident. Keeping this operation on the worker
        thread avoids crossing MLX stream ownership from admin callers.
        """
        return self._run_on_step_thread(
            self._clear_prefix_cache_on_worker, reset_stats=reset_stats
        )

    def retain_prefix_cache(self, keep_recent: int) -> dict[str, int]:
        """Release old reusable prefixes on their owning worker."""
        return dict(
            self._run_on_step_thread(self.scheduler.retain_prefix_cache, keep_recent)
        )

    def save_cache_to_disk(self, cache_dir: str, should_abort=None) -> bool:
        """Save prefix cache to disk.

        Routed through the mlx-step worker thread because the KV-cache
        arrays are tagged with that thread's generation_stream; trying to
        materialize them from the asyncio loop thread raises
        "There is no Stream(gpu, N) in current thread."

        ``should_abort`` is a ``Callable[[float], bool]`` evaluated
        between entries inside ``MemoryAwarePrefixCache.save_to_disk``.
        The ``float`` arg is the predicted write duration of the NEXT
        entry — the predicate answers "would starting that write push
        us past the deadline?" so a single uninterruptible
        ``save_prompt_cache`` call can't straddle the deadline and
        still get SIGKILLed mid-write (the round-1 at-now check could).
        Zero-arg predicates are accepted for backwards compatibility
        via auto-detection; the deadline-backed predicate the lifespan
        plumbs through is one-arg.
        """
        return self._run_on_step_thread(
            self.scheduler.save_cache_to_disk, cache_dir, should_abort=should_abort
        )

    def load_cache_from_disk(
        self, cache_dir: str, replace: bool = False, protected_import: bool = True
    ) -> int:
        """Load prefix cache from disk.

        Loading also goes through the worker thread so the loaded arrays
        end up tagged with the generation_stream that subsequent fetches
        will run on.

        ``replace=True`` (export/import "replace" strategy, #476) is
        forwarded down to ``MemoryAwarePrefixCache.load_from_disk`` so the
        cache clear happens atomically ON THIS worker thread, after the
        on-disk index is validated — never on the asyncio loop thread
        where a concurrent request could repopulate it mid-swap.

        ``protected_import`` (#1111 codex r3): True for explicit HTTP import
        (pin loaded entries), False for startup auto-load (loaded entries obey
        the hybrid retention bound) — see ``MemoryAwarePrefixCache.load_from_disk``.
        """
        return self._run_on_step_thread(
            self.scheduler.load_cache_from_disk,
            cache_dir,
            replace=replace,
            protected_import=protected_import,
        )

    def save_cache_with_outcome(self, cache_dir: str, should_abort=None):
        """Save the prefix cache and return an operation-specific outcome.

        #1100 codex round 4 (#2): the export route must NOT read a cache-
        global ``_last_save_outcome`` field on the asyncio thread after the
        save future resolves — a concurrent save to ANOTHER destination
        (distinct per-destination lock, same underlying cache) could
        overwrite that field in the gap between the op and the read. Here the
        save AND the outcome capture run in ONE closure on the single mlx-step
        worker, so no other cache op can interleave; the outcome is returned
        as a value, not left on a shared field.
        """
        from .cache.protocol import SaveOutcome

        def _do():
            saved = self.scheduler.save_cache_to_disk(
                cache_dir, should_abort=should_abort
            )
            cache = getattr(self.scheduler, "memory_aware_cache", None)
            # ``is not None`` — a cache with 0 entries is falsy via ``__len__``,
            # so ``if cache`` would wrongly skip the outcome read.
            if cache is not None:
                outcome = getattr(
                    cache, "_last_save_outcome", "committed" if saved else "empty"
                )
            else:
                outcome = "committed" if saved else "empty"
            return SaveOutcome(outcome=outcome)

        return self._run_on_step_thread(_do)

    def load_cache_with_result(
        self, cache_dir: str, replace: bool = False, protected_import: bool = True
    ):
        """Load the prefix cache and return an operation-specific result.

        #1100 codex round 4 (#2): same rationale as ``save_cache_with_
        outcome`` — the load AND the loaded-byte capture run in ONE step-
        thread closure so the byte count returned is exactly this load's,
        never a value a concurrent load to another path clobbered.

        ``protected_import`` (#1111 codex r3): forwarded to the load; the
        result-returning path is used by the EXPLICIT HTTP import (#476), so it
        defaults True (pin loaded entries).
        """
        from .cache.protocol import LoadResult

        def _do():
            entries = self.scheduler.load_cache_from_disk(
                cache_dir, replace=replace, protected_import=protected_import
            )
            cache = getattr(self.scheduler, "memory_aware_cache", None)
            # ``is not None`` — an emptied cache is falsy via ``__len__``.
            bytes_loaded = (
                int(getattr(cache, "_last_load_bytes", 0)) if cache is not None else 0
            )
            return LoadResult(entries=entries, bytes_loaded=bytes_loaded)

        return self._run_on_step_thread(_do)

    def _release_model(self) -> None:
        """Release model ownership."""
        if self._owns_model and not self._closed:
            registry = get_registry()
            registry.release(self.model, self._engine_id)
            self._owns_model = False
            logger.debug(f"Engine {self._engine_id} released model ownership")

    def close(self) -> None:
        """
        Explicitly close the engine and release resources.

        This should be called when done using the engine, especially
        if you plan to create another engine with the same model.
        """
        if self._closed:
            return

        # Release model ownership BEFORE setting _closed
        # (_release_model checks not self._closed)
        if self._owns_model:
            registry = get_registry()
            registry.release(self.model, self._engine_id)
            self._owns_model = False
            logger.debug(f"Engine {self._engine_id} released model ownership")

        self._closed = True

        # Reset scheduler to clear BatchGenerator and all caches
        self.scheduler.deep_reset()

        # Clear output collectors
        for collector in self._output_collectors.values():
            collector.clear()
        self._output_collectors.clear()
        self._stream_states.clear()
        self._stream_buffers.clear()
        self._finished_events.clear()

        logger.debug(f"Engine {self._engine_id} closed")

    def __del__(self):
        """Cleanup on destruction."""
        try:
            # Finalizers can run while the registry lock is held.
            if getattr(self, "_owns_model", False) and not getattr(
                self, "_closed", False
            ):
                get_registry().release_from_finalizer(
                    self.model, self._engine_id, engine=self
                )
                self._owns_model = False
        except Exception:
            # Ignore errors during garbage collection
            pass

    @property
    def engine_id(self) -> str:
        """Get the engine ID."""
        return self._engine_id


class AsyncEngineCore:
    """
    Async context manager wrapper for EngineCore.

    Usage:
        async with AsyncEngineCore(model, tokenizer) as engine:
            request_id = await engine.add_request("Hello")
            async for output in engine.stream_outputs(request_id):
                print(output.new_text)
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: EngineConfig | None = None,
        *,
        executor: concurrent.futures.ThreadPoolExecutor | None = None,
    ):
        self.engine = EngineCore(model, tokenizer, config)
        self._executor = executor

    async def __aenter__(self) -> "AsyncEngineCore":
        await self.engine.start(executor=self._executor)
        return self

    async def __aexit__(self, *args) -> None:
        await self.engine.stop()

    def start(self) -> None:
        """Start engine (creates task in current loop)."""
        asyncio.create_task(self.engine.start())

    async def stop(self) -> None:
        """Stop the engine."""
        await self.engine.stop()

    async def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        **kwargs,
    ) -> str:
        """Add a request."""
        return await self.engine.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            **kwargs,
        )

    async def abort_request(
        self, request_id: str, *, error_kind: str | None = None
    ) -> bool:
        """Abort a request."""
        return await self.engine.abort_request(request_id, error_kind=error_kind)

    async def stream_outputs(
        self,
        request_id: str,
        timeout: float | None = None,
    ) -> AsyncIterator[RequestOutput]:
        """Stream outputs."""
        async for output in self.engine.stream_outputs(request_id, timeout):
            yield output

    async def generate(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        **kwargs,
    ) -> RequestOutput:
        """Generate complete response."""
        return await self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            **kwargs,
        )

    def get_stats(self) -> dict[str, Any]:
        """Get engine stats."""
        return self.engine.get_stats()

    def get_cache_stats(self) -> dict[str, Any] | None:
        """Get prefix cache statistics."""
        return self.engine.get_cache_stats()

    def clear_prefix_cache(self, *, reset_stats: bool = True) -> bool:
        """Clear reusable prefix KV state while keeping model weights loaded."""
        return self.engine.clear_prefix_cache(reset_stats=reset_stats)

    def retain_prefix_cache(self, keep_recent: int) -> dict[str, int]:
        """Forward partial prefix release to the model worker."""
        return self.engine.retain_prefix_cache(keep_recent)

    def save_cache_to_disk(self, cache_dir: str, should_abort=None) -> bool:
        """Save prefix cache to disk."""
        return self.engine.save_cache_to_disk(cache_dir, should_abort=should_abort)

    def load_cache_from_disk(
        self, cache_dir: str, replace: bool = False, protected_import: bool = True
    ) -> int:
        """Load prefix cache from disk."""
        return self.engine.load_cache_from_disk(
            cache_dir, replace=replace, protected_import=protected_import
        )

    def save_cache_with_outcome(self, cache_dir: str, should_abort=None):
        """Forward the outcome-returning save (#1100 codex round 4 #2)."""
        return self.engine.save_cache_with_outcome(cache_dir, should_abort=should_abort)

    def load_cache_with_result(
        self, cache_dir: str, replace: bool = False, protected_import: bool = True
    ):
        """Forward the result-returning load (#1100 codex round 4 #2)."""
        return self.engine.load_cache_with_result(
            cache_dir, replace=replace, protected_import=protected_import
        )
