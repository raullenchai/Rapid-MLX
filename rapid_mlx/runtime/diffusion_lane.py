"""Diffusion lane — discrete text-diffusion inference engine.

Wraps mlx-vlm 0.6.3's ``stream_diffusion_generate`` so DiffusionGemma
(and any future block-diffusion text model in the same family) can ride
the same ``BaseEngine`` contract as ``BatchedEngine`` does for AR LLMs.

Why a separate engine — not a path inside ``BatchedEngine``
-----------------------------------------------------------
DiffusionGemma denoises a fixed-size canvas (default 256 tokens) for K
steps and emits the whole block at once, then slides the window. This
is incompatible with the auto-regressive scheduler in three ways:

  * No per-token logits stream — emission is block-granular.
  * No KV cache mutation per token — the canvas is overwritten in
    place.
  * Spec-decode + DFlash are silently meaningless (no draft tokens to
    verify when the whole block lands at once).

So we route at the ``modality`` boundary in ``server.load_model``: a
``modality="text-diffusion"`` alias instantiates ``DiffusionEngine``
here instead of ``BatchedEngine``. Everything downstream of the
``_engine`` slot in ``server.py`` is blind to the difference because
``DiffusionEngine`` implements the same ``BaseEngine`` interface.

Dependency
----------
mlx-vlm >= 0.6.3, which contains Blaizzy/mlx-vlm#1347 (Gemma 4 DLM
model files) and #1348 (long-context prefill fix). Verified locally
2026-06-10. The pyproject pin floor is bumped to ``>=0.6.3`` so a
fresh ``pip install rapid-mlx`` lands a build that has the
``mlx_vlm.models.diffusion_gemma`` package on disk.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import re
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from ..engine.base import BaseEngine, GenerationOutput
from ..model_aliases import resolve_profile
from ..prompt_tokenization import encode_prompt

logger = logging.getLogger(__name__)


# Bumped when the wire format we expose to ``routes/chat.py`` changes
# (e.g. block-vs-token deltas, finish_reason semantics).
DIFFUSION_LANE_VERSION = "0.1-wired"


# DiffusionGemma's chat template wraps the assistant response in
# ``<|channel>NAME\n…<channel|>`` blocks. ``<|channel>`` (id 100) and
# ``<channel|>`` (id 101) are TRUE special tokens, so passing them
# through mlx-vlm's detokenizer with ``skip_special_token_ids`` set
# (which we do — same construction as ``mlx_vlm/server/generation.py``)
# decodes them as empty strings. That strips the angle-bracket markers
# but leaves the channel NAME — literally ``thought`` or ``final``
# followed by a newline — as plain text at the boundary, leaking into
# the first SSE chunk the client sees.
#
# Empirically (15-prompt quality probe on diffusiongemma-26B-A4B-it-4bit,
# 2026-06-11) the leak fires when a prompt asks the model to show its
# reasoning — the model emits the ``thought`` channel header and writes
# the entire response inside it without ever opening a ``final`` channel.
# Older one-shot cases also leaked the prefix on translation tasks.
#
# This regex strips a leading ``thought\n`` or ``final\n`` channel
# header from the FIRST non-empty block emitted per request. Mid-stream
# channel switches (model alternates ``thought`` → ``final`` in one
# response) are rare in this model and would require a stateful
# parser; the leading-strip handles every case observed in v0.7.2.
_LEAKED_CHANNEL_HEADER_RE = re.compile(r"^(?:thought|final)\n")


def _strip_leading_channel_header(text: str) -> str:
    """Remove a leading ``thought\\n`` / ``final\\n`` channel header.

    Returns ``text`` unchanged when no header is present, so this is a
    no-op for the vast majority of blocks. Idempotent on already-clean
    input.
    """

    return _LEAKED_CHANNEL_HEADER_RE.sub("", text, count=1)


# Sentinel pushed onto the streaming queue to signal end of generation.
# Plain string to keep the queue homogeneous-ish; the consumer checks
# ``is`` identity, so the value is irrelevant.
_STREAM_DONE = object()


# Tool-call parsers DiffusionEngine can surface. Each entry maps the
# parser name (as it appears in ``AliasProfile.tool_call_parser``) to
# the inline wire markers that must NOT be filtered by mlx-vlm's
# ``skip_special_token_ids`` set — otherwise the parser never sees the
# call invocations and the request degrades to plain prose.
#
# The map is the SSOT for both:
#   - ``supports_tool_calls`` gating in ``__init__``
#   - ``build_prompt`` gating on whether to forward ``tools=`` to the
#     chat template (only when the active parser is known to handle
#     them — diffusion models without a parser would otherwise hit a
#     ``TypeError`` on tokenizers whose ``apply_chat_template`` doesn't
#     accept the kwarg)
#   - the ``_build_skip_special_token_ids`` carve-out below
_GEMMA4_WIRE_MARKERS: tuple[str, ...] = (
    "<|tool_call>",
    "<tool_call|>",
    '<|"|>',
    "<|tool>",
    "<tool|>",
)
_TOOL_PARSER_MARKERS: dict[str, tuple[str, ...]] = {
    "gemma4": _GEMMA4_WIRE_MARKERS,
}
_SUPPORTED_TOOL_CALL_PARSERS: frozenset[str] = frozenset(_TOOL_PARSER_MARKERS)


def _normalize_stops(value: Any) -> list[str]:
    """Accept the OpenAI ``stop`` shape: ``None``, a string, or a list
    of strings. Return a non-empty-string list; empty input → ``[]``.

    Empty strings would match everywhere — silently dropped.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [s for s in value if isinstance(s, str) and s]
    return []


def _earliest_stop_index(text: str, stops: list[str]) -> int:
    """Return the earliest index at which ANY stop sequence begins in
    ``text``, or -1 if none match. O(len(text) * len(stops)) which is
    fine for the small input shapes we see (chunk lengths < 4 KB,
    stop lists <= 4 entries).
    """
    best = -1
    for s in stops:
        idx = text.find(s)
        if idx != -1 and (best == -1 or idx < best):
            best = idx
    return best


def _break_mlx_vlm_eos_token_id_aliasing(model: Any, processor: Any) -> None:
    """Break a list-aliasing bug in mlx-vlm 0.6.x that causes
    ``stream_diffusion_generate`` to leak GBs of process RSS per
    request after request ~22 (issue #698, RCA finalised here).

    Root cause (Blaizzy/mlx-vlm upstream, vendored at
    ``site-packages/mlx_vlm/utils.py``):

      * ``load_processor`` constructs a ``StoppingCriteria`` from
        ``tokenizer.eos_token_id``. ``StoppingCriteria.__init__``
        STORES the list by reference, not by copy
        (utils.py:1890 ``self.eos_token_ids = eos_token_ids``).
      * ``model.config.generation_config["eos_token_id"]`` is the
        SAME list object that ``tokenizer.eos_token_id`` was built
        from (HuggingFace loader path), so we end up with a triple
        alias:
            stopping_criteria.eos_token_ids
            is generation_config["eos_token_id"]
            is tokenizer.eos_token_id     # for some checkpoints
      * Every call to ``stream_diffusion_generate`` does
        ``tokenizer.stopping_criteria.add_eos_token_ids(
        generation_config["eos_token_id"])`` (diffusion.py:615).
      * ``add_eos_token_ids`` extends ``self.eos_token_ids`` with
        the items in ``new_eos_token_ids`` — but the two are the
        SAME list, so it extends a list with itself, doubling its
        length on every request.

    We measured this directly: ``len(eos_token_ids)`` goes
    3 → 6 → 12 → 24 → 48 … on the first 4 calls. After 22 requests
    the list crosses 12 M ints (~3 GB Python heap), which is
    exactly the +200, +500, +700, +1500, +3800 MB / request
    explosion we see in the in-process probe AND in the production
    soak. ``mx.metal.get_active_memory()`` stays flat the whole
    time — the leak is pure Python heap, which is why
    ``gc.collect()`` and ``mx.clear_cache()`` made zero difference
    (the list is reachable; no cycle to break).

    Fix: copy both lists once, at engine-load time. Aliasing is
    now broken — subsequent ``add_eos_token_ids(generation_config
    ["eos_token_id"])`` calls extend our private list with the
    items of the (also now-private) generation_config list, so the
    growth becomes linear at ~3 ints/request (~24 KB after 1000
    requests, indistinguishable from noise) instead of doubling.

    An upstream fix should land in mlx-vlm itself (change line
    1890 to ``self.eos_token_ids = list(eos_token_ids)``); when
    rapid-mlx's mlx-vlm floor moves past the fixed release this
    workaround can be deleted.
    """
    try:
        tokenizer = getattr(processor, "tokenizer", processor)
        criteria = getattr(tokenizer, "stopping_criteria", None)
        if criteria is not None and isinstance(criteria.eos_token_ids, list):
            criteria.eos_token_ids = list(criteria.eos_token_ids)
        gen_cfg = getattr(getattr(model, "config", None), "generation_config", None)
        # ``generation_config`` is a dict on Gemma 4 (Blaizzy ports use a
        # raw dict, not the transformers GenerationConfig object). Guard
        # generically so we don't blow up on a checkpoint that ships it
        # as None or as a class instance.
        if isinstance(gen_cfg, dict):
            eos = gen_cfg.get("eos_token_id")
            if isinstance(eos, list):
                gen_cfg["eos_token_id"] = list(eos)
    except BaseException:  # noqa: BLE001
        # The workaround is defensive — if the structure ever
        # changes upstream and our attribute walk fails, log nothing
        # and let load continue. The worst case is the old leak
        # behaviour comes back, NOT a crashed load.
        logger.exception(
            "DiffusionEngine: failed to break mlx-vlm eos_token_id aliasing; "
            "the leak workaround for issue #698 is now inactive. "
            "Continuing load anyway — model will still work."
        )


@dataclass(frozen=True)
class DiffusionGenerationConfig:
    """Sampling / decoding knobs for the diffusion lane.

    Holds the subset of mlx-vlm's diffusion-generator parameters that
    the engine forwards to ``stream_diffusion_generate``. The route
    layer translates the OpenAI schema → this dataclass at the
    dispatch boundary so the engine never sees ``ChatCompletionRequest``
    directly.

    API surface (v0): ``temperature`` is the only knob threaded from
    /v1/* requests today. ``diffusion_steps``, ``diffusion_sampler``,
    and ``prefill_step_size`` are NOT declared on the OpenAI
    request models so they cannot be overridden per-request via
    /v1/chat/completions or /v1/completions — Pydantic silently drops
    extra fields. mlx-vlm's own defaults (entropy-bound sampler,
    48 denoise steps for DiffusionGemma) are used instead. The
    kwargs are still honoured for direct programmatic callers
    (``engine.stream_chat(..., diffusion_steps=24)``) and for the
    operator-tuned ``prefill_step_size`` which flows from
    SchedulerConfig at engine construction. A future PR can declare
    them on the request models if user-facing tuning is needed
    (codex round 10 [P2]).
    """

    # Per-block denoising steps. ``None`` → use the model's own
    # generation_config default (mlx-vlm: 48 for DiffusionGemma).
    diffusion_steps: int | None = None
    # Temperature applied at the per-token argmax inside the denoiser.
    # 0.0 = greedy; matches the AR lane's convention.
    temperature: float = 0.0
    # Sampler family. Currently mlx-vlm 0.6.3 only ships
    # ``entropy-bound``; ``confidence-threshold`` exists in code but
    # the only canvas_length-driven config DiffusionGemma uses points
    # at the entropy-bound sampler. Surface the knob anyway so callers
    # can switch when mlx-vlm extends it.
    diffusion_sampler: str = "entropy-bound"
    # Long-context chunked-prefill size (mlx-vlm
    # ``prefill_step_size``). ``None`` → run the prefill as one
    # monolithic forward pass (mlx-vlm default). Set on long-context
    # workloads to bound peak Metal allocation per step — without it
    # the diffusion lane OOMs on 30k+ prompts (codex round 5 [P2]).
    prefill_step_size: int | None = None
    # True when the originating request included a ``tools`` array
    # AND the engine reports ``supports_tool_calls=True``. Gates the
    # per-request tool-call marker carve-out in
    # ``_build_skip_special_token_ids`` so plain non-tool chats
    # continue to filter every entry of ``all_special_ids`` —
    # otherwise a model that spontaneously sampled a ``<|tool_call>``
    # token (rare with temp=0.0 but possible at higher temperatures)
    # would leak the raw marker into the client's content stream
    # without any parser to interpret it (codex r2 BLOCKING #1).
    has_tools: bool = False


class DiffusionEngine(BaseEngine):
    """``BaseEngine`` adapter over mlx-vlm's diffusion-text generator.

    Single-batch only — mlx-vlm's diffusion code path raises on
    ``input_ids.shape[0] > 1``. The route layer rejects ``n > 1`` and
    structured-output flags before the engine sees them.

    Threading model: ``stream_diffusion_generate`` is a synchronous
    generator that occupies the GPU for a non-trivial slice (block of
    256 tokens × K denoising steps). We push it onto a worker thread
    and drain into an ``asyncio.Queue`` so the event loop stays
    responsive. One thread per active request — DiffusionGemma is
    batch-1 only, so concurrent requests sit in admission queue at
    the route layer, not here.
    """

    # ``supports_tool_calls`` is an *instance* attribute set in
    # ``__init__`` based on the resolved alias profile — only aliases
    # whose ``tool_call_parser`` is set to a parser this engine can
    # surface (currently just ``"gemma4"``) opt in. Aliases without a
    # parser (e.g. a hypothetical future diffusion text model whose
    # template lacks tool-call markers) keep ``supports_tool_calls =
    # False`` so the route's ``_engine_opts_out_of_tools`` gate
    # 422s ``tool_choice="required"`` upfront instead of running a
    # full canvas generation that will never surface ``tool_calls``.
    # Class-level default is False so callers without a profile
    # (programmatic, no alias entry) stay on the conservative side.
    supports_tool_calls: bool = False
    is_text_diffusion = True

    def __init__(
        self,
        model_name: str,
        max_tokens: int = 4096,
        scheduler_config: Any = None,
    ) -> None:
        self._model_name = model_name
        self._max_tokens = max_tokens
        self._scheduler_config = scheduler_config
        self._model: Any = None
        self._processor: Any = None
        self._loaded = False
        self._load_error: BaseException | None = None
        # Resolve alias profile so the engine can branch on per-alias
        # routing knobs (e.g. ``tool_call_parser="gemma4"`` opts the
        # detokenize path into preserving tool-call wire markers so
        # routes/chat.py can extract structured ``tool_calls`` from
        # the canvas text). ``resolve_profile`` accepts both alias
        # names and bare HF paths via its reverse-index; returns None
        # only for HF paths not referenced by any alias entry, in
        # which case the engine falls back to the no-tool default.
        self._profile = resolve_profile(model_name)
        # Instance-level capability gate (codex r1 BLOCKING #2). Only
        # opt in to tool calling when the resolved profile names a
        # parser this engine can surface. Aliases without a parser
        # (and bare HF paths with no matching alias) stay False so
        # the route's ``_engine_opts_out_of_tools`` gate fires.
        self.supports_tool_calls = bool(
            self._profile is not None
            and self._profile.tool_call_parser in _SUPPORTED_TOOL_CALL_PARSERS
        )
        # Admission control mirrors BatchedEngine.check_admission —
        # reservations counter under a lock, BackpressureError raised
        # when the configured ``max_concurrent_requests`` is reached.
        # The diffusion lane is batch-1 only at the GPU layer, but we
        # still let operators tune the cap because queued requests
        # waiting on ``_generation_lock`` are valid load to admit (the
        # asyncio lock serializes cooperatively without burning the
        # event loop). codex round 2 [P2]: routes/chat.py's
        # ``_check_admission_or_503`` was silently no-op'ing for this
        # lane because the methods did not exist; concurrent local
        # requests piled up behind the generation lock instead of
        # returning the documented 503/Retry-After at the cap.
        self._admission_lock = threading.Lock()
        self._admission_reservations = 0
        # ``_worker_stuck`` is flipped when ``_stream_prompt_raw``'s
        # ``done_event.wait`` ceiling fires — i.e. the worker did not
        # observe cancel within the 30 s drain window. Once set, every
        # subsequent ``check_admission`` raises so the operator's
        # health-check + restart catches the wedge instead of routing
        # new requests onto an engine whose GPU is still consuming the
        # abandoned job (codex round 7 [P2]).
        self._worker_stuck: bool = False
        # Per-engine lock — DiffusionGemma is single-batch only, so we
        # serialize the generator at the engine level rather than rely
        # on the route admission queue. Two concurrent
        # ``stream_diffusion_generate`` calls against the same model
        # corrupt each other's canvas state.
        #
        # ``asyncio.Lock`` (NOT ``threading.Lock``): ``stream_chat`` is
        # an async generator that ``await``s between block-complete
        # chunks. A ``threading.Lock`` acquired on the event-loop
        # thread by a second concurrent request would block that
        # thread until the first request released — but the first
        # request can't release because the event loop it needs to
        # advance is the very thread now blocked on ``acquire()``.
        # That is a textbook async deadlock. The asyncio lock yields
        # the loop instead, so the first request can finish draining
        # its queue and release.
        self._generation_lock = asyncio.Lock()

        # Persistent GPU worker thread: owns model loading AND every
        # GPU op. Required because mlx's per-stream binding is
        # thread-local — weights loaded on thread A can't be
        # mx.eval'd from thread B without crashing with
        # ``RuntimeError: There is no Stream(gpu, 0) in current
        # thread``. mlx-vlm's own server uses the same pattern (one
        # ``ResponseGenerator._thread`` that loads + runs in one
        # place; see mlx_vlm/server/generation.py:894).
        #
        # Job protocol: callers push a ``(prompt, max_tokens, cfg,
        # out_queue)`` tuple onto ``_jobs``; the worker either
        # streams ``GenerationOutput`` chunks back via ``out_queue``
        # (terminated by ``_STREAM_DONE``) or pushes the exception
        # on failure. Push ``None`` to request shutdown.
        self._jobs: queue.Queue[Any] = queue.Queue()
        self._ready = threading.Event()
        self._stop = False
        # codex round 11 [P2]: the worker is NOT started in __init__
        # any more. Plain construction must not kick off an
        # mlx-vlm load — that breaks contract tests that instantiate
        # the engine without ever calling start(), and would crash
        # under CI environments without usable Metal. The worker is
        # started on the first call to start() / _load_blocking(),
        # gated by _start_worker_once. check_admission() does NOT
        # start the worker — admission only ever runs AFTER
        # server.load_model() has synchronously called
        # _load_blocking() (server.py routes admission via the
        # routes layer, which runs after lifespan startup).
        # codex pr_validate r7 BLOCKING #1: an earlier version of
        # this comment listed check_admission() as a lazy-start
        # trigger; that was aspirational, not implemented. The
        # current order is enforced by server.load_model:
        #   load_model() → DiffusionEngine(...) → _load_blocking()
        #   → start() (via lifespan) → routes accept requests
        #   → check_admission()
        # so admission can rely on the worker being up.
        self._worker: threading.Thread | None = None
        self._worker_start_lock = threading.Lock()
        # The worker installs this each time it pulls a job from
        # the queue and clears it in the matching ``finally``. ``stop()``
        # reads it to signal cancellation on an in-flight job — without
        # this, ``stop()`` pushes a sentinel that sits behind the active
        # generator until ``max_tokens`` finishes (codex pr_validate r5
        # BLOCKING). Plain attribute (not a property): the worker thread
        # and the asyncio thread both touch it under the discipline
        # ``worker writes None→event→None``, ``stop`` reads-and-uses; a
        # racy concurrent read returning a stale event is harmless (we
        # just signal an already-finished cancel_event).
        self._active_cancel: threading.Event | None = None
        # Public streaming request identity -> the existing per-job cancel
        # event. The registry does not introduce a second cancellation
        # mechanism; it only makes the worker's established event addressable
        # through the shared /v1/requests/{id}/cancel contract.
        self._request_cancels: dict[str, threading.Event] = {}
        self._request_cancels_lock = threading.Lock()

    # ------------------------------------------------------------------
    # BaseEngine — required properties
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_mllm(self) -> bool:
        # DiffusionGemma technically inherits the Gemma 4 multimodal
        # processor, but v0 of this engine routes text-only — vision
        # inputs raise at chat() time. Reporting ``False`` keeps the
        # route's text-only prompt path wired.
        return False

    @property
    def tokenizer(self) -> Any:
        self._ensure_loaded()
        return self._processor.tokenizer

    # ------------------------------------------------------------------
    # BaseEngine — lifecycle
    # ------------------------------------------------------------------

    def _start_worker_once(self) -> None:
        """Spin up the worker thread on demand. Idempotent under
        concurrent callers (the lock guards the start invariant).

        codex pr_validate r10 BLOCKING #1: a worker that died during
        the load sequence (mlx-vlm import failure, Metal device
        unavailable, block-family mismatch — all paths inside
        ``_worker_loop`` that set ``_load_error`` and return without
        ever reaching the job loop) left ``_worker`` non-None and
        dead. Subsequent ``start()`` / ``_load_blocking()`` calls
        saw a non-None worker and refused to spawn a replacement,
        so the engine was permanently stuck reporting the original
        load error. Detect dead workers here and reset the
        bookkeeping (including the ready / load_error pair) so a
        retry can actually attempt a fresh load.
        """
        with self._worker_start_lock:
            if self._worker is not None and not self._worker.is_alive():
                # Dead worker (failed load or already-exited shutdown).
                # Reset the load-cycle state so a retry can succeed.
                self._worker = None
                self._ready = threading.Event()
                self._load_error = None
                self._loaded = False
                self._stop = False
            if self._worker is not None:
                return
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="rapid-mlx-diffusion-worker",
                daemon=True,
            )
            self._worker.start()

    async def start(self) -> None:
        # Block the asyncio loop while the worker initialises the
        # model on its own thread. Load takes ~2-3 s on M3 Ultra, well
        # under the lifespan startup budget.
        self._start_worker_once()
        await asyncio.to_thread(self._wait_until_ready)

    async def stop(self) -> None:
        self._stop = True
        # codex pr_validate r5 BLOCKING: a sentinel alone does NOT
        # unblock an in-flight ``_run_generator`` — it sits behind
        # the active job in the queue. Signal the live cancel event
        # FIRST so the worker breaks out of mlx-vlm's
        # ``stream_diffusion_generate`` at the next per-chunk
        # cancel-check, then push the sentinel for the parked-on-
        # queue.get() case. The handle is published by the worker's
        # job-pull block; a None read here just means no job is
        # active right now (also fine).
        active = self._active_cancel
        if active is not None:
            active.set()
        with self._request_cancels_lock:
            for cancel_event in self._request_cancels.values():
                cancel_event.set()
        self._jobs.put(None)
        # mlx-vlm loads weights into mx.array buffers backed by the
        # MTL allocator. Clearing references is enough for the next
        # serve cycle to repopulate — there is no explicit ``unload``
        # in mlx-vlm 0.6.3. We MUST wait for the worker to actually
        # exit before nulling ``_model`` / ``_processor`` — clearing
        # while the worker is still inside an mx.eval can crash the
        # GPU op mid-iteration (codex pr_validate r5 BLOCKING). The
        # 30s ceiling matches ``_stream_prompt_raw``'s drain budget
        # so a wedged worker doesn't block lifespan shutdown forever;
        # if it expires, leave the model refs intact so GC reclaims
        # them after the (orphaned) worker eventually returns.
        if self._worker is not None:
            await asyncio.to_thread(self._worker.join, 30.0)
            if self._worker.is_alive():
                logger.warning(
                    "DiffusionEngine.stop(): worker did not exit "
                    "within 30s; leaving model refs to GC after "
                    "worker drain to avoid clearing under live "
                    "mx.eval."
                )
                # NOTE: do NOT reset ``_worker`` / ``_ready`` / ``_stop``
                # here — an orphaned worker still owns the GPU stream.
                # Restarts in this state would race on shared state.
                return
        # codex pr_validate r6 NIT: a clean shutdown MUST reset the
        # worker bookkeeping so a subsequent ``start()`` /
        # ``_load_blocking()`` can spin up a fresh worker. Without
        # this reset, ``_start_worker_once`` saw ``_worker is not
        # None`` and refused to spawn — restart silently no-op'd
        # while the engine remained ``_loaded = False``. Lifespan
        # restart isn't on the current dispatch path, but contract
        # callers (the test suite, and any future operator-triggered
        # reload route) deserve a working restart.
        #
        # codex pr_validate r8 BLOCKING #2: we MUST also drain the
        # job queue here. ``stop()`` always pushes a ``None``
        # sentinel, and if the worker happened to exit on its
        # ``while not self._stop`` check (e.g. between jobs) BEFORE
        # consuming the sentinel, the stale ``None`` sits in
        # ``_jobs``. On the next ``_load_blocking()`` the fresh
        # worker picks it up on its very first iteration and
        # returns at line ~496 (``if job is None: return``), so the
        # engine reports loaded but the worker is dead.
        # ``Queue.queue.clear()`` is the only API for unconditional
        # purge — ``get_nowait`` would also work but loops.
        # codex r8 NIT #1: reset ALL request-scoped poison flags
        # (``_load_error``, ``_worker_stuck``, admission counter).
        # A transient load failure or stuck-worker episode would
        # otherwise keep the restarted engine permanently 503-ing
        # at admission or raising the cached load_error.
        self._model = None
        self._processor = None
        self._loaded = False
        self._worker = None
        self._ready = threading.Event()
        self._stop = False
        self._active_cancel = None
        with self._request_cancels_lock:
            self._request_cancels.clear()
        self._load_error = None
        self._worker_stuck = False
        with self._admission_lock:
            self._admission_reservations = 0
        with self._jobs.mutex:
            self._jobs.queue.clear()

    # ------------------------------------------------------------------
    # BaseEngine — admission control
    # ------------------------------------------------------------------

    async def abort_request(self, request_id: str) -> bool:
        """Signal the diffusion worker job addressed by its public ID."""

        with self._request_cancels_lock:
            cancel_event = self._request_cancels.get(request_id)
            if cancel_event is None:
                return False
            cancel_event.set()
            return True

    def check_admission(self) -> None:
        """Atomic admission gate; reserves a slot on success or raises
        ``BackpressureError`` at the cap. Mirrors
        ``BatchedEngine.check_admission`` so ``routes/chat.py``'s
        ``_check_admission_or_503`` returns a clean 503 + Retry-After
        for the diffusion lane instead of silently no-op'ing (codex
        round 2 [P2]).

        Cap source: the ``SchedulerConfig.max_concurrent_requests``
        passed at engine construction (server.load_model wires it
        through). When no config is provided (test stubs,
        programmatic callers), the dataclass default applies.
        """
        from ..scheduler import BackpressureError, SchedulerConfig

        # Stuck-worker short-circuit — refuse new work while the
        # previous job's drain is still pending. Routing requests onto
        # a wedged engine would let them queue behind GPU work that
        # the lock was meant to exclude (codex round 7 [P2]). Issue
        # #644: the worker self-heals via ``_worker_loop``'s finally
        # block once the long ``mx.eval`` actually returns, so the
        # caller doesn't need to restart — a transient client of the
        # stuck window just gets 503 + Retry-After until the worker
        # drains. The flag is therefore named for what it observes
        # (the in-flight drain hasn't completed) rather than for a
        # permanent state.
        if self._worker_stuck:
            raise BackpressureError(
                "DiffusionEngine worker drain still pending after a "
                "previous job exceeded the 30 s cancel ceiling. "
                "Engine self-heals once the worker finishes its "
                "current block — retry shortly."
            )
        sc = self._scheduler_config
        if sc is None:
            sc = SchedulerConfig()
        cap = getattr(sc, "max_concurrent_requests", None)
        if cap is None or cap <= 0:
            return
        with self._admission_lock:
            if self._admission_reservations >= cap:
                raise BackpressureError(
                    f"max_concurrent_requests={cap} reached "
                    f"(currently {self._admission_reservations} in-flight)"
                )
            self._admission_reservations += 1

    def release_admission_reservation(self) -> None:
        """Release a slot reserved by ``check_admission``. Idempotent
        below zero so a stray double release does not corrupt the
        cap accounting (matches BatchedEngine behavior)."""
        with self._admission_lock:
            if self._admission_reservations > 0:
                self._admission_reservations -= 1

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            if self._load_error is not None:
                raise self._load_error
            raise RuntimeError("DiffusionEngine not loaded — call start() first")

    def _wait_until_ready(self, timeout: float | None = None) -> None:
        """Block until the worker thread reports model-load done.

        Surfaces the load exception if one occurred so the calling
        ``await start()`` raises with the original cause.
        """
        if not self._ready.wait(timeout):
            raise RuntimeError("Timed out waiting for DiffusionEngine model load")
        if self._load_error is not None:
            raise self._load_error

    def _load_blocking(self) -> None:
        """Public-named helper retained from the skeleton PR. Callers
        in ``server.py`` invoke this synchronously at startup; the
        persistent worker is started here (the constructor no longer
        does that — codex round 11 [P2]) and we then wait for its
        ready signal."""
        self._start_worker_once()
        self._wait_until_ready()

    def _worker_loop(self) -> None:
        """GPU worker — owns model load AND every diffusion call.

        Step 1: load model. Once loaded, set ``_ready`` so
        ``_wait_until_ready`` returns.
        Step 2: pump jobs until ``_stop`` flips or sentinel arrives.

        Every failure path BEFORE ``self._ready.set()`` MUST surface
        through ``self._load_error`` and then ``self._ready.set()`` —
        otherwise ``_load_blocking()`` / ``start()`` waits forever
        (codex round 5 [P2]). The original code only caught
        ``ImportError`` on the upstream module imports; a Metal
        runtime error during ``import mlx.core`` or a non-Import
        exception from ``mlx_vlm.generate.diffusion`` would silently
        kill the worker before any startup signal.
        """
        try:
            import mlx.core as mx

            # ``is_diffusion_model`` is present in mlx-vlm 0.7.2, which is the
            # ONLY version this runtime supports: rapid-mlx pins
            # ``mlx-vlm==0.7.2`` in every vision extra (pyproject.toml), the
            # doctor gate enforces it, and ``models/mllm.py``
            # ``VALIDATED_MLX_VLM_VERSION`` hard-refuses any other installed
            # version at import. So an unconditional import here is safe by
            # the runtime's own contract, and no ``diffusion_generation_family``
            # fallback is needed (or wanted — that shim is the brittle API this
            # lane is moving off of).
            from mlx_vlm.generate.diffusion import (
                is_diffusion_model,
            )
            from mlx_vlm.utils import load

            from ..utils.model_file_guard import load_vlm_with_policy
        except BaseException as e:  # noqa: BLE001 — propagate to caller
            from .optional_runtime import optional_extra_install_hint

            self._load_error = RuntimeError(
                "DiffusionEngine failed to import its mlx / mlx-vlm "
                "dependencies. " + optional_extra_install_hint("vision") + ". "
                f"Underlying error: {e}"
            )
            self._ready.set()
            return

        try:
            logger.info(f"Loading DiffusionEngine model: {self._model_name}")
            model, processor = load_vlm_with_policy(self._model_name, loader=load)
            # The qualified mlx-vlm 0.7.2 routes diffusion detection through
            # ``is_diffusion_model`` (the deprecated
            # ``diffusion_generation_family`` now returns a generic
            # ``"diffusion"`` and never the block-canvas family name this
            # lane used to match). Gate on the modern predicate AND the
            # block-canvas capability trait this lane actually serves.
            # ``is_diffusion_model`` alone is a generic text-diffusion
            # predicate (True for any ``language_model.generate`` +
            # ``canvas_length``/``mask_token_id`` checkpoint) — it would
            # admit e.g. a masked-LM diffusion model. DiffusionEngine is
            # built for the DiffusionGemma block-canvas family only, whose
            # engine-driven denoising loop operates on ``config.canvas_length``
            # (the same trait mlx-vlm's shared engine gates its canvas
            # streaming on). So require BOTH: a diffusion model AND the
            # block-canvas canvas trait.
            config = getattr(model, "config", None)
            is_block_canvas = getattr(config, "canvas_length", None) is not None
            is_diffusion = is_diffusion_model(model)
            if not (is_diffusion and is_block_canvas):
                raise RuntimeError(
                    f"{self._model_name!r} is not a block-diffusion model "
                    f"(is_diffusion_model={is_diffusion}, canvas_length="
                    f"{getattr(config, 'canvas_length', None)!r}). "
                    "DiffusionEngine only supports DiffusionGemma-family "
                    "block-canvas checkpoints."
                )
            _break_mlx_vlm_eos_token_id_aliasing(model, processor)
            self._model = model
            self._processor = processor
            self._loaded = True
        except BaseException as e:  # noqa: BLE001 — propagate to caller
            self._load_error = e
            self._ready.set()
            return

        # Pre-bind the GPU stream on THIS thread so the diffusion
        # generator's internal ``mx.eval`` calls have a valid default
        # to dispatch to. Once set here, it persists for the lifetime
        # of the worker — every job below inherits the same binding.
        # Any failure here also has to flip ``_ready`` so the lifespan
        # startup doesn't deadlock on a partially-loaded worker.
        try:
            worker_stream = mx.default_stream(mx.default_device())
            mx.set_default_stream(worker_stream)
        except BaseException as e:  # noqa: BLE001 — propagate to caller
            self._load_error = e
            self._ready.set()
            return
        self._ready.set()

        # Job loop.
        while not self._stop:
            job = self._jobs.get()
            if job is None:
                return
            prompt, max_tokens, cfg, out_q, cancel_event, done_event = job
            # Publish the in-flight cancel handle BEFORE we start
            # consuming GPU so ``stop()`` (called from the lifespan
            # shutdown coroutine) can signal cancellation immediately
            # instead of pushing a sentinel that sits behind a
            # multi-block diffusion run (codex pr_validate r5 BLOCKING).
            self._active_cancel = cancel_event
            try:
                # Fast-skip jobs that were cancelled BEFORE we picked
                # them up. Without this, a request whose coroutine was
                # cancelled while still queued behind a slower job
                # would still cost a full prefill + first-block of GPU
                # the moment we got around to it (codex round 6 [P2]).
                if cancel_event.is_set():
                    continue
                self._run_generator(prompt, max_tokens, cfg, out_q, cancel_event)
            except BaseException as e:  # noqa: BLE001 — surface to caller
                out_q.put(e)
            finally:
                self._active_cancel = None
                out_q.put(_STREAM_DONE)
                # ``done_event`` lets the request-side coroutine know
                # the worker has fully released this job's resources
                # so it can release the engine-level generation lock.
                # codex round 6 [P2]: without this, releasing the lock
                # on the consumer's exit (before the worker observed
                # cancel_event mid-block) head-of-line-blocked the
                # next queued request behind abandoned GPU work.
                done_event.set()
                # Self-heal: if a prior consumer hit the drain-ceiling
                # while this worker was mid-``mx.eval`` on a long
                # diffusion block (mlx-vlm yields drafts only when
                # ``diffusion_show_unmasking`` is set — default False —
                # so the per-iteration cancel check inside
                # ``_run_generator`` can be blocked in C for the whole
                # 32-step denoising loop), the engine was marked
                # unhealthy. The worker has now drained that job
                # (this very ``finally`` block ran), so the wedge is
                # gone. Clear the flag so subsequent admissions
                # succeed without a process restart (issue #644).
                #
                # Truly-wedged scenarios (real GPU hang, deadlocked
                # mx.eval) never reach this finally — the worker
                # thread is still blocked in C. So self-heal is safe:
                # we only clear when we have proof of recovery.
                if self._worker_stuck:
                    self._worker_stuck = False
                    logger.info(
                        "DiffusionEngine worker drained — clearing "
                        "stuck flag, engine healthy again"
                    )

    # ------------------------------------------------------------------
    # BaseEngine — prompt / token helpers used by the route layer
    # ------------------------------------------------------------------

    def build_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        enable_thinking: bool | None = None,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        chat_template_kwargs: dict | None = None,
    ) -> str:
        self._ensure_loaded()
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        if continue_final_message:
            template_kwargs["continue_final_message"] = True
        # Only forward ``tools`` to the chat template when the active
        # alias declares a tool parser this engine can actually surface
        # (codex r1 BLOCKING #1). Tokenizers whose ``apply_chat_template``
        # doesn't accept a ``tools=`` kwarg would otherwise raise
        # ``TypeError`` and turn a Big-AGI / BCG chat request that
        # incidentally attached a ``tools`` list into a 500.
        if tools and self.supports_tool_calls:
            template_kwargs["tools"] = tools
        elif tools and not self.supports_tool_calls:
            # Frontends attach ``tools`` opportunistically (Big-AGI,
            # BCG, raw OpenAI clients) without knowing whether the
            # active model surfaces parsed calls. Pre-r5 we silently
            # dropped the array — operators only learned about it when
            # the model produced a plain-prose answer to what looked
            # like a tool request. Log a one-line WARNING so the drop
            # is at least visible in ``rapid-mlx logs``.
            logger.warning(
                "DiffusionEngine: dropping %d tool(s) from chat template — "
                "the active model has no tool-call parser registered. "
                "Set ``tool_call_parser`` on the alias if you intend to "
                "surface tool calls.",
                len(tools),
            )
        from rapid_mlx.utils.chat_template import sanitize_template_inputs

        messages, sanitized_tools = sanitize_template_inputs(
            messages, template_kwargs.get("tools"), self._processor.tokenizer
        )
        if "tools" in template_kwargs:
            template_kwargs["tools"] = sanitized_tools

        def render(rows, generation):
            return self._processor.tokenizer.apply_chat_template(
                rows,
                **{
                    **{
                        k: v
                        for k, v in template_kwargs.items()
                        if k != "continue_final_message"
                    },
                    "add_generation_prompt": generation,
                },
            )

        if continue_final_message:
            from rapid_mlx.utils.chat_template import _truncate_for_continuation

            return _truncate_for_continuation(render(messages, False), messages, render)
        return render(messages, add_generation_prompt)

    def _build_skip_special_token_ids(
        self, tokenizer: Any, *, has_tools: bool = False
    ) -> set[int]:
        """Construct the ``skip_special_token_ids`` set mlx-vlm uses
        to strip special tokens from the detokenized canvas.

        Starts from ``tokenizer.all_special_ids`` (the conservative
        default — strip everything the tokenizer flagged as special).
        When the alias declares a tool-call parser this engine knows
        how to surface (see ``_TOOL_PARSER_MARKERS``) AND the active
        request actually attached tools (``has_tools=True``), drops
        the parser's wire markers from the skip set so they survive
        detokenization and reach the post-generation parser in
        ``routes/chat.py``. Without the carve-out, mlx-vlm would
        strip the markers, the parser would see plain prose, and the
        tool request would silently degrade.

        ``has_tools=False`` (the default) keeps the markers in the
        skip set. This is the path plain non-tool chats take: the
        parser never runs on the response (routes/chat.py only
        invokes it when ``request.tools`` is set), so any
        spontaneously-emitted marker token would otherwise leak raw
        wire-format characters into the client's content stream
        (codex r2 BLOCKING #1).

        Carve-out is strictly subtractive — only ids the tokenizer
        encodes a marker into as a single token AND that are already
        in the skip set get removed. Tokenizers that decompose a
        marker into multiple ids (e.g. a future model whose template
        spells ``<|tool_call>`` as a 3-token sequence) keep their
        existing skip behaviour because the parser still sees the
        literal characters via cross-token detokenization.

        Pure helper — no I/O, no side effects beyond constructing
        the return set. Exposed at instance scope so unit tests can
        exercise the carve-out without standing up a worker thread
        or invoking the mlx-vlm diffusion generator.
        """
        skip_ids: set[int] = set()
        special = getattr(tokenizer, "all_special_ids", None) or []
        for sid in special:
            skip_ids.add(int(sid))
        if not has_tools:
            return skip_ids
        if self._profile is None:
            return skip_ids
        parser = self._profile.tool_call_parser
        if not parser or parser not in _TOOL_PARSER_MARKERS:
            return skip_ids
        for token in _TOOL_PARSER_MARKERS[parser]:
            try:
                token_ids = tokenizer.encode(token, add_special_tokens=False)
            except TypeError:
                token_ids = tokenizer.encode(token)
            if len(token_ids) == 1 and int(token_ids[0]) in skip_ids:
                skip_ids.discard(int(token_ids[0]))
        return skip_ids

    # ------------------------------------------------------------------
    # BaseEngine — chat / generate
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        tools: list[dict] | None = None,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        # Buffer the stream into one output. The diffusion lane has no
        # cheaper non-stream path inside mlx-vlm — the same generator
        # underlies both surfaces.
        text_parts: list[str] = []
        last: GenerationOutput | None = None
        async for chunk in self.stream_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            tools=tools,
            images=images,
            videos=videos,
            **kwargs,
        ):
            text_parts.append(chunk.new_text)
            last = chunk
        if last is None:
            return GenerationOutput(text="", finish_reason="stop")
        return GenerationOutput(
            text="".join(text_parts),
            tokens=last.tokens,
            prompt_tokens=last.prompt_tokens,
            completion_tokens=last.completion_tokens,
            finish_reason=last.finish_reason or "stop",
            finished=True,
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,  # noqa: ARG002 — diffusion lane ignores it
        tools: list[dict] | None = None,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        is_streaming: bool = False,
        request_id: str | None = None,
        request_admitted_event: asyncio.Event | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        self._ensure_loaded()
        # ``tools`` is silently dropped in ``build_prompt`` with a
        # warning log — see the matching block there for the rationale.
        # We forward ``tools`` so the warning actually fires (codex
        # pr_validate r5 NIT — previously ``build_prompt(messages)``
        # passed an empty tools arg, so direct engine callers got
        # neither the drop nor the visible warning).
        if images or videos:
            raise RuntimeError(
                "DiffusionEngine v0 is text-only. Vision inputs "
                "(images/videos) will be wired in a follow-up; for now "
                "drop them from the request."
            )
        prompt = self.build_prompt(messages, tools=tools)
        # ``has_tools`` controls the wire-marker carve-out in
        # ``_build_skip_special_token_ids``: when True, mlx-vlm's
        # detokenizer leaves ``<|tool_call>`` family markers in the
        # output so ``routes/chat.py``'s post-parse step can extract
        # ``tool_calls``. Gating this on ``not is_streaming`` is the
        # fix for pr_validate r8 BLOCKING #2: in SSE mode the route
        # forwards each chunk as a delta WITHOUT running the parser,
        # so leaving markers in would mean a streaming client sees
        # raw ``<|tool_call>`` wire text in ``delta.content``. By
        # disabling the carve-out for streaming, mlx-vlm strips
        # markers normally; the model still receives the tool
        # declarations via the chat template, so any call-emission
        # is degraded-to-prose rather than corrupted. Non-stream
        # callers (`_create_chat_completion_impl`) buffer the whole
        # canvas and then parse — they need the markers, so they
        # leave ``is_streaming=False``.
        has_tools = bool(tools) and self.supports_tool_calls and not is_streaming
        async for chunk in self._stream_prompt_raw(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            has_tools=has_tools,
            request_id=request_id,
            request_admitted_event=request_admitted_event,
            **kwargs,
        ):
            yield chunk

    async def _stream_prompt_raw(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        *,
        has_tools: bool = False,
        request_id: str | None = None,
        request_admitted_event: asyncio.Event | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """Shared queue / cancel / stop-sequence plumbing for chat and
        completions. Caller is responsible for any chat-template wrap
        BEFORE invoking this helper — ``prompt`` is fed verbatim to
        mlx-vlm's tokenizer (codex round 5 [P2]).
        """
        # codex pr_validate r8 BLOCKING #1: server.load_model
        # constructs DiffusionEngine with a server-level
        # ``max_tokens`` cap (default 32768; comes from
        # ``--max-model-len`` upstream). Pre-fix code never
        # consulted it — every request's ``max_tokens`` went
        # straight to mlx-vlm with no upper bound, so a
        # misbehaving client could request 1 M tokens and burn
        # GPU time the operator never authorised. Clamp here
        # against ``self._max_tokens``; non-positive caps are
        # treated as "no cap" so test stubs that don't set one
        # behave like the old path.
        if self._max_tokens > 0:
            max_tokens = min(max_tokens, self._max_tokens)
        # Pull the operator-configured prefill chunk size from the
        # scheduler config so long-context requests honor it. mlx-vlm
        # only enables its chunked-prefill path when the kwarg is
        # non-None.
        _sc = self._scheduler_config
        _prefill_step_size = getattr(_sc, "prefill_step_size", None) if _sc else None
        # ``has_tools`` flows into the per-request skip_ids carve-out
        # (codex r2 BLOCKING #1). Only flip True when the caller
        # actually attached a tools array AND the engine reports it
        # can surface them — both halves matter, because some
        # frontends attach an empty list as the "I don't want tools"
        # signal and we don't want to perturb skip_ids for those.
        cfg = DiffusionGenerationConfig(
            diffusion_steps=kwargs.get("diffusion_steps"),
            temperature=temperature,
            diffusion_sampler=kwargs.get("diffusion_sampler", "entropy-bound"),
            prefill_step_size=_prefill_step_size,
            has_tools=has_tools,
        )
        loop = asyncio.get_running_loop()
        # Cancellation handle — set by the stream_chat finally clause
        # so the persistent worker stops reading mlx-vlm's generator
        # when the caller disconnects or we truncate on an early stop.
        # Without this, the worker keeps generating up to ``max_tokens``
        # AFTER stream_chat has returned, monopolizing the single GPU
        # worker thread until the next queued request can land (codex
        # round 3 [P2]).
        cancel_event = threading.Event()
        # ``done_event`` is paired with ``cancel_event`` for the
        # life of a single job: the worker thread sets it after
        # ``_run_generator`` returns (or is fast-skipped). The
        # request-side finally awaits it before releasing the engine
        # lock, so a queued sibling request can't acquire the lock
        # while the worker is still burning GPU on this job (codex
        # round 6 [P2]).
        done_event = threading.Event()
        # The engine-level generation lock serializes concurrent
        # requests (DiffusionGemma is batch-1 only). codex round 4
        # [P2]: per-request resources (queues + pump thread) are now
        # set up INSIDE the lock — if a queued request gets cancelled
        # while waiting on the lock, no pump thread was ever started,
        # so the cancelled coroutine cannot leak a daemon thread
        # blocked on ``thread_q.get()`` forever.
        async with self._generation_lock:
            # Post-lock unhealthy gate — a request that passed
            # admission BEFORE a sibling tripped the drain timeout
            # would otherwise queue work to a wedged worker once it
            # acquired the lock. Re-check here so it errors out
            # cleanly instead (codex round 8 [P2]).
            #
            # NOTE on streaming-503 contract (codex round 9 [P2]):
            # The route primes ``engine.stream_chat`` through admission
            # before exposing its public role frame. For the in-flight race
            # (request waiting on the lock when stuck flips), this raise still
            # lands inside the StreamingResponse iterator and is surfaced as
            # an SSE error on HTTP 200 — not a clean 503. The PRIMARY contract this
            # gate enforces is "do not enqueue work to a wedged
            # worker"; the streaming-protocol equivalent of the 503
            # is the SSE error chunk, and clients should treat it as
            # equivalent. ``check_admission`` continues to deliver the
            # clean 503 for the NORMAL admission path.
            if self._worker_stuck:
                from ..scheduler import BackpressureError

                raise BackpressureError(
                    "DiffusionEngine worker is unhealthy — restart the "
                    "server to recover."
                )
            # Two queues bridge the persistent worker thread to the
            # asyncio loop. ``thread_q`` is owned by the worker (sync
            # ``queue.Queue.put`` is safe from any thread); ``aio_q``
            # is owned by the loop; the pump thread relays items via
            # ``call_soon_threadsafe``.
            thread_q: queue.Queue[Any] = queue.Queue()
            aio_q: asyncio.Queue[Any] = asyncio.Queue()

            def pump() -> None:
                while True:
                    item = thread_q.get()
                    loop.call_soon_threadsafe(aio_q.put_nowait, item)
                    if item is _STREAM_DONE:
                        return

            pump_thread = threading.Thread(
                target=pump,
                name="rapid-mlx-diffusion-pump",
                daemon=True,
            )
            # codex pr_validate r10 BLOCKING #3: ``pump_thread.start()``
            # could in principle raise (rare — only out-of-thread-
            # resources exhaustion), and ``self._jobs.put`` could in
            # principle raise (queue.Queue.put has no maxsize so it
            # won't block, but a bug in the queue object itself could
            # still raise). If either raises BETWEEN ``pump_thread
            # .start()`` succeeding and the worker getting its job,
            # the pump thread is left blocked on ``thread_q.get()``
            # forever — a daemon-thread leak. Push the sentinel
            # ourselves on the setup-failure path so the pump always
            # exits cleanly; the daemon flag handles process-exit
            # cleanup anyway, but explicit drain matches the rest of
            # the lifecycle and lets the unit test pin it.
            _pump_started = False
            registered_request_id: str | None = None
            try:
                pump_thread.start()
                _pump_started = True
                if request_id is not None:
                    with self._request_cancels_lock:
                        if request_id in self._request_cancels:
                            raise ValueError(f"Request {request_id} already exists")
                        self._request_cancels[request_id] = cancel_event
                    registered_request_id = request_id
                self._jobs.put(
                    (prompt, max_tokens, cfg, thread_q, cancel_event, done_event)
                )
                if request_admitted_event is not None:
                    request_admitted_event.set()
            except BaseException:
                if registered_request_id is not None:
                    with self._request_cancels_lock:
                        if (
                            self._request_cancels.get(registered_request_id)
                            is cancel_event
                        ):
                            self._request_cancels.pop(registered_request_id, None)
                if _pump_started:
                    thread_q.put(_STREAM_DONE)
                    pump_thread.join(timeout=2.0)
                raise
            # Caller-supplied stop sequences (OpenAI /v1/completions
            # ``stop`` knob — single string or list). mlx-vlm's
            # ``stream_diffusion_generate`` does not honor stop
            # strings natively, so we post-process the block-emitted
            # text. The hold-back contract is:
            #
            #   * Keep ``tail_len = max(stop_len) - 1`` characters
            #     buffered. Anything in the buffer might still grow
            #     into a stop match on the next chunk, so it cannot
            #     yet be safely emitted to the client.
            #   * Single-character stops degenerate ``tail_len`` to
            #     0; in that case no lookback is needed (the match
            #     lands fully inside the current chunk every time),
            #     so we skip buffering and emit the chunk live. codex
            #     round 3 [P2]: without this special-case, common
            #     stops like ``"\n"`` or ``"}"`` buffered every block
            #     until the terminal chunk arrived, dragging streaming
            #     TTFT off a cliff.
            #   * On a stop match, yield ``combined[:cut]`` with
            #     finish_reason="stop" and stop reading further.
            #   * On a terminal chunk (finish_reason from the
            #     generator) with no stop match, flush the buffer.
            #
            # codex round 2 [P2]: the previous version updated ``tail``
            # but still ``yield``ed the full chunk, leaking the leading
            # bytes of a boundary-straddling stop sequence to the
            # client. The hold-back is the only correct fix.
            stop_list = _normalize_stops(kwargs.get("stop"))
            tail_len = (max(len(s) for s in stop_list) - 1) if stop_list else 0
            tail = ""
            # codex pr_validate r10 BLOCKING #2: track whether we
            # observed ``_STREAM_DONE`` (worker cleanly drained) vs
            # exited early. The finally block uses this to skip the
            # redundant ``cancel_event.set()`` on the happy path —
            # the worker has already returned, so signalling cancel
            # is misleading semantically and the codex finding said
            # it suggested a 30 s shutdown delay (the actual delay
            # is milliseconds because ``done_event`` is already set
            # by the time we see ``_STREAM_DONE`` consumed from the
            # pump, but we still skip the unnecessary set() for
            # cleanliness).
            stream_done_observed = False
            try:
                while True:
                    item = await aio_q.get()
                    if item is _STREAM_DONE:
                        stream_done_observed = True
                        return
                    if isinstance(item, BaseException):
                        raise item
                    # No stop list → fast path, unchanged.
                    if not stop_list:
                        yield item
                        continue
                    combined = tail + item.new_text
                    cut = _earliest_stop_index(combined, stop_list)
                    if cut >= 0:
                        # Stop match. Truncate the buffer + this chunk
                        # at ``cut`` and terminate the stream cleanly.
                        truncated = combined[:cut]
                        # Signal the worker to drop the rest of the
                        # generator so the GPU isn't burning cycles
                        # past the truncation point.
                        cancel_event.set()
                        yield GenerationOutput(
                            text=truncated,
                            new_text=truncated,
                            tokens=item.tokens,
                            prompt_tokens=item.prompt_tokens,
                            completion_tokens=item.completion_tokens,
                            finish_reason="stop",
                            finished=True,
                        )
                        return
                    is_terminal = item.finish_reason is not None
                    if is_terminal:
                        # Last chunk — no future text can complete a
                        # stop, so the buffered tail is safe to flush.
                        yield GenerationOutput(
                            text=combined,
                            new_text=combined,
                            tokens=item.tokens,
                            prompt_tokens=item.prompt_tokens,
                            completion_tokens=item.completion_tokens,
                            finish_reason=item.finish_reason,
                            finished=item.finished,
                        )
                        tail = ""
                        continue
                    # Intermediate chunk — emit the safe prefix and
                    # buffer the lookback. ``tail_len == 0`` (single-
                    # character stops) needs the special-case below
                    # because Python's ``s[:-0]`` evaluates to ``""``.
                    if tail_len == 0:
                        safe = combined
                        tail = ""
                    elif len(combined) > tail_len:
                        safe = combined[:-tail_len]
                        tail = combined[-tail_len:]
                    else:
                        safe = ""
                        tail = combined
                    if safe:
                        yield GenerationOutput(
                            text=safe,
                            new_text=safe,
                            tokens=item.tokens,
                            prompt_tokens=item.prompt_tokens,
                            completion_tokens=item.completion_tokens,
                            finish_reason=None,
                            finished=False,
                        )
            finally:
                # Only cancel the worker job on EARLY exit (caller
                # disconnect, raised exception, stop-sequence
                # truncate). The clean ``_STREAM_DONE`` path means
                # the worker has already returned — signalling
                # cancel there is misleading and noisy (codex
                # pr_validate r10 BLOCKING #2). The early-stop
                # truncation path inside the loop already sets
                # ``cancel_event`` directly, so this guard preserves
                # both paths' correctness. Idempotent under repeat
                # ``set()`` calls — safe even when the inner truncate
                # path beat us to it.
                if not stream_done_observed:
                    cancel_event.set()
                if registered_request_id is not None:
                    with self._request_cancels_lock:
                        if (
                            self._request_cancels.get(registered_request_id)
                            is cancel_event
                        ):
                            self._request_cancels.pop(registered_request_id, None)
                # Wait for the worker to fully release this job before
                # we drop the engine lock, else a queued sibling
                # request acquires the lock while the worker is still
                # burning GPU on this job — head-of-line blocking
                # (codex round 6 [P2]). The per-step cancel check
                # inside ``_run_generator`` fires every diffusion
                # block (~50-200 ms), so this normally waits one
                # block at most. The 30 s ceiling is a defence-in-
                # depth so a stuck worker can never wedge the lock
                # forever. If the ceiling DOES fire (only possible
                # on cancellation), we mark the engine as
                # ``_worker_stuck`` so subsequent ``check_admission``
                # calls fail fast and the operator learns the engine
                # is unhealthy (codex round 7 [P2]).
                #
                # On the clean ``_STREAM_DONE`` path we already
                # KNOW the worker is mid-finally (it's the path
                # that produced our sentinel). Use a 2-second wait
                # there — long enough to ride out OS scheduling
                # noise between worker's ``out_q.put(_STREAM_DONE)``
                # and ``done_event.set()``, but tight enough that a
                # genuinely wedged worker is caught quickly.
                _wait_budget = 2.0 if stream_done_observed else 30.0
                drained = await asyncio.to_thread(done_event.wait, _wait_budget)
                if not drained and not stream_done_observed:
                    # Only treat a missed drain as "engine stuck" on
                    # the cancellation path. A missed drain after
                    # ``_STREAM_DONE`` was already observed indicates
                    # the worker is still mid-cleanup (unusual but
                    # benign — it WILL set done_event eventually);
                    # don't poison the engine for that.
                    self._worker_stuck = True
                    logger.warning(
                        "DiffusionEngine worker did not drain cancelled "
                        "job within 30 s — engine returning 503 until "
                        "the in-flight block finishes. Self-heal will "
                        "clear the stuck flag once the worker's "
                        "``mx.eval`` returns (issue #644). If 503s "
                        "persist beyond your model's longest expected "
                        "block (single-block ``mx.eval`` time), the "
                        "worker is truly wedged and the server needs "
                        "a restart."
                    )
                # Unconditional pump terminator. The worker's own
                # _STREAM_DONE arrives eventually, but if cancellation
                # happens before the worker has produced any output
                # (e.g. mid-disconnect after the lock acquired), the
                # pump would otherwise block on ``thread_q.get()``
                # forever. Pushing our own sentinel guarantees pump
                # observes one even when the worker is slow / never
                # ran.
                thread_q.put(_STREAM_DONE)
                pump_thread.join(timeout=2.0)
                while not aio_q.empty():
                    try:
                        aio_q.get_nowait()
                    except asyncio.QueueEmpty:
                        break

    async def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,  # noqa: ARG002
        stop: str | list[str] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        # Buffered raw-prompt completion (/v1/completions non-stream).
        # See ``stream_generate`` for why we bypass the chat template.
        text_parts: list[str] = []
        last: GenerationOutput | None = None
        async for chunk in self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
            **kwargs,
        ):
            text_parts.append(chunk.new_text)
            last = chunk
        if last is None:
            return GenerationOutput(text="", finish_reason="stop")
        return GenerationOutput(
            text="".join(text_parts),
            tokens=last.tokens,
            prompt_tokens=last.prompt_tokens,
            completion_tokens=last.completion_tokens,
            finish_reason=last.finish_reason or "stop",
            finished=True,
        )

    async def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,  # noqa: ARG002
        stop: str | list[str] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        # /v1/completions sends RAW prompts — applying the chat
        # template here would prepend ``<start_of_turn>user`` etc.
        # and the client asking to continue "Once upon" would get a
        # response to a chat message rather than a continuation
        # (codex round 5 [P2]). Tokenize directly and call the
        # internal raw-prompt path.
        self._ensure_loaded()
        async for chunk in self._stream_prompt_raw(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
            **kwargs,
        ):
            yield chunk

    # ------------------------------------------------------------------
    # Internal — sync generator pump
    # ------------------------------------------------------------------

    def _run_generator(
        self,
        prompt: str,
        max_tokens: int,
        cfg: DiffusionGenerationConfig,
        out_q: queue.Queue,
        cancel_event: threading.Event,
    ) -> None:
        """Run mlx-vlm's diffusion generator on the current thread and
        push collapsed-per-block ``GenerationOutput`` instances onto
        ``out_q``. Mirrors mlx-vlm's own ``_diffusion_block_chunks``
        helper in ``server/generation.py:750-784`` — one SSE-friendly
        chunk per finished block.
        """
        import mlx.core as mx  # noqa: F401 — kept for symmetry with mlx_vlm
        from mlx_vlm.generate.diffusion import stream_diffusion_generate

        # NOTE: this method ALWAYS runs on the persistent worker
        # thread (see ``_worker_loop``), so the model weights, the
        # tokenizer-managed kv_cache, and the default GPU stream are
        # all bound to the same thread. We intentionally do NOT wrap
        # in mlx-vlm's ``wired_limit(model, [generation_stream])`` —
        # on M3 Ultra with the 26B-A4B-it-4bit checkpoint, that wrap
        # forces a single Metal command buffer past the per-buffer
        # IOGPU timeout (~5 s for the cold-shader first denoising
        # step) and crashes with ``[METAL] Command buffer execution
        # failed: Caused GPU Timeout Error``. Direct mlx-vlm probe
        # runs cleanly without wired_limit (0.9 s for 32 tokens).
        # wired_limit is only a perf hint (asks the OS to keep model
        # pages wired in physical RAM); dropping it costs at most an
        # extra page fault on the very first request.

        # Cancel-check #1 — covers the race where the request was
        # cancelled between the worker-loop fast-skip gate
        # (``_worker_loop`` line ~394) and us getting here. Without
        # this, we'd still tokenize + materialize input_ids + dispatch
        # the first diffusion block before the per-iteration check at
        # the bottom kicks in (codex round 7 [P2]).
        if cancel_event.is_set():
            return

        tokenizer = self._processor.tokenizer
        eos_id = getattr(self._model.config, "eos_token_id", None)
        if eos_id is not None and hasattr(tokenizer, "stopping_criteria"):
            tokenizer.stopping_criteria.reset(eos_id)

        # mlx-vlm expects ``input_ids`` as an mx.array of shape [1, N].
        ids = encode_prompt(tokenizer, prompt)
        input_ids = mx.array(ids)[None]

        # ``cfg.has_tools`` was set by ``stream_chat`` based on
        # whether the originating request actually attached a tools
        # array — gates the per-request tool-marker carve-out so
        # plain chat requests keep filtering the markers (codex r2
        # BLOCKING #1).
        skip_ids = self._build_skip_special_token_ids(
            tokenizer,
            has_tools=cfg.has_tools,
        )

        kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "skip_special_token_ids": skip_ids,
            "temperature": float(cfg.temperature),
            "diffusion_sampler": cfg.diffusion_sampler,
        }
        if cfg.diffusion_steps is not None:
            kwargs["max_denoising_steps"] = int(cfg.diffusion_steps)
        if cfg.prefill_step_size is not None:
            # mlx-vlm only enables its chunked-prefill path when this
            # kwarg is non-None — forward only when the operator opted
            # in via --prefill-step-size / SchedulerConfig (codex r5).
            kwargs["prefill_step_size"] = int(cfg.prefill_step_size)

        block_parts: list[str] = []
        last_prompt_tokens = 0
        last_completion_tokens = 0
        last_token: int = 0
        # Per-request flag: the leaked-channel-header strip only fires
        # on the FIRST non-empty block we emit (see
        # ``_LEAKED_CHANNEL_HEADER_RE`` for the rationale). Once we've
        # emitted any block we trust the downstream text to be the
        # model's actual content.
        first_block_emitted = False

        # Cancel-check #2 — last opportunity before the first
        # ``next()`` on stream_diffusion_generate triggers the
        # expensive prefill. Race window is small (tokenize +
        # input_ids construction) but real (codex round 7 [P2]).
        if cancel_event.is_set():
            return

        # Hoist the generator out of the for-loop so we can close() it
        # on every exit path. issue #698: when the loop exits early via
        # ``break`` (cancel) or ``return`` (finish_reason), Python's
        # for-statement does NOT call ``gen.close()`` — it relies on
        # cyclic GC to eventually reclaim the generator's frame. That
        # frame holds mlx-vlm's denoising state (noise schedule
        # buffers, intermediate logits/embeddings, KV cache) sized
        # proportional to ``max_tokens``. One ``max_tokens=1024``
        # request leaves ~10-15 GB of MLX tensors rooted to the
        # un-GC'd frame; the persistent worker thread then accumulates
        # subsequent requests' allocations on top, sending RSS into
        # swap and latency from ~4 s to 560 s by req ~27 in the Tier 4
        # soak.
        #
        # Wrapping the for-loop in try/finally with an explicit
        # ``gen.close()`` raises ``GeneratorExit`` into the mlx-vlm
        # frame, which unwinds its locals immediately — MLX tensors
        # are refcounted, so they free as soon as the frame's last
        # reference goes away. No global GC pause needed.
        gen = stream_diffusion_generate(
            self._model,
            self._processor,
            tokenizer,
            input_ids,
            None,  # pixel_values — text-only path
            None,  # attention_mask — auto from input_ids
            **kwargs,
        )
        try:
            for result in gen:
                # Cancellation point — stream_chat sets this on an early
                # stop-sequence match or on disconnect so the worker
                # doesn't keep burning GPU up to ``max_tokens`` after the
                # caller has stopped consuming output. codex round 3 [P2]:
                # without this, a stop in the first block left the worker
                # generating hundreds of tokens before it could pick up
                # the next queued request.
                if cancel_event.is_set():
                    break
                if getattr(result, "is_draft", False):
                    # Mid-canvas denoising preview; ignore for SSE.
                    continue

                if getattr(result, "prompt_tokens", 0):
                    last_prompt_tokens = result.prompt_tokens
                if getattr(result, "generation_tokens", 0):
                    last_completion_tokens = result.generation_tokens
                # codex pr_validate r5 NIT: ``... or last_token`` silently
                # swallows token id 0 (Gemma's <pad>, plus countless other
                # tokenizers' sentinel tokens) — keep the previous token id
                # only when the result truly omits the field.
                _tok = getattr(result, "token", None)
                if _tok is not None:
                    last_token = int(_tok)

                text_piece = result.text or ""
                if text_piece:
                    block_parts.append(text_piece)

                block_complete = bool(
                    getattr(result, "diffusion_block_complete", False)
                )
                finish_reason = getattr(result, "finish_reason", None)

                if block_complete or finish_reason:
                    joined = "".join(block_parts)
                    block_parts.clear()
                    if not first_block_emitted and joined:
                        # Strip a leaked Gemma diffusion channel header.
                        # No-op for plain content; saves the chat client
                        # from seeing ``thought\n`` as the model's first
                        # words on prompts that triggered the thought
                        # channel.
                        joined = _strip_leading_channel_header(joined)
                    if joined or finish_reason:
                        if joined:
                            first_block_emitted = True
                        out_q.put(
                            GenerationOutput(
                                text="",
                                new_text=joined,
                                tokens=[last_token],
                                prompt_tokens=last_prompt_tokens,
                                completion_tokens=last_completion_tokens,
                                finish_reason=(
                                    finish_reason if finish_reason else None
                                ),
                                finished=bool(finish_reason),
                                channel="content",
                            )
                        )
                    if finish_reason:
                        return
        finally:
            gen.close()

        # Generator exited without an explicit finish_reason — treat
        # as a hard stop. We ALWAYS emit a finish chunk here even when
        # ``block_parts`` is empty (output ended exactly on a block
        # boundary). Otherwise the routes finish the stream with only
        # ``[DONE]`` and the client gets no terminal finish_reason /
        # usage; the stop-sequence holdback in stream_chat would also
        # never see a terminal item to flush its buffered tail (codex
        # round 4 [P2]). Skip when the worker was cancelled so we
        # don't push a stale terminal chunk into a queue the
        # stream_chat finally is already draining.
        if not cancel_event.is_set():
            trailing = "".join(block_parts)
            if not first_block_emitted and trailing:
                # Edge case: the entire response was short enough to fit
                # in a single block that never set ``diffusion_block_complete``
                # before the generator's natural exit (no finish_reason
                # branch fired). Apply the same channel-header strip
                # so a short ``thought\n…`` response isn't leaked here.
                trailing = _strip_leading_channel_header(trailing)
            out_q.put(
                GenerationOutput(
                    text="",
                    new_text=trailing,
                    tokens=[last_token],
                    prompt_tokens=last_prompt_tokens,
                    completion_tokens=last_completion_tokens,
                    finish_reason="stop",
                    finished=True,
                    channel="content",
                )
            )


# ------------------------------------------------------------------
# Backward-compat shim — PR #551 (skeleton) introduced ``DiffusionRunner``
# and ``load_runner``. Keep them as thin aliases so the existing test
# imports and any downstream draft branches keep working.
# ------------------------------------------------------------------

DiffusionRunner = DiffusionEngine
"""Alias retained from the skeleton PR; new code should use
``DiffusionEngine`` directly so the BaseEngine inheritance is
explicit at the call site."""


def load_runner(hf_path: str) -> DiffusionEngine:
    """Construct and load a ``DiffusionEngine`` for ``hf_path``.

    Synchronous — calls into mlx-vlm's blocking loader. Async callers
    should ``await asyncio.to_thread(load_runner, hf_path)`` instead
    of calling this directly from the event loop.
    """
    engine = DiffusionEngine(model_name=hf_path)
    engine._load_blocking()  # noqa: SLF001 — module-internal helper
    return engine


__all__ = [
    "DIFFUSION_LANE_VERSION",
    "DiffusionEngine",
    "DiffusionGenerationConfig",
    "DiffusionRunner",
    "load_runner",
]
