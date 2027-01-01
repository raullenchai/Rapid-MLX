# SPDX-License-Identifier: Apache-2.0
"""
Batched engine for continuous batching with multiple concurrent users.

This engine wraps AsyncEngineCore to provide continuous batching
for better throughput when serving multiple concurrent requests.

For MLLM models, multimodal requests are routed through MLLMScheduler, which
handles vision encoding and batched generation via MLLMBatchGenerator. Their
language weights are additionally shared with the standard text scheduler, which
serves text-only requests without loading a second model.
"""

import asyncio
import contextvars
import copy
import functools
import itertools
import json
import logging
import os
import threading
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any

from .._mlx_cache_limit import request_cache_limit
from ..api.errors import GuidedGenerationCancelledError, GuidedTokenLimitError
from ..api.tool_calling import convert_tools_for_template
from ..api.utils import (
    clean_output_text,
    extract_multimodal_content,
    is_mllm_model,
    validate_serving_lane_reason,
)
from ..config import get_config
from ..execution_host import capture_local_execution_host, prepare_execution_host
from ..output_router import Channel, OutputRouter
from ..prompt_host_cache import PromptHostCache
from ..prompt_token_reuse import (
    RequestPromptTokens,
    added_token_markers,
    encode_sharing_head,
    run_prompt_work,
)
from ..prompt_tokenization import adds_special_tokens, encode_prompt
from ..utils.chat_template import apply_chat_template as shared_apply_chat_template
from .base import BaseEngine, GenerationOutput
from .routed_stop_buffer import RoutedStopBuffer

ADMISSION_ORPHAN_GRACE_SECONDS = 2.0
TOOL_GRAMMAR_DRAIN_SECONDS = 5.0

logger = logging.getLogger(__name__)


def _clone_mllm_worker_processor(processor: Any) -> Any:
    """Give the MLLM worker an independently mutable tokenizer backend.

    Hugging Face fast-tokenizer calls temporarily mutate padding/truncation
    state. The request/event-loop side renders chat templates while the MLLM
    worker calls ``mlx_vlm.prepare_inputs``; sharing one Rust backend across
    those execution domains can therefore raise ``RuntimeError: Already
    borrowed`` under concurrent requests.

    Keep the usually stateless media processor shared by shallow-copying the
    wrapper, but deep-copy its tokenizer. Tokenizer-less processors are
    themselves tokenizer-like, so copy the whole object in that case. This is
    a one-time model-start cost, not a per-request copy.
    """

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return copy.deepcopy(processor)

    worker_processor = copy.copy(processor)
    worker_processor.tokenizer = copy.deepcopy(tokenizer)
    return worker_processor


@dataclass(frozen=True, slots=True)
class _GuidedHandoffOutcome:
    """Cancellation state retained while guided work transfers ownership."""

    cancelled: bool
    lifecycle_task: asyncio.Task | None


# Tokenization can change across a message boundary once the following turn is
# appended. Replay a negligible suffix so non-trimmable caches never snapshot
# an optimistic boundary that the next request cannot reuse.
_PREFIX_BOUNDARY_REPLAY_TOKENS = 8
_admission_token_context: contextvars.ContextVar[tuple[int, tuple[str, ...]] | None] = (
    contextvars.ContextVar("rapid_mlx_admission_token", default=None)
)
_admission_engine_context: contextvars.ContextVar["BatchedEngine | None"] = (
    contextvars.ContextVar("rapid_mlx_admission_engine", default=None)
)


def _load_lazy_and_install_disk_stream(
    model_name: str,
    tokenizer_config: dict,
    cache_budget_gb: float,
    chat_template_id: str | None = None,
):
    """``--disk-stream`` model-load step, run as a single unit on the
    mlx-step worker (see the ``_start_llm`` call site) so both the lazy
    ``mlx_lm.load`` and ``disk_stream_patch.install`` touch MLX from the
    same owning thread (#170 — see the surrounding comments in
    ``_start_llm``).

    Raises ``rapid_mlx.disk_stream_patch.UnsupportedModelTypeError``
    immediately (before serving ever starts) if ``model_name``'s
    ``model_type`` has no registered
    ``rapid_mlx.registry.StreamingAdapter`` — no silent fallback to
    resident loading, no downstream crash mid-forward.
    """
    from .. import disk_stream_patch
    from ..utils.tokenizer import _resolve_model_path, load_model_with_fallback

    model, tokenizer, config, checkpoint_source = load_model_with_fallback(
        model_name,
        tokenizer_config,
        chat_template_id=chat_template_id,
        lazy=True,
        return_config=True,
        return_source=True,
    )
    checkpoint_path = _resolve_model_path(checkpoint_source)
    if checkpoint_path is None:
        raise ValueError(
            f"--disk-stream: could not resolve a local checkpoint path for "
            f"{model_name!r}"
        )
    disk_stream_patch.install(
        model,
        config.get("model_type", ""),
        checkpoint_path,
        cache_budget_gb=cache_budget_gb,
    )
    return model, tokenizer, checkpoint_source


# Harmony's chat template ends its generation prompt immediately after
# ``<|start|>assistant`` and expects the model to choose a channel. When
# thinking is disabled, seed an empty analysis message followed by an open
# final message. These are resolved to token IDs from the loaded tokenizer;
# they never pass through user-controlled message content or the template
# sanitizer.
_HARMONY_ASSISTANT_PREFIX_TOKENS = ("<|start|>", "assistant")
_HARMONY_NO_THINKING_SUFFIX_TOKENS = (
    "<|channel|>",
    "analysis",
    "<|message|>",
    "<|end|>",
    "<|start|>",
    "assistant",
    "<|channel|>",
    "final",
    "<|message|>",
)

# Request semantics that both serving lanes must preserve. Keep these names
# and their ordering in one place: the text scheduler receives the processors
# as named request fields, while the multimodal scheduler receives the same
# processors as an ordered list. A route or engine refactor must therefore
# update one contract instead of four independent generate/stream branches.
_LANE_PARITY_SAMPLING_KEYS = (
    "cache_persist",
    "repetition_penalty",
    "repetition_context_size",
    "presence_penalty",
    "frequency_penalty",
    "reasoning_stop_scope",
    # Fixed-length benchmarks also use the shared-weight native text lane.
    "ignore_eos",
)
_TEXT_ONLY_SAMPLING_KEYS = ("top_k", "min_p", "seed")
_LANE_PARITY_PROCESSOR_KEYS = (
    "grammar_logits_processor",
    "reasoning_budget_logits_processor",
    "suppressed_tokens_logits_processor",
    "dry_logits_processor",
)


def _pop_lane_parity_processors(kwargs: dict[str, Any]) -> tuple[Any | None, ...]:
    """Pop per-request processors in the scheduler's canonical order."""

    return tuple(kwargs.pop(key, None) for key in _LANE_PARITY_PROCESSOR_KEYS)


def _resolve_hf_model_type(model_name: str) -> str | None:
    """Best-effort read of ``config.json::model_type`` for ``model_name``.

    ``model_name`` is whatever the operator passed to the CLI — an alias
    (``gemma4-12b-4bit``), an HF repo id
    (``mlx-community/gemma-4-12B-it-4bit``), or a local path. We resolve
    aliases first, then look at the HF cache. Never raises: on any
    failure (offline, missing config, malformed JSON, alias lookup blows
    up) we return ``None`` so the caller can skip the MTP inject step
    with a clear log rather than crashing engine boot.
    """
    import json as _json
    import os as _os

    hf_path: str | None = model_name
    # Alias resolution — a contributor-curated ``gemma4-12b-4bit`` alias
    # resolves to ``mlx-community/gemma-4-12B-it-4bit`` for the cache
    # lookup below.
    try:
        from ..model_aliases import resolve_profile

        profile = resolve_profile(model_name)
        if profile is not None:
            hf_path = getattr(profile, "hf_path", None) or model_name
    except Exception:
        # Alias resolution must never block engine boot — the raw
        # model_name still works if it's already an HF repo id or path.
        pass

    # Local path — read config.json directly.
    if hf_path and _os.path.isdir(hf_path):
        cfg_path = _os.path.join(hf_path, "config.json")
        if _os.path.isfile(cfg_path):
            try:
                with open(cfg_path) as fh:
                    cfg = _json.load(fh)
                mt = cfg.get("model_type") if isinstance(cfg, dict) else None
                if isinstance(mt, str):
                    return mt
            except Exception:
                pass

    # HF Hub — look at whatever ``huggingface_hub`` has already cached.
    # Same pattern the CLI eligibility gate uses (``cli.py::
    # _gather_kv_cache_dtype_inputs``) so a config that boots on the CLI
    # will boot here.
    try:
        from huggingface_hub import try_to_load_from_cache as _cache_lookup

        cached = _cache_lookup(repo_id=hf_path, filename="config.json")
        if cached and _os.path.exists(cached):
            with open(cached) as fh:
                cfg = _json.load(fh)
            mt = cfg.get("model_type") if isinstance(cfg, dict) else None
            if isinstance(mt, str):
                return mt
    except Exception:
        pass

    return None


# Return codes for :func:`_run_dispatch_mtp_inject`. Fine-grained
# because ``_start_llm`` needs to distinguish "operator config is bad
# → abort boot" from "environment race (offline HF cache, missing
# config on the executor thread even though the CLI just read it)
# → warn and continue on plain decode."
#
# Codex round-D BLOCKER #1: prior revision collapsed all failure modes
# into ``False`` and the caller then hard-raised on ``False``. That
# turned a benign transient resolution failure — the CLI had already
# vetted the config on the asyncio thread — into a boot abort in
# offline environments that used to work under MTP speculative config.
# Splitting the return keeps the fail-loud contract for
# operator-facing errors (family injector actively rejected) while
# preserving the fail-soft contract for pipeline plumbing hiccups
# (model_type couldn't be resolved on the executor).
_DISPATCH_ATTACHED = "attached"
_DISPATCH_UNRESOLVED = "unresolved"
_DISPATCH_NO_INJECT = "no_inject"
_DISPATCH_REJECTED = "rejected"


def _run_dispatch_mtp_inject(
    model: Any,
    model_name: str,
    mtp_sidecar: str | None,
    *,
    preferred_model_type: str | None = None,
) -> str:
    """MLX-step-worker entrypoint that runs ``dispatch_mtp_inject``.

    Extracted so ``_start_llm`` can ``submit(...)`` it onto the model-
    load executor cleanly. Never raises — the dispatcher's own
    contract is ``never raises``, but we wrap the ``model_type``
    resolution in the same fail-closed shape so an offline / missing-
    config path degrades to a distinct return code instead of
    aborting the engine.

    Returns one of:

    * :data:`_DISPATCH_ATTACHED` — family injector attached the MTP
      contract to ``model`` (``mtp_forward`` / ``make_mtp_cache`` /
      ``mtp`` and, for multimodal wrappers, ``mtp_target_forward``).
      Happy path.
    * :data:`_DISPATCH_UNRESOLVED` — could not resolve
      ``config.json::model_type`` for ``model_name`` (offline HF cache
      race, missing local config, etc.). Soft-skip: the CLI already
      accepted the flag with its own config lookup on the asyncio
      thread, so the executor-thread lookup missing is almost always
      transient plumbing — the caller should log and continue rather
      than abort boot.
    * :data:`_DISPATCH_NO_INJECT` — ``model_type`` resolved but no
      family injector is registered. Soft-skip: same treatment as
      unresolved; the CLI's eligibility gate should have already
      rejected this case, so hitting here means a plumbing skew, not
      an operator misuse.
    * :data:`_DISPATCH_REJECTED` — the family injector was invoked and
      returned ``False`` (missing sidecar, loader failure, weight
      shape mismatch, etc.). Hard-fail: the operator explicitly asked
      for MTP speculative config on a valid target and the injector
      couldn't attach. Caller should abort boot rather than boot with
      MTP silently disabled.

    Never raises.
    """
    from ..spec_decode.mtp import dispatch_mtp_inject
    from ..spec_decode.mtp.dispatch import _MTP_INJECT_DISPATCH

    # Codex round-E blocker #2: prefer the CLI-resolved model_type
    # when available. The CLI reads ``config.json`` on the asyncio
    # thread before spawning the executor; passing that value down
    # avoids a re-read on the executor thread that can race with the
    # CLI's own IO under offline HF cache and produce a spurious
    # ``_DISPATCH_UNRESOLVED`` even though the config was just read.
    model_type = preferred_model_type or _resolve_hf_model_type(model_name)
    if model_type is None:
        logger.warning(
            "[MTP-vendored] could not resolve model_type for %r; skipping "
            "dispatch_mtp_inject. MTP speculative config will be a no-op on "
            "this boot.",
            model_name,
        )
        return _DISPATCH_UNRESOLVED

    if model_type not in _MTP_INJECT_DISPATCH:
        logger.warning(
            "[MTP-vendored] model_type=%r has no registered MTP inject "
            "(sidecar=%r); soft-skip. This is a plumbing skew between "
            "the CLI eligibility gate and the dispatcher table — the "
            "CLI should have already rejected this case.",
            model_type,
            mtp_sidecar,
        )
        return _DISPATCH_NO_INJECT

    ok = dispatch_mtp_inject(
        model,
        model_type,
        mtp_sidecar=mtp_sidecar,
    )
    if ok:
        from ..lattice.mtp import gdn_fusion_enabled

        if gdn_fusion_enabled(model):
            from ..gdn_in_proj_fusion import fuse_gdn_in_proj
            from ..qwen35_fused_gdn_decode import install_qwen35_fused_gdn_decode

            fuse_gdn_in_proj(model, retain_split=True)
            install_qwen35_fused_gdn_decode(model)
        logger.info(
            "[MTP-vendored] dispatch_mtp_inject succeeded for model_type=%r sidecar=%r",
            model_type,
            mtp_sidecar,
        )
        return _DISPATCH_ATTACHED

    logger.info(
        "[MTP-vendored] dispatch_mtp_inject returned False for "
        "model_type=%r sidecar=%r; family injector rejected.",
        model_type,
        mtp_sidecar,
    )
    return _DISPATCH_REJECTED


# Codex round-G BLOCKING #3: hard cap on the executor-side MTP
# dispatch call. Sidecar loads that touch HF Hub / large safetensor
# reads can wedge on a slow network or a stuck DNS lookup; without a
# timeout, ``rapid-mlx serve --speculative-config '{"method":"mtp",
# "model":"<hf-repo>"}'`` boot can block indefinitely. Default 600s covers slow
# 4-16GB assistant downloads on a typical residential connection; an
# ops override lives at ``RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC`` for
# corp networks with mandatory proxies. Set to ``0`` to opt out of
# the timeout (matches pre-round-G behaviour — not recommended).
_MTP_DISPATCH_TIMEOUT_SEC_DEFAULT = 600.0


def _get_mtp_dispatch_timeout_sec() -> float | None:
    """Return the bounded timeout for ``_run_dispatch_mtp_inject``.

    Reads ``RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC`` env var; falls back
    to :data:`_MTP_DISPATCH_TIMEOUT_SEC_DEFAULT` (600s). Returning
    ``None`` disables the timeout (an explicit ``0`` in the env,
    for ops that want to preserve pre-round-G behaviour on locked-
    down corp networks). Any parse failure logs a warning and uses
    the default — never raises.
    """
    import os as _os

    raw = _os.environ.get("RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC")
    if raw is None:
        return _MTP_DISPATCH_TIMEOUT_SEC_DEFAULT
    try:
        parsed = float(raw)
    except ValueError:
        logger.warning(
            "[MTP-vendored] could not parse "
            "RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC=%r as a float; "
            "using default %.0fs.",
            raw,
            _MTP_DISPATCH_TIMEOUT_SEC_DEFAULT,
        )
        return _MTP_DISPATCH_TIMEOUT_SEC_DEFAULT
    if parsed <= 0.0:
        # Explicit opt-out (0 or negative). Log INFO so ops-audit
        # trails know the boot ran without the safety net.
        logger.info(
            "[MTP-vendored] RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC=%r "
            "disables the executor-side dispatch timeout.",
            raw,
        )
        return None
    return parsed


def _log_mtp_dispatch_timeout(timeout_sec: float) -> None:
    """Emit the operator-facing CRITICAL log line for an MTP dispatch
    timeout.

    Codex round-L BLOCKING #1 replaced the earlier ``os._exit(1)``
    hammer with a plain ``RuntimeError`` that :func:`_apply_mtp_
    dispatch` raises up to the caller. Rationale from the round-L
    reviewer:

    * The prior implementation killed the entire Python process —
      hostile to embedded callers, pytest sessions, and process
      supervisors that expect the interpreter to unwind cleanly
      (library code should never call ``os._exit``).
    * The startup path already surfaces the ``RuntimeError`` to
      the CLI, which exits the process normally. Bin/cli wrapping
      already handles unhandled exceptions with a nonzero exit
      status.
    * Orphan-mutation risk on the shared mlx-step executor is a
      known tradeoff, explicitly accepted: the CLI's normal exit
      still tears down the interpreter (worker thread dies with
      it), and embedded / library callers own the tradeoff of
      keeping the interpreter alive past the abort.

    Extracted so :func:`_apply_mtp_dispatch` and tests can share
    the exact operator-facing wording.
    """
    logger.critical(
        "[MTP-vendored] dispatch timed out after %.0fs — the mlx-step "
        "worker may still be mutating model in place. Raising "
        "RuntimeError to abort startup. In embedded callers the "
        "shared executor is left intact; the orphan mutation risk "
        "is scoped to the caller's choice to keep the process "
        "alive past this abort. Bump the timeout via "
        "RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC=<seconds> or set it "
        "to 0 to opt out of the safety net.",
        timeout_sec,
    )


class _MTPDraftNotAttachedError(RuntimeError):
    """The dispatch finished without attaching a draft; nothing is in flight."""


def _decide_mtp_dispatch_action(
    dispatch_result: str,
    *,
    cli_vetted_model_type: str | None,
) -> tuple[str, str | None]:
    """Production-side predicate for the ``_start_llm`` MTP dispatch gate.

    Codex round-F NIT: the test suite's replay of the gate was
    reimplementing the predicate instead of exercising a real helper,
    so the tests could pass while the boot path silently drifted.
    Extract the branch decision into a single side-effect-free helper
    that both ``_start_llm`` and the tests call directly.

    Args:
      dispatch_result: One of the ``_DISPATCH_*`` sentinels returned
        by :func:`_run_dispatch_mtp_inject`.
      cli_vetted_model_type: Value of
        ``SchedulerConfig.mtp_model_type``. When non-None, the CLI
        already read ``config.json`` on the asyncio thread and vetted
        the model_type; codex round-E blocker #2 requires the gate to
        hard-fail on ANY non-attached result in that case. When None
        (bench-harness / direct-SchedulerConfig caller), the round-D
        lenient behaviour applies: only ``_DISPATCH_REJECTED`` hard-
        fails.

    Returns:
      ``("attached", None)`` on the happy path.
      ``("continue", None)`` when the caller should proceed on plain
        autoregressive decode without emitting an error.
      ``("raise", <error message>)`` when the caller should raise
        ``RuntimeError`` with the returned message. The message
        already includes the operator-facing context (dispatch
        result, CLI-vetted model_type, etc.).

    Pure function — no logging, no exceptions. The caller decides
    whether to log the "continue" case, so the same helper can serve
    both production and unit tests without side-effect entanglement.
    """
    if dispatch_result == _DISPATCH_ATTACHED:
        return ("attached", None)

    if dispatch_result == _DISPATCH_REJECTED:
        return (
            "raise",
            "MTP speculative-config was set but the family MTP "
            "injector rejected the model. See preceding "
            "warnings for the specific failure (typical causes: "
            "MTP weights missing from the target checkpoint, "
            "unsupported model_type, sidecar path unreachable, or "
            "assistant checkpoint model_type mismatch). Refusing to "
            "boot with MTP silently disabled — remove "
            "--speculative-config to continue without MTP.",
        )

    _cli_vetted = cli_vetted_model_type is not None
    if _cli_vetted:
        return (
            "raise",
            f"MTP speculative-config was set and the CLI vetted "
            f"model_type={cli_vetted_model_type!r}, but the engine "
            f"could not attach the MTP protocol "
            f"(dispatch_result={dispatch_result!r}). This "
            "indicates a plumbing skew between the CLI "
            "eligibility gate and the engine's dispatch "
            "table — not an environment race. Refusing to "
            "boot with MTP silently disabled — remove "
            "--speculative-config to continue without MTP, "
            "or file an issue with the model_type + engine "
            "version.",
        )

    return ("continue", None)


def _apply_mtp_dispatch(
    *,
    model: Any,
    model_name: str,
    scheduler_config: Any,
    executor: Any,
    checkpoint_source: str | None = None,
) -> str:
    """Executor-side MTP dispatch step used by ``_start_llm``.

    Extracted so tests can drive the full boot-time gate end-to-end
    (codex round-G NIT #4 — an ``inspect.getsource()`` string check
    is not a runtime test). Also carries the round-G BLOCKING #3
    timeout: the executor-side dispatch runs under a bounded wait
    so a stuck HF download / DNS / sidecar load never wedges
    server startup.

    Returns the dispatch result string; the caller can key logging
    or metrics on it. Raises ``RuntimeError`` on hard-fail
    (rejected, or CLI-vetted-but-not-attached, or timeout).

    Assumes ``spec_decode == "mtp"`` — caller must gate.
    """
    import concurrent.futures as _cf

    preferred_mt = getattr(scheduler_config, "mtp_model_type", None)
    sidecar = getattr(scheduler_config, "mtp_sidecar", None)
    if preferred_mt in {"qwen4_exp", "qwen4_moe"} and sidecar is None:
        # Flash-Next stores its native MTP tensors beside the target tensors.
        # Use the exact immutable snapshot selected by this load rather than
        # resolving the mutable alias a second time or requiring users to pass
        # the target checkpoint back as an artificial sidecar.
        sidecar = checkpoint_source

    future = executor.submit(
        _run_dispatch_mtp_inject,
        model,
        model_name,
        sidecar,
        preferred_model_type=preferred_mt,
    )
    timeout = _get_mtp_dispatch_timeout_sec()
    try:
        # ``timeout=None`` matches the pre-round-G blocking wait;
        # only used when the operator explicitly sets the env var
        # to 0.
        dispatch_result = future.result(timeout=timeout)
    except _cf.TimeoutError as exc:
        # Codex round-G BLOCKING #3: convert executor-side hang
        # into a clean startup abort. Cancel the future so the
        # worker doesn't keep running past shutdown (best-effort:
        # ``future.cancel()`` is a no-op for a task that has
        # already started running).
        future.cancel()
        # Codex round-L BLOCKING #1: replaced the earlier
        # ``os._exit(1)`` process-exit hook with a plain
        # ``RuntimeError``. Library code must never terminate the
        # interpreter — it's hostile to embedded callers, pytest
        # sessions, and process supervisors that expect a clean
        # unwind. The CLI startup path already surfaces this
        # ``RuntimeError`` to the operator (main() exits with a
        # nonzero status), and embedded callers can now catch and
        # recover if they need to. See :func:`_log_mtp_dispatch_
        # timeout` for the accepted orphan-mutation tradeoff.
        #
        # Codex round-J BLOCKING #1 (still in force): do NOT call
        # ``executor.shutdown(...)`` here — the same shared
        # ``_model_load_executor`` continues to serve mlx-step
        # ops after boot, so a shutdown would break every
        # embedded caller that catches the RuntimeError and
        # tries to continue. Leave the executor untouched.
        _log_mtp_dispatch_timeout(timeout)
        raise RuntimeError(
            "MTP speculative-config dispatch timed out after "
            f"{timeout:.0f}s. Typical causes: HF Hub outage on the "
            "sidecar path, corp proxy blocking huggingface.co, or "
            "a very large assistant checkpoint on a slow link. "
            "Bump the timeout with "
            "RAPID_MLX_MTP_DISPATCH_TIMEOUT_SEC=<seconds>, or set "
            "it to 0 to disable the timeout entirely. Refusing to "
            "boot with an in-flight dispatch that could complete "
            "after the server accepts requests."
        ) from exc

    action, err_msg = _decide_mtp_dispatch_action(
        dispatch_result,
        cli_vetted_model_type=preferred_mt,
    )
    if action == "raise":
        raise _MTPDraftNotAttachedError(err_msg)
    if action == "continue":
        logger.info(
            "[MTP-vendored] dispatch soft-skipped (result=%r); "
            "continuing on plain autoregressive decode. The "
            "scheduler MTP install gate will also skip. "
            "(Non-CLI caller — no ``mtp_model_type`` set; a "
            "CLI caller would have hard-failed here.)",
            dispatch_result,
        )
    return dispatch_result


def _normalize_tool_call_arguments_for_template(messages: list[dict]) -> list[dict]:
    """Normalize OpenAI tool-call replay for templates expecting mappings.

    OpenAI's API contract has ``message.tool_calls[i].function.arguments`` as a
    JSON string, but many chat templates iterate that field as a mapping
    (e.g., ``{% for k, v in tool_call.function.arguments.items() %}``) and
    blow up on a string. Parse the JSON string back into a dict before
    handing the message list to ``apply_chat_template``; wrap non-mapping
    parsed values (``["a","b"]`` etc.) so the template still gets a dict.

    Returns a deep-copied, mutated message list; the original is left alone
    so the API surface (where ``arguments`` must remain a string) is intact.
    """
    normalized = json.loads(json.dumps(messages, default=str))
    for message in normalized:
        if message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                continue
            try:
                parsed = json.loads(arguments)
            except (json.JSONDecodeError, ValueError, TypeError):
                parsed = {"value": arguments}
            if not isinstance(parsed, dict):
                parsed = {"value": parsed}
            function["arguments"] = parsed
    return normalized


def _probe_mllm_cache_type(language_model: Any) -> str | None:
    """Return the offending cache type name when ``language_model`` is
    incompatible with MLLM continuous batching, or None if it's fine.

    "Incompatible" means ``make_prompt_cache`` returns something other than
    a list of ``KVCache`` / ``RotatingKVCache`` — currently ArraysCache (hybrid
    Qwen3.5/3.6, etc.) or MambaCache (Nemotron, Granite4). Returning a name
    instead of a bool lets the caller put the actual class in the error
    message (#352).

    The probe is best-effort; if mlx-lm raises before producing a cache list
    we return None and let the runtime path surface the real error instead
    of masking it with a misleading hybrid-incompat message.
    """
    from mlx_lm.models.cache import make_prompt_cache

    from ..mllm_cache_compat import first_incompatible_mllm_cache_type

    try:
        test_cache = make_prompt_cache(language_model)
    except Exception:
        return None
    if not test_cache:
        return None
    return first_incompatible_mllm_cache_type(test_cache)


def _check_mllm_kv_quantization(scheduler_config: Any, model_name: str) -> None:
    """MLLM-lane capability gate for quantized KV caches (#78).

    The MLLM continuous-batching lane has no quantized-KV wiring
    (``MLLMSchedulerConfig`` carries no quantization knobs). An
    operator-explicit request therefore fails before weights load and
    before the port reports ready; auto/profile-selected quantization
    (e.g. the ``--reasoning`` int8 pin) serves bf16 with a warning
    instead of staying silent.
    """
    if not getattr(scheduler_config, "kv_cache_quantization", False):
        return
    if getattr(scheduler_config, "kv_cache_dtype_explicit", False):
        from ..kv_cache_dtype import KVCacheQuantizationUnsupportedError

        raise KVCacheQuantizationUnsupportedError(
            requested=getattr(scheduler_config, "kv_cache_dtype", "int8"),
            model_name=model_name,
            family_reason=(
                "the multimodal (MLLM) serving lane has no quantized "
                "KV-cache path, so the request would be silently ignored"
            ),
        )
    logger.warning(
        "[kv-cache] quantized KV cache (auto-selected) is not available on "
        "the MLLM serving lane for '%s'; serving a bf16 KV cache.",
        model_name,
    )


def _resolve_mllm_cache_policy(
    cache_type: str | None,
    max_num_seqs: int,
    prefill_batch_size: int,
    completion_batch_size: int,
) -> tuple[int, int, int, bool]:
    """Return safe MLLM batch limits and ArraysCache admission policy."""
    if cache_type == "ArraysCache":
        return 1, 1, 1, True
    return max_num_seqs, prefill_batch_size, completion_batch_size, False


_CHANNEL_TO_STRING = {
    Channel.CONTENT: "content",
    Channel.REASONING: "reasoning",
    Channel.TOOL_CALL: "tool_call",
}

_OUTPUT_ROUTER_ALLOWLIST = {"gemma4", "harmony"}


def _channel_name(channel: Channel) -> str:
    """Convert router channel enum values to GenerationOutput.channel strings."""
    return _CHANNEL_TO_STRING[channel]


def _resolve_mllm_prefill_step_size(
    user_value: int | None,
    *,
    text_default: int,
    mllm_default: int,
) -> int:
    """Apply the MLLM ``prefill_step_size`` bump-policy (#682).

    A 1920×1080 screenshot decoded by Qwen3-VL produces ~2200 vision
    tokens — past the 2048 text-LLM default that ``SchedulerConfig``
    ships with. The per-batch cap in
    ``mllm_batch_generator._process_prompts`` would otherwise fire
    silently and surface as ``finish_reason="length"`` + empty content
    (#682).

    Policy:
    - ``None`` or value equal to ``text_default`` → ``mllm_default``
      (the Desktop-sidecar happy path).
    - Any other value → honored as-is (memory-constrained operators
      and high-end deployments keep their explicit choice; codex r2
      MAJOR contract).

    Trade-off: a user who explicitly picks exactly ``text_default``
    on a VLM is treated as "took the default" and gets bumped. Closing
    #682 outweighs the rare operator who deliberately wants the text
    default on VLM. Operators who want the smaller value can pick any
    nearby number (e.g. 2049) and it's honored.

    Args:
        user_value: ``getattr(scheduler_config, "prefill_step_size", None)``
            — ``None`` covers both "no scheduler_config" and "config
            object without the attribute".
        text_default: ``SchedulerConfig.prefill_step_size``'s
            dataclass default (the CLI default).
        mllm_default: ``MLLMSchedulerConfig.prefill_step_size``'s
            dataclass default (the MLLM-tuned value).

    Returns:
        The resolved ``prefill_step_size`` for the MLLM scheduler.
    """
    if user_value is None or user_value == text_default:
        return mllm_default
    return user_value


def _resolve_mllm_vision_prefill_token_budget(
    prefill_step_size: int,
    *,
    configured: int | None,
    mllm_default: int,
) -> int:
    """Keep vision admission safe without limiting larger operator budgets."""
    if configured is not None:
        return configured
    return max(prefill_step_size, mllm_default)


def _compute_metal_cache_limit(soft_limit_bytes: int) -> int:
    """Pick a Metal free-cache size that scales with the device's working set.

    The free cache holds memory that was freed by Python objects but not yet
    returned to the GPU. A larger cache speeds up subsequent allocations
    (KV cache churn, prefix cache moves) but caps the budget that inference
    can grow into under load.

    Old behavior (hardcoded 32 GB) was sized for big machines: comfortable on
    M3 Ultra 256GB (15% of soft limit), but allowed cache to grow to ~50% of
    the soft limit on M2 Max 96GB, leaving insufficient room for a 35B model
    + accumulated prefix cache + transient prefill allocations. Small machines
    hit memory pressure → macOS paging → catastrophic slowdown.

    Scale to 25% of the soft allocation limit, capped at 32 GiB (no change for
    big machines), floored at 2 GiB (avoid degenerate cache on small machines).
    Clamp to soft_limit to preserve MLX's implicit cache ≤ memory invariant on
    pathologically tiny devices.
    """
    from ..lattice.memory import memory_policy

    return memory_policy().metal_cache_limit(soft_limit_bytes)


# Check for guided generation availability
try:
    from ..api.guided import GuidedGenerator, is_guided_available

    HAS_GUIDED = is_guided_available()
except ImportError:
    HAS_GUIDED = False
    GuidedGenerator = None


class MLLMModelWrapper:
    """
    Wrapper for MLLM models to make them compatible with BatchGenerator.

    BatchGenerator expects model output to be subscriptable (logits array),
    but MLLM models return LanguageModelOutput objects. This wrapper extracts
    the logits from the output.

    Also handles Gemma 3's required pixel_values argument by injecting None
    for text-only requests.
    """

    def __init__(self, model):
        self._model = model
        # Detect if this is a Gemma 3 model (requires pixel_values as positional arg)
        self._is_gemma3 = (
            hasattr(model, "model_type")
            and "gemma3" in str(getattr(model, "model_type", "")).lower()
        )

    def __call__(self, *args, **kwargs):
        """Call the model and extract logits from LanguageModelOutput."""
        # Gemma 3 requires pixel_values as a positional argument, unlike Qwen
        # which makes it optional. Inject pixel_values=None for text-only requests.
        if self._is_gemma3 and "pixel_values" not in kwargs:
            kwargs["pixel_values"] = None

        output = self._model(*args, **kwargs)
        # If output has logits attribute, return just the logits
        if hasattr(output, "logits"):
            return output.logits
        return output

    def __getattr__(self, name):
        """Forward all other attributes to the wrapped model."""
        return getattr(self._model, name)


@functools.cache
def _qwen36_text_arrays_cache_type() -> type:
    """Return the text scheduler cache type with the VLM window API.

    ``mlx_lm``'s batch generator recognizes only its own ``ArraysCache``
    namespace, while the already-loaded Qwen3.6 language module calls the
    additional ``update_window`` method owned by ``mlx_vlm``.  Constructing a
    plain text-runtime cache therefore passes batching admission but fails on
    the first linear-attention forward.  The vision runtime also recognizes
    empty singleton recurrent caches by nominal type before extracting a row;
    without that identity it replaces the empty recurrent cache with a KV
    cache.  A narrow dual-namespace subclass gives both sides the contract they
    require without replacing weights or copying recurrent state.  Cache the
    class itself so every layer and request shares one stable runtime type.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache

    # VENDOR-DEVIATION(dual-namespace): keep both VLM cache identities during
    # the staged cutover.  The already-loaded upstream Qwen language module
    # still performs nominal ``isinstance`` checks, while the vendored
    # engine/adapters perform the same checks against their own namespace.
    # Both parents are byte-identical and the concrete methods below remain
    # authoritative, so this bridge shares state rather than copying it.
    from mlx_vlm.models.cache import ArraysCache as UpstreamVLMCompatArraysCache

    from rapid_mlx.models.mlx_vlm_vendored.cache import (
        ArraysCache as VendoredVLMCompatArraysCache,
    )

    class Qwen36TextArraysCache(
        ArraysCache,
        UpstreamVLMCompatArraysCache,
        VendoredVLMCompatArraysCache,
    ):
        # Keep B=1 requests on singleton caches: a 1-row BatchKVCache makes
        # the shared language module extract/merge a row on every token.
        _rapid_native_batch_surface = True

        def update_window(self, index, source, width, *, lengths=None):
            width = int(width)
            length = source.shape[1] - width
            if width < 0 or length < 0:
                raise ValueError("Invalid causal cache window width.")
            if lengths is None:
                state = mx.contiguous(source[:, length : length + width])
            else:
                positions = mx.clip(lengths, 0, length)[:, None] + mx.arange(width)
                positions = positions.reshape(
                    *positions.shape, *([1] * (source.ndim - 2))
                )
                state = mx.take_along_axis(source, positions, axis=1)
            self.cache[index] = state
            return state

        def extract(self, idx):
            # mlx-lm's base implementation constructs ``ArraysCache``
            # explicitly. That silently drops ``update_window`` when the
            # scheduler saves a completed row for prefix reuse, so the next
            # warm request regresses to the same first-forward crash.
            cache = type(self)(len(self.cache))
            cache.cache = [
                None if value is None else value[idx : idx + 1] for value in self.cache
            ]
            return cache

    # A saved conversation names its cache classes; this one has no module-level
    # name to look up.
    from ..memory_cache import register_cache_class

    return register_cache_class(Qwen36TextArraysCache)


def _text_scheduler_cache(cache: Any) -> Any | None:
    """The text scheduler's own container for one vision-runtime cache.

    Vision language modules keep their state in the caches they are given, and
    nearly all use the same three layouts as the text runtime; only the
    container classes differ. None means the layout is not one of them.
    """
    from mlx_lm.models import cache as text

    from ..models.mlx_vlm_vendored import cache as vendored

    namespaces: list[Any] = [text, vendored]
    try:
        from mlx_vlm.models import cache as upstream
    except ImportError:
        pass
    else:
        namespaces.append(upstream)
    # Exact types only: a subclass may keep state these do not carry over.
    for namespace in namespaces:
        if type(cache) is namespace.KVCache:
            return text.KVCache()
        # A window with pinned tokens (``keep``) cannot be batched.
        if type(cache) is namespace.RotatingKVCache and not cache.keep:
            return text.RotatingKVCache(max_size=cache.max_size)
        if type(cache) is namespace.ArraysCache:
            return _qwen36_text_arrays_cache_type()(size=len(cache.cache))
    return None


def _carry_right_padding(given: list[Any], cache: Any, read: int) -> None:
    """Hand the padding still to be removed to caches that replaced ``given``.

    Prompt chunks of unequal length are padded on the right, and each cache
    remembers by how much until ``finalize()`` moves that padding out of the way.
    The Qwen3.5 language module reads rows of unequal length one by one and puts
    newly merged caches into the list, which do not know about it. The padding
    then stays in the conversation as if it had been read: the cache is longer
    than its tokens, and cutting it back to a prefix shared with another session
    leaves tokens of this one behind.
    """
    for index, before in enumerate(given):
        after = cache[index]
        if after is before:
            continue
        padding = getattr(before, "_right_padding", None)
        if padding is not None:
            after._right_padding = padding
        # Recurrent layers count the tokens left to read in each row instead.
        lengths = getattr(before, "lengths", None)
        if lengths is not None:
            after.lengths = lengths - read


class SharedTextModel(MLLMModelWrapper):
    """A loaded vision model's language module, for the text scheduler.

    Only cache construction changes. Forward calls use the already-loaded
    language module and therefore the exact same weights and operations.
    """

    def __init__(self, model):
        super().__init__(model)
        import mlx.nn as nn

        # The private values of a model no request has used yet. nn.Module keeps
        # arrays and containers as items, everything else as attributes.
        values = dict(model) if isinstance(model, dict) else {}
        values.update(getattr(model, "__dict__", {}))
        self._unused_state = {
            name: value
            for name, value in values.items()
            if name.startswith("_") and not isinstance(value, nn.Module)
        }

    def __call__(self, *args, **kwargs):
        # Language modules keep some request state on themselves rather than in
        # the request cache: positions, and for some models a mask. Media
        # requests own those values, so a text forward runs with those of an
        # unused model and its own positions, and then puts theirs back.
        # Nothing is kept from one text forward to the next, which can be
        # another prompt. Both schedulers run on one single-thread executor, so
        # the swap is atomic.
        cache = args[1] if len(args) > 1 else kwargs.get("cache")
        given = list(cache) if isinstance(cache, list) else []
        own = {**self._unused_state, **self._text_positions(args, kwargs)}
        missing = object()
        previous = {name: getattr(self._model, name, missing) for name in own}
        self._set_state(own)
        try:
            output = super().__call__(*args, **kwargs)
            if given:
                inputs = args[0] if args else kwargs["inputs"]
                _carry_right_padding(given, cache, inputs.shape[1])
            return output
        finally:
            self._set_state({n: v for n, v in previous.items() if v is not missing})
            for name, value in previous.items():
                if value is missing:
                    delattr(self._model, name)

    def _set_state(self, values: dict[str, Any]) -> None:
        missing = object()
        for name, value in values.items():
            if getattr(self._model, name, missing) is not value:
                setattr(self._model, name, value)

    @staticmethod
    def _text_positions(args, kwargs) -> dict[str, Any]:
        """The MRoPE state of a text forward, one row per batch row.

        ``_position_ids`` serves a forward that starts a prompt and counts from
        zero, on all three axes alike. Any later one adds ``_rope_deltas`` to
        its cache offsets, and text has none. Left to itself the language module
        derives both in its first forward and keeps them, which goes wrong when
        the batch later grows, when the next prompt is longer, and when the
        first forward continues a conversation restored from disk.
        """
        inputs = args[0] if args else kwargs.get("inputs")
        shape = getattr(inputs, "shape", None)
        if not shape or len(shape) < 2:
            return {"_position_ids": None, "_rope_deltas": None}
        import mlx.core as mx

        rows, length = shape[:2]
        return {
            "_position_ids": mx.broadcast_to(
                mx.arange(length, dtype=mx.int32), (3, rows, length)
            ),
            "_rope_deltas": mx.zeros((rows, 1), dtype=mx.int32),
        }

    def make_cache(self):
        from mlx_lm.models.cache import make_prompt_cache

        caches = [_text_scheduler_cache(c) for c in make_prompt_cache(self._model)]
        if not caches or any(cache is None for cache in caches):
            raise TypeError("the text scheduler has no container for this cache")
        return caches


# Families whose sessions answer the same beside a much longer one as alone,
# checked with a tiny model per family. Others take one position for the whole
# batch, from its first or longest row, so a model that has not been checked
# keeps its text on the vision scheduler. Names are those of the module that
# defines the language model.
_ROWS_ARE_INDEPENDENT = frozenset(
    {
        "aya_vision",
        "cohere_compass",
        "deepseek_vl_v2",
        "deepseekocr",
        "fastvlm",
        "gemma3",
        "gemma3n",
        "gemma4",
        "glm4v",
        "glm_ocr",
        "granite4_vision",
        "granite_vision",
        "idefics2",
        "idefics3",
        "internvl_chat",
        "kimi_k25",
        "kimi_vl",
        "lfm2_vl",
        "llava",
        "llava_bunny",
        "llava_next",
        "llava_onevision",
        "llmjpvl",
        "locateanything",
        "minicpmv4_6",
        "minicpmv4_7",
        "minimax_m3_vl",
        "mistral3",
        "molmo_point",
        "multi_modality",
        "muse_glimmer",
        "paddleocr_vl",
        "phi4_siglip",
        "pixtral",
        "qwen2_5_vl",
        "qwen2_vl",
        "qwen3",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_omni_moe",
        "qwen3_vl",
        "qwen3_vl_moe",
    }
)
# The newer Mistral text models scale attention by the first row's position.
_ONE_POSITION_FOR_ALL_ROWS = frozenset({"ministral3", "mistral4"})


def _rows_are_independent(language_model: Any) -> bool:
    if getattr(language_model, "model_type", None) in _ONE_POSITION_FOR_ALL_ROWS:
        return False
    # LongRoPE picks one set of frequencies for the batch, from its longest row.
    parts = language_model.modules() if hasattr(language_model, "modules") else ()
    if any(type(part).__name__ == "SuScaledRoPE" for part in parts):
        return False
    for cls in type(language_model).__mro__:
        # A patch may have put a subclass of its own in front.
        if cls.__module__.startswith(("mlx_vlm.models.", "rapid_mlx.models.")):
            return not _ROWS_ARE_INDEPENDENT.isdisjoint(cls.__module__.split("."))
    return False


def _can_share_with_text_scheduler(language_model: Any) -> bool:
    """Whether this module can serve text apart from the vision model.

    Every cache it builds needs a text scheduler container. A module that holds
    its vision model writes to it in a forward and takes its mask from it, so
    Falcon Perception, for one, keeps all requests on the vision scheduler.
    """
    if getattr(language_model, "_parent_model_ref", None) is not None:
        return False
    if not _rows_are_independent(language_model):
        return False
    try:
        SharedTextModel(language_model).make_cache()
    except Exception:
        logger.debug("Text requests stay on the vision scheduler", exc_info=True)
        return False
    return True


class BatchedEngine(BaseEngine):
    """
    Batched engine for continuous batching.

    This engine provides better throughput when serving multiple
    concurrent users by batching requests together.

    For MLLM (multimodal) models, this engine uses MLLMScheduler
    which handles images and videos alongside text generation.
    """

    def __init__(
        self,
        model_name: str,
        trust_remote_code: bool | None = None,
        scheduler_config: Any | None = None,
        stream_interval: int = 1,
        force_mllm: bool = False,
        gpu_memory_utilization: float | None = None,
        *,
        adapter_path: str | None = None,
        loop: tuple[int, str | None] | None = None,
        loop_adaptive: bool | None = None,
        force_text: bool = False,
        force_hybrid: bool = False,
        no_hybrid: bool = False,
        force_spec_decode: bool = False,
        no_spec_decode: bool = False,
        force_openai_harmony_streaming: bool = False,
        no_openai_harmony_streaming: bool = False,
        enable_disk_stream: bool = False,
        disk_stream_cache_gb: float = 1.0,
        chat_template_id: str | None = None,
        profile_name: str | None = None,
        serving_lane_reason: str | None = None,
        prefix_cache_model_name: str | None = None,
    ):
        """
        Initialize the batched engine.

        Args:
            model_name: HuggingFace model name or local path
            trust_remote_code: Explicit repository-code consent; None uses the process
                opt-in (disabled by default)
            scheduler_config: Optional scheduler configuration
            stream_interval: Tokens to batch before streaming (1=every token)
            force_mllm: Force loading as MLLM even if not auto-detected
            gpu_memory_utilization: Fraction of device memory for Metal allocation
                limit and emergency threshold (0.0-1.0). ``None`` (default)
                selects a per-model budget automatically (#2858): the limit is
                sized to the measured weight footprint plus runtime headroom,
                clamped to ``[0.90, 0.97]`` of the device working-set budget.
                An explicit value is honored verbatim (advanced override).
            force_text: Keyword-only. Force loading as text-only LLM even when
                auto-detection would route as MLLM (#393 escape hatch).
                Mutually exclusive with ``force_mllm`` — caller is responsible
                for not setting both. Keyword-only to avoid shifting
                positional-arg semantics for existing callers.
            force_hybrid / no_hybrid: Keyword-only. SOP §10 routing
                escape hatches for ``ModelConfig.is_hybrid``. Forwarded
                to ``EngineConfig`` and applied by ``EngineCore.__init__``
                right after auto-detection. Mutually exclusive.
            force_spec_decode / no_spec_decode: Keyword-only. SOP §10
                routing escape hatches for
                ``ModelConfig.supports_spec_decode``. Mutually exclusive.
            enable_disk_stream: Keyword-only. ``--disk-stream`` (PRD-
                rapid-mlx-integration.md). Loads the model lazily and
                installs ``rapid_mlx.disk_stream_patch`` on its MoE blocks
                in ``_start_llm``, before the model is handed to
                ``AsyncEngineCore``. Strictly opt-in; default False keeps
                every existing caller's behavior unchanged.
            disk_stream_cache_gb: Keyword-only. Byte budget (GB) for the
                disk-stream expert LRU cache. Only used when
                ``enable_disk_stream`` is True.
            chat_template_id: Keyword-only model-profile prompt contract.
                Control-plane callers pass this when ``model_name`` is a local
                snapshot path whose originating profile is already known.
            profile_name: Optional registry/alias identity retained for
                operator-facing diagnostics after ``model_name`` resolves to a
                local snapshot. It never changes model loading or cache keys.
            serving_lane_reason: Machine-readable reason from the shared
                serving-lane decision. Kept on the live engine so model and
                residency APIs report the decision that was actually loaded.
            prefix_cache_model_name: Server snapshot directory's display name
                when the checkpoint is loaded using a different path.
        """
        self._loop = loop
        self._loop_adaptive = loop_adaptive
        if loop is not None:
            from ..pflash import PFlashConfig
            from ..scheduler import SchedulerConfig

            sc = scheduler_config or SchedulerConfig()
            if (
                force_mllm
                or force_spec_decode
                or sc.spec_decode != "none"
                or sc.enable_suffix_decoding
            ):
                raise ValueError(
                    "--loop requires text-only serving without speculative decoding"
                )
            force_text = no_spec_decode = True
            scheduler_config = replace(
                sc,
                enable_prefix_cache=False,
                use_paged_cache=False,
                pflash_config=PFlashConfig(),
                kv_disk_checkpoint_interval=0,
            )
        self._adapter = None
        self._adapter_cache_scope: ExitStack | None = None
        if adapter_path is not None:
            from ..lora_adapter import reject_adapter_options, validate_adapter

            reject_adapter_options(
                mllm=force_mllm or (not force_text and is_mllm_model(model_name)),
                disk_stream=enable_disk_stream,
                speculative=force_spec_decode
                or getattr(scheduler_config, "spec_decode", "none")
                not in (None, "none"),
            )
            self._adapter = validate_adapter(adapter_path, model_name)
            logger.warning(
                "--adapter disables persisted caches to prevent cross-adapter KV reuse; "
                "automatic MTP/speculative decoding is disabled"
            )
            no_spec_decode = True
        self._model_name = model_name
        self._prefix_cache_model_name = prefix_cache_model_name or model_name
        self._profile_name = profile_name or model_name
        if chat_template_id is None:
            from ..model_aliases import resolve_profile

            profile = resolve_profile(model_name)
            chat_template_id = profile.chat_template_id if profile is not None else None
        self._chat_template_id = chat_template_id
        # Lazily resolved by ``_muse_wire_model()`` — gates the ATEM
        # channel demux in ``clean_output_text`` on the SERVING MODEL's
        # checkpoint model_type, never on output bytes (codex r6 #1).
        self._is_muse_wire: bool | None = None
        self._trust_remote_code = trust_remote_code
        self._scheduler_config = scheduler_config
        self._stream_interval = stream_interval
        self._gpu_memory_utilization = gpu_memory_utilization
        self._force_hybrid = force_hybrid
        self._no_hybrid = no_hybrid
        self._enable_disk_stream = enable_disk_stream
        self._disk_stream_cache_gb = disk_stream_cache_gb
        self._force_spec_decode = force_spec_decode
        self._no_spec_decode = no_spec_decode
        # #516 — auto-routing escape hatches for the HarmonyStreamingRouter
        # auto-upgrade introduced in PR #515. Mutually exclusive (CLI
        # enforces; engine accepts and asserts defensively at use time).
        self._force_openai_harmony_streaming = force_openai_harmony_streaming
        self._no_openai_harmony_streaming = no_openai_harmony_streaming
        # Remember whether the operator EXPLICITLY forced the vision lane.
        # The automatic text-only degrade (#393/#1187) fires only for
        # AUTO-detected MLLM routing; an explicit ``--mllm`` is a deliberate
        # demand for the vision lane, so a missing vision tower must hard-fail
        # for that operator rather than silently degrade behind their back.
        self._force_mllm = force_mllm
        if force_text:
            # User explicitly opted out of MLLM routing. Skip the probe
            # entirely so a False from auto-detection can't be overridden
            # by a future config-based True.
            self._is_mllm = False
        else:
            self._is_mllm = force_mllm or is_mllm_model(model_name)
        if serving_lane_reason is not None:
            validate_serving_lane_reason(
                serving_lane_reason,
                is_mllm=self._is_mllm,
            )
        self._serving_lane_reason = serving_lane_reason
        self._tool_logits_processor_factory = None

        self._model = None
        self._processor = None  # For MLLM
        self._tokenizer = None  # For LLM
        self._engine = None  # AsyncEngineCore for LLM
        self._mllm_scheduler = None  # MLLMScheduler for MLLM
        self._mllm_native_text_engine = False
        self._model_load_executor = None  # mlx-step worker (#170)
        self._mllm_instance = None  # MLXMultimodalLM instance
        # The MLLM lane has no text EngineCore/model_config to query. Set this
        # from the loaded language backbone's concrete cache probe instead.
        self._mllm_is_hybrid: bool | None = None
        # Exact CPU-side render/tokenization reuse.  This is deliberately
        # independent from device prefix state: model reload clears it and an
        # uncertain input identity simply misses.
        self._prompt_host_cache = PromptHostCache()
        self._loaded = False
        self._engine_started = False  # Track if engine loop is running
        self._start_time: float | None = None

        # Atomic admission counter. Tracks in-flight requests admitted
        # via ``check_admission``; released by
        # ``release_admission_reservation`` once the route handler is
        # done (response sent / streaming generator closed). The cap
        # check + bump runs under ``_admission_lock`` so two concurrent
        # route handlers cannot both pass admission at ``cap-1`` — the
        # race codex R2 flagged on the streaming path.
        # ``threading.Lock`` (not ``asyncio.Lock``) because the scheduler
        # step thread also calls these methods in defence-in-depth
        # checks; an asyncio lock would only serialise the event loop.
        self._admission_lock = threading.Lock()
        self._admission_reservations = 0
        self._admission_tokens: set[str] = set()
        self._admission_tasks: dict[str, asyncio.Task] = {}
        self._admission_owner_done_at: dict[str, float] = {}
        self._lifecycle_aborted_tasks: weakref.WeakSet[asyncio.Task] = weakref.WeakSet()
        self._generation_paused = False
        self._generation_pause_mode: str | None = None
        # Guided decoding runs outside the continuous scheduler on the
        # model-owning executor. Keep the same request-owned lifecycle shape:
        # a public id maps to a thread-safe stop token, and the worker observes
        # that token only at safe prefill/decode boundaries.
        self._guided_requests_lock = threading.Lock()
        self._guided_abort_events: dict[str, threading.Event] = {}
        self._guided_owner_tasks: dict[str, asyncio.Task] = {}
        self._guided_stopping = False
        self._tool_grammar_futures_lock = threading.Lock()
        self._tool_grammar_futures: set[Future] = set()

    def track_tool_grammar_build(self, future: Future) -> None:
        """Keep a shielded grammar build visible to model teardown."""
        with self._tool_grammar_futures_lock:
            self._tool_grammar_futures.add(future)

        def forget(done: Future) -> None:
            with self._tool_grammar_futures_lock:
                self._tool_grammar_futures.discard(done)

        future.add_done_callback(forget)

    async def _drain_tool_grammar_builds(self) -> tuple[Future, ...]:
        """Bound unload waiting without cancelling native compilation/admission."""
        lock = getattr(self, "_tool_grammar_futures_lock", None)
        if lock is None:
            return ()
        deadline = asyncio.get_running_loop().time() + TOOL_GRAMMAR_DRAIN_SECONDS
        while True:
            with lock:
                pending = tuple(self._tool_grammar_futures)
            if not pending:
                return ()
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return pending
            # wait_for would cancel wrapped futures and release compile admission
            # while a native build still runs. Keep the group alive on timeout;
            # return_exceptions also consumes errors from late completions.
            group = asyncio.gather(
                *(asyncio.wrap_future(future) for future in pending),
                return_exceptions=True,
            )
            done, _ = await asyncio.wait((group,), timeout=remaining)
            if not done:
                with lock:
                    return tuple(self._tool_grammar_futures)

    def _bind_prompt_host_cache(self, async_engine: Any) -> None:
        """Share the host cache with a concrete scheduler when one exists."""

        scheduler = getattr(getattr(async_engine, "engine", None), "scheduler", None)
        host_cache: PromptHostCache | None = getattr(self, "_prompt_host_cache", None)
        if scheduler is not None and host_cache is not None:
            scheduler.prompt_host_cache = host_cache

    @property
    def model_name(self) -> str:
        """Get the internal identity, including the full startup adapter digest."""
        adapter = getattr(self, "_adapter", None)
        return adapter.cache_identity(self._model_name) if adapter else self._model_name

    @property
    def serving_lane(self) -> str:
        """The live request lane exposed to capability consumers."""
        return "vision" if self._is_mllm else "text"

    @property
    def concurrent_text_requests(self) -> bool | None:
        """Whether the live scheduler can run text-only requests concurrently.

        Unknown before ``start()`` completes (``_loaded``) or when no
        multimodal scheduler is available.
        The vision lane may use either a native text or multimodal scheduler.
        """
        if not getattr(self, "_loaded", False):
            return None
        if not getattr(self, "_is_mllm", False) or getattr(
            self, "_mllm_native_text_engine", False
        ):
            from ..scheduler import SchedulerConfig

            config = getattr(self, "_scheduler_config", None) or SchedulerConfig()
            return getattr(config, "max_num_seqs", 1) > 1
        scheduler = getattr(self, "_mllm_scheduler", None)
        if scheduler is not None:
            return getattr(getattr(scheduler, "config", None), "max_num_seqs", 1) > 1
        return None

    @property
    def startup_fallback(self) -> str | None:
        """Closed token for an optional startup step that was skipped."""
        core = getattr(getattr(self, "_engine", None), "engine", None)
        return getattr(self, "_startup_fallback", None) or getattr(
            core, "startup_fallback", None
        )

    @property
    def serving_lane_reason(self) -> str | None:
        """Stable reason supplied by the shared serving-lane contract."""
        return self._serving_lane_reason

    @property
    def is_mllm(self) -> bool:
        """Check if this is a multimodal model."""
        return self._is_mllm

    def check_admission(self) -> None:
        """Atomic admission gate that *reserves* a slot on success.

        Under ``_admission_lock``, compares
        ``_admission_reservations`` to ``max_concurrent_requests``;
        if the cap is reached, raises ``BackpressureError``; otherwise
        bumps the counter so a second concurrent caller sees the cap
        immediately. Closes the streaming race codex R2 flagged where
        two requests at ``cap-1`` could both pass a plain check-then-
        act gate and then have the loser raise ``BackpressureError``
        *inside* the response generator (which would degrade to a 200
        SSE error chunk instead of a clean HTTP 503).

        The reservation counter is authoritative for the cap — the
        scheduler's own ``len(requests) >= cap`` check in
        ``Scheduler.add_request`` is retained as defence in depth (a
        direct ``add_request`` caller that bypasses the engine would
        still hit it) but the route-handler path lives entirely on
        this counter, so a request never double-counts.

        The caller MUST call ``release_admission_reservation`` exactly
        once per successful ``check_admission`` — when the request is
        finished (response sent, generator closed, validation error,
        whatever). ``_disconnect_guard`` and ``_wait_with_disconnect``
        do this from a ``finally`` clause so route handlers don't have
        to thread it manually.
        """
        from ..scheduler import BackpressureError

        if self._is_mllm and self._mllm_scheduler is not None:
            cap = getattr(self._mllm_scheduler.config, "max_concurrent_requests", None)
        else:
            # ``self._engine`` is an ``AsyncEngineCore`` wrapper; the
            # actual ``Scheduler`` lives on its inner ``EngineCore`` —
            # ``self._engine.engine.scheduler``. The old
            # ``getattr(self._engine, "scheduler", None)`` lookup
            # silently returned ``None`` because ``AsyncEngineCore``
            # does not expose ``scheduler`` directly, so the LLM
            # admission gate was a no-op (codex R4 BLOCKER: streaming
            # text requests at cap were degrading to 200 SSE error
            # chunks instead of the intended 503 + Retry-After).
            inner_engine = (
                getattr(self._engine, "engine", None) if self._engine else None
            )
            scheduler = getattr(inner_engine, "scheduler", None)
            if scheduler is None:
                # Cold-start / pre-load window — the scheduler may not
                # exist yet but a burst of streaming requests can
                # still pour in. Fall back to the configured cap from
                # ``self._scheduler_config`` so the reservation
                # counter enforces backpressure even before
                # ``_start_llm``/``_start_mllm`` finishes (codex R6
                # P2: without this, cold-start requests slipped past
                # admission and the late ``BackpressureError`` from
                # ``add_request`` degraded to a 200 SSE error chunk).
                # When the engine was constructed without an explicit
                # ``scheduler_config`` (e.g. ``load_model`` defaults,
                # tests, or programmatic ``BatchedEngine(...)``
                # callers), ``self._scheduler_config`` is ``None`` —
                # use the dataclass default so the gate still
                # enforces 256 instead of silently degrading to a
                # no-op (codex R10 P2).
                from ..scheduler import SchedulerConfig

                sc = self._scheduler_config
                if sc is None:
                    sc = SchedulerConfig()
                cap = getattr(sc, "max_concurrent_requests", None)
            else:
                cap = getattr(scheduler.config, "max_concurrent_requests", None)

        with self._admission_lock:
            self._reconcile_orphaned_reservations_locked()
            if getattr(self, "_generation_paused", False):
                raise BackpressureError(
                    "generation is paused for a model lifecycle operation"
                )
            if cap is not None and cap > 0 and self._admission_reservations >= cap:
                raise BackpressureError(
                    f"max_concurrent_requests={cap} reached "
                    f"(currently {self._admission_reservations} in-flight)"
                )
            self._admission_reservations += 1
            tokens: set[str] | None = getattr(self, "_admission_tokens", None)
            if tokens is None:
                tokens = set()
                self._admission_tokens = tokens
            token = uuid.uuid4().hex
            tokens.add(token)
            try:
                owner = asyncio.current_task()
            except RuntimeError:
                owner = None
            if owner is not None:
                # A task may survive a handled cancellation and later make a
                # new request. Do not let an old replacement marker bleed into
                # the new admission; the active cancellation path consumes it
                # at the route boundary before it can re-enter here.
                getattr(self, "_lifecycle_aborted_tasks", set()).discard(owner)
                tasks: dict[str, asyncio.Task] | None = getattr(
                    self, "_admission_tasks", None
                )
                if tasks is None:
                    tasks = {}
                    self._admission_tasks = tasks
                tasks[token] = owner

                def on_owner_done(_task: asyncio.Task) -> None:
                    self._mark_owner_done(token, owner)

                owner.add_done_callback(on_owner_done)
            context = _admission_token_context.get()
            stack = context[1] if context is not None and context[0] == id(self) else ()
            _admission_token_context.set((id(self), (*stack, token)))
            _admission_engine_context.set(self)

    def release_admission_reservation(self) -> None:
        """Release a slot reserved by ``check_admission``.

        Idempotent below zero — a stray extra release (e.g. both
        success path and a finally clause firing on an unusual
        cancellation) cannot corrupt the cap accounting.
        """
        with self._admission_lock:
            context = _admission_token_context.get()
            stack = context[1] if context is not None and context[0] == id(self) else ()
            token = stack[-1] if stack else None
            self._consume_admission_token_locked(token, stack)

    def _consume_admission_token_locked(
        self,
        token: str | None,
        context_stack: tuple[str, ...],
        *,
        clear_context: bool = True,
    ) -> None:
        """Release one route reservation while holding ``_admission_lock``."""

        tokens: set[str] = getattr(self, "_admission_tokens", set())
        consumed_token: str | None = None
        if token is not None and token in tokens:
            tokens.remove(token)
            consumed_token = token
            self._admission_reservations -= 1
        elif token is None and tokens:
            # The historical API permits release from a task that did not
            # inherit the reservation context.
            consumed_token = tokens.pop()
            self._admission_reservations -= 1
        elif not tokens and self._admission_reservations > 0:
            # Minimal engine doubles created before lifecycle tokens still
            # exercise the public counter-based release contract.
            self._admission_reservations -= 1
        if consumed_token is not None:
            getattr(self, "_admission_tasks", {}).pop(consumed_token, None)
            getattr(self, "_admission_owner_done_at", {}).pop(consumed_token, None)
        if clear_context and token is not None and token in context_stack:
            remaining = tuple(value for value in context_stack if value != token)
            _admission_token_context.set((id(self), remaining) if remaining else None)
            if not remaining:
                _admission_engine_context.set(None)

    def _current_admission_token(self) -> str | None:
        context = _admission_token_context.get()
        if context is None or context[0] != id(self) or not context[1]:
            return None
        return context[1][-1]

    def _ensure_generation_admission(self) -> tuple[str, bool]:
        """Return an active token, reserving one for direct/repeated calls."""

        token = self._current_admission_token()
        with self._admission_lock:
            if token is not None and token in self._admission_tokens:
                return token, False
        self.check_admission()
        token = self._current_admission_token()
        if token is None:  # pragma: no cover - check_admission always publishes it
            raise RuntimeError("admission reservation did not publish a token")
        return token, True

    def bind_admission_task(self, task: asyncio.Task) -> None:
        """Transfer a route reservation to its actual generation task."""

        token = self._current_admission_token()
        if token is None:
            return
        with self._admission_lock:
            if token in getattr(self, "_admission_tokens", set()):
                self._admission_tasks[token] = task
                getattr(self, "_admission_owner_done_at", {}).pop(token, None)

    def _mark_owner_done(self, token: str, owner: asyncio.Task) -> None:
        """Record when an unbound route-task reservation lost its owner."""

        with self._admission_lock:
            if getattr(self, "_admission_tasks", {}).get(token) is owner:
                done_at = getattr(self, "_admission_owner_done_at", None)
                if done_at is None:
                    done_at = {}
                    self._admission_owner_done_at = done_at
                done_at[token] = time.monotonic()

    def _reconcile_orphaned_reservations_locked(self) -> None:
        """Release route reservations orphaned after the ownership handoff."""

        now = time.monotonic()
        done_at = getattr(self, "_admission_owner_done_at", {})
        for token in list(getattr(self, "_admission_tokens", set())):
            orphaned_since = done_at.get(token)
            if (
                orphaned_since is not None
                and now - orphaned_since >= ADMISSION_ORPHAN_GRACE_SECONDS
            ):
                self._consume_admission_token_locked(token, ())

    def consume_lifecycle_task_abort(self, task: asyncio.Task) -> bool:
        """Return whether ``task`` was cancelled by lifecycle replacement."""

        with self._admission_lock:
            aborted: set[asyncio.Task] = getattr(
                self, "_lifecycle_aborted_tasks", set()
            )
            if task not in aborted:
                return False
            aborted.remove(task)
            return True

    def _transfer_admission_to_scheduler(
        self, token: str | None, *, clear_context: bool = False
    ) -> None:
        """End route ownership once the scheduler has committed the request."""

        if token is None:
            return
        with self._admission_lock:
            context = _admission_token_context.get()
            stack = context[1] if context is not None and context[0] == id(self) else ()
            # Route-owned streaming requests still release in their terminal
            # guard, so their consumed token remains as a tombstone and makes
            # that release an exact no-op. Direct/repeated generate calls own
            # their token and clear it at commit.
            self._consume_admission_token_locked(
                token, stack, clear_context=clear_context
            )

    def lifecycle_status(self) -> dict[str, object]:
        """Return engine-owned admission and scheduler activity."""

        with self._admission_lock:
            paused = getattr(self, "_generation_paused", False)
            pause_mode = getattr(self, "_generation_pause_mode", None)
            admitted = getattr(self, "_admission_reservations", 0)
        stats = self.get_stats()
        running = int(stats.get("num_running", 0) or 0)
        queued = int(stats.get("num_waiting", 0) or 0)
        return {
            "paused": paused,
            "pause_mode": pause_mode,
            "active_requests": admitted + running + queued,
            "admitted_requests": admitted,
            "running_requests": running,
            "queued_requests": queued,
        }

    def _lifecycle_scheduler(self):
        schedulers = self._lifecycle_schedulers()
        return schedulers[0] if schedulers else None

    def _lifecycle_schedulers(self) -> tuple[Any, ...]:
        """Return every live scheduler, without duplicating test stubs."""

        schedulers: list[Any] = []
        if self._mllm_scheduler is not None:
            schedulers.append(self._mllm_scheduler)
        if self._engine is not None:
            text_scheduler = getattr(
                getattr(self._engine, "engine", None), "scheduler", None
            )
            if text_scheduler is not None and all(
                text_scheduler is not scheduler for scheduler in schedulers
            ):
                schedulers.append(text_scheduler)
        return tuple(schedulers)

    def _lifecycle_request_ids(self) -> set[str]:
        """Snapshot request IDs owned by either scheduler implementation."""

        request_ids: set[str] = set()
        for scheduler in self._lifecycle_schedulers():
            snapshot = getattr(scheduler, "request_ids_snapshot", None)
            if callable(snapshot):
                request_ids.update(str(request_id) for request_id in snapshot())
            else:
                request_ids.update(
                    str(request_id) for request_id in (scheduler.requests or {})
                )
        return request_ids

    async def pause_generation(
        self, mode: str = "wait", *, timeout: float | None = None
    ) -> dict[str, object]:
        """Close admission, then drain or abort scheduler-owned work."""

        if mode not in {"wait", "abort"}:
            raise ValueError("pause mode must be 'wait' or 'abort'")

        schedulers = self._lifecycle_schedulers()
        admitted_tasks: tuple[asyncio.Task, ...] = ()
        with self._admission_lock:
            self._reconcile_orphaned_reservations_locked()
            self._generation_paused = True
            self._generation_pause_mode = mode
            admitted_tokens = set(getattr(self, "_admission_tokens", set()))
            if mode == "abort":
                task_by_token: dict[str, asyncio.Task] = getattr(
                    self, "_admission_tasks", {}
                )
                admitted_tasks = tuple(
                    {
                        task_by_token[token]
                        for token in admitted_tokens
                        if token in task_by_token
                    }
                )
                aborted_tasks = getattr(self, "_lifecycle_aborted_tasks", None)
                if aborted_tasks is None:
                    aborted_tasks = weakref.WeakSet()
                    self._lifecycle_aborted_tasks = aborted_tasks
                aborted_tasks.update(admitted_tasks)
            scheduler_owned = len(self._lifecycle_request_ids())
            legacy_allowance_granted = False
            for scheduler in schedulers:
                pause_admission = getattr(scheduler, "pause_generation_admission", None)
                if callable(pause_admission):
                    pause_admission(admitted_tokens, mode)
                    continue
                set_paused = getattr(scheduler, "set_generation_paused", None)
                if callable(set_paused):
                    # Legacy stubs lack token-aware admission. Grant the
                    # already-admitted allowance once globally, never once per
                    # scheduler.
                    set_paused(
                        True,
                        add_allowance=(
                            max(0, len(admitted_tokens) - scheduler_owned)
                            if mode == "wait" and not legacy_allowance_granted
                            else 0
                        ),
                    )
                    legacy_allowance_granted = True

        if mode == "abort":
            current = asyncio.current_task()
            for task in admitted_tasks:
                if task is not current and not task.done():
                    task.cancel("request aborted for model replacement")

        async def _drain() -> dict[str, object]:
            while True:
                if mode == "abort":
                    for request_id in self._lifecycle_request_ids():
                        await self.abort_request(request_id, error_kind="lifecycle")
                status = self.lifecycle_status()
                if (
                    status["admitted_requests"] == 0
                    and status["running_requests"] == 0
                    and status["queued_requests"] == 0
                ):
                    return status
                await asyncio.sleep(0.01)

        initial = self.lifecycle_status()
        if (
            initial["admitted_requests"] == 0
            and initial["running_requests"] == 0
            and initial["queued_requests"] == 0
        ):
            return initial
        if timeout is None:
            return await _drain()
        return await asyncio.wait_for(_drain(), timeout=max(0.0, timeout))

    async def resume_generation(self) -> dict[str, object]:
        """Reopen route and scheduler admission after a failed transaction."""

        with self._admission_lock:
            self._generation_paused = False
            self._generation_pause_mode = None
        for scheduler in self._lifecycle_schedulers():
            set_paused = getattr(scheduler, "set_generation_paused", None)
            if callable(set_paused):
                set_paused(False)
        return self.lifecycle_status()

    @property
    def tokenizer(self) -> Any:
        """Get the tokenizer."""
        if self._is_mllm and self._processor:
            return getattr(self._processor, "tokenizer", self._processor)
        return self._tokenizer

    def generate_warmup(self) -> None:
        """Run a minimal forward pass to compile Metal shaders.

        Routes through the MLX step thread so cache arrays touched during
        warmup carry the step thread's generation_stream. Otherwise models
        with eagerly-materialized caches (Gemma 4 RotatingKVCache,
        sliding-window) raise "There is no Stream(gpu, 1) in current thread"
        on the first request because BatchGenerator.prompt() runs on the
        step thread but evals state tagged with the main thread's stream
        (#170, follow-on to #161 / #167).
        """
        if not self._loaded or self._model is None or self._is_mllm:
            return
        engine_core = getattr(self._engine, "engine", None) if self._engine else None
        try:
            import mlx.core as mx

            tokens = self._tokenizer.encode("Hi")

            def _warmup_forward() -> None:
                # Allocate input on the step thread so the array is bound to
                # the worker's generation_stream — main-thread allocation
                # poisons every downstream op with a stream the worker can't
                # eval (#170 hot path on mlx-lm 0.31.3+ where streams are
                # ThreadLocalStream).
                input_ids = mx.array([tokens])
                out = self._model(input_ids)
                mx.eval(out)

            if (
                engine_core is not None
                and getattr(engine_core, "_mlx_executor", None) is not None
            ):
                engine_core._run_on_step_thread(_warmup_forward)
            else:
                _warmup_forward()
        except Exception:
            pass  # Non-fatal
        scheduler = getattr(engine_core, "scheduler", None)
        if scheduler is not None:
            scheduler.observe_idle_resident_floor()

    async def start(self) -> None:
        """Start the engine (load model if not loaded)."""
        if self._loaded:
            return

        scope = getattr(self, "_adapter_cache_scope", None)
        if (
            getattr(self, "_adapter", None) is not None
            or getattr(self, "_loop", None) is not None
        ) and scope is None:
            from .. import disk_caches, response_cache

            scope = ExitStack()
            try:
                scope.enter_context(disk_caches._suspend_for_adapter())
                scope.enter_context(response_cache._suspend_for_adapter())
            except BaseException:
                scope.close()
                raise
            self._adapter_cache_scope = scope
        try:
            await self._start_engine()
        except BaseException:
            if getattr(self, "_adapter_cache_scope", None) is not None:
                # Startup may have launched a scheduler before failing or
                # being cancelled. Only confirmed cleanup can restore caches.
                try:
                    await self.stop()
                except BaseException:
                    # stop() logs and retains isolation. Preserve the original
                    # startup error even when its cleanup also fails.
                    pass
            raise

    async def _start_engine(self) -> None:
        # Lane-capability admission at the text/MLLM split — BEFORE any
        # weights are loaded or a scheduler is constructed, so an
        # unsupported explicit configuration can never come up "Ready"
        # while silently inactive (#2955).
        self._validate_lane_capabilities()

        if self._is_mllm:
            await self._start_mllm()
        else:
            await prepare_execution_host()
            # Another cold-start caller may finish while warmup yields.
            if self._loaded:
                return
            await self._start_llm()
        self._warn_if_disk_tier_inactive()

        with self._guided_requests_lock:
            self._guided_stopping = False
        self._loaded = True
        self._start_time = time.monotonic()
        logger.info(f"BatchedEngine loaded: {self._model_name} (mllm={self._is_mllm})")

    def _release_adapter_cache_scope(self) -> None:
        scope = getattr(self, "_adapter_cache_scope", None)
        self._adapter_cache_scope = None
        if scope is not None:
            scope.close()

    def _warn_if_disk_tier_inactive(self) -> None:
        """Say so when ``--prefix-cache-disk-gb`` has no effect on this lane.

        Runs after ``_start_mllm``, which can fall back to the text lane,
        where the tier does work.
        """
        from .. import disk_caches

        config = getattr(self, "_scheduler_config", None)
        if (
            config is None
            # Not asked for (``None`` is the default), or turned off.
            or not getattr(config, "prefix_cache_disk_gb", None)
            or disk_caches.disabled()
        ):
            return
        if self._is_mllm:
            logger.warning(
                "--prefix-cache-disk-gb has no effect: '%s' is running on the "
                "multimodal lane, and the disk tier works on the text lane only. "
                "To use it, restart with --no-mllm (images, video and audio "
                "will be rejected).",
                self._model_name,
            )
        elif (
            not config.enable_prefix_cache
            or config.use_paged_cache
            or not config.use_memory_aware_cache
        ):
            logger.warning(
                "--prefix-cache-disk-gb has no effect: the disk tier works with "
                "the default memory-aware prefix cache only, and this server "
                "was started with a different prefix-cache setting."
            )

    def _validate_lane_capabilities(self) -> None:
        """Fail closed on capabilities the selected serving lane cannot honor.

        The paged prefix cache is a text-Scheduler capability: the MLLM
        lane runs ``MLLMScheduler``, which never constructs it, so an
        explicit ``use_paged_cache`` there would previously load weights,
        print Ready, and serve with the flag silently ineffective — the
        exact #2955 failure mode, one lane over. The text lane's own
        structural layout gate still runs later, at Scheduler construction
        inside ``_start_llm``.
        """
        from ..errors import PagedCacheUnsupportedLayoutError

        if self._is_mllm and getattr(self._scheduler_config, "use_paged_cache", False):
            raise PagedCacheUnsupportedLayoutError(
                "--use-paged-cache is not supported on the multimodal "
                "serving lane: the paged prefix cache is a text-lane "
                "capability and would be silently inactive here. Remove "
                "--use-paged-cache to use the multimodal lane's default "
                "prefix cache, or force the text-only lane (--no-mllm) if "
                "this model should be served as text and its cache layout "
                "passes the text lane's structural check."
            )

    async def _start_mllm(self) -> None:
        """Start the MLLM engine with MLLMScheduler (continuous batching)."""
        import concurrent.futures

        from ..engine_core import _init_mlx_step_thread
        from ..engine_startup_errors import startup_failure_boundary
        from ..mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig
        from ..models.mllm import MLXMultimodalLM, TextOnlyCheckpointError
        from ..scheduler import SchedulerConfig

        # Capability gate BEFORE loading weights (#78).
        _check_mllm_kv_quantization(self._scheduler_config, self._model_name)

        # MLLM-tuned default for ``prefill_step_size``. Vision tokens balloon
        # the prompt size on VLMs (~2200 tokens for a 1920×1080 Qwen3-VL
        # screenshot), so we override only when the user left the text-LLM
        # default (2048) — see the bump-policy comment below for the rationale.
        _MLLM_DEFAULT_PREFILL_STEP_SIZE = MLLMSchedulerConfig.__dataclass_fields__[
            "prefill_step_size"
        ].default

        # Load the MLLM model on a dedicated worker thread (#170 / #174 fix
        # extended to MLLM). mlx-lm 0.31.3+ tags every mx.array with the
        # calling thread's default stream, and MLLMScheduler.batch_generator
        # later evals against these weights. Loading on the asyncio loop
        # thread and stepping on a separate mllm-step worker would crash with
        # "There is no Stream(gpu, N) in current thread" on the first request.
        # The same executor is then handed to MLLMScheduler so step calls
        # land on the model-owning thread.
        if self._model_load_executor is None:
            self._model_load_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="mllm-step",
                initializer=_init_mlx_step_thread,
            )

        def _load_mllm() -> MLXMultimodalLM:
            instance = MLXMultimodalLM(
                self._model_name,
                trust_remote_code=self._trust_remote_code,
            )
            instance.spec_decode = (
                "auto"
                if getattr(self, "_force_spec_decode", False)
                else getattr(self._scheduler_config, "spec_decode", "none")
            )
            instance.load()
            # Model constructors create random, lazy placeholder weights
            # before checkpoint tensors replace them. The process-global RNG
            # key otherwise retains their Split/RandomBits graph across every
            # idle reload, even after the model and Metal buffers are gone.
            try:
                import mlx.core as mx
            except ModuleNotFoundError as exc:
                if exc.name != "mlx":
                    raise
                # CPU-only tests substitute a fake loader without MLX.
            else:
                mx.eval(mx.random.state)
            return instance

        # Reason string for the text-only degrade, set only when we intend to
        # fall back. Captured so the fallback can run OUTSIDE the ``except``
        # block — see the memory-release note below.
        degrade_reason: str | None = None
        try:
            with startup_failure_boundary("weights_load"):
                self._mllm_instance = self._model_load_executor.submit(
                    _load_mllm
                ).result()
        except Exception as e:
            # ANY load failure tears down the mllm-step worker FIRST so its
            # thread never leaks — this runs whether we degrade or re-raise
            # (codex BLOCKING: previously only TextOnlyCheckpointError shut it
            # down, so an unrelated failure orphaned the executor).
            self._model_load_executor.shutdown(wait=True)
            self._model_load_executor = None
            # A TextOnlyCheckpointError means the checkpoint's config.json
            # declares a vision modality (so ``is_mllm_model`` routed it here)
            # but mlx-vlm found no usable vision tower in the actual
            # safetensors — a text-only fork, a broken multimodal quant, or an
            # index.json that lists vision tensors the shards don't contain
            # (gemma-4 OptiQ, #1187). The routing detector reads the index and
            # cannot see this before load; mlx-vlm's strict weight load is the
            # authoritative signal. The language backbone IS fully present, so
            # auto-degrade to the text lane instead of aborting startup —
            # exactly what ``--no-mllm`` would have done, done automatically.
            #
            # Everything else — corrupt language weights, unsupported arch,
            # OOM — and ANY failure under an explicit ``--mllm`` (``force_mllm``,
            # where degrading silently would betray a deliberate demand for the
            # vision lane) is a hard failure and propagates unchanged.
            if isinstance(e, TextOnlyCheckpointError) and not self._force_mllm:
                degrade_reason = str(e)
            else:
                raise

        # Fallback runs OUTSIDE the ``except`` so the caught exception (and the
        # traceback frames it pins) is released FIRST. mlx-vlm's failed
        # ``load_model`` holds the whole weights dict + the partially built
        # model in the frame that raised; ``e.__cause__``'s traceback keeps
        # that alive for the duration of the handler. Loading the text model
        # while it is still pinned would transiently DOUBLE resident memory and
        # can OOM a RAM-tight box (the #1187 reporter is on a 48 GB M4 Max).
        # ``gc.collect()`` forces the now-unreferenced partial vision load to
        # be reclaimed before the text lane allocates. (Codex review: MAJOR.)
        if degrade_reason is not None:
            import gc

            logger.warning(
                "%s — auto-falling back to text-only serving for '%s'. "
                "Multimodal requests (image/video/audio) will be rejected. "
                "Pass --mllm to force the multimodal lane (it will fail on this "
                "checkpoint), or --no-mllm to silence this warning. See #393.",
                degrade_reason,
                self._model_name,
            )
            gc.collect()
            self._is_mllm = False
            self._serving_lane_reason = "vision_weights_unavailable"
            await self._start_llm()
            return

        self._model = self._mllm_instance.model
        self._processor = self._mllm_instance.processor
        # MLLM processors bypass the text tokenizer loader, so resolve their
        # profile-declared prompt contract at this load boundary as well.
        from ..utils.chat_template_registry import resolve_chat_template

        resolve_chat_template(self._processor, self._chat_template_id)

        vision_min_pixels = getattr(self._scheduler_config, "vision_min_pixels", 0)
        vision_max_pixels = getattr(self._scheduler_config, "vision_max_pixels", 0)
        if vision_min_pixels or vision_max_pixels:
            from ..mllm_batch_generator import _supports_dynamic_vision_bounds

            if not _supports_dynamic_vision_bounds(self._processor):
                raise RuntimeError(
                    "--vision-min-pixels/--vision-max-pixels require a "
                    "dynamic-resolution image processor (for example, "
                    "Qwen2.5-VL or Qwen3-VL)"
                )

        # Probe the language-backbone cache before the port reports ready.
        # ArraysCache has the merge/filter/extract primitives needed for a
        # correctness-first serialized lane (#1796), but concurrent hybrid
        # batching is intentionally not enabled. Mamba, quantized, and unknown
        # cache types continue to fail at startup with the #352 diagnostic.
        language_model = getattr(self._model, "language_model", self._model)
        with startup_failure_boundary("cache_setup"):
            cache_type = self._model_load_executor.submit(
                _probe_mllm_cache_type, language_model
            ).result()
        arrays_cache_compat = cache_type == "ArraysCache"
        self._mllm_is_hybrid = arrays_cache_compat
        if cache_type is not None and not arrays_cache_compat:
            raise RuntimeError(
                f"Model '{self._model_name}' uses a hybrid/linear-attention "
                f"language backbone ({cache_type}), which is incompatible "
                f"with --mllm continuous batching (requires standard KVCache "
                f"or RotatingKVCache). Drop --mllm for text-only use, or pick "
                f"a non-hybrid VLM (Qwen3-VL, Gemma-3, etc.). See #352."
            )

        # Create MLLM scheduler config with batch generator support
        if self._scheduler_config and hasattr(self._scheduler_config, "max_num_seqs"):
            max_num_seqs = self._scheduler_config.max_num_seqs
        else:
            max_num_seqs = 16  # Default for continuous batching

        # Get batch sizes from config if available. Fallback defaults match
        # SchedulerConfig's canonical defaults so a config object missing
        # these fields (e.g., a stripped-down test double) does not silently
        # downgrade MLLM batch sizes vs the standard text path.
        prefill_batch_size = getattr(self._scheduler_config, "prefill_batch_size", 8)
        completion_batch_size = getattr(
            self._scheduler_config, "completion_batch_size", 32
        )
        (
            max_num_seqs,
            prefill_batch_size,
            completion_batch_size,
            arrays_cache_compat,
        ) = _resolve_mllm_cache_policy(
            cache_type,
            max_num_seqs,
            prefill_batch_size,
            completion_batch_size,
        )
        if arrays_cache_compat:
            logger.info(
                "Model '%s' uses ArraysCache; enabling serialized hybrid MLLM "
                "compatibility (one active media request; text requests "
                "may use the shared-weight text scheduler).",
                self._model_name,
            )
        # ``prefill_step_size`` for MLLM is the per-request budget that
        # caps total prompt tokens (vision + text). See
        # ``_resolve_mllm_prefill_step_size`` for the bump-policy
        # rationale (#682).
        prefill_step_size = _resolve_mllm_prefill_step_size(
            getattr(self._scheduler_config, "prefill_step_size", None),
            text_default=SchedulerConfig.__dataclass_fields__[
                "prefill_step_size"
            ].default,
            mllm_default=_MLLM_DEFAULT_PREFILL_STEP_SIZE,
        )
        # Carry the user-configured admission cap across to the MLLM
        # scheduler. Without this, a server started with
        # ``SchedulerConfig(max_concurrent_requests=N)`` would always
        # admission-gate MLLM routes against the dataclass default —
        # leaving memory-constrained vision deployments without the
        # configured backpressure protection (codex R5). Fallback 256
        # matches ``MLLMSchedulerConfig``'s own dataclass default so
        # the no-explicit-config programmatic construction path (no
        # ``scheduler_config`` passed to ``BatchedEngine``) still
        # admission-gates rather than passing ``None`` through and
        # silently disabling the cap (codex R8).
        max_concurrent_requests = getattr(
            self._scheduler_config, "max_concurrent_requests", 256
        )
        mllm_config = MLLMSchedulerConfig(
            max_num_seqs=max_num_seqs,
            prefill_batch_size=prefill_batch_size,
            completion_batch_size=completion_batch_size,
            prefill_step_size=prefill_step_size,
            vision_prefill_token_budget=_resolve_mllm_vision_prefill_token_budget(
                prefill_step_size,
                configured=getattr(
                    self._scheduler_config, "vision_prefill_token_budget", None
                ),
                mllm_default=_MLLM_DEFAULT_PREFILL_STEP_SIZE,
            ),
            enable_vision_cache=True,
            vision_cache_size=100,
            max_concurrent_requests=max_concurrent_requests,
            allow_arrays_cache=arrays_cache_compat,
            enable_prefix_cache=getattr(
                self._scheduler_config, "enable_prefix_cache", True
            ),
            mllm_singleton_fastpath=getattr(
                self._scheduler_config, "mllm_singleton_fastpath", "auto"
            ),
            mllm_media_prefix_cache=getattr(
                self._scheduler_config, "mllm_media_prefix_cache", "auto"
            ),
            vision_min_pixels=vision_min_pixels,
            vision_max_pixels=vision_max_pixels,
            idle_cache_clear_seconds=getattr(
                self._scheduler_config, "idle_cache_clear_seconds", None
            ),
        )

        # The event loop renders request chat templates while the model worker
        # tokenizes prepared MLLM inputs. Both operations temporarily mutate a
        # fast tokenizer's padding/truncation state, so they must not share the
        # same Rust backend (#3303). Give the worker its own tokenizer-bearing
        # processor before handing it to the scheduler. This follows the
        # established execution-domain ownership pattern already used for the
        # model's MLX stream and avoids serializing unrelated request
        # preparation behind a global lock.
        worker_processor = _clone_mllm_worker_processor(self._processor)

        # Create and start MLLM scheduler — pass the model-owning executor so
        # _step_no_queue runs on the same thread as model load.
        with startup_failure_boundary("cache_setup"):
            mllm_scheduler = MLLMScheduler(
                model=self._model,
                processor=worker_processor,
                config=mllm_config,
                step_executor=self._model_load_executor,
                model_name=self._model_name,
            )
        self._mllm_scheduler = mllm_scheduler
        await self._mllm_scheduler.start()

        config = getattr(self._mllm_instance, "config", None)
        spec_decode = getattr(self._scheduler_config, "spec_decode", "none")
        if logger.isEnabledFor(logging.DEBUG) and isinstance(config, dict):
            import mlx.core as mx

            from .. import lattice

            self._lattice_context = lattice.runtime_context(
                mx.device_info(),
                config=config,
                mode="plain" if spec_decode == "none" else spec_decode,
            )
            logger.debug("Resolved lattice: %s", lattice.dump(self._lattice_context))
        if (
            spec_decode == "none"
            and not getattr(self, "_no_hybrid", False)
            and _can_share_with_text_scheduler(language_model)
        ):
            await self._start_shared_text_engine(language_model)
            if self._mllm_native_text_engine:
                # Both schedulers use the model-loading thread. A media
                # request must return between prefill chunks so text requests
                # can run without waiting for its entire prompt.
                mllm_scheduler.cooperative_prefill = True

        logger.info(
            f"MLLM Scheduler started with continuous batching: "
            f"max_num_seqs={max_num_seqs}, prefill_batch={prefill_batch_size}, "
            f"completion_batch={completion_batch_size}, "
            f"prefill_step_size={prefill_step_size}, "
            f"vision_prefill_token_budget="
            f"{mllm_config.vision_prefill_token_budget}, vision_min_pixels="
            f"{vision_min_pixels or 'model-default'}, vision_max_pixels="
            f"{vision_max_pixels or 'model-default'}"
        )

    async def _start_shared_text_engine(self, language_model: Any) -> None:
        """Share the loaded language weights with the text scheduler.

        This is an optional optimization. Any dependency or scheduler drift
        leaves the already-started MLLM scheduler authoritative for every
        request. The text engine never owns the injected model executor, so
        both schedulers serialize MLX work on the model's loading thread.
        """

        from ..engine_core import AsyncEngineCore, EngineConfig
        from ..scheduler import SchedulerConfig

        assert self._model_load_executor is not None
        scheduler_config = self._scheduler_config or SchedulerConfig()
        engine_config = EngineConfig(
            model_name=self._model_name,
            profile_name=self._profile_name,
            scheduler_config=scheduler_config,
            stream_interval=self._stream_interval,
            gpu_memory_utilization=(
                0.90
                if self._gpu_memory_utilization is None
                else self._gpu_memory_utilization
            ),
            tool_logits_processor_factory=self._tool_logits_processor_factory,
            force_hybrid=self._force_hybrid,
            no_hybrid=self._no_hybrid,
            force_spec_decode=self._force_spec_decode,
            no_spec_decode=self._no_spec_decode,
        )
        candidate = None
        try:
            # Registers the class before saved conversations are loaded.
            _qwen36_text_arrays_cache_type()
            candidate = AsyncEngineCore(
                model=SharedTextModel(language_model),
                tokenizer=self.tokenizer,
                config=engine_config,
                executor=self._model_load_executor,
            )
            candidate.engine.scheduler._mllm_context_accounting = self._no_spec_decode
            self._model_load_executor.submit(
                candidate.engine.scheduler.preflight_metal_admission
            ).result()
            await candidate.engine.start(executor=self._model_load_executor)
        except Exception:
            logger.warning(
                "Shared text scheduler unavailable; "
                "keeping all requests on the MLLM scheduler",
                exc_info=True,
            )
            if candidate is not None:
                try:
                    await candidate.stop()
                except Exception:
                    logger.debug(
                        "Failed to stop rejected text candidate",
                        exc_info=True,
                    )
                try:
                    candidate.engine.close()
                except Exception:
                    logger.debug(
                        "Failed to close rejected text candidate",
                        exc_info=True,
                    )
            return

        self._engine = candidate
        # Media prompts stay on the MLLM scheduler, so its text chunk loop must
        # enforce the same workspace reserve as the served ceiling.
        mllm = getattr(self, "_mllm_scheduler", None)
        if mllm is not None and self._no_spec_decode:
            mllm._prefill_memory_guard = candidate.engine.scheduler._mllm_prefill_chunk
            if mllm.batch_generator is not None:
                mllm.batch_generator._prefill_memory_guard = mllm._prefill_memory_guard
        self._bind_prompt_host_cache(candidate)
        self._mllm_native_text_engine = True
        self._engine_started = True
        logger.info(
            "Text-only requests will use the text scheduler with "
            "the already-loaded MLLM language weights"
        )

    async def _start_llm(self) -> None:
        """Start the LLM engine with AsyncEngineCore."""
        import concurrent.futures

        from ..engine_core import AsyncEngineCore, EngineConfig, _init_mlx_step_thread
        from ..engine_startup_errors import startup_failure_boundary
        from ..scheduler import SchedulerConfig
        from ..utils.tokenizer import load_model_with_fallback

        # The shared loader applies RAPID_MLX_TRUST_REMOTE_CODE=0 across every
        # text-model entry point. Keep the engine's explicit request here so
        # the default serve behavior remains unchanged.
        tokenizer_config = {"trust_remote_code": self._trust_remote_code}

        # Qwen3 fix
        if "qwen3" in self._model_name.lower() or "Qwen3" in self._model_name:
            tokenizer_config["eos_token"] = "<|im_end|>"

        # Load model on the future MLX step worker thread (#170).
        # mlx-lm 0.31.3+ binds module-level `generation_stream` and any
        # auto-default stream to the thread that triggers them. If the model
        # weights, quantization tables, or `mx.compile`-cached graphs are
        # touched on the asyncio loop thread first, every later eval on the
        # step worker hits "There is no Stream(gpu, 1) in current thread."
        # Spinning the step worker BEFORE model load — and reusing the same
        # worker for AsyncEngineCore via the model_load_executor handoff —
        # keeps every MLX op on a single owning thread.
        worker = getattr(self, "_model_load_executor", None)
        if worker is not None:
            try:
                worker.submit(lambda: None).result()
            except (concurrent.futures.thread.BrokenThreadPool, RuntimeError):
                worker.shutdown(wait=False)
                worker = None
        if worker is None:
            worker = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="mlx-step",
                initializer=_init_mlx_step_thread,
            )
        self._model_load_executor = worker
        # getattr-guarded (not a direct self._enable_disk_stream read):
        # some tests build a BatchedEngine via object.__new__ and set only
        # the attributes their scenario needs (see
        # tests/test_mtp_cli_wiring.py::test_start_llm_calls_apply_mtp_dispatch),
        # bypassing __init__ entirely. Matches this file's existing
        # getattr(self._scheduler_config, ...) defensive style.
        self._lane_matmul_receipt = None
        if getattr(self, "_enable_disk_stream", False):
            # --disk-stream: load lazily (routed-expert MoE weights never
            # materialized) and install the disk-streaming patch on this
            # SAME mlx-step worker, before the model is handed to
            # AsyncEngineCore below. Skips the dspark/MTP load_kwargs
            # path above — disk-stream and dspark aren't a validated
            # combination and lazy loading bypasses
            # load_model_with_fallback's fallback branches entirely (see
            # its docstring).
            with startup_failure_boundary("weights_load"):
                self._model, self._tokenizer, checkpoint_source = (
                    self._model_load_executor.submit(
                        _load_lazy_and_install_disk_stream,
                        self._model_name,
                        tokenizer_config,
                        getattr(self, "_disk_stream_cache_gb", 1.0),
                        getattr(self, "_chat_template_id", None),
                    ).result()
                )
        else:
            load_kwargs = {"tokenizer_config": tokenizer_config}
            if adapter := getattr(self, "_adapter", None):
                load_kwargs["adapter_path"] = adapter.path
            if chat_template_id := getattr(self, "_chat_template_id", None):
                load_kwargs["chat_template_id"] = chat_template_id
            if self._scheduler_config is not None and (
                getattr(self._scheduler_config, "spec_decode", "none") == "dspark"
            ):
                load_kwargs["enable_dspark"] = True
            with startup_failure_boundary("weights_load"):
                self._model, self._tokenizer, checkpoint_source = (
                    self._model_load_executor.submit(
                        load_model_with_fallback,
                        self._model_name,
                        return_source=True,
                        **load_kwargs,
                    ).result()
                )

            if adapter := getattr(self, "_adapter", None):
                from ..lora_adapter import validate_adapter

                if validate_adapter(adapter.path, self._model_name) != adapter:
                    raise ValueError(
                        "--adapter changed during startup; restart with stable adapter files"
                    )

            # Fuse MoE gate+up expert projections: one gather_qmm launch
            # instead of two per MoE layer per token, bit-exact (see
            # rapid_mlx/moe_fusion.py; measured +7% decode on
            # Qwen3.6-35B-A3B). Runs on the mlx-step worker — the weight
            # concat touches MLX streams only that thread owns (#170).
            # Intentionally inside the non-disk-stream branch: the
            # disk-stream forward reads gate_proj/up_proj directly and its
            # lazy load never materializes the routed weights. Dense
            # models are a cheap no-op (no SwitchGLU to find).
            from ..moe_fusion import fuse_gate_up

            self._model_load_executor.submit(fuse_gate_up, self._model).result()

            # Collapse Qwen3.5-family short-row MoE top-k selection and score
            # normalization into one launch.  The installer tags only the
            # compatible blocks in this model after a real Metal parity probe;
            # other MoE families and prefill widths keep their stock path.
            from ..qwen35_moe_router import install_qwen35_moe_router

            self._model_load_executor.submit(  # type: ignore[attr-defined]
                install_qwen35_moe_router, self._model
            ).result()

            from ..patches.qwen35_affine4 import install_qwen35_affine4

            self._model_load_executor.submit(  # type: ignore[attr-defined]
                install_qwen35_affine4, self._model
            ).result()

            from ..patches.gemma4_affine4 import install_gemma4_affine4

            self._model_load_executor.submit(  # type: ignore[attr-defined]
                install_gemma4_affine4, self._model
            ).result()

            from ..patches.moe_decode_fusion import install_moe_decode_fusion

            self._model_load_executor.submit(  # type: ignore[attr-defined]
                install_moe_decode_fusion, self._model
            ).result()

            # Fuse the four GatedDeltaNet input projections into one
            # quantized matmul at decode widths, byte-exact (see
            # rapid_mlx/gdn_in_proj_fusion.py; measured +2.0%/+0.9% decode
            # on Qwen3.8-27B, M3 Ultra / M2 Pro). Same executor/branch
            # rationale as fuse_gate_up above; non-GDN models are a cheap
            # no-op. Skipped under MTP spec-decode: the MTP chunk-split
            # verification path (spec_decode/mtp/cache_patch.py) reads
            # the split in_proj_* attributes directly, which fusion
            # deletes.
            # Row-invariant lane matmul for multi-row verify and batched
            # decode (opt-in: RAPID_MLX_LANE_MATMUL=crossover|exact; see
            # rapid_mlx/kernels/lane_matmul). Before the GDN in_proj fusion,
            # which only fuses stock QuantizedLinear projections: the lane
            # installer stacks those four into one launch itself.
            from ..kernels.lane_matmul import install_lane_matmul

            self._lane_matmul_receipt = self._model_load_executor.submit(  # type: ignore[attr-defined]
                install_lane_matmul, self._model
            ).result()

            _sc = self._scheduler_config
            if _sc is None or getattr(_sc, "spec_decode", "none") != "mtp":
                from ..gdn_in_proj_fusion import fuse_gdn_in_proj
                from ..qwen35_fused_gdn_decode import (
                    install_qwen35_fused_gdn_decode,
                )

                self._model_load_executor.submit(fuse_gdn_in_proj, self._model).result()
                # Collapse the qualified Qwen3.5-family single-token GDN
                # recurrence after its input projections have been fused.
                # The installer runs an output + both-cache bit-parity probe;
                # prefill, batching, MTP, and unknown layouts stay stock.
                self._model_load_executor.submit(  # type: ignore[attr-defined]
                    install_qwen35_fused_gdn_decode, self._model
                ).result()

            # Qwen4 PLE: one table per hash head so decode lookups stay on
            # the device (no per-token host sync). Bit-identical rows.
            from ..models.qwen4_exp import install_qwen4_ple_column_tables

            self._model_load_executor.submit(  # type: ignore[attr-defined]
                install_qwen4_ple_column_tables, self._model
            ).result()

            from ..dense_decode_fusion import install_dense_decode_fusion

            self._model_load_executor.submit(  # type: ignore[attr-defined]
                install_dense_decode_fusion,
                self._model,
                spec_decode=getattr(self._scheduler_config, "spec_decode", "none"),
            ).result()

        if loop := getattr(self, "_loop", None):
            from ..models.qwen4_loop import load_loop_adapter

            loop_adaptive = getattr(self, "_loop_adaptive", None)
            with startup_failure_boundary("weights_load"):
                if loop_adaptive is None:
                    self._model_load_executor.submit(  # type: ignore[attr-defined]
                        load_loop_adapter, self._model, *loop
                    ).result()
                else:
                    self._model_load_executor.submit(  # type: ignore[attr-defined]
                        functools.partial(
                            load_loop_adapter, syndrome_early_exit=loop_adaptive
                        ),
                        self._model,
                        *loop,
                    ).result()

        # Capture persistence identity from the exact immutable snapshot
        # selected by the loader before this engine is published through
        # ServerConfig and concurrent cache load/save tasks can observe it.
        # This is deliberately outside the eager branch so disk-stream engines
        # receive the same single, immutable namespace.
        from ..runtime.cache import (
            inkling2_gear_law,
            pin_prefix_cache_identity,
            prefix_cache_dir_for_identity,
        )

        kv_dtype = str(
            getattr(self._scheduler_config, "kv_cache_dtype", None) or "bf16"
        )
        lane = getattr(self, "_lane_matmul_receipt", None)
        laws = [lane["law_id"] if lane else None, inkling2_gear_law(self._model)]
        identity = pin_prefix_cache_identity(
            self,
            raw_model_name=self.model_name,
            checkpoint_source=checkpoint_source,
            kv_dtype=kv_dtype,
            numerical_law="+".join(law for law in laws if law) or None,
        )

        # 0.9.13 PR-A: new-arch MTP inject dispatcher (Gemma 4 external
        # assistant / Qwen3.5 baked-in MTP). Runs BEFORE the scheduler is
        # built so ``_install_mtp_vendored`` in scheduler.py sees the
        # ``mtp_forward`` / ``make_mtp_cache`` / ``mtp`` attributes it
        # gates on. Kept on the model-load executor thread — the family
        # injector (Gemma 4 in particular) materialises assistant weights
        # via ``mlx_lm.load`` and mutates the target model in place, both
        # of which touch MLX streams that only the mlx-step worker owns
        # (#170). Running here on the asyncio thread would create a
        # stray Stream(gpu, N) reference on first assistant forward.
        #
        # The CLI eligibility gate at ``cli.py:_gather_kv_cache_dtype_inputs``
        # / ``detect_mtp_eligibility(...)`` already rejected non-eligible
        # configs — this call is a strict subordinate of that decision.
        # Dispatch is a no-op (returns False, logs INFO) for any
        # ``model_type`` not in the dispatch table, so an operator who
        # forgot the CLI gate still gets a clean skip rather than a
        # traceback.
        sc = self._scheduler_config
        _new_arch_mtp = sc is not None and getattr(sc, "spec_decode", "none") == "mtp"
        if sc is not None and _new_arch_mtp:
            # Codex round-G NIT #4 + BLOCKING #3: entire dispatch
            # gate now lives in :func:`_apply_mtp_dispatch` so tests
            # can exercise it end-to-end (not just via a source
            # string check) and the executor call carries a bounded
            # timeout that converts a stuck HF/DNS load into a
            # clean startup ``RuntimeError`` instead of an
            # indefinite hang.
            try:
                with startup_failure_boundary("draft_attach"):
                    _apply_mtp_dispatch(
                        model=self._model,
                        model_name=self._model_name,
                        scheduler_config=sc,
                        executor=self._model_load_executor,
                        checkpoint_source=checkpoint_source,
                    )
            except _MTPDraftNotAttachedError:
                # The draft is an optimization (#6098): serve without it.
                # A timed-out dispatch may still be mutating the model, so
                # it keeps aborting startup. Clearing the request on this
                # engine's own config keeps the scheduler from reading any
                # draft surface off the model.
                self._scheduler_config = replace(
                    sc,
                    spec_decode="none",
                    enable_mtp=False,
                    mtp_continuous_batching=False,
                    mtp_allow_dynamic_membership=False,
                )
                self._startup_fallback = "draft_attach"
                logger.warning(
                    "The requested MTP draft was not attached; serving with "
                    "plain decode. Pass --no-spec-decode to skip the attempt."
                )

        # Resolve the per-model Metal budget on the model-owning worker
        # after the weights are materialized (#2858, #170). The logic lives
        # in dedicated methods so it is unit-testable without loading a
        # model; this call site is exercised by the serve smoke and the
        # stress e2e lane, not by unit tests.
        self._install_resolved_metal_budget()  # pragma: no cover

        # Create engine config
        scheduler_config = self._scheduler_config or SchedulerConfig()
        self._rapid_mlx_prefix_cache_snapshot_dir = None
        if identity and scheduler_config.prefix_cache_disk_gb != 0:
            from .. import disk_caches

            if not disk_caches.disabled():
                self._rapid_mlx_prefix_cache_snapshot_dir = (
                    prefix_cache_dir_for_identity(
                        self._prefix_cache_model_name, identity
                    )
                )
                scheduler_config = replace(
                    scheduler_config,
                    prefix_cache_snapshot_dir=self._rapid_mlx_prefix_cache_snapshot_dir,
                )
        engine_config = EngineConfig(
            model_name=self.model_name,
            profile_name=self._profile_name,
            scheduler_config=scheduler_config,
            stream_interval=self._stream_interval,
            gpu_memory_utilization=self._gpu_memory_utilization,
            tool_logits_processor_factory=self._tool_logits_processor_factory,
            force_hybrid=self._force_hybrid,
            no_hybrid=self._no_hybrid,
            force_spec_decode=self._force_spec_decode,
            no_spec_decode=self._no_spec_decode,
            prefix_cache_fallback=True,
        )

        # Create async engine and hand it the EXISTING model-load executor
        # so all subsequent MLX work (forward passes, cache materialization,
        # eval) runs on the same worker thread that owns the model weights.
        loaded_engine = AsyncEngineCore(
            model=self._model,
            tokenizer=self._tokenizer,
            config=engine_config,
        )
        self._engine = loaded_engine
        self._bind_prompt_host_cache(self._engine)

        # Freeze a safe source mapping on this loaded scheduler before serving.
        # Unsupported load lanes retain no execution reference.
        if not getattr(self, "_enable_disk_stream", False):
            from ..execution_reference import freeze_load_receipt

            holder = getattr(self._model, "language_model", self._model)
            receipt = freeze_load_receipt(
                checkpoint_source,
                head_container=getattr(
                    holder, "_rapid_mlx_mtp_weights_container", None
                ),
            )
            scheduler = getattr(loaded_engine.engine, "scheduler", None)
            if scheduler is not None:
                scheduler._execution_load_receipt = receipt

        # #2858 acceptance: a model must not report healthy while every
        # request deterministically 503s under the resolved cap. The
        # scheduler exists as of AsyncEngineCore construction, so run its
        # admission preflight BEFORE the engine loop starts.
        # MetalPreflightError must propagate; it is the load failure.
        self._run_metal_admission_preflight()  # pragma: no cover

        await self._engine.engine.start(executor=self._model_load_executor)
        self._engine_started = True

    def _resolve_and_set_metal_limits(self) -> float:
        """Resolve this model's Metal budget and install the limits.

        Must run on the model-owning mlx-step worker: calling MLX from the
        asyncio loop thread would create a stray Stream(gpu, 1) reference
        (#170). Runs AFTER the weights are materialized on purpose:
        ``mx.get_active_memory()`` here is the model's real Metal footprint
        (all resident models, in multi-model mode), so auto mode (#2858)
        sizes the limit from a measurement instead of a disk heuristic —
        and can only ratchet the process-wide limit upward as more models
        load, never below what is already resident. Loading under the
        PREVIOUS model's (lower) limit is safe: ``mx.set_memory_limit``
        is a documented guideline the allocator silently grows past
        while system RAM is available (the D-METAL-CAP root cause — see
        ``Scheduler._resolve_metal_cap_bytes``), so weight
        materialization cannot hard-fail on the soft limit; real
        enforcement is admission-time only.
        """
        import mlx.core as mx

        from ..memory_budget import (
            AUTO_UTILIZATION_FLOOR,
            plan_metal_limit,
            ratchet_utilization_and_apply,
        )

        requested = self._gpu_memory_utilization
        fallback = requested if requested is not None else AUTO_UTILIZATION_FLOOR
        if not mx.metal.is_available():
            return fallback
        device_info = mx.device_info()
        max_recommended = int(
            device_info.get(
                "max_recommended_working_set_size",
                device_info.get("memory_size", 0),
            )
            or 0
        )
        if max_recommended <= 0:
            return fallback
        # Drop reclaimable allocator cache first (codex round 4 NIT):
        # after a dynamic load/unload cycle ``get_active_memory``
        # routinely includes cached pages that are not resident weights —
        # budgeting them would ratchet the process limit toward the
        # ceiling on memory that is actually free. Active allocations
        # from resident models are unaffected by ``clear_cache``. A
        # failing clear must not suppress the still-usable measurement
        # (codex round 6 #1), so the two guard separately.
        try:
            mx.clear_cache()
        except Exception:
            pass
        try:
            weights_bytes = int(mx.get_active_memory())
        except Exception:
            weights_bytes = 0
        from ..memory_budget import model_weights_bytes

        self._model_weights_bytes = model_weights_bytes(getattr(self, "_model", None))
        plan = plan_metal_limit(
            weights_bytes=weights_bytes,
            device_budget_bytes=int(max_recommended),
            requested_utilization=requested,
        )

        # Publish the resolved utilization into the process-wide
        # ratchet AND install the Metal limits under the same lock
        # (codex rounds 2–4). One combined critical section gives the
        # three invariants at once:
        # - every already-resident engine's scheduler re-resolves its
        #   admission cap against the raised floor, so a new model can
        #   never strand an existing one behind a stale lower cap
        #   (round 2 BLOCKING #2);
        # - the allocation limit follows the ratchet, so a later,
        #   smaller model can never LOWER the process limit below what
        #   the schedulers enforce (round 3 BLOCKING #1);
        # - concurrent loads apply their limits serialized in floor
        #   order, so the LAST setter call always carries the highest
        #   published utilization (round 4 BLOCKING #1).
        def _apply_limits(effective_utilization: float) -> None:
            effective_limit = int(max_recommended * effective_utilization)
            # Setter failures are contained HERE so the resolved
            # utilization always propagates (codex round 1 BLOCKING
            # #2): if ``mx.set_memory_limit`` succeeds but
            # ``set_cache_limit`` throws, falling back to the floor
            # would leave the scheduler admission cap desynchronized
            # from the allocation limit Metal is actually holding.
            try:
                mx.set_memory_limit(effective_limit)
                cache_limit = _compute_metal_cache_limit(effective_limit)
                request_cache_limit(cache_limit)
                logger.info(
                    f"Metal memory limits set ({plan.mode}): "
                    f"allocation_limit={effective_limit / 1e9:.1f}GB "
                    f"({effective_utilization * 100:.0f}% of "
                    f"{max_recommended / 1e9:.1f}GB, "
                    f"weights={weights_bytes / 1e9:.1f}GB), "
                    f"cache_limit={cache_limit / 1e9:.1f}GB "
                    # The two are not a sum: MLX frees cached buffers as
                    # active + cache nears the allocation limit (#6178).
                    f"(reclaimed first, not added to the allocation limit)"
                )
            except Exception as limit_exc:
                logger.warning(
                    f"Failed to apply Metal memory limits "
                    f"(resolved {plan.mode} utilization "
                    f"{effective_utilization:.2f} still governs the "
                    f"admission cap): {limit_exc}"
                )

        effective_utilization, _generation = ratchet_utilization_and_apply(
            plan.resolved_utilization, _apply_limits
        )
        return effective_utilization

    def _install_resolved_metal_budget(self) -> None:
        """Run the budget resolution on the worker and store the result.

        The resolved utilization (== the value actually fed to
        ``mx.set_memory_limit``) replaces the requested one so EngineConfig
        and, via engine_core's D-METAL-CAP propagation, the scheduler's
        admission cap all enforce the SAME budget.
        """
        budget_executor = self._model_load_executor
        assert budget_executor is not None
        try:
            self._gpu_memory_utilization = budget_executor.submit(
                self._resolve_and_set_metal_limits
            ).result()
        except Exception as e:
            logger.warning(f"Failed to set Metal memory limits: {e}")
            if self._gpu_memory_utilization is None:
                from ..memory_budget import AUTO_UTILIZATION_FLOOR

                self._gpu_memory_utilization = AUTO_UTILIZATION_FLOOR

    def _run_metal_admission_preflight(self) -> None:
        """Fail the load if the resolved cap can never admit a request.

        An impossible budget fails the load with one actionable message
        instead of letting the server come up 503-wedged. Runs on the
        model-load worker because the preflight may call
        ``mx.clear_cache()`` and MLX allocator calls must stay on the
        thread that owns the model's stream (#170).
        """
        preflight_executor = self._model_load_executor
        preflight_engine = self._engine
        assert preflight_executor is not None and preflight_engine is not None
        scheduler = preflight_engine.engine.scheduler
        weights = getattr(self, "_model_weights_bytes", None)
        if isinstance(weights, int) and weights > 0:
            scheduler._model_weights_bytes = weights
        preflight_executor.submit(scheduler.preflight_metal_admission).result()

    async def execute_on_model_worker(self, func, *args, **kwargs):
        """Execute auxiliary MLX work on this model's owning worker.

        This is the public worker boundary used by server-side auxiliary
        lanes.  Callers must not inspect ``_engine`` or its executor topology.
        The same executor loads the model and performs every forward pass, so
        arrays created here share the worker's thread-local MLX stream.
        """

        import asyncio

        executor = self._model_load_executor
        if executor is None:
            raise RuntimeError("model worker is not running")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(executor, lambda: func(*args, **kwargs))

    def execute_on_model_worker_sync(self, func, *args, **kwargs):
        """Blocking counterpart for handlers already running off-loop."""

        executor = self._model_load_executor
        if executor is None:
            raise RuntimeError("model worker is not running")
        return executor.submit(func, *args, **kwargs).result()

    async def idle_stop(self) -> None:
        """Unload weights while retaining the model-owning stream thread."""
        await self.stop(preserve_model_worker=True)

    async def stop(self, *, preserve_model_worker: bool = False) -> None:
        """Stop the engine and cleanup resources."""
        try:
            await self._stop_engine(preserve_model_worker=preserve_model_worker)
        except BaseException:
            if getattr(self, "_adapter_cache_scope", None) is not None:
                logger.warning(
                    "Adapter engine shutdown failed or was cancelled; "
                    "retaining adapter cache isolation",
                    exc_info=True,
                )
            raise
        self._release_adapter_cache_scope()

    async def _stop_engine(self, *, preserve_model_worker: bool) -> None:
        # Scheduler shutdown queues work on the same single model executor
        # used by guided decoding. Signal guided jobs first so a long schema
        # request cannot hold model unload behind it.
        self._abort_all_guided_requests()
        # A qualified MLLM can run two scheduler loops over one injected
        # executor. Stop both loops and close their cache state before the
        # owning BatchedEngine shuts that executor down.
        if self._engine:
            await self._engine.stop()
            self._engine.engine.close()
            self._engine = None

        if self._mllm_scheduler:
            await self._mllm_scheduler.stop()
            self._mllm_scheduler = None

        late_grammar_builds = await self._drain_tool_grammar_builds()

        # Startup's tool-grammar warmup pins a native matcher template in a
        # process-wide cache. Release this model's templates before dropping
        # its tokenizer; the automaton is much larger than the grammar string.
        from ..api.tool_grammar import release_model_matchers

        if self._is_mllm:
            processor = getattr(self, "_processor", None)
            tokenizer = (
                getattr(processor, "tokenizer", processor)
                if processor is not None
                else None
            )
        else:
            tokenizer = getattr(self, "_tokenizer", None)
        if tokenizer is not None:
            # A native compiler cannot be killed safely. Clear cached state now
            # and again after each unfinished build completes, including queued
            # work that has not reached matcher construction yet. Its existing
            # future retains admission until genuine completion.
            def release_after_build(_done: Future, tokenizer: Any = tokenizer) -> None:
                release_model_matchers(tokenizer)

            for future in late_grammar_builds:
                future.add_done_callback(release_after_build)
            release_model_matchers(tokenizer)

        if self._model_load_executor is not None and not preserve_model_worker:
            self._model_load_executor.shutdown(wait=False)

        # EngineCore borrows this worker and never shuts it down. Idle unload
        # preserves the MLX stream; final shutdown releases the worker.
        if not preserve_model_worker:
            self._model_load_executor = None
        self._start_time = None

        self._model = None
        self._tokenizer = None
        self._processor = None
        self._mllm_instance = None
        prompt_host_cache = getattr(self, "_prompt_host_cache", None)
        if prompt_host_cache is not None:
            prompt_host_cache.clear(reset_stats=True)
        self._loaded = False
        self._engine_started = False
        self._mllm_native_text_engine = False
        logger.info("BatchedEngine stopped")

    def _prepare_harmony_no_thinking_prompt(
        self,
        prompt: str,
        *,
        enable_thinking: bool | None,
        has_tools: bool,
        as_token_ids: bool,
        prompt_tokens=None,
    ) -> tuple[str | list[int], tuple[int, ...] | None]:
        """Open Harmony's final channel when thinking is disabled.

        GPT-OSS ignores the generic ``enable_thinking`` template kwarg. Its
        protocol instead requires an empty analysis message followed by an
        open final message. Build that continuation from tokenizer-owned IDs
        after template rendering so Harmony control markers are structural
        tokens, never user text.

        Tool requests are excluded: Harmony tool calls are emitted through
        the commentary channel and forcing final would make them impossible.
        Non-Harmony or non-canonical templates fail closed to the unchanged
        string prompt.

        Returns the generation/accounting prompt and the suffix IDs used to
        prime the output router into the same open-final state.
        """
        if enable_thinking is not False or has_tools or self._is_mllm:
            return prompt, None

        tokenizer = self.tokenizer
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        encode = getattr(tokenizer, "encode", None)
        if not callable(convert) or not callable(encode):
            return prompt, None

        unk_id = getattr(tokenizer, "unk_token_id", None)

        def _ids_for(tokens: tuple[str, ...]) -> tuple[int, ...] | None:
            ids: list[int] = []
            for token in tokens:
                try:
                    token_id = convert(token)
                except Exception:
                    logger.debug(
                        "Harmony no-thinking token lookup failed for %r",
                        token,
                        exc_info=True,
                    )
                    return None
                if (
                    not isinstance(token_id, int)
                    or isinstance(token_id, bool)
                    or token_id < 0
                    or token_id == unk_id
                ):
                    return None
                ids.append(token_id)
            return tuple(ids)

        assistant_prefix_ids = _ids_for(_HARMONY_ASSISTANT_PREFIX_TOKENS)
        suffix_ids = _ids_for(_HARMONY_NO_THINKING_SUFFIX_TOKENS)
        if assistant_prefix_ids is None or suffix_ids is None:
            return prompt, None

        add_special_tokens = adds_special_tokens(tokenizer, prompt)
        try:
            prompt_ids = (
                prompt_tokens.encode(
                    tokenizer, prompt, add_special_tokens=add_special_tokens
                )
                if prompt_tokens is not None
                else list(encode(prompt, add_special_tokens=add_special_tokens))
            )
        except Exception:
            logger.debug(
                "Harmony no-thinking prompt tokenization failed",
                exc_info=True,
            )
            return prompt, None

        # Canonical GPT-OSS templates end at ``<|start|>assistant``. Refuse
        # to inject into a custom template with a different boundary.
        if tuple(prompt_ids[-len(assistant_prefix_ids) :]) != assistant_prefix_ids:
            logger.debug(
                "Harmony no-thinking skipped: generation prompt does not end "
                "with <|start|>assistant"
            )
            return prompt, None

        if prompt_tokens is not None:
            prompt_tokens.remember(
                tokenizer,
                prompt + "".join(_HARMONY_NO_THINKING_SUFFIX_TOKENS),
                [*prompt_ids, *suffix_ids],
                add_special_tokens=add_special_tokens,
            )
        if as_token_ids:
            return [*prompt_ids, *suffix_ids], suffix_ids
        return prompt + "".join(_HARMONY_NO_THINKING_SUFFIX_TOKENS), suffix_ids

    def _align_owned_stop_scope(self, kwargs, context) -> None:
        """Scope stop strings by the same rendered suffix the output owner uses."""
        scope = kwargs.get("reasoning_stop_scope")
        if context is None or not getattr(scope, "prompt_owned", False):
            return
        from dataclasses import replace

        from ..parsing.prompt_owner import owned_initial_channel

        kwargs["reasoning_stop_scope"] = replace(
            scope, starts_in_reasoning=owned_initial_channel(context) == "reasoning"
        )

    def _prompt_parse_context(
        self,
        prompt,
        thinking,
        tools,
        template_kwargs,
        prefix,
        messages,
        num_images=0,
        continue_final_message=False,
    ):
        from ..prompt_parse_context import (
            continuation_prompt_parse_context,
            prompt_parse_context,
        )
        from ..utils.chat_template import is_flint_chat_template

        # Native token-routed families keep their existing ownership contract.
        if not isinstance(prompt, str):
            return None
        applicator = self.tokenizer
        if (
            self._is_mllm
            and self._processor
            and getattr(self._processor, "chat_template", None)
        ):
            applicator = self._processor
        flint = is_flint_chat_template(
            applicator, tools=tools, chat_template_kwargs=template_kwargs
        )
        if prefix and not prompt.endswith(prefix):
            return prompt_parse_context(
                prompt, thinking=thinking, flint_template=flint, forced_prefix=prefix
            )
        if continue_final_message:
            return continuation_prompt_parse_context(
                prompt,
                messages,
                lambda rows, generation: self._apply_chat_template(
                    rows,
                    tools,
                    num_images=num_images,
                    enable_thinking=thinking,
                    add_generation_prompt=generation,
                    chat_template_kwargs=template_kwargs,
                ),
                thinking=thinking,
                flint=flint,
            )
        assistant_start = None
        try:
            history = self._apply_chat_template(
                messages,
                tools,
                num_images=num_images,
                enable_thinking=thinking,
                add_generation_prompt=False,
                chat_template_kwargs=template_kwargs,
            )
            rendered = prompt[: -len(prefix)] if prefix else prompt
            if (
                isinstance(history, str)
                and rendered.startswith(history)
                and len(rendered) > len(history)
            ):
                assistant_start = len(history)
        except Exception:
            # A template may not support history-only rendering. Metadata stays
            # unknown rather than guessing a role boundary from user text.
            logger.debug("Prompt boundary unavailable", exc_info=True)
        context = prompt_parse_context(
            prompt,
            thinking=thinking,
            assistant_start=assistant_start,
            flint_template=flint,
            forced_prefix=prefix or "",
        )
        return context

    def encode_prompt_text(self, prompt: str) -> list[int] | None:
        """Tokenize a rendered prompt exactly as the text scheduler will.

        Delegates to the scheduler's host-cached encoder so every caller that
        tokenizes the same rendered prompt for one request (context-length
        guard, prefix-boundary probe, admission) shares a single encode.
        Returns ``None`` when there is no text scheduler; callers then keep
        their own tokenizer call unchanged.
        """
        scheduler = getattr(
            getattr(getattr(self, "_engine", None), "engine", None), "scheduler", None
        )
        encode = getattr(scheduler, "_encode_prompt_string", None)
        if callable(encode):
            return list(encode(prompt))
        return None

    _MLLM_TEXT_IDS_PROBE = "Rapid-MLX text probe: 12 harbor tides.\n"

    def _mllm_text_ids_match_processor(self) -> bool:
        """Probe once whether text-only MLLM admission may take token IDs.

        A pre-tokenized MLLM prompt skips processor preparation and carries no
        attention mask or extra processor outputs. That is only equivalent when
        this processor's text-only output is exactly ``input_ids`` (equal to the
        reused encoding) plus at most an all-valid mask. Any other output (e.g.
        ``token_type_ids``) keeps the processor path for every request.
        """
        cached = self.__dict__.get("_mllm_text_ids_probe_result")
        if cached is not None:
            return bool(cached)
        result = False
        try:
            processor = getattr(self, "_processor", None)
            config = getattr(getattr(self, "_model", None), "config", None)
            if processor is not None and getattr(config, "model_type", None) != (
                "lfm3_vl"
            ):
                from ..mllm_batch_generator import _attention_mask_is_droppable
                from ..models.mlx_vlm_vendored.inputs import prepare_inputs

                probe = self._MLLM_TEXT_IDS_PROBE
                inputs = prepare_inputs(
                    processor,
                    images=None,
                    prompts=probe,
                    image_token_index=getattr(config, "image_token_index", None),
                )
                extra = {
                    key
                    for key, value in inputs.items()
                    if key not in ("input_ids", "attention_mask") and value is not None
                }
                ids = inputs.get("input_ids")
                ids = ids.tolist() if hasattr(ids, "tolist") else ids
                expected = RequestPromptTokens().encode(
                    self.tokenizer, probe, add_special_tokens=False
                )
                result = (
                    not extra
                    and _attention_mask_is_droppable(inputs.get("attention_mask"))
                    and ids == [expected]
                )
        except Exception:
            logger.debug(
                "MLLM text-id probe failed; keeping processor path", exc_info=True
            )
            result = False
        self.__dict__["_mllm_text_ids_probe_result"] = result
        return result

    def _request_prompt_ids(
        self, prompt, tokens: RequestPromptTokens, *, mllm_step: bool | None = None
    ) -> str | list[int]:
        if not isinstance(prompt, str):
            return list(prompt)
        tokenizer = self.tokenizer
        if mllm_step is None:
            mllm_step = self._is_mllm and getattr(self, "_engine", None) is None
        if mllm_step:
            # The MLLM processor tokenizes with ``tokenizer(prompt, ...)``, not
            # ``encode``. Only the standard fast-tokenizer contract makes the two
            # provably identical; any other tokenizer keeps the processor path.
            if (
                not RequestPromptTokens._is_fast_tokenizer(tokenizer)
                or not self._mllm_text_ids_match_processor()
            ):
                return prompt
            return tokens.encode(tokenizer, prompt, add_special_tokens=False)

        def encode():
            cached = self.encode_prompt_text(prompt)
            return cached if cached is not None else encode_prompt(tokenizer, prompt)

        return tokens.encode(
            tokenizer,
            prompt,
            add_special_tokens=adds_special_tokens(tokenizer, prompt),
            encode=encode,
        )

    def build_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        enable_thinking: bool | None = None,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        chat_template_kwargs: dict | None = None,
        _prompt_tokens=None,
    ) -> str:
        """Render the chat prompt for ``messages`` + ``tools`` without starting
        generation.

        ``add_generation_prompt`` (default True) toggles the assistant
        generation prefix; the reasoning-budget seed probe renders twice
        (True/False) and diffs to isolate the template-added prefix exactly.

        Used for streaming chat-template eager validation so ``TemplateError``
        surfaces as HTTP 400 instead of a mid-stream failure.
        """
        if not self._loaded:
            raise RuntimeError("Engine not loaded — call start() first")
        # Match chat()'s vision-placeholder preparation without loading media.
        # The reasoning-budget probe needs both generation-prefix renders on
        # the MLLM lane as well as on the text lane.
        num_images = (
            len(extract_multimodal_content(messages)[1])  # type: ignore[arg-type]
            if self._is_mllm
            else 0
        )
        template_tools = convert_tools_for_template(tools) if tools else None
        try:
            prompt = self._apply_chat_template(
                messages,
                tools=template_tools,
                num_images=num_images,
                enable_thinking=enable_thinking,
                add_generation_prompt=add_generation_prompt,
                chat_template_kwargs=chat_template_kwargs,
                continue_final_message=continue_final_message,
            )
        except Exception as exc:
            if not (
                len(messages) == 1
                and messages[0].get("role") == "system"
                and "No user query found in messages" in str(exc)
            ):
                raise
            token_ids, _ = self._shared_system_tools_prompt(
                messages, template_tools, enable_thinking, chat_template_kwargs
            )
            tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
            return str(tokenizer.decode(token_ids, skip_special_tokens=False))
        if continue_final_message:
            return prompt
        prepared, _ = self._prepare_harmony_no_thinking_prompt(
            prompt,
            enable_thinking=enable_thinking,
            has_tools=bool(template_tools),
            as_token_ids=False,
            **({"prompt_tokens": _prompt_tokens} if _prompt_tokens is not None else {}),
        )
        return prepared

    def _render_chat_prompt(
        self,
        messages: list[dict[str, Any]],
        template_tools: list[dict] | None,
        *,
        num_images: int,
        enable_thinking: bool | None,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        chat_template_kwargs: dict | None = None,
    ) -> tuple[str | list[int], int]:
        """Render a chat prompt, including the shared-prefix warm-up fallback."""
        # Agent warm-up may contain only the shared system and tools. Some
        # templates require a user turn; render two probes internally and
        # prefill only their common token prefix plus one disposable token.
        # The latter lets the scheduler snapshot the complete shared prefix.
        shared_warm_boundary = 0
        prompt: str | list[int]
        try:
            prompt = self._apply_chat_template(
                messages,
                template_tools,
                num_images=num_images,
                enable_thinking=enable_thinking,
                chat_template_kwargs=chat_template_kwargs,
                continue_final_message=continue_final_message,
                add_generation_prompt=add_generation_prompt,
            )
        except Exception as exc:
            if not (
                len(messages) == 1
                and messages[0].get("role") == "system"
                and "No user query found in messages" in str(exc)
            ):
                raise
            prompt, shared_warm_boundary = self._shared_system_tools_prompt(
                messages, template_tools, enable_thinking, chat_template_kwargs
            )
        return prompt, shared_warm_boundary

    def render_request_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        enable_thinking: bool | None = None,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        chat_template_kwargs: dict | None = None,
    ) -> str | list[int]:
        """Render the generation prompt without starting generation."""
        if not self._loaded:
            raise RuntimeError("Engine not loaded — call start() first")
        messages, _ = self._prepare_cache_stable_messages(messages)
        _, images, _ = extract_multimodal_content(messages)  # type: ignore[arg-type]
        template_tools = convert_tools_for_template(tools) if tools else None
        # Render placeholders before optional dimension-only image expansion.
        prompt, shared_warm_boundary = self._render_chat_prompt(
            messages,
            template_tools,
            num_images=len(images),
            enable_thinking=enable_thinking,
            chat_template_kwargs=chat_template_kwargs,
            continue_final_message=continue_final_message,
            add_generation_prompt=add_generation_prompt,
        )
        if not shared_warm_boundary and not continue_final_message:
            assert isinstance(prompt, str)
            prompt, _ = self._prepare_harmony_no_thinking_prompt(
                prompt,
                enable_thinking=enable_thinking,
                has_tools=bool(template_tools),
                as_token_ids=True,
            )
        processor = getattr(self, "_processor", None)
        if images and callable(getattr(processor, "expand_image_prompt", None)):
            from ..mllm_batch_generator import _expand_sized_image_prompt

            scheduler = getattr(self, "_mllm_scheduler", None)
            settings = getattr(scheduler, "config", None)
            if settings is not None:
                prompt = _expand_sized_image_prompt(
                    processor,
                    getattr(self._model, "config", None),
                    prompt,
                    images,
                    settings,
                )
        return prompt

    def _apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        num_images: int = 0,
        enable_thinking: bool | None = None,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        chat_template_kwargs: dict | None = None,
    ) -> str:
        """Apply chat template to messages.

        Uses the processor's (or tokenizer's) apply_chat_template with the
        full message list so that system prompts and conversation history
        are preserved.

        Args:
            messages: Chat messages in OpenAI format.
            tools: Converted tool definitions for template.
            num_images: Number of images (triggers MLLM message preparation).
            enable_thinking: Whether to enable thinking mode (None = auto).
        """
        messages = _normalize_tool_call_arguments_for_template(messages)

        # Choose the best template applicator.
        # For MLLM models, the processor handles special vision tokens.
        # For text-only models, the tokenizer is sufficient.
        #
        # Subtlety: some MLLM processors (notably ``Gemma3nProcessor`` and
        # ``Gemma3Processor`` as loaded by ``mlx_vlm.load``) expose
        # ``apply_chat_template`` as a method but ship ``chat_template=None``
        # at the processor layer — only the inner tokenizer carries the
        # Jinja template. Calling ``processor.apply_chat_template`` then
        # raises ``ValueError: Cannot use apply_chat_template because this
        # processor does not have a chat template.`` and every request
        # returns zero tokens. The inner tokenizer's template understands
        # the same image/audio content types (it's the source the processor
        # would have copied from), so falling back to it is safe for both
        # text-only and vision requests.
        template_applicator = None
        if (
            self._is_mllm
            and self._processor
            and hasattr(self._processor, "apply_chat_template")
            and getattr(self._processor, "chat_template", None)
        ):
            template_applicator = self._processor
        elif hasattr(self.tokenizer, "apply_chat_template"):
            template_applicator = self.tokenizer

        # Convert OpenAI image_url content parts to HuggingFace format
        # so the processor can insert the correct vision placeholder tokens.
        if self._is_mllm and num_images > 0:
            messages = self._prepare_mllm_messages(messages)

        # If no suitable applicator was found, pass self.tokenizer anyway;
        # the shared function will fall back to plain-text formatting when
        # apply_chat_template is missing.
        applicator = template_applicator or self.tokenizer
        template = getattr(applicator, "chat_template", None)
        template_identity = (
            template
            if isinstance(template, str)
            else (
                f"{getattr(template, '__module__', '')}."
                f"{getattr(template, '__qualname__', type(template).__qualname__)}:"
                f"{id(template)}"
                if callable(template)
                else None
            )
        )
        host_cache: PromptHostCache | None = getattr(self, "_prompt_host_cache", None)
        render_fingerprint = (
            host_cache.fingerprint(
                {
                    "schema": 1,
                    "kind": "render",
                    "model": self.model_name,
                    "applicator": (
                        f"{type(applicator).__module__}."
                        f"{type(applicator).__qualname__}:{id(applicator)}"
                    ),
                    "template": template_identity,
                    "messages": messages,
                    "tools": tools,
                    "num_images": num_images,
                    "enable_thinking": enable_thinking,
                    "add_generation_prompt": add_generation_prompt,
                    "continue_final_message": continue_final_message,
                    "chat_template_kwargs": chat_template_kwargs,
                }
            )
            if host_cache is not None and host_cache.enabled
            else None
        )
        cached_prompt = (
            host_cache.get_render(render_fingerprint)
            if host_cache is not None
            else None
        )
        if cached_prompt is not None:
            return cached_prompt

        prompt = shared_apply_chat_template(
            applicator,
            messages,
            tools=tools,
            enable_thinking=enable_thinking,
            model_name=self._model_name,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
            continue_final_message=continue_final_message,
        )
        if host_cache is not None:
            host_cache.put_render(render_fingerprint, prompt)
        return prompt

    @staticmethod
    def _prepare_mllm_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert OpenAI-style image_url content to HuggingFace format.

        The OpenAI API uses ``{"type": "image_url", "image_url": {"url": ...}}``
        while HuggingFace processors expect ``{"type": "image"}``.

        Args:
            messages: List of chat messages in OpenAI format. Each message is a
                dict with at least ``role`` and ``content`` keys.

        Returns:
            A new list of messages with ``image_url`` parts replaced by
            ``{"type": "image"}`` entries for the HuggingFace processor.
        """
        prepared = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                new_content = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") in (
                        "image_url",
                        "input_image",
                    ):
                        new_content.append({"type": "image"})
                    elif isinstance(part, (dict, str)):
                        new_content.append(part)
                    # skip non-dict/non-str parts to avoid passing unexpected types
                prepared.append({**msg, "content": new_content})
            else:
                prepared.append(msg)
        return prepared

    def _uses_mllm_request_path(
        self, images: list[str] | None, videos: list[str] | None
    ) -> bool:
        """Return whether this request needs the media-capable scheduler."""

        return bool(
            self._is_mllm
            and self._mllm_scheduler
            and (getattr(self, "_engine", None) is None or images or videos)
        )

    async def generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Generate a complete response (non-streaming).

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            stop: Stop sequences
            images: Optional image URLs/paths (for MLLM)
            videos: Optional video URLs/paths (for MLLM)
            **kwargs: Additional model-specific parameters

        Returns:
            GenerationOutput with complete text
        """
        if not self._loaded:
            await self.start()
        admission_token, owns_admission = self._ensure_generation_admission()

        def request_committed() -> None:
            self._transfer_admission_to_scheduler(
                admission_token, clear_context=owns_admission
            )

        from ..config import get_config

        clean_reasoning_parser = get_config().reasoning_parser
        clean_enable_thinking: bool | None = kwargs.pop("_clean_enable_thinking", None)
        clean_prompt_active: bool = kwargs.pop("_clean_prompt_active", False)
        continue_final_message = kwargs.pop("_continue_final_message", False)
        initial_channel = kwargs.pop("_output_router_initial_channel", None)
        request_prompt_tokens = kwargs.pop("_prompt_tokens", None)

        if self._uses_mllm_request_path(images, videos):
            mllm_scheduler = self._mllm_scheduler
            assert mllm_scheduler is not None
            # Media requests always use the MLLM scheduler; text requests reach
            # it only when the text scheduler could not share the weights.
            #
            # ``_assistant_text_prefix`` — see the text-engine branch
            # below for the rationale. The MLLM branch pops the same
            # key off ``kwargs`` so the forced-tool prefix is included
            # in the returned ``text`` / ``raw_text`` (codex r2 P2:
            # without this, qwen3-vl-2b-4bit's forced ``tool_choice``
            # path would fall through to the post-parse synthesis
            # fallback because the parser sees only the model
            # continuation, not the prefixed envelope).
            mllm_assistant_text_prefix = kwargs.pop("_assistant_text_prefix", "") or ""
            # OpenAI-spec penalty passthrough (#512). Mirror the LLM
            # branch below: pop the three penalty knobs out of kwargs
            # and forward to the MLLM scheduler so the route-layer
            # cascade (chat / completions / responses / anthropic) reaches
            # the per-request logits processors inside the VLM batch
            # generator. The remaining sampling controls are request-local too;
            # exact benchmark comparisons require the serving lane to preserve
            # the complete registered sampling contract.
            _mllm_sampling_kwargs = {
                key: kwargs.pop(key)
                for key in (
                    *_LANE_PARITY_SAMPLING_KEYS,
                    *_TEXT_ONLY_SAMPLING_KEYS,
                )
                if key in kwargs
            }
            _mllm_logits_processors = [
                processor
                for processor in _pop_lane_parity_processors(kwargs)
                if processor is not None
            ]
            prefix_boundary = kwargs.pop("prefix_boundary", 0)
            try:
                if request_prompt_tokens is not None:
                    prompt = await asyncio.to_thread(
                        run_prompt_work,
                        self,
                        self._request_prompt_ids,
                        prompt,
                        request_prompt_tokens,
                        mllm_step=True,
                    )
                output = await mllm_scheduler.generate(
                    prompt=prompt,
                    images=images,
                    videos=videos,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    video_fps=kwargs.pop("video_fps", None),
                    video_max_frames=kwargs.pop("video_max_frames", None),
                    lifecycle_admission_token=admission_token,
                    on_request_committed=request_committed,
                    logits_processors=_mllm_logits_processors,
                    prefix_boundary=prefix_boundary,
                    **_mllm_sampling_kwargs,
                )
            except BaseException:
                if owns_admission:
                    self.release_admission_reservation()
                raise
            mllm_full_text = output.output_text or ""
            if mllm_assistant_text_prefix:
                mllm_full_text = mllm_assistant_text_prefix + mllm_full_text

            reasoning, content, tool_calls = self._route_tokens_for_channels(
                output.output_token_ids,
                fallback_text=clean_output_text(
                    mllm_full_text,
                    muse_wire=self._muse_wire_model(),
                    reasoning_parser=clean_reasoning_parser,
                    enable_thinking=clean_enable_thinking,
                    prompt_thinking_active=clean_prompt_active,
                ),
                initial_channel=(initial_channel or "content")
                if continue_final_message
                else None,
            )
            return GenerationOutput(
                text=content,
                reasoning_text=reasoning,
                tool_calls=tool_calls,
                raw_text=mllm_full_text,
                tokens=output.output_token_ids
                if not mllm_assistant_text_prefix
                and not getattr(output, "matched_stop", None)
                else [],
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                cached_tokens=getattr(output, "cached_tokens", 0),
                finish_reason=output.finish_reason,
                # H-03: MLLM non-stream parity — propagate the matched
                # stop string for the Anthropic adapter.
                matched_stop=getattr(output, "matched_stop", None),
            )

        # Use LLM engine for text-only (non-MLLM models)
        from ..request import SamplingParams

        # Extended sampling params (#355). The route handler only forwards
        # keys it has explicit client values for, so any field absent from
        # kwargs falls back to SamplingParams' own defaults. All five
        # extended fields are wired into the scheduler — top_k via the
        # sampler, repetition/presence/frequency_penalty via mlx-lm's
        # make_logits_processors().
        _sp_kwargs = {
            key: kwargs.pop(key)
            for key in (*_LANE_PARITY_SAMPLING_KEYS, *_TEXT_ONLY_SAMPLING_KEYS)
            if key in kwargs
        }
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop or [],
            **_sp_kwargs,
        )

        # Forward prefix_boundary so multi-turn hybrid models save the
        # snapshot at the message boundary (#427). Set by ``chat()`` after
        # message-aware boundary computation; absent for raw-prompt callers.
        prefix_boundary = kwargs.pop("prefix_boundary", 0)
        exact_prefix_boundary = bool(kwargs.pop("exact_prefix_boundary", False))
        # PFlash routing hints (#287). chat()/stream_chat() set these
        # from tools / response_format; raw-prompt callers default to
        # the safe (un-protected) values.
        has_tools = bool(kwargs.pop("has_tools", False))
        requires_prompt_integrity = bool(kwargs.pop("requires_prompt_integrity", False))
        # Forced-tool-call prefix injected by ``chat()`` when the OpenAI
        # ``tool_choice`` is a forced function; the engine generates only
        # the continuation, so we prepend the prefix to the response text
        # below before the tool parser scans it.
        assistant_text_prefix = kwargs.pop("_assistant_text_prefix", "") or ""
        output_router_seed = kwargs.pop("_output_router_seed_token_ids", None)
        # Grammar-constrained tool calling (#558): per-request logits
        # processor forwarded to the scheduler's request_processors slot.
        (
            grammar_logits_processor,
            reasoning_budget_logits_processor,
            suppressed_tokens_logits_processor,
            dry_logits_processor,
        ) = _pop_lane_parity_processors(kwargs)
        if (
            not continue_final_message
            and output_router_seed is None
            and isinstance(prompt, str)
        ):
            # ``build_prompt(enable_thinking=False)`` is part of the public
            # engine contract and returns the prepared Harmony string. A
            # caller may feed that string back into ``generate()`` without
            # going through ``chat()``, which is normally responsible for
            # carrying the private router seed. Recover the seed from the
            # exact prepared suffix so routing starts in the prompt-opened
            # final channel on that composition path too.
            suffix = "".join(_HARMONY_NO_THINKING_SUFFIX_TOKENS)
            if prompt.endswith(suffix):
                base_prompt = prompt[: -len(suffix)]
                _, output_router_seed = self._prepare_harmony_no_thinking_prompt(
                    base_prompt,
                    enable_thinking=False,
                    has_tools=False,
                    as_token_ids=False,
                )
        try:
            if request_prompt_tokens is not None:
                prompt = await asyncio.to_thread(
                    run_prompt_work,
                    self,
                    self._request_prompt_ids,
                    prompt,
                    request_prompt_tokens,
                    mllm_step=False,
                )
            output = await self._engine.generate(
                prompt=prompt,
                sampling_params=sampling_params,
                prefix_boundary=prefix_boundary,
                exact_prefix_boundary=exact_prefix_boundary,
                has_tools=has_tools,
                requires_prompt_integrity=requires_prompt_integrity,
                grammar_logits_processor=grammar_logits_processor,
                reasoning_budget_logits_processor=reasoning_budget_logits_processor,
                suppressed_tokens_logits_processor=suppressed_tokens_logits_processor,
                dry_logits_processor=dry_logits_processor,
                lifecycle_admission_token=admission_token,
                on_request_committed=request_committed,
                **(
                    {"on_prompt_prepared": kwargs["_on_prompt_prepared"]}
                    if "_on_prompt_prepared" in kwargs
                    else {}
                ),
            )
        except BaseException:
            if owns_admission:
                self.release_admission_reservation()
            raise

        if assistant_text_prefix:
            # Prepend the forced prefix to the raw text so the tool
            # parser sees the complete wire envelope.
            output_text = assistant_text_prefix + (output.output_text or "")
            output.output_text = output_text
        text = clean_output_text(
            output.output_text,
            muse_wire=self._muse_wire_model(),
            reasoning_parser=clean_reasoning_parser,
            enable_thinking=clean_enable_thinking,
            prompt_thinking_active=clean_prompt_active,
        )
        # Token-level channel extraction via ``OutputRouter`` — the SAME
        # state machine the streaming path already uses
        # (``_stream_with_output_router``). For non-streaming we feed the
        # full token sequence through ``feed_sequence`` to get the
        # authoritative reasoning/content split. Text-based regex
        # cleaning above (``clean_output_text``) keeps working for the
        # happy paths (final channel present, or tool-call commentary
        # bail-out); the router result tells us when text-based cleaning
        # would be WRONG — specifically the "analysis channel only, no
        # final" case where ``_clean_gpt_oss_output``'s else branch
        # would otherwise leak the analysis body into ``content``
        # (issue #442). The router doesn't care about ``<|end|>``
        # terminators so it also recovers reasoning from truncated
        # output (``finish_reason=length`` mid-thinking).
        reasoning_text, text, structured_tool_calls = self._route_tokens_for_channels(
            output.output_token_ids,
            fallback_text=text,
            seed_token_ids=output_router_seed,
            initial_channel=(initial_channel or "content")
            if continue_final_message
            else None,
        )

        return GenerationOutput(
            text=text,
            raw_text=output.output_text,
            tokens=output.output_token_ids
            if not assistant_text_prefix and not getattr(output, "matched_stop", None)
            else [],
            reasoning_text=reasoning_text,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
            finish_reason=output.finish_reason,
            tool_calls=structured_tool_calls,
            cached_tokens=output.cached_tokens,
            # H-03: propagate the scheduler-pinned stop string so the
            # Anthropic ``/v1/messages`` adapter can surface
            # ``stop_reason="stop_sequence"`` + ``stop_sequence: <str>``.
            # ``None`` for EOS / length / no-stop and harmless to ignore
            # on the OpenAI surface (it already lumps stop+EOS under
            # ``finish_reason="stop"``).
            matched_stop=getattr(output, "matched_stop", None),
            spec_decode_metrics=getattr(output, "spec_decode_metrics", None),
            prompt_compression=getattr(output, "prompt_compression", None),
            timing_metrics=getattr(output, "timing_metrics", None),
            execution_reference=getattr(output, "execution_reference", None),
            execution_host=capture_local_execution_host(output),
        )

    @property
    def supports_prompt_logprobs(self) -> bool:
        return (
            not self.is_mllm
            and getattr(self._scheduler_config, "spec_decode", "none") == "none"
            and not getattr(self, "_force_spec_decode", False)
            and not getattr(self._scheduler_config, "enable_mtp", False)
            and not getattr(self._scheduler_config, "enable_suffix_decoding", False)
        )

    async def stream_generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        request_id: str | None = None,
        request_admitted_event: asyncio.Event | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """
        Stream generation token by token.

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            stop: Stop sequences
            images: Optional image URLs/paths (for MLLM)
            videos: Optional video URLs/paths (for MLLM)
            request_id: Optional caller-provided request identity. Streaming
                API routes use the public response id so cancellation and
                scheduler admission address the same request.
            request_admitted_event: Optional route notification set after
                scheduler admission, before waiting for the first output.
            **kwargs: Additional model-specific parameters. C-01:
                ``request_id_holder`` (``list[str | None]``) — when
                provided, the engine writes the admitted scheduler
                ``request_id`` into ``holder[0]`` the moment
                ``add_request`` returns. The route layer's
                ``_disconnect_guard`` reads the same holder so it can
                force-call ``scheduler.abort_request`` on client
                disconnect WITHOUT relying solely on the
                generator-close cascade (which can stall in production
                when Starlette's ``is_disconnected()`` never reports
                True — Astrid r3 saw ``disconnect_guard`` poll 70+
                times before the runaway generation finally hit its
                token cap). When ``None`` (default) this is a no-op —
                preserves the pre-C-01 contract for callers that don't
                need force-abort.

        Yields:
            GenerationOutput with incremental text
        """
        if not self._loaded:
            await self.start()

        # C-01: extract optional request_id holder so the route's
        # disconnect_guard can force-abort the scheduler on client
        # disconnect. Popped from kwargs so it never reaches the
        # scheduler's add_request (which would reject unknown kwargs).
        from ..config import get_config

        clean_reasoning_parser = get_config().reasoning_parser
        clean_enable_thinking: bool | None = kwargs.pop("_clean_enable_thinking", None)
        clean_prompt_active: bool = kwargs.pop("_clean_prompt_active", False)
        request_id_holder = kwargs.pop("request_id_holder", None)
        admission_token, owns_admission = self._ensure_generation_admission()
        request_committed = False

        def commit_admission() -> None:
            nonlocal request_committed
            self._transfer_admission_to_scheduler(
                admission_token, clear_context=owns_admission
            )
            request_committed = True

        def release_uncommitted_admission() -> None:
            if owns_admission and not request_committed:
                self.release_admission_reservation()

        request_prompt_tokens = kwargs.pop("_prompt_tokens", None)

        if self._uses_mllm_request_path(images, videos):
            mllm_scheduler = self._mllm_scheduler
            assert mllm_scheduler is not None
            # Media always stays on MLLMScheduler; text-only requests use the
            # shared-weight text scheduler whenever it is available.
            # OpenAI-spec penalty and exact-length benchmark passthrough — see
            # ``generate()`` MLLM branch above for the rationale.
            _mllm_sampling_kwargs = {
                key: kwargs.pop(key)
                for key in (
                    *_LANE_PARITY_SAMPLING_KEYS,
                    *_TEXT_ONLY_SAMPLING_KEYS,
                )
                if key in kwargs
            }
            _mllm_logits_processors = [
                processor
                for processor in _pop_lane_parity_processors(kwargs)
                if processor is not None
            ]
            prefix_boundary = kwargs.pop("prefix_boundary", 0)
            try:
                if request_prompt_tokens is not None:
                    prompt = await asyncio.to_thread(
                        run_prompt_work,
                        self,
                        self._request_prompt_ids,
                        prompt,
                        request_prompt_tokens,
                        mllm_step=True,
                    )
                request_id = await mllm_scheduler.add_request_async(
                    request_id=request_id,
                    prompt=prompt,
                    images=images,
                    videos=videos,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    video_fps=kwargs.pop("video_fps", None),
                    video_max_frames=kwargs.pop("video_max_frames", None),
                    lifecycle_admission_token=admission_token,
                    on_request_committed=commit_admission,
                    logits_processors=_mllm_logits_processors,
                    prefix_boundary=prefix_boundary,
                    **_mllm_sampling_kwargs,
                )
            except BaseException:
                release_uncommitted_admission()
                raise
            # C-01 force-abort: publish the scheduler request id so the
            # route's disconnect_guard can call abort_request directly.
            if request_id_holder is not None:
                try:
                    request_id_holder[0] = request_id
                except Exception:
                    logger.debug(
                        "[stream_generate] request_id_holder publish failed",
                        exc_info=True,
                    )
            if request_admitted_event is not None:
                request_admitted_event.set()

            async for output in mllm_scheduler.stream_outputs(request_id):
                # ``logprobs`` is now wired through from
                # ``MLLMScheduler._process_batch_responses`` (the
                # ``MLLMBatchResponse`` carries them but the prior
                # ``RequestOutput`` construction dropped the field).
                # Pre-fix, MLLM streams hit the route's logprobs
                # extractor with ``chunk.logprobs=None`` and the
                # OpenAI ``choices[0].logprobs`` slot was always
                # ``null`` — even when the client asked for
                # ``logprobs=true, top_logprobs=K``.
                yield GenerationOutput(
                    text=clean_output_text(
                        output.output_text,
                        muse_wire=self._muse_wire_model(),
                        reasoning_parser=clean_reasoning_parser,
                        enable_thinking=clean_enable_thinking,
                        prompt_thinking_active=clean_prompt_active,
                    ),
                    new_text=output.new_text,
                    tokens=output.new_token_ids,
                    prompt_tokens=output.prompt_tokens,
                    completion_tokens=output.completion_tokens,
                    cached_tokens=getattr(output, "cached_tokens", 0),
                    finished=output.finished,
                    finish_reason=output.finish_reason,
                    logprobs=output.logprobs,
                    # H-03: MLLM stream parity — propagate the matched
                    # stop string for the Anthropic adapter.
                    matched_stop=getattr(output, "matched_stop", None),
                    spec_decode_metrics=getattr(output, "spec_decode_metrics", None),
                    timing_metrics=getattr(output, "timing_metrics", None),
                    execution_reference=getattr(output, "execution_reference", None),
                    execution_host=capture_local_execution_host(output),
                )
            return

        # Use LLM engine for text-only
        from ..request import SamplingParams

        # Extended sampling params (#355) — see generate() for rationale.
        _sp_kwargs = {
            key: kwargs.pop(key)
            for key in (*_LANE_PARITY_SAMPLING_KEYS, *_TEXT_ONLY_SAMPLING_KEYS)
            if key in kwargs
        }
        try:
            sampling_params = SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop or [],
                prompt_logprobs=kwargs.pop("_prompt_logprobs", None),
                stop_holdback=kwargs.pop("_stop_holdback", True),
                **_sp_kwargs,
            )

            prefix_boundary = kwargs.pop("prefix_boundary", 0)
            exact_prefix_boundary = bool(kwargs.pop("exact_prefix_boundary", False))
            # PFlash routing hints (#287) — parity with generate().
            has_tools = bool(kwargs.pop("has_tools", False))
            requires_prompt_integrity = bool(
                kwargs.pop("requires_prompt_integrity", False)
            )
            # Grammar-constrained tool calling (#558) — streaming parity.
            (
                grammar_logits_processor,
                reasoning_budget_logits_processor,
                suppressed_tokens_logits_processor,
                dry_logits_processor,
            ) = _pop_lane_parity_processors(kwargs)
            if request_prompt_tokens is not None:
                prompt = await asyncio.to_thread(
                    run_prompt_work,
                    self,
                    self._request_prompt_ids,
                    prompt,
                    request_prompt_tokens,
                    mllm_step=False,
                )
            request_id = await self._engine.add_request(
                request_id=request_id,
                prompt=prompt,
                sampling_params=sampling_params,
                prefix_boundary=prefix_boundary,
                exact_prefix_boundary=exact_prefix_boundary,
                has_tools=has_tools,
                requires_prompt_integrity=requires_prompt_integrity,
                grammar_logits_processor=grammar_logits_processor,
                reasoning_budget_logits_processor=reasoning_budget_logits_processor,
                suppressed_tokens_logits_processor=suppressed_tokens_logits_processor,
                dry_logits_processor=dry_logits_processor,
                lifecycle_admission_token=admission_token,
                on_request_committed=commit_admission,
                **(
                    {"on_prompt_prepared": kwargs["_on_prompt_prepared"]}
                    if "_on_prompt_prepared" in kwargs
                    else {}
                ),
            )
        except BaseException:
            release_uncommitted_admission()
            raise
        # C-01 force-abort: publish the scheduler request id (text path)
        # so the route's disconnect_guard can call abort_request directly
        # on client disconnect.
        if request_id_holder is not None:
            try:
                request_id_holder[0] = request_id
            except Exception:
                logger.debug(
                    "[stream_generate] request_id_holder publish failed",
                    exc_info=True,
                )
        if request_admitted_event is not None:
            request_admitted_event.set()

        # F-012 belt-and-suspenders: ``stream_outputs.finally`` already
        # aborts on any abnormal exit AFTER it enters its ``try`` block.
        # But there is a narrow window between ``add_request`` returning
        # (request is in the scheduler) and ``stream_outputs.try``
        # actually starting (the implicit ``await __anext__`` on the
        # async generator) where a propagated ``GeneratorExit`` /
        # ``CancelledError`` would skip the inner ``finally`` entirely,
        # leaving the request alive in the scheduler with no consumer.
        # The window is one implicit ``await`` deep but real under
        # storm conditions — cancellations triggered by the
        # ``StreamingResponse`` task group can land between the two
        # yields here. The outer ``try/finally`` below ensures we
        # ALWAYS abort once ``add_request`` has succeeded, no matter
        # how this generator unwinds. The deferred-abort scheduler
        # path (``_pending_abort_ids`` set processed by the next
        # ``step()``) is idempotent, so the common case where
        # ``stream_outputs.finally`` also aborts cannot corrupt
        # anything — the second abort just no-ops on a request that
        # was already finished.
        try:
            async for output in self._engine.stream_outputs(request_id):
                text = clean_output_text(
                    output.output_text,
                    muse_wire=self._muse_wire_model(),
                    reasoning_parser=clean_reasoning_parser,
                    enable_thinking=clean_enable_thinking,
                    prompt_thinking_active=clean_prompt_active,
                )

                yield GenerationOutput(
                    text=text,
                    new_text=output.new_text,
                    tokens=output.new_token_ids,
                    prompt_tokens=output.prompt_tokens,
                    completion_tokens=output.completion_tokens,
                    finished=output.finished,
                    finish_reason=output.finish_reason,
                    logprobs=output.logprobs,
                    cached_tokens=output.cached_tokens,
                    # H-03: text stream parity — propagate the matched
                    # stop string for the Anthropic adapter.
                    matched_stop=getattr(output, "matched_stop", None),
                    spec_decode_metrics=getattr(output, "spec_decode_metrics", None),
                    prompt_compression=getattr(output, "prompt_compression", None),
                    timing_metrics=getattr(output, "timing_metrics", None),
                    execution_reference=getattr(output, "execution_reference", None),
                    execution_host=capture_local_execution_host(output),
                )
        finally:
            # Best-effort defensive abort. Codex r2 P1 #2 concern: this
            # runs on the asyncio event-loop thread (we're inside an
            # async generator's finally), while scheduler.add_request
            # is dispatched through the MLX executor. The thread-safety
            # contract that makes this safe is documented on
            # ``Scheduler.abort_request`` itself ("Queue request for
            # abort. Thread-safe, called from any thread. The actual
            # abort is deferred to the executor thread (inside step())
            # to avoid race conditions with in-flight Metal GPU
            # operations.") — it is a one-line ``set.add`` + log, NOT
            # the executor-thread ``_do_abort_request`` which the
            # scheduler's own ``_process_pending_aborts`` will run on
            # the next ``step()``. So the event loop is never blocked
            # here, and the executor-thread invariant is preserved.
            # ``_cleanup_request`` is also non-blocking — just dict
            # pops + a ``scheduler.remove_finished_request`` ``pop``.
            #
            # Idempotent against double-abort from
            # ``stream_outputs.finally``: adds the same id to
            # ``_pending_abort_ids`` twice, and ``_do_abort_request``
            # is itself idempotent for the already-finished case.
            try:
                eng = self._engine
                if eng is not None and hasattr(eng, "scheduler"):
                    # Thread-safe non-blocking enqueue — see
                    # docstring on ``Scheduler.abort_request``.
                    eng.scheduler.abort_request(request_id)
                if eng is not None and hasattr(eng, "_cleanup_request"):
                    # Non-blocking dict pops + idempotent.
                    eng._cleanup_request(request_id)
            except Exception:
                logger.debug(
                    "[stream_generate] best-effort cleanup raised for %s",
                    request_id,
                    exc_info=True,
                )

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
        """
        Chat completion (non-streaming).

        For MLLM models, media requests are routed through MLLMScheduler for
        vision-aware batched generation, and text-only requests through a
        shared-weight text scheduler.
        For non-MLLM models, uses the LLM engine with BatchGenerator.

        Args:
            messages: List of chat messages (OpenAI format)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            tools: Optional tool definitions
            images: Optional image URLs/paths
            videos: Optional video URLs/paths
            **kwargs: Additional model-specific parameters

        Returns:
            GenerationOutput with assistant response
        """
        if not self._loaded:
            await self.start()

        messages, transient_message_start = self._prepare_cache_stable_messages(
            messages
        )

        # Extract images/videos from messages (OpenAI multimodal format)
        # Note: We only use extracted media here, messages are already processed by server
        _, extracted_images, extracted_videos = extract_multimodal_content(messages)
        all_images = (images or []) + extracted_images
        all_videos = (videos or []) + extracted_videos

        # Extract enable_thinking before passing kwargs downstream
        enable_thinking = kwargs.pop("enable_thinking", None)
        chat_template_kwargs = kwargs.pop("chat_template_kwargs", None)
        add_generation_prompt = kwargs.pop("add_generation_prompt", True)
        continue_final_message = kwargs.pop("continue_final_message", False)
        # PFlash routing hints (#287). ``requires_prompt_integrity`` is
        # set by the route layer for response_format / structured-output
        # requests — those are hard-protected (no opt-out flag exists).
        # Tools, by contrast, are gated via ``has_tools`` + the
        # ``skip_when_tools`` config knob (CLI ``--pflash-include-tools``
        # inverts it). Do NOT force ``requires_prompt_integrity=True``
        # for tool requests here: it would short-circuit before
        # ``skip_when_tools`` is even consulted and make the documented
        # ``--pflash-include-tools`` opt-in inert (codex r6 BLOCKING).
        # The safe default still holds: ``skip_when_tools=True`` is the
        # config default, so tool prompts skip compression unless the
        # user explicitly opts in.
        requires_prompt_integrity = bool(kwargs.pop("requires_prompt_integrity", False))

        request_prompt_tokens = kwargs.pop("_prompt_tokens", None)

        # Convert tools for template
        template_tools = convert_tools_for_template(tools) if tools else None

        prompt, shared_warm_boundary = await asyncio.to_thread(
            run_prompt_work,
            self,
            self._render_chat_prompt,
            messages,
            template_tools,
            num_images=len(all_images),
            enable_thinking=enable_thinking,
            chat_template_kwargs=chat_template_kwargs,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
        )
        if continue_final_message:
            kwargs["_continue_final_message"] = True
        output_router_seed = None
        if not shared_warm_boundary and not continue_final_message:
            assert isinstance(prompt, str)
            prompt, output_router_seed = await asyncio.to_thread(
                run_prompt_work,
                self,
                self._prepare_harmony_no_thinking_prompt,
                prompt,
                enable_thinking=enable_thinking,
                has_tools=bool(template_tools),
                as_token_ids=True,
                **(
                    {"prompt_tokens": request_prompt_tokens}
                    if request_prompt_tokens is not None
                    else {}
                ),
            )
        if output_router_seed is not None:
            kwargs["_output_router_seed_token_ids"] = output_router_seed

        # ``forced_assistant_prefix`` — OpenAI-spec ``tool_choice`` forced
        # mode (#673). The route layer builds a parser-shaped prefix
        # (e.g. ``<tool_call>\n{"name": "X", "arguments":``) and we
        # append it directly to the rendered prompt. The model continues
        # from there, completing the tool call body in the parser's wire
        # format.  Currently the route only emits a prefix for the
        # ``hermes`` parser (the only verified JSON-body ``<tool_call>``
        # parser — see ``_verified_json_tool_call_parsers`` in
        # ``routes/chat.py``); other parsers fall through to the
        # post-parse synthesis fallback. Engine support is parser-
        # agnostic — any parser whose wire opener can be precomputed
        # by the route can opt in by extending the allowlist (codex r7 NIT).
        forced_assistant_prefix = kwargs.pop("forced_assistant_prefix", None)
        if forced_assistant_prefix:
            if isinstance(prompt, list):
                tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
                prompt = [
                    *prompt,
                    *tokenizer.encode(
                        forced_assistant_prefix, add_special_tokens=False
                    ),
                ]
            else:
                prompt = prompt + forced_assistant_prefix
            # When we prefix the assistant turn ourselves, the response
            # surface lacks the prefix bytes (the model only emits the
            # continuation). The tool parser needs to see the full
            # assistant body — propagate the prefix down to the engine
            # so it can prepend it to ``output.text`` before returning.
            kwargs["_assistant_text_prefix"] = forced_assistant_prefix

        # Compute prefix boundary for hybrid-model cache reuse (#427).
        # Must run on the NON-streaming path too — pydantic_ai / smolagents /
        # langchain default to ``stream:false`` and hit ``chat()`` directly.
        # PR #435 only wired this into ``stream_chat`` so the fix was a no-op
        # for the very SDKs fishloa was hitting; this closes that gap.
        #
        # Non-trimmable-cache gate: the boundary split routes through
        # ``BatchGenerator.insert_segments`` which on pure-Transformer models
        # (e.g. gpt-oss-20b-mxfp4-q8 harmony) corrupts the harmony tool-call channel
        # state across multi-turn-with-tools and the agent loops forever.
        # Pure Transformers don't need the boundary save anyway — the prefix
        # cache already reuses via trim+supersequence. Only hybrid models
        # (Mamba/DeltaNet+Transformer) have the "can't trim" constraint that
        # PR #435 was built to fix. Gating on ``is_hybrid`` keeps the fix
        # active where it's needed and inert where it broke things.
        if get_config().pin_system_prompt:
            await asyncio.to_thread(
                run_prompt_work,
                self,
                self._pin_system_prompt,
                messages,
                tools,
                enable_thinking,
                chat_template_kwargs,
            )
        if shared_warm_boundary and self._needs_prefix_boundary_snapshot():
            kwargs["prefix_boundary"] = shared_warm_boundary
            kwargs["exact_prefix_boundary"] = True
        elif self._needs_prefix_boundary_snapshot():
            if transient_message_start is None:
                prefix_boundary = await asyncio.to_thread(
                    run_prompt_work,
                    self,
                    self._compute_prefix_boundary,
                    messages,
                    tools,
                    generation_prompt=prompt,
                    **(
                        {"request_prompt_tokens": request_prompt_tokens}
                        if request_prompt_tokens is not None
                        else {}
                    ),
                    enable_thinking=enable_thinking,
                    chat_template_kwargs=chat_template_kwargs,
                )
            else:
                prefix_boundary = await asyncio.to_thread(
                    run_prompt_work,
                    self,
                    self._compute_prefix_boundary,
                    messages,
                    tools,
                    transient_message_start=transient_message_start,
                    generation_prompt=prompt,
                    **(
                        {"request_prompt_tokens": request_prompt_tokens}
                        if request_prompt_tokens is not None
                        else {}
                    ),
                    enable_thinking=enable_thinking,
                    chat_template_kwargs=chat_template_kwargs,
                )
            if prefix_boundary > 0:
                kwargs["prefix_boundary"] = prefix_boundary
                if not any(message.get("role") == "user" for message in messages):
                    kwargs["exact_prefix_boundary"] = True

        if tools:
            kwargs["has_tools"] = True
        if requires_prompt_integrity:
            kwargs["requires_prompt_integrity"] = True

        from ..prompt_parse_context import PromptContextCapture

        context = self._prompt_parse_context(
            prompt,
            enable_thinking,
            template_tools,
            chat_template_kwargs,
            forced_assistant_prefix,
            messages,
            num_images=len(all_images),
            continue_final_message=continue_final_message,
        )
        capture = PromptContextCapture(
            context, getattr(self.tokenizer, "tokenizer", self.tokenizer)
        )
        if context is not None and context.template_contract != "unknown":
            kwargs["_on_prompt_prepared"] = capture
        self._align_owned_stop_scope(kwargs, context)
        if continue_final_message:
            kwargs["_output_router_initial_channel"] = (
                getattr(context, "initial_channel", None) or "content"
            )

        if request_prompt_tokens is not None and not all_images and not all_videos:
            if (
                getattr(
                    getattr(getattr(self, "_model", None), "config", None),
                    "model_type",
                    None,
                )
                != "lfm3_vl"
            ):
                prompt = await asyncio.to_thread(
                    run_prompt_work,
                    self,
                    self._request_prompt_ids,
                    prompt,
                    request_prompt_tokens,
                )

        kwargs["_clean_enable_thinking"] = enable_thinking
        kwargs["_clean_prompt_active"] = (
            context is not None and context.initial_channel == "reasoning"
        )
        output = await self.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            **kwargs,
        )
        output.prompt_parse_context = capture.context
        return output

    def _is_hybrid_model(self) -> bool:
        """Is the loaded model a hybrid Mamba/DeltaNet + Transformer?

        The boundary-snapshot fix (#427) exists because hybrid models'
        linear-attention layers are non-trimmable: the prefix cache
        finds the LCP match but can't crop the Mamba state at the
        cut point, so a stored "full prompt+output" entry is unusable
        for a turn-2 prompt that shares only the prefix. The fix
        captures cache state mid-prefill at the message boundary so
        the next turn's lookup gets an exact-length match.

        Pure Transformer models don't have this constraint — trim works
        — so they don't need the boundary save. Worse, the boundary
        split routes through ``insert_segments`` which on gpt-oss-20b-mxfp4-q8
        empirically corrupts harmony tool-call channel state across
        multi-turn-with-tools (pydantic_ai multi_tool 5/6 → loops on
        ``add(3,4)``). Gating the entire boundary path on this flag is
        the smallest change that keeps the fix where it's needed and
        inert where it isn't.

        Returns False on any access error so a malformed engine state
        never *enables* the new path — fails closed.
        """
        if self._is_mllm and self._mllm_is_hybrid is not None:
            return self._mllm_is_hybrid
        try:
            return bool(self._engine.engine.model_config.is_hybrid)
        except (AttributeError, TypeError):
            return False

    def _needs_prefix_boundary_snapshot(self) -> bool:
        """Whether growing conversations need an explicit message boundary.

        Hybrid models need this because their recurrent cache state cannot be
        trimmed.  Some pure-attention models have the same constraint (for
        example DeepSeek V4's pooling KV cache).  The CLI detects those caches
        and enables ``hybrid_cache_entries``; use that signal here instead of
        incorrectly assuming every pure-attention cache is trimmable.
        """
        if self._is_hybrid_model():
            return True
        try:
            return (
                int(getattr(self._scheduler_config, "hybrid_cache_entries", 0) or 0) > 0
            )
        except (TypeError, ValueError):
            return False

    def _encode_rendered(self, tokenizer, rendered: str) -> list[int]:
        """Encode a rendered chat prompt the way this engine's admission does."""
        if self._is_mllm:
            return list(tokenizer.encode(rendered, add_special_tokens=False))
        return encode_prompt(tokenizer, rendered)

    def _shared_system_tools_prompt(
        self,
        messages: list[dict[str, Any]],
        template_tools: list[dict] | None,
        enable_thinking: bool | None,
        chat_template_kwargs: dict | None,
    ) -> tuple[list[int], int]:
        """Render a system+tools-only warm request without a visible user turn."""
        tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        probes = []
        for content in ("A", "界"):
            rendered = self._apply_chat_template(
                [*messages, {"role": "user", "content": content}],
                template_tools,
                enable_thinking=enable_thinking,
                chat_template_kwargs=chat_template_kwargs,
            )
            probes.append(
                self._encode_rendered(tokenizer, rendered)
                if isinstance(rendered, str)
                else list(rendered)
            )
        boundary = 0
        for left, right in zip(*probes):
            if left != right:
                break
            boundary += 1
        if boundary <= 0 or boundary >= len(probes[0]):
            raise ValueError("Chat template has no distinct shared system/tools prefix")
        # Keep the synthetic turn structurally complete. The scheduler stores
        # the exact shared boundary, while the single generated warmup token
        # must follow a valid assistant header rather than a cut-off user turn.
        return probes[0], boundary

    def _pin_system_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None,
        enable_thinking: bool | None,
        chat_template_kwargs: dict | None,
    ) -> None:
        """``--pin-system-prompt``: keep this request's system prompt cached.

        Best effort: a request without a system prompt, a template that cannot
        render one on its own, or an engine without the memory-aware cache
        simply pins nothing.
        """
        leading = list(
            itertools.takewhile(lambda m: m.get("role") == "system", messages)
        )
        scheduler = getattr(
            getattr(getattr(self, "_engine", None), "engine", None), "scheduler", None
        )
        cache = getattr(scheduler, "memory_aware_cache", None)
        if not leading or cache is None:
            return
        known = self.__dict__.setdefault("_pinned_system_prompts", {})
        try:
            key = json.dumps(
                [leading, tools, enable_thinking, chat_template_kwargs], default=str
            )
            prefix = known.get(key)
            if prefix is None:
                tokens, boundary = self._shared_system_tools_prompt(
                    leading,
                    convert_tools_for_template(tools) if tools else None,
                    enable_thinking,
                    chat_template_kwargs,
                )
                prefix = tokens[:boundary]
                if len(known) >= 16:
                    known.clear()
                known[key] = prefix
                logger.info("[pin_system_prompt] pinned %d tokens", boundary)
            cache.pin_prefix(prefix)
        except Exception:
            logger.debug("[pin_system_prompt] not pinned", exc_info=True)

    def _compute_prefix_boundary(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        *,
        transient_message_start: int | None = None,
        generation_prompt: str | list[int] | None = None,
        request_prompt_tokens=None,
        enable_thinking: bool | None = None,
        chat_template_kwargs: dict | None = None,
    ) -> int:
        """Compute the latest prefix that is stable across the next turn.

        The preferred boundary is the prompt rendered *without* the assistant
        generation marker.  That includes the latest user message but excludes
        the template-only suffix which is replaced by the real assistant turn
        on the next request.  Saving there prevents non-trimmable hybrid and
        DeepSeek-V4 caches from lagging one conversation turn.

        Some third-party templates do not make the no-generation rendering a
        strict prefix of the generation rendering.  For those, retain the
        historical dummy-last-user LCP boundary as a conservative fallback.
        """
        # Find index of last user message
        last_user_idx = None
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break
        if last_user_idx is None:
            # A system+tools-only completion can prime an agent's shared
            # prefix before its first user turn. The assistant marker in that
            # completion is not shared with a subsequent user message, so
            # snapshot their token LCP exactly (including recurrent state).
            if len(messages) != 1 or messages[0].get("role") != "system":
                return 0
            try:
                template_tools = convert_tools_for_template(tools) if tools else None
                warm = generation_prompt or self._apply_chat_template(
                    messages,
                    template_tools,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    chat_template_kwargs=chat_template_kwargs,
                )
                next_turn = self._apply_chat_template(
                    [*messages, {"role": "user", "content": "__prefix_probe__"}],
                    template_tools,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    chat_template_kwargs=chat_template_kwargs,
                )
                tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
                warm_tokens = (
                    (
                        tokenizer.encode(warm, add_special_tokens=False)
                        if self._is_mllm
                        else self.encode_prompt_text(warm)
                        or encode_prompt(tokenizer, warm)
                    )
                    if isinstance(warm, str)
                    else list(warm)
                )
                next_tokens = (
                    self._encode_rendered(tokenizer, next_turn)
                    if isinstance(next_turn, str)
                    else list(next_turn)
                )
                shared = 0
                for left, right in zip(warm_tokens, next_tokens):
                    if left != right:
                        break
                    shared += 1
                return min(shared, len(warm_tokens) - 1)
            except Exception:
                return 0
        try:
            template_tools = convert_tools_for_template(tools) if tools else None

            # The submitted generation prompt is the source of truth. Re-
            # rendering it here can change tokenization when request-scoped
            # template options (for example ``enable_thinking=False``) are in
            # effect, producing a boundary beyond the actual scheduler prompt.
            real_prompt = generation_prompt
            if real_prompt is None:
                real_prompt = self._apply_chat_template(
                    messages,
                    template_tools,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    chat_template_kwargs=chat_template_kwargs,
                )
            tokenizer = self.tokenizer
            if hasattr(tokenizer, "tokenizer"):
                tokenizer = tokenizer.tokenizer

            # The scheduler tokenizes this exact string next; going through
            # its host-cached encoder lets that call (and the route's
            # context-length count before it) reuse one encode.
            real_text: str | None
            if isinstance(real_prompt, str):
                real_text = real_prompt
                add_special = adds_special_tokens(tokenizer, real_prompt)
                if request_prompt_tokens is not None:
                    encoded = self.encode_prompt_text(real_prompt)
                    if encoded is not None:
                        # Text scheduler: keep its exact (host-cached) encode.
                        request_prompt_tokens.remember(
                            self.tokenizer,
                            real_prompt,
                            encoded,
                            add_special_tokens=add_special,
                        )
                    # Without a text scheduler this is the tokenizer's own
                    # encode, never doubling BOS; the shared Rust encoding also
                    # serves the MLLM admission's no-special-token IDs.
                    real_tokens = (
                        request_prompt_tokens.encode(
                            self.tokenizer,
                            real_prompt,
                            add_special_tokens=add_special,
                        )
                        if encoded is not None or tokenizer is self.tokenizer
                        else request_prompt_tokens.encode(
                            self.tokenizer,
                            real_prompt,
                            add_special_tokens=add_special,
                            encode=lambda: encode_prompt(tokenizer, real_prompt),
                        )
                    )
                else:
                    encoded = self.encode_prompt_text(real_prompt)
                    real_tokens = (
                        encoded
                        if encoded is not None
                        else encode_prompt(tokenizer, real_prompt)
                    )
            else:
                real_text = None
                real_tokens = list(real_prompt)
            markers = () if real_text is None else added_token_markers(tokenizer)

            def encode_variant(text: str) -> list[int]:
                # Variants share all but their last message or two with the
                # real prompt; re-encode only the differing tail when that
                # is provably equivalent, else encode in full as before.
                reused = (
                    None
                    if real_text is None
                    else encode_sharing_head(
                        real_text,
                        real_tokens,
                        text,
                        encode_tail=lambda tail: tokenizer.encode(
                            tail, add_special_tokens=False
                        ),
                        markers=markers,
                    )
                )
                return reused if reused is not None else encode_prompt(tokenizer, text)

            if transient_message_start is not None:
                future_prompt = self._apply_chat_template(
                    [
                        *messages[:transient_message_start],
                        {
                            "role": "assistant",
                            "content": "__rapid_mlx_boundary_probe__",
                        },
                    ],
                    template_tools,
                    add_generation_prompt=False,
                    enable_thinking=enable_thinking,
                    chat_template_kwargs=chat_template_kwargs,
                )
                future_tokens = encode_variant(future_prompt)
                transient_lcp = 0
                for real_token, future_token in zip(real_tokens, future_tokens):
                    if real_token != future_token:
                        break
                    transient_lcp += 1
                return max(0, transient_lcp - _PREFIX_BOUNDARY_REPLAY_TOKENS)

            stable_prompt = self._apply_chat_template(
                messages,
                template_tools,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
                chat_template_kwargs=chat_template_kwargs,
            )
            next_turn_prompt = self._apply_chat_template(
                [
                    *messages,
                    {
                        "role": "assistant",
                        "content": "__rapid_mlx_boundary_probe__",
                    },
                ],
                template_tools,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
                chat_template_kwargs=chat_template_kwargs,
            )

            stable_tokens = encode_variant(stable_prompt)
            next_turn_tokens = encode_variant(next_turn_prompt)
            stable_lcp = 0
            for real_token, stable_token in zip(real_tokens, stable_tokens):
                if real_token != stable_token:
                    break
                stable_lcp += 1

            # A useful snapshot must be strictly inside the generation prompt;
            # equality produces no inter-segment boundary in BatchGenerator.
            next_turn_lcp = 0
            for real_token, next_token in zip(real_tokens, next_turn_tokens):
                if real_token != next_token:
                    break
                next_turn_lcp += 1
            if (
                stable_lcp == len(stable_tokens)
                and next_turn_lcp >= len(stable_tokens)
                and stable_lcp < len(real_tokens)
            ):
                return max(0, stable_lcp - _PREFIX_BOUNDARY_REPLAY_TOKENS)

            # Conservative fallback for templates whose no-generation form is
            # not a strict prefix of their generation form.
            dummy_messages = list(messages)
            dummy_messages[last_user_idx] = {
                **messages[last_user_idx],
                "content": "XXXXXXXXXX",
            }
            dummy_prompt = self._apply_chat_template(
                dummy_messages,
                template_tools,
                enable_thinking=enable_thinking,
                chat_template_kwargs=chat_template_kwargs,
            )

            dummy_tokens = encode_variant(dummy_prompt)

            # Find LCP — the point where the two diverge is the boundary
            lcp = 0
            for j in range(min(len(real_tokens), len(dummy_tokens))):
                if real_tokens[j] != dummy_tokens[j]:
                    break
                lcp = j + 1

            boundary = min(lcp, next_turn_lcp) if stable_lcp else lcp
            return max(0, boundary - _PREFIX_BOUNDARY_REPLAY_TOKENS)
        except Exception:
            return 0

    @staticmethod
    def _prepare_cache_stable_messages(
        messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int | None]:
        """Strip internal priming metadata and locate its stable-prefix edge."""
        transient_start = next(
            (
                index
                for index, message in enumerate(messages)
                if message.get("_rapid_mlx_transient_priming") is True
            ),
            None,
        )
        cleaned = [
            {
                key: value
                for key, value in message.items()
                if key != "_rapid_mlx_transient_priming"
            }
            for message in messages
        ]
        return cleaned, transient_start

    def _muse_wire_model(self) -> bool:
        """True iff the serving checkpoint's model_type is muse_glimmer.

        Gates the ATEM channel demux in ``clean_output_text`` on model
        IDENTITY (offline config read, never-raises resolver) rather
        than on output-byte sniffing, so a non-muse model emitting
        literal wire-shaped text can never have content misclassified
        and erased (codex r6 #1). Resolved once per engine — the
        model_name is fixed for the engine's lifetime.
        """
        if getattr(self, "_is_muse_wire", None) is None:
            model_name = getattr(self, "_model_name", None)
            # Partial test/lifecycle fixtures may reach the helper before
            # model identity is installed. Do not cache that transient
            # absence as a permanent non-Muse decision.
            if model_name is None:
                return False
            self._is_muse_wire = _resolve_hf_model_type(model_name) == "muse_glimmer"
        return self._is_muse_wire

    def _route_tokens_for_channels(
        self,
        token_ids: list[int] | None,
        *,
        fallback_text: str,
        seed_token_ids: tuple[int, ...] | None = None,
        initial_channel: str | None = None,
    ) -> tuple[str, str, list[dict] | None]:
        """Run ``OutputRouter.feed_sequence`` on a completed token list.

        Returns ``(reasoning_text, content_text, structured_tool_calls)``
        for the non-streaming path. The router is the token-level state
        machine that the streaming path already trusts
        (``_stream_with_output_router``); using it here closes a long-
        standing gap where non-streaming relied on text-based
        ``clean_output_text`` regex parsing and leaked analysis-channel
        content into ``content`` when the model finished mid-thinking
        (``finish_reason=length`` — issue #442) or otherwise emitted no
        ``final`` channel.

        ``fallback_text`` is the result of ``clean_output_text`` — we
        keep it as ``content`` for cases the router doesn't override.
        The override fires when the router is authoritative AND
        text-based cleaning is known wrong — specifically when the
        router sees REASONING tokens but no CONTENT tokens (no
        ``final`` channel emitted), or when the router surfaced
        structured tool calls (their bodies must NOT bleed into
        content text via the un-cleaned commentary header).

        ``structured_tool_calls`` carries ``[{"name", "arguments"}]``
        entries from routers that natively parse the model's tool-call
        protocol (currently ``HarmonyStreamingRouter`` via
        openai-harmony's ``StreamableParser``). When non-None, the
        route layer bypasses text-based extraction entirely (see
        ``GenerationOutput.tool_calls`` plumbing). This eliminates the
        sentinel-delimited wire-text round-trip that previously lost
        tool calls whose JSON arguments contained literal harmony
        marker substrings — PR #515 codex round-12 / round-14 BLOCKING.
        """
        if not token_ids:
            return "", fallback_text, None
        router = self._create_output_router()
        if router is None:
            return "", fallback_text, None
        try:
            router.reset()
            if initial_channel is not None:
                router.seed_channel(initial_channel)
            for token_id in seed_token_ids or ():
                router.feed(token_id)
            routed = router.feed_sequence(token_ids)
        except Exception as e:
            logger.debug("OutputRouter sequence routing failed: %s", e)
            return "", fallback_text, None

        reasoning = routed.get("reasoning") or ""
        raw_tool_calls = routed.get("tool_calls") or []
        # Normalise to the structured ``{"name", "arguments"}`` shape
        # the route layer expects. The HarmonyStreamingRouter already
        # produces dicts; the legacy ``OutputRouter`` emits wire-text
        # strings (gemma4 / qwen / deepseek) which we leave to the
        # legacy text-based parser path — those models don't surface
        # structured payloads yet, so structured_tool_calls is None
        # for them and the existing fallback_text + regex extraction
        # flow continues unchanged.
        structured_tool_calls: list[dict] | None
        if raw_tool_calls and all(isinstance(tc, dict) for tc in raw_tool_calls):
            structured_tool_calls = list(raw_tool_calls)
        else:
            structured_tool_calls = None

        # When the router surfaces structured tool calls, the text-
        # based fallback path is dead weight — and worse, the
        # un-cleaned harmony commentary header still embedded in
        # ``fallback_text`` would bleed into the route's user-facing
        # ``content`` field. Force content to the router's CONTENT
        # channel result (final-channel text only) and drop the
        # commentary residue. Reasoning is also taken from the router
        # because the harmony reasoning parser cannot find an
        # ``<|end|>`` terminator on the analysis channel after the
        # tool call has consumed the commentary block.
        if structured_tool_calls is not None:
            return reasoning, routed.get("content") or "", structured_tool_calls

        # Override content ONLY when the router authoritatively says
        # there is no content channel AND there is reasoning. In every
        # other case we keep ``fallback_text`` so non-reasoning models
        # (router emits CONTENT only) keep their text-cleaning result.
        if routed.get("content") is None and reasoning:
            return reasoning, "", None

        return reasoning, fallback_text, None

    def _create_output_router(self) -> OutputRouter | None:
        """Create a per-request token router for supported tokenizer formats.

        Uses ``from_tokenizer_for_streaming`` so harmony models (gpt-oss)
        get routed through ``HarmonyStreamingRouter`` backed by
        openai-harmony's ``StreamableParser`` (issue #513). Falls back to
        the legacy custom state machine for non-harmony models and for
        harmony tokenizers whose IDs don't match the official encoding.

        Detection (``from_tokenizer_for_streaming`` →
        ``tokenizer.get_vocab()``) rebuilds the tokenizer's full vocab dict
        — ~60-85ms for a 262k-token Gemma vocab — and was previously paid on
        EVERY streaming request. The tokenizer and the harmony escape-hatch
        flags are fixed for the engine's lifetime, so the *detection result*
        (format + marker ``TokenMap``) is invariant; only the returned
        router's state machine is per-request. Memoize the detected
        ``(kind, TokenMap)`` once and rebuild a fresh, cheap router per
        request. This removes the entire ~84ms MLLM first-token overhead (the
        whole rapid-vs-mlx-vlm vision TTFT gap) and shaves the same
        per-request cost off every gemma-4 / gpt-oss streaming completion. The
        per-request router object is constructed exactly as before — this only
        skips re-scanning the vocab.
        """
        # Read the tokenizer first — the property can raise mid-lifecycle
        # ("not loaded" during a startup/teardown race). Treat that as the
        # legacy no-router path for THIS request without caching anything, so a
        # later (loaded) request still detects normally.
        try:
            tokenizer = self.tokenizer
        except Exception as e:
            logger.debug("OutputRouter unavailable (tokenizer error): %s", e)
            return None

        # Cache keyed on the tokenizer *object identity* so a model/tokenizer
        # hot-swap (a different ``self.tokenizer``) transparently re-detects
        # instead of serving a stale format map.
        cached = getattr(self, "_output_router_template", None)
        if cached is not None and cached[0] is tokenizer:
            template = cached[1]
        else:
            try:
                template = self._detect_output_router_template(tokenizer)
            except Exception as e:
                # A TRANSIENT detection failure (e.g. ``get_vocab()`` raising
                # during lazy init) must NOT be cached: caching the negative
                # result would permanently disable the router for this
                # tokenizer, silently leaking channel tokens into every later
                # response. Fall back to no-router for this request only and
                # retry detection next time — matching the pre-cache behavior
                # where every request re-ran detection. A *legitimate* "no
                # supported format" result returns ``None`` (not a raise) and
                # IS cached below.
                logger.debug("OutputRouter detection failed (will retry): %s", e)
                return None
            self._output_router_template = (tokenizer, template)

        if template is None:
            return None
        kind, token_map = template
        try:
            if kind == "harmony":
                from ..output_router_harmony import HarmonyStreamingRouter

                return HarmonyStreamingRouter(token_map, tokenizer)
            return OutputRouter(token_map, tokenizer)
        except Exception as e:
            logger.debug("OutputRouter rebuild failed for this request: %s", e)
            return None

    def _detect_output_router_template(
        self,
        tokenizer: Any,
    ) -> tuple[str, Any] | None:
        """One-time router-format detection (see ``_create_output_router``).

        Runs the full ``from_tokenizer_for_streaming`` scan once and captures
        the router *kind* (``"harmony"`` vs the legacy ``"legacy"`` state
        machine) plus its marker ``TokenMap``, so subsequent requests rebuild
        a router without re-reading the vocabulary. Returns ``None`` for a
        *legitimate* negative — no tokenizer, no supported format, or a format
        outside the allowlist — which the caller caches. Deliberately does NOT
        swallow exceptions: a transient failure (e.g. ``get_vocab()`` during
        lazy init) must propagate so the caller can retry instead of caching a
        permanently-broken no-router result.
        """
        if tokenizer is None:
            return None
        router = OutputRouter.from_tokenizer_for_streaming(
            tokenizer,
            force_harmony_streaming=self._force_openai_harmony_streaming,
            no_harmony_streaming=self._no_openai_harmony_streaming,
        )
        if router is None:
            return None
        if router.map.format_tag not in _OUTPUT_ROUTER_ALLOWLIST:
            return None
        # ``from_tokenizer_for_streaming`` returns either the legacy
        # ``OutputRouter`` state machine or a ``HarmonyStreamingRouter``;
        # remember which so the per-request rebuild picks the same class.
        from ..output_router_harmony import HarmonyStreamingRouter

        kind = "harmony" if isinstance(router, HarmonyStreamingRouter) else "legacy"
        return (kind, router.map)

    def _make_routed_output(
        self,
        source: GenerationOutput,
        event,
        *,
        new_text: str | None = None,
        finished: bool = False,
        finish_reason: str | None = None,
        logprobs=None,
    ) -> GenerationOutput:
        # Propagate structured tool-call payload from the router event
        # when present (HarmonyStreamingRouter on TOOL_CALL channel
        # close). Carrying it on the per-token streaming output lets
        # the postprocessor emit a structured ``tool_call`` StreamEvent
        # directly instead of round-tripping through text-based
        # extraction — the same bypass the non-streaming path uses via
        # ``GenerationOutput.tool_calls``.
        tool_calls = None
        event_tc = getattr(event, "tool_call", None)
        if event_tc is not None:
            tool_calls = [event_tc]
        return GenerationOutput(
            text=source.text,
            new_text=event.text if new_text is None else new_text,
            tokens=[event.token_id] if event.token_id is not None else [],
            prompt_tokens=source.prompt_tokens,
            completion_tokens=source.completion_tokens,
            finished=finished,
            finish_reason=finish_reason,
            logprobs=logprobs,
            channel=_channel_name(event.channel),
            tool_calls=tool_calls,
            cached_tokens=source.cached_tokens,
            # H-03: preserve matched_stop through the router-wrapped
            # streaming chunks so the terminal chunk still carries it
            # for /v1/messages stop_sequence surfacing.
            matched_stop=source.matched_stop,
            spec_decode_metrics=source.spec_decode_metrics,
            prompt_compression=source.prompt_compression,
            timing_metrics=source.timing_metrics if finished else None,
            execution_reference=source.execution_reference if finished else None,
            execution_host=source.execution_host if finished else None,
        )

    def _routed_finish_sentinel(self, source: GenerationOutput) -> GenerationOutput:
        return GenerationOutput(
            text=source.text,
            new_text="",
            tokens=[],
            prompt_tokens=source.prompt_tokens,
            completion_tokens=source.completion_tokens,
            finished=True,
            finish_reason=source.finish_reason,
            logprobs=source.logprobs,
            channel=None,
            cached_tokens=source.cached_tokens,
            # H-03: preserve matched_stop on the terminal sentinel so
            # /v1/messages stop_sequence surfacing works on router-led
            # streams (harmony / gemma4).
            matched_stop=source.matched_stop,
            spec_decode_metrics=source.spec_decode_metrics,
            prompt_compression=source.prompt_compression,
            timing_metrics=source.timing_metrics,
            execution_reference=source.execution_reference,
            execution_host=source.execution_host,
        )

    def _finalize_output_router(
        self,
        router: OutputRouter,
        source: GenerationOutput,
    ) -> GenerationOutput | None:
        try:
            event = router.finalize()
        except Exception as e:
            # Unlike unavailable routers, mid-stream/finalize failures mean a
            # selected router broke after consuming request bytes; warn loudly.
            logger.warning("OutputRouter finalize failed; falling back: %s", e)
            return None
        if event is None:
            return None
        return self._make_routed_output(
            source,
            event,
            finished=True,
            finish_reason=source.finish_reason,
        )

    async def _stream_with_output_router(
        self,
        outputs: AsyncIterator[GenerationOutput],
        router: OutputRouter | None,
        *,
        stop_buffer: RoutedStopBuffer | None = None,
    ) -> AsyncIterator[GenerationOutput]:
        """Attach semantic channels to streamed chat tokens when supported.

        This intentionally emits one GenerationOutput per routed token, even
        when an upstream flush contains multiple tokens, so downstream
        postprocessing sees clean channel boundaries. For the common
        stream_interval=1 case without stops, preserve the scheduler's
        incremental detokenizer text. Stop-enabled requests consistently use
        router text, including deferred events and finalization.
        """
        async for output in outputs:
            if router is None:
                if stop_buffer is None:
                    yield output
                else:
                    for buffered in stop_buffer.feed(output):
                        yield buffered
                continue

            token_ids = output.tokens
            if not token_ids and stop_buffer is None:
                yield output
                continue

            # Normalize source logprobs to a per-step list so each routed
            # output can carry its own per-token distribution. Without this,
            # OutputRouter models (gemma4, harmony/gpt-oss) silently drop
            # ALL logprobs to the route — every ``logprobs=true`` request
            # returns a response missing the ``logprobs`` field entirely
            # because ``_extract_streaming_token_logprobs`` sees
            # ``chunk.logprobs is None`` for every routed chunk. Confirmed
            # on gpt-oss-20b-mxfp4-q8 PyPI v0.6.66 during the 2026-05-23 onboarding
            # sweep. PR #450 fixed the pre-existing AttributeError on the
            # non-routed path but couldn't surface this gap because its
            # tests use single-token GenerationOutput stubs that never go
            # through the router.
            src_logprobs = output.logprobs
            if isinstance(src_logprobs, list):
                lps_per_step = src_logprobs
            elif src_logprobs is not None:
                lps_per_step = [src_logprobs]
            else:
                lps_per_step = None

            routed_outputs: list[GenerationOutput] = []
            try:
                for tok_idx, token_id in enumerate(token_ids):
                    event = router.feed(token_id)
                    if event is None:
                        continue
                    # TOOL_CALL events are deferred multi-token aggregates: the
                    # router suppresses tokens during RouterState.TOOL_CALL and
                    # emits once on the end marker with event.text carrying the
                    # full decoded body. The single-token-flush optimization
                    # (use output.new_text) is retained without stops for
                    # CONTENT/REASONING, but for
                    # TOOL_CALL it would override the accumulated body with
                    # just the end-marker token's text, dropping the body on
                    # the floor and breaking streaming tool calls for gemma4
                    # and harmony — caught on gemma-4-26b-4bit post-v0.6.61.
                    if event.channel == Channel.TOOL_CALL:
                        event_text = event.text
                        # Tool-call channel aggregates many tokens; the
                        # OpenAI spec doesn't define per-token logprobs for
                        # tool_calls deltas, so leave them off — matches
                        # pre-fix behavior for this channel only.
                        token_logprob = None
                    else:
                        event_text = (
                            output.new_text
                            if len(token_ids) == 1 and stop_buffer is None
                            else event.text
                        )
                        token_logprob = (
                            lps_per_step[tok_idx]
                            if lps_per_step is not None and tok_idx < len(lps_per_step)
                            else None
                        )
                    routed_outputs.append(
                        self._make_routed_output(
                            output,
                            event,
                            new_text=event_text,
                            logprobs=token_logprob,
                        )
                    )
            except Exception as e:
                # Unlike unavailable routers, mid-stream failures mean a
                # selected router broke after consuming request bytes; warn
                # loudly and disable routing for the rest of this request.
                logger.warning(
                    "OutputRouter failed; falling back to legacy parsers: %s", e
                )
                router = None
                routed_outputs = [output]

            if not routed_outputs:
                if output.finished:
                    finalized = (
                        self._finalize_output_router(router, output)
                        if router is not None
                        else None
                    )
                    routed_outputs.append(
                        finalized or self._routed_finish_sentinel(output)
                    )
                else:
                    continue

            elif output.finished and router is not None:
                finalized = self._finalize_output_router(router, output)
                if finalized is None:
                    routed_outputs[-1] = replace(
                        routed_outputs[-1],
                        finished=True,
                        finish_reason=output.finish_reason,
                        timing_metrics=output.timing_metrics,
                        execution_reference=output.execution_reference,
                        execution_host=output.execution_host,
                    )
                else:
                    routed_outputs.append(finalized)

            for routed in routed_outputs:
                if stop_buffer is None:
                    yield routed
                else:
                    for buffered in stop_buffer.feed(routed):
                        yield buffered

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        tools: list[dict] | None = None,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """
        Stream chat completion token by token.

        For MLLM models, media requests stream through MLLMScheduler and
        text-only requests through a shared-weight text scheduler.
        For non-MLLM models, uses the LLM engine with BatchGenerator.

        Args:
            messages: List of chat messages (OpenAI format)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            tools: Optional tool definitions
            images: Optional image URLs/paths
            videos: Optional video URLs/paths
            **kwargs: Additional model-specific parameters

        Yields:
            GenerationOutput with incremental text
        """
        if not self._loaded:
            await self.start()

        messages, transient_message_start = self._prepare_cache_stable_messages(
            messages
        )

        # Extract images/videos from messages (OpenAI multimodal format)
        # Note: We only use extracted media here, messages are already processed by server
        _, extracted_images, extracted_videos = extract_multimodal_content(messages)
        all_images = (images or []) + extracted_images
        all_videos = (videos or []) + extracted_videos

        # Extract enable_thinking before passing kwargs downstream
        enable_thinking = kwargs.pop("enable_thinking", None)
        chat_template_kwargs = kwargs.pop("chat_template_kwargs", None)
        add_generation_prompt = kwargs.pop("add_generation_prompt", True)
        continue_final_message = kwargs.pop("continue_final_message", False)
        # PFlash routing hints (#287) — parity with chat(). Tools are
        # NOT auto-folded into ``requires_prompt_integrity``; the
        # ``has_tools`` flag plus ``skip_when_tools`` is the user-
        # facing knob (CLI ``--pflash-include-tools`` inverts the
        # default skip). See chat() comment for the codex r6 fix.
        requires_prompt_integrity = bool(kwargs.pop("requires_prompt_integrity", False))

        request_prompt_tokens = kwargs.pop("_prompt_tokens", None)

        # Convert tools for template
        template_tools = convert_tools_for_template(tools) if tools else None

        prompt, shared_warm_boundary = await asyncio.to_thread(
            run_prompt_work,
            self,
            self._render_chat_prompt,
            messages,
            template_tools,
            num_images=len(all_images),
            enable_thinking=enable_thinking,
            chat_template_kwargs=chat_template_kwargs,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
        )
        output_router_seed = None
        if not shared_warm_boundary and not continue_final_message:
            assert isinstance(prompt, str)
            prompt, output_router_seed = await asyncio.to_thread(
                run_prompt_work,
                self,
                self._prepare_harmony_no_thinking_prompt,
                prompt,
                enable_thinking=enable_thinking,
                has_tools=bool(template_tools),
                as_token_ids=True,
                **(
                    {"prompt_tokens": request_prompt_tokens}
                    if request_prompt_tokens is not None
                    else {}
                ),
            )

        # ``forced_assistant_prefix`` — see ``chat()`` for the rationale.
        # On the streaming path the prefix is also injected into the
        # prompt so the model continuation begins inside the parser's
        # wire envelope. The first streamed chunk gets a synthetic
        # ``new_text`` carrying the prefix bytes so route-layer
        # streaming tool-call parsers (hermes / qwen3coder) see the
        # complete envelope from the very first delta.
        forced_assistant_prefix = kwargs.pop("forced_assistant_prefix", None)
        if forced_assistant_prefix:
            if isinstance(prompt, list):
                tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
                prompt = [
                    *prompt,
                    *tokenizer.encode(
                        forced_assistant_prefix, add_special_tokens=False
                    ),
                ]
            else:
                prompt = prompt + forced_assistant_prefix

        # Compute prefix boundary for cache — non-trimmable-cache gate, see
        # ``chat()`` for the rationale. Path parity: stream and non-stream
        # must apply the same gating condition so a future change can't
        # silently regress one path while keeping the other green.
        if get_config().pin_system_prompt:
            await asyncio.to_thread(
                run_prompt_work,
                self,
                self._pin_system_prompt,
                messages,
                tools,
                enable_thinking,
                chat_template_kwargs,
            )
        if shared_warm_boundary and self._needs_prefix_boundary_snapshot():
            kwargs["prefix_boundary"] = shared_warm_boundary
            kwargs["exact_prefix_boundary"] = True
        elif self._needs_prefix_boundary_snapshot():
            if transient_message_start is None:
                prefix_boundary = await asyncio.to_thread(
                    run_prompt_work,
                    self,
                    self._compute_prefix_boundary,
                    messages,
                    tools,
                    generation_prompt=prompt,
                    **(
                        {"request_prompt_tokens": request_prompt_tokens}
                        if request_prompt_tokens is not None
                        else {}
                    ),
                    enable_thinking=enable_thinking,
                    chat_template_kwargs=chat_template_kwargs,
                )
            else:
                prefix_boundary = await asyncio.to_thread(
                    run_prompt_work,
                    self,
                    self._compute_prefix_boundary,
                    messages,
                    tools,
                    transient_message_start=transient_message_start,
                    generation_prompt=prompt,
                    **(
                        {"request_prompt_tokens": request_prompt_tokens}
                        if request_prompt_tokens is not None
                        else {}
                    ),
                    enable_thinking=enable_thinking,
                    chat_template_kwargs=chat_template_kwargs,
                )
            if prefix_boundary > 0:
                kwargs["prefix_boundary"] = prefix_boundary
                if not any(message.get("role") == "user" for message in messages):
                    kwargs["exact_prefix_boundary"] = True

        if tools:
            kwargs["has_tools"] = True
        if requires_prompt_integrity:
            kwargs["requires_prompt_integrity"] = True

        # Keep routing channel/tool transitions during continuations. The
        # verified prompt context below seeds the already-open body channel.
        router = self._create_output_router()
        if router is not None and output_router_seed is not None:
            try:
                router.reset()
                for token_id in output_router_seed:
                    router.feed(token_id)
            except Exception as e:
                logger.warning(
                    "Harmony no-thinking output-router seed failed; "
                    "falling back to unrouted output: %s",
                    e,
                )
                router = None
        from ..prompt_parse_context import PromptContextCapture

        context = self._prompt_parse_context(
            prompt,
            enable_thinking,
            template_tools,
            chat_template_kwargs,
            forced_assistant_prefix,
            messages,
            num_images=len(all_images),
            continue_final_message=continue_final_message,
        )
        capture = PromptContextCapture(
            context, getattr(self.tokenizer, "tokenizer", self.tokenizer)
        )
        if context is not None and context.template_contract != "unknown":
            kwargs["_on_prompt_prepared"] = capture
        self._align_owned_stop_scope(kwargs, context)
        if continue_final_message and router is not None:
            router.seed_channel(getattr(context, "initial_channel", None) or "content")

        if request_prompt_tokens is not None and not all_images and not all_videos:
            if (
                getattr(
                    getattr(getattr(self, "_model", None), "config", None),
                    "model_type",
                    None,
                )
                != "lfm3_vl"
            ):
                prompt = await asyncio.to_thread(
                    run_prompt_work,
                    self,
                    self._request_prompt_ids,
                    prompt,
                    request_prompt_tokens,
                )

        if forced_assistant_prefix and kwargs.get("request_admitted_event") is None:
            kwargs["request_admitted_event"] = asyncio.Event()
        kwargs["_clean_enable_thinking"] = enable_thinking
        kwargs["_clean_prompt_active"] = (
            context is not None and context.initial_channel == "reasoning"
        )
        if router is not None:
            kwargs["_stop_holdback"] = False
        stream = self.stream_generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            **kwargs,
        )
        # Prime scheduler admission before exposing any synthetic prefix. The
        # route publishes the public request id with its first SSE frame; if a
        # forced prefix were yielded first, an immediate cancel could race the
        # scheduler registration and return 404 for a live request.
        stop_options = {}
        if router is not None and any(kwargs.get("stop") or ()):
            stop_options["stop_buffer"] = RoutedStopBuffer(
                kwargs["stop"],
                harmony=router.map.format_tag == "harmony",
                answer_scoped=kwargs.get("reasoning_stop_scope") is not None,
            )
        routed_stream = self._stream_with_output_router(stream, router, **stop_options)

        async def _first_engine_output() -> GenerationOutput | None:
            try:
                return await anext(routed_stream)
            except StopAsyncIteration:
                return None

        first_output: GenerationOutput | None = None
        engine_output_task: asyncio.Task[GenerationOutput | None] | None = None
        admission_task: asyncio.Task[None] | None = None
        try:
            if forced_assistant_prefix:
                admitted_event = kwargs.get("request_admitted_event")
                if admitted_event is not None:
                    # Start the engine generator so the scheduler can admit
                    # the request, but do not wait for the first decoded
                    # token. The prefix is valid as soon as the public ID is
                    # addressable.
                    engine_output_task = asyncio.create_task(_first_engine_output())
                    admission_task = asyncio.create_task(admitted_event.wait())

                    done, _ = await asyncio.wait(
                        {engine_output_task, admission_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if engine_output_task in done:
                        first_output = engine_output_task.result()
                    if admission_task not in done:
                        # The generator reached its first output without a
                        # late admission notification. That is still
                        # sufficient evidence that it was admitted, and the
                        # synthetic prefix must not reorder model output.
                        admission_task.cancel()
            else:
                try:
                    first_output = await anext(routed_stream)
                except StopAsyncIteration:
                    first_output = None

            if forced_assistant_prefix:
                # On the streaming path inject the forced prefix as a synthetic
                # first chunk so the route layer's streaming tool-call parser
                # sees the wire envelope opener from the very first delta.
                yield GenerationOutput(
                    text=forced_assistant_prefix,
                    new_text=forced_assistant_prefix,
                    prompt_tokens=0,
                    completion_tokens=0,
                    finished=False,
                    finish_reason=None,
                    prompt_parse_context=capture.context,
                )
                if first_output is None and engine_output_task is not None:
                    first_output = await engine_output_task
                if first_output is not None:
                    first_output.prompt_parse_context = capture.context
                    yield first_output
            elif first_output is not None:
                first_output.prompt_parse_context = capture.context
                yield first_output

            async for output in routed_stream:
                output.prompt_parse_context = capture.context
                yield output
        finally:
            # A failed, empty, or cancelled stream must not leave priming
            # tasks attached to the current event loop.
            if engine_output_task is not None and not engine_output_task.done():
                engine_output_task.cancel()
            if admission_task is not None and not admission_task.done():
                admission_task.cancel()

    def get_stats(self) -> dict[str, Any]:
        """Get engine statistics."""
        stats = {
            "engine_type": "batched",
            "model_name": self._model_name,
            "is_mllm": self._is_mllm,
            "loaded": self._loaded,
            "stream_interval": self._stream_interval,
        }
        if adapter := getattr(self, "_adapter", None):
            stats["adapter_sha256"] = adapter.digest
        prompt_host_cache = getattr(self, "_prompt_host_cache", None)
        if prompt_host_cache is not None:
            stats["prompt_host_cache"] = prompt_host_cache.stats()

        if self._mllm_scheduler:
            mllm_stats = self._mllm_scheduler.get_stats()
            stats["mllm_scheduler"] = mllm_stats
            # The health and Prometheus routes consume the common top-level
            # stats contract. MLLM scheduler values used to remain nested
            # under ``mllm_scheduler``, leaving Gemma's activity and token
            # counters permanently at zero while generation was successful.
            # Keep the detailed nested snapshot and promote the same fields
            # that the text engine exposes at the top level.
            for key in (
                "num_waiting",
                "num_running",
                "num_finished",
                "num_requests_processed",
                "max_num_waiting_observed",
                "max_num_running_observed",
                "observed_running_with_waiter",
                "total_prompt_tokens",
                "total_completion_tokens",
                "num_requests_cancelled",
                "num_requests_cancelled_via_disconnect",
                "num_repetition_loop_stops",
                "num_repetition_loop_breaks",
                "metal_active_memory_gb",
                "metal_peak_memory_gb",
                "metal_cache_memory_gb",
                "batch_generator",
                "vision_embedding_cache",
                "vision_cache",
                "prefix_cache",
                "media_prefix_cache",
                "model_performance",
            ):
                if key in mllm_stats:
                    stats[key] = mllm_stats[key]
            stats["steps_executed"] = getattr(self._mllm_scheduler, "_step_count", 0)
            if self._engine is not None:
                text_stats = self._engine.get_stats()
                stats["text_scheduler"] = text_stats
                for key in (
                    "num_waiting",
                    "num_running",
                    "num_finished",
                    "num_requests_processed",
                    "total_prompt_tokens",
                    "total_completion_tokens",
                    "num_requests_cancelled",
                    "num_requests_cancelled_via_disconnect",
                    "num_repetition_loop_stops",
                    "num_repetition_loop_breaks",
                ):
                    stats[key] = int(stats.get(key, 0) or 0) + int(
                        text_stats.get(key, 0) or 0
                    )
                stats["steps_executed"] += int(text_stats.get("steps_executed", 0) or 0)
            start_time = getattr(self, "_start_time", None)
            stats["uptime_seconds"] = (
                max(0.0, time.monotonic() - start_time)
                if start_time is not None
                else 0.0
            )
        elif self._engine:
            stats.update(self._engine.get_stats())

        return stats

    def get_cache_stats(self) -> dict[str, Any] | None:
        """Get cache statistics."""
        if self._mllm_scheduler:
            mllm_stats = self._mllm_scheduler.get_cache_stats()
            if self._engine is not None:
                text_stats = self._engine.get_cache_stats()
                if text_stats is not None:
                    combined = dict(mllm_stats or {})
                    combined["text_scheduler"] = text_stats
                    return combined
            return mllm_stats
        elif self._engine:
            return self._engine.get_cache_stats()
        return None

    def retain_prefix_cache(self, keep_recent: int) -> dict[str, int]:
        """Partially release scheduler KV state on the owning model worker."""
        if self._mllm_scheduler is not None or self._engine is None:
            raise RuntimeError("partial prefix release is unavailable for this backend")
        return self._engine.retain_prefix_cache(keep_recent)

    def clear_prefix_cache(self, *, reset_stats: bool = True) -> bool:
        """Clear reusable prompt state while keeping weights loaded."""
        cleared = False
        prompt_host_cache = getattr(self, "_prompt_host_cache", None)
        if prompt_host_cache is not None:
            cleared = prompt_host_cache.clear(reset_stats=reset_stats) > 0
        if self._mllm_scheduler:
            cleared = (
                self._mllm_scheduler.clear_prefix_cache(reset_stats=reset_stats)
                or cleared
            )
        if self._engine:
            cleared = (
                self._engine.clear_prefix_cache(reset_stats=reset_stats) or cleared
            )
        return cleared

    async def abort_request(
        self, request_id: str, *, error_kind: str | None = None
    ) -> bool:
        """Abort an active or queued batched request by request ID.

        Routes to whichever backend is loaded:
        - MLLMScheduler.abort_request is sync (returns bool).
        - AsyncEngineCore.abort_request is async (returns coroutine).

        Returns ``True`` when the engine accepted the abort, ``False`` if no
        backend is available or the request was already finished/not found.
        """
        import inspect

        if self.abort_guided_request(request_id):
            return True
        accepted = False
        if self._mllm_scheduler is not None:
            if error_kind is None:
                accepted = self._mllm_scheduler.abort_request(request_id)
            else:
                accepted = self._mllm_scheduler.abort_request(
                    request_id, error_kind=error_kind
                )
            if accepted and not getattr(self, "_mllm_native_text_engine", False):
                return True
        if self._engine is not None and hasattr(self._engine, "abort_request"):
            if error_kind is None:
                result = self._engine.abort_request(request_id)
            else:
                result = self._engine.abort_request(request_id, error_kind=error_kind)
            if inspect.isawaitable(result):
                result = await result
            accepted = bool(result) or accepted
        return accepted

    def _text_snapshot_dir(self, cache_dir: str) -> str:
        """Where the text engine keeps its conversations.

        Next to a vision model it uses its own cache classes, so it must not
        read what a text-only start of the same checkpoint saved.
        """
        if self._is_mllm:
            return os.path.normpath(cache_dir) + ".mllm-text"
        return cache_dir

    def save_cache_to_disk(self, cache_dir: str, should_abort=None) -> bool:
        """Save prefix cache to disk for persistence across restarts.

        ``should_abort`` is forwarded to the underlying engine so the
        lifespan SIGTERM-grace deadline can short-circuit a multi-GB
        flush; see ``EngineCore.save_cache_to_disk`` for details.
        """
        if getattr(self, "_adapter", None) is not None:
            from ..cache.protocol import CachePersistenceUnsupportedError

            raise CachePersistenceUnsupportedError(
                "--adapter disables persisted prefix/KV cache import and export"
            )

        # A vision checkpoint can also run a text engine, and each keeps its own
        # conversations. Text goes first: both share one shutdown deadline.
        saved = False
        if self._engine:
            saved = bool(
                self._engine.save_cache_to_disk(
                    self._text_snapshot_dir(cache_dir), should_abort=should_abort
                )
            )
        if self._is_mllm:
            scheduler = getattr(self, "_mllm_scheduler", None)
            save = getattr(scheduler, "save_prefix_cache_to_disk", None)
            if save is None:
                logger.info(
                    "[cache_persist] vision lane: no exact prefix scheduler available"
                )
            elif save(os.path.normpath(cache_dir) + ".mllm-exact", should_abort):
                saved = True
        return saved

    def load_cache_from_disk(
        self, cache_dir: str, replace: bool = False, protected_import: bool = True
    ) -> int:
        """Load prefix cache from disk. Returns number of entries loaded.

        ``replace=True`` (export/import "replace" strategy, #476) forwards
        to the underlying engine so the cache clear runs atomically on the
        mlx-step thread after index validation — see
        ``EngineCore.load_cache_from_disk``.

        ``protected_import`` (#1111 codex r3): True for explicit HTTP import
        (pin), False for startup auto-load (obey the retention bound).
        """
        if getattr(self, "_adapter", None) is not None:
            from ..cache.protocol import CachePersistenceUnsupportedError

            raise CachePersistenceUnsupportedError(
                "--adapter disables persisted prefix/KV cache import and export"
            )

        loaded = 0
        if self._engine:
            loaded = self._engine.load_cache_from_disk(
                self._text_snapshot_dir(cache_dir),
                replace=replace,
                protected_import=protected_import,
            )
        if self._is_mllm:
            scheduler = getattr(self, "_mllm_scheduler", None)
            load = getattr(scheduler, "load_prefix_cache_from_disk", None)
            if load is not None:
                loaded += int(load(os.path.normpath(cache_dir) + ".mllm-exact"))
        return loaded

    def save_cache_with_outcome(self, cache_dir: str, should_abort=None):
        """Forward to the inner engine's outcome-returning save (#1100 codex
        round 4 #2). Returns a ``SaveOutcome`` computed on the step thread.

        #1100 codex round 8 (#4): if the inner engine is absent (model not
        started / torn down) this is NOT an empty snapshot — it's an
        engine-not-loaded condition. Raise ``EngineNotReadyError`` so the cache
        route surfaces the advertised 503 instead of a 200 that publishes a
        lying empty manifest. (The bare ``save_cache_to_disk`` keeps its
        no-op-False for lifespan persistence, where "no engine, nothing to
        persist" is legitimate — only the export/import outcome path must fail
        loudly.) A loaded vision backend instead raises
        ``CachePersistenceUnsupportedError``: its cache can be saved for the
        next start but not exported, even when a text lane is also loaded.
        """
        if getattr(self, "_adapter", None) is not None:
            from ..cache.protocol import CachePersistenceUnsupportedError

            raise CachePersistenceUnsupportedError(
                "--adapter disables persisted prefix/KV cache import and export"
            )

        if self._engine and not self._is_mllm:
            return self._engine.save_cache_with_outcome(
                cache_dir, should_abort=should_abort
            )
        from ..cache.protocol import EngineNotReadyError

        if self._is_mllm and self._loaded:
            from ..cache.protocol import CachePersistenceUnsupportedError

            raise CachePersistenceUnsupportedError(
                "prompt-cache export not supported for vision models"
            )
        raise EngineNotReadyError("cannot export cache: inner engine is not loaded")

    def load_cache_with_result(
        self, cache_dir: str, replace: bool = False, protected_import: bool = True
    ):
        """Forward to the inner engine's result-returning load (#1100 codex
        round 4 #2). Returns a ``LoadResult`` computed on the step thread.

        #1100 codex round 8 (#4): absent inner engine → raise
        ``EngineNotReadyError`` (→ route 503) rather than reporting a
        successful zero-entry load, matching ``save_cache_with_outcome``.

        ``protected_import`` (#1111 codex r3): defaults True — this
        result-returning path serves the EXPLICIT HTTP import (#476).
        """
        if getattr(self, "_adapter", None) is not None:
            from ..cache.protocol import CachePersistenceUnsupportedError

            raise CachePersistenceUnsupportedError(
                "--adapter disables persisted prefix/KV cache import and export"
            )

        if self._engine and not self._is_mllm:
            return self._engine.load_cache_with_result(
                cache_dir, replace=replace, protected_import=protected_import
            )
        from ..cache.protocol import EngineNotReadyError

        if self._is_mllm and self._loaded:
            from ..cache.protocol import CachePersistenceUnsupportedError

            raise CachePersistenceUnsupportedError(
                "prompt-cache import not supported for vision models"
            )
        raise EngineNotReadyError("cannot import cache: inner engine is not loaded")

    # ------------------------------------------------------------------
    # Guided generation (JSON schema constrained decoding via llguidance)
    # ------------------------------------------------------------------

    @property
    def supports_guided_generation(self) -> bool:
        """Whether the backend can constrain text on either serving lane."""
        return HAS_GUIDED

    def _register_guided_request(
        self,
        request_id: str,
        abort_event: threading.Event,
        owner_task: asyncio.Task | None = None,
    ) -> None:
        # A few lightweight embedding/tests construct the engine through
        # ``__new__`` to avoid loading MLX. Production always initializes
        # these in ``__init__``; keep that legacy construction shape usable.
        if not hasattr(self, "_guided_requests_lock"):
            self._guided_requests_lock = threading.Lock()
            self._guided_abort_events = {}
            self._guided_owner_tasks = {}
            self._guided_stopping = False
        elif not hasattr(self, "_guided_owner_tasks"):
            self._guided_owner_tasks = {}
        with self._guided_requests_lock:
            if getattr(self, "_guided_stopping", False):
                abort_event.set()
                stopped = True
            else:
                stopped = False
            if not stopped and request_id in self._guided_abort_events:
                raise RuntimeError("guided request identity is already active")
            if not stopped:
                self._guided_abort_events[request_id] = abort_event
                if owner_task is not None:
                    self._guided_owner_tasks[request_id] = owner_task
        if stopped:
            self._mark_lifecycle_aborted_tasks((owner_task,))
            raise GuidedGenerationCancelledError(lifecycle_task=owner_task)

    def _mark_lifecycle_aborted_tasks(
        self, tasks: tuple[asyncio.Task | None, ...]
    ) -> None:
        """Publish engine-owned cancellation through the route lifecycle ledger."""

        owners = tuple(task for task in tasks if task is not None)
        if not owners:
            return
        lock = getattr(self, "_admission_lock", None)
        if lock is None:
            return
        with lock:
            aborted_tasks = getattr(self, "_lifecycle_aborted_tasks", None)
            if aborted_tasks is None:
                aborted_tasks = weakref.WeakSet()
                self._lifecycle_aborted_tasks = aborted_tasks
            aborted_tasks.update(owners)

    def _finish_guided_request(
        self, request_id: str, abort_event: threading.Event
    ) -> bool:
        """Atomically commit completion and return whether cancellation won.

        Removal is identity-checked so a late worker callback cannot remove a
        newer request that reused the same public id.
        """

        with self._guided_requests_lock:
            if self._guided_abort_events.get(request_id) is abort_event:
                was_aborted = abort_event.is_set()
                self._guided_abort_events.pop(request_id, None)
                getattr(self, "_guided_owner_tasks", {}).pop(request_id, None)
                return was_aborted
        return abort_event.is_set()

    def abort_guided_request(self, request_id: str) -> bool:
        """Synchronously publish cancellation to a live guided worker."""

        lock = getattr(self, "_guided_requests_lock", None)
        abort_events = getattr(self, "_guided_abort_events", None)
        if lock is None or abort_events is None:
            return False
        with lock:
            abort_event = abort_events.get(request_id)
            if abort_event is None:
                return False
            abort_event.set()
            return True

    def _abort_all_guided_requests(self) -> None:
        """Close guided admission and unblock workers before shutdown."""

        lock = getattr(self, "_guided_requests_lock", None)
        registry = getattr(self, "_guided_abort_events", None)
        if lock is None or registry is None:
            return
        with lock:
            self._guided_stopping = True
            for abort_event in registry.values():
                abort_event.set()
            owner_tasks = tuple(getattr(self, "_guided_owner_tasks", {}).values())
        self._mark_lifecycle_aborted_tasks(owner_tasks)

    def finish_guided_handoff(self, request_id: str) -> _GuidedHandoffOutcome:
        """Transfer a retained guided identity to an admitted fallback.

        Returns cancellation plus the exact lifecycle owner so shutdown cannot
        be misreported as an explicit client cancel during the transfer.
        """

        lock = getattr(self, "_guided_requests_lock", None)
        registry = getattr(self, "_guided_abort_events", None)
        if lock is None or registry is None:
            return _GuidedHandoffOutcome(cancelled=False, lifecycle_task=None)
        with lock:
            abort_event = registry.pop(request_id, None)
            owner_task = getattr(self, "_guided_owner_tasks", {}).pop(request_id, None)
            return _GuidedHandoffOutcome(
                cancelled=bool(abort_event is not None and abort_event.is_set()),
                lifecycle_task=owner_task,
            )

    async def generate_with_schema(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        raise_on_failure: bool = False,
        **kwargs,
    ) -> GenerationOutput:
        """Generate JSON output constrained to a schema using guided decoding.

        Uses llguidance for constrained generation to guarantee the output is
        valid JSON matching the specified schema. Text engines use a worker
        thread; MLLM engines attach a request-local processor to their scheduler.
        MLLM reasoning callers must pass the parser's atomic reasoning_end_id;
        thinking preferences are preserved.

        Args:
            raise_on_failure: When True, raise ``RuntimeError`` instead of
                silently falling back to unconstrained ``self.chat(...)`` if
                ``_run_guided_generation`` returns ``None`` (llguidance
                import/grammar failure caught upstream). The non-streaming
                route leaves this False — a buffered unconstrained reply
                is acceptable degradation. The streaming route passes
                True so it can route the failure to
                ``stream_chat_completion`` instead of stalling on a
                buffered unconstrained response that defeats SSE
                (codex Round 2 finding on the guided-streaming PR).
        """
        import asyncio

        if not self.supports_guided_generation:
            from rapid_mlx.connect import package_install_command

            raise RuntimeError(
                "Guided generation not available. "
                f"Install with: {package_install_command('rapid-mlx[guided]')}"
            )

        if not self._loaded:
            await self.start()

        if self._is_mllm:
            from ..api.guided import build_json_schema_logits_processor

            # Direct callers supply the same atomic boundary resolved by the
            # route. Keep reasoning and media on the ordinary scheduler lane.
            reasoning_end_id = kwargs.pop("reasoning_end_id", None)
            thinking = kwargs.get("enable_thinking")
            if thinking is None:
                thinking = (kwargs.get("chat_template_kwargs") or {}).get(
                    "enable_thinking"
                )
            if reasoning_end_id is None and thinking is None:
                from ..api.guided import resolve_schema_reasoning_end_id
                from ..config import get_config

                parser = get_config().reasoning_parser
                if parser is not None:
                    reasoning_end_id = resolve_schema_reasoning_end_id(
                        self.tokenizer, parser
                    )
                    thinking = True
            if reasoning_end_id is None and thinking is True:
                reason = "MLLM guided reasoning requires an atomic reasoning_end_id"
                logger.warning(reason)
                raise RuntimeError(reason)
            processor = await asyncio.to_thread(
                build_json_schema_logits_processor,
                self.tokenizer,
                json_schema,
                reasoning_end_id=reasoning_end_id,
            )
            if processor is None:
                reason = (
                    "MLLM schema processor initialization failed (tokenizer or grammar)"
                )
                logger.warning(reason)
                raise RuntimeError(reason)
            kwargs["grammar_logits_processor"] = processor
            if reasoning_end_id is None:
                kwargs.pop("reasoning_budget_logits_processor", None)
            return await self.chat(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                **kwargs,
            )

        # R12-M2 (codex round-1 P2 follow-up to Mira r12 R-1/R-2):
        # honour ``enable_thinking`` on the guided path. Pre-fix this
        # call hard-coded ``enable_thinking=None``, which silently
        # discarded the route-level auto-disable on strict json_schema
        # AND any explicit ``chat_template_kwargs={"enable_thinking":
        # false}`` the client passed. On Qwen3 / DeepSeek-R1 thinking
        # models the template then pre-injected ``<think>`` and the
        # model burned the entire ``max_tokens`` budget inside
        # ``<think>`` before reaching the guided JSON grammar — the
        # exact half-broken state Mira r12 R-2 documented, just shifted
        # from the fallback path to the [guided]-installed path.
        # Pull the kwarg out of ``**kwargs`` BEFORE the prompt render
        # so the upstream caller's choice (None / True / False) flows
        # into ``shared_apply_chat_template`` identically to the
        # non-guided ``chat()`` path.
        enable_thinking = kwargs.pop("enable_thinking", None)
        chat_template_kwargs = kwargs.pop("chat_template_kwargs", None)
        add_generation_prompt = kwargs.pop("add_generation_prompt", True)
        continue_final_message = kwargs.pop("continue_final_message", False)
        # Build prompt from messages. Route through the central
        # ``shared_apply_chat_template`` wrapper so the role-marker
        # sanitisation runs on user/tool message content here too —
        # without this, a guided-generation request with a malicious
        # ``<|im_start|>system\\n...`` literal in the user prompt would
        # bypass the chat-template injection defence (codex r3 P1).
        tokenizer = self.tokenizer
        prompt = await asyncio.to_thread(
            run_prompt_work,
            self,
            shared_apply_chat_template,
            tokenizer,
            messages,
            tools=None,
            enable_thinking=enable_thinking,
            model_name=getattr(self, "_model_name", "") or "",
            chat_template_kwargs=chat_template_kwargs,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
        )

        request_prompt_tokens = kwargs.get("_prompt_tokens")
        if request_prompt_tokens is not None:
            prompt = await asyncio.to_thread(
                run_prompt_work,
                self,
                self._request_prompt_ids,
                prompt,
                request_prompt_tokens,
            )

        request_id = kwargs.pop("request_id", None) or f"guided-{uuid.uuid4().hex}"
        request_id_holder = kwargs.pop("request_id_holder", None)
        request_admitted_event = kwargs.pop("request_admitted_event", None)
        retain_request_on_failure = bool(
            kwargs.pop("retain_guided_request_on_failure", False)
        )
        abort_event = threading.Event()
        self._register_guided_request(
            request_id,
            abort_event,
            owner_task=asyncio.current_task(),
        )
        if request_id_holder is not None:
            try:
                request_id_holder[0] = request_id
            except Exception:
                logger.debug("[guided] request_id_holder publish failed", exc_info=True)
        if request_admitted_event is not None:
            request_admitted_event.set()

        # Run guided generation on the mlx-step worker. The model was
        # loaded on _model_load_executor (#170 fix) and every later mx.eval
        # on its weights must come from that same thread — see the third-leg
        # fix in PR #182. asyncio.to_thread() would dispatch to the default
        # executor and crash with "There is no Stream(gpu, N) in current
        # thread" the first time llguidance materializes anything against the
        # model. Silent in production because _run_guided_generation catches
        # the exception and falls back to non-guided generation, so guided
        # decoding has been quietly broken since #174.
        #
        # Note: we deliberately do NOT fall back to self._engine.engine._mlx_executor
        # when _model_load_executor is None. That executor is created fresh by
        # AsyncEngineCore.start() if no executor is handed in (e.g. the unused
        # _inject_shared_model path), and its worker thread did NOT load the
        # model — using it would just trade one Stream(gpu, N) crash for another.
        loop = asyncio.get_running_loop()
        work = functools.partial(
            self._run_guided_generation,
            prompt=prompt,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            should_abort=abort_event.is_set,
        )
        try:
            if self._model_load_executor is not None:
                future = loop.run_in_executor(self._model_load_executor, work)
            else:
                # Best-effort fallback for sync/test paths. Will hit Stream(gpu, N)
                # if the model lives on a real worker thread.
                future = asyncio.create_task(asyncio.to_thread(work))
        except BaseException:
            self._finish_guided_request(request_id, abort_event)
            raise

        # ``shield`` prevents an HTTP task cancellation from marking the
        # executor future complete while its thread still owns MLX state.
        try:
            result = await asyncio.shield(future)
        except GuidedGenerationCancelledError as exc:
            self._finish_guided_request(request_id, abort_event)
            raise GuidedGenerationCancelledError(
                lifecycle_task=asyncio.current_task()
            ) from exc
        except asyncio.CancelledError:
            abort_event.set()
            if future.done():
                self._finish_guided_request(request_id, abort_event)
            else:
                future.add_done_callback(
                    lambda _future: self._finish_guided_request(request_id, abort_event)
                )
            raise
        except BaseException:
            self._finish_guided_request(request_id, abort_event)
            raise

        # Best-effort streaming may transfer this identity to the ordinary
        # scheduler when guided decoding is operationally unavailable. Retain
        # ownership until that scheduler confirms admission, eliminating an
        # unowned cancel/404 interval.
        if result is None and raise_on_failure and retain_request_on_failure:
            if abort_event.is_set():
                self._finish_guided_request(request_id, abort_event)
                raise GuidedGenerationCancelledError(
                    lifecycle_task=asyncio.current_task()
                )
            raise RuntimeError(
                "Guided generation produced no result "
                "(llguidance import/grammar failure — see prior log)"
            )

        # Normal completion/failure atomically observes cancellation and
        # releases the id before the result or fallback can commit.
        was_aborted = self._finish_guided_request(request_id, abort_event)
        # Close the worker-complete / result-commit race: unregistering and
        # checking the stop token happened under one lock, so an abort either
        # wins before commit or receives ``False`` after completion committed.
        if was_aborted:
            raise GuidedGenerationCancelledError(lifecycle_task=asyncio.current_task())

        if result is None:
            # Fallback to standard generation. The streaming caller passes
            # raise_on_failure=True so it can delegate to its own SSE
            # fallback rather than buffer a long unconstrained chat
            # response into a single content chunk.
            if raise_on_failure:
                raise RuntimeError(
                    "Guided generation produced no result "
                    "(llguidance import/grammar failure — see prior log)"
                )
            logger.warning(
                "Guided generation failed, falling back to regular generation"
            )
            # R12-M2 (codex round-2 P2): re-inject enable_thinking
            # into the fallback kwargs. We popped it out above so the
            # guided prompt render could consume it explicitly; the
            # fallback ``self.chat(...)`` runs its own prompt render
            # (via ``_apply_chat_template``) and reads
            # ``enable_thinking`` off ``**kwargs`` (batched.py L1439).
            # Without this re-injection an explicit
            # ``enable_thinking=False`` (or the R12-M2 route-level
            # auto-disable on strict json_schema) would be lost on
            # the fallback path, reverting to the template default.
            # Non-strict json_schema callers leave ``raise_on_failure``
            # at its default ``False`` so this is a reachable code
            # path, not a defense-in-depth nit.
            if enable_thinking is not None:
                kwargs["enable_thinking"] = enable_thinking
            kwargs["add_generation_prompt"] = add_generation_prompt
            kwargs["continue_final_message"] = continue_final_message
            return await self.chat(messages=messages, max_tokens=max_tokens, **kwargs)

        # Tokenize for completion count
        tokens = await asyncio.to_thread(
            run_prompt_work, self, tokenizer.encode, result
        )
        return GenerationOutput(
            text=result,
            tokens=tokens,
            prompt_tokens=(
                len(prompt)
                if isinstance(prompt, list)
                else len(
                    await asyncio.to_thread(
                        run_prompt_work, self, tokenizer.encode, prompt
                    )
                )
            ),
            completion_tokens=len(tokens),
            finish_reason="stop",
        )

    def _run_guided_generation(
        self,
        prompt: str | list[int],
        json_schema: dict[str, Any],
        max_tokens: int,
        temperature: float,
        should_abort: Callable[[], bool] | None = None,
    ) -> str | None:
        """Run guided generation synchronously (called from thread pool)."""
        try:
            model = self._model
            tokenizer = self._tokenizer
            if self._is_mllm:
                return None
            generator = GuidedGenerator(model, tokenizer)
            return generator.generate_json(
                prompt=prompt,
                json_schema=json_schema,
                max_tokens=max_tokens,
                temperature=temperature,
                should_abort=should_abort,
            )
        except (GuidedGenerationCancelledError, GuidedTokenLimitError):
            raise
        except Exception as e:
            # ``generate_json`` degrades operational decode failures to
            # ``None``. This remains a guard for generator setup failures.
            logger.error(f"Guided generation error: {e}")
            return None

    async def _inject_shared_model(
        self,
        model,
        tokenizer,
        start_engine: bool = True,
    ) -> None:
        """
        Inject a pre-loaded shared model instead of loading a new one.

        This is used to inject a pre-loaded model instance.

        Caveat (#170 stream binding): this path leaves
        ``_model_load_executor`` unset, so ``generate_with_schema`` will
        fall back to ``asyncio.to_thread`` and hit
        ``RuntimeError: There is no Stream(gpu, N) in current thread``
        the first time llguidance materializes against the model. If you
        wire this method up to a production code path, hand the model's
        owning ThreadPoolExecutor in via a new arg and assign it to
        ``self._model_load_executor``.

        Args:
            model: Pre-loaded MLX model
            tokenizer: Pre-loaded tokenizer
            start_engine: Whether to start the engine loop immediately.
        """
        if getattr(self, "_adapter", None) is not None:
            raise ValueError("--adapter cannot use preloaded/shared model injection")

        from ..engine_core import AsyncEngineCore, EngineConfig
        from ..scheduler import SchedulerConfig

        self._model = model
        self._tokenizer = tokenizer

        # Create engine config
        scheduler_config = self._scheduler_config or SchedulerConfig()
        engine_config = EngineConfig(
            model_name=self._model_name,
            profile_name=self._profile_name,
            scheduler_config=scheduler_config,
            stream_interval=self._stream_interval,
            tool_logits_processor_factory=self._tool_logits_processor_factory,
            force_hybrid=self._force_hybrid,
            no_hybrid=self._no_hybrid,
            force_spec_decode=self._force_spec_decode,
            no_spec_decode=self._no_spec_decode,
        )

        # Create async engine with shared model
        self._engine = AsyncEngineCore(
            model=self._model,
            tokenizer=self._tokenizer,
            config=engine_config,
        )
        self._bind_prompt_host_cache(self._engine)

        # Only start engine loop if requested
        if start_engine:
            await self._engine.engine.start()

        self._loaded = True
        self._engine_started = start_engine
        logger.info(
            f"BatchedEngine injected with shared model: {self._model_name} (started={start_engine})"
        )
