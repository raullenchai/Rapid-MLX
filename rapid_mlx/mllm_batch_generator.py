# SPDX-License-Identifier: Apache-2.0
"""
MLLM Batch Generator for multimodal continuous batching.

This module implements continuous batching for Multimodal Language Models (MLLMs)
like Qwen3-VL, following the same architecture as LLM continuous batching but
adapted for vision models.

Key insight: VLM models have a `model.language_model` which is a standard LLM.
After the initial forward pass with vision encoding, text generation uses only
the language model - which CAN be batched using the same BatchKVCache pattern.

Architecture:
1. Vision inputs are processed per-request (not batched)
2. Initial VLM forward pass extracts cross-attention states / encoder outputs
3. Language model generation is batched using BatchKVCache (like LLM batching)
"""

import ast
import contextlib
import copy
import importlib
import inspect
import json
import logging
import os
import shutil
import sys
import textwrap
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
from packaging.version import InvalidVersion, Version

# MUST install the MLX hardware-compat shim BEFORE any `from mlx_lm.*` import.
# `mlx_lm/__init__.py` re-exports from `mlx_lm.generate`, which captures
# `mx.new_thread_local_stream(mx.default_device())` at module-import time; on
# M5 single-stream GPUs that stream is unusable (#404). The shim is
# idempotent and a no-op on hardware where the original API works.
from . import _mlx_compat as _mlx_compat

_mlx_compat.install()

from mlx_lm.sample_utils import make_logits_processors, make_sampler  # noqa: E402

from ._seeded_sampler import make_seeded_sampler  # noqa: E402
from .hybrid_state_checkpoints import (  # noqa: E402
    achievable_position,
    attach_checkpoints,
    checkpoint_bytes,
    collect_checkpoints,
    is_recurrent_layer,
    record_checkpoints,
    restore_recurrent_layer,
)
from .lattice.scheduling import skip_prefix_boundary
from .memory_cache import _cache_has_non_trimmable
from .mllm_cache_compat import first_incompatible_mllm_cache_type  # noqa: E402
from .mllm_prefill import (  # noqa: E402
    MLLM_PREFILL_CHUNK_TOKENS,
    effective_mllm_prefill_chunk,
)
from .multimodal_processor import MultimodalProcessor  # noqa: E402
from .prompt_tokenization import encode_prompt  # noqa: E402
from .request import ClientRequestError  # noqa: E402
from .vision_embedding_cache import (  # noqa: E402
    VisionEmbeddingCache,
    compute_images_hash,
)

logger = logging.getLogger(__name__)


def _dynamic_vision_size_values(processor: Any) -> dict[str, int] | None:
    image_processor = getattr(processor, "image_processor", None)
    size = getattr(image_processor, "size", None)
    if size is None:
        return None
    try:
        values = dict(size)
    except (TypeError, ValueError):
        return None
    if "shortest_edge" not in values or "longest_edge" not in values:
        return None
    return values


def _supports_dynamic_vision_bounds(processor: Any) -> bool:
    if getattr(processor, "native_media_backend", None) == "lfm3_vl":
        return True
    image_processor = getattr(processor, "image_processor", None)
    native_min = getattr(image_processor, "min_pixels", None)
    native_max = getattr(image_processor, "max_pixels", None)
    return (
        isinstance(native_min, int)
        and isinstance(native_max, int)
        and native_min > 0
        and native_max > 0
    ) or _dynamic_vision_size_values(processor) is not None


@contextmanager
def _temporary_vision_pixel_bounds(processor: Any, min_pixels: int, max_pixels: int):
    """Apply native dynamic-resolution bounds for one serialized preprocess.

    ``mlx_vlm.prepare_inputs`` filters arbitrary kwargs against the processor's
    explicit signature, so Qwen's ``max_pixels``/``size`` kwargs do not reach
    its image processor. Replace its size descriptor while its own
    ``smart_resize`` runs, then restore the exact object even on failure.
    MLLM preprocessing is serialized on the scheduler worker.
    """
    image_processor = getattr(processor, "image_processor", None)
    native_min = getattr(image_processor, "min_pixels", None)
    native_max = getattr(image_processor, "max_pixels", None)
    if (
        isinstance(native_min, int)
        and isinstance(native_max, int)
        and native_min > 0
        and native_max > 0
    ):
        effective_min = min_pixels or native_min
        effective_max = max_pixels or native_max
        if max_pixels and not min_pixels:
            effective_min = min(effective_min, effective_max)
        if min_pixels and not max_pixels:
            effective_max = max(effective_max, effective_min)
        image_processor.min_pixels = effective_min
        image_processor.max_pixels = effective_max
        try:
            yield True
        finally:
            image_processor.min_pixels = native_min
            image_processor.max_pixels = native_max
        return

    original = getattr(image_processor, "size", None)
    if not (min_pixels or max_pixels) or original is None:
        yield False
        return

    values = _dynamic_vision_size_values(processor)
    if values is None:
        yield False
        return

    effective_min = min_pixels or values["shortest_edge"]
    effective_max = max_pixels or values["longest_edge"]
    if max_pixels and not min_pixels:
        effective_min = min(effective_min, effective_max)
    if min_pixels and not max_pixels:
        effective_max = max(effective_max, effective_min)
    values["shortest_edge"] = effective_min
    values["longest_edge"] = effective_max

    replacement = values if isinstance(original, dict) else type(original)(**values)
    image_processor.size = replacement
    try:
        yield True
    finally:
        image_processor.size = original


def _vision_patch_unit(config: Any, processor: Any) -> int:
    vision_config = getattr(config, "vision_config", None)
    for source in (vision_config, config, getattr(processor, "image_processor", None)):
        patch_size = getattr(source, "patch_size", None)
        if isinstance(patch_size, int) and patch_size > 0:
            merge_size = getattr(source, "spatial_merge_size", None)
            if not (isinstance(merge_size, int) and merge_size > 0):
                merge_size = getattr(source, "merge_size", None)
            if not (isinstance(merge_size, int) and merge_size > 0):
                merge_size = 1
            return patch_size * merge_size
    return 0


def _vision_pixel_ceiling(
    config: Any, processor: Any, token_budget: int, image_count: int
) -> int:
    patch_unit = _vision_patch_unit(config, processor)
    if patch_unit <= 0 or token_budget <= 0:
        return 0
    budget_per_image = max(1, token_budget // max(image_count, 1))
    return max(patch_unit**2, budget_per_image * patch_unit**2)


def _effective_vision_pixel_cap(
    config, processor, token_budget, image_count, min_pixels, max_pixels
):
    """Resolve the shared image-size ceiling for preprocessing and counting."""
    automatic = (
        _vision_pixel_ceiling(config, processor, token_budget, image_count)
        if image_count
        else 0
    )
    pixel_cap = (
        min(max_pixels, automatic)
        if max_pixels and automatic
        else max_pixels or automatic
    )
    if pixel_cap and min_pixels and min_pixels > pixel_cap:
        raise ClientRequestError(
            "Failed to process image: --vision-min-pixels exceeds the vision token budget"
        )
    return pixel_cap


def _reduced_vision_pixel_cap(pixel_cap, token_budget, token_count, patch_unit):
    """Return a second-pass ceiling when the processed prompt exceeds budget."""
    if not pixel_cap or not isinstance(token_count, int) or token_count <= token_budget:
        return None
    reduced = int(pixel_cap * token_budget / token_count)
    return reduced if reduced >= patch_unit**2 else None


def _expand_sized_image_prompt(processor, model_config, prompt, images, settings):
    """Count a sizing-capable processor's expansion without vision encoding."""
    from PIL import Image

    from .models.mllm import _temp_manager, process_image_input

    paths = []
    try:
        sizes = []
        for image in images:
            path = process_image_input(image)
            paths.append(path)
            with Image.open(path) as decoded:
                sizes.append(decoded.size)
        budget = settings.vision_prefill_token_budget
        pixel_cap = _effective_vision_pixel_cap(
            model_config,
            processor,
            budget,
            len(images),
            settings.vision_min_pixels,
            settings.vision_max_pixels,
        )
        patch_unit = _vision_patch_unit(model_config, processor)
        for _ in range(2):
            expanded = processor.expand_image_prompt(
                prompt,
                sizes,
                min_pixels=settings.vision_min_pixels or 65_536,
                max_pixels=pixel_cap or None,
            )
            reduced = _reduced_vision_pixel_cap(
                pixel_cap, budget, len(expanded), patch_unit
            )
            if reduced is None:
                break
            pixel_cap = reduced
        return expanded
    finally:
        for path in paths:
            _temp_manager.cleanup(path)


_MLLM_PREFILL_CHUNK_TOKENS = MLLM_PREFILL_CHUNK_TOKENS

# How many exact hybrid snapshots mlx-vlm's APC keeps in memory for the MLLM
# lane when ``APC_EXACT_CACHE_ENTRIES`` is unset. mlx-vlm's own default is 2,
# which a desktop conversation blows through in one turn (boundary snapshot +
# a title/summary side request); the text lane keeps 8 hybrid entries for the
# same reason (``cli._resolve_hybrid_cache_entries``). Entries are also bound
# by the shared prefix-cache byte budget (``MemoryCacheConfig``).
_MLLM_EXACT_CACHE_ENTRIES_DEFAULT = 8


def _model_supports_vision_feature_cache(model: nn.Module) -> bool:
    """Whether ``model.get_input_embeddings`` implements the mlx-vlm
    vision-feature caching contract (``vision_cache`` + ``_image_key`` kwargs).

    mlx-vlm's own server passes ``vision_cache``/``_image_key`` into
    ``get_input_embeddings`` so a repeated image reuses the projected image
    features (``vision_tower`` + ``embed_vision`` output) instead of re-running
    the vision encoder — worth ~0.3-0.4s of TTFT per repeated image (#1854).
    Only some model families read those kwargs (gemma-4 does); the rest take
    ``**kwargs`` and silently ignore them. Detect support structurally so the
    batch generator only forwards the cache to models that actually honour it
    (models that don't keep the unchanged full-forward path — no behaviour
    change, no wasted key hashing). Future mlx-vlm versions that wire more
    families into the contract are picked up automatically.

    Three conditions, all required:
      1. Both ``__call__`` (where ``_run_vision_encoding`` actually passes the
         kwargs) AND ``get_input_embeddings`` (where ``__call__`` forwards them)
         accept ``**kwargs`` — so injecting the two extra kwargs can NEVER
         raise ``TypeError`` on either hop, even on a false-positive match.
      2. ``get_input_embeddings``'s body references BOTH contract kwargs as
         *quoted* keys (``"vision_cache"`` AND ``"_image_key"``) — the form
         ``kwargs.get("vision_cache")`` / ``_scatter(..., "_image_key")`` uses.
         Matching the quoted form (not the bare word) keeps a prose mention in
         a docstring or comment from being mistaken for real consumption.
    """
    embed = getattr(type(model), "get_input_embeddings", None)
    call = getattr(type(model), "__call__", None)
    if embed is None or call is None:
        return False
    if not (_accepts_var_kwargs(embed) and _accepts_var_kwargs(call)):
        return False
    try:
        src = inspect.getsource(embed)
    except (OSError, TypeError):
        return False
    return '"vision_cache"' in src and '"_image_key"' in src


def _accepts_var_kwargs(fn) -> bool:
    """Whether ``fn``'s signature has a ``**kwargs`` parameter."""
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


# mlx-vlm a8715d52 (#2157), first released in 0.7.1, forwards this option
# through Model and LanguageModel to the trunk. 0.7.0 only slices at the LM head.
_GEMMA4_LAST_POSITION_MIN_VERSION = Version("0.7.1")


def _model_supports_gemma4_last_position(model: nn.Module) -> bool:
    """Qualify the existing ordinary-prefill contract once per model load.

    Older wrappers accept arbitrary kwargs but silently discard this option.
    Require the known wrapper, a distribution with qualified forwarding, both
    wrapper signatures, and an explicit trunk parameter. Unknown versions or
    incompatible structure keep the full forward. No upper bound is needed for
    this optional keyword contract; dependency upgrades remain separately pinned
    and validated by the project.
    """
    if (type(model).__module__, type(model).__name__) != (
        "mlx_vlm.models.gemma4.gemma4",
        "Model",
    ):
        return False
    try:
        if Version(distribution_version("mlx-vlm")) < _GEMMA4_LAST_POSITION_MIN_VERSION:
            return False
    except (PackageNotFoundError, InvalidVersion, TypeError):
        return False
    language_model = getattr(model, "language_model", None)
    trunk = getattr(language_model, "model", None)
    calls = (
        getattr(type(model), "__call__", None),
        getattr(type(language_model), "__call__", None),
    )
    if not all(_accepts_var_kwargs(call) for call in calls):
        return False
    try:
        parameter = inspect.signature(type(trunk).__call__).parameters.get(
            "logits_to_keep"
        )
        return parameter is not None and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    except (AttributeError, OSError, TypeError, ValueError):
        return False


# Unknown metadata can introduce full-position or hidden-state consumers.
_GEMMA4_LAST_POSITION_METADATA = frozenset(
    {"image_position_ids", "mm_token_type_ids", "token_type_ids"}
)


def _attention_mask_is_droppable(mask) -> bool:
    """Whether ``mask`` carries no information and can be dropped on the
    chunked text-only prefill path.

    The chunked path forwards each slice with *no* ``attention_mask`` and
    relies on the model's own causal mask, so it only matches the single
    forward when the request mask is either absent or all-valid (every
    position attended — no padding). A partial mask (e.g. left-padding, or a
    reused cache entry with a shorter valid span) WOULD change attention
    semantics if silently dropped, so such a request must keep the single
    forward that passes the mask through intact. This enforces — rather than
    merely assumes — the "single request per call, never padded" invariant of
    the current ``_process_prompts`` caller.
    """
    if mask is None:
        return True
    return bool(mx.all(mask != 0))


def _is_text_only_request(request: "MLLMBatchRequest") -> bool:
    """Whether ``request`` carries no vision payload at all.

    A text-only request has ``pixel_values is None`` and
    ``image_grid_thw is None`` after ``_preprocess_request`` (there are no
    images/videos, so no vision tokens are produced). Such a request does
    *not* consume per-forward vision-token memory and is safely prefilled
    on the chunked text-only path (``_run_vision_encoding``), so it is
    exempt from the per-batch cap that exists purely to bound vision-merge
    memory (#682 / #1848).
    """
    return request.pixel_values is None and request.image_grid_thw is None


def _is_control_stop_token(
    token: int, stop_tokens: set[int], request: "MLLMBatchRequest"
) -> bool:
    """Return whether model EOS should terminate this request."""

    return token in stop_tokens and not request.ignore_eos


def _effective_top_k(top_k: int, vocab_size: int | None) -> int:
    """Normalize a top-k value that covers the complete vocabulary.

    ``mlx_lm.sample_utils.apply_top_k`` rejects ``top_k >= vocab_size``,
    while the API contract treats that range as "keep every token". A
    disabled top-k value is therefore the equivalent, non-raising form.
    """

    if vocab_size is not None and top_k >= vocab_size:
        return 0
    return top_k


def _request_sampler(
    request: "MLLMBatchRequest", vocab_size: int | None = None
) -> Callable:
    """Return the request-owned sampler, preserving all sampling controls."""

    key = (
        request.temperature,
        request.top_p,
        request.min_p,
        request.top_k,
        request.seed,
        vocab_size,
    )
    cached = request._cached_sampler
    if cached is not None and cached[0] == key:
        return cached[1]
    effective_top_k = _effective_top_k(request.top_k, vocab_size)
    if request.seed is None:
        kwargs: dict[str, Any] = {
            "temp": request.temperature,
            "top_p": request.top_p,
        }
        if request.min_p:
            kwargs["min_p"] = request.min_p
        if effective_top_k:
            kwargs["top_k"] = effective_top_k
        sampler = make_sampler(**kwargs)
    else:
        sampler = make_seeded_sampler(
            seed=request.seed,
            temperature=request.temperature,
            top_p=request.top_p,
            min_p=request.min_p,
            top_k=effective_top_k,
        )
    request._cached_sampler = (key, sampler)
    return sampler


def _prefill_cap_violation(requests, prefill_step_size: int, vision_token_count=None):
    """Return the "exceeds the per-batch cap" error message when a batch of
    requests violates the per-batch prefill cap, else ``None``.

    The cap (issue #682) exists to bound merge-time memory for *vision*
    prompts: each image request can embed thousands of vision-patch tokens
    into the prompt, so a batch of them can blow past a single forward.
    Text-only requests (``_is_text_only_request``) are prefilled in chunks
    and do not contribute vision tokens, so only vision-bearing requests
    count toward the cap, and their aggregate token count is compared
    against ``prefill_step_size × num_vision`` (#1848). Chunkable media
    requests contribute only their vision placeholder count; other media
    requests contribute their total prompt length. A batch with no
    vision requests can never violate the cap.

    The returned string MUST keep the ``exceeds the per-batch cap`` phrase:
    ``MLLMScheduler._step_no_queue`` matches on it to classify the error as
    client-actionable (#682) and ``routes/chat.py`` maps it to HTTP 400 with
    the actionable message. If the phrase ever drifts, the soft-truncation
    regression comes back (route returns HTTP 200 with empty content +
    ``finish_reason="length"``).
    """
    vision_requests = [r for r in requests if not _is_text_only_request(r)]
    if not vision_requests:
        # All requests are text-only: the chunked text-only prefill path
        # bounds per-forward memory, so there is no vision-merge budget to
        # exceed (#1848).
        return None
    num_vision = len(vision_requests)
    vision_tokens = sum(
        (
            vision_token_count(r.input_ids)
            if getattr(r, "chunked_media_prefill", False)
            and vision_token_count is not None
            and r.input_ids is not None
            else r.input_ids.size
            if r.input_ids is not None
            else 1
        )
        for r in vision_requests
    )
    max_batch_tokens = prefill_step_size * num_vision
    if vision_tokens > max_batch_tokens:
        return (
            f"Vision-request prompt tokens ({vision_tokens}) exceeds the "
            f"per-batch cap ({max_batch_tokens} = vision token budget "
            f"{prefill_step_size} × {num_vision} vision request(s)). "
            "For image inputs, downscale the image or send fewer images; for text, "
            "shorten the prompt. The per-request vision budget is set by "
            "--vision-prefill-token-budget."
        )
    return None


@dataclass
class MLLMBatchRequest:
    """
    Request data for MLLM batch processing.

    Contains all information needed to process a multimodal request
    within the batch generator.
    """

    cache_persist: bool = field(default=True, kw_only=True)
    uid: int  # Unique identifier within the batch generator
    request_id: str  # External request ID
    prompt: str | list[int]  # Text prompt or an exact pre-tokenized workload
    images: list[str] | None = None  # Image paths/URLs/base64
    videos: list[str] | None = None  # Video inputs
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    # OpenAI-spec penalties (#512) — wired into mlx-lm's
    # ``make_logits_processors`` inside ``_step``. ``repetition_penalty`` is
    # a rapid-mlx extension (mlx-lm-native semantics); ``presence_penalty``
    # and ``frequency_penalty`` follow the OpenAI spec. Defaults match the
    # neutral values that ``make_logits_processors`` treats as "disabled"
    # so the homogeneous-default fast path stays a no-op.
    repetition_penalty: float = 1.0
    # ``None`` = mlx-lm's 20-token window; 0 = every generated token.
    repetition_context_size: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    # Per-request decode processors (structured output, reasoning budget,
    # token suppression).  These use the same ``(token_ids, logits)``
    # contract as the text scheduler and are owned by this request.
    logits_processors: list[Callable] = field(default_factory=list)
    logits_processor_tokens: list[int] = field(default_factory=list)
    # Standardized hardware benchmarks must execute exactly max_tokens decode
    # steps.  This is request-local so ordinary chat requests still stop on EOS.
    ignore_eos: bool = False
    video_fps: float | None = None  # Caller-specified video FPS
    video_max_frames: int | None = None  # Caller-specified max video frames

    # Processed inputs (set after vision preprocessing)
    input_ids: mx.array | None = None
    pixel_values: mx.array | None = None
    attention_mask: mx.array | None = None
    image_grid_thw: mx.array | None = None
    extra_kwargs: dict[str, Any] = field(default_factory=dict)

    chunked_media_prefill: bool = False

    # Generation state
    num_tokens: int = 0  # Tokens generated so far
    output_tokens: list[int] = field(default_factory=list)
    # Prompt-token count snapshotted from ``input_ids.size`` at the end of
    # ``_process_prompts`` (before ``input_ids`` is released to free
    # buffers). Stamped onto every ``MLLMBatchResponse.prompt_tokens`` so
    # the scheduler can populate ``MLLMRequest.num_prompt_tokens`` without
    # re-tokenising the prompt or guessing at the vision-token expansion.
    # 0 means "not yet processed" — the field is set in ``_process_prompts``
    # once preprocessing has run.
    num_prompt_tokens: int = 0
    # Full logical usage remains in ``num_prompt_tokens``; this is only the
    # leading span restored from a trim-free mlx-vlm APC snapshot.
    cached_tokens: int = 0
    # Token sequence before a warm hit slices ``input_ids`` to its suffix.
    full_prompt_token_ids: list[int] = field(default_factory=list)
    # Stable conversation boundary computed by BatchedEngine from the same
    # message-aware template probe used by the text scheduler. Exact hybrid
    # snapshots are captured here, before the transient generation suffix.
    prefix_boundary: int = 0
    # Per-layer recurrent-state checkpoint holders (aligned with the prompt
    # cache) recorded during this request's chunked text prefill, or seeded
    # from the exact snapshot it resumed from. Attached to the boundary
    # snapshot so a later prompt that diverges inside the stored prefix can
    # resume at the newest checkpoint below the divergence.
    hybrid_checkpoints: list[Any] | None = None
    # Absolute prompt position where this request stops sharing tokens with
    # the closest stored snapshot, when the lookup could not resume that far.
    # The chunked text prefill stores a snapshot there so the next prompt
    # with the same shared prefix resumes from it. 0 means no such position.
    shared_prefix_store_at: int = 0

    # Vision state (populated after initial VLM forward pass)
    vision_encoded: bool = False
    cross_attention_states: Any | None = None  # For models that use cross-attention
    encoder_outputs: Any | None = None  # For encoder-decoder models

    # Content hash of this request's images, keyed into the vision-feature
    # cache so a repeated image reuses its projected features and skips the
    # vision encoder on the next request (#1854). None when the request has
    # no images or the model does not support feature caching. Appended last so
    # inserting it never shifts the meaning of any positional constructor arg.
    vision_feature_key: str | None = None
    # Effective vision pixel cap this request was preprocessed under (the
    # configured ceiling folded with the per-request auto ceiling and the
    # budget-driven retry reductions). 0 when no cap bound the request.
    # Part of the media identity digest: identical image bytes resized
    # under different caps produce different pixel tensors, so their KV
    # state must never share an entry. Stamped in ``_process_prompts``.
    media_pixel_cap: int = 0
    # Request-owned sampler state. The key also includes vocabulary width,
    # because an otherwise identical top-k setting may normalize differently
    # across models.
    _cached_sampler: (
        tuple[tuple[float, float, float, int, int | None, int | None], Callable] | None
    ) = field(default=None, init=False, repr=False, compare=False)
    _cached_penalty_processors: tuple[Any, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )


@dataclass
class MLLMBatchResponse:
    """
    Response from a batch generation step.

    Contains the generated token and metadata for a single request.
    """

    uid: int  # Batch generator UID
    request_id: str  # External request ID
    token: int  # Generated token
    logprobs: mx.array  # Log probabilities
    finish_reason: str | None = None  # "stop", "length", or None
    # True only when the batch generator confirms ``token`` is an EOS/control
    # stop id from its stop-token set. User stop strings are matched later by
    # the scheduler on decoded text and must not set this flag.
    token_is_stop_token: bool = False
    prompt_cache: list[Any] | None = None  # Extracted cache for finished requests
    # Prompt-token count for the request that produced this token. Stamped
    # by ``_next()`` from ``req.input_ids.size`` so the scheduler can wire
    # it through to ``RequestOutput.prompt_tokens`` → ``GenerationOutput``
    # → OpenAI ``usage.prompt_tokens``. Pre-fix, the MLLM path always
    # reported ``prompt_tokens=0`` because ``MLLMRequest.num_prompt_tokens``
    # had no producer (text path uses ``len(tokenizer.encode(prompt))`` —
    # MLLM can't, because vision-token expansion happens inside the
    # processor). Same shape as the text path's ``RequestOutput.
    # prompt_tokens`` so downstream ``_build_usage`` / ``get_usage`` work
    # unmodified for both paths.  0 means "not stamped" — only fresh
    # ``_next()`` responses set it; the scheduler then memoises onto
    # ``MLLMRequest.num_prompt_tokens`` so subsequent streaming responses
    # inherit the count without us having to thread it through every
    # decode step.
    prompt_tokens: int = 0
    cached_tokens: int = 0


def _singleton_regular_cache_leaves(
    caches: list[Any], allow_arrays_cache: bool
) -> bool:
    """Return True when every leaf qualifies for the singleton no-rebatch path.

    Eligibility is deliberately narrower than the merge-compatibility check:
    only the exact regular ``KVCache`` / ``ArraysCache`` classes the serialized
    lane actually produces qualify. Compound wrappers (``CacheList``),
    ``RotatingKVCache``, ``PoolingCache``, quantized caches, subclasses, and
    any future shape fall through to the existing ``merge`` path. Matching is
    exact-type on purpose — ``isinstance`` would admit subclasses whose
    ``merge``/``extract`` lifecycle we have never validated.

    Scope note: the mlx-lm leaf types only qualify when
    ``allow_arrays_cache`` is on, i.e. the lever targets the serialized
    hybrid (ArraysCache) lane. A structural B=1 batch on the dense lane
    still pays the merge — that exclusion is deliberate until the dense
    merge/extract lifecycle around plain mlx-lm leaves is qualified.
    """
    # This optimization is qualified only for the serialized hybrid lane.
    # Dense/continuous lanes may be momentarily B=1 and then admit another
    # request, which would require promoting this layout mid-generation.
    if not allow_arrays_cache or not caches:
        return False
    # Vendored cache classes are the lane's own vocabulary; upstream
    # mlx-vlm model classes still *create* caches with their own identical
    # class objects (type unification lands with step 3's model vendoring),
    # so both must stay recognized here.
    # VENDOR-DEVIATION(dual-namespace): upstream recognition is transitional;
    # one mechanical revert restores byte-verbatim once step 3 unifies types.
    from .models.mlx_vlm_vendored.cache import ArraysCache, KVCache

    qualified: tuple[type, ...] = (KVCache, ArraysCache)
    # A leaf from this namespace implies its module is already loaded. Do not
    # import the optional runtime just to recognize native cache objects.
    vlm_cache = sys.modules.get("mlx_vlm.models.cache")
    if vlm_cache is not None:
        qualified += (vlm_cache.ArraysCache, vlm_cache.KVCache)
    # Preserve the lane's existing degraded-import contract: tests and partial
    # installs can still operate on upstream/vendored leaves when the separate
    # mlx-lm cache module is unavailable. When present, BOTH regular leaf types
    # join the exact-type tuple (KVCache must not be omitted).
    try:
        from mlx_lm.models.cache import ArraysCache as LMArraysCache
        from mlx_lm.models.cache import KVCache as LMKVCache

        qualified += (LMArraysCache, LMKVCache)
    except ImportError:
        pass
    return all(type(leaf) in qualified for leaf in caches)


def _extract_detached_singleton_leaf(leaf: Any, idx: int) -> Any:
    """Materialize a detached copy of a singleton-regular cache leaf.

    Upstream ``extract`` implementations return lazy slices for some leaf
    types (``ArraysCache.extract`` slices state arrays without
    ``contiguous``/``eval``), which would alias the live batch state until a
    later evaluation mutates or frees it. Terminal extraction must yield
    arrays that stay valid no matter what happens to the live batch
    afterwards, so build a fresh leaf from explicit allocated copies
    and evaluate them on the caller's (worker) stream before returning.
    """
    from .models.mlx_vlm_vendored.cache import ArraysCache, KVCache

    arrays_types: tuple[type, ...] = (ArraysCache,)
    kv_types: tuple[type, ...] = (KVCache,)
    # Upstream mlx-vlm model classes create caches with their own identical
    # class objects; recognize those too until step 3 unifies the types.
    # VENDOR-DEVIATION(dual-namespace): upstream recognition is transitional;
    # one mechanical revert restores byte-verbatim once step 3 unifies types.
    vlm_cache = sys.modules.get("mlx_vlm.models.cache")
    if vlm_cache is not None:
        arrays_types += (vlm_cache.ArraysCache,)
        kv_types += (vlm_cache.KVCache,)
    try:
        from mlx_lm.models.cache import ArraysCache as LMArraysCache
        from mlx_lm.models.cache import KVCache as LMKVCache

        arrays_types += (LMArraysCache,)
        kv_types += (LMKVCache,)
    except ImportError:
        pass

    def allocated_copy(value: mx.array) -> mx.array:
        # ``mx.contiguous`` may return its input when the slice already has a
        # contiguous layout. Adding a fresh zero buffer is the MLX-native copy
        # idiom used by the engine's other state snapshots and guarantees that
        # terminal cache ownership is independent of the live batch.
        return value + mx.zeros_like(value)

    if type(leaf) in arrays_types:
        detached = type(leaf)(len(leaf.cache))
        detached.cache = [
            None if state is None else allocated_copy(state[idx : idx + 1])
            for state in leaf.cache
        ]
        for attr in ("left_padding", "lengths"):
            value = getattr(leaf, attr, None)
            if value is not None:
                setattr(detached, attr, allocated_copy(value[idx : idx + 1]))
        offset = getattr(leaf, "offset", None)
        if offset is not None:
            if hasattr(offset, "shape"):
                detached.offset = allocated_copy(offset[idx : idx + 1])
            else:
                detached.offset = offset
        materialized = [state for state in detached.cache if state is not None]
        for attr in ("left_padding", "lengths"):
            value = getattr(detached, attr, None)
            if value is not None:
                materialized.append(value)
        detached_offset = getattr(detached, "offset", None)
        if hasattr(detached_offset, "shape"):
            materialized.append(detached_offset)
        if materialized:
            mx.eval(*materialized)
        return detached

    if type(leaf) not in kv_types:
        raise TypeError(
            f"unsupported singleton-regular cache leaf: {type(leaf).__name__}"
        )
    detached = type(leaf)()
    if getattr(leaf, "keys", None) is not None:
        # Trim to ``offset`` exactly like ``KVCache.extract`` and the LLM-lane
        # singleton copy do: upstream KVCache slab-allocates in fixed steps, so
        # an untrimmed row copy would carry up to one slab of zero padding and
        # inflate byte accounting for anything that consumes the extract.
        offset = int(getattr(leaf, "offset", 0) or 0)
        detached.keys = allocated_copy(leaf.keys[idx : idx + 1, :, :offset, :])
        detached.values = allocated_copy(leaf.values[idx : idx + 1, :, :offset, :])
        detached.offset = leaf.offset
        mx.eval(detached.keys, detached.values)
    return detached


def _extract_batched_leaf(leaf: Any, idx: int) -> Any:
    """Extract row ``idx`` of a batched cache leaf for the exact prefix cache.

    A ``BatchKVCache`` leaf that no forward ever wrote stays ``keys is None``
    (``merge`` of all-empty per-request caches builds it that way), and
    upstream ``BatchKVCache.extract`` slices ``self.keys`` unguarded — unlike
    the singleton ``KVCache.extract``, which returns an empty cache. GLM-5.3
    Flash owns such a leaf on every attention layer: its ``projected_cache``
    slot is only populated by the long-prompt prefill path, so a short prompt
    finishing a sequence would abort the whole batch at cache store time.
    Recurse through ``CacheList`` so that slot is found wherever it sits.
    """
    if not hasattr(leaf, "extract"):
        return None
    list_types, batch_kv_types = _batched_leaf_types()
    if type(leaf) in list_types:
        return type(leaf)(*(_extract_batched_leaf(c, idx) for c in leaf.caches))
    # Exact-type match only: ``BatchPoolingCache`` / ``ArraysCache`` also carry
    # ``left_padding`` without ``keys`` and must keep their own ``extract``.
    if type(leaf) in batch_kv_types and leaf.keys is None:
        # Same empty-row contract ``KVCache.extract`` returns for an unwritten
        # singleton leaf, from the leaf's own namespace.
        return sys.modules[type(leaf).__module__].KVCache()
    return leaf.extract(idx)


def _batched_leaf_types() -> tuple[tuple[type, ...], tuple[type, ...]]:
    """``(CacheList types, BatchKVCache types)`` across both cache namespaces.

    Upstream mlx-vlm model classes still create caches with their own class
    objects; the vendored module owns identical ones, and mlx-lm text
    backbones bring a third set. All are recognized, mirroring the
    namespace contract of the singleton leaf extractor.
    """
    from .models.mlx_vlm_vendored.cache import BatchKVCache, CacheList

    list_types: tuple[type, ...] = (CacheList,)
    batch_kv_types: tuple[type, ...] = (BatchKVCache,)
    for module_name in ("mlx_vlm.models.cache", "mlx_lm.models.cache"):
        if module_name.startswith("mlx_vlm."):
            module = sys.modules.get(module_name)
        else:
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                continue
        if module is None:
            continue
        list_types += (module.CacheList,)
        batch_kv_types += (module.BatchKVCache,)
    return list_types, batch_kv_types


# A media boundary below this many processor-expanded tokens is never
# stored: a snapshot that small costs an LRU slot to save a prefill that
# is cheaper to redo. Mirrors the role of mlx-vlm's ``APC_EXACT_MIN_TOKENS``
# (default 16) on the text APC.
_MEDIA_BOUNDARY_MIN_TOKENS = 16

# A prompt must share at least this many tokens with a stored snapshot, beyond
# what the lookup already restored, before the prefill stores a snapshot at
# the end of the shared span. Below it the stored copy costs more than the
# prefill it would save.
_SHARED_PREFIX_STORE_MIN_TOKENS = 1024

# Decode headroom cloned beyond the live sequence on both the store and the
# resume snapshot paths — one constant so the two capacities stay identical.
_MEDIA_SNAPSHOT_HEADROOM_TOKENS = 64

# Prefer this recurrent-scan tile grid to remove one source of drift. An
# off-grid split re-tiles the tail after the boundary; its measured last-ULP
# recurrent-state drift is comparable to the GEMM batch-size drift every warm
# resume carries (same argmax). Store and repeat resumes use the identical
# split, so repeats remain deterministic. Requiring alignment would disable
# caching for short post-image questions, the most common request shape.
_MEDIA_BOUNDARY_ALIGN_TOKENS = 64

# Model families qualified for the split media boundary, by ``config.model_type``.
# Structural gates (rope-deltas consumption, cloneable leaves, singleton turn)
# prove a model *can* be split; only qualification proves the split is
# *correct* for it. Dense qwen3_5 shares the hybrid GatedDeltaNet + full-attention
# layout, MRoPE rope-deltas contract, and 64-token scan tile with the qualified
# MoE variant. Position/MRoPE handling differs per family. Everything
# else stays on the cold single forward until it is qualified on real
# hardware (the design note's non-goal: no unqualified families ship).
_CHUNKED_MEDIA_PREFILL_MODEL_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_moe", "qwen3_vl", "qwen3_vl_moe"}
)

_MEDIA_QUALIFIED_MODEL_TYPES = frozenset(
    {"qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5", "qwen3_5_text"}
)

_MEDIA_ROPE_MISSING = object()


@dataclass
class MLLMMediaBoundaryEntry:
    """One stored prior-turn media boundary.

    ``token_ids`` are the processor-expanded token IDs of the strict prefix
    (everything up to and excluding the chat template's generation marker).
    ``leaves`` are fully materialized clones of the hybrid cache at exactly
    that position — never lazy slices of live state. ``rope_delta`` is the
    MRoPE delta recorded at the boundary so the resumed suffix and its
    decode continue at the right absolute positions.
    """

    token_ids: list[int]
    leaves: list[Any]
    rope_delta: Any
    cache_bytes: int


def _is_type_checking(test: ast.AST) -> bool:
    """``typing.TYPE_CHECKING`` in either binding shape — always false at
    runtime, so its guarded block is dead for probe purposes."""
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id in ("typing", "t")
    )


# Explicit rope-deltas capability contract for the media prefix cache.
#
# The structural source probes this contract replaces grew one heuristic
# per review round — substring match, AST shapes, control-flow awareness,
# data-flow tracing — and every approximation stayed unfalsifiable: a
# rope_deltas lookup can always hide behind a shape the walker does not
# model. Only implementations whose source was verified by hand to
# consume (respectively plumb onward) ``rope_deltas`` for position
# computation are admitted; everything else fails closed to the cold
# single forward. Extend these sets deliberately, with source
# verification, never structurally.
_MEDIA_ROPE_CONSUMING_LM_IMPLEMENTATIONS = frozenset(
    {
        # qwen3_5/language.py LanguageModel.__call__ pops rope_deltas into
        # self._rope_deltas for MRoPE positions; the MoE subclass inherits it.
        ("mlx_vlm.models.qwen3_5.language", "LanguageModel"),
        # mlx_vlm/models/qwen3_5_moe/language.py, LanguageModel.__call__:
        # pops ``rope_deltas`` from **kwargs and folds it into the MRoPE
        # position offsets (``delta = (offsets + rope_deltas...)``).
        ("mlx_vlm.models.qwen3_5_moe.language", "LanguageModel"),
    }
)
_MEDIA_ROPE_PLUMBING_WRAPPER_IMPLEMENTATIONS = frozenset(
    {
        # qwen3_5_moe/qwen3_5_moe.py Model subclasses this dense Model and
        # inherits its __call__ unchanged.
        ("mlx_vlm.models.qwen3_5.qwen3_5", "Model"),
        # mlx_vlm/models/qwen3_5_moe/qwen3_5_moe.py, Model: the Qwen3VL
        # wrapper recomputes/merges ``rope_deltas`` through
        # InputEmbeddingsFeatures and forwards it to the consuming LM.
        ("mlx_vlm.models.qwen3_5_moe.qwen3_5_moe", "Model"),
    }
)


class _MediaSplitUnsupportedError(Exception):
    """A structural probe mis-judged the wrapper: the split cannot serve
    this request. Callers fail closed to a rebuilt cold full forward."""


def _media_clone_leaves(
    leaves: list[Any], *, min_capacity_tokens: int
) -> list[Any] | None:
    """Deep-clone regular cache leaves for a media boundary snapshot.

    Returns None when any leaf is not a cloneable regular cache — the caller
    must then skip the store entirely (fail closed, cold path continues).
    Clones are evaluated synchronously so the stored arrays stay valid no
    matter what the live batch does afterwards (same detachment contract as
    :func:`_extract_detached_singleton_leaf`).
    """
    try:
        from rapid_mlx.models.mlx_vlm_vendored.apc_adapters import clone_cache_entry
    except ImportError:
        return None
    eval_targets: list[Any] = []
    try:
        cloned = [
            clone_cache_entry(
                leaf,
                min_capacity_tokens=min_capacity_tokens,
                eval_targets=eval_targets,
            )
            for leaf in leaves
        ]
    except ModuleNotFoundError as exc:
        # The vendored adapter remains importable in a text-only install, but
        # this transition slice still resolves its array-copy helpers from the
        # pinned upstream APC module.  Treat that lazy redirect being absent
        # exactly like the old top-level mlx-vlm import failure: decline the
        # snapshot and let the caller perform the cold full forward.
        if exc.name not in {"mlx_vlm", "mlx_vlm.apc"}:
            raise
        return None
    if any(leaf is None for leaf in cloned):
        return None
    if eval_targets:
        mx.eval(eval_targets)
    return cloned


def _media_leaf_bytes(leaf: Any) -> int | None:
    """Bytes held by one cloned cache leaf, measured from its arrays.

    mlx_lm caches expose ``state`` tuples (arrays with ``None``
    placeholders and scalar offsets); snapshot-contract clones may only
    expose ``nbytes`` or plain array attributes. ``None`` means the leaf
    could not be measured at all — the caller must refuse the store
    rather than charge the leaf as zero and let an oversized snapshot
    bypass the shared ceiling."""
    if isinstance(leaf, mx.array):
        return int(leaf.nbytes)
    if isinstance(leaf, (tuple, list)):
        total = 0
        measured = False
        for part in leaf:
            size = _media_leaf_bytes(part)
            if size is not None:
                total += size
                measured = True
        return total if measured else None
    try:
        state = getattr(leaf, "state", None)
    except Exception:
        state = None
    if state is not None:
        size = _media_leaf_bytes(state)
        if size is not None:
            return size
    try:
        nbytes = getattr(leaf, "nbytes", None)
    except Exception:
        nbytes = None
    if isinstance(nbytes, int) and not isinstance(nbytes, bool):
        return int(nbytes)
    try:
        values = list(vars(leaf).values())
    except Exception:
        return None
    total = 0
    measured = False
    for value in values:
        size = _media_leaf_bytes(value)
        if size is not None:
            total += size
            measured = True
    return total if measured else None


def _media_leaves_bytes(leaves: list[Any]) -> int | None:
    total = 0
    for leaf in leaves:
        size = _media_leaf_bytes(leaf)
        if size is None:
            return None
        total += size
    return total


@dataclass
class MLLMBatch:
    """
    Represents an active batch of MLLM requests.

    Manages the batch state including tokens, caches, and metadata
    for all requests being processed together.
    """

    uids: list[int]
    request_ids: list[str]
    y: mx.array  # Current token(s) for each request [batch_size]
    logprobs: list[mx.array]  # Log probs for each request
    max_tokens: list[int]  # Max tokens per request
    num_tokens: list[int]  # Tokens generated per request
    cache: list[Any]  # BatchKVCache for language model
    requests: list[MLLMBatchRequest]  # Full request data
    # Explicit capability marker for the cache layout this batch carries.
    # ``"batched"`` leaves went through ``merge`` and expose the batched
    # merge/filter/extract lifecycle. ``"singleton_regular"`` leaves are the
    # untouched regular per-request caches of a structural B=1 batch that
    # skipped the singleton repack. Downstream code must branch on this
    # marker, never on array rank or leaf type inspection.
    cache_layout: str = "batched"

    def __len__(self) -> int:
        return len(self.uids)

    def filter(self, keep_idx: list[int]) -> None:
        """
        Filter batch to keep only requests at specified indices.

        Args:
            keep_idx: Indices of requests to keep
        """
        # Regular ``KVCache`` leaves expose no ``filter`` at all, so a
        # singleton-regular batch would silently keep its KV state untouched;
        # that is only correct for the B=1 identity filter. Terminal removal
        # never calls ``filter([])``: both ``remove`` and ``_next`` dispose of
        # ``active_batch`` directly when no rows remain. Anything else is a
        # caller bug — fail loudly before any state is rewritten.
        if self.cache_layout == "singleton_regular" and keep_idx != [0]:
            raise ValueError(
                "cannot filter a singleton-regular MLLM batch to anything "
                f"other than its single row (got keep_idx={keep_idx})"
            )
        self.uids = [self.uids[k] for k in keep_idx]
        self.request_ids = [self.request_ids[k] for k in keep_idx]
        self.logprobs = [self.logprobs[k] for k in keep_idx]
        self.max_tokens = [self.max_tokens[k] for k in keep_idx]
        self.num_tokens = [self.num_tokens[k] for k in keep_idx]
        self.requests = [self.requests[k] for k in keep_idx]

        keep_idx_array = mx.array(keep_idx, mx.int32)
        self.y = self.y[keep_idx_array]

        # Filter cache entries
        for c in self.cache:
            if hasattr(c, "filter"):
                c.filter(keep_idx_array)

    def extend(self, other: "MLLMBatch") -> None:
        """
        Extend this batch with another batch.

        Args:
            other: Batch to merge into this one
        """
        if (
            self.cache_layout == "singleton_regular"
            or other.cache_layout == "singleton_regular"
        ):
            # A singleton-regular batch holds exactly one request whose cache
            # leaves never went through ``merge``. Promoting it to a batched
            # cache mid-generation via ``extend`` is not supported (and cannot
            # arise on the serialized lane, where a new batch only starts once
            # the active one finishes): refuse instead of producing a batched
            # cache interleaved with regular leaves.
            raise ValueError(
                "cannot extend a singleton-regular MLLM batch mid-generation"
            )
        self.uids.extend(other.uids)
        self.request_ids.extend(other.request_ids)
        self.y = mx.concatenate([self.y, other.y])
        self.logprobs.extend(other.logprobs)
        self.num_tokens.extend(other.num_tokens)
        self.max_tokens.extend(other.max_tokens)
        self.requests.extend(other.requests)

        # Extend cache - handle None and incompatible caches
        for c, o in zip(self.cache, other.cache):
            if c is not None and o is not None and hasattr(c, "extend"):
                try:
                    # Only extend if both caches have valid keys
                    if (
                        hasattr(c, "keys")
                        and c.keys is not None
                        and hasattr(o, "keys")
                        and o.keys is not None
                    ):
                        c.extend(o)
                except Exception as e:
                    logger.warning(f"Failed to extend cache: {e}")

    def extract_cache(self, idx: int) -> list[Any]:
        """
        Extract cache for a single request (for caching).

        Args:
            idx: Index of request in batch

        Returns:
            Cache state for that request
        """
        if self.cache_layout == "singleton_regular":
            return [_extract_detached_singleton_leaf(c, idx) for c in self.cache]
        return [_extract_batched_leaf(c, idx) for c in self.cache]


class MLLMBatchStats:
    """Statistics for MLLM batch generation."""

    def __init__(self):
        self.prompt_tokens: int = 0
        self.prompt_time: float = 0
        self.generation_tokens: int = 0
        self.generation_time: float = 0
        self.vision_encoding_time: float = 0
        self.num_images_processed: int = 0
        self.peak_memory: float = 0
        # Batches that took the singleton no-rebatch fast path. Qualification
        # harnesses assert this is >0 under ``auto`` and ==0 under ``off`` so
        # an eligibility regression cannot produce a vacuous A/B pass.
        self.singleton_batches: int = 0

    @property
    def prompt_tps(self) -> float:
        if self.prompt_time == 0:
            return 0
        return self.prompt_tokens / self.prompt_time

    @property
    def generation_tps(self) -> float:
        if self.generation_time == 0:
            return 0
        return self.generation_tokens / self.generation_time

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "prompt_time": self.prompt_time,
            "prompt_tps": self.prompt_tps,
            "generation_tokens": self.generation_tokens,
            "generation_time": self.generation_time,
            "generation_tps": self.generation_tps,
            "vision_encoding_time": self.vision_encoding_time,
            "num_images_processed": self.num_images_processed,
            "peak_memory": self.peak_memory,
            "singleton_batches": self.singleton_batches,
        }


def _maybe_apply_penalty_processors(
    req: MLLMBatchRequest, row_logits: mx.array
) -> mx.array:
    """Return ``row_logits`` after applying the request's penalty processors (#512).

    Builds and memoises a list of ``mlx_lm.sample_utils.make_logits_processors``
    callables on the request when at least one of ``repetition_penalty`` /
    ``presence_penalty`` / ``frequency_penalty`` is non-neutral. The neutral
    fast path returns the input row unchanged (no allocation, no work) so
    default-sampling batches keep the pre-#512 step time. Tokens-history is
    the request's own ``output_tokens`` (mlx-lm processors no-op on empty
    history, so the first generated token from the VLM prefill — sampled
    before any output_tokens accumulate — is unaffected). Matches the LLM
    scheduler's OpenAI-spec context-size policy (``scheduler.py:4124``).

    Returns a fresh row array (not an in-place mutation) so the caller can
    build a concatenated ``[B, vocab]`` tensor without depending on
    ``mx.array.__setitem__`` reflection semantics. Mirrors the LLM path's
    ``scheduler.py:944-952`` shape — accumulate processed rows, then
    ``mx.concatenate(rows, axis=0)``.
    """
    rep = req.repetition_penalty
    pres = req.presence_penalty
    freq = req.frequency_penalty
    if rep == 1.0 and pres == 0.0 and freq == 0.0:
        return row_logits
    cached = req._cached_penalty_processors
    window = req.repetition_context_size
    key = (rep, pres, freq, window)
    if cached is None or cached[0] != key:
        processors = make_logits_processors(
            repetition_penalty=rep if rep != 1.0 else None,
            repetition_context_size=20 if window is None else window,
            presence_penalty=pres if pres != 0.0 else None,
            presence_context_size=4096,
            frequency_penalty=freq if freq != 0.0 else None,
            frequency_context_size=4096,
        )
        cached = (key, processors)
        req._cached_penalty_processors = cached
    if not cached[1]:
        return row_logits
    tokens = req.output_tokens
    for processor in cached[1]:
        row_logits = processor(tokens, row_logits)
    return row_logits


def _apply_request_logits_processors(
    req: MLLMBatchRequest,
    row_logits: mx.array,
    token_ids: list[int] | None = None,
) -> mx.array:
    """Apply request-owned processors using its cumulative output tokens."""
    history = req.logits_processor_tokens if token_ids is None else token_ids
    for processor in req.logits_processors:
        row_logits = processor(history, row_logits)
    return row_logits


def _enforce_preprocessed_context_window(
    requests: list[MLLMBatchRequest],
    context_length: int,
    max_prompt_tokens: int | None = None,
) -> None:
    """Use expanded media token counts for prompt admission and decoding."""
    for req in requests:
        prompt_tokens = int(req.input_ids.size) if req.input_ids is not None else 0
        if max_prompt_tokens is not None and prompt_tokens > max_prompt_tokens:
            raise ClientRequestError(
                f"context_length_exceeded: prompt has {prompt_tokens} tokens "
                f"after media expansion, exceeding --max-prompt-tokens {max_prompt_tokens}"
            )
        if prompt_tokens >= context_length:
            raise ClientRequestError(
                f"context_length_exceeded: prompt has {prompt_tokens} tokens "
                f"after media expansion, reaching or exceeding the "
                f"context window of {context_length} tokens"
            )
        req.max_tokens = min(req.max_tokens, context_length - prompt_tokens)


class MLLMBatchGenerator:
    """
    Batch generator for Vision Language Models.

    This class manages continuous batching for MLLM requests:

    1. Vision Encoding Phase:
       - Process images/videos through vision encoder (per-request)
       - Extract vision features and merge with text embeddings
       - Store cross-attention states for language model

    2. Language Generation Phase:
       - Use language model with BatchKVCache for batched generation
       - Generate tokens for all requests simultaneously
       - Same pattern as LLM BatchGenerator

    Example:
        >>> generator = MLLMBatchGenerator(model, processor)
        >>> uids = generator.insert([request1, request2])
        >>> while responses := generator.next():
        ...     for resp in responses:
        ...         print(f"Request {resp.request_id}: token={resp.token}")
    """

    _prefill_memory_guard: Callable[..., int] | None = None

    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        mm_processor: MultimodalProcessor | None = None,
        max_tokens: int = 256,
        stop_tokens: set | None = None,
        sampler: Callable[[mx.array], mx.array] | None = None,
        prefill_batch_size: int = 4,  # Smaller for MLLM due to vision overhead
        completion_batch_size: int = 16,  # Can be larger for text generation
        allow_arrays_cache: bool = False,
        prefill_step_size: int = 1024,
        enable_vision_cache: bool = True,
        vision_cache_size: int = 100,
        vision_min_pixels: int = 0,
        vision_max_pixels: int = 0,
        vision_prefill_token_budget: int = 8192,
        enable_prefix_cache: bool = True,
        singleton_fastpath: str = "auto",
        media_prefix_cache: str = "auto",
        structural_singleton: bool = False,
    ):
        """
        Initialize MLLM batch generator.

        Args:
            model: The VLM model (must have model.language_model)
            processor: The VLM processor for tokenization and image processing
            mm_processor: Optional MultimodalProcessor for input preparation
            max_tokens: Default max tokens per request
            stop_tokens: Set of stop token IDs
            sampler: Sampling function (default: argmax)
            prefill_batch_size: Max requests to prefill together
            completion_batch_size: Max requests for completion batching
            allow_arrays_cache: Permit mlx-lm ArraysCache in serialized mode
            prefill_step_size: Tokens to process per prefill step
            enable_vision_cache: Enable vision embedding caching
            vision_cache_size: Max entries in vision cache
            vision_min_pixels: Optional processor-side minimum image pixels
            vision_max_pixels: Optional processor-side maximum image pixels
            vision_prefill_token_budget: Per-image-request admission budget;
                independent from the language-model prefill chunk. Appended to
                preserve positional compatibility with existing callers.
            singleton_fastpath: ``"auto"`` (default) skips the per-request
                cache merge for structural B=1 batches whose leaves qualify
                (see :func:`_singleton_regular_cache_leaves`); ``"off"`` always
                takes the legacy merge/rebatch path. Operator rollback only.
            media_prefix_cache: ``"auto"`` (default) stores and resumes
                prior-turn media boundaries on the serialized lane (see
                :func:`_media_boundary_plan`); ``"off"`` disables both the
                store and the lookup so the lane behaves exactly like the
                cold image path. Operator rollback only.
            structural_singleton: Proof from the scheduler configuration that
                max sequences, prefill batch, and completion batch are all 1.
                Media-boundary reuse stays disabled without this proof.
        """
        native_lfm3 = (
            getattr(getattr(model, "config", None), "model_type", None) == "lfm3_vl"
        )
        if native_lfm3:
            enable_prefix_cache = False
            enable_vision_cache = False
            media_prefix_cache = "off"
        if singleton_fastpath not in ("auto", "off"):
            raise ValueError(
                f"singleton_fastpath must be 'auto' or 'off', "
                f"got {singleton_fastpath!r}"
            )
        self._step_uids: frozenset[int] | None = None
        self.singleton_fastpath = singleton_fastpath
        if media_prefix_cache not in ("auto", "off"):
            raise ValueError(
                f"media_prefix_cache must be 'auto' or 'off', "
                f"got {media_prefix_cache!r}"
            )
        self.media_prefix_cache = media_prefix_cache
        self._media_structural_singleton = bool(structural_singleton)
        # Media boundary store: keyed by identity digest, LRU-evicted under
        # the engine-wide prefix-cache byte budget (entries are tens to
        # hundreds of MiB and there is no per-session identity).
        self._media_boundary_entries: OrderedDict[str, MLLMMediaBoundaryEntry] = (
            OrderedDict()
        )
        # Guards the store against cross-thread iteration: stats are served
        # off the worker thread while the step executor inserts/evicts.
        self._media_boundary_lock = threading.Lock()
        self._media_boundary_hits = 0
        self._media_boundary_misses = 0
        self._media_boundary_stores = 0
        self._media_boundary_budget_evictions = 0
        self._media_boundary_max_bytes = 0
        # Bumped on every clear so an in-flight resume can detect that the
        # store it planned against was emptied before it could install.
        self._media_store_generation = 0
        # Request-owned MRoPE transaction: ``(had_position_ids, value,
        # had_rope_deltas, value)`` captured from the model before a media
        # request installs its boundary delta, restored before the next
        # request's prefill. ``_MEDIA_ROPE_MISSING`` marks an attribute that
        # was absent and must be deleted again rather than set to None.
        self._media_mrope_saved: tuple[Any, Any, Any, Any] | None = None
        self.model = model
        self.processor = processor
        self.mm_processor = mm_processor
        self.vision_prefill_token_budget = vision_prefill_token_budget

        # Get language model for text generation
        self.language_model = getattr(model, "language_model", model)
        self._gemma4_last_position_prefill = _model_supports_gemma4_last_position(model)

        # Reuse Rapid's source-pinned APC engine rather than maintaining
        # another cache format in this lane. Hybrid/ArraysCache backbones select
        # APC's conservative exact-snapshot mode: recurrent state resumes only
        # at a stored token boundary and is never trimmed. Block storage is not
        # used by this path, so keep that pool empty while APC owns the bounded
        # exact LRU (APC_EXACT_CACHE_ENTRIES, default
        # ``_MLLM_EXACT_CACHE_ENTRIES_DEFAULT`` here) under the shared
        # prefix-cache byte budget.
        self._prefix_cache = None
        self._prefix_cache_mode: str | None = None
        self._prefix_cache_extra_hash = 0
        self._prefix_cache_hits = 0
        self._prefix_cache_misses = 0
        self._prefix_cache_evictions_offset = 0
        self._prefix_cache_tokens_saved = 0
        self._prefix_cache_max_bytes = 0
        self._prefix_cache_budget_evictions = 0
        # The user's explicit prefix-cache opt-out covers every form of
        # prefix reuse on this lane, media boundary resume included.
        self._prefix_cache_enabled = bool(enable_prefix_cache)
        if enable_prefix_cache:
            try:
                from rapid_mlx.models.mlx_vlm_vendored import apc as _apc

                mode = _apc.model_apc_mode(self.language_model)
                if mode == "exact":
                    # mlx-vlm 0.7.2 enables APC's persistent disk tier by
                    # default.  Rapid's exact MLLM snapshots can be large and
                    # historically lived only inside the bounded in-process
                    # cache, so do not start writing a new home-directory
                    # cache merely because the dependency was upgraded.  An
                    # operator can still opt in explicitly through APC's
                    # documented environment switch, unless
                    # --disable-disk-caches overrules it.
                    apc_overrides: dict[str, Any] = {
                        "enabled": True,
                        "num_blocks": 0,
                    }
                    from rapid_mlx import disk_caches

                    if disk_caches.disabled() or "APC_DISK_ENABLED" not in os.environ:
                        apc_overrides["disk_enabled"] = False
                    self._prefix_cache = _apc.from_env(overrides=apc_overrides)
                    self._prefix_cache_mode = mode
                    self._configure_exact_cache_capacity(self._prefix_cache)
                    self._prefix_cache_extra_hash = _apc.semantic_extra_hash(
                        model=self.model,
                        processor=self.processor,
                    )
                    logger.info(
                        "MLLMBatchGenerator: exact prefix caching enabled for "
                        "hybrid prompt-cache state"
                    )
                elif mode is not None:
                    logger.info(
                        "MLLMBatchGenerator: prefix caching remains on the text "
                        "scheduler for block-compatible MLLM cache mode=%s",
                        mode,
                    )
            except (ImportError, AttributeError, TypeError, ValueError) as exc:
                # Vision remains usable on an incomplete optional runtime;
                # only the warm-prefix optimization is unavailable.
                logger.warning("MLLM exact prefix cache unavailable: %s", exc)

        # Check if this is actually a VLM with separate language model
        self.is_vlm = hasattr(model, "language_model")
        if self.is_vlm:
            logger.info(
                "MLLMBatchGenerator: Using VLM's language_model for batched generation"
            )
        else:
            logger.warning(
                "MLLMBatchGenerator: Model does not have language_model, using model directly"
            )

        # Gemma-3's ``Model.__call__`` is unusable for cached autoregressive
        # generation on the image path. ``get_input_embeddings`` returns a
        # *bidirectional* 4D mask (the outer product of the all-ones padding
        # mask), and ``Model.__call__`` forwards it verbatim to
        # ``language_model(mask=…)`` — overriding the causal mask the LM would
        # otherwise build, so every position attends to every other and the
        # very first sampled token is EOS (empty completion). Stock mlx-vlm
        # never hits this because its generate loop bypasses ``Model.__call__``:
        # it calls ``get_input_embeddings`` for the vision merge, then
        # ``language_model(..., mask=None)`` so the LM builds its own causal
        # mask. We mirror that for gemma-3 only (``_run_vision_encoding``);
        # Other families keep their own mask handling. Gemma-4 unified
        # needs a separate metadata-preserving path below. Keyed on
        # ``model_type`` so future quant variants are covered.
        model_config = getattr(model, "config", None)
        self._is_gemma3_vlm = getattr(model_config, "model_type", None) == "gemma3"
        self._is_gemma4_unified_vlm = (
            getattr(model_config, "model_type", None) == "gemma4_unified"
        )
        if self._is_gemma3_vlm:
            logger.info(
                "MLLMBatchGenerator: gemma-3 image path uses direct "
                "get_input_embeddings + language_model(mask=None) "
                "(Model.__call__ forwards a non-causal mask)"
            )

        self.max_tokens = max_tokens
        self.stop_tokens = stop_tokens or set()
        self.sampler = sampler or (lambda x: mx.argmax(x, axis=-1))
        self._shared_batch_sampler: (
            tuple[tuple[float, float, float, int, int], Callable] | None
        ) = None

        self.prefill_batch_size = prefill_batch_size
        self.completion_batch_size = max(completion_batch_size, prefill_batch_size)
        self.allow_arrays_cache = allow_arrays_cache
        if allow_arrays_cache and (
            self.prefill_batch_size != 1 or self.completion_batch_size != 1
        ):
            raise ValueError(
                "ArraysCache MLLM compatibility requires prefill and completion "
                "batch sizes of 1"
            )
        self.prefill_step_size = prefill_step_size
        if (vision_min_pixels or vision_max_pixels) and not (
            _supports_dynamic_vision_bounds(processor)
        ):
            raise ValueError(
                "vision pixel bounds require a dynamic-resolution image processor"
            )
        self.vision_min_pixels = vision_min_pixels
        self.vision_max_pixels = vision_max_pixels

        # Request management
        self.unprocessed_requests: list[MLLMBatchRequest] = []
        self.active_batch: MLLMBatch | None = None
        self.uid_counter = 0
        # Enabled only when a qualified native text peer shares our executor.
        self.cooperative_prefill = False
        self._prefill_step_lock = threading.RLock()
        self._prefill_close_requested = threading.Event()
        self._pending_prefill: (
            tuple[MLLMBatchRequest, Generator[None, None, MLLMBatch]] | None
        ) = None

        # Statistics
        self._stats = MLLMBatchStats()

        # Vision embedding cache for repeated images
        self.vision_cache = VisionEmbeddingCache(
            max_pixel_entries=vision_cache_size,
            max_encoding_entries=vision_cache_size // 2,
            enabled=enable_vision_cache,
        )
        if enable_vision_cache:
            logger.info(
                f"MLLMBatchGenerator: Vision cache enabled (size={vision_cache_size})"
            )

        # Vision-feature cache (projected vision_tower + embed_vision output,
        # keyed by image content hash). This is the level that actually moves
        # TTFT: rapid's continuous-batching prefill re-ran the vision encoder
        # on every request, so a repeated image — the common multi-turn "ask
        # again about the same screenshot" case — paid the full ~0.3-0.4s
        # vision cost each time, unlike stock mlx-vlm's server which caches it
        # (#1854). We reuse mlx-vlm's own ``VisionFeatureCache`` because the
        # model's ``get_input_embeddings`` speaks its ``.get()/.put()``
        # interface natively. Only wired in for model families that implement
        # the ``vision_cache``/``_image_key`` contract (gemma-4 today); every
        # other model keeps the unchanged full-forward path.
        self._vision_feature_cache = None
        self._supports_vision_feature_cache = (
            enable_vision_cache and _model_supports_vision_feature_cache(model)
        )
        if self._supports_vision_feature_cache:
            try:
                from rapid_mlx.models.mlx_vlm_vendored.vision_cache import (
                    VisionFeatureCache,
                )

                # Each entry pins a projected-features ``mx.array`` (Metal
                # buffer) for the image's lifetime in the LRU, so bound this
                # tighter than the pixel cache: a handful of recent images
                # covers the multi-turn "same screenshot" case, and 32 caps a
                # 26b-class feature tensor (~2-3 MB each) at well under 100 MB.
                feature_cache_size = min(vision_cache_size, 32)
                self._vision_feature_cache = VisionFeatureCache(
                    max_size=feature_cache_size
                )
                logger.info(
                    "MLLMBatchGenerator: Vision-feature cache enabled "
                    f"(size={feature_cache_size}) — repeated images skip the "
                    "vision encoder"
                )
            except ImportError:
                self._supports_vision_feature_cache = False

        # Generation stream.
        #
        # Use the WORKER THREAD's default stream rather than a freshly
        # created ``mx.new_stream(...)``. mlx-lm 0.31.3+ tags every
        # ``mx.array`` with the stream it was produced on, and a stream
        # created by ``mx.new_stream`` is bound to the caller thread —
        # any other thread that later tries to materialise (lazy
        # ``mx.eval`` / ``np.array(...)``) one of those arrays crashes
        # with ``There is no Stream(gpu, N) in current thread``.
        #
        # That crash path went live the moment PR #716 plumbed
        # ``MLLMBatchResponse.logprobs`` through to the route layer:
        # the per-step logprob slice was produced inside ``with
        # mx.stream(self._stream):`` blocks on the
        # ``mllm-step`` worker, then the route handler (asyncio loop
        # thread) called ``np.array(logprobs_array)`` from
        # ``service.helpers._extract_token_logprob`` — and the loop
        # thread does not own ``Stream(gpu, 4)``. The server worker
        # aborted on every ``logprobs=true`` chat completion against
        # qwen3-vl-2b-4bit / gemma-3n-e2b-4bit / gemma-3n-e4b-4bit
        # (0.7.41 hotfix candidate).
        #
        # The text scheduler avoids this by running on a dedicated
        # ``mlx-step`` worker initialised via ``_init_mlx_step_thread``
        # (engine_core.py), which adopts
        # ``mx.default_stream(mx.default_device())``. Mirror that here on
        # every generator lifetime: a resident VLM reload owns a fresh worker,
        # so retaining the prior generator's stream in class state makes the
        # new worker fail with ``There is no Stream(gpu, N) in current
        # thread``. Logprob arrays are evaluated on this worker before they
        # cross to the route handler, so instance ownership preserves the
        # existing cross-thread output contract without sharing execution
        # state between engines.
        self._stream = mx.default_stream(mx.default_device())

        # Memory management
        self._old_wired_limit = None
        if mx.metal.is_available():
            self._old_wired_limit = mx.set_wired_limit(
                mx.device_info()["max_recommended_working_set_size"]
            )

    def _lookup_exact_text_prefix(self, request: MLLMBatchRequest) -> list[Any] | None:
        """Restore a trim-free APC prefix for a text-only MLLM request.

        Image-bearing requests deliberately bypass this path. Their media
        placeholders depend on pixel content, and this custom scheduler does
        not carry mlx-vlm's media hash. Cold image prefill therefore remains
        the safe path and preserves the existing vision-feature cache.
        """
        cache = getattr(self, "_prefix_cache", None)
        if (
            cache is None
            or getattr(self, "_prefix_cache_mode", None) != "exact"
            or not _is_text_only_request(request)
            or request.input_ids is None
            # Exact APC restores KV state only. Sequence-aligned processor
            # outputs cannot be shortened generically, so keep the cold path
            # unless the only auxiliary input is a semantically empty mask.
            or request.extra_kwargs
            or not _attention_mask_is_droppable(request.attention_mask)
        ):
            return None

        raw_ids = cast(list[Any], request.input_ids.reshape(-1).tolist())
        full_ids = [int(token) for token in raw_ids]
        request.full_prompt_token_ids = full_ids
        if len(full_ids) < 2:
            self._prefix_cache_misses += 1
            return None

        extra_hash = getattr(self, "_prefix_cache_extra_hash", 0)
        warm_cache, prefix_len = cache.lookup_exact_cache(
            full_ids,
            extra_hash=extra_hash,
        )
        how = "HIT"
        holders: list[Any] | None = None
        if warm_cache is None or not 0 < prefix_len < len(full_ids):
            warm_cache, prefix_len = None, 0
        else:
            holders = self._stored_entry_checkpoints(
                cache, full_ids[:prefix_len], extra_hash
            )
        # A stored entry that shares a longer prefix than any exact match but
        # then diverges (an edited document, a follow-up after the LRU dropped
        # the conversation's own boundary) can still be resumed at its newest
        # recurrent-state checkpoint below the divergence.
        min_tokens = int(getattr(cache, "exact_cache_min_tokens", 1) or 1)
        snapped = self._snap_exact_text_prefix(
            cache, full_ids, extra_hash, min_position=max(prefix_len, min_tokens)
        )
        if snapped is not None:
            warm_cache, prefix_len, holders = snapped
            how = "SNAP"
        shared = self._longest_shared_prefix(cache, full_ids, extra_hash)
        if shared - int(prefix_len) >= _SHARED_PREFIX_STORE_MIN_TOKENS:
            request.shared_prefix_store_at = shared
        if warm_cache is None:
            self._prefix_cache_misses += 1
            return None

        request.cached_tokens = int(prefix_len)
        request.hybrid_checkpoints = holders
        self._prefix_cache_hits += 1
        self._prefix_cache_tokens_saved += int(prefix_len)
        if request.input_ids.ndim == 1:
            request.input_ids = request.input_ids[prefix_len:]
        else:
            request.input_ids = request.input_ids[:, prefix_len:]
        # An all-valid mask carries no information and no longer matches the
        # suffix-only IDs after restoring KV state. Let the model rebuild its
        # causal mask from the restored cache length instead.
        request.attention_mask = None
        logger.info(
            "[mllm_apc] request=%s %s prompt_tokens=%d cached=%d remaining=%d",
            request.request_id[:12],
            how,
            len(full_ids),
            prefix_len,
            len(full_ids) - prefix_len,
        )
        return cast(list[Any], warm_cache)

    def _store_exact_text_prefix(
        self,
        request: MLLMBatchRequest,
        prompt_cache: list[Any],
        *,
        prefix_len: int,
    ) -> None:
        """Store a stable-boundary snapshot for the next conversation turn."""
        # The exact store can write through or spill during admission, so it
        # has no RAM-only mode. Opted-out multimodal requests therefore skip
        # it entirely: they give up exact-snapshot reuse (documented in
        # docs/reference/configuration.md) rather than risk a disk write.
        if not request.cache_persist:
            return
        cache = getattr(self, "_prefix_cache", None)
        if (
            cache is None
            or getattr(self, "_prefix_cache_mode", None) != "exact"
            or prefix_len <= 0
            or prefix_len > len(request.full_prompt_token_ids)
        ):
            return
        # mlx-vlm's exact-cache API deep-clones and evaluates every supported
        # cache entry synchronously before returning.  The live request cache
        # can therefore continue prefill/generation without moving this stored
        # boundary snapshot forward.
        token_ids = request.full_prompt_token_ids[:prefix_len]
        extra_hash = getattr(self, "_prefix_cache_extra_hash", 0)
        if not cache.store_exact_cache(token_ids, prompt_cache, extra_hash=extra_hash):
            return
        self._attach_stored_checkpoints(
            cache,
            token_ids,
            request.hybrid_checkpoints,
            extra_hash=extra_hash,
            prefix_len=prefix_len,
        )
        self._drop_superseded_exact_entries(cache, token_ids, extra_hash)
        self._enforce_exact_cache_budget(cache)

    # -- media-aware boundary store/lookup ------------------------------------
    #
    # The text APC deliberately bypasses image-bearing requests (see
    # ``_lookup_exact_text_prefix``): media placeholders depend on pixel
    # content. The media lane instead stores a prior-turn boundary keyed on
    # the processor-expanded tokens — verified as a strict token prefix on
    # the next turn, with a request-owned MRoPE transaction. Spike evidence
    # (docs/engineering/design/2026-09-15-mllm-media-prefix-cache.md):
    # terminal-history reuse is never a strict prefix (0/6), but the stable
    # boundary below the generation marker resumed 9/9 byte-exact and
    # −58.6% turn-two TTFT. Everything here fails closed to the cold image
    # path on any surprise.

    def _media_resolve_tokenizer(self) -> Any:
        """Best-effort plain tokenizer resolution; None means fail closed."""
        tok = getattr(self.processor, "tokenizer", None)
        if tok is None:
            tok = getattr(self.language_model, "tokenizer", None)
        inner = getattr(tok, "tokenizer", None)
        if inner is not None and callable(getattr(inner, "encode", None)):
            tok = inner
        encode = getattr(tok, "encode", None)
        return tok if callable(encode) else None

    def _media_boundary_marker_width(self, request: MLLMBatchRequest) -> int | None:
        """Rendered tokens from the engine's stable boundary to the prompt end.

        The engine computes ``prefix_boundary`` as the end of the rendered
        stable prefix *minus a small replay margin*
        (``_PREFIX_BOUNDARY_REPLAY_TOKENS``), in *rendered* token space — so
        this width covers the replay margin plus the trailing generation
        marker, not just the literal chat marker. The processor-expanded
        token count differs by the image-patch expansion, which sits before
        the stable boundary — so the expanded-space boundary is
        ``len(expanded_ids) - marker_width``. Anything unexpected returns
        None and the request stays on the cold path.
        """
        if request.prefix_boundary <= 0 or not isinstance(request.prompt, str):
            return None
        tok = self._media_resolve_tokenizer()
        if tok is None:
            return None
        try:
            rendered_tokens = len(encode_prompt(tok, request.prompt))
        except Exception:
            return None
        if not 0 < request.prefix_boundary < rendered_tokens:
            return None
        return rendered_tokens - request.prefix_boundary

    def _media_semantics_salt(self) -> str:
        """Stable salt over semantic inputs that change KV meaning without
        changing image bytes: the model/processor dependency set (the text
        APC's ``semantic_extra_hash`` when the manager exists, a structural
        fallback otherwise) and the engine's vision pixel bounds.
        Process-fixed settings (chat template, model revision, adapter) die
        with the process and need no keying; the per-request effective
        pixel cap (which folds this configured bound with the auto ceiling
        and budget reductions) is keyed separately on each request's
        digest, since it can change resized pixels without changing token
        IDs."""
        cached = getattr(self, "_media_semantics_salt_cache", None)
        if cached is not None:
            hit: str = cached
            return hit
        try:
            from rapid_mlx.models.mlx_vlm_vendored import apc as _apc

            salt = str(
                _apc.semantic_extra_hash(model=self.model, processor=self.processor)
            )
        except Exception:
            salt = "|".join(
                (
                    type(self.model).__name__,
                    type(self.processor).__name__,
                    str(
                        int(
                            getattr(
                                getattr(self.model, "config", None),
                                "image_token_id",
                                0,
                            )
                            or 0
                        )
                    ),
                )
            )
        salt = (
            f"{salt}#{int(getattr(self, 'vision_min_pixels', 0) or 0)}"
            f"#{int(getattr(self, 'vision_max_pixels', 0) or 0)}"
        )
        cached_salt: str = salt
        self._media_semantics_salt_cache = cached_salt
        return cached_salt

    def _vision_feature_cache_key(self, request: MLLMBatchRequest) -> str | None:
        key = request.vision_feature_key
        if not key or not isinstance(key, str):
            return None

        def flatten(values):
            if isinstance(values, (list, tuple)):
                return tuple(item for value in values for item in flatten(value))
            return (int(values),)

        def geometry_value(value):
            try:
                return flatten(value.tolist() if hasattr(value, "tolist") else value)
            except (TypeError, ValueError):
                return tuple(value.shape) if hasattr(value, "shape") else repr(value)

        grid = request.image_grid_thw
        if grid is not None:
            grid = flatten(grid.tolist() if hasattr(grid, "tolist") else grid)
        pixel_values = request.pixel_values
        geometry = (
            int(request.media_pixel_cap or 0),
            int(getattr(self, "vision_min_pixels", 0) or 0),
            (
                tuple(pixel_values.shape)
                if pixel_values is not None and hasattr(pixel_values, "shape")
                else None
            ),
            grid,
            tuple(
                (name, geometry_value(value))
                for name in ("video_grid_thw", "spatial_shapes", "image_sizes")
                if name in request.extra_kwargs
                for value in (request.extra_kwargs[name],)
            ),
        )
        return f"{key}#{geometry}"

    def _media_identity_digest(self, request: MLLMBatchRequest) -> str | None:
        """Cache key: ordered media content plus the semantic salt.

        ``vision_feature_key`` is stamped after image/video inputs have been
        materialized into local files, so it hashes the exact bytes that were
        preprocessed even when the original request used a mutable URL.
        Identity MUST be content-keyed: two turns rendering the
        same token prefix with different image bytes must never share an
        entry — the strict token-prefix check cannot tell them apart. The
        digest folds ``_media_semantics_salt`` so stored KV/MRoPE state is
        never reused across a semantics-changing configuration. The full
        key string (not a truncated hash) keys the OrderedDict: the strict
        token-prefix gate already guards collisions for *stored* tokens,
        but keying on the digest itself keeps distinct media sets from ever
        sharing an entry.
        """
        key = request.vision_feature_key
        if not key:
            # Never hash raw references here: a stable URL can serve different
            # bytes over time.  Missing the post-preprocess content stamp keeps
            # this request on the canonical cold path.
            return None
        if not isinstance(key, str):
            return None
        # The request's effective pixel cap rides in the key: identical
        # image bytes resized under different caps (the auto ceiling varies
        # with image count; the budget loop reduces it further) yield
        # different pixel tensors and must never share an entry.
        return (
            f"{key}#{self._media_semantics_salt()}"
            f"#{int(getattr(request, 'media_pixel_cap', 0) or 0)}"
        )

    def _should_stamp_media_content_key(self) -> bool:
        """Whether preprocessing has a consumer for a media byte digest.

        The feature cache needs it directly.  The boundary cache needs it
        only while its qualified auto lane is enabled.  Keeping this predicate
        explicit preserves the byte-for-byte rollback path when both caches
        are off and avoids otherwise-unused file reads for unqualified models.
        """
        return bool(getattr(self, "_supports_vision_feature_cache", False)) or (
            getattr(self, "media_prefix_cache", "off") == "auto"
            and getattr(self, "_prefix_cache_enabled", True)
            and self._media_family_qualified()
        )

    def _media_family_qualified(self) -> bool:
        """Whether the loaded model belongs to a qualified family.

        Structural gates prove a model can be split; this gate proves the
        split is known-correct for it — the boundary alignment and MRoPE
        transaction are qualified for the dense and MoE Qwen3.5 hybrid
        variants, and the design note ships no unqualified families. Any other model —
        or one without a resolvable ``model_type`` — stays on the cold
        single forward. Memoized per model-class pair like the other
        structural probes.
        """
        cached = getattr(self, "_media_family_probe", None)
        key = (type(self.model), type(self.language_model))
        if cached is not None and cached[0] == key:
            result: bool = cached[1]
            return result
        result = False
        for target in (self.model, self.language_model):
            model_type = getattr(getattr(target, "config", None), "model_type", None)
            if model_type in _MEDIA_QUALIFIED_MODEL_TYPES:
                result = True
                break
        self._media_family_probe = (key, result)
        return result

    def _media_prefill_static_chunkable(
        self, request, *, attention_mask=None, extra_kwargs=None
    ) -> bool:
        targets = (self.model, self.language_model)

        def policy_enabled():
            candidates = (self.model,)
            if self.language_model is not self.model:
                candidates += (self.language_model,)
            try:
                enabled = True
                for candidate in candidates:
                    policy = getattr(candidate, "chunked_prefill_policy", None)
                    if callable(policy):
                        try:
                            result = policy(
                                input_ids=None,
                                inputs_embeds=None,
                                prompt_cache=None,
                                draft_model=None,
                                draft_kind=None,
                                prefill_kwargs={},
                            )
                            policy_allows = bool(getattr(result, "enabled", result))
                        except Exception:
                            policy_allows = False
                        enabled = policy_allows and enabled
                return enabled and not any(
                    getattr(candidate, "no_chunked_prefill", False)
                    for candidate in candidates
                )
            except Exception:
                return False

        return (
            any(
                getattr(getattr(t, "config", None), "model_type", None)
                in _CHUNKED_MEDIA_PREFILL_MODEL_TYPES
                for t in targets
            )
            and policy_enabled()
            and not getattr(self, "_is_gemma3_vlm", False)
            and not getattr(self, "_is_gemma4_unified_vlm", False)
            and not request.videos
            and not (request.extra_kwargs if extra_kwargs is None else extra_kwargs)
            and _attention_mask_is_droppable(attention_mask)
            and callable(getattr(self.model, "get_input_embeddings", None))
        )

    def _media_prefill_chunkable(self, request, cache) -> bool:
        def fresh(leaf):
            missing = object()
            empty = getattr(leaf, "empty", missing)
            if empty is not missing:
                try:
                    return bool(empty())
                except Exception:
                    return False
            if isinstance(leaf, (list, tuple)):
                return all(fresh(item) for item in leaf)
            children = getattr(leaf, "caches", None)
            if isinstance(children, (list, tuple)):
                return all(fresh(item) for item in children)
            return getattr(leaf, "offset", None) == 0

        # Full-prompt position metadata is sliced using a scalar cache offset;
        # per-row batched offsets disable that slicing, so only B=1 can chunk.
        shape = getattr(request.input_ids, "shape", None)
        return (
            shape is not None
            and len(shape) == 2
            and shape[0] == 1
            and cache is not None
            and fresh(cache)
            and self._media_prefill_static_chunkable(
                request, attention_mask=request.attention_mask
            )
        )

    def _vision_token_count(self, input_ids) -> int:
        ids = self._media_placeholder_token_ids()
        if not ids:
            size: int = input_ids.size
            return size
        return sum(int((input_ids == token_id).sum().item()) for token_id in set(ids))

    def _media_budget_token_count(self, input_ids, chunked):
        if input_ids is None:
            return None
        return self._vision_token_count(input_ids) if chunked else input_ids.size

    def _media_prefill_chunk_tokens(self) -> int:
        """Keep media chunks within the per-request vision prefill budget.

        Every prompt admitted over the budget can be chunked, and each chunk
        stays within it.
        """
        chunk = effective_mllm_prefill_chunk(self.prefill_step_size)
        budget = getattr(self, "vision_prefill_token_budget", 0)
        budget = int(budget) if isinstance(budget, int) and budget > 0 else chunk
        return max(1, min(chunk, budget))

    def _chunked_media_lm_prefill(self, input_ids, cache, kwargs):
        return self._drain_media_steps(
            self._chunked_media_lm_prefill_steps(input_ids, cache, kwargs)
        )

    @staticmethod
    def _drain_media_steps(steps):
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def _chunked_media_lm_prefill_steps(self, input_ids, cache, kwargs):
        emb = self.model.get_input_embeddings(
            input_ids,
            kwargs.get("pixel_values"),
            **{
                k: v
                for k, v in kwargs.items()
                if k not in ("pixel_values", "attention_mask")
            },
            mask=None,
        )
        lm_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k
            not in ("attention_mask", "vision_cache", "_image_key", "logits_to_keep")
        }
        lm_kwargs.update(
            {
                k: v
                for k, v in emb.to_dict().items()
                if k != "inputs_embeds" and v is not None
            }
        )
        inputs_embeds = emb.inputs_embeds
        chunk = self._media_prefill_chunk_tokens()
        for start in range(0, input_ids.shape[1] - 1, chunk):
            end = min(start + chunk, input_ids.shape[1] - 1)
            self.language_model(
                input_ids[:, start:end],
                inputs_embeds=inputs_embeds[:, start:end],
                cache=cache,
                **lm_kwargs,
            )
            lm_kwargs.pop("pixel_values", None)
            mx.eval([c.state for c in cache])
            mx.clear_cache()
            yield
        lm_kwargs.pop("pixel_values", None)
        return self.language_model(
            input_ids[:, -1:],
            inputs_embeds=inputs_embeds[:, -1:],
            cache=cache,
            **lm_kwargs,
        )

    def _media_chunked_suffix_forward(self, ids, cache, delta, chunked):
        return self._drain_media_steps(
            self._media_chunked_suffix_forward_steps(ids, cache, delta, chunked)
        )

    def _media_chunked_suffix_forward_steps(self, ids, cache, delta, chunked):
        chunk = self._media_prefill_chunk_tokens() if chunked else ids.shape[1]
        for start in range(0, ids.shape[1], chunk):
            if start:
                mx.eval([c.state for c in cache])
                mx.clear_cache()
                yield
            output = self._media_suffix_forward(
                ids[:, start : start + chunk], cache, delta
            )
        return output

    @staticmethod
    def _media_live_tree(src: str) -> tuple[list[ast.AST], ast.Module] | None:
        """Live nodes plus the parsed tree they belong to.

        Returning the tree lets data-flow probes relate nodes to each
        other (parents, bindings) without a second parse whose node
        identities would not match the live set. None when the source
        cannot be parsed.
        """

        def visit(node: ast.AST, in_scope: bool = False) -> None:
            if isinstance(node, ast.If):
                # Constant-false branches (and typing.TYPE_CHECKING, which
                # is false at runtime by definition) are skipped toward
                # their taken side; an undecidable test keeps both sides.
                test = node.test
                if isinstance(test, ast.Constant):
                    branch = node.body if test.value else node.orelse
                    live(branch, in_scope)
                    return
                if _is_type_checking(test):
                    live(node.orelse, in_scope)
                    return
            if (
                isinstance(node, ast.While)
                and isinstance(node.test, ast.Constant)
                and not node.test.value
            ):
                return
            found.append(node)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # The outermost inspected function body is the probed scope;
                # functions nested inside it never run in that scope.
                if in_scope:
                    return
                live(node.body, True)
                return
            if isinstance(node, ast.Lambda):
                return
            if isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
                # Only the success path (try body, orelse, finally) proves
                # live behavior: an access confined to an exception handler
                # runs after forwarding has already failed, so a rope delta
                # consumed only there would never position a real suffix.
                try_node = cast("Any", node)
                live(try_node.body, in_scope)
                live(try_node.orelse, in_scope)
                live(try_node.finalbody, in_scope)
                return
            for child in ast.iter_child_nodes(node):
                visit(child, in_scope)

        def live(stmts: list[ast.stmt], in_scope: bool = False) -> None:
            for stmt in stmts:
                visit(stmt, in_scope)
                if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                    return

        found: list[ast.AST] = []
        try:
            # ``inspect.getsource`` of a method returns the indented block;
            # ``ast.parse`` needs it dedented to module level.
            tree = ast.parse(textwrap.dedent(src))
        except (SyntaxError, ValueError):
            return None
        live(tree.body)
        return found, tree

    @staticmethod
    def _media_live_nodes(src: str) -> list[ast.AST] | None:
        """AST nodes reachable under obviously-live control flow.

        Constant-false branches are skipped toward their taken side,
        ``while False`` loops are dropped, nothing after an unconditional
        ``return``/``raise``/``break``/``continue`` in a block is visited,
        and function bodies are walked through the same statement-level
        rules. None when the source cannot be parsed.
        """
        parsed = MLLMBatchGenerator._media_live_tree(src)
        return None if parsed is None else parsed[0]

    def _media_wrapper_call_attrs(self) -> set[str] | None:
        """Attribute names invoked in the wrapper ``__call__``'s live code.

        None when the source cannot be read or parsed. Probed once per
        model: parsing per request would be pure overhead.
        """
        cached = getattr(self, "_media_wrapper_attrs_probe", None)
        key = type(self.model)
        if cached is not None and cached[0] == key:
            return cast("set[str] | None", cached[1])
        src = self._media_wrapper_call_source()
        attrs: set[str] | None = None
        if src is not None:
            nodes = self._media_live_nodes(src)
            if nodes is not None:
                attrs = {
                    node.func.attr
                    for node in nodes
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                }
        self._media_wrapper_attrs_probe = (key, attrs)
        return attrs

    def _media_target_consumes_rope(self, target: Any) -> bool:
        """Whether ``target`` is a contract-pinned rope-deltas consumer.

        An explicit capability contract supersedes the source-shape
        heuristics: no AST approximation can
        distinguish a positioning consumer from a lookup that only logs,
        validates, or drops the value. Only implementations whose source
        was verified by hand to fold a passed delta into position
        computation are admitted; everything else fails closed to the
        cold single forward."""
        key = type(target)
        return (key.__module__, key.__qualname__) in (
            _MEDIA_ROPE_CONSUMING_LM_IMPLEMENTATIONS
        )

    def _media_target_plumbs_rope(self, target: Any) -> bool:
        """Whether a suffix through ``target`` can carry ``rope_deltas``.

        Contract-pinned wrapper implementations only: their plumbing was
        verified by hand to hand the delta to the consuming language
        model, whose presence on this generator the gate also requires."""
        key = type(target)
        return (
            (key.__module__, key.__qualname__)
            in _MEDIA_ROPE_PLUMBING_WRAPPER_IMPLEMENTATIONS
        ) and self._media_target_consumes_rope(self.language_model)

    def _media_model_supports_rope_kwarg(self) -> bool:
        """The selected suffix call path must plumb ``rope_deltas``.

        mlx-vlm models consume ``rope_deltas`` via ``kwargs.pop("rope_deltas",
        ...)`` inside a ``**kwargs``-accepting ``__call__`` body — the kwarg
        is almost never an explicit signature parameter, so a signature-only
        probe never opens the gate. The check is path-specific: a suffix
        routed through the language model (position-override wrapper with a
        validated LM-direct escape) needs the LM to consume the delta, and
        a suffix through the wrapper needs the WRAPPER to plumb the value
        onward — a wrapper that accepts ``**kwargs`` but drops them cannot
        ride on its inner LM's consumption. Probed structurally on live
        code only; families without a plumbing selected path fail closed
        to the single cold forward.
        """
        if self._media_wrapper_overrides_positions():
            if not self._media_lm_direct_available():
                return False
            return self._media_target_consumes_rope(self.language_model)
        return self._media_target_plumbs_rope(self.model)

    def _media_wrapper_call_source(self) -> str | None:
        """Source of the VLM wrapper's ``__call__``, probed once per model.

        Best-effort input for the structural probes: any failure to read
        the source (``OSError``/``TypeError``, or a stale-linecache
        ``SyntaxError`` raised by ``inspect.getblock``) yields ``None`` and
        every source-derived gate fails closed.
        """
        cached = getattr(self, "_media_wrapper_source", None)
        if cached is not None and cached[0] is type(self.model):
            source: str | None = cached[1]
            return source
        call = getattr(type(self.model), "__call__", None)
        src = None
        if call is not None and _accepts_var_kwargs(call):
            try:
                src = inspect.getsource(call)
            except (OSError, TypeError, SyntaxError):
                src = None
        self._media_wrapper_source = (type(self.model), src)
        return src

    def _media_wrapper_overrides_positions(self) -> bool:
        """Whether the VLM wrapper recomputes positions on a suffix forward.

        qwen3-vl-family wrappers (``qwen3_vl``, ``qwen3_vl_moe``, ``qwen3_5``,
        ``qwen3_5_moe``, ``minimax_m3_vl``) merge the full
        ``InputEmbeddingsFeatures.to_dict()`` — including freshly recomputed
        ``position_ids``/``rope_deltas`` — into the LM call whenever
        ``get_input_embeddings`` runs. On a ``pixel_values=None`` suffix
        forward that recomputation is 0-based over the suffix only, and the
        merged ``position_ids`` override the delta the boundary forward
        installed — positionally corrupting the suffix. ``qwen2_vl`` /
        ``qwen2_5_vl`` forward ``inputs_embeds`` only and are safe. Detected
        structurally: the wrapper's ``__call__`` both calls
        ``get_input_embeddings`` and merges ``to_dict()`` into the LM kwargs.
        """
        attrs = self._media_wrapper_call_attrs()
        return (
            attrs is not None and "get_input_embeddings" in attrs and "to_dict" in attrs
        )

    def _media_lm_direct_available(self) -> bool:
        """Whether the LM-direct suffix path can bypass the wrapper.

        Requires the wrapper to expose ``get_input_embeddings`` (returning an
        ``InputEmbeddingsFeatures`` with ``inputs_embeds``) and a callable
        language model. mlx-vlm's LM ``__call__`` accepts ``inputs_embeds``/
        ``rope_deltas`` and computes positions from the cache offset plus the
        passed delta when none are provided — exactly the suffix semantics.
        Thinker/talker wrappers (``qwen3_omni_moe``) do wrapper-side
        bookkeeping a direct LM call would skip, so they never bypass.
        """
        src = self._media_wrapper_call_source()
        attrs = self._media_wrapper_call_attrs()
        return (
            attrs is not None
            and src is not None
            and "get_input_embeddings" in attrs
            and "to_dict" in attrs
            # Thinker/talker wrappers do wrapper-side bookkeeping a direct
            # LM call would skip; a comment naming one must not re-open the
            # bypass, so the whole source is checked (fail closed).
            and "talker" not in src.casefold()
            and callable(getattr(type(self.model), "get_input_embeddings", None))
            and callable(getattr(self.language_model, "__call__", None))
        )

    @staticmethod
    def _media_call_accepts(call: Any, /, *args: Any, **kwargs: Any) -> bool:
        """Fail closed on a demonstrable call-signature mismatch.

        A ``TypeError`` raised *inside* model execution is a real backend
        failure and must propagate.  Binding before invocation lets the split
        path classify only argument-contract drift as unsupported without
        swallowing model bugs.
        """
        try:
            signature = inspect.signature(call)
        except (TypeError, ValueError):
            # Some extension callables expose no inspectable signature.  The
            # structural qualification gate admitted them; execute normally
            # and preserve any resulting exception.
            return True
        try:
            signature.bind(*args, **kwargs)
        except TypeError:
            return False
        return True

    def _media_suffix_forward(
        self, suffix_ids: Any, cache: list[Any], rope_delta: Any
    ) -> Any:
        """Forward the suffix tokens with the boundary's installed delta.

        Default: the wrapper with ``pixel_values=None`` + ``rope_deltas``.
        Position-override wrappers (qwen3-vl family) bypass the wrapper —
        embedding the suffix directly and calling the language model, which
        derives positions from the cache offset and the passed delta instead
        of a 0-based suffix recomputation.
        """
        if not self._media_wrapper_overrides_positions():
            return self.model(
                suffix_ids, cache=cache, pixel_values=None, rope_deltas=rope_delta
            )
        embedding_call = getattr(self.model, "get_input_embeddings", None)
        if not callable(embedding_call) or not self._media_call_accepts(
            embedding_call, suffix_ids, pixel_values=None
        ):
            # A dependency upgrade can preserve the source shape admitted by
            # the structural gate while changing this invocation contract.
            raise _MediaSplitUnsupportedError(
                "get_input_embeddings is incompatible with LM-direct resume"
            )
        emb = embedding_call(suffix_ids, pixel_values=None)
        inputs_embeds = getattr(emb, "inputs_embeds", None)
        if inputs_embeds is None:
            # The wrapper's embedding result does not carry the payload the
            # LM-direct path needs — the structural probe mis-judged this
            # wrapper. Fail closed; the caller redoes the request cold.
            raise _MediaSplitUnsupportedError(
                "get_input_embeddings returned no inputs_embeds"
            )
        # mlx stubs type child modules as ``Any | dict`` — the probe above
        # already verified ``__call__`` exists.
        lm_call = cast("Any", self.language_model)
        lm_kwargs = {
            "inputs_embeds": inputs_embeds,
            "mask": None,
            "cache": cache,
            "rope_deltas": rope_delta,
        }
        if not self._media_call_accepts(lm_call, suffix_ids, **lm_kwargs):
            raise _MediaSplitUnsupportedError(
                "language model is incompatible with LM-direct resume"
            )
        return lm_call(suffix_ids, **lm_kwargs)

    def _media_placeholder_token_ids(self) -> list[int]:
        """Vision placeholder token ids from the model config, when resolvable.

        The split's correctness invariant is that every processor-expanded
        placeholder token lies inside the ``[:boundary]`` prefix; without
        the ids that invariant is unverifiable, so callers must fail closed.
        """
        config = getattr(self.model, "config", None)
        if config is None:
            config = getattr(self.language_model, "config", None)
        if config is None:
            return []
        ids = []
        for name in ("image_token_id", "video_token_id"):
            value = getattr(config, name, None)
            if isinstance(value, int) and value >= 0:
                ids.append(value)
        return ids

    def _media_boundary_plan(
        self, request: MLLMBatchRequest, input_ids: Any, cache: list[Any]
    ) -> tuple[str, Any, int, int | None, Any] | None:
        """Decide the media boundary action for one image-bearing request.

        Returns ``("resume", entry, boundary, generation, digest)`` on a
        verified warm prefix, ``("store", None, boundary, generation,
        digest)`` when this prefill should snapshot its boundary, or None
        for the cold single forward. The digest rides in the plan so the
        hit path never re-derives it (a recompute can re-hash image files
        on the latency-sensitive resume). The generation rides in the
        store plan too: the store must reject publication when a
        ``clear_prefix_cache`` lands between planning and the post-prefix
        snapshot, so it compares against the incarnation captured here —
        not one re-read after the forward.
        The generation is the store's incarnation at lookup time: a caller
        that finds it changed was planned against a since-cleared store. Every gate fails
        closed. At most one miss is counted per planned request: a stored
        candidate that fails strict verification counts the miss even when
        this request's own boundary turns out to be storable.
        """
        if (
            getattr(self, "media_prefix_cache", "auto") != "auto"
            or not getattr(self, "_prefix_cache_enabled", True)
            or request.pixel_values is None
            or request.prefix_boundary <= 0
            or not self._media_family_qualified()
            or not self._media_model_supports_rope_kwarg()
            or not _singleton_regular_cache_leaves(cache, self.allow_arrays_cache)
        ):
            return None
        # The serialized lane is structurally B=1, but the plan is keyed to
        # the actual batch: a wider ``_process_prompts`` batch shares one
        # cache list across requests, and a store/resume against a shared
        # cache would corrupt the neighbours. Fail closed (silent — a
        # structural gate, not a modeling miss).
        if not getattr(self, "_media_singleton_turn", False):
            return None
        # Sequence-aligned kwargs cannot be dropped or re-sliced across a
        # split (same contract as the text chunked path): a non-empty
        # extra_kwargs payload or a partial attention mask keeps the single
        # cold forward.
        if request.extra_kwargs or not _attention_mask_is_droppable(
            request.attention_mask
        ):
            self._media_boundary_misses += 1
            return None
        full_ids = [int(v) for v in input_ids.reshape(-1).tolist()]
        if len(full_ids) < 2:
            return None
        digest = self._media_identity_digest(request)
        if digest is None:
            self._media_boundary_misses += 1
            return None
        counted_miss = False
        # Take the entry and the store generation under the guard:
        # ``clear_prefix_cache`` mutates the store from other threads and
        # must not observe a half-read lookup. The generation lets the
        # caller detect a clear that landed between this plan and install.
        with self._media_entries_guard():
            entry = self._media_boundary_entries.get(digest)
            generation = getattr(self, "_media_store_generation", 0)
        if entry is not None:
            boundary = len(entry.token_ids)
            placeholder_ids = self._media_placeholder_token_ids()
            if (
                len(full_ids) > boundary
                and full_ids[:boundary] == entry.token_ids
                # The resumed suffix forwards with ``pixel_values=None``:
                # any placeholder token in the suffix means this prompt's
                # vision payload was re-expanded below the boundary (e.g.
                # the image re-sent on a later turn). Never resume those.
                and placeholder_ids
                and not any(token in placeholder_ids for token in full_ids[boundary:])
            ):
                # No hit is counted here: the caller installs the snapshot
                # after re-cloning it, and the hit (plus the LRU promotion)
                # only lands once that install actually succeeded.
                return ("resume", entry, boundary, generation, digest)
            # A stored candidate that fails the strict prefix or placeholder
            # check is a clean miss — never a trim or a partial resume. This
            # request's own boundary may still be storable below.
            self._media_boundary_misses += 1
            counted_miss = True
        marker_width = self._media_boundary_marker_width(request)
        if marker_width is None:
            if not counted_miss:
                self._media_boundary_misses += 1
            return None
        # The suffix is forwarded with ``pixel_values=None``: every vision
        # placeholder token must sit inside the prefix. The engine's
        # boundary semantics cannot guarantee that for all request shapes
        # (transient-message boundaries, dummy-user LCP fallbacks), so the
        # invariant is verified here against the model's placeholder ids —
        # and a model without resolvable placeholder ids never stores.
        placeholder_ids = self._media_placeholder_token_ids()
        if not placeholder_ids:
            if not counted_miss:
                self._media_boundary_misses += 1
            return None
        last_placeholder = max(
            (i for i, token in enumerate(full_ids) if token in placeholder_ids),
            default=-1,
        )
        raw = len(full_ids) - marker_width
        aligned = (raw // _MEDIA_BOUNDARY_ALIGN_TOKENS) * _MEDIA_BOUNDARY_ALIGN_TOKENS
        # Prefer the grid to remove recurrent-scan re-tiling drift. An
        # off-grid split re-tiles the tail after the boundary, with measured
        # last-ULP recurrent-state drift comparable to the GEMM batch-size
        # drift every warm resume carries (same argmax). Store and repeat
        # resumes use the same split, keeping
        # repeats deterministic. A strict grid gate would leave short
        # post-image questions, the most common shape, uncached.
        store_boundary: int | None = next(
            (
                candidate
                for candidate in (aligned, raw)
                if _MEDIA_BOUNDARY_MIN_TOKENS <= candidate < len(full_ids)
                and candidate > last_placeholder
            ),
            None,
        )
        if store_boundary is None:
            if not counted_miss:
                self._media_boundary_misses += 1
            return None
        return ("store", None, store_boundary, generation, digest)

    def _media_store(
        self,
        request: MLLMBatchRequest,
        cache: list[Any],
        input_ids: Any,
        boundary: int,
        rope_delta: Any,
        digest: Any = None,
        generation: int | None = None,
    ) -> MLLMMediaBoundaryEntry | None:
        """Snapshot the boundary state of a live media prefill.

        Called right after the ``[:boundary]`` prefix forward has been
        evaluated on the worker stream: clones the leaves (detached,
        capacity-bounded), records the MRoPE delta, and inserts the entry
        under the request's identity digest. Returns None when anything is
        uncloneable, over-budget, or the store was cleared mid-clone — the
        caller redoes the request as one cold full forward.
        ``generation`` is the store incarnation the PLAN captured before
        the prefix forward ran: a ``clear_prefix_cache`` landing between
        planning and this snapshot must republish nothing into the cleared
        store, so publication is rejected unless the incarnation still
        matches. Direct callers that omit it pin against the incarnation
        read at store time (tests, and the no-plan legacy path).
        """
        if digest is None:
            digest = self._media_identity_digest(request)
        if digest is None or rope_delta is None:
            return None
        if generation is None:
            # Pin the store incarnation before the (lock-free) clone: a
            # clear that lands while cloning must not be undone by this
            # publish.
            with self._media_entries_guard():
                generation = getattr(self, "_media_store_generation", 0)
        full_ids = [int(v) for v in input_ids.reshape(-1).tolist()]
        # Stale before allocating anything: the plan ran against a store
        # that has since been cleared — the split bought nothing reusable.
        if generation != getattr(self, "_media_store_generation", 0):
            return None
        # Pre-clone admission estimate: measure the live boundary state and
        # scale it by the clone's capacity ratio BEFORE materializing the
        # snapshot — an ineligible long-context request must not transiently
        # allocate the full clone only to be rejected as over-budget and
        # OOM the worker. The clone allocates at least
        # ``min_capacity_tokens`` of KV per layer, so the live footprint
        # scales by the capacity ratio; an underestimate only defers to the
        # authoritative post-clone checks below.
        live_bytes = _media_leaves_bytes(cache)
        if live_bytes is None:
            # An unmeasurable live leaf: the snapshot's footprint against
            # the shared ceiling cannot be known, so refuse the store —
            # the caller redoes the request as one cold full forward.
            return None
        budget = self._media_resolved_budget()
        min_capacity_tokens = (
            len(full_ids) + request.max_tokens + _MEDIA_SNAPSHOT_HEADROOM_TOKENS
        )
        capacity_ratio = max(1, -(-min_capacity_tokens // max(boundary, 1)))
        if budget <= 0 or live_bytes * capacity_ratio > budget:
            return None
        try:
            cloned = _media_clone_leaves(
                cache,
                min_capacity_tokens=len(full_ids)
                + request.max_tokens
                + _MEDIA_SNAPSHOT_HEADROOM_TOKENS,
            )
        except Exception:
            cloned = None
        if cloned is None:
            return None
        # Evaluated detached copy: the model owns the original and may keep
        # mutating or lazily extending it; a stale delta would make the
        # snapshot positionally invalid. Uncopyable deltas refuse the store.
        if isinstance(rope_delta, mx.array):
            delta: Any = mx.array(rope_delta)
        else:
            try:
                delta = copy.deepcopy(rope_delta)
            except Exception:
                return None
        try:
            mx.eval(delta)
        except Exception:
            return None
        leaves_bytes = _media_leaves_bytes(cloned)
        if leaves_bytes is None:
            # An unmeasurable leaf: the snapshot's footprint against the
            # shared ceiling cannot be known, so refuse the store — the
            # caller redoes the request as one cold full forward.
            return None
        # The leaves are not the whole snapshot: charge the stored delta
        # array and the retained Python token list too (a conservative 8
        # bytes per retained token id), or every entry's uncounted state
        # erodes the advertised shared ceiling.
        cache_bytes = (
            leaves_bytes
            + int(getattr(delta, "nbytes", 0) or 0)
            + 8 * len(full_ids[:boundary])
        )
        entry = MLLMMediaBoundaryEntry(
            token_ids=full_ids[:boundary],
            leaves=cloned,
            rope_delta=delta,
            cache_bytes=cache_bytes,
        )
        # Admission gate: an unresolved (non-positive) budget means media
        # caching is disabled, never unbounded — without a ceiling neither
        # the entry cap nor the budget enforcement can bound the store, and
        # a failed memory-limit discovery would let snapshots grow until
        # OOM. Fail closed: refuse the store and the caller redoes the
        # request as one cold full forward, like an uncloneable store. A
        # single entry larger than the whole resolved ceiling can likewise
        # never fit beside anything, so it is discarded too.
        budget = self._media_resolved_budget()
        if budget <= 0 or entry.cache_bytes > budget:
            return None
        # Replacing an existing entry for the same digest: drop the old
        # bytes first so the budget sees the net footprint. The generation
        # recheck shares the publish's critical section: a clear_prefix_cache
        # completing during the clone wins — this snapshot is discarded and
        # the caller rides the cold path.
        with self._media_entries_guard():
            if generation != getattr(self, "_media_store_generation", 0):
                return None
            self._media_boundary_entries.pop(digest, None)
            self._media_boundary_entries[digest] = entry
            self._media_boundary_stores += 1
        self._media_enforce_budget()
        return entry

    def _media_promote_entry(self, digest: Any) -> None:
        """LRU-promote ``digest`` after a verified resume.

        The store is an ``OrderedDict`` in production; plain-dict stand-ins
        simply skip the promotion. A concurrent ``clear_prefix_cache`` may
        drop the key between the guarded lookup and this promotion — a bare
        ``move_to_end`` would raise ``KeyError`` in the inference path.
        """
        with self._media_entries_guard():
            entries = self._media_boundary_entries
            move_to_end = getattr(entries, "move_to_end", None)
            if move_to_end is not None and digest in entries:
                move_to_end(digest)

    def _media_cold_redo(
        self,
        input_ids: Any,
        cache: list[Any],
        kwargs: dict[str, Any],
        chunked: bool = False,
    ) -> Any:
        """One cold full forward on a rebuilt fresh cache.

        The canonical fallback for any split that cannot serve the request:
        the cache is rebuilt through the same construction
        ``_process_prompts`` uses for a cold per-request cache — no other
        factory exists on this lane — and the dropped-mask equivalence the
        plan gates proved carries over to the redo.
        """
        from mlx_lm.models.cache import make_prompt_cache

        cache[:] = make_prompt_cache(self.language_model)
        if chunked:
            return self._chunked_media_lm_prefill(input_ids, cache, kwargs)
        return self.model(input_ids, cache=cache, **kwargs)

    def _media_cold_redo_steps(self, input_ids, cache, kwargs, chunked=False):
        if not chunked:
            return self._media_cold_redo(input_ids, cache, kwargs)

        from mlx_lm.models.cache import make_prompt_cache

        cache[:] = make_prompt_cache(self.language_model)
        return (
            yield from self._chunked_media_lm_prefill_steps(input_ids, cache, kwargs)
        )

    def _media_discard_boundary(
        self, request: MLLMBatchRequest, digest: Any = None
    ) -> None:
        """Drop this request's boundary snapshot after a failed request.

        The store publishes the boundary before the suffix forward and the
        decode run, so a failing or cancelled request would otherwise leave
        a reusable entry behind — the store contract says a request that
        never completes must never leave a boundary. Best effort: an
        unknown digest has nothing to drop. Callers that hold the plan's
        precomputed digest pass it: re-deriving the identity re-hashes the
        image files, and if a file changed between plan and failure the
        recomputed digest would target a different (or no) entry — the
        published snapshot must be dropped under the exact key it was
        stored under.
        """
        if digest is None:
            digest = self._media_identity_digest(request)
        if digest is None:
            return
        with self._media_entries_guard():
            # ``stores`` stays monotonic — it counts publishes, not live
            # entries; the gauges report the live footprint.
            removed = self._media_boundary_entries.pop(digest, None)
        if removed is not None:
            self._media_enforce_budget()

    def _exact_cache_footprint_bytes(self) -> int:
        """Current byte footprint of the text exact cache, best effort.

        The media store and the text exact cache share one engine-wide
        ceiling, so the media budget must charge for what the text cache
        already holds. A store that cannot be walked (exception under the
        text lock) is charged the WHOLE ceiling — fail closed, so no media
        admission can rely on unaccounted room.
        """
        cache = getattr(self, "_prefix_cache", None)
        if cache is None:
            return 0
        found = self._exact_entries(cache)
        if found is not None:
            lock, entries = found
            try:
                with lock:
                    return sum(
                        self._exact_entry_bytes(entry.prompt_cache)
                        for entry in list(entries.values())
                    )
            except Exception:
                return self._media_resolved_budget()
        if hasattr(cache, "_exact_cache"):
            # A present but un-introspectable store is charged the WHOLE
            # ceiling — fail closed, no media admission on unaccounted room.
            return self._media_resolved_budget()
        # The manager has no exact-entry store at all: the text side holds
        # nothing chargeable.
        return 0

    def _media_entries_guard(self) -> contextlib.AbstractContextManager:
        """Lock guarding the media store against cross-thread mutation.

        Legacy/bare generators predate the lock (``__new__``-built test
        stand-ins); they get a no-op guard. Lock order is always
        media → text: the media enforcement holds this guard while the
        coordinated eviction takes the text exact-cache lock, and the text
        budget takes the media guard only for its credit read before any
        text lock."""
        lock = getattr(self, "_media_boundary_lock", None)
        guard: contextlib.AbstractContextManager = (
            lock if lock is not None else contextlib.nullcontext()
        )
        return guard

    def _media_resolved_budget(self) -> int:
        """The engine-wide byte ceiling the media store shares with the text
        exact cache, resolved from the explicit setting, the text ceiling,
        or the memory-cache fraction (in that order)."""
        if self._media_boundary_max_bytes <= 0:
            self._media_boundary_max_bytes = int(
                getattr(self, "_prefix_cache_max_bytes", 0) or 0
            )
        if self._media_boundary_max_bytes <= 0:
            try:
                from .memory_cache import MemoryCacheConfig

                self._media_boundary_max_bytes = max(
                    0, int(MemoryCacheConfig().compute_memory_limit())
                )
            except Exception:
                self._media_boundary_max_bytes = 0
        return self._media_boundary_max_bytes

    def _media_enforce_budget(self) -> None:
        """Keep the media store inside the shared engine-wide byte budget.

        This is a **media-preferred** eviction order, not a global LRU
        across the two stores: media's own entries go first (oldest-first),
        then — only once one media entry remains — TEXT exact entries
        oldest-first (coordinated eviction), emptying the text store if
        needed. Media snapshots are the far larger objects (tens to
        hundreds of MiB vs KB-scale text entries), so shedding media first
        frees the ceiling fastest; a true global LRU would need comparable
        recency tracking across two independent stores for no measured
        benefit. No side admits a single entry larger than the whole
        ceiling (admission gate in ``_media_store``), so the surviving state
        — the media newest plus whatever text fits beside it — always fits
        the ceiling strictly; the one exception is a text store that cannot
        be inspected (charged the whole ceiling, impossible to evict), where
        the media side sheds everything rather than retain an entry that
        keeps the combined cache unverifiably over budget.
        """
        budget = self._media_resolved_budget()
        if budget <= 0:
            return
        with self._media_entries_guard():
            media_bytes = sum(
                entry.cache_bytes for entry in self._media_boundary_entries.values()
            )
            total = self._exact_cache_footprint_bytes() + media_bytes
            while len(self._media_boundary_entries) > 1 and total > budget:
                oldest = next(iter(self._media_boundary_entries))
                evicted = self._media_boundary_entries.pop(oldest)
                media_bytes -= evicted.cache_bytes
                total -= evicted.cache_bytes
                self._media_boundary_budget_evictions += 1
            if total > budget:
                # Own entries exhausted: reclaim room from the text side,
                # emptying it if needed — the media newest (admission-capped
                # at the ceiling) is the entry that survives the overage, so
                # the combined footprint fits the ceiling strictly.
                self._evict_text_exact_to_fit(budget - media_bytes, allow_empty=True)
                # Re-measure: an un-introspectable text store is charged the
                # whole ceiling yet cannot be evicted, so the shared hard
                # limit leaves the media side no verifiable room at all —
                # shed it entirely instead of retaining an entry that keeps
                # the combined cache unverifiably over budget.
                total = self._exact_cache_footprint_bytes() + media_bytes
                while total > budget and self._media_boundary_entries:
                    oldest = next(iter(self._media_boundary_entries))
                    evicted = self._media_boundary_entries.pop(oldest)
                    media_bytes -= evicted.cache_bytes
                    total -= evicted.cache_bytes
                    self._media_boundary_budget_evictions += 1

    def _media_mrope_save(self) -> None:
        """Capture the model's current MRoPE bookkeeping (sentinel-aware)."""
        lm = self.language_model
        self._media_mrope_saved = (
            hasattr(lm, "_position_ids"),
            getattr(lm, "_position_ids", _MEDIA_ROPE_MISSING),
            hasattr(lm, "_rope_deltas"),
            getattr(lm, "_rope_deltas", _MEDIA_ROPE_MISSING),
        )

    def _media_mrope_install(self, rope_delta: Any) -> None:
        """Install a boundary delta for the active request's decode."""
        if self._media_mrope_saved is None:
            self._media_mrope_save()
        # mlx stubs type child modules as ``Any | dict``; the attribute
        # writes below are the documented contract (sentinel-aware save
        # above, restore below).
        lm = cast("Any", self.language_model)
        lm._position_ids = None
        lm._rope_deltas = rope_delta

    def _media_mrope_restore(self) -> None:
        """Restore the model's prior MRoPE bookkeeping before the next prefill.

        The transaction spans the whole request: decode reads the installed
        delta from model state, so the saved values can only be restored
        once the request is done. ``_process_prompts`` calls this before its
        first forward, which covers success, error, and cancellation alike —
        an aborted media request never leaves its position state behind.
        """
        saved = getattr(self, "_media_mrope_saved", None)
        if saved is None:
            return
        self._media_mrope_saved = None
        # Same mlx-stub union as ``_media_mrope_install``: the writes below
        # are the restore half of the documented transaction.
        lm = cast("Any", self.language_model)
        _, position_ids, _, rope_deltas = saved
        # ``delattr`` (not ``lm.__dict__.pop``): nn.Module subclasses may not
        # keep a plain attribute in the instance ``__dict__``, but type-level
        # ``__delattr__`` removes it wherever ``__setattr__`` stored it.
        if position_ids is _MEDIA_ROPE_MISSING:
            try:
                delattr(lm, "_position_ids")
            except AttributeError:
                pass
        else:
            lm._position_ids = position_ids
        if rope_deltas is _MEDIA_ROPE_MISSING:
            try:
                delattr(lm, "_rope_deltas")
            except AttributeError:
                pass
        else:
            lm._rope_deltas = rope_deltas

    def get_media_prefix_stats(self) -> dict[str, Any]:
        # Snapshot under the store lock: stats are served off the worker
        # thread while the step executor inserts/evicts concurrently.
        with self._media_entries_guard():
            entries = list(self._media_boundary_entries.values())
            entry_count = len(self._media_boundary_entries)
        return {
            "hits": self._media_boundary_hits,
            "misses": self._media_boundary_misses,
            "stores": self._media_boundary_stores,
            "budget_evictions": self._media_boundary_budget_evictions,
            "entries": entry_count,
            "bytes": sum(entry.cache_bytes for entry in entries),
            "budget_bytes": self._media_boundary_max_bytes,
        }

    # -- recurrent-state checkpoints on exact snapshots -----------------------
    #
    # mlx-vlm's exact APC resumes a hybrid (GatedDeltaNet) prompt only at the
    # precise length a snapshot was stored at. The text lane already records
    # the recurrent state at prefill chunk boundaries and snaps a divergent
    # prompt to the newest checkpoint below the divergence
    # (``hybrid_state_checkpoints`` / ``memory_cache._snap_hybrid_trim``).
    # The MLLM lane owns its chunked text prefill, so it records the same
    # checkpoints there, attaches them to the snapshot mlx-vlm stores, and
    # scans mlx-vlm's in-memory entries for the longest resumable prefix when
    # the exact lookup falls short.

    @staticmethod
    def _resolve_exact_cache_entries() -> int:
        raw = os.environ.get("APC_EXACT_CACHE_ENTRIES")
        if raw is not None and raw.strip():
            try:
                return max(0, int(raw))
            except ValueError:
                logger.warning(
                    "APC_EXACT_CACHE_ENTRIES=%r is not an integer; using %d",
                    raw,
                    _MLLM_EXACT_CACHE_ENTRIES_DEFAULT,
                )
        return _MLLM_EXACT_CACHE_ENTRIES_DEFAULT

    def _configure_exact_cache_capacity(self, cache: Any) -> None:
        """Raise mlx-vlm's exact-entry LRU to the lane default and adopt the
        engine-wide prefix-cache byte budget for those entries.

        The larger entry count is only safe under a byte budget: when none
        can be computed (or the manager does not expose the store the budget
        walks), mlx-vlm's own capacity is kept unless the operator asked for
        a count explicitly via ``APC_EXACT_CACHE_ENTRIES``."""
        try:
            from .memory_cache import MemoryCacheConfig

            self._prefix_cache_max_bytes = max(
                0, int(MemoryCacheConfig().compute_memory_limit())
            )
        except Exception as exc:
            logger.warning("[mllm_apc] no byte budget for exact entries: %s", exc)
            self._prefix_cache_max_bytes = 0
        if self._exact_entries(cache) is None:
            logger.warning(
                "[mllm_apc] %s does not expose mlx-vlm's exact entry store; "
                "checkpoint resume and the byte budget are disabled",
                type(cache).__name__,
            )
        explicit = (os.environ.get("APC_EXACT_CACHE_ENTRIES") or "").strip()
        budgeted = self._prefix_cache_max_bytes > 0 and (
            self._exact_entries(cache) is not None
        )
        if not hasattr(cache, "_exact_cache_max"):
            logger.debug(
                "[mllm_apc] manager has no _exact_cache_max; keeping its default"
            )
            return
        if budgeted or explicit:
            cache._exact_cache_max = self._resolve_exact_cache_entries()
        logger.info(
            "MLLMBatchGenerator: exact prefix cache keeps up to %d entries within %.1f GB",
            int(cache._exact_cache_max),
            self._prefix_cache_max_bytes / (1 << 30),
        )

    @staticmethod
    def _exact_entries(cache: Any) -> tuple[Any, OrderedDict[Any, Any]] | None:
        """mlx-vlm's ``(lock, in-memory exact entries)``; None for other managers."""
        entries = getattr(cache, "_exact_cache", None)
        lock = getattr(cache, "lock", None)
        if not isinstance(entries, OrderedDict) or lock is None:
            return None
        return lock, entries

    @staticmethod
    def _find_exact_entry(
        entries: OrderedDict[Any, Any], token_ids: Any, extra_hash: int
    ) -> Any:
        wanted = tuple(int(t) for t in token_ids)
        for entry in entries.values():
            if (
                getattr(entry, "extra_hash", None) == extra_hash
                and tuple(getattr(entry, "token_ids", ())) == wanted
            ):
                return entry
        return None

    def _stored_entry_checkpoints(
        self, cache: Any, token_ids: Any, extra_hash: int
    ) -> list[Any] | None:
        """Checkpoint holders of the stored entry a warm hit was cloned from,
        so the resumed request keeps extending the same position set."""
        found = self._exact_entries(cache)
        if found is None:
            return None
        lock, entries = found
        with lock:
            entry = self._find_exact_entry(entries, token_ids, extra_hash)
            if entry is None:
                return None
            holders = collect_checkpoints(entry.prompt_cache)
        return holders if any(h is not None for h in holders) else None

    def _attach_stored_checkpoints(
        self,
        cache: Any,
        token_ids: Any,
        holders: list[Any] | None,
        *,
        extra_hash: int,
        prefix_len: int,
    ) -> None:
        """Hang the request's checkpoints on the snapshot mlx-vlm just cloned
        (its clone adapters build fresh cache objects, so the attribute does
        not survive the copy). Checkpoints past ``prefix_len`` are dropped."""
        if not holders or not any(h is not None for h in holders):
            return
        found = self._exact_entries(cache)
        if found is None:
            return
        lock, entries = found
        with lock:
            entry = self._find_exact_entry(entries, token_ids, extra_hash)
            if entry is None or len(entry.prompt_cache) != len(holders):
                return
            attach_checkpoints(entry.prompt_cache, holders, max_position=prefix_len)

    def _record_text_prefill_checkpoint(
        self, request: MLLMBatchRequest, cache: list[Any], position: int
    ) -> None:
        if (
            getattr(self, "_prefix_cache", None) is None
            or getattr(self, "_prefix_cache_mode", None) != "exact"
        ):
            return
        holders = request.hybrid_checkpoints
        if holders is None or len(holders) != len(cache):
            holders = [None] * len(cache)
        if record_checkpoints(cache, holders, position):
            request.hybrid_checkpoints = holders
            logger.debug(
                "[mllm_apc] request=%s recorded checkpoint position=%d",
                request.request_id[:12],
                position,
            )

    @staticmethod
    def _rewind_exact_entry(stored: list[Any], position: int) -> list[Any] | None:
        """Copy of a stored snapshot rewound to ``position``: KV layers trim
        their offset (mlx-vlm's own ``trim``), recurrent layers restore the
        checkpoint recorded there. None when any layer cannot be rewound."""
        try:
            from rapid_mlx.models.mlx_vlm_vendored.apc_adapters import (
                Capability,
                resolve_capability,
            )
        except ImportError:  # pragma: no cover - mlx-vlm absent
            return None
        out: list[Any] = []
        for layer in stored:
            if is_recurrent_layer(layer):
                restored = restore_recurrent_layer(layer, position)
                if restored is None:
                    return None
                out.append(restored)
                continue
            offset = int(getattr(layer, "offset", 0) or 0)
            trim = getattr(layer, "trim", None)
            if (
                resolve_capability(layer) != Capability.PAGEABLE
                or not callable(trim)
                or offset < position
            ):
                return None
            rewound = copy.copy(layer)
            if rewound.trim(offset - position) != offset - position:
                return None
            out.append(rewound)
        return out

    def _longest_shared_prefix(
        self, cache: Any, full_ids: list[int], extra_hash: int
    ) -> int:
        """Most leading tokens ``full_ids`` shares with any stored entry,
        capped one below the prompt length so a prefill suffix remains."""
        found = self._exact_entries(cache)
        if found is None:
            return 0
        lock, entries = found
        prompt = tuple(full_ids[:-1])
        best = 0
        with lock:
            for entry in entries.values():
                if getattr(entry, "extra_hash", None) != extra_hash:
                    continue
                stored = tuple(entry.token_ids)
                # Bisect on slice equality: the comparisons run in C, so a
                # long prompt costs a few passes rather than a Python loop.
                low, high = 0, min(len(prompt), len(stored))
                while low < high:
                    mid = (low + high + 1) // 2
                    if prompt[low:mid] == stored[low:mid]:
                        low = mid
                    else:
                        high = mid - 1
                best = max(best, low)
        return best

    def _snap_exact_text_prefix(
        self,
        cache: Any,
        full_ids: list[int],
        extra_hash: int,
        *,
        min_position: int,
    ) -> tuple[list[Any], int, list[Any] | None] | None:
        """Longest checkpoint-resumable prefix among mlx-vlm's stored entries.

        Returns ``(warm_cache, position, holders)`` for the entry whose newest
        checkpoint below its common prefix with ``full_ids`` is the furthest
        along (and beyond ``min_position``), or None.
        """
        found = self._exact_entries(cache)
        if found is None or len(full_ids) < 2:
            return None
        lock, entries = found
        max_len = len(full_ids) - 1
        best: tuple[int, Any, Any] | None = None
        with lock:
            for key, entry in entries.items():
                if getattr(entry, "extra_hash", None) != extra_hash:
                    continue
                stored_ids = entry.token_ids
                limit = min(len(stored_ids), max_len)
                if limit <= min_position:
                    continue
                if tuple(full_ids[:limit]) == tuple(stored_ids[:limit]):
                    lcp = limit
                else:
                    lcp = 0
                    for a, b in zip(full_ids, stored_ids):
                        if a != b:
                            break
                        lcp += 1
                    lcp = min(lcp, limit)
                if lcp <= min_position:
                    continue
                position = achievable_position(entry.prompt_cache, lcp)
                if position <= min_position or position > len(stored_ids):
                    continue
                if best is None or position > best[0]:
                    best = (position, key, entry)
            if best is None:
                return None
            position, key, entry = best
        rewound = self._rewind_exact_entry(entry.prompt_cache, position)
        if rewound is None:
            return None
        try:
            from rapid_mlx.models.mlx_vlm_vendored.apc_adapters import (
                clone_cache_entry,
            )
        except ImportError:  # pragma: no cover - mlx-vlm absent
            return None
        eval_targets: list[Any] = []
        warm: list[Any] = []
        try:
            for layer in rewound:
                cloned = clone_cache_entry(
                    layer,
                    min_capacity_tokens=len(full_ids) + 1,
                    eval_targets=eval_targets,
                )
                if cloned is None:
                    return None
                warm.append(cloned)
        except ModuleNotFoundError as exc:
            # See ``_media_clone_leaves``: the vendored adapter intentionally
            # keeps its array-copy helper on the pinned upstream runtime until
            # the producer cutover. Missing optional vision/APC dependencies
            # are a cache miss, not a request failure.
            if exc.name not in {"mlx_vlm", "mlx_vlm.apc"}:
                raise
            return None
        if eval_targets:
            mx.eval(eval_targets)
        holders = collect_checkpoints(rewound)
        # Promote only a snapshot that actually served: a candidate whose
        # rewind or clone failed must not keep displacing usable entries.
        with lock:
            served = entries.get(key)
            if served is not None and served is entry:
                entries.move_to_end(key)
                served.last_used = time.time()
        return (
            warm,
            position,
            (holders if any(h is not None for h in holders) else None),
        )

    @staticmethod
    def _exact_entry_bytes(stored: list[Any]) -> int:
        """Bytes held by one snapshot: its cache arrays plus the checkpoints
        riding on it. Checkpoint arrays are shared between entries recorded
        from the same prefill, so this double-charges them — deliberately
        conservative for a budget."""
        total = checkpoint_bytes(stored)
        for layer in stored:
            total += int(getattr(layer, "nbytes", 0) or 0)
        return total

    def _evict_text_exact_to_fit(
        self, allowance: int, cache: Any = None, allow_empty: bool = False
    ) -> tuple[int, int, int]:
        """Evict oldest text exact entries until their footprint fits
        ``allowance`` bytes. With ``allow_empty`` (the shared-ceiling
        enforcement paths) the store may empty completely — the combined
        text+media footprint must fit the ceiling strictly, and two
        individually admissible newest entries can still jointly exceed it.
        Without it the newest entry always survives. Returns
        ``(freed_bytes, evicted_count, retained_bytes)``.

        Shared eviction primitive for both stores on the one engine-wide
        ceiling: the text budget calls it with its own allowance, and a
        media insertion whose own entries are exhausted calls it to reclaim
        room from the text side (coordinated eviction)."""
        if cache is None:
            cache = getattr(self, "_prefix_cache", None)
        if cache is None:
            return 0, 0, 0
        found = self._exact_entries(cache)
        if found is None:
            return 0, 0, 0
        lock, entries = found
        freed = 0
        evicted = 0
        floor = 0 if allow_empty else 1
        with lock:
            sizes = {
                key: self._exact_entry_bytes(entry.prompt_cache)
                for key, entry in entries.items()
            }
            total = sum(sizes.values())
            while total > allowance and len(entries) > floor:
                key, _ = entries.popitem(last=False)
                size = sizes.pop(key, 0)
                total -= size
                freed += size
                evicted += 1
                stats = getattr(cache, "stats", None)
                if stats is not None and hasattr(stats, "evictions"):
                    stats.evictions += 1
        if evicted:
            self._prefix_cache_budget_evictions += evicted
            logger.info(
                "[mllm_apc] byte budget: evicted %d exact entr%s, %d MB retained of %d MB",
                evicted,
                "y" if evicted == 1 else "ies",
                total >> 20,
                allowance >> 20,
            )
        return freed, evicted, total

    def _drop_superseded_exact_entries(
        self, cache: Any, token_ids: list[int], extra_hash: int
    ) -> int:
        """Drop older turns of the conversation that was just stored.

        Every turn stores a full copy of the conversation so far, so without
        this a single long chat fills the store with near-duplicates of
        itself. The copies that stay are the newest one, the two turns before
        it (editing or retrying a recent message), and the shortest one, which
        is what a new chat with the same system prompt continues from. A
        prefix that another stored prompt also continues from stays as well.
        """
        found = self._exact_entries(cache)
        if found is None:
            return 0
        newest = tuple(token_ids)
        lock, entries = found
        with lock:
            peers = [
                (key, tuple(entry.token_ids))
                for key, entry in entries.items()
                if getattr(entry, "extra_hash", None) == extra_hash
            ]
            older = [
                (key, stored)
                for key, stored in peers
                if len(stored) < len(newest) and newest[: len(stored)] == stored
            ]
            others = [stored for _, stored in peers if newest[: len(stored)] != stored]
            older.sort(key=lambda item: len(item[1]))
            dropped = 0
            for key, stored in older[1:-2]:
                if any(other[: len(stored)] == stored for other in others):
                    continue
                del entries[key]
                dropped += 1
        if dropped:
            logger.debug("[mllm_apc] dropped %d superseded entries", dropped)
        return dropped

    def _enforce_exact_cache_budget(self, cache: Any) -> None:
        """Evict the oldest exact entries until the retained snapshots fit
        the prefix-cache byte budget.

        The media boundary store shares this ceiling and already credits the
        text footprint in its own enforcement, so symmetrically the text
        eviction credits the media bytes. When media entries hold room the
        text side may empty completely (``allow_empty``): two individually
        admissible newest entries can jointly exceed the ceiling, and the
        shared footprint must fit strictly — the surviving state is then the
        media newest, which the admission cap in ``_media_store`` bounds at
        the ceiling. With no media entries this is PR#2's text-only contract
        unchanged: the newest text entry always survives, even one that
        alone exceeds the budget (a lone oversize entry is preferred over
        store/evict churn every turn)."""
        max_bytes = int(getattr(self, "_prefix_cache_max_bytes", 0) or 0)
        if max_bytes <= 0:
            return
        with self._media_entries_guard():
            media_entries = list(getattr(self, "_media_boundary_entries", {}).values())
        media_bytes = sum(entry.cache_bytes for entry in media_entries)
        self._evict_text_exact_to_fit(
            max_bytes - media_bytes, cache, allow_empty=bool(media_entries)
        )

    def _exact_persistence_context(self) -> tuple[Any, set[int]] | None:
        """Resolve the text-only persistence guard; unknown media IDs fail closed."""
        from .models.mlx_vlm_vendored import apc

        cache = self._prefix_cache
        if (
            cache is None
            or self._prefix_cache_mode != "exact"
            or not self._prefix_cache_enabled
        ):
            logger.info("[cache_persist] vision lane: exact prefix cache is disabled")
            return None
        try:
            media_ids = apc.multimodal_token_ids_from_config(self.model.config)
        except (AttributeError, TypeError, ValueError):
            media_ids = set()
        if not media_ids:
            logger.info(
                "[cache_persist] vision lane: skipped %d entries: unresolved media token IDs",
                len(cache._exact_cache),
            )
            return None
        return cache, media_ids

    def _persistable_exact_entry(self, entry: Any, media_ids: set[int]) -> bool:
        from .models.mlx_vlm_vendored import apc

        if entry.extra_hash != self._prefix_cache_extra_hash:
            logger.info(
                "[cache_persist] vision lane: skipped 1 entry: foreign extra_hash"
            )
            return False
        if apc.prefix_contains_media_tokens(
            entry.token_ids, len(entry.token_ids), media_ids
        ):
            logger.info("[cache_persist] vision lane: skipped 1 entry: media tokens")
            return False
        return True

    def save_exact_prefix_cache_to_disk(
        self, cache_dir: str | Path, should_abort: Callable[[float], bool] | None = None
    ) -> bool:
        """Snapshot text-only exact APC entries during lifespan shutdown.

        Called on the scheduler's MLX step executor, never from the request path.
        Tensor serialization remains owned by the vendored exact_cache_v1 store.
        """
        from .memory_cache import (
            _first_write_bytes_per_sec,
            _free_disk_bytes,
            _resolve_persist_min_free_disk_bytes,
        )
        from .models.mlx_vlm_vendored import apc

        context = self._exact_persistence_context()
        if context is None:
            return False
        cache, media_ids = context
        target = Path(cache_dir)
        staging = Path(str(target) + ".new")
        old = Path(str(target) + ".old")
        shutil.rmtree(staging, ignore_errors=True)
        moved_old = False
        try:
            # Entries hold the token IDs and state of whole conversations, so
            # protect the folder before the first byte, regardless of umask.
            staging.mkdir(mode=0o700, parents=True)
            staging.chmod(0o700)
            store = apc.DiskBlockStore(staging)
            saved: list[int] = []
            skipped = 0
            try:
                with cache.lock:
                    entries = list(reversed(cache._exact_cache.items()))
                min_free = _resolve_persist_min_free_disk_bytes()
                rate = float(100 << 20)
                if should_abort is not None and entries:
                    rate = _first_write_bytes_per_sec(str(staging), rate, min_free)
                for key, entry in entries:
                    if not self._persistable_exact_entry(entry, media_ids):
                        continue
                    size = self._exact_entry_bytes(entry.prompt_cache)
                    free = _free_disk_bytes(str(staging)) if min_free > 0 else None
                    if (free is not None and free - size < min_free) or (
                        should_abort is not None and should_abort(size / rate)
                    ):
                        # An older turn is smaller and still spares most of
                        # the re-read, so keep looking.
                        skipped += 1
                        continue
                    started = time.monotonic()
                    if store.save_exact_cache(
                        key,
                        entry.token_ids,
                        entry.extra_hash,
                        entry.prompt_cache,
                        synchronous=True,
                    ):
                        saved.append(key)
                        rate = size / max(time.monotonic() - started, 1e-6)
            finally:
                store.close()
            if not saved:
                shutil.rmtree(staging)
                logger.info(
                    "[cache_persist] vision lane: no text-only exact prefix entries to persist"
                    " (%d did not fit the shutdown budget or the free disk space)",
                    skipped,
                )
                return False
            # This index also marks a complete (possibly deadline-limited) snapshot.
            index = staging / "index.json.tmp"
            index.write_text(json.dumps(saved))
            index.rename(staging / "index.json")
            shutil.rmtree(old, ignore_errors=True)
            if target.exists():
                target.rename(old)
                moved_old = True
            staging.rename(target)
            shutil.rmtree(old, ignore_errors=True)
            return True
        except Exception as exc:  # noqa: BLE001 — shutdown must complete
            logger.warning("[cache_persist] vision lane: snapshot save failed: %s", exc)
            shutil.rmtree(staging, ignore_errors=True)
            if moved_old:
                try:
                    old.rename(target)
                except OSError as rollback_exc:
                    logger.warning(
                        "[cache_persist] vision lane: snapshot rollback failed: %s",
                        rollback_exc,
                    )
            return False

    @staticmethod
    def _read_exact_snapshot_index(snapshot: Path) -> list[int] | None:
        """Return a snapshot's validated entry keys, or None when unusable."""
        index = snapshot / "index.json"
        if not index.is_file():
            return None
        try:
            keys = json.loads(index.read_text())
            if not isinstance(keys, list) or any(type(key) is not int for key in keys):
                raise ValueError("index must be a list of integers (excluding bool)")
        except (OSError, ValueError) as exc:
            logger.warning(
                "[cache_persist] vision lane: invalid snapshot index in %s: %s",
                snapshot,
                exc,
            )
            return None
        return keys

    def load_exact_prefix_cache_from_disk(self, cache_dir: str | Path) -> int:
        """Restore missing text-only entries on the scheduler's MLX step executor."""
        from .models.mlx_vlm_vendored import apc

        context = self._exact_persistence_context()
        if context is None:
            return 0
        cache, media_ids = context
        target = Path(cache_dir)
        loaded = 0
        try:
            # Use the first snapshot whose index validates: the committed one,
            # else a crash-left ``.new`` (complete once its index exists), else
            # the previous ``.old``. An invalid candidate never shadows a valid
            # one.
            keys = None
            for candidate in (
                target,
                Path(str(target) + ".new"),
                Path(str(target) + ".old"),
            ):
                keys = self._read_exact_snapshot_index(candidate)
                if keys is None:
                    continue
                if candidate != target:
                    shutil.rmtree(target, ignore_errors=True)
                    candidate.rename(target)
                break
            if keys is None:
                return 0
            store = apc.DiskBlockStore(target)
            try:
                # Prefer the newest disk entries within the remaining capacity, then
                # insert newest-last without evicting any already-live entry.
                restored: list[tuple[int, Any, int]] = []
                restored_bytes = 0

                def over_budget(pending_bytes: int) -> bool:
                    with self._media_entries_guard():
                        live_bytes = self._exact_cache_footprint_bytes() + sum(
                            media.cache_bytes
                            for media in getattr(
                                self, "_media_boundary_entries", {}
                            ).values()
                        )
                    projected = live_bytes + pending_bytes
                    return any(
                        budget > 0 and projected > budget
                        for budget in (
                            self._prefix_cache_max_bytes,
                            cache.memory_max_bytes,
                        )
                    )

                for key in keys:
                    with cache.lock:
                        if key in cache._exact_cache:
                            continue
                        if (
                            len(cache._exact_cache) + len(restored)
                            >= cache._exact_cache_max
                        ):
                            break
                    try:
                        # On-disk size gates the read; the decoded footprint
                        # gates insertion, so live entries are never evicted
                        # to make room for restored ones.
                        entry_bytes = store.exact_cache_bytes(key)
                        if over_budget(restored_bytes + entry_bytes):
                            continue
                        if cache._disk_min_free_ram_bytes > 0:
                            free_now = apc._free_ram_bytes()
                            if (
                                free_now is not None
                                and free_now
                                < cache._disk_min_free_ram_bytes + entry_bytes
                            ):
                                break
                        snapshot = store.load_exact_cache(key)
                        if snapshot is None:
                            continue
                        entry = apc.APCExactCacheEntry(*snapshot)
                        del snapshot
                        actual_bytes = max(
                            entry_bytes, self._exact_entry_bytes(entry.prompt_cache)
                        )
                        # The slot key must be the hash of the decoded prefix
                        # and salt; a mismatched index is a corrupt snapshot.
                        if (
                            apc._sequence_hash(
                                entry.token_ids, entry.extra_hash, cache.block_size
                            )
                            != key
                        ):
                            raise ValueError("snapshot key does not match its tokens")
                        if self._persistable_exact_entry(
                            entry, media_ids
                        ) and not over_budget(restored_bytes + actual_bytes):
                            restored.append((key, entry, actual_bytes))
                            restored_bytes += actual_bytes
                        del entry
                    except MemoryError:
                        raise
                    except Exception as exc:
                        logger.warning(
                            "[cache_persist] vision lane: skipped unreadable "
                            "snapshot entry: %s",
                            exc,
                        )
                for key, entry, entry_bytes in reversed(restored):
                    # Re-check against the live footprint (which now includes
                    # entries inserted so far) right before each insertion.
                    if over_budget(entry_bytes):
                        continue
                    with cache.lock:
                        # Never replace an entry that became live meanwhile.
                        if (
                            key in cache._exact_cache
                            or len(cache._exact_cache) >= cache._exact_cache_max
                        ):
                            continue
                        cache._exact_cache[key] = entry
                        loaded += 1
            finally:
                store.close()
            return loaded
        except OSError as exc:
            logger.warning("[cache_persist] vision lane: snapshot load failed: %s", exc)
            return loaded

    def get_prefix_cache_stats(self) -> dict[str, Any] | None:
        """Return the common prefix-cache counter shape for APIs/metrics."""
        cache = getattr(self, "_prefix_cache", None)
        if cache is None:
            return None
        snapshot = cache.stats_snapshot()
        return {
            "hits": self._prefix_cache_hits,
            "misses": self._prefix_cache_misses,
            "evictions": getattr(self, "_prefix_cache_evictions_offset", 0)
            + int(snapshot.get("evictions", 0)),
            "tokens_saved": self._prefix_cache_tokens_saved,
        }

    def clear_prefix_cache(self, *, reset_stats: bool = True) -> bool:
        """Drop reusable MLLM APC state while retaining model weights."""
        cache = getattr(self, "_prefix_cache", None)
        if cache is not None:
            if reset_stats:
                self._prefix_cache_evictions_offset = 0
            else:
                snapshot = cache.stats_snapshot()
                self._prefix_cache_evictions_offset = getattr(
                    self, "_prefix_cache_evictions_offset", 0
                ) + int(snapshot.get("evictions", 0))
            cache.clear()
        # Media boundary snapshots hold detached clones of KV state from this
        # same model instance: once the APC state is dropped they have no
        # reuse contract left, and pinning tens-to-hundreds of MiB against a
        # cleared budget is pure leak. Drop the entries unconditionally;
        # this runs even without a text-APC manager. ``getattr`` —
        # legacy/bare generators predate the media store. Counters follow
        # ``reset_stats`` like the text counters: zeroed on a stats reset,
        # preserved as lifetime totals otherwise.
        media_entries = getattr(self, "_media_boundary_entries", None)
        # True when any reusable state was actually held — a media-only
        # generator drops real MiB even without a text-APC manager.
        had_media = bool(media_entries)
        if media_entries is not None:
            with self._media_entries_guard():
                media_entries.clear()
                # Invalidate resumes planned against the pre-clear store:
                # an in-flight request re-checks this generation before it
                # installs a snapshot's leaves.
                self._media_store_generation = (
                    getattr(self, "_media_store_generation", 0) + 1
                )
            self._media_enforce_budget()
        if reset_stats:
            self._prefix_cache_hits = 0
            self._prefix_cache_misses = 0
            self._prefix_cache_tokens_saved = 0
            self._media_boundary_hits = 0
            self._media_boundary_misses = 0
            self._media_boundary_stores = 0
            self._media_boundary_budget_evictions = 0
        return cache is not None or had_media

    def close(self) -> None:
        """Release resources and reset wired limit."""
        close_requested = getattr(self, "_prefill_close_requested", None)
        if close_requested is not None:
            close_requested.set()
        lock = getattr(self, "_prefill_step_lock", None)
        if lock is not None and not lock.acquire(blocking=False):
            # Cancelling an asyncio waiter does not stop its executor worker.
            # Let that worker close the continuation after the current chunk,
            # without blocking shutdown or closing an executing generator.
            return
        try:
            self._close_resources()
        finally:
            if lock is not None:
                lock.release()

    def _close_resources(self) -> None:
        self._close_pending_prefill()
        if self._old_wired_limit is not None:
            # mlx-lm 0.31.3+ streams are thread-local. On shutdown the
            # owning worker thread may already be torn down, in which case
            # mx.synchronize raises "There is no Stream(gpu, N) in current
            # thread". The sync is best-effort here — pending ops complete
            # during process exit anyway, and the wired-limit reset still
            # needs to run to free reserved memory.
            try:
                mx.synchronize(self._stream)
            except RuntimeError as e:
                logger.debug(f"mx.synchronize skipped during close: {e}")
            mx.set_wired_limit(self._old_wired_limit)
            self._old_wired_limit = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def insert(
        self,
        requests: list[MLLMBatchRequest],
    ) -> list[int]:
        """
        Insert requests for batch processing.

        Args:
            requests: List of MLLMBatchRequest to process

        Returns:
            List of UIDs assigned to requests
        """
        uids = []
        for req in requests:
            req.uid = self.uid_counter
            self.uid_counter += 1
            self.unprocessed_requests.append(req)
            uids.append(req.uid)

        # Sort by estimated complexity (no images = simpler)
        self.unprocessed_requests = sorted(
            self.unprocessed_requests,
            key=lambda x: (
                0 if not x.images and not x.videos else 1,
                len(x.images or []) + len(x.videos or []),
            ),
        )

        logger.debug(f"Inserted {len(requests)} requests, UIDs: {uids}")
        return uids

    def _close_pending_prefill(self) -> None:
        pending = getattr(self, "_pending_prefill", None)
        self._pending_prefill = None
        if pending is not None:
            pending[1].close()

    def remove(self, uids: list[int]) -> None:
        """
        Remove requests from processing.

        Args:
            uids: List of UIDs to remove
        """
        uid_set = set(uids)
        pending = getattr(self, "_pending_prefill", None)
        if pending is not None and pending[0].uid in uid_set:
            self._close_pending_prefill()

        # Remove from active batch
        if self.active_batch is not None:
            keep_idx = [
                i for i, uid in enumerate(self.active_batch.uids) if uid not in uid_set
            ]
            if keep_idx:
                self.active_batch.filter(keep_idx)
            else:
                self.active_batch = None

        # Remove from unprocessed
        self.unprocessed_requests = [
            r for r in self.unprocessed_requests if r.uid not in uid_set
        ]

    def _preprocess_request(self, request: MLLMBatchRequest) -> None:
        """
        Preprocess a single MLLM request (vision encoding).

        This prepares the inputs by:
        1. Processing images/videos through the processor
        2. Tokenizing the prompt with image tokens
        3. Running vision encoder to get features

        Uses vision cache to skip processing for repeated images.

        Args:
            request: Request to preprocess
        """
        # Collect all images (including video frames)
        all_images = []

        # Registered community benchmarks feed an exact token-id workload so
        # every machine measures identical prefill work.  A decode-to-text and
        # re-tokenize round trip can change both length and IDs.  Text-only
        # MLLM requests therefore admit the same pre-tokenized contract as the
        # native text scheduler; media requests remain processor-owned.
        if isinstance(request.prompt, list):
            if request.images or request.videos:
                raise ClientRequestError(
                    "pre-tokenized prompts cannot be combined with media inputs"
                )
            if not request.prompt or any(
                type(token) is not int for token in request.prompt
            ):
                raise ClientRequestError(
                    "pre-tokenized prompts must contain at least one integer token"
                )
            request.input_ids = mx.array([request.prompt])
            request.pixel_values = None
            request.attention_mask = None
            request.image_grid_thw = None
            request.extra_kwargs = {}
            return

        tic = time.perf_counter()
        native_lfm3 = (
            getattr(getattr(self.model, "config", None), "model_type", None)
            == "lfm3_vl"
        )
        if not native_lfm3:
            from rapid_mlx.models.mlx_vlm_vendored.inputs import prepare_inputs
        if native_lfm3 and request.videos:
            raise ClientRequestError("Video is not supported by LFM3-VL")

        if request.images:
            from .models.mllm import FileSizeExceededError, process_image_input

            # Pre-PR: undecodable / unreachable image was logged at WARN
            # and silently dropped from ``all_images``, so the model
            # would caption a non-existent image and confidently
            # hallucinate ("a vibrant red jellyfish" for a 404'd URL).
            # Fail loud with a typed, bounded public diagnostic so the
            # scheduler cleans up the
            # request (finish_reason="error") instead of the generic
            # ``except Exception`` in _process_loop swallowing the
            # error and hanging the client.
            for img in request.images:
                try:
                    path = process_image_input(img)
                    all_images.append(path)
                except FileSizeExceededError as e:
                    raise ClientRequestError(f"Failed to process image: {e}") from e
                except (OSError, ValueError) as e:
                    raise ClientRequestError(
                        "Failed to process image: could not load the image; "
                        "check that its URL or encoded data is valid. Local "
                        "file paths are read only under RAPID_MLX_MEDIA_ROOT"
                    ) from e

        if request.videos:
            from .models.mllm import (
                DEFAULT_FPS,
                MAX_FRAMES,
                FileSizeExceededError,
                extract_video_frames_smart,
                process_video_input,
                save_frames_to_temp,
            )

            fps = request.video_fps if request.video_fps is not None else DEFAULT_FPS
            max_frames = (
                request.video_max_frames
                if request.video_max_frames is not None
                else MAX_FRAMES
            )

            for video in request.videos:
                try:
                    video_path = process_video_input(video)
                    frames = extract_video_frames_smart(
                        video_path,
                        fps=fps,
                        max_frames=max_frames,
                    )
                    frame_paths = save_frames_to_temp(frames)
                    all_images.extend(frame_paths)
                except FileSizeExceededError as e:
                    raise ClientRequestError(f"Failed to process video: {e}") from e
                except ClientRequestError:
                    # Already client-safe (e.g. a build without OpenCV).
                    raise
                except (OSError, ValueError) as e:
                    # Same rationale as the image branch above: silent
                    # drop hallucinates; the typed error lets the scheduler
                    # clean up the request without exposing decoder internals.
                    raise ClientRequestError(
                        "Failed to process video: could not load or decode the video; "
                        "check that its URL or encoded data is valid. Local "
                        "file paths are read only under RAPID_MLX_MEDIA_ROOT"
                    ) from e

        # Key this request's images into the vision-feature cache by content
        # hash (robust to the per-request temp-file paths ``all_images`` holds).
        # Consumed in ``_run_vision_encoding`` to let the model reuse projected
        # image features on a repeat (#1854). Content order is preserved, so
        # ``[a, b]`` and ``[b, a]`` get distinct keys.
        #
        # Digest/decode single-source invariant: every ``all_images`` entry
        # is a per-request temp file written exactly once by
        # ``process_image_input``/``process_video_input`` — a URL is
        # downloaded to a temp file, a base64 payload is saved to a temp
        # file, and an as-supplied local path is copied to a temp file
        # through an O_NOFOLLOW fd (``_resolve_local_media``). The original
        # artifact is never re-read afterwards: this hash and the
        # processor's decode (``prepare_inputs``) both open the same
        # immutable snapshot, so a mutable file/URL changing on disk
        # between hashing and decoding cannot key pixels of content B
        # under the digest of content A.
        if all_images and self._should_stamp_media_content_key():
            request.vision_feature_key = compute_images_hash(all_images)

        # Check pixel cache first
        cached_pixels = self.vision_cache.get_pixel_cache(all_images, request.prompt)
        if cached_pixels is not None:
            # Cache hit - use cached pixel values
            request.input_ids = cached_pixels.input_ids
            request.pixel_values = cached_pixels.pixel_values
            request.attention_mask = cached_pixels.attention_mask
            request.image_grid_thw = cached_pixels.image_grid_thw
            request.extra_kwargs = dict(cached_pixels.extra_kwargs)
            # The effective cap is part of the media digest identity.
            request.media_pixel_cap = int(cached_pixels.media_pixel_cap or 0)
            request.chunked_media_prefill = self._media_prefill_static_chunkable(
                request, attention_mask=request.attention_mask
            )

            logger.debug(
                f"Pixel cache HIT for request {request.request_id}: "
                f"saved {cached_pixels.processing_time:.2f}s"
            )
            return

        # Cache miss - process images
        # Get model config
        model_config = getattr(self.model, "config", None)
        image_token_index = (
            getattr(model_config, "image_token_index", None) if model_config else None
        )

        # F-063: extreme-aspect-ratio guard.
        #
        # When an image has ``min(w, h) <= 2`` (e.g. 1x10000, 10000x1,
        # 2x2, 1x100), the Qwen3-VL patch-tokenizer (patch_size=14)
        # rounds the short dimension to 0 patches and emits an empty
        # vision-token sequence. The language model then has nothing
        # to attend to and silently hallucinates a generic reply, so
        # the HTTP response is ``200 OK`` with content like "The image
        # is a solid green color" — indistinguishable from a real
        # answer to the caller.
        #
        # mlx_vlm's own ``smart_resize`` only rejects extreme aspect
        # ratios (``abs ratio > 200``), which catches 1x500 / 2x500
        # but lets 1x100 / 2x2 / 3x2 sail through.
        #
        # Pre-filter with PIL here so the request fails fast with a
        # canonical ``Failed to process image: image too small …``
        # ``ClientRequestError``. Its explicit type tells the scheduler and
        # route that this bounded diagnostic may cross the F-131 boundary.
        if all_images:
            from PIL import Image as _PILImage

            _MIN_DIM = 3  # patches collapse to zero below this
            for _img_path in all_images:
                try:
                    with _PILImage.open(_img_path) as _im:
                        _w, _h = _im.size
                except Exception:
                    # Decode failures are handled by the prepare_inputs
                    # try/except below; don't double-report here.
                    continue
                if min(_w, _h) < _MIN_DIM:
                    raise ClientRequestError(
                        f"Failed to process image: image too small "
                        f"(min dimension must be >= {_MIN_DIM}, "
                        f"got {_w}x{_h})"
                    )

        # Prepare inputs using mlx_vlm.
        #
        # mlx_vlm's ``prepare_inputs`` opens each saved image via PIL,
        # which raises ``OSError`` ("broken data stream when reading
        # image file"), ``UnidentifiedImageError``, or
        # ``ValueError("Failed to load image from <path>: cannot
        # identify image file ...")`` for corrupted / unsupported
        # payloads (e.g. mangled-IDAT PNGs, ``data:image/png;base64,``
        # of "Hello World", SVG-as-PNG, etc.).
        #
        # Pre-fix:
        #   - ``OSError`` escaped the narrow ``except (ValueError,
        #     RuntimeError)`` in ``MLLMScheduler._step_no_queue`` and
        #     reached the broad ``except Exception`` in
        #     ``MLLMScheduler._process_loop``, which logged + retried
        #     the same broken request forever (F-061: 10 KB image →
        #     pegged MLLM worker, easy single-request CPU DoS).
        #   - ``ValueError("Failed to load image …")`` WAS caught by
        #     ``_step_no_queue`` but the client-error matcher only
        #     looked for ``"Failed to process image"`` — the request
        #     was filed as a server error (``finish_reason="length"``,
        #     ``error=None``), producing a silent ``200 OK`` with
        #     ``content=null`` and ``prompt_tokens=0`` (F-062).
        #
        # Normalize every image-decode failure to the canonical
        # ``Failed to process image: …`` ``ClientRequestError`` so:
        #   * ``_step_no_queue``'s ``except (ValueError, RuntimeError)``
        #     catches it (no infinite retry),
        #   * its explicit type produces a clean public ``error`` field, and
        #   * ``routes/chat.py`` / ``routes/anthropic.py`` /
        #     ``routes/responses.py`` map the marker to HTTP 400 with
        #     an actionable message.
        # Catch the *narrow* set of exception types that PIL / mlx_vlm
        # raise for bad image bytes — ``OSError`` (PIL "broken data
        # stream when reading image file"), ``PIL.UnidentifiedImageError``
        # (a subclass of ``OSError``), and ``ValueError`` ("Failed to
        # load image from …"). Internal bugs in the processor /
        # tokenizer / MLX runtime (``AttributeError`` / ``TypeError`` /
        # ``RuntimeError`` / arbitrary ``Exception``) MUST keep
        # propagating as server errors so the caller sees HTTP 500
        # instead of a misleading HTTP 400 "Failed to process image".
        pixel_cap = _effective_vision_pixel_cap(
            getattr(self.model, "config", None),
            self.processor,
            self.vision_prefill_token_budget,
            len(all_images),
            self.vision_min_pixels,
            self.vision_max_pixels,
        )

        patch_unit = _vision_patch_unit(
            getattr(self.model, "config", None), self.processor
        )
        try:
            for _ in range(2):
                if native_lfm3:
                    from contextlib import ExitStack

                    from PIL import Image

                    with ExitStack() as stack:
                        images = [
                            stack.enter_context(Image.open(path)) for path in all_images
                        ]
                        inputs = self.processor.prepare_inputs(
                            request.prompt,
                            images,
                            min_pixels=self.vision_min_pixels or 65_536,
                            max_pixels=pixel_cap or None,
                        )
                else:
                    with _temporary_vision_pixel_bounds(
                        self.processor,
                        self.vision_min_pixels,
                        pixel_cap,
                    ):
                        inputs = prepare_inputs(
                            self.processor,
                            images=all_images if all_images else None,
                            prompts=request.prompt,
                            image_token_index=image_token_index,
                        )
                request.chunked_media_prefill = self._media_prefill_static_chunkable(
                    request,
                    attention_mask=inputs.get("attention_mask"),
                    extra_kwargs={
                        k: v
                        for k, v in inputs.items()
                        if k
                        not in (
                            "input_ids",
                            "pixel_values",
                            "attention_mask",
                            "image_grid_thw",
                        )
                    },
                )
                token_count = self._media_budget_token_count(
                    inputs.get("input_ids"), request.chunked_media_prefill
                )
                reduced_cap = _reduced_vision_pixel_cap(
                    pixel_cap, self.vision_prefill_token_budget, token_count, patch_unit
                )
                if reduced_cap is None:
                    break
                pixel_cap = reduced_cap
            if isinstance(token_count, int) and (
                token_count > self.vision_prefill_token_budget
            ):
                logger.warning(
                    "Vision request %s remained over its %d-token budget after "
                    "automatic downscaling",
                    request.request_id,
                    self.vision_prefill_token_budget,
                )
        except (OSError, ValueError) as e:
            # Do not reflect decoder text: PIL / mlx-vlm messages can contain
            # server-side temporary paths. Keep the public diagnostic useful
            # and bounded while preserving the original exception as cause for
            # logs and observability.
            raise ClientRequestError(
                "Failed to process image: image data could not be decoded; "
                "use a valid PNG, JPEG, GIF, or WebP image"
            ) from e

        request.input_ids = inputs.get("input_ids")
        request.pixel_values = inputs.get("pixel_values")
        request.attention_mask = inputs.get("attention_mask")
        # Identity-relevant geometry: the media digest keys on the cap this
        # request's pixels were actually produced under, not just the
        # configured bounds (which fold a per-request auto ceiling and the
        # budget-driven reductions above).
        request.media_pixel_cap = int(pixel_cap or 0)

        # Extract extra kwargs
        request.extra_kwargs = {
            k: v
            for k, v in inputs.items()
            if k not in ["input_ids", "pixel_values", "attention_mask"]
        }
        request.image_grid_thw = request.extra_kwargs.pop("image_grid_thw", None)

        processing_time = time.perf_counter() - tic

        # Store in pixel cache for future reuse
        if all_images and request.pixel_values is not None:
            self.vision_cache.set_pixel_cache(
                images=all_images,
                prompt=request.prompt,
                pixel_values=request.pixel_values,
                input_ids=request.input_ids,
                attention_mask=request.attention_mask,
                image_grid_thw=request.image_grid_thw,
                extra_kwargs=request.extra_kwargs,
                processing_time=processing_time,
                media_pixel_cap=request.media_pixel_cap,
            )

        self._stats.num_images_processed += len(all_images)
        self._stats.vision_encoding_time += processing_time

        logger.debug(
            f"Preprocessed request {request.request_id}: "
            f"{len(all_images)} images, {request.input_ids.size if request.input_ids is not None else 0} tokens "
            f"({processing_time:.2f}s)"
        )

    def _media_forward(self, request, input_ids, cache, kwargs, chunked=False) -> Any:
        return self._drain_media_steps(
            self._media_forward_steps(request, input_ids, cache, kwargs, chunked)
        )

    def _media_forward_steps(
        self,
        request: MLLMBatchRequest,
        input_ids: Any,
        cache: list[Any],
        kwargs: dict[str, Any],
        chunked: bool = False,
    ) -> Generator[None, None, Any]:
        """The media single forward, with boundary store/resume when eligible.

        Cold path (plan None): exactly the historical single forward. Store
        path: run the prefix ``[:boundary]`` forward with full vision inputs,
        snapshot the boundary (clone + delta), then run the suffix with
        ``pixel_values=None`` and the recorded delta — the spike-proven
        partition. Resume path: replace the fresh cache with a detached
        re-clone of the stored boundary, install its delta, and forward only
        the strict suffix. Any failure above the plan gates falls back to the
        cold forward.
        """
        plan = self._media_boundary_plan(request, input_ids, cache)
        if plan is None:
            if chunked:
                return (
                    yield from self._chunked_media_lm_prefill_steps(
                        input_ids, cache, kwargs
                    )
                )
            return self.model(input_ids, cache=cache, **kwargs)
        action, entry, boundary, generation, digest = plan
        full_ids = [int(v) for v in input_ids.reshape(-1).tolist()]
        if action == "resume":
            try:
                # Re-clone the STORED boundary leaves — the live cache is a
                # fresh empty one; cloning it would install empty state.
                cloned = _media_clone_leaves(
                    entry.leaves,
                    min_capacity_tokens=len(full_ids)
                    + request.max_tokens
                    + _MEDIA_SNAPSHOT_HEADROOM_TOKENS,
                )
            except Exception:
                cloned = None
            if cloned is None or entry.rope_delta is None:
                # The plan verified the prefix, but the detached re-clone
                # failed — degrade to a counted cold miss instead of an
                # impossible resume.
                self._media_boundary_misses += 1
                if chunked:
                    return (
                        yield from self._chunked_media_lm_prefill_steps(
                            input_ids, cache, kwargs
                        )
                    )
                return self.model(input_ids, cache=cache, **kwargs)
            # Validate the generation and install the snapshot in one
            # critical section: a clear_prefix_cache landing between the
            # plan and here must not have its emptied store revived by a
            # half-finished resume.
            with self._media_entries_guard():
                stale = generation != getattr(self, "_media_store_generation", 0)
                if not stale:
                    cache[:] = cloned
            if stale:
                self._media_boundary_misses += 1
                if chunked:
                    return (
                        yield from self._chunked_media_lm_prefill_steps(
                            input_ids, cache, kwargs
                        )
                    )
                return self.model(input_ids, cache=cache, **kwargs)
            try:
                self._media_mrope_install(entry.rope_delta)
                output = yield from self._media_chunked_suffix_forward_steps(
                    input_ids[:, boundary:], cache, entry.rope_delta, chunked
                )
            except _MediaSplitUnsupportedError:
                # The installed snapshot is fine but the suffix path is not
                # usable: restore, count the miss, and redo the request as
                # one cold full forward on a rebuilt fresh cache.
                self._media_mrope_restore()
                self._media_boundary_misses += 1
                return (
                    yield from self._media_cold_redo_steps(
                        input_ids, cache, kwargs, chunked
                    )
                )
            except BaseException:
                # The installed delta is model-global state: a failing
                # or cancelled suffix forward must not leave it behind for
                # the next request's prefill.
                self._media_mrope_restore()
                raise
            # The resume served the request: only now is this a counted,
            # promoted hit — frequently resumed media must not be evicted
            # ahead of colder entries (LRU, not FIFO).
            self._media_boundary_hits += 1
            self._media_promote_entry(digest)
            request.cached_tokens = boundary
            return output
        # Store path: prefix forward with the full vision kwargs (the plan
        # gate proved every placeholder lies inside the prefix and the
        # mask is droppable), then the suffix cold. The mask is dropped,
        # not re-sliced: a full-length mask beside boundary-length ids
        # would be misaligned (models slice the LAST n tokens), and the
        # droppable contract proves dropping equals the single forward.
        prefix_kwargs = {k: v for k, v in kwargs.items() if k != "attention_mask"}
        published = False
        self._media_mrope_save()
        try:
            if chunked and boundary > self._media_prefill_chunk_tokens():
                yield from self._chunked_media_lm_prefill_steps(
                    input_ids[:, :boundary], cache, prefix_kwargs
                )
            else:
                self.model(input_ids[:, :boundary], cache=cache, **prefix_kwargs)
            rope_delta = getattr(self.language_model, "_rope_deltas", None)
            mx.eval([c.state for c in cache])
            stored = self._media_store(
                request,
                cache,
                input_ids,
                boundary,
                rope_delta,
                digest=digest,
                generation=generation,
            )
            if stored is None:
                # The snapshot was refused (no delta, uncloneable leaves,
                # over budget): the split bought nothing reusable, so the
                # request rides the canonical cold path. Restore the
                # model-global state the prefix forward mutated, then redo
                # the unsplit forward — exactly the cold path a failed
                # plan gate takes.
                self._media_boundary_misses += 1
                self._media_mrope_restore()
                return (
                    yield from self._media_cold_redo_steps(
                        input_ids, cache, prefix_kwargs, chunked
                    )
                )
            published = True
            # Snapshot published: continue the suffix on the same live cache
            # with the delta this forward already installed on the model.
            return (
                yield from self._media_chunked_suffix_forward_steps(
                    input_ids[:, boundary:], cache, rope_delta, chunked
                )
            )
        except _MediaSplitUnsupportedError:
            # The suffix path the probes picked cannot serve this request.
            # Restore, discard the published boundary, and redo cold — the
            # published snapshot is worthless without a usable suffix.
            self._media_mrope_restore()
            if published:
                self._media_discard_boundary(request, digest=digest)
            self._media_boundary_misses += 1
            return (
                yield from self._media_cold_redo_steps(
                    input_ids, cache, prefix_kwargs, chunked
                )
            )
        except BaseException:
            # Same model-global-state contract: the save transaction spans
            # the whole request, so a failing or cancelled store/suffix forward
            # restores the prior state before the exception propagates.
            self._media_mrope_restore()
            # A boundary published by this invocation must not survive a
            # failed request.  If the prefix failed before publication, keep
            # any older valid entry for the same media identity intact.
            if published:
                self._media_discard_boundary(request, digest=digest)
            raise

    def _run_vision_encoding(
        self, request: MLLMBatchRequest, cache: list[Any] | None = None
    ) -> mx.array:
        steps = self._vision_encoding_steps(request, cache)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return cast(mx.array, done.value)

    def _vision_encoding_steps(
        self, request: MLLMBatchRequest, cache: list[Any] | None = None
    ) -> Generator[None, None, mx.array]:
        """
        Run the initial VLM forward pass to encode vision and get first logits.

        This runs the full VLM model (vision + language) on the prompt,
        which encodes the images and fills the provided KV cache. For a
        long text-only prompt with a cache, the prefill is done in bounded
        chunks (prefix → cache, last token → logits) to cap activation and
        logits memory; see the inline note for the rationale (#1187, B).

        Args:
            request: Preprocessed request with input_ids and pixel_values
            cache: KV cache list for the language model. If provided, the
                   language model writes its KV state directly into this cache
                   during the forward pass.

        Returns:
            Logits from the forward pass. Chunked text and qualified ordinary
            Gemma4 prefills return the last position (``[1, 1, vocab]``).
            Other single forwards retain the full sequence. Callers sample
            ``[:, -1, :]`` either way.
        """
        # Build model call kwargs.
        #
        # ``pixel_values`` must be passed *even when None* — some mlx-vlm
        # model classes (notably ``Gemma3ForConditionalGeneration``)
        # declare it as a required positional kwarg in ``__call__``, so
        # omitting it raises ``TypeError: missing 1 required positional
        # argument: 'pixel_values'`` for every text-only request. The
        # inner ``get_input_embeddings`` already handles ``None`` (text
        # path skips the vision tower); the signature is just stricter
        # than the implementation. Other vision families
        # (Gemma3n / Qwen3-VL / LLaVA) keep working unchanged because
        # their signatures already mark ``pixel_values`` Optional.
        kwargs = dict(request.extra_kwargs)
        kwargs["pixel_values"] = request.pixel_values
        if request.attention_mask is not None:
            kwargs["attention_mask"] = request.attention_mask
        if request.image_grid_thw is not None:
            kwargs["image_grid_thw"] = request.image_grid_thw

        # Reuse projected image features across requests with the same image
        # (#1854). ``get_input_embeddings`` looks up ``vision_cache[_image_key]``
        # and, on a hit, scatters the cached ``vision_tower + embed_vision``
        # output instead of re-running the vision encoder — the ~0.3-0.4s that
        # made rapid's vision TTFT 2.4x stock mlx-vlm on a repeated image. Only
        # set when the model honours the contract (see ``__init__``) and the
        # request actually carries images; text-only prefill and the chunked
        # path (``pixel_values=None``) never see these kwargs. The features are
        # dependent on resize geometry, which can depend on prompt length, so
        # the key combines image content and effective geometry. ``getattr``
        # keeps this callable on the minimally-constructed generators built via
        # ``__new__`` (which set only model / language_model / prefill_step_size).
        feature_cache = getattr(self, "_vision_feature_cache", None)
        feature_key = (
            self._vision_feature_cache_key(request)
            if feature_cache is not None and request.pixel_values is not None
            else None
        )
        if (
            feature_cache is not None
            and request.pixel_values is not None
            and feature_key is not None
        ):
            kwargs["vision_cache"] = feature_cache
            kwargs["_image_key"] = feature_key

        # Run the VLM forward pass with cache.
        # The VLM passes cache= through to self.language_model(),
        # so the language model writes KV state directly into our cache.
        input_ids = request.input_ids
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]

        # Long text-only prompts (issue #1187, Problem B) are prefilled in
        # bounded chunks — the same shape mlx-lm's own text lane uses
        # (``PromptProcessingBatch.prompt``: forward each chunk, eval only the
        # cache state, ``clear_cache``, advance). Two things blow up when the
        # whole prompt goes through a single forward instead:
        #
        #   1. Activations for every prompt position are live at once. A
        #      gemma-4-26b prefill of a ~20k-token prompt (a "test" message
        #      expanded by a large Hermes tool schema) peaks at ~20 GB of
        #      transient activation — enough to max out the reporter's 48 GB
        #      M4 Max. Chunking at 2048 bounds this to ~3 GB (measured 35.2 GB
        #      → 18.4 GB peak, and ~2x faster because nothing giant is
        #      materialized).
        #   2. The language model projects logits over *every* position
        #      (``logits_from_hidden`` → ``[1, seqlen, vocab]``, vocab 262144).
        #      Only the last row is sampled, so the chunked prefix forwards
        #      eval just the cache state (mlx prunes the unused ``lm_head``
        #      projection) and a final single-token forward produces the
        #      ``[1, 1, vocab]`` logits we actually use.
        #
        # The last token attends to the whole prefix through the cache, so the
        # sampled token matches the single forward (verified end-to-end: same
        # argmax on a 20k-token gemma-4 prompt); it is not bit-identical
        # because splitting the attention reductions can reorder float ops.
        # This branch handles text-only requests. Qualified image requests
        # merge vision features once and chunk their language prefill below.
        # The split also needs a real KV cache to carry prefix state across
        # forwards; unit-test call sites pass ``cache=None`` and keep the
        # single forward, which is the only correct behavior there.
        #
        # ``extra_kwargs`` gates the chunked path: current text-only
        # ``mlx_vlm.prepare_inputs`` returns only ``input_ids`` (+ a one-row,
        # all-valid ``attention_mask``), but if some processor ever emits
        # sequence-aligned kwargs (e.g. ``token_type_ids``) we cannot silently
        # drop or mis-slice them across chunks — fall back to the single
        # forward, which forwards ``kwargs`` intact. ``attention_mask`` is a
        # *separate* request field (``_preprocess_request`` excludes it from
        # ``extra_kwargs``), and the chunked forwards do not carry it — so it
        # is only droppable when it carries no information (absent or all
        # positions attended). ``_attention_mask_is_droppable`` enforces that:
        # a partial mask (padding, or a reused shorter valid span) keeps the
        # single forward that passes the mask through intact, instead of
        # silently changing attention semantics. For the current caller the
        # mask is always all-valid (``_process_prompts`` runs one un-padded
        # request per call with its own cache), matching mlx-lm's own text
        # prefill, which passes no mask and relies on the causal mask.
        #
        # ``chunk`` is the prefill step; only prompts *longer* than one chunk
        # take the chunked path. Short/ordinary prompts keep a single forward,
        # with the qualified last-position reduction below and no extra
        # ``mx.eval``/``mx.clear_cache`` barrier. Chunking only engages once
        # the un-chunked activations +
        # full-sequence logits would actually spike memory (long contexts).
        chunk = effective_mllm_prefill_chunk(self.prefill_step_size)
        is_text_only = _is_text_only_request(request)
        no_extra_kwargs = not request.extra_kwargs
        prompt_length = input_ids.shape[1]
        # Media retains its own admission and chunking policy. The text guard
        # cannot infer the media forward's workspace from text chunkability.
        memory_guard = (
            getattr(self, "_prefill_memory_guard", None) if is_text_only else None
        )
        snapshot_at = request.prefix_boundary
        if (
            snapshot_at <= 0
            and is_text_only
            and cache is not None
            and prompt_length > 1
            and getattr(self, "_prefix_cache", None) is not None
            and getattr(self, "_prefix_cache_mode", None) == "exact"
            and request.cache_persist
            and len(request.full_prompt_token_ids)
            == request.cached_tokens + prompt_length
            and _cache_has_non_trimmable(cache)
        ):
            # No message boundary (raw prompts). A non-trimmable cache cannot
            # trim an exact full-prompt hit by one token, so capture the
            # prompt at N-1 -- the text scheduler's rule: an identical repeat
            # or a prompt extending this one resumes as an exact-prefix hit.
            snapshot_at = request.cached_tokens + prompt_length - 1
        boundary = snapshot_at - request.cached_tokens
        if (
            is_text_only
            and cache is not None
            and _cache_has_non_trimmable(cache)
            and skip_prefix_boundary(
                self.model,
                prompt_length,
                batch=getattr(self, "_prefix_boundary_batch", 1),
            )
        ):
            boundary = 0
        needs_split = (
            prompt_length > chunk
            or 0 < boundary < prompt_length
            or request.shared_prefix_store_at > request.cached_tokens
        )
        chunkable = (
            cache is not None
            and (memory_guard is not None or needs_split)
            and is_text_only
            and no_extra_kwargs
            and _attention_mask_is_droppable(request.attention_mask)
        )
        if memory_guard is not None:
            chunk = memory_guard(
                prompt_length + request.cached_tokens,
                request.max_tokens,
                chunk,
                chunkable=chunkable,
                cached_tokens=request.cached_tokens,
                reclaim=lambda: self.clear_prefix_cache(reset_stats=False),
                idle=(
                    getattr(self, "completion_batch_size", 0) == 1
                    and not getattr(self, "active_batch", None)
                ),
            )
        if cache is not None and chunkable and (needs_split or prompt_length > chunk):
            # Positional correctness across chunks rests on the model deriving
            # RoPE positions from the *cache offset*, not from each chunk's
            # local length. This is the same contract every autoregressive
            # decode step relies on (a decode step is a 1-token forward whose
            # position is ``cache.offset``), and the one mlx-vlm's own chunked
            # prefill uses — e.g. Qwen3-VL computes ``arange(L) + cache_offset``
            # for each text-only chunk, and Gemma3/4 read the rotating-cache
            # offset. A model that ignored the offset for L>1 forwards could not
            # decode token 2 correctly either, so honoring it is universal for
            # any working model; the numerical-equivalence test locks this in.
            prefix = input_ids[:, :-1]
            prefix_len = prefix.shape[1]
            if not 0 < boundary <= prefix_len:
                boundary = 0
            shared = request.shared_prefix_store_at - request.cached_tokens
            if not 0 < shared <= prefix_len or shared == boundary:
                shared = 0
            pos = 0
            while pos < prefix_len:
                if memory_guard is not None:
                    selected = memory_guard(
                        prompt_length + request.cached_tokens,
                        request.max_tokens,
                        chunk,
                        chunkable=True,
                        adaptive_only=True,
                    )
                    if selected < chunk:
                        logger.info(
                            "[adaptive_prefill] MLLM chunk %d -> %d tokens prompt=%d",
                            chunk,
                            selected,
                            prompt_length + request.cached_tokens,
                        )
                    chunk = min(chunk, selected)
                n = min(chunk, prefix_len - pos)
                if pos < boundary < pos + n:
                    n = boundary - pos
                if pos < shared < pos + n:
                    n = shared - pos
                # No pixel_values (text-only); pass None explicitly because
                # some mlx-vlm classes (Gemma3/Gemma4) declare it a required
                # positional kwarg even for the text path (see note above).
                self.model(prefix[:, pos : pos + n], cache=cache, pixel_values=None)
                # Materialize only the KV writes, then drop transient buffers
                # before the next chunk — the barrier that bounds peak memory.
                mx.eval([c.state for c in cache])
                mx.clear_cache()
                pos += n
                self._record_text_prefill_checkpoint(
                    request, cache, request.cached_tokens + pos
                )
                if pos == boundary:
                    self._store_exact_text_prefix(
                        request,
                        cache,
                        prefix_len=snapshot_at,
                    )
                if pos == shared:
                    self._store_exact_text_prefix(
                        request,
                        cache,
                        prefix_len=request.shared_prefix_store_at,
                    )
                # Short prompts may split only to store a cache boundary.
                # Keep those forwards in one executor turn; only genuinely
                # long uncached work needs to give a peer scheduling time.
                if prompt_length > chunk:
                    yield
            output = self.model(input_ids[:, -1:], cache=cache, pixel_values=None)
        elif (
            getattr(self, "_is_gemma4_unified_vlm", False)
            and request.pixel_values is not None
        ):
            # The unified wrapper drops modality token types before calling
            # the LM. Without them, vision tokens receive causal attention and
            # image readout degrades (#4482). Use the established generation
            # path: merge pixels once, then pass embeddings, per-layer inputs
            # and the processor's modality metadata directly to the LM.
            # Keep the entire image span in one prefill forward.
            emb = self.model.get_input_embeddings(input_ids, **kwargs)
            lm_kwargs = {k: v for k, v in emb.to_dict().items() if v is not None}
            for key in ("mm_token_type_ids", "token_type_ids"):
                if key in kwargs:
                    lm_kwargs[key] = kwargs[key]
            output = self.language_model(input_ids, cache=cache, **lm_kwargs)
        elif (
            getattr(self, "_is_gemma3_vlm", False) and request.pixel_values is not None
        ):
            # gemma-3 image path: bypass ``Model.__call__`` (it forwards a
            # non-causal 4D mask to the LM — see ``_is_gemma3_vlm`` note).
            # Reproduce stock mlx-vlm exactly: run the vision merge via
            # ``get_input_embeddings`` (needs the padding ``mask`` to build the
            # image-token 4D expansion), then forward the LM with ``mask=None``
            # so it builds its own causal + sliding-window masks. The merge
            # scales image features by 1/sqrt(H) and the LM scales all embeds
            # by sqrt(H), so this is numerically identical to the broken path
            # apart from the mask — no re-embedding, no extra forward.
            merge_mask = request.attention_mask
            if merge_mask is None:
                # Defensive: gemma-3's processor always emits an all-ones mask,
                # but a None here would resurrect the original
                # ``expand_dims(None)`` crash. Rebuild the all-attended mask.
                merge_mask = mx.ones(input_ids.shape, dtype=mx.int32)
            emb = self.model.get_input_embeddings(
                input_ids,
                pixel_values=request.pixel_values,
                mask=merge_mask,
            )
            output = self.language_model(
                input_ids,
                inputs_embeds=emb.inputs_embeds,
                mask=None,
                cache=cache,
            )
        else:
            if (
                cache is not None
                and getattr(self, "_gemma4_last_position_prefill", False)
                and not request.videos
                and request.extra_kwargs.keys() <= _GEMMA4_LAST_POSITION_METADATA
            ):
                # Sample only the final position, while the dependency still
                # fills the complete producer KV cache. In KV-sharing models
                # it can also trim unused positions in the trailing layers.
                # Keep explicit output/capture options and unknown metadata
                # unchanged; never retry a failed forward on a mutated cache.
                kwargs["logits_to_keep"] = 1
            # The media plan gates on live cache leaves; a None cache (the
            # unit-test call sites) keeps the exact historical single
            # forward, which is the media cold path with no snapshot.
            chunked = (
                request.pixel_values is not None
                and prompt_length > self._media_prefill_chunk_tokens()
                and self._media_prefill_chunkable(request, cache)
            )
            budget = getattr(self, "vision_prefill_token_budget", 0)
            if (
                request.chunked_media_prefill
                and request.pixel_values is not None
                and not chunked
                and isinstance(budget, int)
                and budget > 0
                and prompt_length > budget
            ):
                raise ClientRequestError(_prefill_cap_violation([request], budget))
            if chunked and cache is not None:
                output = yield from self._media_forward_steps(
                    request, input_ids, cache, kwargs, chunked=True
                )
            elif cache is not None:
                output = yield from self._media_forward_steps(
                    request, input_ids, cache, kwargs
                )
            else:
                output = self.model(input_ids, cache=cache, **kwargs)
        request.vision_encoded = True

        # Release preprocessed vision inputs now that they have been encoded
        # into the KV cache.  pixel_values can be hundreds of MB for multi-
        # image requests; holding them pins Metal buffers for the entire
        # generation duration (issue #442).
        request.pixel_values = None
        request.attention_mask = None
        request.image_grid_thw = None
        request.extra_kwargs.clear()

        # Handle LanguageModelOutput or plain tensor
        if hasattr(output, "logits"):
            return output.logits
        return output

    def _process_prompts(self, requests: list[MLLMBatchRequest]) -> MLLMBatch:
        steps = self._process_prompt_steps(requests, cooperative=False)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return cast(MLLMBatch, done.value)

    def _process_prompt_steps(
        self, requests: list[MLLMBatchRequest], *, cooperative: bool
    ) -> Generator[None, None, MLLMBatch]:
        """
        Process a batch of requests through vision encoding and initial prefill.

        For MLLM, this is more complex than LLM:
        1. Preprocess each request (tokenize, process images)
        2. Run vision encoding per-request with individual KVCache objects
        3. Merge individual caches into a BatchKVCache for generation

        Args:
            requests: Requests to process

        Returns:
            MLLMBatch ready for generation
        """
        from mlx_lm.models.cache import make_prompt_cache

        tic = time.perf_counter()
        prompt_elapsed = 0.0

        # Close the previous media request's MRoPE transaction before this
        # prefill computes its own position state: a stale installed delta
        # would suppress the fresh computation and corrupt this request.
        # Covers success, error, and cancellation exits alike (see
        # ``_media_mrope_restore``).
        self._media_mrope_restore()
        # The media boundary plan must only fire on a genuine B=1 turn: the
        # plan is checked per request, but the cache list is shared across
        # the batch, so a store/resume inside a wider batch would corrupt
        # the neighbours. (The serialized lane is structurally B=1; this
        # keeps the gate honest if that ever changes.)
        active_batch = getattr(self, "active_batch", None)
        no_active_batch = active_batch is None or len(active_batch) == 0
        self._prefix_boundary_batch = len(requests) + (
            len(active_batch) if active_batch is not None else 0
        )
        self._media_singleton_turn = (
            getattr(self, "_media_structural_singleton", False)
            and no_active_batch
            and len(requests) == 1
        )

        # Preprocess all requests
        for req in requests:
            self._preprocess_request(req)

        # The route-level check can count text before media preprocessing,
        # but only input_ids here includes the expanded image/video tokens.
        # Always enforce the native window, narrowed by an operator window,
        # before vision encoding or KV allocation. Reserve the remaining
        # context for decoding, including when no operator flag was set.
        from types import SimpleNamespace

        from .config import get_config
        from .service.helpers import get_model_native_max_context

        context_length = get_model_native_max_context(
            SimpleNamespace(
                model=self.model,
                tokenizer=getattr(self.processor, "tokenizer", self.processor),
            )
        )
        configured_context = get_config().context_length
        if configured_context is not None:
            context_length = min(context_length, configured_context)
        _enforce_preprocessed_context_window(
            requests, context_length, get_config().max_prompt_tokens
        )

        # Snapshot per-request prompt-token counts BEFORE any later step
        # nulls out ``input_ids`` to release Metal buffers (line ~822 in
        # this method also nulls ``pixel_values`` / ``attention_mask`` /
        # ``image_grid_thw`` for the same reason). We stash the count on
        # the request so ``_next()`` can stamp it onto every
        # ``MLLMBatchResponse.prompt_tokens`` and the scheduler can wire
        # it through to ``RequestOutput.prompt_tokens`` →
        # ``GenerationOutput`` → OpenAI ``usage.prompt_tokens``. Without
        # this, MLLM responses always reported ``prompt_tokens=0`` even
        # though the prompt was real (text + image-patch tokens).
        for req in requests:
            req.num_prompt_tokens = (
                int(req.input_ids.size) if req.input_ids is not None else 0
            )

        total_prompt_tokens = sum(
            req.input_ids.size if req.input_ids is not None else 1 for req in requests
        )
        self._stats.prompt_tokens += total_prompt_tokens

        # Guard against excessive memory usage during cache merge.
        # Each token in the batch requires KV entries across all layers.
        #
        # The cap exists to bound vision-merge memory for image-heavy
        # prompts (#682). Text-only requests are prefilled in chunks on the
        # vision-encoding path and do not contribute vision tokens, so they
        # are exempt from the cap (#1848) — a >8k text-only prompt must not
        # be rejected just because ``prefill_step_size`` defaults to 8192.
        _cap_help = _prefill_cap_violation(
            requests, self.vision_prefill_token_budget, self._vision_token_count
        )
        if _cap_help is not None:
            raise ClientRequestError(_cap_help)

        # Run vision encoding for each request with its own KVCache.
        # Vision encoding cannot be batched because each request may have
        # different images/pixel values. We pass a per-request KVCache to
        # the VLM so the language model writes its KV state directly into it.
        first_tokens = []
        all_logprobs = []
        per_request_caches = []

        for req in requests:
            # Create a fresh KVCache for this request's language model prefill
            request_cache = self._lookup_exact_text_prefix(req)
            if request_cache is None:
                request_cache = make_prompt_cache(self.language_model)

            if cooperative:
                steps = self._vision_encoding_steps(req, request_cache)
                try:
                    while True:
                        try:
                            next(steps)
                        except StopIteration as done:
                            logits = done.value
                            break
                        prompt_elapsed += time.perf_counter() - tic
                        yield
                        tic = time.perf_counter()
                finally:
                    steps.close()

            with mx.stream(self._stream):
                # Run VLM forward pass — cache= flows through to language_model
                if not cooperative:
                    logits = self._run_vision_encoding(req, cache=request_cache)

                # Extract last token logits and sample with per-request params
                last_logits = logits[:, -1, :]
                # Request-local constraints must own token zero as well as
                # steady-state decode. Applying them only in ``_step`` lets an
                # invalid first token escape during prefill; the grammar then
                # sees an already-committed token it never allowed and must
                # drop the constraint.
                last_logits = _apply_request_logits_processors(req, last_logits)
                logprobs = last_logits - mx.logsumexp(
                    last_logits, axis=-1, keepdims=True
                )
                req_sampler = _request_sampler(req, logprobs.shape[-1])
                sampled = req_sampler(logprobs)

                mx.eval(sampled, logprobs)

                first_tokens.append(sampled.item())
                all_logprobs.append(logprobs.squeeze(0))

            per_request_caches.append(request_cache)

        # Merge per-request KVCaches into a single BatchKVCache.
        # KVCache.merge() creates a BatchKVCache with proper left-padding
        # alignment, so all requests share a single batched cache for
        # subsequent generation steps.
        incompatible_cache_type = first_incompatible_mllm_cache_type(
            per_request_caches[0], allow_arrays_cache=self.allow_arrays_cache
        )
        if incompatible_cache_type is not None:
            # Two distinct causes land here:
            #   1. A hybrid/linear-attention cache other than the explicitly
            #      serialized ArraysCache lane — see GitHub #352/#1796.
            #   2. --kv-cache-quantization explicitly enabled on a
            #      non-hybrid MLLM.
            # Name both so the runtime message isn't misleading when
            # quantization is NOT the cause.
            raise ValueError(
                f"MLLM continuous batching requires KVCache or RotatingKVCache "
                f"but got {incompatible_cache_type}. Either the language "
                f"backbone is hybrid/linear-attention (drop --mllm or pick a "
                f"non-hybrid VLM), or --kv-cache-quantization was enabled "
                f"(disable it for multimodal models with continuous batching)."
            )

        # Singleton no-rebatch fast path: on the serialized lane the
        # structural B=1 policy (config-enforced max_num_seqs /
        # prefill_batch_size / completion_batch_size == 1, plus the
        # ``_next()`` no-active-batch admission rule) means this batch holds
        # exactly one request. Calling ``merge([single])`` would only repack
        # the request's regular cache leaves into batched wrappers that every
        # subsequent decode step must then extract and re-merge around.
        # Keep the prefill-written regular leaves instead. Any structural
        # change that violates the single-request invariant (larger batch
        # limits, unknown/wrapped/subclassed leaves, disabled flag) falls
        # through to the legacy merge path — the eligibility helper fails
        # closed on anything it does not recognise.
        singleton_regular = (
            len(requests) == 1
            and len(per_request_caches) == 1
            and self.singleton_fastpath == "auto"
            and self.allow_arrays_cache
            and self.prefill_batch_size == 1
            and self.completion_batch_size == 1
            and _singleton_regular_cache_leaves(
                per_request_caches[0], self.allow_arrays_cache
            )
        )
        if singleton_regular:
            batch_cache = list(per_request_caches[0])
            # Legacy merge() rebuilds every ArraysCache leaf from scratch and
            # therefore drops the prefill-era left_padding/lengths bookkeeping
            # (make_mask returns None during decode). Reset ours the same way
            # so ``off`` stays a faithful rollback even when a warm APC
            # snapshot hands the fast path leaves that still carry that state.
            for leaf in batch_cache:
                finalize = getattr(leaf, "finalize", None)
                if finalize is not None:
                    finalize()
            self._stats.singleton_batches += 1
        else:
            try:
                batch_cache = [
                    per_request_caches[0][layer_idx].merge(
                        [c[layer_idx] for c in per_request_caches]
                    )
                    for layer_idx in range(len(per_request_caches[0]))
                ]
            except Exception as e:
                logger.error(
                    f"Failed to merge per-request KV caches: {type(e).__name__}: {e}"
                )
                raise

        # Create initial y (first generated tokens)
        y = mx.array(first_tokens)

        self._stats.prompt_time += prompt_elapsed + time.perf_counter() - tic

        # Release preprocessed vision inputs for all requests now that
        # they have been encoded into the batch KV cache.  pixel_values,
        # input_ids, etc. can be hundreds of MB per request; holding them
        # for the entire generation duration pins Metal buffers (issue #442).
        for req in requests:
            req.pixel_values = None
            req.attention_mask = None
            req.image_grid_thw = None
            req.extra_kwargs.clear()

        return MLLMBatch(
            uids=[req.uid for req in requests],
            request_ids=[req.request_id for req in requests],
            y=y,
            logprobs=all_logprobs,
            max_tokens=[req.max_tokens for req in requests],
            num_tokens=[0] * len(requests),
            cache=batch_cache,
            requests=requests,
            cache_layout="singleton_regular" if singleton_regular else "batched",
        )

    def _step(
        self,
        input_tokens: mx.array,
        cache: list[Any],
        requests: list[MLLMBatchRequest] | None = None,
    ) -> tuple[mx.array, list[mx.array]]:
        """
        Run one generation step through the language model.

        Args:
            input_tokens: Input tokens [batch_size, 1] or [batch_size]
            cache: BatchKVCache for the language model
            requests: Per-request data for per-request sampling params

        Returns:
            Tuple of (sampled tokens, logprobs list)
        """
        # Ensure correct shape
        if input_tokens.ndim == 1:
            input_tokens = input_tokens[:, None]

        # Run language model only (not full VLM)
        output = self.language_model(input_tokens, cache=cache)

        # Handle LanguageModelOutput or plain tensor
        if hasattr(output, "logits"):
            logits = output.logits
        else:
            logits = output

        logits = logits[:, -1, :]

        # Apply per-request OpenAI-spec penalty processors (#512) BEFORE
        # the softmax → sampler chain. The outer ``any(...)`` gate keeps
        # the neutral-default path allocation-free AND skips the per-row
        # Python loop entirely so default-sampling batches retain the
        # pre-#512 step time. When at least one request carries a
        # non-neutral penalty we build a fresh ``[B, vocab]`` tensor via
        # ``mx.concatenate`` of per-row results — mirrors the LLM-path
        # pattern at ``scheduler.py:944-952`` and avoids depending on
        # ``mx.array.__setitem__`` reflection semantics across MLX
        # versions (codex r1 MAJOR #1).
        if (
            requests
            and len(requests) == logits.shape[0]
            and any(
                r.repetition_penalty != 1.0
                or r.presence_penalty != 0.0
                or r.frequency_penalty != 0.0
                for r in requests
            )
        ):
            processed_rows = []
            for i, req in enumerate(requests):
                processed_rows.append(
                    _maybe_apply_penalty_processors(req, logits[i : i + 1])
                )
            logits = mx.concatenate(processed_rows, axis=0)

        if (
            requests
            and len(requests) == logits.shape[0]
            and any(request.logits_processors for request in requests)
        ):
            # Materialize the current token batch once, then keep each
            # processor's cumulative host history incrementally. Rebuilding
            # ``[*output_tokens, current.item()]`` per request would copy the
            # full sequence on every step (quadratic over a long response) and
            # synchronize the device once per active request.
            current_tokens = input_tokens[:, -1].tolist()
            for request, token in zip(requests, current_tokens):
                if request.logits_processors:
                    request.logits_processor_tokens.append(int(token))
            logits = mx.concatenate(
                [
                    (
                        _apply_request_logits_processors(
                            request,
                            logits[i : i + 1],
                            request.logits_processor_tokens,
                        )
                        if request.logits_processors
                        else logits[i : i + 1]
                    )
                    for i, request in enumerate(requests)
                ],
                axis=0,
            )

        # Sample per-request with correct temperature/top_p.
        # Fast path: when all requests in the batch share (temp, top_p),
        # invoke a single batched sampler on [B, vocab] instead of B
        # per-row calls + mx.concatenate. mlx-lm's ``make_sampler`` chain
        # (``apply_top_p`` + ``categorical_sampling``) is row-wise along
        # ``axis=-1``, so one call on [B, vocab] yields [B] tokens via one
        # MLX kernel chain — distributionally identical to the per-row
        # loop. At B=8 on Gemma 3 12B this cuts step time ~30%.
        #
        # Seeded samplers carry request-local PRNG state and therefore never
        # use this shared fast path. Unseeded samplers can be shared only when
        # every shape-changing control matches.
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        vocab_size = logprobs.shape[-1]
        if requests and len(requests) == logprobs.shape[0]:
            first_key = (
                requests[0].temperature,
                requests[0].top_p,
                requests[0].min_p,
                _effective_top_k(requests[0].top_k, vocab_size),
                vocab_size,
            )
            homogeneous = requests[0].seed is None and all(
                r.seed is None
                and (
                    r.temperature,
                    r.top_p,
                    r.min_p,
                    _effective_top_k(r.top_k, vocab_size),
                    vocab_size,
                )
                == first_key
                for r in requests
            )
            if homogeneous:
                shared = self._shared_batch_sampler
                if shared is None or shared[0] != first_key:
                    kwargs: dict[str, Any] = {
                        "temp": requests[0].temperature,
                        "top_p": requests[0].top_p,
                    }
                    if requests[0].min_p:
                        kwargs["min_p"] = requests[0].min_p
                    effective_top_k = _effective_top_k(requests[0].top_k, vocab_size)
                    if effective_top_k:
                        kwargs["top_k"] = effective_top_k
                    fn = make_sampler(**kwargs)
                    shared = (first_key, fn)
                    self._shared_batch_sampler = shared
                sampled = shared[1](logprobs)
            else:
                sampled_tokens = []
                for i, req in enumerate(requests):
                    req_sampler = _request_sampler(req, vocab_size)
                    sampled_tokens.append(req_sampler(logprobs[i : i + 1]))
                sampled = mx.concatenate(sampled_tokens, axis=0)
        else:
            sampled = self.sampler(logprobs)

        return sampled, list(logprobs)

    def _next(self) -> list[MLLMBatchResponse]:
        if not getattr(self, "cooperative_prefill", False):
            return self._next_unlocked()
        try:
            with self._prefill_step_lock:
                if self._prefill_close_requested.is_set():
                    return []
                return self._next_unlocked()
        finally:
            # Check after releasing the lock: a close request arriving just
            # before release must not be lost after its nonblocking acquire.
            if self._prefill_close_requested.is_set():
                self.close()

    def _next_unlocked(self) -> list[MLLMBatchResponse]:
        """
        Internal next() implementation.

        Returns:
            List of MLLMBatchResponse for this step
        """
        tic = time.perf_counter()

        prompt_processing = False
        batch = self.active_batch
        num_active = len(batch) if batch else 0
        if batch is not None and num_active:
            self._step_uids = frozenset(batch.uids)

        # Only start a new batch when there is no active batch generating.
        # Per-request KV caches are created during vision encoding and then
        # merged into a single BatchKVCache. Merging into an active batch
        # mid-generation would cause shape mismatches in attention layers,
        # so queued requests wait until the current batch finishes.
        if num_active == 0:
            requests = self.unprocessed_requests[: self.completion_batch_size]

            if len(requests) == 0:
                self.active_batch = None
                return []

            if (
                getattr(self, "cooperative_prefill", False)
                and self.completion_batch_size == 1
            ):
                pending = getattr(self, "_pending_prefill", None)
                if pending is None:
                    pending = (
                        requests[0],
                        self._process_prompt_steps(requests, cooperative=True),
                    )
                    self._pending_prefill = pending
                self._step_uids = frozenset([pending[0].uid])
                try:
                    # Public next() supplies this step's stream context; it
                    # exits before the suspended continuation returns control.
                    next(pending[1])
                    # Preserve the existing next-step contribution across
                    # resumes without counting executor waits between calls.
                    self._stats.prompt_time += time.perf_counter() - tic
                    return []
                except StopIteration as done:
                    new_batch = done.value
                    requests = [pending[0]]
                    self._pending_prefill = None
                except BaseException:
                    self._close_pending_prefill()
                    raise
            else:
                self._step_uids = frozenset(req.uid for req in requests)
                new_batch = self._process_prompts(requests)
            processed_uids = {req.uid for req in requests}
            self.unprocessed_requests = [
                req
                for req in self.unprocessed_requests
                if req.uid not in processed_uids
            ]
            self.active_batch = new_batch
            prompt_processing = True

        # Generate next token for active batch
        batch = self.active_batch
        if batch is None:
            return []

        # ``y`` / ``outgoing_logprobs`` capture the PREVIOUS step's
        # sampled tokens + per-token logprobs distribution (one row per
        # active request). ``MLLMBatchResponse.logprobs`` for the
        # responses we are about to build below at
        # ``logprobs=outgoing_logprobs[i]`` slices from THIS array, so
        # ``outgoing_logprobs`` is the exact object that crosses the
        # worker → route-handler thread boundary.
        #
        # This is a compute-AHEAD pipeline: emit ``batch.y`` (the token the
        # PREVIOUS call decoded), then decode the next token into ``batch.y``
        # via ``mx.async_eval`` so token N+1's GPU forward OVERLAPS token N's
        # CPU/async delivery (response build → queue → SSE). Do NOT "optimise"
        # the first-token path by deferring this decode: emitting the prefill
        # token without the compute-ahead step breaks the overlap for EVERY
        # subsequent token and ~halves steady-state decode throughput (measured
        # 99→53 tok/s on gemma-4-e4b vision) for a ~26ms TTFT saving — a bad
        # trade. The overlap is the throughput win.
        y, outgoing_logprobs = batch.y, batch.logprobs
        batch.y, batch.logprobs = self._step(y[:, None], batch.cache, batch.requests)
        mx.async_eval(batch.y, batch.logprobs)

        # Force evaluation of the OUTGOING per-step logprobs on the
        # worker thread before they are sliced into ``MLLMBatchResponse``
        # (and consumed by the route handler thread for ``np.array`` /
        # top-k extraction in ``service.helpers._extract_token_logprob``).
        # ``mx.async_eval`` above only schedules work — any residual
        # laziness on the response slice would otherwise be resolved on
        # the consumer thread, which under mlx-lm 0.31.3+ thread-local-
        # stream rules crashes with ``There is no Stream(...) in current
        # thread``. Pairs with the worker-default-stream adoption in
        # ``__init__`` so logprobs survive a cross-thread ``np.array(...)``
        # even if another generator lifetime is created.
        mx.eval(outgoing_logprobs)

        y = y.tolist()
        toc = time.perf_counter()

        if prompt_processing:
            self._stats.prompt_time += toc - tic
        else:
            self._stats.generation_time += toc - tic

        # Build responses and track finished
        keep_idx = []
        end_idx = []
        responses = []

        for i, (token, uid, request_id, num_tok, max_tok, req) in enumerate(
            zip(
                y,
                batch.uids,
                batch.request_ids,
                batch.num_tokens,
                batch.max_tokens,
                batch.requests,
            )
        ):
            num_tok += 1
            batch.num_tokens[i] = num_tok
            req.num_tokens = num_tok
            req.output_tokens.append(token)

            finish_reason = None
            prompt_cache = None

            token_is_stop_token = _is_control_stop_token(token, self.stop_tokens, req)
            if token_is_stop_token:
                finish_reason = "stop"
                end_idx.append(i)
            elif num_tok >= max_tok:
                finish_reason = "length"
                end_idx.append(i)
            else:
                keep_idx.append(i)

            if finish_reason is not None:
                # Extract cache BEFORE batch.filter() mutates the batch.
                # A lambda capturing `batch` by reference would see the
                # post-filter state, producing corrupt cache data.
                prompt_cache = batch.extract_cache(i)

            responses.append(
                MLLMBatchResponse(
                    uid=uid,
                    request_id=request_id,
                    token=token,
                    # ``outgoing_logprobs[i]`` is the exact slice we
                    # eval'd above on the worker thread; the consumer
                    # thread's ``np.array(...)`` is therefore a pure
                    # CPU copy with no stream lookup.
                    logprobs=outgoing_logprobs[i],
                    finish_reason=finish_reason,
                    token_is_stop_token=token_is_stop_token,
                    prompt_cache=prompt_cache,
                    # ``num_prompt_tokens`` was snapshotted in
                    # ``_process_prompts`` from ``input_ids.size`` before
                    # the per-request buffers got released, so it's safe
                    # to read here (``req.input_ids`` itself may now be
                    # None to free memory).
                    prompt_tokens=req.num_prompt_tokens,
                    cached_tokens=req.cached_tokens,
                )
            )

        # Remove finished requests from batch
        if end_idx:
            if keep_idx:
                batch.filter(keep_idx)
            else:
                self.active_batch = None

        self._stats.generation_tokens += len(responses)
        return responses

    def next(self) -> list[MLLMBatchResponse]:
        """
        Generate next token for all requests in the batch.

        Returns:
            List of MLLMBatchResponse, one per active request
        """
        self._step_uids = None
        with mx.stream(self._stream):
            result = self._next()
        self._step_uids = None
        return result

    def failed_step_uids(self) -> frozenset[int] | None:
        return getattr(self, "_step_uids", None)

    def stats(self) -> MLLMBatchStats:
        """
        Get generation statistics.

        Returns:
            MLLMBatchStats with timing and token counts
        """
        self._stats.peak_memory = mx.get_peak_memory() / 1e9
        return self._stats

    def get_vision_cache_stats(self) -> dict[str, Any]:
        """Get vision cache statistics."""
        return self.vision_cache.get_stats()

    def has_pending(self) -> bool:
        """Check if there are pending or active requests."""
        return bool(self.unprocessed_requests or self.active_batch)
