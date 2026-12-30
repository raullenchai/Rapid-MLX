# SPDX-License-Identifier: Apache-2.0
"""
Scheduler for rapid-mlx continuous batching.

This module provides a Scheduler class that manages request scheduling
using mlx-lm's BatchGenerator for efficient continuous batching.

The scheduler follows vLLM's design with:
- Waiting queue for pending requests
- Running set for active requests
- Continuous batching via BatchGenerator
"""

import gc
import inspect
import logging
import math
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from types import MemberDescriptorType
from typing import Any, cast

import mlx.core as mx

# MUST install the MLX hardware-compat shim BEFORE importing mlx_lm.generate.
# mlx_lm/generate.py captures `mx.new_thread_local_stream(mx.default_device())`
# at module-import time; on M5 single-stream GPUs that stream is unusable
# (#404). The shim is idempotent and a no-op on hardware where the original
# API works.
from . import _mlx_compat as _mlx_compat

_mlx_compat.install()

from mlx_lm.generate import BatchGenerator  # noqa: E402
from mlx_lm.sample_utils import make_logits_processors, make_sampler  # noqa: E402
from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer  # noqa: E402

# ...and the batch-slot guard AFTER, because it patches a class that lives
# inside the module imported above. Mixing a request that carries logits
# processors with one that doesn't otherwise puts ``None`` in a per-sequence
# slot that mlx-lm later iterates, killing the engine loop and 503-ing every
# in-flight request (#1525).
_mlx_compat.install_batch_slot_guard()

from ._env import env_truthy  # noqa: E402
from ._sampler_fast_path import (  # noqa: E402
    is_fused_top_p_eligible,
    make_fused_top_p_temp_sampler,
)
from ._seeded_sampler import make_seeded_sampler  # noqa: E402
from .errors import (  # noqa: E402
    BackpressureError,
    MemoryContextExceededError,
    MetalMemoryBackpressureError,
    PagedCacheUnsupportedLayoutError,
)
from .kv_estimation import (  # noqa: E402
    KVFootprintEstimate,
    _cfg_get,
    _valid_layer_types,
    config_kv_dims,
    footprint_from_config,
    footprint_from_model,
    kv_dtype_bytes,
    memory_fit_context,
    rotating_cache_slots,
)
from .memory_peak import (  # noqa: E402
    cumulative_peak_bytes,
    reset_peak_for_sample,
    sample_window_intact,
)


def _owned_attr(
    obj: object, name: str
) -> tuple[dict[str, object] | MemberDescriptorType, object] | None:
    """Resolve only instance storage, without invoking properties or proxies."""
    try:
        state = object.__getattribute__(obj, "__dict__")
        if isinstance(state, dict) and name in state:
            return state, state[name]
    except Exception:
        pass
    try:
        for cls in type(obj).__mro__:
            descriptor = cls.__dict__.get(name)
            if isinstance(descriptor, MemberDescriptorType):
                return descriptor, descriptor.__get__(obj, type(obj))
    except Exception:
        pass
    return None


def _take_attr(obj: object, name: str) -> object | None:
    """Detach owned state, falling back to assignment for restricted slots."""
    owned = _owned_attr(obj, name)
    if owned is None:
        return None
    storage, value = owned
    try:
        if isinstance(storage, dict):
            storage.pop(name, None)
        else:
            storage.__delete__(obj)
    except Exception:
        _replace_attr(obj, name, None)
    return value


def _replace_attr(obj: object, name: str, value: object) -> None:
    """Replace only existing instance storage; never synthesize attributes."""
    owned = _owned_attr(obj, name)
    if owned is None:
        return
    storage, _ = owned
    try:
        if isinstance(storage, dict):
            storage[name] = value
        else:
            storage.__set__(obj, value)
    except Exception:
        pass


def _read_kv_dims(model):
    """Permissively resolve ``(num_layers, kv_heads, head_dim, struct_cfg)``
    from a loaded model, or ``None``.

    mlx-lm models expose the HF dims on ``.args`` (a ModelArgs dataclass), not
    a ``.config``; multimodal checkpoints nest the text tower under
    ``text_config`` and may carry DECOY vision dims on the outer config. This
    only runs when the scheduler's own config-based terms could not resolve,
    but it still mirrors the admission path's tower selection so it can't pick
    the wrong one: a config whose OWN ``layer_types`` validates against its OWN
    ``num_hidden_layers`` (``_pick_structural_config``'s rule) wins, then the
    nested ``text_config``, then the outer holder (dense: neither validates and
    only the outer carries dims). Returns the triple plus the config the dims
    came from, so ``estimate_kv_footprint`` reads its hybrid structural fields
    from the SAME place.
    """

    for holder in (getattr(model, "config", None), getattr(model, "args", None)):
        dims = config_kv_dims(holder)
        if dims is not None:
            return dims
    return None


from .fair_share import FairShare, decode_share
from .gdn_prefill import install as install_gdn_prefill_kernel
from .hybrid_state_checkpoints import (  # noqa: E402
    attach_checkpoints as _attach_state_checkpoints,
)
from .hybrid_state_checkpoints import (  # noqa: E402
    checkpoint_max as _state_checkpoint_max,
)
from .hybrid_state_checkpoints import (  # noqa: E402
    checkpoint_stride as _state_checkpoint_stride,
)
from .hybrid_state_checkpoints import (  # noqa: E402
    collect_checkpoints as _collect_state_checkpoints,
)
from .hybrid_state_checkpoints import (  # noqa: E402
    record_checkpoints as _record_state_checkpoints,
)
from .lattice.scheduling import skip_prefix_boundary
from .memory_cache import (  # noqa: E402
    TIER_SUFFIX,
    MemoryAwarePrefixCache,
    MemoryCacheConfig,
    _cache_has_non_trimmable,
    estimate_kv_cache_memory,
    session_floor_bytes,
)
from .paged_cache import PagedCacheManager
from .pflash import (
    PFlashConfig,
    compress_request_tokens,
    threshold_basis_fallback_reason,
)
from .prefill_parking import (
    can_park_prefills,
    install_prefill_parking,
    park_prefill,
    parked_rows,
    resume_prefill,
    split_unread_segment,
)
from .prefix_cache import (
    BlockAwarePrefixCache,
    PrefixCacheManager,
    validate_paged_cache_capability,
)
from .prompt_host_cache import PromptHostCache
from .prompt_logprobs import PromptLogprobs
from .repetition_guard import (
    AgentRepetitionLogitsProcessor,
    detect_repeated_token_suffix,
)
from .request import (
    GPU_HOLD_ABORT_SIGNAL,
    InferenceAbortedError,
    Request,
    RequestOutput,
    RequestStatus,
    SamplingParams,
    classify_engine_abort,
    inference_aborted_error_payload,
)
from .runtime.model_performance import get_model_performance_ledger
from .utils.decode import IncrementalDecoder
from .utils.mamba_cache import ensure_mamba_support

logger = logging.getLogger(__name__)

# One clamp warning per server process (the batch generator, and with it the
# continuous-MTP router install, is recreated during the server's life).
_CONTINUOUS_MTP_DEPTH_CLAMP_WARNED = False
# At 4+ concurrent requests a cohort's per-cycle verify/rollback cost exceeds
# the speculative gain and it trails plain batched decode, so larger bursts
# stay on plain batched decode. Measurements:
# docs/engineering/performance/2026-10-17-mtp-cohort-m3-ultra-long-context.md
_CONTINUOUS_MTP_MAX_COHORT_LANES = 3
_CONTINUOUS_MTP_OCCUPANCY_SKIP_LOGGED = False

# Functional hybrid cache updates retain their prior lazy graph until an eval
# barrier. Eight steps bounds that graph to a few hundred live Metal handles on
# current 40-layer families while amortizing the synchronization cost.
_RECURRENT_CACHE_MATERIALIZE_INTERVAL = 8
# Handle-budget for the recurrent-state barrier (#1834/#1827). The lazy
# graph retains at most ``active_seqs × interval`` un-materialized updates
# between barriers, so the Metal handle count scales with that product, NOT
# with the interval alone. The flat every-8 barrier holds it at ``B × 8``;
# at batch 8 that is 64 handle-units, a load the engine already sustains in
# production. A single stream pays the barrier's ``mx.eval`` host sync as a
# visible decode-rate tax (≈3% at B=1), so at low batch we widen the interval
# to keep ``active_seqs × interval`` at that same 64-unit steady-state budget
# — far fewer host stalls. A batch-GROWTH boundary (e.g. B=1 depth 63 → B=8)
# can transiently reach ``MAX_INTERVAL + active − 1`` units for the single
# step before the depth-keyed barrier fires; that spike is bounded and cleared
# in one step, and even at its worst (~71 units → a few thousand handles) sits
# ~150× below the 499000-handle ceiling — only UNBOUNDED chains exhaust Metal.
_RECURRENT_MATERIALIZE_HANDLE_BUDGET = 64
_RECURRENT_MATERIALIZE_MAX_INTERVAL = 64
# The widened interval assumes an unmaterialized chain costs handles, not
# bytes. That does not hold for every recurrent layout: measured on a looped
# hybrid model at a 9k-token context, each decode step left about 125 MB
# reachable until the next barrier, so a 64-step chain carried 8 GB of
# working memory that a barrier every 8 steps does not (peak 26.0 GB against
# 19.5 GB, same decode rate; #6178). Once a chain has grown active memory by
# this much the barrier fires at the every-8 floor instead of waiting.
_RECURRENT_MATERIALIZE_BYTE_BUDGET = 512 * 1024 * 1024
# Consecutive realize-failures of the per-step output chain (issue #2834) that
# must be tolerated as a transient/missing-surface before the lane escalates.
# A persistent failure means the very chain this barrier exists to bound is
# not being detached — continuing to log-and-return would silently concede to
# the Metal-handle exhaustion the fix targets.
_RECURRENT_OUTPUT_CHAIN_FAILURE_LIMIT = 8


class _RecurrentOutputChainError(RuntimeError):
    """Raised when a recurrent lane's per-step decode output chain cannot be
    realized (or, codex r4, even collected) ``_RECURRENT_OUTPUT_CHAIN_FAILURE_LIMIT``
    consecutive times. The barrier exists so the lazy per-step graph cannot grow
    to Metal's 499000-handle ceiling (#2834/#2836); a persistent failure means
    that safety guarantee is no longer upheld, so the lane fails rather than
    silently continuing toward unbounded handle growth.
    """


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    """Length of the longest common prefix of two token lists."""
    low, high = 0, min(len(a), len(b))
    while low < high:
        mid = (low + high + 1) // 2
        if a[low:mid] == b[low:mid]:
            low = mid
        else:
            high = mid - 1
    return low


def _cache_persist_kwargs(request: Request) -> dict[str, Any]:
    """Keep existing store defaults unless the request opts out."""
    return (
        {}
        if getattr(request.sampling_params, "cache_persist", True)
        else {"cache_persist": False}
    )


def _skip_prefix_cache(request: Request) -> bool:
    scoring = getattr(
        getattr(request, "sampling_params", None), "prompt_logprobs", None
    )
    # Only an actual scoring result opts out of cache storage. Optional
    # attributes on request adapters must not bypass the guarded store path.
    return (
        isinstance(scoring, PromptLogprobs)
        or _pflash_compressed(request)
        or getattr(request, "mongrel_kv", None) is not None
    )


def _pflash_compressed(request: Request) -> bool:
    """Whether PFlash replaced this request's prompt with a compressed
    subsequence. Used to gate every prefix-cache store/fetch site so the
    compressed token sequence — which is positionally non-faithful to
    the original prompt — never enters the shared trie.
    """
    return bool(
        request.pflash_metadata is not None
        and request.pflash_metadata.get("compressed", False)
    )


# Enable MambaCache batching support for models like Nemotron
ensure_mamba_support()

# Install the blocked-seq GDN prefill kernel for Qwen3.5/3.6/3.8 hybrids.
# Shape-gated inside: non-GDN models and decode steps are untouched, and
# RAPID_MLX_GDN_PREFILL=0 opts out entirely.
install_gdn_prefill_kernel()

# Error patterns that indicate cache corruption.
# Each pattern must be specific enough to avoid false positives.
# The bare word "cache" was removed because it matched unrelated TypeErrors
# (e.g. "unsupported operand type for cache_size"), masking real bugs and
# triggering unnecessary cache wipes + request reschedules.
CACHE_CORRUPTION_PATTERNS = [
    "'NoneType' object is not subscriptable",
    "BatchKVCache",
    "KVCache",
    "cache is not subscriptable",
    "cache has no attribute",
]


def _assemble_stop_tokens(
    sampling_params: SamplingParams, model_stop_tokens: set[int]
) -> set[int]:
    """Build the stop-token set the BatchGenerator should respect for one request.

    Contract (locked by ``tests/test_community_bench.py::test_scheduler_honours_ignore_eos``):

    - ``sampling_params.ignore_eos=True`` → suppress every token in
      ``model_stop_tokens`` (the model's own EOS + chat-template terminators).
      Matches llama.cpp ``llama-bench --no-eos`` and vLLM upstream semantics.
      Used by community-bench's ``tg128`` / ``tg512`` rounds where the
      contract is "decode exactly N tokens", not "decode until the model
      decides to stop".
    - ``sampling_params.stop_token_ids`` is **always** unioned in.
      Those are *caller intent*, not model intent, so they survive
      ``ignore_eos=True``.
    - ``sampling_params.ignore_eos=False`` (default) → return the union
      of model stop tokens and any caller stop ids. Normal serve / chat
      behaviour.

    Why this is a free function: extracted from ``_create_batch_generator``
    so the test exercises the production assembly directly. A local
    stand-in in the test could pass even if this function deleted the
    ``ignore_eos`` branch.
    """
    stop_tokens: set[int] = (
        set() if sampling_params.ignore_eos else set(model_stop_tokens)
    )
    if sampling_params.stop_token_ids:
        stop_tokens.update(sampling_params.stop_token_ids)
    return stop_tokens


# Rows per tile in MLX's quantized matmuls; see
# ``Scheduler._prefill_tile_rows`` for the measurements behind it.
_PREFILL_TILE_ROWS = 32
# Decode-stall bound: prefill cost samples kept, the smallest chunk that
# counts as a sample, and the row-tokens assumed before any sample exists.
_PREFILL_COST_SAMPLES = 4
_PREFILL_COST_MIN_TOKENS = 32
_PREFILL_COST_COLD_ROW_TOKENS = 256
# GPU-hold bound: the chunk a long-context prefill starts with before any
# chunk has been timed.
_PREFILL_HOLD_COLD_CHUNK_TOKENS = 512
# Agent-session prefix policy (docs/engineering/decisions/
# 2026-09-27-agent-session-prefix-cache.md).
#
# A non-trimmable (hybrid recurrent-state) N-token prompt entry can only save
# the tokens between the stored message boundary and N over the boundary entry
# (an exact repeat cannot trim-one into it). When that gap is this small the
# second ~full-size entry is not worth its memory.
_BOUNDARY_SUPERSEDES_PROMPT_MAX_GAP = 64

# A prompt must share at least this many tokens with a stored entry, beyond
# what the lookup restored, before the prefill stores a snapshot at the end of
# the shared span. Below it the stored copy costs more than the prefill it
# would save.
_SHARED_PREFIX_SNAPSHOT_MIN_TOKENS = 1024
# Transient memory of a long prefill beyond its own KV (attention scores,
# chunk activations, recurrent scratch), as a multiple of the prompt's KV.
# Measured on Qwen3.5-9B-4bit, 23k-token cold prefill, 2048-token chunks:
# peak - weights = 3.2 GB for 0.75 GB of prompt KV (3.3x the KV beyond it).
_COLD_PREFILL_TRANSIENT_KV_MULTIPLE = 3.5
# Upper bound on prefill workspace growth per (query token x key token) per
# attention head, in fp32 score-matrix copies, used only to extrapolate beyond
# the longest context measured so far. Fused attention grows far less (35B MoE
# hybrid: ~9 bytes per query x key token in total). Non-fused attention
# materializes the score matrix with its scale/softcap/mask/softmax
# intermediates; a softcapped model measured ~7 fp32 copies live per head.
_PREFILL_ATTENTION_SCORE_COPIES = 8
# Live 35B MoE hybrid, calibrated 49k prefill: projected KV + workspace was
# 6.22 GB vs 6.29 GB peak growth from admission (two rows: 12.35 vs 12.04 GB).
# Step peak - active misses persistent non-KV growth (~0.2 GB at 49k).
_PREFILL_WORKSPACE_MEASURED_HEADROOM = 1.25
# Smallest chunk used to make a prompt fit beside the kept conversations.
# M4 Pro 48 GB, 35B MoE, 24k prompt: 2048 rows read it in 41.1 s with 35.4 GB
# at the peak, 1024 in 42.3 s with 34.1 GB, 512 in 44.7 s with 33.3 GB.
_PREFILL_KEEP_CACHE_CHUNK = 512
# Longest the engine waits for an evicted conversation to be written to disk.
_SPILL_FLUSH_SECONDS = 2.0
# Measured prefill shapes kept per model for pricing a prefill that runs alone.
_PREFILL_SHAPE_SAMPLES_MAX = 32


@dataclass
class SchedulerConfig:
    """Configuration for the scheduler."""

    # Maximum number of concurrent requests in the batch
    max_num_seqs: int = 256
    # BatchGenerator settings
    prefill_batch_size: int = 8
    completion_batch_size: int = 32
    prefill_step_size: int = 2048

    # Prefix cache settings
    enable_prefix_cache: bool = True
    prefix_cache_size: int = 100  # Max cached entries (legacy, ignored if memory-aware)

    # R15-P1 (task #303): radix-tree prefix-cache index. ``"radix"`` (the
    # default) wraps the memory-aware cache in a token trie that gives
    # O(prefix_len) lookups and accounts for cross-request prefix dedup
    # (the headline win on shared-system-prompt multi-tenant workloads:
    # Cursor / Claude-Code-style backends). ``"hash"`` falls back to the
    # legacy bisect-over-sorted-keys path — kept as an escape hatch in
    # case a regression is found in production. Has no effect unless
    # ``use_memory_aware_cache`` is True.
    prefix_cache_index: str = "radix"

    # Memory-aware cache settings (recommended for large models)
    use_memory_aware_cache: bool = True  # Use memory-based eviction
    cache_memory_mb: int | None = None  # None = auto-detect (20% of available RAM)
    cache_memory_percent: float = 0.20  # Fraction of available RAM if auto-detecting

    # KV cache quantization (reduces prefix cache memory). The
    # ``kv_cache_dtype`` field is the canonical R15 #300 knob — it
    # carries the operator-facing dtype string (``bf16`` / ``int8`` /
    # ``int4``) for observability (Prometheus gauge, startup banner).
    # ``kv_cache_quantization`` + ``_bits`` remain the wire-level
    # toggles that drive ``mlx_lm.QuantizedKVCache``; setters in
    # ``rapid_mlx.cli`` resolve dtype → (quantization, bits) via
    # :func:`rapid_mlx.kv_cache_dtype.dtype_to_quantization_bits` so the
    # two stay coherent.
    kv_cache_dtype: str = "bf16"
    kv_cache_quantization: bool = False
    kv_cache_quantization_bits: int = 8
    kv_cache_quantization_group_size: int = 64
    kv_cache_min_quantize_tokens: int = 256

    # TurboQuant KV cache compression (R15 Phase 4).
    #
    # ``kv_cache_turboquant`` is the legacy boolean toggle (PR #157).
    # ``kv_cache_turboquant_mode`` carries the V-only vs K8V4 selection:
    #   * ``"v4"``  — K=FP16, V=3-4bit Lloyd-Max (PR #157).
    #   * ``"k8v4"`` — K=8-bit Walsh-Hadamard, V=4-bit (this PR).
    # The boolean is kept for downstream callers that pre-date the mode
    # field; treat ``kv_cache_turboquant=True`` + mode unset as ``"v4"``.
    kv_cache_turboquant: bool = False
    kv_cache_turboquant_bits: int | None = None  # None = auto-select by head_dim
    kv_cache_turboquant_group_size: int = 32
    kv_cache_turboquant_mode: str = "v4"

    # R15-P1 (task #296): disk-backed KV checkpointing.
    # ``0`` (default) disables the feature so the scheduler hot-path never
    # touches the disk module. Opt-in only: each snapshot serializes the
    # FULL KV cache synchronously on the decode thread, which costs
    # O(context) per boundary — at 16k context on a 4B model one snapshot
    # is ~0.6s, degrading long-context decode by up to 45% (#1853). When
    # enabling, use a multiple of 256 to match MLX-LM's ``KVCache.step``
    # so the on-disk shape lines up with the in-memory shape on reload.
    # The disk cap is resolved at runtime via
    # ``RAPID_MLX_KV_CHECKPOINT_MAX_BYTES`` so a single field on the
    # SchedulerConfig is enough — see
    # :mod:`rapid_mlx.runtime.disk_kv_checkpoint`.
    kv_disk_checkpoint_interval: int = 0

    # Paged cache settings (experimental - for memory efficiency)
    use_paged_cache: bool = (
        False  # Use BlockAwarePrefixCache instead of PrefixCacheManager
    )
    paged_cache_block_size: int = 64  # Tokens per block
    max_cache_blocks: int = 1000  # Maximum number of cache blocks

    # #1103: bounded trim-free prefix reuse for hybrid (GatedDeltaNet /
    # Mamba MoE) models. 0 (default) keeps the #1075 drop-at-store policy;
    # N > 0 retains at most N recurrent-state entries for exact /
    # prefix-extension reuse (LRU-evicted among themselves). Appended AFTER
    # the pre-existing cache fields (codex #1103 NIT-5): keeps every field
    # that predates this PR at its original dataclass position so no future
    # positional ``SchedulerConfig(...)`` construction can silently rebind.
    hybrid_cache_entries: int = 0

    # Speculative decoding selection. "none" is baseline decode; "mtp"
    # installs the vendored mlx-lm PR #990 MTP draft/verify path through
    # the common speculative-config frontend.
    # Validated at SchedulerConfig construction in cli.py.
    spec_decode: str = "none"
    # Deprecated compatibility fields for external callers that constructed
    # SchedulerConfig(enable_mtp=...) before the unified speculative-config
    # migration. __post_init__ translates enable_mtp=True into spec_decode="mtp".
    enable_mtp: bool = False
    mtp_num_draft_tokens: int = 1
    mtp_optimistic: bool = False
    # R15-P1 #313: DFlash drafter HF path override. Empty string is the
    # "no override; defer to the side-registry" sentinel matching the
    # argparse default. When non-empty, the DFlash boot eligibility
    # check uses this path regardless of what the alias-side registry
    # would resolve.
    dflash_drafter_path: str = ""

    # (0.9.13 PR-A ``mtp_sidecar`` / ``mtp_model_type`` fields
    # intentionally live at the END of this dataclass — see the
    # tail comment below ``pflash_config``. Codex round-F BLOCKING
    # #1 flagged that adding them in the middle shifted every
    # subsequent positional argument.)

    # SuffixDecoding — drafter-free speculative decoding using a suffix
    # tree over prompt + generated tokens. Predicts repeated patterns
    # (tool boilerplate, JSON schemas, ReAct loops) at zero drafter
    # cost. Pure-attention only; the architecture allowlist is enforced
    # via ``ModelConfig.supports_spec_decode`` at install time.
    enable_suffix_decoding: bool = False
    suffix_max_draft: int = 8  # Max draft tokens per step (verify cost ∝ this)
    suffix_max_suffix_len: int = 4  # Longest k-gram indexed for matching
    suffix_min_confidence: float = 0.3  # Vote confidence floor before truncating
    # Skip the verify forward when the drafter returned fewer than this
    # many tokens. Single-token drafts are common on free-form chat where
    # the drafter sees a weak match — verify cost dominates the small
    # win. Default 2 keeps chat near regression-floor while still
    # accepting most useful drafts on tool/JSON workloads.
    suffix_min_draft_len: int = 2

    # Admission control: hard cap on concurrent in-flight requests
    # (queued + running). A buggy client (or simple fork bomb) used to
    # be able to OOM the Metal allocator and crash the server for all
    # other clients; ``add_request`` now raises ``BackpressureError``
    # at the cap and routes return 503 with Retry-After. Default 256
    # provides ample queue depth on top of ``max_num_seqs`` — waiting
    # requests only carry their tokenised prompt, not KV cache state,
    # so the memory cost of a queue is small even when ``max_num_seqs``
    # is constrained. Operators who want admission to mirror
    # ``max_num_seqs`` exactly can pass ``--max-concurrent-requests``
    # (codex R7 flagged the gap; the explicit override resolves it
    # without breaking existing tests that intentionally send more
    # requests than ``max_num_seqs`` to exercise the queue).
    max_concurrent_requests: int = 256

    # D-METAL-CAP: GPU memory utilization cap used for admission-time
    # enforcement. ``mx.set_memory_limit`` is documented as a guideline —
    # MLX will quietly grow PAST the limit while system RAM is
    # available, so the user's ``--gpu-memory-utilization 0.45`` request
    # is silently violated on big-RAM hosts (a 256 GB M3 Ultra actually
    # grew Metal active to ~179 GB on a single 32k-prefill before macOS
    # paged). The scheduler therefore re-enforces the cap in Python at
    # admission and at the periodic memory-pressure check. ``0.0``
    # disables the soft check (back-compat default; engines populate
    # this from ``EngineConfig.gpu_memory_utilization`` via
    # ``BatchedEngine``).
    gpu_memory_utilization: float = 0.0
    # D-METAL-PFX: pressure threshold above which the scheduler
    # proactively evicts prefix-cache entries (LRU) to release Metal
    # slabs. Expressed as a fraction of the hard cap. Default 0.9 keeps
    # a 10% safety margin below the cap, wide enough that one large
    # prefill on a half-empty cache will not trigger a thrash loop.
    # The D-METAL-PFX regression repro was tracked in the 0.8-era
    # local TODO, since removed — see git history.
    metal_pressure_evict_fraction: float = 0.9

    # D-METAL-CAP (codex round 3 BLOCKING #1): conservative per-token
    # KV-cache reservation, in bytes per (prompt+output) token. When
    # ``> 0``, ``_enforce_metal_cap_at_admission`` adds
    # ``(num_prompt_tokens + max_tokens) × kv_bytes_per_token`` to the
    # current ``mx.get_active_memory`` reading and compares the SUM
    # to the cap — so a single large prefill that would have grown
    # active PAST the cap is rejected BEFORE the allocation happens,
    # not just after. Without this, admission compares only current
    # active vs cap, which lets a 32k-prefill request slip through
    # when active is currently below cap and then allocate past it.
    # Default ``0`` keeps back-compat (the cheap current-active-only
    # check still runs); operators who want belt-and-suspenders can
    # set a model-tuned value (e.g. 35B-8bit ≈ 1_300_000). Sanity
    # tip: ``num_layers × 2 × hidden_dim × dtype_bytes`` is the
    # per-token KV size for an attention-only model.
    metal_cap_kv_bytes_per_token: int = 0

    # PFlash long-prompt prefill compression (#287). Disabled by default;
    # see rapid_mlx/pflash.py for the design notes and the prefix-cache
    # bypass on compressed requests.
    pflash_config: PFlashConfig = field(default_factory=PFlashConfig)

    # External MTP sidecar path for the Gemma 4 assistant-drafter route
    # (``--speculative-config '{"method":"mtp","model":"<path>"}'``).
    # ``None`` (the default) matches the pre-0.9.13 shape where
    # a missing sidecar only supported Qwen3.5/3.6 native-MTP
    # (i.e. MTP baked into the target checkpoint). When set, the
    # scheduler routes through ``dispatch_mtp_inject(model,
    # model_type, mtp_sidecar=<path>)`` at boot, which grafts the
    # sidecar's ~4-layer drafter onto the target before the
    # server-side MTP hot loop is installed. Accepts either a local
    # safetensors directory or an HF repo id — resolution is deferred
    # to ``dispatch_mtp_inject`` (which itself defers to
    # ``mlx_lm.utils.load`` for HF resolution). See
    # ``rapid_mlx/spec_decode/mtp/detect.py::detect_mtp_eligibility``
    # for how CLI eligibility flips on a non-None value.
    #
    # Codex round-F BLOCKING #1: this field (and ``mtp_model_type``
    # below) live at the very END of the dataclass so no earlier
    # positional argument gets shifted. Adding them in the middle
    # of the field list would silently rebind any positional caller
    # that follows the SuffixDecoding fields.
    mtp_sidecar: str | None = None

    # 0.9.13 PR-A codex round-E blocker #2: CLI-resolved
    # ``config.json::model_type`` for the target model, threaded down
    # from the CLI so the engine's model-load-thread dispatch step
    # does not re-read config.json (which can race with the CLI's
    # asyncio-thread read in offline / gated-cache environments and
    # spuriously report the model_type as unresolvable). ``None`` is
    # the "not yet resolved" sentinel — the engine will fall back to
    # a best-effort HF cache lookup, which preserves pre-0.9.13
    # behaviour for callers who never set this field.
    #
    # When the CLI populates this field, the engine can hard-fail
    # on ANY dispatch mismatch (unresolved / no-inject / rejected)
    # because the CLI has already vetted the config; a soft-fail
    # there would silently downgrade an operator-requested feature.
    mtp_model_type: str | None = None

    # 0.9.13 PR-B: Ollama-style EV depth controller knobs. ``mtp_max_k``
    # is the hard ceiling on the per-round draft depth the controller
    # may select. K=0 parks the drafter; K=1..3 use chained MTP with
    # per-position rollback on hybrid SSM targets.
    # ``mtp_disable_auto_k`` fixes depth at ``mtp_max_k`` for A/B benching.
    mtp_max_k: int = 3
    mtp_disable_auto_k: bool = False

    # Opt-in prompt-deterministic RESPONSE CACHE (exact-match short-circuit).
    # 0 (default) disables it entirely — no store, no lookup, zero behavior
    # change. N > 0 LRU-bounds the cache to N fully-computed deterministic
    # responses so a completely repeated greedy request returns the stored
    # completion verbatim, zero GPU decode. Distinct from the prefix/KV cache
    # (which reuses prefix STATE); this returns the whole stored completion.
    # Consumed at the route layer (``rapid_mlx/response_cache.py`` singleton,
    # configured at serve boot), not by the scheduler hot loop — kept on
    # SchedulerConfig purely so the CLI plumbs it through the same
    # construction sites as every other cache knob.
    #
    # Keep newly-added fields below the historical configuration surface:
    # positional ``SchedulerConfig(...)`` construction binds by position, so
    # appending avoids shifting the position of any existing field.
    response_cache_entries: int = 0

    # Enables the N-1 snapshot strategy for models whose cache state can be
    # continued at an exact prefix but cannot safely trim an exact full-prompt
    # hit by one token. Kept separate from ``hybrid_cache_entries`` because
    # that retention bound is also useful to callers with ordinary caches.
    non_trimmable_exact_prefix_reuse: bool = False

    # DeepSeek V4's checkpoint-native DSpark block drafter. This stays at the
    # end of the dataclass field list to preserve positional compatibility.
    dspark_num_speculative_tokens: int = 5

    # Long-context prefill guard. mlx-lm already processes one bounded prompt
    # chunk per BatchGenerator.next() and materializes cache state between
    # chunks. What it cannot know is how much unified-memory headroom the
    # surrounding server (model + retained prefixes + other requests) has.
    # Appended here to preserve positional SchedulerConfig compatibility.
    adaptive_prefill: bool = True
    adaptive_prefill_min_tokens: int = 32_768
    adaptive_prefill_min_chunk_size: int = 256

    # APPEND-ONLY TAIL: this dataclass is constructed positionally by
    # external callers, so every new field from here onward must stay at
    # the end (see the note above ``mtp_sidecar``).
    #
    # Checkpoint identity for the MTP depth-controller registry, which is
    # process-global and survives a model swap. Without it the key falls
    # back to the model's SHAPE, and two checkpoints that share an
    # architecture, quantization and MTP-head size — different weights,
    # different acceptance profiles — collapse onto one controller, so
    # one model's observations steer the other's depth selection. Also
    # published as the ``model_id`` label on
    # ``rapid_mlx_spec_decode_k_cost_ms``.
    model_name: str | None = None

    # Opt-in dynamic-resolution bounds for MLLM image preprocessing.
    # Appended to preserve positional SchedulerConfig compatibility.
    # Zero preserves the processor/model defaults exactly.
    vision_min_pixels: int = 0
    vision_max_pixels: int = 0

    # Opt-in idle prefix-cache release. ``None`` lets the engine read
    # RAPID_MLX_IDLE_CACHE_CLEAR_SECONDS; 0 explicitly disables it.
    idle_cache_clear_seconds: float | None = None

    # Independent MLLM vision admission budget. ``None`` preserves legacy
    # programmatic behavior by letting BatchedEngine use prefill_step_size.
    # CLI frontends always resolve this explicitly so profile-selected chunks
    # can retain the safe MLLM default without taking control from operators.
    vision_prefill_token_budget: int | None = None

    # Default-off continuous self-MTP data-plane selection.
    mtp_continuous_batching: bool = False

    # APPEND-ONLY: explicit policy attestation for live cohort joins and
    # per-lane detach.  ``mtp_continuous_batching`` selects the feature;
    # this independent flag permits membership mutation only when the loaded
    # model descriptor and runtime also attest it.
    mtp_allow_dynamic_membership: bool = False

    # True when quantization was an operator-explicit request (CLI flag /
    # control-plane) rather than an auto/profile default (#78). Lane
    # capability gates hard-fail explicit requests they cannot honor
    # (before the server reports ready) instead of silently serving bf16.
    # APPEND-ONLY: kept at the tail so the historical positional prefix
    # (``model_name`` / ``vision_min_pixels`` / ``vision_max_pixels``) is
    # not shifted — see ``test_scheduler_config_preserves_the_historical_
    # positional_prefix``.
    kv_cache_dtype_explicit: bool = False

    # Opt-in queue discipline for prompt-slot admission. ``fcfs`` preserves
    # the historical zero-scan path. ``shortest_validated_tail`` keeps excess
    # requests in Rapid's queue and grants an open prompt slot to the request
    # with the least cache-validated work. Appended for positional callers.
    scheduling_policy: str = "fcfs"
    # Bound how many compatible grants may pass over one request before it is
    # forced into the next available slot. Only used by the opt-in policy.
    scheduling_max_deferrals: int = 8

    # Singleton no-rebatch fast path for the serialized MLLM lane (default
    # ``"auto"``). ``"auto"`` skips the per-request cache merge for
    # structural B=1 batches whose cache leaves qualify under the
    # eligibility contract enforced in ``MLLMBatchGenerator``; ``"off"`` is
    # the operator rollback that always takes the legacy merge/rebatch
    # path. Typed config value on purpose — the decode hot path never
    # consults an environment variable. Appended for positional callers.
    mllm_singleton_fastpath: str = "auto"

    # Prior-turn media boundary store/lookup for the serialized MLLM lane
    # (default ``"auto"``). ``"auto"`` snapshots each eligible media
    # prefill's stable turn boundary and resumes it on strict-prefix
    # verification; ``"off"`` disables both store and lookup so the lane
    # stays exactly on the cold image path. Appended for positional callers.
    mllm_media_prefix_cache: str = "auto"

    # True when the operator passed ``--cache-memory-percent`` explicitly.
    # The agent-session budget floor then never raises their value (a
    # warning names the floor instead); it applies only to the default
    # percent. ``cache_memory_mb`` is always explicit and is never raised.
    # Appended for positional callers.
    cache_memory_percent_explicit: bool = False

    # A manually chosen serving window may exceed the automatic KV budget.
    # Keep an explicitly requested --gpu-memory-utilization cap authoritative.
    # Appended to preserve the positional SchedulerConfig prefix.
    allow_context_overcommit: bool = False

    # Shared-prefix wait: a request whose prompt shares at least this many
    # not-yet-cached tokens with a request that is still prefilling waits for
    # that request's prompt state instead of recomputing the shared part
    # beside it. ``0`` disables the wait. Appended for positional callers.
    shared_prefix_wait_tokens: int = 1024

    # Decode-stall bound for prefill beside live decode. mlx-lm runs one
    # decode step and then one prompt chunk per ``BatchGenerator.next()``, so
    # a decoding request waits a whole chunk between tokens while a long
    # prompt prefills next to it. While at least one row is decoding, the
    # chunk is capped so its predicted time stays near this target, and decode
    # runs alone after it until the writing sessions have had their share of
    # time; an uncontended prefill keeps the configured chunk. ``0`` disables
    # both.
    # Appended for positional callers.
    decode_stall_target_ms: float = 250.0
    # Smallest chunk the cost estimate may select (per prefilling row). The
    # last chunk before a grid position can still be shorter.
    decode_stall_min_chunk_size: int = 64

    # Appended to preserve positional callers; explicit depths bypass the lattice.
    mtp_depth_explicit: bool = False

    # GPU-hold bound for long-context prefill. One prompt chunk is one
    # uninterrupted stretch of GPU work whose time grows with the context
    # already in the cache, and macOS stops GPU work that holds the device
    # too long on a machine that is also driving a display. Smaller chunks
    # cost throughput (about a quarter at 137k tokens on an M3 Ultra), so the
    # bound arms only after the server has seen that stop once. From then on,
    # past ``adaptive_prefill_min_tokens``, the chunk is halved until its
    # predicted time, from the last timed chunk, is near this target (never
    # below ``adaptive_prefill_min_chunk_size``). ``0`` disables the bound.
    # Appended for positional callers.
    prefill_gpu_hold_target_ms: float = 1000.0

    # ``None`` picks the size from the free disk space (the ``serve`` default).
    prefix_cache_disk_gb: float | None = 0.0
    # Resolved by the loaded engine from its pinned persistence identity.
    prefix_cache_snapshot_dir: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.prefill_gpu_hold_target_ms, bool)
            or not isinstance(self.prefill_gpu_hold_target_ms, (int, float))
            or not math.isfinite(self.prefill_gpu_hold_target_ms)
            or self.prefill_gpu_hold_target_ms < 0
        ):
            raise ValueError("prefill_gpu_hold_target_ms must be finite and >= 0")
        if (
            isinstance(self.shared_prefix_wait_tokens, bool)
            or not isinstance(self.shared_prefix_wait_tokens, int)
            or self.shared_prefix_wait_tokens < 0
        ):
            raise ValueError("shared_prefix_wait_tokens must be an integer >= 0")
        if (
            isinstance(self.decode_stall_target_ms, bool)
            or not isinstance(self.decode_stall_target_ms, (int, float))
            or not math.isfinite(self.decode_stall_target_ms)
            or self.decode_stall_target_ms < 0
        ):
            raise ValueError("decode_stall_target_ms must be finite and >= 0")
        if (
            isinstance(self.decode_stall_min_chunk_size, bool)
            or not isinstance(self.decode_stall_min_chunk_size, int)
            or self.decode_stall_min_chunk_size < 1
        ):
            raise ValueError("decode_stall_min_chunk_size must be a positive integer")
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
        if self.scheduling_policy not in ("fcfs", "shortest_validated_tail"):
            raise ValueError(
                "scheduling_policy must be 'fcfs' or 'shortest_validated_tail'"
            )
        if (
            isinstance(self.scheduling_max_deferrals, bool)
            or not isinstance(self.scheduling_max_deferrals, int)
            or self.scheduling_max_deferrals < 1
        ):
            raise ValueError("scheduling_max_deferrals must be a positive integer")
        if not isinstance(self.mtp_continuous_batching, bool):
            raise ValueError("mtp_continuous_batching must be a boolean")
        if not isinstance(self.mtp_allow_dynamic_membership, bool):
            raise ValueError("mtp_allow_dynamic_membership must be a boolean")
        if self.mtp_continuous_batching and self.spec_decode != "mtp":
            raise ValueError("mtp_continuous_batching requires spec_decode='mtp'")
        if self.mtp_allow_dynamic_membership and not self.mtp_continuous_batching:
            raise ValueError(
                "mtp_allow_dynamic_membership requires mtp_continuous_batching"
            )
        if (
            self.vision_prefill_token_budget is not None
            and self.vision_prefill_token_budget <= 0
        ):
            raise ValueError("vision_prefill_token_budget must be positive")
        if self.vision_min_pixels < 0 or self.vision_max_pixels < 0:
            raise ValueError("vision pixel bounds must be non-negative")
        if (
            self.vision_min_pixels
            and self.vision_max_pixels
            and self.vision_min_pixels > self.vision_max_pixels
        ):
            raise ValueError("vision_min_pixels must not exceed vision_max_pixels")
        if self.response_cache_entries < 0:
            raise ValueError("response_cache_entries must be >= 0")
        if self.idle_cache_clear_seconds is not None and (
            not math.isfinite(self.idle_cache_clear_seconds)
            or self.idle_cache_clear_seconds < 0
        ):
            raise ValueError("idle_cache_clear_seconds must be finite and >= 0")
        if self.enable_mtp:
            import warnings

            if self.spec_decode not in ("none", "mtp"):
                raise ValueError(
                    "SchedulerConfig(enable_mtp=True) conflicts with "
                    f"spec_decode={self.spec_decode!r}; pass only one "
                    "speculative decoding method."
                )
            warnings.warn(
                "SchedulerConfig(enable_mtp=True) is deprecated; pass "
                "SchedulerConfig(spec_decode='mtp') instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            self.spec_decode = "mtp"
            self.mtp_max_k = max(1, int(self.mtp_num_draft_tokens))

        if self.spec_decode == "suffix":
            # Enable the drafter-free suffix path implicitly (matches the
            # public docs' promise for ``spec_decode='suffix'``), but keep
            # ``spec_decode='suffix'`` as the canonical selector so callers
            # reading the value back observe what they passed in
            # (codex R3: silent rewrite to ``'none'`` was UX drift).
            self.enable_suffix_decoding = True

        if self.spec_decode not in (
            None,
            "none",
            "mtp",
            "dflash",
            "dspark",
            "suffix",
        ):
            raise ValueError(
                f"SchedulerConfig(spec_decode={self.spec_decode!r}) is not "
                "supported; expected one of 'none', 'mtp', 'dflash', "
                "'dspark', or 'suffix'."
            )
        if self.dspark_num_speculative_tokens <= 0:
            raise ValueError("dspark_num_speculative_tokens must be > 0")
        if self.mtp_optimistic and self.spec_decode == "mtp":
            # Unified spec-decode interface (PR #1050) always routes MTP
            # through the vendored ``mtp_generate_step`` hot loop, which
            # does not honour the pre-migration ``mtp_optimistic`` knob.
            # Silently ignoring it was a UX drift (codex R2); hard-reject
            # so callers cannot mistakenly believe optimistic MTP is live.
            raise ValueError(
                "SchedulerConfig(mtp_optimistic=True) is not supported "
                "under the unified spec-decode interface — the vendored "
                "MTP installer does not implement optimistic mode. "
                "Remove the flag."
            )

        active_methods: list[str] = []
        if self.spec_decode not in (None, "none"):
            active_methods.append(str(self.spec_decode))
        if self.enable_suffix_decoding:
            active_methods.append("suffix")
        if len(set(active_methods)) > 1:
            raise ValueError(
                "SchedulerConfig selects multiple speculative decoding "
                f"methods ({', '.join(active_methods)}); pass only one "
                "speculative decoding method."
            )
        if (self.dflash_drafter_path or "").strip() and (
            self.enable_suffix_decoding
            or self.spec_decode not in (None, "none", "dflash")
        ):
            raise ValueError(
                "SchedulerConfig(dflash_drafter_path=...) conflicts with "
                f"spec_decode={self.spec_decode!r}; pass only one "
                "speculative decoding method."
            )

        # PFlashConfig is dataclass(frozen=True), so .validate() returns
        # a new instance; reassign so the SchedulerConfig holds the
        # validated copy. Done in __post_init__ to keep callers from
        # threading .validate() through every construction site.
        self.pflash_config = self.pflash_config.validate()


@dataclass
class SchedulerOutput:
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


def _install_dense_sampler_fastpath(batch_gen: "BatchGenerator") -> None:
    """Swap to mlx-lm's batched sampler fast path when the running batch
    is homogeneous in sampling params.

    mlx-lm's ``GenerationBatch._step`` (``mlx_lm/generate.py:1320``) takes
    a per-row Python loop + ``mx.concatenate`` whenever
    ``any(self.samplers)`` is True. The Scheduler attaches a per-request
    sampler on every ``insert(...)``, so that branch is taken for every
    multi-request batch — bypassing the fast ``fallback_sampler(logprobs)``
    path that runs sampling once on ``[B, vocab]``.

    When every entry in ``self.samplers`` is the same callable instance,
    sampling is mathematically identical to invoking that one callable on
    the full ``[B, vocab]`` matrix (mlx-lm's ``apply_top_p`` /
    ``apply_min_p`` / ``apply_top_k`` / ``categorical_sampling`` all
    operate row-wise along ``axis=-1``). The Scheduler interns samplers
    via ``_get_request_sampler``, so identity-equality of the entries in
    ``self.samplers`` already implies value-equality of the sampling
    params — no separate key check needed.

    Heterogeneous batches (mixed temp/top_p across requests) fall back to
    mlx-lm's original per-row loop — correctness preserved.

    Companion to ``MLLMBatchGenerator._step`` fast path in
    ``mllm_batch_generator.py`` (PR #519). This installs the same shape
    on the dense LLM path that lives inside mlx-lm.
    """
    import types

    gen_batch = getattr(batch_gen, "_generation_batch", None)
    if gen_batch is None or not hasattr(gen_batch, "_step"):
        return

    # ``gen_batch._step`` may already be a bound method (vanilla mlx-lm)
    # OR a plain closure replaced by ``_install_suffix_decoding`` (which
    # writes ``gb._step = _suffix_step`` — see the assignment in that
    # function). Both shapes accept zero args (the closure closes over
    # ``gb``; the bound method already carries ``self``), so calling
    # ``orig_step()`` without args works for either.
    orig_step = gen_batch._step

    def patched_step(self):
        samplers = self.samplers
        # B=1 included (bench-tuning 2026-08-12): a single per-request
        # sampler still forces mlx-lm's per-row branch — one slice, one
        # sampler closure call, one mx.concatenate of a single element —
        # every decode step. The fallback swap below is mathematically
        # identical at any batch size.
        if samplers and len(samplers) >= 1:
            first = samplers[0]
            if first is not None and all(s is first for s in samplers[1:]):
                saved_samplers = self.samplers
                saved_fallback = self.fallback_sampler
                self.samplers = [None] * len(samplers)
                self.fallback_sampler = first
                try:
                    return orig_step()
                finally:
                    self.samplers = saved_samplers
                    self.fallback_sampler = saved_fallback
        return orig_step()

    gen_batch._step = types.MethodType(patched_step, gen_batch)
    logger.info("[dense_sampler_fastpath] installed on BatchGenerator")


def _mtp_controller_key(model_name: str | None, sidecar: str | None) -> str | None:
    """Combine target and drafter identity into one controller key.

    The depth controller learns an acceptance profile, and acceptance is
    a property of the target/drafter PAIR — the same target served with a
    different sidecar head accepts differently. The registry is
    process-global and is never reset in production, so keying on the
    target alone would let the first sidecar's profile drive depth
    selection for a second one after a reload.

    ``None`` when there is no target name, which hands the caller over to
    the shape-derived fallback rather than keying on a bare sidecar path.

    The pair is length-prefixed so the encoding is injective: a bare
    ``"{target}+mtp:{sidecar}"`` join made target ``"a+mtp:b"`` (no sidecar)
    alias target ``"a"`` with sidecar ``"b"`` — two unrelated models sharing
    one controller. Prefixing the target with its length makes the target
    boundary exact, so no two distinct (target, sidecar) inputs — including
    the no-sidecar case — can collide (codex #1441).
    """
    if not model_name:
        return None
    if not sidecar:
        return f"{len(model_name)}:{model_name}"
    return f"{len(model_name)}:{model_name}+mtp:{sidecar}"


def _ensure_request_mtp_counter(request: Any):
    """Return the counter owned by one request, creating it lazily."""
    from .spec_decode.mtp.accept_counter import MTPAcceptCounter

    counter = getattr(request, "_mtp_accept_counter", None)
    if counter is None:
        counter = MTPAcceptCounter()
        request._mtp_accept_counter = counter
    return counter


def _install_continuous_mtp_router(
    batch_gen: "BatchGenerator",
    model: Any,
    config: SchedulerConfig,
    *,
    requests: dict[str, Any] | None = None,
    uid_to_request_id: dict[int, str] | None = None,
    free_bytes_getter: Any = None,
    stop_tokens: set[int] | frozenset[int] = frozenset(),
) -> bool:
    """Install the live continuous-MTP coordinator after static admission.

    The integration deliberately diverts ``BatchGenerator.next`` rather than
    ``GenerationBatch._step``.  One continuous transaction can deliver a
    variable number of tokens for several uids, which is already legal at the
    outer response-list boundary but cannot be represented by ``_step``'s
    one-token-per-row return value.  The vendored single-uid ``_step`` remains
    installed underneath and therefore serves only queued lanes this router
    leaves on the legacy/plain path.

    Refusal and runtime assembly both happen before mutation.  The next-level
    coordinator is the authoritative data plane for admitted uids.
    """
    import types

    from .spec_decode.mtp.batched import (
        LaneAdmission,
        SamplingContract,
        assess_lane,
    )
    from .spec_decode.mtp.continuous_driver import ContinuousMTPDriver
    from .spec_decode.mtp.continuous_engine import SelfMTPLaneSpec, SelfMTPSampling
    from .spec_decode.mtp.continuous_routing import (
        ContinuousMTPIntegrationRoute,
        ContinuousMTPRequestMetadata,
        plan_router_install,
    )
    from .spec_decode.mtp.continuous_runtime import (
        assemble_continuous_self_mtp_runtime,
    )

    # The next-level diversion depends on mlx-lm 0.31's explicit prompt queue.
    # Older generators retain the vendored/plain path without partial mutation.
    if not hasattr(batch_gen, "_unprocessed_sequences") or not callable(
        getattr(batch_gen, "next", None)
    ):
        logger.warning(
            "[MTP-continuous] BatchGenerator lacks the 0.31 queue/next surface; "
            "retaining vendored MTP/plain decode"
        )
        return False

    cache_quantized = bool(
        getattr(config, "kv_cache_quantization", False)
        or getattr(config, "kv_cache_turboquant", False)
        or getattr(config, "kv_cache_dtype", "bf16") != "bf16"
    )
    max_lanes = min(
        int(getattr(config, "max_num_seqs", 4)),
        int(getattr(config, "completion_batch_size", 32)),
    )
    if max_lanes < 1:
        logger.warning(
            "[MTP-continuous] completion capacity has no lanes; retaining "
            "vendored MTP/plain decode"
        )
        return False
    # ``num_speculative_tokens`` reaches the singleton verifier as
    # ``mtp_max_k``; the cohort planner used to ignore it and always start from
    # the policy default of 2.  Hand the request to the planner, which clamps
    # it to the attested recursive draft depth, so K=1 is reachable on hosts
    # where the verify forward is cheap per position but the per-cycle
    # overhead is not.
    requested_depth = getattr(config, "mtp_max_k", 2)
    decision = plan_router_install(
        model,
        enabled=getattr(config, "mtp_continuous_batching", False),
        cache_quantized=cache_quantized,
        cache_windowed=bool(getattr(config, "use_paged_cache", False)),
        max_lanes=max_lanes,
        max_draft_tokens=requested_depth,
        # Preserve the mature singleton verifier for one-user traffic.  The
        # continuous coordinator pays for ragged bookkeeping even at B=1 and
        # is admitted only when there is real batching work to amortize it.
        min_batch_lanes=2,
        allow_dynamic_membership=bool(
            getattr(config, "mtp_allow_dynamic_membership", False)
        ),
    )
    if not decision.admitted or decision.router is None:
        logger.warning(
            "[MTP-continuous] planning router refused; retaining %s: %s",
            decision.fallback.value,
            "; ".join(decision.reasons),
        )
        return False

    try:
        runtime = assemble_continuous_self_mtp_runtime(
            model,
            allow_dynamic_membership=bool(
                getattr(config, "mtp_allow_dynamic_membership", False)
            ),
        )
    except Exception as exc:  # noqa: BLE001 - fail closed at optional install
        logger.warning(
            "[MTP-continuous] runtime assembly refused; retaining vendored "
            "MTP/plain decode: %s",
            exc,
        )
        return False

    router = decision.router
    assert router is not None
    original_next = batch_gen.next
    original_close = getattr(batch_gen, "close", None)
    original_remove = getattr(batch_gen, "remove", None)
    response_type = getattr(type(batch_gen._generation_batch), "Response", None)
    if response_type is None:
        logger.warning(
            "[MTP-continuous] GenerationBatch.Response is unavailable; "
            "retaining vendored MTP/plain decode"
        )
        return False
    # Only now is a cohort going to run, so only now is a clamped depth worth
    # a warning.  The generator is recreated during the server's life, so
    # say it once per process and keep later installs at debug level.
    global _CONTINUOUS_MTP_DEPTH_CLAMP_WARNED
    if (
        decision.draft_tokens is not None
        and decision.requested_draft_tokens is not None
        and decision.draft_tokens != decision.requested_draft_tokens
    ):
        _level = (
            logging.DEBUG if _CONTINUOUS_MTP_DEPTH_CLAMP_WARNED else logging.WARNING
        )
        _CONTINUOUS_MTP_DEPTH_CLAMP_WARNED = True
        logger.log(
            _level,
            "[MTP-continuous] num_speculative_tokens=%d exceeds the supported "
            "continuous draft depth; the cohort drafts %d per lane (the "
            "singleton verifier keeps max_k=%d)",
            decision.requested_draft_tokens,
            decision.draft_tokens,
            decision.requested_draft_tokens,
        )

    def _response_factory(**kwargs):
        # Response fields vary across mlx-lm 0.31 patch levels. Build exactly
        # the installed constructor surface, fill newly required bookkeeping
        # fields with their neutral value, then attach Rapid-only sidecars.
        parameters = inspect.signature(response_type).parameters
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        constructor = {}
        extras = {}
        for name, value in kwargs.items():
            if accepts_kwargs or name in parameters:
                constructor[name] = value
            else:
                extras[name] = value
        for name, parameter in parameters.items():
            if (
                name not in constructor
                and parameter.default is inspect.Parameter.empty
                and parameter.kind
                in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            ):
                constructor[name] = None
        response = response_type(**constructor)
        for name, value in extras.items():
            setattr(response, name, value)
        return response

    def _cache_offset(value: Any) -> int:
        children = getattr(value, "caches", None)
        if isinstance(children, (list, tuple)):
            return max((_cache_offset(child) for child in children), default=0)
        try:
            return max(0, int(getattr(value, "offset", 0) or 0))
        except (TypeError, ValueError):
            return 0

    def _free_bytes() -> int:
        if not callable(free_bytes_getter):
            return 0
        try:
            return max(0, int(free_bytes_getter()))
        except Exception:  # noqa: BLE001 - advisory admission telemetry
            return 0

    def _metadata(sequence: Any):
        if len(sequence) < 8:
            return None
        uid, segments, maximum, caches, history, _sampler, processors, _matcher = (
            sequence[:8]
        )
        request_id = None if uid_to_request_id is None else uid_to_request_id.get(uid)
        if request_id is None:
            return None
        request = None if requests is None else requests.get(request_id)
        if request is None:
            return None
        prompt = tuple(int(token) for segment in segments for token in segment)
        if not prompt:
            return None
        params = request.sampling_params
        greedy = float(params.temperature) == 0.0
        # The continuous wrapper commits an accepted burst before the driver
        # drains it one token per scheduler call.  A scheduler-owned text stop
        # or tool-loop abort could therefore terminate after only a prefix of
        # that committed burst, leaving the detached cache ahead of visible
        # delivery.  Keep those requests on the legacy/plain path until the
        # driver has an explicit post-commit rewind acknowledgement surface.
        scheduler_owned_termination = bool(params.stop) or bool(request.has_tools)
        cache_ready = not history and not any(_cache_offset(cache) for cache in caches)
        capability = getattr(type(caches[0]), "__name__", "") if caches else ""
        cache_quantized = "quantized" in capability.lower()
        cache_windowed = any(
            marker in capability.lower() for marker in ("rotating", "window", "sink")
        )
        return ContinuousMTPRequestMetadata(
            lane_id=request_id,
            uid=int(uid),
            prompt_tokens=prompt,
            max_tokens=int(maximum),
            stop_tokens=frozenset(stop_tokens),
            sampling=SamplingContract(
                greedy=greedy,
                has_logits_processors=bool(processors) or scheduler_owned_termination,
                uses_xtc=False,
            ),
            temperature=float(params.temperature),
            base_bytes=sum(int(getattr(cache, "nbytes", 0)) for cache in caches),
            bytes_per_draft_token=0,
            cache_ready=cache_ready,
            cache_quantized=cache_quantized,
            cache_windowed=cache_windowed,
        )

    def _queued_candidates():
        candidates = []
        for sequence in tuple(batch_gen._unprocessed_sequences):
            metadata = _metadata(sequence)
            if metadata is not None:
                candidates.append((sequence, metadata))
        return candidates

    def _remove_queued(uids: set[int]) -> None:
        batch_gen._unprocessed_sequences = deque(
            sequence
            for sequence in batch_gen._unprocessed_sequences
            if int(sequence[0]) not in uids
        )

    driver: ContinuousMTPDriver | None = None
    # Dynamic joins leave the base queue before their cache preparation runs at
    # the next driver boundary.  Retain the exact source tuples until that
    # boundary succeeds so a deferred admission failure can restore ownership.
    staged_join_sequences: dict[int, Any] = {}

    def _stage_initial() -> None:
        nonlocal driver
        global _CONTINUOUS_MTP_OCCUPANCY_SKIP_LOGGED
        candidates = _queued_candidates()
        if not candidates:
            return
        # Include scheduler requests awaiting insertion, plain decode, and
        # in-flight prefill: never split a burst into a cohort plus plain overflow.
        occupancy = max(
            len(candidates)
            + sum(
                len(getattr(getattr(batch_gen, name, None), "uids", ()))
                for name in ("_generation_batch", "_prompt_batch")
            ),
            len(requests) if requests is not None else 0,
        )
        if occupancy > _CONTINUOUS_MTP_MAX_COHORT_LANES:
            level = (
                logging.DEBUG if _CONTINUOUS_MTP_OCCUPANCY_SKIP_LOGGED else logging.INFO
            )
            _CONTINUOUS_MTP_OCCUPANCY_SKIP_LOGGED = True
            logger.log(
                level,
                "[MTP-continuous] skipping cohort formation: occupancy=%d exceeds "
                "cap=%d; retaining plain batched decode",
                occupancy,
                _CONTINUOUS_MTP_MAX_COHORT_LANES,
            )
            return
        metadata = [item[1] for item in candidates]
        routed = router.plan(metadata, free_bytes=_free_bytes())
        if routed.route is not ContinuousMTPIntegrationRoute.CONTINUOUS_PLANNED:
            return
        specs = []
        for lane in routed.cohort:
            request_id = (
                None
                if uid_to_request_id is None
                else uid_to_request_id.get(lane.spec.uid)
            )
            request = (
                None
                if requests is None or request_id is None
                else requests.get(request_id)
            )
            counter = (
                _ensure_request_mtp_counter(request) if request is not None else None
            )
            specs.append(replace(lane.spec, accept_counter=counter))
        selected = {spec.uid for spec in specs}
        try:
            candidate_driver = ContinuousMTPDriver.create(
                specs,
                runtime,
                stop_tokens={lane.spec.uid: lane.stop_tokens for lane in routed.cohort},
                response_factory=_response_factory,
            )
        except Exception as exc:  # noqa: BLE001 - optional route fails closed
            # Admission is transactional: until preparation succeeds, the
            # ordinary queue remains the owner of every selected request.  The
            # base generator can therefore process them on this same call
            # instead of losing the cohort after an allocation/prepare failure.
            logger.warning(
                "[MTP-continuous] cohort preparation failed; retaining "
                "vendored/plain queue ownership: %s",
                exc,
            )
            return
        _remove_queued(selected)
        driver = candidate_driver
        batch_gen._continuous_mtp_driver = driver
        logger.info(
            "[MTP-continuous] admitted continuous cohort "
            "route=continuous_planned lanes=%d draft_depth=%d",
            len(specs),
            int(routed.admission.draft_tokens) if routed.admission else 0,
        )

    def _stage_joins() -> None:
        if driver is None or not driver.dynamic_membership:
            return
        if requests is not None and len(requests) > _CONTINUOUS_MTP_MAX_COHORT_LANES:
            return
        occupied = len(driver.lane_uids) + len(driver.pending_join_uids)
        # The router's width also controls scheduler admission. Limit only
        # cohort membership so overflow can still use ordinary batched decode.
        cohort_capacity = min(
            int(router.config.max_lanes), _CONTINUOUS_MTP_MAX_COHORT_LANES
        )
        room = max(0, cohort_capacity - occupied)
        if room == 0 or _free_bytes() <= int(router.config.hard_reserve_bytes):
            return
        joining_specs: list[SelfMTPLaneSpec] = []
        joining_stops: dict[int, frozenset[int]] = {}
        joining_sequences: dict[int, Any] = {}
        # The engine refuses mixed depths inside one cohort, so a join must be
        # built at the depth the live lanes already run (admission may have
        # lowered it below the policy maximum under memory pressure).
        live_depth = getattr(driver, "draft_depth", None)
        join_depth = (
            int(router.config.max_draft_tokens)
            if live_depth is None
            else int(live_depth)
        )
        for sequence, metadata in _queued_candidates():
            if len(joining_specs) >= room:
                break
            lane = LaneAdmission(
                lane_id=metadata.lane_id,
                base_bytes=metadata.base_bytes,
                bytes_per_draft_token=metadata.bytes_per_draft_token,
                sampling=metadata.sampling,
                cache_ready=metadata.cache_ready,
                terminal=False,
            )
            gate = assess_lane(
                lane,
                config=router.config,
                capabilities=router.runtime.capabilities,
            )
            if not gate.eligible:
                continue
            spec = SelfMTPLaneSpec(
                uid=metadata.uid,
                prompt=metadata.prompt_tokens,
                max_tokens=metadata.max_tokens,
                num_draft=join_depth,
                sampling=SelfMTPSampling(temperature=metadata.temperature),
                accept_counter=(
                    _ensure_request_mtp_counter(requests[metadata.lane_id])
                    if requests is not None and metadata.lane_id in requests
                    else None
                ),
            )
            joining_specs.append(spec)
            joining_stops[spec.uid] = metadata.stop_tokens
            joining_sequences[spec.uid] = sequence
        if not joining_specs:
            return
        try:
            driver.queue_lanes(joining_specs, stop_tokens=joining_stops)
        except Exception as exc:  # noqa: BLE001 - optional route fails closed
            # A staged join owns no continuous cache yet.  Keep the base queue
            # authoritative when validation or allocation rejects the join.
            logger.warning(
                "[MTP-continuous] lane join failed; retaining vendored/plain "
                "queue ownership: %s",
                exc,
            )
            return
        joining_uids = {spec.uid for spec in joining_specs}
        _remove_queued(joining_uids)
        staged_join_sequences.update(joining_sequences)

    def _continuous_next(self):
        nonlocal driver
        continuous_responses = []
        deferred_join_failed = False
        if driver is not None and driver.has_work:
            pending_before = tuple(driver.pending_join_uids)
            try:
                continuous_responses = driver.next()
            except Exception as exc:
                # ``queue_lanes`` validates synchronously but prepares caches
                # at the following driver boundary.  If that deferred step
                # fails before attachment, retract the staged specs and put the
                # original mlx-lm queue tuples back at the front in FIFO order.
                still_pending = set(driver.pending_join_uids)
                failed_join_uids = tuple(
                    uid for uid in pending_before if uid in still_pending
                )
                if not failed_join_uids:
                    raise
                driver.remove_uids(failed_join_uids)
                restored = [
                    staged_join_sequences.pop(uid)
                    for uid in failed_join_uids
                    if uid in staged_join_sequences
                ]
                batch_gen._unprocessed_sequences.extendleft(reversed(restored))
                logger.warning(
                    "[MTP-continuous] deferred lane preparation failed; restored "
                    "vendored/plain queue ownership: %s",
                    exc,
                )
                continuous_responses = []
                deferred_join_failed = True
            else:
                for uid in driver.last_attached_uids:
                    staged_join_sequences.pop(uid, None)
            # Completed lanes deliver their KV/MTP caches by value on the
            # response above; the driver's terminal-detach retention is then
            # redundant.  Drain it every cycle so finished requests' caches are
            # released instead of accumulating for the batch's lifetime.
            driver.take_terminal_detaches()

        # A terminal in a fixed cohort detaches every row.  Its companions'
        # already committed responses must drain before their cache packages
        # can be reattached; resume them in place at that exact boundary.
        if driver is not None and driver.closed and not driver.has_pending_responses:
            driver.resume_turnover()

        # Membership changes are staged only after the current transaction has
        # committed.  ``queue_lanes`` applies them at the beginning of the next
        # driver call, matching mlx-lm-unified's generate-first/admit-afterward
        # cycle contract.
        if driver is None or not driver.has_work:
            driver = None
            batch_gen._continuous_mtp_driver = None
            _stage_initial()
        elif not deferred_join_failed:
            _stage_joins()

        raw = original_next()
        if isinstance(raw, tuple):
            prompt_responses, fallback_responses = raw
        else:
            prompt_responses, fallback_responses = [], raw
        return prompt_responses, continuous_responses + list(fallback_responses)

    def _continuous_close(self):
        if driver is not None:
            try:
                driver.discard_all()
            except Exception as exc:  # noqa: BLE001 - close remains best effort
                logger.debug("[MTP-continuous] close detach skipped: %s", exc)
        staged_join_sequences.clear()
        if callable(original_close):
            return original_close()
        return None

    def _continuous_remove(self, uids, *args, **kwargs):
        removed_packages = ()
        if driver is not None:
            removed_packages = driver.remove_uids(uids)
            for uid in uids:
                staged_join_sequences.pop(uid, None)
        base = {}
        if callable(original_remove):
            base = original_remove(uids, *args, **kwargs)
        if kwargs.get("return_prompt_caches", False):
            base = dict(base or {})
            for package in removed_packages:
                if package.uid not in uids:
                    continue
                base[package.uid] = (package.target_cache, list(package.token_ids))
                batch_gen._continuous_mtp_removed_states[package.uid] = (
                    package.draft_cache,
                    package.lane.seed_hidden,
                )
        return base

    batch_gen.next = types.MethodType(_continuous_next, batch_gen)
    batch_gen.close = types.MethodType(_continuous_close, batch_gen)
    batch_gen.remove = types.MethodType(_continuous_remove, batch_gen)
    batch_gen._continuous_mtp_router = router
    batch_gen._continuous_mtp_runtime = runtime
    batch_gen._continuous_mtp_driver = None
    batch_gen._continuous_mtp_removed_states = {}

    def _teardown_continuous():
        nonlocal batch_gen, driver, original_next, original_close, original_remove
        try:
            if driver is not None:
                driver.discard_all()
        finally:
            staged_join_sequences.clear()
            del batch_gen, driver, original_next, original_close, original_remove

    batch_gen._continuous_mtp_teardown = _teardown_continuous
    logger.info(
        "[MTP-continuous] BatchGenerator.next coordinator installed "
        "(multi-uid burst delivery; cycle-boundary joins; per-lane detach)."
    )
    return True


def _install_mtp_vendored(
    batch_gen: "BatchGenerator",
    model: Any,
    requests: dict[str, Any] | None = None,
    uid_to_request_id: dict[int, str] | None = None,
    uid_to_request_processors: dict[int, list] | None = None,
    max_k: int = 3,
    disable_auto_k: bool = False,
    controller_key: str | None = None,
    execution_receipt: Any = None,
    explicit_depth: bool = False,
) -> bool:
    """Install the vendored PR #990 ``mtp_generate_step`` hot loop into
    ``GenerationBatch._step``.

    This is the SERVER-SIDE wiring for
    ``--speculative-config '{"method":"mtp"}'`` (Gemma 4 external assistant
    + Qwen3.5 baked-in MTP).

    Gate (all required):
      * ``model`` exposes the ``mtp_generate_step`` protocol:
        ``mtp_forward``, ``make_mtp_cache`` (installed by
        :func:`~rapid_mlx.spec_decode.mtp.dispatch.dispatch_mtp_inject`).
      * ``batch_gen._generation_batch`` exists (mlx-lm 0.31+).

    On a gate miss, logs a WARN and returns ``False`` — the request
    continues on plain autoregressive decode.

    Hook shape: replaces ``GenerationBatch._step`` (mlx-lm 0.31+ shape:
    ``() -> (List[int], List[mx.array])``). Per-step, exactly one primary
    token is returned to keep the mlx-lm ``next()`` contract intact.
    Multi-token gains come from the generator's internal batched
    backbone+MTP passes (up to K+1 tokens per pass), not from returning
    multiple tokens per ``_step`` call. Extra tokens produced by the
    generator are queued and drained on the following ``_step`` calls.

    Adaptive chain-of-K scope:

    * Single-request only (``len(gb.uids) == 1``). Scheduler admission keeps
      an MTP generator at one running sequence while additional requests wait;
      Gemma 4's MTP fast-path is batch=1-only (``mtp_forward`` raises on B>1)
      and the vendored generator maintains its own per-request state.

    * Request-local temperature / top-p / top-k / min-p are passed through to
      the generator's target-distribution verifier. Seeded requests still fall
      through because the vendored generator does not yet accept a request-
      local PRNG key.

    * Standard repetition / presence / frequency penalties use the exact
      mlx-lm token history at the handoff seam. Ordinary tool requests may
      additionally carry Rapid's agent repetition guard: it owns an explicit
      tentative-prefix snapshot/restore contract. Grammar, tool-bias,
      reasoning-budget, suppression, and unknown custom processors still fall
      through.

    * On the very first ``_step`` call we short-circuit and return the
      token that mlx-lm's fresh ``GenerationBatch.__init__._step()``
      already sampled and stashed in ``_next_tokens``. This preserves
      byte-equal output vs. baseline: the FIRST generated token is the
      argmax(prefill-final-logits), identical to plain decode. We seed
      the generator with that same token so its first backbone step
      produces the SECOND generated token.
    """
    gb = getattr(batch_gen, "_generation_batch", None)
    if gb is None:
        logger.warning(
            "[MTP-vendored] disabled: BatchGenerator has no _generation_batch "
            "attribute (mlx-lm version mismatch — expected >=0.31)."
        )
        return False

    def _has_mtp_surface(candidate: Any) -> bool:
        return (
            hasattr(candidate, "mtp_forward")
            and hasattr(candidate, "make_mtp_cache")
            and hasattr(candidate, "mtp")
        )

    mtp_model = model
    if not _has_mtp_surface(mtp_model):
        inner = getattr(model, "language_model", None)
        if inner is not None and _has_mtp_surface(inner):
            mtp_model = inner

    if not _has_mtp_surface(mtp_model):
        logger.warning(
            "[MTP-vendored] disabled: model lacks mtp_forward / make_mtp_cache / "
            "mtp attributes — dispatch_mtp_inject did not run or returned False. "
            "MTP speculative decoding will be a no-op; requests continue on plain "
            "autoregressive decode."
        )
        return False

    # Lazy import — the generator module pulls in mlx-lm's sample_utils and
    # patches ArraysCache; keep the import off the scheduler boot path so a
    # non-MTP build has zero cost.
    from .lattice.mtp import resolve_max_depth
    from .spec_decode.mtp.draft_k_controller_v2 import derive_controller_key
    from .spec_decode.mtp.generator import (
        _effective_prompt_lookup_policy,
        _prompt_lookup_is_enabled,
        mtp_generate_step,
    )
    from .spec_decode.mtp.reproducible_depth import greedy_schedule

    max_k = resolve_max_depth(mtp_model, max_k, explicit=explicit_depth)
    model_max_k = getattr(mtp_model, "mtp_max_speculative_tokens", max_k)
    if max_k > model_max_k:
        logger.warning(
            "[MTP-vendored] checkpoint caps speculative depth at K=%d (requested K=%d)",
            model_max_k,
            max_k,
        )
        max_k = model_max_k

    # Derive the structural controller key ONCE at install. It walks the model
    # tree to discover quantization, so recomputing it per generation request
    # (the unnamed-model fallback in ``_mtp_step`` below) would put
    # O(model-size) work on the decode hot path. ``mtp_model`` is fixed for
    # this generator's lifetime, so the key is stable — cache it in the closure
    # and let the per-request path read it (codex #1441 NIT).
    _derived_controller_key = derive_controller_key(mtp_model)

    _orig_step = gb._step
    _head_captures: dict[Any, Any] = {}
    _close_head_capture = None

    # Per-uid MTP state. Each entry:
    #   {
    #     "gen": the mtp_generate_step generator instance (or None on FIRST call),
    #     "queue": deque of pending (tok_int, lp_array, from_draft_bool),
    #     "primed": True after we emit the vanilla-sampled first token,
    #     "request_id": the request_id captured at construction time —
    #       codex round-K BLOCKING #1. mlx-lm reuses uid ints when a
    #       request completes; without tracking the owning request
    #       here, a new request that draws the same uid would resume
    #       the OLD generator (built for the old prompt/prompt_cache)
    #       and emit stale tokens from the previous request — a data
    #       corruption bug. On every ``_mtp_step`` call, we compare
    #       ``_state[uid]["request_id"]`` against the current
    #       ``uid_to_request_id[uid]``; on mismatch we treat the state
    #       as stale and reset to the FIRST-call branch.
    #   }
    # Only one uid is ever active at a time under the batch=1 gate.
    _state: dict[int, dict[str, Any]] = {}

    # Codex round-D blocker #2 + round-E blocker #1: permanent-skip
    # map, keyed by uid with the request_id at the time of disabling
    # as the value. Used to:
    #
    # 1. Skip retrying MTP construction on a uid whose first-call
    #    construction failed (round-D — otherwise a bad sidecar or
    #    weight-shape mismatch would DoS the request with one failed
    #    construction attempt per token).
    #
    # 2. Detect uid reuse across requests and re-enable MTP for the
    #    new request. mlx-lm reuses uid ints when a request completes;
    #    keying only by uid (round-D's initial fix) let a bad sidecar
    #    state from request N permanently disable MTP for request
    #    N+1, N+2, … that happened to draw the same uid.
    #    (round-E BLOCKER #1). Storing the request_id lets us
    #    distinguish "same request, still disabled" from "uid was
    #    reused, forget the stale disable."
    #
    # The value can be None (as a placeholder) when the outer install
    # was called with ``uid_to_request_id=None`` — that case is
    # unavoidable and we accept the pre-round-E uid-lifetime scope
    # (this only happens under bench harness callers, where uids are
    # not reused across requests anyway).
    _disabled_uids: dict[int, str | None] = {}
    # Terminal failures are distinct from pre-MTP soft disables. Once MTP has
    # emitted, retrying through ``_orig_step`` would consume a stale placeholder;
    # the uid must keep failing closed until removal or verified uid reuse.
    _terminal_uids: dict[int, str | None] = {}

    # mlx-lm's BatchGenerator generates first and admits new prompt work in
    # the same ``next()`` call.  Once this vendored verifier has emitted for a
    # singleton, its request-local cache/token transaction owns the persistent
    # GenerationBatch exclusively; extending that batch before the owner
    # departs makes a plain handoff impossible without duplicating output.
    #
    # Use BatchGenerator's existing completion-capacity admission boundary as
    # the lock instead of maintaining a second queue.  ``_mtp_step`` lowers
    # the capacity while it is still on the generate-first half of the cycle,
    # so mlx-lm's immediately-following capacity check leaves new prompts in
    # its authoritative FIFO.  Normal finish/cancellation restores the exact
    # configured capacity before the next admission cycle.
    _nominal_completion_batch_size = getattr(batch_gen, "completion_batch_size", None)
    _admission_owner_uid: int | None = None

    def _others_waiting() -> bool:
        queue = getattr(batch_gen, "_unprocessed_sequences", None)
        prompt_batch = getattr(batch_gen, "_prompt_batch", None)
        return (
            bool(queue)
            or bool(getattr(prompt_batch, "uids", None))
            or bool(getattr(batch_gen, "_parked_prefills", None))
        )

    def _lock_singleton_admission(uid: int) -> None:
        nonlocal _admission_owner_uid
        if _nominal_completion_batch_size is None:
            return
        _admission_owner_uid = uid
        batch_gen.completion_batch_size = 1
        batch_gen._mtp_vendored_admission_owner = uid

    def _release_singleton_admission(uid: int) -> None:
        nonlocal _admission_owner_uid
        if _admission_owner_uid != uid:
            return
        if _nominal_completion_batch_size is not None:
            batch_gen.completion_batch_size = _nominal_completion_batch_size
        _admission_owner_uid = None
        batch_gen._mtp_vendored_admission_owner = None

    _stats = {
        "vendored_steps": 0,
        "fallthrough_steps": 0,
        "ft_batch_size": 0,
        "ft_others_waiting": 0,
        "ft_non_greedy": 0,
        "ft_logits_processors": 0,
        "ft_disabled": 0,
        "gen_exhausted": 0,
        "gen_raised": 0,
        "invariant_violations": 0,
        "prompt_lookup_proposals": 0.0,
        "prompt_lookup_drafted_tokens": 0.0,
        "prompt_lookup_matched_suffix_tokens": 0.0,
        "prompt_lookup_accepted_tokens": 0.0,
        "prompt_lookup_rejections": 0.0,
        "prompt_lookup_cache_fallthroughs": 0.0,
        "prompt_lookup_ev_declines": 0.0,
        "prompt_lookup_mtp_sync_seconds": 0.0,
    }

    _initial_skip_logged: set[tuple[int, str]] = set()

    def _log_mtp_initial_skip_once(uid: int, reason: str) -> None:
        """Surface a request that never entered MTP without log spam."""
        key = (uid, reason)
        if key in _initial_skip_logged:
            return
        _initial_skip_logged.add(key)
        logger.info(
            "[MTP-vendored] uid=%s remains on plain decode: %s.",
            uid,
            reason,
        )

    def _cleanup_uid(uid: int) -> None:
        # Codex round-G BLOCKING #1: DO NOT clear _disabled_uids here.
        # This helper runs on every fallthrough branch (B>1, non-greedy,
        # logits-processors, mid-stream failure), so unconditionally
        # popping _disabled_uids would silently "un-disable" a uid the
        # very next step. That would re-enable retry of MTP construction
        # (or of the vendored generator) on a request whose earlier
        # ``_mtp_step`` call has already proven the path is broken —
        # a slow-loss loop that codex round-G rightly called out.
        #
        # _disabled_uids has exactly TWO valid clear paths:
        #   1. Reuse detection in the ``uid in _disabled_uids`` gate
        #      inside _mtp_step (the round-E fix): a NEW request_id for
        #      the same uid means mlx-lm reused the uid; clear and let
        #      MTP re-arm for the new request.
        #   2. Never for the current request. The disable is a permanent
        #      marker for the request's lifetime.
        #
        # State (the per-uid MTP generator + queue) is cleaned here as
        # usual — that's per-generator lifecycle, not per-request.
        _head_captures.pop(uid, None)
        state = _state.pop(uid, None)
        if state is None:
            return
        gen = state.get("gen")
        if gen is not None:
            try:
                gen.close()
            except Exception:  # noqa: BLE001
                pass

    def _reap_uid(uid: int) -> None:
        """Release every request-owned MTP object after the uid departs.

        ``_cleanup_uid`` deliberately preserves the request's disable marker
        while it is live. Completion/removal is the stronger lifecycle
        boundary: no generator, marker, or log-once key may retain the request.
        """
        _cleanup_uid(uid)
        _release_singleton_admission(uid)
        _disabled_uids.pop(uid, None)
        _terminal_uids.pop(uid, None)
        # Materialize the keys before mutating the source set. Passing a
        # generator over ``_initial_skip_logged`` directly to
        # ``difference_update`` makes CPython advance the iterator while the
        # same operation removes entries, raising ``RuntimeError: Set changed
        # size during iteration`` as soon as a plain/fallthrough request
        # finishes.
        departed_log_keys = {key for key in _initial_skip_logged if key[0] == uid}
        _initial_skip_logged.difference_update(departed_log_keys)

    def _prompt_lookup_history_for(uid: int, first_tok: int) -> list[int]:
        """The immutable prompt to index, even when its KV came from cache.

        ``gb.tokens[0]`` is mlx-lm's row history, and on a prefix-cache hit it
        begins at the *unprocessed* tail -- the reused prefix never passes
        through the batch at all. Indexing that row builds the copy index over
        a stub exactly when the prompt is longest and most worth copying from.
        Measured on an M4 Pro with ``qwen3.8-27b-4bit``: one 236-token rename
        request proposes 12 copies cold, and the next, byte-identical request
        proposes zero because its prefix was served from cache. For a chat that
        is every turn after the first, which is to say all of them.

        The request's own ``prompt_token_ids`` is the whole prompt whatever the
        cache did with it, and it is what the index contract actually asks for:
        generated text is the lookup *query* and must never enter the index, or
        self-repetition becomes a fast loop. That also makes this the right
        source if construction is ever re-entered after tokens have been
        emitted, where the row would carry generated text.
        """
        prompt_tokens: list[int] = []
        if uid_to_request_id is not None and requests is not None:
            request_id = uid_to_request_id.get(uid)
            request = requests.get(request_id) if request_id is not None else None
            prompt_ids = getattr(request, "prompt_token_ids", None)
            if prompt_ids:
                prompt_tokens = [int(token) for token in prompt_ids]
        if not prompt_tokens:
            # Standalone/benchmark callers own no request map; the row is all
            # there is, and without cache reuse it is the prompt.
            prompt_tokens = [int(token) for token in gb.tokens[0]]
        return prompt_tokens + [int(first_tok)]

    def _sampling_options_for_uid(uid: int) -> tuple[dict[str, Any] | None, str]:
        """Resolve the request-local MTP sampling contract, fail closed.

        The scheduler owns the authoritative ``SamplingParams`` object and the
        exact per-row processor list installed into mlx-lm. Only processors
        explicitly admitted at request insertion may cross this seam; identity
        comparison prevents a future custom processor with the same list
        length from being mistaken for a safe one.
        """
        if uid_to_request_id is None or requests is None:
            return None, "request metadata is unavailable"
        req_id = uid_to_request_id.get(uid)
        req = requests.get(req_id) if req_id else None
        sp = getattr(req, "sampling_params", None) if req is not None else None
        if sp is None:
            return None, "sampling parameters are unavailable"

        temp = getattr(sp, "temperature", None)
        if temp is None:
            return None, "temperature is unresolved"
        request_seed = getattr(sp, "seed", None)
        lane_rng = None
        if request_seed is not None and float(temp) > 0:
            # The request is authoritative across the prompt->generation
            # transition. On its first decode step mlx-lm can expose the uid
            # before GenerationBatch.samplers has populated the positional
            # row, exactly like the processor seam below. Keep a positional
            # fallback for standalone tests/embedders without request state.
            live_sampler = getattr(req, "_request_sampler", None)
            if live_sampler is None:
                samplers = list(getattr(gb, "samplers", ()) or ())
                live_sampler = samplers[0] if len(samplers) == 1 else None
            lane_rng = getattr(live_sampler, "lane_rng", None)
            if lane_rng is None:
                return None, "request-local seeded RNG state is unavailable"

        # The scheduler's uid-keyed map is the processor source of truth. At
        # the PromptProcessingBatch -> persistent GenerationBatch transition,
        # mlx-lm can expose the live uid before its positional processor row is
        # populated. Reading only ``gb.logits_processors[0]`` at that seam made
        # Desktop's standard repetition penalty look like a custom-processor
        # mismatch and permanently parked the request on plain decode (#2654).
        #
        # Keep the positional fallback for standalone/benchmark callers that
        # do not own scheduler admission state. Production always passes the
        # uid map; every processor on the row is in that authoritative list,
        # so anything the scheduler did not vet by identity (custom, tool-bias,
        # suppression, unknown) still fails closed below, while the built-in
        # tool guard and thinking budget (#3044) pass as themselves. Grammar
        # processors deliberately fail closed to ordinary decode: their MTP
        # transaction is disabled pending resolution of matcher desyncs (#4592).
        row_processors: list[Any] = []
        if uid_to_request_processors is not None:
            row_processors = list(uid_to_request_processors.get(uid, ()))
        else:
            all_processors = getattr(gb, "logits_processors", None)
            if all_processors:
                row = all_processors[0]
                if row:
                    row_processors = list(row)
        safe_processors = list(getattr(req, "_mtp_safe_logits_processors", ()))
        identities_match = len(row_processors) == len(safe_processors) and all(
            actual is safe
            for actual, safe in zip(row_processors, safe_processors, strict=True)
        )
        if not identities_match:
            active_types = ",".join(
                type(processor).__name__ for processor in row_processors
            )
            safe_types = ",".join(
                type(processor).__name__ for processor in safe_processors
            )
            return None, (
                "custom or stateful logits processor is active "
                f"(active={len(row_processors)} [{active_types or '-'}], "
                f"safe={len(safe_processors)} [{safe_types or '-'}])"
            )

        try:
            fingerprint = (
                float(temp),
                float(getattr(sp, "top_p", 0.9)),
                int(getattr(sp, "top_k", 0)),
                float(getattr(sp, "min_p", 0.0)),
            )
        except (TypeError, ValueError, OverflowError):
            return None, "sampling parameters are invalid"
        if not all(math.isfinite(value) for value in fingerprint):
            return None, "sampling parameters are invalid"

        initial_tokens: list[int] | None = None
        if row_processors:
            try:
                initial_tokens = list(gb.tokens[0])
            except (IndexError, TypeError):
                return None, "processor token history is unavailable"
        return (
            {
                "temp": fingerprint[0],
                "top_p": fingerprint[1],
                "top_k": fingerprint[2],
                "min_p": fingerprint[3],
                "logits_processors": row_processors or None,
                "initial_tokens": initial_tokens,
                "fingerprint": fingerprint,
                "lane_rng": lane_rng,
            },
            "",
        )

    def _mtp_step():
        """Wrapped ``GenerationBatch._step`` for MTP speculative decoding.

        See :func:`_install_mtp_vendored` docstring for the gate matrix
        and MVP caveats.
        """

        # --- Gate matrix ---
        # Batch=1 only. mlx-lm's ``PromptProcessingBatch.generate``
        # constructs a fresh ``GenerationBatch`` with size 1 per request
        # split; the persistent ``_generation_batch`` then extends
        # in-place. Under the smoke script's single-request load this
        # stays at 1 throughout.
        #
        # Codex round-A blocker #3 (initial cleanup requirement)
        # + codex round-H BLOCKING #1-3 (fallthrough safety):
        #
        # When B>1 (or non-greedy / logits-proc appears MID-stream):
        # if MTP has already emitted tokens for the affected uid,
        # falling through to ``_orig_step()`` is UNSAFE. The
        # wrapper never updates ``gb._next_tokens`` — it still
        # holds ``first_gen_tok`` from the priming ``_step`` in
        # ``__init__`` — so ``_orig_step()`` would emit
        # ``first_gen_tok`` AGAIN, duplicating the stream.
        #
        # Two-way split for every fallthrough branch:
        #   * ``_state`` empty for the affected uid → soft-fall-
        #     through to ``_orig_step()``. MTP hasn't primed
        #     anything, ``gb._next_tokens`` is the fresh sample
        #     baseline ``_step`` needs. Also mark the uid as
        #     disabled so subsequent steps in this request skip the
        #     wrapper entirely.
        #   * ``_state`` non-empty for the affected uid → TERMINAL.
        #     Record the disable marker (so any retry short-
        #     circuits) and raise ``RuntimeError``. Recovering to
        #     plain decode would require synthesising
        #     ``gb._next_tokens`` from the last MTP-emitted token,
        #     which we don't stage anywhere.
        def _record_terminal_disable(u: int) -> None:
            """Latch a terminal failure after MTP has emitted for ``u``."""
            _term_req_id = None
            if uid_to_request_id is not None:
                _term_req_id = uid_to_request_id.get(u)
            _terminal_uids[u] = _term_req_id
            _state_entry = _state.pop(u, None)
            if _state_entry is not None:
                _gen = _state_entry.get("gen")
                if _gen is not None:
                    try:
                        _gen.close()
                    except Exception:  # noqa: BLE001
                        pass

        def _mark_disabled(u: int) -> None:
            """Mark uid ``u`` as disabled (for pre-MTP soft-fall-
            through paths). No state to clean up because state was
            empty at this branch."""
            _term_req_id = None
            if uid_to_request_id is not None:
                _term_req_id = uid_to_request_id.get(u)
            _disabled_uids[u] = _term_req_id
            _head_captures.pop(u, None)

        def _sync_next_tokens_after_emit(
            gb_ref: Any,
            emitted_tok: int,
            emitted_lp: Any,
        ) -> None:
            """Sync ``gb._next_tokens`` / ``gb._next_logprobs`` shape
            with the token the wrapper just emitted.

            Codex round-I BLOCKING #2 / round-J BLOCKING #2+#3: mlx-lm's
            ``GenerationBatch._step`` contract maintains
            ``_next_tokens`` in a canonical shape so ``.filter(keep)``
            slicing and ``.extend(batch)`` concatenation see a live
            tensor at every step (initialized from ``inputs`` in
            ``__init__``, sliced by ``keep`` on request completion).
            The vendored wrapper's queue-driven emission path never
            touched those fields, leaving them frozen at the
            ``first_gen_tok`` staged by ``__init__``'s priming
            ``_step`` — a rank-1 uint32 that gets increasingly stale
            across the whole request.

            Round-J review: a prior revision drove the MTP generator
            one step ahead (a "prefetch") to publish the NEXT
            to-be-emitted token here, but that changed
            ``gb.prompt_cache`` state behind ``GenerationBatch``'s
            bookkeeping and swallowed generator exceptions (delaying
            the terminal-raise). Both were correctly flagged as
            unsafe.

            Simpler contract that satisfies round-I without the
            round-J side effects: stash the JUST-EMITTED token as the
            placeholder. Shape / dtype match mlx-lm's expected
            ``mx.array([tok], dtype=uint32)`` invariant so
            ``.filter`` / ``.extend`` slicing succeeds; the VALUE is
            semantically stale ("last emitted" rather than "next to
            feed"), but that's tolerated:

            * ``.filter(keep)`` / ``.extend`` don't forward through
              the model — they mutate the tensor in place. No
              downstream cache interaction.
            * Once MTP has emitted, an ordinary-decode handoff is forbidden:
              ``_orig_step()`` would consume this last-emitted placeholder as
              if it were the next model input. Admission prevents B>1, and
              defensive invariant checks fail closed instead of returning a
              duplicate or stale token.

            Cache state stays under the MTP generator's control — the
            wrapper never advances ``prompt_cache`` outside a
            ``next(gen)`` call driven by an actual mlx-lm ``_step``
            request.
            """
            gb_ref._next_tokens = mx.array([int(emitted_tok)], dtype=mx.uint32)
            gb_ref._next_logprobs = [emitted_lp]

        if not gb.uids or len(gb.uids) != 1:
            _stats["fallthrough_steps"] += 1
            _stats["ft_batch_size"] += 1
            _head_captures.clear()
            if _state:
                terminal_uids = list(_state)
                _stats["invariant_violations"] += 1
                for stale_uid in terminal_uids:
                    _record_terminal_disable(stale_uid)
                raise RuntimeError(
                    "[MTP-vendored] single-request admission invariant violated: "
                    f"batch grew to {len(gb.uids)} after MTP emitted for "
                    f"uids={terminal_uids}. Failing closed because plain-decode "
                    "handoff would corrupt the output stream."
                )
            return _orig_step()

        uid = gb.uids[0]

        # A row cannot replace the speculative owner without passing through
        # the normal finish/remove boundary that releases both its caches and
        # admission lock.  Detect an out-of-band filter/replacement before
        # constructing a generator or mutating token bookkeeping.
        if _admission_owner_uid not in (None, uid):
            _stats["invariant_violations"] += 1
            raise RuntimeError(
                "[MTP-vendored] conflicting singleton admission owners: "
                f"active={_admission_owner_uid}, observed={uid}. "
                "Request removal is required before the generation slot can "
                "be reassigned."
            )

        if uid in _terminal_uids:
            terminal_req_id = _terminal_uids[uid]
            current_req_id = (
                uid_to_request_id.get(uid) if uid_to_request_id is not None else None
            )
            if (
                terminal_req_id is not None
                and current_req_id is not None
                and terminal_req_id != current_req_id
            ):
                del _terminal_uids[uid]
            else:
                _stats["invariant_violations"] += 1
                raise RuntimeError(
                    "[MTP-vendored] refusing to retry terminal uid="
                    f"{uid}; request removal is required before this slot can "
                    "return to plain decode."
                )

        # Codex round-D blocker #2 + round-E blocker #1: honour the
        # permanent-skip map BEFORE re-entering FIRST-call
        # construction, but detect uid reuse across requests. mlx-lm
        # can recycle uid ints once a request completes; without the
        # request-id cross-check a bad sidecar state from a completed
        # request could silently disable MTP for every subsequent
        # request that happened to draw the same uid.
        if uid in _disabled_uids:
            disabled_req_id = _disabled_uids[uid]
            current_req_id = None
            if uid_to_request_id is not None:
                current_req_id = uid_to_request_id.get(uid)
            # Same request: still disabled — skip MTP for the rest of
            # its lifetime.
            #
            # Different request (uid reused): the disable state is
            # stale; drop it and re-enter normal MTP path. The new
            # request may be pointed at a working sidecar even if the
            # previous one wasn't.
            #
            # Missing bookkeeping (both sides None or the map itself
            # is None): can't distinguish. Fall back to the round-D
            # behaviour of honouring the disable — under bench-harness
            # callers uids aren't reused anyway, and treating this as
            # "still disabled" is the safe default.
            if (
                disabled_req_id is not None
                and current_req_id is not None
                and disabled_req_id != current_req_id
            ):
                # uid was reused for a new request — forget the stale
                # disable and fall through to normal MTP path.
                del _disabled_uids[uid]
            else:
                _stats["fallthrough_steps"] += 1
                _stats["ft_disabled"] += 1
                _head_captures.pop(uid, None)
                return _orig_step()

        sampling_options, sampling_skip_reason = _sampling_options_for_uid(uid)
        if sampling_options is None:
            _stats["fallthrough_steps"] += 1
            if "processor" in sampling_skip_reason:
                _stats["ft_logits_processors"] += 1
            else:
                _stats["ft_non_greedy"] += 1
            if uid in _state:
                _stats["invariant_violations"] += 1
                _record_terminal_disable(uid)
                raise RuntimeError(
                    "[MTP-vendored] request sampling contract changed after "
                    f"MTP emitted for uid={uid}: {sampling_skip_reason}. "
                    "Failing closed because plain-decode handoff would corrupt "
                    "the output stream."
                )
            else:
                _log_mtp_initial_skip_once(uid, sampling_skip_reason)
                _mark_disabled(uid)
            return _orig_step()

        state = _state.get(uid)

        if (
            state is not None
            and state.get("sampling_fingerprint") != sampling_options["fingerprint"]
        ):
            _stats["fallthrough_steps"] += 1
            _stats["ft_non_greedy"] += 1
            _stats["invariant_violations"] += 1
            _record_terminal_disable(uid)
            raise RuntimeError(
                "[MTP-vendored] request sampling parameters changed after "
                f"MTP emitted for uid={uid}. Failing closed because "
                "plain-decode handoff would corrupt the output stream."
            )

        # Codex round-K BLOCKING #1: uid reuse detection for the
        # ACTIVE (non-disabled) state map. mlx-lm reuses uid ints
        # when a request completes and a new one joins the batch.
        # Without this check the wrapper would resume the OLD
        # request's generator (built for a different prompt +
        # prompt_cache state) on the NEW request's next _step call
        # — a data corruption bug because the SUBSEQUENT branch
        # pulls tokens from the stale generator and appends them
        # to gb.tokens[0]. The round-E fix wired this exact
        # detection into ``_disabled_uids``; codex round-K
        # correctly notes the same treatment is missing here.
        #
        # If ``uid_to_request_id`` is not plumbed (bench harness)
        # we can't distinguish reuse from continuation and fall
        # back to the pre-round-K behaviour; this only matters
        # for harnesses that DON'T reuse uids anyway.
        if state is not None and uid_to_request_id is not None:
            stashed_req_id = state.get("request_id")
            current_req_id = uid_to_request_id.get(uid)
            if (
                stashed_req_id is not None
                and current_req_id is not None
                and stashed_req_id != current_req_id
            ):
                # uid was reused for a NEW request. Close the OLD
                # generator + drop the queue, then fall through to
                # FIRST-call construction so the new request gets a
                # fresh MTP path.
                _cleanup_uid(uid)
                _release_singleton_admission(uid)
                state = None

        if state is None:
            # No speculative output exists yet, so ordinary decode is safe.
            # Keep admission open until waiting prompt work can join this row.
            if _others_waiting():
                _stats["fallthrough_steps"] += 1
                _stats["ft_others_waiting"] += 1
                _head_captures.pop(uid, None)
                return _orig_step()
            # --- FIRST call for this uid ---
            # mlx-lm's fresh ``GenerationBatch.__init__`` ran its
            # ORIGINAL ``_step`` once (before our patch took effect on
            # the persistent gb), which fed ``last_prompt_token``
            # through the model, advanced ``prompt_cache`` by 1
            # position, and stashed the sampled FIRST generated token
            # in ``_next_tokens``. Emit that token now to preserve
            # byte-equality with plain-decode baseline: the argmax at
            # the prompt-end hidden state is deterministic.
            #
            # Resume from the captured prompt-end hidden when available.
            # Otherwise the original handoff evaluates this first generated
            # token as the generator's bootstrap and samples the second.
            first_tok_arr = gb._next_tokens
            first_lp_list = gb._next_logprobs
            if first_tok_arr is None or not first_lp_list:
                # Shouldn't happen — the fresh __init__ always calls _step.
                # But fall back defensively rather than crashing.
                _stats["fallthrough_steps"] += 1
                _head_captures.pop(uid, None)
                return _orig_step()
            first_tok = int(first_tok_arr[0].item())
            first_lp = first_lp_list[0]

            # Compute a generous max_tokens for the generator. Even
            # when the request's max_tokens is small (e.g. 80), the
            # generator uses this as an internal upper bound. Overshoot
            # is fine — mlx-lm's ``next()`` enforces the true max via
            # ``_num_tokens[i] >= self.max_tokens[i]``.
            gen_max = int(gb.max_tokens[0]) if gb.max_tokens else 4096

            # Codex round-A blocker #2: construct the generator BEFORE
            # mutating ``gb.tokens[0]``. Prior revision appended the
            # first token first, then constructed the generator; on
            # construction failure the fallthrough path called
            # ``_orig_step()`` which appended the SAME token again,
            # double-booking bookkeeping and emitting a duplicated
            # token to the stream.
            #
            # Codex round-D blocker #2: on failure here the invariant
            # is that we have NOT yet advanced any state — ``_next_
            # tokens`` still contains ``first_gen_tok`` (staged by
            # the ``GenerationBatch.__init__._step()`` priming call),
            # ``prompt_cache`` is still at position ``prompt_len``,
            # and ``gb.tokens[0]`` still ends at the last prompt
            # token. Delegating to ``_orig_step()`` is byte-equal to
            # plain decode because ``_orig_step`` will read
            # ``_next_tokens = first_gen_tok``, feed it through the
            # target (advancing cache to ``prompt_len+1``), sample
            # ``second_gen_tok``, stage it into ``_next_tokens``, and
            # append ``first_gen_tok`` to ``gb.tokens[0]``. The
            # request-visible first output is ``first_gen_tok``,
            # exactly as it would be under baseline. Mark the uid as
            # permanently disabled so we don't retry construction on
            # every subsequent step.
            request_counter = None
            if uid_to_request_id is not None and requests is not None:
                request_id = uid_to_request_id.get(uid)
                request = requests.get(request_id) if request_id is not None else None
                if request is not None:
                    from .spec_decode.mtp.accept_counter import (
                        MTPAcceptCounterGroup,
                        get_global_counter,
                    )

                    request_counter = MTPAcceptCounterGroup(
                        get_global_counter(), _ensure_request_mtp_counter(request)
                    )
            try:
                prompt_lookup_policy = _effective_prompt_lookup_policy(mtp_model)
                # Greedy, or a family that has qualified the sampled route.
                # The desktop app's persisted default temperature is 0.7 and
                # it always sends a value, so gating on greedy alone hands
                # the whole copy-draft speedup to API callers that omit
                # ``temperature`` and to nobody else.
                prompt_lookup_enabled = prompt_lookup_policy.admits_temperature(
                    sampling_options["temp"]
                ) and _prompt_lookup_is_enabled(
                    mtp_model,
                    requested=prompt_lookup_policy.enabled_by_default,
                )
                head_capture = _head_captures.pop(uid, None)
                # Plain steps, uid reuse, or a later batched admission can make
                # a provisional capture stale. Never attach it across a seam.
                if head_capture is not None and (
                    head_capture.first_token != first_tok
                    or head_capture.prompt_length != len(gb.tokens[0])
                ):
                    head_capture = None
                head_kwargs = (
                    {
                        "server_bootstrap": (head_capture.hidden, first_lp),
                    }
                    if head_capture is not None
                    else {}
                )
                lookup_history = (
                    _prompt_lookup_history_for(uid, first_tok)
                    if prompt_lookup_enabled
                    else None
                )
                if head_capture is not None and lookup_history is not None:
                    # Bootstrap records first_tok as generated, exactly as the
                    # direct path does; keep it out of the immutable index.
                    lookup_history = lookup_history[:-1]
                gen = mtp_generate_step(
                    prompt=first_tok_arr.astype(mx.uint32),
                    model=mtp_model,
                    max_tokens=gen_max,
                    prompt_cache=(
                        gb.prompt_cache + head_capture.cache
                        if head_capture is not None
                        else gb.prompt_cache
                    ),
                    **head_kwargs,
                    temp=sampling_options["temp"],
                    top_p=sampling_options["top_p"],
                    top_k=sampling_options["top_k"],
                    min_p=sampling_options["min_p"],
                    logits_processors=sampling_options["logits_processors"],
                    initial_tokens=sampling_options["initial_tokens"],
                    # 0.9.13 PR-B: EV depth controller.
                    # Fallback key derived from the model's SHAPE, not
                    # its address. ``SchedulerConfig`` carries no model
                    # name, so this path is the common one, not an edge
                    # case. It has to satisfy two things at once: stable
                    # across restarts (the string is published as the
                    # ``model_id`` label on
                    # ``rapid_mlx_spec_decode_k_cost_ms``, and
                    # ``id(mtp_model)`` would mint a new series every
                    # boot) and distinct between different models (equal
                    # keys share one DepthController, so a collision lets
                    # one model's learned costs drive another's depth).
                    model_id=controller_key or _derived_controller_key,
                    max_k=max_k,
                    # Greedy output must not depend on the run: one depth
                    # per process and model instead of per-round auto-K.
                    greedy_schedule=(
                        greedy_schedule(
                            mtp_model,
                            controller_key or _derived_controller_key,
                            max_k,
                        )
                        if sampling_options["temp"] == 0
                        and not disable_auto_k
                        and sampling_options["lane_rng"] is None
                        else None
                    ),
                    # A process-global adaptive controller can begin two
                    # otherwise identical seeded requests at different K,
                    # changing how many proposal/acceptance draws they
                    # consume. Pin seeded requests to max_k so their random
                    # program is request-local and replayable.
                    disable_auto_k=(
                        disable_auto_k or sampling_options["lane_rng"] is not None
                    ),
                    # 0.9.13 PR-C: EOS holdout — feed the
                    # BatchGenerator's assembled stop set to the
                    # controller so positions past EOS are not
                    # logged as (nonexistent) rejections. Emitted
                    # tokens are unchanged; only the acceptance
                    # model's training window shrinks.
                    stop_tokens=getattr(batch_gen, "stop_tokens", None),
                    # Continue the request sampler's carried key after the
                    # priming token. Both owners run on this generation
                    # thread; never re-derive from the public seed.
                    lane_rng=sampling_options["lane_rng"],
                    timing_stats=_stats,
                    accept_counter=request_counter,
                    # Prompt lookup is request-scoped. Capture both the
                    # route decision and immutable prompt history before the
                    # generator mutates GenerationBatch bookkeeping.
                    prompt_lookup_enabled=prompt_lookup_enabled,
                    prompt_lookup_history=lookup_history,
                    prompt_lookup_policy=prompt_lookup_policy,
                    # A step started ahead of delivery puts the cache past the
                    # token boundary ``_requeue_owner_at_boundary`` needs, so
                    # parked rounds run ahead only while nobody is waiting.
                    may_run_ahead=lambda: not _others_waiting(),
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[MTP-vendored] mtp_generate_step construction failed "
                    "(%s); disabling MTP for uid=%s and falling back to "
                    "plain decode for the rest of the request. "
                    "_next_tokens is untouched, so the baseline _step "
                    "will correctly emit the first generated token.",
                    e,
                    uid,
                )
                # Codex round-E blocker #1: record the request_id at
                # disable time so uid reuse across requests re-enables
                # MTP for the new request. Store ``None`` if the outer
                # bookkeeping map is None (bench-harness path) — the
                # gate above treats that as "keep disabled" which is
                # the safe default for callers without request IDs.
                _disabled_req_id = None
                if uid_to_request_id is not None:
                    _disabled_req_id = uid_to_request_id.get(uid)
                _disabled_uids[uid] = _disabled_req_id
                _stats["fallthrough_steps"] += 1
                return _orig_step()

            # Generator built successfully — safe to record the first
            # token now. Match the bookkeeping mlx-lm's original _step
            # performs on the ``self.tokens`` list per emitted token.
            gb.tokens[0].append(first_tok)

            # Codex round-K BLOCKING #1: capture the owning
            # request_id so the uid-reuse gate at wrapper entry can
            # detect when mlx-lm reassigns this uid to a different
            # request. ``None`` when ``uid_to_request_id`` isn't
            # plumbed (bench harness); the reuse gate treats
            # ``None`` as "cannot distinguish, keep existing
            # state" — safe because harnesses that don't plumb
            # uid_to_request_id also don't reuse uids.
            _first_call_req_id: str | None = None
            if uid_to_request_id is not None:
                _first_call_req_id = uid_to_request_id.get(uid)

            _state[uid] = {
                "gen": gen,
                "queue": [],
                "primed": True,
                "request_id": _first_call_req_id,
                "sampling_fingerprint": sampling_options["fingerprint"],
                # The primed first token came from mlx-lm's plain step and is
                # not yet in the cache: a token boundary (see below).
                "last_from_draft": False,
            }
            _lock_singleton_admission(uid)
            _stats["vendored_steps"] += 1
            # Codex round-I BLOCKING #2 / round-J BLOCKING #2+#3:
            # keep ``gb._next_tokens`` / ``gb._next_logprobs`` in a
            # coherent shape for downstream ``.filter`` /
            # ``.extend`` slicing. Uses the just-emitted token as
            # the placeholder (round-J review: a prior revision
            # prefetched the next generator token here, which
            # changed ``gb.prompt_cache`` state behind mlx-lm's
            # bookkeeping and swallowed generator exceptions —
            # both correctly flagged as unsafe). See
            # ``_sync_next_tokens_after_emit`` docstring for the
            # full "stale value is safe" argument (short version:
            # round-H terminal-raise fires before any
            # ``_orig_step`` can consume the stale value).
            _sync_next_tokens_after_emit(gb, first_tok, first_lp)
            return [first_tok], [first_lp]

        # --- SUBSEQUENT calls: drain queue, else pull from generator ---
        queue = state["queue"]
        if not queue:
            gen = state["gen"]
            try:
                tok_int, lp_arr, _from_draft = next(gen)
                queue.append((int(tok_int), lp_arr))
                state["last_from_draft"] = bool(_from_draft)
            except StopIteration:
                _stats["gen_exhausted"] += 1
                # Codex round-G BLOCKING #2: preserve the terminal
                # disabled marker for the current request BEFORE
                # dropping any state. If mlx-lm somehow re-enters
                # ``_mtp_step`` for this uid after the raise (e.g.,
                # the caller decides to retry on a scheduler tick
                # instead of failing the request), the disabled-uid
                # gate MUST fire; otherwise the wrapper would try
                # to construct a fresh generator and hit the same
                # bug again. Record the request_id so uid reuse
                # for a NEW request still re-enables MTP.
                _terminal_req_id = None
                if uid_to_request_id is not None:
                    _terminal_req_id = uid_to_request_id.get(uid)
                _terminal_uids[uid] = _terminal_req_id
                # Generator's own state can go — nothing to close
                # here (StopIteration means it already tore down).
                _state.pop(uid, None)
                # Codex round-D blocker #3: falling back to
                # ``_orig_step()`` mid-stream is UNSAFE — see the
                # comment on the ``Exception`` branch below.
                # ``StopIteration`` before mlx-lm hits max_tokens is
                # a plumbing bug; the generator's internal
                # ``max_tokens`` should always overshoot the
                # request's ``max_tokens``. Terminating the request
                # is safer than emitting a duplicate token.
                raise RuntimeError(
                    "[MTP-vendored] internal generator exhausted "
                    f"for uid={uid} before mlx-lm hit max_tokens. "
                    "This is a plumbing bug — the generator's "
                    "internal max_tokens should always overshoot "
                    "the request's max_tokens. Failing request to "
                    "avoid duplicate-token stream corruption on "
                    "fallback."
                )
            except Exception as e:  # noqa: BLE001
                # Codex round-D blocker #3: mid-stream generator
                # failure. Baseline ``_orig_step()`` here would
                # dutifully read ``gb._next_tokens`` (STALE — still
                # ``first_gen_tok`` from the priming ``_step``),
                # feed it through the model, and emit
                # ``first_gen_tok`` again — a duplicate. ``gb.tokens
                # [0]`` would also gain a duplicated ``first_gen_tok``
                # entry, corrupting the KV/token log invariant.
                #
                # The safe options are (a) terminate the request or
                # (b) rebuild the baseline state before delegating.
                # (b) is impossible without the next-token — we
                # never staged one — so (a) is the only clean path.
                _stats["gen_raised"] += 1
                logger.exception(
                    "[MTP-vendored] generator raised on uid=%s mid-stream: "
                    "%s. Terminating request — cannot fall back to plain "
                    "decode because gb._next_tokens is stale relative to "
                    "the tokens already emitted by the vendored path.",
                    uid,
                    e,
                )
                # Codex round-G BLOCKING #2: same terminal-marker
                # treatment as the StopIteration branch. Ensures a
                # retry on this uid+request_id hits the disable
                # gate and short-circuits to plain decode instead
                # of re-arming the vendored path.
                _terminal_req_id = None
                if uid_to_request_id is not None:
                    _terminal_req_id = uid_to_request_id.get(uid)
                _terminal_uids[uid] = _terminal_req_id
                # Close the (broken) generator; don't touch
                # _disabled_uids from inside _cleanup_uid.
                _state_entry = _state.pop(uid, None)
                if _state_entry is not None:
                    _gen = _state_entry.get("gen")
                    if _gen is not None:
                        try:
                            _gen.close()
                        except Exception:  # noqa: BLE001
                            pass
                raise RuntimeError(
                    f"[MTP-vendored] uid={uid} generator raised mid-"
                    f"stream ({type(e).__name__}: {e}); cannot fall "
                    "back to plain decode without corrupting the "
                    "output stream. Original exception logged above."
                ) from e

        tok_int, lp_arr = queue.pop(0)
        gb.tokens[0].append(tok_int)
        _stats["vendored_steps"] += 1
        # Codex round-I BLOCKING #2 / round-J BLOCKING #2+#3:
        # mirror the FIRST-call branch — sync ``gb._next_tokens`` /
        # ``gb._next_logprobs`` with the just-emitted token so
        # ``.filter`` / ``.extend`` see a coherent shape. No
        # generator prefetch here — that would advance
        # ``gb.prompt_cache`` behind mlx-lm's bookkeeping (round-J
        # BLOCKING #2) and could swallow generator exceptions
        # (round-J BLOCKING #3). See ``_sync_next_tokens_after_emit``
        # docstring for why the stale placeholder is safe under
        # round-H's terminal-raise regime.
        _sync_next_tokens_after_emit(gb, tok_int, lp_arr)
        return [tok_int], [lp_arr]

    _orig_next = gb.next

    def _mtp_next(*args, **kwargs):
        """Reap request-owned MTP state at the normal finish boundary.

        A verifier step may have advanced ``gb.prompt_cache`` through several
        accepted draft positions even though ``GenerationBatch.next`` finishes
        the response after emitting only the first one (for example at EOS or
        ``max_tokens``).  That cache is ahead of ``response.all_tokens`` and
        must never be published as a reusable prefix.  Plain/fallthrough rows
        have no entry in ``_state`` and retain mlx-lm's normal cache behavior.
        """
        responses = _orig_next(*args, **kwargs)
        for response in responses:
            if getattr(response, "finish_reason", None) is not None:
                if response.uid in _state and hasattr(response, "prompt_cache"):
                    response.prompt_cache = None
                _reap_uid(response.uid)
        return responses

    _orig_remove = getattr(batch_gen, "remove", None)

    def _departed(uid_list: list[int]) -> list[int]:
        """Return only uids that actually left after a partial remove error."""
        finder = getattr(batch_gen, "_find_uids", None)
        if finder is None:
            return []
        try:
            still_present = set(finder(uid_list))
        except Exception:  # noqa: BLE001
            return []
        return [uid for uid in uid_list if uid not in still_present]

    def _mtp_remove(uids, return_prompt_caches=False):
        """Reap MTP state after abort/removal without dropping live requests."""
        uid_list = list(uids)
        try:
            result = _orig_remove(uid_list, return_prompt_caches=return_prompt_caches)
        except Exception:
            for uid in _departed(uid_list):
                _reap_uid(uid)
            raise
        for uid in uid_list:
            _reap_uid(uid)
        return result

    if (
        os.environ.get("RAPID_MLX_MTP_LEGACY_HEAD_HISTORY") != "1"
        # The text lane may hold a thin wrapper whose ``language_model`` is
        # the injected MTP model; its text forward is equivalent.
        and (model is mtp_model or getattr(model, "language_model", None) is mtp_model)
        and getattr(mtp_model, "mtp_head_prefill_capture", False)
        and hasattr(batch_gen, "_prompt_batch")
    ):
        from mlx_lm.generate import maybe_quantize_kv_cache

        from .spec_decode.mtp.server_head_prefill import install_prompt_capture

        def _head_capture_eligible(uid):
            # Text-only singleton candidate. Capture is discarded if another
            # arrival wins admission before the MTP handoff. VLM wrappers and
            # embeddings paths deliberately retain the default handoff.
            options, reason = _sampling_options_for_uid(uid)
            return (
                not gb.uids
                and not getattr(batch_gen, "_unprocessed_sequences", None)
                and not getattr(batch_gen, "_parked_prefills", None)
                and all(u == uid for u in batch_gen._prompt_batch.uids)
                and uid not in _disabled_uids
                # Before GenerationBatch exists, safe processors have no
                # gb.tokens row yet. All sampler/identity checks precede this
                # miss; the complete history is resolved again at handoff.
                and (
                    options is not None
                    or reason == "processor token history is unavailable"
                )
            )

        _head_captures, _close_head_capture = install_prompt_capture(
            batch_gen,
            mtp_model,
            mx,
            _head_capture_eligible,
            # Match mtp_generate_step's active-cache defaults. Retained prefix
            # cache quantization is independent of active head KV quantization.
            lambda cache: maybe_quantize_kv_cache(
                cache, quantized_kv_start=0, kv_group_size=64, kv_bits=None
            ),
        )

    # Patch onto the persistent _generation_batch. New GenerationBatch
    # instances created inside PromptProcessingBatch.generate() use the
    # CLASS _step for their priming call (which is exactly what we want:
    # the first sampled token comes from mlx-lm's plain argmax path so
    # it matches baseline byte-for-byte). The state transfer to the
    # persistent gb happens via .extend(), after which our patched
    # _step takes over.
    from .execution_reference import observe_mtp_steps

    gb._step = observe_mtp_steps(
        _mtp_step,
        gb,
        requests if requests is not None else {},
        uid_to_request_id if uid_to_request_id is not None else {},
        execution_receipt,
        max_k,
    )
    gb.next = _mtp_next
    if _orig_remove is not None:
        batch_gen.remove = _mtp_remove
    else:
        logger.warning(
            "[MTP-vendored] BatchGenerator has no remove(); abort-path "
            "state reaping is not installed (mlx-lm version mismatch?)."
        )

    def _at_token_boundary(uid: int) -> bool:
        """Whether ``uid``'s caches end exactly before its last emitted token.

        The generator yields a round's accepted drafts first and its target
        token (bonus or residual) last; that final token is the next round's
        input and is not in the target cache yet.  So once every queued token
        is delivered and the last one was not a draft, the target cache holds
        exactly the delivered prefix minus that token.  Mid-round, the cache
        already contains accepted drafts the caller has not received.
        """
        if uid != _admission_owner_uid:
            return False
        if uid in _terminal_uids or uid in _disabled_uids:
            return False
        state = _state.get(uid)
        return bool(
            state is not None
            and not state.get("queue")
            and state.get("last_from_draft") is False
        )

    def _positional_offsets(values: Any) -> list[Any]:
        """Offsets of every positional (attention) leaf cache.

        Recurrent leaves carry no ``offset`` and are exempt; any other
        offset is returned as-is so the caller can refuse non-integers.
        """
        offsets: list[Any] = []
        for value in values or ():
            children = getattr(value, "caches", None)
            if isinstance(children, (list, tuple)):
                offsets.extend(_positional_offsets(children))
            elif hasattr(value, "offset"):
                offsets.append(value.offset)
        return offsets

    def _requeue_owner_at_boundary() -> bool:
        """Hand the singleton back to mlx-lm's queue as a resumable prompt.

        The singleton verifier owns the generation batch exclusively, so a
        request that arrives a moment after another used to wait for that
        whole generation.  At a token boundary the owner's target cache holds
        exactly ``prompt + output[:-1]``: a prefix-cache hit whose remaining
        prompt is the last emitted token.  mlx-lm resumes that without replay
        -- its prompt step feeds the token and samples the next one -- so the
        owner can join the waiting requests in one batch.  A request that is
        alone again later re-enters this verifier through the ordinary
        first-call path.  Every refusal leaves the singleton untouched.
        """
        owner = _admission_owner_uid
        if owner is None or not _at_token_boundary(owner):
            return False
        if list(getattr(gb, "uids", ()) or ()) != [owner]:
            return False
        try:
            emitted = int(gb._num_tokens[0])
            remaining = int(gb.max_tokens[0]) - emitted
            last_token = int(gb.tokens[0][-1])
        except (AttributeError, IndexError, TypeError, ValueError):
            return False
        request = None
        if uid_to_request_id is not None and requests is not None:
            request_id = uid_to_request_id.get(owner)
            request = requests.get(request_id) if request_id is not None else None
        prompt_ids = getattr(request, "prompt_token_ids", None)
        # ``emitted`` and ``remaining`` are relative to this row: a resumed
        # row restarts its count at zero with the budget that was left.  The
        # cache is not: it keeps every token since the original prompt, which
        # only the request's own output record counts.
        output_ids = getattr(request, "output_token_ids", None)
        if emitted < 1 or remaining < 1 or not prompt_ids or not output_ids:
            return False
        # The verifier launches its next draft chain before yielding a
        # round's last token, consuming request-local RNG keys.  A seeded
        # sampled request must not depend on whether another request
        # arrived, so it keeps the singleton verifier.
        params = getattr(request, "sampling_params", None)
        if (
            getattr(params, "seed", None) is not None
            and float(getattr(params, "temperature", 0.0) or 0.0) > 0.0
        ):
            return False
        try:
            cache = gb.extract_cache(0)
        except Exception as exc:  # noqa: BLE001 - optional handoff fails closed
            logger.debug("[MTP-vendored] singleton cache extract refused: %s", exc)
            return False
        # Fail closed unless the cache provably ends at the boundary: every
        # positional (attention) layer holds exactly prompt + output - 1
        # positions, and there is at least one such layer to check.
        expected_offset = len(prompt_ids) + len(output_ids) - 1
        offsets = _positional_offsets(cache)
        if not offsets or any(
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset != expected_offset
            for offset in offsets
        ):
            return False

        def _row(values: Any, default: Any) -> Any:
            return values[0] if values else default

        # A resumed row starts its stop matcher afresh, so yield only while
        # the matcher sits at its initial state's root: never mid-way through
        # a multi-token stop sequence or inside a non-initial state.
        # A row with a stop matcher whose live state cannot be read or
        # compared refuses too.
        machine = _row(getattr(gb, "state_machines", None), None)
        if machine is not None:
            matcher_states = getattr(gb, "_matcher_states", None)
            make_state = getattr(machine, "make_state", None)
            if not matcher_states or not callable(make_state):
                return False
            live, fresh = matcher_states[0], make_state()
            if not (
                isinstance(live, tuple)
                and isinstance(fresh, tuple)
                and len(live) == len(fresh)
                and len(live) >= 2
                and live[0] == fresh[0]
                and all(
                    part is fresh_part
                    for part, fresh_part in zip(live[1:], fresh[1:], strict=True)
                )
            ):
                return False
        sequence = (
            owner,
            [[last_token]],
            remaining,
            cache,
            # The token context logits processors see: exactly the row's
            # history minus the token about to be re-fed, so penalties continue
            # from the same window they would have without the yield.
            list(gb.tokens[0][:-1]),
            _row(getattr(gb, "samplers", None), None),
            _row(getattr(gb, "logits_processors", None), []),
            machine,
        )
        try:
            # Reaps the request's verifier state and releases the admission
            # lock without emitting anything.
            batch_gen.remove([owner])
        except Exception as exc:  # noqa: BLE001 - optional handoff fails closed
            if owner in list(getattr(gb, "uids", ()) or ()):
                logger.warning("[MTP-vendored] singleton requeue refused: %s", exc)
                return False
            # The row already left the batch, but the wrapper may not have
            # reaped it before the error.  Reap here (idempotent) so the
            # verifier state and admission lock are released, then requeue
            # so the request resumes instead of being orphaned.
            _reap_uid(owner)
            logger.warning(
                "[MTP-vendored] singleton removal raised after departure; "
                "requeueing uid=%d: %s",
                owner,
                exc,
            )
        batch_gen._unprocessed_sequences.appendleft(sequence)
        logger.info(
            "[MTP-vendored] uid=%d yielded the singleton verifier at a token "
            "boundary (emitted=%d remaining=%d) to batch with waiting requests",
            owner,
            emitted,
            remaining,
        )
        return True

    _base_next = getattr(batch_gen, "next", None)

    def _yielding_next(*args, **kwargs):
        if _admission_owner_uid is not None and _others_waiting():
            _requeue_owner_at_boundary()
        return _base_next(*args, **kwargs)

    if callable(_base_next) and hasattr(batch_gen, "_unprocessed_sequences"):
        batch_gen.next = _yielding_next
        batch_gen._mtp_vendored_requeue_owner = _requeue_owner_at_boundary
    batch_gen._mtp_vendored_at_token_boundary = _at_token_boundary
    batch_gen._mtp_vendored_stats = _stats
    gb._mtp_vendored_state = _state
    gb._mtp_vendored_disabled_uids = _disabled_uids
    gb._mtp_vendored_terminal_uids = _terminal_uids
    batch_gen._mtp_vendored_admission_owner = None

    def _teardown_vendored():
        # Retained callbacks must not keep a retired batch/generator alive.
        nonlocal batch_gen, gb, _base_next, _orig_remove, _orig_step, _orig_next
        for uid in list(_state):
            _reap_uid(uid)
        if _close_head_capture is not None:
            _close_head_capture()
        _disabled_uids.clear()
        _terminal_uids.clear()
        _initial_skip_logged.clear()
        del batch_gen, gb, _base_next, _orig_remove, _orig_step, _orig_next

    batch_gen._mtp_vendored_teardown = _teardown_vendored

    logger.info(
        "[MTP-vendored] installed on GenerationBatch._step "
        "(single-request adaptive chain-of-K with request-local sampling; "
        "request state reaped on finish/remove)."
    )
    return True


def _config_vetted_mtp_supports_spec_decode(model_type: str | None) -> bool:
    """Return True for model types that passed config-driven MTP eligibility.

    Some older alias profiles still carry ``supports_spec_decode=False`` even
    when the checkpoint config advertises a Qwen MTP head. The CLI promotes the
    eligibility gate's model_type into SchedulerConfig only after
    ``detect_mtp_eligibility`` accepts the config; keep the scheduler override
    narrowly tied to the model families this MTP runtime supports.
    """

    return model_type in {
        "qwen3_5",
        "qwen3_5_moe",
        "hy_v3",
        "qwen4_exp",
        "qwen4_moe",
        "gemma4",
        "gemma4_unified",
    }


def _replay_dspark_committed(
    model: Any,
    cache_snapshot: list[Any],
    verify_input: mx.array,
    token_count: int,
) -> list[Any]:
    """Replay only committed target tokens into a pre-verify cache snapshot."""

    committed = verify_input[:, :token_count]
    replay_logits = model(committed, cache=cache_snapshot)
    mx.eval(replay_logits, model._last_dspark_hidden)
    return cache_snapshot


def _adapt_dspark_depth(
    current_depth: int,
    max_depth: int,
    accepted: int,
    proposed: int,
    low_accept_streak: int,
) -> tuple[int, int, bool]:
    """Adjust DSpark depth and report whether a baseline cooldown is due."""

    if proposed > 0 and accepted == proposed:
        return min(max_depth, current_depth + 1), 0, False
    if accepted <= 1:
        next_depth = max(1, current_depth - 1)
        next_streak = low_accept_streak + 1
        if next_streak >= 3:
            return 1, 0, True
        return next_depth, next_streak, False
    return current_depth, 0, False


def _dspark_sampling_logprobs(logits: mx.array, params: Any) -> mx.array:
    """Return the exact normalized distribution used by mlx-lm sampling."""
    from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p

    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    top_p = float(getattr(params, "top_p", 0.0) or 0.0)
    min_p = float(getattr(params, "min_p", 0.0) or 0.0)
    top_k = int(getattr(params, "top_k", 0) or 0)
    temperature = float(getattr(params, "temperature", 0.0) or 0.0)
    if 0.0 < top_p < 1.0:
        logprobs = apply_top_p(logprobs, top_p)
    if min_p:
        logprobs = apply_min_p(logprobs, min_p)
    if 0 < top_k < logprobs.shape[-1]:
        logprobs = apply_top_k(logprobs, top_k)
    if temperature > 0.0:
        logprobs = logprobs / temperature
    return logprobs - mx.logsumexp(logprobs, axis=-1, keepdims=True)


def _install_dspark(
    batch_gen: "BatchGenerator",
    model: Any,
    requests: dict[str, Any],
    uid_to_request_id: dict[int, str],
    max_draft: int,
) -> bool:
    """Install DeepSeek V4's checkpoint-native DSpark draft/verify loop.

    V1 is deliberately single-request and greedy. Target verification remains
    authoritative, including request logits processors; finite-precision batch
    evaluation may still choose a different token when target logits are tied.
    """

    if not all(
        hasattr(model, name)
        for name in ("dspark_forward", "make_dspark_cache", "_last_dspark_hidden")
    ):
        logger.warning("[DSpark] disabled: loaded model lacks DSpark runtime hooks")
        return False
    if not getattr(model, "mtp", None):
        logger.warning("[DSpark] disabled: checkpoint did not load DSpark weights")
        return False

    checkpoint_k = int(getattr(model.args, "dspark_block_size", 0))
    if checkpoint_k <= 0:
        logger.warning("[DSpark] disabled: checkpoint has no valid block size")
        return False
    draft_k = min(int(max_draft), checkpoint_k)
    gb = getattr(batch_gen, "_generation_batch", None)
    if gb is None:
        logger.warning("[DSpark] disabled: incompatible mlx-lm BatchGenerator")
        return False

    _orig_step = gb._step
    _orig_next = gb.next
    _caches: dict[int, list[Any]] = {}
    _pending: dict[int, list[tuple[int, mx.array]]] = {}
    # Retain enough state to roll back a verify round if a stop condition is
    # reached part-way through its accepted tokens. DeepSeek V4's pooling
    # caches are not trimmable, so exact replay is the only safe rollback.
    _pending_replay: dict[int, tuple[Any, mx.array]] = {}
    _depths: dict[int, int] = {}
    _cooldowns: dict[int, int] = {}
    _dspark_parameters = inspect.signature(model.dspark_forward).parameters
    _supports_variable_depth = "max_draft_tokens" in _dspark_parameters
    _supports_draft_sampler = "draft_sampler" in _dspark_parameters
    # The 0731 checkpoint predicts five rows, but the target verify kernel has
    # a measured K=5 shape cliff on Apple Silicon: compared with K=4 it costs
    # ~54% more for only ~6% more committed tokens on a coding workload. Keep
    # the checkpoint capability intact while capping the adaptive runtime at
    # the empirically efficient shape. Non-variable third-party hooks retain
    # their original fixed depth.
    runtime_max_k = min(draft_k, 4) if _supports_variable_depth else draft_k
    _stats = {
        "verify_steps": 0,
        "draft_tokens_proposed": 0,
        "tokens_accepted": 0,
        "fallthrough_steps": 0,
        "errors": 0,
        "full_accept_rounds": 0,
    }
    _uid_stats: dict[int, dict[str, Any]] = {}

    def _request_stats(uid: int) -> dict[str, Any]:
        return _uid_stats.setdefault(
            uid,
            {
                "verify_steps": 0,
                "draft_tokens_proposed": 0,
                "tokens_accepted": 0,
                "full_accept_rounds": 0,
                "fallback_events": 0,
                "draft_ms": 0.0,
                "verify_ms": 0.0,
                "sample_ms": 0.0,
                "rollback_ms": 0.0,
                "low_accept_streak": 0,
                "min_depth": runtime_max_k,
                "max_depth": runtime_max_k,
                "depth_stats": {},
            },
        )

    def _sampling_params(uid: int):
        request_id = uid_to_request_id.get(uid)
        request = requests.get(request_id) if request_id else None
        return getattr(request, "sampling_params", None)

    def _dspark_step():
        if (
            gb._next_tokens is None
            or gb._next_tokens.shape[0] != 1
            or len(gb.uids) != 1
        ):
            _stats["fallthrough_steps"] += 1
            return _orig_step()
        uid = gb.uids[0]
        uid_stats = _request_stats(uid)
        cooldown = _cooldowns.get(uid, 0)
        if cooldown > 0:
            _cooldowns[uid] = cooldown - 1
            _stats["fallthrough_steps"] += 1
            return _orig_step()
        params = _sampling_params(uid)
        # Seeded decoding has a stricter baseline-stream reproducibility
        # contract. Keep it on the ordinary path until DSpark owns a separate
        # per-request acceptance key without perturbing the target sampler.
        if params is not None and getattr(params, "seed", None) is not None:
            _stats["fallthrough_steps"] += 1
            return _orig_step()
        processors = getattr(gb, "logits_processors", None)
        request_processors = processors[0] if processors and processors[0] else []
        stochastic = params is not None and params.temperature not in (None, 0.0)
        if stochastic:
            # The residual sampler is mathematically correct for one isolated
            # proposal, but real multi-round Codex runs exposed state/RNG
            # divergence and severe repetition at temperature=1. Keep user
            # output authoritative by taking mlx-lm's ordinary sampler until
            # stochastic DSpark has a per-request RNG stream plus a real-model
            # multi-round distribution-equivalence gate. Greedy DSpark remains
            # enabled and retains its speedup.
            _stats["fallthrough_steps"] += 1
            return _orig_step()

        inputs = gb._next_tokens
        last_token = int(inputs[0].item())
        hidden = getattr(model, "_last_dspark_hidden", None)
        if hidden is None or hidden.shape[0] != 1:
            _stats["fallthrough_steps"] += 1
            return _orig_step()
        dspark_cache = _caches.get(uid)
        if dspark_cache is None:
            take_primed = getattr(model, "take_dspark_primed", None)
            dspark_cache = take_primed(gb.prompt_cache) if take_primed else None
            if dspark_cache is None:
                dspark_cache = model.make_dspark_cache()
            _caches[uid] = dspark_cache
        current_k = _depths.setdefault(uid, runtime_max_k)
        offsets_before = [cache.offset for cache in dspark_cache]
        q_logprobs: list[mx.array] = []
        q_context = None
        if request_processors:
            q_context = mx.concatenate([gb._token_context[0].tokens, inputs])

        def _sample_draft(row_logits, _idx):
            nonlocal q_context
            for processor in request_processors:
                row_logits = processor(q_context, row_logits)
            row_q = _dspark_sampling_logprobs(row_logits, params)
            token = mx.random.categorical(row_q)
            q_logprobs.append(row_q[0])
            if request_processors:
                q_context = mx.concatenate([q_context, token.reshape(-1)])
            return token

        phase_t0 = time.perf_counter()
        try:
            draft_kwargs: dict[str, Any] = {}
            if _supports_variable_depth:
                draft_kwargs["max_draft_tokens"] = current_k
            if _supports_draft_sampler:
                draft_kwargs["draft_sampler"] = _sample_draft if stochastic else None
            proposal = model.dspark_forward(
                inputs[:, None], hidden, dspark_cache, **draft_kwargs
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[DSpark] draft failed; falling back: %r", exc)
            _stats["errors"] += 1
            _caches.pop(uid, None)
            return _orig_step()
        if proposal is None:
            return _orig_step()

        output_ids, _ = proposal
        draft = [int(v) for v in output_ids[0, 1 : current_k + 1].tolist()]
        uid_stats["draft_ms"] = (
            float(uid_stats["draft_ms"]) + (time.perf_counter() - phase_t0) * 1000
        )
        K = len(draft)
        _stats["verify_steps"] += 1
        _stats["draft_tokens_proposed"] += K
        uid_stats["verify_steps"] += 1
        uid_stats["draft_tokens_proposed"] += K
        import copy

        target_cache_snapshot = copy.deepcopy(gb.prompt_cache)
        phase_t0 = time.perf_counter()
        try:
            verify_input = mx.concatenate(
                [inputs[:, None], mx.array([draft], dtype=inputs.dtype)], axis=1
            )
            from .models.deepseek_v4_rollback import armed

            with armed():
                verify_logits = model(verify_input, cache=gb.prompt_cache)
            verify_hidden = model._last_dspark_hidden
            mx.eval(verify_logits, verify_hidden)
            verify_elapsed_ms = (time.perf_counter() - phase_t0) * 1000
            uid_stats["verify_ms"] = float(uid_stats["verify_ms"]) + verify_elapsed_ms
        except Exception as exc:  # noqa: BLE001
            logger.warning("[DSpark] verify failed; falling back: %r", exc)
            _stats["errors"] += 1
            # Verification may have advanced a non-trimmable target cache
            # before raising.  Baseline decoding must resume from the exact
            # pre-verify state, never from speculative state.
            gb.prompt_cache = target_cache_snapshot
            for cache, old_offset in zip(dspark_cache, offsets_before):
                delta = cache.offset - old_offset
                if delta > 0 and cache.is_trimmable():
                    cache.trim(delta)
            _caches.pop(uid, None)
            return _orig_step()

        phase_t0 = time.perf_counter()
        accepted = 0
        preds_list: list[int] = []
        processed_logprobs: list[mx.array] = []
        token_context = None
        if request_processors:
            token_context = gb._token_context[0].update_and_fetch(inputs)
        for idx in range(K + 1):
            sample_logits = verify_logits[0:1, idx]
            for processor in request_processors:
                sample_logits = processor(token_context, sample_logits)
            logprobs = (
                _dspark_sampling_logprobs(sample_logits, params)
                if stochastic
                else sample_logits - mx.logsumexp(sample_logits, axis=-1, keepdims=True)
            )
            if stochastic:
                processed_logprobs.append(logprobs[0])
                if idx < K and request_processors:
                    token_context = mx.concatenate(
                        [token_context, mx.array([draft[idx]], dtype=inputs.dtype)]
                    )
                continue
            else:
                pred = int(mx.argmax(logprobs[0], axis=-1).item())
            preds_list.append(pred)
            processed_logprobs.append(logprobs[0])
            if idx == K or pred != draft[idx]:
                break
            accepted += 1
            if request_processors:
                token_context = gb._token_context[0].update_and_fetch(
                    mx.array([draft[idx]], dtype=inputs.dtype)
                )
        if stochastic:
            p_rows = mx.stack(processed_logprobs[:K])
            q_rows = mx.stack(q_logprobs)
            draft_idx = mx.array(draft, dtype=mx.uint32)[:, None]
            p_token = mx.take_along_axis(mx.exp(p_rows), draft_idx, axis=1).squeeze(1)
            q_token = mx.take_along_axis(mx.exp(q_rows), draft_idx, axis=1).squeeze(1)
            accept_flags = mx.random.uniform(shape=(K,)) < mx.minimum(
                1.0, p_token / q_token
            )
            residual = mx.maximum(mx.exp(p_rows) - mx.exp(q_rows), 0)
            residual_sum = mx.sum(residual, axis=-1, keepdims=True)
            residual = mx.where(
                residual_sum > 0,
                residual / residual_sum,
                mx.exp(p_rows),
            )
            residual_tokens = mx.random.categorical(mx.log(residual))
            bonus_token = mx.random.categorical(processed_logprobs[K])
            resolved = mx.concatenate(
                [
                    accept_flags.astype(mx.int32),
                    residual_tokens.astype(mx.int32),
                    bonus_token.reshape(1).astype(mx.int32),
                ]
            ).tolist()
            flags = resolved[:K]
            accepted = next((idx for idx, flag in enumerate(flags) if not flag), K)
            bonus = resolved[K + accepted] if accepted < K else resolved[-1]
            preds_list = draft[:accepted] + [bonus]
        uid_stats["sample_ms"] = (
            float(uid_stats["sample_ms"]) + (time.perf_counter() - phase_t0) * 1000
        )
        rejected = K - accepted
        if accepted == K:
            _stats["full_accept_rounds"] += 1
            uid_stats["full_accept_rounds"] += 1
        if rejected:
            from .models.deepseek_v4_rollback import trim_all

            phase_t0 = time.perf_counter()
            rollback_error = None
            try:
                rollback_ok = trim_all(gb.prompt_cache, rejected)
            except Exception as exc:  # noqa: BLE001
                rollback_error = exc
                rollback_ok = False
            if not rollback_ok:
                # Compatibility fallback for an unknown/new cache class. It
                # is exact but expensive; supported DeepSeek caches use their
                # short-window undo records and never replay the backbone.
                logger.warning(
                    "[DSpark] cache rollback %s; replaying committed prefix%s",
                    "failed" if rollback_error is not None else "unsupported",
                    f": {rollback_error!r}" if rollback_error is not None else "",
                )
                gb.prompt_cache = target_cache_snapshot
                committed_input = verify_input[:, : accepted + 1]
                replay_logits = model(committed_input, cache=gb.prompt_cache)
                replay_hidden = model._last_dspark_hidden
                mx.eval(replay_logits, replay_hidden)
                verify_hidden = replay_hidden
            uid_stats["rollback_ms"] = (
                float(uid_stats["rollback_ms"])
                + (time.perf_counter() - phase_t0) * 1000
            )

        # Only target states for committed inputs may seed the next proposal.
        model._last_dspark_hidden = verify_hidden[:, : accepted + 1]
        primary_lp = (
            gb._next_logprobs[0]
            if gb._next_logprobs is not None and len(gb._next_logprobs) > 0
            else processed_logprobs[0]
        )
        extras = draft[:accepted]
        extra_lps = processed_logprobs[:accepted]
        bonus = preds_list[accepted]
        bonus_lp = processed_logprobs[accepted]
        gb._next_tokens = mx.array([bonus], dtype=inputs.dtype)
        gb._next_logprobs = [bonus_lp]
        mx.async_eval(gb._next_tokens, bonus_lp)
        gb.tokens[0].append(last_token)
        _pending[uid] = list(zip(extras, extra_lps))
        if extras:
            _pending_replay[uid] = (target_cache_snapshot, verify_input)
        _stats["tokens_accepted"] += accepted
        uid_stats["tokens_accepted"] += accepted
        depth_stats = uid_stats["depth_stats"]
        depth_bucket = depth_stats.setdefault(
            current_k, {"rounds": 0, "accepted": 0, "proposed": 0, "verify_ms": 0.0}
        )
        depth_bucket["rounds"] += 1
        depth_bucket["accepted"] += accepted
        depth_bucket["proposed"] += K
        depth_bucket["verify_ms"] += verify_elapsed_ms
        # oMLX's most important operational lesson is that a fixed speculative
        # depth is wrong for coding agents: acceptance changes sharply across
        # prose, JSON and tool-call boundaries.  Use a conservative AIMD-like
        # controller here. Full accepts grow depth; weak rounds shrink it; three
        # weak rounds take a short baseline cooldown and then probe again at K=1
        # instead of permanently disabling DSpark for the rest of the request.
        current_k, low_streak, needs_cooldown = _adapt_dspark_depth(
            current_k,
            runtime_max_k,
            accepted,
            K,
            int(uid_stats["low_accept_streak"]),
        )
        uid_stats["low_accept_streak"] = low_streak
        _depths[uid] = current_k
        uid_stats["min_depth"] = min(int(uid_stats["min_depth"]), current_k)
        uid_stats["max_depth"] = max(int(uid_stats["max_depth"]), current_k)
        if needs_cooldown:
            _cooldowns[uid] = 16
            uid_stats["fallback_events"] = int(uid_stats["fallback_events"]) + 1
        return [last_token], [primary_lp]

    def _finish_uid(uid: int) -> None:
        request_stats = _uid_stats.pop(uid, {})
        attempts = int(request_stats.get("draft_tokens_proposed", 0))
        accepts = int(request_stats.get("tokens_accepted", 0))
        rounds = int(request_stats.get("verify_steps", 0))
        depth_stats = request_stats.get("depth_stats", {})
        depth_summary = ",".join(
            f"k{k}:{v['rounds']}r/{v['accepted']}a/{v['proposed']}p/{v['verify_ms']:.0f}ms"
            for k, v in sorted(depth_stats.items())
        )
        logger.info(
            "[DSpark] completed uid=%s rounds=%d accepted=%d/%d "
            "avg_accept=%.2f full_accept=%d/%d depth=%d..%d "
            "fallback_events=%d timing[draft=%.1fms verify=%.1fms "
            "sample=%.1fms rollback=%.1fms] by_depth=[%s]",
            uid,
            rounds,
            accepts,
            attempts,
            accepts / rounds if rounds else 0.0,
            int(request_stats.get("full_accept_rounds", 0)),
            rounds,
            int(request_stats.get("min_depth", 0)),
            int(request_stats.get("max_depth", 0)),
            int(request_stats.get("fallback_events", 0)),
            float(request_stats.get("draft_ms", 0.0)),
            float(request_stats.get("verify_ms", 0.0)),
            float(request_stats.get("sample_ms", 0.0)),
            float(request_stats.get("rollback_ms", 0.0)),
            depth_summary,
        )
        _pending.pop(uid, None)
        _pending_replay.pop(uid, None)
        _caches.pop(uid, None)
        _depths.pop(uid, None)
        _cooldowns.pop(uid, None)

    def _dspark_next():
        responses = _orig_next()
        if not responses:
            return responses
        for response in responses:
            if response.finish_reason is not None:
                replay_state = _pending_replay.get(response.uid)
                if replay_state is not None:
                    snapshot, verify_input = replay_state
                    # ``GenerationBatch.next`` has already extracted the
                    # finishing row and filtered it out of the live batch.
                    # Rebuild the response-owned cache with only the primary
                    # token that was actually surfaced, excluding queued
                    # accepted draft tokens.
                    restored = _replay_dspark_committed(
                        model, snapshot, verify_input, 1
                    )
                    response.prompt_cache = [cache.extract(0) for cache in restored]
                _finish_uid(response.uid)
        if not _pending:
            return responses

        augmented = list(responses)
        for response in responses:
            if response.finish_reason is not None:
                continue
            pending = _pending.pop(response.uid, None)
            replay_state = _pending_replay.pop(response.uid, None)
            if not pending:
                continue
            try:
                row = gb.uids.index(response.uid)
            except ValueError:
                continue
            for emit_idx, (token, logprobs) in enumerate(pending):
                gb.tokens[row].append(token)
                gb._num_tokens[row] += 1
                finish_reason = None
                match_sequence = None
                current_state = None
                try:
                    new_state, match_sequence, current_state = gb.state_machines[
                        row
                    ].match(gb._matcher_states[row], token)
                    gb._matcher_states[row] = new_state
                    if match_sequence is not None and current_state is None:
                        finish_reason = "stop"
                except Exception:  # noqa: BLE001
                    pass
                if finish_reason is None and gb._num_tokens[row] >= gb.max_tokens[row]:
                    finish_reason = "length"
                if finish_reason is not None:
                    unused = len(pending) - emit_idx - 1
                    if unused and replay_state is not None:
                        snapshot, verify_input = replay_state
                        gb.prompt_cache = snapshot
                        # Commit the primary plus only the accepted tokens that
                        # have actually been surfaced through this response.
                        committed = verify_input[:, : emit_idx + 2]
                        replay_logits = model(committed, cache=gb.prompt_cache)
                        mx.eval(replay_logits, model._last_dspark_hidden)
                    augmented.append(
                        gb.Response(
                            uid=response.uid,
                            token=token,
                            logprobs=logprobs,
                            finish_reason=finish_reason,
                            current_state=current_state,
                            match_sequence=match_sequence,
                            prompt_cache=gb.extract_cache(row),
                            all_tokens=gb.tokens[row],
                        )
                    )
                    gb.filter([i for i in range(len(gb.uids)) if i != row])
                    _finish_uid(response.uid)
                    break
                augmented.append(
                    gb.Response(
                        uid=response.uid,
                        token=token,
                        logprobs=logprobs,
                        finish_reason=None,
                        current_state=current_state,
                        match_sequence=match_sequence,
                        prompt_cache=None,
                        all_tokens=None,
                    )
                )
        return augmented

    gb._step = _dspark_step
    gb.next = _dspark_next
    batch_gen._dspark_stats = _stats

    def _teardown_dspark():
        nonlocal gb, _orig_step, _orig_next
        for state in (
            _caches,
            _pending,
            _pending_replay,
            _depths,
            _cooldowns,
            _uid_stats,
        ):
            state.clear()
        del gb, _orig_step, _orig_next

    batch_gen._dspark_teardown = _teardown_dspark
    logger.info(
        "[DSpark] installed (greedy-only; stochastic requests use plain "
        "decode, checkpoint K=%d, runtime max K=%d)",
        checkpoint_k,
        runtime_max_k,
    )
    return True


def _install_suffix_decoding(
    batch_gen: "BatchGenerator",
    model: Any,
    profile: Any | None,
    max_draft: int,
    max_suffix_len: int,
    min_confidence: float,
    requests: dict[str, Any],
    uid_to_request_id: dict[int, str],
    min_draft_len: int = 2,
) -> bool:
    """Monkey-patch BatchGenerator's GenerationBatch to add SuffixDecoding.

    Drafter-free spec-decode: a suffix-tree index over prompt + emitted
    tokens predicts repeated patterns. This is workload-specific, not a
    general accelerator: it can help long high-overlap copy/code-edit/
    repeated tool-XML traffic, and can regress ordinary chat or model
    families whose generated token path does not match the suffix drafts.

    The hot path lives in ``GenerationBatch._step`` (mlx-lm 0.31+):

      1. Drafter builds up to ``max_draft`` candidate tokens.
      2. We run ``model([X, d_0..d_{K-1}])`` of shape (1, K+1).
      3. Greedy compare argmax(logits[i]) vs draft[i]; accept up to
         first mismatch. ``n_accepted ∈ [0, K]``.
      4. Trim trimmable cache layers by ``K - n_accepted``.
      5. Emit ``n_accepted + 1`` new tokens: ``[d_0..d_{n-1}, bonus]``
         where ``bonus = preds[n_accepted]``.

    Wrapped ``GenerationBatch.next()`` augments the single Response
    that ``_step`` returns with ``n_accepted`` extra synthetic Responses
    so the engine sees the full token burst.

    Falls through to ``_orig_step`` when:
      - batch size != 1 (multi-request not handled in v1),
      - sampler is non-greedy (temperature > 0 / top_p < 1 / top_k > 0),
      - logits processors are configured (would need per-position apply),
      - drafter returns empty (low repetition).

    The architecture allowlist is enforced upstream via
    ``ModelConfig.supports_spec_decode``: hybrid linear-attention models
    (Qwen3.5/3.6 GatedDeltaNet, Granite 4 Mamba2) skip install entirely
    because chunked-batched verify isn't numerically equivalent to
    step-update on recurrent layers — see SUFFIX_POC_REPORT.md.
    """
    from .speculative.suffix_counter import get_global_counter as _suffix_counter
    from .speculative.suffix_decoding import SuffixDecodingDrafter

    if profile is not None and not profile.supports_spec_decode:
        logger.warning(
            "[SuffixDecoding] disabled: model is hybrid (linear-attention/"
            "Mamba). Multi-token verify path is not numerically equivalent "
            "to step-update on recurrent layers. See "
            "evals/results/SUFFIX_POC_REPORT.md."
        )
        return False

    # mlx-lm 0.31+ moved the actual generation step from BatchGenerator
    # to GenerationBatch. The _generation_batch instance is created once
    # in BatchGenerator.__init__ and is mutated (extend/filter) in place
    # — so a single instance-level patch persists across all sequences.
    gb = getattr(batch_gen, "_generation_batch", None)
    if gb is None:
        logger.warning(
            "[SuffixDecoding] disabled: BatchGenerator has no _generation_batch "
            "attribute (mlx-lm version mismatch — expected ≥0.31)."
        )
        return False

    _orig_step = gb._step
    _orig_next = gb.next

    # Per-uid drafter state. Lazy-init on first encounter (we need the
    # request's prompt_token_ids to seed the suffix index).
    _counter = _suffix_counter()
    _drafters: dict[int, SuffixDecodingDrafter] = {}
    # When _step does a verify forward, it stashes the extra emitted
    # tokens here (one entry per accepted draft + bonus). The wrapped
    # ``next()`` then drains the queue, producing one synthetic Response
    # per token so the engine surface stays consistent.
    _pending_emits: dict[int, list[tuple[int, mx.array]]] = {}

    _stats = {
        "verify_steps": 0,
        "fallthrough_steps": 0,
        # Total draft TOKENS proposed across all verify steps (i.e., the
        # sum of K over verify_steps), not the count of verify proposals.
        # Mirrors ``DraftStats.total_draft_tokens_proposed`` naming.
        "draft_tokens_proposed": 0,
        "tokens_accepted": 0,
        "errors": 0,
        # Diagnostic breakdown of WHY we fell through. Sum should equal
        # ``fallthrough_steps``. Useful when debugging "no drafts, no
        # speedup" reports — points at the specific guard.
        "ft_batch_size": 0,
        "ft_uids_size": 0,
        "ft_non_greedy": 0,
        "ft_logits_processors": 0,
        "ft_no_draft": 0,
        "ft_cooldown": 0,
        "ft_non_trimmable_cache": 0,
        # Error fallbacks are fallthroughs too. Without this key the
        # breakdown stops summing to ``fallthrough_steps`` exactly when
        # something is going wrong — which is when the breakdown is being
        # read. (The exported counter already tracks ``ft_error``; this is
        # the local dict catching up.)
        "ft_error": 0,
        # Backoff observability: how many times the skip window re-armed,
        # and the current level (0 = eager). A low-overlap request should
        # show a handful of trips and then go quiet; a high-overlap one
        # should show zero.
        "cooldown_trips": 0,
        "cooldown_level": 0,
        # Current adaptive draft width (see _current_k).
        "k_current": 0,
    }

    # Per-UID drafting state. MUST be keyed by request: the drafter itself
    # already is (``_drafters``), and sharing the window / width / queued
    # history across requests means a request that finishes mid-cooldown
    # hands the next one up to ``_COOLDOWN_MAX`` skipped steps it never
    # earned — and, worse, ``pending`` would flush one request's tokens into
    # another's suffix tree, silently corrupting its drafts.
    #
    #   cooldown : steps left in the current skip window
    #   level    : backoff level, 0 = eager (draft every step)
    #   zeros    : consecutive zero-accept verifies
    #   k        : current adaptive draft width
    #   pending  : tokens emitted while skipping, held as unread mlx arrays
    #
    # Cleared alongside ``_drafters`` when the request finishes.
    _uid_state: dict[int, dict] = {}

    def _reset_state_gauges_if_idle() -> None:
        """Return the state gauges to their at-rest values when no request
        is left holding them.

        ``draft_width`` and ``backoff_level`` describe the CURRENTLY
        drafting request. Once the last ``_uid_state`` entry is reaped they
        describe nothing, and a scrape taken while the server is idle would
        otherwise keep reporting whatever the final request happened to end
        on — a deeply backed-off value looks like a server still in trouble
        long after the traffic that caused it stopped.
        """
        if not _uid_state:
            _counter.set_state(_K_MIN, 0)

    def _reap_uid(uid: int) -> None:
        """Drop every per-uid structure this installer owns.

        One helper so the three exit paths (normal finish, synthetic-emit
        finish, abort) cannot drift apart — the abort path was already
        missing two of the three.
        """
        _pending_emits.pop(uid, None)
        _drafters.pop(uid, None)
        _uid_state.pop(uid, None)

    def _state_for(uid: int) -> dict:
        st = _uid_state.get(uid)
        if st is None:
            st = {
                "cooldown": 0,
                "level": 0,
                "zeros": 0,
                "k": _K_MIN,
                "pending": [],
            }
            _uid_state[uid] = st
            # Publish immediately. A request that only ever takes
            # ``no_draft`` fallthroughs, or ends before its first successful
            # verify, would otherwise leave the gauges showing the PREVIOUS
            # request's width and backoff level.
            _counter.set_state(_K_MIN, 0)
        return st

    # Backoff: each re-trip doubles the skip window, so a request whose
    # traffic has no drafter signal stops paying verify overhead after a
    # handful of probes instead of forever.
    #
    # The fixed-10 cooldown this replaces re-armed on a 3-miss trigger every
    # time, so low-overlap traffic paid 3 wasted verifies per 13 steps —
    # ~23% of steps, and a verify costs ~3.4x a plain forward on M3 Pro.
    # Measured on gemma-4-12b-4bit: accept_ratio 0.044 on free-form
    # generation, 12.6 vs 18.5 tok/s (-32%) with the cooldown "working".
    _COOLDOWN_TRIGGER = 3
    _COOLDOWN_BASE = 10
    # Cap the window so a request that turns high-overlap late (a chat that
    # starts emitting a big code block) still re-probes within a bounded
    # number of tokens rather than never. Kept deliberately small: at one
    # probe per window, a 320-step cap costs ~0.3% of steps, and a deeper
    # cap made recovery too slow — a low-then-high request measured 22.8
    # tok/s against 33.2 for the same work on a fresh drafter, because it
    # could not climb out of the window it had entered.
    _COOLDOWN_MAX = 320
    # Minimum accepted draft tokens for a verify to count as "this traffic
    # has drafter signal" and walk the backoff level down. 1-of-K is noise —
    # crediting it kept low-overlap traffic oscillating back to eager.
    _BACKOFF_DECAY_MIN_ACCEPT = 2

    # Adaptive draft width. The cost of a verify is superlinear in K — on
    # gemma-4-12b-4bit / M3 Pro a 9-wide forward costs 3.44x a 1-wide one —
    # so a FIXED K=8 makes every probe expensive. That is what a short
    # response pays and never amortises: backoff needs 3 misses to engage,
    # 3 x 3.44 ~ 10 forward-equivalents, which on a 74-token answer is 13%
    # before the window ever helps.
    #
    # So ramp instead: probe narrow, widen only once the traffic has proven
    # it accepts. Full acceptance doubles K (2 -> 4 -> 8, reaching the cap
    # within a few verifies on genuinely high-overlap traffic); a partial
    # accept drops K to just above what landed, which is the width that
    # would have been free.
    #
    # The floor has to clear ``min_draft_len``: a draft shorter than that is
    # discarded before it is ever verified, and width only grows AFTER a
    # verify — so starting below it deadlocks at the floor and silently
    # disables suffix decoding for the whole request. Clamped to
    # ``max_draft`` on the other side, since ``num_speculative_tokens``
    # accepts 1 and a floor of 2 would issue two-token drafts against a
    # configured cap of one.
    _K_MIN = min(max(2, min_draft_len), max_draft)

    def _is_greedy_for_uid(uid: int) -> bool:
        """Detect whether the request's sampler is effectively greedy.

        With ``temperature == 0`` mlx-lm short-circuits to argmax, so
        top_p / top_k are no-ops in that regime — we only check the
        temperature. (Defaults of top_p=0.9 / top_k=0 are common and
        don't actually change the sampler when temp=0.)

        Greedy verify only matches the user-requested distribution
        when the actual sampler is greedy; otherwise we fall through to
        keep token-stream stochasticity intact.
        """
        req_id = uid_to_request_id.get(uid)
        req = requests.get(req_id) if req_id else None
        if req is None or req.sampling_params is None:
            return True
        sp = req.sampling_params
        if sp.temperature is None or sp.temperature == 0.0:
            return True
        return False

    def _suffix_step():
        """Wrapped GenerationBatch._step.

        Original signature: ``() -> (List[int], List[mx.array])``.
        We preserve that contract — return the **single** primary token
        (= the input that was just fed through the model) plus its
        logprobs. Additional emitted tokens (accepted drafts + bonus)
        are stashed in ``_pending_emits`` for ``_suffix_next`` to drain.
        """
        # Single-request guard. _next_tokens has shape (B,).
        if gb._next_tokens is None or gb._next_tokens.shape[0] != 1:
            _stats["fallthrough_steps"] += 1
            _stats["ft_batch_size"] += 1
            _counter.record_fallthrough("batch_size")
            return _orig_step()

        if len(gb.uids) != 1:
            _stats["fallthrough_steps"] += 1
            _stats["ft_uids_size"] += 1
            _counter.record_fallthrough("uids_size")
            return _orig_step()

        uid = gb.uids[0]
        if not _is_greedy_for_uid(uid):
            _stats["fallthrough_steps"] += 1
            _stats["ft_non_greedy"] += 1
            _counter.record_fallthrough("non_greedy")
            return _orig_step()

        # Skip when logits_processors are set — applying them at every
        # speculative position would change the math in a way the
        # standalone PoC didn't validate. Defer to a follow-up.
        # Defensive ``getattr``: GenerationBatch grew this attribute in
        # mlx-lm 0.31; older builds would AttributeError here and silently
        # disable the entire suffix-decoding install.
        _lp = getattr(gb, "logits_processors", None)
        if _lp and any(p for p in _lp if p):
            _stats["fallthrough_steps"] += 1
            _stats["ft_logits_processors"] += 1
            _counter.record_fallthrough("logits_processors")
            return _orig_step()

        # Lazy-init drafter on first encounter for this uid.
        drafter = _drafters.get(uid)
        if drafter is None:
            req_id = uid_to_request_id.get(uid)
            req = requests.get(req_id) if req_id else None
            prompt_ids = (
                list(req.prompt_token_ids)
                if req is not None and req.prompt_token_ids
                else []
            )
            drafter = SuffixDecodingDrafter(
                max_draft_tokens=max_draft,
                max_suffix_len=max_suffix_len,
                min_confidence=min_confidence,
            )
            drafter.add_prompt_tokens(prompt_ids)
            # Catch up any tokens already in gb.tokens[0] (rare path —
            # only if suffix decoding were enabled mid-stream).
            try:
                for t in gb.tokens[0]:
                    drafter.add_generated_token(int(t))
            except Exception:  # noqa: BLE001
                pass
            _drafters[uid] = drafter

        st = _state_for(uid)

        # The token we're about to feed (= last step's sampled token).
        # Also the one ``_orig_step`` would return as ``inputs.tolist()``.
        inputs = gb._next_tokens

        # Cooldown check FIRST — before anything that costs.
        #
        # Note what is NOT done here: ``int(inputs[0].item())``. That is a
        # device->host sync, and mlx-lm's step loop is otherwise fully async
        # (``async_eval`` overlaps device work with engine bookkeeping), so
        # forcing a sync on EVERY step stalls the pipeline. It is the fixed
        # per-step cost that kept low-overlap traffic ~13% slow even after
        # the backoff had stopped both the verify forwards and the draft
        # construction — the drafter's own CPU work is negligible by
        # comparison (measured: 0.0006 ms/token for the tree insert,
        # 0.008 ms for a draft, against a ~62 ms forward).
        #
        # Instead the array is queued unread and drained in one batch when
        # the window ends, which is the only point the tree is needed.
        if st["cooldown"] > 0:
            st["cooldown"] -= 1
            st["pending"].append(inputs)
            _stats["fallthrough_steps"] += 1
            _stats["ft_cooldown"] += 1
            _counter.record_fallthrough("cooldown")
            return _orig_step()

        # Coming out of a window (or never in one): bring the suffix tree up
        # to date. One sync for the whole batch rather than one per step.
        if st["pending"]:
            for arr in st["pending"]:
                drafter.add_generated_token(int(arr[0].item()))
            st["pending"].clear()
        last_token = int(inputs[0].item())
        drafter.add_generated_token(last_token)

        # Build draft at the current adaptive width.
        drafter.max_draft_tokens = st["k"]
        try:
            draft = drafter.get_draft()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[SuffixDecoding] drafter error: {e!r}")
            _stats["errors"] += 1
            _stats["fallthrough_steps"] += 1
            _stats["ft_error"] += 1
            _counter.record_error()
            return _orig_step()

        if not draft or len(draft) < min_draft_len:
            # No (or too-short) repetition signal — vanilla step.
            # Short drafts on free-form text would pay verify-forward
            # overhead for almost no acceptance gain (chat regression-
            # floor). Skip them.
            _stats["fallthrough_steps"] += 1
            _stats["ft_no_draft"] += 1
            _counter.record_fallthrough("no_draft")
            return _orig_step()

        K = len(draft)

        # Defense-in-depth: even though ``profile.supports_spec_decode``
        # already gates installation on hybrid arches, verify that EVERY
        # cache layer is trimmable before paying the verify-forward cost.
        # If any layer can't trim and we end up needing to roll back, the
        # cache state would silently diverge — better to fall through.
        # Preflight the maximum possible rollback amount before the verify
        # forward mutates anything. Composite caches are checked recursively,
        # so one side-cache cannot refuse after its sibling already trimmed.
        from .cache_rollback import can_advance

        if not all(can_advance(c, K) for c in gb.prompt_cache):
            _stats["fallthrough_steps"] += 1
            _stats["ft_non_trimmable_cache"] += 1
            _counter.record_fallthrough("non_trimmable_cache")
            return _orig_step()

        _stats["verify_steps"] += 1
        _stats["draft_tokens_proposed"] += K

        # Verify forward: [last_token, d_0..d_{K-1}] of shape (1, K+1).
        try:
            draft_arr = mx.array([draft], dtype=inputs.dtype)
            verify_input = mx.concatenate([inputs[:, None], draft_arr], axis=1)
            verify_logits = gb.model(verify_input, cache=gb.prompt_cache)
            # logits shape (1, K+1, V); greedy verify.
            preds = mx.argmax(verify_logits, axis=-1)
            mx.eval(preds)
            preds_list = preds.tolist()[0]
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[SuffixDecoding] verify forward failed: {e!r}")
            _stats["errors"] += 1
            _stats["fallthrough_steps"] += 1
            _stats["ft_error"] += 1
            # The attempt happened — ``_stats`` counted it above the forward
            # and the exported totals must agree, or a model that fails
            # verification repeatedly shows an attempt rate that quietly
            # understates the work being done.
            _counter.record_verify(K, 0)
            _counter.record_error()
            # Cache was not advanced because the forward raised; safe to
            # retry via vanilla path below.
            return _orig_step()

        # Accept up to first mismatch (greedy).
        n_accepted = 0
        for i in range(K):
            if preds_list[i] == draft[i]:
                n_accepted += 1
            else:
                break

        # Cooldown bookkeeping: track consecutive zero-accept verifies
        # so workloads with weak drafter signal (e.g., free-form chat)
        # automatically stop paying verify overhead.
        #
        # First trip needs ``_COOLDOWN_TRIGGER`` misses so a brief stumble in
        # otherwise-accepting traffic doesn't cost a skip window. Once we
        # HAVE backed off, a single miss re-arms: the previous window already
        # established this traffic has no drafter signal, so waiting for two
        # more misses just buys two more wasted verifies. Each re-trip
        # doubles the window (10, 20, 40 … capped), so a low-overlap request
        # converges to ~no drafting after a handful of probes.
        # Adaptive width update. Full acceptance means the draft was too
        # SHORT — we left tokens on the table — so double. A partial accept
        # means we paid for K but only n landed; retarget just above n.
        if n_accepted >= K:
            st["k"] = min(st["k"] * 2, max_draft)
        else:
            st["k"] = max(_K_MIN, min(n_accepted + 1, max_draft))
        _stats["k_current"] = st["k"]

        if n_accepted == 0:
            st["zeros"] += 1
            trigger = _COOLDOWN_TRIGGER if st["level"] == 0 else 1
            if st["zeros"] >= trigger:
                st["level"] += 1
                st["cooldown"] = min(
                    _COOLDOWN_BASE * (2 ** (st["level"] - 1)),
                    _COOLDOWN_MAX,
                )
                st["zeros"] = 0
                _stats["cooldown_trips"] += 1
                _stats["cooldown_level"] = st["level"]
                _counter.record_cooldown_trip(st["level"])
        else:
            st["zeros"] = 0
            # DECAY one level, don't reset to eager. A single lucky accept in
            # otherwise-signalless traffic must not undo several levels of
            # backoff — with a full reset, low-overlap traffic kept
            # re-arming (measured: 8 trips, level back to 0, still -24%).
            # Sustained acceptance walks the level back down within a few
            # verifies, so a chat that starts emitting a repeated code block
            # still reaches full speed quickly.
            #
            # A 1-of-K accept is noise, not signal: require at least
            # ``_BACKOFF_DECAY_MIN_ACCEPT`` accepted draft tokens before
            # crediting the traffic with having drafter signal.
            #
            # The noise floor has to be checked BEFORE the strong-signal
            # branch, not alongside it. After a back-off the adaptive width
            # is ``_K_MIN`` (2), where a single accepted token satisfies
            # ``n_accepted * 2 >= K`` — so without this guard the one
            # outcome the policy calls noise would reset the whole level,
            # and low-overlap traffic with the occasional 1-of-2 accept
            # would bounce back to eager drafting instead of converging.
            # That is precisely the regression the back-off exists to stop.
            # Clamped to the configured width, not absolute: with
            # ``max_draft=1`` a 1-of-1 accept IS full acceptance, and an
            # absolute floor of 2 would make that configuration unable to
            # ever leave a back-off — every later isolated miss would arm a
            # longer cooldown however well the drafts in between landed.
            _decay_floor = min(_BACKOFF_DECAY_MIN_ACCEPT, K)
            if st["level"] and n_accepted >= _decay_floor:
                if n_accepted * 2 >= K:
                    # STRONG signal — at least half the draft landed. This is
                    # unambiguously high-overlap traffic; go straight back to
                    # eager rather than walking down one level per verify,
                    # which a deep window gives too few chances to do.
                    st["level"] = 0
                else:
                    # Real but weak signal — walk down one level.
                    st["level"] -= 1
                _stats["cooldown_level"] = st["level"]

        # Publish AFTER the backoff transition. Publishing before it left the
        # gauge showing the pre-reset level, permanently so if the request
        # finished on that burst.
        _counter.set_state(st["k"], st["level"])

        n_rejected = K - n_accepted
        if n_rejected > 0:
            from .cache_rollback import trim_all

            if not trim_all(gb.prompt_cache, n_rejected):
                raise RuntimeError(
                    "suffix verification cache rollback violated its preflight"
                )

        # Token emission accounting.
        #
        # _orig_step emits one token per call: the ``inputs`` it just
        # fed through the model (= what was previously in
        # ``_next_tokens``). The newly-sampled token is stashed in
        # ``_next_tokens`` for the next step.
        #
        # For spec-decode the verify forward consumed K+1 tokens
        # (last_token + K drafts), so we have committed to the cache
        # ``[..., last_token, d_0..d_{n_accepted-1}]`` after trim.
        # Tokens that NEED to surface on the response stream:
        #
        #   - last_token   ← primary, returned by this _step (1 token)
        #   - d_0..d_{n-1} ← accepted drafts (n tokens, drained by
        #                    _suffix_next as synthetic responses)
        #
        # The bonus (= preds[n_accepted], the correction at the
        # rejection point or the post-K bonus) is **NOT** emitted this
        # step — it gets stashed in _next_tokens and surfaces as the
        # primary of the NEXT _step call. Otherwise it would duplicate
        # (see early bug: every-other-token doubling).
        bonus = preds_list[n_accepted]

        full_logprobs = verify_logits - mx.logsumexp(
            verify_logits, axis=-1, keepdims=True
        )
        # The primary's logprobs come from the PREVIOUS step (saved in
        # gb._next_logprobs). Passing them through preserves the same
        # contract as _orig_step.
        primary_logprobs = (
            gb._next_logprobs[0]
            if gb._next_logprobs is not None and len(gb._next_logprobs) > 0
            else full_logprobs[0, 0, :]
        )
        extra_tokens = list(draft[:n_accepted])
        extra_logprobs: list[mx.array] = []
        for i in range(n_accepted):
            # full_logprobs[0, i, :] is the logprobs row that PRODUCED
            # the token at sequence position N+i+1, i.e. d_i.
            extra_logprobs.append(full_logprobs[0, i, :])
        # logprobs row at position n_accepted is the one that produced
        # the bonus — used for the bonus surfacing in the next step.
        bonus_logprobs = full_logprobs[0, n_accepted, :]

        # Drafter history += newly-committed tokens. We add ONLY the
        # accepted drafts here; ``bonus`` will be added on the next
        # ``_suffix_step`` call (line ~1235 ``drafter.add_generated_token
        # (last_token)`` where ``last_token = bonus`` since we just
        # stashed it in ``_next_tokens``). Adding it here too would
        # double-index it in the suffix tree and skew future drafts.
        for tok in extra_tokens:
            drafter.add_generated_token(tok)
        drafter.record_acceptance(n_accepted)
        _stats["tokens_accepted"] += n_accepted
        _counter.record_verify(K, n_accepted)

        # Update gb state for the next _step call. Bonus becomes the
        # next step's primary input. async_eval overlaps device work
        # with engine bookkeeping (matches _orig_step's pattern).
        bonus_arr = mx.array([bonus], dtype=inputs.dtype)
        gb._next_tokens = bonus_arr
        gb._next_logprobs = [bonus_logprobs]
        mx.async_eval(bonus_arr, bonus_logprobs)

        # _step normally appends inputs.tolist()[i] to gb.tokens[i].
        # We do the same for last_token (the primary that we return).
        # The extra tokens get appended in the next() wrapper as each
        # synthetic Response is built, mirroring _orig_step's flow.
        gb.tokens[0].append(last_token)

        # Stash extras for next() to drain.
        _pending_emits[uid] = list(zip(extra_tokens, extra_logprobs))

        return [last_token], [primary_logprobs]

    def _suffix_next():
        """Wrapped GenerationBatch.next.

        Calls ``_orig_next`` (which calls our wrapped ``_step``) for the
        primary Response, then for each pending extra token builds a
        synthetic Response, handling stop-token / max-tokens like the
        original ``next()`` does.
        """
        responses = _orig_next()

        # Drop drafters for finished uids unconditionally — each drafter
        # holds up to ``max_history`` indexed tokens, so a leak here adds
        # up over a long-running server even on workloads that never hit
        # the synthetic-emit path. Run this before the early-return so
        # plain (non-spec-decode) finishes are also reaped.
        if responses:
            for r in responses:
                if r.finish_reason is not None:
                    _reap_uid(r.uid)
            _reset_state_gauges_if_idle()

        if not _pending_emits or not responses:
            return responses

        augmented = list(responses)
        for r in responses:
            uid = r.uid
            if r.finish_reason is not None:
                # Already reaped above — just skip.
                continue

            pending = _pending_emits.pop(uid, None)
            if not pending:
                continue

            # Find this uid's row in gb (post _orig_next, gb may have
            # been filtered if the primary finished — but we already
            # filtered out finished primaries above).
            try:
                row = gb.uids.index(uid)
            except ValueError:
                # Sequence already gone (filtered by _orig_next somehow);
                # bail out for this uid.
                continue

            for emit_idx, (tok, lp) in enumerate(pending):
                # Append to gb.tokens[row] for the synthetic emit; matches
                # the bookkeeping our wrapped _step already does for the
                # primary token (mlx-lm's original _step does NOT append).
                gb.tokens[row].append(tok)
                gb._num_tokens[row] += 1

                # Run the stop-machine on this token to detect stop seqs.
                finish_reason = None
                match_sequence = None
                current_state = None
                try:
                    new_state, match_sequence, current_state = gb.state_machines[
                        row
                    ].match(gb._matcher_states[row], tok)
                    gb._matcher_states[row] = new_state
                    if match_sequence is not None and current_state is None:
                        finish_reason = "stop"
                except Exception:  # noqa: BLE001
                    # If the matcher is in an unexpected state for any
                    # reason, treat the synthetic emit as plain. We'd
                    # rather emit a token than crash the request.
                    pass

                if finish_reason is None and gb._num_tokens[row] >= gb.max_tokens[row]:
                    finish_reason = "length"

                if finish_reason is not None:
                    # Roll back KV cache for any *unconsumed* accepted
                    # drafts. The verify forward in ``_suffix_step``
                    # advanced the cache through ALL ``n_accepted``
                    # drafts; if we stop early at ``emit_idx``, the
                    # remaining ``len(pending) - emit_idx - 1`` drafts
                    # were never surfaced — their KV state must come
                    # back out of the cache or it'll poison prefix-cache
                    # reuse for the next request that hits this prefix.
                    unused = len(pending) - emit_idx - 1
                    if unused > 0:
                        from .cache_rollback import trim_all

                        if not trim_all(gb.prompt_cache, unused):
                            raise RuntimeError(
                                "suffix terminal cache rollback violated its preflight"
                            )
                    augmented.append(
                        gb.Response(
                            uid=uid,
                            token=tok,
                            logprobs=lp,
                            finish_reason=finish_reason,
                            current_state=current_state,
                            match_sequence=match_sequence,
                            prompt_cache=gb.extract_cache(row),
                            all_tokens=gb.tokens[row],
                        )
                    )
                    # Filter the finished sequence out of gb.
                    keep = [i for i in range(len(gb.uids)) if i != row]
                    if keep:
                        gb.filter(keep)
                    else:
                        # Cleared the only sequence; reset the batch.
                        gb.filter([])
                    # Drop the drafter — sequence is done, its history
                    # would otherwise live in _drafters until the
                    # BatchGenerator itself is replaced.
                    _reap_uid(uid)
                    _reset_state_gauges_if_idle()
                    # No more pending to emit for this uid.
                    break

                augmented.append(
                    gb.Response(
                        uid=uid,
                        token=tok,
                        logprobs=lp,
                        finish_reason=None,
                        current_state=current_state,
                        match_sequence=match_sequence,
                        prompt_cache=None,
                        all_tokens=None,
                    )
                )

        return augmented

    _orig_remove = getattr(batch_gen, "remove", None)

    def _departed(uid_list: list[int]) -> list[int]:
        """Which of ``uid_list`` the generator no longer holds.

        Only used on the ``remove`` failure path. When membership cannot
        be established, report none: a leaked drafter is recoverable (the
        BatchGenerator is rebuilt on the next model load), silently
        discarding a live request's queued emits is not.
        """
        finder = getattr(batch_gen, "_find_uids", None)
        if finder is None:
            return []
        try:
            still_present = set(finder(uid_list))
        except Exception:  # noqa: BLE001
            return []
        return [uid for uid in uid_list if uid not in still_present]

    def _suffix_remove(uids, return_prompt_caches=False):
        """Wrapped ``BatchGenerator.remove`` — the abort path's reap hook.

        Every ordinary exit runs through ``next()``, which reaps on
        ``finish_reason``. An abort does not: ``Scheduler._do_abort_request``
        calls ``remove()`` directly and the uid never produces a Response,
        so the finish sweep never sees it. Without this, each client
        cancellation leaks that uid's drafter (up to the suffix index's
        full token history) plus its ``_uid_state`` entry — whose
        ``pending`` list can be holding as many as ``_COOLDOWN_MAX``
        unread mlx arrays, i.e. live GPU buffers, on exactly the path a
        flaky or impatient client hits over and over.

        Deliberately NOT reaping in ``finally``. ``remove`` can raise
        before the uid leaves the batch — with ``return_prompt_caches`` it
        calls ``extract_cache`` first, and the index bookkeeping can fail
        part-way through a multi-uid removal. Reaping a still-live uid is
        worse than the leak this wrapper exists to fix: its ``pending``
        entries are accepted draft tokens whose KV is already committed to
        the cache, so dropping them loses output that was going to be
        emitted and leaves the rebuilt drafter history disagreeing with
        the cache. On failure we reap only what actually left.
        """
        uid_list = list(uids)
        try:
            result = _orig_remove(uid_list, return_prompt_caches=return_prompt_caches)
        except Exception:
            for uid in _departed(uid_list):
                _reap_uid(uid)
            _reset_state_gauges_if_idle()
            raise
        for uid in uid_list:
            _reap_uid(uid)
        _reset_state_gauges_if_idle()
        return result

    gb._step = _suffix_step
    gb.next = _suffix_next
    if _orig_remove is not None:
        batch_gen.remove = _suffix_remove
    else:
        # Not fatal: without ``remove`` there is no abort path to leak
        # through. Logged rather than silent so a real version skew shows
        # up as a named gap instead of as unexplained growth.
        logger.warning(
            "[SuffixDecoding] BatchGenerator has no remove(); abort-path "
            "state reaping is not installed (mlx-lm version mismatch?)."
        )
    # Telemetry attached to the BatchGenerator (where the rest of the
    # engine looks for it) and to gb for direct inspection.
    batch_gen._suffix_stats = _stats
    gb._suffix_stats = _stats
    # Expose the per-uid drafter dict for tests to assert lifecycle
    # cleanup. Production code should not mutate this directly.
    gb._suffix_drafters = _drafters
    gb._suffix_uid_state = _uid_state

    def _teardown_suffix():
        nonlocal gb, _orig_step, _orig_next, _orig_remove
        _pending_emits.clear()
        _drafters.clear()
        _uid_state.clear()
        _reset_state_gauges_if_idle()
        del gb, _orig_step, _orig_next, _orig_remove

    batch_gen._suffix_teardown = _teardown_suffix

    logger.info(
        "[SuffixDecoding] installed: max_draft=%d, max_suffix_len=%d, "
        "min_confidence=%.2f (single-request fast path; B>1 falls through)",
        max_draft,
        max_suffix_len,
        min_confidence,
    )
    return True


def _pflash_cached_prefix_tokens(
    pflash_config: Any,
    memory_aware_cache: Any,
    block_aware_cache: Any,
    tokens: list[int],
) -> int:
    """Tokens of ``tokens`` the memory-aware prefix cache would reuse, for the
    PFlash ``uncached`` threshold basis.

    Returns 0 — i.e. leaves PFlash on its ``total`` arithmetic — unless the
    basis is ``uncached``, the mode is ``auto``, the memory-aware cache (not
    the block-aware one) is in use and the prompt is long enough for the
    threshold to matter. ``probe`` itself has no side effects. When its result
    would suppress compression, admission immediately performs one real fetch
    and recomputes from the actual reuse; an intervening eviction can therefore
    touch miss statistics before the request safely falls back to compression.
    """
    if getattr(pflash_config, "threshold_basis", "total") != "uncached":
        return 0
    if getattr(pflash_config, "mode", "off") != "auto":
        return 0
    if block_aware_cache is not None or memory_aware_cache is None:
        return 0
    if len(tokens) < int(getattr(pflash_config, "threshold", 0)):
        return 0
    probe = getattr(memory_aware_cache, "probe", None)
    if not callable(probe):
        return 0
    result = probe(list(tokens))
    matched = int(getattr(result, "matched_tokens", 0) or 0)
    return max(0, min(matched, len(tokens)))


def _prompt_len(request: Request) -> int:
    """Tokenized prompt length; zero before tokenization."""
    return len(request.prompt_token_ids or ())


class Scheduler:
    """
    Scheduler for continuous batching using mlx-lm BatchGenerator.

    This scheduler manages the lifecycle of requests:
    1. Requests arrive and are added to the waiting queue
    2. Scheduler moves requests from waiting to running (via BatchGenerator)
    3. BatchGenerator processes all running requests together
    4. Finished requests are removed and outputs returned

    The key insight is that mlx-lm's BatchGenerator already implements
    continuous batching at the token level, so we use it as the backend.
    """

    # Class-level default so ``__new__``-built test stubs that bypass
    # __init__ still step cleanly; __init__ resolves the real value once
    # (an os.environ lookup per step would sit on the decode hot path).
    _step_timing_enabled = False
    # Resolved lazily by ``_resolve_prefill_attention_beta`` (unset until then).
    _prefill_attention_beta: int | None
    # Decode steps accumulated since the last recurrent-state barrier. The
    # barrier fires off THIS depth (not the global step counter) so a batch
    # size change re-evaluates the interval against the actual live chain:
    # a deep low-batch chain materializes immediately when concurrency rises
    # instead of waiting for the next global-step multiple.
    _recurrent_chain_depth = 0
    # Metal active memory right after the last barrier, or ``None`` before the
    # first one: the baseline the chain's byte growth is measured against.
    _recurrent_chain_base_bytes: int | None = None
    # Consecutive realize-failures of the per-step decode output chain (issue
    # #2834). Reset on success; when it reaches
    # ``_RECURRENT_OUTPUT_CHAIN_FAILURE_LIMIT`` the lane escalates rather than
    # silently conceding to an unbounded output graph.
    _recurrent_output_chain_failures = 0
    # The generation batch ``_recurrent_output_chain_failures`` is scoped to.
    # The failure streak belongs to ONE active recurrent lane; when the active
    # batch identity CHANGES (idle -> recurrent, dense -> recurrent, or direct
    # recurrent -> recurrent replacement) the counter must reset so a new
    # request never inherits a stale streak (codex r7, r8#1). Reset on success
    # and whenever this identity changes.
    _recurrent_output_chain_batch = None
    # Running-sequence count at the previous barrier check. An idle->active
    # edge (this was 0, now >0) arms the barrier so a sequence admitted to a
    # fresh OR long-idle scheduler materializes its prefill-inherited graph
    # on its first decode step — the #1834 step-zero barrier generalized to
    # every activation, not just construction (codex #1895 r2+r3).
    _recurrent_prev_running = 0

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: SchedulerConfig | None = None,
        tool_logits_processor_factory: Any | None = None,
        model_config: Any | None = None,
    ):
        """
        Initialize the scheduler.

        Args:
            model: The MLX model
            tokenizer: The tokenizer
            config: Scheduler configuration
            tool_logits_processor_factory: Optional callable that creates a
                logits processor for tool call structural token biasing.
                Called with no args, returns a processor or None.
            model_config: Optional ``ModelConfig`` from
                ``rapid_mlx.model_auto_config``. Used as a capability gate for
                spec-decoding installs (SuffixDecoding refuses to enable on
                hybrid linear-attention models).
        """
        self.model = model
        self.tokenizer = tokenizer
        # BatchedEngine replaces this with its shared render+token cache.
        # Direct EngineCore users still receive exact worker-side token reuse.
        self.prompt_host_cache = PromptHostCache()
        # Derived from the weights once, on the first segmented prefill.
        self._prefill_tile_rows_cached: int | None = None
        self.config = config or SchedulerConfig()
        self._tool_logits_processor_factory = tool_logits_processor_factory
        self.model_config = model_config
        self.performance = get_model_performance_ledger(
            model_name=getattr(self.config, "model_name", None)
        )
        if os.environ.get("RAPID_DUMP_SCHED_CONFIG"):
            import dataclasses as _dc

            logger.warning(
                "[SCHEDCONFIG] %s",
                {k: v for k, v in sorted(_dc.asdict(self.config).items())},
            )

        # Detect if tokenizer is a processor (MLLM) and get the actual tokenizer
        self._actual_tokenizer = self._get_actual_tokenizer(tokenizer)

        # #1049 — harmony family gate for channel-scoped user stops.
        # When True, ``stop=[...]`` sequences match only inside the
        # ``<|channel|>final<|message|>`` body of the decoded surface;
        # the analysis channel (CoT) is stop-agnostic. Non-harmony
        # models keep raw-stream stop matching unchanged. Computed
        # once at scheduler init from the tokenizer identity so per-
        # step cost is one boolean check on the hot decode loop.
        from .reasoning.harmony_stop import is_harmony_family_tokenizer

        self._is_harmony_family = is_harmony_family_tokenizer(self._actual_tokenizer)

        # Per-request streaming detokenizers for UTF-8-safe incremental decode
        self._detokenizer_pool: dict[str, Any] = {}

        # Request management - following vLLM's design
        self.waiting: deque[Request] = deque()  # Waiting queue (FCFS)
        self.running: dict[str, Request] = {}  # Running requests by ID
        self.requests: dict[str, Request] = {}  # All requests by ID
        self._step_request_id: str | None = None
        self._admitting_request_id: str | None = None
        self._consecutive_step_failures: int = 0
        self._generation_paused = False
        self._paused_add_allowance = 0
        self._paused_admission_tokens: set[str] = set()
        self.finished_req_ids: set[str] = set()  # Recently finished
        # Debug aid (#1878): resolved ONCE — an os.environ lookup per
        # step would put dict access on the decode hot path advertised
        # as zero-cost when off.
        self._step_timing_enabled = bool(os.environ.get("RAPID_STEP_TIMING"))
        # prev_running = 0 means the first activation is an idle->active edge,
        # so the first decode step arms the barrier (materializes any
        # prefill-inherited recurrent graph) — see the class-level comment.
        self._recurrent_chain_depth = 0
        self._recurrent_chain_base_bytes = None
        self._recurrent_prev_running = 0

        # Mapping between our request IDs and BatchGenerator UIDs
        self.request_id_to_uid: dict[str, int] = {}
        self.uid_to_request_id: dict[int, str] = {}
        # Per-uid recurrent-state checkpoints recorded at prefill chunk
        # boundaries (hybrid models); attached to the cache before it is
        # stored so a later divergent prompt can resume from a checkpoint.
        self._hybrid_checkpoints: dict[int, list[Any]] = {}
        # Uids admitted to mlx-lm but not yet promoted out of prompt
        # processing. The opt-in admission policy uses this public-response-
        # driven mirror to avoid filling mlx-lm's private FIFO ahead of its
        # actual prefill slots. Default FCFS never reads this set.
        self._admission_prefill_uids: set[int] = set()
        # None until the first BatchGenerator response establishes whether the
        # public prompt-promotion stream is available. Older mlx-lm versions
        # return a flat generation list; the opt-in policy then fails safe to
        # historical FCFS because it cannot observe prompt-slot release.
        self._shortest_tail_runtime_supported: bool | None = None

        # #558 PR-3: authoritative per-uid logits-processor state. mlx-lm's
        # ``GenerationBatch`` keys ``logits_processors`` positionally by uid
        # index, and that list can DESYNC from ``uids`` when a no-processor
        # request finishes while another is mid-flight (a stale entry survives
        # the filter). A positional desync would apply a grammar mask to the
        # wrong request — or, on a length mismatch, permanently drop a
        # bystander's penalty processors when we rebuild.
        #
        # We keep the COMPLETE per-request processor list (grammar + penalties,
        # in insert order) keyed by uid here for EVERY live uid that carries any
        # processor — not just grammar ones — so
        # ``_realign_grammar_logits_processors`` can reconstruct each slot
        # entirely from uid-keyed state on a desync. This preserves a
        # penalty-only request's repetition/frequency/presence processors (they
        # would otherwise be zeroed when the positional list is length-mismatched
        # and cannot be trusted), and never applies one request's grammar to
        # another (codex #558-PR3).
        self.uid_to_request_processors: dict[int, list] = {}
        # Which of the tracked uids actually carry a grammar processor. The
        # realign guard only needs to fire while a grammar is in flight; a
        # penalty-only uid is recorded above for correct desync repair but does
        # NOT by itself arm the guard.
        self._uids_with_grammar: set[int] = set()
        # Which tracked uids carry a generation-time reasoning-budget processor
        # (force-close </think>). Like a grammar, a budget processor is a
        # per-request logits processor whose slot MUST stay aligned to its uid
        # across ticks: mlx-lm's positional ``logits_processors`` list can desync
        # when a NO-processor request finishes while this one is mid-flight,
        # silently dropping the budget so the </think> is never forced (observed
        # on a live model: a plain greedy request preceding a budget request left
        # the budget inert). So a live budget uid ALSO arms the realign guard,
        # which rebuilds every slot from ``uid_to_request_processors`` (the source
        # of truth that already holds the budget processor). Penalty-only uids
        # still do NOT arm it — only grammar and budget carry a hard per-token
        # guarantee that a desync would violate.
        #
        # Maps uid -> budget processor (not a bare set) so the realign guard can
        # see each processor's ``_ended`` latch: a budget processor arms the guard
        # ONLY while it can still act (before it has forced ``</think>``). Once it
        # is ``_ended`` (thinking closed, now emitting the answer) it is inert —
        # keeping the guard armed for it would add an O(batch) slot rebuild to
        # EVERY answer token for nothing (codex R10 #4). A finished uid's leaked
        # processor is still handled: ``_forget_uid_grammar`` tombstones it, and
        # the tombstone re-arms the guard for the scrub tick.
        self._uids_with_reasoning_budget: dict[int, Any] = {}
        # Stateless, but still a hard per-request invariant: positional slot
        # desync must never leak a suppression mask to another request/model.
        self._uids_with_suppressed_tokens: dict[int, Any] = {}
        # Identity set of every STATEFUL per-request processor currently in
        # flight (by ``id()``) — a grammar OR a reasoning-budget force-close.
        # Lets a slot be scrubbed of ANY such processor before its uid's
        # authoritative list is applied — recognizing even one whose owning uid
        # already finished but that still lingers in a leaked slot. An id is
        # dropped only once its owning uid is removed AND the processor is absent
        # from every live batch slot (tombstoned until then; see
        # ``_forget_uid_grammar`` + the sweep in the realign guard).
        self._known_stateful_processors: set[int] = set()
        # Keeps each tracked processor OBJECT alive while its ``id()`` is in the
        # set above, so Python can't reuse that id for a different object while
        # the processor may still sit in a batch slot (id-reuse-after-GC guard).
        self._stateful_processor_objs: dict[int, Any] = {}
        # Stateful processors (grammar/budget) whose owning uid has left the
        # tracking maps but that may still linger in a leaked batch slot. Kept in
        # ``_known_stateful_processors`` (so they're still scrubbed) until the
        # realign guard confirms they're absent from every live slot, then
        # forgotten. Closes the cleanup-ordering gap where the LAST such processor
        # finishing would disarm the guard before its leaked slot was cleaned.
        self._stateful_tombstones: set[int] = set()

        # BatchGenerator - the actual batching engine
        self.batch_generator: BatchGenerator | None = None
        self._current_sampler_params: tuple | None = None
        # Successfully installed speculative runtime for the current
        # BatchGenerator. The configured selector alone is not proof that the
        # model/runtime hooks passed their install gates. Model-profile clients
        # read this live value so they never advertise an acceleration path that
        # silently fell back to ordinary decoding.
        self.spec_decode_runtime_method: str | None = None
        # False until the current BatchGenerator has run the configured
        # install gate. This distinguishes a lazy generator that has not been
        # created yet from a definitive gate miss on an incompatible runtime.
        self.spec_decode_runtime_attempted = False

        # Sampler cache: interns ``make_sampler`` results keyed on
        # ``(temp, top_p, min_p, top_k)``. Homogeneous concurrent
        # batches end up sharing one callable, which lets
        # ``_install_dense_sampler_fastpath`` detect them by identity and
        # swap to mlx-lm's batched fast path.
        #
        # Bounded LRU (``OrderedDict``) because the cache key is
        # request-controlled: an adversarial client could otherwise
        # stream many unique float values for ``(temp, top_p, min_p,
        # top_k)`` and grow the cache without bound. Production traffic
        # almost always converges to one or two distinct keys, so a
        # small cap is more than enough; evicting an entry just costs
        # one ``make_sampler`` call the next time that key reappears.
        self._sampler_cache: OrderedDict[tuple, Any] = OrderedDict()
        self._sampler_cache_max = 32

        # #1197: resolve the shared KV-quant group size + per-cache enable flags.
        self._init_kv_quantization(model)

        # D-METAL-CAP / D-METAL-PFX: cached hard cap in bytes for fast
        # admission checks. Computed lazily on first use so unit tests
        # that build a Scheduler against a fake model with no Metal
        # device pay zero cost. ``0`` means "no cap" (see
        # ``gpu_memory_utilization`` doc on SchedulerConfig).
        self._metal_cap_bytes: int = 0
        # The device working-set budget the cap was derived from — kept so
        # the #2858 preflight error can report "X% of Y GB" faithfully.
        self._metal_cap_base_bytes: int = 0
        self._metal_cap_bytes_resolved: bool = False
        # Generation of the process-wide utilization ratchet this cap was
        # resolved against; a mismatch re-resolves (see
        # ``memory_budget.process_utilization_floor``).
        self._metal_cap_floor_generation: int = -1
        # The utilization the cap actually enforces after the ratchet —
        # what error messages must report, which can exceed the config's.
        self._metal_cap_effective_utilization: float = 0.0
        # (Initialised before the prefix cache: its agent-session floor is
        # derived from this cap — see ``_prefix_cache_session_floor_bytes``.)

        if getattr(self.model, "supports_prefix_cache", True) is False:
            logger.info("Prefix cache disabled by the model's cache capability")
            self.config = replace(self.config, enable_prefix_cache=False)

        # Prefix cache for KV state reuse
        self.prefix_cache: PrefixCacheManager | None = None
        self.memory_aware_cache: MemoryAwarePrefixCache | None = None
        self.paged_cache_manager: PagedCacheManager | None = None
        self.block_aware_cache: BlockAwarePrefixCache | None = None

        # Fail closed on the contradictory pair BEFORE the enablement
        # branch: an explicit --use-paged-cache with the prefix cache
        # disabled would otherwise be silently ignored (the paged store IS
        # a prefix-cache backend, so nothing would be constructed) — the
        # same silent-option failure the capability gate below exists to
        # prevent (#2955).
        if self.config.use_paged_cache and not self.config.enable_prefix_cache:
            raise PagedCacheUnsupportedLayoutError(
                "--use-paged-cache requires the prefix cache: the paged "
                "block store is a prefix-cache backend, and prefix caching "
                "is disabled in this configuration, so the explicit paged "
                "request cannot take effect. Remove --use-paged-cache, or "
                "drop --disable-prefix-cache so the prefix cache is enabled."
            )

        if self.config.enable_prefix_cache:
            if self.config.use_paged_cache:
                # Fail closed BEFORE serving: the paged block serializer only
                # supports plain full-attention KVCache layouts. An explicit
                # --use-paged-cache on a rotating/hybrid/recurrent/quantized
                # layout must abort startup with an actionable typed error
                # instead of coming up healthy with zero reuse (#2955). This
                # is a structural probe of the loaded model's prompt-cache
                # factory — no model/architecture names involved.
                # Any EXPLICIT KV-cache transform request (ordinary live
                # quantization or TurboQuant) is rejected outright — the
                # paged store implements neither, so the pair fails closed
                # even when the transform's own probes would fall back and
                # disable it at runtime. Honoring the flags with silently
                # untransformed plain blocks is the same silent-option
                # failure this gate exists to prevent.
                validate_paged_cache_capability(
                    model,
                    kv_cache_transform_requested=bool(
                        self.config.kv_cache_quantization
                        or getattr(self.config, "kv_cache_turboquant", None)
                    ),
                )
                # Use paged cache for memory efficiency
                self.paged_cache_manager = PagedCacheManager(
                    block_size=self.config.paged_cache_block_size,
                    max_blocks=self.config.max_cache_blocks,
                )
                self.block_aware_cache = BlockAwarePrefixCache(
                    model=model,
                    paged_cache_manager=self.paged_cache_manager,
                )
                logger.info(
                    f"Paged cache enabled: block_size={self.config.paged_cache_block_size}, "
                    f"max_blocks={self.config.max_cache_blocks}"
                )
            elif self.config.use_memory_aware_cache:
                # Use memory-aware cache (recommended for large models)
                session_floor = self._prefix_cache_session_floor_bytes()
                if getattr(self.config, "cache_memory_percent_explicit", False):
                    if session_floor > 0:
                        logger.warning(
                            "Prefix-cache budget: keeping the explicit "
                            "--cache-memory-percent %.2f; it can be below "
                            "the agent-session floor of %.1f MB, which may "
                            "make long agent sessions re-prefill every turn.",
                            self.config.cache_memory_percent,
                            session_floor / (1024 * 1024),
                        )
                    session_floor = 0
                cache_config = MemoryCacheConfig(
                    max_memory_mb=self.config.cache_memory_mb,
                    max_memory_percent=self.config.cache_memory_percent,
                    # #1197: the retained prefix cache keeps its original enable
                    # flag and configured group size — ``_quantize_cache`` coerces
                    # the group size PER LAYER against the real stored dims at
                    # quantize time (and keeps a layer bf16 when none fits), so no
                    # config-level head_dim probe can wrongly disable or mis-size
                    # it (that probe misreads MLA models like DeepSeek-V3).
                    kv_quantize=self.config.kv_cache_quantization,
                    kv_bits=self.config.kv_cache_quantization_bits,
                    kv_group_size=self.config.kv_cache_quantization_group_size,
                    kv_min_quantize_tokens=self.config.kv_cache_min_quantize_tokens,
                    kv_turboquant=self.config.kv_cache_turboquant,
                    kv_turboquant_bits=self.config.kv_cache_turboquant_bits,
                    kv_turboquant_group_size=self.config.kv_cache_turboquant_group_size,
                    kv_turboquant_mode=self.config.kv_cache_turboquant_mode,
                    # #1103: bounded trim-free hybrid reuse (0 = #1075 policy).
                    hybrid_reuse_max_entries=self.config.hybrid_cache_entries,
                    min_memory_bytes=session_floor,
                    disk_gb=self.config.prefix_cache_disk_gb,
                )
                # R15-P1 (task #303): radix-tree prefix-cache index.
                # Constructed when ``prefix_cache_index == "radix"`` and
                # threaded into the memory-aware cache so store/fetch
                # stay coherent. ``"hash"`` skips construction entirely.
                radix_idx = None
                if self.config.prefix_cache_index == "radix":
                    try:
                        from .runtime.radix_index import RadixPrefixIndex

                        radix_idx = RadixPrefixIndex()
                    except Exception as exc:  # pragma: no cover — defensive
                        logger.warning(
                            f"[radix] failed to construct RadixPrefixIndex: {exc}; "
                            "falling back to hash index"
                        )
                        radix_idx = None
                snapshot_dir = self.config.prefix_cache_snapshot_dir
                self.memory_aware_cache = MemoryAwarePrefixCache(
                    model=model,
                    config=cache_config,
                    radix_index=radix_idx,
                    # Legacy .tier directories could mix numerical laws.
                    disk_dir=snapshot_dir + TIER_SUFFIX if snapshot_dir else None,
                )
                logger.info(
                    f"Memory-aware cache enabled: "
                    f"limit={self.memory_aware_cache.memory_limit_mb:.1f}MB "
                    f"(agent-session floor {session_floor / (1024 * 1024):.1f}MB), "
                    f"index={'radix' if radix_idx is not None else 'hash'}"
                )
            else:
                # Use legacy entry-count based prefix cache
                self.prefix_cache = PrefixCacheManager(
                    model=model,
                    max_entries=self.config.prefix_cache_size,
                )
                logger.info(
                    f"Prefix cache enabled with max_entries={self.config.prefix_cache_size}"
                )

        # Cache construction above is shared by serve, bench and direct engines.
        basis_fallback = threshold_basis_fallback_reason(
            self.config.pflash_config,
            prefix_cache_enabled=self.config.enable_prefix_cache,
            paged_cache_enabled=self.block_aware_cache is not None,
            memory_aware_cache_available=self.memory_aware_cache is not None,
        )
        if basis_fallback is not None:
            logger.warning(
                "--pflash-threshold-basis uncached behaves as total: %s.",
                basis_fallback,
            )

        # Thread-safe set for deferred aborts (main thread → executor thread)
        # CPython GIL guarantees set.add() and `x in set` are atomic.
        self._pending_abort_ids: set[str] = set()
        # #1759: targeted second edge from engine cleanup to the executor.
        # ``remove_finished_request`` adds an id only when its running slot is
        # still live; normal completions remove ``running`` first.  This avoids
        # an O(batch) reconciliation scan on every decode tick.
        self._orphaned_running_candidates: dict[str, Request] = {}
        # M-01 codex r2 BLOCKING #1: lifetime de-dup set for the
        # cancellation counter. ``_pending_abort_ids`` is the wrong
        # ledger to dedupe against — it's a DEFERRED-ABORT QUEUE that
        # gets drained on every step via ``_process_pending_aborts``.
        # Once drained, a later ``abort_request(rid)`` for a request
        # that's still resident (e.g. a sequence of cancel attempts
        # while the request lives in ``running``, or request_id reuse
        # across distinct lifetimes) would see ``already_pending=False``
        # again and double-count. ``_cancelled_request_ids`` is a
        # lifetime ledger — every id that has ever advanced the
        # counter stays in it for the process lifetime. Memory is
        # bounded by the cancel traffic (one ~36-byte uuid per cancel),
        # which is the same scale as ``finished_req_ids`` and not a
        # concern. The set is wiped only on ``reset()`` (matches the
        # _pending_abort_ids treatment there).
        self._cancelled_request_ids: set[str] = set()
        # M-01: once-per-request guard for the disconnect-cause
        # sub-counter. ``_force_abort_request`` calls
        # ``record_disconnect_abort`` from BOTH the disconnect branch
        # AND the GeneratorExit branch AND the finally belt-and-
        # suspenders; without this de-dup the sub-counter would over-
        # count by up to 3x per disconnect. Lifetime ledger like
        # ``_cancelled_request_ids`` above — never drained between
        # cancels.
        self._disconnect_abort_ids: set[str] = set()
        # M-01 codex r1 BLOCKING #2/#3: serialize the cancellation-
        # counter mutations against the dedupe-set membership checks.
        # ``set.add`` and ``x in set`` are individually GIL-atomic,
        # but the check-add-increment sequence is NOT — two threads
        # calling ``abort_request(rid)`` concurrently can both observe
        # ``already_counted=False`` and double-count the same request.
        # The disconnect_guard fires from up to three branches per
        # disconnect (potentially on different async tasks) and the
        # explicit cancel route can race with engine_core's own
        # cleanup-abort enqueue — both real concurrency surfaces. The
        # lock cost is negligible (microseconds per abort), well below
        # the existing per-step Metal latency.
        self._cancel_counter_lock = threading.Lock()

        # Statistics
        self.num_requests_processed = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        # Opt-in admission-policy observability. Counters stay zero on FCFS.
        self.num_admission_deferrals = 0
        self.num_admission_forced_grants = 0
        # Last observed text-path throughput. The upstream BatchGenerator has
        # no stats object, so derive rates from request timing in our wrapper.
        self._last_prompt_tps = 0.0
        self._last_generation_tps = 0.0
        # Agent-only safety stop for exact token loops.  This remains separate
        # from normal completed-request accounting so operators can distinguish
        # healthy EOS stops from model degeneration.
        self.num_repetition_loop_stops = 0
        self.num_repetition_loop_breaks = 0
        # PFlash observability (M-02 reframe). When PFlash compresses a
        # prompt the request bypasses the prefix-cache fetch + store
        # paths entirely (positional-fiction safety; see comment block
        # near ``compress_request_tokens``). That bypass is correct but
        # silences ``rapid_mlx_prefix_cache_*`` on PFlash-always tiers
        # (e.g. verified-tier aliases), making /metrics look frozen at
        # ``hits=0/misses=1``. These two counters let operators see
        # PFlash is doing meaningful work even when the cache series
        # stays flat. Observability only — bypass semantics unchanged.
        self.pflash_bypass_count = 0
        self.pflash_compressed_tokens_dropped = 0
        # Cancellation observability (M-01). ``num_requests_processed``
        # deliberately excludes aborted requests, so operators staring at
        # ``rapid_mlx_requests_processed_total = 0`` after fifty bailed-
        # out clients can't tell whether the route is broken, the model
        # is idle, or every caller is disconnecting before EOS. The total
        # counter increments inside ``abort_request`` the moment a
        # newly-known request_id transitions into the pending-abort set
        # (idempotent re-enqueues do NOT double-count), so it reflects
        # accepted public-API aborts irrespective of cause. The disconnect
        # sub-counter is bumped separately by ``_force_abort_request`` in
        # the disconnect-guard path via ``record_disconnect_abort`` so
        # the (total - disconnect) gap surfaces explicit-cancel-route +
        # timeout traffic. Both observability only — abort semantics are
        # untouched.
        self.num_requests_cancelled = 0
        self.num_requests_cancelled_via_disconnect = 0
        # D-METAL-CAP observability. Increments once per request that
        # ``add_request`` rejected because Metal active memory already
        # exceeded the soft cap. Surfaced as
        # ``rapid_mlx_metal_cap_violations_total`` so operators can see
        # ``--gpu-memory-utilization`` is doing meaningful work
        # (pre-fix, the cap was silently violated and there was no
        # series to alert on).
        self.num_metal_cap_violations = 0
        # D-METAL-PFX observability. Increments once per prefix-cache
        # entry that was evicted by the Metal-pressure trigger (separate
        # series from the LRU-capacity evictions reported by the cache
        # itself). Surfaced as
        # ``rapid_mlx_prefix_cache_pressure_evictions_total``.
        self.num_prefix_cache_pressure_evictions = 0
        # D-METAL-CAP: once-per-process WARNING gate. The log noise of
        # a sustained over-cap admit storm would otherwise drown the
        # rest of the engine output; we want exactly one operator-
        # visible WARNING when the cap first trips, and then rely on
        # the Prometheus counter for ongoing visibility.
        self._metal_cap_warning_logged = False

        # Memory management: periodic mx.clear_cache() to free Metal command buffers
        # Lower interval = less VRAM spike during generation but slight throughput cost
        self._step_count = 0
        self._clear_cache_interval = 32
        self._memory_log_interval = 256
        self._last_adaptive_prefill_size = self.config.prefill_step_size
        self._adaptive_prefill_protected_chunks = 0
        self._adaptive_prefill_reduced_chunks = 0
        # (seconds per row-token, prompt length) of the last timed chunk, and
        # the prompt length of the chunk being dispatched.
        self._prefill_hold_sample: tuple[float, int] | None = None
        self._prefill_hold_context = 0
        self._prefill_hold_chunk_size: int | None = None
        self._prefill_hold_armed = False
        self._shared_prefix_waits = 0
        # Recent prefill cost samples (seconds per row-token) feeding the
        # decode-stall bound; kept for the scheduler's lifetime so a
        # contended prefill rarely starts without one.
        self._prefill_cost_samples: deque[float] = deque(maxlen=_PREFILL_COST_SAMPLES)
        self._decode_stall_chunk_size: int | None = None
        self._decode_stall_bounded_chunks = 0
        self._fair_share = FairShare()
        from .memory_budget import model_weights_bytes

        self._model_weights_bytes = model_weights_bytes(self.model)
        self._steady_resident_bytes: int | None = self._model_weights_bytes
        self._memory_context_cache: (
            tuple[tuple[int | None, float, int | None], int | None] | None
        ) = None
        # D-METAL-CAP: cached per-token KV-cache size for the
        # projection-based admission gate. Auto-derived from the
        # model config on first use (operator override via
        # ``SchedulerConfig.metal_cap_kv_bytes_per_token`` wins). See
        # ``_resolve_kv_bytes_per_token`` for the formula. ``0``
        # means "auto-derive failed / no model config" which
        # disables the projection branch (back-compat for unit
        # tests built against MagicMock models).
        self._kv_bytes_per_token: int = 0
        self._kv_bytes_per_token_resolved: bool = False
        # D-METAL-CAP: cached per-sequence FIXED KV baseline (bytes) for
        # architecture-aware hybrids — the conservative recurrent-state term of a
        # hybrid's linear-attention (GatedDeltaNet) layers. Allocated once per
        # sequence, not per token (an SSM state does not grow with the token
        # budget), so ``_estimate_request_kv_bytes`` charges it as a flat add-on
        # rather than multiplying by the token count. ``0`` for dense models and
        # for the byte-identical uniform fallback (see
        # ``_resolve_kv_bytes_per_token`` and ``kv_estimation``).
        self._kv_fixed_baseline_bytes: int = 0
        # D-METAL-CAP: cached SLIDING-window term for hybrids with rotating-cache
        # layers (GPT-OSS, Gemma-4 local). ``_kv_sliding_slot_bytes`` is the
        # per-SLOT bytes summed across the window-bounded sliding layers and
        # ``_kv_sliding_window`` is their shared rotating window. Unlike the fixed
        # baseline, this term is REQUEST-DEPENDENT: a sliding buffer grows with
        # the token budget up to the window, so ``_estimate_request_kv_bytes``
        # multiplies ``_kv_sliding_slot_bytes`` by
        # ``kv_estimation.rotating_cache_slots(window, T)`` per request — the
        # over-count-safe upper bound of the real ``RotatingKVCache`` allocation
        # that grows with ``T`` and caps at the full window (codex round 11
        # BLOCKING #1: a flat whole-window baseline over-counts short requests).
        # Both ``0`` for dense models and the uniform fallback.
        self._kv_sliding_slot_bytes: int = 0
        self._kv_sliding_window: int = 0

        # Prompt-boundary cache snapshot callback for the new mlx-lm 0.31+ API.
        # Built lazily once memory_aware_cache exists and reused per step.
        # Without this hook, hybrid models can't satisfy repeated identical
        # prompts via supersequence fallback (issue #163).
        self._prompt_cache_save_cb = (
            self._make_prompt_cache_save_callback()
            if self.memory_aware_cache is not None
            else None
        )

    def _get_actual_tokenizer(self, tokenizer: Any) -> Any:
        """
        Get the actual tokenizer from a processor or tokenizer.

        MLLM models use processors (e.g., Qwen3VLProcessor) which wrap
        the tokenizer. This method extracts the actual tokenizer.
        """
        # If it has encode method, it's already a tokenizer
        if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
            return tokenizer
        # If it's a processor, get the wrapped tokenizer
        if hasattr(tokenizer, "tokenizer"):
            return tokenizer.tokenizer
        # Fallback to the original
        return tokenizer

    def _decode_tokens(self, token_ids: list[int]) -> str:
        """
        Decode token IDs to text, handling both tokenizers and processors.
        """
        return self._actual_tokenizer.decode(token_ids)

    def _get_detokenizer(self, request_id: str) -> Any:
        """Get or create a streaming detokenizer for a request."""
        if request_id not in self._detokenizer_pool:
            if hasattr(self.tokenizer, "detokenizer"):
                detok = self.tokenizer.detokenizer
            else:
                detok = NaiveStreamingDetokenizer(self._actual_tokenizer)
            detok.reset()
            self._detokenizer_pool[request_id] = detok
        return self._detokenizer_pool[request_id]

    def _cleanup_detokenizer(self, request_id: str) -> None:
        """Remove the streaming detokenizer for a finished request."""
        self._detokenizer_pool.pop(request_id, None)

    def _get_stop_tokens(self) -> set[int]:
        """Get stop token IDs from tokenizer or processor.

        Resolution order (all sources unioned — set semantics make
        overlap harmless):

        1. ``TokenizerWrapper._eos_token_ids`` — the curated set
           mlx-lm's own ``BatchGenerator`` uses to halt generation.
           Grown at load time by
           ``augment_eos_token_ids_from_generation_config`` to
           include the chat-template terminator (Gemma 3
           ``<end_of_turn>``, Qwen3 ``<|endoftext|>``, Llama 3
           ``<|eot_id|>``, etc.).
        2. ``tok.eos_token_id`` — the underlying HF tokenizer's
           primary id. Required for non-wrapped tokenizers (custom
           fallback paths, mlx-vlm processor objects).
        3. ``tok.eos_token_ids`` — some processors expose the plural
           form natively.
        4. ``tok._rapid_extra_eos_token_ids`` — the union stashed by
           ``augment_eos_token_ids_from_generation_config`` on raw
           HF tokenizers whose ``eos_token_ids`` is a property that
           rejects non-string assignment. This is the surface that
           rescues mlx-vlm processors (Gemma 3 VL etc.).
        """
        from .utils.tokenizer import RAPID_EXTRA_EOS_ATTR

        stop_tokens: set[int] = set()
        # Check both the processor/tokenizer and the actual tokenizer
        for tok in [self.tokenizer, self._actual_tokenizer]:
            if tok is None:
                continue
            # Source 1: mlx-lm TokenizerWrapper's curated set.
            wrapper_ids = getattr(tok, "_eos_token_ids", None)
            if wrapper_ids:
                stop_tokens.update(wrapper_ids)
            # Source 2: legacy singular path.
            if hasattr(tok, "eos_token_id") and tok.eos_token_id is not None:
                if isinstance(tok.eos_token_id, list):
                    stop_tokens.update(tok.eos_token_id)
                else:
                    stop_tokens.add(tok.eos_token_id)
            # Source 3: processor-style plural path.
            if hasattr(tok, "eos_token_ids") and tok.eos_token_ids is not None:
                if isinstance(tok.eos_token_ids, (list, set, tuple)):
                    stop_tokens.update(tok.eos_token_ids)
                else:
                    stop_tokens.add(tok.eos_token_ids)
            # Source 4: Rapid-MLX extras stash (see RAPID_EXTRA_EOS_ATTR).
            extras = getattr(tok, RAPID_EXTRA_EOS_ATTR, None)
            if extras:
                stop_tokens.update(extras)
        return stop_tokens

    def _get_request_sampler(self, sampling_params: SamplingParams) -> Any:
        """Return a cached sampler for these sampling params.

        Interning samplers by ``(temp, top_p, min_p, top_k)`` is what
        lets ``_install_dense_sampler_fastpath`` detect homogeneous
        batches via identity comparison on ``GenerationBatch.samplers``.
        Without this, every request would carry its own
        ``make_sampler`` closure even when the params are identical,
        forcing the slow per-row loop in mlx-lm.

        WARNING: the cache key intentionally covers only the four
        knobs threaded through to ``make_sampler``. If we ever start
        forwarding xtc_probability / xtc_threshold / xtc_special_tokens
        per request, the key MUST grow accordingly — otherwise
        homogeneous-looking batches would silently share an incorrect
        sampler.
        """
        # H-11: per-request seed requests bypass the shared sampler cache
        # because the seeded sampler carries mutable per-call PRNG state.
        # Two requests with the same ``seed`` MUST still each get their
        # own closure — otherwise the second request would resume from
        # wherever the first left off (so its first token would be the
        # first request's second token). The mlx-lm fast-path interning
        # (identity-equality on ``GenerationBatch.samplers``) is also
        # incorrect for seeded requests because the dense-batch fast
        # path replaces the per-row dispatch with a single shared
        # sampler call — which would lose the seed isolation. Seeded
        # requests therefore route through ``_mtp_step``'s explicit
        # per-row loop and skip the dense sampler fast path naturally
        # (the identity-equality check fails when each row has its own
        # closure).
        #
        # ``getattr`` defaults to ``None`` so legacy callers (community
        # bench harness, embedded test stubs) that construct
        # ``SamplingParams`` look-alikes via attribute set without the
        # H-11 ``seed`` field still route through the unchanged cache
        # path — no behaviour change for the pre-H-11 surface.
        _seed = getattr(sampling_params, "seed", None)
        if _seed is not None:
            # Log once per process so operators can confirm the H-11
            # plumbing is engaged on a deployment without spamming the
            # request log on every seeded request. Mirrors the
            # ``_fused_top_p_logged`` belt below.
            #
            # Codex r1 NIT: do NOT include the raw seed value here. Seeds
            # are caller-controlled and routinely come from eval / audit
            # harnesses where leakage to an operator log would let a
            # reviewer replay the exact graded outputs. Operators just
            # need to know the per-request RNG path is engaged; the
            # request itself can still be correlated by the request id
            # on the surrounding scheduler log line.
            if not getattr(self, "_seeded_sampler_logged", False):
                logger.info(
                    "[seeded_sampler] H-11 engaged — per-request "
                    "seeds are honoured (sample shape: temp=%.3f "
                    "top_p=%.3f)",
                    sampling_params.temperature,
                    sampling_params.top_p,
                )
                self._seeded_sampler_logged = True
            return make_seeded_sampler(
                seed=_seed,
                temperature=sampling_params.temperature,
                top_p=sampling_params.top_p,
                min_p=sampling_params.min_p,
                top_k=sampling_params.top_k,
            )
        # Codex round-2 BLOCKER #3 fix: read the env-var BEFORE the cache
        # lookup so that flipping ``RAPID_MLX_DISABLE_FUSED_SAMPLER`` in a
        # long-lived process can disable the fast path on the next request
        # without us serving a stale cached fused sampler. The disabled
        # state is folded into the cache key so the two branches don't
        # collide either.
        # Codex round-5 NIT: accept a small set of truthy values so operators
        # who set ``RAPID_MLX_DISABLE_FUSED_SAMPLER=true`` (the more natural
        # form for a boolean knob) actually get the fast path disabled,
        # instead of silently leaving it on.
        _fused_disabled = env_truthy("RAPID_MLX_DISABLE_FUSED_SAMPLER")
        key = (
            sampling_params.temperature,
            sampling_params.top_p,
            sampling_params.min_p,
            sampling_params.top_k,
            _fused_disabled,
        )
        cached = self._sampler_cache.get(key)
        if cached is not None:
            # LRU bookkeeping — keep the hot key warm.
            self._sampler_cache.move_to_end(key)
            return cached
        # Fast path for the dominant chat config (temp + top_p, with or
        # without top_k). See ``rapid_mlx/_sampler_fast_path.py`` for the
        # math-equivalence argument and the perf data behind it (Qwen 3.6
        # 35B 4-bit B=1: 65 -> 92 tok/s). Falls through to mlx-lm's chain
        # whenever the request enables min_p, xtc, sets temperature == 0
        # (mlx-lm already short-circuits to argmax), is top-k-only with no
        # nucleus cut (mlx-lm uses a cheaper partition primitive there),
        # or whenever the operator sets
        # ``RAPID_MLX_DISABLE_FUSED_SAMPLER=1`` as an escape hatch.
        if not _fused_disabled and is_fused_top_p_eligible(
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            min_p=sampling_params.min_p,
            top_k=sampling_params.top_k,
        ):
            sampler = make_fused_top_p_temp_sampler(
                temperature=sampling_params.temperature,
                top_p=sampling_params.top_p,
                top_k=sampling_params.top_k,
            )
            if not getattr(self, "_fused_top_p_logged", False):
                logger.info(
                    "[fused_top_p_sampler] engaged for temp=%.3f top_p=%.3f top_k=%d",
                    sampling_params.temperature,
                    sampling_params.top_p,
                    sampling_params.top_k,
                )
                self._fused_top_p_logged = True
        else:
            sampler = make_sampler(
                temp=sampling_params.temperature,
                top_p=sampling_params.top_p,
                min_p=sampling_params.min_p,
                top_k=sampling_params.top_k,
            )
        self._sampler_cache[key] = sampler
        # Evict the least-recently-used entry once we exceed the cap.
        # Identity-sharing only matters for live in-flight batches; a
        # freshly evicted sampler that reappears just costs one
        # ``make_sampler`` call.
        if len(self._sampler_cache) > self._sampler_cache_max:
            self._sampler_cache.popitem(last=False)
        return sampler

    #: Sentinel for a model whose cache layout could not be probed at all.
    _KV_CACHE_UNPROBEABLE = "unprobeable"

    @dataclass(frozen=True)
    class _QuantizedLiveCacheLayout:
        quantizable_layers: int
        rotating_layers: int
        total_layers: int
        shared_borrower_layers: int = 0
        recurrent_layers: int = 0

    @staticmethod
    def _quantized_attention_incompatibility(model) -> str | None:
        """Return a structural attention feature unsupported by fused QSDPA."""
        layer_owners = [
            model,
            getattr(model, "model", None),
            getattr(model, "language_model", None),
            getattr(getattr(model, "language_model", None), "model", None),
        ]
        for owner in layer_owners:
            layers = getattr(owner, "layers", None)
            if not isinstance(layers, (list, tuple)):
                continue
            for layer in layers:
                attention = getattr(layer, "self_attn", None)
                if attention is None:
                    attention = getattr(layer, "attention", None)
                if attention is None:
                    continue
                if (
                    getattr(attention, "sinks", None) is not None
                    or getattr(attention, "attn_sink", None) is not None
                    or getattr(attention, "softmax_offset", None) is not None
                ):
                    return (
                        "attention sinks require a fused quantized-attention "
                        "kernel that is unavailable in this MLX runtime"
                    )
        return None

    @classmethod
    def _quantized_live_cache_probe(
        cls, model
    ) -> tuple[str | None, "Scheduler._QuantizedLiveCacheLayout | None"]:
        """Probe incompatibility and layout from one cache construction (#78).

        Asks the model what caches it actually builds — no family names,
        no config heuristics. Returns ``None`` for an all-plain layout or a
        verified mixture of plain ``KVCache``, bounded ``RotatingKVCache``,
        and recurrent ``ArraysCache`` state; non-KV components stay unchanged.
        Returns the offending type name for other layouts, or
        :data:`_KV_CACHE_UNPROBEABLE` when no cache list could be built.
        Backstops the config-level safelist for models whose HF config
        was not readable at CLI time (fresh download).
        """
        try:
            from mlx_lm.models.cache import make_prompt_cache

            caches = make_prompt_cache(model)
        except Exception:
            return cls._KV_CACHE_UNPROBEABLE, None
        if not caches:
            return cls._KV_CACHE_UNPROBEABLE, None
        attention_reason = cls._quantized_attention_incompatibility(model)
        if attention_reason is not None:
            return attention_reason, None
        from .quantized_batch_cache import (
            supported_kv_cache_types,
            supported_recurrent_cache_types,
        )

        plain_kv_types, rotating_types = supported_kv_cache_types()
        recurrent_types = supported_recurrent_cache_types()
        quantizable = sum(type(c) in plain_kv_types for c in caches)
        rotating = sum(type(c) in rotating_types for c in caches)
        recurrent = sum(type(c) in recurrent_types for c in caches)
        unsupported = [
            type(c).__name__
            for c in caches
            if type(c) not in plain_kv_types
            and type(c) not in rotating_types
            and type(c) not in recurrent_types
        ]
        if unsupported:
            return unsupported[0], None
        if quantizable == 0:
            reason = (
                "RotatingKVCache"
                if rotating
                else "ArraysCache"
                if recurrent
                else cls._KV_CACHE_UNPROBEABLE
            )
            return reason, None
        if cls._has_unsupported_cross_layer_kv_sharing(model):
            return "cross-layer shared KV", None
        return None, cls._QuantizedLiveCacheLayout(
            quantizable_layers=quantizable,
            rotating_layers=rotating,
            recurrent_layers=recurrent,
            total_layers=len(caches),
            shared_borrower_layers=cls._cross_layer_kv_sharing_count(model),
        )

    @classmethod
    def _quantized_live_cache_incompatibility(cls, model) -> str | None:
        """Return only the compatibility result for focused callers/tests."""
        reason, _ = cls._quantized_live_cache_probe(model)
        return reason

    @staticmethod
    def _cross_layer_kv_sharing_count(model) -> int:
        """Return the configured number of cache-borrowing layers."""
        candidates = [
            model,
            getattr(model, "args", None),
            getattr(model, "config", None),
            getattr(model, "language_model", None),
            getattr(getattr(model, "language_model", None), "args", None),
            getattr(getattr(model, "language_model", None), "config", None),
        ]
        for candidate in candidates:
            value = getattr(candidate, "num_kv_shared_layers", None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
        return 0

    @classmethod
    def _has_unsupported_cross_layer_kv_sharing(cls, model) -> bool:
        """Whether sharing loses metadata required for quantized attention."""
        if cls._cross_layer_kv_sharing_count(model) == 0:
            return False
        language_model = getattr(model, "language_model", None)
        return not bool(
            getattr(model, "supports_quantized_shared_kv", False)
            or getattr(language_model, "supports_quantized_shared_kv", False)
        )

    @classmethod
    def _quantized_live_cache_layout(cls, model):
        """Return only the verified layout for focused callers/tests."""
        _, layout = cls._quantized_live_cache_probe(model)
        return layout

    def _init_kv_quantization(self, model) -> None:
        """Resolve the LIVE cache's group size + install gate (#1197).

        Only the LIVE continuous-batching cache (``QuantizedBatchKVCache``) needs
        this up-front, config-level decision: its type is fixed before any token
        and cannot fall back to bf16 mid-stream, so an incompatible first write
        would crash the request. ``mx.quantize`` requires the quantized dim
        divisible by a group size in {32,64,128}: a head_dim=96 model drops
        64->32, and head_dim=80 (or an unprobeable model) can't be quantized, so
        the live cache stays bf16 (``_kv_quant_live_disabled``).

        The retained prefix cache is deliberately NOT gated here — it self-coerces
        per layer against the real stored dims at quantize time
        (``memory_cache._quantize_cache``), which also correctly handles MLA
        models (DeepSeek-V3) whose cached dims differ from any config head dim, so
        the fragile config-level probe never disables or mis-sizes it.

        Extracted from ``__init__`` so the scheduler -> live-hook wiring is
        unit-testable without loading a model.
        """
        self._kv_quant_group_size = self.config.kv_cache_quantization_group_size
        self._kv_quant_live_disabled = False
        if not (
            self.config.kv_cache_quantization
            and not getattr(self.config, "kv_cache_turboquant", None)
        ):
            return

        incompatible_cache, self._kv_quant_layout = self._quantized_live_cache_probe(
            model
        )
        if incompatible_cache is not None:
            unprobeable = incompatible_cache == self._KV_CACHE_UNPROBEABLE
            if getattr(self.config, "kv_cache_dtype_explicit", False):
                # Fail closed (#78): an explicit quantized request must not
                # report ready and gamble on the first request — neither on
                # a known-incompatible layout nor on an unverifiable one.
                from .kv_cache_dtype import KVCacheQuantizationUnsupportedError

                raise KVCacheQuantizationUnsupportedError(
                    requested=getattr(self.config, "kv_cache_dtype", "int8"),
                    model_name=getattr(self.config, "model_name", None)
                    or type(model).__name__,
                    family_reason=(
                        "the model's KV-cache layout could not be probed, so "
                        "a supported quantized read path cannot be verified"
                        if unprobeable
                        else f"the loaded model is incompatible: {incompatible_cache}"
                    ),
                )
            if not unprobeable:
                self._kv_quant_live_disabled = True
                logger.warning(
                    "[kv-cache] live KV quantization disabled: %s; serving a "
                    "bf16 live cache.",
                    incompatible_cache,
                )
                return
            # Unprobeable + auto-selected: the head-dim probe below keeps
            # the pre-#78 disable behavior.

        if self._kv_quant_layout is not None and self._kv_quant_layout.rotating_layers:
            logger.info(
                "[kv-cache] hybrid partial quantization: %d/%d full-attention "
                "layers use int%d; %d bounded rotating layers remain bf16",
                self._kv_quant_layout.quantizable_layers,
                self._kv_quant_layout.total_layers,
                getattr(self.config, "kv_cache_quantization_bits", 8),
                self._kv_quant_layout.rotating_layers,
            )
        if self._kv_quant_layout is not None and self._kv_quant_layout.recurrent_layers:
            logger.info(
                "[kv-cache] hybrid partial quantization: %d/%d full-attention "
                "layers use int%d; %d bounded recurrent layers remain unchanged",
                self._kv_quant_layout.quantizable_layers,
                self._kv_quant_layout.total_layers,
                getattr(self.config, "kv_cache_quantization_bits", 8),
                self._kv_quant_layout.recurrent_layers,
            )
        if (
            self._kv_quant_layout is not None
            and self._kv_quant_layout.shared_borrower_layers
        ):
            logger.info(
                "[kv-cache] %d cross-layer KV borrowers reuse producer "
                "caches and allocate no independent KV",
                self._kv_quant_layout.shared_borrower_layers,
            )

        from .quantized_batch_cache import (
            probe_kv_head_dims,
            resolve_kv_quantization,
        )

        k_hd, v_hd = probe_kv_head_dims(model)
        requested = self._kv_quant_group_size
        self._kv_quant_group_size, self._kv_quant_live_disabled = (
            resolve_kv_quantization(k_hd, v_hd, requested)
        )

        if self._kv_quant_live_disabled:
            logger.warning(
                "[kv-cache] live KV quantization disabled: head_dim (K=%s, V=%s) "
                "unknown or not divisible by any supported group_size "
                "(32/64/128); serving a bf16 live cache (retained prefix cache "
                "quantizes independently). Pass --kv-cache-dtype bf16 to silence.",
                k_hd,
                v_hd,
            )
        elif self._kv_quant_group_size != requested:
            logger.info(
                "[kv-cache] adjusted live group_size %d->%d for head_dim (K=%s, V=%s)",
                requested,
                self._kv_quant_group_size,
                k_hd,
                v_hd,
            )

    def _create_batch_generator(
        self, sampling_params: SamplingParams
    ) -> BatchGenerator:
        """Create a BatchGenerator with the given sampling parameters."""
        # Publish nothing until one installer below has successfully attached
        # its runtime hooks to this exact generator.
        self.spec_decode_runtime_method = None
        self.spec_decode_runtime_attempted = False
        sampler = make_sampler(
            temp=sampling_params.temperature,
            top_p=sampling_params.top_p,
            min_p=sampling_params.min_p,
            top_k=sampling_params.top_k,
        )

        stop_tokens = _assemble_stop_tokens(sampling_params, self._get_stop_tokens())

        # mlx-lm 0.31.3+: BatchGenerator captures generation_stream at __init__
        # via a thread-local Stream; without an explicit stream= the captured
        # stream is whatever the import-thread had — which on the asyncio loop
        # thread is unreachable from the mlx-step worker that runs .next(),
        # so every request fails with "There is no Stream(gpu, 1) in current
        # thread" (#170 hot path; complements the warmup fix in PR #173).
        # _create_batch_generator runs on the mlx-step thread so default_stream
        # here is the worker's stream (our `_init_mlx_step_thread` sets it).
        bg_kwargs = dict(
            model=self.model,
            max_tokens=sampling_params.max_tokens,
            stop_tokens=stop_tokens,
            sampler=sampler,
            prefill_batch_size=self.config.prefill_batch_size,
            completion_batch_size=self.config.completion_batch_size,
            prefill_step_size=self.config.prefill_step_size,
        )
        try:
            import mlx.core as _mx

            bg = BatchGenerator(
                **bg_kwargs, stream=_mx.default_stream(_mx.default_device())
            )
        except TypeError:
            # mlx-lm < 0.31.3 — no `stream` kwarg; fall back to legacy path.
            bg = BatchGenerator(**bg_kwargs)

        # Parking only moves whole prompt batches, so it works with every lane.
        # Installed first: the speculative lanes wrap ``remove`` on top of it.
        if hasattr(bg, "_currently_processing"):
            install_prefill_parking(bg)

        # Instance-local admission optimization; MLLM and speculative lanes keep
        # their existing cache/transition implementations.
        if (
            getattr(self.config, "spec_decode", "none") == "none"
            and not getattr(self.config, "enable_suffix_decoding", False)
            and not getattr(self.config, "kv_cache_quantization", False)
        ):
            from .batchgen_fastpath import install_batchgen_fastpath

            if install_batchgen_fastpath(bg):
                logger.info("Batch generator unpadded admission fast path enabled")

        from .execution_reference import observe_plain_steps

        execution_receipt = getattr(self, "_execution_load_receipt", None)
        if getattr(self.config, "mtp_continuous_batching", False):
            execution_receipt = None  # This first contract covers the ordinary lane.
        execution_state = None
        if (
            execution_receipt is not None
            and getattr(self.config, "spec_decode", "none") == "mtp"
        ):
            # Only fallback calls of the MTP wrapper count as ordinary work.
            # Its bootstrap and adaptive K0 rounds do not call this step.
            execution_state = observe_plain_steps(
                bg, self.requests, self.uid_to_request_id, execution_receipt
            )

        # ``--kv-cache-dtype int8/int4`` must reach the LIVE continuous-batching
        # KV cache, not just the retained prefix cache (#1197). Swap the
        # generator's plain ``BatchKVCache`` for packed ``QuantizedBatchKVCache``
        # storage consumed by fused quantized attention. TurboQuant only
        # runs for the plain quantization toggle. The head_dim-compatible group
        # size (and the disable-on-incompatible decision) were resolved once in
        # __init__ so the live and retained caches never diverge.
        # ``getattr`` guards: some unit paths build a Scheduler via
        # ``__new__`` + a stub config (bypassing __init__), so these attributes
        # may be absent — treat missing as "no live quantization".
        self._live_kv_quant: tuple[int, int] | None = None
        # A quantized prefix entry can be handed to a request as its live cache
        # only while both use the same packed format; cleared first so a failed
        # install cannot leave the previous generator's format behind.
        prefix_store = getattr(self, "memory_aware_cache", None)
        if prefix_store is not None:
            prefix_store.live_quantization = None
        if (
            getattr(self.config, "kv_cache_quantization", False)
            and not getattr(self.config, "kv_cache_turboquant", None)
            and not getattr(self, "_kv_quant_live_disabled", True)
        ):
            from .quantized_batch_cache import install_quantized_batch_cache

            bits = getattr(self.config, "kv_cache_quantization_bits", 8)
            eff_gs = getattr(self, "_kv_quant_group_size", 64)
            if install_quantized_batch_cache(bg, group_size=eff_gs, bits=bits):
                # Remember the effective params so prefix-cache HITS get
                # normalized to the same quantized type as MISSES (#1197).
                self._live_kv_quant = (eff_gs, bits)
                logger.info(
                    "[kv-cache] live continuous-batching KV cache quantized to "
                    "int%d (group_size=%d)",
                    bits,
                    eff_gs,
                )
            else:
                # Running mlx-lm lacks the ``BatchGenerator._make_new_cache``
                # hook (need mlx-lm>=0.31.3). Keep the bf16 live cache — the
                # retained prefix cache still quantizes — rather than letting a
                # per-step AttributeError wedge the server into a silent hang.
                self._live_kv_quant = None
                logger.warning(
                    "[kv-cache] live KV quantization skipped: this mlx-lm build "
                    "lacks BatchGenerator._make_new_cache (need mlx-lm>=0.31.3). "
                    "Live continuous-batching cache stays bf16; upgrade mlx-lm "
                    "to quantize it."
                )
        if prefix_store is not None:
            prefix_store.live_quantization = self._live_kv_quant

        # Server-side wiring for ``--speculative-config '{"method":"mtp"}'``.
        # This installs the vendored PR #990 ``mtp_generate_step`` hot
        # loop as ``GenerationBatch._step``, gated on the target having
        # the ``mtp_forward`` / ``make_mtp_cache`` protocol installed
        # by ``dispatch_mtp_inject`` (which runs during engine boot in
        # ``BatchedEngine._start_llm`` before this scheduler is built).
        #
        # Single-request adaptive chain-of-K with batched verify.
        if getattr(self.config, "spec_decode", "none") == "mtp":
            mtp_model_type = getattr(self.config, "mtp_model_type", None)
            config_vetted_mtp = _config_vetted_mtp_supports_spec_decode(mtp_model_type)
            if (
                getattr(self, "model_config", None) is not None
                and not self.model_config.supports_spec_decode
                and not config_vetted_mtp
            ):
                logger.warning(
                    "[MTP-vendored] MTP speculative-config requested but "
                    "profile says supports_spec_decode=False and "
                    "model_type=%r is not in the config-vetted MTP allowlist. "
                    "MTP will be disabled.",
                    mtp_model_type,
                )
            else:
                if getattr(self.config, "mtp_continuous_batching", False):
                    _install_continuous_mtp_router(
                        bg,
                        self.model,
                        self.config,
                        requests=self.requests,
                        uid_to_request_id=self.uid_to_request_id,
                        free_bytes_getter=self._continuous_mtp_free_bytes,
                        stop_tokens=frozenset(stop_tokens),
                    )
                # The vendored hook remains installed beneath the continuous
                # BatchGenerator.next diversion. Admitted uids are removed from
                # mlx-lm's prompt queue before it runs, so this _step owns only
                # non-admitted/unsupported fallback lanes.
                mtp_installed = _install_mtp_vendored(
                    bg,
                    model=self.model,
                    requests=self.requests,
                    uid_to_request_id=self.uid_to_request_id,
                    uid_to_request_processors=self.uid_to_request_processors,
                    execution_receipt=execution_receipt,
                    # 0.9.13 PR-B: EV depth controller knobs.
                    max_k=getattr(self.config, "mtp_max_k", 3),
                    explicit_depth=getattr(self.config, "mtp_depth_explicit", False),
                    disable_auto_k=getattr(self.config, "mtp_disable_auto_k", False),
                    # Preferred (named) identity for the controller
                    # registry. The previous spelling ended in a bare
                    # conditional, and Python binds that loosest, so
                    # ``a or b if c else None`` collapsed the whole
                    # expression to ``None`` whenever ``model_config`` was
                    # absent. ``None`` here is not fatal —
                    # ``_install_mtp_vendored`` derives a structural key —
                    # but it discarded the good name whenever one existed.
                    controller_key=_mtp_controller_key(
                        getattr(self, "_model_name", None)
                        or getattr(getattr(self, "model_config", None), "name", None)
                        or getattr(self.config, "model_name", None),
                        getattr(self.config, "mtp_sidecar", None),
                    ),
                )
                if mtp_installed:
                    self.spec_decode_runtime_method = "mtp"
            self.spec_decode_runtime_attempted = True

        if getattr(self.config, "spec_decode", "none") == "dspark":
            if _install_dspark(
                bg,
                model=self.model,
                requests=self.requests,
                uid_to_request_id=self.uid_to_request_id,
                max_draft=getattr(self.config, "dspark_num_speculative_tokens", 5),
            ):
                self.spec_decode_runtime_method = "dspark"
            self.spec_decode_runtime_attempted = True

        # Install SuffixDecoding (drafter-free spec-decode).
        if self.config.enable_suffix_decoding:
            if _install_suffix_decoding(
                bg,
                model=self.model,
                profile=self.model_config,
                max_draft=self.config.suffix_max_draft,
                max_suffix_len=self.config.suffix_max_suffix_len,
                min_confidence=self.config.suffix_min_confidence,
                min_draft_len=self.config.suffix_min_draft_len,
                requests=self.requests,
                uid_to_request_id=self.uid_to_request_id,
            ):
                self.spec_decode_runtime_method = "suffix"
            self.spec_decode_runtime_attempted = True

        # Install batched-sampler fast path. Must run AFTER MTP /
        # SuffixDecoding since they may replace _step on the
        # GenerationBatch — our wrapper has to sit at the outermost
        # layer so it can short-circuit the per-row loop wherever the
        # final _step ends up. SuffixDecoding/MTP wrappers themselves
        # call into the original ``_step`` and ignore ``self.samplers``,
        # so this layering is safe.
        _install_dense_sampler_fastpath(bg)

        # Singleton-cache fast path: keep per-request KV caches in their
        # single-sequence form while the batch holds one row (plain causal
        # mask -> mx.fast SDPA's native fast path), promoting to batched
        # caches only when a second row joins. Idempotent module-level
        # patch on mlx_lm.generate; measured +4-8% B=1 decode (bench
        # 2026-08-12, oMLX parity study).
        from .singleton_cache_fastpath import install_singleton_cache_fastpath

        install_singleton_cache_fastpath()

        # Whole-step replay removes per-token Python graph construction for the
        # exact Qwen3.6-35B ordinary text lane. It is intentionally mutually
        # exclusive with speculation and live KV quantization. The installer
        # also rejects shared multimodal wrappers whose lane-local Python state
        # cannot be captured safely.
        if (
            getattr(self.config, "spec_decode", "none") == "none"
            and self._live_kv_quant is None
            and not self.config.enable_suffix_decoding
        ):
            from .compiled_decode import install_compiled_decode

            install_compiled_decode(
                bg,
                self.model,
                model_name=getattr(self, "_model_name", None)
                or getattr(self.config, "model_name", None),
            )

        if (
            execution_receipt is not None
            and execution_state is None
            and self.spec_decode_runtime_method is None
        ):
            # Reuse an MTP fallback observer even when installation rejected.
            # Observe after compiled/dense ordinary fast paths are installed;
            # metadata must not change their admission or bypass execution.
            execution_state = observe_plain_steps(
                bg, self.requests, self.uid_to_request_id, execution_receipt
            )
        if execution_state is not None:
            execution_state["method"] = self.spec_decode_runtime_method or "none"
        return bg

    def _make_prompt_cache_save_callback(self):
        """Create a callback that stores prompt-only KV/Mamba cache.

        Called from ``_generation_step`` right before the first output token
        is fed into the model.  At that point ``num_tokens == 0`` and the
        batch cache contains the exact prompt-only state (correct for both
        KVCache and MambaCache/ArraysCache layers).

        The cache is stored with key = prompt_token_ids so that a future
        request with the identical prompt gets an exact hit.
        """
        import time as _time

        def _prompt_cache_save(uid, extracted_cache):
            request_id = self.uid_to_request_id.get(uid)
            if not request_id:
                return
            request = self.requests.get(request_id)
            if not request or not request.prompt_token_ids:
                return
            # A request that already produced output and is re-promoted (the
            # speculative singleton yielding at a token boundary) carries
            # prompt + output in its cache; storing that under the prompt key
            # would poison exact-prompt hits.  Completion stores it correctly.
            if getattr(request, "output_token_ids", None):
                return
            # PFlash bypass: see scheduler.add_request — compressed
            # prompt_token_ids are not positionally faithful so storing
            # KV under this key would poison the trie.
            if _skip_prefix_cache(request):
                return

            # Bounded trim-free reuse deliberately segments a cold request at
            # N-1. Saving an additional exact N-token entry would win lookup
            # priority, fail trim-one kickoff on non-trimmable caches, and mask
            # the reusable N-1 prefix. The boundary snapshot is the prompt
            # cache for this path; completion still stores prompt + output.
            if (
                getattr(self.config, "non_trimmable_exact_prefix_reuse", False)
                and getattr(request, "_cache_snapshot_is_internal", False)
                and getattr(request, "_cache_snapshot_stored", False)
            ):
                return
            # Same reasoning for a MESSAGE-boundary snapshot on a
            # non-trimmable (hybrid recurrent-state) cache that sits just
            # before the generation prompt: the N-token entry could only save
            # those few tokens over the boundary entry, yet doubles the
            # per-turn footprint (~1 GB each at 23k tokens on Qwen3.5-9B) and,
            # on a small-Mac budget, LRU-evicts the boundary entry the next
            # turn needs.
            if self._boundary_snapshot_supersedes(
                request, extracted_cache, len(request.prompt_token_ids)
            ):
                return

            prompt_tokens = list(request.prompt_token_ids)
            _t0 = _time.monotonic()
            # evict_prefixes=False: keep mid-prefill boundary entries so
            # that future requests with the same prefix but different
            # suffix get a prefix cache hit (critical for agentic multi-turn).
            stored = self.memory_aware_cache.store(
                prompt_tokens,
                extracted_cache,
                evict_prefixes=False,
                **_cache_persist_kwargs(request),
            )
            _dt = _time.monotonic() - _t0
            if stored:
                logger.info(
                    f"[prompt_cache_save] request={request_id[:12]} "
                    f"prompt_tokens={len(prompt_tokens)} "
                    f"store_time={_dt:.3f}s"
                )

        return _prompt_cache_save

    def _restored_boundary_live_locked(self, request: Any) -> bool:
        """Check restored entry liveness while the caller holds the cache lock."""
        boundary = int(getattr(request, "_cache_snapshot_boundary", 0) or 0)
        store = self.memory_aware_cache
        if store is None or boundary <= 0:
            return False
        entry = store._entries.get(tuple(request.prompt_token_ids[:boundary]))  # noqa: SLF001 — caller holds the cache lock
        return entry is not None and entry.message_boundary

    def _boundary_snapshot_supersedes(
        self, request: Any, cache: list[Any], entry_len: int
    ) -> bool:
        """True when this request's stored message-boundary snapshot makes a
        second non-trimmable entry of ``entry_len`` tokens not worth storing.

        Only for non-trimmable caches (an exact hit cannot trim-one, so the
        longer entry is useful only as an extension base) and only when it
        would add at most ``_BOUNDARY_SUPERSEDES_PROMPT_MAX_GAP`` tokens of
        reuse beyond the boundary. Internal N-1 snapshots keep their own rule.
        """
        if not getattr(request, "_cache_snapshot_stored", False) or getattr(
            request, "_cache_snapshot_is_internal", False
        ):
            return False
        boundary = int(
            getattr(
                request,
                "_cache_snapshot_boundary",
                getattr(request, "prefix_boundary", 0),
            )
            or 0
        )
        if boundary <= 0 or entry_len - boundary > _BOUNDARY_SUPERSEDES_PROMPT_MAX_GAP:
            return False
        if not _cache_has_non_trimmable(cache):
            return False
        if getattr(request, "_cache_snapshot_restored", False):
            store = self.memory_aware_cache
            if store is None:
                return False
            with store._lock:
                return self._restored_boundary_live_locked(request)
        return True

    def _protect_boundary_behind_completion(
        self, request: Any, cache: list[Any]
    ) -> bool:
        """Keep a hybrid request's boundary entry ahead of its completion entry.

        The completion (prompt + output) entry of a non-trimmable cache is
        reusable only if the next turn re-renders the output verbatim (thinking
        templates never do); the message-boundary entry is what the next turn
        extends. Returns False — skip the completion store — when both would
        not fit the budget, so storing it can never LRU-evict the boundary.
        Otherwise the caller stores it and :meth:`_touch_boundary_entry` moves
        the boundary back to most-recently-used.
        """
        if not getattr(request, "_cache_snapshot_stored", False) or getattr(
            request, "_cache_snapshot_is_internal", False
        ):
            return True
        if not _cache_has_non_trimmable(cache):
            return True
        # Only reached from the memory-aware store paths.
        mac = cast(MemoryAwarePrefixCache, self.memory_aware_cache)
        with mac._lock:  # noqa: SLF001 — liveness and decision share one lock
            if getattr(request, "_cache_snapshot_restored", False) and not (
                self._restored_boundary_live_locked(request)
            ):
                return True
            used = mac._current_memory  # noqa: SLF001
            # Decide while the restored entry is still live. Concurrent
            # admission reclamation must not invalidate the skip predicate.
            fits = (
                used + estimate_kv_cache_memory(cache) <= mac._max_memory  # noqa: SLF001
                and mac._config.hybrid_reuse_max_entries >= 2  # noqa: SLF001
            )
        if not fits:
            logger.debug(
                "[cache_store] request=%s skipped hybrid completion entry: it "
                "would evict the message-boundary entry the next turn extends",
                str(getattr(request, "request_id", ""))[:12],
            )
        return fits

    def _touch_boundary_entry(self, request: Any) -> None:
        """Mark this request's stored boundary entry most-recently-used."""
        if not getattr(request, "_cache_snapshot_stored", False) or getattr(
            request, "_cache_snapshot_is_internal", False
        ):
            return
        boundary = int(
            getattr(
                request,
                "_cache_snapshot_boundary",
                getattr(request, "prefix_boundary", 0),
            )
            or 0
        )
        key = tuple(request.prompt_token_ids[:boundary])
        # Only reached from the memory-aware store paths.
        mac = cast(MemoryAwarePrefixCache, self.memory_aware_cache)
        with mac._lock:  # noqa: SLF001
            entry = mac._entries.get(key)  # noqa: SLF001
            if entry is None or (
                getattr(request, "_cache_snapshot_restored", False)
                and not entry.message_boundary
            ):
                return
            mac._entries.move_to_end(key)  # noqa: SLF001

    def _reclaim_prefix_cache_for_prefill(
        self, request: Any, *, cohort_need: int | None = None
    ) -> int:
        """Let the prefix cache yield to singleton or cohort prefill workspace.

        ``cohort_need`` includes all pending rows and decode reservations and
        uses the resolved cap directly; the legacy singleton guard below uses
        the pressure watermark. Both share bounded LRU reclamation.

        The admission gate projects KV only. On the hybrid (recurrent-state)
        layout this was measured on — Qwen3.5-9B, whose head_dim-256 attention
        builds each chunk's full score matrix — a cold 23k-token prefill also
        needs ~3.3x its KV in transients. With the agent-session budget floor
        a resident entry plus that peak can exceed a 16 GB-class Metal cap,
        and the engine-loop pressure tick (every 16 steps) may not fire inside
        a 12-chunk prefill. So before such a request starts, evict cache
        entries (LRU) until the projected peak fits under the pressure
        threshold. Dense models (no recurrent baseline) are left to the
        admission gate's KV projection, where KV dominates the peak. The loop
        stops as soon as an eviction frees no Metal memory (a lazily loaded
        entry, or buffers the request itself still shares), so it never
        empties the cache for nothing. Returns the number evicted.
        """
        cap = self._resolve_metal_cap_bytes()
        mac = self.memory_aware_cache
        if cap <= 0 or mac is None:
            return 0
        if cohort_need is None and can_park_prefills(
            getattr(self, "batch_generator", None)
        ):
            # Admission prices this prompt against the memory left then, and
            # first tries a smaller chunk.
            return 0
        if getattr(mac, "_disk_tier", None) is None and not mac._entries:  # noqa: SLF001
            return 0
        footprint = self._prefill_reclaim_footprint()
        if footprint is None and cohort_need is None:
            return 0
        per_tok, fixed_baseline = footprint or (0, 0)
        prefill_tokens = len(getattr(request, "remaining_tokens", None) or [])
        # The prefill's own peak: the recurrent state, the remaining prompt's
        # KV and its transients. Decode growth (max_tokens) is not part of
        # the prefill spike; the pressure tick covers it as it accrues.
        need = (
            fixed_baseline
            + int(per_tok * prefill_tokens * (1 + _COLD_PREFILL_TRANSIENT_KV_MULTIPLE))
            + self._sum_in_flight_kv_bytes()
        )
        # Aim below the pressure threshold, not the cap itself, so the
        # prefill stays out of the evictor's soft zone.
        threshold = int(cap * self._resolve_pressure_evict_fraction())
        if cohort_need is not None:
            need = cohort_need
            threshold = cap
        evicted = 0
        active = self._current_metal_active_bytes()
        while active + need >= threshold and evicted < 64:
            if not self._evict_one_prefix_cache_entry(spill=True):
                break
            self._flush_prefix_cache_spills()
            evicted += 1
            self.num_prefix_cache_pressure_evictions += 1
            # Removing the CacheEntry only drops its Python references. MLX
            # keeps the released Metal slabs in its allocator cache until it
            # is explicitly flushed, so measuring active memory before this
            # call can make a useful eviction look futile and leave the cold
            # prefill headed into the same OOM this guard is meant to avoid.
            # Keep this after the counter update: the entry is already gone
            # if clear_cache raises, matching the pressure-eviction path's
            # cache-state/metric invariant and exception policy.
            mx.clear_cache()
            after = self._current_metal_active_bytes()
            if after >= active:
                break
            active = after
        if evicted:
            logger.info(
                "[prefix-prefill-reclaim] request=%s evicted %d prefix-cache "
                "entr%s ahead of a %d-token prefill (cap %.1f GB)",
                str(getattr(request, "request_id", ""))[:12],
                evicted,
                "y" if evicted == 1 else "ies",
                prefill_tokens,
                cap / 1e9,
            )
        return evicted

    def _prefill_reclaim_footprint(self) -> tuple[int, int] | None:
        """``(per_token_growth, fixed_baseline)`` for a hybrid model, else None.

        Prefers the scheduler's resolved terms and falls back to the model's
        own dims (``.args`` on mlx-lm models, where the resolver reads 0).
        ``None`` for dense models (no recurrent baseline) and when nothing
        can be resolved.
        """
        per_tok = self._resolve_kv_bytes_per_token()
        fixed = self._resolve_kv_fixed_baseline_bytes()
        if per_tok <= 0 and fixed <= 0:
            estimate = self._footprint_from_model_dims()
            if estimate is None:
                return None
            per_tok = estimate.per_token_growth_bytes
            fixed = estimate.fixed_baseline_bytes
        if fixed <= 0:
            return None
        return per_tok, fixed

    def _hybrid_checkpoints_enabled(self) -> bool:
        """Checkpoints are only worth recording when hybrid entries are kept."""
        if self.memory_aware_cache is None:
            return False
        if int(getattr(self.config, "hybrid_cache_entries", 0) or 0) <= 0:
            return False
        return _state_checkpoint_max() > 0

    def _seed_hybrid_checkpoints(self, uid: int, cache: list[Any] | None) -> None:
        """Carry the checkpoints of a restored prefix into the live request."""
        if not cache or not self._hybrid_checkpoints_enabled():
            return
        holders = _collect_state_checkpoints(cache)
        if any(h is not None for h in holders):
            self._hybrid_checkpoints[uid] = holders

    def _attach_hybrid_checkpoints(
        self,
        uid: int | None,
        cache: list[Any] | None,
        *,
        length: int | None = None,
    ) -> None:
        """Attach the uid's checkpoints to ``cache`` before it is stored.
        ``length`` is the token length the entry is stored at; checkpoints
        past it (recorded from the tail the entry does not keep) are dropped.
        """
        holders = self._hybrid_checkpoints.get(uid) if uid is not None else None
        if holders and cache:
            _attach_state_checkpoints(cache, holders, max_position=length)

    def _record_hybrid_checkpoints(self, prompt_responses) -> None:
        """Record recurrent state at each prefill chunk boundary (#hybrid ckpt).

        Uses the public ``BatchGenerator.extract_cache`` API on the chunk
        responses mlx-lm 0.31+ returns, so no model or cache class is
        patched. A response's ``progress[0]`` is the number of prompt tokens
        the batch has processed for that uid, so the absolute position is
        ``cached_tokens + progress[0]``. The prompt end itself is covered by
        the boundary / prompt-cache-save entries and is skipped here.
        """
        if not prompt_responses or not self._hybrid_checkpoints_enabled():
            return
        batch_generator = self.batch_generator
        if batch_generator is None:
            return
        stride = _state_checkpoint_stride()
        for resp in prompt_responses:
            if getattr(resp, "end_of_prompt", False):
                continue
            progress = getattr(resp, "progress", None)
            if not (isinstance(progress, tuple) and progress):
                continue
            request_id = self.uid_to_request_id.get(resp.uid)
            request = self.requests.get(request_id) if request_id else None
            if request is None or _skip_prefix_cache(request):
                continue
            # Prompt-relative positions do not describe a resumed generation.
            if getattr(request, "output_token_ids", None):
                continue
            position = int(request.cached_tokens or 0) + int(progress[0])
            holders = self._hybrid_checkpoints.get(resp.uid)
            if holders:
                newest = max(
                    (h.positions[-1] for h in holders if h is not None and h.positions),
                    default=0,
                )
                if position - newest < stride:
                    continue
            try:
                extracted = batch_generator.extract_cache([resp.uid])
            except Exception as exc:
                logger.debug("[hybrid_checkpoint] extract_cache failed: %s", exc)
                continue
            payload = extracted.get(resp.uid)
            if not (isinstance(payload, tuple) and len(payload) == 2):
                continue
            cache = payload[0]
            if not cache:
                continue
            if holders is None:
                holders = [None] * len(cache)
            if len(holders) != len(cache):
                continue
            if _record_state_checkpoints(cache, holders, position):
                self._hybrid_checkpoints[resp.uid] = holders
                logger.debug(
                    "[hybrid_checkpoint] uid=%s recorded position=%d",
                    resp.uid,
                    position,
                )

    def _snapshot_promoted_prompts(self, prompt_responses) -> None:
        """Snapshot prompt-only cache for sequences just promoted to generation.

        Reads the public ``end_of_prompt`` flag from mlx-lm 0.31+'s prompt
        responses, then uses the public ``BatchGenerator.extract_cache`` API
        to capture the per-uid cache state. Each capture is forwarded to the
        prompt-cache-save callback so a future request with the identical
        prompt finds an exact-match entry in the prefix cache.

        Without it, hybrid models (Mamba/DeltaNet+Transformer) MISS
        the prefix cache forever because their non-trimmable cache layers
        cannot satisfy the supersequence fallback path (issue #163).
        """
        if self._prompt_cache_save_cb is None or not prompt_responses:
            return

        promoted_uids = [
            resp.uid
            for resp in prompt_responses
            if getattr(resp, "end_of_prompt", False)
            and not _skip_prefix_cache(
                self.requests.get(self.uid_to_request_id.get(resp.uid, ""))
            )
            if self.requests.get(self.uid_to_request_id.get(resp.uid, "")) is not None
        ]
        if not promoted_uids:
            return

        try:
            extracted = self.batch_generator.extract_cache(promoted_uids)
        except Exception as exc:
            logger.debug("[prompt_cache_save] extract_cache failed: %s", exc)
            return

        for uid, payload in extracted.items():
            # Promoted sequences (stage == 2) return (cache, tokens). Any
            # other shape means the uid was already removed before the
            # snapshot — skip silently.
            if isinstance(payload, tuple) and len(payload) == 2:
                cache, _tokens = payload
                self._attach_hybrid_checkpoints(uid, cache)
                try:
                    self._prompt_cache_save_cb(uid, cache)
                except Exception as exc:
                    logger.debug(
                        "[prompt_cache_save] callback failed for uid=%s: %s",
                        uid,
                        exc,
                    )

    def _snapshot_boundary_segments(self, prompt_responses) -> None:
        """Snapshot KV/Mamba cache at ``prefix_boundary`` for multi-turn workloads.

        Issue #427: hybrid models (linear-attention/Mamba + Transformer)
        MISS the LCP-based prefix cache on every turn of a growing
        conversation because the prior turn's cached entry has a tail
        that diverges from the new turn (e.g. ``<think>\\n`` template
        sentinel emitted by ``add_generation_prompt=True`` gets replaced
        by actual assistant content on the next turn) and Mamba layers
        are non-trimmable, so the supersequence fallback can't reuse
        the prefix either.

        Fix: when a request arrives with ``prefix_boundary > 0``,
        ``_schedule_waiting`` inserts it via ``insert_segments(
        [[prefix_seg, tail_seg]])`` so BatchGenerator processes the
        prefix segment as its own boundary. When that segment finishes,
        the response carries ``end_of_segment=True`` **without**
        ``end_of_prompt=True`` (the tail still has work to do). That's
        our cue to extract the cache via the public
        ``BatchGenerator.extract_cache`` API and store it under the
        ``prefix_boundary`` token prefix — so the *next* turn's lookup
        finds the boundary entry and skips re-prefilling the shared
        prefix.

        This uses mlx-lm 0.31+'s public cache-extraction API.
        """
        if self.memory_aware_cache is None or not prompt_responses:
            return

        boundary_uids: list[int] = []
        for resp in prompt_responses:
            # end_of_prompt promotions are handled by
            # _snapshot_promoted_prompts (whole-prompt entry, issue #163).
            # We only want the *inter*-segment boundary here.
            if getattr(resp, "end_of_prompt", False):
                continue
            request_id = self.uid_to_request_id.get(resp.uid)
            if not request_id:
                continue
            request = self.requests.get(request_id)
            if not request or getattr(request, "output_token_ids", None):
                continue
            snapshot_boundary = getattr(
                request,
                "_cache_snapshot_boundary",
                getattr(request, "prefix_boundary", 0),
            )
            if snapshot_boundary <= 0:
                continue
            # Defense-in-depth: validate progress[0] equals the
            # expected boundary offset. mlx-lm 0.31+ rewrites
            # ``[[prefix, tail]]`` into ``[[prefix, tail[:-1], tail[-1:]]]``
            # when ``len(tail) > 1`` (generate.py:1646-1648), so
            # end_of_segment fires THREE times — once at prefix done,
            # once at tail[:-1] done, and end_of_prompt at tail[-1:].
            # The `_boundary_snapshot_taken` guard below blocks the
            # second fire, but this progress check skips it deterministically.
            progress = getattr(resp, "progress", None)
            expected_offset = snapshot_boundary - (request.cached_tokens or 0)
            aligned_internal_chunk = (
                getattr(request, "_cache_snapshot_is_internal", False)
                and progress is not None
                and isinstance(progress, tuple)
                and len(progress) >= 1
                and progress[0] == expected_offset
            )
            if not (getattr(resp, "end_of_segment", False) or aligned_internal_chunk):
                continue
            if (
                progress is not None
                and isinstance(progress, tuple)
                and len(progress) >= 1
                and progress[0] != expected_offset
            ):
                continue
            # Once-per-request guard: prevents a future API change that
            # repeats end_of_segment from producing duplicate stores.
            if getattr(request, "_boundary_snapshot_taken", False):
                continue
            boundary_uids.append(resp.uid)

        if not boundary_uids:
            return

        try:
            extracted = self.batch_generator.extract_cache(boundary_uids)
        except Exception as exc:
            logger.debug("[boundary_snapshot] extract_cache failed: %s", exc)
            return

        import time as _time

        for uid, payload in extracted.items():
            # Stage-1 (in-prompt) and stage-2 (promoted) both return
            # ``(cache, tokens)``. Anything else means the uid was
            # already removed before the snapshot — skip silently.
            if not (isinstance(payload, tuple) and len(payload) == 2):
                continue
            cache, _tokens = payload

            request_id = self.uid_to_request_id.get(uid)
            request = self.requests.get(request_id) if request_id else None
            if not request:
                continue
            # PFlash bypass: defensive guard. add_request also zeros
            # prefix_boundary for compressed requests so the next
            # condition would short-circuit anyway, but a future change
            # touching prefix_boundary must not silently start poisoning
            # the trie.
            if _skip_prefix_cache(request):
                continue
            prefix_boundary = getattr(
                request,
                "_cache_snapshot_boundary",
                getattr(request, "prefix_boundary", 0),
            )
            if prefix_boundary <= 0:
                continue

            states = self._extract_cache_states(cache)
            if not states:
                continue
            reconstructed = self._reconstruct_cache_from_states(states)
            if not reconstructed:
                continue
            # A real message boundary is an exact recurrent-state checkpoint,
            # not merely a place to store the KV entry.  On the first cold
            # turn, make this stable system+tools/user prefix the protected
            # session anchor and keep the stride samples recorded on the way
            # to it: a later request that diverges before the boundary can
            # only resume from one of those.  Later turns inherit the anchor
            # and add their boundary within the same fixed checkpoint count.
            if self._hybrid_checkpoints_enabled() and not getattr(
                request, "_cache_snapshot_is_internal", False
            ):
                holders = self._hybrid_checkpoints.get(uid)
                if holders is None:
                    if int(request.cached_tokens or 0):
                        holders = _collect_state_checkpoints(reconstructed)
                    else:
                        holders = [None] * len(reconstructed)
                if len(holders) == len(reconstructed) and _record_state_checkpoints(
                    reconstructed,
                    holders,
                    prefix_boundary,
                    force=True,
                    anchor=not any(
                        h is not None and h.anchor_position is not None for h in holders
                    ),
                ):
                    self._hybrid_checkpoints[uid] = holders
            self._attach_hybrid_checkpoints(uid, reconstructed, length=prefix_boundary)

            prefix_tokens = list(request.prompt_token_ids[:prefix_boundary])
            _t0 = _time.monotonic()
            stored = False
            try:
                # evict_prefixes=False matches the prompt-cache save
                # path — keep boundary entries so later turns with the
                # same prefix but different suffix still hit.
                stored = self.memory_aware_cache.store(
                    prefix_tokens,
                    reconstructed,
                    evict_prefixes=False,
                    message_boundary=True,
                    **_cache_persist_kwargs(request),
                )
            except Exception as exc:
                logger.debug(
                    "[boundary_snapshot] store failed for uid=%s: %s", uid, exc
                )
            _dt = _time.monotonic() - _t0
            # Mark the guard after the attempt (success OR failure) so a
            # repeated end_of_segment doesn't redo the expensive
            # extract+reconstruct cycle. A failed store usually means
            # the entry already exists (returns False) or the cache is
            # busy — retrying every step would be pure waste. DeepSeek
            # finding #2 on PR #435.
            request._boundary_snapshot_taken = True
            request._cache_snapshot_stored = stored

            if stored:
                logger.info(
                    f"[boundary_snapshot] request={request_id[:12]} "
                    f"saved {prefix_boundary} tokens at message boundary "
                    f"store_time={_dt:.3f}s"
                )

    def _close_batch_generator(self) -> None:
        """Retire generator ownership on the MLX worker, even after failed close."""
        generator = self.batch_generator
        self.batch_generator = None
        try:
            if generator is not None:
                try:
                    if hasattr(generator, "close"):
                        generator.close()
                except Exception as e:
                    logger.debug(f"Error closing BatchGenerator: {e}")
                finally:
                    # Upstream close synchronizes/restores wired_limit only. It
                    # does not discard failed lazy graphs or request-local hooks.
                    for name in (
                        "_continuous_mtp_teardown",
                        "_mtp_vendored_teardown",
                        "_dspark_teardown",
                        "_suffix_teardown",
                        "_compiled_decode_teardown",
                    ):
                        teardown = _take_attr(generator, name)
                        if teardown is not None:
                            # Release memory even if detachment failed; clearing
                            # self.batch_generator above prevents a second retirement.
                            try:
                                cast(Any, teardown)()
                            except Exception as exc:
                                logger.debug("Error retiring generator hook: %s", exc)
                    for name in (
                        "_unprocessed_sequences",
                        "_currently_processing",
                        "_parked_prefills",
                    ):
                        owned_queue = _owned_attr(generator, name)
                        queue = owned_queue[1] if owned_queue is not None else None
                        if queue is not None:
                            try:
                                cast(Any, queue).clear()
                            except Exception as exc:
                                logger.debug(
                                    "Error clearing retired generator queue: %s", exc
                                )
                                _take_attr(generator, name)
                    for name in ("_prompt_batch", "_generation_batch", "active_batch"):
                        owned_batch = _owned_attr(generator, name)
                        batch = owned_batch[1] if owned_batch is not None else None
                        if batch is None:
                            continue
                        try:
                            # Replace containers, never mutate shared cache layers:
                            # valid prefix entries may still own those layers.
                            for attr_name in (
                                "prompt_cache",
                                "tokens",
                                "uids",
                                "samplers",
                                "logits_processors",
                                "state_machines",
                                "max_tokens",
                                "_current_logprobs",
                                "_next_logprobs",
                                "_token_context",
                                "_num_tokens",
                                "_matcher_states",
                            ):
                                _replace_attr(batch, attr_name, [])
                            for attr_name in ("_current_tokens", "_next_tokens"):
                                _replace_attr(batch, attr_name, None)
                            for attr_name in ("_step", "next", "filter"):
                                _take_attr(batch, attr_name)
                        except Exception as exc:
                            logger.debug(
                                "Error clearing retired generator batch: %s", exc
                            )
                        finally:
                            _replace_attr(generator, name, None)
                    for name in (
                        "next",
                        "remove",
                        "close",
                        "_partial",
                        "_mtp_vendored_requeue_owner",
                        "_mtp_vendored_at_token_boundary",
                        "_continuous_mtp_driver",
                        "_continuous_mtp_removed_states",
                    ):
                        _take_attr(generator, name)
        except Exception as exc:
            logger.debug("Error retiring BatchGenerator state: %s", exc)
        finally:
            # This diagnostic identity is an external root: its patched _step
            # closes over the MTP hook, which in turn owns the BatchGenerator.
            self._recurrent_output_chain_batch = None
            self._recurrent_output_chain_failures = 0
            self._recurrent_chain_depth = 0
            self._recurrent_chain_base_bytes = None
            self._recurrent_prev_running = 0
            # Checkpoints are keyed by this generator's UIDs, including during
            # cache-corruption retries and ordinary sampler-driven replacement.
            getattr(self, "_hybrid_checkpoints", {}).clear()
            getattr(self, "_admission_prefill_uids", set()).clear()
            self.spec_decode_runtime_method = None
            self.spec_decode_runtime_attempted = False

    def _ensure_batch_generator(self, sampling_params: SamplingParams) -> bool:
        """Ensure BatchGenerator exists with compatible stop token configuration.

        Returns:
            ``True`` if a compatible generator is ready for the caller
            to insert this request into. ``False`` if the caller MUST
            requeue the request — the current generator's stop_tokens
            differ from what this request requires, and there are active
            requests still draining, so admitting now would silently bind
            this request to the wrong stop-token set. The contract is a hard
            refusal, not advisory; ``_schedule_waiting`` requeues on ``False``
            to preserve stop_token and ignore_eos semantics across overlapping
            batches. Per-request samplers (temperature, top_p, etc.) do NOT
            trigger a new generator — they are passed directly to insert().
        """
        # Per-request samplers (temperature, top_p, min_p, top_k) are passed
        # directly to batch_gen.insert(..., samplers=[request_sampler]), so
        # they do NOT need to match the global BatchGenerator sampler. The
        # only generator-level invariant is stop_tokens, which is computed at
        # init time via _assemble_stop_tokens(sampling_params, model_stop_tokens).
        #
        # Two requests must share the same BatchGenerator iff they produce the
        # same final stop_tokens set. Since model_stop_tokens is invariant
        # (fixed per model/server run), the key is:
        # (frozenset(request.stop_token_ids), request.ignore_eos).
        #
        # Requests with different temperatures but same stop config can now
        # batch together, fixing issue where Claude Code's big agentic request
        # (33K tokens, default temp) blocked smaller concurrent requests with
        # different temps for 115 seconds (Rapid-MLX #611 follow-up).
        sampler_params = (
            frozenset(sampling_params.stop_token_ids or ()),
            bool(sampling_params.ignore_eos),
        )

        # Create new generator if needed or if sampling params changed
        if (
            self.batch_generator is None
            or self._current_sampler_params != sampler_params
        ):
            # If we have an existing generator with requests, the new
            # request's stop_tokens / sampler are incompatible with the
            # live generator. Refuse admission — the caller (
            # ``_schedule_waiting``) requeues and retries on the next
            # step, after the running batch has had a chance to drain.
            # Previously we returned without recreating but left the
            # stale generator in place; ``_schedule_waiting`` would then
            # insert the new request into it, silently inheriting the
            # wrong ignore_eos behavior (codex P2 on PR #612).
            if self.batch_generator is not None and self.running:
                logger.warning(
                    "Stop token configuration changed with active requests. "
                    "Requeuing request — admission deferred until current "
                    "batch drains so stop_tokens remain consistent."
                )
                return False

            # Keep prefix cache across BatchGenerator recreations.
            # KV cache entries depend only on the input tokens, not on
            # sampling params (temperature, top_p, min_p).  Since the
            # server runs a single model, the cache is always valid.
            if self.batch_generator is not None:
                n_entries = 0
                if self.memory_aware_cache is not None:
                    n_entries = len(self.memory_aware_cache._entries)
                elif self.prefix_cache is not None:
                    n_entries = (
                        len(self.prefix_cache)
                        if hasattr(self.prefix_cache, "__len__")
                        else 0
                    )
                logger.info(
                    f"[batch_generator] recreating (sampler params changed), "
                    f"keeping {n_entries} cache entries"
                )

            self._close_batch_generator()
            self.batch_generator = self._create_batch_generator(sampling_params)
            self._current_sampler_params = sampler_params

        return True

    @staticmethod
    def _request_generator_key(request: Request) -> tuple[frozenset[int], bool]:
        params = request.sampling_params
        return (
            frozenset(params.stop_token_ids or ()),
            bool(params.ignore_eos),
        )

    def _request_is_generator_compatible(self, request: Request) -> bool:
        """Pure compatibility probe used while ranking waiting requests."""
        if self.batch_generator is None or not self.running:
            return True
        return self._current_sampler_params == self._request_generator_key(request)

    @staticmethod
    def _observable_prompt_cache_offsets(cache: Any) -> tuple[tuple[int, ...], bool]:
        """Read logical cache offsets without modifying cache objects."""
        values: list[int] = []
        valid = True

        def visit(value: Any) -> None:
            nonlocal valid
            children = getattr(value, "caches", None)
            if isinstance(children, (list, tuple)):
                for child in children:
                    visit(child)
                return
            if isinstance(value, (list, tuple)):
                for child in value:
                    visit(child)
                return
            offset = getattr(value, "offset", None)
            if offset is None:
                return
            if isinstance(offset, bool) or not isinstance(offset, int):
                valid = False
                return
            if offset < 0:
                valid = False
                return
            values.append(offset)

        visit(cache)
        return tuple(values), valid

    def _validated_prompt_tail_cost(self, request: Request) -> int:
        """Estimate committed prompt work without mutating cache/request state."""
        prompt_tokens = request.prompt_token_ids or []
        cache = request.prompt_cache
        if cache is None:
            return len(prompt_tokens)
        if not self._validate_cache(cache):
            return len(prompt_tokens)
        remaining = request.remaining_tokens
        cached_tokens = request.cached_tokens
        if (
            remaining is None
            or isinstance(cached_tokens, bool)
            or not isinstance(cached_tokens, int)
            or cached_tokens < 0
            or cached_tokens > len(prompt_tokens)
            or len(remaining) != len(prompt_tokens) - cached_tokens
            or remaining != prompt_tokens[cached_tokens:]
        ):
            return len(prompt_tokens)
        observed_offsets, offsets_valid = self._observable_prompt_cache_offsets(cache)
        if (
            not offsets_valid
            or observed_offsets
            and any(offset != cached_tokens for offset in observed_offsets)
        ):
            return len(prompt_tokens)
        if remaining:
            return len(remaining)
        try:
            from mlx_lm.models.cache import can_trim_prompt_cache

            if can_trim_prompt_cache(cache):
                return 1
        except Exception:  # noqa: BLE001 - commit path safely cold-prefills
            pass
        return len(prompt_tokens)

    def _waiting_priority(self, request: Request, now: float) -> bool:
        return (
            request.serve_priority == "background"
            and now - request._arrival_monotonic <= 30.0
        )

    def _select_waiting_request(self) -> tuple[Request, bool] | None:
        """Choose, but do not remove, the next opt-in admission candidate.

        Incompatible requests remain in place and do not accrue deferrals:
        they cannot legally join the live generator. Compatible candidates
        passed over by a grant accrue one deferral. Once the configured bound
        is reached, the oldest forced candidate outranks the cost metric.
        """
        candidates = [
            (index, request)
            for index, request in enumerate(self.waiting)
            if self._request_is_generator_compatible(request)
        ]
        if not candidates:
            return None
        now = time.monotonic()
        priority = min(self._waiting_priority(r, now) for _, r in candidates)
        candidates = [
            pair
            for pair in candidates
            if self._waiting_priority(pair[1], now) == priority
        ]
        max_deferrals = self.config.scheduling_max_deferrals
        forced = [
            pair for pair in candidates if pair[1]._admission_deferrals >= max_deferrals
        ]
        if forced:
            _selected_index, selected = forced[0]
            forced_selection = True
        else:
            _selected_index, selected = min(
                candidates,
                key=lambda pair: (self._validated_prompt_tail_cost(pair[1]), pair[0]),
            )
            forced_selection = False
        return selected, forced_selection

    def _commit_waiting_selection(self, selected: Request, forced: bool) -> None:
        """Commit queue/fairness state after insertion or scoring-only completion."""
        candidates = [
            request
            for request in self.waiting
            if self._request_is_generator_compatible(request)
        ]
        if forced:
            self.num_admission_forced_grants += 1
        for request in candidates:
            if request is selected:
                continue
            request._admission_deferrals += 1
            self.num_admission_deferrals += 1
        selected._admission_deferrals = 0
        self.waiting.remove(selected)

    def _shortest_tail_admission_capacity(self) -> int:
        """Return grants available without creating an internal prompt FIFO."""
        prompt_headroom = max(
            0,
            int(self.config.prefill_batch_size) - len(self._admission_prefill_uids),
        )
        completion_capacity = min(
            self._max_running_sequences(),
            int(self.config.completion_batch_size),
        )
        completion_headroom = max(0, completion_capacity - len(self.running))
        return min(prompt_headroom, completion_headroom)

    def _record_prompt_promotions(self, prompt_responses: Any) -> None:
        for response in prompt_responses or ():
            if getattr(response, "end_of_prompt", False):
                self._admission_prefill_uids.discard(response.uid)

    def _fallback_from_unobservable_prompt_runtime(self) -> None:
        """Disable opt-in ranking when an old runtime hides promotions."""
        if (
            getattr(self.config, "scheduling_policy", "fcfs")
            != "shortest_validated_tail"
            or getattr(self, "_shortest_tail_runtime_supported", None) is False
        ):
            return
        self._shortest_tail_runtime_supported = False
        self._admission_prefill_uids.clear()
        logger.warning(
            "shortest_validated_tail requires prompt-promotion responses; "
            "this mlx-lm runtime returns the legacy flat response shape, "
            "falling back to FCFS"
        )

    def _validate_cache(self, cache: Any) -> bool:
        """
        Validate that a cache object is usable.

        Checks for None references AND shape compatibility.  Restored
        cache entries must have batch_size == 1 (single sequence) so
        they can be merged into the running batch by _merge_caches.
        A shape mismatch here (e.g. batch=2 from a stale entry) would
        cause a concatenation crash inside _merge_caches.

        Args:
            cache: The cache object to validate

        Returns:
            True if cache is valid and usable
        """
        if cache is None:
            return False

        # Check if it's a list of cache layers
        if isinstance(cache, list):
            if len(cache) == 0:
                return False
            # Check each layer
            for layer_cache in cache:
                if layer_cache is None:
                    return False
                # Check if layer has expected structure.
                # Empty RotatingKVCache (keys=None, values=None, offset=0) is
                # valid for sparse global-only MongrelKV pages where SWA layers
                # stay clean.
                if hasattr(layer_cache, "keys") and layer_cache.keys is None:
                    if (
                        hasattr(layer_cache, "max_size")
                        and getattr(layer_cache, "values", None) is None
                        and getattr(layer_cache, "offset", 0) == 0
                    ):
                        continue
                    return False
                if hasattr(layer_cache, "values") and layer_cache.values is None:
                    return False
                # Validate batch dimension == 1 for KVCache layers
                if hasattr(layer_cache, "keys") and layer_cache.keys is not None:
                    if (
                        hasattr(layer_cache.keys, "shape")
                        and layer_cache.keys.shape[0] != 1
                    ):
                        logger.debug(
                            f"Cache layer invalid: keys batch={layer_cache.keys.shape[0]}, expected 1"
                        )
                        return False
                # Validate batch dimension for MambaCache layers
                if hasattr(layer_cache, "cache") and isinstance(
                    layer_cache.cache, list
                ):
                    for arr in layer_cache.cache:
                        if arr is not None and arr.shape[0] != 1:
                            logger.debug(
                                f"Cache layer invalid: mamba batch={arr.shape[0]}, expected 1"
                            )
                            return False

        # Check BatchKVCache structure
        if hasattr(cache, "caches"):
            if cache.caches is None:
                return False
            for c in cache.caches:
                if c is None:
                    return False

        return True

    def _extract_cache_states(self, raw_cache: list[Any]) -> list[dict[str, Any]]:
        """
        Extract actual tensor state from each layer cache.

        This extracts the real KV data using mlx-lm's cache.state property,
        allowing the data to be stored and reconstructed later even after
        the BatchGenerator is recreated.

        Args:
            raw_cache: List of KVCache objects from mlx-lm

        Returns:
            List of dicts with {state: (keys, values), meta_state: (offset,), class_name: str}
        """
        if not raw_cache:
            return []

        extracted = []
        for layer_cache in raw_cache:
            try:
                if hasattr(layer_cache, "state") and hasattr(layer_cache, "meta_state"):
                    state = layer_cache.state  # (keys, values) or more for Mamba
                    meta = layer_cache.meta_state  # (offset,) as strings
                    extracted.append(
                        {
                            "state": state,
                            "meta_state": meta,
                            "class_name": type(layer_cache).__name__,
                            "class_ref": type(layer_cache),
                        }
                    )
            except Exception as e:
                logger.debug(f"Failed to extract state from cache layer: {e}")
                continue

        return extracted if len(extracted) == len(raw_cache) else []

    def _reconstruct_cache_from_states(
        self, extracted_states: list[dict[str, Any]]
    ) -> list[Any] | None:
        """
        Reconstruct cache objects from extracted cache states.

        This is the inverse of _extract_cache_states(). Uses mlx-lm's
        _BaseCache.from_state() to reconstruct any cache type (KVCache,
        MambaCache, etc.) from its state/meta_state.

        Args:
            extracted_states: List of dicts from _extract_cache_states()

        Returns:
            List of cache objects, or None if reconstruction fails
        """
        if not extracted_states:
            return None

        try:
            caches = []
            for layer_state in extracted_states:
                state = layer_state.get("state")
                meta_state = layer_state.get("meta_state")
                cache_cls = layer_state.get("class_ref")
                if state is None:
                    return None

                if cache_cls is not None and hasattr(cache_cls, "from_state"):
                    # BatchKVCache doesn't inherit from KVCache, so
                    # _merge_caches can't handle it. Convert to KVCache
                    # (safe because mid-prefill save is always batch_size=1).
                    from mlx_lm.models.cache import (
                        BatchKVCache as _BatchKVCache,
                    )
                    from mlx_lm.models.cache import (
                        KVCache as _KVCache,
                    )

                    from rapid_mlx.quantized_batch_cache import (
                        QuantizedBatchKVCache as _QuantizedBatchKVCache,
                    )

                    if cache_cls is _QuantizedBatchKVCache:
                        # state = (k_triple, v_triple, offset, left_padding).
                        # Mid-prefill save is always batch_size=1, so dequantize
                        # the quantized triples to a plain bf16 KVCache (#1197).
                        cache = _KVCache()
                        if state[0] is None:
                            # Empty cache: QuantizedBatchKVCache.state returns
                            # (None, None, ...) before its first write. Restore an
                            # empty KVCache rather than dequantizing None.
                            cache.offset = 0
                        else:
                            from rapid_mlx.quantized_batch_cache import (
                                _dequantize,  # pragma: no cover
                            )

                            gs, bits = (
                                (int(meta_state[0]), int(meta_state[1]))
                                if meta_state
                                else (64, 8)
                            )
                            keys = _dequantize(state[0], gs, bits)
                            values = _dequantize(state[1], gs, bits)
                            cache.keys = keys
                            cache.values = values
                            cache.offset = keys.shape[2]
                    elif cache_cls is _BatchKVCache:
                        # BatchKVCache.state = (keys, values, offset, left_padding)
                        keys, values = state[0], state[1]
                        cache = _KVCache()
                        cache.keys = keys
                        cache.values = values
                        cache.offset = keys.shape[2] if hasattr(keys, "shape") else 0
                    elif cache_cls.__name__ == "CacheList":
                        # CacheList.from_state resolves nested class names only
                        # from mlx_lm.models.cache globals. Vendored DeepSeek
                        # pooling caches intentionally do not live there, so
                        # reconstruct the wrapper with an explicit local map.
                        from mlx_lm.models import cache as _mlx_cache
                        from mlx_lm.models.cache import CacheList as _CacheList

                        from rapid_mlx.memory_cache import _vendored_cache_registry

                        vendored = _vendored_cache_registry()
                        if not isinstance(meta_state, tuple) or len(meta_state) != 2:
                            raise ValueError(
                                "CacheList metadata must be a (names, metadata) tuple"
                            )
                        names, nested_meta = meta_state
                        if not (len(state) == len(names) == len(nested_meta)):
                            raise ValueError(
                                "CacheList state/metadata length mismatch: "
                                f"state={len(state)}, names={len(names)}, "
                                f"metadata={len(nested_meta)}"
                            )
                        nested = []
                        for nested_state, name, nested_m in zip(
                            state, names, nested_meta
                        ):
                            nested_cls = getattr(
                                _mlx_cache, name, None
                            ) or vendored.get(name)
                            if nested_cls is None:
                                raise ValueError(f"Unknown nested cache class {name!r}")
                            nested.append(nested_cls.from_state(nested_state, nested_m))
                        cache = _CacheList(*nested)
                    else:
                        cache = cache_cls.from_state(state, meta_state)
                else:
                    # Fallback: try KVCache manual reconstruction
                    from mlx_lm.models.cache import KVCache

                    if len(state) != 2:
                        return None
                    cache = KVCache()
                    cache.keys, cache.values = state
                    cache.offset = (
                        int(meta_state[0])
                        if meta_state
                        else (
                            cache.keys.shape[2] if hasattr(cache.keys, "shape") else 0
                        )
                    )

                caches.append(cache)

            return caches

        except Exception as e:
            logger.info(f"[mid_prefill_cache] reconstruct EXCEPTION: {e}")
            return None

    def _resolve_metal_cap_bytes(self) -> int:
        """Compute the admission-time Metal cap in bytes (cached after first call).

        D-METAL-CAP root cause: ``mx.set_memory_limit`` is documented as
        a *guideline* — MLX will silently grow past the limit while
        system RAM is available. On a 256 GB M3 Ultra with
        ``--gpu-memory-utilization 0.45`` (≈ 115 GB cap) the user saw
        Metal active grow to 179 GB on a single 32k prefill with no
        warning. This helper materializes the same per-device cap the
        BatchedEngine boot path uses for ``mx.set_memory_limit`` so the
        scheduler can enforce it at admission with no race against the
        allocator's leniency window.

        Returns ``0`` when the cap should be considered disabled (the
        SchedulerConfig default ``gpu_memory_utilization=0.0``, an explicit
        context override without an operator memory cap, or a failed Metal
        device probe). Callers MUST treat ``0`` as "do not check" rather
        than "no headroom".
        """
        if self.config.allow_context_overcommit:
            return 0
        from .memory_budget import process_utilization_floor

        floor, generation = process_utilization_floor()
        if (
            self._metal_cap_bytes_resolved
            and generation == self._metal_cap_floor_generation
        ):
            return self._metal_cap_bytes
        self._metal_cap_floor_generation = generation
        cap = 0
        cap_base = 0
        util = float(getattr(self.config, "gpu_memory_utilization", 0.0) or 0.0)
        if util > 0.0:
            # Codex round 2 BLOCKING #2: in multi-model mode the Metal
            # allocator (and ``mx.get_active_memory()``) is process-wide,
            # so once ANY resident engine ratchets the process limit up,
            # this scheduler must enforce at least that utilization too —
            # otherwise its stale lower cap rejects every request the
            # moment another model becomes resident. Never enables a
            # disabled cap (util == 0 stays disabled), never lowers.
            util = max(util, floor)
            try:
                if mx.metal.is_available():
                    info = mx.device_info()
                    base = info.get(
                        "max_recommended_working_set_size",
                        info.get("memory_size", 0),
                    )
                    if base and base > 0:
                        cap = int(base * util)
                        cap_base = int(base)
            except Exception:
                cap = 0
                cap_base = 0
        self._metal_cap_bytes = cap
        self._metal_cap_base_bytes = cap_base
        self._metal_cap_effective_utilization = util
        self._metal_cap_bytes_resolved = True
        return cap

    def _prefix_cache_session_floor_bytes(self) -> int:
        """Agent-session floor for the memory-aware prefix-cache budget.

        One third of the Metal headroom left after the resident weights
        (capped at 4 GiB, see ``memory_cache.session_floor_bytes``). ``0``
        when no Metal cap is configured, so hosts without a cap keep the
        percent-of-available budget unchanged.
        """
        return session_floor_bytes(
            self._resolve_metal_cap_bytes(), self._current_metal_active_bytes()
        )

    def _log_admission_fallback(self, key: str, message: str) -> None:
        """Debug-log a memory-estimator fallback once per scheduler.

        The admission estimators below degrade silently (0 bytes, RSS, an
        fp32 dtype guess) so a rejected or over-admitted request would
        otherwise be undiagnosable even at ``--log-level DEBUG``. Once per
        key keeps per-step callers from flooding DEBUG output. Must be
        called from inside the ``except`` block so ``exc_info`` is attached.
        """
        logged = self.__dict__.setdefault("_admission_fallbacks_logged", set())
        if key in logged:
            return
        logged.add(key)
        logger.debug(message, exc_info=True)

    def _current_metal_active_bytes(self) -> int:
        """Best-effort snapshot of MLX-reported Metal active memory.

        Wrapped in try/except so a non-Metal host (CI, Linux GPU shim,
        unit-test fake) doesn't take down the admission path.
        """
        try:
            return int(mx.get_active_memory())
        except Exception:
            self._log_admission_fallback(
                "metal_active",
                "Metal active-memory probe failed; admission treats MLX "
                "active memory as 0 bytes",
            )
            return 0

    def _current_process_resident_bytes(self) -> int:
        """Best-effort process footprint for unified-memory pressure.

        MLX active memory omits Python objects, token buffers and some Metal
        driver allocations. macOS ``phys_footprint`` is the authoritative
        kernel ledger; RSS is retained as a portable fallback for Linux CI.
        """
        try:
            from .runtime.process_memory import get_phys_footprint

            footprint = get_phys_footprint()
            if footprint > 0:
                return footprint
        except Exception:
            self._log_admission_fallback(
                "phys_footprint",
                "phys_footprint probe failed; falling back to RSS for "
                "process memory pressure",
            )
        try:
            import psutil

            return int(psutil.Process().memory_info().rss)
        except Exception:
            self._log_admission_fallback(
                "process_rss",
                "RSS probe failed; admission treats process footprint as 0 bytes",
            )
            return 0

    def _continuous_mtp_free_bytes(self) -> int:
        """Best-effort live headroom for continuous-MTP cohort admission.

        The router applies its own hard reserve to this value.  Returning zero
        when the platform cap is unavailable is intentionally fail-closed: the
        optional coordinator must not guess that a second target+draft cache
        fits merely because MLX omitted device telemetry.
        """
        cap = self._resolve_metal_cap_bytes()
        if cap <= 0:
            return 0
        resident = max(
            self._current_metal_active_bytes(),
            self._current_process_resident_bytes(),
        )
        return max(0, cap - resident)

    def _active_prefill_token_count(self) -> int:
        """Return the largest final context offset currently prefetched.

        Workspace at a long attention offset can be large even when a prefix
        hit leaves only a tiny suffix. Count cached/all-token history plus the
        remaining segments, not merely the suffix workload.
        """
        bg = getattr(self, "batch_generator", None)
        processing = getattr(bg, "_currently_processing", ()) if bg else ()
        prompt_batch = getattr(bg, "_prompt_batch", None) if bg else None
        prior_tokens = getattr(prompt_batch, "tokens", ()) if prompt_batch else ()
        largest = max(
            (
                len(r.prompt_token_ids)
                for r in getattr(self, "waiting", ())
                if r.sampling_params.prompt_logprobs is not None
            ),
            default=0,
        )
        for index, item in enumerate(processing):
            try:
                already_cached = (
                    len(prior_tokens[index]) if index < len(prior_tokens) else 0
                )
                processed = int(item[1])
                remaining = max(0, int(item[2]) - processed)
                largest = max(largest, already_cached + remaining)
            except (IndexError, TypeError, ValueError):
                continue
        # Requests have not entered ``_currently_processing`` on their first
        # scheduler tick yet. Include queued BatchGenerator segments so the
        # first cold chunk is guarded too.
        queued = getattr(bg, "_unprocessed_sequences", ()) if bg else ()
        for item in queued:
            try:
                largest = max(
                    largest,
                    len(item[4]) + sum(len(seg) for seg in item[1]),
                )
            except (IndexError, TypeError):
                continue
        # mlx-lm may represent a prefix-cache hit as a fresh prompt batch
        # containing only the uncached suffix. In that transition window
        # ``prior_tokens`` therefore understates the resident KV offset. The
        # public Request retains the full model prompt length; use it while a
        # prefill queue is actually active, but never during decode (where it
        # would keep the low cache ceiling armed for the whole completion).
        if processing or queued:
            for request in getattr(self, "running", {}).values():
                try:
                    largest = max(
                        largest,
                        int(request.model_prompt_tokens or request.num_prompt_tokens),
                    )
                except (AttributeError, TypeError, ValueError):
                    continue
        return largest

    def _select_adaptive_prefill_size(
        self, *, context: int | None = None, configured: int | None = None
    ) -> int:
        """Choose a memory-safe size for the next long-prompt chunk.

        The thresholds intentionally start tightening at 70%: the 97k-token
        DeepSeek-V4 repro showed a roughly 50 GB transient gap between steady
        active memory and the prefill peak, so waiting until 90% is too late.
        """
        configured = max(
            1,
            int(getattr(self.config, "prefill_step_size", 2048))
            if configured is None
            else int(configured),
        )
        if not getattr(self.config, "adaptive_prefill", True):
            return configured
        minimum_prompt = max(
            1, int(getattr(self.config, "adaptive_prefill_min_tokens", 32_768))
        )
        if context is None:
            context = self._active_prefill_token_count()
        if context < minimum_prompt:
            return configured
        cap = self._resolve_metal_cap_bytes()
        if cap <= 0:
            return configured
        footprint = max(
            self._current_metal_active_bytes(), self._current_process_resident_bytes()
        )
        ratio = footprint / cap
        floor = max(
            1, int(getattr(self.config, "adaptive_prefill_min_chunk_size", 256))
        )
        if ratio >= 0.88:
            target = 256
        elif ratio >= 0.80:
            target = 512
        elif ratio >= 0.70:
            target = 1024
        else:
            target = configured
        return min(configured, max(floor, target))

    def _apply_adaptive_prefill_size(self) -> int:
        """Apply the selected size to mlx-lm's current and future batches."""
        bg = getattr(self, "batch_generator", None)
        if bg is None:
            return 0
        configured = max(1, int(getattr(self.config, "prefill_step_size", 2048)))
        if not getattr(self.config, "adaptive_prefill", True):
            self._dispatch_prefill_step()
            dispatched = self._bound_prefill_chunk_for_decode(configured)
            bg.prefill_step_size = dispatched
            prompt_batch = getattr(bg, "_prompt_batch", None)
            if prompt_batch is not None:
                prompt_batch.prefill_step_size = dispatched
            self._last_adaptive_prefill_size = configured
            return dispatched
        selected = self._select_adaptive_prefill_size()
        prompt_tokens = self._active_prefill_token_count()
        minimum_prompt = max(
            1, int(getattr(self.config, "adaptive_prefill_min_tokens", 32_768))
        )
        if prompt_tokens >= minimum_prompt:
            # Pressure samples can wobble around a threshold as allocator
            # slabs are materialized and released. Growing the chunk again in
            # the same prefill causes oscillation and can recreate the peak we
            # just avoided. A completed prompt naturally restores configured
            # size on the next decode/idle tick.
            previous = getattr(self, "_last_adaptive_prefill_size", configured)
            selected = min(selected, previous)
            self._adaptive_prefill_protected_chunks += 1
            if selected < configured:
                self._adaptive_prefill_reduced_chunks += 1
        room_step = self._dispatch_prefill_step()
        step = min(selected, room_step) if room_step else selected
        # The memory policy above is sticky within one prefill; the decode
        # and GPU-hold bounds are not, so they are applied to the dispatched
        # size only and never recorded as the memory-selected chunk.
        self._prefill_hold_context = prompt_tokens
        dispatched = min(
            self._bound_prefill_chunk_for_decode(step),
            self._bound_prefill_chunk_for_gpu_hold(
                step, prompt_tokens if prompt_tokens >= minimum_prompt else 0
            ),
        )
        bg.prefill_step_size = dispatched
        prompt_batch = getattr(bg, "_prompt_batch", None)
        if prompt_batch is not None:
            prompt_batch.prefill_step_size = dispatched
        previous = getattr(self, "_last_adaptive_prefill_size", None)
        if previous != selected:
            logger.info(
                "[adaptive_prefill] chunk %s -> %s tokens prompt=%s "
                "metal=%.1fGB rss=%.1fGB cap=%.1fGB",
                previous,
                selected,
                prompt_tokens,
                self._current_metal_active_bytes() / 1e9,
                self._current_process_resident_bytes() / 1e9,
                self._resolve_metal_cap_bytes() / 1e9,
            )
            self._last_adaptive_prefill_size = selected
        return dispatched

    def _prefill_cost_probe(self) -> tuple[int, float] | None:
        """Snapshot mlx-lm's prompt counters before a ``next()`` call."""
        bg: Any = getattr(self, "batch_generator", None)
        try:
            return (
                int(bg._prompt_tokens_counter),
                float(bg._prompt_time_counter),
            )
        except (AttributeError, TypeError, ValueError):
            return None

    def _record_prefill_cost(self, before: tuple[int, float] | None) -> None:
        """Record the seconds-per-row-token cost of the chunk just processed."""
        after = self._prefill_cost_probe()
        if before is None or after is None:
            return
        tokens = after[0] - before[0]
        elapsed = after[1] - before[1]
        # A tiny chunk is dominated by the fixed per-forward cost and would
        # read as an extreme per-token price.
        if tokens < _PREFILL_COST_MIN_TOKENS or elapsed <= 0:
            return
        samples = getattr(self, "_prefill_cost_samples", None)
        if samples is not None:
            samples.append(elapsed / tokens)
        self._prefill_hold_sample = (
            elapsed / tokens,
            int(getattr(self, "_prefill_hold_context", 0)),
        )

    def _next_with_fair_share(self) -> Any:
        """Run one ``next()``, deferring its prompt chunk while decode is owed.

        ``next()`` alternates one decode step with one chunk, which would give
        a writing session a single token per chunk while its neighbours read.
        So a chunk is followed by decode-only calls until the writers have had
        their share of time (see ``fair_share``). mlx-lm returns after its
        decode step when the completion batch is full, so a zero capacity for
        the duration of the call leaves prompt work where it is.
        """
        bg: Any = self.batch_generator
        fair = (getattr(self.config, "decode_stall_target_ms", 0) or 0) > 0
        held = getattr(self, "_prefill_held_for_memory", False)
        if held or (fair and self._defer_prefill_for_decode(bg)):
            capacity = bg.completion_batch_size
            bg.completion_batch_size = 0
            started = time.perf_counter()
            try:
                return bg.next()
            finally:
                self._fair_share.wrote(time.perf_counter() - started)
                # The MTP admission lock may set its own capacity in the call.
                if bg.completion_batch_size == 0:
                    bg.completion_batch_size = capacity
        before = self._prefill_cost_probe()
        result = bg.next()
        after = self._prefill_cost_probe()
        if before is None or after is None:
            return result
        # mlx-lm does not count a prompt's last token, which may be all of it.
        ended = sum(
            bool(getattr(response, "end_of_prompt", False))
            for response in (result[0] if isinstance(result, tuple) else ())
        )
        tokens = after[0] - before[0] + ended
        if tokens > 0:
            writing, reading = self._writing_and_reading(bg)
            self._fair_share.read(
                tokens,
                after[1] - before[1] if after[0] > before[0] else 0.0,
                decode_share(writing, reading) if fair else 0.0,
                ended,
            )
        return result

    def _writing_and_reading(self, bg: Any) -> tuple[int, int]:
        """How many sessions are decoding, and how many have prompt left."""
        return len(getattr(bg, "_generation_batch", ()) or ()), (
            len(self._prefill_memory_rows())
            + len(self._parked_prefill_rows())
            + len(self.waiting)
        )

    def _defer_prefill_for_decode(self, bg: Any) -> bool:
        """Whether this call owes its time to the rows already decoding."""
        if self._fair_share.owed_s <= 0:
            return False
        processing = getattr(bg, "_currently_processing", ()) or ()
        if (
            not len(getattr(bg, "_generation_batch", ()) or ())
            or getattr(bg, "_mtp_vendored_admission_owner", None) is not None
            # A fully read prompt starts decoding in this call; holding it
            # would only delay its first token.
            or any(len(seq[0]) == 1 and len(seq[0][0]) == 1 for seq in processing)
        ):
            self._fair_share.settle()
            return False
        return True

    def _arm_prefill_gpu_hold(self, exc: BaseException) -> None:
        """Turn the GPU-hold bound on once macOS has stopped a long GPU job."""
        if GPU_HOLD_ABORT_SIGNAL not in str(exc).lower() or getattr(
            self, "_prefill_hold_armed", False
        ):
            return
        self._prefill_hold_armed = True
        logger.warning(
            "[prefill_gpu_hold] macOS stopped GPU work that held the device "
            "too long; long-context prompt chunks are now bounded to ~%.0fms",
            getattr(self.config, "prefill_gpu_hold_target_ms", 0) or 0,
        )

    def _bound_prefill_chunk_for_gpu_hold(self, selected: int, context: int) -> int:
        """Halve a long-context chunk until its predicted time nears the target.

        ``context`` is the prompt length of the active prefill, or ``0`` when
        it is below the long-context threshold. The prediction is the cost of
        the last timed chunk, scaled up when that chunk belonged to a shorter
        prompt: attention cost grows with the context a chunk attends to, so
        a sample from a short request understates a long one. Halving keeps
        every multiple of ``selected`` a chunk boundary.
        """
        target_ms = getattr(self.config, "prefill_gpu_hold_target_ms", 0) or 0
        floor = max(
            1, int(getattr(self.config, "adaptive_prefill_min_chunk_size", 256))
        )
        armed = getattr(self, "_prefill_hold_armed", False)
        if not armed or target_ms <= 0 or context <= 0 or selected <= floor:
            self._prefill_hold_chunk_size = None
            return selected
        bg = getattr(self, "batch_generator", None)
        processing = getattr(bg, "_currently_processing", ()) or ()
        sample = getattr(self, "_prefill_hold_sample", None)
        if sample is None:
            allowed = float(_PREFILL_HOLD_COLD_CHUNK_TOKENS)
        else:
            cost, sampled_context = sample
            cost *= max(1.0, context / max(1, sampled_context))
            rows = len(processing)
            queued = getattr(bg, "_unprocessed_sequences", ()) or ()
            if queued:
                slots = max(0, int(getattr(bg, "prefill_batch_size", 1)) - rows)
                rows += min(len(queued), slots)
            allowed = (target_ms / 1000.0) / (cost * max(1, rows))
        bounded = selected
        # Exact halves only, so every size stays a divisor of ``selected``.
        while bounded > allowed and bounded % 2 == 0 and bounded // 2 >= floor:
            bounded //= 2
        size = bounded
        # A chunk that grows back mid-prompt must not step over a multiple of
        # ``selected``; stop at the nearest one, as the decode bound does.
        for item in processing:
            try:
                bounded = min(bounded, selected - int(item[1]) % selected)
            except (IndexError, TypeError, ValueError):
                continue
        if size != getattr(self, "_prefill_hold_chunk_size", None):
            logger.info(
                "[prefill_gpu_hold] chunk %d -> %d tokens prompt=%d target=%.0fms",
                selected,
                size,
                context,
                target_ms,
            )
            self._prefill_hold_chunk_size = size
        return bounded

    def _bound_prefill_chunk_for_decode(
        self, selected: int, *, extra_rows: int = 0
    ) -> int:
        """Cap the next prompt chunk so a decoding neighbour is not stalled.

        ``selected`` is the chunk the memory policy would dispatch. While a
        row is decoding, the chunk is sized so that its predicted time, at the
        slowest recently observed per-row-token cost, stays near
        ``decode_stall_target_ms``. Each sample amortizes the fixed
        per-forward cost over its chunk, so the bound settles at the chunk
        whose whole forward meets the target rather than collapsing. Chunks
        still end on the ``selected`` grid, so recurrent-state checkpoints
        land where an unbounded prefill would put them.
        """
        target_ms = getattr(self.config, "decode_stall_target_ms", 0) or 0
        bg = getattr(self, "batch_generator", None)
        if target_ms <= 0 or bg is None:
            return selected
        try:
            decoding = len(getattr(bg, "_generation_batch", ()) or ())
        except TypeError:
            decoding = 0
        processing = getattr(bg, "_currently_processing", ()) or ()
        queued = getattr(bg, "_unprocessed_sequences", ()) or ()
        rows = len(processing)
        if queued:
            slots = max(0, int(getattr(bg, "prefill_batch_size", 1)) - rows)
            rows += min(len(queued), slots)
        rows += extra_rows
        if decoding <= 0 or rows <= 0:
            if getattr(self, "_decode_stall_chunk_size", None) is not None:
                logger.info("[decode_stall] prefill chunk bound released")
                self._decode_stall_chunk_size = None
            return selected
        samples = getattr(self, "_prefill_cost_samples", None)
        if samples:
            row_tokens = (target_ms / 1000.0) / max(samples)
        else:
            row_tokens = _PREFILL_COST_COLD_ROW_TOKENS
        floor = max(1, int(getattr(self.config, "decode_stall_min_chunk_size", 64)))
        per_row = int(min(float(selected), row_tokens / rows))
        # Whole quantized-matmul tiles: a partial tile costs a full one.
        per_row -= per_row % _PREFILL_TILE_ROWS
        bounded = min(selected, max(floor, per_row))
        # One chunk size serves every row, so it stops at the nearest grid
        # position of any row: no row steps over one of its own, and each
        # still ends a chunk on every multiple of ``selected``.
        # A row admitted from the queue in this dispatch starts at 0, a whole
        # ``selected`` from its first grid position, so it needs no entry.
        for item in processing:
            try:
                to_grid = selected - int(item[1]) % selected
            except (IndexError, TypeError, ValueError):
                continue
            bounded = min(bounded, to_grid)
        if bounded < selected:
            self._decode_stall_bounded_chunks = (
                getattr(self, "_decode_stall_bounded_chunks", 0) + 1
            )
        if getattr(self, "_decode_stall_chunk_size", None) is None:
            logger.info(
                "[decode_stall] bounding prefill chunk to ~%d tokens "
                "(target=%.0fms decoding=%d prefilling=%d)",
                bounded,
                target_ms,
                decoding,
                rows,
            )
        self._decode_stall_chunk_size = bounded
        return bounded

    def _infer_kv_dtype_bytes(self, model_config: Any) -> int:
        """Best-effort KV-cache dtype-bytes inference.

        Codex round 5 BLOCKING #2: returns the size in bytes of the
        KV-cache element dtype. Falls back to ``4`` (fp32) ONLY when the
        dtype genuinely cannot be determined — over-estimating is the
        safe direction for a TRULY unknown dtype (admission rejects a
        borderline request rather than letting it slip past the cap).

        Reads the element dtype from, in priority order:
          1. ``dtype`` — the MODERN HuggingFace/transformers key.
             ``torch_dtype`` was renamed to ``dtype`` upstream, so newer
             configs (e.g. Gemma 4) carry ONLY ``dtype``.
          2. ``torch_dtype`` — the legacy key, still emitted by older
             configs.
          3. The same two keys on a nested ``text_config`` — multimodal
             configs (Gemma 4, Qwen-VL) nest the language-model config
             there and may leave the top level without a usable dtype.

        Why this matters (gemma4-on-18GB false-rejection bug): reading
        ONLY ``torch_dtype`` meant a config that uses the modern
        ``dtype`` key fell through to the fp32 fallback, DOUBLING the
        projected KV (bf16 2 B/elem mis-read as fp32 4 B/elem) and
        rejecting at admission a request whose real usage fits under the
        cap. An MLX fp16/bf16 model's KV cache is 2 bytes/elem; fp32 KV
        is not a real MLX deployment, so the fallback should be the rare
        last resort, not the default for every modern config.

        Quantized KV-cache deployments are not auto-detected — the
        operator-tuned ``metal_cap_kv_bytes_per_token`` knob is the
        right escape hatch for those.
        """
        try:
            return kv_dtype_bytes(model_config)
        except Exception:
            self._log_admission_fallback(
                "kv_dtype",
                "KV dtype inference from the model config failed; assuming "
                "fp32 (4 bytes) for KV admission estimates",
            )
            return 4

    def _resolve_kv_bytes_per_token(self) -> int:
        """Compute the per-token KV-cache size (cached after first call).

        Codex round 4 BLOCKING #1+#2 closure: the operator-tuned
        ``metal_cap_kv_bytes_per_token`` is still honored when
        explicitly set, but when it is 0 (default) we auto-derive a
        conservative estimate from the model config so the projection-
        based admission gate works OUT OF THE BOX without operators
        having to thread a per-model knob. Pre-fix, defaulting to 0
        meant the projection branch was effectively dead code unless
        operators set the field — which contradicted the PR's claim
        to fix the "currently below cap, one large prefill allocates
        past cap" failure mode by default.

        Auto-derivation formula (uniform baseline):
            ``2 (K + V) × num_layers × num_kv_heads × head_dim × dtype_bytes``

        ``dtype_bytes=2`` (fp16) is the conservative default for the
        dominant case; 8-bit / 4-bit KV-cache deployments OVER-estimate,
        which is the safe direction (a 4-bit user pays the price of an
        admission rejection at half the actual cap headroom — still
        better than the D-METAL-CAP cliff). Operators on quantized-KV
        deployments can pin a tighter value via the SchedulerConfig field
        to recover precision.

        Architecture-aware refinement (``kv_estimation``): the uniform
        formula counts EVERY layer as a full-growth attention layer,
        which over-estimates the per-token figure by up to ~2× for the
        hybrid architectures we ship — sliding-window layers (GPT-OSS,
        Gemma-4 local) are window-bounded, KV-sharing borrower layers
        (Gemma-4 ``num_kv_shared_layers``) allocate nothing, and
        recurrent / linear-attention layers (Qwen3.5 GatedDeltaNet)
        carry a fixed state. Once the uniform figure is computed we
        route it through :func:`kv_estimation.estimate_kv_footprint`,
        which decomposes the real footprint into THREE terms that the
        admission projection recombines per request:

          1. per-token GROWTH bytes — the full-attention layers only;
             the one term that scales linearly and unbounded with
             ``prompt + max_tokens``.
          2. a per-request SLIDING term — the sliding-window layers,
             charged as ``sliding_slot_bytes ×
             rotating_cache_slots(window, tokens)``. This is
             request-dependent and SUBLINEAR: it grows in ``step``
             blocks up to the window, then stays flat, so short
             requests are not charged the whole window. Cached here as
             ``_kv_sliding_slot_bytes`` / ``_kv_sliding_window`` and
             applied in :meth:`_estimate_request_kv_bytes`.
          3. a per-sequence FIXED baseline — recurrent /
             linear-attention state ONLY (a constant that does not grow
             with sequence length). Note: window buffers are NOT in the
             baseline; they live in term 2.

        The estimator is over-estimate-safe: a dense model or an
        unknown/stub config that exposes no ``layer_types`` /
        ``num_kv_shared_layers`` yields a BYTE-IDENTICAL uniform result
        (per-token unchanged, sliding + baseline both 0), so only
        recognized hybrids get the smaller, accurate number and the
        D-METAL-CAP OOM cliff is never re-introduced.

        Falls back to live config/args geometry when config-based resolution
        yields no per-token growth. Returns ``0`` when neither source has
        usable integer dimensions (e.g. a unit-test ``MagicMock`` model).
        """
        if self._kv_bytes_per_token_resolved:
            return self._kv_bytes_per_token
        # Operator override wins — it short-circuits ALL architecture-aware
        # refinement, so the fixed baseline and the sliding term are both zero
        # (the operator's flat per-token figure is the whole projection).
        configured = int(getattr(self.config, "metal_cap_kv_bytes_per_token", 0) or 0)
        if configured > 0:
            self._kv_bytes_per_token = configured
            self._kv_fixed_baseline_bytes = 0
            self._kv_sliding_slot_bytes = 0
            self._kv_sliding_window = 0
            self._kv_bytes_per_token_resolved = True
            return configured
        # Auto-derive directly from model.config. Defensive
        # ``isinstance(..., int)`` filtering keeps a MagicMock model from
        # returning mock objects that produce a phantom positive
        # estimate. Pre-fix this was a real surprise during testing:
        # ``int(MagicMock())`` coerces to ``1``, so a stub model
        # yielded a 4-byte-per-token estimate that turned every
        # unit-test admission into a projection rejection. Requiring
        # ints filters that path.
        per_tok = 0
        fixed_baseline = 0
        sliding_slot_bytes = 0
        sliding_window = 0
        try:
            loop_config = getattr(self.model, "_loop_cache_config", None)
            model_config = (
                loop_config
                if isinstance(loop_config, dict)
                else getattr(self.model, "config", None)
            )
            if getattr(self, "_mllm_context_accounting", False):
                model_config = None
            if model_config is not None:
                estimate = footprint_from_config(model_config)
                if estimate is not None:
                    per_tok = estimate.per_token_growth_bytes
                    fixed_baseline = estimate.fixed_baseline_bytes
                    sliding_slot_bytes = estimate.sliding_slot_bytes
                    sliding_window = estimate.sliding_window
            if per_tok == 0:
                fallback = self._footprint_from_model_dims()
                if fallback is not None:
                    per_tok = fallback.per_token_growth_bytes
                    fixed_baseline = fallback.fixed_baseline_bytes
                    sliding_slot_bytes = fallback.sliding_slot_bytes
                    sliding_window = fallback.sliding_window
        except Exception as e:
            logger.debug(
                "[D-METAL-CAP] failed to auto-derive kv_bytes_per_token "
                "from model.config (%s); admission projection will use "
                "0 — operator can set "
                "SchedulerConfig.metal_cap_kv_bytes_per_token explicitly",
                e,
            )
            per_tok = 0
            fixed_baseline = 0
            sliding_slot_bytes = 0
            sliding_window = 0
        self._kv_sliding_slot_bytes = sliding_slot_bytes
        self._kv_sliding_window = sliding_window
        self._kv_bytes_per_token = per_tok
        self._kv_fixed_baseline_bytes = fixed_baseline
        self._kv_bytes_per_token_resolved = True
        return per_tok

    def _footprint_from_model_dims(self) -> KVFootprintEstimate | None:
        """Architecture-aware footprint from live config/args, text tower first."""
        if getattr(self, "_mllm_context_accounting", False):
            return footprint_from_model(self.model)
        for holder in (
            getattr(self.model, "config", None),
            getattr(self.model, "args", None),
        ):
            estimate = footprint_from_config(holder)
            if estimate is not None:
                return estimate
        return None

    def _resolve_kv_fixed_baseline_bytes(self) -> int:
        """Per-sequence FIXED KV baseline (bytes) for hybrid architectures.

        Companion to :meth:`_resolve_kv_bytes_per_token`: the token-independent
        footprint an architecture-aware hybrid allocates ONCE per sequence (not
        per token) — the fixed recurrent state of each sizeable recurrent
        (GatedDeltaNet) layer. Sliding-window buffers are NOT here: they are
        request-dependent and charged via the sliding slot term in
        ``_estimate_request_kv_bytes``. ``0`` for dense models, for the uniform
        fallback, and under the operator override — so the projection stays
        byte-identical wherever the baseline is not populated. Resolution and
        caching happen inside ``_resolve_kv_bytes_per_token`` (all terms are
        computed from the same estimate), so we drive it first, then read the
        cached baseline.
        """
        self._resolve_kv_bytes_per_token()
        return self._kv_fixed_baseline_bytes

    def projected_memory_max_context(
        self, native_context: int | None = None
    ) -> int | None:
        """Stable served ceiling based on idle residency, excluding live KV.

        Cache by native window, utilization and monotonic idle residency.
        Concurrent requests and prefix caches never change the resident floor.
        """
        try:
            # Prefer the scheduler's OWN resolved footprint terms so the
            # advertised ceiling uses the same terms as admission, including
            # the operator's metal_cap_kv_bytes_per_token override.
            per_tok = self._resolve_kv_bytes_per_token()
            fixed_baseline = self._resolve_kv_fixed_baseline_bytes()
            sliding_slot_bytes = self._kv_sliding_slot_bytes
            sliding_window = self._kv_sliding_window
            if per_tok <= 0 and fixed_baseline <= 0 and sliding_slot_bytes <= 0:
                # Legacy or synthetic schedulers may not have cached terms;
                # resolve their config/args through the shared estimator.
                estimate = self._footprint_from_model_dims()
                if estimate is None:
                    return None
                per_tok = estimate.per_token_growth_bytes
                fixed_baseline = estimate.fixed_baseline_bytes
                sliding_slot_bytes = estimate.sliding_slot_bytes
                sliding_window = estimate.sliding_window
                if per_tok <= 0 and fixed_baseline <= 0 and sliding_slot_bytes <= 0:
                    return None

            util = float(getattr(self.config, "gpu_memory_utilization", 0.0) or 0.0)
            from .memory_budget import process_utilization_floor

            floor, _ = process_utilization_floor()
            util = max(util, floor) if util > 0 else 0.90
            resident = getattr(self, "_model_weights_bytes", None)
            observed = getattr(self, "_steady_resident_bytes", None)
            if observed is not None:
                resident = observed if resident is None else max(resident, observed)
            key = (native_context, util, resident)
            cached: tuple[tuple[int | None, float, int | None], int | None] | None = (
                getattr(self, "_memory_context_cache", None)
            )
            if cached is not None and cached[0] == key:
                return cached[1]
            self._memory_context_cache = (key, None)
            if resident is None or not mx.metal.is_available():
                return None
            info = mx.device_info()
            base = int(
                info.get("max_recommended_working_set_size", info.get("memory_size", 0))
                or 0
            )
            if base <= 0:
                return None
            estimate = KVFootprintEstimate(
                per_tok, fixed_baseline, sliding_slot_bytes, sliding_window
            )
            fit = (
                self._prefill_memory_context
                if getattr(self, "_mllm_context_accounting", False)
                else memory_fit_context
            )
            value = fit(estimate, int(base * util) - resident, native_context)
            self._memory_context_cache = (key, value)
            return value
        except Exception:  # noqa: BLE001
            # Never let a memory-probe failure break the models endpoint.
            return None

    def memory_context_ceiling(self, native_context: int | None = None) -> int | None:
        """Return a steady-state window only when admission enforces the cap."""
        if self._resolve_metal_cap_bytes() <= 0:
            return None
        return self.projected_memory_max_context(native_context)

    def _estimate_request_kv_bytes(
        self, request: Request, *, model_prompt: bool = False
    ) -> int:
        """Project KV-cache memory the new request would consume.

        With ``T = num_prompt_tokens + max_tokens`` this returns::

            fixed_baseline
              + per_token_growth * T
              + sliding_slot_bytes * rotating_cache_slots(sliding_window, T)

        (auto-derived from model config or operator-overridden via
        ``metal_cap_kv_bytes_per_token``). Used by the admission gate to reject
        prefill requests that would push Metal active PAST the cap before the
        allocation happens (codex round 3 BLOCKING #1 + round 4 BLOCKING #1+#2 +
        round 9/10/11).

        The three terms model the three footprint shapes:

        * ``per_token_growth`` — the unbounded full-attention layers, growing
          with every token → multiplied by ``T``.
        * ``sliding_slot_bytes`` — the window-bounded sliding layers. Their
          buffer grows SUBLINEARLY (up to a rotating window, then flat), so we
          multiply the per-slot bytes by ``rotating_cache_slots(window, T)`` — an
          over-count-safe upper bound of the real ``RotatingKVCache`` allocation
          that rises with ``T`` and caps at the full window. Charging per request
          (not a flat whole-window baseline) stops a SHORT request from being
          over-charged the whole buffer and spuriously rejected (codex round 11
          BLOCKING #1), while a long request still reserves the full window.
        * ``fixed_baseline`` — the token-independent recurrent state.

        For a dense model the last two terms are 0 and this reduces to the
        historical ``per_tok × T`` — byte-identical. The sum is always >= the
        true architecture-aware footprint of the counted layers, so the gate can
        only over-estimate, never under-count.

        Conservative by design: we count both the prompt and the
        full ``max_tokens`` budget (rather than the much smaller
        first-step prefill), so the gate errs toward rejecting a
        borderline request rather than letting it slip through and
        grow past the cap mid-generation.
        """
        per_tok = self._resolve_kv_bytes_per_token()
        fixed_baseline = self._resolve_kv_fixed_baseline_bytes()
        sliding_slot_bytes = self._kv_sliding_slot_bytes
        sliding_window = self._kv_sliding_window
        if per_tok <= 0 and fixed_baseline <= 0 and sliding_slot_bytes <= 0:
            return 0
        # ``num_prompt_tokens`` is populated by either the route layer
        # (when prompt_token_ids was supplied) or zero at this point
        # (tokenization runs AFTER admission). Fall back to the length
        # of the raw prompt as a best-effort proxy in the zero case so
        # the cap still bites on a 32k-string prompt that has not been
        # tokenized yet.
        # Promotion runs after prompt compression; admission runs before it.
        # Keep logical usage intact while reserving only physical model KV.
        prompt_tokens = (
            _prompt_len(request)
            if model_prompt
            else int(getattr(request, "num_prompt_tokens", 0) or 0)
        )
        if prompt_tokens <= 0:
            raw_prompt = getattr(request, "prompt_token_ids", None)
            if raw_prompt is not None:
                prompt_tokens = len(raw_prompt)
            else:
                raw = getattr(request, "prompt", "")
                # Codex round 6 HIGH #1: ``len(str)`` counts Python
                # code points, NOT tokenizer tokens. For ASCII English
                # this OVER-estimates (3–5 chars/token typical), but
                # adversarial inputs can UNDER-estimate:
                # - byte-fallback BPE turns a single code point like
                #   ``💀`` (1 char, 4 UTF-8 bytes) into 4 byte tokens
                # - sentencepiece on rare CJK glyphs can emit 2+
                #   tokens per code point
                # Both reintroduce the D-METAL-CAP under-estimate path
                # codex flagged. The byte-length of the UTF-8 encoding
                # is a strict upper bound for every byte-level
                # tokenizer (one byte ≥ one byte token) and a safe
                # ceiling for SentencePiece (worst-case 1 byte → 1
                # token). Lists and tuples we already trust as token
                # IDs.
                if isinstance(raw, str):
                    try:
                        prompt_tokens = len(raw.encode("utf-8"))
                    except (UnicodeError, AttributeError):
                        prompt_tokens = len(raw)
                elif isinstance(raw, (list, tuple, bytes, bytearray)):
                    prompt_tokens = len(raw)
        if request.mongrel_kv is not None:
            from .mongrelkv import prepared_mongrel_kv_injected_tokens

            prompt_tokens += prepared_mongrel_kv_injected_tokens(request.mongrel_kv)
        max_tokens = int(
            getattr(getattr(request, "sampling_params", None), "max_tokens", 0) or 0
        )
        tokens = prompt_tokens + max_tokens
        # Sliding-window term: per-slot bytes × the request's slot count, an
        # over-count-safe upper bound of the real RotatingKVCache allocation that
        # grows with ``tokens`` up to the full window and then caps (0 when there
        # is no window-bounded sliding layer). Charged per request so a short
        # request is not over-charged the whole window.
        sliding_bytes = 0
        if sliding_slot_bytes > 0 and sliding_window > 0:
            sliding_bytes = sliding_slot_bytes * rotating_cache_slots(
                sliding_window, tokens
            )
        # Fixed baseline (recurrent state) charged once, plus the unbounded
        # per-token growth of the full-attention layers over the projected token
        # budget, plus the request-dependent sliding term. For a dense model the
        # baseline and sliding term are 0, so this is byte-identical to the
        # historical ``per_tok × tokens``.
        return fixed_baseline + per_tok * tokens + sliding_bytes

    # #2858 preflight: nominal short-request size used ONLY to make the
    # failure message's "needs approximately" figure honest (weights plus
    # room for one classification-style request). It does NOT gate the
    # pass/fail decision — that is ``active >= cap`` alone, so a config
    # that genuinely serves short requests today is never refused.
    PREFLIGHT_NOMINAL_TOKENS = 1024

    def preflight_metal_admission(self) -> None:
        """Fail startup when the Metal cap can never admit ANY request.

        #2858 acceptance criterion: a model must not be reported healthy
        while every request deterministically returns HTTP 503 because the
        configured cap is below the model's resident footprint. This runs
        once at engine startup — after the weights are materialized and the
        Metal limits are set, before the engine loop starts.

        The failure condition is EXACTLY "no valid request can ever
        admit": ``active + smallest-request KV >= cap``, where the
        smallest valid request is one prompt token plus one generated
        token (its fixed baseline, two tokens of per-token growth, and
        the minimum sliding-window slot allocation). Codex round 1
        BLOCKING #1 established that gating on a NOMINAL 1024-token
        request over-refuses memory-tight configs that genuinely serve
        short requests; codex round 2 BLOCKING #1 established that
        ``active >= cap`` alone under-refuses configs with positive but
        insufficient room for even the smallest KV allocation. The
        minimum-request bound is the fixed point of both: any config it
        refuses rejects EVERY request in ``_enforce_metal_cap_at_admission``
        (which projects at least this much KV for any request), and any
        config it admits can serve at least a one-token exchange. The
        nominal ``PREFLIGHT_NOMINAL_TOKENS`` figure is still computed,
        but only for the error message's "needs approximately" number.

        Before concluding impossibility the allocator cache is cleared and
        active re-measured (codex round 1 BLOCKING #4): ``active`` at load
        time includes reclaimable allocator-cache pages and transient KV
        from other resident models' in-flight traffic. The cache clear
        removes the reclaimable share; genuinely resident weights that
        still exceed the cap after that are a deterministic wedge. A
        dynamic ``/v1/models/load`` that fails here while other models are
        busy is retryable by the caller once traffic drains — the error
        message says so when the budget knob is exhausted.

        No-op when the cap is disabled (``gpu_memory_utilization=0``), the
        Metal probe failed, or active memory reads 0 (non-Metal CI hosts
        and unit-test stubs) — identical guard conditions to the admission
        gate itself.
        """
        cap = self._resolve_metal_cap_bytes()
        if cap <= 0:
            return
        active = self._current_metal_active_bytes()
        if active <= 0:
            return

        if getattr(self, "_mllm_context_accounting", False):
            # The shared MLLM owner can retain loaded weights/allocations
            # outside the text wrapper. Sample before any request or APC KV.
            self._steady_resident_bytes = max(self._model_weights_bytes or 0, active)

        def _request_kv_bytes(tokens: int) -> int:
            per_tok = self._resolve_kv_bytes_per_token()
            fixed_baseline = self._resolve_kv_fixed_baseline_bytes()
            sliding_bytes = 0
            if self._kv_sliding_slot_bytes > 0 and self._kv_sliding_window > 0:
                sliding_bytes = self._kv_sliding_slot_bytes * rotating_cache_slots(
                    self._kv_sliding_window, tokens
                )
            return fixed_baseline + per_tok * tokens + sliding_bytes

        # Smallest valid request: one prompt token + one generated token.
        # ``_estimate_request_kv_bytes`` projects at least this much for
        # ANY request, so admission is impossible iff this cannot fit.
        smallest_kv = _request_kv_bytes(2)
        if active + smallest_kv >= cap:
            # Give reclaimable allocator-cache pages back before declaring
            # the configuration impossible — post-load ``active`` routinely
            # carries cache the allocator would drop under pressure anyway.
            try:
                mx.clear_cache()
            except Exception:
                self._log_admission_fallback(
                    "preflight_clear_cache",
                    "mx.clear_cache() failed during Metal admission preflight; "
                    "re-reading active memory without releasing allocator cache",
                )
            active = self._current_metal_active_bytes()
        if active + smallest_kv < cap:
            return
        min_kv = _request_kv_bytes(self.PREFLIGHT_NOMINAL_TOKENS)
        required = active + min_kv

        from .memory_budget import MetalPreflightError, format_preflight_error

        util = self._metal_cap_effective_utilization
        message = format_preflight_error(
            required_bytes=required,
            active_bytes=active,
            min_kv_bytes=min_kv,
            cap_bytes=cap,
            utilization=util,
            device_budget_bytes=self._metal_cap_base_bytes or cap,
        )
        logger.error("[D-METAL-CAP preflight] %s", message)
        raise MetalPreflightError(message)

    def _sum_in_flight_kv_bytes(self) -> int:
        """Sum projected KV reservations of WAITING-only requests.

        Codex round 5 BLOCKING #1: ``mx.get_active_memory()`` only
        reflects the allocator AT THE INSTANT we read it — admitted
        requests that have not yet been picked up by the BatchGenerator
        contribute 0 to ``active`` even though they will allocate KV
        on their first step. Without including their reservations,
        a burst of concurrent admits each individually under cap will
        STACK and blow the cap collectively (the multi-client repro
        path).

        Codex round 6 BLOCKING #3: critically, we must EXCLUDE
        ``self.running`` requests — their KV has already been
        allocated by the BatchGenerator and is therefore already
        counted in ``mx.get_active_memory()``. Including them would
        double-count and reject all new admits after even ONE
        in-flight large request, when real Metal headroom is fine.
        Only ``self.waiting`` (admitted but never stepped) contains
        reservations not yet visible in ``active``.

        Cheap: dict iteration + arithmetic only — no Metal device
        probe, no lock acquisition (the caller already holds the
        scheduler lock).
        """
        per_tok = self._resolve_kv_bytes_per_token()
        fixed_baseline = self._resolve_kv_fixed_baseline_bytes()
        sliding_slot_bytes = self._kv_sliding_slot_bytes
        # Cheap short-circuit only: a hybrid with all-sliding layers has zero
        # per-token growth and zero fixed baseline but a real per-request sliding
        # term, so ALL THREE must be 0 (dense MagicMock / no config) to skip. The
        # per-request charge itself — including the sliding term once per waiting
        # request — is computed by ``_estimate_request_kv_bytes`` in the loop
        # below, NOT here, so no term is ever dropped from the aggregate.
        if per_tok <= 0 and fixed_baseline <= 0 and sliding_slot_bytes <= 0:
            return 0
        try:
            waiting = self.waiting
        except AttributeError:
            return 0
        total = 0
        for req in waiting:
            # ``_estimate_request_kv_bytes`` returns the full per-request
            # projection (baseline + per_tok × tokens + sliding term) — each
            # waiting sequence allocates its own buffers.
            total += self._estimate_request_kv_bytes(req)
        return int(total)

    def _plan_prefix_takeover(
        self, request: Request, active: int, cap: int, projected_kv: int
    ) -> bool:
        """Admit an over-projection request by moving its cached prefix to it.

        The projection charges the whole prompt as new KV on top of ``active``,
        which already holds the stored prefix. A normal hit clones that entry,
        so the prefix would exist twice. When the request instead takes the
        entry over, the matched tokens allocate nothing new and only the
        uncached suffix and the output grow, which is what is checked against
        the cap here. The fixed and sliding terms stay charged in full. The
        entry is re-stored when the request stores its own state.

        Only planned for a request that is alone and goes straight to the
        normal prefix lookup. With other work queued or running, an entry
        pinned on a waiting request could no longer yield to it, and a request
        that skips the lookup (prompt logprobs, prompt compression) would
        leave the entry resident next to a full prefill.

        The match is advisory: if the entry is gone by fetch time the request
        prefills in full under the prefill cohort gate.
        """
        cache = self.memory_aware_cache
        tokens = request.prompt_token_ids
        if cache is None or not tokens or active >= cap:
            return False
        if (
            self.has_requests()
            or request.mongrel_kv is not None
            or request.sampling_params.prompt_logprobs is not None
            or self.config.pflash_config.mode != "off"
        ):
            return False
        try:
            probe = cache.probe(list(tokens))
        except Exception:
            logger.debug("[D-METAL-CAP] prefix probe failed", exc_info=True)
            return False
        matched = getattr(probe, "matched_tokens", 0)
        if getattr(probe, "takeable", False) is not True or not isinstance(
            matched, int
        ):
            return False
        covered = self._resolve_kv_bytes_per_token() * min(matched, len(tokens))
        if covered <= 0 or active + max(0, projected_kv - covered) >= cap:
            return False
        request.take_prefix_entry = True
        logger.info(
            "[D-METAL-CAP-takeover] request=%s resumes from its cached prefix "
            "(%d tokens) without a copy instead of evicting it",
            str(getattr(request, "request_id", ""))[:12],
            matched,
        )
        return True

    def _enforce_metal_cap_at_admission(self, request: Request) -> None:
        """D-METAL-CAP: reject the request if Metal active exceeds the cap.

        Runs after the concurrent-requests cap and before prefix-cache lookup
        or streaming. Resolve exact prompt tokens when the cap is enabled so
        a byte-length upper bound cannot reject valid long prompts. Waiting
        reservations are charged only by the prefill cohort promotion gate;
        this gate still rejects already-over-cap or individually non-fitting
        work after bounded reclamation.

        Two-stage check (codex round 3 BLOCKING #1 closure):
        1. Cheap path — ``active >= cap`` rejects when the allocator
           is ALREADY over budget. This is the original guard and
           covers sustained over-cap storms.
        2. Projection path — when
           ``metal_cap_kv_bytes_per_token > 0`` and the
           ``active + projected_kv >= cap``, reject the request
           BEFORE its prefill grows active past the cap. Without this
           leg, a single large 32k-prefill admitted while current
           active sits at e.g. 60% of cap could allocate the
           remaining 70% and still slip through (the documented
           D-METAL-CAP failure mode the bug repro hit).

        Behavior on cap violation:
        - Increment ``num_metal_cap_violations`` counter (exposed via
          /metrics).
        - Log a single WARNING the first time the cap trips in this
          process — subsequent violations rely on the Prometheus
          counter to keep the log readable on a sustained over-cap
          storm (#D-METAL-CAP repro showed thousands of attempted
          admits within a single minute).
        - Raise ``BackpressureError`` so the existing route plumbing
          translates the failure to HTTP 503 with Retry-After.

        No-op when ``gpu_memory_utilization`` is 0 (default) or the
        Metal device probe failed — preserves the engine_core
        soft-pressure check as the only line of defence on those
        configurations (back-compat).
        """
        cap = self._resolve_metal_cap_bytes()
        if cap <= 0:
            return
        active = self._current_metal_active_bytes()
        # Resolve actual tokens before projecting: the UTF-8 upper bound can
        # falsely reject a valid long prompt once live model geometry resolves.
        if request.prompt_token_ids is None:
            request.prompt_token_ids = (
                self._encode_prompt_string(request.prompt)
                if isinstance(request.prompt, str)
                else list(request.prompt)
            )
            request.num_prompt_tokens = len(request.prompt_token_ids)
        projected_kv = self._estimate_request_kv_bytes(request)
        # Waiting work owns no allocations. Its reservations belong only to
        # the selected prefill cohort, otherwise a fitting burst gets 503s
        # before the scheduler has a chance to queue it.
        reserved_kv = 0
        # Preserve rejection when already over cap or this request's own KV
        # cannot coexist with the current allocator state.
        if active < cap and (active + reserved_kv + projected_kv) < cap:
            self.observe_idle_resident_floor(active)
            return

        # Over the cap: first return memory nothing references any more. A
        # cache caught in a reference cycle stays resident until a full
        # cyclic collection, which the server's raised GC thresholds make
        # rare — #4108 wedged an idle server with an empty prefix cache at
        # 37 GB this way. Collecting is non-destructive, so it runs before
        # the warm prefix cache is evicted. It is limited to the cases where
        # garbage can be the cause and the pause costs nobody much: active
        # memory itself at the cap, or no request in flight. An ordinary
        # projection/reservation rejection under load never pauses the
        # step loop for a full collection.
        if (active >= cap or not self.requests) and self._reclaim_unreachable_metal():
            active = self._current_metal_active_bytes()
            if active < cap and (active + reserved_kv + projected_kv) < cap:
                self.observe_idle_resident_floor(active)
                return

        # Before evicting: the entry this request would resume from is often
        # the LRU victim, and dropping it turns a seconds-long cache hit into
        # a full re-prefill of the same tokens. Hand it to the request instead.
        if self._plan_prefix_takeover(request, active, cap, projected_kv):
            self.observe_idle_resident_floor(active)
            return

        # The memory-aware prefix cache holds finished requests' KV in Metal
        # memory. It is reclaimable by definition, so it must yield to a live
        # request instead of turning a warm cache into a 503 — this is what
        # makes the agent-session budget floor safe on 16 GB Macs. LRU order
        # evicts the least recently used entries first (this runs before the
        # fetch, so the entry this request would hit is not refreshed yet).
        if self.memory_aware_cache is not None:
            dropped = 0
            for _ in range(64):
                evicted = self._evict_one_prefix_cache_entry()
                dropped += int(evicted)
                self.num_prefix_cache_pressure_evictions += int(evicted)
                # Queued spills can release memory even with no resident victim.
                active = self._current_metal_active_bytes()
                if active < cap and (active + reserved_kv + projected_kv) < cap:
                    logger.info(
                        "[D-METAL-CAP-force-evict] evicted %d prefix-cache "
                        "entr%s; admitted request after pressure drop",
                        dropped,
                        "y" if dropped == 1 else "ies",
                    )
                    self.observe_idle_resident_floor(active)
                    return
                if not evicted:
                    break

        # ── Hermes patch: force-evict paged KV before rejecting ──
        # D-METAL-CAP wedge root cause: the paged cache keeps KV
        # tensor memory resident on FREE blocks for reuse, so once
        # active exceeds cap every request is rejected and nothing
        # ever frees — permanent 503 until restart. Try to release
        # free-block KV tensor memory first; if enough returns, admit
        # the request instead of wedging the server.
        if self.paged_cache_manager is not None:
            try:
                # Bounded sweep: one admission must not synchronously
                # discard the entire free-block cache (unbounded latency).
                # 64 blocks is enough to clear a typical over-cap spike and
                # re-measure; sustained pressure keeps draining via the
                # engine tick.
                freed = self.paged_cache_manager.release_pressure_blocks(max_blocks=64)
            except Exception:
                freed = 0
                # A broken reclamation path must not masquerade as an
                # ordinary capacity 503 — surface it once (with traceback)
                # so recurrence of the wedge is diagnosable.
                if not getattr(self, "_admission_release_error_logged", False):
                    self._admission_release_error_logged = True
                    logger.warning(
                        "[D-METAL-CAP-force-evict] release_pressure_blocks "
                        "failed during admission; treating as no memory freed",
                        exc_info=True,
                    )
            if freed:
                active = self._current_metal_active_bytes()
                if active < cap and (active + reserved_kv + projected_kv) < cap:
                    logger.info(
                        "[D-METAL-CAP-force-evict] released %d paged KV "
                        "block(s); admitted request after pressure drop",
                        freed,
                    )
                    self.observe_idle_resident_floor(active)
                    return
        self.num_metal_cap_violations += 1
        if not self._metal_cap_warning_logged:
            self._metal_cap_warning_logged = True
            # Codex round 3 NIT #4: defensively coerce ``request_id`` to
            # ``str`` before slicing. ``Request.request_id`` is typed as
            # ``str`` but unit-test fakes / malformed callers occasionally
            # pass through bytes or numbers — those would turn the
            # backpressure log path into an unrelated ``TypeError`` that
            # masks the real D-METAL-CAP signal. ``str(getattr(...))``
            # keeps the warning sane on every input shape.
            rid_str = str(getattr(request, "request_id", ""))[:12]
            logger.warning(
                "[D-METAL-CAP] Metal active %.1f GB + reserved KV "
                "%.1f GB + projected KV %.1f GB ≥ cap %.1f GB "
                "(gpu_memory_utilization=%.2f) — rejecting new "
                "request %s with backpressure. Further violations "
                "will be tracked by "
                "rapid_mlx_metal_cap_violations_total only.",
                active / 1e9,
                reserved_kv / 1e9,
                projected_kv / 1e9,
                cap / 1e9,
                getattr(self.config, "gpu_memory_utilization", 0.0),
                rid_str,
            )
        # #2858: actionable rejection — report required vs available and
        # concrete remediations, not just the internal cap arithmetic.
        # Keeps the "D-METAL-CAP" and "reserved KV" tokens the existing
        # regression tests and operator runbooks grep for. The
        # --gpu-memory-utilization suggestion is dropped only once the
        # enforced utilization is truly maximal — an explicit override can
        # legally be raised to 1.0, past the auto ceiling (codex rounds 2
        # and 3 NITs).
        from .memory_budget import MAX_UTILIZATION

        raise_advice = (
            " Retry after in-flight requests drain, reduce context "
            "length or max_tokens, or lower concurrency."
        )
        if self._metal_cap_effective_utilization < MAX_UTILIZATION:
            raise_advice = (
                " Retry after in-flight requests drain, reduce context "
                "length or max_tokens, lower concurrency, or restart "
                "with a higher --gpu-memory-utilization."
            )
        if not self.requests and active >= cap:
            # Nothing is in flight to drain, so "retry after in-flight
            # requests drain" would never come true (#4108).
            restart_advice = " Restart the server to release it."
            if self._metal_cap_effective_utilization < MAX_UTILIZATION:
                restart_advice = (
                    " Restart the server to release it, or restart with a "
                    "higher --gpu-memory-utilization."
                )
            raise MetalMemoryBackpressureError(
                f"Metal memory in use is {active / 1e9:.1f} GB with no "
                f"request running (reserved KV {reserved_kv / 1e9:.1f} GB + "
                f"projected KV {projected_kv / 1e9:.1f} GB for this request), "
                f"but the current limit is {cap / 1e9:.1f} GB (D-METAL-CAP). "
                "Retrying will not help: the memory is held by the server, "
                "not by other requests." + restart_advice
            )
        if not self.requests and not self._has_reclaimable_kv():
            # Reclamation removed cached KV. A valid idle reading may now
            # establish residency, but a failed probe must leave it unknown.
            self.observe_idle_resident_floor(active)
        baseline = getattr(self, "_model_weights_bytes", None)
        observed = getattr(self, "_steady_resident_bytes", None)
        if observed is not None:
            baseline = observed if baseline is None else max(baseline, observed)
        if isinstance(baseline, int) and baseline + projected_kv >= cap:
            # Invert against the same known cap even if the reporting probe
            # is unavailable; no positive fit means a zero-token memory window.
            estimate = KVFootprintEstimate(
                self._resolve_kv_bytes_per_token(),
                self._resolve_kv_fixed_baseline_bytes(),
                self._kv_sliding_slot_bytes,
                self._kv_sliding_window,
            )
            ceiling = memory_fit_context(estimate, cap - baseline)
            raise MemoryContextExceededError(
                prompt_tokens=request.num_prompt_tokens,
                memory_ceiling=ceiling or 0,
                requested_tokens=request.num_prompt_tokens
                + request.sampling_params.max_tokens,
            )
        raise MetalMemoryBackpressureError(
            f"This request needs approximately "
            f"{(reserved_kv + projected_kv) / 1e9:.1f} GB of Metal memory "
            f"on top of {active / 1e9:.1f} GB already in use "
            f"(reserved KV {reserved_kv / 1e9:.1f} GB + projected KV "
            f"{projected_kv / 1e9:.1f} GB), but the current limit is "
            f"{cap / 1e9:.1f} GB (D-METAL-CAP)." + raise_advice
        )

    def observe_idle_resident_floor(self, active: int | None = None) -> None:
        """Learn only in single-model mode with no queued work or cached KV.

        The routing registry/residency manager cannot atomically certify idle
        queues and evicted caches across workers (including models loading).
        Disable learning in those modes, even during warmup. Their permanent
        floor stays at this model's weights, never another model's live KV.
        """
        from .config import get_config
        from .model_registry import get_registry

        cfg = get_config()
        if (
            cfg.model_registry is not None
            or cfg.residency_manager is not None
            or cfg.embedding_engine is not None
            or cfg.rerank_engine is not None
        ):
            return
        registry = get_registry()
        owners = registry.get_stats()["active_owners"]
        if owners > 1 or (owners == 1 and not registry.is_owned(self.model)[0]):
            return
        if self.requests or self.waiting or self.running or self._has_reclaimable_kv():
            return
        if active is None:
            # The admission probe falls back to zero on failure. That fallback
            # must never become a measured permanent residency floor.
            try:
                active = int(mx.get_active_memory())
            except Exception:
                return
        if active <= 0:
            return
        self._steady_resident_bytes = max(
            value
            for value in (
                getattr(self, "_steady_resident_bytes", None),
                self._model_weights_bytes,
                active,
            )
            if value is not None
        )

    def _has_reclaimable_kv(self) -> bool:
        """Exclude cached tensor allocations even after a bounded eviction."""
        if self.memory_aware_cache is not None and self.memory_aware_cache._entries:
            return True
        if self.prefix_cache is not None and self.prefix_cache._lru:
            return True
        paged = self.paged_cache_manager
        if self.block_aware_cache is not None:
            paged = self.block_aware_cache.paged_cache
        return paged is not None and any(
            block.cache_data is not None for block in paged.blocks
        )

    # #4108: minimum spacing between two over-cap garbage reclaims. The
    # collector and the Metal allocator are process-wide, so the limiter is
    # too (shared by every resident model's scheduler).
    _METAL_GC_RECLAIM_INTERVAL_S = 1.0
    _metal_gc_reclaim_lock = threading.Lock()
    _last_metal_gc_reclaim_at = float("-inf")

    def _reclaim_unreachable_metal(self) -> bool:
        """Collect cyclic garbage and flush the allocator; True if active fell.

        Rate-limited process-wide so a sustained over-cap admission storm pays
        for at most one full collection per ``_METAL_GC_RECLAIM_INTERVAL_S``.
        """
        cls = type(self)
        with cls._metal_gc_reclaim_lock:
            now = time.monotonic()
            if now - cls._last_metal_gc_reclaim_at < cls._METAL_GC_RECLAIM_INTERVAL_S:
                return False
            cls._last_metal_gc_reclaim_at = now
        before = self._current_metal_active_bytes()
        collected = gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass
        after = self._current_metal_active_bytes()
        if after >= before:
            return False
        logger.warning(
            "[D-METAL-CAP-gc-reclaim] released %.1f GB of unreachable Metal "
            "memory (%d objects collected, %.0f ms) before admission; it was "
            "held by garbage, not by live requests or the prefix cache",
            (before - after) / 1e9,
            collected,
            (time.monotonic() - now) * 1000.0,
        )
        return True

    def _resolve_pressure_evict_fraction(self) -> float:
        """Return the clamped ``(0, 1]`` fraction used for pressure thresholds.

        Codex round 2 NIT (kept across the R6-H6 expansion): a zero or
        negative configured fraction would compute ``threshold <= 0``
        and trip the eviction loop on every tick even when memory is
        quiet. A value > 1.0 would push the threshold ABOVE the cap
        itself, so eviction would never run before the admission gate
        started rejecting requests. Both shapes are clamped (not
        rejected) so a misconfigured operator gets a working default.
        """
        raw_fraction = float(getattr(self.config, "metal_pressure_evict_fraction", 0.9))
        if not (raw_fraction > 0.0):
            raw_fraction = 0.9
        if raw_fraction > 1.0:
            raw_fraction = 1.0
        return raw_fraction

    def _cache_self_pressure_threshold_bytes(self) -> int:
        """Return the prefix-cache memory threshold above which the
        scheduler proactively evicts, INDEPENDENT of ``gpu_memory_utilization``.

        R6-H6 root cause: pre-fix the pressure path was gated solely
        on ``mx.get_active_memory() > fraction × metal_cap``. When
        ``gpu_memory_utilization`` is unset (the default 0.0 — the
        configuration the 0.8.7 dogfood actually ran with),
        ``_resolve_metal_cap_bytes`` returns 0, the function early-
        returns, and ``num_prefix_cache_pressure_evictions`` never
        ticks even though the cache itself crept to 31 GB / 35.5 GB
        Metal allocated. This helper surfaces a second, always-on
        trigger so the pressure counter ticks whenever the cache's
        own memory ledger crosses the same configured fraction of
        its OWN budget (driven by ``RAPID_MLX_PREFIX_CACHE_MAX_BYTES``
        when set, or the heuristic 20%-of-RAM default otherwise).

        Returns ``0`` when no memory-aware cache is configured or it
        reports a non-positive max — callers treat ``0`` as "do not
        check on this path" and the legacy Metal-cap path still runs.

        ``getattr`` (not direct attribute access) on ``self`` makes the
        helper robust against partially initialised / older Scheduler
        instances missing the ``memory_aware_cache`` attribute (codex
        round-1 NIT on the R6-H6 patch).
        """
        cache = getattr(self, "memory_aware_cache", None)
        if cache is None:
            return 0
        # ``_max_memory`` is the bytes budget compute_memory_limit()
        # resolved at cache init (env override > programmatic >
        # heuristic > 8 GiB fallback). Pull it through a getattr so
        # this helper is robust against fakes / older cache variants
        # that don't expose the attribute.
        max_memory = int(getattr(cache, "_max_memory", 0) or 0)
        if max_memory <= 0:
            return 0
        return int(max_memory * self._resolve_pressure_evict_fraction())

    def _cache_self_pressure_current_bytes(self) -> int:
        """Snapshot of memory_aware_cache's current ledger in bytes.

        Returns ``0`` when no memory-aware cache is configured so
        callers short-circuit cleanly on engines that route through
        the block-aware / trie-based variants instead.

        ``getattr`` on ``self`` for the same defensive reason as
        :meth:`_cache_self_pressure_threshold_bytes` — a partially
        initialised Scheduler must NOT 500 the engine-loop pressure
        tick on attribute lookup.
        """
        cache = getattr(self, "memory_aware_cache", None)
        if cache is None:
            return 0
        return int(getattr(cache, "_current_memory", 0) or 0)

    def evict_prefix_cache_under_pressure(self, max_evict: int = 64) -> int:
        """LRU-evict prefix-cache entries while memory pressure persists.

        Two independent triggers can fire this loop:

        * **D-METAL-PFX (Metal active pressure):** when
          ``mx.get_active_memory()`` climbs above
          ``metal_pressure_evict_fraction × _resolve_metal_cap_bytes()``.
          Requires ``gpu_memory_utilization > 0`` so the Metal soft cap
          is configured.
        * **R6-H6 (cache-self pressure):** when the memory-aware
          cache's own ``_current_memory`` ledger climbs above
          ``metal_pressure_evict_fraction × _max_memory``. Fires
          INDEPENDENTLY of ``gpu_memory_utilization`` — this was the
          missing trigger in 0.8.7 dogfood (31 GB cache / 35.5 GB Metal
          allocated, zero pressure evictions because the Metal cap
          was never configured).

        After each eviction we call ``mx.clear_cache()`` so the
        allocator actually returns slabs to MLX's free pool rather
        than holding wired memory pinned to the now-dead CacheEntry.

        Returns the number of entries evicted (0 if neither trigger
        fired, no cache is configured, or the cache had nothing
        eligible). Increments ``num_prefix_cache_pressure_evictions``
        for each eviction so operators can attribute pressure-driven
        eviction separately from the cache's own LRU-capacity
        eviction in /metrics.

        Implementation note: ``max_evict`` is bounded so a single
        pressure tick cannot evict the entire prefix cache and trash
        every in-flight hit-rate stat on a transient spike. The
        engine_core loop calls this method every 16 steps, so a
        sustained-pressure scenario still drains the cache within a
        few hundred ms.
        """
        metal_cap = self._resolve_metal_cap_bytes()
        cache_self_threshold = self._cache_self_pressure_threshold_bytes()
        # Short-circuit when NEITHER trigger is configured. This keeps
        # the no-op cost (one ``mx.get_active_memory()`` syscall +
        # one dict lookup) off the path on engines that disabled both
        # the Metal soft cap AND the cache-self trigger (e.g. legacy
        # trie-based PrefixCacheManager engines).
        if metal_cap <= 0 and cache_self_threshold <= 0:
            return 0
        fraction = self._resolve_pressure_evict_fraction()
        metal_threshold = int(metal_cap * fraction) if metal_cap > 0 else 0
        evicted = 0
        # Track which trigger fired at least once during this tick so
        # the closing log line attributes the eviction wave to the
        # actual cause rather than defaulting to "Metal" whenever the
        # cap is merely configured (codex round-1 NIT on the R6-H6
        # patch). Both flags can be true on the same tick if pressure
        # crosses both thresholds simultaneously.
        triggered_metal = False
        triggered_cache_self = False
        for _ in range(max(0, int(max_evict))):
            should_evict = False
            at_metal_cap = False
            if metal_threshold > 0:
                active = self._current_metal_active_bytes()
                if active >= metal_threshold:
                    should_evict = True
                    at_metal_cap = active >= metal_cap
                    triggered_metal = True
            ledger_trim = False
            if not should_evict and cache_self_threshold > 0:
                current_cache = self._cache_self_pressure_current_bytes()
                if current_cache >= cache_self_threshold:
                    should_evict = True
                    triggered_cache_self = True
                    # Over the cache's own budget with Metal below its
                    # threshold: the victim may go to the disk tier.
                    ledger_trim = True
            if not should_evict:
                break
            # The most-recently-used entry is what the next agent turn
            # extends. Below the Metal cap it is kept:
            # * cache-self pressure is a ledger trim, not a memory emergency —
            #   the cache's own admission already bounded it by
            #   ``_max_memory``, and one ~23k-token session entry routinely
            #   sits above 90% of a small-Mac budget;
            # * the soft Metal zone (fraction x cap .. cap) is mostly the
            #   finishing request's transient state (live KV + the snapshot
            #   copy), released when it completes — measured at 9.3 of a
            #   9.6 GB 16 GB-class cap, which evicted the entry on every hit
            #   turn and made every other turn a full re-prefill.
            # At or over the cap itself every entry may go; the admission
            # gate also reclaims the cache before admitting new work.
            if not self._evict_one_prefix_cache_entry(
                keep_mru=not at_metal_cap, spill=ledger_trim or not at_metal_cap
            ):
                break
            if triggered_metal:
                self._flush_prefix_cache_spills()
            # The entry has been removed from the cache trie — count
            # this as a successful eviction REGARDLESS of whether the
            # allocator-cache-flush step below succeeds. Codex round 4
            # BLOCKING #3: do NOT delay the counter past
            # ``mx.clear_cache()`` because if clear_cache raises, the
            # entry has already been removed but the counter would
            # never tick, leaving cache state and metrics in
            # disagreement (the trie says "108 → 107 entries" but
            # the metric still reads 0 cumulative evictions).
            evicted += 1
            self.num_prefix_cache_pressure_evictions += 1
            # Force the MLX allocator to actually return the slab now
            # that the trie / dict no longer pins the CacheEntry.
            # Without this, the underlying Metal allocation lingers in
            # the free-cache list and ``get_active_memory`` does not
            # drop on the next tick — exactly the D-METAL-PFX symptom
            # (allocator cache stuck at 0 while active stayed pinned).
            #
            # Codex round 3 BLOCKING #2 + round 4 BLOCKING #3 reconciled:
            # a failing ``mx.clear_cache`` MUST still propagate to the
            # engine_core warning path (so operators see the underlying
            # MLX failure), but the counter has ALREADY ticked above
            # because the cache mutation already happened — so the
            # metric reflects ground truth even when the allocator
            # flush blows up. This satisfies both invariants codex
            # flagged: surface clear_cache failures, AND keep
            # cache-state-vs-metric in sync on failure.
            mx.clear_cache()
        if evicted:
            if triggered_metal and triggered_cache_self:
                trigger = "Metal+cache-self"
            elif triggered_metal:
                trigger = "Metal"
            elif triggered_cache_self:
                trigger = "cache-self"
            else:
                # Belt-and-suspenders: ``evicted > 0`` only happens
                # after at least one ``should_evict = True``, so this
                # branch is unreachable. Keeping the explicit fallback
                # rather than asserting so a future refactor that
                # changes the loop structure doesn't crash the engine
                # loop on a log-only side effect.
                trigger = "unknown"
            logger.info(
                "[prefix-pressure-evict] evicted %d entries under %s pressure "
                "(metal_cap=%.1fGB, cache_max=%.1fGB)",
                evicted,
                trigger,
                metal_cap / 1e9 if metal_cap > 0 else 0.0,
                cache_self_threshold / 1e9 if cache_self_threshold > 0 else 0.0,
            )
        return evicted

    def _relieve_pressure_after_store(self) -> None:
        """Check the memory in the step after a conversation was kept.

        Keeping one can add a gigabyte at once, and the engine's own check
        runs only every 16 steps.
        """
        if not getattr(self, "_stored_since_pressure_check", False):
            return
        self._stored_since_pressure_check = False
        try:
            self.evict_prefix_cache_under_pressure()
        except Exception as exc:
            logger.warning("Prefix-cache pressure check failed: %s", exc)

    def _flush_prefix_cache_spills(self) -> None:
        """Wait for evicted entries to reach the disk and give memory back.

        Writing a conversation takes a fraction of a second; reading it again
        takes many. Past the time limit the queued ones are dropped.
        """
        tier = getattr(self.memory_aware_cache, "_disk_tier", None)
        if tier is not None and not tier.flush(_SPILL_FLUSH_SECONDS):
            tier.drop_queued()

    def _evict_one_prefix_cache_entry(
        self, keep_mru: bool = False, *, keep_recent: int = 0, spill: bool = False
    ) -> bool:
        """Evict a single LRU prefix-cache entry across all cache variants.

        Returns True if an entry was actually removed. ``keep_mru`` refuses to
        evict the memory-aware cache's last remaining (most-recently-used)
        entry — used by the cache-self pressure trigger. Encapsulates the
        cache-variant dispatch so ``evict_prefix_cache_under_pressure``
        stays variant-agnostic. ``keep_recent`` reserves N newest entries
        for manual partial release, independently of memory pressure.

        The three cache variants share an LRU policy but their
        internal data structures differ:
        - ``memory_aware_cache``: OrderedDict-based, exposes
          ``_evict_lru`` under its own lock.
        - ``prefix_cache``: trie + OrderedDict LRU.
        - ``block_aware_cache``: stored tables ordered by last access;
          release references while preserving pinned/shared blocks and
          tables belonging to active requests.

        Exception policy (codex round 2 BLOCKING #1): a failing
        ``_evict_lru`` call MUST propagate to
        ``evict_prefix_cache_under_pressure`` and from there to
        engine_core's rate-limited warning. Pre-fix this method
        swallowed every exception and returned False, making a broken
        cache variant indistinguishable from "nothing eligible" — the
        engine_core ``logger.warning(...)`` path could then never fire
        because the caller saw ``evicted=0`` and returned cleanly. By
        propagating the exception, the engine_core ``except
        Exception as evict_exc:`` block surfaces the underlying
        failure on the first occurrence per process.
        """
        if self.memory_aware_cache is not None:
            with self.memory_aware_cache._lock:  # noqa: SLF001 — coordinated eviction
                tier = getattr(self.memory_aware_cache, "_disk_tier", None)
                if tier is not None and not spill:
                    # Giving memory back: queued spills release their arrays
                    # even when no resident entry may be evicted.
                    tier.drop_queued()
                remaining = len(self.memory_aware_cache._entries)  # noqa: SLF001
                if remaining <= max(keep_recent, int(keep_mru)):
                    return False
                if spill and tier is not None:
                    self.memory_aware_cache._evict_lru(spill=True)  # noqa: SLF001
                else:
                    self.memory_aware_cache._evict_lru()  # noqa: SLF001
            return True
        if self.prefix_cache is not None:
            if len(self.prefix_cache._lru) <= keep_recent:
                return False
            self.prefix_cache._evict_lru()  # noqa: SLF001 — coordinated eviction
            return True
        if self.block_aware_cache is not None:
            # Hermes patch: pressure-trigger eviction for the paged
            # (block-aware) prefix cache. Previously this branch was a
            # deliberate no-op on the theory that PagedCacheManager
            # ref-counts release blocks — but completed requests never
            # call release_cache (blocks persist for sharing, see the
            # store_cache call site), so their blocks keep ref_count=1,
            # never re-enter the free queue, and every release path
            # (release_pressure_blocks / evict_lru_blocks / free_block)
            # only scans the free queue. Under Metal pressure the
            # admission gate then rejects ALL new requests while active
            # stays pinned above cap — a permanent 503 wedge (the
            # D-METAL-CAP symptom) with no in-process recovery. Fix:
            # evict the LRU stored entry — clear its private blocks'
            # resident tensors and release the entry — so active memory
            # falls back under cap and admission resumes. Index entries
            # that outlive their blocks are guarded by the fetch-side
            # live checks (increment_ref fails on absent slots;
            # blk.cache_data is None => miss).
            index = getattr(self.block_aware_cache, "_prefix_index", None)
            paged = self.block_aware_cache.paged_cache
            # 1) Evict the LRU request-table entry FIRST. Since #2955 the
            # entry retains no full-KV snapshot — blocks own independent
            # contiguous tensor copies — so eviction means: drop the
            # private blocks' resident tensors, then release the entry's
            # block references so the slots re-enter the free queue.
            # Doing this before the index pop guarantees stored entries
            # drain even when the LRU index is empty.
            rt = getattr(self.block_aware_cache, "_request_tables", None)
            if rt:
                # True LRU: evict the least-recently-used entry
                # (BlockCacheEntry tracks last_access), not merely the first
                # in insertion order.
                evictable = [
                    (rid, rentry)
                    for rid in list(rt.keys())
                    if (rentry := rt.get(rid)) is not None
                ]
                if keep_recent:
                    evictable.sort(key=lambda kv: kv[1].last_access)
                    evictable = evictable[:-keep_recent]
                # Fetch-held tables can be the sole owner of live blocks.
                # Refcounts alone cannot identify them as active requests.
                evictable = [
                    (rid, entry)
                    for rid, entry in evictable
                    if rid not in getattr(self, "requests", {})
                    and rid not in getattr(self, "running", {})
                ]
                if evictable:
                    rid, rentry = min(evictable, key=lambda kv: kv[1].last_access)
                    block_ids = rentry.block_table.block_ids
                    for bid in block_ids:
                        blk = paged.allocated_blocks.get(bid)
                        if blk is None or blk.cache_data is None:
                            continue
                        # Keep the KV of blocks that must survive: pinned
                        # (system prompt) or still referenced by another
                        # live request (ref_count > 1). Clearing a shared
                        # block would corrupt the request that still holds
                        # it — pressure must not reach into live KV.
                        if blk.is_pinned or blk.ref_count > 1:
                            continue
                        # Remove hash mappings that still point at this
                        # block BEFORE reset_hash clears them — otherwise
                        # the maps keep pointing at an emptied block and a
                        # later hash lookup resurrects it. Mirror the index
                        # path below.
                        if (
                            blk.hash_value is not None
                            and paged.hash_to_block.get(blk.hash_value) == blk.block_id
                        ):
                            del paged.hash_to_block[blk.hash_value]
                        if blk.block_hash is not None:
                            paged.cached_block_hash_to_block.pop(
                                blk.block_hash, blk.block_id
                            )
                        blk.reset_hash()
                        blk.cache_data = None
                        blk.cache_class_name = None
                        paged.stats.evictions += 1
                    # release_cache pops the rt entry first, then frees the
                    # block table — so a raise here cannot leave the entry
                    # stuck in rt, but guard it anyway so one bad table can't
                    # tear down the pressure tick, and drop the rt entry
                    # ourselves as a backstop.
                    try:
                        self.block_aware_cache.release_cache(rid)
                    except Exception:
                        rt.pop(rid, None)
                        if not getattr(self, "_pfx_release_error_logged", False):
                            self._pfx_release_error_logged = True
                            logger.warning(
                                "[D-METAL-PFX-evict] release_cache(%s) failed; "
                                "dropped the entry to keep eviction live",
                                rid,
                                exc_info=True,
                            )
                    logger.debug(
                        "[D-METAL-PFX-evict] dropped stored entry %s "
                        "(request_tables=%d)",
                        rid,
                        len(rt),
                    )
                    return True
            # 2) Index-only cleanup. The prefix index owns METADATA, never
            # a physical block reference: every live reference belongs to a
            # stored request-table entry (drained above via release_cache)
            # or an active fetch-held table. So this path must not clear or
            # free ANY allocated block — a ref_count of 1 here can be an
            # active fetch's sole reference, and clearing/freeing it would
            # corrupt live KV or hand the slot back to the free queue while
            # a table still points at it. We only prune entries whose
            # recorded cumulative ownership no longer verifies (slot
            # reallocated / identity mismatch); every other entry stays so
            # its prefix remains reachable (pinned prefixes keep their
            # identities and therefore always verify). Resident KV on
            # unreferenced (ref_count == 0) free-queue slabs is reclaimed
            # exclusively by release_paged_cache_blocks_under_pressure.
            if index and not keep_recent:
                # dict preserves insertion order: first key = LRU.
                for oldest_hash in list(index.keys()):
                    cached_tokens, block_ids = index[oldest_hash]
                    # An index entry can outlive its physical blocks. If one
                    # of those slots was subsequently reallocated, ref_count
                    # alone cannot distinguish the new owner's live KV from
                    # the old prefix — block identities cover the whole
                    # preceding history, not per-chunk content, so the check
                    # recomputes the same chained hashes store_cache records
                    # and prunes only metadata that no longer owns its
                    # recorded prefix.
                    if self.block_aware_cache.index_entry_is_stale(
                        cached_tokens, block_ids
                    ):
                        index.pop(oldest_hash)
                        return True
                return False
            return False
        return False

    def release_paged_cache_blocks_under_pressure(self, max_blocks: int = 32) -> int:
        """Drop reusable free-block KV only while Metal pressure is active.

        The engine calls this on its periodic pressure tick. Keeping the
        threshold decision here prevents normal, below-threshold operation
        from continually destroying reusable paged-cache blocks.
        """
        paged = self.paged_cache_manager
        if paged is None:
            return 0
        cap = self._resolve_metal_cap_bytes()
        if cap <= 0:
            # The explicit admission cap is optional (default util=0), but
            # paged-cache slabs still need an emergency pressure ceiling.
            # Fall back to Metal's recommended working set so default
            # deployments reclaim near device exhaustion instead of either
            # reclaiming constantly or retaining free KV until OOM.
            try:
                if not mx.metal.is_available():
                    return 0
                info = mx.device_info()
                cap = int(
                    info.get(
                        "max_recommended_working_set_size",
                        info.get("memory_size", 0),
                    )
                    or 0
                )
            except Exception:
                return 0
            if cap <= 0:
                return 0
        threshold = int(cap * self._resolve_pressure_evict_fraction())
        if self._current_metal_active_bytes() < threshold:
            return 0
        return paged.release_pressure_blocks(max_blocks=max_blocks)

    def _encode_prompt_string(self, prompt: str) -> list[int]:
        """Tokenize on the MLX worker and reuse exact immutable host results."""

        tokenizer = self.tokenizer
        if hasattr(tokenizer, "encode"):
            encoder = tokenizer
        elif hasattr(tokenizer, "tokenizer") and hasattr(tokenizer.tokenizer, "encode"):
            encoder = tokenizer.tokenizer
        else:
            raise AttributeError(
                f"Tokenizer {type(tokenizer)} has no 'encode' method. "
                "Continuous batching requires a tokenizer with encode support."
            )

        host_cache: PromptHostCache | None = getattr(self, "prompt_host_cache", None)
        if host_cache is None or not host_cache.enabled:
            return [int(token) for token in encoder.encode(prompt)]
        base_tokenizer = getattr(encoder, "_tokenizer", encoder)
        init_kwargs = getattr(base_tokenizer, "init_kwargs", {}) or {}
        fingerprint = host_cache.fingerprint(
            {
                "schema": 1,
                "kind": "tokens",
                "model": getattr(self.config, "model_name", ""),
                "tokenizer": (
                    f"{type(base_tokenizer).__module__}."
                    f"{type(base_tokenizer).__qualname__}:{id(base_tokenizer)}"
                ),
                "revision": str(init_kwargs.get("_commit_hash", "") or ""),
                "prompt": prompt,
            }
        )
        cached = host_cache.get_tokens(fingerprint)
        if cached is not None:
            return cached
        tokens = [int(token) for token in encoder.encode(prompt)]
        host_cache.put_tokens(fingerprint, tokens)
        return tokens

    def add_request(self, request: Request) -> None:
        """
        Add a new request to the scheduler.

        Args:
            request: The request to add

        Raises:
            BackpressureError: If the in-flight request count is at or
                above ``config.max_concurrent_requests``. Routes catch
                this and return 503 with Retry-After.
        """
        with self._request_state_lock():
            if getattr(self, "_generation_paused", False):
                allowed: set[str] = getattr(self, "_paused_admission_tokens", set())
                token = getattr(request, "lifecycle_admission_token", None)
                if token not in allowed:
                    raise BackpressureError(
                        "generation is paused for a model lifecycle operation"
                    )
        if request.request_id in self.requests:
            raise ValueError(f"Request {request.request_id} already exists")

        # Admission control: cap concurrent in-flight requests so a
        # buggy/abusive client can't OOM Metal and crash the server
        # for everyone else. Check BEFORE tokenization so the cost of
        # being over the cap is just a dict lookup.
        cap = self.config.max_concurrent_requests
        if cap is not None and cap > 0 and len(self.requests) >= cap:
            raise BackpressureError(
                f"max_concurrent_requests={cap} reached "
                f"(currently {len(self.requests)} in-flight)"
            )

        # D-METAL-CAP: enforce the gpu_memory_utilization cap that
        # ``mx.set_memory_limit`` silently let MLX violate on big-RAM
        # hosts. Raises ``BackpressureError`` so the existing route
        # plumbing returns 503 + Retry-After instead of marching the
        # allocator past the operator-configured limit.
        self._enforce_metal_cap_at_admission(request)

        # Tokenize if needed
        if request.prompt_token_ids is None:
            if isinstance(request.prompt, str):
                request.prompt_token_ids = self._encode_prompt_string(request.prompt)
            else:
                request.prompt_token_ids = list(request.prompt)
            request.num_prompt_tokens = len(request.prompt_token_ids)

        # Logical-vs-model prompt-length split (#287). num_prompt_tokens
        # is what gets reported to clients / usage tracking; PFlash may
        # shorten prompt_token_ids before prefill, so model_prompt_tokens
        # tracks the post-transform length used by the scheduler.
        if request.prompt_token_ids is not None and request.model_prompt_tokens == 0:
            request.model_prompt_tokens = len(request.prompt_token_ids)

        # PFlash long-prompt compression — must be decided before any cached
        # KV is used. When compression engages, prompt_token_ids is replaced
        # by the kept-token subsequence and no prefix-cache state is reused or
        # stored (the uncached basis may have performed one confirming lookup)
        # because the
        # compressed token sequence is a positional fiction: position i
        # in compressed land does NOT correspond to position i in the
        # original prompt, so reusing KV computed for the uncompressed
        # prefix would inject position-shifted state into a later
        # uncompressed request that shares the same sink prefix.
        if request.sampling_params.prompt_logprobs is not None:
            request.requires_prompt_integrity = True
        if request.mongrel_kv is not None:
            request.sampling_params.cache_persist = False
            request.requires_prompt_integrity = True
            request.prefix_boundary = 0
            request.shared_prefix_snapshot_at = 0
        pflash_compressed = False
        _pflash_prefetched: tuple[Any, list[int], float, str | None] | None = None
        if (
            request.mongrel_kv is None
            and self.config.pflash_config.mode != "off"
            and request.prompt_token_ids
        ):
            original_tokens = list(request.prompt_token_ids)
            original_prefix_boundary = request.prefix_boundary
            scoring_start = time.monotonic()
            # threshold_basis=uncached: ask the memory-aware prefix cache,
            # with a side-effect-free probe, how much of this prompt it would
            # reuse, and let PFlash compare only the uncached remainder to the
            # threshold. If the probe would suppress compression, fetch once
            # immediately and decide from the actual reusable amount so an
            # intervening eviction cannot create a stale bypass. Other paths
            # leave the normal fetch below unchanged.
            structurally_ineligible = request.requires_prompt_integrity or (
                request.has_tools and self.config.pflash_config.skip_when_tools
            )
            _pflash_cached_prefix = 0
            if not structurally_ineligible:
                _pflash_cached_prefix = _pflash_cached_prefix_tokens(
                    self.config.pflash_config,
                    self.memory_aware_cache,
                    self.block_aware_cache,
                    original_tokens,
                )
                # A side-effect-free probe cannot reserve an entry. If it would
                # suppress compression, immediately perform the one real fetch
                # and make the decision from what was actually reusable. An
                # eviction between probe and fetch therefore falls back to
                # compression instead of admitting a threshold-sized cold
                # prefill based on stale metadata.
                if (
                    _pflash_cached_prefix > 0
                    and len(original_tokens) - _pflash_cached_prefix
                    < self.config.pflash_config.threshold
                    and self.memory_aware_cache is not None
                ):
                    _fetch_t0 = time.monotonic()
                    # What the probe saw is in memory; loading a longer entry
                    # from disk here would skip the memory check.
                    _cache, _remaining = self.memory_aware_cache.fetch(
                        original_tokens, restore=False
                    )
                    _fetch_dt = time.monotonic() - _fetch_t0
                    _match_type = self.memory_aware_cache._last_match_type
                    _pflash_prefetched = (
                        _cache,
                        _remaining,
                        _fetch_dt,
                        _match_type,
                    )
                    _pflash_cached_prefix = (
                        len(original_tokens) - len(_remaining) if _cache else 0
                    )
            compressed_tokens, metadata = compress_request_tokens(
                original_tokens,
                self.config.pflash_config,
                has_tools=request.has_tools,
                requires_prompt_integrity=request.requires_prompt_integrity,
                cached_prefix_tokens=_pflash_cached_prefix,
            )
            metadata["scoring_seconds"] = time.monotonic() - scoring_start
            metadata["logical_prompt_tokens"] = len(original_tokens)
            metadata["model_prompt_tokens"] = len(compressed_tokens)
            metadata["prefix_boundary_original"] = original_prefix_boundary
            metadata["prefix_boundary_disabled"] = False
            request.pflash_metadata = metadata
            if metadata["compressed"]:
                pflash_compressed = True
                # M-02: count every prompt that took the PFlash bypass so
                # /metrics surfaces compressed work independently of cache
                # counters. The compressed sequence reuses and stores no KV;
                # a stale-probe confirmation may still have counted a lookup.
                # ``tokens_dropped`` = logical prompt length minus kept
                # length, i.e. the saving operators want for capacity
                # planning.
                self.pflash_bypass_count += 1
                self.pflash_compressed_tokens_dropped += max(
                    0, len(original_tokens) - len(compressed_tokens)
                )
                request.original_prompt_token_ids = original_tokens
                request.prompt_token_ids = compressed_tokens
                request.model_prompt_tokens = len(compressed_tokens)
                # prefix_boundary indexes into the ORIGINAL prompt; the
                # compressed sequence is non-prefix so a boundary save
                # would point at meaningless tokens. Force-disable.
                if original_prefix_boundary > 0:
                    request.prefix_boundary = 0
                    metadata["prefix_boundary_disabled"] = True
                logger.info(
                    f"[pflash] request={request.request_id[:12]} "
                    f"compressed {metadata['original_tokens']} -> "
                    f"{metadata['kept_tokens']} tokens "
                    f"ratio={metadata['compression_ratio']:.3f} "
                    f"scoring_ms={metadata['scoring_seconds'] * 1000.0:.2f} "
                    "(lossy: middle of prompt dropped, prefix cache bypassed; "
                    "--pflash off disables)"
                )
            else:
                logger.debug(
                    f"[pflash] request={request.request_id[:12]} skipped "
                    f"reason={metadata['reason']} tokens={metadata['original_tokens']}"
                )

        # Check prefix cache for cached KV state. Compressed requests
        # MUST skip the lookup — see PFlash comment above for the
        # positional-fiction explanation.
        if request.mongrel_kv is not None:
            if getattr(self, "_live_kv_quant", None) is not None:
                raise ValueError(
                    "MongrelKV injection is unsupported when live KV cache quantization is enabled"
                )
            if (
                getattr(self.config, "spec_decode", "none") not in (None, "none")
                or getattr(self.config, "enable_suffix_decoding", False)
                or getattr(self, "spec_decode_runtime_method", None) is not None
            ):
                raise ValueError(
                    "MongrelKV injection is unsupported when speculative decoding is enabled"
                )
            from .mongrelkv import hydrate_rapid_prompt_cache

            hydrated_cache, remaining, cached_tokens, _summary = (
                hydrate_rapid_prompt_cache(
                    self.model,
                    request.prompt_token_ids,
                    request.mongrel_kv,
                )
            )
            request.cache_hit_type = "miss"
            request.prompt_cache = hydrated_cache
            request.cached_tokens = cached_tokens
            request.remaining_tokens = remaining
        elif pflash_compressed or request.sampling_params.prompt_logprobs is not None:
            request.cache_hit_type = "miss"
            request.remaining_tokens = request.prompt_token_ids
        elif self.block_aware_cache is not None:
            # Use paged cache. ``fetch_cache`` is transactional: it returns a
            # block table only after reconstruction succeeded, so a returned
            # hit always carries usable KV state.
            block_table, remaining = self.block_aware_cache.fetch_cache(
                request.request_id,
                request.prompt_token_ids,
            )
            if block_table and block_table.num_tokens > 0:
                # Returns the caches the committed transaction already built.
                reconstructed = self.block_aware_cache.reconstruct_cache(block_table)
                if reconstructed:
                    request.cache_hit_type = "hit"
                    request.prompt_cache = reconstructed
                    request.block_table = block_table
                    request.cached_tokens = block_table.num_tokens
                    request.shared_prefix_blocks = len(block_table.block_ids)
                    request.remaining_tokens = remaining
                    logger.debug(
                        f"Request {request.request_id}: paged cache hit, "
                        f"{request.cached_tokens} tokens in {request.shared_prefix_blocks} blocks, "
                        f"{len(remaining)} tokens remaining, cache reconstructed"
                    )
                else:
                    # Defensive: a committed fetch guarantees a
                    # reconstructable table, so this should be unreachable.
                    # Release the held refs and fall back to a full prefill.
                    self.block_aware_cache.release_cache(request.request_id)
                    request.cache_hit_type = "miss"
                    request.remaining_tokens = request.prompt_token_ids
                    logger.warning(
                        f"Request {request.request_id}: paged cache "
                        "reconstruction failed after committed fetch; "
                        "released refs and treating as miss"
                    )
            else:
                request.cache_hit_type = "miss"
                request.remaining_tokens = request.prompt_token_ids
        elif self.memory_aware_cache is not None:
            self._fetch_memory_aware_prefix(request, prefetched=_pflash_prefetched)
        elif self.prefix_cache is not None:
            # Use legacy prefix cache
            cache, remaining = self.prefix_cache.fetch_cache(request.prompt_token_ids)
            if cache:
                request.cache_hit_type = "hit"
                request.prompt_cache = cache
                request.cached_tokens = len(request.prompt_token_ids) - len(remaining)
                request.remaining_tokens = remaining
                logger.debug(
                    f"Request {request.request_id}: cache hit, "
                    f"{request.cached_tokens} tokens cached, "
                    f"{len(remaining)} tokens remaining"
                )
            else:
                request.cache_hit_type = "miss"
                request.remaining_tokens = request.prompt_token_ids
        else:
            request.cache_hit_type = "miss"
            request.remaining_tokens = request.prompt_token_ids

        # Add to tracking. D-M01-2X (0.8.2 dogfood, codex r10
        # BLOCKING follow-up): the cancellation dedupe ledgers
        # (``_cancelled_request_ids`` / ``_disconnect_abort_ids``)
        # are LIFETIME-PERSISTENT across the
        # abort+cleanup window (see ``remove_finished_request``
        # docstring for the multi-branch race repro). Clearing
        # them at fresh admit preserves the request_id-reuse
        # counting semantics — but the clear MUST run atomically
        # with the ``self.requests[...] = request`` commit, NOT
        # earlier in this method. An earlier clear (e.g. right
        # after the admission gate) would erase the prior
        # lifetime's dedupe even if tokenization / cache lookup /
        # PFlash compression subsequently raised, opening a
        # double-count window for the OLD lifetime should a late
        # ``abort_request`` arrive between the failed admit and
        # the next successful one. By gating the clear on the
        # same critical section as the actual commit, every
        # exception path between admission and tracking leaves
        # the ledger intact and the prior lifetime's dedupe
        # stays effective.
        self._commit_request(request)

        logger.debug(
            f"Added request {request.request_id} with {request.num_prompt_tokens} prompt tokens"
        )

    def _fetch_memory_aware_prefix(
        self,
        request: Request,
        *,
        prefetched: tuple[Any, list[int], float, str | None] | None = None,
    ) -> None:
        """Look the request's prompt up in the memory-aware prefix cache."""
        import time as _time

        store: Any = self.memory_aware_cache
        prompt: list[int] = request.prompt_token_ids or []
        if prefetched is None:
            _fetch_t0 = _time.monotonic()
            taken = None
            if getattr(request, "take_prefix_entry", False) is True:
                # One hand-over per request: a later lookup for the same
                # request must not move a second entry out of the cache.
                request.take_prefix_entry = False
                taken = store.take(prompt)
            if taken is not None:
                cache, remaining, match_type = taken
                request.taken_prefix_tokens = len(prompt) - len(remaining)
            elif self._keeps_taken_prefix(request, store, prompt):
                # The entry this request took over is no longer in the cache
                # to be found again; it already holds that state.
                self._reclaim_prefix_cache_for_prefill(request)
                return
            else:
                request.taken_prefix_tokens = 0
                if restoring := store.restore_bytes(prompt):
                    # The arrays read from disk come on top of what is held.
                    self._reclaim_prefix_cache_for_prefill(
                        request, cohort_need=restoring
                    )
                if self._restore_fits(restoring):
                    request._restore_needs_bytes = 0
                    cache, remaining = store.fetch(prompt)
                else:
                    # Looked up again once there is room, see
                    # ``_pop_waiting_for_admission``. With nothing running no
                    # memory will be freed: the prompt is read instead.
                    request._restore_needs_bytes = restoring if self.running else 0
                    cache, remaining = store.fetch(prompt, restore=False)
                match_type = store._last_match_type
            _fetch_dt = _time.monotonic() - _fetch_t0
        else:
            cache, remaining, _fetch_dt, match_type = prefetched
        request.cache_hit_type = match_type
        if cache:
            request.prompt_cache = cache
            request.cached_tokens = len(prompt) - len(remaining)
            request.remaining_tokens = remaining
            logger.info(
                f"[cache_fetch] request={request.request_id[:12]} HIT "
                f"prompt_tokens={len(prompt)} "
                f"cached={request.cached_tokens} remaining={len(remaining)} "
                f"time={_fetch_dt:.3f}s"
            )
        else:
            request.prompt_cache = None
            request._prompt_scoring_state = None
            request.cached_tokens = 0
            request.remaining_tokens = prompt
            logger.info(
                f"[cache_fetch] request={request.request_id[:12]} MISS "
                f"prompt_tokens={len(prompt)} "
                f"time={_fetch_dt:.3f}s entries={len(store._entries)}"
            )
        self._reclaim_prefix_cache_for_prefill(request)

    def _restore_fits(self, size: int) -> bool:
        """Whether ``size`` bytes can be loaded from disk now."""
        cap = self._resolve_metal_cap_bytes() if size else 0
        return cap <= 0 or self._current_metal_active_bytes() + size <= cap

    @staticmethod
    def _keeps_taken_prefix(request: Request, store: Any, prompt: list[int]) -> bool:
        """True when a repeated lookup has nothing longer than the prefix the
        request already took over. Decided from a probe, so no copy is made."""
        owned = getattr(request, "taken_prefix_tokens", 0)
        if not isinstance(owned, int) or owned <= 0 or request.prompt_cache is None:
            return False
        return bool(store.probe(prompt).matched_tokens <= owned)

    def _commit_request(self, request: Request) -> None:
        """Atomically publish a request to lifecycle truth and the run queue."""

        with self._request_state_lock():
            if getattr(self, "_generation_paused", False):
                commit_tokens: set[str] = getattr(
                    self, "_paused_admission_tokens", set()
                )
                token = getattr(request, "lifecycle_admission_token", None)
                if not isinstance(token, str) or token not in commit_tokens:
                    raise BackpressureError(
                        "generation is paused for a model lifecycle operation"
                    )
                commit_tokens.remove(token)
            self._cancelled_request_ids.discard(request.request_id)
            self._disconnect_abort_ids.discard(request.request_id)
            self._orphaned_running_candidates.pop(request.request_id, None)
            self.requests[request.request_id] = request
            request._read_start = self._fair_share.clock
            self._set_read_due(request)
            self.waiting.append(request)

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
                getattr(request, "lifecycle_admission_token", None)
                for request in self.requests.values()
                if getattr(request, "lifecycle_admission_token", None) is not None
            }
            pending = set(admission_tokens) - owned
            self._paused_admission_tokens = pending if mode == "wait" else set()
            self._paused_add_allowance = len(self._paused_admission_tokens)

    def request_ids_snapshot(self) -> tuple[str, ...]:
        """Return a lock-protected snapshot of queued and running IDs."""

        with self._cancel_counter_lock:
            return tuple(self.requests)

    def _request_state_lock(self):
        """Return the request lock, including for minimal test doubles."""

        lock = getattr(self, "_cancel_counter_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._cancel_counter_lock = lock
        return lock

    def abort_request(self, request_id: str) -> bool:
        """
        Queue request for abort. Thread-safe, called from any thread.

        The actual abort is deferred to the executor thread (inside step())
        to avoid race conditions with in-flight Metal GPU operations.

        Args:
            request_id: The request ID to abort

        Returns:
            True when an active/queued request was enqueued for abort, False
            when ``request_id`` is unknown to this scheduler. F-151 hardening:
            previously this method returned True unconditionally — including
            for arbitrary attacker-supplied strings — which let the route
            layer respond ``{"cancelled": true}`` for any id. The route uses
            the False return as the 404 signal.
        """
        # Consider the request "known" if it lives in any of: the canonical
        # ``requests`` dict (admitted but not finished), the BatchGenerator
        # uid map (admitted into a live batch — may already have been popped
        # from ``requests`` by an in-flight ``_cleanup_request``), the
        # ``running`` map (currently scheduled), or ``_pending_abort_ids``
        # (a concurrent abort enqueue made this method idempotent — return
        # True so a double-cancel doesn't 404 the second caller). We do NOT
        # treat ``finished_req_ids`` as "known" because the abort would be
        # a no-op and the route contract is "404 when already finished".
        # M-01 codex r1 BLOCKING #2 + r2 BLOCKING #1 + r6 BLOCKING #1:
        # the membership check AND the check-add-increment sequence
        # MUST be atomic together — checking ``request_id in
        # self.requests`` outside the lock leaves a window where
        # ``remove_finished_request`` can race in, pop ``self.requests``,
        # clear the dedupe ledger, and let THIS path then re-add the id
        # to ``_pending_abort_ids`` and increment ``num_requests_cancelled``
        # for an already-removed request lifetime. By re-validating
        # membership INSIDE the lock against the same maps
        # ``remove_finished_request`` mutates (``self.requests``) and
        # the abort-state maps (``request_id_to_uid`` / ``running`` /
        # ``_pending_abort_ids``), we guarantee:
        #   * any abort that passes the inside-lock predicate has a
        #     live referent that can't be popped concurrently;
        #   * the dedupe-ledger check + add + counter increment
        #     remain serialized across all callers.
        # The lock cost is negligible (microseconds per abort).
        with self._cancel_counter_lock:
            if not (
                request_id in self.requests
                or request_id in self.request_id_to_uid
                or request_id in self.running
                or request_id in self._pending_abort_ids
            ):
                logger.info(
                    "[abort_request] unknown request_id (rejected without enqueue)"
                )
                return False
            already_counted = request_id in self._cancelled_request_ids
            self._cancelled_request_ids.add(request_id)
            self._pending_abort_ids.add(request_id)
            if not already_counted:
                self.num_requests_cancelled += 1
        logger.info(f"[abort_request] {request_id[:12]} enqueued for deferred abort")
        return True

    def record_disconnect_abort(self, request_id: str) -> None:
        """M-01: attribute a previously-accepted abort to client disconnect.

        Called by ``_force_abort_request`` (service/helpers.py) AFTER
        the sync ``abort_request`` returned True (or the async fallback
        scheduled the abort), so the total counter was already bumped
        exactly once on the public entry-point. The ``request_id`` is
        recorded into the dedicated ``_disconnect_abort_ids`` set so
        concurrent disconnect-guard + finally belt-and-suspenders
        paths (both fire the helper) only attribute once per request
        — matching the once-per-request semantics of the total
        counter.

        Codex r1 BLOCKING #3: the check-add-increment sequence is
        serialized against the same ``_cancel_counter_lock`` that
        guards the total counter, because the disconnect_guard fires
        from up to three branches per disconnect across potentially
        different async tasks. Without the lock two threads could
        both observe ``request_id not in _disconnect_abort_ids`` and
        double-count the sub-counter. The lock cost is microseconds
        per call, negligible against the existing disconnect-path
        latency.

        Codex r7 NIT #3: validate against ``_cancelled_request_ids``
        BEFORE incrementing so a future caller (or a bug) that
        records a disconnect for an id the scheduler never accepted
        as a cancel cannot push the ``via_disconnect`` sub-counter
        above the total. The contract is now "disconnect
        attribution is only valid for ids the scheduler ALSO
        accepted via ``abort_request``"; ids not in the lifetime
        ledger silently no-op. This guarantees the dashboard
        invariant ``via_disconnect_total <= cancelled_total`` holds
        even on programmer error in callers that record without
        first hitting the public abort path.

        Safe to call from any thread, never raises. Empty / None ids
        are no-ops.
        """
        try:
            if not request_id:
                return
            with self._cancel_counter_lock:
                # Codex r7 NIT #3: gate on the lifetime ledger so
                # ``via_disconnect_total <= cancelled_total`` holds
                # by construction. Callers MUST hit
                # ``abort_request`` first; this method only
                # attributes a previously-accepted abort.
                if request_id not in self._cancelled_request_ids:
                    return
                if request_id not in self._disconnect_abort_ids:
                    self._disconnect_abort_ids.add(request_id)
                    self.num_requests_cancelled_via_disconnect += 1
        except Exception:  # pragma: no cover - belt-and-suspenders
            # Observability must never break a live disconnect path —
            # a counter that fails to advance is preferable to one
            # that escapes back through ``_force_abort_request`` and
            # masks the abort in the caller's exception handler.
            pass

    def _register_uid_processors(
        self,
        uid: int,
        request: Any,
        request_processors: list | None,
        grammar_lp: Any,
    ) -> None:
        """Record a uid's logits-processor bookkeeping at admission.

        Single source of truth for the per-tick realign guard (the COUNTERPART
        of :meth:`_forget_uid_grammar`). Both the scheduler's admission path and
        the realign unit tests call THIS method, so a regression in the recorded
        state (a dropped budget/grammar arm, a lost penalty list) fails a test
        rather than only surfacing on live hardware (codex #558 NIT).

        * ``uid_to_request_processors`` remembers EVERY uid that carries any
          processor (grammar + penalties), the authoritative list the realign
          rebuilds each slot from — immune to mlx-lm's stale-entry desync.
        * A grammar-carrying uid also registers the grammar's identity in the
          stateful-processor set (so a leaked slot can be scrubbed even after the
          uid finishes) and arms the guard.
        * A reasoning-budget uid arms the guard so its force-close ``</think>``
          processor is realigned every tick, AND registers the budget
          processor's identity in the SAME stateful set — a budget processor is
          per-request stateful (a ``</think>`` force-close latch), so if a
          finished budget uid's processor leaks into a stale positional slot
          after cancellation/truncation it must be tombstoned and scrubbed
          exactly like a leaked grammar (codex: track + tombstone budget like
          grammar). Its object already lives in ``uid_to_request_processors[uid]``
          too.
        """
        if request_processors:
            self.uid_to_request_processors[uid] = list(request_processors)
        if grammar_lp is not None:
            self._uids_with_grammar.add(uid)
            self._known_stateful_processors.add(id(grammar_lp))
            # Keep the object alive so its ``id()`` can't be reused by a
            # different object while it may still linger in a slot.
            self._stateful_processor_objs[id(grammar_lp)] = grammar_lp
        _rblp = getattr(request, "reasoning_budget_logits_processor", None)
        if _rblp is not None:
            self._uids_with_reasoning_budget[uid] = _rblp
            # Same tombstone/scrub treatment as grammar (see docstring): register
            # identity + keep the object alive so a leaked force-close processor
            # is scrubbed from a foreign slot and the guard stays armed for that
            # scrubbing tick.
            self._known_stateful_processors.add(id(_rblp))
            self._stateful_processor_objs[id(_rblp)] = _rblp
        _stlp = getattr(request, "suppressed_tokens_logits_processor", None)
        if _stlp is not None:
            self._uids_with_suppressed_tokens[uid] = _stlp
            self._known_stateful_processors.add(id(_stlp))
            self._stateful_processor_objs[id(_stlp)] = _stlp

    def _forget_uid_grammar(self, uid: int) -> None:
        """Drop #558 PR-3 per-uid processor state for a uid leaving the batch.

        Called from the abort + finish cleanup paths. Those paths remove ``uid``
        from the generation batch's ``uids`` *before* the next tick's realign,
        but mlx-lm's own positional ``logits_processors`` filter can lag by a
        tick and leave the just-finished STATEFUL processor (grammar OR
        reasoning-budget force-close) in a LEAKED slot. So we do NOT immediately
        forget its identity here: we TOMBSTONE it (keep it in
        ``_known_stateful_processors`` so the realign guard stays armed and still
        scrubs it) until the guard confirms it's absent from every live slot.
        This is what stops a finished budget uid's force-close processor from
        leaking onto a later no-processor request after the last budget uid
        disarms the guard (codex). Penalty-only uids carry no stateful processor
        and are simply dropped.
        """
        getattr(self, "_admission_prefill_uids", set()).discard(uid)
        self._uids_with_grammar.discard(uid)
        self._uids_with_reasoning_budget.pop(uid, None)
        self._uids_with_suppressed_tokens.pop(uid, None)
        procs = self.uid_to_request_processors.pop(uid, None)
        if not procs:
            return
        # A stateful processor (grammar/budget) in this uid's list that's still
        # referenced by ANOTHER live uid stays fully live; otherwise it becomes a
        # tombstone — still known (and thus still scrubbable) but pending removal
        # once no slot holds it. A request never shares its stateful processor, so
        # the cross-uid check is defensive; the tombstone is the load-bearing part.
        still_referenced: set[int] = set()
        for plist in self.uid_to_request_processors.values():
            for p in plist:
                if id(p) in self._known_stateful_processors:
                    still_referenced.add(id(p))
        for p in procs:
            pid = id(p)
            if pid in self._known_stateful_processors and pid not in still_referenced:
                self._stateful_tombstones.add(pid)

    def _realign_guard_armed(self) -> bool:
        """True when the per-tick logits-processor realign must run.

        Armed by any live GRAMMAR uid, a not-yet-flushed stateful tombstone, or
        any reasoning-BUDGET uid whose processor is still ACTIVE (has not yet
        forced ``</think>``). All carry a HARD per-token guarantee (a constrained
        tool call / a pending forced ``</think>``) that mlx-lm's positional
        ``logits_processors`` desync would silently violate, so their slots must
        be rebuilt from ``uid_to_request_processors`` every tick.

        A budget processor that has already ``_ended`` (thinking closed; now
        emitting the answer) is INERT — it returns logits unchanged — so it no
        longer needs its slot realigned, and keeping the guard armed for it would
        add an O(batch) rebuild to every remaining ANSWER token for no benefit
        (codex R10 #4). Disarming is safe: if such an inert processor later leaks
        into a foreign slot, applying it is a no-op, and when its uid finishes
        ``_forget_uid_grammar`` tombstones it — which re-arms the guard for the
        scrub tick. Penalty-only uids never arm it (plain decode hot path).

        This is the single source of truth for the arming condition so it can be
        unit-tested directly (a deleted budget arm fails a test rather than only
        surfacing on live hardware).
        """
        return bool(
            self._uids_with_grammar
            or self._stateful_tombstones
            or self._uids_with_suppressed_tokens
            or any(
                not getattr(p, "_ended", False)
                for p in self._uids_with_reasoning_budget.values()
            )
        )

    def _realign_grammar_logits_processors(self) -> None:
        """Rebuild the generation batch's ``logits_processors`` aligned to uids.

        #558 PR-3. mlx-lm's ``GenerationBatch`` stores ``logits_processors``
        as a positional per-uid list. When a NO-processor request finishes
        while a grammar request is mid-flight, a stale entry can survive the
        filter and DESYNC that list from ``uids`` — mlx-lm's ``_step`` then
        iterates ``range(len(uids))`` and applies the wrong (or no) processor,
        silently leaving an explicit ``required``/named call unconstrained.

        Rebuild strategy — authoritative, never lossy (codex #558-PR3):

          * ``uid_to_request_processors`` is the SOURCE OF TRUTH for EVERY live
            uid that carries any processor — grammar AND penalty-only. Each such
            slot is rebuilt verbatim from its stored list, so a bystander's
            repetition/frequency/presence penalties are preserved even when the
            positional list is length-desynced (previously those uids got ``[]``,
            silently deleting their penalties, because running requests are not
            re-inserted).
          * A uid we do NOT track genuinely has no processors, so its slot is
            ``[]``. This also scrubs any grammar processor (by identity, via the
            ``_known_stateful_processors`` set — which still contains tombstoned
            grammars whose owning uid finished, closing the cleanup-ordering
            gap) that leaked into that slot via a desync.

        After rebuilding, sweep tombstoned grammar identities: any that is now
        absent from every live slot is fully forgotten. This keeps the guard
        armed across the tick that finally drops a leaked grammar even when it
        was the LAST in-flight grammar.

        Idempotent and cheap: only writes back when something actually changed.
        """
        bg = getattr(self.batch_generator, "_generation_batch", None)
        if bg is None:
            # No generation batch == no live slots at all, so no tombstoned
            # grammar can be lingering in one. Flush them here too (codex
            # #558-PR3 nit): otherwise a finished grammar's processor + matcher
            # state would be retained indefinitely across an idle period where
            # the batch object itself is absent.
            self._flush_stateful_tombstones(present=set())
            return
        uids = getattr(bg, "uids", None)
        if not uids:
            # No live slots. A stale positional ``logits_processors`` list can
            # still linger here if the batch emptied its ``uids`` without the
            # filter dropping the parallel processor list (mlx-lm keys the two
            # separately). Left in place, the NEXT admitted plain request would
            # inherit a leaked grammar processor at position 0 and be silently
            # constrained (codex #558-PR3 blocking). A batch with zero uids must
            # carry zero processors — scrub the list to ``[]`` while the grammar
            # identities are still known, THEN forget the tombstones.
            existing = getattr(bg, "logits_processors", None)
            if existing:
                bg.logits_processors = []
            self._flush_stateful_tombstones(present=set())
            return
        existing = getattr(bg, "logits_processors", None)
        aligned = existing is not None and len(existing) == len(uids)
        rebuilt: list = []
        present_ids: set[int] = set()
        changed = not aligned
        for i, uid in enumerate(uids):
            authoritative = self.uid_to_request_processors.get(uid)
            if authoritative is not None:
                # Source of truth: rebuild this slot verbatim (grammar +
                # penalties). Copy so mlx-lm's in-place filters can't mutate
                # our stored list.
                slot = list(authoritative)
            else:
                # Untracked uid == no processors. Empty slot (which also drops
                # any grammar that leaked here via a desync).
                slot = []
            for p in slot:
                if id(p) in self._known_stateful_processors:
                    present_ids.add(id(p))
            # Detect whether this slot differs from what's there now.
            if not aligned or existing[i] != slot:
                changed = True
            rebuilt.append(slot)
        if changed:
            bg.logits_processors = rebuilt
        self._flush_stateful_tombstones(present=present_ids)

    def _flush_stateful_tombstones(self, present: set[int]) -> None:
        """Forget tombstoned grammar identities no longer in any live slot.

        A tombstone (see ``_forget_uid_grammar``) is a grammar whose owning uid
        has left the tracking maps but that may still linger in a leaked batch
        slot. Once the realign guard confirms it's absent from every live slot,
        it's safe to fully drop — releasing the id-reuse guard object too.
        """
        for pid in list(self._stateful_tombstones):
            if pid in present:
                continue
            self._stateful_tombstones.discard(pid)
            self._known_stateful_processors.discard(pid)
            self._stateful_processor_objs.pop(pid, None)

    def _process_pending_aborts(self) -> None:
        """Drain and process pending abort requests. Called from executor thread."""
        while self._pending_abort_ids:
            request_id = self._pending_abort_ids.pop()
            self._do_abort_request(request_id)

    def _reconcile_orphaned_running_requests(self) -> list[str]:
        """Reap running slots whose engine-side request was already released.

        ``EngineCore._cleanup_request`` removes the canonical ``requests``
        entry when a streaming consumer disconnects.  The scheduler normally
        consumes the corresponding deferred abort at the start of the next
        step.  Production issue #1759 demonstrated that relying on that single
        edge is not sufficient: after a rare disconnect race, the abort edge
        can be gone while ``running`` and the BatchGenerator uid remain.  The
        empty consumer can then be decoded forever and permanently occupies a
        ``max_num_seqs`` slot.

        After pending aborts have been drained, a running id missing from
        ``requests`` is impossible for a live request: normal completions are
        removed from ``running`` on the executor thread *before* engine cleanup,
        while disconnect cleanup deliberately removes ``requests`` first.  Use
        that invariant as a narrow executor-thread safety net and route cleanup
        through the same BatchGenerator-aware abort implementation.
        """
        with self._cancel_counter_lock:
            candidates = self._orphaned_running_candidates
            self._orphaned_running_candidates = {}
        orphaned = []
        for request_id, request in candidates.items():
            if self._do_abort_request(request_id, expected_orphan=request):
                orphaned.append(request_id)
                logger.warning(
                    "[abort_reconcile] reaped orphaned running request %s",
                    request_id[:12],
                )
        return orphaned

    def _do_abort_request(
        self, request_id: str, *, expected_orphan: Request | None = None
    ) -> bool:
        """Serialize abort cleanup and optionally bind it to one lifetime.

        The orphan reconciler crosses from engine cleanup back onto the
        scheduler thread.  An ID alone is insufficient because callers may
        reuse one after cleanup.  Validate the exact ``Request`` identity and
        perform the ID-based teardown while holding the same lock used by the
        admission commit, closing the check-to-abort window.
        """
        with self._cancel_counter_lock:
            if expected_orphan is not None and not (
                self.running.get(request_id) is expected_orphan
                and request_id not in self.requests
            ):
                return False
            return self._do_abort_request_impl(
                request_id,
                orphan_request=expected_orphan,
            )

    def _do_abort_request_impl(
        self,
        request_id: str,
        *,
        orphan_request: Request | None = None,
    ) -> bool:
        """
        Actually abort a request. Must be called from the executor thread.

        Handles the case where the request was already removed from
        self.requests by _cleanup_request() but still lives in the
        BatchGenerator (e.g. in _partial or active_batch).

        Args:
            request_id: The request ID to abort

        Returns:
            True if any cleanup was performed, False otherwise
        """
        # Engine cleanup deliberately removes the canonical request before the
        # orphan reconciler reaps its still-running batch slot. Preserve that
        # exact, identity-validated lifetime for cancellation accounting.
        self._fair_share.leave(request_id)
        request = orphan_request or self.requests.get(request_id)
        was_waiting = False
        was_running = False
        removed_from_batch = False

        # Remove from waiting queue.
        # When request is not None we can remove by identity; when it's None
        # (already popped by _cleanup_request) we must scan by request_id so
        # the deque entry doesn't survive the abort.
        if request is not None and request.status == RequestStatus.WAITING:
            was_waiting = True
            try:
                self.waiting.remove(request)
            except ValueError:
                pass
        elif request is None:
            # Scan waiting deque by request_id — request object was already
            # removed from self.requests but may still sit in the deque.
            for waiting_req in list(self.waiting):
                if waiting_req.request_id == request_id:
                    was_waiting = True
                    try:
                        self.waiting.remove(waiting_req)
                    except ValueError:
                        pass
                    break

        # Remove from running (BatchGenerator) — do this even if request
        # was already cleaned up from self.requests, because the UID may
        # still be live inside the BatchGenerator (_partial / active_batch).
        if request_id in self.request_id_to_uid:
            was_running = True
            uid = self.request_id_to_uid[request_id]
            if self.batch_generator is not None:
                self.batch_generator.remove([uid])
                removed_from_batch = True
            del self.uid_to_request_id[uid]
            self._hybrid_checkpoints.pop(uid, None)
            # #558 PR-3: drop the aborted uid's grammar processor state (the
            # uid is already out of the batch via ``remove`` above).
            self._forget_uid_grammar(uid)
            del self.request_id_to_uid[request_id]

        if request_id in self.running:
            del self.running[request_id]

        # Credit in-flight tokens so dashboard metrics stay accurate
        # (without this, aborted requests' tokens vanish from /v1/status).
        if request is not None and request.num_output_tokens > 0:
            self.total_completion_tokens += request.num_output_tokens
            self.total_prompt_tokens += request.num_prompt_tokens

        if request is not None:
            self.performance.record_cancelled_performance(request)
            request._prefill_memory_sampled = False
            request.set_finished(RequestStatus.FINISHED_CANCELLED)
            # Release cache references so Metal buffers can be freed
            request.prompt_cache = None
            request._prompt_scoring_state = None
            request._extracted_cache = None
        if self.block_aware_cache is not None:
            # A cancelled request stores nothing, so nothing owns the block
            # refs its fetch hit acquired — release them here. Idempotent
            # (safe if _cleanup_finished releases again later).
            self.block_aware_cache.release_cache(request_id)
        self.finished_req_ids.add(request_id)
        self._cleanup_detokenizer(request_id)

        # M-01 codex r4 BLOCKING #1: do NOT discard the dedupe
        # ledgers here. The text scheduler intentionally keeps the
        # ``Request`` object in ``self.requests`` between
        # ``_do_abort_request`` and the later
        # ``remove_finished_request`` call (engine_core cleanup),
        # so ``abort_request`` would still observe
        # ``request_id in self.requests`` and admit a redundant
        # enqueue. Discarding the dedupe ledger HERE would let
        # that redundant enqueue double-count the same request
        # lifetime. The discard happens in ``remove_finished_request``
        # instead — by which point the request has truly left every
        # admit-able map and a fresh ``abort_request`` could only
        # land via a new admit() with the same id (a distinct
        # lifetime).

        # Flush Metal encoders after removing arrays from batch
        mx.clear_cache()

        logger.info(
            f"[abort_request] {request_id[:12]} ABORTED "
            f"was_waiting={was_waiting} was_running={was_running} "
            f"removed_from_batch={removed_from_batch} "
            f"remaining_running={len(self.running)} remaining_waiting={len(self.waiting)}"
        )
        return True

    def has_requests(self) -> bool:
        """Check if there are any pending or running requests."""
        return bool(self.waiting or self.running)

    def get_num_waiting(self) -> int:
        """Get number of waiting requests."""
        return len(self.waiting)

    def get_num_running(self) -> int:
        """Get number of running requests."""
        return len(self.running)

    def _discard_prefill_cache(self, request: Request) -> None:
        """Release fetched cache ownership before pricing a cold fallback."""
        block_aware_cache = getattr(self, "block_aware_cache", None)
        if block_aware_cache is not None:
            block_aware_cache.release_cache(request.request_id)
        request.prompt_cache = None
        request.block_table = None
        request.shared_prefix_blocks = 0
        request.cached_tokens = 0
        request.remaining_tokens = request.prompt_token_ids
        request.shared_prefix_snapshot_at = 0

    def _resolve_exact_hit_tokens(self, request) -> list:
        """Resolve ``tokens_to_process`` for an exact cache hit (remaining == []).

        A warm exact-repeat re-forwards the last prompt token; to stay
        byte-equal to a cold prefill the saved cache must be trimmed by 1 (it
        un-writes the doubled last token). That trim requires EVERY layer to be
        trimmable. A rotated ``RotatingKVCache`` (sliding-window: Gemma 4 /
        GPT-OSS, once ``offset >= max_size`` → ``is_trimmable()`` False) is NOT
        trimmable, and ``RotatingKVCache.trim`` cannot un-write the rotated slot
        — so a skipped trim would double-count the last token and drift the
        first generated token (verified on gpt-oss-20b: a borderline-confidence
        greedy token can flip).

        Correctness-first fallback: on a non-trimmable exact hit, drop the
        reused cache and full-prefill (byte-equal to cold by construction). The
        agent-loop win — a stable prefix + a NEW suffix (prefix-EXTENSION,
        remaining >= 1) — is trim-free and already byte-exact, handled by the
        caller's ``elif request.remaining_tokens`` branch and untouched by this
        fallback. Only an identical re-request of a rotated prompt loses reuse.
        """
        tokens_to_process = request.prompt_token_ids[-1:]
        if request.prompt_cache is None:
            return tokens_to_process
        try:
            from mlx_lm.models.cache import (
                can_trim_prompt_cache,
                trim_prompt_cache,
            )

            if can_trim_prompt_cache(request.prompt_cache):
                trim_prompt_cache(request.prompt_cache, 1)
            else:
                logger.debug(
                    "[cache_fetch] exact-hit on non-trimmable "
                    "(rotated sliding-window) cache for request=%s: "
                    "trim(1) impossible, full-prefilling to stay "
                    "byte-equal to cold",
                    request.request_id[:12],
                )
                self._discard_prefill_cache(request)
                tokens_to_process = request.prompt_token_ids
        except Exception as _trim_exc:  # noqa: BLE001
            # Any trim failure (inspection raised, or a partial/half-applied
            # trim) leaves the reused cache in an unknown state. Re-forwarding
            # only the last token on top of an un-trimmed cache reintroduces the
            # exact-hit drift this helper exists to prevent, so fall back to the
            # SAME cold full-prefill as the non-trimmable branch — byte-equal to
            # cold by construction, never drifting.
            logger.debug(
                "[cache_fetch] exact-hit trim(1) failed for "
                "request=%s: %s (dropping reused cache and full-prefilling "
                "to stay byte-equal to cold)",
                request.request_id[:12],
                _trim_exc,
            )
            self._discard_prefill_cache(request)
            return request.prompt_token_ids
        return tokens_to_process

    def _prefill_tile_rows(self) -> int:
        """Rows the prefill's matmuls are quantized to, 1 when there is none.

        MLX feeds prompt rows to its quantized matmuls in tiles, so a segment
        of ``n`` tokens costs ``ceil(n / tile)`` tiles rather than ``n`` tokens
        of work.  One 17408x5120 4-bit projection takes 1074us for any row
        count from 13 to 32 and 2116us from 33 to 64 on an M4 Pro (359us and
        681us on an M3 Ultra -- same steps, different constants), and the whole
        27B model inherits it: 32 prompt tokens prefill in 336ms, 33 in 640ms.

        Only quantized weights are known to step at 32.  A checkpoint with no
        quantized parameters keeps its exact boundary rather than forfeiting
        reuse for a tile that has not been measured.
        """
        tile = self._prefill_tile_rows_cached
        if tile is not None:
            return tile
        try:
            import mlx.core as mx
            from mlx.utils import tree_flatten

            # The packing dtype is the fact worth testing: MLX stores
            # quantized weights as uint32 words of packed values, and nothing
            # else in a checkpoint is a uint32 parameter.  A parameter *named*
            # ``scales`` proves nothing by itself.
            quantized = any(
                isinstance(param, mx.array) and param.dtype == mx.uint32
                for _, param in tree_flatten(self.model.parameters())
            )
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            # A model this traversal cannot read is not evidence of anything,
            # so answer conservatively but do NOT cache it: a transient failure
            # during initialization would otherwise disable alignment for the
            # process lifetime.
            logger.debug(
                "[prefill_tile] weight inspection failed, assuming unquantized "
                "for this request: %r",
                exc,
            )
            return 1
        tile = _PREFILL_TILE_ROWS if quantized else 1
        self._prefill_tile_rows_cached = tile
        return tile

    @staticmethod
    def _extra_prefill_tiles(split: int, pending: int, tile: int) -> int:
        """Tiles a prefill split at ``split`` costs beyond one unsplit pass."""

        def tiles(count: int) -> int:
            return -(-count // tile)

        return tiles(split) + tiles(pending - split) - tiles(pending)

    def _tile_aligned_boundary(self, request: Request, boundary: int) -> int:
        """Round a snapshot boundary down so its prefill stays whole-tile.

        The boundary is an absolute prompt offset, but what the prefill is
        charged for is the segment after the reused prefix, so the rounding is
        applied there and translated back -- flooring the absolute offset would
        instead walk the snapshot backwards into the reused prefix on every
        continuing turn.  A split at a tile multiple is exactly free
        (``b / q + ceil((n - b) / q) == ceil(n / q)`` for ``b % q == 0``); an
        unaligned one costs a whole extra tile, which on a single-tile prompt
        doubles TTFT.  Rounding trades at most ``q - 1`` tokens of next-turn
        reuse for that.

        A segment shorter than one tile is dropped entirely: reusing it later
        saves one tile at most, while splitting for it spends one tile on every
        request, including the ones that never get a follow-up.  Dropping it
        also hands the request to the bounded N-1 fallback below, which costs a
        single extra one-token forward and covers the whole prompt rather than a
        fraction of it.
        """
        cached = request.cached_tokens or 0
        local = boundary - cached
        if local <= 0:
            # Already inside the reused prefix: the prefill is not segmented
            # for this boundary, so there is no tile to align.
            return boundary
        tile = self._prefill_tile_rows()
        # A tile multiple is always free, but it is not the only free split:
        # 33 pending tokens cost two tiles whether or not they are split at 1,
        # because both halves round up into tiles the unsplit pass also pays
        # for.  Keep any split that costs nothing -- it is strictly more reuse
        # than the rounded one.
        pending = max(len(request.prompt_token_ids or []) - cached, local + 1)
        if self._extra_prefill_tiles(local, pending, tile) == 0:
            return boundary
        aligned = local - (local % tile)
        if aligned <= 0:
            return 0
        return cached + aligned

    def _shared_prefix_local_split(self, request: Request, pending: int) -> int | None:
        """Where to split the pending prefill so a snapshot can be stored at
        the end of the span this prompt shares with a stored entry.

        A prompt can share a long prefix with a stored entry and still not
        resume from it: prompt state that cannot be rewound is only reusable at
        the exact length it was stored at. Storing a snapshot where the shared
        span ends lets the next prompt with that prefix resume there. Returns
        the split as an offset into the pending tokens, or None.
        """
        request.shared_prefix_snapshot_at = 0
        store: Any = getattr(self, "memory_aware_cache", None)
        prompt = request.prompt_token_ids or []
        if store is None or _skip_prefix_cache(request) or pending <= 1:
            return None
        cached = int(request.cached_tokens or 0)
        shared = min(store.shared_prefix_length(prompt), len(prompt) - 1)
        if shared - cached < _SHARED_PREFIX_SNAPSHOT_MIN_TOKENS:
            return None
        # A split at a tile multiple costs the prefill nothing.
        local = int(shared - cached)
        local -= local % self._prefill_tile_rows()
        if not 0 < local < pending:
            return None
        request.shared_prefix_snapshot_at = cached + local
        return local

    def _snapshot_shared_prefix_segments(self, prompt_responses) -> None:
        """Store a snapshot when a prefill reaches the split armed by
        ``_shared_prefix_local_split``."""
        generator: Any = self.batch_generator
        if self.memory_aware_cache is None or not prompt_responses:
            return
        due: dict[int, Request] = {}
        for resp in prompt_responses:
            if getattr(resp, "end_of_prompt", False) or not getattr(
                resp, "end_of_segment", False
            ):
                continue
            request = self.requests.get(self.uid_to_request_id.get(resp.uid, ""))
            position = int(getattr(request, "shared_prefix_snapshot_at", 0) or 0)
            progress = getattr(resp, "progress", None)
            if (
                request is None
                or position <= 0
                or getattr(request, "output_token_ids", None)
                or not isinstance(progress, tuple)
                or not progress
                or progress[0] != position - int(request.cached_tokens or 0)
            ):
                continue
            due[resp.uid] = request
        if not due:
            return
        try:
            extracted = generator.extract_cache(list(due))
        except Exception as exc:
            logger.debug("[shared_prefix_snapshot] extract_cache failed: %s", exc)
            return
        for uid, payload in extracted.items():
            request = due.get(uid)
            if request is None or not (
                isinstance(payload, tuple) and len(payload) == 2
            ):
                continue
            position = int(request.shared_prefix_snapshot_at)
            # One attempt per request, whatever the outcome.
            request.shared_prefix_snapshot_at = 0
            states = self._extract_cache_states(payload[0])
            reconstructed = (
                self._reconstruct_cache_from_states(states) if states else None
            )
            if not reconstructed:
                continue
            self._attach_hybrid_checkpoints(uid, reconstructed, length=position)
            try:
                stored = self.memory_aware_cache.store(
                    list((request.prompt_token_ids or [])[:position]),
                    reconstructed,
                    evict_prefixes=False,
                    **_cache_persist_kwargs(request),
                )
            except Exception as exc:
                logger.debug("[shared_prefix_snapshot] store failed: %s", exc)
                continue
            if stored:
                logger.info(
                    "[shared_prefix_snapshot] request=%s saved %d tokens at the "
                    "end of a shared prefix",
                    request.request_id[:12],
                    position,
                )

    def _resolve_snapshot_boundary(self, request: Request, *, batch: int = 1) -> int:
        """Return a usable prompt boundary, arming N-1 reuse when needed.

        A caller-provided boundary must lie strictly inside the scheduler's
        actual tokenized prompt.  Treat an out-of-range value as absent so it
        cannot suppress the bounded N-1 fallback for non-trimmable caches.
        """
        if _skip_prefix_cache(request):
            skipped_state: Any = request
            skipped_state._cache_snapshot_boundary = 0
            return 0
        prompt_tokens = request.prompt_token_ids or []
        if self.config.non_trimmable_exact_prefix_reuse and skip_prefix_boundary(
            self.model,
            len(prompt_tokens) - (request.cached_tokens or 0),
            mode="mtp" if self.config.spec_decode == "mtp" else "plain",
            batch=batch,
        ):
            # Explicit zero also disables callback fallback to prefix_boundary.
            skipped_state: Any = request
            skipped_state._cache_snapshot_boundary = 0
            return 0
        if getattr(request, "_cache_snapshot_boundary", None) == 0:
            skipped_state = request
            del skipped_state._cache_snapshot_boundary
        snapshot_boundary = int(getattr(request, "prefix_boundary", 0) or 0)
        # The snapshot machinery reads ``_cache_snapshot_boundary`` and falls
        # back to the caller's ``prefix_boundary``, so a boundary moved below
        # has to be recorded -- and only then, so an untouched boundary keeps
        # reading through to the caller's value.
        override_boundary = False
        if snapshot_boundary >= len(prompt_tokens):
            logger.debug(
                "[boundary_snapshot] ignoring out-of-range boundary "
                "request=%s boundary=%d prompt_tokens=%d",
                request.request_id[:12],
                snapshot_boundary,
                len(prompt_tokens),
            )
            snapshot_boundary = 0
        elif snapshot_boundary > 0 and not request.exact_prefix_boundary:
            aligned_boundary = self._tile_aligned_boundary(request, snapshot_boundary)
            override_boundary = aligned_boundary != snapshot_boundary
            snapshot_boundary = aligned_boundary

        if (
            snapshot_boundary <= 0
            and self.memory_aware_cache is not None
            and getattr(self.config, "hybrid_cache_entries", 0) > 0
            and getattr(self.config, "non_trimmable_exact_prefix_reuse", False)
            and not request.prompt_cache
            and len(prompt_tokens) > 1
        ):
            snapshot_boundary = len(prompt_tokens) - 1
            override_boundary = True
            request._cache_snapshot_is_internal = True
            logger.debug(
                "[boundary_snapshot] armed internal N-1 boundary request=%s "
                "boundary=%d prompt_tokens=%d",
                request.request_id[:12],
                snapshot_boundary,
                len(prompt_tokens),
            )
        if override_boundary:
            request._cache_snapshot_boundary = snapshot_boundary
        # A nearby live boundary restored for this request deserves the same
        # retention as a freshly captured one. Do this after split planning:
        # tile alignment may discard the caller's proposed new boundary.
        cached = int(request.cached_tokens or 0)
        caller_boundary = int(getattr(request, "prefix_boundary", 0) or 0)
        if (
            self.memory_aware_cache is not None
            and cached > 0
            and cached <= caller_boundary < len(prompt_tokens)
            and 0 < len(prompt_tokens) - cached <= _BOUNDARY_SUPERSEDES_PROMPT_MAX_GAP
            and snapshot_boundary <= cached
            and request.prompt_cache
            and _cache_has_non_trimmable(request.prompt_cache)
        ):
            store = self.memory_aware_cache
            with store._lock:  # noqa: SLF001 — atomic cache entry lookup
                entry = store._entries.get(tuple(prompt_tokens[:cached]))  # noqa: SLF001
                retained = entry is not None and entry.message_boundary
            if retained:
                # Snapshot lifecycle metadata is attached dynamically to requests.
                retained_state: Any = request
                retained_state._cache_snapshot_boundary = cached
                retained_state._cache_snapshot_stored = True
                retained_state._cache_snapshot_restored = True
                retained_state._cache_snapshot_is_internal = False
                retained_state._boundary_snapshot_taken = True
        return snapshot_boundary

    def _max_running_sequences(self) -> int:
        """Return the batch width supported by the live speculative runtime.

        Before the lazy MTP install gate runs, admit one request so an
        unsupported batch cannot form.  The legacy verifier stays at B=1.
        A continuous coordinator may expose its attested lane capacity only
        after both the routing and runtime capability gates have installed;
        a definitive gate miss restores the operator's ordinary-decode width.
        """
        if getattr(self.config, "spec_decode", "none") != "mtp":
            return self.config.max_num_seqs
        if not getattr(self, "spec_decode_runtime_attempted", False):
            return 1
        if getattr(self, "spec_decode_runtime_method", None) == "mtp":
            batch_generator = getattr(self, "batch_generator", None)
            router = getattr(batch_generator, "_continuous_mtp_router", None)
            runtime = getattr(batch_generator, "_continuous_mtp_runtime", None)
            router_config = getattr(router, "config", None)
            runtime_capabilities = getattr(runtime, "capabilities", None)
            if router_config is None or runtime_capabilities is None:
                # The singleton verifier yields to waiting requests at its
                # next token boundary, after which the batch decodes them
                # together; admitting them is therefore safe at full width.
                if callable(
                    getattr(batch_generator, "_mtp_vendored_requeue_owner", None)
                ):
                    return self.config.max_num_seqs
                return 1
            fixed_core = all(
                getattr(runtime_capabilities, name, False) is True
                for name in (
                    "target_return_hidden",
                    "mtp_return_hidden",
                    "confirmed_target_forward",
                    "ragged_rollback",
                    "atomic_cache_commit",
                )
            )
            if getattr(self.config, "mtp_continuous_batching", False) and fixed_core:
                try:
                    capacity = max(
                        1,
                        min(
                            int(self.config.max_num_seqs),
                            int(router_config.max_lanes),
                        ),
                    )
                except (AttributeError, TypeError, ValueError):
                    # Optional speculative acceleration must fail closed.
                    pass
                else:
                    driver = getattr(batch_generator, "_continuous_mtp_driver", None)
                    if driver is None:
                        # Collect the initial wave even for fixed-membership
                        # mode. The router's min_batch_lanes gate decides
                        # whether it becomes a continuous cohort or remains on
                        # the singleton verifier.
                        return capacity
                    if (
                        getattr(self.config, "mtp_allow_dynamic_membership", False)
                        and getattr(router_config, "allow_dynamic_membership", False)
                        and getattr(runtime_capabilities, "dynamic_membership", False)
                        and getattr(driver, "dynamic_membership", False)
                    ):
                        return capacity
                    # A live fixed cohort may drain but must not admit a new
                    # row into the same generator. Re-open capacity only after
                    # the coordinator clears the driver between transactions.
                    return len(getattr(self, "running", ()))
            return 1
        return self.config.max_num_seqs

    def _prefill_leader_for(self, request: Request) -> Request | None:
        """A running request whose prompt state this one should wait for.

        Two prompts that share a long prefix and prefill side by side each
        pay for the shared part, and a prefill batch costs about the sum of
        its rows. Holding the later one until the earlier one stores its
        prompt state lets it resume from that state instead. The hold is
        taken only when it cannot lose: the tokens it saves must cover the
        extra prompt the earlier request still has to process.
        """
        min_tokens = getattr(self.config, "shared_prefix_wait_tokens", 0) or 0
        prompt = request.prompt_token_ids or []
        if (
            min_tokens <= 0
            or getattr(self, "memory_aware_cache", None) is None
            or not prompt
            or _skip_prefix_cache(request)
            or request.prefix_wait_done
        ):
            return None
        own_work = (
            len(prompt)
            if request.remaining_tokens is None
            else len(request.remaining_tokens)
        )
        cached = len(prompt) - own_work
        for leader in self.running.values():
            leader_prompt = leader.prompt_token_ids or []
            if (
                leader.num_output_tokens > 0
                or not leader_prompt
                or _skip_prefix_cache(leader)
            ):
                continue
            gain = _common_prefix_len(prompt, leader_prompt) - cached
            leader_work = (
                len(leader_prompt)
                if leader.remaining_tokens is None
                else len(leader.remaining_tokens)
            )
            if gain < min_tokens:
                continue
            # Best case: the earlier request stores its state where the shared
            # part ends, and this one resumes as soon as that point is read.
            if (
                leader.serve_priority != "background"
                or request.serve_priority == "background"
            ) and self._share_prompt_state_at(leader, gain + cached):
                return leader
            if gain > leader_work - own_work:
                return leader
        return None

    def _share_prompt_state_at(self, leader: Request, shared: int) -> bool:
        """Have ``leader`` store its prompt state ``shared`` tokens in."""
        bg = getattr(self, "batch_generator", None)
        if bg is None or not hasattr(bg, "_currently_processing"):
            return False
        cached = int(leader.cached_tokens or 0)
        local = min(shared, len(leader.prompt_token_ids or []) - 1) - cached
        local -= local % self._prefill_tile_rows()
        armed = int(leader.shared_prefix_snapshot_at or 0)
        if armed and armed <= cached + local:
            return armed >= self.config.shared_prefix_wait_tokens
        if local <= 0 or not split_unread_segment(
            bg, cast(int, leader.batch_uid), local
        ):
            return False
        leader.shared_prefix_snapshot_at = cached + local
        return True

    def _parked_prefill_rows(self) -> list[tuple[Request, int]]:
        """Prompts set aside partly read, with the tokens already read."""
        parked = dict(parked_rows(getattr(self, "batch_generator", None)))
        if not parked:
            return []
        return [
            (req, parked[req.batch_uid])
            for req in self.running.values()
            if req.batch_uid in parked
        ]

    def _read_order(self, request: Request) -> tuple[bool, float]:
        """Sort key for whose prompt is read next: lower goes first.

        Interactive before background, then the prompt that fair side-by-side
        reading would finish first.
        """
        background = self._waiting_priority(request, time.monotonic())
        return background, request._read_due

    def _set_read_due(self, request: Request) -> None:
        """Place ``request`` in the reading order, never further back."""
        unread = _prompt_len(request) - request.cached_tokens
        if request._read_start + unread < request._read_due:
            request._read_due = self._fair_share.join(
                request.request_id, request._read_start, unread
            )

    def _may_read_before(
        self, request: Request, rows: list[tuple[Request, int]]
    ) -> bool:
        """Whether ``request`` goes ahead of the partly read ``rows``."""
        own = self._read_order(request)
        return all(own < self._read_order(row) for row, _ in rows)

    def _record_prompt_progress(self, prompt_responses: Any) -> None:
        """Keep each prompt's read position where the status route can see it."""
        for resp in prompt_responses:
            request = self.running.get(self.uid_to_request_id.get(resp.uid, ""))
            progress = getattr(resp, "progress", None)
            if request is not None and isinstance(progress, tuple) and progress:
                request._prompt_tokens_read = int(progress[0])

    def _resume_parked_prefill(self) -> None:
        """Continue the first parked prompt once nothing else is being read."""
        bg: Any = self.batch_generator
        rows = self._parked_prefill_rows()
        if rows and not self._prefill_memory_rows():
            first = min(rows, key=lambda row: self._read_order(row[0]))
            resume_prefill(bg, cast(int, first[0].batch_uid))
            for row, _ in self._prefill_memory_rows():
                row._read_paused = False

    def _pop_waiting_for_admission(self) -> Request | None:
        """Next waiting request in arrival order that is not held behind a
        running prefill of the same prefix (see ``_prefill_leader_for``).

        A held request follows the one request it was held for: it is
        released when that request emits its first token (its prompt state
        is stored just before) or leaves, and is never held again.
        """
        selected = None
        now = time.monotonic()
        waiting = list(self.waiting)
        for request in waiting:
            if request.prefix_wait_leader is None:
                if request._restore_needs_bytes and (
                    not self.running or self._restore_fits(request._restore_needs_bytes)
                ):
                    self._fetch_memory_aware_prefix(request)
                    self._set_read_due(request)
                continue
            leader = self.running.get(request.prefix_wait_leader)
            if (
                leader is None
                or leader.num_output_tokens > 0
                or (
                    request.prefix_wait_snapshot
                    and leader.shared_prefix_snapshot_at == 0
                )
            ):
                request.prefix_wait_leader = None
                request.prefix_wait_done = True
                self._fetch_memory_aware_prefix(request)
                self._set_read_due(request)
        if can_park_prefills(getattr(self, "batch_generator", None)):
            waiting.sort(key=self._read_order)
        for request in waiting:
            if selected is not None and self._waiting_priority(request, now):
                continue
            if request.prefix_wait_leader is not None:
                continue
            leader = self._prefill_leader_for(request)
            if leader is not None:
                request.prefix_wait_leader = leader.request_id
                request.prefix_wait_snapshot = leader.shared_prefix_snapshot_at > 0
                self._shared_prefix_waits = getattr(self, "_shared_prefix_waits", 0) + 1
                continue
            selected = request
            if not self._waiting_priority(request, now):
                break
        if selected is not None:
            self.waiting.remove(selected)
        return selected

    def _prefill_memory_rows(self) -> list[tuple[Request, int]]:
        """Live prompt rows, including inserts not yet consumed by mlx-lm."""
        bg = self.batch_generator
        if bg is None:
            return []
        processed = dict(
            zip(
                getattr(getattr(bg, "_prompt_batch", None), "uids", ()),
                (int(seq[1]) for seq in getattr(bg, "_currently_processing", ())),
            )
        )
        processed.update(
            (seq[0], 0) for seq in getattr(bg, "_unprocessed_sequences", ())
        )
        return [
            (req, processed[req.batch_uid])
            for req in self.running.values()
            if req.batch_uid in processed
        ]

    def _prefill_workspace_units(self, request: Request) -> int:
        # Bound the entire trajectory, including the last chunk's attention
        # offset. A prefix hit reduces KV growth, never the attention context.
        context = max(1, _prompt_len(request))
        remaining = max(1, context - request.cached_tokens)
        chunk = min(self.config.prefill_step_size, remaining)
        return chunk * context

    def _bounded_prefill_enabled(self) -> bool:
        """The recurrent text layouts whose smaller KV exposes prefill peaks."""
        return (
            getattr(self, "_mllm_context_accounting", False)
            and getattr(self, "model", None) is not None
            and self._resolve_kv_fixed_baseline_bytes() > 0
            and self._kv_sliding_slot_bytes == 0
        )

    def _mllm_kv_growth_reserve(self, context: int, growth: int) -> int:
        """Extra full-attention buffer during MLLM lazy KV growth/evaluation.

        mlx_vlm.models.cache.KVCache.update_and_fetch concatenates the old
        buffer with 256-slot growth blocks. Old and new buffers can coexist
        until the chunk's cache-state eval finishes. Reserve a second buffer
        and round BOTH buffers up; recurrent state is not duplicated here.
        mlx_lm has the same growth algorithm: this is a conservative reserve
        for the measured MLLM failure, not a claim of MTP preallocation.
        """
        if not self._bounded_prefill_enabled() or context <= 0:
            return 0
        slots = ((context + 255) // 256) * 256
        return growth * (2 * slots - context)

    def _prefill_memory_context(
        self,
        estimate: KVFootprintEstimate,
        available: int,
        native_context: int | None = None,
        *,
        chunk_size: int | None = None,
    ) -> int | None:
        upper = memory_fit_context(estimate, available, native_context)
        if upper is None or not self._bounded_prefill_enabled():
            return upper
        configured = getattr(self, "_mllm_prefill_step_size", 8192)
        lo, hi = 0, upper
        while lo < hi:
            mid = (lo + hi + 1) // 2
            chunk = (
                chunk_size
                if chunk_size is not None
                else self._largest_fitting_prefill_chunk(
                    mid, configured, available, estimate
                )
            )
            peak = (
                estimate.fixed_baseline_bytes
                + estimate.per_token_growth_bytes * mid
                + self._mllm_kv_growth_reserve(mid, estimate.per_token_growth_bytes)
                + self._prefill_workspace_at(mid, min(chunk, mid))
            )
            if chunk > 0 and peak < available:
                lo = mid
            else:
                hi = mid - 1
        return lo or None

    def _largest_fitting_prefill_chunk(
        self,
        context: int,
        configured_chunk: int,
        available: int,
        estimate: KVFootprintEstimate,
    ) -> int:
        """Keep the dispatch default if it fits, else find the largest safe chunk.

        Keep at least 64 rows for the recurrent kernels (or the operator's
        smaller chunk). Zero means even that minimum cannot fit.
        """
        from .mllm_prefill import effective_mllm_prefill_chunk

        configured_chunk = effective_mllm_prefill_chunk(configured_chunk)
        remaining = (
            available
            - estimate.fixed_baseline_bytes
            - estimate.per_token_growth_bytes * context
            - self._mllm_kv_growth_reserve(context, estimate.per_token_growth_bytes)
        )

        def fits(chunk: int) -> bool:
            return self._prefill_workspace_at(context, min(context, chunk)) < remaining

        if fits(configured_chunk):
            return configured_chunk
        lo, hi = min(64, configured_chunk), configured_chunk - 1
        if not fits(lo):
            return 0
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _prefill_chunk_for_context(self, context: int, configured_chunk: int) -> int:
        """Use the same chunk search as the advertised capacity."""
        chunk = max(1, int(configured_chunk))
        if not self._bounded_prefill_enabled():
            return chunk
        cap = self._resolve_metal_cap_bytes()
        resident = max(
            getattr(self, "_model_weights_bytes", 0) or 0,
            getattr(self, "_steady_resident_bytes", 0) or 0,
        )
        if cap <= 0:
            return chunk
        estimate = KVFootprintEstimate(
            self._resolve_kv_bytes_per_token(),
            self._resolve_kv_fixed_baseline_bytes(),
            0,
            0,
        )
        return self._largest_fitting_prefill_chunk(
            context, chunk, cap - resident, estimate
        )

    def _mllm_prefill_chunk(
        self,
        prompt_tokens: int,
        max_tokens: int,
        configured_chunk: int,
        *,
        chunkable: bool,
        cached_tokens: int = 0,
        reclaim: Any = None,
        idle: bool = False,
        adaptive_only: bool = False,
    ) -> int:
        """Guard the shared-weight MLLM lane with the same prefill budget.

        MLLM can only split ordinary text safely. Other forwards must reserve
        their real query length, rather than claim the text chunk's peak.
        Called on the shared model worker before the first forward.
        """
        # Subsequent chunks already passed admission. Sample live Metal/RSS
        # pressure through the text lane's selector; the caller retains the
        # smaller result for this request so pressure relief cannot grow it.
        if adaptive_only:
            return self._select_adaptive_prefill_size(
                context=prompt_tokens, configured=configured_chunk
            )
        cap = self._resolve_metal_cap_bytes()
        if cap <= 0 or not self._bounded_prefill_enabled():
            return configured_chunk
        from .mllm_prefill import effective_mllm_prefill_chunk

        configured_chunk = effective_mllm_prefill_chunk(configured_chunk)
        context = prompt_tokens + max_tokens
        chunk = (
            self._prefill_chunk_for_context(context, configured_chunk)
            if chunkable
            else max(1, prompt_tokens - cached_tokens)
        )
        fixed = self._resolve_kv_fixed_baseline_bytes()
        growth = self._resolve_kv_bytes_per_token()
        persistent = fixed + growth * context
        growth_reserve = self._mllm_kv_growth_reserve(context, growth)
        # Prefix restoration already owns its cache; reserve only missing KV.
        cached = fixed + growth * cached_tokens if cached_tokens else 0
        kv_needed = max(0, persistent - cached)
        workspace = self._prefill_workspace_at(context, min(chunk, prompt_tokens))
        resident = max(
            getattr(self, "_model_weights_bytes", 0) or 0,
            getattr(self, "_steady_resident_bytes", 0) or 0,
        )
        if chunk == 0 or resident + persistent + growth_reserve + workspace >= cap:
            ceiling = self._prefill_memory_context(
                KVFootprintEstimate(growth, fixed, 0, 0),
                cap - resident,
                chunk_size=None if chunkable else chunk,
            )
            logger.info(
                "MLLM prefill rejected: limit=%d active=%d cache=%d "
                "resident=%d kv_needed=%d growth_reserve=%d workspace=%d chunk=%d",
                cap,
                self._current_metal_active_bytes(),
                mx.get_cache_memory(),
                resident,
                kv_needed,
                growth_reserve,
                workspace,
                chunk,
            )
            raise MemoryContextExceededError(
                prompt_tokens=prompt_tokens,
                requested_tokens=context,
                memory_ceiling=ceiling or 0,
            )
        # Other live rows/cached entries must not consume the chunk reserve.
        need = kv_needed + growth_reserve + workspace
        active = self._current_metal_active_bytes()
        if active + need >= cap:
            if reclaim is not None:
                reclaim()
            # Dropping prefix entries only releases their Python references.
            # Flush allocator slabs before measuring the room they returned.
            mx.clear_cache()
            active = self._current_metal_active_bytes()
            if active + need >= cap and idle:
                self._reclaim_unreachable_metal()
                active = self._current_metal_active_bytes()
            # The steady-state search deliberately maximizes the chunk. Even
            # small live overhead can consume its remaining margin. Search
            # again with the same KV/workspace terms and actual residency,
            # crediting only the prefix this request already owns.
            live_resident = max(resident, active - cached)
            if chunkable:
                chunk = self._largest_fitting_prefill_chunk(
                    context,
                    configured_chunk,
                    cap - live_resident,
                    KVFootprintEstimate(growth, fixed, 0, 0),
                )
                workspace = self._prefill_workspace_at(
                    context, min(chunk, prompt_tokens)
                )
                need = kv_needed + growth_reserve + workspace
            if chunk == 0 or active + need >= cap:
                logger.info(
                    "MLLM prefill rejected: limit=%d active=%d cache=%d "
                    "resident=%d kv_needed=%d growth_reserve=%d workspace=%d chunk=%d",
                    cap,
                    active,
                    mx.get_cache_memory(),
                    live_resident,
                    kv_needed,
                    growth_reserve,
                    workspace,
                    chunk,
                )
                if idle:
                    # No peer can drain. Establish the post-reclamation floor
                    # so subsequent admission and advertised capacity agree.
                    self._steady_resident_bytes = live_resident
                    ceiling = self._prefill_memory_context(
                        KVFootprintEstimate(growth, fixed, 0, 0),
                        cap - live_resident,
                        chunk_size=None if chunkable else chunk,
                    )
                    raise MemoryContextExceededError(
                        prompt_tokens=prompt_tokens,
                        requested_tokens=context,
                        memory_ceiling=ceiling or 0,
                    )
                raise MetalMemoryBackpressureError(
                    "MLLM prefill workspace exceeds the current Metal memory "
                    "budget; retry after other requests or cached state drain."
                )
        if chunkable:
            chunk = self._select_adaptive_prefill_size(
                context=prompt_tokens, configured=min(configured_chunk, chunk)
            )
        if chunkable and chunk < configured_chunk:
            logger.info(
                "MLLM prefill chunk bound: %d -> %d, context=%d",
                configured_chunk,
                chunk,
                context,
            )
        return min(configured_chunk, chunk)

    def _prefill_workspace_prior(self) -> float:
        """Shared empirical cold-prefill workspace per chunk/context token."""
        return (
            _COLD_PREFILL_TRANSIENT_KV_MULTIPLE
            * self._resolve_kv_bytes_per_token()
            / 2048
        )

    def _prefill_workspace_at(self, context: int, chunk: int) -> int:
        """Text-lane cold workspace prior, also used by MLLM admission/cap."""
        return int(self._prefill_workspace_prior() * chunk * context)

    def _resolve_prefill_attention_beta(self) -> int | None:
        if hasattr(self, "_prefill_attention_beta"):
            return self._prefill_attention_beta
        beta: int | None = None
        # Match KV geometry's structural/text-tower selection for config/args.
        for holder in (
            getattr(self.model, "config", None),
            getattr(self.model, "args", None),
        ):
            text = _cfg_get(holder, "text_config")
            candidates = (holder, text)
            structural = [
                cfg
                for cfg in candidates
                if isinstance(_cfg_get(cfg, "num_hidden_layers"), int)
                and _valid_layer_types(
                    _cfg_get(cfg, "layer_types"), _cfg_get(cfg, "num_hidden_layers")
                )
            ]
            cfg = (
                structural[0] if structural else (text if text is not None else holder)
            )
            heads = _cfg_get(cfg, "num_attention_heads")
            if isinstance(heads, int) and not isinstance(heads, bool) and heads > 0:
                beta = heads * 4 * _PREFILL_ATTENTION_SCORE_COPIES
                break
        self._prefill_attention_beta = beta
        return beta

    def _record_prefill_shape(self, chunk: int, context: int, peak: int) -> None:
        """Keep one measured solo prompt step as evidence for later admissions.

        Stored peaks never fall as the shape grows, so a lucky low reading of
        a long prompt cannot undercut what a shorter one already needed.
        """
        kept: list[tuple[int, int, int]] = []
        for c, n, p in getattr(self, "_prefill_shape_samples", ()):
            if c <= chunk and n <= context:
                peak = max(peak, p)
        for c, n, p in getattr(self, "_prefill_shape_samples", ()):
            if c >= chunk and n >= context:
                p = max(p, peak)
            if (c, n) != (chunk, context):
                kept.append((c, n, p))
        kept.append((chunk, context, peak))
        kept.sort(key=lambda sample: sample[1])
        self._prefill_shape_samples = kept[-_PREFILL_SHAPE_SAMPLES_MAX:]

    def _measured_solo_workspace(
        self,
        chunk: int,
        context: int,
        beta: int,
        own: Iterable[tuple[int, int, int]] = (),
    ) -> int | None:
        """Price a solo prefill from measured peaks, or ``None`` if unmeasured.

        A smaller chunk's peak is scaled by the chunk ratio, which can only
        overstate it because the fixed part is scaled too. Context beyond the
        sample is charged at the attention upper bound, and nothing is priced
        below a smaller shape that was measured.
        """
        samples = [*getattr(self, "_prefill_shape_samples", ()), *own]
        if not samples:
            return None
        covering = min(
            peak * max(1.0, chunk / c) + beta * chunk * max(0, context - n)
            for c, n, peak in samples
        )
        floor = max(
            (p for c, n, p in samples if c <= chunk and n <= context), default=0
        )
        return int(max(covering, floor) * _PREFILL_WORKSPACE_MEASURED_HEADROOM)

    def _prefill_workspace_bytes(
        self,
        request: Request,
        *,
        padded_units: int = 0,
        padded_chunk: int = 0,
        solo: bool = False,
    ) -> int:
        # The geometry-based cold prior is a floor, not a universal workspace
        # coefficient. Until measured, admit only one prefill row.
        prior = self._prefill_workspace_prior()
        coefficient = max(prior, getattr(self, "_prefill_workspace_high_water", 0.0))
        units = max(padded_units, self._prefill_workspace_units(request))
        chunk = min(
            self.config.prefill_step_size,
            max(1, _prompt_len(request) - request.cached_tokens),
        )
        beta = self._resolve_prefill_attention_beta()
        if beta is not None:
            rate = getattr(self, "_prefill_workspace_per_chunk", 0.0)
            if rate:
                context = max(
                    _prompt_len(request),
                    padded_units // padded_chunk if padded_chunk else 0,
                )
                # Within the observed context range the max observed rate
                # bounds workspace: monotone context-dependent attention is
                # included in the sample at A. Beyond A, extrapolate using an
                # explicit upper bound for attention scores and their copies.
                rate += beta * max(
                    0, context - getattr(self, "_prefill_workspace_max_context", 0)
                )
            measured = int(
                max(chunk, padded_chunk) * rate * _PREFILL_WORKSPACE_MEASURED_HEADROOM
            )
            if solo:
                # ``rate`` divides a peak by its chunk, so the fixed part of a
                # small chunk is multiplied up for a large one. Steps that ran
                # alone are kept with their own chunk and context instead.
                known = self._measured_solo_workspace(chunk, _prompt_len(request), beta)
                if known is not None:
                    measured = min(measured, known)
            return int(max(prior * units, measured))
        return int(
            max(
                coefficient * units,
                getattr(self, "_prefill_workspace_per_chunk", 0.0)
                * max(chunk, padded_chunk),
            )
        )

    def _prefill_unmaterialized_bytes(self, request: Request, processed: int) -> int:
        per_tok = self._resolve_kv_bytes_per_token()
        resident_tokens = request.cached_tokens + processed
        generation_uids = getattr(
            getattr(self.batch_generator, "_generation_batch", None), "uids", ()
        )
        if request.request_id in self.running and (
            request.num_output_tokens or request.batch_uid in generation_uids
        ):
            resident_tokens = _prompt_len(request) + request.num_output_tokens
        resident = per_tok * resident_tokens
        if resident_tokens:
            resident += self._resolve_kv_fixed_baseline_bytes()
            resident += self._kv_sliding_slot_bytes * rotating_cache_slots(
                self._kv_sliding_window, resident_tokens
            )
        return max(
            0, self._estimate_request_kv_bytes(request, model_prompt=True) - resident
        )

    def _prefill_cohort_fits(self, request: Request) -> bool:
        """Whether ``request`` may start reading now, within the memory cap."""
        bg = self.batch_generator
        if not can_park_prefills(getattr(self, "batch_generator", None)):
            return self._prefill_cohort_memory_fits(request)
        rows = self._prefill_memory_rows()
        parked = self._parked_prefill_rows()
        own = max(1, _prompt_len(request) - request.cached_tokens)
        step = self.config.prefill_step_size
        if any(processed > 0 for _, processed in rows) or (parked and not rows):
            ahead = rows + parked
            # Prompts read together are each under a chunk and done in a step
            # or two: not worth passing, and only a lone one is priced again
            # when it continues.
            if len(rows) > 1 or not self._may_read_before(request, ahead):
                request._wait_reason = "reading"
                return False
            if not self._prefill_cohort_memory_fits(request, set_aside=ahead):
                return False
            if rows:
                park_prefill(bg)
                for row, _ in rows:
                    row._read_paused = True
        elif (
            rows
            and max(own, *(_prompt_len(r) - r.cached_tokens for r, _ in rows)) >= step
        ):
            # Two long prompts read together both finish last; one after the
            # other, the first is done in half the time.
            request._wait_reason = "reading"
            return False
        elif parked and not self._may_read_before(request, parked):
            # Short prompts that keep arriving must not hold a paused one back.
            request._wait_reason = "reading"
            return False
        elif not self._prefill_cohort_memory_fits(request, set_aside=parked):
            return False
        return True

    def _prefill_cohort_memory_fits(
        self, request: Request, set_aside: Iterable[tuple[Request, int]] = ()
    ) -> bool:
        """Price ``request`` with the prompts it is read beside.

        ``set_aside`` prompts stay resident but do not run, so they are charged
        for the state they have yet to build and not for workspace.
        """
        cap = self._resolve_metal_cap_bytes()
        if cap <= 0:
            return True
        aside = {r.request_id: processed for r, processed in set_aside}
        rows = [
            row for row in self._prefill_memory_rows() if row[0].request_id not in aside
        ]
        selected = rows + [(request, 0)]
        need = sum(self._prefill_unmaterialized_bytes(r, n) for r, n in selected)
        prefilling = {r.request_id for r, _ in rows}
        need += sum(
            self._prefill_unmaterialized_bytes(r, aside.get(r.request_id, 0))
            for r in self.running.values()
            if r.request_id not in prefilling
        )
        if len(selected) == 1 and can_park_prefills(
            getattr(self, "batch_generator", None)
        ):
            # Only the next chunk is priced: its size is chosen again before
            # every step, from what the steps so far have measured.
            # Context makes a chunk dearer, so the last chunk must fit too, at
            # the smallest size. A long read can itself be paused and leave
            # another one running beside its state, so those are covered as
            # well; a short one goes on to decode, and reads wait for that.
            reads = [request]
            if (
                _prompt_len(request) - request.cached_tokens
                >= self.config.prefill_step_size
            ):
                reads += [r for r, _ in set_aside]
            last = need + max(self._last_chunk_workspace(r) for r in reads)
            _, need = self._solo_prefill_step(request, 0, need)
            if self.running and need < last:
                need = last
                if self._current_metal_active_bytes() + need > cap:
                    self._reclaim_prefix_cache_for_prefill(request, cohort_need=need)
            if self._current_metal_active_bytes() + need <= cap or not self.running:
                return True
            return self._defer_for_memory(request, rows, need, cap, "memory")
        padded_chunk = max(
            min(
                self.config.prefill_step_size,
                max(1, _prompt_len(r) - r.cached_tokens),
            )
            for r, _ in selected
        )
        padded_units = padded_chunk * max(_prompt_len(r) for r, _ in selected)
        need += sum(
            self._prefill_workspace_bytes(
                r,
                padded_units=padded_units,
                padded_chunk=padded_chunk,
                solo=len(selected) == 1,
            )
            for r, _ in selected
        )
        # A measured cold forward does not bound merging new caches into a
        # partially processed prompt batch. Seal a cohort once it has stepped;
        # later work can join the next cold cohort while these rows decode.
        # Decide this before reclaiming so a sealed cohort never evicts
        # reusable prefixes for a request it is going to defer anyway.
        sealed = bool(rows) and (
            (
                not getattr(self, "_prefill_workspace_calibrated", False)
                and any(
                    _prompt_len(r) >= self._prefill_memory_sample_minimum()
                    for r, _ in selected
                )
            )
            or any(processed > 0 for _, processed in rows)
        )
        fits = False
        if not sealed:
            # Reclaim reusable prefixes first, using the same bounded path as
            # the singleton guard. Use the resolved cap, without the eviction
            # pressure discount: workspace already reserves headroom and an
            # extra discount unnecessarily serializes fitting fresh cohorts.
            self._reclaim_prefix_cache_for_prefill(request, cohort_need=need)
            fits = self._current_metal_active_bytes() + need <= cap
        # Guaranteed progress: with nothing running, a lone request is admitted
        # even when the conservative estimate exceeds the cap. Nothing else
        # will ever free memory for it, so deferring would starve it forever,
        # and the workspace estimate is a deliberate over-count that would
        # otherwise refuse long single prompts that do complete. Such a
        # request is bounded by the add_request KV gate and context limits,
        # exactly as before this cohort budget existed.
        if fits or not self.running:
            return True
        return self._defer_for_memory(
            request, rows, need, cap, "reading" if sealed else "memory"
        )

    def _next_chunk_workspace(self, request: Request, processed: int, step: int) -> int:
        """Transient bytes of reading ``request``'s next ``step`` tokens alone."""
        done = request.cached_tokens + processed
        chunk = max(1, min(step, _prompt_len(request) - done))
        context = done + chunk
        beta = self._resolve_prefill_attention_beta()
        prior = self._prefill_workspace_prior() * chunk * context
        rate = getattr(self, "_prefill_workspace_per_chunk", 0.0)
        if beta is None:
            high_water = getattr(self, "_prefill_workspace_high_water", 0.0)
            return int(max(prior, high_water * chunk * context, rate * chunk))
        if not rate:
            return int(prior)
        rate += beta * max(
            0, context - getattr(self, "_prefill_workspace_max_context", 0)
        )
        measured = chunk * rate * _PREFILL_WORKSPACE_MEASURED_HEADROOM
        known = self._measured_solo_workspace(
            chunk, context, beta, request._prefill_memory_shapes
        )
        return int(max(prior, measured if known is None else min(measured, known)))

    def _last_chunk_workspace(self, request: Request) -> int:
        """Transient bytes of ``request``'s last chunk, read as small as allowed."""
        step = self.config.prefill_step_size
        if getattr(self.config, "adaptive_prefill", True):
            step = min(step, max(1, self.config.adaptive_prefill_min_chunk_size))
        unread = _prompt_len(request) - request.cached_tokens
        return self._next_chunk_workspace(request, max(0, unread - step), step)

    def _solo_prefill_step(
        self, request: Request, processed: int, kv_need: int
    ) -> tuple[int, int]:
        """Chunk to read ``request`` with next, and the bytes to have free.

        ``kv_need`` is the state that running prompts have yet to build. A
        smaller chunk costs a few percent of reading speed, while dropping a
        kept conversation costs reading all of it again, so the chunk shrinks
        first and kept conversations go only when that is not enough.
        """
        cap = self._resolve_metal_cap_bytes()

        def need(step: int) -> int:
            return kv_need + self._next_chunk_workspace(request, processed, step)

        def fits(step: int) -> bool:
            return self._current_metal_active_bytes() + need(step) <= cap

        step = self.config.prefill_step_size
        adaptive = getattr(self.config, "adaptive_prefill", True)
        smallest = min(step, _PREFILL_KEEP_CACHE_CHUNK) if adaptive else step
        while step > smallest and not fits(step):
            step = max(smallest, step // 2)
        if not fits(step):
            self._reclaim_prefix_cache_for_prefill(request, cohort_need=need(step))
            if adaptive and not fits(step):
                step = min(step, max(1, self.config.adaptive_prefill_min_chunk_size))
        return step, need(step)

    def _dispatch_prefill_step(self) -> int:
        """Chunk for the prompt being read alone, sized to the memory left now.

        Admission priced its first chunk; the context has grown since, and by
        the time a paused prompt continues, the ones that went ahead have built
        their state. 0 when not applicable.

        When not even the smallest chunk fits, the prompt waits for the rows
        that are decoding to finish and give their memory back.
        """
        self._prefill_held_for_memory = False
        if self._resolve_metal_cap_bytes() <= 0 or not can_park_prefills(
            getattr(self, "batch_generator", None)
        ):
            return 0
        rows = self._prefill_memory_rows()
        if len(rows) != 1:
            return 0
        request, done = rows[0]
        decoding = len(getattr(self.batch_generator, "_generation_batch", ()) or ())
        if decoding and self._fair_share.owed_s > 0:
            # No chunk runs in this step, so nothing has to make room for one.
            return 0
        processed = {r.request_id: n for r, n in self._parked_prefill_rows()}
        processed[request.request_id] = done
        kv_need = sum(
            self._prefill_unmaterialized_bytes(r, processed.get(r.request_id, 0))
            for r in self.running.values()
        )
        step, _ = self._solo_prefill_step(request, done, kv_need)
        if decoding:
            left = max(1, _prompt_len(request) - request.cached_tokens - done)
            now = self._resolve_kv_bytes_per_token() * min(step, left)
            now += self._next_chunk_workspace(request, done, step)
            cap = self._resolve_metal_cap_bytes()
            self._prefill_held_for_memory = (
                self._current_metal_active_bytes() + now > cap
            )
        return step

    def _defer_for_memory(
        self,
        request: Request,
        rows: list[tuple[Request, int]],
        need: int,
        cap: int,
        reason: str,
    ) -> bool:
        """Leave ``request`` queued, say why, and return False."""
        request._wait_reason = reason
        self._prefill_cohort_deferrals = (
            getattr(self, "_prefill_cohort_deferrals", 0) + 1
        )
        now = time.monotonic()
        if now - getattr(self, "_prefill_deferral_logged_at", -float("inf")) >= 5:
            self._prefill_deferral_logged_at = now
            logger.info(
                "[prefill-cohort] deferred=%d running=%d waiting=%d rows=%d need=%d cap=%d",
                self._prefill_cohort_deferrals,
                len(self.running),
                len(self.waiting),
                len(rows),
                need,
                cap,
            )
        return False

    def _prefill_memory_sample_minimum(self) -> int:
        return min(256, self.config.prefill_step_size)

    def _begin_prefill_memory_sample(
        self,
    ) -> tuple[int, list[tuple[Request, int, int]], int] | None:
        if self._resolve_metal_cap_bytes() <= 0:
            return None
        bg = self.batch_generator
        if bg is None:
            return None
        # Use the next segment, exactly as the generator does. Total remaining
        # prompt length can hide a tiny shared-prefix boundary forward.
        segments = dict(
            zip(
                getattr(getattr(bg, "_prompt_batch", None), "uids", ()),
                (seq[0] for seq in getattr(bg, "_currently_processing", ())),
            )
        )
        segments.update(
            (seq[0], seq[1]) for seq in getattr(bg, "_unprocessed_sequences", ())
        )
        rows = [
            (r, chunk, r.cached_tokens + processed + chunk)
            for r, processed in self._prefill_memory_rows()
            for chunk in [min(int(bg.prefill_step_size), len(segments[r.batch_uid][0]))]
        ]
        minimum = self._prefill_memory_sample_minimum()
        if not rows or max(chunk for _, chunk, _ in rows) < minimum:
            return None
        active = self._current_metal_active_bytes()
        token = reset_peak_for_sample()
        return active, rows, token

    def _finish_prefill_memory_sample(
        self,
        before: tuple[int, list[tuple[Request, int, int]], int] | None,
        raw_next=None,
    ) -> None:
        if before is None:
            return
        active, rows, token = before
        if isinstance(raw_next, tuple):
            # Only rows actually dispatched in this step belong in the sample:
            # completion/prefill capacity can leave inserted rows queued.
            dispatched = {response.uid for response in raw_next[0]}
            rows = [
                (r, chunk, context)
                for r, chunk, context in rows
                if r.batch_uid in dispatched
            ]
        minimum = self._prefill_memory_sample_minimum()
        if not rows or max(chunk for _, chunk, _ in rows) < minimum:
            return
        units = sum(chunk * max(1, _prompt_len(r)) for r, chunk, _ in rows)
        chunks = sum(chunk for _, chunk, _ in rows)
        # Include KV allocation and simultaneous decode in the residual rather
        # than trying to subtract uncertain allocator/copy lifetimes. This is
        # deliberately conservative; the high-water can only rise.
        delta = max(0, int(mx.get_peak_memory()) - active)
        # Validate after the read so a reset racing with it also discards the
        # sample. No lock spans the forward pass or serializes schedulers.
        if not sample_window_intact(token):
            return
        self._prefill_workspace_high_water = max(
            getattr(self, "_prefill_workspace_high_water", 0.0), delta / max(1, units)
        )
        # A long-context observation must not underprice shorter contexts:
        # activation/recurrent workspace can be independent of context length.
        self._prefill_workspace_per_chunk = max(
            getattr(self, "_prefill_workspace_per_chunk", 0.0), delta / max(1, chunks)
        )
        self._prefill_workspace_max_context = max(
            getattr(self, "_prefill_workspace_max_context", 0),
            min(context for _, _, context in rows),
        )
        for request, chunk, _ in rows:
            if chunk >= minimum:
                request._prefill_memory_sampled = True
        if len(rows) == 1:
            request, chunk, context = rows[0]
            kept = []
            for c, n, p in request._prefill_memory_shapes:
                if c <= chunk and n <= context:
                    delta = max(delta, p)
                else:
                    kept.append((c, n, p))
            request._prefill_memory_shapes = [*kept, (chunk, context, delta)]

    def _schedule_waiting(self) -> list[Request]:
        """
        Move requests from waiting queue to running.

        Returns:
            List of requests that were scheduled
        """
        scheduled: list[Request] = []
        scoring_budget = (
            self._bound_prefill_chunk_for_decode(
                self._select_adaptive_prefill_size(), extra_rows=1
            )
            if any(r.sampling_params.prompt_logprobs is not None for r in self.waiting)
            else 0
        )

        # The current vendored MTP verifier owns one request-local generator
        # and explicitly supports B=1. Keep later requests in the ordinary
        # scheduler queue until that request departs; this preserves liveness
        # without ever attempting a lossy MTP-to-plain handoff mid-stream.
        shortest_tail = (
            getattr(self.config, "scheduling_policy", "fcfs")
            == "shortest_validated_tail"
            and getattr(self, "_shortest_tail_runtime_supported", None) is not False
        )
        active_has_mongrel_kv = any(
            getattr(r, "mongrel_kv", None) is not None for r in self.running.values()
        )
        while self.waiting and len(self.running) < self._max_running_sequences():
            if active_has_mongrel_kv:
                break
            if shortest_tail:
                if self._shortest_tail_admission_capacity() <= 0:
                    break
                selection = self._select_waiting_request()
                if selection is None:
                    break
                request, selection_forced = selection
            else:
                waiting_order = tuple(self.waiting)
                popped = self._pop_waiting_for_admission()
                if popped is None:
                    break
                request = popped
                selection_forced = False

            # Keep MongrelKV requests strictly solo so sparse/hybrid caches never
            # share a live BatchGenerator with standard text rows, parked prefills, or other pages.
            if request.mongrel_kv is not None and (
                len(scheduled) > 0
                or self.running
                or bool(self._parked_prefill_rows())
                or bool(parked_rows(getattr(self, "batch_generator", None)))
            ):
                if not shortest_tail:
                    self.waiting.insert(waiting_order.index(request), request)
                break

            self._step_request_id = request.request_id
            self._admitting_request_id = request.request_id

            # Resolve invalid-prefix fallback before pricing the cohort. A
            # cold retry needs the whole prompt, not the stale hit's suffix.
            # Do this before exact-hit kickoff can trim a cache in place.
            if request.mongrel_kv is not None and request.prompt_cache is None:
                raise RuntimeError(
                    f"Request {request.request_id}: MongrelKV request is missing hydrated prompt_cache"
                )
            if request.prompt_cache is not None and not self._validate_cache(
                request.prompt_cache
            ):
                if request.mongrel_kv is not None:
                    raise RuntimeError(
                        f"Request {request.request_id}: hydrated MongrelKV cache failed validation"
                    )
                logger.debug(
                    f"Request {request.request_id}: invalid cache detected, "
                    f"proceeding without cache"
                )
                self._discard_prefill_cache(request)

            if not self._prefill_cohort_fits(request):
                if not shortest_tail:
                    self.waiting.insert(waiting_order.index(request), request)
                self._step_request_id = None
                self._admitting_request_id = None
                break

            # Ensure we have a batch generator. The False return means
            # the live generator has incompatible stop_tokens / sampler
            # for this request and is still draining — we must NOT admit
            # into the stale generator (Rapid-MLX #611 / codex P2 on
            # PR #612). Requeue and break so the next ``step`` retries
            # once the running batch completes.
            # Generator replacement mutates shared state, outside request ownership.
            self._step_request_id = None
            if not self._ensure_batch_generator(request.sampling_params):
                if not shortest_tail:
                    self.waiting.appendleft(request)
                self._step_request_id = None
                self._admitting_request_id = None
                break

            if self.batch_generator is None:
                # Put back and try again later
                if not shortest_tail:
                    self.waiting.appendleft(request)
                self._step_request_id = None
                self._admitting_request_id = None
                break

            self._step_request_id = request.request_id

            # Determine tokens to process and cache to use
            # Note: Don't use `remaining_tokens or prompt_token_ids` because empty list
            # is falsy in Python. For exact cache match, remaining_tokens=[] but we should
            # pass just the last token so BatchGenerator can start generation.
            if (
                request.remaining_tokens is not None
                and len(request.remaining_tokens) == 0
            ):
                # Exact cache match — pass only the last token for
                # generation kickoff. The saved cache captured state at
                # offset=N (all N prompt tokens processed).
                # ``PromptProcessingBatch.generate([last_token])`` then
                # calls ``GenerationBatch.__init__(inputs=last_token)``
                # which invokes ``_step()``. That step forwards the last
                # token through the model with ``cache=prompt_cache``,
                # writing K/V at position N and advancing offset to N+1.
                # The result: the last prompt token appears at TWO cache
                # positions (N-1 from the saved cache, N from the re-fed
                # step), the sampling query is emitted at position N+1
                # (with a shifted RoPE), and the softmax denominator
                # includes an extra spurious K/V. That drifts the first
                # output token vs. the fresh-prefill baseline (which
                # samples at position N with cache offset=N-1 → N).
                #
                # Fix: trim the cache offset by 1 before the batch
                # generator picks it up. The last prompt token's K/V is
                # discarded from cache; ``_step()``'s forward then
                # overwrites position N-1 in-place, ending at offset=N.
                # Position and softmax denominator now match the fresh
                # path exactly, restoring byte-equal output between a
                # cold prompt and a warm-cache repeat.
                # Trim vs non-trimmable fallback is factored into a helper so
                # the correctness-critical branch is unit-testable in isolation
                # (see tests/test_sliding_window_prefix_reuse.py).
                tokens_to_process = self._resolve_exact_hit_tokens(request)
                # Inspection or trim may fail after the optimistic hit price.
                # Reprice cold work before taking processors/UID/checkpoints.
                if request.prompt_cache is None and not self._prefill_cohort_fits(
                    request
                ):
                    if not shortest_tail:
                        self.waiting.insert(waiting_order.index(request), request)
                    self._step_request_id = None
                    self._admitting_request_id = None
                    break
            elif request.remaining_tokens:
                tokens_to_process = request.remaining_tokens
            else:
                tokens_to_process = request.prompt_token_ids
            scoring = request.sampling_params.prompt_logprobs
            if scoring is not None:
                from .prompt_logprobs import PromptScoringState

                prompt_tokens = request.prompt_token_ids
                assert prompt_tokens is not None
                state = request._prompt_scoring_state
                if state is None:
                    state = PromptScoringState.create(
                        self.model, prompt_tokens, scoring
                    )
                    request._prompt_scoring_state = state
                while state.position < len(prompt_tokens) - 1:
                    with self._cancel_counter_lock:
                        if request.request_id in self._pending_abort_ids:
                            break
                    if scoring_budget <= 0:
                        # Ranked admission retains its uncommitted candidate;
                        # FCFS must put the popped request back for next tick.
                        if not shortest_tail:
                            self.waiting.appendleft(request)
                        self._step_request_id = None
                        self._admitting_request_id = None
                        return scheduled
                    scoring_budget -= state.advance(
                        self.model, prompt_tokens, scoring_budget
                    )
                request.prompt_cache = state.cache
                request._prompt_scoring_state = None
                # Scoring runs synchronously on the executor, while aborts may
                # arrive from the event loop during the model forward.
                with self._cancel_counter_lock:
                    cancelled = request.request_id in self._pending_abort_ids
                    if cancelled:
                        self._pending_abort_ids.discard(request.request_id)
                    elif request.sampling_params.max_tokens == 0:
                        # Ranked admission keeps the candidate in waiting until
                        # commit. No generator insertion will commit this one.
                        if shortest_tail:
                            self._commit_waiting_selection(request, selection_forced)
                        request.set_finished(RequestStatus.FINISHED_LENGTH_CAPPED)
                if cancelled:
                    self._do_abort_request(request.request_id)
                if cancelled or request.sampling_params.max_tokens == 0:
                    request.prompt_cache = None
                    request._prompt_scoring_state = None
                    if request.sampling_params.max_tokens == 0:
                        scheduled.append(request)
                        self.total_prompt_tokens += request.num_prompt_tokens
                    self._step_request_id = None
                    self._admitting_request_id = None
                    continue
                tokens_to_process = prompt_tokens[-1:]
            cache_to_use = request.prompt_cache  # May be None

            # Prefix-cache HIT with live quantization on: normalize the restored
            # KVCache layers into the same _QuantizableKVCache the MISS path uses,
            # so mlx-lm merges them into a QuantizedBatchKVCache rather than a bf16
            # BatchKVCache that then crashes when extended against a quantized
            # batch (#1197).
            _lq = getattr(self, "_live_kv_quant", None)
            if _lq is not None and cache_to_use:
                if request.mongrel_kv is not None:
                    raise RuntimeError(
                        "MongrelKV injection is unsupported when live KV cache quantization is enabled"
                    )
                from .quantized_batch_cache import (
                    normalize_caches_for_quantization,
                )

                cache_to_use = normalize_caches_for_quantization(
                    cache_to_use, _lq[0], _lq[1]
                )

            # Insert into BatchGenerator with optional cache.
            # Wrap in try/except: if cache shapes are incompatible
            # (e.g. stale entry after BatchGenerator recreation),
            # fall back to no-cache insert instead of crashing.
            # Create per-request logits processors. The tool-bias factory is
            # gated on ``has_tools``: a per-token Python processor on every
            # row is pure decode overhead for plain-chat requests (minimax/
            # gpt-oss attached one unconditionally before, ~every request on
            # a --tool-call-parser minimax server).
            request_processors: list = []
            if self._tool_logits_processor_factory and request.has_tools:
                processor = self._tool_logits_processor_factory()
                if processor is not None:
                    request_processors.append(processor)
            # Grammar-constrained tool calling (#558): a per-request
            # ``GrammarLogitsProcessor`` set on the Request masks decoding to
            # the tool-call grammar. Same per-token slot as the (unused today)
            # MiniMax soft-bias factory above, so it composes with penalties.
            _glp = getattr(request, "grammar_logits_processor", None)
            if _glp is not None:
                request_processors.append(_glp)
            # Keep every grammar processor out of the MTP-safe identity list.
            # Production reports show that the built-in matcher's committed
            # boundary can desynchronize after speculative verification and
            # silently drop the constraint (#4592). The active/safe identity
            # mismatch below therefore routes constrained requests through
            # ordinary decode while retaining the grammar itself.
            # Prevent an exact agent loop before it reaches the streaming
            # hard-stop below.  The processor is deliberately tool-request
            # only and masks a single predicted token only after the output is
            # one full copy short of the conservative abort threshold.
            _loop_breaker = None
            if request.has_tools:
                _loop_breaker = AgentRepetitionLogitsProcessor(request.output_token_ids)
                request._repetition_logits_processor = _loop_breaker
                request_processors.append(_loop_breaker)
            # Penalty knobs (#355) — only add the processor when at least
            # one penalty is non-default. mlx-lm's make_logits_processors
            # returns an empty list when all knobs are at defaults, but
            # constructing it unconditionally would still allocate the
            # context-tracking arrays for every request.
            #
            # OpenAI-spec penalties (frequency/presence) are defined over
            # the entire generated sequence, not a sliding window. mlx-lm's
            # default context_size of 20 truncates the visibility window so
            # aggressively that callers report the penalty "feels like a
            # no-op" on chat-length outputs (#470). We bump the OpenAI-spec
            # ones to 4096 — enough to cover the vast majority of chat
            # responses without bloating per-request arrays. Repetition
            # penalty stays at mlx-lm's default 20 since it's a rapid-mlx
            # extension (not OpenAI-spec) and is documented as multiplicative
            # over a rolling window.
            sp = request.sampling_params
            penalty_processors: list[Any] = []
            if (
                sp.repetition_penalty != 1.0
                or sp.presence_penalty != 0.0
                or sp.frequency_penalty != 0.0
            ):
                penalty_processors = make_logits_processors(
                    repetition_penalty=(
                        sp.repetition_penalty if sp.repetition_penalty != 1.0 else None
                    ),
                    # ``repetition_penalty_range`` (SillyTavern); 0 = whole
                    # context, because mlx-lm slices ``tokens[-size:]``.
                    repetition_context_size=(
                        20
                        if sp.repetition_context_size is None
                        else sp.repetition_context_size
                    ),
                    presence_penalty=(
                        sp.presence_penalty if sp.presence_penalty != 0.0 else None
                    ),
                    presence_context_size=4096,
                    frequency_penalty=(
                        sp.frequency_penalty if sp.frequency_penalty != 0.0 else None
                    ),
                    frequency_context_size=4096,
                )
                request_processors.extend(penalty_processors)
            # DRY (SillyTavern) reads this request's full prompt + committed
            # output, not the KV-cache view. It has no MTP draft transaction,
            # so it stays out of ``_mtp_safe_logits_processors`` below and a
            # DRY request decodes without MTP (fail-closed handoff).
            _dry = getattr(request, "dry_logits_processor", None)
            if _dry is not None:
                request_processors.append(_dry.bind(request))
            # Generation-time thinking-token budget (force-close </think>).
            # Appended LAST so its force-close mask (all but </think> -> -inf)
            # has final say over any penalty/grammar bias in the same step;
            # it is inert (returns logits unchanged) once thinking has ended,
            # so a chained grammar processor owns the generation phase.
            _rblp = getattr(request, "reasoning_budget_logits_processor", None)
            _mtp_budget = None
            if _rblp is not None:
                request_processors.append(_rblp)
                # Same exact-type rule as the grammar above (#3044): the
                # built-in budget implements the verifier's snapshot/restore/
                # apply transaction; a subclass could override it, so a
                # lookalike fails closed to ordinary decode.
                from .api.reasoning_budget import ReasoningBudgetLogitsProcessor

                if type(_rblp) is ReasoningBudgetLogitsProcessor:
                    _mtp_budget = _rblp
            # MTP may reuse only this exact ordered list. Standard penalties
            # are history-derived; the tool repetition guard and built-in
            # thinking budget expose explicit target-row snapshot/restore
            # contracts. Identity (not processor count or type-name heuristics)
            # keeps grammar, suppression, tool-bias, and unknown processors
            # fail-closed at the GenerationBatch handoff. Order mirrors
            # ``request_processors`` exactly for admitted processors.
            request._mtp_safe_logits_processors = tuple(
                ([_loop_breaker] if _loop_breaker is not None else [])
                + penalty_processors
                + ([_mtp_budget] if _mtp_budget is not None else [])
            )
            _stlp = getattr(request, "suppressed_tokens_logits_processor", None)
            if _stlp is not None:
                request_processors.append(_stlp)
            request_logits_processors = (
                [request_processors] if request_processors else None
            )

            # Per-request sampler (temperature/top_p/top_k/min_p may differ
            # per request). Without this, all requests use the BatchGenerator's
            # default sampler (argmax), ignoring the requested temperature.
            # ``_get_request_sampler`` interns by sampling-param tuple so that
            # homogeneous batches share one callable — required for
            # ``_install_dense_sampler_fastpath`` to detect them by identity.
            request_sampler = self._get_request_sampler(request.sampling_params)
            # Preserve request-local mutable sampler state across mlx-lm's
            # PromptProcessingBatch -> GenerationBatch seam. Vendored B=1
            # self-MTP reads this exact object after the priming draw.
            request_with_sampler: Any = request
            request_with_sampler._request_sampler = request_sampler

            # Issue #427: split the insert at prefix_boundary so the
            # per-message cache snapshot can fire after the prefix
            # segment prefills (see _snapshot_boundary_segments). Only
            # useful when (a) we have somewhere to save, (b) the request
            # has a multi-turn shared prefix set, and (c) the boundary
            # lies strictly inside the tokens we're about to process —
            # otherwise there's nothing new to capture at the boundary.
            boundary_local_split: int | None = None
            # A non-trimmable exact hit cannot use the usual trim-one then
            # re-forward-last-token kickoff. Capture the cold prompt at N-1;
            # an identical repeat becomes a safe one-token prefix extension.
            # Include this turn's prospective admissions before the first
            # insert. Counting only running rows would qualify the first row
            # of a burst for a singleton-only cell. Later admission deferrals
            # may conservatively retain an extra snapshot.
            boundary_batch = 1
            if self.config.non_trimmable_exact_prefix_reuse:
                boundary_batch = min(
                    self._max_running_sequences(),
                    len(self.running) + 1 + len(self.waiting),
                )
            snapshot_boundary = self._resolve_snapshot_boundary(
                request, batch=boundary_batch
            )
            if (
                self.memory_aware_cache is not None
                and snapshot_boundary > 0
                and len(tokens_to_process) > 1
            ):
                _pb = snapshot_boundary
                _cached = request.cached_tokens or 0
                _local = _pb - _cached
                if 0 < _local < len(tokens_to_process):
                    boundary_local_split = _local

            shared_local_split = self._shared_prefix_local_split(
                request, len(tokens_to_process)
            )
            if shared_local_split == boundary_local_split:
                shared_local_split = None
                request.shared_prefix_snapshot_at = 0

            # Insertion can partially mutate the shared batch before raising.
            self._step_request_id = None
            try:
                if shared_local_split is not None:
                    splits = sorted(
                        {shared_local_split, boundary_local_split or 0} - {0}
                    )
                    edges = [0, *splits, len(tokens_to_process)]
                    uids = self.batch_generator.insert_segments(
                        [
                            [
                                tokens_to_process[start:end]
                                for start, end in zip(edges, edges[1:])
                            ]
                        ],
                        max_tokens=[request.sampling_params.max_tokens],
                        caches=[cache_to_use] if cache_to_use else None,
                        samplers=[request_sampler],
                        logits_processors=request_logits_processors,
                    )
                elif boundary_local_split is not None:
                    uids = self.batch_generator.insert_segments(
                        [
                            [
                                tokens_to_process[:boundary_local_split],
                                tokens_to_process[boundary_local_split:],
                            ]
                        ],
                        max_tokens=[request.sampling_params.max_tokens],
                        caches=[cache_to_use] if cache_to_use else None,
                        samplers=[request_sampler],
                        logits_processors=request_logits_processors,
                    )
                else:
                    uids = self.batch_generator.insert(
                        [tokens_to_process],
                        max_tokens=[request.sampling_params.max_tokens],
                        caches=[cache_to_use] if cache_to_use else None,
                        samplers=[request_sampler],
                        logits_processors=request_logits_processors,
                    )
            except Exception as e:
                if cache_to_use is not None and request.mongrel_kv is None:
                    self._step_request_id = request.request_id
                    logger.warning(
                        f"[cache_insert_error] request={request.request_id[:12]} "
                        f"cache insert failed ({e}), retrying without cache"
                    )
                    cache_to_use = None
                    self._discard_prefill_cache(request)
                    tokens_to_process = request.prompt_token_ids
                    if getattr(request, "_cache_snapshot_restored", False):
                        retry_state: Any = request
                        retry_state._cache_snapshot_restored = False
                        retry_state._cache_snapshot_stored = False
                        retry_state._boundary_snapshot_taken = False
                        retry_state._cache_snapshot_is_internal = False
                        del retry_state._cache_snapshot_boundary
                        self._resolve_snapshot_boundary(request, batch=boundary_batch)
                    elif getattr(request, "_cache_snapshot_boundary", None) == 0:
                        # A skipped warm tail may now be a long cold prompt.
                        self._resolve_snapshot_boundary(request, batch=boundary_batch)
                    if not self._prefill_cohort_fits(request):
                        if not shortest_tail:
                            self.waiting.insert(waiting_order.index(request), request)
                        self._step_request_id = None
                        self._admitting_request_id = None
                        break
                    # The retry keeps only the message boundary split.
                    request.shared_prefix_snapshot_at = 0
                    # Recompute split against the now-full prompt
                    # (cached_tokens=0 so boundary == split).
                    retry_boundary = getattr(
                        request,
                        "_cache_snapshot_boundary",
                        getattr(request, "prefix_boundary", 0),
                    )
                    self._step_request_id = None
                    if self.memory_aware_cache is not None and 0 < retry_boundary < len(
                        tokens_to_process
                    ):
                        uids = self.batch_generator.insert_segments(
                            [
                                [
                                    tokens_to_process[:retry_boundary],
                                    tokens_to_process[retry_boundary:],
                                ]
                            ],
                            max_tokens=[request.sampling_params.max_tokens],
                            caches=None,
                            samplers=[request_sampler],
                            logits_processors=request_logits_processors,
                        )
                    else:
                        uids = self.batch_generator.insert(
                            [tokens_to_process],
                            max_tokens=[request.sampling_params.max_tokens],
                            caches=None,
                            samplers=[request_sampler],
                            logits_processors=request_logits_processors,
                        )
                else:
                    if request.mongrel_kv is not None:
                        self._discard_prefill_cache(request)
                        if not self.running:
                            self._step_request_id = request.request_id
                    raise

            # Opt-in selection is deliberately transactional: an empty insert
            # result has not committed queue or fairness state. Leave the
            # request in place and retry on a later scheduler tick instead of
            # spinning forever in this unchanged loop.
            if not uids and shortest_tail:
                self._step_request_id = None
                self._admitting_request_id = None
                break

            if uids:
                uid = uids[0]
                if request.mongrel_kv is None:
                    self._seed_hybrid_checkpoints(uid, cache_to_use)
                else:
                    active_has_mongrel_kv = True
                if shortest_tail:
                    self._commit_waiting_selection(request, selection_forced)
                self.request_id_to_uid[request.request_id] = uid
                self.uid_to_request_id[uid] = request.request_id
                if shortest_tail:
                    self._admission_prefill_uids.add(uid)
                request.batch_uid = uid
                request.status = RequestStatus.RUNNING
                request._prefill_memory_sampled = False
                request._prefill_memory_shapes = []
                request._prefill_started_at = time.time()
                # #558 PR-3 / #558 budget: record this request's FULL processor
                # list (grammar + penalties + budget) by uid as the authoritative
                # state the per-tick realign guard rebuilds from — immune to
                # mlx-lm's stale-entry desync. Extracted into a production helper
                # so the realign tests exercise the SAME registration (codex NIT).
                self._register_uid_processors(uid, request, request_processors, _glp)
                # Attach incremental decoder for multi-byte safe streaming
                request._decoder = IncrementalDecoder(self._actual_tokenizer)
                # Release the prompt cache reference now that BatchGenerator
                # has its own copy.  Holding this reference prevents MLX from
                # freeing the Metal buffers until the request object is GC'd,
                # which under sustained traffic can accumulate hundreds of GB
                # of wired memory (issue #442).
                request.prompt_cache = None
                request._prompt_scoring_state = None
                self.running[request.request_id] = request
                scheduled.append(request)

                # Admission is committed; later bookkeeping belongs to the batch.
                self._step_request_id = None
                self._admitting_request_id = None

                self.total_prompt_tokens += request.num_prompt_tokens
                cache_info = (
                    f", {request.cached_tokens} cached"
                    if request.cached_tokens > 0
                    else ""
                )
                tokens_to_prefill = len(tokens_to_process)
                logger.info(
                    f"[schedule] request={request.request_id[:12]} uid={uid} "
                    f"prompt_tokens={request.num_prompt_tokens} "
                    f"tokens_to_prefill={tokens_to_prefill}{cache_info} "
                    f"max_tokens={request.sampling_params.max_tokens} "
                    f"running={len(self.running)} waiting={len(self.waiting)}"
                )

            # Empty insert results also end request-local admission work.
            self._step_request_id = None
            self._admitting_request_id = None

        return scheduled

    def _retire_scheduler_finished_uid(self, response: Any) -> None:
        """Remove a uid finished by scheduler-side stop policy.

        mlx-lm removes rows when its own EOS/token limit sets ``finish_reason``.
        Text stop sequences and repetition-loop aborts are detected later by
        Rapid-MLX, after ``GenerationBatch.next()`` returned, so that row is
        still live. Remove it through the BatchGenerator lifecycle seam and
        copy any committed cache onto the response before normal cache storage.

        An MTP generator can have verified lookahead in its private cache past
        the one token surfaced by this response. Its rollback occurs only when
        the generator resumes, which a scheduler-side stop deliberately skips.
        Never publish that speculative cache as a reusable conversation prefix;
        closing the request and discarding the cache is the only lossless
        terminal action until the verifier exposes a committed-cache boundary.
        """
        batch_generator = self.batch_generator
        if batch_generator is None:
            raise RuntimeError(
                "scheduler generated a terminal response without a BatchGenerator"
            )
        retain_cache = getattr(self, "spec_decode_runtime_method", None) != "mtp"
        caches = batch_generator.remove(
            [response.uid],
            return_prompt_caches=retain_cache,
        )
        if not retain_cache:
            return
        cached = caches.get(response.uid) if isinstance(caches, dict) else None
        if cached is None:
            return
        response.prompt_cache, response.all_tokens = cached

    def _process_batch_responses(
        self, responses: list[Any]
    ) -> tuple[list[RequestOutput], set[str]]:
        """
        Process responses from BatchGenerator.

        Args:
            responses: List of BatchGenerator.Response objects

        Returns:
            Tuple of (outputs, finished_request_ids)
        """
        outputs = []
        finished_ids = set()
        terminal_performance_requests: list[Request] = []
        prompt_tps_this_batch = 0.0

        for response in responses:
            request_id = self.uid_to_request_id.get(response.uid)
            if request_id is None:
                continue

            request = self.running.get(request_id)
            if request is None:
                continue

            # A first generated token proves this sampled trajectory finished
            # prefill successfully, including runtimes with flat responses.
            # Merely draining prompt rows (abort/error) must never qualify it.
            if getattr(request, "_prefill_memory_sampled", False):
                if response.finish_reason != "abort":
                    self._prefill_workspace_calibrated = True
                    for shape in request._prefill_memory_shapes:
                        self._record_prefill_shape(*shape)
                request._prefill_memory_sampled = False

            # Append token to request
            request.append_output_token(response.token)
            token_time = time.time()
            token_monotonic = time.monotonic()

            # R15-P1 (task #296): trigger disk-backed KV checkpoint at
            # 256-tok boundaries. Cheap when disabled — the helper
            # short-circuits on ``interval <= 0`` so the only cost on
            # the hot path for operators who haven't opted in is one int
            # comparison. The actual cache extraction + safetensors
            # write happens off the response loop; failures are logged
            # and never tear the response down (best-effort persistence,
            # mirrors the in-process prefix-cache contract). Delegates
            # to ``_safe_disk_checkpoint`` so the silent-swallow
            # regression guard has a tested entry point — see the
            # method docstring for the wrong-attribute typos #919
            # shipped that motivated this split.
            self._safe_disk_checkpoint(request, response)

            # Record first token time for TTFT metric
            if request.first_token_time is None and request.num_output_tokens > 0:
                request.first_token_time = token_time
                request._first_token_monotonic = token_monotonic
                prefill_s = request.first_token_time - getattr(
                    request, "_prefill_started_at", request.arrival_time
                )
                if prefill_s > 0:
                    prompt_tps_this_batch += request.num_prompt_tokens / prefill_s

            if request.first_token_time is not None and request.num_output_tokens > 0:
                generation_s = token_time - request.first_token_time
                if generation_s > 0:
                    self._last_generation_tps = request.num_output_tokens / generation_s

            # Decode the new token using IncrementalDecoder for multi-byte
            # safety (emoji, CJK). Skip stop tokens — they are not content.
            stop_holdback = request.sampling_params.stop_holdback
            if (
                stop_holdback
                and request.sampling_params.stop
                and request.stop_text_len is None
            ):
                decoder = getattr(request, "_decoder", None)
                request.stop_text_len = (
                    len(decoder.prev_text) if decoder else len(request.output_text)
                )
            if response.finish_reason == "stop":
                new_text = ""
            else:
                decoder = getattr(request, "_decoder", None)
                if decoder is not None:
                    new_text = decoder.add_token(response.token)
                else:
                    new_text = self._decode_tokens([response.token])

            # output_token_ids is a live reference (not a defensive copy):
            # consumers read it synchronously; the per-decode list() was O(n).
            output = RequestOutput(
                request_id=request_id,
                new_token_ids=[response.token],
                new_text=new_text,
                output_token_ids=request.output_token_ids,
                prompt_tokens=request.num_prompt_tokens,
                completion_tokens=request.num_output_tokens,
                cached_tokens=request.cached_tokens,
                logprobs=response.logprobs,
            )

            # Check text-based stop sequences. ``SamplingParams.stop`` is a
            # list of user-supplied strings (OpenAI-API contract); mlx-lm's
            # BatchGenerator only honours ``stop_token_ids``, so we have to
            # match-and-truncate on the decoded output here. MLLMScheduler
            # has had the equivalent check since launch; the text scheduler
            # was silently dropping ``request.stop`` until #354 / regression
            # tests 1, 2, 4, 5 surfaced the gap.
            #
            # Surface choice: the IncrementalDecoder's ``get_full_text()`` is
            # the AUTHORITATIVE surface for stop matching — it is what the
            # client sees on the streaming path, byte-for-byte. The previous
            # implementation called ``self._decode_tokens()`` (a fresh
            # ``tokenizer.decode(token_ids)`` with the wrapper's default
            # ``skip_special_tokens=True``), which on tokenizer families
            # whose default decoding strips text the streaming detokenizer
            # preserves (Phi-3.5 / Gemma-3n SentencePiece variants surfaced
            # in the 2026-06-18 fuzz battery) produced a window that did
            # NOT contain the literal stop string the user was looking
            # for — even though the streamed surface DID contain it. Using
            # the incremental decoder closes this skew at the sampler
            # layer without tokenizer-family-specific casing.
            finish_reason = response.finish_reason
            stop_trimmed = False
            _loop_breaker = getattr(request, "_repetition_logits_processor", None)
            if isinstance(_loop_breaker, AgentRepetitionLogitsProcessor):
                _reported = getattr(request, "_reported_repetition_breaks", 0)
                if _loop_breaker.interventions > _reported:
                    _new_breaks = _loop_breaker.interventions - _reported
                    self.num_repetition_loop_breaks += _new_breaks
                    request._reported_repetition_breaks = _loop_breaker.interventions
                    _match = _loop_breaker.last_match
                    logger.warning(
                        "Broke exact token loop for agent request %s "
                        "before stream abort (period_tokens=%s repeats=%s "
                        "interventions=%d)",
                        request_id,
                        getattr(_match, "period_tokens", "unknown"),
                        getattr(_match, "repeats", "unknown"),
                        _loop_breaker.interventions,
                    )
            # Agent models can occasionally enter a perfectly periodic decode
            # loop after a tool interaction.  Once streamed, those deltas cannot
            # be retracted, so stop it in the scheduler before thousands of
            # useless tokens consume minutes of wall time.  Restrict this to
            # tool-bearing requests and exact, long token repetition: ordinary
            # chat/creative completions keep their historical semantics.
            repetition_match = None
            repetition_error: str | None = None
            if (
                finish_reason is None
                and request.has_tools
                and request.num_output_tokens % 8 == 0
            ):
                repetition_match = detect_repeated_token_suffix(
                    request.output_token_ids
                )
                if repetition_match is not None:
                    finish_reason = "abort"
                    repetition_error = (
                        "Model generation aborted: exact repetition loop "
                        "detected "
                        f"(period_tokens={repetition_match.period_tokens}, "
                        f"repeats={repetition_match.repeats})"
                    )
                    self.num_repetition_loop_stops += 1
                    logger.warning(
                        "Stopping agent request %s after exact token loop "
                        "(period_tokens=%d repeats=%d completion_tokens=%d)",
                        request_id,
                        repetition_match.period_tokens,
                        repetition_match.repeats,
                        request.num_output_tokens,
                    )
            stop_params = request.sampling_params.stop or []
            reasoning_stop_scope = getattr(
                request.sampling_params, "reasoning_stop_scope", None
            )
            # A model-opened ``<think>`` prefix can be ambiguous for its
            # first few characters. Scoped matching defers those bytes until
            # the opener is complete or disproved; on a terminal engine step
            # it must get one final search so a response ending at ``<thi``
            # still honors a user stop contained in that plain answer.
            terminal_scoped_check = (
                reasoning_stop_scope is not None and response.finish_reason is not None
            )
            if stop_params and (
                finish_reason is None
                or (
                    # Effective reason: a terminal stop or length step gets a
                    # final scan before the held tail is released. (Only the
                    # repetition guard above changes it, to "abort".)
                    finish_reason in ("stop", "length")
                    if stop_holdback
                    else terminal_scoped_check
                )
            ):
                decoder = getattr(request, "_decoder", None)
                if decoder is not None:
                    decoded_so_far = decoder.get_full_text()
                else:
                    decoded_so_far = self._decode_tokens(request.output_token_ids)
                # #1049 — for harmony-format models the stop-string
                # search must be scoped to the ``final`` channel body:
                # analysis-channel CoT routinely mentions user-supplied
                # stop markers while reasoning (agents like OpenHands
                # CodeActAgent set ``stop=['</execute_ipython>', ...]``
                # and the CoT names those markers verbatim), so a raw-
                # stream match prematurely terminates the request
                # before the final channel emits any content. Non-
                # harmony models keep the raw-stream match unchanged.
                # Non-harmony path preserves the pre-#1049 iteration-
                # order semantics (first stop-string in ``stop_params``
                # that appears anywhere in ``decoded_so_far`` wins) so
                # this change is a strict superset for harmony models
                # and a no-op for everyone else.
                # ``<think>``-style reasoning models have the same
                # problem: the route attaches a ``reasoning_stop_scope``
                # when a ``<think>`` reasoning parser is configured, and
                # stops then match only the answer after the reasoning
                # close. Requests without a scope keep the raw match.
                stop_match: tuple[str, int] | None = None
                if self._is_harmony_family:
                    from .reasoning.harmony_stop import find_stop_in_final_channel

                    stop_match = find_stop_in_final_channel(decoded_so_far, stop_params)
                elif reasoning_stop_scope is not None:
                    from .reasoning.think_stop import find_stop_in_answer

                    stop_match = find_stop_in_answer(
                        decoded_so_far,
                        stop_params,
                        reasoning_stop_scope,
                        terminal=terminal_scoped_check,
                    )
                else:
                    for stop_str in stop_params:
                        if stop_str and stop_str in decoded_so_far:
                            stop_match = (
                                stop_str,
                                decoded_so_far.index(stop_str),
                            )
                            break
                if stop_match is not None:
                    stop_str, idx = stop_match
                    # A length limit already reported by the generator
                    # sticks; the stop string is still trimmed from the text.
                    length_wins = (
                        finish_reason == "length" and not terminal_scoped_check
                    )
                    if not length_wins:
                        finish_reason = "stop"
                    # H-03: pin WHICH user-supplied stop fired so
                    # the Anthropic adapter can surface
                    # ``stop_reason="stop_sequence"`` +
                    # ``stop_sequence: <str>`` per the public spec.
                    # OpenAI's ``finish_reason="stop"`` bucket
                    # already lumps EOS and stop-string together so
                    # the OpenAI surface ignores this field.
                    if not length_wins:
                        output.matched_stop = stop_str
                    trimmed_total = decoded_so_far[:idx]
                    request.output_text = trimmed_total
                    stop_trimmed = True
                    # Adjust new_text so streaming clients only see the
                    # valid prefix, never the stop marker itself.
                    # Pre-token streaming surface ≡ the decoder's
                    # ``prev_text``  — what the client has seen so
                    # far. Computing it as ``decoded_so_far -
                    # new_text`` is fragile: when the incremental
                    # decoder holds back a U+FFFD-incomplete
                    # sequence ``new_text == ""`` but
                    # ``decoded_so_far`` grew, so the subtraction
                    # math reset to the wrong boundary and could
                    # leak or drop text on multibyte streams
                    # (codex r8 BLOCKING). Falling back to
                    # ``decoded_so_far - new_text`` only when no
                    # decoder is attached (text-only paths that
                    # decode in bulk).
                    if decoder is not None:
                        prev_text = decoder.prev_text
                    else:
                        prev_text = (
                            decoded_so_far[: -len(new_text)]
                            if new_text
                            else decoded_so_far
                        )
                    if len(trimmed_total) > len(prev_text):
                        output.new_text = trimmed_total[len(prev_text) :]
                    else:
                        output.new_text = ""

            if stop_params and stop_holdback:
                # Mirror the multimodal stop tail with a separate emitted boundary.
                # Only ``new_text`` needs the boundary: non-terminal outputs
                # carry no cumulative ``output_text``; the terminal one is set
                # below from the full (or stop-trimmed) text.
                decoder = getattr(request, "_decoder", None)
                if stop_trimmed:
                    text = request.output_text
                elif decoder is None:
                    text = self._decode_tokens(request.output_token_ids)
                elif finish_reason is not None:
                    text = decoder.get_full_text()
                else:
                    text = decoder.prev_text
                safe_upto = len(text)
                if finish_reason is None:
                    keep = max(len(s) for s in stop_params) - 1
                    for size in range(min(keep, len(text)), 0, -1):
                        if any(s.startswith(text[-size:]) for s in stop_params):
                            safe_upto -= size
                            break
                # Character offsets follow the decoder's own contract:
                # ``IncrementalDecoder.add_token`` already streams
                # ``full_text[len(prev_text):]``, so the emitted surface is
                # treated as append-only there too; this boundary adds no
                # new assumption about revised prefixes.
                emitted = request.stop_text_len or 0
                output.new_text = text[emitted:safe_upto]
                request.stop_text_len = safe_upto

            # Check if finished
            if finish_reason is not None:
                scheduler_generated_finish = response.finish_reason is None
                if scheduler_generated_finish:
                    self._retire_scheduler_finished_uid(response)
                response.finish_reason = finish_reason
                if response.finish_reason == "stop":
                    request.set_finished(RequestStatus.FINISHED_STOPPED)
                elif response.finish_reason == "length":
                    request.set_finished(RequestStatus.FINISHED_LENGTH_CAPPED)
                elif response.finish_reason == "abort":
                    request.set_finished(RequestStatus.FINISHED_ABORTED)

                output.finished = True
                output.finish_reason = response.finish_reason
                if response.finish_reason in ("stop", "length"):
                    output.timing_metrics = self.performance.timing_metrics_for_request(
                        request, token_monotonic
                    )
                    from .execution_reference import terminal_reference

                    runtime_method = getattr(self, "spec_decode_runtime_method", None)
                    if getattr(self.config, "mtp_continuous_batching", False):
                        runtime_method = "unknown"
                    output.execution_reference = terminal_reference(
                        request,
                        request.num_output_tokens,
                        runtime_method=runtime_method,
                    )
                request_mtp_counter = getattr(request, "_mtp_accept_counter", None)
                if request_mtp_counter is not None:
                    output.spec_decode_metrics = (
                        request_mtp_counter.snapshot().response_metrics()
                    )
                # #4092: surface PFlash compression on the terminal output so
                # the API layer can tell the client its prompt was shortened.
                pflash_metadata = request.pflash_metadata
                if pflash_metadata is not None and pflash_metadata.get(
                    "compressed", False
                ):
                    output.prompt_compression = {
                        "original_tokens": pflash_metadata["original_tokens"],
                        "kept_tokens": pflash_metadata["kept_tokens"],
                    }
                if repetition_error is not None:
                    output.error = repetition_error
                    # Mark this abort as the graceful repetition-guard stop so
                    # the engine returns the partial output as 200 (finish_reason
                    # remapped) instead of raising 503 like a genuine runtime
                    # abort. Other abort sources (Metal/OOM recovery) leave
                    # error_kind None → they stay on the raise→503 path.
                    output.error_kind = "repetition"
                finished_ids.add(request_id)

                if stop_trimmed:
                    # request.output_text was already truncated to the prefix
                    # before the stop string — using that as the final output
                    # preserves the truncation; re-decoding here would put the
                    # stop marker back in.
                    output.output_text = request.output_text
                    self._cleanup_detokenizer(request_id)
                else:
                    # Decode full output using decoder if available (ensures
                    # any held-back multi-byte chars are flushed)
                    decoder = getattr(request, "_decoder", None)
                    if decoder is not None:
                        output.output_text = decoder.get_full_text()
                    else:
                        output.output_text = self._decode_tokens(
                            request.output_token_ids
                        )
                    request.output_text = output.output_text
                    self._cleanup_detokenizer(request_id)

                # A scheduler-owned terminal (text stop / repetition abort)
                # can end a lane before the model-side stop matcher does.  In
                # that case the response has no cache yet: detach the uid at
                # this same delivery boundary and promote its target/draft
                # state onto the response before the normal finalization path
                # below runs.  Native model terminals already carry a cache
                # and skip this branch.
                if (
                    getattr(response, "prompt_cache", None) is None
                    and request.batch_uid is not None
                    and self.batch_generator is not None
                    and (
                        (
                            continuous_driver := getattr(
                                self.batch_generator,
                                "_continuous_mtp_driver",
                                None,
                            )
                        )
                        is not None
                        and continuous_driver.owns_uid(request.batch_uid)
                    )
                ):
                    try:
                        extracted = self.batch_generator.remove(
                            [request.batch_uid], return_prompt_caches=True
                        )
                        payload = extracted.get(request.batch_uid)
                        if isinstance(payload, tuple) and len(payload) == 2:
                            response.prompt_cache = payload[0]
                            response.all_tokens = payload[1]
                        sidecars = getattr(
                            self.batch_generator,
                            "_continuous_mtp_removed_states",
                            {},
                        )
                        mtp_state = sidecars.pop(request.batch_uid, None)
                        if mtp_state is not None:
                            response.mtp_state = mtp_state
                    except Exception as exc:  # noqa: BLE001 - best-effort cache
                        logger.debug(
                            "Failed to detach terminal cache for %s: %s",
                            request_id,
                            exc,
                        )

                # Extract cache for future reuse (critical for agentic multi-turn)
                if hasattr(response, "prompt_cache"):
                    try:
                        # prompt_cache may be callable or direct attribute
                        if callable(response.prompt_cache):
                            raw_cache = response.prompt_cache()
                        else:
                            raw_cache = response.prompt_cache

                        if raw_cache:
                            # For paged cache, extract actual tensor states
                            # This allows cache to survive BatchGenerator recreation
                            if self.block_aware_cache is not None:
                                extracted_cache = self._extract_cache_states(raw_cache)
                                if extracted_cache:
                                    request._extracted_cache = extracted_cache
                                    logger.debug(
                                        f"Extracted {len(extracted_cache)} layer states "
                                        f"for request {request_id}"
                                    )
                            else:
                                # Standard cache stores object references
                                self._attach_hybrid_checkpoints(
                                    getattr(request, "batch_uid", None), raw_cache
                                )
                                request._extracted_cache = raw_cache
                    except Exception as e:
                        logger.debug(f"Failed to extract cache for {request_id}: {e}")

                # Continuous self-MTP terminal responses carry the detached
                # draft cache plus exact seed hidden state alongside the target
                # cache. Keep that opaque sidecar on the request through
                # finalization so APC/turnover integrations can persist the
                # pair without reconstructing state from delivered tokens.
                if getattr(response, "mtp_state", None) is not None:
                    request._continuous_mtp_state = response.mtp_state

                self.total_completion_tokens += request.num_output_tokens
                self.num_requests_processed += 1
                terminal_performance_requests.append(request)

                logger.debug(
                    f"Request {request_id} finished: {response.finish_reason}, "
                    f"{request.num_output_tokens} tokens"
                )

            outputs.append(output)

        if prompt_tps_this_batch > 0:
            self._last_prompt_tps = prompt_tps_this_batch
        # Commit observability outcomes only after every response in the step
        # has processed successfully. If a later response raises, EngineCore
        # converts all pending clients to failures; recording an earlier
        # success here would make lifetime deduplication reject that outcome.
        for request in terminal_performance_requests:
            self.performance.record_finished_performance(request)
        return outputs, finished_ids

    def _safe_disk_checkpoint(self, request: Request, response: Any) -> None:
        """Wrap ``_maybe_disk_checkpoint`` in a never-raise contract.

        Every *expected* skip path inside ``_maybe_disk_checkpoint`` is
        an explicit early-return — interval disabled, request has no
        active batch, cache extraction not yet available, etc. Any
        exception that reaches this wrapper is by definition
        unexpected: the wrong-attribute typos shipped in PR #919
        (``self.scheduler_config`` for the config and ``self.batch_gen``
        for the BatchGenerator) raised AttributeError here every step
        and stayed silent at ``logger.debug`` for two releases. The
        wrapper surfaces them at ``warning`` and bumps a Prometheus
        error counter so the next class of bug is visible in both the
        log and ``/metrics``. The wrapper itself never raises — a bug
        in disk-IO must not crash the decode path on a live server.

        Tested in ``tests/test_scheduler_disk_kv_hook.py`` —
        ``test_safe_disk_checkpoint_records_silent_failure`` is the
        explicit regression guard for the silent-swallow class of bug.
        """
        try:
            self._maybe_disk_checkpoint(request, response)
        except Exception as _ckpt_err:  # pragma: no cover — defensive
            # Late import so a broken disk_kv_checkpoint module
            # (e.g. ImportError on a stripped-down deployment) never
            # bubbles up from the error path itself.
            try:
                from .runtime import disk_kv_checkpoint as _dkc_err

                _dkc_err.record_hook_error()
            except Exception:  # pragma: no cover — defensive of the defensive
                pass
            logger.warning(
                "[kv_checkpoint] hook raised for %s: %r",
                request.request_id,
                _ckpt_err,
            )

    def _maybe_disk_checkpoint(self, request: Request, response: Any) -> None:
        """Trigger a disk-backed KV checkpoint at the next 256-tok boundary.

        R15-P1 (task #296) hook. Called once per response from
        ``_process_batch_responses`` after the token has been appended to
        the request. Gated tightly so disabled servers pay nothing:

        - ``self.config.kv_disk_checkpoint_interval == 0`` →
          immediate return. This is the dominant case for the first wave
          of deploys (operators opt in deliberately).
        - Lazy per-request bookkeeping: a ``_kv_checkpoint_state`` attr
          is attached to ``request`` on first crossing so the watermark
          survives across steps.
        - Cache extraction is best-effort — the active batch is the
          authoritative source via ``batch.extract_cache(e)``; when the
          batch doesn't expose it (e.g. between steps, during
          chunked-prefill finalization, or on a hybrid generator without
          the upstream API), the watermark stays put and the next step
          gets another shot.

        Any failure is swallowed with a debug log; the caller wraps this
        whole method in a broad try/except as belt-and-suspenders.
        """
        if not getattr(request.sampling_params, "cache_persist", True):
            return
        if request.sampling_params.prompt_logprobs is not None:
            return
        interval = getattr(self.config, "kv_disk_checkpoint_interval", 0)
        if interval is None or interval <= 0:
            return

        from . import disk_caches

        if disk_caches.disabled():
            return

        # Lazy import keeps the module-load cost of rapid_mlx.scheduler
        # zero when the disk checkpoint feature is never used (the runtime
        # subpackage imports mlx_lm symbols that aren't free).
        from .runtime import disk_kv_checkpoint as _dkc

        # Total tokens already in the cache — prompt + every output token
        # we have already appended. ``num_tokens`` is the canonical sum
        # on the Request dataclass and accounts for PFlash's bypass shape.
        num_tokens = request.num_tokens

        state = getattr(request, "_kv_checkpoint_state", None)
        if state is None:
            state = _dkc.RequestCheckpointState(
                req_hash=_dkc.request_hash(
                    request.request_id, model_name=getattr(self, "_model_name", None)
                ),
                interval=interval,
                last_checkpoint_at=0,
                requires_full_checkpoint=_dkc.model_requires_full_checkpoint(
                    getattr(self, "_model_name", None)
                ),
                kv_dtype=getattr(self.config, "kv_cache_dtype", "bf16") or "bf16",
                model_name=getattr(self, "_model_name", None),
            )
            request._kv_checkpoint_state = state

        # A serializer failure is cache-shape specific and will not recover on
        # the next decode token.  Retrying every step would repeatedly walk a
        # potentially huge cache and flood logs for the rest of the request.
        if state.disabled:
            return

        if not _dkc.should_checkpoint(num_tokens, state.last_checkpoint_at, interval):
            return

        # Try to pull the cache off the active batch. The mlx-lm 0.31+
        # GenerationBatch lives on ``batch_gen._generation_batch`` and
        # exposes ``extract_cache(e)``; older builds expose the same
        # method directly on ``batch_gen.active_batch``. Walking both
        # surfaces keeps this hook portable across the mlx-lm versions
        # rapid-mlx supports.
        batch = getattr(self, "batch_generator", None)
        if batch is None:
            return
        gen_batch = getattr(batch, "_generation_batch", None) or getattr(
            batch, "active_batch", None
        )
        if gen_batch is None:
            return
        try:
            uids = list(gen_batch.uids)
        except AttributeError:
            return
        try:
            e = uids.index(request.batch_uid)
        except (ValueError, AttributeError):
            return

        try:
            cache = gen_batch.extract_cache(e)
        except Exception:
            return
        if not cache:
            return

        new_offset, _path = _dkc.maybe_write_checkpoint(
            cache,
            root=_dkc.get_default_root(),
            req_hash=state.req_hash,
            num_tokens=num_tokens,
            last_checkpoint_at=state.last_checkpoint_at,
            interval=interval,
            kv_dtype=state.kv_dtype,
            requires_full_checkpoint=state.requires_full_checkpoint,
            model_name=state.model_name,
            **_cache_persist_kwargs(request),
        )
        state.last_checkpoint_at = new_offset
        if _path is None:
            state.disabled = True
            return

        # Cheap disk-cap check: only fires when bytes actually moved.
        # The enforce_disk_cap helper is itself lock-guarded so racing
        # write/evict callers serialize correctly.
        try:
            _dkc.enforce_disk_cap(_dkc.get_default_root())
        except Exception as _evict_err:  # pragma: no cover — defensive
            # Promoted from debug to warning + error counter for the
            # same reason as the outer wrapper at the call site: every
            # expected skip is an early-return inside enforce_disk_cap,
            # so anything reaching here is an unexpected fault.
            try:
                _dkc.record_hook_error()
            except Exception:  # pragma: no cover — defensive of the defensive
                pass
            logger.warning("[kv_checkpoint] enforce_disk_cap failed: %r", _evict_err)

    def _cleanup_finished(self, finished_ids: set[str]) -> None:
        """Clean up finished requests and store caches for reuse."""
        if finished_ids:
            self._stored_since_pressure_check = True
        for request_id in finished_ids:
            request = self.running.get(request_id)

            # PFlash bypass: compressed requests skip the prefix-cache
            # store entirely. Their prompt_token_ids holds the
            # compressed subsequence so a stored entry would be keyed by
            # positions that do not match any real prompt prefix.
            pflash_skip_store = request is not None and _skip_prefix_cache(request)

            # Store cache for future reuse
            if (
                request is not None
                and request.prompt_token_ids
                and not pflash_skip_store
            ):
                if self.block_aware_cache is not None:
                    # Store in paged cache
                    # Key includes both prompt and output tokens for multi-turn chat caching
                    stored_table = None
                    if (
                        hasattr(request, "_extracted_cache")
                        and request._extracted_cache is not None
                    ):
                        try:
                            full_token_sequence = list(request.prompt_token_ids) + list(
                                request.output_token_ids
                            )
                            stored_table = self.block_aware_cache.store_cache(
                                request_id,
                                full_token_sequence,
                                request._extracted_cache,
                            )
                            logger.debug(
                                f"Stored paged cache for request {request_id} "
                                f"({len(full_token_sequence)} tokens: {len(request.prompt_token_ids)} prompt + {len(request.output_token_ids)} output)"
                            )
                        except Exception as e:
                            logger.debug(
                                f"Failed to store paged cache for {request_id}: {e}"
                            )
                    if stored_table is None:
                        # Nothing stored (no extracted cache, unsupported
                        # layout, or store failure): no entry owns this
                        # request's blocks, so release any refs a fetch hit
                        # acquired. Idempotent no-op when nothing is held.
                        self.block_aware_cache.release_cache(request_id)
                    # NOTE (stored case): do NOT call release_cache — the
                    # stored entry owns the blocks so future requests can
                    # share them; pressure-driven LRU eviction cleans up.

                elif self.memory_aware_cache is not None:
                    # Keep mid-prefill entry as prefix cache for future
                    # requests that share a common prefix (e.g. same system
                    # prompt + tools but different user message).  LRU
                    # eviction handles memory pressure.

                    # Store in memory-aware prefix cache
                    # Key includes both prompt and output tokens for multi-turn chat caching
                    if (
                        hasattr(request, "_extracted_cache")
                        and request._extracted_cache is not None
                        and self._protect_boundary_behind_completion(
                            request, request._extracted_cache
                        )
                    ):
                        try:
                            full_token_sequence = list(request.prompt_token_ids) + list(
                                request.output_token_ids
                            )
                            import time as _time

                            _store_t0 = _time.monotonic()
                            stored = self.memory_aware_cache.store(
                                full_token_sequence,
                                request._extracted_cache,
                                evict_prefixes=False,
                                **_cache_persist_kwargs(request),
                            )
                            self._touch_boundary_entry(request)
                            _store_dt = _time.monotonic() - _store_t0
                            # NOTE: We intentionally do NOT store a prompt-only
                            # cache entry.  Hybrid Mamba+Transformer models
                            # (like Qwen3-Coder-Next) have MambaCache layers
                            # whose state is cumulative and cannot be trimmed
                            # back to "prompt only".  Reusing such state causes
                            # the model to immediately produce EOS.
                            # The full prompt+output entry is stored above; a
                            # future request with the same prompt will hit the
                            # supersequence match path in the fetch, which is
                            # now disabled for safety (see memory_cache.py).

                            logger.info(
                                f"[cache_store] request={request_id[:12]} "
                                f"tokens={len(full_token_sequence)} "
                                f"({len(request.prompt_token_ids)} prompt + {len(request.output_token_ids)} output) "
                                f"stored={stored} time={_store_dt:.3f}s "
                                f"cache_entries={len(self.memory_aware_cache._entries)} "
                                f"cache_mem={self.memory_aware_cache._current_memory / 1e6:.0f}MB"
                            )
                            # Release the original FP16 cache reference so
                            # memory can be reclaimed (the quantized copy
                            # lives inside the prefix cache now).
                            request._extracted_cache = None
                        except Exception as e:
                            logger.debug(
                                f"Failed to store memory-aware cache for {request_id}: {e}"
                            )

                elif self.prefix_cache is not None:
                    # Store in legacy prefix cache
                    # Key includes both prompt and output tokens for multi-turn chat caching
                    # The next turn's prompt will include the previous response
                    if (
                        hasattr(request, "_extracted_cache")
                        and request._extracted_cache is not None
                    ):
                        try:
                            full_token_sequence = list(request.prompt_token_ids) + list(
                                request.output_token_ids
                            )
                            self.prefix_cache.store_cache(
                                full_token_sequence,
                                request._extracted_cache,
                            )
                            logger.debug(
                                f"Stored cache for request {request_id} "
                                f"({len(full_token_sequence)} tokens: {len(request.prompt_token_ids)} prompt + {len(request.output_token_ids)} output)"
                            )
                        except Exception as e:
                            logger.debug(f"Failed to store cache for {request_id}: {e}")

            # Evaluate stored cache tensors incrementally (per-layer) to prevent
            # a deferred batch evaluation spike when all lazy ops resolve at once.
            # This spreads the VRAM cost across smaller per-layer evaluations.
            if (
                request is not None
                and hasattr(request, "_extracted_cache")
                and request._extracted_cache
            ):
                for layer in request._extracted_cache:
                    if isinstance(layer, dict) and "state" in layer:
                        keys, values = layer["state"]
                        mx.eval(keys, values)
                    elif hasattr(layer, "keys") and hasattr(layer, "values"):
                        keys_attr = layer.keys
                        values_attr = layer.values
                        if not callable(keys_attr) and not callable(values_attr):
                            mx.eval(keys_attr, values_attr)

            # Release all cache references on the request so Metal buffers
            # can be freed.  The prefix cache (if any) holds its own copy;
            # keeping a second reference here pins the buffers in wired memory
            # until the request object is GC'd (issue #442).
            if request is not None:
                request.prompt_cache = None
                request._prompt_scoring_state = None
                request._extracted_cache = None

            # Remove from running
            if request_id in self.running:
                del self.running[request_id]

            # Remove UID mappings
            if request_id in self.request_id_to_uid:
                uid = self.request_id_to_uid[request_id]
                if uid in self.uid_to_request_id:
                    del self.uid_to_request_id[uid]
                self._hybrid_checkpoints.pop(uid, None)
                # #558 PR-3: drop the finished uid's grammar processor state so
                # it can't linger and re-map onto a reused uid (the uid is
                # already out of the batch by the time cleanup runs).
                self._forget_uid_grammar(uid)
                del self.request_id_to_uid[request_id]

            # Track as finished
            self.finished_req_ids.add(request_id)

        # Free Metal command buffers after cleanup (prevents end-of-generation spike)
        if finished_ids:
            mx.clear_cache()

    def _is_cache_corruption_error(self, error: Exception) -> bool:
        """Check if an error indicates cache corruption."""
        error_str = str(error)
        return any(pattern in error_str for pattern in CACHE_CORRUPTION_PATTERNS)

    def _recover_from_cache_error(self) -> None:
        """Recover from cache corruption error."""
        # Properly close batch generator (this is the source of the corruption)
        self._close_batch_generator()
        self._current_sampler_params = None

        # Clear caches
        if self.block_aware_cache is not None:
            self.block_aware_cache.clear()
        if self.memory_aware_cache is not None:
            self.memory_aware_cache.clear()
        if self.prefix_cache is not None:
            self.prefix_cache.clear()

        # Clear UID mappings
        self.request_id_to_uid.clear()
        self.uid_to_request_id.clear()

        logger.info("Cache recovery completed")

    def _recover_from_generation_error(self) -> set[str]:
        """Recover from fatal generation error (OOM, Metal crash).

        Aborts all running requests and resets batch state.
        Unlike cache corruption recovery, does NOT reschedule —
        the request that OOMed would just OOM again.

        Returns:
            Set of aborted request IDs.
        """
        # Preserve the existing pressure policy's view of the failed step.
        # Retiring its graph first would hide the pressure from the next
        # maintenance tick and retain prefixes that prevent the next batch.
        try:
            self.evict_prefix_cache_under_pressure()
        except Exception as exc:
            logger.warning("Prefix pressure reclaim during recovery failed: %s", exc)
        self._close_batch_generator()
        self._current_sampler_params = None

        # Abort all running requests
        aborted_ids: set[str] = set()
        for request_id in list(self.running):
            request = self.running.get(request_id)
            if request is not None:
                self.performance.record_failed_performance(request)
                request._prefill_memory_sampled = False
                request.set_finished(RequestStatus.FINISHED_ABORTED)
                request.prompt_cache = None
                request._prompt_scoring_state = None
                request._extracted_cache = None
                request._continuous_mtp_state = None
                request.batch_uid = None
            # Discard failed KV; do not route through successful cache storage.
            if self.block_aware_cache is not None:
                try:
                    self.block_aware_cache.release_cache(request_id)
                except Exception as exc:
                    logger.warning(
                        "Failed to release cache for request %s during recovery: %s",
                        request_id,
                        exc,
                    )
            aborted_ids.add(request_id)
            self.finished_req_ids.add(request_id)
        self.running.clear()
        self._detokenizer_pool.clear()

        # Clear processor ownership before UIDs can be reused.
        for uid in list(self.uid_to_request_id):
            self._forget_uid_grammar(uid)
        self._realign_grammar_logits_processors()
        # Clear UID mappings (batch generator is gone)
        self.request_id_to_uid.clear()
        self.uid_to_request_id.clear()

        # Release Metal memory
        mx.clear_cache()

        logger.warning(
            f"[generation_error_recovery] aborted {len(aborted_ids)} running requests, "
            f"batch generator closed, Metal cache cleared"
        )
        return aborted_ids

    def _reschedule_running_requests(self) -> None:
        """Move running requests back to waiting queue for retry."""
        count = 0
        for request_id, request in list(self.running.items()):
            if request.mongrel_kv is not None:
                # Never requeue a MongrelKV request with prompt_cache=None; doing
                # so would disarm hydration and silently prefill only the suffix.
                request.set_finished(RequestStatus.FINISHED_ABORTED)
                request.batch_uid = None
                request.prompt_cache = None
                request._prompt_scoring_state = None
                del self.running[request_id]
                self.requests.pop(request_id, None)
                continue
            # Reset request state
            request.status = RequestStatus.WAITING
            request.batch_uid = None
            request.prompt_cache = None
            request._prompt_scoring_state = None
            request.cached_tokens = 0
            request.remaining_tokens = request.prompt_token_ids

            # Move to waiting queue (at front for priority)
            self.waiting.appendleft(request)
            del self.running[request_id]
            count += 1

        if count > 0:
            logger.info(f"Rescheduled {count} requests for retry")

    def fail_step(self, exc: Exception) -> SchedulerOutput:
        """Retire failed work on the step thread, preserving unscheduled work."""
        request_id = getattr(self, "_step_request_id", None)
        self._arm_prefill_gpu_hold(exc)
        # Recovery may retire request objects; preserve logical usage for the
        # route's memory-window classification before any cleanup runs.
        token_counts = {
            rid: (request.num_prompt_tokens, request.num_output_tokens)
            for rid, request in self.requests.items()
        }
        self._step_request_id = None
        if request_id is not None:
            aborted_ids = {request_id}
        else:
            failures = getattr(self, "_consecutive_step_failures", 0) + 1
            self._consecutive_step_failures = failures
            fatal = failures >= 10
            # A shared forward pass has no trustworthy row attribution.
            aborted_ids = self._recover_from_generation_error()
            if self._admitting_request_id is not None:
                aborted_ids.add(self._admitting_request_id)
            self._admitting_request_id = None
            if fatal:
                aborted_ids.update(
                    rid
                    for rid, request in self.requests.items()
                    if not RequestStatus.is_finished(request.status)
                )
        for rid in aborted_ids:
            request = self.requests.get(rid)
            if request is not None and not RequestStatus.is_finished(request.status):
                self.performance.record_failed_performance(request)
                self._do_abort_request(rid)
                request.set_finished(RequestStatus.FINISHED_ABORTED)
                request._continuous_mtp_state = None
                request.batch_uid = None
        kind = classify_engine_abort(exc)
        if request_id is not None and kind == "insufficient_memory":
            try:
                mx.clear_cache()
            except Exception:
                pass
        message = inference_aborted_error_payload(
            InferenceAbortedError("", error_kind=kind)
        )["message"]
        return SchedulerOutput(
            outputs=[
                RequestOutput(
                    request_id=rid,
                    finished=True,
                    finish_reason="abort",
                    error=message,
                    error_kind=kind,
                    prompt_tokens=token_counts.get(rid, (0, 0))[0],
                    completion_tokens=token_counts.get(rid, (0, 0))[1],
                )
                for rid in aborted_ids
            ],
            finished_request_ids=aborted_ids,
        )

    def step(self, max_retries: int = 1) -> SchedulerOutput:
        """
        Execute one scheduling step with automatic error recovery.

        This method:
        1. Schedules waiting requests into the batch
        2. Runs one generation step via BatchGenerator
        3. Processes outputs and handles finished requests
        4. Automatically recovers from cache corruption errors

        Args:
            max_retries: Number of times to retry on cache errors (default 1)

        Returns:
            SchedulerOutput with results of this step
        """
        output = SchedulerOutput()
        self._step_request_id = None
        self._admitting_request_id = None

        # Process pending aborts FIRST (in executor thread, safe for MLX)
        self._process_pending_aborts()
        # #1759: the engine has no consumer for a running request once its
        # canonical tracking entry is gone.  Reconcile that invariant before
        # invoking BatchGenerator.next(), otherwise a lost disconnect-abort can
        # spend this and every later tick decoding a ghost slot.
        self._reconcile_orphaned_running_requests()

        for attempt in range(max_retries + 1):
            try:
                self._relieve_pressure_after_store()
                # Schedule waiting requests
                scheduled = self._schedule_waiting()
                self._resume_parked_prefill()
                self._step_request_id = None
                self._admitting_request_id = None
                output.scheduled_request_ids = [r.request_id for r in scheduled]
                # Use model_prompt_tokens — when PFlash engages the
                # prefill workload is the compressed length, not the
                # logical (client-visible) prompt length.
                output.num_scheduled_tokens = sum(
                    r.model_prompt_tokens or r.num_prompt_tokens for r in scheduled
                )

                # Run generation step if we have running requests
                if self.batch_generator is not None and self.running:
                    # #558 PR-3: repair any grammar processor↔uid positional
                    # desync before decoding this tick. Armed ONLY while a
                    # grammar is actually in flight, or a finished grammar is
                    # still tombstoned (so its leaked slot is swept even when it
                    # was the last one). Penalty-only requests do NOT arm this —
                    # their entries in ``uid_to_request_processors`` are passive
                    # reconstruction state used when a grammar realign fires;
                    # arming on them would run an O(batch) rebuild every token on
                    # the plain decode hot path (codex #558-PR3).
                    if self._realign_guard_armed():
                        self._realign_grammar_logits_processors()
                    # mlx-lm consumes at most one prompt chunk in this call.
                    # Tighten that chunk before dispatch when a long cold or
                    # cache-miss prefill is approaching the unified-memory cap.
                    self._apply_adaptive_prefill_size()
                    _prefill_cost_before = self._prefill_cost_probe()
                    _prefill_memory_before = self._begin_prefill_memory_sample()
                    if self._step_timing_enabled:
                        st = getattr(self, "_steptime", None)
                        if st is None:
                            # [next_samples, outside_samples, count, end_stamp]
                            st = self._steptime = [[], [], 0, 0.0]
                        _t0 = time.perf_counter()
                        if st[3]:
                            st[1].append(_t0 - st[3])
                            st[3] = 0.0
                        raw_next = self._next_with_fair_share()
                        st[0].append(time.perf_counter() - _t0)
                        st[2] += 1
                        if st[2] % 256 == 0:
                            _nx = sorted(st[0])
                            _ou = sorted(st[1]) or [0.0]
                            logger.warning(
                                "[STEPTIME] n=%d next mean=%.2f p50=%.2f "
                                "p90=%.2f max=%.1f | outside mean=%.2f "
                                "p50=%.2f p90=%.2f max=%.1f (ms, window)",
                                st[2],
                                sum(_nx) / len(_nx) * 1e3,
                                _nx[len(_nx) // 2] * 1e3,
                                _nx[int(len(_nx) * 0.9)] * 1e3,
                                _nx[-1] * 1e3,
                                sum(_ou) / len(_ou) * 1e3,
                                _ou[len(_ou) // 2] * 1e3,
                                _ou[int(len(_ou) * 0.9)] * 1e3,
                                _ou[-1] * 1e3,
                            )
                            st[0], st[1] = [], []
                    else:
                        raw_next = self._next_with_fair_share()
                    self._finish_prefill_memory_sample(_prefill_memory_before, raw_next)
                    self._record_prefill_cost(_prefill_cost_before)
                    # Bound functional recurrent-state graphs without forcing
                    # a host synchronization on every token. The barrier fires
                    # off the live chain DEPTH (steps since the last barrier),
                    # evaluated against an interval that widens at low batch so
                    # a single stream stops paying the host sync ~8× more often
                    # than a batch of eight. Keying off depth (not the global
                    # step counter) makes a batch-size change re-check the
                    # accumulated chain immediately: a deep B=1 chain that
                    # meets the tighter high-concurrency interval materializes
                    # on the very next step instead of drifting to the next
                    # global-step multiple (codex #1895).
                    _active_seqs = len(self.running) if self.running else 1
                    _raw_running = len(self.running) if self.running else 0
                    if self._recurrent_prev_running == 0 and _raw_running > 0:
                        # Idle -> active edge: a sequence just entered an empty
                        # batch and may carry an unmaterialized prefill graph.
                        # Seed the depth to the interval so THIS step arms the
                        # barrier (fresh scheduler or long-idle one alike).
                        self._recurrent_chain_depth = (
                            self._recurrent_materialize_interval(_active_seqs)
                        )
                    self._recurrent_prev_running = _raw_running
                    self._recurrent_chain_depth += 1
                    if (
                        self._recurrent_chain_depth
                        >= self._recurrent_materialize_interval(_active_seqs)
                        or self._recurrent_chain_over_byte_budget()
                    ):
                        self._materialize_active_recurrent_cache()
                        self._recurrent_chain_depth = 0
                        self._recurrent_chain_base_bytes = (
                            self._current_metal_active_bytes()
                        )
                    output.has_work = True

                    # mlx-lm 0.31+ returns (prompt_responses, generation_responses) tuple
                    # older versions return a flat list of responses
                    if isinstance(raw_next, tuple):
                        prompt_responses, responses = raw_next
                        if (
                            getattr(self.config, "scheduling_policy", "fcfs")
                            == "shortest_validated_tail"
                        ):
                            self._shortest_tail_runtime_supported = True
                            self._record_prompt_promotions(prompt_responses)
                        self._record_prompt_progress(prompt_responses)
                        self._record_hybrid_checkpoints(prompt_responses)
                        self._snapshot_promoted_prompts(prompt_responses)
                        # issue #427: per-message boundary snapshot for
                        # multi-turn hybrid workloads (segment finished
                        # but prompt still has tail to process).
                        self._snapshot_boundary_segments(prompt_responses)
                        self._snapshot_shared_prefix_segments(prompt_responses)
                    else:
                        self._fallback_from_unobservable_prompt_runtime()
                        responses = raw_next

                    if responses:
                        outputs, finished_ids = self._process_batch_responses(responses)
                        output.outputs = outputs
                        output.finished_request_ids = finished_ids
                        self._cleanup_finished(finished_ids)

                for request in scheduled:
                    if (
                        request.sampling_params.prompt_logprobs is not None
                        and request.sampling_params.max_tokens == 0
                    ):
                        output.outputs.append(
                            RequestOutput(
                                request_id=request.request_id,
                                finished=True,
                                finish_reason=(
                                    "abort"
                                    if request.status
                                    == RequestStatus.FINISHED_CANCELLED
                                    else "length"
                                ),
                                prompt_tokens=request.num_prompt_tokens,
                                completion_tokens=0,
                            )
                        )
                        output.finished_request_ids.add(request.request_id)
                        self.num_requests_processed += 1
                        if request.status != RequestStatus.FINISHED_CANCELLED:
                            self.performance.record_finished_performance(request)
                        self._cleanup_finished({request.request_id})
                        output.has_work = True

                # #558 PR-3: reconcile grammar processors when idle. The realign
                # guard (which scrubs leaked slots AND flushes tombstones) only
                # runs while requests are running, so if the LAST grammar request
                # finished this tick and the batch is now empty, (a) a stale
                # positional ``logits_processors`` list could linger and be
                # inherited by the next admitted plain request, and (b) the
                # tombstoned processor would stay strongly referenced through the
                # idle period. Route through the realign method (not a bare
                # flush): with zero uids it takes the no-live-slots branch, which
                # scrubs ``bg.logits_processors`` to ``[]`` before forgetting the
                # tombstones — closing the leaked-slot inheritance gap (codex
                # #558-PR3 blocking).
                if self._stateful_tombstones and not self.running:
                    self._realign_grammar_logits_processors()

                # Success - break out of retry loop
                self._consecutive_step_failures = 0
                break

            except TypeError as e:
                # Catch the NoneType error specifically
                if getattr(self, "_step_request_id", None) is not None:
                    output = self.fail_step(e)
                    break
                if self._is_cache_corruption_error(e):
                    if any(r.mongrel_kv is not None for r in self.running.values()):
                        output = self.fail_step(e)
                        break
                    if attempt < max_retries:
                        logger.warning(
                            f"Cache corruption detected (attempt {attempt + 1}), "
                            f"performing recovery and retry..."
                        )
                        # Deep reset to recover
                        self._recover_from_cache_error()
                        # Re-add any running requests back to waiting
                        self._reschedule_running_requests()
                    else:
                        logger.error(
                            f"Cache corruption not recoverable after "
                            f"{max_retries + 1} attempts"
                        )
                        raise
                else:
                    raise
            except Exception as e:
                import traceback

                logger.error(
                    "Error in batch generation step: %s\n%s", e, traceback.format_exc()
                )
                output = self.fail_step(e)
                break

        if self._step_timing_enabled and hasattr(self, "_steptime"):
            self._steptime[3] = time.perf_counter()

        # Clear finished tracking for next step
        self.finished_req_ids = set()

        # Adaptive interval: scale inversely with concurrency to prevent
        # Metal resource handle exhaustion under high-concurrency workloads.
        active_seqs = len(self.running)
        min_interval = max(4, self._clear_cache_interval // 4)
        effective_interval = max(
            min_interval, self._clear_cache_interval // max(1, active_seqs // 8)
        )

        self._step_count += 1
        if self._step_count % effective_interval == 0:
            # Evaluate batch tokens to collapse lazy concatenation chains
            # mlx-lm 0.31+ renamed active_batch to _generation_batch
            _active = None
            if self.batch_generator is not None:
                _active = getattr(
                    self.batch_generator, "active_batch", None
                ) or getattr(self.batch_generator, "_generation_batch", None)
            if _active is not None and hasattr(_active, "tokens"):
                tokens = _active.tokens
                if tokens:
                    mx.eval(*tokens)
            mx.clear_cache()

        # Periodically log memory stats for monitoring
        if self._step_count % self._memory_log_interval == 0:
            try:
                if mx.metal.is_available():
                    active_gb = mx.get_active_memory() / 1e9
                    peak_gb = cumulative_peak_bytes() / 1e9
                    cache_gb = mx.get_cache_memory() / 1e9
                    logger.info(
                        f"[Metal memory] active={active_gb:.1f}GB "
                        f"peak={peak_gb:.1f}GB cache={cache_gb:.1f}GB "
                        f"step={self._step_count} "
                        f"running={len(self.running)} waiting={len(self.waiting)}"
                    )
            except Exception:
                pass

        return output

    def _recurrent_materialize_interval(self, active_seqs: int) -> int:
        """Steps between recurrent-state barriers for the current batch depth.

        The barrier's cost is a host ``mx.eval`` sync that cannot overlap
        the decode pipeline; at B=1 it is a visible ~3% decode-rate tax.
        Its *purpose* is to cap the lazy-graph handle count, which grows as
        ``active_seqs × steps_since_barrier``. Holding that product at the
        same 64-unit budget the flat every-8 barrier already sustains at
        batch 8 lets a single stream materialize every 64 steps instead of
        every 8 — 8× fewer stalls, identical peak handles. Concurrency keeps
        the #1834 every-8 floor.
        """
        if active_seqs < 1:
            active_seqs = 1
        interval = _RECURRENT_MATERIALIZE_HANDLE_BUDGET // active_seqs
        if interval < _RECURRENT_CACHE_MATERIALIZE_INTERVAL:
            return _RECURRENT_CACHE_MATERIALIZE_INTERVAL
        if interval > _RECURRENT_MATERIALIZE_MAX_INTERVAL:
            return _RECURRENT_MATERIALIZE_MAX_INTERVAL
        return interval

    def _recurrent_chain_over_byte_budget(self) -> bool:
        """True when the chain since the last barrier holds too many bytes.

        Checked only from the every-8 floor on, so the widened low-batch
        interval keeps its fewer host syncs wherever a chain stays flat in
        bytes, and a layout whose chain does hold memory is bounded to a few
        steps of growth instead of ``MAX_INTERVAL`` steps.
        """
        base = self._recurrent_chain_base_bytes
        if base is None:
            return False
        now = self._current_metal_active_bytes()
        if now < base:
            # Memory was released elsewhere (a finished request, an evicted
            # cache entry): measure the chain from the lower level, or that
            # drop would hide the same amount of chain growth.
            self._recurrent_chain_base_bytes = base = now
        if self._recurrent_chain_depth < _RECURRENT_CACHE_MATERIALIZE_INTERVAL:
            return False
        return now - base >= _RECURRENT_MATERIALIZE_BYTE_BUDGET

    def _materialize_active_recurrent_cache(self) -> int:
        """Detach lazy recurrent-cache updates from prior decode steps.

        MLX cache implementations such as ``ArraysCache`` update recurrent
        state functionally.  Without an evaluation barrier, the live batch
        keeps the head of a graph that references every earlier decode step.
        The byte footprint can stay flat while Metal's live buffer-handle
        count grows until its 499000-resource ceiling is reached (#1827).

        The caller runs this barrier on the first decode step and every eight
        steps thereafter. That keeps graph depth O(1) while avoiding a costly
        host synchronization on every token. Dense KV caches use in-place
        writes and do not need it. Evaluate only non-trimmable/unknown states:
        materializing dense KV layers too would add an unnecessary per-token
        synchronization cost to hybrid models.
        """
        batch_generator = self.batch_generator
        if batch_generator is None:
            # No active lane: clear any failure counter left by a prior
            # recurrent request so a NEW request never inherits a stale streak
            # (codex r7). Failures are scoped to an ACTIVE recurrent lane.
            self._recurrent_output_chain_failures = 0
            self._recurrent_output_chain_batch = None
            return 0
        generation_batch = getattr(batch_generator, "_generation_batch", None)
        if generation_batch is None:
            generation_batch = getattr(batch_generator, "active_batch", None)
        # The failure streak is scoped to the ACTIVE generation batch. If the
        # batch IDENTITY changed (idle -> recurrent, dense -> recurrent, or a
        # direct recurrent->recurrent replacement), the counter belongs to a
        # different geometry and must reset — otherwise a new request could
        # inherit a stale streak and fail on its FIRST collection error (codex
        # r7, r8#1). Everything after this point is the SAME batch, so the
        # counter persists across its own consecutive failures.
        if generation_batch is not self._recurrent_output_chain_batch:
            self._recurrent_output_chain_failures = 0
            self._recurrent_output_chain_batch = generation_batch
        cache = getattr(generation_batch, "prompt_cache", None)
        if not cache:
            # No cache on the (possibly new) batch: nothing to materialize.
            self._recurrent_output_chain_failures = 0
            return 0

        states = []
        padding = []
        for layer in cache:
            is_trimmable = getattr(layer, "is_trimmable", None)
            if callable(is_trimmable):
                try:
                    materialize = not bool(is_trimmable())
                except Exception:
                    # Classification is a safety gate: treating an unknown
                    # cache as dense would silently disable the only barrier
                    # preventing an unbounded lazy-state graph.  An extra eval
                    # is safe; skipping one for a recurrent cache is not.
                    materialize = True
            else:
                # Supported modern dense caches affirmatively implement this
                # method. Missing/non-callable classification is unknown, so
                # retain the same safety-first behavior as a raised classifier.
                materialize = True
            if materialize:
                state = getattr(layer, "state", None)
                if state is not None:
                    states.append(state)
                # mlx-lm ``ArraysCache.advance()`` decrements ``left_padding``
                # / ``lengths`` lazily on every forward, but ``state`` excludes
                # them and only the first GDN layer's copy feeds the mask. The
                # other layers' copies grow a one-scalar-per-step chain that
                # exhausted Metal's 499000-buffer limit on long Qwen4 decodes
                # (ml-explore/mlx-lm#1845).
                # CacheList children (e.g. Falcon-H1's Mamba ArraysCache) are
                # walked too: CacheList.state omits their metadata as well.
                pending = [layer]
                while pending:
                    node = pending.pop()
                    for name in ("left_padding", "lengths"):
                        value = getattr(node, name, None)
                        if isinstance(value, mx.array):
                            padding.append(value)
                    children = getattr(node, "caches", None)
                    if isinstance(children, (list, tuple)):
                        pending.extend(children)
        if not states:
            # No recurrent state to materialize (all-trimmable/dense lane): the
            # output-chain failure counter is scoped to an ACTIVE recurrent
            # lane, so clear any streak left by a prior recurrent request —
            # a dense period must not let stale failures cascade into a new
            # recurrent request (codex r7).
            self._recurrent_output_chain_failures = 0
            self._recurrent_output_chain_batch = None
            return 0
        # Issue #2834/#2836: realizing ``layer.state`` bounds the *cache-state*
        # lazy graph, but the per-step decode OUTPUT chain is a separate graph
        # surface. ``mlx_lm generate._step`` schedules ``self._next_tokens``,
        # ``self._next_logprobs`` and the logits-processor ``token_context``
        # via ``mx.async_eval`` but does not detach them from the prior step —
        # on a recurrent/hybrid lane the forward pass re-invokes those async
        # nodes each step, so the output chain can grow unboundedly and hit
        # Metal's 499000-handle ceiling even though ``layer.state`` stays
        # bounded (the #1834 math caps cache-state alone at ~71 units, ~150x
        # below the ceiling). Dense lanes already returned at ``if not states``
        # above, so this dense no-sync guarantee is untouched.
        #
        # Ordering + single-barrier (codex r1, r2, r3 converge): collection is
        # Attribution (codex r2 + r6#1): a SINGLE combined ``mx.eval`` cannot
        # say which tensors failed, and attributing by re-evaluating ``states``
        # after a combined failure is unsound — the first call may have
        # partially realized state, or a state failure may be transient, so a
        # cache-state failure could be misattributed to the outputs and
        # silently suppressed for up to ``_RECURRENT_OUTPUT_CHAIN_FAILURE_LIMIT``
        # intervals. So the two graphs are realized SEPARATELY:
        #
        #   mA) cache-state realize is UNGUARDED and first — the proven-necessary
        #       #1834 barrier; any cache-state failure propagates immediately
        #       (r2) and is attributable to the cache (r6#1).
        #   mB) the output-chain realize is GUARDED below — attributable to the
        #       NEW #2834 surface alone, with retry/escalation.
        #
        # Firing two back-to-back synchronous ``mx.eval`` on one device stream
        # does not meaningfully double the barrier: it runs every 8 decode
        # steps on hybrid lanes only, and the second call finds the device
        # already drained from the first. Dense lanes never reach here, so no
        # per-token eval is added to a dense batch.
        outputs, collection_error = self._collect_recurrent_outputs(generation_batch)
        # mA: unguarded, immediately-propagating cache barrier
        mx.eval(states + padding if padding else states)
        self._retry_materialize_output_chain(outputs, collection_error=collection_error)
        return len(states)

    def _retry_materialize_output_chain(
        self, outputs, *, collection_error: Exception | None = None
    ) -> int:
        """Realize the per-step decode output chain (guarded retry/escalation).

        The caller has ALREADY realized the cache state (unguarded, mA) and
        hands us the collected ``outputs`` to realize SEPARATELY, so the
        output-chain barrier is attributable to the NEW #2834 surface alone
        (codex r6#1 — no combined eval that could misattribute a cache-state
        failure). This surface is version-sensitive (``mlx_lm`` ``TokenBuffer``
        / ``_next_*`` shapes), so a realize failure retries and escalates after
        ``_RECURRENT_OUTPUT_CHAIN_FAILURE_LIMIT`` consecutive misses rather
        than hard-crashing or silently conceding to an unbounded output graph
        (codex r1, r3).

        ``collection_error`` (codex r4/r6#2) is the first output attribute
        whose ACCESS raised (not merely absent), or ``None``. The
        successfully-collected outputs are still REALIZED here — a valid
        ``_next_logprobs`` / token-context chain is never discarded (r6#2) —
        and then the inaccessible surface counts through the SAME escalation
        counter, else a persistently-raising surface would read as "no
        outputs", clear the counter every step, and the unbounded chain it
        exists to bound would never escalate. The original exception is chained
        into ``_RecurrentOutputChainError`` so the log names the failing
        surface (codex r8#3).

        On success the dereference counter resets so a cleared transient
        recovers. A cleanly-collected empty output list is a no-op that clears
        the counter (the cache-state barrier already fired in the caller).
        """

        def _escalate(failure: Exception | None = None) -> int:
            self._recurrent_output_chain_failures += 1
            if (
                self._recurrent_output_chain_failures
                >= _RECURRENT_OUTPUT_CHAIN_FAILURE_LIMIT
            ):
                logger.error(
                    "[recurrent-output-chain] %d consecutive realize/collect "
                    "failures; a persistent incompatibility is leaving the "
                    "per-step decode output chain unbounded. Failing the lane "
                    "rather than drifting toward Metal handle exhaustion. "
                    "Last failure: %r",
                    self._recurrent_output_chain_failures,
                    failure,
                )
                raise _RecurrentOutputChainError(
                    "recurrent decode output chain could not be realized "
                    f"{self._recurrent_output_chain_failures} consecutive "
                    "times; failing the lane rather than drifting toward "
                    "Metal handle exhaustion"
                ) from failure
            logger.warning(
                "[recurrent-output-chain] realize/collect failed (attempt "
                "%d/%d); the cache-state barrier already realized this step's "
                "state so the graph stays bounded this interval, but a "
                "recurring failure will escalate. Last failure: %r",
                self._recurrent_output_chain_failures,
                _RECURRENT_OUTPUT_CHAIN_FAILURE_LIMIT,
                failure,
            )
            return 0

        if outputs:
            # Realize the successfully-collected output chain (mB, attributable
            # to outputs alone). Cache state was already realized by the caller.
            try:
                mx.eval(outputs)
            except Exception as exc:
                return _escalate(exc)
            if collection_error is None:
                self._recurrent_output_chain_failures = 0
                return len(outputs)
            # Some surface was inaccessible, but what we gathered is now
            # realized — never discard it (r6#2). Escalate for the surface
            # whose access raised (r4), chaining its exception (r8#3).
            return _escalate(collection_error)

        if collection_error is not None:
            # Nothing collectible AND a surface raised on access: escalate
            # (cache state was already realized by the caller, r5).
            return _escalate(collection_error)

        # Cleanly empty: nothing to realize; cache-state barrier already fired.
        self._recurrent_output_chain_failures = 0
        return 0

    def _collect_recurrent_outputs(
        self, generation_batch
    ) -> tuple[list, Exception | None]:
        """Collect the per-step decode output chain tensors, returning
        ``(outputs, collection_error)``.

        Mirrors the cache-state barrier for the OTHER half of the lazy graph
        that #1834 did not cover: the tensors ``mlx_lm generate._step`` hands
        to ``mx.async_eval(self._next_tokens, self._next_logprobs,
        token_context)``. On dense batches every layer is trimmable, so the
        caller returns before ever reaching this — no per-token host sync on a
        dense lane. Collection only (the caller realizes).

        The attribute surface varies across mlx-lm patch levels, so each
        optional surface must be tolerated. Critically (codex r4), GENUINELY
        ABSENT attributes are not failures, but an attribute whose ACCESS
        RAISED is — a persistently-raising surface would otherwise read as
        "no outputs", the barrier would clear its escalation counter each step,
        and the unbounded chain it exists to bound would never escalate.
        ``collection_error`` is the FIRST surface access that raised (or
        ``None``), so the caller can route it into the same retry/escalation
        path as a realize failure AND chain the original exception into
        escalation (codex r8#3 nit — the log names the failing surface).
        ``_safe`` returns ``(value, exception)`` to tell the two apart.
        """
        outputs: list = []
        collection_error: Exception | None = None

        def _safe(attr) -> tuple[object, Exception | None]:
            try:
                return getattr(generation_batch, attr, None), None
            except Exception as exc:
                return None, exc

        def _note_error(exc: Exception | None) -> None:
            nonlocal collection_error
            if exc is not None and collection_error is None:
                collection_error = exc

        next_tokens, exc = _safe("_next_tokens")
        _note_error(exc)
        if next_tokens is not None:
            outputs.append(next_tokens)

        next_logprobs, exc = _safe("_next_logprobs")
        _note_error(exc)
        if isinstance(next_logprobs, (list, tuple)):
            for lp in next_logprobs:
                if lp is not None:
                    outputs.append(lp)
        elif next_logprobs is not None:
            outputs.append(next_logprobs)

        token_context, exc = _safe("_token_context")
        _note_error(exc)
        if isinstance(token_context, (list, tuple)):
            for tc in token_context:
                try:
                    tok = getattr(tc, "tokens", None)
                except Exception as tok_exc:
                    # A TokenBuffer whose ``tokens`` accessor raises is a
                    # collection failure for that surface, not an absent one.
                    _note_error(tok_exc)
                    tok = None
                if tok is not None:
                    outputs.append(tok)

        return outputs, collection_error

    def get_request(self, request_id: str) -> Request | None:
        """Get a request by ID."""
        return self.requests.get(request_id)

    def remove_finished_request(self, request_id: str) -> Request | None:
        """Remove a finished request from tracking.

        D-M01-2X + D-M01-DEAD (0.8.2 dogfood): this method MUST
        NOT discard ``_cancelled_request_ids`` /
        ``_disconnect_abort_ids``. Those are LIFETIME ledgers — the
        ``__init__`` comment block explicitly documents them as
        "every id that has ever advanced the counter stays in it
        for the process lifetime" with memory bounded by cancel
        traffic.

        Why the prior discard was a regression
        --------------------------------------
        On the production ``BatchedEngine`` over ``AsyncEngineCore``
        shape, an aborted request follows this sequence:

          1. ``stream_outputs.finally`` (or the deferred
             ``_await_and_record`` coroutine) calls
             ``scheduler.abort_request(rid)`` → adds to
             ``_cancelled_request_ids``, increments
             ``num_requests_cancelled``, queues into
             ``_pending_abort_ids``. Returns True.
          2. ``EngineCore._cleanup_request`` calls THIS method →
             previously discarded both ledgers. ``_pending_abort_ids``
             still contains the id (it's drained on the executor
             thread by ``_process_pending_aborts``).
          3. The other branch's ``scheduler.abort_request(rid)``
             (the disconnect_guard fires from up to three places,
             the async-fallback coroutine adds a fourth)
             re-enters the public abort. The membership predicate
             ``request_id in self._pending_abort_ids`` still
             evaluates True, so the abort is accepted. The
             ``already_counted`` read on the WIPED
             ``_cancelled_request_ids`` returns False, and the
             counter increments AGAIN — the 2x over-count.
          4. ``record_disconnect_abort`` then runs through the gate
             ``request_id not in self._cancelled_request_ids`` —
             which AGAIN reads from the wiped ledger and silently
             returns. ``via_disconnect_total`` stays flat-zero
             through every real disconnect — D-M01-DEAD.

        The fix: leave the ledgers populated for the process
        lifetime. Membership in ``_cancelled_request_ids`` is now
        a true "this id has already advanced the counter once"
        marker that survives ``_cleanup_request`` AND any number
        of redundant abort calls from the disconnect_guard's
        multi-branch fire pattern. The only paths that clear them
        are ``reset()`` / ``deep_reset()`` — see the codex r8
        BLOCKING #1 comment block in ``reset()`` for why those
        clear AFTER the abort loop.

        Memory: one ~36-byte uuid per cancel, same scale as
        ``finished_req_ids`` (which also persists across
        ``_cleanup_request``). The PR #783 docstring claim that
        "the only way a future ``abort_request(rid)`` can hit
        True is through a fresh ``add_request``" was wrong: the
        ``_pending_abort_ids`` membership branch passes True for
        the entire window between abort enqueue and
        executor-thread drain, opening exactly this race.

        Returns the popped Request (or None if already gone).
        """
        # Pop under the lock so a concurrent ``abort_request`` either
        # observes the id present in ``self.requests`` (admits, hits
        # the lifetime ledger, dedupes — no double count) or absent
        # AND with all admission predicates ruling it out (returns
        # False per F-151). The ledgers stay populated indefinitely.
        with self._cancel_counter_lock:
            popped = self.requests.pop(request_id, None)
            if popped is not None and self.running.get(request_id) is popped:
                self._orphaned_running_candidates[request_id] = popped
        return popped

    def get_running_requests_info(self) -> list[dict[str, Any]]:
        """Per-request details for status endpoint."""
        import time as _time

        now = _time.time()
        result = []

        reading = any(r.num_output_tokens == 0 for r in list(self.running.values()))

        # Waiting requests
        for req in self.waiting:
            result.append(
                {
                    "request_id": req.request_id,
                    "status": "waiting",
                    "phase": "queued",
                    # Why it has not started: "reading" (another prompt goes
                    # first), "shared_prompt" (the same opening is being read
                    # and will be reused), "memory", or null.
                    "wait_reason": (
                        "shared_prompt"
                        if req.prefix_wait_leader
                        else req._wait_reason or ("reading" if reading else None)
                    ),
                    "prompt_progress": 0.0,
                    "elapsed_s": round(now - req.arrival_time, 2),
                    "prompt_tokens": req.num_prompt_tokens,
                    "completion_tokens": 0,
                    "max_tokens": req.max_tokens,
                    "progress": 0.0,
                    "tokens_per_second": None,
                    "ttft_s": None,
                    "cache_hit_type": req.cache_hit_type,
                    "cached_tokens": req.cached_tokens,
                }
            )

        # Running requests
        for req in self.running.values():
            n_out = req.num_output_tokens
            elapsed = now - req.arrival_time

            # Phase detection
            if n_out == 0:
                phase = "paused" if req._read_paused else "prefill"
            else:
                phase = "generation"

            # Tokens per second (generation phase only)
            tok_s = None
            ttft = None
            if req.first_token_time is not None:
                ttft = round(req.first_token_time - req.arrival_time, 3)
                gen_elapsed = now - req.first_token_time
                if gen_elapsed > 0 and n_out > 0:
                    tok_s = round(n_out / gen_elapsed, 1)

            # Progress: completion_tokens / max_tokens
            progress = round(n_out / req.max_tokens, 3) if req.max_tokens > 0 else 0.0

            result.append(
                {
                    "request_id": req.request_id,
                    "status": "running",
                    "phase": phase,
                    "wait_reason": (
                        "reading"
                        if phase == "paused"
                        else "memory"
                        if phase == "prefill"
                        and getattr(self, "_prefill_held_for_memory", False)
                        else None
                    ),
                    "prompt_progress": (
                        1.0
                        if n_out
                        else round(
                            req._prompt_tokens_read
                            / max(1, _prompt_len(req) - req.cached_tokens),
                            3,
                        )
                    ),
                    "elapsed_s": round(elapsed, 2),
                    "prompt_tokens": req.num_prompt_tokens,
                    "completion_tokens": n_out,
                    "max_tokens": req.max_tokens,
                    "progress": min(progress, 1.0),
                    "tokens_per_second": tok_s,
                    "ttft_s": ttft,
                    "cache_hit_type": req.cache_hit_type,
                    "cached_tokens": req.cached_tokens,
                }
            )

        return result

    def get_stats(self) -> dict[str, Any]:
        """Get scheduler statistics."""
        now = time.time()
        active_generation_rates = []
        for request in self.running.values():
            if request.first_token_time is not None and request.num_output_tokens > 0:
                elapsed = now - request.first_token_time
                if elapsed > 0:
                    active_generation_rates.append(request.num_output_tokens / elapsed)
        if active_generation_rates:
            self._last_generation_tps = sum(active_generation_rates)
        stats = {
            "num_waiting": len(self.waiting),
            "num_running": len(self.running),
            "num_requests_processed": self.num_requests_processed,
            "num_repetition_loop_stops": self.num_repetition_loop_stops,
            "num_repetition_loop_breaks": self.num_repetition_loop_breaks,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "configured_scheduling_policy": getattr(
                self.config, "scheduling_policy", "fcfs"
            ),
            "scheduling_policy": (
                "fcfs"
                if getattr(self, "_shortest_tail_runtime_supported", None) is False
                else getattr(self.config, "scheduling_policy", "fcfs")
            ),
            "num_admission_deferrals": getattr(self, "num_admission_deferrals", 0),
            "num_admission_forced_grants": getattr(
                self, "num_admission_forced_grants", 0
            ),
            "batch_generator": {
                "prompt_tps": round(self._last_prompt_tps, 2),
                "generation_tps": round(self._last_generation_tps, 2),
            },
            # M-02: PFlash observability counters. ``bypass_count`` is
            # the number of requests where PFlash compression engaged
            # and the prefix-cache fetch/store was skipped;
            # ``compressed_tokens_dropped`` is the cumulative number of
            # prompt tokens removed by the compressor (logical minus
            # kept). Both default to zero on engines without PFlash so
            # /metrics renders a flat-line 0 instead of an absent
            # series.
            "pflash_bypass_count": self.pflash_bypass_count,
            "pflash_compressed_tokens_dropped": self.pflash_compressed_tokens_dropped,
            # M-01: cancellation observability. ``num_requests_cancelled``
            # is the total count of public-API aborts the scheduler
            # accepted (one increment per unique request_id transitioning
            # into ``_pending_abort_ids``). ``num_requests_cancelled_via_
            # disconnect`` is the subset attributed to client disconnect
            # via ``_force_abort_request``. Both default to zero on
            # engines that never see traffic so /metrics stays at a
            # flat-line series rather than an absent one. See the init
            # comment for the rationale on why ``num_requests_processed``
            # alone is insufficient.
            "num_requests_cancelled": self.num_requests_cancelled,
            "num_requests_cancelled_via_disconnect": (
                self.num_requests_cancelled_via_disconnect
            ),
            "model_performance": self.performance.snapshot().__dict__,
            # D-METAL-CAP / D-METAL-PFX observability — pre-fix, both
            # were silent: the cap was violated with no warning and the
            # prefix cache pinned slabs through one 32k prefill that
            # then cratered decode-tps for the rest of the session.
            "num_metal_cap_violations": self.num_metal_cap_violations,
            "num_prefix_cache_pressure_evictions": (
                self.num_prefix_cache_pressure_evictions
            ),
            "adaptive_prefill_chunk_size": getattr(
                self, "_last_adaptive_prefill_size", self.config.prefill_step_size
            ),
            "adaptive_prefill_protected_chunks": getattr(
                self, "_adaptive_prefill_protected_chunks", 0
            ),
            "adaptive_prefill_reduced_chunks": getattr(
                self, "_adaptive_prefill_reduced_chunks", 0
            ),
            "shared_prefix_waits": getattr(self, "_shared_prefix_waits", 0),
            "decode_stall_chunk_size": getattr(self, "_decode_stall_chunk_size", None),
            "decode_stall_bounded_chunks": getattr(
                self, "_decode_stall_bounded_chunks", 0
            ),
        }
        # R15-P1 (task #296): disk-backed KV checkpoint counters.
        # Folded straight from the module-level ``disk_kv_checkpoint``
        # stats so /metrics can render writes / loads / bytes / evictions
        # without the scheduler having to track them per-instance.
        # Guarded by an import-try so a fresh test harness that doesn't
        # exercise the runtime module still gets a sane scheduler stats
        # dict (gracefully degrades to an empty sub-dict, matching every
        # other optional cache feature here).
        try:
            from .runtime import disk_kv_checkpoint as _dkc

            stats["kv_checkpoint"] = _dkc.get_stats()
        except Exception:  # pragma: no cover — defensive
            pass
        if self.batch_generator is not None:
            mtp_vendored = getattr(self.batch_generator, "_mtp_vendored_stats", None)
            if isinstance(mtp_vendored, dict):
                stats["mtp_vendored"] = dict(mtp_vendored)
        # Include Metal memory stats
        try:
            if mx.metal.is_available():
                stats["metal_active_memory_gb"] = round(mx.get_active_memory() / 1e9, 2)
                stats["metal_peak_memory_gb"] = round(cumulative_peak_bytes() / 1e9, 2)
                stats["metal_cache_memory_gb"] = round(mx.get_cache_memory() / 1e9, 2)
        except Exception:
            pass

        # Include cache stats
        if self.block_aware_cache is not None:
            stats["paged_cache"] = self.block_aware_cache.get_stats()
        elif self.memory_aware_cache is not None:
            stats["memory_aware_cache"] = self.memory_aware_cache.get_stats()
        elif self.prefix_cache is not None:
            stats["prefix_cache"] = self.prefix_cache.get_stats()
        return stats

    def get_cache_stats(self) -> dict[str, Any] | None:
        """Get cache statistics."""
        stats = None
        if self.block_aware_cache is not None:
            stats = self.block_aware_cache.get_stats()
        elif self.memory_aware_cache is not None:
            stats = self.memory_aware_cache.get_stats()
        elif self.prefix_cache is not None:
            stats = self.prefix_cache.get_stats()
        if stats is not None:
            stats["last_release"] = getattr(self, "_last_prefix_cache_release", None)
        return stats

    def _prefix_cache_usage(self) -> tuple[int, int]:
        """Entries and resident KV bytes, excluding model and allocator memory."""
        from .memory_cache import _state_memory, estimate_kv_cache_memory

        if self.memory_aware_cache is not None:
            with self.memory_aware_cache._lock:
                return (
                    len(self.memory_aware_cache._entries),
                    self.memory_aware_cache._current_memory,
                )
        if self.prefix_cache is not None:
            cache = self.prefix_cache
            keys = set(cache._lru) | cache._pinned
            size = 0
            for _, tokens in keys:
                entry = cache._get_cache_entry(list(tokens))
                if entry is not None:
                    size += estimate_kv_cache_memory(entry.prompt_cache)
            return len(keys), size
        if self.block_aware_cache is not None:
            paged = self.block_aware_cache.paged_cache
            # Pinned/free-queue slabs can retain KV after their last table
            # reference is released, so include the whole physical pool.
            with paged._lock:
                return len(self.block_aware_cache._request_tables), sum(
                    _state_memory(block.cache_data) for block in paged.blocks
                )
        return 0, 0

    def retain_prefix_cache(self, keep_recent: int) -> dict[str, int]:
        """Release LRU reusable entries on the model worker, keeping N newest.

        Pinned trie entries and active paged tables may keep the count above N.
        Memory/trie fetches own independent cache copies; paged blocks retain
        their existing refcount and pin protection in the shared LRU evictor.
        Byte counts describe logical resident KV, not process/Metal memory.
        """
        if (
            isinstance(keep_recent, bool)
            or not isinstance(keep_recent, int)
            or keep_recent < 0
        ):
            raise ValueError("keep_recent must be a nonnegative integer")
        before_entries, before_bytes = self._prefix_cache_usage()
        if self.memory_aware_cache is not None and before_entries <= keep_recent:
            self._evict_one_prefix_cache_entry(keep_recent=keep_recent)
        for _ in range(max(0, before_entries - keep_recent)):
            if not self._evict_one_prefix_cache_entry(keep_recent=keep_recent):
                break
        entries, size = self._prefix_cache_usage()
        result = {
            "entries_freed": before_entries - entries,
            "bytes_freed": max(0, before_bytes - size),
            "entries_kept": entries,
            "bytes_kept": size,
        }
        self._last_prefix_cache_release = result
        mx.clear_cache()
        return dict(result)

    def clear_prefix_cache(self, *, reset_stats: bool = True) -> bool:
        """Clear scheduler-owned reusable KV state without touching requests."""
        if self.has_requests():
            raise RuntimeError("cannot clear prefix cache while requests are active")
        cleared = False
        if self.block_aware_cache is not None:
            self.block_aware_cache.clear(reset_stats=reset_stats)
            cleared = True
        elif self.memory_aware_cache is not None:
            self.memory_aware_cache.clear(reset_stats=reset_stats)
            cleared = True
        elif self.prefix_cache is not None:
            self.prefix_cache.clear(reset_stats=reset_stats)
            cleared = True
        return cleared

    def reset(self) -> None:
        """Reset the scheduler and its resident cache state for reuse.

        M-01 codex r8 BLOCKING #1: the cancellation dedupe ledgers
        (``_cancelled_request_ids`` / ``_disconnect_abort_ids``)
        MUST be cleared AFTER the abort loop, not before. Clearing
        before means a concurrent ``record_disconnect_abort`` for a
        still-live in-flight request could either no-op (id removed
        from ledger ahead of its lifetime ending) or, worse, re-add
        the id after ``_do_abort_request`` runs (because that path
        also does a discard, and the ``add`` came from
        ``abort_request`` racing against the loop). Clearing AFTER
        the abort loop AND under the lock means any concurrent
        ``record_disconnect_abort`` either ran fully BEFORE reset
        started (correct) or sees the cleared state and no-ops
        (correct: the request is gone, attribution is meaningless).
        """
        # Drain both cross-thread cleanup edges under their shared lock.
        # Snapshot the union before teardown: a disconnect orphan has already
        # left ``requests`` and would otherwise survive a reset that iterated
        # only the canonical map.
        with self._cancel_counter_lock:
            self._pending_abort_ids.clear()
            self._orphaned_running_candidates.clear()
            teardown_ids = list(dict.fromkeys((*self.requests, *self.running)))

        # Abort all requests directly (reset is synchronous)
        for request_id in teardown_ids:
            self._do_abort_request(request_id)

        self.waiting.clear()
        self.running.clear()
        with self._cancel_counter_lock:
            self.requests.clear()
        self.finished_req_ids.clear()
        self.request_id_to_uid.clear()
        self.uid_to_request_id.clear()
        self._detokenizer_pool.clear()
        self._close_batch_generator()
        self._current_sampler_params = None

        # M-01: drop the cancellation lifetime ledgers AFTER the
        # tear-down loop completes. The counters themselves
        # (``num_requests_cancelled`` /
        # ``num_requests_cancelled_via_disconnect``) are NOT zeroed —
        # they're lifetime-cumulative Prometheus counters and
        # resetting them would make /metrics report a non-monotonic
        # step change to scrapers. The sticky-counter accumulator in
        # routes/metrics.py would then fold the apparent reset into
        # a baseline, which is the right behaviour for the cache
        # series but here we'd rather never trip it. Wiping the
        # dedupe ledgers AFTER the abort loop is safe because the
        # request_ids they tracked have all been torn down by then,
        # and is correct against the codex r8 BLOCKING #1 race
        # (clearing before reset's _do_abort_request loop ran would
        # have re-opened the dedupe window during the tear-down).
        with self._cancel_counter_lock:
            self._cancelled_request_ids.clear()
            self._disconnect_abort_ids.clear()

        # Clear caches
        if self.block_aware_cache is not None:
            self.block_aware_cache.clear()
        if self.memory_aware_cache is not None:
            self.memory_aware_cache.clear(clear_disk=False)
        if self.prefix_cache is not None:
            self.prefix_cache.clear()

    def deep_reset(self) -> None:
        """Release scheduler and model cache resources during teardown."""
        if self.memory_aware_cache is not None:
            self.memory_aware_cache.close_disk_tier()

        self.reset()

        # Clear any model-level cache state
        # MLX models may have internal cache references
        if hasattr(self.model, "cache"):
            self.model.cache = None

        # Some MLX models store cache in layers
        if hasattr(self.model, "layers"):
            for layer in self.model.layers:
                if hasattr(layer, "cache"):
                    layer.cache = None
                if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "cache"):
                    layer.self_attn.cache = None

        # Force garbage collection of any lingering cache objects
        import gc

        gc.collect()

        logger.info("Deep reset completed")

    # -----------------------------------------------------------------
    # Cache persistence
    # -----------------------------------------------------------------

    def save_cache_to_disk(self, cache_dir: str, should_abort=None) -> bool:
        """Save prefix cache to disk for persistence across restarts.

        ``should_abort`` is an optional ``Callable[[float], bool]``
        (the ``float`` is the next entry's predicted write duration)
        that signals the lifespan SIGTERM-grace deadline to the per-
        entry loop inside ``MemoryAwarePrefixCache.save_to_disk``.
        Zero-arg callables are accepted via auto-detection for
        backwards compatibility. See that method's docstring for the
        partial-commit guarantee.
        """
        if self.memory_aware_cache is not None:
            return self.memory_aware_cache.save_to_disk(
                cache_dir, should_abort=should_abort
            )
        logger.info("[cache_persist] no memory-aware cache to save")
        return False

    def load_cache_from_disk(
        self, cache_dir: str, replace: bool = False, protected_import: bool = True
    ) -> int:
        """Load prefix cache from disk. Returns number of entries loaded.

        ``replace=True`` (export/import "replace" strategy, #476) clears
        the in-memory cache atomically inside the load, after the on-disk
        index is validated — see ``MemoryAwarePrefixCache.load_from_disk``.

        ``protected_import`` (#1111 codex r3): True for the explicit HTTP import
        (pin loaded entries), False for the startup auto-load (loaded entries
        obey the hybrid retention bound) — see ``load_from_disk``.
        """
        if self.memory_aware_cache is not None:
            return self.memory_aware_cache.load_from_disk(
                cache_dir, replace=replace, protected_import=protected_import
            )
        logger.info("[cache_persist] no memory-aware cache to load into")
        return 0
