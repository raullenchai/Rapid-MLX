# SPDX-License-Identifier: Apache-2.0
"""Model alias registry — single source of truth for known models.

Each entry in ``aliases.json`` is a per-alias profile: HF path + parser +
capability gates. Code that just needs ``alias → hf_path`` calls
``resolve_model``; code that needs the full profile (parser, hybrid
flag, spec-decode gate, …) calls ``resolve_profile``.

Optional ``revision`` is a full lowercase 40-hex checkpoint SHA (null means
absent). Aliases sharing a case-insensitive repo must agree on it. Parser and
catalog are bundled together; user alias files persist only string targets.

Execution metadata for uncurated repositories lives in ``repo_profiles.json``.
Its keys record former alias names for provenance; only HF-path reverse lookup
uses those rows. The one-release deprecation map translates old names to repo
IDs or canonical aliases without adding them to any catalog or discovery API.

The legacy short form (``"alias": "hf_path"``) is still accepted for
backward compatibility with any external tool that hand-edits the file —
that entry just gets default capability flags.
"""

import difflib
import json
import logging
import os
from collections.abc import Sequence
from typing import cast

from .engine_startup_errors import startup_failure_boundary
from .model_profile import (
    VALID_REASONING_EFFORTS,
    VIDEO_GENERATION_MODES,
    Modality,
    ModelProfile,
    VideoGenerationMode,
)

# ``Modality`` and the unified ``ModelProfile`` dataclass live in the
# import-light ``model_profile`` module — the single source of truth for
# per-model profile shape. Re-exported here so existing
# ``from rapid_mlx.model_aliases import Modality`` / ``AliasProfile`` call
# sites keep resolving. See ``model_profile`` for why the class lives
# there (import-light + avoids the model_auto_config↔model_aliases cycle).
# Implemented lanes — what ``load_model`` can actually dispatch to today.
# ``image-gen`` routes to the mflux image lane (runtime/image_lane.py).
# ``vision`` stays RESERVED in the type alias so routing code can pattern-match
# on it once its dispatch path lands, but loading a ``vision`` alias MUST fail
# loud right now — otherwise an aliases.json typo would pass schema validation
# and crash at request time with an unrouted lane (pr_validate codex r13 NIT).
_VALID_MODALITIES: frozenset[str] = frozenset(
    {"text", "text-diffusion", "video-gen", "image-gen", "embedding"}
)
_RESERVED_MODALITIES: frozenset[str] = frozenset({"vision"})

# Canonical enum for ``suffix_decoding_tier``. Kept here so the contract
# test (tests/test_aliases_contract.py) and any future loader / CLI
# renderer share one source of truth — drift between the two has shipped
# silently before (an alias with tier=``good`` would have been a no-op if
# the loader's allow-list and the CLI's display map disagreed).
#
# - ``unknown``: not benched yet (default)
# - ``neutral``: benched, mixed results, no recommendation either way
# - ``good``:    benched, clearly profitable, hint user to enable
# - ``avoid``:   benched, regression on at least one canonical workload
VALID_SUFFIX_TIERS: frozenset[str] = frozenset({"unknown", "neutral", "good", "avoid"})

# Canonical enum for ``pflash_tier``. PFlash long-prompt compression
# (#287) is a per-model decision: the bench evidence showed 3.87x-8.5x
# TTFT speedups with 100% needle recall on the Qwen3.5 / Qwen3.6 family
# at keep_ratio=0.20, but we have no evidence for other families. To
# record that evidence, an alias is tagged ``"verified"``; everything else
# stays ``"unknown"``. Since #4092 PFlash is off by default for EVERY
# alias (it is lossy), so the tier no longer enables compression on its
# own: it marks aliases where an explicit ``--pflash auto|always`` opt-in
# is bench-backed, and gates the ``pflash_keep_ratio`` pin below.
#
# - ``unknown``:  not benched / no decision (default)
# - ``verified``: bench-validated speedup + recall on this alias; PFlash
#                 still defaults to off, opt in with ``--pflash auto|always``
#
# The recall validation is AT the keep_ratio the alias will actually run:
# by default 0.20, or the per-alias ``pflash_keep_ratio`` override when set.
# Some arches (e.g. Ternary-Bonsai-27B) collapse mid-prompt recall at 0.20
# (1/5 needle) but pass 5/5 at 0.50 — such an alias is verified *with* a
# ``pflash_keep_ratio`` pin, never bare at the lossy default.
VALID_PFLASH_TIERS: frozenset[str] = frozenset({"unknown", "verified"})

# Canonical enum for ``turboquant_tier``. ``"k8v4_verified"`` flips the
# no-flag default to ``--kv-cache-turboquant k8v4`` on that alias only;
# explicit CLI still wins. Mirrors ``pflash_tier`` in shape.
VALID_TURBOQUANT_TIERS: frozenset[str] = frozenset({"unknown", "k8v4_verified"})

# Drafter architectures whose runtime identity can be asserted at startup.
# This is intentionally narrower than mlx-vlm's generic ``draft_kind``
# (DFlash and DFlash2 both dispatch through kind="dflash").
VALID_DFLASH_ALGORITHMS: frozenset[str] = frozenset({"dflash", "dflash2"})

# Bundled chat-template contracts that may be selected by a model profile.
# The value is declarative model data, not a request-time heuristic: aliases
# opt into one exact template and the tokenizer loader resolves it once.
VALID_CHAT_TEMPLATE_IDS: frozenset[str] = frozenset(
    {"gemma3_pythonic", "gemma4_compact", "gemma4_full"}
)


# Canonical names for block-diffusion speculative-decoding drafter kinds.
# Kept as module constants so eligibility checks, CLI flag handlers, and
# alias validation all reference the same strings.
DFLASH_KIND: str = "dflash"
DDTREE_KIND: str = "ddtree"

_aliases: dict[str, "AliasProfile"] | None = None
# Reverse index: lowercased hf_path → first alias that references it. Built once
# alongside ``_aliases`` so reverse lookups in ``resolve_profile`` are
# O(1) instead of scanning all 50+ profiles on every cache-miss.
# When aliases share an hf_path, the first one in aliases.json wins, including
# when later aliases declare different capability profiles. This preserves the
# established insertion-order contract for a raw repo id.
_hf_to_alias: dict[str, str] | None = None


class RetiredModelAliasError(ValueError):
    """Raised when a known-broken short alias must fail before model loading."""


_RETIRED_MODEL_ALIASES: dict[str, str] = {
    "ministral-3b-4bit": (
        "The 'ministral-3b-4bit' alias was retired because its default "
        "multimodal route can hang on the first text completion. For explicit "
        "text-only testing, use 'mlx-community/Ministral-3-3B-Instruct-2512-4bit' "
        "with --no-mllm."
    ),
    "qwopus-27b-8bit": (
        "The 'qwopus-27b-8bit' alias was retired because its upstream "
        "repository is no longer accessible. Use "
        "'Jackrong/MLX-Qwopus3.5-27B-v3-4bit' for the "
        "same Qwopus3.5 27B v3 model from the same publisher."
    ),
}


# One-release compatibility names; never a source of public discovery.
_DEPRECATED_MODEL_ALIASES: dict[str, str] = {
    "glm4.7-9b-4bit": "glm4.7-flash-4bit",
    "k2-horizon-7b-4bit": "abenzerps/K2-Horizon-7B-MLX-4bit",
    "north-mini-code-bf16": "mlx-community/North-Mini-Code-1.0-bf16",
    "tmax-9b-6bit": "mlx-community/Tmax-9B-MLX-6bit",
    "tmax-9b-8bit": "mlx-community/Tmax-9B-MLX-8bit",
    "tmax-9b-bf16": "mlx-community/Tmax-9B-MLX-bf16",
    "tmax-27b": "mlx-community/Tmax-27B-MLX-4bit",
    "tmax-27b-6bit": "mlx-community/Tmax-27B-MLX-6bit",
    "tmax-27b-8bit": "mlx-community/Tmax-27B-MLX-8bit",
    "llama-3.1-8b-8bit": "mlx-community/Meta-Llama-3.1-8B-Instruct-8bit",
    "hermes3-8b-4bit": "mlx-community/Hermes-3-Llama-3.1-8B-4bit",
    "glm4.5-air-4bit": "mlx-community/GLM-4.5-Air-4bit",
    "minimax-m2.5-4bit": "lmstudio-community/MiniMax-M2.5-MLX-4bit",
    "qwopus-9b-4bit": "Jackrong/MLX-Qwopus3.5-9B-v3-4bit",
    "qwopus-27b-4bit": "Jackrong/MLX-Qwopus3.5-27B-v3-4bit",
    "muse-glimmer-30b-bf16": "mlx-community/Muse-Glimmer-30B-bf16",
    "nemotron-30b-4bit": "lmstudio-community/NVIDIA-Nemotron-3-Nano-30B-A3B-MLX-4bit",
    "nemotron-labs-diffusion-3b-4bit": "mlx-community/Nemotron-Labs-Diffusion-3B-4bit",
    "vibethinker-1.5b-4bit": "mlx-community/VibeThinker-1.5B-mlx-4bit",
    "vibethinker-3b-8bit": "mlx-community/VibeThinker-3B-8bit",
    "granite-4.2-30b-8bit": "ibm-granite/granite-4.2-30b-q8-mlx",
    "granite-4.2-8b-8bit": "ibm-granite/granite-4.2-8b-q8-mlx",
    "granite-4.2-3b-8bit": "ibm-granite/granite-4.2-3b-q8-mlx",
    "nanbeige4.1-3b-4bit": "mlx-community/Nanbeige4.1-3B-4bit",
    "phi-3.5-mini-4bit": "mlx-community/Phi-3.5-mini-instruct-4bit",
    "cogvideox-fun-5b-q8": "dgrauet/CogVideoX-Fun-V1.5-5b-InP-mlx-q8",
    "cogvideox-fun-5b-bf16": "dgrauet/CogVideoX-Fun-V1.5-5b-InP-mlx",
    "wan2.2-ti2v-5b-bf16": "rickylin20260522/Wan2.2-TI2V-5B-mlx",
    "flux2-klein-4b-bf16": "mflux-community/flux2-klein-4b-mflux-bf16",
    "ui-tars-1.5-7b-4bit": "mlx-community/UI-TARS-1.5-7B-4bit",
    "ui-tars-1.5-7b-6bit": "mlx-community/UI-TARS-1.5-7B-6bit",
    "ui-tars-1.5-7b-8bit": "mlx-community/UI-TARS-1.5-7B-8bit",
    "ui-tars-7b-dpo-4bit": "mlx-community/UI-TARS-7B-DPO-4bit",
    "ui-tars-7b-dpo-6bit": "mlx-community/UI-TARS-7B-DPO-6bit",
    "ui-tars-7b-dpo-8bit": "mlx-community/UI-TARS-7B-DPO-8bit",
    "ui-tars-7b-sft-4bit": "mlx-community/UI-TARS-7B-SFT-4bit",
    "ui-tars-7b-sft-8bit": "mlx-community/UI-TARS-7B-SFT-8bit",
    "ui-tars-72b-dpo-4bit": "mlx-community/UI-TARS-72B-DPO-4bit",
    "holo3.1-35b-a3b": "pipenetwork/Holo-3.1-35B-A3B-MLX-4bit",
    "holo3.1-35b-a3b-8bit": "pipenetwork/Holo-3.1-35B-A3B-MLX-8bit",
    "glm-5.2-reap50": "pipenetwork/GLM-5.2-REAP50-MLX-4bit",
    "lfm2-24b-a2b-4bit": "lmstudio-community/LFM2-24B-A2B-MLX-4bit",
    "minicpm5-1b-optiq-4bit": "mlx-community/MiniCPM5-1B-OptiQ-4bit",
    "ornith-1.5-9b-bf16": "ornith-ai/Ornith-1.5-9B-MLX",
    "ornith-1.5-35b-a3b-bf16": "ornith-ai/Ornith-1.5-35B-A3B-MLX",
}
_repo_profiles: dict[str, "AliasProfile"] | None = None


# ``AliasProfile`` is a DEPRECATED alias of the unified ``ModelProfile``
# (defined in the import-light ``model_profile`` module). Retained so the
# ~20 call sites that import ``AliasProfile`` by name keep resolving; a
# follow-up rename PR migrates them to ``ModelProfile`` and drops this
# shim. It is the SAME class object, not a subclass — construction and
# ``isinstance`` behave identically to ``ModelProfile``.
AliasProfile = ModelProfile


def _coerce(alias: str, value: object) -> AliasProfile:
    """Build an ``AliasProfile`` from a raw JSON value.

    Accepts both the rich dict form and the legacy bare-string form so a
    file edited by hand or carried over from an old release still loads.

    Validates that ``hf_path`` is a non-empty string regardless of the
    schema flavor — an empty path slips silently through every
    downstream check (``resolve_model`` returns ``""``, downloads fail
    with confusing 404s) and the loader is the only honest place to
    catch it.
    """
    if isinstance(value, str):
        if not value:
            raise ValueError(f"alias {alias!r}: hf_path string is empty")
        return AliasProfile(hf_path=value)
    if not isinstance(value, dict) or "hf_path" not in value:
        raise ValueError(
            f"alias {alias!r}: value must be a string or an object with "
            f"'hf_path', got {type(value).__name__}"
        )
    # Closed-key schema: any unknown key is rejected at load time so a
    # contributor can't sneak a covert routing flip into aliases.json
    # (round-4 env-config attack #5). Adding a NEW field requires
    # editing this set AND the dataclass — surfacing the change in
    # review.
    _ALLOWED_PROFILE_KEYS = frozenset(
        {
            "hf_path",
            "image_quantize",
            "max_reference_images",
            "revision",  # Immutable artifact identity, never a routing switch.
            "model_type",
            # Directory inside ``hf_path`` holding this alias's checkpoint.
            # For publishers who ship every quantization as a sibling
            # folder of ONE repo (LiquidAI/LFM2.5-2.6B-MLX → ``4bit/``,
            # ``8bit/``, ``bf16/``, …) rather than one repo per quant.
            # See ModelProfile.subfolder for why this is not folded into
            # ``hf_path``.
            "subfolder",
            "modality",
            "video_modes",
            # State-pin (parallel to ``is_hybrid`` / ``is_moe``): serve
            # this checkpoint through the text mlx-lm lane even though its
            # config declares a vision tower. server.load_model translates
            # it into the pre-existing, registered ``force_text`` kwarg
            # (``--mllm`` / ``--no-mllm`` pair in
            # tests/test_no_mllm_flag.py::AUTO_ROUTING_FLAG_PAIRS), so the
            # routing decision still flows through the audited kwarg
            # surface. Used by Ternary-Bonsai-27B (mlx-vlm can't drive its
            # bundled vision tower; mlx-lm's qwen3_5 serves the text
            # backbone coherently).
            "is_text_only",
            # Product capability independent from the selected runtime lane.
            # VLM checkpoints may still use modality="text" for generation.
            "supports_image_input",
            "tool_call_parser",
            "reasoning_parser",
            "default_reasoning_effort",
            "chat_template_id",
            "is_hybrid",
            # r6-A R6-C1: pin the JSON-declared is_hybrid value so the
            # runtime ArraysCache probe in
            # ``enrich_model_config`` cannot one-way-flip it to True.
            # See AliasProfile.is_hybrid_explicit for the full
            # rationale.
            "is_hybrid_explicit",
            "is_moe",
            "total_params_b",
            "active_params_b",
            "supports_spec_decode",
            "supports_native_mtp",
            "native_mtp_draft_model",
            "mtp_draft_model",
            "mtp_speculative_tokens",
            "mtp_continuous_batching_tier",
            "mtp_default_enabled",
            "default_max_tokens",
            "recommended_prefill_step_size",
            "suffix_decoding_tier",
            "suffix_bench_speedup",
            "supports_dflash",
            "dflash_draft_model",
            "dflash_target_revision",
            "dflash_draft_revision",
            "dflash_algorithm",
            "dflash_backend",
            "tensorfold_mtp",
            "tensorfold_kernel",
            "tensorfold_target_revision",
            "tensorfold_runtime_revision",
            "supports_ddtree",
            "ddtree_draft_revision",
            "ddtree_draft_model",
            "ddtree_speculative_tokens",
            "ddtree_tree_budget",
            "min_memory_gb",
            "ssd_offload_min_memory_gb",
            "ssd_offload_resident_memory_gb",
            "resident_memory_gb",
            "enforce_min_memory",
            "vision_min_memory_gb",
            "experimental",
            "recommended_sampling",
            "pflash_tier",
            "pflash_keep_ratio",
            "turboquant_tier",
            "agentic_coverage",
        }
    )
    unknown_keys = set(value.keys()) - _ALLOWED_PROFILE_KEYS
    if unknown_keys:
        raise ValueError(
            f"alias {alias!r}: unknown key(s) {sorted(unknown_keys)}; allowed: "
            f"{sorted(_ALLOWED_PROFILE_KEYS)}. If you intend to add a new "
            "field, update both AliasProfile and _ALLOWED_PROFILE_KEYS — and "
            "if the field is a routing decision (force_*/no_*), it must be "
            "registered in tests/test_no_mllm_flag.py::AUTO_ROUTING_FLAG_PAIRS."
        )
    hf_path = value["hf_path"]
    if not isinstance(hf_path, str) or not hf_path:
        raise ValueError(
            f"alias {alias!r}: 'hf_path' must be a non-empty string, "
            f"got {type(hf_path).__name__}={hf_path!r}"
        )

    model_type = value.get("model_type")
    if "model_type" in value and (
        not isinstance(model_type, str)
        or not model_type
        or model_type != model_type.strip()
    ):
        raise ValueError(
            f"alias {alias!r}: 'model_type' must be a non-empty string "
            "without leading or trailing whitespace when present"
        )

    # ``subfolder`` becomes a path segment joined onto a snapshot
    # directory, so it is validated as a *relative, downward* path here —
    # the one place that sees the raw JSON. An absolute path or a ``..``
    # segment would let an aliases.json edit point the loader at an
    # arbitrary directory outside the HF cache; a backslash would do the
    # same on a case-insensitive filesystem that normalises it. Rejecting
    # at load time keeps every downstream consumer free to treat the value
    # as a trusted relative path.
    subfolder = value.get("subfolder")
    if subfolder is not None:
        if not isinstance(subfolder, str) or not subfolder:
            raise ValueError(
                f"alias {alias!r}: 'subfolder' must be a non-empty string when "
                f"present, got {type(subfolder).__name__}={subfolder!r}"
            )
        # ``os.path.join`` DISCARDS everything to its left when the right
        # operand is absolute, so an absolute ``subfolder`` silently
        # relocates the load outside the HF cache instead of erroring.
        # ``os.path.isabs`` alone is not enough: it is platform-dependent
        # and returns False for ``C:/x`` on POSIX, so a drive-qualified
        # path would pass validation on the machine that reviews the JSON
        # and escape on the machine that loads it. Reject both spellings
        # everywhere.
        # The value is BOTH a path segment and the literal prefix of an HF
        # ``allow_patterns`` glob. Validating it only as a path would let
        # ``4bit*``, ``[48]bit`` or ``**`` through — each still a legal
        # relative path, each widening the download past the one directory
        # the alias declares, which is the entire guarantee this field
        # exists to make. Reject the metacharacters instead of escaping
        # them: no real publisher names a folder ``model[0]``, and a
        # rejected alias is a loud edit-time error.
        glob_meta = set("*?[]!")
        drive_qualified = len(subfolder) >= 2 and subfolder[1] == ":"
        if (
            subfolder.startswith("/")
            or os.path.isabs(subfolder)
            or drive_qualified
            or "\\" in subfolder
            or ".." in subfolder.split("/")
            or subfolder.endswith("/")
            or glob_meta & set(subfolder)
        ):
            raise ValueError(
                f"alias {alias!r}: 'subfolder' must be a relative path inside "
                f"the repo with no '..' segment and no trailing slash, got "
                f"{subfolder!r}"
            )
    raw_speedup = value.get("suffix_bench_speedup")
    speedup: tuple[tuple[str, float], ...] | None
    if raw_speedup is None:
        speedup = None
    elif isinstance(raw_speedup, dict):
        try:
            speedup = tuple(sorted((k, float(v)) for k, v in raw_speedup.items()))
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"alias {alias!r}: suffix_bench_speedup values must be numbers"
            ) from e
    else:
        raise ValueError(
            f"alias {alias!r}: suffix_bench_speedup must be an object, "
            f"got {type(raw_speedup).__name__}"
        )
    tier = value.get("suffix_decoding_tier", "unknown")
    if not isinstance(tier, str):
        raise ValueError(f"alias {alias!r}: suffix_decoding_tier must be a string")

    # PFlash tier — validated against the closed enum here so a typo
    # in aliases.json fails loud at load time. ``_coerce`` is the only
    # place that sees the raw JSON; downstream readers trust the
    # dataclass.
    pflash_tier = value.get("pflash_tier", "unknown")
    if not isinstance(pflash_tier, str):
        raise ValueError(f"alias {alias!r}: pflash_tier must be a string")
    if pflash_tier not in VALID_PFLASH_TIERS:
        raise ValueError(
            f"alias {alias!r}: pflash_tier={pflash_tier!r} not in "
            f"{sorted(VALID_PFLASH_TIERS)}"
        )

    # Optional per-alias PFlash keep_ratio override. Absent → ``None`` →
    # engine default 0.20. When present it must be a real fraction in (0, 1]
    # AND the alias must be pflash_tier=verified — the field's ONLY purpose is
    # to pin the ratio a verified alias was recall-validated at (the resolver
    # applies it whenever PFlash runs, incl. an explicit ``--pflash always``,
    # so allowing it on an unknown-tier alias would silently shift explicitly
    # enabled PFlash behaviour). Both validated here so a typo / misuse fails
    # loud at load time next to ``pflash_tier``.
    pflash_keep_ratio = value.get("pflash_keep_ratio")
    if pflash_keep_ratio is not None:
        if isinstance(pflash_keep_ratio, bool) or not isinstance(
            pflash_keep_ratio, (int, float)
        ):
            raise ValueError(f"alias {alias!r}: pflash_keep_ratio must be a number")
        pflash_keep_ratio = float(pflash_keep_ratio)
        if not (0.0 < pflash_keep_ratio <= 1.0):
            raise ValueError(
                f"alias {alias!r}: pflash_keep_ratio={pflash_keep_ratio!r} "
                "must be > 0.0 and <= 1.0"
            )
        if pflash_tier != "verified":
            raise ValueError(
                f"alias {alias!r}: pflash_keep_ratio is only valid with "
                f"pflash_tier='verified' (got {pflash_tier!r}). The override "
                "pins the ratio a VERIFIED alias was recall-validated at; it "
                "has no meaning on an unbenched alias."
            )

    turboquant_tier = value.get("turboquant_tier", "unknown")
    if not isinstance(turboquant_tier, str):
        raise ValueError(f"alias {alias!r}: turboquant_tier must be a string")
    if turboquant_tier not in VALID_TURBOQUANT_TIERS:
        raise ValueError(
            f"alias {alias!r}: turboquant_tier={turboquant_tier!r} not in "
            f"{sorted(VALID_TURBOQUANT_TIERS)}"
        )

    # Strict bool coercion — bare ``bool(...)`` treats the string
    # ``"false"`` as True and silently flips a careful maintainer's
    # intent. Validate the JSON type explicitly so a typo in
    # aliases.json fails loud at load time.
    def _strict_bool(key: str, default: bool) -> bool:
        raw = value.get(key, default)
        if not isinstance(raw, bool):
            raise ValueError(
                f"alias {alias!r}: {key} must be a JSON boolean, "
                f"got {type(raw).__name__}={raw!r}"
            )
        return raw

    supports_dflash = _strict_bool("supports_dflash", False)
    dflash_draft_model = value.get("dflash_draft_model")
    if supports_dflash and not dflash_draft_model:
        # Fail loud here, not at server-start — a half-populated DFlash
        # alias would silently fall back to AR and look like a perf bug.
        raise ValueError(
            f"alias {alias!r}: supports_dflash=true requires "
            f"dflash_draft_model to be set"
        )
    if dflash_draft_model is not None and not isinstance(dflash_draft_model, str):
        raise ValueError(
            f"alias {alias!r}: dflash_draft_model must be a string, "
            f"got {type(dflash_draft_model).__name__}"
        )
    dflash_algorithm = value.get("dflash_algorithm")
    dflash_backend = value.get("dflash_backend")
    if dflash_backend not in (None, "tensorfold"):
        raise ValueError(
            f"alias {alias!r}: dflash_backend must be 'tensorfold' when set"
        )
    if dflash_backend and not dflash_draft_model:
        raise ValueError(
            f"alias {alias!r}: dflash_backend requires a pinned DFlash pair"
        )
    if dflash_draft_model and not dflash_algorithm:
        raise ValueError(
            f"alias {alias!r}: dflash_draft_model requires dflash_algorithm to be set"
        )
    if dflash_algorithm and not dflash_draft_model:
        raise ValueError(
            f"alias {alias!r}: dflash_algorithm requires dflash_draft_model to be set"
        )
    if dflash_algorithm is not None and dflash_algorithm not in VALID_DFLASH_ALGORITHMS:
        raise ValueError(
            f"alias {alias!r}: dflash_algorithm={dflash_algorithm!r} not in "
            f"{sorted(VALID_DFLASH_ALGORITHMS)}"
        )
    dflash_target_revision = value.get("dflash_target_revision")
    dflash_draft_revision = value.get("dflash_draft_revision")
    ddtree_draft_revision = value.get("ddtree_draft_revision")
    revisions = (dflash_target_revision, dflash_draft_revision)
    if dflash_draft_model and any(revision is None for revision in revisions):
        raise ValueError(
            f"alias {alias!r}: dflash_draft_model requires immutable "
            "dflash_target_revision and dflash_draft_revision pins"
        )
    if not dflash_draft_model and any(revision is not None for revision in revisions):
        raise ValueError(
            f"alias {alias!r}: DFlash revision pins require dflash_draft_model"
        )
    tensorfold_mtp = _strict_bool("tensorfold_mtp", False)
    tensorfold_target_revision = value.get("tensorfold_target_revision")
    tensorfold_runtime_revision = value.get("tensorfold_runtime_revision")
    tensorfold_revisions = {
        "tensorfold_target_revision": tensorfold_target_revision,
        "tensorfold_runtime_revision": tensorfold_runtime_revision,
    }
    tensorfold_kernel = _strict_bool("tensorfold_kernel", False)
    if tensorfold_mtp and tensorfold_kernel:
        raise ValueError(
            f"alias {alias!r}: tensorfold_mtp and tensorfold_kernel are mutually exclusive"
        )
    tensorfold_target_only = tensorfold_mtp or tensorfold_kernel
    if tensorfold_target_only and any(v is None for v in tensorfold_revisions.values()):
        flag = "tensorfold_kernel" if tensorfold_kernel else "tensorfold_mtp"
        raise ValueError(
            f"alias {alias!r}: {flag}=true requires immutable target and runtime revisions"
        )
    if not tensorfold_target_only and any(
        v is not None for v in tensorfold_revisions.values()
    ):
        raise ValueError(
            f"alias {alias!r}: TensorFold revisions require tensorfold_mtp=true"
            " or tensorfold_kernel=true"
        )
    for key, revision in tensorfold_revisions.items():
        if revision is not None and (
            not isinstance(revision, str)
            or len(revision) != 40
            or any(c not in "0123456789abcdef" for c in revision)
        ):
            raise ValueError(
                f"alias {alias!r}: {key} must be a full lowercase 40-character commit SHA"
            )
    for key, revision in (
        ("dflash_target_revision", dflash_target_revision),
        ("dflash_draft_revision", dflash_draft_revision),
        ("ddtree_draft_revision", ddtree_draft_revision),
    ):
        if revision is not None and (
            not isinstance(revision, str)
            or len(revision) != 40
            or any(char not in "0123456789abcdef" for char in revision)
        ):
            raise ValueError(
                f"alias {alias!r}: {key} must be a full lowercase 40-character "
                "Hub commit SHA"
            )
    image_quantize = value.get("image_quantize")
    if image_quantize is not None and (
        type(image_quantize) is not int
        or image_quantize not in (4, 8)
        or value.get("modality") != "image-gen"
    ):
        raise ValueError(
            f"alias {alias!r}: image_quantize requires image-gen and 4 or 8"
        )

    max_reference_images = value.get("max_reference_images")
    if max_reference_images is not None and (
        type(max_reference_images) is not int
        or not 0 <= max_reference_images <= 16
        or value.get("modality") != "image-gen"
    ):
        raise ValueError(
            f"alias {alias!r}: max_reference_images requires image-gen and 0 through 16"
        )

    checkpoint_revision = value.get("revision")
    if checkpoint_revision is not None:
        if (
            not isinstance(checkpoint_revision, str)
            or len(checkpoint_revision) != 40
            or any(c not in "0123456789abcdef" for c in checkpoint_revision)
        ):
            raise ValueError(
                f"alias {alias!r}: revision must be a full lowercase 40-hex commit SHA"
            )
        for target in (dflash_target_revision, tensorfold_target_revision):
            if target is not None and target != checkpoint_revision:
                raise ValueError(
                    f"alias {alias!r}: revision disagrees with target revision"
                )
    supports_ddtree = _strict_bool("supports_ddtree", False)
    ddtree_draft_model = value.get("ddtree_draft_model")
    if ddtree_draft_model and ddtree_draft_revision is None:
        raise ValueError(
            f"alias {alias!r}: ddtree_draft_model requires an immutable "
            "ddtree_draft_revision pin"
        )
    if ddtree_draft_revision is not None and not ddtree_draft_model:
        raise ValueError(
            f"alias {alias!r}: ddtree_draft_revision requires ddtree_draft_model"
        )
    if supports_ddtree and not ddtree_draft_model:
        raise ValueError(
            f"alias {alias!r}: supports_ddtree=true requires "
            f"ddtree_draft_model to be set"
        )
    if ddtree_draft_model is not None and not isinstance(ddtree_draft_model, str):
        raise ValueError(
            f"alias {alias!r}: ddtree_draft_model must be a string, "
            f"got {type(ddtree_draft_model).__name__}"
        )
    supports_native_mtp = _strict_bool("supports_native_mtp", False)

    def _optional_positive_int(key: str) -> int | None:
        raw = value.get(key)
        if raw is None:
            return None
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(
                f"alias {alias!r}: {key} must be a positive integer, "
                f"got {type(raw).__name__}={raw!r}"
            )
        if raw <= 0:
            raise ValueError(
                f"alias {alias!r}: {key} must be a positive integer, got {raw}"
            )
        return raw

    ddtree_speculative_tokens = _optional_positive_int("ddtree_speculative_tokens")
    ddtree_tree_budget = _optional_positive_int("ddtree_tree_budget")
    recommended_prefill_step_size = _optional_positive_int(
        "recommended_prefill_step_size"
    )

    # ``min_memory_gb`` (codex #1069 round 3 [NIT #3]) — accepted as a
    # positive number (int or float). ``None`` = no hardware gate;
    # rejected on non-numeric / zero / negative so a typo fails at load
    # time instead of silently disabling the guard for an Ultra-only
    # alias.
    def _optional_positive_number(key: str) -> float | None:
        raw = value.get(key)
        if raw is None:
            return None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw <= 0:
            raise ValueError(
                f"alias {alias!r}: {key} must be a positive number, "
                f"got {type(raw).__name__}={raw!r}"
            )
        return float(raw)

    min_memory_gb = _optional_positive_number("min_memory_gb")
    ssd_offload_min_memory_gb = _optional_positive_number("ssd_offload_min_memory_gb")
    ssd_offload_resident_memory_gb = _optional_positive_number(
        "ssd_offload_resident_memory_gb"
    )
    resident_memory_gb = _optional_positive_number("resident_memory_gb")
    vision_min_memory_gb = _optional_positive_number("vision_min_memory_gb")
    raw_sampling = value.get("recommended_sampling")
    recommended_sampling: tuple[tuple[str, float], ...] | None
    if raw_sampling is None:
        recommended_sampling = None
    elif isinstance(raw_sampling, dict):
        _ALLOWED_SAMPLING_KEYS = {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
        }
        items: list[tuple[str, float]] = []
        for k, v in raw_sampling.items():
            if k not in _ALLOWED_SAMPLING_KEYS:
                raise ValueError(
                    f"alias {alias!r}: recommended_sampling has "
                    f"unsupported key {k!r}; allowed: "
                    f"{sorted(_ALLOWED_SAMPLING_KEYS)}"
                )
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(
                    f"alias {alias!r}: recommended_sampling[{k!r}] "
                    f"must be a number, got {type(v).__name__}"
                )
            if k == "top_k":
                # ``top_k`` is an integer count; silently truncating
                # 20.5 → 20 would hide a typo in a hand-edited
                # aliases.json. Mirror the same guard the loader at
                # utils/generation_config.py applies to the JSON layer.
                if isinstance(v, float) and not v.is_integer():
                    raise ValueError(
                        f"alias {alias!r}: recommended_sampling['top_k'] "
                        f"must be a whole number, got {v!r}"
                    )
            items.append((k, float(v)))
        recommended_sampling = tuple(sorted(items)) if items else None
    else:
        raise ValueError(
            f"alias {alias!r}: recommended_sampling must be an object, "
            f"got {type(raw_sampling).__name__}"
        )
    raw_modality = value.get("modality", "text")
    if not isinstance(raw_modality, str):
        raise ValueError(
            f"alias {alias!r}: modality must be one of "
            f"{sorted(_VALID_MODALITIES)}, got {raw_modality!r}"
        )
    if raw_modality in _RESERVED_MODALITIES:
        # Type alias keeps these for forward compat, but loading
        # fails loud until their dispatch lands (pr_validate codex
        # r13 NIT).
        raise ValueError(
            f"alias {alias!r}: modality={raw_modality!r} is reserved but "
            "not yet implemented — there is no dispatch path for it. "
            f"Use one of {sorted(_VALID_MODALITIES)} or wait for the "
            "matching engine to land."
        )
    if raw_modality not in _VALID_MODALITIES:
        raise ValueError(
            f"alias {alias!r}: modality must be one of "
            f"{sorted(_VALID_MODALITIES)}, got {raw_modality!r}"
        )
    modality: Modality = raw_modality  # type: ignore[assignment]
    raw_video_modes = value.get("video_modes")
    video_modes: tuple[VideoGenerationMode, ...] | None = None
    if raw_video_modes is not None:
        if not isinstance(raw_video_modes, list) or not raw_video_modes:
            raise ValueError(f"alias {alias!r}: video_modes must be a non-empty list")
        if any(
            not isinstance(mode, str) or mode not in VIDEO_GENERATION_MODES
            for mode in raw_video_modes
        ):
            raise ValueError(
                f"alias {alias!r}: video_modes entries must be one of "
                f"{list(VIDEO_GENERATION_MODES)}, got {raw_video_modes!r}"
            )
        if len(raw_video_modes) != len(set(raw_video_modes)):
            raise ValueError(
                f"alias {alias!r}: video_modes must not contain duplicates"
            )
        video_modes = cast(tuple[VideoGenerationMode, ...], tuple(raw_video_modes))
    if modality == "video-gen" and video_modes is None:
        raise ValueError(f"alias {alias!r}: modality='video-gen' requires video_modes")
    if modality != "video-gen" and video_modes is not None:
        raise ValueError(
            f"alias {alias!r}: video_modes is only valid when "
            f"modality='video-gen', got modality={modality!r}"
        )
    # ``is_text_only`` — state-pin that serves a vision-config checkpoint
    # through the AR text mlx-lm lane (translated to the ``force_text``
    # routing kwarg in server.load_model). Only meaningful on the ``text``
    # modality: a non-``text`` modality already picks its own dedicated
    # lane (text-diffusion → DiffusionEngine), so combining the two is a
    # contradiction that must fail loud rather than silently pick one.
    is_text_only = _strict_bool("is_text_only", False)
    supports_image_input = _strict_bool("supports_image_input", False)
    if is_text_only and supports_image_input:
        raise ValueError(
            f"alias {alias!r}: is_text_only and supports_image_input are "
            "mutually exclusive"
        )
    # Capability gates that only make sense for the auto-regressive LLM
    # lane. Catching the mismatch here keeps the diffusion / vision /
    # image-gen lanes from silently inheriting a routing decision that
    # would never apply to them — and makes a bad aliases.json entry
    # fail loud at load instead of misroute at request time.
    if modality != "text":
        if is_text_only:
            raise ValueError(
                f"alias {alias!r}: is_text_only=true is only valid when "
                f"modality='text' (it serves the checkpoint through the AR "
                f"text mlx-lm lane); got modality={modality!r}"
            )
        if _strict_bool("supports_spec_decode", True):
            raise ValueError(
                f"alias {alias!r}: supports_spec_decode must be false when "
                f"modality={modality!r} (only the text lane runs the AR "
                "speculative-decoding stack)"
            )
        if supports_dflash:
            raise ValueError(
                f"alias {alias!r}: supports_dflash must be false when "
                f"modality={modality!r} (DFlash is AR-only)"
            )
        if supports_ddtree:
            raise ValueError(
                f"alias {alias!r}: supports_ddtree must be false when "
                f"modality={modality!r} (DDTree is AR-only)"
            )
        if supports_native_mtp:
            raise ValueError(
                f"alias {alias!r}: supports_native_mtp must be false when "
                f"modality={modality!r} (native MTP is AR-only)"
            )

    native_mtp_draft_model = value.get("native_mtp_draft_model")
    if native_mtp_draft_model is not None and (
        not isinstance(native_mtp_draft_model, str)
        or not native_mtp_draft_model.strip()
        or "/" not in native_mtp_draft_model
    ):
        raise ValueError(
            f"alias {alias!r}: native_mtp_draft_model must use non-empty "
            "'org/repo' format"
        )
    if native_mtp_draft_model is not None and not supports_native_mtp:
        raise ValueError(
            f"alias {alias!r}: native_mtp_draft_model requires supports_native_mtp=true"
        )

    mtp_draft_model = value.get("mtp_draft_model")
    if mtp_draft_model is not None and (
        not isinstance(mtp_draft_model, str)
        or not mtp_draft_model.strip()
        or "/" not in mtp_draft_model
    ):
        raise ValueError(
            f"alias {alias!r}: mtp_draft_model must use non-empty 'org/repo' format"
        )
    if supports_native_mtp and mtp_draft_model is not None:
        raise ValueError(
            f"alias {alias!r}: supports_native_mtp and mtp_draft_model are "
            "mutually exclusive (native head versus sidecar drafter)"
        )
    if (
        "mtp_speculative_tokens" in value
        and mtp_draft_model is None
        and not supports_native_mtp
    ):
        raise ValueError(
            f"alias {alias!r}: mtp_speculative_tokens requires "
            "supports_native_mtp=true or mtp_draft_model"
        )
    if supports_native_mtp and "mtp_speculative_tokens" not in value:
        raise ValueError(
            f"alias {alias!r}: supports_native_mtp=true requires explicit "
            "mtp_speculative_tokens"
        )
    mtp_speculative_tokens = value.get("mtp_speculative_tokens", 3)
    if (
        isinstance(mtp_speculative_tokens, bool)
        or not isinstance(mtp_speculative_tokens, int)
        or mtp_speculative_tokens <= 0
    ):
        raise ValueError(
            f"alias {alias!r}: mtp_speculative_tokens must be a positive integer"
        )
    mtp_continuous_batching_tier = value.get("mtp_continuous_batching_tier", "unknown")
    valid_continuous_mtp_tiers = frozenset({"unknown", "verified", "blocked"})
    if not isinstance(mtp_continuous_batching_tier, str):
        raise ValueError(
            f"alias {alias!r}: mtp_continuous_batching_tier must be a string"
        )
    if mtp_continuous_batching_tier not in valid_continuous_mtp_tiers:
        raise ValueError(
            f"alias {alias!r}: mtp_continuous_batching_tier must be one of "
            f"{sorted(valid_continuous_mtp_tiers)}"
        )
    if (
        mtp_continuous_batching_tier != "unknown"
        and mtp_draft_model is None
        and not supports_native_mtp
    ):
        raise ValueError(
            f"alias {alias!r}: mtp_continuous_batching_tier="
            f"{mtp_continuous_batching_tier!r} requires supports_native_mtp=true "
            "or mtp_draft_model"
        )

    default_reasoning_effort = value.get("default_reasoning_effort")
    if "default_reasoning_effort" in value and (
        not isinstance(default_reasoning_effort, str)
        or default_reasoning_effort not in VALID_REASONING_EFFORTS
    ):
        raise ValueError(
            f"alias {alias!r}: default_reasoning_effort must be one of "
            f"{VALID_REASONING_EFFORTS}"
        )

    chat_template_id = value.get("chat_template_id")
    if chat_template_id is not None:
        if not isinstance(chat_template_id, str):
            raise ValueError(
                f"alias {alias!r}: chat_template_id must be a string, "
                f"got {type(chat_template_id).__name__}"
            )
        if chat_template_id not in VALID_CHAT_TEMPLATE_IDS:
            raise ValueError(
                f"alias {alias!r}: chat_template_id={chat_template_id!r} not in "
                f"{sorted(VALID_CHAT_TEMPLATE_IDS)}"
            )

    total, active = value.get("total_params_b"), value.get("active_params_b")
    if total is not None or active is not None:
        import math

        counts = [
            n
            for n in (total, active)
            if isinstance(n, (int, float))
            and not isinstance(n, bool)
            and math.isfinite(n)
            and n > 0
        ]
        if not value.get("is_moe") or len(counts) != 2 or counts[1] > counts[0]:
            raise ValueError(
                f"alias {alias!r}: invalid total_params_b / active_params_b"
            )

    return AliasProfile(
        total_params_b=total,
        active_params_b=active,
        hf_path=hf_path,
        revision=checkpoint_revision,
        image_quantize=image_quantize,
        max_reference_images=max_reference_images,
        model_type=model_type,
        subfolder=subfolder,
        modality=modality,
        video_modes=video_modes,
        supports_image_input=supports_image_input,
        is_text_only=is_text_only,
        tool_call_parser=value.get("tool_call_parser"),
        reasoning_parser=value.get("reasoning_parser"),
        default_reasoning_effort=default_reasoning_effort,
        chat_template_id=chat_template_id,
        is_hybrid=_strict_bool("is_hybrid", False),
        is_hybrid_explicit=_strict_bool("is_hybrid_explicit", False),
        is_moe=_strict_bool("is_moe", False),
        supports_spec_decode=_strict_bool("supports_spec_decode", True),
        supports_native_mtp=supports_native_mtp,
        native_mtp_draft_model=native_mtp_draft_model,
        mtp_draft_model=mtp_draft_model,
        mtp_speculative_tokens=mtp_speculative_tokens,
        mtp_continuous_batching_tier=mtp_continuous_batching_tier,
        mtp_default_enabled=_strict_bool("mtp_default_enabled", True),
        default_max_tokens=value.get("default_max_tokens"),
        recommended_prefill_step_size=recommended_prefill_step_size,
        suffix_decoding_tier=tier,
        suffix_bench_speedup=speedup,
        supports_dflash=supports_dflash,
        dflash_draft_model=dflash_draft_model,
        dflash_target_revision=dflash_target_revision,
        dflash_draft_revision=dflash_draft_revision,
        dflash_algorithm=dflash_algorithm,
        dflash_backend=dflash_backend,
        tensorfold_mtp=tensorfold_mtp,
        tensorfold_kernel=tensorfold_kernel,
        tensorfold_target_revision=tensorfold_target_revision,
        tensorfold_runtime_revision=tensorfold_runtime_revision,
        supports_ddtree=supports_ddtree,
        ddtree_draft_model=ddtree_draft_model,
        ddtree_draft_revision=ddtree_draft_revision,
        ddtree_speculative_tokens=ddtree_speculative_tokens,
        ddtree_tree_budget=ddtree_tree_budget,
        recommended_sampling=recommended_sampling,
        pflash_tier=pflash_tier,
        pflash_keep_ratio=pflash_keep_ratio,
        turboquant_tier=turboquant_tier,
        min_memory_gb=min_memory_gb,
        ssd_offload_min_memory_gb=ssd_offload_min_memory_gb,
        ssd_offload_resident_memory_gb=ssd_offload_resident_memory_gb,
        resident_memory_gb=resident_memory_gb,
        enforce_min_memory=_strict_bool("enforce_min_memory", False),
        vision_min_memory_gb=vision_min_memory_gb,
        experimental=_strict_bool("experimental", False),
        agentic_coverage=_strict_bool("agentic_coverage", True),
    )


def _load() -> dict[str, AliasProfile]:
    global _aliases, _hf_to_alias
    if _aliases is None:
        path = os.path.join(os.path.dirname(__file__), "aliases.json")
        with open(path) as f:
            raw = json.load(f)
        parsed = {alias: _coerce(alias, v) for alias, v in raw.items()}
        # Validate BEFORE publishing to the module globals. Assigning first
        # would leave a caught exception with a populated ``_aliases``, and
        # every later ``_load()`` would take the memoized fast path and use
        # the registry this check just rejected — failing open exactly once
        # and then silently forever.
        _assert_subfolder_is_unambiguous(parsed)
        _assert_revision_is_unambiguous(parsed)
        # Build reverse index in JSON-insertion order so the "first alias
        # wins" rule is deterministic.
        index: dict[str, str] = {}
        for alias, profile in parsed.items():
            index.setdefault(profile.hf_path.lower(), alias)
        _aliases, _hf_to_alias = parsed, index
    elif _hf_to_alias is None:
        # Keep the derived index recoverable if registry state is reset or
        # replaced independently (notably by tests and embedded reloaders).
        index = {}
        for alias, profile in _aliases.items():
            index.setdefault(profile.hf_path.lower(), alias)
        _hf_to_alias = index
    return _aliases


def _alias_for_hf_path(hf_path: str) -> str | None:
    """Return the first catalog alias for an HF path from a loaded index."""
    _load()
    return _hf_to_alias.get(hf_path.lower()) if _hf_to_alias is not None else None


def _load_repo_profiles() -> dict[str, AliasProfile]:
    """Validated execution data; keys are provenance, never public aliases."""
    global _repo_profiles
    if _repo_profiles is None:
        path = os.path.join(os.path.dirname(__file__), "repo_profiles.json")
        with open(path) as f:
            raw = json.load(f)
        parsed = {
            key: _coerce(key, value) for key, value in raw.items() if key != "_comment"
        }
        if parsed.keys() & _load().keys():
            raise ValueError("alias and repo profile provenance keys overlap")
        _assert_subfolder_is_unambiguous(parsed)
        _assert_revision_is_unambiguous(parsed)
        _repo_profiles = parsed
    return _repo_profiles


def _profile_for_hf_path(repo: str) -> AliasProfile | None:
    """Execution reverse lookup: curated rows win over repo-only profiles."""
    canonical = _alias_for_hf_path(repo)
    if canonical is not None:
        return _load()[canonical]
    lowered = repo.lower()
    return next(
        (p for p in _load_repo_profiles().values() if p.hf_path.lower() == lowered),
        None,
    )


def repo_profile_telemetry_alias(repo: str) -> str | None:
    """Preserve historical telemetry IDs for resolved repos, never typed names."""
    lowered = repo.lower()
    return next(
        (
            key
            for key, p in _load_repo_profiles().items()
            if p.hf_path.lower() == lowered
        ),
        None,
    )


def _assert_subfolder_is_unambiguous(profiles: dict[str, AliasProfile]) -> None:
    """Reject an aliases.json where ``subfolder`` cannot be recovered.

    ``resolve_subfolder`` reaches the loader through the reverse
    ``hf_path → first alias`` index, because by the time the text lane
    loads, the user-typed alias has already been resolved to a bare repo
    id. "First alias wins" is harmless for every other profile field —
    two aliases on one repo agree about the parsers and capability gates
    — but ``subfolder`` is the one field where they would legitimately
    DISAGREE: ``…-2.6b-4bit`` and ``…-2.6b-8bit`` are the same repo and
    different directories.

    Rather than silently serve 8-bit weights to someone who asked for
    4-bit, fail at registry load. Lifting this restriction means
    threading the alias (not just the resolved path) down to
    ``load_model_with_fallback`` — a deliberate piece of work, not
    something to back into by adding a JSON line.
    """
    by_path: dict[str, dict[str, str | None]] = {}
    for alias, profile in profiles.items():
        by_path.setdefault(profile.hf_path, {})[alias] = profile.subfolder
    for hf_path, members in by_path.items():
        if len(set(members.values())) > 1:
            raise ValueError(
                f"aliases {sorted(members)} share hf_path {hf_path!r} but "
                f"declare different 'subfolder' values "
                f"({ {a: s for a, s in members.items()} }). The loader "
                "recovers the subfolder by reverse-lookup from the resolved "
                "hf_path, so it cannot tell them apart. Give each quant its "
                "own repo, or thread the alias through to "
                "utils.tokenizer.load_model_with_fallback."
            )


def _assert_revision_is_unambiguous(profiles: dict[str, AliasProfile]) -> None:
    """Repo reverse lookup must recover the same pin for every spelling."""
    by_repo: dict[str, set[str | None]] = {}
    for profile in profiles.values():
        by_repo.setdefault(profile.hf_path.lower(), set()).add(profile.revision)
    for repo, revisions in by_repo.items():
        if len(revisions) > 1:
            raise ValueError(
                f"aliases sharing {repo!r} declare different revision values"
            )


def checkpoint_prefix(name: str) -> str:
    """``"4bit/"`` when ``name``'s checkpoint lives in a repo subfolder.

    The single implementation shared by every consumer that has to reach
    a file inside the checkpoint — cache probes (``config.json``),
    size estimates, and completeness checks. Returns ``""`` for the
    ordinary flat repo, so callers can prepend it unconditionally.

    Fail-soft: an unreadable registry yields ``""``, i.e. the historical
    whole-repo behaviour, never an exception. These callers run on the
    startup path and several of them are explicitly best-effort.
    """
    try:
        subfolder = resolve_subfolder(name)
    except Exception:
        return ""
    return f"{subfolder}/" if subfolder else ""


def subfolder_allow_patterns(name: str) -> list[str] | None:
    """``allow_patterns`` that fetch only ``name``'s checkpoint, or ``None``.

    A repo that ships every quantization side by side is many times larger
    than the one directory a given alias needs — ``LiquidAI/LFM2.5-2.6B-MLX``
    is ~20 GB across eight quants, of which ``4bit/`` is 1.6 GB. Every
    caller that downloads or measures such a repo must pass these
    patterns, or the user waits for (and stores) seven checkpoints they
    did not ask for.

    Image repositories can also publish several incompatible layouts. Klein
    uses the component layout for both weights and tokenization; root weights
    and NVIDIA variants are not read by the image runtime.
    """
    from .video.minimax_h3 import video_payloads

    if resolve_hub_model(name) == "KRAFTON/Raon-1-nano-mlx":
        # Explicit root files: *.safetensors also matches mtp/*.safetensors
        # under fnmatch, so a wildcard would fetch the out-of-scope draft.
        return [
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "README.md",
            "NOTICE",
            "LICENSE",
            "LICENSES/*",
        ]
    if resolve_hub_model(name) in {
        "black-forest-labs/flux-3-image-klein",
        "black-forest-labs/flux-3-image-klein-base",
    }:
        return [
            "config.json",
            "LICENSE.md",
            "NOTICE.md",
            "README.md",
            "text_encoder/LICENSE",
            "text_encoder/README.md",
            "vae/*.safetensors",
            "vae/*.json",
            "transformer/*.safetensors",
            "transformer/*.json",
            "text_encoder/*.safetensors",
            "text_encoder/*.json",
            "text_encoder/merges.txt",
            "text_encoder/chat_template.jinja",
        ]
    if payloads := video_payloads(name):
        return list(payloads[0][2])
    subfolder = resolve_subfolder(name)
    return [f"{subfolder}/*"] if subfolder else None


def resolve_subfolder(name: str) -> str | None:
    """The in-repo directory holding ``name``'s checkpoint, if any.

    Accepts either a user-typed alias or the already-resolved HF repo id
    (``resolve_profile`` handles both). Returns ``None`` for the ordinary
    case where the repo root IS the checkpoint.
    """
    profile = resolve_profile(name)
    return profile.subfolder if profile is not None else None


def resolve_revision(name: str) -> str | None:
    """Catalog commit for an alias/repo/user alias; explicit paths stay local.

    Profile lookup is best-effort, but registry validation errors propagate:
    an invalid or known pin must never select HEAD.
    """
    if os.path.exists(name) and not local_dir_shadows_alias(name):
        return None
    try:
        profile = resolve_profile(name)
    except Exception:
        # Preserve implicit downloads' tolerance of profile lookup failures.
        # Consult the validated catalog independently before treating the pin
        # as unknown; never discard a known pin along with optional metadata.
        repo = resolve_hub_model(name)
        profile = _profile_for_hf_path(repo)
    if profile is not None:
        return profile.revision
    from .audio.registry import resolve_audio_revision

    return resolve_audio_revision(name)


# Files whose presence makes a directory a model checkpoint the user may mean
# to serve in place (text/vision ``config.json``, diffusers ``model_index.json``,
# video ``split_model.json``, Mistral-native ``params.json``).
_LOCAL_MODEL_MARKER_FILES = (
    "config.json",
    "model_index.json",
    "split_model.json",
    "params.json",
)
_LOCAL_MODEL_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".npz")


def _is_explicit_path_spelling(name: str) -> bool:
    """Whether ``name`` is spelled as a path rather than a bare token."""
    separators = [os.sep, "/"] + ([os.altsep] if os.altsep else [])
    return any(sep in name for sep in separators) or name.startswith(("~", "."))


def _looks_like_local_model_dir(path: str) -> bool:
    try:
        names = os.listdir(path)
    except OSError:
        # Could not inspect it: keep the historical local-path precedence
        # rather than silently swapping in (and downloading) the catalog model.
        return True
    return any(
        name in _LOCAL_MODEL_MARKER_FILES or name.endswith(_LOCAL_MODEL_WEIGHT_SUFFIXES)
        for name in names
    )


def local_dir_shadows_alias(name: object) -> bool:
    """True when a bare catalog-alias token names a non-model local directory.

    A local path keeps precedence over the catalog (#4097): an explicit path
    (``./name``, ``~/m``, ``/abs``, ``org/repo``) always means the filesystem,
    and so does a bare token whose directory actually holds a model. But a
    stray folder that merely shares an alias's name — a bench output directory
    named after the alias — must not hijack ``rapid-mlx serve <alias>`` into
    a ``config.json not found`` failure; the catalog alias wins instead.
    """
    if not isinstance(name, str) or not name or _is_explicit_path_spelling(name):
        return False
    if not os.path.isdir(name) or _looks_like_local_model_dir(name):
        return False
    try:
        return name in _load()
    except Exception:  # noqa: BLE001 — the probe must never break resolution
        return False


class DraftModelNotServableError(ValueError):
    """Raised when a spec-decode draft checkpoint is served as a primary."""


def draft_only_conflict(model_ref: object, *, action: str = "Serve") -> str | None:
    """Explain why a catalog checkpoint cannot be served standalone, or None.

    A draft-only checkpoint is derived from the catalog itself: its ``hf_path``
    is declared as another alias's ``mtp_draft_model`` while the checkpoint does
    not embed its own draft (the qwen3.8 self-referencing pattern). Such
    checkpoints carry a dedicated MTP ``model_type`` the pinned mlx-lm cannot
    serve as a primary — ``rapid-mlx serve`` used to die mid-load with a raw
    ``unsupported architecture`` error (#first-start sweep). ``pull`` keeps
    working so the sidecar stays pre-warmable.
    """
    if not isinstance(model_ref, str) or not model_ref:
        return None
    # ``resolve_model`` gives an existing local file/directory precedence over
    # every catalog spelling; a local model is whatever is on disk, never the
    # catalog checkpoint whose name it happens to share.
    if os.path.exists(model_ref) and not local_dir_shadows_alias(model_ref):
        return None
    try:
        profiles = _load() | _load_repo_profiles()
    except Exception:  # noqa: BLE001 — the gate must never break resolution
        return None
    model_ref = _DEPRECATED_MODEL_ALIASES.get(model_ref, model_ref)
    profile = profiles.get(model_ref)
    if profile is None and "/" in model_ref:
        profile = _profile_for_hf_path(model_ref)
    if profile is None:
        return None
    hf_path = profile.hf_path
    if not hf_path:
        return None
    own_draft = getattr(profile, "mtp_draft_model", None)
    if isinstance(own_draft, str) and own_draft == hf_path:
        # The checkpoint embeds its own MTP head; it is a normal primary.
        return None
    bases = [
        alias
        for alias, other in profiles.items()
        if isinstance(getattr(other, "mtp_draft_model", None), str)
        and other.mtp_draft_model == hf_path
        and other.hf_path != hf_path
    ]
    if not bases:
        return None
    return (
        f"{model_ref!r} is a speculative-decoding draft checkpoint, not a "
        f"standalone model. {action} {bases[0]!r} instead — it uses this draft "
        "automatically for multi-token prediction."
    )


def raise_if_draft_only_model(model_ref: object, *, action: str = "Serve") -> None:
    """Refuse a draft-only checkpoint before any download or engine load."""
    conflict = draft_only_conflict(model_ref, action=action)
    if conflict is not None:
        raise DraftModelNotServableError(conflict)


# Another MLX app's default model folders; probed read-only when present.
DEFAULT_EXTERNAL_MODEL_ROOTS = ("~/.lmstudio/models", "~/.cache/lm-studio/models")


def external_model_root_paths() -> list[str]:
    """Configured roots followed by existing default folders, canonical and unique."""
    roots: list[str] = []
    values = _external_model_root_values(
        os.environ.get("RAPID_MLX_EXTRA_MODEL_ROOTS", "")
    )
    for value in (*values, *DEFAULT_EXTERNAL_MODEL_ROOTS):
        try:
            if not value.strip():
                continue
            path = os.path.realpath(os.path.expanduser(value.strip()))
            if os.path.isdir(path) and path not in roots:
                roots.append(path)
        except (OSError, ValueError):
            continue
    return roots


@startup_failure_boundary("checkpoint_resolve")
def resolve_model(name: str, *, include_external_roots: bool = True) -> str:
    """Resolve a model alias to its full HuggingFace path.

    If a local file/directory with the name exists, prefer that — unless it
    is a non-model directory merely sharing a catalog alias's bare name
    (:func:`local_dir_shadows_alias`, #4097).
    If a configured external-model root contains the repo, serve it in place.
    If name is a curated Hugging Face path, return its catalog spelling so
    revision pins and lane-specific download checks see the same identity as
    the alias. Other org/name paths pass through unchanged.
    If name is a retired, known-broken alias, raise before any download or load.
    If name matches an alias, return the mapped HF path.
    Otherwise return unchanged.

    ``include_external_roots=False`` resolves to the Hub identity only.
    Commands that download into or delete from the Hugging Face cache
    (``pull``, ``rm``) must never be handed an external folder: the
    downloader would reject a filesystem path as a repo id, and the cache
    would not contain it.
    """
    from .model_reference import normalize_model_reference

    name = normalize_model_reference(name)
    if os.path.exists(name) and not local_dir_shadows_alias(name):
        return name
    if reason := _RETIRED_MODEL_ALIASES.get(name):
        raise RetiredModelAliasError(reason)
    if repo := _DEPRECATED_MODEL_ALIASES.get(name):
        if repo in _load():
            logging.getLogger(__name__).warning(
                "Model alias '%s' was renamed to '%s'; use the new name.",
                name,
                repo,
            )
        else:
            logging.getLogger(__name__).warning(
                "Model alias '%s' is deprecated and will be removed in the next release; "
                "use 'rapid-mlx serve %s' instead.",
                name,
                repo,
            )
        name = repo
    from .user_aliases import validated_user_aliases

    builtins = {alias: profile.hf_path for alias, profile in _load().items()}
    if target := validated_user_aliases(builtins, user_alias_reserved_names()).get(
        name
    ):
        profile = _load().get(target)
        if profile is None:
            curated = resolve_profile(target)
            if curated is not None and curated.revision is not None:
                profile = curated
        return profile.hf_path if profile is not None else target
    # Preserve the historical resolver hot path exactly unless the external
    # roots are available. In particular, ordinary chat/serve resolution
    # must not introduce a cache/download-gate probe.
    if not include_external_roots or not external_model_root_paths():
        if "/" in name:
            profile = _profile_for_hf_path(name)
            if profile is not None:
                return profile.hf_path
            return name
        profile = _load().get(name)
        return profile.hf_path if profile is not None else _imported_or(name)
    from .models.deepseek_v41_native.artifacts_1214 import is_flash_1214

    if "/" in name:
        profile = _profile_for_hf_path(name)
        repo_name = profile.hf_path if profile is not None else name
        if not is_flash_1214(repo_name) and not _managed_hub_model_is_runnable(
            repo_name
        ):
            if external := _resolve_external_model_path(repo_name):
                return external
        return repo_name
    if is_flash_1214(name) or _managed_hub_model_is_runnable(name):
        profile = _load().get(name)
        return profile.hf_path if profile is not None else name
    if external := _resolve_external_model_path(name):
        return external
    profile = _load().get(name)
    return profile.hf_path if profile is not None else _imported_or(name)


def cached_repository_collides(repo: str) -> bool:
    """A scanned repository is not an alias, even when their names coincide."""
    profile = resolve_profile(repo)
    return profile is not None and profile.hf_path.casefold() != repo.casefold()


def cached_repository_launch_path(repo: str, *, external: bool) -> str | None:
    """Disambiguate a colliding cached repo using the existing local-path API.

    Only an exact repository match may supply a revision or subfolder. An
    unrelated alias never contributes checkpoint metadata.
    """
    if external:
        return _resolve_external_model_path(repo, repository_only=True)
    from huggingface_hub import try_to_load_from_cache

    from ._download_gate import _snapshot_is_complete

    identities = {
        (p.revision, p.subfolder)
        for p in list_profiles().values()
        if p.hf_path.casefold() == repo.casefold()
    }
    if not identities:
        profile = _profile_for_hf_path(repo)
        if profile is not None:
            identities.add((profile.revision, profile.subfolder))
    if len(identities) > 1:
        return None
    revision, subfolder = next(iter(identities), (None, None))
    prefix = f"{subfolder}/" if subfolder else ""
    cached = try_to_load_from_cache(
        repo, f"{prefix}config.json", revision=revision or "main"
    )
    if isinstance(cached, str):
        directory = os.path.dirname(cached)
        if _snapshot_is_complete(directory):
            return directory
    return None


def resolve_hub_model(name: str) -> str:
    """Resolve ``name`` for commands that manage the Hugging Face cache.

    Same as :func:`resolve_model` but never returns a model found in an
    external model folder: ``pull`` and ``rm`` act on the Hub repo id.
    """
    resolved = resolve_model(name, include_external_roots=False)
    from .audio.registry import resolve_audio_alias

    entry = resolve_audio_alias(resolved) if "/" not in resolved else None
    return entry.hf_id if entry is not None else resolved


def _imported_or(name: str) -> str:
    """A ``rapid-mlx import`` result is served by its bare name."""
    from .byom.imports import imported_model_path

    return imported_model_path(name) or name


def _managed_hub_model_is_runnable(name: str) -> bool:
    """Apply the cached-listing's managed-hub precedence at launch too."""
    profile = _load().get(name)
    repo = profile.hf_path if profile is not None else name
    try:
        from ._download_gate import _snapshot_is_complete_split_model, is_repo_cached

        return is_repo_cached(repo) or _snapshot_is_complete_split_model(repo)
    except Exception:
        return False


def _resolve_external_model_path(
    name: str, *, repository_only: bool = False
) -> str | None:
    """Resolve a discovered external repo back to its canonical directory.

    Discovery renders a stable ``publisher/repo`` identifier for the CLI and
    desktop UI, but the loader must receive the local directory or it will
    interpret that identifier as a Hugging Face repo and download the model
    again.  Search the same ordered roots used by discovery and accept only
    the one- or two-component layouts that scanner emits.

    ``realpath`` + ``commonpath`` keeps ``..`` and symlinked candidates from
    escaping the user-nominated root.  Completeness is rechecked at launch so
    a row that became partial after catalog refresh cannot be served as ready.
    """
    # A root-level store may use the Rapid alias literally, while another
    # runtime may use the profile's canonical publisher/repo layout. Probe the
    # displayed identifier first, then that canonical fallback.
    profile = None if repository_only else _load().get(name)
    external_names = [name]
    if profile is not None and profile.hf_path != name:
        external_names.append(profile.hf_path)

    from ._download_gate import _snapshot_is_complete

    trusted_roots = external_model_root_paths()
    for root in trusted_roots:
        for external_name in external_names:
            parts = _external_model_identifier_parts(external_name)
            if parts is None:
                continue
            candidate = os.path.realpath(os.path.join(root, *parts))
            if not _external_model_path_is_contained(candidate, (root,)):
                continue
            if os.path.isdir(candidate):
                try:
                    if _external_model_tree_is_contained(
                        candidate, trusted_roots
                    ) and _snapshot_is_complete(candidate):
                        return candidate
                except OSError:
                    continue
    return None


def _external_model_path_is_contained(
    path: str | os.PathLike[str], canonical_roots: Sequence[str]
) -> bool:
    """Check the resolved path against the canonical trusted roots."""
    target = os.path.realpath(path)
    for root in canonical_roots:
        try:
            if os.path.commonpath((root, target)) == root:
                return True
        except (OSError, ValueError):
            continue
    return False


def _external_model_tree_is_contained(directory: str, roots: list[str]) -> bool:
    """Require a readable tree whose links stay in explicitly trusted roots."""
    canonical_roots = [os.path.realpath(root) for root in roots]
    if not _external_model_path_is_contained(directory, canonical_roots):
        return False
    try:

        def inaccessible(error: OSError) -> None:
            raise error

        for current, directories, files in os.walk(
            directory, followlinks=False, onerror=inaccessible
        ):
            for name in (*directories, *files):
                path = os.path.join(current, name)
                if os.path.islink(path) and not _external_model_path_is_contained(
                    path, canonical_roots
                ):
                    return False
    except OSError:
        return False
    return True


def _external_model_root_values(raw: str) -> list[str]:
    """Decode the shared desktop/engine external-root environment value."""
    raw = raw.strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            import json

            decoded = json.loads(raw)
            if isinstance(decoded, list):
                return [value for value in decoded if isinstance(value, str)]
        except (TypeError, ValueError):
            pass
        # A legacy path may itself begin with ``[``. Invalid/non-array JSON
        # therefore falls through to the pathsep protocol instead of
        # silently erasing a valid configured root.
    return raw.split(os.pathsep)


def _external_model_identifier_parts(name: str) -> list[str] | None:
    """Return safe path/display components for an external model id.

    The identifier crosses a terminal-oriented CLI boundary before Swift
    parses it.  Restrict it to the same conservative alphabet Hugging Face
    repository ids use so a directory name cannot inject a row, ANSI escape,
    or extra whitespace-delimited columns into that protocol.
    """
    parts = name.split("/")
    if len(parts) not in (1, 2):
        return None
    for part in parts:
        if (
            not part
            or part in (".", "..")
            or part.startswith("-")
            or not part.isascii()
            or not all(character.isalnum() or character in "._-" for character in part)
        ):
            return None
    return parts


def list_aliases() -> dict[str, str]:
    """Return all aliases as ``{alias: hf_path}`` (legacy view)."""
    builtins = {alias: profile.hf_path for alias, profile in _load().items()}
    from .user_aliases import validated_user_aliases

    users = validated_user_aliases(builtins, user_alias_reserved_names())
    return builtins | {
        alias: builtins.get(target, target) for alias, target in users.items()
    }


def list_builtin_aliases() -> dict[str, str]:
    """Return the immutable catalog aliases, excluding user mappings."""
    return {alias: profile.hf_path for alias, profile in _load().items()}


def user_alias_reserved_names() -> frozenset[str]:
    """Names user aliases may not shadow across any product model surface."""
    try:
        from .audio.registry import list_audio_aliases

        audio_aliases = frozenset(entry.alias for entry in list_audio_aliases())
    except Exception:
        # Audio is an optional product lane. A corrupt/unavailable registry
        # must not take down legacy text discovery; the combined atomic shadow
        # is omitted by its caller until that registry is healthy again.
        audio_aliases = frozenset()
    return (
        frozenset(_load())
        | frozenset(_RETIRED_MODEL_ALIASES)
        | frozenset(_DEPRECATED_MODEL_ALIASES)
        | audio_aliases
    )


def list_profiles() -> dict[str, AliasProfile]:
    """Return all alias profiles. Use this when you need parser/capability
    info, not just the HF path."""
    profiles = dict(_load())
    from .user_aliases import validated_user_aliases

    users = validated_user_aliases(
        {alias: profile.hf_path for alias, profile in profiles.items()},
        user_alias_reserved_names(),
    )
    for alias, target in users.items():
        target_profile = profiles.get(target)
        if target_profile is None:
            target_profile = _profile_for_hf_path(target)
        profiles[alias] = target_profile or AliasProfile(hf_path=target)
    return profiles


def resolve_profile(name: str) -> AliasProfile | None:
    """Return the profile for an alias name or full HF path.

    Two lookups in order:
    1. Direct alias name match (``qwen3.5-4b-4bit``).
    2. Case-insensitive reverse HF-path match
       (``mlx-community/Qwen3.5-4B-MLX-4bit``) via the pre-built
       ``_hf_to_alias`` index — O(1). When paths are shared, the first alias
       in aliases.json wins. Repo-only execution profiles are consulted last.

    Returns ``None`` if no alias covers this name/path — caller should
    then fall back to the regex-based ``detect_model_config``.
    """
    name = _DEPRECATED_MODEL_ALIASES.get(name, name)
    profiles = _load()  # also populates _hf_to_alias on first call
    direct = profiles.get(name)
    if direct is not None:
        return direct
    from .user_aliases import validated_user_aliases

    users = validated_user_aliases(
        {alias: profile.hf_path for alias, profile in profiles.items()},
        user_alias_reserved_names(),
    )
    if target := users.get(name):
        target_profile = profiles.get(target)
        if target_profile is None:
            target_profile = _profile_for_hf_path(target)
        return target_profile or AliasProfile(hf_path=target)
    if "/" in name:
        return _profile_for_hf_path(name)
    return None


def catalog_alias_for(name: str) -> str | None:
    """The BUILT-IN catalog alias covering ``name``, or ``None``.

    Matches an alias spelling exactly, or an ``hf_path`` case-insensitively
    (the Hub is case-insensitive about repo ids, our JSON is not).

    Deliberately narrower than :func:`resolve_profile`: user aliases
    (``~/.rapid-mlx/aliases``) are NOT consulted. A user alias is a name
    the user invented — it is their data, not catalog identity, and the
    telemetry model id (its only caller today) must not carry it.

    Fail-soft: an unreadable registry yields ``None``, never an exception.
    """
    if not isinstance(name, str) or not name:
        return None
    try:
        profiles = _load()  # also populates the reverse indexes
    except Exception:
        return None
    if name in profiles:
        return name
    # Scanned rather than served from a prebuilt index on purpose: the
    # module-level reverse index is rebuilt only when ``_aliases`` is
    # reloaded, and tests that swap in a temporary registry restore
    # ``_aliases`` without it — a stale index would then answer with an
    # alias that is not in the live catalog. ~100 entries, and the caller
    # is a model load or a sampled telemetry emit, so the scan is free.
    lowered = name.lower()
    for alias, profile in profiles.items():
        if profile.hf_path.lower() == lowered:
            return alias
    return None


def catalog_identity(name: str) -> str | None:
    """Resolve catalog, user alias, or Hugging Face cache spelling to an alias."""
    try:
        if alias := catalog_alias_for(name):
            return alias
        from .user_aliases import validated_user_aliases

        profiles = _load()
        users = validated_user_aliases(
            {alias: profile.hf_path for alias, profile in profiles.items()},
            user_alias_reserved_names(),
        )
        if target := users.get(name):
            if alias := catalog_alias_for(target):
                return alias
        for segment in name.replace("\\", "/").split("/"):
            if segment.startswith("models--"):
                repo = segment[len("models--") :].replace("--", "/", 1)
                if alias := catalog_alias_for(repo):
                    return alias
        return None
    except Exception:
        return None


def _family_prefix(name: str) -> str:
    """Strip trailing size/quant tokens to get the model-family prefix.

    ``deepseek-v4-27b`` → ``deepseek-v4`` (drop ``27b``)
    ``qwen3.5-122b-8bit`` → ``qwen3.5`` (drop ``8bit`` then ``122b``)
    ``hermes`` → ``hermes`` (single token, no change)

    Used to keep typo suggestions inside the same family — ``deepseek-v4-27b``
    suggests ``deepseek-v4-flash-8bit``, not ``deepseek-r1-32b-4bit``.
    """
    parts = name.split("-")
    while parts:
        tail = parts[-1]
        if not tail:
            break
        # size token (``27b``, ``1.5b``), quant token (``8bit``, ``mxfp4``),
        # or pure-digit version segment.
        if tail[-1].lower() == "b" or "bit" in tail.lower() or tail.isdigit():
            parts.pop()
            continue
        break
    return "-".join(parts)


def _letters_only_prefix(name: str) -> str:
    """Extract the leading ``[a-z]+`` run from ``name`` (lowercased).

    Used as a fallback family hint when the dash-aware ``_family_prefix``
    returns nothing useful — handles cases where the user collapses or
    inserts separators we don't use (``gemma4-27b`` → ``gemma``, matches
    our ``gemma-4-*`` and ``gemma3-*`` aliases; ``mistral24b`` →
    ``mistral``, matches ``mistral-24b-4bit``).
    """
    out = []
    for ch in name.lower():
        if ch.isalpha():
            out.append(ch)
        else:
            break
    return "".join(out)


def alias_ignoring_case(name: object) -> str | None:
    """Return the one alias that equals ``name`` except for letter case.

    Aliases are lowercase, but people type the casing they saw on a model card
    (``Qwen4-35B``). ``None`` when ``name`` already is an alias, is a path or a
    repository id, or matches no alias or more than one.
    """
    if not isinstance(name, str) or "/" in name or os.sep in name:
        return None
    aliases = list_aliases()
    if name in aliases:
        return None
    folded = name.strip().casefold()
    matches = [alias for alias in aliases if alias.casefold() == folded]
    return matches[0] if len(matches) == 1 else None


def suggest_similar(name: str, n: int = 3, cutoff: float = 0.5) -> list[str]:
    """Return up to ``n`` aliases similar to ``name`` for typo suggestions.

    A name that only lacks its ``-4bit`` ending gets that alias first: by
    spelling alone ``qwen3.5-4b`` is closer to ``qwen3.5-9b-4bit`` and to the
    larger builds of the same model. The rest comes from ``_similar_in_family``.
    """
    completed = f"{name.strip().lower()}-4bit"
    similar = _similar_in_family(name, n, cutoff)
    if completed in _load() and draft_only_conflict(completed) is None:
        similar = [completed, *(alias for alias in similar if alias != completed)]
    return similar[:n]


def _similar_in_family(name: str, n: int, cutoff: float) -> list[str]:
    """Order the aliases of ``name``'s family by closeness of spelling.

    Family-aware in two passes:
    1. **Strict family match** — uses ``_family_prefix`` (drops trailing
       size/quant tokens). Keeps the wrong-family bait-and-switch (typing
       ``deepseek-v4-27b`` and being told ``deepseek-r1-32b-4bit``) from
       happening, and prevents legitimate single-segment HuggingFace IDs
       like ``gpt2`` or ``bert-base-uncased`` from spuriously matching.
    2. **Letter-only prefix fallback** — if step 1 finds nothing, retry
       using the ``[a-z]+`` prefix (e.g. ``gemma4-27b`` → ``gemma``). The
       cutoff is dropped here because we already filtered by family
       overlap; difflib just orders by closeness within the family.

    Returns ``[]`` only when neither pass finds anything in the same
    letter family — at which point the caller should show a curated
    "popular models" fallback rather than leave the user empty-handed.
    """
    aliases = [a for a in _load() if draft_only_conflict(a) is None]

    # Pass 1: strict family prefix.
    fam = _family_prefix(name)
    same_fam: list[str] = []
    if fam:
        if "-" in fam:
            same_fam = [a for a in aliases if a.startswith(fam + "-") or a == fam]
        elif len(fam) >= 3:
            same_fam = [a for a in aliases if a.startswith(fam)]
        if same_fam and same_fam != [fam]:
            # If we found candidates in the same strict family, trust the
            # cutoff — even if it filters everything out. The cutoff
            # rejecting ``gpt2`` against ``gpt-oss-20b-mxfp4-q8`` is the
            # legitimate-HF-ID guarantee at work; the letter-only
            # fallback below would override that and is wrong here.
            return difflib.get_close_matches(name, same_fam, n=n, cutoff=cutoff)
        # If the strict pass found ONLY the bare-prefix alias itself
        # (e.g. user typed ``gemma4-26b``, fam stripped to ``gemma4``
        # which is the new short alias), fall through to the letter-only
        # pass below so the size-qualified variants surface instead of
        # bait-and-switching the user onto the bare default.

    # Pass 2: letter-only prefix fallback. Gated to inputs where the
    # strict family parser *had to strip something* (signal that the user
    # typed a name following our size/quant naming convention) — handles
    # ``gemma4-27b`` (fam stripped to ``gemma4``, no exact match) and
    # ``mistral24b`` (fam stripped to empty by the trailing ``-b``-ish
    # token). Untouched inputs like ``gpt2``, ``bert-base-uncased`` or
    # ``qwen-coder`` skip this fallback so legit single-segment HF repo
    # IDs aren't bait-and-switched.
    if fam == name:
        return []
    letter_fam = _letters_only_prefix(name)
    if len(letter_fam) < 3:
        return []
    same_letter_fam = [a for a in aliases if _letters_only_prefix(a) == letter_fam]
    if not same_letter_fam:
        return []
    # Within a family, order by similarity to the typed name. No cutoff —
    # any same-letter-family alias is a sane suggestion.
    ranked = sorted(
        same_letter_fam,
        key=lambda a: difflib.SequenceMatcher(None, name, a).ratio(),
        reverse=True,
    )
    return ranked[:n]


# Curated "what should a brand-new user try" list. Surfaced when the user
# typed a name we couldn't match to anything (or even fuzzy-match within a
# family). Hand-picked rather than auto-generated so it always leads with
# the small/fast tier and one well-known representative per category —
# auto-generation would spit out alphabetic noise like ``bonsai-*`` first.
POPULAR_ALIASES: tuple[str, ...] = (
    "qwen3.5-4b-4bit",  # default smoke / small
    "qwen3.5-9b-4bit",  # mid-size general
    "qwen3.6-27b-4bit",  # latest hybrid family
    "qwen3-coder-30b-4bit",  # coding
    "gemma-4-12b-qat-4bit",  # gemma family rep (12B QAT 4-bit)
    "gpt-oss-20b",  # 0.10.0: OpenAI open-weights harmony family
    "llama3-3b-4bit",  # tiny llama
    "mistral-24b-4bit",  # mistral
    "deepseek-r1-32b-4bit",  # reasoning
)
