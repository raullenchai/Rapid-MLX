# SPDX-License-Identifier: Apache-2.0
"""Fail-closed MongrelKV integration for Rapid-MLX.

Consumes the canonical ``mongrelkv`` and ``mongrelkv-mlx`` packages directly
(zero duplicated wire codec or MLX hydration code) to hydrate verified
``.mkkv`` v1/v2, ``MHSP`` v1/v2 (Qwen4), and ``CHSP`` v1/v2 (Cascade 3 /
Nemotron-H) pages into Rapid-MLX's MLX prompt caches while strictly isolating
RAM/radix/paged/disk prefix caches and HTTP response caches.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import errno
import hashlib
import os
from pathlib import Path
import stat
from typing import Any

import numpy as np
from fastapi import HTTPException

try:
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

    HAS_MLX = True
except ImportError:
    mx = None  # type: ignore[assignment]
    ArraysCache = None  # type: ignore[assignment,misc]
    CacheList = None  # type: ignore[assignment,misc]
    KVCache = None  # type: ignore[assignment,misc]
    RotatingKVCache = None  # type: ignore[assignment,misc]
    HAS_MLX = False

from .api.models import MongrelKVRequestOptions

try:
    from mongrelkv import (
        CHSP_MAGIC,
        HYBRID_ENVELOPE_BYTES,
        HYBRID_FLAG_RECURRENT_QUANT_BF16,
        HYBRID_FLAG_RECURRENT_QUANT_INT8_G32,
        HYBRID_STATE_PAGE_VERSION_V1,
        HYBRID_STATE_PAGE_VERSION_V2,
        MHSP_INDEXER_RING_ENTRIES,
        MHSP_LAYER_TYPE_GDN,
        MHSP_LAYER_TYPE_MTP,
        MHSP_LAYER_TYPE_QSA,
        MHSP_MAGIC,
        MHSP_PRESENCE_CONV,
        MHSP_PRESENCE_GDN,
        MHSP_PRESENCE_INDEXER,
        MHSP_PRESENCE_KV,
        SCOPE_LAYERS,
        CascadeAttnLayer,
        CascadeHeader,
        CascadeKvType,
        CascadeMambaLayer,
        CascadeStatePage,
        HybridEnvelope,
        HybridRecurrentQuant,
        KvQuantKind,
        LoadedMongrelKVPage,
        MongrelKVCompatibilityError,
        MongrelKVError,
        MongrelKVPage,
        MongrelKVValidationError,
        Qwen4GdnState,
        Qwen4Header,
        Qwen4IndexerState,
        Qwen4KvType,
        Qwen4LayerRow,
        Qwen4LayerState,
        Qwen4StatePage,
        compute_mongrelkv_cache_key,
        decode_hybrid_kv_tensor,
        encode_chsp,
        encode_hybrid_kv_tensor,
        encode_mhsp,
        encode_mkkv_v1,
        encode_mkkv_v2,
        extract_chat_system_prompt,
        load_mongrelkv_page,
        rebase_partial_rope_keys,
        verify_effective_system_prompt,
        verify_local_model_base_fingerprint,
    )
    if HAS_MLX:
        try:
            from mongrelkv_mlx.hydrate import (
                MongrelKVHydrationResult,
                _infer_layer_rope_params,
                prepare_and_hydrate_prompt_cache,
            )
        except ImportError:
            from mongrelkv_mlx import (
                MongrelKVHydrationResult,
                prepare_and_hydrate_prompt_cache,
            )
            _infer_layer_rope_params = None
        HAS_MONGRELKV = True
    else:
        MongrelKVHydrationResult = Any
        _infer_layer_rope_params = None
        prepare_and_hydrate_prompt_cache = None
        HAS_MONGRELKV = False
except ImportError:
    HAS_MONGRELKV = False
    CHSP_MAGIC = b"CHSP"
    HYBRID_ENVELOPE_BYTES = 152
    HYBRID_FLAG_RECURRENT_QUANT_BF16 = 0x0004
    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 = 0x0002
    HYBRID_STATE_PAGE_VERSION_V1 = 1
    HYBRID_STATE_PAGE_VERSION_V2 = 2
    MHSP_INDEXER_RING_ENTRIES = 64
    MHSP_LAYER_TYPE_GDN = 1
    MHSP_LAYER_TYPE_MTP = 3
    MHSP_LAYER_TYPE_QSA = 2
    MHSP_MAGIC = b"MHSP"
    MHSP_PRESENCE_CONV = 0x08
    MHSP_PRESENCE_GDN = 0x04
    MHSP_PRESENCE_INDEXER = 0x02
    MHSP_PRESENCE_KV = 0x01
    SCOPE_LAYERS = {}
    CascadeAttnLayer = None
    CascadeHeader = None
    CascadeKvType = None
    CascadeMambaLayer = None
    CascadeStatePage = None
    HybridEnvelope = None
    HybridRecurrentQuant = None
    KvQuantKind = None
    LoadedMongrelKVPage = None
    MongrelKVCompatibilityError = ValueError
    MongrelKVError = ValueError
    MongrelKVPage = None
    MongrelKVValidationError = ValueError
    Qwen4GdnState = None
    Qwen4Header = None
    Qwen4IndexerState = None
    Qwen4KvType = None
    Qwen4LayerRow = None
    Qwen4LayerState = None
    Qwen4StatePage = None
    compute_mongrelkv_cache_key = None
    decode_hybrid_kv_tensor = None
    encode_chsp = None
    encode_hybrid_kv_tensor = None
    encode_mhsp = None
    encode_mkkv_v1 = None
    encode_mkkv_v2 = None
    extract_chat_system_prompt = None
    load_mongrelkv_page = None
    rebase_partial_rope_keys = None
    verify_effective_system_prompt = None
    verify_local_model_base_fingerprint = None
    MongrelKVHydrationResult = Any
    _infer_layer_rope_params = None
    prepare_and_hydrate_prompt_cache = None

MONGRELKV_SALT_PREFIX = "mongrelkv:"
STANDARD_SALT_PREFIX = "standard:"
MAX_HMAC_KEY_BYTES = 4096
_DISABLED_EFFORTS = frozenset({"none", "off"})
_DISABLED_THINKING_MODES = frozenset({"disabled", "off", "none"})
_BUDGET_KEYS = (
    "reasoning_max_tokens",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "thinking_budget",
    "thinking_token_budget",
    "thinking_budget_tokens",
    "max_thinking_tokens",
    "budget_tokens",
)


def load_hmac_key_file(path: str | Path) -> bytes:
    """Load an HMAC key from a regular owner-only (0600) file <= 4096 bytes (fail closed)."""
    p = Path(path)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing symlinked HMAC key file: {p}") from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            raise ValueError(f"HMAC key file is not a regular file: {p}") from exc
        raise ValueError(f"Cannot open HMAC key file {p}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"HMAC key file is not a regular file: {p}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ValueError(f"HMAC key file must be owned by the current user: {p}")
        if (st.st_mode & 0o077) != 0:
            raise ValueError(
                f"HMAC key file must have owner-only permissions (0600): {p}"
            )
        if st.st_size > MAX_HMAC_KEY_BYTES:
            raise ValueError(
                f"HMAC key file size {st.st_size} exceeds {MAX_HMAC_KEY_BYTES}-byte limit"
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(MAX_HMAC_KEY_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > MAX_HMAC_KEY_BYTES:
        raise ValueError(
            f"HMAC key file exceeded {MAX_HMAC_KEY_BYTES}-byte limit during read"
        )
    key = data.strip(b" \t\r\n")
    if not key:
        raise ValueError(f"HMAC key file is empty: {p}")
    return key


def resolve_mongrel_kv_hmac_key(
    *, key_str: str | None = None, key_file: str | Path | None = None
) -> bytes | None:
    """Resolve optional CLI HMAC key from `--mongrel-kv-hmac-key-file` (preferred) or `--mongrel-kv-hmac-key`."""
    has_str = isinstance(key_str, str) and bool(key_str)
    has_file = key_file is not None and bool(str(key_file).strip())
    if has_str and has_file:
        raise ValueError(
            "Specify at most one of --mongrel-kv-hmac-key-file or --mongrel-kv-hmac-key"
        )
    if has_file:
        assert key_file is not None
        return load_hmac_key_file(key_file)
    if has_str:
        assert key_str is not None
        return key_str.encode("utf-8")
    return None


@dataclass(frozen=True)
class MongrelKVCapabilities:
    """Dynamic MongrelKV + Hybrid capability descriptor for a loaded MLX model."""

    arch_family: str
    model_type: str
    supports_mkkv: bool
    supports_mhsp: bool
    supports_chsp: bool
    supports_inject: bool
    supports_extract: bool
    is_looped: bool
    concrete_layers: int
    global_layers: tuple[int, ...] = ()
    swa_layers: tuple[int, ...] = ()
    gdn_layers: tuple[int, ...] = ()
    mamba2_layers: tuple[int, ...] = ()
    ple_layer_index: int | None = None
    supported_mkkv_scopes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_family": self.arch_family,
            "model_type": self.model_type,
            "supports_mkkv": self.supports_mkkv,
            "supports_mhsp": self.supports_mhsp,
            "supports_chsp": self.supports_chsp,
            "supports_inject": self.supports_inject,
            "supports_extract": self.supports_extract,
            "is_looped": self.is_looped,
            "concrete_layers": self.concrete_layers,
            "global_layers": list(self.global_layers),
            "swa_layers": list(self.swa_layers),
            "gdn_layers": list(self.gdn_layers),
            "mamba2_layers": list(self.mamba2_layers),
            "ple_layer_index": self.ple_layer_index,
            "supported_mkkv_scopes": list(self.supported_mkkv_scopes),
        }


@dataclass(frozen=True)
class PreparedMongrelKVInjection:
    """Verified, immutable MongrelKV injection payload attached to a Rapid-MLX Request."""

    loaded: Any
    pos_offset: int
    captured_token_origin: int
    cache_salt: str
    page_ref: str
    tenant_id: str | None = None

    @property
    def page(self) -> Any:
        return self.loaded.page

    @property
    def page_sha256(self) -> str:
        return str(self.loaded.sha256)

    @property
    def injected_tokens(self) -> int:
        return prepared_mongrel_kv_injected_tokens(self)


def prepared_mongrel_kv_injected_tokens(prepared: Any) -> int:
    """Return the number of KV prefix tokens contributed by a prepared MongrelKV page."""
    if prepared is None:
        return 0
    page = getattr(prepared, "page", None)
    if page is None:
        return 0
    n_tokens = getattr(page, "n_tokens", None)
    if isinstance(n_tokens, int) and n_tokens > 0:
        return n_tokens
    env = getattr(page, "envelope", None)
    n_pos = getattr(env, "n_pos", None)
    if isinstance(n_pos, int) and n_pos > 0:
        return n_pos
    return 0


def escape_untrusted_cache_salt(cache_salt: str | None) -> str | None:
    """Escape caller-supplied cache salts starting with the MongrelKV namespace prefix."""
    if cache_salt is None:
        return None
    if cache_salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_PREFIX}{cache_salt}"
    return cache_salt


def has_mongrel_kv_fields(request: Any) -> bool:
    """Fast O(1) check so standard non-MongrelKV requests incur zero overhead."""
    return (
        getattr(request, "mongrel_kv", None) is not None
        or getattr(request, "mongrel_kv_page", None) is not None
        or getattr(request, "mongrel_kv_pos_offset", None) is not None
    )


def normalize_mongrel_kv_request(
    mongrel_kv: MongrelKVRequestOptions | Mapping[str, Any] | None,
    mongrel_kv_page: str | None = None,
    mongrel_kv_pos_offset: int | None = None,
) -> MongrelKVRequestOptions | None:
    """Normalize structured and flat request fields, rejecting contradictions fail-closed."""
    if mongrel_kv is None and mongrel_kv_page is None and mongrel_kv_pos_offset is None:
        return None

    if mongrel_kv is not None:
        opts = (
            mongrel_kv
            if isinstance(mongrel_kv, MongrelKVRequestOptions)
            else MongrelKVRequestOptions.model_validate(mongrel_kv)
        )
        if mongrel_kv_page is not None and mongrel_kv_page != opts.page:
            raise HTTPException(
                status_code=400,
                detail="mongrel_kv_page conflicts with mongrel_kv.page",
            )
        if (
            mongrel_kv_pos_offset is not None
            and mongrel_kv_pos_offset != opts.pos_offset
        ):
            raise HTTPException(
                status_code=400,
                detail="mongrel_kv_pos_offset conflicts with mongrel_kv.pos_offset",
            )
        return opts

    if mongrel_kv_page is None:
        raise HTTPException(
            status_code=400,
            detail="mongrel_kv_pos_offset requires mongrel_kv or mongrel_kv_page",
        )
    return MongrelKVRequestOptions(
        page=mongrel_kv_page,
        pos_offset=0 if mongrel_kv_pos_offset is None else mongrel_kv_pos_offset,
    )


def enforce_mongrel_kv_thinking_disabled(
    request: Any,
    *,
    enable_thinking: bool | None = None,
    chat_template_kwargs: Any = None,
    thinking_type: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_max_tokens: int | None = None,
) -> None:
    """Fail closed with HTTP 400 on ANY client thinking/reasoning/effort/budget control."""

    def _get(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, Mapping):
            return obj.get(key)
        val = getattr(obj, key, None)
        if val is None:
            extra = getattr(obj, "model_extra", None)
            if isinstance(extra, Mapping):
                val = extra.get(key)
        return val

    for et_val in (_get(request, "enable_thinking"), enable_thinking):
        if et_val is not None and et_val is not False:
            raise HTTPException(
                status_code=400,
                detail="MongrelKV pages require enable_thinking=false",
            )
    if _get(request, "preserve_thinking") not in (None, False):
        raise HTTPException(
            status_code=400,
            detail="MongrelKV pages require preserve_thinking=false",
        )
    tm_val = _get(request, "thinking_mode")
    if tm_val is not None and tm_val is not False:
        if (
            not isinstance(tm_val, str)
            or tm_val.strip().lower() not in _DISABLED_THINKING_MODES
        ):
            raise HTTPException(
                status_code=400,
                detail=f"MongrelKV pages require thinking_mode disabled (got {tm_val!r})",
            )

    for ctk_src in (
        _get(request, "chat_template_kwargs"),
        chat_template_kwargs,
    ):
        if ctk_src is None:
            continue
        if not isinstance(ctk_src, Mapping):
            raise HTTPException(
                status_code=400,
                detail="chat_template_kwargs must be a JSON object when using MongrelKV",
            )
        if "enable_thinking" in ctk_src:
            ct_val = ctk_src.get("enable_thinking")
            if ct_val is not None and ct_val is not False:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require enable_thinking=false",
                )
        if ctk_src.get("preserve_thinking") not in (None, False):
            raise HTTPException(
                status_code=400,
                detail="MongrelKV pages require chat_template_kwargs.preserve_thinking=false",
            )
        ct_tm = ctk_src.get("thinking_mode")
        if ct_tm is not None and ct_tm is not False:
            if (
                not isinstance(ct_tm, str)
                or ct_tm.strip().lower() not in _DISABLED_THINKING_MODES
            ):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require chat_template_kwargs.thinking_mode disabled",
                )
        for eff_key in ("reasoning_effort", "effort", "effort_name"):
            if eff_key in ctk_src and ctk_src.get(eff_key) is not None:
                ct_eff = ctk_src.get(eff_key)
                if not isinstance(ct_eff, str) or ct_eff.strip().lower() not in _DISABLED_EFFORTS:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "MongrelKV pages require reasoning/thinking disabled "
                            f"(got chat_template_kwargs.{eff_key}={ct_eff!r})"
                        ),
                    )
        for bkey in _BUDGET_KEYS:
            if ctk_src.get(bkey) is not None:
                raise HTTPException(
                    status_code=400,
                    detail=f"MongrelKV pages cannot be combined with chat_template_kwargs.{bkey}",
                )
        ct_thinking = ctk_src.get("thinking")
        if ct_thinking is not None and ct_thinking is not False:
            if isinstance(ct_thinking, Mapping):
                tt = ct_thinking.get("type")
                if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                    raise HTTPException(
                        status_code=400,
                        detail="MongrelKV pages require chat_template_kwargs.thinking disabled",
                    )
                if ct_thinking.get("budget_tokens") is not None:
                    raise HTTPException(
                        status_code=400,
                        detail="MongrelKV pages cannot be combined with chat_template_kwargs.thinking.budget_tokens",
                    )
            else:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require chat_template_kwargs.thinking disabled",
                )
        ct_reasoning = ctk_src.get("reasoning")
        if ct_reasoning is not None and ct_reasoning is not False:
            if isinstance(ct_reasoning, Mapping):
                if (
                    not ct_reasoning
                    or ct_reasoning.get("enabled") not in (None, False)
                    or ct_reasoning.get("max_tokens") is not None
                    or ct_reasoning.get("budget_tokens") is not None
                    or (
                        ct_reasoning.get("effort") is not None
                        and (
                            not isinstance(ct_reasoning.get("effort"), str)
                            or ct_reasoning.get("effort").strip().lower()
                            not in _DISABLED_EFFORTS
                        )
                    )
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="MongrelKV pages require chat_template_kwargs.reasoning disabled",
                    )
            else:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require chat_template_kwargs.reasoning disabled",
                )
        ct_oc = ctk_src.get("output_config")
        if isinstance(ct_oc, Mapping):
            oc_eff = ct_oc.get("effort")
            if oc_eff is not None and (
                not isinstance(oc_eff, str)
                or oc_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require chat_template_kwargs.output_config.effort disabled",
                )
            if ct_oc.get("budget_tokens") is not None:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages cannot be combined with chat_template_kwargs.output_config.budget_tokens",
                )
            oc_th = ct_oc.get("thinking")
            if oc_th is not None and oc_th is not False:
                if (
                    not isinstance(oc_th, Mapping)
                    or str(oc_th.get("type", "")).strip().lower() != "disabled"
                    or oc_th.get("budget_tokens") is not None
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="MongrelKV pages require chat_template_kwargs.output_config.thinking disabled",
                    )

    for eff_val in (
        _get(request, "reasoning_effort"),
        _get(request, "effort"),
        _get(request, "effort_name"),
        reasoning_effort,
    ):
        if eff_val is not None:
            if not isinstance(eff_val, str) or eff_val.strip().lower() not in _DISABLED_EFFORTS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "MongrelKV pages require reasoning/thinking disabled "
                        f"(got reasoning_effort/effort={eff_val!r})"
                    ),
                )

    for bkey in _BUDGET_KEYS:
        if _get(request, bkey) is not None:
            raise HTTPException(
                status_code=400,
                detail=f"MongrelKV pages cannot be combined with {bkey}",
            )
    if reasoning_max_tokens is not None:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV pages cannot be combined with reasoning_max_tokens",
        )

    req_thinking_obj = _get(request, "thinking")
    if req_thinking_obj is not None and req_thinking_obj is not False:
        if isinstance(req_thinking_obj, Mapping):
            tt = req_thinking_obj.get("type")
            if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                raise HTTPException(
                    status_code=400,
                    detail=f"MongrelKV pages require thinking disabled (got thinking={req_thinking_obj!r})",
                )
            if req_thinking_obj.get("budget_tokens") is not None:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages cannot be combined with thinking.budget_tokens",
                )
        else:
            tt = getattr(req_thinking_obj, "type", None)
            if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                raise HTTPException(
                    status_code=400,
                    detail=f"MongrelKV pages require thinking disabled (got thinking.type={tt!r})",
                )
            if getattr(req_thinking_obj, "budget_tokens", None) is not None:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages cannot be combined with thinking.budget_tokens",
                )
    if thinking_type is not None and str(thinking_type).strip().lower() != "disabled":
        raise HTTPException(
            status_code=400,
            detail=f"MongrelKV pages require thinking disabled (got thinking.type={thinking_type!r})",
        )

    req_reasoning = _get(request, "reasoning")
    if req_reasoning is not None and req_reasoning is not False:
        if isinstance(req_reasoning, Mapping):
            if not req_reasoning:
                raise HTTPException(
                    status_code=400,
                    detail="Empty reasoning object is forbidden with MongrelKV pages",
                )
            if req_reasoning.get("enabled") not in (None, False):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require reasoning.enabled=false",
                )
            r_eff = req_reasoning.get("effort")
            if r_eff is not None and (
                not isinstance(r_eff, str)
                or r_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"MongrelKV pages require reasoning disabled (got reasoning.effort={r_eff!r})",
                )
            if (
                req_reasoning.get("max_tokens") is not None
                or req_reasoning.get("budget_tokens") is not None
            ):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages cannot be combined with reasoning token budgets",
                )
        else:
            raise HTTPException(
                status_code=400,
                detail="MongrelKV pages require reasoning disabled",
            )

    output_cfg = _get(request, "output_config")
    if output_cfg is not None:
        oc_eff = (
            output_cfg.get("effort")
            if isinstance(output_cfg, Mapping)
            else getattr(output_cfg, "effort", None)
        )
        if oc_eff is not None and (
            not isinstance(oc_eff, str)
            or oc_eff.strip().lower() not in _DISABLED_EFFORTS
        ):
            raise HTTPException(
                status_code=400,
                detail=f"MongrelKV pages require output_config.effort disabled (got {oc_eff!r})",
            )
        oc_budget = (
            output_cfg.get("budget_tokens")
            if isinstance(output_cfg, Mapping)
            else getattr(output_cfg, "budget_tokens", None)
        )
        if oc_budget is not None:
            raise HTTPException(
                status_code=400,
                detail="MongrelKV pages cannot be combined with output_config.budget_tokens",
            )
        oc_th = (
            output_cfg.get("thinking")
            if isinstance(output_cfg, Mapping)
            else getattr(output_cfg, "thinking", None)
        )
        if oc_th is not None and oc_th is not False:
            oc_th_type = (
                oc_th.get("type")
                if isinstance(oc_th, Mapping)
                else getattr(oc_th, "type", None)
            )
            oc_th_budget = (
                oc_th.get("budget_tokens")
                if isinstance(oc_th, Mapping)
                else getattr(oc_th, "budget_tokens", None)
            )
            if (
                not isinstance(oc_th_type, str)
                or oc_th_type.strip().lower() != "disabled"
                or oc_th_budget is not None
            ):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require output_config.thinking disabled",
                )


def extract_anthropic_system_prompt(system: Any) -> str | None:
    """Extract canonical plain-text system prompt from Anthropic Messages ``system``.

    Fails closed on any non-text or malformed block so non-text payloads cannot
    smuggle past ``system_prompt_sha256`` verification.
    """
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for item in system:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") != "text" or not isinstance(item.get("text"), str):
                    raise HTTPException(
                        status_code=400,
                        detail="Unsupported non-text Anthropic system block for MongrelKV verification",
                    )
                parts.append(item["text"])
            else:
                if getattr(item, "type", None) != "text" or not isinstance(
                    getattr(item, "text", None), str
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="Malformed or non-text Anthropic system block for MongrelKV verification",
                    )
                parts.append(item.text)
        return "\n".join(parts)
    raise HTTPException(
        status_code=400,
        detail="Unsupported Anthropic system prompt shape for MongrelKV verification",
    )


_MEDIA_BLOCK_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "video",
        "video_url",
        "input_video",
        "audio",
        "audio_url",
        "input_audio",
        "document",
        "file",
    }
)


def _content_contains_media(content: Any) -> bool:
    if content is None or isinstance(content, str):
        return False
    if isinstance(content, Mapping):
        block_type = content.get("type")
        if isinstance(block_type, str) and block_type.lower() in _MEDIA_BLOCK_TYPES:
            return True
        for key in ("image_url", "video_url", "input_audio", "image", "video", "audio"):
            if content.get(key) is not None:
                return True
        nested = content.get("content")
        return _content_contains_media(nested) if nested is not None else False
    if isinstance(content, (list, tuple)):
        return any(_content_contains_media(item) for item in content)
    block_type = getattr(content, "type", None)
    if isinstance(block_type, str) and block_type.lower() in _MEDIA_BLOCK_TYPES:
        return True
    for attr in ("image_url", "video_url", "input_audio", "image", "video", "audio"):
        if getattr(content, attr, None) is not None:
            return True
    nested = getattr(content, "content", None)
    return _content_contains_media(nested) if nested is not None else False


def messages_contain_multimodal_media(messages: Sequence[Any] | None) -> bool:
    """Return True if any OpenAI or Anthropic message carries multimodal media."""
    if not messages:
        return False
    for msg in messages:
        if isinstance(msg, Mapping):
            for key in ("images", "videos", "audios"):
                if msg.get(key):
                    return True
            if _content_contains_media(msg.get("content")):
                return True
        else:
            for attr in ("images", "videos", "audios"):
                if getattr(msg, attr, None):
                    return True
            if _content_contains_media(getattr(msg, "content", None)):
                return True
    return False


def validate_chat_system_messages(messages: Sequence[Any] | None) -> None:
    """Fail closed if any OpenAI system/developer message contains non-text parts."""
    if not messages:
        return
    for msg in messages:
        role = (
            msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
        )
        if role not in ("system", "developer"):
            continue
        content = (
            msg.get("content")
            if isinstance(msg, Mapping)
            else getattr(msg, "content", None)
        )
        if content is None or isinstance(content, str):
            continue
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    continue
                if isinstance(part, Mapping):
                    if part.get("type") not in ("text", "input_text") or not isinstance(
                        part.get("text"), str
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail="Unsupported non-text system message content block for MongrelKV verification",
                        )
                else:
                    if getattr(part, "type", None) not in (
                        "text",
                        "input_text",
                    ) or not isinstance(getattr(part, "text", None), str):
                        raise HTTPException(
                            status_code=400,
                            detail="Unsupported non-text system message content block for MongrelKV verification",
                        )
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported system message content shape for MongrelKV verification",
            )


def extract_effective_chat_system_prompt(messages: Sequence[Any] | None) -> str:
    """Extract canonical chat system+developer prompt text (fail closed on non-text blocks)."""
    if not messages:
        return ""
    parts: list[str] = []
    for msg in messages:
        role = (
            msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
        )
        if role not in ("system", "developer"):
            continue
        content = (
            msg.get("content")
            if isinstance(msg, Mapping)
            else getattr(msg, "content", None)
        )
        if content is None:
            parts.append("")
        elif isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            frags: list[str] = []
            for part in content:
                if isinstance(part, str):
                    frags.append(part)
                elif isinstance(part, Mapping):
                    if part.get("type") not in ("text", "input_text") or not isinstance(
                        part.get("text"), str
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail="Unsupported non-text system message content block for MongrelKV verification",
                        )
                    frags.append(part["text"])
                else:
                    if getattr(part, "type", None) not in (
                        "text",
                        "input_text",
                    ) or not isinstance(getattr(part, "text", None), str):
                        raise HTTPException(
                            status_code=400,
                            detail="Unsupported non-text system message content block for MongrelKV verification",
                        )
                    frags.append(part.text)
            parts.append("".join(frags))
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported system message content shape for MongrelKV verification",
            )
    return "\n".join(parts)


def reject_unsupported_mongrel_kv_fields(
    payload: Any, *, endpoint: str = "/v1/responses"
) -> None:
    """Fail closed when MongrelKV fields are passed to an unsupported endpoint."""
    extra = getattr(payload, "model_extra", None)
    for key in (
        "mongrel_kv",
        "mongrel_kv_page",
        "mongrel_kv_pages",
        "mongrel_kv_pos_offset",
    ):
        val = (
            payload.get(key)
            if isinstance(payload, Mapping)
            else getattr(payload, key, None)
        )
        if val is None and isinstance(extra, Mapping):
            val = extra.get(key)
        if val is not None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"MongrelKV injection is not supported on {endpoint}; "
                    "use /v1/chat/completions, /v1/completions, or /v1/messages"
                ),
            )


def _extract_captured_token_origin(loaded: Any) -> int:
    manifest = getattr(loaded, "manifest", None)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("captured_token_origin") is None
    ):
        return 0
    origin = manifest["captured_token_origin"]
    if isinstance(origin, bool) or not isinstance(origin, int) or origin < 0:
        raise MongrelKVCompatibilityError(
            f"manifest.captured_token_origin must be a non-negative integer, got {origin!r}"
        )
    return origin


def _resolve_model_layers(model: Any) -> Sequence[Any] | None:
    layers = getattr(model, "layers", None)
    if layers is not None:
        return layers
    for attr in ("model", "backbone"):
        sub = getattr(model, attr, None)
        if sub is None:
            continue
        sub_layers = getattr(sub, "layers", None)
        if sub_layers is not None:
            return sub_layers
        lm = getattr(sub, "language_model", None)
        if lm is not None:
            lm_layers = getattr(lm, "layers", None)
            if lm_layers is not None:
                return lm_layers
    return None


def _infer_model_dtype_name_pure(model: Any) -> str:
    """Read weight dtype metadata without triggering any MLX array op or Metal eval."""
    if model is None:
        return "float32"
    candidates = []
    for attr in ("model", "backbone"):
        sub = getattr(model, attr, None)
        if sub is not None:
            candidates.append(sub)
            lm = getattr(sub, "language_model", None)
            if lm is not None:
                candidates.append(lm)
    candidates.append(model)
    for obj in candidates:
        for emb_name in ("embed_tokens", "embeddings"):
            emb = getattr(obj, emb_name, None)
            w = getattr(emb, "weight", None)
            dt = getattr(w, "dtype", None)
            if dt is not None:
                s = str(dt)
                if "float16" in s and "bfloat16" not in s:
                    return "float16"
                if "bfloat16" in s:
                    return "bfloat16"
                if "float32" in s:
                    return "float32"
        norm = getattr(obj, "norm", None) or getattr(obj, "norm_f", None)
        w = getattr(norm, "weight", None)
        dt = getattr(w, "dtype", None)
        if dt is not None:
            s = str(dt)
            if "float16" in s and "bfloat16" not in s:
                return "float16"
            if "bfloat16" in s:
                return "bfloat16"
            if "float32" in s:
                return "float32"
    return "float32"


def _check_finite_numpy(arr: np.ndarray, *, target_dtype: str = "float32") -> None:
    if not bool(np.all(np.isfinite(arr))):
        raise MongrelKVCompatibilityError("MongrelKV tensor contains non-finite value")
    if arr.size == 0:
        return
    if target_dtype == "float16":
        if float(np.max(np.abs(arr))) > 65504.0:
            raise MongrelKVCompatibilityError(
                "Casting MongrelKV tensor to float16 would overflow to inf"
            )
    elif target_dtype == "bfloat16":
        if float(np.max(np.abs(arr))) > 3.38953139e38:
            raise MongrelKVCompatibilityError(
                "Casting MongrelKV tensor to bfloat16 would overflow to inf"
            )


def _resolve_rapid_layer_rope_params(
    model: Any,
    layer_idx: int,
    head_dim: int,
    *,
    allow_mlx_inspect: bool = True,
) -> tuple[int, float, str, float]:
    """Resolve ``(rope_dim, rope_base, rope_type, factor)`` with flat/nested rope_scaling.

    When ``allow_mlx_inspect=False`` (route pre-flight on the asyncio event loop),
    inspects only Python attributes and config dicts — never touches MLX arrays
    or Metal streams.
    """
    layers = _resolve_model_layers(model)
    if layers is None or layer_idx >= len(layers):
        raise MongrelKVCompatibilityError(
            f"Cannot resolve RoPE parameters for layer {layer_idx}"
        )
    layer = layers[layer_idx]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if attn is None:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} has no attention module for RoPE rebasing"
        )
    cfg = getattr(attn, "config", None) or getattr(model, "args", None)
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(cfg, "model_type", "")
        or ""
    ).lower()
    if model_type in ("nemotron_h", "nemotron_h_puzzle", "nemotron_h_omni"):
        return 0, 10000.0, "none", 1.0
    if (
        getattr(attn, "k_norm_after_rope", False)
        or getattr(attn, "has_k_norm_after_rope", False)
        or (cfg is not None and getattr(cfg, "has_k_norm_after_rope", False))
    ):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} applies K-norm after RoPE; non-zero RoPE delta is unsupported"
        )
    rope = getattr(attn, "rope", None)
    if rope is None:
        return 0, 10000.0, "none", 1.0

    is_sliding = getattr(attn, "is_sliding", False)
    key = "sliding_attention" if is_sliding else "full_attention"
    rp: dict[str, Any] | None = None
    if cfg is not None:
        for attr_name in ("rope_parameters", "rope_scaling"):
            raw_rp = getattr(cfg, attr_name, None)
            if not isinstance(raw_rp, dict):
                continue
            nested = raw_rp.get(key)
            if isinstance(nested, dict):
                rp = nested
                break
            if (
                "type" in raw_rp
                or "rope_type" in raw_rp
                or "rope_theta" in raw_rp
                or "partial_rotary_factor" in raw_rp
                or "factor" in raw_rp
            ):
                rp = raw_rp
                break

    if isinstance(rp, dict):
        rtype = str(rp.get("type") or rp.get("rope_type", "default")).lower()
        if (
            float(rp.get("ext_factor", 0.0)) != 0.0
            or float(rp.get("mscale", 1.0)) != 1.0
            or float(rp.get("mscale_all_dim", 1.0)) != 1.0
            or rp.get("beta_fast") is not None
            or rp.get("beta_slow") is not None
        ):
            raise MongrelKVCompatibilityError(
                f"Non-zero pos_offset is unsupported for YaRN/mscale RoPE on layer {layer_idx}"
            )
        if rtype not in ("default", "linear", "proportional"):
            raise MongrelKVCompatibilityError(
                f"Non-zero pos_offset is unsupported for RoPE type {rtype!r}"
            )
        raw_factor = rp.get("factor", 1.0)
        factor = float(raw_factor)
        if not np.isfinite(factor) or factor <= 0.0:
            raise MongrelKVCompatibilityError(
                f"Invalid RoPE scaling factor {raw_factor!r} on layer {layer_idx}"
            )
        if rtype == "default" and "factor" in rp and factor != 1.0:
            raise MongrelKVCompatibilityError(
                f"Unsupported RoPE factor {factor!r} for rope_type='default' on layer {layer_idx}"
            )
        raw_base = rp.get("rope_theta")
        if raw_base is None and cfg is not None:
            raw_base = getattr(cfg, "rope_theta", None)
        if raw_base is None:
            raw_base = getattr(rope, "base", 10000.0)
        base = float(raw_base)
        raw_prf = rp.get("partial_rotary_factor")
        if raw_prf is not None:
            r_dim = int(round(head_dim * float(raw_prf)))
        elif (
            cfg is not None and getattr(cfg, "partial_rotary_factor", None) is not None
        ):
            r_dim = int(round(head_dim * float(cfg.partial_rotary_factor)))
        elif getattr(rope, "dims", None) is not None:
            r_dim = int(rope.dims)
        else:
            r_dim = int(head_dim)
        if rtype == "proportional":
            return r_dim, base, "proportional", factor
        traditional = bool(
            getattr(rope, "traditional", getattr(cfg, "rope_traditional", False))
        )
        return (
            r_dim,
            base,
            "traditional" if traditional else "neox",
            factor if rtype == "linear" else 1.0,
        )

    if allow_mlx_inspect:
        return _infer_layer_rope_params(model, layer_idx, head_dim)

    rope_cls = type(rope).__name__
    if rope_cls == "RoPE":
        traditional = bool(getattr(rope, "traditional", False))
        base = float(getattr(rope, "base", 10000.0))
        scale = float(getattr(rope, "scale", 1.0))
        return (
            int(rope.dims),
            base,
            "traditional" if traditional else "neox",
            1.0 / scale if scale > 0 else 1.0,
        )
    if rope_cls == "ProportionalRoPE":
        dims = int(getattr(rope, "dims", head_dim))
        return dims, 1_000_000.0, "proportional", 1.0
    raise MongrelKVCompatibilityError(
        f"Non-zero pos_offset is unsupported for RoPE class {rope_cls!r}"
    )


def _check_runtime_compatibility(engine: Any) -> None:
    """Fail closed if live KV quantization or speculative decoding is active."""
    sched = None
    inner = getattr(engine, "_engine", None)
    if inner is not None:
        sched = getattr(inner, "scheduler", None)
        if sched is None and getattr(inner, "engine", None) is not None:
            sched = getattr(inner.engine, "scheduler", None)
    if sched is None:
        sched = getattr(engine, "scheduler", None)
    if sched is None:
        return
    if getattr(sched, "_live_kv_quant", None) is not None:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV injection is unsupported when live KV cache quantization is enabled",
        )
    scfg = getattr(sched, "config", None)
    spec_mode = getattr(scfg, "spec_decode", "none") if scfg is not None else "none"
    suffix_on = (
        bool(getattr(scfg, "enable_suffix_decoding", False))
        if scfg is not None
        else False
    )
    if (
        spec_mode not in (None, "none")
        or suffix_on
        or getattr(sched, "spec_decode_runtime_method", None) is not None
    ):
        raise HTTPException(
            status_code=400,
            detail="MongrelKV injection is unsupported when speculative decoding is enabled",
        )


def _rebase_mkkv_page_for_delta(
    model: Any,
    page: Any,
    *,
    delta_pos: int,
) -> Any:
    """Return a copy of an MKKV page with Keys rotated by ``delta_pos`` in FP64."""
    if delta_pos == 0:
        return page
    new_layers = []
    for layer in page.layers:
        r_dim, r_base, r_type, r_factor = _resolve_rapid_layer_rope_params(
            model, layer.layer_id, layer.head_dim, allow_mlx_inspect=True
        )
        k_rot = rebase_partial_rope_keys(
            layer.k,
            delta_pos=delta_pos,
            rope_dim=r_dim,
            rope_base=r_base,
            rope_type=r_type,
            factor=r_factor,
        )
        new_layers.append(replace(layer, k=k_rot))
    return replace(page, layers=tuple(new_layers))


def _classify_model_layer_for_mkkv(ml: Any) -> str:
    """Classify a model layer purely from Python attributes (no MLX ops)."""
    bt = getattr(ml, "block_type", None)
    if isinstance(bt, str):
        bt = bt.lower()
    if bt == "m":
        return "recurrent"
    if bt in ("*", "a"):
        return "full_attention"
    if bt in ("e", "-"):
        return "other"
    attn = getattr(ml, "self_attn", None)
    if attn is None:
        if (
            getattr(ml, "linear_attn", None) is not None
            or getattr(ml, "mamba", None) is not None
        ):
            return "recurrent"
        mixer = getattr(ml, "mixer", None)
        if (
            mixer is not None
            and not hasattr(mixer, "n_kv_heads")
            and not hasattr(mixer, "num_key_value_heads")
        ):
            return "recurrent"
        if mixer is None:
            return "other"
        attn = mixer
    ltype = getattr(ml, "layer_type", None)
    if ltype == "sliding_attention":
        return "sliding_attention"
    if ltype == "full_attention":
        return "full_attention"
    if getattr(attn, "is_sliding", False):
        return "sliding_attention"
    return "full_attention"


def _is_looped_model(model: Any) -> bool:
    """Return True if the model or its config declares looped/recurrent-depth execution."""
    candidates = [model]
    args = getattr(model, "args", None)
    if args is not None:
        candidates.append(args)
        for sub in ("text", "text_config"):
            nested = getattr(args, sub, None)
            if nested is not None:
                candidates.append(nested)
    for obj in candidates:
        for attr in ("is_looped", "looped"):
            if getattr(obj, attr, False) is True:
                return True
        for attr in ("loop_count", "num_loops", "recurrent_depth", "num_recurrent_steps"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True
        loop_obj = getattr(obj, "loop", None)
        if loop_obj is not None and getattr(loop_obj, "active", False) is True:
            return True
    return False


def _concrete_layer_count(model: Any, model_layers: Sequence[Any]) -> int:
    total = len(model_layers)
    inner = getattr(model, "model", None)
    first_shared = getattr(inner, "first_kv_shared_layer_idx", None)
    if isinstance(first_shared, int) and 0 < first_shared < total:
        return first_shared
    args = getattr(model, "args", None) or getattr(model, "config", None)
    if args is None and inner is not None:
        args = getattr(inner, "args", None) or getattr(inner, "config", None)
    text_args = getattr(args, "text", None) or getattr(args, "text_config", None) or args
    shared = getattr(text_args, "num_kv_shared_layers", 0) if text_args is not None else 0
    if isinstance(shared, int) and 0 < shared < total:
        return total - shared
    return total


def describe_rapid_mongrelkv_capabilities(model: Any) -> MongrelKVCapabilities:
    """Dynamically inspect a loaded MLX model's MongrelKV + Hybrid capabilities (zero MLX ops)."""
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(getattr(model, "args", None), "model_type", "")
        or ""
    )
    layers = _resolve_model_layers(model) if model is not None else None
    if not layers:
        return MongrelKVCapabilities(
            arch_family="unsupported",
            model_type=model_type,
            supports_mkkv=False,
            supports_mhsp=False,
            supports_chsp=False,
            supports_inject=False,
            supports_extract=False,
            is_looped=False,
            concrete_layers=0,
        )

    looped = _is_looped_model(model)
    concrete = _concrete_layer_count(model, layers)
    global_ids: list[int] = []
    swa_ids: list[int] = []
    gdn_ids: list[int] = []
    mamba_ids: list[int] = []
    ple_idx: int | None = None
    for i in range(concrete):
        ml = layers[i]
        bt = getattr(ml, "block_type", None)
        if isinstance(bt, str):
            bt = bt.lower()
        if bt == "m" or getattr(ml, "mamba", None) is not None:
            mamba_ids.append(i)
        elif getattr(ml, "layer_type", None) == "linear_attention" or getattr(ml, "linear_attn", None) is not None:
            gdn_ids.append(i)
        else:
            kind = _classify_model_layer_for_mkkv(ml)
            if kind == "full_attention":
                global_ids.append(i)
            elif kind == "sliding_attention":
                swa_ids.append(i)
            elif kind == "recurrent":
                mamba_ids.append(i)
        if getattr(ml, "ple", None) is not None and ple_idx is None:
            ple_idx = i

    g_tuple = tuple(global_ids)
    s_tuple = tuple(swa_ids)
    all_attn = tuple(sorted(global_ids + swa_ids))
    matched_scopes: list[str] = []
    if not looped and not gdn_ids and not mamba_ids and global_ids:
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            if tuple(scope_layers) == g_tuple:
                matched_scopes.append(scope_name)
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            st = tuple(scope_layers)
            if all_attn and st == all_attn and scope_name not in matched_scopes:
                matched_scopes.append(scope_name)

    if looped:
        arch = "looped_unsupported"
    elif gdn_ids and not mamba_ids and not swa_ids:
        arch = "qwen4_hybrid"
    elif mamba_ids and not gdn_ids and not swa_ids:
        arch = "nemotron_h_cascade"
    elif swa_ids and global_ids and not gdn_ids and not mamba_ids:
        arch = "gemma4"
    elif global_ids and not swa_ids and not gdn_ids and not mamba_ids:
        arch = "standard_transformer"
    else:
        arch = "unsupported"

    supports_mkkv = bool(not looped and matched_scopes)
    supports_mhsp = bool(not looped and arch == "qwen4_hybrid")
    supports_chsp = bool(not looped and arch == "nemotron_h_cascade")
    any_sup = supports_mkkv or supports_mhsp or supports_chsp

    return MongrelKVCapabilities(
        arch_family=arch,
        model_type=model_type,
        supports_mkkv=supports_mkkv,
        supports_mhsp=supports_mhsp,
        supports_chsp=supports_chsp,
        supports_inject=any_sup,
        supports_extract=any_sup,
        is_looped=looped,
        concrete_layers=concrete,
        global_layers=g_tuple,
        swa_layers=s_tuple,
        gdn_layers=tuple(gdn_ids),
        mamba2_layers=tuple(mamba_ids),
        ple_layer_index=ple_idx,
        supported_mkkv_scopes=tuple(matched_scopes),
    )


def validate_rapid_mongrelkv_compatibility(
    model: Any,
    loaded: Any,
    *,
    pos_offset: int = 0,
    num_prompt_tokens: int | None = None,
) -> None:
    """Validate page-to-model compatibility purely in Python/NumPy (zero MLX ops).

    Safe to call on the FastAPI asyncio event-loop thread on macOS Apple Silicon
    without touching Metal streams or double-hydrating MLX caches.
    """
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError(
            "MongrelKV requires both 'mongrelkv' and 'mongrelkv-mlx' packages"
        )
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "MongrelKV page hydration is unsupported for looped/recurrent-depth models"
        )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVCompatibilityError(
            f"pos_offset must be a non-negative integer, got {pos_offset!r}"
        )
    if num_prompt_tokens is not None:
        if num_prompt_tokens <= 0:
            raise MongrelKVCompatibilityError("Prompt must contain at least one token")
        if pos_offset >= num_prompt_tokens:
            raise MongrelKVCompatibilityError(
                f"pos_offset ({pos_offset}) must be strictly less than prompt length ({num_prompt_tokens})"
            )

    page = loaded.page if isinstance(loaded, LoadedMongrelKVPage) else loaded
    captured_origin = _extract_captured_token_origin(loaded)
    model_layers = _resolve_model_layers(model)
    target_dtype = _infer_model_dtype_name_pure(model)

    if isinstance(page, MongrelKVPage):
        if pos_offset > 0 and page.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for MKKV scopes containing local SWA layers"
            )
        n_layers = (
            _concrete_layer_count(model, model_layers)
            if model_layers is not None
            else getattr(getattr(model, "args", None), "num_hidden_layers", None)
        )
        delta_pos = pos_offset - captured_origin
        populated_set: set[int] = set()
        for lv in page.layers:
            lid = lv.layer_id
            if n_layers is not None and (lid < 0 or lid >= int(n_layers)):
                raise MongrelKVCompatibilityError(
                    f"MKKV layer_id {lid} out of range for model with {n_layers} concrete layers"
                )
            if lid in populated_set:
                raise MongrelKVCompatibilityError(f"Duplicate MKKV layer_id {lid}")
            _check_finite_numpy(lv.k, target_dtype=target_dtype)
            _check_finite_numpy(lv.v, target_dtype=target_dtype)
            if model_layers is not None:
                ml = model_layers[lid]
                kind = _classify_model_layer_for_mkkv(ml)
                if kind == "recurrent":
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} cannot hydrate into recurrent layer"
                    )
                if kind == "other":
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} targets non-attention layer"
                    )
                model_is_global = kind == "full_attention"
                if model_is_global != lv.is_global:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} is_global={lv.is_global} mismatches model layer kind {kind!r}"
                    )
                attn = getattr(ml, "self_attn", None) or getattr(ml, "mixer", None)
                if attn is not None:
                    m_nkv = getattr(attn, "n_kv_heads", None)
                    m_hd = getattr(attn, "head_dim", None)
                    if m_nkv is not None and int(m_nkv) != page.n_kv_heads:
                        raise MongrelKVCompatibilityError(
                            f"MKKV layer {lid} n_kv_heads={page.n_kv_heads} != model {m_nkv}"
                        )
                    if m_hd is not None and int(m_hd) != lv.head_dim:
                        raise MongrelKVCompatibilityError(
                            f"MKKV layer {lid} head_dim={lv.head_dim} != model {m_hd}"
                        )
            if delta_pos != 0:
                if not lv.is_global:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} is marked non-global; "
                        f"non-zero RoPE delta ({delta_pos}) is unsupported"
                    )
                _resolve_rapid_layer_rope_params(
                    model, lid, lv.head_dim, allow_mlx_inspect=False
                )
            populated_set.add(lid)

        if model_layers is not None:
            final_offsets_by_type: dict[str, set[int]] = {}
            concrete_n = _concrete_layer_count(model, model_layers)
            for lid in range(concrete_n):
                ml = model_layers[lid]
                kind = _classify_model_layer_for_mkkv(ml)
                if kind not in ("full_attention", "sliding_attention"):
                    continue
                final_off = (
                    (pos_offset + page.n_tokens) if lid in populated_set else pos_offset
                )
                final_offsets_by_type.setdefault(kind, set()).add(final_off)
            for kind, offs in final_offsets_by_type.items():
                if len(offs) > 1:
                    raise MongrelKVCompatibilityError(
                        f"Partial scope {page.scope!r} leaves {kind} layers at inconsistent offsets {sorted(offs)}"
                    )
            if "full_attention" in final_offsets_by_type and (
                pos_offset + page.n_tokens
            ) not in final_offsets_by_type["full_attention"]:
                raise MongrelKVCompatibilityError(
                    f"MKKV page scope {page.scope!r} does not populate global attention layers"
                )
        return

    if isinstance(page, Qwen4StatePage):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for hybrid recurrent-state pages"
            )
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "MHSP hybrid-state manifests require captured_token_origin to be unset or 0"
            )
        hdr = page.header
        n_pos = page.envelope.n_pos
        if model_layers is None or len(model_layers) != hdr.n_layers:
            raise MongrelKVCompatibilityError(
                f"MHSP n_layers={hdr.n_layers} != model layers "
                f"{len(model_layers) if model_layers is not None else 0}"
            )
        raw_args = getattr(model, "args", None)
        text_args = getattr(raw_args, "text", None) or raw_args
        if text_args is not None:
            for attr, exp in (
                ("hidden_size", hdr.hidden),
                ("vocab_size", hdr.vocab),
                ("hc_count", hdr.hc),
                ("ple_conv_kernel_size", hdr.ple_conv_k),
                ("ngram_size", hdr.ple_ngram),
            ):
                val = getattr(text_args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"MHSP {attr}={exp} mismatches model {val}"
                    )
        model_ple_indices = [
            i
            for i, ml in enumerate(model_layers)
            if getattr(ml, "ple", None) is not None
        ]
        if model_ple_indices:
            if model_ple_indices != [hdr.ple_index]:
                raise MongrelKVCompatibilityError(
                    f"MHSP ple_index={hdr.ple_index} mismatches model PLE layer(s) {model_ple_indices}"
                )
            ple_mod = model_layers[hdr.ple_index].ple
            if int(getattr(ple_mod, "d", hdr.hidden)) != hdr.hidden:
                raise MongrelKVCompatibilityError(
                    f"MHSP hidden={hdr.hidden} mismatches model PLE d={ple_mod.d}"
                )
            if int(getattr(ple_mod, "hc", hdr.hc)) != hdr.hc:
                raise MongrelKVCompatibilityError(
                    f"MHSP hc={hdr.hc} mismatches model PLE hc={ple_mod.hc}"
                )
            exp_conv_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
            if (
                int(getattr(ple_mod, "short_conv_state_len", exp_conv_len))
                != exp_conv_len
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP PLE conv length {exp_conv_len} mismatches model {ple_mod.short_conv_state_len}"
                )
            if hasattr(ple_mod, "ple_embedding") and (
                int(getattr(ple_mod.ple_embedding, "ngram_size", hdr.ple_ngram))
                != hdr.ple_ngram
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP ple_ngram={hdr.ple_ngram} mismatches model {ple_mod.ple_embedding.ngram_size}"
                )

        if page.tok_hist is not None and len(page.tok_hist) > 0:
            if int(np.min(page.tok_hist)) < 0 or (
                hdr.vocab > 0 and int(np.max(page.tok_hist)) >= hdr.vocab
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP tok_hist contains out-of-range token IDs for vocab={hdr.vocab}"
                )
        _check_finite_numpy(page.ple_conv, target_dtype=target_dtype)
        _check_finite_numpy(page.last_h_nextn, target_dtype="float32")
        seen_mhsp_lids: set[int] = set()
        seen_mtp = False
        ple_hydrated = False
        for layer in page.layers:
            row = layer.row
            ltype = row.layer_type
            if ltype == MHSP_LAYER_TYPE_MTP:
                if seen_mtp:
                    raise MongrelKVCompatibilityError("Duplicate MHSP MTP layer row")
                seen_mtp = True
                continue
            lid = row.layer_id
            if lid < 0 or lid >= hdr.n_layers:
                raise MongrelKVCompatibilityError(
                    f"MHSP layer_id {lid} out of range for model with {hdr.n_layers} layers"
                )
            if lid in seen_mhsp_lids:
                raise MongrelKVCompatibilityError(f"Duplicate MHSP layer_id {lid}")
            seen_mhsp_lids.add(lid)
            ml = model_layers[lid]
            if ltype == MHSP_LAYER_TYPE_QSA:
                attn = getattr(ml, "self_attn", None)
                if attn is None:
                    raise MongrelKVCompatibilityError(
                        f"Model layer {lid} is not a QSA attention layer"
                    )
                if (
                    int(attn.n_kv_heads) != hdr.n_kv_heads
                    or int(attn.head_dim) != hdr.head_dim
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} KV geometry mismatches model"
                    )
                idx_mod = getattr(attn, "indexer", None)
                if idx_mod is not None:
                    if int(idx_mod.head_dim) != hdr.idx_hd:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} indexer head_dim={hdr.idx_hd} != model {idx_mod.head_dim}"
                        )
                    if int(idx_mod.compress_ratio) != hdr.idx_kpool:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} idx_kpool={hdr.idx_kpool} != model {idx_mod.compress_ratio}"
                        )
                    if row.pool_stride != int(idx_mod.compress_ratio):
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} pool_stride={row.pool_stride} != model {idx_mod.compress_ratio}"
                        )
                    if layer.indexer is None:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} missing indexer state required by model"
                        )
                    _check_finite_numpy(layer.indexer.ring, target_dtype=target_dtype)
                    _check_finite_numpy(
                        layer.indexer.pooled_keys, target_dtype=target_dtype
                    )
                if layer.k_bytes is None or layer.v_bytes is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} is missing required K/V payload"
                    )
                k_f32 = decode_hybrid_kv_tensor(
                    layer.k_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
                )
                v_f32 = decode_hybrid_kv_tensor(
                    layer.v_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
                )
                _check_finite_numpy(k_f32, target_dtype=target_dtype)
                _check_finite_numpy(v_f32, target_dtype=target_dtype)
            elif ltype == MHSP_LAYER_TYPE_GDN:
                lin = getattr(ml, "linear_attn", None)
                if lin is None:
                    raise MongrelKVCompatibilityError(
                        f"Model layer {lid} is not a GatedDeltaNet linear_attention layer"
                    )
                if (
                    int(lin.n_k) != hdr.gdn_nk
                    or int(lin.n_v) != hdr.gdn_nv
                    or int(lin.dk) != hdr.gdn_dk
                    or int(lin.dv) != hdr.gdn_dv
                    or int(lin.conv_kernel_size) != hdr.gdn_dconv
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} geometry mismatches model"
                    )
                if (
                    layer.gdn is None
                    or layer.gdn.conv_state is None
                    or layer.gdn.state is None
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} is missing required conv_state or recurrent state"
                    )
                _check_finite_numpy(layer.gdn.conv_state, target_dtype=target_dtype)
                _check_finite_numpy(layer.gdn.state, target_dtype="float32")
                if lid == hdr.ple_index:
                    ple_hydrated = True
        if model_ple_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )
        return

    if isinstance(page, CascadeStatePage):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for hybrid recurrent-state pages"
            )
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "CHSP hybrid-state manifests require captured_token_origin to be unset or 0"
            )
        hdr = page.header
        n_pos = page.envelope.n_pos
        expected_entries = hdr.n_mamba + hdr.n_attn

        pattern_slots: list[str] = []
        if hdr.layer_pattern:
            try:
                pat_str = hdr.layer_pattern.decode("ascii")
            except UnicodeDecodeError as exc:
                raise MongrelKVCompatibilityError(
                    "CHSP layer_pattern must be valid ASCII"
                ) from exc
            for ch in pat_str:
                if ch == "M":
                    pattern_slots.append("M")
                elif ch in ("*", "A"):
                    pattern_slots.append("*")
                elif ch in ("E", "-"):
                    continue
                else:
                    raise MongrelKVCompatibilityError(
                        f"CHSP layer_pattern contains unsupported char {ch!r}"
                    )
            if len(pattern_slots) != expected_entries:
                raise MongrelKVCompatibilityError(
                    f"CHSP layer_pattern has {len(pattern_slots)} stateful layers != n_mamba+n_attn ({expected_entries})"
                )

        args = getattr(model, "args", None)
        if args is not None:
            for attr, exp in (
                ("mamba_num_heads", hdr.ssm_n_heads),
                ("mamba_head_dim", hdr.ssm_head_dim),
                ("ssm_state_size", hdr.ssm_state_size),
                ("conv_kernel", hdr.ssm_conv_kernel),
                ("n_groups", hdr.ssm_n_groups),
                ("num_key_value_heads", hdr.n_kv_heads),
            ):
                val = getattr(args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"CHSP {attr}={exp} mismatches model {val}"
                    )
            m_hd = getattr(args, "head_dim", None)
            if m_hd is None and getattr(args, "num_attention_heads", None):
                m_hd = int(args.hidden_size) // int(args.num_attention_heads)
            if m_hd is not None and int(m_hd) != hdr.head_dim:
                raise MongrelKVCompatibilityError(
                    f"CHSP head_dim={hdr.head_dim} mismatches model {m_hd}"
                )

        if model_layers is not None:
            model_slots: list[str] = []
            for ml in model_layers:
                bt = getattr(ml, "block_type", None)
                if isinstance(bt, str):
                    bt = bt.lower()
                if bt == "m":
                    model_slots.append("M")
                elif bt in ("*", "a"):
                    model_slots.append("*")
                elif bt in ("e", "-"):
                    continue
                else:
                    kind = _classify_model_layer_for_mkkv(ml)
                    if kind == "recurrent":
                        model_slots.append("M")
                    elif kind == "full_attention":
                        model_slots.append("*")
                    elif kind == "sliding_attention":
                        raise MongrelKVCompatibilityError(
                            "CHSP does not support sliding-window attention layers"
                        )
            if len(model_slots) != expected_entries:
                raise MongrelKVCompatibilityError(
                    f"CHSP expects {expected_entries} stateful layers ({hdr.n_mamba} Mamba + {hdr.n_attn} Attn), "
                    f"got {len(model_slots)}"
                )
            if (
                model_slots.count("M") != hdr.n_mamba
                or model_slots.count("*") != hdr.n_attn
            ):
                raise MongrelKVCompatibilityError(
                    f"CHSP slot count mismatch: model has ({model_slots.count('M')} Mamba, "
                    f"{model_slots.count('*')} Attn), expected ({hdr.n_mamba}, {hdr.n_attn})"
                )
            if pattern_slots and model_slots != pattern_slots:
                raise MongrelKVCompatibilityError(
                    "CHSP layer_pattern mismatches loaded model layer sequence"
                )

        for idx, mlayer in enumerate(page.mamba_layers):
            if mlayer.conv_state is None or mlayer.ssm_state is None:
                raise MongrelKVCompatibilityError(
                    f"CHSP Mamba layer {idx} is missing required conv_state or ssm_state"
                )
            _check_finite_numpy(mlayer.conv_state, target_dtype=target_dtype)
            _check_finite_numpy(mlayer.ssm_state, target_dtype="float32")
        for idx, alayer in enumerate(page.attn_layers):
            if alayer.k_bytes is None or alayer.v_bytes is None:
                raise MongrelKVCompatibilityError(
                    f"CHSP attention layer {idx} is missing required K/V payload"
                )
            k_f32 = decode_hybrid_kv_tensor(
                alayer.k_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
            )
            v_f32 = decode_hybrid_kv_tensor(
                alayer.v_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
            )
            _check_finite_numpy(k_f32, target_dtype=target_dtype)
            _check_finite_numpy(v_f32, target_dtype=target_dtype)
        _check_finite_numpy(page.last_hidden, target_dtype="float32")
        return

    raise MongrelKVCompatibilityError(
        f"Unsupported MongrelKV page type: {type(page).__name__}"
    )


def resolve_engine_mlx_model(engine: Any) -> Any:
    """Resolve the underlying MLX model from a Rapid-MLX engine instance."""
    for attr in ("model", "_model"):
        model = getattr(engine, attr, None)
        if model is not None:
            return model
    inner = getattr(engine, "_engine", None)
    if inner is not None:
        sched = getattr(inner, "scheduler", None)
        if sched is None and getattr(inner, "engine", None) is not None:
            sched = getattr(inner.engine, "scheduler", None)
        if sched is not None and getattr(sched, "model", None) is not None:
            return sched.model
    return None


def prepare_mongrelkv_injection(
    options: MongrelKVRequestOptions,
    *,
    allowed_dir: str | Path | None,
    model: Any,
    model_key: Any,
    model_path: str | Path | None = None,
    effective_system_prompt: str | None = None,
    num_prompt_tokens: int | None = None,
    enable_thinking: bool = False,
    has_media: bool = False,
    is_completions: bool = False,
    hmac_key: bytes | str | None = None,
) -> PreparedMongrelKVInjection:
    """Load, cryptographically verify, and model-validate a MongrelKV request (fail-closed)."""
    if not HAS_MONGRELKV:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV requires 'mongrelkv' and 'mongrelkv-mlx' to be installed",
        )
    if allowed_dir is None or not str(allowed_dir).strip():
        raise HTTPException(
            status_code=400,
            detail="MongrelKV disk page loading is disabled; start rapid-mlx with --enable-mongrel-kv-dir",
        )
    if enable_thinking:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV pages require enable_thinking=false",
        )
    if has_media:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV page injection cannot be combined with multimodal media",
        )
    if model is None:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV injection requires a loaded MLX language model",
        )

    try:
        loaded = load_mongrelkv_page(
            options.page,
            allowed_dir=allowed_dir,
            expected_crc32=options.expected_crc32,
            expected_sha256=options.expected_sha256,
            expected_system_prompt_sha256=options.expected_system_prompt_sha256,
            expected_base_fingerprint=options.expected_base_fingerprint,
            expected_tokenizer_fingerprint=options.expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=options.expected_adapter_fingerprint,
            hmac_key=hmac_key,
            strict_bolt_geometry=options.strict_bolt_geometry,
        )
        if is_completions and (
            loaded.system_prompt_sha256 is not None
            or options.expected_system_prompt_sha256 is not None
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "MongrelKV pages binding system_prompt_sha256 cannot be used on "
                    "/v1/completions; use /v1/chat/completions or /v1/messages"
                ),
            )
        if (
            loaded.system_prompt_sha256 is not None
            or options.expected_system_prompt_sha256 is not None
        ):
            verify_effective_system_prompt(loaded, effective_system_prompt)
        verify_local_model_base_fingerprint(
            loaded,
            model_path,
            expected_base_fingerprint=options.expected_base_fingerprint,
        )
        captured_origin = _extract_captured_token_origin(loaded)
        validate_rapid_mongrelkv_compatibility(
            model,
            loaded,
            pos_offset=options.pos_offset,
            num_prompt_tokens=num_prompt_tokens,
        )
        _, cache_salt = compute_mongrelkv_cache_key(
            model_key=model_key,
            page_sha256=loaded.sha256,
            pos_offset=options.pos_offset,
            system_prompt_sha256=loaded.system_prompt_sha256,
            base_fingerprint=loaded.base_fingerprint,
            tenant_id=options.tenant_id,
        )
    except MongrelKVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PreparedMongrelKVInjection(
        loaded=loaded,
        pos_offset=options.pos_offset,
        captured_token_origin=captured_origin,
        cache_salt=cache_salt,
        page_ref=options.page,
        tenant_id=options.tenant_id,
    )


def prepare_route_mongrel_kv_kwargs(
    request: Any,
    engine: Any,
    *,
    cfg: Any,
    model_key: str,
    messages: list[dict[str, Any]] | None = None,
    raw_messages: Sequence[Any] | None = None,
    anthropic_system: Any = None,
    num_prompt_tokens: int | None = None,
    enable_thinking: bool | None = False,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    thinking_type: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_max_tokens: int | None = None,
    has_media: bool = False,
    for_chat: bool = False,
    is_completions: bool = False,
) -> dict[str, Any]:
    """Route-level helper returning ``{}`` with zero overhead when MongrelKV is unset."""
    if not has_mongrel_kv_fields(request):
        return {}
    opts = normalize_mongrel_kv_request(
        getattr(request, "mongrel_kv", None),
        getattr(request, "mongrel_kv_page", None),
        getattr(request, "mongrel_kv_pos_offset", None),
    )
    if opts is None:
        return {}
    _check_runtime_compatibility(engine)
    enforce_mongrel_kv_thinking_disabled(
        request,
        enable_thinking=enable_thinking,
        chat_template_kwargs=chat_template_kwargs,
        thinking_type=thinking_type,
        reasoning_effort=reasoning_effort,
        reasoning_max_tokens=reasoning_max_tokens,
    )
    effective_has_media = bool(
        has_media
        or messages_contain_multimodal_media(raw_messages)
        or messages_contain_multimodal_media(messages)
    )
    if anthropic_system is None and raw_messages is not None:
        validate_chat_system_messages(raw_messages)
    effective_system_prompt: str | None = None
    if anthropic_system is not None:
        effective_system_prompt = extract_anthropic_system_prompt(anthropic_system)
    elif messages is not None:
        effective_system_prompt = extract_effective_chat_system_prompt(messages)
    model_path = (
        getattr(cfg, "model_path", None)
        or getattr(engine, "model_name", None)
        or getattr(engine, "_model_name", None)
    )
    prepared = prepare_mongrelkv_injection(
        opts,
        allowed_dir=getattr(cfg, "mongrel_kv_dir", None),
        model=resolve_engine_mlx_model(engine),
        model_key=model_key,
        model_path=model_path,
        effective_system_prompt=effective_system_prompt,
        num_prompt_tokens=num_prompt_tokens,
        enable_thinking=False,
        has_media=effective_has_media,
        is_completions=is_completions,
        hmac_key=getattr(cfg, "mongrel_kv_hmac_key", None),
    )
    result: dict[str, Any] = {"mongrel_kv": prepared, "cache_persist": False}
    if for_chat:
        result["enable_thinking"] = False
    return result


def _eval_cache_arrays(prompt_cache: list[Any]) -> None:
    arrays: list[mx.array] = []
    for entry in prompt_cache:
        sub = getattr(entry, "caches", None)
        if isinstance(sub, (list, tuple)):
            _eval_cache_arrays(list(sub))
            continue
        state = getattr(entry, "state", None)
        if isinstance(state, (list, tuple)):
            for item in state:
                if isinstance(item, mx.array):
                    arrays.append(item)
    if arrays:
        mx.eval(*arrays)


def hydrate_rapid_prompt_cache(
    model: Any,
    prompt_token_ids: Sequence[int],
    prepared: PreparedMongrelKVInjection,
) -> tuple[list[Any], list[int], int, MongrelKVHydrationResult]:
    """Hydrate a verified MongrelKV injection using canonical ``mongrelkv-mlx``."""
    tokens = list(prompt_token_ids)
    page = prepared.page
    pos_offset = prepared.pos_offset
    captured_origin = prepared.captured_token_origin

    if pos_offset >= len(tokens):
        raise MongrelKVCompatibilityError(
            f"pos_offset ({pos_offset}) must be strictly less than prompt length ({len(tokens)})"
        )

    if isinstance(page, MongrelKVPage):
        if pos_offset > 0 and page.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for MKKV scopes containing local SWA layers"
            )
        delta_pos = pos_offset - captured_origin
        if delta_pos != 0:
            for layer in page.layers:
                if not layer.is_global:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {layer.layer_id} is marked non-global; "
                        f"non-zero RoPE delta ({delta_pos}) is unsupported"
                    )
            # Perform a single exact FP64 rotation using Rapid-MLX's flat+nested
            # rope_parameters/rope_scaling resolver, then pass rope_dim=0 so
            # prepare_and_hydrate_prompt_cache prefills tokens[:pos_offset] and
            # appends K/V without a second rotation or dropping flat rope_scaling.
            page_for_hydrate = _rebase_mkkv_page_for_delta(
                model, page, delta_pos=delta_pos
            )
        else:
            page_for_hydrate = page

        cache, remaining, result = prepare_and_hydrate_prompt_cache(
            model,
            tokens,
            page_for_hydrate,
            pos_offset=pos_offset,
            rope_dim=0,
        )

        # Clear untouched SWA RotatingKVCache layers whose prefilled prefix
        # tokens [0..pos_offset) have expired strictly beyond the sliding window
        # after injecting page.n_tokens of document KV.
        if pos_offset > 0:
            for lid in result.untouched_swa_layers:
                layer_cache = cache[lid]
                max_size = getattr(layer_cache, "max_size", None)
                if (
                    isinstance(layer_cache, RotatingKVCache)
                    and max_size is not None
                    and page.n_tokens >= int(max_size)
                ):
                    layer_cache.keys = None
                    layer_cache.values = None
                    layer_cache.offset = 0
                    if hasattr(layer_cache, "_idx"):
                        layer_cache._idx = 0

        cached_tokens = pos_offset + page.n_tokens
    else:
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "Hybrid MHSP/CHSP manifests require captured_token_origin to be unset or 0"
            )
        cache, remaining, result = prepare_and_hydrate_prompt_cache(
            model,
            tokens,
            page,
            pos_offset=0,
        )
        cached_tokens = int(result.n_tokens)

    _eval_cache_arrays(cache)
    return cache, list(remaining), cached_tokens, result


def _extract_kv_entry_thd_f32(entry: Any, layer_id: int) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(entry, (KVCache, RotatingKVCache)):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} expected KVCache for extraction, got {type(entry).__name__}"
        )
    if entry.keys is None or entry.values is None or entry.offset <= 0:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} KVCache is empty (offset={entry.offset})"
        )
    n_tok = int(entry.offset)
    if isinstance(entry, RotatingKVCache) and n_tok > int(entry.max_size):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} RotatingKVCache has wrapped (offset={n_tok} > max_size={entry.max_size})"
        )
    k_slice = entry.keys[:, :, :n_tok, :].astype(mx.float32)
    v_slice = entry.values[:, :, :n_tok, :].astype(mx.float32)
    mx.eval(k_slice, v_slice)
    k_np = np.asarray(k_slice, dtype=np.float32)
    v_np = np.asarray(v_slice, dtype=np.float32)
    if k_np.ndim != 4 or k_np.shape[0] != 1 or k_np.shape != v_np.shape:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} K/V cache shape {k_np.shape} invalid for batch-1 extraction"
        )
    k_thd = np.ascontiguousarray(np.transpose(k_np[0], (1, 0, 2)), dtype=np.float32)
    v_thd = np.ascontiguousarray(np.transpose(v_np[0], (1, 0, 2)), dtype=np.float32)
    _check_finite_numpy(k_thd)
    _check_finite_numpy(v_thd)
    return k_thd, v_thd


def _resolve_ple_eos_token_id(model: Any) -> int:
    raw_args = getattr(model, "args", None)
    for obj in (
        raw_args,
        getattr(raw_args, "text", None),
        getattr(raw_args, "text_config", None),
    ):
        if obj is None:
            continue
        val = (
            obj.get("eos_token_id")
            if isinstance(obj, Mapping)
            else getattr(obj, "eos_token_id", None)
        )
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, list) and val and isinstance(val[0], int):
            return val[0]
    return 0


def extract_rapid_mkkv_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    version: int = 2,
    scope: str | None = None,
    quant: Any = None,
    last_layer_q8: bool = True,
    strict_bolt_geometry: bool = False,
) -> bytes:
    """Extract a populated MLX prompt cache into canonical `.mkkv` v1/v2 wire bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_rapid_mongrelkv_capabilities(model)
    if not caps.supports_mkkv:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MKKV extraction"
        )
    eff_scope = scope or caps.supported_mkkv_scopes[0]
    if eff_scope not in SCOPE_LAYERS:
        raise MongrelKVCompatibilityError(f"Unknown MKKV scope {eff_scope!r}")
    target_lids = SCOPE_LAYERS[eff_scope]
    eff_quant = KvQuantKind.INT4_G32 if quant is None else (
        quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_str(str(quant))
    )
    layers_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    n_tokens: int | None = None
    n_kv_heads: int | None = None
    for lid in target_lids:
        if lid >= len(prompt_cache):
            raise MongrelKVCompatibilityError(
                f"Scope {eff_scope!r} layer {lid} out of range for cache length {len(prompt_cache)}"
            )
        k_thd, v_thd = _extract_kv_entry_thd_f32(prompt_cache[lid], lid)
        t_cur, h_cur, _ = k_thd.shape
        if n_tokens is None:
            n_tokens, n_kv_heads = int(t_cur), int(h_cur)
        elif t_cur != n_tokens or h_cur != n_kv_heads:
            raise MongrelKVCompatibilityError(
                f"Layer {lid} shape {(t_cur, h_cur)} disagrees with {(n_tokens, n_kv_heads)}"
            )
        layers_kv[lid] = (k_thd, v_thd)

    assert n_tokens is not None and n_kv_heads is not None
    if version == 1:
        return encode_mkkv_v1(
            scope=eff_scope,
            quant=eff_quant,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
        )
    if version == 2:
        layer_quants = {lid: eff_quant for lid in target_lids}
        if last_layer_q8 and target_lids:
            layer_quants[target_lids[-1]] = KvQuantKind.INT8_G32
        return encode_mkkv_v2(
            scope=eff_scope,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=layer_quants,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
        )
    raise MongrelKVValidationError(f"Unsupported MKKV version {version}")


def extract_rapid_mhsp_page(
    model: Any,
    prompt_cache: Sequence[Any],
    tok_hist: Sequence[int],
    *,
    recurrent_quant: Any = None,
    kv_type: Any = None,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: bytes | None = None,
    tmax: int | None = None,
    last_h_nextn: np.ndarray | None = None,
) -> bytes:
    """Extract a populated Qwen4 MLX cache into canonical `MHSP` v1/v2 (`rec8`) bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_rapid_mongrelkv_capabilities(model)
    if not caps.supports_mhsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MHSP extraction"
        )
    model_layers = _resolve_model_layers(model)
    assert model_layers is not None
    n_layers = len(model_layers)
    if len(prompt_cache) != n_layers:
        raise MongrelKVCompatibilityError(
            f"Cache length {len(prompt_cache)} != model layers {n_layers}"
        )
    tok_arr = np.asarray(list(tok_hist), dtype=np.int32)
    if tok_arr.ndim != 1 or tok_arr.size == 0:
        raise MongrelKVCompatibilityError("MHSP extraction requires non-empty 1D tok_hist")
    n_pos = int(tok_arr.size)
    computed_prefix_sha = hashlib.sha256(tok_arr.astype("<i4").tobytes()).digest()
    if prefix_token_sha256 is None:
        eff_prefix_sha = computed_prefix_sha
    else:
        if bytes(prefix_token_sha256) != computed_prefix_sha:
            raise MongrelKVValidationError(
                "Explicit prefix_token_sha256 does not match SHA-256(le32(tok_hist))"
            )
        eff_prefix_sha = bytes(prefix_token_sha256)

    def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    raw_args = getattr(model, "args", None)
    text_args = (
        _cfg_get(raw_args, "text")
        or _cfg_get(raw_args, "text_config")
        or raw_args
    )
    hidden = int(_cfg_get(text_args, "hidden_size"))
    vocab = int(_cfg_get(text_args, "vocab_size"))
    if int(np.min(tok_arr)) < 0 or int(np.max(tok_arr)) >= vocab:
        raise MongrelKVCompatibilityError("tok_hist contains out-of-range token IDs")
    hc = int(_cfg_get(text_args, "hc_count", 1))
    ple_conv_k = int(_cfg_get(text_args, "ple_conv_kernel_size", 3))
    ple_ngram = int(_cfg_get(text_args, "ngram_size", 3))
    ple_index = caps.ple_layer_index if caps.ple_layer_index is not None else 0

    first_qsa = model_layers[caps.global_layers[0]].self_attn
    n_kv_heads = int(first_qsa.n_kv_heads)
    head_dim = int(first_qsa.head_dim)
    idx_mod = getattr(first_qsa, "indexer", None)
    idx_hd = int(idx_mod.head_dim) if idx_mod is not None else 0
    idx_kpool = int(idx_mod.compress_ratio) if idx_mod is not None else 1

    first_gdn = model_layers[caps.gdn_layers[0]].linear_attn
    gdn_nk = int(first_gdn.n_k)
    gdn_nv = int(first_gdn.n_v)
    gdn_dk = int(first_gdn.dk)
    gdn_dv = int(first_gdn.dv)
    gdn_dconv = int(first_gdn.conv_kernel_size)

    eff_rquant = HybridRecurrentQuant.INT8_G32 if recurrent_quant is None else recurrent_quant
    eff_kv_type = Qwen4KvType.F16 if kv_type is None else kv_type
    ple_eos = _resolve_ple_eos_token_id(model)

    layer_states: list[Any] = []
    ple_conv_arr: np.ndarray | None = None
    for lid in range(n_layers):
        entry = prompt_cache[lid]
        if lid in caps.global_layers:
            if isinstance(entry, CacheList):
                kv_c, idx_c = entry[0], entry[1]
            else:
                kv_c, idx_c = entry, None
            k_thd, v_thd = _extract_kv_entry_thd_f32(kv_c, lid)
            if k_thd.shape != (n_pos, n_kv_heads, head_dim):
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} KV shape {k_thd.shape} != {(n_pos, n_kv_heads, head_dim)}"
                )
            k_bytes = encode_hybrid_kv_tensor(k_thd, eff_kv_type)
            v_bytes = encode_hybrid_kv_tensor(v_thd, eff_kv_type)
            presence = MHSP_PRESENCE_KV
            indexer_state = None
            pool_stride = max(1, idx_kpool)
            n_pool = n_pos // pool_stride
            if idx_c is not None and idx_hd > 0:
                if idx_c.keys is None or idx_c.values is None or int(idx_c.offset) != n_pos:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} indexer cache offset {getattr(idx_c, 'offset', None)} != n_pos ({n_pos})"
                    )
                raw_k_mx = idx_c.keys[0, 0, :n_pos, :].astype(mx.float32)
                blk_v_mx = idx_c.values[0, 0, :n_pos, :].astype(mx.float32)
                mx.eval(raw_k_mx, blk_v_mx)
                raw_k = np.asarray(raw_k_mx, dtype=np.float32)
                blk_v = np.asarray(blk_v_mx, dtype=np.float32)
                _check_finite_numpy(raw_k)
                _check_finite_numpy(blk_v)
                ring = np.zeros((MHSP_INDEXER_RING_ENTRIES, idx_hd), dtype=np.float32)
                ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                for p in range(ring_start, n_pos):
                    ring[p & (MHSP_INDEXER_RING_ENTRIES - 1)] = raw_k[p]
                pooled = np.zeros((n_pool, idx_hd), dtype=np.float32)
                for blk in range(n_pool):
                    pooled[blk] = blk_v[(blk + 1) * pool_stride - 1]
                indexer_state = Qwen4IndexerState(ring=ring, pooled_keys=pooled)
                presence |= MHSP_PRESENCE_INDEXER
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_QSA,
                        presence=presence,
                        pool_stride=pool_stride,
                        n_pool=n_pool,
                    ),
                    k_bytes=k_bytes,
                    v_bytes=v_bytes,
                    indexer=indexer_state,
                )
            )
        else:
            if not isinstance(entry, ArraysCache) or len(entry.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} requires populated ArraysCache(size>=2)"
                )
            if entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(f"MHSP GDN layer {lid} cache is empty")
            conv_mx = entry[0][0].astype(mx.float32)
            state_mx = entry[1][0].astype(mx.float32)
            mx.eval(conv_mx, state_mx)
            conv_np = np.ascontiguousarray(np.asarray(conv_mx, dtype=np.float32))
            state_np = np.ascontiguousarray(np.asarray(state_mx, dtype=np.float32))
            _check_finite_numpy(conv_np)
            _check_finite_numpy(state_np)
            if lid == ple_index and len(entry.cache) >= 4:
                if entry[2] is None:
                    raise MongrelKVCompatibilityError(f"MHSP PLE layer {lid} conv state missing")
                ple_mx = entry[2][0].astype(mx.float32)
                mx.eval(ple_mx)
                ple_conv_arr = np.ascontiguousarray(
                    np.asarray(ple_mx, dtype=np.float32).reshape(
                        ple_conv_k - 1, ple_ngram, hc, hidden
                    )
                )
                _check_finite_numpy(ple_conv_arr)
                if entry[3] is not None and ple_ngram > 1:
                    mx.eval(entry[3])
                    cached_prev = [int(x) ^ int(ple_eos) for x in np.asarray(entry[3][0]).tolist()]
                    need = ple_ngram - 1
                    exp_tail = tok_arr[-need:].tolist()
                    if len(exp_tail) < need:
                        exp_tail = [ple_eos] * (need - len(exp_tail)) + exp_tail
                    if cached_prev != exp_tail:
                        raise MongrelKVCompatibilityError(
                            f"MHSP PLE cached token tail {cached_prev} disagrees with tok_hist tail {exp_tail}"
                        )
            pool_stride = max(1, idx_kpool)
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_GDN,
                        presence=MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                        pool_stride=pool_stride,
                        n_pool=n_pos // pool_stride,
                    ),
                    gdn=Qwen4GdnState(conv_state=conv_np, state=state_np),
                )
            )

    if ple_conv_arr is None:
        ple_conv_arr = np.zeros((ple_conv_k - 1, ple_ngram, hc, hidden), dtype=np.float32)
    nextn_arr = (
        np.zeros((hc, hidden), dtype=np.float32)
        if last_h_nextn is None
        else np.ascontiguousarray(last_h_nextn, dtype=np.float32).reshape(hc, hidden)
    )
    _check_finite_numpy(nextn_arr)

    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if eff_rquant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if eff_rquant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif eff_rquant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16

    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES + 76 + len(layer_states) * 16,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=eff_prefix_sha,
    )
    hdr = Qwen4Header(
        hidden=hidden,
        n_layers=n_layers,
        n_qsa=len(caps.global_layers),
        n_gdn=len(caps.gdn_layers),
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        ple_index=ple_index,
        hc=hc,
        gdn_nk=gdn_nk,
        gdn_nv=gdn_nv,
        gdn_dk=gdn_dk,
        gdn_dv=gdn_dv,
        gdn_dconv=gdn_dconv,
        ple_conv_k=ple_conv_k,
        ple_ngram=ple_ngram,
        vocab=vocab,
        kv_type=eff_kv_type,
        has_mtp=0,
        enable_thinking=0,
    )
    page = Qwen4StatePage(
        envelope=env,
        header=hdr,
        layers=tuple(layer_states),
        ple_conv=ple_conv_arr,
        tok_hist=tok_arr,
        last_h_nextn=nextn_arr,
    )
    return encode_mhsp(page, quant=eff_rquant)


def extract_rapid_chsp_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    recurrent_quant: Any = None,
    kv_type: Any = None,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: bytes = b"\x00" * 32,
    tmax: int | None = None,
    last_hidden: np.ndarray | None = None,
    position_contract: bytes = b"cascade_nope_v1",
) -> bytes:
    """Extract a populated Cascade 3 / Nemotron-H MLX cache into canonical `CHSP` v1/v2 (`rec8`) bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_rapid_mongrelkv_capabilities(model)
    if not caps.supports_chsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support CHSP extraction"
        )
    expected_entries = len(caps.mamba2_layers) + len(caps.global_layers)
    if len(prompt_cache) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP extraction expects {expected_entries} cache entries, got {len(prompt_cache)}"
        )

    args = getattr(model, "args", None)
    hidden = int(getattr(args, "hidden_size"))
    n_heads = int(getattr(args, "num_attention_heads"))
    n_kv_heads = int(getattr(args, "num_key_value_heads"))
    head_dim = int(getattr(args, "head_dim", None) or (hidden // n_heads))
    ssm_conv_kernel = int(getattr(args, "conv_kernel"))
    ssm_n_heads = int(getattr(args, "mamba_num_heads"))
    ssm_head_dim = int(getattr(args, "mamba_head_dim"))
    ssm_inner_size = ssm_n_heads * ssm_head_dim
    ssm_n_groups = int(getattr(args, "n_groups"))
    ssm_state_size = int(getattr(args, "ssm_state_size"))

    pattern_str = getattr(args, "hybrid_override_pattern", None)
    if isinstance(pattern_str, str) and pattern_str:
        layer_pattern = pattern_str.encode("ascii")
    elif isinstance(pattern_str, (list, tuple)) and pattern_str:
        layer_pattern = "".join(str(c) for c in pattern_str).encode("ascii")
    else:
        model_layers = _resolve_model_layers(model) or ()
        chars = []
        for ml in model_layers:
            bt = getattr(ml, "block_type", None)
            if isinstance(bt, str):
                bt = bt.lower()
            if bt == "m" or getattr(ml, "mamba", None) is not None:
                chars.append("M")
            elif bt in ("*", "a") or _classify_model_layer_for_mkkv(ml) == "full_attention":
                chars.append("*")
            else:
                chars.append("E")
        layer_pattern = "".join(chars).encode("ascii")

    eff_rquant = HybridRecurrentQuant.INT8_G32 if recurrent_quant is None else recurrent_quant
    eff_kv_type = CascadeKvType.F16 if kv_type is None else kv_type

    mamba_layers: list[Any] = []
    attn_layers: list[Any] = []
    n_pos: int | None = None
    for c_idx, entry in enumerate(prompt_cache):
        if isinstance(entry, ArraysCache):
            if len(entry.cache) < 2 or entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(f"CHSP Mamba cache[{c_idx}] is empty")
            conv_mx = entry[0][0].astype(mx.float32)
            ssm_mx = entry[1][0].astype(mx.float32)
            mx.eval(conv_mx, ssm_mx)
            conv_np = np.ascontiguousarray(np.asarray(conv_mx, dtype=np.float32))
            ssm_np = np.ascontiguousarray(np.asarray(ssm_mx, dtype=np.float32))
            _check_finite_numpy(conv_np)
            _check_finite_numpy(ssm_np)
            mamba_layers.append(CascadeMambaLayer(conv_state=conv_np, ssm_state=ssm_np))
        elif isinstance(entry, KVCache) and not isinstance(entry, RotatingKVCache):
            k_thd, v_thd = _extract_kv_entry_thd_f32(entry, c_idx)
            if n_pos is None:
                n_pos = int(k_thd.shape[0])
            elif int(k_thd.shape[0]) != n_pos:
                raise MongrelKVCompatibilityError(
                    f"CHSP attention cache[{c_idx}] n_pos={k_thd.shape[0]} != {n_pos}"
                )
            attn_layers.append(
                CascadeAttnLayer(
                    k_bytes=encode_hybrid_kv_tensor(k_thd, eff_kv_type),
                    v_bytes=encode_hybrid_kv_tensor(v_thd, eff_kv_type),
                )
            )
        else:
            raise MongrelKVCompatibilityError(
                f"Unsupported CHSP cache[{c_idx}] type {type(entry).__name__}"
            )

    if n_pos is None or n_pos <= 0:
        raise MongrelKVCompatibilityError("CHSP extraction requires non-empty attention KV cache")

    lh_valid = 1
    lh_arr = (
        np.zeros((hidden,), dtype=np.float32)
        if last_hidden is None
        else np.ascontiguousarray(last_hidden, dtype=np.float32).reshape(hidden)
    )
    _check_finite_numpy(lh_arr)

    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if eff_rquant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if eff_rquant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif eff_rquant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16

    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES + 58 + len(position_contract) + len(layer_pattern),
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=prefix_token_sha256,
    )
    hdr = CascadeHeader(
        hidden=hidden,
        n_mamba=len(mamba_layers),
        n_attn=len(attn_layers),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rope_dim=0,
        ssm_conv_kernel=ssm_conv_kernel,
        ssm_inner_size=ssm_inner_size,
        ssm_n_groups=ssm_n_groups,
        ssm_state_size=ssm_state_size,
        ssm_n_heads=ssm_n_heads,
        ssm_head_dim=ssm_head_dim,
        kv_type=eff_kv_type,
        last_hidden_valid=lh_valid,
        position_contract=position_contract,
        layer_pattern=layer_pattern,
    )
    page = CascadeStatePage(
        envelope=env,
        header=hdr,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=lh_arr,
    )
    return encode_chsp(page, quant=eff_rquant)


def extract_rapid_mongrelkv_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    tok_hist: Sequence[int] | None = None,
    **kwargs: Any,
) -> bytes:
    """Unified auto-dispatch extractor routing Bolt MKKV, Qwen4 MHSP, and Cascade 3 CHSP."""
    caps = describe_rapid_mongrelkv_capabilities(model)
    if caps.supports_mkkv:
        return extract_rapid_mkkv_page(model, prompt_cache, **kwargs)
    if caps.supports_mhsp:
        if tok_hist is None:
            raise MongrelKVCompatibilityError("MHSP extraction requires tok_hist")
        return extract_rapid_mhsp_page(model, prompt_cache, tok_hist, **kwargs)
    if caps.supports_chsp:
        return extract_rapid_chsp_page(model, prompt_cache, **kwargs)
    raise MongrelKVCompatibilityError(
        f"Loaded model arch {caps.arch_family!r} does not support MongrelKV extraction"
    )
