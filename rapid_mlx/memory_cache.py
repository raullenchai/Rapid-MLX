# SPDX-License-Identifier: Apache-2.0
"""
Memory-aware prefix cache for rapid-mlx.

This module provides a prefix cache implementation that tracks memory usage
and evicts entries based on memory pressure rather than entry count.

Key features:
- Automatic memory limit detection based on available system RAM
- Accurate memory tracking for MLX array caches
- LRU eviction triggered by memory thresholds
- Deep copies on fetch to prevent mutation of stored cache entries

Example:
    config = MemoryCacheConfig(max_memory_percent=0.25)
    cache = MemoryAwarePrefixCache(model, config)

    # Fetch returns reference (no copy) - safe because MLX arrays are immutable
    kv_cache, remaining = cache.fetch(tokens)

    # Store tracks memory automatically
    cache.store(tokens, kv_cache)
"""

from __future__ import annotations

import bisect
import copy
import json
import logging
import math
import os
import stat
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from . import disk_caches
from .hybrid_state_checkpoints import (
    StateCheckpoints,
    achievable_position,
    attach_checkpoints,
    checkpoint_bytes,
    collect_checkpoints,
    is_recurrent_layer,
    restore_recurrent_layer,
)

logger = logging.getLogger(__name__)

# Constants
_BYTES_PER_MB = 1024 * 1024

# System prompts ``--pin-system-prompt`` keeps at once: a main agent and a few
# sub-agents, without letting pins take over the cache.
_MAX_PINNED_PREFIXES = 4
_DEFAULT_MEMORY_PERCENT = 0.20  # 20% of available RAM
_MIN_MEMORY_BYTES = 100 * _BYTES_PER_MB  # Minimum 100MB
# Session floor (agent-session prefix reuse on 16-32 GB Macs). The heuristic
# budget is a fraction of *currently available* RAM, measured after the model
# weights are resident — on an 18 GB Mac serving a 5 GB model that is ~0.8 GB,
# smaller than ONE ~23k-token agent-session entry (~1 GB for Qwen3.5-9B), so the
# entry the next turn needs was refused ("Cache entry too large") and every turn
# re-prefilled the whole prompt. The floor reserves a fixed share of the Metal
# headroom left after weights (``allocation cap - resident``) for the prefix
# cache; the remaining two thirds stay available for live KV + activations, and
# the Metal-pressure evictor / admission gate still reclaim the cache whenever
# live requests need the memory. The absolute cap keeps large-RAM hosts on the
# existing percent-of-available budget (the floor only ever raises a budget).
_SESSION_FLOOR_HEADROOM_FRACTION = 1.0 / 3.0
_SESSION_FLOOR_MAX_BYTES = 4 * 1024 * _BYTES_PER_MB


def session_floor_bytes(metal_cap_bytes: int, resident_bytes: int) -> int:
    """Prefix-cache floor that keeps one agent session resident.

    ``metal_cap_bytes`` is the engine's Metal allocation cap and
    ``resident_bytes`` the Metal memory already in use (model weights) when the
    cache is built. Returns ``0`` — no floor — when the cap is unknown or the
    weights already exhaust it, so a host we cannot measure keeps the legacy
    percent-of-available budget.
    """
    cap = int(metal_cap_bytes or 0)
    headroom = cap - max(0, int(resident_bytes or 0))
    if cap <= 0 or headroom <= 0:
        return 0
    return min(
        int(headroom * _SESSION_FLOOR_HEADROOM_FRACTION), _SESSION_FLOOR_MAX_BYTES
    )


# #1100 codex round 6 (#3): replace-mode stage-then-swap transiently holds BOTH
# the existing live cache AND the fully-staged new blob until the atomic swap
# (the DELIBERATE cost of the "corrupt source leaves existing cache intact"
# guarantee — we can't clear the old cache until the whole new blob proves
# readable). To keep that ~2× peak from OOM-ing a host already near its cache
# limit, a replace import admits a staged entry only while
# ``existing_live + staged_so_far + this_entry`` stays under this fraction of
# CURRENTLY-AVAILABLE physical RAM (psutil). Exceeding it aborts the replace
# gracefully — existing cache preserved, nothing loaded — rather than pushing
# the process into swap / OOM-kill. The fraction leaves headroom for the model
# weights, activations, and non-cache allocations already resident.
_REPLACE_STAGING_PHYS_HEADROOM_FRACTION = 0.75


# Cache classes built at runtime. They can only be restored in a process that
# runs the engine which builds them.
_RUNTIME_CACHE_CLASSES: dict[str, type] = {}


def register_cache_class(cls: type) -> type:
    """Let a saved prompt cache of this class be restored by name."""
    _RUNTIME_CACHE_CLASSES[cls.__name__] = cls
    return cls


def _vendored_cache_registry() -> dict[str, type]:
    """Return cache classes owned by Rapid rather than ``mlx_lm``.

    Persisted prefix-cache restore and the scheduler's in-memory mid-prefill
    restore share this registry. This prevents a vendored hybrid side-cache
    from restoring after restart but failing in the live scheduler path.
    """
    from rapid_mlx.models.deepseek_v4_cache import (
        BatchDeepseekV4PoolingCache,
        BatchPoolingCache,
        DeepseekV4PoolingCache,
        PoolingCache,
    )
    from rapid_mlx.models.qwen4_exp_cache import QSAIndexCache, Qwen4ExpStateCache

    classes = (
        PoolingCache,
        BatchPoolingCache,
        DeepseekV4PoolingCache,
        BatchDeepseekV4PoolingCache,
        QSAIndexCache,
        Qwen4ExpStateCache,
    )
    return {cls.__name__: cls for cls in classes} | _RUNTIME_CACHE_CLASSES


# ---------------------------------------------------------------------------
# Persist-format pinning (R10-D, Talia r10-R1)
# ---------------------------------------------------------------------------
# Multi-cycle SIGTERM round-trips were dropping ~30% of reloaded entries
# (29/42 with 13 corrupt) because the on-disk format had no per-entry
# integrity stamp. ``index.json`` claimed "entry K has N tokens", but a
# previous-cycle orphan or a partial mid-write could leave ``entry_K_tokens.bin``
# carrying a DIFFERENT entry's payload at the same int-array byte length
# — the size cross-check at load passed and the loader registered a
# mismatched key. The fix below pins three invariants per save:
#
#   1. A file-level ``save_uuid`` written into ``index.json`` AND embedded
#      in every ``entry_K_tokens.bin`` — guarantees the entry file came
#      from the same save as the index that references it. Any orphan
#      from a previous save fails this check at load and gets skipped
#      with a structured WARN + a metric increment.
#
#   2. A per-entry magic header ``RMTKBIN1`` + version byte so the loader
#      can tell at-a-glance whether a tokens.bin came from a v3-aware
#      writer. Legacy v2 files (no magic, no save_uuid) are detected by
#      the absence of the magic and fall through to the pre-R10 path:
#      size cross-check only, no uuid guard. This preserves the
#      single-cycle PASS path (Talia's 12/12 round-trip) byte-exact.
#
#   3. An explicit ``token_count`` length prefix INSIDE tokens.bin
#      (uint32 LE) — must equal both ``index["entries"][i]["num_tokens"]``
#      AND ``(file_size - header_len) / 4``. Any disagreement is the
#      length-prefix off-by-one signature the spec called out.
#
# Bumping the file-level ``index["version"]`` from 2 → 3 lets old loaders
# refuse a new file cleanly. New loaders accept both 2 and 3 so the
# upgrade path is one-way: a v3 writer can read a v2 file from a
# previous deploy (legacy-mode tokens.bin), then re-save under v3.
_TOKENS_MAGIC = b"RMTKBIN1"  # 8 bytes — "rapid-mlx tokens-bin v1"
# Header layout for v3 tokens.bin:
#   [0..8)   magic       — b"RMTKBIN1"
#   [8..12)  token_count — uint32 LE
#   [12..16) save_uuid_len — uint32 LE (length of uuid string in bytes, ≤64)
#   [16..16+save_uuid_len) save_uuid — utf-8 hex string
#   then aligned to 4-byte boundary, then token_count * 4 bytes of int32 LE
# A short fixed-prefix (magic + 2 lengths) reads in a single ``f.read(16)``;
# the variable uuid is a hex string so an operator can grep / diff snapshots
# without binary tooling.
_TOKENS_HEADER_FIXED_LEN = 16
_TOKENS_FORMAT_VERSION_IN_INDEX = 3  # bumped from 2

# Per-token serialization width is fixed at 4 bytes (int32 LE) regardless
# of ``array.array("i").itemsize`` — that attribute is platform-dependent
# (4 on POSIX 64-bit, 2 on some legacy Windows builds), and pinning a
# wire-format width is the only sound way to make tokens.bin portable
# across the heterogeneous fleet (codex r10-D systematic fix). Writer
# uses struct.pack into bytes; reader uses struct.unpack_from a slice.
_TOKEN_BYTES = 4

# mlx-lm's prompt-cache serializer forwards the flattened cache state directly
# to ``mx.save_safetensors``.  Safetensors cannot represent ``None`` or a
# zero-element MLX array: the former currently raises ``std::bad_cast`` and the
# latter raises ``Cannot serialize an empty array``.  DeepSeek V4 legitimately
# uses both shapes for optional pooling/remainder/overlap state, so encode those
# leaves as one-element sentinels and describe the original value in embedded
# metadata.  The transformation is persistence-only; live cache objects are
# never mutated.
_OPTIONAL_STATE_METADATA = "__rapid_mlx_optional_state_v1"
_VENDORED_STATE_METADATA = "__rapid_mlx_vendored_cache_classes_v1"


def _vendored_cache_class_names(cache: list[Any]) -> set[str]:
    """Return vendored cache types present in a possibly nested cache list."""
    found: set[str] = set()
    pending = list(cache)
    while pending:
        item = pending.pop()
        if type(item).__module__ in {
            "rapid_mlx.models.deepseek_v4_cache",
            "rapid_mlx.models.qwen4_exp_cache",
        }:
            found.add(type(item).__name__)
        pending.extend(getattr(item, "caches", ()))
    return found


def _save_prompt_cache_compat(path: str, cache: list[Any], metadata: dict[str, str]):
    """Save an mlx-lm cache, losslessly encoding optional/empty state leaves."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    cache_data = [c.state for c in cache]
    flat_data = list(tree_flatten(cache_data))
    optional: dict[str, dict[str, Any]] = {}
    encoded: dict[str, Any] = {}
    for key, value in flat_data:
        if value is None:
            optional[key] = {"kind": "none"}
            encoded[key] = mx.array([0], dtype=mx.uint8)
        elif hasattr(value, "size") and int(value.size) == 0:
            optional[key] = {"kind": "empty", "shape": list(value.shape)}
            # Preserve dtype in the sentinel itself; the loader uses it when
            # recreating the original zero-element shape.
            encoded[key] = mx.zeros((1,), dtype=value.dtype)
        else:
            encoded[key] = value

    vendored = _vendored_cache_class_names(cache)
    if not optional and not vendored:
        from mlx_lm.models.cache import save_prompt_cache

        return save_prompt_cache(path, cache, metadata=metadata)

    cache_info = [c.meta_state for c in cache]
    cache_classes = [type(c).__name__ for c in cache]
    embedded = dict(metadata)
    if optional:
        embedded[_OPTIONAL_STATE_METADATA] = json.dumps(optional, separators=(",", ":"))
    embedded[_VENDORED_STATE_METADATA] = json.dumps(sorted(vendored))
    cache_metadata = dict(tree_flatten([cache_info, embedded, cache_classes]))
    mx.save_safetensors(path, encoded, cache_metadata)


def _checkpoints_sidecar_path(entry_path: str) -> str:
    """``entry_K.safetensors`` -> ``entry_K_ckpt.safetensors``."""
    return entry_path[: -len(".safetensors")] + "_ckpt.safetensors"


def _save_checkpoints_sidecar(path: str, cache: list[Any]) -> bool:
    """Persist the hybrid recurrent-state checkpoints of ``cache``.

    Without them a restored hybrid entry can serve only requests that extend
    it exactly; with them a shorter request sharing its prefix (a session
    replayed from its first turn after a restart) snaps to the newest
    checkpoint instead of re-prefilling everything. Keys are
    ``"<layer>.<position>.<array>"``. Best effort: returns False (and leaves
    no file) when there is nothing to save or the write fails, and the entry
    itself is still committed.
    """
    import mlx.core as mx

    arrays: dict[str, Any] = {}
    anchor_positions: set[int] = set()
    for layer_idx, holder in enumerate(collect_checkpoints(cache)):
        if holder is None:
            continue
        if holder.anchor_position is not None:
            anchor_positions.add(holder.anchor_position)
        for position in holder.positions:
            for k, arr in enumerate(holder.arrays_at(position) or ()):
                arrays[f"{layer_idx}.{position}.{k}"] = arr
    if not arrays:
        return False
    try:
        metadata = {}
        if len(anchor_positions) == 1:
            metadata["anchor_position"] = str(next(iter(anchor_positions)))
        mx.save_safetensors(path, arrays, metadata)
        _fsync_file(path)
    except Exception as exc:
        logger.warning(f"[cache_persist] checkpoint sidecar not saved: {exc}")
        try:
            os.remove(path)
        except OSError:
            pass
        return False
    return True


def _attach_checkpoints_sidecar(path: str, cache: list[Any], num_tokens: int) -> int:
    """Re-attach checkpoints saved by :func:`_save_checkpoints_sidecar`.

    Every array must match the live layer's state slot in shape and dtype and
    every position must lie inside the entry; any mismatch drops ALL of the
    entry's checkpoints (the entry still loads and serves exact extensions),
    so a stale or foreign sidecar can never seed generation with wrong state.
    Returns the number of checkpoint positions attached.
    """
    import mlx.core as mx

    try:
        # mx.load mmaps lazily and reads zeros past EOF: a truncated sidecar
        # must be refused before any array is trusted (same rule as entries).
        if not _safetensors_is_complete(path):
            raise ValueError("body is short of its header's data range")
        loaded, metadata = mx.load(path, return_metadata=True)
        anchor_raw = metadata.get("anchor_position") if metadata else None
        anchor_position = int(anchor_raw) if anchor_raw is not None else None
        grouped: dict[int, dict[int, dict[int, Any]]] = {}
        for key, arr in loaded.items():
            layer_s, pos_s, k_s = key.split(".")
            grouped.setdefault(int(layer_s), {}).setdefault(int(pos_s), {})[
                int(k_s)
            ] = arr
        holders: list[StateCheckpoints | None] = [None] * len(cache)
        position_sets = set()
        for layer_idx, by_pos in grouped.items():
            layer = cache[layer_idx]
            if not is_recurrent_layer(layer):
                raise ValueError(f"layer {layer_idx} is not recurrent")
            live = layer.cache
            items = []
            for position, by_k in by_pos.items():
                if not 0 < position <= num_tokens:
                    raise ValueError(f"position {position} outside entry")
                if sorted(by_k) != list(range(len(live))):
                    raise ValueError(f"layer {layer_idx} array count mismatch")
                for k, arr in by_k.items():
                    ref = live[k]
                    if ref is None or arr.shape != ref.shape or arr.dtype != ref.dtype:
                        raise ValueError(f"layer {layer_idx} slot {k} shape/dtype")
                items.append((position, tuple(by_k[k] for k in range(len(live)))))
            holders[layer_idx] = StateCheckpoints(
                items, anchor_position=anchor_position
            )
            position_sets.add(frozenset(by_pos))
        recurrent = [i for i, layer in enumerate(cache) if is_recurrent_layer(layer)]
        if len(position_sets) != 1 or sorted(grouped) != recurrent:
            raise ValueError("checkpoints do not cover every recurrent layer")
    except Exception as exc:
        logger.warning(f"[cache_persist] ignoring checkpoint sidecar {path}: {exc}")
        return 0
    attach_checkpoints(cache, holders, max_position=num_tokens)
    return len(next(iter(position_sets)))


def _load_prompt_cache_compat(path: str) -> list[Any]:
    """Load prompt caches written by either mlx-lm or the optional-state codec."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    arrays, flat_metadata = mx.load(path, return_metadata=True)
    metadata_tree = tree_unflatten(list(flat_metadata.items()))
    info, metadata, classes = metadata_tree
    marker = metadata.get(_OPTIONAL_STATE_METADATA) if metadata else None
    optional = json.loads(marker) if marker else {}
    flat_arrays = dict(arrays.items())
    for key, spec in optional.items():
        sentinel = flat_arrays.get(key)
        if sentinel is None:
            raise ValueError(f"optional-state sentinel {key!r} is missing")
        kind = spec.get("kind")
        if kind == "none":
            flat_arrays[key] = None
        elif kind == "empty":
            shape = tuple(int(dim) for dim in spec.get("shape", ()))
            if not shape or all(dim > 0 for dim in shape):
                raise ValueError(f"invalid empty-array shape for {key!r}: {shape!r}")
            flat_arrays[key] = mx.zeros(shape, dtype=sentinel.dtype)
        else:
            raise ValueError(f"unknown optional-state kind for {key!r}: {kind!r}")
    states = tree_unflatten(list(flat_arrays.items()))

    # Reconstruct nested CacheList objects through a per-call registry.  Do not
    # patch mlx-lm module globals: another thread may be loading an ordinary
    # upstream cache at the same time.  New files carry an explicit vendored
    # type discriminator.  For legacy files, fall back to a vendored class only
    # when mlx-lm has no class by that name.
    import mlx_lm.models.cache as mlx_cache

    registry = _vendored_cache_registry()
    declared_vendored = set(json.loads(metadata.get(_VENDORED_STATE_METADATA, "[]")))

    def restore(name, state, meta_state):
        if name == "CacheList":
            obj = mlx_cache.CacheList.__new__(mlx_cache.CacheList)
            nested_classes, nested_meta = meta_state
            obj.caches = [
                restore(nested_name, nested_state, nested_meta_state)
                for nested_name, nested_state, nested_meta_state in zip(
                    nested_classes, state, nested_meta
                )
            ]
            return obj
        upstream = getattr(mlx_cache, name, None)
        cls = (
            registry[name]
            if name in registry and (name in declared_vendored or upstream is None)
            else upstream
        )
        if cls is None:
            raise ValueError(f"unknown prompt-cache class {name!r}")
        return cls.from_state(state, meta_state)

    return [
        restore(name, state, meta_state)
        for name, state, meta_state in zip(classes, states, info)
    ]


def _write_tokens_bin_v3(path: str, tokens: list[int], save_uuid: str) -> None:
    """Write tokens.bin with magic + length + save_uuid + int32 LE tokens.

    File layout pinned at _TOKENS_HEADER_FIXED_LEN-byte fixed prefix
    followed by a variable-length uuid string and the token payload —
    see module-level "Persist-format pinning" comment for the full
    layout description.

    Atomic on the fd close + os.fsync — the caller is responsible for
    fsyncing the containing directory after this returns. Raises on any
    write error (caller's outer try/except converts to a per-entry
    skip + WARN).
    """
    import struct as _struct

    uuid_bytes = save_uuid.encode("ascii")
    if len(uuid_bytes) > 64:
        # Defensive: uuid is always 32 hex chars in our writer, but cap
        # at 64 so a future widening can't blow past a sane reader bound.
        raise ValueError(
            f"save_uuid too long for tokens.bin header ({len(uuid_bytes)} > 64)"
        )
    header = _TOKENS_MAGIC + _struct.pack("<II", len(tokens), len(uuid_bytes))
    assert len(header) == _TOKENS_HEADER_FIXED_LEN, "fixed-prefix length drift"
    # Pack tokens via struct so the wire format is independent of
    # ``array.array("i").itemsize`` on this host. A single struct.pack
    # with ``count * 4`` bytes is faster than per-token packing for the
    # common 100-10K-token range — uses CPython's tightly-vectorized
    # bulk path.
    payload = _struct.pack(f"<{len(tokens)}i", *tokens)
    with open(path, "wb") as f:
        f.write(header)
        f.write(uuid_bytes)
        f.write(payload)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            # Same non-fatal logic as the legacy path — the verify loop
            # in save_to_disk catches files that vanished after we wrote
            # them.
            pass


def _peek_tokens_bin_header(path: str) -> tuple[int | None, str | None, str]:
    """Read just the v3 header of a tokens.bin (magic + length + uuid).

    Returns ``(token_count, save_uuid, reject_reason)``. On any
    structural / IO problem returns ``(None, None, reason)``.

    Used by :meth:`MemoryAwarePrefixCache.save_to_disk`'s post-write
    self-verify pass — see R12-T1 in the docstring there. The fast
    path reads at most ``_TOKENS_HEADER_FIXED_LEN + 64`` bytes (16
    fixed + bounded uuid) and skips the int32 LE token payload so
    a 100-entry verify against a 2.6 GB on-disk snapshot completes
    in milliseconds rather than seconds.

    Pinned to the v3 wire format only — legacy v2 sidecars never
    carried magic / length / uuid, so the post-write check is moot
    for them (they're never written by the current writer). Returns
    ``(None, None, "missing v3 magic")`` for a v2-shaped file; the
    caller treats that as a structural reject in the verify pass.

    Kept structurally close to ``_read_tokens_bin`` so a future tweak
    to the wire format only has to touch the per-field offsets once.
    """
    import struct as _struct

    try:
        with open(path, "rb") as f:
            head = f.read(_TOKENS_HEADER_FIXED_LEN)
            if len(head) < _TOKENS_HEADER_FIXED_LEN:
                return None, None, "tokens.bin truncated at fixed prefix"
            if head[: len(_TOKENS_MAGIC)] != _TOKENS_MAGIC:
                return None, None, "tokens.bin missing v3 magic"
            token_count, uuid_len = _struct.unpack("<II", head[len(_TOKENS_MAGIC) :])
            if uuid_len > 64:
                return None, None, (f"save_uuid_len {uuid_len} exceeds bound 64")
            uuid_bytes = f.read(uuid_len)
            if len(uuid_bytes) != uuid_len:
                return (
                    None,
                    None,
                    (f"save_uuid short read ({len(uuid_bytes)}/{uuid_len})"),
                )
            return token_count, uuid_bytes.decode("ascii", errors="replace"), ""
    except OSError as exc:
        return None, None, f"open/read failed: {exc}"


def _read_tokens_bin(
    path: str, expected_num_tokens: int, expected_save_uuid: str | None
) -> tuple[list[int] | None, str]:
    """Read tokens.bin. Returns (tokens, reject_reason).

    Detects v3 magic at offset 0:
      * magic present → enforce length prefix + save_uuid (when provided)
        + int32-LE payload size; any mismatch returns (None, reason).
      * magic absent → fall through to legacy path: read
        ``expected_num_tokens`` ints via ``array.array("i")``. Only used
        for v2 index.json files (no save_uuid claim). Preserves
        byte-exact single-cycle round-trip behavior for in-flight
        upgrades.

    ``reject_reason`` is empty string on success. Never raises for
    structural mismatches — the caller treats reject_reason as a
    skip + bump-metric signal. Raises only on truly unexpected I/O
    failures.
    """
    import struct as _struct

    with open(path, "rb") as f:
        head = f.read(_TOKENS_HEADER_FIXED_LEN)
        if len(head) < len(_TOKENS_MAGIC):
            return None, "tokens.bin shorter than magic length"
        if head[: len(_TOKENS_MAGIC)] != _TOKENS_MAGIC:
            # Magic absent. ONLY legitimate when the file-level index
            # advertised no save_uuid (v2 legacy layout). If the index
            # claimed v3 but this tokens.bin lacks the magic, that's a
            # mid-rewrite or external clobber — fail closed instead of
            # silently falling through to legacy int-array decode,
            # which would feed the loader 60 bytes of header content
            # as "tokens" (codex r10-D round-2 BLOCKING — fall-through
            # could re-expose the silent-mis-decode bug R10-D exists
            # to prevent).
            if expected_save_uuid is not None:
                return None, (
                    "tokens.bin missing v3 magic but index.json declared "
                    f"save_uuid={expected_save_uuid!r}"
                )
            # Legacy v2 path — enforce the same exact-size invariant
            # the pre-R10-D loader did (codex round 2 HIGH: a v2
            # sidecar with trailing garbage was silently accepted by
            # `array.fromfile`; preserve the historic "size mismatch
            # = corruption" contract so existing BUG A defenses don't
            # regress).
            try:
                actual_size = os.fstat(f.fileno()).st_size
            except OSError as exc:
                return None, f"legacy tokens.bin stat failed: {exc}"
            expected_size = expected_num_tokens * _TOKEN_BYTES
            if actual_size != expected_size:
                return None, (
                    f"legacy tokens.bin size mismatch "
                    f"(expected {expected_size} bytes for "
                    f"{expected_num_tokens} tokens, got {actual_size})"
                )
            f.seek(0)
            import array as _array

            arr = _array.array("i")
            try:
                arr.fromfile(f, expected_num_tokens)
            except (EOFError, OSError) as exc:
                return None, f"legacy tokens.bin short read: {exc}"
            return list(arr), ""

        if len(head) < _TOKENS_HEADER_FIXED_LEN:
            return None, "tokens.bin truncated after magic"
        token_count, uuid_len = _struct.unpack("<II", head[len(_TOKENS_MAGIC) :])
        if uuid_len > 64:
            return None, f"save_uuid_len {uuid_len} exceeds bound 64"
        if token_count != expected_num_tokens:
            # Length-prefix off-by-one / drift — exactly the failure
            # mode the spec called out (entry's payload was rewritten
            # with a different cycle's tokens; index.json never caught
            # up).
            return None, (
                f"length prefix mismatch: tokens.bin says {token_count}, "
                f"index.json says {expected_num_tokens}"
            )
        uuid_bytes = f.read(uuid_len)
        if len(uuid_bytes) != uuid_len:
            return None, f"save_uuid short read ({len(uuid_bytes)}/{uuid_len})"
        on_disk_uuid = uuid_bytes.decode("ascii", errors="replace")
        if expected_save_uuid is not None and on_disk_uuid != expected_save_uuid:
            # Orphan from a previous cycle — exactly the multi-cycle
            # drift scenario. Skip cleanly so the loader doesn't pair
            # the index's "entry K" claim with another save's bytes.
            return None, (
                f"save_uuid mismatch: tokens.bin={on_disk_uuid!r} "
                f"index={expected_save_uuid!r}"
            )
        payload_bytes_expected = token_count * _TOKEN_BYTES
        payload = f.read(payload_bytes_expected)
        if len(payload) != payload_bytes_expected:
            return None, (
                f"payload short read ({len(payload)}/{payload_bytes_expected})"
            )
        # R10-D codex round 2 HIGH: enforce "no trailing bytes" so the
        # v3 wire format is unambiguous. A v3 sidecar that decoded
        # cleanly through the header + payload but carried EXTRA bytes
        # past EOF would otherwise be silently accepted; that's
        # exactly the per-entry corruption signature R10-D was built
        # to catch (a length-prefix that disagrees with the on-disk
        # size). Read one more byte — any non-empty trailing read is
        # a structural reject.
        trailing = f.read(1)
        if trailing:
            return None, (
                "v3 tokens.bin has unexpected trailing bytes past "
                f"declared payload (token_count={token_count}, "
                f"payload={payload_bytes_expected} bytes)"
            )
        try:
            tokens = list(_struct.unpack_from(f"<{token_count}i", payload, 0))
        except _struct.error as exc:
            return None, f"struct.unpack_from failed: {exc}"
        return tokens, ""


# Shutdown-save throughput probe. The save loop predicts each entry's write
# time before starting it; with no sample yet it used a fixed 150 MB/s floor,
# which predicts ~6.4 s for one ~1 GB agent-session entry and skips it under
# the 3.5 s SIGTERM budget even though an Apple SSD writes it in ~1 s. A small
# measured write (fsynced, then halved for serialization overhead) replaces
# the guess whenever the disk is demonstrably faster than the floor.
_THROUGHPUT_PROBE_BYTES = 16 * _BYTES_PER_MB
_THROUGHPUT_PROBE_SAFETY = 0.5
# A 16 MiB write can land in the page cache at several GB/s while a real
# ~1 GB entry (Metal -> safetensors + fsync) measured 700-1300 MB/s, so the
# probe only ever lifts the first prediction up to this ceiling; later
# entries use the throughput observed on the real writes.
_THROUGHPUT_PROBE_MAX_BYTES_PER_SEC = 600 * _BYTES_PER_MB


def _probe_write_bytes_per_sec(directory: str) -> float:
    """Measured, safety-discounted write+fsync throughput; ``0.0`` on failure."""
    import time as _time

    path = os.path.join(directory, ".throughput_probe")
    chunk = os.urandom(_BYTES_PER_MB)
    try:
        t0 = _time.monotonic()
        with open(path, "wb") as f:
            for _ in range(_THROUGHPUT_PROBE_BYTES // _BYTES_PER_MB):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        elapsed = _time.monotonic() - t0
    except OSError as exc:
        logger.debug(f"[cache_persist] throughput probe failed: {exc}")
        return 0.0
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return _THROUGHPUT_PROBE_BYTES / max(elapsed, 1e-6) * _THROUGHPUT_PROBE_SAFETY


# Free-disk reserve for prefix-cache persistence. The save loop used to write
# every live entry with no look at the volume, so a normal restart could take
# a tight disk to 0 bytes free (multi-GB snapshots are routine). Each entry is
# now admitted only if writing it leaves at least this much free; the default
# matches the "very low" disk threshold ``rapid-mlx doctor`` reports. ``0``
# disables the check. Best effort: space is measured before each write, not
# reserved, so another writer can still take it while an entry is written.
PREFIX_CACHE_MIN_FREE_DISK_BYTES_ENV = "RAPID_MLX_PREFIX_CACHE_MIN_FREE_DISK_BYTES"
_DEFAULT_PERSIST_MIN_FREE_DISK_BYTES = 5 * 1024 * _BYTES_PER_MB


# Directory of a model's evicted entries: its snapshot directory plus this.
TIER_SUFFIX = ".tier-v2"


def _resolve_persist_min_free_disk_bytes() -> int:
    """Free-disk reserve a persist must leave; ``0`` disables the check."""
    raw = os.environ.get(PREFIX_CACHE_MIN_FREE_DISK_BYTES_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_PERSIST_MIN_FREE_DISK_BYTES
    try:
        value = int(raw.strip())
        if value < 0:
            raise ValueError(raw)
        return value
    except ValueError:
        logger.warning(
            f"[cache_persist] invalid {PREFIX_CACHE_MIN_FREE_DISK_BYTES_ENV}="
            f"{raw!r}; falling back to default "
            f"{_DEFAULT_PERSIST_MIN_FREE_DISK_BYTES}"
        )
        return _DEFAULT_PERSIST_MIN_FREE_DISK_BYTES


# Bytes an entry puts on disk beyond its cache arrays: safetensors header,
# tokens.bin header, its ``index.json`` row and filesystem block rounding.
_PERSIST_ENTRY_OVERHEAD_BYTES = _BYTES_PER_MB


def _persist_entry_disk_bytes(persist_cache: list[Any], num_tokens: int) -> int:
    """Conservative on-disk size of one persisted entry (all of its files).

    ``estimate_kv_cache_memory`` already charges the entry its hybrid
    recurrent-state checkpoints, so the checkpoint sidecar is covered.
    """
    return (
        estimate_kv_cache_memory(persist_cache)
        + 4 * num_tokens
        + _PERSIST_ENTRY_OVERHEAD_BYTES
    )


def _persistable_cache(cache: list[Any]) -> list[Any]:
    """Save standard quantized layers in their dequantized form."""
    from mlx_lm.models.cache import QuantizedKVCache

    return (
        _dequantize_cache(cache)
        if any(isinstance(layer, QuantizedKVCache) for layer in cache)
        else cache
    )


def _write_persisted_entry(entry_path, tokens_path, cache, tokens, save_uuid) -> bool:
    _save_prompt_cache_compat(
        entry_path, cache, metadata={"num_tokens": str(len(tokens))}
    )
    try:
        _fsync_file(entry_path)
    except OSError as exc:
        logger.debug("[cache_persist] fsync(%s) failed: %s", entry_path, exc)
    _write_tokens_bin_v3(tokens_path, list(tokens), save_uuid)
    return _save_checkpoints_sidecar(_checkpoints_sidecar_path(entry_path), cache)


def _lengths(cache: list[Any]) -> list[int]:
    """Tokens held by each layer that counts them; recurrent ones do not."""
    offsets = (getattr(layer, "offset", None) for layer in cache)
    return [offset for offset in offsets if isinstance(offset, int)]


def _load_persisted_entry(
    entry_path, num_tokens, checkpoints, join=lambda cache: cache
) -> list[Any]:
    cache: list[Any] = join(_load_prompt_cache_compat(entry_path))
    # Every layer: the first one of a hybrid model is often recurrent.
    offset = next((n for n in _lengths(cache) if n != num_tokens), None)
    if offset is not None:
        raise ValueError(f"cache offset ({offset}) != tokens length ({num_tokens})")
    if checkpoints:
        _attach_checkpoints_sidecar(
            _checkpoints_sidecar_path(entry_path), cache, num_tokens
        )
    return cache


def _persist_index_row_bytes(row: dict[str, Any]) -> int:
    """Upper bound on what one entry row adds to ``index.json``.

    The index is written once, after every entry, so the rows of entries
    already admitted are still owed to the volume while later entries are
    being checked. Serialising at the row's nesting depth plus slack for
    the separator keeps this at or above the bytes the final dump emits.
    """
    return len(json.dumps(row, indent=6)) + 16


def _free_disk_bytes(directory: str) -> int | None:
    """Free bytes on the volume holding ``directory``; ``None`` if unknown."""
    import shutil

    try:
        return shutil.disk_usage(directory).free
    except OSError as exc:
        logger.debug(f"[cache_persist] free-space probe failed: {exc}")
        return None


def _first_write_bytes_per_sec(
    directory: str, floor: float, min_free_disk: int
) -> float:
    """Write rate to predict a budgeted save's first entry with.

    ``floor`` still wins on a disk slower than it. The probe is a real write,
    so it is skipped when it would itself cross the free-disk reserve.
    """
    if min_free_disk > 0:
        free = _free_disk_bytes(directory)
        if free is not None and free - _THROUGHPUT_PROBE_BYTES < min_free_disk:
            return floor
    measured = _probe_write_bytes_per_sec(directory)
    return max(floor, min(measured, _THROUGHPUT_PROBE_MAX_BYTES_PER_SEC))


def _remove_entry_files(*paths: str) -> None:
    """Best-effort removal of one entry's (possibly partial) files."""
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


def _fsync_file(path: str) -> None:
    """Flush a file's contents to disk.

    R8-M7 codex r1 BLOCKING #3: ``_fsync_dir`` alone is insufficient —
    the dir fsync only commits directory metadata (file entries +
    names), not the file body. A file whose contents are still in the
    page cache can survive a dir-fsync rename and surface as empty
    / partial on a hard reset. This helper opens the file read-only
    and calls ``os.fsync`` to force the body durable BEFORE the
    rename commits.

    Opens read-only so we don't disturb the file's mtime / atime;
    fsync on a read-only fd is allowed on POSIX (some platforms
    require write but Linux/macOS accept either). Errors propagate
    so the caller can decide non-fatal vs hard-fail.
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: str) -> None:
    """Flush directory metadata to disk.

    R8-M7: the persist commit phase relies on ``os.rename`` being
    atomic relative to a subsequent crash. POSIX guarantees
    rename-atomicity at the metadata level, but the contents of the
    files INSIDE the staging dir (entry safetensors + index.json) may
    still be buffered in the kernel page cache when the rename
    commits. Without ``fsync`` on the directory, a power loss / OOM
    kill / kernel panic between the rename and the periodic flush
    can leave the renamed dir pointing at empty / partial files —
    observed on Linux ext4 with ``data=writeback`` mount option;
    macOS APFS is more conservative but the fsync is still a
    correctness invariant.

    POSIX-only; on Windows there is no equivalent directory fsync
    (the filesystem journals dir metadata differently) and we
    silently no-op. The caller catches OSError, so an unsupported
    platform doesn't break the save.

    Implementation detail: open with ``O_RDONLY`` because ``O_DIRECTORY``
    is not available on every platform (and Python's ``os.open`` does
    accept opening a dir RDONLY on POSIX). ``os.fsync`` on the
    returned fd is what flushes the dir's metadata journal entry.
    """
    if not hasattr(os, "O_DIRECTORY") and os.name == "nt":
        # Windows: no directory-fsync equivalent. The recovery path
        # in load_from_disk is the fall-back; skip silently.
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _adapt_should_abort(predicate):
    """Adapt a ``should_abort`` predicate to the one-arg contract.

    The forward-looking shape ``Callable[[float], bool]`` is the new
    contract, but external callers / older fixtures may pass a
    zero-arg ``Callable[[], bool]`` from the round-1 docstring.
    Inspect the signature once and return a normalized
    ``Callable[[float], bool]`` that calls the inner predicate
    correctly. ``None`` passes through unchanged.

    Codex PR #667 round 3 BLOCKING-2: round-2 unconditionally called
    ``should_abort(predicted_sec)`` which raises ``TypeError`` against
    zero-arg predicates documented in the previous contract.
    """
    if predicate is None:
        return None

    import inspect

    try:
        sig = inspect.signature(predicate)
    except (TypeError, ValueError):
        # Builtin / C-extension / partial — assume positional one-arg
        # shape (it's the contract going forward); a runtime TypeError
        # on invocation is no worse than what callers got before.
        return lambda predicted_sec: predicate(predicted_sec)

    # Classify the predicate's calling convention. Codex PR #667 round
    # 4 BLOCKING-1: a naive "accepts ANY arg" check sent keyword-only
    # and ``**kwargs``-only callables down the positional path, which
    # raises ``TypeError`` on the very first call — defeating the
    # whole point of the adapter. We have to distinguish the call
    # shape, not just "accepts something".
    accepts_positional = False
    accepts_keyword_only_predicted_sec = False
    has_var_kwargs = False
    for p in sig.parameters.values():
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            accepts_positional = True
        elif p.kind == inspect.Parameter.KEYWORD_ONLY:
            if p.name == "predicted_sec":
                accepts_keyword_only_predicted_sec = True
        elif p.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kwargs = True

    if accepts_positional:
        # ``def pred(p)`` / ``def pred(p, **kw)`` / ``def pred(*args)``
        # — positional is the natural shape.
        return lambda predicted_sec: predicate(predicted_sec)
    if accepts_keyword_only_predicted_sec or has_var_kwargs:
        # ``def pred(*, predicted_sec=0.0)`` — must use the keyword.
        # ``def pred(**kw)`` — keyword is the only shape it accepts;
        # the predicate may or may not look for ``predicted_sec`` in
        # ``kw``, but passing it by name is the contract.
        return lambda predicted_sec: predicate(predicted_sec=predicted_sec)
    # Zero parameters → call with no args (round-1 documented shape).
    return lambda predicted_sec: predicate()


def _safetensors_is_complete(path: str) -> bool:
    """Validate a safetensors file is at least as long as its header claims.

    Catches the body-truncated case that ``mx.load`` happily mmaps over —
    a partial KV file that returns zeros at the missing positions and only
    blows up much later with a wrong-output bug. Cheap: reads ≤ a few KB.

    File layout (per safetensors spec):
        [8 bytes LE uint64: header_len]
        [header_len bytes: JSON header with data_offsets per tensor]
        [tensor data]

    Returns False on any structural problem (caller should drop the entry).
    """
    parsed = _read_safetensors_header(path)
    if parsed is None:
        return False
    header, header_len = parsed
    try:
        size = os.path.getsize(path)
        max_end = 0
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            offsets = meta.get("data_offsets") if isinstance(meta, dict) else None
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(x, int) for x in offsets)
                or offsets[0] < 0
                or offsets[1] < offsets[0]
            ):
                return False
            if offsets[1] > max_end:
                max_end = offsets[1]
        return size >= 8 + header_len + max_end
    except (OSError, ValueError, struct.error, AttributeError, TypeError):
        return False


def _read_safetensors_header(path: str) -> tuple[dict, int] | None:
    """Parse a safetensors header without loading any tensor data.

    Returns ``(header_dict, header_len_bytes)`` on success, or ``None`` if
    the file is structurally invalid. Both values are needed by
    :func:`_safetensors_is_complete` to compute the absolute end-of-data
    offset; :func:`_safetensors_cache_classes` ignores ``header_len``.
    Returning both from one read avoids opening the file twice.
    """
    try:
        size = os.path.getsize(path)
        if size < 8:
            return None
        with open(path, "rb") as f:
            header_len_bytes = f.read(8)
            if len(header_len_bytes) != 8:
                return None
            header_len = struct.unpack("<Q", header_len_bytes)[0]
            if header_len <= 0 or 8 + header_len > size:
                return None
            header_bytes = f.read(header_len)
            if len(header_bytes) != header_len:
                return None
        header = json.loads(header_bytes)
        if not isinstance(header, dict):
            return None
        return header, header_len
    except (OSError, ValueError, struct.error, AttributeError, TypeError):
        return None


def _safetensors_cache_classes(path: str) -> list[str]:
    """Read mlx-lm cache class names from a safetensors prompt-cache file.

    ``mlx_lm.models.cache.save_prompt_cache`` writes per-layer class names
    under metadata keys of the form ``"2.{layer_idx}"``. This reads them
    back without instantiating the cache — needed to gate disk-cache
    loading on cache-type compatibility (see Bug B in #198).

    Returns ``[]`` if the file is unreadable, has no metadata, or has no
    ``2.*`` keys. The caller treats ``[]`` as "permissive — assume
    ``KVCache``" for backward compat with files saved before the
    in-index ``cache_types`` field existed; that's safe today because
    every mlx-lm version we depend on writes the ``2.*`` metadata, so
    an actually-quantized file always yields a non-empty list. If a
    future mlx-lm changes the metadata key layout this will silently
    misclassify quantized files as KVCache and re-expose Bug A — emit
    a one-time WARNING when the metadata block exists but yields no
    ``2.*`` keys, so format drift is at least visible in logs.
    """
    parsed = _read_safetensors_header(path)
    if parsed is None:
        return []
    header, _ = parsed
    meta = header.get("__metadata__")
    if not isinstance(meta, dict):
        return []
    layer_classes: dict[int, str] = {}
    for k, v in meta.items():
        if not isinstance(k, str) or not k.startswith("2."):
            continue
        try:
            idx = int(k.split(".", 1)[1])
        except (IndexError, ValueError):
            continue
        if isinstance(v, str) and v:
            layer_classes[idx] = v
    if not layer_classes and meta:
        # Header has metadata but no recognizable per-layer class keys —
        # likely a future mlx-lm format change. Surface it so the cause
        # is diagnosable without parsing the safetensors by hand.
        logger.warning(
            f"[cache_persist] {path}: safetensors __metadata__ present "
            f"but no '2.*' cache-class keys found "
            f"(meta_keys={sorted(meta)[:8]}...) — assuming plain KVCache; "
            f"if this file was actually quantized, the entry may crash "
            f"the scheduler at fetch (#198 BUG A)"
        )
    return [layer_classes[i] for i in sorted(layer_classes)]


def _cache_classes_compatible(
    class_names: list[str], config: MemoryCacheConfig
) -> tuple[bool, str]:
    """Check whether a persisted cache is loadable under the current config.

    Reasoning (see #198 BUG B):

    * ``KVCache`` / ``MambaCache`` / etc. — always loadable. Under
      ``kv_quantize`` or ``kv_turboquant`` the next ``store()`` call
      will recompress; until then they pass through fetch unchanged.
    * ``QuantizedKVCache`` — only loadable when ``kv_quantize=True``.
      The dequantize path in ``_decompress_cache`` is guarded on the
      flag; under any other config the tuple-form ``keys`` reach the
      scheduler and crash (#198 BUG A's downstream symptom).
    * ``TurboQuantKVCache`` — only loadable when ``kv_turboquant=True``.
      In practice never persisted (no ``state`` attribute), so this
      branch is defensive.

    Returns ``(is_compatible, reason)``. ``reason`` is empty when ok.
    """
    if not class_names:
        # Backward compat: pre-cache_type files have no class info. Assume
        # KVCache (the only thing all earlier rapid-mlx versions wrote).
        # Always compatible.
        return True, ""
    for cn in class_names:
        if cn == "QuantizedKVCache" and not config.kv_quantize:
            return (
                False,
                f"persisted {cn} requires --kv-cache-quantization "
                "(current config does not enable it)",
            )
        if cn == "TurboQuantKVCache" and not config.kv_turboquant:
            return (
                False,
                f"persisted {cn} requires --kv-cache-turboquant "
                "(current config does not enable it)",
            )
    return True, ""


def _get_available_memory() -> int:
    """
    Get available system memory in bytes.

    Returns:
        Available memory in bytes, or 0 if detection fails.
    """
    try:
        import psutil

        return psutil.virtual_memory().available
    except ImportError:
        logger.warning("psutil not installed, using fallback memory limit")
        return 0
    except Exception as e:
        logger.warning(f"Failed to detect available memory: {e}")
        return 0


# Name of the env var operators set to bound the prefix-cache memory.
# Exported so the metrics route, config dumps, and the tests can refer
# to a single canonical string.
PREFIX_CACHE_MAX_BYTES_ENV = "RAPID_MLX_PREFIX_CACHE_MAX_BYTES"


def _resolve_env_cache_max_bytes() -> int:
    """Read ``RAPID_MLX_PREFIX_CACHE_MAX_BYTES`` from the environment.

    Returns the parsed integer when the env var is set to a positive
    integer; ``0`` for any other shape (unset, blank, non-integer, or
    non-positive). The caller treats ``0`` as "no override" and falls
    through to the legacy heuristic. Out-of-shape values are logged
    once per process so a misconfigured operator gets a visible
    diagnostic without flooding subsequent reconfigs.
    """
    raw = os.environ.get(PREFIX_CACHE_MAX_BYTES_ENV)
    if raw is None:
        return 0
    raw = raw.strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError:
        global _ENV_CACHE_MAX_BYTES_PARSE_WARNED
        if not _ENV_CACHE_MAX_BYTES_PARSE_WARNED:
            _ENV_CACHE_MAX_BYTES_PARSE_WARNED = True
            logger.warning(
                "%s=%r is not a valid integer; ignoring and falling back "
                "to the heuristic limit.",
                PREFIX_CACHE_MAX_BYTES_ENV,
                raw,
            )
        return 0
    if value <= 0:
        return 0
    return value


# Once-per-process flag so an operator who set ``RAPID_MLX_PREFIX_CACHE_MAX_BYTES``
# to garbage (e.g. ``"5GB"`` instead of bytes) sees the warning once and
# the cache silently falls through to the heuristic instead of spamming
# the log on every reconfig.
_ENV_CACHE_MAX_BYTES_PARSE_WARNED = False


def _array_memory(arr) -> int:
    """
    Estimate array memory from shape+dtype without triggering lazy eval.

    Accessing .nbytes on a lazy MLX array forces evaluation of the entire
    computation graph, causing a VRAM spike. This function uses shape and
    dtype metadata (which are always available without eval) to compute
    the same value.

    Args:
        arr: An MLX array or similar object.

    Returns:
        Estimated memory in bytes.
    """
    if arr is None:
        return 0
    if hasattr(arr, "shape") and hasattr(arr, "dtype"):
        dtype = arr.dtype
        if hasattr(dtype, "size"):
            return math.prod(arr.shape) * dtype.size
    # Fallback for non-MLX arrays or objects without shape/dtype
    if hasattr(arr, "nbytes"):
        return arr.nbytes
    return 0


def _state_memory(state: Any) -> int:
    """Recursively sum array bytes in a cache layer's ``state``.

    ``state`` shapes seen in the wild (mlx-lm 0.29+):
      * ``KVCache.state``          → ``(keys, values)`` — two arrays.
      * ``ArraysCache.state``      → ``list[array]`` of ANY length (e.g.
        ``[conv_state, recurrent_state]`` for GatedDeltaNet, but the size
        is model-defined — issue #1103 found sizes != 2 silently counted
        as 0 bytes under the old ``keys, values = state`` unpack).
      * ``CacheList.state``        → ``[c.state for c in caches]`` — a
        NESTED list of the above. The old unpack "succeeded" on a
        two-cache ``CacheList`` and then counted 0 bytes for both halves
        (lists have no shape/dtype/nbytes), so recurrent-state entries
        escaped the byte ledger entirely — the eviction budget never saw
        the very entries #1025 needed it to reclaim.
    """
    if state is None:
        return 0
    if isinstance(state, (list, tuple)):
        return sum(_state_memory(s) for s in state)
    return _array_memory(state)


def _flatten_state(state: Any) -> list[Any]:
    if state is None:
        return []
    if isinstance(state, (list, tuple)):
        return [a for s in state for a in _flatten_state(s)]
    return [state]


def _shared_state_arrays(cache: list[Any]) -> tuple[tuple[tuple[Any, int], ...], int]:
    """Recurrent-state arrays of ``cache`` that other entries may also hold.

    MLX arrays are immutable, so the recurrent state of a hybrid layer and
    its checkpoints are held by reference: an entry stored at a later
    position of the same prompt carries the very same checkpoint arrays, and
    an entry's own state can be one of its checkpoints. Returns the distinct
    ``(array, bytes)`` pairs and the bytes :func:`estimate_kv_cache_memory`
    charged for all their occurrences, so the cache ledger can charge each
    array once however many entries hold it.
    """
    distinct: dict[int, tuple[Any, int]] = {}
    charged = 0
    for layer, holder in zip(cache, collect_checkpoints(cache), strict=True):
        if not is_recurrent_layer(layer):
            continue
        arrays = _flatten_state(layer.state)
        if holder is not None:
            arrays.extend(holder.arrays())
        for arr in arrays:
            size = _array_memory(arr)
            charged += size
            distinct.setdefault(id(arr), (arr, size))
    return tuple(distinct.values()), charged


def estimate_kv_cache_memory(cache: list[Any]) -> int:
    """
    Estimate memory usage of a KV cache in bytes.

    This function inspects MLX arrays in the cache and calculates their
    total memory footprint using shape+dtype metadata to avoid triggering
    lazy evaluation (which would cause a VRAM spike).

    Args:
        cache: List of layer cache objects, each containing keys/values tensors.

    Returns:
        Estimated memory usage in bytes.
    """
    if not cache:
        return 0

    # Recurrent-state checkpoints ride on hybrid layers (shared, never
    # duplicated across copies) and are charged to the entry that holds them.
    total_bytes = checkpoint_bytes(cache)

    for layer_cache in cache:
        if layer_cache is None:
            continue
        # TurboQuantKVCache: has values_compressed instead of values
        from .turboquant import TurboQuantKVCache

        if isinstance(layer_cache, TurboQuantKVCache):
            total_bytes += layer_cache.memory_bytes
            continue
        # Handle different cache object types
        # Check dict first since dicts have .keys() method that would match below
        if isinstance(layer_cache, dict) and "state" in layer_cache:
            # Extracted state dict
            keys, values = layer_cache["state"]
            total_bytes += _array_memory(keys)
            total_bytes += _array_memory(values)
        # Handle QuantizedKVCache: keys/values are tuples of (data, scales, biases)
        elif hasattr(layer_cache, "keys") and isinstance(
            getattr(layer_cache, "keys", None), (list, tuple)
        ):
            for arr in layer_cache.keys:
                total_bytes += _array_memory(arr)
            for arr in layer_cache.values:
                total_bytes += _array_memory(arr)
            continue
        elif hasattr(layer_cache, "state") and not isinstance(layer_cache, dict):
            # Cache with a ``state`` property: ``(keys, values)`` for KV
            # classes, an N-array list for ``ArraysCache``, or a nested
            # list for ``CacheList``. Summed recursively so recurrent-state
            # arrays are counted instead of silently contributing 0 bytes
            # (#1103 — they previously escaped the eviction byte ledger).
            try:
                total_bytes += _state_memory(layer_cache.state)
            except (TypeError, ValueError):
                pass
        elif hasattr(layer_cache, "keys") and hasattr(layer_cache, "values"):
            # Standard KVCache with keys/values attributes (not dict)
            keys_attr = layer_cache.keys
            values_attr = layer_cache.values
            # Ensure these are arrays, not methods
            if not callable(keys_attr):
                total_bytes += _array_memory(keys_attr)
            if not callable(values_attr):
                total_bytes += _array_memory(values_attr)

    return total_bytes


@dataclass(frozen=True)
class MemoryCacheConfig:
    """
    Configuration for memory-aware prefix cache.

    Attributes:
        max_memory_mb: Maximum memory in MB. If None, auto-detects.
        max_memory_percent: Fraction of available RAM to use (0.0-1.0).
        max_entries: Hard limit on number of entries (safety net).
        kv_quantize: Whether to quantize KV cache layers for reduced memory.
        kv_bits: Number of bits for KV cache quantization.
        kv_group_size: Group size for KV cache quantization.
        kv_min_quantize_tokens: Minimum sequence length for quantization to apply.
    """

    max_memory_mb: int | None = None
    max_memory_percent: float = _DEFAULT_MEMORY_PERCENT
    max_entries: int = 1000  # Safety limit
    kv_quantize: bool = False
    kv_bits: int = 8
    kv_group_size: int = 64
    kv_min_quantize_tokens: int = 256
    # TurboQuant KV cache compression. ``kv_turboquant_mode`` selects
    # between the legacy ``"v4"`` (V-only) and ``"k8v4"`` (K-8bit +
    # V-4bit) schemes shipped in R15 Phase 4.
    kv_turboquant: bool = False
    kv_turboquant_bits: int | None = None  # None = auto-select by head_dim
    kv_turboquant_group_size: int = 32
    kv_turboquant_mode: str = "v4"
    # #1103 (follow-up to #1025/#1058/#1075): bounded trim-free reuse for
    # hybrid (GatedDeltaNet / Mamba MoE) recurrent-state entries.
    #
    #   0 (default)  — #1075 behavior: any entry carrying a non-trimmable
    #                  recurrent-state layer is DROPPED at store time.
    #   N > 0        — at most N such entries are retained, evicted LRU-first
    #                  among themselves. Fetch serves them ONLY on the two
    #                  trim-free match paths (exact and prefix-extension);
    #                  the trim-requiring paths (supersequence-with-excess,
    #                  LCP) still refuse them, so the #214-era within-
    #                  conversation reuse comes back without re-opening the
    #                  #1025 unbounded-retention leak.
    hybrid_reuse_max_entries: int = 0
    # Lower bound (bytes) for the heuristic percent-of-available budget; see
    # :func:`session_floor_bytes`. Explicit ``max_memory_mb`` and the operator
    # env override are never raised by it. ``0`` = no floor.
    min_memory_bytes: int = 0
    # Disk space for evicted entries; ``None`` picks it from the free space.
    disk_gb: float | None = 0.0

    def __post_init__(self) -> None:
        if self.disk_gb is not None and not 0 <= self.disk_gb < math.inf:
            raise ValueError(
                "prefix-cache disk capacity must be finite and nonnegative"
            )
        if not 0.0 < self.max_memory_percent <= 1.0:
            raise ValueError(
                f"max_memory_percent must be in (0, 1], got {self.max_memory_percent}"
            )
        if self.max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {self.max_entries}")
        if self.min_memory_bytes < 0:
            raise ValueError(
                f"min_memory_bytes must be >= 0, got {self.min_memory_bytes}"
            )
        if self.hybrid_reuse_max_entries < 0:
            raise ValueError(
                "hybrid_reuse_max_entries must be >= 0, "
                f"got {self.hybrid_reuse_max_entries}"
            )
        if self.kv_min_quantize_tokens < 0:
            raise ValueError(
                f"kv_min_quantize_tokens must be >= 0, got {self.kv_min_quantize_tokens}"
            )

    def compute_memory_limit(self) -> int:
        """
        Compute the memory limit in bytes.

        Resolution order (first hit wins):
          1. ``RAPID_MLX_PREFIX_CACHE_MAX_BYTES`` env var — operator
             override for ops who need to bound the cache to a known
             ceiling regardless of system RAM (R6-H6 fix from the
             0.8.7 dogfood: the default 20% of available RAM let the
             cache balloon to 31 GB on a large-memory host before any
             eviction fired). Accepts a plain integer (bytes); invalid
             / non-positive values fall through to the next step so a
             misconfigured operator gets the legacy default rather
             than a hard server failure.
          2. ``MemoryCacheConfig.max_memory_mb`` — programmatic
             override set by callers (CLI / config plumbing).
          3. ``max_memory_percent`` × available RAM (default 20%).
          4. ``max_memory_percent`` × 8 GiB fallback when psutil is
             unavailable.

        Steps 3 and 4 are raised to ``min_memory_bytes`` (the agent-session
        floor the scheduler derives from Metal headroom) when that is larger.

        Returns:
            Memory limit in bytes.
        """
        env_override = _resolve_env_cache_max_bytes()
        if env_override > 0:
            # The env override is an OPERATOR ceiling — we trust it
            # verbatim. NOT clamped to ``_MIN_MEMORY_BYTES`` because
            # that floor only exists to keep the heuristic 20% × RAM
            # path from underestimating on a memory-starved host. An
            # operator who explicitly set a small value wants the
            # small value (e.g. test fixtures that drive eviction
            # against a deterministic cap).
            return env_override

        if self.max_memory_mb is not None:
            return self.max_memory_mb * _BYTES_PER_MB

        available = _get_available_memory()
        if available > 0:
            limit = int(available * self.max_memory_percent)
            return max(limit, _MIN_MEMORY_BYTES, self.min_memory_bytes)

        # Fallback: assume 8GB system, use configured percent
        fallback_total = 8 * 1024 * _BYTES_PER_MB
        return max(int(fallback_total * self.max_memory_percent), self.min_memory_bytes)


@dataclass(frozen=True)
class PrefixProbe:
    """Result of ``MemoryAwarePrefixCache.probe``: what a ``fetch`` of the same
    tokens would reuse, without doing any of the work a fetch does.

    ``matched_tokens`` is the number of leading tokens a fetch would take from
    the cache (0 on a miss); ``match_type`` mirrors ``fetch``'s
    ``_last_match_type`` vocabulary (``exact`` / ``supersequence`` / ``prefix``
    / ``lcp`` / ``miss``).
    """

    matched_tokens: int
    match_type: str
    # True when ``take`` could hand this match over without a copy: a
    # no-rewind match on an unprotected, uncompressed entry whose arrays are
    # already resident. Advisory, so it does not affect equality.
    takeable: bool = field(default=False, compare=False)


@dataclass
class CacheStats:
    """Statistics for cache performance monitoring."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    tokens_saved: int = 0
    current_memory_bytes: int = 0
    max_memory_bytes: int = 0
    entry_count: int = 0
    # R10-D (Talia r10-R1): persist-format drift across multi-cycle
    # round-trips can corrupt ~30% of entries when the on-disk index
    # disagrees with the tokens.bin / safetensors that ship beside it.
    # Each per-entry rejection at load (magic mismatch, length-prefix
    # mismatch, save-uuid mismatch, body-truncated safetensors, or
    # an mlx_lm.load_prompt_cache exception) bumps this counter so the
    # operator can see the dropout rate in /metrics rather than buried
    # in WARNING logs. Survives ``cache.clear()`` so the Prometheus
    # counter contract holds — see ``reset_stats`` for the carry-over.
    load_skipped: int = 0
    # R12-T1 (dogfood-0815 Talia r12 SEVERE): save-side mirror of
    # ``load_skipped``. Counts entries dropped by the post-write
    # self-verify pass in ``save_to_disk`` — a tokens.bin in our
    # ``.new`` staging dir that disagrees with the index.json we're
    # about to commit (save_uuid drift or length-prefix mismatch).
    # Pre-R12-T1 such drift survived into ``cache_dir`` and the
    # NEXT boot's loader refused the whole snapshot via R10-D's
    # integrity guard ("LOADED 0 entries ... SKIPPED N corrupt").
    # The post-write verify catches the drift before the rename so
    # the corruption never reaches the committed snapshot — this
    # counter surfaces the rate so operators see the rescue rather
    # than a silent on-disk loss. Cumulative, carries across
    # ``cache.clear()`` / ``reset_stats``, same contract as
    # ``load_skipped``.
    save_drift_drops: int = 0
    # #1025 / #1058: cumulative count of ``store`` calls dropped because the
    # cache carried a non-trimmable recurrent-state layer (hybrid GatedDeltaNet
    # / Mamba MoE). These entries are unreusable by the fetch path anyway;
    # dropping them at store time is what stops the Metal ``active`` leak.
    # Surfaced so operators can see hybrid traffic is being (correctly) skipped
    # rather than silently leaking. Cumulative, same carry-over contract as
    # ``load_skipped``.
    non_trimmable_skips: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    @property
    def memory_utilization(self) -> float:
        if self.max_memory_bytes == 0:
            return 0.0
        return self.current_memory_bytes / self.max_memory_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
            "evictions": self.evictions,
            "tokens_saved": self.tokens_saved,
            "current_memory_mb": round(self.current_memory_bytes / _BYTES_PER_MB, 2),
            "max_memory_mb": round(self.max_memory_bytes / _BYTES_PER_MB, 2),
            # R7-M1 (dogfood-088 Talia r2): raw-byte fields surface the
            # cap + current usage in the unit the Prometheus gauges
            # ``rapid_mlx_prefix_cache_cap_bytes`` and
            # ``rapid_mlx_prefix_cache_current_bytes`` consume. The
            # MB-rounded fields above stay (existing dashboards depend
            # on them) but Prometheus prefers raw bytes for byte-unit
            # series (see "Base units" in the Prometheus naming
            # conventions doc). Both rows are static-cost — they read
            # ints already tracked on this stats object.
            "current_memory_bytes": int(self.current_memory_bytes),
            "max_memory_bytes": int(self.max_memory_bytes),
            "memory_utilization": round(self.memory_utilization, 4),
            "entry_count": self.entry_count,
            # R10-D: cumulative count of entries the loader rejected for
            # any per-entry corruption signal — drives the
            # ``rapid_mlx_prefix_cache_load_skipped_total`` Prometheus
            # counter and closes the R9-L4 observability gap.
            "load_skipped": int(self.load_skipped),
            # R12-T1: cumulative count of entries the save-side
            # post-write verify rejected — drives the
            # ``rapid_mlx_prefix_cache_save_drift_drops_total``
            # Prometheus counter. Cumulative same as ``load_skipped``.
            "save_drift_drops": int(self.save_drift_drops),
            # #1025 / #1058: cumulative count of hybrid recurrent-state
            # entries skipped at store time — drives the
            # ``rapid_mlx_prefix_cache_non_trimmable_skips_total`` counter and
            # is the observable signal that the GatedDeltaNet leak fix is
            # active for a given model.
            "non_trimmable_skips": int(self.non_trimmable_skips),
        }


@dataclass
class _CacheEntry:
    """Internal cache entry with memory tracking."""

    tokens: tuple[int, ...]
    cache: list[Any]
    memory_bytes: int
    cache_persist: bool = field(default=True, kw_only=True)
    # #1103: True when any layer is a non-trimmable recurrent-state cache
    # (hybrid GatedDeltaNet / Mamba MoE). Computed once at creation so the
    # hybrid-bound eviction scan doesn't re-inspect layers per store.
    non_trimmable: bool = False
    # #1111 regression fix: PROTECTED vs EVICTABLE split, ported from SGLang's
    # RadixCache (``python/sglang/srt/mem_cache/radix_cache.py``) ``lock_ref``
    # reference-counting — a node with ``lock_ref > 0`` is moved out of the
    # evictable set (``evictable_size_``) into the protected set
    # (``protected_size_``) and ``evict()`` never touches it — and vLLM v1's
    # ``KVCacheBlock.ref_cnt`` (``vllm/v1/core/block_pool.py``), where a block
    # with ``ref_cnt > 0`` is excluded from the ``free_block_queue`` LRU.
    #
    # Protection is set by the CALLER and is NOT the same for the two disk-load
    # entry points (#1111 codex r3 — they must NOT be treated identically):
    #  * EXPLICIT ``POST /v1/cache/import`` (#476) → ``protected=True``: an
    #    operator deliberately loading specific entries. This is the DEGENERATE,
    #    persistent-lifetime case of the idiom — a lock held for the entry's
    #    whole life, like SGLang's ``host_ref_counter`` on a persisted entry.
    #    Exempt from the opportunistic hybrid retention enforcer at BOTH call
    #    sites (N=0 drop skips them; they do NOT count against the N>0 bound).
    #  * process-restart AUTO-LOAD-ON-STARTUP (radix persistence) →
    #    ``protected=False``: ``save_to_disk`` persists ALL live entries incl.
    #    opportunistic ones, so protecting reloaded entries every boot would
    #    grow the protected set ~N per restart and defeat the cap. Reloaded
    #    non-trimmable entries stay UNPROTECTED and obey the bound at commit.
    # Live-STORE entries are always ``protected=False`` (the opportunistic path
    # the bound governs). The bound governs OPPORTUNISTIC (unprotected) entries.
    protected: bool = False
    # Exact message-boundary snapshots are the reusable restart frontier for
    # hybrid caches that cannot be trimmed.  Keep this semantic marker across
    # persistence cycles so a deadline-limited shutdown saves the latest
    # usable boundary instead of a longer prompt+completion tail.
    message_boundary: bool = False
    # Monotonic creation/update order for message boundaries. Unlike LRU rank
    # or token depth, this remains meaningful after a fetch, context truncation,
    # and process restart.
    message_boundary_sequence: int = 0
    # Distinct recurrent-state arrays this entry holds by reference, and the
    # part of ``memory_bytes`` charged for them. ``memory_bytes`` stays the
    # entry's standalone size; the cache ledger charges each shared array once.
    shared_arrays: tuple[tuple[Any, int], ...] = ()
    shared_bytes: int = 0
    # True for an entry restored from disk: its arrays load lazily, so they
    # are not resident in Metal memory until a request first reads them.
    from_disk: bool = False

    def __post_init__(self) -> None:
        if not self.shared_arrays:
            self.shared_arrays, shared_bytes = _shared_state_arrays(self.cache)
            self.shared_bytes = min(shared_bytes, self.memory_bytes)

    @classmethod
    def create(
        cls,
        tokens: list[int],
        cache: list[Any],
        *,
        message_boundary: bool = False,
        message_boundary_sequence: int = 0,
        cache_persist: bool = True,
    ) -> _CacheEntry:
        """Create a cache entry with memory estimation.

        Live-store entries are EVICTABLE (``protected=False``) — the
        opportunistic-store path the hybrid retention bound governs. Disk-load
        entries are constructed directly (see ``load_from_disk``) with
        ``protected=protected_import``: True for the explicit HTTP import (#476),
        False for the process-restart startup auto-load.
        """
        memory = estimate_kv_cache_memory(cache)
        return cls(
            tokens=tuple(tokens),
            cache=cache,
            memory_bytes=memory,
            cache_persist=cache_persist,
            non_trimmable=_cache_has_non_trimmable(cache),
            message_boundary=message_boundary,
            message_boundary_sequence=message_boundary_sequence,
        )


def _has_deepseek_pooling(layer: Any) -> bool:
    """True for (or wrappers containing) a pooling cache whose rewind is only
    partially reversible, so an exact trim must be attempted on a copy."""
    if type(layer).__module__ == "rapid_mlx.models.qwen4_exp_cache":
        return type(layer).__name__ == "QSAIndexCache"
    if type(layer).__module__ == "rapid_mlx.models.deepseek_v4_cache":
        return type(layer).__name__ in {
            "PoolingCache",
            "BatchPoolingCache",
            "DeepseekV4PoolingCache",
            "BatchDeepseekV4PoolingCache",
        }
    return any(
        _has_deepseek_pooling(child) for child in (getattr(layer, "caches", None) or ())
    )


def _rewind_feasible(
    cache: list[Any], trim_by: int, *, _inside_wrapper: bool = False
) -> bool:
    """Metadata-only predicate: would ``_trim_cache_offset`` succeed on these
    KV layers for ``trim_by`` tokens?  Mirrors its refusal paths without copying
    or mutating cache state. Pooling caches expose amount-aware ``can_trim``;
    composite wrappers are checked recursively because their aggregate
    ``is_trimmable`` only proves that one token can be removed."""
    if trim_by < 0:
        return False
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    try:
        from mlx_lm.models.cache import QuantizedKVCache
    except ImportError:
        QuantizedKVCache = None  # noqa: N806

    for layer in cache:
        if layer is None:
            continue
        children = getattr(layer, "caches", None)
        if children is not None:
            if not _has_deepseek_pooling(layer) or not _rewind_feasible(
                list(children), trim_by, _inside_wrapper=True
            ):
                return False
            continue
        if _has_deepseek_pooling(layer):
            can_trim = getattr(layer, "can_trim", None)
            if not callable(can_trim) or not can_trim(trim_by):
                return False
            continue
        is_trimmable = getattr(layer, "is_trimmable", None)
        if callable(is_trimmable) and not is_trimmable():
            return False
        offset = getattr(layer, "offset", None)
        if QuantizedKVCache is not None and isinstance(layer, QuantizedKVCache):
            if not isinstance(offset, int) or trim_by > max(0, offset):
                return False
            continue
        if hasattr(layer, "values_compressed"):
            # TurboQuant.trim mutates exactly to max(offset - n, 0), but returns
            # None, so trim_wrapper_exact cannot attest it inside a wrapper.
            if (
                _inside_wrapper
                or not isinstance(offset, int)
                or trim_by > max(0, offset)
            ):
                return False
            continue
        if (
            isinstance(offset, int)
            and hasattr(layer, "keys")
            and not isinstance(layer.keys, (list, tuple))
        ):
            if trim_by > max(0, offset):
                return False
            if _inside_wrapper and not isinstance(layer, (KVCache, RotatingKVCache)):
                return False
            continue
        # Unknown leaves may report that some trim is possible, but the real
        # dispatch only deep-copies them unchanged. Probe must fail closed.
        if trim_by:
            return False
    return True


def _shared_length(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    """Length of the common prefix of two token keys."""
    # Bisect on slice equality so the comparisons run in C.
    low, high = 0, min(len(left), len(right))
    while low < high:
        mid = (low + high + 1) // 2
        if left[low:mid] == right[low:mid]:
            low = mid
        else:
            high = mid - 1
    return low


def _snap_position(cache: list[Any], entry_len: int, target_len: int) -> int:
    """Position ``_snap_hybrid_trim`` would rewind a hybrid entry to, computed
    from checkpoint metadata only (0 when it would refuse)."""
    if target_len <= 0 or entry_len <= 0:
        return 0
    if any(
        _layer_forbids_trim(layer) and not is_recurrent_layer(layer)
        for layer in cache
        if layer is not None
    ):
        return 0
    position = achievable_position(cache, min(target_len, entry_len))
    if position <= 0:
        return 0
    kv_only = [None if is_recurrent_layer(layer) else layer for layer in cache]
    if entry_len - position > 0 and not _rewind_feasible(kv_only, entry_len - position):
        return 0
    return position


def _trim_cache_offset(cache: list[Any], trim_by: int) -> list[Any] | None:
    """Create shallow copies of KVCache/QuantizedKVCache layers with offset reduced.

    This is used when returning a cached KV state to the scheduler so that
    the last N positions are "freed" and the model will recompute them on the
    next forward pass (preventing duplicate KV entries).

    Supports both KVCache (keys/values are arrays) and QuantizedKVCache
    (keys/values are 3-tuples of arrays). Returns ``None`` when a DeepSeek V4
    wrapper's nested pooling state cannot rewind by exactly ``trim_by`` tokens.
    """
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    try:
        from mlx_lm.models.cache import QuantizedKVCache
    except ImportError:
        QuantizedKVCache = None  # noqa: N806

    has_deepseek_pooling = _has_deepseek_pooling

    def trim_wrapper_exact(layer: Any) -> Any:
        """Copy and trim a wrapper only when every nested cache can rewind.

        ``CacheList.is_trimmable()`` only promises that its children can trim
        *some* amount.  DeepSeek V4's pooling caches may retain rollback state
        for just the latest decode window, so treating that boolean as
        permission to rewind an arbitrary LCP distance leaks the divergent
        suffix into the next request.
        """
        children = getattr(layer, "caches", None)
        if children is not None:
            tc = copy.copy(layer)
            trimmed_children = []
            for child in children:
                trimmed_child = trim_wrapper_exact(child)
                if trimmed_child is None:
                    return None
                trimmed_children.append(trimmed_child)
            tc.caches = type(children)(trimmed_children)
            return tc

        tc = copy.deepcopy(layer)
        trim = getattr(tc, "trim", None)
        if not callable(trim):
            return None
        return tc if trim(trim_by) == trim_by else None

    def trim_rotating(layer: RotatingKVCache) -> RotatingKVCache | None:
        """Rewind a ``RotatingKVCache`` via its OWN ``trim``, keeping its class.

        A sliding-window layer carries bookkeeping beyond ``offset``
        (``max_size`` / ``keep`` / the ring write cursor ``_idx``), and its
        ``trim`` moves that cursor in lockstep with ``offset``. Rebuilding it as
        a plain ``KVCache`` would both drop the sliding-window identity (the
        layer would later merge into a ``BatchKVCache`` instead of a
        ``BatchRotatingKVCache`` — the #1863 crash) and leave the cursor stale,
        so delegate instead of reconstructing.

        ``is_trimmable()`` is rotation-aware: it reports False once the ring has
        wrapped and the front of the window has been overwritten, at which point
        no offset arithmetic can reconstruct the shorter prefix. Both call sites
        already refuse such an entry via ``_layer_forbids_trim`` before reaching
        here, so this check is defense-in-depth for a future caller — refusing
        (``None``) makes the caller fall back to a correct full prefill.
        """
        if not layer.is_trimmable():
            return None
        # Shallow copy: keys/values are immutable MLX arrays that can be
        # shared, while the scalar bookkeeping we mutate below must NOT be
        # written back into the retained cache entry.
        tc = copy.copy(layer)
        return tc if tc.trim(trim_by) == trim_by else None

    trimmed: list[Any] = []
    for layer_cache in cache:
        if layer_cache is None:
            trimmed.append(layer_cache)
            continue
        if QuantizedKVCache is not None and isinstance(layer_cache, QuantizedKVCache):
            tc = QuantizedKVCache.__new__(QuantizedKVCache)
            tc.keys = layer_cache.keys
            tc.values = layer_cache.values
            tc.offset = max(layer_cache.offset - trim_by, 0)
            tc.group_size = layer_cache.group_size
            tc.bits = layer_cache.bits
            trimmed.append(tc)
        elif hasattr(layer_cache, "values_compressed"):
            # TurboQuantKVCache — use its trim method on a copy
            tc = copy.copy(layer_cache)
            tc.trim(trim_by)
            trimmed.append(tc)
        elif (
            hasattr(layer_cache, "offset")
            and hasattr(layer_cache, "keys")
            and not isinstance(layer_cache.keys, (list, tuple))
        ):
            # Sliding-window layers are the ONLY class routed away from the
            # rebuild below (#1863). Deliberately narrow: a duck-typed "has a
            # trim() method" test would also capture ``ChunkedKVCache`` /
            # ``ConcatenateKVCache`` / the quantized ``_QuantizableKVCache``,
            # whose semantics this function has never applied and which the
            # trim-liar denylist above handles separately. ``isinstance`` (not
            # an exact type check) mirrors how ``mlx_lm.generate._make_cache``
            # dispatches a layer to ``BatchRotatingKVCache``, so any vendored
            # subclass that batches as rotating is trimmed as rotating too.
            if isinstance(layer_cache, RotatingKVCache):
                tc = trim_rotating(layer_cache)
                if tc is None:
                    return None
                trimmed.append(tc)
            else:
                # Plain full-attention ``KVCache`` (append-only, so ``offset``
                # alone governs the reusable length) and every other duck-typed
                # keys/offset layer. Rebuilt directly, sharing the immutable
                # key/value arrays — behaviour unchanged from before #1863.
                tc = KVCache.__new__(KVCache)
                tc.keys = layer_cache.keys
                tc.values = layer_cache.values
                tc.offset = max(layer_cache.offset - trim_by, 0)
                trimmed.append(tc)
        else:
            if has_deepseek_pooling(layer_cache):
                # Vendored side-cache state must rewind with the local KV
                # owner; otherwise a divergent suffix crosses requests.
                tc = trim_wrapper_exact(layer_cache)
                if tc is None:
                    return None
                trimmed.append(tc)
            else:
                # Preserve the established path for all other wrappers.
                trimmed.append(copy.deepcopy(layer_cache))
    return trimmed


def _snap_hybrid_trim(
    cache: list[Any], entry_len: int, target_len: int
) -> tuple[list[Any], int] | None:
    """Rewind a hybrid entry to its newest recurrent-state checkpoint at or
    below ``target_len``.

    KV layers rewind exactly (``_trim_cache_offset`` shares their arrays);
    recurrent layers are restored from the checkpoint recorded at that
    position, so the returned cache is byte-identical to a cold prefill of
    the first ``position`` tokens. Returns ``(cache, position)`` or ``None``
    when no common checkpoint exists (the caller then falls back to a cold
    prefill, exactly as before checkpoints existed).
    """
    if target_len <= 0 or entry_len <= 0:
        return None
    # Only ``ArraysCache``-shaped layers carry checkpoints. Any other layer
    # that forbids trimming (a trim-liar class, a wrapper, an unknown shape)
    # keeps the pre-checkpoint refusal: a snap must never trim a layer it
    # cannot restore.
    if any(
        _layer_forbids_trim(layer) and not is_recurrent_layer(layer)
        for layer in cache
        if layer is not None
    ):
        return None
    position = achievable_position(cache, min(target_len, entry_len))
    if position <= 0:
        return None
    trim_by = entry_len - position
    kv_only = [None if is_recurrent_layer(layer) else layer for layer in cache]
    trimmed = _trim_cache_offset(kv_only, trim_by) if trim_by > 0 else list(kv_only)
    if trimmed is None:
        return None
    for i, layer in enumerate(cache):
        if not is_recurrent_layer(layer):
            continue
        restored = restore_recurrent_layer(layer, position)
        if restored is None:
            return None
        trimmed[i] = restored
    return trimmed, position


def _needs_kv_trim(layer: Any) -> bool:
    """Check if a cache layer has oversized KV arrays (duck-typed, no MLX import)."""
    if layer is None:
        return False
    keys = getattr(layer, "keys", None)
    offset = getattr(layer, "offset", None)
    if keys is None or offset is None:
        return False
    if isinstance(keys, (list, tuple)):
        return False  # QuantizedKVCache — skip
    shape = getattr(keys, "shape", None)
    if shape is None or len(shape) < 3:
        return False
    return 0 < offset < shape[2]


# ---------------------------------------------------------------------------
# Non-trimmable (recurrent-state) layer gate — issues #1025 / #1058
# ---------------------------------------------------------------------------
# Hybrid GatedDeltaNet / Mamba MoE models (Qwen3.6, Qwen3-Coder-Next, ...)
# emit per-request RECURRENT state layers — ``ArraysCache`` (conv_state /
# recurrent_state), NOT keys/values. Unlike ``KVCache`` these layers:
#   * cannot be trimmed back to a prefix (``_trim_to_offset`` /
#     ``_quantize_cache`` pass them through UNCHANGED, so ``store`` keeps the
#     full array by reference), and
#   * are never a prefix of the next request's key (each request's output
#     differs → every key is a unique superset), so prefix-subset eviction
#     NEVER reclaims them.
# The net effect: the recurrent state accumulates in ``_entries`` and only
# drops under the cache's own byte budget (``max_memory_percent × RAM``),
# which is set INDEPENDENTLY of ``--gpu-memory-utilization``. Metal ``active``
# ratchets up holding leaked recurrent state while ``reserved KV`` stays ~0,
# wedging the D-METAL-CAP admission gate / eventually OOM-crashing.
#
# The fetch path refuses to reuse these entries on the TRIM-REQUIRING match
# paths (supersequence-with-excess and LCP are skipped when any layer ``not
# is_trimmable()`` — see ``fetch`` above) AND the paged path gates them out
# via ``prefix_cache._SEQ_AXIS_KV_CLASSES``. The two TRIM-FREE paths (exact
# match and prefix-extension) can serve them safely — resuming a stored
# prefix at its own token boundary needs no trim (#214, #1103). By default we
# still DROP the whole entry at store time (leak-safe #1075 policy); setting
# ``hybrid_reuse_max_entries > 0`` opts in to a BOUNDED number of retained
# hybrid entries for trim-free reuse (see ``store``).
#
# For the dict-form extracted cache (block-aware path, where layers are
# ``{"class_name": ...}`` dicts, not live objects) we cannot call
# ``is_trimmable()``, so we match ``class_name`` against a DENYLIST of the
# known recurrent-state cache classes. A denylist (not an allowlist of KV
# classes) is deliberate: it keeps the dict path consistent with the
# conservative object-path default — an UNKNOWN or new trimmable KV class
# (``RotatingKVCache`` or a future addition) stays cacheable (status quo)
# instead of being wrongly dropped and regressing prefix reuse for dense /
# sliding-window models. Only classes that are affirmatively recurrent-state
# (``ArraysCache`` and Mamba-style aliases) are dropped here; the two known
# trim-unsafe "trimmable liar" classes (``ChunkedKVCache`` /
# ``ConcatenateKVCache``) are handled separately by the
# ``_TRIM_UNSAFE_CACHE_CLASSES`` gate below. Names are matched leniently
# (substring) so vendor-suffixed variants (``MambaCache`` etc.) are also
# caught.
_RECURRENT_STATE_CACHE_CLASSES = frozenset({"ArraysCache", "MambaCache"})


def _class_name_is_recurrent(class_name: str) -> bool:
    """True if ``class_name`` names a known recurrent-state (non-trimmable) cache."""
    if class_name in _RECURRENT_STATE_CACHE_CLASSES:
        return True
    # Lenient substring match for vendor/variant names (e.g. "MambaCache2",
    # "GatedDeltaNetArraysCache"). "KVCache" etc. never contain these tokens.
    return any(marker in class_name for marker in _RECURRENT_STATE_CACHE_CLASSES)


# ---------------------------------------------------------------------------
# Trim-unsafe "trimmable liar" layer gate — sliding-window prefix-reuse lock
# ---------------------------------------------------------------------------
# A stored cache is safe to reuse on a TRIM-REQUIRING match path
# (supersequence-with-excess / LCP) only if trimming it back to a shorter
# prefix and then continuing reconstructs byte-identical KV to a cold prefill
# of that prefix. The reuse gates read that off ``is_trimmable()``:
# ``RotatingKVCache.is_trimmable()`` is rotation-aware (returns False once the
# ring has rotated and the front has been overwritten), so the gate already
# refuses it correctly (see ``test_sliding_window_prefix_reuse``).
#
# Two mlx-lm cache classes LIE — ``is_trimmable()`` returns True
# unconditionally, yet a trim-then-continue does NOT reconstruct correct KV:
#   * ``ChunkedKVCache`` (a ``KVCache`` subclass) DROPS front history via
#     ``maybe_trim_front()`` (keeps only the last ``chunk_size`` slots and
#     advances ``start_position``). Trimming a front-dropped instance back to
#     a prefix shorter than ``start_position`` slices past discarded tokens →
#     wrong KV; ``_trim_cache_offset`` even rebuilds it as a plain ``KVCache``
#     whose offset no longer aligns with the retained window.
#   * ``ConcatenateKVCache`` ``trim(n)`` only decrements ``offset`` WITHOUT
#     slicing ``keys``/``values``; the next ``update_and_fetch`` concatenates
#     onto the un-trimmed buffer, so the "trimmed" tokens resurface in the
#     continuation → wrong KV.
# Neither is reachable by a currently-supported family: ``ChunkedKVCache`` is
# used only by ``mlx_lm/models/llama4.py`` (not in ``aliases.json``) and
# ``ConcatenateKVCache`` only as a transient KV-reuse scratch inside
# ``afm7.py`` (whose ``make_cache`` persists only ``KVCache``; also not in
# ``aliases.json``). This denylist is therefore DEFENSE-IN-DEPTH for a latent
# gap, not a live-bug fix, and over-classifying (treat as non-trimmable) is
# always safe: it only ever SKIPS reuse (falling back to a correct full
# prefill), it never corrupts. Supported KV classes (``KVCache`` /
# ``RotatingKVCache`` / ``QuantizedKVCache`` / ``ArraysCache``) are NOT listed,
# so their behavior is byte-for-byte unchanged. Names are matched leniently
# (substring) like the recurrent denylist so vendor-suffixed variants are also
# caught; both tokens are strictly longer than the safe ``KVCache`` name, so a
# plain ``KVCache`` / ``RotatingKVCache`` can never match.
_TRIM_UNSAFE_CACHE_CLASSES = frozenset({"ChunkedKVCache", "ConcatenateKVCache"})


def _class_name_lies_about_trim(class_name: str) -> bool:
    """True if ``class_name`` names a trim-unsafe "trimmable liar" cache — one
    whose ``is_trimmable()`` returns True but which cannot be safely trimmed
    back to a prefix (see ``_TRIM_UNSAFE_CACHE_CLASSES``)."""
    if class_name in _TRIM_UNSAFE_CACHE_CLASSES:
        return True
    return any(marker in class_name for marker in _TRIM_UNSAFE_CACHE_CLASSES)


def _layer_is_trim_liar(layer: Any) -> bool:
    """True if ``layer`` is a trim-unsafe "trimmable liar" cache class.

    Handles both live mlx-lm cache objects (matched on ``type(layer).__name__``)
    and the dict-form extracted states used on the block-aware path (matched on
    ``layer["class_name"]``). Classification is by class NAME only — a
    ``ChunkedKVCache`` is unsafe to trim-reuse whether or not it has
    front-dropped yet, so there is never a need to inspect ``start_position``
    (over-classify = safe, it only ever skips reuse). Shared by the store-side
    ``_layer_is_non_trimmable`` and the fetch-side ``_layer_forbids_trim`` so
    every reuse gate agrees on these classes.
    """
    if layer is None:
        return False
    if isinstance(layer, dict):
        class_name = layer.get("class_name")
        if not class_name:
            return False
        return _class_name_lies_about_trim(class_name)
    return _class_name_lies_about_trim(type(layer).__name__)


def _layer_forbids_trim(layer: Any) -> bool:
    """Fetch-side predicate: True if ``layer`` must NOT be trimmed on a
    trim-requiring reuse path (supersequence-with-excess / LCP).

    Combines the shared trim-liar denylist (``_layer_is_trim_liar``) with the
    EXACT pre-existing inline classification used at the two fetch sites: a
    layer exposing an ``is_trimmable`` method is non-trimmable iff it returns
    False; a layer WITHOUT one is non-trimmable iff it also lacks a ``trim``
    method. That ``hasattr(layer, "trim")`` fallback is preserved verbatim — it
    differs from the store-side ``_layer_is_non_trimmable`` False fallback by
    design (fetch-path test doubles such as ``MockKVCache`` depend on it), so
    the two are intentionally NOT unified.
    """
    if _layer_is_trim_liar(layer):
        return True
    if hasattr(layer, "is_trimmable"):
        return not layer.is_trimmable()
    return not hasattr(layer, "trim")


def _layer_is_non_trimmable(layer: Any) -> bool:
    """Return True ONLY for layers that AFFIRMATIVELY declare non-trimmability.

    This is deliberately conservative: a layer is treated as a recurrent-state
    leak source (and dropped from the reuse cache) only when we can positively
    identify it as such. When in doubt we keep the status-quo behaviour (store
    it) rather than risk newly dropping a legitimate KVCache entry.

    Two cache-layer forms reach ``store``:
      * live mlx-lm cache objects (standard ``memory_aware_cache`` path) —
        classified via the ``is_trimmable()`` idiom already used on the fetch
        side. ``ArraysCache.is_trimmable()`` returns ``False``; a ``CacheList``
        wrapping one also returns ``False``; every KV-class
        (``KVCache`` / ``RotatingKVCache`` / ``QuantizedKVCache`` / ...) returns
        ``True``. A layer with NO ``is_trimmable`` method is NOT classified as
        non-trimmable here — modern mlx-lm (0.29+) gives every cache class the
        method, so its absence means a test double / unknown shape, which we
        leave cacheable rather than guess from the absence of ``trim``.
      * dict-form extracted states (block-aware path) — matched on
        ``class_name`` against the recurrent-state DENYLIST (unknown/new KV
        classes stay cacheable).

    Independently of the above, a trim-unsafe "trimmable liar" class
    (``ChunkedKVCache`` / ``ConcatenateKVCache`` — see
    ``_TRIM_UNSAFE_CACHE_CLASSES``) is ALSO reported non-trimmable in both
    forms, so a stored entry containing one is dropped at store time (default)
    and never lands on a reuse path that would later trim it into corruption.
    """
    if layer is None:
        return False
    # Trim-unsafe liar classes report is_trimmable()==True but corrupt on a
    # trim-then-continue; classify them non-trimmable here (covers both the
    # live-object and dict forms) so store never retains them for a trimming
    # reuse path. Checked first so it wins over the inherited is_trimmable().
    if _layer_is_trim_liar(layer):
        return True
    if isinstance(layer, dict):
        class_name = layer.get("class_name")
        if not class_name:
            return False
        return _class_name_is_recurrent(class_name)
    is_trimmable = getattr(layer, "is_trimmable", None)
    if callable(is_trimmable):
        try:
            return not bool(is_trimmable())
        except Exception:  # pragma: no cover — defensive
            return False
    # No ``is_trimmable`` method → cannot positively classify. Default to
    # cacheable (status quo) so we never newly drop a legitimate KV entry.
    return False


def _cache_has_non_trimmable(cache: list[Any]) -> bool:
    """True if ANY layer is a non-trimmable recurrent-state layer."""
    return any(_layer_is_non_trimmable(layer) for layer in cache)


def _trim_to_offset(cache: list[Any]) -> list[Any]:
    """Trim KV arrays to their actual used size (offset) before storage.

    KV arrays are often pre-allocated larger than needed (e.g. 4096 slots
    when only 100 are used).  This slices them down to ``offset`` and
    evaluates the result so the original large buffer can be freed.

    Args:
        cache: List of cache layer objects (KVCache or other types).

    Returns:
        New list with KVCache layers trimmed to their offset.
        Non-KVCache layers are passed through unchanged.
    """
    if not any(_needs_kv_trim(layer) for layer in cache):
        return cache

    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    trimmed = []
    eval_targets = []
    for layer in cache:
        if isinstance(layer, KVCache) and layer.keys is not None:
            offset = layer.offset
            if offset <= 0 or offset >= layer.keys.shape[2]:
                trimmed.append(layer)
                continue
            tc = KVCache()
            tc.keys = layer.keys[:, :, :offset, :]
            tc.values = layer.values[:, :, :offset, :]
            tc.offset = offset
            eval_targets.extend([tc.keys, tc.values])
            trimmed.append(tc)
        else:
            trimmed.append(layer)

    if eval_targets:
        mx.eval(*eval_targets)

    return trimmed


def _settle_cache(cache: list[Any]) -> None:
    """Compute ``cache``'s arrays now, so the entry owns only its own memory.

    A request's cache is cut out of the running batch lazily: until its arrays
    are computed they keep the batch's whole buffers alive. An entry stored
    that way holds the memory of every request that shared the batch, while
    the byte ledger charges it for one row, and the next step cannot reuse the
    batch's buffers in place (#6288).

    A recurrent layer's row stays a view of the batch's recurrent state. That
    state is small and does not grow with the context.
    """
    arrays: list[Any] = []
    for layer in cache:
        try:
            state = (
                layer.get("state")
                if isinstance(layer, dict)
                else getattr(layer, "state", None)
            )
        except (TypeError, ValueError):
            continue
        arrays.extend(_flatten_state(state))
    if not arrays:
        return
    try:
        import mlx.core as mx
    except ImportError:  # pragma: no cover - MLX absent in some test envs
        return
    arrays = [a for a in arrays if isinstance(a, mx.array)]
    if arrays:
        mx.eval(arrays)


def _quantize_cache(cache: list[Any], bits: int = 8, group_size: int = 64) -> list[Any]:
    """Quantize KVCache layers to reduce memory. Non-KVCache layers are kept as-is.

    ``mx.quantize`` groups along the last (head) dimension and requires it
    divisible by a supported group size (32/64/128). The right dimension is the
    one ACTUALLY stored in each layer's ``keys``/``values`` — not a generic
    attention/query head dim inferred from config. That distinction matters for
    MLA models (e.g. DeepSeek-V3), whose cache holds ``kv_latent`` (512) and
    ``k_pe`` (64) rather than ``v_head_dim`` (128): a config-derived group size
    would wrongly reject them, while the real dims quantize cleanly at 64. So
    coerce ``group_size`` per layer against the actual key/value dims, and keep a
    layer bf16 when no supported size divides both (e.g. head_dim=80) rather than
    letting ``to_quantized`` raise (#1197).
    """
    from mlx_lm.models.cache import KVCache

    from .quantized_batch_cache import supported_group_size

    quantized = []
    for layer in cache:
        if layer is None:
            quantized.append(layer)
            continue
        if isinstance(layer, KVCache) and layer.keys is not None:
            k_dim = layer.keys.shape[-1]
            v_dim = layer.values.shape[-1]
            gs = supported_group_size(k_dim, group_size)
            if gs is not None and v_dim != k_dim:
                gs = supported_group_size(v_dim, gs)
            if gs is None:
                quantized.append(layer)  # no supported size -> keep bf16
            else:
                quantized.append(layer.to_quantized(group_size=gs, bits=bits))
        else:
            quantized.append(layer)
    return quantized


def _dequantize_cache(cache: list[Any]) -> list[Any]:
    """Dequantize QuantizedKVCache layers back to regular KVCache."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, QuantizedKVCache

    result = []
    for layer in cache:
        if layer is None:
            result.append(layer)
            continue
        if isinstance(layer, QuantizedKVCache) and layer.keys is not None:
            kv = KVCache()
            kv.keys = mx.dequantize(
                *layer.keys, group_size=layer.group_size, bits=layer.bits
            )
            kv.values = mx.dequantize(
                *layer.values, group_size=layer.group_size, bits=layer.bits
            )
            kv.offset = layer.offset
            result.append(kv)
        else:
            result.append(layer)
    return result


def _turboquant_compress_cache(
    cache: list[Any],
    bits: int | None,
    group_size: int,
    mode: str = "v4",
) -> list[Any]:
    """Compress KVCache tensors using TurboQuant.

    Args:
        cache: Per-layer KV cache list.
        bits: V-side bit width (3 or 4). ``None`` triggers auto-select
            by ``head_dim`` — 3-bit for head_dim>=96, 4-bit for 64.
        group_size: V-side group size.
        mode: Compression mode — ``"v4"`` (V-only, legacy) or
            ``"k8v4"`` (K-8bit + V-4bit). When set to ``"k8v4"`` the
            V-side bit width is forced to 4 (the K8 path is only
            validated against V4).
    """
    from mlx_lm.models.cache import KVCache

    from .turboquant import TurboQuantConfig, TurboQuantKVCache, auto_select_bits

    compressed_count = 0
    result = []
    for layer in cache:
        if layer is None:
            result.append(layer)
            continue
        if isinstance(layer, KVCache) and layer.keys is not None:
            head_dim = layer.values.shape[-1] if layer.values is not None else 128
            if mode == "k8v4":
                # K8V4 is V4-pinned; ignore the V-side ``bits`` arg so
                # operators who left the legacy default (``None``) on
                # head_dim=96+ don't fall back to V=3-bit silently.
                actual_bits = 4
            else:
                actual_bits = bits if bits is not None else auto_select_bits(head_dim)
            config = TurboQuantConfig(
                bits=actual_bits, group_size=group_size, mode=mode
            )
            result.append(TurboQuantKVCache.from_kv_cache(layer, config))
            compressed_count += 1
        else:
            result.append(layer)

    if compressed_count > 0:
        logger.debug(
            f"TurboQuant compressed {compressed_count}/{len(cache)} layers "
            f"(mode={mode}, {bits or 'auto'}-bit V, group_size={group_size})"
        )
    return result


def _turboquant_decompress_cache(cache: list[Any]) -> list[Any]:
    """Decompress TurboQuantKVCache layers back to regular KVCache."""
    from .turboquant import TurboQuantKVCache

    result = []
    for layer in cache:
        if layer is None:
            result.append(layer)
            continue
        # K8V4 stores K in ``keys_compressed`` (``.keys`` is None); V4
        # stores K as fp16 in ``.keys``. Trigger decode for either path.
        if isinstance(layer, TurboQuantKVCache) and (
            layer.keys is not None or layer.keys_compressed is not None
        ):
            result.append(layer.to_kv_cache())
        else:
            result.append(layer)
    return result


class MemoryAwarePrefixCache:
    """
    Prefix cache with memory-based eviction.

    This cache tracks memory usage per entry and evicts based on memory
    pressure rather than entry count. It uses LRU (Least Recently Used)
    ordering for eviction decisions.

    Key design decisions:
    - No deep copies on fetch: MLX arrays are immutable, so sharing is safe
    - Memory tracking per entry: Accurate accounting for eviction
    - Auto-detection of available RAM: Adapts to different systems
    - OrderedDict for O(1) LRU operations

    Thread Safety:
        ``fetch``, ``store``, ``remove`` and ``clear`` hold an internal lock,
        so it is safe to call them from different threads (e.g. the asyncio
        event loop calling ``fetch`` while the mlx-step worker calls
        ``store``). Read-only attribute access (``__contains__``, ``__len__``,
        ``get_stats``) is single-op and relies on the GIL — no lock needed.
    """

    def __init__(
        self,
        model: Any,
        config: MemoryCacheConfig | None = None,
        radix_index: Any = None,
        *,
        disk_dir: str | os.PathLike | None = None,
    ) -> None:
        """
        Initialize the memory-aware prefix cache.

        Args:
            model: The MLX model (used for identification).
            config: Cache configuration. Uses defaults if None.
            radix_index: Optional ``RadixPrefixIndex`` (R15-P1, task #303).
                When supplied, all store/remove/evict/clear mutations also
                keep the radix in sync, AND the prefix-match path inside
                ``fetch`` consults the radix first. The radix is the
                source-of-truth for prefix lookup but NOT for entry
                storage — that stays in ``_entries``. Pass ``None`` to
                fall back to the legacy bisect-over-sorted-keys path.
        """
        self._model_id = id(model)
        self._config = config or MemoryCacheConfig()

        # OrderedDict maintains insertion order for LRU
        # Key: tuple(tokens), Value: _CacheEntry
        self._entries: OrderedDict[tuple[int, ...], _CacheEntry] = OrderedDict()
        self._message_boundary_sequence = 0

        # Sorted index of token keys for efficient prefix/supersequence lookup.
        # Tuple lexicographic ordering means a prefix key P is always < any
        # extension of P, so bisect gives O(log N) range scans instead of O(N).
        self._sorted_keys: list[tuple[int, ...]] = []

        # R15-P1 radix-tree prefix-cache index. When set, ``fetch`` uses
        # the radix's O(prefix_len) walk instead of bisect+LCP scan for
        # exact / prefix matches; supersequence and LCP fallbacks still
        # run through the sorted index (those require a "give me an entry
        # LONGER than my query" lookup which the radix doesn't accelerate
        # over the bisect). Keeping both paths live means the radix is
        # additive and can be flipped off via the CLI without code change.
        self._radix_index = radix_index

        # Memory tracking
        self._max_memory = self._config.compute_memory_limit()
        self._current_memory = 0
        # id(array) -> [holders, bytes, array]: recurrent-state arrays held by
        # resident entries. The array reference keeps the id from being reused.
        self._shared_refs: dict[int, list[Any]] = {}

        # Statistics
        self._stats = CacheStats(max_memory_bytes=self._max_memory)

        # Track the match type from the last fetch() call
        self._last_match_type: str | None = None

        # ``(group_size, bits)`` of the scheduler's live quantized KV cache, or
        # ``None`` when live KV is full precision. Set by the scheduler; decides
        # whether a quantized entry can be handed over without expanding it.
        self.live_quantization: tuple[int, int] | None = None

        # #1100 codex round 4 (#1/#3): authoritative outcome of the LAST
        # save_to_disk / load_from_disk call, recorded INSIDE the serialized
        # step-thread op (not inferred from a racy pre/post snapshot the
        # asyncio thread reads around it). The export/import routes read these
        # so a concurrent store/evict that races the op can't be misattributed.
        #   _last_save_outcome: "empty" (cache had 0 entries — legit no-op),
        #     "committed" (>=1 entry committed), or "failed" (had entries but
        #     nothing committed). Distinguishes an empty export from a failed
        #     save without the route sampling len(cache) before the op.
        #   _last_load_bytes: the exact KV byte total this load installed
        #     (0 on an aborted replace / empty load), computed under _lock.
        self._last_save_outcome: str = "empty"
        # Keys committed to each snapshot directory (realpath), updated under
        # _lock in the same critical section as that directory's rename.
        self._committed_keys_by_dir: dict[str, frozenset[tuple[int, ...]]] = {}
        self._last_load_bytes: int = 0

        # ``--pin-system-prompt``: recently used system prompts, newest last.
        # One entry able to serve each of them is evicted only as a last resort.
        self._pins: OrderedDict[tuple[int, ...], None] = OrderedDict()
        # The entry chosen for each pin (None: no entry covers it). Kept up to
        # date on store, so an eviction never has to look through the cache.
        self._pin_holder: dict[tuple[int, ...], tuple[int, ...] | None] = {}

        # Guards _entries / _sorted_keys mutations against concurrent
        # fetch/store/evict from multiple threads (asyncio loop + mlx-step).
        self._lock = threading.Lock()
        self._restore_lock = threading.Lock()
        self._disk_tier = None
        if (
            self._config.disk_gb != 0
            and disk_dir is not None
            and not disk_caches.disabled()
        ):
            from .prefix_cache_disk import PrefixCacheDiskTier

            try:
                self._disk_tier = PrefixCacheDiskTier(disk_dir, self._config)
            except OSError as exc:
                logger.warning("[prefix_cache_disk] cannot open tier: %s", exc)

        logger.info(
            f"MemoryAwarePrefixCache initialized: "
            f"max_memory={self._max_memory / _BYTES_PER_MB:.1f}MB, "
            f"max_entries={self._config.max_entries}, "
            f"radix_index={'on' if radix_index is not None else 'off'}"
        )

    def _decompress_cache(self, cache: list[Any]) -> list[Any]:
        """Decompress cache layers (TurboQuant or standard quantization)."""
        if self._config.kv_turboquant:
            return _turboquant_decompress_cache(cache)
        elif self._config.kv_quantize:
            return _dequantize_cache(cache)
        return cache

    def fetch(
        self, tokens: list[int], *, restore: bool = True
    ) -> tuple[list[Any] | None, list[int]]:
        """
        Find cached KV state for the given tokens.

        This method searches for exact matches, prefix matches, supersequence
        matches, and longest-common-prefix (LCP) matches.  Uses a sorted key
        index for O(log N) lookup instead of scanning all entries.

        Returns the cached KV state directly (no copy) since MLX arrays
        are immutable and safe to share.

        Args:
            tokens: Input token sequence.
            restore: Whether an entry on disk may be loaded into memory.

        Returns:
            Tuple of (cache, remaining_tokens):
            - cache: Cached KV state if found, None otherwise
            - remaining_tokens: Tokens that still need processing
        """
        if not tokens:
            self._stats.misses += 1
            self._last_match_type = "miss"
            return None, tokens

        tokens_key = tuple(tokens)

        with self._lock:
            tier = self._disk_tier
            if tier is None or not restore or disk_caches.disabled():
                return self._fetch_locked(tokens, tokens_key)
            matched = self._probe_locked(tokens, tokens_key).matched_tokens
            if tier.match(tokens_key, matched, self._max_memory) is None:
                return self._fetch_locked(tokens, tokens_key)
        # One restore at a time: concurrent requests for a spilled prefix must
        # not each materialize it. Later arrivals find it resident instead.
        with self._restore_lock:
            with self._lock:
                matched = self._probe_locked(tokens, tokens_key).matched_tokens
                candidate = tier.match(tokens_key, matched, self._max_memory)
                if candidate is not None:
                    # Make room first so the restored tensors never sit on
                    # top of a cache that is already at its budget.
                    while (
                        self._entries
                        and self._current_memory + candidate[1].payload
                        > self._max_memory
                    ):
                        self._evict_lru(spill=True)
            if candidate is not None:
                key, record, reusable = candidate
                self._restore_from_disk(tier, tokens_key, key, record)
                with self._lock:
                    cache, remaining = self._fetch_locked(tokens, tokens_key)
                    if reusable < len(key) and len(tokens) - len(remaining) <= matched:
                        tier.note_failed_rewind(key, record, reusable)
                    return cache, remaining
        with self._lock:
            return self._fetch_locked(tokens, tokens_key)

    def restore_bytes(self, tokens: list[int]) -> int:
        """What :meth:`fetch` would allocate to load ``tokens`` from disk."""
        tokens_key = tuple(tokens)
        with self._lock:
            tier = self._disk_tier
            if not tokens or tier is None or disk_caches.disabled():
                return 0
            matched = self._probe_locked(tokens, tokens_key).matched_tokens
            found = tier.match(tokens_key, matched, self._max_memory)
        return found[1].payload if found else 0

    def _restore_from_disk(self, tier, tokens_key, key, record) -> None:
        if (restored := tier.load(key, record)) is None:
            return
        cache, boundary = restored
        try:
            if not (key == tokens_key and _cache_has_non_trimmable(cache)):
                if self.store(
                    list(key),
                    cache,
                    evict_prefixes=False,
                    message_boundary=boundary,
                    _disk_record=record,
                ):
                    tier.record_restore()
        except Exception as exc:
            tier.reject(key, record, exc)

    def shared_prefix_length(self, tokens: list[int]) -> int:
        """Most leading tokens ``tokens`` shares with any stored entry.

        A read-only probe: it neither counts as a lookup nor touches recency.
        The entries sharing the longest prefix with a key sort next to it, so
        only the two neighbours of its insertion point are compared.
        """
        key = tuple(tokens)
        best = 0
        with self._lock:
            keys = self._sorted_keys
            idx = bisect.bisect_left(keys, key)
            for neighbour in keys[max(idx - 1, 0) : idx + 1]:
                best = max(best, _shared_length(key, neighbour))
        return best

    def probe(self, tokens: list[int]) -> PrefixProbe:
        """Report what ``fetch(tokens)`` would reuse, with no side effects.

        Unlike ``fetch`` this does not touch the LRU order or statistics, does
        not deep-copy, decompress or trim any cache arrays, and does not set
        ``_last_match_type``.  It walks the same candidate order as
        ``_fetch_locked`` (exact → supersequence → longer restorable LCP → prefix)
        and reports the reusable prefix length.  For matches that would need a rewind it is
        conservative: it counts them only when the rewind can be shown
        feasible from cache metadata alone (hybrid checkpoints, plain KV
        layers), so it may report fewer tokens than ``fetch`` would reuse. A later
        restore failure can also make ``fetch`` fall back to a shorter prefix.
        """
        if not tokens:
            return PrefixProbe(0, "miss")
        tokens_key = tuple(tokens)
        with self._lock:
            return self._probe_locked(tokens, tokens_key)

    def _probe_locked(
        self, tokens: list[int], tokens_key: tuple[int, ...]
    ) -> PrefixProbe:
        exact_entry = self._entries.get(tokens_key)
        unusable_non_trimmable_exact = bool(
            exact_entry is not None and exact_entry.non_trimmable
        )
        if exact_entry is not None and not unusable_non_trimmable_exact:
            return PrefixProbe(len(tokens), "exact", self._takeable(exact_entry))

        best_match, best_length, best_super = self._match_candidates_locked(
            tokens_key, unusable_non_trimmable_exact
        )

        if best_super is not None:
            n_cached = len(best_super.tokens)
            n_requested = len(tokens)
            excess = n_cached - n_requested
            has_non_trimmable = any(_layer_forbids_trim(lc) for lc in best_super.cache)
            if excess > 0 and has_non_trimmable:
                position = _snap_position(best_super.cache, n_cached, n_requested)
                if position > best_length:
                    return PrefixProbe(position, "supersequence")
            elif excess > 0:
                if _rewind_feasible(best_super.cache, excess):
                    return PrefixProbe(n_requested, "supersequence")
            else:
                return PrefixProbe(n_requested, "supersequence")

        best_lcp_entry, best_lcp_length = self._lcp_candidate_locked(tokens_key)
        if best_lcp_entry is not None and best_lcp_length > best_length:
            has_non_trimmable = any(
                _layer_forbids_trim(lc) for lc in best_lcp_entry.cache
            )
            if not has_non_trimmable:
                if _rewind_feasible(
                    best_lcp_entry.cache,
                    len(best_lcp_entry.tokens) - best_lcp_length,
                ):
                    return PrefixProbe(best_lcp_length, "lcp")
            else:
                position = _snap_position(
                    best_lcp_entry.cache, len(best_lcp_entry.tokens), best_lcp_length
                )
                if position > best_length:
                    return PrefixProbe(position, "lcp")

        if best_match is not None:
            return PrefixProbe(best_length, "prefix", self._takeable(best_match))

        return PrefixProbe(0, "miss")

    def _takeable(self, entry: _CacheEntry) -> bool:
        if entry.protected or entry.from_disk or self._config.kv_turboquant:
            return False
        if not self._config.kv_quantize:
            return True
        # A quantized entry is handed over as it is stored, which only the
        # matching live format can consume. Expanding it for any other
        # consumer would allocate the full-precision prefix after all.
        live = self.live_quantization
        if live is None:
            return False
        from .quantized_batch_cache import packed_handover_compatible

        return packed_handover_compatible(entry.cache, live[0], live[1])

    def take(self, tokens: list[int]) -> tuple[list[Any], list[int], str] | None:
        """Move the entry ``fetch(tokens)`` would clone out of the cache.

        Returns ``(cache, remaining_tokens, match_type)`` and drops the entry,
        or ``None`` when ``probe`` does not report a takeable match; the caller
        then falls back to ``fetch``. Unlike ``fetch`` nothing is copied, so
        resuming costs no second copy of the prefix. The caller owns the state
        from here on: the prefix is cached again only when the request stores
        it, and is lost if the request is abandoned first.
        """
        if not tokens:
            return None
        tokens_key = tuple(tokens)
        with self._lock:
            probe = self._probe_locked(tokens, tokens_key)
            if (
                self._disk_tier is not None
                and not disk_caches.disabled()
                and self._disk_tier.match(
                    tokens_key, probe.matched_tokens, self._max_memory
                )
                is not None
            ):
                return None
            entry = None
            if probe.takeable:
                exact = self._entries.get(tokens_key)
                if probe.match_type == "exact":
                    entry = exact
                else:
                    entry = self._match_candidates_locked(
                        tokens_key, bool(exact is not None and exact.non_trimmable)
                    )[0]
            if entry is None or len(entry.tokens) != probe.matched_tokens:
                return None
            # A hand-over is a hit, not an eviction.
            self._evict_entry_locked(
                entry.tokens, reason="takeover", count_eviction=False
            )
            self._stats.hits += 1
            self._stats.tokens_saved += probe.matched_tokens
            self._last_match_type = probe.match_type
            return entry.cache, list(tokens[probe.matched_tokens :]), probe.match_type

    def _match_candidates_locked(
        self, tokens_key: tuple[int, ...], unusable_non_trimmable_exact: bool
    ) -> tuple[_CacheEntry | None, int, _CacheEntry | None]:
        """Longest stored strict prefix and longest supersequence of ``tokens_key``.

        Pure lookup shared by ``fetch`` and ``probe``: touches no LRU order,
        statistics or cache arrays.  Returns ``(prefix_entry, prefix_len,
        supersequence_entry)``.
        """
        # --- O(log N) prefix & supersequence match via sorted index ---
        best_match: _CacheEntry | None = None
        best_length = 0
        best_super: _CacheEntry | None = None

        # R15-P1: radix fast-path. The trie walk gives us the longest
        # stored prefix of ``tokens`` in O(prefix_len) — strictly faster
        # than the bisect+backscan for any non-trivial cache. We only use
        # the result for the prefix match; the supersequence and LCP
        # paths still run through the sorted index (a supersequence means
        # "a stored entry LONGER than my query that starts with my
        # query", which the radix's "stop at terminal" semantics don't
        # produce — that path is a separate traversal we can ship in a
        # follow-up if profiling shows it dominates). When the prefix
        # match here resolves, we skip the entire backwards bisect scan
        # below, which is where the 3-5× lookup-latency win comes from
        # on shared-system-prompt workloads.
        if self._radix_index is not None:
            try:
                # A non-trimmable exact entry cannot seed generation because
                # the scheduler re-forwards the final prompt token. Ask the
                # radix directly for a strict prefix instead of accepting its
                # unusable exact terminal and relying on the sorted fallback.
                radix_query = (
                    tokens_key[:-1] if unusable_non_trimmable_exact else tokens_key
                )
                matched_tokens, matched_key = self._radix_index.longest_prefix(
                    radix_query
                )
            except Exception as exc:  # pragma: no cover — defensive
                logger.warning(f"[radix] longest_prefix failed: {exc}")
                matched_key = None
            if (
                matched_key is not None
                and matched_key in self._entries
                and not (unusable_non_trimmable_exact and matched_key == tokens_key)
            ):
                # An exact match would have been caught by the O(1) dict
                # lookup above, so any terminal we find here is strictly
                # shorter than the query — i.e. a prefix match.
                best_match = self._entries[matched_key]
                best_length = len(matched_key)

        # Skip the backwards-scan for prefix matches when the radix
        # already returned an answer — the radix is exact for the longest-
        # stored-prefix question, so anything the bisect would find would
        # be a redundant (and strictly equal-or-shorter) match.
        radix_resolved_prefix = self._radix_index is not None and best_match is not None

        sorted_keys = self._sorted_keys
        if sorted_keys and not radix_resolved_prefix:
            # Find insertion point for tokens_key in the sorted list.
            # Keys that are prefixes of tokens_key or supersequences will be
            # clustered around this position due to lexicographic ordering.
            idx = bisect.bisect_left(sorted_keys, tokens_key)

            # Scan backwards from idx to find cached keys that are PREFIXES
            # of tokens_key (shorter cached sequences).  A prefix P of T
            # satisfies P <= T lexicographically, so P is at idx-1 or earlier.
            for i in range(idx - 1, -1, -1):
                cached_key = sorted_keys[i]
                cached_len = len(cached_key)
                if cached_len >= len(tokens_key):
                    continue  # Not a prefix (same length or longer)
                # Check if cached_key is a prefix of tokens_key
                if tokens_key[:cached_len] == cached_key:
                    if cached_len > best_length:
                        best_match = self._entries[cached_key]
                        best_length = cached_len
                    # Found best prefix — shorter entries can't be longer
                    break
                # Once we go past the prefix range, stop
                if cached_key[0] != tokens_key[0]:
                    break
        if sorted_keys:
            idx = bisect.bisect_left(sorted_keys, tokens_key)

            # Scan forward from idx to find cached keys that are SUPERSEQUENCES
            # of tokens_key (longer cached sequences starting with tokens_key).
            for i in range(idx, len(sorted_keys)):
                cached_key = sorted_keys[i]
                cached_len = len(cached_key)
                if unusable_non_trimmable_exact and cached_key == tokens_key:
                    continue
                if cached_len < len(tokens_key):
                    continue
                # Check if tokens_key is a prefix of cached_key
                if cached_key[: len(tokens_key)] == tokens_key:
                    if best_super is None or cached_len > len(best_super.tokens):
                        best_super = self._entries[cached_key]
                else:
                    # Past the supersequence range
                    break
        return best_match, best_length, best_super

    def _lcp_candidate_locked(
        self, tokens_key: tuple[int, ...]
    ) -> tuple[_CacheEntry | None, int]:
        """Nearest stored neighbour sharing the longest common prefix (pure).

        Shared by ``fetch`` and ``probe``.  Returns ``(entry, lcp_len)`` with
        ``(None, 0)`` when no neighbour shares a prefix.
        """
        sorted_keys = self._sorted_keys
        best_lcp_entry: _CacheEntry | None = None
        best_lcp_length = 0

        if sorted_keys:
            idx = bisect.bisect_left(sorted_keys, tokens_key)
            # Check neighbors around insertion point (they share the most
            # common prefix due to lexicographic ordering).
            for i in (idx - 1, idx):
                if i < 0 or i >= len(sorted_keys):
                    continue
                cached_key = sorted_keys[i]
                if cached_key == tokens_key:
                    continue  # Skip exact (already handled)
                min_len = min(len(cached_key), len(tokens_key))
                if min_len <= best_lcp_length:
                    continue
                # Compute LCP length
                lcp = 0
                for j in range(min_len):
                    if cached_key[j] != tokens_key[j]:
                        break
                    lcp = j + 1
                if lcp > best_lcp_length:
                    best_lcp_entry = self._entries[cached_key]
                    best_lcp_length = lcp
                    logger.debug(
                        f"[cache_fetch] LCP scan: cached_len={len(cached_key)} "
                        f"req_len={len(tokens_key)} lcp={lcp}"
                    )
        return best_lcp_entry, best_lcp_length

    def _fetch_locked(
        self, tokens: list[int], tokens_key: tuple[int, ...]
    ) -> tuple[list[Any] | None, list[int]]:
        # --- O(1) exact match ---
        #
        # The scheduler starts generation by forwarding the final prompt token
        # once more.  A cache captured at the full N-token boundary therefore
        # has to be trimmed to N-1 before it can be consumed.  Recurrent and
        # DeepSeek-V4 pooling caches cannot do that.  Treat their exact entry as
        # unusable here and continue looking for a strict stored prefix (the
        # N-1 snapshot or a message boundary); returning the exact entry only
        # makes the scheduler discard it and full-prefill the request.
        exact_entry = self._entries.get(tokens_key)
        unusable_non_trimmable_exact = bool(
            exact_entry is not None and exact_entry.non_trimmable
        )
        if exact_entry is not None and not unusable_non_trimmable_exact:
            entry = exact_entry
            self._entries.move_to_end(tokens_key)
            self._stats.hits += 1
            self._stats.tokens_saved += len(tokens)
            self._last_match_type = "exact"
            # Deep copy: cache objects have mutable offset/state that
            # generation modifies in-place, corrupting the stored entry.
            cache_out = copy.deepcopy(entry.cache)
            cache_out = self._decompress_cache(cache_out)
            return cache_out, []

        # --- O(log N) prefix & supersequence match via sorted index ---
        best_match, best_length, best_super = self._match_candidates_locked(
            tokens_key, unusable_non_trimmable_exact
        )

        # --- Supersequence match handling ---
        if best_super is not None:
            n_cached = len(best_super.tokens)
            n_requested = len(tokens)
            excess = n_cached - n_requested

            has_non_trimmable = any(_layer_forbids_trim(lc) for lc in best_super.cache)

            if excess > 0 and has_non_trimmable:
                snapped = _snap_hybrid_trim(best_super.cache, n_cached, n_requested)
                if snapped is not None and snapped[1] > best_length:
                    snapped_cache, position = snapped
                    self._entries.move_to_end(best_super.tokens)
                    self._stats.hits += 1
                    self._stats.tokens_saved += position
                    self._last_match_type = "supersequence"
                    logger.info(
                        "[cache_fetch] supersequence snapped to checkpoint: "
                        "requested=%d entry_len=%d resumed_at=%d",
                        n_requested,
                        n_cached,
                        position,
                    )
                    snapped_cache = self._decompress_cache(snapped_cache)
                    return snapped_cache, tokens[position:]
                logger.debug(
                    "[cache_fetch] supersequence match skipped: "
                    "non-trimmable cache layers (hybrid model)"
                )
            elif excess > 0:
                trimmed_cache = _trim_cache_offset(best_super.cache, excess)
                if trimmed_cache is None:
                    logger.info(
                        "[cache_fetch] supersequence match skipped: cache "
                        "could not rewind exactly by %d tokens",
                        excess,
                    )
                    best_super = None
                else:
                    self._entries.move_to_end(best_super.tokens)
                    self._stats.hits += 1
                    self._stats.tokens_saved += n_requested
                    self._last_match_type = "supersequence"
                    trimmed_cache = self._decompress_cache(trimmed_cache)
                    return trimmed_cache, []
            else:
                self._entries.move_to_end(best_super.tokens)
                self._stats.hits += 1
                self._stats.tokens_saved += n_requested
                self._last_match_type = "supersequence"
                cache_out = copy.deepcopy(best_super.cache)
                cache_out = self._decompress_cache(cache_out)
                return cache_out, []

        # --- LCP (Longest Common Prefix) for divergent sequences ---
        # This handles the agentic pattern: same system+context prefix
        # but different final user message.  Use the sorted index to find
        # the nearest neighbor which likely shares the longest prefix.
        best_lcp_entry, best_lcp_length = self._lcp_candidate_locked(tokens_key)

        # Only displace a usable stored prefix when metadata proves the LCP
        # can resume farther. Keep the prefix candidate intact: restoration
        # may still fail, in which case it remains our fallback.
        if best_match is not None and best_lcp_entry is not None:
            position = 0
            if best_lcp_length > best_length:
                if any(_layer_forbids_trim(c) for c in best_lcp_entry.cache):
                    position = _snap_position(
                        best_lcp_entry.cache,
                        len(best_lcp_entry.tokens),
                        best_lcp_length,
                    )
                elif _rewind_feasible(
                    best_lcp_entry.cache, len(best_lcp_entry.tokens) - best_lcp_length
                ):
                    position = best_lcp_length
            if position <= best_length:
                best_lcp_entry = None

        if best_lcp_entry is not None and best_lcp_length > 0:
            excess = len(best_lcp_entry.tokens) - best_lcp_length

            has_non_trimmable = any(
                _layer_forbids_trim(lc) for lc in best_lcp_entry.cache
            )
            logger.debug(
                f"[cache_fetch] LCP candidate: lcp={best_lcp_length} "
                f"entry_len={len(best_lcp_entry.tokens)} excess={excess} "
                f"non_trimmable={has_non_trimmable} "
                f"cache_layers={len(best_lcp_entry.cache)} "
                f"layer_types={[type(lc).__name__ for lc in best_lcp_entry.cache[:3]]}"
            )

            if not has_non_trimmable:
                trimmed_cache = _trim_cache_offset(best_lcp_entry.cache, excess)
                if trimmed_cache is not None:
                    self._entries.move_to_end(best_lcp_entry.tokens)
                    self._stats.hits += 1
                    self._stats.tokens_saved += best_lcp_length
                    remaining = tokens[best_lcp_length:]
                    logger.debug(
                        f"[cache_fetch] LCP hit: shared={best_lcp_length} "
                        f"trimmed={excess} remaining={len(remaining)}"
                    )
                    self._last_match_type = "lcp"
                    trimmed_cache = self._decompress_cache(trimmed_cache)
                    return trimmed_cache, remaining
                logger.info(
                    "[cache_fetch] LCP unavailable: shared=%d entry_len=%d "
                    "cache could not rewind exactly by %d tokens",
                    best_lcp_length,
                    len(best_lcp_entry.tokens),
                    excess,
                )

            if has_non_trimmable:
                snapped = _snap_hybrid_trim(
                    best_lcp_entry.cache, len(best_lcp_entry.tokens), best_lcp_length
                )
                if snapped is not None:
                    snapped_cache, position = snapped
                    self._entries.move_to_end(best_lcp_entry.tokens)
                    self._stats.hits += 1
                    self._stats.tokens_saved += position
                    self._last_match_type = "lcp"
                    logger.info(
                        "[cache_fetch] LCP snapped to checkpoint: shared=%d "
                        "entry_len=%d resumed_at=%d remaining=%d",
                        best_lcp_length,
                        len(best_lcp_entry.tokens),
                        position,
                        len(tokens) - position,
                    )
                    snapped_cache = self._decompress_cache(snapped_cache)
                    return snapped_cache, tokens[position:]
                logger.info(
                    "[cache_fetch] LCP unavailable: shared=%d entry_len=%d "
                    "requested_len=%d non_trimmable=True",
                    best_lcp_length,
                    len(best_lcp_entry.tokens),
                    len(tokens),
                )

        # --- Prefix match ---
        if best_match is not None:
            self._entries.move_to_end(best_match.tokens)
            self._stats.hits += 1
            self._stats.tokens_saved += best_length
            remaining = tokens[best_length:]
            self._last_match_type = "prefix"
            cache_out = copy.deepcopy(best_match.cache)
            cache_out = self._decompress_cache(cache_out)
            return cache_out, remaining

        self._stats.misses += 1
        self._last_match_type = "miss"

        return None, tokens

    def store(
        self,
        tokens: list[int],
        cache: list[Any],
        evict_prefixes: bool = True,
        *,
        message_boundary: bool = False,
        cache_persist: bool = True,
        _disk_record=None,
    ) -> bool:
        """
        Store KV cache for future reuse.

        This method stores the cache reference directly (no copy) and
        tracks memory usage. If memory limit is exceeded, LRU entries
        are evicted until there's room.

        Args:
            tokens: Token sequence that was processed.
            cache: The computed KV cache to store.
            evict_prefixes: If True, evict existing entries whose token
                sequence is a strict prefix of ``tokens``.  Set to False
                when storing prompt+output entries to preserve prompt-only
                entries created by prompt_cache_save (those are the entries
                that future requests will actually match).
            cache_persist: False keeps this entry in RAM only. A later
                duplicate store cannot re-enable persistence for that entry.
            message_boundary: Mark an exact conversational boundary. These
                entries are preferred by deadline-limited disk persistence
                because non-trimmable hybrid caches can only resume them at
                their exact token length.

        Returns:
            True if stored successfully, False if rejected.
        """
        if not tokens or not cache:
            return False

        # Reuse-cache gate for hybrid recurrent-state models (#1025 / #1058).
        #
        # If ANY layer is a non-trimmable recurrent-state cache (ArraysCache /
        # CacheList-wrapping-one, from GatedDeltaNet / Mamba MoE models), the
        # entry is dropped by default. Granularity = whole entry, not
        # per-layer, because reconstruction needs ALL layers (a half-populated
        # entry with only the KVCache layers cannot resume a hybrid model —
        # mlx-lm rebuilds the full cache list or nothing).
        #
        # #1103 refinement: the trim-free fetch paths (exact match and
        # prefix-extension) CAN safely serve these entries — resuming a stored
        # prefix at its own token boundary needs no trim, and that reuse is
        # exactly the #214-era within-conversation speedup. When
        # ``hybrid_reuse_max_entries > 0`` we therefore store the entry
        # (flagged ``non_trimmable``) instead of dropping it, and enforce a
        # dedicated LRU bound over non-trimmable entries after insert (below)
        # so cross-conversation unique-superset keys can never accumulate
        # unbounded the way #1025 observed. With the default of 0 this branch
        # is byte-for-byte the #1075 behavior: the per-request recurrent state
        # has NO lingering reference in ``_entries`` and is reclaimed by
        # ``mx.clear_cache()`` / GC once the request object drops its own
        # reference in ``_cleanup_finished``.
        if (
            _cache_has_non_trimmable(cache)
            and self._config.hybrid_reuse_max_entries <= 0
        ):
            self._stats.non_trimmable_skips += 1
            logger.debug(
                "[cache_store] skipped hybrid recurrent-state entry "
                "(%d tokens): non-trimmable layer present, not reusable — "
                "dropping to avoid leak (#1025/#1058)",
                len(tokens),
            )
            return False

        # Rewinding cuts a cache by a number of tokens, so one that is longer than
        # its tokens would keep part of this conversation in another one.
        length = max(_lengths(cache), default=0)
        if length > len(tokens):
            logger.warning(
                "[cache_store] not kept: the cache holds %d tokens, expected %d",
                length,
                len(tokens),
            )
            return False

        tokens_key = tuple(tokens)

        # Fast path: already cached — bump LRU and skip expensive trim/quantize.
        # Holds the lock briefly so the bump is consistent with concurrent fetch.
        with self._lock:
            if tokens_key in self._entries:
                if not cache_persist and self._disk_tier is not None:
                    # A resident entry restored from disk still has its
                    # spilled copy; it must go with the persistence opt-out.
                    self._disk_tier.delete(self._disk_tier.forget(tokens_key))
                self._entries[tokens_key].cache_persist &= cache_persist
                if message_boundary:
                    self._message_boundary_sequence += 1
                    existing = self._entries[tokens_key]
                    existing.message_boundary = True
                    existing.message_boundary_sequence = self._message_boundary_sequence
                self._entries.move_to_end(tokens_key)
                return True

        # Trim oversized KV arrays to actual used size (pure compute, no shared
        # state — kept outside the lock so concurrent fetch isn't blocked).
        cache = _trim_to_offset(cache)

        # Compress cache for storage (TurboQuant or standard quantization)
        if (
            self._config.kv_turboquant
            and len(tokens) >= self._config.kv_min_quantize_tokens
        ):
            cache = _turboquant_compress_cache(
                cache,
                self._config.kv_turboquant_bits,
                self._config.kv_turboquant_group_size,
                self._config.kv_turboquant_mode,
            )
        elif (
            self._config.kv_quantize
            and len(tokens) >= self._config.kv_min_quantize_tokens
        ):
            cache = _quantize_cache(
                cache, self._config.kv_bits, self._config.kv_group_size
            )

        # Create entry and estimate memory (pure compute, no shared state).
        entry = _CacheEntry.create(
            tokens,
            cache,
            message_boundary=message_boundary,
            cache_persist=cache_persist,
        )

        # Check if single entry exceeds limit
        if entry.memory_bytes > self._max_memory:
            logger.warning(
                f"Cache entry too large: {entry.memory_bytes / _BYTES_PER_MB:.1f}MB "
                f"exceeds limit {self._max_memory / _BYTES_PER_MB:.1f}MB"
            )
            return False

        # An entry restored from disk stays lazy until a request reads it.
        if _disk_record is None:
            _settle_cache(cache)

        tier = self._disk_tier
        if tier is not None:
            tier.prepare(entry)

        with self._lock:
            # Re-check exact match: a concurrent store may have inserted
            # the same key while we were trimming/compressing outside the
            # lock. Just bump LRU and bail.
            if _disk_record is not None:
                tier = self._disk_tier
                if (
                    tier is None
                    or disk_caches.disabled()
                    or not tier.contains(tokens_key, _disk_record)
                ):
                    return False
                entry.from_disk = True
            if not cache_persist and self._disk_tier is not None:
                # A prefix excluded from persistence must not come back from
                # an earlier spill of the same key. Runs under the cache lock
                # so no concurrent eviction can re-queue the resident copy.
                self._disk_tier.delete(self._disk_tier.forget(tokens_key))
            if tokens_key in self._entries:
                self._entries[tokens_key].cache_persist &= cache_persist
                if message_boundary:
                    self._message_boundary_sequence += 1
                    existing = self._entries[tokens_key]
                    existing.message_boundary = True
                    existing.message_boundary_sequence = self._message_boundary_sequence
                self._entries.move_to_end(tokens_key)
                return True

            # Prefix-subset eviction: remove entries whose token sequence
            # is a strict prefix of the new entry.  Uses sorted index for
            # O(log N + K) lookup instead of O(N) scan.
            if evict_prefixes and self._sorted_keys:
                to_remove = []
                pinned = self._pin_holders_locked()
                idx = bisect.bisect_left(self._sorted_keys, tokens_key)
                # Scan backwards — prefixes of tokens_key are immediately before idx
                for i in range(idx - 1, -1, -1):
                    key = self._sorted_keys[i]
                    klen = len(key)
                    if klen >= len(tokens_key):
                        continue
                    if tokens_key[:klen] == key:
                        if key not in pinned:
                            to_remove.append(key)
                    elif key[0] != tokens_key[0]:
                        break
                for key in to_remove:
                    # Remove from sorted index FIRST so a concurrent fetch
                    # never sees a key in the index that's missing from
                    # _entries (was the source of issue #163's KeyError
                    # under the higher store() rate from PR #165).
                    self._remove_from_sorted(key)
                    if self._radix_index is not None:
                        try:
                            self._radix_index.remove(key)
                        except Exception as exc:  # pragma: no cover
                            logger.warning(
                                f"[radix] remove failed for {len(key)} tokens: {exc}"
                            )
                    old = self._entries.pop(key)
                    self._ledger_remove(old)
                    self._stats.evictions += 1
                    logger.debug(
                        f"[prefix_evict] removed {len(key)} tokens, "
                        f"freed {old.memory_bytes / _BYTES_PER_MB:.2f}MB, "
                        f"new_entry={len(tokens_key)} tokens"
                    )
                if to_remove:
                    self._stats.entry_count = len(self._entries)
                    self._stats.current_memory_bytes = self._current_memory

            # Evict until we have room
            while (
                self._current_memory + self._ledger_cost(entry) > self._max_memory
                or len(self._entries) >= self._config.max_entries
            ) and self._entries:
                self._evict_lru(spill=True)

            # Store entry. Insert into _entries before _sorted_keys so
            # that even if a future change drops the lock, fetch never
            # observes a key in sorted_keys that's missing from entries.
            if message_boundary:
                self._message_boundary_sequence += 1
                entry.message_boundary_sequence = self._message_boundary_sequence
            self._entries[tokens_key] = entry
            self._note_stored_locked(tokens_key)
            self._ledger_add(entry)
            bisect.insort(self._sorted_keys, tokens_key)
            self._stats.entry_count = len(self._entries)
            self._stats.current_memory_bytes = self._current_memory
            # R15-P1: keep the radix index in sync. Insert happens INSIDE
            # the cache lock so the radix and ``_entries`` are observed
            # coherently from concurrent fetchers. Skips silently if the
            # radix is not wired (``hash`` mode) — the bisect path stays
            # the source of truth in that case.
            if self._radix_index is not None:
                try:
                    self._radix_index.insert(tokens_key)
                except Exception as exc:  # pragma: no cover — defensive
                    logger.warning(
                        f"[radix] insert failed for {len(tokens_key)} tokens: {exc}"
                    )

            # #1103: dedicated LRU bound over non-trimmable (hybrid
            # recurrent-state) entries — the recovered reuse can otherwise
            # re-open the #1025 leak. Only the hybrid store path pays the scan.
            if entry.non_trimmable:
                self._enforce_hybrid_bound_locked()

        logger.debug(
            f"Stored cache: {len(tokens)} tokens, "
            f"{entry.memory_bytes / _BYTES_PER_MB:.2f}MB, "
            f"total={self._current_memory / _BYTES_PER_MB:.1f}MB"
        )

        return True

    def _remove_from_sorted(self, key: tuple[int, ...]) -> None:
        """Remove a key from the sorted index using bisect for O(log N)."""
        idx = bisect.bisect_left(self._sorted_keys, key)
        if idx < len(self._sorted_keys) and self._sorted_keys[idx] == key:
            self._sorted_keys.pop(idx)

    def _ledger_cost(self, entry: _CacheEntry) -> int:
        """Bytes storing ``entry`` adds: arrays a resident entry already
        holds are not charged again. Caller must hold ``self._lock``."""
        refs = self._shared_refs
        return (
            entry.memory_bytes
            - entry.shared_bytes
            + sum(size for arr, size in entry.shared_arrays if id(arr) not in refs)
        )

    def _ledger_add(self, entry: _CacheEntry) -> None:
        """Charge ``entry`` to the ledger. Caller must hold ``self._lock``."""
        self._current_memory += self._ledger_cost(entry)
        for arr, size in entry.shared_arrays:
            ref = self._shared_refs.get(id(arr))
            if ref is None:
                self._shared_refs[id(arr)] = [1, size, arr]
            else:
                ref[0] += 1

    def _ledger_remove(self, entry: _CacheEntry) -> None:
        """Release ``entry`` from the ledger; an array another resident entry
        still holds stays charged. Caller must hold ``self._lock``."""
        freed = entry.memory_bytes - entry.shared_bytes
        for arr, size in entry.shared_arrays:
            ref = self._shared_refs.get(id(arr))
            if ref is None:
                continue
            ref[0] -= 1
            if ref[0] <= 0:
                del self._shared_refs[id(arr)]
                freed += size
        self._current_memory -= freed

    def _evict_lru(self, *, spill: bool = False, keep: int = 0) -> bool:
        """Evict the least recently used entry.

        Caller must hold ``self._lock``. The entry holding a pinned prefix goes
        only when no other is left: callers loop on this to free memory, so it
        must never refuse.
        """
        if not spill and self._disk_tier is not None:
            self._disk_tier.drop_queued()
        if len(self._entries) <= keep:
            return False

        # Peek the oldest key.
        pinned = self._pin_holders_locked()
        tokens_key = next(
            (key for key in self._entries if key not in pinned),
            next(iter(self._entries)),
        )
        self._evict_entry_locked(tokens_key, reason="lru_evict", spill=spill)
        return True

    def pin_prefix(self, tokens: list[int]) -> None:
        """Keep one entry that can serve ``tokens`` out of LRU eviction.

        The prefix need not be stored yet, and nothing is stored for it: the pin
        applies to whichever entry covers it when room is needed. At most
        ``_MAX_PINNED_PREFIXES`` recent prefixes are kept.
        """
        key = tuple(tokens)
        if not key:
            return
        with self._lock:
            self._pins[key] = None
            self._pins.move_to_end(key)
            while len(self._pins) > _MAX_PINNED_PREFIXES:
                dropped, _ = self._pins.popitem(last=False)
                self._pin_holder.pop(dropped, None)

    def _pin_holders_locked(self) -> set[tuple[int, ...]]:
        """The entry to keep for each pinned prefix: the one that restores most
        of it, and the smallest among equals. Caller must hold ``self._lock``."""
        holders = set()
        for pin in self._pins:
            holder = self._pin_holder.get(pin)
            if pin not in self._pin_holder or (
                holder is not None and holder not in self._entries
            ):
                holder = None
                for key in self._entries:
                    holder = self._better_holder_locked(pin, holder, key)
                self._pin_holder[pin] = holder
            if holder is not None:
                holders.add(holder)
        return holders

    def _note_stored_locked(self, key: tuple[int, ...]) -> None:
        """Let a newly stored entry take over the pins it serves better."""
        for pin, holder in list(self._pin_holder.items()):
            if holder is not None and (holder == key or holder not in self._entries):
                del self._pin_holder[pin]  # replaced or gone: choose again
            else:
                self._pin_holder[pin] = self._better_holder_locked(pin, holder, key)

    def _better_holder_locked(
        self,
        pin: tuple[int, ...],
        holder: tuple[int, ...] | None,
        key: tuple[int, ...],
    ) -> tuple[int, ...] | None:
        entry = self._entries[key]
        covered = self._covered_length(key, entry, pin)
        # Sharing only a template header is not holding the prompt.
        if covered * 2 < len(pin):
            return holder
        if holder is None:
            return key
        held = self._entries[holder]
        held_covered = self._covered_length(holder, held, pin)
        better = (covered, -entry.memory_bytes) > (held_covered, -held.memory_bytes)
        return key if better else holder

    @staticmethod
    def _covered_length(
        key: tuple[int, ...], entry: _CacheEntry, prefix: tuple[int, ...]
    ) -> int:
        """Leading tokens of ``prefix`` that ``entry`` could restore."""
        shared = _shared_length(key, prefix)
        if shared == len(key):
            return shared
        if entry.non_trimmable:
            return _snap_position(entry.cache, len(key), shared)
        return shared if _rewind_feasible(entry.cache, len(key) - shared) else 0

    def _evict_entry_locked(
        self,
        tokens_key: tuple[int, ...],
        reason: str,
        *,
        count_eviction: bool = True,
        spill: bool = False,
    ) -> None:
        """Evict one entry by key with full index/ledger bookkeeping.

        Caller must hold ``self._lock`` and guarantee ``tokens_key`` is
        present. Drops the sorted-index entry first so a fetch without the
        lock can't trip the orphaned-sorted-key KeyError.
        """
        self._remove_from_sorted(tokens_key)
        if self._radix_index is not None:
            try:
                self._radix_index.remove(tokens_key)
            except Exception as exc:  # pragma: no cover — defensive
                logger.warning(
                    f"[radix] {reason} remove failed for {len(tokens_key)} tokens: {exc}"
                )
        entry = self._entries.pop(tokens_key)
        self._ledger_remove(entry)
        if count_eviction:
            self._stats.evictions += 1
        if spill and self._disk_tier is not None:
            self._disk_tier.enqueue(entry)
        self._stats.entry_count = len(self._entries)
        self._stats.current_memory_bytes = self._current_memory

        logger.debug(
            f"[{reason}] removed {len(tokens_key)} tokens, "
            f"freed {entry.memory_bytes / _BYTES_PER_MB:.2f}MB"
        )

    def _enforce_hybrid_bound_locked(self) -> list[tuple[int, ...]]:
        """Enforce the ``hybrid_reuse_max_entries`` bound over EVICTABLE
        (unprotected) non-trimmable (hybrid recurrent-state) entries.

        Caller must hold ``self._lock``. Returns the LIST of evicted keys (in
        eviction order) so the persistent-load path can reconcile its loaded
        tallies against only the keys that belonged to THIS import — a bound
        pass may evict PRE-EXISTING evictable non-trimmable entries (merge mode)
        that were never part of the current load and must not be subtracted.

        #1103: non-trimmable entries carry unique-superset keys across
        conversations (#1025), so unlike KV-only entries they are never
        reclaimed by prefix-subset eviction and can pile up unbounded. This
        bound is the single source of truth for how many OPPORTUNISTIC ones are
        retained.

        PROTECTED vs EVICTABLE (ported from SGLang RadixCache ``lock_ref`` /
        vLLM ``KVCacheBlock.ref_cnt`` — see ``_CacheEntry.protected``):
        explicitly-loaded entries (disk import #476 + auto-load-on-startup)
        carry ``protected=True`` and are EXCLUDED from the candidate set here,
        exactly as SGLang's ``evict()`` only draws from ``evictable_leaves``
        (nodes with ``lock_ref == 0``). They are therefore exempt from BOTH the
        ``N <= 0`` drop AND the ``N > 0`` count/trim below. The bound acts on
        the opportunistic (live-store #1075) set ONLY.

        Semantics over the EVICTABLE set:

        * ``hybrid_reuse_max_entries <= 0`` (disabled, the default) → drop ALL
          evictable non-trimmable entries (``keep = max(limit, 0) == 0``).
        * ``> 0`` → LRU-evict the oldest evictable non-trimmable entries until
          at most N remain. ``_entries`` is an ``OrderedDict`` in LRU order, so
          the head of the filtered list is the least-recently-used.

        Called UNCONDITIONALLY at BOTH sites (live-store after inserting a
        fresh non-trimmable entry; disk-load commit after installing a staged
        set). Because protected entries are excluded from the candidate set,
        the disk-load call no longer needs a ``N > 0`` guard — an explicit
        import is protected and survives regardless of N, while any legacy
        UNPROTECTED opportunistic entry still obeys the bound.
        """
        limit = self._config.hybrid_reuse_max_entries
        # PROTECTED entries (explicit import / auto-load) are never candidates —
        # the SGLang ``evictable_leaves`` exclusion of ``lock_ref > 0`` nodes.
        # Nor is the one holding a pinned system prompt.
        pinned = self._pin_holders_locked()
        evictable_non_trimmable_keys = [
            key
            for key, e in self._entries.items()
            if e.non_trimmable and not e.protected and key not in pinned
        ]
        # limit <= 0 disables reuse: ``max(limit, 0)`` keeps NONE, dropping
        # every EVICTABLE non-trimmable entry (matches the store-path ``<= 0``
        # drop-at-store). Slice the eviction prefix once — the head of the
        # LRU-ordered list is oldest — instead of repeated ``pop(0)`` (O(n**2)
        # on a large persisted snapshot).
        keep = max(limit, 0)
        n_evict = max(0, len(evictable_non_trimmable_keys) - keep)
        victims = evictable_non_trimmable_keys[:n_evict]
        for oldest in victims:
            self._evict_entry_locked(oldest, reason="hybrid_bound")
        return victims

    def remove(self, tokens: list[int]) -> bool:
        """
        Remove a specific cache entry.

        Args:
            tokens: Token sequence to remove.

        Returns:
            True if entry was found and removed.
        """
        tokens_key = tuple(tokens)
        with self._lock:
            tier = self._disk_tier
            discarded = tier.forget(tokens_key) if tier is not None else []
            present = tokens_key in self._entries
            if present:
                self._evict_entry_locked(
                    tokens_key, "explicit-remove", count_eviction=False
                )
        if tier is not None and discarded:
            tier.delete(discarded)
        return present or bool(discarded)

    def close_disk_tier(self) -> None:
        """Release the disk tier on teardown while preserving committed entries."""
        with self._lock:
            if self._disk_tier is not None:
                self._disk_tier.close()
                self._disk_tier = None

    def clear(self, *, reset_stats: bool = True, clear_disk: bool = True) -> None:
        """Clear resident entries and, by default, invalidate spilled entries.

        R10-D codex round 2 HIGH: ``load_skipped`` is cumulative —
        it backs the ``rapid_mlx_prefix_cache_load_skipped_total``
        Prometheus counter, which by contract must never decrease.
        The metrics route's sticky accumulator catches a process-
        global reset, but if ``clear()`` runs BETWEEN two scrapes
        the value the route sees drops and the accumulator pins
        the reset to its own monotonic floor — losing the skip
        delta. Carry it over here so the in-process counter never
        regresses either.

        R12-T1: the same carry-over applies to ``save_drift_drops``
        — it backs the ``rapid_mlx_prefix_cache_save_drift_drops_total``
        Prometheus counter and must be monotonic.
        """
        with self._lock:
            tier = self._disk_tier
            discarded = tier.forget() if clear_disk and tier is not None else []
            if not clear_disk and tier is not None:
                tier.drop_queued()
            self._entries.clear()
            self._sorted_keys.clear()
            if self._radix_index is not None:
                try:
                    self._radix_index.clear()
                except Exception as exc:  # pragma: no cover — defensive
                    logger.warning(f"[radix] clear failed: {exc}")
            self._current_memory = 0
            self._shared_refs.clear()
            previous = self._stats
            if reset_stats:
                self._stats = CacheStats(
                    max_memory_bytes=self._max_memory,
                    load_skipped=previous.load_skipped,
                    save_drift_drops=previous.save_drift_drops,
                    non_trimmable_skips=previous.non_trimmable_skips,
                )
            else:
                self._stats = CacheStats(
                    hits=previous.hits,
                    misses=previous.misses,
                    evictions=previous.evictions,
                    tokens_saved=previous.tokens_saved,
                    max_memory_bytes=self._max_memory,
                    load_skipped=previous.load_skipped,
                    save_drift_drops=previous.save_drift_drops,
                    non_trimmable_skips=previous.non_trimmable_skips,
                )
        if tier is not None and discarded:
            tier.delete(discarded)
        logger.debug("Cache cleared")

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics.

        When a radix index is attached, its counters are nested under
        ``radix`` so the /metrics route can surface them as
        ``rapid_mlx_prefix_cache_radix_*`` without colliding with the
        legacy cache counters.
        """
        out = self._stats.to_dict()
        tier = self._disk_tier
        if tier is not None:
            out.update(tier.stats())
        # #1103: live count of retained non-trimmable (hybrid recurrent-state)
        # entries — drives the ``rapid_mlx_prefix_cache_non_trimmable_entries``
        # gauge so operators can verify the hybrid-reuse bound holds (0 when
        # ``hybrid_reuse_max_entries`` is 0, i.e. the #1075 drop-at-store
        # policy is active). O(entries) under the lock, same cost class as
        # the sorted-index maintenance store already pays.
        with self._lock:
            out["non_trimmable_entries"] = sum(
                1 for e in self._entries.values() if e.non_trimmable
            )
        if self._radix_index is not None:
            try:
                out["radix"] = self._radix_index.stats()
            except Exception as exc:  # pragma: no cover — defensive
                logger.debug(f"[radix] stats() failed: {exc}")
        return out

    def reset_stats(self) -> None:
        """Reset statistics while preserving cache contents.

        R10-D codex round 2 HIGH: same monotonic-counter rationale as
        ``clear`` — ``load_skipped`` must carry across a stats reset
        so the Prometheus counter never loses a delta.

        R12-T1: ``save_drift_drops`` likewise must carry across so its
        backing Prometheus counter never regresses.

        #1025/#1058: ``non_trimmable_skips`` carries across for the same
        monotonic-counter reason.
        """
        self._stats = CacheStats(
            max_memory_bytes=self._max_memory,
            current_memory_bytes=self._current_memory,
            entry_count=len(self._entries),
            load_skipped=self._stats.load_skipped,
            save_drift_drops=self._stats.save_drift_drops,
            non_trimmable_skips=self._stats.non_trimmable_skips,
        )

    @property
    def memory_usage_mb(self) -> float:
        """Current memory usage in MB."""
        return self._current_memory / _BYTES_PER_MB

    @property
    def memory_limit_mb(self) -> float:
        """Memory limit in MB."""
        return self._max_memory / _BYTES_PER_MB

    def __len__(self) -> int:
        """Return number of cached entries."""
        return len(self._entries)

    def __contains__(self, tokens: list[int]) -> bool:
        """Check if tokens are cached."""
        return tuple(tokens) in self._entries

    # -----------------------------------------------------------------
    # Disk persistence — survives server restarts
    # -----------------------------------------------------------------

    def committed_keys(self, cache_dir: str) -> frozenset[tuple[int, ...]] | None:
        """Keys in the snapshot this process last committed to ``cache_dir``."""
        with self._lock:
            return self._committed_keys_by_dir.get(os.path.realpath(cache_dir))

    def save_to_disk(
        self,
        cache_dir: str,
        should_abort=None,
    ) -> bool:
        """Save disk-eligible cache entries using mlx_lm's safetensors format.

        The snapshot is committed via a directory-rename to make it
        all-or-nothing: writes go to ``<cache_dir>.new/``, then a
        three-step swap (``cache_dir → .old``, ``.new → cache_dir``,
        ``rm .old``) atomically replaces the previous snapshot. A crash
        anywhere during the writes leaves the previous snapshot intact;
        :meth:`load_from_disk` recovers from a crash mid-swap.

        Directory layout (committed)::

            cache_dir/
              index.json          # token keys + metadata per entry
              entry_0.safetensors # KV arrays for entry 0
              entry_0_tokens.bin
              entry_1.safetensors
              entry_1_tokens.bin
              ...

        Args:
            cache_dir: Final committed directory path (``.new`` / ``.old``
                staging dirs are siblings).
            should_abort: Optional ``Callable[[float], bool]`` that returns
                True when the caller wants the save loop to stop early. The
                ``float`` arg is ``predicted_sec`` — the per-entry loop's
                estimate of how long the NEXT entry's write will take, so
                the predicate can answer "would starting that operation
                push us past the deadline?" rather than only firing AFTER
                wall-clock has already crossed it (codex PR #667 round 1
                BLOCKING-2 — a single uninterruptible 300 MB
                ``save_prompt_cache`` call can straddle the deadline and
                still get SIGKILL'd mid-write if the check is at-now only).

                Used by the lifespan shutdown to enforce a SIGTERM-grace
                deadline so a multi-GB save doesn't get SIGKILLed mid-
                flight and leave ``cache_dir.new/`` orphaned (rapid-
                desktop only gives the sidecar ~5s before SIGKILL). When
                the callable trips, the loop stops, the entries that did
                finish are verified, and the staging dir is committed via
                the same atomic rename as a normal save — so a partial
                result is preferable to the previous behavior (truncated
                mid-entry → orphaned ``.new`` → lost cache on next
                launch).

                Backwards-compatible: a zero-arg ``Callable[[], bool]``
                (the round-1 documented shape) is auto-adapted via
                ``_adapt_should_abort`` so external callers / older
                fixtures don't break — see codex round 3 BLOCKING-2.
                A ``None`` value preserves the pre-existing "save
                everything, no deadline" behavior used by tests and the
                offline ``rapid-mlx`` CLI.

        Returns True if at least one entry was committed to disk.
        """
        import shutil
        import time as _time

        # #1100 codex round 4 (#1): record the AUTHORITATIVE save outcome on
        # the instance INSIDE this serialized step-thread op, so the export
        # route can distinguish an empty no-op from a failed save WITHOUT
        # sampling ``len(cache)`` on the asyncio thread before the op (a
        # concurrent store/evict racing that snapshot mis-classified the
        # result). "empty" here = the cache genuinely held 0 entries. Any
        # ``return False`` AFTER this point means we had entries but couldn't
        # commit them → "failed"; we default to that and flip to "committed"
        # only on the successful final return.
        with self._lock:
            entries_to_save = [
                (key, entry)
                for key, entry in self._entries.items()
                if entry.cache_persist
            ]
            lru_rank = {key: rank for rank, key in enumerate(self._entries)}
        if not entries_to_save:
            self._last_save_outcome = "empty"
            logger.info("[cache_persist] nothing to save (0 disk-eligible entries)")
            return False

        self._last_save_outcome = "failed"
        t0 = _time.monotonic()

        try:
            import mlx_lm.models.cache  # noqa: F401
        except ImportError:
            logger.warning("[cache_persist] mlx_lm not available, cannot save")
            return False

        # Strip trailing separators so ``<cache_dir>.new`` is a sibling of
        # cache_dir, not a child. A child path silently breaks the swap.
        cache_dir = cache_dir.rstrip(os.sep)
        new_dir = cache_dir + ".new"
        old_dir = cache_dir + ".old"

        # Pre-clean stale staging dirs from a previous interrupted save.
        #
        # R12-T1 (dogfood-0815 Talia r12): the old pre-clean used
        # ``ignore_errors=True`` blindly — a partial rmtree (file locked
        # by an external process, EACCES under a chmod, ENOTEMPTY race
        # with a concurrent reader) would silently leave stale entry
        # files in ``.new``, and the subsequent ``os.makedirs(...,
        # exist_ok=True)`` would adopt them. Those orphan files then
        # ride the atomic rename into ``cache_dir`` alongside the
        # current save's writes — producing the (uuid_A tokens.bin,
        # uuid_B index.json) mismatch Talia r12 caught. Belt-and-
        # suspenders: keep ``ignore_errors=True`` for the rmtree (so
        # one bad file doesn't kill the whole save) but VERIFY the
        # post-rmtree state with ``os.listdir`` and surface a hard
        # error if anything survived. The post-write self-verify pass
        # below would catch any survivor that did manage to ride along,
        # but failing fast here gives a structured signal directly
        # tied to the mechanism rather than a "drift drop" downstream.
        for stale in (new_dir, old_dir):
            if not os.path.exists(stale):
                continue
            logger.info(f"[cache_persist] removing stale staging dir: {stale}")
            shutil.rmtree(stale, ignore_errors=True)
            # If anything survived, escalate. We don't try harder than
            # rmtree did — a stuck file means an external process has it
            # open / locked, which a retry won't fix and a second rmtree
            # call could merely race with whatever holds it. Better to
            # ABORT the save (cache_dir keeps the previous good snapshot)
            # than commit a snapshot that we know contains foreign files.
            if os.path.exists(stale):
                try:
                    survivors = os.listdir(stale)
                except OSError:
                    survivors = ["<listdir failed>"]
                logger.warning(
                    f"[cache_persist] R12-T1 pre-clean could not fully remove "
                    f"{stale}; {len(survivors)} entries survived "
                    f"(first 5: {survivors[:5]}); aborting save to keep "
                    f"cache_dir consistent — operator should investigate "
                    f"and remove the staging dir manually"
                )
                return False

        # Token IDs and KV tensors can disclose the entire prompt. Protect the
        # staging directory before writing the first byte, regardless of umask.
        os.makedirs(new_dir, mode=0o700, exist_ok=True)
        try:
            os.chmod(new_dir, 0o700)
        except OSError as exc:
            logger.warning("[cache_persist] cannot protect staging directory: %s", exc)
            return False

        # Single source of truth for per-entry on-disk filenames. Used
        # by both the save loop and the post-loop "did the files
        # actually survive?" filter — keep them in lockstep so a future
        # rename only has one place to edit.
        def _entry_paths(idx: int) -> tuple[str, str]:
            return (
                os.path.join(new_dir, f"entry_{idx}.safetensors"),
                os.path.join(new_dir, f"entry_{idx}_tokens.bin"),
            )

        # R10-D: stamp this save with a fresh uuid so the loader can
        # detect orphans from a previous cycle. uuid4 is 128-bit, hex
        # form is 32 ASCII chars — short enough to grep through
        # snapshots, wide enough that two saves never collide. Embedded
        # in BOTH index.json (file level) AND each tokens.bin (per
        # entry) — see _write_tokens_bin_v3.
        import uuid as _uuid

        save_uuid = _uuid.uuid4().hex
        index = {
            "version": _TOKENS_FORMAT_VERSION_IN_INDEX,
            "save_uuid": save_uuid,
            "num_entries": len(self._entries),
            "total_memory_bytes": self._current_memory,
            "entries": [],
        }

        saved = 0
        aborted_early = False
        total_entries = len(self._entries)
        # Track observed disk throughput so we can predict whether the
        # NEXT entry's write will fit within the shutdown budget. The
        # predicate fires forward-looking — if we don't predict, a
        # single in-flight ``save_prompt_cache`` call can run past the
        # deadline and get SIGKILL'd mid-write (leaves ``cache_dir.new/``
        # orphaned; this is the bug the deadline gate exists to prevent).
        #
        # Bootstrap floor for entry 0 (no observed sample yet) is
        # 150 MB/s — calibrated so:
        #   - typical Gemma 4 26B entry (~250 MB) predicts ~1.7 s,
        #     comfortably fitting the 3.1 s safe budget (3.5 s budget −
        #     0.4 s commit headroom);
        #   - genuinely oversized entry (~600 MB+) predicts >4 s and
        #     correctly trips before write starts — would straddle
        #     deadline either way.
        # Round 1 used 50 MB/s and over-predicted typical entries
        # (codex round 2 BLOCKING-1). Round 2 used 0 and let huge
        # entries straddle the deadline (codex round 3 BLOCKING-1).
        # 150 MB/s is the goldilocks middle ground: 3× round 1, gives
        # real-world observed throughput (~875 MB/s during the
        # original incident) ~6× safety margin while still catching
        # genuinely-too-large entries.
        _BOOTSTRAP_BYTES_PER_SEC: float = 150 * _BYTES_PER_MB
        min_free_disk = _resolve_persist_min_free_disk_bytes()
        if should_abort is not None:
            # Budgeted (shutdown) save: calibrate the first prediction
            # against the real disk instead of the fixed floor.
            _BOOTSTRAP_BYTES_PER_SEC = _first_write_bytes_per_sec(
                new_dir, _BOOTSTRAP_BYTES_PER_SEC, min_free_disk
            )
        # Support BOTH zero-arg and one-arg ``should_abort`` predicates
        # at the per-entry layer. The new contract is
        # ``Callable[[float], bool]`` (forward-looking) but external
        # callers may still pass a zero-arg shape from the round 1
        # docstring contract — auto-detect and adapt instead of
        # raising TypeError. Codex PR #667 round 3 BLOCKING-2.
        check_abort = _adapt_should_abort(should_abort)
        saved_lru_rank: dict[int, int] = {}
        if check_abort is not None:
            # For non-trimmable hybrid caches, a longer completion tail cannot
            # be cropped to the next request's message boundary. Prefer the
            # deepest explicit boundary first, then fall back to the deepest
            # frontier for legacy/unmarked entries. Depth is stable when a
            # fetch refreshes LRU order, unlike recency rank.
            all_non_trimmable = all(entry.non_trimmable for _, entry in entries_to_save)
            entries_to_save.sort(
                key=lambda item: (
                    all_non_trimmable and item[1].message_boundary,
                    item[1].message_boundary_sequence
                    if all_non_trimmable and item[1].message_boundary
                    else 0,
                    len(item[0]),
                ),
                reverse=True,
            )
        total_bytes_written = 0
        total_write_seconds = 0.0
        disk_skipped = 0
        disk_skipped_bytes = 0
        # ``index.json`` rows owed for entries already written (the index
        # itself lands after the loop); later admissions must leave room.
        index_owed_bytes = 0
        for i, (tokens_key, entry) in enumerate(entries_to_save):
            if total_write_seconds > 0:
                observed_bps = total_bytes_written / total_write_seconds
            else:
                observed_bps = _BOOTSTRAP_BYTES_PER_SEC
            predicted_sec = entry.memory_bytes / observed_bps
            # Deadline-aware early exit: the lifespan handler installs a
            # ``should_abort`` predicate driven by the SIGTERM-grace budget.
            # Once it trips we stop persisting NEW entries but still run
            # the verify + index + atomic-rename steps below so the
            # partial snapshot we already have on disk gets COMMITTED
            # rather than left in ``cache_dir.new/``. ``saved >= 1`` is
            # the gate that controls whether the rename happens —
            # nothing else changes from the full-flush path.
            if check_abort is not None and check_abort(predicted_sec):
                aborted_early = True
                bps_label = "observed" if total_write_seconds > 0 else "bootstrap floor"
                logger.warning(
                    f"[cache_persist] shutdown budget would not fit "
                    f"entry {i}/{total_entries} "
                    f"(predicted {predicted_sec * 1000:.0f}ms write at "
                    f"{observed_bps / _BYTES_PER_MB:.0f}MB/s "
                    f"[{bps_label}]) — skipping this candidate and "
                    f"considering smaller entries"
                )
                continue
            entry_path, tokens_path = _entry_paths(i)
            entry_t0 = _time.monotonic()
            try:
                persist_cache = _persistable_cache(entry.cache)
                # Record the per-layer cache class names so loaders can
                # gate on cache-type compatibility (#198 BUG B). Read from
                # ``persist_cache`` (post-dequantize), not ``entry.cache``,
                # so the index reflects what's actually on disk — otherwise
                # a saved-while-quantized entry would be rejected on a
                # subsequent unquantized startup despite being loadable.
                cache_types = [
                    type(layer).__name__ for layer in persist_cache if layer is not None
                ]
                # Built before anything is written so admission can charge
                # this entry its own ``index.json`` row; ``checkpoints`` is
                # settled once the sidecar write has run (``false`` is the
                # longer spelling, so the size below is an upper bound).
                index_row: dict[str, Any] = {
                    "index": i,
                    "num_tokens": len(tokens_key),
                    "memory_bytes": entry.memory_bytes,
                    "cache_types": cache_types,
                    "message_boundary": entry.message_boundary,
                    "message_boundary_sequence": (entry.message_boundary_sequence),
                    "checkpoints": False,
                }
                index_row_bytes = _persist_index_row_bytes(index_row)
                # Free-disk admission. Sized from ``persist_cache`` (what
                # lands on disk — dequantized entries are larger than
                # ``entry.memory_bytes``) and re-measured per entry, so the
                # old snapshot still sitting in ``cache_dir`` and anything
                # else filling the volume are both accounted for. A skipped
                # entry does not end the loop: a smaller one may still fit.
                if min_free_disk > 0:
                    persist_bytes = _persist_entry_disk_bytes(
                        persist_cache, len(tokens_key)
                    )
                    free_bytes = _free_disk_bytes(new_dir)
                    if (
                        free_bytes is not None
                        and free_bytes
                        - persist_bytes
                        - index_row_bytes
                        - index_owed_bytes
                        < min_free_disk
                    ):
                        disk_skipped += 1
                        disk_skipped_bytes += persist_bytes
                        logger.debug(
                            f"[cache_persist] skipping entry {i}: "
                            f"{persist_bytes / _BYTES_PER_MB:.1f}MB would leave "
                            f"less than the free-disk reserve "
                            f"({free_bytes / _BYTES_PER_MB:.0f}MB free)"
                        )
                        continue
                if not entry.cache_persist:
                    continue
                index_row["checkpoints"] = _write_persisted_entry(
                    entry_path, tokens_path, persist_cache, tokens_key, save_uuid
                )
                entry_lru_rank = lru_rank[tokens_key]
                # Feed the throughput estimator. We measure including
                # both the safetensors write and the tokens sidecar so
                # the next entry's prediction reflects the full per-
                # entry cost, not just the KV blob.
                elapsed = _time.monotonic() - entry_t0
                if elapsed > 0:
                    total_bytes_written += entry.memory_bytes
                    total_write_seconds += elapsed
                logger.debug(
                    f"[cache_persist] saved entry {i}: "
                    f"{len(tokens_key)} tokens, "
                    f"{entry.memory_bytes / _BYTES_PER_MB:.1f}MB KV, "
                    f"file={entry_path}"
                )
                # Bookkeeping last: nothing after this point can raise, so
                # the cleanup below never removes files of a recorded entry.
                index["entries"].append(index_row)
                saved_lru_rank[i] = entry_lru_rank
                index_owed_bytes += index_row_bytes
                saved += 1
            except Exception as e:
                logger.warning(f"[cache_persist] failed to save entry {i}: {e}")
                # Drop the partial files now rather than at the orphan sweep:
                # after a failed write (typically a full disk) they would
                # otherwise hold space the remaining entries are measured
                # against.
                _remove_entry_files(
                    entry_path, tokens_path, _checkpoints_sidecar_path(entry_path)
                )

        if disk_skipped:
            logger.warning(
                f"[cache_persist] skipped {disk_skipped}/{total_entries} entries "
                f"({disk_skipped_bytes / _BYTES_PER_MB:.0f}MB): writing them "
                f"would leave less than {min_free_disk // _BYTES_PER_MB}MB "
                f"free on the volume holding {cache_dir}. Free up disk space, "
                f"or set {PREFIX_CACHE_MIN_FREE_DISK_BYTES_ENV} (bytes, 0 "
                f"disables the check) to change the reserve."
            )

        if saved == 0:
            shutil.rmtree(new_dir, ignore_errors=True)
            logger.warning("[cache_persist] no entries saved successfully, aborting")
            return False

        # R12-T1 (dogfood-0815 Talia r12 SEVERE): post-write self-verify.
        # The save_uuid + length-prefix invariants this writer claims must
        # hold on the just-written ``.new/`` snapshot BEFORE we publish it
        # via the atomic rename. Talia r12 caught a deterministic 2-cycle-
        # SIGTERM repro where cache_dir ended up with index.json from save B
        # but several entry_K_tokens.bin files carrying save A's uuid and
        # length-prefix — the loader's R10-D integrity guard refused to
        # load the whole 100-entry / 2.6 GB snapshot the next boot. The
        # mechanism (concurrent writers, mmap coherence window, fs-event
        # external clobber, partial pre-clean of a stale ``.new``, …) is
        # noisy in production but the consequence is invariant: a tokens.bin
        # in our staging dir that disagrees with what we just claimed in
        # index.json. Make THIS check the source of truth so the corrupt
        # state cannot survive into ``cache_dir`` regardless of mechanism.
        #
        # Three passes, cheapest first:
        #   1. ``_both_exist`` — the legacy filter for staging-dir clobber
        #      under disk pressure / Spotlight. Preserved verbatim.
        #   2. Header-only verify — read each tokens.bin's fixed prefix
        #      + uuid (≤80 bytes per entry; cheap even at 100 entries)
        #      and confirm (save_uuid, token_count) match what we'd write
        #      into index.json for that entry. Mismatches drop the entry
        #      and bump a per-save metric so the operator sees the rate.
        #   3. Orphan-file sweep — any ``entry_*`` file in ``.new`` that
        #      isn't covered by the (now-filtered) index.json gets removed
        #      so the committed dir contains exactly what the index claims.
        #
        # If pass (2) drops every entry the save aborts — we'd otherwise
        # commit an empty index that would unnecessarily clobber the
        # known-good ``cache_dir``.
        def _both_exist(e: dict) -> bool:
            sf, tk = _entry_paths(e["index"])
            return os.path.exists(sf) and os.path.exists(tk)

        existing = [e for e in index["entries"] if _both_exist(e)]
        if not existing:
            shutil.rmtree(new_dir, ignore_errors=True)
            logger.warning(
                "[cache_persist] staging dir vanished mid-save, no entries survived "
                f"(saved {saved}/{len(self._entries)} but 0 files remain on disk)"
            )
            return False
        if len(existing) < len(index["entries"]):
            logger.warning(
                f"[cache_persist] {len(index['entries']) - len(existing)} of "
                f"{len(index['entries'])} entry files vanished mid-save, "
                f"persisting {len(existing)} that survived"
            )

        # Pass 2 — header-only self-verify. Catches the R12-T1 drift class
        # regardless of mechanism: if the file we ASSUMED we wrote does not
        # carry (save_uuid, token_count) we declared for it, drop the entry
        # rather than commit a snapshot that the loader will refuse en bloc.
        verified: list[dict] = []
        drift_drops = 0
        for e in existing:
            _, tk = _entry_paths(e["index"])
            on_disk_count, on_disk_uuid, reject_reason = _peek_tokens_bin_header(tk)
            if reject_reason:
                drift_drops += 1
                logger.warning(
                    f"[cache_persist] R12-T1 post-write self-verify dropped "
                    f"entry {e['index']}: {reject_reason}"
                )
                continue
            if on_disk_uuid != save_uuid:
                drift_drops += 1
                logger.warning(
                    f"[cache_persist] R12-T1 post-write self-verify dropped "
                    f"entry {e['index']}: tokens.bin save_uuid "
                    f"{on_disk_uuid!r} != current save {save_uuid!r}"
                )
                continue
            if on_disk_count != e["num_tokens"]:
                drift_drops += 1
                logger.warning(
                    f"[cache_persist] R12-T1 post-write self-verify dropped "
                    f"entry {e['index']}: tokens.bin length-prefix "
                    f"{on_disk_count} != index num_tokens {e['num_tokens']}"
                )
                continue
            verified.append(e)
        if drift_drops:
            # Sticky in-process counter so /metrics can surface "% of
            # entries dropped by post-write verify per save" without
            # parsing logs. Mirrors the load_skipped contract for the
            # save side.
            self._stats.save_drift_drops += drift_drops
        if not verified:
            shutil.rmtree(new_dir, ignore_errors=True)
            logger.warning(
                f"[cache_persist] R12-T1 post-write verify rejected ALL "
                f"{len(existing)} entries (save_uuid / length-prefix drift); "
                f"aborting save so cache_dir keeps the previous good snapshot"
            )
            return False
        if len(verified) < len(existing):
            logger.warning(
                f"[cache_persist] R12-T1 post-write verify dropped "
                f"{len(existing) - len(verified)} of {len(existing)} entries "
                f"(save_uuid / length-prefix drift); committing "
                f"{len(verified)} that round-tripped cleanly"
            )

        # Serialization priority is not cache recency. Restore the original
        # LRU order in the committed index so load_from_disk reconstructs the
        # same eviction order even when deadline-aware writes ran longest-first.
        verified.sort(key=lambda entry: saved_lru_rank[entry["index"]])
        index["entries"] = verified
        # Always pin num_entries to the actually-verified count. The initial
        # value was ``total_entries`` (set before the save loop) which is
        # wrong both when we aborted early AND when some entry files
        # vanished mid-save — index.json must agree with the entry list it
        # ships alongside, or load_from_disk's ``num_entries`` read drifts
        # from reality and downstream callers report a phantom count.
        index["num_entries"] = len(index["entries"])

        # Pass 3 — orphan-file sweep. The atomic rename publishes the
        # entire ``.new/`` directory tree, so any file we wrote but the
        # post-verify filter dropped must be physically removed from the
        # staging dir BEFORE the rename. Otherwise a subsequent recovery
        # path could still match it via ``entry_<index>_tokens.bin``
        # naming and re-introduce the very drift the verify pass caught.
        # We also catch orphan files left behind by ANY other source
        # (e.g. a previous interrupted save's ``.new`` that survived the
        # pre-clean's ``ignore_errors=True``) — the committed dir must
        # contain exactly { index.json } ∪ { entry_K.safetensors,
        # entry_K_tokens.bin : K ∈ index["entries"] }.
        keep_paths = {os.path.join(new_dir, "index.json")}
        for e in index["entries"]:
            sf, tk = _entry_paths(e["index"])
            keep_paths.add(sf)
            keep_paths.add(tk)
            if e.get("checkpoints"):
                keep_paths.add(_checkpoints_sidecar_path(sf))
        try:
            for name in os.listdir(new_dir):
                full = os.path.join(new_dir, name)
                if full in keep_paths:
                    continue
                # Only sweep regular files — leave any unexpected dirs
                # alone so we don't recurse into something weird.
                try:
                    if os.path.isfile(full):
                        os.remove(full)
                        logger.info(
                            f"[cache_persist] R12-T1 orphan sweep removed {name}"
                        )
                except OSError as sweep_err:
                    logger.debug(
                        f"[cache_persist] orphan sweep failed on {name}: "
                        f"{sweep_err}; continuing"
                    )
        except OSError as listdir_err:
            # If listdir itself fails the dir is gone — the recheck
            # below catches it and we abort cleanly.
            logger.debug(
                f"[cache_persist] orphan sweep listdir({new_dir}) failed: "
                f"{listdir_err}; deferring to TOCTOU recheck"
            )

        # Defensively recreate new_dir before the index.json write — the
        # filter above proves at least one entry's files exist, so the
        # dir must too, but a stat-cache delay or NFS-style coherence
        # window could still trip the open() below. Cheap insurance.
        os.makedirs(new_dir, mode=0o700, exist_ok=True)
        try:
            os.chmod(new_dir, 0o700)
        except OSError as exc:
            logger.warning("[cache_persist] cannot protect staging directory: %s", exc)
            return False

        # TOCTOU re-check: between the filter above and the index.json
        # write below, the same external process could clobber new_dir
        # again. If that happens, makedirs recreates an EMPTY dir, and
        # we'd commit an index.json pointing to entry files that no
        # longer exist (load_from_disk's _has_valid_index() would then
        # reject the snapshot — recoverable, but a wasted swap). Verify
        # the first entry still exists right before we write; if not,
        # abort cleanly.
        first_sf, first_tk = _entry_paths(index["entries"][0]["index"])
        if not (os.path.exists(first_sf) and os.path.exists(first_tk)):
            shutil.rmtree(new_dir, ignore_errors=True)
            logger.warning(
                "[cache_persist] staging dir vanished after filter — entry "
                "files gone before index.json could be written, aborting"
            )
            return False

        # Write index.json LAST inside the staging dir. Its presence is the
        # signal to load_from_disk that .new contains a complete snapshot.
        # Catch FileNotFoundError as a final guard against the recheck
        # above missing the dir-loss window — the file or dir could still
        # vanish in the microseconds between the recheck and the open().
        index_path = os.path.join(new_dir, "index.json")
        try:
            with open(index_path, "w") as f:
                json.dump(index, f, indent=2)
                # R8-M7 codex r1 BLOCKING #3: fsync the file fd so its
                # contents (not just metadata) hit durable storage before
                # the rename commits. Without this, the rename can
                # publish a name that points at an empty/partial file
                # because the page cache hasn't flushed yet. The dir
                # fsync below covers directory-entry durability; this
                # fsync covers the file body itself.
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:
            # Catch the broader OSError (FileNotFoundError if dir vanished,
            # PermissionError if cache_dir was suddenly chmod'd, ENOSPC if
            # disk filled up mid-shutdown). All of these should log
            # cleanly, not raise a traceback up to the lifespan handler.
            shutil.rmtree(new_dir, ignore_errors=True)
            logger.warning(
                f"[cache_persist] could not write index.json ({e}), aborting"
            )
            return False

        # R8-M7 (dogfood-089 Talia r1/r2): the commit phase is the
        # narrow window where a SIGTERM-driven shutdown can leave
        # ``cache_dir`` absent + ``.new/`` orphaned + load_from_disk
        # then fails to recover because the load was never called
        # (e.g. SIGKILL hit before next boot's lifespan, or the next
        # boot raced its own save-to-disk and pre-cleaned ``.new``).
        # Wrap the two-rename swap in a try/except that, on ANY
        # failure mid-commit, attempts a self-recovery promotion of
        # ``.new`` to ``cache_dir`` so the on-disk state is never
        # left in the "cache_dir missing, .new present, .old present"
        # window for longer than this method's own scope. Without
        # this, a transient OSError between the two renames (e.g.
        # PermissionError from a fs-event-driven antivirus touching
        # cache_dir mid-rename, observed on macOS Spotlight rebuilds)
        # would silently lose the just-saved snapshot the next time
        # save_to_disk runs and pre-cleans ``.new`` + ``.old``.
        #
        # The fsync on the staging dir before the rename forces the
        # index.json + entry files' metadata into the journal so the
        # rename commits the right contents. Without it, a kernel
        # crash between the rename and the periodic fs flush can
        # leave the renamed dir referencing not-yet-written contents
        # (observed on Linux ext4 with ``data=writeback``; macOS APFS
        # is more conservative but the fsync is still a correctness
        # invariant). We fsync the dir, not individual files, because
        # the entry-file write already returns from
        # ``mx.save_safetensors`` only after the kernel queues the
        # write — and the dir fsync covers the index.json + the
        # entries' rename-into-place metadata.
        try:
            _fsync_dir(new_dir)
        except OSError as fsync_err:
            # fsync failures on the staging dir are a soft signal —
            # log + proceed. The rename below may still work; if it
            # doesn't, the recovery branch picks up the pieces.
            logger.debug(
                f"[cache_persist] fsync({new_dir}) failed: {fsync_err}; "
                "continuing with rename"
            )

        # Atomic-ish directory swap. If we crash between the two renames,
        # load_from_disk's recovery path (see below) handles it.
        rename_committed = False
        # The directory is already private while files are being written.
        # Give each published artifact an explicit private mode as well.
        try:
            for name in os.listdir(new_dir):
                fd = os.open(
                    os.path.join(new_dir, name),
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                )
                try:
                    if not stat.S_ISREG(os.fstat(fd).st_mode):
                        raise OSError("snapshot artifact is not a regular file")
                    os.fchmod(fd, 0o600)
                finally:
                    os.close(fd)
        except OSError as exc:
            logger.warning("[cache_persist] cannot protect snapshot files: %s", exc)
            return False
        # Serialize the final privacy check with duplicate stores through the
        # swap (including recovery), without locking any entry writes.
        committed_entries = [entries_to_save[e["index"]] for e in verified]
        self._lock.acquire()
        try:
            # Also check the live entry: a key evicted and re-stored as
            # RAM-only during serialization holds a new entry object.
            # A key that was merely evicted stays committable.
            if any(
                not entry.cache_persist
                or not getattr(self._entries.get(key), "cache_persist", True)
                for key, entry in committed_entries
            ):
                shutil.rmtree(new_dir, ignore_errors=True)
                logger.warning(
                    "[cache_persist] entry became RAM-only before commit; aborting save"
                )
                return False
            if os.path.exists(cache_dir):
                os.rename(cache_dir, old_dir)
            os.rename(new_dir, cache_dir)
            rename_committed = True
        except OSError as rename_err:
            # R8-M7: one of the two renames raised. Attempt
            # in-process recovery so the next load_from_disk
            # — which may not happen for hours if the operator
            # doesn't reboot — doesn't have to. Three cases:
            #   * cache_dir absent, .new present (rename 2 failed
            #     before cache_dir was created): retry rename 2.
            #   * cache_dir absent, .old present, .new present
            #     (rename 1 succeeded, rename 2 failed): same retry,
            #     and clean .old if rename 2 then succeeds.
            #   * cache_dir present, .new present (rename 1 failed):
            #     keep cache_dir, drop .new (already-committed
            #     snapshot is the safer choice; the next save
            #     attempt will rebuild .new from current state).
            logger.warning(
                f"[cache_persist] commit-phase rename raised "
                f"({rename_err}); attempting in-process recovery"
            )
            if not os.path.exists(cache_dir) and os.path.exists(new_dir):
                try:
                    os.rename(new_dir, cache_dir)
                    rename_committed = True
                    logger.warning("[cache_persist] recovered: .new -> cache_dir")
                except OSError as retry_err:
                    logger.error(
                        f"[cache_persist] recovery rename failed "
                        f"({retry_err}); cache_dir absent, .new orphan "
                        f"— next load_from_disk will promote .new"
                    )
            elif os.path.exists(cache_dir) and os.path.exists(new_dir):
                # cache_dir survived rename 1 failure; keep it and
                # drop the staging dir so a future save doesn't
                # pre-clean a still-meaningful .new.
                shutil.rmtree(new_dir, ignore_errors=True)
                logger.warning(
                    "[cache_persist] kept existing cache_dir, dropped "
                    "stale .new from failed rename"
                )
        finally:
            if rename_committed:
                self._committed_keys_by_dir[os.path.realpath(cache_dir)] = frozenset(
                    key for key, _ in committed_entries
                )
            self._lock.release()

        # Drop the now-redundant .old — but ONLY if the new snapshot
        # made it into cache_dir. Codex round-1 BLOCKING: pre-fix this
        # rmtree ran unconditionally, so a commit-phase failure that
        # left ``.new`` orphan + ``.old`` valid would then DESTROY the
        # last known-good snapshot before returning False — silently
        # downgrading "recoverable via load_from_disk" to "no cache
        # at all". Keep ``.old`` when rename did not commit so the
        # standard recovery path (``_has_valid_index(old_dir)``) can
        # restore it on next boot. Errors are non-fatal: next save's
        # pre-clean will catch anything we leave behind.
        if rename_committed and os.path.exists(old_dir):
            shutil.rmtree(old_dir, ignore_errors=True)

        dt = _time.monotonic() - t0
        tail = " (partial — shutdown deadline hit)" if aborted_early else ""
        if disk_skipped:
            tail += " (partial — free-disk reserve)"
        if rename_committed:
            logger.info(
                f"[cache_persist] SAVED {saved}/{total_entries} entries "
                f"to {cache_dir} in {dt:.1f}s "
                f"({self._current_memory / _BYTES_PER_MB:.0f}MB total){tail}"
            )
        else:
            logger.warning(
                f"[cache_persist] partial commit after {dt:.1f}s — "
                f"{saved}/{total_entries} entries written but rename "
                f"did not complete; load_from_disk recovery required"
            )
        committed = saved > 0 and rename_committed
        # #1100 codex round 4 (#1): flip the outcome to "committed" only when
        # at least one entry landed AND the atomic rename published it. A
        # zero-commit / un-renamed result stays "failed" (set above).
        self._last_save_outcome = "committed" if committed else "failed"
        return committed

    def load_from_disk(
        self, cache_dir: str, replace: bool = False, protected_import: bool = True
    ) -> int:
        """Load cache entries from disk.

        ``protected_import`` (#1111 regression follow-up, codex r3): marks the
        loaded entries PROTECTED (exempt from the opportunistic hybrid retention
        bound — SGLang ``lock_ref`` / vLLM ``ref_cnt`` idiom). It DISTINGUISHES
        the two callers of this path, which must NOT be treated identically:

        * ``True`` (default) — the EXPLICIT ``POST /v1/cache/import`` (#476): an
          operator deliberately loading specific entries. They are pinned for
          their lifetime, never opportunistically evicted.
        * ``False`` — the process-restart STARTUP auto-load (radix persistence,
          ``runtime/cache.py`` lifespan). Protection is a RUNTIME property of an
          explicit operator action, not a persisted-and-immortalized attribute.
          ``save_to_disk`` writes ALL live entries — including opportunistic
          (unprotected) non-trimmable ones — so if startup reloaded them as
          protected, the protected set would grow ~N per restart and defeat the
          ``hybrid_reuse_max_entries`` cap (shutdown persists N opportunistic ->
          boot reloads them protected -> new opportunistic added within the
          bound -> persisted -> protected next boot -> unbounded). With
          ``False``, reloaded non-trimmable entries are UNPROTECTED and obey the
          bound at commit (N=0 default -> not retained, matching #1111's opt-in
          design; N>0 -> bounded at N). Trimmable entries are untouched by the
          enforcer either way. Mirrors SGLang/vLLM, where lock_ref / ref_cnt are
          runtime refcounts, never immortal across a restart.

        ``replace=True`` implements the export/import "replace" merge
        strategy (#476) as an ATOMIC stage-then-swap on this thread: EVERY
        declared entry is read + validated into a temporary staging set
        FIRST, and only if the whole blob stages cleanly is the in-memory
        cache emptied via :meth:`clear` and the staged entries swapped in.
        If ANY entry read fails with a corruption signal (missing file,
        truncated tokens.bin, short safetensors body, uuid/length-prefix
        mismatch, offset≠len) the load aborts WITHOUT clearing and returns
        0 — so a missing/corrupt/version-mismatched source (whether the
        index or a single entry blob) leaves the existing cache fully
        intact (codex #1100 BLOCKING-1; the round-1 fix cleared before
        reading entries, so a valid index + corrupt entry blob destroyed
        the cache and loaded nothing). Both the clear and the swap run on
        this single method / thread, so no other caller can ``store`` into
        the cache in the gap (the route layer used to ``clear()`` on the
        asyncio thread and ``load`` on the mlx-step thread, leaving a
        window where a concurrent request repopulated the "replaced"
        cache — codex #1100 BLOCKING-4). Benign skips (cache-type
        incompatible under the current quant config, or an entry that
        overflows the memory cap) are NOT corruption — they don't abort a
        replace, they simply don't join the staged set. ``replace=False``
        (default) preserves the pre-existing merge-into-current behavior
        used by radix persistence and the offline CLI.

        Recovers from a save interrupted between the two directory
        renames in :meth:`save_to_disk`:

        * if ``cache_dir`` is missing but ``cache_dir.new/index.json``
          exists, the snapshot was fully written but never swapped in
          → promote ``.new`` to ``cache_dir``;
        * else if ``cache_dir.old`` is present and ``cache_dir`` is
          missing, restore ``.old``.

        Each entry is validated before insertion: the on-disk
        ``tokens.bin`` size must match ``num_tokens * 4``, the
        ``.safetensors`` file size must cover the data range declared
        in its header (``mx.load`` mmaps lazily and returns zeros past
        EOF, so a body-truncated KV would otherwise slip through), and
        ``cache.offset`` must equal ``len(tokens)``. Any entry that
        fails validation is dropped with a warning.

        Returns the number of entries successfully loaded.
        """
        import shutil
        import time as _time

        # #1100 codex round 4 (#3): default the authoritative loaded-byte
        # total to 0 up front so EVERY early return (missing index, JSON
        # parse failure, aborted replace) leaves it correct — the import
        # route reads this, never a before/after ``_current_memory`` diff.
        self._last_load_bytes = 0

        # Strip trailing separators (see save_to_disk for rationale).
        cache_dir = cache_dir.rstrip(os.sep)
        new_dir = cache_dir + ".new"
        old_dir = cache_dir + ".old"

        def _has_valid_index(d: str) -> bool:
            """Cheap sanity check: index.json exists, is valid JSON, has the
            expected version, AND at least one referenced entry file exists
            on disk. The last check defends against the pathological case
            where index.json survives but its entry files don't (manual
            deletion, fs corruption, partial restore from backup) — without
            it, recovery would promote a "valid index, no data" snapshot
            and discard the previous good `.old` snapshot for nothing."""
            p = os.path.join(d, "index.json")
            if not os.path.exists(p):
                return False
            try:
                with open(p) as f:
                    obj = json.load(f)
            except (OSError, ValueError):
                return False
            if not (isinstance(obj, dict) and obj.get("version", 0) >= 2):
                return False
            entries = obj.get("entries") or []
            if not entries:
                # An index claiming zero entries is degenerate; nothing to
                # promote. Treat as missing so recovery can fall through
                # to a real snapshot in the other staging dir.
                return False
            first_idx = entries[0].get("index")
            if first_idx is None:
                return False
            sf = os.path.join(d, f"entry_{first_idx}.safetensors")
            tk = os.path.join(d, f"entry_{first_idx}_tokens.bin")
            return os.path.exists(sf) and os.path.exists(tk)

        # Crash-recovery for an interrupted save_to_disk.
        if not os.path.exists(cache_dir):
            if _has_valid_index(new_dir):
                logger.info(
                    f"[cache_persist] recovering interrupted save: "
                    f"promoting {new_dir} → {cache_dir}"
                )
                os.rename(new_dir, cache_dir)
                if os.path.exists(old_dir):
                    shutil.rmtree(old_dir, ignore_errors=True)
            elif _has_valid_index(old_dir):
                logger.info(
                    f"[cache_persist] recovering interrupted save: "
                    f"restoring {old_dir} → {cache_dir}"
                )
                os.rename(old_dir, cache_dir)
                if os.path.exists(new_dir):
                    shutil.rmtree(new_dir, ignore_errors=True)
        else:
            # cache_dir exists — clean up any orphan staging dirs that a
            # previous interrupted save may have left behind.
            for stale in (new_dir, old_dir):
                if os.path.exists(stale):
                    logger.info(f"[cache_persist] cleaning orphan staging dir: {stale}")
                    shutil.rmtree(stale, ignore_errors=True)

        index_path = os.path.join(cache_dir, "index.json")
        if not os.path.exists(index_path):
            logger.info(f"[cache_persist] no index at {index_path}, nothing to load")
            return 0

        t0 = _time.monotonic()

        try:
            import mlx_lm.models.cache  # noqa: F401
        except ImportError:
            logger.warning("[cache_persist] mlx_lm not available, cannot load")
            return 0

        with open(index_path) as f:
            index = json.load(f)

        # Accept v2 (legacy: int-array tokens.bin, no save_uuid) and v3
        # (R10-D: magic-prefixed tokens.bin with save_uuid). A future
        # writer that bumps past v3 will be refused cleanly here — the
        # operator sees one structured WARN instead of silent garbage,
        # closing the "schema evolution without version stamp" gap the
        # spec called out. Anything below v2 is the pre-#198 layout
        # whose entry files lacked cache_types metadata; skip.
        version = index.get("version", 1)
        if version < 2:
            logger.warning(
                f"[cache_persist] unsupported version {version} "
                f"(known: 2 legacy, {_TOKENS_FORMAT_VERSION_IN_INDEX} current); "
                f"skipping load"
            )
            return 0
        if version > _TOKENS_FORMAT_VERSION_IN_INDEX:
            # Newer file from a future deploy. Refuse cleanly so we
            # never reach into a format we don't know — silent
            # mis-decode would re-open the R10-D drift class.
            logger.warning(
                f"[cache_persist] index.json version {version} is newer than "
                f"this build supports (max {_TOKENS_FORMAT_VERSION_IN_INDEX}); "
                f"skipping load to avoid silent corruption"
            )
            return 0
        # File-level uuid (v3+ only). Used by ``_read_tokens_bin`` to
        # detect a tokens.bin that was clobbered by a previous-cycle
        # orphan — the index's claim and the entry file's claim must
        # agree on whose save they came from.
        #
        # R10-D codex round 2 HIGH: a malformed v3 index with a missing
        # / non-string save_uuid would otherwise pass ``None`` here and
        # silently re-enable the v2 legacy fallback in ``_read_tokens_bin``
        # — defeating the whole point of the format pin. Refuse the
        # load if the writer didn't stamp a valid uuid string on a v3+
        # index. (v2 indices have no save_uuid by design — that's the
        # only legitimate ``None``.)
        if version >= 3:
            raw_uuid = index.get("save_uuid")
            if not isinstance(raw_uuid, str) or not raw_uuid:
                logger.warning(
                    f"[cache_persist] index.json version {version} is missing "
                    f"a valid save_uuid (got {type(raw_uuid).__name__}); "
                    f"refusing load to avoid orphan-pair mis-decode"
                )
                return 0
            expected_save_uuid = raw_uuid
        else:
            expected_save_uuid = None

        # #1100 codex round 8 (#1): validate the FULL entries schema BEFORE the
        # staging loop dereferences ``entry_meta["index"]`` / ``["num_tokens"]``.
        # The loop below indexes those keys raw; a malformed / torn / hand-
        # crafted index (non-dict entry, missing or wrong-typed required field)
        # would otherwise raise ``TypeError``/``KeyError`` mid-load instead of
        # safely rejecting the snapshot — and in replace mode that raise could
        # land AFTER the live cache was cleared. Reuse the SAME fail-closed
        # validator the export/manifest side uses (``protocol.validate_committed_
        # index_data``) so import and export agree on what "loadable" means.
        # Refuse the whole load on any violation, leaving the live cache intact
        # (we have not cleared anything yet).
        from .cache.protocol import validate_committed_index_data

        _idx_ok, _idx_reason, _idx_count, _idx_total = validate_committed_index_data(
            index
        )
        if not _idx_ok:
            logger.warning(
                "[cache_persist] refusing load — malformed index at %s: %s; "
                "existing cache left intact",
                index_path,
                _idx_reason,
            )
            return 0

        # BLOCKING-1 (#1100 codex round 2): STAGE-then-SWAP for the
        # "replace" merge strategy. The round-1 fix cleared the live cache
        # here — AFTER index.json validated but BEFORE any entry blob was
        # read. A valid index.json paired with a missing/corrupt
        # entry_*.safetensors therefore destroyed the existing cache and
        # loaded nothing, breaking the documented "corrupt source leaves
        # existing cache intact" guarantee (ImportRequest.merge_strategy).
        #
        # Fix: read + validate EVERY declared entry into a temporary
        # ``staged`` structure first. Only if the whole blob stages
        # cleanly do we clear the live cache and swap the staged entries
        # in. If any entry read fails with a CORRUPTION signal during
        # staging in replace mode, abort WITHOUT clearing — the existing
        # cache is preserved and the caller sees the failure surfaced.
        #
        # Benign skips (cache-type incompatible under the current quant
        # config, or an entry that would overflow the memory cap) are NOT
        # corruption — they don't abort a replace; they just don't make it
        # into the staged set, exactly as the merge path drops them today.
        #
        # In replace mode dedup + memory-fit are evaluated against the
        # STAGED set (which starts empty). In merge mode they're evaluated
        # against the LIVE cache, preserving the pre-#1100 behavior byte
        # for byte.
        #
        # #1100 codex round 5 (#6) → round 6 (#3): stage-then-swap in replace
        # mode holds BOTH the existing cache AND the fully-staged snapshot in
        # memory until the swap, a transient ~2× peak for a multi-GB import.
        # This is the DELIBERATE cost of the corruption-safety guarantee the
        # round-2 BLOCKING-1 fix requires ("a corrupt/missing source leaves the
        # existing cache intact"): we cannot clear the live cache until we've
        # proven the ENTIRE new blob reads cleanly, and proving that means
        # materializing it. The per-entry LOGICAL-cap check (``staged_memory +
        # memory > self._max_memory``) bounds the STAGED half at the configured
        # cap; round 6 adds a PHYSICAL-headroom admission check
        # (``_REPLACE_STAGING_PHYS_HEADROOM_FRACTION`` of available RAM, checked
        # against ``existing + staged + entry`` below) so the ~2× peak can't
        # OOM a host whose cache cap exceeds — or is already near — its free
        # RAM: exceeding it aborts the replace with the existing cache intact. A
        # streaming design that validated without retaining both bodies would
        # forfeit the atomic all-or-nothing contract — not worth it for an
        # offline import that runs far below steady-state decode.
        loaded = 0
        corrupt_skipped = 0
        duplicate_skipped = 0
        incompatible_skipped = 0

        # Staged entries for the replace swap (also used as the running
        # working set in merge mode so dedup/memory checks see entries
        # loaded earlier in THIS call, matching the old in-place loop).
        staged: dict[tuple, _CacheEntry] = {}
        # Memory accounted so far. In merge mode we start from the live
        # ledger (new entries add on top of what's already resident); in
        # replace mode from 0 (the staged blob stands alone).
        staged_memory = 0 if replace else self._current_memory
        replace_aborted = False

        # #1100 codex round 6 (#3) → round 7 (#4): replace mode holds the
        # EXISTING cache in memory alongside the growing staged set until the
        # swap, so the NEW allocation the import adds is the STAGED blob. We
        # admit each staged entry only while that INCREMENTAL staged allocation
        # (``staged_so_far + this_entry``) fits within a safe fraction of
        # currently-available physical RAM. Round-7 fix: do NOT add the existing
        # cache to the left side — ``psutil.virtual_memory().available`` ALREADY
        # excludes the resident existing cache (it's live process memory), so
        # adding ``replace_existing_bytes`` double-counted it and wrongly
        # rejected safe replacements on memory-constrained hosts. The budget is
        # the headroom for NEW allocations; the staged blob is exactly that new
        # allocation. 0 available (psutil missing) disables the check and falls
        # back to the logical ``_max_memory`` cap alone.
        phys_admission_budget = 0
        if replace:
            avail = _get_available_memory()
            if avail > 0:
                phys_admission_budget = int(
                    avail * _REPLACE_STAGING_PHYS_HEADROOM_FRACTION
                )
        for entry_meta in index.get("entries", []):
            i = entry_meta["index"]
            expected_num_tokens = entry_meta["num_tokens"]
            entry_path = os.path.join(cache_dir, f"entry_{i}.safetensors")
            tokens_path = os.path.join(cache_dir, f"entry_{i}_tokens.bin")

            if not os.path.exists(entry_path) or not os.path.exists(tokens_path):
                logger.warning(f"[cache_persist] missing files for entry {i}, skipping")
                corrupt_skipped += 1
                if replace:
                    replace_aborted = True
                    break
                continue

            # Cache-type compatibility check (#198 BUG B). Reject entries
            # whose persisted cache class doesn't match what the current
            # config can dequantize at fetch time — otherwise tuple-form
            # keys reach the scheduler. Done early to skip the safetensors
            # body validation work for entries we'd discard anyway.
            cache_types = entry_meta.get("cache_types") or []
            if not cache_types:
                # Backward compat with index.json from before cache_types
                # existed: peek at safetensors __metadata__.
                cache_types = _safetensors_cache_classes(entry_path)
            ok, reason = _cache_classes_compatible(cache_types, self._config)
            if not ok:
                logger.info(
                    f"[cache_persist] entry {i} skipped — {reason}; "
                    f"persisted types={cache_types}"
                )
                incompatible_skipped += 1
                continue

            # R10-D: size cross-check is now version-aware. Legacy v2
            # tokens.bin is exactly ``num_tokens * 4`` bytes; v3 has a
            # variable-length header (magic + lengths + save_uuid) on
            # top. The downstream ``_read_tokens_bin`` enforces the
            # actual byte invariants of the right format and returns a
            # structured reject reason — but a fast pre-check on the
            # absolute floor (tokens.bin must hold at least the legacy
            # payload length OR the v3 fixed-prefix length) catches
            # severely truncated files before the open() syscall.
            actual_bytes = os.path.getsize(tokens_path)
            legacy_expected_bytes = expected_num_tokens * _TOKEN_BYTES
            v3_min_bytes = _TOKENS_HEADER_FIXED_LEN  # uuid + payload come after
            if actual_bytes < min(legacy_expected_bytes, v3_min_bytes):
                logger.warning(
                    f"[cache_persist] entry {i} tokens.bin too short "
                    f"({actual_bytes} bytes) for "
                    f"{expected_num_tokens} tokens — corruption, skipping"
                )
                corrupt_skipped += 1
                if replace:
                    replace_aborted = True
                    break
                continue

            # mx.load mmaps safetensors lazily and will silently return
            # zeros for positions past EOF. Verify the body is fully on
            # disk via the safetensors header before trusting the entry
            # (BUG D — body-truncated file slips through load otherwise).
            if not _safetensors_is_complete(entry_path):
                logger.warning(
                    f"[cache_persist] entry {i} safetensors body is short of "
                    f"its header's declared data range — corruption, skipping"
                )
                corrupt_skipped += 1
                if replace:
                    replace_aborted = True
                    break
                continue

            try:
                # R10-D: read tokens via the format-aware helper. Detects
                # the v3 magic and enforces (magic + length prefix +
                # save_uuid) round-trip invariants; falls back to the
                # pre-R10 array.array("i") path when magic is absent so
                # a legacy v2 file is still readable in-place. Any
                # mismatch returns (None, reason) — we bump the
                # corruption metric and surface a structured WARN.
                tokens, reject_reason = _read_tokens_bin(
                    tokens_path, expected_num_tokens, expected_save_uuid
                )
                if tokens is None:
                    logger.warning(
                        f"[cache_persist] entry {i} tokens.bin rejected: "
                        f"{reject_reason} — corruption, skipping"
                    )
                    corrupt_skipped += 1
                    if replace:
                        replace_aborted = True
                        break
                    continue

                # Skip duplicates (e.g. an entry that warmup already
                # populated, or a duplicate key WITHIN this blob). Checked
                # against BOTH the live cache (merge only) and the staged
                # set built so far in this call. Done BEFORE
                # load_prompt_cache so a duplicate entry doesn't pay the
                # safetensors mmap cost only to be discarded. Benign — not
                # a corruption signal, so it never aborts a replace.
                tokens_key = tuple(tokens)
                already_present = tokens_key in staged or (
                    not replace and tokens_key in self._entries
                )
                if already_present:
                    logger.debug(
                        f"[cache_persist] entry {i} already present "
                        f"(len={len(tokens)}), skipping disk copy"
                    )
                    duplicate_skipped += 1
                    continue

                cache = _load_persisted_entry(
                    entry_path, len(tokens), entry_meta.get("checkpoints")
                )

                # Estimate memory (includes re-attached checkpoints)
                memory = estimate_kv_cache_memory(cache)

                # Check if it fits against the running (live+staged in
                # merge, staged-only in replace) accounting.
                if staged_memory + memory > self._max_memory:
                    logger.info(
                        f"[cache_persist] entry {i} would exceed memory limit "
                        f"({(staged_memory + memory) / _BYTES_PER_MB:.0f}MB > "
                        f"{self._max_memory / _BYTES_PER_MB:.0f}MB), stopping load"
                    )
                    break

                # #1100 codex round 6 (#3) → round 7 (#4): replace-mode
                # PHYSICAL-headroom admission. The existing cache stays resident
                # until the swap, so the NEW allocation this import adds is the
                # STAGED blob (``staged_so_far + this_entry``). Available RAM
                # already excludes the resident existing cache, so we compare
                # ONLY that incremental staged allocation against the headroom
                # budget — NOT ``existing + staged`` (which double-counted the
                # already-resident existing cache and wrongly rejected safe
                # replacements). If the incremental allocation would blow past
                # the budget, ABORT the whole replace (existing cache preserved,
                # nothing loaded) rather than push the host into swap / OOM-kill.
                # A hard safety abort, not the soft logical-cap ``break`` above —
                # a partial replace would silently drop entries. Skipped when
                # psutil is unavailable (budget 0).
                if phys_admission_budget > 0:
                    incremental_staged = staged_memory + memory
                    if incremental_staged > phys_admission_budget:
                        logger.warning(
                            "[cache_persist] replace ABORTED: staging entry %d "
                            "needs %.0fMB new staged allocation (staged %.0fMB + "
                            "entry %.0fMB) — exceeds physical headroom budget "
                            "%.0fMB (%.0f%% of available RAM, existing cache "
                            "already resident); existing cache left intact, "
                            "nothing loaded",
                            i,
                            incremental_staged / _BYTES_PER_MB,
                            staged_memory / _BYTES_PER_MB,
                            memory / _BYTES_PER_MB,
                            phys_admission_budget / _BYTES_PER_MB,
                            _REPLACE_STAGING_PHYS_HEADROOM_FRACTION * 100,
                        )
                        replace_aborted = True
                        break

                entry = _CacheEntry(
                    tokens=tokens_key,
                    cache=cache,
                    memory_bytes=memory,
                    from_disk=True,
                    # #1103: legacy on-disk snapshots (pre-#1075 saves) can
                    # carry hybrid recurrent-state entries; flag them so the
                    # non_trimmable_entries gauge sees them the same as freshly
                    # stored ones.
                    non_trimmable=_cache_has_non_trimmable(cache),
                    # #1111 regression fix + codex r3: protection is set by the
                    # CALLER, because the two callers of this load path are NOT
                    # equivalent and must be treated DIFFERENTLY:
                    #  * EXPLICIT ``POST /v1/cache/import`` (#476) ->
                    #    ``protected_import=True``: an operator deliberately
                    #    loading entries; pinned for their lifetime (SGLang
                    #    ``lock_ref`` / vLLM ``ref_cnt`` protected-set idiom).
                    #  * process-restart STARTUP auto-load ->
                    #    ``protected_import=False``: reloaded entries stay
                    #    UNPROTECTED and obey the retention bound. Marking them
                    #    protected would make the protected set grow ~N per
                    #    restart and defeat ``hybrid_reuse_max_entries`` (save
                    #    persists opportunistic entries; see load_from_disk
                    #    docstring for the full restart cycle).
                    protected=protected_import,
                    # Backward compatible with snapshots written before this
                    # marker existed.
                    message_boundary=bool(entry_meta.get("message_boundary", False)),
                    message_boundary_sequence=(
                        int(entry_meta.get("message_boundary_sequence", 0))
                        if entry_meta.get("message_boundary", False)
                        else 0
                    ),
                )
                staged[tokens_key] = entry
                staged_memory += memory
                loaded += 1

                logger.debug(
                    f"[cache_persist] staged entry {i}: "
                    f"{len(tokens)} tokens, "
                    f"{memory / _BYTES_PER_MB:.1f}MB KV"
                )

            except Exception as e:
                logger.warning(f"[cache_persist] failed to load entry {i}: {e}")
                corrupt_skipped += 1
                if replace:
                    replace_aborted = True
                    break

        # BLOCKING-1 (#1100): a replace that hit ANY corruption during
        # staging aborts WITHOUT touching the live cache — the existing
        # cache is preserved intact. We never clear before this point, so
        # there is nothing to roll back.
        if replace and replace_aborted:
            with self._lock:
                self._stats.load_skipped += corrupt_skipped
            # #1100 codex round 4 (#3): nothing was installed — report 0
            # loaded bytes authoritatively so the import route never
            # attributes the PRESERVED existing cache to this load.
            self._last_load_bytes = 0
            logger.warning(
                "[cache_persist] replace ABORTED: source blob at %s has a "
                "corrupt/missing entry (%d corrupt so far) — existing cache "
                "left intact, nothing loaded",
                cache_dir,
                corrupt_skipped,
            )
            return 0

        # Commit the staged entries as a SINGLE atomic bulk swap under
        # ``self._lock`` (#1100 codex round 4 #2). In replace mode we clear
        # the live cache and install the staged set WITHOUT releasing the
        # lock in between — a concurrent reader (e.g. /v1/cache/info,
        # /metrics on the asyncio thread) can never observe an empty or
        # half-rebuilt cache. The old path called ``self.clear()`` (which
        # takes+releases the lock) and then inserted entries lock-free,
        # exposing exactly that window. In merge mode there's nothing to
        # clear; the staged set already excludes live duplicates.
        #
        # ``clear()``'s monotonic-counter carry-over (load_skipped /
        # save_drift_drops / non_trimmable_skips) is inlined here so the
        # whole clear+install stays in one critical section.
        loaded_bytes = 0
        # #1100 codex round 6 (#4): count entries dropped at commit because
        # their radix insert failed, so the RETURNED loaded count (the staging
        # tally ``loaded``) reflects only entries actually installed+reachable.
        radix_rolled_back = 0
        with self._lock:
            # #1100 codex round 8 (#2): replace mode clears the live cache
            # BEFORE installing the staged set. Round 6 (#4) rolled back only
            # the ONE entry whose radix insert failed — but by then the previous
            # cache was already gone, so a mid-commit radix failure left a
            # PARTIAL cache and permanently destroyed the prior one while still
            # returning a "successful" load. Snapshot the prior cache structures
            # here so a commit failure can RESTORE the whole prior state (true
            # all-or-nothing replace). Shallow copies of the containers are
            # enough — the ``_CacheEntry`` values are immutable snapshots and the
            # staged install below only rebinds keys, never mutates old entries.
            replace_snapshot = None
            if replace:
                replace_snapshot = (
                    dict(self._entries),
                    list(self._sorted_keys),
                    self._current_memory,
                    self._stats,
                    {key: list(ref) for key, ref in self._shared_refs.items()},
                )
                self._entries.clear()
                self._sorted_keys.clear()
                if self._radix_index is not None:
                    try:
                        self._radix_index.clear()
                    except Exception as exc:  # pragma: no cover — defensive
                        logger.warning(f"[radix] clear failed: {exc}")
                self._current_memory = 0
                self._shared_refs.clear()
                self._stats = CacheStats(
                    max_memory_bytes=self._max_memory,
                    load_skipped=self._stats.load_skipped,
                    save_drift_drops=self._stats.save_drift_drops,
                    non_trimmable_skips=self._stats.non_trimmable_skips,
                )
                logger.info(
                    "[cache_persist] replace: cleared in-memory cache after "
                    "full staging (%d entries staged, index validated)",
                    len(staged),
                )
            for tokens_key, entry in staged.items():
                # #1100 codex round 6 (#1): commit each staged entry fully
                # inside ``self._lock``, and treat a key that is ALREADY live
                # as a replacement rather than a blind overwrite. All cache
                # WRITERS (store / evict via ``step()``, and this load) run on
                # the single mlx-step worker thread, so a live duplicate can
                # arise here only in ``merge`` mode when the pre-lock dedup and
                # this commit see different ledgers — but we still account for
                # it correctly instead of leaking the replaced entry's bytes:
                # subtract the old entry's memory and drop its (now-stale) radix
                # membership before installing the new one, so ``_current_
                # memory`` and ``_sorted_keys`` never double-count or duplicate.
                existing = self._entries.get(tokens_key)
                if existing is not None:
                    self._ledger_remove(existing)
                    idx = bisect.bisect_left(self._sorted_keys, tokens_key)
                    if (
                        idx < len(self._sorted_keys)
                        and self._sorted_keys[idx] == tokens_key
                    ):
                        self._sorted_keys.pop(idx)
                    if self._radix_index is not None:
                        try:
                            self._radix_index.remove(tokens_key)
                        except Exception:  # pragma: no cover — defensive
                            pass

                self._entries[tokens_key] = entry
                self._note_stored_locked(tokens_key)
                self._ledger_add(entry)
                bisect.insort(self._sorted_keys, tokens_key)
                # #1100 codex round 4 (#3): keep the radix lookup index in sync
                # with ``_entries``. The replace path clears the radix above and
                # the merge path never touched it — either way the staged keys
                # must be inserted or a radix-backed fetch would MISS every
                # imported entry (the bisect path would still find them, but the
                # radix is the primary lookup when wired). Mirrors ``store()``'s
                # in-lock radix insert; skips silently in ``hash`` mode.
                #
                # #1100 codex round 6 (#4): if the radix insert FAILS, roll the
                # entry back out of ``_entries`` / ``_sorted_keys`` / accounting
                # so it is NEVER reported as loaded-but-unreachable. A radix-
                # backed fetch is the primary lookup path when wired, so an
                # entry present in ``_entries`` but absent from the radix would
                # be silently unreachable while inflating the loaded-byte total.
                # Rolling it back keeps ``_entries`` and the radix in lockstep
                # and makes ``loaded_bytes`` count only reachable entries.
                if self._radix_index is not None:
                    try:
                        self._radix_index.insert(tokens_key)
                    except Exception as exc:  # pragma: no cover — defensive
                        # #1100 codex round 8 (#2): in REPLACE mode a radix
                        # failure here is fatal to the atomicity contract — the
                        # prior cache was already cleared, so we cannot leave a
                        # partial cache and claim success. RESTORE the whole
                        # prior state from the snapshot and abort the load (0
                        # loaded, existing cache intact), matching the staging-
                        # phase corruption-abort guarantee. In MERGE mode there
                        # was no clear, so the round-6 single-entry rollback is
                        # correct: drop just this unreachable entry, keep the
                        # rest of the live cache.
                        if replace and replace_snapshot is not None:
                            (
                                _snap_entries,
                                _snap_sorted,
                                _snap_mem,
                                _snap_stats,
                                _snap_shared_refs,
                            ) = replace_snapshot
                            self._entries.clear()
                            self._entries.update(_snap_entries)
                            self._sorted_keys[:] = _snap_sorted
                            self._current_memory = _snap_mem
                            self._shared_refs = _snap_shared_refs
                            self._stats = _snap_stats
                            if self._radix_index is not None:
                                try:
                                    self._radix_index.clear()
                                    for _k in self._entries:
                                        self._radix_index.insert(_k)
                                except Exception as rexc:  # pragma: no cover
                                    logger.error(
                                        "[radix] restore after replace abort "
                                        "failed: %s",
                                        rexc,
                                    )
                            self._last_load_bytes = 0
                            logger.error(
                                "[cache_persist] replace ABORTED: radix insert "
                                "failed mid-commit (%s) — prior cache restored "
                                "(%d entries), nothing loaded",
                                exc,
                                len(self._entries),
                            )
                            return 0
                        if self._entries.pop(tokens_key, None) is not None:
                            self._ledger_remove(entry)
                        idx = bisect.bisect_left(self._sorted_keys, tokens_key)
                        if (
                            idx < len(self._sorted_keys)
                            and self._sorted_keys[idx] == tokens_key
                        ):
                            self._sorted_keys.pop(idx)
                        radix_rolled_back += 1
                        logger.warning(
                            "[radix] insert failed for %d tokens during load — "
                            "entry rolled back (not counted as loaded): %s",
                            len(tokens_key),
                            exc,
                        )
                        continue

                loaded_bytes += entry.memory_bytes

            # #1111 regression fix (PROTECTED-entry semantics, ported from
            # SGLang RadixCache ``lock_ref`` / vLLM ``KVCacheBlock.ref_cnt`` —
            # see ``_CacheEntry.protected`` and ``_enforce_hybrid_bound_locked``).
            #
            # An explicit disk load / import is an operator DELIBERATELY
            # installing specific entries (#476 export -> import) — the same
            # class as SGLang's persisted, ``host_ref_counter``-protected nodes.
            # Every staged entry was constructed with ``protected=True`` above,
            # so the retention enforcer's candidate set (evictable = unprotected
            # non-trimmable) EXCLUDES them: they survive at any N, exactly like
            # SGLang's ``evict()`` skipping ``lock_ref > 0`` nodes. This fixes
            # the #1111 regression at its ROOT rather than at the load MOMENT:
            # before, a later live ``store`` that fired the enforcer LRU-evicted
            # the imported entry (survived zero requests); now the entry stays
            # protected for its whole lifetime.
            #
            # We STILL call the enforcer here (unconditionally — protected
            # entries are simply not candidates): a merge load can carry legacy
            # UNPROTECTED opportunistic non-trimmable entries (pre-existing in
            # the live cache), and those must still obey the bound so a merge
            # can't re-open the #1075 leak. The store path's ``N=0`` gate
            # ensures fresh live stores never insert an unprotected non-trimmable
            # entry, so in practice the only evictable candidates a load sees are
            # historical — but running the enforcer keeps the invariant robust.
            #
            # Reconcile the reported tallies against ONLY the evicted keys that
            # belonged to THIS import (``staged``): in merge mode the bound can
            # evict PRE-EXISTING evictable entries too, and those were never
            # counted in ``loaded`` / ``loaded_bytes``, so subtracting them would
            # under-count (potentially to 0) a load that actually installed new
            # entries. Because staged entries are protected, they are never
            # victims here, so this subtraction is effectively a no-op for the
            # import itself — kept for defence against a future unprotected
            # staged path.
            for victim in self._enforce_hybrid_bound_locked():
                staged_entry = staged.get(victim)
                if staged_entry is not None:
                    loaded -= 1
                    loaded_bytes -= staged_entry.memory_bytes

            self._stats.entry_count = len(self._entries)
            self._stats.current_memory_bytes = self._current_memory
            # R10-D / R9-L4: surface the corrupt-skip count as a sticky
            # cumulative counter so /metrics can graph "% of disk-load
            # rejected per startup" without re-scraping logs. We only
            # bump for CORRUPTION skips — duplicate and incompatible skips
            # are benign (a deliberate config change or in-memory dedup)
            # and would dilute the corruption signal an operator is
            # actually looking for. Kept inside the same critical section
            # as the install so a scraper reads a consistent stats block.
            self._stats.load_skipped += corrupt_skipped
            if self._entries:
                self._message_boundary_sequence = max(
                    self._message_boundary_sequence,
                    max(
                        entry.message_boundary_sequence
                        for entry in self._entries.values()
                    ),
                )

        # #1100 codex round 4 (#3): authoritative loaded-byte total, summed
        # from the entries actually installed in THIS load (under the lock
        # above). The import route reports this instead of diffing
        # ``_current_memory`` before/after on the asyncio thread, where a
        # concurrent store/evict on the step thread could skew the delta.
        self._last_load_bytes = loaded_bytes

        # #1100 codex round 6 (#4): entries whose radix insert failed were
        # rolled back out of the cache — they must NOT count toward the loaded
        # total the caller (and the import route's ``entries_loaded``) sees.
        loaded -= radix_rolled_back

        dt = _time.monotonic() - t0
        summary = (
            f"[cache_persist] LOADED {loaded} entries from {cache_dir} "
            f"in {dt:.1f}s ({self._current_memory / _BYTES_PER_MB:.0f}MB total)"
        )
        if radix_rolled_back:
            summary += f", {radix_rolled_back} rolled back on radix-insert failure"
        if duplicate_skipped:
            summary += (
                f", {duplicate_skipped} skipped as duplicates of in-memory entries"
            )
        if incompatible_skipped:
            summary += (
                f", {incompatible_skipped} skipped as incompatible with "
                f"current cache config (e.g. config changed between runs)"
            )
        if corrupt_skipped:
            logger.warning(
                f"{summary}, SKIPPED {corrupt_skipped} corrupt entries — "
                f"disk cache may need cleanup"
            )
        else:
            logger.info(summary)
        return loaded
