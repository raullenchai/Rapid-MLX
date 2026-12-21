"""Quantized, continuous-batching KV cache (fused packed-KV reads).

Background (#1197)
------------------
``--kv-cache-dtype int8/int4`` was only ever wired into the memory-aware
*prefix* cache (:class:`MemoryCacheConfig`). The **live** per-request KV cache
used by continuous batching is mlx-lm's :class:`~mlx_lm.models.cache.BatchKVCache`,
which is always bf16 — so a fresh server with ``--disable-prefix-cache`` got no
memory reduction from the requested dtype at all.

``QuantizedBatchKVCache`` is the batch-cache counterpart of mlx-lm's own
``QuantizedKVCache`` — same read contract, batched bookkeeping. It stores
keys/values **quantized** (``mx.quantize`` along the head dimension). The
model reads KV through ``update_and_fetch``, which returns the **quantized
triples**, and the cache exposes ``bits`` / ``group_size`` — so
``mlx_lm.models.base.scaled_dot_product_attention`` dispatches to the fused
``quantized_scaled_dot_product_attention`` and attention reads the packed KV
through ``mx.quantized_matmul`` with no per-step full-precision materialization
(#1751). MLX 0.32.1 required prefix views to be made contiguous before its
quantized kernels consumed them, which copied the layer's whole packed history
on every decode step; runtimes that read such views correctly are handed the
view itself (see ``_prefix_views_readable``). The original dequant-on-read design rebuilt the
layer's full bf16 history every decode step — an O(context) tax measured at
-27% (int4) / -36% (int8) decode throughput at 16k on qwen3.5-4b
(#1853/#1857); the fused read costs ~-8% vs bf16 while keeping the 4x/2x
resident-KV saving. ``extract`` still dequantizes — it feeds the bf16
single-sequence ``KVCache`` reuse path, not attention. mlx-lm's stock
quantized SDPA mishandles this cache's rank-4 batched mask once GQA expands
scores to rank 5, so ``install_quantized_batch_cache`` also installs a
mask-rank-safe wrapper (a strict superset of the stock behavior).

``state`` / ``meta_state`` are the *serialization* interface (save / restore /
mid-prefill snapshot), not a model-read path. Like mlx-lm's own
``QuantizedKVCache``, ``state`` returns the raw quantized triples
``[packed_uint32, scales, biases]`` plus ``(group_size, bits)`` in
``meta_state`` so the value round-trips losslessly. mlx-lm's only in-loop
consumer of ``.state`` is ``mx.eval([c.state ...])``, which is structure-
agnostic; rapid-mlx's own snapshot reconstruction
(``Scheduler._reconstruct_cache_from_states``) dequantizes the triples back to a
bf16 ``KVCache``.

Why this is a mechanical mirror of ``BatchKVCache``
---------------------------------------------------
``mx.quantize`` packs only the **last** axis (head_dim). The sequence axis
(``axis=2``) stays 1:1 with tokens in the packed representation, so every
token-level bookkeeping operation ``BatchKVCache`` performs — left-padding,
capacity growth, ``filter`` (row select + left-shift), ``extend``/``merge``
(right-justified pad + concat), ``trim`` and ``make_mask`` — applies identically
to each of the three stored tensors ``(packed_uint32, scales, biases)``. The
quantization axis and the sequence axis are orthogonal.

Threshold semantics
--------------------
The live cache quantizes from the first token. ``kv_min_quantize_tokens`` keeps
its existing meaning for the *retained prefix cache* only; it is intentionally
not applied to the live cache here (a fresh live cache cannot know its final
length at construction, and int8/int4 affine quantization of short sequences is
harmless). Callers that want the live cache left as bf16 simply do not opt in.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

# MUST install the MLX hardware-compat shim BEFORE any `from mlx_lm.*` import.
# `mlx_lm/__init__.py` re-exports from `mlx_lm.generate`, which captures
# `mx.new_thread_local_stream(mx.default_device())` at module-import time; on
# M5 single-stream GPUs that stream is unusable (#404). The shim is idempotent
# and a no-op on hardware where the original API works.
from . import _mlx_compat as _mlx_compat

_mlx_compat.install()

from mlx_lm.models.cache import (  # noqa: E402
    KVCache,
    QuantizedKVCache,
    _BaseCache,
    create_causal_mask,
    dynamic_roll,
)


def supported_kv_cache_types() -> tuple[tuple[type, ...], tuple[type, ...]]:
    """Return exact plain and rotating KV cache classes installed locally.

    mlx-lm and mlx-vlm expose separate classes with the same names.  Keeping
    their discovery here gives install, prefix normalization, and the
    scheduler's structural capability probe one authoritative definition.
    """
    from mlx_lm.models.cache import RotatingKVCache

    # Vendored cache classes are always available (they ship with the repo);
    # upstream mlx-vlm model classes still *create* caches with their own
    # identical class objects until step 3's model vendoring unifies types.
    # VENDOR-DEVIATION(dual-namespace): upstream recognition is transitional;
    # one mechanical revert restores byte-verbatim once step 3 unifies types.
    from .models.mlx_vlm_vendored.cache import KVCache as VendoredKVCache
    from .models.mlx_vlm_vendored.cache import (
        RotatingKVCache as VendoredRotatingKVCache,
    )

    plain: tuple[type, ...] = (KVCache, VendoredKVCache)
    rotating: tuple[type, ...] = (RotatingKVCache, VendoredRotatingKVCache)
    try:
        from mlx_vlm.models.cache import KVCache as VLMKVCache
        from mlx_vlm.models.cache import RotatingKVCache as VLMRotatingKVCache
    except ImportError:
        return plain, rotating
    return plain + (VLMKVCache,), rotating + (VLMRotatingKVCache,)


def supported_recurrent_cache_types() -> tuple[type, ...]:
    """Exact bounded state classes that may coexist with quantized attention KV.

    These caches are passed through unchanged, never quantized. Match class
    identity rather than names so unknown implementations remain fail-closed.
    """
    from mlx_lm.models.cache import ArraysCache

    from .models.mlx_vlm_vendored.cache import ArraysCache as VendoredArraysCache

    recurrent = (ArraysCache, VendoredArraysCache)
    try:
        from mlx_vlm.models.cache import ArraysCache as VLMArraysCache
    except ImportError:
        return recurrent
    return recurrent + (VLMArraysCache,)


def _quantize(x: mx.array, group_size: int, bits: int) -> list[mx.array]:
    """Quantize along the last (head) dim -> [packed_uint32, scales, biases]."""
    return list(mx.quantize(x, group_size=group_size, bits=bits))


def _dequantize(triple: list[mx.array], group_size: int, bits: int) -> mx.array:
    # MLX 0.32.1's quantized kernels do not honor the row strides of a prefix
    # view such as ``storage[..., :offset, :]``.  The packed values are correct,
    # but dequantizing that view can read the reserved capacity between heads
    # and produce wildly corrupted output.  Materialize the compressed tensors
    # until MLX restores strided-view support.  ``mx.contiguous`` is a
    # no-op when the input already has the required layout.
    triple = [mx.contiguous(x) for x in triple]
    return mx.dequantize(
        triple[0], triple[1], triple[2], group_size=group_size, bits=bits
    )


# First MLX release verified to read a strided prefix view of packed KV
# correctly, on a real model at a 33k-token context as well as by the probe.
_PREFIX_VIEW_MIN_MLX = (0, 32, 5)


def _mlx_release() -> tuple[int, ...]:
    parts = str(getattr(mx, "__version__", "")).split(".")[:3]
    try:
        return tuple(int(part) for part in parts)
    except ValueError:
        return ()


@lru_cache(maxsize=1)
def _prefix_views_readable() -> bool:
    """True when quantized kernels honor the strides of a storage prefix view.

    ``QuantizedBatchKVCache`` reserves capacity along the sequence axis, so the
    live prefix ``storage[..., :offset, :]`` is strided across heads. MLX 0.32.1
    read through that view into the reserved rows (see ``_dequantize``), and the
    workaround copied every layer's packed history once per decode step: a cost
    that grows with the context, measured at 52.3 against 58.8 tok/s at 33k
    tokens on a 28-layer model. Hand out the view only on a release at or above
    the verified one, and only after this runtime reproduces the contiguous
    result exactly; anything else keeps the copy.
    """
    if _mlx_release() < _PREFIX_VIEW_MIN_MLX:
        return False
    try:
        heads, capacity, used, dim = 2, 96, 37, 128
        key = mx.random.key(6118)
        full = mx.random.normal((1, heads, capacity, dim), key=key)
        queries = mx.random.normal((1, heads, 3, dim), key=key)
        weights = mx.random.normal((1, heads, 3, used), key=key)
        for bits, group_size in ((8, 64), (4, 32)):
            w, scales, biases = mx.quantize(full, group_size=group_size, bits=bits)
            vw, vs, vb = (m[..., :used, :] for m in (w, scales, biases))
            cw, cs, cb = (mx.contiguous(m) for m in (vw, vs, vb))
            pairs = (
                (
                    mx.dequantize(vw, vs, vb, group_size=group_size, bits=bits),
                    mx.dequantize(cw, cs, cb, group_size=group_size, bits=bits),
                ),
                (
                    mx.quantized_matmul(
                        queries, vw, vs, vb, True, group_size=group_size, bits=bits
                    ),
                    mx.quantized_matmul(
                        queries, cw, cs, cb, True, group_size=group_size, bits=bits
                    ),
                ),
                (
                    mx.quantized_matmul(
                        weights, vw, vs, vb, False, group_size=group_size, bits=bits
                    ),
                    mx.quantized_matmul(
                        weights, cw, cs, cb, False, group_size=group_size, bits=bits
                    ),
                ),
            )
            if not all(bool(mx.array_equal(a, b).item()) for a, b in pairs):
                return False
    except Exception:
        return False
    return True


# mx.quantize (affine) only accepts these group sizes, and the quantized
# dimension must be divisible by the chosen one.
_SUPPORTED_GROUP_SIZES = (128, 64, 32)


def supported_group_size(head_dim: int, requested: int) -> int | None:
    """Largest supported group size ``<= requested`` that divides ``head_dim``.

    Returns ``None`` when no supported group size (32/64/128) divides
    ``head_dim`` — e.g. ``head_dim=80`` — in which case the caller must fall
    back to a bf16 cache instead of quantizing.
    """
    for gs in _SUPPORTED_GROUP_SIZES:
        if gs <= requested and head_dim % gs == 0:
            return gs
    return None


class QuantizedBatchKVCache(_BaseCache):
    """Batch-aware KV cache that stores quantized KV and returns the triples.

    Read contract (#1751): ``update_and_fetch`` returns the quantized
    ``(packed, scales, biases)`` triples, NOT bf16 arrays — consumers must
    route them through ``mlx_lm.models.base.scaled_dot_product_attention``
    (which dispatches on the ``bits`` attribute), exactly like mlx-lm's own
    ``QuantizedKVCache``. Every in-repo caller does: the stock mlx-lm model
    files and the vendored models (muse_glimmer, bailing_hybrid) all pass
    ``cache=cache`` into that dispatcher immediately after
    ``update_and_fetch``; MLA families (deepseek_v4 etc.) never receive this
    cache because ``resolve_kv_cache_dtype`` downgrades them to bf16.

    Storage layout mirrors :class:`~mlx_lm.models.cache.QuantizedKVCache` — each
    of ``self.keys`` / ``self.values`` is a 3-element list
    ``[packed_uint32, scales, biases]`` (or ``None`` when empty) shaped
    ``(B, n_kv_heads, capacity, *)``. Sequence bookkeeping mirrors
    :class:`~mlx_lm.models.cache.BatchKVCache` (per-row ``offset`` /
    ``left_padding`` arrays plus a scalar ``_idx`` fill pointer).
    """

    step = 256

    def __init__(
        self,
        left_padding: list[int],
        group_size: int = 64,
        bits: int = 8,
    ):
        self.keys: list[mx.array] | None = None
        self.values: list[mx.array] | None = None
        self.left_padding = mx.array(left_padding)
        self.offset = mx.array([-pad for pad in left_padding])
        self._idx = 0
        self._right_padding: mx.array | None = None
        self._q_group_size = group_size
        self._q_bits = bits

    # ``hasattr(cache, "bits")`` is mlx-lm's dispatch predicate for the
    # fused quantized attention path (models/base.py::
    # scaled_dot_product_attention). Exposing these MUST stay paired with
    # ``update_and_fetch`` returning quantized triples — bf16 returns plus
    # these attributes would feed float tensors into quantized_matmul.
    @property
    def bits(self) -> int:
        return self._q_bits

    @property
    def group_size(self) -> int:
        return self._q_group_size

    # -- internal helpers -------------------------------------------------

    def _capacity(self) -> int:
        return 0 if self.keys is None else self.keys[0].shape[2]

    def _init_storage(
        self, b: int, n_heads: int, cap: int, head_dim: int, dtype
    ) -> list[mx.array]:
        el_per_int = 8 * mx.uint32.size // self._q_bits
        n_groups = head_dim // self._q_group_size
        return [
            mx.zeros((b, n_heads, cap, head_dim // el_per_int), dtype=mx.uint32),
            mx.zeros((b, n_heads, cap, n_groups), dtype=dtype),
            mx.zeros((b, n_heads, cap, n_groups), dtype=dtype),
        ]

    def _slice_seq(self, triple: list[mx.array], upto: int) -> list[mx.array]:
        # MLX 0.32.1 quantized attention has the same strided-prefix bug as
        # mx.dequantize (see _dequantize above), so this helper returns
        # contiguous triples. Attention reads them on runtimes that fail
        # ``_prefix_views_readable``; state export and growth always do.
        return [mx.contiguous(m[..., :upto, :]) for m in triple]

    def _attention_prefix(self, triple: list[mx.array]) -> list[mx.array]:
        """The live prefix for attention: a view where the runtime reads one."""
        if _prefix_views_readable():
            return [m[..., : self._idx, :] for m in triple]
        return self._slice_seq(triple, self._idx)

    def _resolve_group_size(self, k_head_dim: int, v_head_dim: int) -> int:
        """Coerce the group size to one that divides both head dims.

        A best-effort probe at install time normally picks a compatible group
        size, but this is the last line of defense (e.g. when the probe could
        not read head_dim). Raises a clear, actionable error rather than letting
        ``mx.quantize`` surface its opaque divisibility message.
        """
        gs = supported_group_size(k_head_dim, self._q_group_size)
        if gs is not None and v_head_dim != k_head_dim:
            gs = supported_group_size(v_head_dim, gs)
        if gs is None:
            raise ValueError(
                f"KV cache quantization requires head_dim (K={k_head_dim}, "
                f"V={v_head_dim}) divisible by a supported group_size "
                f"(32/64/128); none fits requested group_size={self._q_group_size}. "
                f"Re-run with --kv-cache-dtype bf16."
            )
        return gs

    # -- core -------------------------------------------------------------

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        B, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        prev = self._idx

        if self.keys is None:
            # First write: lock in a group size compatible with the real head
            # dims (mirrors the install-time probe; covers the case it failed).
            self._q_group_size = self._resolve_group_size(k_head_dim, v_head_dim)

        qk = _quantize(keys, self._q_group_size, self._q_bits)
        qv = _quantize(values, self._q_group_size, self._q_bits)

        if self.keys is None or (prev + num_steps) > self._capacity():
            n_steps = (self.step + num_steps - 1) // self.step
            add = n_steps * self.step
            if self.keys is not None:
                # Drop any unused reserved tail before growing, mirroring
                # BatchKVCache so concatenation stays contiguous with _idx.
                if prev % self.step != 0:
                    self.keys = self._slice_seq(self.keys, prev)
                    self.values = self._slice_seq(self.values, prev)

                def _grow(triple):
                    return [
                        mx.concatenate(
                            [
                                m,
                                mx.zeros(
                                    (*m.shape[:2], add, m.shape[-1]), dtype=m.dtype
                                ),
                            ],
                            axis=2,
                        )
                        for m in triple
                    ]

                self.keys = _grow(self.keys)
                self.values = _grow(self.values)
            else:
                self.keys = self._init_storage(
                    B, n_kv_heads, add, k_head_dim, keys.dtype
                )
                self.values = self._init_storage(
                    B, n_kv_heads, add, v_head_dim, values.dtype
                )

        self.offset += num_steps
        self._idx += num_steps
        for i in range(3):
            self.keys[i][..., prev : self._idx, :] = qk[i]
            self.values[i][..., prev : self._idx, :] = qv[i]

        # Fused read (#1751): return the quantized triples. The model's
        # attention dispatches on ``hasattr(cache, "bits")`` and reads the
        # packed KV directly via ``mx.quantized_matmul`` — no per-step
        # full-precision materialization. The previous dequant-on-read
        # design rebuilt the layer's full bf16 history every decode step,
        # an O(context) tax measured at -27% (int4) / -36% (int8) decode
        # throughput at 16k context (#1853/#1857); the fused read costs
        # ~-8% vs bf16 while keeping the 4x/2x resident-KV saving.
        return (
            tuple(self._attention_prefix(self.keys)),
            tuple(self._attention_prefix(self.values)),
        )

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty QuantizedBatchKVCache"
                )
            left_padding = mx.array(left_padding)
            self.left_padding += left_padding
            self.offset -= left_padding

        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)

    def finalize(self):
        if self._right_padding is not None:
            padding = self._right_padding
            if self.keys is not None:
                self.keys = [
                    dynamic_roll(m, padding[:, None], axis=2) for m in self.keys
                ]
                self.values = [
                    dynamic_roll(m, padding[:, None], axis=2) for m in self.values
                ]
            # No storage yet (no write since prepare) — nothing to roll, but the
            # padding bookkeeping still has to settle so offset/left_padding stay
            # consistent with a subsequent first write.
            self.offset -= padding
            self.left_padding += padding
            self._right_padding = None

    # -- state ------------------------------------------------------------

    @property
    def state(self):
        if self.keys is None:
            return None, None, self.offset, self.left_padding
        if self._idx < self._capacity():
            k = self._slice_seq(self.keys, self._idx)
            v = self._slice_seq(self.values, self._idx)
        else:
            k, v = self.keys, self.values
        return k, v, self.offset, self.left_padding

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset, self.left_padding = v
        self._idx = 0 if self.keys is None else self.keys[0].shape[2]

    @property
    def meta_state(self):
        return tuple(map(str, (self._q_group_size, self._q_bits)))

    @meta_state.setter
    def meta_state(self, v):
        self._q_group_size, self._q_bits = map(int, v)

    # -- trimming / masking ----------------------------------------------

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self._idx, n)
        self._idx -= n
        self.offset -= n
        return n

    def make_mask(self, n: int, return_array: bool = False, **kwargs):
        # An unpadded block needs no mask array: every attention path builds or
        # fuses the causal pattern itself, as it does for the unquantized
        # single-sequence cache. A materialized mask of rows x context slows
        # long prefill attention by 40-50% (#6224). Decode keeps its array.
        if (
            n > 1
            and not return_array
            and not any(value is not None for value in kwargs.values())
            and self._right_padding is None
            and self.left_padding.max().item() == 0
        ):
            return "causal"
        return create_causal_mask(
            n, offset=self._idx, left_padding=self.left_padding, **kwargs
        )

    # -- batch composition ------------------------------------------------

    def filter(self, batch_indices):
        """In-place keep only ``batch_indices`` rows (then left-shift padding)."""
        if self.keys is not None:
            self.keys = [m[batch_indices] for m in self.keys]
            self.values = [m[batch_indices] for m in self.values]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]

        min_left_pad = self.left_padding.min().item()
        if min_left_pad > 0:
            if self.keys is not None:
                self.keys = [m[..., min_left_pad:, :] for m in self.keys]
                self.values = [m[..., min_left_pad:, :] for m in self.values]
            self._idx -= min_left_pad
            self.left_padding -= min_left_pad

    def extend(self, other: QuantizedBatchKVCache):
        """In-place concatenate ``other``'s rows onto this cache."""
        # The concatenated triples only dequantize correctly if both caches share
        # (group_size, bits). In continuous batching they always do (one group
        # size is resolved per server), but an empty cache may still carry its
        # construction-time default — adopt the populated cache's params, and
        # reject a genuine mismatch instead of silently mis-dequantizing.
        if self.keys is None and other.keys is not None:
            self._q_group_size, self._q_bits = other._q_group_size, other._q_bits
        elif (
            self.keys is not None
            and other.keys is not None
            and (self._q_group_size, self._q_bits)
            != (other._q_group_size, other._q_bits)
        ):
            raise ValueError(
                "Cannot extend QuantizedBatchKVCache with mismatched quantization "
                f"params: {(self._q_group_size, self._q_bits)} vs "
                f"{(other._q_group_size, other._q_bits)}"
            )

        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        max_idx = max(self._idx, other._idx)
        max_size = max(self._capacity(), other._capacity())

        ref = self if self.keys is not None else other
        H = ref.keys[0].shape[1]
        key_dims = [m.shape[-1] for m in ref.keys]
        val_dims = [m.shape[-1] for m in ref.values]
        key_dtypes = [m.dtype for m in ref.keys]
        val_dtypes = [m.dtype for m in ref.values]

        def pad(c):
            Bc = c.offset.shape[0]
            if c.keys is None:
                k = [
                    mx.zeros((Bc, H, 0, d), dtype=dt)
                    for d, dt in zip(key_dims, key_dtypes)
                ]
                v = [
                    mx.zeros((Bc, H, 0, d), dtype=dt)
                    for d, dt in zip(val_dims, val_dtypes)
                ]
                cur_len = 0
            else:
                k, v = list(c.keys), list(c.values)
                cur_len = c.keys[0].shape[2]
            left = max_idx - c._idx
            right = max_size - cur_len - left
            if right < 0:
                k = [m[..., :right, :] for m in k]
                v = [m[..., :right, :] for m in v]
                right = 0
            if left != 0 or right != 0:
                cfg = [(0, 0), (0, 0), (left, right), (0, 0)]
                k = [mx.pad(m, cfg) for m in k]
                v = [mx.pad(m, cfg) for m in v]
            return k, v, c.offset, c.left_padding + left

        ks, vs, offs, lps = zip(pad(self), pad(other))
        self.keys = [mx.concatenate([a, b], axis=0) for a, b in zip(ks[0], ks[1])]
        self.values = [mx.concatenate([a, b], axis=0) for a, b in zip(vs[0], vs[1])]
        self.offset = mx.concatenate(list(offs))
        self.left_padding = mx.concatenate(list(lps))
        self._idx = max_idx

    def extract(self, idx: int) -> KVCache:
        """Extract row ``idx`` as a single-sequence bf16 :class:`KVCache`."""
        cache = KVCache()
        if self.keys is None:
            # ``merge`` returns an empty cache (keys is None) for a fresh live
            # batch; a request cancelled before its first write reaches here.
            # Return an empty KVCache rather than iterating ``None``.
            return cache
        padding = self.left_padding[idx].item()
        k = _dequantize(
            [m[idx : idx + 1, :, padding : self._idx] for m in self.keys],
            self._q_group_size,
            self._q_bits,
        )
        v = _dequantize(
            [m[idx : idx + 1, :, padding : self._idx] for m in self.values],
            self._q_group_size,
            self._q_bits,
        )
        cache.keys = mx.contiguous(k)
        cache.values = mx.contiguous(v)
        cache.offset = cache.keys.shape[2]
        return cache

    @classmethod
    def merge(cls, caches, group_size: int = 64, bits: int = 8):
        """Merge single-sequence bf16 caches into one quantized batch cache.

        Falls back to a plain bf16 :class:`BatchKVCache` when the real stored
        dims admit no supported group size — so an install-time probe that
        over-estimated compatibility degrades to bf16 instead of aborting the
        request on the first write.
        """
        # A packed row (a prefix handed over still quantized) sharing a batch
        # with other rows has to be padded to their length, which is done in
        # full precision like every other row.
        caches = [c.to_plain() if isinstance(c, _PackedKVCache) else c for c in caches]
        lengths = [c.size() for c in caches]
        max_length = max(lengths)

        # No content yet (fresh live batch): return an empty quantized cache so
        # the subsequent update_and_fetch quantizes from the first token.
        if max_length == 0:
            return cls([0] * len(caches), group_size, bits)

        padding = [max_length - length for length in lengths]
        B = len(caches)
        H = max(c.keys.shape[1] for c in caches if c.keys is not None)
        Dk = max(c.keys.shape[3] for c in caches if c.keys is not None)
        Dv = max(c.values.shape[3] for c in caches if c.values is not None)

        # Resolve the group size against the REAL dims; if none fits, degrade to
        # a bf16 BatchKVCache rather than raising on the first write.
        eff_gs = supported_group_size(Dk, group_size)
        if eff_gs is not None and Dv != Dk:
            eff_gs = supported_group_size(Dv, eff_gs)
        if eff_gs is None:
            from mlx_lm.generate import BatchKVCache

            return BatchKVCache.merge(caches)
        group_size = eff_gs

        # Keys and values can carry different dtypes (e.g. MLA caches), so resolve
        # each independently instead of casting values to the key dtype.
        dt_k = next(iter(c.keys.dtype for c in caches if c.keys is not None))
        dt_v = next(iter(c.values.dtype for c in caches if c.values is not None))

        obj = cls(padding, group_size, bits)
        obj._q_group_size = group_size

        keys = mx.zeros((B, H, max_length, Dk), dtype=dt_k)
        values = mx.zeros((B, H, max_length, Dv), dtype=dt_v)
        for i, (p, c) in enumerate(zip(padding, caches)):
            if c.keys is None:
                continue
            keys[i : i + 1, :, p : p + c.offset] = c.keys[..., : c.offset, :]
            values[i : i + 1, :, p : p + c.offset] = c.values[..., : c.offset, :]

        obj.keys = _quantize(keys, group_size, bits)
        obj.values = _quantize(values, group_size, bits)
        obj.offset += max_length
        obj._idx = max_length
        return obj

    # -- misc -------------------------------------------------------------

    def size(self):
        return self._idx

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return sum(m.nbytes for m in self.keys) + sum(m.nbytes for m in self.values)


class _QuantizableKVCache(KVCache):
    """Single-sequence bf16 cache whose ``merge`` yields a quantized batch.

    ``BatchGenerator`` builds a fresh single-sequence cache per request via
    ``make_prompt_cache`` and only decides the *batch* cache type when it merges
    them (:func:`mlx_lm.generate._merge_caches` calls ``caches[0][i].merge(...)``).
    Swapping the plain ``KVCache`` for this subclass is therefore the single,
    minimal hook that makes continuous batching build a quantized batch cache —
    without patching any mlx-lm internals.
    """

    def __init__(self, group_size: int = 64, bits: int = 8):
        super().__init__()
        self.q_group_size = group_size
        self.q_bits = bits

    @classmethod
    def merge(cls, caches):
        c0 = caches[0]
        return QuantizedBatchKVCache.merge(
            caches, group_size=c0.q_group_size, bits=c0.q_bits
        )


# Elements one score tensor may hold before a query block is attended in
# slices: 2**28 is 512 MB in bf16. Measured on a 32-query-head model at a
# 33k-token context: unsliced, the default prefill chunk peaked at 28.4 GB;
# 2**28 peaks at 12.9 GB with no prefill slowdown, 2**26 at 11.4 GB but 7%
# slower.
_SCORE_ELEMENTS_PER_BLOCK = 2**28
# Never slice finer than this; below it the per-slice overhead dominates.
_MIN_SCORE_ROWS = 16


def _score_rows_per_block(queries: mx.array, q_keys) -> int:
    """Query rows whose attention scores fit the per-block element budget."""
    batch, heads = queries.shape[0], queries.shape[1]
    context = q_keys[0].shape[-2]
    per_row = max(1, batch * heads * context)
    return int(max(_MIN_SCORE_ROWS, _SCORE_ELEMENTS_PER_BLOCK // per_row))


# The fused affine8 kernel attends at most this many query rows; blocks up to
# it are decode steps and keep reading the packed history.
_DECODE_MAX_QUERY_ROWS = 8


def _dense_prefill_fits(queries: mx.array, q_keys, q_values, group_size: int) -> bool:
    """True for a prefill block whose dequantized K and V fit the block budget.

    Dense attention keeps no score tensor, so its transient is the two
    dequantized histories: ``scales.size * group_size`` elements each. Holding
    them to the element budget one sliced score tensor already gets means this
    path never needs more working memory than the sliced one may take (#6224).

    That property is only established on runtimes that pass the prefix-view
    probe (MLX 0.32.5 and later); older ones keep the sliced path.
    """
    if queries.shape[-2] <= _DECODE_MAX_QUERY_ROWS or not _prefix_views_readable():
        return False
    dense = sum(triple[1].size * group_size for triple in (q_keys, q_values))
    return bool(dense <= _SCORE_ELEMENTS_PER_BLOCK)


def _dense_history(triple, group_size: int, bits: int) -> mx.array:
    """Dequantize packed K or V for one dense attention call."""
    packed, scales, biases = triple
    return mx.dequantize(packed, scales, biases, group_size=group_size, bits=bits)


def _mask_rows(mask, start: int, stop: int, n_queries: int):
    """The query rows ``start:stop`` of a mask laid out ``[..., L, S]``."""
    if not isinstance(mask, mx.array) or mask.ndim < 2:
        return mask
    if mask.shape[-2] != n_queries:
        return mask  # broadcasts over the query axis
    return mask[..., start:stop, :]


def _install_batched_mask_safe_quantized_sdpa() -> None:
    """Make mlx-lm's fused quantized SDPA safe for batched rank-4 masks.

    ``QuantizedBatchKVCache.make_mask`` produces a rank-4 boolean mask
    ``[B, 1, L, S]`` (``create_causal_mask`` with per-row
    ``left_padding``). mlx-lm's ``quantized_scaled_dot_product_attention``
    expands scores to rank 5 ``[B, n_kv_heads, n_repeats, L, S]`` for GQA;
    broadcasting a rank-4 mask against that aligns trailing dims, pairing
    the mask's batch axis with ``n_repeats`` — silently wrong attention
    for B > 1. Inserting an axis (``mask[:, None]`` ->
    ``[B, 1, 1, L, S]``) restores correct alignment and is a no-op for
    every shape the stock path already handles (rank-2 causal slices and
    B=1 rank-4 masks become ``[1, 1, 1, L, S]``, which broadcast the
    same).

    Idempotent module-level patch on ``mlx_lm.models.base`` — the model
    files call ``base.scaled_dot_product_attention``, which resolves the
    quantized path through this module global.
    """
    import mlx_lm.models.base as _mlx_base

    if getattr(_mlx_base, "_rapid_batched_mask_safe_qsdpa", False):
        return

    _orig = _mlx_base.quantized_scaled_dot_product_attention

    # ``mask=None`` default: upstream 0.31.3 declares mask as positional
    # (no default), but a defaulted parameter is a strict superset — any
    # caller relying on either shape keeps working (codex r5).
    def _batched_mask_safe(
        queries, q_keys, q_values, scale, mask=None, group_size=64, bits=8
    ):
        n_q_heads = queries.shape[1]
        n_kv_heads = q_keys[0].shape[-3]
        # Only rewrite the exact shape this cache's make_mask produces:
        # ``[B, 1, L, S]`` with B matching the query batch. A rank-4 mask
        # already laid out for the expanded scores (e.g.
        # ``[n_kv_heads, n_repeats, L, S]``) has shape[1] == n_repeats > 1
        # here and passes through untouched (codex r1 BLOCKING #1).
        #
        # The ``n_repeats > 1`` gate is deliberately co-extensive with the
        # stock kernel's own expansion: quantized_scaled_dot_product_
        # attention reshapes scores to rank 5 ONLY under ``n_repeats > 1``
        # (mlx_lm/models/base.py:79 ``if n_repeats > 1``). For MHA
        # (n_repeats == 1) scores stay rank 4 and a ``[B, 1, L, S]`` mask
        # already broadcasts correctly — inserting an axis there would
        # CREATE the misalignment this wrapper prevents.
        dense_mask = mask
        batch_mask = (
            n_q_heads // n_kv_heads > 1
            and isinstance(mask, mx.array)
            and mask.ndim == 4
            and mask.shape[0] == queries.shape[0]
            and mask.shape[1] == 1
        )
        if batch_mask:
            mask = mask[:, None]
        from .kernels.affine8_attention import try_affine8_attention

        fused = try_affine8_attention(
            queries,
            q_keys,
            q_values,
            scale=scale,
            mask=mask,
            group_size=group_size,
            bits=bits,
        )
        if fused is not None:
            return fused
        # A prefill block misses the fused kernel, and the stock path below
        # runs two quantized matmuls over the whole history, a cost that grows
        # with context. Dense attention on K/V dequantized for this call alone
        # takes what unquantized attention takes: 66k-token prefill on a
        # 28-layer model, 154 s against 176 s (#6224). ``dense_mask`` is the caller's mask: it lines up with
        # ``[B, heads, L, S]`` scores unless it was laid out for the stock
        # path's grouped-query axes, which only the stock path can read.
        if (
            batch_mask
            or n_q_heads == n_kv_heads
            or not isinstance(mask, mx.array)
            or mask.ndim <= 2
        ) and _dense_prefill_fits(queries, q_keys, q_values, group_size):
            # ``force_fused``: the budget above assumes no score tensor. Left
            # to its own heuristics MLX picks an unfused path for some shapes
            # (head dim 256 on 0.32.5), which materializes rows x context
            # scores, 8 GiB for a 2048-row block over 65k tokens. When no
            # fused kernel takes this call, or the mask dtype is one only the
            # stock path promotes, the error is raised here, before any
            # work, and the block goes to the sliced path below.
            try:
                out = mx.fast.scaled_dot_product_attention(
                    queries,
                    _dense_history(q_keys, group_size, bits),
                    _dense_history(q_values, group_size, bits),
                    scale=scale,
                    mask=dense_mask,
                    force_fused=True,
                )
            except (TypeError, ValueError):
                out = None
            if out is not None:
                # Left lazy, every layer's dense K/V would stay alive until
                # the chunk is evaluated. Legal here for the reason given
                # below.
                mx.eval(out)
                return out
        rows = _score_rows_per_block(queries, q_keys)
        if queries.shape[-2] <= rows:
            return _orig(
                queries,
                q_keys,
                q_values,
                scale=scale,
                mask=mask,
                group_size=group_size,
                bits=bits,
            )
        # The stock path materializes scores of heads x queries x context, plus
        # a masked and a softmaxed copy. Rows are independent, so a long query
        # block is attended a slice at a time to keep that bounded (#6118).
        n_queries, context = queries.shape[-2], q_keys[0].shape[-2]
        if isinstance(mask, str):
            mask = (
                mx.arange(context - n_queries, context)[:, None]
                >= mx.arange(context)[None]
            )
        slices = []
        for start in range(0, n_queries, rows):
            part = _orig(
                queries[..., start : start + rows, :],
                q_keys,
                q_values,
                scale=scale,
                mask=_mask_rows(mask, start, start + rows, n_queries),
                group_size=group_size,
                bits=bits,
            )
            # Left lazy, every slice's scores stay alive until the whole
            # graph is evaluated and the budget bounds nothing.
            # An eval is illegal under ``mx.compile``; the only compiled
            # forward is the width-1 decode, which rejects quantized caches.
            mx.eval(part)
            slices.append(part)
        return mx.concatenate(slices, axis=-2)

    _mlx_base.quantized_scaled_dot_product_attention = _batched_mask_safe
    _mlx_base._rapid_batched_mask_safe_qsdpa = True


def install_quantized_batch_cache(
    batch_gen: Any, group_size: int = 64, bits: int = 8
) -> bool:
    """Wire ``batch_gen``'s continuous batching to a quantized live KV cache.

    ``mlx_lm.generate.BatchGenerator`` builds a fresh single-sequence cache per
    request via ``_make_new_cache`` and only decides the *batch* cache type when
    those are merged. Replacing each plain ``KVCache`` layer with
    :class:`_QuantizableKVCache` (whose ``merge`` yields a
    :class:`QuantizedBatchKVCache`) is therefore a single, minimal instance-level
    hook — no mlx-lm internals are patched.

    Only exact top-level ``KVCache`` layers are swapped. This deliberately
    supports hybrid per-layer layouts: full-attention layers use packed KV while
    bounded rotating layers and recurrent ``ArraysCache`` state stay unchanged.

    * ``RotatingKVCache`` (sliding-window / ``max_kv_size``) — quantized batched
      sliding-window is NYI upstream (``BatchRotatingKVCache`` raises NYI).
    * ``ArraysCache`` / ``MambaCache`` — linear/hybrid state, not KV.
    * ``CacheList`` (hybrid models such as DeepSeek-V3.2, LongCat, Baichuan-M1,
      Falcon-H1) — deliberately NOT recursed into. Dequant-on-read only holds
      when the model reads KV exclusively through ``update_and_fetch`` (which
      returns bf16). These models instead touch ``cache.keys`` directly in their
      forward pass — e.g. DeepSeek-V3.2 runs
      ``cache[0].keys = mx.depends(cache[0].keys, (cache[1].keys, ...))`` — which
      assumes a raw ``mx.array``, not a quantized ``[packed, scales, biases]``
      triple. Quantizing them is a follow-up requiring per-model handling.
    Returns ``True`` when the quantized hook was installed, ``False`` when the
    running ``mlx_lm`` is too old to support it (see below) — the caller must
    keep the plain bf16 live cache in that case.
    """
    orig_make_new_cache = getattr(batch_gen, "_make_new_cache", None)
    if orig_make_new_cache is None:
        # The running mlx-lm's ``BatchGenerator`` predates the
        # ``_make_new_cache`` hook this dequant-on-read install piggybacks on
        # (added upstream around mlx-lm 0.31.3; pyproject floors
        # ``mlx-lm>=0.31.3``). Guarding the access matters because without it
        # the bare ``batch_gen._make_new_cache`` raised ``AttributeError`` on
        # EVERY scheduler step, which the generation-error-recovery path then
        # swallowed — turning a stale-dependency install into a silent,
        # permanent serve hang (zero output, no surfaced error). Signal
        # "not installed" so the caller keeps the bf16 live cache + warns
        # instead of the server wedging.
        return False

    plain_kv_types, _ = supported_kv_cache_types()

    def _quantized_make_new_cache():
        return [
            _QuantizableKVCache(group_size, bits) if type(c) in plain_kv_types else c
            for c in orig_make_new_cache()
        ]

    batch_gen._make_new_cache = _quantized_make_new_cache
    # The fused read path (#1751) routes attention through mlx-lm's
    # quantized SDPA; make it safe for this cache's batched masks first.
    _install_batched_mask_safe_quantized_sdpa()
    return True


def _head_dim_from_args(args: Any) -> int | None:
    """Head dim carried directly by a single args/config object, or ``None``.

    Reads an explicit ``head_dim`` first, then falls back to
    ``hidden_size // num_attention_heads``. Does not descend into sub-configs;
    see :func:`_text_attention_args` for the multimodal-aware resolution.
    """
    if args is None:
        return None
    hd = getattr(args, "head_dim", None)
    if isinstance(hd, int) and hd > 0:
        return hd
    hs = getattr(args, "hidden_size", None)
    nh = getattr(args, "num_attention_heads", None)
    if isinstance(hs, int) and isinstance(nh, int) and nh > 0 and hs % nh == 0:
        return hs // nh
    return None


def _args_or_config(obj: Any) -> Any:
    """The attention-dim config on ``obj``: ``.args`` first, then ``.config``.

    mlx-lm models expose their config as ``.args``, but the mlx-vlm-derived
    architectures expose it as ``.config`` — Gemma 4's ``Gemma4TextWrapper``
    has no ``.args`` at all, and its ``.language_model`` (an mlx-vlm
    ``LanguageModel``) carries a ``TextConfig`` on ``.config``. Probing only
    ``.args`` therefore returned ``(None, None)`` for every ``gemma-4-12b-*``
    alias, which disabled the live quantized KV cache outright:

        [kv-cache] live KV quantization disabled: head_dim (K=None, V=None)
        unknown or not divisible by any supported group_size (32/64/128)

    even though Gemma 4's dims (``head_dim=256``, ``global_head_dim=512``)
    are divisible by all three. That silent bf16 fallback is expensive on
    this architecture specifically — Gemma 4 12B's KV runs ~128 KB/token.

    ``.args`` keeps priority so every model that has one is byte-identical
    to before; ``.config`` is consulted only when ``.args`` is missing or
    carries no readable head dim. Returns whichever object exists when
    neither is probeable, so callers still fail safe to bf16.
    """
    if obj is None:
        return None
    args = getattr(obj, "args", None)
    if _head_dim_from_args(args) is not None:
        return args
    config = getattr(obj, "config", None)
    if _head_dim_from_args(config) is not None:
        return config
    return args if args is not None else config


def _text_attention_args(model: Any) -> Any:
    """The args object carrying the *language* model's attention dims.

    Multimodal wrappers (VLMs such as ``Qwen3.5-4B-MLX-4bit``) keep the language
    model's ``head_dim``/``hidden_size`` on a nested ``language_model`` submodule
    (its own ``.args``) or an ``args.text_config`` sub-config, while the
    top-level ``model.args`` may carry no attention dims at all — or, worse,
    vision/composite dims. The KV cache stores *language* attention, so the
    language-specific config is authoritative: resolve it FIRST, and fall back
    to the top-level args only when no language config exists. Preferring the
    top level would let a wrapper's ``hidden_size // num_attention_heads`` (a
    vision or composite value) short-circuit to the wrong head dim and mis-size
    the live cache — an incompatible first write that cannot fall back mid-stream
    would then crash the request instead of failing safe.

    The multimodal signal is the *presence* of a ``language_model`` submodule or
    an ``args.text_config`` — NOT whether their dims happen to be probeable. Once
    that signal is present we never fall back to the top-level args (which may be
    vision/composite and would mis-size the live cache); an unprobeable language
    config yields ``None`` so the live cache fails safe to bf16. Only genuinely
    text-only models (neither signal present) use the top-level args, unchanged,
    so callers can read ``v_head_dim`` from them exactly as before.
    """
    args = getattr(model, "args", None)
    lm = getattr(model, "language_model", None)
    lm_args = _args_or_config(lm)
    text_cfg = getattr(args, "text_config", None) if args is not None else None
    if text_cfg is None:
        # mlx-vlm-derived wrappers carry the nested text config under
        # ``.config`` rather than ``.args`` (see _args_or_config).
        top_cfg = getattr(model, "config", None)
        text_cfg = getattr(top_cfg, "text_config", None) if top_cfg else None

    # Prefer a probeable language-specific config (multimodal wrappers).
    if _head_dim_from_args(lm_args) is not None:
        return lm_args
    if _head_dim_from_args(text_cfg) is not None:
        return text_cfg

    # Multimodal wrapper detected but no language config was probeable: stay
    # language-scoped (or None) so the probe fails safe to bf16. Never fall back
    # to the top-level args here — on a VLM they may be vision/composite dims.
    if lm is not None or text_cfg is not None:
        return lm_args if lm_args is not None else text_cfg

    # Genuinely text-only model: the top-level args ARE the language config.
    return args


def probe_head_dim(model: Any) -> int | None:
    """Best-effort head dimension of a loaded mlx-lm model; ``None`` if unknown.

    Used at install time to pick a compatible group size (or disable live
    quantization when no supported group size divides the head dim). Descends
    into a multimodal wrapper's language submodule so VLMs are not spuriously
    reported as unprobeable (see :func:`_text_attention_args`).
    """
    return _head_dim_from_args(_text_attention_args(model))


def probe_kv_head_dims(model: Any) -> tuple[int | None, int | None]:
    """Best-effort ``(key, value)`` head dims of a loaded mlx-lm model.

    ``mx.quantize`` groups along the last (head) dimension, and a model may use a
    distinct value head dim (``v_head_dim``) from its key head dim. Both must be
    divisible by the chosen group size, so probe both. A dim that cannot be
    determined comes back as ``None``. ``v_head_dim`` is read from the same
    (possibly nested) args object that supplied the key head dim.
    """
    args = _text_attention_args(model)
    k = _head_dim_from_args(args)
    v = getattr(args, "v_head_dim", None) if args is not None else None
    if not (isinstance(v, int) and v > 0):
        v = k  # standard models: value head dim == key head dim
    return k, v


def resolve_kv_quantization(
    k_head_dim: int | None,
    v_head_dim: int | None,
    requested_group_size: int,
) -> tuple[int, bool]:
    """Decide the LIVE cache's group size and whether to install it (#1197).

    Only the LIVE continuous-batching cache needs this best-effort, config-level
    decision: it is chosen ONCE up front (before any token) and cannot fall back
    to bf16 mid-stream, so an incompatible first write would crash the request.
    The retained prefix cache is NOT gated here — it self-coerces per layer
    against the real stored dims at quantize time (see ``_quantize_cache``), which
    also handles MLA models whose cached dims differ from any config head dim.

    ``mx.quantize`` needs the head dim divisible by a group size in {32,64,128}.
    Returns ``(group_size, live_disabled)``:

    * probe failed (either dim unknown) OR no supported size divides both dims
      (e.g. head_dim=80) -> ``live_disabled=True``; the live cache stays bf16.
      (``group_size`` is returned unchanged and unused.)
    * otherwise -> the coerced size valid for both dims, live cache enabled.

    Note: because the probe reads generic attention dims, an MLA model
    (DeepSeek-V3) may be conservatively reported incompatible here and keep a
    bf16 LIVE cache even though its real cached dims quantize fine — that is a
    missed optimization, not a regression (the retained cache still quantizes).
    """
    if k_head_dim is None or v_head_dim is None:
        return requested_group_size, True
    gs = supported_group_size(k_head_dim, requested_group_size)
    if gs is not None and v_head_dim != k_head_dim:
        gs = supported_group_size(v_head_dim, gs)
    if gs is None:
        return requested_group_size, True
    return gs, False


class _PackedKVCache(QuantizedKVCache):
    """Single-sequence cache that already holds live-format packed KV.

    A stored prefix entry and the live batch cache both keep ``mx.quantize``
    triples. When their group size and bit width agree, a prefix that is
    handed over to one request can become that request's live cache as it is:
    nothing is expanded to full precision and nothing is quantized again.
    """

    @classmethod
    def adopt(cls, layer: QuantizedKVCache) -> _PackedKVCache:
        packed = cls(group_size=layer.group_size, bits=layer.bits)
        packed.keys, packed.values, packed.offset = (
            layer.keys,
            layer.values,
            layer.offset,
        )
        return packed

    def size(self) -> int:
        return int(self.offset)

    def to_plain(self) -> KVCache:
        """Full-precision copy, for the merges that cannot reuse the triples."""
        plain = KVCache()
        if self.keys is not None:
            keys, values = self.state
            plain.keys = _dequantize(list(keys), self.group_size, self.bits)
            plain.values = _dequantize(list(values), self.group_size, self.bits)
            plain.offset = self.offset
        return plain

    @classmethod
    def merge(cls, caches):
        first = caches[0]
        if len(caches) != 1 or first.keys is None:
            return QuantizedBatchKVCache.merge(
                caches, group_size=first.group_size, bits=first.bits
            )
        keys, values = first.state
        batch = QuantizedBatchKVCache([0], first.group_size, first.bits)
        # Contiguous triples only: see ``_dequantize`` for the strided-view
        # defect. ``mx.contiguous`` does not copy an already contiguous array;
        # a prefix trimmed below its stored length is copied once, packed.
        batch.keys = [mx.contiguous(x) for x in keys]
        batch.values = [mx.contiguous(x) for x in values]
        batch.offset += first.offset
        batch._idx = first.offset
        return batch


def packed_handover_compatible(caches: list, group_size: int, bits: int) -> bool:
    """True when ``caches`` can become a live quantized cache without a copy.

    Every attention layer must already be packed with the live group size and
    bit width. A full-precision attention layer would be quantized through a
    full-precision merge, so an entry holding one is not compatible. Layers of
    any other type are passed to the live cache unchanged either way.
    """
    plain_kv_types, _ = supported_kv_cache_types()
    found = False
    for c in caches:
        if isinstance(c, QuantizedKVCache):
            if c.keys is None or (c.group_size, c.bits) != (group_size, bits):
                return False
            found = True
        elif type(c) in plain_kv_types:
            return False
    return found


def normalize_caches_for_quantization(caches: list, group_size: int, bits: int) -> list:
    """Convert plain ``KVCache`` layers into :class:`_QuantizableKVCache`.

    A prefix-cache HIT hands mlx-lm a restored ``KVCache`` list; without this it
    would merge into a plain ``BatchKVCache`` while a MISS builds a
    ``QuantizedBatchKVCache``, and mixing the two in ``extend`` crashes. Running
    restored caches through here makes both paths converge on the quantized
    batch type. Existing content (keys/values/offset) is preserved.

    Only exact top-level ``KVCache`` layers are converted, mirroring
    :func:`install_quantized_batch_cache` exactly so the MISS and HIT paths agree:
    ``RotatingKVCache`` / hybrid / ``CacheList`` layers pass through untouched
    (see that function for why ``CacheList`` models stay bf16).

    A packed layer (a prefix entry handed over still quantized) is adopted as
    it is when it matches the live format, and expanded like a restored
    ``KVCache`` when it does not.
    """
    plain_kv_types, _ = supported_kv_cache_types()

    out = []
    for c in caches:
        if type(c) is QuantizedKVCache and c.keys is not None:
            packed = _PackedKVCache.adopt(c)
            if (c.group_size, c.bits) == (group_size, bits):
                out.append(packed)
                continue
            c = packed.to_plain()
        if type(c) in plain_kv_types:
            q = _QuantizableKVCache(group_size, bits)
            q.keys, q.values, q.offset = c.keys, c.values, c.offset
            out.append(q)
        else:
            out.append(c)
    return out
