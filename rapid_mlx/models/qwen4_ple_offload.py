# SPDX-License-Identifier: Apache-2.0
"""Opt-in read-only safetensors PLE row gathering without resident tables."""

from __future__ import annotations

import json
import logging
import math
import mmap
import os
import sys
from collections import namedtuple
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from rapid_mlx._env import env_truthy

PLE_OFFLOAD_ENV = "RAPID_MLX_QWEN4_PLE_OFFLOAD"
_QWEN4_TYPES = frozenset({"qwen4_exp", "qwen4_moe", "qwen4_moe_text"})
_DTYPES = {"U32": "<u4", "BF16": "<u2", "F16": "<f2", "F32": "<f4", "U8": "u1"}
_PLE_META = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
_GATHER_MIN_ROWS = 32
_GATHER_CHUNK_ROWS = 256
_GATHER_MAX_WORKERS = min(16, max(1, os.cpu_count() or 1))
_RECENT_SINGLETON_ROWS = 64
_WILLNEED = (
    getattr(mmap, "MADV_WILLNEED", None)
    if sys.platform.startswith(("darwin", "linux")) and hasattr(mmap.mmap, "madvise")
    else None
)
if _WILLNEED is not None:
    from resource import RUSAGE_SELF, getrusage

_Seg = namedtuple("_Seg", "row_start row_end weight scales biases")
logger = logging.getLogger(__name__)


def qwen4_ple_offload_enabled() -> bool:
    return env_truthy(PLE_OFFLOAD_ENV)


def ple_offload_model_config(model_path: str | Path, config: dict | None) -> dict:
    ok = qwen4_ple_offload_enabled() and not os.environ.get("RAPID_MLX_QWEN4_PLE_NVME")
    if ok and (config or {}).get("model_type") in _QWEN4_TYPES:
        return {"ple_offload_model_path": str(Path(model_path).resolve())}
    return {}


def _to_mx(arr: np.ndarray) -> mx.array:
    val = mx.array(arr)
    return val.view(mx.bfloat16) if arr.dtype == np.dtype("<u2") else val


def _copy_slice(
    buf: np.ndarray, view: np.ndarray, start: int, end: int, local: np.ndarray
) -> None:
    buf[start:end] = view[local]


class MemmapPLEEmbedding(nn.Module):
    def __init__(self, tensors, ranges, dims, mode=None):
        super().__init__()
        self.dims, self._mmaps, self._segments, self.offloaded_bytes = dims, {}, [], 0
        self._pool: ThreadPoolExecutor | None = None
        self._row_advice: list[tuple[tuple[mmap.mmap, int, int], ...]] = []
        self._recent_singleton_rows: set[tuple[int, ...]] = set()
        self._major_faults = -1
        sig = None
        try:
            expected = 0
            for _prefix, start, end in ranges:
                # Rows must tile [0, total) exactly: a gap would leave gather
                # buffers uninitialized for in-bounds indices.
                if start != expected or end <= start:
                    raise ValueError("PLE segments must be contiguous from row 0")
                expected = end
            for prefix, start, end in ranges:
                views = []
                advice = []
                for leaf in ("weight", "scales", "biases"):
                    info = tensors.get(f"{prefix}.{leaf}")
                    if info is None:
                        views.append(None)
                        continue
                    path, off, shape, dt, size = info
                    mm = self._mmaps.setdefault(path, None)
                    if mm is None:
                        mm = self._mmaps[path] = np.memmap(path, np.uint8, mode="r")
                        if hasattr(mmap, "MADV_RANDOM"):
                            mm._mmap.madvise(mmap.MADV_RANDOM)
                    views.append(mm[off : off + size].view(dt).reshape(shape))
                    advice.append((mm._mmap, off, size // (end - start)))
                    self.offloaded_bytes += size
                if views[0] is None or any(
                    v is not None and v.shape[0] != end - start for v in views
                ):
                    raise ValueError("PLE segment row count mismatch")
                cur = tuple(
                    None if v is None else (v.shape[1], v.dtype.str) for v in views
                )
                if sig is not None and sig != cur:
                    raise ValueError("PLE segments must share shape and dtype")
                sig = cur
                self._segments.append(_Seg(start, end, *views))
                self._row_advice.append(tuple(advice))
            self._row_starts = np.array([seg.row_start for seg in self._segments])
            self._row_ends = np.array([seg.row_end for seg in self._segments])
            w, s, b = self._segments[0][2:]
            self.total_rows, self._quantized = ranges[-1][2], s is not None
            if self._quantized:
                ok = w.dtype.str == "<u4" and not (w.shape[1] * 32) % dims
                if not ok or dims % s.shape[1]:
                    raise ValueError("invalid PLE quantization dimensions")
                if b is not None and b.shape != s.shape:
                    raise ValueError("PLE biases must match scales")
                self.bits, self.group_size = w.shape[1] * 32 // dims, dims // s.shape[1]
                self.mode = "affine" if b is not None else mode or "mxfp4"
            elif b is not None or (w.shape[1], w.dtype.str) not in {
                (dims, "<u2"),
                (dims, "<f2"),
                (dims, "<f4"),
            }:
                raise ValueError("invalid unquantized PLE weight")
            dt = s.dtype if self._quantized else w.dtype
            self._output_dtype = mx.bfloat16 if dt.kind == "u" else getattr(mx, str(dt))
        except Exception:
            self.close()
            raise

    def _get_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=_GATHER_MAX_WORKERS, thread_name_prefix="ple-gather"
            )
        return self._pool

    def _advise_rows(self, local: list[int], advice: int) -> None:
        page = mmap.PAGESIZE
        ranges = set()
        for segment, row in zip(self._row_advice, local):
            for mapping, offset, size in segment:
                start = offset + row * size
                left = start // page * page
                right = (start + size + page - 1) // page * page
                ranges.add((mapping, left, right))
        for mapping, left, right in ranges:
            try:
                mapping.madvise(advice, left, min(right, len(mapping)) - left)
            except (OSError, ValueError):
                # Read-ahead is optional. The row copy still faults the pages in.
                pass

    def _gather_singleton(self, flat: np.ndarray):
        if not np.all((self._row_starts <= flat) & (flat < self._row_ends)):
            return None
        local = (flat - self._row_starts).tolist()
        cold_rows = None
        if _WILLNEED is not None:
            # A major fault is a conservative process-wide signal to resume
            # hinting. This also catches a warm guess that faulted on its copy.
            faults = getrusage(RUSAGE_SELF).ru_majflt
            recent = self._recent_singleton_rows
            if faults != self._major_faults:
                recent.clear()
                self._major_faults = faults
            key = tuple(local)
            if key not in recent:
                if len(recent) >= _RECENT_SINGLETON_ROWS:
                    recent.clear()
                self._advise_rows(local, _WILLNEED)
                cold_rows = key
        bufs = [
            None if view is None else np.empty((flat.size, view.shape[1]), view.dtype)
            for view in self._segments[0][2:]
        ]
        for head, (seg, row) in enumerate(zip(self._segments, local)):
            for buf, view in zip(bufs, seg[2:]):
                if buf is not None:
                    buf[head] = view[row]
        if cold_rows is not None:
            self._recent_singleton_rows.add(cold_rows)
        return bufs

    def prefetch(self, indices: mx.array):
        if not self._segments:
            raise RuntimeError("MemmapPLEEmbedding is closed")
        mx.eval(indices)
        flat = np.asarray(indices, dtype=np.int64).reshape(-1)
        if not flat.size:
            return (indices.shape, None, None, ())
        if indices.shape == (1, 1, len(self._segments)):
            bufs = self._gather_singleton(flat)
            if bufs is not None:
                return (indices.shape, bufs, None, ())
        uniq, inv = np.unique(flat, return_inverse=True)
        if uniq[0] < 0 or uniq[-1] >= self.total_rows:
            raise IndexError("PLE row index out of bounds")
        bufs = [
            None if v is None else np.empty((uniq.size, v.shape[1]), dtype=v.dtype)
            for v in self._segments[0][2:]
        ]
        tasks = []
        for seg in self._segments:
            lo = int(np.searchsorted(uniq, seg.row_start, side="left"))
            hi = int(np.searchsorted(uniq, seg.row_end, side="left"))
            if lo == hi:
                continue
            local = uniq[lo:hi] - seg.row_start
            count = hi - lo
            step = (
                max(32, min(_GATHER_CHUNK_ROWS, (count + 3) // 4))
                if count > 32
                else count
            )
            for s in range(lo, hi, step):
                e = min(hi, s + step)
                sub = local[s - lo : e - lo]
                for buf, view in zip(bufs, seg[2:]):
                    if buf is not None:
                        tasks.append((buf, view, s, e, sub))
        if uniq.size > _GATHER_MIN_ROWS and len(tasks) > 1:
            pool = self._get_pool()
            futures: tuple[Future[None], ...] = tuple(
                pool.submit(_copy_slice, *t) for t in tasks
            )
        else:
            for t in tasks:
                _copy_slice(*t)
            futures = ()
        return (indices.shape, bufs, inv, futures)

    def finish_prefetch(self, handle) -> mx.array:
        shape, bufs, inv, futures = handle
        for fut in futures:
            fut.result()
        if bufs is None:
            return mx.zeros((*shape, self.dims), dtype=self._output_dtype)
        w_mx, s_mx, b_mx = [None if x is None else _to_mx(x) for x in bufs]
        assert w_mx is not None
        rows = w_mx
        if self._quantized:
            assert s_mx is not None
            rows = mx.dequantize(
                w_mx, s_mx, b_mx, self.group_size, self.bits, mode=self.mode
            )
        if inv is not None:
            rows = rows[mx.array(inv.astype(np.uint32))]
        return rows.reshape(*shape, self.dims)

    def __call__(self, indices: mx.array) -> mx.array:
        return self.finish_prefetch(self.prefetch(indices))

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self._segments.clear()
        self._row_advice.clear()
        self._recent_singleton_rows.clear()
        for mm in self._mmaps.values():
            if mm is not None:
                mm._mmap.close()
        self._mmaps.clear()


def close_memmap_ple(model):
    for layer in model.layers:
        if layer.ple is not None:
            table = layer.ple.ple_embedding.ngram_embedding
            if isinstance(table, MemmapPLEEmbedding):
                table.close()


def _read_tensors(root: Path):
    idx = root / "model.safetensors.index.json"
    if idx.exists():
        wmap = json.loads(idx.read_text())["weight_map"]
        files = sorted({root / v for k, v in wmap.items() if "ngram_embedding" in k})
    else:
        files = sorted(root.glob("model*.safetensors"))
    p_blobs = root.parent.parent / "blobs"
    blobs = p_blobs.resolve() if root.parent.name == "snapshots" else None
    tensors = {}
    for src in files:
        path = src.resolve()
        if not path.is_relative_to(root) and not (blobs and path.is_relative_to(blobs)):
            raise ValueError("PLE source path escapes model repository")
        fsize = path.stat().st_size
        with path.open("rb") as f:
            raw = f.read(8)
            hsize = int.from_bytes(raw, "little")
            if len(raw) != 8 or not 0 < hsize <= min(fsize - 8, 64 * 1024**2):
                raise ValueError("invalid safetensors header size")
            header = json.loads(f.read(hsize))
        for key, info in header.items():
            if "ngram_embedding" not in key or any(
                p in key.split(".") for p in ("visual", "vision_tower", "mtp")
            ):
                continue
            if key.startswith("model.language_model"):
                key = key.replace("model.language_model", "language_model.model", 1)
            elif not key.startswith("language_model."):
                key = "language_model." + key
            shape, dt = info["shape"], np.dtype(_DTYPES[info["dtype"]])
            s, e = info["data_offsets"]
            bad = (
                len(shape) != 2
                or any(type(n) is not int or n <= 0 for n in shape)
                or not 0 <= s <= e
                or 8 + hsize + e > fsize
                or e - s != math.prod(shape) * dt.itemsize
            )
            if bad or key in tensors:
                raise ValueError("invalid or duplicate PLE safetensors entry")
            tensors[key] = path, 8 + hsize + s, shape, dt, e - s
    return tensors


def install_memmap_ple(model, weights: dict, model_path: str | Path) -> dict:
    layers = [(i, x.ple.ple_embedding) for i, x in enumerate(model.layers) if x.ple]
    if not layers:
        return weights
    root = Path(model_path).resolve()
    tensors = _read_tensors(root)
    cfg_path = root / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    mode = (cfg.get("quantization") or {}).get("mode")
    weights, total = dict(weights), 0
    try:
        for i, emb in layers:
            base = f"language_model.model.layers.{i}.ple.ple_embedding."
            pfx, tbl = base + "ngram_embedding", emb.ngram_embedding
            if f"{pfx}.0.weight" in tensors:
                offs = emb.ngram_heads_offsets.tolist()
                szs = emb.ngram_heads_vocab_sizes.tolist()
                ranges = [
                    (f"{pfx}.{h}", o, o + n) for h, (o, n) in enumerate(zip(offs, szs))
                ]
            else:
                stem = "shards." if f"{pfx}.shards.0.weight" in tensors else "shard_"
                r = tbl.rows_per_shard
                ranges = [
                    (f"{pfx}.{stem}{s}", s * r, (s + 1) * r)
                    for s in range(len(tbl.shards))
                ]
            dims = tbl.shards[0].weight.shape[1]
            emb.ngram_embedding = rep = MemmapPLEEmbedding(tensors, ranges, dims, mode)
            total += rep.offloaded_bytes
            weights = {k: v for k, v in weights.items() if not k.startswith(pfx + ".")}
            for name in _PLE_META:
                weights.setdefault(base + name, getattr(emb, name))
    except Exception:
        close_memmap_ple(model)
        raise
    model._ple_offload_bytes, model._ple_offload_layers = total, len(layers)
    return weights


def log_ple_offload_memory(model, active_before: int) -> None:
    saved = getattr(model, "_ple_offload_bytes", 0)
    if saved:
        active_after = mx.get_active_memory()
        logger.info(
            "SSD mode: %.1f GB of embedding tables stay on SSD (%d layers)",
            saved / 1024**3,
            model._ple_offload_layers,
        )
        logger.debug(
            f"PLE resident memory saved: {saved / 1024**2:.2f} MiB ({saved} bytes), "
            f"{model._ple_offload_layers} layers; active before/after: "
            f"{active_before} -> {active_after} (delta {active_after - active_before:+d} bytes)"
        )
    else:
        logger.warning(
            "SSD mode (--ssd-offload) was requested, but no embedding tables "
            "were kept on SSD; the model is loaded fully into memory."
        )
