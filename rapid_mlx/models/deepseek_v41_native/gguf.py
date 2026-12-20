"""Read local little-endian GGUF v3 shards without paging in tensor data."""

from __future__ import annotations

import math
import mmap
import struct
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rapid_mlx.runtime import ubc_evict

# GGML type ID -> (name, elements per block, bytes per block).
_TYPES = {
    0: ("F32", 1, 4),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    22: ("IQ2_S", 256, 82),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}
_SCALARS = dict(enumerate("BbHhIif?")) | {10: "Q", 11: "q", 12: "d"}


@dataclass(frozen=True)
class Tensor:
    type: str
    dims: tuple[int, ...]  # GGML order, innermost first
    row_bytes: int
    _mapping: mmap.mmap
    _offset: int

    def view(self, row_start=0, row_count=None) -> memoryview:
        """Export packed bytes. Release the view before closing the GGUF."""
        rows = math.prod(self.dims[1:])
        row_end = rows if row_count is None else row_start + row_count
        if not 0 <= row_start <= row_end <= rows:
            raise IndexError("GGUF row range outside tensor")
        return memoryview(self._mapping)[
            self._offset + row_start * self.row_bytes : self._offset
            + row_end * self.row_bytes
        ]


def release_pages(tensor: Tensor) -> None:
    """Release fully contained file pages after the tensor bytes are copied.

    On macOS, msync(MS_INVALIDATE) evicts the pages from the unified buffer
    cache. Otherwise, try MADV_DONTNEED as an advisory fallback. The mapping
    stays open so later readers can fault the file pages back in.
    """
    page = mmap.PAGESIZE
    size = math.prod(tensor.dims[1:]) * tensor.row_bytes
    start = -(-tensor._offset // page) * page
    end = (tensor._offset + size) // page * page
    if end <= start:
        return

    mapping = tensor._mapping
    length = end - start
    with suppress(Exception):
        libc = ubc_evict._get_libc()  # Darwin only.
        if libc is not None:
            # Read-only mmap needs a read-only buffer export. Keep only the address.
            addr = np.frombuffer(mapping, dtype=np.uint8, count=1).ctypes.data
            if libc.msync(addr + start, length, ubc_evict._MS_INVALIDATE) == 0:
                return

    with suppress(Exception):
        mapping.madvise(mmap.MADV_DONTNEED, start, length)


class _Header:
    def __init__(self, mapping):
        self.mapping = mapping
        self.pos = 0

    def read(self, size):
        start = self.pos
        self.pos += size
        if self.pos > len(self.mapping):
            raise ValueError("truncated GGUF header")
        return self.mapping[start : self.pos]

    def scalar(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self):
        return self.read(self.scalar("Q")).decode("utf-8")

    def value(self, kind):
        if kind in _SCALARS:
            return self.scalar(_SCALARS[kind])
        if kind == 8:
            return self.string()
        if kind == 9:
            element, count = self.scalar("I"), self.scalar("Q")
            if element == 9:
                raise ValueError("nested GGUF metadata arrays are unsupported")
            return [self.value(element) for _ in range(count)]
        raise ValueError(f"unknown GGUF metadata type {kind}")


def _read_shard(mapping):
    header = _Header(mapping)
    if header.read(4) != b"GGUF" or header.scalar("I") != 3:
        raise ValueError("expected a little-endian GGUF v3 file")
    n_tensors, n_keys = header.scalar("Q"), header.scalar("Q")
    metadata = {}
    for _ in range(n_keys):
        key = header.string()
        if key in metadata:
            raise ValueError(f"duplicate GGUF metadata key {key}")
        metadata[key] = header.value(header.scalar("I"))

    alignment = metadata.get("general.alignment", 32)
    if type(alignment) is not int or alignment < 1 or alignment % 8:
        raise ValueError(f"invalid GGUF alignment {alignment}")
    entries = []
    for _ in range(n_tensors):
        name, ndim = header.string(), header.scalar("I")
        if not 1 <= ndim <= 4:
            raise ValueError(f"{name}: invalid GGUF tensor rank {ndim}")
        dims = tuple(header.scalar("Q") for _ in range(ndim))
        type_id, offset = header.scalar("I"), header.scalar("Q")
        if type_id not in _TYPES:
            raise ValueError(f"{name}: unsupported GGML type {type_id}")
        kind, block_size, block_bytes = _TYPES[type_id]
        if not all(dims) or dims[0] % block_size or offset % alignment:
            raise ValueError(f"{name}: invalid GGUF dimensions or offset")
        row_bytes = dims[0] // block_size * block_bytes
        entries.append((offset, name, kind, dims, row_bytes))

    origin = (header.pos + alignment - 1) // alignment * alignment
    tensors = {}
    end = origin
    for offset, name, kind, dims, row_bytes in sorted(entries):
        start = origin + offset
        if name in tensors:
            raise ValueError(f"duplicate GGUF tensor {name}")
        if start < end:
            raise ValueError(f"{name}: overlapping GGUF tensors")
        end = start + math.prod(dims[1:]) * row_bytes
        if end > len(mapping):
            raise ValueError(f"{name}: truncated GGUF tensor")
        tensors[name] = Tensor(kind, dims, row_bytes, mapping, start)
    return metadata, tensors


@contextmanager
def open_gguf(directory):
    """Yield (metadata, tensors) for a complete set of shards in a directory."""
    paths = sorted(Path(directory).glob("*.gguf"))
    if not paths:
        raise ValueError(f"no GGUF shards in {directory}")
    with open_gguf_shards(paths) as checkpoint:
        yield checkpoint


@contextmanager
def open_gguf_shards(paths):
    """Map exactly the ordered shard paths selected by the product contract."""
    if not paths:
        raise ValueError("no GGUF shards selected")
    with ExitStack() as stack:
        tensors, metadata, splits, totals = {}, {}, set(), set()
        for path in paths:
            with path.open("rb") as file:
                mapping = stack.enter_context(
                    mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
                )
            try:
                shard_meta, shard_tensors = _read_shard(mapping)
                split = shard_meta.get("split.no", 0)
                if shard_meta.get("split.count", 1) != len(paths) or split in splits:
                    raise ValueError("incomplete or duplicate GGUF shards")
                splits.add(split)
                if "split.tensors.count" in shard_meta:
                    totals.add(shard_meta["split.tensors.count"])
                for key, value in shard_meta.items():
                    # Per-shard bookkeeping, not model configuration.
                    if key.startswith(("split.", "unsloth.reflink_pad")):
                        continue
                    if key in metadata and metadata[key] != value:
                        raise ValueError(f"conflicting GGUF metadata {key}")
                    metadata[key] = value
                duplicates = tensors.keys() & shard_tensors.keys()
                if duplicates:
                    raise ValueError(f"duplicate GGUF tensors: {sorted(duplicates)}")
                tensors.update(shard_tensors)
            except ValueError as exc:
                raise ValueError(f"{path.name}: {exc}") from exc
        if splits != set(range(len(paths))) or (totals and totals != {len(tensors)}):
            raise ValueError("GGUF shard indices or total tensor count do not match")
        yield metadata, tensors
