# SPDX-License-Identifier: Apache-2.0
"""
BatchMambaCache implementation for continuous batching with Mamba models.

mlx-lm's BatchGenerator requires cache objects to have an `extract` method,
but MambaCache (which extends ArraysCache) doesn't have one. This module
provides a BatchMambaCache wrapper that adds batching support.
"""

from typing import Any

import mlx.core as mx

# MUST install the MLX hardware-compat shim BEFORE the `mlx_lm` import below.
# Even though the import is inside a `try`, the body still runs at module
# load time; on success it triggers `mlx_lm/__init__.py` → `mlx_lm.generate`
# → `mx.new_thread_local_stream(...)` capture, which on M5 single-stream
# GPUs would be unusable (#404). The shim is idempotent and a no-op on
# hardware where the original API works.
from .. import _mlx_compat as _mlx_compat

_mlx_compat.install()

# MambaCache was removed in mlx-lm 0.30.6, fall back to ArraysCache
try:
    from mlx_lm.models.cache import MambaCache
except ImportError:
    from mlx_lm.models.cache import ArraysCache as MambaCache


class BatchMambaCache(MambaCache):
    """
    Batch-aware MambaCache for continuous batching.

    This extends MambaCache to support batch operations required by
    mlx-lm's BatchGenerator, specifically the `extract` method.
    """

    def __init__(self, left_padding: list[int] | None = None, size: int = 2):
        """
        Initialize BatchMambaCache.

        Args:
            left_padding: Amount of left padding for each sequence in batch
            size: Number of state arrays (default 2 for Mamba models)
        """
        # Always pass size - ArraysCache requires it, and MambaCache
        # (if it exists) inherits from ArraysCache
        super().__init__(size=size, left_padding=left_padding)
        self._batch_size = len(left_padding) if left_padding else 0

    def extract(self, idx: int) -> MambaCache:
        """
        Extract a single cache from the batch.

        Args:
            idx: Index of the sequence to extract

        Returns:
            A new MambaCache with the extracted state
        """
        size = len(self.cache)
        cache = MambaCache(size=size)
        # Extract the state arrays for this index
        cache.cache = [
            mx.contiguous(c[idx : idx + 1]) if c is not None else None
            for c in self.cache
        ]
        cache.left_padding = None  # Single sequence, no batch padding
        return cache

    @classmethod
    def merge(cls, caches: list[MambaCache]) -> "BatchMambaCache":
        """
        Merge multiple MambaCache objects into a BatchMambaCache.

        Args:
            caches: List of MambaCache objects to merge

        Returns:
            A new BatchMambaCache containing all caches
        """
        if not caches:
            return cls([])

        # Get the structure from the first cache
        batch_size = len(caches)

        # MambaCache stores 2 arrays (size=2 in ArraysCache.__init__)
        merged_cache = cls([0] * batch_size)

        # Merge each array in the cache
        num_arrays = len(caches[0].cache)
        merged_cache.cache = []

        for i in range(num_arrays):
            arrays = [c.cache[i] for c in caches if c.cache[i] is not None]
            if arrays:
                merged_cache.cache.append(mx.concatenate(arrays, axis=0))
            else:
                merged_cache.cache.append(None)

        return merged_cache


# Auto-patch when module is imported
_patched = False


def _keep_padding_out_of_state(cache_type: Any) -> None:
    """Make ``prepare(lengths=...)`` count when a batch starts from nothing.

    ``merge`` marks a batch of new rows as left-padded by zero, and a cache
    with left padding never looks at ``lengths``. The right padding of every
    shorter prompt was then read into its recurrent state as if it were text.
    """
    prepare = cache_type.prepare

    def prepare_lengths(self, *args, **kwargs):
        prepare(self, *args, **kwargs)
        if self.left_padding is not None and mx.max(self.left_padding).item() <= 0:
            self.left_padding = None

    cache_type.prepare = prepare_lengths


def ensure_mamba_support():
    """Ensure recurrent caches batch correctly in mlx-lm's BatchGenerator.

    mlx-lm >= 0.30.6 batches ``ArraysCache`` itself (extract, merge, filter,
    prepare). Replacing the class with ``BatchMambaCache`` broke hybrid models
    (Qwen3.5) that mix ArraysCache + KVCache layers, so only the padding of
    new rows is corrected here.
    """
    global _patched
    if not _patched:
        from mlx_lm.models.cache import ArraysCache

        _keep_padding_out_of_state(ArraysCache)
        _patched = True
