# SPDX-License-Identifier: Apache-2.0
"""Best-effort disk tier for evicted text prefix-cache entries."""

from __future__ import annotations

import fcntl
import json
import logging
import shutil
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from . import disk_caches
from .cache.protocol import validate_committed_index_data
from .memory_cache import (
    _PERSIST_ENTRY_OVERHEAD_BYTES,
    _TOKENS_FORMAT_VERSION_IN_INDEX,
    MemoryCacheConfig,
    _cache_classes_compatible,
    _CacheEntry,
    _flatten_state,
    _free_disk_bytes,
    _get_available_memory,
    _load_persisted_entry,
    _persist_entry_disk_bytes,
    _persistable_cache,
    _read_tokens_bin,
    _resolve_persist_min_free_disk_bytes,
    _safetensors_cache_classes,
    _safetensors_is_complete,
    _write_persisted_entry,
)

logger = logging.getLogger(__name__)
_MIN_TOKENS = 2048
# Left free for generation while a spill expands a quantized entry.
_EXPANSION_RESERVE_BYTES = 1 << 30
_ENTRY_FILE = "entry_0.safetensors"
_TOKENS_FILE = "entry_0_tokens.bin"
_INDEX_FILE = "index.json"


class _Spill(NamedTuple):
    path: Path
    size: int
    non_trimmable: bool
    failed_rewinds: frozenset[int] = frozenset()


def _expansion_headroom() -> int:
    """Bytes a spill may allocate without crowding out the model."""
    import mlx.core as mx

    headroom = _get_available_memory()
    # A CPU device reports no working-set limit; system memory still applies.
    limit = mx.device_info().get("max_recommended_working_set_size")
    if limit is not None:
        headroom = min(headroom, int(limit) - mx.get_active_memory())
    return headroom - _EXPANSION_RESERVE_BYTES


class PrefixCacheDiskTier:
    def __init__(self, directory, config: MemoryCacheConfig):
        self.directory = Path(directory)
        self.config = config
        numerator, denominator = config.disk_gb.as_integer_ratio()
        self.cap = (numerator << 30) // denominator
        self._lock = threading.Lock()
        self._index: dict[tuple[int, ...], _Spill] = {}
        self._pending: dict[tuple[int, ...], _CacheEntry] = {}
        self._bytes = 0
        self.spills = self.spill_drops = self.restores = self.restore_failures = 0
        self._queue: deque[_CacheEntry] = deque()
        self._writing = False
        self._worker: threading.Thread | None = None
        self._closed = False
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.directory.chmod(0o700)
        # A second server for the same model must not race quota enforcement.
        self._owner = (self.directory / ".owner").open("a")
        try:
            fcntl.flock(self._owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._scan()
        except BaseException:
            self._owner.close()
            raise

    def close(self) -> None:
        """Cancel unpublished spills and release ownership without waiting on I/O."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pending.clear()
            self._queue.clear()
            self._index.clear()
            self._bytes = 0
            self._owner.close()

    def _read(self, path):
        index = json.loads((path / _INDEX_FILE).read_text())
        if index.get("model") != self.directory.name:
            return None
        valid, reason, count, _ = validate_committed_index_data(index)
        if (
            not valid
            or count != 1
            or index["version"] != _TOKENS_FORMAT_VERSION_IN_INDEX
        ):
            raise ValueError(f"invalid spill index: {reason}")
        save_uuid = index.get("save_uuid")
        if not isinstance(save_uuid, str) or not save_uuid:
            raise ValueError("missing spill save UUID")
        row = index["entries"][0]
        tokens, reason = _read_tokens_bin(
            str(path / _TOKENS_FILE), row["num_tokens"], save_uuid
        )
        if tokens is None or row["index"] != 0:
            raise ValueError(f"invalid spill tokens: {reason}")
        return tuple(tokens), row

    def _scan(self):
        paths = sorted(
            self.directory.glob("*.entry"), key=lambda p: p.lstat().st_mtime_ns
        )
        self.delete(self.directory.glob(".spill-*"))
        for path in paths:
            if disk_caches.disabled():
                return
            try:
                if not path.is_dir() or path.is_symlink():
                    raise ValueError("spill path is not an entry directory")
                result = self._read(path)
                if result is None:
                    continue
                key, row = result
                size = sum(file.stat().st_size for file in path.iterdir())
                self.delete(self.forget(key))
                self._index[key] = _Spill(path, size, row.get("non_trimmable", False))
                self._bytes += size
            except Exception as exc:
                self.restore_failures += 1
                logger.debug("[prefix_cache_disk] startup rejected %s: %s", path, exc)
                self.delete([path])
        self._make_room(0)

    def match(self, tokens, matched, max_memory):
        """Best spill and its reusable prefix length within ``max_memory``."""
        minimum = max(_MIN_TOKENS, matched + 1)
        if minimum > len(tokens):
            return None
        with self._lock:
            best = None
            best_length = matched
            for key, record in self._index.items():
                limit = min(len(key), len(tokens))
                if (
                    limit < max(minimum, best_length)
                    # Spills hold full-precision tensors, so the file size is
                    # what a restore allocates before the entry is admitted.
                    or record.size > max_memory
                    or key[0] != tokens[0]
                    or key[matched] != tokens[matched]
                ):
                    continue
                if len(key) == limit and tokens[:limit] == key:
                    if limit == len(tokens) and record.non_trimmable:
                        continue
                    # A prefix that needs no rewind wins a tie.
                    reusable = limit
                else:
                    low = max(minimum, best_length + 1)
                    if record.non_trimmable or low > limit or key[:low] != tokens[:low]:
                        continue
                    # Bisect using slice equality so token comparisons run in C.
                    high = limit
                    while low < high:
                        mid = (low + high + 1) // 2
                        if key[low:mid] == tokens[low:mid]:
                            low = mid
                        else:
                            high = mid - 1
                    reusable = low
                    if reusable in record.failed_rewinds:
                        continue
                best = (key, record, reusable)
                best_length = reusable
            return best

    def note_failed_rewind(self, key, record, reusable):
        """Skip this rewind on later lookups while keeping trim-free reuse."""
        with self._lock:
            if self._index.get(key) is record:
                self._index[key] = record._replace(
                    failed_rewinds=record.failed_rewinds | {reusable}
                )

    def contains(self, key, record):
        with self._lock:
            return self._index.get(key) is record

    def forget(self, key=None):
        """Detach committed and queued entries before deleting files."""
        with self._lock:
            if key is None:
                records = list(self._index.values())
                self._index.clear()
                self._pending.clear()
                self._queue.clear()
                self._bytes = 0
                return [record.path for record in records]
            if self._pending.pop(key, None) is not None:
                self._queue = deque(
                    entry for entry in self._queue if entry.tokens != key
                )
            record = self._index.pop(key, None)
            if record is None:
                return []
            self._bytes -= record.size
            return [record.path]

    def drop_queued(self) -> None:
        """Release queued arrays immediately, allowing the active write to finish."""
        with self._lock:
            self.spill_drops += len(self._queue)
            for entry in self._queue:
                del self._pending[entry.tokens]
            self._queue.clear()

    @staticmethod
    def delete(paths):
        if not disk_caches.disabled():
            for path in paths:
                try:
                    if path.is_symlink() or not path.is_dir():
                        path.unlink(missing_ok=True)
                        continue
                    if path.suffix == ".entry":
                        # One rename takes the entry out of every later scan,
                        # even if removing its files is interrupted or fails.
                        path = path.rename(path.with_name(f".spill-{path.name}"))
                    shutil.rmtree(path)
                except OSError as exc:
                    logger.warning("[prefix_cache_disk] deletion failed: %s", exc)

    def _make_room(self, incoming, *, free_needed=0):
        while True:
            free = _free_disk_bytes(str(self.directory)) if free_needed else None
            with self._lock:
                if self._closed:
                    return False
                if self._bytes + incoming <= self.cap and (
                    free is None or free >= free_needed
                ):
                    return True
                if not self._index or disk_caches.disabled():
                    return False
                key = next(iter(self._index))
                record = self._index[key]
                # Retire the entry before releasing the lock. Only the private
                # discard path may be touched by the worker after close().
                discarded = self.directory / f".spill-discard-{record.path.stem}"
                try:
                    record.path.rename(discarded)
                except FileNotFoundError:
                    pass  # A restore or explicit invalidation already removed it.
                del self._index[key]
                self._bytes -= record.size
            self.delete([discarded])

    @staticmethod
    def _eligible(entry):
        return (
            entry.cache_persist
            and len(entry.tokens) >= _MIN_TOKENS
            and not disk_caches.disabled()
        )

    def prepare(self, entry):
        if self._closed or not self._eligible(entry):
            return
        # Lazy MLX graphs must be submitted on their originating model thread.
        # The spill worker can wait for submitted arrays and serialize them.
        import mlx.core as mx

        try:
            arrays = [arr for arr, _ in entry.shared_arrays]
            for layer in entry.cache:
                state = (
                    getattr(layer, "keys", None),
                    getattr(layer, "values", None),
                    getattr(layer, "state", None),
                )
                arrays.extend(_flatten_state(state))
            mx.async_eval(*(arr for arr in arrays if isinstance(arr, mx.array)))
        except Exception as exc:
            logger.debug("[prefix_cache_disk] could not prepare spill arrays: %s", exc)

    def enqueue(self, entry):
        if not self._eligible(entry):
            return
        with self._lock:
            if (
                self._closed
                or entry.tokens in self._index
                or entry.tokens in self._pending
            ):
                return
            if len(self._queue) + self._writing >= 2:
                self.spill_drops += 1
                return
            self._pending[entry.tokens] = entry
            self._queue.append(entry)
            if self._worker is None:
                # Native serialization can outlast shutdown. A daemon may
                # finish staging but cannot publish after ownership is released.
                self._worker = threading.Thread(
                    target=self._run, daemon=True, name="prefix-spill"
                )
                try:
                    self._worker.start()
                except RuntimeError:
                    self._worker = None
                    self._queue.pop()
                    del self._pending[entry.tokens]
                    self.spill_drops += 1

    def _run(self):
        while True:
            with self._lock:
                if not self._queue:
                    self._worker = None
                    return
                entry = self._queue.popleft()
                self._writing = True
            try:
                spilled = self._write(entry)
            except Exception as exc:
                spilled = False
                logger.debug("[prefix_cache_disk] spill failed: %s", exc)
            with self._lock:
                if not spilled:
                    self.spill_drops += 1
                if self._pending.get(entry.tokens) is entry:
                    del self._pending[entry.tokens]
                self._writing = False
                del entry

    def _write(self, entry):
        key = entry.tokens
        with self._lock:
            if self._pending.get(key) is not entry or not self._eligible(entry):
                return False
        minimum = _resolve_persist_min_free_disk_bytes()
        # Spills are full precision, so they are never smaller than the entry.
        # Refuse a hopeless one before converting its tensors.
        if entry.memory_bytes > self.cap or (
            minimum
            and _free_disk_bytes(str(self.directory)) < minimum + entry.memory_bytes
        ):
            return False
        cache = _persistable_cache(entry.cache)
        estimate = _persist_entry_disk_bytes(cache, len(key))
        payload = estimate - _PERSIST_ENTRY_OVERHEAD_BYTES
        # Quantized layers are written at full precision. The arrays are still
        # lazy here, so refusing costs nothing; losing a spill only costs a
        # later prefill, while running out of memory costs the server.
        if cache is not entry.cache and payload > _expansion_headroom():
            logger.debug(
                "[prefix_cache_disk] spill skipped: expanding needs %d bytes", payload
            )
            return False
        if (
            payload > self.cap
            or not self._make_room(
                payload, free_needed=minimum + estimate if minimum else 0
            )
            or disk_caches.disabled()
        ):
            return False
        uuid = uuid4().hex
        with self._lock:
            if self._pending.get(key) is not entry:
                return False
            staging = tempfile.TemporaryDirectory(dir=self.directory, prefix=".spill-")
        with staging as tmp:
            path = Path(tmp)
            checkpoints = _write_persisted_entry(
                str(path / _ENTRY_FILE), str(path / _TOKENS_FILE), cache, key, uuid
            )
            with self._lock:
                if self._pending.get(key) is not entry:
                    return False
            row = dict(
                index=0,
                num_tokens=len(key),
                memory_bytes=entry.memory_bytes,
                cache_types=[type(layer).__name__ for layer in cache],
                message_boundary=entry.message_boundary,
                checkpoints=checkpoints,
                non_trimmable=entry.non_trimmable,
            )
            index = dict(
                version=_TOKENS_FORMAT_VERSION_IN_INDEX,
                save_uuid=uuid,
                model=self.directory.name,
                num_entries=1,
                total_memory_bytes=entry.memory_bytes,
                entries=[row],
            )
            (path / _INDEX_FILE).write_text(json.dumps(index))
            if not _safetensors_is_complete(str(path / _ENTRY_FILE)) or self._read(
                path
            ) != (key, row):
                return False
            size = sum(file.stat().st_size for file in path.iterdir())
            if size > self.cap or not self._make_room(size, free_needed=minimum):
                return False
            destination = self.directory / f"{uuid}.entry"
            with self._lock:
                if self._pending.get(key) is not entry or not self._eligible(entry):
                    return False
                path.rename(destination)
                self._index[key] = _Spill(destination, size, entry.non_trimmable)
                self._bytes += size
                self.spills += 1
            return True

    def load(self, key, record):
        if disk_caches.disabled():
            return None
        try:
            path = str(record.path / _ENTRY_FILE)
            checked = self._read(record.path)
            if (
                checked is None
                or checked[0] != key
                or not _safetensors_is_complete(path)
            ):
                raise ValueError("spill file does not match its indexed prefix")
            row = checked[1]
            actual = _safetensors_cache_classes(path)
            if (
                actual != row["cache_types"]
                or not _cache_classes_compatible(actual, self.config)[0]
            ):
                raise ValueError("incompatible spill cache classes")
            cache = _load_persisted_entry(path, len(key), row.get("checkpoints"))
            if not cache:
                raise ValueError("empty spill cache")
            return cache, row.get("message_boundary", False)
        except Exception as exc:
            self.reject(key, record, exc)
            return None

    def reject(self, key, record, exc):
        with self._lock:
            if self._index.get(key) is not record:
                return
            del self._index[key]
            self._bytes -= record.size
            self.restore_failures += 1
        logger.debug("[prefix_cache_disk] restore rejected %s: %s", record.path, exc)
        self.delete([record.path])

    def record_restore(self):
        with self._lock:
            self.restores += 1

    def stats(self):
        with self._lock:
            return {
                "disk_spills": self.spills,
                "disk_spill_drops": self.spill_drops,
                "disk_restores": self.restores,
                "disk_restore_failures": self.restore_failures,
                "disk_tier_bytes": self._bytes,
                "disk_tier_entries": len(self._index),
            }
