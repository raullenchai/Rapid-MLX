# SPDX-License-Identifier: Apache-2.0
"""Best-effort disk tier for evicted text prefix-cache entries."""

from __future__ import annotations

import contextlib
import copy
import fcntl
import json
import logging
import os
import shutil
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from . import disk_caches
from .cache.protocol import validate_committed_index_data
from .hybrid_state_checkpoints import (
    StateCheckpoints,
    attach_checkpoints,
    collect_checkpoints,
)
from .memory_cache import (
    _PERSIST_ENTRY_OVERHEAD_BYTES,
    _TOKENS_FORMAT_VERSION_IN_INDEX,
    TIER_SUFFIX,
    MemoryCacheConfig,
    _attach_checkpoints_sidecar,
    _cache_classes_compatible,
    _CacheEntry,
    _checkpoints_sidecar_path,
    _flatten_state,
    _free_disk_bytes,
    _get_available_memory,
    _load_persisted_entry,
    _load_prompt_cache_compat,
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
# mlx-vlm's default for its disk tier.
_DEFAULT_CAP_BYTES = 20 << 30
_ENTRY_FILE = "entry_0.safetensors"
_TOKENS_FILE = "entry_0_tokens.bin"
_INDEX_FILE = "index.json"


class _Spill(NamedTuple):
    path: Path
    size: int
    non_trimmable: bool
    failed_rewinds: frozenset[int] = frozenset()
    # Bytes a restore allocates: this entry and every entry it continues.
    payload: int = 0
    # Tokens of the entry whose key/value arrays this one continues.
    base: tuple[int, ...] | None = None
    # Checkpoints that can be read from this entry and those it continues.
    positions: frozenset[int] = frozenset()


def _kv_layers(cache, length):
    """Where the plain layers that hold one position per token are.

    ``(i, None)`` is ``cache[i]``, and ``(i, j)`` a member of a ``CacheList``.
    """
    from mlx_lm.models.cache import CacheList, KVCache

    slots = []
    for i, layer in enumerate(cache):
        if isinstance(layer, CacheList):
            slots += [((i, j), part) for j, part in enumerate(layer.caches)]
        else:
            slots.append(((i, None), layer))
    return [
        slot
        for slot, layer in slots
        if type(layer) is KVCache and layer.offset == length
    ]


def _at(cache, slot):
    i, j = slot
    return cache[i] if j is None else cache[i].caches[j]


def _after(cache, layers, start, positions):
    """``cache`` without what an entry of its first ``start`` tokens holds.

    That is those positions of ``layers``, and the checkpoints at ``positions``.
    """
    from mlx_lm.models.cache import KVCache

    out = [copy.copy(layer) for layer in cache]
    for i, j in layers:
        tail = KVCache()
        tail.state = tuple(a[..., start:, :] for a in _at(cache, (i, j)).state)
        if j is None:
            out[i] = tail
        else:
            parts = list(out[i].caches)
            parts[j] = tail
            out[i].caches = tuple(parts)
    holders = collect_checkpoints(cache)
    _attach(out, holders, _positions(holders) - positions, None)
    return out


def _positions(holders):
    return frozenset(p for holder in holders if holder for p in holder.positions)


def _attach(cache, holders, positions, anchor):
    """Give ``cache`` the checkpoints of ``holders`` at ``positions``."""
    kept = [
        holder
        and StateCheckpoints(
            [(p, holder.arrays_at(p)) for p in holder.positions if p in positions],
            anchor_position=anchor,
        )
        for holder in holders
    ]
    attach_checkpoints(cache, kept)


def _tree_bytes(directory) -> int:
    """Size of the files below ``directory``; one that vanishes counts as 0."""
    total = 0
    for root, _, names in os.walk(directory):
        for name in names:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, name)).st_size
    return total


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
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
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
            # What models that are not running left on disk counts, and goes
            # before anything the model in use has written.
            self._others = self._other_models()
            self.cap = self._capacity(config.disk_gb)
            self._scan()
        except BaseException:
            self._owner.close()
            raise

    def _capacity(self, disk_gb):
        if disk_gb is not None:
            numerator, denominator = disk_gb.as_integer_ratio()
            return (numerator << 30) // denominator
        free = _free_disk_bytes(str(self.directory))
        if free is None:
            return _DEFAULT_CAP_BYTES
        # Half of what the cache could use, as oMLX's "auto" (Apache-2.0).
        used = _tree_bytes(self.directory) + sum(n for _, n in self._others)
        return min(_DEFAULT_CAP_BYTES, (free + used) // 2)

    def _other_models(self):
        """``(directory, bytes)`` of the other models, oldest writes first."""
        if not self.directory.name.endswith(TIER_SUFFIX):
            return []
        found = [
            path
            for path in self.directory.parent.glob(f"*{TIER_SUFFIX}")
            if path != self.directory and path.is_dir() and not path.is_symlink()
        ]
        found.sort(key=lambda path: path.stat().st_mtime_ns)
        return [(path, _tree_bytes(path)) for path in found]

    def _drop_other_model(self, path):
        """Delete what another model wrote, unless a server is using it."""
        try:
            with (path / ".owner").open("a") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.delete([*path.glob("*.entry"), *path.glob(".spill-*")])
        except OSError as exc:
            logger.debug("[prefix_cache_disk] kept %s: %s", path, exc)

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
                base = row.get("base_tokens", 0)
                self._index[key] = _Spill(
                    path,
                    size,
                    row.get("non_trimmable", False),
                    base=key[:base] if base else None,
                    positions=frozenset(row.get("checkpoint_positions", ())),
                )
                self._bytes += size
            except Exception as exc:
                self.restore_failures += 1
                logger.debug("[prefix_cache_disk] startup rejected %s: %s", path, exc)
                self.delete([path])
        for key in sorted(self._index, key=len):
            record = self._index.get(key)
            if record is None:
                continue
            payload = record.size
            if record.base is not None:
                if record.base not in self._index:
                    self.delete(self.forget(key))
                    continue
                payload += self._index[record.base].payload
            self._index[key] = record._replace(payload=payload)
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
                    # Spills hold full-precision tensors, so the size of the
                    # files is what a restore allocates before admission.
                    or record.payload > max_memory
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
            return self._detach(key)

    def _detach(self, key):
        """Take ``key`` and every entry that continues it out of the index.

        Caller must hold ``self._lock``. Returns the paths to delete.
        """
        record = self._index.pop(key, None)
        if record is None:
            return []
        self._bytes -= record.size
        paths = [record.path]
        for child in [k for k, r in self._index.items() if r.base == key]:
            paths += self._detach(child)
        return paths

    def drop_queued(self) -> None:
        """Release queued arrays immediately, allowing the active write to finish."""
        with self._lock:
            self.spill_drops += len(self._queue)
            for entry in self._queue:
                del self._pending[entry.tokens]
            self._queue.clear()

    def flush(self, timeout: float) -> bool:
        """Finish queued writes, so the arrays they hold are released.

        Ported from mlx-vlm's ``DiskBlockStore.flush`` (MIT), which does this
        before admitting a prompt. Bounded, since a stalled disk must not stop
        generation. Returns whether the queue is empty.
        """
        with self._idle:
            return self._idle.wait_for(
                lambda: self._closed or not (self._queue or self._writing), timeout
            )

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

    def _make_room(self, incoming, *, free_needed=0, keep=None):
        # Another server may have written since: the space is shared.
        self._others = self._other_models()
        droppable = [path for path, _ in self._others]
        while True:
            free = _free_disk_bytes(str(self.directory)) if free_needed else None
            with self._lock:
                if self._closed:
                    return False
                others = sum(size for _, size in self._others)
                if self._bytes + others + incoming <= self.cap and (
                    free is None or free >= free_needed
                ):
                    return True
                if disk_caches.disabled():
                    return False
            if droppable:
                self._drop_other_model(droppable.pop(0))
                self._others = self._other_models()
                continue
            if others + incoming > self.cap:
                # Held by servers that are running; giving up our own entries
                # would not make enough room.
                return False
            with self._lock:
                if self._closed or not self._index:
                    return False
                # A restore starts at the first entry of a chain, so a chain is
                # evicted from its end (oMLX's ``lru_leaf``, Apache-2.0).
                continued = {r.base for r in self._index.values()} | {keep}
                key = next((k for k in self._index if k not in continued), None)
                if key is None:
                    return False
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
                with self._machine_lock():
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
                self._idle.notify_all()

    @contextlib.contextmanager
    def _machine_lock(self):
        """Let one server at a time check the free space and write."""
        with (self.directory.parent / ".tier.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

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
        # Quantized layers are written at full precision, and all of it is
        # computed even when only the end is kept. The arrays are still lazy
        # here, so refusing costs nothing; losing a spill only costs a later
        # prefill, while running out of memory costs the server.
        if cache is not entry.cache:
            expanded = _persist_entry_disk_bytes(cache, len(key))
            if expanded - _PERSIST_ENTRY_OVERHEAD_BYTES > _expansion_headroom():
                logger.debug(
                    "[prefix_cache_disk] spill skipped: expanding needs %d bytes",
                    expanded,
                )
                return False
        base, layers = self._base_for(key, cache)
        holders = collect_checkpoints(cache)
        positions = _positions(holders)
        earlier: frozenset[int] = frozenset()
        if base:
            with self._lock:
                record = self._index.get(base)
            if record is None:
                return False
            earlier = record.positions & positions
            cache = _after(cache, layers, len(base), earlier)
        estimate = _persist_entry_disk_bytes(cache, len(key))
        payload = estimate - _PERSIST_ENTRY_OVERHEAD_BYTES
        if (
            payload > self.cap
            or not self._make_room(
                payload, free_needed=minimum + estimate if minimum else 0, keep=base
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
            if not checkpoints:
                positions = earlier
            row["checkpoint_positions"] = sorted(positions)
            if base:
                row["base_tokens"] = len(base)
                row["checkpoint_anchor"] = next(
                    (h.anchor_position for h in holders if h), None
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
            if size > self.cap or not self._make_room(
                size, free_needed=minimum, keep=base
            ):
                return False
            destination = self.directory / f"{uuid}.entry"
            with self._lock:
                if self._pending.get(key) is not entry or not self._eligible(entry):
                    return False
                if base and base not in self._index:
                    return False
                path.rename(destination)
                self._index[key] = _Spill(
                    destination,
                    size,
                    entry.non_trimmable,
                    payload=size + (self._index[base].payload if base else 0),
                    base=base,
                    positions=positions,
                )
                self._bytes += size
                self.spills += 1
            return True

    def _base_for(self, key, cache):
        """Longest entry on disk that ``key`` continues, and the layers shared.

        Only what comes after it is written, as mlx-vlm's ``store_kv_blocks``
        (MIT) writes only blocks that are not on disk yet: each turn of a
        conversation repeats all the earlier ones.
        """
        layers = _kv_layers(cache, len(key))
        if not layers:
            return None, []
        with self._lock:
            bases = [k for k in self._index if len(k) < len(key) and key[: len(k)] == k]
        return max(bases, key=len, default=None), layers

    def _chain(self, key, record):
        """``(length, record)`` from the first entry of the chain to ``key``."""
        chain = [(len(key), record)]
        with self._lock:
            while record.base is not None:
                key, record = record.base, self._index[record.base]
                chain.append((len(key), record))
        return chain[::-1]

    def _join(self, chain, cache):
        """Put the key/value arrays of the earlier entries before ``cache``'s."""
        import mlx.core as mx

        start = chain[-2][0] if len(chain) > 1 else 0
        length = chain[-1][0]
        layers = _kv_layers(cache, length - start) if start else []
        parts = {slot: [_at(cache, slot).state] for slot in layers}
        for n in range(len(chain) - 2, -1, -1):
            path = str(chain[n][1].path / _ENTRY_FILE)
            if not _safetensors_is_complete(path):
                raise ValueError("incomplete base of a spilled entry")
            earlier = _load_prompt_cache_compat(path)
            for slot in layers:
                parts[slot].append(_at(earlier, slot).state)
            del earlier
        for slot in layers:
            layer = _at(cache, slot)
            joined = tuple(
                mx.concatenate(arrays[::-1], axis=2)
                for arrays in zip(*parts.pop(slot), strict=True)
            )
            layer.state = joined
            # One layer at a time, so the pieces of the others are not in
            # memory beside the result.
            mx.eval(joined)
            if layer.offset != length:
                raise ValueError("spilled entries do not join up")
        return cache

    @staticmethod
    def _join_checkpoints(chain, cache, row):
        """Give ``cache`` its checkpoints, wherever in the chain they are."""
        found: list[dict] = [{} for _ in cache]
        for length, record in chain:
            path = _checkpoints_sidecar_path(str(record.path / _ENTRY_FILE))
            if not os.path.exists(path):
                continue
            scratch = [copy.copy(layer) for layer in cache]
            _attach_checkpoints_sidecar(path, scratch, length)
            for items, holder in zip(found, collect_checkpoints(scratch), strict=True):
                if holder:
                    items.update((p, holder.arrays_at(p)) for p in holder.positions)
        holders = [
            StateCheckpoints(items.items()) if items else None for items in found
        ]
        _attach(
            cache,
            holders,
            frozenset(row["checkpoint_positions"]),
            row["checkpoint_anchor"],
        )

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
            chain = self._chain(key, record)
            cache = _load_persisted_entry(
                path,
                len(key),
                row.get("checkpoints") and record.base is None,
                join=lambda cache: self._join(chain, cache),
            )
            if record.base is not None:
                self._join_checkpoints(chain, cache, row)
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
            paths = self._detach(key)
            self.restore_failures += 1
        logger.debug("[prefix_cache_disk] restore rejected %s: %s", record.path, exc)
        self.delete(paths)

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
