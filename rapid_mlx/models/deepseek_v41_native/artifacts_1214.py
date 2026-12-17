"""Pinned GGUF and tokenizer files for DeepSeek V4.1 Flash 1214."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG

from . import artifacts
from .artifacts import ArtifactFile

logger = logging.getLogger(__name__)

# Hash-verifying a file at least this large takes visibly long; announce it
# at WARNING level so a first start of a multi-hundred-GB selection does not
# look hung behind info-level noise (#6222).
_VERIFY_WARN_BYTES = 1 << 30  # 1 GiB


@dataclass(frozen=True)
class ArtifactComponent:
    repo: str
    revision: str
    files: tuple[ArtifactFile, ...]


@dataclass(frozen=True)
class Flash1214Inventory:
    target: ArtifactComponent
    draft: ArtifactComponent
    tokenizer: ArtifactComponent

    @property
    def total_bytes(self) -> int:
        return sum(
            file.size
            for component in (self.target, self.draft, self.tokenizer)
            for file in component.files
        )

    def snapshot_groups(self) -> dict[tuple[str, str], tuple[ArtifactFile, ...]]:
        groups: dict[tuple[str, str], tuple[ArtifactFile, ...]] = {}
        for component in (self.target, self.draft, self.tokenizer):
            key = (component.repo, component.revision)
            groups[key] = groups.get(key, ()) + component.files
        return groups


_GGUF_REPO = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
_GGUF_REVISION = "d84dcdef7b153330554f89c54070152486b12b8f"
_SHARD_PREFIX = "UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS"
FLASH_1214_ALIAS = "deepseek-v41-flash-1214"
FLASH_1214_MIN_MEMORY_GB = 192

FLASH_1214 = Flash1214Inventory(
    target=ArtifactComponent(
        _GGUF_REPO,
        _GGUF_REVISION,
        (
            ArtifactFile(
                f"{_SHARD_PREFIX}-00001-of-00006.gguf",
                5_782_365,
                "a8c9b1b8f47f2fbc3075988a8018fc18a65bb927c86aad9315143db7c36544d0",
            ),
            ArtifactFile(
                f"{_SHARD_PREFIX}-00002-of-00006.gguf",
                49_955_898_528,
                "65de4f0f898ee8068f0817e8114f999dea63f4e06d51438632f0251a0f5627b0",
            ),
            ArtifactFile(
                f"{_SHARD_PREFIX}-00003-of-00006.gguf",
                49_950_677_152,
                "bc677326ac1815424a424648bba16b00c9af13b1282c3ba9f45067f1265dd993",
            ),
            ArtifactFile(
                f"{_SHARD_PREFIX}-00004-of-00006.gguf",
                48_971_472_032,
                "0ecbbb359fd4a513054055601ecd1b10b45d4fd8919960495f9aadeb7aafedb0",
            ),
            ArtifactFile(
                f"{_SHARD_PREFIX}-00005-of-00006.gguf",
                16_419_623_840,
                "0ad37bcc349a6b025b689431a88cf6c90e60b2e7aa1649ba186225444c588773",
            ),
            ArtifactFile(
                f"{_SHARD_PREFIX}-00006-of-00006.gguf",
                135_172_021_792,
                "f3bc6fdadc2a644899973fe3360753b521cf709faf2cf3b3d6ab8aea2efdc78e",
            ),
        ),
    ),
    draft=ArtifactComponent(
        _GGUF_REPO,
        _GGUF_REVISION,
        (
            ArtifactFile(
                "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
                7_976_914_912,
                "adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887",
            ),
        ),
    ),
    tokenizer=ArtifactComponent(
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "1589ebaad349c28fa53ee02584ff0b48c1728522",
        (
            ArtifactFile(
                "tokenizer.json",
                6_367_257,
                "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
            ),
            ArtifactFile(
                "tokenizer_config.json",
                801,
                "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
            ),
        ),
    ),
)


@dataclass(frozen=True)
class Flash1214CacheStatus:
    total_bytes: int
    missing_bytes: int


@dataclass(frozen=True)
class Flash1214Paths:
    target_shards: tuple[Path, ...]
    draft_path: Path
    tokenizer_dir: Path
    inventory: Flash1214Inventory


def is_flash_1214(model_name: str | None) -> bool:
    return model_name in (FLASH_1214_ALIAS, FLASH_1214.target.repo)


def require_flash_1214_memory() -> None:
    import psutil

    total = psutil.virtual_memory().total / (1024**3)
    if total < FLASH_1214_MIN_MEMORY_GB:
        raise RuntimeError(
            f"{FLASH_1214_ALIAS} requires at least {FLASH_1214_MIN_MEMORY_GB} GiB "
            f"unified memory; this Mac reports {total:.1f} GiB"
        )


def _file_size(path: Path) -> int | None:
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_size if S_ISREG(info.st_mode) else None


def _snapshot(cache: Path, repo: str, revision: str) -> Path:
    return cache / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def _missing_bytes(snapshot: Path, files: tuple[ArtifactFile, ...]) -> int:
    return sum(
        file.size for file in files if _file_size(snapshot / file.name) != file.size
    )


def _hashed_once(repo_root: Path, path: Path, sha256: str) -> bool:
    """Verify a file's SHA-256, hashing only when the file has changed.

    Cache link and blob names are not taken as proof of content. A passing
    hash is recorded in the repository's cache directory with the resolved
    path, size, inode, mtime and ctime; a later start trusts the record only
    while all of them still match. The full hash of the 308 GB selection
    therefore runs once per download, not once per start.
    """
    payload = path.resolve(strict=True)
    record = repo_root / ".rapid-mlx-verified.json"
    try:
        seen = json.loads(record.read_text())
    except (OSError, ValueError):
        seen = {}
    if not isinstance(seen, dict):
        seen = {}
    info = payload.stat()
    stamp = [
        str(payload),
        info.st_size,
        info.st_ino,
        info.st_mtime_ns,
        info.st_ctime_ns,
    ]
    if seen.get(sha256) == stamp:
        return True
    if info.st_size >= _VERIFY_WARN_BYTES:
        logger.warning(
            "Verifying %s (%.0f GB, one time per download) — hashing a file "
            "this size can take several minutes.",
            path.name,
            info.st_size / 1e9,
        )
    else:
        logger.info("Verifying %s (one time)", path.name)
    if artifacts._sha256(payload) != sha256:
        return False
    seen[sha256] = stamp
    try:
        scratch = record.with_suffix(f".{os.getpid()}.tmp")
        scratch.write_text(json.dumps(seen))
        os.replace(scratch, record)
    except OSError:
        pass  # A read-only cache verifies again on the next start.
    return True


def flash_1214_cache_status() -> Flash1214CacheStatus:
    """Estimate admission from pinned snapshot file sizes, with no I/O beyond stat."""
    from ..._mirror import _hf_cache_root

    cache = _hf_cache_root()
    missing = sum(
        _missing_bytes(_snapshot(cache, repo, revision), files)
        for (repo, revision), files in FLASH_1214.snapshot_groups().items()
    )
    return Flash1214CacheStatus(
        total_bytes=FLASH_1214.total_bytes, missing_bytes=missing
    )


def resolve_flash_1214_paths() -> Flash1214Paths:
    """Resolve and verify the exact 1214 product selection before loading."""
    from ..._mirror import _hf_cache_root, pinned_snapshot_download
    from ...model_metadata import hub_offline_mode_active

    inventory = FLASH_1214
    groups = inventory.snapshot_groups()
    cache = _hf_cache_root()
    snapshots = {}
    for (repo, revision), files in groups.items():
        root = _snapshot(cache, repo, revision)
        if _missing_bytes(root, files) and not hub_offline_mode_active():
            root = Path(
                pinned_snapshot_download(
                    repo, revision, allow_patterns=[file.name for file in files]
                )
            )
        snapshots[(repo, revision)] = root
        # Check the whole selection's metadata before hashing any payloads.
        for file in files:
            size = _file_size(root / file.name)
            if size is None:
                raise FileNotFoundError(
                    f"missing pinned 1214 artifact: {root / file.name}"
                )
            if size != file.size:
                raise ValueError(f"1214 artifact size mismatch: {root / file.name}")

    for key, files in groups.items():
        root = snapshots[key]
        for file in files:
            if not _hashed_once(root.parent.parent, root / file.name, file.sha256):
                raise ValueError(f"1214 artifact hash mismatch: {root / file.name}")

    target = inventory.target
    draft = inventory.draft
    tokenizer = inventory.tokenizer
    return Flash1214Paths(
        target_shards=tuple(
            snapshots[target.repo, target.revision] / file.name for file in target.files
        ),
        draft_path=snapshots[draft.repo, draft.revision] / draft.files[0].name,
        tokenizer_dir=snapshots[tokenizer.repo, tokenizer.revision],
        inventory=inventory,
    )
