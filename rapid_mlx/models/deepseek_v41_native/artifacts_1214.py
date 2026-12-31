"""Pinned GGUF and tokenizer files for DeepSeek V4.1 Flash 1214."""

from __future__ import annotations

import errno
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
    external_tokenizer: bool = False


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
    except OSError as exc:
        if exc.errno == errno.ELOOP:  # A link that never reaches a file.
            return None
        raise
    return info.st_size if S_ISREG(info.st_mode) else None


def _snapshot(cache: Path, repo: str, revision: str) -> Path:
    return cache / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def _missing_bytes(snapshot: Path, files: tuple[ArtifactFile, ...]) -> int:
    return sum(
        file.size for file in files if _file_size(snapshot / file.name) != file.size
    )


_reported_incomplete: set[str] = set()


def _external_group(
    repo: str, files: tuple[ArtifactFile, ...]
) -> tuple[Path, dict[str, Path]] | None:
    from ...model_aliases import (
        _external_model_identifier_parts,
        _external_model_path_is_contained,
        external_model_root_paths,
    )

    parts = _external_model_identifier_parts(repo)
    if parts is None or len(parts) != 2:
        return None
    roots = external_model_root_paths()
    for root in roots:
        directory = Path(os.path.realpath(os.path.join(root, *parts)))
        if not _external_model_path_is_contained(directory, (root,)):
            continue
        paths = {}
        try:
            for file in files:
                nested = directory / file.name
                for path in (nested, directory / nested.name):
                    if (
                        _external_model_path_is_contained(path, roots)
                        and _file_size(path) == file.size
                    ):
                        paths[file.name] = path
                        break
        except OSError:
            continue
        if len(paths) == len(files):
            return directory, paths
        if directory.is_dir() and str(directory) not in _reported_incomplete:
            _reported_incomplete.add(str(directory))
            logger.warning(
                "Ignoring %s: it does not hold the complete pinned 1214 files",
                directory,
            )
    return None


def _probe_group(
    cache: Path, repo: str, revision: str, files: tuple[ArtifactFile, ...]
) -> tuple[Path, int, dict[str, Path] | None]:
    snapshot = _snapshot(cache, repo, revision)
    missing = _missing_bytes(snapshot, files)
    if missing and (external := _external_group(repo, files)):
        directory, paths = external
        return directory, 0, paths
    return snapshot, missing, None


def _hashed_once(record_dir: Path, path: Path, sha256: str) -> bool:
    """Verify a file's SHA-256, hashing only when the file has changed.

    Cache link and blob names are not taken as proof of content. A passing
    hash is recorded with the resolved path, size, inode, mtime and ctime.
    A later start trusts the record only while all of them still match.
    """
    payload = path.resolve(strict=True)
    record = record_dir / ".rapid-mlx-verified.json"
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
    # Recording is best effort: an unwritable location verifies again next start.
    try:
        record_dir.mkdir(parents=True, exist_ok=True)
        scratch = record.with_suffix(f".{os.getpid()}.tmp")
        scratch.write_text(json.dumps(seen))
        os.replace(scratch, record)
    except OSError:
        pass
    return True


def flash_1214_cache_status() -> Flash1214CacheStatus:
    """Estimate admission from local file metadata without hashing or downloads."""
    from ..._mirror import _hf_cache_root

    cache = _hf_cache_root()
    missing = sum(
        _probe_group(cache, repo, revision, files)[1]
        for (repo, revision), files in FLASH_1214.snapshot_groups().items()
    )
    return Flash1214CacheStatus(
        total_bytes=FLASH_1214.total_bytes, missing_bytes=missing
    )


def resolve_flash_1214_paths(
    max_download_bytes: int | None = None,
) -> Flash1214Paths:
    """Resolve and verify the exact 1214 product selection before loading.

    ``max_download_bytes`` is the download the caller already admitted (consent
    and free disk). Files that disappeared since then are not fetched silently.
    """
    from ..._mirror import _hf_cache_root, pinned_snapshot_download
    from ...model_metadata import hub_offline_mode_active

    inventory = FLASH_1214
    groups = inventory.snapshot_groups()
    cache = _hf_cache_root()
    locations = {}
    for (repo, revision), files in groups.items():
        root, missing, external = _probe_group(cache, repo, revision, files)
        if missing and not hub_offline_mode_active():
            if max_download_bytes is not None:
                max_download_bytes -= missing
                if max_download_bytes < 0:
                    raise RuntimeError(
                        "Flash 1214 files changed while starting; run the command again"
                    )
            root = Path(
                pinned_snapshot_download(
                    repo, revision, allow_patterns=[file.name for file in files]
                )
            )
        paths = (
            external if external is not None else {f.name: root / f.name for f in files}
        )
        locations[repo, revision] = root, paths, external is not None
        # Check the whole selection's metadata before hashing any payloads.
        for file in files:
            path = paths[file.name]
            size = _file_size(path)
            if size is None:
                raise FileNotFoundError(f"missing pinned 1214 artifact: {path}")
            if size != file.size:
                raise ValueError(f"1214 artifact size mismatch: {path}")

    for key, files in groups.items():
        root, paths, is_external = locations[key]
        record_dir = root.parent.parent
        if is_external or not os.access(record_dir, os.W_OK):
            record_dir = Path.home() / ".rapid-mlx" / "flash-1214"
        for file in files:
            path = paths[file.name]
            if not _hashed_once(record_dir, path, file.sha256):
                raise ValueError(
                    f"1214 artifact hash mismatch: {path} does not match the pinned build"
                )

    external_folders = [
        str(root) for root, _, external in locations.values() if external
    ]
    if external_folders:
        logger.info("Serving pinned 1214 files from %s", ", ".join(external_folders))

    target = inventory.target
    draft = inventory.draft
    tokenizer = inventory.tokenizer
    target_paths = locations[target.repo, target.revision][1]
    tokenizer_dir, _, external_tokenizer = locations[tokenizer.repo, tokenizer.revision]
    return Flash1214Paths(
        target_shards=tuple(target_paths[file.name] for file in target.files),
        draft_path=locations[draft.repo, draft.revision][1][draft.files[0].name],
        tokenizer_dir=tokenizer_dir,
        inventory=inventory,
        external_tokenizer=external_tokenizer,
    )
