# SPDX-License-Identifier: Apache-2.0
"""Auto-pull confirmation gate for large model downloads.

Persona-3 ("Ollama switcher") feedback (2026-05): running

    rapid-mlx chat qwen3-coder-4bit

against an alias that wasn't yet cached silently kicked off a 41.8 GB
download with no ``[Y/n]`` prompt. The download itself ran fine, but
because the spawned ``serve`` subprocess captured stdout to a logfile,
the user saw a blank screen and assumed the CLI was hung.

This module is the user-visible safety net. It is intentionally
self-contained at MODULE level (no rapid-mlx imports) so it stays cheap
to import from ``cli.main()`` on every invocation. The two subfolder
helpers below reach into ``model_aliases`` through function-local
imports, which preserves that property — the registry is only read on
the paths that already touch the filesystem or the Hub.

Public API:

* :func:`estimate_repo_size_bytes` — best-effort HF API size lookup.
* :func:`estimate_download_size_bytes` — live estimate with a checked-in
  manifest fallback for the confirmation gate.
* :func:`confirm_or_abort`         — prompt + abort path used by the CLI.
* :func:`is_repo_cached`           — cache-presence probe (so callers can
  short-circuit without re-implementing the path dance).

Design choices:

* The HF call is wrapped in a hard 5-second timeout and a blanket
  ``except Exception`` — a flaky metadata query must never block a
  perfectly-good cached load, and we already gate on cache presence
  upstream of the size estimate.
* The threshold defaults to 10 GiB. Anything under that is too small
  to warrant interrupting the user's flow.
* The env override (``RAPID_MLX_AUTO_PULL=1``) is the documented escape
  hatch for non-interactive CI usage and ``--yes``-style workflows.
* Non-TTY stdin → auto-confirm. Scripts that pipe input into
  ``rapid-mlx`` must not deadlock on a missing terminal.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import threading

from ._env import env_truthy

# File suffixes that contribute to "model weight + tokenizer" footprint.
# Anything outside this set (e.g. ``.gitattributes``, ``README.md``) is a
# rounding error and is excluded so the prompt size matches what the user
# actually waits on.
_WEIGHT_SUFFIXES: tuple[str, ...] = (
    ".safetensors",
    ".bin",
    ".gguf",
    # ``.npz`` is the weight format the mlx audio repos ship (mlx-whisper's
    # ``weights.npz`` is ~2.9 GiB for large-v3). Excluding it made those
    # repos size to ~0 in the download-size estimate — count it so both the
    # ``[Y/n]`` gate and the ``rapid-mlx models`` Size column are accurate.
    ".npz",
    ".json",
    ".txt",
    ".model",
    ".tiktoken",
)

# Suffixes treated as cache-proving by ``is_repo_cached``. mlx-lm's
# high-level loader (the path rapid-mlx serve takes) only globs
# ``model*.safetensors`` — see ``mlx_lm/utils.py:316``.
#
# Codex round-4 BLOCKING #2 trimmed this list to ``.safetensors`` only:
#   * ``.bin``  — PyTorch shards, never loaded by mlx-lm.
#   * ``.gguf`` — mlx-lm has *export* support (convert_to_gguf) but
#                 no load path; ``mx.save_gguf`` is one-way.
#   * ``.npz``  — older mlx-lm convert format; current mlx-lm load
#                 doesn't reach it either.
#
# Keeping these in the cache-proving set lets a non-loadable cache
# (e.g. cached ``weights.npz`` from a 2024-era mlx-community fork) pass
# the gate and route the user back into "silent download in the
# spawned serve subprocess" — which is exactly what B2 exists to fix.
_WEIGHT_ONLY_SUFFIXES: tuple[str, ...] = (".safetensors",)

# 5-second cap on the HF metadata call. Anything slower than this is a
# signal we should fall through silently rather than block startup.
_HF_API_TIMEOUT_SECONDS: float = 5.0

# Cap on a metadata call whose failure ABORTS a download rather than merely
# degrading it (resolving a revision, listing a repo for the mirror). Far more
# generous than the best-effort probe above — a slow-but-working Hub must still
# be allowed to serve a first-run pull — and far below the desktop's 30-minute
# stall window, so a dead network surfaces as an error instead of a hang.
#
# A deadline is the ONLY thing that bounds these calls. huggingface_hub passes
# ``timeout=None`` explicitly into its shared httpx client, and httpx treats an
# explicit ``None`` as "disable the timeout" rather than "use the client
# default" — so configuring the client (``set_client_factory``) does not bound
# them, and measurably does not: a client built with a 2s timeout still hung
# past 12s on a blackholed route when the call passed ``timeout=None``.
_HF_RESOLVE_TIMEOUT_SECONDS: float = 30.0

# A cache may live on a removable macOS volume even though callers address it
# through ``~/.cache/huggingface``. When the launching app lacks Files &
# Folders permission for that volume, opening even the 40-byte ``refs/main``
# file can block inside the kernel instead of returning EACCES. Keep the normal
# in-process fast path for internal storage; use a killable helper for
# external-volume refs so startup always has a deadline.
_EXTERNAL_REF_READ_TIMEOUT_SECONDS: float = 2.0
_MAX_REF_BYTES: int = 256


class ExternalCacheProbeError(RuntimeError):
    """An external Hugging Face cache could not be read during startup."""

    path: str

    def user_message(self) -> str:
        app = {
            "Apple_Terminal": "Terminal",
            "iTerm.app": "iTerm",
            "vscode": "Visual Studio Code",
            "WarpTerminal": "Warp",
        }.get(os.environ.get("TERM_PROGRAM", ""), "the app that launched this command")
        reason = (
            "Access was denied."
            if isinstance(self, CacheProbePermissionError)
            else "The read timed out; check that the volume is connected and responsive."
        )
        return (
            "Rapid-MLX cannot read the Hugging Face cache on the external "
            f"volume ({self.path}). {reason}\n"
            "  If macOS is blocking volume access:\n"
            "  1. Open System Settings → Privacy & Security → Files & Folders:\n"
            "     open 'x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders'\n"
            f"  2. Under {app}, enable Removable Volumes (or accept the Allow prompt).\n"
            "  3. Run the same rapid-mlx command again in that app.\n"
            "  Keep the existing cache; this error does not mean the model needs downloading."
        )


class CacheProbeTimeoutError(ExternalCacheProbeError):
    """The process could not read an external cache before the deadline."""

    def __init__(self, path: str, timeout: float):
        self.path = path
        self.timeout = timeout
        super().__init__(
            f"could not read Hugging Face cache metadata at {path!r} "
            f"within {timeout:g}s"
        )


class CacheProbePermissionError(ExternalCacheProbeError):
    """The macOS volume helper was explicitly denied access to a cache ref."""

    def __init__(self, path: str):
        self.path = path
        super().__init__(
            f"permission denied reading Hugging Face cache metadata at {path!r}"
        )


def _format_size(num_bytes: int) -> str:
    """Render bytes with decimal units, matching the catalog and Desktop.

    Uses powers of 1000 (e.g. ``16.3 GB``), with one decimal except for bytes.
    """
    size = float(max(num_bytes, 0))
    if size < 1000.0:
        return f"{int(size)} B"
    for unit in ("KB", "MB", "GB"):
        size /= 1000.0
        if round(size, 1) < 1000.0:
            return f"{size:.1f} {unit}"
    return f"{size / 1000.0:.1f} TB"


def _is_weight_file(name: str) -> bool:
    """True if ``name`` should be counted in the download-size estimate."""
    if not name or name.startswith(".git"):
        return False
    lower = name.lower()
    return any(lower.endswith(s) for s in _WEIGHT_SUFFIXES)


def _sibling_size(sibling) -> int:
    """Extract the on-disk size of an HF ``RepoSibling``.

    Newer huggingface_hub releases expose the LFS pointer's true size
    under ``sibling.lfs.size``; older ones store it directly on
    ``sibling.size``. Try both, prefer the LFS value when both are
    populated (the regular ``size`` may report the pointer-file size,
    not the resolved blob size).
    """
    lfs = getattr(sibling, "lfs", None)
    if lfs is not None:
        lfs_size = getattr(lfs, "size", None)
        if isinstance(lfs_size, int) and lfs_size > 0:
            return lfs_size
    raw = getattr(sibling, "size", None)
    if isinstance(raw, int) and raw > 0:
        return raw
    return 0


# A download attempt that is killed rather than allowed to unwind leaves its
# scratch file behind (see :func:`reap_orphan_incomplete_blobs`). Six hours of
# no writes is the "no live writer" signal: an in-flight transfer touches its
# scratch file continuously, and nothing legitimate goes quiet for this long
# while still intending to finish.
_ORPHAN_INCOMPLETE_MIN_AGE_SECONDS: float = 6 * 60 * 60


def reap_orphan_incomplete_blobs(
    repo_id: str,
    *,
    min_age_seconds: float = _ORPHAN_INCOMPLETE_MIN_AGE_SECONDS,
    now: float | None = None,
) -> tuple[int, int]:
    """Delete abandoned ``blobs/*.incomplete`` scratch files for one repo.

    Returns ``(files_removed, bytes_reclaimed)``; ``(0, 0)`` on any problem.

    Only per-attempt names (``<etag>.<8 hex>.incomplete``) are abandoned.
    Hub versions that use ``<etag>.incomplete`` can resume from those bytes,
    even after a long pause; never delete a resumable file here.

    Deleting a model already removes its whole ``models--<repo>`` directory, so
    this exists for the repos a user KEEPS, where the files would otherwise
    accumulate for the life of the cache.

    The age gate is the safety property. Concurrent writers to one repo's blobs
    are possible (a background ``pull`` on the mirror path alongside a ``serve``
    falling back to HF), and while unlinking a file another process holds open
    does not corrupt anything on POSIX — the writer keeps its descriptor and
    only fails at the final rename — it would still turn someone else's working
    download into an error. Requiring a long silence removes that entirely.
    """
    import stat as _stat
    import time

    if now is None:
        now = time.time()

    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        blobs_dir = os.path.join(
            HF_HUB_CACHE,
            f"models--{repo_id.replace('/', '--')}",
            "blobs",
        )
        names = os.listdir(blobs_dir)
    except OSError:
        return 0, 0

    removed = 0
    reclaimed = 0
    for name in names:
        # The Hub creates a lowercase eight-hex nonce for each attempt.
        # Age alone does not establish ownership of an unknown blob name.
        if re.fullmatch(r"[^.]+\.[0-9a-f]{8}\.incomplete", name) is None:
            continue
        path = os.path.join(blobs_dir, name)
        try:
            # ``lstat``: never follow a symlink here. Real blobs are regular
            # files and the scratch files are too; anything else in this
            # directory shaped like one is not ours to delete.
            info = os.lstat(path)
            if not _stat.S_ISREG(info.st_mode):
                continue
            if now - info.st_mtime < min_age_seconds:
                continue
            size = info.st_size
            os.remove(path)
        except OSError:
            # Racing writer, permissions, already gone — skip it. Reclaiming
            # scratch space must never be able to fail a pull.
            continue
        removed += 1
        reclaimed += size
    return removed, reclaimed


def call_with_deadline(fn, timeout: float, /, *args, **kwargs):
    """Run ``fn`` in a worker thread and give up after ``timeout`` seconds.

    A deadline is the ONLY thing that bounds a huggingface_hub metadata call.
    The library passes ``timeout=None`` explicitly into its shared httpx client,
    and httpx reads an explicit ``None`` as "disable the timeout" rather than
    "inherit the client's" — so configuring the client does not bound these
    calls, and measurably does not: a client built with a 2s timeout still hung
    past 12s on a blackholed route once the call passed ``timeout=None``.

    Takes the callable rather than importing one itself so callers keep
    resolving their own symbol (``from huggingface_hub import model_info``
    inside the function body), which is what makes these paths patchable in
    tests. Worst case the daemon thread is leaked and reaped at interpreter
    exit — acceptable for a process that is about to fail out anyway.

    Raises ``TimeoutError`` if the deadline lapses; otherwise re-raises whatever
    ``fn`` raised, or returns its value.
    """
    result: dict = {}

    def _call() -> None:
        try:
            result["value"] = fn(*args, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive
            result["error"] = exc

    worker = threading.Thread(target=_call, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise TimeoutError(f"{getattr(fn, '__name__', fn)} exceeded {timeout}s")
    if "error" in result:
        raise result["error"]
    return result.get("value")


def pin_main_ref(repo_id: str, revision: str) -> None:
    """Atomically record the resolved default-branch revision in HF's cache.

    A download pinned to a commit SHA avoids a second, unbounded Hub metadata
    lookup, but huggingface_hub intentionally does not write ``refs/main`` for
    an explicit SHA. Rapid's warm-cache gate needs that ref, so publish it only
    after the pinned snapshot download succeeds. Failure is best-effort: the
    downloaded snapshot is still valid, and a later run can resolve it online.
    """
    if not revision:
        return
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        refs_dir = os.path.join(
            HF_HUB_CACHE,
            f"models--{repo_id.replace('/', '--')}",
            "refs",
        )
        os.makedirs(refs_dir, exist_ok=True)
        target = os.path.join(refs_dir, "main")
        temporary = f"{target}.{os.getpid()}.tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as fh:
                fh.write(revision)
            os.replace(temporary, target)
        finally:
            try:
                os.remove(temporary)
            except FileNotFoundError:
                pass
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Pull-persisted variant marker (#2340).
#
# ``pull --bits N / --format name`` fetches only ONE subfolder of a
# multi-variant repo (``LiquidAI/LFM2.5-2.6B-MLX`` → ``4bit/``, ``8bit/``,
# ``bf16/`` ...). Nothing downstream, however, remembers which one was
# fetched: a raw repo id has no catalog subfolder, so ``serve <repo>``
# resolves the repo ROOT, which ships no weights. The marker below records
# the pulled variant in the HF cache so the serve/load path can join the
# same subfolder — the pulled variant is the SSOT for what can be served.
#
# It mirrors the atomic-write shape of ``pin_main_ref`` but lives outside the
# Hub-managed ``refs/`` directory. Every file under ``refs/`` is interpreted as
# a commit ref by ``scan_cache_dir``; application metadata there corrupts Hub
# cache scans. The repository-local ``.rapid-mlx/`` directory is ignored by
# that scanner and is deleted naturally with the cached repository.
# ---------------------------------------------------------------------------


def rapid_cache_marker_path(repo_id: str, name: str) -> str:
    """Path of a Rapid-MLX marker file for ``repo_id`` inside the HF cache.

    Markers live under a Rapid-MLX-owned directory beside the Hub-managed
    ``refs/``/``snapshots/`` trees, so Hub cache scans never interpret one
    as a commit hash, and they are deleted together with the cached repo.
    Pure path computation — no network, no state.
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except Exception:
        HF_HUB_CACHE = os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface", "hub"
        )
    return os.path.join(
        HF_HUB_CACHE,
        f"models--{repo_id.replace('/', '--')}",
        ".rapid-mlx",
        name,
    )


def _variant_marker_path(repo_id: str) -> str:
    """The HF-cache path holding a ``--bits/--format`` pulled variant name."""
    return rapid_cache_marker_path(repo_id, "variant")


def persist_pulled_variant(repo_id: str, variant: str) -> bool:
    """Atomically record the subfolder a narrowed ``pull --bits/--format`` fetched.

    Called only on the narrowed pull path (after the variant was validated to
    exist and its files were fetched). Returns whether the marker was updated.
    On failure, removes any older marker when possible so a successful 8-bit
    pull cannot silently leave a stale 4-bit serving choice behind. The caller
    must surface ``False`` because cleanup can also fail on an unwritable cache.
    """
    if not _valid_variant_subfolder(variant):
        return False
    target = _variant_marker_path(repo_id)
    try:
        import tempfile

        marker_dir = os.path.dirname(target)
        os.makedirs(marker_dir, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            dir=marker_dir,
            prefix=".rapidmlx-variant.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(variant)
            os.replace(temporary, target)
        finally:
            try:
                os.remove(temporary)
            except FileNotFoundError:
                pass
    except OSError:
        # A previous variant is actively worse than no metadata: serving the
        # repo would confidently load the wrong checkpoint. Best-effort
        # invalidation plus a False return lets the CLI warn even when cache
        # permissions also prevent cleanup.
        try:
            os.remove(target)
        except OSError:
            pass
        return False
    return True


def clear_pulled_variant(repo_id: str) -> None:
    """Forget a prior narrowed-pull choice after a successful ordinary pull.

    The marker describes the user's latest successful pull mode, not every
    variant that may happen to remain in the cache.  Clearing is best-effort
    for the same reason writing is: cache metadata must never turn a completed
    model download into a failed command.
    """
    try:
        os.remove(_variant_marker_path(repo_id))
    except OSError:
        pass


def pulled_variant(repo_id: str) -> str | None:
    """The subfolder a previous ``pull --bits/--format`` fetched for ``repo_id``.

    ``None`` means "no variant has been recorded" — the caller keeps whatever
    resolution it had (catalog subfolder, or the repo root for a flat repo).
    """
    try:
        with open(_variant_marker_path(repo_id), encoding="utf-8") as fh:
            variant = fh.read().strip()
        return variant if _valid_variant_subfolder(variant) else None
    except OSError:
        return None


def _escape_variant_glob_literal(name: str) -> str:
    """Escape one validated variant folder for an HF allow-pattern glob."""
    out: list[str] = []
    for char in name:
        out.append(f"[{char}]" if char in "[]*?" else char)
    return "".join(out)


def _valid_variant_subfolder(variant: object) -> bool:
    """Whether a marker is a relative, downward repo subfolder."""
    if not isinstance(variant, str) or not variant:
        return False
    drive_qualified = len(variant) >= 2 and variant[1] == ":"
    return not (
        variant.startswith("/")
        or os.path.isabs(variant)
        or drive_qualified
        or "\\" in variant
        or ".." in variant.split("/")
        or variant.endswith("/")
    )


def _model_info_with_timeout(repo_id: str, timeout: float):
    """Call ``HfApi().model_info`` with a hard timeout.

    huggingface_hub itself doesn't accept a timeout argument on
    ``model_info`` in every release we support, so we run it in a worker
    thread and join with a deadline. Worst case (network hang) the
    daemon thread is leaked and reaped at interpreter exit — acceptable
    for a CLI that's about to exit anyway one way or the other.
    """
    from huggingface_hub import HfApi

    from ._hf_logging import silence_hf_unauthenticated_warning

    # The Hub currently attaches its "set a HF_TOKEN" advisory to
    # file-download responses (silenced in _mirror), not this metadata
    # probe. But the probe is our first Hub touch on a cold pull, so
    # installing the fail-open filter here too upholds the "filter is up
    # before the first request" invariant whichever response the server
    # decides to tag — it is warn-once per process.
    silence_hf_unauthenticated_warning()

    result: dict = {}

    def _call() -> None:
        try:
            from .model_aliases import resolve_hub_model, resolve_revision

            revision = resolve_revision(repo_id)
            result["info"] = HfApi().model_info(
                resolve_hub_model(repo_id) if revision is not None else repo_id,
                files_metadata=True,
                **({"revision": revision} if revision else {}),
            )
        except Exception as exc:  # pragma: no cover - defensive
            result["error"] = exc

    worker = threading.Thread(target=_call, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise TimeoutError(f"model_info({repo_id!r}) exceeded {timeout}s")
    if "error" in result:
        raise result["error"]
    # A metadata call that succeeds without a Hub token proves the repo is
    # public: a gated or private repo answers 401/403 to an anonymous
    # client. That is the ONLY evidence telemetry accepts before it may
    # report a non-catalog ``org/name``. Never raises.
    from .telemetry.model_id import note_hub_fetch

    note_hub_fetch(repo_id)
    return result.get("info")


def _descend_to_checkpoint(snap_dir: str, repo_id: str) -> str:
    """The directory mlx-lm will actually glob inside ``snap_dir``.

    Identity for the ordinary flat repo. For a subfolder-per-quant repo
    it appends the declared folder — but only if that folder is really
    there, so a publisher who reorganises the repo degrades to the
    (honest) "not cached" answer instead of an exception.
    """
    from .model_aliases import checkpoint_prefix

    prefix = checkpoint_prefix(repo_id)
    if not prefix:
        return snap_dir
    candidate = os.path.join(snap_dir, prefix.rstrip("/"))
    return candidate if os.path.isdir(candidate) else snap_dir


def estimate_repo_size_bytes(repo_id: str) -> int | None:
    """Best-effort total size of weight + tokenizer files in ``repo_id``.

    Returns the sum of ``sibling.size`` (preferring LFS-reported size
    when available) across files whose extension marks them as weight
    or tokenizer payload. ``None`` on any failure (network down, gated
    repo, HF outage, timeout) — callers should fall through silently.

    For a repo that ships one folder per quantization, only the folder
    this alias actually downloads is counted. Summing the whole repo
    told a user that ``serve lfm2.5-2.6b-4bit`` was about to pull
    18.7 GiB when the real transfer is 1.6 GiB — a confirm prompt that
    scares people away from a download that would have taken seconds.
    """
    try:
        from ._mirror import _packaged_digest_info
        from .model_aliases import (
            resolve_hub_model,
            resolve_revision,
            subfolder_allow_patterns,
        )

        pin = resolve_revision(repo_id)
        selection = subfolder_allow_patterns(repo_id)
        info = (
            _packaged_digest_info(resolve_hub_model(repo_id), pin, selection)
            if pin
            else None
        )
        if info is None:
            info = _model_info_with_timeout(repo_id, _HF_API_TIMEOUT_SECONDS)
    except Exception:
        return None

    from .model_aliases import checkpoint_prefix

    prefix = checkpoint_prefix(repo_id)
    siblings = getattr(info, "siblings", None) or []
    total = 0
    for sib in siblings:
        name = getattr(sib, "rfilename", "") or ""
        if prefix and not name.startswith(prefix):
            continue
        if selection is not None:
            from fnmatch import fnmatchcase

            if not any(fnmatchcase(name, pattern) for pattern in selection):
                continue
        if not _is_weight_file(name):
            continue
        total += _sibling_size(sib)
    return total if total > 0 else None


def estimate_download_size_bytes(repo_id: str) -> int | None:
    """Best-known weight+tokenizer footprint for ``repo_id``.

    Returns the live HF estimate when it succeeds, otherwise the checked-in
    ``model_sizes`` manifest value for the same ``repo_id``, otherwise
    ``None``. The manifest (``model_sizes.json``, regenerated by
    ``scripts/gen_model_sizes.py``) records the same footprint
    :func:`estimate_repo_size_bytes` reports, captured at generation time.

    This is the size the large-download confirmation gate reads. Falling back
    to the manifest when the live metadata lookup is unavailable (offline
    ``HF_HUB_OFFLINE``, a gated/404 repo, or an HF outage within the 5s dead
    line) keeps the gate honest for a model the catalog already knows is
    large: without it, ``serve kimi-k2.6`` under ``HF_HUB_OFFLINE=1`` would
    print "size unknown, proceeding without confirmation" and start a ~438
    GiB pull instead of prompting (issue #2350).
    """
    from .models.deepseek_v41_native.artifacts_1214 import FLASH_1214, is_flash_1214

    if is_flash_1214(repo_id):
        return FLASH_1214.total_bytes
    live = estimate_repo_size_bytes(repo_id)
    if live is not None:
        return live
    try:
        from .model_sizes import size_bytes

        return size_bytes(repo_id)
    except Exception:
        return None


def _is_model_weight_filename(name: str) -> bool:
    """True if ``name`` matches mlx-lm's loader glob ``model*.safetensors``.

    mlx-lm's high-level load path (``mlx_lm/utils.py:316``) is literally
    ``glob.glob(str(model_path / "model*.safetensors"))``. Adapter /
    sidecar files (``adapter.safetensors``, LoRA fine-tunes,
    ``embeddings.safetensors``, etc.) DON'T match this pattern and
    aren't loaded by rapid-mlx's text path — so they must NOT count
    as cache-proof either. Codex round-5 BLOCKING #2.

    Case sensitivity (Codex round-6 BLOCKING #1): the glob is case-
    sensitive on case-sensitive filesystems (Linux, default macOS APFS
    with case-sensitive volumes). A repo whose file is named
    ``Model.safetensors`` would not be picked up by mlx-lm and so must
    not pass the gate either. We mirror Python's ``glob`` rather than
    being lax with a ``.lower()`` comparison.
    """
    if not name.endswith(".safetensors"):
        return False
    return name.startswith("model")


_NUMBERED_MODEL_SHARD_RE = re.compile(r"^model-(\d+)-of-(\d+)\.safetensors$")


def _numbered_shards_are_complete(snap_dir: str) -> bool | None:
    """Validate an index-less ``model-N-of-M`` shard set.

    ``snapshot_download`` does not promise that
    ``model.safetensors.index.json`` lands before the weight files. If a pull
    is interrupted after shard 1 arrives but before the index, the generic
    ``model*.safetensors`` fallback must not mistake that one shard for a
    complete single-file checkpoint.

    Returns ``None`` when the snapshot has no numbered shard names, preserving
    the ordinary ``model.safetensors`` / ``model-q4.safetensors`` path. When
    numbered shards are present, every name must agree on one positive total
    and cover the indices 1...total exactly once. File type and non-zero size
    remain the responsibility of ``_root_model_files_all_non_empty`` below.
    """
    try:
        names = os.listdir(snap_dir)
    except OSError:
        return False

    numbered: list[tuple[int, int]] = []
    for name in names:
        match = _NUMBERED_MODEL_SHARD_RE.fullmatch(name)
        if match is None:
            continue
        numbered.append((int(match.group(1)), int(match.group(2))))
    if not numbered:
        return None

    totals = {total for _, total in numbered}
    if len(totals) != 1:
        return False
    total = totals.pop()
    indices = {index for index, _ in numbered}
    return (
        total > 0
        and len(numbered) == total
        and len(indices) == total
        and min(indices) == 1
        and max(indices) == total
    )


def _snapshot_is_complete(snap_dir: str) -> bool:
    """True if ``snap_dir`` looks like a fully-downloaded model snapshot.

    Originally factored to mirror ``rapid_mlx.doctor.discovery``;
    rounds 4-6 of the codex review tightened this path beyond doctor's.
    The two now have *intentionally* different policies (Codex round-6
    NIT #3 on convergence):
      * Doctor cares "is there a model directory I could try to run?"
        and accepts a single safetensors / npz / gguf as a hint.
      * B2 gate cares "will mlx_lm.load successfully open this without
        downloading more shards?" — answerable only by mirroring the
        actual loader glob (``model*.safetensors``, case-sensitive).
    Unifying would loosen B2 or tighten doctor; both are wrong.

    Strategy:
      1. ``model.safetensors.index.json`` present → parse ``weight_map``
         and require every referenced shard to exist with non-zero
         size. Primary ``model*.safetensors`` shards must stay at the root
         consumed by mlx-lm; safe nested paths and the indexed OptiQ vision
         sidecar are accepted for declared auxiliary weights.
      2. Without an index, numbered ``model-N-of-M`` files must form the
         complete 1...M set. This covers an interrupted pull where one shard
         lands before the index file.
      3. Otherwise, a single non-empty ``model*.safetensors`` is sufficient
         (covers single-file non-sharded models).

    Index-but-no-shards (Codex round-5 BLOCKING #1): when an
    ``model.safetensors.index.json`` exists but yields no shard names
    (corrupt schema, alternate-key layout, metadata-only index), DO
    NOT fall back to the single-file probe. The presence of the index
    itself is the loader's signal that this is a sharded model — a
    single stray ``model.safetensors`` next to a non-standard index
    is incomplete by definition.
    """
    index_path = os.path.join(snap_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        import json

        try:
            with open(index_path) as fh:
                index = json.load(fh)
        except (OSError, json.JSONDecodeError):
            # Truncated index → safer to treat as incomplete and re-prompt.
            return False
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            # Index exists but doesn't yield a usable shard list. We
            # know SOMETHING expects shards here; refuse to fall
            # through to the lax single-file probe.
            return False
        shard_values = weight_map.values()
        if not all(isinstance(shard, str) for shard in shard_values):
            return False
        shard_names = set(shard_values)
        if _index_names_no_present_shard(snap_dir, shard_names):
            # An index left by an earlier upload does not govern replacement
            # root weights when none of its declared shards remain.
            return _root_weights_are_complete(snap_dir)
        if "optiq_vision.safetensors" in shard_names:
            # Only a VLM's vision tower may live outside mlx-lm's model* glob.
            # A language tensor assigned to this sidecar would never be loaded.
            vision_keys = (
                key
                for key, shard in weight_map.items()
                if shard == "optiq_vision.safetensors"
            )
            if not all(
                isinstance(key, str)
                and key.startswith(("vision_tower.", "visual.", "model.vision_tower."))
                for key in vision_keys
            ):
                return False
            try:
                with open(os.path.join(snap_dir, "config.json")) as fh:
                    config = json.load(fh)
            except (OSError, json.JSONDecodeError):
                return False
            if not isinstance(config, dict) or not isinstance(
                config.get("vision_config"), dict
            ):
                return False
        has_root_model_shard = False
        for shard in shard_names:
            parts = _safe_safetensors_manifest_parts(shard)
            if parts is None:
                return False

            is_root_entry = len(parts) == 1
            is_model_shard = _is_model_weight_filename(parts[-1])
            # mlx-lm loads primary model weights only from the snapshot root.
            # A manifest may also declare nested auxiliary safetensors (for
            # example a quantizer-owned vision sidecar), but a nested
            # ``model*.safetensors`` must not make an unloaded primary shard
            # look usable.
            # OptiQ vision checkpoints index their separately quantized vision
            # tower beside the root model shards. It is required for a complete
            # snapshot, but mlx-lm does not include it in its model* glob.
            is_optiq_vision = is_root_entry and parts[-1] == "optiq_vision.safetensors"
            if is_root_entry != is_model_shard and not is_optiq_vision:
                return False
            has_root_model_shard = has_root_model_shard or is_model_shard

            target = os.path.join(snap_dir, *parts)
            if not _is_nonempty_snapshot_manifest_file(target, snap_dir):
                return False
        if not has_root_model_shard:
            return False
        # Codex round-7 BLOCKING #3: the loader globs every
        # ``model*.safetensors`` at the snapshot root — a stray
        # zero-byte ``model-extra.safetensors`` next to a valid
        # indexed cache would otherwise crash ``mx.load()``. Require
        # every snapshot-root match to be non-zero.
        if not _root_model_files_all_non_empty(snap_dir):
            return False
        return True

    return _root_weights_are_complete(snap_dir)


def _root_weights_are_complete(snap_dir: str) -> bool:
    """Judge a snapshot by the root ``model*.safetensors`` mlx-lm globs."""
    # The index can arrive after the first weight shard. Infer completeness
    # from the standard shard filenames in that window instead of treating
    # shard 1/N as an ordinary single-file checkpoint.
    numbered_complete = _numbered_shards_are_complete(snap_dir)
    if numbered_complete is False:
        return False

    # Single-file (or complete index-less sharded) model. Match mlx-lm's actual loader
    # glob — ``adapter.safetensors`` / ``embeddings.safetensors`` and
    # other sidecars don't count; only ``model*.safetensors`` at the
    # snapshot root (Codex round-7 BLOCKING #2: the glob is NOT
    # recursive — a ``subdir/model.safetensors`` would not be picked
    # up, so we must not credit it as cached).
    if not _root_model_files_all_non_empty(snap_dir):
        return False
    try:
        for name in os.listdir(snap_dir):
            if not _is_model_weight_filename(name):
                continue
            full = os.path.join(snap_dir, name)
            try:
                if os.path.isfile(full) and os.path.getsize(full) > 0:
                    return True
            except OSError:
                continue
    except OSError:
        pass
    return False


def _index_names_no_present_shard(snap_dir: str, shard_names: set[str]) -> bool:
    """True when every indexed shard is a root entry absent from the snapshot.

    An interrupted pull of a sharded repo leaves at least one indexed shard
    behind once any weight has landed, so an index that names nothing on
    disk (not even a dangling link) describes an older upload. The root
    weights are then judged as for an index-less snapshot, which still
    rejects a partial numbered set or a snapshot with no weights.
    """
    for shard in shard_names:
        parts = _safe_safetensors_manifest_parts(shard)
        if parts is None or len(parts) != 1:
            return False
        if os.path.lexists(os.path.join(snap_dir, *parts)):
            return False
    return True


def _safe_safetensors_manifest_parts(value: object) -> tuple[str, ...] | None:
    """Return safe POSIX-relative components for an indexed weight file.

    Hub manifests use ``/`` regardless of the host platform.  Reject rather
    than normalize ambiguous paths: an index is metadata, not authority to
    escape its snapshot or reinterpret ``.``/empty components.
    """
    if not isinstance(value, str) or not value.endswith(".safetensors"):
        return None
    if not value or value.startswith("/") or "\\" in value:
        return None
    parts = tuple(value.split("/"))
    if any(part in ("", ".", "..") for part in parts):
        return None
    return parts


def _snapshot_repo_root(snap_dir: str) -> str:
    """Return the owning Hub repo root, or ``snap_dir`` for local fixtures.

    A normal Hub leaf is ``<repo>/snapshots/<revision>[/checkpoint]`` and its
    files are symlinks into ``<repo>/blobs``.  Walking ancestors instead of
    assuming a fixed depth also covers aliases that select a checkpoint
    subdirectory.
    """
    current = os.path.abspath(snap_dir)
    while True:
        parent = os.path.dirname(current)
        if os.path.basename(parent) == "snapshots":
            return os.path.dirname(parent)
        if parent == current:
            return os.path.abspath(snap_dir)
        current = parent


# Hugging Face cache repository directory names (``models--org--name`` etc.).
_HF_CACHE_REPO_DIR_RE = re.compile(r"(?:models|datasets|spaces)--.+")
# Name of a per-repository blob: a git sha1 (small files) or an LFS sha256.
_HF_REPO_BLOB_NAME_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_HF_SHARED_BLOB_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


def _repo_blob_store_real(repo_root: str) -> str | None:
    """Resolved ``<repo>/blobs`` directory, or ``None`` when it is rebound.

    A blob store that resolves somewhere else (a volume the user moved it to,
    a shared deduplicated store) is still this repository's store. What is
    refused is a store that resolves into ANOTHER cache repository's tree —
    that would let one repo's snapshot be satisfied by a different repo's
    files.
    """
    repo_root_real = os.path.realpath(repo_root)
    expected = os.path.join(repo_root_real, "blobs")
    blobs_real = os.path.realpath(expected)
    if blobs_real == expected:
        return blobs_real
    current = blobs_real
    while True:
        if _HF_CACHE_REPO_DIR_RE.fullmatch(os.path.basename(current)):
            return None
        parent = os.path.dirname(current)
        if parent == current:
            return blobs_real
        current = parent


def _is_shared_cache_blob(path: str, repo_root: str) -> bool:
    """True for a snapshot leaf linked through this repo's blobs into the
    Hub-wide deduplicated store.

    Some HF cache installations deduplicate LFS blobs across repositories:
    ``snapshot leaf -> <repo>/blobs/<etag> -> <hub>/blobs/<xx>/<sha256>``.
    Require both hops and the shared store's exact digest layout so a crafted
    snapshot cannot borrow an arbitrary file elsewhere on disk, nor go through
    another repository's blob links (#3659, #4096).
    """
    try:
        if not os.path.islink(path):
            return False
        owned_blobs = _repo_blob_store_real(repo_root)
        if owned_blobs is None:
            return False
        # Relative links resolve against the link's REAL directory, exactly
        # as the OS follows them (the repo root itself may be a symlink).
        first_hop = os.path.normpath(
            os.path.join(os.path.realpath(os.path.dirname(path)), os.readlink(path))
        )
        if os.path.realpath(
            os.path.dirname(first_hop)
        ) != owned_blobs or not _HF_REPO_BLOB_NAME_RE.fullmatch(
            os.path.basename(first_hop)
        ):
            return False
        if not os.path.islink(first_hop):
            return False
        second_hop = os.path.normpath(os.path.join(owned_blobs, os.readlink(first_hop)))
        real = os.path.realpath(path)
        # The second hop must land in the shared store itself, not chain
        # through another repository's blob links.
        if (
            os.path.islink(second_hop)
            or os.path.realpath(second_hop) != real
            or os.path.realpath(os.path.dirname(second_hop)) != os.path.dirname(real)
        ):
            return False
        shared_stores = {
            os.path.realpath(os.path.join(os.path.dirname(root), "blobs"))
            for root in (os.path.abspath(repo_root), os.path.realpath(repo_root))
        }
        for shared_blobs in shared_stores:
            relative = os.path.relpath(real, shared_blobs).split(os.sep)
            if (
                len(relative) == 2
                and _HF_SHARED_BLOB_DIGEST_RE.fullmatch(relative[1]) is not None
                and relative[0] == relative[1][:2]
            ):
                return True
        return False
    except OSError:
        return False


def _is_repo_blob(path: str, repo_root: str) -> bool:
    """True when ``path`` resolves to a blob this cache repository owns.

    Accepts a leaf resolving inside the repo's own blob store (wherever that
    store lives, unless it is rebound into another repository) and the
    two-hop shared-store layout of :func:`_is_shared_cache_blob`.
    """
    blobs_real = _repo_blob_store_real(repo_root)
    if blobs_real is not None:
        real = os.path.realpath(path)
        if blobs_real == os.path.join(os.path.realpath(repo_root), "blobs"):
            if real.startswith(blobs_real + os.sep):
                return True
        # A relocated store vouches only for Hub-shaped entries: a
        # digest-named blob directly inside it, never any file under it.
        elif os.path.dirname(real) == blobs_real and _HF_REPO_BLOB_NAME_RE.fullmatch(
            os.path.basename(real)
        ):
            return True
    return _is_shared_cache_blob(path, repo_root)


def _is_nonempty_snapshot_manifest_file(path: str, snap_dir: str) -> bool:
    """Accept a real snapshot file or its normal symlink into repo blobs."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return False
        snapshot_real = os.path.realpath(snap_dir)
        repo_root = _snapshot_repo_root(snap_dir)
        repo_root_real = os.path.realpath(repo_root)
        if os.path.abspath(repo_root) != os.path.abspath(snap_dir):
            relative_snapshot = os.path.relpath(
                os.path.abspath(snap_dir), os.path.abspath(repo_root)
            )
            expected_snapshot = os.path.join(repo_root_real, relative_snapshot)
            if snapshot_real != expected_snapshot:
                return False
        target_real = os.path.realpath(path)
        if target_real.startswith(snapshot_real + os.sep):
            return True
        # Local fixtures (no ``snapshots`` ancestor) have no blob store.
        if os.path.abspath(repo_root) == os.path.abspath(snap_dir):
            return False
        # The leaf may be a normal Hub symlink into ``blobs`` — including a
        # relocated or Hub-wide shared store (#4096) — but the blob store may
        # not be rebound to another repository.
        return _is_repo_blob(path, repo_root)
    except OSError:
        return False


def _root_model_files_all_non_empty(snap_dir: str) -> bool:
    """Every ``model*.safetensors`` at the snapshot root must be a
    non-zero regular file (or a symlink to one).

    Codex round-7 BLOCKING #3 caught the zero-byte placeholder case;
    round-8 BLOCKING extended it: ``glob`` returns symlinks to
    directories and dangling symlinks too, and mlx-lm then calls
    ``mx.load`` on them. So any entry matching the loader glob that
    is not a real file must REJECT the snapshot (not be silently
    skipped) — otherwise a ``model-extra.safetensors -> some_dir``
    sibling would crash the loader after the gate said "cached".
    """
    try:
        entries = os.listdir(snap_dir)
    except OSError:
        return False
    for name in entries:
        if not _is_model_weight_filename(name):
            continue
        full = os.path.join(snap_dir, name)
        try:
            # ``isfile`` follows symlinks → a healthy
            # symlink-into-blobs counts; a symlink-to-dir or dangling
            # symlink does NOT, and the loader's glob would still
            # return it. Reject rather than continue.
            if not os.path.isfile(full):
                return False
            if os.path.getsize(full) <= 0:
                return False
        except OSError:
            return False
    return True


def _is_macos_external_path(path: str) -> bool:
    """Return whether ``path`` resolves below macOS' external mount root."""

    if platform.system() != "Darwin":
        return False
    try:
        return os.path.commonpath((os.path.realpath(path), "/Volumes")) == "/Volumes"
    except (OSError, ValueError):
        return False


def _read_ref_text(path: str, *, raise_on_timeout: bool) -> str | None:
    """Read a small HF ref, bounding macOS external-volume permission stalls."""

    if not _is_macos_external_path(path):
        try:
            with open(path, encoding="utf-8") as fh:
                return fh.read(_MAX_REF_BYTES)
        except OSError:
            return None

    try:
        result = subprocess.run(
            ("/usr/bin/head", "-c", str(_MAX_REF_BYTES), path),
            capture_output=True,
            check=False,
            text=True,
            env={**os.environ, "LC_ALL": "C"},
            timeout=_EXTERNAL_REF_READ_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        if raise_on_timeout:
            raise CacheProbeTimeoutError(
                os.path.realpath(path), _EXTERNAL_REF_READ_TIMEOUT_SECONDS
            ) from exc
        return None
    except OSError:
        return None

    if result.returncode != 0:
        if raise_on_timeout and (
            "Permission denied" in result.stderr
            or "Operation not permitted" in result.stderr
        ):
            raise CacheProbePermissionError(os.path.realpath(path))
        return None
    return result.stdout


def _resolved_snapshot_sha(
    repo_root: str, *, raise_on_timeout: bool = False
) -> str | None:
    """Read the sha that ``snapshot_download(repo_id)`` would resolve to.

    ``snapshot_download`` with no explicit revision asks the HF API for
    the default branch's HEAD sha and writes it to
    ``models--<repo>/refs/<default_branch>``. For modern repos that
    file is ``refs/main``.

    Codex round-9 BLOCKING: without any pinning, an old complete
    snapshot could mask a newer-but-incomplete one (interrupted
    update). Codex round-10 BLOCKING: the round-9 fallbacks (single
    non-main ref, "any complete snapshot" when no refs/ exists) could
    mask the same attack a different way — a legacy ``refs/master``
    can shadow what ``main`` resolves to upstream now, and a
    no-refs/ cache could shadow any sha.

    We now ONLY honour ``refs/main``. The cost is a redundant prompt
    for repos whose default branch is renamed (rare; legacy
    ``master`` mostly); the benefit is no silent download in any
    other scenario.
    """
    main_ref = os.path.join(repo_root, "refs", "main")
    try:
        text = _read_ref_text(main_ref, raise_on_timeout=raise_on_timeout)
        if text is None:
            return None
        sha = text.strip()
        return sha or None
    except OSError:
        return None


def _is_repo_cached(repo_id: str, *, raise_on_probe_timeout: bool) -> bool:
    """True if ``repo_id`` has a usable model snapshot in the HF cache.

    Codex review round 1 caught that an earlier "config.json exists →
    cached" check let a partial cache (config + tokenizer only, weight
    shards missing) bypass the gate. The serve subprocess would then
    silently download the weights inside its log file. Round 4 then
    caught that even "any one safetensors file present" let a partial
    sharded cache (shard 1/2 present, shard 2/2 missing) bypass the
    gate; mlx-lm's loader globs every shard and fails halfway through.

    Revision pinning (Codex round-9 BLOCKING): when ``refs/main``
    (or the single resolved ref) exists, ONLY the snapshot pointed to
    by that ref counts — the loader resolves through the ref, and an
    unrelated old-but-complete snapshot must not mask a current-but-
    incomplete one after an interrupted ``snapshot_download`` update.

    The check delegates to ``_snapshot_is_complete`` so the doctor
    pre-flight and the B2 gate share one source of truth (with the
    intentional policy divergence documented there).

    Returns ``False`` on any internal exception so the caller defaults
    to the safe path (prompting, if the size warrants it).
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        from .model_aliases import resolve_hub_model, resolve_revision

        revision = resolve_revision(repo_id)
        if revision is not None:
            repo_id = resolve_hub_model(repo_id)
        repo_root = os.path.join(
            HF_HUB_CACHE,
            f"models--{repo_id.replace('/', '--')}",
        )
        snap_root = os.path.join(repo_root, "snapshots")
        if not os.path.isdir(snap_root):
            return False

        # Codex round-10 BLOCKING: no "any complete snapshot"
        # fallback. The only safe cache-presence answer is "the
        # snapshot ``snapshot_download(repo_id)`` will actually use".
        # Without ``refs/main``, we don't know which sha will resolve,
        # so we must re-prompt and let the next run populate refs/.
        # A catalog pin is authoritative even if main selects another snapshot.
        resolved_sha = revision or _resolved_snapshot_sha(
            repo_root, raise_on_timeout=raise_on_probe_timeout
        )
        if resolved_sha is None:
            return False
        snap_dir = os.path.join(snap_root, resolved_sha)
        if not os.path.isdir(snap_dir):
            return False
        # One repo, one folder per quantization (LiquidAI/LFM2.5-2.6B-MLX):
        # the checkpoint mlx-lm will glob is the subfolder, not the
        # snapshot root. Descend before asking "is this complete?" —
        # otherwise a fully cached 4-bit checkpoint reads as uncached and
        # the gate re-prompts on every single serve.
        snap_dir = _descend_to_checkpoint(snap_dir, repo_id)
        from .video.minimax_h3 import video_payloads

        if payloads := video_payloads(repo_id):
            for payload_repo, revision, files in payloads:
                root = os.path.join(
                    HF_HUB_CACHE,
                    f"models--{payload_repo.replace('/', '--')}",
                    "snapshots",
                    revision,
                )
                if not all(
                    _is_nonempty_snapshot_manifest_file(os.path.join(root, name), root)
                    for name in files
                ):
                    return False
            return True
        return _snapshot_is_complete(snap_dir)
    except ExternalCacheProbeError:
        raise
    except Exception:
        pass
    return False


def is_repo_cached(repo_id: str) -> bool:
    """Best-effort cache check that preserves the historical bool contract."""

    return _is_repo_cached(repo_id, raise_on_probe_timeout=False)


def _snapshot_is_complete_ltx25(snap_dir: str) -> bool:
    """Check the files the bundled LTX-2.5 runtime opens in this snapshot."""
    from pathlib import Path

    from .model_metadata import _read_json
    from .video.ltx25 import LTX25_CHECKPOINT_FILES

    required = all(
        _is_nonempty_snapshot_manifest_file(os.path.join(snap_dir, name), snap_dir)
        for name in LTX25_CHECKPOINT_FILES
    )
    if not required or any(
        _read_json(
            Path(snap_dir) / name,
            # Tokenizer vocabularies exceed the ordinary 1 MiB config bound.
            max_bytes=128 * 1024 * 1024
            if name == "text_encoder/tokenizer.json"
            else 1024 * 1024,
        )
        is None
        for name in LTX25_CHECKPOINT_FILES
        if name.endswith(".json")
    ):
        return False
    # The runtime prefers these when present over the required base weights.
    snapshot = Path(snap_dir)
    alternatives = [
        snapshot / "transformer.safetensors",
        snapshot / "spatial_upscaler_x2_v1_1.safetensors",
    ]
    alternatives.extend(snapshot.glob("transformer-distilled-*.safetensors"))
    return all(
        not os.path.lexists(path)
        or _is_nonempty_snapshot_manifest_file(str(path), snap_dir)
        for path in alternatives
    )


def _catalog_snapshot_sha(repo_id: str, repo_root: str) -> str | None:
    """Use the catalog identity before considering mutable cache references."""
    from .model_aliases import resolve_revision

    return resolve_revision(repo_id) or _resolved_snapshot_sha(repo_root)


def _snapshot_is_complete_ltx25_model(repo_id: str) -> bool:
    """Resolve LTX-2.5's selected Hub snapshot and check its runtime files."""
    if repo_id != "MrMofer/ltx-2.5-mlx-q8":
        return False
    from huggingface_hub.constants import HF_HUB_CACHE

    repo_root = os.path.join(HF_HUB_CACHE, "models--MrMofer--ltx-2.5-mlx-q8")
    sha = _catalog_snapshot_sha(repo_id, repo_root)
    return sha is not None and _snapshot_is_complete_ltx25(
        os.path.join(repo_root, "snapshots", sha)
    )


def require_repo_cache_probe(repo_id: str) -> bool:
    """Check the cache and surface a blocked external-volume probe to callers."""

    return _is_repo_cached(repo_id, raise_on_probe_timeout=True)


def _snapshot_is_complete_whisper_model(repo_id: str) -> bool:
    """True when a pinned mlx-audio Whisper snapshot can be loaded locally.

    mlx-community Whisper checkpoints intentionally use ``weights.npz`` plus
    ``config.json`` and contain no ``model*.safetensors``. The text-model
    completeness probe therefore rejects a fully downloaded Whisper model.
    Keep this family-specific so an arbitrary NPZ file cannot make a text or
    unknown repository look runnable.
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        repo_root = os.path.join(
            HF_HUB_CACHE,
            f"models--{repo_id.replace('/', '--')}",
        )
        resolved_sha = _catalog_snapshot_sha(repo_id, repo_root)
        if resolved_sha is None:
            return False
        snap_dir = os.path.join(repo_root, "snapshots", resolved_sha)
        repo_root_real = os.path.realpath(repo_root)
        for name in ("config.json", "weights.npz"):
            path = os.path.join(snap_dir, name)
            if not os.path.isfile(path):
                return False
            # HF snapshot files normally point into this repo's own ``blobs``
            # directory. Do not let an unrelated local file satisfy the cache
            # gate through a crafted symlink.
            real = os.path.realpath(path)
            if (
                real != repo_root_real
                and not real.startswith(repo_root_real + os.sep)
                and not _is_repo_blob(path, repo_root)
            ):
                return False
            if os.path.getsize(path) <= 0:
                return False
        return True
    except Exception:
        return False


def _snapshot_is_complete_audio_model(
    repo_id: str, family: str, *, cache_dir: str | os.PathLike | None = None
) -> bool:
    """True when a pinned audio snapshot carries its family-appropriate weights.

    Audio repos do not share the text ``model*.safetensors`` layout, so the
    text probe would reject a fully-downloaded audio model. The weight file a
    given audio family expects varies:

      * Whisper (STT) historically ships ``weights.npz`` + ``config.json``
        with no safetensors; the ``whisper-large-v3-turbo`` upload ships
        ``weights.safetensors`` instead. Both count as runnable.
      * Kokoro (TTS) ships a single ``kokoro-v1_0.safetensors`` (the canonical
        base weights; sharded Kokoro layouts are out of #2406 scope).

    Mirror ``_snapshot_is_complete_whisper_model``: resolve the pinned sha,
    require ``config.json`` present + on-this-repo (no crafted symlink
    pointing outside), and require a non-empty, VERIFIED weight file for the
    family. Strict verified-filename-only matching: no speculative generic
    ``any(*.safetensors)`` acceptance, so an unrelated sharded/aux safetensors
    can never false-mark an upload as runnable. Unsupported families return
    False (out of scope; not over-routed).
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        repo_root = os.path.join(
            cache_dir if cache_dir is not None else HF_HUB_CACHE,
            f"models--{repo_id.replace('/', '--')}",
        )
        resolved_sha = _catalog_snapshot_sha(repo_id, repo_root)
        if resolved_sha is None:
            return False
        snap_dir = os.path.join(repo_root, "snapshots", resolved_sha)
        repo_root_real = os.path.realpath(repo_root)

        def _present(name: str) -> bool:
            path = os.path.join(snap_dir, name)
            if not os.path.isfile(path):
                return False
            # HF snapshot files normally point into this repo's own ``blobs``
            # directory. Do not let an unrelated local file satisfy the cache
            # gate through a crafted symlink.
            real = os.path.realpath(path)
            if (
                real != repo_root_real
                and not real.startswith(repo_root_real + os.sep)
                and not _is_repo_blob(path, repo_root)
            ):
                return False
            return os.path.getsize(path) > 0

        if not _present("config.json"):
            return False
        if family == "whisper":
            return _present("weights.npz") or _present("weights.safetensors")
        if family == "kokoro":
            return _present("kokoro-v1_0.safetensors")
        # Unsupported audio family with no verified weight layout: not
        # established runnable. Each family must be added explicitly with its
        # verified filename — no generic any-safetensors routing.
        return False
    except Exception:
        return False


def _snapshot_is_complete_split_model(repo_id: str) -> bool:
    """True if the resolved snapshot is a mlx-video component-split model whose
    EVERY declared component weight is cached — the non-text analogue of
    :func:`is_repo_cached` (which only knows mlx-lm's text
    ``model*.safetensors`` layout).

    Video-gen repos don't lay their weights out the way the text loader
    expects: they ship one ``<component>.safetensors`` per component at the
    snapshot root (CogVideoX-Fun → ``transformer`` / ``text_encoder`` / ``vae``;
    LTX-2.3 → ``transformer`` / ``connector`` / ``vae_decoder`` / ``vocoder`` /
    …), never a ``model*.safetensors``. ``is_repo_cached`` therefore reads a
    fully-cached video model as *weightless*, which would make
    :func:`is_weightless_stub` cry wolf ("config cached, weights missing —
    will download ~N GB") on every serve of an already-downloaded video model.

    Completeness, not mere presence (codex BLOCKING): we DON'T infer "non-text,
    weighted" from the presence of any stray ``.safetensors`` — that would
    misread (a) an interrupted multimodal *text* download whose vision tower
    landed before its shards, or (b) an interrupted *video* pull that has only
    one of its components. Instead we anchor on ``split_model.json`` — the
    mlx-video manifest that positively identifies the layout AND enumerates the
    exact component list — and require EVERY ``<component>.safetensors`` to be
    present and non-empty, exactly as :func:`_snapshot_is_complete` walks the
    text ``weight_map``. A text LLM never ships ``split_model.json``, so an
    incomplete text cache always falls through to :func:`is_repo_cached`; a
    partial video cache fails a component check and also falls through.

    ``model_index.json`` (bare diffusers pipeline manifest) is intentionally
    NOT accepted on its own: it names components but not their on-disk weight
    filenames (flat file vs ``component/`` subdir vs sharded — packaging
    dependent), so it can't be completeness-checked reliably here. Both rapid-
    mlx video families (CogVideoX-Fun, LTX-2.3) ship ``split_model.json``; a
    hypothetical manifest-less / index-only repo simply falls back to the
    (cosmetic) false alarm rather than risking a wrong suppression.

    Mirrors :func:`is_repo_cached`'s snapshot resolution (``refs/main`` →
    pinned sha) so both read the same on-disk snapshot. Returns ``False`` on
    any internal error so the caller defaults to the existing text-glob path.
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        repo_root = os.path.join(
            HF_HUB_CACHE,
            f"models--{repo_id.replace('/', '--')}",
        )
        resolved_sha = _catalog_snapshot_sha(repo_id, repo_root)
        if resolved_sha is None:
            return False
        snap_dir = os.path.join(repo_root, "snapshots", resolved_sha)
        if not os.path.isdir(snap_dir):
            return False

        manifest_path = os.path.join(snap_dir, "split_model.json")
        if not os.path.isfile(manifest_path):
            return False
        import json

        try:
            with open(manifest_path) as fh:
                manifest = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return False
        components = manifest.get("components") if isinstance(manifest, dict) else None
        # A manifest that names no components tells us nothing is complete.
        if not isinstance(components, list) or not components:
            return False

        repo_root_real = os.path.realpath(repo_root)
        for component in components:
            # Component names become ``<component>.safetensors`` at the
            # snapshot root; reject anything that could escape it.
            if not isinstance(component, str) or not component:
                return False
            if (
                os.path.isabs(component)
                or os.sep in component
                or "/" in component
                or ".." in component.split("/")
            ):
                return False
            fpath = os.path.join(snap_dir, f"{component}.safetensors")
            # Must be a real regular file (following the blob symlink), not a
            # directory named ``<component>.safetensors`` nor a dangling /
            # directory symlink — ``os.path.getsize`` alone reports a positive
            # size for a directory, so an empty ``vae.safetensors/`` dir would
            # otherwise pass. ``isfile`` follows symlinks and is False for
            # symlink→dir and dangling symlinks (codex round-5 MAJOR).
            if not os.path.isfile(fpath):
                return False
            # The file (via its blob symlink) must resolve inside this repo's
            # own cache dir — a symlink escaping elsewhere doesn't count.
            real = os.path.realpath(fpath)
            if (
                real != repo_root_real
                and not real.startswith(repo_root_real + os.sep)
                and not _is_repo_blob(fpath, repo_root)
            ):
                return False
            try:
                if os.path.getsize(fpath) <= 0:
                    return False
            except OSError:
                return False
        return True
    except Exception:
        return False


def split_model_local_snapshot(repo_id: str) -> str | None:
    """Snapshot directory for a verified-complete cached video repo, else ``None``.

    The component-split analogue of :func:`mflux_local_snapshot`, and it exists
    for the same reason: handing the loader a repo id makes huggingface_hub
    resolve the revision on every start, warm cache included, and that lookup
    has no deadline of its own — see :func:`call_with_deadline`.

    Gated on :func:`_snapshot_is_complete_split_model`, which walks the
    ``split_model.json`` component list, so a half-pulled checkpoint keeps
    downloading instead of being handed over as usable.
    """
    try:
        if not _snapshot_is_complete_split_model(repo_id):
            return None
        from huggingface_hub.constants import HF_HUB_CACHE

        repo_root = os.path.join(
            HF_HUB_CACHE,
            f"models--{repo_id.replace('/', '--')}",
        )
        resolved_sha = _catalog_snapshot_sha(repo_id, repo_root)
        if resolved_sha is None:
            return None
        snap_dir = os.path.join(repo_root, "snapshots", resolved_sha)
    except Exception:
        return None
    return snap_dir if os.path.isdir(snap_dir) else None


def _snapshot_is_complete_wan_model(repo_id: str) -> bool:
    """True when a ``WAN_REVISIONS``-pinned Wan checkpoint is cached & loadable.

    Wan video repos (``video/wan.py``'s ``WAN_REVISIONS``) are pinned to an
    exact commit sha, so ``snapshot_download(repo, revision=<sha>)`` caches
    under ``snapshots/<sha>`` WITHOUT advancing ``refs/main`` (exactly the
    ``IMAGE_MODEL_REVISIONS`` mflux case). The generic probes miss this warm
    cache: ``is_repo_cached`` resolves via ``refs/main``;
    :func:`_snapshot_is_complete_split_model` requires a ``split_model.json``
    manifest (Wan checkpoints ship none); :func:`_snapshot_is_complete_mflux_model`
    is image-gen-only. Without this, a warm-cached Wan snapshot reads as
    *weightless* / non-runnable and would re-download on every start.

    Deterministic, verified-filename-only completeness mirroring what
    ``mlx_video.models.wan_2.generate`` loads from ``model_dir``. The pinned
    checkpoints share the common encoder + VAE files (``config.json``,
    ``t5_encoder.safetensors``, ``vae.safetensors``); the diffusion transformer
    layout is **family-exact**, not inferred from whichever files happen to be
    present: the 5B checkpoints ship a single ``model.safetensors``, the A14B
    checkpoints ship ``high_noise_model.safetensors`` AND
    ``low_noise_model.safetensors``. A repo whose id does not indicate a known
    family (5B / A14B) fails closed rather than guessing, so an incomplete A14B
    snapshot with a stray ``model.safetensors`` is never accepted. No
    speculative generic ``*.safetensors``: an unrelated stray weight must not
    make the snapshot look runnable.

    Every file must be present, non-empty, and resolve **strictly inside the
    repo's own ``blobs`` directory** (HF snapshot leaves symlink into
    ``blobs/<etag>``). Requiring under ``blobs`` — not merely under the repo
    root — stops a snapshot from borrowing files from a sibling snapshot via a
    crafted symlink.

    Returns ``False`` for an unpinned / non-``WAN_REVISIONS`` repo, an
    unclassifiable family, or on any internal error, so the caller falls
    through to the generic probes.
    """
    try:
        from rapid_mlx.video.wan import WAN_REVISIONS

        pinned_revision = WAN_REVISIONS.get(repo_id)
        if pinned_revision is None or not isinstance(pinned_revision, str):
            # Not a registered pinned Wan checkpoint — not our lane.
            return False

        # The official 1.3B Desktop checkpoint uses a sharded Diffusers layout.
        # Its exact runtime closure is distinct from the preconverted 2.2
        # checkpoints below and must be checked directory-by-directory.
        required_names: tuple[str, ...]
        if repo_id == "Wan-AI/Wan2.1-T2V-1.3B-Diffusers":
            required_names = (
                "model_index.json",
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors.index.json",
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                "text_encoder/config.json",
                "text_encoder/model.safetensors.index.json",
                "text_encoder/model-00001-of-00005.safetensors",
                "text_encoder/model-00002-of-00005.safetensors",
                "text_encoder/model-00003-of-00005.safetensors",
                "text_encoder/model-00004-of-00005.safetensors",
                "text_encoder/model-00005-of-00005.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
                "tokenizer/special_tokens_map.json",
                "tokenizer/spiece.model",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
            )
        else:
            required_names = ()

        # Family-exact transformer layout, keyed off the repo id (matches the
        # four pinned checkpoints: 5B -> single, A14B -> dual). Fail closed on
        # an unclassifiable repo rather than inferring from file presence.
        repo_lower = repo_id.casefold()
        transformer_names: tuple[str, ...]
        if required_names:
            transformer_names = ()
        elif "a14b" in repo_lower:
            transformer_names = (
                "high_noise_model.safetensors",
                "low_noise_model.safetensors",
            )
        elif "5b" in repo_lower:
            transformer_names = ("model.safetensors",)
        else:
            return False

        from huggingface_hub.constants import HF_HUB_CACHE

        repo_root = os.path.join(
            HF_HUB_CACHE,
            f"models--{repo_id.replace('/', '--')}",
        )
        snap_dir = os.path.join(repo_root, "snapshots", pinned_revision)
        if not os.path.isdir(snap_dir):
            return False

        repo_root_real = os.path.realpath(repo_root)
        # HF snapshot leaves symlink into this repo's own ``blobs`` dir.
        blobs_prefix = repo_root_real + os.sep + "blobs" + os.sep

        def _on_repo(name: str) -> bool:
            path = os.path.join(snap_dir, name)
            if not os.path.isfile(path):
                return False
            if os.path.getsize(path) <= 0:
                return False
            real = os.path.realpath(path)
            # Must resolve strictly inside this repo's ``blobs`` — a symlink
            # escaping to blobs (or a file) elsewhere in the cache is rejected,
            # and so is borrowing from a sibling snapshot whose files live under
            # the same repo root but not under ``blobs``.
            return real.startswith(blobs_prefix) or _is_repo_blob(path, repo_root)

        if required_names:
            if not all(_on_repo(name) for name in required_names):
                return False
            # Presence + blob containment alone is not loadability. Runtime
            # routing (``video/wan_diffusers.py``) additionally validates the
            # exact component manifests, index cardinality/schema/safe shard
            # references and tokenizer artifacts — enforce the same contract
            # here so a corrupt-but-fully-present cache goes back through
            # repair/download instead of passing the gate and failing forever
            # at runtime. The layout probe alone still accepts arbitrary
            # source keys and raw non-safetensors shard bytes, so the
            # metadata-only artifact validator additionally proves every
            # index key maps through the production tensor mappers and every
            # shard is a safetensors container holding its indexed tensors,
            # without reading tensor payloads. This supplements the stricter
            # blob-containment checks above; it does not replace them.
            from pathlib import Path

            from rapid_mlx.video.wan_diffusers import (
                is_diffusers_wan21_layout,
                validate_wan21_checkpoint_artifacts,
            )

            snap_root = Path(snap_dir)
            if not is_diffusers_wan21_layout(snap_root):
                return False
            return validate_wan21_checkpoint_artifacts(snap_root)
        transformer_ok = all(_on_repo(n) for n in transformer_names)
        return (
            transformer_ok
            and _on_repo("config.json")
            and _on_repo("t5_encoder.safetensors")
            and _on_repo("vae.safetensors")
        )
    except Exception:
        return False


#: Repos whose weights must resolve to an exact, previously-verified commit,
#: mirroring ``video/wan.py``'s ``WAN_REVISIONS``. Without this, an alias
#: only ever resolves whatever ``refs/main`` currently points to (see
#: ``_resolved_snapshot_sha``) — an upstream force-push or account
#: compromise on the repo would silently change the weights a fresh pull
#: (or a not-yet-cached machine) fetches next, with nothing here to notice.
#: A repo absent from this map is unpinned and falls through to today's
#: behavior; one present here is refused unless the resolved snapshot
#: matches exactly (see the check in ``_mflux_snapshot_dir``).
HIDREAM_O1_REPO = "mlx-community/HiDream-O1-Image-Dev-mlx-bf16"
HIDREAM_O1_REVISION = "33c7a00bce8e3410304f83ec408a15a1eb6782df"
HIDREAM_O1_DATA_FILES = (
    "model.safetensors",
    "extras/custom_heads.safetensors",
    "config.json",
    "generation_config.json",
    "chat_template.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
)
SDXL_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
SDXL_DATA_FILES = (
    "LICENSE.md",
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer_2/merges.txt",
    "tokenizer_2/special_tokens_map.json",
    "tokenizer_2/tokenizer_config.json",
    "tokenizer_2/vocab.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json",
    "text_encoder_2/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
)
SD35_REPO = "argmaxinc/mlx-stable-diffusion-3.5-large-4bit-quantized"
SD35_REVISION = "0f92f6c2a9f9e1abc6738209e87ac22b049a7d26"
SD35_DATA_FILES = (
    "config.json",
    "sd3.5_large_4bit_quantized.safetensors",
)
SD35_SHARED_REPO = "argmaxinc/stable-diffusion"
SD35_SHARED_REVISION = "7b7a9946015fe6ae602464dfc026c19f6b6306f9"
SD35_SHARED_DATA_FILES = (
    "clip_l/config.json",
    "clip_l/model.fp16.safetensors",
    "clip_g/config.json",
    "clip_g/model.fp16.safetensors",
    "tokenizer_l/vocab.json",
    "tokenizer_l/merges.txt",
    "tokenizer_g/vocab.json",
    "tokenizer_g/merges.txt",
    "t5/t5xxl.safetensors",
)
SD35_T5_TOKENIZER_REPO = "google/t5-v1_1-xxl"
SD35_T5_TOKENIZER_REVISION = "3db67ab1af984cf10548a73467f0e5bca2aaaeb2"
SD35_T5_TOKENIZER_DATA_FILES = (
    "config.json",
    "special_tokens_map.json",
    "spiece.model",
    "tokenizer_config.json",
)

BONSAI_IMAGE_REPO = "prism-ml/bonsai-image-ternary-4B-mlx-2bit"
BONSAI_IMAGE_REVISION = "2c24c81b934a658ba5590cf39088ba929985b4a8"
BONSAI_IMAGE_DATA_FILES = (
    "LICENSE",
    "NOTICE.md",
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder-mlx-4bit/added_tokens.json",
    "text_encoder-mlx-4bit/config.json",
    "text_encoder-mlx-4bit/merges.txt",
    "text_encoder-mlx-4bit/model.safetensors",
    "text_encoder-mlx-4bit/model.safetensors.index.json",
    "text_encoder-mlx-4bit/special_tokens_map.json",
    "text_encoder-mlx-4bit/tokenizer.json",
    "text_encoder-mlx-4bit/tokenizer_config.json",
    "text_encoder-mlx-4bit/vocab.json",
    "tokenizer/added_tokens.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "transformer-packed-mflux/config.json",
    "transformer-packed-mflux/diffusion_pytorch_model.safetensors",
    "transformer-packed-mflux/quantization_config.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)

# Share the video text encoder pin and shard inventory so warm caches are reused.
from .video.minimax_h3 import FILES as _H3_FILES
from .video.minimax_h3 import REPO as MINIMAX_H3_TEXT_REPO
from .video.minimax_h3 import REVISION as MINIMAX_H3_TEXT_REVISION

MINIMAX_H3_IMAGE_REPO = "MiniMaxAI/MiniMax-H3-Image"
MINIMAX_H3_IMAGE_REVISION = "5f90473023975e6271b0ed1dd84c4e88e4bbc6d3"
MINIMAX_H3_IMAGE_DATA_FILES = (
    "LICENSE",
    "model_index.json",
    "pdd_config.json",
    "scheduler/scheduler_config.json",
    *(
        f"tokenizer/{name}"
        for name in (
            "merges.txt",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        )
    ),
    *(
        f"processor/{name}"
        for name in (
            "chat_template.json",
            "merges.txt",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "vocab.json",
        )
    ),
    "transformer_diffusers/config.json",
    "transformer_diffusers/diffusion_pytorch_model.safetensors.index.json",
    *(
        f"transformer_diffusers/diffusion_pytorch_model-{i:05d}-of-00012.safetensors"
        for i in range(1, 13)
    ),
    "vae_diffusers/config.json",
    "vae_diffusers/diffusion_pytorch_model.safetensors",
)
# Tokenization comes from the primary snapshot; only config and weights are read here.
MINIMAX_H3_IMAGE_TEXT_FILES = tuple(
    name
    for name in _H3_FILES
    if name.startswith("text_encoder/")
    and (
        name == "text_encoder/config.json"
        or name.endswith((".safetensors", ".safetensors.index.json"))
    )
)

IMAGE_MODEL_DATA_FILES: dict[str, tuple[str, ...]] = {
    MINIMAX_H3_IMAGE_REPO: MINIMAX_H3_IMAGE_DATA_FILES,
    HIDREAM_O1_REPO: HIDREAM_O1_DATA_FILES,
    SDXL_REPO: SDXL_DATA_FILES,
    BONSAI_IMAGE_REPO: BONSAI_IMAGE_DATA_FILES,
    SD35_REPO: SD35_DATA_FILES,
}

# Upstream deleted and re-created both mflux-community repositories below on
# 2026-10-11, so their previously pinned commits return 404 and every cold
# pull failed with RevisionNotFoundError (issue #4992). The re-created builds
# keep the same weight files, tensor names, shapes, dtypes and quantization,
# except that the FLUX.1 schnell transformer adds the 12 KiB
# ``norm_out.linear.bias`` tensor the earlier build omitted (mflux maps it).
# The safetensors metadata now records mflux 0.22.0. The re-created
# ``qwen-image-mflux-q6`` now carries the original Qwen/Qwen-Image weights
# (the earlier build had carried the Qwen-Image-2512 transformer). No alias
# serves it any more -- ``qwen-image`` resolves to the same pinned Qwen Image
# 2.1 checkpoint as ``qwen-image-2.1`` -- but the pin stays so a caller that
# names the repository directly still gets a vouched-for commit. A snapshot
# cached at an old pin is not vouched for, so it downloads the new pin once.
IMAGE_MODEL_REVISIONS: dict[str, str] = {
    MINIMAX_H3_IMAGE_REPO: MINIMAX_H3_IMAGE_REVISION,
    "Runpod/FLUX.2-klein-4B-mflux-4bit": "7ee1b3aa8178a1240050490072196a57da2bf2a9",
    "mflux-community/flux-1-schnell-mflux-q4": "df1dada0a0e25bb8df6e1f7e4664959bf9ab86ce",
    "mflux-community/flux2-klein-4b-mflux-bf16": "4d8e1bae8eb47c7766705de2cda7dabd6cc4ba67",
    "mflux-community/qwen-image-mflux-q6": "f57c43e57ecc0eef7b08092d660eda8afe7fc6cc",
    "mlx-community/Qwen-Image-2.1-mflux-q4": "746a58556820933a2df5c75887a2570f1ad200c0",
    "Qwen/Qwen-Image-2.1": "790c92633540aa0cb11d9abf19eb46d861714758",
    "Qwen/Qwen-Image-2.1-Turbo": "fc13ba1986fcb905854dc8de2f52eee395f49b5b",
    "OsaurusAI/Qwen-Image-Edit-mflux-q8": "a458969f2a612433cf036bfc3d8d818ceba29fab",
    "black-forest-labs/flux-3-image-klein": "09561231f44e41381c461caf53d5452005a60ac9",
    "black-forest-labs/flux-3-image-klein-base": "a83ce283b1daa2f3d782645ae7b06c8e73af1b41",
    HIDREAM_O1_REPO: HIDREAM_O1_REVISION,
    SDXL_REPO: SDXL_REVISION,
    BONSAI_IMAGE_REPO: BONSAI_IMAGE_REVISION,
    SD35_REPO: SD35_REVISION,
}

# Some native image checkpoints intentionally reuse separately published text
# assets. Each dependency is pinned and allowlisted exactly like the primary;
# runtime code receives only verified local snapshot directories.
IMAGE_MODEL_RUNTIME_ASSETS: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {
    MINIMAX_H3_IMAGE_REPO: (
        (MINIMAX_H3_TEXT_REPO, MINIMAX_H3_TEXT_REVISION, MINIMAX_H3_IMAGE_TEXT_FILES),
    ),
    SD35_REPO: (
        (SD35_SHARED_REPO, SD35_SHARED_REVISION, SD35_SHARED_DATA_FILES),
        (
            SD35_T5_TOKENIZER_REPO,
            SD35_T5_TOKENIZER_REVISION,
            SD35_T5_TOKENIZER_DATA_FILES,
        ),
    ),
}


def image_runtime_assets_for(
    repo_id: str,
) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    """Pinned auxiliary data repositories required by an image checkpoint."""

    return IMAGE_MODEL_RUNTIME_ASSETS.get(repo_id, ())


def pinned_image_snapshot(repo_id: str) -> str | None:
    """Return a complete exact-revision image-data snapshot, else ``None``."""

    revision = IMAGE_MODEL_REVISIONS.get(repo_id)
    files = IMAGE_MODEL_DATA_FILES.get(repo_id)
    if revision is None or files is None:
        # Auxiliary repos intentionally stay OUT of IMAGE_MODEL_DATA_FILES:
        # registering them as primary models would make a direct
        # ``rapid-mlx pull <aux-repo>`` silently fetch only this backend's
        # subset instead of preserving the generic whole-repository behavior.
        for assets in IMAGE_MODEL_RUNTIME_ASSETS.values():
            for asset_repo, asset_revision, asset_files in assets:
                if asset_repo == repo_id:
                    revision, files = asset_revision, asset_files
                    break
            if revision is not None and files is not None:
                break
    if revision is None or files is None:
        return None
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return None
    cache_repo_root = os.path.join(
        HF_HUB_CACHE, f"models--{repo_id.replace('/', '--')}"
    )
    repo_root = os.path.realpath(cache_repo_root)
    snapshot = os.path.join(repo_root, "snapshots", revision)
    if not os.path.isdir(snapshot):
        return None
    for relative in files:
        candidate = os.path.join(snapshot, *relative.split("/"))
        real = os.path.realpath(candidate)
        if (
            real != repo_root
            and not real.startswith(repo_root + os.sep)
            and not _is_repo_blob(candidate, cache_repo_root)
        ):
            return None
        try:
            if not os.path.isfile(candidate) or os.path.getsize(candidate) <= 0:
                return None
        except OSError:
            return None
    return snapshot


# Most mflux checkpoints have one tokenizer and one text encoder. FLUX.1
# schnell carries a second of each; validating only the common subset would
# let an interrupted first download reach the runtime and fail much later.
_MFLUX_EXTRA_TOKENIZERS: dict[str, tuple[str, ...]] = {
    "mflux-community/flux-1-schnell-mflux-q4": ("tokenizer_2",),
}
_MFLUX_TOKENIZER_DIRS: dict[str, tuple[str, ...]] = {
    "black-forest-labs/flux-3-image-klein": ("text_encoder",),
    "black-forest-labs/flux-3-image-klein-base": ("text_encoder",),
    # Official Qwen 2.1 stores its Qwen3-VL tokenizer under processor/.
    "Qwen/Qwen-Image-2.1": ("processor",),
    "Qwen/Qwen-Image-2.1-Turbo": ("processor",),
    "mlx-community/Qwen-Image-2.1-mflux-q4": ("processor",),
}
_MFLUX_EXTRA_COMPONENTS: dict[str, tuple[str, ...]] = {
    "mflux-community/flux-1-schnell-mflux-q4": ("text_encoder_2",),
}
# Most curated mflux checkpoints shard every component behind
# ``model.safetensors.index.json``.  The pinned Klein BF16 package follows the
# standard Diffusers single-file spelling for its transformer and VAE instead.
# Keep this exception revision-bound through ``IMAGE_MODEL_REVISIONS`` rather
# than accepting an arbitrary lone safetensors file from every repository.
_MFLUX_SINGLE_FILE_COMPONENTS: dict[str, dict[str, str]] = {
    "black-forest-labs/flux-3-image-klein": {
        "vae": "diffusion_pytorch_model.safetensors"
    },
    "black-forest-labs/flux-3-image-klein-base": {
        "vae": "diffusion_pytorch_model.safetensors"
    },
    "mflux-community/flux2-klein-4b-mflux-bf16": {
        "transformer": "diffusion_pytorch_model.safetensors",
        "vae": "diffusion_pytorch_model.safetensors",
    },
    "Qwen/Qwen-Image-2.1": {
        "vae": "diffusion_pytorch_model.safetensors",
    },
    # The distilled Turbo checkpoint ships its Qwen3-VL encoder as one
    # unsharded ``model.safetensors`` with no index.
    "Qwen/Qwen-Image-2.1-Turbo": {
        "text_encoder": "model.safetensors",
        "vae": "diffusion_pytorch_model.safetensors",
    },
}
_MFLUX_INDEX_FILES: dict[str, dict[str, str]] = {
    "black-forest-labs/flux-3-image-klein": {
        "transformer": "diffusion_pytorch_model.safetensors.index.json"
    },
    "black-forest-labs/flux-3-image-klein-base": {
        "transformer": "diffusion_pytorch_model.safetensors.index.json"
    },
    "Qwen/Qwen-Image-2.1": {
        "transformer": "diffusion_pytorch_model.safetensors.index.json",
    },
    "Qwen/Qwen-Image-2.1-Turbo": {
        "transformer": "diffusion_pytorch_model.safetensors.index.json",
    },
}


def _mflux_snapshot_dir(repo_id: str) -> tuple[str, str] | None:
    """``(repo_root, snapshot_dir)`` for a registered image-gen repo, or ``None``.

    ``None`` means "no verdict is possible here" — not an image-gen alias, no
    cache under it, or an ambiguous set of unpinned snapshots. Every caller
    treats that as "let the normal online path run".

    Shared by :func:`mflux_missing_weights` (which asks "is what's here
    complete?") and :func:`mflux_local_snapshot` (which asks "where is it?"),
    so the two can never disagree about *which* snapshot they are talking about.
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        from rapid_mlx.model_aliases import resolve_profile
    except ImportError:
        return None

    profile = resolve_profile(repo_id)
    if profile is None or profile.modality != "image-gen":
        return None

    repo_root = os.path.join(
        HF_HUB_CACHE,
        f"models--{repo_id.replace('/', '--')}",
    )
    pinned_revision = IMAGE_MODEL_REVISIONS.get(repo_id)
    if pinned_revision is not None:
        # A pinned repo's contract is "this exact commit, however it got
        # cached" — go straight to snapshots/<pinned_revision> rather than
        # through refs/main. snapshot_download(..., revision=<commit SHA>)
        # (used for a cold pull of a pinned repo) caches the commit under
        # its own snapshot directory WITHOUT necessarily moving refs/main
        # — that ref only advances when a branch name is resolved — so
        # resolving through it would never recognize a freshly pinned
        # download and would re-download on every subsequent warm start.
        snap_dir = os.path.join(repo_root, "snapshots", pinned_revision)
        return (repo_root, snap_dir) if os.path.isdir(snap_dir) else None

    resolved_sha = _catalog_snapshot_sha(repo_id, repo_root)
    if resolved_sha is None:
        # An interrupted first download can leave component indexes and
        # shards behind before huggingface_hub commits refs/main.  With one
        # mflux-shaped snapshot there is no ambiguity, so inspect it rather
        # than letting the loader consume a partial checkpoint.  Never choose
        # among multiple unpinned snapshots: an older complete snapshot could
        # otherwise mask the interrupted one.
        snapshots_root = os.path.join(repo_root, "snapshots")
        try:
            candidates = [
                name
                for name in os.listdir(snapshots_root)
                if os.path.isdir(os.path.join(snapshots_root, name))
            ]
        except OSError:
            return None
        if len(candidates) != 1:
            return None
        candidate_dir = os.path.join(snapshots_root, candidates[0])
        if not any(
            os.path.lexists(
                os.path.join(candidate_dir, component, "model.safetensors.index.json")
            )
            for component in ("transformer", "text_encoder", "vae")
        ):
            return None
        resolved_sha = candidates[0]
    snap_dir = os.path.join(repo_root, "snapshots", resolved_sha)
    if not os.path.isdir(snap_dir):
        return None
    return repo_root, snap_dir


def mflux_local_snapshot(repo_id: str) -> str | None:
    """Snapshot directory for a verified-complete cached mflux repo, else ``None``.

    Handing mflux this directory instead of the bare repo id keeps a warm start
    entirely off the network. mflux resolves a repo id through
    ``huggingface_hub``, whose revision lookup carries no timeout at all
    (``HfApi.repo_info`` passes ``timeout=None`` into an ``httpx.Client`` built
    with ``timeout=None``), so on a hostile DNS path it does not fail fast — it
    sits in SYN_SENT while the UI shows "Starting".

    Deliberately NOT implemented as ``snapshot_download(local_files_only=True)``.
    That asks whether the *whole repo* is present, and judges it against HF's
    cached tree listing — which names files the mirror never fetches. A complete
    mflux checkpoint pulled through the R2 mirror fails that check on
    ``.DS_Store`` / ``README.md`` / ``.gitattributes`` and would silently keep
    the network round-trip this exists to remove (measured on
    ``filipstrand/Z-Image-Turbo-mflux-4bit``). :func:`mflux_missing_weights` asks
    the question that actually matters — are the weights mflux will load all
    here — so gate on that and resolve the directory from the cache layout.

    ``None`` on every uncertain path, so the caller falls back to today's
    behavior rather than pointing the loader at a checkpoint we can't vouch for.
    That includes the unexpected errors :func:`mflux_missing_weights` propagates
    on purpose: swallowing them costs only this optimization, and the image
    engine calls that function directly in ``_verify_weights_complete`` — ahead
    of the build that reaches this one — so a real bug still surfaces there.
    """
    try:
        if mflux_missing_weights(repo_id) != []:
            return None
        resolved = _mflux_snapshot_dir(repo_id)
    except Exception:
        return None
    if resolved is None:
        return None
    return resolved[1]


def mflux_missing_weights(repo_id: str) -> list[str] | None:
    """Snapshot-relative paths of mflux weight files that are absent or empty.

    ``[]`` means every file the component indexes name is present and
    non-empty. A non-empty list names what is missing, which is exactly what
    an error message needs to be actionable.

    ``None`` is the third state, and the reason this returns a list rather
    than a bool: *no verdict*. It means ``repo_id`` is not a registered
    image-gen alias, or nothing is cached under it yet — in which case mflux
    pulls the whole snapshot itself and there is no partial checkpoint to
    guard against. Callers that gate on this MUST treat ``None`` as "let it
    through": a missing dependency or an unreadable cache is an environment
    problem, and reporting it as a corrupt model would send the user off to
    re-download perfectly good weights.

    Only expected filesystem/JSON errors are absorbed into ``None``; anything
    else propagates so a real bug surfaces as a stack trace rather than a
    phantom "your model is broken".
    """
    resolved = _mflux_snapshot_dir(repo_id)
    if resolved is None:
        return None
    repo_root, snap_dir = resolved

    repo_root_real = os.path.realpath(repo_root)

    def _is_nonempty_repo_file(path: str) -> bool:
        if not os.path.isfile(path):
            return False
        real = os.path.realpath(path)
        if (
            real != repo_root_real
            and not real.startswith(repo_root_real + os.sep)
            and not _is_repo_blob(path, repo_root)
        ):
            return False
        try:
            return os.path.getsize(path) > 0
        except OSError:
            return False

    import json

    missing: list[str] = []

    runtime_data_files = IMAGE_MODEL_DATA_FILES.get(repo_id)
    if runtime_data_files is not None:
        # Vendored backends have an explicit, revision-pinned data contract
        # rather than an mflux component index. Validate every consumed file;
        # repository scripts and samples are deliberately never downloaded.
        missing = [
            relative
            for relative in runtime_data_files
            if not _is_nonempty_repo_file(os.path.join(snap_dir, *relative.split("/")))
        ]
        for asset_repo, revision, _files in image_runtime_assets_for(repo_id):
            if pinned_image_snapshot(asset_repo) is None:
                missing.append(f"{asset_repo}@{revision}")
        return missing

    # All supported mflux families use these common components. Some
    # checkpoints add family-specific encoders/tokenizers, which are part of
    # the same completeness contract.
    tokenizers = _MFLUX_TOKENIZER_DIRS.get(
        repo_id, ("tokenizer",)
    ) + _MFLUX_EXTRA_TOKENIZERS.get(repo_id, ())
    for tokenizer in tokenizers:
        tokenizer_rel = f"{tokenizer}/tokenizer.json"
        if not _is_nonempty_repo_file(os.path.join(snap_dir, tokenizer_rel)):
            missing.append(tokenizer_rel)

    components = ("transformer", "text_encoder", "vae") + _MFLUX_EXTRA_COMPONENTS.get(
        repo_id, ()
    )
    for component in components:
        component_dir = os.path.join(snap_dir, component)
        single_file = _MFLUX_SINGLE_FILE_COMPONENTS.get(repo_id, {}).get(component)
        if single_file is not None:
            single_rel = f"{component}/{single_file}"
            if not _is_nonempty_repo_file(os.path.join(component_dir, single_file)):
                missing.append(single_rel)
            continue
        index_file = _MFLUX_INDEX_FILES.get(repo_id, {}).get(
            component, "model.safetensors.index.json"
        )
        index_rel = f"{component}/{index_file}"
        index_path = os.path.join(component_dir, index_file)
        if not _is_nonempty_repo_file(index_path):
            missing.append(index_rel)
            continue
        try:
            with open(index_path) as fh:
                index = json.load(fh)
        except (OSError, json.JSONDecodeError):
            # An index we cannot parse cannot vouch for its shards. Naming it
            # keeps the component fail-closed without pretending to know which
            # weight files it would have listed.
            missing.append(index_rel)
            continue
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            missing.append(index_rel)
            continue
        shard_values = weight_map.values()
        if not all(isinstance(v, str) for v in shard_values):
            # A non-string value (list, number, null) is enough to make
            # ``set()``/``sorted()`` below raise instead of returning a verdict.
            # An index that cannot name its shards as plain strings cannot vouch
            # for them either, so fail the component closed before deduping.
            missing.append(index_rel)
            continue
        for shard in sorted(set(shard_values)):
            if (
                not shard.endswith(".safetensors")
                or os.path.basename(shard) != shard
                or shard in (".", "..")
            ):
                # Path traversal guard: refuse to act on a hostile index at
                # all rather than probing the path it names.
                missing.append(index_rel)
                break
            if not _is_nonempty_repo_file(os.path.join(component_dir, shard)):
                missing.append(f"{component}/{shard}")
    return missing


def _snapshot_is_complete_mflux_model(repo_id: str) -> bool:
    """True when a registered image-gen repo has every mflux weight shard.

    mflux checkpoints keep independent sharded indexes below ``transformer/``,
    ``text_encoder/``, and ``vae/``. They therefore satisfy neither the text
    ``model*.safetensors`` probe nor mlx-video's ``split_model.json`` probe.

    Best-effort boolean for the ``ls``-style callers that only render a
    cached/not-cached column, where "cannot tell" and "incomplete" are the
    same pixel. Anything that gates *behaviour* wants
    :func:`mflux_missing_weights` and its three states instead.
    """
    try:
        return mflux_missing_weights(repo_id) == []
    except Exception:
        return False


def is_weightless_stub(repo_id: str) -> bool:
    """True if ``repo_id``'s config is cached but its weight shards are NOT.

    The "config-only stub" state (0.10.16 dogfood finding ⑥):
    ``config.json`` (and often the tokenizer) sit in the HF cache — from a
    metadata-only ``AutoConfig`` / ``mlx-vlm`` config probe, or an
    interrupted pull that fetched the small files first — while
    ``model*.safetensors`` are absent. To the user the model *looks*
    cached, so ``rapid-mlx serve <alias>`` silently kicks off a multi-GB
    download they didn't expect. (A warm cache commonly holds ~20 Gemma-4
    repos in exactly this state.)

    Distinct from :func:`is_repo_cached`, which is ``False`` for BOTH a
    stub AND a totally-absent repo. This narrows to the stub case so a
    caller can surface "config cached, weights missing — will download"
    instead of a generic notice. Local paths and never-touched repos
    return ``False``.

    Non-text scope (video-gen false-alarm fix): the underlying weight
    probe is mlx-lm's text glob ``model*.safetensors``, which video-gen /
    diffusers repos never satisfy (their weights are component files like
    ``transformer.safetensors`` / ``vae.safetensors``). A fully-cached
    video model would therefore look weightless and mis-fire this notice on
    every serve. :func:`_snapshot_is_complete_split_model` validates the
    mlx-video ``split_model.json`` component manifest so the stub notice
    stays scoped to genuinely-incomplete caches.

    Returns ``False`` on any internal error — a best-effort diagnostic
    must never break an otherwise-fine serve.
    """
    try:
        if os.path.exists(repo_id):
            return False
        from huggingface_hub import try_to_load_from_cache

        # ``try_to_load_from_cache`` returns a str path when the file is
        # in the cache, the ``_CACHED_NO_EXIST`` sentinel when it's known
        # absent, or ``None`` when the repo/file was never fetched. Only
        # a real cached path (str) counts as "config present".
        cached_config = try_to_load_from_cache(repo_id, "config.json")
        if not isinstance(cached_config, str):
            return False
        # A component-split non-text model (video-gen) stores its weights as
        # per-component files the text glob can't see. If its split_model.json
        # manifest lists components and EVERY one is cached, the weights are
        # present — not a stub. Check this BEFORE the text-glob probe so a
        # fully-cached video model doesn't mis-fire the notice.
        if (
            _snapshot_is_complete_split_model(repo_id)
            or _snapshot_is_complete_mflux_model(repo_id)
            or _snapshot_is_complete_ltx25_model(repo_id)
        ):
            return False
        # Config is on disk; the stub is exactly "config present but the
        # loader's weight glob (model*.safetensors) is not satisfied".
        return not is_repo_cached(repo_id)
    except Exception:
        return False


def weightless_stub_notice(repo_id: str) -> str | None:
    """One-line pre-serve notice when ``repo_id`` is a weightless stub.

    Returns a human-readable heads-up string when
    :func:`is_weightless_stub` is True (config cached, weight shards
    missing), else ``None``. Purely informational: the caller prints it
    BEFORE the normal download path runs; it does NOT gate or change
    download behaviour (finding ⑥ asks only to surface the surprise, not
    block it).

    Deliberately size-FREE: computing a byte figure here would fire a
    SECOND synchronous HF metadata request on the startup path, redundant
    with the download path's own size lookup (``_ensure_model_downloaded``)
    and adding latency before boot. The download reports its own progress,
    so the notice just names the surprise without a round-trip.
    """
    if not is_weightless_stub(repo_id):
        return None
    return (
        f"  Note: {repo_id} has its config cached but its model weights are "
        f"missing — serving will start by downloading the missing weights first."
    )


def confirm_or_abort(
    repo_id: str,
    estimated_bytes: int | None,
    *,
    threshold_bytes: int = 10 * 1024**3,  # 10 GiB
    auto_yes_env: str = "RAPID_MLX_AUTO_PULL",
    logfile_hint: str | None = None,
    suggest_pull: bool = True,
) -> bool:
    """Interactive gate before a large model download begins.

    Returns ``True`` (proceed) without prompting when:

    * the env var ``auto_yes_env`` is set to a truthy value
      (``"1"``/``"true"``/``"yes"``, case-insensitive), OR
    * ``sys.stdin`` is not a TTY (scripts/CI), OR
    * ``estimated_bytes`` is below ``threshold_bytes``.

    When the size estimate is ``None`` (HF lookup failed) we print a
    heads-up but proceed — blocking on a transient API failure would be
    worse than the silent-download problem we're trying to fix.

    Prompt default is Y (``[Y/n]``): the user already typed a subcommand
    naming a specific alias, so pressing Enter is treated as confirmation.
    Only an explicit ``n``/``no`` (case-insensitive) — or Ctrl-C, which is
    mapped to ``n`` internally — triggers the abort hint and
    ``sys.exit(1)``. EOF on stdin is treated as Enter (proceed).
    """
    # Env override always wins.
    if env_truthy(auto_yes_env):
        return True

    # Non-interactive: never block; we already burned the user's time
    # if they piped a script that didn't pass --auto-pull.
    if not sys.stdin.isatty():
        return True

    # Unknown size → noisy heads-up but proceed. We get here when the
    # HF metadata API is down or the repo is gated; either way the
    # actual download will surface its own error if there is one.
    if estimated_bytes is None:
        print()
        print(f"  About to download {repo_id}")
        print("    Estimated size: unknown (HF metadata lookup failed)")
        print(
            "    Proceeding without confirmation. Set "
            f"{auto_yes_env}=1 to silence this notice."
        )
        print()
        return True

    # Small downloads don't deserve interruption.
    if estimated_bytes < threshold_bytes:
        return True

    size_str = _format_size(estimated_bytes)
    print()
    print(f"  About to download {repo_id}")
    print(f"    Estimated size: {size_str} (this may take a while on first run)")
    if logfile_hint:
        print(f"    Download progress will appear in {logfile_hint}; tail it to watch.")
    print()
    # Default Y — the user explicitly invoked a subcommand on a specific
    # alias ("rapid-mlx serve qwen…", "rapid-mlx share gemma…"); intent
    # to use that model is clear. Pressing Enter shouldn't punish them
    # with an abort. Ctrl-C still cancels.
    exit_reason = "declined_download"
    try:
        answer = input("  Continue? [Y/n]: ").strip().lower()
    except EOFError:
        answer = ""  # equivalent to Enter
    except KeyboardInterrupt:
        answer = "n"  # explicit user cancel
        exit_reason = "user_interrupt"

    if answer in {"n", "no"}:
        print(
            f"  Aborted. Use 'rapid-mlx pull {repo_id}' to download separately, "
            f"or set {auto_yes_env}=1 to skip this prompt."
            if suggest_pull
            else f"  Aborted. Set {auto_yes_env}=1 to skip this prompt."
        )
        exc = SystemExit(1)
        from rapid_mlx.telemetry.server_start import set_exit_reason

        set_exit_reason(exit_reason, exc=exc)
        raise exc
    return True
