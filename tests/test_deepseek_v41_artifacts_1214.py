from __future__ import annotations

import errno
import hashlib
import logging
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from rapid_mlx import _mirror, model_aliases
from rapid_mlx.models.deepseek_v41_native import artifacts, artifacts_1214

DEFAULT_ROOTS = model_aliases.DEFAULT_EXTERNAL_MODEL_ROOTS


@pytest.fixture
def snapshots(tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    monkeypatch.setattr(_mirror, "_hf_cache_root", lambda: cache)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    roles = {}
    roots = {}
    repo_files = {}
    for role in ("target", "draft", "tokenizer"):
        component = getattr(artifacts_1214.FLASH_1214, role)
        key = (component.repo, component.revision)
        root = cache / f"models--{component.repo.replace('/', '--')}" / "snapshots"
        root /= component.revision
        root.mkdir(parents=True, exist_ok=True)
        roots[key] = root
        source = repo_files.setdefault(key, {"unrelated.gguf": b"ignore"})
        files = []
        for file in component.files:
            payload = file.name.encode()
            source[file.name] = payload
            files.append(
                replace(
                    file, size=len(payload), sha256=hashlib.sha256(payload).hexdigest()
                )
            )
        roles[role] = replace(component, files=tuple(files))

    inventory = replace(artifacts_1214.FLASH_1214, **roles)
    monkeypatch.setattr(artifacts_1214, "FLASH_1214", inventory)
    return inventory, roots, repo_files


def _cache_selected_files(root, source, names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source[name])


@pytest.fixture
def warm_cache(snapshots):
    inventory, roots, repo_files = snapshots
    for key, files in inventory.snapshot_groups().items():
        _cache_selected_files(
            roots[key], repo_files[key], [file.name for file in files]
        )
    return snapshots


def _populate_external(snapshots, root, *, flat=False):
    inventory, _, repo_files = snapshots
    for key, files in inventory.snapshot_groups().items():
        for file in files:
            path = root / key[0] / (Path(file.name).name if flat else file.name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(repo_files[key][file.name])


def _unexpected_download(*args, **kwargs):
    pytest.fail("used the download helper")


@pytest.mark.parametrize("layout", ["nested", "flat", "default"])
def test_complete_external_selection(snapshots, tmp_path, monkeypatch, caplog, layout):
    inventory, _, _ = snapshots
    root = tmp_path / "external"
    if layout == "default":
        monkeypatch.setattr(
            model_aliases, "DEFAULT_EXTERNAL_MODEL_ROOTS", DEFAULT_ROOTS
        )
        root = Path(DEFAULT_ROOTS[0]).expanduser()
    else:
        monkeypatch.setenv("RAPID_MLX_EXTRA_MODEL_ROOTS", str(root))
    _populate_external(snapshots, root, flat=layout == "flat")
    monkeypatch.setattr(_mirror, "pinned_snapshot_download", _unexpected_download)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    caplog.set_level(logging.INFO, logger=artifacts_1214.__name__)

    with monkeypatch.context() as probe:
        probe.setattr(
            artifacts, "_sha256", lambda _: pytest.fail("hashed during status")
        )
        assert artifacts_1214.flash_1214_cache_status().missing_bytes == 0
    resolved = artifacts_1214.resolve_flash_1214_paths()
    gguf = root / inventory.target.repo
    assert resolved.target_shards == tuple(
        gguf / (Path(file.name).name if layout == "flat" else file.name)
        for file in inventory.target.files
    )
    assert resolved.draft_path == gguf / inventory.draft.files[0].name
    assert resolved.tokenizer_dir == root / inventory.tokenizer.repo
    assert sum(str(gguf) in message for message in caplog.messages) == 1
    assert not list(root.rglob("*verified*"))


def test_external_selection_is_available_to_info_and_pull(
    snapshots, tmp_path, monkeypatch, capsys
):
    from rapid_mlx import cli

    inventory, _, _ = snapshots
    root = tmp_path / "external"
    _populate_external(snapshots, root)
    # A generic model directory probe must preserve the 1214 product identity.
    (root / inventory.target.repo / "model.safetensors").write_bytes(b"unrelated")
    monkeypatch.setenv("RAPID_MLX_EXTRA_MODEL_ROOTS", str(root))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("RAPID_MLX_DISABLE_MODEL_DOWNLOADS", "1")
    monkeypatch.setenv("RAPID_MLX_DISABLE_VERSION_CHECK", "1")
    # The pull gate records the admitted download here for servers it starts.
    monkeypatch.setenv("RAPID_MLX_FLASH_1214_ADMITTED_BYTES", "")
    monkeypatch.setattr(cli, "_flash_1214_admitted_bytes", None)
    monkeypatch.setattr(_mirror, "pinned_snapshot_download", _unexpected_download)
    monkeypatch.setattr(_mirror, "_cache_disk_space", _unexpected_download)
    for command, message in (
        ("info", "Download size: 0 B"),
        ("pull", "already available"),
    ):
        monkeypatch.setattr(
            sys, "argv", ["rapid-mlx", command, artifacts_1214.FLASH_1214_ALIAS]
        )
        cli.main()
        assert message in capsys.readouterr().out


@pytest.mark.parametrize("defect", ["wrong size", "escaping shard", "escaping repo"])
def test_incomplete_external_group_is_missing(snapshots, tmp_path, monkeypatch, defect):
    inventory, roots, repo_files = snapshots
    root = tmp_path / "external"
    _populate_external(snapshots, root)
    monkeypatch.setenv("RAPID_MLX_EXTRA_MODEL_ROOTS", str(root))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    target = inventory.target
    key = (target.repo, target.revision)
    shard = target.files[0]
    repo = root / target.repo
    path = repo / shard.name
    if defect == "wrong size":
        path.write_bytes(b"short")
    else:
        linked = repo if defect == "escaping repo" else path
        outside = tmp_path / "outside"
        linked.rename(outside)
        linked.symlink_to(outside)

    # A partial Hub snapshot cannot be completed by mixing files from this group.
    _cache_selected_files(roots[key], repo_files[key], [shard.name])
    files = inventory.snapshot_groups()[key]
    assert artifacts_1214.flash_1214_cache_status().missing_bytes == sum(
        file.size for file in files if file != shard
    )

    monkeypatch.setattr(_mirror, "pinned_snapshot_download", _unexpected_download)
    with pytest.raises(FileNotFoundError, match="missing pinned 1214 artifact"):
        artifacts_1214.resolve_flash_1214_paths()


def test_external_hash_record_rechecks_changed_file(snapshots, tmp_path, monkeypatch):
    inventory, _, _ = snapshots
    root = tmp_path / "external"
    _populate_external(snapshots, root)
    monkeypatch.setenv("RAPID_MLX_EXTRA_MODEL_ROOTS", str(root))
    monkeypatch.setattr(_mirror, "pinned_snapshot_download", _unexpected_download)
    resolved = artifacts_1214.resolve_flash_1214_paths()
    with monkeypatch.context() as repeat:
        repeat.setattr(
            artifacts, "_sha256", lambda _: pytest.fail("rehash on warm start")
        )
        assert artifacts_1214.resolve_flash_1214_paths() == resolved

    file = inventory.target.files[0]
    resolved.target_shards[0].write_bytes(b"x" * file.size)
    assert artifacts_1214.flash_1214_cache_status().missing_bytes == 0
    with pytest.raises(ValueError, match="does not match the pinned build") as error:
        artifacts_1214.resolve_flash_1214_paths()
    assert str(resolved.target_shards[0]) in str(error.value)


def test_external_selection_serves_without_a_writable_record(
    snapshots, tmp_path, monkeypatch
):
    root = tmp_path / "external"
    _populate_external(snapshots, root)
    blocked = tmp_path / "home-is-a-file"
    blocked.write_text("")
    monkeypatch.setattr(artifacts_1214.Path, "home", lambda: blocked)
    monkeypatch.setenv("RAPID_MLX_EXTRA_MODEL_ROOTS", str(root))
    monkeypatch.setattr(_mirror, "pinned_snapshot_download", _unexpected_download)
    resolved = artifacts_1214.resolve_flash_1214_paths()
    assert resolved.target_shards[0].is_relative_to(root)
    assert not list(root.rglob(".rapid-mlx-verified*"))


def test_unusable_external_candidates_count_as_missing(
    snapshots, tmp_path, monkeypatch
):
    inventory, _, _ = snapshots
    root = tmp_path / "external"
    _populate_external(snapshots, root)
    monkeypatch.setenv("RAPID_MLX_EXTRA_MODEL_ROOTS", str(root))
    total = artifacts_1214.flash_1214_cache_status().total_bytes
    target = inventory.target

    def unreadable(path):
        raise PermissionError(path)

    with monkeypatch.context() as denied:
        denied.setattr(artifacts_1214, "_file_size", unreadable)
        assert artifacts_1214._external_group(target.repo, target.files) is None
    assert artifacts_1214._external_group("not-a-repo-id", target.files) is None
    assert artifacts_1214.flash_1214_cache_status().total_bytes == total
    # Paths that cannot share a common prefix with the root are outside it.
    assert not model_aliases._external_model_path_is_contained(root, ("relative",))


@pytest.mark.parametrize("offline", [True, False])
def test_warm_cache_resolves_exact_selection(
    warm_cache, tmp_path, monkeypatch, offline
):
    inventory, roots, repo_files = warm_cache
    external = tmp_path / "external"
    _populate_external(warm_cache, external)
    monkeypatch.setenv("RAPID_MLX_EXTRA_MODEL_ROOTS", str(external))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1" if offline else "0")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    target, draft, tokenizer = inventory.target, inventory.draft, inventory.tokenizer
    gguf_key = (target.repo, target.revision)
    tokenizer_key = (tokenizer.repo, tokenizer.revision)
    gguf_root = roots[gguf_key]
    tokenizer_root = roots[tokenizer_key]

    def fake_download(*args, **kwargs):
        pytest.fail("warm cache used the download helper")

    monkeypatch.setattr(_mirror, "pinned_snapshot_download", fake_download)
    # An extra shard already in the snapshot stays out of the resolved paths.
    (gguf_root / target.files[0].name).with_name("extra.gguf").touch()

    status = artifacts_1214.flash_1214_cache_status()
    assert status.total_bytes == sum(
        len(content)
        for source in repo_files.values()
        for name, content in source.items()
        if name != "unrelated.gguf"
    )
    assert status.missing_bytes == 0
    resolved = artifacts_1214.resolve_flash_1214_paths()
    assert resolved.target_shards == tuple(
        gguf_root / file.name for file in target.files
    )
    assert resolved.draft_path == gguf_root / draft.files[0].name
    assert resolved.tokenizer_dir == tokenizer_root
    assert resolved.inventory == inventory


@pytest.mark.parametrize("external_gguf", [False, True])
def test_cold_resolver_requests_only_pinned_files(
    snapshots, tmp_path, monkeypatch, external_gguf
):
    inventory, roots, repo_files = snapshots
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    calls = {}
    groups = inventory.snapshot_groups()
    if external_gguf:
        external = tmp_path / "external"
        monkeypatch.setenv("RAPID_MLX_EXTRA_MODEL_ROOTS", str(external))
        gguf = (inventory.target.repo, inventory.target.revision)
        files = groups.pop(gguf)
        _cache_selected_files(
            external / gguf[0], repo_files[gguf], [f.name for f in files]
        )

    def download(repo, revision, *, allow_patterns):
        key = (repo, revision)
        calls[key] = allow_patterns
        _cache_selected_files(roots[key], repo_files[key], allow_patterns)
        return str(roots[key])

    monkeypatch.setattr(_mirror, "pinned_snapshot_download", download)
    admitted = artifacts_1214.flash_1214_cache_status().missing_bytes
    # Files that vanished after admission are not fetched without a new check.
    with pytest.raises(RuntimeError, match="changed while starting"):
        artifacts_1214.resolve_flash_1214_paths(max_download_bytes=admitted - 1)
    for root in roots.values():
        shutil.rmtree(root, ignore_errors=True)
    calls.clear()
    artifacts_1214.resolve_flash_1214_paths(max_download_bytes=admitted)
    assert calls == {
        key: [file.name for file in files] for key, files in groups.items()
    }


def test_cold_and_partial_cache_status(snapshots, monkeypatch):
    inventory, roots, repo_files = snapshots

    def unexpected_download(*args, **kwargs):
        pytest.fail("cache status called the download helper")

    monkeypatch.setattr(_mirror, "pinned_snapshot_download", unexpected_download)
    cold = artifacts_1214.flash_1214_cache_status()
    assert cold.total_bytes > 0
    assert cold.missing_bytes == cold.total_bytes

    target = inventory.target
    key = (target.repo, target.revision)
    first = target.files[0]
    _cache_selected_files(roots[key], repo_files[key], [first.name])
    status = artifacts_1214.flash_1214_cache_status()
    assert status.total_bytes == cold.total_bytes
    assert status.missing_bytes == cold.total_bytes - first.size


@pytest.mark.parametrize("defect", ["missing", "wrong size", "wrong digest"])
def test_resolution_rejects_bad_selected_files(warm_cache, monkeypatch, defect):
    inventory, roots, _ = warm_cache
    target = inventory.target
    shard = target.files[-1]
    path = roots[target.repo, target.revision] / shard.name
    monkeypatch.setattr(
        _mirror,
        "pinned_snapshot_download",
        lambda repo, revision, **kwargs: roots[repo, revision],
    )

    if defect != "wrong digest":

        def unexpected_hash(_path):
            pytest.fail("opened artifact contents before checking the selection")

        monkeypatch.setattr(artifacts, "_sha256", unexpected_hash)

    if defect == "missing":
        path.unlink()
        path.symlink_to(path.parent / "absent")
        assert artifacts_1214.flash_1214_cache_status().missing_bytes == shard.size
        with pytest.raises(FileNotFoundError, match="missing pinned 1214 artifact"):
            artifacts_1214.resolve_flash_1214_paths()
    elif defect == "wrong size":
        path.write_bytes(b"short")
        assert artifacts_1214.flash_1214_cache_status().missing_bytes == shard.size
        with pytest.raises(ValueError, match="size mismatch"):
            artifacts_1214.resolve_flash_1214_paths()
    else:
        path.write_bytes(b"x" * shard.size)
        with pytest.raises(ValueError, match="hash mismatch"):
            artifacts_1214.resolve_flash_1214_paths()


@pytest.mark.parametrize("location", ["repository", "shared", "outside"])
def test_gguf_blob_name_shortcut_checks_cache_ownership(
    warm_cache, monkeypatch, location
):
    inventory, roots, _ = warm_cache
    target = inventory.target
    root = roots[target.repo, target.revision]
    file = target.files[0]
    path = root / file.name
    repo_blobs = root.parent.parent / "blobs"
    repo_blobs.mkdir()
    repo_blob = repo_blobs / file.sha256
    if location == "repository":
        payload_path = repo_blob
    elif location == "shared":
        physical_digest = "a" * 64
        payload_path = repo_blobs.parent.parent / "blobs" / "aa" / physical_digest
        payload_path.parent.mkdir(parents=True)
        repo_blob.symlink_to(payload_path)
    else:
        payload_path = root / file.sha256
        repo_blob.symlink_to(payload_path)
    path.unlink()
    # Deliberately differ from the expected bytes to detect hashing.
    payload_path.write_bytes(b"x" * file.size)
    path.symlink_to(repo_blob)
    monkeypatch.setattr(
        _mirror,
        "pinned_snapshot_download",
        lambda repo, revision, **kwargs: roots[repo, revision],
    )

    # No cache layout is trusted by name: wrong bytes always fail.
    with pytest.raises(ValueError, match="hash mismatch"):
        artifacts_1214.resolve_flash_1214_paths()
    if location == "outside":
        return

    # A passing hash is reused only while the payload is unchanged.
    payload_path.write_bytes(file.name.encode())
    assert artifacts_1214.resolve_flash_1214_paths().target_shards[0] == path
    hashed = []
    real_sha256 = artifacts._sha256
    monkeypatch.setattr(
        artifacts, "_sha256", lambda p: hashed.append(p) or real_sha256(p)
    )
    artifacts_1214.resolve_flash_1214_paths()
    assert hashed == []
    payload_path.write_bytes(b"x" * file.size)
    with pytest.raises(ValueError, match="hash mismatch"):
        artifacts_1214.resolve_flash_1214_paths()
    assert hashed == [payload_path.resolve()]


def test_flash_1214_inventory_is_pinned_to_immutable_literal_files():
    # The inventory selects files from repositories that hold hundreds of
    # gigabytes of other quantizations. A branch name would follow a moving
    # target and a glob character would widen the download, so both are
    # rejected here on the real inventory, not on the fixture copy.
    inventory = artifacts_1214.FLASH_1214
    hex_digits = set("0123456789abcdef")
    names = []
    for (repo, revision), files in inventory.snapshot_groups().items():
        assert repo.count("/") == 1
        assert len(revision) == 40 and set(revision) <= hex_digits
        for file in files:
            assert len(file.sha256) == 64 and set(file.sha256) <= hex_digits
            assert file.size > 0
            assert not set(file.name) & set("*?[]\\")
            parts = file.name.split("/")
            assert all(part not in ("", ".", "..") for part in parts)
            names.append((repo, file.name))
    assert len(names) == len(set(names)) == 9
    total = sum(f.size for files in inventory.snapshot_groups().values() for f in files)
    assert total == 308_458_758_679


def test_hashed_once_warns_for_large_files(tmp_path, monkeypatch, caplog):
    # #6222: first-start hashing of a very large selection was announced only
    # at info level; a multi-minute pass looked like a hung start.
    import logging
    from pathlib import Path

    payload = tmp_path / "model-00001-of-00009.safetensors"
    payload.write_bytes(b"x" * 64)
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    real_stat = Path.stat

    class _BigStat:
        st_size = 64 * 10**9  # 64 GB decimal
        st_ino = 1
        st_mtime_ns = 2
        st_ctime_ns = 3

    def fake_stat(self, **kwargs):
        return _BigStat() if self.name == payload.name else real_stat(self, **kwargs)

    monkeypatch.setattr(Path, "stat", fake_stat)

    logger_name = "rapid_mlx.models.deepseek_v41_native.artifacts_1214"
    with caplog.at_level(logging.INFO, logger=logger_name):
        ok = artifacts_1214._hashed_once(repo_root, payload, "0" * 64)

    assert ok is False  # the tiny payload's real digest cannot match
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].name == logger_name
    message = warnings[0].getMessage()
    assert payload.name in message
    assert "64 GB" in message


def test_hashed_once_stays_info_for_small_files(tmp_path, caplog):
    import logging

    payload = tmp_path / "tokenizer.json"
    payload.write_bytes(b"{}")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    logger_name = "rapid_mlx.models.deepseek_v41_native.artifacts_1214"
    with caplog.at_level(logging.INFO, logger=logger_name):
        ok = artifacts_1214._hashed_once(repo_root, payload, "0" * 64)

    assert ok is False
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("Verifying" in r.getMessage() for r in caplog.records)


def test_link_loop_counts_as_missing(warm_cache):
    inventory, roots, _ = warm_cache
    target = inventory.target
    shard = target.files[0]
    path = roots[target.repo, target.revision] / shard.name
    path.unlink()
    path.symlink_to(path)
    assert artifacts_1214.flash_1214_cache_status().missing_bytes == shard.size


def test_file_errors_other_than_missing_are_reported(tmp_path, monkeypatch):
    def denied(_path):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(artifacts_1214.Path, "stat", denied)
    with pytest.raises(PermissionError):
        artifacts_1214._file_size(tmp_path / "file")


def test_read_only_cache_is_hashed_once(warm_cache, tmp_path, monkeypatch):
    _, roots, _ = warm_cache
    monkeypatch.setattr(artifacts_1214.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(
        _mirror,
        "pinned_snapshot_download",
        lambda repo, revision, **kwargs: roots[repo, revision],
    )
    cache = _mirror._hf_cache_root()
    can_access = os.access
    monkeypatch.setattr(
        os,
        "access",
        lambda path, mode: (
            not (mode == os.W_OK and Path(path).is_relative_to(cache))
            and can_access(path, mode)
        ),
    )
    first = artifacts_1214.resolve_flash_1214_paths()
    assert not list(Path(cache).rglob(".rapid-mlx-verified*"))
    monkeypatch.setattr(
        artifacts, "_sha256", lambda _: pytest.fail("hashed again on the next start")
    )
    assert artifacts_1214.resolve_flash_1214_paths() == first
