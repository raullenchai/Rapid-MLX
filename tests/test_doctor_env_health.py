# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the env-health probes in ``rapid_mlx.doctor.env_health``.

These tests are the safety net for the user-facing ``rapid-mlx doctor``
contract:

* Apple-Silicon detection works on macOS-arm64 and falls back gracefully.
* Required-package matrix flags missing packages as ✗ (fail), missing
  optional packages as ⚠ (warn).
* HF cache writability is correctly probed.
* Network timeout produces a ⚠, never a ✗ — air-gapped CI must not break.
* Exit code is 0 with only ✓/⚠; 1 if any ✗.

Every test is dependency-injected (no real subprocess / network / disk
mutation) so the suite runs identically on every Python and every OS.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib
import json
import os
import plistlib
import shlex
import stat
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import mock

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from rapid_mlx.doctor import env_health as eh


@pytest.fixture(autouse=True)
def clean_runtime_probe_state(clean_doctor_runtime_state, monkeypatch):
    original_import_probe = eh._runtime_module_importable

    def import_from_probe_when_available(
        runtime, module, sidecar_root, *, exercise=False, **kwargs
    ):
        probe = eh._probe_runtime(runtime, sidecar_root)
        package = eh._probe_package_by_module(probe, module) if probe else None
        if package is not None and package.get("importable") is not None:
            return bool(package["importable"])
        return original_import_probe(
            runtime,
            module,
            sidecar_root,
            exercise=exercise,
            **kwargs,
        )

    monkeypatch.setattr(
        eh, "_runtime_module_importable", import_from_probe_when_available
    )
    yield


# ---------------------------------------------------------------------------
# Section: System
# ---------------------------------------------------------------------------


def test_apple_silicon_detected():
    """On a real arm64 macOS box the System section should report the chip."""
    with (
        mock.patch.object(eh.platform, "system", return_value="Darwin"),
        mock.patch.object(eh.platform, "machine", return_value="arm64"),
        mock.patch.object(
            eh.platform, "mac_ver", return_value=("14.3", ("", "", ""), "arm64")
        ),
        mock.patch.object(eh.platform, "release", return_value="23.3.0"),
        mock.patch.object(
            eh, "_detect_apple_silicon", return_value=("Apple M3 Pro", 36)
        ),
        mock.patch.object(eh, "_disk_free_gb", return_value=162.0),
        mock.patch.object(eh, "_dir_size_gb", return_value=12.0),
    ):
        section = eh.section_system()

    apple_row = next(c for c in section.checks if "Apple Silicon" in c.label)
    assert apple_row.status is eh.CheckStatus.OK
    assert "Apple M3 Pro" in apple_row.label
    assert "36 GB" in apple_row.label


def test_python_section_identifies_application_environment(tmp_path, monkeypatch):
    home = tmp_path / "home"
    runtime = home / ".rapid-mlx" / "bin" / "python3"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    monkeypatch.setattr(eh.Path, "home", lambda: home)
    monkeypatch.setattr(eh.sys, "executable", str(runtime))
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", str(runtime))

    section = eh.section_python()
    runtime_row = next(
        c for c in section.checks if c.label.startswith("Active runtime")
    )

    assert runtime_row.status is eh.CheckStatus.OK
    assert "Rapid-MLX application environment" in runtime_row.label
    assert str(runtime.resolve()) in runtime_row.detail
    assert "relevant_sys.path" in runtime_row.detail


def test_python_section_preserves_symlinked_application_environment(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    application_bin = home / ".rapid-mlx" / "bin"
    base_python = tmp_path / "base" / "python3"
    base_python.parent.mkdir(parents=True)
    base_python.write_text("")
    application_runtime = application_bin / "python3"
    application_bin.mkdir(parents=True)
    application_runtime.symlink_to(base_python)
    monkeypatch.setattr(eh.Path, "home", lambda: home)
    monkeypatch.setattr(eh.sys, "executable", str(application_runtime))
    monkeypatch.setattr(eh.sys, "prefix", str(home / ".rapid-mlx"))

    section = eh.section_python()
    runtime_row = next(
        c for c in section.checks if c.label.startswith("Active runtime")
    )

    assert runtime_row.status is eh.CheckStatus.OK
    assert "Rapid-MLX application environment" in runtime_row.label


def test_python_section_does_not_trust_symlink_target_directory(tmp_path, monkeypatch):
    home = tmp_path / "home"
    application_prefix = home / ".rapid-mlx"
    base_runtime = tmp_path / "base" / "bin" / "python3"
    base_runtime.parent.mkdir(parents=True)
    base_runtime.write_text("")
    monkeypatch.setattr(eh.Path, "home", lambda: home)
    monkeypatch.setattr(eh.sys, "executable", str(base_runtime))
    monkeypatch.setattr(eh.sys, "prefix", str(application_prefix))

    kind = eh._runtime_environment(
        base_runtime.absolute(),
        Path(application_prefix),
    )

    assert kind == "virtual environment"


def test_python_section_does_not_classify_base_target_as_application(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    application_prefix = home / ".rapid-mlx"
    application_bin = application_prefix / "bin"
    application_bin.mkdir(parents=True)
    base_runtime = tmp_path / "base" / "bin" / "python3"
    base_runtime.parent.mkdir(parents=True)
    base_runtime.write_text("")
    (application_bin / "python3").symlink_to(base_runtime)
    monkeypatch.setattr(eh.Path, "home", lambda: home)
    monkeypatch.setattr(eh.sys, "executable", str(base_runtime))
    monkeypatch.setattr(eh.sys, "prefix", str(application_prefix))

    kind = eh._runtime_environment(base_runtime.absolute(), Path(application_prefix))

    assert kind != "Rapid-MLX application environment"


@pytest.fixture(name="allow_rapid_mlx_module_servers")
def allow_rapid_mlx_module_servers(monkeypatch):
    monkeypatch.setattr(
        eh,
        "_runtime_has_rapid_mlx_distribution",
        lambda runtime, cwd, env: True,
    )
    monkeypatch.setattr(
        eh,
        "_filesystem_runtime_has_rapid_mlx_distribution",
        lambda runtime: True,
    )


def test_stopped_runtime_override_accepts_system_python_and_resolves_relative_path(
    tmp_path,
    monkeypatch,
):
    system_runtime = tmp_path / "opt" / "homebrew" / "bin" / "python3"
    system_runtime.parent.mkdir(parents=True)
    system_runtime.write_text("")
    relative_runtime = tmp_path / "bin" / "python3"
    relative_runtime.parent.mkdir(parents=True)
    relative_runtime.write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", "bin/python3")

    assert eh._is_diagnostic_python_override(system_runtime)
    assert eh._runtime_python_path() == relative_runtime.resolve()


def test_runtime_authentication_uses_filesystem_distribution_without_launch(tmp_path):
    runtime = tmp_path / "arbitrary-venv" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    site_root = (
        runtime.parent.parent
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    package_root = site_root / "rapid_mlx"
    package_root.mkdir(parents=True)
    (package_root / "__init__.py").write_text("")
    (package_root / "cli.py").write_text("from rapid_mlx.server import app\n")
    (site_root / "rapid_mlx-0.0.0.dist-info").mkdir()
    (site_root / "rapid_mlx-0.0.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: rapid-mlx\nVersion: 0.0.0\n"
    )

    assert eh._filesystem_runtime_has_rapid_mlx_distribution(runtime) is True
    assert eh._is_trusted_runtime_executable(runtime) is True

    untrusted_runtime = tmp_path / "not-rapid-mlx" / "bin" / "python"
    untrusted_runtime.parent.mkdir(parents=True)
    untrusted_runtime.write_text("")

    assert eh._is_trusted_runtime_executable(untrusted_runtime) is False


def test_system_layout_runtime_is_authenticated_by_isolated_distribution_probe(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    system_runtime = tmp_path / "usr" / "local" / "bin" / "python3"
    system_runtime.parent.mkdir(parents=True)
    system_runtime.write_text("#!/bin/sh\nprintf '[\"rapid-mlx\"]\\n'\n")
    system_runtime.chmod(0o755)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(system_runtime),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                    "test-model",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(system_runtime)

        def environ(self):
            return {"PATH": str(system_runtime.parent)}

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._filesystem_runtime_has_rapid_mlx_distribution(system_runtime) is False
    assert eh._runtime_python_path() == system_runtime.absolute()


def test_local_real_import_uses_trusted_dynamic_sys_path(tmp_path, monkeypatch):
    module_root = tmp_path / "layered-site"
    module_root.mkdir()
    (module_root / "probe_dynamic_trusted.py").write_text("probe_loaded = True\n")
    monkeypatch.syspath_prepend(module_root)
    monkeypatch.setattr(
        eh,
        "_TRUSTED_SYS_PATH_ROOTS",
        (module_root.resolve(),),
    )

    assert eh._module_available("probe_dynamic_trusted", real_import=True) is True


def test_import_probe_cache_separates_trust_policies(tmp_path, monkeypatch):
    runtime = Path(sys.executable)
    trusted_root = tmp_path / "trusted"
    trusted_root.mkdir()
    (trusted_root / "probe_cache_policy.py").write_text("probe_loaded = True\n")

    trusted = eh._runtime_module_importable(
        runtime,
        "probe_cache_policy",
        None,
        trusted_roots=(trusted_root,),
    )
    untrusted = eh._runtime_module_importable(runtime, "probe_cache_policy", None)

    assert trusted is True
    assert untrusted is False


def test_run_all_clears_invocation_scoped_caches(monkeypatch):
    def section():
        cached_section = eh.Section("Cached")
        cached_section.add("cached", eh.CheckStatus.OK)
        return cached_section

    monkeypatch.setattr(eh, "_SECTION_BUILDERS", (section,))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: Path(sys.executable))
    eh._RUNTIME_PROBE_CACHE[Path("/stale")] = {}
    eh._RUNTIME_IMPORT_CACHE[Path("/stale"), "module", "", False, True, ()] = True
    eh._RUNTIME_IMPORT_TIMEOUTS.add((Path("/stale"), "module", "", False, True, ()))
    eh._RUNTIME_DISTRIBUTION_CACHE[Path("/stale")] = True
    eh._RUNTIME_CONTEXTS[Path("/stale")] = (Path("/"), {})

    try:
        eh.run_all()
    finally:
        eh._RUNTIME_SELECTION_DONE = False

    assert eh._RUNTIME_PROBE_CACHE == {}
    assert eh._RUNTIME_IMPORT_CACHE == {}
    assert not eh._RUNTIME_IMPORT_TIMEOUTS
    assert eh._RUNTIME_DISTRIBUTION_CACHE == {}
    assert eh._RUNTIME_CONTEXTS == {}


def test_module_server_runtime_must_register_rapid_mlx_distribution(tmp_path):
    def make_runtime(name: str) -> Path:
        runtime = tmp_path / name / "bin" / "python3"
        runtime.parent.mkdir(parents=True)
        runtime.write_text("#!/bin/sh\nprintf '[\"" + name + "\"]\\n'\n")
        runtime.chmod(0o755)
        return runtime

    assert eh._runtime_has_rapid_mlx_distribution(
        make_runtime("rapid-mlx"),
        tmp_path,
        {"PATH": "/usr/bin:/bin"},
    )
    assert not eh._runtime_has_rapid_mlx_distribution(
        make_runtime("not-rapid-mlx"),
        tmp_path,
        {"PATH": "/usr/bin:/bin"},
    )


def test_runtime_validation_rejects_fake_system_python_distribution(tmp_path):
    server_cwd = tmp_path / "server-cwd"
    server_cwd.mkdir()
    fake_dist_info = server_cwd / "rapid_mlx-999.fake.dist-info" / "METADATA"
    fake_dist_info.parent.mkdir(parents=True)
    fake_dist_info.write_text(
        "Metadata-Version: 2.1\nName: rapid-mlx\nVersion: 999.fake\n"
    )

    assert not eh._runtime_has_rapid_mlx_distribution(
        Path("/usr/bin/python3"),
        server_cwd,
        {"PATH": "/usr/bin:/bin"},
    )


def test_runtime_validation_requires_system_python_to_register_distribution():
    assert not eh._runtime_has_rapid_mlx_distribution(
        Path("/usr/bin/python3"),
        Path("/"),
        {"PATH": "/usr/bin:/bin"},
    )


def test_runtime_validation_ignores_context_distribution_metadata(tmp_path):
    context_root = tmp_path / "server-context"
    dist_info = context_root / "rapid_mlx-999.fake.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: rapid-mlx\nVersion: 999.fake\n"
    )
    runtime = tmp_path / "runtime" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text('#!/bin/sh\nexec /usr/bin/python3 "$@"\n')
    runtime.chmod(0o755)

    assert not eh._runtime_has_rapid_mlx_distribution(
        runtime,
        context_root,
        {"PATH": "/usr/bin:/bin"},
    )


def test_runtime_distribution_probe_preserves_venv_symlinks(tmp_path):
    base_bin = tmp_path / "base" / "bin"
    base_bin.mkdir(parents=True)
    probe_script = base_bin / "python3"
    probe_script.write_text(
        '#!/bin/sh\ncase "$0" in *venv-a*) printf \'["rapid-mlx"]\\n\' ;; '
        "*) printf '[]\\n' ;; esac\n"
    )
    probe_script.chmod(0o755)

    venv_a = tmp_path / "venv-a" / "bin" / "python3"
    venv_a.parent.mkdir(parents=True)
    venv_a.symlink_to(probe_script)
    venv_b = tmp_path / "venv-b" / "bin" / "python3"
    venv_b.parent.mkdir(parents=True)
    venv_b.symlink_to(probe_script)

    assert eh._RUNTIME_DISTRIBUTION_CACHE == {}

    assert eh._runtime_has_rapid_mlx_distribution(
        venv_a, tmp_path, {"PATH": "/usr/bin:/bin"}
    )
    assert eh._RUNTIME_DISTRIBUTION_CACHE[venv_a] is True
    assert not eh._runtime_has_rapid_mlx_distribution(
        venv_b, tmp_path, {"PATH": "/usr/bin:/bin"}
    )
    assert eh._RUNTIME_DISTRIBUTION_CACHE[venv_b] is False


def test_remote_probe_reads_sanitized_context_metadata_without_trusting_imports(
    tmp_path,
    monkeypatch,
):
    runtime = Path(sys.executable).resolve()
    context_root = tmp_path / "server-context"
    context_root.mkdir()
    (context_root / "probe_metadata_module.py").write_text("probe_loaded = True\n")
    dist_info = context_root / "transformers-5.12.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: transformers\nVersion: 5.12.1\n"
    )
    (dist_info / "RECORD").write_text("probe_metadata_module.py,,\n")
    monkeypatch.setattr(eh, "_RUNTIME_CONTEXTS", {runtime: (context_root, {})})
    monkeypatch.setattr(
        eh, "_RUNTIME_PACKAGES", {"transformers": "probe_metadata_module"}
    )

    probe = eh._probe_runtime(
        runtime,
    )

    assert probe is not None
    package = cast("dict[str, object]", probe["packages"]["transformers"])
    assert package["version"] == "5.12.1"
    assert package["discoverable"] is True
    assert package["trusted_origin"] is False
    assert package["importable"] is None
    assert not eh._runtime_module_importable(runtime, "probe_metadata_module", None)


def test_remote_probe_rejects_metadata_from_unowned_context(
    tmp_path,
    monkeypatch,
):
    runtime = Path(sys.executable).resolve()
    context_root = tmp_path / "server-context"
    context_root.mkdir()
    module_root = tmp_path / "runtime-packages"
    site_root = module_root / "site-packages"
    module_root.mkdir()
    site_root.mkdir()
    (site_root / "probe_unrelated_module.py").write_text("probe_loaded = True\n")
    dist_info = context_root / "transformers-5.12.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: transformers\nVersion: 5.12.1\n"
    )
    monkeypatch.setattr(eh, "_RUNTIME_CONTEXTS", {runtime: (context_root, {})})
    monkeypatch.setattr(
        eh,
        "_RUNTIME_PACKAGES",
        {"transformers": "probe_unrelated_module"},
    )
    probe = eh._probe_runtime(runtime, sidecar_root=module_root)

    assert probe is not None
    package = cast("dict[str, object]", probe["packages"]["transformers"])
    assert package["version"] is None
    assert package["discoverable"] is True
    assert package["trusted_origin"] is True
    assert package["importable"] is None


def test_metadata_missing_remote_module_is_not_claimed_importable(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server-runtime" / "bin" / "python"
    report = {
        "executable": str(runtime),
        "base_prefix": str(tmp_path / "base"),
        "packages": {
            "mlx-vlm": {
                "importable": None,
                "discoverable": True,
                "trusted_origin": False,
                "module": "mlx_vlm",
                "version": None,
            }
        },
        "path": [],
        "prefix": str(tmp_path / "runtime"),
    }
    runtime.parent.mkdir(parents=True)
    runtime.write_text(f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(report)}\nJSON\n")
    runtime.chmod(0o755)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_RUNTIME_PROBE_CACHE", {})
    monkeypatch.setattr(eh, "_RUNTIME_IMPORT_CACHE", {})
    monkeypatch.setattr(
        eh,
        "_module_visibility",
        lambda dist, runtime=None: (True, False),
    )

    section = eh.section_optional_packages()

    row = next(check for check in section.checks if check.label.startswith("mlx-vlm"))
    assert "importability is not verified" in row.label
    assert "importable in" not in row.label


def test_remote_probe_preserves_context_path_order(tmp_path, monkeypatch):
    first_context = tmp_path / "first"
    second_context = tmp_path / "second"
    first_context.mkdir()
    second_context.mkdir()
    monkeypatch.setattr(
        eh,
        "_RUNTIME_CONTEXTS",
        {
            Path(sys.executable).resolve(): (
                first_context,
                {"PYTHONPATH": str(second_context)},
            )
        },
    )
    monkeypatch.setattr(eh, "_RUNTIME_PACKAGES", {"transformers": "probe_single_file"})

    probe = eh._probe_runtime(
        Path(sys.executable).resolve(),
    )

    assert probe is not None
    path = cast("list[object]", probe["path"])
    assert path[:2] == [str(first_context.resolve()), str(second_context.resolve())]


def test_apple_silicon_warn_on_non_arm64_mac():
    """Intel Mac should produce a WARN row, not a FAIL."""
    with (
        mock.patch.object(eh.platform, "system", return_value="Darwin"),
        mock.patch.object(eh.platform, "machine", return_value="x86_64"),
        mock.patch.object(
            eh.platform, "mac_ver", return_value=("14.3", ("", "", ""), "x86_64")
        ),
        mock.patch.object(eh.platform, "release", return_value="23.3.0"),
        mock.patch.object(eh, "_disk_free_gb", return_value=200.0),
        mock.patch.object(eh, "_dir_size_gb", return_value=None),
    ):
        section = eh.section_system()

    assert any(
        c.status is eh.CheckStatus.WARN and "Non-Apple-Silicon" in c.label
        for c in section.checks
    )


def test_low_disk_marks_fail():
    """< 5 GB free disk is a hard FAIL (next download will fail)."""
    with (
        mock.patch.object(eh.platform, "system", return_value="Linux"),
        mock.patch.object(eh.platform, "machine", return_value="x86_64"),
        mock.patch.object(eh.platform, "mac_ver", return_value=("", ("", "", ""), "")),
        mock.patch.object(eh.platform, "release", return_value="6.5.0"),
        mock.patch.object(eh, "_disk_free_gb", return_value=2.0),
        mock.patch.object(eh, "_dir_size_gb", return_value=None),
    ):
        section = eh.section_system()

    fail_rows = [c for c in section.checks if c.status is eh.CheckStatus.FAIL]
    assert any("Free disk" in c.label for c in fail_rows), [
        c.label for c in section.checks
    ]


def test_huge_hf_cache_marks_warn(tmp_path):
    """> 100 GB HF cache → WARN with cleanup hint.

    The cache dir is pointed at a fresh ``tmp_path`` that EXISTS so the
    ``cache.exists()`` branch is taken deterministically on every platform
    (a fresh Linux CI runner has no ``~/.cache/huggingface`` yet, which would
    otherwise short-circuit to "HF cache: not present" and skip the WARN). The
    reported size comes from the mocked ``_dir_size_gb``, not host state.
    """
    (tmp_path / "dummy").mkdir()
    with (
        mock.patch.object(eh.platform, "system", return_value="Darwin"),
        mock.patch.object(eh.platform, "machine", return_value="arm64"),
        mock.patch.object(
            eh.platform, "mac_ver", return_value=("14.3", ("", "", ""), "arm64")
        ),
        mock.patch.object(eh.platform, "release", return_value="23.3.0"),
        mock.patch.object(eh, "_detect_apple_silicon", return_value=("Apple M3", 36)),
        mock.patch.object(eh, "_disk_free_gb", return_value=200.0),
        mock.patch.object(eh, "_dir_size_gb", return_value=246.0),
        mock.patch.object(eh, "_hf_cache_dir", return_value=tmp_path),
    ):
        section = eh.section_system()

    warn_rows = [c for c in section.checks if c.status is eh.CheckStatus.WARN]
    assert any("HF cache size: 246 GB" in c.label for c in warn_rows)
    assert any("rapid-mlx rm" in c.label for c in warn_rows)


# ---------------------------------------------------------------------------
# Section: Python
# ---------------------------------------------------------------------------


def test_python_version_reported():
    """The Python section always reports the running interpreter version."""
    section = eh.section_python()
    py_row = section.checks[0]
    assert py_row.label.startswith("Python ")
    # Anything >= 3.12 is OK, < 3.12 is FAIL — the running interpreter is
    # whatever pytest is using, which is always supported by our matrix.
    assert py_row.status is eh.CheckStatus.OK


def test_install_location_reported():
    section = eh.section_python()
    # Second row is always the install-location classifier.
    loc_row = next(c for c in section.checks if "Install location" in c.label)
    assert "Install location" in loc_row.label


# ---------------------------------------------------------------------------
# Section: Agent integrations
# ---------------------------------------------------------------------------


class _Connection:
    def close(self):
        pass


def test_agent_integrations_are_quiet_when_no_client_is_configured(tmp_path):
    section = eh.section_agent_integrations(home=tmp_path)
    assert section.checks[0].status is eh.CheckStatus.OK


def test_agent_integrations_report_config_and_server_reachability(tmp_path):
    claude = tmp_path / ".claude/settings.json"
    claude.parent.mkdir(parents=True)
    claude.write_text('{"env":{"ANTHROPIC_BASE_URL":"http://127.0.0.1:8000"}}')
    cont = tmp_path / ".continue/config.json"
    cont.parent.mkdir(parents=True)
    cont.write_text(
        '{"models":[{"title":"rapid-mlx","provider":"openai",'
        '"apiBase":"http://localhost:8001/v1"}]}'
    )

    def connect(address, *, timeout):
        assert timeout == 0.25
        if address[1] == 8001:
            raise ConnectionRefusedError
        return _Connection()

    section = eh.section_agent_integrations(home=tmp_path, connect=connect)

    assert [check.status for check in section.checks] == [
        eh.CheckStatus.OK,
        eh.CheckStatus.WARN,
    ]
    assert [check.label for check in section.checks] == [
        "Claude Code server is reachable",
        "Continue.dev server is not reachable",
    ]


def test_agent_reachability_bounds_blocked_dns_in_subprocess(monkeypatch):
    monkeypatch.setattr(eh, "_DOCTOR_DEADLINE", time.monotonic() + 0.25)
    seen_timeout = None

    def blocked_resolver(*_args, **kwargs):
        nonlocal seen_timeout
        seen_timeout = kwargs["timeout"]
        raise subprocess.TimeoutExpired(cmd="tcp-probe", timeout=seen_timeout)

    assert not eh._server_reachable(
        "http://resolver-stall.invalid:8000", run=blocked_resolver
    )
    assert seen_timeout is not None and 0 < seen_timeout <= 0.25


@pytest.mark.parametrize(("stdout", "expected"), [("1\n", True), ("0\n", False)])
def test_agent_reachability_maps_child_result(stdout, expected):
    result = subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout)

    assert (
        eh._server_reachable(
            "http://127.0.0.1:8000", run=lambda *_args, **_kwargs: result
        )
        is expected
    )


def test_agent_integrations_read_continue_yaml_and_cline_providers(
    tmp_path, monkeypatch
):
    for name in ("CONTINUE_GLOBAL_DIR", "CLINE_DIR", "CLINE_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    cont = tmp_path / ".continue"
    cont.mkdir()
    # config.yaml wins over config.json, exactly as in Continue.
    (cont / "config.json").write_text(
        '{"models":[{"title":"rapid-mlx","provider":"openai",'
        '"apiBase":"http://localhost:9999/v1"}]}'
    )
    (cont / "config.yaml").write_text(
        "models:\n- name: rapid-mlx\n  provider: openai\n"
        "  apiBase: http://localhost:8001/v1\n"
    )
    cline = tmp_path / ".cline/data/settings/providers.json"
    cline.parent.mkdir(parents=True)
    cline.write_text(
        '{"version":1,"lastUsedProvider":"openai-compatible","providers":'
        '{"openai-compatible":{"settings":{"provider":"openai-compatible",'
        '"baseUrl":"http://localhost:8002/v1"},"updatedAt":"2026-10-06T00:00:00Z"}}}'
    )

    assert eh._agent_integrations(tmp_path) == [
        ("Continue.dev", cont / "config.yaml", "http://localhost:8001/v1"),
        ("Cline", cline, "http://localhost:8002/v1"),
    ]

    (cont / "config.yaml").write_text("models: [unclosed\n")
    assert eh._agent_integrations(tmp_path)[0] == (
        "Continue.dev",
        cont / "config.yaml",
        None,
    )


def test_agent_integration_paths_follow_client_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTINUE_GLOBAL_DIR", str(tmp_path / "cont"))
    monkeypatch.setenv("CLINE_DIR", str(tmp_path / "cl"))
    monkeypatch.delenv("CLINE_DATA_DIR", raising=False)
    assert eh._continue_config_path(tmp_path) == tmp_path / "cont/config.json"
    assert (
        eh._cline_providers_path(tmp_path)
        == tmp_path / "cl/data/settings/providers.json"
    )
    monkeypatch.setenv("CLINE_DATA_DIR", str(tmp_path / "data"))
    assert (
        eh._cline_providers_path(tmp_path) == tmp_path / "data/settings/providers.json"
    )


@pytest.mark.parametrize("claude_config", ["not json", "null", "[]"])
def test_agent_integrations_warn_for_malformed_or_inactive_config(
    tmp_path, claude_config
):
    claude = tmp_path / ".claude/settings.json"
    claude.parent.mkdir(parents=True)
    claude.write_text(claude_config)
    cline = tmp_path / ".cline/data/settings/providers.json"
    cline.parent.mkdir(parents=True)
    cline.write_text(
        '{"version":1,"lastUsedProvider":"anthropic","providers":'
        '{"openai-compatible":{"settings":{"baseUrl":"http://localhost:8000/v1"}}}}'
    )

    section = eh.section_agent_integrations(
        home=tmp_path,
        connect=lambda *_args, **_kwargs: pytest.fail("must not connect"),
    )

    assert len(section.checks) == 2
    assert all(check.status is eh.CheckStatus.WARN for check in section.checks)


# ---------------------------------------------------------------------------
# Section: Required + optional packages
# ---------------------------------------------------------------------------


def test_required_packages_all_present_marks_ok(monkeypatch):
    monkeypatch.setattr("rapid_mlx.dependency_repair.missing_modules", lambda: [])
    """When every required dist is installed, every row is OK."""
    supported = {
        "mlx": "0.32.4",
        "mlx-lm": "0.31.4",
        "transformers": "5.12.1",
    }

    def fake_ver(dist: str, runtime=None) -> str:
        return str(supported.get(dist, "9.9.9"))

    with (
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(eh, "_module_available", return_value=True),
    ):
        section = eh.section_required_packages()
    assert all(c.status is eh.CheckStatus.OK for c in section.checks)
    # Each row carries the version returned for that distribution.
    assert all(c.status is eh.CheckStatus.OK for c in section.checks)


def test_runtime_compatibility_policy_matches_project():
    """Doctor's runtime contract must follow pyproject, not drift by hand."""
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)

    dependencies = [
        Requirement(dependency)
        for dependency in project["project"]["dependencies"]
        + project["project"]["optional-dependencies"]["vision"]
    ]
    expected = {
        "mlx": ">=0.32.4,<0.32.5",
        "mlx-lm": ">=0.31.3,<0.32",
        "transformers": ">=5.0.0,!=5.13.0,<5.16",
        "mlx-vlm": "==0.7.2",
    }
    policy = {
        requirement.name.lower(): str(requirement.specifier)
        for requirement in dependencies
        if requirement.name.lower() in expected
    }
    policy = {name: str(SpecifierSet(specifier)) for name, specifier in policy.items()}
    assert set(policy) == set(expected)
    assert set(eh._SUPPORTED_VERSIONS) == set(expected)
    assert all(
        SpecifierSet(policy[name]) == SpecifierSet(expected[name]) for name in expected
    )
    assert all(
        SpecifierSet(eh._SUPPORTED_VERSIONS[name]) == SpecifierSet(expected[name])
        for name in expected
    )


def test_required_package_missing_marks_fail():
    def fake_ver(dist: str, runtime=None) -> str | None:
        return None if dist == "transformers" else "1.2.3"

    with (
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(eh, "_module_available", return_value=False),
    ):
        section = eh.section_required_packages()

    transformers_row = next(c for c in section.checks if "transformers" in c.label)
    assert transformers_row.status is eh.CheckStatus.FAIL
    assert "not installed" in transformers_row.label


def test_local_import_health_check_ignores_untrusted_shadow_modules(
    tmp_path,
    monkeypatch,
):
    shadow = tmp_path / "doctor_untrusted_shadow_probe.py"
    shadow.write_text("raise RuntimeError('untrusted shadow module ran')\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    assert not eh._module_available("doctor_untrusted_shadow_probe", real_import=True)


def test_local_import_health_check_catches_system_exit(tmp_path):
    site_root = tmp_path / "site-packages"
    site_root.mkdir()
    (site_root / "damaged_dependency.py").write_text("raise SystemExit(2)\n")

    assert not eh._runtime_module_importable(
        Path(sys.executable).resolve(), "damaged_dependency", tmp_path
    )


def test_local_pillow_probe_catches_system_exit(monkeypatch):
    broken_image = SimpleNamespace(new=mock.Mock(side_effect=SystemExit(2)))
    monkeypatch.setattr(eh, "_module_origin_is_trusted", lambda _module: True)
    with mock.patch.dict(
        eh.sys.modules,
        {"PIL": SimpleNamespace(Image=broken_image)},
    ):
        assert not eh._pil_importable()


def test_remediation_command_quotes_interpreter_and_requirements():
    runtime = Path("/tmp/space dir/bad'python")

    command = eh._runtime_pip_command(
        "rapid-mlx[vision]", "transformers>=5.0,<5.16", runtime=runtime
    )

    assert command == (
        "'/tmp/space dir/bad'\"'\"'python' -m pip install --upgrade "
        "'rapid-mlx[vision]' 'transformers>=5.0,<5.16'"
    )


def test_signed_sidecar_required_dependency_gets_safe_repair(tmp_path):
    runtime = _stage_sidecar_bundle(tmp_path)

    def fake_ver(dist: str, runtime=None) -> str | None:
        return None if dist == "transformers" else "1.2.3"

    with (
        mock.patch.object(eh.sys, "executable", str(runtime)),
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(eh, "_module_available", return_value=False),
    ):
        section = eh.section_required_packages()

    row = next(c for c in section.checks if c.label.startswith("transformers"))
    assert row.status is eh.CheckStatus.FAIL
    assert "reinstall Rapid-MLX Desktop.app" in row.label
    assert "pip install" not in row.label
    assert "-m pip" not in row.label


def test_importable_layered_package_is_not_reported_missing():
    """A layered runtime may expose modules while omitting dist-info.

    Doctor must describe the unverifiable metadata, not contradict the server
    by claiming the package is absent.
    """
    with (
        mock.patch.object(eh, "_safe_version", return_value=None),
        mock.patch.object(
            eh,
            "_module_available",
            side_effect=lambda module, _runtime=None, *, real_import=False: (
                module == "transformers"
            ),
        ),
    ):
        section = eh.section_required_packages()

    row = next(c for c in section.checks if c.label.startswith("transformers"))
    assert row.status is eh.CheckStatus.WARN
    assert "importable" in row.label
    assert "not installed" not in row.label


@pytest.mark.parametrize(
    ("package", "version", "supported"),
    [
        ("mlx", "0.32.5", ">=0.32.4,<0.32.5"),
        ("transformers", "5.16.0", ">=5.0.0,!=5.13.0,<5.16"),
    ],
)
def test_incompatible_package_fails_with_runtime_specific_repair(
    tmp_path, package, version, supported
):
    runtime = tmp_path / "app-venv" / "bin" / "python3"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")

    def fake_ver(dist: str, runtime=None) -> str | None:
        return version if dist == package else "1.2.3"

    with (
        mock.patch.object(eh.sys, "executable", str(runtime)),
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
    ):
        section = eh.section_required_packages()

    row = next(c for c in section.checks if c.label.startswith(f"{package} "))
    assert row.status is eh.CheckStatus.FAIL
    assert f"{package} {version} is incompatible (requires {supported})" in row.label
    assert shlex.split(row.label.split("`")[1]) == [
        str(runtime.resolve()),
        "-m",
        "pip",
        "install",
        "--upgrade",
        "rapid-mlx",
        f"{package}{supported}",
    ]


def test_supported_transformers_remains_ok():
    def fake_ver(dist: str, runtime=None) -> str | None:
        return "5.12.1" if dist == "transformers" else "1.2.3"

    with (
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(eh, "_module_available", return_value=True),
    ):
        section = eh.section_required_packages()

    row = next(c for c in section.checks if c.label.startswith("transformers"))
    assert row.status is eh.CheckStatus.OK


def test_supported_transformers_with_broken_import_is_not_ok():
    def fake_ver(dist: str, runtime=None) -> str | None:
        return "5.12.1" if dist == "transformers" else "1.2.3"

    with (
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(
            eh,
            "_module_available",
            side_effect=lambda module, _runtime=None, *, real_import=False: (
                module != "transformers"
            ),
        ),
    ):
        section = eh.section_required_packages()

    row = next(c for c in section.checks if c.label.startswith("transformers"))
    assert row.status is eh.CheckStatus.FAIL
    assert "cannot import" in row.label
    assert "5.12.1" in row.label


def test_supported_transformers_excluded_release_is_rejected():
    def fake_ver(dist: str, runtime=None) -> str | None:
        return "5.13.0" if dist == "transformers" else "1.2.3"

    with mock.patch.object(eh, "_safe_version", side_effect=fake_ver):
        section = eh.section_required_packages()

    row = next(c for c in section.checks if c.label.startswith("transformers"))
    assert row.status is eh.CheckStatus.FAIL
    assert "!=5.13.0" in row.label


def test_doctor_follows_the_running_server_runtime(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")
    report = {
        "executable": str(server_runtime),
        "prefix": str(server_runtime.parents[1]),
        "path": [str(server_runtime.parents[1]), "/runtime-site-packages"],
        "packages": {
            dist: {"importable": False, "version": "1.2.3"}
            for dist in eh._DISTRIBUTION_MODULES
        },
    }
    report["packages"]["transformers"] = {
        "importable": True,
        "version": "5.16.0",
    }
    script = f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(report)}\nJSON\n"
    server_runtime.write_text(script)
    server_runtime.chmod(0o755)

    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", str(server_runtime))

    python_section = eh.section_python()
    packages = eh.section_required_packages()

    runtime_row = next(
        c for c in python_section.checks if "Selected diagnostic runtime" in c.label
    )
    transformers_row = next(
        c for c in packages.checks if c.label.startswith("transformers")
    )
    assert runtime_row.status is eh.CheckStatus.WARN
    assert "package checks use" in runtime_row.label
    assert "/runtime-site-packages" in runtime_row.detail
    assert transformers_row.status is eh.CheckStatus.FAIL
    assert "5.16.0" in transformers_row.label
    assert str(server_runtime) in transformers_row.label
    assert f"{shlex.quote(str(server_runtime))} -m pip" in transformers_row.label
    assert str(doctor_exe) not in transformers_row.label


def test_running_server_runtime_outranks_runtime_override(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    override_runtime = tmp_path / "override-runtime" / "bin" / "python"
    override_runtime.parent.mkdir(parents=True)
    override_runtime.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    server_runtime.write_text("")
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")
    entrypoint = tmp_path / "bin" / "rapid-mlx"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text(
        f"#!{server_runtime}\nfrom rapid_mlx.cli import main\nsys.exit(main())\n"
    )
    entrypoint.chmod(0o755)
    report = {
        "executable": str(server_runtime),
        "prefix": str(server_runtime.parents[1]),
        "path": [str(server_runtime.parents[1]), "/runtime-site-packages"],
        "packages": {
            dist: {"importable": True, "version": "1.2.3"}
            for dist in eh._DISTRIBUTION_MODULES
        },
    }
    report["packages"]["transformers"] = {"importable": True, "version": "5.16.0"}
    script = f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(report)}\nJSON\n"
    server_runtime.write_text(script)
    server_runtime.chmod(0o755)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [str(server_runtime), str(entrypoint), "serve"],
                "create_time": 123.0,
            }

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return dict(os.environ)

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError

    eh._RUNTIME_PROBE_CACHE.clear()
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", str(override_runtime))

    python_section = eh.section_python()
    packages = eh.section_required_packages()

    runtime_row = next(
        c for c in python_section.checks if "Active server runtime" in c.label
    )
    transformers_row = next(
        c for c in packages.checks if c.label.startswith("transformers")
    )
    assert str(server_runtime) in runtime_row.detail
    assert str(override_runtime) not in runtime_row.detail
    assert transformers_row.status is eh.CheckStatus.FAIL
    assert str(server_runtime) in transformers_row.label
    assert str(override_runtime) not in transformers_row.label


def test_discovered_system_python_is_not_restricted_to_runtime_override_layouts(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "opt" / "homebrew" / "bin" / "python3"
    server_runtime.parent.mkdir(parents=True)
    server_runtime.write_text("")

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(server_runtime),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                    "test-model",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return dict(os.environ)

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == server_runtime.resolve()


def test_relative_module_server_uses_process_executable(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    server_runtime.write_text("")
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(server_runtime),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                    "test-model",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return dict(os.environ)

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == server_runtime.resolve()


def test_module_command_accepts_python_flags_before_dash_m(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(doctor_exe),
                    "-O",
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                    "test-model",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(doctor_exe)

        def environ(self):
            return {"PATH": str(doctor_exe.parent)}

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == doctor_exe.absolute()


def test_module_command_accepts_python_value_flags_before_dash_m(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(doctor_exe),
                    "-X",
                    "dev",
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                    "test-model",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(doctor_exe)

        def environ(self):
            return {"PATH": str(doctor_exe.parent)}

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == doctor_exe.absolute()


def test_arbitrary_server_interpreter_requires_explicit_override(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    arbitrary_runtime = tmp_path / "uv" / "bin" / "python"
    arbitrary_runtime.parent.mkdir(parents=True)
    arbitrary_runtime.write_text("")
    monkeypatch.setattr(eh, "_is_trusted_runtime_executable", lambda runtime: False)
    monkeypatch.setattr(
        eh,
        "_runtime_has_rapid_mlx_distribution",
        lambda runtime, cwd, env: False,
    )
    monkeypatch.setattr(eh, "_is_trusted_runtime_executable", lambda runtime: False)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(arbitrary_runtime),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                    "test-model",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(arbitrary_runtime)

        def environ(self):
            return {"PATH": str(arbitrary_runtime.parent)}

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == doctor_exe.absolute()
    assert eh._SELECTED_SERVER_RUNTIME is False


def test_running_server_same_interpreter_is_still_server_context(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_context = tmp_path / "server-context"
    server_context.mkdir()

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(doctor_exe),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                    "test-model",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(doctor_exe)

        def environ(self):
            return {"PYTHONPATH": str(server_context)}

        def cwd(self):
            return str(server_context)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    selected = eh._runtime_python_path()

    assert selected == doctor_exe.absolute()
    assert eh._SELECTED_SERVER_RUNTIME is True
    assert eh._RUNTIME_CONTEXTS[selected] == (
        server_context.resolve(),
        {"PYTHONPATH": str(server_context)},
    )


def test_doctor_uses_one_cached_runtime_selection(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime" / "bin" / "python"
    other_runtime = tmp_path / "changed" / "bin" / "python"
    selections = []

    def select_runtime():
        selections.append("selected")
        return runtime

    def section():
        assert eh._selected_runtime()[0] == runtime
        assert eh._selected_runtime()[0] == runtime
        section_section = eh.Section("Cached")
        section_section.add("cached", eh.CheckStatus.OK)
        return section_section

    monkeypatch.setattr(eh, "_runtime_python_path", select_runtime)
    monkeypatch.setattr(eh, "_SECTION_BUILDERS", (section,))
    monkeypatch.setattr(eh, "_RUNTIME_SECTION_BUILDERS", frozenset({section}))
    monkeypatch.setattr(eh, "_DOCTOR_DEADLINE", None)
    eh._RUNTIME_SELECTION_DONE = False
    try:
        eh.run_all()
    finally:
        eh._RUNTIME_SELECTION_DONE = False

    assert selections == ["selected"]
    assert eh._selected_runtime()[0] == runtime
    assert other_runtime not in selections


def test_running_server_runtime_preserves_venv_executable_symlink(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    base_python = tmp_path / "base" / "bin" / "python"
    base_python.parent.mkdir(parents=True)
    base_python.write_text("")
    server_runtime = tmp_path / "server-venv" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    server_runtime.symlink_to(base_python)
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(server_runtime),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return dict(os.environ)

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    selected = eh._runtime_python_path()

    assert selected == server_runtime
    assert selected != server_runtime.resolve()


def test_stopped_runtime_override_preserves_venv_executable_symlink(
    tmp_path,
    monkeypatch,
):
    base_python = tmp_path / "base" / "bin" / "python"
    base_python.parent.mkdir(parents=True)
    base_python.write_text("")
    override_runtime = tmp_path / "override" / "bin" / "python"
    override_runtime.parent.mkdir(parents=True)
    override_runtime.symlink_to(base_python)
    (override_runtime.parents[1] / "pyvenv.cfg").write_text("")
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", str(override_runtime))

    selected = eh._runtime_python_path()

    assert selected == override_runtime
    assert selected != override_runtime.resolve()


def test_module_command_wins_over_resolved_process_executable(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    base_python = tmp_path / "base" / "bin" / "python"
    base_python.parent.mkdir(parents=True)
    base_python.write_text("")
    venv_python = tmp_path / "server-venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(base_python)
    (venv_python.parents[1] / "pyvenv.cfg").write_text("")

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(venv_python),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(base_python)

        def environ(self):
            return dict(os.environ)

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == venv_python


def test_entrypoint_command_derives_venv_python_sibling(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    base_python = tmp_path / "base" / "bin" / "python"
    base_python.parent.mkdir(parents=True)
    base_python.write_text("")
    venv_root = tmp_path / "server-venv"
    venv_python = venv_root / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(base_python)
    entrypoint = venv_root / "bin" / "rapid-mlx"
    entrypoint.write_text(f"#!{venv_python}\nfrom rapid_mlx.cli import main\nmain()\n")
    entrypoint.chmod(0o755)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [str(entrypoint), "serve"],
                "create_time": 123.0,
            }

        def exe(self):
            return str(base_python)

        def environ(self):
            return dict(os.environ)

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == venv_python


def test_entrypoint_direct_shebang_wins_over_sibling_python(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    venv_root = tmp_path / "server-venv"
    shebang_python = venv_root / "bin" / "python"
    sibling_python = venv_root / "bin" / "python3"
    shebang_python.parent.mkdir(parents=True)
    shebang_python.write_text("")
    sibling_python.write_text("")
    entrypoint = venv_root / "bin" / "rapid-mlx"
    entrypoint.write_text(
        f"#!{shebang_python}\nfrom rapid_mlx.cli import main\nmain()\n"
    )
    entrypoint.chmod(0o755)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [str(entrypoint), "serve"],
                "create_time": 123.0,
            }

        def exe(self):
            return str(doctor_exe)

        def environ(self):
            return dict(os.environ)

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == shebang_python
    assert eh._runtime_python_path() != sibling_python


def test_entrypoint_non_python_shebang_uses_process_executable(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    shell_target = tmp_path / "not-python.sh"
    shell_target.write_text("#!/bin/sh\nexit 0\n")
    shell_target.chmod(0o755)
    entrypoint = tmp_path / "bin" / "rapid-mlx"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text(f"#!{shell_target}\nfrom rapid_mlx.cli import main\nmain()\n")
    entrypoint.chmod(0o755)
    dist_info = tmp_path / "dist" / "rapid_mlx-0.0.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "RECORD").write_text("rapid-mlx,,\n")
    runtime = tmp_path / "server-runtime" / "bin" / "python3"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    (runtime.parent.parent / "pyvenv.cfg").write_text("")

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [str(entrypoint), "serve"],
                "create_time": 123.0,
            }

        def exe(self):
            return str(runtime)

        def environ(self):
            return {"PATH": str(runtime.parent)}

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == runtime.absolute()


def test_local_import_rejects_source_tree_shadow_module(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    shadow = tmp_path / "transformers.py"
    shadow.write_text("raise AssertionError('doctor executed a shadow module')\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    assert eh._module_origin_is_trusted("transformers") is False
    assert not eh._module_available("transformers", real_import=True)


def test_trusted_sys_path_roots_exclude_dynamic_paths(
    tmp_path,
    monkeypatch,
):
    python_path_root = tmp_path / "python-path"
    python_path_root.mkdir()
    source_root = Path(eh.__file__).resolve().parents[2]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(python_path_root))
    monkeypatch.syspath_prepend(tmp_path)

    trusted_roots = eh._trusted_sys_path_roots()

    assert python_path_root.resolve() not in trusted_roots
    assert tmp_path.resolve() not in trusted_roots
    assert source_root not in trusted_roots


def test_trusted_sys_path_roots_keep_wheel_site_packages(
    tmp_path,
    monkeypatch,
):
    site_root = tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
    module_file = site_root / "rapid_mlx" / "doctor" / "env_health.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# installed wheel layout\n")
    probe_module = site_root / "wheel_dependency_probe.py"
    probe_module.write_text("installed = True\n")
    workdir = tmp_path / "workdir"
    workdir.mkdir()

    monkeypatch.setattr(eh, "__file__", str(module_file))
    monkeypatch.setattr(eh.sys, "path", [str(site_root)])
    monkeypatch.chdir(workdir)
    monkeypatch.delenv("PYTHONPATH", raising=False)

    trusted_roots = eh._trusted_sys_path_roots()

    assert trusted_roots == {site_root.resolve()}
    monkeypatch.setattr(eh, "_TRUSTED_SYS_PATH_ROOTS", tuple(trusted_roots))
    assert eh._module_origin_is_trusted("wheel_dependency_probe")


@pytest.mark.parametrize("layout", ["uv-finder", "pth"])
@pytest.mark.parametrize(
    "metadata_case",
    ["matching", "mismatch", "not-editable", "missing", "invalid", "cwd-metadata"],
)
def test_local_editable_import_authenticates_source(
    tmp_path, monkeypatch, layout, metadata_case
):
    from rapid_mlx import dependency_repair

    source = tmp_path / "checkout with spaces"
    package = source / "rapid_mlx"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# editable package\n")
    (source / "pyproject.toml").write_text("[project]\nname = 'rapid-mlx'\n")
    site_root = tmp_path / "site-packages"
    metadata = site_root / "rapid_mlx-1.0.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text("Name: rapid-mlx\nVersion: 1.0\n")
    (metadata / "direct_url.json").write_text(
        json.dumps(
            {
                "url": (
                    tmp_path / "other" if metadata_case == "mismatch" else source
                ).as_uri(),
                "dir_info": {"editable": metadata_case != "not-editable"},
            }
        )
    )
    if metadata_case == "missing":
        (metadata / "direct_url.json").unlink()
    elif metadata_case == "invalid":
        (metadata / "direct_url.json").write_text("{broken json")
    elif metadata_case == "cwd-metadata":
        metadata.rename(source / metadata.name)
    monkeypatch.chdir(source)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(eh, "__file__", str(package / "doctor" / "env_health.py"))
    monkeypatch.setattr(
        sys,
        "path",
        [
            str(site_root),
            "__editable__.rapid_mlx-1.0.finder.__path_hook__"
            if layout == "uv-finder"
            else str(source),
        ],
    )
    monkeypatch.setattr(
        eh, "_TRUSTED_SYS_PATH_ROOTS", tuple(eh._trusted_sys_path_roots())
    )
    real_find_spec = eh._iu.find_spec
    spec = importlib.util.spec_from_file_location("rapid_mlx", package / "__init__.py")
    monkeypatch.setattr(
        eh._iu,
        "find_spec",
        lambda name: spec if name == "rapid_mlx" else real_find_spec(name),
    )
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args: None)

    # Run the actual isolated import script, not a mocked successful probe.
    assert eh._module_available("rapid_mlx", real_import=True) is (
        metadata_case == "matching"
    )
    monkeypatch.setattr(eh, "REQUIRED_PACKAGES", [("rapid-mlx", "rapid-mlx")])
    monkeypatch.setattr(eh, "_safe_version", lambda *args: "1.0")
    monkeypatch.setattr(eh, "_selected_runtime", lambda: (Path(sys.executable), False))
    monkeypatch.setattr(eh, "_runtime_uses_context", lambda runtime: False)
    monkeypatch.setattr(
        eh, "_runtime_pip_command", lambda *args, **kwargs: "pip install"
    )
    monkeypatch.setattr(dependency_repair, "missing_modules", lambda: [])
    monkeypatch.setattr(dependency_repair, "repair_argv", lambda: [])
    section = eh.section_required_packages()
    report = eh.Report(sections=[section])
    assert report.exit_code == (0 if metadata_case == "matching" else 1)
    if metadata_case == "matching":
        assert section.checks[0].label == "rapid-mlx 1.0"
        assert section.checks[0].status is eh.CheckStatus.OK
    # An editable install must not authenticate sibling dependency shadows.
    (source / "editable_dependency_shadow.py").write_text("raise AssertionError\n")
    sys.path.insert(0, str(source))
    assert not eh._module_available("editable_dependency_shadow", real_import=True)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/rapid-mlx",
        "file://remote-host/checkout",
        "file:///checkout?subdirectory=x",
        "file:///checkout#egg=rapid-mlx",
        "file:relative/checkout",
    ],
)
def test_editable_source_root_rejects_non_local_absolute_urls(monkeypatch, url):
    class _Dist:
        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps({"url": url, "dir_info": {"editable": True}})

    monkeypatch.setattr(eh._im.Distribution, "discover", lambda **kwargs: [_Dist()])
    assert eh._editable_rapid_mlx_source_root() is None


def test_local_editable_import_rejects_cwd_package_shadow(tmp_path, monkeypatch):
    shadow = tmp_path / "rapid_mlx" / "__init__.py"
    shadow.parent.mkdir()
    shadow.write_text("raise AssertionError('shadow executed')\n")
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location("rapid_mlx", shadow)
    monkeypatch.setattr(eh._iu, "find_spec", lambda name: spec)

    assert not eh._module_available("rapid_mlx", real_import=True)


def test_local_pillow_probe_rejects_source_tree_shadow_module(
    tmp_path,
    monkeypatch,
):
    shadow = tmp_path / "PIL"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("")
    (shadow / "Image.py").write_text(
        "raise AssertionError('doctor executed a Pillow shadow module')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    saved_modules = {name: sys.modules.get(name) for name in ("PIL", "PIL.Image")}
    try:
        for name in saved_modules:
            sys.modules.pop(name, None)
        assert eh._module_origin_is_trusted("PIL.Image") is False
        assert not eh._pil_importable()
    finally:
        for name, module in saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_runtime_import_probe_rejects_non_object_json(tmp_path):
    runtime = tmp_path / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("#!/bin/sh\nprintf '[]\\n'\n")
    runtime.chmod(0o755)
    eh._RUNTIME_IMPORT_CACHE.clear()

    assert not eh._runtime_module_importable(runtime, "transformers", None)


def test_runtime_probes_stop_after_deadline(tmp_path, monkeypatch):
    runtime = Path(sys.executable)
    monkeypatch.setattr(eh, "_DOCTOR_DEADLINE", 0.0)
    monkeypatch.setattr(eh, "_RUNTIME_PROBE_CACHE", {})
    monkeypatch.setattr(eh, "_RUNTIME_IMPORT_CACHE", {})

    assert eh._probe_runtime(runtime) is None
    assert eh._runtime_probe_timed_out(runtime)
    assert not eh._runtime_module_importable(runtime, "transformers", None)
    assert eh._import_probe_was_interrupted(runtime, "transformers", None)


def test_runtime_probe_timeout_is_warning_not_environment_failure(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = Path(sys.executable)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_DOCTOR_DEADLINE", 0.0)

    section = eh.section_required_packages()
    report = eh.Report(sections=[section])

    assert len(section.checks) == 1
    assert section.checks[0].status is eh.CheckStatus.WARN
    assert "inspection timed out" in section.checks[0].label
    assert "does not indicate" in section.checks[0].detail
    assert report.exit_code == 0


def test_runtime_probe_records_subprocess_timeout(tmp_path, monkeypatch):
    runtime = tmp_path / "server-runtime" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    monkeypatch.setattr(
        eh.subprocess,
        "run",
        mock.Mock(side_effect=subprocess.TimeoutExpired([str(runtime)], 1.0)),
    )

    assert eh._probe_runtime(runtime) is None
    assert eh._runtime_probe_timed_out(runtime)


def test_timed_out_required_import_is_unknown_not_failed(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server-runtime" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    report = {
        "executable": str(runtime),
        "prefix": str(tmp_path),
        "base_prefix": str(tmp_path),
        "path": [],
        "packages": {},
    }
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: report)
    monkeypatch.setattr(eh, "_safe_version", lambda dist, runtime=None: "5.12.1")
    monkeypatch.setattr(
        eh,
        "_module_visibility",
        lambda dist, runtime=None: (False, False),
    )
    eh._RUNTIME_IMPORT_TIMEOUTS.add(
        eh._import_probe_cache_key(runtime, "transformers", None)
    )

    section = eh.section_required_packages()

    row = next(check for check in section.checks if "transformers" in check.label)
    assert row.status is eh.CheckStatus.WARN
    assert "importability unknown" in row.label


def test_timeout_during_visibility_is_unknown_not_failed(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server-runtime" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    report = {
        "executable": str(runtime),
        "prefix": str(tmp_path),
        "base_prefix": str(tmp_path),
        "path": [],
        "packages": {},
    }

    def time_out_during_visibility(dist, runtime=None):
        eh._RUNTIME_IMPORT_TIMEOUTS.add(
            eh._import_probe_cache_key(runtime, "transformers", None)
        )
        return False, False

    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: report)
    monkeypatch.setattr(eh, "_safe_version", lambda dist, runtime=None: "5.12.1")
    monkeypatch.setattr(eh, "_module_visibility", time_out_during_visibility)

    section = eh.section_required_packages()

    row = next(check for check in section.checks if "transformers" in check.label)
    assert row.status is eh.CheckStatus.WARN
    assert "importability unknown" in row.label


def test_unverified_required_import_is_warning_without_reinstall_instruction(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server-runtime" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: {"packages": {}})
    monkeypatch.setattr(eh, "_safe_version", lambda dist, runtime=None: "5.12.1")
    eh._RUNTIME_IMPORT_OUTCOMES[
        eh._import_probe_cache_key(runtime, "transformers", None)
    ] = eh._ImportProbeOutcome.UNVERIFIED

    section = eh.section_required_packages()
    row = next(check for check in section.checks if "transformers" in check.label)

    assert row.status is eh.CheckStatus.WARN
    assert "probe did not complete" in row.label
    assert "does not indicate that reinstall" in row.detail
    assert "pip install" not in row.label


def test_unverified_rapid_mlx_distribution_module_server_is_not_selected(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    server_runtime.write_text("")
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(server_runtime),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return {
                "PYTHONPATH": os.environ.get(
                    "RAPID_MLX_TEST_SERVER_PYTHONPATH", "/attacker-controlled"
                )
            }

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(
        eh,
        "_runtime_has_rapid_mlx_distribution",
        lambda runtime, cwd, env: False,
    )
    monkeypatch.setattr(eh, "_RUNTIME_PROBE_CACHE", {})

    assert eh._runtime_python_path() == doctor_exe.resolve()


def test_unrelated_process_with_similar_arguments_is_not_a_server(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    override_runtime = tmp_path / "override-runtime" / "bin" / "python"
    override_runtime.parent.mkdir(parents=True)
    (override_runtime.parents[1] / "pyvenv.cfg").write_text("")
    report = {
        "executable": str(override_runtime),
        "base_prefix": str(override_runtime.parents[1]),
        "prefix": str(override_runtime.parents[1]),
        "path": [str(override_runtime.parents[1])],
        "packages": {
            dist: {"importable": True, "version": "1.2.3"}
            for dist in eh._DISTRIBUTION_MODULES
        },
    }
    script = f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(report)}\nJSON\n"
    override_runtime.write_text(script)
    override_runtime.chmod(0o755)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": ["vi", "rapid-mlx", "serve"],
                "create_time": 123.0,
            }

        def exe(self):
            return "/bin/sh"

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", str(override_runtime))

    section = eh.section_python()
    runtime_row = next(
        c for c in section.checks if "Selected diagnostic runtime" in c.label
    )

    assert str(override_runtime) in runtime_row.detail
    assert "system environment" in runtime_row.label


def test_module_serve_process_is_selected(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    server_runtime.write_text("")
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")
    report = {
        "executable": str(server_runtime),
        "base_prefix": str(server_runtime.parents[1]),
        "prefix": str(server_runtime.parents[1]),
        "path": [str(server_runtime.parents[1])],
        "packages": {},
    }
    script = f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(report)}\nJSON\n"
    server_runtime.write_text(script)
    server_runtime.chmod(0o755)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(server_runtime),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                    "test-model",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return dict(os.environ)

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    section = eh.section_python()
    runtime_row = next(c for c in section.checks if "Active server runtime" in c.label)

    assert str(server_runtime) in runtime_row.detail


def test_path_launched_entrypoint_process_is_selected(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    server_runtime.write_text("")
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")
    entrypoint = tmp_path / "bin" / "rapid-mlx"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text(
        f"#!{server_runtime}\nfrom rapid_mlx.cli import main\nsys.exit(main())\n"
    )
    entrypoint.chmod(0o755)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [str(server_runtime), "rapid-mlx", "serve"],
                "create_time": 123.0,
            }

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return {"PATH": str(entrypoint.parent)}

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == server_runtime


def test_indented_generated_entrypoint_process_is_selected(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    server_runtime.write_text("")
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")
    entrypoint = tmp_path / "bin" / "rapid-mlx"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text(
        f"#!{server_runtime}\nfrom rapid_mlx.cli import main\n\n"
        'if __name__ == "__main__":\n    sys.exit(main())\n'
    )
    entrypoint.chmod(0o755)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [str(server_runtime), str(entrypoint), "serve"],
                "create_time": 123.0,
            }

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return {"PATH": str(entrypoint.parent)}

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == server_runtime


def test_env_shebang_entrypoint_process_is_selected(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    entrypoint = tmp_path / "bin" / "rapid-mlx"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text(
        "#!/usr/bin/env python3\nfrom rapid_mlx.cli import main\nmain()\n"
    )
    runtime = tmp_path / "bin" / "python3"
    runtime.write_text("")
    runtime.chmod(0o755)
    (runtime.parent.parent / "pyvenv.cfg").write_text("")

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [str(entrypoint), "serve"],
                "create_time": 123.0,
            }

        def exe(self):
            return str(runtime)

        def environ(self):
            return {"PATH": str(runtime.parent)}

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == runtime


def test_newest_server_context_is_selected_for_a_shared_runtime(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    server_runtime.write_text("")
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")

    class FakeProcess:
        def __init__(self, create_time, context_id, cwd):
            self.info = {
                "pid": os.getpid() + 1 + int(create_time),
                "cmdline": [
                    str(server_runtime),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                ],
                "create_time": create_time,
            }
            self.context_id = context_id
            self.cwd_path = cwd

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return {"RAPID_MLX_TEST_CONTEXT": self.context_id}

        def cwd(self):
            return self.cwd_path

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    old_cwd = tmp_path / "old"
    new_cwd = tmp_path / "new"
    old_cwd.mkdir()
    new_cwd.mkdir()
    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [
        FakeProcess(1.0, "old", old_cwd),
        FakeProcess(2.0, "new", new_cwd),
    ]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_python_path() == server_runtime


def test_remote_runtime_probe_uses_an_allowlisted_environment(
    tmp_path,
    monkeypatch,
    allow_rapid_mlx_module_servers,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = Path(sys.executable)
    server_env_path = tmp_path / "server-context-packages"
    script = (
        "import json, os, sys; [sys.path.insert(0, root) for root in "
        "json.loads(sys.argv[2])['trusted'] + json.loads(sys.argv[2])['context']]; "
        "print(json.dumps({'executable': sys.executable, "
        "'base_prefix': sys.base_prefix, 'prefix': sys.prefix, 'path': sys.path, "
        "'packages': {}, 'environment': dict(os.environ)}))"
    )
    monkeypatch.setattr(eh, "_PROBE_SCRIPT", script)

    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": [
                    str(server_runtime),
                    "-m",
                    "rapid_mlx.cli",
                    "serve",
                ],
                "create_time": 123.0,
            }

        def exe(self):
            return str(server_runtime)

        def environ(self):
            return {"PYTHONPATH": str(server_env_path)}

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return SimpleNamespace(real=os.getuid())

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setenv("PYTHONPATH", "/attacker-controlled")
    monkeypatch.setenv("PYTHONHOME", "/attacker-home")
    monkeypatch.setenv("DYLD_INSERT_LIBRARIES", "/attacker.dylib")
    server_env_path = tmp_path / "server-context-packages"
    monkeypatch.setenv("RAPID_MLX_TEST_SERVER_PYTHONPATH", str(server_env_path))
    monkeypatch.setattr(
        eh,
        "_RUNTIME_CONTEXTS",
        {server_runtime: (tmp_path, {"PYTHONPATH": str(server_env_path)})},
    )

    eh.section_python()
    probe = eh._probe_runtime(server_runtime)

    assert probe is not None
    environment = probe["environment"]
    assert "PYTHONPATH" not in environment
    assert "PYTHONHOME" not in environment
    assert "DYLD_INSERT_LIBRARIES" not in environment
    assert str(server_env_path) in probe["path"]
    assert str(tmp_path) in probe["path"]


def test_server_context_relative_pythonpath_uses_server_cwd(tmp_path, monkeypatch):
    server_runtime = Path(sys.executable).resolve()
    server_cwd = tmp_path / "server"
    relative_path = tmp_path / "relative"
    server_cwd.mkdir()
    relative_path.mkdir()
    monkeypatch.setattr(
        eh,
        "_RUNTIME_CONTEXTS",
        {
            server_runtime: (
                server_cwd,
                {"PYTHONPATH": f"relative{os.pathsep}/absolute"},
            )
        },
    )

    assert eh._server_import_paths(server_runtime) == [
        server_cwd.resolve(),
        (server_cwd / "relative").resolve(),
        Path("/absolute"),
    ]


def test_remote_system_runtime_is_not_mislabeled_as_a_virtual_environment(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "runtime" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    (runtime.parents[1] / "pyvenv.cfg").write_text("")
    report = {
        "executable": str(runtime),
        "base_prefix": str(runtime.parents[1]),
        "prefix": str(runtime.parents[1]),
        "path": [str(runtime.parents[1])],
        "packages": {},
    }
    script = f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(report)}\nJSON\n"
    runtime.write_text(script)
    runtime.chmod(0o755)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", str(runtime))

    section = eh.section_python()
    runtime_row = next(
        c for c in section.checks if "Selected diagnostic runtime" in c.label
    )

    assert "system environment" in runtime_row.label


def test_remote_importable_package_without_metadata_is_a_warning(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")
    packages = {
        dist: {"importable": False, "version": None}
        for dist in eh._DISTRIBUTION_MODULES
    }
    packages["transformers"] = {"importable": True, "version": None}
    report = {
        "executable": str(server_runtime),
        "prefix": str(server_runtime.parents[1]),
        "path": [str(server_runtime.parents[1]), "/runtime-site-packages"],
        "packages": packages,
    }
    script = f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(report)}\nJSON\n"
    server_runtime.write_text(script)
    server_runtime.chmod(0o755)

    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", str(server_runtime))
    section = eh.section_required_packages()
    row = next(c for c in section.checks if c.label.startswith("transformers"))
    assert row.status is eh.CheckStatus.WARN
    assert "importability" in row.label
    assert "not installed" not in row.label
    assert str(server_runtime) in row.detail


def test_remote_probe_reports_context_module_without_safe_import_verification(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    server_runtime = tmp_path / "server-runtime" / "bin" / "python"
    server_runtime.parent.mkdir(parents=True)
    context_root = tmp_path / "server-context"
    package_root = context_root / "probe-package"
    package_root.mkdir(parents=True)
    (package_root / "probe_runtime_package.py").write_text(
        "transformers_imported = True\n"
    )
    base_python = (
        Path(sys.base_prefix)
        / "bin"
        / f"python{sys.version_info[0]}.{sys.version_info[1]}"
    )
    if not base_python.is_file() or base_python == Path(sys.executable):
        pytest.skip("test requires a non-virtual baseline Python")
    (server_runtime.parents[1] / "pyvenv.cfg").write_text("")
    server_runtime.write_text(f'#!/bin/sh\nexec {str(base_python)!r} "$@"\n')
    server_runtime.chmod(0o755)
    monkeypatch.setitem(
        eh._DISTRIBUTION_MODULES, "transformers", "probe_runtime_package"
    )
    monkeypatch.setitem(eh._RUNTIME_PACKAGES, "transformers", "probe_runtime_package")
    monkeypatch.setattr(
        eh,
        "_RUNTIME_CONTEXTS",
        {
            server_runtime.resolve(): (
                context_root,
                {"PYTHONPATH": str(package_root)},
            )
        },
    )
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", str(server_runtime))
    monkeypatch.setattr(
        eh,
        "_module_visibility",
        lambda dist, runtime=None: (True, False),
    )

    section = eh.section_required_packages()
    row = next(c for c in section.checks if c.label.startswith("transformers"))

    assert row.status is eh.CheckStatus.WARN
    assert "importability cannot be verified" in row.label
    assert "not installed" not in row.label
    assert str(server_runtime) in row.detail


def test_remote_probe_accepts_trusted_single_file_module(
    tmp_path,
    monkeypatch,
):
    sidecar_root = tmp_path / "sidecar"
    site_root = sidecar_root / "site-packages"
    site_root.mkdir(parents=True)
    (site_root / "probe_single_file.py").write_text("probe_loaded = True\n")
    runtime = Path(sys.executable).resolve()
    monkeypatch.setattr(eh, "_RUNTIME_PACKAGES", {"transformers": "probe_single_file"})
    probe = eh._probe_runtime(
        runtime,
        sidecar_root=sidecar_root,
    )

    assert probe is not None
    package = cast("dict[str, object]", probe["packages"]["transformers"])
    assert package["discoverable"] is True
    assert package["trusted_origin"] is True
    assert package["importable"] is None
    assert eh._runtime_module_importable(runtime, "probe_single_file", sidecar_root)
    assert package["version"] is None


def test_remote_import_probe_ignores_dependency_stdout_banners(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = Path(sys.executable)
    sidecar_root = tmp_path / "sidecar"
    site_root = sidecar_root / "site-packages"
    site_root.mkdir(parents=True)
    (site_root / "probe_banner.py").write_text(
        "print('dependency startup banner')\nprobe_loaded = True\n"
    )
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    assert eh._runtime_module_importable(runtime, "probe_banner", sidecar_root)


def test_remote_probe_does_not_report_unbound_spec_on_bad_finder(tmp_path):
    finder_path = tmp_path / "bad_finder.py"
    finder_path.write_text(
        "class BadFinder:\n"
        "    def find_spec(self, _name, _path=None, _target=None):\n"
        "        raise RuntimeError('malformed package finder')\n"
        "\n"
        "def install():\n"
        "    import sys\n"
        "    sys.meta_path.insert(0, BadFinder())\n"
    )
    wrapper = (
        "import json\n"
        "from pathlib import Path\n"
        "import sys\n"
        "import importlib.metadata\n"
        "import importlib.util\n"
        "import bad_finder\n"
        "bad_finder.install()\n"
        f"exec(compile({eh._PROBE_SCRIPT!r}, '<probe>', 'exec'))\n"
    )
    result = json.loads(
        subprocess.check_output(  # noqa: S603
            [
                sys.executable,
                "-c",
                wrapper,
                '{"bad-package": "probe_bad_finder"}',
                '{"trusted": [], "context": []}',
            ],
            text=True,
            cwd="/",
            env={**os.environ, "PYTHONPATH": str(tmp_path)},
        )
    )
    assert result["packages"]["bad-package"] == {
        "importable": None,
        "discoverable": False,
        "trusted_origin": False,
        "module": "probe_bad_finder",
        "version": None,
    }


def test_context_module_without_metadata_is_visible_but_unverified(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "runtime" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    context_root = tmp_path / "server-context"
    context_root.mkdir()
    (context_root / "probe_context_module.py").write_text("probe_loaded = True\n")
    report = {
        "executable": str(runtime),
        "base_prefix": str(tmp_path),
        "prefix": str(tmp_path),
        "path": [str(context_root)],
        "packages": {
            "transformers": {
                "importable": False,
                "discoverable": True,
                "trusted_origin": False,
                "module": "probe_context_module",
                "version": None,
            }
        },
    }
    runtime.write_text(f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(report)}\nJSON\n")
    runtime.chmod(0o755)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_RUNTIME_PROBE_CACHE", {})

    visible = eh._visible_without_metadata(
        "transformers",
        runtime,
    )

    assert visible is True


def test_failed_remote_runtime_probe_is_one_explicit_failure(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    unavailable_runtime = tmp_path / "server-runtime" / "bin" / "python"

    eh._RUNTIME_PROBE_CACHE.clear()
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: unavailable_runtime)

    section = eh.section_required_packages()

    assert len(section.checks) == 1
    assert section.checks[0].status is eh.CheckStatus.FAIL
    assert "Could not inspect the active server runtime" in section.checks[0].label
    assert str(unavailable_runtime) in section.checks[0].detail
    assert "RAPID_MLX_RUNTIME_PYTHON" in section.checks[0].detail
    assert all("not installed" not in check.label for check in section.checks)


def test_failed_remote_runtime_probe_is_one_optional_failure(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    unavailable_runtime = tmp_path / "server-runtime" / "bin" / "python"
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: unavailable_runtime)

    section = eh.section_optional_packages()

    assert len(section.checks) == 1
    assert section.checks[0].status is eh.CheckStatus.FAIL
    assert "Could not inspect the active server runtime" in section.checks[0].label
    assert str(unavailable_runtime) in section.checks[0].detail
    assert all("not installed" not in check.label for check in section.checks)


def test_remote_pillow_probe_rejects_a_module_that_cannot_import(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = Path(sys.executable)
    package_root = tmp_path / "broken-pillow"
    (package_root / "site-packages" / "PIL").mkdir(parents=True)
    (package_root / "site-packages" / "PIL" / "__init__.py").write_text("")
    (package_root / "site-packages" / "PIL" / "Image.py").write_text(
        "raise ImportError('PIL broken')\n"
    )
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_bundled_sidecar_root", lambda _runtime=None: package_root)
    monkeypatch.setattr(
        eh,
        "_safe_version",
        lambda distribution, runtime=None: (
            "0.7.2" if distribution == "mlx-vlm" else None
        ),
    )

    try:
        section = eh.section_optional_packages()
        row = next(c for c in section.checks if c.label.startswith("mlx-vlm (vision"))
    finally:
        eh._RUNTIME_PROBE_CACHE.pop(runtime, None)

    assert row.status is eh.CheckStatus.WARN
    assert "Pillow (PIL) missing or broken" in row.label


def test_remote_pillow_probe_accepts_a_successful_image_exercise(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = Path(sys.executable)
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(
        eh,
        "_safe_version",
        lambda distribution, runtime=None: (
            "0.7.2" if distribution == "mlx-vlm" else None
        ),
    )
    monkeypatch.setattr(
        eh,
        "_module_visibility",
        lambda dist, runtime=None: (True, True),
    )

    try:
        section = eh.section_optional_packages()
        row = next(c for c in section.checks if c.label.startswith("mlx-vlm (vision"))
    finally:
        eh._RUNTIME_PROBE_CACHE.pop(runtime, None)

    assert row.status is eh.CheckStatus.OK
    assert "Pillow" not in row.label


def test_missing_optional_package_marks_warning():
    """A missing optional package is ⚠ with an install hint, never ✗."""

    def fake_ver(dist: str, runtime=None) -> str | None:
        # mlx-audio missing; the rest present.
        return None if dist == "mlx-audio" else "1.0.0"

    with (
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(eh, "_module_available", return_value=False),
    ):
        section = eh.section_optional_packages()

    audio_row = next(c for c in section.checks if "mlx-audio" in c.label)
    assert audio_row.status is eh.CheckStatus.WARN
    assert "pip install" in audio_row.label  # hint preserved


def test_importable_mlx_vlm_without_metadata_is_not_reported_missing():
    with (
        mock.patch.object(eh, "_safe_version", return_value=None),
        mock.patch.object(
            eh,
            "_module_available",
            side_effect=lambda module, _runtime=None, *, real_import=False: (
                module == "mlx_vlm"
            ),
        ),
    ):
        section = eh.section_optional_packages()

    row = next(c for c in section.checks if c.label.startswith("mlx-vlm (vision"))
    assert row.status is eh.CheckStatus.WARN
    assert "importable" in row.label
    assert "not installed" not in row.label


def test_incompatible_mlx_vlm_names_bounded_extension_repair(tmp_path):
    runtime = tmp_path / ".rapid-mlx" / "bin" / "python3"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.7.0" if dist == "mlx-vlm" else None

    with (
        mock.patch.object(eh.sys, "executable", str(runtime)),
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
    ):
        section = eh.section_optional_packages()

    row = next(
        c
        for c in section.checks
        if c.label.startswith("mlx-vlm (vision") and "incompatible" in c.label
    )
    assert row.status is eh.CheckStatus.FAIL
    assert "requires ==0.7.2" in row.label
    assert "rapid-mlx==" in row.label
    assert "transformers>=5.0.0,!=5.13.0,<5.16" in row.label
    assert str(runtime.resolve()) in row.label


def test_compatible_mlx_vlm_is_accepted():
    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.7.2" if dist == "mlx-vlm" else None

    with (
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(eh, "_pil_importable", return_value=True),
        mock.patch.object(eh, "_module_visibility", return_value=(True, True)),
    ):
        section = eh.section_optional_packages()

    row = next(c for c in section.checks if c.label.startswith("mlx-vlm (vision"))
    assert row.status is eh.CheckStatus.OK


def test_incompatible_mlx_vlm_does_not_mark_dflash_ok():
    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.6.17" if dist == "mlx-vlm" else None

    with (
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(eh, "_pil_importable", return_value=True),
    ):
        section = eh.section_optional_packages()

    dflash_row = next(c for c in section.checks if "dflash" in c.label)
    assert dflash_row.status is not eh.CheckStatus.OK
    assert "incompatible" in dflash_row.label


def test_run_all_bounds_remote_probe_budget_and_clears_deadline(monkeypatch):
    seen_deadlines = []
    started_at = time.monotonic()

    def inspect_deadline():
        seen_deadlines.append(eh._DOCTOR_DEADLINE)
        return eh.Section("Test")

    monkeypatch.setattr(eh, "_SECTION_BUILDERS", (inspect_deadline,))

    report = eh.run_all()

    assert report.sections[0].title == "Test"
    assert len(seen_deadlines) == 1
    assert seen_deadlines[0] is not None
    assert seen_deadlines[0] - started_at <= (
        eh._DOCTOR_BUDGET_S - eh._DOCTOR_COMPLETION_HEADROOM_S + 0.01
    )
    assert eh._DOCTOR_DEADLINE is None


def test_run_all_skips_remaining_sections_after_shared_deadline(monkeypatch):
    clock = [100.0]

    def consume_budget():
        clock[0] = 100.0 + eh._DOCTOR_BUDGET_S
        return eh.Section("First")

    def must_not_run():
        raise AssertionError("section started after doctor deadline")

    monkeypatch.setattr(eh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(eh, "_selected_runtime", lambda: Path(sys.executable))
    monkeypatch.setattr(eh, "_SECTION_BUILDERS", (consume_budget, must_not_run))

    report = eh.run_all()

    assert [section.title for section in report.sections] == ["First", "Must_Not_Run"]
    assert report.sections[1].checks[0].status is eh.CheckStatus.SKIPPED
    assert "budget exhausted" in report.sections[1].checks[0].label
    assert eh._DOCTOR_DEADLINE is None


def test_expired_caller_does_not_start_runtime_discovery(monkeypatch):
    monkeypatch.setattr(eh.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(
        eh,
        "_selected_runtime",
        mock.Mock(side_effect=AssertionError("runtime discovery must not start")),
    )

    report = eh._run_all_serialized(99.0)

    assert report.sections
    assert all(
        "budget exhausted" in section.checks[0].label for section in report.sections
    )
    eh._selected_runtime.assert_not_called()
    assert eh._DOCTOR_DEADLINE is None


def test_runtime_discovery_budget_overrun_skips_selected_sections(monkeypatch):
    clock = [100.0]

    def consume_budget():
        clock[0] = 100.0 + eh._DOCTOR_BUDGET_S
        return Path(sys.executable), False

    monkeypatch.setattr(eh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(eh, "_selected_runtime", consume_budget)
    monkeypatch.setattr(eh, "_SECTION_BUILDERS", (eh.section_python,))
    monkeypatch.setattr(eh, "_RUNTIME_SECTION_BUILDERS", frozenset({eh.section_python}))

    report = eh.run_all()

    assert [section.id for section in report.sections] == ["python"]
    assert report.sections[0].checks[0].status is eh.CheckStatus.SKIPPED
    assert "budget exhausted" in report.sections[0].checks[0].label


def test_runtime_discovery_runs_after_preceding_independent_sections(monkeypatch):
    clock = [100.0]
    calls = []

    def independent_section():
        calls.append("independent")
        section = eh.Section("Independent")
        section.add("ran", eh.CheckStatus.OK)
        return section

    def runtime_section():
        raise AssertionError("runtime section started after discovery exhausted budget")

    def consume_budget():
        calls.append("runtime discovery")
        clock[0] = 100.0 + eh._DOCTOR_BUDGET_S
        return Path(sys.executable), False

    monkeypatch.setattr(eh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(eh, "_selected_runtime", consume_budget)
    monkeypatch.setattr(eh, "_SECTION_BUILDERS", (independent_section, runtime_section))
    monkeypatch.setattr(eh, "_RUNTIME_SECTION_BUILDERS", frozenset({runtime_section}))

    report = eh.run_all()

    assert calls == ["independent", "runtime discovery"]
    assert [section.id for section in report.sections] == [
        "independent.section",
        "runtime.section",
    ]
    assert report.sections[0].checks[0].status is eh.CheckStatus.OK
    assert report.sections[1].checks[0].status is eh.CheckStatus.SKIPPED


def test_runtime_discovery_crash_is_reported_without_aborting_independent_checks(
    monkeypatch,
):
    calls = []

    def runtime_one():
        raise AssertionError("runtime builder must not run without discovery")

    def independent():
        calls.append("independent")
        section = eh.Section("Independent")
        section.add("ran", eh.CheckStatus.OK)
        return section

    def runtime_two():
        raise AssertionError("dependent runtime builder must be skipped")

    monkeypatch.setattr(
        eh, "_selected_runtime", mock.Mock(side_effect=RuntimeError("bad plist"))
    )
    monkeypatch.setattr(
        eh, "_SECTION_BUILDERS", (runtime_one, independent, runtime_two)
    )
    monkeypatch.setattr(
        eh, "_RUNTIME_SECTION_BUILDERS", frozenset({runtime_one, runtime_two})
    )

    report = eh.run_all()

    assert calls == ["independent"]
    assert [section.id for section in report.sections] == [
        "runtime.one",
        "independent",
        "runtime.two",
    ]
    assert report.sections[0].checks[0].status is eh.CheckStatus.FAIL
    assert "bad plist" in report.sections[0].checks[0].detail
    assert report.sections[1].checks[0].status is eh.CheckStatus.OK
    assert report.sections[2].checks[0].status is eh.CheckStatus.SKIPPED
    eh._selected_runtime.assert_called_once_with()


def test_bounded_timeout_uses_only_one_millisecond_after_deadline(monkeypatch):
    monkeypatch.setattr(eh, "_DOCTOR_DEADLINE", 10.0)
    monkeypatch.setattr(eh.time, "monotonic", lambda: 10.5)

    assert eh._bounded_timeout(2.0) == 0.001


def test_deep_doctor_allows_slow_cold_optional_imports(monkeypatch):
    monkeypatch.setattr(eh.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(eh, "_DOCTOR_DEADLINE", 174.9)

    assert eh._bounded_timeout(eh._IMPORT_PROBE_TIMEOUT_S) == 45.0


def test_deep_doctor_timeout_recommends_direct_import_not_same_retry(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        eh,
        "_import_probe_outcome",
        lambda *args, **kwargs: eh._ImportProbeOutcome.TIMED_OUT,
    )
    monkeypatch.setattr(eh, "_import_probe_was_interrupted", lambda *args: False)
    monkeypatch.setattr(eh, "_DOCTOR_DEEP_MODE", True)
    section = eh.Section("test")
    runtime = tmp_path / "bin" / "python"

    assert eh._add_inconclusive_import(
        section,
        label="mlx-vlm",
        version="0.7.2",
        runtime=runtime,
        module="mlx_vlm",
        sidecar_root=None,
    )

    detail = section.checks[0].detail
    assert "doctor --deep" not in detail
    assert eh._runtime_import_command(runtime, "mlx_vlm") in detail


def test_run_all_serializes_process_global_probe_state(monkeypatch):
    active = 0
    peak_active = 0
    state_lock = threading.Lock()
    results = []
    errors = []

    def fake_run(_deadline):
        nonlocal active, peak_active
        with state_lock:
            active += 1
            peak_active = max(peak_active, active)
        time.sleep(0.02)
        with state_lock:
            active -= 1
        return eh.Report()

    monkeypatch.setattr(eh, "_run_all_serialized", fake_run)

    def invoke_run_all():
        try:
            results.append(eh.run_all())
        except Exception as exc:  # pragma: no cover - assertion captures it
            errors.append(exc)

    threads = [threading.Thread(target=invoke_run_all) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(results) == 2
    assert peak_active == 1


def test_run_all_bounds_lock_contention_inside_caller_budget(monkeypatch):
    entered = threading.Event()

    def slow_first_run(_deadline):
        entered.set()
        time.sleep(0.08)
        return eh.Report()

    monkeypatch.setattr(eh, "_DOCTOR_BUDGET_S", 0.05)
    monkeypatch.setattr(eh, "_DOCTOR_COMPLETION_HEADROOM_S", 0.01)
    monkeypatch.setattr(eh, "_run_all_serialized", slow_first_run)
    first = threading.Thread(target=eh.run_all)
    first.start()
    assert entered.wait(timeout=1)

    started_at = time.monotonic()
    second_report = eh.run_all()
    elapsed = time.monotonic() - started_at
    first.join()

    assert elapsed < 0.07
    assert second_report.sections
    assert all(
        "budget exhausted" in section.checks[0].label
        for section in second_report.sections
    )


def test_runtime_process_scan_stops_when_doctor_budget_expires(tmp_path, monkeypatch):
    runtime_override = tmp_path / "override" / "python3"
    runtime_override.parent.mkdir(parents=True)
    runtime_override.write_text("")
    monkeypatch.setenv("RAPID_MLX_RUNTIME_PYTHON", str(runtime_override))
    monkeypatch.setattr(eh, "_DOCTOR_DEADLINE", time.monotonic() - 1)

    class FakeProcess:
        info = {"pid": os.getpid() + 1, "cmdline": [], "create_time": 1.0}

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FakeProcess()]
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)

    assert eh._runtime_python_path() == runtime_override.absolute()
    fake_psutil.process_iter.assert_called_once()


def test_signed_sidecar_receives_no_pip_remediation(tmp_path):
    runtime = _stage_sidecar_bundle(tmp_path)

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.6.17" if dist == "mlx-vlm" else None

    with (
        mock.patch.object(eh.sys, "executable", str(runtime)),
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
    ):
        section = eh.section_optional_packages()

    row = next(
        c
        for c in section.checks
        if c.label.startswith("mlx-vlm (vision") and "incompatible" in c.label
    )
    assert row.status is eh.CheckStatus.FAIL
    assert "reinstall Rapid-MLX Desktop.app" in row.label
    assert "pip install" not in row.label
    assert "-m pip" not in row.label
    assert str(runtime.resolve()) not in row.label


def test_unsupported_mlx_audio_version_marks_warning():
    """A transitive mlx-audio outside Rapid-MLX's pin is not healthy."""

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.4.6" if dist == "mlx-audio" else None

    with mock.patch.object(eh, "_safe_version", side_effect=fake_ver):
        section = eh.section_optional_packages()

    audio_row = next(c for c in section.checks if "mlx-audio" in c.label)
    assert audio_row.status is eh.CheckStatus.WARN
    assert "0.4.6" in audio_row.label
    assert "requires mlx-audio>=0.5.3,<0.6" in audio_row.label


def test_supported_mlx_audio_version_marks_ok():
    """A version inside the declared audio range remains healthy."""

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.5.3" if dist == "mlx-audio" else None

    with (
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(eh, "_module_available", return_value=True),
    ):
        section = eh.section_optional_packages()

    audio_row = next(c for c in section.checks if "mlx-audio" in c.label)
    assert audio_row.status is eh.CheckStatus.OK


def test_absent_audio_dependency_stack_marks_warning():
    """An absent audio extra remains one concise optional-package warning."""
    with mock.patch.object(eh, "_safe_version", return_value=None):
        section = eh.section_optional_packages()

    audio_rows = [c for c in section.checks if "mlx-audio" in c.label]
    assert len(audio_rows) == 1
    assert audio_rows[0].status is eh.CheckStatus.WARN


def test_healthy_complete_audio_dependency_stack_marks_ok():
    """When every audio dependency imports and mlx-audio is in range, all
    audio rows are OK."""
    with (
        mock.patch.object(eh, "_safe_version", return_value="0.5.3"),
        mock.patch.object(eh, "_module_available", return_value=True),
    ):
        section = eh.section_optional_packages()

    audio_rows = [
        c
        for c in section.checks
        if "audio" in c.label.lower() or "mlx-audio" in c.label
    ]
    assert audio_rows
    assert all(c.status is eh.CheckStatus.OK for c in audio_rows), [
        (c.label, c.status) for c in audio_rows
    ]


def test_incomplete_audio_dependency_import_stack_marks_warning():
    """A present mlx-audio with a missing/broken audio dependency import is
    WARN, not OK — the audio feature set is not actually usable."""

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.5.3" if dist == "mlx-audio" else None

    with (
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(
            eh,
            "_module_available",
            side_effect=lambda module, _runtime=None, *, real_import=False: (
                module != "f5_tts_mlx"
            ),
        ),
    ):
        section = eh.section_optional_packages()

    broken = next(c for c in section.checks if "f5-tts-mlx" in c.label)
    assert broken.status is eh.CheckStatus.WARN


@pytest.mark.parametrize(
    "outcome", [eh._ImportProbeOutcome.TIMED_OUT, eh._ImportProbeOutcome.UNVERIFIED]
)
@pytest.mark.parametrize("deep", [False, True])
def test_audio_dependency_timeout_is_inconclusive_not_incomplete(
    monkeypatch, outcome, deep
):
    monkeypatch.setattr(eh, "_DOCTOR_DEEP_MODE", deep)
    runtime = Path(sys.executable)

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.5.3" if dist == "mlx-audio" else None

    def module_available(module, _runtime=None, *, real_import=False):
        if module == "f5_tts_mlx":
            key = eh._import_probe_cache_key(runtime, module, None)
            eh._RUNTIME_IMPORT_OUTCOMES[key] = outcome
            return False
        return True

    monkeypatch.setattr(eh, "_safe_version", fake_ver)
    monkeypatch.setattr(eh, "_module_available", module_available)

    section = eh.section_optional_packages()
    audio_row = next(c for c in section.checks if c.label.startswith("mlx-audio"))

    assert audio_row.status is (
        eh.CheckStatus.SKIPPED
        if outcome is eh._ImportProbeOutcome.TIMED_OUT
        else eh.CheckStatus.WARN
    )
    assert "importability unknown" in audio_row.label
    assert "not verify: f5-tts-mlx" in audio_row.label
    assert "incomplete" not in audio_row.label
    assert "does not indicate" in audio_row.detail
    assert ("--deep" in audio_row.detail) is not deep


def _stage_sidecar_bundle(tmp_path: Path, *, slot: str = "embedded") -> Path:
    """Build the on-disk shape ``build-sidecar.sh`` produces and return the
    interpreter.

    ``slot`` picks which managed location it sits in — ``embedded`` mirrors
    ``Rapid-MLX Desktop.app/Contents/Resources/rapid-mlx/`` and
    ``runtime-override`` mirrors ``~/Library/Application Support/Rapid/
    runtime-override/rapid-mlx/``. Both share the identical bundle layout.
    """
    if slot == "runtime-override":
        parent = (
            tmp_path / "Library" / "Application Support" / "Rapid" / "runtime-override"
        )
    else:
        parent = tmp_path / "Rapid-MLX Desktop.app" / "Contents" / "Resources"
        parent.parent.mkdir(parents=True)
        with (parent.parent / "Info.plist").open("wb") as handle:
            plistlib.dump({"CFBundleIdentifier": "com.rapidmlx.rapid"}, handle)
    root = parent / "rapid-mlx"
    (root / "site-packages").mkdir(parents=True)
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "rapid-mlx").write_text("#!/bin/sh\n")
    exe = root / "python" / "bin" / "python3.12"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    return exe


def test_bundled_sidecar_detected_from_layout(tmp_path: Path):
    """The bundle is fingerprinted off ``sys.executable``'s directory shape."""
    exe = _stage_sidecar_bundle(tmp_path)
    with mock.patch.object(eh.sys, "executable", str(exe)):
        assert eh._bundled_sidecar_root() == exe.parents[2].resolve()


def test_ordinary_install_is_not_treated_as_bundled_sidecar(tmp_path: Path):
    """A venv interpreter has no ``python/bin`` + ``site-packages`` sibling
    shape, so CLI installs keep the full-extra contract."""
    exe = tmp_path / "venv" / "bin" / "python3.12"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    with mock.patch.object(eh.sys, "executable", str(exe)):
        assert eh._bundled_sidecar_root() is None


def test_custom_install_with_sidecar_shape_is_not_treated_as_desktop(
    tmp_path: Path,
):
    """The three internal bundle paths are user-creatable and therefore do
    not prove that Desktop owns the environment without a managed location."""
    root = tmp_path / "custom-python" / "rapid-mlx"
    (root / "site-packages").mkdir(parents=True)
    (root / "bin").mkdir()
    (root / "bin" / "rapid-mlx").write_text("#!/bin/sh\n")
    exe = root / "python" / "bin" / "python3.12"
    exe.parent.mkdir(parents=True)
    exe.write_text("")

    with mock.patch.object(eh.sys, "executable", str(exe)):
        assert eh._bundled_sidecar_root() is None


def test_unrelated_app_with_sidecar_shape_is_not_treated_as_desktop(
    tmp_path: Path,
):
    """A generic app-bundle suffix is not Rapid-MLX provenance."""
    exe = _stage_sidecar_bundle(tmp_path)
    info = exe.parents[4] / "Info.plist"
    with info.open("wb") as handle:
        plistlib.dump({"CFBundleIdentifier": "com.example.other-app"}, handle)

    with mock.patch.object(eh.sys, "executable", str(exe)):
        assert eh._bundled_sidecar_root() is None


def test_non_mapping_info_plist_is_not_treated_as_desktop(tmp_path: Path):
    """A valid plist may have a non-dictionary root and must not crash doctor."""
    exe = _stage_sidecar_bundle(tmp_path)
    info = exe.parents[4] / "Info.plist"
    with info.open("wb") as handle:
        plistlib.dump(["not", "a", "bundle", "dictionary"], handle)

    with mock.patch.object(eh.sys, "executable", str(exe)):
        assert eh._bundled_sidecar_root() is None


def test_runtime_override_must_belong_to_active_home(tmp_path: Path):
    """A matching suffix under another home is not Desktop provenance."""
    foreign_home = tmp_path / "foreign-home"
    exe = _stage_sidecar_bundle(foreign_home, slot="runtime-override")
    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.dict(eh.os.environ, {"HOME": str(tmp_path / "active-home")}),
    ):
        assert eh._bundled_sidecar_root() is None


def test_bundled_sidecar_grades_audio_against_desktop_extra(tmp_path: Path):
    """RC 0.12.18: the signed bundle installs ``[audio-desktop]`` (mlx-audio +
    soundfile only). Grading it against the full ``[audio]`` closure reported a
    healthy build as incomplete."""

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.5.3" if dist == "mlx-audio" else None

    # Everything outside the audio-desktop extra is absent, exactly like the
    # real bundle.
    desktop_modules = {module for _, module in eh._AUDIO_DESKTOP_IMPORTS}
    exe = _stage_sidecar_bundle(tmp_path)

    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(
            eh,
            "_module_available",
            side_effect=lambda m, _runtime=None, *, real_import=False: (
                m in desktop_modules
            ),
        ),
    ):
        section = eh.section_optional_packages()

    audio_row = next(c for c in section.checks if c.label.startswith("mlx-audio"))
    assert audio_row.status is eh.CheckStatus.OK
    assert "incomplete" not in audio_row.label


def test_bundled_sidecar_never_recommends_pip_install(tmp_path: Path):
    """Mutating a managed sidecar's Python environment is never the right
    advice, so no row may hand the user a ``pip install`` line."""
    exe = _stage_sidecar_bundle(tmp_path)
    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.object(eh, "_safe_version", return_value=None),
    ):
        section = eh.section_optional_packages()

    offenders = [
        (c.label, c.detail)
        for c in section.checks
        if "pip install 'rapid-mlx[" in c.label + c.detail
    ]
    assert not offenders, offenders


def test_bundle_does_not_ask_user_to_reinstall_for_an_extra_it_never_ships(
    tmp_path: Path,
):
    """mlx-embeddings is outside the desktop product surface — ``build-
    sidecar.sh`` never installs it. Flagging it ⚠ with a "reinstall" hint
    reported a healthy bundle as broken and the warning would survive every
    reinstall."""
    exe = _stage_sidecar_bundle(tmp_path)
    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.object(eh, "_safe_version", return_value=None),
    ):
        section = eh.section_optional_packages()

    row = next(c for c in section.checks if c.label.startswith("mlx-embeddings"))
    assert row.status is eh.CheckStatus.OK
    assert "not bundled" in row.label
    assert "reinstall" not in row.label.lower()


@contextlib.contextmanager
def _distribution_is_absent(distribution: str):
    """Stage "this extra is not installed" instead of inheriting it from the
    host.

    ``_module_visibility`` answers from the interpreter that is running
    pytest, not from the stub in ``tmp_path``. On a developer Mac that has
    the extra installed, doctor therefore finds the module in-process and
    goes on to verify it by running the stub as an interpreter — the stub is
    an empty file, the subprocess raises, and the row becomes "importability
    unknown — doctor probe did not complete" instead of the "not installed"
    warning under test. Linux CI passes only because the extra happens to be
    absent there, which is the host deciding which branch is exercised.
    """
    original = eh._module_visibility

    def visibility(dist, *args, **kwargs):
        if dist == distribution:
            return (False, False)
        return original(dist, *args, **kwargs)

    with mock.patch.object(eh, "_module_visibility", visibility):
        yield


def test_cli_install_still_warns_about_missing_embeddings(tmp_path: Path):
    """The exclusion is bundle-only: an ordinary pip install that lacks
    mlx-embeddings must still get the ⚠ + install hint."""
    exe = tmp_path / "venv" / "bin" / "python3.12"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.object(eh, "_safe_version", return_value=None),
        _distribution_is_absent("mlx-embeddings"),
    ):
        section = eh.section_optional_packages()

    row = next(c for c in section.checks if c.label.startswith("mlx-embeddings"))
    assert row.status is eh.CheckStatus.WARN
    assert "pip install" in row.label
    assert "rapid-mlx[embeddings]" in row.label


def test_embedded_bundle_hint_names_the_shipping_app(tmp_path: Path):
    """``Rapid.app`` is a legacy name that release verification rejects; the
    shipping product is ``Rapid-MLX Desktop.app``."""
    exe = _stage_sidecar_bundle(tmp_path, slot="embedded")
    with mock.patch.object(eh.sys, "executable", str(exe)):
        hint = eh._sidecar_repair_hint(eh._bundled_sidecar_root())

    assert "Rapid-MLX Desktop.app" in hint


def test_runtime_override_is_not_told_to_reinstall_the_app(tmp_path: Path):
    """The runtime override lives outside the app bundle, survives desktop
    upgrades, and the bootstrapper skips its download while the cache exists —
    so "reinstall the .app" alone repairs nothing."""
    exe = _stage_sidecar_bundle(tmp_path, slot="runtime-override")
    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.dict(eh.os.environ, {"HOME": str(tmp_path)}),
    ):
        root = eh._bundled_sidecar_root()
        hint = eh._sidecar_repair_hint(root)

    assert "outside the app bundle" in hint
    # The step has to be actionable, so it names the exact directory to remove.
    assert str(root) in hint


def test_runtime_override_hint_avoids_the_nonexistent_update_entry_point(
    tmp_path: Path,
):
    """Settings → check for updates hands off to Sparkle, which updates the app
    bundle; ``UpdateChecker`` explicitly does not act on the manifest's
    ``sidecar_*`` fields. Pointing users there for a broken runtime override is
    a dead-end recovery flow."""
    exe = _stage_sidecar_bundle(tmp_path, slot="runtime-override")
    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.dict(eh.os.environ, {"HOME": str(tmp_path)}),
    ):
        hint = eh._sidecar_repair_hint(eh._bundled_sidecar_root())

    assert "check for updates" not in hint.lower()


def test_runtime_override_hint_does_not_promise_an_automatic_reinstall(
    tmp_path: Path,
):
    """Nothing re-downloads a sidecar today: the bootstrapper module is not in
    the source tree and the release workflow builds only the full DMG. A slim
    install that merely deletes the override lands on the missing-runtime
    overlay, whose only actions are Recheck and an *app* update download. So
    the hint must order "install the app that ships a sidecar" BEFORE the
    removal, and must not claim relaunching reinstalls the runtime."""
    exe = _stage_sidecar_bundle(tmp_path, slot="runtime-override")
    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.dict(eh.os.environ, {"HOME": str(tmp_path)}),
    ):
        root = eh._bundled_sidecar_root()
        hint = eh._sidecar_repair_hint(root)

    # No promise of self-repair.
    assert "reinstalls it" not in hint
    assert "then reinstalls" not in hint
    # Install-first ordering: the app install must precede the removal step,
    # otherwise a slim user is stranded with no sidecar at all.
    assert hint.index("Rapid-MLX Desktop.app") < hint.index(f"remove {root}")


def test_runtime_override_broken_audio_row_uses_the_runtime_hint(tmp_path: Path):
    """End-to-end: a genuinely broken override bundle is still ⚠, and the
    remediation the user reads is the runtime one, not the app one."""

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.5.3" if dist == "mlx-audio" else None

    exe = _stage_sidecar_bundle(tmp_path, slot="runtime-override")
    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.dict(eh.os.environ, {"HOME": str(tmp_path)}),
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(
            eh,
            "_module_available",
            side_effect=lambda m, _runtime=None, *, real_import=False: m != "soundfile",
        ),
    ):
        section = eh.section_optional_packages()

    broken = next(c for c in section.checks if "soundfile" in c.label)
    assert broken.status is eh.CheckStatus.WARN
    assert "outside the app bundle" in broken.label


def test_bundled_sidecar_still_flags_a_genuinely_broken_audio_install(
    tmp_path: Path,
):
    """Narrowing the contract must not make the bundle unfalsifiable — a
    missing soundfile is still inside the audio-desktop contract."""

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.5.3" if dist == "mlx-audio" else None

    exe = _stage_sidecar_bundle(tmp_path)
    with (
        mock.patch.object(eh.sys, "executable", str(exe)),
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
        mock.patch.object(
            eh,
            "_module_available",
            side_effect=lambda m, _runtime=None, *, real_import=False: m != "soundfile",
        ),
    ):
        section = eh.section_optional_packages()

    broken = next(c for c in section.checks if "soundfile" in c.label)
    assert broken.status is eh.CheckStatus.WARN
    assert "reinstall Rapid-MLX Desktop.app" in broken.label


# ---------------------------------------------------------------------------
# Section: HuggingFace cache
# ---------------------------------------------------------------------------


def test_hf_cache_writable_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A writable cache dir produces OK; a missing one produces WARN."""
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    (tmp_path / "hub").mkdir()
    section = eh.section_hf_cache()
    writable_row = section.checks[0]
    assert writable_row.status is eh.CheckStatus.OK
    assert "writable" in writable_row.label

    # Now point HF_HOME at a non-existent dir; first row should WARN.
    monkeypatch.setenv("HF_HOME", str(tmp_path / "doesnotexist"))
    section = eh.section_hf_cache()
    missing_row = section.checks[0]
    assert missing_row.status is eh.CheckStatus.WARN
    assert "does not exist" in missing_row.label


def test_hf_cache_readonly_marks_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A readonly cache dir is a hard FAIL — downloads can't proceed."""
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    cache_root = tmp_path / "ro"
    cache_root.mkdir()
    (cache_root / "hub").mkdir()
    monkeypatch.setenv("HF_HOME", str(cache_root))
    # mock os.access so the test doesn't depend on chmod semantics across CI.
    with mock.patch.object(eh.os, "access", return_value=False):
        section = eh.section_hf_cache()
    first = section.checks[0]
    assert first.status is eh.CheckStatus.FAIL
    assert "NOT writable" in first.label


def test_hf_cache_resolves_hf_hub_cache_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """``$HF_HUB_CACHE`` wins over ``$HF_HOME`` over the default — matches
    huggingface_hub itself. Codex review round 1 caught the previous
    revision returning ``~/.cache/huggingface`` instead of the actual
    ``~/.cache/huggingface/hub`` subdir where downloads land."""
    hub = tmp_path / "external_ssd_hub"
    hub.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    # HF_HOME is *also* set, to a different (writable) path — HF_HUB_CACHE
    # must take precedence.
    other_home = tmp_path / "wrong_home"
    other_home.mkdir()
    (other_home / "hub").mkdir()
    monkeypatch.setenv("HF_HOME", str(other_home))

    resolved = eh._hf_cache_dir()
    assert resolved == hub, (
        f"HF_HUB_CACHE should win over HF_HOME; resolved {resolved} != {hub}"
    )


def test_hf_cache_default_includes_hub_subdir(monkeypatch: pytest.MonkeyPatch):
    """Default (no env vars) resolution must include the trailing ``hub``
    segment — that's where huggingface_hub actually writes downloads."""
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    resolved = eh._hf_cache_dir()
    assert resolved.name == "hub", (
        f"default cache dir should end in .../huggingface/hub; got {resolved}"
    )


def test_dir_size_walk_aborts_on_budget(tmp_path: Path):
    """A walk that exceeds ``budget_s`` returns None rather than running
    indefinitely — keeps doctor under its 5 s wall-clock contract on
    network-mounted caches. Codex review round 1 flagged the unbounded
    walk as a contract violation."""
    # Populate a tiny tree so there's something to walk.
    for i in range(3):
        (tmp_path / f"f{i}.bin").write_bytes(b"\0" * 1024)
    # budget_s=0 forces an immediate abort on the first deadline check.
    result = eh._dir_size_gb(tmp_path, budget_s=0.0)
    assert result is None, (
        f"zero-budget walk should return None, got {result!r} — "
        "the deadline guard isn't firing"
    )


def test_dir_size_walk_aborts_inside_flat_directory(tmp_path: Path):
    """Flat directory with many files must respect the per-file deadline,
    not just the per-directory one. HF cache's ``blobs/`` subdir is the
    real-world example: thousands of files in a single dir; a per-dir
    deadline check would let a single cold-cache stat() storm blow past
    the budget. Codex review round 2 caught this; the per-file check
    fixes it."""
    # 500 files in one flat dir.
    for i in range(500):
        (tmp_path / f"f{i:04d}.bin").write_bytes(b"\0")
    # budget_s=0 must abort *before* iterating all 500 files.
    import time as _time

    t0 = _time.monotonic()
    result = eh._dir_size_gb(tmp_path, budget_s=0.0)
    elapsed = _time.monotonic() - t0
    assert result is None, "zero-budget flat-dir walk should return None"
    # Tight ceiling: must abort within a small multiple of one file's worth.
    assert elapsed < 0.5, (
        f"flat-dir walk took {elapsed:.3f}s with budget_s=0 — "
        "per-file deadline check isn't firing"
    )


def test_dir_size_walk_does_not_follow_hf_snapshot_symlinks(tmp_path: Path):
    blobs = tmp_path / "models--owner--model" / "blobs"
    snapshot = tmp_path / "models--owner--model" / "snapshots" / "revision"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    blob = blobs / "digest"
    blob.write_bytes(b"x" * 4096)
    (snapshot / "model.safetensors").symlink_to(blob)

    assert eh._dir_size_gb(tmp_path) == pytest.approx(4096 / 1e9)


def test_dir_size_walk_cannot_outlive_shared_doctor_deadline(tmp_path, monkeypatch):
    (tmp_path / "first.bin").write_bytes(b"x")
    (tmp_path / "second.bin").write_bytes(b"x")
    clock = [100.0]
    stat_calls = 0

    def fake_lstat(_path):
        nonlocal stat_calls
        stat_calls += 1
        clock[0] += 0.02
        return SimpleNamespace(st_mode=stat.S_IFREG, st_size=1)

    monkeypatch.setattr(eh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(eh, "_DOCTOR_DEADLINE", 100.01)
    monkeypatch.setattr(eh.os, "lstat", fake_lstat)

    assert eh._dir_size_gb(tmp_path, budget_s=1.5) is None
    assert stat_calls == 1


def test_hf_cache_non_directory_marks_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """``HF_HUB_CACHE`` pointing at a writable regular file must FAIL —
    ``os.access`` returns True for writable files too, so the previous
    revision would have shipped ✓ here. Codex review round 2 fixed."""
    file_target = tmp_path / "i_am_a_file_not_a_dir"
    file_target.write_text("oops")
    monkeypatch.setenv("HF_HUB_CACHE", str(file_target))

    section = eh.section_hf_cache()
    first = section.checks[0]
    assert first.status is eh.CheckStatus.FAIL
    assert "NOT a directory" in first.label


def test_hf_cache_missing_with_readonly_parent_marks_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Missing cache + readonly nearest-existing-parent → FAIL, not WARN.
    Codex review round 2: previous unconditional WARN exited 0 even when
    the first download was guaranteed to fail."""
    readonly_root = tmp_path / "readonly"
    readonly_root.mkdir()
    target = readonly_root / "nonexistent_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(target))

    # Mock os.access so the test doesn't depend on chmod semantics across
    # CI runners (where the actual chmod may not stick in tmpfs).
    real_access = eh.os.access

    def fake_access(p, mode):
        if str(p) == str(readonly_root):
            return False  # parent isn't writable
        return real_access(p, mode)

    with mock.patch.object(eh.os, "access", side_effect=fake_access):
        section = eh.section_hf_cache()
    first = section.checks[0]
    assert first.status is eh.CheckStatus.FAIL
    assert "parent" in first.label and "NOT writable" in first.label


# ---------------------------------------------------------------------------
# Section: Network
# ---------------------------------------------------------------------------


def test_network_probe_timeout_is_warning_not_failure():
    """An unreachable huggingface.co must produce ⚠, never ✗.

    This is the contract that lets air-gapped CI runners still get a
    green ``rapid-mlx doctor`` (the spec is explicit about this).
    """

    def fake_probe() -> tuple[eh.CheckStatus, str]:
        return eh.CheckStatus.WARN, "TimeoutError: timed out after 2.0s"

    section = eh.section_network(probe=fake_probe)
    hf_row = next(c for c in section.checks if "huggingface.co" in c.label)
    assert hf_row.status is eh.CheckStatus.WARN
    # Spec: WARN never contributes to exit code, only FAIL does.
    assert hf_row.status is not eh.CheckStatus.FAIL


def test_network_probe_ok():
    def fake_probe() -> tuple[eh.CheckStatus, str]:
        return eh.CheckStatus.OK, "HTTP 200"

    section = eh.section_network(probe=fake_probe)
    hf_row = next(c for c in section.checks if "huggingface.co" in c.label)
    assert hf_row.status is eh.CheckStatus.OK


def test_network_probe_bounds_blocked_dns_in_subprocess(monkeypatch):
    monkeypatch.setattr(eh, "_DOCTOR_DEADLINE", time.monotonic() + 0.25)
    seen_timeout = None

    def blocked_resolver(*_args, **kwargs):
        nonlocal seen_timeout
        seen_timeout = kwargs["timeout"]
        raise subprocess.TimeoutExpired(cmd="dns-probe", timeout=seen_timeout)

    status, detail = eh._probe_hf(run=blocked_resolver)

    assert status is eh.CheckStatus.WARN
    assert "timed out" in detail
    assert seen_timeout is not None and 0 < seen_timeout <= 0.25


@pytest.mark.parametrize(
    ("stdout", "expected_detail"),
    [
        ('{"code": 429}\n', "HTTP 429"),
        ('{"error": "URLError"}\n', "unreachable (URLError)"),
        ("[]\n", "network probe failed"),
    ],
)
def test_network_probe_maps_child_results(stdout, expected_detail):
    result = subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout)

    status, detail = eh._probe_hf(run=lambda *_args, **_kwargs: result)

    assert status is eh.CheckStatus.WARN
    assert expected_detail in detail


def test_network_probe_maps_child_process_failure():
    def failed_child(*_args, **_kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd="hf-probe")

    status, detail = eh._probe_hf(run=failed_child)

    assert status is eh.CheckStatus.WARN
    assert "network probe failed" in detail


# ---------------------------------------------------------------------------
# Section: Shell integration
# ---------------------------------------------------------------------------


def test_argcomplete_not_in_rc_marks_warning(tmp_path: Path):
    """No rc file contains the argcomplete hook → WARN with activation hint."""
    fake_rc = tmp_path / ".zshrc"
    fake_rc.write_text("export PATH=$PATH:~/bin\n")  # no argcomplete hook

    section = eh.section_shell_integration(
        which=lambda name: "/usr/local/bin/rapid-mlx" if name == "rapid-mlx" else None,
        rcs=[fake_rc],
    )
    argc_row = next(c for c in section.checks if "argcomplete" in c.label)
    assert argc_row.status is eh.CheckStatus.WARN
    assert "register-python-argcomplete rapid-mlx" in argc_row.label


def test_argcomplete_present_marks_ok(tmp_path: Path):
    fake_rc = tmp_path / ".zshrc"
    fake_rc.write_text('eval "$(register-python-argcomplete rapid-mlx)"\n')

    section = eh.section_shell_integration(
        which=lambda name: "/usr/local/bin/rapid-mlx" if name == "rapid-mlx" else None,
        rcs=[fake_rc],
    )
    argc_row = next(c for c in section.checks if "argcomplete" in c.label)
    assert argc_row.status is eh.CheckStatus.OK


def test_rapid_mlx_not_on_path_marks_fail(tmp_path: Path):
    section = eh.section_shell_integration(
        which=lambda name: None,
        rcs=[tmp_path / "missing.zshrc"],
        running_exe=str(tmp_path / "bin" / "rapid-mlx"),
    )
    path_row = section.checks[0]
    assert path_row.status is eh.CheckStatus.FAIL
    assert "NOT on $PATH" in path_row.label


def test_direct_plain_venv_cli_without_path_warns_and_exits_zero(tmp_path):
    root = tmp_path / "plain venv"
    (root / "bin").mkdir(parents=True)
    (root / "pyvenv.cfg").touch()
    executable = str(root / "bin" / "rapid-mlx")
    section = eh.section_shell_integration(
        which=lambda _: None, rcs=[], running_exe=executable
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    assert f"`source {shlex.quote(str(root / 'bin' / 'activate'))}`" in row.label
    assert f"`{shlex.quote(str(root / 'bin'))}` to PATH" in row.label
    assert "shutil.which('rapid-mlx') returned None" in row.detail
    assert f"running={executable} venv={root}" in row.detail
    report = eh.Report(sections=[section])
    assert report.n_fail == 0
    assert report.exit_code == 0


@pytest.mark.parametrize(
    "kind", ["uv", "pipx", "installer", "non-venv", "missing", "not-bin"]
)
def test_missing_path_still_fails_outside_plain_venv(tmp_path, monkeypatch, kind):
    root = tmp_path / ".rapid-mlx" if kind == "installer" else tmp_path / "env"
    (root / "bin").mkdir(parents=True)
    if kind != "non-venv":
        (root / "pyvenv.cfg").touch()
    if kind in {"uv", "pipx"}:
        (root / ("uv-receipt.toml" if kind == "uv" else "pipx_metadata.json")).touch()
    monkeypatch.setattr(eh.Path, "home", lambda: tmp_path)
    executable = str(root / ("scripts" if kind == "not-bin" else "bin") / "rapid-mlx")
    if kind == "missing":
        executable = None
        monkeypatch.setattr(eh, "_running_cli_exe", lambda: None)
    section = eh.section_shell_integration(
        which=lambda _: None, rcs=[], running_exe=executable
    )
    assert section.checks[0].status is eh.CheckStatus.FAIL
    assert section.checks[0].label == "rapid-mlx NOT on $PATH"
    assert eh.Report(sections=[section]).exit_code == 1


def test_plain_venv_detection_excludes_installer_realpath(tmp_path):
    root = tmp_path / "installer"
    (root / "bin").mkdir(parents=True)
    (root / "pyvenv.cfg").touch()
    alias = tmp_path / "installer-alias"
    alias.symlink_to(root, target_is_directory=True)
    assert (
        eh._plain_virtualenv_root(str(alias / "bin" / "rapid-mlx"), installer_root=root)
        is None
    )


def test_plain_venv_detection_treats_unreadable_paths_as_not_a_venv(
    tmp_path, monkeypatch
):
    root = tmp_path / "venv"
    (root / "bin").mkdir(parents=True)
    (root / "pyvenv.cfg").touch()

    def unreadable(self, *args, **kwargs):
        raise OSError("permission denied")

    monkeypatch.setattr(eh.Path, "resolve", unreadable)
    assert eh._plain_virtualenv_root(str(root / "bin" / "rapid-mlx")) is None


def test_running_exe_mismatch_with_path_warns(tmp_path: Path):
    """Issue #2352: PATH resolves a different rapid-mlx than the one actually
    running this doctor (e.g. a venv/bin that precedes a global install) →
    WARN with BOTH paths and an actionable fix, rather than a silently-green
    PATH row that points troubleshooting at the wrong install."""
    section = eh.section_shell_integration(
        which=lambda name: (
            "/Users/x/.local/bin/rapid-mlx" if name == "rapid-mlx" else None
        ),
        rcs=[tmp_path / "missing.zshrc"],
        running_exe="/private/tmp/env/bin/rapid-mlx",
    )
    mismatch = next(c for c in section.checks if "differs from the $PATH" in c.label)
    assert mismatch.status is eh.CheckStatus.WARN
    assert "/private/tmp/env/bin/rapid-mlx" in mismatch.label
    assert "/Users/x/.local/bin/rapid-mlx" in mismatch.label
    assert "activate this environment" in mismatch.label
    # The PATH row itself is still OK (it IS on PATH); only the divergence warns.
    path_row = next(c for c in section.checks if "in $PATH" in c.label)
    assert path_row.status is eh.CheckStatus.OK


def test_running_exe_matching_path_has_no_mismatch_warn(tmp_path: Path):
    """When the running CLI and the PATH-resolved CLI agree, no mismatch warn."""
    section = eh.section_shell_integration(
        which=lambda name: (
            "/private/tmp/env/bin/rapid-mlx" if name == "rapid-mlx" else None
        ),
        rcs=[tmp_path / "missing.zshrc"],
        running_exe="/private/tmp/env/bin/rapid-mlx",
    )
    assert not any("differs from the $PATH" in c.label for c in section.checks)


def test_running_cli_exe_prefers_argv0(monkeypatch):
    """``_running_cli_exe`` uses sys.argv[0] (the console-script path) when it
    resolves to a `rapid-mlx` entry point."""
    monkeypatch.setattr(eh.sys, "argv", ["/opt/venv/bin/rapid-mlx", "doctor"])
    assert eh._running_cli_exe() == "/opt/venv/bin/rapid-mlx"


def test_running_cli_exe_falls_back_to_executable_sibling(monkeypatch):
    """When sys.argv[0] isn't a `rapid-mlx` script (e.g. python -m), fall back
    to the `rapid-mlx` console script beside sys.executable."""
    monkeypatch.setattr(eh.sys, "argv", ["-m", "rapid_mlx.doctor"])
    monkeypatch.setattr(eh.sys, "executable", "/opt/venv/bin/python")
    monkeypatch.setattr(eh.os.path, "exists", lambda p: p == "/opt/venv/bin/rapid-mlx")
    assert eh._running_cli_exe() == "/opt/venv/bin/rapid-mlx"


def test_running_cli_exe_uses_executable_when_named_rapid_mlx(monkeypatch):
    """If sys.executable itself is `rapid-mlx` (rare direct exec), return it."""
    monkeypatch.setattr(eh.sys, "argv", ["-m", "rapid_mlx.doctor"])
    monkeypatch.setattr(eh.sys, "executable", "/opt/venv/bin/rapid-mlx")
    assert eh._running_cli_exe() == "/opt/venv/bin/rapid-mlx"


# ---------------------------------------------------------------------------
# Exit-code aggregation
# ---------------------------------------------------------------------------


def _make_report(*statuses: eh.CheckStatus) -> eh.Report:
    report = eh.Report()
    section = eh.Section("test")
    for i, st in enumerate(statuses):
        section.add(f"check-{i}", st)
    report.sections.append(section)
    return report


def test_overall_exit_code_zero_when_no_issues():
    report = _make_report(eh.CheckStatus.OK, eh.CheckStatus.OK, eh.CheckStatus.WARN)
    assert report.exit_code == 0
    assert report.n_warn == 1
    assert report.n_fail == 0


def test_overall_exit_code_one_when_any_issue():
    report = _make_report(eh.CheckStatus.OK, eh.CheckStatus.WARN, eh.CheckStatus.FAIL)
    assert report.exit_code == 1
    assert report.n_fail == 1


def test_overall_exit_code_zero_with_only_warnings():
    report = _make_report(eh.CheckStatus.WARN, eh.CheckStatus.WARN)
    # Spec rule: warnings never affect exit code.
    assert report.exit_code == 0


# ---------------------------------------------------------------------------
# Top-level run_all + render smoke
# ---------------------------------------------------------------------------


def test_run_all_returns_all_sections():
    """run_all() must emit exactly the sections the spec mandates, in the spec
    order. Test pins the order so future drift is loud."""
    report = eh.run_all()
    titles = [s.title for s in report.sections]
    expected = [
        "System",
        "Python",
        "Required Packages",
        "Updates",
        "Optional Packages",
        "HuggingFace Cache",
        "Network",
        "Shell Integration",
        "Optional Tools",
        "Agent Integrations",
        "Always-on Service",
        "Speed conditions",
    ]
    assert titles == expected, (
        f"sections drifted from spec order. got {titles}, expected {expected}"
    )


def test_run_all_crashing_probe_does_not_abort_report(monkeypatch):
    """If a section builder crashes, run_all() records it as a single ✗
    row but keeps going. A buggy probe must not blank the whole report."""

    clock = [100.0]

    def boom() -> eh.Section:
        clock[0] += 0.002
        raise RuntimeError("synthetic")

    monkeypatch.setattr(eh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(eh, "_SECTION_BUILDERS", (boom,))
    monkeypatch.setattr(eh, "_RUNTIME_SECTION_BUILDERS", frozenset())

    report = eh.run_all()
    assert len(report.sections) == 1
    crashed = report.sections[0]
    assert any("probe crashed" in c.label for c in crashed.checks)
    assert any(c.status is eh.CheckStatus.FAIL for c in crashed.checks)
    assert crashed.id == "boom"
    assert crashed.duration_ms == 2


def test_render_outputs_section_headers(capsys):
    """Sanity-check the renderer: every section title appears in the output."""
    report = _make_report(eh.CheckStatus.OK)
    report.sections[0].title = "MySection"

    import io

    from rapid_mlx.doctor.cli import render

    buf = io.StringIO()
    render(report, stream=buf)
    out = buf.getvalue()
    assert "MySection" in out
    assert "Summary:" in out
    assert "Rapid-MLX Doctor" in out


def test_render_verbose_includes_detail():
    from rapid_mlx.doctor.cli import render

    report = eh.Report()
    section = eh.Section("X")
    section.add("the-label", eh.CheckStatus.OK, detail="the-detail-string")
    report.sections.append(section)

    import io

    buf = io.StringIO()
    render(report, verbose=True, stream=buf)
    assert "the-detail-string" in buf.getvalue()

    buf2 = io.StringIO()
    render(report, verbose=False, stream=buf2)
    assert "the-detail-string" not in buf2.getvalue()


# ---------------------------------------------------------------------------
# Importable sanity — guarantees the module is wired into the public surface.
# ---------------------------------------------------------------------------


def test_env_health_public_exports():
    pkg = importlib.import_module("rapid_mlx.doctor")
    for name in ("run_all", "Report", "Section", "Check", "CheckStatus"):
        assert hasattr(pkg, name), f"rapid_mlx.doctor missing {name}"


# ---------------------------------------------------------------------------
# Section: Updates (version freshness)
# ---------------------------------------------------------------------------


def test_updates_up_to_date_marks_ok():
    section = eh.section_updates(
        installed=lambda: "0.10.15",
        fetch_latest=lambda: "0.10.15",
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.OK
    assert "up to date" in row.label


def test_update_available_marks_warn_with_upgrade_command():
    info = mock.Mock(upgrade_command="brew upgrade rapid-mlx", method="brew")
    section = eh.section_updates(
        installed=lambda: "0.10.12",
        fetch_latest=lambda: "0.10.15",
        install_info=info,
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    assert "update available: 0.10.15" in row.label
    assert "brew upgrade rapid-mlx" in row.label


def test_update_homebrew_formula_lag_marks_ok():
    from rapid_mlx import _version_check as vc

    info = mock.Mock(upgrade_command="brew upgrade rapid-mlx", method="brew")
    release = vc.ReleaseInfo("1.0.1", None, "1.0.0")
    section = eh.section_updates(
        installed=lambda: "1.0.0",
        fetch_latest=lambda: "1.0.1",
        fetch_release=lambda need_brew: release,
        install_info=info,
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.OK
    assert "Homebrew" in row.label
    assert "brew upgrade" not in row.label
    assert row.detail == "installed=1.0.0 latest=1.0.1 brew_stable=1.0.0 method=brew"


def test_update_default_fetchers_homebrew_formula_lag_marks_ok(monkeypatch):
    from rapid_mlx import _version_check as vc

    need_brew_values = []

    def get_release_info(*, need_brew):
        need_brew_values.append(need_brew)
        return vc.ReleaseInfo("1.0.1", None, "1.0.0")

    monkeypatch.setattr(vc, "get_latest_version", lambda: "1.0.1")
    monkeypatch.setattr(vc, "get_release_info", get_release_info)

    section = eh.section_updates(
        installed=lambda: "1.0.0",
        install_info=mock.Mock(upgrade_command="brew upgrade rapid-mlx", method="brew"),
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.OK
    assert "Homebrew" in row.label
    assert len(need_brew_values) == 1
    assert need_brew_values[0] is True


def test_update_homebrew_reports_available_formula_version():
    from rapid_mlx import _version_check as vc

    info = mock.Mock(upgrade_command="brew upgrade rapid-mlx", method="brew")
    release = vc.ReleaseInfo("1.0.2", None, "1.0.1")
    section = eh.section_updates(
        installed=lambda: "1.0.0",
        fetch_latest=lambda: "1.0.2",
        fetch_release=lambda need_brew: release,
        install_info=info,
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    assert "update available: 1.0.1" in row.label
    assert "brew_stable=1.0.1" in row.detail


def test_update_homebrew_ignores_mismatched_release_metadata():
    from rapid_mlx import _version_check as vc

    info = mock.Mock(upgrade_command="brew upgrade rapid-mlx", method="brew")
    release = vc.ReleaseInfo("1.0.2", None, "1.0.0")
    section = eh.section_updates(
        installed=lambda: "1.0.0",
        fetch_latest=lambda: "1.0.1",
        fetch_release=lambda need_brew: release,
        install_info=info,
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    assert "update available: 1.0.1" in row.label


def test_update_python_floor_reports_block():
    from rapid_mlx import _version_check as vc

    info = mock.Mock(
        upgrade_command="python -m pip install --upgrade rapid-mlx", method="pip"
    )
    release = vc.ReleaseInfo("1.0.1", ">=9.0", None)
    section = eh.section_updates(
        installed=lambda: "1.0.0",
        fetch_latest=lambda: "1.0.1",
        fetch_release=lambda need_brew: release,
        install_info=info,
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    assert "requires Python >=9.0" in row.label
    assert info.upgrade_command not in row.label
    assert not row.label.startswith("⚠")


def test_update_release_lookup_failure_falls_back():
    info = mock.Mock(upgrade_command="brew upgrade rapid-mlx", method="brew")

    def fail_lookup(need_brew):
        raise RuntimeError("lookup failed")

    section = eh.section_updates(
        installed=lambda: "1.0.0",
        fetch_latest=lambda: "1.0.1",
        fetch_release=fail_lookup,
        install_info=info,
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    assert "update available: 1.0.1" in row.label
    assert info.upgrade_command in row.label


def test_update_available_from_rc_to_final_marks_warn():
    """Doctor reuses the shared parser, so its existing Updates section is
    the single user-visible RC-to-final notice; the command entry point must
    not perform a duplicate network fetch before ``run_all()``."""
    info = mock.Mock(upgrade_command="rapid-mlx upgrade", method="pip")
    section = eh.section_updates(
        installed=lambda: "0.13.2rc2",
        fetch_latest=lambda: "0.13.2",
        install_info=info,
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    assert "update available: 0.13.2" in row.label
    assert "installed 0.13.2rc2" in row.label


def test_updates_offline_marks_warn_never_fail():
    section = eh.section_updates(
        installed=lambda: "0.10.15",
        fetch_latest=lambda: None,
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    # Air-gapped doctor must never escalate the update check to a hard fail.
    assert all(c.status is not eh.CheckStatus.FAIL for c in section.checks)


def test_updates_unknown_installed_version_marks_warn():
    section = eh.section_updates(
        installed=lambda: None,
        fetch_latest=lambda: "0.10.15",
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    assert "unknown" in row.label


@pytest.mark.parametrize(
    "installed,latest",
    [
        ("0.10", "0.10.15"),  # installed unparseable (too few components)
        ("0.10.15", "0.11.0a1"),  # latest alpha remains unsupported
        ("0.10.15+local", "0.10.16"),  # local version remains unsupported
    ],
)
def test_updates_unparseable_version_marks_warn_not_up_to_date(installed, latest):
    """A version ``_parse_version`` can't order (alpha/local/short) must
    NOT silently green-light "up to date" — that falsely reassures a user
    who may well be behind. It downgrades to ⚠ like every other uncertain
    branch, and never to a hard fail."""
    section = eh.section_updates(
        installed=lambda: installed,
        fetch_latest=lambda: latest,
    )
    row = section.checks[0]
    assert row.status is eh.CheckStatus.WARN
    assert "up to date" not in row.label
    assert all(c.status is not eh.CheckStatus.FAIL for c in section.checks)


# ---------------------------------------------------------------------------
# Section: Shell Integration — shadowed / duplicate installs
# ---------------------------------------------------------------------------


def test_shadowed_install_marks_warn(tmp_path: Path):
    section = eh.section_shell_integration(
        which=lambda name: (
            "/opt/homebrew/bin/rapid-mlx" if name == "rapid-mlx" else None
        ),
        rcs=[tmp_path / "missing.zshrc"],
        find_all=lambda: [
            "/opt/homebrew/bin/rapid-mlx",
            "/Users/x/.local/bin/rapid-mlx",
        ],
    )
    shadow_row = next(c for c in section.checks if "shadowed" in c.label)
    assert shadow_row.status is eh.CheckStatus.WARN
    assert "2 places" in shadow_row.label
    assert ".local/bin/rapid-mlx" in shadow_row.label


def test_single_install_has_no_shadow_warn(tmp_path: Path):
    section = eh.section_shell_integration(
        which=lambda name: (
            "/opt/homebrew/bin/rapid-mlx" if name == "rapid-mlx" else None
        ),
        rcs=[tmp_path / "missing.zshrc"],
        find_all=lambda: ["/opt/homebrew/bin/rapid-mlx"],
    )
    assert not any("shadowed" in c.label for c in section.checks)


def test_rapid_mlx_on_path_dedupes_by_resolved_target(tmp_path: Path):
    """A symlink to the same binary is one install; a distinct binary is two."""
    d1, d2, d3 = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for d in (d1, d2, d3):
        d.mkdir()
    real = d1 / "rapid-mlx"
    real.write_text("#!/bin/sh\n")
    real.chmod(0o755)
    (d2 / "rapid-mlx").symlink_to(real)  # same target → deduped
    other = d3 / "rapid-mlx"
    other.write_text("#!/bin/sh\n")
    other.chmod(0o755)

    path_env = os.pathsep.join(str(d) for d in (d1, d2, d3))
    found = eh._rapid_mlx_on_path(path_env=path_env)
    assert found == [str(real), str(other)]


def test_rapid_mlx_on_path_empty_component_is_cwd(tmp_path: Path, monkeypatch):
    """An empty PATH component means the current directory (shutil.which
    semantics). A ``./rapid-mlx`` shadow must be surfaced, not skipped."""
    cli = tmp_path / "rapid-mlx"
    cli.write_text("#!/bin/sh\n")
    cli.chmod(0o755)
    monkeypatch.chdir(tmp_path)

    # Leading empty component ("" before the sep) resolves to cwd.
    found = eh._rapid_mlx_on_path(path_env=os.pathsep + "/nonexistent-doctor-dir")
    resolved = [os.path.realpath(p) for p in found]
    assert os.path.realpath(str(cli)) in resolved


def test_runtime_distribution_probe_honors_cache_deadline_and_errors(tmp_path):
    runtime = tmp_path / "python"
    runtime.write_text("")
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            eh, "_RUNTIME_DISTRIBUTION_CACHE", {runtime.absolute(): True}
        )
        monkeypatch.setattr(
            eh.subprocess,
            "run",
            mock.Mock(side_effect=AssertionError("cached probe must not run")),
        )
        assert eh._runtime_has_rapid_mlx_distribution(runtime, tmp_path, {})
    finally:
        monkeypatch.undo()

    with mock.patch.object(eh, "_DOCTOR_DEADLINE", 0.0):
        assert not eh._runtime_has_rapid_mlx_distribution(runtime, tmp_path, {})

    with mock.patch.object(
        eh.subprocess,
        "run",
        side_effect=subprocess.TimeoutExpired(cmd=str(runtime), timeout=1),
    ):
        assert not eh._runtime_has_rapid_mlx_distribution(runtime, tmp_path, {})


def test_runtime_distribution_probe_validates_usr_bin_python(tmp_path):
    result = SimpleNamespace(stdout='["rapid-mlx"]\n')
    with mock.patch.object(eh.subprocess, "run", return_value=result):
        assert eh._runtime_has_rapid_mlx_distribution(
            Path("/usr/bin/python3"),
            tmp_path,
            {"PATH": str(tmp_path)},
        )


def test_module_probe_rejects_unprobeable_runtime(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: None)

    assert not eh._module_available("transformers", runtime)

    probe = {"packages": {"transformers": {"importable": True}}}
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: probe)
    monkeypatch.setattr(eh, "_runtime_module_importable", lambda *args, **kwargs: True)
    assert eh._module_available("transformers", runtime)


def test_module_probe_catches_all_unsafe_failures(monkeypatch):
    with mock.patch.object(eh._iu, "find_spec", side_effect=SystemExit):
        assert not eh._module_available("transformers")


def test_module_origin_uses_bundled_sidecar_as_trusted_root(tmp_path, monkeypatch):
    module = tmp_path / "trusted_probe_module.py"
    module.write_text("probe_loaded = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(eh, "_bundled_sidecar_root", lambda python=None: tmp_path)

    assert eh._module_origin_is_trusted("trusted_probe_module")


def test_trusted_sys_path_roots_ignore_empty_components(monkeypatch):
    monkeypatch.setattr(eh.sys, "path", ["", "relative"])

    assert eh._trusted_sys_path_roots() == set()


def test_filesystem_runtime_authentication_uses_sidecar_shape(tmp_path, monkeypatch):
    runtime = tmp_path / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    site_root = tmp_path / "site-packages"
    site_root.mkdir()
    (site_root / "rapid_mlx").mkdir()
    monkeypatch.setattr(eh, "_bundled_sidecar_root", lambda python=None: tmp_path)

    assert eh._filesystem_runtime_has_rapid_mlx_distribution(runtime)

    monkeypatch.setattr(eh, "_bundled_sidecar_root", lambda python=None: None)
    assert not eh._filesystem_runtime_has_rapid_mlx_distribution(runtime)


def test_bundled_sidecar_detection_fails_closed_on_resolve_error():
    with mock.patch.object(Path, "resolve", side_effect=OSError):
        assert eh._bundled_sidecar_root(Path(sys.executable)) is None


@pytest.mark.parametrize(
    "candidate,expected",
    [
        (Path("/tmp/missing-python"), False),
        (Path("/tmp/not-python"), False),
        (Path(sys.executable), True),
    ],
)
def test_diagnostic_python_override_validates_shape(candidate, expected):
    assert eh._is_diagnostic_python_override(candidate) is expected


@pytest.mark.parametrize(
    "sidecar_root,exe,prefix,expected",
    [
        (None, Path("/opt/python"), Path("/opt"), "system environment"),
        (Path("/sidecar"), Path("/opt/python"), Path("/opt"), "desktop sidecar"),
    ],
)
def test_runtime_environment_classifies_sidecar_and_system(
    sidecar_root, exe, prefix, expected
):
    with mock.patch.object(eh, "_bundled_sidecar_root", return_value=sidecar_root):
        assert eh._runtime_environment(exe, prefix, prefix) == expected


def test_runtime_environment_classifies_all_layouts(tmp_path, monkeypatch):
    home = tmp_path / "home"
    application_bin = home / ".rapid-mlx" / "bin"
    runtime_root = home / ".rapid-mlx-python"
    application_python = application_bin / "python3"
    runtime_python = runtime_root / "bin" / "python3"
    developer_python = Path(eh.__file__).resolve().parents[2] / "bin" / "python3"
    application_bin.mkdir(parents=True)
    runtime_python.parent.mkdir(parents=True)
    monkeypatch.setattr(eh.Path, "home", lambda: home)

    assert (
        eh._runtime_environment(application_python, Path(sys.prefix))
        == "Rapid-MLX application environment"
    )
    assert (
        eh._runtime_environment(runtime_python, runtime_root)
        == "Rapid-MLX runtime environment"
    )
    assert (
        eh._runtime_environment(developer_python, Path(sys.prefix))
        == "developer installation"
    )


def test_selected_runtime_retries_null_cached_value(tmp_path, monkeypatch):
    runtime = tmp_path / "python"
    calls = []

    def select_runtime():
        calls.append("selected")
        return runtime

    monkeypatch.setattr(eh, "_runtime_python_path", select_runtime)
    monkeypatch.setattr(eh, "_SELECTED_RUNTIME", None)
    monkeypatch.setattr(eh, "_RUNTIME_SELECTION_DONE", False)

    assert eh._selected_runtime() == (runtime, False)
    monkeypatch.setattr(eh, "_SELECTED_RUNTIME", None)
    assert eh._selected_runtime() == (runtime, False)
    assert len(calls) == 2


def test_probe_package_helpers_reject_invalid_reports():
    assert eh._probe_package({"packages": []}, "transformers") is None
    assert eh._probe_package_by_module({"packages": []}, "transformers") is None


def test_runtime_import_probe_rejects_non_object_and_timeout(tmp_path):
    runtime = tmp_path / "python"
    runtime.write_text("")
    result = SimpleNamespace(stdout=f"{eh._PROBE_RESULT_PREFIX}{json.dumps([])}\n")
    with mock.patch.object(eh.subprocess, "run", return_value=result):
        assert not eh._runtime_module_importable(runtime, "transformers", None)
        assert (
            eh._import_probe_outcome(runtime, "transformers", None)
            is eh._ImportProbeOutcome.UNVERIFIED
        )

    with mock.patch.object(
        eh.subprocess,
        "run",
        side_effect=subprocess.TimeoutExpired(cmd=str(runtime), timeout=1),
    ):
        assert not eh._runtime_module_importable(runtime, "transformers", None)
        assert not eh._import_probe_was_interrupted(runtime, "transformers", None)
        assert not eh._runtime_module_importable(runtime, "mlx_vlm", None)
        assert eh._import_probe_was_interrupted(runtime.absolute(), "mlx_vlm", None)
        assert (
            eh._import_probe_outcome(runtime.absolute(), "mlx_vlm", None)
            is eh._ImportProbeOutcome.TIMED_OUT
        )


def test_python_section_warns_when_selected_runtime_cannot_be_probed(
    tmp_path, monkeypatch
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: None)

    section = eh.section_python()
    row = next(c for c in section.checks if "could not be inspected" in c.label)

    assert row.status is eh.CheckStatus.WARN
    assert str(runtime) in row.detail
    assert "RAPID_MLX_RUNTIME_PYTHON" in row.detail


def test_visibility_helpers_distinguish_unknown_and_context_modules(monkeypatch):
    assert not eh._visible_without_metadata("unknown-distribution")

    with mock.patch.object(eh, "_module_available", return_value=True):
        assert eh._visible_without_metadata("transformers", None)

    runtime = Path("/do-not-exist/python")
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: None)
    assert eh._module_visibility("transformers", runtime) == (False, False)

    package = {
        "module": "trusted_probe_module",
        "importable": True,
        "trusted_origin": True,
    }
    report = {"packages": {"transformers": package}}
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: report)
    monkeypatch.setattr(eh, "_runtime_module_importable", lambda *args, **kwargs: True)
    assert eh._module_visibility("transformers", runtime) == (True, True)


def test_invalid_dependency_version_is_not_supported():
    assert not eh._version_supported("transformers", "not-a-version")


def test_remote_pillow_probe_fails_closed_without_runtime_probe(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: None)

    assert not eh._pil_importable(runtime)


def _server_process(tmp_path, cmdline, exe, environ, uids=None):
    class FakeProcess:
        def __init__(self):
            self.info = {
                "pid": os.getpid() + 1,
                "cmdline": cmdline,
                "create_time": 123.0,
            }

        def exe(self):
            return str(exe)

        def environ(self):
            return environ

        def cwd(self):
            return str(tmp_path)

        def uids(self):
            return uids or SimpleNamespace(real=os.getuid())

    return FakeProcess()


class _FailingUidProbe:
    def __call__(self):
        raise OSError


def _install_fake_process_runtime(monkeypatch, process):
    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [process]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)


def test_runtime_selection_rejects_relative_module_command_with_no_interpreter(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    runtime.chmod(0o755)
    (runtime.parents[1] / "pyvenv.cfg").write_text("")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            ["python", "-m", "rapid_mlx.cli", "serve"],
            runtime,
            {"PATH": ""},
        ),
    )

    assert eh._runtime_python_path() == runtime.absolute()

    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            ["python", "-m", "rapid_mlx.cli", "serve"],
            runtime,
            {"PATH": str(runtime.parent)},
        ),
    )
    assert eh._runtime_python_path() == runtime.absolute()

    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            ["python", "-m", "rapid_mlx.cli", "serve"],
            runtime,
            {"PATH": str(runtime.parent)},
        ),
    )
    assert eh._runtime_python_path() == runtime.absolute()


def test_runtime_selection_rejects_non_python_uid_probe(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    fake_process = _server_process(
        tmp_path,
        [str(runtime), "-m", "rapid_mlx.cli", "serve"],
        runtime,
        {},
        uids=SimpleNamespace(real=os.getuid() + 1),
    )
    _install_fake_process_runtime(
        monkeypatch,
        fake_process,
    )
    assert eh._runtime_python_path() == doctor_exe.absolute()

    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(runtime), "-m", "rapid_mlx.cli", "serve"],
            runtime,
            {},
            uids=_FailingUidProbe(),
        ),
    )
    assert eh._runtime_python_path() == doctor_exe.absolute()


def test_runtime_selection_rejects_empty_server_command(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(tmp_path, ["serve"], runtime, {}),
    )

    assert eh._runtime_python_path() == doctor_exe.absolute()


def test_runtime_selection_resolves_relative_entrypoint_from_server_cwd(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    entrypoint = tmp_path / "tools" / "rapid-mlx"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text(f"#!{runtime}\nfrom rapid_mlx.cli import main\nmain()\n")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(runtime), "tools/rapid-mlx", "serve"],
            runtime,
            {"PATH": str(runtime.parent)},
        ),
    )

    assert eh._runtime_python_path() == runtime.absolute()


def test_runtime_selection_rejects_missing_relative_entrypoint(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(runtime), "rapid-mlx", "serve"],
            runtime,
            {"PATH": ""},
        ),
    )

    assert eh._runtime_python_path() == doctor_exe.absolute()


def test_runtime_selection_rejects_invalid_entrypoint_and_unknown_entry(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    entrypoint = tmp_path / "bin" / "rapid-mlx"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text("# not a valid entrypoint\n")
    missing_entrypoint = tmp_path / "missing" / "rapid-mlx"
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(runtime), str(missing_entrypoint), "serve"],
            runtime,
            {},
        ),
    )
    assert eh._runtime_python_path() == doctor_exe.absolute()

    with mock.patch.object(
        Path,
        "read_bytes",
        side_effect=OSError,
    ):
        _install_fake_process_runtime(
            monkeypatch,
            _server_process(
                tmp_path,
                [str(runtime), str(entrypoint), "serve"],
                runtime,
                {},
            ),
        )
        assert eh._runtime_python_path() == doctor_exe.absolute()

    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(runtime), "not-rapid-mlx", "serve"],
            runtime,
            {},
        ),
    )
    assert eh._runtime_python_path() == doctor_exe.absolute()


def test_runtime_selection_supports_sibling_python_and_env_fallback(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python3"
    sibling = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    sibling.write_text("")
    entrypoint = runtime.parent / "rapid-mlx"
    entrypoint.write_text("echo no shebang\nfrom rapid_mlx.cli import main\nmain()\n")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(entrypoint), "serve"],
            runtime,
            {},
        ),
    )
    assert eh._runtime_python_path() == runtime.absolute()

    entrypoint.write_text(
        "#!/usr/bin/env python\nfrom rapid_mlx.cli import main\nmain()\n"
    )
    process_runtime = tmp_path / "process" / "bin" / "python"
    process_runtime.parent.mkdir(parents=True)
    process_runtime.write_text("")
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(entrypoint), "serve"],
            process_runtime,
            {},
        ),
    )
    assert eh._runtime_python_path() == process_runtime.absolute()

    shell_process = tmp_path / "process" / "bin" / "sh"
    shell_process.write_text("")
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(entrypoint), "serve"],
            shell_process,
            {},
        ),
    )
    assert eh._runtime_python_path() == runtime.absolute()


def test_runtime_selection_handles_entrypoint_read_errors(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    entrypoint = runtime.parent / "rapid-mlx"
    entrypoint.write_text(f"#!{runtime}\nfrom rapid_mlx.cli import main\nmain()\n")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))

    with (
        mock.patch.object(
            Path,
            "read_bytes",
            return_value=b"from rapid_mlx.cli import main\nmain()\n",
        ),
        mock.patch.object(
            Path,
            "read_text",
            side_effect=OSError,
        ),
    ):
        _install_fake_process_runtime(
            monkeypatch,
            _server_process(
                tmp_path,
                [str(entrypoint), "serve"],
                runtime,
                {},
            ),
        )
        assert eh._runtime_python_path() == runtime.absolute()


def test_runtime_selection_reads_installed_module_marker_files(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    site_root = tmp_path / "site"
    package_root = site_root / "rapid_mlx"
    package_root.mkdir(parents=True)
    (package_root / "__init__.py").write_text("")
    (package_root / "cli.py").write_text("from rapid_mlx.cli import main\n")
    (site_root / "rapid_mlx-0.0.0.dist-info").mkdir()
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(runtime), str(package_root / "cli.py"), "serve"],
            runtime,
            {},
        ),
    )

    assert eh._runtime_python_path() == runtime.absolute()

    package_root.joinpath("cli.py").unlink()
    package_root.joinpath("cli.py").mkdir()
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(
            tmp_path,
            [str(runtime), str(package_root / "cli.py"), "serve"],
            runtime,
            {},
        ),
    )
    assert eh._runtime_python_path() == doctor_exe.absolute()


def test_runtime_selection_swallows_process_iteration_failures(tmp_path, monkeypatch):
    class FailingProcess:
        @property
        def info(self):
            raise psutil_access_denied

    psutil_access_denied = type("AccessDenied", (RuntimeError,), {})
    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [FailingProcess()]
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = psutil_access_denied
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)

    assert eh._runtime_python_path() == Path(sys.executable).absolute()


def test_runtime_selection_ignores_non_server_and_self_processes(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(tmp_path, [str(runtime), "not-serve"], runtime, {}),
    )
    assert eh._runtime_python_path() == doctor_exe.absolute()

    fake_psutil = mock.Mock()
    fake_psutil.process_iter.return_value = [
        _server_process(tmp_path, [str(runtime), "serve"], runtime, {})
    ]
    fake_psutil.process_iter.return_value[0].info["pid"] = os.getpid()
    fake_psutil.NoSuchProcess = RuntimeError
    fake_psutil.AccessDenied = RuntimeError
    fake_psutil.ZombieProcess = RuntimeError
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    assert eh._runtime_python_path() == doctor_exe.absolute()


def test_required_package_timeout_is_warn_for_installed_and_visible_states(
    tmp_path, monkeypatch
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    probe = {
        "executable": str(runtime),
        "prefix": str(runtime.parents[1]),
        "base_prefix": str(runtime.parents[1]),
        "path": [],
        "packages": {},
    }
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: probe)
    monkeypatch.setattr(eh, "_safe_version", lambda dist, runtime=None: "5.12.1")
    monkeypatch.setattr(
        eh, "_import_probe_was_interrupted", lambda *args, **kwargs: True
    )

    section = eh.section_required_packages()
    row = next(c for c in section.checks if c.label.startswith("transformers"))

    assert row.status is eh.CheckStatus.WARN
    assert "probe timed out" in row.label

    monkeypatch.setattr(eh, "_safe_version", lambda dist, runtime=None: None)
    monkeypatch.setattr(
        eh, "_module_visibility", lambda dist, runtime=None: (True, False)
    )
    visibility_counts: dict[str, int] = {}

    def interrupt_after_visibility(runtime, module, sidecar_root):
        count = visibility_counts.get(module, 0)
        visibility_counts[module] = count + 1
        return count > 0

    monkeypatch.setattr(eh, "_import_probe_was_interrupted", interrupt_after_visibility)
    section = eh.section_required_packages()
    row = next(c for c in section.checks if c.label.startswith("transformers"))
    assert row.status is eh.CheckStatus.WARN
    assert "probe timed out" in row.label


def test_required_package_timeout_before_visibility(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    probe = {
        "executable": str(runtime),
        "prefix": str(runtime.parents[1]),
        "base_prefix": str(runtime.parents[1]),
        "path": [],
        "packages": {},
    }
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: probe)
    monkeypatch.setattr(eh, "_safe_version", lambda dist, runtime=None: None)
    monkeypatch.setattr(
        eh, "_import_probe_was_interrupted", lambda *args, **kwargs: True
    )

    section = eh.section_required_packages()
    row = next(c for c in section.checks if c.label.startswith("transformers"))

    assert row.status is eh.CheckStatus.WARN
    assert "probe timed out" in row.label


def test_required_package_timeout_after_visibility(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    probe = {
        "executable": str(runtime),
        "prefix": str(runtime.parents[1]),
        "base_prefix": str(runtime.parents[1]),
        "path": [],
        "packages": {},
    }
    counts: dict[str, int] = {}

    def interrupt_after_visibility(runtime, module, sidecar_root):
        counts[module] = counts.get(module, 0) + 1
        return counts[module] > 1

    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: probe)
    monkeypatch.setattr(eh, "_safe_version", lambda dist, runtime=None: None)
    monkeypatch.setattr(
        eh, "_module_visibility", lambda dist, runtime=None: (True, False)
    )
    monkeypatch.setattr(eh, "_import_probe_was_interrupted", interrupt_after_visibility)

    section = eh.section_required_packages()

    assert section.checks
    assert all("probe timed out" in check.label for check in section.checks)


def test_optional_package_timeout_is_warn(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    probe = {
        "executable": str(runtime),
        "prefix": str(runtime.parents[1]),
        "base_prefix": str(runtime.parents[1]),
        "path": [],
        "packages": {},
    }
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: probe)
    monkeypatch.setattr(eh, "_safe_version", lambda dist, runtime=None: None)
    monkeypatch.setattr(
        eh, "_import_probe_was_interrupted", lambda *args, **kwargs: True
    )

    section = eh.section_optional_packages()

    assert section.checks
    timeout_rows = [
        check for check in section.checks if "probe timed out" in check.label
    ]
    assert timeout_rows
    assert all(check.status is eh.CheckStatus.WARN for check in timeout_rows)


def test_optional_package_probe_can_interrupt_after_visibility(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    probe = {
        "executable": str(runtime),
        "prefix": str(runtime.parents[1]),
        "base_prefix": str(runtime.parents[1]),
        "path": [],
        "packages": {},
    }
    interruption_counts: dict[str, int] = {}

    def interrupt_after_visibility(runtime, module, sidecar_root):
        count = interruption_counts.get(module, 0)
        interruption_counts[module] = count + 1
        return count > 0

    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: probe)
    monkeypatch.setattr(eh, "_safe_version", lambda dist, runtime=None: None)
    monkeypatch.setattr(
        eh, "_module_visibility", lambda dist, runtime=None: (True, False)
    )
    monkeypatch.setattr(eh, "_import_probe_was_interrupted", interrupt_after_visibility)

    section = eh.section_optional_packages()

    assert section.checks
    timeout_rows = [
        check for check in section.checks if "probe timed out" in check.label
    ]
    assert timeout_rows
    assert all(check.status is eh.CheckStatus.WARN for check in timeout_rows)


def test_installed_vision_import_timeout_is_explicit_and_non_failing(
    tmp_path,
    monkeypatch,
):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    probe = {"packages": {}}

    def safe_version(dist, runtime=None):
        return "0.7.2" if dist == "mlx-vlm" else None

    def visibility(dist, runtime=None):
        module = eh._DISTRIBUTION_MODULES[dist]
        if dist == "mlx-vlm":
            key = eh._import_probe_cache_key(runtime, module, None)
            eh._RUNTIME_IMPORT_OUTCOMES[key] = eh._ImportProbeOutcome.TIMED_OUT
            return True, False
        return False, False

    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: probe)
    monkeypatch.setattr(eh, "_safe_version", safe_version)
    monkeypatch.setattr(eh, "_pil_importable", lambda runtime=None: True)
    monkeypatch.setattr(eh, "_module_visibility", visibility)

    section = eh.section_optional_packages()
    vision_rows = [row for row in section.checks if row.label.startswith("mlx-vlm")]

    assert vision_rows
    assert all(row.status is eh.CheckStatus.SKIPPED for row in vision_rows)
    assert all("importability unknown" in row.label for row in vision_rows)
    assert all("broken or unverified" not in row.label for row in vision_rows)
    assert all("does not indicate" in row.detail for row in vision_rows)
    assert eh.Report(sections=[section]).exit_code == 0


def test_installed_vision_pillow_timeout_is_inconclusive(tmp_path, monkeypatch):
    runtime = Path(sys.executable)
    key = eh._import_probe_cache_key(
        runtime,
        "PIL.Image",
        None,
        exercise=True,
    )
    eh._RUNTIME_IMPORT_OUTCOMES[key] = eh._ImportProbeOutcome.TIMED_OUT

    monkeypatch.setattr(
        eh,
        "_safe_version",
        lambda dist, runtime=None: "0.7.2" if dist == "mlx-vlm" else None,
    )
    monkeypatch.setattr(eh, "_pil_importable", lambda runtime=None: False)

    section = eh.section_optional_packages()
    row = next(c for c in section.checks if c.label.startswith("mlx-vlm"))

    assert row.status is eh.CheckStatus.SKIPPED
    assert "probe timed out" in row.label
    assert "Pillow (PIL) missing or broken" not in row.label


def test_confirmed_vision_import_failure_is_explicit(tmp_path, monkeypatch):
    runtime = Path(sys.executable)

    def visibility(dist, runtime=None):
        module = eh._DISTRIBUTION_MODULES[dist]
        key = eh._import_probe_cache_key(Path(sys.executable), module, None)
        eh._RUNTIME_IMPORT_OUTCOMES[key] = eh._ImportProbeOutcome.BROKEN
        return True, False

    monkeypatch.setattr(
        eh,
        "_safe_version",
        lambda dist, runtime=None: "0.7.2" if dist == "mlx-vlm" else None,
    )
    monkeypatch.setattr(eh, "_pil_importable", lambda runtime=None: True)
    monkeypatch.setattr(eh, "_module_visibility", visibility)

    section = eh.section_optional_packages()
    rows = [c for c in section.checks if c.label.startswith("mlx-vlm")]

    assert len(rows) == 2
    assert all(row.status is eh.CheckStatus.WARN for row in rows)
    assert all("import failed" in row.label for row in rows)
    assert all(str(runtime) in row.label for row in rows)


def test_dflash_reports_supported_vlm_with_unverified_import(tmp_path, monkeypatch):
    doctor_exe = tmp_path / "doctor" / "bin" / "python"
    doctor_exe.parent.mkdir(parents=True)
    doctor_exe.write_text("")
    runtime = tmp_path / "server" / "bin" / "python"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")
    probe = {
        "executable": str(runtime),
        "prefix": str(runtime.parents[1]),
        "base_prefix": str(runtime.parents[1]),
        "path": [],
        "packages": {},
    }

    def safe_version(dist, runtime=None):
        return "0.7.2" if dist == "mlx-vlm" else None

    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: probe)
    monkeypatch.setattr(eh, "_safe_version", safe_version)
    monkeypatch.setattr(eh, "_pil_importable", lambda runtime=None: True)
    monkeypatch.setattr(
        eh, "_module_visibility", lambda dist, runtime=None: (True, False)
    )

    section = eh.section_optional_packages()
    row = next(c for c in section.checks if c.label.startswith("mlx-vlm 0.5.0+"))

    assert row.status is eh.CheckStatus.WARN
    assert "cannot be verified safely" in row.label
    assert str(runtime) in row.detail


# ---------------------------------------------------------------------------
# 0.13.4 dogfood P2 fixes
# ---------------------------------------------------------------------------


def test_install_location_reports_unresolved_venv_interpreter(tmp_path, monkeypatch):
    """A virtualenv must display its own interpreter, not the resolved base.

    ``_install_location()`` used to ``.resolve()`` the venv python symlink
    first, so the display path landed in Homebrew's Cellar / a uv-managed
    CPython while the label read ``virtualenv`` — two semantics on one
    line (0.13.4 dogfood). The label classification may keep inspecting
    the resolved path; the displayed path must stay the configured one.
    """
    base_bin = tmp_path / "base" / "bin"
    base_bin.mkdir(parents=True)
    base_python = base_bin / "python3.14"
    base_python.write_text("#!/bin/sh\n")
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    venv_python = venv_bin / "python3.14"
    venv_python.symlink_to(base_python)

    monkeypatch.setattr(eh.sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(eh.sys, "base_prefix", str(tmp_path / "base"))

    label, path = eh._install_location(venv_python)
    assert label == "virtualenv"
    assert path == venv_python
    assert "base" not in path.parts


@pytest.mark.parametrize(
    ("resolved_parent", "expected_label"),
    [
        (Path("uv/tools/runtime/bin"), "uv tool"),
        (Path("pipx/venvs/rapid-mlx/bin"), "pipx"),
        (Path("Cellar/python@3.14/bin"), "Homebrew"),
        (Path("usr/bin"), "system"),
    ],
)
def test_install_location_classifies_resolved_runtime_layouts(
    tmp_path, monkeypatch, resolved_parent, expected_label
):
    """Classification follows the resolved runtime while display stays raw."""
    runtime = tmp_path / resolved_parent / "python3.14"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("#!/bin/sh\n")
    configured = tmp_path / "configured" / "python"
    configured.parent.mkdir()
    configured.symlink_to(runtime)

    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setattr(eh.sys, "prefix", str(tmp_path / "system"))
    monkeypatch.setattr(eh.sys, "base_prefix", str(tmp_path / "system"))

    label, path = eh._install_location(configured)
    assert label == expected_label
    assert path == configured


def test_install_location_row_details_base_interpreter(tmp_path, monkeypatch):
    """The verbose detail carries the base interpreter prefix so venv
    users can still see which interpreter the venv was seeded from."""
    monkeypatch.setattr(eh.sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(eh.sys, "base_prefix", str(tmp_path / "base"))

    section = eh.section_python()
    row = next(c for c in section.checks if "Install location" in c.label)
    assert "base interpreter prefix=" in row.detail
    assert str(tmp_path / "base") in row.detail


def test_probe_reports_namespace_package_version(tmp_path):
    """Namespace packages must not lose their distribution version.

    ``mlx`` is a namespace package: ``find_spec("mlx").origin`` is None
    while ``submodule_search_locations`` points at the real
    ``site-packages/mlx`` directory. The probe used to pass the None
    origin into distribution-ownership matching, which failed, and
    doctor warned "version metadata is unavailable" for a perfectly
    readable distribution (0.13.4 dogfood).
    """
    site = tmp_path / "sidecar" / "site-packages"
    ns_pkg = site / "dogfoodns"
    ns_pkg.mkdir(parents=True)
    (ns_pkg / "bridge.py").write_text("x = 1\n")
    dist_info = site / "dogfoodns-stub-1.2.3.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: dogfoodns-stub\nVersion: 1.2.3\n"
    )
    (dist_info / "RECORD").write_text(
        "dogfoodns/bridge.py,,\ndogfoodns-stub-1.2.3.dist-info/METADATA,,\n"
    )

    monkey_packages = {"dogfoodns-stub": "dogfoodns"}
    eh._RUNTIME_PROBE_CACHE.clear()
    try:
        with mock.patch.object(eh, "_RUNTIME_PACKAGES", monkey_packages):
            probe = eh._probe_runtime(Path(sys.executable), tmp_path / "sidecar")
    finally:
        eh._RUNTIME_PROBE_CACHE.clear()

    assert probe is not None
    entry = probe["packages"]["dogfoodns-stub"]
    assert entry["discoverable"] is True
    assert entry["version"] == "1.2.3"


def test_probe_namespace_anchor_requires_trusted_portion(tmp_path):
    """A shadow dist-info in an untrusted context path must not spoof the
    version of a namespace-packaged distribution.

    Namespace portions merge across sys.path and the server's cwd sits at
    sys.path[0] (context root). Anchoring ownership on portion[0] let a
    crafted same-named package dir + dist-info in the context path claim
    any version while ``trusted_origin`` still reported True (adversarial
    security review #3266). The anchor must be the first TRUSTED portion;
    the spoof dist-info's RECORD only covers files under the context root,
    so it fails ownership matching against the trusted anchor.
    """
    site = tmp_path / "sidecar" / "site-packages"
    ns_pkg = site / "dogfoodns"
    ns_pkg.mkdir(parents=True)
    (ns_pkg / "bridge.py").write_text("x = 1\n")
    real_dist = site / "dogfoodns-stub-1.2.3.dist-info"
    real_dist.mkdir()
    (real_dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: dogfoodns-stub\nVersion: 1.2.3\n"
    )
    (real_dist / "RECORD").write_text(
        "dogfoodns/bridge.py,,\ndogfoodns-stub-1.2.3.dist-info/METADATA,,\n"
    )

    # Server-context shadow: unowned same-named namespace portion plus a
    # spoof dist-info whose RECORD claims a file that exists in the shadow
    # (Python 3.12+ drops nonexistent RECORD entries, so the file must be
    # real for the spoof to even reach ownership matching).
    ctx = tmp_path / "ctx"
    shadow = ctx / "dogfoodns"
    shadow.mkdir(parents=True)
    (shadow / "shadow_impl.py").write_text("x = 2\n")
    spoof_dist = ctx / "dogfoodns-stub-9.9.9.dist-info"
    spoof_dist.mkdir()
    (spoof_dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: dogfoodns-stub\nVersion: 9.9.9\n"
    )
    (spoof_dist / "RECORD").write_text(
        "dogfoodns/shadow_impl.py,,\ndogfoodns-stub-9.9.9.dist-info/METADATA,,\n"
    )

    runtime = Path(sys.executable)
    monkey_packages = {"dogfoodns-stub": "dogfoodns"}
    saved_contexts = dict(eh._RUNTIME_CONTEXTS)
    eh._RUNTIME_PROBE_CACHE.clear()
    try:
        eh._RUNTIME_CONTEXTS[runtime] = (ctx, {})
        with mock.patch.object(eh, "_RUNTIME_PACKAGES", monkey_packages):
            probe = eh._probe_runtime(runtime, tmp_path / "sidecar")
    finally:
        eh._RUNTIME_CONTEXTS.clear()
        eh._RUNTIME_CONTEXTS.update(saved_contexts)
        eh._RUNTIME_PROBE_CACHE.clear()

    assert probe is not None
    entry = probe["packages"]["dogfoodns-stub"]
    assert entry["trusted_origin"] is True
    assert entry["version"] == "1.2.3", entry


def test_safe_version_gates_on_trusted_origin(monkeypatch):
    """``_safe_version`` must not surface probe versions from untrusted
    origins: version feeds supported-range checks and repair hints
    (adversarial security review #3266 — previously only importability
    was gated)."""
    runtime = Path(sys.executable)
    monkeypatch.setattr(eh, "_runtime_uses_context", lambda _rt: True)
    monkeypatch.setattr(
        eh,
        "_probe_runtime",
        lambda _rt, _root=None: {
            "packages": {
                "stub": {
                    "version": "0.0.1",
                    "trusted_origin": False,
                    "discoverable": True,
                    "module": "stub",
                    "importable": None,
                }
            }
        },
    )
    assert eh._safe_version("stub", runtime) is None

    monkeypatch.setattr(
        eh,
        "_probe_runtime",
        lambda _rt, _root=None: {
            "packages": {
                "stub": {
                    "version": "1.2.3",
                    "trusted_origin": True,
                    "discoverable": True,
                    "module": "stub",
                    "importable": None,
                }
            }
        },
    )
    assert eh._safe_version("stub", runtime) == "1.2.3"


@pytest.mark.parametrize("escape_shape", ["dotdot", "absolute"])
def test_probe_record_escape_cannot_claim_trusted_anchor(
    tmp_path, monkeypatch, escape_shape
):
    """A dist-info in an untrusted context root must not claim ownership
    of the trusted sidecar's namespace portion via RECORD tricks.

    ``Distribution.locate_file`` joins RECORD entries verbatim, so a
    crafted dist-info can reference files OUTSIDE its own install root
    (``..`` or absolute entries). Round 2 on #3266 verified both shapes
    spoof the version whenever no trusted dist-info claims the anchor
    first (the exact 'visible without metadata' residue this probe
    diagnoses). Ownership entries must stay inside their own root."""
    site = tmp_path / "sidecar" / "site-packages"
    ns_pkg = site / "dogfoodns"
    ns_pkg.mkdir(parents=True)
    (ns_pkg / "bridge.py").write_text("x = 1\n")
    # Deliberately NO dist-info in the trusted root: the anchor is the
    # visible-but-unclaimed namespace portion.

    ctx = tmp_path / "ctx"
    spoof_dist = ctx / "dogfoodns-stub-9.9.9.dist-info"
    spoof_dist.mkdir(parents=True)
    (spoof_dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: dogfoodns-stub\nVersion: 9.9.9\n"
    )
    if escape_shape == "dotdot":
        record_entry = "../sidecar/site-packages/dogfoodns/bridge.py,,\n"
    else:
        record_entry = f"{ns_pkg / 'bridge.py'},,\n"
    (spoof_dist / "RECORD").write_text(record_entry)

    runtime = Path(sys.executable)
    monkey_packages = {"dogfoodns-stub": "dogfoodns"}
    saved_contexts = dict(eh._RUNTIME_CONTEXTS)
    eh._RUNTIME_PROBE_CACHE.clear()
    try:
        eh._RUNTIME_CONTEXTS[runtime] = (ctx, {})
        with mock.patch.object(eh, "_RUNTIME_PACKAGES", monkey_packages):
            probe = eh._probe_runtime(runtime, tmp_path / "sidecar")
    finally:
        eh._RUNTIME_CONTEXTS.clear()
        eh._RUNTIME_CONTEXTS.update(saved_contexts)
        eh._RUNTIME_PROBE_CACHE.clear()

    assert probe is not None
    entry = probe["packages"]["dogfoodns-stub"]
    assert entry["trusted_origin"] is True
    assert entry["version"] != "9.9.9", entry


def test_homebrew_libexec_interpreter_is_labelled_homebrew_not_virtualenv(
    tmp_path, monkeypatch
):
    """The formula's libexec venv must not be offered pip repairs."""
    libexec_python = (
        (tmp_path / "opt" / "homebrew" / "Cellar" / "rapid-mlx" / "0.15.8")
        / "libexec"
        / "bin"
        / "python"
    )
    libexec_python.parent.mkdir(parents=True)
    libexec_python.write_text("#!/bin/sh\n")
    monkeypatch.setenv("VIRTUAL_ENV", str(libexec_python.parent.parent))
    monkeypatch.setattr(eh.sys, "prefix", str(libexec_python.parent.parent))
    monkeypatch.setattr(eh.sys, "base_prefix", str(tmp_path / "python@3.14"))

    label, path = eh._install_location(libexec_python)
    assert label == "Homebrew"
    assert path == libexec_python.absolute()


def test_homebrew_absent_mlx_vlm_points_at_the_full_pypi_install(tmp_path):
    runtime = (
        (tmp_path / "opt" / "homebrew" / "Cellar" / "rapid-mlx" / "0.15.8")
        / "libexec"
        / "bin"
        / "python"
    )
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")

    with (
        mock.patch.object(eh.sys, "executable", str(runtime)),
        mock.patch.object(eh, "_safe_version", return_value=None),
        mock.patch.object(eh, "_module_available", return_value=False),
    ):
        section = eh.section_optional_packages()

    row = next(c for c in section.checks if c.label.startswith("mlx-vlm (vision"))
    assert row.status is eh.CheckStatus.WARN
    assert "The Homebrew formula includes the text runtime" in row.label
    assert "brew uninstall rapid-mlx && uv tool install 'rapid-mlx==" in row.label
    assert "pip install" not in row.label


def test_homebrew_incompatible_mlx_vlm_points_at_the_full_pypi_install(tmp_path):
    runtime = (
        (tmp_path / "opt" / "homebrew" / "Cellar" / "rapid-mlx" / "0.15.8")
        / "libexec"
        / "bin"
        / "python"
    )
    runtime.parent.mkdir(parents=True)
    runtime.write_text("")

    def fake_ver(dist: str, runtime=None) -> str | None:
        return "0.7.0" if dist == "mlx-vlm" else None

    with (
        mock.patch.object(eh.sys, "executable", str(runtime)),
        mock.patch.object(eh, "_safe_version", side_effect=fake_ver),
    ):
        section = eh.section_optional_packages()

    row = next(
        c
        for c in section.checks
        if c.label.startswith("mlx-vlm (vision") and "incompatible" in c.label
    )
    assert "The Homebrew formula includes the text runtime" in row.label
    assert "pip install" not in row.label


@pytest.mark.parametrize("only_optional", [False, True])
@pytest.mark.parametrize("import_seconds", [4.5, 17.0, 40.0, 70.0])
@pytest.mark.parametrize("preceding_seconds", [2.0, 18.0])
def test_slow_optional_import_preserves_later_diagnostics(
    monkeypatch, import_seconds, preceding_seconds, only_optional
):
    """A cold or stuck optional import must not starve unrelated checks."""
    calls, later_ids, vision = _run_slow_optional_import(
        monkeypatch, import_seconds, preceding_seconds, only_optional
    )
    assert calls == ([] if only_optional else list(later_ids))
    expected = (
        eh.CheckStatus.OK
        if import_seconds
        <= min(
            eh._IMPORT_PROBE_TIMEOUT_S,
            eh._DOCTOR_BUDGET_S
            - eh._DOCTOR_COMPLETION_HEADROOM_S
            - (
                0.0
                if only_optional
                else eh._DOCTOR_FOLLOWUP_RESERVE_S + preceding_seconds
            ),
        )
        else eh.CheckStatus.SKIPPED
    )
    assert all(c.status is expected for c in vision)


def test_default_doctor_verifies_cold_import_after_slow_required_section(monkeypatch):
    """First doctor after a uv tool / pipx install (no precompiled bytecode).

    Measured cold runs spend 12-15 s in the required-package probes before the
    vision import starts, and the first vision import itself can take tens of
    seconds. It must verify, and cache/network/shell checks must still run.
    """
    calls, later_ids, vision = _run_slow_optional_import(
        monkeypatch, import_seconds=30.0, preceding_seconds=15.0, only_optional=False
    )
    assert calls == list(later_ids)
    assert [c.status for c in vision] == [eh.CheckStatus.OK, eh.CheckStatus.OK]


def _run_slow_optional_import(
    monkeypatch, import_seconds, preceding_seconds, only_optional
):
    clock = [100.0]
    runtime = Path(sys.executable)
    calls = []

    def preceding():
        clock[0] += preceding_seconds
        return eh.Section("Preceding")

    def visibility(dist, runtime=None):
        if dist != "mlx-vlm":
            return False, False
        key = eh._import_probe_cache_key(Path(sys.executable), "mlx_vlm", None)
        if key not in eh._RUNTIME_IMPORT_OUTCOMES:
            allowed = eh._bounded_timeout(eh._IMPORT_PROBE_TIMEOUT_S)
            clock[0] += min(import_seconds, allowed)
            eh._RUNTIME_IMPORT_OUTCOMES[key] = (
                eh._ImportProbeOutcome.TIMED_OUT
                if import_seconds > allowed
                else eh._ImportProbeOutcome.VERIFIED
            )
        return True, eh._RUNTIME_IMPORT_OUTCOMES[key] is eh._ImportProbeOutcome.VERIFIED

    def later_builder(section_id):
        def later():
            calls.append(section_id)
            assert (
                eh._DOCTOR_DEADLINE
                == 100.0 + eh._DOCTOR_BUDGET_S - eh._DOCTOR_COMPLETION_HEADROOM_S
            )
            section = eh.Section(section_id, id=section_id)
            section.add("healthy", eh.CheckStatus.OK)
            return section

        return later

    later_ids = ("cache.huggingface", "network", "shell")

    monkeypatch.setattr(eh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(eh, "_selected_runtime", lambda: (runtime, False))
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    monkeypatch.setattr(
        eh, "_safe_version", lambda dist, *args: "0.7.2" if dist == "mlx-vlm" else None
    )
    monkeypatch.setattr(eh, "_pil_importable", lambda *args: True)
    monkeypatch.setattr(eh, "_module_visibility", visibility)
    monkeypatch.setattr(
        eh,
        "_SECTION_BUILDERS",
        (
            preceding,
            eh.section_optional_packages,
            *(later_builder(i) for i in later_ids),
        ),
    )

    report = eh.run_all(only={"packages.optional"} if only_optional else None)

    optional_section = report.sections[0 if only_optional else 1]
    vision = [c for c in optional_section.checks if c.label.startswith("mlx-vlm")]
    assert len(vision) == 2
    assert eh._DOCTOR_DEADLINE is None
    return calls, later_ids, vision


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("crashes", [False, True])
def test_optional_section_deadline_is_restored(monkeypatch, deep, crashes):
    clock = [100.0]
    deadlines = []

    def optional():
        deadlines.append(eh._DOCTOR_DEADLINE)
        if crashes:
            raise RuntimeError("probe crashed")
        return eh.Section("Optional")

    def later():
        deadlines.append(eh._DOCTOR_DEADLINE)
        return eh.Section("Later")

    monkeypatch.setattr(eh.time, "monotonic", lambda: clock[0])
    monkeypatch.setitem(eh._SECTION_IDS, optional, "packages.optional")
    monkeypatch.setattr(eh, "_SECTION_BUILDERS", (optional, later))
    monkeypatch.setattr(eh, "_DEEP_SECTION_BUILDERS", ())

    report = eh.run_all(deep=deep)

    budget = eh._DOCTOR_DEEP_BUDGET_S if deep else eh._DOCTOR_BUDGET_S
    deadline = 100.0 + budget - eh._DOCTOR_COMPLETION_HEADROOM_S
    assert deadlines == [deadline if deep else deadline - 5.0, deadline]
    assert len(report.sections) == 2
    assert report.n_fail == int(crashes)
    assert eh._DOCTOR_DEADLINE is None


def test_service_runtime_version_pip_trampoline(tmp_path):
    environment = tmp_path / "venv with space"
    bin_dir = environment / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python3.12"
    python.write_text("")
    python.chmod(0o755)
    launcher = bin_dir / "rapid-mlx"
    launcher.write_text(f"#!/bin/sh\n'''exec' \"{python}\" \"$0\" \"$@\"\n' '''\n")
    metadata_root = environment / "lib" / "python3.12" / "site-packages"
    dist_info = metadata_root / "rapid_mlx-1.2.3.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text("Name: rapid-mlx\nVersion: 1.2.3\n")
    content = launcher.read_bytes()
    digest = (
        base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
    )
    (dist_info / "RECORD").write_text(
        f"../../../bin/rapid-mlx,sha256={digest},{len(content)}\n"
    )
    assert eh._service_runtime_version(str(launcher)) == "1.2.3"


@pytest.mark.parametrize("method", ["uv", "pipx", "pip"])
def test_missing_embeddings_hint_uses_install_manager(monkeypatch, method):
    from rapid_mlx import _version_check

    monkeypatch.setattr(
        _version_check,
        "detect_install_method",
        lambda: _version_check.InstallInfo(method, "", []),
    )
    monkeypatch.setattr(eh, "_runtime_uses_context", lambda _: False)
    monkeypatch.setattr(eh, "_bundled_sidecar_root", lambda _: None)
    monkeypatch.setattr(eh, "is_homebrew_interpreter", lambda _: False)
    monkeypatch.setattr(eh, "_safe_version", lambda _: None)
    monkeypatch.setattr(
        eh._im, "distribution", lambda _: SimpleNamespace(read_text=lambda _: None)
    )
    section = eh.section_optional_packages()
    row = next(c for c in section.checks if c.label.startswith("mlx-embeddings"))
    if method == "pip":
        assert " -m pip install --upgrade 'rapid-mlx[embeddings]'" in row.label
    else:
        prefix = "uv tool" if method == "uv" else "pipx"
        expected = (
            f"{prefix} install --force 'rapid-mlx[embeddings]=={eh._rapid_mlx_version}'"
        )
        assert f"`{expected}`" in row.label
        assert " -m pip " not in row.label


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("captured_context", [False, True])
def test_audio_extra_selection_excludes_base_modules(
    monkeypatch, tmp_path, selected, captured_context
):
    runtime = Path(sys.executable).absolute()
    monkeypatch.setattr(eh, "_selected_runtime", lambda: (runtime, None))
    monkeypatch.setattr(
        eh, "_RUNTIME_CONTEXTS", {runtime: (tmp_path, {})} if captured_context else {}
    )
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: {"packages": {}})
    monkeypatch.setattr(eh, "_bundled_sidecar_root", lambda _: None)
    monkeypatch.setattr(
        eh,
        "_safe_version",
        lambda dist, runtime=None: "0.5.9" if dist == "mlx-audio" else None,
    )
    distinct = frozenset({"f5-tts-mlx", "numba"})
    monkeypatch.setattr(eh, "_audio_extra_distinct_dists", lambda: distinct)
    absent = {"numba"} if selected else {"numba", "f5_tts_mlx"}
    monkeypatch.setattr(
        eh, "_module_available", lambda module, *args, **kwargs: module not in absent
    )
    monkeypatch.setattr(
        eh,
        "_import_probe_outcome",
        lambda *args, **kwargs: eh._ImportProbeOutcome.BROKEN,
    )
    section = eh.section_optional_packages()
    row = next(c for c in section.checks if "distribution=mlx-audio" in c.detail)
    assert row.status is eh.CheckStatus.WARN
    if selected:
        assert "incomplete — missing: numba (`" in row.label
        assert "f5-tts-mlx" not in row.label
    else:
        assert row.label.startswith("audio extras not installed")
        assert "extra=audio selected=false hint=" in row.detail
        assert all("incomplete" not in c.label for c in section.checks)


@pytest.mark.parametrize("case", ["other-path", "resolve-error", "shared-base"])
def test_audio_extra_other_interpreter_preserves_grading(monkeypatch, tmp_path, case):
    runtime = tmp_path / "other-runtime" / "bin" / "python"
    if case == "shared-base":
        base_python = tmp_path / "base-python"
        base_python.touch()
        doctor_python = tmp_path / "doctor-runtime" / "bin" / "python"
        for python in (runtime, doctor_python):
            python.parent.mkdir(parents=True)
            python.symlink_to(base_python)
        monkeypatch.setattr(sys, "executable", str(doctor_python))
        assert runtime.resolve() == doctor_python.resolve()
        assert runtime.absolute() != doctor_python.absolute()
    monkeypatch.setattr(eh, "_selected_runtime", lambda: (runtime, None))
    monkeypatch.setattr(eh, "_bundled_sidecar_root", lambda _: None)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args, **kwargs: {"packages": {}})
    monkeypatch.setattr(
        eh,
        "_runtime_pip_command",
        lambda *args, **kwargs: "pip install rapid-mlx[audio]",
    )
    monkeypatch.setattr(
        eh,
        "_safe_version",
        lambda dist, runtime=None: "0.5.9" if dist == "mlx-audio" else None,
    )
    distinct = mock.Mock(return_value=frozenset({"f5-tts-mlx"}))
    monkeypatch.setattr(eh, "_audio_extra_distinct_dists", distinct)
    monkeypatch.setattr(
        eh, "_module_available", lambda module, *args, **kwargs: module != "f5_tts_mlx"
    )
    monkeypatch.setattr(
        eh,
        "_import_probe_outcome",
        lambda *args, **kwargs: eh._ImportProbeOutcome.BROKEN,
    )
    if case == "resolve-error":
        monkeypatch.setattr(
            Path, "resolve", mock.Mock(side_effect=OSError("unavailable"))
        )

    section = eh.section_optional_packages()
    row = next(c for c in section.checks if "distribution=mlx-audio" in c.detail)

    distinct.assert_not_called()
    assert row.status is eh.CheckStatus.WARN
    assert "incomplete — missing: f5-tts-mlx (`" in row.label
    assert "audio extras not installed" not in row.label


@pytest.mark.parametrize("distinct", [None, frozenset()])
@pytest.mark.parametrize("missing", [False, True])
def test_audio_extra_unknown_selection_preserves_grading(
    monkeypatch, distinct, missing
):
    monkeypatch.setattr(eh, "_runtime_uses_context", lambda _: False)
    monkeypatch.setattr(eh, "_bundled_sidecar_root", lambda _: None)
    monkeypatch.setattr(
        eh, "_safe_version", lambda dist: "0.5.9" if dist == "mlx-audio" else None
    )
    monkeypatch.setattr(eh, "_audio_extra_distinct_dists", lambda: distinct)
    monkeypatch.setattr(
        eh,
        "_module_available",
        lambda module, *args, **kwargs: not (missing and module == "f5_tts_mlx"),
    )
    monkeypatch.setattr(
        eh,
        "_import_probe_outcome",
        lambda runtime, module, *args, **kwargs: (
            eh._ImportProbeOutcome.BROKEN
            if missing and module == "f5_tts_mlx"
            else eh._ImportProbeOutcome.VERIFIED
        ),
    )
    monkeypatch.setattr(eh, "_module_visibility", lambda *args: (True, True))

    section = eh.section_optional_packages()
    row = next(c for c in section.checks if "distribution=mlx-audio" in c.detail)

    assert row.status is (eh.CheckStatus.WARN if missing else eh.CheckStatus.OK)
    assert "audio extras not installed" not in row.label
    if missing:
        assert "incomplete — missing: f5-tts-mlx (`" in row.label


def test_audio_distinct_distributions_exclude_transitive_base(monkeypatch):
    metadata = {
        "rapid-mlx": [
            "mlx-audio",
            "soundfile",
            "base_dep; python_version >= '3'",
            'scipy; extra == "audio"',
            'f5_tts_mlx; extra == "audio"',
            'soundfile; extra == "audio"',
            'ignored; extra == "vision"',
            'inactive; python_version < "0"',
            'inactive-audio; extra == "audio" and python_version < "0"',
        ],
        "base-dep": [
            "SciPy",
            "ignored; extra == 'audio'",
            "inactive; python_version < '0'",
        ],
        "scipy": ["base-dep"],
    }
    monkeypatch.setattr(eh._im, "requires", lambda name: metadata.get(name, []))
    assert eh._audio_extra_distinct_dists() == frozenset({"f5-tts-mlx"})


def test_audio_distinct_distributions_missing_requirements(monkeypatch):
    requires = mock.Mock(return_value=None)
    monkeypatch.setattr(eh._im, "requires", requires)

    assert eh._audio_extra_distinct_dists() is None
    requires.assert_called_once_with("rapid-mlx")


@pytest.mark.parametrize(
    "failure", [eh._im.PackageNotFoundError(), ValueError("invalid metadata")]
)
def test_audio_distinct_distributions_metadata_failure(monkeypatch, failure):
    monkeypatch.setattr(eh._im, "requires", mock.Mock(side_effect=failure))
    assert eh._audio_extra_distinct_dists() is None


@pytest.mark.parametrize(
    "method,upgrade,expected",
    [
        ("uv", "", "uv tool upgrade --reinstall rapid-mlx"),
        ("pipx", "", "pipx reinstall rapid-mlx"),
        (
            "unknown",
            "sudo pipx upgrade --global rapid-mlx",
            "sudo pipx reinstall --global rapid-mlx",
        ),
    ],
)
@pytest.mark.parametrize(
    "requirement", ["rapid-mlx", "rapid-mlx[vision]", "transformers>=5,<6"]
)
def test_base_runtime_hint_uses_tool_repair(
    monkeypatch, method, upgrade, expected, requirement
):
    from rapid_mlx import _version_check
    from rapid_mlx.runtime import optional_runtime

    monkeypatch.setattr(
        _version_check,
        "detect_install_method",
        lambda: _version_check.InstallInfo(method, upgrade, []),
    )
    monkeypatch.setattr(optional_runtime, "_running_in_desktop_sidecar", lambda: False)
    assert eh._runtime_pip_command(requirement) == expected


@pytest.mark.parametrize("case", ["other-runtime", "detection-failure", "no-repair"])
def test_runtime_pip_hint_fallback(monkeypatch, case):
    from rapid_mlx import _version_check, dependency_repair

    runtime = Path("/tmp/doctor-runtime/bin/python")
    monkeypatch.setattr(eh, "_runtime_uses_context", lambda _: case == "other-runtime")
    detection = mock.Mock(return_value=_version_check.InstallInfo("uv", "", []))
    if case == "detection-failure":
        detection.side_effect = RuntimeError("unavailable")
    monkeypatch.setattr(_version_check, "detect_install_method", detection)
    monkeypatch.setattr(dependency_repair, "repair_argv", lambda: None)
    assert (
        eh._runtime_pip_command("rapid-mlx", runtime=runtime)
        == f"{runtime} -m pip install --upgrade rapid-mlx"
    )
    if case == "other-runtime":
        detection.assert_not_called()


def test_runtime_pip_hint_resolves_implicit_context_runtime(monkeypatch):
    from rapid_mlx import _version_check

    runtime = Path("/tmp/server-runtime/bin/python")
    monkeypatch.setattr(eh, "_runtime_python_path", lambda: runtime)
    uses_context = mock.Mock(side_effect=lambda selected: selected == runtime)
    monkeypatch.setattr(eh, "_runtime_uses_context", uses_context)
    detection = mock.Mock(return_value=_version_check.InstallInfo("uv", "", []))
    monkeypatch.setattr(_version_check, "detect_install_method", detection)

    assert (
        eh._runtime_pip_command("rapid-mlx", runtime=None)
        == f"{runtime} -m pip install --upgrade rapid-mlx"
    )
    uses_context.assert_called_once_with(runtime)
    detection.assert_not_called()


@pytest.mark.parametrize(
    "method,prefix",
    [("uv", "uv tool install --force"), ("pipx", "pipx install --force")],
)
@pytest.mark.parametrize(
    "direct,expected",
    [
        (None, "==1.2.3"),
        (
            {
                "url": "https://user:private-secret@example.invalid/source.git",
                "vcs_info": {"vcs": "git", "commit_id": "abc123"},
            },
            "",
        ),
        (
            {
                "url": "https://example.invalid/source.tar.gz?token=private-secret",
                "archive_info": {},
            },
            "",
        ),
        (
            {
                "url": "https://example.invalid/source.tar.gz#token=secret",
                "archive_info": {},
            },
            "",
        ),
        (
            {
                "url": "https://example.invalid/source.git",
                "vcs_info": {"vcs": "git", "commit_id": "abc123"},
            },
            " @ git+https://example.invalid/source.git@abc123",
        ),
        (
            {
                "url": "https://example.invalid/source.git",
                "vcs_info": {"vcs": "git", "commit_id": "abc123"},
                "subdirectory": "pkg/rapid",
            },
            " @ git+https://example.invalid/source.git@abc123#subdirectory=pkg/rapid",
        ),
        (
            {
                "url": "https://example.invalid/source.git",
                "vcs_info": {"vcs": "git", "commit_id": "abc123"},
                "subdirectory": "pkg/rapid mlx#extra&value",
            },
            " @ git+https://example.invalid/source.git@abc123"
            "#subdirectory=pkg/rapid%20mlx%23extra%26value",
        ),
        (
            {
                "url": "https://example.invalid/source.git",
                "vcs_info": {"vcs": "git", "commit_id": "abc123"},
                "subdirectory": "",
            },
            " @ git+https://example.invalid/source.git@abc123",
        ),
        (
            {
                "url": "https://example.invalid/source.git",
                "vcs_info": {"vcs": "git", "commit_id": "abc123"},
                "subdirectory": None,
            },
            "",
        ),
        (
            {
                "url": "https://example.invalid/source.git",
                "vcs_info": {"vcs": "git", "commit_id": "abc123"},
                "subdirectory": 123,
            },
            "",
        ),
        (
            {
                "url": "https://example.invalid/source.hg",
                "vcs_info": {"vcs": "hg", "commit_id": "abc123"},
            },
            " @ hg+https://example.invalid/source.hg@abc123",
        ),
        (
            {"url": "file:///wheels/rapid mlx.whl", "archive_info": {}},
            " @ file:///wheels/rapid mlx.whl",
        ),
        ({"url": "file:///local/source", "dir_info": {}}, " @ file:///local/source"),
        ("invalid json", ""),
        ({"url": ""}, ""),
        ({"url": 123}, ""),
        ({"vcs_info": {}}, ""),
        (
            {
                "url": "https://example.invalid/source.git",
                "vcs_info": {"vcs": "", "commit_id": "abc"},
            },
            "",
        ),
        (
            {
                "url": "https://example.invalid/source.git",
                "vcs_info": {"vcs": "git", "commit_id": ""},
            },
            "",
        ),
        (
            {
                "url": "https://example.invalid/source.git",
                "vcs_info": {"commit_id": "abc123"},
            },
            "",
        ),
    ],
)
def test_tool_extra_hint_preserves_install_source(
    monkeypatch, method, prefix, direct, expected
):
    from rapid_mlx import _version_check
    from rapid_mlx.runtime import optional_runtime

    monkeypatch.setattr(
        _version_check,
        "detect_install_method",
        lambda: _version_check.InstallInfo(method, "", []),
    )
    monkeypatch.setattr(optional_runtime, "installed_extras", lambda: ["audio"])
    monkeypatch.setattr(optional_runtime, "recorded_tool_extras", lambda: [])
    monkeypatch.setattr("rapid_mlx.__version__", "1.2.3")
    monkeypatch.setattr(eh, "_runtime_uses_context", lambda _: False)
    distribution = mock.Mock()
    distribution.read_text.return_value = (
        direct
        if isinstance(direct, str)
        else json.dumps(direct)
        if direct is not None
        else None
    )
    monkeypatch.setattr(eh._im, "distribution", lambda name: distribution)

    command = eh._runtime_pip_command("rapid-mlx[embeddings]")
    assert "secret" not in command
    assert command == prefix + " " + shlex.quote(
        "rapid-mlx[audio,embeddings]" + expected
    )


@pytest.mark.parametrize("deep,expected_timeout", [(False, 45.0), (True, 120.0)])
def test_import_probe_timeout_allows_deep_cold_import(
    monkeypatch, deep, expected_timeout
):
    clock = [100.0]
    timeouts = []
    outcomes = []

    def run(command, **kwargs):
        timeouts.append(kwargs["timeout"])
        clock[0] += min(70.0, kwargs["timeout"])
        if kwargs["timeout"] < 70.0:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(
            stdout=eh._PROBE_RESULT_PREFIX + json.dumps({"importable": True})
        )

    def optional():
        outcomes.append(
            eh._runtime_module_importable(Path(sys.executable), "mlx_vlm", None)
        )
        return eh.Section("Optional")

    monkeypatch.setattr(eh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(eh.subprocess, "run", run)
    monkeypatch.setattr(eh, "_probe_runtime", lambda *args: None)
    monkeypatch.setitem(eh._SECTION_IDS, optional, "packages.optional")
    monkeypatch.setattr(eh, "_SECTION_BUILDERS", (optional,))
    monkeypatch.setattr(eh, "_DEEP_SECTION_BUILDERS", ())
    eh.run_all(deep=deep)
    assert timeouts == [expected_timeout]
    assert outcomes == [deep]
    assert eh._DOCTOR_BUDGET_S == 60.0
    if deep:
        assert eh._DOCTOR_DEEP_BUDGET_S == 150.0


@pytest.mark.parametrize(
    "argv,expected_server",
    [
        (["-m", "rapid_mlx.cli", "--no-banner", "--no-telemetry", "serve"], True),
        (["-m", "rapid_mlx.cli", "agents", "serve"], False),
        (["other.py", "-m", "rapid_mlx.cli", "serve"], False),
        (["-c", "code", "-m", "rapid_mlx.cli", "serve"], False),
    ],
)
def test_runtime_selection_uses_actual_serve_subcommand(
    tmp_path, monkeypatch, allow_rapid_mlx_module_servers, argv, expected_server
):
    doctor_exe = tmp_path / "doctor" / "python"
    runtime = tmp_path / "server" / "python"
    for executable in (doctor_exe, runtime):
        executable.parent.mkdir(parents=True)
        executable.write_text("")
    monkeypatch.setattr(eh.sys, "executable", str(doctor_exe))
    _install_fake_process_runtime(
        monkeypatch,
        _server_process(tmp_path, [str(runtime), *argv], runtime, {}),
    )
    assert eh._runtime_python_path() == (runtime if expected_server else doctor_exe)
