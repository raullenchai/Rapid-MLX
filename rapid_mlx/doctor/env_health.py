# SPDX-License-Identifier: Apache-2.0
"""Environment-health probes for ``rapid-mlx doctor``.

The whole module is a tree of cheap, side-effect-free checks: chip / OS / disk,
Python interpreter, packages installed, HF cache, network, shell integration,
optional dev tools. The user runs ``rapid-mlx doctor`` to answer one question
— "is my install/env broken?" — so every probe must:

* run in well under a second (no model load, no engine init, no server boot);
* never escalate to sudo or read user data outside ``~/.cache/huggingface``;
* report a deterministic status (✓ / ⚠ / ✗) with a one-line label.

``rapid-mlx doctor`` uses a sixty-second scheduling budget to accommodate
cold first package imports while reserving time for later checks. Built-in I/O and
subprocess probes have explicit timeouts, and timeout results downgrade to ⚠
or skipped — never ✗.

The CLI in ``doctor/cli.py`` consumes ``run_all()`` and renders the report.
Tests in ``tests/test_doctor_env_health.py`` cover each section's probe.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata as _im
import importlib.util as _iu
import json
import os
import platform
import plistlib
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from email.parser import Parser
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from rapid_mlx import __version__ as _rapid_mlx_version
from rapid_mlx._version_check import launcher_interpreter
from rapid_mlx.community_bench import hardware
from rapid_mlx.runtime.base_runtime import (
    homebrew_runtime_hint,
    is_homebrew_interpreter,
    runtime_install_spec,
)

if TYPE_CHECKING:
    from rapid_mlx._version_check import InstallInfo, ReleaseInfo

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


class CheckStatus(str, Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"
    SKIPPED = "skipped"


class _ImportProbeOutcome(str, Enum):
    VERIFIED = "verified"
    BROKEN = "broken"
    TIMED_OUT = "timed_out"
    UNVERIFIED = "unverified"


@dataclass
class Check:
    """One row in a section. ``detail`` is shown under ``--verbose``."""

    label: str
    status: CheckStatus
    detail: str = ""
    id: str | None = None


@dataclass
class Section:
    title: str
    checks: list[Check] = field(default_factory=list)
    id: str = ""
    duration_ms: int = 0

    def add(
        self,
        label: str,
        status: CheckStatus,
        detail: str = "",
        *,
        check_id: str | None = None,
    ) -> None:
        self.checks.append(
            Check(label=label, status=status, detail=detail, id=check_id)
        )


@dataclass
class Report:
    sections: list[Section] = field(default_factory=list)
    duration_ms: int = 0
    repairs: list[dict[str, Any]] = field(default_factory=list)
    schema_version: int = 1

    def all_checks(self) -> list[Check]:
        return [c for s in self.sections for c in s.checks]

    @property
    def n_ok(self) -> int:
        return sum(1 for c in self.all_checks() if c.status is CheckStatus.OK)

    @property
    def n_warn(self) -> int:
        return sum(1 for c in self.all_checks() if c.status is CheckStatus.WARN)

    @property
    def n_fail(self) -> int:
        return sum(1 for c in self.all_checks() if c.status is CheckStatus.FAIL)

    @property
    def n_skipped(self) -> int:
        return sum(1 for c in self.all_checks() if c.status is CheckStatus.SKIPPED)

    @property
    def overall_status(self) -> str:
        if not self.all_checks():
            return "skipped"
        if self.n_fail:
            return "fail"
        if self.n_warn:
            return "warn"
        if self.n_skipped:
            return "warn" if self.n_ok else "skipped"
        return "ok"

    @property
    def exit_code(self) -> int:
        # Spec: warnings never fail the exit code — only ✗ items do. CI scripts
        # that gate on doctor want a strict "is anything broken" signal, not
        # "is anything not perfect".
        return 1 if self.n_fail else 0


# ---------------------------------------------------------------------------
# Required + optional package matrices
# ---------------------------------------------------------------------------

# Each tuple: (PyPI distribution name, human label). The doctor doesn't
# enforce version pins here — pyproject already does that at install time.
# Showing the version is enough for the user to grep "old transformers?".
REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("mlx", "mlx"),
    ("mlx-lm", "mlx-lm"),
    ("transformers", "transformers"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("rapid-mlx", "rapid-mlx"),
]

_DISTRIBUTION_MODULES: dict[str, str] = {
    "mlx": "mlx",
    "mlx-lm": "mlx_lm",
    "transformers": "transformers",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "rapid-mlx": "rapid_mlx",
    "mlx-vlm": "mlx_vlm",
    "mlx-audio": "mlx_audio",
    "mlx-embeddings": "mlx_embeddings",
    "pillow": "PIL",
}

# These are runtime compatibility contracts, not update recommendations. A
# version outside them can import successfully and still make the next server
# start fail. Keep them aligned with pyproject.toml.
_SUPPORTED_VERSIONS: dict[str, str] = {
    "mlx": ">=0.32.4,<0.32.5",
    "mlx-lm": ">=0.31.3,<0.32",
    "transformers": ">=5.0.0,!=5.13.0,<5.16",
    "mlx-vlm": "==0.7.2",
}

# Each tuple: (distribution, label, install hint). Missing optionals are ⚠
# (warning) not ✗ — that's the whole point of "optional". The hint is
# echoed verbatim in the report so the user can copy-paste.
OPTIONAL_PACKAGES: list[tuple[str, str, str]] = [
    # mlx-vlm ships in the base install; a missing copy is repaired by
    # reinstalling the pinned base package, not by an opt-in extra.
    (
        "mlx-vlm",
        "mlx-vlm (vision runtime)",
        runtime_install_spec("vision", _rapid_mlx_version),
    ),
    ("mlx-audio", "mlx-audio (audio extras)", "rapid-mlx[audio]"),
    (
        "mlx-embeddings",
        "mlx-embeddings (embeddings extras)",
        "rapid-mlx[embeddings]",
    ),
]

# ``find_spec`` checks discoverability without importing heavyweight audio
# packages such as scipy, numba, and spaCy.  Keep this aligned with the
# runtime dependencies declared by the ``audio`` extra in pyproject.toml.
_AUDIO_IMPORTS: tuple[tuple[str, str], ...] = (
    ("mlx-audio", "mlx_audio"),
    ("f5-tts-mlx", "f5_tts_mlx"),
    ("sounddevice", "sounddevice"),
    ("soundfile", "soundfile"),
    ("scipy", "scipy"),
    ("numba", "numba"),
    ("tiktoken", "tiktoken"),
    ("misaki", "misaki"),
    ("spacy", "spacy"),
    ("num2words", "num2words"),
    ("loguru", "loguru"),
    ("espeakng-loader", "espeakng_loader"),
    ("phonemizer-fork", "phonemizer"),
    ("cn2an", "cn2an"),
)

# The macOS desktop sidecar deliberately installs ``rapid-mlx[audio-desktop]``
# (``apps/rapid-mac/scripts/build-sidecar.sh``), a bounded extra that is just
# ``mlx-audio`` + ``soundfile`` — the general-purpose TTS stack (f5-tts-mlx,
# spaCy, misaki, numba, …) is excluded to stay under the bundle size gate.
# Grading that bundle against ``_AUDIO_IMPORTS`` reported a perfectly healthy
# signed 0.12.18 build as "incomplete — missing: f5-tts-mlx, numba, tiktoken,
# …", i.e. the exact set difference between the two extras. Keep this aligned
# with the ``audio-desktop`` extra in pyproject.toml (locked by
# ``tests/test_audio_desktop_extra.py``).
_AUDIO_DESKTOP_IMPORTS: tuple[tuple[str, str], ...] = (
    ("mlx-audio", "mlx_audio"),
    ("soundfile", "soundfile"),
)

# Distributions the desktop sidecar deliberately does NOT ship. The bundle is
# built to a hard size cap (``.github/workflows/rapid-mac-release.yml`` gates on
# BUNDLE_SIZE_CAP_MB), so ``build-sidecar.sh`` installs the bounded
# ``[audio-desktop]`` extra plus ``mlx-vlm --no-deps`` + Pillow, and nothing
# else. ``mlx-embeddings`` is simply not part of the desktop product surface.
# Reporting it as "not installed — reinstall the app" was doubly wrong: the
# install is healthy, and reinstalling reproduces the identical warning
# forever. These rows are informational, never ⚠.
_DESKTOP_EXCLUDED_DISTS: frozenset[str] = frozenset({"mlx-embeddings"})

# Where a bundled sidecar came from decides what "repair" even means, so the
# two sources must not share one hint.
#
# * ``embedded`` — ``Rapid-MLX Desktop.app/Contents/Resources/rapid-mlx/``.
#   Inside the code-signed, notarized app; pip-installing into it breaks the
#   signature seal and Gatekeeper then rejects the app ("a sealed resource is
#   missing or invalid"). Reinstalling the app genuinely replaces it.
# * ``runtime-override`` — ``~/Library/Application Support/Rapid/
#   runtime-override/rapid-mlx/``, written by the bootstrapper on first launch
#   of the slim DMG. It lives OUTSIDE the app bundle and deliberately "survives
#   desktop upgrades" (``ServerLocator.swift``), and the bootstrapper
#   short-circuits its download while the cache is present
#   (``build-bootstrapper-dmg.sh``). So "reinstall the .app" is actively wrong
#   here — it typically changes nothing.
#
#   There is no in-app "repair the runtime" action to point at, and no
#   automatic re-download either. Settings → check for updates hands off to
#   Sparkle, which updates the *app* bundle, and ``UpdateChecker`` explicitly
#   does not act on the manifest's ``sidecar_*`` fields. The bootstrapper that
#   originally populated this slot is not part of the source tree any more, and
#   the release workflow builds only the full DMG. So "remove it and relaunch"
#   is NOT self-repairing on its own: with no bundled sidecar the desktop just
#   lands on the missing-runtime overlay, whose only actions are Recheck and an
#   app-update download.
#
#   What does work today, in this order: install the current
#   Rapid-MLX Desktop.app — its DMG ships a sidecar at
#   ``Contents/Resources/rapid-mlx/`` (``build.sh``) — and only then remove the
#   override, so ``ServerLocator.find()`` resolves the bundled slot. Doing it
#   the other way round leaves a slim install stranded. Note that reinstalling
#   alone is not enough when the override's VERSION is equal or newer: it keeps
#   winning over the bundled copy (``shouldPreferBundled``), which is exactly
#   why the removal step is required.
_EMBEDDED_REPAIR_HINT = (
    "reinstall Rapid-MLX Desktop.app — the bundled sidecar's Python "
    "environment is code-signed and must not be pip-installed into"
)
_RUNTIME_OVERRIDE_REPAIR_HINT_TEMPLATE = (
    "this runtime at {root} lives outside the app bundle and no app update "
    "replaces it — install the current Rapid-MLX Desktop.app (its DMG ships a "
    "sidecar), then remove {root} and relaunch so the bundled sidecar is used"
)
# First imports after installs that do not precompile bytecode can be slow,
# especially while loading fresh native libraries. Allow cold probes to finish
# while reserving time for the later diagnostics; warm probes return immediately.
_DOCTOR_BUDGET_S = 60.0
_DOCTOR_FOLLOWUP_RESERVE_S = 5.0
_DOCTOR_DEEP_BUDGET_S = 150.0
_IMPORT_PROBE_TIMEOUT_S = 45.0
_DEEP_IMPORT_PROBE_TIMEOUT_S = 120.0
# Leave enough scheduling-budget headroom for subprocess timeout cleanup, report
# assembly, and CLI rendering.  ``subprocess.run(timeout=...)`` only starts
# terminating the child at its timeout and can return a few milliseconds
# later; consuming the full target budget inside probes would leave no room
# for rendering and cleanup.
_DOCTOR_COMPLETION_HEADROOM_S = 0.1
_DOCTOR_DEADLINE: float | None = None
_DOCTOR_DEEP_MODE = False
_DOCTOR_RUN_LOCK = threading.Lock()
_RUNTIME_CONTEXTS: dict[Path, tuple[Path, dict[str, str]]] = {}
_RUNTIME_DISTRIBUTION_CACHE: dict[Path, bool] = {}
_TRUSTED_SYS_PATH_ROOTS: tuple[Path, ...] = ()
_SELECTED_RUNTIME: Path | None = None
_SELECTED_SERVER_RUNTIME = False
_RUNTIME_SELECTION_DONE = False


def _runtime_uses_context(runtime: Path) -> bool:
    """Whether a runtime requires its captured server context for probing."""
    return runtime != Path(sys.executable).absolute() or runtime in _RUNTIME_CONTEXTS


def _runtime_has_rapid_mlx_distribution(
    runtime: Path,
    cwd: Path,
    env: dict[str, str],
) -> bool:
    """Return whether *runtime* has ``rapid_mlx`` registered by a Rapid-MLX wheel.

    ``python -m rapid_mlx.cli`` is a useful process signature, but by itself it
    would also match an unrelated top-level module. This probe imports only
    packaging metadata; it never imports the server or a user's module.
    """
    cache_key = runtime.absolute()
    if cache_key in _RUNTIME_DISTRIBUTION_CACHE:
        return _RUNTIME_DISTRIBUTION_CACHE[cache_key]
    if _DOCTOR_DEADLINE is not None and time.monotonic() >= _DOCTOR_DEADLINE:
        return False
    if runtime == Path("/usr/bin/python3") and cwd != Path("/"):
        if _runtime_has_rapid_mlx_distribution(
            Path("/usr/bin/python3"),
            Path("/"),
            {"PATH": env.get("PATH", os.environ.get("PATH", "/usr/bin:/bin"))},
        ):
            return True
    try:
        result = subprocess.run(  # noqa: S603 — runtime path is validated by caller
            [
                str(runtime),
                "-I",
                "-c",
                "import importlib.metadata, json, sys; "
                "print(json.dumps(importlib.metadata.packages_distributions().get("
                "'rapid_mlx', [])))",
            ],
            capture_output=True,
            text=True,
            timeout=_bounded_timeout(3),
            cwd=str(cwd),
            env={"PATH": env.get("PATH", os.environ.get("PATH", "/usr/bin:/bin"))},
            check=True,
        )
        names = json.loads(result.stdout)
        installed = isinstance(names, list) and bool(
            {str(name).lower().replace("_", "-") for name in names}
            & {"rapid-mlx", "vllm-mlx"}
        )
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError):
        installed = False
    _RUNTIME_DISTRIBUTION_CACHE[cache_key] = installed
    return installed


def _runtime_environment(
    exe: Path,
    prefix: Path | None = None,
    base_prefix: Path | None = None,
) -> str:
    if _bundled_sidecar_root(exe) is not None:
        return "desktop sidecar"
    home = Path.home()
    application_bin = home / ".rapid-mlx" / "bin"
    runtime_root = (home / ".rapid-mlx-python").resolve()
    if (
        exe in {application_bin / "python", application_bin / "python3"}
        or exe.parent == application_bin
    ):
        return "Rapid-MLX application environment"
    effective_prefix = prefix if prefix is not None else Path(sys.prefix).resolve()
    effective_base_prefix = Path(
        str(base_prefix or getattr(sys, "base_prefix", "") or sys.prefix)
    ).resolve()
    if exe == runtime_root / "bin" / "python3" or effective_prefix == runtime_root:
        return "Rapid-MLX runtime environment"
    project = Path(__file__).resolve().parents[2]
    if (project / "pyproject.toml").is_file() and project in exe.parents:
        return "developer installation"
    if effective_prefix != effective_base_prefix:
        return "virtual environment"
    return "system environment"


def _module_available(
    module: str,
    runtime: Path | None = None,
    *,
    real_import: bool = False,
) -> bool:
    """Return whether *module* is discoverable, without importing it."""
    if runtime is not None and _runtime_uses_context(runtime):
        probe = _probe_runtime(
            runtime,
            _bundled_sidecar_root(runtime),
        )
        if not probe:
            return False
        return _runtime_module_importable(
            runtime,
            module,
            _bundled_sidecar_root(runtime),
        )
    try:
        if real_import:
            if not _module_origin_is_trusted(module):
                return False
            trusted_roots = _TRUSTED_SYS_PATH_ROOTS
            if module == "rapid_mlx":
                source_root = _editable_rapid_mlx_source_root()
                if source_root is not None:
                    trusted_roots = (*trusted_roots, source_root)
            return _runtime_module_importable(
                Path(sys.executable).absolute(),
                "PIL.Image" if module == "PIL" else module,
                None,
                trusted_roots=trusted_roots,
                exercise=module == "PIL",
            )
        return _iu.find_spec(module) is not None
    except (ImportError, AttributeError, ValueError):
        return False
    except (Exception, SystemExit):
        return False


def _editable_rapid_mlx_source_root() -> Path | None:
    """Authenticate this checkout against editable metadata in trusted roots."""
    try:
        # Search only installed metadata, never cwd/PYTHONPATH dist-info.
        distribution = next(
            iter(
                _im.Distribution.discover(
                    name="rapid-mlx",
                    path=[str(root) for root in _TRUSTED_SYS_PATH_ROOTS],
                )
            ),
            None,
        )
        if distribution is None:
            return None
        direct = json.loads(distribution.read_text("direct_url.json") or "null")
        if not isinstance(direct, dict):
            return None
        info = direct.get("dir_info")
        if not isinstance(info, dict) or info.get("editable") is not True:
            return None
        url = urllib.parse.urlsplit(direct["url"])
        if (
            url.scheme != "file"
            or url.netloc not in {"", "localhost"}
            or url.query
            or url.fragment
        ):
            return None
        source_root = Path(urllib.parse.unquote(url.path))
        if not source_root.is_absolute():
            return None
        source_root = source_root.resolve()
        expected_init = source_root / "rapid_mlx" / "__init__.py"
        package_root = Path(__file__).resolve().parents[1]
        spec = _iu.find_spec("rapid_mlx")
        if (
            source_root != package_root.parent
            or not expected_init.is_file()
            or spec is None
            or not spec.origin
            or Path(spec.origin).resolve() != expected_init.resolve()
        ):
            return None
        return source_root
    except (OSError, ValueError, TypeError, KeyError, ImportError):
        return None


def _module_origin_is_trusted(module: str) -> bool:
    """Reject shadow modules outside the active runtime/package roots."""
    try:
        spec = _iu.find_spec(module)
        if spec is None:
            return False
        locations: list[Path] = []
        if spec.origin:
            locations.append(Path(spec.origin).parent)
        locations.extend(
            Path(location) for location in spec.submodule_search_locations or []
        )
        trusted_roots = set(_TRUSTED_SYS_PATH_ROOTS)
        sidecar_root = _bundled_sidecar_root()
        if sidecar_root is not None:
            trusted_roots.add(sidecar_root.resolve())
        rapid_mlx_source = Path(__file__).resolve().parents[1]
        trusted_roots.add(rapid_mlx_source)
        return any(
            location.resolve().is_relative_to(trusted_root)
            for location in locations
            for trusted_root in trusted_roots
        )
    except (OSError, ValueError, ImportError):
        return False


def _trusted_sys_path_roots() -> set[Path]:
    """Return safe active roots from which local real imports may execute."""
    unsafe_roots: set[Path] = set()
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry:
            unsafe_roots.add(Path(entry).expanduser().resolve())
    unsafe_roots.add(Path.cwd().resolve())

    # A source checkout is intentionally untrusted: importing dependencies
    # from beside the checkout would let a shadow module make ``doctor``
    # report a healthy runtime.  In an installed wheel, however,
    # ``parents[2]`` is the virtualenv's *site-packages* directory itself.
    # Treat that directory as a source root only when it has the repository
    # shape, otherwise every legitimate wheel dependency is rejected before
    # the isolated import probe can verify it (#3320).
    package_root = Path(__file__).resolve().parents[1]
    source_root = package_root.parent
    if (source_root / "pyproject.toml").is_file() and (
        source_root / "rapid_mlx"
    ).resolve() == package_root:
        unsafe_roots.add(source_root)

    trusted_roots: set[Path] = set()
    for entry in sys.path:
        if not entry:
            continue
        candidate = Path(entry).expanduser()
        if not candidate.is_absolute():
            continue
        resolved = candidate.resolve()
        if resolved in unsafe_roots:
            continue
        trusted_roots.add(resolved)
    return trusted_roots


_TRUSTED_SYS_PATH_ROOTS = tuple(_trusted_sys_path_roots())


def _is_diagnostic_python_override(candidate: Path) -> bool:
    """Accept an explicit Python path; runtime probing reports real failures."""
    if not candidate.is_file() or not candidate.name.lower().startswith("python"):
        return False
    return True


def _filesystem_runtime_has_rapid_mlx_distribution(runtime: Path) -> bool:
    """Validate a runtime's Rapid-MLX install without executing it."""
    runtime = runtime.absolute()
    if _bundled_sidecar_root(runtime) is not None:
        return True
    for parent in (runtime.parent, *runtime.parents):
        candidates = [
            *parent.glob("lib/python3.*/site-packages"),
            *parent.glob("lib/python3/dist-packages"),
            *parent.glob("lib/site-packages"),
            *parent.glob("site-packages"),
        ]
        for site_root in candidates:
            package_root = site_root / "rapid_mlx"
            if not (package_root / "cli.py").is_file():
                continue
            if any(site_root.glob("rapid_mlx-*.dist-info")):
                return True
    return False


def _is_trusted_runtime_executable(runtime: Path) -> bool:
    """Authenticate a candidate before doctor executes any probe."""
    return _filesystem_runtime_has_rapid_mlx_distribution(runtime)


def _runtime_python_path() -> Path:
    """Return the authoritative Python executable for runtime checks.

    A running Rapid-MLX server wins because its interpreter defines the
    production dependency set. An explicit override covers a stopped server;
    the CLI interpreter is the fallback for the common single-runtime setup.
    """
    global _SELECTED_SERVER_RUNTIME
    _SELECTED_SERVER_RUNTIME = False
    try:
        import psutil

        def _is_installed_rapid_mlx_entrypoint(entry: Path) -> bool:
            if not entry.is_file():
                return False
            try:
                content = entry.read_bytes()[:8192].decode(errors="ignore")
            except OSError:
                return False
            imported_names = re.findall(
                r"^from\s+rapid_mlx\.cli\s+import\s+([^#\n]+)$",
                content,
                re.M,
            )
            imported = {
                name.strip()
                for part in imported_names
                for name in part.split(",")
                if name.strip()
            }
            return bool(
                imported
                and imported <= {"main", "cli_entrypoint"}
                and re.search(
                    r"^[ \t]*(?:(?:main|cli_entrypoint)\(\)|"
                    r"sys\.exit\((?:main|cli_entrypoint)\(\)\))[ \t]*$",
                    content,
                    re.M,
                )
            )

        def _is_installed_rapid_mlx_module(entry: Path) -> bool:
            package_root = entry.parent
            site_root = package_root.parent
            try:
                content = (
                    package_root.joinpath("cli.py")
                    .read_bytes()[:8192]
                    .decode(errors="ignore")
                )
            except OSError:
                return False
            return (
                package_root.joinpath("__init__.py").is_file()
                and "from rapid_mlx." in content
                and any(site_root.glob("rapid_mlx-*.dist-info"))
            )

        def _python_sibling(entry: Path) -> Path | None:
            for name in ("python3.12", "python3", "python"):
                candidate = entry.with_name(name)
                if candidate.is_file():
                    return candidate.absolute()
            return None

        def _python_from_entrypoint(entry: Path, process: Any) -> Path | None:
            try:
                lines = entry.read_text(encoding="utf-8").splitlines()
                first_line = lines[0]
            except (OSError, UnicodeDecodeError, IndexError):
                return None
            interpreter_path = launcher_interpreter(
                first_line, lines[1] if len(lines) > 1 else ""
            )
            if interpreter_path and Path(interpreter_path).name.startswith("env"):
                process_exe = Path(process.exe()).absolute()
                if process_exe.is_file() and process_exe.name.lower().startswith(
                    "python"
                ):
                    return process_exe
                return _python_sibling(entry)
            if interpreter_path:
                interpreter = Path(interpreter_path).absolute()
                if interpreter.is_file() and interpreter.name.lower().startswith(
                    "python"
                ):
                    return interpreter
            return _python_sibling(entry)

        def _python_from_module_command(
            command: list[str], context_env: dict[str, str]
        ) -> Path | None:
            interpreter = Path(command[0])
            if not interpreter.is_absolute():
                found = shutil.which(command[0], path=context_env.get("PATH", ""))
                if found is None:
                    return None
                interpreter = Path(found)
            return interpreter.absolute()

        def _module_command_entry(command: list[str]) -> str | None:
            value_options = {"-X", "-W", "--check-hash-based-pycs"}
            index = 1
            while index < len(command):
                argument = command[index]
                if argument == "-m":
                    return command[index + 1] if index + 1 < len(command) else None
                if argument in value_options:
                    index += 2
                    continue
                if argument.startswith("-"):
                    index += 1
                    continue
                return None
            return None

        def _runtime_candidate(cmdline: list[str], process: Any) -> Path | None:
            if hasattr(os, "getuid") and hasattr(process, "uids"):
                try:
                    if process.uids().real != os.getuid():
                        return None
                except Exception:
                    return None
            try:
                context_env = {
                    str(key): str(value) for key, value in process.environ().items()
                }
                context_cwd = Path(process.cwd()).resolve()
            except Exception:
                return None
            from rapid_mlx.serve_process import serve_subcommand_index

            serve_index = serve_subcommand_index(cmdline)
            # Doctor additionally accepts a verified installed cli.py file;
            # unlike discovery this selects an interpreter, not a server PID.
            if serve_index is None:
                if not (
                    len(cmdline) >= 3
                    and cmdline[2] == "serve"
                    and Path(cmdline[1]).name == "cli.py"
                    and Path(cmdline[1]).parent.name == "rapid_mlx"
                    and _is_installed_rapid_mlx_module(Path(cmdline[1]))
                ):
                    return None
                serve_index = 2
            command = cmdline[:serve_index]
            while command[-1] in {
                "--no-banner",
                "--no-telemetry",
                "--disable-version-check",
            }:
                command = command[:-1]
            entry_argument = command[-1]
            entry = Path(entry_argument)
            module_entry = _module_command_entry(command)
            if module_entry is not None:
                entry_argument = module_entry
                entry = Path(module_entry)
            if entry.name == "rapid-mlx" and not entry.is_absolute():
                if "/" in entry_argument:
                    entry = context_cwd / entry
                else:
                    found = shutil.which(
                        entry_argument, path=context_env.get("PATH", "")
                    )
                    if found is None:
                        return None
                    entry = Path(found)
            if entry.name == "rapid-mlx":
                if not _is_installed_rapid_mlx_entrypoint(entry):
                    return None
                candidate = _python_from_entrypoint(entry, process)
            elif (module_entry is not None and entry.name == "rapid_mlx.cli") or (
                len(command) >= 2
                and entry.name == "cli.py"
                and entry.parent.name == "rapid_mlx"
                and _is_installed_rapid_mlx_module(entry)
            ):
                candidate = _python_from_module_command(command, context_env)
            else:
                return None
            if candidate is None:
                candidate = Path(process.exe()).absolute()
            if (
                not candidate.is_absolute()
                or not candidate.is_file()
                or not candidate.name.lower().startswith("python")
                or not (
                    _is_trusted_runtime_executable(candidate)
                    or _runtime_has_rapid_mlx_distribution(
                        candidate,
                        context_cwd,
                        context_env,
                    )
                )
            ):
                return None
            return candidate

        candidates: list[tuple[float, Path, Path, dict[str, str]]] = []
        for process in psutil.process_iter(["pid", "cmdline", "create_time"]):
            try:
                if (
                    _DOCTOR_DEADLINE is not None
                    and time.monotonic() >= _DOCTOR_DEADLINE
                ):
                    break
                cmdline = process.info.get("cmdline") or []
                if process.info["pid"] == os.getpid():
                    continue
                candidate = _runtime_candidate(cmdline, process)
                if candidate is None:
                    continue
                context_env = {
                    str(key): str(value) for key, value in process.environ().items()
                }
                context_cwd = Path(process.cwd()).resolve()
                candidates.append(
                    (
                        float(process.info["create_time"]),
                        candidate,
                        context_cwd,
                        context_env,
                    )
                )
            except (
                psutil.NoSuchProcess,
                psutil.AccessDenied,
                psutil.ZombieProcess,
                OSError,
                TypeError,
            ):
                continue
        if candidates:
            _created, selected, selected_cwd, selected_env = max(
                candidates, key=lambda item: item[0]
            )
            _RUNTIME_CONTEXTS[selected] = (selected_cwd, selected_env)
            _SELECTED_SERVER_RUNTIME = True
            return selected
    except (Exception, SystemExit):
        pass

    override = os.environ.get("RAPID_MLX_RUNTIME_PYTHON", "").strip()
    if override:
        candidate = Path(override).expanduser()
        if _is_diagnostic_python_override(candidate):
            return candidate.absolute()

    return Path(sys.executable).absolute()


def _selected_runtime() -> tuple[Path, bool]:
    """Return ``(runtime, selected_from_running_server)`` for this invocation."""
    global _SELECTED_RUNTIME, _RUNTIME_SELECTION_DONE
    if not _RUNTIME_SELECTION_DONE:
        _SELECTED_RUNTIME = _runtime_python_path()
        _RUNTIME_SELECTION_DONE = True
    selected_runtime = _SELECTED_RUNTIME
    if selected_runtime is None:
        selected_runtime = _runtime_python_path()
        _SELECTED_RUNTIME = selected_runtime
    return selected_runtime, _SELECTED_SERVER_RUNTIME


_PROBE_SCRIPT = """\
import importlib
import importlib.util
import importlib.metadata
import json
import sys
from pathlib import Path

probe_paths = json.loads(sys.argv[2])
trusted_roots = [root for root in probe_paths["trusted"] if root]
trusted_metadata_roots = list(trusted_roots)
for site_root in trusted_roots:
    sys.path.insert(0, site_root)
trusted_metadata_roots.extend(sys.path)
module_trusted_roots = [*trusted_roots, *sys.path]
for site_root in reversed(probe_paths["context"]):
    sys.path.insert(0, site_root)
context_metadata_roots = [root for root in probe_paths["context"] if root]
trusted_roots = [
    str(Path(root).resolve()) for root in module_trusted_roots
]

def _path_is_trusted(path):
    resolved = Path(path).resolve()
    return any(resolved == Path(root) or resolved.is_relative_to(root) for root in trusted_roots)

def _module_path_is_trusted(spec):
    locations = []
    if spec.origin:
        locations.append(str(Path(spec.origin).parent))
    if spec.submodule_search_locations:
        locations.extend(spec.submodule_search_locations)
    return any(_path_is_trusted(location) for location in locations)

distributions = json.loads(sys.argv[1])

def distribution_version(name, module_path):
    for metadata_roots in (trusted_metadata_roots, context_metadata_roots):
        for distribution in importlib.metadata.distributions(path=metadata_roots):
            dist_name = (distribution.metadata.get("Name") or "").lower()
            if dist_name != name.lower() or not _distribution_owns_module(
                distribution, module_path
            ):
                continue
            return distribution.version
    return None

def _distribution_owns_module(distribution, module_path):
    if module_path is None:
        return False
    module_path = Path(module_path).resolve()
    owned_paths = [module_path]
    if module_path.name == "__init__.py":
        owned_paths.append(module_path.parent)
    # RECORD is attacker-controlled when the dist-info comes from an
    # untrusted root: ``locate_file`` joins entries verbatim, so absolute
    # entries (and "../" entries that escape the dist-info's install
    # root) could otherwise claim a module in a DIFFERENT root — e.g. a
    # context dist-info asserting ownership of the trusted sidecar's
    # namespace portion (adversarial review round 2 on #3266). Entries
    # that stay inside their own install root are matched as before;
    # out-of-root entries (legitimately: console scripts like
    # ../../../bin/foo) are simply not eligible for ownership.
    try:
        dist_root = Path(distribution.locate_file("")).resolve()
    except (Exception, SystemExit):
        dist_root = None
    for installed_file in distribution.files or []:
        try:
            entry = Path(installed_file)
            if entry.is_absolute():
                continue
            installed_path = Path(distribution.locate_file(entry)).resolve()
            if dist_root is not None and not installed_path.is_relative_to(
                dist_root
            ):
                continue
        except (Exception, SystemExit):
            continue
        for owned_path in owned_paths:
            if installed_path == owned_path or installed_path.is_relative_to(
                owned_path
            ):
                return True
    return False

packages = {}
for distribution, module_name in distributions.items():
    version = None
    discoverable = False
    spec = None
    try:
        spec = importlib.util.find_spec(module_name)
        # Namespace packages (mlx is one) have ``origin is None`` but a
        # real ``submodule_search_locations`` directory. Ownership
        # matching needs an existing path, so fall back to the package
        # directory — otherwise a perfectly readable distribution
        # (mlx 0.32.2) was reported as "version metadata unavailable"
        # (0.13.4 dogfood P2).
        # Anchor on the first portion that is ITSELF trusted, not portion
        # [0]: namespace portions merge across sys.path, context roots sit
        # at sys.path[0], and ``_module_path_is_trusted`` is any-portion —
        # so anchoring blindly on portion [0] let a shadow dist-info in an
        # untrusted server-context directory claim a spoofed version while
        # trusted_origin still reported True (adversarial security review
        # #3266). No trusted portion → no anchor → version stays None
        # (fail-closed), matching the pre-fallback behavior.
        probe_path = spec.origin if spec is not None else None
        if (
            probe_path is None
            and spec is not None
            and spec.submodule_search_locations
        ):
            probe_path = next(
                (
                    location
                    for location in spec.submodule_search_locations
                    if _path_is_trusted(location)
                ),
                None,
            )
        version = None if spec is None else distribution_version(
            distribution,
            probe_path,
        )
    except importlib.metadata.PackageNotFoundError:
        version = None
    except (Exception, SystemExit):
        version = None
    discoverable = spec is not None
    try:
        trusted_origin = spec is not None and _module_path_is_trusted(spec)
    except (Exception, SystemExit):
        spec = None
        discoverable = False
        trusted_origin = False
    packages[distribution] = {
        "importable": None,
        "discoverable": discoverable,
        "trusted_origin": trusted_origin,
        "module": module_name,
        "version": version,
    }
print(json.dumps({
    "executable": sys.executable,
    "base_prefix": sys.base_prefix,
    "packages": packages,
    "path": sys.path,
    "prefix": sys.prefix,
}))
"""

_RUNTIME_PACKAGES: dict[str, str] = dict(_DISTRIBUTION_MODULES)
for _audio_dist, _audio_module in (*_AUDIO_IMPORTS, *_AUDIO_DESKTOP_IMPORTS):
    _RUNTIME_PACKAGES.setdefault(_audio_dist, _audio_module)
_RUNTIME_PROBE_CACHE: dict[
    tuple[Path, Path | None, tuple[Path, ...]], dict[str, object] | None
] = {}
_RUNTIME_PROBE_TIMEOUTS: set[tuple[Path, Path | None, tuple[Path, ...]]] = set()
_PROBE_RESULT_PREFIX = "__RAPID_MLX_IMPORT_RESULT__"
_RUNTIME_IMPORT_SCRIPT = """\
import importlib
import importlib.util
import json
import sys
from pathlib import Path

_PROBE_SENTINEL = "__RAPID_MLX_IMPORT_RESULT__"
module_name = sys.argv[1]
probe_paths = json.loads(sys.argv[2])
exercise = module_name == "PIL.Image"
trusted_roots = [root for root in probe_paths["trusted"] if root]
trusted_roots = [str(Path(root).resolve()) for root in [*trusted_roots, *sys.path]]
for root in reversed(trusted_roots):
    sys.path.insert(0, root)

def _path_is_trusted(path):
    resolved = Path(path).resolve()
    return any(
        resolved == Path(root) or resolved.is_relative_to(root)
        for root in trusted_roots
    )

def _module_path_is_trusted(spec):
    locations = []
    if spec.origin:
        locations.append(str(Path(spec.origin).parent))
    if spec.submodule_search_locations:
        locations.extend(spec.submodule_search_locations)
    return any(_path_is_trusted(location) for location in locations)

def _emit_import_result(payload):
    print(_PROBE_SENTINEL + json.dumps(payload))

spec = importlib.util.find_spec(module_name)
if spec is None or not _module_path_is_trusted(spec):
    _emit_import_result({"importable": False, "trusted_origin": False})
else:
    if exercise:
        try:
            import PIL.Image as Image

            Image.new("RGB", (1, 1))
        except (Exception, SystemExit):
            _emit_import_result({"importable": False, "trusted_origin": True})
            sys.exit(0)
        _emit_import_result({"importable": True, "trusted_origin": True})
    else:
        try:
            importlib.import_module(module_name)
        except (Exception, SystemExit):
            _emit_import_result({"importable": False, "trusted_origin": True})
            sys.exit(0)
        _emit_import_result({"importable": True, "trusted_origin": True})
"""
_RUNTIME_IMPORT_CACHE: dict[
    tuple[Path, str, str, bool, bool, tuple[str, ...]],
    bool,
] = {}
_RUNTIME_IMPORT_OUTCOMES: dict[
    tuple[Path, str, str, bool, bool, tuple[str, ...]],
    _ImportProbeOutcome,
] = {}
_RUNTIME_IMPORT_TIMEOUTS: set[tuple[Path, str, str, bool, bool, tuple[str, ...]]] = (
    set()
)


def _bounded_timeout(default_s: float) -> float:
    """Return a positive timeout that never meaningfully exceeds the budget."""
    if _DOCTOR_DEADLINE is None:
        return default_s
    return max(0.001, min(default_s, _DOCTOR_DEADLINE - time.monotonic()))


def _import_probe_cache_key(
    runtime: Path,
    module: str,
    sidecar_root: Path | None,
    *,
    trusted_roots: tuple[Path, ...] = (),
    exercise: bool = False,
    isolated: bool = True,
) -> tuple[Path, str, str, bool, bool, tuple[str, ...]]:
    return (
        runtime,
        module,
        str(sidecar_root.resolve()) if sidecar_root else "",
        exercise,
        isolated,
        tuple(sorted(str(root.resolve()) for root in trusted_roots)),
    )


def _import_probe_was_interrupted(
    runtime: Path,
    module: str,
    sidecar_root: Path | None,
    *,
    trusted_roots: tuple[Path, ...] = (),
    exercise: bool = False,
    isolated: bool = True,
) -> bool:
    cache_key = _import_probe_cache_key(
        runtime,
        module,
        sidecar_root,
        trusted_roots=trusted_roots,
        exercise=exercise,
        isolated=isolated,
    )
    return cache_key in _RUNTIME_IMPORT_TIMEOUTS


def _import_probe_outcome(
    runtime: Path,
    module: str,
    sidecar_root: Path | None,
    *,
    trusted_roots: tuple[Path, ...] = (),
    exercise: bool = False,
    isolated: bool = True,
) -> _ImportProbeOutcome | None:
    cache_key = _import_probe_cache_key(
        runtime,
        module,
        sidecar_root,
        trusted_roots=trusted_roots,
        exercise=exercise,
        isolated=isolated,
    )
    outcome = _RUNTIME_IMPORT_OUTCOMES.get(cache_key)
    if outcome is None and cache_key in _RUNTIME_IMPORT_TIMEOUTS:
        return _ImportProbeOutcome.TIMED_OUT
    if outcome is None and not trusted_roots:
        # Local-runtime callers add the trusted sys.path roots internally.
        # Sections should not need to reconstruct that private cache-key
        # detail merely to classify the probe result.
        prefix = cache_key[:5]
        for recorded_key, recorded_outcome in reversed(
            _RUNTIME_IMPORT_OUTCOMES.items()
        ):
            if recorded_key[:5] == prefix:
                return recorded_outcome
    return outcome


def _runtime_import_command(runtime: Path, module: str) -> str:
    statement = f"import {module}"
    return f"{shlex.quote(str(runtime))} -I -c {shlex.quote(statement)}"


def _add_inconclusive_import(
    section: Section,
    *,
    label: str,
    version: str | None,
    runtime: Path,
    module: str,
    sidecar_root: Path | None,
    exercise: bool = False,
    timeout_status: CheckStatus = CheckStatus.WARN,
) -> bool:
    """Render an inconclusive import without claiming a confirmed failure."""
    outcome = _import_probe_outcome(
        runtime,
        module,
        sidecar_root,
        exercise=exercise,
    )
    interrupted = (
        _import_probe_was_interrupted(
            runtime,
            module,
            sidecar_root,
            exercise=True,
        )
        if exercise
        else _import_probe_was_interrupted(runtime, module, sidecar_root)
    )
    if outcome is None and interrupted:
        outcome = _ImportProbeOutcome.TIMED_OUT
    if outcome not in {
        _ImportProbeOutcome.TIMED_OUT,
        _ImportProbeOutcome.UNVERIFIED,
    }:
        return False
    reason = (
        "timed out" if outcome is _ImportProbeOutcome.TIMED_OUT else "did not complete"
    )
    version_text = f" {version}" if version else ""
    verify = _runtime_import_command(runtime, module)
    retry = (
        "rerun `rapid-mlx doctor --deep` to allow cold optional imports more time"
        if outcome is _ImportProbeOutcome.TIMED_OUT and not _DOCTOR_DEEP_MODE
        else f"verify with `{verify}`"
    )
    section.add(
        f"{label}{version_text} importability unknown — doctor probe {reason}",
        timeout_status
        if outcome is _ImportProbeOutcome.TIMED_OUT
        else CheckStatus.WARN,
        detail=(
            f"distribution={label} module={module} outcome={outcome.value}; "
            f"{retry}; "
            "this result does not indicate that reinstall or rollback is needed"
        ),
    )
    return True


def _probe_package(
    probe: dict[str, object],
    distribution: str,
) -> dict[str, object] | None:
    packages = probe.get("packages")
    if not isinstance(packages, dict):
        return None
    package = packages.get(distribution)
    if not isinstance(package, dict):
        return None
    return cast("dict[str, object]", package)


def _probe_package_by_module(
    probe: dict[str, object],
    module: str,
) -> dict[str, object] | None:
    packages = probe.get("packages")
    if not isinstance(packages, dict):
        return None
    for package in packages.values():
        if isinstance(package, dict) and package.get("module") == module:
            return cast("dict[str, object]", package)
    return None


def _runtime_module_importable(
    runtime: Path,
    module: str,
    sidecar_root: Path | None,
    *,
    trusted_roots: tuple[Path, ...] = (),
    exercise: bool = False,
    isolated: bool = True,
) -> bool:
    """Import one trusted module in *runtime*, independently of other probes."""
    cache_key = _import_probe_cache_key(
        runtime,
        module,
        sidecar_root,
        trusted_roots=trusted_roots,
        exercise=exercise,
        isolated=isolated,
    )
    if cache_key in _RUNTIME_IMPORT_CACHE:
        _RUNTIME_IMPORT_OUTCOMES.setdefault(
            cache_key,
            _ImportProbeOutcome.VERIFIED
            if _RUNTIME_IMPORT_CACHE[cache_key]
            else _ImportProbeOutcome.UNVERIFIED,
        )
        return _RUNTIME_IMPORT_CACHE[cache_key]
    _RUNTIME_IMPORT_TIMEOUTS.discard(cache_key)
    _RUNTIME_IMPORT_OUTCOMES.pop(cache_key, None)
    if _DOCTOR_DEADLINE is not None and time.monotonic() >= _DOCTOR_DEADLINE:
        _RUNTIME_IMPORT_CACHE[cache_key] = False
        _RUNTIME_IMPORT_TIMEOUTS.add(cache_key)
        _RUNTIME_IMPORT_OUTCOMES[cache_key] = _ImportProbeOutcome.TIMED_OUT
        return False
    importable = False
    try:
        command = [str(runtime)]
        if isolated:
            command.append("-I")
        command.extend(
            [
                "-c",
                _RUNTIME_IMPORT_SCRIPT,
                "PIL.Image" if exercise else module,
                json.dumps(
                    {
                        "trusted": [str(sidecar_root / "site-packages")]
                        if sidecar_root
                        else [str(root) for root in trusted_roots],
                    }
                ),
            ]
        )
        result = subprocess.run(  # noqa: S603 — runtime path is caller-validated
            command,
            capture_output=True,
            text=True,
            timeout=_bounded_timeout(
                _DEEP_IMPORT_PROBE_TIMEOUT_S
                if _DOCTOR_DEEP_MODE
                else _IMPORT_PROBE_TIMEOUT_S
            ),
            env={
                "HOME": os.environ.get("HOME", str(Path.home())),
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            },
            cwd="/",
            check=True,
        )
        probe_lines = [
            line
            for line in result.stdout.splitlines()
            if line.startswith(_PROBE_RESULT_PREFIX)
        ]
        if not probe_lines:
            importable = False
            _RUNTIME_IMPORT_CACHE[cache_key] = importable
            _RUNTIME_IMPORT_OUTCOMES[cache_key] = _ImportProbeOutcome.UNVERIFIED
            return importable
        result_json = json.loads(probe_lines[-1].removeprefix(_PROBE_RESULT_PREFIX))
        if not isinstance(result_json, dict):
            importable = False
            _RUNTIME_IMPORT_OUTCOMES[cache_key] = _ImportProbeOutcome.UNVERIFIED
        else:
            importable = bool(result_json.get("importable"))
            _RUNTIME_IMPORT_OUTCOMES[cache_key] = (
                _ImportProbeOutcome.VERIFIED
                if importable
                else _ImportProbeOutcome.BROKEN
            )
    except subprocess.TimeoutExpired:
        importable = False
        _RUNTIME_IMPORT_TIMEOUTS.add(cache_key)
        _RUNTIME_IMPORT_OUTCOMES[cache_key] = _ImportProbeOutcome.TIMED_OUT
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        importable = False
        _RUNTIME_IMPORT_OUTCOMES[cache_key] = _ImportProbeOutcome.UNVERIFIED
    _RUNTIME_IMPORT_CACHE[cache_key] = importable
    return importable


def _probe_runtime(
    runtime: Path,
    sidecar_root: Path | None = None,
) -> dict[str, object] | None:
    """Inspect one interpreter without importing the server runtime."""
    sanitized_context = tuple(_server_import_paths(runtime))
    cache_key = (
        runtime,
        sidecar_root.resolve() if sidecar_root else None,
        sanitized_context,
    )
    cache = _RUNTIME_PROBE_CACHE
    if cache_key in cache:
        return cache[cache_key]
    _RUNTIME_PROBE_TIMEOUTS.discard(cache_key)
    try:
        if _DOCTOR_DEADLINE is not None and time.monotonic() >= _DOCTOR_DEADLINE:
            cache[cache_key] = None
            _RUNTIME_PROBE_TIMEOUTS.add(cache_key)
            return None
        env = {
            "HOME": os.environ.get("HOME", str(Path.home())),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        }
        result = subprocess.run(  # noqa: S603 — runtime path is resolved above
            [
                str(runtime),
                "-I",
                "-c",
                _PROBE_SCRIPT,
                json.dumps(_RUNTIME_PACKAGES),
                json.dumps(
                    {
                        "trusted": [str(sidecar_root / "site-packages")]
                        if sidecar_root
                        else [],
                        "context": [
                            str(path) for path in _server_import_paths(runtime)
                        ],
                    }
                ),
            ],
            capture_output=True,
            text=True,
            timeout=_bounded_timeout(20),
            env=env,
            cwd="/",
            check=True,
        )
        probe: object = json.loads(result.stdout)
        if not isinstance(probe, dict):
            cache[cache_key] = None
            return None
        typed_probe = cast("dict[str, object]", probe)
        cache[cache_key] = typed_probe
        return typed_probe
    except subprocess.TimeoutExpired:
        cache[cache_key] = None
        _RUNTIME_PROBE_TIMEOUTS.add(cache_key)
        return None
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        cache[cache_key] = None
        return None


def _runtime_probe_timed_out(
    runtime: Path,
    sidecar_root: Path | None = None,
) -> bool:
    cache_key = (
        runtime,
        sidecar_root.resolve() if sidecar_root else None,
        tuple(_server_import_paths(runtime)),
    )
    return cache_key in _RUNTIME_PROBE_TIMEOUTS


def _add_runtime_probe_unavailable(
    section: Section,
    runtime: Path,
    sidecar_root: Path | None,
) -> None:
    if _runtime_probe_timed_out(runtime, sidecar_root):
        section.add(
            "Active server runtime inspection timed out — package checks skipped",
            CheckStatus.WARN,
            detail=(
                f"runtime={runtime}; rerun doctor after cold imports settle; "
                "this result does not indicate that reinstall or rollback is needed"
            ),
        )
        return
    section.add(
        "Could not inspect the active server runtime",
        CheckStatus.FAIL,
        detail=(
            f"runtime={runtime}; set RAPID_MLX_RUNTIME_PYTHON to its "
            "Python executable, ensure that interpreter is readable and "
            "runnable, then run doctor again"
        ),
    )


def _server_import_paths(runtime: Path) -> list[Path]:
    """Return sanitized server-context paths for a selected remote runtime."""
    context = _RUNTIME_CONTEXTS.get(runtime)
    if not context:
        return []
    cwd, context_env = context
    paths = [cwd]
    pythonpath = context_env.get("PYTHONPATH", "")
    paths.extend(
        (cwd / entry).resolve() for entry in pythonpath.split(os.pathsep) if entry
    )
    unique_paths: list[Path] = []
    for path in paths:
        if path.is_absolute() and path not in unique_paths:
            unique_paths.append(path)
    return unique_paths


def _bundled_sidecar_root(python: Path | None = None) -> Path | None:
    """Return the sidecar bundle root when doctor is running from a managed
    sidecar's embedded interpreter, else ``None``.

    The bundle layout produced by ``build-sidecar.sh`` is fixed, and both
    managed slots share it (``ServerLocator.swift`` resolves each through the
    same ``rapid-mlx/bin/rapid-mlx`` suffix)::

        <root>/bin/rapid-mlx        # shell shim (sidecar-shim.sh)
        <root>/python/bin/python3.12
        <root>/site-packages/

    We fingerprint that shape off ``sys.executable`` rather than trusting an
    env var: the desktop is not the only thing that spawns the sidecar (the
    user can run the shim by hand), so any env-var marker would be absent in
    exactly the cases that matter.  The shape alone is not provenance,
    though: a custom Python installation can reproduce it.  Require one of
    the two locations ``ServerLocator`` owns before changing doctor contracts.
    """
    try:
        exe = (python or Path(sys.executable)).resolve()
    except OSError:
        return None
    if len(exe.parents) < 3:
        return None
    if exe.parent.name != "bin" or exe.parents[1].name != "python":
        return None
    root = exe.parents[2]
    if not (root / "site-packages").is_dir():
        return None
    if not (root / "bin" / "rapid-mlx").exists():
        return None

    # Full DMG: <any app name>.app/Contents/Resources/rapid-mlx.  Users may
    # rename the app after installation, so the stable macOS bundle suffix is
    # the provenance signal rather than the display name.
    embedded_shape = (
        root.parent.name == "Resources"
        and root.parents[1].name == "Contents"
        and root.parents[2].suffix == ".app"
    )
    embedded = False
    if embedded_shape:
        try:
            with (root.parents[1] / "Info.plist").open("rb") as handle:
                plist = plistlib.load(handle)
        except (OSError, plistlib.InvalidFileException, ValueError, TypeError):
            plist = None
        bundle_id = plist.get("CFBundleIdentifier") if isinstance(plist, dict) else None
        # Production is exact; dogfood isolation appends a suffix so multiple
        # personas can coexist without sharing preferences.
        embedded = isinstance(bundle_id, str) and (
            bundle_id == "com.rapidmlx.rapid"
            or bundle_id.startswith("com.rapidmlx.rapid.dogfood-")
        )

    # Runtime override: ApplicationSupportLocator may root this under a
    # dogfood HOME, but the suffix below is invariant.  Match the complete
    # product-owned suffix so an arbitrary ``runtime-override/rapid-mlx``
    # directory is not enough to suppress ordinary CLI diagnostics.
    runtime_override = False
    home = os.environ.get("HOME", "").strip()
    if home:
        try:
            expected_override = (
                Path(home).expanduser().resolve()
                / "Library"
                / "Application Support"
                / "Rapid"
                / "runtime-override"
                / "rapid-mlx"
            ).resolve()
        except OSError:
            expected_override = None
        runtime_override = root == expected_override
    return root if embedded or runtime_override else None


def _sidecar_repair_hint(root: Path) -> str:
    """Pick the repair hint matching which managed slot *root* sits in.

    ``runtime-override`` is detected by its parent directory name rather than
    by a full absolute-path match against ``~/Library/Application Support`` —
    the desktop resolves Application Support through ``ApplicationSupportLocator``
    which honours an overridden ``$HOME`` (dogfood / test launches), so a
    hardcoded home-relative path would misclassify exactly those runs. Anything
    that is not the override slot is the in-bundle copy.

    The override hint embeds the resolved path because doctor already knows it
    exactly and the recovery is a manual removal — a generic "remove the cached
    runtime" would leave the user guessing at a location that moves with
    ``$HOME``.
    """
    if root.parent.name == "runtime-override":
        return _RUNTIME_OVERRIDE_REPAIR_HINT_TEMPLATE.format(root=root)
    return _EMBEDDED_REPAIR_HINT


# ---------------------------------------------------------------------------
# Section: System
# ---------------------------------------------------------------------------


def _detect_apple_silicon() -> tuple[str | None, int | None]:
    """Return (chip_brand, ram_gb) or (None, None) on non-Mac / sysctl failure.

    ``sysctl`` is a system binary that's always present on macOS; we use it
    instead of ``platform.processor()`` because the latter returns ``''`` on
    arm64 macOS in some Python builds (CPython issue #97965, present in 3.10+).
    """
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None, None
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=_bounded_timeout(2),
            check=False,
        )
        memsize = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=_bounded_timeout(2),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    brand_str = brand.stdout.strip() or None
    try:
        ram_gb: int | None = round(int(memsize.stdout.strip()) / (1024**3))
    except (TypeError, ValueError):
        ram_gb = None
    return brand_str, ram_gb


def _disk_free_gb(path: Path) -> float | None:
    try:
        usage = shutil.disk_usage(path)
        return usage.free / 1e9
    except (OSError, FileNotFoundError):
        return None


def _hf_cache_dir() -> Path:
    """Return the HuggingFace **hub** cache dir.

    Resolution order matches huggingface_hub itself:

      1. ``$HF_HUB_CACHE`` (the most specific override; some users point this
         at an external SSD while leaving ``HF_HOME`` alone).
      2. ``$HF_HOME/hub`` (the canonical sub-path under a custom HF_HOME).
      3. ``~/.cache/huggingface/hub`` (the default the hub library writes to).

    Earlier revisions returned ``~/.cache/huggingface`` (no ``hub`` suffix).
    That was wrong: real downloads land in the ``hub`` subdir, so a missing
    or unwritable hub would have been masked by a probe that checked the
    parent. Codex-review round 1 caught this; the env-var fall-through plus
    the trailing ``hub`` segment fix both problems at once.
    """
    env_hub_cache = os.environ.get("HF_HUB_CACHE")
    if env_hub_cache:
        return Path(env_hub_cache).expanduser()
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


# Wall-clock budget for the recursive HF-cache size walk. The whole doctor
# run targets 5 s and the network probe alone can spend 2 s, so
# the cache walk must finish in ~1 s on a hot FS / abort cleanly on a cold
# or network-mounted cache. Codex-review round 1 flagged the previous
# unbounded walk as a contract violation on TB-scale caches.
_CACHE_WALK_BUDGET_S = 1.5


def _dir_size_gb(path: Path, *, budget_s: float = _CACHE_WALK_BUDGET_S) -> float | None:
    """Sum file sizes under ``path``.

    Returns:
        ``None`` if the directory doesn't exist OR the walk hit the wall-clock
        budget (which is itself useful signal — "cache is too large/slow to
        size", which the caller renders as "unknown").

        Otherwise the total in GB.

    Walks with ``os.walk(..., followlinks=False)`` and sizes entries with
    ``lstat`` so snapshot symlinks do not count their shared blobs twice. The
    deadline is checked **inside** the per-file loop, not just between
    directories: HF cache's ``blobs/`` subdir is flat with thousands of
    entries, so a per-directory deadline would let a single cold-cache stat()
    storm blow past the 1.5 s budget. This version aborts on the very next file
    once the deadline expires.
    """
    import time as _time

    if not path.exists():
        return None
    deadline = _time.monotonic() + budget_s
    if _DOCTOR_DEADLINE is not None:
        deadline = min(deadline, _DOCTOR_DEADLINE)
    total = 0
    try:
        for root, _dirs, files in os.walk(path, followlinks=False):
            for f in files:
                if _time.monotonic() >= deadline:
                    # Budget exhausted mid-directory; partial total isn't
                    # useful (lower bound only). Caller renders "unknown".
                    return None
                try:
                    file_stat = os.lstat(os.path.join(root, f))
                    if stat.S_ISREG(file_stat.st_mode):
                        total += file_stat.st_size
                except OSError:
                    # Broken symlink, permission denied — skip silently;
                    # this probe is "is the cache enormous?", not "audit
                    # every file".
                    continue
            if _time.monotonic() >= deadline:
                return None
    except OSError:
        return None
    return total / 1e9


def section_system() -> Section:
    """Hardware + OS section.

    ⚠ on:
      * non-Apple-Silicon (rapid-mlx targets M-series; works elsewhere but
        with Metal-fallback caveats).
      * < 20 GB free disk (model weights are big).
      * HF cache > 100 GB (suggest ``rapid-mlx rm`` cleanup).

    ✗ on:
      * < 5 GB free disk (next download will fail).
    """
    s = Section("System")

    chip, ram_gb = _detect_apple_silicon()
    if chip:
        ram_str = f"{ram_gb} GB" if ram_gb else "unknown RAM"
        s.add(
            f"Apple Silicon ({chip}, {ram_str})",
            CheckStatus.OK,
            detail=f"chip={chip} ram_gb={ram_gb}",
        )
        if ram_gb:
            from rapid_mlx.decode_expectations import chip_name, expectation, summary
            from rapid_mlx.model_aliases import resolve_profile
            from rapid_mlx.recommendations import recommendation_tier

            for pick in recommendation_tier(ram_gb, validate_catalog=False).picks:
                s.add(
                    f"{pick.alias}: {summary(expectation(pick.alias, chip_name(chip), ram_gb, repo_id=getattr(resolve_profile(pick.alias), 'hf_path', None)))}",
                    CheckStatus.OK,
                    detail="Offline decode reference; not an environment health test",
                )
    elif platform.system() == "Darwin":
        s.add(
            "Non-Apple-Silicon Mac — MLX requires arm64",
            CheckStatus.WARN,
            detail=f"machine={platform.machine()}",
        )
    else:
        s.add(
            f"Not macOS ({platform.system()}) — MLX is Apple-only",
            CheckStatus.WARN,
            detail=f"system={platform.system()} machine={platform.machine()}",
        )

    mac_ver = platform.mac_ver()[0]
    if mac_ver:
        s.add(
            f"macOS {mac_ver} (Darwin {platform.release()})",
            CheckStatus.OK,
            detail=f"mac_ver={mac_ver} darwin={platform.release()}",
        )
    else:
        s.add(
            f"OS: {platform.system()} {platform.release()}",
            CheckStatus.OK,
            detail=f"system={platform.system()} release={platform.release()}",
        )

    free_gb = _disk_free_gb(Path.home())
    if free_gb is None:
        s.add(
            "Free disk: unknown",
            CheckStatus.WARN,
            detail="shutil.disk_usage($HOME) failed",
        )
    elif free_gb < 5:
        s.add(
            f"Free disk: {free_gb:.0f} GB (very low — next download may fail)",
            CheckStatus.FAIL,
            detail=f"free_gb={free_gb:.1f}",
        )
    elif free_gb < 20:
        s.add(
            f"Free disk: {free_gb:.0f} GB (low — large models need 20+ GB)",
            CheckStatus.WARN,
            detail=f"free_gb={free_gb:.1f}",
        )
    else:
        s.add(
            f"Free disk: {free_gb:.0f} GB",
            CheckStatus.OK,
            detail=f"free_gb={free_gb:.1f}",
        )

    cache = _hf_cache_dir()
    if not cache.exists():
        s.add(
            f"HF cache: not present ({cache})",
            CheckStatus.OK,
            detail=f"path={cache}",
        )
    else:
        cache_size_gb = _dir_size_gb(cache)
        if cache_size_gb is None:
            # Walk hit the time budget — likely a very large or network-
            # mounted cache. Don't penalise the user; just say so.
            s.add(
                f"HF cache size: too large to size in {_CACHE_WALK_BUDGET_S:.1f}s "
                "(consider `rapid-mlx rm` if unused models accumulated)",
                CheckStatus.WARN,
                detail=f"path={cache} budget_s={_CACHE_WALK_BUDGET_S}",
            )
        elif cache_size_gb > 100:
            s.add(
                f"HF cache size: {cache_size_gb:.0f} GB "
                "(consider `rapid-mlx rm` for unused models)",
                CheckStatus.WARN,
                detail=f"cache_gb={cache_size_gb:.1f} path={cache}",
            )
        else:
            s.add(
                f"HF cache size: {cache_size_gb:.1f} GB",
                CheckStatus.OK,
                detail=f"cache_gb={cache_size_gb:.1f} path={cache}",
            )

    return s


# ---------------------------------------------------------------------------
# Section: Python
# ---------------------------------------------------------------------------


def _install_location(exe: Path | None = None) -> tuple[str, Path]:
    """Classify where ``rapid-mlx`` is installed: ``uv tool``, ``pipx``,
    ``virtualenv``, ``system``. Returned label is for display; the path
    is shown in --verbose.

    The returned path is the interpreter as configured — symlinks are
    NOT dereferenced — so a virtualenv reports its own ``bin/python``
    instead of the base interpreter its symlink points at. Resolving
    first used to land the display path in Homebrew's Cellar (or a uv-
    managed CPython) while the label read ``virtualenv``, mixing two
    semantics on one line (0.13.4 dogfood P2). The label classification
    below still inspects the resolved path, because uv/pipx layouts are
    only recognizable through the real location; the base interpreter
    remains reachable via ``sys.base_prefix`` for verbose detail.
    """
    raw = exe or Path(sys.executable)
    exe = raw.resolve()
    display = raw.absolute()
    parts = exe.parts
    lower = str(exe).lower()
    # The Homebrew formula's libexec interpreter looks like a virtualenv; label
    # it Homebrew first so nobody is told to pip-install into a managed env.
    if is_homebrew_interpreter(str(display)) or is_homebrew_interpreter(str(exe)):
        return "Homebrew", display
    if "uv/tools" in lower or "/uv/tools/" in lower:
        return "uv tool", display
    if "pipx" in lower:
        return "pipx", display
    # site-packages under a venv-style structure
    if (
        sys.prefix != getattr(sys, "base_prefix", sys.prefix)
        or "VIRTUAL_ENV" in os.environ
    ):
        return "virtualenv", display
    if "Cellar" in parts or "/homebrew/" in lower:
        return "Homebrew", display
    return "system", display


def section_python() -> Section:
    s = Section("Python")

    py_ver = ".".join(str(x) for x in sys.version_info[:3])
    exe = Path(sys.executable).absolute()
    # Defensive: pyproject pins ``requires-python = ">=3.12"`` so install-
    # time pip would already have refused — but doctor should still tell the
    # user clearly if they somehow got rapid-mlx onto an older interpreter
    # (e.g. a hand-copied wheel). Ruff's UP036 flags this as dead under our
    # support matrix; that's the point of the defensive branch.
    if sys.version_info >= (3, 12):  # noqa: UP036
        s.add(
            f"Python {py_ver}",
            CheckStatus.OK,
            detail=f"executable={exe}; prefix={Path(sys.prefix).resolve()}",
        )
    else:  # pragma: no cover — only reachable on unsupported interpreters
        s.add(
            f"Python {py_ver} (rapid-mlx requires >= 3.12)",
            CheckStatus.FAIL,
            detail=f"executable={exe}; prefix={Path(sys.prefix).resolve()}",
        )

    selected_runtime, server_runtime_selected = _selected_runtime()
    server_differs = server_runtime_selected or selected_runtime != exe
    runtime_noun = (
        "Active server runtime"
        if server_runtime_selected
        else "Selected diagnostic runtime"
    )
    runtime_probe = (
        _probe_runtime(selected_runtime, _bundled_sidecar_root(selected_runtime))
        if server_differs
        else None
    )
    runtime = _runtime_environment(exe, Path(sys.prefix))
    detail = (
        f"runtime_type={runtime}; sys.executable={exe}; "
        f"sys.prefix={Path(sys.prefix).resolve()}; "
        f"relevant_sys.path={json.dumps([entry for entry in sys.path if entry])}"
    )
    if server_differs:
        if runtime_probe is not None:
            selected_exe = runtime_probe.get("executable", selected_runtime)
            selected_prefix = runtime_probe.get("prefix", selected_runtime.parent)
            selected_base_prefix = runtime_probe.get("base_prefix", selected_prefix)
            selected_path = runtime_probe.get("path", [])
            selected_kind = _runtime_environment(
                Path(str(selected_exe)),
                Path(str(selected_prefix)),
                Path(str(selected_base_prefix)),
            )
            label = (
                f"{runtime_noun} differs from the doctor CLI; "
                f"package checks use {selected_kind}"
            )
            detail += (
                f"; server_sys.executable={selected_exe}; "
                f"server_sys.prefix={selected_prefix}; "
                f"server_sys.path={json.dumps(selected_path)}"
            )
        else:
            label = (
                f"{runtime_noun} differs from the doctor CLI and could not be inspected"
            )
            detail += (
                f"; server_runtime={selected_runtime}; "
                "override=RAPID_MLX_RUNTIME_PYTHON"
            )
        s.add(label, CheckStatus.WARN, detail=detail)
    else:
        s.add(
            f"Active runtime: {runtime}",
            CheckStatus.OK,
            detail=detail,
        )

    install_label, path = _install_location(exe)
    s.add(
        f"Install location: {install_label} ({path})",
        CheckStatus.OK,
        detail=(
            f"sys.executable={path}; base interpreter prefix="
            f"{Path(sys.base_prefix)}; all package checks use this runtime's "
            "sys.path (or the running server's equivalent runtime)"
        ),
    )

    return s


# ---------------------------------------------------------------------------
# Section: packages
# ---------------------------------------------------------------------------


def _safe_version(
    dist: str,
    runtime: Path | None = None,
) -> str | None:
    runtime = runtime or Path(sys.executable).absolute()
    if _runtime_uses_context(runtime):
        probe = _probe_runtime(
            runtime,
            _bundled_sidecar_root(runtime),
        )
        package = _probe_package(probe, dist) if probe else None
        if package is not None:
            # Version consumers (repair-hint comparisons, supported-range
            # checks) must only see probed metadata from trusted origins:
            # a dist-info shadowing the module from a server-context path
            # can claim any version (adversarial security review #3266 —
            # previously only *importability* was gated on trusted_origin).
            # The probe emits trusted_origin unconditionally; treat an
            # ABSENT key as trusted (older fixture/probe formats) and gate
            # only on an explicit False.
            trusted = package.get("trusted_origin")
            version = package.get("version")
            if trusted is not False and version:
                return str(version)
            return None
        return None
    try:
        return _im.version(dist)
    except _im.PackageNotFoundError:
        return None


def _visible_without_metadata(
    dist: str,
    runtime: Path | None = None,
) -> bool:
    """Whether this runtime can import *dist* despite missing dist metadata.

    Layered/relocatable runtimes can expose a package directory on ``sys.path``
    without exposing its sibling ``*.dist-info`` directory. Calling that
    package "not installed" is a false negative: the server launched by this
    interpreter can see it. We report the metadata defect separately instead.
    """
    runtime = runtime or Path(sys.executable).absolute()
    module = _DISTRIBUTION_MODULES.get(dist)
    if module is None:
        return False
    if _runtime_uses_context(runtime):
        return _module_visibility(dist, runtime)[0]
    return _module_available(module, real_import=True)


def _module_visibility(
    dist: str,
    runtime: Path | None = None,
) -> tuple[bool, bool]:
    """Return (module visible, doctor verified a real import).

    Context paths supplied by a running server can make a module discoverable,
    but doctor must not execute code from those paths merely to diagnose it.
    Such a module is reported as visible but unverified rather than missing.
    """
    runtime = runtime or Path(sys.executable).absolute()
    if _runtime_uses_context(runtime):
        probe = _probe_runtime(
            runtime,
            _bundled_sidecar_root(runtime),
        )
        package = _probe_package(probe, dist) if probe else None
        if package is None:
            return False, False
        importable = package.get("importable")
        trusted_origin = bool(
            package.get("trusted_origin", isinstance(importable, bool) and importable)
        )
        if trusted_origin and _runtime_module_importable(
            runtime,
            str(package.get("module", "")),
            _bundled_sidecar_root(runtime),
        ):
            return True, True
        if bool(
            package.get("discoverable", isinstance(importable, bool) and importable)
        ):
            return True, False
        return False, False
    importable = _module_available(_DISTRIBUTION_MODULES[dist], real_import=True)
    return importable, importable


def _version_supported(dist: str, version: str) -> bool:
    spec = _SUPPORTED_VERSIONS.get(dist)
    if spec is None:
        return True
    try:
        return Version(version) in SpecifierSet(spec)
    except (InvalidVersion, InvalidSpecifier):
        return False


def _source_aware_extra_hint(command: str) -> str:
    """Keep tool extras and the installed source in manual repair guidance."""
    argv = shlex.split(command)
    package = argv[-1].partition("==")[0]
    try:
        raw = _im.distribution("rapid-mlx").read_text("direct_url.json")
        if raw is None:
            return command
        direct = json.loads(raw)
        url = direct["url"]
        if not isinstance(url, str) or not url:
            raise ValueError("invalid source URL")
        parsed_url = urllib.parse.urlsplit(url)
        if (
            parsed_url.username is not None
            or parsed_url.password is not None
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise ValueError("source URL may contain credentials")
        if "vcs_info" in direct:
            vcs = direct["vcs_info"]["vcs"]
            if not isinstance(vcs, str) or not vcs:
                raise ValueError("invalid source VCS")
            commit = direct["vcs_info"]["commit_id"]
            if not isinstance(commit, str) or not commit:
                raise ValueError("invalid source commit")
            url = f"{vcs}+{url}@{commit}"
        subdirectory = direct.get("subdirectory", "")
        if not isinstance(subdirectory, str):
            raise ValueError("invalid source subdirectory")
        if subdirectory:
            url += f"#subdirectory={urllib.parse.quote(subdirectory, safe='/')}"
        argv[-1] = f"{package} @ {url}"
    except Exception:
        argv[-1] = package
    return shlex.join(argv)


def _runtime_pip_command(
    *requirements: str,
    runtime: Path | None = None,
) -> str:
    """Return an unambiguous repair command for the interpreter under test."""
    selected_runtime = runtime or _runtime_python_path()
    if not _runtime_uses_context(selected_runtime):
        try:
            from rapid_mlx._version_check import detect_install_method
            from rapid_mlx.dependency_repair import repair_argv
            from rapid_mlx.runtime.base_runtime import is_base_runtime_extra
            from rapid_mlx.runtime.optional_runtime import optional_extra_repair_command

            info = detect_install_method()
            if info.method in {"uv", "pipx"} or (
                info.method == "unknown"
                and info.upgrade_command.startswith("sudo pipx ")
            ):
                extra = (
                    re.match(r"rapid-mlx\[([^] ,]+)\]", requirements[0])
                    if requirements
                    else None
                )
                if extra and not is_base_runtime_extra(extra[1]):
                    return _source_aware_extra_hint(
                        optional_extra_repair_command(extra[1])
                    )
                argv = repair_argv()
                if argv is not None:
                    return shlex.join(argv)
        except Exception:
            pass
    quoted = " ".join(shlex.quote(requirement) for requirement in requirements)
    return f"{shlex.quote(str(selected_runtime))} -m pip install --upgrade {quoted}"


def _pil_importable(
    runtime: Path | None = None,
) -> bool:
    """Lightweight probe: does mlx-vlm's ``from PIL import Image`` actually
    work?

    mlx-vlm does ``from PIL import Image`` at module load, so a present
    mlx-vlm with an absent PIL — the Homebrew ``pip install --no-deps
    mlx-vlm`` state (#1126) — is a FALSE positive: metadata says installed,
    but every vision path crashes on import.

    We perform the EXACT lightweight import mlx-vlm uses rather than a
    ``find_spec('PIL')`` probe: ``find_spec`` only proves *something named
    PIL is discoverable*, so a shadowed namespace dir or a damaged Pillow
    whose real ``from PIL import Image`` raises would still get a green row.
    We then run a minimal native-backed op (``Image.new``) so a Pillow whose
    Python layer imports but whose ``_imaging`` C extension is missing or
    ABI-mismatched — present-but-broken, not merely absent — is caught too,
    without relying on the version-specific moment Pillow first touches
    ``_imaging``. ``PIL.Image`` + a 1×1 allocation is microsecond-cheap and
    does NOT pull torch the way a real ``import mlx_vlm`` would, so it stays
    well within Doctor's scheduling budget. ANY failure (missing, shadowed, broken
    native ext) ⇒ not importable."""
    if runtime is not None and _runtime_uses_context(runtime):
        probe = _probe_runtime(
            runtime,
            _bundled_sidecar_root(runtime),
        )
        if not probe:
            return False
        return _runtime_module_importable(
            runtime,
            "PIL.Image",
            _bundled_sidecar_root(runtime),
            exercise=True,
        )

    try:
        if not _module_origin_is_trusted("PIL.Image"):
            return False
        from PIL import Image

        # Force the native ``_imaging`` backend to actually initialise — a
        # broken/ABI-mismatched C ext otherwise slips through as healthy.
        Image.new("RGB", (1, 1))
    except (Exception, SystemExit):
        # ImportError (absent/shadowed), OSError (broken native ext), or any
        # other load-time failure — all mean the real vision import can't run.
        return False
    return True


def _version_at_least(ver: str, minimum: tuple[int, ...]) -> bool:
    """Compare a PEP 440 version string against a ``(major, minor, patch)``
    floor using leading-numeric tuple semantics.

    Pre-release/local-version suffixes are stripped — ``"0.5.0rc1"`` and
    ``"0.5.0+local"`` both compare equal to ``(0, 5, 0)``. We don't need
    full PEP 440 ordering here; the only floor we care about is the DFlash
    bump (``mlx-vlm >= 0.5.0``). A malformed version returns ``False`` —
    safer to nudge the user to upgrade than to silently pass.
    """
    parts: list[int] = []
    for raw in ver.split("."):
        # Stop at the first non-numeric chunk (e.g. "0rc1", "5+local").
        digits = ""
        for ch in raw:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    if not parts:
        return False
    # Pad to the shape of ``minimum`` so the tuple comparison is well-defined.
    while len(parts) < len(minimum):
        parts.append(0)
    return tuple(parts[: len(minimum)]) >= minimum


def section_required_packages() -> Section:
    s = Section("Required Packages")
    runtime = _selected_runtime()[0]
    sidecar_root = _bundled_sidecar_root(runtime)
    sidecar_hint = _sidecar_repair_hint(sidecar_root) if sidecar_root else None
    runtime_probe = (
        _probe_runtime(
            runtime,
            sidecar_root,
        )
        if _runtime_uses_context(runtime)
        else None
    )
    if _runtime_uses_context(runtime) and runtime_probe is None:
        _add_runtime_probe_unavailable(s, runtime, sidecar_root)
        return s
    for dist, label in REQUIRED_PACKAGES:
        ver = (
            _safe_version(dist, runtime)
            if _runtime_uses_context(runtime)
            else _safe_version(dist)
        )
        if ver and not _version_supported(dist, ver):
            supported = _SUPPORTED_VERSIONS[dist]
            if sidecar_hint:
                repair = sidecar_hint
            elif dist == "transformers":
                repair = _runtime_pip_command(
                    "rapid-mlx",
                    f"transformers{supported}",
                    runtime=runtime,
                )
            else:
                repair = _runtime_pip_command(
                    "rapid-mlx",
                    f"{dist}{supported}",
                    runtime=runtime,
                )
            s.add(
                f"{label} {ver} is incompatible (requires {supported}) — "
                f"run `{repair}`",
                CheckStatus.FAIL,
                detail=(
                    f"distribution={dist} version={ver} supported={supported} "
                    f"runtime={runtime}"
                ),
            )
        elif ver:
            repair = sidecar_hint or _runtime_pip_command("rapid-mlx", runtime=runtime)
            module = _DISTRIBUTION_MODULES[dist]
            if _add_inconclusive_import(
                s,
                label=label,
                version=ver,
                runtime=runtime,
                module=module,
                sidecar_root=sidecar_root,
            ):
                continue
            visible, import_verified = _module_visibility(
                dist,
                runtime if _runtime_uses_context(runtime) else None,
            )
            if _add_inconclusive_import(
                s,
                label=label,
                version=ver,
                runtime=runtime,
                module=module,
                sidecar_root=sidecar_root,
            ):
                continue
            if not visible:
                verify = _runtime_import_command(runtime, module)
                s.add(
                    f"{label} {ver} has broken metadata or cannot import in "
                    f"{runtime} — verify with `{verify}`; if it fails, run "
                    f"`{repair}`",
                    CheckStatus.FAIL,
                    detail=(
                        f"distribution={dist} version={ver} "
                        f"module={_DISTRIBUTION_MODULES[dist]} "
                        f"importable=False runtime={runtime}"
                    ),
                )
                continue
            if not import_verified:
                s.add(
                    f"{label} {ver} is visible but importability cannot be "
                    "verified safely",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution={dist} version={ver} "
                        f"module={_DISTRIBUTION_MODULES[dist]} "
                        f"runtime={runtime}; module is in server context, "
                        "but doctor does not execute server context paths"
                    ),
                )
                continue
            s.add(
                f"{label} {ver}",
                CheckStatus.OK,
                detail=f"distribution={dist} version={ver}",
            )
        else:
            module = _DISTRIBUTION_MODULES[dist]
            if _add_inconclusive_import(
                s,
                label=label,
                version=None,
                runtime=runtime,
                module=module,
                sidecar_root=sidecar_root,
            ):
                continue
            visible, import_verified = _module_visibility(
                dist,
                runtime if _runtime_uses_context(runtime) else None,
            )
            if _add_inconclusive_import(
                s,
                label=label,
                version=None,
                runtime=runtime,
                module=module,
                sidecar_root=sidecar_root,
            ):
                continue
            if not visible:
                repair = sidecar_hint or _runtime_pip_command(
                    "rapid-mlx", runtime=runtime
                )
                s.add(
                    f"{label} not installed in {runtime} — run `{repair}`",
                    CheckStatus.FAIL,
                    detail=(f"distribution={dist} missing runtime={runtime}"),
                )
                continue
            if not import_verified:
                s.add(
                    f"{label} is visible but importability cannot be verified safely",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution={dist} "
                        f"module={_DISTRIBUTION_MODULES[dist]} "
                        f"runtime={runtime}; module is in server context, "
                        "but doctor does not execute server context paths"
                    ),
                )
                continue
            s.add(
                f"{label} is importable but version metadata is unavailable",
                CheckStatus.WARN,
                detail=(
                    f"distribution={dist} module={_DISTRIBUTION_MODULES[dist]} "
                    f"runtime={runtime}; reinstall this "
                    "runtime to restore compatibility checks"
                ),
            )
    if not _runtime_uses_context(runtime):
        from rapid_mlx.dependency_repair import missing_modules, repair_argv

        missing = missing_modules()
        failures = [
            check.label for check in s.checks if check.status is CheckStatus.FAIL
        ]
        if missing or failures:
            command = repair_argv()
            hint = (
                shlex.join(command)
                if command
                else "Update or reinstall Rapid-MLX Desktop"
            )
            s.add(
                "Required Python dependencies are missing or broken: "
                + ", ".join(missing or failures)
                + "; repair with: "
                + hint,
                CheckStatus.FAIL,
                check_id="packages.required.dependencies",
            )
    return s


def section_updates(
    *,
    installed: Callable[[], str | None] | None = None,
    fetch_latest: Callable[[], str | None] | None = None,
    fetch_release: Callable[[bool], ReleaseInfo | None] | None = None,
    install_info: object | None = None,
) -> Section:
    """Is the installed rapid-mlx the latest release?

    Best-effort and network-bounded — reuses ``_version_check``'s 2 s timeout and
    cache-first fetch, and warms the same cache the CLI's staleness banner reads.
    Never fatal: an unknown installed version or an unreachable endpoint
    downgrades to ⚠ (like the HF network probe), so ``doctor`` never exits
    non-zero just because the machine is offline.
    """
    s = Section("Updates")
    from rapid_mlx import _version_check as vc

    cur = (installed or vc._installed_version)()
    if not cur:
        s.add(
            "installed rapid-mlx version unknown",
            CheckStatus.WARN,
            detail="_installed_version() returned None",
        )
        return s

    latest = (fetch_latest or vc.get_latest_version)()
    if latest is None:
        s.add(
            f"rapid-mlx {cur} — couldn't reach the update endpoint (offline?)",
            CheckStatus.WARN,
            detail="version endpoint unreachable; freshness check skipped",
        )
        return s

    pc, pl = vc._parse_version(cur), vc._parse_version(latest)
    if pc is None or pl is None:
        # One side is an unsupported alpha/beta/local/git-describe build
        # (e.g. ``0.11.0a1``, ``0.10.15+local``, ``0.10``). We can't order
        # it, so DON'T fall through to a green "up to date" — that would
        # falsely reassure a user who might well be behind. Downgrade to ⚠
        # like every other uncertain branch in this section.
        s.add(
            f"rapid-mlx {cur} — can't compare against latest {latest} "
            "(unrecognized version format); freshness check skipped",
            CheckStatus.WARN,
            detail=(
                f"installed={cur} latest={latest} "
                f"parsed_installed={pc} parsed_latest={pl}"
            ),
        )
    elif pl > pc:
        info = install_info if install_info is not None else vc.detect_install_method()
        cmd = getattr(info, "upgrade_command", None) or "rapid-mlx upgrade"
        release: ReleaseInfo | None = None
        block = None
        try:
            if fetch_release is not None:
                release = fetch_release(getattr(info, "method", None) == "brew")
            elif fetch_latest is None:
                release = vc.get_release_info(
                    need_brew=getattr(info, "method", None) == "brew"
                )
            if release is not None and release.latest != latest:
                release = None
            if release is not None:
                block = vc._upgrade_block(cur, release, cast("InstallInfo", info))
        except Exception:  # noqa: BLE001 — version notices fail open
            release = None
            block = None
        if block == "brew_lag":
            s.add(
                f"rapid-mlx {cur} is the newest version Homebrew offers "
                f"(release {latest} is not in the formula yet)",
                CheckStatus.OK,
                detail=(
                    f"installed={cur} latest={latest} "
                    f"brew_stable={cast('ReleaseInfo', release).brew_stable} method=brew"
                ),
            )
        elif block == "python":
            text = vc.format_python_floor_warning(
                cur,
                latest,
                cast(str, cast("ReleaseInfo", release).requires_python),
                cast("InstallInfo", info),
            )
            lines = text.splitlines()
            s.add(
                lines[0].lstrip("⚠ ").strip(),
                CheckStatus.WARN,
                detail="\n".join(line.strip() for line in lines[1:]),
            )
        else:
            brew_stable = (
                getattr(release, "brew_stable", None)
                if getattr(info, "method", None) == "brew"
                else None
            )
            available = brew_stable or latest
            detail = (
                f"installed={cur} latest={latest} method={getattr(info, 'method', '?')}"
            )
            if brew_stable:
                detail += f" brew_stable={brew_stable}"
            s.add(
                f"update available: {available} (installed {cur}) — run `{cmd}`",
                CheckStatus.WARN,
                detail=detail,
            )
    else:
        s.add(
            f"rapid-mlx {cur} is up to date",
            CheckStatus.OK,
            detail=f"installed={cur} latest={latest}",
        )
    return s


def _audio_extra_distinct_dists() -> frozenset[str] | None:
    """Exclude the base dependency closure from the audio extra."""
    try:
        from packaging.requirements import Requirement

        def normalize(name: str) -> str:
            return re.sub(r"[-_.]+", "-", name).lower()

        requirements = _im.requires("rapid-mlx")
        if requirements is None:
            return None
        base: set[str] = set()
        audio: set[str] = set()
        for text in requirements:
            req = Requirement(text)
            if re.search(r"\bextra\s*==", str(req.marker or "")):
                if req.marker and req.marker.evaluate({"extra": "audio"}):
                    audio.add(normalize(req.name))
            elif req.marker is None or req.marker.evaluate({"extra": ""}):
                base.add(normalize(req.name))
        pending = list(base)
        while pending:
            name = pending.pop()
            try:
                dependencies = _im.requires(name) or []
            except _im.PackageNotFoundError:
                continue
            for text in dependencies:
                req = Requirement(text)
                if req.marker and not req.marker.evaluate({"extra": ""}):
                    continue
                child = normalize(req.name)
                if child not in base:
                    base.add(child)
                    pending.append(child)
        return frozenset(audio - base)
    except Exception:
        return None


def section_optional_packages() -> Section:
    s = Section("Optional Packages")
    runtime = _selected_runtime()[0]
    # RC 0.12.18: the signed desktop bundle installs the bounded
    # ``[audio-desktop]`` extra, but doctor graded it against the full
    # ``[audio]`` contract and reported a healthy build as "incomplete", then
    # told the user to pip-install into a code-signed app. Detect the managed
    # sidecar once and swap the contract, the remediation hint, and the
    # treatment of extras the bundle intentionally omits.
    sidecar_root = _bundled_sidecar_root(runtime)
    bundled = sidecar_root is not None
    audio_contract = _AUDIO_DESKTOP_IMPORTS if bundled else _AUDIO_IMPORTS
    repair_hint = _sidecar_repair_hint(sidecar_root) if sidecar_root else None
    # The text-only Homebrew formula omits the vision runtime on purpose:
    # point at the full PyPI install instead of mutating its managed env.
    homebrew_vision_hint = (
        homebrew_runtime_hint("vision", _rapid_mlx_version)
        if not repair_hint and is_homebrew_interpreter(str(runtime))
        else None
    )
    runtime_probe = (
        _probe_runtime(
            runtime,
            sidecar_root,
        )
        if _runtime_uses_context(runtime)
        else None
    )
    if _runtime_uses_context(runtime) and runtime_probe is None:
        _add_runtime_probe_unavailable(s, runtime, sidecar_root)
        return s
    for dist, label, install_hint in OPTIONAL_PACKAGES:
        # ``pip`` on PATH may belong to ~/.rapid-mlx-python or Homebrew while
        # the server runs from ~/.rapid-mlx. Bind every CLI remediation to the
        # interpreter whose package visibility doctor just inspected.
        hint = (
            repair_hint
            if repair_hint
            else homebrew_vision_hint
            if homebrew_vision_hint and dist == "mlx-vlm"
            else _runtime_pip_command(install_hint, runtime=runtime)
        )
        ver = (
            _safe_version(dist, runtime)
            if _runtime_uses_context(runtime)
            else _safe_version(dist)
        )
        if bundled and not ver and dist in _DESKTOP_EXCLUDED_DISTS:
            # Not a defect: this extra is outside the desktop product surface,
            # so there is nothing for the user to repair. ⚠ + "reinstall" here
            # would survive any reinstall and train users to ignore the
            # section.
            s.add(
                f"{label} not bundled with Rapid-MLX Desktop (not required)",
                CheckStatus.OK,
                detail=f"distribution={dist} bundled=false reason=excluded-from-desktop",
            )
            continue
        if ver and not _version_supported(dist, ver):
            supported = _SUPPORTED_VERSIONS[dist]
            if repair_hint:
                repair = repair_hint
            elif homebrew_vision_hint and dist == "mlx-vlm":
                repair = homebrew_vision_hint
            else:
                repair = _runtime_pip_command(
                    runtime_install_spec("vision", _rapid_mlx_version),
                    f"transformers{_SUPPORTED_VERSIONS['transformers']}",
                    runtime=runtime,
                )
            s.add(
                f"{label} {ver} is incompatible (requires {supported}) — {repair}",
                CheckStatus.FAIL,
                detail=(
                    f"distribution={dist} version={ver} supported={supported} "
                    f"runtime={runtime}"
                ),
            )
            continue
        if ver:
            # #1255: mlx-vlm can install mlx-audio transitively without
            # respecting Rapid-MLX's supported audio range. Presence alone
            # must not make doctor report that environment as healthy.
            if dist == "mlx-audio" and not (
                _version_at_least(ver, (0, 5, 3)) and not _version_at_least(ver, (0, 6))
            ):
                s.add(
                    f"{label} {ver} unsupported — rapid-mlx requires "
                    f"mlx-audio>=0.5.3,<0.6 (`{hint}`)",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution={dist} version={ver} "
                        f"supported=>=0.5.3,<0.6 hint={hint}"
                    ),
                )
                continue
            if dist == "mlx-audio":
                same_interpreter = (
                    Path(runtime).absolute() == Path(sys.executable).absolute()
                )
                distinct = (
                    _audio_extra_distinct_dists()
                    if not bundled and same_interpreter
                    else None
                )
                if distinct and not any(
                    distribution in distinct
                    and _module_available(
                        module, runtime if _runtime_uses_context(runtime) else None
                    )
                    for distribution, module in _AUDIO_IMPORTS
                ):
                    s.add(
                        f"audio extras not installed (`{hint}`)",
                        CheckStatus.WARN,
                        detail=f"distribution=mlx-audio version={ver} extra=audio selected=false hint={hint}",
                    )
                    continue
                missing: list[str] = []
                inconclusive: dict[str, _ImportProbeOutcome] = {}
                for distribution, module in audio_contract:
                    if _module_available(
                        module,
                        runtime if _runtime_uses_context(runtime) else None,
                    ):
                        continue
                    outcome = _import_probe_outcome(runtime, module, sidecar_root)
                    if outcome in {
                        _ImportProbeOutcome.TIMED_OUT,
                        _ImportProbeOutcome.UNVERIFIED,
                    }:
                        inconclusive[distribution] = outcome
                    else:
                        missing.append(distribution)
                if inconclusive:
                    inconclusive_text = ", ".join(inconclusive)
                    s.add(
                        f"{label} {ver} importability unknown — doctor could "
                        f"not verify: {inconclusive_text}",
                        CheckStatus.SKIPPED
                        if all(
                            o is _ImportProbeOutcome.TIMED_OUT
                            for o in inconclusive.values()
                        )
                        else CheckStatus.WARN,
                        detail=(
                            f"distribution={dist} version={ver} "
                            f"inconclusive={inconclusive_text}; "
                            + (
                                "inspect the dependency imports directly"
                                if _DOCTOR_DEEP_MODE
                                else "rerun doctor with --deep"
                            )
                            + "; this result does not "
                            "indicate that reinstall or rollback is needed"
                        ),
                    )
                    continue
                if missing:
                    missing_text = ", ".join(missing)
                    s.add(
                        f"{label} {ver} incomplete — missing: {missing_text} "
                        f"(`{hint}`)",
                        CheckStatus.WARN,
                        detail=(
                            f"distribution={dist} version={ver} "
                            f"missing={missing_text} hint={hint} "
                            f"contract={'audio-desktop' if bundled else 'audio'}"
                        ),
                    )
                    continue
            # #1126: mlx-vlm imports Pillow (PIL) at load. A present
            # mlx-vlm with an absent PIL (Homebrew `pip install --no-deps
            # mlx-vlm`) is a FALSE positive — metadata says "installed" but
            # every vision path crashes on `from PIL import Image` deep in
            # the FastAPI lifespan. Report it honestly and name the real
            # gap so the user fixes the right thing.
            if dist == "mlx-vlm" and not _pil_importable(
                runtime if _runtime_uses_context(runtime) else None,
            ):
                if _add_inconclusive_import(
                    s,
                    label=label,
                    version=ver,
                    timeout_status=CheckStatus.SKIPPED,
                    runtime=runtime,
                    module="PIL.Image",
                    sidecar_root=sidecar_root,
                    exercise=True,
                ):
                    continue
                s.add(
                    f"{label} {ver} present but Pillow (PIL) missing or "
                    f"broken — vision paths will fail (`{hint}`)",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution={dist} version={ver} "
                        f"pil=missing-or-broken hint={hint}"
                    ),
                )
                continue
            visible, import_verified = _module_visibility(
                dist,
                runtime if _runtime_uses_context(runtime) else None,
            )
            module = _DISTRIBUTION_MODULES[dist]
            if _add_inconclusive_import(
                s,
                label=label,
                version=ver,
                timeout_status=CheckStatus.SKIPPED,
                runtime=runtime,
                module=module,
                sidecar_root=sidecar_root,
            ):
                continue
            outcome = _import_probe_outcome(runtime, module, sidecar_root)
            if outcome is _ImportProbeOutcome.BROKEN:
                verify = _runtime_import_command(runtime, module)
                s.add(
                    f"{label} {ver} import failed in {runtime} — verify with "
                    f"`{verify}`; if it fails, run `{hint}`",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution={dist} version={ver} module={module} "
                        f"outcome=broken runtime={runtime}"
                    ),
                )
                continue
            if not visible:
                s.add(
                    f"{label} {ver} metadata is present but its module is not "
                    f"discoverable (`{hint}`)",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution={dist} version={ver} "
                        f"module={module} "
                        f"visible={visible} verified={import_verified} "
                        f"runtime={runtime}"
                    ),
                )
                continue
            if not import_verified:
                s.add(
                    f"{label} {ver} is visible but importability cannot be "
                    "verified safely",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution={dist} version={ver} module={module} "
                        f"runtime={runtime}"
                    ),
                )
                continue
            s.add(
                f"{label} {ver}",
                CheckStatus.OK,
                detail=f"distribution={dist} version={ver}",
            )
        else:
            module = _DISTRIBUTION_MODULES[dist]
            if _add_inconclusive_import(
                s,
                label=label,
                version=None,
                runtime=runtime,
                module=module,
                sidecar_root=sidecar_root,
            ):
                continue
            visible, import_verified = _module_visibility(
                dist,
                runtime if _runtime_uses_context(runtime) else None,
            )
            if _add_inconclusive_import(
                s,
                label=label,
                version=None,
                runtime=runtime,
                module=module,
                sidecar_root=sidecar_root,
            ):
                continue
            if not visible:
                s.add(
                    f"{label} not installed (`{hint}`)",
                    CheckStatus.WARN,
                    detail=f"distribution={dist} hint={hint}",
                )
            elif import_verified:
                s.add(
                    f"{label} is importable in {runtime} but version metadata "
                    "is unavailable",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution={dist} "
                        f"module={_DISTRIBUTION_MODULES[dist]} "
                        f"visible=true verified=true runtime={runtime}; "
                        "package is not missing, but compatibility cannot be "
                        "verified"
                    ),
                )
            else:
                s.add(
                    f"{label} is visible in {runtime} but importability is "
                    "not verified and version metadata is unavailable",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution={dist} "
                        f"module={_DISTRIBUTION_MODULES[dist]} "
                        f"visible=true verified=false runtime={runtime}; "
                        "package is not missing, but health cannot be verified"
                    ),
                )
    # DFlash is the headline 0.9.x feature and is gated on mlx-vlm >= 0.5.0.
    # The plain optional-package row above only reports presence/version —
    # it cannot say "you have mlx-vlm but it's too old for [dflash]". This
    # extra row makes the gate explicit so a fresh-install user knows whether
    # `pip install 'rapid-mlx[dflash]'` will actually work.
    #
    # The desktop bundle DOES ship mlx-vlm (pinned 0.6.3, ``--no-deps`` + Pillow
    # — the gemma-4 family needs it even in text-only mode), so unlike
    # mlx-embeddings this row is a real contract on a bundled sidecar and stays
    # gradeable; only the remediation wording changes.
    dflash_min = (0, 5, 0)
    dflash_hint = (
        repair_hint
        or homebrew_vision_hint
        or _runtime_pip_command(
            runtime_install_spec("dflash", _rapid_mlx_version), runtime=runtime
        )
    )
    vision_hint = (
        repair_hint
        or homebrew_vision_hint
        or _runtime_pip_command(
            runtime_install_spec("vision", _rapid_mlx_version), runtime=runtime
        )
    )
    vlm_ver = (
        _safe_version("mlx-vlm", runtime)
        if _runtime_uses_context(runtime)
        else _safe_version("mlx-vlm")
    )
    if (
        vlm_ver
        and _version_supported("mlx-vlm", vlm_ver)
        and _version_at_least(vlm_ver, dflash_min)
    ):
        # #1126: same PIL honesty as the vision row — a version-adequate
        # mlx-vlm whose Pillow dep is missing can't actually run the
        # dflash/vision runtime, so don't paint it green.
        if not _pil_importable(
            runtime if _runtime_uses_context(runtime) else None,
        ):
            if not _add_inconclusive_import(
                s,
                label="mlx-vlm 0.5.0+ (dflash extras)",
                version=None,
                timeout_status=CheckStatus.SKIPPED,
                runtime=runtime,
                module="PIL.Image",
                sidecar_root=sidecar_root,
                exercise=True,
            ):
                s.add(
                    "mlx-vlm 0.5.0+ (dflash extras) present but Pillow (PIL) "
                    "missing or broken — dflash/vision paths will fail",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution=mlx-vlm version={vlm_ver} "
                        f"pil=missing-or-broken hint={vision_hint}"
                    ),
                )
        else:
            _, vlm_verified = _module_visibility(
                "mlx-vlm",
                runtime if _runtime_uses_context(runtime) else None,
            )
            if _add_inconclusive_import(
                s,
                label="mlx-vlm 0.5.0+ (dflash extras)",
                version=None,
                timeout_status=CheckStatus.SKIPPED,
                runtime=runtime,
                module=_DISTRIBUTION_MODULES["mlx-vlm"],
                sidecar_root=sidecar_root,
            ):
                pass
            elif (
                _import_probe_outcome(
                    runtime,
                    _DISTRIBUTION_MODULES["mlx-vlm"],
                    sidecar_root,
                )
                is _ImportProbeOutcome.BROKEN
            ):
                verify = _runtime_import_command(
                    runtime, _DISTRIBUTION_MODULES["mlx-vlm"]
                )
                s.add(
                    "mlx-vlm 0.5.0+ (dflash extras) import failed — verify "
                    f"with `{verify}`; if it fails, run `{vision_hint}`",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution=mlx-vlm version={vlm_ver} "
                        f"outcome=broken runtime={runtime}"
                    ),
                )
            elif not vlm_verified:
                s.add(
                    "mlx-vlm 0.5.0+ (dflash extras) is visible but "
                    "importability cannot be verified safely",
                    CheckStatus.WARN,
                    detail=(
                        f"distribution=mlx-vlm version={vlm_ver} "
                        f"verified=False runtime={runtime}"
                    ),
                )
            else:
                s.add(
                    "mlx-vlm 0.5.0+ (dflash extras)",
                    CheckStatus.OK,
                    detail=f"distribution=mlx-vlm version={vlm_ver}",
                )
    else:
        current = vlm_ver or "not installed"
        s.add(
            f"mlx-vlm 0.5.0+ (dflash extras) not installed, too old, or "
            f"incompatible (current: {current}, need: 0.5.0+ and "
            f"{_SUPPORTED_VERSIONS['mlx-vlm']})",
            CheckStatus.WARN,
            detail=dflash_hint,
        )

    return s


# ---------------------------------------------------------------------------
# Section: HuggingFace cache
# ---------------------------------------------------------------------------


def _nearest_existing_parent(p: Path) -> Path | None:
    """Walk up ``p``'s ancestors until we find one that exists, or return
    ``None`` if even the filesystem root has somehow disappeared."""
    for ancestor in (p, *p.parents):
        if ancestor.exists():
            return ancestor
    return None


def section_hf_cache() -> Section:
    s = Section("HuggingFace Cache")

    cache = _hf_cache_dir()
    if cache.exists():
        # Codex review round 2: ``os.access`` returns True for a writable
        # regular file too, so a user who set ``HF_HUB_CACHE`` to a path
        # that's now a file (typo, mv accident, …) would see ✓ here and
        # then fail on the first download with a confusing error.
        if not cache.is_dir():
            s.add(
                f"{cache} exists but is NOT a directory",
                CheckStatus.FAIL,
                detail=f"path={cache} type=non-directory",
            )
        elif os.access(cache, os.W_OK):
            s.add(
                f"{cache} exists, writable",
                CheckStatus.OK,
                detail=f"path={cache}",
            )
        else:
            s.add(
                f"{cache} exists but NOT writable",
                CheckStatus.FAIL,
                detail=f"path={cache}",
            )
    else:
        # Missing cache isn't *always* a soft warning — if the nearest
        # existing parent isn't writable either, the first download will
        # fail trying to create ``cache``. Codex review round 2 caught
        # the previous unconditional WARN as silently green for
        # ``HF_HOME=/readonly/hf``.
        parent = _nearest_existing_parent(cache.parent)
        if parent is None or not os.access(parent, os.W_OK):
            s.add(
                f"{cache} does not exist and parent {parent} is NOT writable "
                "— next download will fail",
                CheckStatus.FAIL,
                detail=f"path={cache} parent={parent}",
            )
        else:
            s.add(
                f"{cache} does not exist yet (will be created on first download)",
                CheckStatus.WARN,
                detail=f"path={cache} parent={parent}",
            )

    # Disk free for the partition the cache lives on (or would live on).
    probe_dir = cache if cache.exists() else cache.parent
    if not probe_dir.exists():
        probe_dir = Path.home()
    free_gb = _disk_free_gb(probe_dir)
    if free_gb is None:
        s.add(
            "Free space on cache partition: unknown",
            CheckStatus.WARN,
            detail=f"probe_dir={probe_dir}",
        )
    elif free_gb < 5:
        s.add(
            f"Free space: {free_gb:.0f} GB (very low — model downloads will fail)",
            CheckStatus.FAIL,
            detail=f"free_gb={free_gb:.1f} probe_dir={probe_dir}",
        )
    else:
        s.add(
            f"Free space: {free_gb:.0f} GB",
            CheckStatus.OK,
            detail=f"free_gb={free_gb:.1f} probe_dir={probe_dir}",
        )

    return s


# ---------------------------------------------------------------------------
# Section: Network
# ---------------------------------------------------------------------------


# Single, time-boxed network probe. The whole point is to catch "user is
# behind a proxy / offline / DNS broken" early — not to audit reachability
# of every endpoint we ever talk to. A 2 s budget keeps the worst-case
# typical Doctor runtime within the scheduling budget when the resolver hangs.
_HF_PROBE_URL = "https://huggingface.co"
_HF_PROBE_TIMEOUT_S = 2.0
_HF_PROBE_SCRIPT = r"""
import json
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
timeout = float(sys.argv[2])
request = urllib.request.Request(url, method="HEAD")
try:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        print(json.dumps({"code": response.status}))
except urllib.error.HTTPError as exc:
    print(json.dumps({"code": exc.code}))
except (urllib.error.URLError, TimeoutError) as exc:
    print(json.dumps({"error": type(exc).__name__}))
"""


def _probe_hf(
    timeout: float = _HF_PROBE_TIMEOUT_S,
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[CheckStatus, str]:
    """Return HEAD reachability while bounding DNS resolution in a child."""
    parent_timeout = _bounded_timeout(timeout)
    child_timeout = max(0.001, parent_timeout - min(0.1, parent_timeout / 2))
    try:
        result = run(  # noqa: S603 — fixed interpreter and script
            [
                sys.executable,
                "-I",
                "-c",
                _HF_PROBE_SCRIPT,
                _HF_PROBE_URL,
                str(child_timeout),
            ],
            capture_output=True,
            text=True,
            timeout=parent_timeout,
            check=True,
        )
        payload = json.loads(result.stdout)
        if not isinstance(payload, dict):
            raise ValueError("network probe returned a non-object")
        code = payload.get("code")
        if code in (200, 301, 302, 405):
            return CheckStatus.OK, f"HEAD {_HF_PROBE_URL} → HTTP {code}"
        if isinstance(code, int):
            return CheckStatus.WARN, f"HTTP {code} (rate-limited?)"
        error = payload.get("error")
        return CheckStatus.WARN, f"unreachable ({error or 'network error'})"
    except subprocess.TimeoutExpired:
        return CheckStatus.WARN, "unreachable (network probe timed out)"
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError):
        return CheckStatus.WARN, "unreachable (network probe failed)"


def section_network(
    *, probe: Callable[[], tuple[CheckStatus, str]] | None = None
) -> Section:
    """Network reachability probe.

    ``probe`` is injected by tests to avoid hitting the real internet.
    """
    s = Section("Network")
    fn = probe or _probe_hf
    status, detail = fn()
    if status is CheckStatus.OK:
        s.add("huggingface.co reachable", CheckStatus.OK, detail=detail)
    else:
        s.add(
            f"huggingface.co not reachable ({detail})",
            CheckStatus.WARN,
            detail=detail,
        )

    return s


# ---------------------------------------------------------------------------
# Section: Shell integration
# ---------------------------------------------------------------------------


_ARGCOMPLETE_HOOK_NEEDLE = "register-python-argcomplete rapid-mlx"

# Bound per-rc read so a 50 MB hand-edited zshrc, a named pipe, or a
# block device pointed-to via symlink can't make doctor hang or eat RAM.
# 256 KB is roughly 4000 lines of shell config, which is far above any
# real-world rc file's footprint. Codex review round 2 caught the
# previous unbounded ``read_text`` as a DoS / hang vector.
_RC_READ_LIMIT_BYTES = 256 * 1024


def _candidate_shell_rcs() -> list[Path]:
    """Return the rc files we look at for argcomplete activation."""
    home = Path.home()
    return [
        home / ".zshrc",
        home / ".bashrc",
        home / ".bash_profile",
        home / ".profile",
    ]


def _read_rc_prefix(rc: Path, limit: int = _RC_READ_LIMIT_BYTES) -> str | None:
    """Read up to ``limit`` bytes from ``rc``. Skips non-regular files
    (pipes / devices / symlinks-to-non-files) and decoding errors."""
    try:
        # ``stat`` follows symlinks, which is the right behavior for shell
        # rc files (people symlink their dotfiles all the time) — but we
        # refuse non-regular targets (S_IFREG missing).
        st = rc.stat()
    except OSError:
        return None
    import stat as _stat

    if not _stat.S_ISREG(st.st_mode):
        return None
    try:
        with rc.open("rb") as f:
            return f.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return None


def _argcomplete_hook_present(
    rcs: list[Path] | None = None,
) -> tuple[bool, Path | None]:
    """Return (present, rc_file_with_hook). ``rcs`` is injected by tests."""
    rcs = rcs if rcs is not None else _candidate_shell_rcs()
    for rc in rcs:
        content = _read_rc_prefix(rc)
        if content and _ARGCOMPLETE_HOOK_NEEDLE in content:
            return True, rc
    return False, None


def _rapid_mlx_on_path(path_env: str | None = None) -> list[str]:
    """Every ``rapid-mlx`` executable on PATH, in PATH order, deduped by resolved
    target. More than one distinct target means competing installs — e.g. a
    ``curl | bash`` copy in ``~/.local/bin`` shadowing a Homebrew one — where the
    first on PATH silently wins and upgrades to the others do nothing.
    """
    raw = os.environ.get("PATH", "") if path_env is None else path_env
    seen: set[str] = set()
    out: list[str] = []
    for d in raw.split(os.pathsep):
        # An empty PATH component means the current directory on POSIX, which
        # is exactly how ``shutil.which()`` (the function that picks the
        # *active* rapid-mlx above) resolves it. Skipping it would let a
        # ``./rapid-mlx`` shadow slip past this very check — the kind of
        # competing install it exists to surface — so map "" → os.curdir
        # instead of dropping it.
        directory = d or os.curdir
        cand = os.path.join(directory, "rapid-mlx")
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            target = os.path.realpath(cand)
            if target not in seen:
                seen.add(target)
                out.append(cand)
    return out


def _running_cli_exe() -> str | None:
    """Resolve the ``rapid-mlx`` executable that launched this process.

    When invoked as a console script, ``sys.argv[0]`` is the path to the
    ``rapid-mlx`` entry point (``<venv>/bin/rapid-mlx``). Fall back to the
    interpreter's sibling of the same name (a console script installed in the
    same bin dir as ``sys.executable``) so ``doctor`` still reports
    something sensible under unusual launchers (e.g. ``python -m …``).
    Returns ``None`` only if neither yields a plausible path (not expected).
    """
    argv0 = os.path.realpath(sys.argv[0]) if sys.argv and sys.argv[0] else ""
    if argv0 and os.path.basename(argv0) == "rapid-mlx":
        return argv0
    sibling = os.path.join(os.path.dirname(sys.executable), "rapid-mlx")
    if os.path.basename(sys.executable) == "rapid-mlx":
        return os.path.realpath(sys.executable)
    return sibling if os.path.exists(sibling) else None


def _plain_virtualenv_root(
    running_exe: str | None, *, installer_root: Path | None = None
) -> Path | None:
    """Identify a plain venv; paths are injectable to avoid host-dependent tests."""
    if not running_exe:
        return None
    try:
        bin_dir = Path(running_exe).parent
        root = bin_dir.parent
        if bin_dir.name != "bin" or not (root / "pyvenv.cfg").is_file():
            return None
        if any(
            (root / name).exists() for name in ("uv-receipt.toml", "pipx_metadata.json")
        ):
            return None
        installer_root = (
            installer_root if installer_root is not None else Path.home() / ".rapid-mlx"
        )
        if root.resolve() == installer_root.resolve():
            return None
        return root
    except OSError:
        return None


def section_shell_integration(
    *,
    which: Callable[[str], str | None] | None = None,
    rcs: list[Path] | None = None,
    find_all: Callable[[], list[str]] | None = None,
    running_exe: str | None = None,
) -> Section:
    """Verify the CLI is on PATH and argcomplete is wired up.

    ``which``, ``rcs``, ``find_all`` and ``running_exe`` are dependency-injected
    for tests. ``running_exe`` is the executable that actually launched this
    doctor; it defaults to the real running CLI so a venv/bin that precedes a
    global install is surfaced (issue #2352).
    """
    s = Section("Shell Integration")
    which_fn = which or shutil.which

    if running_exe is None:
        running_exe = _running_cli_exe()

    cli_path = which_fn("rapid-mlx")
    if cli_path:
        s.add(
            f"rapid-mlx in $PATH ({cli_path})",
            CheckStatus.OK,
            detail=f"path={cli_path}",
        )
        # Issue #2352: the PATH-checked executable can be a different install
        # from the one actually running this doctor (e.g. inside a venv whose
        # bin/ precedes a global ~/.local/bin install). Surface the divergence
        # with both paths and an actionable fix instead of a silently-green
        # "PATH OK" that points troubleshooting at the wrong install. Compare
        # with realpath + normcase so a console-script symlink (Homebrew/PyPI)
        # that resolves to the same binary is NOT a false mismatch — the
        # running-CLI detector already realpaths sys.argv[0].
        if running_exe and (
            os.path.normcase(os.path.realpath(running_exe))
            != os.path.normcase(os.path.realpath(cli_path))
        ):
            s.add(
                f"running rapid-mlx ({running_exe}) differs from the $PATH "
                f"rapid-mlx ({cli_path}) — activate this environment or reorder "
                f"$PATH",
                CheckStatus.WARN,
                detail=f"running={running_exe} path={cli_path}",
            )
        installs = (find_all or _rapid_mlx_on_path)()
        if len(installs) > 1:
            active, shadowed = installs[0], installs[1:]
            s.add(
                f"rapid-mlx installed in {len(installs)} places — {active} wins on "
                f"$PATH, {', '.join(shadowed)} shadowed; remove the extra install(s)",
                CheckStatus.WARN,
                detail=f"active={active} shadowed={shadowed}",
            )
    else:
        venv = _plain_virtualenv_root(running_exe)
        detail = "shutil.which('rapid-mlx') returned None"
        if venv is not None:
            s.add(
                f"rapid-mlx not on $PATH (running from the virtualenv {venv}) — "
                f"run `source {shlex.quote(str(venv / 'bin' / 'activate'))}` "
                f"or add `{shlex.quote(str(venv / 'bin'))}` to PATH",
                CheckStatus.WARN,
                detail=f"{detail}; running={running_exe} venv={venv}",
            )
        else:
            s.add("rapid-mlx NOT on $PATH", CheckStatus.FAIL, detail=detail)

    present, rc = _argcomplete_hook_present(rcs=rcs)
    if present:
        s.add(
            f"argcomplete activated in {rc.name if rc else 'shell rc'}",
            CheckStatus.OK,
            detail=f"hook found in {rc}",
        )
    else:
        s.add(
            "argcomplete not activated — add "
            '`eval "$(register-python-argcomplete rapid-mlx)"` to your shell rc',
            CheckStatus.WARN,
            detail="no shell rc contains the activation snippet",
        )

    return s


# ---------------------------------------------------------------------------
# Section: Optional Tools
# ---------------------------------------------------------------------------


def section_optional_tools(
    *, which: Callable[[str], str | None] | None = None
) -> Section:
    """Probe for development tools that improve the rapid-mlx experience but
    are never required to run inference. Missing → ✗ (issue) because the user
    explicitly opted into a workflow that needs them — phrasing makes it
    clear they're only relevant if you're using those harnesses."""
    s = Section("Optional Tools")
    which_fn = which or shutil.which

    codex = which_fn("codex")
    if codex:
        s.add(
            f"codex CLI ({codex})",
            CheckStatus.OK,
            detail="@openai/codex on PATH",
        )
    else:
        s.add(
            "codex CLI not installed (relevant if using codex agent harness)",
            CheckStatus.WARN,
            detail="npm install -g @openai/codex",
        )

    return s


# ---------------------------------------------------------------------------
# Section: Agent Integrations
# ---------------------------------------------------------------------------


def _continue_config_path(home: Path) -> Path:
    """The file Continue reads: config.yaml when present, else config.json
    (Continue's ``getPrimaryConfigFilePath``), under ``CONTINUE_GLOBAL_DIR``
    or ``~/.continue``."""
    configured = os.environ.get("CONTINUE_GLOBAL_DIR", "").strip()
    root = Path(configured).expanduser() if configured else home / ".continue"
    yaml_path = root / "config.yaml"
    return yaml_path if yaml_path.is_file() else root / "config.json"


def _cline_providers_path(home: Path) -> Path:
    """Cline's shared provider settings (CLI and VS Code extension)."""
    data_dir = os.environ.get("CLINE_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir).expanduser() / "settings/providers.json"
    cline_dir = os.environ.get("CLINE_DIR", "").strip()
    root = Path(cline_dir).expanduser() if cline_dir else home / ".cline"
    return root / "data/settings/providers.json"


def _cline_file_is_valid(data: object) -> bool:
    """Cline reads a providers.json failing its schema as empty."""
    from rapid_mlx.launch.cline import is_valid_providers_file

    return is_valid_providers_file(data)


def _read_config(path: Path) -> object:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".yaml":
        import yaml

        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(str(exc)) from exc
    return json.loads(text)


def _agent_integrations(home: Path) -> list[tuple[str, Path, str | None]]:
    """Read the local endpoint selected by each supported agent client."""
    configs = [
        ("Claude Code", home / ".claude/settings.json"),
        ("Continue.dev", _continue_config_path(home)),
        ("Cline", _cline_providers_path(home)),
    ]

    integrations: list[tuple[str, Path, str | None]] = []
    for name, path in configs:
        if not path.is_file():
            continue
        url = None
        try:
            data = _read_config(path)
            if not isinstance(data, dict):
                integrations.append((name, path, None))
                continue
            if name == "Claude Code" and isinstance(data.get("env"), dict):
                url = data["env"].get("ANTHROPIC_BASE_URL")
            elif name == "Continue.dev" and isinstance(data.get("models"), list):
                # config.yaml names models ``name``; legacy config.json ``title``.
                url = next(
                    (
                        model.get("apiBase")
                        for model in data["models"]
                        if isinstance(model, dict)
                        and (model.get("name") or model.get("title")) == "rapid-mlx"
                        and model.get("provider") == "openai"
                    ),
                    None,
                )
            elif name == "Cline" and _cline_file_is_valid(data):
                entry = data["providers"].get("openai-compatible")
                settings = entry.get("settings") if isinstance(entry, dict) else None
                if data.get("lastUsedProvider") == "openai-compatible" and isinstance(
                    settings, dict
                ):
                    url = settings.get("baseUrl")
        except (OSError, UnicodeError, ValueError):
            # Unreadable or unparsable (JSONDecodeError, wrapped YAMLError):
            # reported as "not configured".
            pass
        integrations.append((name, path, url if isinstance(url, str) else None))
    return integrations


_TCP_PROBE_SCRIPT = r"""
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
timeout = float(sys.argv[3])
try:
    connection = socket.create_connection((host, port), timeout=timeout)
    connection.close()
    print("1")
except OSError:
    print("0")
"""


def _server_reachable(
    url: str,
    *,
    connect: Callable[..., object] | None = None,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> bool:
    """Perform a deadline-bounded TCP check without interpreting engine APIs."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        timeout = _bounded_timeout(0.25)
        if connect is not None:
            connection = connect((parsed.hostname, port), timeout=timeout)
            close = getattr(connection, "close", None)
            if close:
                close()
            return True
        child_timeout = max(0.001, timeout - min(0.05, timeout / 2))
        result = run(  # noqa: S603 — fixed interpreter and script
            [
                sys.executable,
                "-I",
                "-c",
                _TCP_PROBE_SCRIPT,
                parsed.hostname,
                str(port),
                str(child_timeout),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return result.returncode == 0 and result.stdout.strip() == "1"
    except (OSError, TypeError, ValueError, subprocess.TimeoutExpired):
        return False


def section_agent_integrations(
    *,
    home: Path | None = None,
    connect: Callable[..., object] | None = None,
) -> Section:
    """Report whether installed agent configs point to a reachable server."""
    section = Section("Agent Integrations")
    integrations = _agent_integrations(home or Path.home())
    if not integrations:
        section.add(
            "No Claude Code, Cline, or Continue.dev config found", CheckStatus.OK
        )
        return section

    for name, path, url in integrations:
        if not url:
            section.add(
                f"{name} config found, but Rapid-MLX is not configured",
                CheckStatus.WARN,
                detail=f"path={path}",
            )
        elif _server_reachable(url, connect=connect):
            section.add(
                f"{name} server is reachable",
                CheckStatus.OK,
                detail=f"path={path}",
            )
        else:
            section.add(
                f"{name} server is not reachable",
                CheckStatus.WARN,
                detail=f"path={path}",
            )
    return section


def _service_runtime_version(
    executable: str,
) -> str | None:
    """Read Rapid-MLX package metadata without executing the service runtime."""
    try:
        executable_path = Path(executable).resolve(strict=True)
        environment = executable_path.parent.parent
        if executable_path.stat().st_size > 32 * 1024:
            return None
        launcher = executable_path.read_text(encoding="utf-8")
        lines = launcher.splitlines()
        interpreter = launcher_interpreter(
            lines[0] if lines else "", lines[1] if len(lines) > 1 else ""
        )
        if not interpreter:
            return None
        declared_interpreter = Path(interpreter)
        if (
            not declared_interpreter.is_absolute()
            or declared_interpreter.parent.parent != environment
            or not declared_interpreter.name.startswith("python")
        ):
            return None
        resolved_interpreter = declared_interpreter.resolve(strict=True)
        if not resolved_interpreter.is_file() or not os.access(
            resolved_interpreter, os.X_OK
        ):
            return None
    except (OSError, UnicodeError):
        return None
    try:
        python_tag = None
        for interpreter_name in (declared_interpreter.name, resolved_interpreter.name):
            match = re.fullmatch(r"python(?:w)?(\d+\.\d+)", interpreter_name)
            if match:
                python_tag = match.group(1)
                break
        if python_tag is None:
            config = environment / "pyvenv.cfg"
            if config.is_file():
                for line in config.read_text(encoding="utf-8").splitlines():
                    key, separator, value = line.partition("=")
                    if separator and key.strip().lower() in {"version", "version_info"}:
                        match = re.match(r"\s*(\d+\.\d+)", value)
                        if match:
                            python_tag = match.group(1)
                            break
        if python_tag is None:
            return None
        metadata_root = environment / "lib" / f"python{python_tag}" / "site-packages"
        distributions: list[tuple[str, Path]] = []
        for metadata_file in metadata_root.glob("rapid_mlx-*.dist-info/METADATA"):
            metadata = Parser().parsestr(metadata_file.read_text(encoding="utf-8"))
            name = str(metadata.get("Name") or "").strip().lower().replace("_", "-")
            version = str(metadata.get("Version") or "").strip()
            if name != "rapid-mlx":
                continue
            Version(version)
            distributions.append((version, metadata_file.parent))
        if len(distributions) != 1:
            return None
        version, distribution_root = distributions[0]
        record_path = distribution_root / "RECORD"
        record_rows = csv.reader(record_path.read_text(encoding="utf-8").splitlines())
        recorded_hash = recorded_size = None
        for relative_path, digest, size in record_rows:
            try:
                recorded_path = (metadata_root / relative_path).resolve(strict=True)
            except OSError:
                continue
            if recorded_path == executable_path:
                recorded_hash = digest
                recorded_size = size
                break
        if not recorded_hash or not recorded_hash.startswith("sha256="):
            return None
        launcher_bytes = executable_path.read_bytes()
        actual_hash = (
            base64.urlsafe_b64encode(hashlib.sha256(launcher_bytes).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        if recorded_hash != f"sha256={actual_hash}" or recorded_size != str(
            len(launcher_bytes)
        ):
            return None
    except (csv.Error, InvalidVersion, OSError, UnicodeError, ValueError):
        return None
    return version


def section_always_on_service(
    *,
    status_data: dict[str, Any] | None = None,
    platform_name: str | None = None,
) -> Section:
    """Explain the installed LaunchDaemon from definition through readiness."""
    section = Section("Always-on Service")
    current_platform = platform_name or sys.platform
    if current_platform != "darwin":
        section.add(
            "Always-on launchd service is macOS-only",
            CheckStatus.OK,
            check_id="service.platform",
        )
        return section

    if status_data is None:
        from rapid_mlx.headless_service.status import collect_status

        status_data = collect_status(probe_timeout_s=_bounded_timeout(0.5))

    launchctl_error = status_data.get("launchctl_error")
    installed = bool(status_data.get("plist_present") or status_data.get("registered"))
    if not installed and launchctl_error:
        section.add(
            "Always-on service installation could not be verified",
            CheckStatus.WARN,
            detail=str(launchctl_error),
            check_id="service.installation",
        )
        return section
    if not installed:
        section.add(
            "Always-on service is not installed (optional)",
            CheckStatus.OK,
            detail="install with `sudo rapid-mlx service install ...` when needed",
            check_id="service.installation",
        )
        return section

    plist_present = bool(status_data.get("plist_present"))
    section.add(
        "LaunchDaemon definition is installed"
        if plist_present
        else "LaunchDaemon definition is missing",
        CheckStatus.OK if plist_present else CheckStatus.FAIL,
        detail=str(status_data.get("plist") or ""),
        check_id="service.definition",
    )

    registered = bool(status_data.get("registered"))
    if launchctl_error:
        section.add(
            "launchd registration could not be verified",
            CheckStatus.WARN,
            detail=str(launchctl_error),
            check_id="service.registration",
        )
    else:
        section.add(
            "launchd job is registered"
            if registered
            else "launchd job is not registered",
            CheckStatus.OK if registered else CheckStatus.FAIL,
            detail="repair with `sudo rapid-mlx service restart`; reinstall if registration still fails",
            check_id="service.registration",
        )

    pid = status_data.get("pid")
    crash_loop = bool(status_data.get("crash_loop_suspected"))
    runs = status_data.get("runs")
    rendered_runs = runs if runs is not None else "unknown"
    if pid:
        section.add(
            f"service process is running (pid {pid})",
            CheckStatus.OK,
            detail=f"launchd state={status_data.get('launchd_state') or 'unknown'}; runs={rendered_runs}",
            check_id="service.process",
        )
    elif launchctl_error:
        section.add(
            "service process could not be verified",
            CheckStatus.WARN,
            detail=str(launchctl_error),
            check_id="service.process",
        )
    else:
        label = "service process is not running"
        if crash_loop:
            label += "; repeated startup failure suspected"
        section.add(
            label,
            CheckStatus.FAIL,
            detail=f"last exit={status_data.get('last_exit')}; inspect `rapid-mlx service logs --stderr`",
            check_id="service.process",
        )

    owner = status_data.get("owner")
    declared_user = status_data.get("declared_user")
    if pid:
        declared_account = (
            declared_user
            if isinstance(declared_user, str) and declared_user.strip()
            else None
        )
        actual_owner = owner if isinstance(owner, str) and owner.strip() else None
        matches = bool(
            declared_account
            and declared_account != "root"
            and actual_owner
            and actual_owner == declared_account
        )
        if declared_account is None:
            owner_label = "service account is not declared"
        elif declared_account == "root":
            owner_label = "service is configured to run as root"
        elif actual_owner is None:
            owner_label = (
                f"service owner could not be verified; expected {declared_account}"
            )
        else:
            owner_label = f"service owner is {actual_owner}"
            if not matches:
                owner_label += f"; expected {declared_account}"
        section.add(
            owner_label,
            CheckStatus.OK if matches else CheckStatus.FAIL,
            detail="the daemon and model cache must use the configured non-root service account",
            check_id="service.owner",
        )

    config_error = status_data.get("config_error")
    config_valid = status_data.get("config_valid") is True
    section.add(
        "service configuration is valid"
        if config_valid
        else "service configuration is invalid",
        CheckStatus.OK if config_valid else CheckStatus.FAIL,
        detail=str(
            config_error
            or status_data.get("config_file")
            or "no recognizable service configuration was found"
        ),
        check_id="service.config",
    )
    if status_data.get("pending_config"):
        section.add(
            "qualified configuration changes are pending",
            CheckStatus.WARN,
            detail="review with `rapid-mlx service config`, then activate with `sudo rapid-mlx service apply`",
            check_id="service.config.pending",
        )

    executable = status_data.get("executable")
    if not isinstance(executable, str) or not executable.strip():
        section.add(
            "configured service executable is missing from the definition",
            CheckStatus.FAIL,
            detail="reinstall the service to restore a qualified runtime path",
            check_id="service.runtime",
        )
    else:
        if not Path(executable).is_file():
            section.add(
                "configured service executable is missing",
                CheckStatus.FAIL,
                detail=executable,
                check_id="service.runtime",
            )
        elif not os.access(executable, os.X_OK):
            section.add(
                "configured service executable is not executable",
                CheckStatus.FAIL,
                detail=executable,
                check_id="service.runtime",
            )
        else:
            from rapid_mlx import __version__

            service_version = _service_runtime_version(executable)
            if service_version is None:
                section.add(
                    "service runtime version could not be verified",
                    CheckStatus.WARN,
                    detail=executable,
                    check_id="service.runtime",
                )
            elif __version__ != "0.0.0" and Version(service_version) != Version(
                __version__
            ):
                section.add(
                    f"service runtime {service_version} differs from Doctor {__version__}",
                    CheckStatus.WARN,
                    detail=f"service executable={executable}; restart after upgrading the service runtime",
                    check_id="service.runtime",
                )
            else:
                section.add(
                    f"service runtime {service_version} matches Doctor",
                    CheckStatus.OK,
                    detail=executable,
                    check_id="service.runtime",
                )

    endpoint_attributable = bool(
        pid
        and config_valid
        and status_data.get("endpoint_configured") is True
        and status_data.get("endpoint_attributable", False) is True
    )
    if not endpoint_attributable:
        for endpoint, check_id in (
            ("/livez", "service.endpoint.liveness"),
            ("/readyz", "service.endpoint.readiness"),
        ):
            section.add(
                f"endpoint {endpoint} was not attributed to the service",
                CheckStatus.SKIPPED,
                detail="requires a live service PID and a validated configured bind",
                check_id=check_id,
            )
    else:
        live = status_data.get("livez")
        ready = status_data.get("readyz")
        if live is None:
            section.add(
                "endpoint /livez probe was not verified",
                CheckStatus.SKIPPED,
                detail="the attributed endpoint timed out or returned an invalid response",
                check_id="service.endpoint.liveness",
            )
        else:
            section.add(
                f"endpoint /livez is {'healthy' if live else 'down'}",
                CheckStatus.OK if live else CheckStatus.FAIL,
                detail=f"http://{status_data.get('host')}:{status_data.get('port')}/livez",
                check_id="service.endpoint.liveness",
            )
        if ready is None:
            section.add(
                "endpoint /readyz probe was not verified",
                CheckStatus.SKIPPED,
                detail="the attributed endpoint timed out or returned an invalid response",
                check_id="service.endpoint.readiness",
            )
        else:
            section.add(
                f"endpoint /readyz is {'ready' if ready else 'not ready'}",
                CheckStatus.OK
                if ready
                else CheckStatus.WARN
                if live is True
                else CheckStatus.FAIL,
                detail=(
                    "a live but unready endpoint may still be loading or waiting in lazy mode; inspect service logs"
                    if live is True and not ready
                    else f"model={status_data.get('model') or 'unknown'}"
                ),
                check_id="service.endpoint.readiness",
            )
    return section


def section_deep_runtime(
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> Section:
    """Opt-in active probes that are too expensive for the default Doctor."""
    section = Section("Deep Diagnostics")
    runtime, _selected_from_running_server = _selected_runtime()
    pip_optional = _bundled_sidecar_root(runtime) is not None or (
        _runtime_environment(runtime)
        in {"desktop sidecar", "Rapid-MLX application environment"}
    )
    try:
        result = run(
            [str(runtime), "-m", "pip", "check"],
            capture_output=True,
            text=True,
            timeout=_bounded_timeout(10.0),
            check=False,
        )
        detail = "\n".join(
            output.strip()
            for output in (result.stdout, result.stderr)
            if output and output.strip()
        )
        if result.returncode != 0 and "No module named pip" in detail:
            section.add(
                "Python dependency graph check is unavailable in this runtime",
                CheckStatus.SKIPPED if pip_optional else CheckStatus.WARN,
                detail=(
                    f"{runtime} is a sealed application runtime without pip; "
                    f"output={detail}"
                    if pip_optional
                    else f"{runtime} unexpectedly has no pip module; output={detail}"
                ),
                check_id="deep.python.pip-check",
            )
        else:
            healthy = result.returncode == 0
            validation_patterns = (
                r"(?m)^.+ requires .+, which is not installed\.$",
                r"(?m)^.+ has requirement .+, but you have .+\.$",
                r"(?m)^.+ is not supported on this platform$",
                r"(?im)^.*error parsing dependencies of .+$",
            )
            conflict = result.returncode == 1 and any(
                re.search(pattern, detail) for pattern in validation_patterns
            )
            section.add(
                "Python dependency graph is consistent"
                if healthy
                else (
                    "Python dependency graph has conflicts"
                    if conflict
                    else "Python dependency graph check could not complete"
                ),
                CheckStatus.OK
                if healthy
                else CheckStatus.FAIL
                if conflict
                else CheckStatus.WARN,
                detail=detail or f"runtime={runtime}",
                check_id="deep.python.pip-check",
            )
    except subprocess.TimeoutExpired:
        section.add(
            "Python dependency graph check timed out",
            CheckStatus.SKIPPED,
            detail=f"runtime={runtime}",
            check_id="deep.python.pip-check",
        )
    except OSError as exc:
        section.add(
            "Python dependency graph could not be checked",
            CheckStatus.WARN,
            detail=str(exc),
            check_id="deep.python.pip-check",
        )

    dns_script = (
        "import socket; "
        "[socket.getaddrinfo(h, 443, type=socket.SOCK_STREAM) "
        "for h in ('pypi.org', 'huggingface.co')]; print('ok')"
    )
    try:
        result = run(
            [str(runtime), "-I", "-c", dns_script],
            capture_output=True,
            text=True,
            timeout=_bounded_timeout(5.0),
            check=False,
        )
        section.add(
            "Package and model hosts resolve through DNS"
            if result.returncode == 0
            else "DNS resolution failed for a package or model host",
            CheckStatus.OK if result.returncode == 0 else CheckStatus.WARN,
            detail=(result.stderr or result.stdout).strip(),
            check_id="deep.network.dns",
        )
    except subprocess.TimeoutExpired:
        section.add(
            "DNS resolution check timed out",
            CheckStatus.SKIPPED,
            detail="pypi.org and huggingface.co were not classified as broken",
            check_id="deep.network.dns",
        )
    except OSError as exc:
        section.add(
            "DNS resolution could not be checked",
            CheckStatus.WARN,
            detail=str(exc),
            check_id="deep.network.dns",
        )

    if sys.platform == "darwin":
        try:
            route = run(
                ["/sbin/route", "-n", "get", "default"],
                capture_output=True,
                text=True,
                timeout=_bounded_timeout(2.0),
                check=False,
            )
            match = re.search(r"^\s*interface:\s*(\S+)", route.stdout, re.MULTILINE)
            interface = match.group(1) if match else None
            section.add(
                f"default network route uses {interface}"
                if route.returncode == 0 and interface
                else "default network route could not be identified",
                CheckStatus.OK
                if route.returncode == 0 and interface
                else CheckStatus.WARN,
                detail=(
                    "multi-NIC appliances should keep the internet-facing service first in macOS network service order"
                ),
                check_id="deep.network.default-route",
            )
        except (OSError, subprocess.SubprocessError) as exc:
            section.add(
                "default network route could not be checked",
                CheckStatus.WARN,
                detail=str(exc),
                check_id="deep.network.default-route",
            )
    return section


_SPEED_CONDITION_FIXES = {
    "low_power_mode": "System Settings › Battery › Low Power Mode: Off",
    "thermal_state": "let it cool, keep vents clear",
    "memory_pressure": "close other apps or use a smaller model",
    "power_source": "plug in",
}
_ENGINE_NAMES = {
    "ollama": "Ollama",
    "lm studio": "LM Studio",
    "lms": "LM Studio",
    "llama-server": "llama.cpp",
    "llama.cpp": "llama.cpp",
    "mlx_lm.server": "mlx_lm.server",
    "llama_cpp": "llama.cpp",
    "vllm": "vLLM",
    "exo": "exo",
}


def _other_inference_engines(deadline: float) -> set[str] | None:
    try:
        import psutil

        engines: set[str] = set()
        for process in psutil.process_iter(["name", "cmdline"]):
            if time.monotonic() >= deadline:
                return None
            argv = process.info["cmdline"] or ()
            names = {
                os.path.basename(name).casefold()
                for name in (process.info["name"], argv[0] if argv else None)
                if name
            }
            if names & {"rapid-mlx", "vllm-mlx"}:
                continue
            if any(name.startswith("python") for name in names) and "-m" in argv:
                module_index = argv.index("-m") + 1
                if module_index < len(argv):
                    module = str(argv[module_index]).casefold()
                    names.add(module)
                    names.add(module.partition(".")[0])
            engines.update(_ENGINE_NAMES[name] for name in names & _ENGINE_NAMES.keys())
        return engines
    except Exception:  # noqa: BLE001 - optional OS probe; never surface process data
        return None


def section_speed() -> Section:
    section = Section("Speed conditions")
    deadline = time.monotonic() + 0.8
    conditions: dict[str, bool | int | str | None] = {}
    engines = None
    supported = False
    try:
        supported = hardware.is_apple_silicon()
        if supported:
            conditions = hardware.run_conditions(command_timeout_s=0.15)
    except Exception:  # noqa: BLE001 - optional OS probes can fail independently of psutil
        pass
    if supported:
        engines = _other_inference_engines(deadline)

    for key, name, good, bad, ok, warning in (
        (
            "low_power_mode",
            "Low Power Mode",
            (False,),
            (True,),
            "Off",
            "Low Power Mode is on",
        ),
        (
            "thermal_state",
            "Thermal state",
            ("nominal", "fair"),
            ("serious", "critical"),
            "{}",
            "Mac is {} (thermal throttling)",
        ),
        (
            "memory_pressure",
            "Memory pressure",
            ("normal",),
            ("warning", "critical"),
            "Normal",
            "Memory pressure is {}",
        ),
        (
            "power_source",
            "Power source",
            ("ac",),
            ("battery",),
            "AC power",
            "Running on battery",
        ),
    ):
        value = conditions.get(key)
        if value in bad:
            label = f"{warning.format(value)} → {_SPEED_CONDITION_FIXES[key]}"
            status = CheckStatus.WARN
        elif value in good:
            label = f"{name}: {ok.format(str(value).title())}"
            status = CheckStatus.OK
        else:
            label, status = f"{name}: Unknown", CheckStatus.SKIPPED
        section.add(label, status, check_id=f"speed.{key}")

    if engines is None:
        label, status = "Other local inference engines: Unknown", CheckStatus.SKIPPED
    elif engines:
        names = ", ".join(sorted(engines))
        label = (
            f"Other local inference engines: {names} → "
            "they share GPU memory and bandwidth; quit them for best speed"
        )
        status = CheckStatus.WARN
    else:
        label, status = "Other local inference engines: None detected", CheckStatus.OK
    section.add(label, status, check_id="speed.other_engines")
    return section


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


# Sections fixed in spec order. Adding a new probe means appending to one
# of these lists, not adding a new section midway — keeps the user's mental
# model stable across rapid-mlx versions.
_SECTION_BUILDERS = (
    section_system,
    section_python,
    section_required_packages,
    section_updates,
    section_optional_packages,
    section_hf_cache,
    section_network,
    section_shell_integration,
    section_optional_tools,
    section_agent_integrations,
    section_always_on_service,
    section_speed,
)

# Select the diagnostic runtime once before any section that consumes it so
# every runtime-aware probe observes one coherent environment. Lightweight
# selections such as ``--only system`` deliberately avoid runtime discovery.
_RUNTIME_SECTION_BUILDERS = frozenset(
    {
        section_python,
        section_required_packages,
        section_optional_packages,
    }
)

_SECTION_TITLES = {
    section_system: "System",
    section_python: "Python",
    section_required_packages: "Required Packages",
    section_updates: "Updates",
    section_optional_packages: "Optional Packages",
    section_hf_cache: "HuggingFace Cache",
    section_network: "Network",
    section_shell_integration: "Shell Integration",
    section_optional_tools: "Optional Tools",
    section_agent_integrations: "Agent Integrations",
    section_always_on_service: "Always-on Service",
    section_speed: "Speed conditions",
}

_SECTION_IDS = {
    section_system: "system",
    section_python: "python",
    section_required_packages: "packages.required",
    section_updates: "updates",
    section_optional_packages: "packages.optional",
    section_hf_cache: "cache.huggingface",
    section_network: "network",
    section_shell_integration: "shell",
    section_optional_tools: "tools.optional",
    section_agent_integrations: "agents",
    section_always_on_service: "service",
    section_speed: "speed",
}

_DEEP_SECTION_BUILDERS = (section_deep_runtime,)
_SECTION_TITLES[section_deep_runtime] = "Deep Diagnostics"
_SECTION_IDS[section_deep_runtime] = "deep"


def _builder_id(builder: Callable[[], Section]) -> str:
    return _SECTION_IDS.get(
        builder,
        builder.__name__.removeprefix("section_").replace("_", "."),
    )


def _finish_section(
    section: Section,
    *,
    builder: Callable[[], Section],
    started_at: float,
) -> Section:
    """Attach the machine-readable identity and timing contract."""
    section.id = section.id or _builder_id(builder)
    section.duration_ms = max(0, round((time.monotonic() - started_at) * 1000))
    return section


def _selected_section_builders(
    *,
    only: set[str] | None = None,
    skip: set[str] | None = None,
    deep: bool = False,
) -> tuple[Callable[[], Section], ...]:
    skipped_ids = skip or set()
    available_builders = _SECTION_BUILDERS + (_DEEP_SECTION_BUILDERS if deep else ())
    return tuple(
        builder
        for builder in available_builders
        if (only is None or _builder_id(builder) in only)
        and _builder_id(builder) not in skipped_ids
    )


def _budget_exhausted_report(
    *,
    only: set[str] | None = None,
    skip: set[str] | None = None,
    deep: bool = False,
) -> Report:
    report = Report()
    _append_budget_exhausted_sections(
        report, _selected_section_builders(only=only, skip=skip, deep=deep), deep=deep
    )
    return report


def _append_budget_exhausted_sections(
    report: Report, builders: Sequence[Callable[[], Section]], *, deep: bool = False
) -> None:
    """Record selected sections that could not start before the deadline."""
    for builder in builders:
        skipped = Section(
            _SECTION_TITLES.get(
                builder, builder.__name__.replace("section_", "").title()
            )
        )
        skipped.add(
            "Skipped: doctor time budget exhausted",
            CheckStatus.SKIPPED,
            detail=(
                "probe did not start before the shared deadline"
                + ("" if deep else "; rerun doctor with --deep for more time")
            ),
            check_id=f"{_builder_id(builder)}.budget",
        )
        skipped.id = _builder_id(builder)
        report.sections.append(skipped)


def _run_all_serialized(
    caller_deadline: float,
    *,
    only: set[str] | None = None,
    skip: set[str] | None = None,
    deep: bool = False,
) -> Report:
    """Run every section and return the aggregate report.

    Each section builder is wrapped in a try/except so a single buggy probe
    cannot abort the whole report. If a section crashes, it lands in the
    report as a single ✗ row labelled with the exception class — that's
    still a useful signal ("doctor is broken, file a bug").
    """
    global _DOCTOR_DEADLINE, _DOCTOR_DEEP_MODE, _RUNTIME_SELECTION_DONE
    report = Report()
    try:
        _DOCTOR_DEADLINE = caller_deadline
        _DOCTOR_DEEP_MODE = deep
        _RUNTIME_SELECTION_DONE = False
        _RUNTIME_PROBE_CACHE.clear()
        _RUNTIME_PROBE_TIMEOUTS.clear()
        _RUNTIME_IMPORT_CACHE.clear()
        _RUNTIME_IMPORT_OUTCOMES.clear()
        _RUNTIME_IMPORT_TIMEOUTS.clear()
        _RUNTIME_DISTRIBUTION_CACHE.clear()
        _RUNTIME_CONTEXTS.clear()
        selected_builders = _selected_section_builders(only=only, skip=skip, deep=deep)
        if time.monotonic() >= _DOCTOR_DEADLINE:
            return _budget_exhausted_report(only=only, skip=skip, deep=deep)
        if not selected_builders:
            return report
        runtime_selected = False
        runtime_discovery_error: Exception | None = None
        for index, builder in enumerate(selected_builders):
            if time.monotonic() >= _DOCTOR_DEADLINE:
                _append_budget_exhausted_sections(
                    report, selected_builders[index:], deep=deep
                )
                break
            if builder in _RUNTIME_SECTION_BUILDERS and not runtime_selected:
                started_at = time.monotonic()
                try:
                    _selected_runtime()
                except Exception as exc:  # noqa: BLE001 — diagnostic boundary
                    runtime_discovery_error = exc
                runtime_selected = True
                if runtime_discovery_error is not None:
                    crashed = Section(
                        _SECTION_TITLES.get(
                            builder,
                            builder.__name__.replace("section_", "").title(),
                        )
                    )
                    crashed.add(
                        "runtime discovery crashed",
                        CheckStatus.FAIL,
                        detail=(
                            f"{type(runtime_discovery_error).__module__}."
                            f"{type(runtime_discovery_error).__name__}: "
                            f"{runtime_discovery_error}"
                        ),
                        check_id=f"{_builder_id(builder)}.runtime.discovery",
                    )
                    report.sections.append(
                        _finish_section(crashed, builder=builder, started_at=started_at)
                    )
                    continue
                if time.monotonic() >= _DOCTOR_DEADLINE:
                    _append_budget_exhausted_sections(
                        report, selected_builders[index:], deep=deep
                    )
                    break
            elif builder in _RUNTIME_SECTION_BUILDERS:
                if runtime_discovery_error is not None:
                    skipped = Section(
                        _SECTION_TITLES.get(
                            builder,
                            builder.__name__.replace("section_", "").title(),
                        )
                    )
                    skipped.add(
                        "Skipped: runtime discovery failed",
                        CheckStatus.SKIPPED,
                        detail="a prerequisite runtime probe crashed",
                        check_id=f"{_builder_id(builder)}.runtime.dependency",
                    )
                    report.sections.append(
                        _finish_section(
                            skipped,
                            builder=builder,
                            started_at=time.monotonic(),
                        )
                    )
                    continue
            try:
                started_at = time.monotonic()
                if (
                    not deep
                    and _builder_id(builder) == "packages.optional"
                    and index + 1 < len(selected_builders)
                ):
                    # Optional imports must leave time for cache/network/shell
                    # and service diagnostics, even when a child hangs.
                    _DOCTOR_DEADLINE = max(
                        started_at, caller_deadline - _DOCTOR_FOLLOWUP_RESERVE_S
                    )
                report.sections.append(
                    _finish_section(builder(), builder=builder, started_at=started_at)
                )
            except Exception as e:  # noqa: BLE001 — see docstring above
                crashed = Section(builder.__name__.replace("section_", "").title())
                crashed.add(
                    f"probe crashed: {type(e).__name__}: {e}",
                    CheckStatus.FAIL,
                    detail=f"{type(e).__module__}.{type(e).__name__}: {e}",
                    check_id=f"{_builder_id(builder)}.crash",
                )
                report.sections.append(
                    _finish_section(crashed, builder=builder, started_at=started_at)
                )
            finally:
                _DOCTOR_DEADLINE = caller_deadline
    finally:
        _DOCTOR_DEADLINE = None
        _DOCTOR_DEEP_MODE = False
    return report


def run_all(
    *,
    only: set[str] | None = None,
    skip: set[str] | None = None,
    deep: bool = False,
) -> Report:
    """Run a cooperatively budgeted probe set; serialize shared probe caches.

    ``only`` and ``skip`` contain stable section IDs such as ``network`` or
    ``packages.required``. Unknown IDs are rejected by the CLI before this
    layer; library callers simply receive an empty report for no matches.
    """
    started_at = time.monotonic()
    budget_s = _DOCTOR_DEEP_BUDGET_S if deep else _DOCTOR_BUDGET_S
    caller_deadline = time.monotonic() + (budget_s - _DOCTOR_COMPLETION_HEADROOM_S)
    remaining = max(0.0, caller_deadline - time.monotonic())
    if not _DOCTOR_RUN_LOCK.acquire(timeout=remaining):
        report = _budget_exhausted_report(only=only, skip=skip, deep=deep)
        report.duration_ms = max(0, round((time.monotonic() - started_at) * 1000))
        return report
    try:
        if only is not None or skip or deep:
            report = _run_all_serialized(
                caller_deadline, only=only, skip=skip, deep=deep
            )
        else:
            # Preserve the one-argument internal seam used by downstream
            # embedders and older test doubles.
            report = _run_all_serialized(caller_deadline)
        report.duration_ms = max(0, round((time.monotonic() - started_at) * 1000))
        return report
    finally:
        _DOCTOR_RUN_LOCK.release()
