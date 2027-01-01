from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
PYOBJC_PACKAGES = {
    "pyobjc-core",
    "pyobjc-framework-ApplicationServices",
    "pyobjc-framework-Cocoa",
    "pyobjc-framework-CoreText",
    "pyobjc-framework-Quartz",
}


def test_computer_use_extra_is_darwin_only_and_in_all() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    expected = {
        "pyobjc-framework-ApplicationServices==12.2.2; platform_system == 'Darwin'",
        "pyobjc-framework-Quartz==12.2.2; platform_system == 'Darwin'",
    }
    assert set(extras["computer-use"]) == expected
    assert expected <= set(extras["all"])


def test_desktop_sidecar_installs_and_smokes_computer_use_frameworks() -> None:
    script = (ROOT / "apps/rapid-mac/scripts/build-sidecar.sh").read_text()
    assert "[audio-desktop,computer-use]" in script
    assert "import ApplicationServices, Quartz" in script
    assert 'MACHO_BASELINE_COUNT="${MACHO_BASELINE_COUNT:-206}"' in script
    assert 'rm -rf "$STAGE/site-packages/PyObjCTest"' in script
    assert "-name '*.dSYM'" in script
    assert 'cp "$PYOBJC_LICENSE" "$STAGE/licenses/PyObjC-MIT.txt"' in script


def test_pyobjc_license_notice_and_desktop_inventory_are_complete() -> None:
    notice = (ROOT / "apps/rapid-mac/licenses/PyObjC-MIT.txt").read_text()
    assert "Copyright 2002, 2003 - Bill Bumgarner, Ronald Oussoren" in notice
    assert "Copyright 2003-2025 - Ronald Oussoren" in notice
    assert "Permission is hereby granted, free of charge" in notice
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in notice

    inventory = (ROOT / "apps/rapid-mac/THIRD_PARTY.md").read_text()
    for package in PYOBJC_PACKAGES:
        assert f"| {package} |" in inventory
    assert "licenses/PyObjC-MIT.txt" in inventory


def test_non_macos_import_contract_stays_lazy() -> None:
    # The package metadata excludes native frameworks off Darwin. Keep the
    # computer-use package importable there so server route registration and
    # capability discovery can report unsupported_platform at request time.
    if sys.platform == "darwin":
        return
    import rapid_mlx.computer_use  # noqa: F401


def test_server_routes_do_not_load_the_computer_use_backend() -> None:
    # The backend loads the macOS UI frameworks; a server that never controls
    # the computer should not pay for them at every start.
    code = (
        "import sys, rapid_mlx.routes.cua, rapid_mlx.cua.service as service;"
        "assert 'rapid_mlx.computer_use.ax_driver' not in sys.modules;"
        "assert 'AppKit' not in sys.modules;"
        "assert service._backend().__name__ == 'rapid_mlx.computer_use.backend'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_run_loop_forwards_to_the_computer_use_loop(monkeypatch) -> None:
    from rapid_mlx.cua import loop, service

    monkeypatch.setattr(loop, "run", lambda *args, **kwargs: (args, kwargs))
    assert service.run_loop(1, app="x") == ((1,), {"app": "x"})
