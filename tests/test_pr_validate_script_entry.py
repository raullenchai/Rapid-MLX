# SPDX-License-Identifier: Apache-2.0
"""Running pr_validate.py by path (no package context) must still import."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "pr_validate" / "pr_validate.py"


def test_script_path_entry_adds_repo_root(monkeypatch):
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(REPO_ROOT)])

    namespace = runpy.run_path(str(SCRIPT), run_name="pr_validate_by_path")

    assert sys.path[0] == str(REPO_ROOT)
    assert callable(namespace["main"])
