# SPDX-License-Identifier: Apache-2.0
"""The Desktop bundle must keep the library sources the engine reads."""

import importlib.util
import inspect
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "apps/rapid-mac/scripts/check-sidecar-engine-sources.py"
BUILD = (ROOT / "apps/rapid-mac/scripts/build-sidecar.sh").read_text(encoding="utf-8")


@pytest.fixture
def check(monkeypatch):
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_vlm")
    from rapid_mlx import batchgen_fastpath

    generate = pytest.importorskip("mlx_lm.generate")
    # The check replaces both and normally runs in a process of its own.
    monkeypatch.setattr(batchgen_fastpath, "_attach", batchgen_fastpath._attach)
    monkeypatch.setattr(generate, "BatchGenerator", generate.BatchGenerator)
    # Other tests may have patched these already; start from the released code.
    for family in ("qwen2_vl", "qwen2_5_vl"):
        name = f"mlx_vlm.models.{family}.language"
        monkeypatch.delitem(sys.modules, name, raising=False)
    spec = importlib.util.spec_from_file_location("check_engine_sources", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_normal_install_passes(check, monkeypatch, capsys):
    monkeypatch.setattr(check, "vision_wrappers", lambda: None)
    assert check.main() == 0
    assert "OK" in capsys.readouterr().out


def test_an_install_without_sources_is_reported(check, monkeypatch, capsys):
    def no_source(_):
        raise OSError("could not get source code")

    monkeypatch.setattr(inspect, "getsource", no_source)
    assert check.main() == 1
    errors = capsys.readouterr().err
    for name in ("text_fast_path", "padded_vision_batches", "vision_wrappers"):
        assert f"ERR: {name}" in errors


def test_every_reader_of_library_sources_is_covered():
    """A new reader needs a line in the build script and in the check."""
    readers = {
        str(path.relative_to(ROOT / "rapid_mlx"))
        for path in (ROOT / "rapid_mlx").rglob("*.py")
        if re.search(
            r"= .*inspect\.getsource\(|include/mlx/backend",
            path.read_text(encoding="utf-8"),
        )
    }
    assert readers == {
        "batchgen_fastpath.py",
        "kernels/one_row_qmv.py",
        "mllm_batch_generator.py",
        "models/raon1_nano.py",
        "patches/mla_absorbed_verify.py",
        "patches/vision_batch_mask.py",
    }


def test_the_bundle_keeps_them_and_checks_last():
    dropped = BUILD.index("# ----- step 4: shim entrypoint")
    assert BUILD.index('check-sidecar-engine-sources.py"') > dropped
    assert '-not -path "*/metal/kernels/quantized.h" -delete' in BUILD
    assert '-not -path "*/site-packages/mlx_lm/*"' in BUILD
