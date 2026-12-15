# SPDX-License-Identifier: Apache-2.0
"""`serve --ssd-offload` is an explicit opt-in that lowers the Qwen4 memory floor."""

from __future__ import annotations

import pytest

from rapid_mlx.byom import preflight
from rapid_mlx.cli import _parse_args_with_share_passthrough
from rapid_mlx.cli_parser import build_parser
from rapid_mlx.model_aliases import resolve_profile

GIB = 1 << 30


@pytest.fixture(autouse=True)
def _no_ssd_env(monkeypatch):
    monkeypatch.delenv(preflight.SSD_OFFLOAD_ENV, raising=False)


@pytest.mark.parametrize("alias", ["qwen4-35b", "qwen4-35b-a3b-4bit"])
def test_qwen4_aliases_publish_ssd_floor(alias):
    profile = resolve_profile(alias)
    assert profile.min_memory_gb == 48
    assert profile.ssd_offload_min_memory_gb == 32
    assert profile.ssd_offload_resident_memory_gb == 20


def test_flag_sets_loader_switch(monkeypatch):
    import os

    monkeypatch.setenv(preflight.SSD_OFFLOAD_ENV, "0")  # restored on teardown
    args = _parse_args_with_share_passthrough(
        build_parser(), ["serve", "qwen4-35b", "--ssd-offload"]
    )
    assert args.ssd_offload is True
    assert os.environ[preflight.SSD_OFFLOAD_ENV] == "1"


def test_no_flag_never_enables_ssd_mode():
    import os

    args = _parse_args_with_share_passthrough(build_parser(), ["serve", "qwen4-35b"])
    assert args.ssd_offload is False
    assert preflight.SSD_OFFLOAD_ENV not in os.environ
    profile = resolve_profile("qwen4-35b")
    # No implicit switch: a 36 GB Mac without the flag keeps the 48 GB floor.
    assert preflight.effective_memory_profile(profile) is profile
    assert preflight._enforced_memory_floor(profile, 36 * GIB)


def test_flag_admits_36gb_mac(monkeypatch):
    monkeypatch.setenv(preflight.SSD_OFFLOAD_ENV, "1")
    profile = resolve_profile("qwen4-35b")
    effective = preflight.effective_memory_profile(profile)
    assert effective.min_memory_gb == 32
    assert effective.resident_memory_gb == 20
    assert not preflight._enforced_memory_floor(profile, 36 * GIB)
    assert preflight._enforced_memory_floor(profile, 24 * GIB)


def test_refusal_hint_points_to_flag():
    profile = resolve_profile("qwen4-35b")
    hint = preflight.ssd_offload_hint(profile, "qwen4-35b", 36 * GIB)
    assert hint is not None and "rapid-mlx serve qwen4-35b --ssd-offload" in hint
    assert preflight.ssd_offload_hint(profile, "qwen4-35b", 24 * GIB) is None


def test_hint_absent_once_flag_is_set(monkeypatch):
    monkeypatch.setenv(preflight.SSD_OFFLOAD_ENV, "1")
    profile = resolve_profile("qwen4-35b")
    assert preflight.ssd_offload_hint(profile, "qwen4-35b", 36 * GIB) is None


def test_models_without_ssd_floor_unchanged(monkeypatch):
    monkeypatch.setenv(preflight.SSD_OFFLOAD_ENV, "1")
    profile = resolve_profile("qwen3.5-4b-4bit")
    assert preflight.effective_memory_profile(profile) is profile
    assert preflight.ssd_offload_hint(profile, "qwen3.5-4b-4bit", 36 * GIB) is None


@pytest.mark.parametrize("ssd", [False, True])
def test_pressure_warning_uses_ssd_footprint(monkeypatch, capsys, ssd):
    """28 GB free on a 36 GB Mac: the ~32 GB full footprint warns, 20 GB fits."""
    import types

    import huggingface_hub
    import psutil

    from rapid_mlx import cli

    def _offline(*_a, **_k):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "model_info", _offline)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", _offline)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(total=36 * GIB, available=28 * GIB),
    )
    import rapid_mlx.recommendations as recs

    # Full-memory working set as published for the alias.
    monkeypatch.setattr(recs, "recommendation_footprint_gb", lambda _alias: 32.0)
    if ssd:
        monkeypatch.setenv(preflight.SSD_OFFLOAD_ENV, "1")
    cli._check_memory_capacity("qwen4-35b")
    out = capsys.readouterr()
    assert ("likely too large" in out.out + out.err) is (not ssd)


@pytest.mark.catalog_memory_preflight
def test_memory_floor_refusal_prints_ssd_hint(monkeypatch, capsys):
    from argparse import Namespace

    from rapid_mlx import cli

    monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: 36 * GIB)
    monkeypatch.setattr(preflight, "mlx_recommended_working_set_bytes", lambda: None)
    monkeypatch.setattr(
        preflight, "_same_task_fitting_pick", lambda *a, **k: (None, None)
    )
    monkeypatch.setattr(preflight, "_emit_rejection", lambda *a: None)
    monkeypatch.setattr(cli, "_cache_runnability", lambda *a: False)
    with pytest.raises(SystemExit):
        preflight._check_catalog_memory_fit(
            Namespace(command="serve", model="qwen4-35b")
        )
    assert "--ssd-offload" in capsys.readouterr().err
