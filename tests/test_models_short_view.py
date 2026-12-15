"""Default ``rapid-mlx models`` view: curated picks that fit this Mac."""

import io
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rapid_mlx import cli
from rapid_mlx import models_view as mv
from rapid_mlx.recommendations import starter_model_candidates


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _args(**kwargs):
    base = {"all": False, "search": None, "modality": None, "cached": False}
    return SimpleNamespace(**{**base, "json": False, "inspect_local": None, **kwargs})


def _run(args, out, monkeypatch, ram=36.0):
    monkeypatch.setattr("rapid_mlx.recommendations.physical_ram_gb", lambda: ram)
    monkeypatch.setattr(
        "rapid_mlx._version_check.print_staleness_warning_if_any", lambda: None
    )
    with patch.object(sys, "stdout", out):
        cli.models_command(args)
    return out.getvalue()


def test_short_view_for_a_16gb_mac_names_the_expected_models():
    text = "\n".join(mv.short_view_lines(16))
    assert text.index("qwen3.5-4b-4bit") < text.index("lfm2.5-2.6b-4bit")
    assert "Start one:   rapid-mlx chat qwen3.5-4b-4bit" in text
    assert "qwen3.8-27b-4bit" not in text  # needs more memory than this Mac has


@pytest.mark.parametrize("ram", [0, 1, 4, float("nan")])
def test_below_the_smallest_tier_there_is_no_short_view(ram):
    assert mv.short_view_lines(ram) is None


def test_all_cannot_be_combined_with_cached(monkeypatch):
    with pytest.raises(SystemExit) as exc:
        _run(_args(all=True, cached=True), _Terminal(), monkeypatch)
    assert exc.value.code == 2


@pytest.mark.parametrize("ram", [8, 16, 24, 36, 64, 128])
def test_short_view_lists_exactly_the_curated_picks_for_this_ram(ram):
    lines = mv.short_view_lines(ram)
    assert lines is not None
    expected = starter_model_candidates(ram, validate_catalog=False)
    start = next(i for i, ln in enumerate(lines) if ln.split()[:1] == ["Alias"]) + 1
    shown = [ln.split()[0] for ln in lines[start : lines.index("", start)]]
    assert set(shown) == set(expected)
    assert shown[0] == expected[0]  # the policy's best pick leads
    assert f"rapid-mlx chat {expected[0]}" in "\n".join(lines)


def test_terminal_default_prints_short_view_not_the_catalog(monkeypatch):
    out = _run(_args(), _Terminal(), monkeypatch)
    assert "Recommended for this 36 GB Mac" in out
    assert "rapid-mlx models --all" in out
    assert "Available models" not in out


@pytest.mark.parametrize(
    "kwargs", [{"all": True}, {"search": "qwen"}, {"modality": "text"}]
)
def test_flags_keep_the_full_table(monkeypatch, kwargs):
    out = _run(_args(**kwargs), _Terminal(), monkeypatch)
    assert "Recommended for this" not in out
    assert "Alias" in out and "Tools" in out


def test_piped_output_keeps_the_full_table(monkeypatch):
    out = _run(_args(), io.StringIO(), monkeypatch)
    assert "Recommended for this" not in out
    assert "Available models" in out


def test_unknown_ram_or_policy_error_falls_back_to_the_full_table(monkeypatch):
    monkeypatch.setattr(
        mv, "short_view_lines", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError)
    )
    out = _run(_args(), _Terminal(), monkeypatch)
    assert "Available models" in out


def test_json_output_is_unchanged_by_all_flag(monkeypatch):
    plain = _run(_args(json=True), _Terminal(), monkeypatch)
    with_all = _run(_args(json=True, all=True), _Terminal(), monkeypatch)
    assert plain == with_all and plain.lstrip().startswith("{")


def test_install_that_never_ran_a_model_gets_the_starter_command(monkeypatch, tmp_path):
    from rapid_mlx import onboarding

    monkeypatch.setenv("RAPID_MLX_STATE_DIR", str(tmp_path / "state"))
    out = _run(_args(), _Terminal(), monkeypatch)
    assert "New here? Start with:  rapid-mlx chat\n" in out
    assert "Start one:" not in out

    onboarding.record_serve_success()
    out = _run(_args(), _Terminal(), monkeypatch)
    assert "New here?" not in out
    assert "Start one:   rapid-mlx chat qwen3.8-27b-4bit" in out


def test_picks_missing_from_the_catalog_fall_back_to_the_full_table(monkeypatch):
    monkeypatch.setattr("rapid_mlx.model_aliases.resolve_profile", lambda _name: None)
    assert mv.short_view_lines(36) is None
